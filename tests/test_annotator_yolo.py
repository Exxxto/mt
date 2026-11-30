import io
import queue
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

from tools.annotator.app import AnnotatorApp
from tools.annotator.data import CATALOG, make_image_record, new_annotation
from tools.annotator.export import export_dataset
from tools.annotator.yolo import (box_from_crop, class_to_label, proposal_zone,
                                  remove_duplicates, accept_proposal, update_proposal)


class YoloProposalTests(unittest.TestCase):
    def test_crop_box_maps_back_to_original_coordinates(self):
        self.assertEqual(box_from_crop((10, 20, 40, 80), crop_y=800),
                         (10.0, 820.0, 40.0, 880.0))

    def test_model_class_ids_keep_catalog_mapping(self):
        self.assertEqual(class_to_label(0), ("archer", "troop"))
        self.assertEqual(class_to_label(28), ("witch", "troop"))
        self.assertEqual(class_to_label(29), ("archer", "card"))
        self.assertEqual(class_to_label(57), ("witch", "card"))
        self.assertEqual(class_to_label(58), ("target_dummy", "target_dummy"))
        self.assertEqual(len(CATALOG), 29)

    def test_proposal_zone_uses_existing_board_geometry(self):
        self.assertEqual(proposal_zone(0, (100, 850, 180, 950)), "field")
        self.assertEqual(proposal_zone(0, (260, 1200, 340, 1290)), "bench")
        self.assertEqual(proposal_zone(29, (100, 850, 180, 950)), "shop")
        self.assertEqual(proposal_zone(58, (260, 1200, 340, 1290)), "field")

    def test_manual_overlap_suppresses_duplicate_proposal(self):
        proposals = [{"bbox": [10, 10, 110, 110], "confidence": 0.8}]
        manual = [{"bbox": [15, 15, 105, 105]}]
        self.assertEqual(remove_duplicates(proposals, manual), [])

    def test_accepting_proposal_appends_only_confirmed_annotation(self):
        record = make_image_record("frame.png", 900, 1600)
        proposal = {"unit": "Archer", "zone": "field", "bbox": [1, 802, 30, 850]}
        annotation = accept_proposal(record, proposal)
        self.assertEqual(len(record["annotations"]), 1)
        self.assertEqual(annotation["bbox"], proposal["bbox"])
        self.assertEqual(record["annotations"][0], annotation)

    def test_accepting_does_not_rewrite_existing_manual_box(self):
        record = make_image_record("frame.png", 900, 1600)
        existing = new_annotation("Knight", "field", [20, 900, 70, 980])
        record["annotations"].append(existing)
        accept_proposal(record, {"unit": "Archer", "zone": "field", "bbox": [1, 802, 30, 850]})
        self.assertEqual(record["annotations"][0], existing)

    def test_proposal_edit_keeps_it_unconfirmed_and_changes_identity_and_box(self):
        proposal = {"unit": "archer", "zone": "field", "bbox": [1, 802, 30, 850],
                    "confidence": 0.6}
        update_proposal(proposal, unit="witch", zone="bench", bbox=[2, 810, 40, 860])
        self.assertEqual(proposal["unit"], "witch")
        self.assertEqual(proposal["zone"], "bench")
        self.assertEqual(proposal["bbox"], [2, 810, 40, 860])
        self.assertNotIn("annotation_id", proposal)
        self.assertEqual(proposal["confidence"], 0.6)

    def test_accept_selected_proposal_moves_it_to_manual_annotations(self):
        app, record, proposal = self._app_with_proposals(1)
        app.selected_proposal_id = proposal[0]["proposal_id"]
        app._accept_selected_proposal()
        self.assertEqual(record["annotations"][0]["unit"], "archer")
        self.assertEqual(app.proposals[record["image_id"]], [])

    def test_accept_all_proposals_accepts_each_once(self):
        app, record, proposals = self._app_with_proposals(2)
        app._accept_all_proposals()
        self.assertEqual(len(record["annotations"]), 2)
        self.assertEqual(app.proposals[record["image_id"]], [])

    def test_save_conflict_rolls_back_acceptance_and_keeps_proposals(self):
        app, record, proposals = self._app_with_proposals(2)
        app._save_state.return_value = False
        app._accept_all_proposals()
        self.assertEqual(record["annotations"], [])
        self.assertEqual(record["status"], "unstarted")
        self.assertEqual(app.proposals[record["image_id"]], proposals)

    def test_deleting_proposal_does_not_touch_annotations(self):
        app, record, proposals = self._app_with_proposals(1)
        app.selected_proposal_id = proposals[0]["proposal_id"]
        app._delete_object()
        self.assertEqual(record["annotations"], [])
        self.assertEqual(app.proposals[record["image_id"]], [])

    def test_export_contains_only_annotations_from_completed_record(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "frame.png"
            Image.new("RGB", (900, 1600)).save(source)
            record = make_image_record(source, 900, 1600, "session", "match", 1)
            record["status"] = "complete"
            record["annotations"].append(new_annotation("archer", "field", [10, 900, 100, 1000]))
            proposals = [{"unit": "witch", "zone": "field", "bbox": [200, 900, 300, 1000]}]
            destination = Path(directory) / "export"
            export_dataset([record], destination)
            labels = list((destination / "labels").rglob("*.txt"))
            self.assertEqual(len(labels), 1)
            self.assertEqual(len(labels[0].read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len(proposals), 1)

    def test_completed_frame_does_not_accept_or_run_proposals_when_completion_cancelled(self):
        app, record, proposals = self._app_with_proposals(1)
        record["status"] = "in_progress"
        app.current_index = 0
        with patch("tools.annotator.app.messagebox.askyesnocancel", return_value=None):
            app._complete_frame()
        self.assertEqual(record["annotations"], [])
        self.assertEqual(record["status"], "in_progress")
        self.assertEqual(app.proposals[record["image_id"]], proposals)

    def test_ready_worker_receives_the_current_frame_request(self):
        app, first_record, _ = self._app_with_proposals(0)
        second_record = make_image_record("second.png", 900, 1600)
        app.records.append(second_record)
        app.current_index = 1
        app.source_image = object()
        app._worker_state = "ready"
        app.root = Mock()
        app._worker_requests = queue.Queue()
        app._yolo_request = {"id": first_record["image_id"], "image": first_record["source_path"],
                             "confidence": 0.25, "annotations": []}
        app.status_var = Mock()
        app._refresh_proposal_count = Mock()
        app._draw = Mock()
        with patch("tools.annotator.app.Path.is_file", return_value=True):
            app._run_yolo()
        request = app._worker_requests.get_nowait()
        self.assertEqual(request["id"], second_record["image_id"])
        self.assertEqual(request["image"], second_record["source_path"])
        self.assertEqual(request["confidence"], 0.15)
        app.root.after.assert_called_once_with(100, app._poll_yolo_events)

    def test_busy_worker_keeps_only_the_latest_pending_frame(self):
        app, first_record, _ = self._app_with_proposals(0)
        second_record = make_image_record("second.png", 900, 1600)
        app.records.append(second_record)
        app.current_index = 1
        app.source_image = object()
        app._worker_state = "busy"
        app._worker_requests = queue.Queue()
        app._worker_requests.put({"id": first_record["image_id"]})
        app.root = Mock()
        app.status_var = Mock()
        app._refresh_proposal_count = Mock()
        app._draw = Mock()
        with patch("tools.annotator.app.Path.is_file", return_value=True):
            app._run_yolo()
        self.assertEqual(app._worker_requests.qsize(), 1)
        self.assertEqual(app._worker_requests.get_nowait()["id"], second_record["image_id"])
        app.root.after.assert_not_called()

    def test_worker_thread_exits_when_worker_closes_stdout(self):
        app = object.__new__(AnnotatorApp)
        app._worker_requests = queue.Queue()
        app._worker_requests.put({"id": "frame-1"})
        app._worker_events = queue.Queue()
        process = Mock()
        process.stdin = io.StringIO()
        process.stdout = io.StringIO("{\"ready\": true, \"device\": \"0\"}\n")
        app._worker = None
        thread = threading.Thread(target=app._yolo_worker_loop, args=("python", "weights"), daemon=True)
        with patch("tools.annotator.app.subprocess.Popen", return_value=process):
            thread.start()
            thread.join(timeout=1)
        self.assertFalse(thread.is_alive(), "worker thread remained blocked after EOF")
        self.assertEqual(app._worker_events.get_nowait()[0], "ready")
        result = app._worker_events.get_nowait()
        self.assertEqual(result[0], "result")
        self.assertIn("worker closed", result[1]["error"])

    def test_yolo_worker_timeout_restores_manual_status(self):
        app, _, _ = self._app_with_proposals(0)
        app._worker_state = "busy"
        app._worker_started_at = 0
        app._worker = Mock()
        app._worker.poll.return_value = None
        app._worker_events = queue.Queue()
        app._worker_requests = queue.Queue()
        app.status_var = Mock()
        app.root = Mock()
        app._poll_yolo_events()
        app._worker.terminate.assert_called_once()
        self.assertEqual(app._worker_state, "unavailable")
        self.assertIn("ручная разметка доступна", app.status_var.set.call_args.args[0])

    def test_yolo_skips_completed_frames(self):
        app, record, _ = self._app_with_proposals(0)
        record["status"] = "complete"
        app.source_image = object()
        app._run_yolo()
        self.assertEqual(record["annotations"], [])

    def test_yolo_failure_keeps_manual_annotator_available(self):
        app, record, _ = self._app_with_proposals(0)
        app.source_image = object()
        app.status_var = Mock()
        app._worker_state = "unavailable"
        with patch("tools.annotator.app.Path.is_file", return_value=False):
            app._run_yolo()
        app.status_var.set.assert_called_once()
        self.assertIn("ручная разметка доступна", app.status_var.set.call_args.args[0])
        self.assertEqual(record["annotations"], [])

    @staticmethod
    def _app_with_proposals(count):
        record = make_image_record("frame.png", 900, 1600)
        proposals = [{"proposal_id": f"proposal-{index}", "unit": "archer", "zone": "field",
                      "bbox": [index * 50, 900, index * 50 + 40, 950], "confidence": 0.7}
                     for index in range(count)]
        app = object.__new__(AnnotatorApp)
        app.records = [record]
        app.current_index = 0
        app.filter_var = Mock()
        app.filter_var.get.return_value = "Все"
        app.proposals = {record["image_id"]: proposals}
        app.selected_proposal_id = None
        app.selected_annotation_id = None
        app._save_state = Mock(return_value=True)
        app._refresh_position = Mock()
        app._refresh_list = Mock()
        app._draw = Mock()
        app._refresh_statistics = Mock()
        app._refresh_proposal_count = Mock()
        return app, record, proposals


if __name__ == "__main__":
    unittest.main()
