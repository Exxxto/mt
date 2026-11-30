"""Persistent line-oriented YOLO worker, intended for the dedicated ML venv."""

from __future__ import annotations

import argparse
import json
import sys
import time

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    try:
        import torch
        from ultralytics import YOLO

        model = YOLO(args.weights)
        device = 0 if torch.cuda.is_available() else "cpu"
        print(json.dumps({"ready": True, "device": str(device)}), flush=True)
    except Exception as error:
        print(json.dumps({"ready": False, "error": str(error)}), flush=True)
        return 1

    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            with Image.open(request["image"]) as image:
                image = image.convert("RGB")
                crop_y = image.height // 2
                crop = image.crop((0, crop_y, image.width, image.height))
            if device != "cpu":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result = model.predict(crop, imgsz=960, conf=request["confidence"],
                                   device=device, verbose=False)[0]
            duration = time.perf_counter() - started
            boxes = [{"class_id": int(box.cls[0]), "confidence": float(box.conf[0]),
                      "bbox": [float(value) for value in box.xyxy[0].tolist()]}
                     for box in result.boxes]
            print(json.dumps({"id": request["id"], "crop_y": crop_y,
                              "boxes": boxes, "duration_seconds": duration,
                              "vram_mib": (torch.cuda.max_memory_allocated() / 1048576
                                           if device != "cpu" else 0)}), flush=True)
        except Exception as error:
            print(json.dumps({"id": request.get("id"), "error": str(error)}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
