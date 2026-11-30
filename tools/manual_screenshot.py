"""Small Tkinter tool for manual MuMuPlayer screenshot collection."""

from __future__ import annotations

import os
import subprocess
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import cv2

from core.adb_controller import ADBController


ADB_EXE = Path(r"D:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe")
ADB_SERIAL = "127.0.0.1:16416"
SCREENSHOT_ROOT = Path(__file__).resolve().parents[1] / "recordings" / "manual_screenshots"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def create_match_folder(root: str | Path = SCREENSHOT_ROOT) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    for suffix in range(1000):
        name = f"match_{stamp}" if suffix == 0 else f"match_{stamp}-{suffix}"
        folder = root / name
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError("Could not create a unique match folder")


def count_screenshots(root: str | Path = SCREENSHOT_ROOT) -> int:
    root = Path(root)
    return sum(1 for path in root.rglob("*.png") if path.is_file()) if root.exists() else 0


def save_screenshot(adb: ADBController, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image = adb.screenshot()
    if image is None or image.shape[:2] != (1600, 900):
        shape = None if image is None else image.shape[:2]
        raise RuntimeError(f"Expected a 900x1600 emulator screenshot, got {shape}")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode the screenshot as PNG")

    stamp = _timestamp()
    for suffix in range(1000):
        name = f"{stamp}.png" if suffix == 0 else f"{stamp}-{suffix}.png"
        destination = folder / name
        try:
            output = destination.open("xb")
        except FileExistsError:
            continue
        try:
            with output:
                output.write(encoded.tobytes())
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return destination
    raise RuntimeError("Could not create a unique screenshot filename")


class ManualScreenshotApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Merge Tactics — ручные скриншоты")
        self.root.resizable(False, False)
        self.screenshot_root = SCREENSHOT_ROOT
        self.screenshot_root.mkdir(parents=True, exist_ok=True)
        self.match_folder = create_match_folder(self.screenshot_root)
        self.adb = ADBController(str(ADB_EXE), serial=ADB_SERIAL, hide_console=True)
        self.connected = False

        self.status = tk.StringVar()
        self.count = tk.StringVar()
        self._build_ui()
        self._update_count()
        self._refresh_connection()

    def _build_ui(self):
        frame = tk.Frame(self.root, padx=20, pady=16)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, textvariable=self.status, justify="left", anchor="w",
                 wraplength=380).pack(fill="x", pady=(0, 12))
        self.capture_button = tk.Button(
            frame, text="Сделать скриншот", command=self._capture,
            font=("Segoe UI", 16, "bold"), height=2, width=28,
        )
        self.capture_button.pack(fill="x", pady=(0, 12))
        tk.Label(frame, textvariable=self.count).pack(anchor="w", pady=(0, 12))
        actions = tk.Frame(frame)
        actions.pack(fill="x")
        tk.Button(actions, text="Новый матч", command=self._new_match).pack(side="left")
        tk.Button(actions, text="Открыть папку", command=self._open_folder).pack(side="right")

    def _refresh_connection(self):
        command_options = {"capture_output": True, "text": True, "timeout": 3, "check": False}
        if os.name == "nt":
            command_options["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            command = [str(ADB_EXE), "-s", ADB_SERIAL, "get-state"]
            result = subprocess.run(command, **command_options)
            if result.returncode != 0 or result.stdout.strip() != "device":
                subprocess.run([str(ADB_EXE), "connect", ADB_SERIAL], **command_options)
                result = subprocess.run(command, **command_options)
            self.connected = result.returncode == 0 and result.stdout.strip() == "device"
        except (OSError, subprocess.SubprocessError):
            self.connected = False
        connection = "Подключено" if self.connected else "Нет подключения"
        self.status.set(f"{connection}: MuMuPlayer ({ADB_SERIAL})\nМатч: {self.match_folder.name}")
        self.root.after(3000, self._refresh_connection)

    def _update_count(self):
        self.count.set(f"Сохранено скриншотов: {count_screenshots(self.screenshot_root)}")

    def _capture(self):
        self.capture_button.configure(state="disabled")
        self.root.update_idletasks()
        try:
            path = save_screenshot(self.adb, self.match_folder)
            self.status.set(f"Сохранён: {path.name}\nМатч: {self.match_folder.name}")
            self._update_count()
        except Exception as error:
            messagebox.showerror("Ошибка захвата", str(error), parent=self.root)
        finally:
            self.capture_button.configure(state="normal")
            self._refresh_connection()

    def _new_match(self):
        try:
            self.match_folder = create_match_folder(self.screenshot_root)
            self._refresh_connection()
        except OSError as error:
            messagebox.showerror("Ошибка", str(error), parent=self.root)

    def _open_folder(self):
        os.startfile(str(self.screenshot_root))


def main():
    os.environ["ADB_SCREENSHOT_MODE"] = "pull"
    root = tk.Tk()
    ManualScreenshotApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
