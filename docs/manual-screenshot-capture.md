# Manual Merge Tactics screenshots

Run Start Manual Screenshot.bat from the project root. The Tkinter window shows MuMuPlayer ADB status, saved screenshot count, and controls to capture, open the output folder, or begin a new match.

Screenshots use the project's ADBController with MuMuPlayer 127.0.0.1:16416 and ADB pull mode. The app connects to that ADB endpoint automatically and hides its helper consoles. Each capture saves the full 900×1600 device image as a lossless PNG under recordings/manual_screenshots/<match-folder>/. A match folder is created at startup; use “Новый матч” when the game starts another match.

To import the collection in Annotator, open recordings/manual_screenshots. Annotator uses each immediate match folder as the shared match_id for its images, so frames from a match stay together in dataset splits. The collector does not create events.jsonl or a per-image match ID.
