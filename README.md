# Eye Gaze Direction (L2CS-Net)

Estimate multi-person gaze directions in a YouTube clip using L2CS-Net.

## Requirements

- Python 3.10+
- See `requirements.txt`
- Pretrained weights: `models/L2CSNet_gaze360.pkl`

## Quick Start

1. Install deps
```powershell
pip install -r requirements.txt
```
2. Run
```powershell
python gaze_from_youtube.py
```
3. Outputs
- `output/gaze_result.mp4`: annotated video
- `output/gaze_tracks.csv`: per-frame per-id yaw/pitch/direction

## Notes
- If VS Code cannot preview MP4, open it with your OS video player.
- For better accuracy, the script uses MediaPipe detection, temperature scaling, and temporal smoothing.
