# VisionGuard

VisionGuard is a local-first campus and institutional safety monitoring MVP. It uses Ultralytics YOLO11 for object detection, OpenCV for video handling, a lightweight IoU tracker for persistent IDs, Streamlit for the operator console, SQLite for event history, and Pandas/Plotly for analytics. It does not perform facial recognition or identify people.

## Features

- Live browser webcam stream with annotated detections and persistent object track IDs.
- Uploaded video analysis with an annotated MP4 download.
- Adjustable rectangular restricted zone in normalized frame coordinates.
- Person-zone events with a configurable repeat cooldown.
- SQLite incident history with search/filter and Experimental, Verified, and Dismissed review states.
- Analytics for events by hour, source/status, and day.
- Local inference using the bundled `models/yolo11n.pt` weights and CPU PyTorch wheels. A compatible CUDA build can be substituted for GPU inference.

## Requirements and installation

Python 3.10–3.13 is supported. A camera and browser permission are needed for live monitoring. Internet is needed to install packages and, unless already cached, download YOLO weights. CPU inference works but can be slow.

From the `outputs` directory on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, then the pip and Streamlit commands above. Open the local URL printed by Streamlit. Browser webcam access works on localhost; remote hosting needs HTTPS and WebRTC network connectivity. Ultralytics/PyTorch acceleration depends on the installed hardware and PyTorch build.

After installation, start the app on Windows with `python -m streamlit run app.py` while the virtual environment is active, or use `\.venv\Scripts\python.exe -m streamlit run app.py` from this directory. On the development PC used here, Python was available at `C:\Users\DELL\AppData\Local\Programs\Orange\python.exe`; that interpreter created `.venv` when the Store aliases and `py` launcher were unavailable.

## Operator workflow

1. Start with the bundled lightweight `models/yolo11n.pt` model and adjust confidence if needed.
2. Set zone bounds. Coordinates are relative to frame width and height, from 0 to 1.
3. Start the live camera or upload a supported video. Video is processed frame by frame; a frame cap can limit a sample.
4. Review entries in Incident history. Automated detections are always Experimental until a human verifies them.
5. Use Analytics to inspect event counts and trends.

## Configuration and storage

- SQLite defaults to `visionguard.db` next to `app.py`. Set `VISIONGUARD_DB` to use another path.
- The default zone is x=0.55–0.96, y=0.12–0.88.
- The event cooldown defaults to 15 seconds per tracked person. It suppresses repeat records while someone remains in a zone; it is not a formal entry/exit state machine.
- Uploaded input and annotated output use temporary files. Source video and face images are not stored in SQLite.
- No face recognition, identity matching, or biometric templates are used.

## Safety and limitations

This is an assistive monitoring tool, not an emergency response system or a substitute for trained staff. YOLO can miss objects or produce false positives. Lighting, camera angle, occlusion, and model class coverage affect results. Each generated record is Experimental and requires human review before it can be treated as verified. The tracker uses simple IoU association and may switch IDs when objects overlap or leave frame. Zone checks use bounding-box overlap rather than polygon containment. Live webcam access is controlled by the browser. Production deployments should add authentication, role-based access, retention controls, audit trails, secure transport, and institution-specific policy review.

## Project layout

```text
outputs/
  app.py                 Streamlit interface and workflows
  visionguard/
    database.py          SQLite schema and review operations
    engine.py            YOLO inference and zone events
    tracking.py          IoU object tracker
  requirements.txt
```

## Testing

Development checks on this PC used Python 3.13.18. `compileall` passed, `pip check` reported no broken requirements, and smoke checks passed for SQLite incident creation/review and IoU tracker ID persistence. The full app loaded through Streamlit `AppTest` with zero UI exceptions. A black-frame YOLO11n inference passed with the bundled weights using PyTorch 2.11 CPU wheels. The live monitor dashboard was opened locally; webcam streaming and a real uploaded-video workflow were not exercised in this environment. The app includes runtime error messages for camera, model, video decode, and output-write failures.
