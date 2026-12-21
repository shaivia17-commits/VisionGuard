"""VisionGuard — local-first visual safety monitoring dashboard."""
from __future__ import annotations
import os, tempfile, threading
from pathlib import Path
import cv2
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from visionguard.database import add_incident, connect, list_incidents, update_status
from visionguard.engine import Detector, available_model

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("VISIONGUARD_DB", str(APP_DIR / "visionguard.db")))
st.set_page_config(page_title="VisionGuard | Safety Intelligence", page_icon="◈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--navy:#080b18;--panel:#10152a;--line:#242a46;--lav:#bd9aff;--purple:#8054d9;--muted:#8991ad}
.stApp{background:radial-gradient(ellipse at 85% 0%,#21173e 0%,#0c1021 36%,#080b18 75%);color:#edf0ff;font-family:'DM Sans',sans-serif}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em}
[data-testid="stSidebar"]{background:#0b0e1d;border-right:1px solid var(--line)}
[data-testid="stMetric"]{background:linear-gradient(145deg,#151a32,#101426);border:1px solid var(--line);padding:18px;border-radius:14px}
.vg-eyebrow{color:#bd9aff;font-size:11px;letter-spacing:.18em;font-weight:700;text-transform:uppercase}
.vg-card{background:#10152a;border:1px solid #242a46;border-radius:16px;padding:18px 20px}
.vg-note{color:#8991ad;font-size:13px}
button[kind="primary"]{background:linear-gradient(110deg,#7448d0,#a277ee)!important;border:0!important}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_detector(model: str, confidence: float) -> Detector:
    return Detector(available_model(model), confidence)

def zone_tuple(x1, y1, x2, y2):
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Zone bounds must increase and stay between 0 and 1")
    return (x1, y1, x2, y2)

def save_events(events, source, zone_name):
    if not events: return
    db = connect(DB_PATH)
    try:
        for event in events:
            add_incident(db, source=source, label=event["label"], confidence=event["confidence"], zone=zone_name, track_id=event["track_id"])
    finally: db.close()

with st.sidebar:
    st.markdown('<div class="vg-eyebrow">◈ VisionGuard</div>', unsafe_allow_html=True)
    st.markdown("## Safety console")
    page = st.radio("Navigation", ["Live monitor", "Video analysis", "Incident history", "Analytics"], label_visibility="collapsed")
    st.divider()
    st.markdown("### Detection settings")
    model = st.text_input("YOLO weights", "models/yolo11n.pt", help="Use the bundled YOLO11n weights or enter another local weights path/model name.")
    confidence = st.slider("Confidence threshold", .10, .90, .35, .05)
    st.caption("Inference runs locally. The lightweight YOLO11n weights are bundled in models/.")
    st.divider()
    st.markdown("### Restricted zone")
    st.caption("Coordinates are normalized to frame width and height.")
    zx1 = st.slider("Left", 0.0, .9, .55, .01)
    zy1 = st.slider("Top", 0.0, .9, .12, .01)
    zx2 = st.slider("Right", .1, 1.0, .96, .01)
    zy2 = st.slider("Bottom", .1, 1.0, .88, .01)
    cooldown = st.slider("Repeat alert cooldown (seconds)", 3, 120, 15)
    try: zone = zone_tuple(zx1, zy1, zx2, zy2)
    except ValueError as exc:
        st.error(str(exc)); st.stop()

st.markdown('<div class="vg-eyebrow">INSTITUTIONAL SAFETY · LOCAL INFERENCE</div>', unsafe_allow_html=True)
st.title("VisionGuard")
st.caption("Monitor spaces, understand activity, review every event.")

if page == "Live monitor":
    left, right = st.columns([1.65, 1])
    with left:
        st.subheader("Live camera")
        st.markdown('<div class="vg-note">Start the stream to process camera frames on this device. Events are saved as experimental for human review.</div>', unsafe_allow_html=True)
        class LiveProcessor(VideoProcessorBase):
            def __init__(self):
                self.detector = get_detector(model, confidence)
                self.lock = threading.Lock()
                self.last_error = ""
            def recv(self, frame):
                image = frame.to_ndarray(format="bgr24")
                try:
                    with self.lock: rendered, _, events = self.detector.process(image, zone, cooldown)
                    save_events(events, "Webcam", "Restricted zone")
                    return frame.from_ndarray(rendered, format="bgr24")
                except Exception as exc:
                    self.last_error = str(exc)
                    return frame
        try:
            ctx = webrtc_streamer(key="visionguard-live", mode=WebRtcMode.SENDRECV,
                video_processor_factory=LiveProcessor, media_stream_constraints={"video": True, "audio": False}, async_processing=True)
            if ctx.state.playing: st.success("Live detection active · browser camera frames are processed locally")
            if ctx.video_processor and ctx.video_processor.last_error: st.error(f"Frame processing error: {ctx.video_processor.last_error}")
        except Exception as exc:
            st.error(f"Webcam stream could not start: {exc}")
            st.info("Allow camera access in your browser. Webcam streaming requires the page to be served over HTTPS or localhost.")
    with right:
        st.subheader("Zone configuration")
        st.markdown(f'<div class="vg-card"><div class="vg-eyebrow">ACTIVE BOUNDS</div><p style="font-size:20px;margin:10px 0 4px">x {zone[0]:.2f}–{zone[2]:.2f}</p><p style="font-size:20px;margin:0">y {zone[1]:.2f}–{zone[3]:.2f}</p><p class="vg-note">Person detections crossing this region create reviewable events.</p></div>', unsafe_allow_html=True)
        st.warning("Detection events are experimental alerts. A person must verify an event before treating it as an incident.")
        db = connect(DB_PATH); rows = list_incidents(db, 8); db.close()
        st.metric("Recent recorded events", len(rows))
        if rows: st.dataframe(pd.DataFrame(rows)[["occurred_at", "label", "confidence", "status"]], hide_index=True, use_container_width=True)

elif page == "Video analysis":
    st.subheader("Analyze a video")
    uploaded = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi", "mkv", "webm"])
    limit = st.number_input("Maximum frames to process (0 = all)", min_value=0, value=0, step=100, help="YOLO is computationally expensive. For a quick review, use a frame limit.")
    if uploaded and st.button("Analyze video", type="primary"):
        cap = writer = None; input_path = None
        try:
            detector = get_detector(model, confidence)
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".mp4") as tmp:
                tmp.write(uploaded.getbuffer()); input_path = tmp.name
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened(): raise ValueError("OpenCV could not read this video. Try MP4 with H.264 or MJPEG.")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); fps = cap.get(cv2.CAP_PROP_FPS) or 25
            out_path = str(Path(tempfile.gettempdir()) / f"visionguard_{os.getpid()}_annotated.mp4")
            preview = st.empty(); progress = st.progress(0); count = events_count = 0
            db = connect(DB_PATH)
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok: break
                    if limit and count >= limit: break
                    rendered, _, events = detector.process(frame, zone, cooldown)
                    for event in events:
                        add_incident(db, source=f"Video: {uploaded.name}", label=event["label"], confidence=event["confidence"], zone="Restricted zone", track_id=event["track_id"]); events_count += 1
                    if writer is None:
                        h,w = rendered.shape[:2]
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
                        if not writer.isOpened(): raise RuntimeError("Could not create annotated output video")
                    writer.write(rendered); count += 1
                    if count % 5 == 0 or count == total: preview.image(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB), channels="RGB", caption=f"Frame {count} · {events_count} zone entries")
                    if total: progress.progress(min(count/total, 1.0))
            finally:
                db.close(); cap.release()
                if writer: writer.release()
                if input_path: Path(input_path).unlink(missing_ok=True)
            if count == 0: raise ValueError("No frames were decoded from the uploaded video.")
            progress.progress(1.0); st.success(f"Processed {count:,} frames and logged {events_count} experimental zone entries.")
            with open(out_path, "rb") as f: st.download_button("Download annotated video", f, file_name=f"visionguard_{Path(uploaded.name).stem}.mp4", mime="video/mp4")
            Path(out_path).unlink(missing_ok=True)
        except Exception as exc:
            if cap: cap.release()
            if writer: writer.release()
            if input_path: Path(input_path).unlink(missing_ok=True)
            st.error(f"Video analysis failed: {exc}")

elif page == "Incident history":
    st.subheader("Incident review")
    st.markdown("Each automated event starts as **Experimental**. Review the associated video context and mark only substantiated events as **Verified**.")
    db = connect(DB_PATH)
    try:
        records = list_incidents(db)
        if not records: st.info("No events recorded yet. Start a webcam stream or analyze a video.")
        else:
            df = pd.DataFrame(records); filters = st.columns([1,1,2])
            status_pick = filters[0].selectbox("Status", ["All", "Experimental", "Verified", "Dismissed"])
            source_pick = filters[1].selectbox("Source", ["All"] + sorted(df.source.unique().tolist()))
            search = filters[2].text_input("Search labels or notes")
            view = df.copy()
            if status_pick != "All": view = view[view.status == status_pick]
            if source_pick != "All": view = view[view.source == source_pick]
            if search: view = view[view.label.str.contains(search, case=False) | view.notes.str.contains(search, case=False)]
            st.dataframe(view[["id", "occurred_at", "source", "label", "confidence", "zone", "track_id", "status", "notes"]], hide_index=True, use_container_width=True)
            st.markdown("#### Review an event")
            selected = st.selectbox("Event ID", df.id.tolist(), format_func=lambda x: f"#{x} · {df.loc[df.id==x, 'source'].iloc[0]} · {df.loc[df.id==x, 'occurred_at'].iloc[0]}")
            record = df[df.id == selected].iloc[0]; c1,c2 = st.columns(2)
            next_status = c1.selectbox("Review status", ["Experimental", "Verified", "Dismissed"], index=["Experimental", "Verified", "Dismissed"].index(record.status))
            notes = c2.text_input("Reviewer notes", value=record.notes)
            if st.button("Save review", type="primary"):
                update_status(db, int(selected), next_status, notes); st.success("Review saved."); st.rerun()
    finally: db.close()

else:
    st.subheader("Detection analytics")
    db = connect(DB_PATH); records = list_incidents(db); db.close()
    if not records: st.info("Analytics will appear after the first zone event is recorded.")
    else:
        df = pd.DataFrame(records); df["occurred_at"] = pd.to_datetime(df.occurred_at, utc=True)
        a,b,c = st.columns(3); a.metric("Total events", len(df)); b.metric("Awaiting review", int((df.status == "Experimental").sum())); c.metric("Verified", int((df.status == "Verified").sum()))
        left,right = st.columns(2)
        by_hour = df.assign(hour=df.occurred_at.dt.hour).groupby("hour").size().rename("Events").reset_index()
        left.plotly_chart(px.bar(by_hour, x="hour", y="Events", title="Events by hour", template="plotly_dark", color_discrete_sequence=["#a77bf4"]), use_container_width=True)
        by_source = df.groupby(["source", "status"]).size().rename("Events").reset_index()
        right.plotly_chart(px.bar(by_source, x="source", y="Events", color="status", barmode="stack", title="Events by source and review status", template="plotly_dark", color_discrete_map={"Experimental":"#bd9aff", "Verified":"#58cfaa", "Dismissed":"#636b84"}), use_container_width=True)
        by_day = df.assign(day=df.occurred_at.dt.date).groupby("day").size().rename("Events").reset_index()
        st.plotly_chart(px.line(by_day, x="day", y="Events", markers=True, title="Event trend", template="plotly_dark", color_discrete_sequence=["#bd9aff"]), use_container_width=True)
