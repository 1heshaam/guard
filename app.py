"""SkyGuard OpenSet - image and video demo for Hugging Face Spaces."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from skyguard import STATUS_LABEL, SkyGuard

MAX_VIDEO_FRAMES = 48          # keep a run comfortably under a few seconds

st.set_page_config(page_title="SkyGuard OpenSet", page_icon="🛰️", layout="wide")


@st.cache_resource
def load_model():
    return SkyGuard()


def verdict_block(score, container=st):
    if score.status == "known_normal_object":
        container.success(STATUS_LABEL[score.status])
    elif score.status == "uncertain_normal_object":
        container.warning(STATUS_LABEL[score.status])
    else:
        container.error(STATUS_LABEL[score.status])

    c1, c2, c3 = container.columns(3)
    c1.metric("Closest known class", score.label)
    c2.metric("Novelty distance", f"{score.distance:.4f}",
              f"threshold {score.threshold:.4f}", delta_color="off")
    c3.metric("Confidence", f"{score.prob:.1%}", f"margin {score.margin:.1%}",
              delta_color="off")

    container.caption("Distance relative to the class threshold "
                      "(1.0 = exactly on the boundary)")
    container.progress(min(score.novelty_ratio / 2.0, 1.0))

    with container.expander("Top class matches"):
        for label, p in score.top3:
            st.write(f"- **{label}** {p:.1%}")


def sample_video_frames(path, max_frames=MAX_VIDEO_FRAMES):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total <= 0:                       # some containers do not report a count
        frames, idx = [], 0
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append((idx / fps, f))
            idx += 1
        cap.release()
        return frames, fps

    picks = np.linspace(0, max(total - 1, 0), min(max_frames, total)).astype(int)
    frames = []
    for i in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append((i / fps, f))
    cap.release()
    return frames, fps


st.title("🛰️ SkyGuard OpenSet")
st.subheader("Drone detection by novelty rejection - no drones in training")

st.markdown(
    "This model is trained **only** on normal sky categories: aircraft, birds, "
    "helicopters, cloud/empty sky, and blur artefacts. It has never seen a drone. "
    "Anything that does not match the learned normal sky is flagged as an "
    "**unknown aerial object**."
)

with st.sidebar:
    st.header("Measured performance")
    st.caption("Held-out test set, single evaluation pass. Thresholds frozen.")
    st.metric("Accuracy (known classes)", "94.85%", "n = 388", delta_color="off")
    st.metric("Drone detection rate", "72.3%", "n = 787", delta_color="off")
    st.metric("False alarms on known sky", "17.0%", "1 in 6", delta_color="off")
    st.metric("Open-set AUC", "0.837", delta_color="off")

    st.divider()
    st.subheader("Read this before trusting a result")
    st.markdown(
        "- **17% of ordinary sky images are flagged.** False alarms are common.\n"
        "- **27.7% of drones are missed** — over half of those are absorbed by "
        "the `helicopter` class.\n"
        "- The model classifies the **whole frame**. A small object in a large "
        "frame barely moves the score, so close-cropped images work far better.\n"
        "- Trained on ~1,900 images. The decision boundary is soft."
    )
    st.divider()
    st.caption("ResNet-18 (ImageNet, frozen) + linear probe. Novelty = cosine "
               "distance to class-mean centroid, threshold at the 0.90 quantile "
               "of validation distances, plus a softmax confidence/margin stage.")

model = load_model()

uploaded = st.file_uploader(
    "Upload an image or a short video",
    type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "mov", "avi", "mkv"],
)

if uploaded is None:
    st.info("Upload a sky image or a short clip to begin. "
            "Close-cropped shots of a single object give the clearest result.")
    st.stop()

suffix = Path(uploaded.name).suffix.lower()
is_video = suffix in {".mp4", ".mov", ".avi", ".mkv"}

if not is_video:
    image = Image.open(uploaded)
    left, right = st.columns([1, 1])
    left.image(image, caption=uploaded.name, use_container_width=True)
    with st.spinner("Scoring..."):
        score = model.score(image)
    verdict_block(score, right)

else:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    st.video(tmp_path)

    with st.spinner(f"Sampling up to {MAX_VIDEO_FRAMES} frames and scoring..."):
        frames, fps = sample_video_frames(tmp_path)

    if not frames:
        st.error("Could not read that video. Try an MP4 (H.264).")
        st.stop()

    results = []
    progress = st.progress(0.0)
    for i, (t, bgr) in enumerate(frames):
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        results.append((t, bgr, model.score(pil)))
        progress.progress((i + 1) / len(frames))
    progress.empty()

    flagged = [r for r in results if r[2].is_flagged]
    st.write(f"### Scored {len(results)} frames "
             f"({flagged and len(flagged) or 0} flagged)")

    if flagged:
        st.error(f"UNKNOWN AERIAL OBJECT in {len(flagged)}/{len(results)} "
                 f"sampled frames ({len(flagged)/len(results):.0%})")
    else:
        st.success(f"No unknown object flagged in {len(results)} sampled frames")

    st.caption("Novelty ratio per frame - above 1.0 the distance gate fires")
    st.line_chart(
        {"novelty ratio": [r[2].novelty_ratio for r in results],
         "threshold": [1.0] * len(results)},
    )

    worst = max(results, key=lambda r: r[2].novelty_ratio)
    st.write("### Most anomalous frame")
    left, right = st.columns([1, 1])
    left.image(cv2.cvtColor(worst[1], cv2.COLOR_BGR2RGB),
               caption=f"t = {worst[0]:.2f}s", use_container_width=True)
    verdict_block(worst[2], right)

    with st.expander("Per-frame detail"):
        st.dataframe(
            {
                "time (s)": [round(r[0], 2) for r in results],
                "closest class": [r[2].label for r in results],
                "distance": [round(r[2].distance, 4) for r in results],
                "threshold": [round(r[2].threshold, 4) for r in results],
                "status": [r[2].status for r in results],
            },
            use_container_width=True,
        )

    st.caption("Frames are sampled evenly across the clip, not scored at full "
               "frame rate. Each frame is classified independently - there is no "
               "temporal smoothing and no object detection.")
