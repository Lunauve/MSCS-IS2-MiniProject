"""Sungka Setup Checker: upload an overhead photo of the board and see which pits are wrong.

Same steps as the evaluated model: align the photo to the reference board (prepare_dataset.py),
crop the 14 pits to 128 x 128, and score them with run N (train_checker_v9.py), averaging the
8 rotations and flips of each crop (as in train_checker_v8.py).

    streamlit run app.py

From a phone on the same network, open the "Network URL" that Streamlit prints.
"""

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from prepare_dataset import PITS, Aligner, load_photo  # noqa: E402 (needs src on the path)

CALIBRATION = ROOT / "data/calibration.json"
MODEL = ROOT / "dataset/full-s01-s05-resplit/full-n.keras"
COUNTS = (6, 7, 8)
COLOURS = {6: "#ff2a3d", 7: "#5a3415", 8: "#b14dff"}  # red: one short, plain wood: right, purple: one extra


@st.cache_resource(show_spinner="Loading the model...")
def load():
    import keras

    import train_checker_v9  # noqa: F401 (registers the density head for loading)

    config = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    boxes = {pit: config[pit] for pit in PITS}
    aligner = Aligner(load_photo(CALIBRATION.parent / config["reference"]), boxes)
    return aligner, boxes, keras.models.load_model(MODEL, compile=False)


def count_pits(model, aligned, boxes):
    rgb = Image.fromarray(aligned[..., ::-1])
    crops = np.stack([np.asarray(ImageOps.pad(rgb.crop(boxes[pit]), (128, 128),
                                              method=Image.Resampling.LANCZOS), dtype=np.float32) / 255
                      for pit in PITS])
    views = np.concatenate([np.rot90(x, k, axes=(1, 2)) for x in (crops, crops[:, :, ::-1]) for k in range(4)])
    p = np.asarray(model(views, training=False)).reshape(8, len(PITS), 3).mean(axis=0)
    return {pit: COUNTS[q.argmax()] for pit, q in zip(PITS, p)}


def board_html(counts):
    """A sungka board: 7 pits on each side and a home at each end. Pits with 6 or 8 glow."""
    pits = []
    for row, cy in (("T", 115), ("B", 255)):
        for i in range(1, 8):
            pit, cx = f"{row}{i}", 220 + (i - 1) * 93.3
            colour = COLOURS[counts[pit]]
            if counts[pit] != 7:
                pits.append(f'<circle class="glow" cx="{cx}" cy="{cy}" r="62" fill="{colour}" filter="url(#blur)"/>')
            pits.append(f'<circle cx="{cx}" cy="{cy}" r="40" fill="url(#hole)" stroke="{colour}" stroke-width="5"/>'
                        f'<text x="{cx}" y="{cy + 10}" class="count">{counts[pit]}</text>'
                        f'<text x="{cx}" y="{cy + 63 if row == "B" else cy - 50}" class="name">{pit}</text>')
    homes = "".join(f'<ellipse cx="{cx}" cy="185" rx="62" ry="125" fill="url(#hole)" stroke="#5a3415" stroke-width="4"/>'
                    f'<text x="{cx}" y="190" class="home">HOME</text>' for cx in (95, 905))
    return f"""
    <style>
      body {{ margin: 0; background: transparent; }}
      .count {{ font: 700 30px sans-serif; fill: #fff; text-anchor: middle; }}
      .name {{ font: 700 15px sans-serif; fill: #3b220e; text-anchor: middle; }}
      .home {{ font: 700 14px sans-serif; fill: #c9a57a; text-anchor: middle; letter-spacing: 2px; }}
      .glow {{ animation: pulse 1.2s ease-in-out infinite; }}
      @keyframes pulse {{ 0%, 100% {{ opacity: .55; }} 50% {{ opacity: 1; }} }}
    </style>
    <svg viewBox="0 0 1000 370" style="width:100%; max-height:100vh; display:block">
      <defs>
        <filter id="blur" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="12"/></filter>
        <radialGradient id="hole" cx="50%" cy="40%" r="60%"><stop offset="0%" stop-color="#4a2c14"/><stop offset="100%" stop-color="#24130a"/></radialGradient>
        <linearGradient id="wood" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#c08a52"/><stop offset="100%" stop-color="#8a5a2c"/></linearGradient>
      </defs>
      <rect x="6" y="25" width="988" height="320" rx="160" fill="url(#wood)" stroke="#5a3415" stroke-width="5"/>
      {homes}{''.join(pits)}
    </svg>"""


st.set_page_config(page_title="Sungka Setup Checker", page_icon="🐚")
st.title("Sungka Setup Checker")
upload = st.file_uploader("Overhead photo of the whole board", type=["jpg", "jpeg", "png"])
if upload:
    aligner, boxes, model = load()
    with st.spinner("Counting shells..."):
        aligned, inliers = aligner.align(load_photo(upload))
    if aligned is None:
        st.error(f"Could not find the board ({inliers}). Retake the photo from directly above.")
        st.stop()
    counts = count_pits(model, aligned, boxes)

    components.html(board_html(counts), height=265)
    wrong = [pit for pit in PITS if counts[pit] != 7]
    if not wrong:
        st.success("Setup looks correct: every pit has 7 shells.")
    for pit in wrong:
        action = "add 1 shell" if counts[pit] == 6 else "remove 1 shell"
        st.markdown(f"- **{pit}** has {counts[pit]} shells, {action}")
