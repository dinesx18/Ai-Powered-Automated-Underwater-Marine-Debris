import io
import os
import re
import math
import pandas as pd
import numpy as np
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from ultralytics import YOLO
from openai import OpenAI


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="SeaScan AI — Side-Scan Sonar Object Detection & Location",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# MODEL PATHS
# ============================================================

YOLO_MODEL_PATH = Path("models/best.pt")

# GPT vision model used to name each detected sonar object.
OPENAI_VISION_MODEL = "gpt-5.6-luna"


@st.cache_resource
def load_openai():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def identify_objects_with_gpt(client, crops):
    """
    Identify all detected sonar objects in ONE GPT request.

    Sending all crops from one sonar image together greatly reduces API
    requests compared with making one request per object.
    """
    if client is None:
        return ["GPT unavailable"] * len(crops)

    if not crops:
        return []

    import base64

    content = [{
        "type": "input_text",
        "text": """
You are identifying objects in a SIDE-SCAN SONAR image.

You will receive multiple numbered sonar crops from the SAME sonar image.
For each crop, identify the most specific real-world physical object that
the sonar evidence reasonably supports.

Use the visible object shape AND its sonar shadow/context when available.

Examples include tire, pipe, barrel, drum, anchor, chain, rope, fishing net,
bottle, container, concrete block, metal object, aircraft, shipwreck, fish,
vehicle, boat, cable, debris.

IMPORTANT:
- Do NOT limit yourself to those examples.
- Do NOT force an object into a predefined class.
- Do NOT use "other" as a catch-all.
- Do NOT invent a precise object when the evidence is insufficient.
- If a crop cannot be identified reliably, use exactly: Uncertain
- Return EXACTLY one line for each crop in this format:
1: object name
2: object name
3: object name

Do not add explanations.
""",
    }]

    for index, crop in enumerate(crops, start=1):
        buffer = io.BytesIO()
        crop.convert("RGB").save(buffer, format="JPEG", quality=90)
        image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

        content.append({
            "type": "input_text",
            "text": f"Crop {index}:",
        })
        content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{image_b64}",
            "detail": "high",
        })

    response = client.responses.create(
        model=OPENAI_VISION_MODEL,
        input=[{
            "role": "user",
            "content": content,
        }],
    )

    raw = (response.output_text or "").strip()
    results = ["Uncertain"] * len(crops)

    for match in re.finditer(
        r"(?m)^\s*(\d+)\s*:\s*(.+?)\s*$",
        raw
    ):
        index = int(match.group(1))
        name = match.group(2).strip()
        name = re.sub(r"^[\s\-•*]+", "", name)
        name = re.sub(r"\s+", " ", name)
        if 1 <= index <= len(results) and name:
            results[index - 1] = name

    return results


# ============================================================
# LOAD YOLO MODEL
# ============================================================

@st.cache_resource
def load_yolo():

    if not YOLO_MODEL_PATH.exists():

        st.error(
            f"❌ YOLO model not found:\n\n"
            f"{YOLO_MODEL_PATH}"
        )

        st.stop()

    model = YOLO(
        str(YOLO_MODEL_PATH)
    )

    return model


# ============================================================
# YOLO-ONLY OBJECT IDENTIFICATION
# ============================================================
# Object names come directly from the trained YOLO model.
# ============================================================
# ============================================================
# SIDE-SCAN SONAR SHADOW ANALYSIS
# ============================================================

def _clip01(value):
    return max(0.0, min(1.0, float(value)))


def analyze_shadow(image, box):
    """Heuristic evidence check for a dark, spatially consistent sonar shadow."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, min(x1, w-1)), max(0, min(y1, h-1))
    x2, y2 = max(x1+1, min(x2, w)), max(y1+1, min(y2, h))
    bw, bh = max(4, x2-x1), max(4, y2-y1)
    ring = max(6, int(min(bw,bh)*0.35))
    rx1, ry1, rx2, ry2 = max(0,x1-ring), max(0,y1-ring), min(w,x2+ring), min(h,y2+ring)
    surrounding = gray[ry1:ry2, rx1:rx2]
    mask = np.ones_like(surrounding, dtype=bool)
    mask[y1-ry1:y2-ry1, x1-rx1:x2-rx1] = False
    bg = surrounding[mask]
    if bg.size < 20:
        return {"shadow_detected":False,"shadow_consistency":"LOW","shadow_score":0.0,"shadow_direction":"None"}
    bg_mean, bg_std = float(np.mean(bg)), float(np.std(bg))
    gap = max(2, int(min(bw,bh)*0.04))
    lx, ly = max(8,int(bw*0.9)), max(8,int(bh*0.9))
    candidates=[]
    if x2+gap < w: candidates.append(("right",gray[y1:y2,x2+gap:min(w,x2+gap+lx)]))
    if x1-gap > 0: candidates.append(("left",gray[y1:y2,max(0,x1-gap-lx):x1-gap]))
    if y2+gap < h: candidates.append(("bottom",gray[y2+gap:min(h,y2+gap+ly),x1:x2]))
    if y1-gap > 0: candidates.append(("top",gray[max(0,y1-gap-ly):y1-gap,x1:x2]))
    best=None
    for direction,region in candidates:
        if region.size < 20: continue
        contrast=bg_mean-float(np.mean(region))
        contrast_score=_clip01(contrast/max(12.0,bg_std*1.5))
        dark_fraction=float(np.mean(region < (bg_mean-max(10.0,bg_std*0.75))))
        continuity=_clip01(dark_fraction/0.60)
        score=0.55*contrast_score+0.45*continuity
        item={"direction":direction,"score":score,"contrast":contrast,"dark_fraction":dark_fraction}
        if best is None or score>best["score"]: best=item
    if best is None:
        return {"shadow_detected":False,"shadow_consistency":"LOW","shadow_score":0.0,"shadow_direction":"None"}
    score=float(best["score"])
    detected=score>=0.50 and best["contrast"]>=8.0 and best["dark_fraction"]>=0.25
    if score>=0.70 and best["contrast"]>=14.0: consistency="HIGH"
    elif score>=0.50 and best["contrast"]>=8.0: consistency="MEDIUM"
    else: consistency="LOW"
    return {"shadow_detected":bool(detected),"shadow_consistency":consistency,"shadow_score":score,"shadow_direction":best["direction"] if detected else "None"}


def calculate_detection_reliability(yolo_confidence, shadow_info):
    """Combines YOLO confidence and shadow evidence; not a calibrated probability."""
    yolo=_clip01(float(yolo_confidence)/100.0)
    shadow=float(shadow_info.get("shadow_score",0.0))
    detected=bool(shadow_info.get("shadow_detected",False))
    consistency=shadow_info.get("shadow_consistency","LOW")
    if detected and consistency=="HIGH" and yolo>=0.45: level="HIGH"
    elif detected and consistency=="MEDIUM" and yolo>=0.35: level="MEDIUM"
    elif yolo>=0.75 and consistency in {"MEDIUM","HIGH"}: level="HIGH"
    elif yolo>=0.40: level="MEDIUM"
    else: level="LOW"
    return level,(0.65*yolo+0.35*shadow)*100.0


# ============================================================
# CROP OBJECT
# ============================================================

def crop_object(
    image,
    box,
    padding=30,
):

    x1, y1, x2, y2 = box

    x1 = max(
        0,
        int(x1 - padding),
    )

    y1 = max(
        0,
        int(y1 - padding),
    )

    x2 = min(
        image.width,
        int(x2 + padding),
    )

    y2 = min(
        image.height,
        int(y2 + padding),
    )

    return image.crop(
        (
            x1,
            y1,
            x2,
            y2,
        )
    )


# ============================================================
# DRAW DETECTION BOXES + NON-OVERLAPPING LABELS
# ============================================================

def _rects_overlap(a, b, gap=4):
    """Return True if two rectangles overlap, including a small gap."""
    return not (
        a[2] + gap <= b[0]
        or b[2] + gap <= a[0]
        or a[3] + gap <= b[1]
        or b[3] + gap <= a[1]
    )


def _label_candidates(x1, y1, x2, y2, tw, th, image_w, image_h):
    """
    Candidate label positions are placed OUTSIDE the object box first.
    This prevents the text background from covering the detected object.
    """
    pad = 8
    label_w = tw + 14
    label_h = th + 10

    candidates = [
        # Above the box
        (x1, y1 - label_h - pad),

        # Below the box
        (x1, y2 + pad),

        # Right side
        (x2 + pad, y1),

        # Left side
        (x1 - label_w - pad, y1),

        # Above, aligned to right
        (x2 - label_w, y1 - label_h - pad),

        # Below, aligned to right
        (x2 - label_w, y2 + pad),
    ]

    valid = []

    for lx, ly in candidates:
        lx = int(max(0, min(lx, image_w - label_w)))
        ly = int(max(0, min(ly, image_h - label_h)))

        valid.append(
            (
                lx,
                ly,
                lx + label_w,
                ly + label_h,
            )
        )

    return valid


def draw_annotations(image, detections):
    """
    Draw YOLO boxes and trained YOLO class names.

    IMPORTANT:
    - Labels are placed outside the detected object whenever possible.
    - Labels are checked against previously placed labels.
    - The label will not intentionally cover the object's bounding box.
    - If many objects are close together, the function searches several
      positions before using the least-overlapping position.
    """

    output = image.copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    image_w, image_h = output.size
    placed_labels = []

    # Draw smaller/compact boxes first so the annotation area stays clean.
    ordered = sorted(
        detections,
        key=lambda d: (
            (d["box"][2] - d["box"][0])
            * (d["box"][3] - d["box"][1])
        ),
        reverse=True,
    )

    for detection in ordered:

        x1, y1, x2, y2 = [
            int(v) for v in detection["box"]
        ]

        name = detection.get(
            "name",
            "Unidentified Object",
        )

        confidence = float(
            detection.get("confidence", 0)
        )

        # --------------------------------------------------------
        # OBJECT BOX
        # --------------------------------------------------------

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=(0, 255, 200),
            width=4,
        )

        # --------------------------------------------------------
        # LABEL TEXT
        # --------------------------------------------------------

        label = f"{name} | YOLO {confidence:.0f}%"

        text_box = draw.textbbox(
            (0, 0),
            label,
            font=font,
        )

        text_width = (
            text_box[2] - text_box[0]
        )

        text_height = (
            text_box[3] - text_box[1]
        )

        label_w = text_width + 14
        label_h = text_height + 10

        # --------------------------------------------------------
        # FIND A POSITION THAT DOES NOT COVER THE OBJECT
        # --------------------------------------------------------

        candidates = _label_candidates(
            x1,
            y1,
            x2,
            y2,
            text_width,
            text_height,
            image_w,
            image_h,
        )

        object_rect = (
            x1,
            y1,
            x2,
            y2,
        )

        best_rect = None
        best_score = float("inf")

        for candidate in candidates:

            # Candidate label must not cover the object.
            if _rects_overlap(
                candidate,
                object_rect,
                gap=2,
            ):
                continue

            # Count overlap with labels already placed.
            overlap_score = 0

            for previous in placed_labels:
                if _rects_overlap(
                    candidate,
                    previous,
                    gap=3,
                ):
                    overlap_score += 1

            # Prefer positions with no label overlap.
            if overlap_score == 0:
                best_rect = candidate
                break

            if overlap_score < best_score:
                best_score = overlap_score
                best_rect = candidate

        # --------------------------------------------------------
        # FALLBACK
        # --------------------------------------------------------

        if best_rect is None:

            # Put the label at the top edge of the image.
            best_rect = (
                max(
                    0,
                    min(
                        x1,
                        image_w - label_w,
                    ),
                ),
                0,
                max(
                    0,
                    min(
                        x1,
                        image_w - label_w,
                    ),
                ) + label_w,
                min(
                    image_h,
                    label_h,
                ),
            )

        lx1, ly1, lx2, ly2 = [
            int(v) for v in best_rect
        ]

        # --------------------------------------------------------
        # LABEL BACKGROUND
        # --------------------------------------------------------

        draw.rounded_rectangle(
            [lx1, ly1, lx2, ly2],
            radius=5,
            fill=(0, 105, 95),
        )

        # --------------------------------------------------------
        # LABEL TEXT
        # --------------------------------------------------------

        draw.text(
            (
                lx1 + 7,
                ly1 + 5,
            ),
            label,
            fill="white",
            font=font,
        )

        placed_labels.append(
            (
                lx1,
                ly1,
                lx2,
                ly2,
            )
        )

    return output

# ============================================================

# ============================================================
# SEASCAN AI — EXACT DASHBOARD-STYLE UI
# ============================================================

st.markdown("""
<style>
/* ---------- GLOBAL ---------- */
.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(0, 95, 150, .16), transparent 28%),
        radial-gradient(circle at 92% 12%, rgba(0, 140, 180, .10), transparent 24%),
        #020b14;
    color: #e8f5ff;
}

.block-container {
    max-width: 1540px !important;
    padding: 18px 18px 28px !important;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #04111d;
    border-right: 1px solid rgba(55, 155, 215, .20);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(45, 145, 205, .32) !important;
    background: rgba(4, 19, 31, .82) !important;
    border-radius: 12px !important;
}

/* ---------- HEADER ---------- */
.ss-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 22px;
    margin-bottom: 10px;
}

.ss-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.ss-logo {
    width: 56px;
    height: 56px;
    border: 2px solid #1f8fe0;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #6ed7ff;
    font-size: 29px;
    box-shadow: 0 0 20px rgba(31, 143, 224, .18);
}

.ss-title {
    font-size: 2.05rem;
    line-height: 1;
    font-weight: 800;
    letter-spacing: -.04em;
}

.ss-subtitle {
    margin-top: 7px;
    color: #a9bdca;
    font-size: .94rem;
}

.ss-ready {
    margin-top: 9px;
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid rgba(35, 210, 145, .40);
    background: rgba(35, 210, 145, .09);
    color: #64e7b0;
    font-size: .76rem;
    font-weight: 800;
}

/* ---------- TOP METRICS ---------- */
.ss-top {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1.45fr;
    gap: 10px;
    margin-bottom: 8px;
}

.ss-metric {
    min-height: 72px;
    padding: 11px 14px;
    border: 1px solid rgba(35, 145, 210, .32);
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(7, 28, 44, .94), rgba(4, 16, 28, .96));
}

.ss-metric-label {
    color: #a8bac6;
    font-size: .72rem;
    margin-bottom: 4px;
}

.ss-metric-value {
    color: #f2fbff;
    font-size: 1.18rem;
    font-weight: 800;
}

.ss-metric-small {
    color: #92a9b7;
    font-size: .72rem;
    margin-left: 4px;
}

.ss-gps {
    display: flex;
    justify-content: space-between;
    gap: 15px;
}

.ss-gps-value {
    color: #f2fbff;
    font-size: .95rem;
    font-weight: 700;
}

/* ---------- MAIN GRID ---------- */
.ss-main {
    display: grid;
    grid-template-columns: minmax(0, 2.18fr) minmax(350px, 1fr);
    gap: 12px;
}

.ss-panel {
    border: 1px solid rgba(35, 145, 210, .34);
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(5, 22, 35, .96), rgba(2, 12, 21, .98));
    overflow: hidden;
}

.ss-panel-title {
    padding: 9px 14px;
    font-size: .96rem;
    font-weight: 800;
    color: #eaf8ff;
    border-bottom: 1px solid rgba(35, 145, 210, .23);
}

.ss-sonar-wrap {
    padding: 8px;
    background: #01070c;
}

.ss-sonar-wrap img {
    width: 100%;
    display: block;
    border-radius: 6px;
}

.ss-sonar-caption {
    padding: 7px 12px 9px;
    color: #91a9b7;
    font-size: .72rem;
    text-align: center;
    border-top: 1px solid rgba(35, 145, 210, .16);
}

.ss-object-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 9px 10px 10px;
    background: #03101a;
    border-top: 1px solid rgba(35, 145, 210, .18);
}

.ss-object-name {
    flex: 1 1 145px;
    min-width: 120px;
    padding: 8px 11px;
    border: 1px solid rgba(35, 145, 210, .30);
    border-radius: 7px;
    background: rgba(7, 25, 39, .95);
    font-size: .78rem;
    font-weight: 800;
    text-align: center;
}

.ss-object-name.red {
    color: #ff3a3a;
    border-color: rgba(255, 45, 45, .60);
}

.ss-object-name.green {
    color: #22e878;
    border-color: rgba(25, 225, 110, .55);
}

.ss-object-name.blue {
    color: #1997ff;
    border-color: rgba(25, 145, 255, .60);
}

.ss-object-name.yellow {
    color: #ffd24a;
    border-color: rgba(255, 205, 55, .55);
}

/* ---------- DETECTION CARDS ---------- */
.ss-card {
    margin: 8px;
    padding: 8px;
    border: 1px solid rgba(75, 155, 205, .25);
    border-radius: 9px;
    background: rgba(5, 19, 31, .92);
    display: grid;
    grid-template-columns: 105px minmax(0, 1fr) 28px;
    gap: 10px;
    align-items: center;
}

.ss-card.red { border-color: rgba(255, 45, 45, .78); }
.ss-card.green { border-color: rgba(20, 225, 110, .70); }
.ss-card.blue { border-color: rgba(30, 145, 255, .78); }

.ss-card-img {
    width: 105px;
    height: 82px;
    object-fit: cover;
    border-radius: 3px;
    border: 2px solid #278ee0;
    background: #02070b;
}

.ss-card.red .ss-card-img { border-color: #ff2727; }
.ss-card.green .ss-card-img { border-color: #16d66a; }
.ss-card.blue .ss-card-img { border-color: #168cff; }

.ss-card-name {
    font-size: .98rem;
    font-weight: 850;
    margin-bottom: 5px;
}

.ss-card.red .ss-card-name { color: #ff3131; }
.ss-card.green .ss-card-name { color: #20e878; }
.ss-card.blue .ss-card-name { color: #1596ff; }

.ss-card-line {
    color: #c2d0d9;
    font-size: .72rem;
    line-height: 1.55;
}

.ss-pin {
    font-size: 25px;
    text-align: center;
}
.ss-card.red .ss-pin { color: #ff2929; }
.ss-card.green .ss-pin { color: #19df70; }
.ss-card.blue .ss-pin { color: #188fff; }

/* ---------- MAP ---------- */
.ss-map {
    margin: 8px;
    min-height: 220px;
    position: relative;
    overflow: hidden;
    border-radius: 8px;
    border: 1px solid rgba(75, 155, 205, .25);
    background:
        radial-gradient(circle at 50% 50%, rgba(0, 125, 175, .30), transparent 36%),
        repeating-linear-gradient(0deg, rgba(80, 170, 205, .07) 0 1px, transparent 1px 30px),
        repeating-linear-gradient(90deg, rgba(80, 170, 205, .07) 0 1px, transparent 1px 30px),
        #063047;
}

.ss-map-grid {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(28deg, transparent 48%, rgba(130, 200, 225, .15) 49%, transparent 50%),
        linear-gradient(-20deg, transparent 48%, rgba(130, 200, 225, .10) 49%, transparent 50%);
}

.ss-map-vehicle {
    position: absolute;
    left: 49%;
    top: 52%;
    font-size: 28px;
    transform: translate(-50%, -50%);
}

.ss-route {
    position: absolute;
    height: 1px;
    transform-origin: left center;
    border-top: 1px dashed rgba(220, 240, 248, .75);
}

.ss-marker {
    position: absolute;
    font-size: 21px;
}
.ss-marker.red { color: #ff2b2b; left: 13%; top: 19%; }
.ss-marker.green { color: #19df70; left: 59%; top: 27%; }
.ss-marker.blue { color: #168fff; left: 66%; top: 75%; }

.ss-map-label {
    position: absolute;
    font-size: .68rem;
    font-weight: 700;
    white-space: nowrap;
}
.ss-map-label.red { color: #ff4545; }
.ss-map-label.green { color: #29e980; }
.ss-map-label.blue { color: #27a0ff; }

.ss-north {
    position: absolute;
    right: 11px;
    top: 8px;
    color: white;
    font-size: 18px;
    font-weight: 800;
}

/* ---------- BOTTOM CARDS ---------- */
.ss-bottom {
    display: grid;
    grid-template-columns: 1fr 1.45fr 1.65fr 1.45fr 1.1fr 1.4fr;
    gap: 10px;
    margin-top: 10px;
}

.ss-bottom-card {
    min-height: 105px;
    padding: 10px 12px;
    border: 1px solid rgba(35, 145, 210, .30);
    border-radius: 9px;
    background: linear-gradient(135deg, rgba(5, 22, 35, .95), rgba(2, 12, 21, .98));
}

.ss-bottom-title {
    font-size: .78rem;
    font-weight: 800;
    padding-bottom: 7px;
    margin-bottom: 7px;
    border-bottom: 1px solid rgba(80, 155, 195, .20);
}

.ss-row {
    font-size: .70rem;
    line-height: 1.75;
    color: #c3d2db;
}

.ss-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 7px;
}
.ss-dot.red { background: #ff2020; }
.ss-dot.green { background: #16d96a; }
.ss-dot.blue { background: #178eff; }

.ss-check { color: #22e77d; font-weight: 800; }
.ss-ai-red { color: #ff3434; }
.ss-ai-green { color: #27e978; }
.ss-ai-blue { color: #1a9bff; }

.ss-status-good { color: #22e77d; }
.ss-status-info { color: #62b9e9; }

.ss-threshold {
    height: 8px;
    border-radius: 99px;
    background: #122d3d;
    overflow: hidden;
    margin: 10px 0 7px;
}
.ss-threshold-fill {
    width: 20%;
    height: 100%;
    background: #ffca28;
}

.ss-note {
    color: #8da5b4;
    font-size: .65rem;
    line-height: 1.45;
}

/* ---------- STREAMLIT CLEANUP ---------- */
[data-testid="stImageCaption"] {
    color: #8098a7 !important;
}

div[data-testid="stFileUploader"] {
    border: 1px dashed rgba(55, 160, 215, .42);
    border-radius: 10px;
    background: rgba(5, 24, 38, .65);
    padding: 6px;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 800;
    min-height: 42px;
}

@media (max-width: 1100px) {
    .ss-top, .ss-bottom {
        grid-template-columns: repeat(2, 1fr);
    }
    .ss-main {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## ⚙️ Detection Settings")
    confidence_threshold = st.slider(
        "YOLO Confidence", 0.05, 0.90, 0.15, 0.05
    )
    iou_threshold = st.slider(
        "IoU Threshold", 0.10, 0.90, 0.50, 0.05
    )

    HUMAN_VERIFICATION_THRESHOLD = 20.0

    st.divider()
    st.markdown("### 👤 Verification Rule")
    st.caption(
        f"Below **{HUMAN_VERIFICATION_THRESHOLD:.0f}% YOLO confidence** "
        "→ Human verification needed"
    )

    st.divider()
    st.markdown("### 📍 Sonar / Navigation")
    st.caption("Demo inputs — replace with live GNSS/INS + sonar navigation data.")

    platform_lat = st.number_input(
        "Sonar Latitude", value=13.0820, format="%.6f"
    )
    platform_lon = st.number_input(
        "Sonar Longitude", value=80.2700, format="%.6f"
    )
    platform_heading = st.number_input(
        "Platform Heading (°)", 0.0, 359.9, 312.0, 1.0
    )
    sonar_range = st.number_input(
        "Sonar Range / Side (m)", 10.0, 1000.0, 100.0, 10.0
    )

    st.divider()
    st.markdown("### 🧠 AI Identification")
    st.caption("🎯 YOLO detects the object and creates the bounding box.")
    st.caption("🧠 GPT-5.6 Vision identifies the physical object name.")

# ---------- HEADER ----------
st.markdown("""
<div class="ss-header">
  <div class="ss-brand">
    <div class="ss-logo">◉</div>
    <div>
      <div class="ss-title">SeaScan AI</div>
      <div class="ss-subtitle">Side-Scan Sonar Object Detection &amp; Location</div>
      <span class="ss-ready">● YOLOv8 OBJECT DETECTION READY</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------- TOP METRICS ----------
st.markdown(f"""
<div class="ss-top">
  <div class="ss-metric">
    <div class="ss-metric-label">⚓ Vehicle Depth</div>
    <div class="ss-metric-value">50 m</div>
  </div>

  <div class="ss-metric">
    <div class="ss-metric-label">◉ Sonar Range</div>
    <div class="ss-metric-value">{sonar_range:.0f} m
      <span class="ss-metric-small">(each side)</span>
    </div>
  </div>

  <div class="ss-metric">
    <div class="ss-metric-label">〰 Frequency</div>
    <div class="ss-metric-value">900 kHz</div>
  </div>

  <div class="ss-metric ss-gps">
    <div>
      <div class="ss-metric-label">📍 Vehicle Position (GPS)</div>
      <div class="ss-gps-value">Lat: {platform_lat:.4f}° N</div>
      <div class="ss-gps-value">Lon: {platform_lon:.4f}° E</div>
    </div>
    <div style="text-align:center">
      <div class="ss-metric-label">Heading</div>
      <div class="ss-metric-value">{platform_heading:.0f}°</div>
      <div style="font-size:.65rem;color:#8ea6b4">W &nbsp; N &nbsp; E &nbsp; S</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------- UPLOAD ----------
st.markdown("### 📤 Upload Side-Scan Sonar Image")
uploaded_files = st.file_uploader(
    "Select one or more sonar images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if not uploaded_files:
    st.info("👆 Upload one or more sonar images to begin.")
    st.markdown(
        '<div class="ss-note">Dashboard flow: Sonar Image → YOLO → '
        'Shadow Validation → Qwen → Target Location</div>',
        unsafe_allow_html=True
    )
    st.stop()

st.caption(f"📁 {len(uploaded_files)} image(s) selected")

run_button = st.button(
    "🚀 RUN AI DETECTION",
    type="primary",
    use_container_width=True,
)

if not run_button:
    st.info("Click **RUN AI DETECTION** to process the uploaded sonar image(s).")
    st.stop()

with st.spinner("Loading YOLOv8 model..."):
    yolo_model = load_yolo()

all_results = []

# ---------- GEOLOCATION HELPERS ----------
def destination_point(lat, lon, bearing_deg, distance_m):
    radius = 6371008.8
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    bearing = math.radians(bearing_deg)
    angular_distance = distance_m / radius

    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular_distance)
        + math.cos(lat1) * math.sin(angular_distance) * math.cos(bearing)
    )
    lon2 = lon1 + math.atan2(
        math.sin(bearing) * math.sin(angular_distance) * math.cos(lat1),
        math.cos(angular_distance) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), ((math.degrees(lon2) + 540) % 360) - 180


def estimate_target_location(
    image_width, box, platform_lat, platform_lon,
    platform_heading, max_range
):
    x1, _, x2, _ = box
    center_x = (float(x1) + float(x2)) / 2.0
    image_center = image_width / 2.0
    normalized = (center_x - image_center) / max(image_center, 1.0)

    side = "starboard" if normalized >= 0 else "port"
    distance_m = max(2.0, min(abs(normalized) * max_range, max_range))

    if side == "port":
        bearing = (platform_heading - 90.0) % 360.0
    else:
        bearing = (platform_heading + 90.0) % 360.0

    target_lat, target_lon = destination_point(
        platform_lat, platform_lon, bearing, distance_m
    )

    return {
        "latitude": target_lat,
        "longitude": target_lon,
        "distance_m": distance_m,
        "bearing": bearing,
        "side": side,
    }


def color_class(index):
    return ["red", "green", "blue"][(index - 1) % 3]


# ---------- HUMAN VERIFICATION PDF ----------
def make_human_verification_pdf(image, detection, image_filename, object_number):
    """
    Create a one-page PDF report using PIL only.
    No reportlab/external PDF package is required.
    """
    from io import BytesIO

    page_w, page_h = 1240, 1754
    page = Image.new("RGB", (page_w, page_h), "white")
    draw = ImageDraw.Draw(page)

    try:
        title_font = ImageFont.truetype("arial.ttf", 42)
        heading_font = ImageFont.truetype("arialbd.ttf", 28)
        body_font = ImageFont.truetype("arial.ttf", 22)
        small_font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        title_font = ImageFont.load_default()
        heading_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    name = str(detection.get("name", "Unidentified Object"))
    confidence = float(detection.get("confidence", 0.0))
    loc = detection.get("location", {})
    yolo_class = str(detection.get("yolo_class", "unknown"))
    shadow = "YES" if detection.get("shadow_detected") else "NO"
    reliability = str(detection.get("reliability", "LOW"))

    # Header
    draw.text((55, 45), "SeaScan AI - Human Verification Report",
              fill="#0b3550", font=title_font)
    draw.line((55, 112, page_w - 55, 112), fill="#1d6f9f", width=3)

    draw.text((55, 140), f"Object {object_number}: {name}",
              fill="#111111", font=heading_font)

    y = 195
    details = [
        f"Source image: {image_filename}",
        f"YOLO confidence: {confidence:.1f}%",
        "Decision: HUMAN VERIFICATION REQUIRED",
        f"YOLO class: {yolo_class}",
        f"Detection reliability: {reliability}",
        f"Shadow detected: {shadow}",
        f"Latitude: {float(loc.get('latitude', 0.0)):.6f}°",
        f"Longitude: {float(loc.get('longitude', 0.0)):.6f}°",
        f"Range: {float(loc.get('distance_m', 0.0)):.1f} m",
        f"Bearing: {float(loc.get('bearing', 0.0)):.1f}°",
        f"Side: {str(loc.get('side', 'unknown')).title()}",
    ]

    for line in details:
        fill = "#b00020" if "Decision:" in line else "#222222"
        draw.text((55, y), line, fill=fill, font=body_font)
        y += 37

    draw.rounded_rectangle(
        (50, y + 15, page_w - 50, y + 120),
        radius=12,
        fill="#fff3f3",
        outline="#e34b4b",
        width=3
    )
    draw.text(
        (70, y + 32),
        "Recommended Action:",
        fill="#a40000",
        font=heading_font
    )
    draw.text(
        (70, y + 73),
        "Human verification is required because YOLO confidence is below 20%.",
        fill="#4a1111",
        font=small_font
    )

    # Object crop
    crop = detection.get("crop")
    if crop is not None:
        crop = crop.convert("RGB")
        crop.thumbnail((480, 330))
        crop_x = 680
        crop_y = 145
        page.paste(crop, (crop_x, crop_y))
        draw.rectangle(
            (crop_x - 3, crop_y - 3, crop_x + crop.width + 3, crop_y + crop.height + 3),
            outline="#1d6f9f",
            width=3
        )
        draw.text((crop_x, crop_y + crop.height + 12),
                  "Detected Object Crop",
                  fill="#333333", font=small_font)

    # Original sonar image
    original = image.convert("RGB").copy()
    original.thumbnail((1120, 700))

    box_top = 760
    draw.text((55, box_top), "Original Sonar Image",
              fill="#0b3550", font=heading_font)

    img_x = (page_w - original.width) // 2
    img_y = box_top + 55
    page.paste(original, (img_x, img_y))

    draw.rectangle(
        (img_x - 2, img_y - 2,
         img_x + original.width + 2,
         img_y + original.height + 2),
        outline="#1d6f9f",
        width=2
    )

    draw.text(
        (55, page_h - 45),
        "SeaScan AI | YOLOv8 object detection + sonar analysis",
        fill="#666666",
        font=small_font
    )

    pdf_buffer = BytesIO()
    page.save(pdf_buffer, format="PDF", resolution=150.0)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


human_verification_cases = []

# ---------- PROCESS EACH IMAGE ----------
for image_number, uploaded_file in enumerate(uploaded_files, start=1):

    image_data = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")

    with st.spinner(f"🎯 YOLO scanning image {image_number}..."):
        yolo_result = yolo_model(
            image,
            conf=confidence_threshold,
            iou=iou_threshold,
            imgsz=1024,
            max_det=100,
            verbose=False,
        )[0]

    detections = []

    if yolo_result.boxes is not None:
        for box in yolo_result.boxes:
            coordinates = box.xyxy[0].cpu().tolist()
            class_id = int(box.cls[0].cpu().item())
            confidence = float(box.conf[0].cpu().item())
            yolo_name = yolo_model.names.get(class_id, "unknown")

            detections.append({
                "box": coordinates,
                "confidence": confidence * 100,
                "yolo_class": yolo_name,
                "name": "Unidentified Object",
            })

    # Duplicate / nested box filtering
    def box_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def containment_ratio(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        smaller_area = min(area_a, area_b)
        return intersection / smaller_area if smaller_area > 0 else 0.0

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    filtered_detections = []
    for candidate in detections:
        duplicate = False
        for kept in filtered_detections:
            if (
                box_iou(candidate["box"], kept["box"]) >= 0.35
                or containment_ratio(candidate["box"], kept["box"]) >= 0.70
            ):
                duplicate = True
                break
        if not duplicate:
            filtered_detections.append(candidate)

    detections = filtered_detections

    for detection in detections:
        shadow = analyze_shadow(image, detection["box"])
        reliability, score = calculate_detection_reliability(
            detection["confidence"], shadow
        )

        location = estimate_target_location(
            image.width,
            detection["box"],
            platform_lat,
            platform_lon,
            platform_heading,
            sonar_range,
        )

        detection.update({
            "shadow_detected": shadow["shadow_detected"],
            "shadow_consistency": shadow["shadow_consistency"],
            "shadow_score": shadow["shadow_score"],
            "shadow_direction": shadow["shadow_direction"],
            "reliability": reliability,
            "reliability_score": score,
            "location": location,
        })

    if not detections:
        st.warning("⚠️ YOLO did not detect any object in this image.")
        continue

    # ---------- CROP + GPT VISION OBJECT NAMING ----------
    # YOLO finds all objects first. Then ALL crops from this sonar image
    # are sent to GPT in ONE API request instead of one request per object.
    openai_client = load_openai()

    if openai_client is None:
        st.error(
            "OPENAI_API_KEY is not set. GPT object naming cannot run. "
            "Set the environment variable and restart Streamlit."
        )
        st.stop()

    crops = []
    for detection in detections:
        crops.append(crop_object(image, detection["box"], padding=30))

    try:
        with st.spinner(
            f"🧠 GPT identifying {len(crops)} object(s) in one request..."
        ):
            gpt_names = identify_objects_with_gpt(
                openai_client,
                crops,
            )
    except Exception as exc:
        gpt_names = ["GPT Error"] * len(detections)
        st.warning(f"GPT batch naming failed: {exc}")

    for detection, crop, gpt_name in zip(detections, crops, gpt_names):
        detection["name"] = gpt_name
        detection["crop"] = crop

        if detection["confidence"] < HUMAN_VERIFICATION_THRESHOLD:
            detection["human_verification"] = True
            detection["recommended_action"] = "Human verification needed"
        else:
            detection["human_verification"] = False
            detection["recommended_action"] = "No human verification required"



    # Save every object that requires human verification for the final
    # bottom-of-page review section and individual PDF download.
    for object_number, detection in enumerate(detections, start=1):
        if detection.get("human_verification", False):
            human_verification_cases.append({
                "image": image.copy(),
                "image_filename": uploaded_file.name,
                "object_number": object_number,
                "detection": detection,
            })

    # GPT Vision names are attached to the YOLO detections.
    annotated_image = draw_annotations(image, detections)

    # ---------- MAIN DASHBOARD ----------
    # IMPORTANT: Do not open/close a large HTML grid around Streamlit widgets.
    # Streamlit renders widgets outside raw HTML containers, which previously
    # created the two empty duplicate panels visible in the browser.
    # Use native columns as the dashboard grid instead.
    left_col, right_col = st.columns([2.18, 1], gap="small")

    with left_col:
        st.markdown(
            '<div class="ss-panel"><div class="ss-panel-title">'
            'Side-Scan Sonar Image (with Detected Objects &amp; Location)'
            '</div><div class="ss-sonar-wrap">',
            unsafe_allow_html=True
        )
        st.image(annotated_image, use_container_width=True)
        # Distance / sonar orientation line
        st.markdown(
            f'</div><div class="ss-sonar-caption">'
            f'Port (Left) Side &nbsp;&nbsp;&nbsp; '
            f'← {sonar_range:.0f} m &nbsp;&nbsp; | &nbsp; Nadir (Center) &nbsp; | &nbsp; '
            f'{sonar_range:.0f} m → &nbsp;&nbsp;&nbsp; Starboard (Right) Side'
            f'</div>',
            unsafe_allow_html=True
        )

        # Object names requested directly BELOW the sonar image.
        object_strip = []
        for index, detection in enumerate(detections, start=1):
            cls = color_class(index)
            object_strip.append(
                f'<div class="ss-object-name {cls}">'
                f'🎯 {detection["name"]} '
                f'<span style="opacity:.72">({detection["confidence"]:.0f}%)</span>'
                f'</div>'
            )

        st.markdown(
            '<div class="ss-object-strip">'
            + ''.join(object_strip)
            + '</div></div>',
            unsafe_allow_html=True
        )

    with right_col:
        st.markdown(
            '<div class="ss-panel"><div class="ss-panel-title">'
            'Detected Objects &amp; Location</div>',
            unsafe_allow_html=True
        )

        for index, detection in enumerate(detections, start=1):
            cls = color_class(index)
            loc = detection["location"]
            name = detection["name"]
            confidence = detection["confidence"]

            crop = detection["crop"]
            import base64
            import io as _io
            _buf = _io.BytesIO()
            crop.save(_buf, format="PNG")
            crop_b64 = base64.b64encode(_buf.getvalue()).decode("ascii")

            st.markdown(f"""
            <div class="ss-card {cls}">
              <img class="ss-card-img" src="data:image/png;base64,{crop_b64}">
              <div>
                <div class="ss-card-name">{name}</div>
                <div class="ss-card-line">Latitude: &nbsp; {loc["latitude"]:.4f}° N</div>
                <div class="ss-card-line">Longitude: &nbsp; {loc["longitude"]:.4f}° E</div>
                <div class="ss-card-line">Distance: &nbsp; {loc["distance_m"]:.1f} m</div>
                <div class="ss-card-line">Bearing: &nbsp; {loc["bearing"]:.0f}° ({loc["side"]})</div>
                <div class="ss-card-line">Confidence: &nbsp; {confidence:.0f}%</div>
              </div>
              <div class="ss-pin">📍</div>
            </div>
            """, unsafe_allow_html=True)

        # Map view — plot the ACTUAL calculated target coordinates.
        # Marker positions are derived from each target's bearing + range,
        # relative to the sonar platform at the center of the map.
        map_items = []
        map_radius = max(float(sonar_range), 1.0)

        for i, detection in enumerate(detections, start=1):
            cls = color_class(i)
            loc = detection["location"]
            name = str(detection.get("name", "Object"))
            distance = float(loc.get("distance_m", 0.0))
            bearing = math.radians(float(loc.get("bearing", platform_heading)))

            # Local ENU approximation: bearing 0 = north, 90 = east.
            east_m = distance * math.sin(bearing)
            north_m = distance * math.cos(bearing)

            # Keep the marker inside the map while preserving its direction
            # and relative distance from the vehicle.
            x_pct = 50.0 + (east_m / map_radius) * 40.0
            y_pct = 50.0 - (north_m / map_radius) * 40.0
            x_pct = max(7.0, min(93.0, x_pct))
            y_pct = max(9.0, min(91.0, y_pct))

            # Dashed route from the sonar/platform to this exact target.
            dx = x_pct - 50.0
            dy = y_pct - 50.0
            line_len = math.sqrt(dx * dx + dy * dy)
            line_angle = math.degrees(math.atan2(dy, dx))

            map_items.append(
                f'<div class="ss-route" style="left:50%;top:50%;'
                f'width:{line_len:.2f}%;transform:rotate({line_angle:.2f}deg)"></div>'
                f'<div class="ss-marker {cls}" style="left:{x_pct:.2f}%;top:{y_pct:.2f}%">📍</div>'
                f'<div class="ss-map-label {cls}" style="left:{max(3,x_pct+3):.2f}%;'
                f'top:{max(2,y_pct-7):.2f}%">'
                f'{name}<br><span style="font-weight:500;color:#b8ceda">'
                f'{loc["latitude"]:.6f}° N, {loc["longitude"]:.6f}° E</span></div>'
            )

        st.markdown(
            '<div class="ss-panel-title">Object Locations (Map View)</div>'
            '<div class="ss-map">'
            '<div class="ss-map-grid"></div>'
            '<div class="ss-north">N<br>▲</div>'
            '<div class="ss-map-vehicle">⛴</div>'
            + ''.join(map_items) +
            '</div></div>',
            unsafe_allow_html=True
        )

    # ---------- BOTTOM INFORMATION ----------
    total_objects = len(detections)
    # IMPORTANT:
    # Detection Summary confidence counts must use RAW YOLO confidence.
    # Do NOT use the shadow/reliability level here because a detection can
    # have HIGH reliability from shadow evidence while its YOLO confidence
    # is still below 70%.
    high_count = sum(
        float(d.get("confidence", 0)) >= 70.0
        for d in detections
    )
    low_count = sum(
        float(d.get("confidence", 0)) < HUMAN_VERIFICATION_THRESHOLD
        for d in detections
    )

    ai_lines = ""
    action_lines = ""
    for index, detection in enumerate(detections, start=1):
        cls = color_class(index)
        ai_lines += (
            f'<div class="ss-row ss-ai-{cls}">● {detection["name"]}</div>'
        )
        # Human verification is determined ONLY from raw YOLO confidence.
        # Every detected object is shown in Recommended Action.
        confidence = float(detection.get("confidence", 0.0))

        if confidence < HUMAN_VERIFICATION_THRESHOLD:
            action_lines += (
                f'<div class="ss-row" style="color:#ff4b4b;">'
                f'⚠ <b>{detection["name"]}</b>: Human Verification Needed '
                f'({confidence:.0f}%)</div>'
            )
        else:
            action_lines += (
                f'<div class="ss-row ss-check">'
                f'✓ <b>{detection["name"]}</b>: No Human Verification Needed '
                f'({confidence:.0f}%)</div>'
            )

    st.markdown(f"""
    <div class="ss-bottom">

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">Legend</div>
        <div class="ss-row"><span class="ss-dot red"></span>Ship Wreck</div>
        <div class="ss-row"><span class="ss-dot green"></span>Barrel</div>
        <div class="ss-row"><span class="ss-dot blue"></span>Debris</div>
      </div>

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">Detection Summary</div>
        <div class="ss-row">🟢 Total Objects Detected &nbsp; <b>{total_objects}</b></div>
        <div class="ss-row">🟢 High Confidence (≥ 70%) &nbsp; <b>{high_count}</b></div>
        <div class="ss-row">🔴 Low Confidence (&lt; 20%) &nbsp; <b>{low_count}</b></div>
        <div style="margin-top:7px;border-top:1px solid rgba(80,155,195,.18);padding-top:5px;">
          {''.join(
              f'<div class="ss-row" style="color:{"#ff4b4b" if float(d["confidence"]) < HUMAN_VERIFICATION_THRESHOLD else "#22e77d"};">'
              f'{"⚠" if float(d["confidence"]) < HUMAN_VERIFICATION_THRESHOLD else "✓"} '
              f'<b>{d["name"]}</b> — '
              f'{"Human Verification Needed" if float(d["confidence"]) < HUMAN_VERIFICATION_THRESHOLD else "No Human Verification Needed"} '
              f'({float(d["confidence"]):.0f}%)</div>'
              for d in detections
          )}
        </div>
      </div>

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">AI Identification (GPT-5.6 Vision)</div>
        {ai_lines}
      </div>

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">Recommended Action</div>
        {action_lines}
      </div>

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">System Status</div>
        <div class="ss-row ss-status-good">◉ Sonar: Online</div>
        <div class="ss-row ss-status-good">◉ GPS: Online</div>
        <div class="ss-row ss-status-good">◉ AI Model: Ready</div>
        <div class="ss-row ss-status-info">◷ Last Update: Live</div>
      </div>

      <div class="ss-bottom-card">
        <div class="ss-bottom-title">Confidence Threshold</div>
        <div class="ss-row">Applies to <b>ALL detected objects</b></div>
        <div class="ss-row">Threshold: <b>{HUMAN_VERIFICATION_THRESHOLD:.0f}% YOLO</b></div>
        <div class="ss-threshold">
          <div class="ss-threshold-fill"
               style="width:{HUMAN_VERIFICATION_THRESHOLD:.0f}%"></div>
        </div>
        <div class="ss-row">Below {HUMAN_VERIFICATION_THRESHOLD:.0f}% → <b>Human Verification Needed</b></div>
        <div class="ss-row">≥ {HUMAN_VERIFICATION_THRESHOLD:.0f}% → <b>No Human Verification Needed</b></div>
      </div>

    </div>
    """, unsafe_allow_html=True)

    all_results.append({
        "filename": uploaded_file.name,
        "detections": detections,
    })


# ============================================================
# HUMAN VERIFICATION REQUIRED - FINAL BOTTOM SECTION
# ============================================================

if human_verification_cases:
    st.divider()

    st.markdown(
        '<div class="section-title">👤 Human Verification Required</div>',
        unsafe_allow_html=True
    )

    st.warning(
        f"{len(human_verification_cases)} detected object(s) need human verification "
        f"because their raw YOLO confidence is below {HUMAN_VERIFICATION_THRESHOLD:.0f}%."
    )

    for case_index, case in enumerate(human_verification_cases, start=1):
        detection = case["detection"]
        name = detection.get("name", "Unidentified Object")
        confidence = float(detection.get("confidence", 0.0))
        loc = detection.get("location", {})

        pdf_bytes = make_human_verification_pdf(
            case["image"],
            detection,
            case["image_filename"],
            case["object_number"],
        )

        left, middle, right = st.columns([1.0, 1.8, 1.0], gap="large")

        with left:
            st.image(
                detection.get("crop"),
                caption=f"Object {case['object_number']} - {name}",
                use_container_width=True
            )

        with middle:
            st.markdown(f"### ⚠️ {name}")
            st.markdown(
                f"**YOLO Confidence:** {confidence:.1f}%  \n"
                f"**Required Action:** Human Verification Needed  \n"
                f"**Source Image:** {case['image_filename']}  \n"
                f"**Latitude:** {float(loc.get('latitude', 0.0)):.6f}°  \n"
                f"**Longitude:** {float(loc.get('longitude', 0.0)):.6f}°"
            )

        with right:
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name=(
                    f"SeaScan_Human_Verification_"
                    f"{case['object_number']}_{re.sub(r'[^A-Za-z0-9_-]+', '_', name)}.pdf"
                ),
                mime="application/pdf",
                key=f"human_verification_pdf_{case_index}",
                use_container_width=True,
            )

# ============================================================
# FINAL SUMMARY
# ============================================================

if all_results:
    st.divider()

    total_objects = sum(
        len(result["detections"]) for result in all_results
    )
    # Mission "High Confidence" count = raw YOLO confidence >= 70%.
    high_count = sum(
        1
        for result in all_results
        for detection in result["detections"]
        if float(detection.get("confidence", 0)) >= 70.0
    )
    human_count = sum(
        1
        for result in all_results
        for detection in result["detections"]
        if detection.get("human_verification", False)
    )

    st.markdown(
        f"""
        <div class="ss-panel" style="padding:14px 16px;">
          <div class="ss-panel-title" style="border:0;padding:0 0 8px;">
            Mission Detection Summary
          </div>
          <div class="ss-row">
            Images: <b>{len(all_results)}</b> &nbsp; | &nbsp;
            Objects: <b>{total_objects}</b> &nbsp; | &nbsp;
            High Reliability: <b>{high_count}</b> &nbsp; | &nbsp;
            Human Verification: <b>{human_count}</b>
          </div>
          <div class="ss-note" style="margin-top:8px;">
            Geolocation shown in this dashboard is demo/estimated unless
            synchronized GNSS/INS, towfish position/layback, altitude,
            slant range and sonar navigation timing are supplied.
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()
st.caption(
    "🌊 SeaScan AI • YOLOv8 Object Detection + "
    "Sonar Shadow Validation + Target Geolocation"
)
