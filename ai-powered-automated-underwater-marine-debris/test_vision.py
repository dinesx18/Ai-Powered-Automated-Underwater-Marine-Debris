from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


# ============================================================
# SETTINGS 
# ============================================================

IMAGE_PATH = Path(
    "sample_images/challenging-side-scan-sonar-test.png"
)



YOLO_MODEL_PATH = Path("models/best.pt")

QWEN_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

# YOLO confidence
CONFIDENCE = 0.10

# Extra area around each detected object
PADDING = 0.15


# ============================================================
# LOAD YOLO
# ============================================================

print("=" * 60)
print("Loading YOLO model...")
print("=" * 60)

if not YOLO_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {YOLO_MODEL_PATH}"
    )

yolo = YOLO(str(YOLO_MODEL_PATH))

print("YOLO classes:")
print(yolo.names)


# ============================================================
# LOAD QWEN
# ============================================================

print("\n" + "=" * 60)
print("Loading Qwen vision model...")
print("=" * 60)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    QWEN_MODEL,
    torch_dtype="auto",
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(QWEN_MODEL)

print("Qwen loaded successfully!")


# ============================================================
# LOAD IMAGE
# ============================================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

image = Image.open(IMAGE_PATH).convert("RGB")

print("\nImage:")
print(IMAGE_PATH)
print("Size:", image.size)


# ============================================================
# YOLO DETECTION
# ============================================================

print("\n" + "=" * 60)
print("Running YOLO detection...")
print("=" * 60)

result = yolo(
    image,
    conf=CONFIDENCE,
    imgsz=1024
)[0]

boxes = result.boxes

print("Objects detected by YOLO:", len(boxes))


# ============================================================
# NO DETECTIONS
# ============================================================

if len(boxes) == 0:
    print("\nNo objects detected.")
    raise SystemExit


# ============================================================
# ALLOWED OBJECT NAMES
# ============================================================

allowed_objects = [
    "net",
    "tire",
    "plastic",
    "barrel",
    "rope",
    "pipe",
    "anchor",
    "chain",
    "metal object",
    "concrete block",
    "bottle",
    "container",
    "fish",
    "aircraft",
    "shipwreck",
]


# ============================================================
# QWEN CLASSIFICATION FUNCTION
# ============================================================

def identify_object(crop, full_image):

    prompt = """
You are an expert in side-scan sonar object identification.

Your job is to identify the REAL PHYSICAL OBJECT inside
the highlighted sonar crop.

The crop is the PRIMARY image.

The full sonar image is only additional context.

IMPORTANT:

Do NOT classify the seabed.

Do NOT classify the background.

Do NOT automatically call something a shipwreck.

Identify the specific physical object whenever possible.

Choose ONLY ONE of these object names:

net
tire
plastic
barrel
rope
pipe
anchor
chain
metal object
concrete block
bottle
container
fish
aircraft
shipwreck

Use visual evidence such as:

- object shape
- geometry
- acoustic shadow
- brightness
- texture
- size
- edges
- sonar return
- surrounding seabed
- object context

Object identification rules:

If it looks like a fishing net:
net

If it looks like a tire:
tire

If it looks like plastic debris:
plastic

If it looks like a barrel:
barrel

If it looks like rope or cable:
rope

If it looks like a pipe:
pipe

If it looks like an anchor:
anchor

If it looks like a chain:
chain

If it looks like metal debris:
metal object

If it looks like a concrete block:
concrete block

If it looks like a bottle:
bottle

If it looks like a container:
container

If it is clearly a fish:
fish

If it is clearly an aircraft:
aircraft

If it is clearly a shipwreck:
shipwreck

NEVER return:

other
unknown
object
debris

Do not give an explanation.

Do not give confidence.

Do not give punctuation.

Return ONLY ONE object name from the allowed list.

Your answer must be exactly one of:

net
tire
plastic
barrel
rope
pipe
anchor
chain
metal object
concrete block
bottle
container
fish
aircraft
shipwreck
"""

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": crop,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    # Create Qwen prompt
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Process image + text
    inputs = processor(
        text=[text],
        images=[crop],
        padding=True,
        return_tensors="pt",
    )

    # Move tensors to model device
    inputs = {
        k: v.to(qwen.device)
        if hasattr(v, "to")
        else v
        for k, v in inputs.items()
    }

    # Generate answer
    with torch.no_grad():

        generated_ids = qwen.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
        )

    # Remove input tokens
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(
            inputs["input_ids"],
            generated_ids
        )
    ]

    # Decode
    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    output = output.strip().lower()

    # Remove accidental punctuation
    output = (
        output
        .replace(".", "")
        .replace(",", "")
        .replace(":", "")
        .replace('"', "")
        .replace("'", "")
        .strip()
    )

    # ========================================================
    # VALIDATE AI ANSWER
    # ========================================================

    if output in allowed_objects:
        return output

    # Try to find an allowed object inside the response
    for object_name in allowed_objects:

        if object_name in output:
            return object_name

    # Never show "other"
    return "identification unavailable"


# ============================================================
# PROCESS EVERY YOLO OBJECT
# ============================================================

print("\n" + "=" * 60)
print("ANALYZING INDIVIDUAL OBJECTS")
print("=" * 60)

image_width, image_height = image.size


for i, box in enumerate(boxes):

    # --------------------------------------------------------
    # YOLO CLASS
    # --------------------------------------------------------

    class_id = int(box.cls[0])

    yolo_confidence = float(box.conf[0])

    yolo_name = result.names[class_id]


    # --------------------------------------------------------
    # BOUNDING BOX
    # --------------------------------------------------------

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    box_width = x2 - x1
    box_height = y2 - y1


    # --------------------------------------------------------
    # ADD PADDING
    # --------------------------------------------------------

    pad_x = box_width * PADDING
    pad_y = box_height * PADDING

    x1 = max(
        0,
        int(x1 - pad_x)
    )

    y1 = max(
        0,
        int(y1 - pad_y)
    )

    x2 = min(
        image_width,
        int(x2 + pad_x)
    )

    y2 = min(
        image_height,
        int(y2 + pad_y)
    )


    # --------------------------------------------------------
    # CROP OBJECT
    # --------------------------------------------------------

    crop = image.crop(
        (x1, y1, x2, y2)
    )


    # --------------------------------------------------------
    # PRINT YOLO RESULT
    # --------------------------------------------------------

    print("\n" + "-" * 60)

    print(
        f"OBJECT #{i + 1}"
    )

    print(
        f"YOLO detection: {yolo_name} "
        f"({yolo_confidence * 100:.1f}%)"
    )

    print(
        f"Bounding box: "
        f"x={x1}, y={y1}, "
        f"x2={x2}, y2={y2}"
    )

    print(
        "Sending object crop to Qwen..."
    )


    # --------------------------------------------------------
    # QWEN OBJECT IDENTIFICATION
    # --------------------------------------------------------

    try:

        ai_name = identify_object(
            crop,
            image
        )

        print(
            "VISION AI:",
            ai_name
        )

    except Exception as e:

        print(
            "VISION AI ERROR:",
            str(e)
        )


    print("-" * 60)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
