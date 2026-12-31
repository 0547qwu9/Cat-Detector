import cv2
import time
import pygame
import numpy as np
import ncnn
import os

# ==============================
# SETTINGS
# ==============================

CAMERA = "/dev/video0"
NCNN_PARAM = "/home/a0547qwu9/yolov8s.ncnn.param"
NCNN_BIN = "/home/a0547qwu9/yolov8s.ncnn.bin"
SOUND = "/home/a0547qwu9/gas3.wav"

CONFIDENCE = 0.25
CONFIRM_FRAMES = 3
COOLDOWN = 3
IMAGE_SIZE = 640
TARGET_FPS = 4
FRAME_INTERVAL = 1.0 / TARGET_FPS
ZOOM = 1.5

# ==============================
# AUDIO
# ==============================

pygame.mixer.init()
alert = pygame.mixer.Sound(SOUND)

# ==============================
# LOAD NCNN MODEL
# ==============================

print("Loading YOLOv8s NCNN model...")

net = ncnn.Net()
net.opt.use_vulkan_compute = False
net.opt.num_threads = 4

if net.load_param(NCNN_PARAM) != 0:
    raise RuntimeError("Failed to load NCNN parameter file!")

if net.load_model(NCNN_BIN) != 0:
    raise RuntimeError("Failed to load NCNN model file!")

INPUT_NAME = net.input_names()[0]
OUTPUT_NAME = net.output_names()[0]

print("Model loaded successfully!")
print("Input:", INPUT_NAME)
print("Output:", OUTPUT_NAME)

# ==============================
# CAMERA
# ==============================

print("Opening USB camera...")

camera = cv2.VideoCapture(CAMERA, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Cannot open USB camera!")

# ==============================
# ZOOM & CAT DETECTION
# ==============================

def get_zoomed_view(frame, zoom):
    if zoom <= 1.0:
        return frame

    height, width = frame.shape[:2]
    crop_w = int(width / zoom)
    crop_h = int(height / zoom)
    offset_x = (width - crop_w) // 2
    offset_y = (height - crop_h) // 2

    return frame[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ].copy()


def detect_cat(view):
    h, w = view.shape[:2]

    # Letterbox into a square without stretching
    max_dim = max(h, w)
    square = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)

    pad_x = (max_dim - w) // 2
    pad_y = (max_dim - h) // 2

    square[pad_y:pad_y + h, pad_x:pad_x + w] = view

    # Resize and convert BGR to RGB
    mat_in = ncnn.Mat.from_pixels_resize(
        square,
        ncnn.Mat.PixelType.PIXEL_BGR2RGB,
        max_dim,
        max_dim,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    mat_in.substract_mean_normalize(
        [],
        [1 / 255.0, 1 / 255.0, 1 / 255.0]
    )

    # Run inference
    ex = net.create_extractor()
    ex.input(INPUT_NAME, mat_in)

    ret, mat_out = ex.extract(OUTPUT_NAME)

    if ret != 0:
        print("NCNN inference failed:", ret)
        return []

    # Verified output shape: (84, 8400)
    output = np.array(mat_out)
    predictions = output.T

    # YOLOv8 COCO class 15 = cat
    # 4 box values + 15 class values = index 19
    cat_scores = predictions[:, 19]

    mask = cat_scores >= CONFIDENCE
    filtered_preds = predictions[mask]
    filtered_scores = cat_scores[mask]

    boxes = []
    scores = []

    for prediction, confidence in zip(filtered_preds, filtered_scores):
        cx, cy, bw, bh = prediction[:4]

        # Map coordinates back to zoomed camera view
        x = int((cx - bw / 2) * max_dim / IMAGE_SIZE) - pad_x
        y = int((cy - bh / 2) * max_dim / IMAGE_SIZE) - pad_y
        box_w = int(bw * max_dim / IMAGE_SIZE)
        box_h = int(bh * max_dim / IMAGE_SIZE)

        boxes.append([x, y, box_w, box_h])
        scores.append(float(confidence))

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        CONFIDENCE,
        0.45
    )

    if indices is None or len(indices) == 0:
        return []

    indices = np.array(indices).flatten()

    return [
        (boxes[int(i)], scores[int(i)])
        for i in indices
    ]

# ==============================
# MAIN PROGRAM
# ==============================

last_played = 0
last_inference = 0
consecutive_hits = 0

print("\nCAT DETECTOR STARTED (YOLOv8s NCNN 640x640)!")
print("Press Q to quit.\n")

try:
    while True:
        if not camera.grab():
            print("Camera frame unavailable")
            break

        current_time = time.monotonic()

        if current_time - last_inference >= FRAME_INTERVAL:
            ret, frame = camera.retrieve()

            if not ret:
                continue

            # 180-degree rotation
            frame = cv2.flip(frame, -1)

            # Apply zoom before detection and display
            view = get_zoomed_view(frame, ZOOM)

            detections = detect_cat(view)
            last_inference = current_time

            if detections:
                consecutive_hits += 1
            else:
                consecutive_hits = 0

            # Confirm cat before playing alert
            if (
                consecutive_hits >= CONFIRM_FRAMES
                and current_time - last_played >= COOLDOWN
            ):
                print(f"CAT CONFIRMED ({consecutive_hits} frames)!")
                print("Playing gas.mp3!")
                alert.play()
                last_played = current_time

            # Draw detection boxes
            for box, confidence in detections:
                x, y, w, h = box

                cv2.rectangle(
                    view,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    view,
                    f"CAT {confidence:.0%}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                view,
                f"CAT DETECTOR ACTIVE ({ZOOM}x ZOOM - NCNN)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display preview
            vh, vw = view.shape[:2]
            preview_w = 854
            preview_h = int(vh * (preview_w / vw))

            preview = cv2.resize(
                view,
                (preview_w, preview_h)
            )

            cv2.imshow(
                "Live Cat Detection - Press Q to Quit",
                preview
            )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    camera.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
    print("Cat detector stopped.")
