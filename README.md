# Real Time Ambulance Detection using YOLOv8

**Authors:** Mohammed Nishadh S, Mohammed Abraar Sheriff

This project detects **ambulances** from traffic camera footage using **YOLOv8**, and can optionally control a **4-lane Arduino traffic signal** via serial commands for ambulance priority.

## Project highlights

- **Single-class detection:** `ambulance`
- **Training:** `train.py` (Ultralytics YOLOv8)
- **Preprocess / dataset build:** `preprocess_image.py`, `frame_extraction.py`
- **Inference:**
  - Single image: `infer_image.py`
  - **4-lane junction video (L1–L4) + tracking IDs + optional Arduino control:** `infer_video.py`
- **Traffic simulation (optional):** `traffic_simulation.py` (Pygame + YOLO)
- **Arduino sketch:** `traffic_signal_arduino.ino`

## Folder structure (expected)

```text
Main/
├─ datasets/
│  ├─ images/
│  │  ├─ train/
│  │  ├─ val/
│  │  └─ test/               # optional
│  └─ labels/
│     ├─ train/
│     ├─ val/
│     └─ test/               # optional
├─ runs/                     # created by training/inference
├─ data.yaml
├─ preprocess_image.py
├─ frame_extraction.py
├─ train.py
├─ infer_image.py
├─ infer_video.py
├─ traffic_simulation.py
├─ traffic_signal_arduino.ino
├─ CONNECTION_GUIDE.md
├─ ARDUINO_CONNECTION_GUIDE.md
└─ README.md
```

## Requirements

### Software

- **Python 3.8+** (recommended: 3.10+)
- (Optional) **NVIDIA GPU + CUDA** for faster training
- **Arduino IDE** for uploading `traffic_signal_arduino.ino`

### Python dependencies

Install with pip:

```bash
pip install ultralytics opencv-python numpy pyserial pygame
```

Notes:
- `pyserial` is required if you use `infer_video.py --arduino-port COMx`.
- `pygame` is only required for `traffic_simulation.py`.

## Dataset configuration (`data.yaml`)

This repo uses a standard Ultralytics YOLO dataset layout:

- Dataset root: `./datasets`
- Train images: `datasets/images/train`
- Val images: `datasets/images/val`
- (Optional) Test images: `datasets/images/test`
- Labels must match image filenames (YOLO txt format).

`data.yaml` in this repo is already configured for 1 class:

- `nc: 1`
- `names: ['ambulance']`

## Preprocessing & dataset preparation

### 1) Extract frames from video (build images)

Use `frame_extraction.py` to extract frames from traffic camera videos:

```bash
# Extract training frames (default: every 30th frame)
python frame_extraction.py "path\to\train_video.mp4" "datasets/images/train"

# Extract more frames (every 10th frame)
python frame_extraction.py "path\to\train_video.mp4" "datasets/images/train" --interval 10

# Extract validation frames from a different video (recommended)
python frame_extraction.py "path\to\val_video.mp4" "datasets/images/val" --interval 30
```

### 2) (Optional) Enhance/clean images

Use `preprocess_image.py` for enhancement (white balance, denoise, CLAHE, sharpen, gamma):

```bash
# Save next to input with *_enhanced suffix
python preprocess_image.py "datasets/images/train/sample.jpg"

# Custom preprocessing and save to a specific output
python preprocess_image.py "datasets/images/train/sample.jpg" -o "datasets/images/train/sample_enhanced.jpg" --gamma 0.9 --sharpen 1.2

# Preview before/after
python preprocess_image.py "datasets/images/train/sample.jpg" --show
```

### 3) Label images (YOLO format)

Annotate images using any labeling tool (examples: LabelImg, CVAT, Roboflow).

YOLO label format per line:

```text
class_id center_x center_y width height
```

- Values are **normalized** (0–1).
- For this project: `class_id = 0` for `ambulance`.

Example label file (`frame_000030.txt`):

```text
0 0.512 0.468 0.210 0.165
```

Place labels in:

- `datasets/labels/train/` for training images
- `datasets/labels/val/` for validation images

## Training (YOLOv8)

Train with `train.py`:

```bash
# Default training (uses data.yaml, epochs=75, batch=8, imgsz=640, model=yolov8n)
python train.py

# Custom epochs / batch / image size
python train.py --epochs 150 --batch-size 8 --imgsz 640

# Choose model size: n, s, m, l, x
python train.py --model-size s

# CPU training (slow but works everywhere)
python train.py --device cpu

# GPU training (if CUDA is available)
python train.py --device cuda
```

Outputs (default):

- Best weights: `runs/detect/ambulance_detection/weights/best.pt`
- Training artifacts: `runs/detect/ambulance_detection/`

## Inference

### A) Single image inference

```bash
# Display result (press any key to close)
python infer_image.py "runs/detect/ambulance_detection/weights/best.pt" "path\to\image.jpg"

# Save output image
python infer_image.py "runs/detect/ambulance_detection/weights/best.pt" "path\to\image.jpg" -o "outputs\image_result.jpg"

# Increase confidence threshold
python infer_image.py "runs/detect/ambulance_detection/weights/best.pt" "path\to\image.jpg" --conf 0.5
```

### B) 4-lane junction video inference (L1–L4)

`infer_video.py` expects **exactly 4 input videos** in lane order:

- `Lane 1 video` `Lane 2 video` `Lane 3 video` `Lane 4 video`

```bash
# Preview enabled (press 'q' to quit). Also press 1/2/3/4 to pause/resume a lane in preview.
python infer_video.py "runs/detect/ambulance_detection/weights/best.pt" "lane1.mp4" "lane2.mp4" "lane3.mp4" "lane4.mp4"

# Save output video (disable preview for faster processing)
python infer_video.py "runs/detect/ambulance_detection/weights/best.pt" "lane1.mp4" "lane2.mp4" "lane3.mp4" "lane4.mp4" -o "outputs\junction_out.mp4" --no-preview

# Use different tracker config (ByteTrack is default)
python infer_video.py "runs/detect/ambulance_detection/weights/best.pt" "lane1.mp4" "lane2.mp4" "lane3.mp4" "lane4.mp4" --tracker botsort.yaml

# Speed/quality tradeoff (per-lane processing resolution)
python infer_video.py "runs/detect/ambulance_detection/weights/best.pt" "lane1.mp4" "lane2.mp4" "lane3.mp4" "lane4.mp4" --process-width 640 --process-height 360
```

## Arduino integration (4-lane traffic priority)

### What happens when Arduino is connected

When you run `infer_video.py` with `--arduino-port`, the script sends serial commands to the Arduino sketch:

- `AMBULANCE_LANE_1` / `AMBULANCE_LANE_2` / `AMBULANCE_LANE_3` / `AMBULANCE_LANE_4`
- `AMBULANCE_CLEAR`

The Python side implements **FCFS (first-come-first-serve) lane priority** with:

- **Detection hold** (`--detect-hold-sec`, default 5.0s): keeps the current lane active briefly after last detection to avoid flicker.
- **Rollback cooldown** (`--rollback-sec`, default 3.0s): prevents immediate switching after clearing.

### 1) Wire the Arduino

Use the detailed wiring docs:

- `CONNECTION_GUIDE.md` (matches the 4-lane sketch pin mapping)
- `ARDUINO_CONNECTION_GUIDE.md` (LCD + basic wiring notes)

Key wiring from `CONNECTION_GUIDE.md`:

- **LCD 16x2 I2C**
  - `VCC → 5V`, `GND → GND`, `SDA → A4`, `SCL → A5`
- **Lane LEDs**
  - Lane 1: `R D2`, `Y D3`, `G D4`
  - Lane 2: `R D5`, `Y D6`, `G D7`
  - Lane 3: `R D8`, `Y D9`, `G D10`
  - Lane 4: `R D11`, `Y D12`, `G D13`
- **Ambulance detect inputs** (active LOW, uses `INPUT_PULLUP`)
  - Lane 1 → `A0`, Lane 2 → `A1`, Lane 3 → `A2`, Lane 4 → `A3`

If you test with push buttons:
- One side → `A0/A1/A2/A3`
- Other side → `GND`

### 2) Install Arduino LCD library

If your Arduino build errors on `LiquidCrystal_I2C.h`, follow:

- `LIBRARY_INSTALLATION_GUIDE.md`
- `QUICK_FIX_LCD_LIBRARY.md`

### 3) Upload the Arduino sketch

1. Open `traffic_signal_arduino.ino` in Arduino IDE
2. Select **Board**: Arduino Uno
3. Select the correct **Port** (COMx)
4. Upload

If LCD doesn’t show anything, you may need to change the I2C address in the sketch:

```cpp
LiquidCrystal_I2C lcd(0x27, 16, 2); // common
// LiquidCrystal_I2C lcd(0x3F, 16, 2); // alternative
```

### 4) Run inference with Arduino control (Windows)

First, list ports:

```bash
python infer_video.py --list-ports
```

Then run 4-lane inference and pass the COM port:

```bash
python infer_video.py "runs/detect/ambulance_detection/weights/best.pt" "lane1.mp4" "lane2.mp4" "lane3.mp4" "lane4.mp4" --arduino-port COM3
```

Important:
- Close the **Arduino Serial Monitor** before running Python (only one program can use the COM port at a time).
- Arduino baud rate is **9600** (matches `infer_video.py` default).

## Optional: Traffic simulation

Run the Pygame simulation (uses YOLO to detect ambulances in the simulated scene):

```bash
python traffic_simulation.py --model "runs/detect/ambulance_detection/weights/best.pt"
```

If you haven’t trained yet, it will fall back to `yolov8n.pt` for demonstration.

## Troubleshooting

### Common issues

- **`ModuleNotFoundError: ultralytics`**
  - Install: `pip install ultralytics`
- **OpenCV window doesn’t appear / immediately closes**
  - Ensure you’re not running in a headless environment; try running locally in a normal desktop session.
- **Arduino COM port not found**
  - Run `python infer_video.py --list-ports`
  - Try another USB cable (data-capable) and another USB port
- **`PermissionError` or serial busy**
  - Close Arduino IDE Serial Monitor and any other serial apps

## Credits / License

This is an academic project repository. Dataset attribution information (if used) is included in `data.yaml`.

