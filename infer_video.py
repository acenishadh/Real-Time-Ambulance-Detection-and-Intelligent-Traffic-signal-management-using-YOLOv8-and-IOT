
import cv2
import argparse
import csv
import time
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import serial
import serial.tools.list_ports


def draw_lane_header(frame, lane_name, detections, active_ids):
    text = f"{lane_name} | Det: {detections} | Track IDs: {len(active_ids)}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(
        frame,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


def load_gt_presence_csv(csv_path):
    """
    Load frame-level lane presence ground truth from CSV.

    Expected columns:
      frame,l1,l2,l3,l4
    where lane values are 0/1.
    Frame index should start at 1.
    """
    gt_map = {}
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"frame", "l1", "l2", "l3", "l4"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"GT CSV must contain columns: {sorted(required)}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            frame_idx = int(row["frame"])
            gt_map[frame_idx] = [
                int(row["l1"]) > 0,
                int(row["l2"]) > 0,
                int(row["l3"]) > 0,
                int(row["l4"]) > 0,
            ]

    return gt_map


def safe_div(numerator, denominator):
    return numerator / denominator if denominator > 0 else 0.0


def infer_video(
    model_path,
    video_paths,
    output_path=None,
    conf_threshold=0.25,
    show_preview=True,
    arduino_port=None,
    baud_rate=9600,
    tracker="bytetrack.yaml",
    process_width=640,
    process_height=360,
    fullscreen=True,
    max_det=20,
    gt_presence_csv=None,
    detect_hold_sec=5.0,
    rollback_sec=3.0
):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if len(video_paths) != 4:
        raise ValueError("Exactly 4 video paths are required for junction view.")

    for path in video_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Video file not found: {path}")

    print(f"Loading model: {model_path}")
    # Use one model instance and run 4-lane tracking as a batch.
    # Ultralytics maintains separate trackers per batch index when tracking with persist=True.
    model = YOLO(model_path)

    caps = []
    for idx, path in enumerate(video_paths, start=1):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file for lane {idx}: {path}")
        caps.append(cap)

    fps_values = [max(1, int(cap.get(cv2.CAP_PROP_FPS))) for cap in caps]
    fps = min(fps_values) if fps_values else 25
    total_frames_values = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps]
    total_frames = min(total_frames_values) if total_frames_values else 0

    tile_width = process_width
    tile_height = process_height
    canvas_size = (tile_width * 2, tile_height * 2)

    print("Junction video properties:")
    for idx, cap in enumerate(caps, start=1):
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        lane_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        lane_fps = int(cap.get(cv2.CAP_PROP_FPS))
        print(f"  Lane {idx}: {width}x{height} | FPS: {lane_fps} | Frames: {lane_frames}")
    print(f"Composite output size: {canvas_size[0]}x{canvas_size[1]}")
    print()

    writer = None
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, canvas_size)
        print(f"Output video will be saved to: {output_path}")

    frame_count = 0
    total_detections = 0
    frames_with_detections = 0
    unique_track_ids = [set() for _ in range(4)]
    lane_total_detections = [0] * 4
    lane_frames_with_detections = [0] * 4
    confidence_sum = 0.0
    confidence_count = 0
    confidence_min = float("inf")
    confidence_max = 0.0
    lane_names = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]

    arduino = None
    ambulance_detected_state = False
    active_arduino_lane = -1
    arduino_lane_switch_count = 0
    arduino_clear_count = 0
    fcfs_queue = []
    lane_last_seen_ts = [float("-inf")] * 4
    rollback_until_ts = 0.0

    gt_map = None
    tp = fp = tn = fn = 0
    evaluated_lane_frames = 0
    if gt_presence_csv:
        gt_map = load_gt_presence_csv(gt_presence_csv)
        print(f"Loaded GT lane-presence CSV: {gt_presence_csv} ({len(gt_map)} frame labels)")

    if arduino_port:
        try:
            arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
            print(f"Connected to Arduino on port: {arduino_port}")
            time.sleep(2)
        except Exception as e:
            print(f"Warning: Could not connect to Arduino: {e}")
            print("Continuing without Arduino control...")
            arduino = None

    print("Processing 4-lane junction video with tracking IDs...")
    print("(Press 'q' to quit if preview is enabled)")
    print("(Press 1/2/3/4 to pause/resume Lane 1/2/3/4 in the preview)")
    window_name = "Ambulance Junction Tracking (4-Lane)"
    if show_preview:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(
                window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

    processing_start = time.perf_counter()
    paused_lanes = [False] * 4
    last_raw_frames = [None] * 4
    lane_ended = [False] * 4

    try:
        while True:
            now_ts = time.perf_counter()
            raw_frames = []
            for lane_idx, cap in enumerate(caps):
                if lane_ended[lane_idx]:
                    raw_frames.append(None)
                    continue

                if paused_lanes[lane_idx] and last_raw_frames[lane_idx] is not None:
                    raw_frames.append(last_raw_frames[lane_idx])
                    continue

                ret, frame = cap.read()
                if not ret:
                    lane_ended[lane_idx] = True
                    raw_frames.append(None)
                    continue
                last_raw_frames[lane_idx] = frame
                raw_frames.append(frame)

            if all(lane_ended):
                break

            lane_frames = []
            lane_detections = []
            has_ambulance_any_lane = False
            ended_flags = [frame is None for frame in raw_frames]

            # Prepare frames for batched tracking (always 4 images).
            # For ended lanes we feed a black tile to keep indexing stable.
            frames_for_model = []
            for lane_idx, frame in enumerate(raw_frames):
                if frame is None:
                    frames_for_model.append(np.zeros((tile_height, tile_width, 3), dtype=np.uint8))
                else:
                    frames_for_model.append(cv2.resize(frame, (tile_width, tile_height)))

            # Run tracking on the 4-lane batch for speed and to keep per-lane tracker state separated.
            results_batch = model.track(
                source=frames_for_model,
                conf=conf_threshold,
                tracker=tracker,
                persist=True,
                imgsz=tile_width,
                max_det=max_det,
                save=False,
                show=False,
                verbose=False
            )

            for lane_idx in range(4):
                frame = frames_for_model[lane_idx]
                detections_in_lane = 0
                active_ids = set()
                ended_this_lane = ended_flags[lane_idx]

                result = results_batch[lane_idx] if isinstance(results_batch, list) and len(results_batch) == 4 else None
                boxes = result.boxes if result is not None else None
                if boxes is not None and len(boxes) > 0:
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    classes = boxes.cls.int().cpu().tolist()

                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = xyxy[i]
                        confidence = confs[i]
                        class_id = classes[i]
                        track_id = ids[i]
                        class_name = model.names[class_id]

                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        if track_id is not None:
                            unique_track_ids[lane_idx].add(track_id)
                            active_ids.add(track_id)
                            label = f"ID:{track_id} {class_name} {confidence:.2f}"
                        else:
                            label = f"{class_name} {confidence:.2f}"

                        (text_width, text_height), baseline = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                        )
                        cv2.rectangle(
                            frame,
                            (x1, max(0, y1 - text_height - baseline - 5)),
                            (x1 + text_width, y1),
                            color,
                            -1
                        )
                        cv2.putText(
                            frame,
                            label,
                            (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 0),
                            2
                        )
                        detections_in_lane += 1
                        confidence_sum += float(confidence)
                        confidence_count += 1
                        confidence_min = min(confidence_min, float(confidence))
                        confidence_max = max(confidence_max, float(confidence))

                if ended_this_lane:
                    cv2.putText(
                        frame,
                        "ENDED",
                        (10, tile_height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (255, 255, 255),
                        3
                    )

                has_ambulance_lane = detections_in_lane > 0
                has_ambulance_any_lane = has_ambulance_any_lane or has_ambulance_lane
                lane_detections.append(detections_in_lane)
                if has_ambulance_lane:
                    lane_last_seen_ts[lane_idx] = now_ts
                lane_total_detections[lane_idx] += detections_in_lane
                if detections_in_lane > 0:
                    lane_frames_with_detections[lane_idx] += 1

                draw_lane_header(frame, lane_names[lane_idx], detections_in_lane, active_ids)
                if paused_lanes[lane_idx] and not ended_this_lane:
                    cv2.putText(
                        frame,
                        "PAUSED",
                        (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 200, 255),
                        2
                    )
                lane_frames.append(frame)

            if arduino and arduino.is_open:
                # FCFS enqueue: add newly detected lanes in order of first appearance.
                for lane_idx in range(4):
                    lane_seen_recent = (now_ts - lane_last_seen_ts[lane_idx]) <= detect_hold_sec
                    if lane_seen_recent and lane_idx != active_arduino_lane and lane_idx not in fcfs_queue:
                        fcfs_queue.append(lane_idx)

                # Clear current active lane only after continuous absence beyond detect_hold_sec.
                if active_arduino_lane != -1:
                    active_seen_recent = (now_ts - lane_last_seen_ts[active_arduino_lane]) <= detect_hold_sec
                    if not active_seen_recent:
                        arduino.write(b"AMBULANCE_CLEAR\n")
                        ambulance_detected_state = False
                        active_arduino_lane = -1
                        rollback_until_ts = now_ts + rollback_sec
                        arduino_clear_count += 1
                        print(
                            f"Active ambulance lane lost for {detect_hold_sec:.1f}s - "
                            f"rollback cooldown {rollback_sec:.1f}s started"
                        )

                # Drop stale queued lanes that have not been seen recently.
                fcfs_queue = [
                    lane for lane in fcfs_queue
                    if (now_ts - lane_last_seen_ts[lane]) <= detect_hold_sec
                ]

                # If no active lane and rollback cooldown is over, serve next queued lane.
                if active_arduino_lane == -1 and now_ts >= rollback_until_ts and fcfs_queue:
                    next_lane = fcfs_queue.pop(0)
                    cmd = f"AMBULANCE_LANE_{next_lane + 1}\n"
                    arduino.write(cmd.encode("utf-8"))
                    ambulance_detected_state = True
                    active_arduino_lane = next_lane
                    arduino_lane_switch_count += 1
                    print(f"FCFS priority -> Lane {next_lane + 1}")

            # Visual indicator: highlight prioritised lane in green (preview/output frame).
            if 0 <= active_arduino_lane < 4 and len(lane_frames) == 4:
                pf = lane_frames[active_arduino_lane]
                h, w = pf.shape[:2]
                cv2.rectangle(pf, (2, 2), (w - 3, h - 3), (0, 255, 0), 6)
                cv2.putText(
                    pf,
                    "PRIORITY",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            frame_idx_1_based = frame_count + 1
            if gt_map is not None and frame_idx_1_based in gt_map:
                gt_lanes = gt_map[frame_idx_1_based]
                pred_lanes = [count > 0 for count in lane_detections]
                for lane_idx in range(4):
                    g = gt_lanes[lane_idx]
                    p = pred_lanes[lane_idx]
                    if p and g:
                        tp += 1
                    elif p and not g:
                        fp += 1
                    elif (not p) and g:
                        fn += 1
                    else:
                        tn += 1
                    evaluated_lane_frames += 1

            frame_count += 1
            frame_detections = sum(lane_detections)
            total_detections += frame_detections
            if frame_detections > 0:
                frames_with_detections += 1

            top_row = np.hstack((lane_frames[0], lane_frames[1]))
            bottom_row = np.hstack((lane_frames[2], lane_frames[3]))
            junction_frame = np.vstack((top_row, bottom_row))

            priority_str = f"L{active_arduino_lane + 1}" if 0 <= active_arduino_lane < 4 else "None"
            queue_str = ",".join([f"L{lane + 1}" for lane in fcfs_queue]) if fcfs_queue else "-"
            footer_text = (
                f"Frame: {frame_count}/{total_frames} | Priority: {priority_str} | Total det: {frame_detections} | "
                f"L1:{lane_detections[0]} L2:{lane_detections[1]} "
                f"L3:{lane_detections[2]} L4:{lane_detections[3]}"
            )
            cv2.rectangle(
                junction_frame,
                (0, junction_frame.shape[0] - 36),
                (junction_frame.shape[1], junction_frame.shape[0]),
                (30, 30, 30),
                -1
            )
            cv2.putText(
                junction_frame,
                footer_text,
                (10, junction_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            cv2.putText(
                junction_frame,
                f"Queue: {queue_str}",
                (10, junction_frame.shape[0] - 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            if writer is not None:
                writer.write(junction_frame)

            if show_preview:
                if fullscreen:
                    try:
                        _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
                        if win_w > 0 and win_h > 0:
                            junction_frame = cv2.resize(junction_frame, (win_w, win_h))
                    except cv2.error:
                        pass
                cv2.imshow(window_name, junction_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\nProcessing interrupted by user")
                    break
                if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    lane_to_toggle = int(chr(key)) - 1
                    paused_lanes[lane_to_toggle] = not paused_lanes[lane_to_toggle]
                    state = "paused" if paused_lanes[lane_to_toggle] else "playing"
                    print(f"Lane {lane_to_toggle + 1} -> {state}")

            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")

    finally:
        for cap in caps:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        if arduino and arduino.is_open:
            arduino.write(b"AMBULANCE_CLEAR\n")
            arduino.close()
            print("Arduino connection closed")

    processing_elapsed = time.perf_counter() - processing_start

    print("\n" + "=" * 60)
    print("Junction Processing Complete!")
    print("=" * 60)
    print(f"Total frames processed: {frame_count}")
    print(f"Frames with detections: {frames_with_detections}")
    print(f"Total detections: {total_detections}")
    if frame_count > 0:
        print(f"Average detections per frame: {total_detections / frame_count:.2f}")
        print(f"Detection rate: {(frames_with_detections / frame_count) * 100:.2f}%")
        print(f"Effective processing FPS: {safe_div(frame_count, processing_elapsed):.2f}")
        print(f"Average frame latency: {safe_div(processing_elapsed * 1000.0, frame_count):.2f} ms")
    if confidence_count > 0:
        print(f"Detection confidence mean/min/max: "
              f"{(confidence_sum / confidence_count):.3f} / {confidence_min:.3f} / {confidence_max:.3f}")
    else:
        print("Detection confidence mean/min/max: N/A (no detections)")
    for lane_idx in range(4):
        lane_rate = safe_div(lane_frames_with_detections[lane_idx], frame_count) * 100 if frame_count > 0 else 0
        lane_avg = safe_div(lane_total_detections[lane_idx], frame_count)
        print(f"Lane {lane_idx + 1}: total_det={lane_total_detections[lane_idx]} | "
              f"avg_det/frame={lane_avg:.2f} | frame_hit_rate={lane_rate:.2f}%")
    if arduino_port:
        print(f"Arduino lane switches sent: {arduino_lane_switch_count}")
        print(f"Arduino clear commands sent: {arduino_clear_count}")
        print(f"FCFS queue pending at end: {len(fcfs_queue)}")
    for lane_idx, ids in enumerate(unique_track_ids, start=1):
        print(f"Unique track IDs observed in Lane {lane_idx}: {len(ids)}")
    if gt_map is not None:
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        accuracy = safe_div(tp + tn, tp + tn + fp + fn)
        specificity = safe_div(tn, tn + fp)
        print("\nGround-Truth Evaluation (frame-level lane presence):")
        print(f"  Evaluated lane-frames: {evaluated_lane_frames}")
        print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"  Accuracy:   {accuracy:.4f}")
        print(f"  Precision:  {precision:.4f}")
        print(f"  Recall:     {recall:.4f}")
        print(f"  F1-score:   {f1:.4f}")
        print(f"  Specificity:{specificity:.4f}")
    else:
        print("\nGround-Truth Evaluation: not available "
              "(provide --gt-presence-csv for accuracy/precision/recall/F1)")
    if output_path:
        print(f"Output video saved to: {output_path}")
    print("=" * 60)

    return {
        "total_frames": frame_count,
        "total_detections": total_detections,
        "frames_with_detections": frames_with_detections,
        "lane_unique_track_ids": [len(ids) for ids in unique_track_ids],
        "effective_fps": safe_div(frame_count, processing_elapsed),
        "avg_frame_latency_ms": safe_div(processing_elapsed * 1000.0, frame_count),
        "confidence_mean": safe_div(confidence_sum, confidence_count) if confidence_count > 0 else 0.0,
        "confidence_min": confidence_min if confidence_count > 0 else 0.0,
        "confidence_max": confidence_max if confidence_count > 0 else 0.0,
        "lane_total_detections": lane_total_detections,
        "lane_frame_hit_rate": [
            safe_div(lane_frames_with_detections[i], frame_count) for i in range(4)
        ],
        "arduino_lane_switch_count": arduino_lane_switch_count,
        "arduino_clear_count": arduino_clear_count,
        "gt_metrics": (
            {
                "evaluated_lane_frames": evaluated_lane_frames,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
                "precision": safe_div(tp, tp + fp),
                "recall": safe_div(tp, tp + fn),
                "f1": safe_div(
                    2 * safe_div(tp, tp + fp) * safe_div(tp, tp + fn),
                    safe_div(tp, tp + fp) + safe_div(tp, tp + fn),
                ),
            }
            if gt_map is not None else None
        )
    }


def main():
    """Main function to handle command-line arguments and execute inference."""
    parser = argparse.ArgumentParser(
        description="Run 4-lane junction ambulance tracking with true tracking IDs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 4-lane junction tracking (preview enabled)
  python infer_video.py runs/detect/ambulance_detection/weights/best.pt lane1.mp4 lane2.mp4 lane3.mp4 lane4.mp4
  
  # Save output (no preview for faster processing)
  python infer_video.py runs/detect/ambulance_detection/weights/best.pt lane1.mp4 lane2.mp4 lane3.mp4 lane4.mp4 -o output.mp4 --no-preview
  
  # Use BOTSort tracker + custom confidence
  python infer_video.py runs/detect/ambulance_detection/weights/best.pt lane1.mp4 lane2.mp4 lane3.mp4 lane4.mp4 --tracker botsort.yaml --conf 0.5
        """
    )
    
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to trained YOLOv8 model weights (.pt file)"
    )
    
    parser.add_argument(
        "video_paths",
        nargs=4,
        type=str,
        help="Paths to 4 input video files in lane order: L1 L2 L3 L4"
    )
    
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Path to save output video with detections (optional)"
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (0-1, default: 0.25)"
    )
    
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable video preview (faster processing, use with --output)"
    )
    
    parser.add_argument(
        "--arduino-port",
        type=str,
        default=None,
        help="Arduino serial port (e.g., COM3 on Windows, /dev/ttyUSB0 on Linux). Use --list-ports to find available ports."
    )
    
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List available serial ports and exit"
    )
    
    parser.add_argument(
        "--baud-rate",
        type=int,
        default=9600,
        help="Serial baud rate (default: 9600)"
    )

    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="YOLO tracker config (default: bytetrack.yaml, e.g., botsort.yaml)"
    )

    parser.add_argument(
        "--process-width",
        type=int,
        default=640,
        help="Per-lane processing width for speed/quality tradeoff (default: 640)"
    )

    parser.add_argument(
        "--process-height",
        type=int,
        default=360,
        help="Per-lane processing height for speed/quality tradeoff (default: 360)"
    )

    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Use windowed preview instead of fullscreen"
    )

    parser.add_argument(
        "--max-det",
        type=int,
        default=20,
        help="Maximum detections per lane per frame (default: 20)"
    )

    parser.add_argument(
        "--gt-presence-csv",
        type=str,
        default=None,
        help=(
            "Optional ground-truth CSV for metrics. Columns: frame,l1,l2,l3,l4 "
            "(lane presence 0/1 per frame). Enables accuracy/precision/recall/F1."
        )
    )

    parser.add_argument(
        "--detect-hold-sec",
        type=float,
        default=5.0,
        help=(
            "Keep active ambulance lane for this many seconds after last detection "
            "(filters temporary frame drops, default: 5.0)."
        )
    )

    parser.add_argument(
        "--rollback-sec",
        type=float,
        default=3.0,
        help="Rollback cooldown after active lane clears before serving next FCFS lane (default: 3.0)."
    )
    
    args = parser.parse_args()
    
    # List available ports if requested
    if args.list_ports:
        print("Available serial ports:")
        ports = serial.tools.list_ports.comports()
        if ports:
            for port in ports:
                print(f"  {port.device} - {port.description}")
        else:
            print("  No serial ports found")
        return 0
    
    try:
        infer_video(
            args.model_path,
            args.video_paths,
            args.output,
            args.conf,
            show_preview=not args.no_preview,
            arduino_port=args.arduino_port,
            baud_rate=args.baud_rate,
            tracker=args.tracker,
            process_width=args.process_width,
            process_height=args.process_height,
            fullscreen=not args.windowed,
            max_det=args.max_det,
            gt_presence_csv=args.gt_presence_csv,
            detect_hold_sec=args.detect_hold_sec,
            rollback_sec=args.rollback_sec
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

