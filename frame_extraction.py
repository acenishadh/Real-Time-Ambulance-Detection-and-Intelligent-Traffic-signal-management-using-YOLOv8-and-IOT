
import cv2
import os
import argparse
from pathlib import Path


def extract_frames(video_path, output_dir, frame_interval=30):
    # Validate input video file
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video Information:")
    print(f"  File: {video_path}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Frame interval: Every {frame_interval} frames")
    
    # Extract frames
    frame_count = 0
    saved_count = 0
    video_name = Path(video_path).stem
    
    print(f"\nExtracting frames...")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            # End of video reached
            break
        
        # Save frame at specified intervals
        if frame_count % frame_interval == 0:
            frame_filename = f"{video_name}_frame_{frame_count:06d}.jpg"
            frame_path = output_path / frame_filename
            
            # Save frame as JPEG
            cv2.imwrite(str(frame_path), frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"  Saved {saved_count} frames...")
        
        frame_count += 1
    
    # Release video capture
    cap.release()
    
    print(f"\nExtraction complete!")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Frames saved: {saved_count}")
    print(f"  Output directory: {output_dir}")
    
    return saved_count


def main():
    """Main function to handle command-line arguments and execute frame extraction."""
    parser = argparse.ArgumentParser(
        description="Extract frames from traffic camera videos for dataset creation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''usage:'''
    )
    
    parser.add_argument(
        "video_path",
        type=str,
        help="Path to input video file"
    )
    
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory to save extracted frames"
    )
    
    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Extract every Nth frame (default: 30). Lower = more frames, Higher = fewer frames"
    )
    
    args = parser.parse_args()
    
    try:
        extract_frames(args.video_path, args.output_dir, args.interval)
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

