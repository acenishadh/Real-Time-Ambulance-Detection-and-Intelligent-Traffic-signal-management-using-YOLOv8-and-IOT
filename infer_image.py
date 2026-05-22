
import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO
import numpy as np


def infer_image(model_path, image_path, output_path=None, conf_threshold=0.25):
    # Validate model file
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Validate image file
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Running inference on: {image_path}")
    
    # Run inference
    results = model.predict(
        source=image_path,
        conf=conf_threshold,      # Confidence threshold
        save=False,               # Don't auto-save (we'll save manually)
        show=False,               # Don't display (we'll display manually)
        verbose=False             # Don't print detailed output
    )
    
    # Load image for drawing
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image_height, image_width = image.shape[:2]
    
    # Draw bounding boxes on image
    detections_count = 0
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            # Get box coordinates (xyxy format)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = box.conf[0].cpu().numpy()
            class_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[class_id]
            
            # Convert to integers
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Draw bounding box (green for ambulance)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Prepare label text
            label = f"{class_name} {confidence:.2f}"
            
            # Calculate text size for background rectangle
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                image,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                (0, 255, 0),
                -1
            )
            
            # Draw label text
            cv2.putText(
                image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
            
            detections_count += 1
    
    # Print results
    print(f"\nDetection Results:")
    print(f"  Ambulances detected: {detections_count}")
    
    # Display image
    print("\nDisplaying result (press any key to close)...")
    cv2.imshow("Ambulance Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save output image if path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        print(f"Output saved to: {output_path}")
    
    return results


def main():
    """Main function to handle command-line arguments and execute inference."""
    parser = argparse.ArgumentParser(
        description="Run ambulance detection inference on a single image",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic inference (displays result)
  python infer_image.py runs/detect/ambulance_detection/weights/best.pt test_image.jpg
  
  # Inference with output save
  python infer_image.py runs/detect/ambulance_detection/weights/best.pt test_image.jpg -o output.jpg
  
  # Inference with custom confidence threshold
  python infer_image.py runs/detect/ambulance_detection/weights/best.pt test_image.jpg --conf 0.5
        """
    )
    
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to trained YOLOv8 model weights (.pt file)"
    )
    
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to input image file"
    )
    
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Path to save output image with detections (optional)"
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (0-1, default: 0.25)"
    )
    
    args = parser.parse_args()
    
    try:
        infer_image(args.model_path, args.image_path, args.output, args.conf)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

