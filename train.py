from ultralytics import YOLO
import argparse
from pathlib import Path


def train_model(
    data_yaml="data.yaml",
    epochs=75,
    batch_size=8,
    imgsz=640,
    model_size="n",
    device="cuda"
):
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset configuration file not found: {data_yaml}")
    
    print("=" * 60)
    print("YOLOv8 Ambulance Detection Training")
    print("=" * 60)
    print(f"Dataset config: {data_yaml}")
    print(f"Model size: yolov8{model_size}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {imgsz}")
    print(f"Device: {device}")
    print("=" * 60)
    print()
    
    # Load pre-trained YOLOv8 model
    # Using nano (n) variant for fast inference, suitable for real-time traffic systems
    model_name = f"yolov8{model_size}.pt"
    print(f"Loading pre-trained model: {model_name}")
    model = YOLO(model_name)
    
    # Train the model
    print("\nStarting training...")
    print("-" * 60)
    
    results = model.train(
        data=data_yaml,           # Dataset configuration file
        epochs=epochs,            # Number of training epochs
        batch=batch_size,         # Batch size
        imgsz=imgsz,              # Image size
        device=device,            # Training device
        project="runs/detect",    # Project directory
        name="ambulance_detection",  # Experiment name
        exist_ok=True,            # Overwrite existing experiment
        pretrained=True,          # Use pre-trained weights
        optimizer="auto",         # Optimizer (auto, SGD, Adam, AdamW, NAdam, RAdam, RMSProp)
        verbose=True,             # Print training progress
        save=True,                # Save training checkpoints
        save_period=10,           # Save checkpoint every N epochs
        val=True,                 # Validate during training
        plots=True,               # Generate training plots
        show=False,               # Don't show results during training
        box=7.5,                  # Box loss gain
        cls=0.5,                  # Class loss gain
        dfl=1.5,                  # DFL loss gain
        workers=0,                # Number of worker threads (0 = disable multiprocessing, fixes CUDA pin memory issues)
    )
    
    print("-" * 60)
    print("\nTraining completed!")
    print(f"Best model saved to: {model.trainer.best}")
    print(f"Results directory: {model.trainer.save_dir}")
    
    # Print training metrics summary
    if hasattr(model.trainer, 'metrics'):
        print("\nTraining Metrics Summary:")
        print(f"  Best mAP50: {model.trainer.metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  Best mAP50-95: {model.trainer.metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    
    return model.trainer.best


def main():
    """Main function to handle command-line arguments and execute training."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model for ambulance detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''usage:'''
    )
    
    parser.add_argument(
        "--data",
        type=str,
        default="data.yaml",
        help="Path to dataset configuration file (default: data.yaml)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=75,
        help="Number of training epochs (default: 75)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for training (default: 8). Reduce if out of memory"
    )
    
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for training (default: 640). Can use 320 for faster training"
    )
    
    parser.add_argument(
        "--model-size",
        type=str,
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="YOLOv8 model size: n=nano, s=small, m=medium, l=large, x=xlarge (default: n)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use: cpu, cuda, or 0 for GPU 0 (default: cuda)"
    )
    
    args = parser.parse_args()
    
    try:
        best_model = train_model(
            data_yaml=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            model_size=args.model_size,
            device=args.device
        )
        print(f"\nBest model path: {best_model}")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

