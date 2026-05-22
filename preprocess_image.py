import argparse
from pathlib import Path

import cv2
import numpy as np


def auto_white_balance_bgr(image_bgr):
    """Simple gray-world white balance in BGR space."""
    image = image_bgr.astype(np.float32)
    b_avg, g_avg, r_avg = image.mean(axis=(0, 1))
    gray_avg = (b_avg + g_avg + r_avg) / 3.0

    # Prevent divide-by-zero on unusual images.
    b_gain = gray_avg / (b_avg + 1e-6)
    g_gain = gray_avg / (g_avg + 1e-6)
    r_gain = gray_avg / (r_avg + 1e-6)

    image[:, :, 0] *= b_gain
    image[:, :, 1] *= g_gain
    image[:, :, 2] *= r_gain
    return np.clip(image, 0, 255).astype(np.uint8)


def apply_gamma(image_bgr, gamma):
    """Gamma correction (gamma < 1 brightens, > 1 darkens)."""
    gamma = max(0.05, float(gamma))
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image_bgr, table)


def enhance_image(
    image_bgr,
    denoise_strength=8,
    clahe_clip=2.0,
    clahe_grid=8,
    sharpen_strength=1.0,
    gamma=1.0,
    white_balance=True,
):
    """
    Enhance an image for better visibility.

    Pipeline:
    1) Optional white balance
    2) Denoise (colored image denoising)
    3) CLAHE on luminance channel
    4) Sharpening
    5) Optional gamma correction
    """
    if image_bgr is None:
        raise ValueError("Input image is None.")

    out = image_bgr.copy()

    if white_balance:
        out = auto_white_balance_bgr(out)

    # Denoise (small strength by default to preserve details).
    denoise_strength = int(max(0, denoise_strength))
    if denoise_strength > 0:
        out = cv2.fastNlMeansDenoisingColored(
            out,
            None,
            h=denoise_strength,
            hColor=denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21,
        )

    # Contrast enhancement using CLAHE on LAB lightness channel.
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, float(clahe_clip)),
        tileGridSize=(max(1, int(clahe_grid)), max(1, int(clahe_grid))),
    )
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Unsharp mask style sharpening.
    sharpen_strength = float(max(0.0, sharpen_strength))
    if sharpen_strength > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2, sigmaY=1.2)
        out = cv2.addWeighted(out, 1.0 + sharpen_strength, blurred, -sharpen_strength, 0)

    # Optional gamma adjustment.
    if abs(float(gamma) - 1.0) > 1e-6:
        out = apply_gamma(out, gamma)

    return out


def build_default_output_path(input_path, output_path):
    if output_path:
        return Path(output_path)
    in_path = Path(input_path)
    return in_path.with_name(f"{in_path.stem}_enhanced{in_path.suffix}")


def main():
    parser = argparse.ArgumentParser(
        description="Standalone image preprocessing/enhancement tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python preprocess_image.py input.jpg
  python preprocess_image.py input.jpg -o output.jpg --gamma 0.9 --sharpen 1.2
  python preprocess_image.py input.jpg --denoise 12 --clahe-clip 2.5 --clahe-grid 8
        """,
    )

    parser.add_argument("image_path", type=str, help="Path to input image.")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output path. If omitted, saves as <name>_enhanced.<ext>.",
    )
    parser.add_argument(
        "--denoise",
        type=int,
        default=8,
        help="Denoise strength (0 disables, default: 8).",
    )
    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.0,
        help="CLAHE clip limit (default: 2.0).",
    )
    parser.add_argument(
        "--clahe-grid",
        type=int,
        default=8,
        help="CLAHE tile grid size (default: 8).",
    )
    parser.add_argument(
        "--sharpen",
        type=float,
        default=1.0,
        help="Sharpen strength (0 disables, default: 1.0).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Gamma correction (default: 1.0).",
    )
    parser.add_argument(
        "--no-white-balance",
        action="store_true",
        help="Disable white balance step.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show before/after preview window.",
    )

    args = parser.parse_args()

    input_path = Path(args.image_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError(f"Could not read image: {input_path}")

    enhanced = enhance_image(
        image,
        denoise_strength=args.denoise,
        clahe_clip=args.clahe_clip,
        clahe_grid=args.clahe_grid,
        sharpen_strength=args.sharpen,
        gamma=args.gamma,
        white_balance=not args.no_white_balance,
    )

    output_path = build_default_output_path(input_path, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), enhanced)
    if not ok:
        raise RuntimeError(f"Failed to write output image: {output_path}")

    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print("Enhancement complete.")

    if args.show:
        before = cv2.resize(image, (0, 0), fx=0.8, fy=0.8)
        after = cv2.resize(enhanced, (0, 0), fx=0.8, fy=0.8)
        preview = np.hstack((before, after))
        cv2.imshow("Before (left) vs Enhanced (right)", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
