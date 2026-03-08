"""
PCB Defect Detection System
============================
Compares a reference (golden) PCB image against a test PCB image to detect
and visualise manufacturing defects using image subtraction, SSIM, edge
detection, and contour analysis.

Dependencies:
    pip install opencv-python numpy scikit-image matplotlib
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from skimage.metrics import structural_similarity as ssim


# ─────────────────────────────────────────────
#  CONFIGURATION  (tune these for your images)
# ─────────────────────────────────────────────
CONFIG = {
    "blur_kernel":        (5, 5),
    "blur_sigma":         0,
    "diff_threshold":     30,
    "ssim_threshold":     0.85,
    "morph_kernel_size":  5,
    "morph_iterations":   2,
    "min_defect_area":    100,
    "bbox_color":         (0, 0, 255),
    "bbox_thickness":     2,
    "label_font_scale":   0.5,
    "save_output":        True,
    "output_path":        "pcb_defect_result.png",
}


def load_image(path: str, label: str = "Image") -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{label} not found at: {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"OpenCV could not decode {label}: {path}")
    print(f"[✓] Loaded {label}: {img.shape[1]}×{img.shape[0]} px")
    return img


def preprocess(img: np.ndarray, cfg: dict):
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, cfg["blur_kernel"], cfg["blur_sigma"])
    return gray, blurred


def align_images(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(ref,  None)
    kp2, des2 = orb.detectAndCompute(test, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        print("[!] Not enough keypoints — using resize fallback.")
        return cv2.resize(test, (ref.shape[1], ref.shape[0]))

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    good    = matches[:max(4, int(len(matches) * 0.15))]

    src_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        print("[!] Homography failed — using resize fallback.")
        return cv2.resize(test, (ref.shape[1], ref.shape[0]))

    aligned = cv2.warpPerspective(test, H, (ref.shape[1], ref.shape[0]))
    print(f"[✓] Aligned using {len(good)} matches ({int(mask.sum())} inliers).")
    return aligned


def compute_difference(ref_gray, test_gray, cfg):
    abs_diff = cv2.absdiff(ref_gray, test_gray)
    score, ssim_map = ssim(ref_gray, test_gray, full=True)
    ssim_diff = (np.clip(1.0 - ssim_map, 0, 1) * 255).astype(np.uint8)
    print(f"[i] SSIM score: {score:.4f}  ({'PASS' if score >= cfg['ssim_threshold'] else 'FAIL'})")
    return abs_diff, ssim_diff, score


def build_defect_mask(abs_diff, ssim_diff, cfg):
    _, thresh_abs  = cv2.threshold(abs_diff,  cfg["diff_threshold"], 255, cv2.THRESH_BINARY)
    _, thresh_ssim = cv2.threshold(ssim_diff, int((1 - cfg["ssim_threshold"]) * 255), 255, cv2.THRESH_BINARY)

    combined = cv2.bitwise_or(thresh_abs, thresh_ssim)

    k      = cfg["morph_kernel_size"]
    itr    = cfg["morph_iterations"]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask   = cv2.morphologyEx(combined, cv2.MORPH_CLOSE,  kernel, iterations=itr)
    mask   = cv2.morphologyEx(mask,     cv2.MORPH_DILATE, kernel, iterations=itr)
    return mask


def find_defect_regions(mask, cfg):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= cfg["min_defect_area"]]
    print(f"[i] Defect regions found: {len(bboxes)}")
    return bboxes


def annotate_defects(test_bgr, bboxes, cfg):
    output = test_bgr.copy()
    for i, (x, y, w, h) in enumerate(bboxes, 1):
        cv2.rectangle(output, (x, y), (x+w, y+h), cfg["bbox_color"], cfg["bbox_thickness"])
        cv2.putText(output, f"Defect {i}", (x, max(y-6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, cfg["label_font_scale"],
                    cfg["bbox_color"], 1, cv2.LINE_AA)
    return output


def display_results(ref_bgr, test_bgr, abs_diff, defect_mask, annotated, ssim_score, bboxes, cfg):
    is_defective = len(bboxes) > 0
    verdict      = "⚠  DEFECTIVE" if is_defective else "✓  NO DEFECT DETECTED"
    verdict_col  = "red"          if is_defective else "green"

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"PCB Defect Detection  |  SSIM: {ssim_score:.4f}  |  {verdict}",
                 fontsize=15, fontweight="bold", color=verdict_col)

    panels = [
        (ref_bgr,     "1. Reference PCB (Golden)",   "gray"),
        (test_bgr,    "2. Test PCB",                 "gray"),
        (abs_diff,    "3. Absolute Difference",       "hot"),
        (defect_mask, "4. Defect Mask (Thresholded)", "gray"),
        (annotated,   "5. Detected Defects",          "gray"),
    ]

    for ax, (img, title, cmap) in zip(axes.flat, panels):
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    axes[1, 2].axis("off")
    stats = [
        ["SSIM Score",      f"{ssim_score:.4f}"],
        ["Diff Threshold",  cfg["diff_threshold"]],
        ["SSIM Threshold",  cfg["ssim_threshold"]],
        ["Min Defect Area", f"{cfg['min_defect_area']} px²"],
        ["Defects Found",   len(bboxes)],
        ["Verdict",         "DEFECTIVE" if is_defective else "PASS"],
    ]
    tbl = axes[1, 2].table(cellText=stats, colLabels=["Parameter", "Value"],
                            cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.8)
    axes[1, 2].set_title("6. Detection Summary", fontsize=11)

    plt.tight_layout()
    if cfg["save_output"]:
        plt.savefig(cfg["output_path"], dpi=150, bbox_inches="tight")
        print(f"[✓] Result saved → {cfg['output_path']}")
    plt.show()


def detect_pcb_defects(ref_path, test_path, cfg=CONFIG):
    print("\n" + "="*55)
    print("   PCB DEFECT DETECTION SYSTEM")
    print("="*55)

    ref_bgr  = load_image(ref_path,  "Reference PCB")
    test_bgr = load_image(test_path, "Test PCB")

    ref_gray_raw  = cv2.cvtColor(ref_bgr,  cv2.COLOR_BGR2GRAY)
    test_gray_raw = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)

    test_gray_aligned = align_images(ref_gray_raw, test_gray_raw)
    test_bgr = cv2.resize(test_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]))

    _, ref_blur = preprocess(ref_bgr, cfg)
    test_blur   = cv2.GaussianBlur(test_gray_aligned, cfg["blur_kernel"], cfg["blur_sigma"])

    abs_diff, ssim_diff, ssim_score = compute_difference(ref_blur, test_blur, cfg)
    defect_mask = build_defect_mask(abs_diff, ssim_diff, cfg)
    bboxes      = find_defect_regions(defect_mask, cfg)
    annotated   = annotate_defects(test_bgr, bboxes, cfg)

    is_defective = len(bboxes) > 0
    print("\n" + "─"*55)
    print(f"  RESULT:  {'⚠  DEFECTIVE  (' + str(len(bboxes)) + ' region(s))' if is_defective else '✓  NO DEFECT DETECTED'}")
    print("─"*55 + "\n")

    display_results(ref_bgr, test_bgr, abs_diff, defect_mask,
                    annotated, ssim_score, bboxes, cfg)

    return {"is_defective": is_defective, "ssim_score": ssim_score,
            "num_defects": len(bboxes), "bboxes": bboxes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCB Defect Detector")
    parser.add_argument("reference",   help="Path to golden reference PCB image")
    parser.add_argument("test",        help="Path to test PCB image")
    parser.add_argument("--threshold", type=int,   default=30,   help="Pixel diff threshold (default 30)")
    parser.add_argument("--ssim",      type=float, default=0.85, help="SSIM threshold (default 0.85)")
    parser.add_argument("--min-area",  type=int,   default=100,  help="Min defect area px² (default 100)")
    parser.add_argument("--output",    default="pcb_defect_result.png")
    parser.add_argument("--no-save",   action="store_true")
    args = parser.parse_args()

    cfg = CONFIG.copy()
    cfg["diff_threshold"]  = args.threshold
    cfg["ssim_threshold"]  = args.ssim
    cfg["min_defect_area"] = args.min_area
    cfg["output_path"]     = args.output
    cfg["save_output"]     = not args.no_save

    detect_pcb_defects(args.reference, args.test, cfg)