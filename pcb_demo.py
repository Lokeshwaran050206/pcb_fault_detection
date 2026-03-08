import cv2
import numpy as np
from pcb_defect_detector import detect_pcb_defects, CONFIG

def make_reference_pcb(w=640, h=480):
    img = np.full((h, w, 3), (30, 20, 10), dtype=np.uint8)
    for y in range(60, h, 60):
        cv2.line(img, (20, y), (w-20, y), (0, 200, 0), 3)
    for x in range(60, w, 60):
        cv2.line(img, (x, 20), (x, h-20), (0, 200, 0), 3)
    for cx in range(60, w, 60):
        for cy in range(60, h, 60):
            cv2.circle(img, (cx, cy), 8, (0, 180, 220), -1)
            cv2.circle(img, (cx, cy), 4, (20, 20, 20), -1)
    cv2.rectangle(img, (80,  80), (200, 160), (180, 180, 50), 2)
    cv2.rectangle(img, (300, 200), (460, 320), (180, 180, 50), 2)
    cv2.rectangle(img, (480, 80),  (600, 180), (180, 180, 50), 2)
    return img

def make_defective_pcb(ref):
    img = ref.copy()
    cv2.line(img,   (120, 120), (240, 120), (30, 20, 10),   5)  # missing trace
    cv2.circle(img, (300, 180), 14, (50, 200, 230), -1)          # solder bridge
    cv2.line(img,   (480, 240), (540, 300), (30, 20, 10),   4)  # scratch
    cv2.circle(img, (200, 360), 10, (0, 0, 180), -1)             # foreign particle
    noise = np.random.randint(-8, 8, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

ref  = make_reference_pcb()
test = make_defective_pcb(ref)
cv2.imwrite("demo_reference.png", ref)
cv2.imwrite("demo_test.png",      test)
print("[✓] demo_reference.png and demo_test.png created")

cfg = {**CONFIG, "output_path": "demo_result.png", "diff_threshold": 25, "min_defect_area": 80}
detect_pcb_defects("demo_reference.png", "demo_test.png", cfg)