"""
AIHub 변환 데이터 BBOX 시각화
클래스별 샘플 이미지에 바운딩 박스 그려서 저장
"""
import cv2
import os
import random
from pathlib import Path

random.seed(42)

IMG_DIR = Path("C:/trash/Paper_YOLO26n_System/data/aihub_converted/images")
LBL_DIR = Path("C:/trash/Paper_YOLO26n_System/data/aihub_converted/labels")
OUT_DIR = Path("C:/trash/aihub_vis")
OUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ['금속캔', '종이', '페트병', '플라스틱', '스티로폼', '비닐', '유리병']
CLASS_COLORS = {
    0: (255, 0,   0),
    1: (0,   255, 0),
    2: (0,   0,   255),
    3: (0,   255, 255),
    4: (128, 0,   128),
    5: (255, 0,   255),
    6: (255, 255, 0),
}

# 클래스별 샘플 3장씩
class_images = {i: [] for i in range(7)}
for lbl_path in LBL_DIR.glob("*.txt"):
    with open(lbl_path) as f:
        lines = f.readlines()
    if not lines:
        continue
    cls_id = int(lines[0].split()[0])
    if len(class_images[cls_id]) < 3:
        class_images[cls_id].append(lbl_path.stem)

saved = 0
for cls_id, stems in class_images.items():
    for stem in stems:
        img_path = IMG_DIR / (stem + ".jpg")
        lbl_path = LBL_DIR / (stem + ".txt")
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c, cx, cy, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                x1 = int((cx - w/2) * W)
                y1 = int((cy - h/2) * H)
                x2 = int((cx + w/2) * W)
                y2 = int((cy + h/2) * H)
                color = CLASS_COLORS.get(c, (255,255,255))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                label = CLASS_NAMES[c]
                cv2.rectangle(img, (x1, y1-30), (x1+120, y1), color, -1)
                cv2.putText(img, label, (x1+3, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        out_path = OUT_DIR / f"cls{cls_id}_{stem}.jpg"
        cv2.imwrite(str(out_path), img)
        saved += 1
        print(f"저장: {out_path.name}")

print(f"\n총 {saved}장 저장 → C:/trash/aihub_vis/")
