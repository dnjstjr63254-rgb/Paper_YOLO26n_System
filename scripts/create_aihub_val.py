"""
AIHub 독립 검증셋 생성
- aihub_converted와 중복되지 않는 이미지만 사용
- 클래스당 ~1,400장, 서브카테고리별 균등 샘플링
- 총 ~10,000장 (SAM val 규모에 맞춤)
"""

import zipfile, json, os, random, shutil
from pathlib import Path
from collections import defaultdict

random.seed(123)  # convert_aihub.py(seed=42)와 다른 시드

LABEL_ZIP    = r"E:/데이터/생활 폐기물 이미지/Training/Training_라벨링데이터.zip"
IMG_ZIPS_DIR = r"E:/데이터/생활 폐기물 이미지/Training"
CONVERTED_DIR = Path("C:/trash/Paper_YOLO26n_System/data/aihub_converted/images")
OUTPUT_DIR   = Path("C:/trash/Paper_YOLO26n_System/data/aihub_val_v2")

TARGET_PER_CLASS = 1471  # 총 ~10,295장 (SAM val 맞춤, 7클래스 × 1,471)

CLASS_NAMES = ['금속캔', '종이', '페트병', '플라스틱', '스티로폼', '비닐', '유리병']
ZIP_CLASS_MAP = {
    '캔류': 0, '종이류': 1, '페트병': 2,
    '플라스틱류': 3, '스티로폼': 4, '비닐': 5, '유리병': 6,
}

# ===== 기존 변환된 파일명 로드 (중복 방지) =====
print("[1/4] 기존 aihub_converted 파일 목록 로드...")
converted_names = {p.name for p in CONVERTED_DIR.glob("*.jpg")}
print(f"  중복 제외 대상: {len(converted_names):,}개")

# ===== 출력 폴더 =====
out_img = OUTPUT_DIR / "images"
out_lbl = OUTPUT_DIR / "labels"
if out_img.exists():
    shutil.rmtree(out_img)
if out_lbl.exists():
    shutil.rmtree(out_lbl)
out_img.mkdir(parents=True)
out_lbl.mkdir(parents=True)

# ===== 라벨 ZIP 인덱싱 =====
print("\n[2/4] 라벨 ZIP 인덱싱...")
label_z = zipfile.ZipFile(LABEL_ZIP)
fname_to_jsonpath = {}
for jf in label_z.namelist():
    if jf.lower().endswith('.json'):
        img_name = os.path.basename(jf).replace('.Json', '.jpg').replace('.json', '.jpg')
        fname_to_jsonpath[img_name] = jf
print(f"  인덱싱 완료: {len(fname_to_jsonpath):,}개")

# ===== 클래스별 ZIP 묶기 =====
img_zip_files = sorted([
    f for f in os.listdir(IMG_ZIPS_DIR)
    if f.endswith('.zip') and 'T원천' in f
])

class_zips = defaultdict(list)
for zip_name in img_zip_files:
    for kw, cls_id in ZIP_CLASS_MAP.items():
        if kw in zip_name:
            class_zips[cls_id].append(zip_name)
            break

# ===== 클래스별 샘플링 =====
print("\n[3/4] 샘플링 및 저장...")
converted = {i: 0 for i in range(7)}
total_saved = 0

for cls_id in range(7):
    zips = class_zips[cls_id]
    n_subcats = len(zips)
    print(f"\n  [{CLASS_NAMES[cls_id]}] {n_subcats}개 서브카테고리, 클래스 합계 {TARGET_PER_CLASS}장 목표")

    for zip_name in zips:
        if converted[cls_id] >= TARGET_PER_CLASS:
            break

        img_z = zipfile.ZipFile(os.path.join(IMG_ZIPS_DIR, zip_name))
        imgs = [f for f in img_z.namelist() if f.lower().endswith('.jpg')]

        # 중복 제외
        imgs = [f for f in imgs if os.path.basename(f) not in converted_names]
        random.shuffle(imgs)

        subcat_saved = 0
        for img_path in imgs:
            if converted[cls_id] >= TARGET_PER_CLASS:
                break

            fname = os.path.basename(img_path)
            if fname not in fname_to_jsonpath:
                continue

            jdata = label_z.read(fname_to_jsonpath[fname])
            if not jdata:
                continue
            try:
                info = json.loads(jdata.decode('utf-8', errors='ignore'))
            except:
                continue

            resolution = info.get('RESOLUTION', '1920*1440')
            try:
                W, H = map(int, resolution.split('*'))
            except:
                W, H = 1920, 1440

            bboxes = info.get('Bounding', [])
            if not bboxes:
                continue

            img_data = img_z.read(img_path)
            with open(out_img / fname, 'wb') as f:
                f.write(img_data)

            txt_name = fname.rsplit('.', 1)[0] + '.txt'
            with open(out_lbl / txt_name, 'w') as f:
                for b in bboxes:
                    try:
                        x1, y1, x2, y2 = int(b['x1']), int(b['y1']), int(b['x2']), int(b['y2'])
                        if x2 <= x1 or y2 <= y1:
                            continue
                        cx = max(0.0, min(1.0, ((x1+x2)/2) / W))
                        cy = max(0.0, min(1.0, ((y1+y2)/2) / H))
                        w  = max(0.0, min(1.0, (x2-x1) / W))
                        h  = max(0.0, min(1.0, (y2-y1) / H))
                        f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    except:
                        continue

            subcat_saved += 1
            converted[cls_id] += 1
            total_saved += 1

        print(f"    {zip_name[:45]:<45} → {subcat_saved}장 저장")
        img_z.close()

# ===== YAML 생성 =====
print("\n[4/4] YAML 생성...")

yaml_content = f"""\
# AIHub 독립 검증셋 (aihub_converted와 완전 비중복)
# 총 {total_saved}장 / 클래스당 ~{TARGET_PER_CLASS}장

val: C:/trash/Paper_YOLO26n_System/data/aihub_val_v2/images

nc: 7
names: ['금속캔', '종이', '페트병', '플라스틱', '스티로폼', '비닐', '유리병']
"""

with open("C:/trash/Paper_YOLO26n_System/configs/data_aihub_val_v2.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

print("\n===== 완료 =====")
print(f"총 저장: {total_saved}장")
print("\n클래스별:")
for i in range(7):
    print(f"  {CLASS_NAMES[i]:>6}: {converted[i]:>5}장")
print(f"\n출력: C:/trash/Paper_YOLO26n_System/data/aihub_val_v2/")
print(f"YAML: C:/trash/Paper_YOLO26n_System/configs/data_aihub_val_v2.yaml")
