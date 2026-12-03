"""
AIHub 생활폐기물 → YOLO 포맷 변환 스크립트
서브카테고리별 균등 샘플링 (객체 다양성 확보)
"""
import zipfile, json, os, sys, random
from pathlib import Path

sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

# ==================== 설정 ====================
LABEL_ZIP    = r"E:/데이터/생활 폐기물 이미지/Training/Training_라벨링데이터.zip"
IMG_ZIPS_DIR = r"E:/데이터/생활 폐기물 이미지/Training"
OUTPUT_DIR   = r"C:/trash/Paper_YOLO26n_System/data/aihub_converted"
MAX_PER_CLASS  = 99999 # 클래스별 상한 (비활성)
MAX_PER_SUBCAT = 500   # 서브카테고리별 최대 장수 (다양성 확보)
random.seed(42)

# 클래스: 0=금속캔 1=종이 2=페트병 3=플라스틱 4=스티로폼 5=비닐 6=유리병
CLASS_NAMES = ['금속캔','종이','페트병','플라스틱','스티로폼','비닐','유리병']

# ZIP 파일명 키워드 → 클래스 ID
ZIP_CLASS_MAP = {
    '캔류':    0,
    '비닐':    5,
    '스티로폼': 4,
    '유리병':  6,
    '종이류':  1,
    '페트병':  2,
    '플라스틱류': 3,
}

def get_class_from_zipname(zipname):
    for keyword, cls in ZIP_CLASS_MAP.items():
        if keyword in zipname:
            return cls
    return -1

# ==================== 출력 폴더 ====================
out_img = Path(OUTPUT_DIR) / "images"
out_lbl = Path(OUTPUT_DIR) / "labels"
out_img.mkdir(parents=True, exist_ok=True)
out_lbl.mkdir(parents=True, exist_ok=True)

# 기존 파일 초기화
for f in out_img.glob("*"): f.unlink()
for f in out_lbl.glob("*"): f.unlink()

print("=" * 60)
print("AIHub → YOLO 변환 시작 (서브카테고리별 균등 샘플링)")
print(f"서브카테고리당 최대: {MAX_PER_SUBCAT}장")
print("=" * 60)

# ==================== 라벨 ZIP 인덱싱 ====================
print("\n[1/3] 라벨 ZIP 인덱싱 중...")
label_z = zipfile.ZipFile(LABEL_ZIP)
all_files = label_z.namelist()
json_files = [f for f in all_files if f.lower().endswith('.json')]
print(f"  총 JSON: {len(json_files):,}개")

fname_to_jsonpath = {}
for jf in json_files:
    basename = os.path.basename(jf)
    img_name = basename.replace('.Json', '.jpg').replace('.json', '.jpg')
    fname_to_jsonpath[img_name] = jf

print(f"  인덱싱 완료: {len(fname_to_jsonpath):,}개")

# ==================== 이미지 ZIP 처리 ====================
print("\n[2/3] 이미지 변환 중...")

img_zip_files = sorted([
    f for f in os.listdir(IMG_ZIPS_DIR)
    if f.endswith('.zip') and 'T원천' in f
])

converted = {i: 0 for i in range(7)}
total_saved = 0
skipped_no_label = 0

for zip_name in img_zip_files:
    cls_id = get_class_from_zipname(zip_name)
    if cls_id == -1:
        continue

    if converted[cls_id] >= MAX_PER_CLASS:
        print(f"  [{CLASS_NAMES[cls_id]}] 클래스 상한 도달, 스킵")
        continue

    zip_path = os.path.join(IMG_ZIPS_DIR, zip_name)
    subcat_saved = 0

    try:
        img_z = zipfile.ZipFile(zip_path)
        img_files = [f for f in img_z.namelist() if f.lower().endswith('.jpg')]
        random.shuffle(img_files)

        print(f"  [{CLASS_NAMES[cls_id]}] {zip_name[:50]} → {len(img_files):,}장 중 최대 {MAX_PER_SUBCAT}장 사용")

        for img_path in img_files:
            if subcat_saved >= MAX_PER_SUBCAT:
                break
            if converted[cls_id] >= MAX_PER_CLASS:
                break

            fname = os.path.basename(img_path)
            if fname not in fname_to_jsonpath:
                skipped_no_label += 1
                continue

            jpath = fname_to_jsonpath[fname]
            jdata = label_z.read(jpath)
            if len(jdata) == 0:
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
            out_img_path = out_img / fname
            with open(out_img_path, 'wb') as f:
                f.write(img_data)

            txt_name = fname.rsplit('.', 1)[0] + '.txt'
            with open(out_lbl / txt_name, 'w') as f:
                for b in bboxes:
                    try:
                        x1 = int(b['x1']); y1 = int(b['y1'])
                        x2 = int(b['x2']); y2 = int(b['y2'])
                        if x2 <= x1 or y2 <= y1:
                            continue
                        cx = ((x1+x2)/2) / W
                        cy = ((y1+y2)/2) / H
                        w  = (x2-x1) / W
                        h  = (y2-y1) / H
                        cx = max(0.0, min(1.0, cx))
                        cy = max(0.0, min(1.0, cy))
                        w  = max(0.0, min(1.0, w))
                        h  = max(0.0, min(1.0, h))
                        f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    except:
                        continue

            converted[cls_id] += 1
            subcat_saved += 1
            total_saved += 1

            if total_saved % 1000 == 0:
                status = ', '.join(f'{CLASS_NAMES[i]}:{converted[i]}' for i in range(7) if converted[i]>0)
                print(f"  진행: {total_saved}개 저장 | {status}")

        print(f"    → {subcat_saved}장 저장 완료")
        img_z.close()
    except Exception as e:
        print(f"  오류 ({zip_name}): {e}")

# ==================== 결과 ====================
print("\n[3/3] 완료!")
print(f"\n총 저장: {total_saved}개")
print(f"라벨 없어서 스킵: {skipped_no_label}개")
print("\n클래스별 저장 수:")
for i in range(7):
    bar = '█' * (converted[i] // 100)
    print(f"  {CLASS_NAMES[i]:>5}: {converted[i]:>5}개 {bar}")

print(f"\n출력 경로: {OUTPUT_DIR}")
