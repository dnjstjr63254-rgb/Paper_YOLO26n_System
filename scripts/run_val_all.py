"""4 model val - proper script"""
from ultralytics import YOLO
import sys
sys.stdout.reconfigure(encoding='utf-8')

MODELS = [
    ('YOLO26n',  'C:/trash/Paper_YOLO26n_System/weights/trained/YOLO26n.pt'),
    ('YOLOv8n',  'C:/trash/Paper_YOLO26n_System/weights/trained/YOLOv8n_best.pt'),
    ('YOLOv10n', 'C:/trash/Paper_YOLO26n_System/weights/trained/YOLOv10n_best.pt'),
    ('YOLOv11n', 'C:/trash/Paper_YOLO26n_System/weights/trained/YOLOv11n_best.pt'),
]

def main():
    results = []
    for tag, pt in MODELS:
        print(f'\n>>> {tag} val 시작', flush=True)
        m = YOLO(pt)
        r = m.val(
            data='C:/trash/Paper_YOLO26n_System/configs/data_aihub_only_70k.yaml',
            imgsz=640,
            batch=64,
            workers=0,
            verbose=False,
            save=False,
            plots=False,
        )
        line = f"{tag:<10} P={r.box.mp:.4f} R={r.box.mr:.4f} mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f}"
        print(line, flush=True)
        results.append(line)

    print('\n=== SUMMARY ===', flush=True)
    for l in results:
        print(l, flush=True)

if __name__ == '__main__':
    main()
