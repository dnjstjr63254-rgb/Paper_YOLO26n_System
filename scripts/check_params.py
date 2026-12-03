import sys
sys.stdout.reconfigure(encoding='utf-8')

from ultralytics import YOLO

models = {
    'yolo26n': 'C:/trash/Paper_YOLO26n_System/weights/pretrained/yolo26n.pt',
    'yolo26n_aihub_best': 'C:/trash/Paper_YOLO26n_System/weights/trained/YOLO26n.pt',
}

for name, path in models.items():
    try:
        model = YOLO(path)
        params = sum(p.numel() for p in model.model.parameters())
        print(f"{name}: {params:,} params = {params/1e6:.2f}M")
    except Exception as e:
        print(f"{name}: ERROR - {e}")
