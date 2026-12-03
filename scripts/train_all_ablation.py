"""
전체 순차 학습 (독립 실행용)
1. YOLOv11n 이어서 학습 (13 → 100 에폭)
2. YOLOv8n 새로 학습 (0 → 100 에폭)
3. YOLOv10n 새로 학습 (0 → 100 에폭)

사용법:
  PowerShell/CMD 창 열고 실행:
    python C:/trash/train_all_ablation.py

  창 최소화는 OK, 닫으면 안 됨
  절전 모드 방지 권장
"""
import os
import sys
from datetime import datetime
from ultralytics import YOLO

sys.stdout.reconfigure(encoding='utf-8')

DATA_YAML = r"C:/trash/Paper_YOLO26n_System/configs/data_aihub_only_70k.yaml"
SAVE_DIR = r"C:/trash/runs/YOLO26s_study"

V11N_LAST = os.path.join(SAVE_DIR, "YOLOv11n_aihub_ablation", "weights", "last.pt")


def log(msg):
    t = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{t}] {msg}", flush=True)


def resume_v11n():
    """YOLOv11n 중단된 지점부터 이어서 학습"""
    log("=" * 60)
    log("Phase 1: YOLOv11n 이어서 학습 (13 → 100 에폭)")
    log("=" * 60)

    if not os.path.exists(V11N_LAST):
        log(f"ERROR: last.pt 없음 ({V11N_LAST})")
        log("→ 처음부터 새로 학습합니다.")
        model = YOLO("C:/trash/Paper_YOLO26n_System/weights/pretrained/yolo11n.pt")
        model.train(
            data=DATA_YAML,
            epochs=100,
            batch=64,
            imgsz=640,
            optimizer="auto",
            lr0=0.01,
            lrf=0.01,
            warmup_epochs=3,
            warmup_bias_lr=0.1,
            fliplr=0.5,
            project=SAVE_DIR,
            name="YOLOv11n_aihub_ablation",
            exist_ok=True,
            verbose=True,
        )
    else:
        log(f"last.pt 발견 → 이어서 학습")
        model = YOLO(V11N_LAST)
        model.train(resume=True)

    log("Phase 1 완료!")


def train_fresh(model_name, run_name):
    """새로 학습"""
    log("=" * 60)
    log(f"{run_name} 학습 시작")
    log("=" * 60)

    model = YOLO(model_name)
    model.train(
        data=DATA_YAML,
        epochs=100,
        batch=64,
        imgsz=640,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        warmup_bias_lr=0.1,
        fliplr=0.5,
        project=SAVE_DIR,
        name=run_name,
        exist_ok=False,
        verbose=True,
    )
    log(f"{run_name} 완료!")


if __name__ == "__main__":
    log("=" * 60)
    log("Ablation Study 전체 학습 시작")
    log("=" * 60)

    # Phase 1: YOLOv11n 이어서
    try:
        resume_v11n()
    except Exception as e:
        log(f"YOLOv11n 에러: {e}")
        log("→ 다음 모델로 진행합니다.")

    # Phase 2: YOLOv8n
    try:
        train_fresh("yolov8n.pt", "YOLOv8n_aihub_ablation")
    except Exception as e:
        log(f"YOLOv8n 에러: {e}")

    # Phase 3: YOLOv10n
    try:
        train_fresh("yolov10n.pt", "YOLOv10n_aihub_ablation")
    except Exception as e:
        log(f"YOLOv10n 에러: {e}")

    log("=" * 60)
    log("모든 학습 완료!")
    log("=" * 60)
