"""
YOLO26n - AIHub only 70k 학습
train: 70,000장 (aihub_train_70k)
val: 10,297장 (aihub_val_v2)
"""
from ultralytics import YOLO

DATA_YAML = r"C:/trash/Paper_YOLO26n_System/configs/data_aihub_only_70k.yaml"
SAVE_DIR  = r"C:/trash/runs/YOLO26s_study"

if __name__ == "__main__":
    print("=" * 60)
    print("YOLO26n 학습 - AIHub only 70k")
    print("train: 70,000장 / val: 10,297장")
    print("=" * 60)

    model = YOLO("C:/trash/Paper_YOLO26n_System/weights/pretrained/yolo26n.pt")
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
        name="YOLO26n_aihub_only_b64",
        exist_ok=False,
        verbose=True,
    )
    print("학습 완료!")
