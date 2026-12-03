

import cv2
import time
from ultralytics import YOLO
from collections import defaultdict, deque
import numpy as np
from PIL import ImageFont, ImageDraw, Image

# ===================== 설정 =====================
MODEL_PATH = r"C:\trash\Paper_YOLO26n_System\weights\trained\YOLO26n.pt"  # AIHub-only 모델
CAMERA_INDEX = 0  # 기본 카메라 (웹캠)
CONF_THRESHOLD = 0.5  # 기본 탐지 신뢰도 임계값

# 혼동 클래스 신뢰도 (스티로폼/비닐/플라스틱 오인식 방지)
CONFUSED_CLASSES = {'스티로폼', '비닐', '플라스틱'}
CONFUSED_CONF_THRESHOLD = 0.5  # 혼동 클래스는 0.72 이상만 표시
IOU_THRESHOLD = 0.7  # NMS IOU 임계값
IMGSZ = 640

# 시간적 일관성 설정 (오탐 방지)
STABILITY_WINDOW = 8       # 최근 N프레임 기록
STABILITY_THRESHOLD = 0.6  # N프레임 중 60% 이상 같은 클래스여야 출력

# 클래스 이름 정의 (data.yaml에서 가져옴)
CLASS_NAMES = {
    0: "금속캔",
    1: "종이",
    2: "페트병",
    3: "플라스틱",
    4: "스티로폼",
    5: "비닐",
    6: "유리병"
}

# 클래스별 색상 (BGR)
CLASS_COLORS = {
    0: (255, 0, 0),      # 금속캔 - 파랑
    1: (0, 255, 0),      # 종이 - 초록
    2: (0, 0, 255),      # 페트병 - 빨강
    3: (0, 255, 255),    # 플라스틱 - 노랑
    4: (128, 0, 128),    # 스티로폼 - 보라
    5: (255, 0, 255),    # 비닐 - 마젠타
    6: (255, 255, 0)     # 유리병 - 시안
}

# ==================================================

# 시간적 일관성 버퍼 (슬롯 인덱스 기반)
class StabilityTracker:
    """
    최근 STABILITY_WINDOW 프레임 동안 같은 위치에서 같은 클래스가
    STABILITY_THRESHOLD 비율 이상 등장해야 최종 출력.
    오탐 및 클래스 간 오락가락 방지.
    """
    def __init__(self, window=STABILITY_WINDOW, threshold=STABILITY_THRESHOLD):
        self.window = window
        self.threshold = threshold
        # position_key → deque of class_name
        self.history = defaultdict(lambda: deque(maxlen=window))

    def update(self, position_key, class_name):
        self.history[position_key].append(class_name)

    def get_stable(self, position_key, class_name):
        """현재 클래스가 안정적이면 True, 아니면 False"""
        buf = self.history[position_key]
        if len(buf) < max(3, int(self.window * 0.5)):
            # 아직 데이터 부족 → 그냥 통과
            return True
        count = sum(1 for c in buf if c == class_name)
        return (count / len(buf)) >= self.threshold

    def clear_old(self, active_keys):
        """화면에 없는 객체 히스토리 삭제"""
        for key in list(self.history.keys()):
            if key not in active_keys:
                del self.history[key]


def put_korean_text(img, text, position, font_size=20, color=(255, 255, 255)):
    """
    OpenCV 이미지에 한글 텍스트 그리기 (PIL 사용)
    """
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    try:
        font = ImageFont.truetype("malgun.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", font_size)
        except:
            font = ImageFont.load_default()

    color_rgb = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=color_rgb)
    img_result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return img_result

def refine_bbox(frame, x1, y1, x2, y2, padding_ratio=0.05):
    """
    바운딩 박스를 객체에 더 정확하게 맞추기 (Edge detection 기반)
    """
    h, w = frame.shape[:2]
    roi = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

    if roi.size == 0:
        return x1, y1, x2, y2

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        all_points = np.vstack(contours)
        cx, cy, cw, ch = cv2.boundingRect(all_points)

        new_x1 = x1 + cx
        new_y1 = y1 + cy
        new_x2 = new_x1 + cw
        new_y2 = new_y1 + ch

        pad_w = int(cw * padding_ratio)
        pad_h = int(ch * padding_ratio)

        new_x1 = max(0, new_x1 - pad_w)
        new_y1 = max(0, new_y1 - pad_h)
        new_x2 = min(w, new_x2 + pad_w)
        new_y2 = min(h, new_y2 + pad_h)

        min_size = 30
        if (new_x2 - new_x1) < min_size or (new_y2 - new_y1) < min_size:
            return x1, y1, x2, y2

        return new_x1, new_y1, new_x2, new_y2

    return x1, y1, x2, y2

def draw_detections(frame, results, current_frame_stats, tracker, show_original_box=False):
    """
    탐지 결과를 프레임에 그리기 (시간적 일관성 필터 적용)
    """
    active_keys = set()

    for result in results:
        boxes = result.boxes

        for box in boxes:
            orig_x1, orig_y1, orig_x2, orig_y2 = box.xyxy[0].cpu().numpy()
            orig_x1, orig_y1, orig_x2, orig_y2 = int(orig_x1), int(orig_y1), int(orig_x2), int(orig_y2)

            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = CLASS_NAMES.get(cls_id, f"Class_{cls_id}")

            # ① 혼동 클래스 신뢰도 필터
            if class_name in CONFUSED_CLASSES and conf < CONFUSED_CONF_THRESHOLD:
                continue

            # ② 시간적 일관성 필터 (위치 격자 키로 추적)
            grid_x = (orig_x1 + orig_x2) // 2 // 80  # 80px 격자
            grid_y = (orig_y1 + orig_y2) // 2 // 80
            pos_key = (grid_x, grid_y)
            active_keys.add(pos_key)

            tracker.update(pos_key, class_name)

            if not tracker.get_stable(pos_key, class_name):
                # 불안정 → 흐릿하게 표시 (경고용)
                cv2.rectangle(frame, (orig_x1, orig_y1), (orig_x2, orig_y2), (80, 80, 80), 1)
                continue

            # 박스 정제
            x1, y1, x2, y2 = refine_bbox(frame, orig_x1, orig_y1, orig_x2, orig_y2, padding_ratio=0.05)

            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            current_frame_stats[class_name] += 1

            if show_original_box:
                cv2.rectangle(frame, (orig_x1, orig_y1), (orig_x2, orig_y2), (128, 128, 128), 1)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + 160, y1), color, -1)
            frame = put_korean_text(frame, label, (x1 + 5, y1 - 25), font_size=18, color=(255, 255, 255))

    tracker.clear_old(active_keys)
    return frame

def draw_stats_panel(frame, class_stats, fps, total_detections):
    """
    통계 패널 그리기 (오른쪽 상단)
    """
    h, w = frame.shape[:2]
    panel_w = 300
    panel_h = 260
    panel_x = w - panel_w - 10
    panel_y = 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                 (panel_x + panel_w, panel_y + panel_h),
                 (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    frame = put_korean_text(frame, f"FPS: {fps:.1f}",
                           (panel_x + 10, panel_y + 10),
                           font_size=22, color=(0, 255, 0))

    frame = put_korean_text(frame, f"총 탐지: {total_detections}개",
                           (panel_x + 10, panel_y + 40),
                           font_size=22, color=(255, 255, 255))

    # 모델 표시
    frame = put_korean_text(frame, "AIHub-Only 모델",
                           (panel_x + 10, panel_y + 68),
                           font_size=16, color=(180, 180, 255))

    y_offset = panel_y + 95
    frame = put_korean_text(frame, "클래스별 탐지:",
                           (panel_x + 10, y_offset),
                           font_size=20, color=(255, 255, 255))

    y_offset += 30
    for class_name, count in sorted(class_stats.items()):
        if count > 0:
            cls_id = next((k for k, v in CLASS_NAMES.items() if v == class_name), None)
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            text = f"{class_name}: {count}개"
            frame = put_korean_text(frame, text,
                                   (panel_x + 10, y_offset),
                                   font_size=18, color=color)
            y_offset += 25

    return frame

def main():
    print("=" * 80)
    print("YOLOv YOLO26n AIHub-Only 실시간 쓰레기 탐지")
    print("시간적 일관성 필터 + 혼동클래스 임계값 적용")
    print("=" * 80)
    print(f"모델: {MODEL_PATH}")
    print(f"기본 신뢰도: {CONF_THRESHOLD}")
    print(f"혼동클래스 임계값: {CONFUSED_CONF_THRESHOLD} ({', '.join(CONFUSED_CLASSES)})")
    print(f"안정성 윈도우: {STABILITY_WINDOW}프레임 / 임계: {STABILITY_THRESHOLD*100:.0f}%")
    print(f"IOU 임계값: {IOU_THRESHOLD}")
    print("\n조작법:")
    print("  - 'q' 또는 'ESC': 종료")
    print("  - 's': 스크린샷 저장")
    print("  - 'r': 통계 초기화")
    print("=" * 80)

    print("\n모델 로딩 중...")
    model = YOLO(MODEL_PATH)
    print("모델 로드 완료!\n")

    # MSMF 먼저 시도, 실패 시 DSHOW fallback
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)
    time.sleep(0.5)  # MSMF 초기화 대기
    ret_test, _ = cap.read()
    if not cap.isOpened() or not ret_test:
        print("[INFO] MSMF 실패, DSHOW로 재시도...")
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        time.sleep(0.5)

    if not cap.isOpened():
        print(f"[ERROR] 카메라를 열 수 없습니다 (index: {CAMERA_INDEX})")
        print("[HINT] Teams/Zoom/카메라 앱 등 카메라 사용 중인 프로그램을 종료 후 재시도하세요.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("카메라 초기화 완료!")
    print("탐지 시작...\n")

    tracker = StabilityTracker()
    frame_count = 0
    fps = 0
    prev_time = time.time()
    screenshot_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] 프레임을 읽을 수 없습니다.")
                break

            frame_count += 1

            results = model(frame,
                          imgsz=IMGSZ,
                          conf=CONF_THRESHOLD,
                          iou=IOU_THRESHOLD,
                          max_det=300,
                          agnostic_nms=False,
                          verbose=False)

            current_frame_stats = defaultdict(int)

            frame = draw_detections(frame, results, current_frame_stats, tracker, show_original_box=False)

            total_detections = sum(current_frame_stats.values())

            if frame_count % 10 == 0:
                curr_time = time.time()
                fps = 10 / (curr_time - prev_time)
                prev_time = curr_time

            frame = draw_stats_panel(frame, current_frame_stats, fps, total_detections)

            cv2.imshow('YOLO26n Waste Detection - AIHub Only', frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                print("\n종료합니다...")
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"screenshot_{screenshot_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"[INFO] 스크린샷 저장: {filename}")
            elif key == ord('r'):
                tracker = StabilityTracker()
                print("[INFO] 통계 및 안정성 버퍼 초기화")

    except KeyboardInterrupt:
        print("\n\n[INFO] 사용자에 의해 중단됨")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\n" + "=" * 80)
        print("최종 통계")
        print("=" * 80)
        print(f"총 프레임 수: {frame_count}")
        print(f"평균 FPS: {fps:.1f}")
        print("\n프로그램 종료")

if __name__ == "__main__":
    main()
