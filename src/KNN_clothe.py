import cv2
import numpy as np
import pandas as pd
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------- [1단계: 웹캠 연결 및 설정] ----------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------- [2단계: 라벨 정의 및 데이터 수집] ----------
color_labels = {
    1: 'Red',
    2: 'Blue',
    3: 'Green',
    4: 'Yellow',
    5: 'Black',
    6: 'White',
    7: 'Gray'
}
clicked_color = None
current_label = None
samples = []
dataset_file = 'color_dataset.csv'

# ---------- [3단계: K-NN 관련 변수 및 초기화] ----------
model = None
X_train, X_test, y_train, y_test = [], [], [], []

# ---------- [마우스 클릭 이벤트 핸들러] ----------
def on_mouse(event, x, y, flags, param):
    global clicked_color
    if event == cv2.EVENT_LBUTTONDOWN:
        bgr = frame[y, x]
        clicked_color = (int(bgr[2]), int(bgr[1]), int(bgr[0]))  # R, G, B

cv2.namedWindow("K-NN Clothes Color Classifier")
cv2.setMouseCallback("K-NN Clothes Color Classifier", on_mouse)

# ---------- [모델 학습 함수] ----------
def train_knn_model():
    global model, X_train, X_test, y_train, y_test
    if not os.path.exists(dataset_file):
        print("❌ 데이터셋이 없습니다.")
        return

    df = pd.read_csv(dataset_file)
    X = df[['R', 'G', 'B']].values / 255.0  # 정규화
    y = df['Label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    print("✅ 모델 학습 완료")

# ---------- [모델 저장/불러오기] ----------
def save_model():
    pd.DataFrame({'R': X_train[:,0]*255, 'G': X_train[:,1]*255, 'B': X_train[:,2]*255, 'Label': y_train}).to_csv(dataset_file, index=False)
    print("💾 모델 저장 완료")

def reset_dataset():
    if os.path.exists(dataset_file):
        os.remove(dataset_file)
        print("🗑 데이터셋 초기화 완료")

# ---------- [실시간 예측 함수] ----------
def predict_color(roi_rgb):
    if model is None:
        return "No model", 0.0
    roi_rgb = np.array(roi_rgb).reshape(1, -1) / 255.0
    prediction = model.predict(roi_rgb)[0]
    proba = model.predict_proba(roi_rgb).max()
    return color_labels.get(prediction, "Unknown"), proba

# ---------- [5단계: 사용자 키 입력 상태 변수] ----------
mode = "predict"  # 또는 "collect"

# ---------- [메인 루프] ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()

    # ROI 설정 (화면 중앙 100x100)
    h, w, _ = frame.shape
    roi_size = 100
    x1, y1 = w//2 - roi_size//2, h//2 - roi_size//2
    x2, y2 = x1 + roi_size, y1 + roi_size
    roi = frame[y1:y2, x1:x2]

    # ROI 시각화
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # 모드별 처리
    if mode == "collect":
        cv2.putText(display_frame, "MODE: 데이터 수집", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        if clicked_color and current_label:
            samples.append([*clicked_color, current_label])
            print(f"📝 저장: {clicked_color} → {color_labels[current_label]}")
            clicked_color = None

    elif mode == "predict" and model:
        mean_color = roi.mean(axis=(0,1))  # BGR 평균
        r, g, b = int(mean_color[2]), int(mean_color[1]), int(mean_color[0])
        predicted_label, confidence = predict_color((r, g, b))

        cv2.putText(display_frame, f"예측: {predicted_label} ({confidence*100:.1f}%)", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # 현재 라벨 표시
    if current_label:
        cv2.putText(display_frame, f"현재 라벨: {color_labels[current_label]} ({current_label})", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 화면 표시
    cv2.imshow("K-NN Clothes Color Classifier", display_frame)
    key = cv2.waitKey(1)

    # ---------- [키보드 조작 기능] ----------
    if key in [ord(str(k)) for k in range(1, 8)]:
        current_label = int(chr(key))
        print(f"✅ 라벨 선택됨: {color_labels[current_label]}")

    elif key == ord('l'):  # 학습 모드
        mode = "collect"
        print("🧪 학습 모드 전환됨")

    elif key == ord('p'):  # 예측 모드
        mode = "predict"
        print("🔍 예측 모드 전환됨")

    elif key == ord('s'):  # 모델 저장
        if samples:
            df_new = pd.DataFrame(samples, columns=['R', 'G', 'B', 'Label'])
            if os.path.exists(dataset_file):
                df_existing = pd.read_csv(dataset_file)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined.to_csv(dataset_file, index=False)
            else:
                df_new.to_csv(dataset_file, index=False)
            print("💾 데이터셋 저장됨")
            samples = []
        else:
            print("⚠️ 저장할 샘플이 없습니다.")

    elif key == ord('m'):  # 모델 학습
        train_knn_model()

    elif key == ord('r'):  # 데이터 리셋
        reset_dataset()

    elif key == 27:  # ESC
        break

# 종료
cap.release()
cv2.destroyAllWindows()