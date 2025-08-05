import cv2
import numpy as np
import matplotlib.pylab as plt


K = 10 # 군집화 개수
img = cv2.imread('../img/load_line.jpg')
resized_img = cv2.resize(img, (500, 500))
data = resized_img.reshape((-1,3)).astype(np.float32) 


# 데이터 평균을 구할때 소수점 이하값을 가질 수 있으므로 변환
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

# 평균 클리스터링 적용
ret, label, center = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
# 중심값을 정수형으로 변환
center = np.uint8(center)
print(center)

# 군집별 픽셀 비율 계산
unique_labels, counts = np.unique(label, return_counts=True)
ratios = counts / counts.sum()

print("🎨 색상 분석 결과:")
for idx, (bgr, count, ratio) in enumerate(zip(center, counts, ratios)):
    print(f"색상 {idx+1}: BGR={tuple(bgr)}, 픽셀 수={count}, 비율={ratio*100:.2f}%")

# 각 레이블에 해당하는 중심값으로 픽셀 값 선택
res = center[label.flatten()]

# 원본 영상의 형태로 변환
res = res.reshape((resized_img.shape))

# 분포 차트 그리기 
colors_rgb = center[:, ::-1] / 255.0 
plt.figure(figsize=(6,4))
plt.bar(range(K), ratios, color=colors_rgb, tick_label=[f" {i+1}" for i in range(K)])
plt.title("pixel ratio")
plt.ylabel("ratio")
plt.xlabel("color")
plt.ylim(0, 1)
plt.show()

# 결과 출력
merged = np.hstack((resized_img, res))
cv2.imshow('Kmeans color', merged)
cv2.waitKey(0)
cv2.destroyAllWindows()
