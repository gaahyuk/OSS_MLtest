# 데이터셋: sklearn load_wine
# 모델: KNN, Decision Tree, SVM 기본 파라미터

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import matplotlib.pyplot as plt

# 1. 데이터셋 로드
wine = load_wine()
X = wine.data
y = wine.target

print("=" * 55)
print("[ 데이터셋 정보 - Wine Dataset ]")
print(f"  전체 샘플 수  : {X.shape[0]}")
print(f"  특성 수       : {X.shape[1]}")
print(f"  클래스        : {wine.target_names}")
print(f"  클래스 분포   : {np.bincount(y)}")
print("=" * 55)

# 2. Train / Test Split (8:2 비율)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n학습 데이터: {X_train.shape[0]}개 | 테스트 데이터: {X_test.shape[0]}개\n")

# 정규화 (KNN, SVM은 스케일 민감)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# 3. 모델 학습 (기본 파라미터)
knn = KNeighborsClassifier(n_neighbors=5)          # 기본값
dt  = DecisionTreeClassifier(random_state=42)      # 기본값
svm = SVC(kernel='rbf', random_state=42)           # 기본값

knn.fit(X_train_s, y_train)
dt.fit(X_train, y_train)
svm.fit(X_train_s, y_train)

# 4. 예측 및 정확도 출력
models = {
    "KNN (k=5)":          (knn, X_test_s),
    "Decision Tree":       (dt,  X_test),
    "SVM (kernel=rbf)":   (svm, X_test_s),
}

print("[ 모델 성능 비교 ]")
accuracies = {}
for name, (model, X_t) in models.items():
    y_pred = model.predict(X_t)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = acc
    print(f"  {name:<25} Accuracy = {acc:.4f} ({acc*100:.2f}%)")

print("\n[ SVM 상세 분류 보고서 ]")
print(classification_report(y_test, svm.predict(X_test_s),
                             target_names=wine.target_names))
print("=" * 55)

# 5. 시각화
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (1) 모델별 정확도 비교
names  = list(accuracies.keys())
values = list(accuracies.values())
colors = ['steelblue', 'coral', 'mediumseagreen']
bars = axes[0].bar(names, values, color=colors, edgecolor='k', linewidth=0.7)
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Comparison (Accuracy)')
axes[0].set_ylim(0.8, 1.05)
for bar, val in zip(bars, values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

# (2) 클래스별 샘플 분포
class_counts = np.bincount(y)
axes[1].bar(wine.target_names, class_counts,
            color=['#e74c3c','#3498db','#2ecc71'], edgecolor='k', linewidth=0.7)
axes[1].set_ylabel('Sample Count')
axes[1].set_title('Wine Class Distribution')
for i, cnt in enumerate(class_counts):
    axes[1].text(i, cnt + 0.5, str(cnt), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('wine_results_v1.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n그래프 저장 완료: wine_results_v1.png")
