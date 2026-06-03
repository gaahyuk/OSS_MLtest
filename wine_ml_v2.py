# KNN k값 / SVM C·gamma 파라미터 변경 실험

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import matplotlib.pyplot as plt

# 데이터셋 로드
wine = load_wine()
X, y = wine.data, wine.target

# Train / Test Split (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"학습: {X_train.shape[0]}개 | 테스트: {X_test.shape[0]}개\n")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# 파라미터 변경 실험 1: KNN - k값 변경
print("=" * 55)
print("[ KNN - n_neighbors 변경 실험 ]")
k_values  = [1, 3, 5, 7, 9, 11, 15]
knn_accs  = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_s))
    knn_accs.append(acc)
    print(f"  KNN (k={k:<3})   Accuracy = {acc:.4f} ({acc*100:.2f}%)")

# 파라미터 변경 실험 2: SVM - C값 변경
print("\n[ SVM (rbf) - C값 변경 실험 ]")
C_values = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
svm_accs = []
for C in C_values:
    svm = SVC(kernel='rbf', C=C, random_state=42)
    svm.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, svm.predict(X_test_s))
    svm_accs.append(acc)
    print(f"  SVM (C={C:<5})  Accuracy = {acc:.4f} ({acc*100:.2f}%)")

# 최적 파라미터로 최종 모델 학습
best_k   = k_values[np.argmax(knn_accs)]
best_C   = C_values[np.argmax(svm_accs)]
print(f"\n[ 최적 파라미터 ]")
print(f"  KNN 최적 k = {best_k}  →  Accuracy = {max(knn_accs):.4f}")
print(f"  SVM 최적 C = {best_C}  →  Accuracy = {max(svm_accs):.4f}")

best_svm = SVC(kernel='rbf', C=best_C, random_state=42)
best_svm.fit(X_train_s, y_train)
print(f"\n[ 최적 SVM (C={best_C}) 분류 보고서 ]")
print(classification_report(y_test, best_svm.predict(X_test_s),
                             target_names=wine.target_names))
print("=" * 55)

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (1) KNN k값 튜닝 곡선
axes[0].plot(k_values, knn_accs, 'o-', color='steelblue', linewidth=2, markersize=8)
axes[0].set_xlabel('n_neighbors (k)')
axes[0].set_ylabel('Accuracy (Test Set)')
axes[0].set_title('KNN - n_neighbors Tuning')
axes[0].set_ylim(0.85, 1.02)
axes[0].grid(True, alpha=0.3)
axes[0].axvline(best_k, color='red', linestyle='--', alpha=0.6, label=f'Best k={best_k}')
axes[0].legend()
for k, acc in zip(k_values, knn_accs):
    axes[0].annotate(f'{acc:.3f}', (k, acc), textcoords="offset points",
                     xytext=(0, 8), ha='center', fontsize=9)

# (2) SVM C값 튜닝 곡선
axes[1].plot(C_values, svm_accs, 's-', color='mediumseagreen', linewidth=2, markersize=8)
axes[1].set_xscale('log')
axes[1].set_xlabel('C (log scale)')
axes[1].set_ylabel('Accuracy (Test Set)')
axes[1].set_title('SVM (rbf) - C값 Tuning')
axes[1].set_ylim(0.85, 1.02)
axes[1].grid(True, alpha=0.3)
axes[1].axvline(best_C, color='red', linestyle='--', alpha=0.6, label=f'Best C={best_C}')
axes[1].legend()
for C, acc in zip(C_values, svm_accs):
    axes[1].annotate(f'{acc:.3f}', (C, acc), textcoords="offset points",
                     xytext=(0, 8), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('wine_results_v2.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n그래프 저장 완료: wine_results_v2.png")
