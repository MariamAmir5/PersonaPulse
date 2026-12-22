# -*- coding: utf-8 -*-
"""PersonaPulse - Complete Local Modified Code"""

import os
import shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==============================================================================
# 1. تحميل البيانات من المسار المحلي (Load Local Data)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
data_path = BASE_DIR / "customer_rfm.csv"
output_dir = BASE_DIR / "Output"
os.makedirs(output_dir, exist_ok=True)

rfm = pd.read_csv(data_path)

# التأكد من أن CustomerID هو الـ Index إذا كان موجوداً كعمود
if 'CustomerID' in rfm.columns:
    rfm = rfm.set_index('CustomerID')

# تنظيف أي قيم مفقودة أو غير صالحة
rfm = rfm.dropna().copy()

print("Dataset Shape:", rfm.shape)
print("Columns:", rfm.columns.tolist())

# ==============================================================================
# 2. تحجيم بيانات RFM الأساسية وحفظها
# ==============================================================================
rfm_features_cols = ['Recency', 'Frequency', 'Monetary']
rfm_log = np.log1p(rfm[rfm_features_cols].clip(lower=0))

scaler = StandardScaler()
scaled_values = scaler.fit_transform(rfm_log)

rfm_scaled_df = pd.DataFrame(
    scaled_values,
    columns=rfm_features_cols,
    index=rfm.index
)

rfm_scaled_df.to_csv(os.path.join(output_dir, 'customer_rfm_scaled.csv'))
joblib.dump(scaler, os.path.join(output_dir, 'rfm_scaler.pkl'))

# ==============================================================================
# 3. تجهيز بيانات التصنيف (Classification Task: Customer Churn)
# ==============================================================================
customer_features = rfm.copy()

# إذا لم يكن عمود Churn موجوداً في الملف، يتم إنشاؤه بناءً على فترة الانقطاع (> 90 يوم)
if 'Churn' not in customer_features.columns:
    customer_features['Churn'] = (customer_features['Recency'] > 90).astype(int)

# استبعاد Recency لمنع التسريب المباشر لأن Churn مُعرَّف بـ (Recency > 90)
features = [col for col in customer_features.columns if col not in ('Churn', 'Recency')]
X = customer_features[features]
y = customer_features['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ==============================================================================
# 4. تدريب وتحسين موديل KNN (مع ضبط المعاملات لتقليل Overfitting)
# ==============================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

knn_pipeline = Pipeline([
    ('power', PowerTransformer()),   # معالجة التوزيع الملتوي والقيم المتطرفة
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])

param_grid_knn = {
    'knn__n_neighbors': [15, 21, 25, 31, 35, 41, 45, 51],
    'knn__weights': ['uniform'],                      # وزن موحد لتجنب حفظ بيانات التدريب
    'knn__metric': ['euclidean', 'manhattan']         # نوع المسافة
}

knn_grid = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=param_grid_knn,
    cv=cv,
    scoring='f1_macro',                               # توازن بين الدقة وتكافؤ الفئتين
    n_jobs=-1
)

knn_grid.fit(X_train, y_train)

print("\nBest KNN Parameters:", knn_grid.best_params_)
print("Best KNN CV Macro F1:", round(knn_grid.best_score_, 4))

best_knn = knn_grid.best_estimator_
y_train_pred_knn = best_knn.predict(X_train)
y_pred_knn = best_knn.predict(X_test)
knn_cv_scores = cross_val_score(best_knn, X, y, cv=cv, scoring='accuracy', n_jobs=-1)

print("\nKNN Model Evaluation")
print("--------------------")
print("Train Accuracy:", round(accuracy_score(y_train, y_train_pred_knn), 4))
print("Test Accuracy:", round(accuracy_score(y_test, y_pred_knn), 4))
print(f"5-Fold CV Accuracy: {knn_cv_scores.mean():.4f} +/- {knn_cv_scores.std():.4f}")
print("Macro F1:", round(f1_score(y_test, y_pred_knn, average='macro', zero_division=0), 4))
print("Precision:", round(precision_score(y_test, y_pred_knn, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred_knn, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred_knn, zero_division=0), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred_knn, zero_division=0))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))

# ==============================================================================
# 5. تدريب وتحسين موديل SVM (مع ضبط التنظيم Regularization)
# ==============================================================================
svm_pipeline = Pipeline([
    ('power', PowerTransformer()),   # معالجة التوزيع الملتوي والقيم المتطرفة
    ('scaler', StandardScaler()),
    ('svm', SVC(random_state=42))
])

param_grid_svm = [
    {
        'svm__kernel': ['linear'],
        'svm__C': [0.05, 0.1, 0.5, 1, 5],
        'svm__class_weight': [None, 'balanced']
    },
    {
        'svm__kernel': ['rbf'],
        'svm__C': [0.1, 0.5, 1, 2, 5],                # تقييد C لتقليل Overfitting
        'svm__gamma': ['scale', 0.01, 0.05, 0.1],     # قيم منظّمة لـ gamma
        'svm__class_weight': [None, 'balanced']       # موازنة الفئات
    }
]

svm_grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=param_grid_svm,
    cv=cv,
    scoring='f1_macro',                               # توازن بين الدقة وتكافؤ الفئتين
    n_jobs=-1
)

svm_grid.fit(X_train, y_train)

print("\nBest SVM Parameters:", svm_grid.best_params_)
print("Best SVM CV Macro F1:", round(svm_grid.best_score_, 4))

best_svm = svm_grid.best_estimator_
y_train_pred_svm = best_svm.predict(X_train)
y_pred_svm = best_svm.predict(X_test)
svm_cv_scores = cross_val_score(best_svm, X, y, cv=cv, scoring='accuracy', n_jobs=-1)

print("\nSVM Model Evaluation")
print("--------------------")
print("Train Accuracy:", round(accuracy_score(y_train, y_train_pred_svm), 4))
print("Test Accuracy:", round(accuracy_score(y_test, y_pred_svm), 4))
print(f"5-Fold CV Accuracy: {svm_cv_scores.mean():.4f} +/- {svm_cv_scores.std():.4f}")
print("Macro F1:", round(f1_score(y_test, y_pred_svm, average='macro', zero_division=0), 4))
print("Precision:", round(precision_score(y_test, y_pred_svm, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred_svm, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred_svm, zero_division=0), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred_svm, zero_division=0))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))

# ==============================================================================
# 6. مقارنة KNN و SVM وحفظ النماذج
# ==============================================================================
comparison = pd.DataFrame({
    'Model': ['KNN', 'SVM'],
    'Train Accuracy': [accuracy_score(y_train, y_train_pred_knn), accuracy_score(y_train, y_train_pred_svm)],
    'Accuracy': [accuracy_score(y_test, y_pred_knn), accuracy_score(y_test, y_pred_svm)],
    'CV Accuracy Mean': [knn_cv_scores.mean(), svm_cv_scores.mean()],
    'CV Accuracy Std': [knn_cv_scores.std(), svm_cv_scores.std()],
    'Macro F1': [f1_score(y_test, y_pred_knn, average='macro', zero_division=0), f1_score(y_test, y_pred_svm, average='macro', zero_division=0)],
    'Precision': [precision_score(y_test, y_pred_knn, zero_division=0), precision_score(y_test, y_pred_svm, zero_division=0)],
    'Recall': [recall_score(y_test, y_pred_knn, zero_division=0), recall_score(y_test, y_pred_svm, zero_division=0)],
    'F1 Score': [f1_score(y_test, y_pred_knn, zero_division=0), f1_score(y_test, y_pred_svm, zero_division=0)]
})

print("\nModel Comparison:")
print(comparison.round(4))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Macro F1']
knn_scores = [comparison.loc[0, m] for m in metrics]
svm_scores = [comparison.loc[1, m] for m in metrics]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 5))
plt.bar(x - width/2, knn_scores, width, label='KNN')
plt.bar(x + width/2, svm_scores, width, label='SVM')
plt.xticks(x, metrics)
plt.ylabel('Score')
plt.title('KNN vs SVM Performance Comparison')
plt.ylim(0, 1)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'model_comparison_chart.png'))
plt.close()

# ==============================================================================
# 7. تجميع العملاء باستخدام K-Means (Customer Segmentation)
# ==============================================================================
final_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
final_labels = final_kmeans.fit_predict(rfm_scaled_df)

rfm_clustered = rfm[rfm_features_cols].copy()
rfm_clustered['Cluster'] = final_labels

cluster_names = {
    0: 'Champions',
    1: 'At-Risk Customers',
    2: 'Recent Customers',
    3: 'Mid-Value Customers'
}
rfm_clustered['Segment'] = rfm_clustered['Cluster'].map(cluster_names)

segment_summary = rfm_clustered.groupby('Segment').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean',
    'Cluster': 'count'
}).rename(columns={'Cluster': 'Customer Count'})

segment_summary['Percentage'] = segment_summary['Customer Count'] / len(rfm_clustered) * 100

recommendations = {
    'Champions': 'Offer VIP benefits and exclusive rewards.',
    'At-Risk Customers': 'Send reactivation campaigns and special discounts.',
    'Recent Customers': 'Offer repeat purchase deals and welcome offers.',
    'Mid-Value Customers': 'Provide loyalty rewards and personalized recommendations.'
}
rfm_clustered['Recommendation'] = rfm_clustered['Segment'].map(recommendations)

# ==============================================================================
# 8. حفظ جميع النماذج والنتائج في مجلد Output المحلي
# ==============================================================================
models_dir = os.path.join(output_dir, 'models')
data_out_dir = os.path.join(output_dir, 'data')
os.makedirs(models_dir, exist_ok=True)
os.makedirs(data_out_dir, exist_ok=True)

joblib.dump(best_knn, os.path.join(models_dir, 'knn_model.pkl'))
joblib.dump(best_svm, os.path.join(models_dir, 'svm_model.pkl'))
joblib.dump(final_kmeans, os.path.join(models_dir, 'kmeans_model.pkl'))
joblib.dump(scaler, os.path.join(models_dir, 'rfm_scaler.pkl'))

comparison.to_csv(os.path.join(data_out_dir, 'model_comparison.csv'), index=False)
segment_summary.to_csv(os.path.join(data_out_dir, 'segment_summary.csv'))
rfm_clustered.to_csv(os.path.join(data_out_dir, 'final_customer_segments.csv'))

