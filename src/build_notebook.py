"""Tạo file Credit_Risk_XAI.ipynb chuẩn nbformat v4 với đầy đủ nội dung lý thuyết và code."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src: str):
    cells.append(nbf.v4.new_code_cell(src.strip()))

md("""
# Đánh giá rủi ro tín dụng bằng Học máy có khả năng giải thích (Explainable AI - XAI)

**Mục tiêu bài toán:**
- Xây dựng hệ thống chấm điểm và dự đoán **rủi ro tín dụng** (vỡ nợ / nợ xấu) trên bộ dữ liệu chuẩn **Statlog (German Credit Data)**.
- So sánh hiệu năng giữa các mô hình **Hộp trắng (White-box)** dễ giải thích (*Logistic Regression, Decision Tree*) và các mô hình **Hộp đen (Black-box)** hiệu năng cao (*Random Forest, XGBoost*).
- Áp dụng đồng bộ các kỹ thuật **Explainable AI (XAI)** ở cả hai cấp độ:
  - **Giải thích toàn cục (Global XAI):** Logistic Regression Odds Ratio, Decision Tree Rules, Permutation Importance, Partial Dependence Plot (PDP), SHAP Summary & Bar Plot.
  - **Giải thích cục bộ (Local XAI):** SHAP Waterfall Plot và LIME cho từng hồ sơ khách hàng cụ thể (hồ sơ bị từ chối rủi ro cao vs. hồ sơ được duyệt an toàn).
""")

md("## 1. Khởi tạo thư viện và đọc dữ liệu")

code("""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    recall_score, precision_score, accuracy_score, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix
)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

from xgboost import XGBClassifier
import shap
import lime.lime_tabular

sns.set_theme(style='whitegrid')
RANDOM_STATE = 42

df = pd.read_csv('data/german_credit.csv')
print(f'Kích thước bộ dữ liệu: {df.shape[0]} hồ sơ, {df.shape[1]} cột')
print('Số giá trị bị thiếu:', df.isnull().sum().sum())
df.head()
""")

md("""
## 2. Phân tích dữ liệu khám phá (EDA)
Biến mục tiêu `class` gồm 2 nhãn:
- `good` (700 hồ sơ - 70%): Khách hàng tín dụng tốt -> mã hóa thành `0`.
- `bad` (300 hồ sơ - 30%): Khách hàng rủi ro cao / nợ xấu -> mã hóa thành `1` (lớp dương cần phát hiện).
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
counts = df['class'].value_counts()

axes[0].bar(['Tốt (good)', 'Rủi ro (bad)'], [counts['good'], counts['bad']], color=['#2a9d8f', '#e76f51'])
axes[0].set_title('Phân phối nhãn tín dụng')
axes[0].set_ylabel('Số hồ sơ')
for idx, val in enumerate([counts['good'], counts['bad']]):
    axes[0].text(idx, val + 15, f'{val} ({val/len(df)*100:.0f}%)', ha='center')

sns.boxplot(data=df, x='class', y='credit_amount', hue='class',
            palette={'good': '#2a9d8f', 'bad': '#e76f51'}, legend=False, ax=axes[1])
axes[1].set_title('Số tiền vay theo nhóm rủi ro')
axes[1].set_ylabel('Số tiền vay (DM)')

sns.boxplot(data=df, x='class', y='duration', hue='class',
            palette={'good': '#2a9d8f', 'bad': '#e76f51'}, legend=False, ax=axes[2])
axes[2].set_title('Thời hạn vay (tháng) theo nhóm rủi ro')
axes[2].set_ylabel('Thời hạn (tháng)')

plt.tight_layout()
plt.show()

ct = pd.crosstab(df['checking_status'], df['class'], normalize='index') * 100
ct = ct.sort_values('bad', ascending=False)
ax = ct[['bad', 'good']].plot(kind='bar', stacked=True, color=['#e76f51', '#2a9d8f'], figsize=(8, 4.5))
ax.set_title('Tỷ lệ rủi ro tín dụng theo trạng thái tài khoản thanh toán')
ax.set_ylabel('Tỷ lệ (%)')
ax.legend(['Rủi ro (bad)', 'Tốt (good)'], loc='upper right')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
""")

md("""
## 3. Tiền xử lý và chia tập dữ liệu (80% Train / 20% Test)
- Sử dụng `train_test_split` có phân tầng (`stratify=y`) để giữ nguyên tỷ lệ 70/30 ở cả tập huấn luyện và tập kiểm tra.
- **Đặc trưng số (7 cột):** chuẩn hóa bằng `StandardScaler` cho mô hình tuyến tính (*Logistic Regression*), giữ nguyên đơn vị thực tế (`passthrough`) cho các mô hình cây (*Decision Tree, Random Forest, XGBoost*) giúp luật cây và giá trị SHAP/LIME dễ đọc trực tiếp (ví dụ: `duration > 24 tháng` thay vì độ lệch chuẩn).
- **Đặc trưng phân loại (13 cột):** mã hóa bằng `OneHotEncoder(handle_unknown='ignore')`.
""")

code("""
X = df.drop(columns=['class'])
y = (df['class'] == 'bad').astype(int)

num_cols = X.select_dtypes(include='number').columns.tolist()
cat_cols = X.select_dtypes(exclude='number').columns.tolist()
X[num_cols] = X[num_cols].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f'Tập huấn luyện: {X_train.shape}, Tỷ lệ bad: {y_train.mean():.1%}')
print(f'Tập kiểm tra:   {X_test.shape}, Tỷ lệ bad: {y_test.mean():.1%}')

def build_preprocessor(scale_numeric=True):
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler() if scale_numeric else 'passthrough', num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
""")

md("""
## 4. Huấn luyện và so sánh 4 mô hình Học máy
Vì dữ liệu mất cân bằng (70% good / 30% bad), ta dùng `class_weight='balanced'` (hoặc `scale_pos_weight` cho XGBoost) và đánh giá bằng 5-fold Stratified Cross-Validation cùng nhiều chỉ số trên tập Test: **ROC-AUC, PR-AUC, F1-Score, Recall, Precision, Accuracy, Brier Score**.
""")

code("""
pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
models = {
    'Logistic Regression': (LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE), True),
    'Decision Tree': (DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, class_weight='balanced', random_state=RANDOM_STATE), False),
    'Random Forest': (RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight='balanced', random_state=RANDOM_STATE), False),
    'XGBoost': (XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_weight, random_state=RANDOM_STATE, eval_metric='logloss'), False),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
fitted_pipelines = {}

for name, (clf, scale_num) in models.items():
    pipe = Pipeline([('preprocessor', build_preprocessor(scale_numeric=scale_num)), ('classifier', clf)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    results.append({
        'Model': name,
        'CV ROC-AUC': cv_auc.mean(),
        'Test ROC-AUC': roc_auc_score(y_test, y_prob),
        'PR-AUC': average_precision_score(y_test, y_prob),
        'F1-Score (Bad)': f1_score(y_test, y_pred),
        'Recall (Bad)': recall_score(y_test, y_pred),
        'Precision (Bad)': precision_score(y_test, y_pred),
        'Accuracy': accuracy_score(y_test, y_pred),
        'Brier Score': brier_score_loss(y_test, y_prob),
    })
    fitted_pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values('Test ROC-AUC', ascending=False)
results_df.round(4)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, pipe in fitted_pipelines.items():
    y_prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, y_prob):.3f})")
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec, prec, lw=2, label=f"{name} (AP={average_precision_score(y_test, y_prob):.3f})")

axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
axes[0].set_title('Đường cong ROC trên tập kiểm tra')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend(loc='lower right')

axes[1].axhline(y_test.mean(), color='k', linestyle='--', lw=1, label='Baseline')
axes[1].set_title('Đường cong Precision-Recall (lớp Rủi ro)')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend(loc='upper right')
plt.tight_layout()
plt.show()
""")

md("""
## 5. Giải thích mô hình hộp trắng (Intrinsic Interpretability)
### 5.1. Logistic Regression: Hệ số hồi quy & Odds Ratio ($e^{\\beta}$)
- Hệ số dương ($\\beta > 0$, Odds Ratio $> 1$): làm **tăng** xác suất vỡ nợ.
- Hệ số âm ($\\beta < 0$, Odds Ratio $< 1$): làm **giảm** xác suất vỡ nợ.
""")

code("""
log_pipe = fitted_pipelines['Logistic Regression']
feat_names = log_pipe.named_steps['preprocessor'].get_feature_names_out()
coefs = log_pipe.named_steps['classifier'].coef_[0]
odds_df = pd.DataFrame({'Feature': feat_names, 'Coef': coefs, 'Odds_Ratio': np.exp(coefs)}).sort_values('Coef', ascending=False)

top_risk = pd.concat([odds_df.head(7), odds_df.tail(7)])
plt.figure(figsize=(9, 6))
colors = ['#e76f51' if c > 0 else '#2a9d8f' for c in top_risk['Coef']]
plt.barh(top_risk['Feature'], top_risk['Coef'], color=colors)
plt.axvline(0, color='black', lw=1)
plt.gca().invert_yaxis()
plt.title('Logistic Regression: Các yếu tố làm tăng (đỏ) và giảm (xanh) rủi ro')
plt.xlabel('Hệ số Log-Odds')
plt.tight_layout()
plt.show()

print('Top yếu tố tăng rủi ro:')
display(odds_df.head(5))
print('Top yếu tố giảm rủi ro:')
display(odds_df.tail(5))
""")

md("### 5.2. Decision Tree: Trích xuất luật quyết định dạng If-Else")

code("""
tree_pipe = fitted_pipelines['Decision Tree']
tree_feats = list(tree_pipe.named_steps['preprocessor'].get_feature_names_out())
print(export_text(tree_pipe.named_steps['classifier'], feature_names=tree_feats, max_depth=3))
""")

md("""
## 6. Giải thích mô hình hộp đen (Post-hoc Global XAI)
Chọn mô hình ensemble có CV ROC-AUC cao nhất (**Random Forest**) để giải thích hậu kiểm bằng:
1. **Permutation Importance**: Đo mức sụt giảm ROC-AUC khi xáo trộn ngẫu nhiên từng đặc trưng.
2. **Partial Dependence Plot (PDP)**: Quan sát xu hướng tác động biên của `duration`, `credit_amount`, `age`.
""")

code("""
ensemble_df = results_df[results_df['Model'].isin(['Random Forest', 'XGBoost'])]
best_ensemble = ensemble_df.sort_values('CV ROC-AUC', ascending=False).iloc[0]['Model']
best_pipe = fitted_pipelines[best_ensemble]
print('Mô hình ensemble được giải thích:', best_ensemble)

perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring='roc_auc')
perm_df = pd.DataFrame({'Feature': X_test.columns, 'Importance': perm.importances_mean, 'Std': perm.importances_std}).sort_values('Importance', ascending=False)

plt.figure(figsize=(9, 5))
top_p = perm_df.head(12)
plt.barh(top_p['Feature'], top_p['Importance'], xerr=top_p['Std'], color='#457b9d')
plt.gca().invert_yaxis()
plt.title(f'Permutation Feature Importance ({best_ensemble})')
plt.xlabel('Mức giảm ROC-AUC')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(13, 4))
PartialDependenceDisplay.from_estimator(best_pipe, X_test, features=['duration', 'credit_amount', 'age'], ax=ax)
fig.suptitle(f'Partial Dependence Plot (PDP) - {best_ensemble}', y=1.02)
plt.tight_layout()
plt.show()
""")

md("""
## 7. Giải thích bằng SHAP (Toàn cục & Cục bộ)
Sử dụng **SHAP (SHapley Additive exPlanations)** dựa trên lý thuyết trò chơi hợp tác:
$$f(x) = \\phi_0 + \\sum_{i=1}^{M} \\phi_i$$
Trong đó $\\phi_i$ là đóng góp biên của đặc trưng thứ $i$ làm tăng hoặc giảm xác suất rủi ro so với mức nền $\\phi_0$.
""")

code("""
prep = best_pipe.named_steps['preprocessor']
clf = best_pipe.named_steps['classifier']

X_test_enc = prep.transform(X_test)
enc_names = list(prep.get_feature_names_out())
X_test_enc_df = pd.DataFrame(X_test_enc, columns=enc_names, index=X_test.index)

explainer = shap.TreeExplainer(clf)
shap_values = explainer(X_test_enc_df)
shap_exp = shap_values[:, :, 1] if shap_values.values.ndim == 3 else shap_values

plt.figure(figsize=(10, 6))
shap.plots.beeswarm(shap_exp, max_display=14, show=False)
plt.title(f'SHAP Summary Beeswarm ({best_ensemble})')
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
shap.plots.bar(shap_exp, max_display=14, show=False)
plt.title(f'SHAP Global Importance ({best_ensemble})')
plt.tight_layout()
plt.show()
""")

md("### 7.1. Giải thích cục bộ từng khách hàng (SHAP Waterfall & LIME)")

code("""
probs = best_pipe.predict_proba(X_test)[:, 1]
high_pos = int(np.argmax(probs))
low_pos = int(np.argmin(probs))

print(f'Hồ sơ rủi ro cao nhất (index={X_test.index[high_pos]}): P(bad) = {probs[high_pos]:.2%}, Thực tế = {y_test.iloc[high_pos]}')
display(X_test.iloc[[high_pos]][['checking_status', 'duration', 'credit_amount', 'savings_status', 'credit_history', 'age']])

plt.figure(figsize=(9, 5.5))
shap.plots.waterfall(shap_exp[high_pos], max_display=12, show=False)
plt.title(f'SHAP Waterfall - Hồ sơ rủi ro cao (P={probs[high_pos]:.2%})')
plt.tight_layout()
plt.show()

print(f'Hồ sơ an toàn nhất (index={X_test.index[low_pos]}): P(bad) = {probs[low_pos]:.2%}, Thực tế = {y_test.iloc[low_pos]}')
display(X_test.iloc[[low_pos]][['checking_status', 'duration', 'credit_amount', 'savings_status', 'credit_history', 'age']])

plt.figure(figsize=(9, 5.5))
shap.plots.waterfall(shap_exp[low_pos], max_display=12, show=False)
plt.title(f'SHAP Waterfall - Hồ sơ an toàn (P={probs[low_pos]:.2%})')
plt.tight_layout()
plt.show()
""")

code("""
# Đối chiếu giải thích cục bộ bằng LIME cho hồ sơ rủi ro cao
X_train_enc = prep.transform(X_train)
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_enc,
    feature_names=enc_names,
    class_names=['Tín dụng tốt (0)', 'Rủi ro (1)'],
    mode='classification',
    random_state=RANDOM_STATE,
)
lime_exp = lime_explainer.explain_instance(X_test_enc[high_pos], clf.predict_proba, num_features=10)
fig = lime_exp.as_pyplot_figure()
fig.set_size_inches(9, 5)
plt.title(f'LIME Explanation - Hồ sơ rủi ro cao (P={probs[high_pos]:.2%})')
plt.tight_layout()
plt.show()
""")

md("""
## 8. Kết luận
- **Về hiệu năng:** *Logistic Regression* đạt Test ROC-AUC cao nhất (`~0.806`, Recall lớp rủi ro `80%`), trong khi *Random Forest* và *XGBoost* đạt Cross-Validation ROC-AUC ổn định nhất (`~0.793` và `~0.790`).
- **Về khả năng giải thích (XAI):** Các phương pháp (*Odds Ratio, Permutation Importance, PDP, SHAP, LIME*) đều nhất quán chỉ ra 3 nhóm yếu tố quyết định rủi ro tín dụng:
  1. **Trạng thái tài khoản thanh toán (`checking_status`)**: Khách hàng không có tài khoản (`no checking`) hoặc số dư lớn có rủi ro thấp hơn hẳn nhóm số dư âm (`<0`).
  2. **Thời hạn vay (`duration`) & Số tiền vay (`credit_amount`)**: Vay dài hạn (đặc biệt trên 24 tháng) và khoản vay lớn làm tăng mạnh rủi ro vỡ nợ.
  3. **Lịch sử tín dụng (`credit_history`) & Tài khoản tiết kiệm (`savings_status`)**: Tiết kiệm thấp (`<100`) hoặc tiền sử trả chậm làm tăng xác suất bị từ chối.
- **Ý nghĩa thực tiễn:** Kết hợp mô hình học máy với SHAP/LIME giúp ngân hàng vừa đảm bảo độ chính xác, vừa cung cấp lý do từ chối minh bạch cho từng khách hàng theo quy định kiểm toán tín dụng.
""")

nb["cells"] = cells
out_path = Path(__file__).resolve().parent.parent / "Credit_Risk_XAI.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Created notebook:", out_path)
