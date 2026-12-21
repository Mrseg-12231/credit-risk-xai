"""
Đánh giá rủi ro tín dụng bằng học máy có khả năng giải thích (Explainable AI - XAI).
Dataset: Statlog (German Credit Data) - 1000 hồ sơ vay vốn, 20 đặc trưng.
Mục tiêu: Dự đoán xác suất rủi ro tín dụng (class = bad -> 1, good -> 0)
và giải thích mô hình bằng Intrinsic XAI, Permutation Importance, PDP, SHAP và LIME.
"""

from pathlib import Path
import warnings

import lime.lime_tabular
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.compose import ColumnTransformer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42


def load_and_prepare_data(csv_path: Path):
    """Đọc dữ liệu German Credit và tách biến đầu vào X, biến mục tiêu nhị phân y."""
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["class"])
    # 1 = Rủi ro cao (bad), 0 = Tín dụng tốt (good)
    y = (df["class"] == "bad").astype(int)
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    # Ép kiểu float64 để PartialDependenceDisplay hoạt động ổn định
    X[num_cols] = X[num_cols].astype(float)
    return df, X, y, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols, scale_numeric: bool = True):
    """Tạo bộ tiền xử lý: chuẩn hóa biến số (cho mô hình tuyến tính) và One-Hot Encoding."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )


def get_models(pos_weight: float):
    """Khởi tạo 4 mô hình từ white-box (dễ giải thích) đến black-box (hiệu năng cao)."""
    return {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=15,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
            ),
            False,
        ),
    }


def evaluate_models(X_train, X_test, y_train, y_test, num_cols, cat_cols):
    """Huấn luyện, đánh giá Cross-Validation và Test Set cho tất cả mô hình."""
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    models = get_models(pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    fitted_pipelines = {}

    for name, (clf, scale_num) in models.items():
        pipe = Pipeline(
            [
                (
                    "preprocessor",
                    build_preprocessor(num_cols, cat_cols, scale_numeric=scale_num),
                ),
                ("classifier", clf),
            ]
        )
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        results.append(
            {
                "Model": name,
                "CV ROC-AUC (mean)": cv_auc.mean(),
                "CV ROC-AUC (std)": cv_auc.std(),
                "Test ROC-AUC": roc_auc_score(y_test, y_prob),
                "PR-AUC": average_precision_score(y_test, y_prob),
                "F1-Score (Bad)": f1_score(y_test, y_pred),
                "Recall (Bad)": recall_score(y_test, y_pred),
                "Precision (Bad)": precision_score(y_test, y_pred),
                "Accuracy": accuracy_score(y_test, y_pred),
                "Brier Score": brier_score_loss(y_test, y_prob),
            }
        )
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("Test ROC-AUC", ascending=False)
    return results_df, fitted_pipelines


def save_eda_plots(df: pd.DataFrame, output_dir: Path):
    """Lưu các biểu đồ phân tích dữ liệu khám phá (EDA)."""
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    counts = df["class"].value_counts()
    axes[0].bar(
        ["Tốt (good)", "Rủi ro (bad)"],
        [counts["good"], counts["bad"]],
        color=["#2a9d8f", "#e76f51"],
    )
    axes[0].set_title("Phân phối nhãn tín dụng")
    axes[0].set_ylabel("Số hồ sơ")
    for idx, val in enumerate([counts["good"], counts["bad"]]):
        axes[0].text(idx, val + 15, f"{val} ({val/len(df)*100:.0f}%)", ha="center")

    sns.boxplot(
        data=df,
        x="class",
        y="credit_amount",
        hue="class",
        palette={"good": "#2a9d8f", "bad": "#e76f51"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Số tiền vay theo nhóm rủi ro")
    axes[1].set_xlabel("Nhãn tín dụng")
    axes[1].set_ylabel("Số tiền vay (DM)")

    sns.boxplot(
        data=df,
        x="class",
        y="duration",
        hue="class",
        palette={"good": "#2a9d8f", "bad": "#e76f51"},
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Thời hạn vay (tháng) theo nhóm rủi ro")
    axes[2].set_xlabel("Nhãn tín dụng")
    axes[2].set_ylabel("Thời hạn (tháng)")

    plt.tight_layout()
    plt.savefig(output_dir / "01_eda_overview.png", dpi=150)
    plt.close()

    # Tỷ lệ rủi ro theo trạng thái tài khoản vãng lai
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ct = pd.crosstab(df["checking_status"], df["class"], normalize="index") * 100
    ct = ct.sort_values("bad", ascending=False)
    ct[["bad", "good"]].plot(
        kind="bar", stacked=True, color=["#e76f51", "#2a9d8f"], ax=ax
    )
    ax.set_title("Tỷ lệ rủi ro tín dụng theo số dư tài khoản thanh toán")
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_xlabel("Trạng thái tài khoản thanh toán (checking_status)")
    ax.legend(["Rủi ro (bad)", "Tốt (good)"], loc="upper right")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "02_checking_status_risk.png", dpi=150)
    plt.close()


def save_evaluation_plots(fitted_pipelines, X_test, y_test, best_name: str, output_dir: Path):
    """Lưu đường cong ROC, Precision-Recall và Confusion Matrix của mô hình tốt nhất."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, lw=2, label=f"{name} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Đường cong ROC trên tập kiểm tra")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].axhline(y_test.mean(), color="k", linestyle="--", lw=1, label="Baseline")
    axes[1].set_title("Đường cong Precision-Recall (lớp Rủi ro)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_dir / "03_roc_pr_curves.png", dpi=150)
    plt.close()

    best_pipe = fitted_pipelines[best_name]
    cm = confusion_matrix(y_test, best_pipe.predict(X_test))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Dự đoán: Tốt (0)", "Dự đoán: Rủi ro (1)"],
        yticklabels=["Thực tế: Tốt (0)", "Thực tế: Rủi ro (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(output_dir / "04_confusion_matrix.png", dpi=150)
    plt.close()


def run_xai_suite(fitted_pipelines, X_train, X_test, y_test, best_name: str, output_dir: Path):
    """Chạy toàn bộ các kỹ thuật giải thích XAI: Logistic Odds, Tree Rules, Permutation, PDP, SHAP, LIME."""
    # 1. Intrinsic: Logistic Regression Odds Ratio
    log_pipe = fitted_pipelines["Logistic Regression"]
    feature_names = log_pipe.named_steps["preprocessor"].get_feature_names_out()
    coefs = log_pipe.named_steps["classifier"].coef_[0]
    odds_df = pd.DataFrame(
        {"Feature": feature_names, "Coef": coefs, "Odds_Ratio": np.exp(coefs)}
    ).sort_values("Coef", ascending=False)
    top_risk = pd.concat([odds_df.head(7), odds_df.tail(7)])

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#e76f51" if c > 0 else "#2a9d8f" for c in top_risk["Coef"]]
    ax.barh(top_risk["Feature"], top_risk["Coef"], color=colors)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("Logistic Regression: Hệ số tác động tới rủi ro tín dụng (Log-Odds)")
    ax.set_xlabel("Hệ số (Dương = tăng rủi ro vỡ nợ, Âm = giảm rủi ro)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / "05_logistic_coefficients.png", dpi=150)
    plt.close()

    # 2. Intrinsic: Decision Tree Rules
    tree_pipe = fitted_pipelines["Decision Tree"]
    tree_features = list(tree_pipe.named_steps["preprocessor"].get_feature_names_out())
    tree_rules = export_text(
        tree_pipe.named_steps["classifier"], feature_names=tree_features, max_depth=3
    )

    # 3. Model-Agnostic Global: Permutation Importance trên mô hình black-box tốt nhất (XGBoost / Random Forest)
    best_pipe = fitted_pipelines[best_name]
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
    )
    perm_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": perm.importances_mean,
            "Std": perm.importances_std,
        }
    ).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    top_perm = perm_df.head(12)
    ax.barh(
        top_perm["Feature"],
        top_perm["Importance"],
        xerr=top_perm["Std"],
        color="#457b9d",
    )
    ax.invert_yaxis()
    ax.set_title(f"Permutation Feature Importance ({best_name}, ROC-AUC drop)")
    ax.set_xlabel("Mức giảm ROC-AUC khi hoán vị đặc trưng")
    plt.tight_layout()
    plt.savefig(output_dir / "06_permutation_importance.png", dpi=150)
    plt.close()

    # 4. Partial Dependence Plot (PDP) cho các biến số quan trọng
    fig, ax = plt.subplots(figsize=(13, 4))
    PartialDependenceDisplay.from_estimator(
        best_pipe,
        X_test,
        features=["duration", "credit_amount", "age"],
        ax=ax,
    )
    fig.suptitle(f"Partial Dependence Plot (PDP) - {best_name}", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "07_pdp_numeric.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. SHAP (TreeExplainer trên mô hình cây tốt nhất: XGBoost hoặc Random Forest)
    tree_model_name = "XGBoost" if best_name in ["XGBoost", "Random Forest"] else "Random Forest"
    if best_name in ["XGBoost", "Random Forest"]:
        tree_model_name = best_name
    tree_pipe_shap = fitted_pipelines[tree_model_name]
    prep = tree_pipe_shap.named_steps["preprocessor"]
    clf = tree_pipe_shap.named_steps["classifier"]

    X_test_enc = prep.transform(X_test)
    enc_names = list(prep.get_feature_names_out())
    X_test_enc_df = pd.DataFrame(X_test_enc, columns=enc_names, index=X_test.index)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer(X_test_enc_df)
    # Nếu là Random Forest nhị phân trả về shape (n, features, 2) -> lấy lớp 1 (rủi ro)
    if shap_values.values.ndim == 3:
        shap_exp = shap_values[:, :, 1]
    else:
        shap_exp = shap_values

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_exp, max_display=14, show=False)
    plt.title(f"SHAP Summary Beeswarm ({tree_model_name})")
    plt.tight_layout()
    plt.savefig(output_dir / "08_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 5.5))
    shap.plots.bar(shap_exp, max_display=14, show=False)
    plt.title(f"SHAP Global Feature Importance ({tree_model_name})")
    plt.tight_layout()
    plt.savefig(output_dir / "09_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Local SHAP: chọn 1 hồ sơ rủi ro cao nhất và 1 hồ sơ an toàn nhất
    probs = tree_pipe_shap.predict_proba(X_test)[:, 1]
    high_risk_pos = int(np.argmax(probs))
    low_risk_pos = int(np.argmin(probs))

    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(shap_exp[high_risk_pos], max_display=12, show=False)
    plt.title(f"SHAP Waterfall - Hồ sơ rủi ro cao (P={probs[high_risk_pos]:.2%})")
    plt.tight_layout()
    plt.savefig(output_dir / "10_shap_waterfall_high_risk.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(shap_exp[low_risk_pos], max_display=12, show=False)
    plt.title(f"SHAP Waterfall - Hồ sơ an toàn (P={probs[low_risk_pos]:.2%})")
    plt.tight_layout()
    plt.savefig(output_dir / "11_shap_waterfall_low_risk.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 6. LIME trên không gian đặc trưng đã mã hóa (để so sánh trực tiếp với SHAP)
    X_train_enc = prep.transform(X_train)
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_enc,
        feature_names=enc_names,
        class_names=["Tín dụng tốt (0)", "Rủi ro (1)"],
        mode="classification",
        random_state=RANDOM_STATE,
    )
    lime_exp_high = lime_explainer.explain_instance(
        X_test_enc[high_risk_pos],
        clf.predict_proba,
        num_features=10,
    )
    fig = lime_exp_high.as_pyplot_figure()
    fig.set_size_inches(9, 5)
    plt.title(f"LIME Local Explanation - Hồ sơ rủi ro cao (P={probs[high_risk_pos]:.2%})")
    plt.tight_layout()
    plt.savefig(output_dir / "12_lime_high_risk.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "odds_df": odds_df,
        "tree_rules": tree_rules,
        "perm_df": perm_df,
        "high_risk_pos": high_risk_pos,
        "low_risk_pos": low_risk_pos,
        "high_risk_prob": float(probs[high_risk_pos]),
        "low_risk_prob": float(probs[low_risk_pos]),
        "lime_high_list": lime_exp_high.as_list(),
        "tree_model_name": tree_model_name,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "german_credit.csv"
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    df, X, y, num_cols, cat_cols = load_and_prepare_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    save_eda_plots(df, output_dir)
    results_df, fitted_pipelines = evaluate_models(
        X_train, X_test, y_train, y_test, num_cols, cat_cols
    )
    print("=== BANG SO SANH MO HINH ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    # Chọn mô hình ensemble (Random Forest / XGBoost) có CV ROC-AUC cao nhất để giải thích hậu kiểm (post-hoc XAI)
    ensemble_df = results_df[results_df["Model"].isin(["Random Forest", "XGBoost"])]
    best_ensemble = ensemble_df.sort_values("CV ROC-AUC (mean)", ascending=False).iloc[0]["Model"]
    print(f"\nMô hình có Test ROC-AUC cao nhất: {best_name}")
    print(f"Mô hình ensemble có CV ROC-AUC cao nhất (dùng cho Post-hoc XAI): {best_ensemble}")
    save_evaluation_plots(fitted_pipelines, X_test, y_test, best_name, output_dir)

    xai_info = run_xai_suite(
        fitted_pipelines, X_train, X_test, y_test, best_ensemble, output_dir
    )
    print("\n=== TOP 5 LOGISTIC REGRESSION ODDS RATIOS (TANG RUI RO) ===")
    print(xai_info["odds_df"].head(5).to_string(index=False))
    print("\n=== TOP 5 LOGISTIC REGRESSION ODDS RATIOS (GIAM RUI RO) ===")
    print(xai_info["odds_df"].tail(5).to_string(index=False))

    print("\n=== TOP 5 DAC TRUNG QUAN TRONG (PERMUTATION) ===")
    print(xai_info["perm_df"].head(5).to_string(index=False))

    print("\n=== LUAT QUYET DINH TU DECISION TREE (DEPTH <= 3) ===")
    print(xai_info["tree_rules"])

    hi_idx = X_test.index[xai_info["high_risk_pos"]]
    lo_idx = X_test.index[xai_info["low_risk_pos"]]
    print(
        f"\nHo so rui ro cao (index={hi_idx}, thuc te={y_test.iloc[xai_info['high_risk_pos']]}), P(bad)={xai_info['high_risk_prob']:.2%}"
    )
    print(X_test.loc[hi_idx, ["checking_status", "duration", "credit_amount", "savings_status", "credit_history", "age"]].to_dict())
    print("Giai thich LIME (top 5):", xai_info["lime_high_list"][:5])
    print(
        f"\nHo so an toan (index={lo_idx}, thuc te={y_test.iloc[xai_info['low_risk_pos']]}), P(bad)={xai_info['low_risk_prob']:.2%}"
    )
    print(X_test.loc[lo_idx, ["checking_status", "duration", "credit_amount", "savings_status", "credit_history", "age"]].to_dict())


if __name__ == "__main__":
    main()
