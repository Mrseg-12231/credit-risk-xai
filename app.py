"""
Ứng dụng Web Phần mềm Đánh giá Rủi ro Tín dụng bằng Học máy có khả năng giải thích (CreditXAI).
Chạy bằng lệnh: python app.py -> mở trình duyệt tại http://localhost:5000
"""

from pathlib import Path
import io

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.xai_engine import CreditRiskEngine

ROOT_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder="templates", static_folder="static")

print("Đang khởi tạo mô hình học máy & XAI Engine (SHAP + LIME)...")
engine = CreditRiskEngine(ROOT_DIR)
print("Khởi tạo hoàn tất! Sẵn sàng phục vụ tại http://localhost:5000")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(ROOT_DIR / "outputs", filename)


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    return jsonify(engine.get_metadata())


@app.route("/api/random-sample", methods=["GET"])
def api_random_sample():
    return jsonify(engine.get_random_test_sample())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    model_name = payload.get("model", engine.default_model)
    data = payload.get("data", {})
    include_lime = bool(payload.get("include_lime", True))
    result = engine.predict_and_explain(data, model_name=model_name, include_lime=include_lime)
    return jsonify(result)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")
    model_name = payload.get("model", engine.default_model)
    data = payload.get("data", {})
    profile = payload.get("profile")
    result = engine.chat_explain(message, data, model_name=model_name, profile=profile)
    return jsonify(result)


@app.route("/api/llm-status", methods=["GET"])
def api_llm_status():
    return jsonify(engine.get_llm_status())


@app.route("/api/llm-config", methods=["POST"])
def api_llm_config():
    payload = request.get_json(silent=True) or {}
    res = engine.set_llm_config(
        api_key=payload.get("api_key"),
        base_url=payload.get("base_url"),
        model=payload.get("model"),
        enabled=bool(payload.get("enabled", True)),
    )
    return jsonify(res)


@app.route("/api/retrain-openml", methods=["POST"])
def api_retrain_openml():
    try:
        return jsonify(engine.retrain_from_openml())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch-test", methods=["GET"])
def api_batch_test():
    model_name = request.args.get("model", engine.default_model)
    df_test_full = engine.X_test.copy()
    df_test_full["class"] = engine.y_test.map({0: "good", 1: "bad"})
    return jsonify(engine.score_batch_df(df_test_full, model_name=model_name, limit=50))


@app.route("/api/batch-upload", methods=["POST"])
def api_batch_upload():
    if "file" not in request.files:
        return jsonify({"error": "Không tìm thấy file CSV tải lên."}), 400
    f = request.files["file"]
    model_name = request.form.get("model", engine.default_model)
    try:
        content = f.read().decode("utf-8")
        df_up = pd.read_csv(io.StringIO(content))
        return jsonify(engine.score_batch_df(df_up, model_name=model_name, limit=100))
    except Exception as exc:
        return jsonify({"error": f"Lỗi đọc file CSV: {exc}"}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
