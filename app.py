"""
Ứng dụng Web Phần mềm Đánh giá Rủi ro Tín dụng bằng Học máy có khả năng giải thích (CreditXAI).
Chạy bằng lệnh: python app.py -> mở trình duyệt tại http://localhost:5000
Hỗ trợ đóng gói desktop Windows (.exe) qua desktop_app.py.
"""

from pathlib import Path
import io
import sys
import threading

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.xai_engine import CreditRiskEngine, get_realtime_info


def get_bundle_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


BUNDLE_DIR = get_bundle_dir()
APP_DIR = get_app_dir()
app = Flask(
    __name__,
    template_folder=str(BUNDLE_DIR / "templates"),
    static_folder=str(BUNDLE_DIR / "static"),
)

engine: CreditRiskEngine | None = None
_engine_lock = threading.Lock()
_init_status = {
    "ready": False,
    "error": None,
    "message": "Đang khởi tạo mô hình học máy & XAI Engine (SHAP + LIME)...",
}

_SPLASH_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CreditXAI — Đang khởi động</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: #f5f3ee;
      color: #182026;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }
    .splash {
      max-width: 480px;
      width: 100%;
      padding: 36px 32px;
      border-top: 3px solid #1d4ed8;
      background: #fffdf9;
      box-shadow: 0 18px 48px rgba(15, 23, 42, 0.08);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
      margin-bottom: 22px;
    }
    .mark {
      width: 44px;
      height: 44px;
      background: #0f172a;
      color: #34d399;
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 10px;
    }
    .brand h1 { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
    .brand p { font-size: 13px; color: #5b6672; margin-top: 2px; }
    .status-line {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 14px;
      color: #26323c;
      margin-bottom: 16px;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid #dbe2ea;
      border-top-color: #1d4ed8;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      flex-shrink: 0;
    }
    .track {
      height: 4px;
      background: #e5e7eb;
      overflow: hidden;
      margin-bottom: 14px;
    }
    .bar {
      height: 100%;
      width: 42%;
      background: #1d4ed8;
      animation: slide 1.4s ease-in-out infinite;
    }
    .hint { font-size: 12px; color: #64748b; line-height: 1.5; }
    .error-box {
      display: none;
      margin-top: 16px;
      padding: 12px 14px;
      background: #fef2f2;
      border-left: 3px solid #dc2626;
      color: #991b1b;
      font-size: 12.5px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    @keyframes slide {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(300%); }
    }
  </style>
</head>
<body>
  <div class="splash">
    <div class="brand">
      <div class="mark">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          <path d="m9 12 2 2 4-4"/>
        </svg>
      </div>
      <div>
        <h1>CreditXAI</h1>
        <p>Đánh giá Rủi ro Tín dụng &amp; Explainable AI</p>
      </div>
    </div>
    <div class="status-line">
      <div class="spinner" id="spinner"></div>
      <span id="statusText">Đang khởi tạo mô hình học máy &amp; XAI Engine (SHAP + LIME)...</span>
    </div>
    <div class="track" id="track"><div class="bar"></div></div>
    <p class="hint" id="hintText">Lần khởi động này huấn luyện 4 mô hình (Logistic Regression, Decision Tree, Random Forest, XGBoost) trên bộ dữ liệu German Credit.</p>
    <div class="error-box" id="errorBox"></div>
  </div>
  <script>
    async function poll() {
      try {
        const res = await fetch('/api/health', { cache: 'no-store' });
        const data = await res.json();
        document.getElementById('statusText').textContent = data.message || 'Đang khởi tạo...';
        if (data.ready) {
          window.location.reload();
          return;
        }
        if (data.error) {
          document.getElementById('spinner').style.display = 'none';
          document.getElementById('track').style.display = 'none';
          const err = document.getElementById('errorBox');
          err.style.display = 'block';
          err.textContent = data.error;
          return;
        }
      } catch (e) {}
      setTimeout(poll, 400);
    }
    poll();
  </script>
</body>
</html>
"""


def init_engine() -> None:
    """Khởi tạo CreditRiskEngine an toàn cho cả chế độ web thường và desktop exe."""
    global engine
    with _engine_lock:
        if engine is not None:
            return
        try:
            _init_status["message"] = "Đang khởi tạo mô hình học máy & XAI Engine (SHAP + LIME)..."
            _init_status["error"] = None
            print(_init_status["message"])
            engine = CreditRiskEngine(BUNDLE_DIR, writable_dir=APP_DIR)
            _init_status["ready"] = True
            _init_status["message"] = "Khởi tạo hoàn tất!"
            print("Khởi tạo hoàn tất! Sẵn sàng phục vụ.")
        except Exception as exc:
            import traceback

            tb = traceback.format_exc()
            _init_status["error"] = f"{exc}\n\n{tb}"
            _init_status["message"] = "Khởi tạo mô hình thất bại"
            print(f"LỖI KHỞI TẠO ENGINE:\n{tb}", file=sys.stderr)


def _require_engine():
    if engine is None:
        return None, (jsonify({"error": _init_status["error"] or "Engine đang khởi tạo, vui lòng đợi..."}), 503)
    return engine, None


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify(_init_status)


@app.route("/api/time", methods=["GET"])
def api_time():
    force_sync = request.args.get("sync") == "1"
    return jsonify(get_realtime_info(force_sync=force_sync))


@app.route("/")
def index():
    if not _init_status["ready"]:
        return _SPLASH_HTML
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    if engine is not None and (engine.output_dir / filename).exists():
        return send_from_directory(str(engine.output_dir), filename)
    writable_out = APP_DIR / "outputs"
    if (writable_out / filename).exists():
        return send_from_directory(str(writable_out), filename)
    return send_from_directory(str(BUNDLE_DIR / "outputs"), filename)


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    eng, err = _require_engine()
    if err:
        return err
    return jsonify(eng.get_metadata())


@app.route("/api/random-sample", methods=["GET"])
def api_random_sample():
    eng, err = _require_engine()
    if err:
        return err
    return jsonify(eng.get_random_test_sample())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    eng, err = _require_engine()
    if err:
        return err
    payload = request.get_json(silent=True) or {}
    model_name = payload.get("model", eng.default_model)
    data = payload.get("data", {})
    include_lime = bool(payload.get("include_lime", True))
    result = eng.predict_and_explain(data, model_name=model_name, include_lime=include_lime)
    return jsonify(result)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    eng, err = _require_engine()
    if err:
        return err
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")
    model_name = payload.get("model", eng.default_model)
    data = payload.get("data", {})
    profile = payload.get("profile")
    result = eng.chat_explain(message, data, model_name=model_name, profile=profile)
    return jsonify(result)


@app.route("/api/llm-status", methods=["GET"])
def api_llm_status():
    eng, err = _require_engine()
    if err:
        return err
    return jsonify(eng.get_llm_status())


@app.route("/api/llm-config", methods=["POST"])
def api_llm_config():
    eng, err = _require_engine()
    if err:
        return err
    payload = request.get_json(silent=True) or {}
    res = eng.set_llm_config(
        api_key=payload.get("api_key"),
        base_url=payload.get("base_url"),
        model=payload.get("model"),
        enabled=bool(payload.get("enabled", True)),
        test_connection=bool(payload.get("test_connection", True)),
    )
    return jsonify(res)


@app.route("/api/retrain-openml", methods=["POST"])
def api_retrain_openml():
    eng, err = _require_engine()
    if err:
        return err
    try:
        return jsonify(eng.retrain_from_openml())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch-test", methods=["GET"])
def api_batch_test():
    eng, err = _require_engine()
    if err:
        return err
    model_name = request.args.get("model", eng.default_model)
    df_test_full = eng.X_test.copy()
    df_test_full["class"] = eng.y_test.map({0: "good", 1: "bad"})
    return jsonify(eng.score_batch_df(df_test_full, model_name=model_name, limit=50))


@app.route("/api/batch-upload", methods=["POST"])
def api_batch_upload():
    eng, err = _require_engine()
    if err:
        return err
    if "file" not in request.files:
        return jsonify({"error": "Không tìm thấy file CSV tải lên."}), 400
    f = request.files["file"]
    model_name = request.form.get("model", eng.default_model)
    try:
        content = f.read().decode("utf-8")
        df_up = pd.read_csv(io.StringIO(content))
        return jsonify(eng.score_batch_df(df_up, model_name=model_name, limit=100))
    except Exception as exc:
        return jsonify({"error": f"Lỗi đọc file CSV: {exc}"}), 400


if __name__ == "__main__":
    init_engine()
    app.run(host="127.0.0.1", port=5000, debug=False)
