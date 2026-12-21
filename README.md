# CreditXAI — Phần mềm Đánh giá Rủi ro Tín dụng Có khả năng Giải thích

Ứng dụng Web đánh giá rủi ro tín dụng (Credit Scoring & Explainable AI) xây dựng trên bộ dữ liệu chuẩn **Statlog (German Credit Data)** với 4 mô hình Học máy (*Logistic Regression, Decision Tree, Random Forest, XGBoost*), đầy đủ các kỹ thuật giải thích XAI (**SHAP, LIME, Permutation Importance, Partial Dependence Plot, Odds Ratio, Decision Tree Rules, What-If Counterfactual**) và **Trợ lý Chatbot XAI** kết nối API mở (tương thích OpenAI: xAI Grok, Groq, OpenRouter, Ollama).

## Cấu trúc thư mục
- `app.py`: Máy chủ Web Flask và REST API (`/api/predict`, `/api/chat`, `/api/llm-status`, `/api/llm-config`, `/api/retrain-openml`, `/api/batch-test`, `/api/batch-upload`).
- `src/credit_risk_pipeline.py`: Pipeline tiền xử lý, huấn luyện, đánh giá và xuất biểu đồ XAI toàn cục.
- `src/xai_engine.py`: Engine chấm điểm thời gian thực, tính SHAP cục bộ theo đặc trưng gốc, LIME, mô phỏng What-If, tải dữ liệu OpenML API và kết nối Chatbot OpenAI-compatible API (có fallback nội bộ).
- `templates/index.html`, `static/style.css`, `static/app.js`: Giao diện phần mềm FinTech tiếng Việt.
- `.env`: Chứa khóa `XAI_API_KEY`, `XAI_BASE_URL`, `XAI_MODEL` (được loại trừ khỏi Git qua `.gitignore`).
- `Credit_Risk_XAI.ipynb`: Jupyter Notebook trình bày chi tiết từng bước thí nghiệm.
- `BAO_CAO_VA_GIAI_THICH.md`: Tài liệu báo cáo và gợi ý trả lời bảo vệ trước giảng viên.
- `data/german_credit.csv`: Dữ liệu German Credit (`1.000` hồ sơ, `20` đặc trưng).
- `outputs/`: 12 biểu đồ phân tích độ phân giải cao.

## Cách khởi chạy phần mềm
```powershell
cd C:\Users\Admin\.gemini\antigravity\scratch\credit-risk-xai
python app.py
```
Sau đó mở trình duyệt tại: `http://127.0.0.1:5000`
