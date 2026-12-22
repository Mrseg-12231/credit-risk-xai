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

## Trợ lý Chatbot XAI & Thông tin Người nộp

- Chatbot được cung cấp đầy đủ **thông tin người nộp hồ sơ hiện tại** (Họ tên, CCCD/CMND, SĐT, Email, Địa chỉ, Ngày nộp, Mã hồ sơ) và **toàn bộ 20 đặc trưng** của hồ sơ khi gọi API mở; câu hỏi về người nộp được trả lời trực tiếp từ dữ liệu nội bộ nên không phụ thuộc API hay bịa thông tin.
- Hỗ trợ truy vấn/thống kê theo quyết định mô hình: *"Thống kê hồ sơ phê duyệt và từ chối"*, *"Danh sách hồ sơ được phê duyệt"*, *"Danh sách hồ sơ bị từ chối"* — kết quả kèm Mã hồ sơ, Họ tên, CCCD, SĐT, Địa chỉ của người nộp.
- Khi tải lên CSV Batch có các cột định danh (`full_name`, `cccd`, `phone`, `email`, `address`, `submitted_date`, `application_code`), hệ thống ưu tiên hiển thị thông tin người nộp từ file CSV.

## Lưu ý kết nối Chatbot API
- xAI Grok API là dịch vụ trả phí trả trước. Nếu tài khoản hết credit hoặc chạm hạn mức chi tiêu tháng, API trả về HTTP 403 và chatbot tự động fallback sang **XAI Nội bộ**. Nạp credit / tăng hạn mức tại `console.x.ai → Billing → Credits` để dùng Grok (`grok-4.3`).
- Có thể đổi nhà cung cấp tương thích OpenAI ngay trong tab Chatbot → **Cấu hình API Mở** (Groq Free: `https://api.groq.com/openai/v1` + `openai/gpt-oss-120b`, OpenRouter, Ollama Local). Cấu hình được lưu vào `.env` và tự kiểm tra kết nối khi bấm **Lưu & Kiểm tra kết nối**.
