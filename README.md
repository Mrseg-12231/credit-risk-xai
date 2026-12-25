# CreditXAI — Phần mềm Đánh giá Rủi ro Tín dụng Có khả năng Giải thích

Ứng dụng Web đánh giá rủi ro tín dụng (Credit Scoring & Explainable AI) xây dựng trên bộ dữ liệu chuẩn **Statlog (German Credit Data)** với 4 mô hình Học máy (*Logistic Regression, Decision Tree, Random Forest, XGBoost*), đầy đủ các kỹ thuật giải thích XAI (**SHAP, LIME, Permutation Importance, Partial Dependence Plot, Odds Ratio, Decision Tree Rules, What-If Counterfactual**) và **Trợ lý Chatbot XAI** kết nối API mở (tương thích OpenAI: xAI Grok, Groq, OpenRouter, Ollama).

## Cấu trúc thư mục
- `app.py`: Máy chủ Web Flask và REST API (`/api/predict`, `/api/chat`, `/api/llm-status`, `/api/llm-config`, `/api/retrain-openml`, `/api/batch-test`, `/api/batch-upload`, `/api/health`, `/api/time`), khởi tạo engine bất đồng bộ và hỗ trợ chạy cả bản Web lẫn bản Desktop.
- `desktop_app.py`: Điểm vào bản Desktop Windows (Waitress nội bộ + cửa sổ pywebview/WebView2, tự fallback sang trình duyệt).
- `build_exe.py`, `build_exe.bat`, `CreditXAI.spec`, `make_icon.py`, `assets/creditxai.ico`: Bộ script đóng gói `CreditXAI.exe` bằng PyInstaller kèm icon.
- `src/credit_risk_pipeline.py`: Pipeline tiền xử lý, huấn luyện, đánh giá và xuất biểu đồ XAI toàn cục.
- `src/xai_engine.py`: Engine chấm điểm thời gian thực, tính SHAP cục bộ theo đặc trưng gốc, LIME, mô phỏng What-If, tải dữ liệu OpenML API và kết nối Chatbot OpenAI-compatible API (có fallback nội bộ).
- `templates/index.html`, `static/style.css`, `static/app.js`: Giao diện phần mềm FinTech tiếng Việt.
- `.env`: Chứa khóa `XAI_API_KEY`, `XAI_BASE_URL`, `XAI_MODEL` (được loại trừ khỏi Git qua `.gitignore`; xem mẫu tại `.env.example`).
- `Credit_Risk_XAI.ipynb`: Jupyter Notebook trình bày chi tiết từng bước thí nghiệm.
- `BAO_CAO_VA_GIAI_THICH.md`: Tài liệu báo cáo và gợi ý trả lời bảo vệ trước giảng viên.
- `data/german_credit.csv`: Dữ liệu German Credit (`1.000` hồ sơ, `20` đặc trưng).
- `outputs/`: 12 biểu đồ phân tích độ phân giải cao.

## Cách khởi chạy phần mềm

> **Chỉ cần chọn MỘT trong hai cách bên dưới** — không phải chạy đồng thời cả `.exe` lẫn `python app.py`.
> - **Người dùng cuối / demo / nộp bài:** chọn Cách 1 — mở `CreditXAI.exe`, không cần cài Python hay chạy lệnh nào khác.
> - **Lập trình viên / cần sửa mã nguồn:** chọn Cách 2 — chạy `python app.py` rồi mở trình duyệt.

### Cách 1 — Chạy trực tiếp file Desktop `.exe` (không cần cài Python)
> Lưu ý: `dist/CreditXAI.exe` (~150 MB) không được lưu trong Git do vượt giới hạn 100 MB/tệp của GitHub. Hãy đóng gói bằng `build_exe.bat` (hoặc tải bản phát hành nếu có), sau đó chạy tệp `CreditXAI.exe` đã build.

Tệp `.exe` đã đóng gói sẵn Python + Flask/Waitress + XAI Engine + giao diện bên trong. Khi mở `dist\CreditXAI.exe`, ứng dụng tự khởi chạy máy chủ nội bộ, hiển thị màn hình khởi động và mở giao diện trong cửa sổ desktop riêng (Edge WebView2, tự fallback sang trình duyệt nếu máy chưa có WebView2) — **không cần chạy `python app.py` song song**.

- Tệp cấu hình `.env` (khóa API Chatbot mở) và dữ liệu cập nhật từ OpenML sẽ được lưu ngay cạnh `CreditXAI.exe`.
- Có thể chạy kèm cờ `CreditXAI.exe --browser` nếu muốn mở bằng trình duyệt mặc định.
- Nhật ký khởi động được ghi tại `creditxai.log` cùng thư mục với `CreditXAI.exe`.

Chỉ cần đóng gói lại khi bạn đã sửa mã nguồn và muốn tạo bản `.exe` mới:
```powershell
.\build_exe.bat
# hoặc
.\.venv-build\Scripts\python.exe build_exe.py
```

### Cách 2 — Chạy từ mã nguồn Python (dành cho phát triển)
Cách này không cần build hay mở `.exe`; Flask tự phục vụ giao diện tại cổng 5000:
```powershell
cd credit-risk-xai   # thư mục gốc dự án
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
