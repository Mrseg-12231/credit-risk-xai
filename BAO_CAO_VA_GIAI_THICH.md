# Báo cáo Đồ án Môn Học Máy: Đánh giá rủi ro tín dụng bằng Học máy có khả năng giải thích (Explainable AI - XAI)

## 1. Đặt vấn đề & Ý nghĩa thực tiễn
Trong lĩnh vực tài chính – ngân hàng, các mô hình học máy phức tạp (*Random Forest, XGBoost*) thường đạt độ chính xác dự báo rủi ro vỡ nợ cao hơn mô hình truyền thống, nhưng lại hoạt động như **"hộp đen" (black-box)**. Theo quy định quản trị rủi ro tín dụng và đạo đức AI, ngân hàng không thể chỉ từ chối cho vay mà không giải thích được lý do.

Do đó, đề tài xây dựng quy trình đánh giá rủi ro tín dụng kết hợp giữa **mô hình hiệu năng cao** và **các kỹ thuật Học máy có khả năng giải thích (Explainable AI - XAI)** ở cả hai cấp độ:
- **Giải thích toàn cục (Global XAI):** Hiểu các yếu tố nào chi phối quyết định của mô hình trên toàn bộ tập khách hàng.
- **Giải thích cục bộ (Local XAI):** Giải thích cụ thể vì sao *từng hồ sơ khách hàng riêng lẻ* bị đánh giá rủi ro cao hoặc được chấp thuận vay.

---

## 2. Bộ dữ liệu & Tiền xử lý
- **Bộ dữ liệu:** Statlog (German Credit Data) — `data/german_credit.csv`.
- **Quy mô:** `1.000` hồ sơ khách hàng, `20` đặc trưng đầu vào (`7` biến số, `13` biến phân loại), không có giá trị bị thiếu (`0` missing values) và không có bản ghi trùng lặp (`0` duplicates).
- **Biến mục tiêu (`class`):**
  - `good` (`700` hồ sơ – `70%`): Tín dụng tốt → mã hóa `0`.
  - `bad` (`300` hồ sơ – `30%`): Rủi ro cao / nợ xấu → mã hóa `1` (lớp dương cần phát hiện).
- **Chia tập dữ liệu:** `80%` Train (`800` mẫu) và `20%` Test (`200` mẫu) theo phương pháp phân tầng (`stratify=y`, `random_state=42`) để giữ nguyên tỷ lệ `70/30`.
- **Chiến lược tiền xử lý:**
  - *Biến phân loại (13 cột):* Mã hóa bằng `OneHotEncoder(handle_unknown='ignore')`.
  - *Biến số (7 cột):* Áp dụng `StandardScaler` cho mô hình tuyến tính (*Logistic Regression*), và giữ nguyên giá trị gốc (`passthrough`) cho các mô hình cây (*Decision Tree, Random Forest, XGBoost*) để luật tách cây và biểu đồ SHAP/LIME hiển thị đúng đơn vị thực tế (số tháng, số tiền DM, độ tuổi).
  - *Xử lý mất cân bằng lớp:* Sử dụng `class_weight='balanced'` (và `scale_pos_weight = 700/300` cho XGBoost).

---

## 3. So sánh hiệu năng các mô hình Học máy

| Mô hình | Loại | CV ROC-AUC (5-fold) | Test ROC-AUC | PR-AUC | F1-Score (Bad) | Recall (Bad) | Precision (Bad) | Accuracy | Brier Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | White-box | `0.7687 ± 0.0530` | **0.8058** | `0.6328` | **0.6575** | **0.8000** | **0.5581** | **0.750** | `0.1824` |
| **Random Forest** | Black-box | **0.7927 ± 0.0414** | `0.7965` | **0.6587** | `0.6014` | `0.7167` | `0.5181` | `0.715` | `0.1867` |
| **XGBoost** | Black-box | `0.7902 ± 0.0391` | `0.7882` | `0.6360` | `0.6111` | `0.7333` | `0.5238` | `0.720` | **0.1816** |
| **Decision Tree (depth=4)** | White-box | `0.7009 ± 0.0711` | `0.6687` | `0.4260` | `0.5063` | `0.6667` | `0.4082` | `0.610` | `0.2419` |

**Nhận xét đánh đổi (Accuracy vs. Interpretability):**
1. *Decision Tree* dễ đọc nhất (luật `if-else`) nhưng độ chính xác thấp nhất (`Test ROC-AUC = 0.6687`), dễ mất ổn định.
2. *Random Forest* và *XGBoost* có độ ổn định cao nhất trên Cross-Validation 5-fold (`0.7927` và `0.7902`), trong đó *Random Forest* đạt PR-AUC cao nhất (`0.6587`) và *XGBoost* đạt Brier Score thấp nhất (`0.1816` — xác suất dự báo hiệu chỉnh tốt nhất).
3. *Logistic Regression* đạt Test ROC-AUC cao nhất (`0.8058`) và Recall lớp rủi ro rất tốt (`80.0%` — phát hiện 80% khách hàng nợ xấu), cho thấy trên dữ liệu tín dụng dạng bảng kích thước vừa, mô hình tuyến tính chuẩn hóa vẫn rất mạnh.

---

## 4. Phân tích khả năng giải thích (Explainable AI - XAI)

### 4.1. Giải thích nội tại (Intrinsic XAI)
- **Logistic Regression (Odds Ratio = $e^\beta$):**
  - *Các yếu tố làm tăng mạnh rủi ro:* `purpose_education` ($\beta = +0.9585$, OR $= 2.61$), `property_magnitude_no known property` (OR $= 1.89$), `checking_status_<0` (OR $= 1.86$), `credit_history_no credits/all paid` (OR $= 1.80$), `savings_status_<100` (OR $= 1.79$).
  - *Các yếu tố làm giảm rủi ro:* `checking_status_no checking` ($\beta = -0.9874$, OR $= 0.37$), `purpose_used car` (OR $= 0.41$), `credit_history_critical/other existing credit` (OR $= 0.43$), `savings_status_>=1000` (OR $= 0.51$).
- **Decision Tree:** Trích xuất trực tiếp luật phân nhánh, ví dụ: nhóm không có `no checking` (`checking_status_no checking <= 0.50`), thời hạn `duration > 11.50` tháng và tiết kiệm `< 100` (`savings_status_<100 > 0.50`) bị phân loại rủi ro cao (`class: 1`).

### 4.2. Giải thích toàn cục hậu kiểm (Global Post-hoc XAI trên Random Forest)
- **Permutation Importance (đo mức sụt giảm ROC-AUC khi hoán vị đặc trưng):**
  1. `checking_status`: `0.1327` (quan trọng áp đảo nhất)
  2. `duration`: `0.0211`
  3. `credit_amount`: `0.0142`
  4. `credit_history`: `0.0107`
  5. `purpose`: `0.0098`
- **Partial Dependence Plot (PDP):** Khi thời hạn vay (`duration`) tăng từ `12` lên trên `24–48` tháng và số tiền vay (`credit_amount`) tăng cao, xác suất rủi ro biên tăng rõ rệt.
- **SHAP Summary Beeswarm:** Xác nhận 5 yếu tố đóng góp lớn nhất là `checking_status_no checking`, `checking_status_<0`, `duration`, `credit_history_critical/other existing credit`, `savings_status_<100`, `credit_amount`.

### 4.3. Giải thích cục bộ từng khách hàng (SHAP Waterfall & LIME)
- **Trường hợp 1 – Hồ sơ rủi ro cao (index `832`, thực tế `bad = 1`, mô hình dự đoán $P(\text{bad}) = 78.11\%$):**
  - *Thông tin hồ sơ:* `checking_status = '<0'`, `duration = 45` tháng, `credit_amount = 11.816` DM, `savings_status = '<100'`, `credit_history = 'no credits/all paid'`, `age = 29`.
  - *SHAP Waterfall:* Đẩy xác suất từ nền $E[f(X)] = 0.501$ lên $0.781$ chủ yếu do `checking_status_<0` (`+0.05`), `credit_amount = 11816` (`+0.05`), không thuộc nhóm `no checking` (`+0.05`), `duration = 45` (`+0.04`).
  - *Đối chiếu LIME:* Cũng chỉ ra các điều kiện gây rủi ro hàng đầu là `checking_status_no checking <= 0.00` (`+0.141`), `checking_status_<0` (`+0.088`), `duration > 24.00` (`+0.061`). Sự đồng thuận giữa SHAP và LIME tăng độ tin cậy khi giải thích cho khách hàng.
- **Trường hợp 2 – Hồ sơ an toàn (index `234`, thực tế `good = 0`, mô hình dự đoán $P(\text{bad}) = 7.28\%$):**
  - *Thông tin hồ sơ:* `checking_status = 'no checking'`, `duration = 4` tháng, `credit_amount = 1.544` DM, `age = 42`. Thời hạn ngắn, khoản vay nhỏ và trạng thái tài khoản an toàn kéo xác suất vỡ nợ xuống rất thấp.

---

## 5. Câu hỏi thầy giáo thường hỏi & Gợi ý trả lời khi bảo vệ

1. **"Vì sao phải dùng XAI trong đánh giá rủi ro tín dụng, dùng thẳng Accuracy/AUC cao không được sao?"**
   - *Trả lời:* Trong ngân hàng, quyết định từ chối vay ảnh hưởng trực tiếp đến khách hàng và chịu sự giám sát của quy định tài chính (như Basel / GDPR "Right to Explanation"). Mô hình hộp đen có AUC cao nhưng nếu không giải thích được *vì sao từ chối*, ngân hàng không thể kiểm tra xem mô hình có thiên vị (bias) theo độ tuổi/giới tính hay học nhầm đặc trưng nhiễu hay không.

2. **"Tại sao lại mã hóa nhãn `bad = 1` và ưu tiên chỉ số `ROC-AUC`, `PR-AUC`, `Recall` thay vì chỉ nhìn `Accuracy`?"**
   - *Trả lời:* Dữ liệu mất cân bằng (`70%` tốt / `30%` xấu). Nếu mô hình đoán tất cả đều tốt thì Accuracy vẫn đạt `70%` nhưng không phát hiện được ca nợ xấu nào (`Recall = 0`). Trong tín dụng, bỏ sót khách hàng vỡ nợ (False Negative) gây thiệt hại vốn lớn hơn nhiều so với từ chối nhầm khách hàng tốt, nên cần theo dõi sát `Recall (Bad)` và `ROC-AUC / PR-AUC`.

3. **"Sự khác nhau giữa giải thích toàn cục (Global) và cục bộ (Local), giữa SHAP và LIME là gì?"**
   - *Trả lời:*
     - *Global (Permutation, PDP, SHAP Beeswarm):* Giải thích hành vi chung của mô hình trên toàn tập dữ liệu.
     - *Local (SHAP Waterfall, LIME):* Giải thích cho **một khách hàng cụ thể**.
     - *SHAP vs. LIME:* SHAP tính giá trị Shapley từ lý thuyết trò chơi nên có tính nhất quán toán học và cộng tính chính xác ($\phi_0 + \sum \phi_i = f(x)$); còn LIME xấp xỉ mô hình cục bộ bằng một mô hình tuyến tính đơn giản quanh điểm dữ liệu cần xét (nhanh, trực quan theo ngưỡng khoảng, nhưng có thể dao động nhẹ do lấy mẫu ngẫu nhiên).

4. **"Tại sao trong bài có chuẩn hóa cho Logistic Regression mà lại giữ nguyên đơn vị gốc cho Random Forest / XGBoost?"**
   - *Trả lời:* Mô hình tuyến tính dựa trên tích vô hướng trọng số và tối ưu gradient nên nhạy cảm với thang đo biến (thu nhập/số tiền hàng nghìn vs. tuổi vài chục), bắt buộc phải `StandardScaler`. Ngược lại, mô hình cây phân chia theo ngưỡng thứ tự nên bất biến với phép biến đổi đơn điệu; việc giữ nguyên đơn vị gốc giúp luật cây (`duration <= 11.50`), biểu đồ SHAP (`duration = 45`) và LIME (`duration > 24.00`) hiển thị đúng con số thực tế dễ hiểu cho người thẩm định.
