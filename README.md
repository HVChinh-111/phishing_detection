# Phishing URL Detector

**Phát hiện URL phishing bằng học máy, hoàn toàn ngoại tuyến trên máy của bạn.**

Nhập một URL để xem nhãn dự đoán, điểm phishing và các đặc trưng mà mô hình sử dụng. Hệ thống chỉ phân tích chuỗi URL: không gửi yêu cầu HTTP, không truy vấn DNS và không tải nội dung trang. Có thể sử dụng qua giao diện Streamlit hoặc dòng lệnh.

| Đầu vào                                  | Dữ liệu thực nghiệm                       | Kết quả trên tập test tổng hợp                                            |
| :--------------------------------------- | :---------------------------------------- | :------------------------------------------------------------------------ |
| **27 đặc trưng** trích xuất từ chuỗi URL | **130.065 URL** từ hai bộ dữ liệu công bố | **92,36% Average Precision** trên 26.012 URL thuộc các tên miền giữ riêng |

[Tính năng](#tính-năng-chính) · [Triển khai](#triển-khai) · [Phương pháp](#phương-pháp) · [Kết quả](#kết-quả-thực-nghiệm) · [Tái lập](#tái-lập-thực-nghiệm) · [Giới hạn](#giới-hạn-và-lưu-ý-sử-dụng)

## Tính năng chính

- **Phân tích ngoại tuyến.** Chỉ dựa trên cấu trúc chuỗi URL, không phát sinh kết nối mạng tới địa chỉ cần kiểm tra.
- **Nhất quán giữa huấn luyện và dự đoán.** Cùng một hàm trích xuất đặc trưng phục vụ cả hai giai đoạn, tránh lệch giữa môi trường huấn luyện và triển khai.
- **Đánh giá chặt chẽ.** Chia tập theo tên miền đăng ký, đánh giá trên dữ liệu khác nguồn, và chỉ chọn mô hình, ngưỡng trên tập validation.
- **Hai cách sử dụng.** Giao diện Streamlit trực quan hoặc CLI trả về JSON.
- **Tái lập được.** Seed cố định, xác thực SHA-256 của dữ liệu gốc và bộ kiểm thử tự động.

## Triển khai

**Yêu cầu:** Python 3.11 trở lên. Chạy các lệnh từ thư mục gốc của dự án.

### 1. Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Tải dữ liệu và huấn luyện

[`download.py`](download.py) tải `Dataset.csv` và `Mapping_File.xlsx` từ Mendeley Data rồi xác thực SHA-256. Nếu tải tự động thất bại, đặt hai tệp gốc vào `data/` theo [hướng dẫn tải thủ công](data/README.md).

```bash
python download.py
python train.py
```

### 3. Chạy dự đoán

| Cách dùng               | Lệnh                                       | Kết quả                                                                         |
| :---------------------- | :----------------------------------------- | :------------------------------------------------------------------------------ |
| **Giao diện Streamlit** | `python -m streamlit run app.py`           | Chọn mô hình, nhập URL và xem điểm phishing, 27 đặc trưng cùng biểu đồ đánh giá |
| **Dòng lệnh**           | `python predict.py "https://example.org/"` | JSON gồm nhãn dự đoán, điểm phishing, ngưỡng và tên mô hình                     |

CLI mặc định dùng `artifacts/model_pooled.joblib`. Dùng tham số `--model` để chỉ định mô hình khác do dự án tạo. Nếu CLI hoặc Streamlit báo môi trường Public Suffix List khác lúc huấn luyện, hãy chạy lại `python train.py` trên máy hiện tại.

### Cách đọc kết quả

| Thành phần        | Ý nghĩa                                                                                                                             |
| :---------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| **Điểm phishing** | Đầu ra `predict_proba` của mô hình. Điểm **chưa được hiệu chuẩn** thành xác suất nên không nên diễn giải là "x% khả năng phishing". |
| **Ngưỡng**        | Giá trị tối đa hóa F2 trên tập validation. F2 ưu tiên recall, vì vậy mô hình chấp nhận một số cảnh báo nhầm để hạn chế bỏ sót.      |
| **Nhãn**          | `Phishing` khi điểm không thấp hơn ngưỡng. Nhãn `Legitimate` chỉ là dự đoán của mô hình, không phải xác nhận an toàn.               |

## Phương pháp

```mermaid
flowchart LR
    A["URL-Phish V2 và CompPhish V4"] --> B["Chuẩn hóa và loại trùng"]
    B --> C["Chia train / validation / test theo tên miền"]
    C --> D["Huấn luyện 5 cấu hình"]
    D --> E["Chọn mô hình và ngưỡng trên validation"]
    E --> F["Đánh giá trên test và dữ liệu khác nguồn"]
    E --> G["Lưu mô hình cho CLI và Streamlit"]
```

1. **Chuẩn hóa dữ liệu.** Kiểm tra cú pháp HTTP(S), chuẩn hóa tên miền bằng IDNA, tạo khóa URL chuẩn hóa, loại mẫu trùng và loại URL có nhãn mâu thuẫn.
2. **Trích xuất đặc trưng.** Hàm `feature_frame` dùng chung cho huấn luyện và dự đoán. Các đặc trưng gồm độ dài, entropy, số cấp tên miền phụ, dấu hiệu địa chỉ IP, HTTPS, path và query. Mô hình chỉ nhận các đặc trưng tính được từ chuỗi URL.
3. **Chia tập theo tên miền đăng ký.** `StratifiedGroupKFold` tạo 5 fold, cho tỷ lệ train/validation/test xấp xỉ 60/20/20. Mỗi tên miền chỉ xuất hiện trong một tập. Khi đánh giá khác nguồn, loại mọi tên miền đã xuất hiện trong nguồn dùng để phát triển mô hình.
4. **So sánh 5 cấu hình.** Logistic Regression (L1, L2), Decision Tree, Random Forest và Histogram Gradient Boosting, đều dùng trọng số lớp để xử lý mất cân bằng. Với Logistic Regression, `StandardScaler` chỉ được fit trên tập train.
5. **Chọn mô hình và ngưỡng trên validation.** Chọn cấu hình có Average Precision (AP) cao nhất, sau đó chọn ngưỡng tối đa hóa F2 của cấu hình đó. Tập test và tập khác nguồn chỉ dùng để báo cáo, không tham gia lựa chọn.

### Dữ liệu

| Bộ dữ liệu   | Thời gian thu thập | URL gốc | Sau làm sạch | Phishing | Legitimate |
| :----------- | :----------------- | ------: | -----------: | -------: | ---------: |
| URL-Phish V2 | 11/2024–09/2025    | 116.600 |      115.076 |   16.533 |     98.543 |
| CompPhish V4 | 09/2024–08/2025    |  15.358 |       15.257 |    7.173 |      8.084 |

Hai bộ dùng nhãn `0 = Legitimate` và `1 = Phishing` theo thời điểm thu thập, với giấy phép CC BY 4.0. Hai nguồn có 267 URL chuẩn hóa trùng nhau, trong đó 1 URL có nhãn mâu thuẫn. Sau khi xử lý trùng lặp và mâu thuẫn, tập tổng hợp (_pooled_) có **130.065 URL**.

## Kết quả thực nghiệm

Các bảng dưới đây là kết quả chạy trên Windows với seed 42, scikit-learn 1.8.0 và Public Suffix List từ `tldextract` 5.4.0. Phiên bản danh sách hậu tố khác có thể thay đổi cách nhóm tên miền, cách chia tập và do đó cả kết quả.

### Tập test tổng hợp

Tập tổng hợp được chia thành **78.041 train**, **26.012 validation** và **26.012 test**. Mỗi cấu hình dùng ngưỡng F2 riêng, xác định trên validation.

| Mô hình                         |   Accuracy |  Precision | Recall |         F1 |         AP |    ROC-AUC |
| :------------------------------ | ---------: | ---------: | -----: | ---------: | ---------: | ---------: |
| Logistic Regression L1          |     88,72% |     64,79% | 82,74% |     72,67% |     84,27% |     94,41% |
| Logistic Regression L2          |     88,45% |     63,98% | 83,10% |     72,30% |     84,26% |     94,42% |
| Decision Tree                   |     91,17% |     71,00% | 86,77% |     78,10% |     85,00% |     91,41% |
| Random Forest                   |     92,20% |     75,13% | 85,22% |     79,86% |     91,19% |     97,08% |
| **Histogram Gradient Boosting** | **94,06%** | **82,79%** | 84,93% | **83,84%** | **92,36%** | **97,21%** |

Histogram Gradient Boosting được chọn với **AP validation 94,47%**. Ở ngưỡng **0,63897**, mô hình phát hiện đúng **4.006 trong 4.717 URL phishing**, bỏ sót 711 URL phishing và cảnh báo nhầm 833 URL hợp lệ.

**Nhận xét.** Histogram Gradient Boosting dẫn đầu về Accuracy, Precision, F1, AP và ROC-AUC. Decision Tree và Random Forest có recall nhỉnh hơn một chút nhưng precision thấp hơn rõ rệt, tức là cảnh báo nhầm nhiều hơn.

### Đánh giá khác nguồn

Mỗi dòng dùng mô hình được chọn trên validation của nguồn huấn luyện và giữ nguyên ngưỡng khi chuyển từ test cùng nguồn sang test khác nguồn.

| Nguồn huấn luyện | Nguồn test | Mô hình              |  Số URL | Precision | Recall |     F1 |     AP |
| :--------------- | :--------- | :------------------- | ------: | --------: | -----: | -----: | -----: |
| URL-Phish        | URL-Phish  | HistGradientBoosting |  23.015 |    77,57% | 93,50% | 84,79% | 95,72% |
| URL-Phish        | CompPhish  | HistGradientBoosting |  12.408 |    77,74% | 81,56% | 79,61% | 89,18% |
| CompPhish        | CompPhish  | Random Forest        |   3.055 |    82,63% | 94,43% | 88,14% | 96,93% |
| CompPhish        | URL-Phish  | Random Forest        | 103.624 |    16,94% | 95,02% | 28,75% | 71,98% |

**Nhận xét.** Khi mô hình huấn luyện trên CompPhish được áp dụng cho URL-Phish, recall vẫn đạt **95,02%** nhưng precision giảm xuống **16,94%**, tương ứng **38.331 cảnh báo nhầm**. Tỷ lệ phishing của hai nguồn khác nhau nhiều (khoảng 14,4% ở URL-Phish và 47,0% ở CompPhish sau làm sạch), góp phần làm ngưỡng không còn phù hợp. Vì vậy, khi chuyển sang nguồn dữ liệu mới, cần xác định lại ngưỡng thay vì giữ nguyên.

### So sánh bộ đặc trưng

Thực nghiệm dùng cùng mô hình Histogram Gradient Boosting và cùng cách chia tập trong từng nguồn.

| Bộ dữ liệu | Đặc trưng                 | Recall |     F1 |     AP |
| :--------- | :------------------------ | -----: | -----: | -----: |
| URL-Phish  | 27 đặc trưng từ chuỗi URL | 93,50% | 84,79% | 95,72% |
| URL-Phish  | 22 đặc trưng công bố      | 96,79% | 81,25% | 96,51% |
| CompPhish  | 27 đặc trưng từ chuỗi URL | 92,83% | 88,90% | 96,85% |
| CompPhish  | 70 đặc trưng công bố      | 97,70% | 95,74% | 99,31% |

Trên CompPhish, bộ 70 đặc trưng tăng F1 khoảng **6,84 điểm phần trăm**. Bộ này kết hợp đặc trưng URL và HTML, nên mức tăng phản ánh sự khác biệt giữa hai bộ đặc trưng nói chung, chưa tách riêng được đóng góp của nội dung HTML. Phép so sánh dùng bảng đặc trưng công bố có sẵn; CLI và Streamlit chỉ dùng 27 đặc trưng tính được từ URL nhập vào.

## Tái lập thực nghiệm

Tải thêm `All_Features_threshold90.xlsx` vào `data/` theo [hướng dẫn dữ liệu](data/README.md), rồi chạy từ thư mục gốc:

```bash
python run_all.py
```

Lệnh này chạy huấn luyện, so sánh bộ đặc trưng, chọn mẫu minh họa, tạo biểu đồ và chạy kiểm thử. Dữ liệu gốc, mô hình và báo cáo được lưu trên máy. Các đầu ra chính nằm trong `artifacts/`:

| Đầu ra                                              | Nội dung                                                                                        |
| :-------------------------------------------------- | :---------------------------------------------------------------------------------------------- |
| `model_*.joblib`, `selected.json`                   | Mô hình đã chọn, ngưỡng dự đoán và AP validation                                                |
| `metrics.csv`, `splits.csv`, `dataset_audit.json`   | Chỉ số đánh giá, kích thước từng tập và thống kê làm sạch dữ liệu                               |
| `errors.csv`, `importance_*.csv`                    | Phân tích dự đoán sai và tầm quan trọng của đặc trưng trên validation                           |
| `feature_ablation.csv`, `feature_distributions.csv` | So sánh hiệu năng và phân bố đặc trưng theo lớp                                                 |
| `demo_samples.csv`, `charts/`                       | Sáu URL đã vô hiệu hóa liên kết, chọn từ các dự đoán đúng để minh họa, cùng biểu đồ thực nghiệm |

Bộ kiểm thử dùng dữ liệu giả lập và có thể chạy riêng sau khi cài đặt thư viện:

```bash
python -m unittest discover -s tests -v
```

## Cấu trúc dự án

```text
phishing_detection/
├── app.py                # Giao diện Streamlit
├── predict.py            # Dự đoán một URL từ CLI
├── download.py           # Tải và xác thực dữ liệu
├── train.py              # Huấn luyện và đánh giá mô hình
├── run_all.py            # Chạy toàn bộ thực nghiệm
├── phishing_detector/    # Xử lý dữ liệu, trích xuất đặc trưng và huấn luyện
├── scripts/              # So sánh đặc trưng, chọn mẫu và tạo biểu đồ
├── tests/                # Kiểm thử với dữ liệu giả lập
└── data/                 # Hướng dẫn tải và đặt dữ liệu
```

## Giới hạn và lưu ý sử dụng

**Giới hạn của mô hình**

- Dữ liệu thu thập đến năm 2025. Dự án chưa đánh giá trên tập kiểm thử theo thời gian từ năm 2026.
- Nhãn là nhãn lịch sử tại thời điểm thu thập và có thể khác tình trạng hiện tại của URL.
- Dự đoán chỉ dựa trên cấu trúc URL. Nội dung trang và uy tín tên miền nằm ngoài phạm vi của mô hình.
- Ngưỡng không chuyển giao tốt giữa các nguồn dữ liệu có phân bố khác nhau (xem phần [đánh giá khác nguồn](#đánh-giá-khác-nguồn)).
- Điểm phishing chưa được hiệu chuẩn thành xác suất.

**Lưu ý an toàn**

- Không dùng dự án như biện pháp bảo vệ duy nhất. Kết quả `Legitimate` không đảm bảo liên kết an toàn.
- Không mở các URL trong `demo_samples.csv` hoặc `errors.csv` bằng trình duyệt, kể cả khi liên kết đã được vô hiệu hóa.
- Chỉ nạp tệp `.joblib` do chính dự án tạo trên máy bạn hoặc từ nguồn đáng tin cậy, vì định dạng này có thể thực thi mã khi nạp.

## Nguồn dữ liệu

- **URL-Phish V2** · [Dữ liệu](https://doi.org/10.17632/65z9twcx3r.2)
- **CompPhish V4** · [Dữ liệu](https://doi.org/10.17632/fmbs4kp9wz.4)
