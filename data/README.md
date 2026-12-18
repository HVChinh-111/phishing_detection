# Dữ liệu đầu vào

Đặt các tệp gốc vào thư mục này, giữ nguyên tên tệp. Git chỉ theo dõi hướng dẫn này trong `data/`.

| Tệp | Nguồn | Mục đích |
| --- | --- | --- |
| `Dataset.csv` | [URL-Phish V2](https://doi.org/10.17632/65z9twcx3r.2) | Huấn luyện và đánh giá |
| `Mapping_File.xlsx` | [CompPhish V4](https://doi.org/10.17632/fmbs4kp9wz.4) | Huấn luyện và đánh giá |
| `All_Features_threshold90.xlsx` | [CompPhish V4](https://doi.org/10.17632/fmbs4kp9wz.4) | So sánh với 70 đặc trưng công bố |

Từ thư mục gốc dự án, chạy `python download.py` để tải và kiểm tra SHA-256 của hai tệp đầu. Nếu tải tự động thất bại, tải thủ công theo liên kết trong bảng. Để chạy `python run_all.py`, tải thêm tệp thứ ba theo cách thủ công.

Dữ liệu chứa URL phishing. Không mở các liên kết trong bộ dữ liệu.
