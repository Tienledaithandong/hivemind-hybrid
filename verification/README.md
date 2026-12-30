# Đối chiếu mã nguồn HiveMind với kết quả mô phỏng

Các tệp dữ liệu lớn được lưu ở kho của nhóm. Để chạy các lệnh kiểm chứng toàn bộ bên dưới, tải [evidence.zip](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/evidence.zip) và [report_tables.zip](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/report_tables.zip) vào thư mục này, giữ nguyên dạng ZIP. Ứng dụng và [ba thử nghiệm trên giao diện](../WEBSITE.md) chạy được mà không cần tải hai tệp này.

Mã dùng để kiểm tra là [DATH_HiveMindHybrid ở commit bc19385](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/tree/bc193857ab2351643b93204769d6d72bee35e394). Thư mục src giữ nguyên các thuật toán từ phiên bản này. Môi trường kiểm tra dùng Windows, Python 3.13.15, NumPy 2.5.2 và PyTorch 2.11.0+cu128. Mô phỏng chạy trên CPU với hạt giống 0.

## Kết quả đối chiếu với bản một cột v2

Cả **358 dòng** đã được mô phỏng lại. Các giá trị trong per_run.npz trùng với dữ liệu gốc ở cả 71.300 lần chạy. Bảy chỉ số và hai cận của khoảng tin cậy 95% cho tỷ lệ khóa sai khớp chính xác với bảng summary.csv trong HiveMind-Hybrid-1-cot-v2.zip. Sai lệch tuyệt đối lớn nhất bằng 0. Phép so sánh này bỏ qua thời gian máy chạy và thông tin môi trường.

| Nhóm | Đợt 1 | Đợt 2 | Tổng | Lần chạy |
|---|---:|---:|---:|---:|
| E0 · Mô hình chuẩn | 7 | 0 | 7 | 1.400 |
| E1 · Tốc độ học và nhiễu | 12 | 4 | 16 | 3.200 |
| E2 · Học song song và bắt chước | 16 | 117 | 133 | 26.600 |
| E3 · Tín hiệu thành công | 5 | 64 | 69 | 13.800 |
| E4 · Các biến thể | 29 | 102 | 131 | 26.200 |
| Minh họa | 2 | 0 | 2 | 100 |
| **Tổng** | **71** | **287** | **358** | **71.300** |

Bảng có 356 dòng thí nghiệm với 200 lần chạy mỗi dòng và hai minh họa với 50 lần chạy mỗi dòng. Một số nhóm dùng lại cùng tham số, nên 358 dòng có 350 mã cấu hình khác nhau. Cả những dòng trùng mã cũng đã chạy lại. Đợt 2 dùng năm luồng để chạy các cấu hình riêng biệt trên CPU, mỗi cấu hình sử dụng một luồng PyTorch. Không thay đổi thuật toán, độ dài thí nghiệm, hạt giống hoặc lựa chọn tham số đã lưu. Đợt này kiểm tra kết quả đánh giá, giữ nguyên các tham số đã chọn ở bước tinh chỉnh.

- [comparison.csv](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/comparison.csv) ghi chỉ số gốc và mới. Cột wave phân biệt hai đợt. max_delta so theo từng lần chạy, summary_delta so 19 trường trong metrics.json và replay_report_delta so trực tiếp với bảng báo cáo. exact_match chỉ đúng khi sai lệch bằng 0 ở mọi phép so sánh áp dụng cho dòng đó.
- Cột curve_delta được kiểm tra cho năm bộ đường diễn biến có dữ liệu tham chiếu trong gói kiểm chứng. Các ô trống ở cột này cho biết chỉ có kết quả theo từng lần chạy để đối chiếu.
- [printed.csv](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/printed.csv) kiểm tra 216 giá trị trong bảng kết quả của chương thực nghiệm từ mã LaTeX bản v2. Cả 216 khớp theo độ chính xác được in. Cột row và column đánh số từ 0 theo các dòng có ký tự & và các ô trong dòng. Các dấu bất đẳng thức cũng được so sánh.
- [report_audit.json](report_audit.json) ghi kết quả tính lại 13 bảng phụ với 1.370 dòng gồm dữ liệu đồ thị, mốc vượt 90%, phép nội suy và các so sánh ghép cặp. Không có giá trị khác nhau trong các bảng CSV này.
- Khi tính lại 11 tệp phân tích ở độ chính xác đầy đủ, có 26 giá trị trung gian khác nhau. Sai lệch tuyệt đối lớn nhất là 1.24345e-14. Các sai khác này không làm thay đổi số liệu hiển thị trong báo cáo.
- [Nhật ký mô phỏng đợt 2](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/sweep.log), [kiểm thử](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/tests.log) và [kiểm tra E0](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/e0checks.log) đi kèm để đối chiếu. E0 dùng các ngưỡng thống kê trong mã nguồn và đạt 9/9 tiêu chí.

## Đọc Hình 5.4

Các cấu hình dưới đây dùng 200 ong, 10 lựa chọn, α = 0,1, g = 0,1 và 1.500 lượt. Các tỷ lệ là trung bình của 200 lần chạy ở mỗi mức β.

| Mức bắt chước β | Xác suất chọn khóm tốt nhất ở cuối kỳ | Tỷ lệ ong khóa sai | Mã |
|---|---:|---:|---|
| 0 | 41,6% | 58,26% | d6b9e289 |
| 0,001 | 74,8% | 9,97% | 5c86f93d |
| 0,05 | 99,2% | 0% | 294441ef |

Xác suất chọn khóm tốt nhất là trung bình của các xác suất cá nhân. Tỷ lệ chọn đúng trong bảng thí nghiệm chỉ đếm những con có xác suất chọn khóm tốt nhất vượt ngưỡng θ. Ví dụ, ở β = 0,05, xác suất trung bình là 99,2% và tỷ lệ đã chọn đúng theo ngưỡng 0,98 là 92,18%.

Các đường trong tệp curves.npz có một điểm mỗi ba lượt, từ lượt 1 đến lượt 1.498. Điểm ở lượt 1.500 lấy từ p_opt_final trong per_run.npz. Mã gốc tính t90 theo chỉ số bắt đầu từ 0, còn thanh thời gian đếm số lần cập nhật từ 1. Nếu chưa vượt 90%, thí nghiệm gán t90 bằng độ dài lần chạy và đánh dấu t90_censored. Mốc thời gian trung bình vì vậy có thể bao gồm các lần chạy chưa đạt ngưỡng.

## Tự kiểm tra

Mở PowerShell trong thư mục HiveMind với môi trường Python đã cài theo [hướng dẫn](../WEBSITE.md).

    python -m pytest -q
    python verification/verify.py
    python verification/check_report.py

Lệnh kiểm tra đầu tiên chạy bộ kiểm thử. Lệnh thứ hai đối chiếu các mảng theo từng lần chạy trong [evidence.zip](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/evidence.zip). Trong gói này, original chứa kết quả tham chiếu, rerun chứa kết quả chạy lại, manifest.json liệt kê toàn bộ 358 dòng và first_wave.json đánh dấu 71 dòng đầu. Lệnh cuối chạy lại các phép phân tích E1–E4 trong thư mục tạm, đọc [report_tables.zip](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/blob/a131c863c32c6e52569be9d87cf3b85b4f6a3e81/verification/report_tables.zip) và cập nhật printed.csv cùng report_audit.json. Các tệp dữ liệu chuẩn được trích từ báo cáo một cột v2. Tệp source.txt trong report_tables.zip có mã SHA-256 của gói gốc.

Chương thực nghiệm quy định 5.000 mẫu bootstrap cho nội suy E2b và E2d, 2.000 cho độ nhạy E2d, hồi quy E1 và các phép so sánh E3–E4. Lệnh check_report.py đặt rõ các giá trị khác với mặc định trong mã nguồn. Khoảng tin cậy của tỷ lệ khóa sai trong bảng tổng hợp dùng 10.000 mẫu.

Để tự mô phỏng lại toàn bộ trên CPU, chỉ định một thư mục đầu ra mới. Nếu chạy tiếp sau khi dừng, chương trình bỏ qua các cấu hình đã hoàn tất trong thư mục đó.

    python verification/verify.py --rerun results-check
    python scripts/check_e0.py --results results-check

Có thể thêm tùy chọn --publish vào lệnh verify.py để cập nhật comparison.csv và studio/results.json. Mặc định lệnh verify.py chỉ đọc dữ liệu đối chiếu. Kết quả xác nhận khả năng tái lập ở cùng cấu hình và hạt giống. Khi thay hạt giống, thiết bị hoặc phiên bản thư viện, các con số có thể thay đổi.
