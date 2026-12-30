# HiveMind · Mô phỏng đàn ong

[**Mở mô phỏng trực tuyến**](https://tienledaithandong.github.io/hivemind-hybrid/) · [Đối chiếu kết quả](https://tienledaithandong.github.io/hivemind-hybrid/#ket-qua)

Bạn có thể chạy thử bảy thuật toán, so sánh hai đàn và thay các tham số ngay trên trình duyệt. Bấm **So sánh** rồi bấm phát để xem một đàn chỉ tự học và một đàn có bắt chước bạn. Mở **Đối chiếu kết quả** để xem các thí nghiệm đã chạy bằng PyTorch.

## Mở ứng dụng

Trên máy Windows đã cài PyTorch, nhấp đúp **Mo-HiveMind.cmd** trong thư mục này. Trình duyệt mở trang mô phỏng. Nếu trình duyệt chưa tự mở, dùng địa chỉ hiện trong cửa sổ lệnh, mặc định là [127.0.0.1:8766](http://127.0.0.1:8766/). Để dừng máy chủ, nhấn Ctrl+C trong cửa sổ lệnh đã khởi động nó.

Để trình chiếu trên máy khác mà không cần cài Python, mở tệp **HiveMind-Mo-phong.html** đã tạo bằng lệnh `python export_html.py HiveMind-Mo-phong.html`. Tệp này lưu sẵn bảy lần chạy cho bảy thuật toán ở cấu hình mặc định. Bạn vẫn có thể tua, so sánh hai đàn, xuất CSV và xem dữ liệu thí nghiệm. Muốn thay số ong, số hoa, hệ số học hay hạt giống, hãy dùng máy chủ Python.

## Thử trong một phút

1. Trang mở ở lượt 180. Bấm mũi tên vòng để trở về lượt 0. Lúc này các con ong chưa ghé khóm nào.
2. Bấm **So sánh**. Đàn A vừa tự học vừa bắt chước, đàn B chỉ tự học. Hai đàn dùng cùng hạt giống. Chọn tốc độ 5× rồi bấm phát.
3. Chạm vào khóm có ngôi sao. Số ong vừa ghé khóm và xác suất cả đàn chọn khóm đó ở lượt tới là hai đại lượng khác nhau. Đường bay minh họa chuyển động giữa các lựa chọn mà PyTorch đã lấy mẫu.
4. Kéo đến lượt 1.500. Với mặc định 60 ong và hạt giống 0, cả 60 ong của đàn A chọn đúng theo ngưỡng quyết định, trong khi đàn B có 25 ong chọn đúng và 35 ong khóa sai.
5. Để so với báo cáo, mở **Đối chiếu kết quả**. Kéo thanh dưới Hình 5.4 để xem trung bình 200 lần chạy. Bấm tên cấu hình trong bảng để đọc từng chỉ số gốc và kết quả chạy lại.

## Chạy lại ba ví dụ trong mục 5.8

Từ thư mục gốc, chạy `python web.py`. Giữ máy chủ mở rồi dùng cửa sổ dòng lệnh thứ hai tại cùng thư mục để chạy các lệnh sau. Chỉ cần cài Playwright và Firefox một lần.

```sh
python -m pip install playwright
python -m playwright install firefox
python scripts/capture_app.py
python scripts/check_cases.py
```

Nếu máy chủ dùng cổng khác 8766, thêm `--url` và địa chỉ máy chủ vào lệnh chụp. Chương trình dùng Firefox để bấm các nút trên giao diện cục bộ, lưu ảnh trong `replay/figures/app/` và tải các tệp CSV cùng cấu hình JSON vào `replay/evidence/cases/`. Mỗi lần chạy sẽ thay các tệp cùng tên. Có thể chọn thư mục mới bằng `--output` rồi truyền đường dẫn tới thư mục chứa CSV qua `--cases` khi kiểm tra.

| Trường hợp | Số ong | Hai phương pháp | Lượt đầu vượt 90% |
|---|---:|---|---|
| A | 60 | CL lai 5% và CL thuần | 514 và chưa đạt |
| B | 200 | CL lai và Fermi ở mức 0,2% | Chưa đạt và 1 313 |
| C | 200 | CL lai và Fermi ở mức 20% | 617 và 248 |

Mỗi đàn chạy 1 500 lượt với hạt giống 0 và 10 khóm hoa. Ở B và C, Fermi cùng dùng η = 0,1 và s = 30 để chỉ thay đổi mức học theo bạn. Lệnh cuối chạy lại sáu chuỗi bằng Python và kiểm tra 9 006 dòng, kể cả trạng thái ban đầu. Ba ví dụ này được lưu riêng với 358 dòng thí nghiệm đã đối chiếu.

## Khi muốn thay đổi thí nghiệm

Chọn thuật toán, nhập tham số rồi bấm **Áp dụng cấu hình**. Phần **Tham số nâng cao** có hạt giống, số lượt và các tham số riêng của từng cách học. Phím cách phát hoặc dừng. Hai phím mũi tên chuyển từng lượt khi con trỏ ở ngoài các ô nhập và nút điều khiển.

- **Mô phỏng** chạy một đàn cho mỗi thuật toán, mặc định 60 ong để nhìn rõ từng con. Mỗi đàn có từ 2 đến 200 ong, từ 2 đến 12 khóm hoa và từ 10 đến 3.000 lượt. Kết quả thay đổi theo hạt giống, kích thước đàn và phương pháp học. Nút **Xuất CSV** lưu toàn bộ diễn biến, kể cả lượt 0.
- **Đối chiếu kết quả** dùng dữ liệu đã kiểm chứng. Bộ lọc mặc định hiện đủ 358 dòng đã mô phỏng lại. Chọn **Đợt 2 · 287 dòng** để xem riêng các cấu hình vừa kiểm tra. Mở **Kiểm tra bảng và biểu đồ** để xem kết quả so sánh với chương thực nghiệm. Nút **Xuất CSV** ở đây lưu toàn bộ các dòng thỏa bộ lọc, kể cả những trang tiếp theo.

## Cài trên máy mới

Dùng Python 3.10 trở lên. Trong PowerShell, chuyển vào thư mục chứa tệp này và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe web.py --open
```

Từ lần sau, nhấp đúp **Mo-HiveMind.cmd**. Nếu cổng 8766 đã có ứng dụng khác sử dụng, máy chủ tìm cổng trống kế tiếp. Máy chủ chỉ lắng nghe trên máy đang chạy ứng dụng.

## Bản web công khai

GitHub Pages phục vụ [bản triển khai tĩnh](https://github.com/Tienledaithandong/hivemind-hybrid). Mỗi lần đổi cấu hình, trình duyệt tính lại một đàn ong bằng Web Worker trong [studio/browser-worker.js](studio/browser-worker.js). Dữ liệu của 358 dòng thí nghiệm được đọc riêng từ bộ kết quả đã kiểm chứng bằng PyTorch. Số thực dấu phẩy động có thể có sai khác nhỏ giữa trình duyệt và PyTorch. Dùng bộ mã Python để tái lập kết quả báo cáo.

Để dựng và thử bản web từ thư mục dự án, chạy

    python build_pages.py dist
    python -m http.server 8080 --directory dist --bind 127.0.0.1

Mở [127.0.0.1:8080](http://127.0.0.1:8080/). Để cập nhật GitHub Pages, đưa nội dung thư mục dist lên nhánh main của kho triển khai ở trên, bao gồm tệp .nojekyll. Thao tác cập nhật kho mã nguồn và thao tác triển khai là hai bước riêng.

Nếu có Node.js, lệnh sau đối chiếu từng lượt của bảy thuật toán với bản PyTorch trên ba cấu hình kiểm thử.

    python -m pytest -q tests/test_browser_sim.py

## Các tệp chính

- [web.py](web.py) gọi trực tiếp lớp SimulationSession trong [mã nguồn dự án](src/hivemind/simulator.py). [studio](studio) chứa giao diện tiếng Việt và hình vẽ Canvas.
- [Bản kiểm chứng](verification/README.md) giải thích phương pháp, phạm vi và cách chạy lại thí nghiệm.
- [export_html.py](export_html.py) tạo lại bản xem nhanh từ bảy thuật toán và dữ liệu đối chiếu. Chạy `python export_html.py duong-dan.html` để chọn tệp đầu ra.
- [README ban đầu](README.md) mô tả kho mã gốc, gồm phiên bản giao diện cũ mở bằng scripts/serve_sim.py trên cổng 8765.
