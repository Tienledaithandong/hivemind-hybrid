# Bước 2 — Phân tích điểm yếu của baseline (B)

Baseline B = quần thể N agent, mỗi agent giữ một policy dạng bảng `π_i ∈ Δ^{A-1}`
(`Population.update_policy_hybrid`, `HiveMindRL/src/multi_level_rl.py`):

    π_i ← π_i + α · mean_b[(e_{a_ib} − π_i) · r_ib]       (Cross Learning, CL)
              + β · 1[u_i < r̄_j] · (π_j − π_i)             (imitation of success, j ~ Uniform)

Môi trường: `BanditLinear(10 tay, "evenly spaced")`, q* ∈ [0.4, 0.7] (khoảng cách
giữa hai tay kề nhau ≈ 0.033), reward ~ U(q* ± 0.1). Ràng buộc α + β ≤ 1.

Số liệu bên dưới đo bằng chính code gốc (torch 2.7.0, CPU), N=200, 5 seed.
Script chẩn đoán dùng một lần, chưa phải code thí nghiệm chính thức (Bước 4 sẽ làm
lại có seed, log, results). Các con số cần được tái lập lại trong khung chính thức.

## Bằng chứng chẩn đoán

| Cấu hình (α, β) | p(tay tối ưu) sau 3000 bước | agent "đóng băng" sai tay |
|---|---|---|
| (0.1, 0.0)  thuần CL | 0.407 | **59.3%** |
| (0.1, 0.1) | 1.000 | 0% |
| (0.1, 0.5) | 1.000 | 0% |
| (0.1, 0.9) | 1.000 | 0% |
| (0.0, 0.5)  thuần imitation | **0.100 (đúng bằng ngẫu nhiên, không đổi)** | 0% |

Đối chứng "imitation có thật sự dựa trên thành công?" — thay xác suất sao chép `r̄_j`
bằng hằng số 0.55 (≈ reward trung bình), 5 seed, 2000 bước:

| (α, β) | t90 — success-biased | t90 — hằng số 0.55 |
|---|---|---|
| (0.05, 0.05) | 1444 | 1505 |
| (0.05, 0.5)  | 1490 | 1519 |
| (0.02, 0.2)  | chưa đạt 0.9 (p=0.727) | chưa đạt 0.9 (p=0.725) |

(t90 = số bước đầu tiên p(tối ưu) trung bình > 0.9; khoảng dao động giữa các seed
≈ ±200 nên hai cột **không phân biệt được**.)

## Điểm yếu (5)

### Kiến trúc

**K1. Không có đa dạng ban đầu → imitation vô dụng nếu thiếu RL (đã kiểm chứng).**
Mọi agent khởi tạo cùng policy đều (`torch.ones/A`). Imitation chỉ nội suy trong bao
lồi của các policy hiện có, nên với quần thể đồng nhất nó là no-op: thuần imitation
giữ p = 0.100 tuyệt đối. Imitation không tự tạo ra thông tin; mọi cải thiện phải đi
qua kênh RL. (Code từng có nhánh `spread` khởi tạo Dirichlet nhưng đã bị comment.)

**K2. Tương tác well-mixed, không có topology (chưa kiểm chứng).**
`imitation_matrix` đồng nhất `(1−I)/(N−1)`. Thông tin lan tức thời toàn quần thể; không
thể nghiên cứu đa dạng/niche theo cấu trúc mạng. Ma trận N×N còn buộc N ≤ 1000, vượt
ngưỡng thì code chuyển sang `randint` (hành vi khác đi, có thể tự chọn chính mình).

**K3. Không có bộ nhớ/ước lượng giá trị cho tín hiệu imitation (suy luận từ T1).**
Agent chỉ biết reward **một mẫu, một bước** của đối tác. Nhiễu reward (±0.1) lớn gấp
~3 lần khoảng cách giữa hai tay kề nhau (0.033), nên tín hiệu thành công gần như chìm.

### Thuật toán

**T1. Imitation "of success" thực chất là trung bình hóa trung tính (đã kiểm chứng).**
Điều kiện sao chép `u < r̄_j` không phụ thuộc reward của chính agent i và gần hằng
(≈0.4–0.7 ⇒ sao chép ~55% bất kể đối tác tốt hay kém). Đối chứng hằng số 0.55 cho kết
quả không khác biệt: **thiên lệch theo thành công đóng góp ≈ 0**. Lợi ích thật của
imitation đến từ lấy trung bình policy giữa các agent (giảm phương sai, giống P-CL),
không phải từ chọn lọc. Hệ quả kèm theo: tăng β từ 0.05 lên 0.5 **không làm nhanh hơn**
(1444 vs 1490 bước) — tốc độ bị chặn bởi α, imitation chỉ gỡ hiện tượng đóng băng.

**T2. Cross Learning không baseline, hội tụ sớm sai tay (đã kiểm chứng).**
Thuần CL (β=0): 59% agent đóng băng ở tay sai sau 3000 bước (policy ≈ one-hot sai,
`min π` ≈ 1e-45 nên gần như không thoát được). CL cập nhật ∝ π_ia · r nên "giàu càng
giàu". `update_policy_rl(is_cl=False)` (MCL) chưa được cài (`pass`), và α, β cố định,
không lịch giảm.

## Điều chỉnh so với giả thuyết ban đầu
- Giả thuyết "β lớn làm đóng băng sai tay": **bị bác bỏ** ở N=200 (β=0.9 vẫn 100% đúng).
- Giả thuyết "tín hiệu thành công trong imitation là nhiễu": **được xác nhận mạnh hơn dự
  kiến** — không chỉ nhiễu mà gần như không có tác dụng đo được.
- T3 (λ=β/(α+β) cố định) bị gộp vào T2 vì số liệu không cho thấy λ là nút thắt.

## Điểm yếu được chọn để thí nghiệm: **T1**

Lý do: (a) là điểm yếu duy nhất đã được kiểm chứng *và* có thể can thiệp cục bộ (chỉ
đổi một hàm tính xác suất/đích sao chép); (b) có đối chứng sạch (success vs hằng số)
nên trả lời được câu hỏi nghiên cứu bằng một ablation; (c) rẻ — 2000 bước × N=200 mất
~6 giây/seed trên CPU, chạy tốt trên Colab free; (d) T2/K1 là hệ quả hoặc điều kiện của
nó nên có thể kiểm soát qua cấu hình.

**Câu hỏi nghiên cứu (RQ):** Có thể làm imitation thực sự mang tín hiệu chất lượng để
nó tăng tốc hội tụ vượt giới hạn do α đặt ra, mà không mất tính ổn định không?

## Giới hạn của bằng chứng (cần nói thẳng)
- Chỉ một môi trường (10 tay, evenly spaced), N=200, 5 seed. Chưa xét "near zero/near
  one" (reward cao thì p_imitate lớn hơn, hiệu ứng có thể khác).
- t90 dựa trên 5 seed; chênh lệch 1444 vs 1505 nằm trong nhiễu. Kết luận "≈0" cần
  được xác nhận lại với ≥ 20 seed và khoảng tin cậy ở Bước 4.
- K2 và K3 chưa có thí nghiệm riêng.

---

## Cập nhật (sau phản biện về giá trị học thuật): đổi câu hỏi nghiên cứu

RQ cũ (làm imitation mang tín hiệu chất lượng) bị đánh giá là thiên về kỹ thuật, giá
trị học thuật thấp–trung bình. Thay bằng câu hỏi cơ chế, gom K1 + T1 + T2:

> **RQ.** Imitation coupling có tác dụng như một cơ chế giảm phương sai (tăng "kích
> thước quần thể hiệu dụng") để chống lock-in (đóng băng sai tay) của Cross Learning
> không?

Nền lý thuyết: Börgers–Sarin (1997) — CL → replicator dynamics khi α → 0; với α, N hữu
hạn có drift tương tự fixation trong di truyền quần thể. Lock-in 59% của thuần CL là
biểu hiện trực tiếp.

Giả thuyết có thể bác bỏ:
- **H1.** Xác suất lock-in của thuần CL (β=0) tăng theo α.
- **H2.** Tăng β làm giảm lock-in tương đương tăng batch trong P-CL (so với đối chứng
  "P-CL với B tương đương").
- **H3.** Tác dụng đó không phụ thuộc xác suất sao chép có dựa trên reward hay không
  (kết quả T1 ở trên, nâng từ quan sát lên giả thuyết được kiểm định).

Đại lượng đo: xác suất lock-in = tỉ lệ run có agent/quần thể đóng băng sai tay, theo
(α, β, N, độ nhiễu reward). 200 run/cấu hình ⇒ sai số ≈ ±3.5 điểm phần trăm.

Về độ mới: tìm kiếm nhanh (3 truy vấn) không thấy công trình trùng khớp, nhưng chưa đủ
để khẳng định chưa ai làm; cần khảo sát kỹ trước khi viết báo cáo. Gần nhất:
arXiv 1703.10970 (imitation vs khám phá độc lập, bối cảnh kinh tế, không dùng CL).
