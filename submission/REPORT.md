# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603852
- **Họ và tên:** Nguyễn Mạnh Hùng
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa trên tập kiểm định sẽ tăng khi chia theo khung. Các khung cùng cảnh có đặc trưng chung nên mô hình có thể nhận ra cảnh đã gặp. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể tăng nhẹ nếu bổ sung mẫu mới, nhưng nhãn sai và lệch miền sẽ hạn chế lợi ích. Ban ngày có thể giảm Precision hoặc F1 do báo động giả. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. 360 lượt vẫn đến từ 24 khung, nên chúng chỉ tăng trọng số của các quan sát cũ. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR sẽ giữ Recall đêm mưa cao hơn wide DR vì khớp thang đo và tỷ lệ rớt tín hiệu quan sát được. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Theo dõi F1 day_clear, vì nhiều báo động giả có thể làm Precision giảm dù Recall ban ngày còn cao. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

Trên tập kiểm định chia theo cảnh, det-v1 có Recall 98,33% ở `day_clear`, 60,00% ở `night_rain` và macro Recall 87,08%. Recall toàn tập là 90,20%, trong khi 360/612 khung thuộc `day_clear` và 120/612 khung thuộc `night_rain`. Nhóm ban ngày nhiều mẫu và có Recall cao chi phối số tổng.

Khi chia theo khung, Recall đêm mưa là 86,36%, cao hơn 26,36 điểm phần trăm. Cả 432/432 khung kiểm định theo cách chia này đến từ 216 cảnh xuất hiện trong huấn luyện. Hai tập chia theo cảnh có 0 cảnh dùng chung. Đặc trưng nền của các khung cùng cảnh gần nhau nên chia sai có thể thưởng cho việc ghi nhớ cảnh. Hai cách chia còn có số khung kiểm định khác nhau, vì vậy chênh lệch đo được là chênh lệch giữa hai giao thức của lab. [Số đo CP1](../results/cp1_audit.json)

![Recall theo lát cắt cho hai giao thức chia dữ liệu](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Loại | Còn lại |
|---|---:|---:|
| Kho Gen ban đầu | | 640 |
| Thiếu vật | 75 | 565 |
| Lệch hộp IoU | 75 | 490 |
| Vật ma không có nhãn | 75 | 415 |
| Trùng với tập kiểm định thật | 23 | 392 |
| Gần trùng trong kho sinh | 102 | 290 |
| Chọn theo ngân sách CP3 | 150 | 140 |

Trên 60 mẫu kiểm tay, cả 42 mẫu được giữ đều sạch, và bộ lọc loại cả 18 mẫu bẩn. Precision sạch là 100% trong tập kiểm tay. Mỗi mẫu chỉ tính vào cổng loại đầu tiên. Trong CP5, đối chứng dùng đầy đủ 290 mẫu sau khử trùng và 407 mẫu sim đã thích nghi. Tập con 140 mẫu là kết quả riêng của bài tập ngân sách CP3. [CP2](../results/cp2_label_trust.json) · [CP3](../results/cp3_curation.json)

Tập huấn luyện thực nghiệm có 672 khung nhóm khác và 12 khung đêm mưa. Lặp 12 khung ×15 cho 852 lượt danh nghĩa, với `ESS = (672 + 12 × 15)² / (672 + 12 × 15²) = 215,27`. Với 852 lượt độc lập và trọng số đều, ESS sẽ là 852. Trong bài dự đoán minh họa, 24 khung lặp đều ×15 có ESS riêng bằng 24. Cả hai phép tính phản ánh việc lặp làm tăng trọng số của quan sát sẵn có.

![Các bước lọc và cỡ mẫu hiệu dụng](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Đã loại 9/420 khung sim có NaN/Inf và 4/420 khung có gai vượt ngưỡng, còn 407 khung. Log đêm mưa chưa gán nhãn cho `dropout_p = 19,84%`. Chuẩn L2 giữa trung bình sim và trung bình tín hiệu thật đang hoạt động là 8,6114.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|
| Chỉ dữ liệu thật | 60,00% | 98,33% | 98,06% |
| Sim gốc đã loại lỗi render | 43,33% | 43,33% | 52,00% |
| Wide DR | 68,33% | 97,78% | 96,70% |
| Targeted DR | 96,67% | 97,78% | 95,91% |

Ba cấu hình có sim dùng 30% trọng số huấn luyện cho sim và được đo trên cùng tập kiểm định thật của lab. Sim gốc có lệch tâm và thang đo lớn ở các kênh đêm mưa, đồng thời thiếu cơ chế rớt tín hiệu. Những lệch đó có thể khiến mô hình học biên quyết định hoạt động kém trên dữ liệu thật, phù hợp với mức Recall 43,33% ở cả hai lát cắt. Wide DR đặt rớt tín hiệu 78% so với 19,84% trong log, và biên độ co giãn ±340% còn cho phép hệ số âm làm đảo dấu đặc trưng. Targeted DR khớp moment theo kênh trên tín hiệu hoạt động trước, rồi mới mô phỏng rớt tín hiệu. Trên cùng tập kiểm định, Targeted DR tăng Recall đêm mưa 53,33 điểm phần trăm so với sim gốc và 28,33 điểm so với Wide DR, trong khi giảm F1 ban ngày 2,15 điểm so với chỉ dữ liệu thật. [Số đo CP4](../results/cp4_sim_adapt.json)

![So sánh bốn cấu hình Sim-to-Real](../results/fig_cp4_sim_dr.png)

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao det-v2 (CP5)

- **Chọn `α* = 0,20`** trên tập kiểm định chia theo cảnh. Đây là α nhỏ nhất trong các cấu hình hợp lệ đạt Recall đêm mưa 96,67%. Ngưỡng bảo vệ F1 ban ngày là 94,06%, từ 98,06% trừ 4,00 điểm phần trăm. Các mức 0,45, 0,65 và 0,85 bị loại. Ở 0,45 chỉ F1 vi phạm, còn 0,65 và 0,85 vi phạm cả F1 lẫn Recall ban ngày.
- **Ngưỡng quyết định 0,55**. Sau khi áp dụng ngưỡng, FPR ban ngày là 3,89%, Precision ban ngày là 96,17%, F1 ban ngày là 96,97% và F1 đêm mưa là 98,31%. ECE của xác suất trên cả tập kiểm định là 0,046579.
- **So sánh cùng ngân sách** ở ngưỡng 0,50 trước hiệu chuẩn, trên cùng tập kiểm định thật.

| Phương án | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| det-v1, α = 0 | 60,00% | 98,06% |
| Trộn bừa chưa lọc, α = 0,30 | 41,67% | 70,00% |
| Lặp đêm mưa thật ×15 | 80,00% | 96,40% |
| Lọc + Targeted DR, α = 0,20 | 96,67% | 96,17% |

Ở α = 0,85, Recall trên tập test pha ảnh sinh đạt 94,44% so với 87,50% ở α = 0,20, nhưng F1 ban ngày trên tập thật giảm từ 96,17% xuống 86,86%. Tập pha gồm 240 mẫu tổng hợp lấy từ kho đã dùng để huấn luyện và 60 mẫu kiểm định thật. Tỷ trọng miền sinh áp đảo và sự trùng với dữ liệu huấn luyện ưu ái mô hình khớp miền sinh. Nếu chọn bằng chỉ số này, α = 0,85 vượt α = 0,20 dù vi phạm giới hạn bảo vệ ban ngày. [CP5](../results/cp5_mixing.json) · [Ứng viên det-v2](../results/candidate_v2.json)

![Đường cong tỷ lệ trộn, giới hạn bảo vệ và test pha ảnh sinh](../results/fig_cp5_mixing.png)

| Lỗi | Vị trí | Tác động nếu giữ lỗi |
|---|---|---|
| B1 | `audit.optimism_gap` | Lấy Recall chia theo cảnh trừ Recall chia theo khung làm độ thổi phồng đổi dấu. |
| B2 | `label_trust.box_area` | Hai chiều âm nhân nhau ra diện tích dương, có thể cho hộp đảo hoặc giao hộp rời nhau điểm IoU sai. |
| B3 | `sim_adapt.channel_mean_std` | Thống kê toàn ma trận rồi lặp qua các kênh làm mất độ lệch tâm và thang đo riêng của cảm biến. |
| B4 | `mixing.expected_calibration_error` | Cho các bin trọng số bằng nhau làm một bin rất thưa có ảnh hưởng như bin nhiều mẫu. |

### Thử thách mở

`build_v2_recipe` loại nhãn lỗi và mẫu trùng, thích nghi sim theo thống kê log thật, rồi so sánh nguồn Gen, nguồn Sim và phối hợp hai nguồn. Trong mỗi nguồn, ngân sách được chia đều giữa các lớp hiện diện. Các ứng viên khác nhau ở trọng số đêm mưa thật và mức trộn. Hàm chọn mô hình và ngưỡng trên tập kiểm định thật, ưu tiên F1 đêm mưa, phạt tụt F1 ban ngày và ECE cao. Hiệu chỉnh dốc dương và độ dịch của logit giữ thứ hạng xác suất.

Kết quả xem trước của thử thách mở đạt 15/15 trên P1 và P2 theo `evaluate.py`. Đây là phép xem trước theo giao thức công khai sử dụng tập kiểm định đã đưa cho công thức. Điểm chính thức cần tập test ẩn trong Release Pack E1–E5.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

| Dự đoán | Đối chiếu trên MSHV 2A202603852 |
|---|---|
| 1 | Đúng. Chia theo khung tăng Recall đêm mưa 26,36 điểm phần trăm và làm 432/432 khung kiểm định dùng chung cảnh với train. |
| 2 | Đúng về suy giảm ban ngày, sai về chiều Recall đêm mưa. Trộn bừa 30% làm Recall đêm mưa giảm từ 60,00% xuống 41,67% và F1 ban ngày giảm từ 98,06% xuống 70,00%. Đối chứng trộn bừa đồng thời có nhãn lỗi và sim chưa thích nghi, nên phép đo này không tách được phần suy giảm do từng nguyên nhân. |
| 3 | Đúng. ESS của toàn tập có lặp chỉ 215,27 so với 852 lượt danh nghĩa. Mẫu lặp tăng trọng số của 12 khung đêm mưa ở tập train cá nhân. |
| 4 | Đúng. Với cùng ngân sách 30% sim, Targeted DR đạt 96,67% Recall đêm mưa, cao hơn 68,33% của Wide DR. |
| 5 | Đúng. Ở α = 0,85, Recall ban ngày giảm 8,33 điểm, còn F1 giảm 11,20 điểm. Mức giảm F1 lớn hơn phản ánh Precision cũng suy giảm. |

Ở Buổi 13, phát lại v1 và v2 trên cùng nhật ký thật mới, chia theo cảnh và giữ riêng các lát cắt đêm mưa, ban ngày và che khuất. Kiểm F1 ban ngày, FPR và Recall đêm mưa với khoảng tin cậy bootstrap theo cảnh. Sau đó mới chạy vòng kín và ghi nhận số cảnh can thiệp do bỏ sót hoặc báo động giả. Giữ nguyên ngưỡng 0,55 trong phép kiểm độc lập và đưa về v1 nếu v2 vượt giới hạn bảo vệ đã thống nhất.

Kết quả ST1 và ST2 nằm trong [báo cáo phần mở rộng](STRETCH.md).
