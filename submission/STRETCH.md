# Phần mở rộng Day 27 · 2A202603852

Hai phép so sánh giữ 684 là tổng trọng số huấn luyện, dùng cùng tập kiểm định chia theo cảnh và cùng lưới tỷ lệ trộn CP5. Chạy từ thư mục gốc sau khi sinh dữ liệu cá nhân.

```sh
python -m stretch.tune_trust
python -m stretch.hard_mining --seed 27
```

## ST1 · Chọn ngưỡng Label Trust trên tập kiểm tay

Quét cả hai ngưỡng từ 0,05 tới 0,95, bước 0,05. Trong các cấu hình có precision sạch ít nhất 98% trên 60 mẫu kiểm tay, ưu tiên số mẫu giữ trên tập kiểm tay, rồi precision, số mẫu giữ trong toàn kho và ngưỡng cao hơn khi vẫn hòa. Kết quả Recall được đo sau khử trùng, áp Targeted DR và chạy lại cùng lưới CP5.

| Ngưỡng IoU / score | Giữ trên tập kiểm tay | Precision sạch kiểm tay | Giữ cả kho | Sau khử trùng và rò rỉ | α được chọn | Recall đêm mưa |
|---|---:|---:|---:|---:|---:|---:|
| Cố định 0,60 / 0,55 | 42/60 | 100% | 415 | 290 | 0,20 | 96,67% |
| Chọn qua kiểm tay 0,05 / 0,70 | 42/60 | 100% | 417 | 292 | 0,20 | 96,67% |

Recall thay đổi **0,00 điểm phần trăm** ở α được chọn. Hai mẫu thêm đều nằm ngoài tập kiểm tay. Mẫu kiểm tay nhỏ nên precision 100% ở đây chưa cho biết hai mẫu thêm có sạch hay không.

## ST2 · Tuyển chọn 50% mẫu gần biên quyết định

Kho sạch có 697 mẫu, gồm 290 mẫu Gen đã qua lọc/khử trùng và 407 mẫu Sim sau Targeted DR. Mỗi phương án chọn 348 mẫu. Hard-mining xếp theo `|p − 0,5|` của det-v1, ổn định theo thứ tự kho khi hòa. Đối chứng chọn ngẫu nhiên không hoàn lại với seed 27. Khoảng cách trung bình tới biên là 0,1606 ở hard-mining và 0,2917 ở đối chứng. Hard-mining lấy 181 mẫu dương, đối chứng lấy 169.

| α | Ngẫu nhiên Recall đêm mưa | Hard-mining Recall đêm mưa | Ngẫu nhiên F1 ban ngày | Hard-mining F1 ban ngày |
|---:|---:|---:|---:|---:|
| 0,00 | 60,00% | 60,00% | 98,06% | 98,06% |
| 0,10 | 88,33% | 88,33% | 97,24% | 97,79% |
| 0,20 | 96,67% | 95,00% | 96,44% | 96,70% |
| 0,30 | 96,67% | 96,67% | 96,17% | 96,17% |
| 0,45 | 96,67% | 96,67% | 95,08% | 95,63% |
| 0,65 | 96,67% | 96,67% | 92,05% | 93,48% |
| 0,85 | 98,33% | 98,33% | 86,56% | 88,89% |

Sau áp ràng buộc CP5, ngẫu nhiên chọn α = 0,20 và hard-mining chọn α = 0,30. Cả hai đạt Recall đêm mưa 96,67%. Ở α = 0,20, hard-mining thấp hơn 1,67 điểm Recall đêm mưa nhưng cao hơn 0,26 điểm F1 ban ngày. Hai nhóm cùng ngân sách và số mẫu tổng hợp, nhưng có tỷ lệ lớp dương khác nhau. Đây là một lượt đối chứng ngẫu nhiên. Để kiểm độ ổn định, có thể lặp đối chứng qua nhiều seed và cố định hạn mức lớp cho cả hai phương án.
