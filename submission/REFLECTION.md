# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Công cụ và phần việc có hỗ trợ

Dùng Codex để đọc repo, chẩn đoán pytest, triển khai CP1–CP5, thử thách mở và ST1/ST2, soạn năm dự đoán trước khi chạy pipeline, chạy thí nghiệm và tổng hợp báo cáo từ các tệp kết quả. Môi trường dùng Python 3.12.16, NumPy 2.4.6, Matplotlib 3.11.2 và pytest 8.4.2. Bài sử dụng bộ dữ liệu cá nhân sinh từ MSHV 2A202603852.

## 2. Kiểm chứng độc lập

- Tính lại ca B4 bằng tay. Chín dự đoán 0,85 trong bin đông có sai số 0,15. Một dự đoán 0,05 trong bin thưa có sai số 0,95. ECE theo trọng số là `(9 × 0,15 + 1 × 0,95) / 10 = 0,23`, khớp test. Mã ban đầu tính trung bình đều hai bin nên trả 0,55.
- Kiểm lại ESS từ số khung train theo lát cắt. Với 672 khung trọng số 1 và 12 khung trọng số 15, tử là 852² và mẫu là 3.372, cho ESS 215,274, khớp CP3.
- Chạy bộ pytest công khai và trình chấm công khai của đề rồi kiểm lại SHA-256 của các tệp đóng băng. Thử thách mở có kết quả xem trước trên P1/P2. Kết quả E1–E5 chưa được xác nhận trong lượt này.
