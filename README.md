# Telco Customer Churn Predictor — Pure Python ID3 Web App

Ứng dụng Web trực quan hóa và dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông (**Customer Churn Prediction**) bằng **thuật toán Cây quyết định ID3 thuần Python**, thực hiện bởi **Nhóm 5 – Trường Đại học Thủy Lợi**.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/TuyenTran205/telco-churn-id3-web)

## Tính năng chính
1. **Tổng quan & So sánh mô hình:** Thống kê dữ liệu Telco (7.043 khách hàng), xếp hạng Information Gain tại nút gốc, đối chiếu kết quả giữa ID3 thuần Python và Weka (J48, Naïve Bayes, KNN), kèm Confusion Matrix & Precision/Recall/F1.
2. **Dự đoán 1 khách hàng:** Form nhập trực quan (hỗ trợ cả số thực thô như số tháng `tenure`, cước USD lẫn nhãn rời rạc), có nút điền nhanh hồ sơ mẫu, hiển thị lộ trình đường đi trên cây ID3 và gợi ý giữ chân khách hàng.
3. **Phân tích CSV hàng loạt & Mini-Weka:** Tải lên tệp `.csv` thuê bao viễn thông để chấm điểm hàng loạt (tự động xử lý tệp thô hoặc thiếu cột `Churn`), hoặc chuyển sang chế độ **Huấn luyện CSV bất kỳ** để chạy ID3 cho mọi tập dữ liệu phân loại khác.
4. **Khám phá Cây quyết định ID3:** Đóng/mở tương tác từng nhánh cây theo `max_depth` (`3–6`) và trích xuất tập luật `IF-THEN`.

## Chạy cục bộ (Local)
```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000` (hoặc `/docs` để xem tài liệu Swagger API).
