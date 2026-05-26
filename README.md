# PalmSense AI - Nhận diện chỉ tay đoán tính cách bằng CNN

PalmSense AI là một website demo ứng dụng trí tuệ nhân tạo, cho phép người dùng bật camera laptop, đưa lòng bàn tay vào khung hình và nhận kết quả dự đoán tính cách theo thời gian thực.

Dự án sử dụng mô hình CNN được train trên Google Colab, sau đó tích hợp vào website Flask để xử lý ảnh từ camera và trả về kết quả dự đoán.

> Lưu ý: Dự án mang tính mô phỏng và giải trí. Nhãn tính cách được tạo giả lập để phục vụ việc demo mô hình CNN, không phải công cụ đánh giá tính cách thật.

---

## Giới thiệu dự án

Website hoạt động theo quy trình:

1. Người dùng mở website.
2. Bật camera laptop.
3. Đưa lòng bàn tay vào khung nhận diện.
4. Website chụp frame từ camera theo thời gian thực.
5. Ảnh được gửi về backend Flask.
6. Mô hình CNN xử lý ảnh và dự đoán nhóm tính cách.
7. Kết quả được hiển thị trực tiếp trên giao diện.

---

## Các nhóm tính cách trong hệ thống

Dự án gồm 5 nhóm tính cách giả lập:

| Mã lớp | Tên hiển thị | Mô tả |
|---|---|---|
| `binh_tinh` | Điềm tĩnh | Có xu hướng bình tĩnh, suy nghĩ kỹ trước khi hành động |
| `sang_tao` | Sáng tạo | Có trí tưởng tượng tốt, thích ý tưởng mới |
| `lanh_dao` | Lãnh đạo | Quyết đoán, tự tin, có xu hướng dẫn dắt |
| `huong_ngoai` | Hướng ngoại | Thân thiện, năng lượng cao, dễ hòa nhập |
| `noi_tam` | Nội tâm | Sâu sắc, quan sát tốt, suy nghĩ nhiều trước khi chia sẻ |

---

## Công nghệ sử dụng

- Python
- Flask
- TensorFlow / Keras
- CNN
- MobileNetV2
- HTML
- CSS
- JavaScript
- Google Colab
- OpenCV
- Pillow

---

## Chức năng chính

- Train mô hình CNN trên Google Colab
- Tạo dataset tính cách giả lập từ ảnh bàn tay
- Lưu model dưới dạng `.keras`
- Website có giao diện camera real-time
- Chụp ảnh từ webcam và gửi về server
- Backend Flask xử lý ảnh và dự đoán bằng model CNN
- Hiển thị kết quả dự đoán, độ tin cậy và biểu đồ điểm từng nhóm tính cách

---

## Cấu trúc thư mục

```text
palm-realtime-web/
│
├── app.py
├── requirements.txt
│
├── assets/
│   ├── palm_personality_model.keras
│   ├── class_names.json
│   └── personality_map.json
│
└── templates/
    └── index.html
