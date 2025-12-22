🧠 MTCNN_FaceNet – Hệ thống Nhận diện Khuôn Mặt

Dự án này thực hiện nhận diện khuôn mặt theo thời gian thực sử dụng:

🟣 FaceNet → Trích xuất đặc trưng (embeddings)

🟢 SVM (Support Vector Machine) → Phân loại danh tính

🔵 Haar Cascade → Phát hiện khuôn mặt trong khung hình

📋 Tính năng chính

✔️ Thu thập & xử lý dữ liệu
Tự động tải ảnh từ các thư mục nhãn

✔️ Trích xuất đặc trưng (Embeddings)
Sử dụng model keras-facenet đã huấn luyện trước

✔️ Huấn luyện (Training)
Train SVM + lưu model để dùng lại

✔️ Nhận diện realtime
Nhận diện trực tiếp từ Webcam

✔️ Cơ chế Unknown
Sử dụng Cosine Distance để loại khuôn mặt lạ

📂 Cấu trúc thư mục
MTCNN_FaceNet/
├── dataset/                      # Thư mục chứa ảnh dùng để train
│   ├── bao/
│   ├── hau/
│   ├── hoang/
│   ├── messi/
│   ├── neymar/
│   ├── ronaldo/
│   └── sen/
│
├── sample_data/                  # Nơi lưu trữ model và dữ liệu đã xử lý
│   ├── faces_embeddings_done.npz
│   ├── label_encoder.pkl
│   └── svm_model.pkl
│
├── main.py                       # Nhận diện qua Webcam
├── main_train.py                 # Huấn luyện model
├── face_loader.py                # Load ảnh dataset
├── facenet_embedder.py           # Tạo embeddings
├── train_svm.py                  # Train SVM
├── utils_plot.py                 # Vẽ biểu đồ
└── haarcascade_frontalface_default.xml

⚙️ Yêu cầu cài đặt

Cài Python và các thư viện cần thiết:

pip install opencv-python numpy scikit-learn keras-facenet matplotlib

🚀 Hướng dẫn sử dụng
🔹 1️⃣ Chuẩn bị dữ liệu

Tạo thư mục cho từng người trong dataset/:

dataset/nguyen_van_a/anh1.jpg
dataset/nguyen_van_a/anh2.jpg

🔹 2️⃣ Huấn luyện mô hình

Chạy:

python main_train.py


Quá trình bao gồm:

📂 Load ảnh từ dataset
🧠 Tạo embeddings
🤖 Train SVM
💾 Lưu:

svm_model.pkl
label_encoder.pkl
faces_embeddings_done.npz


📈 Vẽ biểu đồ huấn luyện

🔹 3️⃣ Nhận diện Realtime (Webcam)

Kết nối camera và chạy:

python main.py


Thao tác:

Nhấn q để thoát

🧠 Cơ chế hoạt động

Camera phát hiện khuôn mặt

Tính Cosine Distance

Nếu khoảng cách < THRESHOLD (0.45) → Predict bằng SVM

Nếu lớn hơn → hiển thị Unknown

🔧 Tùy chỉnh

Thay đổi ngưỡng nhận diện trong main.py

THRESHOLD = 0.45


Giảm → hạn chế nhận nhầm người lạ

Tăng → tránh bỏ sót người quen

FaceNet input size:

(160, 160)

📝 Lưu ý

⚠️ File:

haarcascade_frontalface_default.xml


👉 Phải nằm cùng thư mục với main.py
💡 Ánh sáng tốt → kết quả chính xác hơn
