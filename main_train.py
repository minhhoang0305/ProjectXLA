# main_train.py

import numpy as np
import os
from face_loader import Face_Loading, DATA_DIR
from facenet_embedder import embed_faces
from train_svm import train_and_save_model, load_model_and_encoder, EMBEDDINGS_FILE
import sys

# Cấu hình encoding để tránh lỗi hiển thị tiếng Việt trên terminal Windows
sys.stdout.reconfigure(encoding='utf-8') 
sys.stderr.reconfigure(encoding='utf-8')

def main():
    # 1. Tải Dữ liệu Khuôn mặt
    faceloading = Face_Loading(DATA_DIR)
    X_faces, Y_labels = faceloading.load_classes()

    if len(X_faces) == 0:
        print("Không tìm thấy dữ liệu khuôn mặt nào hợp lệ. Vui lòng kiểm tra thư mục 'data/'.")
        return

    # 2. Tạo hoặc Tải Embeddings
    if os.path.exists(EMBEDDINGS_FILE):
        print(f"Đã tìm thấy file embeddings ({EMBEDDINGS_FILE}). Đang tải...")
        data = np.load(EMBEDDINGS_FILE)
        EMBEDDED_X, Y_loaded = data['arr_0'], data['arr_1']
        
        # Kiểm tra tính nhất quán của dữ liệu đã tải
        if not np.array_equal(Y_labels, Y_loaded):
             print("CẢNH BÁO: Nhãn dữ liệu đã thay đổi so với file .npz đã lưu. Đang tạo lại embeddings.")
             EMBEDDED_X = embed_faces(X_faces)
             np.savez_compressed(EMBEDDINGS_FILE, EMBEDDED_X, Y_labels)
    else:
        # Nếu chưa có, tạo mới và lưu lại
        EMBEDDED_X = embed_faces(X_faces)
        np.savez_compressed(EMBEDDINGS_FILE, EMBEDDED_X, Y_labels)
        print(f"Embeddings đã được lưu vào: {EMBEDDINGS_FILE}")

    # 3. Huấn luyện Mô hình
    # Thử tải mô hình cũ trước
    model, encoder = load_model_and_encoder()
    
    # Nếu không có mô hình cũ (None), thì huấn luyện mới
    print("Bắt đầu huấn luyện lại bất kể có mô hình cũ hay không...")
    model, encoder = train_and_save_model(EMBEDDED_X, Y_labels)
    
    print("\nQuá trình Tải, Nhúng và Huấn luyện đã hoàn thành.")

if __name__ == "__main__":
    main()