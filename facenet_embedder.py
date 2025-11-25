# face_embedder.py

import numpy as np
from keras_facenet import FaceNet


embedder = FaceNet()

def get_embedding(face_img):
    """Tính toán embedding 128 chiều cho một khuôn mặt."""
    # FaceNet yêu cầu input float32 và mở rộng chiều batch (1, 160, 160, 3)
    face_img = face_img.astype('float32')
    face_img = np.expand_dims(face_img, axis=0)
    
    # Hàm embeddings trong keras_facenet đã xử lý chuẩn hóa nội bộ
    yhat = embedder.embeddings(face_img)
    return yhat[0]

def embed_faces(X_faces):
    """Tính toán embeddings cho tất cả các khuôn mặt trong mảng X."""
    EMBEDDED_X = []
    print("Bắt đầu tính toán FaceNet Embeddings...")
    for i, img in enumerate(X_faces):
        EMBEDDED_X.append(get_embedding(img))
        if (i + 1) % 50 == 0:
            print(f"  Đã xử lý {i + 1} khuôn mặt...")

    EMBEDDED_X = np.asarray(EMBEDDED_X)
    print("Hoàn thành tính toán embeddings.")
    return EMBEDDED_X