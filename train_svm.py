# -*- coding: utf-8 -*-
# model_trainer.py

import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from datetime import datetime
from train_and_save_model import plot_train_test_with_accuracy
from sklearn.metrics import hinge_loss

MODEL_DIR = 'sample_data/' 
# ĐỊNH NGHĨA THƯ MỤC BACKUP MỚI
BACKUP_DIR = os.path.join(MODEL_DIR, 'backup_history')

# Chỉ cần file EMBEDDINGS và MODEL chính
EMBEDDINGS_FILE = os.path.join(MODEL_DIR, 'faces_embeddings_done.npz')
MODEL_FILE = os.path.join(MODEL_DIR, 'svm_model.pkl')
ENCODER_FILE = os.path.join(MODEL_DIR, 'label_encoder.pkl') 

def compute_svm_loss(model, X, Y):
    scores = model.decision_function(X)
    return hinge_loss(Y, scores)

def train_and_save_model(EMBEDDED_X, Y_labels):

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    # TẠO THƯ MỤC BACKUP NẾU CHƯA TỒN TẠI
    if not os.path.exists(BACKUP_DIR):
        os.makedirs(BACKUP_DIR)
        
    # 1. Encoding Nhãn 
    encoder = LabelEncoder()
    encoder.fit(Y_labels)
    Y_encoded = encoder.transform(Y_labels)
    print(f"Classes: {list(encoder.classes_)}")
    
    # 2. Chia tập Train/Test
    X_train, X_test, Y_train, Y_test = train_test_split(
        EMBEDDED_X, Y_encoded, test_size=0.2, shuffle=True, random_state=17
    )
    
    # 3. Huấn luyện SVM 
    print("Bắt đầu huấn luyện mô hình SVM...")
    model = SVC(kernel='linear', probability=True)
    model.fit(X_train, Y_train)
    print("Huấn luyện hoàn tất.")

    # 4. Đánh giá 
    ypreds_train = model.predict(X_train)
    ypreds_test = model.predict(X_test)

    acc_train = accuracy_score(Y_train, ypreds_train)
    acc_test  = accuracy_score(Y_test, ypreds_test)
    
    print(f"Accuracy (Train): {accuracy_score(Y_train, ypreds_train):.4f}")
    print(f"Accuracy (Test): {accuracy_score(Y_test, ypreds_test):.4f}")

    train_loss = compute_svm_loss(model, X_train, Y_train)
    test_loss  = compute_svm_loss(model, X_test,  Y_test)

    print(f"Loss (Train): {train_loss:.4f}")
    print(f"Loss (Test):  {test_loss:.4f}")

    # Gửi loss qua hàm vẽ
    plot_train_test_with_accuracy(
        Y_train, Y_test,
        encoder,
        acc_train, acc_test,
        train_loss, test_loss
    )

    # 5. Backup file cũ (NẾU CÓ) và Lưu mô hình mới
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Kiểm tra và backup file model cũ
    if os.path.exists(MODEL_FILE):
        # Tạo tên file backup mới (chỉ tên file)
        backup_filename = os.path.basename(MODEL_FILE).replace('.pkl', f'_backup_{timestamp}.pkl')
        # Tạo đường dẫn đầy đủ đến thư mục backup
        backup_model_path = os.path.join(BACKUP_DIR, backup_filename)
        try:
            # Dùng os.rename để di chuyển file sang thư mục mới
            os.rename(MODEL_FILE, backup_model_path)
            print(f"Đã backup mô hình cũ -> {backup_model_path}")
        except Exception as e:
            print(f"LỖI khi backup file model: {e}")

    # Kiểm tra và backup file encoder cũ
    if os.path.exists(ENCODER_FILE):
        # Tạo tên file backup mới (chỉ tên file)
        backup_filename = os.path.basename(ENCODER_FILE).replace('.pkl', f'_backup_{timestamp}.pkl')
        # Tạo đường dẫn đầy đủ đến thư mục backup
        backup_encoder_path = os.path.join(BACKUP_DIR, backup_filename)
        try:
            # Dùng os.rename để di chuyển file sang thư mục mới
            os.rename(ENCODER_FILE, backup_encoder_path)
            print(f"Đã backup encoder cũ -> {backup_encoder_path}")
        except Exception as e:
            print(f"LỖI khi backup file encoder: {e}")
    
    # Lưu mô hình và Encoder MỚI
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    
    with open(ENCODER_FILE, 'wb') as f:
        pickle.dump(encoder, f)
        
    print(f"Mô hình MỚI đã lưu tại: {MODEL_FILE}")
    print(f"Encoder MỚI đã lưu tại: {ENCODER_FILE}")
    
    # SVM không có history, nên chỉ trả về model và encoder
    return model, encoder

def load_model_and_encoder():
    """Tải mô hình SVM và LabelEncoder đã lưu."""
    # ... (giữ nguyên hàm này)
    try:
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        # SỬ DỤNG ENCODER_FILE ĐỂ TẢI TỪ ĐÚNG THƯ MỤC
        with open(ENCODER_FILE, 'rb') as f:
            encoder = pickle.load(f)
        print("Đã tải mô hình và encoder thành công.")
        return model, encoder
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file mô hình ({MODEL_FILE}) hoặc encoder ({ENCODER_FILE}) đã lưu.")
        return None, None