import os
import cv2 as cv
import numpy as np
from mtcnn.mtcnn import MTCNN


DATA_DIR = "dataset/" 

class Face_Loading:
    def __init__(self, directory=DATA_DIR):
        self.directory = directory
        self.target_size = (160, 160)
        self.X = []
        self.Y = []
        self.detector = MTCNN()

    def extract_face(self, filename):
        """Phát hiện khuôn mặt bằng MTCNN, cắt và resize."""
        img = cv.imread(filename)
        # Kiểm tra nếu ảnh không đọc được
        if img is None:
            raise FileNotFoundError(f"Không thể đọc file: {filename}")
            
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        
        # Lấy khuôn mặt đầu tiên
        results = self.detector.detect_faces(img)
        if not results:
            raise ValueError("Không tìm thấy khuôn mặt.")
            
        x, y, w, h = results[0]['box']
        x, y = abs(x), abs(y)
        face = img[y:y + h, x:x + w]
        face_arr = cv.resize(face, self.target_size)
        return face_arr

    def load_faces(self, dir):
        """Tải tất cả các khuôn mặt từ một thư mục con (một người)."""
        FACES = []
        for im_name in os.listdir(dir):
            try:
                path = os.path.join(dir, im_name)
                # Đảm bảo chỉ xử lý file ảnh
                if os.path.isfile(path) and im_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    single_face = self.extract_face(path)
                    FACES.append(single_face)
            except Exception as e:
                # print(f"Lỗi khi xử lý {im_name}: {e}") 
                pass
        return FACES

    def load_classes(self):
        """Tải tất cả các lớp (người) và gán nhãn."""
        for sub_dir in os.listdir(self.directory):
            path = os.path.join(self.directory, sub_dir)
            if os.path.isdir(path):
                FACES = self.load_faces(path)
                labels = [sub_dir for _ in range(len(FACES))]
                print(f"Loaded successfully: {sub_dir} ({len(labels)} faces)")
                self.X.extend(FACES)
                self.Y.extend(labels)
        
        # Chuyển đổi thành NumPy array cuối cùng
        return np.asarray(self.X), np.asarray(self.Y)
