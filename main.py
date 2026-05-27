import cv2
import numpy as np
import os
import pickle
import time
import logging
from typing import List, Tuple, Optional
from insightface.app import FaceAnalysis
from sklearn.svm import SVC
import onnxruntime as ort

# 1. CẤU HÌNH LOGGING CHUYÊN NGHIỆP
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class FaceRecognitionSystem:
    """
    Hệ thống nhận diện khuôn mặt kết hợp InsightFace (ArcFace/ResNet50) trích xuất đặc trưng và SVM để phân loại.
    """
    def __init__(self, dataset_dir: str = "dataset", model_file: str = "insightface_svm.pkl", threshold: float = 0.85):
        self.dataset_dir = dataset_dir
        self.model_file = model_file
        self.threshold = threshold
        self.app = self._initialize_model()
        self._prepare_directories()

    def _initialize_model(self) -> FaceAnalysis:
        """Khởi tạo mô hình InsightFace với GPU ưu tiên."""
        ort.set_default_logger_severity(0)
        try:
            app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            app.prepare(ctx_id=0, det_size=(640, 640))
            logging.info("Khởi tạo mô hình thành công (Ưu tiên GPU).")
            return app
        except Exception as e:
            logging.error(f"Lỗi khởi tạo mô hình: {e}")
            raise

    def _prepare_directories(self) -> None:
        """Tạo cấu trúc thư mục chứa dữ liệu nếu chưa có."""
        os.makedirs(self.dataset_dir, exist_ok=True)
        os.makedirs(os.path.join(self.dataset_dir, "0_Unknown"), exist_ok=True)
        logging.info("Sẵn sàng thư mục Dataset.")

    def register_user(self, user_id: str, user_name: str, num_images: int = 15) -> None:
        """Đăng ký khuôn mặt sinh viên mới qua Camera."""
        save_path = os.path.join(self.dataset_dir, f"{user_id}_{user_name}")
        os.makedirs(save_path, exist_ok=True)
        
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            logging.error("Không thể kết nối với Camera!")
            return

        logging.info("Đang mồi Camera... Vui lòng đợi 2 giây...")
        time.sleep(2) 

        count = 0
        last_time = time.time()
        logging.info("Camera đã sẵn sàng! Hãy nhìn thẳng vào cam.")

        while count < num_images:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            
            faces = self.app.get(frame)
            
            if faces:
                for face in faces:
                    bbox = face.bbox.astype(int)
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                    
                    if time.time() - last_time >= 0.7:
                        img_path = os.path.join(save_path, f"{count}.jpg")
                        cv2.imwrite(img_path, frame)
                        count += 1
                        last_time = time.time()
                        logging.info(f"Đã lưu ảnh {count}/{num_images}")
            else:
                cv2.putText(frame, "CHUA THAY MAT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.putText(frame, f"Tien do: {count}/{num_images}", (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Dang Ky - Bam Q de thoat", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'): 
                break

        cap.release()
        cv2.destroyAllWindows()
        logging.info(f"Hoàn tất! Dữ liệu lưu tại: {save_path}")

    def train_model(self) -> None:
        """Huấn luyện bộ phân loại SVM dựa trên embeddings từ InsightFace."""
        logging.info("Đang huấn luyện bộ phân loại SVM...")
        X, y = [], []
        
        for person_folder in os.listdir(self.dataset_dir):
            person_path = os.path.join(self.dataset_dir, person_folder)
            if not os.path.isdir(person_path): 
                continue
            
            logging.info(f"Đang trích xuất đặc trưng: {person_folder}...")
            for img_name in os.listdir(person_path):
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path)
                if img is None: 
                    continue
                
                faces = self.app.get(img)
                if faces:
                    # Lấy normed_embedding (vector 512 chiều)
                    X.append(faces[0].normed_embedding)
                    y.append(person_folder)
        
        if len(set(y)) < 2:
            logging.error("Cần ít nhất 2 nhóm người (Tính cả 0_Unknown) để huấn luyện!")
            return

        try:
            clf = SVC(kernel='linear', probability=True)
            clf.fit(X, y)
            with open(self.model_file, 'wb') as f:
                pickle.dump(clf, f)
            logging.info(f"THÀNH CÔNG: Model đã được lưu vào '{self.model_file}'")
        except Exception as e:
            logging.error(f"Lỗi trong quá trình huấn luyện: {e}")

    def attendance(self) -> None:
        """Chạy pipeline nhận diện thời gian thực."""
        if not os.path.exists(self.model_file):
            logging.error("Chưa có file model. Hãy huấn luyện (Train) trước!")
            return
            
        try:
            with open(self.model_file, 'rb') as f:
                clf = pickle.load(f)
        except Exception as e:
            logging.error(f"Lỗi tải model: {e}")
            return
        
        logging.info("Hệ thống điểm danh đang hoạt động. Bấm 'q' để thoát.")
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret: 
                break
            
            faces = self.app.get(frame)
            for face in faces:
                bbox = face.bbox.astype(int)
                embedding = face.normed_embedding.reshape(1, -1)
                
                proba = clf.predict_proba(embedding)[0]
                max_prob = np.max(proba)
                label = clf.classes_[np.argmax(proba)]
                
                if max_prob > self.threshold and label != "0_Unknown":
                    display_text = f"{label} ({max_prob*100:.1f}%)"
                    color = (0, 255, 0) 
                else:
                    display_text = "Unknown"
                    color = (0, 0, 255) 
                
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                cv2.putText(frame, display_text, (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Diem Danh: InsightFace + SVM", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): 
                break

        cap.release()
        cv2.destroyAllWindows()

def main():
    system = FaceRecognitionSystem()
    
    while True:
        print("\n===== HỆ THỐNG NHẬN DIỆN KHUÔN MẶT =====")
        print("1. Đăng ký sinh viên mới")
        print("2. Huấn luyện hệ thống (Train)")
        print("3. Bắt đầu điểm danh")
        print("4. Thoát")
        choice = input("Chọn chức năng (1-4): ")
        
        if choice == '1': 
            print("\n--- ĐĂNG KÝ MỚI ---")
            uid = input("Nhập Mã SV (VD: HE200000): ").strip()
            uname = input("Nhập Tên (Không dấu): ").strip()
            if uid and uname:
                system.register_user(uid, uname)
            else:
                logging.warning("Mã SV và Tên không được để trống!")
        elif choice == '2': 
            system.train_model()
        elif choice == '3': 
            system.attendance()
        elif choice == '4': 
            break
        else: 
            logging.warning("Lựa chọn không hợp lệ!")

if __name__ == "__main__":
    main()