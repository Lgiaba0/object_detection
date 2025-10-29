from ultralytics import YOLO

def main():
    # Khởi tạo mô hình YOLOv8s
    model = YOLO(r"D:\Project\trash_car\weights\yolov8s_train\weights\best.pt")

    # Huấn luyện mô hình
    model.train(
        data=r"D:\Project\trash_car\dataset\data.yaml",  # File YAML mô tả dataset
        epochs=100,              # Số epoch
        imgsz=640,               # Kích thước ảnh đầu vào
        batch=16,                # Tăng lên 16 để tận dụng GPU tốt hơn
        workers=4,               # Tăng lên 4 (RAM đủ sức)
        device=0,                # GPU số 0
        project=r"D:\Project\trash_car\weights",  # Thư mục lưu kết quả
        name="yolov8s_train",    # Tên run
        exist_ok=True            # Ghi đè nếu folder đã tồn tại
    )

if __name__ == "__main__":
    main()
