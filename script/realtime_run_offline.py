from ultralytics import YOLO
import cv2
import time
from get_offset import get_offset

def main():
    # Load mô hình đã huấn luyện xong
    model = YOLO(r"D:\Project\trash_car\weights\yolov8s_train\weights\best.pt")

    # Mở webcam (0 là webcam mặc định)
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("failed to open webcam")
        return
    fov = int(input("Enter Field of View of hardware:"))
    # Vòng lặp realtime
    while True:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        # Dự đoán
        # === CẮT VIỀN (MASK) VÀ RESIZE FRAME ===
        mask_top = 50
        mask_bottom = 50
        mask_left = 80
        mask_right = 80

        cropped_frame = frame[mask_top:frame.shape[0]-mask_bottom,
                            mask_left:frame.shape[1]-mask_right]

        # Resize về lại kích thước 640x480 để model xử lý đúng
        resized_frame = cv2.resize(cropped_frame, (640, 480))

        # === DỰ ĐOÁN BẰNG MODEL ===
        results = model.predict(source=resized_frame, conf=0.5, device=0, verbose=False)

        # === VẼ KẾT QUẢ ===
        annotated_frame = results[0].plot()

        # (Nếu đang vẽ thông tin lên khung hình)
        cv2.putText(annotated_frame, f'Frame size: 640x480', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        annotated_frame = results[0].plot()

        # Tính FPS
        end_time = time.time()
        fps = 1 / (end_time - start_time + 1e-6)  # tránh chia 0

        # Hiển thị FPS lên ảnh
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        # Hiển thị ảnh
        cv2.putText(annotated_frame, "Press 'Q' to exit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # Hiển thị kích thước của frame
        cv2.putText(annotated_frame, f"Frame size: {frame.shape[1]}x{frame.shape[0]}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        boxes = results[0].boxes.xyxy.cpu().numpy()
        
        for i, box in enumerate(boxes):
            object_angle = get_offset(box, fov=fov)
            cv2.putText(
                annotated_frame,
                f"Ob_Offset: {object_angle :.1f} ",
                (10, 120 + 30 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        # Hiển thị cửa sổ (đặt sau khi vẽ offset)
        cv2.imshow("YOLOv8 Realtime (Q để thoát)", annotated_frame)

        # Nhấn Q để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()