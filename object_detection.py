import cv2
from ultralytics import YOLO

# YOLO model load karo (yeh automatically internet se download ho jayega pehli baar)
model = YOLO('yolov8n.pt')  # 'n' means nano (fastest)

# Webcam kholo (0 = default camera)
cap = cv2.VideoCapture(0)

print("Camera on hai! 'q' press karo band karne ke liye.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Frame pe object detection chalao
    results = model(frame)
    
    # Boxes aur labels draw karo
    annotated_frame = results[0].plot()
    
    # Show karo
    cv2.imshow('Object Detection - CodeAlpha', annotated_frame)
    
    # 'q' dabane par band ho
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()