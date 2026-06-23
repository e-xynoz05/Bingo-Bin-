import cv2
from ultralytics import YOLO

# -------------------------
# LOAD MODELS
# -------------------------
model1 = YOLO("best.pt")
model2 = YOLO("bestfood.pt")

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture("http://192.168.29.54:8080/video")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("✅ Optimized fallback system started")

frame_count = 0

while True:
    cap.grab()
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 Resize (huge speed boost)
    frame = cv2.resize(frame, (480, 360))
    frame_count += 1

    # 🔥 Frame skipping (cuts load ~50%)
    if frame_count % 2 != 0:
        cv2.imshow("Fallback YOLO (Fast)", frame)
        if cv2.waitKey(1) == 27:
            break
        continue

    annotated = frame.copy()
    detected = False

    # -------------------------
    # 🔥 MODEL 1 (USE detect, NOT track)
    # -------------------------
    results1 = model1(
        frame,
        conf=0.15,
        imgsz=320,
        verbose=False
    )

    if results1[0].boxes is not None and len(results1[0].boxes) > 0:
        annotated = results1[0].plot()
        detected = True

    # -------------------------
    # 🔥 FALLBACK MODEL 2 (ONLY IF NEEDED)
    # -------------------------
    if not detected:
        results2 = model2(
            frame,
            conf=0.15,
            imgsz=320,
            verbose=False
        )

        if results2[0].boxes is not None and len(results2[0].boxes) > 0:
            annotated = results2[0].plot()

    # -------------------------
    # DISPLAY
    # -------------------------
    cv2.imshow("Fallback YOLO (Fast)", annotated)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()