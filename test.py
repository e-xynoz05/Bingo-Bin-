import cv2
from ultralytics import YOLO

# -------------------------
# LOAD MODELS
# -------------------------
model1 = YOLO("best.pt")        # main model
model2 = YOLO("bestfood.pt")    # fallback (food)

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture("http://10.130.49.37:8080/video")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("✅ Smart fallback system started")

while True:
    cap.grab()
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------------
    # MODEL 1 DETECTION
    # -------------------------
    results1 = model1.track(
        frame,
        conf=0.15,
        imgsz=320,
        persist=True,
        verbose=False
    )

    detected = False

    # check if model1 found anything
    if results1[0].boxes is not None and len(results1[0].boxes) > 0:
        annotated = results1[0].plot()
        detected = True

    # -------------------------
    # IF NO DETECTION → RUN MODEL 2
    # -------------------------
    if not detected:
        results2 = model2.track(
            frame,
            conf=0.15,
            imgsz=320,
            persist=True,
            verbose=False
        )

        if results2[0].boxes is not None and len(results2[0].boxes) > 0:
            annotated = results2[0].plot()
        else:
            annotated = frame  # nothing detected at all

    # -------------------------
    # DISPLAY
    # -------------------------
    cv2.imshow("Fallback YOLO System", annotated)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()