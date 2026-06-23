import socket
import time
import requests
import cv2
import threading
from ultralytics import YOLO
from pyzbar.pyzbar import decode
from datetime import datetime
import pytz

# ---------------- CONFIG ----------------
ESP32_IP = "http://10.130.49.157"
FIREBASE_URL = "https://bingo-d16cc-default-rtdb.firebaseio.com"

HOST = "0.0.0.0"
PORT = 5000

# ---------------- MODELS ----------------
model1 = YOLO("best.pt")
model2 = YOLO("bestfood.pt")

# ---------------- CAMERAS ----------------
yolo_cap = cv2.VideoCapture("http://10.130.49.37:8080/video")
barcode_cap = cv2.VideoCapture("http://10.130.49.189:8080/video")

yolo_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
barcode_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

paused = False

# ---------------- GLOBAL (PER CYCLE ONLY) ----------------
user_id = None
best_label = None
best_conf = 0

# ---------------- TIME ----------------
def get_ist_time():
    ist = pytz.timezone('Asia/Kolkata')
    return datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S")

# ---------------- FRAME ----------------
def get_frame(cap):
    cap.grab()
    return cap.read()

# ---------------- LABEL ----------------
def map_label(label):
    label = label.lower()
    if "plastic" in label:
        return "plastic"
    elif "paper" in label:
        return "paper"
    elif "food" in label:
        return "food"
    else:
        return "otherwaste"

# ---------------- POINTS ----------------
def get_points(waste):
    return {"plastic": 5, "paper": 3, "food": 2}.get(waste, 1)

# ---------------- BARCODE ----------------
def read_barcode(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    codes = decode(gray)
    for c in codes:
        return c.data.decode("utf-8")
    return None

# ---------------- YOLO ----------------
def detect(frame):
    global best_label, best_conf

    r1 = model1(frame, conf=0.3, imgsz=320, verbose=False)
    if r1[0].boxes is not None:
        for b in r1[0].boxes:
            conf = float(b.conf[0])
            label = model1.names[int(b.cls[0])]
            if conf > best_conf:
                best_label, best_conf = label, conf

    if best_label is None:
        r2 = model2(frame, conf=0.25, imgsz=320, verbose=False)
        if r2[0].boxes is not None:
            for b in r2[0].boxes:
                conf = float(b.conf[0])
                label = model2.names[int(b.cls[0])]
                if conf > best_conf:
                    best_label, best_conf = label, conf

# ---------------- FIREBASE ----------------
def send_log(user, waste, points):
    url = FIREBASE_URL + "/logs.json"
    data = {
        "user": user,
        "waste": waste,
        "points": points,
        "time": get_ist_time()
    }
    try:
        res = requests.post(url, json=data)
        print("🔥 Firebase:", res.status_code)
    except:
        print("❌ Firebase error")

# ---------------- THREADS ----------------
def yolo_task():
    start = time.time()
    while time.time() - start < 4:
        ret, frame = get_frame(yolo_cap)
        if not ret:
            continue
        detect(frame)

def barcode_task():
    global user_id
    start = time.time()

    while time.time() - start < 10:

        # 🔥 clear old frames (CRITICAL FIX)
        for _ in range(5):
            barcode_cap.grab()

        ret, frame = barcode_cap.read()
        if not ret:
            continue

        uid = read_barcode(frame)

        # ✅ only set once (no overwrite)
        if uid and user_id is None:
            user_id = uid
            print("👤 User:", user_id)
            break

# ---------------- SERVER ----------------
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)

print("✅ Waiting for ESP32...")

while True:
    conn, addr = server.accept()
    data = conn.recv(1024).decode()

    if "START" in data and not paused:
        paused = True
        print("🔄 New Cycle Started")

        # 🔥 HARD RESET EVERY CYCLE (MOST IMPORTANT)
        user_id = None
        best_label = None
        best_conf = 0

        # start both instantly
        t1 = threading.Thread(target=barcode_task)
        t2 = threading.Thread(target=yolo_task)

        t1.start()
        t2.start()

        # wait YOLO → immediate disposal
        t2.join()

        if best_label:
            waste = map_label(best_label)
            points = get_points(waste)

            print("♻️ Waste:", waste)

            try:
                requests.get(f"{ESP32_IP}/detect?type={waste}", timeout=0.5)
            except:
                print("❌ ESP32 error")
        else:
            waste = "unknown"
            points = 0

        # wait barcode (max 15 sec total)
        t1.join()

        # save ONLY if scanned this cycle
        if user_id:
            send_log(user_id, waste, points)
        else:
            print("⚠️ No user scanned")

        # 🔥 FINAL RESET (NO MEMORY GUARANTEE)
        user_id = None
        best_label = None

    if "DONE" in data:
        print("✅ Cycle Complete → Ready Again")
        paused = False

    conn.close()