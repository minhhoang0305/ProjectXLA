import cv2
import numpy as np
import pickle
import threading
import os
from datetime import datetime
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import LabelEncoder
from tkinter import *
from PIL import Image, ImageTk

# ==============================
# Load data & model
# ==============================
facenet = FaceNet()
data = np.load('sample_data/faces_embeddings_done.npz', allow_pickle=True)

X = data["arr_0"].squeeze()
Y = data["arr_1"]

encoder = LabelEncoder()
encoder.fit(Y)

model = pickle.load(open('sample_data/svm_model.pkl', 'rb'))
cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

THRESHOLD = 0.45
last_capture_time = {}   # tránh chụp liên tục

# ==============================
# Global flags
# ==============================
running = False
cap = None


# ==============================
# Save captured face
# ==============================
def save_capture(frame, name):
    os.makedirs("captures", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    filename = f"captures/{name}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print("Saved:", filename)

    log_box.insert(END, f"{name} - {timestamp}\n")
    log_box.see(END)


# ==============================
# Main recognition loop
# ==============================
def start_recognition():
    global running, cap
    if running:
        return
        
    running = True
    cap = cv2.VideoCapture(0)
    
    thread = threading.Thread(target=process_camera)
    thread.daemon = True
    thread.start()


def stop_recognition():
    global running, cap
    running = False
    if cap:
        cap.release()
    video_label.config(image='')


def process_camera():
    global running, cap, last_capture_time

    while running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (160, 160))
            face_resized = np.expand_dims(face_resized, axis=0)

            embedding = facenet.embeddings(face_resized)[0]

            distances = cosine_distances([embedding], X)[0]
            min_dist = np.min(distances)

            if min_dist < THRESHOLD:
                pred = model.predict([embedding])
                label = encoder.inverse_transform(pred)[0]
            else:
                label = "Unknown"

            # ===========================
            # Capture image every 3 seconds
            # ===========================
            now = datetime.now().timestamp()

            if label != "Unknown":
                if label not in last_capture_time or now - last_capture_time[label] > 3:
                    save_capture(frame.copy(), label)
                    last_capture_time[label] = now

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 255), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Show frame
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)


# ==============================
# Tkinter GUI
# ==============================
root = Tk()
root.title("Face Recognition")
root.geometry("1000x650")

# Video preview
video_label = Label(root, bg="black")
video_label.pack(pady=20)

# Buttons
btn_frame = Frame(root)
btn_frame.pack()

start_btn = Button(btn_frame, text="Start", width=15, command=start_recognition)
start_btn.grid(row=0, column=0, padx=10)

stop_btn = Button(btn_frame, text="Stop", width=15, command=stop_recognition)
stop_btn.grid(row=0, column=1, padx=10)

# Log box
log_box = Listbox(root, width=60, height=10)
log_box.pack(pady=20)

root.mainloop()
