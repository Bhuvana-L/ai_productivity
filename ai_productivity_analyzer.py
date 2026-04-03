import cv2
import mediapipe as mp
import numpy as np
import time
from scipy.spatial import distance

print("Starting AI Productivity Analyzer...")

# -------------------- CAMERA SETUP --------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected. Trying camera index 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ No camera found. Check camera permissions.")
    exit()

print("✅ Camera detected.")

# -------------------- MEDIAPIPE SETUP --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# -------------------- VARIABLES --------------------
start_time = time.time()
focus_time = 0
distraction_time = 0
drowsy_time = 0

EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 15
COUNTER = 0

# -------------------- FUNCTION --------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame.")
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "No Face Detected"

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = []

        for lm in face_landmarks.landmark:
            x, y = int(lm.x * w), int(lm.y * h)
            landmarks.append((x, y))

        # Eye landmark indices
        left_eye = [landmarks[i] for i in [33, 160, 158, 133, 153, 144]]
        right_eye = [landmarks[i] for i in [362, 385, 387, 263, 373, 380]]

        leftEAR = eye_aspect_ratio(left_eye)
        rightEAR = eye_aspect_ratio(right_eye)
        ear = (leftEAR + rightEAR) / 2.0

        # Drowsiness Detection
        if ear < EYE_AR_THRESH:
            COUNTER += 1
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                status = "DROWSY 😴"
                drowsy_time += 1
        else:
            COUNTER = 0

        # Head Direction Detection
        nose = landmarks[1]
        left_face = landmarks[234]
        right_face = landmarks[454]

        center_x = (left_face[0] + right_face[0]) // 2

        if abs(nose[0] - center_x) < 25:
            if status != "DROWSY 😴":
                status = "Focused 😊"
                focus_time += 1
        else:
            status = "Looking Away 😐"
            distraction_time += 1
    else:
        distraction_time += 1

    # Display Status
    cv2.putText(frame, status, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("AI Productivity Analyzer", frame)

    # Press Q to Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------- SESSION SUMMARY --------------------
total_time = int(time.time() - start_time)

focus_score = 0
if total_time > 0:
    focus_score = (focus_time / total_time) * 100

print("\n========== SESSION SUMMARY ==========")
print(f"Total Time: {total_time} seconds")
print(f"Focus Time: {focus_time}")
print(f"Distraction Time: {distraction_time}")
print(f"Drowsy Time: {drowsy_time}")
print(f"Focus Score: {focus_score:.2f}%")
print("=====================================")

cap.release()
cv2.destroyAllWindows()