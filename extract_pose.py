import cv2
import mediapipe as mp
import os
import numpy as np
import pickle

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def extract_landmarks(video_path):
    cap = cv2.VideoCapture(video_path)
    landmarks = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            frame_landmarks = []
            for lm in results.pose_landmarks.landmark:
                frame_landmarks.extend([lm.x, lm.y, lm.z])
            landmarks.append(frame_landmarks)

    cap.release()
    return np.array(landmarks)

# Build dataset
data = []
labels = []

base_path = "dataset"
for label in os.listdir(base_path):
    folder = os.path.join(base_path, label)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        if not file.endswith(".mp4"):
            continue
        video_path = os.path.join(folder, file)
        print(f"Processing {video_path}")
        landmarks = extract_landmarks(video_path)
        if landmarks.size > 0:
            data.append(landmarks.mean(axis=0))  # average pose
            labels.append(label)

# Save dataset
with open("dance_data.pkl", "wb") as f:
    pickle.dump((data, labels), f)

print("✅ Pose data saved to dance_data.pkl")