# 📦 Imports
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle
import tempfile
import base64
import os
import json
import random
import time

# 🎭 Lightweight Funny GIFs (Optimized for Web)
guru_gifs = [
    "https://media.giphy.com/media/3o6Zt481isNVuQI1l6/giphy.gif",
    "https://media.giphy.com/media/3o7aD2saalBwwftBIY/giphy.gif",
    "https://media.giphy.com/media/3o6ZtpxSZbQRRnwCKQ/giphy.gif",
    "https://media.giphy.com/media/l0MYt5jPR6QX5pnqM/giphy.gif",
    "https://media.giphy.com/media/xT9IgIc0lryrxvqVGM/giphy.gif"
]

# 🧠 Load Guru Memory
if os.path.exists("guru_memory.json"):
    with open("guru_memory.json", "r") as f:
        saved_answers = json.load(f)
else:
    saved_answers = {}

# 📚 Guru's Known Answers
dance_guru_answers = {
    "What is Kathak?": "Kathak is a classical dance from Northern India, known for storytelling through spins and expressive gestures.",
    "Tell me about Bharatanatyam": "Bharatanatyam is a temple dance from Tamil Nadu, blending mudras, facial expressions, and rhythmic footwork.",
    "What is Hip-Hop dance?": "Hip-Hop originated in the Bronx in the 1970s, featuring styles like popping, locking, and breaking.",
    "What is Ballet?": "Ballet is a classical dance form from Italy and France, known for pointe technique and graceful movements.",
    "What is Salsa?": "Salsa is a vibrant partner dance rooted in Cuban and Puerto Rican rhythms, popular worldwide.",
    "What is Contemporary dance?": "Contemporary dance blends ballet, jazz, and modern styles to express emotion and story.",
    "Which dance is best for fitness?": "Zumba, Hip-Hop, and Salsa are popular for fitness due to their high energy and cardio benefits.",
    "Which dance is oldest in India?": "Bharatanatyam is considered one of the oldest classical dance forms in India.",
    "What is the difference between Kathak and Bharatanatyam?": "Kathak focuses on storytelling through spins and gestures, while Bharatanatyam emphasizes temple rituals and expressive mudras.",
    "Can anyone learn classical dance?": "Yes! With dedication and practice, anyone can learn classical dance regardless of age or background.",
    "Hi": "Namaste! I am Dance Guru — your poetic companion in rhythm and movement.",
    "What's your name?": "I am Dance Guru — born from rhythm, raised by poetry.",
    "How are you?": "I’m flowing like a flawless pirouette — always in motion, always in sync.",
    "Who made you?": "I was summoned by a team so I can't tell you this — it's confidential. Ask something else or go.",
    "Where are you from?": "I come from the land of beats and stories — where every step tells a tale.",
    "Tell me a dance joke": "Why did the dancer cross the road? To get to the other *step*! 😄",
    "Do you dance?": "I don’t have feet, but my soul grooves with every question you ask."
}

# 🎯 Load trained model
with open("dance_model.pkl", "rb") as f:
    model = pickle.load(f)

# 🧍 MediaPipe setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False)
mp_drawing = mp.solutions.drawing_utils
# 🎬 Streamlit UI Setup
st.set_page_config(page_title="💃 Dance Form Detection App", layout="centered")
st.title("💃 Dance Form Detection App")
st.write("Upload a dance video to predict the dance style.")

uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])
landmark_data = None  # ✅ Define before usage

# 📹 Pose Extraction Function
def extract_landmarks(video_path):
    cap = cv2.VideoCapture(video_path)
    landmarks_list = []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 5 != 0:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        if results.pose_landmarks:
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks_list.append(landmarks)
    cap.release()
    return np.mean(landmarks_list, axis=0) if landmarks_list else None

# 🖼️ Image Utilities
def find_image_path(base_name):
    for ext in [".jpeg", ".jpg"]:
        path = f"images/{base_name}{ext}"
        if os.path.exists(path):
            return path
    return None

def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# 📥 Handle Uploaded Video
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        video_path = tmp_file.name

    st.video(uploaded_file)

    # 🎭 Loading Animation + Fun Fact
    gif_urls = guru_gifs  # Reuse optimized gifs
    facts = [
        "Did you know? Ballet dancers wear out 12–15 pairs of pointe shoes per month!",
        "Hip-Hop started in the Bronx in the 1970s as a form of protest.",
        "Kathak means 'storyteller' in Sanskrit.",
        "Salsa is danced in over 100 countries worldwide!",
        "Contemporary dance blends ballet, jazz, and modern styles.",
        "Bharatanatyam is one of the oldest classical dance forms in India."
    ]

    st.markdown("<h3 style='text-align:center;'>🕺💃🎶 Processing Your Moves 🎶💃🕺</h3>", unsafe_allow_html=True)
    st.markdown(f"""<div style="text-align:center;"><img src="{random.choice(gif_urls)}" width="300"></div>""", unsafe_allow_html=True)
    st.info(random.choice(facts))

    progress = st.progress(0)
    for i in range(100):
        time.sleep(0.015)
        progress.progress(i + 1)

    # 🎮 Game Animation + Pose Extraction
    with st.spinner("🎮 Syncing with your dance energy..."):
        st.markdown("""
        <iframe src="https://rounakchakraborty834-droid.github.io/dance-tap-game/index.html" width="850" height="550" style="border:none;" id="gameFrame"></iframe>
        <script>
          setTimeout(() => {
            const iframe = document.getElementById('gameFrame');
            if (iframe) iframe.style.display = 'none';
          }, 60000);
        </script>
        """, unsafe_allow_html=True)

        landmark_data = extract_landmarks(video_path)

# 🎯 Prediction Output
if landmark_data is not None:
    prediction = model.predict([landmark_data])[0]
    probabilities = model.predict_proba([landmark_data])[0]
    confidence = np.max(probabilities) * 100

    st.success("✅ Dance Detection Completed — Enjoy the game for 1 minute!")
    st.markdown(f"### 🎯 Predicted Dance Style: **{prediction}**")
    st.markdown(f"**📊 Confidence Score:** {confidence:.2f}%")

    with st.expander("🔍 See All Style Probabilities"):
        for style, prob in zip(model.classes_, probabilities):
            st.write(f"{style}: {prob*100:.2f}%")
# 🎨 Prediction-based info cards
def show_card(title, base_name, origin, moves, artists, music, fact, tutorial):
    image_path = find_image_path(base_name)
    if image_path:
        image_base64 = get_base64_image(image_path)
        st.markdown(f"""
        <div style="background-image: url('data:image/jpeg;base64,{image_base64}');
                    background-size: cover; padding: 20px; border-radius: 10px; position: relative;">
            <div style="background-color: rgba(255, 255, 255, 0.85); padding: 20px; border-radius: 10px;">
                <h2 style="color:#222222;">{title}</h2>
                <p><strong>Origin:</strong> {origin}</p>
                <p><strong>Typical Moves:</strong> {moves}</p>
                <p><strong>Famous Artists:</strong> {artists}</p>
                <p><strong>Music Style:</strong> {music}</p>
                <p><strong>Fun Fact:</strong> {fact}</p>
                <a href="{tutorial}" target="_blank"
                   style="background-color:#222222; padding:10px 20px; border-radius:5px; color:#ffffff; text-decoration:none;">
                   🎬 Watch Video
                </a>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning(f"⚠️ Background image not found for {title}")

# 🧠 Dance Guru Chatbot Section
st.markdown("## 🧠 Ask Dance Guru Anything")
st.markdown("Let the spirit of movement guide your questions. The Dance Guru awaits your curiosity...")

user_input = st.text_input("💬 Your question for Dance Guru:")

if user_input:
    question = user_input.strip().lower()  # ✅ Normalize input

    # ✅ Normalize keys in known answers
    normalized_answers = {k.lower(): v for k, v in dance_guru_answers.items()}
    normalized_saved = {k.lower(): v for k, v in saved_answers.items()}

    if question in normalized_answers:
        reply = normalized_answers[question]
        st.chat_message("user").markdown(user_input)

        with st.spinner("Guru is entering his trance..."):
            st.markdown("🧘‍♂️ Guru is meditating on your question... prepare for wisdom wrapped in rhythm.")
            gif_container = st.empty()
            for i in range(3):  # 3 gifs × 5 sec = 15 sec
                gif = random.choice(guru_gifs)
                gif_container.markdown(f"""<div style="text-align:center;"><img src="{gif}" width="300"></div>""", unsafe_allow_html=True)
                time.sleep(5)

        st.chat_message("assistant").markdown(reply)

    elif question in normalized_saved:
        reply = normalized_saved[question]["answer"]
        contributor = normalized_saved[question]["name"]
        st.chat_message("user").markdown(user_input)
        st.chat_message("assistant").markdown(f"{reply}\n\n_Answer by **{contributor}**_")

    else:
        st.chat_message("assistant").markdown("""
        🤨 Arre arre... kya puch diya!  
        🤹‍♂️ Main aise bachcho wale sawaal ka jawab nahi deta  
        🤐 ऐसे सवालों का जवाब देना मेरी शान के खिलाफ है  
        🧠 আমি এইরকম প্রশ্নের উত্তর দিই না, গুরুত্ব বুঝো!

        **Tab bhi, taki tumhara disrespect na ho — tum iska jawab do. Dekhta hoon tumhe kitna pata hai.**
        """)

        if "name_submitted" not in st.session_state:
            contributor_name = st.text_input("🪪 First, tell me your name:")
            if contributor_name:
                st.session_state.name_submitted = contributor_name
                st.rerun()

        elif "name_submitted" in st.session_state:
            user_answer = st.text_area("📝 Now teach Dance Guru the answer:")
            if st.button("💾 Save Answer"):
                saved_answers[question] = {
                    "answer": user_answer,
                    "name": st.session_state.name_submitted
                }
                with open("guru_memory.json", "w") as f:
                    json.dump(saved_answers, f)
                st.success(f"✅ Guru has learned your answer, {st.session_state.name_submitted}!")
                del st.session_state.name_submitted