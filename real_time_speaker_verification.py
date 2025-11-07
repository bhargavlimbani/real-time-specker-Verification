# ==========================================
# 🔊 REAL-TIME SPEAKER VERIFICATION DEMO
# ==========================================

!pip install librosa scikit-learn soundfile matplotlib --quiet

import os
import numpy as np
import pickle
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from google.colab import files

# ---------------- CONFIG ----------------
SR = 16000
N_MFCC = 13
PER_FRAME_THRESHOLD = -25  # Lower = stricter, Higher = looser

# ---------------- FEATURE EXTRACTION ----------------
def extract_mfcc(y, sr=SR):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.vstack((mfcc, delta, delta2)).T
    return features

# ---------------- LOAD AUDIO ----------------
def load_audio(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    y, _ = librosa.load(file_path, sr=SR)
    print(f"📁 Loaded: {os.path.basename(file_path)} ({len(y)/SR:.2f}s)")
    return y

# ---------------- VISUALIZATION ----------------
def visualize_audio(y, sr, title="Audio Visualization"):
    plt.figure(figsize=(12, 3))
    librosa.display.waveshow(y, sr=sr)
    plt.title(f"Waveform - {title}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.show()

    plt.figure(figsize=(12, 3))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
    plt.title(f"Spectrogram - {title}")
    plt.colorbar(format='%+2.0f dB')
    plt.show()

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    plt.figure(figsize=(10, 3))
    librosa.display.specshow(mfccs, x_axis='time', sr=sr)
    plt.colorbar()
    plt.title(f"MFCCs - {title}")
    plt.xlabel("Time")
    plt.ylabel("MFCC Coefficients")
    plt.show()

# ---------------- UPLOAD MULTIPLE FILES ----------------
def upload_files(prompt):
    print(prompt)
    uploaded = files.upload()
    file_paths = ["/content/" + f for f in uploaded.keys()]
    print("\n✅ Uploaded files:")
    for f in file_paths:
        print(f)
    return file_paths

# ---------------- ENROLL SPEAKER ----------------
def enroll_speaker(speaker_id, file_paths):
    print(f"\n=== Enrolling Speaker: {speaker_id} ===")
    all_features = []

    for fp in file_paths:
        y = load_audio(fp)
        visualize_audio(y, SR, title=f"Enrollment - {os.path.basename(fp)}")
        feats = extract_mfcc(y)
        all_features.append(feats)

    feats = np.vstack(all_features)
    n_samples = len(feats)

    # Auto-adjust mixture components
    n_comp = min(8, max(2, n_samples // 50))
    print(f"🧩 Training GMM with {n_comp} components ({n_samples} samples)")

    gmm = GaussianMixture(
        n_components=n_comp,
        covariance_type='diag',
        max_iter=300,
        random_state=42,
        reg_covar=1e-3
    )
    gmm.fit(feats)

    os.makedirs("speaker_models", exist_ok=True)
    model_path = f"speaker_models/{speaker_id}_gmm.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(gmm, f)

    print(f"✅ Enrollment complete. Model saved: {model_path}\n")

# ---------------- VERIFY SPEAKER ----------------
def verify_speaker(speaker_id, file_path, threshold=PER_FRAME_THRESHOLD):
    model_path = f"speaker_models/{speaker_id}_gmm.pkl"
    if not os.path.exists(model_path):
        print(f"❌ Model for '{speaker_id}' not found! Enroll first.")
        return

    with open(model_path, "rb") as f:
        gmm = pickle.load(f)

    y = load_audio(file_path)
    visualize_audio(y, SR, title=f"Verification - {os.path.basename(file_path)}")
    feats = extract_mfcc(y)

    log_likelihood = gmm.score(feats)
    score = log_likelihood / len(feats)
    print(f"\n📊 Verification score (per frame): {score:.2f}")

    if score > threshold:
        print("✅ ACCESS GRANTED — Voice matches!\n")
    else:
        print("🚫 ACCESS DENIED — Voice does NOT match.\n")

# ---------------- MAIN DEMO ----------------
speaker_id = "bhargav"  # Change to your name or ID

# Step 1: Upload multiple enrollment voice files
enroll_files = upload_files("📤 Upload 5–6 ENROLLMENT voice clips (.wav/.mp3):")
enroll_speaker(speaker_id, enroll_files)

# Step 2: Upload multiple verification files
verify_files = upload_files("📤 Upload multiple VERIFICATION voice clips (.wav/.mp3):")

# Step 3: Test each verification file one by one
for vf in verify_files:
    verify_speaker(speaker_id, vf)
