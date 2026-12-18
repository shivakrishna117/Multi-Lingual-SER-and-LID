"""
app_ML.py
=========
Week 6 - Streamlit Live Demo App.

Place this file in:  multi-lang/app_ML/app_ML.py

Run with:  streamlit run app_ML/app_ML.py

Pipeline:
  1. Record mic OR upload audio file
  2. Extract MFCC+features on-the-fly
  3. LID model → detect language (e.g. "Telugu 99%")
  4. SER ensemble → detect emotion + confidence bars
  5. Show waveform + results
"""

import os, sys, time
import numpy as np
import streamlit as st
from pathlib import Path
import tempfile

# ── Path setup ────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent   # multi-lang/
sys.path.insert(0, str(ROOT))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import librosa
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────
# CONFIG (must match extract_features_ML.py)
# ──────────────────────────────────────────────
SR          = 16_000
DURATION    = 3.0
N_MFCC      = 40
N_MELS      = 128
HOP_LENGTH  = 512
N_FFT       = 2048
MAX_FRAMES  = int(np.ceil(DURATION * SR / HOP_LENGTH))

FEAT_ROOT   = ROOT / "data_ML" / "features"
MODEL_ROOT  = ROOT / "models_ML"
SEEDS       = [42, 123, 7]

EMOTION_EMOJI = {
    "angry":   "😠",
    "happy":   "😊",
    "neutral": "😐",
    "sad":     "😢",
    "fearful": "😨",
}

LANG_FLAG = {
    "english": "🇬🇧",
    "german":  "🇩🇪",
    "hindi":   "🇮🇳",
    "telugu":  "🌟",
}


# ──────────────────────────────────────────────
# MODEL LOADING (cached — loads once)
# ──────────────────────────────────────────────

@st.cache_resource
def load_models():
    enc = np.load(str(FEAT_ROOT / "encoders_ML.npz"), allow_pickle=True)
    emotion_labels  = list(enc["emotions"])
    language_labels = list(enc["languages"])

    # LID
    lid = keras.models.load_model(
        str(MODEL_ROOT / "lid" / "best_lid_ML.h5"), compile=False)

    # SER ensemble
    ser_models = []
    for seed in SEEDS:
        p = MODEL_ROOT / "ser" / f"ser_seed{seed}_ML.h5"
        if p.exists():
            ser_models.append(keras.models.load_model(str(p), compile=False))
    if not ser_models:
        ser_models = [keras.models.load_model(
            str(MODEL_ROOT / "ser" / "best_ser_ML.h5"), compile=False)]

    return lid, ser_models, emotion_labels, language_labels


@st.cache_resource
def load_norm():
    mean = np.load(str(FEAT_ROOT / "norm_mean_ML.npy"))
    std  = np.load(str(FEAT_ROOT / "norm_std_ML.npy"))
    return mean, std


# ──────────────────────────────────────────────
# FEATURE EXTRACTION (same as extract_features_ML.py)
# ──────────────────────────────────────────────

def extract_features(y: np.ndarray) -> np.ndarray:
    mfcc   = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                   n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"),
                              fmax=librosa.note_to_hz("C7"),
                              sr=SR, hop_length=HOP_LENGTH)
    f0  = np.nan_to_num(f0, nan=0.0).reshape(1, -1)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)

    feat = np.vstack([mfcc, delta, delta2, mel_db, f0, rms]).T
    if feat.shape[0] < MAX_FRAMES:
        feat = np.pad(feat, ((0, MAX_FRAMES - feat.shape[0]), (0, 0)))
    else:
        feat = feat[:MAX_FRAMES]
    return feat.astype(np.float32)


def process_audio(audio_bytes: bytes) -> np.ndarray | None:
    """Load raw bytes, resample to 16kHz, fix length."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp = f.name
        y, _ = librosa.load(tmp, sr=SR, mono=True, duration=DURATION)
        os.unlink(tmp)
    except Exception as e:
        st.error(f"Could not load audio: {e}")
        return None

    target = int(SR * DURATION)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    if np.max(np.abs(y)) < 1e-6:
        st.warning("Audio is silent — please speak or upload a different file.")
        return None
    return y


def predict(y: np.ndarray, lid_model, ser_models,
            emotion_labels, language_labels, mean, std):
    feat   = extract_features(y)
    feat_n = np.squeeze((feat - mean) / std)  # squeeze out extra dims from norm broadcast
    X      = feat_n[np.newaxis]   # (1, 94, 250)

    # LID
    lid_probs = lid_model.predict(X, verbose=0)[0]
    lang_idx  = int(np.argmax(lid_probs))
    lang      = language_labels[lang_idx]
    lang_conf = float(lid_probs[lang_idx])

    # SER ensemble
    ser_probs_all = np.mean([m.predict(X, verbose=0)[0] for m in ser_models], axis=0)
    emo_idx       = int(np.argmax(ser_probs_all))
    emotion       = emotion_labels[emo_idx]
    emo_conf      = float(ser_probs_all[emo_idx])

    return {
        "language":      lang,
        "lang_conf":     lang_conf,
        "lang_probs":    {language_labels[i]: float(p) for i, p in enumerate(lid_probs)},
        "emotion":       emotion,
        "emo_conf":      emo_conf,
        "emo_probs":     {emotion_labels[i]: float(p) for i, p in enumerate(ser_probs_all)},
    }


# ──────────────────────────────────────────────
# WAVEFORM PLOT
# ──────────────────────────────────────────────

def plot_waveform(y: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 2))
    times = np.linspace(0, len(y) / SR, len(y))
    ax.plot(times, y, color="#4F8EF7", linewidth=0.6, alpha=0.9)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.set_title("Waveform"); ax.set_xlim([0, DURATION])
    ax.axhline(0, color="gray", linewidth=0.4, linestyle="--")
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────
# STREAMLIT UI
# ──────────────────────────────────────────────

def run_app():
    st.set_page_config(
        page_title="Multilingual SER",
        page_icon="🎙️",
        layout="wide"
    )

    # Header
    st.markdown("""
    <h1 style='text-align:center; color:#4F8EF7;'>
        🎙️ Multilingual Speech Emotion Recognition
    </h1>
    <p style='text-align:center; color:#aaa; font-size:16px;'>
        Auto-detects language → predicts emotion &nbsp;|&nbsp;
        Telugu · Hindi · German · English
    </p>
    <hr style='border:1px solid #333; margin-bottom:24px;'>
    """, unsafe_allow_html=True)

    # Load models
    with st.spinner("Loading models..."):
        try:
            lid, ser_models, emotion_labels, language_labels = load_models()
            mean, std = load_norm()
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            st.info("Make sure models are trained and paths are correct.")
            return

    st.success(f"✅ Models ready — SER ensemble ({len(ser_models)} models) + LID")

    # ── Input method ──────────────────────────────────────────────
    st.markdown("### 🎤 Input Audio")
    tab1, tab2 = st.tabs(["📁 Upload File", "🎙️ Record Microphone"])

    audio_bytes = None

    with tab1:
        uploaded = st.file_uploader(
            "Upload a WAV/MP3 file (2–5 seconds of speech)",
            type=["wav", "mp3", "flac", "ogg", "m4a"]
        )
        if uploaded:
            audio_bytes = uploaded.read()
            st.audio(uploaded, format="audio/wav")

    with tab2:
        st.info("🎙️ Click the microphone button below to record (3 seconds recommended)")
        mic = st.audio_input("Record audio")
        if mic:
            audio_bytes = mic.read()
            st.audio(mic)

    # ── Analyse ───────────────────────────────────────────────────
    if audio_bytes:
        if st.button("🔍 Analyse Emotion", type="primary", use_container_width=True):
            with st.spinner("Extracting features and running inference..."):
                y = process_audio(audio_bytes)
                if y is not None:
                    t0     = time.time()
                    result = predict(y, lid, ser_models, emotion_labels,
                                     language_labels, mean, std)
                    elapsed = time.time() - t0

            if y is not None:
                st.markdown("---")

                # ── Results columns ────────────────────────────────
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### 🌍 Detected Language")
                    lang  = result["language"]
                    flag  = LANG_FLAG.get(lang, "🌐")
                    conf  = result["lang_conf"]
                    st.markdown(f"""
                    <div style='background:#1E2D40; border-radius:12px;
                                padding:20px; text-align:center;'>
                        <div style='font-size:48px;'>{flag}</div>
                        <div style='font-size:28px; font-weight:bold;
                                    color:#4F8EF7; margin:8px 0;'>
                            {lang.upper()}
                        </div>
                        <div style='color:#aaa; font-size:16px;'>
                            Confidence: {conf*100:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("**Language probabilities:**")
                    for l, p in sorted(result["lang_probs"].items(),
                                       key=lambda x: -x[1]):
                        st.progress(float(p),
                                    text=f"{LANG_FLAG.get(l,'🌐')} {l.capitalize()}: {p*100:.1f}%")

                with col2:
                    st.markdown("#### 🎭 Detected Emotion")
                    emo   = result["emotion"]
                    emoji = EMOTION_EMOJI.get(emo, "🎭")
                    econf = result["emo_conf"]

                    # Colour by emotion
                    color_map = {
                        "angry": "#FF4B4B", "happy": "#FFD700",
                        "neutral": "#4F8EF7", "sad": "#6B8EFF",
                        "fearful": "#FF8C42"
                    }
                    color = color_map.get(emo, "#4F8EF7")

                    st.markdown(f"""
                    <div style='background:#1E2D40; border-radius:12px;
                                padding:20px; text-align:center;'>
                        <div style='font-size:48px;'>{emoji}</div>
                        <div style='font-size:28px; font-weight:bold;
                                    color:{color}; margin:8px 0;'>
                            {emo.upper()}
                        </div>
                        <div style='color:#aaa; font-size:16px;'>
                            Confidence: {econf*100:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("**Emotion probabilities:**")
                    for e, p in sorted(result["emo_probs"].items(),
                                       key=lambda x: -x[1]):
                        em = EMOTION_EMOJI.get(e, "")
                        st.progress(float(p),
                                    text=f"{em} {e.capitalize()}: {p*100:.1f}%")

                # ── Waveform ───────────────────────────────────────
                st.markdown("#### 🌊 Waveform")
                fig = plot_waveform(y)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                # ── Inference time ─────────────────────────────────
                st.caption(f"⚡ Inference time: {elapsed*1000:.0f}ms  |  "
                           f"Features: 250 (MFCC+Δ+Δ²+Mel+Pitch+RMS)  |  "
                           f"SER: MHA-CRNN-BiGRU ensemble ({len(ser_models)} models)")

    # ── Sidebar info ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ℹ️ About")
        st.markdown("""
        **Project:** Multilingual Speech Emotion Recognition

        **Languages:**
        - 🇬🇧 English (RAVDESS)
        - 🇩🇪 German (EmoDB)
        - 🇮🇳 Hindi (IESC)
        - 🌟 Telugu (Kaggle)

        **Emotions:**
        - 😠 Angry
        - 😊 Happy
        - 😐 Neutral
        - 😢 Sad

        **Models:**
        - SER: MHA + CRNN + BiGRU ensemble
        - LID: Lightweight CNN

        **Results:**
        - SER: 75.2% accuracy
        - LID: 99.4% accuracy
        """)

        st.markdown("### 📊 Model Performance")
        st.metric("SER Accuracy",  "75.2%", "+21.5% vs baseline")
        st.metric("SER UAR",       "74.5%")
        st.metric("LID Accuracy",  "99.4%")

        st.markdown("### 💡 Tips")
        st.markdown("""
        - Speak clearly for 2–4 seconds
        - Use a quiet environment
        - Exaggerate the emotion slightly
        - Works best with natural speech
        """)


if __name__ == "__main__":
    run_app()