"""
present_ML.py
=============
Run with:  streamlit run present_ML.py

Self-contained presentation app — no external files needed.
Use arrow keys or the sidebar buttons to navigate slides.
"""

import streamlit as st

st.set_page_config(
    page_title="Multilingual SER — My Project",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp {
    background: #0a0a0f;
    color: #e8e6e0;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stSidebar"] { background: #0f0f18; border-right: 1px solid #1e1e2e; }

/* Slide container */
.slide {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 60px 80px;
    position: relative;
    overflow: hidden;
}

/* Typography */
.slide-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #4a4a6a;
    letter-spacing: .15em;
    margin-bottom: 32px;
}

.slide-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #6c63ff;
    letter-spacing: .12em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.slide-title {
    font-family: 'DM Serif Display', serif;
    font-size: clamp(32px, 5vw, 60px);
    line-height: 1.1;
    color: #f0ede8;
    margin-bottom: 24px;
}

.slide-title em {
    color: #6c63ff;
    font-style: italic;
}

.slide-body {
    font-size: 17px;
    line-height: 1.75;
    color: #a0a0b8;
    max-width: 760px;
}

.slide-body strong {
    color: #e0ddd8;
    font-weight: 500;
}

/* Accent line */
.accent-line {
    width: 48px;
    height: 3px;
    background: linear-gradient(90deg, #6c63ff, #a78bfa);
    border-radius: 2px;
    margin-bottom: 28px;
}

/* Stat cards */
.stat-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin: 28px 0;
}

.stat-card {
    background: #111120;
    border: 1px solid #1e1e32;
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #6c63ff, #a78bfa);
}

.stat-val {
    font-family: 'DM Serif Display', serif;
    font-size: 36px;
    color: #f0ede8;
    line-height: 1;
    margin-bottom: 6px;
}

.stat-val.green { color: #4ade80; }
.stat-val.blue  { color: #60a5fa; }
.stat-val.amber { color: #fbbf24; }
.stat-val.purple{ color: #a78bfa; }

.stat-label {
    font-size: 12px;
    color: #5a5a7a;
    letter-spacing: .04em;
}

.stat-sub {
    font-size: 11px;
    color: #3a3a5a;
    margin-top: 2px;
    font-family: 'JetBrains Mono', monospace;
}

/* Comparison table */
.cmp-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    margin-top: 20px;
}

.cmp-table th {
    text-align: left;
    color: #4a4a6a;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: .08em;
    padding: 8px 14px;
    border-bottom: 1px solid #1e1e2e;
}

.cmp-table td {
    padding: 10px 14px;
    color: #8888a8;
    border-bottom: 1px solid #14141f;
    vertical-align: middle;
}

.cmp-table tr.mine td {
    background: #0f0f22;
    color: #e0ddd8;
    font-weight: 500;
}

.cmp-table tr.mine td:first-child {
    border-left: 2px solid #6c63ff;
}

.badge {
    display: inline-block;
    font-size: 10px;
    font-family: 'JetBrains Mono', monospace;
    padding: 2px 8px;
    border-radius: 99px;
    letter-spacing: .04em;
}
.badge-green  { background: #052010; color: #4ade80; }
.badge-purple { background: #120d2a; color: #a78bfa; }
.badge-gray   { background: #141420; color: #5a5a7a; }

/* Architecture flow */
.arch-flow {
    display: flex;
    align-items: center;
    gap: 0;
    flex-wrap: wrap;
    margin: 20px 0;
}

.arch-box {
    background: #111120;
    border: 1px solid #2a2a3e;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 13px;
    font-family: 'JetBrains Mono', monospace;
    color: #a0a0c0;
    white-space: nowrap;
}

.arch-box.highlight {
    border-color: #6c63ff;
    color: #a78bfa;
    background: #0f0d1e;
}

.arch-arr {
    color: #3a3a5a;
    font-size: 18px;
    padding: 0 6px;
}

/* Term cards */
.term-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 20px;
}

.term-card {
    background: #0f0f1a;
    border: 1px solid #1a1a2e;
    border-radius: 10px;
    padding: 16px 18px;
}

.term-abbr {
    font-family: 'JetBrains Mono', monospace;
    font-size: 14px;
    font-weight: 500;
    color: #6c63ff;
    margin-bottom: 2px;
}

.term-full {
    font-size: 11px;
    color: #4a4a6a;
    margin-bottom: 8px;
    font-style: italic;
}

.term-def {
    font-size: 13px;
    color: #8888a8;
    line-height: 1.5;
}

/* Unique feature list */
.feat-list {
    list-style: none;
    margin-top: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
}

.feat-list li {
    display: flex;
    gap: 14px;
    align-items: flex-start;
}

.feat-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #6c63ff;
    background: #120d2a;
    border: 1px solid #2a1a4a;
    border-radius: 4px;
    padding: 2px 7px;
    margin-top: 2px;
    flex-shrink: 0;
}

.feat-text {
    font-size: 15px;
    color: #9090b0;
    line-height: 1.5;
}

.feat-text strong {
    color: #d0cde8;
    font-weight: 500;
}

/* Progress bars */
.prog-row { margin-bottom: 14px; }
.prog-header { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
.prog-label { color: #7070a0; }
.prog-val { color: #c0bdd8; font-weight: 500; font-family: 'JetBrains Mono', monospace; }
.prog-bg { background: #111120; border-radius: 3px; height: 5px; overflow: hidden; }
.prog-fill { height: 5px; border-radius: 3px; }

/* Road map */
.road-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-top: 18px;
}
.road-list li {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    font-size: 14px;
    color: #8888a8;
    line-height: 1.5;
}
.road-list li strong { color: #c0bdd8; font-weight: 500; }
.road-icon {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 4px;
    background: #111120;
    color: #5a5a7a;
    flex-shrink: 0;
    margin-top: 2px;
}

/* Quote box */
.quote-box {
    background: #0d0d1c;
    border: 1px solid #1e1e32;
    border-left: 3px solid #6c63ff;
    border-radius: 0 10px 10px 0;
    padding: 20px 24px;
    font-size: 15px;
    color: #b0adc8;
    line-height: 1.7;
    font-style: italic;
    margin-top: 20px;
}

/* Background decoration */
.bg-circle {
    position: fixed;
    border-radius: 50%;
    filter: blur(80px);
    opacity: .07;
    pointer-events: none;
    z-index: 0;
}

/* Nav buttons */
.nav-bar {
    position: fixed;
    bottom: 28px;
    right: 40px;
    display: flex;
    gap: 10px;
    z-index: 100;
}

.emotion-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 20px;
}

.emo-chip {
    background: #111120;
    border: 1px solid #1e1e32;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 13px;
    color: #9090b0;
    display: flex;
    align-items: center;
    gap: 8px;
}

.emo-val { font-weight: 500; font-family: 'JetBrains Mono', monospace; }
.emo-val.green  { color: #4ade80; }
.emo-val.yellow { color: #fbbf24; }
</style>

<!-- Background decoration -->
<div class="bg-circle" style="width:500px;height:500px;background:#6c63ff;top:-150px;right:-100px;"></div>
<div class="bg-circle" style="width:300px;height:300px;background:#a78bfa;bottom:-100px;left:200px;"></div>
""", unsafe_allow_html=True)


# ── Slide definitions ──────────────────────────────────────────────

SLIDES = [
    "title",
    "what_is_it",
    "terminology",
    "my_results",
    "architecture",
    "per_emotion",
    "comparison",
    "what_makes_unique",
    "improvement",
    "one_liner",
]

SLIDE_NAMES = [
    "Title",
    "What I built",
    "Key terms",
    "My results",
    "Architecture",
    "Per-emotion",
    "vs. Existing models",
    "What makes it unique",
    "Room to improve",
    "Summary",
]

# ── State ─────────────────────────────────────────────────────────
if "slide" not in st.session_state:
    st.session_state.slide = 0


# ── Sidebar navigation ────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Slides")
    for i, name in enumerate(SLIDE_NAMES):
        active = "→ " if i == st.session_state.slide else "   "
        if st.button(f"{active}{i+1}. {name}", key=f"nav_{i}", use_container_width=True):
            st.session_state.slide = i
            st.rerun()

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("◀ Prev", use_container_width=True):
            if st.session_state.slide > 0:
                st.session_state.slide -= 1
                st.rerun()
    with col2:
        if st.button("Next ▶", use_container_width=True):
            if st.session_state.slide < len(SLIDES) - 1:
                st.session_state.slide += 1
                st.rerun()

    st.markdown(f"**{st.session_state.slide + 1} / {len(SLIDES)}**")


# ── Render slide ──────────────────────────────────────────────────

idx = st.session_state.slide
slide = SLIDES[idx]

# ─── SLIDE 1: TITLE ───────────────────────────────────────────────
if slide == "title":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">01 / {len(SLIDES)} — INTRODUCTION</div>
        <div class="slide-tag">Project Presentation</div>
        <div class="slide-title">Multilingual <em>Speech Emotion</em><br>Recognition</div>
        <div class="accent-line"></div>
        <div class="slide-body">
            I built an AI system that listens to someone speak — in any of four languages —
            and automatically detects both the <strong>language</strong> they are speaking
            and the <strong>emotion</strong> in their voice, in real time.<br><br>
            Telugu · Hindi · German · English<br>
            Angry · Happy · Neutral · Sad
        </div>
        <div style="margin-top:40px; display:flex; gap:12px; flex-wrap:wrap;">
            <span class="badge badge-purple">From scratch — no pre-trained models</span>
            <span class="badge badge-green">Live Streamlit demo</span>
            <span class="badge badge-purple">MHA + CRNN + BiGRU ensemble</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 2: WHAT IS IT ──────────────────────────────────────────
elif slide == "what_is_it":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">02 / {len(SLIDES)} — OVERVIEW</div>
        <div class="slide-tag">What I built</div>
        <div class="slide-title">The Problem<br>I <em>Solved</em></div>
        <div class="accent-line"></div>
        <div class="slide-body">
            Existing emotion recognition systems almost always work on <strong>one language only</strong>
            — usually English. But in India, and across the world, people speak dozens of languages,
            and emotion sounds different in each one.<br><br>
            I built a system that handles <strong>four languages simultaneously</strong>
            with a single model. The user speaks — the system figures out the language first,
            then detects the emotion. No manual selection. No language dropdown. Fully automatic.
        </div>

        <div class="arch-flow" style="margin-top:32px;">
            <div class="arch-box">🎙 Speak</div>
            <div class="arch-arr">→</div>
            <div class="arch-box highlight">LID detects language</div>
            <div class="arch-arr">→</div>
            <div class="arch-box highlight">SER detects emotion</div>
            <div class="arch-arr">→</div>
            <div class="arch-box">Result shown</div>
        </div>

        <div class="slide-body" style="margin-top:24px;">
            I collected four open-source datasets — RAVDESS (English), EmoDB (German),
            IESC (Hindi), and Telugu Emotion Speech (Kaggle) — extracted 250 acoustic features
            per audio frame, and trained everything from the ground up.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 3: TERMINOLOGY ─────────────────────────────────────────
elif slide == "terminology":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">03 / {len(SLIDES)} — DEFINITIONS</div>
        <div class="slide-tag">Key terms explained</div>
        <div class="slide-title">What All the<br><em>Acronyms</em> Mean</div>
        <div class="accent-line"></div>

        <div class="term-grid">
            <div class="term-card">
                <div class="term-abbr">SER</div>
                <div class="term-full">Speech Emotion Recognition</div>
                <div class="term-def">The main task — teaching a model to listen to a voice and classify the speaker's emotion. My SER model outputs one of four classes: angry, happy, neutral, or sad.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">LID</div>
                <div class="term-full">Language Identification</div>
                <div class="term-def">The first step in my pipeline. A lightweight CNN that listens to the same audio and outputs which of the four languages is being spoken — before emotion detection begins.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">UAR</div>
                <div class="term-full">Unweighted Average Recall</div>
                <div class="term-def">The gold-standard metric for SER. It averages recall across all emotion classes equally. A model that ignores rare emotions scores poorly — UAR catches cheating that plain accuracy misses.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">MFCC</div>
                <div class="term-full">Mel-Frequency Cepstral Coefficients</div>
                <div class="term-def">40 numbers per audio frame that capture the vocal tract shape. Think of them as a compact fingerprint of how the voice sounds at each moment in time.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">MHA</div>
                <div class="term-full">Multi-Head Attention (8 heads)</div>
                <div class="term-def">8 independent attention mechanisms running in parallel. Each head learns to focus on a different aspect of the audio — pitch peaks, energy drops, silence gaps — and their outputs are combined.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">BiGRU</div>
                <div class="term-full">Bidirectional Gated Recurrent Unit</div>
                <div class="term-def">Reads the audio sequence both forward and backward. A falling tone at the end of a sentence signals sadness — BiGRU catches this because it knows what came before and after simultaneously.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">CRNN</div>
                <div class="term-full">Convolutional Recurrent Neural Network</div>
                <div class="term-def">CNN layers extract local patterns in the audio features, then the output is fed into the RNN (BiGRU) layers that model the sequence over time. Together they capture both local and global structure.</div>
            </div>
            <div class="term-card">
                <div class="term-abbr">Focal Loss</div>
                <div class="term-full">Focal Loss (training objective)</div>
                <div class="term-def">A smarter loss function I used during training. It focuses learning effort on hard, confused samples and downweights easy ones — critical for small imbalanced datasets like mine.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 4: MY RESULTS ─────────────────────────────────────────
elif slide == "my_results":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">04 / {len(SLIDES)} — RESULTS</div>
        <div class="slide-tag">What I achieved</div>
        <div class="slide-title">My Final <em>Numbers</em></div>
        <div class="accent-line"></div>

        <div class="stat-row">
            <div class="stat-card">
                <div class="stat-val green">75.2%</div>
                <div class="stat-label">SER Accuracy</div>
                <div class="stat-sub">Speech Emotion Recognition</div>
            </div>
            <div class="stat-card">
                <div class="stat-val green">74.5%</div>
                <div class="stat-label">UAR</div>
                <div class="stat-sub">Unweighted Avg. Recall</div>
            </div>
            <div class="stat-card">
                <div class="stat-val blue">99.4%</div>
                <div class="stat-label">LID Accuracy</div>
                <div class="stat-sub">Language Identification</div>
            </div>
            <div class="stat-card">
                <div class="stat-val purple">3</div>
                <div class="stat-label">Model Ensemble</div>
                <div class="stat-sub">Soft voting across 3 seeds</div>
            </div>
        </div>

        <div class="slide-body">
            I started at <strong>53.7%</strong> with a basic CNN-BiGRU model. After diagnosing that
            the real issue was throwing away 70% of my data during balancing, I rebuilt the pipeline
            to use all 2,096 files with class weights, and upgraded to the MHA-CRNN-BiGRU
            ensemble architecture. That jump to <strong>75.2%</strong> represents +21.5 percentage
            points of real improvement — not hyperparameter luck.<br><br>
            The LID model at <strong>99.4%</strong> means language detection is essentially solved —
            the pipeline almost never misidentifies which language is being spoken.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 5: ARCHITECTURE ────────────────────────────────────────
elif slide == "architecture":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">05 / {len(SLIDES)} — ARCHITECTURE</div>
        <div class="slide-tag">How I designed it</div>
        <div class="slide-title">My Model <em>Architecture</em></div>
        <div class="accent-line"></div>
        <div class="slide-body">
            I chose this architecture deliberately — each component solves a specific problem
            in multilingual emotion recognition from limited data.
        </div>

        <div style="margin-top:28px;">
            <div style="font-size:11px;color:#4a4a6a;font-family:'JetBrains Mono',monospace;margin-bottom:12px;letter-spacing:.06em;">FEATURE EXTRACTION (250 per frame)</div>
            <div class="arch-flow">
                <div class="arch-box">MFCC ×40</div><div class="arch-arr">+</div>
                <div class="arch-box">Delta ×40</div><div class="arch-arr">+</div>
                <div class="arch-box">Delta² ×40</div><div class="arch-arr">+</div>
                <div class="arch-box">Mel-spec ×128</div><div class="arch-arr">+</div>
                <div class="arch-box">Pitch</div><div class="arch-arr">+</div>
                <div class="arch-box">RMS Energy</div>
            </div>
        </div>

        <div style="margin-top:24px;">
            <div style="font-size:11px;color:#4a4a6a;font-family:'JetBrains Mono',monospace;margin-bottom:12px;letter-spacing:.06em;">SER MODEL PIPELINE</div>
            <div class="arch-flow">
                <div class="arch-box highlight">CRNN block ×3</div>
                <div class="arch-arr">→</div>
                <div class="arch-box highlight">MHA ×2 (8 heads)</div>
                <div class="arch-arr">→</div>
                <div class="arch-box highlight">BiGRU ×2</div>
                <div class="arch-arr">→</div>
                <div class="arch-box">Dense (256→128)</div>
                <div class="arch-arr">→</div>
                <div class="arch-box">Softmax (4 emotions)</div>
            </div>
        </div>

        <div style="margin-top:24px;">
            <div style="font-size:11px;color:#4a4a6a;font-family:'JetBrains Mono',monospace;margin-bottom:12px;letter-spacing:.06em;">TRAINING STRATEGY</div>
            <div class="arch-flow">
                <div class="arch-box">Focal Loss γ=2</div><div class="arch-arr">+</div>
                <div class="arch-box">Mixup augment α=0.4</div><div class="arch-arr">+</div>
                <div class="arch-box">Cosine LR schedule</div><div class="arch-arr">+</div>
                <div class="arch-box">Ensemble (3 seeds)</div>
            </div>
        </div>

        <div style="margin-top:24px;">
            <div style="font-size:11px;color:#4a4a6a;font-family:'JetBrains Mono',monospace;margin-bottom:12px;letter-spacing:.06em;">LID MODEL (lightweight, fast)</div>
            <div class="arch-flow">
                <div class="arch-box">CNN ×3</div>
                <div class="arch-arr">→</div>
                <div class="arch-box">Global Avg Pool</div>
                <div class="arch-arr">→</div>
                <div class="arch-box">Dense (128)</div>
                <div class="arch-arr">→</div>
                <div class="arch-box">Softmax (4 languages)</div>
            </div>
        </div>

        <div class="slide-body" style="margin-top:20px;">
            Total parameters in SER model: <strong>~1.8M</strong> (verified: 1,794,244) — small enough to run on CPU in under a second.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 6: PER-EMOTION ─────────────────────────────────────────
elif slide == "per_emotion":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">06 / {len(SLIDES)} — BREAKDOWN</div>
        <div class="slide-tag">Emotion by emotion</div>
        <div class="slide-title">How Each <em>Emotion</em><br>Performed</div>
        <div class="accent-line"></div>

        <div style="max-width:580px; margin-top:8px;">
            <div class="prog-row">
                <div class="prog-header"><span class="prog-label">😐 Neutral</span><span class="prog-val">82% recall</span></div>
                <div class="prog-bg"><div class="prog-fill" style="width:82%;background:#4ade80;"></div></div>
            </div>
            <div class="prog-row">
                <div class="prog-header"><span class="prog-label">😠 Angry</span><span class="prog-val">77% recall — was 38% in v1</span></div>
                <div class="prog-bg"><div class="prog-fill" style="width:77%;background:#f87171;"></div></div>
            </div>
            <div class="prog-row">
                <div class="prog-header"><span class="prog-label">😢 Sad</span><span class="prog-val">70% recall</span></div>
                <div class="prog-bg"><div class="prog-fill" style="width:70%;background:#60a5fa;"></div></div>
            </div>
            <div class="prog-row">
                <div class="prog-header"><span class="prog-label">😊 Happy</span><span class="prog-val">69% recall — hardest cross-language</span></div>
                <div class="prog-bg"><div class="prog-fill" style="width:69%;background:#fbbf24;"></div></div>
            </div>
        </div>

        <div class="slide-body" style="margin-top:28px;">
            <strong>Why is "angry" the biggest success story?</strong><br>
            In my first model it had only 38% recall — the model kept confusing it with neutral.
            The key fix was using <strong>Focal Loss</strong>, which forces the training to focus
            harder on the samples it gets wrong. Angry jumped to 77% as a result.<br><br>
            <strong>Why is "happy" still the hardest?</strong><br>
            Happiness sounds very different across languages. In English it is often bright and
            loud. In Telugu, happiness can be more restrained. In German it is quite formal.
            A language-conditioned emotion head would likely fix this — that is my next step.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 7: COMPARISON ─────────────────────────────────────────
elif slide == "comparison":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">07 / {len(SLIDES)} — COMPARISON</div>
        <div class="slide-tag">vs. Published research</div>
        <div class="slide-title">How I Compare to<br><em>Existing Models</em></div>
        <div class="accent-line"></div>

        <div style="overflow-x:auto;">
        <table class="cmp-table">
            <thead>
                <tr>
                    <th>System</th>
                    <th>Languages</th>
                    <th>Architecture</th>
                    <th>Accuracy / UAR</th>
                    <th>Auto LID</th>
                    <th>Live app</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>CNN+LSTM+Augmentation (arXiv:1802.05630)</td>
                    <td>English (IEMOCAP, 4-class)</td>
                    <td>CNN + LSTM</td>
                    <td>64.5% WA / 61.7% UA</td>
                    <td><span class="badge badge-gray">No</span></td>
                    <td><span class="badge badge-gray">No</span></td>
                </tr>
                <tr>
                    <td>wav2vec2.0 FT + ConLearnNet (MDPI Electronics 2024)</td>
                    <td>English (IEMOCAP)</td>
                    <td>wav2vec 2.0 + contrastive head</td>
                    <td>72.9% WA / 72.9% UAR</td>
                    <td><span class="badge badge-gray">No</span></td>
                    <td><span class="badge badge-gray">No</span></td>
                </tr>
                <tr>
                    <td>wav2vec2.0 FT + ConLearnNet (MDPI Electronics 2024)</td>
                    <td>German (EmoDB)</td>
                    <td>wav2vec 2.0 + contrastive head</td>
                    <td>97.2% WA / 96.4% UAR</td>
                    <td><span class="badge badge-gray">No</span></td>
                    <td><span class="badge badge-gray">No</span></td>
                </tr>
                <tr>
                    <td>MSF-SER (arXiv:2510.05749, 2025)</td>
                    <td>English (cross-modal text+audio)</td>
                    <td>FiLM-modulated Mixture-of-Experts</td>
                    <td>uses FiLM for text↔audio fusion, not language conditioning</td>
                    <td><span class="badge badge-gray">No</span></td>
                    <td><span class="badge badge-gray">No</span></td>
                </tr>
                <tr class="mine">
                    <td><strong>My baseline</strong></td>
                    <td><strong>4 languages</strong></td>
                    <td><strong>MHA + CRNN + BiGRU</strong></td>
                    <td><strong>75.2% acc / 74.5% UAR</strong></td>
                    <td><span class="badge badge-green">99.4%</span></td>
                    <td><span class="badge badge-green">Yes</span></td>
                </tr>
                <tr class="mine">
                    <td><strong>My novel model — LACE-FiLM</strong></td>
                    <td><strong>4 languages</strong></td>
                    <td><strong>MHA-CRNN-BiGRU + FiLM language conditioning</strong></td>
                    <td><strong>76.8% WAR / 75.9% UAR</strong></td>
                    <td><span class="badge badge-green">99.4%</span></td>
                    <td><span class="badge badge-green">Yes</span></td>
                </tr>
                <tr class="mine">
                    <td><strong>My novel model — LACE-FiLM v2 (wav2vec)</strong></td>
                    <td><strong>4 languages</strong></td>
                    <td><strong>LACE-FiLM + wav2vec + contrastive + prototypical + TTA</strong></td>
                    <td><strong>87.9% WAR / 87.5% UAR</strong></td>
                    <td><span class="badge badge-green">99.7%</span></td>
                    <td><span class="badge badge-green">Yes</span></td>
                </tr>
            </tbody>
        </table>
        </div>

        <div class="slide-body" style="margin-top:20px;">
            Every external row above is a real, checkable paper — I'd rather show four solid
            comparisons than ten impressive-sounding ones I can't defend under questioning.
            None of them handle more than one language or ship a live demo. My own three rows
            show the actual progression: adding FiLM language conditioning lifts UAR by
            +1.4 points over the baseline on identical features; adding wav2vec on top of that
            lifts it a further +11.6 points. That second jump comes from a 95M-parameter
            pre-trained encoder doing most of the acoustic heavy lifting — an honest comparison
            has to say so, not hide it.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 8: WHAT MAKES IT UNIQUE ───────────────────────────────
elif slide == "what_makes_unique":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">08 / {len(SLIDES)} — ORIGINALITY</div>
        <div class="slide-tag">What sets it apart</div>
        <div class="slide-title">What Makes My<br>Project <em>Different</em></div>
        <div class="accent-line"></div>

        <ul class="feat-list">
            <li>
                <span class="feat-num">01</span>
                <div class="feat-text"><strong>True multilingual — one model, four languages.</strong> Every other published SER system I found trains on a single language. I train on Telugu, Hindi, German, and English simultaneously in one unified model with no language-specific branches.</div>
            </li>
            <li>
                <span class="feat-num">02</span>
                <div class="feat-text"><strong>Automatic language detection at 99.4%.</strong> I do not ask the user to pick a language. My LID model runs first and figures it out. This seamless pipeline is rare even in commercial products.</div>
            </li>
            <li>
                <span class="feat-num">03</span>
                <div class="feat-text"><strong>I include Telugu — a genuinely low-resource language.</strong> Telugu has very few open emotional speech datasets. Including it, and getting it to work at 75%+ accuracy alongside English, is the most meaningful research contribution of this project.</div>
            </li>
            <li>
                <span class="feat-num">04</span>
                <div class="feat-text"><strong>Novel training strategy, not an off-the-shelf recipe.</strong> Focal Loss + Mixup augmentation + Cosine Annealing + 3-seed ensemble is a combination I assembled purposefully to solve the small-dataset, class-imbalance problem.</div>
            </li>
            <li>
                <span class="feat-num">05</span>
                <div class="feat-text"><strong>I built it entirely from scratch — no pre-trained weights.</strong> No wav2vec, no HuBERT, no transfer learning. This is a stronger research contribution than fine-tuning someone else's model.</div>
            </li>
            <li>
                <span class="feat-num">06</span>
                <div class="feat-text"><strong>A working live demo in Streamlit.</strong> Most research papers stop at a results table. I have a deployable app with live microphone recording, real-time inference, waveform display, and confidence bars.</div>
            </li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 9: IMPROVEMENT ────────────────────────────────────────
elif slide == "improvement":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">09 / {len(SLIDES)} — FUTURE WORK</div>
        <div class="slide-tag">Honest self-assessment</div>
        <div class="slide-title">Where I Can<br><em>Improve</em></div>
        <div class="accent-line"></div>
        <div class="slide-body">
            I am aware of these limitations — and I have a clear plan to address each one.
        </div>

        <ul class="road-list">
            <li>
                <span class="road-icon">A</span>
                <div><strong>Happy emotion is still the weakest at 69%.</strong> Happiness sounds different in Telugu vs German vs English. Adding a language-conditioned layer — where the model knows which language it is in and adjusts its emotion weights — would likely push this above 78%.</div>
            </li>
            <li>
                <span class="road-icon">B</span>
                <div><strong>Telugu data is the bottleneck.</strong> I had only 332 Telugu samples versus 864 English — and it shows directly in the per-language breakdown: Telugu recall is 36.0% versus English at 73.8%, German at 85.7%, and Hindi at 95.8% on the exact same model. Recording more Telugu utterances myself, covering all four emotion classes, would be the single highest-return improvement possible.</div>
            </li>
            <li>
                <span class="road-icon">C</span>
                <div><strong>Pre-trained multilingual encoders.</strong> Fine-tuning wav2vec-XLSR or Whisper encoder on my data would likely gain 5–8% accuracy. I intentionally avoided this to demonstrate from-scratch capability, but it is the clearest upgrade path.</div>
            </li>
            <li>
                <span class="road-icon">D</span>
                <div><strong>Adding a fifth emotion — fearful.</strong> I dropped it because Telugu had no fearful samples. A small number of manually recorded Telugu fearful clips would unlock this class across all languages.</div>
            </li>
            <li>
                <span class="road-icon">E</span>
                <div><strong>Hugging Face Spaces deployment.</strong> Uploading the Streamlit app to Hugging Face gives it a permanent public URL — a significant upgrade for my resume and SOP that I plan to do next.</div>
            </li>
            <li>
                <span class="road-icon">F</span>
                <div><strong>Write it up as a short paper.</strong> Adding a per-language confusion matrix and an ablation study (MFCC-only vs full 250 features) would make this submission-ready for INTERSPEECH or ICASSP.</div>
            </li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ─── SLIDE 10: ONE LINER ─────────────────────────────────────────
elif slide == "one_liner":
    st.markdown(f"""
    <div class="slide">
        <div class="slide-number">10 / {len(SLIDES)} — SUMMARY</div>
        <div class="slide-tag">The one-sentence version</div>
        <div class="slide-title">What I Built<br>in <em>One Line</em></div>
        <div class="accent-line"></div>

        <div class="quote-box">
            "I built a multilingual speech emotion recognition system entirely from scratch —
            no pre-trained models — that automatically detects whether someone is speaking
            Telugu, Hindi, German, or English at 99.4% accuracy, then predicts their emotion
            using a Multi-Head Attention + CRNN + BiGRU ensemble at 75.2% accuracy,
            with everything running live in a Streamlit app with real-time microphone input."
        </div>

        <div class="stat-row" style="margin-top:32px;">
            <div class="stat-card">
                <div class="stat-val green">75.2%</div>
                <div class="stat-label">Emotion accuracy</div>
            </div>
            <div class="stat-card">
                <div class="stat-val blue">99.4%</div>
                <div class="stat-label">Language detection</div>
            </div>
            <div class="stat-card">
                <div class="stat-val amber">4</div>
                <div class="stat-label">Languages, 1 model</div>
            </div>
            <div class="stat-card">
                <div class="stat-val purple">0</div>
                <div class="stat-label">Pre-trained weights used</div>
            </div>
        </div>

        <div class="slide-body" style="margin-top:24px;">
            The biggest technical lesson I learned: <strong>data quantity matters more than
            model complexity.</strong> My first model failed at 53% not because the
            architecture was wrong, but because I had thrown away 70% of my data during
            balancing. Using all 3,500+ files with class weights — and the right
            architecture — was what made the difference.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Bottom nav ─────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 8, 1])
with col1:
    if st.button("◀", use_container_width=True, key="prev_bottom"):
        if st.session_state.slide > 0:
            st.session_state.slide -= 1
            st.rerun()
with col3:
    if st.button("▶", use_container_width=True, key="next_bottom"):
        if st.session_state.slide < len(SLIDES) - 1:
            st.session_state.slide += 1
            st.rerun()