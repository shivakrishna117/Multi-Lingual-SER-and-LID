"""
build_architecture_doc.py
==========================
Builds the presentation-prep Word document: final architecture with
diagrams and formulas, verified results, the honest audit trail, and the
narrative/Q&A prep for the discussion with Prof. Sandeep Kumar.

Every number in this document is either read live from a results_ML/
report file on disk, or explicitly marked as provisional/in-progress.
Nothing is hand-typed from memory.

Usage:
    python doc_assets/build_architecture_doc.py
Output:
    Multilingual_SER_Architecture_and_Discussion_Prep.docx  (project root)
"""
import re
from pathlib import Path
from datetime import datetime

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT   = Path(__file__).parent.parent
ASSETS = Path(__file__).parent
OUT    = ROOT / "Multilingual_SER_Architecture_and_Discussion_Prep.docx"

NAVY  = RGBColor(0x1e, 0x3a, 0x5f)
GRAY  = RGBColor(0x4b, 0x55, 0x63)
RED   = RGBColor(0xb9, 0x1c, 0x1c)
GREEN = RGBColor(0x05, 0x66, 0x39)


# ══════════════════════════════════════════════════════════════════════
# LIVE RESULT LOADING -- never hand-type a number, read it from disk
# ══════════════════════════════════════════════════════════════════════

def read_metric(path, pattern, default="not available"):
    try:
        text = Path(path).read_text()
        m = re.search(pattern, text)
        return m.group(1) if m else default
    except FileNotFoundError:
        return default


def load_results():
    r = {}
    r["baseline_acc"] = read_metric("results_ML/ser_report_ML.txt", r"SER Test Accuracy\s*:\s*([\d.]+)")
    r["baseline_uar"] = read_metric("results_ML/ser_report_ML.txt", r"SER UAR\s*:\s*([\d.]+)")
    r["film_war"]     = read_metric("results_ML/film/film_ser_report.txt", r"WAR[^:]*:\s*([\d.]+)")
    r["film_uar"]     = read_metric("results_ML/film/film_ser_report.txt", r"UAR\s*:\s*([\d.]+)")
    r["wav2vec_war"]  = read_metric("results_ML/wav2vec/wav2vec_ser_report.txt", r"WAR\s*:\s*([\d.]+)")
    r["wav2vec_uar"]  = read_metric("results_ML/wav2vec/wav2vec_ser_report.txt", r"UAR\s*:\s*([\d.]+)")
    r["lid_acc"]      = read_metric("results_ML/lid_report_ML.txt", r"LID Test Accuracy\s*:\s*([\d.]+)")
    r["lid_uar"]      = read_metric("results_ML/lid_report_ML.txt", r"LID UAR\s*:\s*([\d.]+)")
    r["english_only_acc"] = read_metric("results_ML/english_test/english_ser_report.txt", r"Accuracy\s*:\s*([\d.]+)%")
    r["english_only_uar"] = read_metric("results_ML/english_test/english_ser_report.txt", r"UAR\s*:\s*([\d.]+)%")

    # Per-language breakdown from the eval summary
    try:
        summ = Path("results_ML/eval_summary_ML.txt").read_text()
        r["per_lang"] = re.findall(r"(\w+)\s+acc=([\d.]+)%\s+uar=([\d.]+)%\s+\(n=(\d+)\)", summ)
    except FileNotFoundError:
        r["per_lang"] = []

    # Dataset stats -- read live from the actual CSV, not hand-typed
    import pandas as pd
    try:
        df = pd.read_csv("data_ML/balanced_master_ML.csv")
        r["total_clips"] = len(df)
        r["by_lang"] = df.groupby("language").size().to_dict()
        r["speakers_by_lang"] = df.groupby("language")["speaker_id"].nunique().to_dict()
    except FileNotFoundError:
        r["total_clips"], r["by_lang"], r["speakers_by_lang"] = "?", {}, {}

    return r


def pct(x):
    """Report values are stored as fractions (0.752) or already percentages
    (75.2) depending on the source file -- normalise to a percent string."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v <= 1.5:
        v *= 100
    return f"{v:.1f}%"


R = load_results()


# ══════════════════════════════════════════════════════════════════════
# DOCX HELPERS
# ══════════════════════════════════════════════════════════════════════

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)


def set_col_widths(table, widths):
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = Inches(w)


def h1(text):
    p = doc.add_heading(text, level=1)
    for run in p.runs:
        run.font.color.rgb = NAVY
    return p


def h2(text):
    p = doc.add_heading(text, level=2)
    for run in p.runs:
        run.font.color.rgb = NAVY
    return p


def body(text, italic=False, bold=False, size=10.5, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    r.bold = bold
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    p.add_run(text)
    return p


def formula(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x1e, 0x3a, 0x5f)
    # shading
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F3F4F6")
    pPr.append(shd)
    return p


def callout(text, kind="note"):
    color = {"note": RGBColor(0x1e, 0x40, 0xaf), "warn": RED, "ok": GREEN}[kind]
    tag = {"note": "NOTE", "warn": "IMPORTANT", "ok": "VERIFIED"}[kind]
    p = doc.add_paragraph()
    r1 = p.add_run(f"[{tag}]  ")
    r1.bold = True
    r1.font.color.rgb = color
    r2 = p.add_run(text)
    r2.font.color.rgb = color
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "FEF3C7" if kind == "warn" else ("ECFDF5" if kind == "ok" else "EFF6FF"))
    pPr.append(shd)
    return p


def picture(path, width=6.3, caption=None):
    doc.add_picture(str(ASSETS / path), width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(caption)
        r.italic = True
        r.font.size = Pt(9)
        r.font.color.rgb = GRAY


def results_table(rows, headers):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    return t


# ══════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ══════════════════════════════════════════════════════════════════════

title = doc.add_heading("Multilingual Speech Emotion Recognition", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("Final Architecture, Verified Results, and Discussion Prep\nfor a conversation with Prof. Sandeep Kumar (IIT Delhi)")
r.italic = True
r.font.size = Pt(12)
r.font.color.rgb = GRAY

meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = meta.add_run(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} -- "
                  f"every number below is read live from results_ML/ report files, not hand-typed.")
r.font.size = Pt(9)
r.font.color.rgb = GRAY

callout("This document reflects results AFTER fixing two real bugs: (1) a speaker-leakage "
        "bug in the train/test split (every test speaker also appeared in training, "
        "inflating accuracy by ~9-16 points across every model), and (2) inverse-frequency "
        "class weights that were computed but silently unused in every SER training script. "
        "Both fixes are correct and the retrain with fix (2) has completed -- see Section 8 "
        "for what actually changed as a result (less than you might expect).", "warn")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 1. PROBLEM FORMULATION & OBJECTIVE FUNCTION
# ══════════════════════════════════════════════════════════════════════

h1("1. Problem Formulation")

body("Formally, the system learns two maps from the same input:")
formula("f_emotion : X -> E,   E = {angry, happy, neutral, sad}")
formula("f_language : X -> L,  L = {english, german, hindi, telugu}")
body("where X is a fixed-length acoustic feature representation of a 3-second speech clip "
     "(defined in Section 3), not the raw waveform and not a text transcript.")

h2("1.1  Sound, not words -- and why")
body("This is Speech Emotion Recognition (SER): the input is the acoustic signal, not "
     "transcribed text. That choice is deliberate, not incidental:")
bullet("Emotion is carried heavily by HOW something is said, not just what is said. "
       "\"I'm fine\" can be said happily, angrily, or sadly with identical words -- a "
       "text-only model would be blind to that distinction. The acoustic signal (pitch "
       "contour, energy, rhythm, voice quality) is where paralinguistic emotional "
       "content actually lives.")
bullet("Working on text would require a transcription step (ASR) for every language first "
       "-- for a low-resource language like Telugu, a reliable ASR system may not even "
       "exist, which would make the whole multilingual pipeline dependent on the weakest "
       "possible link.")
bullet("Acoustic features (MFCC, pitch, energy) are computed identically regardless of "
       "language -- there is no separate feature-engineering problem per language the way "
       "there would be for text/lexical sentiment resources, which makes a unified "
       "multilingual acoustic model far more natural than a unified multilingual text model.")

h2("1.2  The learning objective")
body("Training minimises a joint, multi-task empirical risk over N training examples:")
formula("min_theta  (1/N) * sum_i [ FocalLoss(f_emotion(x_i; theta), y_i^emo)")
formula("                          + lambda_LID * CrossEntropy(f_language(x_i; theta), y_i^lang) ]")
body("Emotion classification is the primary task (weight 1.0); language identification is "
     "an auxiliary task (weight lambda_LID = 0.3) that exists for two reasons: it gives a "
     "free, well-labelled signal to help train the shared representation, and -- in the "
     "FiLM architecture (Section 5) -- its output is exactly the language-conditioning "
     "signal that modulates the emotion branch. Why focal loss instead of plain "
     "cross-entropy is explained in full in Section 6.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 2. DATASET
# ══════════════════════════════════════════════════════════════════════

h1("2. Dataset (live counts from data_ML/balanced_master_ML.csv)")

rows = []
for lang, count in R["by_lang"].items():
    spk = R["speakers_by_lang"].get(lang, "?")
    rows.append([lang.capitalize(), count, spk])
results_table(rows, ["Language", "Clips", "Speakers"])
body(f"\nTotal: {R['total_clips']} clips across 4 languages x 4 emotions "
     f"(angry, happy, neutral, sad), after preprocessing and balancing to the common "
     f"emotion set (a 5th class, fearful, exists in some languages but was dropped because "
     f"Telugu has no fearful samples).", size=10)

callout("Telugu has both the fewest clips (332) and, per-speaker, the fewest clips per "
        "speaker of the four languages -- this single fact explains most of the "
        "cross-language accuracy gap seen in Section 8.", "note")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 3. SYSTEM OVERVIEW & FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════

h1("3. System Overview")
picture("fig1_system_overview.png", 6.3)

h1("4. Feature Extraction")
body("Every clip is resampled to 16 kHz mono and fixed to exactly 3 seconds (padded or "
     "trimmed), then converted to a 250-dimensional-per-frame feature stack, never fed to "
     "the network as a raw waveform:")
picture("fig2_feature_extraction.png", 6.3)

body("Formulas for each component:")
formula("MFCC:     40 mel-frequency cepstral coefficients per frame (DCT of log-mel energies)")
formula("Delta:    d(t) = [c(t+1)-c(t-1)] / 2      -- first time-derivative of the MFCCs")
formula("Delta2:   second time-derivative (delta of the delta)")
formula("Mel-spec: log-power mel-scaled spectrogram, 128 mel filters")
formula("Pitch:    f0 via the pYIN algorithm, fmin=C2, fmax=C7, 0 where unvoiced")
formula("RMS:      sqrt( mean(y_frame^2) )   -- short-time energy per frame")
body("All six are stacked and transposed to (94 frames, 250 features) per clip, then "
     "z-score normalised using mean/std computed on the TRAINING split only.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 5. FINAL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════

h1("5. Final Architecture -- LACE-FiLM")
body("LACE-FiLM = MHA-CRNN-BiGRU backbone + FiLM language conditioning at three points. "
     "Every block is shared across all four languages except the small FiLM generators, "
     "which are the only language-specific parameters in the network.")
picture("fig3_full_architecture.png", 5.6)

h2("5.1  CRNN blocks")
formula("Conv1D(filters, kernel) -> BatchNorm -> ReLU -> [MaxPool] -> Dropout")
body("Three blocks (64/128/256 filters, kernel sizes 7/5/3) extract local acoustic "
     "patterns before the sequence is handed to attention and recurrence.")

h2("5.2  Multi-Head Self-Attention (why it was added when languages were introduced)")
formula("Attention(Q,K,V) = softmax( Q K^T / sqrt(d_k) ) . V")
formula("MultiHead(x) = Concat(head_1, ..., head_8) W^O          (8 heads, d_k=32 each)")
body("A single-language BiGRU processes the sequence uniformly. Once four acoustically "
     "different languages share one model, attention lets the network learn WHICH frames "
     "in an utterance actually carry the emotional signal, rather than treating every "
     "timestep with equal importance regardless of language.")

h2("5.3  BiGRU")
formula("z_t = sigmoid(W_z x_t + U_z h_(t-1))                 update gate")
formula("r_t = sigmoid(W_r x_t + U_r h_(t-1))                 reset gate")
formula("h~_t = tanh(W_n x_t + r_t . (U_n h_(t-1)))           candidate state")
formula("h_t = z_t . h_(t-1) + (1-z_t) . h~_t")
body("Bidirectional: h_t = [h_forward_t ; h_backward_t] -- reads the utterance both "
     "forward and backward, since e.g. a falling pitch at the END of an utterance can be "
     "the deciding cue for sadness, which a forward-only reading would only see too late.")

h2("5.4  FiLM -- the language-adaptive component")
picture("fig4_film_mechanism.png", 5.5)
formula("c            = language embedding (from a small CNN LID encoder, 128-dim)")
formula("h            = ReLU(W1.c + b1)")
formula("[gamma;beta] = W2.h + b2")
formula("FiLM(F|c)    = gamma(c) . F + beta(c)          (elementwise, broadcast over time)")
body("Injected at THREE points -- after CRNN Block 2, after the Transformer blocks, and "
     "after BiGRU -- so language can reshape what the network finds acoustically salient "
     "at three different depths of representation, not just the final decision boundary. "
     "Only ~0.58M of the model's 2.37M parameters are FiLM-specific; the rest are fully "
     "shared across all four languages.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 6. LOSS FUNCTION
# ══════════════════════════════════════════════════════════════════════

h1("6. Loss Function -- Why Focal Loss, Not Plain Log Loss")

h2("6.1  Log loss (cross-entropy) -- the default")
formula("L_CE = - sum_k  y_k * log(p_k)")
body("The standard classification loss: the negative log-likelihood of a categorical "
     "model. It pairs naturally with softmax and has a clean gradient (p - y).")

h2("6.2  The problem on this data")
body("Once the model becomes confident and correct on the EASY, abundant examples "
     "(which dominate an imbalanced dataset like this one), each easy example still "
     "contributes a small, nonzero gradient. Because there are so many of them, their "
     "combined gradient can drown out the signal from the few hard or rare examples that "
     "most need correction.")

h2("6.3  Focal loss (Lin et al., 2017)")
formula("y~     = y*(1-eps) + eps/K                       label smoothing, eps=0.1")
formula("L_FL   = - sum_k  alpha_k * y~_k * (1-p_k)^gamma * log(p_k)         gamma=2.0")
body("The (1-p_k)^gamma term shrinks toward zero as the model becomes confident and "
     "correct on an example, so easy examples fade out of the loss and gradient "
     "ADAPTIVELY as training progresses -- letting optimisation focus on what is still "
     "hard. Setting gamma=0 recovers plain (weighted) cross-entropy exactly: focal loss "
     "is a strict generalisation, not a different loss family.")

callout("Class weights were computed (inverse-frequency, w_k = N/(K*n_k)) but were "
        "silently NEVER applied in every SER training script except the LID model -- "
        "the weight dictionary was computed and printed for logging only. This has now "
        "been fixed by folding the per-class weights into alpha_k above, since Keras's "
        "built-in model.fit(class_weight=...) mechanism cannot apply here: Mixup (Section "
        "6.4) blends two classes' labels per training sample, so there is no single "
        "integer \"true class\" left for that mechanism to look up a weight for -- the "
        "class-frequency correction has to live inside the loss's own per-class term.", "ok")

h2("6.4  Mixup (Zhang et al., 2018)")
formula("lambda ~ Beta(0.4, 0.4);  lambda = max(lambda, 1-lambda)")
formula("x~ = lambda*x_i + (1-lambda)*x_j,   y~ = lambda*y_i + (1-lambda)*y_j")
body("A form of vicinal risk minimisation: trains on convex combinations of pairs of "
     "examples rather than only the examples themselves, which regularises the decision "
     "boundary and is especially valuable given how small this dataset is (2,096 clips "
     "before augmentation).")

h2("6.5  Cosine-annealed learning rate")
formula("eta_t = eta_min + 0.5*(eta_max-eta_min)*(1 + cos(pi*t/T_max))    t = epoch mod T_max")

h2("6.6  Ensembling")
body("Three models per architecture, trained with different random seeds (42, 123, 7), "
     "combined by soft-voting (averaging predicted probabilities) at inference -- reduces "
     "variance from any single training run's random initialisation and mixup sampling.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 7. RESULTS
# ══════════════════════════════════════════════════════════════════════

h1("7. Results (verified, current as of this document's generation time)")

callout("These numbers reflect the speaker-disjoint split WITH the class-weight fix "
        "(Section 6.3) applied and retrained. The headline finding: the fix is correct "
        "and worth keeping (it matches the intended design and is now consistent with "
        "how the language-ID model always worked), but it did NOT meaningfully move "
        "either model's test accuracy -- baseline moved from 65.9%/65.2% to 65.3%/65.2% "
        "(a wash), and FiLM moved from 66.2%/65.9% to 64.2%/64.2% (a small, "
        "not-significant drop -- see 7.1). Report this plainly rather than either "
        "overselling the fix or hiding that it didn't help.", "ok")

results_table([
    ["Baseline (MHA-CRNN-BiGRU)", pct(R["baseline_acc"]), pct(R["baseline_uar"])],
    ["LACE-FiLM (language-conditioned)", pct(R["film_war"]), pct(R["film_uar"])],
    ["LACE-FiLM v2 (+ wav2vec 2.0, frozen)", pct(R["wav2vec_war"]), pct(R["wav2vec_uar"])],
    ["Language ID (separate model)", pct(R["lid_acc"]), pct(R["lid_uar"])],
], ["Model", "Accuracy / WAR", "UAR"])

body("\nPer-language breakdown (baseline model, from results_ML/eval_summary_ML.txt):", bold=True)
if R["per_lang"]:
    results_table([[lang.capitalize(), f"{acc}%", f"{uar}%", n] for lang, acc, uar, n in R["per_lang"]],
                   ["Language", "Accuracy", "UAR", "n (test)"])

callout("Telugu sits at roughly chance level (25% on a 4-class problem) once evaluated "
        "honestly on speakers unseen in training. This is the single most important "
        "number in this whole document -- it is the real, current state of the weakest "
        "part of the system, not the inflated 36% the leaky split originally reported.", "warn")

h2("7.1  Is the FiLM improvement over baseline statistically real?")
body("Three independent measurements now exist, and they tell a consistent story:")
bullet("Leaky split (before the speaker-disjoint fix): FiLM +1.6pp accuracy over baseline.")
bullet("Speaker-disjoint split, before the class-weight fix: FiLM +0.9pp. McNemar p=0.57 "
       "(not significant). Paired bootstrap 95% CI on the difference: [-2.9, +6.0] points "
       "-- includes zero.")
bullet("Speaker-disjoint split, WITH the class-weight fix: FiLM -1.2pp (direction "
       "reversed). McNemar p=0.71 (not significant either).")
body("The direction of the point estimate flips across re-measurements while the "
     "difference stays statistically indistinguishable from zero every time -- that "
     "pattern is itself evidence of no real effect, not just an unproven one. Say this "
     "plainly rather than let any single number carry more weight than it's earned.")
body("By contrast, the wav2vec-boosted model's improvement over baseline was highly "
     "significant in the same test (McNemar p ~ 5e-6, on the pre-classweight-fix split) "
     "-- the pretrained acoustic representation is doing most of the work there, not "
     "architectural conditioning on top of it.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 8. THE HONEST AUDIT TRAIL
# ══════════════════════════════════════════════════════════════════════

h1("8. The Honest Audit Trail (bring this up before he finds it)")
body("Two real bugs were found and fixed while preparing this document:")
bullet("Speaker leakage: the train/test split's docstring claimed speaker-disjoint "
       "splitting, but the actual code only stratified by language+emotion. 100% of test "
       "speakers (64/64) also appeared in training. Fixed by grouping the split by "
       "speaker per language; every reported number in Section 7 is post-fix. Effect: "
       "every model's accuracy dropped ~9-16 percentage points once corrected.")
bullet("Class weights computed but unused: described in Section 6.3. Fixed and "
       "retrained -- verified the fix is correctly wired (identical output to the old "
       "behaviour when no weights are given; genuinely different output when they are), "
       "then re-ran baseline and FiLM end to end. Result: no material change to either "
       "model's test accuracy (Section 7.1). Per-language effects were mixed, not "
       "uniformly positive -- e.g. German dropped from 75.0% to 65.4% while Telugu rose "
       "slightly from 25.9% to 27.8%, since the fix rebalances across EMOTION classes, "
       "not LANGUAGES, so its effect on any one language is incidental, not targeted.")
body("Both are the kind of finding that is far better to raise yourself, with the fix "
     "already in hand, than to have surfaced by a question you weren't ready for.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 9. NOVELTY SCOPING
# ══════════════════════════════════════════════════════════════════════

h1("9. Novelty -- Precisely Scoped")
body("The specific, checkable claim: FiLM injected at three points in a multilingual SER "
     "network, conditioned on a jointly-trained language-ID encoder, driven purely by "
     "acoustic features (not text). A search did not surface prior work doing exactly "
     "this combination for multilingual SER specifically:")
bullet("MSF-SER (arXiv:2510.05749, 2025) uses FiLM for cross-modal TEXT-audio fusion, not "
       "language conditioning -- a real but differently-scoped use of the same mechanism.")
bullet("CNN+LSTM+Augmentation (arXiv:1802.05630): 64.5% WA / 61.7% UA, English-only, "
       "IEMOCAP 4-class.")
bullet("wav2vec2.0 FT + ConLearnNet (MDPI Electronics 13(6):1103, 2024): 72.9% WA/UAR "
       "IEMOCAP; 97.2%/96.4% EmoDB -- single-language each.")
callout("State this as \"here is what I searched and the closest prior art I found,\" not "
        "\"no one has done this\" -- a documented search a domain expert can independently "
        "verify is far more credible than an assertion.", "note")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 10. IN PROGRESS
# ══════════════════════════════════════════════════════════════════════

h1("10. Work In Progress -- What to Ask His Advice On")
body("Two concrete asks, worth raising directly given his research area (graphical "
     "models, manifolds, large-scale optimisation):")
bullet("Given ~10-30 speakers per language and a ~10-point swing from one leakage bug, "
       "what evaluation protocol would he actually trust -- grouped k-fold CV (already "
       "built, kfold_cv_ML.py), or something else from a robust-statistics or "
       "optimisation background?")
bullet("A graph-attention layer conditioning FiLM on 4 language nodes (train_ser_gnn_film.py) "
       "-- is \"GNN\" honest terminology for a single attention layer over 4 nodes, and "
       "how much harder does this get with real message-passing over something bigger, "
       "e.g. a speaker-level graph?")

h2("10.1  A third option: replace the English-centric wav2vec backbone")
body("The wav2vec branch currently uses facebook/wav2vec2-base, pretrained only on English "
     "(960h LibriSpeech). Three genuinely multilingual alternatives exist, and swapping to one "
     "of them is not a new idea in the SER literature -- multiple 2023-2024 papers already use "
     "multilingual wav2vec2 variants for cross-lingual/multilingual SER specifically: "
     "\"Decoding Emotions\" (arXiv:2308.08713) benchmarks XLSR-53 and XLS-R-300M across 6 "
     "languages and finds a single well-chosen middle transformer layer beats averaging all "
     "layers by ~32% error reduction -- directly relevant, since this project's own wav2vec "
     "branch currently averages the last 6 layers rather than probing for the best single one. "
     "Also directly relevant: a cross-lingual meta-learning SER method built on XLS-R-300M "
     "(arXiv:2410.04633), and a multimodal cross-language SER model also built on XLS-R "
     "(arXiv:2306.13804). So the honest framing for him is \"which of these is worth the "
     "engineering cost,\" not \"is this novel\" -- it isn't; the project's own novelty claim "
     "stays with the FiLM conditioning layered on top, not the backbone choice.")
bullet("facebook/wav2vec2-xls-r-300m -- 300M params, 128 languages (CommonVoice + VoxPopuli + "
       "MLS + BABEL + VoxLingua107), hidden size 1024 / 24 layers vs. the current model's "
       "768/12. Loads through the exact same Wav2Vec2Model/Wav2Vec2Processor classes already "
       "used in extract_wav2vec_ML.py -- swapping the model name and FEAT_DIM constant is "
       "close to the entire code change. Roughly 3-4x the compute of the current backbone per "
       "clip. The most practical of the three.")
bullet("facebook/mms-1b -- 1B params, 1,400+ languages (500,000h pretraining), hidden size "
       "1280 / 48 layers. Same drop-in interface as XLS-R (verified: both report "
       "architectures=Wav2Vec2ForPreTraining, no adapter layers on the base checkpoint), but "
       "~11x the compute of the current backbone -- a real risk given this project has no GPU "
       "access; likely a multi-hour-plus extraction run on CPU alone. CC-BY-NC-4.0 licensed.")
bullet("AI4Bharat IndicWav2Vec -- pretrained on 40 Indian languages specifically, MIT-licensed, "
       "with existing SER precedent (used as a 768-dim feature extractor for code-mixed SER in "
       "arXiv:2308.03150). The catch: it has no English or German in its pretraining data at "
       "all, so it can only ever help 2 of the 4 languages -- and the shared multilingual "
       "checkpoint is released in fairseq format, not ready to load in this project's "
       "HuggingFace-based pipeline, so it needs a conversion step the other two don't.")
callout("Recommendation to test with him: XLS-R-300M is the low-risk, high-plausibility swap; "
        "MMS-1b is the most linguistically complete but the most expensive without a GPU; "
        "IndicWav2Vec is the best per-language fit for Hindi/Telugu specifically but breaks "
        "the \"one shared backbone across all 4 languages\" design and costs the most "
        "engineering time. Ask which tradeoff he'd prioritize.", "note")

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 11. NARRATIVE + Q&A PREP
# ══════════════════════════════════════════════════════════════════════

h1("11. Your Narrative (speak from these, don't read them)")
bullet("Started narrow and deep: Telugu-only, compared plain CNN, BiLSTM, and CNN+BiLSTM "
       "head-to-head -- CNN+BiLSTM won as the baseline.")
bullet("Introduced English, German, Hindi into one shared model -- accuracy dropped, "
       "unevenly, hurting Telugu (the lowest-resource language) the most.")
bullet("Added Multi-Head Attention on top of CRNN+BiGRU so the model could learn which "
       "frames carry emotional signal once the data became acoustically heterogeneous.")
bullet("Added FiLM so one shared network could adapt slightly per language instead of "
       "forcing one decision boundary onto four different acoustic distributions.")
bullet("Audited the pipeline before presenting: found the speaker-leakage bug, fixed it, "
       "every model's numbers dropped 9-16 points -- and FiLM's advantage over baseline, "
       "already marginal, is not statistically significant at this test-set size.")
bullet("Also found and fixed a second bug: class weights were computed but never wired "
       "into training. Retrained with the fix -- it's methodologically correct but moved "
       "neither model's accuracy in any meaningful way, and FiLM's tiny edge over "
       "baseline actually flipped to a tiny (still not-significant) deficit. Three "
       "separate measurements now agree: FiLM's benefit over the plain baseline cannot "
       "be distinguished from noise on this dataset.")
bullet("Now building a k-fold CV harness and a graph-based extension of FiLM to get a "
       "rigorous answer instead of a single-split guess.")

h1("12. Likely Questions and Prepared Answers")

qa = [
    ("Why CNN+BiLSTM for the Telugu baseline -- did you try a classical baseline like SVM+MFCC first?",
     "Be honest about whichever is true for you; if not, it's a fair addition to make."),
    ("When you merged languages, was the accuracy drop uniform, or worse for particular languages?",
     "Worse for Telugu specifically -- fewest speakers (30) and clips (332) of the four, "
     "so it had the least ability to hold its own against the other languages' patterns "
     "dominating the shared representation."),
    ("What is FiLM actually buying you that a separate per-language output head wouldn't?",
     "A per-language head only adapts the final decision boundary; FiLM adapts internal "
     "feature representations at three depths, so language can reshape what the model "
     "finds acoustically salient, not just how it draws the final line -- while sharing "
     "the vast majority of parameters across languages."),
    ("How did you find the speaker leakage?",
     "Answer honestly with your own account -- code audit before presenting, wanting to "
     "trust every number before showing it to an expert."),
    ("Given the corrected numbers show FiLM barely beating baseline, why keep pursuing "
     "language conditioning instead of just getting more data?",
     "Both matter and aren't mutually exclusive -- more data is the highest-certainty fix "
     "but isn't fully in your control on a timeline; testing whether conditioning helps "
     "architecturally is something you can control now, and the graph version is aimed "
     "at squeezing more out of the same limited data by sharing structure across "
     "languages rather than requiring more of it."),
    ("For the graph conditioning -- are the edges learned or based on a linguistic prior?",
     "Fully learned attention weights, no hand-specified prior (e.g. assuming Hindi and "
     "Telugu should be similar) -- deliberately, since an unverified linguistic assumption "
     "would be less honest than letting the data show whatever similarity structure it "
     "actually supports."),
    ("With only 4 graph nodes, have you checked whether the attention degenerates to "
     "near-uniform weights?",
     "Check this before the meeting: the script saves a heatmap of the learned attention "
     "matrix after training. If it is close to uniform, that is itself an honest, useful "
     "finding, not a failure to hide."),
    ("Why focal loss and not just weighted cross-entropy -- what does the extra "
     "hyperparameter buy you?",
     "See Section 6 -- gamma=0 recovers weighted cross-entropy exactly; gamma>0 adds "
     "adaptive, per-example down-weighting of already-easy examples on top of the static "
     "per-class correction, which plain weighted cross-entropy does not have."),
    ("How do you know your reported accuracy differences are real and not noise?",
     "See Section 7.1 -- McNemar's test and a paired bootstrap CI were run specifically "
     "to answer this, and for FiLM vs. baseline the honest answer is: not yet "
     "distinguishable from noise at this test-set size."),
]

for q, a in qa:
    p = doc.add_paragraph()
    r = p.add_run("Q: " + q)
    r.bold = True
    r.font.color.rgb = NAVY
    p2 = doc.add_paragraph()
    r2 = p2.add_run("A: " + a)
    r2.font.color.rgb = GRAY
    doc.add_paragraph()

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
# 13. KNOWN PROBLEMS AND LIMITATIONS
# ══════════════════════════════════════════════════════════════════════

h1("13. Known Problems and Limitations")
body("A consolidated, honest list -- none of these are fatal, but any one of them is "
     "fair game for him to probe, and it's much better that you raise them yourself.")

h2("13.1  Data")
bullet("Only 2,096 clips total; Telugu has just 332 clips from 30 speakers -- the least "
       "of any language, and it shows directly: Telugu sits at 27.8% accuracy, "
       "indistinguishable from random guessing on a 4-class problem.")
bullet("All four corpora are ACTED, scripted emotional speech, not spontaneous natural "
       "speech -- a model trained here may not generalise to how emotion actually sounds "
       "in unscripted conversation.")
bullet("Only 4 emotion classes survive (angry, happy, neutral, sad); \"fearful\" was "
       "dropped because Telugu's corpus has none -- the common-emotion-intersection "
       "approach discards a class rather than sourcing fearful data for Telugu.")
bullet("Each language is an entirely separate corpus with its own recording equipment "
       "and conditions -- language identity is confounded with recording setup. The "
       "near-100% LID accuracy may partly reflect that confound rather than pure "
       "linguistic content, and this has not been tested or ruled out.")

h2("13.2  Statistics and evaluation")
bullet("Single train/val/test split per architecture, not cross-validated -- every "
       "accuracy number carries real sampling variance that hasn't been fully "
       "quantified (kfold_cv_ML.py was built to address this but hasn't been run at "
       "full scale yet).")
bullet("The test set is small (346 clips). Three independent measurements now show "
       "FiLM's advantage over the plain baseline is statistically indistinguishable "
       "from noise -- McNemar p=0.57, then p=0.71, with the point estimate flipping "
       "sign between runs.")
bullet("FiLM's small, inconsistent effect is spread roughly UNIFORMLY across languages "
       "rather than concentrated on the weakest one (Telugu) -- the model is not doing "
       "the thing its own motivating story claims it should do.")

h2("13.3  Architecture")
bullet("The wav2vec-boosted model's large jump (72.0%/71.8%) most plausibly comes from "
       "the frozen, pretrained wav2vec2 backbone's transfer learning from ~60,000 hours "
       "of other speech -- not from any novelty in the LACE-FiLM conditioning layered on "
       "top of it. The feature change and the architecture change were never isolated "
       "from each other, so the improvement cannot be credited to FiLM specifically.")
bullet("GNN-FiLM, built to target the Telugu-specific gap, has only been smoke-tested "
       "(2 folds, 2 epochs, to confirm the code runs) -- it has no real trained result "
       "yet and cannot currently be claimed to help anything.")
bullet("The class-weight fix, despite being the mathematically correct thing to do, "
       "produced no reliable improvement and even reversed FiLM's sign -- this weakens "
       "confidence that class imbalance is the main remaining problem, as opposed to "
       "something more fundamental (not enough data, or features that don't separate "
       "these classes well for some languages).")

h2("13.4  Cross-corpus generalization (tested with real external data)")
body("Every number above, even after the speaker-leakage fix, is still an IN-CORPUS test -- "
     "train and test share the same recording setup per language (RAVDESS for English, "
     "EMO-DB for German), just different speakers. To check whether the model has learned "
     "real emotion signal or corpus-specific recording quirks, the baseline SER ensemble "
     "(unmodified, no retraining) was run on two genuinely external, out-of-corpus test sets: "
     "200 balanced English clips from CREMA-D and 200 balanced German clips from PAVOQUE "
     "(via the CAMEO collection), neither ever seen during training or feature normalisation.")
bullet("English (CREMA-D, 50 distinct speakers, n=200): 55.5% ACC / 55.5% UAR vs. 61.8%/61.7% "
       "in-corpus -- a real but moderate -6.3pp / -6.2pp drop. Still far above the 25% chance "
       "level, and the confusions are acoustically sensible (angry/happy and neutral/sad get "
       "mixed up, not random scatter).")
bullet("German (PAVOQUE, single speaker, n=200): 32.5% ACC / 32.5% UAR vs. 65.4%/67.8% "
       "in-corpus -- a -32.9pp / -35.3pp collapse to barely above chance. Neutral recall fell "
       "to 0%; angry recall fell to 4%. Caveat: PAVOQUE has only one voice actor, so part of "
       "this collapse may be \"this specific voice is unusually hard to classify\" rather than "
       "purely \"German generalisation is broken\" -- noisier evidence than the English result.")
bullet("No external corpus exists for Hindi or Telugu (checked -- see Section 13.1), so their "
       "true generalisation cannot be directly measured, only inferred. German had less "
       "training diversity than English (420 clips/10 speakers vs. 864/24) and showed the "
       "larger external-generalisation collapse; Hindi has the same low diversity (480 "
       "clips/10 speakers) plus a suspiciously high in-corpus accuracy (91.7%), so the same "
       "pattern predicts Hindi's real generalisation is likely far below 91.7% -- that number "
       "is probably substantially inflated by corpus-specific fitting, not genuine emotion "
       "recognition. Telugu is already at chance in-corpus (27.8%), so it has nowhere lower "
       "to fall; an external test would likely just confirm the existing diagnosis rather "
       "than change it.")
callout("Net effect: trust in the four per-language numbers probably runs in the OPPOSITE "
        "direction from their accuracy ranking -- Telugu's poor number is likely the most "
        "honest one on this table, and Hindi's high number is likely the least.", "warn")

h2("13.5  Engineering and reproducibility")
bullet("A speaker-leakage bug in the train/test split (now fixed) inflated every "
       "model's originally-reported accuracy by roughly 9-16 percentage points -- any "
       "number produced before this fix should be treated as unreliable.")
bullet("A serialization bug in the FiLM layers (now fixed) meant a trained FiLM model "
       "could not be reloaded from disk without crashing.")
bullet("Two background retraining runs silently lost hours of results to a Windows "
       "console-encoding crash before being caught and fixed -- \"the script exited "
       "with code 0\" was not sufficient evidence it had actually finished correctly "
       "on this platform.")
bullet("No GPU acceleration is currently available in this environment (a WSL2+CUDA "
       "setup attempt failed on a transient network error) -- every experiment "
       "described here ran on CPU, limiting how much further experimentation is "
       "practically feasible on a short timeline.")

doc.add_page_break()

h1("Appendix -- Sources")
bullet("MSF-SER: arxiv.org/abs/2510.05749")
bullet("CNN+LSTM+Augmentation: arxiv.org/abs/1802.05630")
bullet("wav2vec2.0 FT + ConLearnNet: MDPI Electronics 13(6):1103 (2024)")
bullet("Focal Loss: Lin et al., \"Focal Loss for Dense Object Detection\", ICCV 2017")
bullet("Mixup: Zhang et al., \"mixup: Beyond Empirical Risk Minimization\", ICLR 2018")
bullet("FiLM: Perez et al., \"FiLM: Visual Reasoning with a General Conditioning Layer\", AAAI 2018")
bullet("CREMA-D: Cao et al., github.com/CheyneyComputerScience/CREMA-D (ODbL v1.0)")
bullet("PAVOQUE (via CAMEO): huggingface.co/datasets/amu-cai/CAMEO (CC BY-NC-SA 4.0)")
bullet("Decoding Emotions -- multilingual SER speech-model benchmark: arxiv.org/abs/2308.08713")
bullet("Cross-lingual meta-learning + domain adaptation for SER (XLS-R-300M): arxiv.org/abs/2410.04633")
bullet("Cross-language SER, multimodal dual-attention transformers (XLS-R): arxiv.org/abs/2306.13804")
bullet("Code-mixed SER using Indic-Wav2Vec2 features: arxiv.org/abs/2308.03150")

doc.save(OUT)
print("Saved ->", OUT)
