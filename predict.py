"""
BIL216 – Emo-Challenge 2026
Faz 1 | Canlı Demo Uygulaması
Kullanım: streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
import librosa
import warnings
import tempfile
import os
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

MODEL_PATH = "results/faz1_model.pkl"

# ── Sayfa Ayarları ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emo-Challenge 2026 | Grup 20",
    page_icon="🎙️",
    layout="centered",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main { background-color: #0D1117; }

h1, h2, h3 {
    font-family: 'Space Mono', monospace !important;
}

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #E6EDF3;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #7D8590;
    margin-top: 4px;
    margin-bottom: 32px;
}

.tag {
    display: inline-block;
    background: #1C2128;
    border: 1px solid #30363D;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.75rem;
    color: #58A6FF;
    font-family: 'Space Mono', monospace;
    margin-right: 6px;
}

.result-box {
    background: linear-gradient(135deg, #161B22 0%, #1C2128 100%);
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 28px 32px;
    margin-top: 24px;
    text-align: center;
}

.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #7D8590;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.result-value {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #58A6FF;
    letter-spacing: -1px;
}

.result-conf {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    color: #7D8590;
    margin-top: 6px;
}

.info-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
}

.info-card-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #7D8590;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

.info-card-value {
    font-family: 'DM Sans', sans-serif;
    font-size: 1.1rem;
    color: #E6EDF3;
    font-weight: 600;
    margin-top: 2px;
}

.error-box {
    background: #1C1617;
    border: 1px solid #6E3030;
    border-radius: 8px;
    padding: 16px 20px;
    color: #F85149;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
}

.stButton > button {
    width: 100%;
    background: #238636 !important;
    color: white !important;
    border: 1px solid #2EA043 !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    padding: 12px !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.5px;
}

.stButton > button:hover {
    background: #2EA043 !important;
    border-color: #3FB950 !important;
}

.stFileUploader {
    border: 2px dashed #30363D !important;
    border-radius: 10px !important;
    background: #161B22 !important;
}

.divider {
    border: none;
    border-top: 1px solid #21262D;
    margin: 28px 0;
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Öznitelik Çıkarımı ────────────────────────────────────────────────────────
def extract_features(file_path: str, sr: int = 22050) -> dict | None:
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=5.0)
        y, _ = librosa.effects.trim(y, top_db=25)
        if len(y) < sr * 0.1:
            return None

        features = {}

        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"] = np.mean(zcr)
        features["zcr_std"]  = np.std(zcr)

        rms = librosa.feature.rms(y=y)[0]
        features["rms_mean"] = np.mean(rms)
        features["rms_std"]  = np.std(rms)

        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr, frame_length=2048)
        f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
        if len(f0_voiced) > 0:
            features["pitch_mean"] = np.nanmean(f0_voiced)
            features["pitch_std"]  = np.nanstd(f0_voiced)
        else:
            features["pitch_mean"] = 0.0
            features["pitch_std"]  = 0.0

        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta  = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        for i in range(40):
            features[f"mfcc{i+1}_mean"]         = np.mean(mfcc[i])
            features[f"mfcc{i+1}_std"]          = np.std(mfcc[i])
            features[f"mfcc_delta{i+1}_mean"]   = np.mean(delta[i])
            features[f"mfcc_delta2_{i+1}_mean"] = np.mean(delta2[i])

        sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spec_centroid_mean"] = np.mean(sc)

        sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spec_bandwidth_mean"] = np.mean(sb)

        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        features["mel_mean"] = np.mean(mel_db)

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features["chroma_mean"] = np.mean(chroma)

        return features, y, sr

    except Exception as e:
        return None


# ── Model Yükleme ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        data = joblib.load(MODEL_PATH)
        return data["model"], data["label_encoder"], data["feature_cols"]
    except FileNotFoundError:
        return None, None, None


# ── Arayüz ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🎙️ Emo-Challenge 2026</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">BIL216 İşaretler ve Sistemler · Grup 20 · Faz 1 Canlı Demo</div>', unsafe_allow_html=True)
st.markdown('<span class="tag">SVM + GridSearch</span><span class="tag">40 MFCC</span><span class="tag">%75.0 Accuracy</span>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Model durumu
model, le, feat_cols = load_model()
if model is None:
    st.markdown("""
    <div class="error-box">
    ⚠ Model bulunamadı.<br>
    Önce <code>python faz1_main.py</code> komutunu çalıştırın ve<br>
    <code>results/faz1_model.pkl</code> dosyasının oluştuğundan emin olun.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Dosya yükleme
uploaded = st.file_uploader(
    "Ses dosyası yükleyin",
    type=["wav", "mp3", "flac", "ogg"],
    help="WAV formatı önerilir. Maksimum 5 saniye kullanılacaktır."
)

if uploaded is not None:
    # Dosya adını belirgin şekilde göster
    st.markdown(f"""
    <div style="background:#161B22;border:1px solid #2D6AA0;border-radius:8px;
                padding:10px 16px;margin-bottom:12px;display:flex;align-items:center;gap:10px;">
        <span style="font-size:1.2rem;">📂</span>
        <div>
            <div style="font-family:Space Mono,monospace;font-size:0.7rem;color:#58A6FF;
                        text-transform:uppercase;letter-spacing:1.5px;">Yüklenen Dosya</div>
            <div style="font-family:Space Mono,monospace;font-size:0.95rem;color:#E6EDF3;
                        font-weight:700;margin-top:2px;">{uploaded.name}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.audio(uploaded, format="audio/wav")

    if st.button("▶  Duyguyu Analiz Et"):
        with st.spinner("Öznitelikler çıkarılıyor..."):
            # Geçici dosyaya yaz
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            result = extract_features(tmp_path)
            os.unlink(tmp_path)

        if result is None:
            st.markdown('<div class="error-box">⚠ Öznitelik çıkarılamadı. Ses dosyasını kontrol edin.</div>', unsafe_allow_html=True)
        else:
            features, y_audio, sr_audio = result

            # Tahmin
            X = np.array([[features.get(c, 0.0) for c in feat_cols]])
            pred_idx   = model.predict(X)[0]
            pred_label = le.inverse_transform([pred_idx])[0]
            probs      = model.predict_proba(X)[0]
            confidence = probs[pred_idx]

            # Sonuç kutusu
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">Analiz Edilen Dosya</div>
                <div style="font-family:Space Mono,monospace;font-size:0.95rem;color:#58A6FF;
                            margin-bottom:16px;padding:6px 14px;background:#0D1117;
                            border-radius:6px;display:inline-block;">{uploaded.name}</div>
                <div class="result-label" style="margin-top:8px;">Tahmin Edilen Grup</div>
                <div class="result-value" style="color:#FF7B00;">{pred_label.upper()}</div>
                <div class="result-conf">Güven skoru: <span style="color:#FFB347;font-weight:700;">%{confidence*100:.1f}</span></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<hr class="divider">', unsafe_allow_html=True)

            # Olasılık grafiği
            sorted_pairs = sorted(zip(le.classes_, probs), key=lambda x: -x[1])
            labels = [p[0] for p in sorted_pairs]
            values = [p[1] for p in sorted_pairs]

            # Renkler: tahmin edilen → parlak turuncu, diğerleri → mavi tonu
            bar_colors      = ["#FF7B00" if l == pred_label else "#1E4976" for l in labels]
            bar_line_colors = ["#FFB347" if l == pred_label else "#2D6AA0" for l in labels]
            # Yüzde etiket renkleri: tahmin → parlak beyaz, diğerleri → soluk
            text_colors     = ["#FFFFFF"  if l == pred_label else "#8B9DB0" for l in labels]
            # Y ekseni etiket renkleri: tahmin → turuncu+kalın, diğerleri → açık gri
            yaxis_colors    = ["#FF7B00"  if l == pred_label else "#C9D1D9" for l in labels]

            fig = go.Figure()

            # Her bar'ı ayrı ayrı ekle (farklı metin rengi için)
            for i, (lbl, val) in enumerate(zip(labels, values)):
                is_pred = lbl == pred_label
                fig.add_trace(go.Bar(
                    x=[val],
                    y=[lbl],
                    orientation="h",
                    marker=dict(
                        color=bar_colors[i],
                        line=dict(color=bar_line_colors[i], width=1.5 if is_pred else 0),
                    ),
                    text=[f"  %{val*100:.1f}"],
                    textposition="outside",
                    textfont=dict(
                        color=text_colors[i],
                        size=13 if is_pred else 11,
                        family="Space Mono",
                    ),
                    showlegend=False,
                    width=0.65,
                ))

            # Y ekseni etiket renklerini ayarla
            fig.update_layout(
                title=dict(
                    text="Olasılık Dağılımı — <span style='color:#FF7B00'>■</span> Tahmin Edilen Grup",
                    font=dict(family="Space Mono", size=14, color="#E6EDF3"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                barmode="overlay",
                xaxis=dict(
                    showgrid=False,
                    showticklabels=False,
                    range=[0, max(values) * 1.35],
                ),
                yaxis=dict(
                    showgrid=False,
                    tickfont=dict(family="Space Mono", size=12, color="#C9D1D9"),
                    tickmode="array",
                    tickvals=labels,
                    ticktext=[
                        f"<b>{l.upper()}</b>" if l == pred_label else l
                        for l in labels
                    ],
                ),
                margin=dict(l=10, r=70, t=50, b=10),
                height=400,
            )

            # Tahmin edilen grubun arka planını vurgula
            fig.add_shape(
                type="rect",
                xref="paper", yref="y",
                x0=0, x1=1,
                y0=pred_label,
                y1=pred_label,
                fillcolor="rgba(255,123,0,0.07)",
                line=dict(width=0),
                layer="below",
            )

            st.plotly_chart(fig, use_container_width=True)

            # Akustik bilgiler
            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown("**Akustik Öznitelikler**")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">ZCR Ortalaması</div>
                    <div class="info-card-value">{features['zcr_mean']:.4f}</div>
                </div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">RMS Enerji</div>
                    <div class="info-card-value">{features['rms_mean']:.4f}</div>
                </div>""", unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">Pitch Ort. (Hz)</div>
                    <div class="info-card-value">{features['pitch_mean']:.1f}</div>
                </div>""", unsafe_allow_html=True)

            col4, col5, col6 = st.columns(3)
            with col4:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">MFCC-1 Ort.</div>
                    <div class="info-card-value">{features['mfcc1_mean']:.2f}</div>
                </div>""", unsafe_allow_html=True)
            with col5:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">Spectral Centroid</div>
                    <div class="info-card-value">{features['spec_centroid_mean']:.0f} Hz</div>
                </div>""", unsafe_allow_html=True)
            with col6:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-card-label">Mel Ort. (dB)</div>
                    <div class="info-card-value">{features['mel_mean']:.2f}</div>
                </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown('<div style="text-align:center;color:#7D8590;font-family:Space Mono,monospace;font-size:0.75rem;">BIL216 · Grup 20 · SİDAR DUMANİÇ · EFE YAVUZ MEKİKCİ · HÜSEYİN CEM SALLAN</div>', unsafe_allow_html=True)