"""
BIL216 - İşaretler ve Sistemler | Final Proje
Faz 1: Ses Özniteliklerinin Çıkarılması ve İlk Sınıflandırma Modeli
Emo-Challenge 2026
"""

import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
import warnings
import joblib

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# YAPILANDIRMA
# ──────────────────────────────────────────────
DATASET_DIR   = "Dataset"
DATASET_FORMAT = "folder"
RESULTS_DIR   = "results"
MODEL_PATH    = "results/faz1_model.pkl"
FEATURES_CSV  = "results/features.csv"
TEST_SIZE     = 0.2
RANDOM_STATE  = 42

RAVDESS_EMOTION_MAP = {
    "01": "notr", "02": "sakin", "03": "mutlu", "04": "uzgun",
    "05": "ofkeli", "06": "korkmuş", "07": "iğrenmiş", "08": "şaşkın",
}

TARGET_EMOTIONS = {"notr", "mutlu", "ofkeli", "uzgun", "şaşkın"}

os.makedirs(RESULTS_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1. ÖZNİTELİK ÇIKARIM FONKSİYONLARI
# ──────────────────────────────────────────────

def extract_features(file_path: str, sr: int = 22050) -> dict | None:
    try:
        # Hızlı Kazanım 3: Ses uzunluğu 3.0'dan 5.0 saniyeye çıkarıldı
        y, sr = librosa.load(file_path, sr=sr, duration=5.0)

        y, _ = librosa.effects.trim(y, top_db=25)

        if len(y) < sr * 0.1:
            return None

        features = {}

        # ── ZCR (Zero Crossing Rate) ──────────────────────────────────────
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"]  = np.mean(zcr)
        features["zcr_std"]   = np.std(zcr)

        # ── RMS Enerji ────────────────────────────────────────────────────
        rms = librosa.feature.rms(y=y)[0]
        features["rms_mean"]  = np.mean(rms)
        features["rms_std"]   = np.std(rms)

        # ── Pitch (Temel Frekans F0) ──────────────────────────────────────
        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr, frame_length=2048)
        f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
        if len(f0_voiced) > 0:
            features["pitch_mean"]   = np.nanmean(f0_voiced)
            features["pitch_std"]    = np.nanstd(f0_voiced)
        else:
            features["pitch_mean"]  = 0.0
            features["pitch_std"]   = 0.0

        # ── Hızlı Kazanım 2: 40 MFCC + Delta + Delta-Delta ─────────────────
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        for i in range(40):
            features[f"mfcc{i+1}_mean"] = np.mean(mfcc[i])
            features[f"mfcc{i+1}_std"]  = np.std(mfcc[i])
            # Zamansal değişimleri yakalayan delta öznitelikleri
            features[f"mfcc_delta{i+1}_mean"] = np.mean(delta[i])
            features[f"mfcc_delta2_{i+1}_mean"] = np.mean(delta2[i])

        # ── Spektral Centroid & Bant Genişliği ─────────────────────────────
        sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spec_centroid_mean"] = np.mean(sc)

        sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spec_bandwidth_mean"] = np.mean(sb)

        # ── Mel Spektrogram Ortalaması ────────────────────────────────────
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        features["mel_mean"] = np.mean(mel_db)

        # ── Chroma ────────────────────────────────────────────────────────
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features["chroma_mean"] = np.mean(chroma)

        return features

    except Exception as e:
        print(f"  [HATA] {file_path}: {e}")
        return None

# ──────────────────────────────────────────────
# 2. VERİ SETİ YÜKLEME
# ──────────────────────────────────────────────

def get_label_folder(path: str) -> str:
    return os.path.basename(os.path.dirname(path)).lower()

def get_label_ravdess(path: str) -> str | None:
    fname = os.path.basename(path)
    parts = fname.replace(".wav", "").split("-")
    if len(parts) >= 3:
        code = parts[2]
        emotion = RAVDESS_EMOTION_MAP.get(code)
        return emotion if emotion in TARGET_EMOTIONS else None
    return None

def load_dataset(dataset_dir: str, fmt: str = "folder") -> pd.DataFrame:
    records = []
    audio_extensions = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

    print(f"\n[*] Veri seti taranıyor: {dataset_dir}")
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            if not file.lower().endswith(audio_extensions): continue
            filepath = os.path.join(root, file)
            label = get_label_ravdess(filepath) if fmt == "ravdess" else get_label_folder(filepath)

            if label is None: continue

            print(f"  Çıkarılıyor: {file} → [{label}]", end="\r")
            feats = extract_features(filepath)
            if feats is not None:
                feats["label"] = label
                feats["file"]  = file
                records.append(feats)

    df = pd.DataFrame(records)
    print(f"\n[✓] Toplam {len(df)} ses dosyası işlendi.")
    return df

# ──────────────────────────────────────────────
# 3. MODEL EĞİTİMİ
# ──────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in ("label", "file")]
    X = df[feature_cols].values
    y = df["label"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_enc
    )

    print("\n" + "=" * 55)
    print("  MODEL EĞİTİM SONUÇLARI")
    print("=" * 55)

    # Hızlı Kazanım 1: SVM Hiperparametre Optimizasyonu (GridSearchCV)
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(class_weight="balanced", probability=True))
    ])

    svm_param_grid = {
        'clf__C': [1, 10, 50, 100],
        'clf__gamma': ['scale', 'auto', 0.001, 0.01]
    }

    print("[*] SVM için GridSearchCV çalıştırılıyor (Bu işlem biraz sürebilir)...")
    svm_grid = GridSearchCV(svm_pipeline, svm_param_grid, cv=5, scoring='accuracy', n_jobs=-1)

    models = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"))
        ]),
        "SVM (GridSearch)": svm_grid,
        "KNN (k=7)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7, metric="euclidean"))
        ]),
    }

    results = {}
    best_acc  = 0.0
    best_name = ""
    best_pipe = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # GridSearch kullanılmışsa cv skorunu direkt alabiliriz, diğerleri için hesaplıyoruz
        if isinstance(model, GridSearchCV):
            cv_mean = model.best_score_
            cv_std = model.cv_results_['std_test_score'][model.best_index_]
            print(f"\n  [{name}] - En İyi Parametreler: {model.best_params_}")
        else:
            cv_scores = cross_val_score(model, X, y_enc, cv=5, scoring="accuracy")
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

        results[name] = {"test_acc": acc, "cv_mean": cv_mean, "cv_std": cv_std}

        print(f"   Test Accuracy : {acc:.4f} ({acc*100:.2f}%)")
        print(f"   CV Mean±Std   : {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=le.classes_)}")

        if acc > best_acc:
            best_acc  = acc
            best_name = name
            best_pipe = model.best_estimator_ if isinstance(model, GridSearchCV) else model
            best_pred = y_pred

    print("=" * 55)
    print(f"  EN İYİ MODEL: {best_name} | Accuracy: {best_acc:.4f}")
    print("=" * 55)

    return best_pipe, le, feature_cols, X_test, y_test, best_pred, best_name, results

# ──────────────────────────────────────────────
# 4. GÖRSELLEŞTİRME (Temiz ve Profesyonel Kurumsal Tema)
# ──────────────────────────────────────────────

def plot_feature_importance(model_pipe, feature_cols: list, top_n: int = 20):
    clf = model_pipe.named_steps.get("clf")
    if not hasattr(clf, "feature_importances_"): return

    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(12, 6))
    # Temiz, kurumsal koyu mavi ton
    ax.bar(range(top_n), importances[indices], color="#1A4A76", edgecolor="none")
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([feature_cols[i] for i in indices], rotation=45, ha="right")
    ax.set_title("Duygu Tanımada En Etkili Öznitelikler (Top 20)", fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel("Önem Skoru", fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/feature_importance.png", dpi=200)
    plt.close()

def plot_confusion_matrix(y_test, y_pred, label_names: list):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Karışıklık Matrisi", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=200)
    plt.close()

def plot_model_comparison(results: dict):
    names = list(results.keys())
    accs  = [results[n]["test_acc"] for n in names]
    cv_m  = [results[n]["cv_mean"]  for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    # Sade ve ayrıştırıcı kurumsal mavi tonları
    ax.bar(x - width/2, accs, width, label="Test Accuracy", color="#1A4A76")
    ax.bar(x + width/2, cv_m, width, label="CV Mean Accuracy", color="#80A4C2")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy", fontweight='bold')
    ax.set_title("Model Performans Karşılaştırması", fontsize=14, fontweight='bold', pad=15)
    ax.legend(frameon=False)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    for bar in ax.patches:
        ax.annotate(f"{bar.get_height():.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10, xytext=(0, 3), textcoords="offset points")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=200)
    plt.close()

# ──────────────────────────────────────────────
# 5. ÖZET RAPOR
# ──────────────────────────────────────────────

def print_feature_report(feature_cols: list, model_pipe, results: dict):
    clf = model_pipe.named_steps.get("clf")
    print("\n" + "=" * 55)
    print("  ÖZNİTELİK VE MODEL RAPORU (Güncellenmiş Faz 1)")
    print("=" * 55)

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

        print("\n  En Etkili İlk 10 Öznitelik:")
        print("  " + "-" * 40)
        for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
            bar = "█" * int(imp * 200)
            print(f"  {i:2}. {feat:<25} {imp:.4f}  {bar}")

    print("\n  Model Sonuçları:")
    print("  " + "-" * 40)
    for name, r in results.items():
        print(f"  {name:<20} Test: {r['test_acc']:.4f}  CV: {r['cv_mean']:.4f}")

    print("\n  [NOT] Orta Vadeli Kazanımlar (Faz 2) İçin Plan:")
    print("   • XGBoost algoritmasının eklenmesi ve SVM ile kıyaslanması")
    print("   • Veri artırma (Data Augmentation: Gürültü ekleme, pitch-shift)")
    print("   • Ensemble (RF + SVM + XGBoost) oylama mekanizması")
    print("   • Spectral Contrast ve Tonnetz gibi ekstra ayırt edici öznitelikler")
    print("=" * 55)

# ──────────────────────────────────────────────
# ANA AKIŞ
# ──────────────────────────────────────────────

def main():
    print("\n" + "█" * 55)
    print("  BIL216 Final Proje | FAZ 1 – Optimizasyonlu Sürüm")
    print("█" * 55)

    if os.path.exists(FEATURES_CSV):
        print(f"\n[*] Önbellekten öznitelikler yükleniyor: {FEATURES_CSV}")
        df = pd.read_csv(FEATURES_CSV)
    else:
        df = load_dataset(DATASET_DIR, fmt=DATASET_FORMAT)
        if df.empty:
            print("[!] Veri seti bulunamadı. DATASET_DIR yolunu kontrol edin.")
            return
        df.to_csv(FEATURES_CSV, index=False)
        print(f"[✓] Öznitelikler kaydedildi: {FEATURES_CSV}")

    (best_pipe, le, feature_cols,
     X_test, y_test, y_pred,
     best_name, results) = train_and_evaluate(df)

    plot_confusion_matrix(y_test, y_pred, le.classes_)
    plot_feature_importance(best_pipe, feature_cols)
    plot_model_comparison(results)

    joblib.dump({"model": best_pipe, "label_encoder": le, "feature_cols": feature_cols}, MODEL_PATH)
    print(f"[✓] Model kaydedildi: {MODEL_PATH}")

    print_feature_report(feature_cols, best_pipe, results)
    print(f"\n[✓] Tüm çıktılar '{RESULTS_DIR}/' klasörüne kaydedildi.\n")

if __name__ == "__main__":
    main()