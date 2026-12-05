"""Zentrale Konfiguration der SER-Pipeline – alle Pfade und Modellparameter an einem Ort."""
from __future__ import annotations

from pathlib import Path

# --- Verzeichnispfade -------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parent.parent       # Wurzelverzeichnis Pipeline/
EMODB_DIR: Path = ROOT / "data" / "emodb"                 # Berliner Emo-DB (WAV-Dateien)
MODEL_DIR: Path = ROOT / "models"                         # Trainierte Referenz-/Laufzeitmodelle (*.joblib)
CACHE_DIR: Path = ROOT / "cache"                          # Gecachte Feature-Tabellen & Konfidenzarchive
RESULTS_DIR: Path = ROOT / "results"                      # Auswertungen, Tabellen und Grafiken
NOISE_DIR: Path | None = None                             # Optionaler Ordner für Rausch-WAVs (None = weißes Rauschen)

# --- Vorverarbeitung (cache-gebunden) ---------------------------------------
# Hinweis zur Cache-Konsistenz: Änderungen an Vorverarbeitung, Labels oder
# Signal-Augmentationen machen bestehende Feature-Parquets (`cache/*.parquet`)
# sowie Basismodell-Archive (`cache/*.npz`, `cache/base_models/`) ungültig.
SR: int = 16000                 # Ziel-Abtastrate in Hz (Emo-DB liegt in 16 kHz vor)
SEGMENT_SEC: float = 1.0        # Fensterlänge pro Segment in Sekunden
HOP_SEC: float = 0.5            # Standard-Schrittweite in Sekunden (0.25, 0.5, 0.75 im Cache)
VAD_TOP_DB: int = 30            # Schwellwert der Sprachaktivitätserkennung (dB unter Referenzpegel)
MIN_VOICED_RATIO: float = 0.3   # Minimaler Sprachanteil eines Segments, darunter wird verworfen

# --- Emotionsklassen & Emo-DB-Sprecher (cache-gebunden) ---------------------
EMOTIONS: dict[str, str] = {
    "W": "Wut",
    "L": "Langeweile",
    "E": "Ekel",
    "A": "Angst",
    "F": "Freude",
    "T": "Trauer",
    "N": "Neutral",
}
LABELS: list[str] = list(EMOTIONS.values())          # Feste Spaltenreihenfolge aller Konfidenzmatrizen
EMODB_MALE: set[str] = {"03", "10", "11", "12", "15"}  # Weibliche Sprecherinnen: 08, 09, 13, 14, 16

# --- Signal-Augmentation im Training (cache-gebunden) -----------------------
# Zuordnung: Name -> (Augmentationsmethode, Parameter-Dict).
# Zusätzlich wird immer die unveränderte Variante "none" (Original) erzeugt.
AUGMENTATIONS: dict[str, tuple[str, dict]] = {
    "noise_20db": ("noise", {"snr_db": 20}),
    "noise_10db": ("noise", {"snr_db": 10}),
    "noise_sample": ("noise", {"snr_db": 15, "noise_path": ROOT / "data" / "Eigene_Noise" / "training_noise.wav"}),
    "pitch_up": ("pitch", {"n_steps": 1}),
    "pitch_down": ("pitch", {"n_steps": -1}),
    "slow": ("stretch", {"rate": 0.9}),
    "fast": ("stretch", {"rate": 1.1}),
    "shift": ("shift", {"shift_sec": 0.25}),
    "mic_sim": ("bandpass", {"low_hz": 300, "high_hz": 3400}),
}

# --- Linguistik-Modul (Stufe 2, teilweise cache-gebunden) -------------------
# Änderungen an Modellnamen oder Chunk-Schwellen erfordern ein Neuberechnen
# von `cache/linguistic_hop*.parquet` (`--rebuild-linguistic`).
SENTIMENTS: list[str] = ["positiv", "neutral", "negativ"]
USE_LINGUISTIC: bool = True
WHISPER_MODEL: str = "base"
SENTIMENT_MODEL: str = "oliverguhr/german-sentiment-bert"
LING_MIN_CHUNK_SEC: float = 2.5   # Mindestdauer gepufferten Audios für einen STT-Durchlauf
LING_MIN_END_SEC: float = 0.8     # Mindestdauer für den abschließenden Restpuffer am Stream-Ende

# --- Zweistufige Late Fusion & Temporal Smoothing ---------------------------
# Glättungs- und Gewichtungs-Parameter wirken auf bereits berechnete Modul-Konfidenzen.
# Ausnahme: `FUSION_INNER_FOLDS` und `SEED` bestimmen die CV-Aufteilung im Basismodell-Cache.
SMOOTHING_ALPHA: float = 0.2                 # Standard-EMA-Gewicht des jeweils neuesten Segments
SMOOTHING_ALPHAS: list[float] = [0.2, 0.5, 0.8]  # Alpha-Stufen für Tuning und Parameter-Sweeps
SMOOTHING_PAUSE_SEC: float | None = 1.5      # Zeitsprung > pause_sec setzt EMA-Verlauf zurück (None = aus)
FUSION_INNER_FOLDS: int = 5                  # Anzahl sprechergetrennter Folds für OOF-Stacking
DYNAMIC_WEIGHTS: bool = True                 # Entropiebasierte dynamische Gewichtung der Akustik-Module
BASE_WEIGHTS: dict[str, float] | None = None # Optionale statische Modulgewichte (None = alle 1.0)
LING_MAX_WEIGHT: float = 0.35                # Maximaler Einflussfaktor der linguistischen Valenz-Skalierung

SEED: int = 42                               # Globaler Zufalls-Seed für Reproduzierbarkeit
N_JOBS: int = -1                             # Parallelisierungsgrad für joblib (-1 = alle CPU-Kerne)
