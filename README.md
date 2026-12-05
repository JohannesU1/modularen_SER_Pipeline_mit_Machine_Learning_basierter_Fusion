# SER-Pipeline – Modulare Speech Emotion Recognition mit zweistufiger Late Fusion

Implementierung zur Bachelorarbeit *„Konzeption und Implementierung einer modularen Speech Emotion Recognition (SER) Pipeline mit Machine-Learning-basierter Fusion“* (Johannes Uhlig, TU Berlin).

Die Pipeline zerlegt eingehende Audiosignale kausal in überlappende 1-s-Segmente und klassifiziert jedes Segment unabhängig über drei paralinguistische Akustik-Module (**Prosodie**, **Spektral**, **Voice Quality**) sowie ein inkrementelles **Linguistik-Modul** (Speech-to-Text + Sentiment-Analyse). Eine **zweistufige Late Fusion** kombiniert anschließend die akustischen Modulkonfidenzen inklusive zeitlicher Verlaufshistorie (`TemporalSmoother`) und integriert optional den sprachlichen Kontext über eine entropie- und sicherheitsgesteuerte Valenz-Skalierung.

---

## 1. Systemarchitektur & Repository-Aufbau

```mermaid
flowchart LR
    A["Audio (16 kHz Mono)"] --> P["Modul 1a: preprocessing<br/>Kausale Normalisierung, VAD,<br/>1-s-Segmente"]
    P --> F["Modul 1b: features<br/>88 eGeMAPSv02 + 52 librosa"]
    P --> L["Modul 2: linguistic<br/>faster-whisper +<br/>german-sentiment-bert"]
    F --> PR["Modul 3: prosodic<br/>Random Forest"]
    F --> SP["Modul 4: spectral<br/>StandardScaler + MLP"]
    F --> VQ["Modul 5: voice_quality<br/>StandardScaler + kalibr. SVM"]
    PR --> FU1["Modul 6 (Stufe 1): Akustische Fusion<br/>Entropiegewichtung + EMA-Verlauf<br/>+ Entscheidungsbaum / EMA"]
    SP --> FU1
    VQ --> FU1
    FU1 --> FU2["Modul 6 (Stufe 2):<br/>Entropie-/sicherheitsgesteuerte<br/>Valenz-Skalierung"]
    L --> FU2
    FU2 --> E["Segment-Emotion &<br/>Äußerungsentscheidung<br/>(mean / last / last5 / voting)"]
```

### Verzeichnisstruktur

```text
.
├── run.py                          # Laufzeit-CLI: Emotionserkennung auf Audiodateien (simuliertes Streaming)
├── requirements.txt                # Python-Abhängigkeiten der Pipeline
├── ser/                            # Gemeinsame Kernbibliothek (Training + Laufzeit)
│   ├── config.py                   # Zentrale Konfiguration (Pfade, Segmentierung, Labels, Augmentation, Fusion)
│   ├── preprocessing.py            # Modul 1a: Laden, kausale Peak-Normalisierung, VAD, Segmentierung
│   ├── features.py                 # Modul 1b: 140 Merkmale (88 eGeMAPSv02-Functionals + 52 librosa-Merkmale)
│   ├── modules/
│   │   ├── base.py                 # Basisklasse BaseModule (Regex-Spaltenwahl, fit, predict_proba, save/load)
│   │   ├── linguistic.py           # Modul 2: Inkrementelles STT (faster-whisper) + deutsches Sentiment
│   │   ├── prosodic.py             # Modul 3: F0, Loudness, Rhythmus, RMS, ZCR -> Random Forest
│   │   ├── spectral.py             # Modul 4: MFCC 1–13, Formanten F1–F3, Contrast, Flux -> MLP
│   │   └── voice_quality.py        # Modul 5: Jitter, Shimmer, HNR, H1-H2/A3, Alpha/Hammarberg -> kalibr. SVM
│   ├── fusion.py                   # Modul 6: TemporalSmoother + zweistufige Late Fusion (FusionModule)
│   └── pipeline.py                 # Laufzeit-Orchestrierung (SERPipeline, decide, decide_all)
├── training/                       # Offline-Training, Augmentation und Standard-Evaluation
│   ├── augmentation.py             # 9 Signal-Augmentationen + 5-%-Gauß-Merkmalsaugmentation
│   ├── dataset.py                  # Indexierung (Emo-DB / OOD-CSVs) sowie Feature- & Linguistik-Caching
│   ├── train.py                    # Training aller paralinguistischen Module + Fusion -> models/
│   └── evaluate.py                 # LOSO-Evaluation (Emo-DB) und Out-of-Domain-Tests -> results/
├── scripts/                        # [KI-GENERIERTE HILFSSKRIPTE] Datenbau, Tuning, Sweeps & Thesis-Export
│   ├── ood_utils.py                # Regelbasierte Textmarker- und Geschlechts-Normalisierung für OOD
│   ├── build_ood_*.py              # Erzeugung von ood_concordant.csv, ood_conflict_stress.csv, ood_paired.csv
│   ├── tune_modules.py             # Hyperparameter-Tuning der 3 Akustik-Module (1-SE-Varianten)
│   ├── tune_fusion.py              # Hyperparameter-Tuning der Fusionsbäume + Alpha-Vergleich
│   ├── sweep_variants.py           # System-Sweep über 108/648 Varianten, Hops, Rauschen & OOD
│   ├── eval_external_noise.py      # Abschnitt 1.6: Rauschempfindlichkeit mit externem Störgeräusch
│   ├── export_reference_models.py  # Export & Smoke-Test der 7 finalen Referenzmodelle nach models/
│   ├── evaluate_plan_structured.py # Gesamtauswertung 1.1–1.6 & 2.1–2.5 (CSVs, LaTeX, Plots)
│   ├── export_thesis_tables.py     # Druckfertiger Export aller 26 LaTeX-booktabs-Tabellen (inkl. Anhang)
│   └── export_thesis_plots.py      # Reproduzierbarer Export aller 14 Ergebnis-Grafiken (Vektor-PDF)
├── data/                           # Leichtgewichtige Index- & Annotations-CSVs (Audiodaten per Download)
│   ├── ood_concordant.csv          # OOD-Haupttestset (basis-global-emotions: strict + extended)
│   ├── ood_conflict_stress.csv     # OOD-Konfliktset (neutrale Stimme + emotionaler Text, n=90)
│   ├── ood_paired.csv              # OOD-Paarvergleich (neutral / medium / full je Satzserie)
│   ├── basis-global-emotions/
│   │   ├── annotations.csv         # Metadaten des deutschen OOD-Datensatzes
│   │   └── wavs/                   # [externer Download] WAV-Dateien von basis-global-emotions
│   ├── emodb/                      # [externer Download] 535 WAV-Dateien der Berliner Emo-DB
│   └── Eigene_Noise/               # [externer Download] training_noise.wav & test_noise.wav
├── results/                        # Reproduzierte Auswertungsergebnisse (im Repository enthalten)
│   ├── sweep_variants.csv          # Vollständige Sweep-Rohdaten
│   ├── tuning/                     # GridSearch-Ergebnisse und abgeleitete Varianten (variants_*.json)
│   ├── tables/                     # CSV- und LaTeX-Tabellen (.csv / .tex)
│   └── plots/                      # Alle 14 Ergebnis-Grafiken (.pdf / .png)
├── models/                         # [externer Download oder Training] 7 Referenzmodelle (ref_01_* .. ref_07_*)
└── cache/                          # [externer Download oder Rebuild] Gecachte Parquet- & NPZ-Archive
```

> **Trennung von Training und Laufzeit:** `run.py` und `ser/pipeline.py` laden ausschließlich fertige Modelle aus `models/`. Training, Datenaugmentation und Evaluation liegen getrennt in `training/`. Beide Teile greifen auf exakt denselben Vorverarbeitungs- und Feature-Code in `ser/` zu, sodass Trainings- und Laufzeitmerkmale identisch berechnet werden.

---

## 2. Installation & externe Daten (WAVs, Modelle, Caches)

### 2.1 Python-Umgebung einrichten

Referenzumgebung der Arbeit ist **Python 3.14.4** (kompatibel ab Python 3.11+). Die Installation erfolgt im Wurzelverzeichnis dieses Repositories:

```bash
python -m venv venv
source venv/bin/activate

# Optional für reine CPU-Systeme (empfohlen vor requirements.txt):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2.2 Download von Audiodaten, Referenzmodellen und Feature-Caches

Um das Git-Repository kompakt und übersichtlich zu halten, werden die großen Binärdaten (`models/`, `cache/` sowie alle `.wav`-Audiodateien unter `data/`) separat über einen externen Download-Link bereitgestellt:

> **Externes Daten-, Modell- und Cache-Paket:** https://tubcloud.tu-berlin.de/s/LXedZoZDmqPBKtX

Nach dem Herunterladen und Entpacken direkt in das Wurzelverzeichnis dieses Repositories müssen folgende Ordner vorliegen:

| Ordner | Inhalt | Benötigt für |
|---|---|---|
| `models/ref_01_*` … `ref_07_*` | Die 7 vortrainierten Referenzmodelle (`*.joblib` + `model_config.json`) | Direkte Inferenz (`run.py`), OOD-Evaluation (`training.evaluate ood`) |
| `data/emodb/` | 535 WAV-Aufnahmen der Berliner Emo-DB | Eigenes Training (`training.train`), LOSO-Evaluation, Smoke-Tests |
| `data/basis-global-emotions/wavs/` | Deutsche OOD-Aufnahmen passend zu `ood_*.csv` | OOD-Inferenz und Neuberechnung der OOD-Caches |
| `data/Eigene_Noise/` | `training_noise.wav` und `test_noise.wav` | Rauschaugmentation und Abschnitt 1.6 (`eval_external_noise.py`) |
| `cache/` | Vorberechnete Parquet-Tabellen, LOSO-/OOF-`.npz`-Archive und `base_models/` | Schnelle Reproduktion von Sweeps, Tabellen und Grafiken ohne mehrstündiges Neutraining |

*(Hinweis: Für den Einsatz von `Modul 2 (Linguistik)` lädt `faster-whisper` bzw. `transformers` beim ersten Aufruf automatisch das Whisper-`base`-Modell sowie `oliverguhr/german-sentiment-bert` herunter, sofern noch nicht im lokalen Hugging-Face-Cache vorhanden.)*

---

## 3. Die 7 exportierten Referenzmodelle (`models/`)

Aus den systematischen Parameter-Sweeps (`scripts/sweep_variants.py`) wurden sieben Referenzkonfigurationen exportiert (`scripts/export_reference_models.py`). Im Variantencode stehen `P`, `S`, `V` für *Prosodic*, *Spectral*, *Voice Quality* und `F` für *Fusion* mit den Stufen **K** (`konservativ`), **O** (`cv_optimum`), **E** (`expressiv`) und **EMA** (trainingsfreie EMA-Glättung):

| `model_id` | Kurzname | Variantencode | `hop_sec` | `alpha` | Rolle in der Arbeit |
|---|---|---|---:|---:|---|
| `ref_01_baseline` | Baseline | `PO_SO_VO_FO` | 0,50 s | 0,2 | System-Standard (Baseline für 1.6 und 2.1–2.5) |
| `ref_02_emo_tree_orig` | TopEmo Tree (Orig) | `PE_SO_VO_FK` | 0,50 s | 0,8 | Stärkster Fusionsbaum auf Emo-DB Original (1.5) |
| `ref_03_emo_tree_noise` | TopEmo Tree (Noise) | `PE_SE_VK_FK` | 0,25 s | 0,2 | Stärkster Fusionsbaum auf Emo-DB `noise_10db` (1.5) |
| `ref_04_emo_ema_orig` | TopEmo EMA (Orig) | `PE_SK_VO_FEMA` | 0,50 s | 0,8 | Stärkste EMA-Fusion auf Emo-DB Original (1.5) |
| `ref_05_emo_ema_noise` | TopEmo EMA (Noise) | `PO_SK_VO_FEMA` | 0,25 s | 0,2 | Stärkste EMA-Fusion auf Emo-DB `noise_10db` (1.5) |
| `ref_06_ood_noling` | TopOOD (ohne Ling.) | `PO_SE_VE_FO` | 0,75 s | 0,2 | Bester OOD-Schnitt (`strict` & `extended`) ohne Linguistik (2.1) |
| `ref_07_ood_ling` | TopOOD (mit Ling.) | `PK_SE_VO_FO` | 0,25 s | 0,8 | Bester OOD-Schnitt (`strict` & `extended`) mit Linguistik (2.2) |

---

## 4. Bedienung (CLI & Python-API)

Alle Befehle werden im Repository-Wurzelverzeichnis (Ordner mit `run.py`) ausgeführt.

### 4.1 Emotionserkennung auf einer Audiodatei (`run.py`)

```bash
# Standardlauf (nutzt automatisch models/ref_01_baseline, falls models/*.joblib in Unterordnern liegen)
python run.py data/emodb/03a01Fa.wav

# Gezieltes Referenzmodell auswählen (hop_sec wird automatisch aus model_config.json gelesen)
python run.py data/emodb/03a01Fa.wav --model-dir models/ref_07_ood_ling --details

# Einzelne Module deaktivieren (z.B. rein paralinguistisch ohne STT/Sentiment)
python run.py data/emodb/03a01Fa.wav --disable linguistic
python run.py data/emodb/03a01Fa.wav --disable linguistic voice_quality --hop 0.5
```

Die Audiodatei wird als simulierter Stream Segment für Segment ausgewertet. Am Ende gibt `run.py` die Gesamtauswertung nach allen vier Entscheidungsregeln aus (`mean`: gemittelte Segment-Konfidenzen, `last`: letztes Segment, `last5`: Mittelwert der letzten 5 Segmente, `voting`: Mehrheitsentscheid mit Konfidenz-Tie-Break).

**Verwendung über die Python-API:**

```python
from ser.pipeline import SERPipeline

pipe = SERPipeline(model_dir="models/ref_07_ood_ling", disabled=())
emotion, proba, segments = pipe.predict_file("data/emodb/03a01Fa.wav", hop_sec=0.25, rule="mean")
print(emotion, proba.max())
```

### 4.2 Eigenes Training (`training.train`)

```bash
# Standard-Training auf Emo-DB -> speichert *.joblib in models/
python -m training.train

# Feature-Cache (cache/emodb_features_hop*.parquet) bei Bedarf neu aufbauen
python -m training.train --rebuild

# Individuelle Varianten-Kombination trainieren und in einen eigenen Ordner speichern
python -m training.train \
  --prosodic-variant konservativ \
  --spectral-variant expressiv \
  --vq-variant cv_optimum \
  --fusion-variant cv_optimum \
  --hop 0.25 --alpha 0.8 \
  --model-dir models/custom_run
```

### 4.3 Gezielte Einzel-Evaluation (`training.evaluate`)

```bash
# Einzelmodule im Emo-DB Leave-One-Speaker-Out (LOSO)
python -m training.evaluate loso --module prosodic --variant konservativ
python -m training.evaluate loso --module spectral --variant konservativ
python -m training.evaluate loso --module voice_quality --variant cv_optimum

# Gesamtsystem (LOSO), optional mit Rausch-Test oder externer Rauschdatei
python -m training.evaluate loso --module fusion --variant cv_optimum --rules mean last last5 voting
python -m training.evaluate loso --module fusion --test-aug noise_10db
python -m training.evaluate loso --module fusion --noise-wav data/Eigene_Noise/test_noise.wav --snr-db 10

# Out-of-Domain-Auswertung auf den vorbereiteten OOD-CSVs
python -m training.evaluate ood --index data/ood_concordant.csv --model-dir models/ref_06_ood_noling --disable linguistic
python -m training.evaluate ood --index data/ood_concordant.csv --model-dir models/ref_07_ood_ling
python -m training.evaluate ood --index data/ood_conflict_stress.csv --model-dir models/ref_07_ood_ling
python -m training.evaluate ood --index data/ood_paired.csv --model-dir models/ref_07_ood_ling
```

### 4.4 Reproduktion der Gesamtauswertung, Tabellen und Plots (`scripts/`)

Sofern `cache/`, `data/` und `results/sweep_variants.csv` vorliegen, lassen sich alle Ergebnisse der Arbeit schrittweise reproduzieren:

```bash
# 1. (Optional) OOD-Index-CSVs aus basis-global-emotions/annotations.csv neu generieren
python -m scripts.build_ood_concordant
python -m scripts.build_ood_conflict_stress
python -m scripts.build_ood_paired

# 2. (Optional) Hyperparameter-Tuning (1-SE-Varianten) & Voll-Sweep
python -m scripts.tune_modules --hop 0.5
python -m scripts.tune_fusion --hop 0.5 --folds 5
python -m scripts.sweep_variants --resume

# 3. (Optional) Externe Rauschprüfung (1.6) & Referenzmodelle exportieren + testen
python -m scripts.eval_external_noise
python -m scripts.export_reference_models

# 4. Strukturierte Gesamtauswertung (1.1–1.6 & 2.1–2.5)
python -m scripts.evaluate_plan_structured

# 5. Druckfertige LaTeX-Tabellen (26 .tex-Dateien inkl. Anhang) und Vektor-Plots (14 .pdf-Grafiken)
python -m scripts.export_thesis_tables --out-dir results/tables
python -m scripts.export_thesis_plots --out-dir results/plots --with-png
```

---

## 5. Fachlicher Aufbau der Module

| Modul | Datei(en) | Funktionsweise |
|---|---|---|
| **1a Vorverarbeitung** | [`ser/preprocessing.py`](ser/preprocessing.py) | Lädt Audio in 16 kHz Mono (`load_audio`), führt eine kausale Pegel-Normalisierung mittels laufendem Maximum (`running_peak`, 0,9-Decay) durch, filtert stille Fenster via energiebasierter VAD (`VAD_TOP_DB = 30`, `MIN_VOICED_RATIO = 0.3`) und zerlegt das Signal in überlappende 1-s-Fenster (`HOP_SEC`). |
| **1b Feature-Extraktion** | [`ser/features.py`](ser/features.py) | Extrahiert einmalig pro Segment **140 Merkmale**: 88 eGeMAPSv02-Functionals (`opensmile`) plus 52 `librosa`-Merkmale (`lr_`-Präfix: MFCC 1–13, Spectral Contrast 1–7, Flux, RMS, ZCR, Centroid, Bandwidth, Rolloff jeweils als Mittelwert & Std). |
| **2 Linguistik** | [`ser/modules/linguistic.py`](ser/modules/linguistic.py) | Puffert Audio inkrementell bis `LING_MIN_CHUNK_SEC = 2.5 s` (Restpuffer `0.8 s`), transkribiert mit `faster-whisper` (`base`, int8, CPU) und bewertet das kumulative Transkript mit `oliverguhr/german-sentiment-bert` auf `["positiv", "neutral", "negativ"]`. |
| **3 Prosodie** | [`ser/modules/prosodic.py`](ser/modules/prosodic.py) | Random Forest (`n_estimators=300`, `class_weight="balanced"`) auf F0-Semitönen, Loudness, `lr_rms_`, `VoicedSegmentsPerSec`, `MeanUnvoicedSegmentLength` und `lr_zcr_`. |
| **4 Spektral** | [`ser/modules/spectral.py`](ser/modules/spectral.py) | `StandardScaler` + `MLPClassifier` (`early_stopping=True`) auf `lr_mfcc`, Formanten F1–F3, `lr_centroid_`, `lr_bandwidth_`, `lr_contrast` und `lr_flux_`. |
| **5 Voice Quality** | [`ser/modules/voice_quality.py`](ser/modules/voice_quality.py) | `StandardScaler` + 3-Fold-kalibrierte RBF-SVM (`CalibratedClassifierCV`) auf Jitter, Shimmer, HNR, `logRelF0-H1-H2/A3`, `hammarbergIndex` und `alphaRatio`. |
| **6 Late Fusion** | [`ser/fusion.py`](ser/fusion.py) | **Stufe 1:** Entropiegewichteter Mittelwert der drei Akustik-Module + kausale EMA-Historie (`TemporalSmoother`, optionaler Pausen-Reset `SMOOTHING_PAUSE_SEC = 1.5 s`) -> Decision Tree (`konservativ`/`cv_optimum`/`expressiv`) oder trainingsfreie `ema`-Mischung. **Stufe 2:** Multiplikative Skalierung anhand akustischer Entropie und linguistischer Konfidenz (`LING_MAX_WEIGHT = 0.35`). |
| **Augmentation** | [`training/augmentation.py`](training/augmentation.py) | 9 Signal-Augmentationen (`noise_20db`, `noise_10db`, `noise_sample`, `pitch_up/down`, `slow/fast`, `shift`, `mic_sim`) sowie 5-%-Gauß-Rauschen auf unaugmentierten Merkmalen (`augment_features`). |

---

## 6. Übersicht der KI-generierten Hilfsskripte (`scripts/`)

Alle Dateien im Ordner `scripts/` sind im jeweiligen Dateikopf ausdrücklich mit `[KI-GENERIERTES HILFSSKRIPT]` gekennzeichnet. Sie unterstützen Datenvorbereitung, Hyperparameter-Suche, Auswertung und Export und greifen ausschließlich auf die Kernpipeline in `ser/` und `training/` zurück:

| Skript | Aufgabe |
|---|---|
| [`scripts/ood_utils.py`](scripts/ood_utils.py) | Regelbasierte Erkennung emotionaler Textmarker (ohne Aufruf des Sentiment-Modells) und Geschlechts-Mapping |
| [`scripts/build_ood_concordant.py`](scripts/build_ood_concordant.py) | Erstellung von `data/ood_concordant.csv` (`strict` + `extended` + echt neutrale Aufnahmen) |
| [`scripts/build_ood_conflict_stress.py`](scripts/build_ood_conflict_stress.py) | Erstellung von `data/ood_conflict_stress.csv` (neutrale Stimme bei emotionalem Text) |
| [`scripts/build_ood_paired.py`](scripts/build_ood_paired.py) | Erstellung von `data/ood_paired.csv` (vollständige 3er-Takes: `neutral`, `medium`, `full`) |
| [`scripts/tune_modules.py`](scripts/tune_modules.py) | `GridSearchCV` + 1-SE-Ableitung der Varianten `konservativ`, `cv_optimum`, `expressiv` für Module 3–5 |
| [`scripts/tune_fusion.py`](scripts/tune_fusion.py) | Tuning der Fusionsbaum-Varianten und EMA-Alpha-Stufen auf OOF-Konfidenzen |
| [`scripts/sweep_variants.py`](scripts/sweep_variants.py) | Hochgeschwindigkeits-Sweep über alle Modell-, Hop-, Alpha-, Rausch- und OOD-Konfigurationen |
| [`scripts/eval_external_noise.py`](scripts/eval_external_noise.py) | LOSO-Rauschempfindlichkeit (Clean, 20 dB, 10 dB, 5 dB) mit `data/Eigene_Noise/test_noise.wav` |
| [`scripts/export_reference_models.py`](scripts/export_reference_models.py) | Export und End-to-End-Smoke-Test der 7 finalen Referenzmodelle nach `models/` |
| [`scripts/evaluate_plan_structured.py`](scripts/evaluate_plan_structured.py) | Reproduktion der strukturierten Auswertungen 1.1–1.6 und 2.1–2.5 (Tabellen + Plots) |
| [`scripts/export_thesis_tables.py`](scripts/export_thesis_tables.py) | Formatierter Export der 26 LaTeX-`booktabs`-Tabellen (inkl. Anhang) aus `results/tables/*.csv` |
| [`scripts/export_thesis_plots.py`](scripts/export_thesis_plots.py) | Reproduzierbarer Export der 14 Ergebnis-Grafiken (Vektor-PDFs / optionale PNGs) |

---

