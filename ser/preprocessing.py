"""Modul 1a – Vorverarbeitung: Laden, kausale Pegel-Normalisierung, VAD und Segmentierung.

Hinweis zur Cache-Konsistenz: Alle Vorverarbeitungsparameter (`min_peak`, `0.9`-Decay,
`VAD_TOP_DB`, `MIN_VOICED_RATIO` sowie Restsegment-Schwelle `0.1 * sr`) müssen zwischen
Offline-Feature-Extraktion und Live-/Streaming-Inferenz exakt übereinstimmen.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import librosa
import numpy as np

from . import config as C


def load_audio(path: Path | str, sr: int = C.SR) -> np.ndarray:
    """Lädt eine Audiodatei als einkanaliges Mono-Signal mit der Ziel-Abtastrate.

    Parameter:
        path: Pfad zur Audiodatei (z. B. WAV, FLAC).
        sr: Ziel-Abtastrate in Hz (Standard: `C.SR`).

    Rückgabe:
        Eindimensionales NumPy-Array mit den Audio-Samples.
    """
    return librosa.load(path, sr=sr, mono=True)[0]


def normalize(y: np.ndarray, running_peak: float) -> np.ndarray:
    """Normalisiert ein Audiosegment anhand des kausal mitgeführten Spitzenpegels.

    Parameter:
        y: Audiosegment.
        running_peak: Aktueller laufender Spitzenwert (>= `min_peak`).

    Rückgabe:
        Pegelnormalisiertes Audiosegment.
    """
    return y / running_peak


def vad(y: np.ndarray, ref: float) -> np.ndarray:
    """Berechnet eine energiebasierte Sprachaktivitätsmaske (Voice Activity Detection).

    Parameter:
        y: Audiosegment.
        ref: Referenzamplitude (laufender Spitzenpegel `running_peak`) für `top_db`.

    Rückgabe:
        Boolesche Maske pro Sample (`True` = Sprache, `False` = Stille).
    """
    mask = np.zeros(len(y), dtype=bool)
    for start, end in librosa.effects.split(y, top_db=C.VAD_TOP_DB, ref=ref):
        mask[start:end] = True
    return mask


def segment(
    y: np.ndarray,
    sr: int = C.SR,
    hop_sec: float | None = None,
) -> Iterator[tuple[float, np.ndarray, float]]:
    """Zerlegt das Audiosignal kausal in überlappende 1-s-Fenster mit VAD-Filterung.

    Fenster mit einem Sprachanteil unter `C.MIN_VOICED_RATIO` werden verworfen.
    Pausen *innerhalb* akzeptierter Fenster bleiben erhalten, damit Rhythmus- und
    Dauermerkmale korrekt extrahiert werden können.

    Parameter:
        y: Einkanaliges Audiosignal.
        sr: Abtastrate in Hz (Standard: `C.SR`).
        hop_sec: Optionale Schrittweite zwischen Fenstern in Sekunden (Standard: `C.HOP_SEC`).

    Yields:
        Tupel `(t_start, seg, voiced_ratio)` aus Startzeitpunkt in Sekunden,
        normalisiertem Segment-Array und erkanntem Sprachanteil `[0, 1]`.
    """
    min_peak = 0.05
    running_peak = min_peak
    hop_sec = C.HOP_SEC if hop_sec is None else hop_sec
    win, hop = int(C.SEGMENT_SEC * sr), int(hop_sec * sr)
    if hop <= 0:
        raise ValueError(f"hop_sec muss > 0 sein (erhalten: {hop_sec})")

    # Dateien unterhalb der Fensterlänge auf volle Segmentlänge mit Stille auffüllen
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))

    for start in range(0, len(y) - win + 1, hop):
        y_curr = y[start:start + win]
        if start != 0:
            running_peak = running_peak * 0.9
        running_peak = max(running_peak, np.max(np.abs(y_curr)), min_peak)
        mask = vad(y_curr, running_peak)
        ratio = mask.mean()
        if ratio >= C.MIN_VOICED_RATIO:
            y_curr = normalize(y_curr, running_peak)
            yield start / sr, y_curr, ratio

    # Abschließendes Restfenster am Dateiende berücksichtigen, falls Überhang >= 0,1 s
    rem = (len(y) - win) % hop
    if rem >= int(0.1 * sr):
        last_start = len(y) - win
        y_curr = y[last_start:len(y)]
        running_peak = running_peak * 0.9
        running_peak = max(running_peak, np.max(np.abs(y_curr)), min_peak)
        mask = vad(y_curr, running_peak)
        ratio = mask.mean()
        if ratio >= C.MIN_VOICED_RATIO:
            yield (last_start / sr, normalize(y_curr, running_peak), ratio)


def preprocess(
    y: np.ndarray,
    sr: int = C.SR,
    hop_sec: float | None = None,
) -> Iterator[tuple[float, np.ndarray, float]]:
    """Führt die vollständige Vorverarbeitung (kausale Normalisierung, VAD, Segmentierung) aus.

    Parameter:
        y: Einkanaliges Audiosignal.
        sr: Abtastrate in Hz.
        hop_sec: Optionale Schrittweite in Sekunden.

    Rückgabe:
        Iterator über `(t_start, segment, voiced_ratio)`.
    """
    return segment(y, sr, hop_sec=hop_sec)
