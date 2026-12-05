"""Modul 1b – Feature-Extraktion pro Segment: openSMILE (eGeMAPSv02) und librosa.

Alle 140 Merkmale (88 eGeMAPSv02-Functionals + 52 `lr_`-Merkmale aus librosa) werden
einmalig pro Segment berechnet; die nachgelagerten Klassifikatoren wählen anschließend
ihre jeweiligen Spalten über reguläre Ausdrücke aus (`ser/modules/*.py`).

Hinweis zur Cache-Konsistenz: Merkmalsnamen sowie die STFT-Parameter (`N_FFT=512`,
`HOP=160`) müssen zwischen Feature-Cache (`cache/*.parquet`) und Laufzeit übereinstimmen.
"""
from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np
import opensmile

N_FFT: int = 512  # Fenstergröße der STFT in Samples (32 ms bei 16 kHz)
HOP: int = 160    # Hop-Länge der STFT in Samples (10 ms bei 16 kHz)


@lru_cache(maxsize=1)
def _smile() -> opensmile.Smile:
    """Erstellt die openSMILE-Instanz einmalig pro Prozess (auch in joblib-Workern)."""
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def opensmile_features(seg: np.ndarray, sr: int) -> dict[str, float]:
    """Extrahiert die 88 eGeMAPSv02-Functionals (F0, Loudness, Jitter, Shimmer, HNR, Formanten u. a.).

    Parameter:
        seg: Normalisiertes Audiosegment.
        sr: Abtastrate in Hz.

    Rückgabe:
        Dictionary `{merkmalsname: wert}`.
    """
    return _smile().process_signal(seg, sr).iloc[0].to_dict()


def librosa_features(seg: np.ndarray, sr: int) -> dict[str, float]:
    """Extrahiert ergänzende spektrale und energetische Merkmale (`lr_`-Präfix).

    Berechnet Mittelwert und Standardabweichung über das Segment für MFCC 1–13,
    Spectral Contrast (7 Bänder), Spectral Flux, RMS-Energie, Zero-Crossing-Rate,
    Spectral Centroid, Spectral Bandwidth und Spectral Rolloff.

    Parameter:
        seg: Normalisiertes Audiosegment.
        sr: Abtastrate in Hz.

    Rückgabe:
        Dictionary `{lr_merkmalsname: wert}` (52 Merkmale).
    """
    # Magnituden- und Power-Spektrum berechnen
    S = np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP))
    S_power = S ** 2

    # MFCC 1–13 auf Basis des Mel-Spektrogramms
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S_power, sr=sr))
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=13)

    # Spectral Flux & RMS-Energie
    flux_diff = np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))
    flux = np.concatenate([[0.0], flux_diff])
    rms = librosa.feature.rms(S=S, frame_length=N_FFT, hop_length=HOP)[0]

    # Zero-Crossing-Rate & Spektralform-Deskriptoren
    zcr = librosa.feature.zero_crossing_rate(y=seg, frame_length=N_FFT, hop_length=HOP)[0]
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP, roll_percent=0.85)[0]
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP, n_bands=6)

    feats: dict[str, float] = {
        f"lr_mfcc{i + 1}_{s}": float(v)
        for i in range(13)
        for s, v in (("mean", mfcc[i].mean()), ("std", mfcc[i].std()))
    }
    feats |= {
        f"lr_contrast{i + 1}_{s}": float(v)
        for i in range(contrast.shape[0])
        for s, v in (("mean", contrast[i].mean()), ("std", contrast[i].std()))
    }
    for name, arr in (
        ("flux", flux),
        ("rms", rms),
        ("zcr", zcr),
        ("centroid", centroid),
        ("bandwidth", bandwidth),
        ("rolloff", rolloff),
    ):
        feats[f"lr_{name}_mean"] = float(arr.mean())
        feats[f"lr_{name}_std"] = float(arr.std())
    return feats


def extract(seg: np.ndarray, sr: int) -> dict[str, float]:
    """Berechnet den vollständigen Merkmalsvektor (140 Merkmale) für ein Audiosegment.

    Parameter:
        seg: Normalisiertes Audiosegment.
        sr: Abtastrate in Hz.

    Rückgabe:
        Vereinigtes Feature-Dictionary `{merkmalsname: wert}`.
    """
    return opensmile_features(seg, sr) | librosa_features(seg, sr)
