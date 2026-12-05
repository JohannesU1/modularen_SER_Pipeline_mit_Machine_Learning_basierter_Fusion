"""Datenaugmentation (nur Training): Signal-Ebene (Rauschen, Pitch, Tempo, Shift, Bandpass)
und Merkmals-Ebene (Gaußsches Rauschen auf Original-Segmenten).

Hinweis zur Cache-Konsistenz: Parameter und Zufallsreihenfolge dieser Funktionen sind
deterministisch an `C.SEED` gekoppelt und bestimmen den Inhalt der gecachten
Feature-Tabellen (`cache/emodb_features_hop*.parquet`).
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from ser import config as C

META_DATA_FEATURES: list[str] = ["path", "file", "speaker", "gender", "emotion", "aug", "stream", "t"]


def add_noise(
    y: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    noise_path: Path | str | None = None,
) -> np.ndarray:
    """Überlagert ein Audiosignal mit weißem Rauschen oder einer Rausch-WAV bei festem SNR.

    Parameter:
        y: Einkanaliges Eingangssignal.
        snr_db: Gewünschtes Signal-Rausch-Verhältnis in dB.
        rng: NumPy-Zufallsgenerator für weißes Rauschen.
        noise_path: Optionaler Pfad zu einer Störgeräusch-Datei (`None` = weißes Rauschen).

    Rückgabe:
        Verrauschtes Audiosignal gleicher Länge.
    """
    if noise_path is None:
        noise = rng.standard_normal(len(y))
    else:
        noise = librosa.load(noise_path, sr=C.SR)[0]
        noise = np.resize(noise, len(y))  # Auf Signallänge wiederholen bzw. kürzen

    # Rauschleistung auf den Ziel-SNR skalieren
    power_signal = np.mean(y ** 2)
    power_noise = np.mean(noise ** 2) + 1e-12
    target_power_noise = power_signal / (10 ** (snr_db / 10))
    scale = np.sqrt(target_power_noise / power_noise)
    return y + scale * noise


def shift_audio(y: np.ndarray, sr: int, shift_sec: float) -> np.ndarray:
    """Verschiebt ein Audiosignal zeitlich nach rechts durch Voranstellen von Stille.

    Parameter:
        y: Einkanaliges Eingangssignal.
        sr: Abtastrate in Hz.
        shift_sec: Verschiebungsdauer in Sekunden (> 0 und kürzer als `y`).

    Rückgabe:
        Zeitlich verschobenes Signal.
    """
    shift = int(shift_sec * sr)
    if shift <= 0 or len(y) <= shift:
        raise ValueError(f"Shift is <= 0 or lager than audio duration shift:{shift} len:{len(y)}")
    return np.pad(y, (shift, 0))


def bandpass(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Wendet einen Butterworth-Bandpassfilter 4. Ordnung zur Mikrofon-/Telefon-Simulation an.

    Parameter:
        y: Einkanaliges Eingangssignal.
        sr: Abtastrate in Hz.
        low_hz: Untere Grenzfrequenz in Hz.
        high_hz: Obere Grenzfrequenz in Hz.

    Rückgabe:
        Bandbegrenztes Audiosignal.
    """
    order = 4
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def augment(y: np.ndarray, sr: int, name: str, seed: int = C.SEED) -> np.ndarray:
    """Führt eine in `C.AUGMENTATIONS` definierte Signal-Augmentation aus.

    Parameter:
        y: Einkanaliges Eingangssignal.
        sr: Abtastrate in Hz.
        name: Schlüssel aus `C.AUGMENTATIONS`.
        seed: Zufalls-Seed für reproduzierbares Rauschen.

    Rückgabe:
        Augmentiertes Audiosignal.
    """
    method, params = C.AUGMENTATIONS[name]
    if method == "noise":
        return add_noise(y, rng=np.random.default_rng(seed), **params)
    if method == "pitch":
        return librosa.effects.pitch_shift(y, sr=sr, **params)
    if method == "stretch":
        return librosa.effects.time_stretch(y, **params)
    if method == "shift":
        return shift_audio(y, sr, **params)
    if method == "bandpass":
        return bandpass(y, sr, **params)
    raise ValueError(f"Unbekannte Augmentation: {method}")


def augment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Dupliziert Original-Segmente (`aug == 'none'`) mit 5 % Gauß-Rauschen auf Merkmalsebene.

    Die Störung skaliert mit der Populations-Standardabweichung (`ddof=0`) der
    unaugmentierten Merkmale des jeweiligen Trainings-Splits (`aug='feat_gauss'`).

    Parameter:
        df: Feature-Tabelle eines Trainings-Splits.

    Rückgabe:
        Erweiterter DataFrame aus Eingangsdaten plus `feat_gauss`-Zeilen.
    """
    rng = np.random.default_rng(C.SEED)

    # Ausschließlich unveränderte Original-Segmente auf Merkmalsebene stören
    original = df[df["aug"] == "none"].copy()
    if original.empty:
        return df

    feature_cols = [c for c in df.columns if c not in META_DATA_FEATURES]
    std = original[feature_cols].std(ddof=0).fillna(0.0).to_numpy()

    # Additives Gauß-Rauschen mit Mittelwert 0 und 5 % der Merkmals-Standardabweichung
    noise = rng.normal(loc=0.0, scale=0.05 * std, size=(len(original), len(feature_cols)))
    original[feature_cols] = original[feature_cols].to_numpy() + noise

    original["aug"] = "feat_gauss"
    original["stream"] = original["file"] + "|feat_gauss"
    return pd.concat([df, original], ignore_index=True)
