"""Modul 5 – Voice Quality: Jitter, Shimmer, HNR und spektrale Steigung via kalibrierter SVM."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .. import config as C
from .base import BaseModule


class VoiceQualityModule(BaseModule):
    """Paralinguistischer Klassifikator für Stimmqualitäts- und Glottis-Parameter."""

    name = "voice_quality"

    features = [
        r"^jitterLocal",      # Perioden-zu-Perioden-Frequenzschwankung (Mittelwert, Std)
        r"^shimmerLocaldB",   # Perioden-zu-Perioden-Amplitudenschwankung (Mittelwert, Std)
        r"^HNRdBACF",         # Harmonics-to-Noise Ratio (Mittelwert, Std)
        r"^logRelF0-H1-H2",   # Amplitudendifferenz H1–H2 (Mittelwert, Std)
        r"^logRelF0-H1-A3",   # Amplitudendifferenz H1–A3 (Mittelwert, Std)
        r"^hammarbergIndex",  # Hammarberg-Index (Mittelwert, Std, stimmlos)
        r"^alphaRatio",       # Alpha-Ratio (Mittelwert, Std, stimmlos)
    ]

    # Hyperparameter-Varianten aus dem sprechergetrennten CV-Tuning (scripts/tune_modules.py)
    VARIANTS = {
        "konservativ": {"C": 0.1, "gamma": 0.01},  # UA=0.4119 ± 0.0491
        "cv_optimum": {"C": 1.0, "gamma": 0.01},   # UA=0.4263 ± 0.0581
        "expressiv": {"C": 10.0, "gamma": 0.1},    # UA=0.4056 ± 0.0375
    }

    def build_model(self) -> Pipeline:
        """Erzeugt eine `StandardScaler` + kalibrierte RBF-SVM-Pipeline gemäß gewählter Variante."""
        # Erhöhte cache_size und tolerantere Abbruchschwelle beschleunigen den Fit auf augmentierten Daten.
        svm = SVC(
            kernel="rbf",
            class_weight="balanced",
            cache_size=1000,
            tol=1e-2,
            random_state=C.SEED,
            **self.params,
        )
        # Nachträgliche 3-Fold-Kalibrierung liefert gut kalibrierte Konfidenzvektoren für die Fusion.
        return make_pipeline(StandardScaler(), CalibratedClassifierCV(svm, cv=3, ensemble=False))
