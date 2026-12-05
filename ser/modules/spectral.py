"""Modul 4 – Spektral: MFCC 1–13, Formanten, Spektralform und Flux via MLP."""
from __future__ import annotations

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C
from .base import BaseModule


class SpectralModule(BaseModule):
    """Paralinguistischer Klassifikator für spektrale Hüllkurven- und Klangfarbenmerkmale."""

    name = "spectral"

    features = [
        r"^lr_mfcc",                                        # MFCC 1–13 (Mittelwert, Std)
        r"^F[123](frequency|bandwidth|amplitudeLogRelF0)",  # Formanten F1–F3: Frequenz, Bandbreite, Relativamplitude
        r"^lr_centroid_",                                   # Spektraler Schwerpunkt (Mittelwert, Std)
        r"^lr_bandwidth_",                                  # Spektrale Bandbreite (Mittelwert, Std)
        r"^lr_contrast",                                    # Spektraler Kontrast über 7 Bänder (Mittelwert, Std)
        r"^lr_flux_",                                       # Spektraler Fluss (Mittelwert, Std)
    ]

    # Hyperparameter-Varianten aus dem sprechergetrennten CV-Tuning (scripts/tune_modules.py)
    VARIANTS = {
        "konservativ": {"alpha": 0.1, "hidden_layer_sizes": (64, 32)},     # UA=0.5335 ± 0.0554
        "cv_optimum": {"alpha": 0.0001, "hidden_layer_sizes": (128, 64)},  # UA=0.5474 ± 0.0373
        "expressiv": {"alpha": 0.0001, "hidden_layer_sizes": (256, 128)},  # UA=0.5291 ± 0.0500
    }

    def build_model(self) -> Pipeline:
        """Erzeugt eine `StandardScaler` + `MLPClassifier`-Pipeline gemäß gewählter Variante."""
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(max_iter=500, early_stopping=True, random_state=C.SEED, **self.params),
        )
