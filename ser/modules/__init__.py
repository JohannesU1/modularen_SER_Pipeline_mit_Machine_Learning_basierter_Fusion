"""Module 2–5 der SER-Pipeline.

`PARALINGUISTIC` bildet die zentrale Registry aller trainierbaren akustischen Klassifikatoren
(`prosodic`, `spectral`, `voice_quality`); `LinguisticModule` stellt das inkrementelle
Speech-to-Text- und Sentiment-Modul (Modul 2) bereit.
"""
from __future__ import annotations

from .base import BaseModule
from .linguistic import LinguisticModule
from .prosodic import ProsodicModule
from .spectral import SpectralModule
from .voice_quality import VoiceQualityModule

PARALINGUISTIC: dict[str, type[BaseModule]] = {
    m.name: m for m in (ProsodicModule, SpectralModule, VoiceQualityModule)
}
