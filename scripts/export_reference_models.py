# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Exportiert die 7 finalen Referenzmodelle nach `Pipeline/models/` aus gecachten Basismodellen & OOF-Konfidenzen."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.fusion import FusionModule  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from ser.pipeline import SERPipeline, decide  # noqa: E402
from ser.preprocessing import load_audio  # noqa: E402
from training.dataset import load_emodb_features  # noqa: E402

OBSOLETE_MODEL_DIRS: tuple[str, ...] = (
    "ref_ema_a08",
    "ref_tree_a08",
    "ref_last5_a05",
    "ref_last_h025_a02",
)

REFERENCE_ROSTER: list[dict[str, Any]] = [
    {
        "model_id": "ref_01_baseline",
        "short_name": "Baseline",
        "variant_id": "PO_SO_VO_FO",
        "variants": {"prosodic": "cv_optimum", "spectral": "cv_optimum", "voice_quality": "cv_optimum"},
        "fusion_variant": "cv_optimum",
        "hop_sec": 0.5,
        "alpha": 0.2,
        "role": "System-Standard (Baseline ab 1.6 und 2.1–2.5)",
    },
    {
        "model_id": "ref_02_emo_tree_orig",
        "short_name": "TopEmo Tree (Orig)",
        "variant_id": "PE_SO_VO_FK",
        "variants": {"prosodic": "expressiv", "spectral": "cv_optimum", "voice_quality": "cv_optimum"},
        "fusion_variant": "konservativ",
        "hop_sec": 0.5,
        "alpha": 0.8,
        "role": "Top 4 Emo: Stärkster Fusionsbaum auf Emo-DB Original (1.5)",
    },
    {
        "model_id": "ref_03_emo_tree_noise",
        "short_name": "TopEmo Tree (Noise)",
        "variant_id": "PE_SE_VK_FK",
        "variants": {"prosodic": "expressiv", "spectral": "expressiv", "voice_quality": "konservativ"},
        "fusion_variant": "konservativ",
        "hop_sec": 0.25,
        "alpha": 0.2,
        "role": "Top 4 Emo: Stärkster Fusionsbaum auf Emo-DB noise_10db (1.5)",
    },
    {
        "model_id": "ref_04_emo_ema_orig",
        "short_name": "TopEmo EMA (Orig)",
        "variant_id": "PE_SK_VO_FEMA",
        "variants": {"prosodic": "expressiv", "spectral": "konservativ", "voice_quality": "cv_optimum"},
        "fusion_variant": "ema",
        "hop_sec": 0.5,
        "alpha": 0.8,
        "role": "Top 4 Emo: Stärkste EMA-Fusion auf Emo-DB Original (1.5)",
    },
    {
        "model_id": "ref_05_emo_ema_noise",
        "short_name": "TopEmo EMA (Noise)",
        "variant_id": "PO_SK_VO_FEMA",
        "variants": {"prosodic": "cv_optimum", "spectral": "konservativ", "voice_quality": "cv_optimum"},
        "fusion_variant": "ema",
        "hop_sec": 0.25,
        "alpha": 0.2,
        "role": "Top 4 Emo: Stärkste EMA-Fusion auf Emo-DB noise_10db (1.5)",
    },
    {
        "model_id": "ref_06_ood_noling",
        "short_name": "TopOOD (ohne Ling.)",
        "variant_id": "PO_SE_VE_FO",
        "variants": {"prosodic": "cv_optimum", "spectral": "expressiv", "voice_quality": "expressiv"},
        "fusion_variant": "cv_optimum",
        "hop_sec": 0.75,
        "alpha": 0.2,
        "role": "Top OOD (2.1): Bester OOD-Schnitt (strict & extended) ohne Linguistik",
    },
    {
        "model_id": "ref_07_ood_ling",
        "short_name": "TopOOD (mit Ling.)",
        "variant_id": "PK_SE_VO_FO",
        "variants": {"prosodic": "konservativ", "spectral": "expressiv", "voice_quality": "cv_optimum"},
        "fusion_variant": "cv_optimum",
        "hop_sec": 0.25,
        "alpha": 0.8,
        "role": "Top OOD m.L. (2.2): Bester OOD-Schnitt (strict & extended) mit Linguistik",
    },
]


def export_all_models() -> None:
    """Entfernt veraltete Referenzordner und exportiert alle 7 finalen Referenzmodelle nach `Pipeline/models/`."""
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for old_name in OBSOLETE_MODEL_DIRS:
        old_dir = C.MODEL_DIR / old_name
        if old_dir.is_dir():
            shutil.rmtree(old_dir)
            print(f"[cleanup] veralteten Modellordner entfernt: {old_dir.name}")

    # Gecachte Emo-DB-Featuretabellen & OOF-Archive pro hop_sec nur 1x laden
    hop_cache: dict[float, tuple[Any, dict[str, np.ndarray]]] = {}
    for spec in REFERENCE_ROSTER:
        hop = spec["hop_sec"]
        if hop not in hop_cache:
            df_emodb = load_emodb_features(hop_sec=hop)
            oof_path = C.CACHE_DIR / f"sweep_full_oof_hop{hop}_folds{C.FUSION_INNER_FOLDS}.npz"
            with np.load(oof_path) as npz:
                oof_data = {k: npz[k].astype(float) for k in npz.files}
            hop_cache[hop] = (df_emodb, oof_data)

        df_emodb, oof_data = hop_cache[hop]
        target_dir = C.MODEL_DIR / spec["model_id"]
        target_dir.mkdir(parents=True, exist_ok=True)

        # 1) Vortrainierte paralinguistische Basismodelle aus cache/base_models/hop<h>/ kopieren
        base_dir = C.CACHE_DIR / "base_models" / f"hop{hop}"
        for mod_name, var_name in spec["variants"].items():
            src_path = base_dir / f"{mod_name}_{var_name}.joblib"
            if not src_path.is_file():
                raise FileNotFoundError(f"Gecachtes Basismodell fehlt: {src_path}")
            mod_obj = joblib.load(src_path)
            mod_obj.save(target_dir)

        # 2) FusionModule auf OOF-Konfidenzen fitten (falls Baum) und speichern
        f_var = spec["fusion_variant"]
        fm = FusionModule(
            PARALINGUISTIC,
            use_linguistic=False,
            alpha=spec["alpha"],
            pause_sec=C.SMOOTHING_PAUSE_SEC,
            variant=f_var,
        )
        if f_var != "ema":
            probs_oof = {m: oof_data[f"{m}__{spec['variants'][m]}"] for m in PARALINGUISTIC}
            fm.fit(
                probs_oof,
                df_emodb["emotion"].to_numpy(),
                df_emodb["stream"].to_numpy(),
                times=df_emodb["t"].to_numpy(dtype=float),
            )
        fm.save(target_dir)

        meta = {
            "model_id": spec["model_id"],
            "short_name": spec["short_name"],
            "role": spec["role"],
            "variant_id": spec["variant_id"],
            "hop_sec": spec["hop_sec"],
            "variants": spec["variants"],
            "fusion_variant": f_var,
            "alpha": spec["alpha"],
            "pause_sec": C.SMOOTHING_PAUSE_SEC,
            "fusion_inner_folds": C.FUSION_INNER_FOLDS,
        }
        (target_dir / "model_config.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[export] {spec['model_id']:24s} | {spec['variant_id']:14s} | hop={hop:<4} | alpha={spec['alpha']}")


def smoke_test_models() -> None:
    """Lädt alle 7 exportierten Referenzmodelle via `SERPipeline` und prüft eine End-to-End-Inferenz."""
    wavs = sorted(C.EMODB_DIR.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"Keine Emo-DB-WAVs in {C.EMODB_DIR}")
    sample_wav = wavs[0]
    y = load_audio(sample_wav)

    for spec in REFERENCE_ROSTER:
        target_dir = C.MODEL_DIR / spec["model_id"]
        pipe = SERPipeline(model_dir=target_dir, disabled=("linguistic",), async_linguistic=False)
        res = list(pipe.stream(y, hop_sec=spec["hop_sec"]))
        emo, proba = decide(res, rule="mean")
        if emo not in C.LABELS or not np.isclose(np.sum(proba), 1.0, atol=1e-6):
            raise RuntimeError(f"Smoke-Test fehlgeschlagen für {spec['model_id']}: emo={emo}, sum={np.sum(proba)}")
        print(f"[smoke-ok] {spec['model_id']:24s} -> {sample_wav.name}: {emo} ({len(res)} Segmente)")


if __name__ == "__main__":
    export_all_models()
    smoke_test_models()
