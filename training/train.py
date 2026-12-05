"""Training aller paralinguistischen Module sowie der Late Fusion auf Emo-DB.

Speichert die trainierten Modelle (`*.joblib`) und `model_config.json` nach `models/`
(bzw. in ein über `--model-dir` gewähltes Zielverzeichnis).

Aufruf-Beispiele (im Ordner `Pipeline/`):
  python -m training.train [--emodb PFAD] [--rebuild]
  python -m training.train --variant konservativ --model-dir models/konservativ
  python -m training.train --prosodic-variant konservativ --spectral-variant optimum \\
      --vq-variant expressiv --fusion-variant optimum --alpha 0.2 --compare-csv results/train_compare.csv
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from ser import config as C
from ser.fusion import FusionModule
from ser.modules import PARALINGUISTIC
from ser.modules.base import BaseModule, normalize_variant
from training.augmentation import augment_features
from training.dataset import load_emodb_features

VARIANT_CHOICES: tuple[str, ...] = ("konservativ", "cv_optimum", "optimum", "expressiv")
FUSION_VARIANT_CHOICES: tuple[str, ...] = (*VARIANT_CHOICES, "ema")


def resolve_variants(
    variants: str | Mapping[str, str] | None = None,
    default: str | None = None,
) -> dict[str, str]:
    """Löst Modul-Varianten einheitlich zu `{modulname: normalisierte_variante}` auf."""
    base = normalize_variant(default)
    if variants is None:
        return {name: base for name in PARALINGUISTIC}
    if isinstance(variants, str):
        v = normalize_variant(variants)
        return {name: v for name in PARALINGUISTIC}
    return {name: normalize_variant(variants.get(name, base)) for name in PARALINGUISTIC}


def train_modules(
    df: pd.DataFrame,
    n_jobs: int = C.N_JOBS,
    variants: str | Mapping[str, str] | None = None,
) -> dict[str, BaseModule]:
    """Trainiert alle paralinguistischen Basismodule parallel auf `df` (inkl. Merkmals-Augmentation).

    Parameter:
        df: Feature-Tabelle (z. B. Emo-DB inkl. Signal-Augmentationen).
        n_jobs: Parallelisierungsgrad für `joblib`.
        variants: Optionale Varianten-Zuordnung pro Modul.

    Rückgabe:
        Dictionary `{modulname: trainiertes_modul}`.
    """
    v_map = resolve_variants(variants)
    df_aug = augment_features(df)
    items = list(PARALINGUISTIC.items())
    fitted = Parallel(n_jobs=n_jobs, verbose=1)(
        delayed(lambda cls, v, d: cls(variant=v).fit(d, d["emotion"]))(cls, v_map[name], df_aug)
        for name, cls in items
    )
    return dict(zip(PARALINGUISTIC.keys(), fitted))


def oof_probs(
    df: pd.DataFrame,
    n_folds: int = C.FUSION_INNER_FOLDS,
    n_jobs: int = C.N_JOBS,
    variants: str | Mapping[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Berechnet sprechergetrennte Out-of-Fold-Konfidenzen parallel über alle `(Fold, Modul)`-Paare.

    Verhindert Overfitting der nachgelagerten Fusionsschicht auf In-Sample-Konfidenzen.
    """
    v_map = resolve_variants(variants)
    splits = list(GroupKFold(n_splits=n_folds).split(df, groups=df["speaker"]))
    tasks = [
        (fold_idx, name, cls, v_map[name])
        for fold_idx in range(len(splits))
        for name, cls in PARALINGUISTIC.items()
    ]

    def _fit_predict(fold_idx: int, name: str, cls: type[BaseModule], var_name: str) -> tuple[int, str, np.ndarray]:
        tr, va = splits[fold_idx]
        tr_df = augment_features(df.iloc[tr])
        m = cls(variant=var_name).fit(tr_df, tr_df["emotion"])
        return fold_idx, name, m.predict_proba(df.iloc[va])

    results = Parallel(n_jobs=n_jobs, verbose=1)(delayed(_fit_predict)(*t) for t in tasks)
    probs = {name: np.zeros((len(df), len(C.LABELS))) for name in PARALINGUISTIC}
    for fold_idx, name, p in results:
        _, va = splits[fold_idx]
        probs[name][va] = p
    return probs


def module_probs(modules: Mapping[str, BaseModule], df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Berechnet Konfidenzmatrizen aller trainierten paralinguistischen Module für `df`."""
    return {name: m.predict_proba(df) for name, m in modules.items()}


def train_fusion(
    df: pd.DataFrame,
    n_jobs: int = C.N_JOBS,
    alpha: float = C.SMOOTHING_ALPHA,
    pause_sec: float | None = C.SMOOTHING_PAUSE_SEC,
    variant: str | None = None,
    variants: str | Mapping[str, str] | None = None,
    n_folds: int = C.FUSION_INNER_FOLDS,
    probs: dict[str, np.ndarray] | None = None,
) -> FusionModule:
    """Trainiert das `FusionModule` auf sprechergetrennten Out-of-Fold-Konfidenzen."""
    f_var = normalize_variant(variant or (variants.get("fusion") if isinstance(variants, Mapping) else None))
    fm = FusionModule(PARALINGUISTIC, alpha=alpha, pause_sec=pause_sec, variant=f_var)
    if f_var == "ema":
        return fm
    if probs is None:
        probs = oof_probs(df, n_folds=n_folds, n_jobs=n_jobs, variants=variants)
    return fm.fit(probs, df["emotion"], df["stream"], times=df["t"])


def train_all(
    df: pd.DataFrame,
    n_jobs: int = C.N_JOBS,
    alpha: float = C.SMOOTHING_ALPHA,
    pause_sec: float | None = C.SMOOTHING_PAUSE_SEC,
    variant: str | None = None,
    variants: str | Mapping[str, str] | None = None,
    n_folds: int = C.FUSION_INNER_FOLDS,
    return_oof: bool = False,
) -> tuple[dict[str, BaseModule], FusionModule] | tuple[dict[str, BaseModule], FusionModule, dict[str, np.ndarray]]:
    """Trainiert alle paralinguistischen Module sowie die Fusionsinstanz auf `df`.

    Rückgabe:
        `(modules, fusion)` oder bei `return_oof=True` `(modules, fusion, oof_probs)`.
    """
    modules = train_modules(df, n_jobs=n_jobs, variants=variants)
    f_var = normalize_variant(variant or (variants.get("fusion") if isinstance(variants, Mapping) else None))
    if f_var == "ema" and not return_oof:
        return modules, FusionModule(PARALINGUISTIC, alpha=alpha, pause_sec=pause_sec, variant="ema")
    probs = oof_probs(df, n_folds=n_folds, n_jobs=n_jobs, variants=variants)
    fusion = train_fusion(
        df,
        n_jobs=n_jobs,
        alpha=alpha,
        pause_sec=pause_sec,
        variant=f_var,
        variants=variants,
        n_folds=n_folds,
        probs=probs,
    )
    return (modules, fusion, probs) if return_oof else (modules, fusion)


def _oof_comparison_row(
    df: pd.DataFrame,
    probs: dict[str, np.ndarray],
    fusion_variant: str,
    alpha: float,
    pause_sec: float | None,
    n_folds: int,
    v_map: dict[str, str],
    hop_sec: float,
    model_dir: Path | None,
    elapsed_s: float,
) -> dict[str, Any]:
    """Berechnet sprechergetrennte OOF-Kennzahlen auf Original-Segmenten (`aug == 'none'`) für `--compare-csv`."""
    orig_mask = (df["aug"] == "none").to_numpy()
    y_all = df["emotion"].to_numpy()
    y_orig = y_all[orig_mask]

    row: dict[str, Any] = {
        "hop_sec": hop_sec,
        "prosodic_variant": v_map["prosodic"],
        "spectral_variant": v_map["spectral"],
        "vq_variant": v_map["voice_quality"],
        "fusion_variant": fusion_variant,
        "alpha": alpha,
        "pause_sec": pause_sec,
        "folds": n_folds,
        "n_orig_segments": int(orig_mask.sum()),
    }

    for name in PARALINGUISTIC:
        pred = np.array(C.LABELS)[probs[name][orig_mask].argmax(axis=1)]
        row[f"oof_{name}_UA"] = balanced_accuracy_score(y_orig, pred)
        row[f"oof_{name}_WA"] = accuracy_score(y_orig, pred)

    # Sprechergetrennte CV-Schätzung für die Fusion auf den OOF-Konfidenzen
    fm_tmp = FusionModule(
        PARALINGUISTIC, use_linguistic=False, alpha=alpha, pause_sec=pause_sec, variant=fusion_variant
    )
    if fusion_variant == "ema":
        fus_preds = np.array(C.LABELS)[
            fm_tmp.predict_proba(probs, df["stream"].to_numpy(), times=df["t"].to_numpy()).argmax(axis=1)
        ]
    else:
        X_meta = fm_tmp._features(probs, fm_tmp._batch_history(probs, df["stream"].to_numpy(), times=df["t"].to_numpy()))
        fus_preds = np.empty(len(df), dtype=object)
        for tr, va in GroupKFold(n_splits=n_folds).split(df, groups=df["speaker"]):
            clf = FusionModule(
                PARALINGUISTIC, use_linguistic=False, alpha=alpha, pause_sec=pause_sec, variant=fusion_variant
            ).model
            clf.fit(X_meta[tr], y_all[tr])
            fus_preds[va] = clf.predict(X_meta[va])

    pred_fus_orig = fus_preds[orig_mask].astype(str)
    row["oof_fusion_WA"] = accuracy_score(y_orig, pred_fus_orig)
    row["oof_fusion_UA"] = balanced_accuracy_score(y_orig, pred_fus_orig)
    row["oof_fusion_F1"] = f1_score(y_orig, pred_fus_orig, labels=C.LABELS, average="macro", zero_division=0)
    row["train_time_s"] = round(elapsed_s, 3)
    row["model_dir"] = str(model_dir) if model_dir is not None else ""
    return row


def main() -> None:
    """CLI-Einstiegspunkt zum Training der Gesamtpipeline auf Emo-DB."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emodb", default=C.EMODB_DIR, help="Ordner mit Emo-DB-WAVs")
    ap.add_argument("--hop", type=float, default=None, help="Hop-Länge in s (z.B. 0.25, 0.5, 0.75)")
    ap.add_argument("--rebuild", action="store_true", help="Feature-Cache neu erzeugen")
    ap.add_argument("--model-dir", type=Path, default=C.MODEL_DIR, help="Zielordner für trainierte *.joblib-Modelle")
    ap.add_argument("--no-save", action="store_true", help="Modelle nicht speichern (nur Training / CSV-Vergleich)")
    ap.add_argument(
        "--variant",
        choices=VARIANT_CHOICES,
        default=None,
        help="Globale Standard-Variante für alle Module + Fusion (überschreibbar je Modul)",
    )
    ap.add_argument("--prosodic-variant", choices=VARIANT_CHOICES, default=None, help="Variante für ProsodicModule")
    ap.add_argument("--spectral-variant", choices=VARIANT_CHOICES, default=None, help="Variante für SpectralModule")
    ap.add_argument(
        "--vq-variant",
        "--voice-quality-variant",
        dest="vq_variant",
        choices=VARIANT_CHOICES,
        default=None,
        help="Variante für VoiceQualityModule",
    )
    ap.add_argument("--fusion-variant", choices=FUSION_VARIANT_CHOICES, default=None, help="Variante für FusionModule")
    ap.add_argument("--alpha", type=float, default=C.SMOOTHING_ALPHA, help="EMA-Glättungsfaktor alpha")
    ap.add_argument(
        "--pause-sec",
        type=float,
        default=C.SMOOTHING_PAUSE_SEC,
        help="Pause-Reset in s (negativ = deaktiviert)",
    )
    ap.add_argument("--folds", type=int, default=C.FUSION_INNER_FOLDS, help="Sprecher-Folds für OOF-Konfidenzen")
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS, help="Parallelisierung (joblib)")
    ap.add_argument(
        "--compare-csv",
        type=Path,
        default=None,
        help="Optional: Pfad zu einer Vergleichs-CSV für Trainings-/OOF-Kennzahlen",
    )
    args = ap.parse_args()

    hop_sec = C.HOP_SEC if args.hop is None else args.hop
    pause_sec = None if args.pause_sec is not None and args.pause_sec < 0 else args.pause_sec
    v_map = resolve_variants(
        {
            k: v
            for k, v in {
                "prosodic": args.prosodic_variant,
                "spectral": args.spectral_variant,
                "voice_quality": args.vq_variant,
            }.items()
            if v is not None
        },
        default=args.variant,
    )
    fusion_variant = normalize_variant(args.fusion_variant or args.variant)

    df = load_emodb_features(args.emodb, args.rebuild, hop_sec=hop_sec)
    print(
        f"[train] {len(df)} Segmente, {df['speaker'].nunique()} Sprecher, hop={hop_sec}, "
        f"Varianten={v_map}, fusion={fusion_variant}, alpha={args.alpha}"
    )

    t0 = time.perf_counter()
    modules, fusion, probs = train_all(
        df,
        n_jobs=args.n_jobs,
        alpha=args.alpha,
        pause_sec=pause_sec,
        variant=fusion_variant,
        variants=v_map,
        n_folds=args.folds,
        return_oof=True,
    )
    elapsed = time.perf_counter() - t0

    if not args.no_save:
        args.model_dir.mkdir(parents=True, exist_ok=True)
        for m in [*modules.values(), fusion]:
            m.save(model_dir=args.model_dir)
        meta = {
            "hop_sec": hop_sec,
            "variants": v_map,
            "fusion_variant": fusion_variant,
            "alpha": args.alpha,
            "pause_sec": pause_sec,
            "fusion_inner_folds": args.folds,
            "train_time_s": round(elapsed, 3),
        }
        (args.model_dir / "model_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"[train] Modelle + Konfiguration gespeichert in {args.model_dir} ({elapsed:.1f}s)")

    if args.compare_csv is not None:
        row = _oof_comparison_row(
            df,
            probs,
            fusion_variant,
            args.alpha,
            pause_sec,
            args.folds,
            v_map,
            hop_sec,
            None if args.no_save else args.model_dir,
            elapsed,
        )
        args.compare_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(args.compare_csv, mode="a", header=not args.compare_csv.exists(), index=False)
        print(
            f"[train] Vergleichszeile angehängt an {args.compare_csv} "
            f"(OOF Fusion UA={row['oof_fusion_UA']:.3f}, WA={row['oof_fusion_WA']:.3f})"
        )


if __name__ == "__main__":
    main()
