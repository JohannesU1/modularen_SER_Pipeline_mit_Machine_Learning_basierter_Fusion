# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Etappe C6 – Hyperparameter-Tuning der akustischen Fusion (DecisionTree + Temporal Smoothing).

Methode
  * Lädt den Feature-Cache `emodb_features_hop<h>.parquet` (ohne Rebuild)
  * Berechnet Out-of-Fold-Konfidenzen (`oof_probs`) der 3 Akustik-Module einmalig und cached sie
    in `cache/oof_probs_hop<h>_folds<f>.npz`
  * Bewertet alle Kombinationen aus `alpha` (`SMOOTHING_ALPHAS`) und DecisionTree-Parametern
    (`max_depth`, `min_samples_leaf`, `criterion`, `class_weight`) per `GroupKFold(5)` über `speaker`:
      - Training:    alle Varianten der Train-Sprecher
      - Validierung: nur Original-Segmente (`aug == "none"`) der Val-Sprecher
      - Metrik:      Unweighted Accuracy (UA = `balanced_accuracy`) auf Segment-Ebene
  * Prüft zusätzlich je Baum, ob alle 7 Emotionen (inkl. `'Freude'`) als Blatt-Vorhersage vorkommen.

Ableitung der 3 Baum-Varianten (für das beste `alpha`)
  * `cv_optimum`  = bestes mittleres UA
  * `konservativ` = geringste Baumkapazität innerhalb der 1-Standardfehler-Regel (`UA >= best - SE`)
  * `expressiv`   = höchste Baumkapazität innerhalb derselben Toleranz

Aufruf (im Ordner `Pipeline/`):
  python -m scripts.tune_fusion [--hop 0.5] [--folds 5] [--pause-sec 1.5] [--rebuild-oof]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.fusion import FusionModule  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from training.dataset import load_emodb_features  # noqa: E402
from training.train import oof_probs  # noqa: E402

N_EVAL_SPLITS: int = 5
OUT_DIR: Path = C.RESULTS_DIR / "tuning"

TREE_GRID: dict[str, list[Any]] = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_leaf": [5, 10, 20, 40, 80, 150, 250],
    "criterion": ["gini", "entropy"],
    "class_weight": ["balanced", None],
}


def load_or_compute_oof(
    df: pd.DataFrame,
    hop_sec: float,
    n_folds: int,
    rebuild: bool = False,
    n_jobs: int = C.N_JOBS,
) -> dict[str, np.ndarray]:
    """Lädt gecachte OOF-Konfidenzen oder berechnet sie einmalig über `oof_probs()`."""
    cache_path = C.CACHE_DIR / f"oof_probs_hop{hop_sec}_folds{n_folds}.npz"
    if cache_path.exists() and not rebuild:
        print(f"[oof-cache] lade {cache_path}")
        data = np.load(cache_path)
        probs = {name: data[name] for name in PARALINGUISTIC}
        if all(len(v) == len(df) for v in probs.values()):
            return probs
        print("[oof-cache] Länge weicht ab -> berechne neu ...")
    print(f"[oof] berechne OOF-Konfidenzen (hop={hop_sec}, n_folds={n_folds}) ...")
    probs = oof_probs(df, n_folds=n_folds, n_jobs=n_jobs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **probs)
    print(f"[oof-cache] gespeichert in {cache_path}")
    return probs


def make_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Erstellt sprechergetrennte `GroupKFold`-Splits (Validierung nur auf Original-Segmenten)."""
    is_orig = (df["aug"] == "none").to_numpy()
    return [
        (tr, va[is_orig[va]])
        for tr, va in GroupKFold(n_splits=N_EVAL_SPLITS).split(df, groups=df["speaker"])
    ]


def tree_complexity(p: dict[str, Any]) -> float:
    """Berechnet ein Kapazitätsmaß für einen Entscheidungsbaum (`log2(depth) - log2(min_samples_leaf)`)."""
    depth = 32 if p["max_depth"] is None else p["max_depth"]
    return float(np.log2(depth) - np.log2(p["min_samples_leaf"]))


def pick_variants(res: pd.DataFrame) -> tuple[dict[str, pd.Series], float]:
    """Leitet `konservativ`, `cv_optimum` und `expressiv` per 1-SE-Regel ab."""
    best = res.loc[res["score"].idxmax()]
    se = float(best["std"] / np.sqrt(N_EVAL_SPLITS))
    cand = res[res["score"] >= best["score"] - se]

    def choose(pool: pd.DataFrame, lowest: bool) -> pd.Series:
        return pool.sort_values(["complexity", "score"], ascending=[lowest, False]).iloc[0]

    kons, expr = choose(cand, lowest=True), choose(cand, lowest=False)
    if kons.name == best.name and (lower := res[res["complexity"] < best["complexity"]]).size:
        kons = lower.loc[lower["score"].idxmax()]
    if expr.name == best.name and (higher := res[res["complexity"] > best["complexity"]]).size:
        expr = higher.loc[higher["score"].idxmax()]
    return {"konservativ": kons, "cv_optimum": best, "expressiv": expr}, se


def tune_for_folds(
    df: pd.DataFrame,
    hop_sec: float,
    n_folds: int,
    alphas: Sequence[float],
    pause_sec: float | None,
    rebuild_oof: bool,
    n_jobs: int,
) -> None:
    """Führt das GridSearch-Tuning der Fusionsbäume über alle `alphas` für `n_folds` durch."""
    probs = load_or_compute_oof(df, hop_sec, n_folds, rebuild=rebuild_oof, n_jobs=n_jobs)
    y = df["emotion"].to_numpy()
    streams = df["stream"].to_numpy()
    times = df["t"].to_numpy()
    splits = make_splits(df)

    combos = [dict(zip(TREE_GRID, vals)) for vals in itertools.product(*TREE_GRID.values())]
    rows: list[dict[str, Any]] = []

    def _eval_combo(X: np.ndarray, alpha: float, p: dict[str, Any]) -> dict[str, Any]:
        fold_scores: list[float] = []
        for tr, va in splits:
            clf = DecisionTreeClassifier(random_state=C.SEED, **p)
            clf.fit(X[tr], y[tr])
            fold_scores.append(balanced_accuracy_score(y[va], clf.predict(X[va])))

        # Voll-Fit zur Prüfung, ob alle 7 Emotionen (inkl. Freude) Blätter im Baum erhalten
        full_clf = DecisionTreeClassifier(random_state=C.SEED, **p).fit(X, y)
        leaf_preds = set(
            full_clf.classes_[np.argmax(full_clf.tree_.value[full_clf.tree_.children_left == -1, 0], axis=1)]
        )
        missing = sorted(set(C.LABELS) - leaf_preds)

        return {
            "alpha": alpha,
            **p,
            "score": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores)),
            "n_leaves": int(full_clf.get_n_leaves()),
            "missing_emotions": ",".join(missing),
            "complexity": tree_complexity(p),
            "params": p,
        }

    for alpha in alphas:
        fm = FusionModule(PARALINGUISTIC, alpha=alpha, pause_sec=pause_sec)
        X = fm._features(probs, fm._batch_history(probs, streams, times=times))
        rows.extend(Parallel(n_jobs=n_jobs)(delayed(_eval_combo)(X, alpha, p) for p in combos))

    res = pd.DataFrame(rows)
    best_alpha = float(res.loc[res["score"].idxmax(), "alpha"])

    # Varianten für das beste alpha ableiten (bevorzugt Bäume ohne fehlende Emotionen)
    sub = res[res["alpha"] == best_alpha].copy()
    complete = sub[sub["missing_emotions"] == ""]
    pool = complete if not complete.empty else sub
    variants, se = pick_variants(pool)

    res["variant"] = ""
    for v, row in variants.items():
        res.loc[row.name, "variant"] += (" " if res.loc[row.name, "variant"] else "") + v

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"fusion_hop{hop_sec}_folds{n_folds}.csv"
    table = res.drop(columns="params").sort_values("score", ascending=False)
    table.to_csv(csv_path, index=False)

    summary = {
        "hop": hop_sec,
        "fusion_inner_folds": n_folds,
        "pause_sec": pause_sec,
        "best_alpha": best_alpha,
        "alpha_comparison": {
            str(a): round(float(res[res["alpha"] == a]["score"].max()), 4) for a in alphas
        },
        "variants": {
            v: {
                "params": row["params"],
                "ua": round(float(row["score"]), 4),
                "std": round(float(row["std"]), 4),
                "n_leaves": int(row["n_leaves"]),
                "missing_emotions": row["missing_emotions"],
            }
            for v, row in variants.items()
        },
        "_se_toleranz": round(float(se), 4),
    }
    json_path = OUT_DIR / f"fusion_variants_hop{hop_sec}_folds{n_folds}.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n[tune_fusion] folds={n_folds} | best_alpha={best_alpha} | Alpha-Bestwerte: {summary['alpha_comparison']}")
    print(f"[tune_fusion] Top-8 (UA):\n{table.head(8).to_string(index=False)}")
    print(f"[tune_fusion] gespeichert in {csv_path} und {json_path}")
    print("\n# --- copy-paste für ser/fusion.py ---")
    print("VARIANTS = {")
    for v, row in variants.items():
        p_str = "{" + ", ".join(f'"{k}": {val!r}' for k, val in row["params"].items()) + "}"
        print(f'    "{v}": {p_str},  # UA={row["score"]:.4f} ± {row["std"]:.4f} (Blätter={row["n_leaves"]})')
    print("}")


def main() -> None:
    """CLI-Einstiegspunkt für das Hyperparameter-Tuning des Fusionsbaums."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hop", type=float, default=C.HOP_SEC, help="Hop des Feature-Caches (Default C.HOP_SEC)")
    ap.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[C.FUSION_INNER_FOLDS],
        help="FUSION_INNER_FOLDS (z.B. --folds 5 oder --folds 3 5)",
    )
    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=C.SMOOTHING_ALPHAS,
        help="EMA-Alpha-Werte (Default C.SMOOTHING_ALPHAS)",
    )
    ap.add_argument(
        "--pause-sec",
        type=float,
        default=C.SMOOTHING_PAUSE_SEC,
        help="Pause-Reset in s (negativ = deaktiviert)",
    )
    ap.add_argument("--rebuild-oof", action="store_true", help="OOF-Cache neu berechnen")
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    args = ap.parse_args()

    pause_sec = None if args.pause_sec is not None and args.pause_sec < 0 else args.pause_sec
    df = load_emodb_features(hop_sec=args.hop).reset_index(drop=True)
    print(
        f"[tune_fusion] hop={args.hop} | {len(df)} Segmente | {df['speaker'].nunique()} Sprecher | pause_sec={pause_sec}"
    )
    for n_folds in args.folds:
        tune_for_folds(df, args.hop, n_folds, args.alphas, pause_sec, args.rebuild_oof, args.n_jobs)


if __name__ == "__main__":
    main()
