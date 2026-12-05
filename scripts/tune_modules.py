# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Etappe C5 – Hyperparameter-Tuning der 3 Akustik-Module (Prosodie / Spektral / Voice Quality).

Methode
  * Feature-Cache `emodb_features_hop<h>.parquet` (wird NICHT neu gebaut, falls vorhanden)
  * `GroupKFold(5)` über `speaker` -> sprechergetrennte Validierung
      - Training:    alle Varianten (Original + Signal-Augmentationen) der Train-Sprecher
      - Validierung: nur Original-Segmente (`aug == "none"`) der Val-Sprecher
  * `GridSearchCV` mit `scoring="balanced_accuracy"` (= UA), ohne Merkmals-Augmentation
  * SVM wird ohne Kalibrierung getunt (Kalibrierung ändert die Trennfläche nicht)

Ableitung der 3 Varianten je Modul
  * `cv_optimum`  = bestes mittleres UA
  * `konservativ` = geringste Modellkapazität innerhalb der 1-Standardfehler-Regel (`UA >= best - SE`)
  * `expressiv`   = höchste Modellkapazität innerhalb derselben Toleranz
  (Fällt eine Variante mit dem Optimum zusammen, wird die beste Konfiguration mit
   niedrigerer bzw. höherer Kapazität gewählt, damit die 3 Varianten unterscheidbar bleiben.)

Ausgabe
  `results/tuning/<modul>_hop<h>.csv`    – alle Kombinationen (UA, Std, Fit-Zeit, Kapazität)
  `results/tuning/variants_hop<h>.json`  – die 3 Varianten je Modul
  + copy-paste-fertiges `VARIANTS`-Dict für `ser/modules/<modul>.py`

Aufruf (im Ordner `Pipeline/`):
  python -m scripts.tune_modules [--hop 0.5] [--module prosodic spectral voice_quality] [--n-jobs -1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from training.dataset import load_emodb_features  # noqa: E402

N_SPLITS: int = 5
OUT_DIR: Path = C.RESULTS_DIR / "tuning"


def search_space(name: str) -> tuple[Pipeline, dict[str, list[Any]]]:
    """Definiert Schätzer-Pipeline und Hyperparameter-Suchraum für Modul `name`."""
    if name == "prosodic":
        est = Pipeline(
            [("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=C.SEED, n_jobs=1))]
        )
        grid: dict[str, list[Any]] = {
            "clf__max_depth": [None, 20, 10],
            "clf__min_samples_leaf": [1, 5, 20],
            "clf__max_features": ["sqrt", 0.5],
        }
    elif name == "spectral":
        est = Pipeline(
            [("scaler", StandardScaler()), ("clf", MLPClassifier(max_iter=500, early_stopping=True, random_state=C.SEED))]
        )
        grid = {
            "clf__hidden_layer_sizes": [(64, 32), (128, 64), (256, 128)],
            "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
        }
    elif name == "voice_quality":
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", class_weight="balanced", cache_size=1000, tol=1e-2, random_state=C.SEED)),
            ]
        )
        grid = {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.1, 0.3],
        }
    else:
        raise ValueError(f"Kein Suchraum für Modul '{name}'")
    return est, grid


def complexity(name: str, p: dict[str, Any], n_features: int) -> float:
    """Berechnet ein stetiges Kapazitätsmaß je Modul (größer = flexibleres Modell)."""
    if name == "prosodic":
        depth = 64 if p["max_depth"] is None else p["max_depth"]
        mf = np.sqrt(n_features) / n_features if p["max_features"] == "sqrt" else float(p["max_features"])
        return float(np.log2(depth) - np.log2(p["min_samples_leaf"]) + np.log2(mf))
    if name == "spectral":
        return float(np.log10(sum(p["hidden_layer_sizes"])) - np.log10(p["alpha"]))
    if name == "voice_quality":
        gamma = 1.0 / n_features if p["gamma"] == "scale" else p["gamma"]
        return float(np.log10(p["C"]) + np.log10(gamma))
    raise ValueError(name)


def make_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Erzeugt sprechergetrennte `GroupKFold`-Splits (Validierung nur auf Original-Segmenten)."""
    is_orig = (df["aug"] == "none").to_numpy()
    return [
        (tr, va[is_orig[va]])
        for tr, va in GroupKFold(n_splits=N_SPLITS).split(df, groups=df["speaker"])
    ]


def pick_variants(res: pd.DataFrame) -> tuple[dict[str, pd.Series], float]:
    """Leitet die drei Varianten (`konservativ`, `cv_optimum`, `expressiv`) mittels 1-SE-Regel ab."""
    best = res.loc[res["score"].idxmax()]
    se = float(best["std"] / np.sqrt(N_SPLITS))
    cand = res[res["score"] >= best["score"] - se]

    def choose(pool: pd.DataFrame, lowest: bool) -> pd.Series:
        pool = pool.sort_values(["complexity", "score"], ascending=[lowest, False])
        return pool.iloc[0]

    kons, expr = choose(cand, lowest=True), choose(cand, lowest=False)
    if kons.name == best.name and (lower := res[res["complexity"] < best["complexity"]]).size:
        kons = lower.loc[lower["score"].idxmax()]
    if expr.name == best.name and (higher := res[res["complexity"] > best["complexity"]]).size:
        expr = higher.loc[higher["score"].idxmax()]
    return {"konservativ": kons, "cv_optimum": best, "expressiv": expr}, se


def tune(
    name: str,
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, pd.Series], float]:
    """Führt `GridSearchCV` für das angegebene Modul durch und leitet die 3 Varianten ab."""
    module = PARALINGUISTIC[name]()
    X, y = module.select(df), df["emotion"].to_numpy()
    est, grid = search_space(name)
    n_comb = int(np.prod([len(v) for v in grid.values()]))
    print(
        f"\n[tune] {name}: {X.shape[1]} Features, {len(X)} Train-Zeilen, "
        f"{n_comb} Kombinationen x {N_SPLITS} Folds = {n_comb * N_SPLITS} Fits"
    )

    gs = GridSearchCV(
        est,
        grid,
        scoring="balanced_accuracy",
        cv=splits,
        n_jobs=n_jobs,
        refit=False,
        verbose=1,
        error_score="raise",
    )
    gs.fit(X, y)

    cv = gs.cv_results_
    params = [{k.removeprefix("clf__"): v for k, v in p.items()} for p in cv["params"]]
    res = pd.DataFrame(
        {
            "params": params,
            "score": cv["mean_test_score"],
            "std": cv["std_test_score"],
            "fit_time_s": cv["mean_fit_time"],
        }
    )
    res["complexity"] = [complexity(name, p, X.shape[1]) for p in params]

    variants, se = pick_variants(res)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.json_normalize(res["params"].tolist()), res.drop(columns="params")], axis=1)
    table["variant"] = ""
    for v, row in variants.items():
        table.loc[row.name, "variant"] += (" " if table.loc[row.name, "variant"] else "") + v
    return table.sort_values("score", ascending=False), variants, se


def fmt_params(p: dict[str, Any]) -> str:
    """Formatiert ein Parameter-Dictionary als einzeiliges Python-Dict-Literal."""
    return "{" + ", ".join(f'"{k}": {v!r}' for k, v in p.items()) + "}"


def main() -> None:
    """CLI-Einstiegspunkt zum Hyperparameter-Tuning der drei paralinguistischen Module."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hop", type=float, default=C.HOP_SEC, help="Hop des Feature-Caches (Default C.HOP_SEC)")
    ap.add_argument("--module", nargs="+", choices=list(PARALINGUISTIC), default=list(PARALINGUISTIC))
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    args = ap.parse_args()

    df = load_emodb_features(hop_sec=args.hop).reset_index(drop=True)  # positionsbasierte Indizes für CV
    splits = make_splits(df)
    print(
        f"[tune] hop={args.hop} | {len(df)} Segmente | {df['speaker'].nunique()} Sprecher | "
        f"Val-Segmente je Fold (nur 'none'): {[len(va) for _, va in splits]}"
    )

    json_path = OUT_DIR / f"variants_hop{args.hop}.json"
    summary: dict[str, Any] = json.loads(json_path.read_text()) if json_path.exists() else {}

    for name in args.module:
        table, variants, se = tune(name, df, splits, args.n_jobs)
        csv_path = OUT_DIR / f"{name}_hop{args.hop}.csv"
        table.to_csv(csv_path, index=False)

        summary[name] = {
            v: {
                "params": row["params"],
                "ua": round(float(row["score"]), 4),
                "std": round(float(row["std"]), 4),
            }
            for v, row in variants.items()
        }
        summary[name]["_se_toleranz"] = round(float(se), 4)

        print(f"[tune] {name}: Top-5 (UA)\n{table.head(5).to_string(index=False)}")
        print(f"[tune] {name}: 1-SE-Toleranz = {se:.4f} -> gespeichert in {csv_path}")
        print(f"\n# --- copy-paste für ser/modules/{name}.py ---\nVARIANTS = {{")
        for v, row in variants.items():
            print(f'    "{v}": {fmt_params(row["params"])},  # UA={row["score"]:.4f} ± {row["std"]:.4f}')
        print("}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"\n[tune] Varianten gespeichert in {json_path}")


if __name__ == "__main__":
    main()
