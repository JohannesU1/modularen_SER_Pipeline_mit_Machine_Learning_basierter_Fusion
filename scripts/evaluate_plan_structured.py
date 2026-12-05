# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Strukturierte Gesamtauswertung aller Abschnitte 1.1–1.6 (Emo-DB) und 2.1–2.5 (basis-global-emotions).

Erzeugt reproduzierbar aus den gecachten Konfidenzen & Basismodellen sowie `raw_1_6_external_noise.csv`:
  - CSV- & LaTeX-`booktabs`-Tabellen in `Pipeline/results/tables/`
  - Deutsch beschriftete Grafiken & Konfusionsmatrizen (PNG 300 dpi + PDF) in `Pipeline/results/plots/`
  - Strukturierten Gesamtreport `Pipeline/results/EVALUATION_REPORT.md`
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import joblib  # noqa: E402
import matplotlib  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.fusion import FusionModule  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from ser.modules.base import align_proba  # noqa: E402
from scripts.export_reference_models import REFERENCE_ROSTER  # noqa: E402
from scripts.sweep_variants import (  # noqa: E402
    MOD_NAMES,
    VARIANTS,
    _atomic_to_csv,
    evaluate_proba_matrix,
    prepare_stream_index,
)
from training.dataset import load_emodb_features, load_linguistic_cache, load_ood_features  # noqa: E402
from training.evaluate import compute_metrics  # noqa: E402

TABLES_DIR = C.RESULTS_DIR / "tables"
PLOTS_DIR = C.RESULTS_DIR / "plots"
REPORT_PATH = C.RESULTS_DIR / "EVALUATION_REPORT.md"

VARIANT_LABELS = {"konservativ": "Konservativ", "cv_optimum": "CV-Optimum", "expressiv": "Expressiv", "ema": "EMA"}
MOD_LABELS = {"prosodic": "Prosodisch", "spectral": "Spektral", "voice_quality": "Voice Quality"}
POS_EMOTIONS = {"Freude"}
NEG_EMOTIONS = {"Wut", "Ekel", "Angst", "Trauer"}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})


# ---------------------------------------------------------------------------
# Export-Helfer: CSV, LaTeX booktabs & Plots
# ---------------------------------------------------------------------------

def _tex_escape(val: Any) -> str:
    """Escapt Sonderzeichen für LaTeX-Tabellen."""
    s = str(val)
    s = s.replace("\\", "\\textbackslash{}")
    for ch, rep in (("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("Δ", "$\\Delta$")):
        s = s.replace(ch, rep)
    return s


def save_table(
    df: pd.DataFrame,
    stem: str,
    caption: str,
    label: str,
    decimals: int = 4,
    pct_cols: Sequence[str] = (),
    int_cols: Sequence[str] = (),
    wide: bool = False,
) -> tuple[Path, Path]:
    """Speichert `df` als `.csv` sowie als LaTeX-`booktabs`-Tabelle `.tex` in `results/tables/`."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{stem}.csv"
    tex_path = TABLES_DIR / f"{stem}.tex"
    _atomic_to_csv(df, csv_path)

    pct_set = set(pct_cols)
    int_set = set(int_cols)
    cols = list(df.columns)

    aligns = []
    for c in cols:
        if c in int_set or c in pct_set or pd.api.types.is_numeric_dtype(df[c]):
            aligns.append("r")
        else:
            aligns.append("l")

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
    ]
    if wide:
        lines.append("\\resizebox{\\textwidth}{!}{%")
    else:
        lines.append("\\small")
    lines.append(f"\\begin{{tabular}}{{{''.join(aligns)}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(_tex_escape(c) for c in cols) + " \\\\")
    lines.append("\\midrule")

    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                cells.append("-")
            elif c in int_set:
                cells.append(f"{int(round(float(v)))}")
            elif c in pct_set:
                cells.append(f"{float(v) * 100:.1f}\\%")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.{decimals}f}")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v)}")
            else:
                cells.append(_tex_escape(v))
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if wide:
        lines.append("}")
    lines.append("\\end{table}")

    tmp = tex_path.with_name(f".{tex_path.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, tex_path)
    return csv_path, tex_path


def save_fig(fig: Figure, stem: str) -> tuple[Path, Path]:
    """Speichert eine Matplotlib-Figur als PNG (300 dpi) und PDF in `results/plots/`."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = PLOTS_DIR / f"{stem}.png"
    pdf_path = PLOTS_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_cm_pair(
    y_true_a: Any,
    y_pred_a: Any,
    title_a: str,
    y_true_b: Any,
    y_pred_b: Any,
    title_b: str,
    suptitle: str,
    stem: str,
) -> tuple[Path, Path]:
    """Erstellt eine 2-Panel zeilennormierte Konfusionsmatrix (PNG + PDF)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    for ax, yt, yp, title in ((axes[0], y_true_a, y_pred_a, title_a), (axes[1], y_true_b, y_pred_b, title_b)):
        cm = confusion_matrix(yt, yp, labels=C.LABELS, normalize="true")
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title, pad=8)
        ax.set_xticks(range(len(C.LABELS)))
        ax.set_xticklabels(C.LABELS, rotation=40, ha="right")
        ax.set_yticks(range(len(C.LABELS)))
        ax.set_yticklabels(C.LABELS)
        ax.set_xlabel("Vorhersage")
        ax.grid(False)
        for i in range(len(C.LABELS)):
            for j in range(len(C.LABELS)):
                val = cm[i, j]
                color = "white" if val > 0.52 else "#111111"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8.5)
    axes[0].set_ylabel("Wahre Emotion")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.set_label("Zeilenanteil (Recall)")
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=1.02)
    return save_fig(fig, stem)


# ---------------------------------------------------------------------------
# Cache-Loader & Rekonstruktion der Segment-Konfidenzmatrizen
# ---------------------------------------------------------------------------

class DataStore:
    """Hält geladene Caches pro `hop_sec` im Speicher, um doppeltes Laden zu vermeiden."""

    def __init__(self) -> None:
        """Initialisiert leere Cache-Dictionaries und lädt `results/sweep_variants.csv`."""
        self.emodb_df: dict[float, pd.DataFrame] = {}
        self.loso_npz: dict[float, dict[str, np.ndarray]] = {}
        self.full_models: dict[float, dict[tuple[str, str], Any]] = {}
        self.full_oof: dict[float, dict[str, np.ndarray]] = {}
        self.ood_raw: dict[tuple[Any, ...], tuple[pd.DataFrame, dict[str, Any], np.ndarray]] = {}
        self.ling_cache: dict[Any, Any] = {}
        self.sweep_df: pd.DataFrame = pd.read_csv(C.RESULTS_DIR / "sweep_variants.csv")

    def get_emodb(self, hop: float) -> pd.DataFrame:
        """Lädt und cached die Emo-DB-Feature-Tabelle für `hop`."""
        if hop not in self.emodb_df:
            self.emodb_df[hop] = load_emodb_features(hop_sec=hop)
        return self.emodb_df[hop]

    def get_loso_npz(self, hop: float) -> dict[str, np.ndarray]:
        """Lädt und cached die LOSO-Basis- und OOF-Konfidenzen für `hop`."""
        if hop not in self.loso_npz:
            p = C.CACHE_DIR / f"sweep_loso_base_hop{hop}_folds{C.FUSION_INNER_FOLDS}.npz"
            with np.load(p) as data:
                self.loso_npz[hop] = {k: data[k].astype(float) for k in data.files if not k.startswith("done__")}
        return self.loso_npz[hop]

    def get_full_base(self, hop: float) -> tuple[dict[tuple[str, str], Any], dict[str, np.ndarray]]:
        """Lädt die 9 volltrainierten Basismodelle sowie die Voll-Emo-DB-OOF-Konfidenzen für `hop`."""
        if hop not in self.full_models:
            mdir = C.CACHE_DIR / "base_models" / f"hop{hop}"
            self.full_models[hop] = {
                (m, v): joblib.load(mdir / f"{m}_{v}.joblib")
                for m in MOD_NAMES for v in VARIANTS
            }
            oof_p = C.CACHE_DIR / f"sweep_full_oof_hop{hop}_folds{C.FUSION_INNER_FOLDS}.npz"
            with np.load(oof_p) as data:
                self.full_oof[hop] = {k: data[k].astype(float) for k in data.files}
        return self.full_models[hop], self.full_oof[hop]

    def get_ood(
        self,
        csv_name: str,
        hop: float,
        include_extended: bool = True,
        intensity: str | Sequence[str] | None = None,
        exclude_crying: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
        """Lädt OOD-Features, Stream-Index und Linguistik-Cache für die gewünschte Teilmenge."""
        key = (csv_name, hop, include_extended, intensity, exclude_crying)
        if key not in self.ood_raw:
            raw = load_ood_features(
                C.ROOT / "data" / csv_name,
                hop_sec=hop,
                include_extended=include_extended,
                intensity=intensity,
            )
            if exclude_crying and "original_steer" in raw.columns:
                raw = raw[raw["original_steer"] != "crying"].reset_index(drop=True)
            df_sorted, sidx = prepare_stream_index(raw)
            ling_arr = load_linguistic_cache(df_sorted, hop_sec=hop)
            self.ood_raw[key] = (df_sorted, sidx, ling_arr)
        return self.ood_raw[key]


def reconstruct_emodb_single(
    store: DataStore,
    hop: float,
    mod_name: str,
    variant: str,
    test_aug: str = "none",
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    """Rekonstruiert Segment-Konfidenzen und Stream-Index eines Emo-DB-Einzelmoduls aus dem LOSO-Cache."""
    df = store.get_emodb(hop)
    npz = store.get_loso_npz(hop)
    mask = (df["aug"] == test_aug).to_numpy()
    sub = df[mask].copy()
    sub["_orig_pos"] = np.nonzero(mask)[0]
    sub_sorted, sidx = prepare_stream_index(sub)
    pos_map = sub_sorted["_orig_pos"].to_numpy()
    P = npz[f"test__{mod_name}__{variant}"][pos_map]
    return P, sidx, sub_sorted


def reconstruct_emodb_fusion(
    store: DataStore,
    spec: Mapping[str, Any],
    test_aug: str = "none",
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    """Rekonstruiert Emo-DB-LOSO-Konfidenzen für eine Fusions-Spezifikation aus `REFERENCE_ROSTER`."""
    hop = spec["hop_sec"]
    alpha = spec["alpha"]
    v_map = spec["variants"]
    f_var = spec["fusion_variant"]

    df = store.get_emodb(hop)
    npz = store.get_loso_npz(hop)
    speakers = sorted(df["speaker"].unique())
    spk_arr = df["speaker"].to_numpy()
    y_all = df["emotion"].to_numpy()
    streams_all = df["stream"].to_numpy()
    times_all = df["t"].to_numpy(dtype=float)

    P_full = np.zeros((len(df), len(C.LABELS)), dtype=float)
    for sp in speakers:
        tr_mask = (spk_arr != sp)
        te_mask = ~tr_mask
        fm = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha,
                          pause_sec=C.SMOOTHING_PAUSE_SEC, variant=f_var)
        if f_var != "ema":
            probs_tr = {m: npz[f"oof__{sp}__{m}__{v_map[m]}"] for m in PARALINGUISTIC}
            fm.fit(probs_tr, y_all[tr_mask], streams_all[tr_mask], times=times_all[tr_mask])
        probs_te = {m: npz[f"test__{m}__{v_map[m]}"][te_mask] for m in PARALINGUISTIC}
        P_full[te_mask] = fm.predict_proba(probs_te, streams_all[te_mask], times=times_all[te_mask])

    mask = (df["aug"] == test_aug).to_numpy()
    sub = df[mask].copy()
    sub["_orig_pos"] = np.nonzero(mask)[0]
    sub_sorted, sidx = prepare_stream_index(sub)
    P = P_full[sub_sorted["_orig_pos"].to_numpy()]
    return P, sidx, sub_sorted


def reconstruct_ood_fusion(
    store: DataStore,
    spec: Mapping[str, Any],
    csv_name: str,
    include_extended: bool = True,
    intensity: str | Sequence[str] | None = None,
    exclude_crying: bool = False,
    use_linguistic: bool = False,
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    """Rekonstruiert OOD-Segment-Konfidenzen für eine Fusions-Spezifikation aus `REFERENCE_ROSTER`."""
    hop = spec["hop_sec"]
    alpha = spec["alpha"]
    v_map = spec["variants"]
    f_var = spec["fusion_variant"]

    df_emodb = store.get_emodb(hop)
    models, full_oof = store.get_full_base(hop)
    df_ood, sidx, ling_arr = store.get_ood(
        csv_name, hop, include_extended=include_extended, intensity=intensity, exclude_crying=exclude_crying
    )

    fm = FusionModule(PARALINGUISTIC, use_linguistic=use_linguistic, alpha=alpha,
                      pause_sec=C.SMOOTHING_PAUSE_SEC, variant=f_var)
    if f_var != "ema":
        probs_oof = {m: full_oof[f"{m}__{v_map[m]}"] for m in PARALINGUISTIC}
        fm.fit(probs_oof, df_emodb["emotion"].to_numpy(), df_emodb["stream"].to_numpy(),
               times=df_emodb["t"].to_numpy(dtype=float))

    probs_ood = {m: models[(m, v_map[m])].predict_proba(df_ood) for m in PARALINGUISTIC}
    if use_linguistic:
        probs_ood["linguistic"] = ling_arr
    P = fm.predict_proba(probs_ood, sidx["streams"], times=sidx["times"])
    return P, sidx, df_ood


def utterance_predictions(P: np.ndarray, sidx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Liefert Segment- & Aussagen-Vorhersagen (`mean`) sowie Konfidenzmatrix auf Äußerungsebene."""
    labels = np.asarray(C.LABELS)
    seg_pred = labels[P.argmax(axis=1)]
    mean_P = np.add.reduceat(P, sidx["starts"], axis=0) / sidx["lengths"][:, None]
    mean_pred = labels[mean_P.argmax(axis=1)]
    return seg_pred, mean_pred, mean_P


def per_emotion_table(y_true: Any, y_pred: Any, level_label: str) -> pd.DataFrame:
    """Klassenweise Precision, Recall, F1 + Support für alle 7 Emo-DB-Klassen."""
    rep = classification_report(y_true, y_pred, labels=C.LABELS, output_dict=True, zero_division=0)
    rows = []
    for lbl in C.LABELS:
        rows.append({
            "Ebene": level_label,
            "Emotion": lbl,
            "n": int(rep[lbl]["support"]),
            "Recall": float(rep[lbl]["recall"]),
            "Precision": float(rep[lbl]["precision"]),
            "F1": float(rep[lbl]["f1-score"]),
        })
    return pd.DataFrame(rows)


def verify_against_sweep_csv(store: DataStore) -> None:
    """Verifiziert exakt (< 1e-9), dass rekonstruierte Matriken mit `sweep_variants.csv` übereinstimmen."""
    sw = store.sweep_df
    checks = 0
    max_diff = 0.0
    check_metrics = ("seg_UA", "mean_UA", "last_UA", "last5_UA", "voting_UA")

    # 1) Alle 9 Einzelmodule bei hop=0.5 (none & noise_10db)
    for t_aug in ("none", "noise_10db"):
        for m in MOD_NAMES:
            for v in VARIANTS:
                P, sidx, _ = reconstruct_emodb_single(store, 0.5, m, v, test_aug=t_aug)
                rec = evaluate_proba_matrix(P, sidx)
                row = sw[(sw["dataset"] == "emodb") & (sw["test_aug"] == t_aug) &
                         (sw["model_type"] == m) & (sw["variant_id"] == f"{m}:{v}") &
                         (np.isclose(sw["hop_sec"], 0.5))].iloc[0]
                for cm in check_metrics:
                    d = abs(float(rec[cm]) - float(row[cm]))
                    max_diff = max(max_diff, d)
                    assert d < 1e-9, f"Mismatch {m}:{v} {t_aug} {cm}: {rec[cm]} vs {row[cm]}"
                    checks += 1

    # 2) Alle 7 Referenzmodelle auf Emo-DB & OOD
    for spec in REFERENCE_ROSTER:
        for t_aug in ("none", "noise_10db"):
            P, sidx, _ = reconstruct_emodb_fusion(store, spec, test_aug=t_aug)
            rec = evaluate_proba_matrix(P, sidx)
            row = sw[(sw["dataset"] == "emodb") & (sw["test_aug"] == t_aug) &
                     (sw["variant_id"] == spec["variant_id"]) &
                     (np.isclose(sw["hop_sec"], spec["hop_sec"])) &
                     (np.isclose(sw["alpha"], spec["alpha"])) &
                     (~sw["use_linguistic"])].iloc[0]
            for cm in check_metrics:
                d = abs(float(rec[cm]) - float(row[cm]))
                max_diff = max(max_diff, d)
                assert d < 1e-9, f"Mismatch EmoDB {spec['model_id']} {t_aug} {cm}: {rec[cm]} vs {row[cm]}"
                checks += 1

        for ds, csv_name, inc_ext in (
            ("ood_concordant_strict", "ood_concordant.csv", False),
            ("ood_concordant", "ood_concordant.csv", True),
            ("ood_conflict_stress", "ood_conflict_stress.csv", True),
        ):
            for use_ling in (False, True):
                P, sidx, _ = reconstruct_ood_fusion(
                    store, spec, csv_name, include_extended=inc_ext, use_linguistic=use_ling
                )
                rec = evaluate_proba_matrix(P, sidx)
                row = sw[(sw["dataset"] == ds) &
                         (sw["variant_id"] == spec["variant_id"]) &
                         (np.isclose(sw["hop_sec"], spec["hop_sec"])) &
                         (np.isclose(sw["alpha"], spec["alpha"])) &
                         (sw["use_linguistic"] == use_ling)].iloc[0]
                for cm in check_metrics:
                    d = abs(float(rec[cm]) - float(row[cm]))
                    max_diff = max(max_diff, d)
                    assert d < 1e-9, f"Mismatch OOD {ds} {spec['model_id']} ling={use_ling} {cm}: {rec[cm]} vs {row[cm]}"
                    checks += 1

    print(f"[verify-ok] {checks} Metrik-Assertions gegen sweep_variants.csv bestanden (max_diff={max_diff:.2e})")


# ---------------------------------------------------------------------------
# Block 1: Emo-DB (1.1 – 1.6)
# ---------------------------------------------------------------------------

def evaluate_sections_1_1_to_1_3(store: DataStore) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wertet Prosodic (1.1), Spectral (1.2) und Voice Quality (1.3) bei hop=0.5 aus."""
    findings = {}
    mod_meta = [
        ("1_1", "prosodic", "Prosodisches Modul"),
        ("1_2", "spectral", "Spektrales Modul"),
        ("1_3", "voice_quality", "Voice-Quality-Modul"),
    ]
    best_single = {}

    for sec_tag, mod_name, title_de in mod_meta:
        rows_var = []
        clean_preds = {}
        noise_preds = {}
        clean_y = noise_y = None

        for v in VARIANTS:
            P_c, sidx_c, _ = reconstruct_emodb_single(store, 0.5, mod_name, v, "none")
            P_n, sidx_n, _ = reconstruct_emodb_single(store, 0.5, mod_name, v, "noise_10db")
            mc = evaluate_proba_matrix(P_c, sidx_c)
            mn = evaluate_proba_matrix(P_n, sidx_n)
            seg_c, mean_c, _ = utterance_predictions(P_c, sidx_c)
            seg_n, mean_n, _ = utterance_predictions(P_n, sidx_n)
            clean_y, noise_y = sidx_c["utt_y"], sidx_n["utt_y"]
            clean_preds[v] = (P_c, sidx_c, seg_c, mean_c)
            noise_preds[v] = (P_n, sidx_n, seg_n, mean_n)

            for cond, m, d_ua in (("Clean", mc, 0.0), ("Noise (10 dB)", mn, mn["mean_UA"] - mc["mean_UA"])):
                rows_var.append({
                    "Variante": VARIANT_LABELS[v],
                    "Bedingung": cond,
                    "seg_UA": m["seg_UA"], "seg_F1": m["seg_F1"], "seg_WA": m["seg_WA"],
                    "mean_UA": m["mean_UA"], "mean_F1": m["mean_F1"], "mean_WA": m["mean_WA"],
                    "Δmean_UA": np.nan if cond == "Clean" else d_ua,
                })

        df_var = pd.DataFrame(rows_var)
        save_table(
            df_var, f"t_{sec_tag}_{mod_name}_variants",
            f"{title_de} (hop = 0,5 s): Variantenvergleich auf Segment- und Aussageebene (Emo-DB LOSO)",
            f"tab:{sec_tag}_{mod_name}_variants",
        )

        # Stärkste Variante auf Clean (nach Aussage-UA bzw. Segment-UA)
        clean_sub = df_var[df_var["Bedingung"] == "Clean"]
        best_seg_var = VARIANTS[int(clean_sub["seg_UA"].argmax())]
        best_utt_var = VARIANTS[int(clean_sub["mean_UA"].argmax())]
        best_single[mod_name] = {
            "best_seg_var": best_seg_var,
            "best_utt_var": best_utt_var,
            "clean_preds": clean_preds[best_utt_var],
            "noise_preds": noise_preds[best_utt_var],
        }

        # Emotions-Tabelle für stärkste Variante (Clean & 10 dB)
        _, sidx_c, seg_c, mean_c = clean_preds[best_utt_var]
        _, sidx_n, seg_n, mean_n = noise_preds[best_utt_var]
        em_c = per_emotion_table(sidx_c["utt_y"], mean_c, "Clean (Aussage)")
        em_n = per_emotion_table(sidx_n["utt_y"], mean_n, "Noise 10 dB (Aussage)")
        em_seg_c = per_emotion_table(sidx_c["seg_y"], seg_c, "Clean (Segment)")
        df_em = em_c[["Emotion", "n"]].copy()
        df_em["Clean_Seg_Recall"] = em_seg_c["Recall"]
        df_em["Clean_Utt_Recall"] = em_c["Recall"]
        df_em["Clean_Utt_F1"] = em_c["F1"]
        df_em["Noise_Utt_Recall"] = em_n["Recall"]
        df_em["Noise_Utt_F1"] = em_n["F1"]
        df_em["ΔRecall_Noise"] = em_n["Recall"] - em_c["Recall"]
        save_table(
            df_em, f"t_{sec_tag}_{mod_name}_emotions",
            f"{title_de} ({VARIANT_LABELS[best_utt_var]}, hop = 0,5 s): Leistung pro Emotion (Clean vs. 10 dB)",
            f"tab:{sec_tag}_{mod_name}_emotions", int_cols=("n",),
        )

        plot_cm_pair(
            sidx_c["utt_y"], mean_c, f"Clean ({VARIANT_LABELS[best_utt_var]})",
            sidx_n["utt_y"], mean_n, f"10 dB Rauschen ({VARIANT_LABELS[best_utt_var]})",
            f"{title_de} – Konfusionsmatrizen auf Aussageebene (hop = 0,5 s)",
            f"cm_{sec_tag}_{mod_name}_best",
        )
        findings[sec_tag] = {
            "df_var": df_var,
            "df_em": df_em,
            "best_seg_var": best_seg_var,
            "best_utt_var": best_utt_var,
        }

    return findings, best_single


def evaluate_section_1_4(store: DataStore, best_single: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1.4 Einzelmodule Nebeneinander: Stärken/Schwächen je Emotion & Komplementarität / Orakel."""
    comp_rows = []
    preds_utt = {}
    preds_seg = {}
    y_utt = y_seg = None

    for mod_name in MOD_NAMES:
        v = best_single[mod_name]["best_utt_var"]
        _, sidx, seg_p, mean_p = best_single[mod_name]["clean_preds"]
        y_utt = sidx["utt_y"]
        y_seg = sidx["seg_y"]
        preds_utt[mod_name] = mean_p
        preds_seg[mod_name] = seg_p

    # Pro Emotion: Recall & F1 nebeneinander
    reps = {
        m: classification_report(y_utt, preds_utt[m], labels=C.LABELS, output_dict=True, zero_division=0)
        for m in MOD_NAMES
    }
    for lbl in C.LABELS:
        rec_vals = {m: float(reps[m][lbl]["recall"]) for m in MOD_NAMES}
        f1_vals = {m: float(reps[m][lbl]["f1-score"]) for m in MOD_NAMES}
        winner_m = max(MOD_NAMES, key=lambda k: (rec_vals[k], f1_vals[k]))
        comp_rows.append({
            "Emotion": lbl,
            "n": int(reps["prosodic"][lbl]["support"]),
            "Prosodisch_Recall": rec_vals["prosodic"],
            "Prosodisch_F1": f1_vals["prosodic"],
            "Spektral_Recall": rec_vals["spectral"],
            "Spektral_F1": f1_vals["spectral"],
            "VQ_Recall": rec_vals["voice_quality"],
            "VQ_F1": f1_vals["voice_quality"],
            "Stärkstes_Modul": MOD_LABELS[winner_m],
        })

    # Gesamtzeile UA / Macro-F1 / WA
    ms = {m: compute_metrics(y_utt, preds_utt[m]) for m in MOD_NAMES}
    comp_rows.append({
        "Emotion": "Gesamt (UA / F1)",
        "n": len(y_utt),
        "Prosodisch_Recall": ms["prosodic"]["UA"], "Prosodisch_F1": ms["prosodic"]["macro_F1"],
        "Spektral_Recall": ms["spectral"]["UA"], "Spektral_F1": ms["spectral"]["macro_F1"],
        "VQ_Recall": ms["voice_quality"]["UA"], "VQ_F1": ms["voice_quality"]["macro_F1"],
        "Stärkstes_Modul": "Spektral",
    })
    df_comp = pd.DataFrame(comp_rows)
    save_table(
        df_comp, "t_1_4_single_modules_comparison",
        "Einzelmodule nebeneinander (hop = 0,5 s, Clean): Recall und F1 pro Emotion",
        "tab:1_4_single_modules", int_cols=("n",), wide=True,
    )

    # Komplementarität & theoretisches Orakel-Potenzial
    c_p = (preds_utt["prosodic"] == y_utt)
    c_s = (preds_utt["spectral"] == y_utt)
    c_v = (preds_utt["voice_quality"] == y_utt)
    oracle_utt = c_p | c_s | c_v

    cs_p = (preds_seg["prosodic"] == y_seg)
    cs_s = (preds_seg["spectral"] == y_seg)
    cs_v = (preds_seg["voice_quality"] == y_seg)
    oracle_seg = cs_p | cs_s | cs_v

    agree_rows = [
        {"Kennzahl": "Orakel-Obergrenze (>= 1 Modul korrekt)", "Aussageebene": float(np.mean(oracle_utt)), "Segmentebene": float(np.mean(oracle_seg))},
        {"Kennzahl": "Alle 3 Module gleichzeitig korrekt", "Aussageebene": float(np.mean(c_p & c_s & c_v)), "Segmentebene": float(np.mean(cs_p & cs_s & cs_v))},
        {"Kennzahl": "Alle 3 Module gleichzeitig falsch", "Aussageebene": float(np.mean(~oracle_utt)), "Segmentebene": float(np.mean(~oracle_seg))},
        {"Kennzahl": "Exklusiv nur Prosodisch korrekt", "Aussageebene": float(np.mean(c_p & ~c_s & ~c_v)), "Segmentebene": float(np.mean(cs_p & ~cs_s & ~cs_v))},
        {"Kennzahl": "Exklusiv nur Spektral korrekt", "Aussageebene": float(np.mean(~c_p & c_s & ~c_v)), "Segmentebene": float(np.mean(~cs_p & cs_s & ~cs_v))},
        {"Kennzahl": "Exklusiv nur Voice Quality korrekt", "Aussageebene": float(np.mean(~c_p & ~c_s & c_v)), "Segmentebene": float(np.mean(~cs_p & ~cs_s & cs_v))},
        {"Kennzahl": "Übereinstimmung Prosodisch vs. Spektral", "Aussageebene": float(np.mean(preds_utt["prosodic"] == preds_utt["spectral"])), "Segmentebene": float(np.mean(preds_seg["prosodic"] == preds_seg["spectral"]))},
        {"Kennzahl": "Übereinstimmung Prosodisch vs. Voice Quality", "Aussageebene": float(np.mean(preds_utt["prosodic"] == preds_utt["voice_quality"])), "Segmentebene": float(np.mean(preds_seg["prosodic"] == preds_seg["voice_quality"]))},
        {"Kennzahl": "Übereinstimmung Spektral vs. Voice Quality", "Aussageebene": float(np.mean(preds_utt["spectral"] == preds_utt["voice_quality"])), "Segmentebene": float(np.mean(preds_seg["spectral"] == preds_seg["voice_quality"]))},
    ]
    df_agree = pd.DataFrame(agree_rows)
    save_table(
        df_agree, "t_1_4_complementarity",
        "Komplementarität der drei Akustik-Module auf Emo-DB Clean (hop = 0,5 s)",
        "tab:1_4_complementarity", pct_cols=("Aussageebene", "Segmentebene"),
    )

    # Plot: Recall je Emotion + EMA-Fusion als Vergleich
    ema_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_04_emo_ema_orig")
    P_ema, sidx_ema, _ = reconstruct_emodb_fusion(store, ema_spec, "none")
    _, mean_ema, _ = utterance_predictions(P_ema, sidx_ema)
    rep_ema = classification_report(sidx_ema["utt_y"], mean_ema, labels=C.LABELS, output_dict=True, zero_division=0)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(C.LABELS))
    w = 0.2
    ax.bar(x - 1.5 * w, [reps["prosodic"][l]["recall"] for l in C.LABELS], width=w, label="Prosodisch (K)", color="#1f77b4")
    ax.bar(x - 0.5 * w, [reps["spectral"][l]["recall"] for l in C.LABELS], width=w, label="Spektral (K)", color="#2ca02c")
    ax.bar(x + 0.5 * w, [reps["voice_quality"][l]["recall"] for l in C.LABELS], width=w, label="Voice Quality (O)", color="#ff7f0e")
    ax.bar(x + 1.5 * w, [rep_ema[l]["recall"] for l in C.LABELS], width=w, label="EMA-Fusion (PE_SK_VO_FEMA)", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(C.LABELS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall auf Aussageebene")
    ax.set_title("Klassenweiser Recall: Einzelmodule vs. beste Emo-DB-Fusion (Clean, hop = 0,5 s)")
    ax.legend(loc="upper right", ncol=2)
    save_fig(fig, "fig_1_4_module_emotions")
    return df_comp, df_agree


def evaluate_section_1_5(store: DataStore, best_single: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """1.5 Akustische Fusion vs. Einzelmodule + Einfluss von alpha & hop auf alle 5 Aggregationsregeln."""
    roster_map = {s["model_id"]: s for s in REFERENCE_ROSTER}
    champ_ids = (
        "ref_01_baseline",
        "ref_02_emo_tree_orig",
        "ref_03_emo_tree_noise",
        "ref_04_emo_ema_orig",
        "ref_05_emo_ema_noise",
    )

    rows = []
    # Stärkstes Einzelmodul als Referenz
    for t_aug, cond in (("none", "Clean"), ("noise_10db", "Noise (10 dB)")):
        P_s, sidx_s, _ = reconstruct_emodb_single(store, 0.5, "spectral", "konservativ", t_aug)
        ms = evaluate_proba_matrix(P_s, sidx_s)
        rows.append({
            "Modell": "Einzelmodul Spectral (K)",
            "variant_id": "spectral:konservativ",
            "hop": 0.5, "alpha": np.nan, "Bedingung": cond,
            "seg_UA": ms["seg_UA"], "mean_UA": ms["mean_UA"], "mean_F1": ms["mean_F1"], "mean_WA": ms["mean_WA"],
            "voting_UA": ms["voting_UA"], "last_UA": ms["last_UA"], "last5_UA": ms["last5_UA"],
        })

    fusion_preds = {}
    for mid in champ_ids:
        spec = roster_map[mid]
        for t_aug, cond in (("none", "Clean"), ("noise_10db", "Noise (10 dB)")):
            P_f, sidx_f, _ = reconstruct_emodb_fusion(store, spec, t_aug)
            mf = evaluate_proba_matrix(P_f, sidx_f)
            seg_p, mean_p, _ = utterance_predictions(P_f, sidx_f)
            fusion_preds[(mid, t_aug)] = (sidx_f, seg_p, mean_p)
            rows.append({
                "Modell": spec["short_name"],
                "variant_id": spec["variant_id"],
                "hop": spec["hop_sec"], "alpha": spec["alpha"], "Bedingung": cond,
                "seg_UA": mf["seg_UA"], "mean_UA": mf["mean_UA"], "mean_F1": mf["mean_F1"], "mean_WA": mf["mean_WA"],
                "voting_UA": mf["voting_UA"], "last_UA": mf["last_UA"], "last5_UA": mf["last5_UA"],
            })

    df_champs = pd.DataFrame(rows)
    save_table(
        df_champs, "t_1_5_fusion_champions",
        "Akustische Fusion (ohne Linguistik) vs. bestes Einzelmodul auf Emo-DB (Clean & 10 dB)",
        "tab:1_5_fusion_champions", wide=True,
    )

    # Klassenweiser Vergleich: Bestes Einzelmodul vs. Tree- & EMA-Champions
    em_rows = []
    for cond, t_aug, t_id, e_id in (
        ("Clean", "none", "ref_02_emo_tree_orig", "ref_04_emo_ema_orig"),
        ("Noise (10 dB)", "noise_10db", "ref_03_emo_tree_noise", "ref_05_emo_ema_noise"),
    ):
        P_s, sidx_s, _ = reconstruct_emodb_single(store, 0.5, "spectral", "konservativ", t_aug)
        _, mean_s, _ = utterance_predictions(P_s, sidx_s)
        sidx_t, _, mean_t = fusion_preds[(t_id, t_aug)]
        sidx_e, _, mean_e = fusion_preds[(e_id, t_aug)]
        rs = classification_report(sidx_s["utt_y"], mean_s, labels=C.LABELS, output_dict=True, zero_division=0)
        rt = classification_report(sidx_t["utt_y"], mean_t, labels=C.LABELS, output_dict=True, zero_division=0)
        re_ = classification_report(sidx_e["utt_y"], mean_e, labels=C.LABELS, output_dict=True, zero_division=0)
        for lbl in C.LABELS:
            em_rows.append({
                "Bedingung": cond, "Emotion": lbl,
                "Spectral_Rec": float(rs[lbl]["recall"]),
                "Tree_Champ_Rec": float(rt[lbl]["recall"]),
                "EMA_Champ_Rec": float(re_[lbl]["recall"]),
                "Tree_Champ_F1": float(rt[lbl]["f1-score"]),
                "EMA_Champ_F1": float(re_[lbl]["f1-score"]),
            })
    df_fus_em = pd.DataFrame(em_rows)
    save_table(
        df_fus_em, "t_1_5_fusion_emotions",
        "Klassenweise Leistung (Aussageebene): Bestes Einzelmodul vs. Baum- und EMA-Champions",
        "tab:1_5_fusion_emotions", wide=True,
    )

    # CM für Clean Tree vs EMA Champion
    sidx_t, _, mean_t = fusion_preds[("ref_02_emo_tree_orig", "none")]
    sidx_e, _, mean_e = fusion_preds[("ref_04_emo_ema_orig", "none")]
    plot_cm_pair(
        sidx_t["utt_y"], mean_t, "Fusionsbaum (PE_SO_VO_FK, h=0,5, α=0,8)",
        sidx_e["utt_y"], mean_e, "EMA-Fusion (PE_SK_VO_FEMA, h=0,5, α=0,8)",
        "Emo-DB Clean: Stärkster Fusionsbaum vs. stärkste EMA-Fusion",
        "cm_1_5_fusion_champions",
    )

    # Sensitivität von alpha und hop über den gesamten Emo-DB-Sweep
    sw = store.sweep_df
    fus = sw[(sw["dataset"] == "emodb") & (sw["model_type"] == "fusion") & (~sw["use_linguistic"])].copy()
    fus["Fusionstyp"] = np.where(fus["fusion_variant"] == "ema", "EMA", "Fusionsbaum")
    fus["Bedingung"] = np.where(fus["test_aug"] == "none", "Clean", "Noise (10 dB)")

    sens_rows = []
    for (cond, ftype, hop, alpha), grp in fus.groupby(["Bedingung", "Fusionstyp", "hop_sec", "alpha"]):
        sens_rows.append({
            "Bedingung": cond, "Fusionstyp": ftype, "hop": hop, "alpha": alpha,
            "seg_Ø": grp["seg_UA"].mean(), "seg_Max": grp["seg_UA"].max(),
            "mean_Ø": grp["mean_UA"].mean(), "mean_Max": grp["mean_UA"].max(),
            "voting_Ø": grp["voting_UA"].mean(), "voting_Max": grp["voting_UA"].max(),
            "last_Ø": grp["last_UA"].mean(), "last_Max": grp["last_UA"].max(),
            "last5_Ø": grp["last5_UA"].mean(), "last5_Max": grp["last5_UA"].max(),
        })
    df_sens = pd.DataFrame(sens_rows).sort_values(["Bedingung", "Fusionstyp", "hop", "alpha"]).reset_index(drop=True)
    save_table(
        df_sens, "t_1_5_alpha_hop_sensitivity",
        "Einfluss von hop und alpha auf seg, mean, voting, last und last5 (Mittelwert und Maximum über alle Varianten)",
        "tab:1_5_alpha_hop_sensitivity", wide=True,
    )

    # Multi-Panel Plot: Einfluss alpha & hop auf die 5 Auswertungsmodi
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharey=True)
    rule_styles = [
        ("mean_Ø", "mean", "#1f77b4", "-"),
        ("voting_Ø", "voting", "#2ca02c", "--"),
        ("last5_Ø", "last5", "#ff7f0e", "-."),
        ("last_Ø", "last", "#d62728", ":"),
        ("seg_Ø", "seg", "#7f7f7f", (0, (3, 1, 1, 1))),
    ]
    panels = [
        (axes[0, 0], "Clean", "Fusionsbaum"),
        (axes[0, 1], "Clean", "EMA"),
        (axes[1, 0], "Noise (10 dB)", "Fusionsbaum"),
        (axes[1, 1], "Noise (10 dB)", "EMA"),
    ]
    for ax, cond, ftype in panels:
        sub = df_sens[(df_sens["Bedingung"] == cond) & (df_sens["Fusionstyp"] == ftype)].copy()
        sub["x_lbl"] = [f"h={r.hop:g}\nα={r.alpha:g}" for _, r in sub.iterrows()]
        x = np.arange(len(sub))
        for col, lbl, color, ls in rule_styles:
            ax.plot(x, sub[col].to_numpy(), marker="o", markersize=4.5, linewidth=1.8,
                    label=lbl, color=color, linestyle=ls)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["x_lbl"], fontsize=8)
        ax.set_title(f"{cond} – {ftype} (Ø UA über Varianten)")
        ax.set_ylim(0.42, 0.65)
        if ax in (axes[0, 0], axes[1, 0]):
            ax.set_ylabel("Unweighted Accuracy (UA)")
    axes[0, 1].legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.suptitle("Einfluss von Hop-Größe und EMA-Faktor α auf die fünf Entscheidungsmodi (Emo-DB)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig_1_5_alpha_hop_effects")
    return df_champs, df_fus_em, df_sens


def evaluate_section_1_6() -> pd.DataFrame:
    """1.6 Rauschempfindlichkeit mit eigenem Störgeräusch `test_noise.wav` (aus raw_1_6_external_noise.csv)."""
    raw_path = TABLES_DIR / "raw_1_6_external_noise.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Ergebnisse aus Schritt 2 fehlen: {raw_path}")
    raw = pd.read_csv(raw_path)

    order_ids = [
        "single_spectral_konservativ",
        "ref_01_baseline",
        "ref_02_emo_tree_orig",
        "ref_03_emo_tree_noise",
        "ref_04_emo_ema_orig",
        "ref_05_emo_ema_noise",
    ]
    cond_order = ["Clean", "20 dB", "10 dB", "5 dB"]
    raw["m_ord"] = raw["model_id"].map({k: i for i, k in enumerate(order_ids)})
    raw["c_ord"] = raw["condition"].map({k: i for i, k in enumerate(cond_order)})
    raw = raw.sort_values(["m_ord", "c_ord"]).reset_index(drop=True)

    clean_map = raw[raw["condition"] == "Clean"].set_index("model_id")["mean_UA"].to_dict()
    raw["Δmean_UA"] = [
        np.nan if r["condition"] == "Clean" else (r["mean_UA"] - clean_map[r["model_id"]])
        for _, r in raw.iterrows()
    ]

    df_out = raw[[
        "short_name", "variant_id", "hop_sec", "alpha", "condition",
        "mean_UA", "mean_F1", "mean_WA", "seg_UA", "Δmean_UA",
    ]].rename(columns={"short_name": "Modell", "hop_sec": "hop", "condition": "SNR"})
    save_table(
        df_out, "t_1_6_external_noise",
        "Rauschempfindlichkeit auf Emo-DB LOSO mit ungesehenem Störgeräusch (test_noise.wav)",
        "tab:1_6_external_noise", wide=True,
    )

    # SNR-Kurvenplot
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    palette = {
        "single_spectral_konservativ": ("#7f7f7f", "--", "s"),
        "ref_01_baseline": ("#1f77b4", ":", "o"),
        "ref_02_emo_tree_orig": ("#ff7f0e", "-", "^"),
        "ref_03_emo_tree_noise": ("#d62728", "-", "v"),
        "ref_04_emo_ema_orig": ("#2ca02c", "-", "D"),
        "ref_05_emo_ema_noise": ("#9467bd", "-", "P"),
    }
    x = np.arange(len(cond_order))
    for mid in order_ids:
        sub = raw[raw["model_id"] == mid].sort_values("c_ord")
        color, ls, mk = palette[mid]
        lbl = f"{sub['short_name'].iloc[0]} ({sub['variant_id'].iloc[0]})"
        ax.plot(x, sub["mean_UA"].to_numpy(), color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_order)
    ax.set_ylabel("mean_UA (Aussageebene)")
    ax.set_xlabel("Störgeräusch-Stufe (test_noise.wav)")
    ax.set_title("Rauschrobustheit auf ungesehenem Störgeräusch: Top 4 Emo-Modelle vs. Baseline & Einzelmodul")
    ax.legend(loc="lower left", fontsize=8.5)
    save_fig(fig, "fig_1_6_external_noise_snr")
    return df_out


# ---------------------------------------------------------------------------
# Block 2: basis-global-emotions (2.1 – 2.5)
# ---------------------------------------------------------------------------

def evaluate_section_2_1(store: DataStore) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """2.1 Performance der besten In-Domain-Modelle & Baseline auf strict vs. extended (ohne Linguistik)."""
    sw = store.sweep_df
    fus = sw[(sw["model_type"] == "fusion") & (~sw["use_linguistic"])].copy()

    # 1) Baseline + Top 4 Emo auf strict vs extended
    focus_ids = [s for s in REFERENCE_ROSTER if s["model_id"] in {
        "ref_01_baseline", "ref_02_emo_tree_orig", "ref_03_emo_tree_noise",
        "ref_04_emo_ema_orig", "ref_05_emo_ema_noise", "ref_06_ood_noling",
    }]
    rows = []
    for spec in focus_ids:
        r_st = fus[(fus["dataset"] == "ood_concordant_strict") & (fus["variant_id"] == spec["variant_id"]) &
                   (np.isclose(fus["hop_sec"], spec["hop_sec"])) & (np.isclose(fus["alpha"], spec["alpha"]))].iloc[0]
        r_ex = fus[(fus["dataset"] == "ood_concordant") & (fus["variant_id"] == spec["variant_id"]) &
                   (np.isclose(fus["hop_sec"], spec["hop_sec"])) & (np.isclose(fus["alpha"], spec["alpha"]))].iloc[0]
        rows.append({
            "Modell": spec["short_name"],
            "variant_id": spec["variant_id"],
            "hop": spec["hop_sec"], "alpha": spec["alpha"],
            "strict_UA": float(r_st["mean_UA"]), "strict_F1": float(r_st["mean_F1"]), "strict_WA": float(r_st["mean_WA"]),
            "ext_UA": float(r_ex["mean_UA"]), "ext_F1": float(r_ex["mean_F1"]), "ext_WA": float(r_ex["mean_WA"]),
            "ΔUA_ext_strict": float(r_ex["mean_UA"] - r_st["mean_UA"]),
        })
    df_in = pd.DataFrame(rows)
    save_table(
        df_in, "t_2_1_ood_indomain_models",
        "In-Domain-Sieger & Baseline auf basis-global-emotions (strict vs. extended, ohne Linguistik)",
        "tab:2_1_ood_indomain", wide=True,
    )

    # 2) Globale Bestenliste über alle 324 Varianten ohne Linguistik (strict vs. extended)
    key_cols = ["variant_id", "hop_sec", "alpha"]
    s_tbl = fus[fus["dataset"] == "ood_concordant_strict"][[*key_cols, "mean_UA", "mean_F1", "mean_WA"]].rename(
        columns={"mean_UA": "strict_UA", "mean_F1": "strict_F1", "mean_WA": "strict_WA"}
    )
    e_tbl = fus[fus["dataset"] == "ood_concordant"][[*key_cols, "mean_UA", "mean_F1", "mean_WA"]].rename(
        columns={"mean_UA": "ext_UA", "mean_F1": "ext_F1", "mean_WA": "ext_WA"}
    )
    both = s_tbl.merge(e_tbl, on=key_cols)
    both["Ø_UA"] = 0.5 * (both["strict_UA"] + both["ext_UA"])
    both["ΔUA_ext_strict"] = both["ext_UA"] - both["strict_UA"]
    both["Rang_strict"] = both["strict_UA"].rank(ascending=False, method="min").astype(int)
    both["Rang_ext"] = both["ext_UA"].rank(ascending=False, method="min").astype(int)

    top_union = pd.concat([
        both.sort_values("strict_UA", ascending=False).head(3),
        both.sort_values("ext_UA", ascending=False).head(3),
        both.sort_values("Ø_UA", ascending=False).head(3),
    ]).drop_duplicates(subset=key_cols).sort_values("Ø_UA", ascending=False).reset_index(drop=True)
    save_table(
        top_union, "t_2_1_ood_global_top",
        "Globale Top-Varianten auf basis-global-emotions ohne Linguistik (strict vs. extended)",
        "tab:2_1_ood_global_top", int_cols=("Rang_strict", "Rang_ext"), wide=True,
    )

    # Baseline-Variation über alle (hop, alpha) für PO_SO_VO_FO (explicit aus 2.1)
    base_all = both[both["variant_id"] == "PO_SO_VO_FO"].sort_values(["hop_sec", "alpha"]).reset_index(drop=True)
    save_table(
        base_all[["variant_id", "hop_sec", "alpha", "strict_UA", "ext_UA", "Ø_UA", "ΔUA_ext_strict"]],
        "t_2_1_baseline_variation",
        "Baseline (PO_SO_VO_FO) über alle hop- und alpha-Konfigurationen (strict vs. extended, ohne Linguistik)",
        "tab:2_1_baseline_variation",
    )

    # Plot: strict vs extended + CM von TopOOD_NoLing
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    plot_df = pd.concat([
        df_in[["Modell", "strict_UA", "ext_UA"]],
        pd.DataFrame([{
            "Modell": "Strict-Sieger (PO_SE_VE_FE)",
            "strict_UA": float(both.sort_values("strict_UA", ascending=False).iloc[0]["strict_UA"]),
            "ext_UA": float(both.sort_values("strict_UA", ascending=False).iloc[0]["ext_UA"]),
        }]),
    ], ignore_index=True)
    x = np.arange(len(plot_df))
    w = 0.35
    ax.bar(x - w / 2, plot_df["strict_UA"], width=w, label="global-Emo (strict, n=173)", color="#1f77b4")
    ax.bar(x + w / 2, plot_df["ext_UA"], width=w, label="global-Emo (extended, n=221)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Modell"], rotation=18, ha="right")
    ax.set_ylim(0, 0.48)
    ax.set_ylabel("mean_UA (Aussageebene)")
    ax.set_title("Out-of-Domain-Transfer ohne Linguistik: strict vs. extended")
    ax.legend()
    save_fig(fig, "fig_2_1_strict_vs_extended")

    top_ood_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_06_ood_noling")
    P_st, sidx_st, _ = reconstruct_ood_fusion(store, top_ood_spec, "ood_concordant.csv", include_extended=False, use_linguistic=False)
    P_ex, sidx_ex, _ = reconstruct_ood_fusion(store, top_ood_spec, "ood_concordant.csv", include_extended=True, use_linguistic=False)
    _, mean_st, _ = utterance_predictions(P_st, sidx_st)
    _, mean_ex, _ = utterance_predictions(P_ex, sidx_ex)
    plot_cm_pair(
        sidx_st["utt_y"], mean_st, "strict (n=173, UA=0,3863)",
        sidx_ex["utt_y"], mean_ex, "extended (n=221, UA=0,3858)",
        "TopOOD ohne Linguistik (PO_SE_VE_FO, h=0,75, α=0,2)",
        "cm_2_1_top_ood_noling",
    )
    return df_in, top_union, base_all


def evaluate_section_2_2(store: DataStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2.2 Einfluss des Linguistik-Moduls (7 Referenzkandidaten + globaler Sieger mit Linguistik)."""
    sw = store.sweep_df
    fus = sw[sw["model_type"] == "fusion"].copy()

    rows = []
    for spec in REFERENCE_ROSTER:
        for ds, ds_lbl in (("ood_concordant_strict", "strict"), ("ood_concordant", "extended")):
            sub = fus[(fus["dataset"] == ds) & (fus["variant_id"] == spec["variant_id"]) &
                      (np.isclose(fus["hop_sec"], spec["hop_sec"])) & (np.isclose(fus["alpha"], spec["alpha"]))]
            r0 = sub[~sub["use_linguistic"]].iloc[0]
            r1 = sub[sub["use_linguistic"]].iloc[0]
            rows.append({
                "Modell": spec["short_name"],
                "variant_id": spec["variant_id"],
                "hop": spec["hop_sec"], "alpha": spec["alpha"],
                "Subset": ds_lbl,
                "Ohne_UA": float(r0["mean_UA"]), "Mit_UA": float(r1["mean_UA"]),
                "ΔUA": float(r1["mean_UA"] - r0["mean_UA"]),
                "Mit_F1": float(r1["mean_F1"]), "Mit_WA": float(r1["mean_WA"]),
            })
    df_ling = pd.DataFrame(rows)
    save_table(
        df_ling, "t_2_2_ood_linguistic",
        "Einfluss des Linguistik-Moduls auf basis-global-emotions (ohne vs. mit Linguistik)",
        "tab:2_2_ood_linguistic", wide=True,
    )

    # Globale Top-5 mit Linguistik
    key_cols = ["variant_id", "hop_sec", "alpha"]
    s_l = fus[(fus["dataset"] == "ood_concordant_strict") & (fus["use_linguistic"])][
        [*key_cols, "mean_UA", "mean_F1", "mean_WA"]
    ].rename(columns={"mean_UA": "strict_UA", "mean_F1": "strict_F1", "mean_WA": "strict_WA"})
    e_l = fus[(fus["dataset"] == "ood_concordant") & (fus["use_linguistic"])][
        [*key_cols, "mean_UA", "mean_F1", "mean_WA"]
    ].rename(columns={"mean_UA": "ext_UA", "mean_F1": "ext_F1", "mean_WA": "ext_WA"})
    both_l = s_l.merge(e_l, on=key_cols)
    both_l["Ø_UA"] = 0.5 * (both_l["strict_UA"] + both_l["ext_UA"])
    top_l = pd.concat([
        both_l.sort_values("strict_UA", ascending=False).head(3),
        both_l.sort_values("ext_UA", ascending=False).head(3),
        both_l.sort_values("Ø_UA", ascending=False).head(3),
    ]).drop_duplicates(subset=key_cols).sort_values("Ø_UA", ascending=False).reset_index(drop=True)
    save_table(
        top_l, "t_2_2_ood_global_top_ling",
        "Globale Top-Varianten auf basis-global-emotions MIT Linguistik (strict vs. extended)",
        "tab:2_2_ood_global_top_ling", wide=True,
    )

    # Plot: Gewinn durch Linguistik auf strict & extended
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
    for ax, ds_lbl in ((axes[0], "strict (n=173)"), (axes[1], "extended (n=221)")):
        key = ds_lbl.split()[0]
        sub = df_ling[df_ling["Subset"] == key].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["Ohne_UA"], width=w, label="ohne Linguistik", color="#7f7f7f")
        ax.bar(x + w / 2, sub["Mit_UA"], width=w, label="mit Linguistik", color="#2ca02c")
        for i, r in sub.iterrows():
            ax.text(i + w / 2, r["Mit_UA"] + 0.008, f"{r['ΔUA']:+.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Modell"], rotation=22, ha="right", fontsize=8.5)
        ax.set_title(f"global-Emo ({ds_lbl})")
        ax.set_ylim(0, 0.48)
    axes[0].set_ylabel("mean_UA (Aussageebene)")
    axes[1].legend(loc="upper left")
    fig.suptitle("Linguistik-Effekt auf Basis-Global-Emotions (ΔUA über den Balken)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig_2_2_linguistic_gain")

    top_ling_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_07_ood_ling")
    P_st, sidx_st, _ = reconstruct_ood_fusion(store, top_ling_spec, "ood_concordant.csv", include_extended=False, use_linguistic=True)
    P_ex, sidx_ex, _ = reconstruct_ood_fusion(store, top_ling_spec, "ood_concordant.csv", include_extended=True, use_linguistic=True)
    _, mean_st, _ = utterance_predictions(P_st, sidx_st)
    _, mean_ex, _ = utterance_predictions(P_ex, sidx_ex)
    plot_cm_pair(
        sidx_st["utt_y"], mean_st, "strict (n=173, UA=0,4077)",
        sidx_ex["utt_y"], mean_ex, "extended (n=221, UA=0,3927)",
        "TopOOD mit Linguistik (PK_SE_VO_FO, h=0,25, α=0,8)",
        "cm_2_2_top_ood_ling",
    )
    return df_ling, top_l


def evaluate_section_2_3(store: DataStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2.3 Starke (full) vs. schwache (medium) Intensität (+ 35 Neutral) auf streng gepaartem Subset (ohne crying)."""
    rows = []
    emo_rows = []
    # 1:1-Paarungsprüfung der series_id
    _, _, _ = store.get_ood("ood_concordant.csv", 0.5, include_extended=True, intensity=("full", "neutral"), exclude_crying=True)
    df_f_chk, _, _ = store.get_ood("ood_concordant.csv", 0.5, include_extended=True, intensity=("full", "neutral"), exclude_crying=True)
    df_m_chk, _, _ = store.get_ood("ood_concordant.csv", 0.5, include_extended=True, intensity=("medium", "neutral"), exclude_crying=True)
    sf = set(df_f_chk[df_f_chk["original_intensity"] == "full"]["series_id"])
    sm = set(df_m_chk[df_m_chk["original_intensity"] == "medium"]["series_id"])
    assert sf == sm and len(sf) == 87, f"Unerwartete Paarung in 2.3: {len(sf)} vs {len(sm)}"

    for spec in REFERENCE_ROSTER:
        P_f, sidx_f, _ = reconstruct_ood_fusion(
            store, spec, "ood_concordant.csv", include_extended=True,
            intensity=("full", "neutral"), exclude_crying=True, use_linguistic=True,
        )
        P_m, sidx_m, _ = reconstruct_ood_fusion(
            store, spec, "ood_concordant.csv", include_extended=True,
            intensity=("medium", "neutral"), exclude_crying=True, use_linguistic=True,
        )
        mf = evaluate_proba_matrix(P_f, sidx_f)
        mm = evaluate_proba_matrix(P_m, sidx_m)
        rows.append({
            "Modell": spec["short_name"],
            "variant_id": spec["variant_id"],
            "Full_UA": mf["mean_UA"], "Full_F1": mf["mean_F1"], "Full_WA": mf["mean_WA"],
            "Medium_UA": mm["mean_UA"], "Medium_F1": mm["mean_F1"], "Medium_WA": mm["mean_WA"],
            "ΔUA_Full_Med": mf["mean_UA"] - mm["mean_UA"],
        })

        _, mean_f, _ = utterance_predictions(P_f, sidx_f)
        _, mean_m, _ = utterance_predictions(P_m, sidx_m)
        rf = classification_report(sidx_f["utt_y"], mean_f, labels=C.LABELS, output_dict=True, zero_division=0)
        rm = classification_report(sidx_m["utt_y"], mean_m, labels=C.LABELS, output_dict=True, zero_division=0)
        for lbl in C.LABELS:
            emo_rows.append({
                "Modell": spec["short_name"],
                "Emotion": lbl,
                "Full_Recall": float(rf[lbl]["recall"]),
                "Medium_Recall": float(rm[lbl]["recall"]),
                "ΔRecall": float(rf[lbl]["recall"] - rm[lbl]["recall"]),
            })

    df_int = pd.DataFrame(rows)
    df_int_em = pd.DataFrame(emo_rows)
    save_table(
        df_int, "t_2_3_ood_intensity_paired",
        "Starke (Full) vs. schwache (Medium) Intensität inkl. Neutral (streng gepaart, 87+35 je Teilmenge, mit Linguistik)",
        "tab:2_3_intensity_paired", wide=True,
    )
    # Durchschnitt über die 7 Modelle je Emotion für kompakte Tabelle
    df_em_avg = df_int_em.groupby("Emotion", sort=False)[["Full_Recall", "Medium_Recall", "ΔRecall"]].mean().reindex(C.LABELS).reset_index()
    save_table(
        df_em_avg, "t_2_3_ood_intensity_emotions",
        "Mittlerer Recall pro Emotion über alle 7 Referenzmodelle: Full vs. Medium (mit Linguistik)",
        "tab:2_3_intensity_emotions",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    x1 = np.arange(len(df_int))
    w = 0.36
    axes[0].bar(x1 - w / 2, df_int["Full_UA"], width=w, label="Full + Neutral (n=122)", color="#d62728")
    axes[0].bar(x1 + w / 2, df_int["Medium_UA"], width=w, label="Medium + Neutral (n=122)", color="#1f77b4")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(df_int["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("mean_UA")
    axes[0].set_ylim(0, 0.50)
    axes[0].set_title("Gesamt-UA: Full vs. Medium")
    axes[0].legend()

    x2 = np.arange(len(C.LABELS))
    axes[1].bar(x2 - w / 2, df_em_avg["Full_Recall"], width=w, label="Ø Full", color="#d62728")
    axes[1].bar(x2 + w / 2, df_em_avg["Medium_Recall"], width=w, label="Ø Medium", color="#1f77b4")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(C.LABELS, rotation=20, ha="right")
    axes[1].set_ylabel("Mittlerer Recall (über 7 Modelle)")
    axes[1].set_ylim(0, 0.85)
    axes[1].set_title("Klassenweiser Recall: Full vs. Medium")
    axes[1].legend()

    fig.suptitle("Auswirkung emotionaler Intensität (streng gepaart ohne crying, mit Linguistik)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig_2_3_intensity_full_vs_medium")
    return df_int, df_em_avg


def _valence_prob_and_hit(mean_P: np.ndarray, mean_pred: np.ndarray, steer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Berechnet Valenzgruppen-Treffer und Ziel-Valenz-Konfidenz je Äußerung."""
    idx_map = {lbl: i for i, lbl in enumerate(C.LABELS)}
    pos_idx = [idx_map[e] for e in POS_EMOTIONS]
    neg_idx = [idx_map[e] for e in NEG_EMOTIONS]

    val_hit = np.zeros(len(steer), dtype=bool)
    p_steer = np.zeros(len(steer), dtype=float)
    p_val = np.zeros(len(steer), dtype=float)
    p_neu = mean_P[:, idx_map["Neutral"]]

    for i, (pred, st) in enumerate(zip(mean_pred, steer)):
        p_steer[i] = mean_P[i, idx_map[st]]
        if st in POS_EMOTIONS:
            val_hit[i] = pred in POS_EMOTIONS
            p_val[i] = float(mean_P[i, pos_idx].sum())
        else:
            val_hit[i] = pred in NEG_EMOTIONS
            p_val[i] = float(mean_P[i, neg_idx].sum())
    return val_hit, p_steer, p_val, p_neu


def evaluate_section_2_4(store: DataStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2.4 Neutrale Intensität mit emotionalem Text (ood_conflict_stress.csv, n=90): ohne vs. mit Linguistik."""
    rows = []
    steer_rows = []
    for spec in REFERENCE_ROSTER:
        P0, sidx0, _ = reconstruct_ood_fusion(store, spec, "ood_conflict_stress.csv", include_extended=True, use_linguistic=False)
        P1, sidx1, _ = reconstruct_ood_fusion(store, spec, "ood_conflict_stress.csv", include_extended=True, use_linguistic=True)
        _, pred0, mP0 = utterance_predictions(P0, sidx0)
        _, pred1, mP1 = utterance_predictions(P1, sidx1)
        steer = sidx0["utt_meta"]["steer_emotion"]

        vh0, ps0, pv0, pn0 = _valence_prob_and_hit(mP0, pred0, steer)
        vh1, ps1, pv1, pn1 = _valence_prob_and_hit(mP1, pred1, steer)
        diff_pv = pv1 - pv0
        _, p_val_test = wilcoxon(diff_pv) if np.any(diff_pv != 0) else (0.0, 1.0)

        neu_r0, neu_r1 = float(np.mean(pred0 == "Neutral")), float(np.mean(pred1 == "Neutral"))
        ex_r0, ex_r1 = float(np.mean(pred0 == steer)), float(np.mean(pred1 == steer))
        vh_r0, vh_r1 = float(np.mean(vh0)), float(np.mean(vh1))

        rows.append({
            "Modell": spec["short_name"],
            "variant_id": spec["variant_id"],
            "Neutral_ohne": neu_r0, "Neutral_mit": neu_r1,
            "Exakt_Steer_ohne": ex_r0, "Exakt_Steer_mit": ex_r1, "ΔExakt": ex_r1 - ex_r0,
            "Valenz_ohne": vh_r0, "Valenz_mit": vh_r1, "ΔValenz": vh_r1 - vh_r0,
            "ΔP_Steer": float(np.mean(ps1 - ps0)),
            "ΔP_Valenz": float(np.mean(diff_pv)),
            "ΔP_Neutral": float(np.mean(pn1 - pn0)),
            "p_Wilcoxon": float(p_val_test),
        })

        for st_lbl in sorted(set(steer)):
            m = (steer == st_lbl)
            steer_rows.append({
                "Modell": spec["short_name"],
                "Steer_Emotion": st_lbl,
                "n": int(m.sum()),
                "Neutral_mit": float(np.mean(pred1[m] == "Neutral")),
                "Exakt_mit": float(np.mean(pred1[m] == st_lbl)),
                "Valenz_mit": float(np.mean(vh1[m])),
                "ΔP_Steer": float(np.mean(ps1[m] - ps0[m])),
                "ΔP_Valenz": float(np.mean(diff_pv[m])),
            })

    df_conf = pd.DataFrame(rows)
    df_steer = pd.DataFrame(steer_rows)
    save_table(
        df_conf, "t_2_4_ood_neutral_conflict",
        "Neutrale Sprechweise bei emotionalem Text (ood_conflict_stress, n=90): ohne vs. mit Linguistik",
        "tab:2_4_neutral_conflict",
        pct_cols=("Neutral_ohne", "Neutral_mit", "Exakt_Steer_ohne", "Exakt_Steer_mit", "Valenz_ohne", "Valenz_mit"),
        wide=True,
    )
    df_steer_avg = df_steer.groupby("Steer_Emotion", sort=True)[
        ["n", "Neutral_mit", "Exakt_mit", "Valenz_mit", "ΔP_Steer", "ΔP_Valenz"]
    ].mean().reset_index()
    save_table(
        df_steer_avg, "t_2_4_ood_neutral_by_steer",
        "Aufschlüsselung nach Ziel-Emotion (Ø über 7 Modelle, mit Linguistik, ood_conflict_stress)",
        "tab:2_4_neutral_by_steer",
        int_cols=("n",),
        pct_cols=("Neutral_mit", "Exakt_mit", "Valenz_mit"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    x = np.arange(len(df_conf))
    w = 0.25
    axes[0].bar(x - w, df_conf["Valenz_ohne"], width=w, label="Valenz-Treffer (ohne Ling.)", color="#a6bddb")
    axes[0].bar(x, df_conf["Valenz_mit"], width=w, label="Valenz-Treffer (mit Ling.)", color="#1f77b4")
    axes[0].bar(x + w, df_conf["Exakt_Steer_mit"], width=w, label="Exakte Steer-Emotion (mit Ling.)", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_conf["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Anteil Aussagen")
    axes[0].set_ylim(0, 0.90)
    axes[0].set_title("Trefferquote: Valenzrichtung vs. exakter Steer (n=90)")
    axes[0].legend(fontsize=8)

    w2 = 0.28
    axes[1].bar(x - w2, df_conf["ΔP_Valenz"], width=w2, label="ΔP(Valenzgruppe)", color="#2ca02c")
    axes[1].bar(x, df_conf["ΔP_Steer"], width=w2, label="ΔP(Steer-Emotion)", color="#ff7f0e")
    axes[1].bar(x + w2, df_conf["ΔP_Neutral"], width=w2, label="ΔP(Neutral)", color="#7f7f7f")
    axes[1].axhline(0, color="#222222", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_conf["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Mittlerer Konfidenz-Shift (mit − ohne)")
    axes[1].set_title("Verschiebung der Konfidenzmasse durch Linguistik")
    axes[1].legend(fontsize=8)

    fig.suptitle("Neutrale Sprechweise mit emotionalem Text (ood_conflict_stress)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig_2_4_neutral_conflict_shift")
    return df_conf, df_steer_avg


def _convergence_details(P: np.ndarray, sidx: dict[str, Any]) -> dict[str, Any]:
    """Berechnet Einrast-, Treffer- und Vorlauf-Statistiken für einen Stream-Satz."""
    labels = np.asarray(C.LABELS)
    starts = sidx["starts"]
    ends = sidx["ends"]
    utt_y = sidx["utt_y"]
    times = sidx["times"]
    seg_pred = labels[P.argmax(axis=1)]

    utt_rows = []
    streams = []
    for u, (s, e) in enumerate(zip(starts, ends)):
        yt = utt_y[u]
        preds = seg_pred[s:e]
        t_arr = times[s:e]
        p_mat = P[s:e]
        n_seg = len(preds)
        fin = preds[-1]

        ks = n_seg
        while ks > 1 and preds[ks - 2] == fin:
            ks -= 1

        t_stab = float(t_arr[ks - 1]) + C.SEGMENT_SEC
        t_tot = float(t_arr[-1]) + C.SEGMENT_SEC
        saved_sec = max(0.0, t_tot - t_stab)
        saved_pct = float(n_seg - ks) / n_seg

        first_idx = next((i for i, pr in enumerate(preds) if pr == yt), None)
        if first_idx is not None:
            k_first = first_idx + 1
            t_first = float(t_arr[first_idx]) + C.SEGMENT_SEC
            first_lead_sec = max(0.0, t_tot - t_first)
            first_lead_pct = float(n_seg - k_first) / n_seg
        else:
            k_first = np.nan
            first_lead_sec = np.nan
            first_lead_pct = np.nan

        n_flips = int(np.sum(preds[1:] != preds[:-1])) if n_seg > 1 else 0
        streams.append((yt, p_mat, preds, t_arr))
        utt_rows.append({
            "emotion": yt,
            "n_seg": n_seg,
            "final_correct": bool(fin == yt),
            "k_stab": ks,
            "settled_before_end": bool(ks < n_seg),
            "t_stab_s": t_stab,
            "t_total_s": t_tot,
            "saved_sec": saved_sec,
            "saved_pct": saved_pct,
            "has_true_hit": first_idx is not None,
            "first_lead_sec": first_lead_sec,
            "first_lead_pct": first_lead_pct,
            "n_flips": n_flips,
        })

    udf = pd.DataFrame(utt_rows)
    multi = udf[udf["n_seg"] >= 2]
    early = udf[udf["settled_before_end"]]
    corr = udf[udf["final_correct"]]
    hits = udf[udf["has_true_hit"]]
    return udf, streams, {
        "settled_before_end_pct": float(multi["settled_before_end"].mean()),
        "settled_correct_pct": float(early["final_correct"].mean()) if len(early) else np.nan,
        "mean_k_stab": float(udf["k_stab"].mean()),
        "mean_t_stab_s": float(udf["t_stab_s"].mean()),
        "mean_n_flips": float(udf["n_flips"].mean()),
        "all_saved_sec": float(udf["saved_sec"].mean()),
        "all_saved_pct": float(udf["saved_pct"].mean()),
        "corr_saved_sec": float(corr["saved_sec"].mean()) if len(corr) else np.nan,
        "corr_saved_pct": float(corr["saved_pct"].mean()) if len(corr) else np.nan,
        "first_hit_pct": float(udf["has_true_hit"].mean()),
        "hits_first_lead_sec": float(hits["first_lead_sec"].mean()) if len(hits) else np.nan,
        "hits_first_lead_pct": float(hits["first_lead_pct"].mean()) if len(hits) else np.nan,
        "corr_first_lead_sec": float(corr["first_lead_sec"].mean()) if len(corr) else np.nan,
        "corr_first_lead_pct": float(corr["first_lead_pct"].mean()) if len(corr) else np.nan,
    }


def evaluate_section_2_5(store: DataStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2.5 Konvergenz Richtung letztes Segment auf `ood_concordant` (extended, n=221, mit Linguistik)."""
    labels = np.asarray(C.LABELS)
    t_cuts = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, np.inf)

    conv_rows = []
    time_rows = []
    for spec in REFERENCE_ROSTER:
        P, sidx, _ = reconstruct_ood_fusion(store, spec, "ood_concordant.csv", include_extended=True, use_linguistic=True)
        m = evaluate_proba_matrix(P, sidx)
        udf, streams, det = _convergence_details(P, sidx)
        conv_rows.append({
            "Modell": spec["short_name"],
            "variant_id": spec["variant_id"],
            "hop": spec["hop_sec"],
            "alpha": spec["alpha"],
            "mean_UA": m["mean_UA"],
            "last_UA": m["last_UA"], "last_F1": m["last_F1"], "last_WA": m["last_WA"],
            "last5_UA": m["last5_UA"], "last5_F1": m["last5_F1"], "last5_WA": m["last5_WA"],
            **det,
        })

        # Zeit-normierte Konvergenzkurve über verstrichene Audiozeit t_cut (Sekunden)
        y_all = [s[0] for s in streams]
        for tc in t_cuts:
            held_last, held_mean = [], []
            for _, p_mat, preds, t_arr in streams:
                if np.isinf(tc):
                    kk = len(preds)
                else:
                    # Mindestens 1 Segment, sonst alle Segmente mit Segment-Ende <= t_cut
                    n_le = int(np.sum((t_arr + C.SEGMENT_SEC) <= tc + 1e-9))
                    kk = max(1, n_le)
                held_last.append(preds[kk - 1])
                held_mean.append(labels[int(p_mat[:kk].mean(axis=0).argmax())])
            ml = compute_metrics(y_all, held_last)
            mm = compute_metrics(y_all, held_mean)
            time_rows.append({
                "Modell": spec["short_name"],
                "Zeit_s": "Ende" if np.isinf(tc) else f"{tc:g} s",
                "t_num": 18.0 if np.isinf(tc) else float(tc),
                "held_last_UA": ml["UA"],
                "held_mean_UA": mm["UA"],
            })

    df_conv = pd.DataFrame(conv_rows)
    df_time = pd.DataFrame(time_rows)
    save_table(
        df_conv, "t_2_5_ood_convergence",
        "Konvergenz Richtung letztes Segment (ood_concordant extended, n=221, mit Linguistik)",
        "tab:2_5_convergence",
        pct_cols=(
            "settled_before_end_pct", "settled_correct_pct", "all_saved_pct",
            "corr_saved_pct", "first_hit_pct", "hits_first_lead_pct", "corr_first_lead_pct",
        ),
        wide=True,
    )
    piv_last = df_time.pivot(index="Modell", columns="Zeit_s", values="held_last_UA")
    col_order = [f"{tc:g} s" for tc in t_cuts if not np.isinf(tc)] + ["Ende"]
    piv_last = piv_last.reindex(index=df_conv["Modell"], columns=col_order).reset_index()
    save_table(
        piv_last, "t_2_5_convergence_over_time",
        "Zeitlicher Verlauf der kumulativen last-UA über Audio-Laufzeit (ood_concordant extended)",
        "tab:2_5_convergence_time", wide=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    for idx, spec in enumerate(REFERENCE_ROSTER):
        sub = df_time[df_time["Modell"] == spec["short_name"]].sort_values("t_num")
        axes[0].plot(sub["t_num"], sub["held_last_UA"], marker="o", markersize=4, linewidth=1.8,
                     color=colors[idx], label=spec["short_name"])
    axes[0].set_xticks([1, 2, 3, 5, 8, 10, 12, 15, 18])
    axes[0].set_xticklabels(["1s", "2s", "3s", "5s", "8s", "10s", "12s", "15s", "Ende"])
    axes[0].set_ylabel("held_last_UA")
    axes[0].set_xlabel("Verstrichene Audiozeit")
    axes[0].set_title("Kumulative Entwicklung von last_UA über die Zeit")
    axes[0].legend(fontsize=7.5, loc="lower right")

    x = np.arange(len(df_conv))
    w = 0.36
    axes[1].bar(x - w / 2, df_conv["corr_saved_sec"], width=w, label="Stabiles Einrasten vor Ende (korr. Auss.)", color="#1f77b4")
    axes[1].bar(x + w / 2, df_conv["corr_first_lead_sec"], width=w, label="Erster Treffer vor Ende (korr. Auss.)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_conv["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Vorlaufzeit vor Aussage-Ende (s)")
    axes[1].set_title("Vorlaufzeit vor Ende bei korrekten last-Vorhersagen")
    axes[1].legend(fontsize=8)

    fig.suptitle("Konvergenz Richtung letztes Segment (ood_concordant, Ø 12,5 s, mit Linguistik)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig_2_5_convergence_curves")
    return df_conv, piv_last


# ---------------------------------------------------------------------------
# Gesamtreport (EVALUATION_REPORT.md)
# ---------------------------------------------------------------------------

def write_markdown_report(
    s13: Mapping[str, Any],
    s14: tuple[pd.DataFrame, pd.DataFrame],
    s15: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    s16: pd.DataFrame,
    s21: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    s22: tuple[pd.DataFrame, pd.DataFrame],
    s23: tuple[pd.DataFrame, pd.DataFrame],
    s24: tuple[pd.DataFrame, pd.DataFrame],
    s25: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Erstellt den strukturierten Markdown-Gesamtreport `results/EVALUATION_REPORT.md`."""
    df_comp, df_agree = s14
    df_champs, _, df_sens = s15
    df_in, top_union_21, _ = s21
    df_ling, top_l_22 = s22
    df_int, df_int_em = s23
    df_conf, df_steer_avg = s24
    df_conv, _ = s25

    def _md(df, float_fmt=".4f"):
        return df.to_markdown(index=False, floatfmt=float_fmt) if hasattr(df, "to_markdown") else df.to_string(index=False)

    # Wegen fehlendem tabulate in venv sauber selbst als GitHub-Markdown-Tabelle formatieren
    def to_md(df, pct_cols=(), int_cols=()):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if pd.isna(v):
                    cells.append("-")
                elif c in int_cols:
                    cells.append(f"{int(round(float(v)))}")
                elif c in pct_cols:
                    cells.append(f"{float(v) * 100:.1f}%")
                elif isinstance(v, (float, np.floating)):
                    cells.append(f"{float(v):.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    # Hilfswerte für prägnante Antworten
    p_var = s13["1_1"]["df_var"]
    s_var = s13["1_2"]["df_var"]
    v_var = s13["1_3"]["df_var"]
    oracle_utt = float(df_agree.loc[df_agree["Kennzahl"].str.startswith("Orakel"), "Aussageebene"].iloc[0])
    oracle_seg = float(df_agree.loc[df_agree["Kennzahl"].str.startswith("Orakel"), "Segmentebene"].iloc[0])

    top_ling_gain = df_ling[df_ling["Subset"] == "strict"].sort_values("ΔUA", ascending=False).iloc[0]

    p_noise_best = p_var[p_var["Bedingung"] == "Noise (10 dB)"].sort_values("mean_UA", ascending=False).iloc[0]
    s_noise_best = s_var[s_var["Bedingung"] == "Noise (10 dB)"].sort_values("mean_UA", ascending=False).iloc[0]
    v_noise_best = v_var[v_var["Bedingung"] == "Noise (10 dB)"].sort_values("mean_UA", ascending=False).iloc[0]

    md = f"""# Strukturierter Evaluationsreport (1.1–1.6 & 2.1–2.5)

Dieser Report fasst alle verifizierten Ergebnisse entlang des neuen Testplans zusammen. Primäre Evaluationsmetrik ist **UA** (*Unweighted Accuracy*), ergänzt um **Macro-F1** und **WA** (*Weighted Accuracy*). Alle LaTeX-Tabellen liegen unter `Pipeline/results/tables/` und alle deutsch beschrifteten Plots (PNG/PDF) unter `Pipeline/results/plots/`.

---

## 1. Emo-DB (In-Domain, LOSO über 10 Sprecher, 535 Aussagen)

### 1.1 Prosodisches Modul (`hop = 0,5 s`)
- **Stärkste Variante Segmentebene:** `Konservativ` (`seg_UA = {p_var[(p_var['Variante']=='Konservativ')&(p_var['Bedingung']=='Clean')]['seg_UA'].iloc[0]:.4f}`, knapp vor `CV-Optimum` mit `{p_var[(p_var['Variante']=='CV-Optimum')&(p_var['Bedingung']=='Clean')]['seg_UA'].iloc[0]:.4f}`).
- **Stärkste Variante Aussageebene:** `Konservativ` (`mean_UA = {p_var[(p_var['Variante']=='Konservativ')&(p_var['Bedingung']=='Clean')]['mean_UA'].iloc[0]:.4f}`, `mean_F1 = {p_var[(p_var['Variante']=='Konservativ')&(p_var['Bedingung']=='Clean')]['mean_F1'].iloc[0]:.4f}`, `mean_WA = {p_var[(p_var['Variante']=='Konservativ')&(p_var['Bedingung']=='Clean')]['mean_WA'].iloc[0]:.4f}`).
- **Verhalten bei Noise (`noise_10db`):** `Expressiv` ist am rauschstabilsten (`{p_var[(p_var['Variante']=='Expressiv')&(p_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`, stärkstes verrauschtes Prosodie-Modell mit `mean_UA = {p_noise_best['mean_UA']:.4f}`), gefolgt von `CV-Optimum` (`{p_var[(p_var['Variante']=='CV-Optimum')&(p_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`) und `Konservativ` (`{p_var[(p_var['Variante']=='Konservativ')&(p_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`).
- **Emotionen:** Siehe [t_1_1_prosodic_emotions.csv](tables/t_1_1_prosodic_emotions.csv) & [cm_1_1_prosodic_best.png](plots/cm_1_1_prosodic_best.png).

{to_md(p_var)}

### 1.2 Spektrales Modul (`hop = 0,5 s`)
- **Stärkste Variante Segmentebene:** `Konservativ` (`seg_UA = {s_var[(s_var['Variante']=='Konservativ')&(s_var['Bedingung']=='Clean')]['seg_UA'].iloc[0]:.4f}`).
- **Stärkste Variante Aussageebene:** `Konservativ` (`mean_UA = {s_var[(s_var['Variante']=='Konservativ')&(s_var['Bedingung']=='Clean')]['mean_UA'].iloc[0]:.4f}`, `mean_F1 = {s_var[(s_var['Variante']=='Konservativ')&(s_var['Bedingung']=='Clean')]['mean_F1'].iloc[0]:.4f}`, `mean_WA = {s_var[(s_var['Variante']=='Konservativ')&(s_var['Bedingung']=='Clean')]['mean_WA'].iloc[0]:.4f}`).
- **Verhalten bei Noise (`noise_10db`):** `CV-Optimum` zeigt den geringsten Rauschabfall (`{s_var[(s_var['Variante']=='CV-Optimum')&(s_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`) und übernimmt unter `10 dB` mit `{s_noise_best['mean_UA']:.4f}` die Führung (`{s_noise_best['Variante']}`), während `Konservativ` stärker abfällt (`{s_var[(s_var['Variante']=='Konservativ')&(s_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`).
- **Emotionen:** Siehe [t_1_2_spectral_emotions.csv](tables/t_1_2_spectral_emotions.csv) & [cm_1_2_spectral_best.png](plots/cm_1_2_spectral_best.png).

{to_md(s_var)}

### 1.3 Voice-Quality-Modul (`hop = 0,5 s`)
- **Stärkste Variante Segmentebene:** `CV-Optimum` (`seg_UA = {v_var[(v_var['Variante']=='CV-Optimum')&(v_var['Bedingung']=='Clean')]['seg_UA'].iloc[0]:.4f}`).
- **Stärkste Variante Aussageebene:** `CV-Optimum` (`mean_UA = {v_var[(v_var['Variante']=='CV-Optimum')&(v_var['Bedingung']=='Clean')]['mean_UA'].iloc[0]:.4f}`, `mean_F1 = {v_var[(v_var['Variante']=='CV-Optimum')&(v_var['Bedingung']=='Clean')]['mean_F1'].iloc[0]:.4f}`, `mean_WA = {v_var[(v_var['Variante']=='CV-Optimum')&(v_var['Bedingung']=='Clean')]['mean_WA'].iloc[0]:.4f}`).
- **Verhalten bei Noise (`noise_10db`):** `Konservativ` (`{v_var[(v_var['Variante']=='Konservativ')&(v_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`) und `CV-Optimum` (`{v_var[(v_var['Variante']=='CV-Optimum')&(v_var['Bedingung']=='Noise (10 dB)')]['Δmean_UA'].iloc[0]:+.4f}`) verlieren spürbar, während `{v_noise_best['Variante']}` durch Anpassung an die Trainings-Rauschaugmentation sogar um `{v_noise_best['Δmean_UA']:+.4f}` auf `{v_noise_best['mean_UA']:.4f}` zulegt.
- **Emotionen:** Siehe [t_1_3_vq_emotions.csv](tables/t_1_3_vq_emotions.csv) & [cm_1_3_vq_best.png](plots/cm_1_3_vq_best.png).

{to_md(v_var)}

### 1.4 Einzelmodule Nebeneinander (`hop = 0,5 s`)
- **Theoretisches Orakel-Potenzial:** Auf Aussageebene liegt bei **{oracle_utt*100:.1f}%** (Segmentebene **{oracle_seg*100:.1f}%**) mindestens eines der drei Module richtig – deutlich über dem stärksten Einzelmodul (`Spektral: 63,8% UA`).
- Siehe [fig_1_4_module_emotions.png](plots/fig_1_4_module_emotions.png) und [t_1_4_complementarity.csv](tables/t_1_4_complementarity.csv).

{to_md(df_comp, int_cols=("n",))}

### 1.5 Akustische Fusion (ohne Linguistik)
- **Top 4 Champions:**
  - Tree Original: `PE_SO_VO_FK` (`hop=0.5, α=0.8`, `mean_UA=0.6502`)
  - Tree Noise: `PE_SE_VK_FK` (`hop=0.25, α=0.2`, `mean_UA=0.6227`)
  - EMA Original: `PE_SK_VO_FEMA` (`hop=0.5, α=0.8`, `mean_UA=0.6506`)
  - EMA Noise: `PO_SK_VO_FEMA` (`hop=0.25, α=0.2`, `mean_UA=0.6388`)
- Siehe [cm_1_5_fusion_champions.png](plots/cm_1_5_fusion_champions.png), [fig_1_5_alpha_hop_effects.png](plots/fig_1_5_alpha_hop_effects.png) und [t_1_5_alpha_hop_sensitivity.csv](tables/t_1_5_alpha_hop_sensitivity.csv).

{to_md(df_champs)}

### 1.6 Rauschempfindlichkeit auf eigenem Störgeräusch (`test_noise.wav`)
- Vergleich von Clean, 20 dB, 10 dB und 5 dB für die Top 4 Emo-Modelle, Baseline und `spectral:konservativ` (siehe [fig_1_6_external_noise_snr.png](plots/fig_1_6_external_noise_snr.png)).

{to_md(s16)}

---

## 2. basis-global-emotions (Out-of-Domain)

### 2.1 In-Domain-Modelle auf `strict` vs. `extended` (ohne Linguistik)
- **Gibt es auf `extended` Einbrüche?** Bei nahezu allen Top-Modellen sinkt die Performance moderat durch `excited`/`crying`; der `extended`-Sieger `PO_SE_VE_FO` (`hop=0.75, α=0.2`) bleibt dagegen zwischen `strict (0.3863)` und `extended (0.3858)` nahezu verlustfrei (`Δ = -0.0005`).
- **Sind `strict` und `extended` gleich beim Gesamtsieger?** Knapp nein: auf `strict` gewinnt `PO_SE_VE_FE` (`hop=0.25, α=0.8`, `0.3881`), fällt auf `extended` aber auf `0.3735`. Über den Schnitt beider Teilmengen ist `PO_SE_VE_FO` am stärksten (`0.3861`).

{to_md(df_in)}

{to_md(top_union_21, int_cols=("Rang_strict", "Rang_ext"))}

### 2.2 Einfluss des Linguistik-Moduls
- **Stärkster Zugewinn:** `{top_ling_gain['Modell']}` (`{top_ling_gain['variant_id']}`) profitiert mit **`{top_ling_gain['ΔUA']:+.4f}`** (`strict`) am stärksten von der Linguistik.
- **Neuer Gesamtsieger mit Linguistik:** Das 2.1-Bestmodell (`PO_SE_VE_FO`) verliert mit Linguistik leicht (`-0.0130`). Neuer Gesamtsieger über alle Varianten mit Linguistik ist **`PK_SE_VO_FO` (`hop=0.25, α=0.8`)** mit `strict = 0.4077` und `extended = 0.3927`.

{to_md(df_ling)}

### 2.3 Starke (`full`) vs. Schwache (`medium`) Intensität (+ Neutral, streng gepaart ohne `crying`)
{to_md(df_int)}

### 2.4 Neutrale Intensität bei emotionalem Text (`ood_conflict_stress`, n=90)
{to_md(df_conf, pct_cols=("Neutral_ohne", "Neutral_mit", "Exakt_Steer_ohne", "Exakt_Steer_mit", "Valenz_ohne", "Valenz_mit"))}

### 2.5 Konvergenz Richtung letztes Segment (`ood_concordant`, n=221, Ø 12,5 s, mit Linguistik)
{to_md(df_conv, pct_cols=("settled_before_end_pct", "settled_correct_pct", "all_saved_pct", "corr_saved_pct", "first_hit_pct", "hits_first_lead_pct", "corr_first_lead_pct"))}
"""
    tmp = REPORT_PATH.with_name(f".{REPORT_PATH.name}.{os.getpid()}.tmp")
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, REPORT_PATH)
    print(f"[report] gespeichert in {REPORT_PATH}")


def main() -> None:
    """CLI-Einstiegspunkt zur Reproduktion aller Auswertungsabschnitte (1.1–1.6 und 2.1–2.5)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-verify", action="store_true", help="Überspringt Assertions gegen sweep_variants.csv")
    args = ap.parse_args()

    t0 = time.perf_counter()
    store = DataStore()
    if not args.skip_verify:
        verify_against_sweep_csv(store)

    s13, best_single = evaluate_sections_1_1_to_1_3(store)
    s14 = evaluate_section_1_4(store, best_single)
    s15 = evaluate_section_1_5(store, best_single)
    s16 = evaluate_section_1_6()
    s21 = evaluate_section_2_1(store)
    s22 = evaluate_section_2_2(store)
    s23 = evaluate_section_2_3(store)
    s24 = evaluate_section_2_4(store)
    s25 = evaluate_section_2_5(store)

    write_markdown_report(s13, s14, s15, s16, s21, s22, s23, s24, s25)
    print(f"[done] Gesamtauswertung abgeschlossen in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
