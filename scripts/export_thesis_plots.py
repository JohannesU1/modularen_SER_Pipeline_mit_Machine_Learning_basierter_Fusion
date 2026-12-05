# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Reproduzierbarer Neu-Export aller 14 Ergebnis-Grafiken für Kapitel 5.

Liest ausschließlich aus den bestehenden Ergebnissen und Caches unter `Pipeline/`
und erzeugt bereinigte Vektor-PDFs (optional zusätzlich 180-dpi-PNGs):
  - ohne doppelte Hauptüberschriften (`fig.suptitle`), Teilplot-Titel bleiben erhalten
  - mit deutschen Dezimalkommas und Prozent-Formatierung passend zu Text & Tabellen

Aufruf (im Ordner `Pipeline/`):
  python -m scripts.export_thesis_plots [--out-dir results/plots] [--with-png]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

PIPELINE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_TABLES_DIR: Path = PIPELINE_DIR / "results" / "tables"
DEFAULT_OUT_DIR: Path = PIPELINE_DIR / "results" / "plots"

sys.path.insert(0, str(PIPELINE_DIR))

from ser import config as C  # noqa: E402
from scripts.export_reference_models import REFERENCE_ROSTER  # noqa: E402
from scripts.evaluate_plan_structured import (  # noqa: E402
    DataStore,
    reconstruct_emodb_single,
    reconstruct_emodb_fusion,
    reconstruct_ood_fusion,
    utterance_predictions,
)
from scripts.sweep_variants import MOD_NAMES  # noqa: E402

# Aktive Ausgabepfade (per CLI-Argument in main() konfigurierbar)
TABLES_DIR: Path = DEFAULT_TABLES_DIR
OUT_PDF_DIR: Path = DEFAULT_OUT_DIR
OUT_PNG_DIR: Path | None = None

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#444444",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
    }
)


def fmt_pct_axis(decimals: int = 0) -> FuncFormatter:
    """Erzeugt einen Matplotlib-Formatter für Prozentachsen mit deutschem Komma."""

    def _fn(x: float, _pos: Any) -> str:
        val = x * 100.0
        if decimals == 0:
            return f"{val:.0f} %"
        return f"{val:.{decimals}f} %".replace(".", ",")

    return FuncFormatter(_fn)


def fmt_pp_axis(decimals: int = 1) -> FuncFormatter:
    """Erzeugt einen Matplotlib-Formatter für Prozentpunkt-Differenzen (`%p`) mit deutschem Komma."""

    def _fn(x: float, _pos: Any) -> str:
        val = x * 100.0
        return f"{val:+.{decimals}f} %p".replace(".", ",") if abs(val) > 1e-9 else "0 %p"

    return FuncFormatter(_fn)


def de_num(val: float, decimals: int = 1) -> str:
    """Formatiert eine Gleitkommazahl mit deutschem Dezimalkomma."""
    return f"{val:.{decimals}f}".replace(".", ",")


def save_fig(fig: Figure, stem: str) -> None:
    """Speichert eine Matplotlib-Figur als PDF in `OUT_PDF_DIR` und optional als PNG in `OUT_PNG_DIR`."""
    OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_PDF_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    if OUT_PNG_DIR is not None:
        OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)
        png_path = OUT_PNG_DIR / f"{stem}.png"
        fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot-ok] {stem}.pdf")


def plot_cm_pair(
    y_true_a: Any,
    y_pred_a: Any,
    title_a: str,
    y_true_b: Any,
    y_pred_b: Any,
    title_b: str,
    stem: str,
) -> None:
    """Zeichnet zwei normalisierte Konfusionsmatrizen nebeneinander und speichert sie unter `stem`."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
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
                txt = de_num(val * 100.0, 1) if val > 0.0 else "0,0"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.0)
    axes[0].set_ylabel("Wahre Emotion")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(fmt_pct_axis(0))
    cbar.set_label("Zeilenanteil / Recall (%)")
    save_fig(fig, stem)


def export_block_1(store: DataStore) -> None:
    """Erzeugt alle Abbildungen und Konfusionsmatrizen für Block 1 (Emo-DB In-Domain 1.1–1.6)."""
    # 1.1–1.3 Einzelmodule
    best_single: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    mod_meta = [
        ("1_1", "prosodic", "Konservativ"),
        ("1_2", "spectral", "Konservativ"),
        ("1_3", "voice_quality", "CV-Optimum"),
    ]
    var_map = {"Konservativ": "konservativ", "CV-Optimum": "cv_optimum"}
    for sec_tag, mod_name, best_lbl in mod_meta:
        v = var_map[best_lbl]
        _, sidx_c, _, mean_c = (lambda r: (*r[:2], None, utterance_predictions(r[0], r[1])[1]))(
            reconstruct_emodb_single(store, 0.5, mod_name, v, "none")
        )
        _, sidx_n, _, mean_n = (lambda r: (*r[:2], None, utterance_predictions(r[0], r[1])[1]))(
            reconstruct_emodb_single(store, 0.5, mod_name, v, "noise_10db")
        )
        best_single[mod_name] = (sidx_c, mean_c)
        plot_cm_pair(
            sidx_c["utt_y"],
            mean_c,
            f"Clean ({best_lbl})",
            sidx_n["utt_y"],
            mean_n,
            f"10 dB Rauschen ({best_lbl})",
            f"cm_{sec_tag}_{mod_name}_best",
        )

    # 1.4 Einzelmodule vs. EMA-Fusion
    reps = {
        m: classification_report(
            best_single[m][0]["utt_y"], best_single[m][1], labels=C.LABELS, output_dict=True, zero_division=0
        )
        for m in MOD_NAMES
    }
    ema_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_04_emo_ema_orig")
    P_ema, sidx_ema, _ = reconstruct_emodb_fusion(store, ema_spec, "none")
    _, mean_ema, _ = utterance_predictions(P_ema, sidx_ema)
    rep_ema = classification_report(sidx_ema["utt_y"], mean_ema, labels=C.LABELS, output_dict=True, zero_division=0)

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    x = np.arange(len(C.LABELS))
    w = 0.2
    ax.bar(x - 1.5 * w, [reps["prosodic"][l]["recall"] for l in C.LABELS], width=w, label="Prosodisch (K)", color="#1f77b4")
    ax.bar(x - 0.5 * w, [reps["spectral"][l]["recall"] for l in C.LABELS], width=w, label="Spektral (K)", color="#2ca02c")
    ax.bar(x + 0.5 * w, [reps["voice_quality"][l]["recall"] for l in C.LABELS], width=w, label="Voice Quality (O)", color="#ff7f0e")
    ax.bar(x + 1.5 * w, [rep_ema[l]["recall"] for l in C.LABELS], width=w, label="EMA-Fusion (PE_SK_VO_FEMA)", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(C.LABELS)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(fmt_pct_axis(0))
    ax.set_ylabel("Recall auf Aussageebene")
    ax.legend(loc="upper right", ncol=2)
    save_fig(fig, "fig_1_4_module_emotions")

    # 1.5 Konfusionsmatrizen Clean: Tree vs. EMA Champion
    t_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_02_emo_tree_orig")
    P_t, sidx_t, _ = reconstruct_emodb_fusion(store, t_spec, "none")
    _, mean_t, _ = utterance_predictions(P_t, sidx_t)
    plot_cm_pair(
        sidx_t["utt_y"],
        mean_t,
        "Fusionsbaum (PE_SO_VO_FK, h=0,5 s, α=0,8)",
        sidx_ema["utt_y"],
        mean_ema,
        "EMA-Fusion (PE_SK_VO_FEMA, h=0,5 s, α=0,8)",
        "cm_1_5_fusion_champions",
    )

    # 1.5 Alpha- & Hop-Sensitivität
    df_sens = pd.read_csv(TABLES_DIR / "t_1_5_alpha_hop_sensitivity.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), sharey=True)
    rule_styles: list[tuple[str, str, str, Any]] = [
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
        sub["x_lbl"] = [f"h={de_num(r.hop, 2)}\nα={de_num(r.alpha, 1)}" for _, r in sub.iterrows()]
        x = np.arange(len(sub))
        for col, lbl, color, ls in rule_styles:
            ax.plot(
                x,
                sub[col].to_numpy(),
                marker="o",
                markersize=4.5,
                linewidth=1.8,
                label=lbl,
                color=color,
                linestyle=ls,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["x_lbl"], fontsize=8)
        ax.set_title(f"{cond} – {ftype} (Ø UA über Varianten)")
        ax.set_ylim(0.42, 0.66)
        ax.yaxis.set_major_formatter(fmt_pct_axis(0))
        if ax in (axes[0, 0], axes[1, 0]):
            ax.set_ylabel("Unweighted Accuracy (UA)")
    axes[0, 1].legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "fig_1_5_alpha_hop_effects")

    # 1.6 Externe Störgeräusch-SNR-Kurven
    raw = pd.read_csv(TABLES_DIR / "raw_1_6_external_noise.csv")
    order_ids = [
        "single_spectral_konservativ",
        "ref_01_baseline",
        "ref_02_emo_tree_orig",
        "ref_03_emo_tree_noise",
        "ref_04_emo_ema_orig",
        "ref_05_emo_ema_noise",
    ]
    cond_order = ["Clean", "20 dB", "10 dB", "5 dB"]
    raw["c_ord"] = raw["condition"].map({k: i for i, k in enumerate(cond_order)})
    palette = {
        "single_spectral_konservativ": ("#7f7f7f", "--", "s"),
        "ref_01_baseline": ("#1f77b4", ":", "o"),
        "ref_02_emo_tree_orig": ("#ff7f0e", "-", "^"),
        "ref_03_emo_tree_noise": ("#d62728", "-", "v"),
        "ref_04_emo_ema_orig": ("#2ca02c", "-", "D"),
        "ref_05_emo_ema_noise": ("#9467bd", "-", "P"),
    }
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    x = np.arange(len(cond_order))
    for mid in order_ids:
        sub = raw[raw["model_id"] == mid].sort_values("c_ord")
        color, ls, mk = palette[mid]
        lbl = f"{sub['short_name'].iloc[0]} ({sub['variant_id'].iloc[0]})"
        ax.plot(x, sub["mean_UA"].to_numpy(), color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_order)
    ax.yaxis.set_major_formatter(fmt_pct_axis(0))
    ax.set_ylabel("mean-UA (Aussageebene)")
    ax.set_xlabel("Störgeräusch-Stufe (test_noise.wav)")
    ax.legend(loc="lower left", fontsize=8.5)
    save_fig(fig, "fig_1_6_external_noise_snr")


def export_block_2(store: DataStore) -> None:
    """Erzeugt alle Abbildungen und Konfusionsmatrizen für Block 2 (Out-of-Domain 2.1–2.5)."""
    # 2.1 Strict vs. Extended
    df_in = pd.read_csv(TABLES_DIR / "t_2_1_ood_indomain_models.csv")
    df_top = pd.read_csv(TABLES_DIR / "t_2_1_ood_global_top.csv")
    strict_top = df_top.sort_values("strict_UA", ascending=False).iloc[0]
    plot_df = pd.concat(
        [
            df_in[["Modell", "strict_UA", "ext_UA"]],
            pd.DataFrame(
                [
                    {
                        "Modell": f"Strict-Sieger ({strict_top['variant_id']})",
                        "strict_UA": float(strict_top["strict_UA"]),
                        "ext_UA": float(strict_top["ext_UA"]),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    x = np.arange(len(plot_df))
    w = 0.35
    ax.bar(x - w / 2, plot_df["strict_UA"], width=w, label="strict (n = 173)", color="#1f77b4")
    ax.bar(x + w / 2, plot_df["ext_UA"], width=w, label="extended (n = 221)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Modell"], rotation=18, ha="right")
    ax.set_ylim(0, 0.46)
    ax.yaxis.set_major_formatter(fmt_pct_axis(0))
    ax.set_ylabel("mean-UA (Aussageebene)")
    ax.legend(loc="upper left")
    save_fig(fig, "fig_2_1_strict_vs_extended")

    # 2.1 CM TopOOD ohne Linguistik
    top_ood_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_06_ood_noling")
    P_st, sidx_st, _ = reconstruct_ood_fusion(store, top_ood_spec, "ood_concordant.csv", include_extended=False, use_linguistic=False)
    P_ex, sidx_ex, _ = reconstruct_ood_fusion(store, top_ood_spec, "ood_concordant.csv", include_extended=True, use_linguistic=False)
    _, mean_st, _ = utterance_predictions(P_st, sidx_st)
    _, mean_ex, _ = utterance_predictions(P_ex, sidx_ex)
    plot_cm_pair(
        sidx_st["utt_y"],
        mean_st,
        "strict (n = 173, UA = 38,63 %)",
        sidx_ex["utt_y"],
        mean_ex,
        "extended (n = 221, UA = 38,58 %)",
        "cm_2_1_top_ood_noling",
    )

    # 2.2 Linguistik-Gewinn
    df_ling = pd.read_csv(TABLES_DIR / "t_2_2_ood_linguistic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True)
    for ax, ds_lbl in ((axes[0], "strict (n = 173)"), (axes[1], "extended (n = 221)")):
        key = ds_lbl.split()[0]
        sub = df_ling[df_ling["Subset"] == key].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["Ohne_UA"], width=w, label="ohne Linguistik", color="#7f7f7f")
        ax.bar(x + w / 2, sub["Mit_UA"], width=w, label="mit Linguistik", color="#2ca02c")
        for i, r in sub.iterrows():
            y_top = max(float(r["Ohne_UA"]), float(r["Mit_UA"]))
            d_pp = float(r["ΔUA"]) * 100.0
            d_color = "#b22222" if d_pp < 0 else "#111111"
            ax.text(
                i,
                y_top + 0.010,
                f"{de_num(d_pp, 1).replace('-', '−') if d_pp < 0 else '+' + de_num(d_pp, 1)} %p",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=d_color,
                fontweight="semibold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Modell"], rotation=22, ha="right", fontsize=8.5)
        ax.set_title(f"basis-global-emotions ({ds_lbl})")
        ax.set_ylim(0, 0.48)
        ax.yaxis.set_major_formatter(fmt_pct_axis(0))
    axes[0].set_ylabel("mean-UA (Aussageebene)")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig_2_2_linguistic_gain")

    # 2.2 CM TopOOD mit Linguistik
    top_ling_spec = next(s for s in REFERENCE_ROSTER if s["model_id"] == "ref_07_ood_ling")
    P_st, sidx_st, _ = reconstruct_ood_fusion(store, top_ling_spec, "ood_concordant.csv", include_extended=False, use_linguistic=True)
    P_ex, sidx_ex, _ = reconstruct_ood_fusion(store, top_ling_spec, "ood_concordant.csv", include_extended=True, use_linguistic=True)
    _, mean_st, _ = utterance_predictions(P_st, sidx_st)
    _, mean_ex, _ = utterance_predictions(P_ex, sidx_ex)
    plot_cm_pair(
        sidx_st["utt_y"],
        mean_st,
        "strict (n = 173, UA = 40,77 %)",
        sidx_ex["utt_y"],
        mean_ex,
        "extended (n = 221, UA = 39,27 %)",
        "cm_2_2_top_ood_ling",
    )

    # 2.3 Full vs. Medium Intensitätsvergleich
    df_int = pd.read_csv(TABLES_DIR / "t_2_3_ood_intensity_paired.csv")
    df_em_avg = pd.read_csv(TABLES_DIR / "t_2_3_ood_intensity_emotions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    x1 = np.arange(len(df_int))
    w = 0.36
    axes[0].bar(x1 - w / 2, df_int["Full_UA"], width=w, label="Full + Neutral (n = 122)", color="#d62728")
    axes[0].bar(x1 + w / 2, df_int["Medium_UA"], width=w, label="Medium + Neutral (n = 122)", color="#1f77b4")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(df_int["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("mean-UA (Aussageebene)")
    axes[0].set_ylim(0, 0.50)
    axes[0].yaxis.set_major_formatter(fmt_pct_axis(0))
    axes[0].set_title("Gesamt-UA: Full vs. Medium")
    axes[0].legend(loc="upper left")

    x2 = np.arange(len(df_em_avg))
    axes[1].bar(x2 - w / 2, df_em_avg["Full_Recall"], width=w, label="Ø Full", color="#d62728")
    axes[1].bar(x2 + w / 2, df_em_avg["Medium_Recall"], width=w, label="Ø Medium", color="#1f77b4")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(df_em_avg["Emotion"], rotation=20, ha="right")
    axes[1].set_ylabel("Mittlerer Recall (über 7 Modelle)")
    axes[1].set_ylim(0, 1.02)
    axes[1].yaxis.set_major_formatter(fmt_pct_axis(0))
    axes[1].set_title("Klassenweiser Recall: Full vs. Medium")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig_2_3_intensity_full_vs_medium")

    # 2.4 Conflict Stress (Text-Stimme-Konflikt)
    df_conf = pd.read_csv(TABLES_DIR / "t_2_4_ood_neutral_conflict.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    x = np.arange(len(df_conf))
    w = 0.25
    axes[0].bar(x - w, df_conf["Valenz_ohne"], width=w, label="Valenz-Treffer (ohne Ling.)", color="#a6bddb")
    axes[0].bar(x, df_conf["Valenz_mit"], width=w, label="Valenz-Treffer (mit Ling.)", color="#1f77b4")
    axes[0].bar(x + w, df_conf["Exakt_Steer_mit"], width=w, label="Exakte Steer-Emotion (mit Ling.)", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_conf["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Anteil Aussagen")
    axes[0].set_ylim(0, 0.36)
    axes[0].yaxis.set_major_formatter(fmt_pct_axis(0))
    axes[0].set_title("Trefferquote: Valenzrichtung vs. exakter Steer (n = 90)")
    axes[0].legend(loc="upper right", fontsize=8)

    w2 = 0.26
    axes[1].bar(x - w2, df_conf["ΔP_Valenz"], width=w2, label="ΔP(Valenzgruppe)", color="#2ca02c")
    axes[1].bar(x, df_conf["ΔP_Steer"], width=w2, label="ΔP(Steer-Emotion)", color="#ff7f0e")
    axes[1].bar(x + w2, df_conf["ΔP_Neutral"], width=w2, label="ΔP(Neutral)", color="#7f7f7f")
    axes[1].axhline(0, color="#222222", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_conf["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(-0.024, 0.030)
    axes[1].yaxis.set_major_formatter(fmt_pp_axis(1))
    axes[1].set_ylabel("Mittlerer Konfidenz-Shift (mit − ohne)")
    axes[1].set_title("Verschiebung der Konfidenzmasse durch Linguistik")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig_2_4_neutral_conflict_shift")

    # 2.5 Konvergenzkurven
    df_conv = pd.read_csv(TABLES_DIR / "t_2_5_ood_convergence.csv")
    df_time_piv = pd.read_csv(TABLES_DIR / "t_2_5_convergence_over_time.csv")
    t_cols = ["1 s", "2 s", "3 s", "4 s", "5 s", "6 s", "8 s", "10 s", "12 s", "15 s", "Ende"]
    t_nums = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    for idx, spec in enumerate(REFERENCE_ROSTER):
        row = df_time_piv[df_time_piv["Modell"] == spec["short_name"]].iloc[0]
        vals = [float(row[c]) for c in t_cols]
        axes[0].plot(t_nums, vals, marker="o", markersize=4, linewidth=1.8, color=colors[idx], label=spec["short_name"])
    axes[0].set_xticks([1, 2, 3, 5, 8, 10, 12, 15, 18])
    axes[0].set_xticklabels(["1 s", "2 s", "3 s", "5 s", "8 s", "10 s", "12 s", "15 s", "Ende"])
    axes[0].set_ylim(0.13, 0.42)
    axes[0].yaxis.set_major_formatter(fmt_pct_axis(0))
    axes[0].set_ylabel("Kumulative last-UA (alle Aussagen)")
    axes[0].set_xlabel("Verstrichene Audiozeit")
    axes[0].set_title("Kumulative Entwicklung von last-UA über die Zeit")
    axes[0].legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.92)

    x = np.arange(len(df_conv))
    w = 0.36
    axes[1].bar(x - w / 2, df_conv["corr_saved_sec"], width=w, label="Stabiles Einrasten vor Ende (korr. Auss.)", color="#1f77b4")
    axes[1].bar(x + w / 2, df_conv["corr_first_lead_sec"], width=w, label="Erster Treffer vor Ende (korr. Auss.)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_conv["Modell"], rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 11.2)
    axes[1].set_ylabel("Vorlaufzeit vor Aussage-Ende (s)")
    axes[1].set_title("Vorlaufzeit vor Ende bei korrekten last-Vorhersagen")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig_2_5_convergence_curves")


def main() -> None:
    """CLI-Einstiegspunkt zum Export aller 14 Ergebnis-Grafiken als Vektor-PDF."""
    global TABLES_DIR, OUT_PDF_DIR, OUT_PNG_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR, help="Quellordner für Tabellen-CSVs")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Zielordner für PDF-Grafiken")
    ap.add_argument("--png-dir", type=Path, default=None, help="Optionaler Zielordner für 180-dpi-PNG-Vorschauen")
    ap.add_argument("--with-png", action="store_true", help="Zusätzliche PNG-Vorschauen ebenfalls in --out-dir ablegen")
    args = ap.parse_args()

    TABLES_DIR = args.tables_dir
    OUT_PDF_DIR = args.out_dir
    OUT_PNG_DIR = args.out_dir if (args.with_png and args.png_dir is None) else args.png_dir

    store = DataStore()
    export_block_1(store)
    export_block_2(store)
    print(f"[done] Alle 14 Plots nach {OUT_PDF_DIR} exportiert.")


if __name__ == "__main__":
    main()
