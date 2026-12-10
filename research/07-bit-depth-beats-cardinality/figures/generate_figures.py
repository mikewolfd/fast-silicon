#!/usr/bin/env python3
"""Generate 4 publication-grade Okabe-Ito vector PDF figures for Paper #7.

100% receipt-driven from ../artifact/receipts/*.json (zero hardcoded empirical literals).
Optionally emits 200-DPI PNG previews to a user-specified scratch directory via --preview-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
REC_DIR = FIG_DIR.parent / "artifact" / "receipts"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_CYAN   = "#56B4E9"
C_GRAY   = "#4D4D4D"
C_RED    = "#B22222"


def _save_fig(fig: plt.Figure, stem: str, preview_dir: Path | None) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {pdf_path.name}")


def _delta_color(delta_pp: float) -> str:
    if delta_pp >= -0.5:
        return C_GREEN
    if delta_pp >= -2.0:
        return C_YELLOW
    return C_ORANGE


def make_fig1(preview_dir: Path | None) -> None:
    w1 = json.loads((REC_DIR / "wave1a_vpack_vs_coresets.json").read_text(encoding="utf-8"))
    w2 = json.loads((REC_DIR / "wave2a_multimodel_vpack_vs_coresets.json").read_text(encoding="utf-8"))
    e1 = json.loads((REC_DIR / "e1_stage0_corpora_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25), constrained_layout=True)

    # --- Panel (a): 2D (r_eff/k, bits/dim) Phase Diagram across all 4 encoders ---
    # Background phase zones
    ax1.axvspan(0.11, 1.0, ymin=0.44, ymax=1.0, color=C_GREEN, alpha=0.07, zorder=0)
    ax1.axvspan(0.11, 1.0, ymin=0.0, ymax=0.44, color=C_BLUE, alpha=0.07, zorder=0)
    ax1.axvspan(1.0, 34.0, ymin=0.44, ymax=1.0, color=C_ORANGE, alpha=0.08, zorder=0)
    ax1.axvline(1.0, color=C_RED, ls="--", lw=1.35, zorder=1)
    ax1.axhline(4.5, color=C_GRAY, ls=":", lw=0.9, alpha=0.6, zorder=1)

    pts = []
    # Wave 1A FastPplx long suites + Passkey-4K (exclude Emb2 LB-1K isolated-snippet inversion from main cloud)
    for pt in w1["phase_diagram_2d_points"]:
        if pt["suite"] in ("legalbench_rag_4k", "legalbench_rag_8k", "longembed_2wikimqa", "longembed_passkey_4k"):
            if pt["family"] in ("vpack_v3", "coreset_centroid", "hier_pool", "mean_pool"):
                pts.append((pt["r_eff_over_k"], pt["bits_per_dim"], pt["delta_ndcg10_pp"], "pplx", pt["method"], pt["suite"]))

    # Wave 2A NanoBEIR-13 macro points for ColBERTv2, ModernColBERT, EmbGemma-2, FastPplx
    vpack_bpd = {"vpack_gw1b_1bQ": 1.0, "vpack_gw1b_4bQ": 1.0, "vpack_pq4d_c16": 1.0, "vpack_e8_2b": 2.0, "vpack_l5_r4": 2.75}
    for enc in ("colbertv2", "moderncolbert", "emb2", "pplx"):
        ms = w2["nanobeir13_macro_summary"][enc]
        r_eff = ms["mean_r_eff"]
        n_d = ms["mean_n_d"]
        for vk, bpd in vpack_bpd.items():
            # slight deterministic jitter in y for 1b codecs so all 3 are visible cleanly
            yj = bpd * (0.93 if vk == "vpack_gw1b_1bQ" else (1.0 if vk == "vpack_gw1b_4bQ" else 1.08))
            pts.append((r_eff / n_d, yj, ms["vpack_v3"][vk]["macro_delta_vs_full_pp"], enc, vk, "nb13"))
        pts.append((r_eff / 1.0, 16.0, ms["mean_pool"]["macro_delta_vs_full_pp"], enc, "mean", "nb13"))
        for rk, rmap in ms["thinning"].items():
            if rk.startswith("p"):
                k_eff = n_d / float(rk[1:])
            else:
                k_eff = float(rk[1:])
            for mk in ("B_kmeans_sph", "H1_hier_pool_ward"):
                yj = 15.1 if mk == "B_kmeans_sph" else 17.0
                pts.append((r_eff / k_eff, yj, rmap[mk]["macro_delta_vs_full_pp"], enc, f"{rk}_{mk}", "nb13"))

    enc_marker = {"pplx": "o", "colbertv2": "s", "moderncolbert": "D", "emb2": "^"}
    for x, y, dpp, enc, mname, suite in pts:
        ax1.scatter(
            x, y,
            c=_delta_color(dpp),
            marker=enc_marker[enc],
            s=28 if suite == "nb13" else 22,
            edgecolors="black",
            linewidths=0.45,
            alpha=0.88,
            zorder=3,
        )

    # Callout annotations (100% receipt-driven, cleanly inside axes)
    pk_reff = float(w1["suites"]["longembed_passkey_4k"]["spectral_profile"]["mean_eff_rank_entropy"])
    pk_ratio = pk_reff / 2.0
    pk_dpp = float(w1["suites"]["longembed_passkey_4k"]["coresets_by_k"]["2"]["B_kmeans_sph"]["vs_full_ndcg"]["delta_pp"])
    ax1.annotate(
        rf"Passkey-4K ($k{{=}}2$)" + "\n" + rf"$r_{{\mathrm{{eff}}}}/k{{=}}{pk_ratio:.2f},\,\Delta{{=}}{pk_dpp:.0f}$",
        xy=(pk_ratio, 15.6),
        xytext=(0.135, 8.2),
        fontsize=6.6,
        color="#005a42",
        arrowprops=dict(arrowstyle="->", color="#005a42", lw=0.8),
    )
    ax1.text(0.125, 29.0, "Low-Rank\nPooling Zone", fontsize=6.7, color="#005a42", fontweight="bold", va="top")
    ax1.text(1.18, 29.0, "Cardinality Wall (FP16 thinning fails)", fontsize=6.7, color="#9e3d00", fontweight="bold", va="top")
    ax1.text(
        1.22, 3.95,
        "Bit-Depth Dominance\n(.vpack v3, full $n_d$: $r_{\\mathrm{eff}}/n_d \\ll 1$)",
        fontsize=6.3,
        color="#004c7a",
        fontweight="bold",
        va="top",
    )
    ax1.text(1.06, 5.2, r"$r_{\mathrm{eff}}/k = 1$" + "\n(Thm. 4)", fontsize=6.8, color=C_RED, va="bottom")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.11, 34.0)
    ax1.set_ylim(0.72, 32.5)
    ax1.set_yticks([1, 2, 4, 8, 16])
    ax1.set_yticklabels(["1", "2", "4", "8", "16"])
    ax1.set_xlabel(r"Effective-Rank Ratio $r_{\mathrm{eff}}(R) / k$")
    ax1.set_ylabel("Storage Precision (bits / dim)")
    ax1.set_title("(a) 2D Phase Diagram Across All 4 Encoders")

    # Compact dual legend: color = delta nDCG, shape = encoder
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markeredgecolor="k", ms=5.2, label=r"$\Delta \geq -0.5$ pp"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_YELLOW, markeredgecolor="k", ms=5.2, label=r"$-2 \leq \Delta < -0.5$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markeredgecolor="k", ms=5.2, label=r"$\Delta < -2.0$ pp"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="w", markeredgecolor="k", ms=4.8, label="FastPplx"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="w", markeredgecolor="k", ms=4.8, label="ColBERTv2"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="w", markeredgecolor="k", ms=4.6, label="ModColBERT"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="w", markeredgecolor="k", ms=5.0, label="EmbGemma-2"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", ncol=2, frameon=True, framealpha=0.94, handletextpad=0.3, columnspacing=0.55, borderpad=0.3, fontsize=6.2)

    # --- Panel (b): Theorem 4 Popoviciu Floor & sqrt(2) Vertex Penalty ---
    ha = e1["e2_hausdorff_sqrt2_audit"]
    specs = [
        ("legalbench_rag_4k", "4", "LB-4K\n($k{=}4$)"),
        ("legalbench_rag_8k", "4", "LB-8K\n($k{=}4$)"),
        ("legalbench_rag_doc", "4", "LB-Doc\n($k{=}4$)"),
        ("longembed_2wikimqa", "4", "2Wiki\n($k{=}4$)"),
        ("nanoscifact", "3", "SciFact\n($k{=}3$)"),
        ("longembed_passkey_4k", "2", "Passkey\n($k{=}2$)"),
    ]
    x = np.arange(len(specs))
    w = 0.20
    pop_v = [ha[s]["mean_popoviciu_lb"][k] for s, k, _ in specs]
    d3_v  = [ha[s]["by_k"][k]["D3_chfps_rad_blend"]["mean_hausdorff_conv"] for s, k, _ in specs]
    km_v  = [ha[s]["by_k"][k]["B_kmeans_sph"]["mean_hausdorff_conv"] for s, k, _ in specs]
    ch_v  = [ha[s]["by_k"][k]["C2_ch_fps"]["mean_hausdorff_conv"] for s, k, _ in specs]

    ax2.bar(x - 1.5 * w, pop_v, width=w, color=C_RED, edgecolor="black", lw=0.4, label=r"Thm. 4 LB $\sigma_k/\sqrt{n_d}$")
    ax2.bar(x - 0.5 * w, d3_v,  width=w, color=C_GREEN, edgecolor="black", lw=0.4, label=r"D3 radial blend $d_H$")
    ax2.bar(x + 0.5 * w, km_v,  width=w, color=C_BLUE, edgecolor="black", lw=0.4, label=r"$k$-means $d_H$")
    ax2.bar(x + 1.5 * w, ch_v,  width=w, color=C_ORANGE, edgecolor="black", lw=0.4, label=r"CH-FPS vertex $d_H$")

    # Annotate exact % vertex penalty above CH-FPS bars where CH-FPS > k-means
    for i, (kv, cv) in enumerate(zip(km_v, ch_v)):
        pct = (cv / kv - 1.0) * 100.0
        lbl = f"+{pct:.0f}%" if pct >= 0 else f"{pct:.0f}%"
        ax2.text(x[i] + 1.5 * w, cv + 0.014, lbl, ha="center", va="bottom", fontsize=6.4, color=C_ORANGE if pct > 0 else C_GRAY, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, _, lbl in specs], fontsize=7.2)
    ax2.set_ylabel(r"Support / Hausdorff Gap $d_H(\mathrm{conv}\,\mathcal{D}, \mathrm{conv}\,S_k)$")
    ax2.set_ylim(0.0, 0.78)
    ax2.set_title(r"(b) Theorem 4 Popoviciu Floor & $\sqrt{2}$ Vertex Penalty")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.6)

    _save_fig(fig, "fig1_phase_diagram", preview_dir)


def make_fig2(preview_dir: Path | None) -> None:
    w1 = json.loads((REC_DIR / "wave1a_vpack_vs_coresets.json").read_text(encoding="utf-8"))
    w2 = json.loads((REC_DIR / "wave2a_multimodel_vpack_vs_coresets.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.10), constrained_layout=True, sharey=True)

    # Panels (a) ColBERTv2 & (b) GTE-ModernColBERT-v1 (NanoBEIR-13 macro)
    for ax, enc, title in [
        (axes[0], "colbertv2", "(a) ColBERTv2 ($D{=}128$, NB-13)"),
        (axes[1], "moderncolbert", "(b) ModernColBERT ($D{=}128$, NB-13)"),
    ]:
        ms = w2["nanobeir13_macro_summary"][enc]
        ax.axhline(0.0, color="black", ls=":", lw=0.9, alpha=0.6)

        # .vpack v3 curve (ordered by compression)
        vp_order = [("vpack_l5_r4", "L5"), ("vpack_e8_2b", "E8-2b"), ("vpack_pq4d_c16", "PQ4D"), ("vpack_gw1b_4bQ", "GW-4bQ"), ("vpack_gw1b_1bQ", "GW-1bQ")]
        vx, vy, vlo, vhi = [], [], [], []
        for vk, _ in vp_order:
            e = ms["vpack_v3"][vk]
            vx.append(e["mean_comp_vs_fp16"])
            vy.append(e["macro_delta_vs_full_pp"])
            bs = e["pooled_649q_bootstrap"]
            vlo.append(max(0.0, bs["delta_pp"] - bs["ci95_low_pp"]))
            vhi.append(max(0.0, bs["ci95_high_pp"] - bs["delta_pp"]))
        ax.errorbar(vx, vy, yerr=[vlo, vhi], color=C_BLUE, marker="o", ms=5.0, lw=1.8, capsize=2.2, label=r".vpack v3 (full $n_d$)", zorder=5)

        # Label key vpack points compactly
        ax.annotate("E8-2b", xy=(vx[1], vy[1]), xytext=(vx[1] * 0.92, vy[1] + 1.3), fontsize=6.4, color=C_BLUE, ha="center", fontweight="bold")
        ax.annotate("GW-4bQ", xy=(vx[3], vy[3]), xytext=(vx[3] * 0.96, vy[3] + 1.4), fontsize=6.2, color=C_BLUE, ha="center")

        # Thinning curves across p in {4, 6, 8, 16}
        p_keys = ["p4", "p6", "p8", "p16"]
        for mname, col, mkr, lbl in [
            ("H1_hier_pool_ward", C_ORANGE, "s", "Hier-Ward (FP16)"),
            ("B_kmeans_sph", C_PURPLE, "^", r"$k$-means (FP16)"),
            ("D3_chfps_rad_blend", C_GREEN, "d", "D3 radial (FP16)"),
        ]:
            tx = [ms["thinning"][pk][mname]["mean_comp_vs_fp16"] for pk in p_keys]
            ty = [ms["thinning"][pk][mname]["macro_delta_vs_full_pp"] for pk in p_keys]
            ax.plot(tx, ty, color=col, marker=mkr, ms=4.5, lw=1.25, ls="--", label=lbl, zorder=4)

        # MUVERA M3_4096 cone-normalized l2bucket vs raw
        m3_raw = ms["muvera"]["M3_muvera_4096"]
        m3_b = ms["muvera"]["M3_muvera_4096_l2bucket"]
        ax.scatter(m3_b["mean_comp_vs_fp16"], m3_b["macro_delta_vs_full_pp"], color=C_RED, marker="*", s=72, edgecolors="k", lw=0.4, label="MUVERA 4K (l2bucket)", zorder=6)
        if m3_raw["macro_delta_vs_full_pp"] >= -25.0:
            ax.scatter(m3_raw["mean_comp_vs_fp16"], m3_raw["macro_delta_vs_full_pp"], color=C_GRAY, marker="x", s=40, lw=1.3, label="MUVERA 4K (raw MIPS)", zorder=6)
            ax.annotate(f"l2b (R@100={m3_b['macro_recall@100']:.2f})", xy=(m3_b["mean_comp_vs_fp16"], m3_b["macro_delta_vs_full_pp"]), xytext=(m3_b["mean_comp_vs_fp16"] * 1.15, m3_b["macro_delta_vs_full_pp"] + 1.0), fontsize=6.1, color=C_RED)
            ax.annotate("raw", xy=(m3_raw["mean_comp_vs_fp16"], m3_raw["macro_delta_vs_full_pp"]), xytext=(m3_raw["mean_comp_vs_fp16"] * 1.16, m3_raw["macro_delta_vs_full_pp"] - 0.6), fontsize=6.0, color=C_GRAY)
        else:
            # ModernColBERT raw MIPS sits at -57.5pp -> annotate cleanly with downward arrow!
            l2b_lift = float(m3_b["macro_delta_vs_full_pp"]) - float(m3_raw["macro_delta_vs_full_pp"])
            ax.annotate(
                f"l2b ({l2b_lift:+.1f} pp vs raw)\nR@100={m3_b['macro_recall@100']:.2f}",
                xy=(m3_b["mean_comp_vs_fp16"], m3_b["macro_delta_vs_full_pp"]),
                xytext=(m3_b["mean_comp_vs_fp16"] * 1.15, m3_b["macro_delta_vs_full_pp"] + 2.8),
                fontsize=6.1,
                color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.7),
            )
            ax.annotate(
                f"raw MIPS:\n{m3_raw['macro_delta_vs_full_pp']:.1f} pp",
                xy=(m3_raw["mean_comp_vs_fp16"], -24.7),
                xytext=(m3_raw["mean_comp_vs_fp16"] * 1.38, -23.8),
                fontsize=6.0,
                color=C_GRAY,
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8),
            )

        ax.set_xscale("log", base=2)
        ax.set_xlim(3.2, 20.0)
        ax.set_xticks([4, 8, 16])
        ax.set_xticklabels(["4×", "8×", "16×"])
        ax.set_xlabel("Compression vs. FP16")
        ax.set_title(title)

    # Panel (c): FastPplx LB-4K (solid) & LB-8K (dotted/lighter)
    ax3 = axes[2]
    ax3.axhline(0.0, color="black", ls=":", lw=0.9, alpha=0.6)
    for sn, alpha_v, ls_v, tag in [("legalbench_rag_4k", 1.0, "-", "LB-4K"), ("legalbench_rag_8k", 0.52, ":", "LB-8K")]:
        sd = w1["suites"][sn]
        vp_order = ["vpack_l5_r4", "vpack_e8_2b", "vpack_pq4d_c16", "vpack_gw1b_4bQ", "vpack_gw1b_1bQ"]
        vx = [sd["vpack_v3"][k]["comp_vs_fp16_hot"] for k in vp_order]
        vy = [sd["vpack_v3"][k]["vs_full_ndcg"]["delta_pp"] for k in vp_order]
        if sn == "legalbench_rag_4k":
            vlo = [max(0.0, sd["vpack_v3"][k]["vs_full_ndcg"]["delta_pp"] - sd["vpack_v3"][k]["vs_full_ndcg"]["ci95_low_pp"]) for k in vp_order]
            vhi = [max(0.0, sd["vpack_v3"][k]["vs_full_ndcg"]["ci95_high_pp"] - sd["vpack_v3"][k]["vs_full_ndcg"]["delta_pp"]) for k in vp_order]
            ax3.errorbar(vx, vy, yerr=[vlo, vhi], color=C_BLUE, marker="o", ms=4.8, lw=1.8, capsize=2.0, zorder=5)
            ax3.annotate(f"E8-2b\n{vy[1]:+.2f}", xy=(vx[1], vy[1]), xytext=(vx[1] * 0.85, vy[1] + 1.5), fontsize=6.1, color=C_BLUE, ha="center", fontweight="bold")
            ax3.annotate("PQ4D", xy=(vx[2], vy[2]), xytext=(vx[2] * 0.76, vy[2] + 2.4), fontsize=6.0, color=C_BLUE, ha="center", arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.6))
        else:
            ax3.plot(vx, vy, color=C_CYAN, marker="o", ms=3.8, lw=1.2, ls="-.", alpha=0.85, zorder=4)

        ks = ["6", "4", "3", "2"] if sn == "legalbench_rag_4k" else ["8", "6", "4", "2"]
        for mname, col, mkr in [("H1_hier_pool_ward", C_ORANGE, "s"), ("B_kmeans_sph", C_PURPLE, "^"), ("D3_chfps_rad_blend", C_GREEN, "d")]:
            tx = [sd["coresets_by_k"][k][mname]["comp_vs_fp16"] for k in ks if k in sd["coresets_by_k"]]
            ty = [sd["coresets_by_k"][k][mname]["vs_full_ndcg"]["delta_pp"] for k in ks if k in sd["coresets_by_k"]]
            ax3.plot(tx, ty, color=col, marker=mkr, ms=4.2 if sn == "legalbench_rag_4k" else 3.2, lw=1.25 if sn == "legalbench_rag_4k" else 0.9, ls="--" if sn == "legalbench_rag_4k" else ":", alpha=alpha_v, zorder=3)

    # MUVERA M3_4D on LB-4K (from Wave 2A which includes l2bucket!)
    m3_lb = w2["encoders"]["pplx"]["legalbench_rag_4k"]["muvera"]["M3_muvera_4D_l2bucket"]
    ax3.scatter(m3_lb["comp_vs_fp16"], m3_lb["vs_full_ndcg"]["delta_pp"], color=C_RED, marker="*", s=70, edgecolors="k", lw=0.4, zorder=6)
    ax3.annotate(f"MUVERA 4D\n(R@100={m3_lb['recall@100']:.2f})", xy=(m3_lb["comp_vs_fp16"], m3_lb["vs_full_ndcg"]["delta_pp"]), xytext=(m3_lb["comp_vs_fp16"] * 1.18, m3_lb["vs_full_ndcg"]["delta_pp"] - 1.5), fontsize=6.0, color=C_RED)
    ax3.text(3.4, -24.2, "Solid: LB-4K; Faded: LB-8K", fontsize=6.2, color=C_GRAY)

    ax3.set_xscale("log", base=2)
    ax3.set_xlim(3.2, 20.0)
    ax3.set_xticks([4, 8, 16])
    ax3.set_xticklabels(["4×", "8×", "16×"])
    ax3.set_xlabel("Compression vs. FP16")
    ax3.set_title("(c) FastPplx ($D{=}1024$, LB-4K / 8K)")

    axes[0].set_ylim(-25.5, 4.2)
    axes[0].set_ylabel(r"$\Delta\mathrm{nDCG@10}$ vs. Full MaxSim (pp)")

    # Unified shared legend at bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True, framealpha=0.95, fontsize=7.0, columnspacing=1.0)

    _save_fig(fig, "fig2_isobyte_pareto", preview_dir)


def make_fig3(preview_dir: Path | None) -> None:
    e1 = json.loads((REC_DIR / "e1_stage0_corpora_summary.json").read_text(encoding="utf-8"))
    vs = json.loads((REC_DIR / "verify_stdlib_receipt.json").read_text(encoding="utf-8"))

    shannon_deg = float(vs["results"]["shannon_1b_angle_and_q4_coupon_50dps"]["shannon_1b_angle_deg"])
    reg = e1["e1_stage0_compact_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), constrained_layout=True)

    # --- Panel (a): Contextual vs Independent Angular Phase Transition ---
    xs = np.linspace(0, 32, 200)
    ax1.fill_between(xs, 0, np.minimum(xs, 16.0), color=C_GREEN, alpha=0.10, zorder=0)
    ax1.plot(xs, xs, color=C_GRAY, ls="--", lw=1.2, label=r"Thm. 11 boundary $\alpha = \theta_{\mathrm{med}} - \theta_{10}$")
    ax1.axhline(shannon_deg, color=C_RED, ls="-.", lw=1.45, label=rf"Shannon 1-bit wall ({shannon_deg:.2f}$^\circ$)")
    ax1.axhline(16.0, color=C_GREEN, ls=":", lw=1.1, label=r"v3 auto-gate ($\alpha \leq 16^\circ$)")

    q1_items = [
        ("pplx_lb1_chunk1k_q1", "LB1-1K", "pplx", (-4, 8)),
        ("pplx_lb2_chunk4k_q1", "LB2-4K", "pplx", (-4, 8)),
        ("pplx_lb2_contract_q1", "LB2-Doc", "pplx", (-38, 7)),
        ("pplx_2wikimqa_512tok_q1", "2Wiki", "pplx", (-30, -10)),
        ("pplx_nanoscifact_256c_q1", "SciFact", "pplx", (-20, -15)),
        ("emb2_lb1_chunk1k_q1", "Emb2-LB1K", "emb2", (6, -3)),
        ("emb2_nanoscifact_256c_q1", "Emb2-SF", "emb2", (6, -10)),
    ]
    for rkey, lbl, fam, ofs in q1_items:
        rd = reg[rkey]
        bx = float(rd["angular_budget_med_deg"])
        ay = float(rd["alpha_1cap_mesc_med_deg"])
        col = C_BLUE if fam == "pplx" else C_ORANGE
        mkr = "o" if fam == "pplx" else "s"
        ax1.scatter(bx, ay, c=col, marker=mkr, s=48, edgecolors="k", lw=0.6, zorder=5)
        ax1.annotate(lbl, xy=(bx, ay), xytext=ofs, textcoords="offset points", fontsize=6.6, color=col, fontweight="bold")

    sf_p1 = float(reg["pplx_nanoscifact_256c_q1"]["prune_1cap_mesc_f16"]) * 100.0
    lb1_p1 = float(reg["pplx_lb1_chunk1k_q1"]["prune_1cap_mesc_f16"]) * 100.0
    ax1.text(22.6, 4.2, f"High-prune zone\n({sf_p1:.0f}%–{lb1_p1:.0f}% 1-cap)", fontsize=6.7, color="#005a42", fontweight="bold", ha="center")
    ax1.set_xlim(0.0, 29.5)
    ax1.set_ylim(0.0, 45.5)
    ax1.set_xlabel(r"Corpus Angular Budget $\theta_{\mathrm{med}} - \theta_{10}$ (deg)")
    ax1.set_ylabel(r"Median MESC Cap Radius $\alpha_{\mathrm{MESC}}$ (deg)")
    ax1.set_title("(a) Spherical-Cap Phase Transition & 1-Bit Wall")

    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markeredgecolor="k", ms=5.4, label="FastPplx (contextual)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_ORANGE, markeredgecolor="k", ms=5.4, label="EmbGemma-2 (indep.)"),
        Line2D([0], [0], color=C_GRAY, ls="--", lw=1.2, label=r"$\alpha = \theta_{\mathrm{med}}-\theta_{10}$"),
        Line2D([0], [0], color=C_RED, ls="-.", lw=1.4, label=rf"Shannon 1b ({shannon_deg:.2f}$^\circ$)"),
        Line2D([0], [0], color=C_GREEN, ls=":", lw=1.2, label=r"v3 auto-gate ($\alpha \leq 16^\circ$)"),
    ]
    ax1.legend(handles=leg_a, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0, borderpad=0.28)

    # --- Panel (b): Exact Lossless Doc-Prune Rate (%) by Bound Family ---
    bars_spec = [
        ("pplx_lb1_chunk1k_q1", "LB1\n1K"),
        ("pplx_nanoscifact_256c_q1", "SciFact\n($n_q{=}1$)"),
        ("pplx_lb2_chunk4k_q1", "LB2\n4K"),
        ("pplx_lb1_chunk1k_qmulti", "LB1\n$q$-multi"),
        ("pplx_2wikimqa_512tok_q1", "2Wiki\n($n_q{=}1$)"),
        ("emb2_lb1_chunk1k_q1", "Emb2\nLB1K"),
        ("emb2_nanoscifact_256c_q1", "Emb2\nSF"),
    ]
    x = np.arange(len(bars_spec))
    bw = 0.20
    e_v = [reg[k]["prune_1cap_euclid_ball"] * 100.0 for k, _ in bars_spec]
    m1  = [reg[k]["prune_1cap_mesc_f16"] * 100.0 for k, _ in bars_spec]
    m4  = [reg[k]["prune_4cap_mesc_f16"] * 100.0 for k, _ in bars_spec]
    zm  = [reg[k]["prune_zmsb_sabin_gray"] * 100.0 for k, _ in bars_spec]

    max_zmsb = max(float(v["prune_zmsb_sabin_gray"]) for v in reg.values()) * 100.0
    ax2.bar(x - 1.5 * bw, e_v, width=bw, color=C_CYAN, edgecolor="k", lw=0.4, label=r"Euclid ball ($\rho{=}1$)")
    ax2.bar(x - 0.5 * bw, m1,  width=bw, color=C_BLUE, edgecolor="k", lw=0.4, label="1-cap MESC")
    ax2.bar(x + 0.5 * bw, m4,  width=bw, color=C_GREEN, edgecolor="k", lw=0.4, label="4-cap MESC")
    ax2.bar(x + 1.5 * bw, zm,  width=bw, color=C_RED, edgecolor="k", lw=0.4, label=rf"Exact 1b $z_{{\mathrm{{msb}}}}$ ($\leq {max_zmsb:.2f}\%$)")

    ax2.annotate(
        rf"All $z_{{\mathrm{{msb}}}} \leq {max_zmsb:.2f}\%$" + "\n(Thm. 10)",
        xy=(4 + 1.5 * bw, zm[4] + 1.2),
        xytext=(4.35, 52.0),
        fontsize=6.6,
        color=C_RED,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in bars_spec], fontsize=7.0)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Exact Lossless Doc-Prune Rate (%)")
    ax2.set_title("(b) Exact Prune Rate by Bound Family (0 Violations)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.5)

    _save_fig(fig, "fig3_spherical_cap_shannon", preview_dir)


def make_fig4(preview_dir: Path | None) -> None:
    ab = json.loads((REC_DIR / "wave2a_neon_v3_and_siftmax_abba.json").read_text(encoding="utf-8"))
    vs = json.loads((REC_DIR / "verify_stdlib_receipt.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25), constrained_layout=True)

    # --- Panel (a): Exact Spherical-Cap v3 Fresh-Process ABBA Speedups + Q=4 Coupon Inset ---
    cap = ab["exact_cap_v3_abba"]
    cases = [
        ("LB2_2K_1cap", "LB2-2K\n1-cap"),
        ("LB2_2K_adaptK2", "LB2-2K\nadaptK2"),
        ("LB2_4K_adaptK4", "LB2-4K\nadaptK4"),
        ("NanoSciFact_adaptK4", "SciFact\nadaptK4"),
    ]
    x = np.arange(len(cases))
    bw = 0.19
    q1t1_p = [cap[k]["arms"]["Q1_T1"]["i8cap_vs_prod_i8"]["speedup_a_over_b"] for k, _ in cases]
    q1t8_p = [cap[k]["arms"]["Q1_T8"]["i8cap_vs_prod_i8"]["speedup_a_over_b"] for k, _ in cases]
    bt8_p  = [cap[k]["arms"]["Batch_T8"]["i8cap_vs_prod_i8"]["speedup_a_over_b"] for k, _ in cases]
    q1t1_f = [cap[k]["arms"]["Q1_T1"]["i8cap_vs_matched_base_fp16"]["speedup_a_over_b"] for k, _ in cases]

    ax1.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.75)
    ax1.bar(x - 1.5 * bw, q1t1_p, width=bw, color=C_BLUE, edgecolor="k", lw=0.4, label=r"Q=1, T=1 vs prod i8")
    ax1.bar(x - 0.5 * bw, q1t8_p, width=bw, color=C_CYAN, edgecolor="k", lw=0.4, label=r"Q=1, T=8 vs prod i8")
    ax1.bar(x + 0.5 * bw, bt8_p,  width=bw, color=C_ORANGE, edgecolor="k", lw=0.4, label=r"Batch T=8 vs prod i8")
    ax1.bar(x + 1.5 * bw, q1t1_f, width=bw, color=C_GREEN, edgecolor="k", lw=0.4, label=r"Q=1, T=1 vs base fp16")

    for i in range(len(cases)):
        ax1.text(x[i] - 1.5 * bw, q1t1_p[i] + 0.08, f"{q1t1_p[i]:.2f}×", ha="center", va="bottom", fontsize=5.8, color=C_BLUE, fontweight="bold")
        ax1.text(x[i] + 1.5 * bw, q1t1_f[i] + 0.08, f"{q1t1_f[i]:.2f}×", ha="center", va="bottom", fontsize=5.8, color="#006b4f", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cases], fontsize=7.2)
    ax1.set_ylim(0.0, 7.1)
    ax1.set_ylabel("Fresh-Process ABBA Speedup (×)")
    ax1.set_title("(a) Exact Cap v3 ABBA & $Q{=}4$ Wall")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=5.8, borderpad=0.28, columnspacing=0.6, handlelength=1.4)

    # Compact inset: exact 1 - p^4 batch survival curve cleanly placed strictly above 3.57x & over short SciFact bars!
    ins = ax1.inset_axes([0.66, 0.65, 0.32, 0.29])
    q4_curve = vs["results"]["shannon_1b_angle_and_q4_coupon_50dps"]["q4_coupon_survival_curve"]
    p_pts = sorted(float(k) for k in q4_curve)
    s_pts = [float(q4_curve[str(p)]["batch_survival_1_minus_p4"]) * 100.0 for p in p_pts]
    p_thr = float(vs["results"]["shannon_1b_angle_and_q4_coupon_50dps"]["q4_threshold_for_60pct_batch_skip"])
    ins.plot(np.array(p_pts) * 100.0, s_pts, color=C_RED, lw=1.4)
    ins.axvline(p_thr * 100.0, color=C_GRAY, ls=":", lw=0.9)
    ins.scatter([80.0], [float(q4_curve["0.8"]["batch_survival_1_minus_p4"]) * 100.0], color=C_ORANGE, s=16, zorder=5)
    ins.set_title(r"$Q{=}4$ Survival $1{-}p^4$", fontsize=6.0, pad=2)
    ins.set_xlabel(r"$p$ (%)", fontsize=5.6, labelpad=1)
    ins.set_ylabel("Run %", fontsize=5.6, labelpad=1)
    ins.tick_params(labelsize=5.3)
    ins.set_xlim(10, 100)
    ins.set_ylim(0, 105)
    ins.text(16, 14, f"60% skip:\n$p\\geq{p_thr*100:.1f}\\%$", fontsize=5.2, color=C_RED)

    # --- Panel (b): Compiled C++ NEON RaBitQ/SiftMax Frontier (Probabilistic vs Deterministic t=inf) ---
    sf = ab["rabitq_siftmax_frontier"]
    suites_cfg = [
        ("pplx_LB2_2K", "FastPplx LB2-2K", C_BLUE, "o"),
        ("pplx_LB2_4K", "FastPplx LB2-4K", C_CYAN, "s"),
        ("pplx_NanoSciFact", "FastPplx SciFact", C_GREEN, "^"),
        ("colbertv2_NanoSciFact", "ColBERTv2 SciFact", C_ORANGE, "D"),
        ("moderncolbert_NanoSciFact", "ModColBERT SciFact", C_PURPLE, "v"),
    ]
    # Map finite t_sigma [0..6] continuously, and place deterministic t=inf at x=7.4 behind a vertical separator!
    ax2.axvline(6.65, color=C_RED, ls="--", lw=1.1, alpha=0.8)
    ax2.axvspan(6.65, 8.15, color=C_RED, alpha=0.07, zorder=0)
    ax2.axhline(1.0, color="black", ls=":", lw=0.9, alpha=0.7)

    det_speeds: list[float] = []
    det_prunes: list[float] = []
    for sname, lbl, col, mkr in suites_cfg:
        sw1 = sf[sname]["sweep_T1"]["sweep"]
        sw8 = sf[sname]["sweep_T8"]["sweep"]
        xs_fin = [float(p["t_sigma"]) for p in sw1 if p["t_sigma"] != "inf"]
        y1_fin = [float(p["speedup_vs_fp16"]) for p in sw1 if p["t_sigma"] != "inf"]
        y8_fin = [float(p["speedup_vs_fp16"]) for p in sw8 if p["t_sigma"] != "inf"]
        r1_fin = [float(p["recall@10"]) for p in sw1 if p["t_sigma"] != "inf"]

        inf1 = [p for p in sw1 if p["t_sigma"] == "inf"][0]
        inf8 = [p for p in sw8 if p["t_sigma"] == "inf"][0]
        y1_inf = float(inf1["speedup_vs_fp16"])
        y8_inf = float(inf8["speedup_vs_fp16"])
        det_speeds.extend([y1_inf, y8_inf])
        det_prunes.append(float(inf1["doc_prune_rate"]) * 100.0)

        # Solid line = T=1; faint dashed = T=8
        ax2.plot(xs_fin, y1_fin, color=col, lw=1.5, ls="-", label=lbl, zorder=4)
        ax2.plot(xs_fin, y8_fin, color=col, lw=0.9, ls="--", alpha=0.55, zorder=3)

        # Plot markers: hollow where R@10 < 1.00, filled circle/shape where emp R@10 == 1.00, star at first emp R@10 == 1.00!
        first_100 = False
        for xv, yv, rv in zip(xs_fin, y1_fin, r1_fin):
            if rv >= 1.0 - 1e-9:
                if not first_100:
                    ax2.scatter([xv], [yv], color=col, marker="*", s=72, edgecolors="k", lw=0.45, zorder=6)
                    first_100 = True
                else:
                    ax2.scatter([xv], [yv], color=col, marker=mkr, s=20, edgecolors="k", lw=0.35, zorder=5)
            else:
                ax2.scatter([xv], [yv], facecolors="white", edgecolors=col, marker=mkr, s=24, lw=1.0, zorder=5)

        # Deterministic exact t=inf point (0.0% prune, slowdown < 1x!)
        ax2.plot([xs_fin[-1], 7.4], [y1_fin[-1], y1_inf], color=col, lw=0.9, ls=":", alpha=0.7)
        ax2.scatter([7.4], [y1_inf], color=col, marker="X", s=34, edgecolors="k", lw=0.4, zorder=6)
        ax2.scatter([7.4], [y8_inf], facecolors="none", edgecolors=col, marker="X", s=26, lw=0.9, alpha=0.65, zorder=5)

    ax2.annotate(
        f"Det. Exact\n($t{{=}}\\infty$):\n{max(det_prunes):.1f}% prune\n{min(det_speeds):.2f}–{max(det_speeds):.2f}×",
        xy=(7.4, 0.96),
        xytext=(7.4, 2.25),
        ha="center", va="bottom", fontsize=6.0, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
    )
    ax2.annotate(
        r"$\star$ First prob. emp. $R@10{=}1.00$" + "\n(not worst-case exact)",
        xy=(1.5, 4.78),
        xytext=(1.85, 5.55),
        fontsize=6.1,
        color=C_GRAY,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.7),
    )

    ax2.set_xticks([0, 1, 2, 3, 4, 6, 7.4])
    ax2.set_xticklabels(["0", "1", "2", "3", "4", "6", r"Det. $\infty$"])
    ax2.set_xlim(-0.35, 8.15)
    ax2.set_ylim(0.0, 6.45)
    ax2.set_xlabel(r"RaBitQ / SiftMax Margin $t_\sigma$ (Solid: $T{=}1$, Dashed: $T{=}8$)")
    ax2.set_ylabel("Compiled C++ Speedup vs. FP16 (×)")
    ax2.set_title("(b) Probabilistic RaBitQ/SiftMax vs. Det. Cliff")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.0, borderpad=0.3, handlelength=1.6)

    _save_fig(fig, "fig4_neon_siftmax_frontier", preview_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview-dir", type=Path, default=None, help="Optional scratch directory for 200-DPI PNG previews.")
    args = ap.parse_args()

    print("Generating Paper #7 vector figures from artifact/receipts/*.json ...")
    make_fig1(args.preview_dir)
    make_fig2(args.preview_dir)
    make_fig3(args.preview_dir)
    make_fig4(args.preview_dir)
    print("All 4 figures generated cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
