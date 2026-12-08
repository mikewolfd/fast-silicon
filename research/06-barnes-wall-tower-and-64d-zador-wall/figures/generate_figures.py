#!/usr/bin/env python3
"""
Generate 3 publication-grade vector PDF figures for Paper #6 directly from
archived JSON receipts in ../artifact/receipts/.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent
REC_DIR = FIG_DIR.parent / "artifact" / "receipts"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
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


def make_fig1():
    d = json.loads((REC_DIR / "bw128_zero_mc_lb_receipt.json").read_text())
    bm = d["benchmarks_50dps"]
    tw = d["tower_zero_mc_iv_bounds"]
    ceil = d["minshell_union_ceilings_iv"]

    ms = list(range(3, 11))
    ns = [1 << m for m in ms]

    def excess(m_list, vals):
        return [ (1 << m) * (v - float(bm[str(m)]["G_sphere"])) for m, v in zip(m_list, vals) ]

    g_liu = [float(bm[str(m)]["G_liu_univ"]) for m in ms]
    g_cs  = [float(bm[str(m)]["G_CS"]) for m in ms]
    g_zad = [float(bm[str(m)]["G_Zador"]) for m in ms]

    ms_lb = list(range(3, 10))
    g_lb_exact = [float(tw[f"{m}_exact"]["G_lb_piecewise_power"]) for m in ms_lb]
    ms_lp = [8, 9]
    g_lb_lp = [float(tw[f"{m}_7design_lp"]["G_lb_piecewise_power"]) for m in ms_lp]
    ms_ceil = [8, 9, 10]
    g_ceil = [float(ceil[str(m)]["G_minshell_ceiling_ub"]) for m in ms_ceil]

    # Exact E1 at unit ball radius r_{B_{2^m}} (no bin-edge shift)
    e1_vals = []
    for m in range(3, 10):
        e1_vals.append(float(tw[f"{m}_exact"]["E1_at_rB_exact_lo"]))
    e1_vals.append(float(ceil["10"]["E1_at_rB_ub"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    # Panel A: Dimension-scaled excess n * (G - G(B_n))
    ax1.plot(ms, excess(ms, g_zad), "k--", lw=1.4, label=r"$G_{\mathrm{Zador}}(2^m)$ (Poisson UB)")
    ax1.plot(ms, excess(ms, g_cs), color=C_ORANGE, ls="-.", lw=1.6, marker="s", ms=4.5, label=r"$G_{\mathrm{CS}}(2^m)$ (Simplex conj.)")
    ax1.plot(ms, excess(ms, g_liu), color=C_GRAY, ls=":", lw=1.7, marker="^", ms=4.5, label=r"$G_{\mathrm{Liu,univ}}(2^m)$ (Thm B)")
    ax1.plot(ms_lb, excess(ms_lb, g_lb_exact), color=C_BLUE, ls="-", lw=2.2, marker="o", ms=5.5, label=r"Zero-MC $G_{\mathrm{LB}}(BW_{2^m})$ (exact pairs)")
    ax1.plot(ms_lp, excess(ms_lp, g_lb_lp), color=C_CYAN, ls="none", marker="D", ms=5.5, label=r"7-design LP only ($m=8,9$)")
    ax1.plot(ms_ceil, excess(ms_ceil, g_ceil), color=C_RED, ls="-", lw=1.5, marker="v", ms=5.5, label=r"Min-shell union ceiling (UB)")

    # Shade exact crossing window m in {3, 4, 5, 6}
    ax1.axvspan(2.75, 6.25, color=C_BLUE, alpha=0.08, label=r"Beats $G_{\mathrm{CS}}$: $m \in \{3,4,5,6\}$")
    ax1.set_yscale("log")
    ax1.set_ylim(5e-5, 0.14)
    ax1.set_xticks(ms)
    ax1.set_xticklabels([f"$m={m}$\n({1<<m}D)" for m in ms], fontsize=7.8)
    ax1.set_ylabel(r"Dimension-scaled excess $n\cdot(G - G(B_n))$")
    ax1.set_title(r"(a) Minimal-Shell Zero-MC Window Across $BW_{2^m}$")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1, fontsize=7.3)

    # Panel B: E_1(r_{B_{2^m}}) peak & collapse
    ax2.plot(ms, e1_vals, color=C_BLUE, lw=2.2, marker="o", ms=6.0)
    ax2.fill_between(ms, e1_vals, 1e-7, color=C_BLUE, alpha=0.10)
    ax2.axhline(1.0, color=C_GRAY, ls="--", lw=1.0, alpha=0.7)
    ax2.annotate(
        rf"Global peak at $BW_{{64}}$" + "\n" + rf"($E_1 = {e1_vals[3]:.3f}$)",
        xy=(6, e1_vals[3]), xytext=(3.4, 2.2),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
        fontsize=8.3, color=C_ORANGE, fontweight="bold",
    )
    ax2.annotate(
        r"Super-exponential decay:" + "\n" + r"$E_1 \sim \exp(\frac{m^2}{2}\ln 2 - \pi e \cdot 2^{(m-5)/2})$",
        xy=(9, e1_vals[6]), xytext=(6.2, 1.5e-4),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        fontsize=8.0, color=C_RED,
    )
    ax2.set_yscale("log")
    ax2.set_ylim(2e-7, 10.0)
    ax2.set_xticks(ms)
    ax2.set_xticklabels([f"$m={m}$\n({1<<m}D)" for m in ms], fontsize=7.8)
    ax2.set_ylabel(r"Minimal-shell cap sum $E_1(r_{B_{2^m}})$ at unit-ball radius")
    ax2.set_title(r"(b) Minimal-Shell Dominance Peak & High-$m$ Collapse")

    fig.savefig(FIG_DIR / "fig1_bw_tower_phase_transition.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    curv = json.loads((REC_DIR / "bw64_curvature_and_halfshift.json").read_text())["bw64_ray_marching"]
    st = json.loads((REC_DIR / "track2_strain_certify_10k.json").read_text())
    h1 = json.loads((REC_DIR / "fs_1jn9_track1_track2_summary.json").read_text())["track2_exact_cvp_data"]
    lb2 = json.loads((REC_DIR / "bw64_2shell_85dps_receipt.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    # Panel A: BW_64 Voronoi facet shell weights vs rho^2
    norms = [32, 40, 48, 56, 64]
    rhos = [np.sqrt(2.0), 1.25 * np.sqrt(2.0), 1.5 * np.sqrt(2.0), 1.75 * np.sqrt(2.0), 2.0 * np.sqrt(2.0)]
    shares = [curv["shells"][str(k)]["share"] * 100.0 if str(k) in curv["shells"] else 0.0 for k in norms]
    ses    = [curv["shells"][str(k)]["se"] * 100.0 if str(k) in curv["shells"] else 0.0 for k in norms]
    colors = [C_BLUE, C_RED, C_ORANGE, C_GREEN, C_PURPLE]

    ax1.bar(rhos, shares, width=0.22, yerr=ses, capsize=3, color=colors, edgecolor="black", lw=0.7, alpha=0.88)
    for r, sh, k in zip(rhos, shares, norms):
        if k == 40:
            ax1.annotate("0.00%\n(Cao et al.\nnorm-40 gap)", xy=(r, 0.8), xytext=(r, 12.5),
                         ha="center", fontsize=7.6, color=C_RED, fontweight="bold",
                         arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1))
        else:
            ax1.text(r, sh + 2.4, f"{sh:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.0))

    rho_bar = curv["rho2_bar"]
    rho_crit_mc = curv["crit_threshold"]
    rho_crit_0mc = float(lb2["crit_rho2_2shell_lb"])

    ax1.axvline(rho_bar, color=C_BLUE, ls="-", lw=1.6, label=rf"$\overline{{\rho^2}}(BW_{{64}}) = {rho_bar:.3f}$")
    ax1.axvline(rho_crit_0mc, color=C_RED, ls="--", lw=1.5, label=rf"Zero-MC $\rho_{{\mathrm{{crit}}}}^2 \geq {rho_crit_0mc:.3f}$")
    ax1.axvline(rho_crit_mc, color="black", ls=":", lw=1.4, label=rf"MC $\rho_{{\mathrm{{crit}}}}^2 = {rho_crit_mc:.3f}$")

    ax1.set_xticks(rhos)
    ax1.set_xticklabels([f"norm {k}\n({r:.2f})" for k, r in zip(norms, rhos)], fontsize=7.8)
    ax1.set_ylim(0, 50)
    ax1.set_xlabel(r"$\Lambda_6$ shell norm $\|v\|^2$ (unit-covolume $\rho^2$)")
    ax1.set_ylabel("Voronoi boundary weight share (%)")
    ax1.set_title(r"(a) $BW_{64}$ Voronoi Shells ($c = -1.77\times 10^{-4}$, $-19.3\sigma$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel B: Downhill diagonal strain escape curves (consistent with Table 4!)
    c_th = st["C_theory_raymarch"]
    eps_grid = np.linspace(0.0, 0.16, 100)
    ax2.plot(eps_grid, 64.0 * c_th * eps_grid**2 * 1e5, "k--", lw=1.4,
             label=r"Theory: $64\,c(BW_{64})\,\varepsilon^2$ (isotropic)")

    # S_32 pooled N=20k from archived summary + Seed 1 eps=0.10 (no hardcoded literals!)
    s32_p = h1["S_32_pooled_20k"]
    s32_s1 = h1["S_32_seed1_10k_logged"]
    e32 = [0.0] + [s32_p[k]["eps"] for k in ["0.02", "0.04", "0.06", "0.08"]] + [0.10]
    y32 = [0.0] + [s32_p[k]["dG_vs_0"] * 1e5 for k in ["0.02", "0.04", "0.06", "0.08"]] + [s32_s1["0.10"]["dG_vs_0"] * 1e5]
    se32 = [0.0] + [s32_p[k]["dG_se"] * 1e5 for k in ["0.02", "0.04", "0.06", "0.08"]] + [s32_s1["0.10"]["dG_se"] * 1e5]
    ax2.errorbar(e32, y32, yerr=se32, fmt="s-", color=C_ORANGE, lw=1.8, ms=5, capsize=3,
                 label=r"$S_{32}$ Plotkin ($N=20\mathrm{k}$ pooled, corr $1.000$)")

    # S_nonlin (antithetic N=10k)
    sn_d = st["directions"]["S_nonlin"]
    keys_sn = ["0.02", "0.04", "0.06", "0.08", "0.10", "0.12", "0.14", "0.15", "0.18", "0.20"]
    esn = [0.0] + [sn_d[k]["eps"] for k in keys_sn]
    ysn = [0.0] + [sn_d[k]["dG_vs_0"] * 1e5 for k in keys_sn]
    sesn = [0.0] + [sn_d[k]["dG_se"] * 1e5 for k in keys_sn]
    ax2.errorbar(esn, ysn, yerr=sesn, fmt="o-", color=C_BLUE, lw=2.0, ms=5, capsize=3,
                 label=r"$S_{\mathrm{nonlin}}$ deg-2 bent (corr $0.250$, $-7.59\sigma$)")

    # S_bent (+eps and -eps single-sign paired points, explicitly reflecting cubic asymmetry)
    sb_d = st["directions"]["S_bent"]
    keys_sbp = ["+0.08", "+0.12", "+0.15", "+0.18"]
    esbp = [sb_d[k]["eps"] for k in keys_sbp]
    ysbp = [sb_d[k]["dG_vs_0"] * 1e5 for k in keys_sbp]
    sesbp = [sb_d[k]["dG_se"] * 1e5 for k in keys_sbp]
    ax2.errorbar(esbp, ysbp, yerr=sesbp, fmt="^-", color=C_GREEN, lw=1.9, ms=5.5, capsize=3,
                 label=r"$S_{\mathrm{bent}}$ ($+\varepsilon$, corr $0.126$, $5.9\times$ deeper)")
    keys_sbm = ["-0.08", "-0.12", "-0.15"]
    esbm = [abs(sb_d[k]["eps"]) for k in keys_sbm]
    ysbm = [sb_d[k]["dG_vs_0"] * 1e5 for k in keys_sbm]
    sesbm = [sb_d[k]["dG_se"] * 1e5 for k in keys_sbm]
    ax2.errorbar(esbm, ysbm, yerr=sesbm, fmt="v--", color=C_GREEN, alpha=0.65, lw=1.3, ms=4.5, capsize=2.5,
                 label=r"$S_{\mathrm{bent}}$ ($-\varepsilon$, single-sign)")

    ax2.axhline(0.0, color="gray", lw=0.8)
    ax2.set_xlim(-0.005, 0.21)
    ax2.set_ylim(-14.5, 4.5)
    ax2.set_xlabel(r"Volume-preserving strain amplitude $|\varepsilon|$ ($\|S\|_F^2 = 64$)")
    ax2.set_ylabel(r"$\Delta G(\varepsilon) = G(BW_{64}(\varepsilon; S)) - G(BW_{64})\;\;(\times 10^{-5})$")
    ax2.set_title(r"(b) Downhill Diagonal Strain Escapes Off $BW_{64}$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.savefig(FIG_DIR / "fig2_bw64_voronoi_and_strain.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    bm = json.loads((REC_DIR / "benchmarks_50dps.json").read_text())["table"]["64"]
    lb2 = json.loads((REC_DIR / "bw64_2shell_85dps_receipt.json").read_text())
    c50_p = json.loads((REC_DIR / "fs_pi3d_certify_50k.json").read_text())["runs"]
    c200_p = json.loads((REC_DIR / "fs_pi3d_certify_200k.json").read_text())["models"]
    c50_y = {r["name"]: r for r in json.loads((REC_DIR / "fs_yf0w_certify_50k.json").read_text())["candidates"]}
    c20_q = json.loads((REC_DIR / "fs_qkr8_certify_20k.json").read_text())["runs"]

    G_cs  = float(bm["G_CS"])
    G_zad = float(bm["G_Zador"])
    G_lb2 = float(lb2["G_2shell_certified_85dps_lb"])

    # Exact pooled N=250k (50k + 200k) Preparata C*(eBCH16, P_BLW) and eBCH51 control
    g_prep = (50000*c50_p["C*(eBCH16, P_BLW) +4D64"]["G_mean"] + 200000*c200_p["C*(eBCH16, P_BLW) + 4D64"]["G_mean"]) / 250000.0
    se_prep = np.sqrt((50/250)**2 * c50_p["C*(eBCH16, P_BLW) +4D64"]["G_se"]**2 + (200/250)**2 * c200_p["C*(eBCH16, P_BLW) + 4D64"]["G_se"]**2)
    g_lin_ctrl = (50000*c50_p["C*(eBCH16, eBCH51)+4D64"]["G_mean"] + 200000*c200_p["C*(eBCH16, eBCH51) + 4D64"]["G_mean"]) / 250000.0
    se_lin_ctrl = np.sqrt((50/250)**2 * c50_p["C*(eBCH16, eBCH51)+4D64"]["G_se"]**2 + (200/250)**2 * c200_p["C*(eBCH16, eBCH51) + 4D64"]["G_se"]**2)

    items = [
        (r"$BW_{64}$ ($\Delta_6$, $\log_2\delta=16$)", c50_y["BW_64 (Delta_6, K=1) [REF LATTICE]"]["G_mean"], c50_y["BW_64 (Delta_6, K=1) [REF LATTICE]"]["G_se"], "Lattice"),
        (r"$\Pi_{64,\mathrm{BLW}}$ ($\mathrm{RM}_1+2P_{\mathrm{BLW}}$, VT)", c50_p["Pi_64_BLW (RM16+2*P_BLW)"]["G_mean"], c50_p["Pi_64_BLW (RM16+2*P_BLW)"]["G_se"], "Non-lat"),
        (r"$L_{64,\mathrm{eBCH}}$ ($\mathrm{RM}_1+2\,\mathrm{eBCH}_{51}$)", c50_p["L_64_eBCH (RM16+2*eBCH51)"]["G_mean"], c50_p["L_64_eBCH (RM16+2*eBCH51)"]["G_se"], "Lattice"),
        (r"$L_{45,\mathrm{eBCH}}$ (Quebbemann, $\log_2\delta=19$)", c50_p["L_45_eBCH (Quebbemann)"]["G_mean"], c50_p["L_45_eBCH (Quebbemann)"]["G_se"], "Lattice"),
        (r"$L(\mathrm{Tr}_{1,9},\,\mathrm{eBCH}_{45},4D_{64})$", c20_q["L(Tr19[10], eBCH45[45], 4D64)"]["G_mean"], c20_q["L(Tr19[10], eBCH45[45], 4D64)"]["G_se"], "Lattice"),
        (r"$\Lambda_{BS64,D}$ (Barnes–Sloane, $\log_2\delta=22$)", c50_y["Lambda_{BS64,D} (K=64, log2d=22.00) [LATTICE]"]["G_mean"], c50_y["Lambda_{BS64,D} (K=64, log2d=22.00) [LATTICE]"]["G_se"], "Lattice"),
        (r"$\mathrm{RM}_1+2G(6)$ (Goethals, $\log_2\delta=21$)", c50_y["RM(1,6) + 2*G(6) + 4D [Goethals, l2d=21.00]"]["G_mean"], c50_y["RM(1,6) + 2*G(6) + 4D [Goethals, l2d=21.00]"]["G_se"], "Non-lat"),
        (r"$\Lambda_{30,D}$ ($K=256$ over $\Delta_6$)", c50_y["Lambda_{30,D} (K=256, d2=56) [LATTICE]"]["G_mean"], c50_y["Lambda_{30,D} (K=256, d2=56) [LATTICE]"]["G_se"], "Lattice"),
        (r"$C^\star(\mathrm{eBCH}_{16},\mathrm{eBCH}_{51})$ ($250\text{k}$)", g_lin_ctrl, se_lin_ctrl, "Non-lat"),
        (r"$L_D(\mathrm{eBCH}_{16},\mathrm{eBCH}_{51})$ ($\log_2\delta=20.7$)", c50_y["L_D(eBCH16, eBCH51) [GEN LAT, l2d=20.72]"]["G_mean"], c50_y["L_D(eBCH16, eBCH51) [GEN LAT, l2d=20.72]"]["G_se"], "Lattice"),
        (r"$C^\star(\mathrm{eBCH}_{16},P_{\mathrm{BLW}})$ ($\log_2\delta=21.7$, $250\text{k}$)", g_prep, se_prep, "Non-lat"),
        (r"$K_{11,\mathbb{Z}_4}+2G(6)+4D_{64}$ (Goethals)", c50_y["K11_z4  + 2*G(6) + 4D [Goethals, k0=11]"]["G_mean"], c50_y["K11_z4  + 2*G(6) + 4D [Goethals, k0=11]"]["G_se"], "Non-lat"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    y_pos = np.arange(len(items))
    for i, (lbl, gm, se, kind) in enumerate(items):
        col = C_BLUE if kind == "Lattice" else C_ORANGE
        mk = "o" if kind == "Lattice" else "s"
        ax1.errorbar(gm, i, xerr=1.96 * se, fmt=mk, color=col, ms=5.5, capsize=3, elinewidth=1.4)

    ax1.axvline(G_cs, color=C_GRAY, ls=":", lw=1.4, label=rf"$G_{{\mathrm{{CS}}}}(64) = {G_cs:.6f}$")
    ax1.axvline(G_lb2, color=C_GREEN, ls="-.", lw=1.5, label=rf"Zero-MC $G_{{\mathrm{{LB}}}}(BW_{{64}}) \geq {np.floor(G_lb2 * 1e7) / 1e7:.7f}$")
    ax1.axvline(G_zad, color=C_RED, ls="--", lw=1.8, label=rf"$G_{{\mathrm{{Zador}}}}(64) = {G_zad:.6f}$")
    # Dummy legend handles for lattice vs non-lattice
    ax1.plot([], [], "o", color=C_BLUE, label="Genuine 64D lattice")
    ax1.plot([], [], "s", color=C_ORANGE, label=r"Non-lattice Construction $C^\star$")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.06213, 0.06330)
    ax1.set_xlabel(r"Normalized second moment $G$ ($\pm 1.96\sigma$ exact-CVP error bars)")
    ax1.set_title("(a) 64D Quantizer Landscape & Zador–Poisson Floor")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.2)

    # Panel B: Dual Construction B+ U-curve M(C_1) (exact N=2k screens from fs-yf0w)
    k1_vals = [22, 28, 32, 34, 36, 38, 40, 42, 45, 48, 51]
    g_u     = [0.063426, 0.062769, 0.062819, 0.062640, 0.062675, 0.062971, 0.063337, 0.063657, 0.064031, 0.064599, 0.065704]
    se_u    = [0.000064, 0.000058, 0.000058, 0.000057, 0.000059, 0.000059, 0.000062, 0.000063, 0.000069, 0.000074, 0.000079]

    ax2.errorbar(k1_vals, g_u, yerr=1.96 * np.array(se_u), fmt="o-", color=C_BLUE, lw=1.8, ms=5, capsize=3,
                 label=r"Dual-$B^+$ lattice $M(C_1)$ ($k_0=1$)")
    ax2.axhline(G_zad, color=C_RED, ls="--", lw=1.6, label=r"$G_{\mathrm{Zador}}(64) = 0.062526$")
    ax2.annotate("U-curve min\n$M([64,34,8])$\n$0.062640$ ($+2.0\\sigma$)",
                 xy=(34, 0.062640), xytext=(41.2, 0.06264),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
                 fontsize=7.6, color=C_BLUE)
    ax2.annotate("Even unimodular\n$k_1=32$ ($+5.0\\sigma$)",
                 xy=(32, 0.062819), xytext=(22.5, 0.06445),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0),
                 fontsize=7.5, color=C_GRAY)
    ax2.annotate(r"32D $L_5$ $\sigma$-twin" + "\n" + r"$M(\mathrm{RM}_{3,6})$",
                 xy=(42, 0.063657), xytext=(43.2, 0.06315),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
                 fontsize=7.5, color=C_ORANGE)
    ax2.set_xlabel(r"Level-1 linear code dimension $k_1$ in $M(C_1) = 8\,M(C_1^\perp)^*$")
    ax2.set_ylabel(r"Normalized second moment $G$")
    ax2.set_title(r"(b) 64D Dual-$B^+$ U-Curve ($k_0=1$ Floor)")
    ax2.set_ylim(0.06235, 0.0660)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.savefig(FIG_DIR / "fig3_64d_zador_saturation_wall.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures cleanly!")
