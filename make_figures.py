"""Figuras del póster y cifras clave del informe, calculadas con el código del repositorio.

Uso:
    python make_figures.py AUDIO.wav --out ../correccion/poster_figs --json ../correccion/resultados_clave.json

Las figuras son PDF vectoriales. Las cifras se escriben en JSON para citarlas en el
informe y en el póster con su origen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import cmva_extractor_late_fusion_multiscale as ms  # noqa: E402
from cmva_extractor_late_fusion import CMVALateFusionExtractor  # noqa: E402
from cmva_extractor_late_fusion_multiscale import CMVALateFusionExtractorMultiscale  # noqa: E402

WEIGHTS = {"timbre": 0.35, "harmony": 0.35, "rhythm": 0.20, "energy": 0.10}
MEASURES = dict(
    windows_s=(1.0, 2.0, 4.0, 8.0),
    represent_stat="mean",
    linear_methods=("pearson", "spearman", "rv"),
    nonlinear_methods=("dcor", "nhsic", "mi"),
    mi_k=3,
)
BLOCKS = ["low_scalar", "timbre", "harmony", "rhythm"]

INK = "#2B2D42"
PLUM = "#6A4C93"
AMBER = "#F2A541"
MINT = "#3FA796"
GREY = "#B8B8C4"

plt.rcParams.update({
    "font.size": 26,
    "axes.labelsize": 28,
    "axes.titlesize": 30,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 24,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


SHORT = ["E", "T", "H", "R"]  # E = escalares (low_scalar), T = timbre, H = armonía, R = ritmo


def synthetic_note(fig):
    """Rotulo obligatorio: estas figuras usan la senal sintetica, no los datos del articulo."""
    fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, 0.2))  # hueco para la nota
    fig.text(0.5, 0.0, "Synthetic data (sintetico_fx_30s.wav), not FxMechanRhythm2.wav",
             ha="center", va="top", fontsize=18, color=INK)


def panel_title(ax, letter, text):
    """Letra de panel en negrita dentro del título, para no chocar con los ejes."""
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", pad=12)


def heat_nan(ax, M, title):
    """Mapa de calor de una matriz de dependencia; las celdas NaN se marcan como no estimables."""
    cmap = plt.get_cmap("Purples").copy()
    cmap.set_bad(color=GREY)
    data = np.ma.masked_invalid(M)
    im = ax.imshow(data, vmin=0.0, vmax=1.0, cmap=cmap)
    ax.set_xticks(range(len(SHORT)), SHORT)
    ax.set_yticks(range(len(SHORT)), SHORT)
    ax.set_title(title, pad=10, fontsize=24)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = "n.d." if np.isnan(M[i, j]) else f"{M[i, j]:.2f}"
            color = "white" if (not np.isnan(M[i, j]) and M[i, j] > 0.6) else INK
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=18)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Fusión tardía y curva de novedad (sección 3.2).
    ext = CMVALateFusionExtractor(sr=22050, hop_length=512)
    blocks = ext.extract_blocks_from_file(args.audio)
    lf = ext.late_fusion_ssm(blocks, fusion_method="weighted_sum", weights=WEIGHTS,
                             mode="affinity", bandwidth="med_k_scalar")
    nov, _ = ext.novelty_curve_from_ssm(lf.fused_ssm, kernel_size=64, normalize="zscore")
    times = blocks.times
    T = times.size

    # 2. Dependencia multiescala: descriptiva (solapada) e inferencial (no solapada).
    mext = CMVALateFusionExtractorMultiscale(sr=22050, hop_length=512)
    mblocks = mext.extract_blocks_from_file(args.audio)
    desc = mext.multiscale_analysis(mblocks, stride_ratio=0.25, **MEASURES)
    infer = mext.multiscale_analysis(mblocks, stride_ratio=1.0, **MEASURES)
    # Las etiquetas de escala incluyen el stride, así que se emparejan por posición.
    scales = list(desc.dependence.nonlinear_cross.keys())
    infer_scales = list(infer.dependence.nonlinear_cross.keys())

    # 3. Verificaciones numéricas con las funciones del código del repositorio.
    rng_reps = 200
    rv_null = {}
    for n in (12, 27, 114, 500):
        rng = np.random.default_rng(1)
        vals = [ms._rv_coefficient(rng.standard_normal((n, 13)), rng.standard_normal((n, 12)))
                for _ in range(rng_reps)]
        rv_null[n] = (float(np.mean(vals)), float(np.percentile(vals, 95)))

    frames_E = blocks.blocks["energy"]
    silent = (frames_E[:, 0] == 0.0) & (frames_E[:, 2] == 0.0)  # rms = 0 y onset = 0
    x_ties = frames_E[:, 0]
    y_ties = frames_E[:, 2]
    mi_no_jitter = ms._ksg_mi(x_ties, y_ties, k=3, jitter=0.0, seed=0)
    mi_jitter = ms._ksg_mi(x_ties, y_ties, k=3, jitter=1e-10, seed=0)

    E1 = desc.stats.by_scale[scales[0]]["energy"].get("mean")  # 1 s, descriptiva
    raw_self = [ms._hsic(E1[:, i], E1[:, i]) for i in range(E1.shape[1])]
    norm_self = [ms._nhsic(E1[:, i], E1[:, i]) for i in range(E1.shape[1])]
    raw_cross = ms._hsic(E1[:, 0], E1[:, 1])
    nrm_cross = ms._nhsic(E1[:, 0], E1[:, 1])

    # ---------------------------------------------------- Figura 1: SSM y novedad
    # Methods: fig_ssm_novelty.pdf
    # 1. Señal sintética de 30 s; bloques con extracción numpy/scipy (reconstrucción).
    # 2. Pesos de fusión tardía: timbre 0.35, harmony 0.35, rhythm 0.20, energy 0.10 (normalizados).
    # 3. SSM por bloque: afinidad exp(-D/h), h = mediana de distancias al 10.º vecino.
    # 4. SSM fusionada: suma ponderada; se muestra submuestreada cada 4 frames.
    # 5. Novelty curve: kernel de tablero 64x64 con ahusamiento gaussiano, z-score.
    fig = plt.figure(figsize=(13.0, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    step = 4
    sub = lf.fused_ssm[::step, ::step]
    vlo, vhi = np.percentile(sub, 2), np.percentile(sub, 99.5)  # contraste por percentiles
    im = ax.imshow(sub, cmap="magma", origin="upper", vmin=vlo, vmax=vhi,
                   extent=[0, times[-1], times[-1], 0])
    for t in (10, 20, 25):
        ax.axhline(t, color=AMBER, lw=2.0, ls="--")
        ax.axvline(t, color=AMBER, lw=2.0, ls="--")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("time (s)")
    panel_title(ax, "A", "Fused SSM")
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(times, nov, color=PLUM, lw=2.2)
    for t in (10, 20, 25):
        ax2.axvline(t, color=AMBER, lw=2.0, ls="--")
    peak = int(np.argmax(nov))
    ax2.plot(times[peak], nov[peak], "o", color=INK, ms=12)  # pico: el valor exacto va en el JSON
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("novelty (z)")
    panel_title(ax2, "B", "Novelty curve")
    synthetic_note(fig)
    fig.savefig(args.out / "fig_ssm_novelty.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------- Figura 2: dependencia nHSIC
    # Methods: fig_dependence.pdf
    # 1. Ventanas de 1, 2, 4 y 8 s sobre los bloques de la fusión (representación: media por ventana).
    # 2. Fila superior: stride 0.25 (descriptiva, solapada). Fila inferior: stride 1.0 (no solapada).
    # 3. Celda: nHSIC cruzado entre bloques, con núcleo gaussiano y mediana por par.
    # 4. Celdas grises: escala con menos de 4 windows, no estimable (n.d.).
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 8.6))
    for col, (sd, si) in enumerate(zip(scales, infer_scales)):
        wlabel = f"{float(sd.split('_')[0][1:-1]):g} s"  # "w1.00s" -> "1 s"
        heat_nan(axes[0, col], desc.dependence.nonlinear_cross[sd]["nhsic"], wlabel)
        heat_nan(axes[1, col], infer.dependence.nonlinear_cross[si]["nhsic"], wlabel)
    fig.tight_layout()
    fig.subplots_adjust(left=0.13)
    pa = axes[0, 0].get_position()
    pb = axes[1, 0].get_position()
    fig.text(0.015, pa.y0 + pa.height / 2, "A  overlapping (stride 0.25)", rotation=90,
             va="center", ha="left", fontsize=22)
    fig.text(0.015, pb.y0 + pb.height / 2, "B  non-overlapping (stride 1.0)", rotation=90,
             va="center", ha="left", fontsize=22)
    synthetic_note(fig)
    fig.savefig(args.out / "fig_dependence.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------- Figura 3: verificaciones
    # Methods: fig_checks.pdf
    # 1. Panel A: mean RV y 95th percentile con datos independientes (13 y 12 dimensiones), 200 réplicas por n.
    # 2. Panel B: KSG sobre rms y onset frame a frame, sin y con desempate (jitter 1e-10).
    # 3. Panel C: raw HSIC y nHSIC de cada dimensión self (energía, 1 s, descriptiva).
    # 4. Panel D: número de windows por escala para el archivo, con y sin solapamiento.
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.0))
    ns = sorted(rv_null)
    means = [rv_null[n][0] for n in ns]
    p95 = [rv_null[n][1] for n in ns]
    axes[0, 0].plot(ns, means, "o-", color=PLUM, lw=2.5, ms=10, label="mean")
    axes[0, 0].plot(ns, p95, "s--", color=AMBER, lw=2.0, ms=9, label="95th percentile")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("n (windows)")
    axes[0, 0].set_ylabel("mean RV")
    axes[0, 0].legend(frameon=False)
    panel_title(axes[0, 0], "A", "RV, independent data")

    labels = ["no jitter", "jitter 1e-10"]
    vals = [mi_no_jitter, mi_jitter]
    shown = [min(v, 1.0) if np.isfinite(v) else 1.0 for v in vals]
    bars = axes[0, 1].bar(labels, shown, color=[AMBER, MINT])
    for b, v in zip(bars, vals):
        txt = "+inf" if not np.isfinite(v) else f"{v:.3f}"
        axes[0, 1].text(b.get_x() + b.get_width() / 2, 1.03, txt, ha="center", fontsize=26, color=INK)
    axes[0, 1].set_ylim(0, 1.3)
    axes[0, 1].set_ylabel("MI (nats)")
    panel_title(axes[0, 1], "B", "KSG with ties")

    dims = np.arange(len(raw_self)) + 1
    w = 0.38
    axes[1, 0].bar(dims - w / 2, raw_self, width=w, color=PLUM, label="raw HSIC")
    axes[1, 0].bar(dims + w / 2, norm_self, width=w, color=MINT, label="nHSIC")
    axes[1, 0].set_xticks(dims)
    axes[1, 0].set_xlabel("energy dimension")
    axes[1, 0].set_ylabel("self")
    axes[1, 0].set_ylim(0, 1.45)
    axes[1, 0].legend(frameon=False, loc="upper left", ncol=2)
    panel_title(axes[1, 0], "C", "Self-dependence per dimension")

    desc_counts = [desc.stats.by_scale[s]["timbre"].get("mean").shape[0] for s in scales]
    inf_counts = [infer.stats.by_scale[si]["timbre"].get("mean").shape[0] for si in infer_scales]
    xs = np.arange(len(scales))
    axes[1, 1].bar(xs - w / 2, desc_counts, width=w, color=PLUM, label="overlapping (0.25)")
    axes[1, 1].bar(xs + w / 2, inf_counts, width=w, color=MINT, label="non-overlapping (1.0)")
    axes[1, 1].axhline(4, color=AMBER, lw=2.2, ls="--")
    axes[1, 1].set_xticks(xs, [f"{float(s.split('_')[0][1:-1]):g} s" for s in scales])
    axes[1, 1].set_ylabel("windows")
    axes[1, 1].legend(frameon=False)
    panel_title(axes[1, 1], "D", "Windows per scale")
    fig.tight_layout()
    synthetic_note(fig)
    fig.savefig(args.out / "fig_checks.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------- cifras clave (JSON)
    key = {
        "audio": args.audio.name,
        "frames_T": int(T),
        "novelty_peak_s": float(times[peak]),
        "novelty_at_boundaries_z": {f"{t}s": round(float(nov[int(np.argmin(np.abs(times - t)))]), 3)
                                    for t in (10, 20, 25)},
        "novelty_local_max_top3_s": [round(float(times[i]), 2)
                                     for i in np.argsort(nov)[::-1][:3]],
        "rv_null_mean_p95": {str(n): [round(a, 4), round(b, 4)] for n, (a, b) in rv_null.items()},
        "ksg_ties_no_jitter": "inf" if not np.isfinite(mi_no_jitter) else round(float(mi_no_jitter), 4),
        "ksg_ties_jitter": round(float(mi_jitter), 4),
        "ksg_ties_frames": int(np.sum(silent)),
        "hsic_raw_self_energy_1s": [round(float(v), 5) for v in raw_self],
        "nhsic_self_energy_1s": [round(float(v), 5) for v in norm_self],
        "hsic_raw_pair_energy_1s": round(float(raw_cross), 5),
        "nhsic_pair_energy_1s": round(float(nrm_cross), 5),
        "windows_desc": {s: int(c) for s, c in zip(scales, desc_counts)},
        "windows_infer": {s: int(c) for s, c in zip(infer_scales, inf_counts)},
        "note": "Señal sintética (datos_sinteticos/sintetico_fx_30s.wav); no es FxMechanRhythm2.wav.",
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(key, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
