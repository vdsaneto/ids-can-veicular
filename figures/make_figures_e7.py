#!/usr/bin/env python3
"""E7 — figuras do artigo reescrito (D90), a partir dos JSONs congelados.

  fig08_pipeline_fusao        pipeline: stat4_uni + RF -> ECDF -> máximo -> θ,
                              com a regra de ID desconhecido
  fig09_curva_recall_fpother  recall × FP_other variando q (campo "curve"),
                              HCRL e ROAD fabricação; uni, bi, RF, fusão
  fig10_fpother_captura_hcrl  FP_other por captura do HCRL, uni × bi, IC 95 %
  fig11_latencia_ao_vivo      latência por execução ao vivo (RF, uni, fusão)

Fontes: notebooks/output/ec_final_v2.json, notebooks/output/e5_fase2.json.
Nenhum número digitado. Saída: figures/*.pdf e figures/*.png
(prévia).

Execução (da raiz): .venv/bin/python -I figures/make_figures_e7.py
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "output"
IMG = ROOT / "figures"
PRE = ROOT / "figures"

# Paleta categórica validada (dataviz, modo claro; ordem fixa). Contraste
# < 3:1 no aqua e no amarelo: marcadores e estilos de linha distintos e
# rótulos diretos como codificação secundária.
BLUE, AQUA, YELLOW, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#7a7975", "#e6e5e1"
DET = {  # cor, marcador, estilo, rótulo — segue o detector em todas as figuras
    "stat4_uni": (BLUE, "o", "-", "Unilateral"),
    "stat4_bi": (AQUA, "s", "--", "Bilateral"),
    "rf": (YELLOW, "^", "-.", "RF"),
    "hyb_maxcal_uni4": (GREEN, "D", "-", "Fusão"),
}

mpl.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
})

EC = json.loads((OUT / "ec_final_v2.json").read_text())["targets"]
E5 = json.loads((OUT / "e5_fase2.json").read_text())


def entry(tgt, det):
    r = EC[tgt][det]
    return r["range"] if "range" in r else r


def save(fig, stem):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(PRE / f"{stem}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {stem}: figures/{stem}.pdf, figures/{stem}.png")


# ------------------------------------------------------------- fig08
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        nl = title.count("\n")
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.3,rounding_size=1.2",
                                    lw=1.4, ec=color, fc="white", zorder=2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top",
                fontsize=9.5, weight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 6.4 - 3.2 * nl, body, ha="center", va="top",
                fontsize=8, color=INK2, zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=MUTED, ls="-", text=None, tx=0, ty=1.2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.3, color=color,
                                     ls=ls, zorder=1))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text,
                    ha="center", va="bottom", fontsize=7.6, color=INK2)

    box(0, 15, 15, 16, "Janela de 1 s",
        "pares (janela, ID)\n6 características\n+ pares ausentes\n(ID periódico)",
        MUTED)
    box(20, 15, 15, 16, "Perfil benigno",
        "mediana e MAD\npor ID e\ncaracterística\n→ escores z", MUTED)
    box(41, 26, 17, 16, "Estatístico\nunilateral",
        "máx(z_f⁺, |z| das\ndemais 3)", BLUE)
    box(41, 4, 17, 16, "Random Forest",
        "6 escores z\n→ probabilidade", YELLOW)
    box(63, 26, 14, 16, "ECDF benigna",
        "F(s) = fração do\nbenigno < s", BLUE)
    box(63, 4, 14, 16, "ECDF benigna",
        "F(s) = fração do\nbenigno < s", YELLOW)
    box(82, 15, 18, 16, "Máximo e θ",
        "s = máx(F_uni, F_RF)\nalerta se s > θ\nθ = quantil q de s\nno benigno", GREEN)

    arrow(15.6, 23, 19.4, 23)
    arrow(35.6, 25, 40.4, 33)
    arrow(35.6, 21, 40.4, 13)
    arrow(58.6, 34, 62.4, 34)
    arrow(58.6, 12, 62.4, 12)
    arrow(77.6, 33, 81.4, 26)
    arrow(77.6, 13, 81.4, 20)
    # regra de ID desconhecido: atalho para +inf, por cima dos detectores
    ax.plot([27.5, 27.5, 91, 91], [31.6, 45, 45, 33], color=INK2, lw=1.2,
            ls=(0, (4, 3)), zorder=1)
    ax.add_patch(FancyArrowPatch((91, 34), (91, 31.6), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.2, color=INK2,
                                 zorder=1))
    ax.text(59.5, 46, "ID fora do perfil → escore +∞ em qualquer detector "
            "(regra de ID desconhecido)", ha="center", va="bottom",
            fontsize=8, color=INK2)
    ax.text(59.5, 0.2, "perfil, ECDFs e θ só com tráfego benigno do veículo "
            "avaliado; RF treinado com ataques do próprio ou de outro veículo",
            ha="center", va="bottom", fontsize=7.6, color=MUTED,
            style="italic")
    save(fig, "fig08_pipeline_fusao")


# ------------------------------------------------------------- fig09
def fig_curves():
    panels = [("hcrl", "_all", "HCRL (4 capturas)"),
              ("road", "_fabricacao", "ROAD, fabricação (11 capturas)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    floor = 1e-4
    for ax, (tgt, unit, title) in zip(axes, panels):
        for det, (c, m, ls, lab) in DET.items():
            cv = entry(tgt, det)["units"][unit]["curve"]
            x = [max(v, floor) for v in cv["fp_other"]]
            y = cv["recall"]
            ax.plot(x, y, color=c, ls=ls, lw=2, label=lab, zorder=3)
            for qmark, mk_size in ((0.99, 6), (0.999, 9)):
                i = min(range(len(cv["q"])),
                        key=lambda k: abs(cv["q"][k] - qmark))
                ax.plot(x[i], y[i], marker=m, ms=mk_size, color=c,
                        mec="white", mew=1.2, ls="none", zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.8, 1.2)
        ax.set_xlabel("FP_other (escala log; valores < 10⁻⁴ no piso)")
        ax.set_title(title, fontsize=10, loc="left")
    axes[0].set_ylabel("recall")
    for ax in axes:
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].set_ylim(0.95, 1.003)
    axes[1].set_ylim(0, 1.03)
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="o", ms=6, color=MUTED, ls="none"),
          Line2D([], [], marker="o", ms=9, color=MUTED, ls="none")]
    lab += ["q = 0,99 (marcador menor)", "q = 0,999 (marcador maior)"]
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig09_curva_recall_fpother")


# ------------------------------------------------------------- fig10
def fig_fp_capture():
    caps = [("DoS_dataset", "DoS"), ("Fuzzy_dataset", "Fuzzy"),
            ("gear_dataset", "Marcha"), ("RPM_dataset", "RPM"),
            ("_all", "Média")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    off = {"stat4_uni": -0.12, "stat4_bi": 0.12}
    for det, dx in off.items():
        c, m, _, lab = DET[det]
        for i, (u, _) in enumerate(caps):
            o = entry("hcrl", det)["units"][u]["operating"]["q0.999"]
            v, ci = o["fp_other"], o["fp_other_ci"]
            ax.errorbar(i + dx, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt=m,
                        color=c, ms=8, mec="white", mew=1.2, capsize=3,
                        lw=1.5, label=lab if i == 0 else None, zorder=3)
            ax.annotate(f"{v:.3f}".replace(".", ","), (i + dx, ci[1]),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    ax.axvline(3.5, color=GRID, lw=1.2)
    ax.set_xticks(range(len(caps)), [c[1] for c in caps])
    ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel("FP_other (q = 0,999)")
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(frameon=False, loc="center left", fontsize=9)
    save(fig, "fig10_fpother_captura_hcrl")


# ------------------------------------------------------------- fig11
def fig_latency():
    res = E5["results"]["basic_short_0_150"]
    conds = [("dos", "DoS"), ("fuzzing", "Fuzzing"), ("spoof_0d0", "0x0D0"),
             ("spoof_354", "0x354"), ("spoof_2a3", "0x2A3\n(fora do treino)"),
             ("spoof_354_low", "0x354\n+2 quadros/s")]
    dets = ["rf", "stat4_uni", "hyb_maxcal_uni4"]
    off = dict(zip(dets, (-0.27, 0, 0.27)))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for det in dets:
        c, m, _, lab = DET[det]
        for i, (cond, _) in enumerate(conds):
            x = res[f"{det}|q0.999|k1"][cond]
            vals = [1000 * max(v, 1e-4) for v in x["latency_s"]["values"]]
            xs = [i + off[det] + 0.05 * ((j % 5) - 2) / 2
                  for j in range(len(vals))]
            ax.plot(xs, vals, ls="none", marker=m, ms=5.5, color=c,
                    mec="white", mew=0.8, alpha=0.9,
                    label=lab if i == 0 else None, zorder=3)
            ax.annotate(f"{x['detected']}", (i + off[det], 9000),
                        ha="center", fontsize=8, color=INK2)
    ax.axhline(100, color=MUTED, ls="--", lw=1)
    ax.text(-0.48, 115, "passo de 100 ms", ha="left", fontsize=8,
            color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(range(len(conds)), [c[1] for c in conds], fontsize=8.5)
    ax.set_ylabel("latência (ms, escala log)")
    ax.yaxis.set_major_formatter(COMMA)
    ax.text(-0.48, 15000, "execuções detectadas (de 10):", fontsize=8,
            color=INK2, ha="left")
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_ylim(0.08, 30000)
    ax.legend(frameon=False, loc="lower center", fontsize=8.5, ncol=3,
              bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig11_latencia_ao_vivo")


def main():
    fig_pipeline()
    fig_curves()
    fig_fp_capture()
    fig_latency()


if __name__ == "__main__":
    main()
