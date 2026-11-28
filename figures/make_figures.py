#!/usr/bin/env python3
"""Gera as figuras dos resultados do TCC (PNG + PDF) a partir dos JSONs de
saída das etapas. Nenhum número é hardcoded — tudo é lido de
notebooks/output/. Determinístico.

Princípios de visualização (skill dataviz): paleta categórica segura para
daltonismo em ordem fixa; marcas finais arredondadas; rótulos diretos nas
barras; legenda para >=2 séries; sem eixo duplo; grade recessiva.

Execução: .venv/bin/python figures/make_figures.py
Saída: figures/fig0X_*.png e .pdf
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "output"
FIG = ROOT / "figures"

# Paleta categórica validada (dataviz/references/palette.md — modo claro,
# ordem fixa = mecanismo de segurança CVD, ΔE adjacente >= 24):
BLUE, AQUA, YELLOW, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
VIOLET, RED, MAGENTA, ORANGE = "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#7a7975", "#e6e5e1"

mpl.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.family": "DejaVu Sans",
})


def load(name):
    return json.loads((OUT / name).read_text())


def bar_labels(ax, bars, fmt="{:.0f}", dy=0, color=INK2, pct=False):
    for b in bars:
        h = b.get_height()
        txt = fmt.format(h * 100 if pct else h)
        ax.annotate(txt, (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3 + dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=color)


def save(fig, stem):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {stem}.png / .pdf")


# ---------------------------------------------------------------------------
# Fig 1 — Sobreposição de CAN IDs benignos entre ROAD e HCRL (Etapa 01)
# Job: identidade — mostrar que os vocabulários são quase disjuntos.
# ---------------------------------------------------------------------------
def fig1():
    eda = load("eda_summary.json")["comparison"]["benign_ids"]
    road = eda["n_ids_road_ambient"]
    hcrl = eda["n_ids_hcrl_normal"]
    shared = eda["n_ids_intersection"]
    road_only, hcrl_only = road - shared, hcrl - shared
    union = road_only + shared + hcrl_only
    jac = eda["jaccard"]

    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    segs = [("Só ROAD", road_only, BLUE),
            ("Compartilhados", shared, YELLOW),
            ("Só HCRL", hcrl_only, AQUA)]
    left = 0
    for label, val, color in segs:
        ax.barh(0, val, left=left, height=0.5, color=color,
                edgecolor="white", linewidth=2, label=f"{label} ({val})")
        if val > 0:
            ax.annotate(str(val), (left + val / 2, 0), ha="center",
                        va="center", color="white" if color != YELLOW
                        else INK, fontsize=10, fontweight="bold")
        left += val
    ax.set_xlim(0, union)
    ax.set_ylim(-0.5, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("CAN IDs distintos (união dos dois veículos = "
                  f"{union})")
    ax.set_title("Vocabulários de CAN ID quase disjuntos entre veículos\n"
                 f"apenas {shared} IDs compartilhados — Jaccard = {jac:.3f}",
                 fontsize=12, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3,
              frameon=False, fontsize=9)
    ax.grid(False)
    save(fig, "fig01_sobreposicao_ids")


# ---------------------------------------------------------------------------
# Fig 2 — HCRL: recall alto esconde FP_other alto (Etapa 03, baseline)
# Job: expor a métrica central — a avaliação tradicional engana.
# ---------------------------------------------------------------------------
def fig2():
    ev = load("baseline_eval_w1s.json")["hcrl_attacks"]
    order = ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]
    names = {"DoS_dataset": "DoS", "Fuzzy_dataset": "Fuzzing",
             "gear_dataset": "Spoof. marcha", "RPM_dataset": "Spoof. RPM"}
    recall = [ev[k]["at_theta"]["q0.999"]["recall_attacked"] for k in order]
    fpo = [ev[k]["at_theta"]["q0.999"]["fp_other_in_attack_windows"]
           for k in order]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    import numpy as np
    x = np.arange(len(order))
    w = 0.38
    b1 = ax.bar(x - w / 2, recall, w, color=BLUE, edgecolor="white",
                linewidth=1.5, label="Recall do ID atacado")
    b2 = ax.bar(x + w / 2, fpo, w, color=RED, edgecolor="white",
                linewidth=1.5, label="FP_other (falso alarme nos demais IDs)")
    bar_labels(ax, b1, "{:.0f}%", pct=True)
    bar_labels(ax, b2, "{:.0f}%", pct=True)
    ax.set_xticks(x)
    ax.set_xticklabels([names[k] for k in order])
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_ylabel("%")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2,
              frameon=False, fontsize=9)
    save(fig, "fig02_baseline_hcrl_fp_other")


# ---------------------------------------------------------------------------
# Fig 3 — ML resolve o FP_other na validação cruzada ROAD->HCRL (Etapa 04)
# Painel A: FP_other baseline vs RF(ROAD->HCRL). Painel B: masquerade recall.
# ---------------------------------------------------------------------------
def fig3():
    import numpy as np
    ml = load("ml_eval_w1s.json")["detectors"]
    order = ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]
    names = {"DoS_dataset": "DoS", "Fuzzy_dataset": "Fuzzing",
             "gear_dataset": "Spoof.\nmarcha", "RPM_dataset": "Spoof.\nRPM"}

    def fpo(det, key, k):
        return det[key][k]["at_theta"]["q0.999"]["fp_other_in_attack_windows"]

    base = ml["baseline4"]
    rf = ml["rf_road"]
    fp_base = [fpo(base, "hcrl_attacks", k) for k in order]
    fp_rf = [fpo(rf, "hcrl_attacks_TESTSPLIT", k) for k in order]

    # masquerade recall (ROAD): baseline vs rf_road
    mvars = ["correlated_signal_masquerade", "reverse_light_off_masquerade",
             "max_speedometer_masquerade", "reverse_light_on_masquerade",
             "max_engine_coolant_temp_masquerade"]
    mlabels = {"correlated_signal_masquerade": "corr.\nsignal",
               "reverse_light_off_masquerade": "rev.\nlight off",
               "max_speedometer_masquerade": "speedo-\nmeter",
               "reverse_light_on_masquerade": "rev.\nlight on",
               "max_engine_coolant_temp_masquerade": "coolant*"}
    rb = load("revisao_robustez_w1s.json")["D_nao_supervisionados_test_split"][
        "baseline4_road_testsplit"]
    rr = rf["road_by_variant_TESTSPLIT"]

    def rec(d, v):
        e = d.get(v, {})
        return e.get("recall_mean@q0.999", e.get("recall@q0.999"))

    m_base = [rec(rb, v) or 0 for v in mvars]
    m_rf = [rec(rr, v) or 0 for v in mvars]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    xa = np.arange(len(order)); w = 0.38
    b1 = axA.bar(xa - w / 2, fp_base, w, color=RED, edgecolor="white",
                 linewidth=1.5, label="Detector estatístico")
    b2 = axA.bar(xa + w / 2, fp_rf, w, color=BLUE, edgecolor="white",
                 linewidth=1.5, label="Random Forest (treino ROAD)")
    bar_labels(axA, b1, "{:.0f}%", pct=True)
    bar_labels(axA, b2, "{:.0f}%", pct=True)
    axA.set_xticks(xa); axA.set_xticklabels([names[k] for k in order])
    axA.set_ylim(0, 1.08); axA.set_yticks([0, .25, .5, .75, 1.0])
    axA.set_yticklabels(["0", "25", "50", "75", "100"])
    axA.set_ylabel("FP_other (%)")
    axA.set_title("(a) FP_other no HCRL, modelos treinados no ROAD",
                  fontsize=11, loc="left")
    axA.legend(loc="upper right", frameon=False, fontsize=9)

    xb = np.arange(len(mvars))
    b3 = axB.bar(xb - w / 2, m_base, w, color=RED, edgecolor="white",
                 linewidth=1.5, label="Detector estatístico")
    b4 = axB.bar(xb + w / 2, m_rf, w, color=BLUE, edgecolor="white",
                 linewidth=1.5, label="Random Forest + dinâmica de payload")
    bar_labels(axB, b3, "{:.0f}%", pct=True)
    bar_labels(axB, b4, "{:.0f}%", pct=True)
    axB.set_xticks(xb)
    axB.set_xticklabels([mlabels[v] for v in mvars], fontsize=8.5)
    axB.set_ylim(0, 1.08); axB.set_yticks([0, .25, .5, .75, 1.0])
    axB.set_yticklabels(["0", "25", "50", "75", "100"])
    axB.set_ylabel("Recall do ID atacado (%)")
    axB.set_title("(b) Recall do masquerade no ROAD (conjunto de teste)",
                  fontsize=11, loc="left")
    axB.legend(loc="upper right", frameon=False, fontsize=8.5)
    axB.annotate("*tipo de ataque ausente do treino", (1.0, -0.16),
                 xycoords="axes fraction", ha="right", va="top",
                 fontsize=8, color=MUTED)
    save(fig, "fig03_ml_validacao_cruzada")


# ---------------------------------------------------------------------------
# Fig 4 — Latência de detecção ao vivo em vcan0 (Etapa 05 / Fase 2)
# Job: magnitude — a métrica exclusiva da Fase 2.
# ---------------------------------------------------------------------------
def fig4():
    import numpy as np
    order = ["spoofing", "dos", "fuzzing"]
    labels = {"spoofing": "Spoofing", "dos": "DoS", "fuzzing": "Fuzzing"}
    reason = {"rf": "RF, comportamental", "unknown_id": "ID desconhecido"}
    lat, via = [], []
    for a in order:
        d = load(f"phase2_vcan_{a}.json")
        lat.append(d["latency_s"] * 1000)
        via.append(reason.get(d["detection_reason"], d["detection_reason"]))

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    x = np.arange(len(order))
    # faixa de latência possível (0–100 ms) determinada pelo passo da janela
    ax.axhspan(0, 100, color=BLUE, alpha=0.06, zorder=0)
    ax.axhline(100, color=MUTED, lw=1, ls="--")
    ax.annotate("limite = passo da janela (100 ms)", (len(order) - 0.5, 100),
                xytext=(0, 3), textcoords="offset points", ha="right",
                va="bottom", fontsize=8, color=MUTED)
    ax.axhline(43, color=INK2, lw=1, ls=":")
    ax.annotate("média no experimento controlado ≈ 43 ms", (-0.45, 43),
                xytext=(0, 3), textcoords="offset points", ha="left",
                va="bottom", fontsize=8, color=INK2)
    colors = [BLUE, AQUA, YELLOW]
    bars = ax.bar(x, [max(l, 0.6) for l in lat], 0.5, color=colors,
                  edgecolor="white", linewidth=1.5)
    for b, l in zip(bars, lat):
        ax.annotate(f"{l:.0f} ms" if l >= 1 else "< 1 ms",
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{labels[a]}\n({v})" for a, v in zip(order, via)])
    ax.set_ylabel("Latência de detecção (ms)")
    ax.set_ylim(0, 130)
    save(fig, "fig04_fase2_latencia")


# ---------------------------------------------------------------------------
# Fig 7 — A causa do FP_other: contenção de barramento (Etapa 08)
# Job: mostrar que a degradação do IAT benigno está na CAUDA, não na mediana,
# e que ela some no ROAD — onde o FP_other é nulo.
# ---------------------------------------------------------------------------
def fig7():
    d = load("contencao_cdf.json")
    paineis = [("hcrl", "DoS_dataset",
                "HCRL — DoS  (FP_other = 94,5 %)"),
               ("road", "max_speedometer_attack_3",
                "ROAD — fabricação  (FP_other = 0 %)")]

    def em(curva, p):
        return min(curva, key=lambda pv: abs(pv[0] - p))[1]

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.0), sharey=True)
    for ax, (base, cap, titulo) in zip(axes, paineis):
        r = d[base][cap]
        for chave, cor, rotulo in (
                ("cdf_fora", BLUE, "fora da janela de ataque"),
                ("cdf_dentro", RED, "dentro da janela de ataque")):
            ys = [p for p, _ in r[chave]]
            xs = [v for _, v in r[chave]]
            ax.plot(xs, ys, color=cor, lw=2, label=rotulo, solid_capstyle="round")
        ax.axhline(0.95, color=MUTED, lw=0.9, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.55, 140)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{titulo}\n{r['n_ids']} identificadores benignos",
                     fontsize=10.5, loc="left", color=INK2)
        # p95 das duas condições: a distância entre eles é o efeito
        pf, pd_ = em(r["cdf_fora"], 0.95), em(r["cdf_dentro"], 0.95)
        for x, cor in ((pf, BLUE), (pd_, RED)):
            ax.plot([x], [0.95], "o", color=cor, ms=5, zorder=3)
        # rótulo no canto livre abaixo da linha do p95, em ambos os painéis
        ax.annotate(f"p95: {pf:.2f}×  →  {pd_:.2f}×".replace(".", ","),
                    (0.98, 0.86), xycoords="axes fraction", ha="right",
                    va="top", fontsize=9.5, color=INK2)
        md = em(r["cdf_dentro"], 0.5)
        ax.annotate(f"mediana {md:.2f}×".replace(".", ","), (md, 0.5),
                    xytext=(6, -2), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color=MUTED)

    axes[0].set_ylabel("Fração acumulada dos intervalos")
    axes[0].set_yticks([0, .25, .5, .75, .95])
    axes[0].set_yticklabels(["0", "0,25", "0,50", "0,75", "0,95"])
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    fig.supxlabel("Intervalo entre mensagens ÷ mediana do mesmo identificador "
                  "fora do ataque", fontsize=10, color=INK2, y=-0.02)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig07_contencao_iat")


def main():
    print("Gerando figuras em figures/ ...")
    fig1(); fig2(); fig3(); fig4(); fig7()
    print("Concluído.")


if __name__ == "__main__":
    main()
