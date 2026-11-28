#!/usr/bin/env python3
"""Gera os dois diagramas esquemáticos do TCC (PNG + PDF).

Diferem de make_figures.py por não serem orientados a dados: não leem nada de
notebooks/output/, pois descrevem estrutura (o quadro CAN) e processo (o
pipeline metodológico). Mesma paleta e mesmas convenções tipográficas.

Execução: .venv/bin/python figures/make_diagrams.py
Saída: figures/fig05_quadro_can.{png,pdf} e fig06_pipeline_metodologico.{png,pdf}
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIG = Path(__file__).resolve().parent

# Mesma paleta categórica de make_figures.py.
BLUE, AQUA, YELLOW, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
VIOLET, RED, MAGENTA, ORANGE = "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#7a7975", "#e6e5e1"
PALE = "#f2f1ee"

mpl.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 11,
    "text.color": INK, "font.family": "DejaVu Sans",
})


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {stem}.png / .pdf")


def blank_ax(fig, xlim=(0, 100), ylim=(0, 100)):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, color, face=None, lw=1.4, radius=1.2, z=2):
    """Retângulo de cantos arredondados em coordenadas de dados."""
    p = FancyBboxPatch(
        (x + radius, y + radius), w - 2 * radius, h - 2 * radius,
        boxstyle=f"round,pad={radius}", linewidth=lw,
        edgecolor=color, facecolor=face if face else "white", zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.4, z=1):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=z))


# ---------------------------------------------------------------------------
# Figura 1 (documento) — Estrutura do quadro de dados CAN
#
# Desenho autoral a partir da especificação ISO 11898-1 (formato-base, ID de
# 11 bits). Destaca os dois campos que sustentam o trabalho: o identificador
# (prioridade de arbitragem) e o campo de dados (payload de semântica opaca).
# ---------------------------------------------------------------------------
def fig_quadro_can():
    # (rótulo, bits, largura de desenho, cor de destaque)
    fields = [
        ("SOF", "1", 4.5, None),
        ("Identificador\n(arbitration ID)", "11", 20.0, BLUE),
        ("RTR", "1", 5.0, None),
        ("IDE\nr0", "2", 5.5, None),
        ("DLC", "4", 6.0, None),
        ("Dados\n(payload)", "0–64", 22.0, AQUA),
        ("CRC", "15", 11.0, None),
        ("Del.", "1", 5.0, None),
        ("ACK", "1", 5.0, None),
        ("Del.", "1", 5.0, None),
        ("EOF", "7", 8.0, None),
    ]
    # grupos exibidos acima: (nome, índice inicial, índice final inclusivo)
    groups = [
        ("Início", 0, 0), ("Arbitragem", 1, 2), ("Controle", 3, 4),
        ("Dados", 5, 5), ("CRC", 6, 7), ("ACK", 8, 9), ("Fim", 10, 10),
    ]

    # Sem título interno: a legenda ABNT ("Figura 1 -- ...") já o cumpre, e a
    # ressalva de escala vai no \nota{} do documento.
    #
    # A largura é próxima da \textwidth do documento (~6,3 pol) de propósito:
    # quanto menor a redução aplicada pelo \includegraphics, maior a fonte
    # efetiva no papel.
    fig = plt.figure(figsize=(7.6, 2.0))
    ax = blank_ax(fig, ylim=(25, 74))

    total = sum(f[2] for f in fields)
    x0, gap = 2.0, 0.6
    span = 96.0 - gap * (len(fields) - 1)
    scale = span / total

    y, h = 40.0, 20.0
    xs = []
    for label, bits, w, accent in fields:
        wd = w * scale
        xs.append((x0, wd))
        strong = accent is not None
        box(ax, x0, y, wd, h,
            color=accent if strong else MUTED,
            face=(accent + "1f") if strong else PALE,
            lw=2.0 if strong else 1.0)
        ax.text(x0 + wd / 2, y + h * 0.60, label, ha="center", va="center",
                fontsize=10.5 if strong else 9.5,
                fontweight="bold" if strong else "normal",
                color=INK if strong else INK2, zorder=3)
        ax.text(x0 + wd / 2, y + h * 0.20, f"{bits} bit{'s' if bits != '1' else ''}",
                ha="center", va="center", fontsize=9, color=MUTED, zorder=3)
        x0 += wd + gap

    # Barras de grupo acima dos campos.
    for name, i, j in groups:
        a = xs[i][0]
        b = xs[j][0] + xs[j][1]
        ax.plot([a, b], [y + h + 5.0] * 2, color=MUTED, lw=1.0)
        ax.plot([a, a], [y + h + 3.0, y + h + 5.0], color=MUTED, lw=1.0)
        ax.plot([b, b], [y + h + 3.0, y + h + 5.0], color=MUTED, lw=1.0)
        ax.text((a + b) / 2, y + h + 6.5, name, ha="center", va="bottom",
                fontsize=9.5, color=INK2)

    # Chamadas para os dois campos centrais ao trabalho.
    notes = [
        (1, BLUE, "define a prioridade de arbitragem:\no ID numericamente "
                  "menor vence o barramento"),
        (5, AQUA, "semântica definida no arquivo DBC,\nproprietário e "
                  "confidencial"),
    ]
    for idx, color, txt in notes:
        cx = xs[idx][0] + xs[idx][1] / 2
        ax.plot([cx, cx], [y - 3.0, y], color=color, lw=1.2, ls=":")
        ax.text(cx, y - 4.5, txt, ha="center", va="top", fontsize=9.2,
                color=color, linespacing=1.35)

    save(fig, "fig05_quadro_can")


# ---------------------------------------------------------------------------
# Figura 2 (documento) — Pipeline metodológico das duas fases
# ---------------------------------------------------------------------------
def fig_pipeline():
    # Sem título interno: a legenda ABNT já nomeia a figura.
    fig = plt.figure(figsize=(6.8, 6.3))
    ax = blank_ax(fig, ylim=(0, 96))

    def node(x, y, w, h, title, body, color, tfs=9.6, bfs=8.2):
        """Título e corpo ancorados no centro do bloco, para que o texto nunca
        escape da caixa qualquer que seja a altura."""
        box(ax, x, y, w, h, color, face=color + "14", lw=1.6)
        cx = x + w / 2
        if body:
            ax.text(cx, y + h * 0.68, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=INK, zorder=3)
            ax.text(cx, y + h * 0.28, body, ha="center", va="center",
                    fontsize=bfs, color=INK2, linespacing=1.35, zorder=3)
        else:
            ax.text(cx, y + h * 0.5, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=INK, zorder=3)

    # --- Fontes de dados -------------------------------------------------
    node(4, 84, 42, 10, "ROAD (ORNL)",
         "log candump · 106 IDs\ngabarito por metadados", VIOLET)
    node(54, 84, 42, 10, "HCRL Car-Hacking",
         "CSV · 27 IDs\nrótulo por mensagem (R/T)", VIOLET)

    # --- Normalização ----------------------------------------------------
    node(4, 66, 92, 12, "Normalização e rotulagem",
         "esquema único em Parquet: ts · arb_id · DLC · payload · label\n"
         "segmentação em trechos contíguos (pausas > 1 s)", BLUE)
    arrow(ax, 25, 84, 25, 78.6)
    arrow(ax, 75, 84, 75, 78.6)

    # --- Features --------------------------------------------------------
    node(4, 48, 92, 12, "Extração de características por janela",
         "janela de 1 s × identificador ativo\n"
         "frequência · intervalo · entropia · dinâmica de payload", BLUE)
    arrow(ax, 50, 66, 50, 60.6)

    # --- Painéis das duas fases ------------------------------------------
    box(ax, 1, 2, 46, 40, GRID, face="#fbfbf9", lw=1.2, radius=1.6, z=0)
    box(ax, 53, 2, 46, 40, GRID, face="#fbfbf9", lw=1.2, radius=1.6, z=0)
    ax.text(24, 39.6, "FASE 1 — validação estática", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=INK2, zorder=1)
    ax.text(76, 39.6, "FASE 2 — validação em tempo real", ha="center",
            va="center", fontsize=9.8, fontweight="bold", color=INK2, zorder=1)

    # As setas param na borda superior de cada painel, sem cruzar seus títulos.
    arrow(ax, 40, 48, 32, 42.6)
    arrow(ax, 60, 48, 68, 42.6)

    # Fase 1 — validação estática
    node(4, 26.5, 40, 10, "Baseline estatístico",
         "perfil por ID: mediana + MAD\nescore z bilateral", AQUA)
    node(4, 14, 40, 10, "Modelos de aprendizado",
         "Isolation Forest · Random Forest\n"
         "validação cruzada ROAD ↔ HCRL", AQUA)
    node(4, 4, 40, 7.5, "Métricas: recall · FP_other · AUC cega", None,
         GREEN, tfs=8.8)
    arrow(ax, 24, 26.5, 24, 24.4)
    arrow(ax, 24, 14, 24, 11.9)

    # Fase 2 — validação em tempo real
    node(56, 26.5, 40, 10, "Detector híbrido persistido",
         "carregado sem retreinamento\n(perfil + modelo + limiares)", ORANGE)
    node(56, 14, 40, 10, "Barramento virtual vcan0",
         "canplayer: replay benigno\ninjetor: DoS · fuzzing · spoofing",
         ORANGE)
    node(56, 4, 40, 7.5, "IDS ao vivo → latência de detecção", None,
         GREEN, tfs=8.8)
    arrow(ax, 76, 26.5, 76, 24.4)
    arrow(ax, 76, 14, 76, 11.9)

    save(fig, "fig06_pipeline_metodologico")


def main():
    print("Gerando diagramas em figures/ ...")
    fig_quadro_can()
    fig_pipeline()
    print("Concluído.")


if __name__ == "__main__":
    main()
