#!/usr/bin/env python3
"""Complemento do 08 — exporta a CDF empírica do IAT para a figura da contenção.

O 08_contencao_barramento.py resume a degradação do intervalo entre mensagens
(IAT) dos identificadores benignos em razões (mediana, média, p95, desvio). Esta
etapa guarda a distribuição inteira, para que a figura mostre ONDE a degradação
acontece: a mediana quase não se move, a cauda é que se desloca.

Normalização: cada identificador benigno tem período nominal próprio (10 ms,
100 ms, ...), então os IATs de todos eles só podem ser agrupados numa mesma
curva depois de divididos pela mediana daquele identificador FORA das janelas de
ataque. O eixo passa a ser "IAT em múltiplos do período normal do identificador"
e o valor 1 é, por construção, a mediana do tráfego benigno.

Reaproveita a leitura e a rotulagem do 08 — mesmas janelas, mesma exclusão do
identificador atacado, mesmo descarte de gaps.

Execução (da raiz):  python3 notebooks/08b_contencao_cdf.py
Saída: notebooks/output/contencao_cdf.json
"""

import importlib.util
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/output/contencao_cdf.json"

# Capturas da figura: o DoS (maior FP_other do HCRL) e a captura do ROAD com
# mais janelas de ataque entre as de fabricação (FP_other nulo) — a contraprova.
CAPTURA_HCRL = "DoS_dataset"
CAPTURA_ROAD = "max_speedometer_attack_3"


def _carrega_08():
    caminho = ROOT / "notebooks/08_contencao_barramento.py"
    spec = importlib.util.spec_from_file_location("contencao", caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c8 = _carrega_08()

# Grade de probabilidades: densa no corpo, muito densa na cauda — é lá que o
# efeito aparece e uma grade uniforme o esconderia.
PROBS = ([i / 200 for i in range(201)]          # 0,000 a 1,000 em passos de 0,5%
         + [0.99 + i / 1000 for i in range(10)]  # 0,990 a 0,999
         + [0.9995, 0.9999])
PROBS = sorted(set(p for p in PROBS if p < 1.0))


def cdf(amostras):
    """Grade (probabilidade, valor) da distribuição empírica."""
    xs = sorted(amostras)
    n = len(xs)
    return [[round(p, 6), round(xs[min(int(p * n), n - 1)], 6)] for p in PROBS]


def curvas(iats):
    """Agrupa os IATs normalizados dos identificadores benignos por condição."""
    dentro, fora, ids = [], [], 0
    for aid in sorted({a for (a, _) in iats}):
        d = iats.get((aid, "atk_win"), [])
        f = iats.get((aid, "benign_win"), [])
        if len(d) < c8.MIN_SAMPLES or len(f) < c8.MIN_SAMPLES:
            continue
        base = statistics.median(f)
        if base <= 0:
            continue
        ids += 1
        dentro += [x / base for x in d]
        fora += [x / base for x in f]
    return {"n_ids": ids, "n_dentro": len(dentro), "n_fora": len(fora),
            "cdf_dentro": cdf(dentro), "cdf_fora": cdf(fora)}


def main():
    print(f"HCRL {CAPTURA_HCRL} ...", flush=True)
    _, iats = c8.mede(lambda: c8.frames_hcrl(CAPTURA_HCRL))
    hcrl = curvas(iats)

    print(f"ROAD {CAPTURA_ROAD} ...", flush=True)
    metas = json.loads((c8.ROAD / "capture_metadata.json").read_text())
    meta = metas[CAPTURA_ROAD]
    ini, fim = meta["injection_interval"]
    extra = (lambda t0, a=ini, b=fim:
             set(range(int(a // c8.W), int(b // c8.W) + 1)))
    _, iats = c8.mede(lambda: c8.frames_road(CAPTURA_ROAD, meta), extra)
    road = curvas(iats)

    OUT.write_text(json.dumps(
        {"parametros": {"janela_s": c8.W, "gap_max_s": c8.GAP_MAX,
                        "min_amostras": c8.MIN_SAMPLES,
                        "normalizacao": "IAT / mediana do IAT do mesmo "
                                        "identificador fora das janelas de ataque"},
         "hcrl": {CAPTURA_HCRL: hcrl},
         "road": {CAPTURA_ROAD: road}}, indent=2))

    for nome, r in ((CAPTURA_HCRL, hcrl), (CAPTURA_ROAD, road)):
        print(f"[{nome:28s}] IDs={r['n_ids']:>3}  "
              f"IATs dentro={r['n_dentro']:>7}  fora={r['n_fora']:>7}")
    print(f"\n-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
