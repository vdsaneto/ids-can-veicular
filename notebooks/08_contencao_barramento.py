#!/usr/bin/env python3
"""Investigação — a contenção de barramento é a causa do FP_other alto? (3b)

Pergunta: o Capítulo 4 afirma que o falso positivo elevado entre identificadores
simultâneos (FP_other) no HCRL decorre de contenção de barramento — as injeções
de alta intensidade disputariam a arbitragem e atrasariam os quadros legítimos,
desviando frequência e intervalo de TODOS os identificadores durante a janela de
ataque. Essa explicação estava afirmada sem medição.

Hipótese a testar: se a contenção é a causa, então (a) no HCRL o intervalo entre
mensagens (IAT) dos identificadores BENIGNOS deve degradar dentro das janelas de
ataque, (b) a magnitude dessa degradação deve acompanhar a ordem do FP_other
observado por ataque, e (c) no ROAD — onde o FP_other é nulo — a degradação deve
estar ausente.

Método (determinístico, sem dependências externas): lê os logs brutos das duas
bases, reconstrói as janelas de ataque com as mesmas regras da avaliação
(src/detection/evaluate.py e src/preprocessing/road_labels.py) e compara, por
identificador benigno, a distribuição do IAT dentro e fora das janelas de
ataque. O identificador atacado é excluído — mede-se apenas o efeito colateral.

Definições espelhadas da avaliação:
    janela tumbling de W s, ancorada no primeiro timestamp da captura;
    janela de ataque = janela com >= 1 frame injetado;
    célula (janela, ID) atacada = contém >= 1 frame injetado;
    IAT = intervalo entre frames consecutivos do mesmo ID, atribuído à janela
        do frame mais recente; IATs > GAP_MAX descartados (gap de standby).

Rotulagem:
    HCRL — coluna Flag do CSV ('T' = injetado).
    ROAD — capture_metadata.json: janela [t0+interval[0], t0+interval[1]];
        fabricação = arb_id igual a injection_id e payload casando com
        injection_data_str ('X' = wildcard de nibble); fuzzing
        (injection_id == 'XXX') = payload FFFFFFFFFFFFFFFF em qualquer ID.
        Capturas masquerade são ignoradas: nelas o próprio dataset removeu os
        frames legítimos do ID alvo, alterando o timing do barramento.

Execução (da raiz):  python3 notebooks/08_contencao_barramento.py
Saída: notebooks/output/contencao_barramento.json
"""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HCRL = ROOT / "data/raw/hcrl"
ROAD = ROOT / "data/raw/road/attacks"
OUT = ROOT / "notebooks/output/contencao_barramento.json"

W = 1.0              # s — janela tumbling, igual à da avaliação principal
GAP_MAX = 1.0        # s — acima disso é gap de standby, não atraso
MIN_SAMPLES = 30     # mínimo de IATs por condição para o ID entrar na conta

HCRL_CAPTURAS = ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]
FUZZING_PAYLOAD = "FFFFFFFFFFFFFFFF"
LINHA_ROAD = re.compile(r"\(([\d.]+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)")


# --------------------------------------------------------------------------
# Leitura dos formatos brutos — devolve (timestamp, arb_id, payload, injetado)
# --------------------------------------------------------------------------

def frames_hcrl(nome):
    """HCRL: CSV `Timestamp, ID, DLC, DATA[0..DLC-1], Flag` (Flag 'T' = injetado)."""
    with open(HCRL / f"{nome}.csv", newline="") as fh:
        for row in csv.reader(fh):
            if row:
                yield float(row[0]), row[1].upper(), None, row[-1] == "T"


def casa_payload(payload, padrao):
    return len(payload) == len(padrao) and all(
        c == "X" or c == payload[i] for i, c in enumerate(padrao))


def frames_road(nome, meta):
    """ROAD: candump `(timestamp) canX ID#PAYLOAD`; rótulo via metadata."""
    inj_id = str(meta["injection_id"]).upper().replace("0X", "")
    padrao = (meta["injection_data_str"] or "").upper()
    ini, fim = meta["injection_interval"]
    fuzz = inj_id == "XXX"
    t0 = None
    with open(ROAD / f"{nome}.log") as fh:
        for linha in fh:
            m = LINHA_ROAD.match(linha)
            if not m:
                continue
            t, aid, payload = (float(m.group(1)), m.group(2).upper(),
                               m.group(3).upper())
            if t0 is None:
                t0 = t
            na_janela = t0 + ini <= t <= t0 + fim
            injetado = na_janela and (
                payload == FUZZING_PAYLOAD if fuzz
                else aid == inj_id and casa_payload(payload, padrao))
            yield t, aid, payload, injetado


# --------------------------------------------------------------------------
# Medida
# --------------------------------------------------------------------------

def mede(frames_fn, janela_ataque_extra=None):
    """Duas passagens: (1) localiza janelas/células de ataque; (2) acumula IATs
    dos identificadores benignos, separados por condição."""
    t0 = None
    janelas_atk, celulas_atk = set(), set()
    for t, aid, _, injetado in frames_fn():
        if t0 is None:
            t0 = t
        if injetado:
            win = int((t - t0) // W)
            janelas_atk.add(win)
            celulas_atk.add((win, aid))
    if janela_ataque_extra is not None:
        janelas_atk |= janela_ataque_extra(t0)

    ultimo, iats = {}, defaultdict(list)
    for t, aid, _, _ in frames_fn():
        prev = ultimo.get(aid)
        ultimo[aid] = t
        if prev is None:
            continue
        iat = t - prev
        if iat <= 0 or iat > GAP_MAX:
            continue
        win = int((t - t0) // W)
        if (win, aid) in celulas_atk:
            continue                      # célula atacada: fora da medida
        cond = "atk_win" if win in janelas_atk else "benign_win"
        iats[(aid, cond)].append(iat)
    return janelas_atk, iats


def resume(janelas_atk, iats):
    por_id, razoes = {}, []
    for aid in sorted({a for (a, _) in iats}):
        dentro = iats.get((aid, "atk_win"), [])
        fora = iats.get((aid, "benign_win"), [])
        if len(dentro) < MIN_SAMPLES or len(fora) < MIN_SAMPLES:
            continue
        md, mf = statistics.median(dentro), statistics.median(fora)
        if mf <= 0:
            continue
        p95d = statistics.quantiles(dentro, n=20)[18]
        p95f = statistics.quantiles(fora, n=20)[18]
        mead, meaf = statistics.fmean(dentro), statistics.fmean(fora)
        sdd, sdf = statistics.pstdev(dentro), statistics.pstdev(fora)
        por_id[aid] = {
            "n_iat_janela_ataque": len(dentro),
            "n_iat_janela_benigna": len(fora),
            "iat_mediano_ms_ataque": round(md * 1000, 4),
            "iat_mediano_ms_benigna": round(mf * 1000, 4),
            "iat_medio_ms_ataque": round(mead * 1000, 4),
            "iat_medio_ms_benigna": round(meaf * 1000, 4),
            "p95_ms_ataque": round(p95d * 1000, 4),
            "p95_ms_benigna": round(p95f * 1000, 4),
            "std_ms_ataque": round(sdd * 1000, 4),
            "std_ms_benigna": round(sdf * 1000, 4),
            "razao_mediana": round(md / mf, 4),
            "razao_media": round(mead / meaf, 4) if meaf > 0 else None,
            "razao_p95": round(p95d / p95f, 4) if p95f > 0 else None,
            "razao_std": round(sdd / sdf, 4) if sdf > 0 else None,
        }
        razoes.append(md / mf)

    def med(campo):
        vs = [v[campo] for v in por_id.values() if v[campo] is not None]
        return round(statistics.median(vs), 4) if vs else None

    return {
        "n_janelas_ataque": len(janelas_atk),
        "n_ids_benignos_analisados": len(por_id),
        "razao_mediana_entre_ids": round(statistics.median(razoes), 4)
        if razoes else None,
        "razao_media_entre_ids": med("razao_media"),
        "razao_p95_entre_ids": med("razao_p95"),
        "razao_std_entre_ids": med("razao_std"),
        "n_ids_com_razao_maior_que_1": sum(1 for r in razoes if r > 1.0),
        "por_id": por_id,
    }


def linha(nome, r):
    return (f"[{nome:32s}] IDs={r['n_ids_benignos_analisados']:>3}  "
            f"mediana={r['razao_mediana_entre_ids']:<7}  "
            f"média={r['razao_media_entre_ids']:<7}  "
            f"p95={r['razao_p95_entre_ids']:<8}  "
            f"desvio={r['razao_std_entre_ids']}")


def main():
    out = {"parametros": {"janela_s": W, "gap_max_s": GAP_MAX,
                          "min_amostras": MIN_SAMPLES},
           "hcrl": {}, "road": {}}

    print("== HCRL (FP_other alto) ==")
    for nome in HCRL_CAPTURAS:
        r = resume(*mede(lambda n=nome: frames_hcrl(n)))
        out["hcrl"][nome] = r
        print(linha(nome, r), flush=True)

    print("\n== ROAD, fabricação (FP_other nulo) ==")
    metas = json.loads((ROAD / "capture_metadata.json").read_text())
    alvos = sorted(n for n, m in metas.items()
                   if m.get("injection_interval") and not m.get("modified"))
    for nome in alvos:
        meta = metas[nome]
        ini, fim = meta["injection_interval"]
        # no ROAD a janela de ataque é o intervalo de injeção, mesmo nas janelas
        # em que nenhum frame injetado caiu
        extra = (lambda t0, a=ini, b=fim:
                 set(range(int(a // W), int(b // W) + 1)))
        r = resume(*mede(lambda n=nome, m=meta: frames_road(n, m), extra))
        out["road"][nome] = r
        print(linha(nome, r), flush=True)

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
