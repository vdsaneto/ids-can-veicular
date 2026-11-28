#!/usr/bin/env python3
"""Etapa 11 / E2 — O que perturba o tráfego benigno durante os ataques do HCRL?

O artigo atribui a FP_other do HCRL à "contenção do barramento": as injeções
disputariam a arbitragem e atrasariam os quadros legítimos. A E1 mostrou que a
FP_other vem da QUEDA de contagem dos IDs benignos (z_freq <= -2), e o parecer
(docs/11, I1) apontou que o total de quadros por janela cai no DoS e que há
silêncios longos no registro. Este script mede, nos dados brutos já
normalizados (data/processed/hcrl), o que é compatível com cada hipótese:

  H1  contenção de arbitragem: o barramento fica ocupado; quadros benignos são
      atrasados (e, se o atraso passa de um período, substituídos na caixa de
      transmissão). Prevê barramento perto de 100 % de carga, o ID injetado
      (prioridade máxima no DoS) sempre presente, atrasos visíveis nos IATs.
  H2  perda no registrador (Raspberry Pi 3 via OBD-II, Seo et al. 2018 §4.2):
      quadros transmitidos não são gravados. Prevê carga registrada baixa,
      quadros ausentes de todos os IDs ao mesmo tempo (inclusive o injetado),
      fase dos IDs periódicos preservada nos quadros que sobram.
  H3  estados de erro / bus-off: o barramento ou alguns nós param de
      transmitir. Prevê silêncio total (H3 global) ou ausência só dos IDs de
      um mesmo nó (H3 por ECU). O HCRL não registra quadros de erro.

Medidas (por captura de ataque, segmento 0; o segmento 1 é um trecho final
idêntico nas quatro capturas e é tratado à parte):
  A. estrutura: rajadas de injeção, duração, pausas; trecho final comum;
  B. taxas registradas vs nominais (0,3 / 0,5 / 1 ms, Seo et al. 2018);
  C. carga do barramento estimada com o tamanho exato de cada quadro (CAN 2.0A,
     bit stuffing calculado com o CRC-15 real), a 500 kbit/s (premissa);
  D. silêncios do registro (nenhum quadro de nenhum ID por > 10 ms);
  E. teste de fase nos IDs benignos periódicos: IAT / período, resíduo até o
     múltiplo inteiro mais próximo;
  F. coocorrência das ausências entre IDs benignos de 10 ms;
  G. ID legítimo alvo do spoofing durante a injeção;
  H. evolução dentro da rajada: taxas e carga registradas por tempo desde o
     início da rajada;
  I. cadência do registro: fração dos intervalos entre quadros consecutivos
     (qualquer ID) em 5–6 ms e 10–11,5 ms, dentro e fora das rajadas.

Execução (da raiz): .venv/bin/python notebooks/11_e2_causa_hcrl.py
Saída: notebooks/output/e2_causa_hcrl.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/hcrl"
OUT = ROOT / "notebooks/output/e2_causa_hcrl.json"

CAPTURAS = {  # nome: período nominal de injeção (s), Seo et al. (2018) §4.2
    "DoS_dataset": 0.3e-3,
    "Fuzzy_dataset": 0.5e-3,
    "gear_dataset": 1.0e-3,
    "RPM_dataset": 1.0e-3,
}
BITRATE = 500e3        # bit/s — premissa (HS-CAN do veículo; não declarada)
GAP_RAJADA = 0.5       # s — injetados separados por mais que isso: nova rajada
SILENCIO = 0.010       # s — normal: maior intervalo entre quadros = 6,5 ms
BIN = 0.010            # s — caixa para carga de pico e coocorrência
RES_LIMPO = 0.3e-3     # s — ID "periódico limpo": |resíduo| mediano fora < isso
T_MAX = 0.2            # s — períodos considerados no teste de fase
SEED = 42


# --------------------------------------------------------------------------
# Tamanho exato do quadro CAN 2.0A (SOF..EOF+IFS), com bit stuffing
# --------------------------------------------------------------------------

def _bits_unstuffed(arb_id, dlc, payload_hex):
    """Matriz (n, 98) de bits SOF..CRC e o comprimento útil de cada linha."""
    n = len(arb_id)
    L = 34 + 8 * dlc.astype(int)           # SOF+ID+RTR+IDE+r0+DLC+dados+CRC
    B = np.zeros((n, 98), dtype=np.uint8)
    for k in range(11):                    # ID, MSB primeiro (após SOF = 0)
        B[:, 1 + k] = (arb_id >> (10 - k)) & 1
    for k in range(4):                     # RTR, IDE, r0 = 0; DLC
        B[:, 15 + k] = (dlc >> (3 - k)) & 1
    data = np.zeros((n, 8), dtype=np.uint8)
    for i, p in enumerate(payload_hex):
        if p:
            data[i, :len(p) // 2] = np.frombuffer(bytes.fromhex(p), np.uint8)
    for byte in range(8):
        for k in range(8):
            B[:, 19 + 8 * byte + k] = (data[:, byte] >> (7 - k)) & 1
    # CRC-15 (polinômio 0x4599) sobre SOF..dados
    crc = np.zeros(n, dtype=np.int64)
    ncrc = L - 15
    for j in range(83):
        ativo = j < ncrc
        nxt = B[:, j].astype(np.int64) ^ ((crc >> 14) & 1)
        novo = (crc << 1) & 0x7FFF
        novo = np.where(nxt == 1, novo ^ 0x4599, novo)
        crc = np.where(ativo, novo, crc)
    for k in range(15):
        pos = ncrc + k
        B[np.arange(n), pos] = (crc >> (14 - k)) & 1
    return B, L


def frame_bits(arb_id, dlc, payload_hex):
    """Bits no fio por quadro: região com stuffing + 13 bits fixos
    (delimitador do CRC, ACK, delimitador do ACK, EOF 7, IFS 3)."""
    B, L = _bits_unstuffed(arb_id, dlc, payload_hex)
    n = len(L)
    last = np.full(n, 2, dtype=np.int8)
    run = np.zeros(n, dtype=np.int16)
    stuff = np.zeros(n, dtype=np.int16)
    for j in range(98):
        ativo = j < L
        b = B[:, j].astype(np.int8)
        run_n = np.where(b == last, run + 1, 1)
        last_n = b.copy()
        s = run_n == 5
        stuff_n = stuff + s
        last_n = np.where(s, 1 - b, last_n)    # bit de stuffing inverte
        run_n = np.where(s, 1, run_n)
        run = np.where(ativo, run_n, run)
        last = np.where(ativo, last_n, last)
        stuff = np.where(ativo, stuff_n, stuff)
    return (L + stuff + 13).astype(np.int32)


def bits_por_quadro(d):
    chave = pd.MultiIndex.from_arrays([d.arb_id.values, d.dlc.values,
                                       d.payload.values])
    codes, uniq = pd.factorize(chave)
    ids = np.array([u[0] for u in uniq], dtype=np.int64)
    dl = np.array([u[1] for u in uniq], dtype=np.int64)
    pl = [u[2] for u in uniq]
    return frame_bits(ids, dl, pl)[codes]


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def q(x, qs=(0.5, 0.9, 0.99)):
    x = np.asarray(x, float)
    return [round(float(v), 4) for v in np.quantile(x, qs)] if len(x) else None


def rajadas(t, inj):
    ti = t[inj]
    gi = np.diff(ti)
    br = np.where(gi > GAP_RAJADA)[0]
    return np.r_[ti[0], ti[br + 1]], np.r_[ti[br], ti[-1]]


def dentro(x, S, E):
    i = np.searchsorted(S, x, side="right") - 1
    return (i >= 0) & (x <= E[np.clip(i, 0, None)])


def carga_bins(t, bits, mask):
    """Carga registrada por caixa de BIN s, só nas caixas inteiramente na
    condição `mask` (avaliada por quadro; caixa vale se todos os quadros nela
    estão na condição)."""
    b = np.floor((t - t[0]) / BIN).astype(np.int64)
    soma = np.bincount(b, weights=bits)
    tot = np.bincount(b)
    ok = np.bincount(b, weights=mask.astype(float))
    sel = (tot > 0) & (ok == tot)
    return soma[sel] / (BIN * BITRATE)


# --------------------------------------------------------------------------
# Análises
# --------------------------------------------------------------------------

def silencios(t, S=None, E=None):
    g = np.diff(t)
    m = g > SILENCIO
    if S is None:
        return {"n": int(m.sum()), "max_ms": round(float(g.max()) * 1e3, 3)}
    mid = (t[:-1] + t[1:]) / 2
    na = dentro(mid, S, E)
    dur_raj = float((E - S).sum())
    return {
        "n_dentro_rajada": int((m & na).sum()),
        "n_fora_rajada": int((m & ~na).sum()),
        "tempo_dentro_s": round(float(g[m & na].sum()), 2),
        "frac_tempo_rajada_em_silencio": round(float(g[m & na].sum()) / dur_raj, 4),
        "dur_ms_dentro_q50_q90_q99": q(g[m & na] * 1e3),
        "max_ms_dentro": round(float(g[m & na].max()) * 1e3, 1) if (m & na).any() else None,
        "max_ms_fora": round(float(g[m & ~na].max()) * 1e3, 1) if (m & ~na).any() else None,
        "rajadas_com_silencio": int(len(np.unique(
            np.searchsorted(S, mid[m & na], side="right") - 1))),
    }


def teste_fase(t, ids, benigno, na, S, E):
    """Para cada ID benigno periódico: período T = mediana do IAT fora das
    rajadas; k = round(IAT/T) (quadros 'faltando' = k-1); resíduo = IAT - kT.
    IATs atribuídos à condição se os dois quadros estão nela."""
    por_id = {}
    for aid in np.unique(ids[benigno]):
        m = benigno & (ids == aid)
        tt, bb = t[m], na[m]
        if len(tt) < 200:
            continue
        g = np.diff(tt)
        ii, oo = bb[1:] & bb[:-1], ~bb[1:] & ~bb[:-1]
        if oo.sum() < 100 or ii.sum() < 30:
            continue
        T = float(np.median(g[oo]))
        if T <= 0 or T > T_MAX:
            continue
        k = np.maximum(np.round(g / T), 1)
        res = np.abs(g - k * T)
        if np.median(res[oo]) > RES_LIMPO:
            continue
        dur_raj = float((E - S).sum())
        esperado = dur_raj / T
        obs = int(bb.sum())
        por_id[f"{int(aid):03X}"] = {
            "T_ms": round(T * 1e3, 3),
            "n_iat_fora": int(oo.sum()), "n_iat_dentro": int(ii.sum()),
            "frac_k1_fora": round(float((k[oo] == 1).mean()), 4),
            "frac_k1_dentro": round(float((k[ii] == 1).mean()), 4),
            "res_ms_fora_q50_q90_q99": q(res[oo] * 1e3),
            "res_ms_dentro_q50_q90_q99": q(res[ii] * 1e3),
            "frac_res_maior_1ms_fora": round(float((res[oo] > 1e-3).mean()), 4),
            "frac_res_maior_1ms_dentro": round(float((res[ii] > 1e-3).mean()), 4),
            "quadros_esperados_rajadas": int(round(esperado)),
            "quadros_registrados_rajadas": obs,
            "frac_perdida": round(1 - obs / esperado, 4),
        }
    if not por_id:
        return {"n_ids": 0}
    col = lambda c: [v[c] for v in por_id.values()]
    return {
        "n_ids": len(por_id),
        "mediana_frac_perdida": round(float(np.median(col("frac_perdida"))), 4),
        "mediana_frac_k1_fora": round(float(np.median(col("frac_k1_fora"))), 4),
        "mediana_frac_k1_dentro": round(float(np.median(col("frac_k1_dentro"))), 4),
        "mediana_frac_res_1ms_fora": round(float(np.median(col("frac_res_maior_1ms_fora"))), 4),
        "mediana_frac_res_1ms_dentro": round(float(np.median(col("frac_res_maior_1ms_dentro"))), 4),
        "por_id": por_id,
    }


def coocorrencia(t, ids, benigno, S, E, fase):
    """IDs benignos limpos de ~10 ms: presença por caixa de 10 ms dentro das
    rajadas. Compara P(todos ausentes) com o produto das marginais e dá a
    correlação média entre pares (phi)."""
    alvo = [int(a, 16) for a, v in fase.get("por_id", {}).items()
            if 9.5 <= v["T_ms"] <= 10.5]
    if len(alvo) < 3:
        return None
    caixas = []
    for s, e in zip(S, E):
        n = int((e - s) // BIN)
        caixas.append(s + BIN * np.arange(n))
    c0 = np.concatenate(caixas)
    P = np.zeros((len(c0), len(alvo)), bool)
    for j, aid in enumerate(alvo):
        tt = t[benigno & (ids == aid)]
        i = np.searchsorted(c0, tt, side="right") - 1
        ok = (i >= 0) & (tt < c0[np.clip(i, 0, None)] + BIN)
        P[i[ok], j] = True
    A = ~P
    marg = A.mean(axis=0)
    C = np.corrcoef(A.T.astype(float))
    iu = np.triu_indices(len(alvo), 1)
    return {
        "ids": [f"{a:03X}" for a in alvo],
        "n_caixas": int(len(c0)),
        "p_ausente_por_id_mediana": round(float(np.median(marg)), 4),
        "p_todos_ausentes": round(float(A.all(axis=1).mean()), 4),
        "p_todos_ausentes_se_independentes": float(f"{np.prod(marg):.3g}"),
        "p_todos_presentes": round(float(P.all(axis=1).mean()), 4),
        "phi_medio_pares": round(float(C[iu].mean()), 4),
        "phi_min_pares": round(float(C[iu].min()), 4),
    }


FASES_RAJADA = [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1), (1, 2), (2, 3)]


def evolucao(t, inj, bits, S, E):
    i = np.searchsorted(S, t, side="right") - 1
    ok = (i >= 0) & (t <= E[np.clip(i, 0, None)])
    rel = t - S[np.clip(i, 0, None)]
    n = len(S)
    out = []
    for lo, hi in FASES_RAJADA:
        nv = int(((E - S) >= hi).sum())     # rajadas que cobrem a faixa toda
        cobre = ((E - S) >= hi)[np.clip(i, 0, None)]
        m = ok & cobre & (rel >= lo) & (rel < hi)
        dt = (hi - lo) * nv
        out.append({
            "faixa_s": [lo, hi], "n_rajadas": nv,
            "inj_por_s": round(float(inj[m].sum() / dt), 1),
            "benigno_por_s": round(float((~inj[m]).sum() / dt), 1),
            "carga_registrada": round(float(bits[m].sum() / dt / BITRATE), 4),
        })
    return out


def cadencia(t, S, E):
    g = np.diff(t)
    na = dentro((t[:-1] + t[1:]) / 2, S, E)
    f = lambda m, lo, hi: round(float(((g[m] >= lo) & (g[m] < hi)).mean()), 4)
    return {
        "frac_gaps_5_6ms_dentro": f(na, 5e-3, 6e-3),
        "frac_gaps_5_6ms_fora": f(~na, 5e-3, 6e-3),
        "frac_gaps_10_11.5ms_dentro": f(na, 10e-3, 11.5e-3),
        "frac_gaps_10_11.5ms_fora": f(~na, 10e-3, 11.5e-3),
        "frac_gaps_menor_0.5ms_dentro": f(na, 0, 0.5e-3),
        "frac_gaps_menor_0.5ms_fora": f(~na, 0, 0.5e-3),
    }


def analisa(nome, periodo_nominal, d, bits):
    t = d.timestamp.values
    ids = d.arb_id.values.astype(np.int64)
    inj = d.label.values == 1
    S, E = rajadas(t, inj)
    dur = E - S
    na = dentro(t, S, E)
    T_raj, T_fora = float(dur.sum()), float(t[-1] - t[0] - dur.sum())
    benigno = ~inj

    ti = t[inj]
    gi = np.diff(ti)
    gi_r = gi[gi <= GAP_RAJADA]
    bits_inj_med = float(bits[inj].mean())
    taxa_nom = 1 / periodo_nominal

    # carga
    carga_dentro = float(bits[na].sum() / T_raj / BITRATE)
    carga_fora = float(bits[~na].sum() / T_fora / BITRATE)
    carga_ben_fora = float(bits[~na & benigno].sum() / T_fora / BITRATE)
    demanda = carga_ben_fora + taxa_nom * bits_inj_med / BITRATE
    bins_dentro = carga_bins(t, bits, na)
    bins_fora = carga_bins(t, bits, ~na)

    fase = teste_fase(t, ids, benigno, na, S, E)
    r = {
        "estrutura": {
            "duracao_s": round(float(t[-1] - t[0]), 1),
            "n_rajadas": int(len(S)),
            "dur_rajada_s_min_q50_max": [round(float(x), 2) for x in
                                         (dur.min(), np.median(dur), dur.max())],
            "pausa_s_q50": round(float(np.median(S[1:] - E[:-1])), 2),
            "tempo_em_rajada_s": round(T_raj, 1),
        },
        "taxas": {
            "inj_nominal_por_s": round(taxa_nom, 1),
            "inj_registrada_por_s": round(float(inj.sum() / T_raj), 1),
            "frac_inj_registrada_vs_nominal": round(float(inj.sum() / T_raj / taxa_nom), 4),
            "inj_iat_ms_q01_q10_q50_q90_q99": q(gi_r * 1e3, (0.01, 0.1, 0.5, 0.9, 0.99)),
            "benigno_por_s_dentro": round(float((na & benigno).sum() / T_raj), 1),
            "benigno_por_s_fora": round(float((~na).sum() / T_fora), 1),
            "frac_benigno_dentro_vs_fora": round(
                float((na & benigno).sum() / T_raj) / float((~na).sum() / T_fora), 4),
            "total_por_s_dentro": round(float(na.sum() / T_raj), 1),
        },
        "carga": {
            "bits_quadro_injetado_medio": round(bits_inj_med, 1),
            "bits_quadro_benigno_medio": round(float(bits[benigno].mean()), 1),
            "carga_registrada_fora": round(carga_fora, 4),
            "carga_registrada_dentro": round(carga_dentro, 4),
            "demanda_estimada_dentro": round(demanda, 4),
            "carga_inj_nominal": round(taxa_nom * bits_inj_med / BITRATE, 4),
            "pico_10ms_dentro_q50_q99_max": q(bins_dentro, (0.5, 0.99, 1.0)),
            "pico_10ms_fora_q50_q99_max": q(bins_fora, (0.5, 0.99, 1.0)),
            "frac_caixas_10ms_dentro_acima_90pct": round(float((bins_dentro > 0.9).mean()), 4),
        },
        "silencios": silencios(t, S, E),
        "fase": fase,
        "coocorrencia_10ms": coocorrencia(t, ids, benigno, S, E, fase),
        "evolucao_rajada": evolucao(t, inj, bits, S, E),
        "cadencia": cadencia(t, S, E),
    }
    # perda proporcional? razão (2–3 s) / (0–50 ms) para injetado e benigno:
    # a arbitragem favorece o ID de menor valor (0x000 no DoS); uma perda que
    # atinge injetado e benigno na mesma proporção não vem da arbitragem
    ev = r["evolucao_rajada"]
    r["razao_estavel_sobre_inicial"] = {
        "injetado": round(ev[-1]["inj_por_s"] / ev[0]["inj_por_s"], 4),
        "benigno": round(ev[-1]["benigno_por_s"] / ev[0]["benigno_por_s"], 4),
    }
    # quanto da perda benigna os silêncios explicam (fração do tempo vs perda)
    if fase.get("n_ids"):
        r["silencios"]["perda_explicada_por_silencios"] = round(
            r["silencios"]["frac_tempo_rajada_em_silencio"]
            / fase["mediana_frac_perdida"], 4)

    # spoofing: o ID legítimo alvo continua transmitindo?
    alvo = np.unique(ids[inj])
    if len(alvo) == 1:
        a = int(alvo[0])
        leg = benigno & (ids == a)
        r["id_alvo"] = {
            "id": f"{a:03X}",
            "legitimo_por_s_fora": round(float((leg & ~na).sum() / T_fora), 2),
            "legitimo_por_s_dentro": round(float((leg & na).sum() / T_raj), 2),
        }
    return r


def trecho_comum(dfs):
    seg1 = {n: d[d.segment == 1].reset_index(drop=True) for n, d in dfs.items()}
    ref = next(iter(seg1.values()))
    iguais = all(
        len(s) == len(ref) and (s[["timestamp", "arb_id", "payload"]].values
                                == ref[["timestamp", "arb_id", "payload"]].values).all()
        for s in seg1.values())
    return {
        "identico_nas_4_capturas": bool(iguais),
        "n_quadros": int(len(ref)),
        "duracao_s": round(float(ref.timestamp.iloc[-1] - ref.timestamp.iloc[0]), 1),
        "n_injetados": int((ref.label == 1).sum()),
        "frac_quadros_por_captura": {n: round(len(seg1[n]) / len(d), 4)
                                     for n, d in dfs.items()},
    }


def main():
    out = {"parametros": {"bitrate": BITRATE, "gap_rajada_s": GAP_RAJADA,
                          "silencio_s": SILENCIO, "bin_s": BIN,
                          "res_limpo_s": RES_LIMPO, "t_max_s": T_MAX},
           "capturas": {}}

    # validação do cálculo de bits: quadro 0x000, DLC 8, dados zero
    ref_bits = int(frame_bits(np.array([0]), np.array([8]), ["00" * 8])[0])
    out["parametros"]["bits_quadro_0x000_zeros"] = ref_bits

    dfs = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in CAPTURAS}
    out["trecho_final_comum"] = trecho_comum(dfs)

    nrm = pd.read_parquet(PROC / "normal_run_data.parquet")
    bn = bits_por_quadro(nrm)
    tn = nrm.timestamp.values
    cb = carga_bins(tn, bn, np.ones(len(tn), bool))
    out["normal"] = {
        "por_s": round(len(tn) / float(tn[-1] - tn[0]), 1),
        "carga_registrada": round(float(bn.sum() / (tn[-1] - tn[0]) / BITRATE), 4),
        "pico_10ms_q50_q99_max": q(cb, (0.5, 0.99, 1.0)),
        "silencios": silencios(tn),
    }
    print(f"normal: {out['normal']}", flush=True)

    for nome, per in CAPTURAS.items():
        d = dfs[nome]
        d = d[d.segment == 0].reset_index(drop=True)
        r = analisa(nome, per, d, bits_por_quadro(d))
        out["capturas"][nome] = r
        print(f"\n== {nome}")
        for k in ("estrutura", "taxas", "carga", "silencios"):
            print(f"  {k}: {r[k]}")
        f = r["fase"]
        print(f"  fase: n_ids={f['n_ids']} perda={f.get('mediana_frac_perdida')} "
              f"k1 fora/dentro={f.get('mediana_frac_k1_fora')}/{f.get('mediana_frac_k1_dentro')} "
              f"res>1ms fora/dentro={f.get('mediana_frac_res_1ms_fora')}/{f.get('mediana_frac_res_1ms_dentro')}")
        print(f"  coocorrencia: {r['coocorrencia_10ms']}")
        print(f"  cadencia: {r['cadencia']}")
        print(f"  razao estavel/inicial: {r['razao_estavel_sobre_inicial']}")
        for e in r["evolucao_rajada"]:
            print(f"   {e}")
        if "id_alvo" in r:
            print(f"  id_alvo: {r['id_alvo']}", flush=True)

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
