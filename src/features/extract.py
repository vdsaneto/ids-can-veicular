#!/usr/bin/env python3
"""Etapa 02 — Extração das features comportamentais universais por janela.

Features definidas na seção 4 do CONTEXTO_PROJETO.md, calculadas por janela
tumbling (não sobreposta) de W segundos, dentro de cada segmento contíguo
(janelas nunca atravessam gaps de standby — ver docs/02, P4):

Por (janela, CAN ID) — arquivo `<captura>.parquet`:
    n_frames             — nº de mensagens do ID na janela
    freq_hz              — n_frames / W
    mean_iat, std_iat, min_iat — estatísticas do intervalo entre mensagens
                           consecutivas do mesmo ID (IAT), em segundos
    payload_entropy_bits — entropia de Shannon (base 2) da distribuição dos
                           valores de byte de todos os payloads do ID na
                           janela (0..8 bits); cf. Müter & Asaj (2011),
                           "Entropy-based anomaly detection for in-vehicle
                           networks", IEEE IV — e CAN-MIRGU (seção II-B):
                           masquerade não altera timing, exigindo features de
                           conteúdo
    n_unique_payloads, unique_payload_ratio
    n_dlc_values         — nº de DLCs distintos do ID na janela
    mean_ham_bits        — distância de Hamming média, em bits, entre
                           payloads consecutivos do mesmo ID (pares com DLC
                           igual; NaN se não há pares). Motivação (P9,
                           docs/03): ataques masquerade congelam/forçam
                           bytes do payload, reduzindo a dinâmica bit a bit
                           mesmo sem alterar timing.
    frac_changing_bytes  — fração das posições de byte do ID que mudam ao
                           menos uma vez na janela (NaN se não há pares)

Por janela (agregado do barramento) — arquivo `<captura>__bus.parquet`:
    n_frames, n_active_ids,
    id_entropy_bits      — entropia da distribuição de IDs na janela

Rótulos (APENAS para avaliação, nunca como entrada do detector — achado
Argos-Car, CONTEXTO_PROJETO.md seção 5):
    label_attack     — 1 se a janela contém >= 1 frame injetado (regra de
                       rotulagem canônica de janela, cf. Koltai et al. 2026,
                       seção 5)
    n_attack_frames  — nº de frames injetados
    label_unknown    — True se a janela contém frames com rótulo -1
                       (capturas accelerator do ROAD, P2)

O CAN ID aparece como CHAVE para a avaliação por ID (métrica central do TCC);
não é feature de entrada do detector.

Janelas parciais no fim de cada segmento são descartadas (freq_hz seria
subestimada); a contagem descartada é registrada no resumo.

Determinístico. Execução (da raiz):
    .venv/bin/python src/features/extract.py [--window 1.0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT_BASE = PROCESSED / "features"
SUMMARY_DIR = ROOT / "notebooks" / "output"


def _entropy_bits(counts_sum_clogc: np.ndarray, n: np.ndarray) -> np.ndarray:
    """H = log2(n) - (1/n) * sum(c*log2(c)), vetorizado por grupo."""
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.log2(n) - counts_sum_clogc / n
    return np.where(n > 0, h, np.nan)


_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None],
                          axis=1).sum(axis=1).astype(np.uint8)


def _payload_dynamics(d: pd.DataFrame, codes: np.ndarray, n_groups: int):
    """Hamming entre payloads consecutivos do mesmo (segmento, ID) e fração
    de posições de byte que mudam, por grupo (janela, ID). Pares com DLC
    diferente são ignorados (raros; mudança de DLC já é capturada por
    n_dlc_values)."""
    prev_payload = d.groupby(["segment", "arb_id"])["payload"].shift()
    cur = d["payload"]
    valid = prev_payload.notna() & (prev_payload.str.len() == cur.str.len())

    ham = np.full(len(d), np.nan)
    changed_acc = np.zeros(n_groups * 8, dtype=bool)
    pair_groups = np.zeros(n_groups, dtype=np.int64)
    for L in np.sort(cur[valid].str.len().unique()):
        m = (valid & (cur.str.len() == L)).to_numpy()
        nb = int(L) // 2
        # payload vazio (DLC 0, ex.: fuzzing do ctt): não há bits a comparar;
        # o par fica sem Hamming (NaN), como os pares de DLC diferente
        if not m.any() or nb == 0:
            continue
        a = np.frombuffer(bytes.fromhex("".join(cur[m])), dtype=np.uint8) \
            .reshape(-1, nb)
        b = np.frombuffer(bytes.fromhex("".join(prev_payload[m])),
                          dtype=np.uint8).reshape(-1, nb)
        xor = a ^ b
        ham[m] = _POPCOUNT[xor].sum(axis=1)
        g = codes[m]
        pos_idx = (np.repeat(g, nb) * 8
                   + np.tile(np.arange(nb), len(g)))
        np.maximum.at(changed_acc, pos_idx, (xor != 0).reshape(-1))
        np.add.at(pair_groups, g, 1)

    d = d.assign(_ham=ham)
    ham_stats = d.groupby(["segment", "win", "arb_id"], sort=True)["_ham"]
    mean_ham = ham_stats.mean().to_numpy()
    n_changed = changed_acc.reshape(n_groups, 8).sum(axis=1).astype(np.float64)
    # denominador: DLC máximo observado no grupo
    dlc_max = d.groupby(["segment", "win", "arb_id"], sort=True)["dlc"] \
        .max().to_numpy().astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(pair_groups > 0, n_changed / dlc_max, np.nan)
    return mean_ham, frac


def _payload_bytes_long(df: pd.DataFrame, group_codes: np.ndarray):
    """Converte payloads hex em arrays (frame_idx repetido por byte, valor)."""
    idx_parts, val_parts = [], []
    for d in np.sort(df["dlc"].unique()):
        m = (df["dlc"] == d).to_numpy()
        if d == 0 or not m.any():
            continue
        blob = bytes.fromhex("".join(df.loc[m, "payload"]))
        vals = np.frombuffer(blob, dtype=np.uint8)
        idx_parts.append(np.repeat(group_codes[m], int(d)))
        val_parts.append(vals)
    if not idx_parts:
        return np.array([], dtype=np.int64), np.array([], dtype=np.uint8)
    return np.concatenate(idx_parts), np.concatenate(val_parts)


def extract_capture(df: pd.DataFrame, window_s: float):
    """Extrai features por (segmento, janela, ID) e por (segmento, janela)."""
    seg_t0 = df.groupby("segment")["timestamp"].transform("min")
    win = np.floor((df["timestamp"] - seg_t0) / window_s).astype(np.int64)

    # descarta janela parcial final de cada segmento
    seg_span = df.groupby("segment")["timestamp"].transform(
        lambda s: s.max() - s.min())
    n_full = np.floor(seg_span / window_s).astype(np.int64)
    keep = win < n_full
    n_dropped = int(len(df) - keep.sum())

    d = df.loc[keep].copy()
    d["win"] = win[keep]
    if d.empty:
        return None, None, n_dropped

    # IAT por (segmento, ID), atribuído à janela do frame posterior
    d["iat"] = d.groupby(["segment", "arb_id"])["timestamp"].diff()

    keys = ["segment", "win", "arb_id"]
    codes, uniques = pd.factorize(
        pd.MultiIndex.from_frame(d[keys]), sort=True)
    n_groups = len(uniques)

    n_frames = np.bincount(codes, minlength=n_groups)

    # entropia de payload por grupo
    b_idx, b_val = _payload_bytes_long(d, codes)
    n_bytes = np.bincount(b_idx, minlength=n_groups)
    key256 = b_idx.astype(np.int64) * 256 + b_val
    cnt = np.bincount(key256, minlength=n_groups * 256)
    nz = cnt > 0
    clogc = np.zeros_like(cnt, dtype=np.float64)
    clogc[nz] = cnt[nz] * np.log2(cnt[nz])
    sum_clogc = np.bincount(np.arange(len(cnt))[nz] // 256,
                            weights=clogc[nz], minlength=n_groups)
    payload_entropy = _entropy_bits(sum_clogc, n_bytes.astype(np.float64))

    g = d.groupby(keys, sort=True)
    per_id = pd.DataFrame(index=pd.MultiIndex.from_tuples(uniques, names=keys))
    # window_start_ts determinístico: t0 do segmento + win * W
    seg_first = d.groupby("segment")["timestamp"].min()
    idx = per_id.index
    per_id["window_start_ts"] = (
        seg_first.reindex(idx.get_level_values("segment")).to_numpy()
        + idx.get_level_values("win").to_numpy() * window_s)
    per_id["n_frames"] = n_frames
    per_id["freq_hz"] = n_frames / window_s
    per_id["mean_iat"] = g["iat"].mean()
    per_id["std_iat"] = g["iat"].std()
    per_id["min_iat"] = g["iat"].min()
    per_id["payload_entropy_bits"] = payload_entropy
    per_id["n_unique_payloads"] = g["payload"].nunique()
    per_id["unique_payload_ratio"] = per_id["n_unique_payloads"] / per_id["n_frames"]
    per_id["n_dlc_values"] = g["dlc"].nunique()
    mean_ham, frac_chg = _payload_dynamics(d, codes, n_groups)
    per_id["mean_ham_bits"] = mean_ham
    per_id["frac_changing_bytes"] = frac_chg
    # rótulos por soma vetorizada (antes groupby.apply; mesmo resultado)
    lab = d["label"].to_numpy()
    is_att = pd.Series((lab == 1).astype(np.int64), index=d.index)
    is_unk = pd.Series(lab == -1, index=d.index)
    per_id["n_attack_frames"] = is_att.groupby(
        [d[k] for k in keys], sort=True).sum()
    per_id["label_attack"] = (per_id["n_attack_frames"] > 0).astype(np.int8)
    per_id["label_unknown"] = is_unk.groupby(
        [d[k] for k in keys], sort=True).any()
    per_id = per_id.reset_index()

    # agregado por janela (barramento)
    gb = d.groupby(["segment", "win"], sort=True)
    bus = pd.DataFrame(index=gb.size().index)
    bus["window_start_ts"] = (
        seg_first.reindex(bus.index.get_level_values("segment")).to_numpy()
        + bus.index.get_level_values("win").to_numpy() * window_s)
    bus["n_frames"] = gb.size()
    bus["n_active_ids"] = gb["arb_id"].nunique()
    id_g = per_id.groupby(["segment", "win"])
    nf = per_id["n_frames"].to_numpy().astype(np.float64)
    clogc_ids = pd.Series(nf * np.log2(nf), index=per_id.index)
    bus["id_entropy_bits"] = _entropy_bits(
        clogc_ids.groupby([per_id["segment"], per_id["win"]]).sum().to_numpy(),
        bus["n_frames"].to_numpy().astype(np.float64))
    bus["n_attack_frames"] = is_att.groupby(
        [d["segment"], d["win"]], sort=True).sum()
    bus["label_attack"] = (bus["n_attack_frames"] > 0).astype(np.int8)
    bus["label_unknown"] = is_unk.groupby(
        [d["segment"], d["win"]], sort=True).any()
    bus = bus.reset_index()

    return per_id, bus, n_dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=1.0,
                    help="tamanho da janela em segundos (default 1.0; "
                         "justificativa em docs/02)")
    args = ap.parse_args()
    w = args.window
    wtag = f"w{w:g}s"
    out_dir = OUT_BASE / wtag
    summary = {"window_s": w, "captures": {}}

    inputs = sorted(PROCESSED.glob("road/*/*.parquet")) + \
        sorted(PROCESSED.glob("hcrl/*.parquet"))
    for path in inputs:
        rel = path.relative_to(PROCESSED)
        df = pd.read_parquet(path)
        per_id, bus, n_dropped = extract_capture(df, w)
        dest = out_dir / rel.parent
        dest.mkdir(parents=True, exist_ok=True)
        stem = path.stem
        cap = {"n_frames_in": int(len(df)),
               "n_frames_dropped_partial_window": n_dropped}
        if per_id is not None:
            per_id.to_parquet(dest / f"{stem}.parquet", index=False)
            bus.to_parquet(dest / f"{stem}__bus.parquet", index=False)
            cap.update({
                "n_rows_per_id": int(len(per_id)),
                "n_windows": int(len(bus)),
                "n_windows_attack": int(bus["label_attack"].sum()),
                "n_id_windows_attack": int(per_id["label_attack"].sum()),
            })
        summary["captures"][str(rel)] = cap
        print(f"{rel}: {cap}")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    out_json = SUMMARY_DIR / f"features_summary_{wtag}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResumo salvo em {out_json}")


if __name__ == "__main__":
    main()
