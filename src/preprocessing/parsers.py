"""Parsers dos formatos brutos (ROAD e HCRL) para o esquema normalizado.

Esquema normalizado (um DataFrame por captura):
    timestamp : float64  — segundos (época do próprio dataset)
    arb_id    : uint16   — CAN ID (11 bits)
    dlc       : uint8    — nº de bytes de dado
    payload   : str      — bytes de dado em hexadecimal maiúsculo (2*dlc chars)
    label     : int8     — 0 = benigno, 1 = injetado/ataque, -1 = desconhecido

Formatos de origem (caracterizados na Etapa 01, docs/01_exploracao_datasets.md):
- ROAD: candump `(timestamp) canX ID#PAYLOAD` (Verma et al., arXiv:2012.14600).
- HCRL ataques: CSV sem cabeçalho `Timestamp, ID, DLC, DATA[0..DLC-1], Flag`,
  com nº de colunas variável em função do DLC.
- HCRL normal: `Timestamp: <ts>  ID: <id>  000  DLC: <n>  <bytes...>`.
"""

import re

import numpy as np
import pandas as pd

_ROAD_RE = re.compile(r"^\((\d+\.\d+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)$")
_HCRL_TXT_RE = re.compile(
    r"Timestamp:\s*([\d.]+)\s+ID:\s*([0-9a-fA-F]+)\s+\d+\s+DLC:\s*(\d+)\s*(.*)"
)


def parse_road_log(path) -> pd.DataFrame:
    """Parse vetorizado de um .log candump do ROAD."""
    lines = pd.read_csv(path, header=None, names=["line"], sep="\x01",
                        engine="c", dtype=str)["line"]
    parts = lines.str.extract(_ROAD_RE)
    if parts.isna().any().any():
        bad = int(parts.isna().any(axis=1).sum())
        raise ValueError(f"{path}: {bad} linha(s) fora do formato candump")
    payload = parts[2].str.upper()
    return pd.DataFrame({
        "timestamp": parts[0].astype(np.float64),
        "arb_id": parts[1].apply(int, base=16).astype(np.uint16),
        "dlc": (payload.str.len() // 2).astype(np.uint8),
        "payload": payload,
        "label": np.int8(0),
    })


def parse_hcrl_attack_csv(path) -> pd.DataFrame:
    """Parse de um CSV de ataque do HCRL (nº de colunas variável por DLC)."""
    df = pd.read_csv(path, header=None, names=list(range(12)), dtype=str,
                     engine="c")
    dlc = df[2].astype(np.uint8)
    ncols = df.notna().sum(axis=1)
    # consistência estrutural: colunas = 3 fixas + DLC bytes + 1 flag
    if not (ncols == dlc.astype(int) + 4).all():
        raise ValueError(f"{path}: linhas com nº de colunas != DLC + 4")
    flag = pd.Series(
        df.to_numpy()[np.arange(len(df)), 3 + dlc.to_numpy().astype(int)],
        index=df.index, dtype=str)
    if not flag.isin(["R", "T"]).all():
        raise ValueError(f"{path}: flag fora de {{R,T}}")
    payload = pd.Series("", index=df.index, dtype=str)
    for d in sorted(dlc.unique()):
        m = dlc == d
        if d == 0:
            continue
        cols = [df.loc[m, c] for c in range(3, 3 + int(d))]
        acc = cols[0]
        for c in cols[1:]:
            acc = acc + c
        payload.loc[m] = acc.str.upper()
    return pd.DataFrame({
        "timestamp": df[0].astype(np.float64),
        "arb_id": df[1].apply(int, base=16).astype(np.uint16),
        "dlc": dlc,
        "payload": payload,
        "label": (flag == "T").astype(np.int8),
    })


def parse_hcrl_normal_txt(path) -> pd.DataFrame:
    """Parse do normal_run_data.txt do HCRL (formato texto próprio).

    Linhas fora do formato são descartadas e contadas (a última linha do
    arquivo original está truncada — ver docs/01, seção 5).
    """
    lines = pd.read_csv(path, header=None, names=["line"], sep="\x01",
                        engine="c", dtype=str)["line"]
    parts = lines.str.extract(_HCRL_TXT_RE)
    bad = parts.isna().any(axis=1)
    parts = parts[~bad]
    dlc = parts[2].astype(np.uint8)
    payload = parts[3].str.replace(" ", "", regex=False).str.upper()
    if not (payload.str.len() == 2 * dlc.astype(int)).all():
        raise ValueError(f"{path}: payload com tamanho != 2*DLC")
    df = pd.DataFrame({
        "timestamp": parts[0].astype(np.float64),
        "arb_id": parts[1].apply(int, base=16).astype(np.uint16),
        "dlc": dlc,
        "payload": payload,
        "label": np.int8(0),
    })
    df.attrs["n_bad_lines"] = int(bad.sum())
    return df


def assign_segments(timestamps: pd.Series, gap_threshold: float) -> pd.Series:
    """Divide a captura em segmentos contíguos: novo segmento após um gap
    entre mensagens consecutivas maior que `gap_threshold` (segundos).

    Justificativa do limiar em docs/02 (análise de gaps, P4).
    """
    gaps = timestamps.diff().fillna(0.0)
    return (gaps > gap_threshold).cumsum().astype(np.int32)
