"""Testes da E5 (registro ao vivo e análise posterior)."""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from realtime.e5_analyze import persist, prev_index, run_metrics  # noqa: E402
from realtime.e5_live import ATTACK_DUR, build_schedule, forged_byte  # noqa: E402


def _log():
    # 2 IDs, 5 avaliações; o ID 2 some na avaliação 2
    rows = []
    for k in range(5):
        for aid in (1, 2):
            if aid == 2 and k == 2:
                continue
            rows.append((100.0 + 0.1 * k, aid))
    return pd.DataFrame(rows, columns=["t", "arb_id"])


def test_prev_index_e_persistencia():
    df = _log()
    prev = prev_index(df)
    # primeira avaliação não tem anterior; ID 2 na avaliação 3 também não
    i3 = df.index[(df["arb_id"] == 2) & np.isclose(df["t"], 100.3)][0]
    assert prev[i3] == -1
    i1 = df.index[(df["arb_id"] == 1) & np.isclose(df["t"], 100.1)][0]
    assert df.loc[prev[i1], "arb_id"] == 1
    exc = np.ones(len(df), bool)
    a2 = persist(prev, exc, 2)
    # ID 1: alerta a partir da 2ª avaliação; ID 2: na 1ª e na 3ª não
    assert a2[df["arb_id"] == 1].sum() == 4
    assert a2[df["arb_id"] == 2].sum() == 2
    assert persist(prev, exc, 1).all()


def test_spoof_copy_preserva_bytes_e_forca_sinal():
    bg = [(i * 0.01, 0x354, f"00{i % 7:02X}1122334455AA", {})
          for i in range(300)]
    j = forged_byte(bg, 0x354)
    assert j == 1
    att = build_schedule({"kind": "spoof_copy", "target": 0x354,
                          "rate": 10.0}, bg, 1.0, random.Random(0))
    assert len(att) == int(ATTACK_DUR * 10)
    for off, aid, pay in att:
        b = bytes.fromhex(pay)
        assert aid == 0x354 and b[j] == 0xFF and b[2:] == bytes.fromhex(
            "1122334455AA")


def test_run_metrics_latencia_e_fp_other():
    t = np.round(np.arange(0, 3, 0.1) + 10.0, 3)
    df = pd.DataFrame([(x, a) for x in t for a in (5, 6)],
                      columns=["t", "arb_id"])
    meta = {"attack_first_mono": 11.05, "attack_last_mono": 12.0,
            "injected_ids": [5], "tick_times": list(t),
            "t_play_mono": 9.0}
    alert = ((df["arb_id"] == 5) & (df["t"] >= 11.15)).to_numpy()
    r = run_metrics(meta, df, alert)
    assert r["detected"] and abs(r["latency_s"] - 0.15) < 1e-9
    assert abs(r["phase"] - 0.5) < 1e-6 and r["extra_ticks"] == 1
    assert r["fp_other_ids"] == 0 and r["bg_alerts"] == 0
