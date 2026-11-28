#!/usr/bin/env python3
"""EC — Tabelas e refutações a partir de `notebooks/output/ec_final_v2.json`
(D84; `--src` aceita o ec_final.json antigo).

Imprime em Markdown (para docs/18): uma tabela por pergunta da narrativa A
(inundação/fabricação, masquerade, injeção mínima, transferência entre
veículos, supressão) e as quatro refutações obrigatórias do plano
(docs/11 §3.1, item 5). Detectores com semente: mediana [mín–máx] entre as
6 sementes.

Execução (da raiz): .venv/bin/python -I src/detection/ec_tables.py [--q 0.999]
[--src notebooks/output/ec_final_v2.json]
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "notebooks" / "output" / "ec_final_v2.json"
DETS = ["stat4_uni", "stat4_bi", "stat4_rate_cal", "rf", "hyb_maxcal_uni4",
        "hyb_maxcal_ratecal"]
# D84: detectores novos do v2 (OU nos dois orçamentos; ECDF com <)
DETS_V2 = ["stat4_uni", "stat4_rate_cal_left", "rf", "hyb_maxcal_uni4",
           "hyb_or_uni4", "hyb_or_uni4_eq"]
SHORT = {"stat4_uni": "est. uni", "stat4_bi": "est. bi",
         "stat4_rate_cal": "est. cal", "rf": "RF",
         "hyb_maxcal_uni4": "fusão uni", "hyb_maxcal_ratecal": "fusão cal",
         "stat4_rate_cal_left": "est. cal <", "hyb_or_uni4": "OU 2×",
         "hyb_or_uni4_eq": "OU ="}
VEH = ["impala", "traverse", "silverado", "subaru"]


def load(src=SRC):
    return json.loads(Path(src).read_text())["targets"]


def cell(T, tgt, det, unit, q, key, ci=False):
    """(valor central, texto) da métrica `key` no ponto q."""
    r = T.get(tgt, {}).get(det)
    if r is None or unit not in (r.get("range") or r)["units"]:
        return None, "—"
    seeded = "range" in r
    u = (r["range"] if seeded else r)["units"][unit]
    v = u["operating"][f"q{q}"].get(key)
    if v is None:
        return None, "—"
    if seeded:
        txt = (f"{v[1]:.3f}" if abs(v[2] - v[0]) < 5e-4
               else f"{v[1]:.3f} [{v[0]:.3f}–{v[2]:.3f}]")
        return v[1], txt
    txt = f"{v:.3f}"
    if ci:
        c = u["operating"][f"q{q}"].get(f"{key}_ci")
        if c:
            txt += f" ({c[0]:.3f}–{c[1]:.3f})"
    return v, txt


def oracle(T, tgt, det, unit, r):
    x = T.get(tgt, {}).get(det)
    if x is None:
        return None
    u = (x["range"] if "range" in x else x)["units"].get(unit)
    if u is None:
        return None
    e = u["fixed_recall_oracle"].get(str(r))
    if not e:
        return None
    v = e["fp_other"]
    return v[1] if isinstance(v, list) else v


def table(T, rows, q, keys=("recall", "fp_other"), dets=DETS, ci=False):
    head = "| unidade | " + " | ".join(
        f"{SHORT[d]} {k}" for d in dets for k in keys) + " |"
    lines = [head, "|" + "---|" * (1 + len(dets) * len(keys))]
    for label, tgt, unit in rows:
        cells = [cell(T, tgt, d, unit, q, k, ci)[1] for d in dets
                 for k in keys]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def road_rows(T, masq: bool):
    units = [u for u in T["road"]["stat4_uni"]["units"]
             if u.endswith("_masquerade") == masq and not u.startswith("_")]
    agg = "_masquerade" if masq else "_fabricacao"
    return ([(f"ROAD {u.replace('_masquerade', '')}", "road", u)
             for u in units] + [(f"**ROAD {agg[1:]} (média)**", "road", agg)])


def refutations(T, q) -> str:
    out = []
    # (i)/(ii): fusão × melhor componente, por unidade
    out.append(f"### Refutações (i) e (ii), q{q}\n")
    out.append("| conjunto | unidade | fusão | recall fusão | melhor "
               "componente (recall) | FP_other fusão | máx. FP_other dos "
               "componentes | veredito |")
    out.append("|---|---|---|---|---|---|---|---|")
    stats = {"hyb_maxcal_uni4": "stat4_uni",
             "hyb_maxcal_ratecal": "stat4_rate_cal"}
    for tgt in T:
        if "hyb_maxcal_uni4" not in T[tgt]:
            continue
        for unit in T[tgt]["hyb_maxcal_uni4"]["range"]["units"]:
            if unit.startswith("type:") or unit.startswith("Attack/"):
                continue
            # transferências: o estatístico é o nativo (mesmos itens e θ)
            base = {"road_from_hcrl": "road",
                    "hcrl_from_road": "hcrl"}.get(tgt, tgt)
            for fu, st in stats.items():
                rf_r, _ = cell(T, tgt, "rf", unit, q, "recall")
                st_r, _ = cell(T, base, st, unit, q, "recall")
                fu_r, fu_t = cell(T, tgt, fu, unit, q, "recall")
                rf_f, _ = cell(T, tgt, "rf", unit, q, "fp_other")
                st_f, _ = cell(T, base, st, unit, q, "fp_other")
                fu_f, fuf_t = cell(T, tgt, fu, unit, q, "fp_other")
                if None in (rf_r, st_r, fu_r):
                    continue
                best = max(rf_r, st_r)
                who = "RF" if rf_r >= st_r else SHORT[st]
                mf = max(x for x in (rf_f, st_f) if x is not None)
                d = fu_r - best
                v = ("ganha" if d > 0.01 else "perde" if d < -0.01
                     else "empata")
                if fu_f is not None and fu_f > 2 * mf + 0.002:
                    v += "; herda/soma FP"
                out.append(f"| {tgt} | {unit} | {SHORT[fu]} | {fu_t} | "
                           f"{best:.3f} ({who}) | {fuf_t} | {mf:.3f} | {v} |")
    return "\n".join(out)


def v2_sections(T, q, ctt, hcrl) -> str:
    """Seções da D84: ID desconhecido (A1), injeção 1 × 2 quadros (A2),
    OU nos dois orçamentos (A3), FPR fora do ataque com o HCRL sem repetir
    o trecho final (B9) e RF do ctt no MIRGU."""
    out = []
    main_rows = ([("ROAD fabricação", "road", "_fabricacao"),
                  ("ROAD masquerade", "road", "_masquerade")] + hcrl[-1:]
                 + [("CAN-MIRGU reais", "mirgu", "real")] + ctt)
    out.append(f"\n## V1. ID desconhecido e recall em ID conhecido (q{q}; "
               "média por captura / agregado)\n")
    out.append("| unidade | n pares | ID desconhecido | "
               + " | ".join(SHORT[d] for d in DETS_V2) + " |")
    out.append("|---|---|---|" + "---|" * len(DETS_V2))
    for lab, t, u in main_rows:
        s = T[t]["stat4_uni"]["units"][u]
        cs = []
        for d in DETS_V2:
            _, a = cell(T, t, d, u, q, "recall_known_id")
            _, b = cell(T, t, d, u, q, "recall_known_id_pooled")
            cs.append(f"{a} / {b}")
        out.append(f"| {lab} | {s['n_pos']} | {100 * s['unknown_share']:.1f} %"
                   f" | " + " | ".join(cs) + " |")
    out.append(f"\n## V2. Injeção mínima, 1 × 2 quadros (q{q}; recall)\n")
    rows = ctt + [("ROAD fabricação", "road", "_fabricacao"), hcrl[-1],
                  ("CAN-MIRGU reais", "mirgu", "real"),
                  ("HCRL → ROAD fabricação", "road_from_hcrl", "_fabricacao"),
                  ("ROAD → HCRL", "hcrl_from_road", "_all"),
                  ("ctt → CAN-MIRGU reais", "mirgu_from_ctt", "real")]
    out.append("| unidade | n 1q / 2q | " + " | ".join(
        f"{SHORT[d]} 1q | {SHORT[d]} 2q" for d in DETS_V2) + " |")
    out.append("|---|---|" + "---|" * (2 * len(DETS_V2)))
    for lab, t, u in rows:
        r = T[t]["rf"]
        s = (r["range"] if "range" in r else r)["units"][u]
        n = (f"{int(s['n_pos_min_injection_1f'][1])} / "
             f"{int(s['n_pos_min_injection_2f'][1])}")
        cs = []
        for d in DETS_V2:
            cs.append(cell(T, t, d, u, q, "recall_min_injection_1f")[1])
            cs.append(cell(T, t, d, u, q, "recall_min_injection_2f")[1])
        out.append(f"| {lab} | {n} | " + " | ".join(cs) + " |")
    out.append(f"\n## V3. Fusão × OU (q{q}; recall / FP_other / FPR fora do "
               "ataque, HCRL sem repetir o trecho final)\n")
    fus = ["rf", "hyb_maxcal_uni4", "hyb_or_uni4", "hyb_or_uni4_eq"]
    rows = main_rows + [
        ("HCRL → ROAD fabricação", "road_from_hcrl", "_fabricacao"),
        ("ROAD → HCRL", "hcrl_from_road", "_all"),
        ("ctt → CAN-MIRGU reais", "mirgu_from_ctt", "real")]
    out.append("| unidade | " + " | ".join(SHORT[d] for d in
                                            ["stat4_uni"] + fus) + " |")
    out.append("|---|" + "---|" * (1 + len(fus)))
    for lab, t, u in rows:
        cs = []
        for d in ["stat4_uni"] + fus:
            vals = [cell(T, t, d, u, q, k)[1] for k in
                    ("recall", "fp_other", "fpr_out_pooled_dedup")]
            cs.append(" / ".join(vals))
        out.append(f"| {lab} | " + " | ".join(cs) + " |")
    out.append(f"\nFPR de calibração (q{q}; semente 42 ou mediana):\n")
    out.append("| conjunto | " + " | ".join(SHORT[d] for d in fus) + " |")
    out.append("|---|" + "---|" * len(fus))
    for t in T:
        if "hyb_or_uni4" not in T[t]:
            continue
        cs = []
        for d in fus:
            e = T[t][d]
            c = (e["range"] if "range" in e else e)["calibration_fpr"][f"q{q}"]
            cs.append(f"{c[1]:.4f}" if isinstance(c, list) else f"{c:.4f}")
        out.append(f"| {t} | " + " | ".join(cs) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="0.999")
    ap.add_argument("--src", default=str(SRC))
    args = ap.parse_args()
    q = args.q
    T = load(args.src)
    v2 = "hyb_or_uni4" in T["road"]
    hcrl = [(f"HCRL {u.replace('_dataset', '')}", "hcrl", u)
            for u in T["hcrl"]["stat4_uni"]["units"] if u != "_all"]
    hcrl.append(("**HCRL (média)**", "hcrl", "_all"))
    # D84 (B8): sem os arquivos de ataque cuja base benigna é o perfil
    ctt = [(f"ctt {v} (lovo)", f"ctt_{v}",
            "_all_noleak" if "_all_noleak" in T[f"ctt_{v}"]["stat4_uni"]
            ["units"] else "_all") for v in VEH if f"ctt_{v}" in T]

    print(f"## T1. Inundação e fabricação (q{q})\n")
    print(table(T, road_rows(T, False) + hcrl, q, ci=True))
    print(f"\n## T2. Masquerade (q{q})\n")
    print(table(T, road_rows(T, True)
                + [("CAN-MIRGU masquerade", "mirgu", "masquerade"),
                   ("CAN-MIRGU ataques reais", "mirgu", "real")], q))
    print(f"\n## T3. Injeção mínima (1–2 quadros a mais por janela; "
          f"recall nesses pares, q{q})\n")
    rows = ctt + [("ROAD fabricação", "road", "_fabricacao"),
                  ("HCRL", "hcrl", "_all")]
    print(table(T, rows, q, keys=("recall_min_injection",)))
    print("\nn de pares por unidade: " + ", ".join(
        f"{lab}: {T[t]['stat4_uni']['units'][u]['n_pos_min_injection']}"
        for lab, t, u in rows))
    print(f"\n## T4. Transferência entre veículos (q{q})\n")
    tr = ctt + [("HCRL → ROAD fabricação", "road_from_hcrl", "_fabricacao"),
                ("HCRL → ROAD masquerade", "road_from_hcrl", "_masquerade"),
                ("ROAD → HCRL", "hcrl_from_road", "_all")]
    print(table(T, tr, q, ci=True))
    print("\nTipos de ataque no ctt (recall, q%s):\n" % q)
    for v in VEH:
        t = f"ctt_{v}"
        if t not in T:
            continue
        types = [u for u in T[t]["stat4_uni"]["units"]
                 if u.startswith("type:")]
        print(f"\n**{v}**\n")
        print(table(T, [(u[5:], t, u) for u in types], q, keys=("recall",)))
    print(f"\n## T5. Supressão (CAN-MIRGU, q{q})\n")
    sup = [u for u in T["mirgu"]["stat4_uni"]["units"]
           if u.startswith("Attack/Suspension")]
    print(table(T, [(u.rsplit("/", 1)[1].replace("_suspension_attack", ""),
                     "mirgu", u) for u in sup]
                + [("**média**", "mirgu", "suspension")], q))
    print("\n## T6. FP_other a recall fixo (oráculo; 0,9 / 0,99)\n")
    units = (road_rows(T, False)[-1:] + road_rows(T, True)[-1:] + hcrl[-1:]
             + ctt)
    print("| unidade | " + " | ".join(SHORT[d] for d in DETS) + " |")
    print("|---|" + "---|" * len(DETS))
    for lab, t, u in units:
        cs = []
        for d in DETS:
            a, b = oracle(T, t, d, u, 0.9), oracle(T, t, d, u, 0.99)
            cs.append("—" if a is None else
                      f"{a:.3f} / {'—' if b is None else f'{b:.3f}'}")
        print(f"| {lab} | " + " | ".join(cs) + " |")
    print("\n## T7. FPR benigna\n")
    print("| conjunto | detector | calibração (in-sample) | ROAD fora da "
          "distribuição |")
    print("|---|---|---|---|")
    for t in ["road", "hcrl", "mirgu"] + [x[1] for x in ctt]:
        for d in DETS:
            r = T[t].get(d)
            if r is None:
                continue
            e = r["range"] if "range" in r else r
            c = e["calibration_fpr"][f"q{q}"]
            o = e["benign_fpr"].get("road_ben_ood", {}).get(f"q{q}")
            f = (lambda x: "—" if x is None else
                 (f"{x[1]:.4f}" if isinstance(x, list) else f"{x:.4f}"))
            print(f"| {t} | {SHORT[d]} | {f(c)} | {f(o)} |")
    if v2:
        print(v2_sections(T, q, ctt, hcrl))
    print()
    print(refutations(T, q))


if __name__ == "__main__":
    main()
