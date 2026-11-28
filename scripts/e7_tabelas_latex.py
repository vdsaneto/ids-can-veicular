#!/usr/bin/env python3
"""E7 — tabelas de resultados do artigo, geradas dos JSONs congelados (D90 vi).

Lê `notebooks/output/ec_final_v2.json` (offline) e
`notebooks/output/e5_fase2.json` (tempo real) e grava
`resultados/tabelas_latex/*.tex` (só o `tabular`; legenda e rótulo ficam no
`artigo.tex`, que lê cada arquivo com `\\input`):

  t1_inundacao_fabricacao.tex  T1: inundação e fabricação
  t1b_id_desconhecido.tex      T1b: fração de ID desconhecido e recall em
                               ID conhecido (A1)
  t2_masquerade.tex            T2
  t3_injecao_minima.tex        T3: injeção de 1 e 2 quadros (A2)
  t4_transferencia.tex         T4
  t5_supressao.tex             T5
  t_pior_caso.tex              pior caso (docs/18 §4)
  t8_tempo_real.tex            T8

Convenções (D90): RF e fusões dão mediana [mín–máx] entre as 6 sementes
(a faixa só aparece quando mín e máx diferem na casa mostrada); estatísticos não
têm semente. q0,999. Cada linha leva um comentário `% src:` com o caminho
no JSON.

Ao final, `check()` confere valores contra a docs/18 v2 (transcritos abaixo)
e aborta se algum não bate. `--md` também regenera as tabelas Markdown do
`src/detection/ec_tables.py` e compara com `resultados/tabelas_md/ec_tabelas_v2_q0.999.md`.

Execução (da raiz): .venv/bin/python -I scripts/e7_tabelas_latex.py [--md]
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EC = ROOT / "notebooks" / "output" / "ec_final_v2.json"
E5 = ROOT / "notebooks" / "output" / "e5_fase2.json"
OUT = ROOT / "resultados" / "tabelas_latex"
Q = "0.999"
VEH = ["impala", "traverse", "silverado", "subaru"]
VNAME = {"impala": "Impala", "traverse": "Traverse",
         "silverado": "Silverado", "subaru": "Forester"}
VABBR = {"impala": "I", "traverse": "T", "silverado": "S", "subaru": "F"}
LIVE_CAL = "basic_short_0_150"
LIVE_DETS = ["rf", "stat4_uni", "hyb_maxcal_uni4", "hyb_or_uni4"]

HEAD = ("% Gerado por scripts/e7_tabelas_latex.py a partir de "
        "{src}. Não editar.\n"
        "\\providecommand{{\\fx}}[3]{{\\begin{{tabular}}[t]{{@{{}}c@{{}}}}"
        "#1\\\\[-3pt]{{\\tiny[#2--#3]}}\\end{{tabular}}}}\n")

T = json.loads(EC.read_text())["targets"]
SVC = json.loads(EC.read_text())["svc_e4"]
# D95: o SVM saiu do artigo (corte para 40 p.); a linha da T1 fica desligada,
# com o código preservado para a versão longa (tag artigo-revista-v1).
INCLUIR_SVM = False
LIVE = json.loads(E5.read_text())["results"][LIVE_CAL]


# ---------------------------------------------------------------- acesso
def entry(tgt, det):
    r = T[tgt][det]
    return (r["range"], True) if "range" in r else (r, False)


def get(tgt, det, unit, key, q=Q):
    """[mín, mediana, máx] (com semente) ou [v, v, v] (sem semente)."""
    e, seeded = entry(tgt, det)
    v = e["units"][unit]["operating"][f"q{q}"].get(key)
    if v is None:
        return None
    return v if seeded else [v, v, v]


def src(tgt, det, unit, key, q=Q):
    e, seeded = entry(tgt, det)
    return (f"targets.{tgt}.{det}{'.range' if seeded else ''}.units."
            f"{unit}.operating.q{q}.{key}")


def unit_field(tgt, unit, key, det="stat4_uni"):
    e, seeded = entry(tgt, det)
    v = e["units"][unit][key]
    return v[1] if seeded else v


# ------------------------------------------------------------- formatação
def num(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def fmt(v, nd=3):
    """Célula LaTeX: mediana e, se houver, faixa entre sementes."""
    if v is None:
        return "---"
    lo, med, hi = v
    if num(lo, nd) == num(hi, nd):
        return num(med, nd)
    return f"\\fx{{{num(med, nd)}}}{{{num(lo, nd)}}}{{{num(hi, nd)}}}"


def fmt_sup(v, sup, nd=3):
    """Como fmt, com um sobrescrito colado à mediana."""
    lo, med, hi = v
    m = f"{num(med, nd)}$^{{\\mathrm{{{sup}}}}}$"
    if num(lo, nd) == num(hi, nd):
        return m
    return f"\\fx{{{m}}}{{{num(lo, nd)}}}{{{num(hi, nd)}}}"


def plain(v, nd=3):
    """Mediana sem faixa (para a conferência)."""
    return "---" if v is None else num(v[1], nd)


def pct(x):
    return f"{100 * x:.0f}\\,\\%"


def ctt_unit(v):
    u = T[f"ctt_{v}"]["stat4_uni"]["units"]
    return "_all_noleak" if "_all_noleak" in u else "_all"


def row(cells, comment):
    return f"{' & '.join(cells)} \\\\ % src: {comment}"


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    srcs = "ec_final_v2.json" if "tempo" not in name else "e5_fase2.json"
    if name == "t_pior_caso.tex":
        srcs = "ec_final_v2.json e e5_fase2.json"
    (OUT / name).write_text(HEAD.format(src=srcs) + body + "\n")
    print(f"gravado: {(OUT / name).relative_to(ROOT)}")


# -------------------------------------------------------------------- T1
DET_T1 = [("stat4_uni", "Estatístico unilateral"),
          ("stat4_bi", "Estatístico bilateral"),
          ("stat4_rate_cal", "Estatístico calibrado$^{a}$"),
          ("rf", "RF"),
          ("hyb_maxcal_uni4", "Fusão (RF + unilateral)")]


def svc_mean(model, test, units, key):
    """Média das variantes nos dois extremos entre sementes (E4)."""
    d = SVC[model][test]
    lo = sum(d[u][key][0] for u in units) / len(units)
    hi = sum(d[u][key][1] for u in units) / len(units)
    return lo, hi


def t1():
    L = ["\\begin{tabular}{lccccc}", "\\hline",
         " & \\multicolumn{2}{c}{ROAD fabricação} & \\texttt{coolant}$^{b}$ "
         "& \\multicolumn{2}{c}{HCRL} \\\\",
         "\\textbf{Detector} & \\textit{recall} & \\texttt{FP\\_other} & "
         "\\textit{recall} & \\textit{recall} & \\texttt{FP\\_other} \\\\",
         "\\hline"]
    for det, lab in DET_T1:
        cells = [lab,
                 fmt(get("road", det, "_fabricacao", "recall")),
                 fmt(get("road", det, "_fabricacao", "fp_other")),
                 fmt(get("road", det, "max_engine_coolant_temp", "recall")),
                 fmt(get("hcrl", det, "_all", "recall")),
                 fmt(get("hcrl", det, "_all", "fp_other"))]
        L.append(row(cells, src("road", det, "_fabricacao", "recall")
                     + " | max_engine_coolant_temp | hcrl._all"))
    if INCLUIR_SVM:
        fab = [u for u in SVC["svc_road"]["road_test"]
               if not u.endswith("_masquerade")]
        hc = list(SVC["svc_hcrl"]["hcrl_test"])
        k = f"native_q{Q}/"
        r_road = svc_mean("svc_road", "road_test", fab, k + "recall")
        f_road = svc_mean("svc_road", "road_test", fab, k + "fp_other")
        r_cool = SVC["svc_road"]["road_test"]["max_engine_coolant_temp"][k + "recall"]
        r_hcrl = svc_mean("svc_hcrl", "hcrl_test", hc, k + "recall")
        f_hcrl = svc_mean("svc_hcrl", "hcrl_test", hc, k + "fp_other")
        two = lambda p: (f"$\\approx${num(p[0], 2)}" if round(p[0], 2) ==
                         round(p[1], 2) else f"{num(p[0], 2)}--{num(p[1], 2)}")
        tre = lambda p: (num(p[0]) if round(p[0], 3) == round(p[1], 3)
                         else f"{num(p[0])}--{num(p[1])}")
        L.append(row(["SVM (E4)$^{c}$", two(r_road), tre(f_road),
                      tre(r_cool), two(r_hcrl), tre(f_hcrl)],
                     f"svc_e4.svc_road.road_test.*.{k}recall | "
                     f"svc_e4.svc_hcrl.hcrl_test.*.{k}recall"))
    L += ["\\hline", "\\end{tabular}"]
    write("t1_inundacao_fabricacao.tex", "\n".join(L))


def t1b():
    rows = [("ROAD fabricação", "road", "_fabricacao"),
            ("HCRL (4 capturas)", "hcrl", "_all"),
            ("\\quad HCRL \\textit{Fuzzy}", "hcrl", "Fuzzy_dataset"),
            ("CAN-MIRGU, injeções", "mirgu", "real")]
    rows += [(f"ctt {VNAME[v]}", f"ctt_{v}", ctt_unit(v)) for v in VEH]
    L = ["\\begin{tabular}{lrccccccc}", "\\hline",
         " & & & \\multicolumn{2}{c}{Unilateral} & \\multicolumn{2}{c}{RF} "
         "& \\multicolumn{2}{c}{Fusão} \\\\",
         "\\textbf{Unidade} & \\textbf{ID conh.} & \\textbf{ID desc.} & "
         "média & agreg. & média & agreg. & média & agreg. \\\\", "\\hline"]
    for lab, t, u in rows:
        n_pos = unit_field(t, u, "n_pos")
        n_unk = unit_field(t, u, "n_pos_unknown_id")
        cells = [lab, f"{int(n_pos - n_unk):,}".replace(",", "."),
                 pct(unit_field(t, u, "unknown_share"))]
        for det in ("stat4_uni", "rf", "hyb_maxcal_uni4"):
            cells.append(fmt(get(t, det, u, "recall_known_id")))
            cells.append(fmt(get(t, det, u, "recall_known_id_pooled")))
        L.append(row(cells, src(t, "stat4_uni", u, "recall_known_id")
                     + " (+ _pooled; units.unknown_share, n_pos, "
                     "n_pos_unknown_id)"))
    L += ["\\hline", "\\end{tabular}"]
    write("t1b_id_desconhecido.tex", "\n".join(L))


# -------------------------------------------------------------------- T2
def t2():
    var = [("correlated_signal", "\\quad \\texttt{correlated\\_signal}"),
           ("reverse_light_off", "\\quad \\texttt{reverse\\_light\\_off}"),
           ("max_speedometer", "\\quad \\texttt{max\\_speedometer}"),
           ("reverse_light_on", "\\quad \\texttt{reverse\\_light\\_on}"),
           ("max_engine_coolant_temp",
            "\\quad \\texttt{max\\_engine\\_coolant\\_temp}")]
    n_road = unit_field("road", "_masquerade", "n_captures")
    n_pairs = unit_field("road", "_masquerade", "n_pos")
    rows = [(f"ROAD, média de {n_road} capturas", "road", "_masquerade",
             "recall", "road"),
            (f"ROAD, agregado ({n_pairs} pares)", "road", "_masquerade",
             "recall_pooled", "road")]
    rows += [(lab, "road", f"{u}_masquerade", "recall", "road")
             for u, lab in var]
    rows += [("HCRL $\\to$ ROAD (RF do HCRL)", "road_from_hcrl",
              "_masquerade", "recall", "road"),
             ("CAN-MIRGU (RF do ROAD)", "mirgu", "masquerade", "recall",
              "mirgu"),
             ("CAN-MIRGU (RF do ctt)", "mirgu_from_ctt", "masquerade",
              "recall", None)]
    L = ["\\begin{tabular}{lccccc}", "\\hline",
         " & Unilateral & \\multicolumn{2}{c}{RF} & "
         "\\multicolumn{2}{c}{Fusão} \\\\",
         "\\textbf{Unidade} & \\textit{recall} & \\textit{recall} & "
         "\\texttt{FP\\_other} & \\textit{recall} & \\texttt{FP\\_other} \\\\",
         "\\hline"]
    for lab, t, u, key, st in rows:
        fp = "---" if key == "recall_pooled" else None
        cells = [lab,
                 fmt(get(st, "stat4_uni", u, key)) if st else "---",
                 fmt(get(t, "rf", u, key)),
                 fp or fmt(get(t, "rf", u, "fp_other")),
                 fmt(get(t, "hyb_maxcal_uni4", u, key)),
                 fp or fmt(get(t, "hyb_maxcal_uni4", u, "fp_other"))]
        L.append(row(cells, src(t, "rf", u, key)))
    L += ["\\hline", "\\end{tabular}"]
    write("t2_masquerade.tex", "\n".join(L))


# -------------------------------------------------------------------- T3
def t3():
    rows = [(f"ctt {VNAME[v]}", f"ctt_{v}", ctt_unit(v), True) for v in VEH]
    rows += [("HCRL", "hcrl", "_all", True),
             ("ROAD fabricação", "road", "_fabricacao", True),
             ("CAN-MIRGU, RF do ROAD", "mirgu", "real", True),
             ("CAN-MIRGU, RF do ctt", "mirgu_from_ctt", "real", False),
             ("ROAD $\\to$ HCRL", "hcrl_from_road", "_all", False)]
    dets = ["stat4_uni", "stat4_rate_cal_left", "rf", "hyb_maxcal_uni4"]
    L = ["\\begin{tabular}{lccccccccc}", "\\hline",
         " & & \\multicolumn{2}{c}{Unilateral} & "
         "\\multicolumn{2}{c}{Calibrado$^{a}$} & \\multicolumn{2}{c}{RF} & "
         "\\multicolumn{2}{c}{Fusão} \\\\",
         "\\textbf{Unidade} & $n$ (1q / 2q) & 1q & 2q & 1q & 2q & 1q & 2q & "
         "1q & 2q \\\\", "\\hline"]
    for lab, t, u, has_stat in rows:
        e, _ = entry(t, "rf")
        n1 = int(e["units"][u]["n_pos_min_injection_1f"][1])
        n2 = int(e["units"][u]["n_pos_min_injection_2f"][1])
        cells = [lab, f"{n1:,} / {n2:,}".replace(",", ".")]
        for d in dets:
            for k in ("recall_min_injection_1f", "recall_min_injection_2f"):
                cells.append(fmt(get(t, d, u, k)) if (has_stat or d in
                             ("rf", "hyb_maxcal_uni4")) else "---")
        L.append(row(cells, src(t, "rf", u, "recall_min_injection_1f")
                     + " (+ _2f; n_pos_min_injection_1f/_2f)"))
    L += ["\\hline", "\\end{tabular}"]
    write("t3_injecao_minima.tex", "\n".join(L))


# -------------------------------------------------------------------- T4
def t4():
    rows = [(f"ctt {VNAME[v]}", f"ctt_{v}", ctt_unit(v), None)
            for v in VEH]
    rows += [("HCRL $\\to$ ROAD fabricação", "road_from_hcrl",
              "_fabricacao", "road"),
             ("ROAD $\\to$ HCRL", "hcrl_from_road", "_all", "hcrl"),
             ("ctt $\\to$ CAN-MIRGU, injeções", "mirgu_from_ctt", "real",
              "mirgu")]
    L = ["\\begin{tabular}{lcccccccc}", "\\hline",
         " & \\multicolumn{2}{c}{Unilateral$^{b}$} & "
         "\\multicolumn{2}{c}{Calibrado$^{a,b}$} & \\multicolumn{2}{c}{RF} & "
         "\\multicolumn{2}{c}{Fusão} \\\\",
         "\\textbf{Unidade} & \\textit{rec.} & \\texttt{FP\\_o.} & "
         "\\textit{rec.} & \\texttt{FP\\_o.} & \\textit{rec.} & "
         "\\texttt{FP\\_o.} & \\textit{rec.} & \\texttt{FP\\_o.} \\\\",
         "\\hline"]
    for lab, t, u, native in rows:
        cells = [lab]
        for d in ("stat4_uni", "stat4_rate_cal"):
            if native is None:
                cells += [fmt(get(t, d, u, "recall")),
                          fmt(get(t, d, u, "fp_other"))]
            else:
                cells += [f"({fmt(get(native, d, u, 'recall'))})",
                          f"({fmt(get(native, d, u, 'fp_other'))})"]
        for d in ("rf", "hyb_maxcal_uni4"):
            cells += [fmt(get(t, d, u, "recall")),
                      fmt(get(t, d, u, "fp_other"))]
        L.append(row(cells, src(t, "rf", u, "recall")
                     + (f" | nativo: targets.{native}" if native else "")))
    L += ["\\hline", "\\end{tabular}"]
    write("t4_transferencia.tex", "\n".join(L))


# -------------------------------------------------------------------- T5
def t5():
    caps = [u for u in T["mirgu"]["stat4_uni"]["units"]
            if u.startswith("Attack/Suspension")]
    dets = ["stat4_uni", "stat4_bi", "rf", "hyb_maxcal_uni4"]
    L = ["\\begin{tabular}{lcccc}", "\\hline",
         "\\textbf{Captura} & Unilateral & Bilateral & RF & Fusão \\\\",
         "\\hline"]
    for u in caps:
        ident = u.rsplit("/", 1)[1].split("_")[1]
        L.append(row([f"0x{ident}"] + [fmt(get("mirgu", d, u, "recall"))
                                       for d in dets],
                     src("mirgu", "stat4_uni", u, "recall")))
    L.append("\\hline")
    L.append(row(["\\textit{Recall} médio"] +
                 [fmt(get("mirgu", d, "suspension", "recall")) for d in dets],
                 src("mirgu", "stat4_bi", "suspension", "recall")))
    L.append(row(["\\texttt{FP\\_other} médio"] +
                 [fmt(get("mirgu", d, "suspension", "fp_other"))
                  for d in dets],
                 src("mirgu", "stat4_bi", "suspension", "fp_other")))
    L += ["\\hline", "\\end{tabular}"]
    write("t5_supressao.tex", "\n".join(L))


# ------------------------------------------------------------ tempo real
def live(det, cond, k=1, q=Q):
    return LIVE[f"{det}|q{q}|k{k}"][cond]


def live_bg(det, k=1, q=Q):
    x = LIVE[f"{det}|q{q}|k{k}"]
    return sum(x[c]["bg_alerts_per_s"]["mean"] for c in x) / len(x)


def t8():
    easy = ["dos", "fuzzing", "spoof_0d0", "spoof_354"]
    L = ["\\begin{tabular}{llcccc}", "\\hline",
         "\\textbf{Condição} & \\textbf{Medida} & RF & Unilateral & Fusão & "
         "OU 2$\\times$ \\\\", "\\hline"]
    cells = ["DoS, \\textit{fuzzing}, 0x0D0, 0x354", "detectadas"]
    for d in LIVE_DETS:
        det = {live(d, c)["detected"] for c in easy}
        n = {live(d, c)["n_runs"] for c in easy}
        cells.append(f"{min(det)}/{max(n)}" if len(det) == 1
                     else f"{min(det)}--{max(det)}/{max(n)}")
    L.append(row(cells, f"results.{LIVE_CAL}.<det>|q{Q}|k1."
                 "{dos,fuzzing,spoof_0d0,spoof_354}.detected"))
    for cond, lab in [("spoof_2a3", "0x2A3 (10\\,Hz, fora do treino)"),
                      ("spoof_354_low", "0x354 + 2 quadros/s")]:
        first = True
        for med, f in [
                ("detectadas",
                 lambda x: f"{x['detected']}/{x['n_runs']}"),
                ("latência mediana (ms)",
                 lambda x: ("---" if x["latency_s"]["median"] is None else
                            f"{1000 * x['latency_s']['median']:.0f}")),
                ("sustentação",
                 lambda x: num(x["sustain"]["mean"], 2))]:
            cells = [lab if first else "", med] + [f(live(d, cond))
                                                   for d in LIVE_DETS]
            first = False
            L.append(row(cells, f"results.{LIVE_CAL}.<det>|q{Q}|k1.{cond}"))
        L.append("\\hline")
    L.append(row(["Fundo", "alertas/s$^{d}$"] +
                 [num(live_bg(d), 2) for d in LIVE_DETS],
                 f"results.{LIVE_CAL}.<det>|q{Q}|k1.*.bg_alerts_per_s.mean "
                 "(média das 6 condições)"))
    L += ["\\hline", "\\end{tabular}"]
    write("t8_tempo_real.tex", "\n".join(L))


# -------------------------------------------------------------- pior caso
WC_DETS = ["stat4_uni", "rf", "hyb_maxcal_uni4", "hyb_or_uni4",
           "hyb_or_uni4_eq"]


def worst_ctt(det, key):
    vals = [(get(f"ctt_{v}", det, ctt_unit(v), key), v) for v in VEH]
    return min(vals, key=lambda p: p[0][1])


def worst_case_values():
    """{linha: {det: (texto, valor central)}} — usado na tabela e no check."""
    W = {}
    W["coolant"] = {d: get("road", d, "max_engine_coolant_temp", "recall")
                    for d in WC_DETS}
    W["hcrl_road"] = {d: (get("road", "stat4_uni", "_fabricacao", "recall")
                          if d == "stat4_uni" else
                          get("road_from_hcrl", d, "_fabricacao", "recall"))
                      for d in WC_DETS}
    W["ctt"] = {d: worst_ctt(d, "recall") for d in WC_DETS}
    W["ctt_1q"] = {d: worst_ctt(d, "recall_min_injection_1f")
                   for d in WC_DETS}
    W["mirgu_1q"] = {d: get("mirgu", d, "real", "recall_min_injection_1f")
                     for d in WC_DETS}
    W["masq"] = {d: get("road", d, "_masquerade", "recall")
                 for d in WC_DETS}
    W["sup"] = {d: get("mirgu", d, "suspension", "recall") for d in WC_DETS}
    return W


def t_pior():
    W = worst_case_values()
    L = ["\\begin{tabular}{p{5.2cm}ccccc}", "\\hline",
         "\\textbf{Condição} & Unilateral & RF & Fusão & OU 2$\\times$ & "
         "OU = \\\\", "\\hline"]

    def plainrow(lab, key, comment, native=False):
        cells = [lab]
        for d in WC_DETS:
            v = W[key][d]
            if isinstance(v, tuple):
                cells.append(fmt_sup(v[0], VABBR[v[1]]))
            elif native and d == "stat4_uni":
                cells.append(f"({fmt(v)})")
            else:
                cells.append(fmt(v))
        L.append(row(cells, comment))

    plainrow("Fabricação fora do treino (\\texttt{coolant}, "
             f"{unit_field('road', 'max_engine_coolant_temp', 'n_pos')} "
             "pares)", "coolant",
             src("road", "rf", "max_engine_coolant_temp", "recall"))
    plainrow("Fabricação, RF de outro veículo (HCRL $\\to$ ROAD)$^{b}$",
             "hcrl_road", src("road_from_hcrl", "rf", "_fabricacao",
                              "recall"), native=True)
    plainrow("Veículo novo (ctt, pior veículo)", "ctt",
             "targets.ctt_*.<det>.units.{_all_noleak|_all}.operating.q0.999."
             "recall (mínimo entre veículos)")
    plainrow("Injeção de 1 quadro (ctt, pior veículo)", "ctt_1q",
             "targets.ctt_*.<det>.units.{_all_noleak|_all}.operating.q0.999."
             "recall_min_injection_1f (mínimo)")
    plainrow("Injeção de 1 quadro, veículo de outro conjunto (CAN-MIRGU)",
             "mirgu_1q", src("mirgu", "rf", "real",
                             "recall_min_injection_1f"))
    for cond, lab in [("spoof_2a3", "\\textit{Spoofing} de ID fora do "
                       "treino, ao vivo (detectadas)"),
                      ("spoof_354_low", "Injeção de baixa taxa, ao vivo "
                       "(detectadas; sustentação)")]:
        cells = [lab]
        for d in WC_DETS:
            key = f"{d}|q{Q}|k1"
            if key not in LIVE:
                cells.append("---")
                continue
            x = LIVE[key][cond]
            c = f"{x['detected']}/{x['n_runs']}"
            if cond == "spoof_354_low":
                c += f"; {num(x['sustain']['mean'], 2)}"
            cells.append(c)
        L.append(row(cells, f"e5_fase2.json results.{LIVE_CAL}."
                     f"<det>|q{Q}|k1.{cond}"))
    plainrow("Masquerade (ROAD, RF do próprio veículo)", "masq",
             src("road", "rf", "_masquerade", "recall"))
    plainrow("Supressão (CAN-MIRGU)", "sup",
             src("mirgu", "rf", "suspension", "recall"))
    L += ["\\hline", "\\end{tabular}"]
    write("t_pior_caso.tex", "\n".join(L))


# -------------------------------------------------------------- conferência
# Valores da docs/18 v2 (§3 e §4), transcritos. (tgt, det, unit, key, valor)
# --------------------------------------------- apêndice (D90 v; sessão 3)
# Tabelas completas por variante (ROAD), por captura (HCRL, CAN-MIRGU) e
# por tipo de ataque (ctt). Recall em q0,999; mesmas convenções do corpo.
AP_DETS = ["stat4_uni", "stat4_bi", "rf", "hyb_maxcal_uni4", "hyb_or_uni4",
           "hyb_or_uni4_eq"]
AP_HEAD = ("Unilateral & Bilateral & RF & Fusão & OU 2$\\times$ & OU = ")


def intn(x):
    return f"{int(x):,}".replace(",", ".")


def ap_cells(tgt, unit, stat_tgt=None):
    """n, ID desc., recall dos AP_DETS e FP_other da fusão."""
    st = stat_tgt or tgt
    cells = [intn(unit_field(st, unit, "n_pos")),
             pct(unit_field(st, unit, "unknown_share"))]
    for d in AP_DETS:
        t = st if d.startswith("stat4") else tgt
        cells.append(fmt(get(t, d, unit, "recall")) if d in T[t] else "---")
    cells.append(fmt(get(tgt, "hyb_maxcal_uni4", unit, "fp_other")))
    return cells


def ap_road():
    fab = ["correlated_signal", "max_speedometer", "reverse_light_off",
           "reverse_light_on", "max_engine_coolant_temp", "fuzzing"]
    tt = lambda u: "\\quad \\texttt{" + u.replace("_", "\\_") + "}"
    L = ["\\begin{tabular}{lrrcccccccc}", "\\hline",
         " & & & \\multicolumn{6}{c}{\\textit{recall}} & "
         "\\texttt{FP\\_other} & \\textit{recall} \\\\",
         "\\textbf{Variante} & \\textbf{n} & \\textbf{ID desc.} & "
         + AP_HEAD + " & Fusão & RF do HCRL \\\\", "\\hline",
         "\\multicolumn{11}{l}{\\textit{Fabricação}} \\\\"]
    groups = [("_fabricacao", "média das capturas", fab),
              ("_masquerade", "média das capturas",
               [u + "_masquerade" for u in fab[:5]])]
    for i, (agg, lab, units) in enumerate(groups):
        if i:
            L.append("\\multicolumn{11}{l}{\\textit{Masquerade}} \\\\")
        for u in units + [agg]:
            name = (tt(u.replace("_masquerade", "")) if u != agg
                    else f"\\quad {lab}")
            cells = [name] + ap_cells("road", u)
            cells.append(fmt(get("road_from_hcrl", "rf", u, "recall")))
            L.append(row(cells, src("road", "rf", u, "recall")
                         + " (+ stat4_*, hyb_*; road_from_hcrl.rf)"))
    L += ["\\hline", "\\end{tabular}"]
    write("ap_road_variantes.tex", "\n".join(L))


def ap_hcrl():
    caps = [("DoS_dataset", "DoS"), ("Fuzzy_dataset", "\\textit{Fuzzy}"),
            ("gear_dataset", "\\textit{Spoofing} (marcha)"),
            ("RPM_dataset", "\\textit{Spoofing} (RPM)"),
            ("_all", "Média das 4 capturas")]
    L = ["\\begin{tabular}{lrrcccccccc}", "\\hline",
         " & & & \\multicolumn{2}{c}{Unilateral} & "
         "\\multicolumn{2}{c}{Bilateral} & \\multicolumn{2}{c}{RF} & "
         "\\multicolumn{2}{c}{Fusão} \\\\",
         "\\textbf{Captura} & \\textbf{n} & \\textbf{ID desc.} & "
         "\\textit{rec.} & FP\\_o. & \\textit{rec.} & FP\\_o. & "
         "\\textit{rec.} & FP\\_o. & \\textit{rec.} & FP\\_o. \\\\",
         "\\hline"]
    for u, lab in caps:
        cells = [lab, intn(unit_field("hcrl", u, "n_pos")),
                 pct(unit_field("hcrl", u, "unknown_share"))]
        for d in ("stat4_uni", "stat4_bi", "rf", "hyb_maxcal_uni4"):
            cells += [fmt(get("hcrl", d, u, "recall")),
                      fmt(get("hcrl", d, u, "fp_other"))]
        L.append(row(cells, src("hcrl", "stat4_bi", u, "fp_other")
                     + " (+ recall; stat4_uni, rf, hyb_maxcal_uni4)"))
    L += ["\\hline", "\\end{tabular}"]
    write("ap_hcrl_capturas.tex", "\n".join(L))


def ap_mirgu():
    units = [("real", "Injeções"), ("masquerade", "Masquerade"),
             ("suspension", "Supressão (média de 5)")]
    L = ["\\begin{tabular}{lrrcccccc}", "\\hline",
         " & & & & & \\multicolumn{2}{c}{RF do ROAD} & "
         "\\multicolumn{2}{c}{RF do ctt} \\\\",
         "\\textbf{Unidade} & \\textbf{n} & \\textbf{ID desc.} & "
         "Unilateral & Bilateral & RF & Fusão & RF & Fusão \\\\", "\\hline"]
    for u, lab in units:
        cells = [lab, intn(unit_field("mirgu", u, "n_pos")),
                 pct(unit_field("mirgu", u, "unknown_share")),
                 fmt(get("mirgu", "stat4_uni", u, "recall")),
                 fmt(get("mirgu", "stat4_bi", u, "recall"))]
        for t in ("mirgu", "mirgu_from_ctt"):
            cells += [fmt(get(t, "rf", u, "recall")),
                      fmt(get(t, "hyb_maxcal_uni4", u, "recall"))]
        L.append(row(cells, src("mirgu", "rf", u, "recall")
                     + " (+ stat4_*, hyb_maxcal_uni4; mirgu_from_ctt)"))
    L += ["\\hline", "\\end{tabular}"]
    write("ap_mirgu.tex", "\n".join(L))


CTT_TYPES = ["DoS", "fuzzing", "systematic", "interval", "double", "triple",
             "force-neutral", "rpm", "speed", "standstill", "rpm-accessory",
             "speed-accessory"]


def leak_types(v):
    """Tipos com algum arquivo cuja base benigna é o perfil (B8)."""
    leak = T[f"ctt_{v}"]["_leak_files"]
    files = T[f"ctt_{v}"]["_files"].values()
    out = set()
    for ty in CTT_TYPES:
        fs = [f for f in files if f.rsplit("-", 1)[0] == ty]
        if any(f in leak for f in fs):
            out.add(ty)
    return out


def ap_ctt(vehicles, name):
    L = ["\\begin{tabular}{lrrccccccc}", "\\hline",
         " & & & \\multicolumn{6}{c}{\\textit{recall}} & "
         "\\texttt{FP\\_other} \\\\",
         "\\textbf{Tipo} & \\textbf{n} & \\textbf{ID desc.} & " + AP_HEAD
         + " & Fusão \\\\", "\\hline"]
    for v in vehicles:
        t = f"ctt_{v}"
        L.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{VNAME[v]}}}}} \\\\")
        lk = leak_types(v)
        for ty in CTT_TYPES:
            u = f"type:{ty}"
            if u not in T[t]["stat4_uni"]["units"]:
                continue
            lab = "\\quad \\textit{" + ty + "}" + ("$^{\\dagger}$"
                                                    if ty in lk else "")
            L.append(row([lab] + ap_cells(t, u), src(t, "rf", u, "recall")
                         + " (+ stat4_*, hyb_*)"))
        u = ctt_unit(v)
        L.append(row(["\\quad média dos arquivos"] + ap_cells(t, u),
                     src(t, "rf", u, "recall") + " (+ stat4_*, hyb_*)"))
    L += ["\\hline", "\\end{tabular}"]
    write(name, "\n".join(L))


def apendice():
    ap_road()
    ap_hcrl()
    ap_mirgu()
    ap_ctt(VEH[:2], "ap_ctt_1.tex")
    ap_ctt(VEH[2:], "ap_ctt_2.tex")


EXPECTED = [
    # T1
    ("road", "stat4_uni", "_fabricacao", "recall", "0,966"),
    ("road", "stat4_uni", "_fabricacao", "fp_other", "0,002"),
    ("road", "stat4_bi", "_fabricacao", "recall", "0,875"),
    ("road", "stat4_rate_cal", "_fabricacao", "recall", "0,905"),
    ("road", "rf", "_fabricacao", "recall", "0,909"),
    ("road", "hyb_maxcal_uni4", "_fabricacao", "recall", "0,970"),
    ("road", "stat4_uni", "max_engine_coolant_temp", "recall", "0,667"),
    ("road", "rf", "max_engine_coolant_temp", "recall", "0,000"),
    ("road", "rf", "max_engine_coolant_temp", "fp_other", "0,005"),
    ("hcrl", "stat4_uni", "_all", "recall", "0,996"),
    ("hcrl", "stat4_bi", "_all", "fp_other", "0,818"),
    ("hcrl", "stat4_bi", "DoS_dataset", "fp_other", "0,893"),
    ("hcrl", "stat4_bi", "Fuzzy_dataset", "fp_other", "0,896"),
    ("hcrl", "stat4_bi", "gear_dataset", "fp_other", "0,776"),
    ("hcrl", "stat4_bi", "RPM_dataset", "fp_other", "0,707"),
    ("hcrl", "stat4_rate_cal", "_all", "fp_other", "0,052"),
    ("hcrl", "rf", "_all", "fp_other", "0,004"),
    ("hcrl", "hyb_maxcal_uni4", "_all", "fp_other", "0,005"),
    # T1b
    ("road", "stat4_uni", "_fabricacao", "recall_known_id", "0,867"),
    ("road", "stat4_uni", "_fabricacao", "recall_known_id_pooled", "0,942"),
    ("road", "rf", "_fabricacao", "recall_known_id", "0,900"),
    ("road", "hyb_maxcal_uni4", "_fabricacao", "recall_known_id_pooled",
     "0,992"),
    ("hcrl", "stat4_uni", "_all", "recall_known_id", "0,726"),
    ("hcrl", "stat4_uni", "_all", "recall_known_id_pooled", "0,465"),
    ("hcrl", "stat4_uni", "Fuzzy_dataset", "recall_known_id", "0,184"),
    ("hcrl", "rf", "Fuzzy_dataset", "recall_known_id", "0,998"),
    ("mirgu", "stat4_uni", "real", "recall_known_id", "0,770"),
    ("mirgu", "hyb_maxcal_uni4", "real", "recall_known_id_pooled", "0,857"),
    ("ctt_traverse", "stat4_uni", "_all_noleak", "recall_known_id_pooled",
     "0,227"),
    ("ctt_silverado", "hyb_maxcal_uni4", "_all_noleak", "recall_known_id",
     "0,957"),
    ("ctt_subaru", "rf", "_all_noleak", "recall_known_id_pooled", "0,947"),
    # T2
    ("road", "rf", "_masquerade", "recall", "0,355"),
    ("road", "hyb_maxcal_uni4", "_masquerade", "recall", "0,327"),
    ("road", "rf", "_masquerade", "recall_pooled", "0,288"),
    ("road", "hyb_maxcal_uni4", "_masquerade", "recall_pooled", "0,251"),
    ("road", "rf", "correlated_signal_masquerade", "recall", "1,000"),
    ("road", "rf", "reverse_light_off_masquerade", "recall", "0,460"),
    ("road", "hyb_maxcal_uni4", "reverse_light_off_masquerade", "recall",
     "0,338"),
    ("road", "rf", "max_speedometer_masquerade", "recall", "0,088"),
    ("road", "rf", "reverse_light_on_masquerade", "recall", "0,076"),
    ("road_from_hcrl", "rf", "_masquerade", "recall", "0,013"),
    ("road_from_hcrl", "hyb_maxcal_uni4", "_masquerade", "recall", "0,009"),
    ("mirgu", "rf", "masquerade", "recall", "0,003"),
    ("mirgu_from_ctt", "rf", "masquerade", "recall", "0,000"),
    # T3
    ("ctt_impala", "stat4_uni", "_all_noleak", "recall_min_injection_1f",
     "0,127"),
    ("ctt_traverse", "stat4_uni", "_all_noleak", "recall_min_injection_2f",
     "0,161"),
    ("ctt_traverse", "stat4_rate_cal_left", "_all_noleak",
     "recall_min_injection_1f", "0,939"),
    ("ctt_traverse", "rf", "_all_noleak", "recall_min_injection_1f",
     "0,982"),
    ("ctt_traverse", "hyb_maxcal_uni4", "_all_noleak",
     "recall_min_injection_1f", "0,985"),
    ("ctt_silverado", "rf", "_all_noleak", "recall_min_injection_1f",
     "0,973"),
    ("ctt_silverado", "hyb_maxcal_uni4", "_all_noleak",
     "recall_min_injection_1f", "0,947"),
    ("ctt_subaru", "stat4_uni", "_all_noleak", "recall_min_injection_1f",
     "0,005"),
    ("ctt_subaru", "rf", "_all_noleak", "recall_min_injection_1f", "0,995"),
    ("hcrl", "stat4_uni", "_all", "recall_min_injection_1f", "0,683"),
    ("road", "rf", "_fabricacao", "recall_min_injection_1f", "0,923"),
    ("mirgu", "stat4_rate_cal_left", "real", "recall_min_injection_1f",
     "0,603"),
    ("mirgu", "rf", "real", "recall_min_injection_1f", "0,457"),
    ("mirgu", "rf", "real", "recall_min_injection_2f", "0,883"),
    ("mirgu_from_ctt", "rf", "real", "recall_min_injection_1f", "0,185"),
    ("mirgu_from_ctt", "hyb_maxcal_uni4", "real", "recall_min_injection_1f",
     "0,171"),
    ("hcrl_from_road", "rf", "_all", "recall_min_injection_1f", "0,754"),
    ("hcrl_from_road", "hyb_maxcal_uni4", "_all", "recall_min_injection_1f",
     "0,968"),
    # T4
    ("ctt_traverse", "stat4_uni", "_all_noleak", "recall", "0,766"),
    ("ctt_traverse", "stat4_rate_cal", "_all_noleak", "recall", "0,999"),
    ("ctt_silverado", "stat4_uni", "_all_noleak", "recall", "0,912"),
    ("ctt_silverado", "rf", "_all_noleak", "recall", "0,992"),
    ("ctt_silverado", "hyb_maxcal_uni4", "_all_noleak", "recall", "0,961"),
    ("ctt_subaru", "stat4_uni", "_all_noleak", "recall", "0,988"),
    ("road_from_hcrl", "rf", "_fabricacao", "recall", "0,832"),
    ("road_from_hcrl", "hyb_maxcal_uni4", "_fabricacao", "recall", "0,970"),
    ("hcrl_from_road", "rf", "_all", "recall", "0,996"),
    ("mirgu_from_ctt", "rf", "real", "recall", "0,887"),
    ("mirgu_from_ctt", "hyb_maxcal_uni4", "real", "recall", "0,885"),
    ("mirgu", "stat4_uni", "real", "recall", "0,831"),
    ("mirgu", "stat4_rate_cal", "real", "recall", "0,922"),
    # T5
    ("mirgu", "stat4_uni", "suspension", "recall", "0,000"),
    ("mirgu", "stat4_bi", "suspension", "recall", "0,800"),
    ("mirgu", "rf", "suspension", "fp_other", "0,001"),
    # pior caso: OU
    ("road", "hyb_or_uni4", "_masquerade", "recall", "0,355"),
    ("road", "hyb_or_uni4_eq", "_masquerade", "recall", "0,311"),
    ("ctt_silverado", "hyb_or_uni4", "_all_noleak", "recall", "0,992"),
    ("ctt_silverado", "hyb_or_uni4_eq", "_all_noleak", "recall", "0,947"),
    ("ctt_silverado", "hyb_or_uni4_eq", "_all_noleak",
     "recall_min_injection_1f", "0,937"),
    ("mirgu", "hyb_or_uni4_eq", "real", "recall_min_injection_1f", "0,436"),
]
# (linha da tabela de pior caso, detector, valor, veículo esperado)
EXPECTED_WC = [
    ("ctt", "stat4_uni", "0,766", "traverse"),
    ("ctt", "rf", "0,992", "silverado"),
    ("ctt", "hyb_maxcal_uni4", "0,961", "silverado"),
    ("ctt_1q", "stat4_uni", "0,005", "subaru"),
    ("ctt_1q", "rf", "0,973", "silverado"),
    ("ctt_1q", "hyb_maxcal_uni4", "0,947", "silverado"),
    ("coolant", "hyb_maxcal_uni4", "0,667", None),
    ("hcrl_road", "hyb_or_uni4_eq", "0,970", None),
    ("mirgu_1q", "hyb_maxcal_uni4", "0,457", None),
]
# tempo real: (det, condição, detectadas, sustentação 2 casas)
EXPECTED_LIVE = [
    ("rf", "spoof_2a3", 4, "0,01"), ("stat4_uni", "spoof_2a3", 10, "1,00"),
    ("hyb_maxcal_uni4", "spoof_2a3", 10, "1,00"),
    ("rf", "spoof_354_low", 10, "0,83"),
    ("stat4_uni", "spoof_354_low", 3, "0,03"),
    ("hyb_maxcal_uni4", "spoof_354_low", 10, "0,34"),
    ("hyb_or_uni4", "spoof_354_low", 10, "0,84"),
]
EXPECTED_BG = {"rf": "0,37", "stat4_uni": "0,51", "hyb_maxcal_uni4": "0,67",
               "hyb_or_uni4": "0,85"}


def refutation_counts(q):
    """docs/18 §4 (i): fusão uni4 × melhor entre RF e stat4_uni (o nativo
    nas transferências), por unidade disjunta; diferença > 0,01."""
    def rec(t, d, u):
        return get(t, d, u, "recall", q)[1]
    road = [u for u in T["road"]["stat4_uni"]["units"] if not u.startswith("_")]
    hc = [u for u in T["hcrl"]["stat4_uni"]["units"] if u != "_all"]
    mg = ("real", "masquerade")
    nat = ([("road", u, "road") for u in road]
           + [("hcrl", u, "hcrl") for u in hc]
           + [("mirgu", u, "mirgu") for u in mg]
           + [(f"ctt_{v}", ctt_unit(v), f"ctt_{v}") for v in VEH])
    tr = ([("road_from_hcrl", u, "road") for u in road]
          + [("hcrl_from_road", u, "hcrl") for u in hc]
          + [("mirgu_from_ctt", u, "mirgu") for u in mg])
    out = {}
    for name, L in (("nativas", nat), ("transferências", tr)):
        c = {"n": len(L), "ganha": 0, "perde": 0, "empata": 0, "trivial": 0}
        for t, u, b in L:
            f, r, st = (rec(t, "hyb_maxcal_uni4", u), rec(t, "rf", u),
                        rec(b, "stat4_uni", u))
            d = f - max(r, st)
            k = "ganha" if d > 0.01 else "perde" if d < -0.01 else "empata"
            c[k] += 1
            if k == "empata" and (all(x == 0 for x in (f, r, st))
                                  or all(x >= 0.99 for x in (f, r, st))):
                c["trivial"] += 1
        out[name] = c
    return out


# docs/18 §4 (i): (unidades, ganha, perde, empata, empates triviais)
EXPECTED_REFUT = {("0.999", "nativas"): (21, 1, 4, 16, 9),
                  ("0.999", "transferências"): (17, 0, 1, 16, 9),
                  ("0.99", "nativas"): (21, 1, 1, 19, 8),
                  ("0.99", "transferências"): (17, 0, 0, 17, 8)}


def check() -> int:
    bad = []
    for (q, name), exp in EXPECTED_REFUT.items():
        c = refutation_counts(q)[name]
        got = (c["n"], c["ganha"], c["perde"], c["empata"], c["trivial"])
        if got != exp:
            bad.append(f"refutação (i) q{q} {name}: {got} != {exp}")
    for t, d, u, k, exp in EXPECTED:
        if t.startswith("ctt_") and u == "_all_noleak":
            u = ctt_unit(t[4:])   # Silverado e Subaru não têm arquivo filtrado
        got = plain(get(t, d, u, k))
        if got != exp:
            bad.append(f"{t}.{d}.{u}.{k}: {got} != {exp}")
    W = worst_case_values()
    for line, d, exp, veh in EXPECTED_WC:
        v = W[line][d]
        got, gv = (plain(v[0]), v[1]) if isinstance(v, tuple) else (plain(v),
                                                                     None)
        if got != exp or gv != veh:
            bad.append(f"pior caso {line}.{d}: {got} ({gv}) != {exp} ({veh})")
    for d, c, n, s in EXPECTED_LIVE:
        x = live(d, c)
        if x["detected"] != n or num(x["sustain"]["mean"], 2) != s:
            bad.append(f"ao vivo {d}.{c}: {x['detected']}; "
                       f"{num(x['sustain']['mean'], 2)} != {n}; {s}")
    for d, s in EXPECTED_BG.items():
        if num(live_bg(d), 2) != s:
            bad.append(f"fundo {d}: {num(live_bg(d), 2)} != {s}")
    # ID desconhecido (docs/18 T1b, em %)
    for t, u, p in [("road", "_fabricacao", 54), ("hcrl", "_all", 98),
                    ("hcrl", "Fuzzy_dataset", 99), ("mirgu", "real", 73),
                    ("ctt_impala", "_all_noleak", 89),
                    ("ctt_traverse", "_all_noleak", 96),
                    ("ctt_silverado", "_all_noleak", 93),
                    ("ctt_subaru", "_all_noleak", 95)]:
        if t.startswith("ctt_"):
            u = ctt_unit(t[4:])
        got = round(100 * unit_field(t, u, "unknown_share"))
        if got != p:
            bad.append(f"ID desconhecido {t}.{u}: {got} != {p}")
    n_fz = (unit_field("hcrl", "Fuzzy_dataset", "n_pos")
            - unit_field("hcrl", "Fuzzy_dataset", "n_pos_unknown_id"))
    if n_fz != 1885:
        bad.append(f"Fuzzy ID conhecido: {n_fz} != 1885")
    n_chk = (len(EXPECTED) + len(EXPECTED_WC) + len(EXPECTED_LIVE)
             + len(EXPECTED_BG) + 9 + len(EXPECTED_REFUT))
    if bad:
        print("CONFERÊNCIA FALHOU:\n  " + "\n  ".join(bad))
        return 1
    print(f"conferência com a docs/18 v2: {n_chk} valores batem")
    return 0


def check_md() -> int:
    """Regenera as tabelas do ec_tables.py e compara com o .md versionado."""
    sys.path.insert(0, str(ROOT / "src" / "detection"))
    import ec_tables  # noqa: E402
    buf = io.StringIO()
    argv = sys.argv
    sys.argv = ["ec_tables.py", "--q", Q, "--src", str(EC)]
    with contextlib.redirect_stdout(buf):
        ec_tables.main()
    sys.argv = argv
    md = (ROOT / "resultados" / "tabelas_md" / f"ec_tabelas_v2_q{Q}.md").read_text()
    if buf.getvalue().strip() == md.strip():
        print(f"resultados/tabelas_md/ec_tabelas_v2_q{Q}.md idêntico ao gerado do JSON")
        return 0
    print(f"resultados/tabelas_md/ec_tabelas_v2_q{Q}.md DIFERE do gerado do JSON")
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true",
                    help="compara também com resultados/tabelas_md/ec_tabelas_v2_q0.999.md")
    a = ap.parse_args()
    for f in (t1, t1b, t2, t3, t4, t5, t_pior, t8, apendice):
        f()
    rc = check()
    if a.md:
        rc |= check_md()
    sys.exit(rc)


if __name__ == "__main__":
    main()
