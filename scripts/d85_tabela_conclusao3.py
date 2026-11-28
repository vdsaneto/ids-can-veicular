import json,sys
d=json.load(open('notebooks/output/ec_final_v2.json'))
T=d['targets']
DETS=['stat4_uni','rf','hyb_maxcal_uni4','hyb_or_uni4','hyb_or_uni4_eq']
AB={'stat4_uni':'stat','rf':'RF','hyb_maxcal_uni4':'misto','hyb_or_uni4':'OU(2x)','hyb_or_uni4_eq':'OU(=)'}
UNITS={'road':['_fabricacao','_masquerade'],'hcrl':['_all'],'mirgu':['real','masquerade','suspension'],
 'ctt_impala':['_all_noleak'],'ctt_traverse':['_all_noleak'],'ctt_silverado':['_all'],'ctt_subaru':['_all'],
 'road_from_hcrl':['_fabricacao','_masquerade'],'hcrl_from_road':['_all'],'mirgu_from_ctt':['real']}
def g(o,k):
    v=o.get(k); return v
def f(x): return '  -  ' if x is None else f'{x:.3f}'
q=sys.argv[1]
print(f'== {q} ==  (semente 42; [min–max] entre sementes p/ misto)')
print(f'{"alvo/unidade":32}{"det":8}{"calFPR":>8}{"fpr_out":>8}{"recall":>8}{"FP_oth":>8}{"min1f":>8}{"min2f":>8}{"maxFPo_u":>9}  faixa_recall  faixa_FPo')
for t,us in UNITS.items():
    for u in us:
        for dn in DETS:
            if dn not in T[t]: continue
            e=T[t][dn]; s=e.get('seed42',e)
            uu=s['units'].get(u)
            if uu is None: continue
            op=uu['operating'][q]
            cal=s['calibration_fpr'][q] if s.get('calibration_fpr') else None
            fo=op.get('fpr_out_pooled_dedup',op.get('fpr_out'))
            # max FP_other across non-aggregate units
            mx=max((v['operating'][q]['fp_other'] or 0) for k,v in s['units'].items() if not k.startswith('_') and not k.startswith('type:') and 'operating' in v and k in s['units'] and k not in ('real','masquerade','suspension')) if t in('road','hcrl','road_from_hcrl','hcrl_from_road') else None
            rr=''
            if 'range' in e:
                ru=e['range']['units'][u]['operating'][q]
                rr=f"  [{ru['recall'][0]:.3f}–{ru['recall'][-1]:.3f}]  [{ru['fp_other'][0]:.4f}–{ru['fp_other'][-1]:.4f}]"
            print(f'{t+"/"+u:32}{AB[dn]:8}{f(cal):>8}{f(fo):>8}{f(op["recall"]):>8}{f(op["fp_other"]):>8}{f(op.get("recall_min_injection_1f")):>8}{f(op.get("recall_min_injection_2f")):>8}{f(mx):>9}{rr}')
        print()
