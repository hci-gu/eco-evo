"""298.1 reopened (2026-12-04): library copies for a gadoid-eye Ke variant under the 348 rule.
From the vision chain's final.json at the variant Ke ("Mörkersyn i synparen"/scripts/run_chain_ke.sh) and the 348
chain library (rule348/chain_lib.yaml, = the chain at Ke 0.002 x the measured-a factors 296/299):
  CHAIN_OUT: chain_lib with each chain pair's max_intake_rate = final a x the same measured-a factor the chain library
             carries for that predator (chain_lib a / final_0.002 a; 0.154 whiting and WC, 0.36 planktivores, else 1),
             and dark_ratio / depth_access_table / stage_access from final;
  BASE_OUT:  the live library with the same shape keys (a is rewritten by calibrate_rule348.py afterwards).
Usage: make_ke_variant.py FINAL_VARIANT FINAL_0.002 CHAIN_LIB LIVE_LIB CHAIN_OUT BASE_OUT"""
import json, sys, yaml
FV, F0, CHL, LIVE, CO, BO = sys.argv[1:7]
fv = json.load(open(FV))['final']; f0 = json.load(open(F0))['final']
SHAPE = ('dark_ratio', 'depth_access_table', 'stage_access')
for src, out, set_a in ((CHL, CO, True), (LIVE, BO, False)):
    L = yaml.safe_load(open(src, encoding='utf-8-sig')); IT = L['interaction_definitions']
    ch = yaml.safe_load(open(CHL))['interaction_definitions']
    for k, v in fv.items():
        d = IT[k]
        if set_a:
            fac = float(ch[k]['max_intake_rate']) / float(f0[k]['max_intake_rate'])
            d['max_intake_rate'] = float(f'{v["max_intake_rate"] * fac:.6g}')
        for s in SHAPE:
            if s in v:
                if v[s] is None:
                    d.pop(s, None)
                else:
                    d[s] = v[s]
    yaml.safe_dump(L, open(out, 'w'), sort_keys=False, allow_unicode=True)
    print('wrote', out)
