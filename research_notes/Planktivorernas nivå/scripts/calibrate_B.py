"""Copy P with option B's targets (section 361/363): each fish group's field Q/B raised to the engine's own need at
T = 1 where that is higher (optionB/closure.json: Q/B_B = max(field, need / gain)); runs calibrate_perpair.py
in this process with lib.diagnostics.field_diet.FIELD_QB patched. Usage: python3 calibrate_B.py CLOSURE_JSON OUT_DIR"""
import json, os, runpy, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT)
import lib.diagnostics.field_diet as fd
clos = json.load(open(sys.argv[1]))
for g, r in clos.items():
    if g in fd.FIELD_QB and r['QB_B'] > fd.FIELD_QB[g][0]:
        print(f'{g}: field Q/B {fd.FIELD_QB[g][0]} -> {r["QB_B"]:.4f}', flush=True)
        fd.FIELD_QB[g] = (r['QB_B'], fd.FIELD_QB[g][1] + ' + option B closure')
CAL = os.path.join(ROOT, 'research_notes/Mötestakt ur magar/scripts/calibrate_perpair.py')
sys.argv = [CAL, sys.argv[2], os.path.join(ROOT, 'research_notes/Mötestakt ur magar/rule348/chain_lib.yaml'),
            os.path.join(ROOT, 'fgconfig/fg_library.yaml')]
runpy.run_path(CAL, run_name='__main__')
