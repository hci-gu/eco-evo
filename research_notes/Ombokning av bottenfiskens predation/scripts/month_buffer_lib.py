"""Copy of Motestakt ur magar/scripts/month_buffer_check.py with a LIBRARY argument (section 353).
Usage: python3 month_buffer_lib.py [LIBRARY]"""
"""2026-12-04: assimilation_mat is already net of SDA (interactions.py); the first version subtracted SDA twice.
Variant in use: prey energy at the field monthly fill (prey_includes_reserve) and krill energy_season; income factor bisection. Does a monthly, reserve-buffered B1 condition bind? Every reserve-room DM, potential per month at DESIGN
densities (budget_gate 298: T = 1, fish at the field spread, mammals at equal cells), in gross MJ at static prey
quality and in ME (x the pair's assimilation - SDA from the env). Two needs per month:
  A (field ration): the annual B1 target spread over the months in proportion to the group's model cost
    (metabolism q10 at its layer; mammals flat);
  B (survival): the model's own cost at T = 1, rest x feeding_cost x q10 (+ seals' time ashore).
Reserve walk: start at the month's start fill (mammals 0.7), add (income - need) per month, cap at a full reserve,
3 years from every start month; report the lowest fill and the reserve swing the year needs (in units of the
reserve, against 1 - u)."""
import inspect, os, runpy, sys, contextlib, io, json
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
import lib.diagnostics.field_diet as fd
fd.USE_DESIGN_DENSITY = True
fd.FIELD_QB.setdefault('porpoises', (1.0, 'p')); fd.FIELD_QB.setdefault('seals', (1.0, 'p'))
LIBPATH = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else 'fgconfig/fg_library.yaml'
import train as _train
_orig_init = _train._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = LIBPATH
    _orig_init(self, *a, **kw)
_train._ProbeEnvBuilder.__init__ = _init
LIB = yaml.safe_load(open(LIBPATH)); SP = LIB['species_definitions']
MAN = yaml.safe_load(open('mareld2.yaml', encoding='utf-8-sig'))['simulation_settings']['temperature']
def quality(pid):
    s = SP[pid]; e = float(s.get('energy_content', 0) or 0)
    if s.get('prey_includes_reserve'):
        e += float(s.get('max_energy_reserve', 0) or 0) * float(s.get('reserve_reference_fill', 0.5) or 0.5)
    return e
orig = fd.potential_ration; REC = {}
def wrapped(*a, **kw):
    out = orig(*a, **kw)
    loc = inspect.currentframe().f_back.f_locals
    REC.setdefault(loc.get('pid'), []).append(({r[0]: float(t) for t, r in zip(out[1], loc.get('rows'))}))
    return out
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
env = G['env']
T = json.load(open('/home/simon/eco-evo/research_notes/Mötestakt ur magar/rule348/design/factors.json'))['targets']
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 365.0
def q10_mult(g):
    s = SP[g]; q = s.get('metabolism_q10'); layer = MAN['group_layers'].get(g)
    if not q or layer is None:
        return np.ones(12)
    t = np.array(MAN['layers'][layer], dtype=float); ref = s.get('metabolism_t_ref')
    if ref == 'annual_mean':
        m = float(q) ** (t / 10.0); return m / m.mean()
    return float(q) ** ((t - float(ref)) / 10.0)
GROUPS = ['planktivorous_fish', 'benthivorous_fish', 'whiting', 'predatory_fish', 'mackerel', 'porpoises', 'seals']
print(f"{'group':18s} {'need':5s} {'pot/need Jan..Dec (MJ)':60s} min fill  swing/(1-u)  short months")
for g in GROUPS:
    recs = REC[g][-12:]
    i = env.dm_ids.index(g); params = env.fgs[g].params
    sda = float(params.get('sda_fraction', 0) or 0)
    def ES(p, m):
        s = SP[p]; f = float((s.get('energy_season') or [1.0]*12)[m])
        if s.get('prey_includes_reserve'):
            fills = s.get('start_fill') or s.get('outside_fill')
            if fills:
                f *= (float(s['energy_content']) + float(s['max_energy_reserve']) * float(fills[m])) / quality(p)
        return f
    gross = np.array([sum(t * quality(p) * ES(p, m) for p, t in r.items()) for m, r in enumerate(recs)])
    me = np.array([sum(t * quality(p) * ES(p, m) * float(env.assimilation_mat[i, env.global_fg_order.index(p)])
                       for p, t in r.items()) for m, r in enumerate(recs)])
    eff = me.sum() / gross.sum()
    mult = q10_mult(g)
    rest = float(params['resting_metabolism']); fc = float(params.get('feeding_cost', 1) or 1)
    cost = rest * fc * mult * 1460.0
    h = float(params.get('ashore_share', 0) or 0)
    if h:
        cost = cost + rest * float(params.get('resting_cost', 1.0) or 1.0) * h / (1 - h) * mult * 1460.0
    Rmax = float(params['max_energy_reserve']); u = float(params['maintenance_level'])
    fill0 = params.get('start_fill') or params.get('outside_fill') or [0.7] * 12
    w = mult / mult.mean() if g not in ('porpoises', 'seals') else np.ones(12)
    if g == 'mackerel':   # presence-weighted target: the month weights of the calibration
        pres = np.array(SP[g]['outside_season']); pot_pw = (gross * pres).sum() / pres.sum()
    def walk(inc, need):
        lo = 9.0
        for m0 in range(12):
            R = float(fill0[m0]) * Rmax
            for k in range(36):
                m = (m0 + k) % 12; R = min(Rmax, R + (inc[m] - need[m]) * DAYS[m]); lo = min(lo, R / Rmax)
        return lo
    for tag, inc, need in (('A', gross * eff, T[g] * w * eff), ('B', me, cost)):
        a, b = 0.5, 3.0
        for _ in range(40):
            c = 0.5 * (a + b)
            if walk(inc * c, need) >= u: b = c
            else: a = c
        print(f'  {g:18s} {tag}: income x{b:.3f} needed for min fill >= u')
        lo = 9.0; swing = 0.0
        for m0 in range(12):
            R = float(fill0[m0]) * Rmax; top = R
            for k in range(36):
                m = (m0 + k) % 12
                R = min(Rmax, R + (inc[m] - need[m]) * DAYS[m])
                top = max(top, R); swing = max(swing, (top - R) / Rmax); lo = min(lo, R / Rmax)
        short = int((inc < need).sum())
        print(f"{g:18s} {tag:5s} " + ' '.join(f"{x:.2f}" for x in inc / need)
              + f"   {lo:6.2f}   {swing / (1 - u):6.2f}   {short:2d}   (u {u}, ME/gross {eff:.2f}, annual pot/need {inc.mean() / need.mean():.2f})")
