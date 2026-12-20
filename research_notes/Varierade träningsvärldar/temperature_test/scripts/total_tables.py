import numpy as np, os, sys
S=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','totals','')
G=['zooplankton','phytoplankton','microzooplankton','planktivorous_fish','benthivorous_fish','whiting','predatory_fish','mackerel','porpoises','seals','mobile_epifauna','benthic_infauna','krill']
ab=dict(zip(G,['zoo','phyto','micro','plank','benth','whit','wc','mack','porp','seal','epif','infa','krill']))
def yr(path):
    d=np.load(path); out={}
    for g in G:
        x=d[g]; n=len(x)//3
        out[g]=[x[i*n:(i+1)*n].mean() for i in range(3)]
    return out
seed=sys.argv[1] if len(sys.argv)>1 else '12'
print('year-3 mean / same run at shift 0, seed',seed)
print('run    shift '+' '.join(f'{ab[g]:>6}' for g in G))
base={}
for run in ['fix131','fix132']:
    p=S+f'{run}_s0_seed{seed}.npz'
    if os.path.exists(p): base[run]=yr(p)
for sh in ['-4','-2','0','2','4']:
    for run in ['fix131','fix132']:
        p=S+f'{run}_s{sh}_seed{seed}.npz'
        if not os.path.exists(p) or run not in base: continue
        y=yr(p)
        print(f'{run} {sh:>5} '+' '.join(f'{y[g][2]/base[run][g][2]:6.2f}' for g in G))
print('\nfix132 / fix131 at the same shift, year-3 mean')
for sh in ['-4','-2','0','2','4']:
    a=S+f'fix131_s{sh}_seed{seed}.npz'; b=S+f'fix132_s{sh}_seed{seed}.npz'
    if os.path.exists(a) and os.path.exists(b):
        A=yr(a);B=yr(b); print(f'{sh:>5}       '+' '.join(f'{B[g][2]/A[g][2]:6.2f}' for g in G))
if seed=='12':
    print('\nisolation (fix132, seed 12): year-3 mean / fix132 at the same PHYSICS shift with matched obs')
    for phys,obs in [('4','0'),('-4','0'),('0','4'),('0','-4')]:
        p=S+f'iso_phys{phys}_obs{obs}.npz'; ref=S+f'fix132_s{phys}_seed12.npz'
        if os.path.exists(p) and os.path.exists(ref):
            y=yr(p); r=yr(ref)
            print(f'phys {phys:>2} obs {obs:>2} '+' '.join(f'{y[g][2]/r[g][2]:6.2f}' for g in G))
