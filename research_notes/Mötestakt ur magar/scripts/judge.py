"""Judge a kbooks run: fill cycle vs start_fill, realised diet shares vs booked (M2 x B0), yr 5. Usage: judge.py RUN.txt RUN.json"""
import sys, json, re, yaml, numpy as np
txt, js = sys.argv[1], sys.argv[2]
L = yaml.safe_load(open('/home/simon/eco-evo/fgconfig/fg_library.yaml'))
B0 = {'benthic_infauna': 94 * 3600, 'mobile_epifauna': 13600, 'norway_lobster': 16500, 'krill': 5 * 3600,
      'planktivorous_fish': 16033, 'whiting': 1605, 'benthivorous_fish': 5500, 'zooplankton': None}
SHORT = {'benthic_infauna': 'infauna', 'mobile_epifauna': 'epifauna', 'norway_lobster': 'nephrops', 'krill': 'krill',
         'planktivorous_fish': 'planktiv', 'whiting': 'whiting', 'benthivorous_fish': 'benthiv'}
d = json.load(open(js)); allr = d['_all']
lines = open(txt).read().splitlines()
for g in ('benthivorous_fish', 'whiting'):
    sf = np.array(L['species_definitions'][g]['start_fill'])
    mon = np.array(d[g]['monthly'][-3:]).mean(axis=0)
    r = np.corrcoef(mon, sf)[0, 1]
    print(f"{g}: fill yr3-5 by month " + ' '.join(f'{x:.2f}' for x in mon))
    print(f"{'':{len(g)}s}  field start_fill    " + ' '.join(f'{x:.2f}' for x in sf) +
          f"   | mean {mon.mean():.2f} vs {sf.mean():.2f}, range {mon.max()-mon.min():.2f} vs {sf.max()-sf.min():.2f}, r {r:+.2f}")
    # M2 block
    i = next(k for k, l in enumerate(lines) if l.startswith(f'== {g}: yr  ration'))
    prey = lines[i].split('|')[1].split()
    row = lines[i + 5].split('|')
    m2 = [float(x) for x in row[1].split()]
    names = {p[:10]: p for p in B0}
    book, real = {}, {}
    for p10, v in zip(prey, m2):
        p = names.get(p10)
        if p is None or B0[p] is None:
            continue
        key = f'{g}_preys_on_{p}'
        mb = L['interaction_definitions'][key].get('predation_mortality', 0) or 0
        book[p] = mb * B0[p]; real[p] = v * B0[p] * allr[p][-1]
    tb, tr = sum(book.values()), sum(real.values())
    print('   diet share real / booked (ratio): ' + ', '.join(
        f"{SHORT[p]} {real[p]/tr:.2f}/{book[p]/tb:.2f} ({(real[p]/tr)/(book[p]/tb):.1f})"
        for p in book))
