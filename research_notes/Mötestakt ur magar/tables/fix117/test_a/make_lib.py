import re, sys
src, dst, fac = sys.argv[1], sys.argv[2], float(sys.argv[3])
cur, n, out = None, 0, []
for line in open(src).read().split('\n'):
    m = re.match(r'^  ([a-z_]+):\s*$', line)
    if m:
        cur = m.group(1)
    if cur and cur.startswith('benthivorous_fish_preys_on_') and re.match(r'^    max_intake_rate:', line):
        v = float(line.split(':', 1)[1]); line = f'    max_intake_rate: {v * fac:.6g}'; n += 1
        print(cur, v, '->', v * fac)
    out.append(line)
open(dst, 'w').write('\n'.join(out)); print('pairs', n)
