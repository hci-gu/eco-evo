"""Cod lab Cmax bracket at 7 C: FB4 (Hansson), Jobling 1988 and the Bjornsson et al. 2001
satiation rations (../Tillväxt mot ranson/tables/bjornsson2001_satiation.csv, quoted).
Run: python3 -I scripts/E_cmax_bracket.py > tables/E_cmax_bracket_stdout.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from C_ices_daily_ration import cod_fb4, cod_jobling  # noqa: E402

BJ = {447: 129, 874: 111, 2213: 63}  # kJ/kg/d at 7 C, Bjornsson 2001 groups F, G, H
print("W_g  FB4  Jobling  Bjornsson  Jobling/FB4  Bjornsson/FB4  Bjornsson/Jobling (kJ/kg/d, 7 C)")
for W in (100, 300, 447, 874, 2213):
    f, j, b = cod_fb4(W, 7.0), cod_jobling(W, 7.0), BJ.get(W)
    bs = f"{b:9d}  {'':11s}  {b / f:13.2f}  {b / j:17.2f}" if b else f"{'-':>9s}"
    print(f"{W:4d} {f:5.1f} {j:7.1f}  {bs if b else '-':>9s}   {j / f:5.2f}" if not b else
          f"{W:4d} {f:5.1f} {j:7.1f}  {b:9d}  {j / f:11.2f}  {b / f:13.2f}  {b / j:17.2f}")
