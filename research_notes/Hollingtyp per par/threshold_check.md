# Threshold form on the zooplankton pairs: frozen fix110 against A17 (2026-11-26)

Sizing run only. Nothing in the library, code or tests changed; the form is a monkeypatch in
`scripts/a17_threshold.py` (arms in `scripts/run_all.sh`), the libraries are scratch copies. Output in
`tables/threshold_check/`. Do not pick B0 by this score: the zooplankton policy was trained on today's form.

## Set-up

- Policies: fix110 frozen at u2050 (`results/pzbpgp248nsrpfix110`, copied 2026-11-26 23:00).
- `tools/probes/a17_score.py run`: CPU engine, 60x60, currents on, seed 20260530, 1 burn-in year and 3
  scored years. The wrapper also logs every group's yearly mean biomass.
- Form: lambda = a s B (s B)/(s B + B0), with s = M_ref/M(t) (or /H(t) on the subsurface pair). This means
  B0 is a concentration at the 10 m reference (1 t/km2 = 10 ug C/l). a = 0.05 is the Type II clearance of
  section 177 (half-saturation K = 1/(a h) = 50 ug C/l).
- B0 from the measurements [D]: in this form the clearance peaks at B* = sqrt(B0 K), so B0 = B*^2 / K.
  - Clearance peak / decline onset 23 ug C/l (Acartia tonsa on diatoms, Kiorboe et al. 1996) -> B0 1.06 t/km2.
  - 29 ug C/l (Chenillat et al. 2021 mean) -> 1.68.
  - The compilation's 4.8-60 -> 0.46-7.2.
- Validation: the wrapper with no threshold pair reproduces the unpatched tool exactly (every month and
  score equal).

## Results

Log-RMSE against A17; zooplankton in t/km2; the web as the year-3 mean over the base arm.

| arm | column | surface C | nitrate | deep N | zoo | zoo Mar / Apr / May | micro | rest of the web |
|---|---|---|---|---|---|---|---|---|
| today (III mixed, II subsurface) | 0.45 | 1.12 | 0.36 | 1.00 | 0.99 | 14.1 / 29.8 / 26.5 | 1 | 1 |
| both layers Type III (a 0.03) | 0.45 | 0.71 | 0.20 | 0.59 | 1.04 | 12.1 / 22.2 / 22.2 | x1.7 | <= 3 %, seals 0.90 |
| threshold, B0 0.46 | 0.47 | 1.23 | 0.40 | 0.89 | 0.56 | 3.5 / 18.5 / 29.3 | x2.2 | <= 2 % |
| threshold, B0 1.06 | 0.50 | 1.12 | 0.53 | 0.86 | 0.49 | 2.3 / 14.7 / 29.3 | x2.5 | <= 1 % |
| threshold, B0 1.68 | 0.53 | 1.03 | 0.66 | 0.82 | 0.51 | 1.6 / 10.7 / 28.6 | x2.8 | <= 3 % |
| threshold, B0 7.2 | 0.65 | 1.17 | 1.31 | 0.52 | 1.53 | 0.1 / 0.8 / 9.3 | x5.2 | porpoises 0.71, planktivores 0.90 |
| B0 1.06 + micro pair threshold (a 0.05, B0 1.15) | 0.64 | 1.51 | 1.72 | 0.36 | 2.32 | 0.0 / 0.0 / 1.0 | x7.4 | porpoises 0.75, seals 0.69, planktivores 0.83 |

A17's resident zooplankton is 1.6 / 19.3 / 26.0.

Every arm also shares the same decline over the three years: benthivores 0.67 and whiting 0.72 of year 0.
This is the frozen policies in this world, not the plankton.

## Reading [D/J]

- **Measured bracket (B0 0.46-1.68, peaks 15-29 ug C/l).**
  - The zooplankton's early spring goes: March 14 -> 1.6-3.5 t/km2 against A17's 1.6, with the peak in May
    as at A17. The zooplankton error halves (0.99 -> 0.49-0.56).
  - Microzooplankton rises x2-3 in the spring.
  - The summer mixed-layer carbon stays ~5-10 ug C/l against A17's 32-56: the threshold does not fix the
    summer deficit.
  - Surface nitrate is slightly worse, and the February bloom is lower.
  - The rest of the web moves <= 3 %, so the change is a plankton-season one.
- **The top of the bracket (B0 7.2)** breaks the spring: the zooplankton is too sparse until May, the
  microzooplankton x5, porpoises 0.71.
- **Micro pair in the threshold form.** It was run at a = 0.05, an unmeasured transfer from the
  phytoplankton pairs. This is the worst arm (zooplankton appears in June, the web drops 17-31 %). Today's
  Type III on that pair stays (recommendation 4); its a needs a measured clearance before any change.
- **Plain consistency (both layers Type III, no engine change).**
  - It improves surface carbon and both nitrates, but not the zooplankton.
  - It thins the subsurface layer x0.63, with a column too low in Sep-Oct.
  - Its a_III is still a per-(t/km2)^2 value without a reference density.
- **Retraining.** The web outside the plankton moves <= 3 % in the measured bracket. A continued run from
  fix110 (`--init-from`) is the proportionate step; the zooplankton policy is the one that must adapt.
- **Limits.** One seed, the CPU engine, frozen policies. The tensor engine and the long-run probe are not
  patched (not run).
