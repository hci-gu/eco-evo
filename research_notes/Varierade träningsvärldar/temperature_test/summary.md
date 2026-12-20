# Do the policies use the temperature input? (resume 404)

Frozen tests run 2026-12-18 on fix132 at update 550 (trained with varied
climate and outside densities) against fix131 at update 1260 (neither).
Numbers, limits and reading: `mareld_resume.txt` section 404.

- **Yes, they read it.** Zooplankton change grazing and level; the fish change
  depth and actions through their own reading, with totals moved by 3 % or less.
- **Not shown:** that this makes them better at a shifted climate. That needs a
  control trained from scratch with both shares at 0.
- The 9-12x microzooplankton at -4 C is in both runs: mechanics, not learning.

| File | Content |
|---|---|
| `total_tables.txt` | Year-3 totals per shift, seeds 12 and 13, and the decoupled arms |
| `place_tables.txt` | Year-3 levels, depth classes, actions, map differences and diets per arm |
| `scripts/run_arms.sh` | Runs the arms: `run_arms.sh RAW_DIR [ARM...]` |
| `scripts/infer_place.py` | `inference.py` recording maps, actions and diets; `OBS_SHIFT`, `OBS_GROUPS` hold the signal |
| `scripts/infer_obs.py` | The earlier wrapper, totals only (the `iso_*` files) |
| `scripts/place_tables.py` | `reduce RAW_DIR`, then no argument for the tables |
| `scripts/total_tables.py` | Prints `total_tables.txt` for one seed |
| `data/` (not in git) | fix132's u550 policies, the totals, the reduced year-3 maps |

Arm names: `pX` = physics shift, `oX` = shift the groups see, `m` = minus;
`fish_*` / `zoo_*` hold the signal of those groups only.
