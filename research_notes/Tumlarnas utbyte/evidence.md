# Harbour porpoise exchange through a fixed 60 x 60 km square in the eastern Skagerrak

Written 2026-12-06. Literature, figure reads and own calculation. Nothing outside this folder was
changed.

Question: how fast do harbour porpoises (Phocoena phocoena) turn over in a fixed square of
60 x 60 km (3 600 km2) offshore of the Swedish Bohuslan coast? The square lies at about
57.8-58.3 N, 10.0-11.1 E, in SCANS-IV block NS-L (0.519 animals/km2, Gilles et al. 2023; see
`../Bärförmåga för säl och tumlare/porpoises.md` sec. 1). I give the rate k (1/yr) for:
- gross turnover of individuals, k = 1 / (mean residence time);
- the decay of a deviation of the square's total from the outside level (net relaxation).

All of it is derived from measured movement, never from model output.

## 0. Conventions

Tags:
- **[F]** full text read: the passage, table or rendered figure.
- **[A]** abstract only.
- **[S]** secondary: cited in another source, or a search summary.
- **[J]** my judgement.
- **[D]** my own arithmetic or simulation on tagged inputs. Scripts are in `scripts/`; output is in
  `output/exchange_rate_stdout.txt`.

"Figure read" means a value read by eye from a rendered figure, at 150-400 dpi. Those values carry
about +-5-10 % reading error on top of the data's own spread.

Earlier notes I build on, and do not repeat:
- `../Tumlarnas vinter/evidence.md` sec. 1: seasonal presence, kernels in SR284, C-PODs.
- `../Bärförmåga för säl och tumlare/porpoises.md` sec. 1 (survey density) and sec. 5 (the square
  as an open sample of about 340 000 animals).
- `../Nettoförflyttning per funktionsgrupp/porpoises.md`: Stalder 2020 per-state daily displacement,
  van Beest 2018 GPS speed. My re-read of Stalder Fig. 2a below agrees with it.

---------------------------------------------------------------------------------------------------

## 1. Measured movement of tagged harbour porpoises

### 1.1 Daily displacement and speed (North Sea / Skagerrak population)

**Stalder et al. 2020, MEPS 648:207, doi:10.3354/meps13412** [F, text, Table 2, Table S1 and Fig. 2
read; `papers/stalder2020_meps648.pdf`, `papers/stalder2020_supp.pdf`]
- Data: 57 Argos-tagged animals (58 tracks), 1999-2017, 26 649 Argos locations. The first 24 h after
  tagging were removed.
- Method: a switching state-space model (bsam) at a 24 h step, giving 7 762 daily positions.
- Movement modes (shares of daily positions):
  - area-restricted (AR): 80.9 %;
  - directed (D): 6.0 %;
  - uncertain (U): 13.1 %.
- Per individual, AR was 50.5-99.5 % of days. Skagen-tagged animals (24 tracks, all rows of Table S1 read) ran 50.5-91.5 % AR (mean ~75 %) and
  1.3-18.4 %
  D (Table S1).
- Directional persistence gamma (text): 0.994 +- 0.0048 for D, 0.00156 +- 0.0016 for AR. AR days carry
  no day-to-day directional memory.
- Fig. 2a, daily net displacement between SSM positions (figure read, dashed mean lines, +-1-2 km):

  | Mode | Mean (km/d) | Mode of distribution (km/d) | Range |
  |---|---|---|---|
  | AR | ~11 | ~3-4 | almost all < 30 |
  | U | ~32 | ~28 | |
  | D | ~57 | ~50 | tail to ~145 |

- Fig. 2b: AR turning angles are spread evenly over +-180 deg. D turning angles sit near 0.

**Nielsen et al. 2018, MEPS 597:259, doi:10.3354/meps12588** [F, text and Fig. 1-3 captions read;
`papers/nielsen2018_meps597.pdf`]
- Data: 71 harbour porpoises tagged in Danish waters, 30 of them off Skagen. Only positions north of
  the Kattegat were used.
- Tracking lasted on average 126 d (5-463 d). The total MCP was 588 165 km2.
- "Travel rate" is computed between daily mean Argos positions (good-quality fixes averaged per day).
  - North Sea animals: 18 km/d over all months (t-test vs Greenland 25 km/d).
  - Lowest in April: 15 km/d, SD 13.1, against 18 km/d (SD 16.0) in the other months.
- The 50 % kernel is "concentrated in the Skagerrak, around Skagen and on the west coast of Denmark".
- Site fidelity: six males (5 subadults, 1 adult) "returned within 50 km of their tagging position" in
  March-June, on average 372 d after tagging (300-461 d).

**Sveegaard et al. 2011, Mar Mamm Sci 27:230, doi:10.1111/j.1748-7692.2010.00379.x** [F, text and
Figs 4, 7 read; `../Tumlarnas vinter/papers/sveegaard2011_mms.pdf`, text in
`text/sveegaard2011_mms.txt`]
- Skagerrak group: 26 animals, 24 tagged at Skagen in 2000-2003.
- Transmission lasted 14-349 d (median 98 d, both groups together).
- Mean "swim rate": 0.85 km/h in the Skagerrak group (= 20.4 km/d [D]) against 0.64 km/h in the inner
  Danish waters (IDW). Mature 0.73 km/h, immature 0.79 km/h. These are rates between successive
  filtered Argos locations.
- The authors themselves note that a larger range makes successive locations further apart, so the
  rate is "incorrectly indicating a higher swim rate" when animals circle.
- "porpoises were recorded traveling up to 100 km/d in a straight line".
- Days 0-4 after tagging were removed, because the distance to the deployment site deviated
  significantly in those days.

**van Beest et al. 2018a, Mar Biol 165:95, doi:10.1007/s00227-018-3346-7** [F, Europe PMC full-text
XML; `papers/vanbeest2018_marbiol.xml`]
- Six animals with GPS V-tags, Danish Skagerrak and Wadden Sea, 7-12 d each.
- Mean horizontal speed between 15-min GPS fixes: 0.65 m/s (0.15-2.8), i.e. 56 km/d of path [D].
- Mean absolute turning angle: 43 deg.
- This is path speed, not net displacement. It shows how tortuous the daily net steps are.

**van Beest et al. 2018b, R Soc Open Sci 5:170110, doi:10.1098/rsos.170110** [F, Europe PMC XML;
`papers/vanbeest2018_rsos.xml`]
- After capture and tagging, "all four porpoises with functional GPS tags moved away from the
  capture/release site in a directed manner and covered 20 km in 20 h".
- Speed returned to baseline after about 17 h. Behaviour was natural again after about 24 h.
- Consequence [J]: the first 1-2 days of any Danish track are a release flight. That is why Stalder
  and Sveegaard drop them.

**Teilmann et al. 2008, NERI Technical Report 657** [F, text and Fig. 2 read; `papers/FR657.pdf`]
- 34 animals from the Kattegat and Belt Seas (not the North Sea population).
- Distance from the tagging site rose by 22.9 km/d over days 0-2 and only 0.2 km/d from day 3 on.
- Fig. 2 (figure read): about 25 km at day 1, about 65 km at day 2, 75-95 km from day 10 to day 60,
  90-120 km at days 65-95. The mean over the track was "on average 85 km away from the tagging site".
- This saturating distance comes from a channel-bounded population. It is not transferred to the
  Skagerrak [J].

**Read & Westgate 1997, Mar Biol 130:315, doi:10.1007/s002270050251** [A for design; numbers S]
- Bay of Fundy and Gulf of Maine, 9 animals tracked 2-212 d (mean 50 +- 65 d).
- Seasonal movements were "individually discrete", not a coordinated migration.
- Daily movement of 13.9-58.5 km/d, cited via the NAMMCO SC20 paper of Nielsen et al. [S, quoted in
  `../Nettoförflyttning per funktionsgrupp/porpoises.md`]. The full text is closed (Unpaywall:
  not OA).

### 1.2 Track statistics of North Sea tags (DEPONS calibration targets)

**Cordier, Gallagher, Weller & Nabe-Nielsen 2026, DCE Scientific Report 705 ("Calibration of DEPONS
4.0")** [F, text read, Figs 3.2 and 3.8 read at 400 dpi; `papers/SR705.pdf`; the same metrics are
defined in the DEPONS 3.2 TRACE, `papers/depons32_trace.pdf`]

Tracks are North Sea Argos tags (Sveegaard 2011, Teilmann 2007), regularised by a state-space model
to one position per day.

- **Fine-scale, Fig. 3.2.** 24 North Sea tags; 30-day segments classed as area-restricted, with
  large-scale parts removed. Figure-read medians (IQR):
  - kernel home range (href): ~5 400 km2 (~1 500-13 300; whiskers ~500-24 000);
  - mean NSD within the track: ~1 600 km2 (~500-4 000; whisker ~9 200);
  - residence time in a 5 km circle: ~1.8 d (~1.4-3.6).
- **Large-scale, Fig. 3.8.** 18 North Sea tags; 100 daily positions regardless of mode.
  Figure-read medians (IQR):
  - cumulative distance: ~1 850 km (~600-2 150), i.e. ~18.5 km/d [D];
  - kernel home range: ~50 000 km2 (~0-110 000);
  - maximum NSD: ~85 000 km2 (~0-200 000; whisker ~430 000). The median maximum net displacement
    is about 290 km in 100 d [D].
  - A lower quartile near 0 for HR and maximum NSD is odd for 100-d tracks. I read it as printed.
- The DEPONS 3.2 TRACE (sec. on large-scale movements): "satellite tagged animals tend to return to
  the same general part of the landscape after having been elsewhere for several weeks or months"
  [F].
- The residence time is fixed by daily sampling at a 5 km radius (floor 1 d). It is not used for
  scaling [J].

Reading [J]:
- A typical North Sea animal searches for weeks within a patch whose 30-day footprint is of the
  order of the square (5 400 km2 against 3 600 km2).
- Every few days to weeks it makes a directed or uncertain move of tens of km.
- Within 100 days it has typically been about 290 km from its start and covered ~50 000 km2.

---------------------------------------------------------------------------------------------------

## 2. Residence time, home range and site fidelity at 10^3-10^4 km2

- **No published residence time, first-passage time or turnover for a fixed area of 1 000-10 000
  km2** was found for this population. Searches for first-passage or residence-time analyses of
  porpoise tags returned none [N].
- **Johnston, Westgate & Read 2005, MEPS 295:279, doi:10.3354/meps295279** [F; Bay of Fundy, 6 tags,
  Aug-Sep; `papers/johnston2005_meps295.pdf`]
  - Monthly "range" (kernel 0 % contour) 4 728-22 103 km2: August mean 7 738, September mean 11 289
    km2.
  - Monthly "focal" areas (cells above the 95th percentile of density) 122-415 km2.
  - One animal had at least one position within 10 km of the same tidal eddy on 42 of 45 days (93 %),
    and within 5 km on 32 (71 %).
  - So in a productive summer feeding area, monthly ranges of 5 000-20 000 km2 surround strongly
    revisited spots of tens of km2. This is a different system (strong tidal features) [J].
- **Sveegaard et al. 2011, Figs 4 and 7** [F, figure read].
  - Pooled group kernels, smoothing 20 km, one position per 4 days; not individual home ranges.
  - Skagerrak group, all animals: 50 % ~13 500 km2, 90 % ~98 000 km2.
  - By category at 50 % / 90 %:
    - immature males (n = 14): ~9 000 / ~68 000 km2;
    - immature females (n = 6): ~10 500 / ~45 000;
    - mature males (n = 5): ~6 500 / ~19 000;
    - the single mature female: ~2 000 / ~8 000.
  - Immature ranges are "up to four times larger" than mature ones.
  - "none of the mature porpoises moved further west than 6 deg E".
- **Nielsen et al. 2018** [F]: returns within 50 km of the tagging site after about 1 yr (6 males).
  This is annual site fidelity at the scale of the square or larger, not continuous residence.
- **Hansen, Sveegaard, Dietz & Teilmann 2025, DCE Scientific Report 677** [F, Table 13.1 read;
  `papers/SR677.pdf`]
  - 131 Belt Sea-unit animals, 31 tagged at Skagen.
  - The table's "days within the area" is the span from first to last position inside the Belt Sea
    unit plus the Skagen-Marstrand gap. It is not a residence time, and it is not used here [J].
- **Static acoustic arrays**: no array-scale (tens of km) occupancy or encounter-duration estimate
  was found for the Skagerrak or North Sea. Single C-POD encounter durations (minutes to hours) are
  local and are not used [N].

---------------------------------------------------------------------------------------------------

## 3. Season and year-round presence

- Year-round presence in the eastern Skagerrak is documented in `../Tumlarnas vinter/evidence.md`
  sec. 1:
  - SR284 kernels "hoj" (high) in both summer and winter around Skagens Gren and along the trench;
  - C-PODs at Store Rev detect porpoises on 92-100 % of days;
  - Nielsen 2018 Fig. 3B (figure read): 15-31 tagged animals in every month (Jan 26, Feb 20,
    Mar 15, Apr 16, May 22, Jun 25, Jul 24, Aug 31, Sep 28, Oct 21, Nov 29, Dec 27). Positions are
    north of the Kattegat: the North Sea and Skagerrak as a whole, not the square [F].
- Westward autumn-winter shift (Sveegaard et al. 2011, Fig. 6) [F]:
  - Skagerrak group median longitudes shift west significantly (F3,57 = 3.42, P = 0.023), with no
    latitudinal shift;
  - winter (Dec-Feb) median ~57.7 N 7.3 E, against spring ~57.9 N 10.5 E (figure read);
  - "a gradual overall movement", "high porpoise density still remains in Skagerrak".
- Reading [J]: the shift changes the outside density (the target) by season. It does not set the
  exchange rate. Over a season it moves a median position by ~180 km, i.e. about 1 km/d of drift,
  against daily displacements of 11-57 km/d.

---------------------------------------------------------------------------------------------------

## 4. Own calculation (scripts/exchange_rate.py, output/exchange_rate_stdout.txt) [D]

### 4.1 Continuum constants: square of side L, diffusion coefficient D, absorbing edges

Diffusion in 2D: D = <l^2> / (4 dt) for uncorrelated steps of mean squared length <l^2>.

**Mean exit time, uniform start.** Solve D lap T = -1 with T = 0 on the edges.
- Eigen-series: <T> = (64 L^2 / (pi^6 D)) sum over odd m, n of 1/(m^2 n^2 (m^2 + n^2)).

| Method | <T> D / L^2 |
|---|---|
| Eigen-series | 0.03514 |
| Finite differences, n = 100 / 200 / 400 | 0.03513 / 0.03514 / 0.03514 |
| Brownian Monte Carlo (20 000 walkers, dt = 2e-5) | 0.0359 +- 0.0003 (discrete monitoring biases it up slightly) |

**Slowest decay rate of the box content.** This is the rate when the outside is held at the target
(absorbing edges, "perfectly mixed outside").
- lambda_1 = 2 pi^2 D / L^2 = 19.74 D / L^2.
- Finite differences (n = 400): 19.739. 2 pi^2 = 19.739.

**The two rates compared.**
- 1/<T> = 28.45 D / L^2.
- lambda_1 * <T> = 0.694, so 1/<T> = 1.44 lambda_1.

**Box content with returns allowed.** No absorbing edge; the plane is uniformly populated. A deficit
created in the square only (marked animals) decays as F(t), the share of walkers that started
uniformly in the square and are inside at t.
- F(t) = f1(t)^2, where f1 = erf(1/s) - s (1 - exp(-1/s^2)) / sqrt(pi), s = 2 sqrt(D t) / L.
  Checked by Monte Carlo: F(e-fold) = 0.3678.
- Half-time: 0.068 L^2/D. e-fold time: 0.127 L^2/D, i.e. rate 7.86 D/L^2. That is 0.40 lambda_1.
- The tail is a power law, F ~ L^2 / (4 pi D t). F does not decay exponentially.

### 4.2 Daily walkers built from the measured steps

Steps:
- Daily steps are drawn from gamma distributions with Stalder's per-mode mean and mode:
  - AR: mean 11 km, RMS 14.3 km, D_AR = 51 km2/d;
  - U: mean 32 km;
  - D: mean 57 km.
- Directions:
  - AR: uniform (gamma ~ 0);
  - U: heading persistent, turn SD 60 deg [J];
  - D: heading persistent, turn SD 10 deg [J].

Bouts:
- Long-run mode shares are Stalder's 0.809 / 0.131 / 0.060.
- Bouts alternate AR <-> travel (U or D) [J].
- Travel-bout lengths b_U and b_D are not published, so they are scanned.
- b_AR then follows: 6.9 d at b_U 1.5, b_D 2.

Walker types:
- **Patch-resident walker.** On AR days it is pulled to a patch centre (x <- x + step - (1 - rho)(x - c)).
  The centre is reset to the position at the end of each travel bout.
  - rho was solved so that the median 30-day ARS mean NSD equals the tags' 1 600 km2. Result:
    rho = 0.957/d, stationary sd 35 km per coordinate.
- **Free walker.** No pull.
- **Fixed-range walker.** A fixed centre with sd 17-80 km and no travel. Used for the home-range
  question.

Start condition: uniform in the square, with internal state (mode, heading, offset to the centre) at
stationarity after a 200-day burn-in. 40 000 walkers, 730 days.

Validation against the tags (medians; tags are the SR705 figure reads):

| Walker | 100-d cumulative km | 100-d max NSD km2 | 30-d ARS mean NSD km2 |
|---|---|---|---|
| Tags | ~1 850 | ~85 000 | ~1 600 |
| AR steps only, free | 1 086 | 22 907 | 2 143 |
| Free, b_U 1.5, b_D 2 | 1 623 | 91 024 | 2 184 |
| **Patch, b_U 1.5, b_D 2** | **1 629** | **86 359** | **1 594 (by construction)** |
| Patch, b_U 1.0, b_D 1 | 1 638 | 54 841 | 1 613 |
| Patch, b_U 2.0, b_D 3 | 1 607 | 96 845 | 1 645 |
| Patch, b_U 3.0, b_D 5 | 1 598 | 114 027 | 1 588 |
| Free, steps x 18/16.5 (Argos 18 km/d) | 1 754 | 106 539 | 2 202 |

What the validation shows:
- The patch walker with b_U 1.5, b_D 2 is consistent with all three tag medians. This is a
  consistency check, not independent validation:
  - SR705's tags and Stalder's tracks are largely the same Danish Argos data.
  - The 30-day ARS NSD is matched by construction (rho).
  - The maximum NSD selected b_D among the scanned values (2 % high).
  - Only the cumulative distance is unfitted (12 % low); it follows from Stalder's step lengths.
- An AR-only walker misses the 100-day spread by a factor of 4. Directed and uncertain days carry
  most of the large-scale displacement.
- A free AR walker overshoots the 30-day ARS spread (2 143 against 1 600). Search is somewhat
  range-limited, as the DEPONS memory concept implies.
- Effective D = MSD / 4t of the calibrated patch walker: 127 km2/d at 1 d, 175 at 3 d, 223 at 10 d,
  229 at 30-100 d.

### 4.3 Rates for the 60 x 60 km square (uniform stationary start, daily positions)

Rates:
- k_a = 1/<T>: gross turnover; <T> is the mean time to the first daily position outside the square.
  Exits are checked once a day, from day 1, so <T> is an upper bound on the stay; within-day exits
  and returns are missed.
- lambda_1: slope of ln(survival) in the tail (0.3 > S > 0.003), absorbing edges.
- k_c = 1/e-fold of F(t): the decay of a box-only deficit when animals may return.
- k_int = 1/integral of F(t) dt over 0-365 d. This is the rate that gives the right steady deficit
  under a sustained loss confined to the square: for linear, non-interacting movement the deficit
  is m x integral of F, and a relaxation dB/dt = k (target - B) - m B gives m/k.

| Walker | <T> d | k_a /yr | lambda_1 /yr | lambda_1 <T> | F e-fold d | k_c /yr | integral F 0-365 d (d) | k_int /yr |
|---|---|---|---|---|---|---|---|---|
| AR steps only, free | 5.7 | 64 | 61 | 0.96 | 9.5 | 39 | 23.4 | 16 |
| Free, b_D 1 | 3.6 | 102 | 114 | 1.11 | 4.1 | 89 | 10.7 | 34 |
| Free, b_D 2 | 3.8 | 96 | 99 | 1.03 | 4.6 | 80 | 9.7 | 38 |
| Free, b_D 3 | 3.9 | 94 | 97 | 1.03 | 4.6 | 79 | 9.6 | 38 |
| Free, Argos-scaled steps | 3.5 | 105 | 111 | 1.06 | 3.9 | 93 | 8.5 | 43 |
| Patch, b_U 1.0, b_D 1 | 3.6 | 102 | 105 | 1.03 | 4.4 | 83 | 12.1 | 30 |
| **Patch, b_U 1.5, b_D 2 (calibrated)** | **3.9** | **94** | **94** | **1.00** | **4.7** | **78** | **10.4** | **35** |
| Patch, b_U 2.0, b_D 3 | 4.1 | 90 | 82 | 0.92 | 4.9 | 75 | 10.3 | 36 |
| Patch, b_U 3.0, b_D 5 | 4.3 | 85 | 78 | 0.91 | 5.4 | 67 | 11.1 | 33 |

F(t) of the calibrated walker at t = 1, 3, 7, 14, 30, 60, 90, 180, 365 d:
0.700, 0.470, 0.279, 0.154, 0.065, 0.028, 0.018, 0.008, 0.004.

**k_int depends on the horizon.** The tail of F falls roughly as 1/t, so the integral grows about
logarithmically. The horizon is how long an in-box difference persists. For the calibrated walker,
integrating over 0-90 / 0-365 / 0-730 d gives:
- integral of F: 8.4 / 10.4 / 11.3 d;
- k_int: 44 / 35 / 32 /yr.

So "k_int ~ 35-45 /yr" is a value for differences that last a season to a year, not a constant.
Across all the free and patch walkers in the table: 38-52 (90 d), 30-43 (365 d), 27-40 (730 d)
/yr.

Remarks:
- With daily steps, lambda_1 <T> is ~0.9-1.1, not the continuum 0.69. The mean exit time (~4 d) is
  only a few steps, and an animal typically leaves in one or two daily moves.
- The continuum formula with D = 230 km2/d would give <T> = 0.55 d, i.e. too fast. With the AR-only
  D of 51 km2/d it gives 2.5 d. The daily walker is the estimate; the continuum formulas only check
  the constants.
- The tail of F is long: 6.5 % of a box-only deficit is still in the square after 30 d, 1.8 % after
  90 d. That tail is why k_int is about half of k_c. Its source is random returns. Memory-guided
  returns to a profitable area (DEPONS TRACE; Nielsen's annual returns) would lengthen it, so k_int
  may be lower still [J].
- The outside population is bounded (the North Sea population range, roughly 10^5-10^6 km2), so in
  the field F ends at a floor of box / range ~ 0.5-3 % instead of 0 [J]. That floor is depletion of
  the whole population, not exchange. The open-window premise (target fixed by the survey density)
  excludes it, so it is left out of k_int. Included over one year, it would add 2-11 d to the
  integral [D].

### 4.4 Heterogeneous animals (per-track mode shares, Stalder Table S1)

Setup:
- One patch walker per tagged track, with that track's own AR / U / D shares; F(t) is averaged
  with animals weighted equally.
- rho is re-solved (0.952).
- 6 000 walkers per track, 730 d.
- The rho calibration uses 30-day all-AR segments. With b_AR ~ 7 d such runs are rare in a
  homogeneous walker, while the 24 DEPONS tags supplied them. This points to resident individuals,
  hence this test.

| Track set | <T> d | k_a /yr | lambda_1 /yr | k_c /yr | k_int 90 / 365 / 730 d /yr | F at 30 / 90 / 365 d |
|---|---|---|---|---|---|---|
| 24 Skagen tracks (AR 50.5-91.5 %, mean 75 %), b_U 1.5, b_D 2 | 3.6 | 103 | 94 | 93 | 47 / 37 / 34 | 0.061 / 0.017 / 0.004 |
| 24 Skagen tracks, b_U 3, b_D 5 | 3.9 | 93 | 80 | 82 | 43 / 36 / 34 | 0.070 / 0.018 / 0.002 |
| 6 Wadden Sea tracks (AR 97-99.5 %), same patch | 5.7 | 65 | 58 | 35 | 17 / 8 / 6 | 0.230 / 0.148 / 0.061 |
| 6 Wadden Sea tracks, patch sd 17 km | 6.0 | 60 | 42 | 8 | 10 / 4 / 3 | 0.401 / 0.294 / 0.110 |

Reading [J]:
- The Skagen-tagged animals are less resident than the 57-track mean (AR 75 % against 81 %).
  Weighting by individual changes nothing for them: k_int is still ~35-37 /yr at one year.
- Resident animals like the Wadden Sea ones (near 100 % AR, staying close to the tagging site,
  Stalder p. 212) would give k_int 3-17 /yr. That is the open low end. The Skagerrak tracks do not
  show such residents, but a minority of residents in the square cannot be excluded from 24 tags.

### 4.5 Home-range case: fixed ranges larger than the square

Fixed-range walkers (AR steps, fixed centre, never relocating):

| Range sd (95 % area) | F at 14 / 30 / 365 d | Plateau F(inf) | k_int over 1 yr |
|---|---|---|---|
| 17 km (5 400 km2, the 30-d ARS kernel) | 0.49 / 0.47 / 0.48 | 0.47 | 2 /yr |
| 30 km (17 000 km2) | 0.35 / 0.27 / 0.24 | 0.24 | 4 /yr |
| 52 km (50 000 km2, the 100-d kernel) | 0.31 / 0.19 / 0.10 | 0.10 | 8 /yr |
| 80 km (120 000 km2) | 0.30 / 0.18 / 0.05 | 0.04 | 11 /yr |

How a box-only deficit relaxes with fixed ranges:
- **Two stages.** A fast stage on the crossing time of days: F falls to about 0.5 of the deficit
  within 6-10 d and reaches the plateau within 2-8 weeks. Then the plateau.
- **The plateau.** It is E[P(in square | centre)] over the animals in the square, i.e. about
  box / range. This share is never refilled unless ranges shift.
- **The slow stage.** It is set by how fast ranges move.

The measured anchors say ranges move fast at the square's scale:
- In the tags, a travel bout (U or D, 19 % of days) starts every 6.9 d on average. Each one moves the
  animal 32-57 km/d, i.e. about one square side per day [D from Stalder].
- The footprint grows from ~5 400 km2 (30-d ARS segments) to ~50 000 km2 (100 d), and the median
  maximum displacement is ~290 km in 100 d. Ranges are not fixed beyond about a month.
- Slower components that remain:
  - the seasonal westward drift of the group median, ~180 km in ~6 months (~1 km/d). The spring
    median largely marks the Skagen tagging site (tagging bias, `../Tumlarnas vinter/evidence.md`
    1.1), so this drift is an order of magnitude, not a measurement;
  - annual returns to the tagging area (6 males within 50 km after ~372 d).

The patch-resident walker is the measured version of "home ranges that shift". It relocates its
patch at 0.145 travel bouts/d (53/yr) and gives k_c 78/yr, k_int 35/yr.

If ranges were truly fixed for a season [J, not supported by the tags beyond about a month]:
- Fast stage: lambda ~ 40-60 /yr.
- Slow stage: the residual 0.1-0.5 of the deficit relaxes at the range-shift rate, ~2-6 /yr. For
  that, a ~1 km/d drift carries a range centre one square-plus-range-width (100-200 km) in 3-6
  months.
- k_int: 2-11 /yr.

Time share in the square: take an animal with a Gaussian range whose 95 % area is H km2 (sd =
sqrt(H / 18.8)), centred on the square. It spends (erf(30 / (sd sqrt 2)))^2 of its time in the
square [D]:
- ~0.19 for H = 50 000 km2;
- ~0.84 for H = 5 400 km2.

Averaged over all ranges that overlap the square, this is the plateau column above (0.04-0.47).
That time share is a fraction, not a rate. Turnover comes from how often visits start and end. Visits
last days (<T> ~ 4-6 d for every walker type above).

---------------------------------------------------------------------------------------------------

## 5. Candidate k and recommendation [J on D]

### 5.1 The two rates first asked for

- **Continuum (diffusion, absorbing edges).**
  - <T> = 0.03514 L^2/D, so 1/<T> = 28.45 D/L^2.
  - lambda_1 = 2 pi^2 D/L^2 = 19.74 D/L^2.
  - 1/<T> = 1.44 lambda_1; lambda_1 <T> = 0.694.
- **Daily walkers built from the measured steps.**
  - 1/<T> = 85-105 /yr and lambda_1 = 78-114 /yr; the ratio is ~0.9-1.1.
  - The continuum ratio does not hold here: a porpoise leaves the 60 km square in one or two daily
    moves.
  - Calibrated walker: <T> = 3.9 d, so k_a = 94 /yr and lambda_1 = 94 /yr. <T> is an upper bound,
    because exits are checked daily.
  - 24 Skagen tracks individually: k_a = 103 /yr, lambda_1 = 94 /yr.

### 5.2 All candidates

| Rate | Meaning | Calibrated walker | Skagen tracks individually | Range over plausible walkers |
|---|---|---|---|---|
| k_a = 1/<T> | gross turnover of individuals; mean stay <= ~3.5-4 d | 94 /yr | 103 | 64-105 |
| lambda_1 | decay of box content if the outside were perfectly mixed (absorbing edges) | 94 /yr | 94 | 61-114 |
| k_c | e-fold of a box-only deficit with returns (pulses) | 78 /yr | 93 | 39-93 |
| k_int (90 / 365 / 730 d) | steady deficit under a sustained in-box difference lasting that long | 44 / 35 / 32 /yr | 47 / 37 / 34 | 38-52 / 30-43 / 27-40 (resident animals: 3-17) |

F(t) of the calibrated walker (share of a box-only deficit still in the square):

| Day | 1 | 3 | 7 | 14 | 30 | 60 | 90 | 180 | 365 |
|---|---|---|---|---|---|---|---|---|---|
| F | 0.70 | 0.47 | 0.28 | 0.15 | 0.065 | 0.028 | 0.018 | 0.008 | 0.004 |

### 5.3 Recommendation

The right k depends on how long the in-box difference lasts:
- **Short pulses (days to weeks):** k ~ 80-90 /yr.
- **Persistent in-box differences in food or mortality over a season to a year:** k ~ 35-45 /yr.

For a relaxation of the box total towards the survey density, this gives **k ~ 40 /yr, range 30-90
/yr**. The range stays open below 30 /yr only if the square's animals were residents like the
Wadden Sea animals (3-17 /yr). The Skagen-tagged tracks are not.

Why not k_a or lambda_1:
- The relaxation term multiplies (target - total), so what matters is how fast a deficit or surplus
  in the square disappears, not how fast individuals change.
- Animals return, so k_a and lambda_1 (~95-100 /yr) overstate it.
- F(t) is not exponential: half-time 3 d, then a ~1/t tail. A single k cannot match both the first
  weeks (k_c) and the long-run level under a persistent difference (k_int).
- The second sets the box total over seasons and years.

Per 6 h tick: 1 - exp(-40/1460) = 2.7 % of (target - total), or 5.2 % at k = 78 [D].

Why the calibrated patch walker:
- It is built from Stalder's state-space steps, which are free of the Argos-error inflation in the
  18-20 km/d raw rates.
- It is consistent with three SR705 tag medians, without using any model output. This is a
  consistency check, not independent validation: one median is matched by construction, one
  selected b_D, and only cumulative distance is unfitted (12 % low; see 4.2).
- It contains the measured large-scale relocation.

What could move the value (k_int at one year):
- Unknown bout lengths: 30-36 /yr across b_D 1-5 d.
- Step-length scaling to the Argos 18 km/d: 43 /yr.
- Per-animal mode shares for the Skagen tracks: 36-37 /yr.
- Resident individuals: lower (see 4.4).
- Memory-guided returns, not represented: lower.
- The Skagerrak's coastline and the Norwegian Trench edge, not represented. They channel movement
  and could shorten or lengthen stays [J].

Every walker that reproduces the tags' 100-day spread gives k_c > 60 /yr and k_int(1 yr) > 30 /yr.
The lower values need animals that stay in one area for months (residents, or fixed ranges).

---------------------------------------------------------------------------------------------------

## 6. Gaps

- No individual-level residence or first-passage analysis exists for Skagerrak or North Sea tags at
  the 10^3-10^4 km2 scale. The calculation above stands in for one.
- Bout lengths of the directed and uncertain modes are not published (Stalder gives shares and step
  distributions only). Scanned 1-5 d.
- The SR705 tag medians are figure reads from boxplots. No tabulated values were found in SR705 or
  the TRACE.
- Read & Westgate 1997 is closed access; its daily movement numbers are secondary.
- No array-scale acoustic occupancy data for the Skagerrak.
- Tagged animals are pound-net bycatch at Skagen: mostly immature males, a single mature female in
  the Sveegaard 2011 Skagerrak group. Immatures range up to four times wider, so a mature-female
  exchange rate may be lower [J].
- Not read: van Beest et al. 2025, Biol Conserv 302:111009 (downloaded; habitat suitability from
  111 tags; no movement rates sought). Edren et al. 2010 and Teilmann et al. 2013 were not
  retrieved.

---------------------------------------------------------------------------------------------------

## Sources

- Stalder D, van Beest FM, Sveegaard S, Dietz R, Teilmann J, Nabe-Nielsen J (2020) Influence of
  environmental variability on harbour porpoise movement. Mar Ecol Prog Ser 648:207-219.
  doi:10.3354/meps13412. https://pure.au.dk/ws/files/227473046/m648p207.pdf ; supplement
  https://www.int-res.com/articles/suppl/m648p207_supp.pdf
- Nielsen NH, Teilmann J, Sveegaard S, Hansen RG, Sinding MHS, Dietz R, Heide-Jorgensen MP (2018)
  Oceanic movements, site fidelity and deep diving in harbour porpoises from Greenland show limited
  similarities to animals from the North Sea. Mar Ecol Prog Ser 597:259-272. doi:10.3354/meps12588.
  https://www.int-res.com/articles/meps2018/597/m597p259.pdf
- Sveegaard S, Teilmann J, Tougaard J, Dietz R, Mouritsen KN, Desportes G, Siebert U (2011)
  High-density areas for harbor porpoises (Phocoena phocoena) identified by satellite tracking. Mar
  Mamm Sci 27:230-246. doi:10.1111/j.1748-7692.2010.00379.x (local copy in ../Tumlarnas vinter/papers)
- Sveegaard S (2011) Spatial and temporal distribution of harbour porpoises in relation to their prey.
  PhD thesis, Aarhus University / NERI (local copy in ../Fiskgrupper i rutan/data/top_predators).
- Sveegaard S, Nabe-Nielsen J, Teilmann J (2018) Marsvins udbredelse og status for de marine
  habitatomrader i danske farvande. DCE Videnskabelig rapport 284 (local copy in
  ../Tumlarnas vinter/papers).
- Cordier A, Gallagher CA, Weller F, Nabe-Nielsen J (2026) Calibration of DEPONS 4.0. DCE Scientific
  Report 705. https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Videnskabelige_rapporter_700-800/SR705.pdf
- Nabe-Nielsen J et al. DEPONS 3.2 TRACE document (2026-02-05).
  https://github.com/jacobnabe/DEPONS/raw/master/DEPONS%203.2%20TRACE-2026-02-05.pdf
- van Beest FM, Teilmann J, Dietz R, Galatius A, Mikkelsen L, Stalder D, Sveegaard S, Nabe-Nielsen J
  (2018a) Environmental drivers of harbour porpoise fine-scale movements. Mar Biol 165:95.
  doi:10.1007/s00227-018-3346-7. Europe PMC PMC5924767.
- van Beest FM, Teilmann J, Hermannsen L, Galatius A, Mikkelsen L, Sveegaard S, Balle JD, Dietz R,
  Nabe-Nielsen J (2018b) Fine-scale movement responses of free-ranging harbour porpoises to capture,
  tagging and short-term noise pulses from a single airgun. R Soc Open Sci 5:170110.
  doi:10.1098/rsos.170110. Europe PMC PMC5792866.
- Teilmann J, Sveegaard S, Dietz R, Petersen IK, Berggren P, Desportes G (2008) High density areas for
  harbour porpoises in Danish waters. NERI Technical Report 657. https://www.dmu.dk/Pub/FR657.pdf
- Hansen RG, Sveegaard S, Dietz R, Teilmann J (2025) The use of Scandinavian marine waters/marine
  waters of Halland by harbour porpoises in time and space. DCE Scientific Report 677.
  https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Videnskabelige_rapporter_600-699/SR677.pdf
- Johnston DW, Westgate AJ, Read AJ (2005) Effects of fine-scale oceanographic features on the
  distribution and movements of harbour porpoises Phocoena phocoena in the Bay of Fundy. Mar Ecol
  Prog Ser 295:279-293. doi:10.3354/meps295279.
  https://www.int-res.com/articles/meps2005/295/m295p279.pdf
- Read AJ, Westgate AJ (1997) Monitoring the movements of harbour porpoises (Phocoena phocoena) with
  satellite telemetry. Mar Biol 130:315-322. doi:10.1007/s002270050251 (not read; [A]/[S]).
- Gilles A et al. (2023) SCANS-IV final report (density of block NS-L; via
  ../Bärförmåga för säl och tumlare/porpoises.md).
