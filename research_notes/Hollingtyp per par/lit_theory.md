# Holling type per pair: theory and literature

Scope: theory and literature on when a predator-prey pair in this engine should carry a Type III
response instead of the default Type II with shared handling. Research only. No library or code
change is proposed here. Date: 2026-11-26.

Tags:
- [F] full text read in this session, or a full text cached and read earlier in the project (named).
- [A] abstract only.
- [S] secondary: another paper's account, a search-engine summary, or metadata only. Never quoted.
- [D] derivation in this note.
- [J] judgement.

Quotes are verbatim and come only from full texts or untruncated abstracts.

Exponent convention used throughout [D]. A pair's per-tonne encounter term is lambda = a B^q, and
q is the TOTAL exponent: q = 1 is Type II and q = 2 is the engine's Type III. This is the same
quantity as Real's theta and the "Hill exponent h" of Kalinkat et al. 2023, who note it is "often
modeled as h= q + 1" [F]. In that alternative convention q = 0 is Type II, so a reported
"q = 0.2" means a total exponent of 1.2. Every exponent below is the total one.

Engine notation (from the brief and `lib/environments/ecosystem_env/interactions.py`):
- `multi_prey_rate`: f_j = p_j lambda_j / (1 + sum_k p_k h_k lambda_k + w B_P), with
  lambda_j = a_j B_j or a_j B_j^2.
- B_j in the Type III term is the VISIBLE, accessible biomass, after the refuge's accessible rows,
  `apply_pair_access` and `_stage_visible`. The whole of it is squared (`predation.py` lines 28-97).
- Type III pairs in the library today:
  - zooplankton -> phytoplankton and zooplankton -> microzooplankton (sections 178, 202);
  - seals -> planktivorous_fish (section 166).
  All three predators have a learned p.

---

## Q1. Multi-prey with shared handling: Type II, Type III and switching

### Derivation [D]

With a common denominator D = 1 + sum_k p_k h_k a_k B_k^{q_k} + w B_P:

    f_i / f_j = (p_i a_i / p_j a_j) * B_i^{q_i} / B_j^{q_j}
    ln(f_i/f_j) = ln(p_i a_i / p_j a_j) + q_i ln B_i - q_j ln B_j

The handling and interference terms cancel exactly, so shared handling changes no diet ratio.
Murdoch's / Greenwood-Elton's form is ln(f_i/f_j) = c + b ln(B_i/B_j); Rindorf et al. 2006 (eq. 1-2,
9) write it this way [F]. The two forms match only when q_i = q_j = q and p is fixed, giving b = q.

Consequences:
1. Two Type II prey give b = 1 (no switching), whatever h, w and the cell's saturation are. Two
   Type III prey give b = 2. That is exactly the upper limit van Leeuwen et al. 2013 derive for
   prey-similarity switching: "the theory predicts an upper limit of 2 for the exponent of such power
   laws" [A].
2. A Type III prey against a Type II prey has no single b. The log-ratio has slope 2 in ln B_i and
   slope 1 in ln B_j, so the measured "b" depends on which density varied in the data.
3. To get b = 1.2-1.5 per pair, either:
   - set q = 1.2-1.5 on both prey (the Hill / Real form; Smout et al. 2010 fit exactly this MSFR,
     F_i = a_i N_i^{m_i} / (1 + sum_j a_j t_j N_j^{m_j}) [F]); or
   - use the threshold form of Q2, lambda = a B^2/(B + B0). Its local exponent is
     d ln lambda / d ln B = 1 + B0/(B + B0), so b = 1.2-1.5 holds where B is about 1-4 x B0.
     It is not a constant.
4. Negative switching (b < 1) cannot come from a per-pair exponent in {1, 2}, because the common
   denominator cancels.
   - A per-pair q < 1 would give a per-capita risk a B^{q-1} that diverges as B -> 0. That is
     non-physical at encounter scale, since an individual's risk cannot exceed the clearance its
     predator physically achieves [D].
   - Measured b < 1 must therefore come from something the per-pair formula does not contain:
     - (a) predators saturated in different patches. Pooling stomachs from places where different
       prey dominate flattens the diet ratio. This is Chesson's (1984) pooling artefact (via
       Rindorf et al. 2006 [F]) and Rindorf & Gislason's patchiness explanation (Q3).
     - (b) prey vulnerability falling with density (larger schools).
     - (c) satiation at high relative abundance, Kempf et al.'s "early saturation effect" [F].
   - A two-cell example [D]. Prey i sits only in cell 1 and prey j only in cell 2, and predators are
     spread evenly. Cell 1 predators saturate on i (intake about 1/h_i) while cell 2 predators eat j
     at about a_j B_j. Doubling B_i barely raises the regional f_i, so the regional b on i falls
     below 1. Each cell is a plain Type II with b = 1.
   - So an engine with Type II pairs and explicit space can produce Rindorf's regional negative
     switching as an emergent property. A per-pair term cannot, and should not try to.

### Literature

- Murdoch 1969 defined switching [A]: "In switching, the number of attacks upon a species is
  disproportionately large when the species is abundant relative to other prey, and
  disproportionately small when the species is relatively rare."
- Rindorf, Gislason & Lewy 2006: about 36 000 stomachs, relative diet against relative trawl catch
  per ICES rectangle ("30 x 30 nautical miles") [F].
  - Estimated b (Table 1) were 0.145-0.350 across six reference prey groups. The 95 % confidence
    limits spanned 0.081-0.390. "Prey preference is a decreasing function of the relative density
    of the prey (negative prey switching), in particular for large cod (40 to 100 cm)" [A].
  - On scale: "In our study, the scale was far greater than the perceptive abilities of the
    predators, and it is unlikely that all prey were available to all predators" [F].
  - b rose with stomach sample size (slope 0.091 per ln stomachs for Norway pout). The authors
    attribute this to stomach capacity, not to Chesson's pooling artefact [F].
- Kempf, Floeter & Temming 2008 reanalysed the same North Sea data with overlap made explicit [F]:
  - "The refuge was caused by active prey-switching behaviour of the predators, and also by a
    passive change in the availability of prey due to changes in predator-prey overlap associated
    with changes in the prey abundance."
  - The Type III effect exists "on the population level only".
  - "This early saturation effect may has caused the observation of negative prey switching in
    former analyses (e.g. Larsen & Gislason 1992, Rindorf et al. 1998)."
- Gentleman et al. 2003, a classification of multi-resource responses [F]:
  - The engine's Type III pair is their Class 2 "Sigmoidal I" (Disk equation with a = cN), i.e.
    PASSIVE switching that follows from the single-resource responses.
  - Their "Sigmoidal II" (a = fN/(1 + gN), from Chesson 1983) is the threshold form of Q2.
  - On the two passive sigmoid forms: "these models assume feeding can be sub-optimal when m_i
    (h_i) are resource-dependent and resource densities are high" [F]. They also "assume there is
    a nutritional cost to selecting among functionally equivalent resources" [F].
  - Class 3 (active switching, e.g. Fasham et al. 1990's proportion-based form) "demonstrated
    sub-optimal feeding over wider ranges of resource densities, including when resources were of
    equal quality" [F].
  - Abstract: "Certain formulations are further shown to exhibit anomalous dynamics such as
    negative switching and sub-optimal feeding" [F].
- van Leeuwen et al. 2013 [F]:
  - The "common sense" condition: "if a single prey population were arbitrarily split into two
    equivalent groups, some heuristically derived models would predict the predator to switch
    between these two arbitrary subpopulations of the same species."
  - "(5) Predators foraging on more prey species will show less pronounced prey switching than
    predators foraging on fewer prey species, thus providing a natural explanation for the known
    difficulties of observing prey switching in the field" [A].
- Morozov & Petrovskii 2013 [F]:
  - "none of the existing multi-prey functional responses with switching behavior satisfies all
    basic Rules (i)-(vi)".
  - Rule (vi): "Use of Holling type III to describe pairwise predator-prey interactions should be
    avoided unless it is carefully documented and justified", and "unless there is a clear argument
    supporting the use of Holling type III, Holling type II should be used."
- Smout et al. 2010, hen harrier MSFR, Bayesian [F]:
  - "the estimate of m was 1.09, implying a weakly sigmoidal FR" (single species).
  - With the MSFR there is "0.56 probability that a predator pit exists when the density of
    alternative prey is low, but this probability is reduced to 0.06 at intermediate densities".
  - Context: field consumption against regional prey indices.
- Ransijn et al. 2021, harbour porpoise MSFR on NS-IBTS indices in a foraging buffer: best model
  Type III, m = 1.5 [F, read in research_notes/"Tumlarens byten"/evidence.md]. Prey availability
  there was a survey index at regional scale, so overlap and catchability are inside the a_i and m.
- Not read: Murdoch 1973, Oaten & Murdoch 1975, van Leeuwen et al. 2007, Asseburg et al. 2006
  (metadata only). Chesson 1983 [A] relates the Manly-Chesson preference measure to attack rates.

### Consequences for a per-pair choice in this engine [J]

- Per-pair Type III is a coarse switching device:
  - it fixes b at exactly 2 between two Type III prey and leaves no single b against a Type II prey;
  - it violates the splitting rule (Q2).
- The b values measured for North Sea gadoids on fish are < 1, and they were measured at rectangle
  scale. Kempf shows that overlap explains most of the population-level Type III. The engine
  resolves overlap explicitly, so neither number transfers as a per-pair exponent.
- For fixed-attack fish pairs, Type II is the consistent choice. Whether the engine's emergent
  regional b resembles Rindorf's 0.15-0.35 is a diagnostic to run on probe output: per-cell diets
  pooled to rectangle-sized blocks. It is not a parameter.

---

## Q2. Generalised forms: Hill exponent versus threshold forms

### Forms [D]

| Form | lambda(B) | Low B | High B | Parameters |
|---|---|---|---|---|
| Type II (Disk) | a B | a B | a B | a |
| Engine Type III (Gentleman "Sigmoidal I") | a3 B^2 | a3 B^2 | a3 B^2 | a3 per (t/km2)^2 |
| Hill / Real | a_q B^q | same | same | a_q in units that depend on q, plus q |
| Threshold-perception (Gentleman "Sigmoidal II", Chesson 1983; ERSEM) | a B * B/(B + B0) | (a/B0) B^2 | a B | a (linear clearance), B0 (t/km2) |
| Hard threshold (Gentleman Table 1E) | a max(B - t, 0) | 0 below t | a (B - t) | a, t |

- Only the threshold-perception form keeps the measured linear clearance a at high density and
  puts the whole sigmoid in one interpretable density, B0. At B = B0 clearance is a/2.
- In Gentleman's Table 3a "Sigmoidal II", a# = f N/(1 + g N) is the same form with a = f/g and
  B0 = 1/g [F].

Why the engine's pure a3 B^2 is awkward [D]:
1. Its clearance a3 B equals an encounter-derived linear a only at B* = a/a3. Above B* it EXCEEDS
   the physical encounter clearance: the reaction-distance and swim-speed product set in section 220
   is a ceiling on clearance, not a low-density value. The engine's a values are derived that way.
2. a3 has units per (t/km2)^2. Any change of density scale, such as a new biomass unit, a different
   reference layer depth or a re-gridding that changes how the prey's tonnes are spread, rescales
   a3 as the square of the scale. A linear a rescales only as the first power. The numerical a3
   value therefore carries no transferable meaning without its reference density.
3. Splitting a prey group into two equal Type III halves halves the low-density intake:
   2 a3 (B/2)^2 = a3 B^2 / 2. This is Morozov & Petrovskii's Rule (iv) and van Leeuwen's "common
   sense" condition. It matters here because the FGs are lumps, e.g. "planktivores" = herring +
   pout + sprat.
4. The squared biomass is the visible, accessible biomass. A pair share f therefore enters as f^2
   (a f^2 B^2), and the same holds for the infauna refuge's exposed share and a visibility floor.
   A refuge already represented explicitly is then counted twice in the low-density term. The
   threshold form counts it once at high density, and B0 can be defined on accessible tonnes.

### ERSEM [F]

Butenschön et al. 2016 sum each prey as fpr x psi x psi/(psi + h_min), "where fpr are the food
preferences and hmin is a food half-saturation constant reflecting the detection capacity of
predator chi of individual prey types". Total uptake is then Michaelis-Menten in that sum.

This is the threshold-perception form per prey inside a Type II on total food. The engine's grazing
NDMs already use it (`food_threshold`, `ndm_grazing_rate`: perceived prey F F/(F + F0)).

Ivlev-squared: Gentleman's Table 1 lists Ivlev (Type 2) and Mayzaud & Poulet's Modified-Ivlev
(sigmoid at low N, never saturating) [F]. Neither has a parameter that is a measured linear
clearance.

### Empirical ranges

- Frequency. Kalinkat et al. 2023 [F]:
  - "the proportion of H3 is generally below ~15%" in earlier reviews.
  - Of 107 Type III studies, laboratory studies were 82 %.
  - "In most cases, the H3 was simply the better statistical fit, and mechanisms were minimally
    discussed."
  - "Experimental arenas for terrestrial organisms often provide refuges, which may generate H3
    (e.g., Vucic-Pestic et al., 2010a,b)."
- Theory sensitivity (Kalinkat et al. 2023, Fig. 1E-F re-analyses) [F]:
  - In a three-species food chain, "regular cycles occur first (θ ≈ 1.02), followed by stable
    equilibrium dynamics (θ ≈ 1.04".
  - In a 10-species web (Williams & Martinez 2004), richness rises to a plateau and may fall again
    for extreme s-shapes (theta ~ 2.2).
  - Williams & Martinez 2004 itself was not read. The often-cited "Hill exponent 1.2 stabilises
    food webs" is [S], unverified here.
  - Rall et al. 2008 [A]: "Consumer-resource systems with a type III or BDA functional response are
    highly robust against accelerated oscillations due to enrichment". The engine already has BDA
    interference w.
- Body-mass trend:
  - Kalinkat et al. 2013 [A], arthropods: "gradual shifts from type-II predation of small predators
    on equally sized prey to type-III functional-responses of large predators on small prey".
  - Novak, Coblentz & DeLong (bioRxiv preprint 2024/2025, 2 591 FoRAGE datasets) [F]:
    - The symbol of the shape exponent, and the inequality signs next to it, were lost in text
      extraction. The context identifies it as the generalised (Type III) shape exponent.
    - Read as reconstructed: roughly 90 % of datasets had a fitted shape exponent of at most about
      2.
    - log2(shape exponent) = 0.26 + 0.06 log10(PPMR), "of similarly poor predictive" value (R2
      about 0.02 for the companion regression on n).
    - [D] The regression implies a shape exponent of about 1.2 at PPMR 1 and about 1.4 at PPMR
      10^4, provided the exponent is the total one. The preprint's convention was not checked.
- Fish:
  - Rindorf & Gislason 2005, whiting on clupeids and gadoids at five North Sea sites [F, cached
    postprint in research_notes/"Attackrater ur mötesteori"/data/gap_validation/rindorf2005/]:
    - "The intake of most prey types was well described by a type II (decelerating) response,
      although in some cases a type III (sigmoid) response provided a slightly better fit."
    - Herring: "the value of [the exponent] was quite low (<=1.8) and the response was only slightly
      different from a type II response."
    - The authors argue that schooling "should hence lead to a decrease in vulnerability of the
      individual prey with prey density and a type II rather than a type III response."
  - Brachvogel et al. 2013 (Mar Biol 160:465), juvenile herring and sprat on copepods and Artemia:
    Type II for both prey [S, search summary only].
  - No compilation of q for marine fish was found.
- Copepods:
  - Kiørboe et al. 2018 [A]: "Optimal foraging theory predicts that such responses result in a type
    II functional response for passive foragers and a type III response for active foragers", and
    "A survey of the literature similarly finds consistent type II response in ambush feeding
    copepods, but variable (II or III) responses in active feeders."
  - Gentleman's Table 1 lists Frost (1975), Ohman (1984), Wickham (1995) and Gismervik & Andersen
    (1997) as empirical Type 3 (Sigmoidal I) fits [F, listing only]. It lists Mullin et al. 1975,
    Reeve 1977 and others under Threshold.
  - Morozov & Petrovskii 2013 [F]: "a large number of laboratory experiments prove non-sigmoid
    Holling types I or II functional responses for zooplankton grazers ... particularly true for
    ... microzooplankton".

### Consequences for a per-pair choice in this engine [J]

- If any pair needs a sigmoid, the threshold-perception form, lambda = a B_vis^2/(B_vis + B0), is
  the right one:
  - a stays the encounter-derived clearance;
  - B0 is the one new number, and it must be measured (a feeding threshold, a detection limit, a
    refuge capacity, or the density where effort drops);
  - it is invariant to the biomass unit at high density and saturates at the physical clearance;
  - its low-density limit a/B0 is invariant to splitting only if B0 scales with the split. That
    rule should be stated when B0 is set.
- The pure a B^2 form should not be used for new pairs.
- The three existing Type III pairs carry a3 values derived from stated half-saturations (library
  comments: 1/sqrt(a h)). They could be re-expressed as threshold forms with the same
  half-saturation if a measured B0 exists.

---

## Q3. Scale: does a regional or laboratory Type III transfer to a 1 km2, 6 h cell?

### Literature

- Englund & Leonardsson 2008, Baltic benthic predator-prey, scale-transition theory [A]:
  "Laboratory data overestimated consumption at high prey densities, whereas predictions based on
  local scale data tallied closely with consumption observed at the regional scale."
  - The local scale there is 0.1 m2 stomach and density pairs; the regional scale is 300 km2.
  - The regional response also differed between rising and falling prey density, because predator
    and prey densities and their covariance oscillate [A].
- Kempf et al. 2008 [F]: the population-level Type III was largely "caused to a large extent by a
  passive change in the availability of the prey due to" overlap changes, with overlap computed per
  ICES rectangle over the North Sea roundfish areas.
- Rindorf & Gislason 2005 (site scale, hauls every 4 h over 48-72 h) [F]: the multispecies Type II
  gave "very poor fits". The authors explain it by schooling-prey patchiness: "predators which
  overlapped with the prey became saturated while predators in other areas fed on other prey."
- Morozov 2010 (JTB 265:45) [S, abstract summary only] and Morozov & Arashkevich 2008 (MMNP 3:131)
  [S]: vertical heterogeneity of food plus food-dependent vertical movement makes the
  community-level zooplankton response sigmoid while the local (layer) response is not.
- Kalinkat et al. 2023 [F]: arena refuges and arena size and edges alter lab estimates. Arena size
  "lead[s] to a concentration of consumers and resources at the arena edges ..., increasing foraging
  rates and altering parameter estimates."
- Not read beyond metadata: Melbourne & Chesson 2006 (scale transition with field data), Chesson
  (scale-transition reviews), Pitchford & Brindley 2001 (prey patchiness and larval fish).

### Derivation: sub-cell patchiness under Type II [D]

Let prey density inside the cell be B s(x), with spatial mean of s = 1. Predators are spread evenly
within the cell (the engine's assumption), with one prey for clarity. Single-prey Type II gives
f(B) = a B/(1 + a h B), and the cell-mean intake is F(B) = E_x[ f(B s(x)) ].

1. Jensen. f is concave, so F(B) <= f(B). To second order,
   F(B) ~ f(B) + (1/2) f''(B) B^2 Var(s), with f'' = -2 a^2 h/(1 + a h B)^3.
   Patchiness LOWERS the cell-mean intake at intermediate density. At low density F -> a B (linear,
   unchanged); at high density F -> 1/h. F is a mean of concave functions, so it stays concave:
   still Type II, with a larger effective half-saturation. No sigmoid appears.
2. Patches of fixed internal density B_p covering a share phi of the cell, so B = phi B_p and phi
   rises with abundance:
   F(B) = phi a B_p/(1 + a h B_p) = B * a/(1 + a h B_p).
   This is LINEAR in B (Type I) with clearance cut by a constant 1/(1 + a h B_p) until phi = 1.
   It is a constant reduction of a, not a sigmoid.
3. A sigmoid at cell scale needs predator-prey co-location within the cell to INCREASE with prey
   abundance. That happens if:
   - predators aggregate on prey patches only when the patches are dense (Hassell-type aggregative
     response, Kempf's overlap);
   - a fixed number of prey sit in a refuge, B_vulnerable = max(B - B_ref, 0) (Gentleman's
     Threshold); or
   - predators stop searching at low density (an effort response).
   The scale-transition correction is then a covariance term,
   F ~ f(B) + (1/2) f'' Var + Cov(P(x)/mean P, f'(B) B s(x)) [D, Chesson's first-order form].
   It is positive and rises with abundance only if the covariance does.
4. The opposite limit: predators that cross many patches within a tick. A predator whose 6 h
   search path crosses many prey patches meets the path-averaged density, which is the cell mean.
   The disc equation then holds on B itself with no Jensen penalty.
   - Case 1 applies to predators that stay within one patch for the tick (resting, or confined by
     their encounter frame).
   - Real fish lie between the two limits. Neither limit gives a sigmoid.
5. Under the engine's Type III the sign of Jensen reverses. f ~ a3 B^2 is convex at low B, so
   F(B) ~ a3 B^2 E[s^2] = a3 B^2 (1 + CV_s^2). Sub-cell patchiness RAISES low-density intake and
   erodes the refuge the Type III was meant to provide.

Time scale: a field functional response from stomachs integrates feeding over about a day and
includes digestion. The engine's 6 h tick and its reserve-room cap carry satiation separately, so a
field plateau must not also be put into h [J; cf. Rindorf & Gislason's plateaus at 6-20 % of maximum
ration].

### Consequences for a per-pair choice in this engine [J]

- A Type III fitted at stock or regional scale has overlap, aggregation and catchability folded
  into its exponent (Kempf, Ransijn, Smout and Rindorf all used survey indices). The engine
  computes overlap explicitly from learned movement between 1 km cells, so importing such an
  exponent double-counts overlap.
- A Type III from a lab arena carries the arena's refuge and edges. It transfers only if the same
  structural refuge exists inside a 1 km2 cell AND is not already one of the engine's explicit
  refuges (infauna refuge, accessible fractions, hide floors, depth access, burrows).
- Sub-cell patchiness that the engine does not resolve (krill swarms, herring schools) is NOT a
  reason for Type III. Under Type II it lowers intake at intermediate density (case 1) or scales
  clearance down (case 2), and both act as a constant or saturating reduction on a.
- The engine already applies such reductions as schooling factors and depth-access tables. A
  sigmoid is justified only by evidence that within-cell co-location grows with prey density at
  the 1 km / 6 h scale.

---

## Q4. Adaptive diet choice versus Type III

### Derivation: the engine's own optimal p [D]

The energy intake rate per foraging tonne is R(p) = sum_j p_j e_j lambda_j / D, with
D = 1 + sum_k p_k h_k lambda_k + w B_P. Then

    dR/dp_j = lambda_j h_j (e_j/h_j - R) / D

so R is linear-fractional in each p_j:
- p_j = 1 if e_j/h_j > R;
- p_j = 0 if e_j/h_j < R;
- p_j is indifferent at equality.

This is Charnov's (1976) zero-one rule in the engine's notation. Including prey j depends on the
densities of MORE profitable prey through R, never on B_j itself.

- Two prey with e_1/h_1 > e_2/h_2: drop prey 2 when e_1 lambda_1/(1 + h_1 lambda_1 + w B_P) >
  e_2/h_2. With w = 0 and lambda_1 = a_1 B_1 that gives B_1* = e_2/(a_1 (e_1 h_2 - e_2 h_1)).
- Optimal diet choice is a step switch in prey 2's mortality, triggered by prey 1's density. It is
  not a sigmoid in prey 2's own density.
- At population level, predators pile up at the threshold. Krivan 1996 (TPB 49:265) and van Baalen
  et al. 2001 (Am Nat 157:512) treat these partial-preference dynamics and their stabilising and
  persistence consequences [S, metadata only, not read here].

Equal profitability [D]. In the engine h_j = E_j/ceiling, so e_j/h_j = ceiling (times the pair's
assimilation factor) for every prey of a predator, except the benthivores, whose ceiling is
prey-specific (section 223.28). Then R = ceiling x (sum p h lambda)/(D) < ceiling = e_j/h_j always.
Every prey is always included: p_j = 1 is optimal at every density. Optimal diet theory therefore
predicts NO diet switching for equal E/h, which is the engine's `attack_choice: fixed` set on the
fish.

Effort. Every decision maker also learns the foraging time T against its feeding cost. When total
intake per unit T falls below the cost, T should fall. That is the low-food effort reduction:
- Hassell et al. 1977 via Kalinkat 2023 [F]: "it is energetically inefficient to continue foraging
  with the same effort at low resource densities";
- Kiørboe et al. 2018 [A]: active copepods "modify its foraging effort in response to prey density
  and predation risk".
It acts on TOTAL food. It produces a sigmoid on a single prey only when that prey is the whole diet.

### Literature

- Rindorf et al. 2006 [F] note that predators with "adaptive diet selection (Abrams 1999) or optimal
  foraging strategies (van Baalen et al. 2001)" need not be stabilising.
- Abrams & Matsuda 1993 [S] show that adaptive predator and prey behaviour can produce negative
  switching.
- Kalinkat et al. 2023 [F]: "two single-resource-H3 combined in a multi-species functional response
  framework might lead to patterns that look like prey switching". Conversely, field switching does
  not prove a single-prey H3.

### Consequences for a per-pair choice in this engine [J]

- The equal-E/h result covers every predator except the benthivores. That includes the learned-p
  predators: zooplankton, porpoises and seals.
  - For the mammals' fish prey, `prey_includes_reserve` takes the prey's quality at a static
    reference fill, so e/h does not vary with the prey's fill.
  - On the rate criterion their learned p should therefore converge to 1 and supply NO diet
    switching.
- The learned machinery that does overlap with a Type III pair is:
  - T (effort reduction at low total food);
  - learned movement (aggregation on prey, which supplies the overlap of Kempf's Type III);
  - any diet-fitted exponent (Ransijn's m = 1.5 for porpoises from stomachs already contains
    behaviour and overlap).
  A Type III pair stacked on these double-counts.
- p could still deviate from 1 to spare a prey the group depletes. That is a rollout-long group
  reward, which Charnov's instantaneous rate criterion does not cover [J]. Whether trained policies
  do this is an empirical question about the checkpoints, not something theory predicts.
- If p does respond to density, the pair term multiplies that response:
  b_effective = 2 + d ln(p_i/p_j)/d ln(B_i/B_j).
- A Type III (better, a threshold B0) is not a double count only when it represents a mechanism the
  policy cannot express. Examples:
  - a sensory detection limit (ERSEM's h_min, "detection capacity");
  - a change of feeding MODE that changes a_j itself (suspension against ambush feeding), which p
    and T cannot reproduce;
  - a prey refuge capacity that is not otherwise modelled.
- For fixed-attack fish with equal E/h, theory predicts attack-all with no diet switching. Their
  pairs stay Type II, and only overlap and effort make diets density-dependent.
- The three existing Type III pairs (library comments in `fgconfig/fg_library.yaml`):
  - zooplankton -> phytoplankton (section 202) cites copepods' sigmoid at low food (Frost 1975;
    Kiørboe et al. 1996). a = 0.03 per (t/km2)^2 at 10 m gives a half-saturation 1/sqrt(a h) of
    2.9 t/km2. The stated reasons also include an outcome: Type II grazed the summer mixed layer far
    below A17, and a = 0.01 collapsed a frozen zooplankton's spring.
  - zooplankton -> microzooplankton (section 178) cites a feeding-mode switch (Kiørboe et al. 1996:
    suspension to ambush feeding as ciliates become common), a mechanism p cannot express. Its
    a = 0.1 equals "the Type II clearance 0.05 at 0.5 t/km2". Above 0.5 t/km2 its clearance
    therefore exceeds that Type II clearance, which is the Q2 point 1 defect. The stated reasons
    also include an outcome: with Type II, trained zooplankton grazed the prey to 1e-18.
  - seals -> planktivores (section 166): a = 0.002 is tied to a diet share (seals took 14-24 % at
    that a). No measured reference density is given.
  - In each case the cited mechanism is a candidate for a threshold B0. The values themselves are
    partly outcome- or diet-calibrated. That is an open item, not a verdict [J].

---

## Q5. Type IV, predator confusion and swarming

### Model form

Jeschke & Tollrian 2005 replace the per-attack efficiency epsilon in a steady-state satiation
(Holling-type) equation with a density-dependent one [F]:

    epsilon(x) = (eps_max - eps_min) exp(-eps_s x) + eps_min

Failed attacks also lengthen handling time ("a low attack efficiency [epsilon] leads to a long
handling time [b]" [F]; the Greek symbols are mangled in the extracted text). Abstract [A]: "contrary to common belief, confusion does not necessarily lead to a
dome-shaped functional response. The response can alternatively remain qualitatively unchanged and
be affected only quantitatively."

### Magnitude

- Chaoborus obscuripes on Daphnia obtusa, fitted [F]: eps_max 0.48, eps_min 0.12, eps_s 0.051 per
  prey per 40 ml. Attack efficiency falls by up to a factor of 4 at swarm densities of order one
  prey per ml [D: exp(-0.051 x 40) = 0.13].
- Jeschke & Tollrian 2007 [F]: "predators became confused in 16 of the 25 predator-prey systems
  studied to date. Tactile predators appear to be generally susceptible, whereas visual predators
  are susceptible mainly when their prey is highly agile."
  - Visual predators: confusion in "79% for highly agile prey (N = 14) but only 33% for prey of low
    agility (N = 6)".
  - Daphnia were classed at relative agility about 0.25 against odonate larvae and about 0.1
    against newt larvae. Libellula and Triturus (visual) were not confused.
  - Their Table A1 has no fish predator feeding on swarming zooplankton. The fish rows are fish
    prey, plus a pilchard on ocean skaters.
- Foster et al. 2001 (JEMBE 261:93), Australian salmon on mysid (Paramesopodopsis rufa) swarms:
  groups of six had higher attack success than solitary fish, read as schooling predators reducing
  swarm confusion [S, abstract via search summary; numbers not verified].
- Landeau & Terborgh 1986 and Ioannou et al. 2008: metadata only, not read.
- MAGNITUDE FOR FISH ON KRILL, MYSIDS OR COPEPOD SWARMS: NOT FOUND.

### Consequences for a per-pair choice in this engine [J]

- Confusion acts per ENCOUNTER, as a function of the LOCAL swarm or school density that the
  predator attacks. It does not act on the cell-mean biomass.
- The right engine form is therefore what section 270 already does for fish prey: a factor on a,
  through the per-encounter capture p and a schooling factor F in the periods the prey school. If
  failed attacks cost time, add a matching factor on h.
- A density-dependent a(B_cell) form (Gentleman's Type 4, I = m N/(k + N + b N^2)) is justified
  only if:
  - swarm or school density scales with the cell mean; and
  - there are data for this predator type.
- For visual fish on low-agility zooplankton, the evidence points to weak confusion. No krill or
  mysid swarm value exists to set one.
- Confusion produces a dome or a down-scaled Type II, never a Type III. It is not an argument for
  Type III.

---

## Q6. Stability: when does a pair's shape matter for the prey?

### Derivation [D]

Per-capita predation mortality on prey j from a predator of biomass B_P with foraging time T:

    m_j = B_P T p_j a_j B_j^{q_j - 1} / (1 + sum_k X_k + w B_P),   X_k = p_k h_k a_k B_k^{q_k}

    elasticity  e_j = d ln m_j / d ln B_j = (q_j - 1) - q_j phi_j,
    phi_j = X_j / (1 + sum_k X_k + w B_P)

- phi_j is the share of the predator's time spent handling prey j. With h = E/ceiling it is the
  share of its CEILING ration supplied by prey j.
- Type II: e_j = -phi_j. The pair is depensatory, with strength equal to prey j's share of the
  predator's maximum ration.
- Type III: e_j = 1 - 2 phi_j. It is compensatory while phi_j < 1/2 and depensatory once
  X_j > 1 + sum_{k != j} X_k + w B_P.

"Bycatch" regime: phi_j is small when prey j is a minor item or the predator is far from
saturation. Then m_j is nearly density-independent and the shape is irrelevant. McLellan et al.
2010 [A]: "Allee effects caused by predation on relatively rare secondary prey may not occur because
handling time of the abundant prey dominates the functional response such that secondary prey are
largely 'bycatch.'"

Field values: whiting's intake of any single fish-prey group "in no case exceeded 20% of maximum
daily ration" (Rindorf & Gislason 2005 [F]), so phi is at most about 0.2 and the Type II elasticity
is at most about -0.2 in magnitude. For the benthic pairs, AGENTS.md quotes a field feeding level of
0.22-0.53 of Cmax.

Resident prey with logistic growth r(1 - B/K) and a fixed predator (Type II): the equilibrium is
stable iff r B*/K > m_j phi_j. Since m_j = r(1 - B*/K) at equilibrium, this is
(B*/K)/(1 - B*/K) > phi_j. A prey held far below K by a predator that takes a large share of its
ration from it (phi_j > B*/K) is unstable: the predator pit of Gascoigne & Lipcius.

Gascoigne & Lipcius 2004 [A]: "Predators can create an Allee effect if they have a type I (linear)
or type II (saturating) functional response without a type III (sigmoid) aggregative response, or
vice versa. In addition, predation must be the main driver of prey dynamics, and prey must have
little spatial or temporal refuge from predation."

Open prey: the density is set from outside [D]. Write g for net per-capita growth, I for import and
k for exchange.
- Import: dB/dt = I + (g - m(B)) B. The equilibrium is stable iff
  m(1 - phi_j) > g, i.e. phi_j < (I/B)/m: the import's share of turnover must exceed prey j's share
  of the predator's ration. B can never reach 0 while I > 0, so persistence is guaranteed whatever
  the response shape.
- Relaxation towards an outside density T (open pools, `open_pool.migrate`):
  dB/dt = k(T - B) + (g - m(B)) B. The equilibrium is stable iff k + m(1 - phi_j) > g, and k > g
  suffices.
- Library values (AGENTS.md):
  - krill: k = 20 /yr against g = P/B 2.11 /yr;
  - planktivore adults: k = 36.5 /yr;
  - water column: 12 /yr;
  - mackerel: 0.10 /d.
- The scale of the exchange matters:
  - Krill (open NDM pool) relaxes PER CELL towards its outside density, so k > g secures
    persistence in every cell.
  - The migrating DMs (planktivore and water-column adults, mackerel) relax on the BOX TOTAL.
    Emigrants leave pro rata and immigrants enter at the edge cells. For them k > g secures
    persistence at box level, but not against depletion of an interior cell, where the
    resident-prey condition applies on the time scale of redistribution by movement.
  - The juveniles of staged groups do not migrate. They fall under the import condition, with
    I = `recruit_import`.
- So the pair's shape cannot affect box-level persistence of these groups. It only shifts levels,
  and local patterns, by phi_j-sized amounts.

Not read: Oaten & Murdoch 1975 (Am Nat 109:299), Murdoch & Oaten 1975 (Adv Ecol Res 9:1).

### Consequences for a per-pair choice in this engine [J]

Type II on a pair is harmless for the prey's persistence when any of these hold:
- (a) the prey supplies a small share of the predator's ceiling (phi_j up to about 0.2, as measured
  for whiting on fish);
- (b) the prey is an open pool or migrating window group whose exchange rate exceeds its growth;
- (c) the prey has an import (recruits) whose share of turnover exceeds phi_j.

It matters only for a resident, depletable prey that is a MAJOR item (phi_j large) of a predator
whose density is set by other food. Even then the first fix is the explicit refuges and overlap
already in the engine, not the exponent.

---

## Q7. What major ecosystem models use

- Ecosim (EwE):
  - Consumption follows foraging-arena theory. Prey biomass is split into vulnerable and
    invulnerable pools exchanged at rate v, so consumption saturates in PREDATOR biomass, a
    ratio-dependent effect (Walters et al. 1997; Christensen & Walters 2004) [S, not read here].
  - Switching is an optional "switching power" that adjusts effective search rates with prey
    availability [S, EwE book via search summary].
  - The exact equations and ranges were not verified in this session.
- Atlantis: Audzijonyte et al. 2019 [A] describe a modular model. The menu of functional-response
  options (Holling I, II, III and others) is [S], not verified here.
- OSMOSE: "size-based opportunistic predation" from spatial co-occurrence and predator:prey size
  ratio (Shin & Cury 2004 [A]). Intake is limited by a maximum ingestion, i.e. Type I-like up to
  satiation [S].
- mizer: Scott et al. 2014 [A] describe the package. A Type II "feeding level" on encountered food
  is the standard size-spectrum form [S].
- ERSEM [F]: per prey a perception term psi/(psi + h_min) times psi, then Michaelis-Menten on the
  summed available food: a threshold-sigmoid per prey inside a Type II on total food. Butenschön et
  al. cite Chesson 1983 and Gentleman et al. 2003 for this "type II Michaelis-Menten-type uptake".
- Fasham et al. 1990: a Class 3 "proportion-based" active-switching form, "perhaps the most
  frequently used multiple resource functional response for zooplankton", and sub-optimal at low
  density (Gentleman et al. 2003 [F]).
- NEMURO (Kishi et al. 2007): Ivlev grazing with feeding thresholds and preference switching [S, not
  read].
- Consequences of switching from II to III:
  - Gentleman et al. 2003 [F]: "models are sensitive to the details of these formulations".
  - Fulton, Smith & Johnson 2003 (Ecol Model 169:157), as reported in a search summary [S]: model
    behaviour is more sensitive to the form of the grazing term than to the closure mortality;
    linear responses are unsuitable across loading and harvest scenarios.
  - Rall et al. 2008 [A] and Kalinkat et al. 2023 [F]: Type III or BDA damps enrichment
    oscillations, with an effect visible at total exponents only slightly above 1.
  - Morozov & Petrovskii 2013 [F] warn that a sigmoid grazer "can therefore result in a substantial
    underestimation of the intake rate at low overall biomasses of phytoplankton in models" (a
    line-break hyphen removed).
  - Kempf et al. 2008 [F] end with "models parameterised with Holling type III-like functional
    feeding responses are more realistic", and add that "improved versions of diet selection
    submodels have to be developed that take the effect of changes in predator-prey overlap
    explicitly into account". Their models are large-scale multispecies models such as MSVPA, and
    their Type III is population-scale and overlap-induced.

### Consequences for a per-pair choice in this engine [J]

- The models that use sigmoids do so either:
  - at plankton level, through a detection or perception threshold (ERSEM); or
  - at population scale, where overlap is not resolved (assessment models, Kempf's recommendation).
- Size-based fish models (OSMOSE, mizer) use encounter from co-occurrence with Type I or Type II
  saturation and let spatial or size structure create the refuges. That is the closest analogue to
  this engine.
- The literature's warning is that the II-versus-III choice dominates stability. The choice should
  therefore rest on mechanism and local evidence, not on what stabilises the run.

---

## Rules for when a pair should carry Type III in this engine [J]

1. Default to Type II with shared handling for every pair. Theory gives no reason to switch for
   equal-E/h predators that attack all prey (Q4).
2. Require LOCAL-scale evidence (at most 1 km2 and at most about a day) of accelerating per-capita
   risk at low prey density. Stock or regional fits (ICES rectangle, survey-index MSFRs: Kempf,
   Ransijn, Smout, Rindorf 2006) do not qualify, because overlap is explicit in the engine (Q3).
3. The mechanism must not already be represented:
   - learned movement and overlap;
   - the infauna refuge and exposed share;
   - `accessible_fraction` and `stage_access`;
   - hide action with visibility floors;
   - schooling factor F;
   - depth-access tables;
   - the two-layer water column;
   - learned T (effort);
   - learned p, though with equal E/h it should not switch on rate grounds (Q4).
   For learned-T and learned-movement predators, a Type III fitted to diets double-counts (Q4).
4. The prey must be resident and depletable within the cell, and the predator must take a
   substantial share of its ration from it (phi_j above about 0.2). Otherwise the shape cannot
   affect persistence (Q6).
   - A per-cell outside exchange faster than growth (krill) settles the matter.
   - A box-level exchange (migrating adults) or a recruit import settles box-level persistence
     only. Within-cell depletion can still matter there.
5. Use the threshold form lambda = a B_vis^2/(B_vis + B0):
   - a is the encounter-derived linear clearance;
   - B0 is a MEASURED reference density (feeding or detection threshold, refuge capacity,
     effort-switch density), defined on the same accessible and visible tonnes the pair sees;
   - state how B0 scales if the prey group is split or lumped.
   Do not add new pure a B^2 pairs (units, clearance above the encounter maximum, squared refuge
   shares, splitting inconsistency; Q2).
6. Never choose the type or B0 to make a run persist. Treat existing pairs whose Type III was
   introduced for that reason as open items (zooplankton pairs, 178 and 202).
7. Confusion and swarming go into the per-encounter capture factor on a (and h if needed) in the
   periods when the prey aggregate, not into a density exponent. It can never justify Type III (Q5).
8. A regional negative or positive switching coefficient is a DIAGNOSTIC of the emergent response:
   per-cell diets pooled to rectangle scale against b = 0.15-0.35 for gadoids on fish. It is never a
   per-pair input (Q1).

---

## Sources

Read in full [F] (this session unless noted):
- Gentleman W, Leising A, Frost B, Strom S, Murray J (2003) Functional responses for zooplankton
  feeding on multiple resources. Deep-Sea Res II 50:2847-2875. doi:10.1016/j.dsr2.2003.07.001
- Rindorf A, Gislason H, Lewy P (2006) Prey switching of cod and whiting in the North Sea. MEPS
  325:243-253. doi:10.3354/meps325243
- Kempf A, Floeter J, Temming A (2008) Predator-prey overlap induced Holling type III functional
  response in the North Sea fish assemblage. MEPS 367:295-308. doi:10.3354/meps07555
- Rindorf A, Gislason H (2005) Functional and aggregative response of North Sea whiting. JEMBE
  324:1-19. doi:10.1016/j.jembe.2005.04.013 [F, cached postprint in the project, read earlier]
- van Leeuwen E, Brännström Å, Jansen VAA, Dieckmann U, Rossberg AG (2013) A generalized functional
  response for predators that switch between multiple prey species. J Theor Biol 328:89-98.
  doi:10.1016/j.jtbi.2013.02.003 (IIASA IR-13-072 preprint)
- Morozov A, Petrovskii S (2013) Feeding on multiple sources. PLoS ONE 8:e74586.
  doi:10.1371/journal.pone.0074586
- Smout S et al. (2010) The functional response of a generalist predator. PLoS ONE 5:e10761.
  doi:10.1371/journal.pone.0010761
- Kalinkat G, Rall BC, Uiterwaal SF, Uszko W (2023) Empirical evidence of type III functional
  responses and why it remains rare. Front Ecol Evol 11:1033818. doi:10.3389/fevo.2023.1033818
- Novak M, Coblentz KE, DeLong JP (2024/2025) In defense of the original Type I functional response.
  bioRxiv preprint. doi:10.1101/2024.05.14.594210
- Jeschke JM, Tollrian R (2005) Effects of predator confusion on functional responses. Oikos
  111:547-555. doi:10.1111/j.1600-0706.2005.14118.x
- Jeschke JM, Tollrian R (2007) Prey swarming: which predators become confused and why? Anim Behav
  74:387-393. doi:10.1016/j.anbehav.2006.08.020
- Butenschön M et al. (2016) ERSEM 15.06. Geosci Model Dev 9:1293-1339.
  doi:10.5194/gmd-9-1293-2016
- Ransijn JM et al. (2021) Ecol Evol 11:17458. doi:10.1002/ece3.8380 [F, via
  research_notes/"Tumlarens byten"/evidence.md]

Abstract only [A]:
- Murdoch WW (1969) Ecol Monogr 39:335-354. doi:10.2307/1942352
- Chesson J (1983) Ecology 64:1297-1304. doi:10.2307/1937838
- Englund G, Leonardsson K (2008) Scaling up the functional response for spatially heterogeneous
  systems. Ecol Lett 11:440 (first page). doi:10.1111/j.1461-0248.2008.01159.x
- Rall BC, Guill C, Brose U (2008) Oikos 117:202-213. doi:10.1111/j.2007.0030-1299.15491.x
- Kalinkat G et al. (2013) Ecol Lett 16:1126-1134. doi:10.1111/ele.12147
- Rosenbaum B, Rall BC (2018) Methods Ecol Evol 9:2076-2090. doi:10.1111/2041-210X.13039
- Kiørboe T, Saiz E, Tiselius P, Andersen KH (2018) Adaptive feeding behavior and functional
  responses in zooplankton. Limnol Oceanogr 63:308-321. doi:10.1002/lno.10632
- Jeschke JM, Kopp M, Tollrian R (2004) Biol Rev 79:337-349. doi:10.1017/S1464793103006286
- McLellan BN, Serrouya R, Wittmer HU, Boutin S (2010) Predator-mediated Allee effects in multi-prey
  systems. Ecology 91:286-292. doi:10.1890/09-0286.1
- Gascoigne JC, Lipcius RN (2004) Allee effects driven by predation. J Appl Ecol 41:801-810.
  doi:10.1111/j.0021-8901.2004.00944.x
- Shin Y-J, Cury P (2004) Can J Fish Aquat Sci 61:414-431. doi:10.1139/f03-154
- Scott F, Blanchard JL, Andersen KH (2014) mizer. Methods Ecol Evol 5:1121-1125.
  doi:10.1111/2041-210X.12256
- Audzijonyte A et al. (2019) Atlantis. Methods Ecol Evol 10:1814-1819. doi:10.1111/2041-210X.13272

Secondary or metadata only [S] (not read; nothing quoted):
- Morozov A (2010) J Theor Biol 265:45-54. doi:10.1016/j.jtbi.2010.04.016
- Morozov A, Arashkevich E (2008) Math Model Nat Phenom 3:131. doi:10.1051/mmnp:2008061
- Chesson P (1984) Theor Popul Biol 26:1-26. doi:10.1016/0040-5809(84)90021-2
- Oaten A, Murdoch WW (1975) Am Nat 109:299-318. doi:10.1086/282999
- Murdoch WW, Oaten A (1975) Adv Ecol Res 9:1-131. doi:10.1016/S0065-2504(08)60288-3
- van Leeuwen E, Jansen VAA, Bright PW (2007) Ecology 88:1571-1581. doi:10.1890/06-1335
- Asseburg C et al. (2006) In: Top Predators in Marine Ecosystems, 262-274.
  doi:10.1017/CBO9780511541964.019
- Real LA (1977) Am Nat 111:289-300. doi:10.1086/283161
- Williams RJ, Martinez ND (2004) Eur Phys J B 38:297-303. doi:10.1140/epjb/e2004-00122-1
- Vucic-Pestic O et al. (2010) Pedobiologia 53:307-312. doi:10.1016/j.pedobi.2010.02.003
- Charnov EL (1976) Am Nat 110:141-151. doi:10.1086/283054
- Krivan V (1996) Theor Popul Biol 49:265-290. doi:10.1006/tpbi.1996.0014
- van Baalen M et al. (2001) Am Nat 157:512-524. doi:10.1086/319933
- Abrams PA, Matsuda H (1993) Evol Ecol 7:312-326. doi:10.1007/BF01237749
- Melbourne BA, Chesson P (2006) Ecology 87:1478-1488.
  doi:10.1890/0012-9658(2006)87[1478:TSTSUP]2.0.CO;2
- Pitchford JW, Brindley J (2001) Bull Math Biol 63:527-546. doi:10.1006/bulm.2001.0230
- Landeau L, Terborgh J (1986) Anim Behav 34:1372-1380. doi:10.1016/S0003-3472(86)80208-1
- Ioannou CC et al. (2008) Behav Ecol 19:126-130. doi:10.1093/beheco/arm109
- Foster EG, Ritz DA, Osborn JE, Swadling KM (2001) JEMBE 261:93-106.
  doi:10.1016/S0022-0981(01)00265-9
- Brachvogel R et al. (2013; online 2012) Mar Biol 160:465-478. doi:10.1007/s00227-012-2104-5
- Walters C, Christensen V, Pauly D (1997) Rev Fish Biol Fish 7:139-172.
  doi:10.1023/A:1018479526149
- Christensen V, Walters CJ (2004) Ecol Model 172:109-139. doi:10.1016/j.ecolmodel.2003.09.003
- Fulton EA, Smith ADM, Johnson CR (2003) Ecol Model 169:157-178.
  doi:10.1016/S0304-3800(03)00268-0
- Murdoch WW (1973) J Appl Ecol 10:335-342. DOI not resolved.
- Kishi MJ et al. (2007) NEMURO, Ecol Model 202. DOI not resolved.
- Gentleman WC, Neuheimer AB (2008) J Plankton Res 30:1215-1231. doi:10.1093/plankt/fbn078
