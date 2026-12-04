# Section 349 (provisional): descend-only bed-depth mask for the water column - frozen test criteria
(written 2026-12-04 before the frozen runs finished; user: "bygg envägsmasken utan kopia P och testa fryst först")

Copy lib_349.yaml = live 348 library + on predatory_fish only:
  outside_entry_depth_table = saithe GOV bed shares (FIELD_BED_SHARES) / the 60x60 cell share of each class
    (0.1856 / 0.4245 / 2.4165 / 0.3298 for < 100 / 100-150 / 150-250 / >= 250 m), replacing outside_entry (W, N edges);
  spawn {mode: equilibrium} = the same shape; descend_only_bed_depths [100, 150, 250].
No value fitted; no other group changed; no a changed (no copy P factors).

Frozen fix120 u100 policies (trained without the mask; they push shallow), 60x60, seed 123, currents on.
What the frozen test can judge:
  F1 ratchet: WC share over >= 250 m beds (field 0.048, unmeasured) stays <= 0.15 in every year, 150-250 m >= 0.60;
  F2 the WC's realised M2 on benthivores, whiting, planktivores against booked (0.058 / 0.157 / 0.174) and against
     the 348 frozen baseline (0.24-0.38 / 0.42-0.49 / 0.36-0.44);
  F3 C1 / C2 of rule348/acceptance/criteria.md reported, NOT judged: the other groups' policies and the WC's were
     trained in a world with a shallow water column. The decision on the mask is a retrain (--init-from).
