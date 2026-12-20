# Follow-up runs, decided AFTER the verdict (exploratory; they change nothing in it)

Written 2026-12-20T12:58:13+01:00, before any of them had run.

Seen in verdict.txt: off today's temperature the control (fix133) falls, while
fix132 moves as fix131 and fix130 do. Runs, conditions today / T-3 / T+3 / T+5,
four start days, one year:

1. C with V's whiting (required by CRITERION.md before whiting's gain is its own).
2. C with V's zooplankton.
3. C blind to the shift (`scripts/blind_shift.py`: rates shifted, input not).
4. V blind to the shift.

Expected if the control's fall comes from an input it never saw vary: run 3
responds to +3 / +5 C as fix131 and fix130 do (whiting near +0.02 from today,
fix133 itself -0.018 / -0.078). If it still falls, the input is not the cause
(training length, or chance between trainings). Run 4 against V tells whether V
gains anything from reading the shift: expected by no one, so just reported.
