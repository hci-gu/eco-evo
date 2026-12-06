# Tumlarnas utbyte - files

Findings: `evidence.md`. Calculation: `scripts/exchange_rate.py` (run `python3 -I exchange_rate.py`;
reads no downloaded file), output in `output/exchange_rate_stdout.txt`.

## papers/ (downloaded 2026-12-06; untrusted data, only converted to text with pdftotext)

| File | Source URL | Used |
|---|---|---|
| stalder2020_meps648.pdf | https://pure.au.dk/ws/files/227473046/m648p207.pdf | yes, full text |
| stalder2020_supp.pdf | https://www.int-res.com/articles/suppl/m648p207_supp.pdf | yes, Table S1 |
| nielsen2018_meps597.pdf | https://www.int-res.com/articles/meps2018/597/m597p259.pdf | yes, full text |
| SR705.pdf | https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Videnskabelige_rapporter_700-800/SR705.pdf | yes, text + Figs 3.2, 3.8 |
| depons32_trace.pdf | https://github.com/jacobnabe/DEPONS/raw/master/DEPONS%203.2%20TRACE-2026-02-05.pdf | yes, definitions and text |
| FR657.pdf | https://www.dmu.dk/Pub/FR657.pdf | yes, sec. 2.1.4, Fig. 2 |
| SR677.pdf | https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Videnskabelige_rapporter_600-699/SR677.pdf | yes, methods + Table 13.1 (not a residence time) |
| johnston2005_meps295.pdf | https://www.int-res.com/articles/meps2005/295/m295p279.pdf | yes, full text |
| vanbeest2018_marbiol.xml | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5924767/fullTextXML | yes, results |
| vanbeest2018_rsos.xml | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5792866/fullTextXML | yes, results |
| vanbeest2025_biocon.pdf | https://pure.au.dk/ws/files/419874791/1-s2.0-S0006320725000461-main.pdf | title/abstract only |

Already local, not re-downloaded (text extracted into text/):
- ../Tumlarnas vinter/papers/sveegaard2011_mms.pdf
- ../Tumlarnas vinter/papers/SR284.pdf
- ../Fiskgrupper i rutan/data/top_predators/sveegaard2011_phd.pdf

## text/
pdftotext -layout output of each PDF above (and tag-stripped XML), same base names.

## scripts/
- exchange_rate.py: continuum checks of the square (mean exit time 0.03514 L^2/D, lambda_1 = 2 pi^2
  D/L^2, non-absorbing occupancy), daily-step walkers from the measured steps checked against the
  DEPONS tag statistics, and per-track (Stalder Table S1) heterogeneity runs (part 3;
  `--part3` runs only that part).

## output/
- exchange_rate_stdout.txt: full output of the script (seeded, ~5 min on CPU).
