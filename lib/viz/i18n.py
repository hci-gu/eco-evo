"""Display languages of the live viewer (section 212).

The viewer's strings are written in English in ``pygame_viz.py`` and stay
the source: a translation is looked up by the English template at draw
time, and a template without a translation is shown in English. Internal
state (tab ids, playback modes, status keys, spawn modes) is never
translated. Swedish and Italian are a display overlay only (AGENTS.md
section 2); the terminal output and the HTML export stay English.

Templates use ``str.format`` fields; every translation must use the same
fields as its English key (``tests/test_viz_i18n.py`` checks it).
"""

from __future__ import annotations

from typing import Optional

LANGUAGES = (("en", "English"), ("sv", "Svenska"), ("it", "Italiano"))
CODES = tuple(code for code, _name in LANGUAGES)
DEFAULT = "en"

# Full month names; the viewer abbreviates with the first three letters
# (which gives daylight.MONTH_NAMES in English).
MONTHS = {
    "en": ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"),
    "sv": ("januari", "februari", "mars", "april", "maj", "juni", "juli",
           "augusti", "september", "oktober", "november", "december"),
    "it": ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
           "luglio", "agosto", "settembre", "ottobre", "novembre",
           "dicembre"),
}

# Functional-group names. English comes from the FG id ("planktivorous_fish"
# -> "Planktivorous fish") except where EN_FG_NAMES names it (an id kept for
# checkpoints and manifests while the group's name changed). The Swedish
# names are the FG editor's ``sv_mapping`` (fgconfig.py imports this table).
EN_FG_NAMES = {
    # Section 166: harbour seals only (Phoca vitulina); id ``seals`` kept.
    "seals": "Harbour seals",
}

FG_NAMES = {
    "sv": {
        "phytoplankton": "Växtplankton",
        "subsurface_phytoplankton": "Djupväxtplankton",
        "zooplankton": "Djurplankton",
        "microzooplankton": "Mikrozooplankton",
        "benthic_infauna": "Infauna",
        "mobile_epifauna": "Rörlig epifauna",
        "norway_lobster": "Havskräfta",
        "krill": "Krill",
        "planktivorous_fish": "Planktonätande fisk",
        "benthivorous_fish": "Bottendjursätande fisk",
        "predatory_fish": "Rovfisk",
        "whiting": "Vitling",
        "mackerel": "Makrill",
        "porpoises": "Tumlare",
        "seals": "Knubbsäl",
        "seabirds": "Sjöfåglar",
    },
    "it": {
        "phytoplankton": "Fitoplancton",
        "subsurface_phytoplankton": "Fitoplancton profondo",
        "zooplankton": "Zooplancton",
        "microzooplankton": "Microzooplancton",
        "benthic_infauna": "Infauna bentonica",
        "mobile_epifauna": "Epifauna mobile",
        "norway_lobster": "Scampo",
        "krill": "Krill",
        "planktivorous_fish": "Pesci planctivori",
        "benthivorous_fish": "Pesci bentivori",
        "predatory_fish": "Pesci predatori",
        "whiting": "Merlano",
        "mackerel": "Sgombro",
        "porpoises": "Focene",
        "seals": "Foche comuni",
        "seabirds": "Uccelli marini",
    },
}

# Names in the library's ``member_species`` (keyed by the English name,
# lower case). The "others" row is formatted from its count instead.
SPECIES = {
    "sv": {
        "haddock": "kolja", "cod": "torsk", "long rough dab": "lerskädda",
        "dab": "sandskädda", "plaice": "rödspotta", "witch": "rödtunga",
        "starry ray": "klorocka", "hagfish": "pirål", "saithe": "gråsej",
        "whiting": "vitling", "mackerel": "makrill", "spurdog": "pigghaj",
        "horse mackerel": "taggmakrill", "hake": "kummel",
        "anglerfish": "marulk", "herring": "sill", "blue whiting": "kolmule",
        "ling": "långa", "velvet belly": "svarthaj", "pollack": "lyrtorsk",
        "norway pout": "vitlinglyra", "sprat": "skarpsill",
        "kittiwake": "tretåig mås", "guillemot": "sillgrissla",
        "razorbill": "tordmule", "gannet": "havssula",
        "gulls": "måsar och trutar", "polychaetes": "havsborstmaskar",
        "brittle stars and other echinoderms":
            "ormstjärnor och andra tagghudingar",
        "crabs and hermit crabs": "krabbor och eremitkräftor",
        "bivalves and other molluscs": "musslor och andra blötdjur",
        "northern shrimp": "nordhavsräka",
        "norway lobster": "havskräfta",
        "crabs, hermit crabs and squat lobsters":
            "krabbor, eremitkräftor och trollhumrar",
        "small shrimps": "små räkor", "mysids": "pungräkor",
        "cephalopods and small demersal fish": "bläckfiskar och små bottenfiskar",
        "amphipods and other small crustaceans":
            "märlkräftor och andra små kräftdjur",
        "ciliates": "ciliater",
        "heterotrophic dinoflagellates": "heterotrofa dinoflagellater",
        "copepods (calanus, metridia, small species)":
            "hoppkräftor (Calanus, Metridia, små arter)",
        "krill": "krill",
        "northern krill": "nordlig krill",
        "thysanoessa krill": "Thysanoessa-krill",
    },
    "it": {
        "haddock": "eglefino", "cod": "merluzzo bianco",
        "long rough dab": "passera canadese", "dab": "limanda",
        "plaice": "passera di mare", "witch": "passera lingua di cane",
        "starry ray": "razza radiata", "hagfish": "missina",
        "saithe": "merluzzo carbonaro", "whiting": "merlano",
        "mackerel": "sgombro", "spurdog": "spinarolo",
        "horse mackerel": "suro", "hake": "nasello",
        "anglerfish": "rana pescatrice", "herring": "aringa",
        "ling": "molva", "velvet belly": "sagrì nero", "pollack": "merluzzo giallo",
        "blue whiting": "melù", "norway pout": "busbana norvegese",
        "sprat": "spratto", "kittiwake": "gabbiano tridattilo",
        "guillemot": "uria", "razorbill": "gazza marina",
        "gannet": "sula", "gulls": "gabbiani", "polychaetes": "policheti",
        "brittle stars and other echinoderms": "ofiure e altri echinodermi",
        "crabs and hermit crabs": "granchi e paguri",
        "bivalves and other molluscs": "bivalvi e altri molluschi",
        "northern shrimp": "gamberetto boreale",
        "norway lobster": "scampo",
        "crabs, hermit crabs and squat lobsters":
            "granchi, paguri e galatee",
        "small shrimps": "gamberetti", "mysids": "misidacei",
        "cephalopods and small demersal fish": "cefalopodi e piccoli pesci di fondo",
        "amphipods and other small crustaceans":
            "anfipodi e altri piccoli crostacei",
        "ciliates": "ciliati",
        "heterotrophic dinoflagellates": "dinoflagellati eterotrofi",
        "copepods (calanus, metridia, small species)":
            "copepodi (Calanus, Metridia, specie piccole)",
        "krill": "krill",
        "northern krill": "krill nordico",
        "thysanoessa krill": "krill Thysanoessa",
    },
}

# English template -> translation. Abbreviations: move/rest/eat and
# predation/starvation/impact/natural (M1) in each language.
CATALOG = {
    "sv": {
        # Status bar.
        "mode = {mode}": "läge = {mode}",
        "train": "träning",
        "inference": "inferens",
        "time = {time}": "tid = {time}",
        "{years} y {days} d": "{years} år {days} d",
        "year {n}": "år {n}",
        "month = {month}": "månad = {month}",
        "daylight = {hours} h": "dagsljus = {hours} h",
        "warm-up = {percent} %": "uppvärmning = {percent} %",
        "warm-up = {done}/{total} d ({percent} %)": "uppvärmning = {done}/{total} d ({percent} %)",
        "baseline {k}/{n} warm-up = {percent} %": "baslinje {k}/{n} uppvärmning = {percent} %",
        "[PAUSED]": "[PAUSAD]",
        "plot:log": "graf:log",
        "grid = {w}x{h}": "rutnät = {w}x{h}",
        "norm: rolling [n]": "norm: rullande [n]",
        "norm: fixed [n]": "norm: fast [n]",
        "y: lin [r]": "y: lin [r]",
        "y: log [r]": "y: log [r]",
        # Heatmap header statistics per tick or as rollout means (section 383).
        "stats: tick [m]": "stat: tick [m]",
        "stats: mean [m]": "stat: medel [m]",
        "B0{marker} = {b0}  mean B = {b}": "B0{marker} = {b0}  medel-B = {b}",
        # Ecosystem score panel (section 369).
        "Ecosystem score vs year 1": "Ekosystempoäng mot år 1",
        "EQR (worst group)": "EQR (sämsta gruppen)",
        "Year 1 is the reference: scores from year 2": "År 1 är referensen: poäng från år 2",
        "Year {n}": "År {n}",
        "Year {n} (reference)": "År {n} (referens)",
        "Year {n}: {days} d so far, against the same days of year 1":
            "År {n}: {days} d hittills, mot samma dagar år 1",
        "MSA = {v}": "MSA = {v}",
        "LPI = {v}": "LPI = {v}",
        "EQR = {v} ({cls}), worst: {name}": "EQR = {v} ({cls}), sämst: {name}",
        "Lowest groups (year mean / year 1):": "Lägsta grupperna (årsmedel / år 1):",
        "high": "hög",
        "good": "god",
        "moderate": "måttlig",
        "poor": "otillfredsställande",
        "bad": "dålig",
        "MSA: Mean Species Abundance (GLOBIO; akin to the Biodiversity Intactness Index)":
            "MSA: Mean Species Abundance, genomsnittlig artförekomst (GLOBIO; "
            "släkt med Biodiversity Intactness Index)",
        "Mean over the groups of min(1, r), r = the year's mean biomass / year 1's.":
            "Medelvärdet över grupperna av min(1, r), där r = årets medelbiomassa / år 1:s.",
        "Captures how intact the ecosystem is: only losses count, so a group that "
        "grows cannot hide another's loss.":
            "Fångar hur intakt ekosystemet är: bara förluster räknas, så en grupp som "
            "växer kan inte dölja en annan grupps förlust.",
        "1 = every group at least at its year-1 level.":
            "1 = alla grupper ligger minst på sin nivå från år 1.",
        "LPI: Living Planet Index (WWF / ZSL)": "LPI: Living Planet Index (WWF / ZSL)",
        "Geometric mean of r over the groups, r = the year's mean biomass / year 1's.":
            "Geometriskt medelvärde av r över grupperna, där r = årets medelbiomassa / år 1:s.",
        "Captures the average trend: gains and losses offset each other, so a "
        "booming group can mask a collapsing one.":
            "Fångar den genomsnittliga trenden: ökningar och minskningar tar ut varandra, "
            "så en grupp som ökar kraftigt kan dölja en som kollapsar.",
        "An extinct group counts as 0.01. 1 = no net change; above 1 = net growth.":
            "En utdöd grupp räknas som 0,01. 1 = ingen nettoförändring; över 1 = nettotillväxt.",
        "EQR: Ecological Quality Ratio (the EU Water Framework Directive)":
            "EQR: Ecological Quality Ratio, ekologisk kvalitetskvot (EU:s ramdirektiv för vatten)",
        "min(1, r) of the worst group, r = the year's mean biomass / year 1's: "
        "one out, all out.":
            "min(1, r) för den sämsta gruppen, där r = årets medelbiomassa / år 1:s: "
            "en brister, alla brister.",
        "Captures the weakest link: a single group's decline sets the status of "
        "the whole ecosystem.":
            "Fångar den svagaste länken: en enda grupps nedgång sätter hela ekosystemets status.",
        "Classes (the coloured bands): high >= 0.8, good >= 0.6, moderate >= 0.4, "
        "poor >= 0.2, bad below.":
            "Klasser (de färgade banden): hög >= 0,8, god >= 0,6, måttlig >= 0,4, "
            "otillfredsställande >= 0,2, dålig därunder.",
        "Generic equidistant limits on the year-1 reference, not the official "
        "limits of a real quality element.":
            "Generiska, jämnt fördelade gränser med år 1 som referens, inte de officiella "
            "gränsvärdena för någon verklig kvalitetsfaktor.",
        "Every group weighs the same; year 1 is the reference.":
            "Alla grupper väger lika; år 1 är referensen.",
        "Probe ticks{marker} = {value}": "Probe-ticks{marker} = {value}",
        "Perturbation ticks{marker} = {value}":
            "Perturbationsticks{marker} = {value}",
        "Evaluation probe interval{marker} = {value}":
            "Probe-intervall{marker} = {value}",
        "Biomass scale = {value}x": "Biomassaskala = {value}x",
        "Inference speed = {value}": "Inferenshastighet = {value}",
        "{n} ticks/s": "{n} ticks/s",
        "max": "max",
        "held": "stoppad",
        # Playback bar.
        "resume train": "fortsätt",
        "pause train": "pausa",
        "pause inference": "pausa inferens",
        "resume inference": "fortsätt inferens",
        "rec ({n})": "insp ({n})",
        "no capture": "ingen insp",
        "live  (saved frames: {n})": "live  (bilder: {n})",
        "frame = {i}/{n}": "bild = {i}/{n}",
        "recording... ({n} frames)": "spelar in... ({n} bilder)",
        "capture off": "inspelning av",
        "Decision makers": "Beslutsfattare",
        "Non-decision makers": "Icke-beslutsfattare",
        # Heatmap tabs and impact panels (section 224).
        "Functional groups": "Funktionsgrupper",
        "Impacts": "Påverkan",
        "Intensity = {value}x": "Intensitet = {value}x",
        "Restart on change": "Omstart vid ändring",
        # The water temperature slider (section 376).
        "Water temperature": "Vattentemperatur",
        "Shift = {value} °C": "Förskjutning = {value} °C",
        "{layer}: {value} °C annual mean": "{layer}: {value} °C årsmedel",
        "Every layer, every month": "Alla lager, alla månader",
        "Q10 rates normalised to today's climate":
            "Q10-hastigheterna normerade mot dagens klimat",
        "0-50 m": "0-50 m",
        "At 50 m": "Vid 50 m",
        "Bottom": "Botten",
        "Annual mean": "Årsmedel",
        "Start biomass": "Startbiomassa",
        "{value} t at the start (project: {default} t)":
            "{value} t vid start (projektet: {default} t)",
        "Releasing it starts a new run": "När du släpper det startar en ny körning",
        "Releasing it changes the running world from the next tick":
            "När du släpper det ändras den pågående världen från nästa tick",
        "Outside density": "Yttre täthet",
        "{k}x = {density} t/km2, {total} t in the box":
            "{k}x = {density} t/km2, {total} t i rutan",
        "The exchange with the outside draws the box total towards it":
            "Utbytet med omvärlden drar rutans totala biomassa mot den",
        "Intensity": "Intensitet",
        "{k}x the loaded map": "{k}x den inlästa kartan",
        "Bottom trawling": "Bottentrålning",
        "Pelagic trawling": "Pelagisk trålning",
        "Mean = {value}": "Medel = {value}",
        "Max = {value}": "Max = {value}",
        # Heatmap panels.
        "pr/im = {pr}/{im}%": "pr/pv = {pr}/{im}%",
        "pr/im/ex = {pr}/{im}/{ex}%": "pr/pv/ub = {pr}/{im}/{ex}%",
        "mv/rs/et = {mv}/{rs}/{et}%": "fl/vi/ät = {mv}/{rs}/{et}%",
        "pr/st/im/nm = {pr}/{st}/{im}/{nm}%":
            "pr/sv/pv/nd = {pr}/{st}/{im}/{nm}%",
        "pr/st/im/nm/ex = {pr}/{st}/{im}/{nm}/{ex}%":
            "pr/sv/pv/nd/ub = {pr}/{st}/{im}/{nm}/{ex}%",
        "Eaten by": "Äts av",
        "Juveniles: {pct} %": "Juveniler: {pct} %",
        "Random choice": "Slumpval",
        "Mode: {value}": "Läge: {value}",
        "Tpl:  {value}": "Mall: {value}",
        "(default)": "(standard)",
        "Uniform": "Likformig",
        "Colony": "Koloni",
        "Env-driven": "Miljöstyrd",
        "Equilibrium": "Jämvikt",
        "others ({count} species)": "övriga ({count} arter)",
        # Plot tabs.
        "reward": "belöning",
        "biomass": "biomassa",
        "fill": "fyllnad",
        "move": "flytt",
        "rest": "vila",
        "eat": "äta",
        "predation": "predation",
        "starvation": "svält",
        "impacts": "påverkan",
        "natural": "naturlig",
        "viability": "viabilitet",
        "Viability margin per probe (0 = bound, 1 = year-1 level / no drift)":
            "Viabilitetsmarginal per prob (0 = gräns, 1 = år 1:s nivå / ingen drift)",
        "Training update": "Träningsuppdatering",
        "bound": "gräns",
        "update {n}": "uppdatering {n}",
        # Plot titles.
        "biomass (% of start)": "biomassa (% av start)",
        "biomass (multiple of start)": "biomassa (gånger start)",
        "reserve fill (reserve / maximum reserve)": "fyllnad (reserv / maxreserv)",
        "mean reserve fill over the probe (reserve / maximum reserve)":
            "medelfyllnad över proben (reserv / maxreserv)",
        "starves below {u}": "svälter under {u}",
        "avg move action (%)": "medel flytt-handling (%)",
        "avg rest action (%)": "medel vila-handling (%)",
        "avg eat action (%)": "medel ät-handling (%)",
        "move action (%)": "flytt-handling (%)",
        "rest action (%)": "vila-handling (%)",
        "eat action (%)": "ät-handling (%)",
        "predation share of total loss (%)":
            "predationens andel av total förlust (%)",
        "starvation share of total loss (%)":
            "svältens andel av total förlust (%)",
        "impact share of total loss (%)":
            "påverkans andel av total förlust (%)",
        "natural mortality (M1) share of total loss (%)":
            "naturlig dödlighet (M1), andel av total förlust (%)",
        "predation share of tick loss (%)":
            "predationens andel av tickets förlust (%)",
        "starvation share of tick loss (%)":
            "svältens andel av tickets förlust (%)",
        "impact share of tick loss (%)":
            "påverkans andel av tickets förlust (%)",
        "natural mortality (M1) share of tick loss (%)":
            "naturlig dödlighet (M1), andel av tickets förlust (%)",
        "long run": "långkörning",
        # Budget and analysis tabs (section 372).
        "budget": "budget",
        "analysis": "analys",
        "budget per period (t/yr), white = net": "budget per period (t/år), vitt = netto",
        "The budget appears at the first year's end (or the rollout's end).":
            "Budgeten visas vid första årets slut (eller körningens slut).",
        "t/yr": "t/år",
        "y{n}": "år{n}",
        "growth": "tillväxt",
        "recruits": "rekryter",
        "adult import": "vuxenimport",
        "juvenile exchange import": "ungfiskens utbytesimport",
        "exchange import": "utbytesimport",
        "layer in": "skikt in",
        "natural mortality": "naturlig dödlighet",
        "emigration/export": "emigration/export",
        "layer out": "skikt ut",
        "Analyse": "Analysera",
        "No digest yet: it is written when the rollout reaches its length.":
            "Ingen sammanställning än: den skrivs när körningen når sin längd.",
        "The rollout is running: the analysis opens at its end.":
            "Körningen pågår: analysen öppnas vid dess slut.",
        "Writing the analysis ... {s} s": "Skriver analysen ... {s} s",
        "The analysis failed: {error}": "Analysen misslyckades: {error}",
        "Analysis written in {s} s": "Analysen skrevs på {s} s",
        "Analysis (saved earlier for this rollout)": "Analys (sparad tidigare för den här körningen)",
        "Copy": "Kopiera",
        "Copied to the clipboard.": "Kopierat till urklipp.",
        "Copying failed: no clipboard.": "Kopieringen misslyckades: inget urklipp.",
        "Translating the analysis from {language} ... {s} s":
            "Översätter analysen från {language} ... {s} s",
        "The translation failed: {error}": "Översättningen misslyckades: {error}",
        "Analysis translated from {language} in {s} s":
            "Analysen översatt från {language} på {s} s",
        "Click Analyse to have an analysis of this rollout written.":
            "Klicka Analysera så skrivs en analys av körningen.",
        # Scenarios (section 377).
        "analysis of the rollout and comparison of scenarios":
            "analys av körningen och jämförelse av scenarier",
        "Scenarios": "Scenarier",
        "Compare": "Jämför",
        "+ adds the finished rollout. Tick two to compare them.":
            "+ lägger till den färdiga körningen. Kryssa i två för att jämföra dem.",
        "Add this rollout to the scenarios.": "Lägg till körningen bland scenarierna.",
        "This rollout is in the list.": "Körningen finns redan i listan.",
        "Available when the rollout has finished.": "Går att använda när körningen är klar.",
        "Tick two scenarios to compare them.": "Kryssa i två scenarier för att jämföra dem.",
        "Remove from the list (Del).": "Ta bort ur listan (Del).",
        "Click the marked name to rename it (F2).": "Klicka på det markerade namnet för att byta namn (F2).",
        "Comparing A with B ... {s} s": "Jämför A med B ... {s} s",
        "The comparison failed: {error}": "Jämförelsen misslyckades: {error}",
        "Comparison (saved earlier for these two scenarios)":
            "Jämförelse (sparad tidigare för de här två scenarierna)",
        "Comparison written in {s} s": "Jämförelsen skrevs på {s} s",
        "Comparison translated from {language} in {s} s":
            "Jämförelsen översatt från {language} på {s} s",
        "Translating the comparison from {language} ... {s} s":
            "Översätter jämförelsen från {language} ... {s} s",
        "all": "alla",
        "Long run of the current policies (biomass, % of start)":
            "Långkörning med de aktuella policyerna (biomassa, % av start)",
        "Long run of the current policies, {probe}; trained on {train} rollouts (biomass, % of start)":
            "Långkörning med de aktuella policyerna, {probe}; tränade på rollouts om {train} (biomassa, % av start)",
        "{n} year": "{n} år",
        "{n} years": "{n} år",
        "{n} day": "{n} dag",
        "{n} days": "{n} dagar",
        "Waiting for the first probe": "Väntar på den första proben",
        "No starting biomass: {names}": "Ingen startbiomassa: {names}",
        "Update {step}: frozen policies, seed {seed} | {n} probes":
            "Uppdatering {step}: frysta policyer, frö {seed} | {n} prober",
        "Viable {viable}/{present}, V {score}": "Viabla {viable}/{present}, V {score}",
        "long-run years {years}": "långkörningens år {years}",
        "worst {name}: {why}": "sämst {name}: {why}",
        "worst {name}: {margin} to {why}": "sämst {name}: {margin} till {why}",
        "floor in ~{years} yr": "golvet om ~{years} år",
        "floor": "golv",
        "ceiling": "tak",
        "drift": "drift",
        "extinct": "utdöd",
        "Progress unavailable; see terminal for details":
            "Framsteg saknas; se terminalen för detaljer",
        "ARS reward per FG": "ARS-belöning per FG",
        "{label}  display max = {pct}%": "{label}  visningsmax = {pct}%",
        "reward (log10 ratio)": "belöning (log10-kvot)",
        "Long-run year (inference start = 0)": "Långkörningens år (inferensstart = 0)",
        "long-run biomass (log10 of % of start)": "långkörningens biomassa (log10 av % av start)",
        "Save plot as HTML...": "Spara graf som HTML...",
        "No data to save": "Ingen data att spara",
        "Saved: {name}": "Sparad: {name}",
        "Save inference plot as HTML": "Spara inferensgrafen som HTML",
        "HTML files": "HTML-filer",
        "All files": "Alla filer",
        "tick {n}": "tick {n}",
        "day {n}": "dag {n}",
        "PLOT": "GRAF",
    },
    "it": {
        # Status bar.
        "mode = {mode}": "modo = {mode}",
        "train": "addestramento",
        "inference": "inferenza",
        "time = {time}": "tempo = {time}",
        "{years} y {days} d": "{years} a {days} g",
        "year {n}": "anno {n}",
        "month = {month}": "mese = {month}",
        "daylight = {hours} h": "luce = {hours} h",
        "warm-up = {percent} %": "riscaldamento = {percent} %",
        "warm-up = {done}/{total} d ({percent} %)": "riscaldamento = {done}/{total} g ({percent} %)",
        "baseline {k}/{n} warm-up = {percent} %": "riferimento {k}/{n} riscaldamento = {percent} %",
        "[PAUSED]": "[IN PAUSA]",
        "plot:log": "grafico:log",
        "grid = {w}x{h}": "griglia = {w}x{h}",
        "norm: rolling [n]": "norm: mobile [n]",
        "norm: fixed [n]": "norm: fissa [n]",
        "y: lin [r]": "y: lin [r]",
        "y: log [r]": "y: log [r]",
        "stats: tick [m]": "stat: tick [m]",
        "stats: mean [m]": "stat: media [m]",
        "B0{marker} = {b0}  mean B = {b}": "B0{marker} = {b0}  B medio = {b}",
        # Ecosystem score panel (section 369).
        "Ecosystem score vs year 1": "Punteggio dell'ecosistema rispetto all'anno 1",
        "EQR (worst group)": "EQR (gruppo peggiore)",
        "Year 1 is the reference: scores from year 2": "L'anno 1 è il riferimento: punteggi dall'anno 2",
        "Year {n}": "Anno {n}",
        "Year {n} (reference)": "Anno {n} (riferimento)",
        "Year {n}: {days} d so far, against the same days of year 1":
            "Anno {n}: {days} g finora, rispetto agli stessi giorni dell'anno 1",
        "MSA = {v}": "MSA = {v}",
        "LPI = {v}": "LPI = {v}",
        "EQR = {v} ({cls}), worst: {name}": "EQR = {v} ({cls}), peggiore: {name}",
        "Lowest groups (year mean / year 1):": "Gruppi più bassi (media annua / anno 1):",
        "high": "elevato",
        "good": "buono",
        "moderate": "sufficiente",
        "poor": "scarso",
        "bad": "cattivo",
        "MSA: Mean Species Abundance (GLOBIO; akin to the Biodiversity Intactness Index)":
            "MSA: Mean Species Abundance, abbondanza media delle specie (GLOBIO; "
            "affine al Biodiversity Intactness Index)",
        "Mean over the groups of min(1, r), r = the year's mean biomass / year 1's.":
            "Media sui gruppi di min(1, r), con r = biomassa media dell'anno / quella dell'anno 1.",
        "Captures how intact the ecosystem is: only losses count, so a group that "
        "grows cannot hide another's loss.":
            "Misura quanto l'ecosistema è integro: contano solo le perdite, quindi un "
            "gruppo che cresce non può nascondere la perdita di un altro.",
        "1 = every group at least at its year-1 level.":
            "1 = ogni gruppo almeno al livello dell'anno 1.",
        "LPI: Living Planet Index (WWF / ZSL)": "LPI: Living Planet Index (WWF / ZSL)",
        "Geometric mean of r over the groups, r = the year's mean biomass / year 1's.":
            "Media geometrica di r sui gruppi, con r = biomassa media dell'anno / quella dell'anno 1.",
        "Captures the average trend: gains and losses offset each other, so a "
        "booming group can mask a collapsing one.":
            "Misura la tendenza media: aumenti e diminuzioni si compensano, quindi un "
            "gruppo in forte crescita può mascherarne uno che crolla.",
        "An extinct group counts as 0.01. 1 = no net change; above 1 = net growth.":
            "Un gruppo estinto conta 0,01. 1 = nessuna variazione netta; sopra 1 = crescita netta.",
        "EQR: Ecological Quality Ratio (the EU Water Framework Directive)":
            "EQR: Ecological Quality Ratio, rapporto di qualità ecologica (direttiva quadro "
            "UE sulle acque)",
        "min(1, r) of the worst group, r = the year's mean biomass / year 1's: "
        "one out, all out.":
            "min(1, r) del gruppo peggiore, con r = biomassa media dell'anno / quella "
            "dell'anno 1: one out, all out.",
        "Captures the weakest link: a single group's decline sets the status of "
        "the whole ecosystem.":
            "Misura l'anello più debole: il declino di un solo gruppo determina lo stato "
            "dell'intero ecosistema.",
        "Classes (the coloured bands): high >= 0.8, good >= 0.6, moderate >= 0.4, "
        "poor >= 0.2, bad below.":
            "Classi (le fasce colorate): elevato >= 0,8, buono >= 0,6, sufficiente >= 0,4, "
            "scarso >= 0,2, cattivo al di sotto.",
        "Generic equidistant limits on the year-1 reference, not the official "
        "limits of a real quality element.":
            "Limiti generici equidistanti rispetto all'anno 1, non i limiti ufficiali di "
            "un elemento di qualità reale.",
        "Every group weighs the same; year 1 is the reference.":
            "Tutti i gruppi pesano uguale; l'anno 1 è il riferimento.",
        "Probe ticks{marker} = {value}": "Tick sonda{marker} = {value}",
        "Perturbation ticks{marker} = {value}":
            "Tick perturbazione{marker} = {value}",
        "Evaluation probe interval{marker} = {value}":
            "Intervallo sonde{marker} = {value}",
        "Biomass scale = {value}x": "Scala biomassa = {value}x",
        "Inference speed = {value}": "Velocità inferenza = {value}",
        "{n} ticks/s": "{n} tick/s",
        "max": "max",
        "held": "ferma",
        # Playback bar.
        "resume train": "riprendi",
        "pause train": "pausa",
        "pause inference": "pausa inferenza",
        "resume inference": "riprendi inferenza",
        "rec ({n})": "reg ({n})",
        "no capture": "no reg",
        "live  (saved frames: {n})": "live  (fotogrammi: {n})",
        "frame = {i}/{n}": "fotogr. = {i}/{n}",
        "recording... ({n} frames)": "in registrazione ({n})",
        "capture off": "registrazione spenta",
        "Decision makers": "Decisori",
        "Non-decision makers": "Non decisori",
        # Heatmap tabs and impact panels (section 224).
        "Functional groups": "Gruppi funzionali",
        "Impacts": "Impatti",
        "Intensity = {value}x": "Intensità = {value}x",
        "Restart on change": "Riavvia alla modifica",
        # The water temperature slider (section 376).
        "Water temperature": "Temperatura dell'acqua",
        "Shift = {value} °C": "Variazione = {value} °C",
        "{layer}: {value} °C annual mean": "{layer}: {value} °C media annua",
        "Every layer, every month": "Ogni strato, ogni mese",
        "Q10 rates normalised to today's climate":
            "Tassi Q10 normalizzati sul clima attuale",
        "0-50 m": "0-50 m",
        "At 50 m": "A 50 m",
        "Bottom": "Fondo",
        "Annual mean": "Media annua",
        "Start biomass": "Biomassa iniziale",
        "{value} t at the start (project: {default} t)":
            "{value} t all'inizio (progetto: {default} t)",
        "Releasing it starts a new run": "Al rilascio parte una nuova simulazione",
        "Releasing it changes the running world from the next tick":
            "Al rilascio il mondo in corso cambia dal tick successivo",
        "Outside density": "Densità esterna",
        "{k}x = {density} t/km2, {total} t in the box":
            "{k}x = {density} t/km2, {total} t nel riquadro",
        "The exchange with the outside draws the box total towards it":
            "Lo scambio con l'esterno porta il totale del riquadro verso di essa",
        "Intensity": "Intensità",
        "{k}x the loaded map": "{k}x la mappa caricata",
        "Bottom trawling": "Pesca a strascico di fondo",
        "Pelagic trawling": "Pesca a strascico pelagica",
        "Mean = {value}": "Media = {value}",
        "Max = {value}": "Max = {value}",
        # Heatmap panels.
        "pr/im = {pr}/{im}%": "pr/im = {pr}/{im}%",
        "pr/im/ex = {pr}/{im}/{ex}%": "pr/im/sc = {pr}/{im}/{ex}%",
        "mv/rs/et = {mv}/{rs}/{et}%": "mv/rp/al = {mv}/{rs}/{et}%",
        "pr/st/im/nm = {pr}/{st}/{im}/{nm}%":
            "pr/fa/im/mn = {pr}/{st}/{im}/{nm}%",
        "pr/st/im/nm/ex = {pr}/{st}/{im}/{nm}/{ex}%":
            "pr/fa/im/mn/sc = {pr}/{st}/{im}/{nm}/{ex}%",
        "Eaten by": "Mangiato da",
        "Juveniles: {pct} %": "Giovanili: {pct} %",
        "Random choice": "Scelta casuale",
        "Mode: {value}": "Modo: {value}",
        "Tpl:  {value}": "Schema: {value}",
        "(default)": "(predefinito)",
        "Uniform": "Uniforme",
        "Colony": "Colonia",
        "Env-driven": "Ambientale",
        "Equilibrium": "Equilibrio",
        "others ({count} species)": "altre ({count} specie)",
        # Plot tabs.
        "reward": "premio",
        "biomass": "biomassa",
        "fill": "riempimento",
        "move": "moto",
        "rest": "riposo",
        "eat": "pasto",
        "predation": "predazione",
        "starvation": "fame",
        "impacts": "impatti",
        "natural": "naturale",
        "viability": "vitalità",
        "Viability margin per probe (0 = bound, 1 = year-1 level / no drift)":
            "Margine di vitalità per sonda (0 = soglia, 1 = livello del 1° anno / nessuna deriva)",
        "Training update": "Aggiornamento dell'addestramento",
        "bound": "soglia",
        "update {n}": "aggiornamento {n}",
        # Plot titles.
        "biomass (% of start)": "biomassa (% dell'inizio)",
        "biomass (multiple of start)": "biomassa (multiplo dell'inizio)",
        "reserve fill (reserve / maximum reserve)": "riempimento (riserva / riserva massima)",
        "mean reserve fill over the probe (reserve / maximum reserve)":
            "riempimento medio nella sonda (riserva / riserva massima)",
        "starves below {u}": "muore di fame sotto {u}",
        "avg move action (%)": "azione movimento media (%)",
        "avg rest action (%)": "azione riposo media (%)",
        "avg eat action (%)": "azione alimentazione media (%)",
        "move action (%)": "azione movimento (%)",
        "rest action (%)": "azione riposo (%)",
        "eat action (%)": "azione alimentazione (%)",
        "predation share of total loss (%)":
            "quota della predazione sulla perdita totale (%)",
        "starvation share of total loss (%)":
            "quota della fame sulla perdita totale (%)",
        "impact share of total loss (%)":
            "quota degli impatti sulla perdita totale (%)",
        "natural mortality (M1) share of total loss (%)":
            "quota della mortalità naturale (M1) sulla perdita totale (%)",
        "predation share of tick loss (%)":
            "quota della predazione sulla perdita del tick (%)",
        "starvation share of tick loss (%)":
            "quota della fame sulla perdita del tick (%)",
        "impact share of tick loss (%)":
            "quota degli impatti sulla perdita del tick (%)",
        "natural mortality (M1) share of tick loss (%)":
            "quota della mortalità naturale (M1) sulla perdita del tick (%)",
        "long run": "lungo periodo",
        # Budget and analysis tabs (section 372).
        "budget": "bilancio",
        "analysis": "analisi",
        "budget per period (t/yr), white = net": "bilancio per periodo (t/anno), bianco = netto",
        "The budget appears at the first year's end (or the rollout's end).":
            "Il bilancio appare alla fine del primo anno (o della simulazione).",
        "t/yr": "t/anno",
        "y{n}": "a{n}",
        "growth": "crescita",
        "recruits": "reclute",
        "adult import": "importazione adulti",
        "juvenile exchange import": "importazione giovanili per scambio",
        "exchange import": "importazione per scambio",
        "layer in": "strato in entrata",
        "natural mortality": "mortalità naturale",
        "emigration/export": "emigrazione/esportazione",
        "layer out": "strato in uscita",
        "Analyse": "Analizza",
        "No digest yet: it is written when the rollout reaches its length.":
            "Ancora nessun riepilogo: viene scritto quando la simulazione raggiunge la sua durata.",
        "The rollout is running: the analysis opens at its end.":
            "La simulazione è in corso: l'analisi si apre alla fine.",
        "Writing the analysis ... {s} s": "Scrittura dell'analisi ... {s} s",
        "The analysis failed: {error}": "L'analisi non è riuscita: {error}",
        "Analysis written in {s} s": "Analisi scritta in {s} s",
        "Analysis (saved earlier for this rollout)": "Analisi (salvata in precedenza per questa simulazione)",
        "Copy": "Copia",
        "Copied to the clipboard.": "Copiato negli appunti.",
        "Copying failed: no clipboard.": "Copia non riuscita: appunti non disponibili.",
        "Translating the analysis from {language} ... {s} s":
            "Traduzione dell'analisi (da: {language}) ... {s} s",
        "The translation failed: {error}": "La traduzione non è riuscita: {error}",
        "Analysis translated from {language} in {s} s":
            "Analisi tradotta (da: {language}) in {s} s",
        "Click Analyse to have an analysis of this rollout written.":
            "Clicca Analizza per far scrivere un'analisi di questa simulazione.",
        # Scenarios (section 377).
        "analysis of the rollout and comparison of scenarios":
            "analisi della simulazione e confronto degli scenari",
        "Scenarios": "Scenari",
        "Compare": "Confronta",
        "+ adds the finished rollout. Tick two to compare them.":
            "+ aggiunge la simulazione conclusa. Selezionane due per confrontarli.",
        "Add this rollout to the scenarios.": "Aggiungi questa simulazione agli scenari.",
        "This rollout is in the list.": "Questa simulazione è già nell'elenco.",
        "Available when the rollout has finished.": "Disponibile quando la simulazione è conclusa.",
        "Tick two scenarios to compare them.": "Seleziona due scenari per confrontarli.",
        "Remove from the list (Del).": "Rimuovi dall'elenco (Canc).",
        "Click the marked name to rename it (F2).": "Clicca il nome selezionato per rinominarlo (F2).",
        "Comparing A with B ... {s} s": "Confronto di A con B ... {s} s",
        "The comparison failed: {error}": "Il confronto non è riuscito: {error}",
        "Comparison (saved earlier for these two scenarios)":
            "Confronto (salvato in precedenza per questi due scenari)",
        "Comparison written in {s} s": "Confronto scritto in {s} s",
        "Comparison translated from {language} in {s} s":
            "Confronto tradotto (da: {language}) in {s} s",
        "Translating the comparison from {language} ... {s} s":
            "Traduzione del confronto (da: {language}) ... {s} s",
        "all": "tutti",
        "Long run of the current policies (biomass, % of start)":
            "Lungo periodo delle politiche attuali (biomassa, % dell'inizio)",
        "Long run of the current policies, {probe}; trained on {train} rollouts (biomass, % of start)":
            "Lungo periodo delle politiche attuali, {probe}; addestrate su rollout di {train} (biomassa, % dell'inizio)",
        "{n} year": "{n} anno",
        "{n} years": "{n} anni",
        "{n} day": "{n} giorno",
        "{n} days": "{n} giorni",
        "Waiting for the first probe": "In attesa della prima sonda",
        "No starting biomass: {names}": "Nessuna biomassa iniziale: {names}",
        "Update {step}: frozen policies, seed {seed} | {n} probes":
            "Aggiornamento {step}: politiche congelate, seme {seed} | {n} sonde",
        "Viable {viable}/{present}, V {score}": "Vitali {viable}/{present}, V {score}",
        "long-run years {years}": "anni del lungo periodo {years}",
        "worst {name}: {why}": "peggiore {name}: {why}",
        "worst {name}: {margin} to {why}": "peggiore {name}: {margin} da {why}",
        "floor in ~{years} yr": "soglia minima tra ~{years} anni",
        "floor": "soglia minima",
        "ceiling": "soglia massima",
        "drift": "deriva",
        "extinct": "estinto",
        "Progress unavailable; see terminal for details":
            "Progressi non disponibili; vedi il terminale",
        "ARS reward per FG": "Premio ARS per FG",
        "{label}  display max = {pct}%": "{label}  massimo mostrato = {pct}%",
        "reward (log10 ratio)": "premio (rapporto log10)",
        "Long-run year (inference start = 0)": "Anno del lungo periodo (inizio dell'inferenza = 0)",
        "long-run biomass (log10 of % of start)": "biomassa del lungo periodo (log10 della % dell'inizio)",
        "Save plot as HTML...": "Salva grafico HTML...",
        "No data to save": "Nessun dato da salvare",
        "Saved: {name}": "Salvato: {name}",
        "Save inference plot as HTML": "Salva il grafico di inferenza come HTML",
        "HTML files": "File HTML",
        "All files": "Tutti i file",
        "tick {n}": "tick {n}",
        "day {n}": "giorno {n}",
        "PLOT": "GRAFICO",
    },
}


def translate(lang: str, text: str, **fields) -> str:
    """``text`` (an English template) in ``lang``, formatted with ``fields``."""
    out = CATALOG.get(lang, {}).get(text, text)
    return out.format(**fields) if fields else out


def fg_name(lang: str, fid: str) -> Optional[str]:
    """The FG's name in ``lang``, or None where the id itself is the name."""
    if lang == "en":
        return EN_FG_NAMES.get(fid)
    return FG_NAMES.get(lang, {}).get(fid)


def species_name(lang: str, name: str) -> str:
    """A ``member_species`` name in ``lang`` (unknown names unchanged)."""
    return SPECIES.get(lang, {}).get(str(name).strip().lower(), name)


def month_name(lang: str, month: int) -> str:
    """Full month name (``month`` 0-based), capitalised for a label."""
    name = MONTHS.get(lang, MONTHS["en"])[int(month) % 12]
    return name[:1].upper() + name[1:]


# ---- Flags ---------------------------------------------------------------
_UK_BLUE, _UK_RED, _WHITE = (1, 33, 105), (200, 16, 46), (255, 255, 255)
_SE_BLUE, _SE_YELLOW = (0, 106, 167), (254, 204, 0)
_IT_GREEN, _IT_WHITE, _IT_RED = (0, 146, 70), (244, 245, 240), (206, 43, 55)


def draw_flag(pg, surface, rect, lang: str) -> None:
    """Draw the flag of ``lang`` into ``rect`` (x, y, w, h), with a frame.

    Drawn with primitives, so the viewer needs no image files: the Union
    Jack (English), Sweden and Italy.
    """
    x, y, w, h = (int(v) for v in rect)
    old_clip = surface.get_clip()
    surface.set_clip(pg.Rect(x, y, w, h).clip(old_clip) if old_clip else
                     pg.Rect(x, y, w, h))
    try:
        if lang == "sv":
            surface.fill(_SE_BLUE, (x, y, w, h))
            bar = max(2, round(h * 0.2))
            vx = x + round(w * 5 / 16)
            surface.fill(_SE_YELLOW, (vx, y, bar, h))
            surface.fill(_SE_YELLOW, (x, y + (h - bar) // 2, w, bar))
        elif lang == "it":
            third = w / 3.0
            surface.fill(_IT_GREEN, (x, y, round(third), h))
            surface.fill(_IT_WHITE, (x + round(third), y,
                                     round(2 * third) - round(third), h))
            surface.fill(_IT_RED, (x + round(2 * third), y,
                                   w - round(2 * third), h))
        else:
            surface.fill(_UK_BLUE, (x, y, w, h))
            x1, y1 = x + w - 1, y + h - 1
            diag = max(2, round(h / 5))
            for a, b in (((x, y), (x1, y1)), ((x, y1), (x1, y))):
                pg.draw.line(surface, _WHITE, a, b, diag + 1)
                pg.draw.line(surface, _UK_RED, a, b, max(1, diag // 2))
            cross = max(3, round(h / 3))
            red = max(1, round(h / 5))
            surface.fill(_WHITE, (x + (w - cross) // 2, y, cross, h))
            surface.fill(_WHITE, (x, y + (h - cross) // 2, w, cross))
            surface.fill(_UK_RED, (x + (w - red) // 2, y, red, h))
            surface.fill(_UK_RED, (x, y + (h - red) // 2, w, red))
    finally:
        surface.set_clip(old_clip)
    pg.draw.rect(surface, (150, 150, 165), (x - 1, y - 1, w + 2, h + 2), 1)
