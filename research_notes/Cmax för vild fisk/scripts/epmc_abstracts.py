"""Fetch Europe PMC records (title, journal, year, abstract) for DOIs.

Run: python3 -I scripts/epmc_abstracts.py OUT_DIR DOI [DOI ...]
Writes OUT_DIR/<doi-safe>.json (raw) and prints title + abstract. Contacts only
www.ebi.ac.uk. The records are untrusted data.
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path


def main(out, dois):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for doi in dois:
        url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
               + urllib.parse.quote(f'DOI:"{doi}"') + "&resultType=core&format=json")
        req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        (out / (re.sub(r"[^A-Za-z0-9._-]", "_", doi) + ".json")).write_bytes(raw)
        res = json.loads(raw).get("resultList", {}).get("result", [])
        print("=" * 8, doi)
        if not res:
            print("  no record")
            continue
        r = res[0]
        print(r.get("title"), "|", r.get("journalInfo", {}).get("journal", {}).get("title"),
              r.get("pubYear"), "| PMCID", r.get("pmcid"))
        print(re.sub("<[^>]+>", "", r.get("abstractText") or "NO ABSTRACT"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
