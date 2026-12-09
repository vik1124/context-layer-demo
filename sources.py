"""Step 0 - Parse and link (no LLM).

Downloads the 10 registry records and their papers, links paper <-> trial by ID,
and pulls the RxNorm concepts for semaglutide. Run: uv run sources.py
"""
import json, re, xml.etree.ElementTree as ET
from pathlib import Path
import httpx

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
TRIALS = [  # 10 semaglutide trials: obesity, diabetes, oral, adolescent and CV-outcome designs
    "NCT03548935",  # STEP 1
    "NCT03552757",  # STEP 2 (obesity + type 2 diabetes)
    "NCT03611582",  # STEP 3
    "NCT03548987",  # STEP 4 (withdrawal)
    "NCT03693430",  # STEP 5 (no linked paper in registry -> coverage gap)
    "NCT04074161",  # STEP 8 (vs liraglutide)
    "NCT04102189",  # STEP TEENS
    "NCT02054897",  # SUSTAIN 1 (type 2 diabetes, Ozempic)
    "NCT02906930",  # PIONEER 1 (oral, Rybelsus)
    "NCT03574597",  # SELECT (cardiovascular outcomes)
]
CTGOV = "https://clinicaltrials.gov/api/v2/studies/{}"
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id={}"
RXNAV = "https://rxnav.nlm.nih.gov/REST"


def get(url: str) -> httpx.Response:
    r = httpx.get(url, timeout=60, follow_redirects=True)
    r.raise_for_status()
    return r


def fetch_pubmed(pmids: list[str]) -> dict[str, dict]:
    root = ET.fromstring(get(PUBMED.format(",".join(pmids))).text)
    papers = {}
    for a in root.iter("PubmedArticle"):
        pmid = a.findtext(".//PMID")
        papers[pmid] = {
            "pmid": pmid,
            "title": "".join(a.find(".//ArticleTitle").itertext()),
            "journal": a.findtext(".//Journal/ISOAbbreviation"),
            "year": a.findtext(".//PubDate/Year"),
            "nct_ids": [x.text for x in a.iter("AccessionNumber") if x.text.startswith("NCT")],
            "abstract": "\n".join(f"{e.get('Label', '')}: {''.join(e.itertext())}".strip(": ") for e in a.iter("AbstractText")),
        }
    return papers


def rxnorm_ontology(ingredient: str = "semaglutide") -> dict:
    """Ingredient, brand names (BN) and clinical drugs (SCD) with unit dose + route."""
    rxcui = get(f"{RXNAV}/rxcui.json?name={ingredient}").json()["idGroup"]["rxnormId"][0]
    groups = get(f"{RXNAV}/rxcui/{rxcui}/related.json?tty=BN+SCD").json()["relatedGroup"]["conceptGroup"]
    concepts = {g["tty"]: g.get("conceptProperties", []) for g in groups}
    drugs = []
    for c in concepts["SCD"]:
        n = c["name"]
        if m := re.match(r"([\d.]+) ML \w+ ([\d.]+) MG/ML", n):  # e.g. 0.75 ML semaglutide 3.2 MG/ML Auto-Injector -> 2.4 mg
            dose = round(float(m[1]) * float(m[2]), 2)
        else:
            dose = float(re.search(r"([\d.]+) MG", n)[1])
        drugs.append({"rxcui": c["rxcui"], "name": n, "dose_mg": dose, "route": "oral" if "Oral" in n else "subcutaneous"})
    return {
        "ingredient": {"rxcui": rxcui, "name": ingredient},
        "brands": [{"rxcui": c["rxcui"], "name": c["name"]} for c in concepts["BN"]],
        "clinical_drugs": drugs,
        "comparators": {"liraglutide": get(f"{RXNAV}/rxcui.json?name=liraglutide").json()["idGroup"]["rxnormId"][0]},
    }


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    links = {}
    for nct in TRIALS:
        study = get(CTGOV.format(nct)).json()
        (RAW / f"{nct}.json").write_text(json.dumps(study, indent=1))
        refs = [r["pmid"] for r in study["protocolSection"].get("referencesModule", {}).get("references", [])
                if r.get("type") == "RESULT" and r.get("pmid")]
        papers = fetch_pubmed(refs) if refs else {}
        for p in papers.values():
            (RAW / f"PMID{p['pmid']}.json").write_text(json.dumps(p, indent=1))
        # Link only papers that cite this trial back: the registry alone can point at a sister trial's paper.
        links[nct] = {"listed": refs, "linked": [p for p in refs if nct in papers.get(p, {}).get("nct_ids", [])]}
        print(nct, study["protocolSection"]["identificationModule"].get("acronym"), links[nct])
    (DATA / "links.json").write_text(json.dumps(links, indent=1))
    (DATA / "rxnorm.json").write_text(json.dumps(rxnorm_ontology(), indent=1))
    print("RxNorm concepts saved to data/rxnorm.json")
