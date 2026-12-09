"""Step 1 - Research, once per document: build the context layer.

Lead agent (one per trial) delegates to focused sub-agents - one reads a slice of the
registry record, one reads the linked paper - then reconciles their output into evidence
records. Python then grounds every arm to RxNorm and writes the knowledge graph.
Run: uv run research.py
"""
import asyncio, json, os
from datetime import date
from typing import Literal
import networkx as nx
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from sources import DATA, RAW, TRIALS

load_dotenv()  # OPENAI_API_KEY and optional model overrides
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
LEAD_MODEL = os.getenv("LEAD_MODEL", "openai:gpt-6-luna")
SUB_MODEL = os.getenv("SUB_MODEL", "openai:gpt-6-luna")

# ---------- Schema: what an evidence record carries ----------
WhoCounted = Literal["everyone_randomised", "if_all_stayed_on_drug", "observed_at_timepoint", "unclear"]


class Arm(BaseModel):
    label: str = Field(description="Arm name as written in the source")
    drug: str = Field(description="Generic name, lower case, e.g. 'semaglutide', 'liraglutide', 'placebo'")
    dose_mg: float | None = Field(description="Maintenance dose per administration in mg; None for placebo")
    route: Literal["subcutaneous", "oral", "none"]
    frequency: str = Field(description="e.g. 'once weekly', 'once daily'")


class Result(BaseModel):
    outcome: str = Field(description="e.g. 'body weight change (%)', 'HbA1c change (%-points)', 'MACE (hazard ratio)'")
    timepoint_weeks: int | None
    arm: str = Field(description="Arm label this value belongs to, or 'A vs B' for a between-arm difference")
    value: float
    unit: str
    who_counted: WhoCounted = Field(description=(
        "everyone_randomised = all who started, even if they stopped the drug (treatment-policy; usual paper headline). "
        "if_all_stayed_on_drug = estimate had everyone kept taking it (trial-product). "
        "observed_at_timepoint = mean of those actually measured at that visit (typical registry results table)."))
    is_primary: bool
    source: Literal["registry", "paper"]
    quote: str = Field(description="Short verbatim snippet from the source supporting this value")


class SourceExtraction(BaseModel):
    population: str = Field(description="One line: who was studied")
    has_type2_diabetes: bool
    arms: list[Arm]
    results: list[Result] = Field(description="Primary outcome(s) and body-weight change, all arms; max ~12 rows")


class TrialRecord(SourceExtraction):
    nct_id: str
    acronym: str
    duration_weeks: int | None
    sources_agree: bool = Field(description="True if registry and paper numbers are consistent once who_counted is accounted for")
    reconciliation_note: str = Field(description="One or two sentences: what differed between sources and why")


# ---------- Agents ----------
EXTRACT = ("You extract PICO and results from ONE clinical-trial source. Report only what this source states. "
           "Keep every number exactly as written. Label who was counted carefully.")
registry_agent = Agent(SUB_MODEL, output_type=SourceExtraction, instructions=EXTRACT + " Source: ClinicalTrials.gov registry record (JSON slice).")
paper_agent = Agent(SUB_MODEL, output_type=SourceExtraction, instructions=EXTRACT + " Source: PubMed abstract of the trial's results paper.")
lead_agent = Agent(LEAD_MODEL, output_type=TrialRecord, deps_type=str, instructions=(
    "You are the lead research agent for ONE trial (its NCT ID is your dependency). Call read_registry and read_paper "
    "(if a paper exists), then reconcile them into one record. Keep results from BOTH sources when they count different "
    "people (e.g. paper -14.9% everyone_randomised vs registry -15.6% observed_at_timepoint) - never merge them. "
    "Drop exact duplicates, preferring the paper. Do not invent values."))


def registry_slice(study: dict) -> str:
    """Only what extraction needs: ~3-8k tokens instead of the full record (up to ~200k tokens)."""
    p, r = study["protocolSection"], study.get("resultsSection", {})
    keep = lambda o: o["type"] == "PRIMARY" or ("body weight" in o["title"].lower() and "change" in o["title"].lower())
    outcomes = [{k: o.get(k) for k in ("type", "title", "timeFrame", "unitOfMeasure", "paramType", "populationDescription", "groups", "denoms", "classes")}
                for o in r.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []) if keep(o)][:4]
    for o in outcomes:
        for g in o["groups"] or []:
            g.pop("description", None)
    return json.dumps({"conditions": p["conditionsModule"], "design": p["designModule"].get("designInfo"),
                       "eligibility": p["eligibilityModule"].get("eligibilityCriteria", "")[:1500],
                       "arms": p["armsInterventionsModule"], "primary_and_weight_outcomes": outcomes})


@lead_agent.tool
async def read_registry(ctx: RunContext[str]) -> SourceExtraction:
    """Delegate to the registry sub-agent: extract PICO + results from this trial's registry record."""
    study = json.loads((RAW / f"{ctx.deps}.json").read_text(encoding="utf-8"))
    return (await registry_agent.run(registry_slice(study), usage=ctx.usage)).output


@lead_agent.tool
async def read_paper(ctx: RunContext[str]) -> SourceExtraction | str:
    """Delegate to the paper sub-agent: extract PICO + results from the paper linked to this trial."""
    pmids = LINKS[ctx.deps]["linked"]
    if not pmids:
        return "No paper links back to this trial. Use the registry only."
    paper = json.loads((RAW / f"PMID{pmids[0]}.json").read_text(encoding="utf-8"))
    return (await paper_agent.run(f"{paper['title']} ({paper['journal']} {paper['year']})\n\n{paper['abstract']}", usage=ctx.usage)).output


# ---------- Grounding (RxNorm) + knowledge graph: no LLM ----------
def ground(arm: Arm, rx: dict) -> dict:
    if arm.drug == "semaglutide" and arm.dose_mg:
        unit_doses = [d for d in rx["clinical_drugs"] if "Pen Injector" not in d["name"] and d["route"] == arm.route]
        hit = next((d for d in unit_doses if abs(d["dose_mg"] - arm.dose_mg) < 0.01), None)
        return {"rxcui": hit["rxcui"] if hit else rx["ingredient"]["rxcui"], "tty": "SCD" if hit else "IN",
                "name": hit["name"] if hit else "semaglutide"}
    if arm.drug in rx["comparators"]:
        return {"rxcui": rx["comparators"][arm.drug], "tty": "IN", "name": arm.drug}
    return {"rxcui": None, "tty": None, "name": arm.drug}  # placebo: no concept


def build_graph(records: list[TrialRecord], rx: dict) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    ing = rx["ingredient"]
    g.add_node(f"RXCUI:{ing['rxcui']}", kind="Ingredient", label=ing["name"])
    for b in rx["brands"]:
        g.add_edge(f"RXCUI:{b['rxcui']}", f"RXCUI:{ing['rxcui']}", rel="BRAND_OF")
        g.nodes[f"RXCUI:{b['rxcui']}"].update(kind="Brand", label=b["name"])
    for rec in records:
        study = json.loads((RAW / f"{rec.nct_id}.json").read_text(encoding="utf-8"))
        t = f"NCT:{rec.nct_id}"
        g.add_node(t, kind="Trial", label=rec.acronym)
        for arm in rec.arms:
            c = ground(arm, rx)
            if c["rxcui"]:
                d = f"RXCUI:{c['rxcui']}"
                g.add_node(d, kind="ClinicalDrug" if c["tty"] == "SCD" else "Ingredient", label=c["name"])
                g.add_edge(t, d, rel="TESTS", arm=arm.label)
                if c["tty"] == "SCD":
                    g.add_edge(d, f"RXCUI:{ing['rxcui']}", rel="HAS_INGREDIENT")
        for m in study["derivedSection"]["conditionBrowseModule"].get("meshes", []):
            g.add_node(f"MESH:{m['id']}", kind="Condition", label=m["term"])
            g.add_edge(t, f"MESH:{m['id']}", rel="STUDIES")
        if rec.has_type2_diabetes:
            g.add_node("MESH:D003924", kind="Condition", label="Diabetes Mellitus, Type 2")
            g.add_edge(t, "MESH:D003924", rel="STUDIES")
        for pmid in LINKS[rec.nct_id]["linked"]:
            g.add_node(f"PMID:{pmid}", kind="Paper", label=f"PMID {pmid}")
            g.add_edge(t, f"PMID:{pmid}", rel="REPORTED_IN")
    return g


def evidence_rows(rec: TrialRecord) -> list[dict]:
    pmid = (LINKS[rec.nct_id]["linked"] or [None])[0]
    return [r.model_dump() | {"nct_id": rec.nct_id, "acronym": rec.acronym,
                              "source_ref": f"PMID:{pmid}" if r.source == "paper" else f"https://clinicaltrials.gov/study/{rec.nct_id}",
                              "review_status": "agent_reconciled"}  # a person would flip this to "reviewed"
            for r in rec.results]


async def research(nct: str) -> TrialRecord:
    result = await lead_agent.run(f"Research trial {nct}.", deps=nct)
    print(f"  {nct}: {len(result.output.results)} results, {result.usage.requests} model calls, "
          f"{result.usage.input_tokens:,} input tokens")
    return result.output.model_copy(update={"nct_id": nct})  # IDs come from the link step, not the model


async def main():
    rx = json.loads((DATA / "rxnorm.json").read_text())
    records = await asyncio.gather(*(research(n) for n in TRIALS))
    g = build_graph(records, rx)
    layer = {
        "ontology": rx,
        "graph": nx.node_link_data(g, edges="edges"),
        "trials": {r.nct_id: r.model_dump(exclude={"results"}) for r in records},
        "evidence": [row for r in records for row in evidence_rows(r)],
        "metadata": {
            "as_of": date.today().isoformat(),
            "coverage": f"{len(records)} semaglutide trials: " + ", ".join(r.acronym for r in records),
            "gaps": [f"{r.acronym}: no paper links back to the trial; registry only" for r in records if not LINKS[r.nct_id]["linked"]],
            "who_counted": Result.model_fields["who_counted"].description,
            "review": "Records are agent-reconciled, not yet human-reviewed.",
        },
    }
    (DATA / "context_layer.json").write_text(json.dumps(layer, indent=1))
    print(f"Context layer: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges, {len(layer['evidence'])} evidence rows")


LINKS = json.loads((DATA / "links.json").read_text())
if __name__ == "__main__":
    asyncio.run(main())
