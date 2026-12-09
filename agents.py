"""Step 2 - Analysis, per question: two agents, same model, different context.

rag_agent      : searches chunks of the raw registry JSON + abstracts by embedding similarity (Chroma).
context_agent  : reads the context layer through typed tools (ontology -> graph -> evidence -> metadata).
"""
import json, os, time
import networkx as nx
from dotenv import load_dotenv
from pydantic_ai import Agent
import rag_index
from sources import DATA

load_dotenv()  # OPENAI_API_KEY and optional model overrides
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
QA_MODEL = os.getenv("QA_MODEL", "openai:gpt-6-luna")
STYLE = "Answer concisely in markdown with a small table where useful. Cite the source of every number."

# ---------------- RAG baseline ----------------
INDEX = rag_index.load()  # local Chroma collection; None until rag_index.py has run

rag_agent = Agent(QA_MODEL, instructions=(
    "Answer questions about semaglutide clinical trials using ONLY passages returned by search_documents "
    "(chunks of ClinicalTrials.gov records and PubMed abstracts). You may search up to 4 times. " + STYLE))


@rag_agent.tool_plain
def search_documents(query: str, k: int = 20) -> list[dict]:
    """Similarity search over document chunks. Returns the top-k chunks with their source file."""
    hits = INDEX.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "text": t} for m, t in zip(hits["metadatas"][0], hits["documents"][0])]


# ---------------- Context-layer agent ----------------
LAYER = json.loads((DATA / "context_layer.json").read_text()) if (DATA / "context_layer.json").exists() else None
GRAPH = nx.node_link_graph(LAYER["graph"], edges="edges") if LAYER else None

context_agent = Agent(QA_MODEL, instructions=(
    "Answer questions about semaglutide clinical trials from the context layer. Work in this order: "
    "resolve_concept (names -> RxNorm IDs) -> find_trials (knowledge graph) -> get_evidence (reviewed records) -> "
    "describe_layer (coverage, gaps, definitions). Never mix results that count different people (who_counted) in one "
    "comparison; say which you used. State coverage gaps. " + STYLE))


@context_agent.tool_plain
def resolve_concept(name: str) -> dict:
    """Ground a drug or brand name (e.g. 'Wegovy', 'Ozempic', 'semaglutide 2.4 mg') to RxNorm concepts."""
    rx, n = LAYER["ontology"], name.lower()
    brand = next((b for b in rx["brands"] if b["name"].lower() in n), None)
    if brand or rx["ingredient"]["name"] in n:
        return {"ingredient": rx["ingredient"], "matched_brand": brand, "all_brands": rx["brands"],
                "note": "Brands share one ingredient RxCUI; filter trials by dose and route, not brand name."}
    if n in rx["comparators"]:
        return {"ingredient": {"rxcui": rx["comparators"][n], "name": n}}
    return {"error": f"'{name}' not in ontology"}


@context_agent.tool_plain
def find_trials(ingredient_rxcui: str, dose_mg: float | None = None, route: str | None = None,
                condition: str | None = None, exclude_condition: str | None = None) -> list[dict]:
    """Graph traversal: trials that TEST a drug with this ingredient, optionally filtered by dose (mg), route
    ('subcutaneous'|'oral'), condition label (e.g. 'Obesity') and excluded condition (e.g. 'Type 2')."""
    ing = f"RXCUI:{ingredient_rxcui}"
    hits = []
    for t in (n for n, d in GRAPH.nodes(data=True) if d["kind"] == "Trial"):
        drugs = [v for _, v, d in GRAPH.out_edges(t, data=True) if d["rel"] == "TESTS"
                 and (v == ing or GRAPH.has_edge(v, ing))]
        conds = [GRAPH.nodes[v]["label"] for _, v, d in GRAPH.out_edges(t, data=True) if d["rel"] == "STUDIES"]
        trial = LAYER["trials"][t[4:]]
        arms = [a for a in trial["arms"] if a["drug"] == "semaglutide"]
        if not drugs or (route and not any(a["route"] == route for a in arms)) \
                or (dose_mg and not any(a["dose_mg"] and abs(a["dose_mg"] - dose_mg) < 0.01 for a in arms)) \
                or (condition and not any(condition.lower() in c.lower() for c in conds)) \
                or (exclude_condition and any(exclude_condition.lower() in c.lower() for c in conds)):
            continue
        hits.append({"nct_id": t[4:], "acronym": GRAPH.nodes[t]["label"], "population": trial["population"],
                     "conditions": conds, "arms": trial["arms"], "drug_concepts": [GRAPH.nodes[d]["label"] for d in drugs],
                     "papers": [v for _, v, d in GRAPH.out_edges(t, data=True) if d["rel"] == "REPORTED_IN"]})
    return hits


@context_agent.tool_plain
def get_evidence(nct_ids: list[str], outcome_contains: str = "weight", who_counted: str | None = None) -> list[dict]:
    """Evidence records (with provenance) for the given trials, filtered by outcome text and optionally who_counted
    ('everyone_randomised' | 'if_all_stayed_on_drug' | 'observed_at_timepoint')."""
    return [r for r in LAYER["evidence"] if r["nct_id"] in nct_ids and outcome_contains.lower() in r["outcome"].lower()
            and (who_counted is None or r["who_counted"] == who_counted)]


@context_agent.tool_plain
def describe_layer() -> dict:
    """Coverage, known gaps, as-of date and field definitions of the context layer."""
    return LAYER["metadata"]


# ---------------- Run + trace for the UI ----------------
async def ask(agent: Agent, question: str) -> dict:
    t0 = time.perf_counter()
    r = await agent.run(question)
    calls = {p.tool_call_id: p for m in r.all_messages() for p in m.parts if p.part_kind == "tool-call"}
    trace = [{"tool": calls[p.tool_call_id].tool_name, "args": calls[p.tool_call_id].args, "returned": p.content}
             for m in r.all_messages() for p in m.parts if p.part_kind == "tool-return" and p.tool_call_id in calls]
    return {"answer": r.output, "trace": trace, "seconds": round(time.perf_counter() - t0, 1),
            "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens, "requests": r.usage.requests}
