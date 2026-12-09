# Context layer demo: semaglutide, 10 trials

Companion to *Beyond RAG: Building the Context Layer for Enterprise AI*. It shows the talk's main point in about 400 lines of code.

> Don't redo the research for every question. Build the context layer once, with focused agents, and let analysis agents read from it.

```
 RESEARCH (once per document)                    CONTEXT LAYER                     ANALYSIS (per question)
 ───────────────────────────                    ─────────────                     ───────────────────────
 sources.py   parse + link, no LLM          ──▶  ontology   (RxNorm)          ──▶  context_agent
              registry ↔ paper by NCT ID          knowledge graph (networkx)         resolve_concept → find_trials
 research.py  lead agent (Sol)                    evidence records + provenance      → get_evidence → describe_layer
                ├─ registry sub-agent (Luna)      metadata (coverage, gaps, as-of)
                └─ paper sub-agent    (Luna)                                      vs rag_agent
              reconcile → ground arms to RxNorm                                     search_documents (chunks of
                         → build graph                                              raw registry JSON + abstracts)
```

| File | Role | LLM? |
|---|---|---|
| `sources.py` | Downloads 10 ClinicalTrials.gov records, their PubMed abstracts, and the RxNorm concepts for semaglutide. A paper is linked to a trial only if the paper cites that trial's NCT ID. | No |
| `research.py` | A Pydantic AI lead agent per trial delegates to two sub-agents, each reading one source. It reconciles their output into a typed `TrialRecord`. Arms are then grounded to RxNorm and the knowledge graph is built. | Yes |
| `rag_index.py` | Chunks the raw documents and embeds them into a local Chroma store for the RAG baseline. The embedding model (all-MiniLM-L6-v2) runs on your machine and is downloaded (~80 MB) on first use. | Embeddings only |
| `agents.py` | The two question-answering agents. Both use the same model; only their context differs. | Yes |
| `app.py` | Streamlit UI that runs both agents side by side, plus a tab for inspecting the layer. | No |

## Run

Requires [uv](https://docs.astral.sh/uv/). Put your key in a `.env` file in this folder:

```
OPENAI_API_KEY=sk-...
```

Then:

```bash
uv sync
uv run sources.py      # ~30 s, free public APIs
uv run rag_index.py    # embeds the raw documents into data/chroma (local, several minutes on CPU)
uv run research.py     # builds data/context_layer.json (10 trials in parallel)
uv run streamlit run app.py
```

The lead research agent defaults to GPT-6.2 Sol (`openai:gpt-6.2-sol`). The sub-agents and both QA agents default to GPT-6 Luna (`openai:gpt-6-luna`). To change models, set `LEAD_MODEL`, `SUB_MODEL` or `QA_MODEL` in `.env`, using the Pydantic AI `provider:model` format. Providers other than OpenAI also need their Pydantic AI extra, e.g. `uv add "pydantic-ai-slim[anthropic]"`.

## The 10 trials and the traps they contain

| Trial | Why it's in the set |
|---|---|
| STEP 1, 3, 4, 5, 8, TEENS | Obesity trials of 2.4 mg. STEP 4 uses a withdrawal design. STEP 8 compares against liraglutide. STEP 5 has **no linked paper**, which shows up as a coverage gap. |
| STEP 2 | Obesity **with type 2 diabetes**. Its registry MeSH terms don't mention diabetes; the extraction picks that up. |
| SUSTAIN 1 | Diabetes trial of injectable semaglutide (Ozempic) at 0.5 mg and 1 mg. |
| PIONEER 1 | **Oral** semaglutide (Rybelsus), 3/7/14 mg. |
| SELECT | Cardiovascular outcomes. Its registry entry lists **STEP 1's paper** (PMID 33567185) as a result. The link step rejects it because that paper cites a different NCT ID. |

## What to look for in the UI

- **Brand → ingredient.** "Wegovy in type 2 diabetes" resolves through RxNorm: Wegovy (2553502) is a brand of semaglutide (1991302), then the graph returns STEP 2. The RAG agent can only match text, and "Wegovy" doesn't appear anywhere in the 10 registry records or abstracts.
- **Dose and route as concepts.** Each arm is grounded to an RxNorm clinical drug: 2.4 mg SC → 2554102, 14 mg oral → 2200644. "Oral vs injectable" then becomes a filter instead of a guess.
- **Who was counted.** STEP 1 reports −14.9% (everyone randomised), −16.9% (if everyone stayed on the drug) and −15.6% (observed at week 68, the registry figure). In the layer these are separate, labelled rows. RAG chunks lose the label.
- **Tokens.** The metrics row compares input tokens per question. The RAG agent reads 600-character chunks, 20 per search unless it asks for fewer or more. The context agent reads a few compact JSON records.
- **Coverage.** The context agent can say that STEP 5 has no linked paper. RAG has no way to know what's missing.

## Deliberate simplifications

- RAG uses a small local embedding model with Chroma and fixed-size chunks, with no reranker. It gets agentic multi-search to keep the comparison fair.
- Papers are PubMed **abstracts**; full text is licensed. Records are labelled `agent_reconciled`. In production, a person reviews them before they reach analysis.
- The ontology covers semaglutide and liraglutide only. Conditions use the MeSH IDs from the registry.
