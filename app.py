"""Side-by-side: RAG agent vs context-layer agent.  Run: uv run streamlit run app.py"""
import asyncio, json
import pandas as pd
import streamlit as st
from agents import INDEX, LAYER, GRAPH, ask, context_agent, rag_agent, QA_MODEL

QUESTIONS = [
    "How much weight do adults with obesity (without diabetes) lose on semaglutide 2.4 mg vs placebo? Give per-trial numbers.",
    "Which trials tested Wegovy in people with type 2 diabetes, and what weight loss did they see?",
    "Compare oral vs injectable semaglutide: which trials and what weight change?",
    "For STEP 1, why do different sources report -14.9%, -15.6% and -16.9% weight change?",
    "Which trials compare semaglutide against another active drug rather than placebo?",
]

st.set_page_config(page_title="RAG vs Context Layer", layout="wide")
st.title("RAG vs Context Layer · semaglutide, 10 trials")
st.caption(f"Same model for both agents: `{QA_MODEL}`. Only the context differs.")
if LAYER is None:
    st.error("No context layer yet. Run `uv run sources.py` then `uv run research.py`.")
    st.stop()
if INDEX is None:
    st.error("No complete RAG index yet. Run `uv run rag_index.py`, then restart the app.")
    st.stop()

ask_tab, layer_tab = st.tabs(["Ask both agents", "Inspect the context layer"])

with ask_tab:
    q = st.selectbox("Pick a question", QUESTIONS)
    q = st.text_input("…or edit it", q)
    if st.button("Run both", type="primary"):
        async def both():
            return await asyncio.gather(ask(rag_agent, q), ask(context_agent, q))
        with st.spinner("Both agents are working…"):
            st.session_state.results = asyncio.run(both())
    for col, name, res in zip(st.columns(2), ["RAG agent (similarity search over chunks)", "Context-layer agent (ontology → graph → evidence)"],
                              st.session_state.get("results", [None, None])):
        with col:
            st.subheader(name)
            if not res:
                continue
            a, b, c, d = st.columns(4)
            a.metric("Input tokens", f"{res['input_tokens']:,}")
            b.metric("Output tokens", f"{res['output_tokens']:,}")
            c.metric("Model calls", res["requests"])
            d.metric("Seconds", res["seconds"])
            st.markdown(res["answer"])
            with st.expander(f"Trace: {len(res['trace'])} tool calls"):
                for t in res["trace"]:
                    st.markdown(f"**{t['tool']}** `{json.dumps(t['args']) if not isinstance(t['args'], str) else t['args']}`")
                    st.json(t["returned"], expanded=False)

with layer_tab:
    m = LAYER["metadata"]
    st.markdown(f"**Coverage** (as of {m['as_of']}): {m['coverage']}  \n**Gaps:** {'; '.join(m['gaps']) or 'none'}  \n**Review:** {m['review']}")
    st.markdown("#### Knowledge graph (RxNorm-grounded)")
    colors = {"Ingredient": "#f4a261", "Brand": "#e9c46a", "ClinicalDrug": "#f6bd60", "Trial": "#2a9d8f", "Condition": "#8ecae6", "Paper": "#cdb4db"}
    dot = ["digraph G { rankdir=LR; node [style=filled, shape=box, fontname=Helvetica, fontsize=10]; edge [fontsize=8, color=gray40];"]
    for n, d in GRAPH.nodes(data=True):
        dot.append(f'"{n}" [label="{d["label"]}\\n{n}", fillcolor="{colors[d["kind"]]}"];')
    for u, v, d in GRAPH.edges(data=True):
        dot.append(f'"{u}" -> "{v}" [label="{d["rel"]}"];')
    st.graphviz_chart("\n".join(dot) + "}", width="stretch")
    st.markdown("#### Evidence records (with provenance)")
    st.dataframe(pd.DataFrame(LAYER["evidence"]), width="stretch", hide_index=True)
    st.markdown("#### Ontology: RxNorm concepts for semaglutide")
    st.dataframe(pd.DataFrame(LAYER["ontology"]["brands"] + LAYER["ontology"]["clinical_drugs"]), hide_index=True)
