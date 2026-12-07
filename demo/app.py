"""MedQA RAG retrieval demo.

Run from the repository folder:
    export MEDQA_DIR=/path/to/data_clean
    python prep.py                 # once, builds the textbook chunks
    streamlit run demo/app.py
"""
import os, sys, re, html, random
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lib import load_questions, ROOT, LETTERS  # noqa: E402
from engine import Engine  # noqa: E402

st.set_page_config(page_title="MedQA RAG Retrieval Demo", layout="wide")

MODES = {"Question only": "q", "Question + options": "q+opts",
         "One search per option": "per-option", "Random textbook pages (control)": "random"}


@st.cache_resource(show_spinner="Building the search index (first run only, about a minute)...")
def get_engine():
    return Engine()


@st.cache_data
def get_questions(split):
    return load_questions(split)


def highlight(text, words):
    out = html.escape(text)
    for w in sorted(set(words), key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(w)})\b", r"<mark>\1</mark>", out)
    return out


st.title("MedQA RAG Retrieval Demo")
st.caption("PBL-III project · Arunika Jain (2427030699) · Manipal University Jaipur · "
           "Searches 18 medical textbooks and picks an answer using only the retrieved text (no chatbot).")

tab_try, tab_compare, tab_results, tab_about = st.tabs(["Try a question", "Compare settings", "Results", "About"])

# ------------------------------------------------------------------ Try a question
with tab_try:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("1. Question")
        source = st.radio("Question source", ["MedQA test set", "MedQA dev set", "Type my own"], horizontal=False)
        if source == "Type my own":
            stem = st.text_area("Question", "A 45-year-old man has crushing chest pain radiating to the left arm. Which enzyme rises first?")
            opts = {L: st.text_input(f"Option {L}", v) for L, v in zip(LETTERS, ["Troponin I", "Myoglobin", "LDH", "AST"])}
            q = {"question": stem, "options": opts}
        else:
            qs = get_questions("test" if "test" in source else "dev")
            if "qi" not in st.session_state: st.session_state.qi = 0
            c1, c2 = st.columns([2, 1])
            st.session_state.qi = c1.number_input(f"Question number (0–{len(qs) - 1})", 0, len(qs) - 1, st.session_state.qi)
            if c2.button("Random"):
                st.session_state.qi = random.randrange(len(qs)); st.rerun()
            q = qs[int(st.session_state.qi)]
        st.subheader("2. Search settings")
        mode_name = st.selectbox("How to search", list(MODES), index=1)
        mode = MODES[mode_name]
        k = st.slider("Passages to keep (top-K)", 1, 20, 5, disabled=mode == "per-option")
        compress = st.checkbox("Drop weak passages (compression)", disabled=mode in ("per-option", "random"))
        tau = st.slider("Keep passages scoring at least this share of the best", 0.0, 0.9, 0.8, 0.1, disabled=not compress) if compress else None
        run = st.button("Search and answer", type="primary")

    with right:
        st.subheader("Question")
        st.write(q["question"])
        for L in LETTERS:
            st.write(f"**{L}.** {q['options'][L]}")
        if run or "last" in st.session_state:
            eng = get_engine()
            res = eng.answer(q, mode=mode, k=20 if compress else k, tau=tau if compress else None, seed=int(st.session_state.get("qi", 0)))
            st.session_state.last = True
            st.subheader("Answer picked from the retrieved text")
            best = res["best"]
            msg = f"Picked: **{' / '.join(best)}**" + (" (tie)" if len(best) > 1 else "")
            if "gold" in res:
                ok = res["credit"] == 1
                msg += f" · Correct answer: **{res['gold']}** · " + ("**Correct**" if ok else ("Partly correct (tie)" if res["credit"] > 0 else "**Wrong**"))
            st.markdown(msg)
            sc = pd.DataFrame({"Option": list(LETTERS), "Evidence score": [res["scores"][L] for L in LETTERS]}).set_index("Option")
            st.bar_chart(sc, horizontal=True, height=220)
            st.caption(f"Search time {res['ms']:.0f} ms · {len(res['chunks'])} passages · {res['words']:,} words passed to the selector")
            if mode == "per-option":
                st.markdown("**One search per option:** each option is searched together with the question; the option whose top-3 passages match best wins.")
                for L in LETTERS:
                    idx, sc_ = res["per_option"][L]
                    with st.expander(f"Option {L}: top-3 mean BM25 score {res['scores'][L]:.2f}"):
                        for j, s in zip(idx[:3], sc_[:3]):
                            m = eng.meta[j]
                            st.markdown(f"**{m['book'].replace('_', ' ')}** · score {s:.2f}")
                            st.markdown(highlight(m["text"], res["terms"][L]), unsafe_allow_html=True)
            else:
                st.markdown("**Retrieved passages** (option words highlighted)")
                allw = [w for L in LETTERS for w in res["terms"][L]]
                for r, (j, s) in enumerate(zip(res["chunks"], res["chunk_scores"]), 1):
                    m = eng.meta[j]
                    with st.expander(f"{r}. {m['book'].replace('_', ' ')}" + (f" · BM25 score {s:.2f}" if mode != "random" else " · random page")):
                        st.markdown(highlight(m["text"], allw), unsafe_allow_html=True)

# ------------------------------------------------------------------ Compare settings
with tab_compare:
    st.subheader("Run every setting on a batch of test questions")
    st.write("This repeats the experiment live on the first N test questions, so the numbers can be checked during the presentation.")
    n = st.slider("Number of test questions", 50, 1273, 200, 50)
    if st.button("Run comparison"):
        eng = get_engine(); qs = get_questions("test")[:n]
        cfgs = [("Random textbook pages (control)", dict(mode="random", k=5)), ("Question only, K=5", dict(mode="q", k=5)),
                ("Question + options, K=5", dict(mode="q+opts", k=5)), ("Question + options, compression 0.8", dict(mode="q+opts", k=20, tau=0.8)),
                ("One search per option", dict(mode="per-option"))]
        rows, bar = [], st.progress(0.0)
        for ci, (name, kw) in enumerate(cfgs):
            rs = [eng.answer(q, seed=i, **kw) for i, q in enumerate(qs)]
            rows.append({"Setting": name, "Accuracy (%)": round(100 * np.mean([r["credit"] for r in rs]), 1),
                         "Avg words passed": int(np.mean([r["words"] for r in rs])), "Avg time (ms)": round(np.mean([r["ms"] for r in rs]), 1)})
            bar.progress((ci + 1) / len(cfgs))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Tie-free accuracy (partial credit for ties). With all 1,273 questions this reproduces the paper's numbers; the random control uses a different random draw, so it can differ slightly.")

# ------------------------------------------------------------------ Results
with tab_results:
    st.subheader("Final results (test set, 1,273 questions)")
    t = pd.read_csv(os.path.join(ROOT, "results", "tieaware_test.csv"))
    t = t.rename(columns={"config": "Setting", "exp_acc": "Accuracy", "exp_ci": "95% CI", "p_vs_ctrl_holm15": "p vs control (Holm)"})
    t["Accuracy"] = (t["Accuracy"] * 100).round(1).astype(str) + "%"
    st.dataframe(t[["Setting", "Accuracy", "95% CI", "p vs control (Holm)"]], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.image(os.path.join(ROOT, "figures", "fig1_test_accuracy.png"), caption="Test accuracy with 95% confidence intervals")
    c2.image(os.path.join(ROOT, "figures", "fig2_context_budget.png"), caption="Accuracy vs amount of retrieved text")
    c3, c4 = st.columns(2)
    c3.image(os.path.join(ROOT, "figures", "fig3_index_tradeoff.png"), caption="Index speed vs recall")
    lab = pd.read_csv(os.path.join(ROOT, "results", "labelled_subset_metrics_final.csv"))
    c4.markdown("**Graded relevance (60 dev questions, top-3)**")
    c4.dataframe(lab, hide_index=True, width="stretch")

# ------------------------------------------------------------------ About
with tab_about:
    st.markdown("""
**What this project studies.** Retrieval-augmented generation (RAG) searches trusted documents before answering.
This project measures only the search step, on real US medical licensing exam questions (MedQA-USMLE),
using the 18 MedQA textbooks as the knowledge source.

**How an answer is picked.** No chatbot is used. For each option, the selector checks how many of the option's
distinctive words (weighted by rarity) appear in the retrieved passages, and picks the best-supported option.
So a better answer can only come from a better search.

**Main findings.** Searching with the question alone is no better than random pages (27.1% vs 24.2%).
Adding the four options to the search gives 31.4%, and one search per option gives 34.4%. Dropping the
weakest passages removes 60% of the text with no loss.

**Data.** The MedQA questions and textbooks are not included in this repository (research licence).
Download them from github.com/jind11/MedQA and set `MEDQA_DIR`.

**Paper.** Submitted to IEEE NICE–TEAS ASIA 2026. AI tools assisted with code, relevance grading and drafting; see the README.
""")
