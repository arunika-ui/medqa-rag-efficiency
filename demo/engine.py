"""Search + evidence-selector engine used by the demo app.

It uses exactly the same BM25 index, query forms and evidence-only answer selector as
exp3_answer.py, so a question answered here gets the same result as in the experiments
(check with `python demo/engine.py --check`).
"""
import os, sys, pickle, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import BM25, load_chunks, query_forms, LETTERS, ROOT  # noqa: E402

CACHE = os.path.join(ROOT, "data", "demo_index_{tag}.pkl")


class Engine:
    def __init__(self, tag="c512", k1=1.5, b=0.75):
        path = CACHE.format(tag=tag)
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.meta, self.bm = pickle.load(f)
        else:
            chunks = load_chunks(tag)
            self.meta = [{"id": c["id"], "book": c["book"], "text": c["text"]} for c in chunks]
            self.bm = BM25([c["text"] for c in chunks], k1, b)
            with open(path, "wb") as f:
                pickle.dump((self.meta, self.bm), f, protocol=pickle.HIGHEST_PROTOCOL)
        self.an = self.bm.cv.build_analyzer()
        self.vocab = self.bm.cv.vocabulary_
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.idf = self.bm.idf
        self.words = np.array([len(m["text"].split()) for m in self.meta])

    # ---------- search
    def search(self, query, k):
        idx, sc, lat = self.bm.search([query], k)
        return idx[0], sc[0], float(lat[0]) * 1000

    # ---------- evidence-only selector (same as exp3_answer.read)
    def option_terms(self, options):
        toks = [set(self.vocab[t] for t in self.an(v) if t in self.vocab) for v in options.values()]
        common = set.intersection(*toks)
        return [np.array(sorted(t - common), dtype=np.int64) for t in toks]

    def option_scores(self, options, chunk_idx, weights=None):
        ot = self.option_terms(options)
        sub = self.bm.raw_tf[chunk_idx]
        out = []
        for t in ot:
            if len(t) == 0 or len(chunk_idx) == 0:
                out.append(0.0); continue
            pres = (sub[:, t] > 0).toarray().astype(np.float32)
            cov = pres @ self.idf[t] / self.idf[t].sum()
            out.append(float(cov.sum() if weights is None else (cov * weights).sum()))
        return out, ot

    # ---------- one question, one configuration
    def answer(self, q, mode="q+opts", k=5, tau=None, seed=0):
        """mode: 'q' | 'q+opts' | 'per-option' | 'random'. tau: compression threshold (uses top-20)."""
        t0 = time.perf_counter()
        res = {"mode": mode, "k": k, "tau": tau}
        if mode == "per-option":
            per = {}
            for L in LETTERS:
                idx, sc, _ = self.search(q["question"] + " " + q["options"][L], 10)
                per[L] = (idx, sc)
            scores = [float(per[L][1][:3].mean()) for L in LETTERS]
            res.update(per_option=per, chunks=[], chunk_scores=[])
            terms = self.option_terms(q["options"])
        else:
            if mode == "random":
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(self.meta), k, replace=False); sc = np.zeros(k)
            else:
                idx, sc, _ = self.search(query_forms(q)[mode], 20 if tau is not None else k)
                if tau is not None:
                    keep = sc >= tau * sc[0]
                    idx, sc = idx[keep], sc[keep]
            scores, terms = self.option_scores(q["options"], idx)
            res.update(chunks=list(idx), chunk_scores=list(sc))
        best = [L for L, s in zip(LETTERS, scores) if s == max(scores)]
        res.update(scores=dict(zip(LETTERS, scores)), best=best,
                   terms={L: [self.inv_vocab[int(t)] for t in tt] for L, tt in zip(LETTERS, terms)},
                   words=int(self.words[res["chunks"]].sum()) if res["chunks"] else 0,
                   ms=(time.perf_counter() - t0) * 1000)
        gold = q.get("answer_idx")
        if gold:
            res["gold"] = gold
            res["credit"] = (gold in best) / len(best)
        return res


def _check():
    """Re-run four configurations on the full test set and compare with results/tieaware_test.csv."""
    import pandas as pd
    from lib import load_questions
    eng = Engine()
    qs = load_questions("test")
    ref = pd.read_csv(os.path.join(ROOT, "results", "tieaware_test.csv")).set_index("config")["exp_acc"]
    cases = [("BM25 q only", dict(mode="q", k=5)), ("BM25 q+opts", dict(mode="q+opts", k=5)),
             ("K=20 + compression 0.8", dict(mode="q+opts", k=20, tau=0.8)), ("Per-option BM25 score", dict(mode="per-option"))]
    for name, kw in cases:
        acc = np.mean([eng.answer(q, **kw)["credit"] for q in qs])
        print(f"{name:28s} demo {acc:.4f}   paper {ref[name]:.4f}   {'MATCH' if abs(acc - ref[name]) < 1e-9 else 'DIFFERENT'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    if a.check: _check()
    else: Engine(); print("index ready")
