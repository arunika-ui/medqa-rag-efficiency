"""Main test-set table with tie-free accuracy (1/n credit when the right option is among n tied best options),
95% bootstrap CIs and paired sign-flip permutation tests; Holm correction over 15 comparisons with the control.
Run after exp3_answer.py (needs results/e3_exppreds_test.json)."""
import json, numpy as np, pandas as pd
e=json.load(open('results/e3_exppreds_test.json')); a=pd.read_csv('results/e3_answer_test.csv').set_index('config')
CTRL="c512 | random-context | K=5"; REF="c512 | bm25:q+opts | K=5"
SEL=[("random","Random guess"),("longest option","Longest option"),("corpus-frequency prior","Corpus-frequency prior"),(CTRL,"Random-context control"),("c512 | bm25:q | K=5","BM25 q only"),(REF,"BM25 q+opts"),("c512 | bm25:q+opts | K=5 | score-weighted","BM25 q+opts score-weighted"),("c512 | bm25:metamap+opts | K=5","BM25 MetaMap+opts"),("c512 | lsa:q+opts | K=5","LSA q+opts"),("c512 | rrf:bm25(q+opts)+lsa(q+opts) | K=5","Hybrid RRF BM25+LSA"),("c512 | rrf:bm25(q,q+opts,metamap+opts) | K=5","Multi-query RRF"),("c512 | bm25:q+opts | K=20 | compress tau=0.8","K=20 + compression 0.8"),("c512 | per-option BM25 | mean top3 score","Per-option BM25 score"),("c512 | per-option BM25 + reader | K=5","Per-option retrieval + reader"),("c256 | bm25:q+opts | K=10","256-token chunks K=10"),("c1024 | bm25:q+opts | K=3","1024-token chunks K=3")]
rng=np.random.default_rng(1)
def perm_p(x,y,B=20000):
    d=np.array(x)-np.array(y); obs=abs(d.mean()); s=rng.choice([-1,1],size=(B,len(d)))
    return (np.sum(np.abs((s*d).mean(1))>=obs-1e-12)+1)/(B+1)
rows=[]
for k,l in SEL:
    r={'config':l,'acc_tiebreak':a.loc[k,'acc'],'exp_acc':a.loc[k,'exp_acc'],'exp_ci':f"[{a.loc[k,'exp_ci_lo']:.3f}, {a.loc[k,'exp_ci_hi']:.3f}]",'tie_rate':a.loc[k,'tie_rate']}
    r['p_vs_ctrl']=np.nan if k==CTRL else perm_p(e[k],e[CTRL]); r['p_vs_bm25qopts']=np.nan if k==REF else perm_p(e[k],e[REF]); rows.append(r)
df=pd.DataFrame(rows); m=df.p_vs_ctrl.notna(); ps=df.loc[m,'p_vs_ctrl'].values; o=np.argsort(ps); adj=np.empty(len(ps)); run=0
for rank,i in enumerate(o): run=max(run,(len(ps)-rank)*ps[i]); adj[i]=min(1,run)
df.loc[m,'p_vs_ctrl_holm15']=adj
df.to_csv('results/tieaware_test.csv',index=False); print(df.round(4).to_string())
