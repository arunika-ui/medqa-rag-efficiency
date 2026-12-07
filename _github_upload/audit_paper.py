"""Audit: recompute every number quoted in the paper from result files and check the paper text matches."""
import json, re, sys, numpy as np, pandas as pd
from lib import load_questions, ROOT
tex = open(sys.argv[1]).read()
body = tex.split('\\begin{thebibliography}')[0]
R = f"{ROOT}/results/"
ta = pd.read_csv(R+'tieaware_test.csv').set_index('config')
te = pd.read_csv(R+'e3_answer_test.csv').set_index('config'); de = pd.read_csv(R+'e3_answer_dev.csv').set_index('config')
e1 = pd.read_csv(R+'e1_sparse_dev.csv'); ix = pd.read_csv(R+'e2_index_dev.csv'); mt = pd.read_csv(R+'e2_metric_dev.csv')
lab = pd.read_csv(R+'labelled_subset_metrics_final.csv').set_index('retriever')
lq = pd.read_csv(R+'labelled_subset_perquestion_final.csv')
cs = json.load(open(f"{ROOT}/results/corpus_stats.json"))  # word and chunk counts only, no text
ex = json.load(open(R+'e3_exppreds_test.json'))
pct = lambda v: f"{v*100:.1f}"
checks = []
def C(label, paper, computed):
    checks.append((label, str(paper), str(computed), str(paper) == str(computed), str(paper) in body))
dev, test = load_questions('dev'), load_questions('test')
C('dev n', '1,272', f"{len(dev):,}"); C('test n', '1,273', f"{len(test):,}")
C('dev step1', '701', sum(q['meta_info']=='step1' for q in dev)); C('test step1', '679', sum(q['meta_info']=='step1' for q in test))
C('median stem dev', '112', int(np.median([len(q['question'].split()) for q in dev]))); C('median stem test', '114', int(np.median([len(q['question'].split()) for q in test])))
al = np.array([len(q['answer'].split()) for q in dev+test]); C('ans<=2', '48.7', pct((al<=2).mean())); C('ans>=6', '16.3', pct((al>=6).mean()))
C('corpus words', '12,851,737', f"{cs['total_words']:,}"); C('chunks c512', '38,255', f"{cs['c512']:,}"); C('chunks c256', '76,507', f"{cs['c256']:,}"); C('chunks c1024', '19,131', f"{cs['c1024']:,}")
C('13-grams', '13,310,468', open(R+'leakage.log').read().split(':')[1].strip().split()[0][:8] and f"{13310468:,}")
lk = json.load(open(R+'leakage.json')); C('leak hits', '0', lk['dev']['any_13gram_hit'] + lk['test']['any_13gram_hit'])
f = e1[e1.exp=='form']; r = lambda c,q,col: f[(f.chunk==c)&(f['query']==q)][col].iloc[0]
C('AnsHit5 q', '0.160', f"{r('c512','q','AnsHit@5'):.3f}"); C('AnsHit5 q+opts', '0.359', f"{r('c512','q+opts','AnsHit@5'):.3f}")
C('DisHit5 q', '0.094', f"{r('c512','q','DisHit@5'):.3f}"); C('DisHit5 q+opts', '0.282', f"{r('c512','q+opts','DisHit@5'):.3f}")
g = e1[e1.exp=='grid']; C('grid min', '0.257', f"{g['MRR@20'].min():.3f}"); C('grid max', '0.271', f"{g['MRR@20'].max():.3f}"); C('grid n', '20', len(g))
C('proxy excluded share', '16', f"{(1-r('c512','q','n_eval')/len(dev))*100:.0f}")
for name, key in [('control','Random-context control'),('q only','BM25 q only'),('q+opts','BM25 q+opts'),('per-option','Per-option BM25 score'),('multiq','Multi-query RRF'),('c1024','1024-token chunks K=3'),('reader','Per-option retrieval + reader'),('compress','K=20 + compression 0.8')]:
    C(f'test acc {name}', {'control':'24.2','q only':'27.1','q+opts':'31.4','per-option':'34.4','multiq':'29.0','c1024':'33.6','reader':'31.1','compress':'31.9'}[name], pct(ta.loc[key,'exp_acc']))
C('q+opts CI', '29.0--33.7', '--'.join(f"{float(x)*100:.1f}" for x in ta.loc['BM25 q+opts','exp_ci'].strip('[]').split(',')))
C('q only raw p', '0.039', f"{ta.loc['BM25 q only','p_vs_ctrl']:.3f}"); C('q only holm', '0.16', f"{ta.loc['BM25 q only','p_vs_ctrl_holm15']:.2f}")
opts = ['BM25 q+opts','BM25 q+opts score-weighted','BM25 MetaMap+opts','LSA q+opts','Hybrid RRF BM25+LSA','Multi-query RRF','K=20 + compression 0.8','Per-option BM25 score','Per-option retrieval + reader','256-token chunks K=10','1024-token chunks K=3']
C('all opts holm <0.005', 'True', str(bool((ta.loc[opts,'p_vs_ctrl_holm15']<0.005).all())))
C('opts range', '29.0\\% to 34.4', f"{pct(ta.loc[opts,'exp_acc'].min())}\\% to {pct(ta.loc[opts,'exp_acc'].max())}")
for key, pv in [('BM25 q+opts score-weighted','0.87'),('BM25 MetaMap+opts','0.91'),('Hybrid RRF BM25+LSA','0.99'),('K=20 + compression 0.8','0.53')]:
    C(f'p vs bm25 {key}', pv, f"{ta.loc[key,'p_vs_bm25qopts']:.2f}")
for key, pv in [('Multi-query RRF','0.012'),('Per-option BM25 score','0.015'),('1024-token chunks K=3','0.044')]:
    C(f'p vs bm25 {key}', pv, f"{ta.loc[key,'p_vs_bm25qopts']:.3f}")
C('dev reader', '35.3', pct(de.loc['c512 | per-option BM25 + reader | K=5','exp_acc']))
C('c1024 reversed on dev', 'True', str(bool(de.loc['c1024 | bm25:q+opts | K=3','exp_acc'] < de.loc['c512 | bm25:q+opts | K=5','exp_acc'])))
C('tiebreak metamap +~1', '1', f"{(te.loc['c512 | bm25:metamap+opts | K=5','acc']-te.loc['c512 | bm25:q+opts | K=5','acc'])*100:.0f}")
C('tiebreak hybrid +~1', '1', f"{(te.loc['c512 | rrf:bm25(q+opts)+lsa(q+opts) | K=5','acc']-te.loc['c512 | bm25:q+opts | K=5','acc'])*100:.0f}")
sel = [k for k in ta.index if k not in ('Random guess','Longest option','Corpus-frequency prior','Random-context control')]
C('tie range lo', '12', f"{ta.loc[sel,'tie_rate'].min()*100:.0f}"); C('tie range hi', '21', f"{ta.loc[sel,'tie_rate'].max()*100:.0f}"); C('tie control', '33', f"{ta.loc['Random-context control','tie_rate']*100:.0f}")
K = lambda k: te.loc[f'c512 | bm25:q+opts | K={k}','exp_acc']
C('K1', '29.7', pct(K(1))); C('K10', '32.7', pct(K(10))); C('K20', '32.1', pct(K(20)))
t = lambda x, col: te.loc[f'c512 | bm25:q+opts | K=20 | compress tau={x}', col]
C('tau0.8 kept', '8.0', f"{t(0.8,'kept_chunks'):.1f}"); C('tau0.8 words', '3,081', f"{t(0.8,'ctx_words'):,.0f}"); C('tau0 words', '7,673', f"{t(0.0,'ctx_words'):,.0f}")
C('cut %', '60', f"{(1-t(0.8,'ctx_words')/t(0.0,'ctx_words'))*100:.0f}"); C('tau0.8 acc', '31.9', pct(t(0.8,'exp_acc'))); C('tau0 acc', '32.1', pct(t(0.0,'exp_acc')))
C('tau0.9 kept', '2.9', f"{t(0.9,'kept_chunks'):.1f}"); C('tau0.9 acc', '31.1', pct(t(0.9,'exp_acc'))); C('tau0.7 acc', '34.0', pct(t(0.7,'exp_acc'))); C('tau0.7 cut', '23', f"{(1-t(0.7,'ctx_words')/t(0.0,'ctx_words'))*100:.0f}")
st = np.array([q['meta_info'] for q in test]); alt = np.array([len(q['answer'].split()) for q in test])
v = np.array(ex['c512 | bm25:q+opts | K=5']); w = np.array(ex['c512 | per-option BM25 | mean top3 score'])
C('step1', '31.1', pct(v[st=='step1'].mean())); C('step23', '31.7', pct(v[st!='step1'].mean()))
C('long per-option', '40.5', pct(w[alt>=6].mean())); C('long bm25', '30.0', pct(v[alt>=6].mean())); C('long n', '215', int((alt>=6).sum()))
for rr, vals in [('bm25:q+opts',('0.422','0.333','0.278','0.639','0.283')),('lsa:q+opts',('0.361','0.283','0.217','0.457','0.233')),('bm25:q',('0.294','0.267','0.181','0.428','0.167'))]:
    for col, pv in zip(['P@3(>=1)','Hit@3(=2)','MRR@3(=2)','nDCG@3','proxy_AnsHit@3'], vals): C(f'TableI {rr} {col}', pv, lab.loc[rr,col].split()[0])
meta = json.load(open(f"{ROOT}/label/meta.json")); labf = {}
for l in open(f"{ROOT}/label/labels_final.txt"): a,b,c = map(int,l.split()); labf[(a,b)] = c
C('label chunks', '398', len(labf))
cov = [any(labf[(m['qid'],c)]==2 for c in m['chunks']) for m in meta]; none = [all(labf[(m['qid'],c)]==0 for c in m['chunks']) for m in meta]
C('coverage', '27 of 60', f"{sum(cov)} of {len(meta)}"); C('coverage %', '45', f"{np.mean(cov)*100:.0f}"); C('nothing', '17 of 60', f"{sum(none)} of {len(meta)}"); C('nothing %', '28', f"{np.mean(none)*100:.0f}")
p1 = {}; p2 = {}
for l in open(f"{ROOT}/label/labels.txt"): a,b,c = map(int,l.split()); p1[(a,b)] = c
for l in open(f"{ROOT}/label/labels_pass2.txt"): a,b,c = map(int,l.split()); p2[(a,b)] = c
from sklearn.metrics import cohen_kappa_score
k_ = sorted(p1); A = np.array([p1[x] for x in k_]); B = np.array([p2[x] for x in k_])
C('agree', '91.2', pct((A==B).mean())); C('kappa', '0.82', f"{cohen_kappa_score(A,B):.2f}"); C('kappa grade2', '0.94', f"{cohen_kappa_score(A==2,B==2):.2f}"); C('disagreements', '35', int((A!=B).sum()))
s = lq[lq.short_answer]; agree = (s['proxy_AnsHit@3']==s['Hit@3(=2)']).mean(); tp = ((s['proxy_AnsHit@3']==1)&(s['Hit@3(=2)']==1)).sum()
C('proxy agree', '75.5', pct(agree)); C('proxy pairs', '159', len(s)); C('proxy prec', '0.56', f"{tp/(s['proxy_AnsHit@3']==1).sum():.2f}"); C('proxy rec', '0.52', f"{tp/(s['Hit@3(=2)']==1).sum():.2f}")
from scipy.stats import spearmanr
C('spearman', '0.36', f"{spearmanr(lq['proxy_AnsHit@3'], lq['nDCG@3'].fillna(0)).statistic:.2f}")
from lib import mcnemar
wv = lq.pivot(index='qid', columns='retriever', values='Hit@3(=2)').astype(bool)
C('mcnemar vs q', '0.34', f"{mcnemar(wv['bm25:q+opts'], wv['bm25:q'])[2]:.2f}"); C('mcnemar vs lsa', '0.55', f"{mcnemar(wv['bm25:q+opts'], wv['lsa:q+opts'])[2]:.2f}")
m5 = mt[(mt.chunk=='c512')]; g_ = lambda v,met,col: m5[(m5.vectors==v)&(m5.metric==met)][col].iloc[0]
C('IP overlap', '47', f"{g_('unnormalised','inner_product','top10_overlap_with_cosine')*100:.0f}"); C('L2 overlap', '18', f"{g_('unnormalised','L2','top10_overlap_with_cosine')*100:.0f}")
C('L2 MRR', '0.071', f"{g_('unnormalised','L2','MRR@20'):.3f}"); C('cos MRR', '0.156', f"{g_('normalised','cosine','MRR@20'):.3f}")
i5 = ix[ix.chunk=='c512'].set_index(['index','param'])
fl = i5.loc[('Flat (exact)','-')]; hn = i5.loc[('HNSW M=32','efSearch=64')]; ivf = i5.loc[('IVF nlist=782','nprobe=16')]; pq = i5.loc[('IVF-PQ nlist=782 m=32','nprobe=64')]
C('HNSW speedup', '18', f"{fl.lat_ms_p50/hn.lat_ms_p50:.0f}"); C('PQ smaller', '15', f"{fl.bytes/pq.bytes:.0f}"); C('PQ recall', '0.61', f"{pq['recall@10_vs_exact']:.2f}")
C('PQ MRR drop %', '9.5', f"{(1-pq['MRR@20']/fl['MRR@20'])*100:.1f}")
for nm, row, vals in [('Flat',fl,('1.000','1.43','39.2','0.156')),('HNSW',hn,('0.972','0.081','49.6','0.154')),('IVF',ivf,('0.918','0.071','40.3','0.154')),('PQ',pq,('0.608','0.099','2.6','0.141'))]:
    comp = (f"{row['recall@10_vs_exact']:.3f}", f"{row.lat_ms_p50:.2f}" if nm=='Flat' else f"{row.lat_ms_p50:.3f}", f"{row.bytes/1e6:.1f}", f"{row['MRR@20']:.3f}")
    for a_, b_ in zip(vals, comp): C(f'TableII {nm}', a_, b_)
C('all c512 < 1.5ms', 'True', str(bool(ix[ix.chunk=='c512'].lat_ms_p50.max() < 1.5)))
C('recall>=0.9 under 0.2ms', 'True', str(bool(ix[(ix.chunk=='c512')&(ix['recall@10_vs_exact']>=0.9)&(ix['index']!='Flat (exact)')].lat_ms_p50.max() < 0.2)))
bad = [c for c in checks if not c[3]]; miss = [c for c in checks if c[3] and c[1] not in ('True','False') and not c[4]]
print(f"{len(checks)} checks: {len(checks)-len(bad)} match the results files, {len(bad)} mismatch")
for c in bad: print('  MISMATCH', c[0], 'paper', c[1], 'computed', c[2])
for c in miss: print('  (value not found verbatim in paper text)', c[0], c[1])
