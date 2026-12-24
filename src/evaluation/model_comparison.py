import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import lightgbm as lgb
import pytrec_eval
from scipy.stats import ttest_rel
from beir.retrieval.evaluation import EvaluateRetrieval

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_queries
from ranking.feature_engineering import FeatureBuilder

HYBRID_WEIGHT = 5  # replace with your best dev weight

corpus, queries, _ = load_fiqa(split="test")
b = FeatureBuilder(corpus)
X, _, _, pairs, qrels = b.build("test")
pq = preprocess_queries(queries)
embs = b.model.encode([pq[q]["cleaned"] for q in pq], normalize_embeddings=True)

def top(scores):
    return {b.doc_ids[i]: float(scores[i]) for i in np.argsort(scores)[::-1][:100]}

runs = {m: {} for m in ["TF-IDF", "BM25", "SBERT", "Hybrid", "LambdaMART"]}
for qid, emb in zip(pq, embs):
    tokens = pq[qid]["tokens"]
    tf = (b.matrix @ b.tfidf.transform([tokens]).T).toarray().ravel()
    runs["TF-IDF"][qid] = top(tf)
    runs["BM25"][qid] = top(b.bm25.get_scores(tokens))
    runs["SBERT"][qid] = top(b.doc_emb @ emb)
    fused = {}
    for name, w in (("BM25", 1), ("SBERT", HYBRID_WEIGHT)):
        for rank, d in enumerate(runs[name][qid], 1):
            fused[d] = fused.get(d, 0) + w / (60 + rank)
    runs["Hybrid"][qid] = dict(sorted(fused.items(), key=lambda x: -x[1])[:100])

model = lgb.Booster(model_file="models/trained/lambdamart.txt")
for (qid, d), s in zip(pairs, model.predict(X)):
    runs["LambdaMART"].setdefault(qid, {})[d] = float(s)

rows, per_query = [], {}
judge = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
for name, run in runs.items():
    ndcg, mp, rec, prec = EvaluateRetrieval.evaluate(
        qrels, run, [10, 100], ignore_identical_ids=False)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, run, [10], metric="mrr")
    rows.append({"Model": name, **ndcg, **mp, **rec, **prec, **mrr})
    per_query[name] = {q: v["ndcg_cut_10"] for q, v in judge.evaluate(run).items()}

out = Path("results/comparison")
out.mkdir(parents=True, exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv(out / "test_results.csv", index=False)
pd.DataFrame(per_query).to_csv(out / "per_query_ndcg10.csv")
print(table.to_string(index=False))

ids = list(per_query["LambdaMART"])
for name in runs:
    if name != "LambdaMART":
        p = ttest_rel([per_query["LambdaMART"][q] for q in ids],
                      [per_query[name][q] for q in ids]).pvalue
        print(f"LambdaMART vs {name}: p = {p:.4g}")