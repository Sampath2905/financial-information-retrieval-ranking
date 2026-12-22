import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rank_bm25 import BM25Okapi
from beir.retrieval.evaluation import EvaluateRetrieval

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_corpus, preprocess_queries

corpus, queries, qrels = load_fiqa(split="dev")
docs = preprocess_corpus(corpus)
processed_queries = preprocess_queries(queries)
doc_ids = list(docs)

bm25 = BM25Okapi([docs[d]["tokens"] for d in doc_ids])
bm25_run = {}
for qid, q in processed_queries.items():
    scores = bm25.get_scores(q["tokens"])
    top = np.argsort(scores)[::-1][:100]
    bm25_run[qid] = {doc_ids[i]: float(scores[i]) for i in top}

out = Path("dataset/processed")
(out / "bm25_dev.json").write_text(json.dumps(bm25_run))
sbert_run = json.loads((out / "sbert_dev.json").read_text())

def rrf(weight, k=60):
    fused = {}
    for qid in processed_queries:
        scores = {}
        for run, w in ((bm25_run, 1.0), (sbert_run, weight)):
            ranked = sorted(run[qid], key=run[qid].get, reverse=True)
            for rank, doc_id in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0) + w / (k + rank)
        top = sorted(scores, key=scores.get, reverse=True)[:100]
        fused[qid] = {d: scores[d] for d in top}
    return fused

for weight in [1, 2, 3, 5]:
    ndcg, _map, recall, _p = EvaluateRetrieval.evaluate(
        qrels, rrf(weight), [10, 100], ignore_identical_ids=False)
    print(f"SBERT weight {weight}:", ndcg, _map, recall)