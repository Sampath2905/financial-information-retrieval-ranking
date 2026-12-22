import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_corpus, preprocess_queries

corpus, queries, qrels = load_fiqa(split="dev")
docs = preprocess_corpus(corpus)
processed_queries = preprocess_queries(queries)

doc_ids = list(docs)
vec = TfidfVectorizer(analyzer=lambda tokens: tokens, sublinear_tf=True)
matrix = vec.fit_transform(docs[d]["tokens"] for d in doc_ids)

results = {}
for qid, q in processed_queries.items():
    scores = linear_kernel(vec.transform([q["tokens"]]), matrix).ravel()
    top = np.argsort(scores)[::-1][:100]
    results[qid] = {doc_ids[i]: float(scores[i]) for i in top}

k = [1, 5, 10, 100]
print(EvaluateRetrieval.evaluate(qrels, results, k, ignore_identical_ids=False))
print(EvaluateRetrieval.evaluate_custom(qrels, results, k, metric="mrr"))