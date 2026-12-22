import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sentence_transformers import SentenceTransformer
from beir.retrieval.evaluation import EvaluateRetrieval

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_corpus, preprocess_queries

corpus, queries, qrels = load_fiqa(split="dev")
docs = preprocess_corpus(corpus)
processed_queries = preprocess_queries(queries)
doc_ids = list(docs)
query_ids = list(processed_queries)

model = SentenceTransformer("all-MiniLM-L6-v2")

out = Path("dataset/processed")
out.mkdir(parents=True, exist_ok=True)
cache = Path("models/embeddings/corpus_minilm.npy")
cache.parent.mkdir(parents=True, exist_ok=True)

if cache.exists():
    doc_emb = np.load(cache)
else:
    doc_emb = model.encode([docs[d]["combined_text"] for d in doc_ids],
                           batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True)
    np.save(cache, doc_emb)

query_emb = model.encode([processed_queries[q]["cleaned"] for q in query_ids],
                         normalize_embeddings=True)

results = {}
for qid, emb in zip(query_ids, query_emb):
    scores = doc_emb @ emb
    top = np.argsort(scores)[::-1][:100]
    results[qid] = {doc_ids[i]: float(scores[i]) for i in top}

(out / "sbert_dev.json").write_text(json.dumps(results))

k = [1, 5, 10, 100]
print(EvaluateRetrieval.evaluate(qrels, results, k, ignore_identical_ids=False))
print(EvaluateRetrieval.evaluate_custom(qrels, results, k, metric="mrr"))