import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_corpus, preprocess_queries


class FeatureBuilder:
    def __init__(self, corpus):
        docs = preprocess_corpus(corpus)
        self.doc_ids = list(docs)
        tokens = [docs[d]["tokens"] for d in self.doc_ids]
        self.doc_sets = [set(t) for t in tokens]
        self.doc_len = [len(t) for t in tokens]
        self.bm25 = BM25Okapi(tokens)
        self.tfidf = TfidfVectorizer(analyzer=lambda t: t, sublinear_tf=True)
        self.matrix = self.tfidf.fit_transform(tokens)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.doc_emb = np.load("models/embeddings/corpus_minilm.npy")

    def features(self, tokens, emb):
        terms = set(tokens)
        bm = self.bm25.get_scores(tokens)
        sem = self.doc_emb @ emb
        tf = (self.matrix @ self.tfidf.transform([tokens]).T).toarray().ravel()
        bm_rank = {i: r for r, i in enumerate(np.argsort(bm)[::-1][:100], 1)}
        sem_rank = {i: r for r, i in enumerate(np.argsort(sem)[::-1][:100], 1)}
        candidates = sorted(set(bm_rank) | set(sem_rank))
        rows = [[
            bm[i], tf[i], sem[i],
            1 / bm_rank[i] if i in bm_rank else 0,
            1 / sem_rank[i] if i in sem_rank else 0,
            len(terms & self.doc_sets[i]) / max(len(terms), 1),
            self.doc_len[i], len(tokens),
        ] for i in candidates]
        return candidates, rows

    def build(self, split):
        _, queries, qrels = load_fiqa(split=split)
        pq = preprocess_queries(queries)
        embs = self.model.encode([pq[q]["cleaned"] for q in pq],
                                 normalize_embeddings=True)
        X, y, groups, pairs = [], [], [], []
        for qid, emb in zip(pq, embs):
            candidates, rows = self.features(pq[qid]["tokens"], emb)
            X.extend(rows)
            for i in candidates:
                y.append(qrels.get(qid, {}).get(self.doc_ids[i], 0))
                pairs.append((qid, self.doc_ids[i]))
            groups.append(len(candidates))
        return np.array(X), np.array(y), groups, pairs, qrels

    def search(self, question, ranker, k=5):
        q = preprocess_queries({"q": question})["q"]
        emb = self.model.encode([q["cleaned"]], normalize_embeddings=True)[0]
        candidates, rows = self.features(q["tokens"], emb)
        scores = ranker.predict(np.array(rows))
        return [self.doc_ids[candidates[j]] for j in np.argsort(scores)[::-1][:k]]