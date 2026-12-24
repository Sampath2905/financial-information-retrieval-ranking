from beir.retrieval.evaluation import EvaluateRetrieval

def evaluate(qrels, results, k=(1, 5, 10, 100)):
    scores = EvaluateRetrieval.evaluate(qrels, results, list(k), ignore_identical_ids=False)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, results, list(k), metric="mrr")
    print(*scores, mrr, sep="\n")