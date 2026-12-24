import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from data.data_loader import load_fiqa

corpus, queries, qrels = load_fiqa(split="test")
df = pd.read_csv("results/comparison/per_query_ndcg10.csv", index_col=0)
df.index = df.index.astype(str)

diff = df["LambdaMART"] - df["SBERT"]
print("Queries:", len(df))
print("LambdaMART better than SBERT:", (diff > 0).sum())
print("LambdaMART worse than SBERT:", (diff < 0).sum())
print("Same:", (diff == 0).sum())
print("No relevant document in LambdaMART top 10:", (df["LambdaMART"] == 0).sum())

rows = []
for label, ids in [("biggest gain", diff.nlargest(5).index),
                   ("biggest loss", diff.nsmallest(5).index)]:
    for qid in ids:
        relevant = [d for d, r in qrels[qid].items() if r > 0]
        rows.append({
            "case": label,
            "query_id": qid,
            "query": queries[qid],
            "SBERT": df.loc[qid, "SBERT"],
            "LambdaMART": df.loc[qid, "LambdaMART"],
            "relevant_text": corpus[relevant[0]]["text"][:300],
        })

out = Path("results/evaluation")
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "error_cases.csv", index=False, encoding="utf-8-sig")
print("Saved", out / "error_cases.csv")