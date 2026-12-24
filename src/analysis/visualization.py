from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/comparison/test_results.csv").set_index("Model")
ax = df[["NDCG@10", "MAP@10", "MRR@10", "Recall@10"]].plot.bar(figsize=(10, 5), rot=0)
ax.set_title("Retrieval performance on FiQA test split")
ax.set_ylabel("Score")
ax.set_xlabel("")

out = Path("results/graphs")
out.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out / "model_comparison.png", dpi=200)
print("Saved", out / "model_comparison.png")