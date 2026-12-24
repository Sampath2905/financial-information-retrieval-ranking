import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
from data.data_loader import load_fiqa
from ranking.feature_engineering import FeatureBuilder
from evaluation.metrics import evaluate

builder = FeatureBuilder(load_fiqa(split="train")[0])
X_tr, y_tr, g_tr, _, _ = builder.build("train")
X_dev, y_dev, g_dev, pairs, qrels = builder.build("dev")

model = lgb.LGBMRanker(objective="lambdarank", n_estimators=500,
                       learning_rate=0.05, min_child_samples=50, random_state=42)
model.fit(X_tr, y_tr, group=g_tr,
          eval_set=[(X_dev, y_dev)], eval_group=[g_dev], eval_at=[10],
          callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])

results = {}
for (qid, doc_id), score in zip(pairs, model.predict(X_dev)):
    results.setdefault(qid, {})[doc_id] = float(score)

evaluate(qrels, results)
Path("models/trained").mkdir(parents=True, exist_ok=True)
model.booster_.save_model("models/trained/lambdamart.txt")