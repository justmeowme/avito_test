import sys

import lightgbm as lgb
import pandas as pd

from common import ANSWER, ANSWER_EXTRA, MODEL, REQUESTS, REQUESTS_EXTRA
from metrics import ndcg, recall

NOT_FEATURES = ["request", "item_id", "hit", "n_answers", "request_id"]


def read_table(days):
    return pd.read_parquet(MODEL / f"table_{days}.parquet")


def train_model(train, features):
    is_stop = train["request"] % 5 == 0
    fit, stop = train[~is_stop], train[is_stop]
    model = lgb.LGBMRanker(
        objective="lambdarank", lambdarank_truncation_level=15, n_estimators=1500, learning_rate=0.05, num_leaves=31,
        min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=0, verbose=-1,
    )
    return model.fit(
        fit[features], fit["hit"], group=fit.groupby("request", sort=False).size(),
        eval_X=stop[features], eval_y=stop["hit"], eval_group=[stop.groupby("request", sort=False).size()],
        eval_at=[10], eval_metric="ndcg", callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def add_place(test, model, features, categories):
    test["microcat_id"] = test["microcat_id"].astype("category").cat.set_categories(categories)
    test["score"] = model.predict(test[features])
    test = test.sort_values(["request", "score"], ascending=[True, False], kind="stable")
    test["place"] = test.groupby("request").cumcount() + 1
    return test


def write_answer(tops, requests_file, answer_file):
    top = pd.concat(tops).groupby("request_id")["item_id"].apply(lambda s: " ".join(s.astype(str))).rename("item_ids")
    answer = pd.read_parquet(requests_file, columns=["request_id"]).join(top, on="request_id").fillna({"item_ids": ""})
    answer.to_csv(answer_file, index=False)
    print("записали", len(answer), "ответов в", answer_file)


# без слова это проверка, submit пишет answer.csv, extra пишет answer_extra.csv
mode = sys.argv[1] if len(sys.argv) > 1 else "check"
train_days = [4, 3, 2] if mode == "check" else [4, 3, 2, 1]

# номера запросов в разных отсечках повторяются, поэтому сдвигаем
train = pd.concat([read_table(days).assign(request=lambda t: t["request"] + days * 100_000) for days in train_days], ignore_index=True)
train["microcat_id"] = train["microcat_id"].astype("category")
features = [c for c in train.columns if c not in NOT_FEATURES]
categories = train["microcat_id"].cat.categories
model = train_model(train, features)

if mode == "check":
    test = add_place(read_table(1), model, features, categories)
    answers_count = test.groupby("request")["n_answers"].first()
    hits = test[test["hit"] == 1]
    # место кандидата до модели, по правилам
    by_rules = hits.assign(place=hits["rule_place"])
    print(f"запросов с ответом: {len(answers_count)}, кандидатов на запрос: {len(test) / len(answers_count):.0f}")
    print(f"NDCG@10 правила: {ndcg(by_rules, answers_count).mean():.4f}")
    print(f"NDCG@10 модель:  {ndcg(hits, answers_count).mean():.4f}")
    print(f"Recall@100 кандидатов: {recall(by_rules, answers_count).mean():.4f}")
    print(f"Recall всех кандидатов: {recall(by_rules, answers_count, k=len(test)).mean():.4f}")
else:
    files = [MODEL / "table_0.parquet"] if mode == "submit" else sorted(MODEL.glob("extra_*.parquet"))
    tops = []
    for file in files:
        test = add_place(pd.read_parquet(file), model, features, categories)
        tops.append(test.loc[test["place"] <= 10, ["request_id", "item_id"]])
    write_answer(tops, *((REQUESTS, ANSWER) if mode == "submit" else (REQUESTS_EXTRA, ANSWER_EXTRA)))
