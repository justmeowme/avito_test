import sys

import pandas as pd

from candidates import get_known, get_popular, get_together, get_wrote_after, get_wrote_both, rank
from common import ANSWER, CUT, REQUESTS
from history import load, load_catalog
from metrics import ndcg, recall

submit = "submit" in sys.argv
now = 0 if submit else CUT

catalog = load_catalog()
data = load(now, catalog, pd.read_parquet(REQUESTS) if submit else None)
known = get_known(data.own, now)
together, _ = get_together(data.own, data.chains)
wrote, _ = get_wrote_after(data.own, data.chains)
both, _ = get_wrote_both(data.own, data.chains)
popular = get_popular(data.requests, catalog, data.items)
everything = [known, together, wrote, both, popular]

if submit:
    result = rank(everything, data.banned)
    top = result[result["place"] <= 10].groupby("request")["item_id"].apply(lambda s: " ".join(s.astype(str)))
    data.requests["item_ids"] = data.requests["request"].map(top).fillna("")
    data.requests[["request_id", "item_ids"]].to_csv(ANSWER, index=False)
    print("записали", len(data.requests), "ответов в", ANSWER)
else:
    answers_count = data.answers.groupby("request").size()
    print(f"запросов: {data.total}, с ответом: {len(answers_count)}")
    for name, sources in {
        "популярное": [popular],
        "смотрели вместе": [together],
        "открыл, потом написал": [wrote],
        "писал обоим": [both],
        "знакомое": [known],
        "все вместе": everything,
    }.items():
        hits = data.answers.merge(rank(sources, data.banned), on=["request", "item_id"])
        print(f"{name}: ndcg@10 {ndcg(hits, answers_count).mean():.4f}, recall@100 {recall(hits, answers_count).mean():.4f}")
