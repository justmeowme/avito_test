import numpy as np
import pandas as pd

def ndcg(hits, answers_count, k=10):
    gain = 1 / np.log2(np.arange(1, k + 1) + 1)
    top = hits[hits["place"] <= k]
    dcg = pd.Series(gain[top["place"] - 1], index=top["request"]).groupby(level=0).sum()
    idcg = answers_count.clip(upper=k).map(lambda n: gain[:n].sum())
    return (dcg / idcg).fillna(0)

def recall(hits, answers_count, k=100):
    found = hits[hits["place"] <= k].groupby("request").size()
    return (found / answers_count).fillna(0)

if __name__ == "__main__":
    hits = pd.DataFrame({"request": [1, 1] + [3] * 10, "place": [1, 4] + list(range(1, 11))})
    answers_count = pd.Series({1: 3, 2: 1, 3: 12})
    by_hand = (1 + 1 / np.log2(5)) / (1 + 1 / np.log2(3) + 1 / 2)
    assert np.allclose(ndcg(hits, answers_count), [by_hand, 0, 1])
    assert np.allclose(recall(hits, answers_count), [2 / 3, 0, 10 / 12])
    print("метрики считаются верно")
