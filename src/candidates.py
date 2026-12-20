import numpy as np
import pandas as pd

from common import DAY, HOUR

TOP = 100

ACTION_WEIGHT = {"1 просмотр": 1, "2 просмотра и больше": 3.5, "избранное": 9}
AGE_LIMITS = [-1, HOUR, 6 * HOUR, DAY, 3 * DAY, 7 * DAY, 30 * DAY]
AGE_WEIGHT = [3, 1.6, 1, 0.5, 0.2, 0.1]
TOGETHER_WEIGHT = 0.5
WROTE_WEIGHT = 0.5
POPULAR_NEAR_WEIGHT = 0.1
POPULAR_WEIGHT = 0.02

# 1. то, что человек уже открывал
def get_known(own, now):
    known = own[~own["msg"] & (own["item_id"] != own["anchor"])].copy()
    action = np.select([known["fav"], known["n"] >= 2], ["избранное", "2 просмотра и больше"], "1 просмотр")
    age = pd.cut(now - known["last"], AGE_LIMITS, labels=AGE_WEIGHT).astype(float)
    known["score"] = pd.Series(action, index=known.index).map(ACTION_WEIGHT) * age
    return known

# последние объявления человека на полке, от них ищем похожие
def last_items(own, count):
    seeds = own.sort_values("last", ascending=False)
    seeds["order"] = seeds.groupby("request").cumcount()
    return seeds.loc[seeds["order"] < count, ["request", "item_id", "order", "anchor"]]

# чем свежее объявление, тем больше его вес
# weight это сила связи как есть, share она же ток с поправкой на популярность

def spread(seeds, pairs):
    links = seeds.merge(pairs, on="item_id")
    links["from_anchor"] = links["weight"].where(links["item_id"] == links["anchor"], 0)
    fresh = 0.7 ** links["order"]
    links["weight"], links["share"] = links["weight"] * fresh, links["share"] * fresh
    links = links.groupby(["request", "other"], sort=False).agg(weight=("weight", "sum"), share=("share", "sum"), links=("weight", "size"), from_anchor=("from_anchor", "sum"))
    return links.reset_index().rename(columns={"other": "item_id"})

# из найденного оставляем незнакомое человеку
def only_new(found, own, by, weight, top=TOP):
    seen = pd.MultiIndex.from_frame(own[["request", "item_id"]])
    new = found[~pd.MultiIndex.from_frame(found[["request", "item_id"]]).isin(seen)].copy()
    new["place"] = new.groupby("request")[by].rank(method="first", ascending=False)
    new["score"] = weight / np.sqrt(new["place"])
    return new[new["place"] <= top]

# 2. смотрели вместе с последними объявлениями человека на этой полке

def get_together(own, chains, seeds=5, by="weight"):
    left = last_items(own, seeds)

    # чем дальше сосед, тем меньше вес
    chain, item = chains["chain"].to_numpy(), chains["item_id"].to_numpy()
    needed = chains["item_id"].isin(left["item_id"]).to_numpy()
    pairs = []
    for step in range(1, 6):
        same = chain[:-step] == chain[step:]
        forward, back = same & needed[:-step], same & needed[step:]
        pairs.append(pd.DataFrame({"item_id": item[:-step][forward], "other": item[step:][forward], "weight": 1 / step}))
        pairs.append(pd.DataFrame({"item_id": item[step:][back], "other": item[:-step][back], "weight": 1 / step}))
    pairs = pd.concat(pairs).groupby(["item_id", "other"], sort=False)["weight"].sum().reset_index()
    
    opened = chains["item_id"].value_counts()
    pairs["share"] = pairs["weight"] / np.sqrt(pairs["item_id"].map(opened) * pairs["other"].map(opened))

    together = spread(left, pairs)
    return only_new(together, own, by, TOGETHER_WEIGHT), together

# 3. другие люди открывали объявление человека, а потом за сутки написали другому

def get_wrote_after(own, chains, seeds=10, by="share"):
    left = last_items(own, seeds)
    wrote = chains.loc[chains["msg_t"].notna(), ["chain", "item_id", "msg_t"]].rename(columns={"item_id": "other"})
    opened = chains.loc[chains["item_id"].isin(left["item_id"]) & chains["chain"].isin(wrote["chain"]), ["chain", "item_id", "t"]]
    pairs = opened.merge(wrote, on="chain")
    pairs = pairs[(pairs["item_id"] != pairs["other"]) & (pairs["msg_t"] > pairs["t"]) & (pairs["msg_t"] <= pairs["t"] + DAY)]
    pairs = pairs.groupby(["item_id", "other"], sort=False).size().rename("weight").reset_index()
    # доля тех, кто после этого объявления написал кандидату
    pairs["share"] = pairs["weight"] / (pairs["item_id"].map(chains["item_id"].value_counts()) + 5)

    found = spread(left, pairs)
    return only_new(found, own, by, WROTE_WEIGHT), found

def get_wrote_both(own, chains, seeds=10, by="share"):
    left = last_items(own[own["msg"] | own["fav"]], seeds)
    wrote = chains.loc[chains["msg_t"].notna(), ["chain", "item_id", "msg_t"]]
    pairs = wrote[wrote["item_id"].isin(left["item_id"])].merge(wrote.rename(columns={"item_id": "other", "msg_t": "other_t"}), on="chain")
    pairs = pairs[(pairs["item_id"] != pairs["other"]) & ((pairs["msg_t"] - pairs["other_t"]).abs() <= 2 * DAY)]
    pairs = pairs.groupby(["item_id", "other"], sort=False).size().rename("weight").reset_index()
    pairs["share"] = pairs["weight"] / (pairs["item_id"].map(wrote["item_id"].value_counts()) + 5)

    found = spread(left, pairs)
    return only_new(found, own, by, WROTE_WEIGHT), found

def get_popular(requests, catalog, items):
    shown = catalog[catalog["shelf"].isin(requests["shelf"])].join(items[["msgs_3d", "actions_3d"]], on="item_id").fillna({"msgs_3d": 0, "actions_3d": 0})
    shown = shown.sort_values(["msgs_3d", "actions_3d"], ascending=False)
    near = shown.groupby(["shelf", "location_id"]).head(30)[["shelf", "location_id", "item_id"]]
    near["score"] = POPULAR_NEAR_WEIGHT / np.sqrt(near.groupby(["shelf", "location_id"]).cumcount() + 1)
    wide = shown.groupby("shelf").head(30)[["shelf", "item_id"]]
    wide["score"] = POPULAR_WEIGHT / np.sqrt(wide.groupby("shelf").cumcount() + 1)
    near = requests[["request", "shelf", "location_id"]].merge(near, on=["shelf", "location_id"])
    wide = requests[["request", "shelf"]].merge(wide, on="shelf")
    return pd.concat([near, wide])[["request", "item_id", "score"]]

# складываем очки источников
def rank(sources, banned):
    result = pd.concat([s[["request", "item_id", "score"]] for s in sources]).groupby(["request", "item_id"])["score"].sum().reset_index()
    result = result[~pd.MultiIndex.from_frame(result[["request", "item_id"]]).isin(pd.MultiIndex.from_frame(banned))]
    result = result.sort_values(["request", "score"], ascending=[True, False])
    result["place"] = result.groupby("request").cumcount() + 1
    return result
