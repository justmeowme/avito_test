# анализ опорных

import pandas as pd

from common import CLEAN_CATALOG, CLEAN_HISTORY, CUT, DAY, REQUESTS, REQUESTS_EXTRA, TEST_WINDOW

SHELF = ["microcat_id", "region_id"]  # полка: категория + регион
catalog = pd.read_parquet(CLEAN_CATALOG)

# запрос это человек + полка, куда он заглянул за 6 часов до CUT, опорное это последнее открытое там объявление
# ответ это кому он написал на этой полке за сутки после CUT

hist = pd.read_parquet(CLEAN_HISTORY / "part_0.parquet", columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"}).merge(catalog, on="item_id")
past = hist[hist["t"] < CUT]
anchors = past[(past["t"] >= CUT - TEST_WINDOW) & (past["event"] == "view")].sort_values("t").drop_duplicates(["user_id"] + SHELF, keep="last")
future = hist[(hist["t"] >= CUT) & (hist["t"] < CUT + DAY) & (hist["event"] == "first_text_message")]

print("_______________")
print("что пишут после опорного")
print("_______________")

# ответ должен быть с той же полки и не само опорное
answers = anchors.merge(future, on=["user_id"] + SHELF, suffixes=("", "_answer"))
answers = answers[answers["item_id"] != answers["item_id_answer"]]
count = answers.groupby(["user_id", "item_id"]).size()
print("опорных: ", len(anchors), ", людей: ", anchors["user_id"].nunique())
print(f"есть хотя бы один ответ: {len(count) / len(anchors) * 100:.1f}% опорных")
print("сколько ответов, если они есть: ", count.quantile([0.5, 0.9, 0.99]).to_dict())
writers = future[future["user_id"].isin(anchors["user_id"])]
print(f"сообщений этих людей с той же полки, что одно из опорных: {writers.merge(anchors[['user_id'] + SHELF].drop_duplicates()).shape[0] / len(writers) * 100:.1f}%")

# похожи ли люди из запросов на всех, кто что-то открыл, или только на тех, кто потом написал
before = past[past["t"] < CUT - TEST_WINDOW]["user_id"].value_counts()
anchors = anchors.join(count.rename("answers"), on=["user_id", "item_id"]).fillna({"answers": 0})
anchors["user_actions"] = anchors["user_id"].map(before).fillna(0)
for name, group in [("все опорные", anchors), ("опорные с ответом", anchors[anchors["answers"] > 0])]:
    print(f"{name}: меньше 10 действий у {(group['user_actions'] < 10).mean() * 100:.1f}%, медиана действий {group['user_actions'].median():.0f}")
# ответ есть только у 1.8% запросов, почти вся оценка держится на них


# статистика по всем людям до CUT
# заодно собираем, кто трогал опорные с ответом, сами ответы и другие недавние объявления этих людей

recent = past[(past["t"] >= CUT - 3 * DAY) & past["user_id"].isin(answers["user_id"])]
recent = recent.drop_duplicates(["user_id", "item_id"])[["user_id", "item_id"] + SHELF]
needed = pd.concat([answers["item_id"], answers["item_id_answer"], recent["item_id"]]).unique()
stats, touched = [], []
for part in range(8):
    h = pd.read_parquet(CLEAN_HISTORY / f"part_{part}.parquet", columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
    h = h[h["event_time_offset_us"] < CUT]
    h["msgs"] = (h["event_type"] == "first_text_message") & (h["event_time_offset_us"] >= CUT - 7 * DAY)
    stats.append(h.groupby("item_id").agg(first=("event_time_offset_us", "min"), msgs=("msgs", "sum")))
    touched.append(h.loc[h["item_id"].isin(needed), ["user_id", "item_id"]].drop_duplicates())
stats = pd.concat(stats).groupby(level=0).agg({"first": "min", "msgs": "sum"})
touched = pd.concat(touched)
del h


print("_______________")
print("найдет ли нужное смотрели вместе")
print("_______________")


def seen_together(pairs):
    # сколько других людей трогали оба объявления
    both = pairs.merge(touched.rename(columns={"user_id": "other"}), on="item_id")
    both = both[both["other"] != both["user_id"]]
    both = both.merge(touched.rename(columns={"user_id": "other", "item_id": "item_id_answer"}), on=["other", "item_id_answer"])
    return both.groupby(["user_id", "item_id_answer"])["other"].nunique()


unique = answers.set_index(["user_id", "item_id_answer"])
from_anchor = seen_together(answers[["user_id", "item_id", "item_id_answer"]]).reindex(unique.index).fillna(0)
own = answers[["user_id", "item_id_answer"] + SHELF].merge(recent, on=["user_id"] + SHELF)
own = own[own["item_id"] != own["item_id_answer"]]
from_recent = seen_together(own[["user_id", "item_id", "item_id_answer"]]).reindex(unique.index).fillna(0)
familiar = pd.MultiIndex.from_frame(past[["user_id", "item_id"]].drop_duplicates())
familiar = unique.index.isin(familiar)
print("ответов: ", len(unique))
print(f"человек уже трогал ответ раньше: {familiar.mean() * 100:.1f}%")
print(f"ответ смотрели вместе с одним из опорных: {(from_anchor >= 1).mean() * 100:.1f}%, хотя бы 3 человека: {(from_anchor >= 3).mean() * 100:.1f}%")
print(f"ответ смотрели вместе с чем-то, что человек открывал за 3 дня: {(from_recent >= 1).mean() * 100:.1f}%, хотя бы 3 человека: {(from_recent >= 3).mean() * 100:.1f}%")


print("_______________")
print("свежесть")
print("_______________")

unique["first"] = unique.index.get_level_values("item_id_answer").map(stats["first"])
age = (CUT - unique["first"]) / DAY
all_age = (CUT - catalog["item_id"].map(stats["first"])) / DAY
bins, labels = [-1, 1, 3, 7, 14, 30], ["до 1 дня", "1-3", "3-7", "7-14", "больше 14"]
fresh = pd.DataFrame({
    "ответы, %": pd.cut(age, bins, labels=labels).value_counts(normalize=True, dropna=False, sort=False) * 100,
    "каталог, %": pd.cut(all_age, bins, labels=labels).value_counts(normalize=True, dropna=False, sort=False) * 100,
})
print(fresh.round(1).to_string())
# у трети ответов нет никакой истории до CUT

print("_______________")
print("популярность")
print("_______________")

# место объявления на полке по числу сообщений за неделю

catalog["msgs"] = catalog["item_id"].map(stats["msgs"]).fillna(0)
catalog["place"] = catalog.groupby(SHELF)["msgs"].rank(method="first", ascending=False)
unique["place"] = unique.index.get_level_values("item_id_answer").map(catalog.set_index("item_id")["place"])
for top in [10, 100, 1000]:
    print(f"ответ среди {top} самых популярных на полке: {(unique['place'] <= top).mean() * 100:.1f}%")
found = familiar | (from_anchor >= 1) | (from_recent >= 1)
print(f"находит хоть один способ, знакомое или \"вместе\": {found.mean() * 100:.1f}%, плюс топ-100: {(found | (unique['place'] <= 100)).mean() * 100:.1f}%")

# популярное само по себе слабое, в топ-100 полки попадает 8% ответов
# по одному опорному находим 29% ответов, по всему недавнему на полке 53%


print("_______________")
print("локация")
print("_______________")

# случайно это доля локации опорного на полке
share = catalog.groupby(SHELF + ["location_id"]).size() / catalog.groupby(SHELF).size()
answers["same_location"] = answers["location_id"] == answers["location_id_answer"]
answers = answers.join(share.rename("by_chance"), on=SHELF + ["location_id"])
mixed = answers[answers["by_chance"] < 0.8]
print(f"ответ в той же локации: {answers['same_location'].mean() * 100:.1f}%, случайно было бы {answers['by_chance'].mean() * 100:.1f}%")
print(f"там, где одна локация не занимает почти всю полку: {mixed['same_location'].mean() * 100:.1f}%, случайно {mixed['by_chance'].mean() * 100:.1f}%")


print("_______________")
print("разница между категориями")
print("_______________")

unique["знакомое, %"] = familiar * 100.0
unique["вместе с опорным, %"] = (from_anchor >= 1) * 100.0
unique["топ-100, %"] = (unique["place"] <= 100) * 100.0
unique["младше дня или без истории, %"] = ~(age > 1) * 100.0
by_cat = unique.groupby("microcat_id")[["знакомое, %", "вместе с опорным, %", "топ-100, %", "младше дня или без истории, %"]].mean()
by_cat.insert(0, "ответов", unique.groupby("microcat_id").size())
by_cat.insert(1, "опорных с ответом, %", anchors.groupby("microcat_id")["answers"].apply(lambda s: (s > 0).mean() * 100))
print(by_cat.sort_values("ответов", ascending=False).round(1).to_string())


for name, path in [("requests", REQUESTS), ("requests_extra", REQUESTS_EXTRA)]:
    req = pd.read_parquet(path).merge(catalog[["item_id"] + SHELF], left_on="anchor_item_id", right_on="item_id")
    per_user = req.groupby("user_id").agg(n=("request_id", "size"), cats=("microcat_id", "nunique"))
    many = per_user[per_user["n"] > 1]
    print(f"{name}: повторов человек + полка: {req.duplicated(['user_id'] + SHELF).sum()}")
    print(f"больше одного запроса у {len(many) / len(per_user) * 100:.1f}% людей, из них все в одной категории, но в разных регионах: {(many['cats'] == 1).mean() * 100:.1f}%")

views = hist[(hist["t"] >= -TEST_WINDOW) & (hist["event"] == "view")].sort_values("t").drop_duplicates(["user_id"] + SHELF, keep="last")
mine = req[req["user_id"].isin(hist["user_id"])]
same = views.merge(mine, left_on=["user_id", "item_id"], right_on=["user_id", "anchor_item_id"])
print(f"по правилу вышло {len(views)} запросов, в файле {len(mine)}, совпало {len(same)}")
