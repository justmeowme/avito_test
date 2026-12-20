# анализ людей

import pandas as pd

from common import CLEAN_HISTORY, CUT, DAY, PERCENTILES

hist = pd.read_parquet(CLEAN_HISTORY / "part_0.parquet")
hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"})
hist["msg"] = hist["event"] == "first_text_message"
hist["day"] = hist["t"] // DAY

past = hist[hist["t"] < CUT]
future = hist[(hist["t"] >= CUT) & (hist["t"] < CUT + DAY) & hist["msg"]]
KEY = ["user_id", "microcat_id"]


print("_______________")
print("человек + категория")
print("_______________")

items = past.groupby(KEY + ["item_id"]).size().reset_index(name="n")
pairs = past.groupby(KEY).agg(actions=("t", "size"), msgs=("msg", "sum"), last=("t", "max"))
pairs["items"] = items.groupby(KEY).size()
pairs["returns"] = items["n"].gt(1).groupby([items["user_id"], items["microcat_id"]]).mean()
pairs["days"] = past.drop_duplicates(KEY + ["day"]).groupby(KEY).size()
pairs["recent"] = past[past["t"] > CUT - 3 * DAY].groupby(KEY).size()
pairs = pairs.fillna({"recent": 0}).reset_index()

users = past.groupby("user_id").agg(user_actions=("t", "size"), user_msgs=("msg", "sum"), user_cats=("microcat_id", "nunique"))
pairs = pairs.join(users, on="user_id")
print("людей: ", len(users), ", пар человек + категория: ", len(pairs))
print(pairs[["actions", "items", "days", "returns", "user_cats"]].describe(percentiles=PERCENTILES).round(2).to_string())

# в половине пар не больше 2 объявлений

print("_______________")
print("группы")
print("_______________")

groups = {
    "все": pairs["actions"] > 0,
    "новичок": pairs["user_actions"] < 10,
    "ищет сейчас": pairs["recent"] >= 5,
    "давно не искал": pairs["last"] < CUT - 7 * DAY,
    "листает без цели": (pairs["user_cats"] >= 5) & (pairs["user_msgs"] == 0),
    "легко пишет": (pairs["msgs"] >= 3) & (pairs["msgs"] >= 0.05 * pairs["items"]),
    "смотрит и не пишет": (pairs["items"] >= 30) & (pairs["msgs"] == 0),
    "возвращается": (pairs["items"] >= 5) & (pairs["returns"] >= 0.3),
    "от 5 объявлений, не возвращается": (pairs["items"] >= 5) & (pairs["returns"] < 0.3),
    "похож на перекупа": (pairs["items"] >= 300) & (pairs["days"] >= 20),
}

# писал ли человек тем, кого уже открывал

future = future.merge(items[["user_id", "item_id"]].assign(seen=True), on=["user_id", "item_id"], how="left")
future["seen"] = future["seen"].notna()
wrote = future.groupby(KEY).agg(new_msgs=("t", "size"), seen_msgs=("seen", "sum")).reset_index()
pairs = pairs.merge(wrote, on=KEY, how="left").fillna({"new_msgs": 0, "seen_msgs": 0})

rows = []
for name, mask in groups.items():
    group = pairs[mask]
    rows.append({
        "группа": name,
        "пар": len(group),
        "% действий": group["actions"].sum() / pairs["actions"].sum() * 100,
        "написали за сутки, %": (group["new_msgs"] > 0).mean() * 100,
        "% всех сообщений": group["new_msgs"].sum() / len(future) * 100,
        "из них уже открывали, %": group["seen_msgs"].sum() / max(group["new_msgs"].sum(), 1) * 100,
    })
print(pd.DataFrame(rows).set_index("группа").round(1).to_string())

known = future["user_id"].isin(users.index)
print(f"сообщений за сутки: {len(future)}, от людей без истории: {(~known).mean() * 100:.1f}%")
print(f"в категории, где человек раньше ничего не смотрел: {(known.sum() - pairs['new_msgs'].sum()) / len(future) * 100:.1f}%")
print(f"уже открывали раньше: {future['seen'].mean() * 100:.1f}%")

# делим всех юзеров на разные группы
# "ищет сейчас" самая полезная группа, 7% пар дают 64% сообщений
# "легко пишет" это 2% пар и 34% сообщений
# "возвращается" пишет вдвое чаще, чем такие же без возвратов, но группа слабее первых двух
# "смотрит и не пишет" если и пишет, то чаще уже по просмотренным объявлениям
# 84% сообщений уходят объявлениям, которые человек раньше не открывал


print("_______________")
print("перекупы")
print("_______________")

dealer = groups["похож на перекупа"].to_numpy()
compare = pairs.assign(группа=pd.Series(dealer, index=pairs.index).map({True: "перекуп", False: "остальные"}))
compare = compare[compare["items"] >= 30]
compare["объявлений в день"] = compare["items"] / compare["days"]
compare["сообщений на 100 объявлений"] = compare["msgs"] / compare["items"] * 100
print("медианы среди тех, кто открыл от 30 объявлений:")
print(compare.groupby("группа")[["items", "days", "объявлений в день", "returns", "сообщений на 100 объявлений"]].median().round(2).to_string())
pairs_made = pairs["items"] * (pairs["items"] - 1) / 2
print(f"людей: {pairs.loc[dealer, 'user_id'].nunique()}, их доля пар \"смотрел оба объявления\": {pairs_made[dealer].sum() / pairs_made.sum() * 100:.1f}%")

# перекупов мало, но они дают 12% сообщений
# при этом они дают половину пар, поэтому в "смотрели вместе" их вес уменьшаем
# но не совсем понятно это перекуп или просто очень активный юзер
