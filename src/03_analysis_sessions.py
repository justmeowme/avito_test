# анализ сессий

import pandas as pd

from common import CLEAN_HISTORY, DAY, HOUR, MINUTE, PERCENTILES, SESSION_PAUSE

hist = pd.read_parquet(CLEAN_HISTORY / "part_0.parquet")
hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"})

print("_______________")
print("паузы между действиями")
print("_______________")

same_user = hist["user_id"] == hist["user_id"].shift()
pause = hist["t"].diff().where(same_user)
for limit in [1, 5, 15, 30, 60, 120, 480, 1440]:
    print(f"короче {limit} минут: {(pause.dropna() < limit * MINUTE).mean() * 100:.1f}%")

# 80% пауз короче 30 минут, дальше доля почти не растет, граница подходит
# новая сессия это новый человек или пауза больше 30 минут

hist["session"] = (~same_user | (pause > SESSION_PAUSE)).cumsum()


print("_______________")
print("размер сессий")
print("_______________")

sessions = hist.groupby("session").agg(
    user_id=("user_id", "first"),
    items=("item_id", "nunique"),
    cats=("microcat_id", "nunique"),
    start=("t", "first"),
    end=("t", "last"),
)
print("сессий: ", len(sessions), ", в среднем на человека: ", round(len(sessions) / sessions["user_id"].nunique(), 1))
print("разных объявлений в сессии:")
print(sessions["items"].describe(percentiles=PERCENTILES).round(1).to_string())
several = sessions[sessions["items"] > 1]
print("минут в сессии, где больше одного объявления: ", ((several["end"] - several["start"]) / MINUTE).quantile(PERCENTILES).round(1).to_dict())
print(f"из них в одной категории: {(several['cats'] == 1).mean() * 100:.1f}%")

# сессия на n объявлений дает n * (n - 1) / 2 пар "смотрели вместе"

pairs = sessions["items"] * (sessions["items"] - 1) / 2
big = sessions["items"] >= 50
print(f"сессий от 50 объявлений: {big.mean() * 100:.1f}%, их доля пар: {pairs[big].sum() / pairs.sum() * 100:.1f}%")

# сессии короткие, обычно 2 объявления, т.е одной сессии мало, чтобы понять человека
# 0.4% самых длинных сессий дают почти половину пар, их вес надо уменьшать


print("_______________")
print("похожи ли соседние объявления")
print("_______________")

# сравниваем соседей внутри сессии и соседей на границе двух сессий
prev = hist[["item_id", "microcat_id", "region_id", "location_id", "session"]].shift()
moved = same_user & (hist["item_id"] != prev["item_id"])
inside = hist["session"] == prev["session"]
for name, mask in [("внутри сессии", moved & inside), ("на границе сессий", moved & ~inside)]:
    same = {col: float(round((hist.loc[mask, col] == prev.loc[mask, col]).mean() * 100, 1)) for col in ["microcat_id", "region_id", "location_id"]}
    print(f"{name}, % совпадений: ", same)

# внутри сессии категория та же в 83% случаев, на границе в 59%, сессия правда собирает похожее
# при этом почему-то регион совпадает только в 40%, пары из разных регионов надо отсеивать


print("_______________")
print("когда пишут продавцу")
print("_______________")

# сравниваем сообщение с первым действием человека по этому объявлению

first = hist.groupby(["user_id", "item_id"])[["t", "session"]].transform("first")
is_msg = (hist["event"] == "first_text_message") & (hist["t"] > -14 * DAY)
waited = hist.loc[is_msg, "t"] - first.loc[is_msg, "t"]
same_session = hist.loc[is_msg, "session"] == first.loc[is_msg, "session"]
print(f"сразу, просмотра раньше нет: {(waited == 0).mean() * 100:.1f}%")
print(f"в той же сессии, где увидели: {(same_session & (waited > 0)).mean() * 100:.1f}%")
print(f"в одной из следующих сессий: {(~same_session).mean() * 100:.1f}%")
print(f"через сутки и позже: {(waited > DAY).mean() * 100:.1f}%")

# пишут быстро, две трети сообщений в той же сессии, где увидели объявление


print("_______________")
print("место объявления в сессии")
print("_______________")

# берем сессии от 5 объявлений и только те, что просто посмотрели, без избранного и сообщения

seen = hist.drop_duplicates(["session", "item_id"])[["session", "user_id", "item_id"]]
seen["from_end"] = seen.groupby("session").cumcount(ascending=False) + 1
seen = seen.join(sessions[["items", "end"]], on="session")
acted = hist.loc[hist["event"] != "view", ["session", "item_id"]].drop_duplicates().assign(acted=True)
seen = seen.merge(acted, on=["session", "item_id"], how="left")
seen = seen[(seen["items"] >= 5) & seen["acted"].isna() & (seen["end"] < -7 * DAY)]

# вернулся или написал позже, чем через 3 часа после конца сессии

last_any = hist.groupby(["user_id", "item_id"])["t"].last().rename("last_any")
last_msg = hist[hist["event"] == "first_text_message"].groupby(["user_id", "item_id"])["t"].last().rename("last_msg")
seen = seen.join(last_any, on=["user_id", "item_id"]).join(last_msg, on=["user_id", "item_id"])
seen["вернулся, %"] = (seen["last_any"] > seen["end"] + 3 * HOUR) * 100
seen["написал, %"] = (seen["last_msg"] > seen["end"] + 3 * HOUR) * 100
print(seen.groupby(seen["from_end"].clip(upper=6))[["вернулся, %", "написал, %"]].mean().round(2).to_string())

# к последнему объявлению возвращаются и пишут чуть чаще