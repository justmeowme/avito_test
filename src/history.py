from types import SimpleNamespace

import pandas as pd

from common import CLEAN_CATALOG, CLEAN_HISTORY, DAY, MINUTE, SESSION_PAUSE, TEST_WINDOW

# полка это категория + регион
SHELF = ["microcat_id", "region_id"]
PARTS = 8
SHARED_LAG = TEST_WINDOW


def load_catalog():
    catalog = pd.read_parquet(CLEAN_CATALOG)
    catalog["shelf"] = catalog.groupby(SHELF).ngroup().astype("int32")
    return catalog

# действия одной восьмой людей, в clean они уже отсортированы по человеку и времени
def read_part(part, catalog):
    hist = pd.read_parquet(CLEAN_HISTORY / f"part_{part}.parquet", columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
    hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"})

    # next_t это когда человек перешел к другому объявлению
    new_user = hist["user_id"] != hist["user_id"].shift()
    starts = hist.loc[new_user | (hist["item_id"] != hist["item_id"].shift()), ["user_id", "t"]]
    hist["next_t"] = starts["t"].shift(-1).where(starts["user_id"] == starts["user_id"].shift(-1))
    hist["session"] = (new_user | (hist["t"] - hist["t"].shift() > SESSION_PAUSE)).cumsum().astype("int32")

    hist = hist.merge(catalog[["item_id", "shelf", "location_id"]], on="item_id")
    hist["msg"] = hist["event"] == "first_text_message"
    hist["fav"] = hist["event"] == "favorite"
    # сколько минут провел на объявлении
    hist["stay"] = (hist["next_t"] - hist["t"]).where(hist["event"] == "view").clip(upper=SESSION_PAUSE) / MINUTE
    # написал не сразу, а позже, чем через полчаса после первого знакомства с объявлением
    hist["thought"] = hist["msg"] & (hist["t"] - hist.groupby(["user_id", "item_id"])["t"].transform("min") > SESSION_PAUSE)
    return hist

# запросы для проверки строим по тому же правилу, что в тесте:
# человек + полка за последние 6 часов, опорное это последнее открытое там объявление
def make_requests(past, now):
    views = past[(past["t"] >= now - TEST_WINDOW) & (past["event"] == "view")].sort_values("t", kind="stable")
    last = views.drop_duplicates(["user_id", "shelf"], keep="last")
    return last.rename(columns={"item_id": "anchor", "t": "anchor_t"})[["user_id", "shelf", "location_id", "anchor", "anchor_t"]]

# правильный ответ это кому человек впервые написал на этой полке за сутки после отсечки
def make_answers(hist, requests, now):
    msgs = hist[hist["msg"]].sort_values("t").drop_duplicates(["user_id", "item_id"])
    msgs = msgs[(msgs["t"] >= now) & (msgs["t"] < now + DAY)].merge(requests[["user_id", "shelf", "anchor"]], on=["user_id", "shelf"])
    return msgs.loc[msgs["item_id"] != msgs["anchor"], ["user_id", "shelf", "item_id"]]

# что человек сам делал на этой полке до просмотра опорного, строка это запрос + объявление
def own_actions(mine, now):
    mine = mine[mine["t"] <= mine["anchor_t"]].sort_values(["user_id", "shelf", "t"], kind="stable")
    mine["day"] = mine["t"] // DAY
    mine["recent"] = mine["t"] >= now - DAY
    mine["stay"] = mine["stay"].where(mine["next_t"] <= mine["anchor_t"])
    # новый заход это когда перед объявлением человек смотрел на этой полке другое
    mine["visit"] = mine["item_id"] != mine.groupby(["user_id", "shelf"])["item_id"].shift()
    mine["now_session"] = mine["session"] == mine.groupby(["user_id", "shelf"])["session"].transform("last")
    mine["fav_t"] = mine["t"].where(mine["fav"])
    return mine.groupby(["user_id", "shelf", "item_id"]).agg(
        n=("t", "size"), first=("t", "min"), last=("t", "max"), fav=("fav", "max"), msg=("msg", "max"), days=("day", "nunique"),
        recent=("recent", "sum"), sessions=("session", "nunique"), visits=("visit", "sum"), now_session=("now_session", "sum"),
        stay_max=("stay", "max"), stay_sum=("stay", "sum"), stay_last=("stay", "last"), fav_t=("fav_t", "max"),
    ).reset_index()


# насколько человек активен вообще, на всех полках до просмотра опрного
def user_activity(past, requests, now):
    key = ["user_id", "request_shelf"]
    times = requests[["user_id", "shelf", "anchor_t"]].rename(columns={"shelf": "request_shelf"})
    about = past[(past["t"] >= now - 3 * DAY) & past["user_id"].isin(requests["user_id"])].merge(times, on="user_id")
    about = about[about["t"] <= about["anchor_t"]]
    wrote = past.loc[past["msg"], ["user_id", "t", "thought"]].merge(times, on="user_id")
    wrote = wrote[wrote["t"] <= wrote["anchor_t"]]
    return pd.DataFrame({
        "user_actions_3d": about.groupby(key).size(),
        "user_msgs_3d": about.groupby(key)["msg"].sum(),
        "user_msgs_1d": about[about["t"] >= now - DAY].groupby(key)["msg"].sum(),
        "user_shelves_3d": about.groupby(key)["shelf"].nunique(),
        "user_msgs": wrote.groupby(key).size(),
        "user_msgs_thought": wrote.groupby(key)["thought"].sum(),
    })

# цепочка это объявления одной полки в том порядке в каком их впервые открывал один человек
def make_chains(shared, part):
    chain = shared.sort_values("t", kind="stable").drop_duplicates(["user_id", "item_id"]).sort_values(["user_id", "shelf"], kind="stable")
    chain = chain.join(shared[shared["msg"]].groupby(["user_id", "item_id"])["t"].min().rename("msg_t"), on=["user_id", "item_id"])
    # номера цепочек из разных частей не должны совпасть
    number = chain.groupby(["user_id", "shelf"], sort=False).ngroup().astype("int64") * PARTS + part
    return pd.DataFrame({"chain": number.astype("int32"), "item_id": chain["item_id"], "t": chain["t"], "msg_t": chain["msg_t"]})


# сколько раз объявление открывали, добавляли в избранное и писали по нему
def item_counters(shared, shared_now):
    stats = shared[["item_id", "t", "msg", "fav"]].assign(d1=shared["t"] >= shared_now - DAY, d3=shared["t"] >= shared_now - 3 * DAY)
    stats["stay"] = shared["stay"].where(shared["next_t"] < shared_now)
    stats["msg_1d"], stats["msg_3d"], stats["fav_3d"] = stats["msg"] & stats["d1"], stats["msg"] & stats["d3"], stats["fav"] & stats["d3"]
    return stats.groupby("item_id").agg(
        actions=("t", "size"), actions_1d=("d1", "sum"), actions_3d=("d3", "sum"), favs_3d=("fav_3d", "sum"),
        msgs=("msg", "sum"), msgs_1d=("msg_1d", "sum"), msgs_3d=("msg_3d", "sum"), first=("t", "min"), last=("t", "max"),
        stay_sum=("stay", "sum"), stay_n=("stay", "count"),
    )


def load(now, catalog, real_requests=None):
    if real_requests is not None:
        real_requests = real_requests.rename(columns={"anchor_item_id": "anchor", "anchor_view_offset_us": "anchor_t"})
        real_requests = real_requests.merge(catalog[["item_id", "shelf", "location_id"]], left_on="anchor", right_on="item_id").drop(columns="item_id")
    shared_now = now - SHARED_LAG

    requests, answers, own, banned, users, chains, items = [], [], [], [], [], [], []
    for part in range(PARTS):
        hist = read_part(part, catalog)
        past = hist[hist["t"] < now]
        if real_requests is None:
            part_requests = make_requests(past, now)
            answers.append(make_answers(hist, part_requests, now))
        else:
            part_requests = real_requests[real_requests["user_id"].isin(past["user_id"])]
        requests.append(part_requests)

        mine = past.merge(part_requests[["user_id", "shelf", "anchor_t"]], on=["user_id", "shelf"])
        # кому человек уже писал
        banned.append(mine.loc[mine["msg"], ["user_id", "shelf", "item_id"]].drop_duplicates())
        own.append(own_actions(mine, now))
        users.append(user_activity(past, part_requests, now))

        shared = past[past["t"] < shared_now]
        chains.append(make_chains(shared, part))
        items.append(item_counters(shared, shared_now))

    requests = pd.concat(requests, ignore_index=True)
    total = len(requests)
    key = ["user_id", "shelf"]
    if real_requests is None:
        # в метрику идут ток запросы с ответом
        answers = pd.concat(answers)
        requests = requests.merge(answers[key].drop_duplicates(), on=key)
    requests["request"] = range(len(requests))
    if real_requests is None:
        answers = answers.merge(requests[key + ["request"]], on=key)[["request", "item_id"]]

    own = pd.concat(own).merge(requests[key + ["request", "anchor"]], on=key)
    banned = pd.concat(banned).merge(requests[key + ["request"]], on=key)[["request", "item_id"]]
    banned = pd.concat([banned, requests[["request", "anchor"]].rename(columns={"anchor": "item_id"})])

    how = dict.fromkeys(items[0].columns, "sum") | {"first": "min", "last": "max"}
    items = pd.concat(items).groupby(level=0).agg(how)
    items["item_stay"] = items.pop("stay_sum") / items.pop("stay_n")

    return SimpleNamespace(
        requests=requests, total=total, answers=answers, own=own, banned=banned,
        users=pd.concat(users), chains=pd.concat(chains, ignore_index=True), items=items,
    )
