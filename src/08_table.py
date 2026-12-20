import sys
from types import SimpleNamespace

import pandas as pd

from candidates import get_known, get_popular, get_together, get_wrote_after, get_wrote_both, rank
from common import DAY, HOUR, MODEL, REQUESTS, REQUESTS_EXTRA
from history import load, load_catalog

KNOWN_LIMIT = 300  # у самых активных людей берем только последние знакомые объявления
EXTRA_PART = 50_000  # сколько запросов из requests_extra считаем за раз


# кандидаты всех источников и их место по правилам
def add_candidates(data, catalog, now):
    known = get_known(data.own, now)
    known = known[known.groupby("request")["last"].rank(method="first", ascending=False) <= KNOWN_LIMIT]
    together, together_links = get_together(data.own, data.chains)
    wrote, wrote_links = get_wrote_after(data.own, data.chains)
    both, both_links = get_wrote_both(data.own, data.chains)
    popular = get_popular(data.requests, catalog, data.items)
    table = rank([known, together, wrote, both, popular], data.banned)
    links = {"together": together_links, "wrote": wrote_links, "both": both_links}
    return table.rename(columns={"score": "rule_score", "place": "rule_place"}), links


# что человек сам делал с кандидатом
def add_own(table, own, now):
    names = {"n": "actions", "fav": "fav", "days": "days", "recent": "actions_1d", "sessions": "sessions", "visits": "visits",
             "now_session": "now_session", "stay_max": "stay_max", "stay_sum": "stay_sum", "stay_last": "stay_last"}
    mine = own[["request", "item_id", *names]].rename(columns={old: "own_" + new for old, new in names.items()})
    mine["own_span_h"] = (own["last"] - own["first"]) / HOUR
    mine["own_fav_h"] = (now - own["fav_t"]) / HOUR
    mine["own_first_h"] = (now - own["first"]) / HOUR
    mine["own_last_h"] = (now - own["last"]) / HOUR
    mine["own_order"] = mine.groupby("request")["own_last_h"].rank(method="first")
    mine["own_stay_order"] = mine.groupby("request")["own_stay_sum"].rank(method="first", ascending=False)
    table = table.merge(mine, on=["request", "item_id"], how="left")
    table["own_actions"] = table["own_actions"].fillna(0)
    table["own_fav"] = table["own_fav"].fillna(False).astype(int)
    return table


# насколько сильно кандидат связан с тем, что человек смотрел
def add_links(table, links):
    for name, found in links.items():
        columns = {"weight": name, "share": name + "_fair", "links": name + "_links", "from_anchor": name + "_anchor"}
        table = table.merge(found.rename(columns=columns), on=["request", "item_id"], how="left").fillna(dict.fromkeys(columns.values(), 0))
        table[name + "_share"] = table[name] / table.groupby("request")[name].transform("max").clip(lower=1e-6)
    return table


# насколько кандидат популярен у всех
def add_item(table, items, now):
    table = table.merge(items, left_on="item_id", right_index=True, how="left")
    table["item_first_h"], table["item_last_h"] = (now - table.pop("first")) / HOUR, (now - table.pop("last")) / HOUR
    counts = ["actions", "actions_1d", "actions_3d", "favs_3d", "msgs", "msgs_1d", "msgs_3d"]
    table[counts] = table[counts].fillna(0)
    table["msg_rate"] = table["msgs"] / (table["actions"] + 20)
    table["growth"] = table["actions_1d"] / (table["actions_3d"] / 3 + 1)
    return table


# что человек делал на полке и вообще
def add_request(table, data, catalog, now):
    own = data.own
    shelf = own.groupby("request").agg(
        shelf_items=("item_id", "size"), shelf_favs=("fav", "sum"), shelf_msgs=("msg", "sum"), shelf_last=("last", "max"),
        shelf_actions=("n", "sum"), shelf_stay=("stay_sum", "sum"), shelf_now_session=("now_session", lambda s: (s > 0).sum()),
    )
    shelf["shelf_last_h"] = (now - shelf.pop("shelf_last")) / HOUR
    shelf["shelf_msg_h"] = (now - own[own["msg"]].groupby("request")["last"].max()) / HOUR
    table = table.merge(shelf, left_on="request", right_index=True)
    table["own_share"] = table["own_actions"] / table["shelf_actions"]
    table["own_stay_share"] = table["own_stay_sum"] / table["shelf_stay"].clip(lower=0.1)

    about = data.requests[["request", "user_id", "shelf", "location_id"]].join(data.users, on=["user_id", "shelf"])
    about["shelf_size"] = about["shelf"].map(catalog.groupby("shelf").size())
    about["user_thought_share"] = about["user_msgs_thought"] / about["user_msgs"]
    return table.merge(about.drop(columns=["user_id", "shelf"]).rename(columns={"location_id": "anchor_location"}), on="request")


# где находится кандидат
def add_place(table, own, catalog):
    table = table.merge(catalog[["item_id", "microcat_id", "location_id"]], on="item_id")
    table["same_location"] = (table["location_id"] == table.pop("anchor_location")).astype(int)
    places = own.merge(catalog[["item_id", "location_id"]], on="item_id").groupby(["request", "location_id"]).size().rename("location_share").reset_index()
    table = table.merge(places, on=["request", "location_id"], how="left").drop(columns="location_id")
    table["location_share"] = table["location_share"].fillna(0) / table["shelf_items"]
    return table


def build_table(data, catalog, now):
    table, links = add_candidates(data, catalog, now)
    table = add_own(table, data.own, now)
    table = add_links(table, links)
    table = add_item(table, data.items, now)
    table = add_request(table, data, catalog, now)
    table = add_place(table, data.own, catalog)

    if now == 0:
        table["request_id"] = table["request"].map(data.requests.set_index("request")["request_id"])
    else:
        table = table.merge(data.answers.assign(hit=1), on=["request", "item_id"], how="left")
        table["hit"] = table["hit"].fillna(0).astype(int)
        # сколько всего правильных ответов у запроса, вместе с теми, которых нет среди кандидатов
        table["n_answers"] = table["request"].map(data.answers.groupby("request").size())

    floats = table.select_dtypes("float64").columns
    table[floats] = table[floats].astype("float32")
    return table.sort_values(["request", "rule_place"])


# все запросы сразу в память не влезают, поэтому режем их на части
def split_requests(data):
    for start in range(0, len(data.requests), EXTRA_PART):
        cut = {name: frame[frame["request"].between(start, start + EXTRA_PART - 1)] for name, frame in
               [("requests", data.requests), ("own", data.own), ("banned", data.banned)]}
        yield SimpleNamespace(**{**vars(data), **cut})


MODEL.mkdir(exist_ok=True)
catalog = load_catalog()
if sys.argv[1] == "extra":
    data = load(0, catalog, pd.read_parquet(REQUESTS_EXTRA))
    for number, part in enumerate(split_requests(data)):
        table = build_table(part, catalog, 0)
        table.to_parquet(MODEL / f"extra_{number:02}.parquet", index=False)
        print(f"часть {number}: запросов {table['request'].nunique()} из {len(part.requests)}, строк {len(table)}", flush=True)
else:
    days = int(sys.argv[1])
    data = load(-days * DAY, catalog, pd.read_parquet(REQUESTS) if days == 0 else None)
    table = build_table(data, catalog, -days * DAY)
    table.to_parquet(MODEL / f"table_{days}.parquet", index=False)
    print(f"отсечка {days}: запросов {table['request'].nunique()}, строк {len(table)}, колонок {table.shape[1]}")
