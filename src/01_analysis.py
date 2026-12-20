# базовый анализ

import pandas as pd

from common import CATALOG, DAY, HISTORY, HOUR, PERCENTILES, REQUESTS, REQUESTS_EXTRA, TEST_WINDOW

# каталог 
catalog = pd.read_parquet(CATALOG)

print("_______________")
print("каталог")
print("_______________")

print("объявлений всего: ", len(catalog), "повторов id: ", catalog["item_id"].duplicated().sum())
print("категорий: ", catalog["microcat_id"].nunique(), ", регионов: ", catalog["region_id"].nunique())

# допустим что пустой регион это онлайн
online = catalog["region_id"].isna()
print("онлайн: ", online.sum(), ", по категориям: ", catalog.loc[online, "microcat_id"].value_counts().to_dict())

pair_size = catalog.groupby(["microcat_id", "region_id"], dropna=False).size()
print("объявлений в паре категория + регион: ")
print(pair_size.describe(percentiles=PERCENTILES).round().to_string())
# вывод: в типичной паре 2464 объявления, в самой большой 687 тысяч, одного фильтра мало
# вывод: онлайн есть только в одной категории

# история

hist = pd.read_parquet(HISTORY, columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"})
hist["event"] = hist["event"].astype("category")  # так быстрее и легче, чем строки

print("_______________")
print("история")
print("_______________")

print("действий: ", len(hist), ", людей:", hist["user_id"].nunique(), ", объявлений:", hist["item_id"].nunique())
print((hist["event"].value_counts(normalize=True) * 100).round(2).to_string())

by_day = pd.crosstab(hist["t"] // DAY, hist["event"])
print(by_day.to_string())

by_hour = pd.crosstab(hist["t"] % DAY // HOUR, hist["event"], normalize="columns") * 100
print(by_hour.round(1).to_string())
# вывод: сообщений всего 1.7%, поэтому просмотры и избранное тоже нужны как сигнал
# вывод: провалов по дням нет, ночью активность падает примерно в 5 раз


# смотрим дубли

print("_______________")
print("дубли")
print("_______________")

dups = pd.concat([part[part.duplicated()] for _, part in hist.groupby(hist["user_id"] % 16)])
print("дублей: ", len(dups), ", % от истории: ", round(len(dups) / len(hist) * 100, 2))
print(dups["event"].value_counts().to_string())
# вывод: дублей 1.7%, почти все это просмотры, можно удалять


# люди

print("_______________")
print("люди")
print("_______________")

per_user = hist["user_id"].value_counts()
print(per_user.describe(percentiles=PERCENTILES).round().to_string())

for limit in [100, 1000, 3000]:
    heavy = per_user[per_user >= limit]
    print(f"от {limit} действий: людей {len(heavy)}, их доля действий {heavy.sum() / len(hist) * 100:.1f}%")

writers = hist.loc[hist["event"] == "first_text_message", "user_id"].value_counts()
print(f"писали хоть раз: {len(writers) / len(per_user) * 100:.1f}% людей, медиана сообщений у них {writers.median():.0f}")
# вывод: половина людей сделала не больше 9 действий, писали только 19%
# вывод: 10% самых активных дают 68% действий, их вес надо уменьшать


# объявления

print("_______________")
print("объявления")
print("_______________")

per_item = hist["item_id"].value_counts()
print(per_item.describe(percentiles=PERCENTILES).round().to_string())
print("в каталоге, но без истории, %: ", round((~catalog["item_id"].isin(per_item.index)).mean() * 100, 1))
gone = per_item[~per_item.index.isin(catalog["item_id"])]
print("в истории, но не в каталоге:", len(gone), ", и их доля действий, %: ", round(gone.sum() / len(hist) * 100, 1))
# вывод: у 59% каталога нет истории, их найдем только по категории и месту
# вывод: 25% действий на объявлениях не из каталога, их не рекомендуем, но историю оставляем


# запросы

print("_______________")
print("запросы")
print("_______________")

before = hist[hist["t"] < -TEST_WINDOW]
user_before = before["user_id"].value_counts()
item_before = before["item_id"].value_counts()
meta = catalog.set_index("item_id")[["microcat_id", "region_id"]]
sizes = pair_size.rename("pair_size").reset_index()

for name, path in [("requests", REQUESTS), ("requests_extra", REQUESTS_EXTRA)]:
    req = pd.read_parquet(path)
    in_catalog = req["anchor_item_id"].isin(meta.index)
    req = req.join(meta, on="anchor_item_id").merge(sizes, on=["microcat_id", "region_id"], how="left")
    n_user = req["user_id"].map(user_before).fillna(0)
    n_item = req["anchor_item_id"].map(item_before).fillna(0)

    print(f"\n{name}: запросов {len(req)}, людей {req['user_id'].nunique()}, опорных {req['anchor_item_id'].nunique()}")

    print("часов до конца датасета: от ", round(-req["anchor_view_offset_us"].min() / HOUR, 2), "до", round(-req["anchor_view_offset_us"].max() / HOUR, 2))

    print("запросов на человека: ", req["user_id"].value_counts().describe(percentiles=[0.5, 0.9]).round(1).to_dict())

    print("опорных нет в каталоге: ", (~in_catalog).sum())

    print("онлайн-опорных, %: ", round((in_catalog.to_numpy() & req["region_id"].isna().to_numpy()).mean() * 100, 2))

    print("запросов, где в паре меньше 11 объявлений: ", (req["pair_size"] < 11).sum())

    print("человек без истории до окна, %: ", round((n_user == 0).mean() * 100, 1), ", меньше 10 действий, %:", round((n_user < 10).mean() * 100, 1))

    print("опорное без истории до окна, %: ", round((n_item == 0).mean() * 100, 1), ", медиана действий:", n_item.median())

# вывод: онлайн-опорных нет совсем, отдельный путь для них не нужен
# вывод: у 14.5% запросов опорное без истории, им нужен запасной способ
# вывод: людей без истории всего 3.5%, можно опираться на их прошлые действия
