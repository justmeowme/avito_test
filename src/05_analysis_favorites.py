# анализ избранного

import pandas as pd

from common import CLEAN_HISTORY, CUT, DAY, PERCENTILES

hist = pd.read_parquet(CLEAN_HISTORY / "part_0.parquet")
hist = hist.rename(columns={"event_type": "event", "event_time_offset_us": "t"})
hist["view"] = hist["event"] == "view"
hist["fav"] = hist["event"] == "favorite"
hist["msg"] = hist["event"] == "first_text_message"

print("_______________")
print("кто добавляет в избранное")
print("_______________")

users = hist.groupby("user_id")[["view", "fav", "msg"]].sum()
has_fav = users["fav"] > 0
print(f"добавляли хоть раз: {has_fav.mean() * 100:.1f}% людей")
print("сколько раз, если добавляли: ", users.loc[has_fav, "fav"].quantile(PERCENTILES).to_dict())

# сравниваем людей с похожим числом просмотров, иначе победят просто самые активные
views = pd.cut(users["view"], [0, 10, 30, 100, 300, 100_000])
wrote = (users["msg"] > 0).groupby([views, has_fav], observed=True).mean().unstack() * 100
wrote.columns = ["без избранного", "с избранным"]
print("писали продавцу, %, по числу просмотров:")
print(wrote.round(1).to_string())
# избранным пользуются 39% людей
# при том же числе просмотров они чаще пишут продавцам


print("_______________")
print("что было до и после избранного")
print("_______________")

# первое время каждого действия для человека и объявления
first = {name: hist[hist[name]].groupby(["user_id", "item_id"])["t"].first().rename(name) for name in ["view", "fav", "msg"]}
favs = pd.concat([first["fav"], first["view"], first["msg"]], axis=1, join="outer")
favs = favs[favs["fav"].notna()]
print(f"объявление не открывали до избранного: {(~(favs['view'] <= favs['fav'])).mean() * 100:.1f}%")

# берем то, что добавили больше недели назад, чтобы было время написать
old = favs[favs["fav"] < -7 * DAY]
wait = (old["msg"] - old["fav"]) / DAY
print(f"написали после избранного за 7 дней: {((wait > 0) & (wait <= 7)).mean() * 100:.1f}%")
print(f"из них в первые сутки: {(wait[(wait > 0) & (wait <= 7)] <= 1).mean() * 100:.1f}%")
print(f"написали раньше, чем добавили: {(wait <= 0).mean() * 100:.1f}%")
# 37% добавляют не открывая, без избранного мы бы этот интерес не увидели
# пишут только по 5.5% избранного, и почти всегда в первые сутки


print("_______________")
print("кому напишут за следующие сутки")
print("_______________")

past = hist[hist["t"] < CUT]
future = hist[(hist["t"] >= CUT) & (hist["t"] < CUT + DAY) & hist["msg"]][["user_id", "item_id"]].assign(wrote=True)

# что человек уже видел, но продавцу еще не писал
known = past.groupby(["user_id", "item_id"]).agg(views=("view", "sum"), fav=("fav", "max"), msg=("msg", "max"), last=("t", "max"))
known = known[~known["msg"]].reset_index().merge(future, on=["user_id", "item_id"], how="left")
known["wrote"] = known["wrote"].notna()
known["действие"] = "1 просмотр"
known.loc[known["views"] >= 2, "действие"] = "2 просмотра и больше"
known.loc[known["fav"], "действие"] = "избранное"
known["когда"] = pd.cut((CUT - known["last"]) / DAY, [0, 1, 3, 7, 28], labels=["до суток", "1-3 дня", "3-7 дней", "больше недели"], include_lowest=True)

table = known.groupby(["когда", "действие"], observed=True)["wrote"].agg(["mean", "size"])
print("написали, %:")
print((table["mean"].unstack() * 100).round(2).to_string())
print("сколько таких объявлений:")
print(table["size"].unstack().to_string())

hit = known[known["wrote"]]
print(f"сообщений за сутки: {len(future)}, из них по избранному: {hit['fav'].sum() / len(future) * 100:.1f}%, по просто просмотренному: {(~hit['fav']).sum() / len(future) * 100:.1f}%")
# свежему избранному пишут в 13 раз чаще, чем открытому один раз, и в 2.5 раза чаще, чем открытому дважды


print("_______________")
print("избранное как признак хорошего объявления")
print("_______________")

# сравниваем объявления с похожим числом просмотров
items = past[past["t"] >= CUT - 7 * DAY].groupby("item_id")[["view", "fav", "msg"]].sum()
items = items[items["view"] >= 5]
items["wrote"] = items.index.isin(future["item_id"])
size = pd.cut(items["view"], [4, 10, 20, 50, 100_000])
rate = pd.cut(items["fav"] / items["view"], [-1, 0, 0.1, 100], labels=["0", "до 10%", "от 10%"])
print("написали за сутки, %, по доле избранного на просмотр:")
print((items.groupby([size, rate], observed=True)["wrote"].mean().unstack() * 100).round(1).to_string())
print((items.groupby([size, rate], observed=True).size().unstack()).to_string())
rate = pd.cut(items["msg"] / items["view"], [-1, 0, 0.05, 100], labels=["0", "до 5%", "от 5%"])
print("то же, но по доле сообщений на просмотр:")
print((items.groupby([size, rate], observed=True)["wrote"].mean().unstack() * 100).round(1).to_string())
# если избранное у объявления есть, ему пишут чаще, но много его или мало, почти не важно
# у популярных объявлений доля сообщений говорит больше, чем доля избранного


print("_______________")
print("избранное и новые объявления")
print("_______________")

# помогает ли свежее избранное понять, что человек скоро напишет кому-то в этой категории
recent = past[past["t"] >= CUT - 3 * DAY].groupby(["user_id", "microcat_id"])[["view", "fav"]].sum()
target = hist[(hist["t"] >= CUT) & (hist["t"] < CUT + DAY) & hist["msg"]][["user_id", "microcat_id"]].drop_duplicates()
recent["wrote"] = recent.index.isin(pd.MultiIndex.from_frame(target))
size = pd.cut(recent["view"], [-1, 4, 10, 30, 100, 100_000])
wrote = recent.groupby([size, recent["fav"] > 0], observed=True)["wrote"].mean().unstack() * 100
wrote.columns = ["без избранного", "с избранным"]
print("написали в категории, %, по числу просмотров за 3 дня:")
print(wrote.round(1).to_string())
# при том же числе просмотров избранное мало что добавляет
