# очистка

import pandas as pd

from common import CATALOG, CLEAN_CATALOG, CLEAN_HISTORY, HISTORY

PARTS = 8

CLEAN_HISTORY.mkdir(parents=True, exist_ok=True)

# пустых регионов в опорных нет поэтому чистим
catalog = pd.read_parquet(CATALOG)
is_online = catalog["region_id"].isna()
online_ids = catalog.loc[is_online, "item_id"]

catalog = catalog[~is_online].astype({"region_id": "int32"})
catalog.to_parquet(CLEAN_CATALOG, index=False)

step = 2**32 // PARTS
total = online_total = dups_total = 0

for part in range(PARTS):
    start = -(2**31) + part * step
    hist = pd.read_parquet(HISTORY, filters=[("user_id", ">=", start), ("user_id", "<", start + step)])
    n_all = len(hist)

    hist = hist[hist["region_id"].notna() & ~hist["item_id"].isin(online_ids)]
    n_offline = len(hist)

    hist = hist.drop_duplicates()

    hist = hist.sort_values(["user_id", "event_time_offset_us"]).astype({"region_id": "int32"})
    hist.to_parquet(CLEAN_HISTORY / f"part_{part}.parquet", index=False, compression="zstd")

    total += n_all
    online_total += n_all - n_offline
    dups_total += n_offline - len(hist)
    print(f"группа {part + 1} из {PARTS}: осталось {len(hist)}")

print("история: было ", total, ", убрали онлайн ", online_total, ", убрали дублей ", dups_total)
print("осталось ", total - online_total - dups_total)
