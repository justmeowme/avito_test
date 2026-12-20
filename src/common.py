from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

CATALOG = DATA / "catalog.parquet" #объявления
HISTORY = DATA / "history.parquet" #действия людей
REQUESTS = DATA / "requests.parquet" #запросы
REQUESTS_EXTRA = DATA / "requests_extra.parquet" #еще запросы

MINUTE = 60 * 1_000_000
HOUR = 60 * MINUTE
DAY = 24 * HOUR
TEST_WINDOW = 6 * HOUR
SESSION_PAUSE = 30 * MINUTE #после такой паузы новая сессия
CUT = -DAY

PERCENTILES = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]

CLEAN = DATA / "clean"
CLEAN_CATALOG = CLEAN / "catalog.parquet" #объявления без онлайна
CLEAN_HISTORY = CLEAN / "history" #действия без дублей и онлайна

ANSWER = DATA.parent / "submissions" / "answer.csv"
ANSWER_EXTRA = DATA.parent / "answer_extra.csv"
MODEL = DATA / "model"
