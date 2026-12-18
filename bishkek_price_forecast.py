"""
Прогноз цен квартир в Бишкеке (USD за м²).

Запуск:
    pip install pandas numpy scikit-learn matplotlib
    python bishkek_price_forecast.py [путь_к_csv]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# CSV по умолчанию лежит рядом с этим файлом (так же его использует app.py)
DEFAULT_CSV = Path(__file__).resolve().parent / "lalafo_bishkek_kvartiry_3000_2015_2026.csv"
OUT = Path("results")
BASE_YEAR = 2026             # год, от которого считается прогноз рынка (середина года)
CAT_FEATURES = ["series", "finish", "location", "rooms", "floor_type"]
FLOOR_TYPES = ["Цоколь", "1 этаж", "2–9 этаж", "10+ этаж", "Не указан"]
KGS_PER_USD = 87.45          # курс для перевода KGS, при необходимости обновите
PPM_RANGE = (200, 5000)      # допустимая цена за м², USD
FUTURE_YEARS = [2027, 2028, 2029]
N_BOOT = 2000
SEED = 42


def floor_type(floor):
    """Этаж из CSV -> группа: цоколь, 1, 2-9, 10+, не указан."""
    num = pd.to_numeric(floor, errors="coerce")
    out = np.select(
        [floor == "Цокольный этаж", num == 1, num.between(2, 9), num >= 10],
        ["Цоколь", "1 этаж", "2–9 этаж", "10+ этаж"], default="Не указан")
    return pd.Series(out, index=floor.index)


def today_t():
    """Сегодняшняя дата в том же формате, что и столбец t (годы с дробью)."""
    now = pd.Timestamp.now()
    return now.year + (now.dayofyear - 1) / 365.25


def load_data(path):
    df = pd.read_csv(path)
    df.columns = ["price", "currency", "rooms", "area", "location",
                  "floor", "finish", "series", "date"]
    df["date"] = pd.to_datetime(df["date"])
    df["price_usd"] = np.where(df["currency"] == "KGS",
                               df["price"] / KGS_PER_USD, df["price"])
    df["ppm"] = df["price_usd"] / df["area"]
    df["year"] = df["date"].dt.year
    # время в годах: 2020.5 = середина 2020 года
    df["t"] = df["year"] + (df["date"].dt.dayofyear - 1) / 365.25
    df["log_area"] = np.log(df["area"])
    df["rooms"] = df["rooms"].astype(str)
    df["location"] = df["location"].astype(str)
    df["floor_type"] = floor_type(df["floor"].astype(str))

    ok = df["ppm"].between(*PPM_RANGE)
    return df[ok].sort_values("date").reset_index(drop=True), df[~ok]


def trend_model():
    return make_pipeline(
        ColumnTransformer([("t", "passthrough", ["t"])]),
        LinearRegression())


def hedonic_model():
    """Цена м² зависит от времени, площади, района, комнат, этажа, серии и отделки."""
    prep = ColumnTransformer([
        ("num", "passthrough", ["t", "log_area"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return make_pipeline(prep, Ridge(alpha=1.0))


def backtest(df, first_test_year=2020):
    """Обучаемся только на прошлом, проверяем на следующем году."""
    errors = {"Без роста (медиана 2 лет)": [], "Тренд": [], "Гедоническая": []}
    for year in range(first_test_year, df["year"].max() + 1):
        train, test = df[df["year"] < year], df[df["year"] == year]
        if test.empty:
            continue
        naive = train.loc[train["year"] >= year - 2, "ppm"].median()
        preds = {"Без роста (медиана 2 лет)": np.full(len(test), naive)}
        for name, make in [("Тренд", trend_model), ("Гедоническая", hedonic_model)]:
            model = make().fit(train, np.log(train["ppm"]))
            preds[name] = np.exp(model.predict(test))
        for name, p in preds.items():
            errors[name].extend(np.abs(p - test["ppm"]) / test["ppm"])
    return pd.DataFrame({
        "MAPE, %": {k: 100 * np.mean(v) for k, v in errors.items()},
        "Медианная ошибка, %": {k: 100 * np.median(v) for k, v in errors.items()},
    }).sort_values("MAPE, %")


def predict_market(model, df, t):
    """Цена м² на дату t при неизменном наборе квартир."""
    return np.median(np.exp(model.predict(df.assign(t=t))))


def summarize(df):
    """Описательные таблицы: цена м² по годам и по сериям домов."""
    yearly = df.groupby("year")["ppm"].agg(["count", "median", "mean"]).round(0)
    by_series = df.groupby("series")["ppm"].agg(["count", "median"]).round(0)
    return yearly, by_series


def forecast(df, n_boot=N_BOOT):
    """Прогноз с 80% интервалом (бутстрэп) для типичной цены м²."""
    rng = np.random.default_rng(SEED)
    times = [y + 0.5 for y in [BASE_YEAR] + FUTURE_YEARS]
    boot = []
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, len(df), len(df))]
        model = hedonic_model().fit(sample, np.log(sample["ppm"]))
        boot.append([predict_market(model, df, t) for t in times])
    boot = np.array(boot)

    model = hedonic_model().fit(df, np.log(df["ppm"]))
    point = np.array([predict_market(model, df, t) for t in times])
    growth = (boot / boot[:, [0]] - 1) * 100

    return pd.DataFrame({
        "год": [int(t) for t in times],
        "цена_м2": point,
        "низ_80": np.percentile(boot, 10, axis=0),
        "верх_80": np.percentile(boot, 90, axis=0),
        "рост_к_2026_%": (point / point[0] - 1) * 100,
        "рост_низ_%": np.percentile(growth, 10, axis=0),
        "рост_верх_%": np.percentile(growth, 90, axis=0),
    }).round(1)


def fit_ensemble(df, n_boot=150):
    """Обучает основную модель и n_boot бутстрэп-моделей (один раз, потом кэшируется).

    Нужен, чтобы оценка квартиры считалась мгновенно: после обучения каждая
    оценка - это только predict. Также сохраняем разброс цен реальных объявлений
    вокруг модели (10-й и 90-й процентили остатков).
    """
    rng = np.random.default_rng(SEED)
    y = np.log(df["ppm"])
    point = hedonic_model().fit(df, y)
    resid = y - point.predict(df)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        boot.append(hedonic_model().fit(df.iloc[idx], y.iloc[idx]))
    return {"point": point, "boot": boot,
            "resid_q": (float(np.percentile(resid, 10)), float(np.percentile(resid, 90)))}


def rooms_category(n_rooms, studio=False):
    """Число комнат, введённое человеком -> категория модели из CSV.

    В данных есть студии и 1-4 комнаты. Если комнат больше четырёх, берём
    категорию "4" (самая большая в данных); вторым значением возвращаем True,
    чтобы сайт мог предупредить об этом.
    """
    if studio:
        return "Студия", False
    n = int(n_rooms)
    return str(min(max(n, 1), 4)), n > 4


def estimate_apartment(ens, areas, location, rooms, floor_kind, series, finish,
                       horizon, base_t=None):
    """Стоимость квартиры сегодня и на каждый год вперёд (0..horizon).

    areas - список площадей (например, [от, середина, до]); все варианты
    считаются одним проходом по моделям, поэтому расчёт остаётся быстрым.
    Возвращает список таблиц, по одной на площадь, с колонками:
      цена               - оценка модели, USD
      низ_80, верх_80    - неопределённость модели (бутстрэп) для тренда
      разброс_низ/верх   - где обычно лежат цены реальных объявлений похожих квартир
    """
    base_t = today_t() if base_t is None else base_t
    areas = [float(a) for a in areas]
    steps = horizon + 1
    row = pd.DataFrame({
        "t": [base_t + k for _ in areas for k in range(steps)],
        "area": [a for a in areas for _ in range(steps)],
        "series": str(series), "finish": str(finish), "location": str(location),
        "rooms": str(rooms), "floor_type": str(floor_kind),
    })
    row["log_area"] = np.log(row["area"])

    ppm = np.exp(ens["point"].predict(row))
    boot = np.array([np.exp(m.predict(row)) for m in ens["boot"]]) * row["area"].to_numpy()
    price = ppm * row["area"].to_numpy()
    q_lo, q_hi = ens["resid_q"]

    tables = []
    for i in range(len(areas)):
        sl = slice(i * steps, (i + 1) * steps)
        tables.append(pd.DataFrame({
            "лет": np.arange(steps),
            "цена": price[sl],
            "низ_80": np.percentile(boot[:, sl], 10, axis=0),
            "верх_80": np.percentile(boot[:, sl], 90, axis=0),
            "разброс_низ": price[sl] * np.exp(q_lo),
            "разброс_верх": price[sl] * np.exp(q_hi),
        }))
    return tables


def make_figure(df, yearly, fc):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(df["t"], df["ppm"], alpha=0.45, label="Объявления")
    ax.plot(yearly.index + 0.5, yearly["median"], "o-", label="Медиана за год")
    x = fc["год"] + 0.5
    ax.plot(x, fc["цена_м2"], "s--", color="crimson", label="Прогноз")
    ax.fill_between(x, fc["низ_80"], fc["верх_80"], color="crimson",
                    alpha=0.15, label="80% интервал")
    ax.set(title="Бишкек: цена квартир за м²", xlabel="Год", ylabel="USD / м²")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot(df, yearly, fc):
    fig = make_figure(df, yearly, fc)
    fig.savefig(OUT / "forecast.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    df, bad = load_data(csv)

    print(f"Строк в работе: {len(df)}, исключено аномалий: {len(bad)}")
    print(bad[["date", "price", "currency", "area"]].to_string(index=False))

    yearly, by_series = summarize(df)
    print("\n--- Цена м² по годам, USD ---\n", yearly)
    print("\n--- Медиана м² по сериям, USD ---\n", by_series)

    metrics = backtest(df).round(1)
    print("\n--- Проверка на прошлом (меньше = лучше) ---\n", metrics)

    fc = forecast(df)
    print("\n--- Прогноз (середина года) ---\n", fc.to_string(index=False))

    actual = yearly.loc[BASE_YEAR, "median"] if BASE_YEAR in yearly.index else None
    if actual:
        gap = (fc.loc[0, "цена_м2"] / actual - 1) * 100
        print(f"\nВНИМАНИЕ: факт {BASE_YEAR} (медиана) {actual:.0f} USD/м², модель "
              f"{fc.loc[0, 'цена_м2']:.0f} USD/м² (расхождение {gap:+.0f}%).")

    plot(df, yearly, fc)
    fc.to_csv(OUT / "forecast.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "metrics.csv", encoding="utf-8-sig")
    print(f"\nФайлы сохранены в папку {OUT.resolve()}")


if __name__ == "__main__":
    main()
