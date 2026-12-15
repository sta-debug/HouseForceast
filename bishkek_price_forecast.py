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

CSV = sys.argv[1] if len(sys.argv) > 1 else "lalafo_bishkek_kvartiry_50_2015_2026.csv"
OUT = Path("results")
KGS_PER_USD = 87.45          # курс для перевода KGS, при необходимости обновите
PPM_RANGE = (200, 5000)      # допустимая цена за м², USD
FUTURE_YEARS = [2027, 2028, 2029]
N_BOOT = 2000
SEED = 42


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

    ok = df["ppm"].between(*PPM_RANGE)
    return df[ok].sort_values("date").reset_index(drop=True), df[~ok]


def trend_model():
    return make_pipeline(
        ColumnTransformer([("t", "passthrough", ["t"])]),
        LinearRegression())


def hedonic_model():
    """Цена зависит от времени, площади, серии и отделки."""
    prep = ColumnTransformer([
        ("num", "passthrough", ["t", "log_area"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["series", "finish"]),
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


def forecast(df):
    """Прогноз с 80% интервалом (бутстрэп) для типичной цены м²."""
    rng = np.random.default_rng(SEED)
    times = [y + 0.5 for y in [2026] + FUTURE_YEARS]
    boot = []
    for _ in range(N_BOOT):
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


def plot(df, yearly, fc):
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
    fig.savefig(OUT / "forecast.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df, bad = load_data(CSV)

    print(f"Строк в работе: {len(df)}, исключено аномалий: {len(bad)}")
    print(bad[["date", "price", "currency", "area"]].to_string(index=False))

    yearly = df.groupby("year")["ppm"].agg(["count", "median", "mean"]).round(0)
    print("\n--- Цена м² по годам, USD ---\n", yearly)

    print("\n--- Медиана м² по сериям, USD ---")
    print(df.groupby("series")["ppm"].agg(["count", "median"]).round(0))

    metrics = backtest(df).round(1)
    print("\n--- Проверка на прошлом (меньше = лучше) ---\n", metrics)

    fc = forecast(df)
    print("\n--- Прогноз (середина года) ---\n", fc.to_string(index=False))

    actual = yearly.loc[2026, "median"] if 2026 in yearly.index else None
    if actual:
        gap = (fc.loc[0, "цена_м2"] / actual - 1) * 100
        print(f"\nВНИМАНИЕ: факт 2026 (медиана) {actual:.0f} USD/м², модель "
              f"{fc.loc[0, 'цена_м2']:.0f} USD/м² (расхождение {gap:+.0f}%).")

    plot(df, yearly, fc)
    fc.to_csv(OUT / "forecast.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "metrics.csv", encoding="utf-8-sig")
    print(f"\nФайлы сохранены в папку {OUT.resolve()}")


if __name__ == "__main__":
    main()
