import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit import runtime

# Запуск командой "python app.py": поднимаем веб-сервер Streamlit,
# который сам откроет сайт в браузере.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli

    os.environ.setdefault("STREAMLIT_SERVER_SHOW_EMAIL_PROMPT", "false")
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())] + sys.argv[1:]
    sys.exit(cli.main())

import matplotlib.pyplot as plt

# Все расчёты выполняются в bishkek_price_forecast.py на данных из CSV.
# Здесь только ввод параметров и отображение результата.
from bishkek_price_forecast import (
    BASE_YEAR, DEFAULT_CSV, FLOOR_TYPES, KGS_PER_USD, PPM_RANGE,
    backtest, estimate_apartment, fit_ensemble, forecast, load_data, make_figure,
    rooms_category, summarize,
)

st.set_page_config(
    page_title="Прогноз цен на квартиры в Бишкеке",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if not Path(DEFAULT_CSV).exists():
    st.error(f"Не найден файл с данными: {Path(DEFAULT_CSV).name}. "
             "Положите его в одну папку с app.py.")
    st.stop()


# ---------- Данные и расчёты (из bishkek_price_forecast.py) ----------
@st.cache_data(show_spinner="Считаю модель по данным из CSV…")
def get_analysis():
    df, bad = load_data(str(DEFAULT_CSV))
    yearly, by_series = summarize(df)
    metrics = backtest(df).round(1)
    fc = forecast(df, n_boot=200)
    return df, bad, yearly, by_series, metrics, fc


@st.cache_resource(show_spinner="Обучаю модель на данных из CSV…")
def get_ensemble():
    # Обучается один раз; дальше каждая оценка квартиры - это быстрый predict
    return fit_ensemble(get_analysis()[0], n_boot=100)


df, bad, yearly, by_series, metrics, fc = get_analysis()
year_from, year_to = int(df["year"].min()), int(df["year"].max())

# ---------- Оформление ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { max-width: 1180px; padding-top: 4rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #172033; }
.hero {
    background: linear-gradient(135deg, #1e40af 0%, #2563eb 65%, #3978f4 100%);
    border-radius: 20px; padding: 25px; color: white;
    box-shadow: 0 10px 25px rgba(37,99,235,.20);
}
.hero * { color: white !important; }
.big-number { font-size: clamp(30px, 4vw, 42px); font-weight: 800; letter-spacing: -1.5px; }
.metric-tile {
    background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2);
    border-radius: 12px; padding: 12px 14px; min-height: 74px;
}
.muted { color: #8791a4; font-size: 12px; }
.small-note { color: #6b7280; font-size: 12px; line-height: 1.5; }
div[data-testid="stMetric"] {
    background: #f8faff; border: 1px solid #e6ebf5; border-radius: 12px;
    padding: 12px 14px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("## 🏠 Прогноз роста цен на квартиры в Бишкеке")
st.markdown(
    f"<div class='muted'>Модель обучена на {len(df)} объявлениях за {year_from}–{year_to} годы "
    f"(файл {Path(DEFAULT_CSV).name})</div>",
    unsafe_allow_html=True,
)
st.write("")

tab_calc, tab_market = st.tabs(["Оценка стоимости квартиры", "Рынок и качество модели"])

# =====================================================================
# Вкладка 1. Оценка стоимости квартиры (пересчёт при каждом изменении)
# =====================================================================
with tab_calc:
    ens = get_ensemble()
    left, right = st.columns([1, 1.05], gap="large")

    with left, st.container(border=True):
        st.subheader("Параметры квартиры")
        st.caption("Стоимость пересчитывается сразу при любом изменении")

        locations = sorted(df["location"].unique())
        default_loc = df["location"].value_counts().index[0]
        location = st.selectbox("Район / локация", locations, index=locations.index(default_loc))

        studio = st.checkbox("Студия")
        n_rooms = st.number_input("Количество комнат", min_value=1, max_value=10, value=2,
                                  step=1, disabled=studio)
        rooms, rooms_capped = rooms_category(n_rooms, studio)

        st.markdown("**Площадь, м²**")
        a1, a2 = st.columns(2)
        area_from = a1.number_input("От", min_value=10.0, max_value=500.0, value=50.0, step=1.0)
        area_to = a2.number_input("До", min_value=10.0, max_value=500.0, value=70.0, step=1.0)
        if area_from > area_to:
            st.warning("«От» больше, чем «До»: значения поменяны местами.")
            area_from, area_to = area_to, area_from
        area_mid = (area_from + area_to) / 2

        data_lo, data_hi = float(df["area"].min()), float(df["area"].max())
        if area_from < data_lo or area_to > data_hi:
            st.caption(f"В данных площади от {data_lo:.0f} до {data_hi:.0f} м². "
                       "За пределами этого диапазона оценка менее надёжна.")
        if rooms_capped:
            st.caption("В данных нет квартир с более чем 4 комнатами: считаю как 4 комнаты, "
                       "а размер квартиры учитывает площадь.")

        floor_kind = st.selectbox("Этаж", FLOOR_TYPES, index=FLOOR_TYPES.index("2–9 этаж"))

        series_options = sorted(df["series"].unique())
        finish_options = sorted(df["finish"].unique())
        series = st.selectbox("Серия дома", series_options,
                              index=series_options.index("Не указано") if "Не указано" in series_options else 0)
        finish = st.selectbox("Состояние / отделка", finish_options,
                              index=finish_options.index("Не указано") if "Не указано" in finish_options else 0)

        horizon_choice = st.radio("Горизонт прогноза", ["1 год", "3 года", "5 лет", "Свой"],
                                  horizontal=True, index=1)
        if horizon_choice == "Свой":
            horizon = st.slider("Количество лет", min_value=1, max_value=10, value=7)
        else:
            horizon = int(horizon_choice.split()[0])

        listing_price = st.number_input("Цена из объявления, USD (необязательно, для сравнения)",
                                        min_value=0, max_value=5000000, value=0, step=1000)

    with right:
        ap_lo, ap, ap_hi = estimate_apartment(
            ens, [area_from, area_mid, area_to], location, rooms, floor_kind,
            series, finish, horizon)
        now, last = ap.iloc[0], ap.iloc[-1]
        growth = (last["цена"] / now["цена"] - 1) * 100
        annual_growth = ((last["цена"] / now["цена"]) ** (1 / horizon) - 1) * 100
        unit = "год" if horizon == 1 else "года" if horizon < 5 else "лет"
        today = pd.Timestamp.now().strftime("%d.%m.%Y")
        same_area = area_from == area_to
        area_text = f"{area_mid:.0f} м²" if same_area else f"{area_from:.0f}–{area_to:.0f} м²"
        headline = (f"&#36;{now['цена']:,.0f}" if same_area else
                    f"&#36;{ap_lo.iloc[0]['цена']:,.0f} – &#36;{ap_hi.iloc[0]['цена']:,.0f}")
        future = (f"&#36;{last['цена']:,.0f}" if same_area else
                  f"&#36;{ap_lo.iloc[-1]['цена']/1000:,.0f}k – &#36;{ap_hi.iloc[-1]['цена']/1000:,.0f}k")

        st.markdown(
            f"<div class='hero'>"
            f"<div style='font-size:14px'>Оценка стоимости на {today} · {area_text}</div>"
            f"<div class='big-number'>{headline}</div>"
            f"<div style='font-size:13px'>"
            + ("" if same_area else f"Для средней площади {area_mid:.0f} м²: &#36;{now['цена']:,.0f} · ")
            + f"&#36;{now['цена']/area_mid:,.0f} за м² · ≈ {now['цена']*KGS_PER_USD:,.0f} сом</div>"
            f"<div style='font-size:13px;margin-top:4px'>Обычный диапазон цен похожих квартир "
            f"({area_mid:.0f} м²): &#36;{now['разброс_низ']:,.0f} – &#36;{now['разброс_верх']:,.0f}</div>"
            f"<div style='display:flex;gap:12px;margin-top:14px'>"
            f"<div class='metric-tile' style='flex:1'><div style='font-size:12px'>Через {horizon} {unit}</div>"
            f"<div style='font-size:23px;font-weight:700'>{future}</div></div>"
            f"<div class='metric-tile' style='flex:1'><div style='font-size:12px'>Рост за период</div>"
            f"<div style='font-size:23px;font-weight:700'>{growth:+.1f}%</div></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

        st.write("")
        chart_box = st.container(border=True)
        chart_box.subheader("Как может меняться стоимость")
        chart_box.caption("Линия: средняя площадь. Полоса: от меньшей до большей площади")
        fig, ax = plt.subplots(figsize=(8, 3.0))
        ax.plot(ap["лет"], ap["цена"], marker="o", linewidth=2.5)
        if not same_area:
            ax.fill_between(ap["лет"], ap_lo["цена"], ap_hi["цена"], alpha=0.18)
        if listing_price > 0:
            ax.axhline(listing_price, color="crimson", linestyle="--", linewidth=1.2,
                       label="Цена из объявления")
            ax.legend(frameon=False)
        ax.set_xticks(ap["лет"])
        ax.set_xlabel("Лет от сегодняшнего дня")
        ax.set_ylabel("Стоимость, USD")
        ax.grid(True, alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        chart_box.pyplot(fig)
        plt.close(fig)

    st.write("")
    c1, c2, c3 = st.columns(3)
    if same_area:
        c1.metric("Стоимость сегодня", f"${now['цена']:,.0f}")
    else:
        c1.metric("Стоимость сегодня",
                  f"${ap_lo.iloc[0]['цена']/1000:,.0f}k – ${ap_hi.iloc[0]['цена']/1000:,.0f}k")
    c2.metric("Среднегодовой рост", f"{annual_growth:+.1f}%")
    if listing_price > 0:
        lo_p, hi_p = ap_lo.iloc[0]["цена"], ap_hi.iloc[0]["цена"]
        if listing_price > hi_p:
            note = f"{(listing_price / hi_p - 1) * 100:.0f}% выше оценки"
        elif listing_price < lo_p:
            note = f"{(1 - listing_price / lo_p) * 100:.0f}% ниже оценки"
        else:
            note = "в пределах оценки"
        c3.metric("Цена из объявления", f"${listing_price:,.0f}", delta=note, delta_color="off")
    else:
        c3.metric("Цена за м²", f"${now['цена']/area_mid:,.0f}")

    st.markdown(
        "<div class='small-note'><b>Важно:</b> оценка построена по объявлениям из CSV за разные годы: "
        "модель приводит цены разных лет к сегодняшнему дню и учитывает район, комнаты, площадь, "
        "этаж, серию дома и отделку. Это не официальная оценка и не гарантия цены сделки. "
        "Прогноз на годы вперёд продолжает прошлый тренд и не учитывает изменение курса, ставок "
        "и спроса, поэтому чем дальше горизонт, тем он ненадёжнее.</div>",
        unsafe_allow_html=True,
    )

# =====================================================================
# Вкладка 2. Рынок и качество модели
# =====================================================================
with tab_market:
    last_year = int(yearly.index.max())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Объявлений в расчёте", f"{len(df)}")
    m2.metric("Исключено как аномалии", f"{len(bad)}")
    m3.metric(f"Медиана м² в {last_year}", f"${yearly.loc[last_year, 'median']:,.0f}")
    m4.metric(f"Прогноз м² на {int(fc['год'].iloc[-1])}", f"${fc['цена_м2'].iloc[-1]:,.0f}",
              delta=f"{fc['рост_к_2026_%'].iloc[-1]:+.1f}% к {BASE_YEAR}", delta_color="off")

    st.write("")
    with st.container(border=True):
        st.subheader("Цена квадратного метра: история и прогноз")
        fig = make_figure(df, yearly, fc)
        st.pyplot(fig)
        plt.close(fig)

    st.write("")
    col_a, col_b = st.columns(2, gap="large")
    with col_a, st.container(border=True):
        st.subheader("Прогноз рынка")
        st.caption("Типичная цена м², USD, 80% интервал")
        st.dataframe(
            fc.rename(columns={
                "год": "Год", "цена_м2": "Цена м²", "низ_80": "Нижняя граница",
                "верх_80": "Верхняя граница", "рост_к_2026_%": f"Рост к {BASE_YEAR}, %",
                "рост_низ_%": "Рост, низ %", "рост_верх_%": "Рост, верх %",
            }),
            hide_index=True,
        )
    with col_b, st.container(border=True):
        st.subheader("Проверка модели на прошлых годах")
        st.caption("Ошибка прогноза на следующий год, чем меньше, тем лучше")
        st.dataframe(metrics)
        best = metrics.index[0]
        st.caption(f"Лучший результат по MAPE: «{best}». Если разрыв между моделями "
                   "небольшой, преимущество модели над простым ориентиром невелико.")

    st.write("")
    col_c, col_d = st.columns(2, gap="large")
    with col_c, st.container(border=True):
        st.subheader("Цена м² по годам")
        st.caption("Количество объявлений, медиана и среднее, USD")
        st.dataframe(yearly.rename(columns={"count": "Объявлений", "median": "Медиана",
                                            "mean": "Среднее"}))
    with col_d, st.container(border=True):
        st.subheader("Цена м² по сериям домов")
        st.caption("Количество объявлений и медиана, USD")
        st.dataframe(by_series.rename(columns={"count": "Объявлений", "median": "Медиана"}))

    with st.expander(f"Исключённые объявления ({len(bad)})"):
        st.caption(f"Исключены строки с ценой за м² вне диапазона "
                   f"{PPM_RANGE[0]}–{PPM_RANGE[1]} USD. Суммы в KGS переведены по курсу "
                   f"{KGS_PER_USD} сом за доллар.")
        st.dataframe(bad[["date", "price", "currency", "area", "location", "ppm"]]
                     .assign(ppm=bad["ppm"].round(1), date=bad["date"].dt.date)
                     .rename(columns={"date": "Дата", "price": "Цена", "currency": "Валюта",
                                      "area": "Площадь", "location": "Район",
                                      "ppm": "USD за м²"}),
                     hide_index=True)

    with st.expander("О модели"):
        st.write("Гедоническая регрессия Ridge: логарифм цены за м² зависит от времени, "
                 "логарифма площади, района, числа комнат, группы этажа, серии дома и отделки. "
                 "Время позволяет использовать объявления разных лет: модель оценивает, как "
                 "менялись цены, и пересчитывает их на сегодняшнюю дату.")
        st.write("Полоса на графике квартиры получена бутстрэпом по объявлениям из CSV. "
                 "«Обычный диапазон» это 10–90 процентили отклонений реальных объявлений от "
                 "модели (на обучающих данных, поэтому может быть чуть оптимистичным).")
