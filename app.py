import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Исходный файл модели должен лежать рядом с app.py
from bishkek_price_forecast import load_data, hedonic_model, KGS_PER_USD

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "lalafo_bishkek_kvartiry_50_2015_2026.csv"

st.set_page_config(
    page_title="Прогноз цен на квартиры в Бишкеке",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Данные и модель ----------
@st.cache_data
def get_data():
    df, bad = load_data(str(CSV_PATH))
    return df, bad

@st.cache_resource
def get_model():
    df, _ = get_data()
    model = hedonic_model()
    model.fit(df, np.log(df["ppm"]))
    return model

df, bad = get_data()
model = get_model()

# ---------- Оформление ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #172033; }
.panel {
    background: #ffffff; border: 1px solid #e6eaf2; border-radius: 18px;
    padding: 22px 24px; box-shadow: 0 5px 20px rgba(22, 34, 60, .045);
}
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
.stButton>button { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 🏠 Прогноз роста цен на квартиры в Бишкеке")
st.markdown("<div class='muted'>Оценка будущей стоимости квартиры на основе исторических объявлений за 2015–2026 годы</div>", unsafe_allow_html=True)
st.write("")

# ---------- Макет ----------
left, right = st.columns([1, 1.05], gap="large")

with left:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Параметры квартиры")
    st.caption("Укажите характеристики объекта для расчёта")

    locations = ["Центр", "Юг города", "Запад", "Восток", "Другой район"]
    location = st.selectbox("Район / локация", locations)

    property_type = st.selectbox("Тип жилья", ["Первичка", "Вторичка"])

    room_labels = ["Студия", "1 комн.", "2 комн.", "3 комн.", "4+ комн."]
    room_choice = st.radio("Количество комнат", room_labels, horizontal=True, index=2)

    area = st.slider("Площадь квартиры", min_value=20, max_value=220, value=45, step=1, format="%d м²")
    area = st.number_input("Площадь, м²", min_value=10.0, max_value=500.0, value=float(area), step=1.0)

    current_price = st.number_input(
        "Текущая примерная цена квартиры, USD",
        min_value=1000, max_value=5000000, value=65000, step=1000
    )

    series_options = sorted(df["series"].dropna().astype(str).unique().tolist())
    finish_options = sorted(df["finish"].dropna().astype(str).unique().tolist())
    series = st.selectbox("Серия дома", series_options, index=series_options.index("Не указано") if "Не указано" in series_options else 0)
    finish = st.selectbox("Состояние / отделка", finish_options, index=finish_options.index("Не указано") if "Не указано" in finish_options else 0)

    st.markdown("**Горизонт прогноза**")
    horizon_choice = st.radio("Срок", ["1 год", "3 года", "5 лет", "Свой"], horizontal=True, index=3)
    if horizon_choice == "Свой":
        horizon = st.slider("Количество лет", min_value=1, max_value=10, value=7)
    else:
        horizon = int(horizon_choice.split()[0])

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    # Расчёт индивидуальной цены за м². Локация, тип и комнаты оставлены
    # в форме как параметры описания: исходная модель их не использует.
    base_year = 2026.5
    future_year = 2026 + horizon + 0.5
    row_base = pd.DataFrame([{
        "t": base_year, "log_area": np.log(float(area)),
        "series": str(series), "finish": str(finish)
    }])
    row_future = row_base.copy()
    row_future["t"] = future_year

    try:
        base_ppm = float(np.exp(model.predict(row_base)[0]))
        future_ppm = float(np.exp(model.predict(row_future)[0]))
        if not np.isfinite(base_ppm) or base_ppm <= 0:
            raise ValueError("Модель вернула некорректное значение")
        ratio = future_ppm / base_ppm
        forecast_price = current_price * ratio
        growth = (ratio - 1) * 100
        annual_growth = ((ratio ** (1 / horizon)) - 1) * 100
    except Exception:
        st.error("Не удалось рассчитать прогноз. Проверьте параметры квартиры и данные.")
        st.stop()

    st.markdown("<div class='hero'>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:14px;opacity:.9'>Ваш прогноз · через {horizon} лет</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='big-number'>${forecast_price:,.0f}</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='opacity:.85;font-size:13px'>≈ {forecast_price*KGS_PER_USD:,.0f} сом</div>", unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        st.markdown(f"<div class='metric-tile'><div style='font-size:12px;opacity:.85'>Прогнозируемый рост</div><div style='font-size:23px;font-weight:750'>+{growth:.1f}%</div></div>", unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='metric-tile'><div style='font-size:12px;opacity:.85'>Рост в деньгах</div><div style='font-size:23px;font-weight:750'>${forecast_price-current_price:,.0f}</div></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Как может меняться цена")
    st.caption("Модельный сценарий для выбранной квартиры")
    years = np.arange(0, horizon + 1)
    prices = []
    for y in years:
        row = row_base.copy()
        row["t"] = 2026.5 + int(y)
        ppm = float(np.exp(model.predict(row)[0]))
        prices.append(current_price * ppm / base_ppm)

    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.plot(years, prices, marker="o", linewidth=2.5)
    ax.fill_between(years, prices, alpha=0.10)
    ax.set_xticks(years if horizon <= 7 else [0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Лет от текущего момента")
    ax.set_ylabel("Стоимость, USD")
    ax.grid(True, alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Текущая цена", f"${current_price:,.0f}")
with c2:
    st.metric("Ориентир за м² сейчас", f"${current_price/area:,.0f}")
with c3:
    st.metric("Среднегодовой рост", f"{annual_growth:+.1f}%")

st.markdown("""
<div class="small-note">
<b>Важно:</b> это ориентировочный сценарий, а не гарантия будущей цены. В исходной модели учитываются
время, площадь, серия дома и отделка. Выбранные район, тип жилья и количество комнат отображаются
как параметры объекта, но пока не влияют на расчёт, поскольку таких признаков нет в используемой
модели. Результат зависит от качества и небольшого объёма исходных объявлений. Курс для отображения
в сомах задан в исходном Python-файле и может отличаться от текущего.
</div>
""", unsafe_allow_html=True)

with st.expander("О данных и модели"):
    st.write(f"В расчёте используется {len(df)} объявлений после фильтрации аномальных цен за м².")
    st.write("Прогноз строится гедонической моделью Ridge из исходного файла bishkek_price_forecast.py.")
    st.write("Модель оценивает изменение цены за квадратный метр, а затем масштабирует его на введённую текущую стоимость квартиры.")
