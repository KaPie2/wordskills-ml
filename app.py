from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Лаборатория прогнозов", layout="wide")
path = Path(__file__).with_name("model.joblib")
if not path.exists():
    st.warning("Выполните модуль B и положите model.joblib рядом с app.py.")
    st.stop()

# Загружайте только свой локальный файл модели.
bundle = joblib.load(path)
model = bundle["model"]
fields = bundle["schema"].index.tolist()
page = st.sidebar.radio("Раздел", ["О данных", "Прогноз"])
task = "Классификация" if bundle["task"] == "classification" else "Регрессия"
st.caption(f"{task} · Цель — {bundle['target']}")
if page == "О данных":
    st.title("Добро пожаловать в лабораторию прогнозов")
    st.write("Загрузите таблицу на странице «Прогноз». Каждая строка получит свой прогноз.")
    a, b, c = st.columns(3)
    a.metric("Строк в обучении", bundle["rows"])
    b.metric("Признаков", len(fields))
    c.metric("Числовых", len(bundle["numeric"]))
    st.subheader("Поля входной таблицы")
    st.dataframe(bundle["schema"])
    st.write("Алгоритм", type(model[-1]).__name__)
    st.caption("Пустые значения заполняются по обучающей выборке. Лишние поля сохраняются в выгрузке.")
else:
    st.title("Прогноз по файлу")
    st.write("Обязательные поля", ", ".join(fields))
    sep = st.selectbox("Разделитель CSV", [",", ";"])
    upload = st.file_uploader("Таблица CSV в UTF-8 или Excel", type=["csv", "xlsx"])
    if upload is not None:
        try:
            raw = (pd.read_csv(upload, sep=sep) if upload.name.lower().endswith(".csv")
                   else pd.read_excel(upload))
            missing = [c for c in fields if c not in raw]
            if missing:
                raise ValueError("Нет полей " + ", ".join(missing) + ". Проверьте разделитель.")
            if raw.empty:
                raise ValueError("В таблице нет строк.")
            if "prediction" in raw:
                raise ValueError("Переименуйте существующий столбец prediction.")
            st.dataframe(raw.head())
            inputs = raw[fields].copy()
            for col in bundle["numeric"]:
                inputs[col] = pd.to_numeric(inputs[col], errors="raise")
            inputs = inputs.replace([np.inf, -np.inf], np.nan)
            if st.button("Рассчитать прогноз", type="primary"):
                result = raw.assign(prediction=model.predict(inputs))
                st.success(f"Готово · строк {len(result)}")
                st.dataframe(result)
                st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
        except Exception as error:
            st.error(f"Проверьте файл и типы полей. {error}")
