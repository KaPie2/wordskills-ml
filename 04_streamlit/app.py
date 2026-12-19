from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогноз по таблице", layout="wide")
# На экзамене достаточно app.py и собственной модели в одной папке.
folder = Path(__file__).resolve().parent
path = folder / "model.joblib"
if not path.exists():
    candidates = {
        "Шаблон": folder.parent / "01_template" / "model.joblib",
        "Housing": folder.parent / "03_housing" / "model.joblib",
    }
    available = {label: file for label, file in candidates.items() if file.is_file()}
    if available:
        label = st.sidebar.selectbox("Модель", list(available))
        path = available[label]
if not path.exists():
    st.warning("Завершите B6 и положите model.joblib рядом с app.py.")
    st.stop()

# Используем только собственный файл, сохранённый в B6.
bundle = joblib.load(path)
if "metrics" not in bundle:
    st.error("Положите рядом с приложением модель из новой версии B6.")
    st.stop()
model = bundle["model"]
fields = list(model.feature_names_in_)
unit = bundle["unit"]
page = st.sidebar.radio("Раздел", ["О данных", "Прогноз"])
st.caption(f"Регрессия · {bundle['target']} · {unit}")

if page == "О данных":
    st.title("Добро пожаловать!")
    st.write(bundle["description"] or f"По параметрам каждой строки оцениваем {bundle['target']}.")
    st.write("Модель", bundle.get("winner", type(model[-1]).__name__))
    a, b, c = st.columns(3)
    a.metric("Строк в обучении", bundle["rows"])
    b.metric("Признаков", len(fields))
    c.metric("MAE на тесте", f"{bundle['metrics']['MAE']:,.0f} {unit}")
    st.subheader("Поля входной таблицы")
    st.dataframe(bundle["schema"])
    st.caption("На странице «Прогноз» загрузите таблицу без цели. Лишние поля сохранятся в результате.")
else:
    st.title("Прогноз по файлу")
    st.write("Обязательные поля", ", ".join(fields))
    a, b, c = st.columns(3)
    sep = a.selectbox("Разделитель CSV", [",", ";"])
    decimal = b.selectbox("Десятичный знак", [".", ","])
    encoding = c.selectbox("Кодировка CSV", ["utf-8-sig", "cp1251"])
    upload = st.file_uploader("Таблица CSV или Excel", type=["csv", "xlsx", "xlsm"])
    if upload is not None:
        try:
            dtypes = {c: str for c in bundle["cat"]}
            if upload.name.lower().endswith(".csv"):
                raw = pd.read_csv(upload, sep=sep, decimal=decimal, encoding=encoding, dtype=dtypes)
            else:
                raw = pd.read_excel(upload, decimal=decimal, dtype=dtypes)
            missing = [c for c in fields if c not in raw]
            if missing:
                raise ValueError("Нет полей " + ", ".join(missing) + ". Проверьте разделитель.")
            if raw.empty:
                raise ValueError("В таблице нет строк.")
            if "prediction" in raw:
                raise ValueError("Переименуйте существующий столбец prediction.")
            st.dataframe(raw.head())
            inputs = raw[fields].replace(r"^\s*$", np.nan, regex=True).copy()
            for col in bundle["num"]:
                inputs[col] = pd.to_numeric(inputs[col], errors="raise").replace([np.inf, -np.inf], np.nan)
            for col in bundle["cat"]:
                inputs[col] = inputs[col].astype("string").str.strip().astype(object)
                inputs[col] = inputs[col].where(inputs[col].notna(), np.nan)
            if st.button("Рассчитать прогноз", type="primary"):
                result = raw.assign(prediction=model.predict(inputs))
                st.success(f"Готово · строк {len(result)} · единицы прогноза {unit}")
                st.dataframe(result[["prediction"] + list(raw.columns)])
                st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
        except Exception as error:
            st.error(f"Проверьте файл и типы полей. {error}")
