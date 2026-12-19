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
    explanations = {
        "Ridge": "Модель складывает взвешенные признаки. Штраф за большие коэффициенты снижает чувствительность к шуму.",
        "LinearRegression": "Модель умножает признаки на обученные коэффициенты и складывает результаты со свободным членом.",
        "DecisionTreeRegressor": "Дерево последовательно проверяет пороги признаков и выдаёт оценку в конечном узле.",
        "RandomForestRegressor": "Лес усредняет прогнозы деревьев, обученных с разными наборами наблюдений и признаков.",
        "ExtraTreesRegressor": "Модель усредняет деревья со случайными вариантами порогов.",
        "GradientBoostingRegressor": "Каждое следующее дерево корректирует ошибки уже построенных деревьев.",
        "DummyRegressor": "Базовая модель возвращает постоянную оценку, не учитывая признаки.",
        "TransformedTargetRegressor": "Модель обучается на преобразованной цели, затем возвращает прогноз в исходные единицы.",
    }
    st.write(explanations.get(type(model[-1]).__name__, "Конвейер преобразует входные поля и рассчитывает числовой прогноз для каждой строки."))
    a, b, c = st.columns(3)
    a.metric("Строк в обучении", bundle["rows"])
    b.metric("Признаков", len(fields))
    c.metric("MAE на тесте", f"{bundle['metrics']['MAE']:,.4g} {unit}")
    st.subheader("Поля входной таблицы")
    st.dataframe(bundle["schema"])
    st.caption("На странице «Прогноз» загрузите таблицу без цели. Можно выгрузить всю таблицу или только идентификатор и прогноз.")
else:
    st.title("Прогноз по файлу")
    st.write("Обязательные поля", ", ".join(fields))
    a, b, c = st.columns(3)
    sep = a.selectbox("Разделитель CSV", [",", ";", "|", "\t", "Другой"])
    if sep == "Другой":
        sep = st.text_input("Один символ разделителя", max_chars=1)
        if not sep:
            st.stop()
    decimal = b.selectbox("Десятичный знак", [".", ","])
    encoding = c.selectbox("Кодировка CSV", ["utf-8-sig", "cp1251"])
    short = st.checkbox("Выгрузить только ID и прогноз", value=bool(bundle.get("id_col")))
    id_col = st.text_input("Название столбца ID", value=bundle.get("id_col") or "").strip()
    pred_col = st.text_input("Название столбца прогноза", value="prediction").strip()
    out_sep = st.selectbox("Разделитель выходного CSV", [",", ";", "|", "\t"])
    upload = st.file_uploader("Таблица CSV или Excel", type=["csv", "xlsx", "xlsm"])
    if upload is not None:
        try:
            dtypes = {c: str for c in bundle["cat"]}
            if short and not id_col:
                raise ValueError("Укажите имя столбца ID.")
            if id_col and id_col not in fields:
                dtypes[id_col] = str
            if upload.name.lower().endswith(".csv"):
                raw = pd.read_csv(upload, sep=sep, decimal=decimal, encoding=encoding, dtype=dtypes)
            else:
                raw = pd.read_excel(upload, decimal=decimal, dtype=dtypes)
            missing = [c for c in fields if c not in raw]
            if missing:
                raise ValueError("Нет полей " + ", ".join(missing) + ". Проверьте разделитель.")
            if raw.empty:
                raise ValueError("В таблице нет строк.")
            if not pred_col or pred_col in raw:
                raise ValueError("Введите непустое новое имя для прогноза.")
            if short:
                if id_col not in raw or raw[id_col].isna().any() or raw[id_col].astype(str).str.strip().eq("").any():
                    raise ValueError("Проверьте наличие и заполненность ID.")
                if raw[id_col].duplicated().any():
                    st.warning("ID повторяются. Будет выдан один прогноз на каждую строку.")
            st.dataframe(raw.head())
            inputs = raw[fields].replace(r"^\s*$", np.nan, regex=True).copy()
            for col in bundle["num"]:
                inputs[col] = pd.to_numeric(inputs[col], errors="raise").replace([np.inf, -np.inf], np.nan)
            for col in bundle["cat"]:
                inputs[col] = inputs[col].astype("string").str.strip().astype(object)
                inputs[col] = inputs[col].where(inputs[col].notna(), np.nan)
            if st.button("Рассчитать прогноз", type="primary"):
                result = raw[[id_col]].copy() if short else raw.copy()
                result[pred_col] = model.predict(inputs)
                st.success(f"Готово · строк {len(result)} · единицы прогноза {unit}")
                st.dataframe(result[[pred_col] + [col for col in result if col != pred_col]])
                st.download_button("Скачать прогнозы", result.to_csv(index=False, sep=out_sep).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
        except Exception as error:
            st.error(f"Проверьте файл и типы полей. {error}")
