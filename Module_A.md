# Модуль A · Подготовка данных для регрессии

**Шаблон.** Впишите свой номер и переименуйте файл. В отчёте объясните, что означает одна строка, когда нужен прогноз и в каких единицах измеряется цель.

## A1. ЗАМЕНИТЬ · настройки задачи
Для репетиции выполните всё без правок. На экзамене сначала укажите FILE и посмотрите список полей в A2. Вернитесь сюда, заполните остальные параметры и перезапустите A. При чтении Excel используется первый лист.

Настройки данных — A1, основная метрика — B1. В B4 функция add_model обучает модель и пополняет таблицу. Альтернативные способы обработки собраны в Variants.md.

~~~python
FILE = None             # например "data/train.csv" или "data.xlsx"
TARGET = "target"       # точное имя столбца с числом, которое предсказываем
DROP = []               # например ["id", "итог_после_события"]
AS_CATEGORY = []        # например ["код_района"], если код записан числом
SEP = ","               # для CSV часто ";"
DECIMAL = "."           # для 12,5 поставьте ","
ENCODING = "utf-8-sig"  # если ошибка декодирования, попробуйте "cp1251"
DESCRIPTION = ""        # например "Одна строка — квартира. Оцениваем цену по параметрам объявления."
UNIT = ""               # например "руб."
MEANINGS = {}           # например {"area": "Площадь, м²", "floor": "Этаж"}
REMOVE_DUPLICATES = True  # False, если одинаковые строки — разные наблюдения
TEST_SIZE = 0.20
SEED = 42
~~~

## A2. Загрузка, объединение и первичный осмотр
Встроенный пример — искусственные данные о квартирах. Цена зависит от площади, района и возраста здания. В примере есть пропуски и повторные строки. Интернет не требуется.

~~~python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

if FILE is None:
    rng = np.random.default_rng(SEED)
    area = rng.integers(25, 115, 400)
    age = rng.integers(0, 60, 400)
    district = rng.choice(["Центр", "Север", "Юг"], 400)
    df = pd.DataFrame({"area": area, "rooms": np.ceil(area / 29),
                       "age": age, "district": district,
                       "target": (area * 105 + 900 * (district == "Центр")
                                  - 12 * age + rng.normal(0, 350, 400)).round()})
    df.loc[::19, "age"] = np.nan
    df.loc[::23, "district"] = np.nan
    df.loc[0, "target"] = np.nan
    df = pd.concat([df, df.iloc[1:4]], ignore_index=True)
elif Path(FILE).suffix.lower() in (".xlsx", ".xlsm"):
    df = pd.read_excel(FILE, decimal=DECIMAL, dtype={c: str for c in AS_CATEGORY})
else:
    df = pd.read_csv(FILE, sep=SEP, decimal=DECIMAL, encoding=ENCODING,
                     dtype={c: str for c in AS_CATEGORY})

# Вариант 1. Добавить столбцы из справочника по общему ключу
# ref = pd.read_csv("districts.csv", sep=SEP, encoding=ENCODING)
# df = df.merge(ref, on="district_id", how="left", validate="many_to_one", indicator=True)
# print(df.pop("_merge").value_counts())  # left_only — ключ не найден
# Вариант 2. Добавить строки с теми же полями
# df = pd.concat([df, pd.read_csv("part2.csv", sep=SEP, encoding=ENCODING)], ignore_index=True)

print(df.shape, df.columns.tolist())
display(df.head())
df.info()
display(df.describe(include="all").T)
~~~

## A3. Цель, повторы и разбиение
Не заполняем отсутствующую цель средним. Убираем строки без известного ответа из обучения. Если прислали отдельный файл для прогнозов, оставьте его для C. Удалите из X идентификаторы и всё, что станет известно только после события.

Ниже строки считаются независимыми. Для будущих дат отсортируйте данные по времени и отделите последнюю часть без перемешивания. Если один объект встречается многократно, делите по группам. В обоих случаях измените и CV в B4.

~~~python
from sklearn.model_selection import train_test_split

assert TARGET in df and TARGET not in DROP, "Проверьте TARGET, DROP и разделитель"
data = df.replace(r"^\s*$", np.nan, regex=True).copy()
data[TARGET] = pd.to_numeric(data[TARGET], errors="raise")
data = data.replace([np.inf, -np.inf], np.nan)
print("Без цели:", data[TARGET].isna().sum())
data = data.dropna(subset=[TARGET])
print("Полных повторов среди размеченных:", data.duplicated().sum())
if REMOVE_DUPLICATES:
    data = data.drop_duplicates()
X = data.drop(columns=[TARGET] + DROP)
y = data[TARGET]
assert X.shape[1] and y.nunique() > 1, "Нужны признаки и непостоянная числовая цель"
print("Итоговые признаки:", X.columns.tolist())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED)
print("Обучение:", X_train.shape, "Тест:", X_test.shape)
~~~

## A4. Словарь, распределения и выбросы
Границы IQR считаем только на обучении. Выход за границу означает повод проверить запись. Например, дорогая квартира может быть реальным наблюдением. Отрицательную площадь стоит сверить с описанием. Если исправляете ошибку правилом, повторите его и в приложении.

~~~python
assert set(AS_CATEGORY) <= set(X_train), "Проверьте AS_CATEGORY"
num = [c for c in X_train.select_dtypes(include="number") if c not in AS_CATEGORY]
cat = [c for c in X_train if c not in num]
meaning = MEANINGS if FILE is not None else {
    "area": "Площадь, м²", "rooms": "Число комнат", "age": "Возраст дома, лет",
    "district": "Район", "target": "Цена, тыс. руб."}
train = X_train.assign(**{TARGET: y_train})
schema = pd.DataFrame({
    "Смысл": [meaning.get(c, "") for c in train],
    "Тип": train.dtypes.astype(str),
    "Пропуски, %": (100 * train.isna().mean()).round(2),
    "Уникальных": train.nunique(),
    "Обработка": ["цель" if c == TARGET else "медиана и масштабирование"
                  if c in num else "мода и OneHot" for c in train]})
display(schema, train.describe(include="all").T)
for start in range(0, len(num) + 1, 9):
    train[([TARGET] + num)[start:start+9]].hist(bins=20, figsize=(11, 6))
    plt.tight_layout()
    plt.show()
for c in cat:
    display(X_train[c].value_counts(dropna=False).head(8))
q1, q3 = train[num + [TARGET]].quantile(.25), train[num + [TARGET]].quantile(.75)
iqr = q3 - q1
outside = (train[q1.index] < q1 - 1.5*iqr) | (train[q1.index] > q3 + 1.5*iqr)
display(outside.sum().rename("За границами IQR"))
~~~

## A5. Предобработка
Числа заполняем медианой, категории — самым частым значением. Масштабирование помогает сравнивать коэффициенты Ridge. OneHot создаёт столбец для каждого значения категории. Неизвестный район в новых данных не остановит прогноз. Пустые целиком поля лучше исключить через DROP.

Это предварительная проверка. В B такой же конвейер обучается заново внутри каждого разбиения CV, чтобы статистика проверочных строк не влияла на обучение.

~~~python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def prepare(frame, num, cat):
    result = frame.copy()
    for col in num:
        result[col] = pd.to_numeric(result[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    for col in cat:
        result[col] = result[col].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan).astype(object)
        result[col] = result[col].where(result[col].notna(), np.nan)
    return result

def make_prep(num, cat):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat)
    ])

X_train = prepare(X_train, num, cat)
X_test = prepare(X_test, num, cat)
preview = make_prep(num, cat)
Z_train = preview.fit_transform(X_train)
Z_test = preview.transform(X_test)
print("Размеры после обработки:", Z_train.shape, Z_test.shape)
print("Первые поля:", preview.get_feature_names_out()[:15])
~~~

## A6. Сохранение и вывод
Заполните текст по результатам A3–A5. «Из … строк исключено … без цели и … повторов. В обучении … объектов, в тесте … . Больше всего пропусков в … . За границами IQR … наблюдений, я …, поскольку …». Проверьте требуемую структуру архива в PDF.

~~~python
import json
from zipfile import ZipFile, ZIP_DEFLATED

meta = dict(target=TARGET, num=num, cat=cat, seed=SEED,
            description=DESCRIPTION if FILE is not None else "Одна строка — квартира. Прогнозируем цену по площади, числу комнат, возрасту дома и району.",
            unit=UNIT if FILE is not None else "тыс. руб.")
with ZipFile("data.zip", "w", ZIP_DEFLATED) as z:
    for name, table in {"train": X_train.assign(**{TARGET: y_train}),
                        "test": X_test.assign(**{TARGET: y_test}),
                        "example": X_test.head(10)}.items():
        z.writestr(name + ".csv", table.to_csv(index=False).encode("utf-8-sig"))
    z.writestr("schema.csv", schema.to_csv().encode("utf-8-sig"))
    z.writestr("settings.json", json.dumps(meta, ensure_ascii=False))
    print(z.namelist())
X_test.head(10).to_csv("example.csv", index=False, encoding="utf-8-sig")
~~~

**Состав data.zip** — train.csv и test.csv содержат признаки и числовую цель до заполнения пропусков и кодирования. example.csv — до десяти строк без ответа для приложения. schema.csv — словарь полей, settings.json — настройки для B. Таблицы записаны в UTF-8 с BOM через запятую. Для сдачи A сохраните копию отчёта, заканчивающуюся этой ячейкой.
