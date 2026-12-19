# Модуль A · Подготовка данных для регрессии

**Шаблон.** Впишите свой номер и переименуйте файл. В отчёте объясните, что означает одна строка, когда нужен прогноз и в каких единицах измеряется цель.

## A1. ЗАМЕНИТЬ · настройки задачи
Для репетиции выполните всё без правок. На экзамене сначала укажите FILE и посмотрите список полей в A2. Вернитесь сюда, заполните остальные параметры и перезапустите A. При чтении Excel используется первый лист.

Настройки данных — A1, основная метрика — B1. В B4 функция add_model обучает модель и пополняет таблицу. Альтернативные способы обработки собраны в [шпаргалке](../01_template/Variants.md).

**Перед стартом** выпишите единицу наблюдения, цель, обязательные исключения и формат сдачи. Для одного файла оставьте дополнительные настройки без изменений. Если данные пришли в нескольких таблицах, сначала посмотрите заголовки и первые строки, затем выберите способ соединения. Никогда не сортируйте по отдельности таблицы без ключа.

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

# Дополнительные параметры. Для стандартного варианта ничего менять не нужно.
Y_FILE = None          # например "answers.csv", если числовая цель отдельно
Y_SEP = ","            # разделитель второй таблицы может отличаться
JOIN_KEY = None        # например "order_id", уникальный ключ строки в обеих таблицах
BY_POSITION = False    # True только при гарантированном соответствии строк по порядку
ID_COL = None          # идентификатор для выгрузки, например "order_id"
GROUP_COL = None       # например "store_id", если нужен прогноз для новых магазинов
EXCLUDE = {}           # например {"status": ["отменён", "черновик"]} по условию
NA_MARKERS = []        # например ["?", "нет данных"], не объявляйте 0 пропуском без причины
~~~

## A2. Загрузка, объединение и первичный осмотр
Встроенный пример — искусственные данные о квартирах. Цена зависит от площади, района и возраста здания. В примере есть пропуски и повторные строки. Интернет не требуется.

Если прочитался один столбец, загляните в заголовок через `print(Path(FILE).open(encoding=ENCODING).readline())`. Укажите точный разделитель в SEP, например табуляцию `"\t"`, вертикальную черту или другой одиночный символ. Для CSV можно предварительно проверить `pd.read_csv(FILE, sep=None, engine="python", nrows=5)`. Сверьте число полей с описанием. Для таблицы без заголовка задайте header=None и names явно.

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
else:
    def read_table(filename, sep, strings):
        opts = dict(decimal=DECIMAL, na_values=NA_MARKERS, dtype={k: str for k in strings if k})
        if Path(filename).suffix.lower() in (".xlsx", ".xlsm"):
            return pd.read_excel(filename, **opts)
        return pd.read_csv(filename, sep=sep, encoding=ENCODING, **opts)

    df = read_table(FILE, SEP, AS_CATEGORY + [JOIN_KEY, ID_COL, GROUP_COL])
    print("Поля первой таблицы:", df.columns.tolist())
    if Y_FILE:
        answers = read_table(Y_FILE, Y_SEP, [JOIN_KEY])
        print("Размеры до соединения:", df.shape, answers.shape)
        assert TARGET in answers and TARGET not in df, "Проверьте имя и источник цели"
        if JOIN_KEY:
            assert JOIN_KEY != TARGET
            for part in (df, answers):
                assert part[JOIN_KEY].notna().all() and part[JOIN_KEY].is_unique, "Нужен уникальный ключ строки"
            assert set(df[JOIN_KEY]) == set(answers[JOIN_KEY]), "Ключи таблиц не совпадают"
            df = df.merge(answers[[JOIN_KEY, TARGET]], on=JOIN_KEY, how="left", validate="one_to_one")
        else:
            assert BY_POSITION and len(df) == len(answers), "Подтвердите порядок и число строк"
            df[TARGET] = answers[TARGET].to_numpy()
    print("Размер после соединения:", df.shape)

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
display(pd.DataFrame({"Пропуски": df.isna().sum(),
                      "Доля, %": (100 * df.isna().mean()).round(2),
                      "Уникальных": df.nunique()}))
~~~

## A3. Цель, повторы и разбиение
Не заполняем отсутствующую цель средним. Убираем строки без известного ответа из обучения. Если прислали отдельный файл для прогнозов, оставьте его для C. Удалите из X идентификаторы и всё, что станет известно только после события.

Ниже строки считаются независимыми. Для будущих дат отсортируйте данные по времени и отделите последнюю часть без перемешивания. Если один объект встречается многократно, делите по группам. В обоих случаях измените и CV в B4.

Сначала объедините признаки и цель, затем исключите указанные в условии объекты. Запишите основание и число строк до и после. Случайное разбиение подходит для независимых строк из одной совокупности. Для новых объектов с несколькими наблюдениями укажите GROUP_COL, тогда одна группа не попадёт одновременно в обучение и тест. Для будущих периодов используйте инструкцию в Variants.md.

~~~python
from sklearn.model_selection import train_test_split

assert TARGET in df and TARGET not in DROP, "Проверьте TARGET, DROP и разделитель"
data = df.replace(r"^\s*$", np.nan, regex=True).copy()
for field, values in EXCLUDE.items():
    remove = data[field].isin(values)
    print(field, "исключено:", int(remove.sum()), "из", len(data))
    data = data.loc[~remove].copy()
print("После фильтров:", data.shape)
data[TARGET] = pd.to_numeric(data[TARGET], errors="raise")
data = data.replace([np.inf, -np.inf], np.nan)
print("Без цели:", data[TARGET].isna().sum())
data = data.dropna(subset=[TARGET])
print("Полных повторов среди размеченных:", data.duplicated().sum())
if REMOVE_DUPLICATES:
    data = data.drop_duplicates()
data = data.reset_index(drop=True)
service = [key for key in (JOIN_KEY, ID_COL, GROUP_COL) if key]
assert TARGET not in service, "Цель не должна быть ключом"
X = data.drop(columns=list(dict.fromkeys([TARGET] + DROP + service)))
y = data[TARGET]
assert X.shape[1] and y.nunique() > 1, "Нужны признаки и непостоянная числовая цель"
print("Итоговые признаки:", X.columns.tolist())
if GROUP_COL:
    from sklearn.model_selection import GroupShuffleSplit
    groups = data[GROUP_COL]
    assert groups.notna().all() and groups.nunique() >= 3, "Проверьте группы и объём данных"
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    i, j = next(split.split(X, y, groups))
    X_train, X_test, y_train, y_test = X.iloc[i], X.iloc[j], y.iloc[i], y.iloc[j]
    assert set(groups.iloc[i]).isdisjoint(groups.iloc[j])
    assert groups.iloc[i].nunique() >= 2, "Для CV нужны хотя бы две группы обучения"
    print("Групп в обучении и тесте:", groups.iloc[i].nunique(), groups.iloc[j].nunique())
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
print("Обучение:", X_train.shape, "Тест:", X_test.shape)
print("Доля тестовых строк:", round(len(X_test) / len(X), 3))
print("Медиана и разброс цели в обучении:", y_train.median(), y_train.std())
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
print("Дополните расшифровку в MEANINGS:", schema.index[schema["Смысл"].eq("")].tolist())
print("Служебные и исключённые поля:", list(dict.fromkeys(service + DROP)))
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

### Ящик с усами · проверяем крайние значения

Гистограмма показывает, где сосредоточено большинство наблюдений. Ящик с усами помогает увидеть медиану, разброс и необычные значения. Строим графики только на обучающей выборке, для каждого поля используем свою шкалу.

**Как читать слева направо.** Края ящика — первый и третий квартили. Между ними лежит центральная половина распределения. Черта внутри — медиана. Усы доходят до крайних наблюдений в пределах от Q1 − 1,5 × IQR до Q3 + 1,5 × IQR. Отдельные точки за усами — кандидаты на проверку. Несколько точек могут совпасть, поэтому точное число строк берём из расчёта IQR.

~~~python
for field in num + [TARGET]:
    plt.figure(figsize=(9, 2.2))
    sns.boxplot(data=train, x=field, whis=1.5, color="skyblue")
    plt.title(f"{field} · за границами IQR: {outside[field].sum()}")
    plt.tight_layout()
    plt.show()
~~~

**Вывод для учебного запуска.** Ни по одному из числовых полей и цели правило IQR не выделило крайних наблюдений. Это не исключает ошибок ввода. Для своих данных укажите поле, число строк за границами и причину решения сохранить, исправить или удалить их.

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
processed = pd.DataFrame.sparse.from_spmatrix(Z_train, columns=preview.get_feature_names_out()) if hasattr(Z_train, "tocsr") else pd.DataFrame(Z_train, columns=preview.get_feature_names_out())
print("Пропусков после обработки:", int(processed.isna().sum().sum()))
display(processed.head())
~~~

## A6. Сохранение и вывод
Заполните текст по результатам A3–A5. «Из … строк исключено … без цели и … повторов. В обучении … объектов, в тесте … . Больше всего пропусков в … . За границами IQR … наблюдений, я …, поскольку …». Проверьте требуемую структуру архива в PDF.

Сохраните рабочий архив для B. Копия для сдачи A содержит CSV, включая преобразованные матрицы с целью и перечень полей. После кодирования не теряем соответствие строк и ответов. Для очень широкого OneHot учитывайте объём CSV. Если нужен другой состав, измените только список файлов для сдачи. Заполните смысл, единицы и причину исключения служебных полей в отчёте.

~~~python
import json
from zipfile import ZipFile, ZIP_DEFLATED

from pathlib import Path
example = X_test.head(10).copy()
if ID_COL:
    example.insert(0, ID_COL, data.loc[example.index, ID_COL])
meta = dict(target=TARGET, id_col=ID_COL, group_col=GROUP_COL, num=num, cat=cat, seed=SEED,
            description=DESCRIPTION if FILE is not None else "Одна строка — квартира. Прогнозируем цену по площади, числу комнат, возрасту дома и району.",
            unit=UNIT if FILE is not None else "тыс. руб.")
with ZipFile("data.zip", "w", ZIP_DEFLATED) as z:
    for name, table in {"train": X_train.assign(**{TARGET: y_train}),
                        "test": X_test.assign(**{TARGET: y_test}),
                        "example": example}.items():
        z.writestr(name + ".csv", table.to_csv(index=False).encode("utf-8-sig"))
    z.writestr("schema.csv", schema.to_csv().encode("utf-8-sig"))
    z.writestr("settings.json", json.dumps(meta, ensure_ascii=False))
    if GROUP_COL:
        z.writestr("groups.csv", groups.loc[X_train.index].to_csv(index=False).encode("utf-8-sig"))
    print(z.namelist())
example.to_csv("example.csv", index=False, encoding="utf-8-sig")
# Отдельные папки исключают перезапись результатов соседнего модуля
Path("A").mkdir(exist_ok=True)
with ZipFile("A/data.zip", "w", ZIP_DEFLATED) as z:
    for name, matrix, target in [("train", Z_train, y_train), ("test", Z_test, y_test)]:
        fields = preview.get_feature_names_out()
        frame = (pd.DataFrame.sparse.from_spmatrix(matrix, columns=fields)
                 if hasattr(matrix, "tocsr") else pd.DataFrame(matrix, columns=fields))
        frame[TARGET] = target.to_numpy()
        z.writestr(name + ".csv", frame.to_csv(index=False).encode("utf-8-sig"))
    z.writestr("schema.csv", schema.to_csv().encode("utf-8-sig"))
    print("Сдача A:", z.namelist())
~~~

**Состав архива A/data.zip.** train.csv и test.csv — таблицы после заполнения пропусков, масштабирования и кодирования, последним столбцом идёт числовая цель. schema.csv — расшифровка исходных признаков и цели, типов и обработки. Префикс num__ обозначает число, cat__ — индикатор категории. Формат CSV, разделитель запятая, UTF-8 с BOM.

**Рабочая копия рядом с ноутбуком** содержит разбиения до подгонки преобразований, пример для приложения, словарь, настройки и при необходимости группы. В B читаем именно её для корректной кросс-валидации. Сохраните копию отчёта до этой ячейки включительно.
