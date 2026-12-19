# Если попалось другое задание

Откройте [шаблон](Шаблон.ipynb) и найдите номер ячейки. Каждый вариант ниже решает отдельную задачу. Не вставляйте все блоки подряд. В пояснениях к отчёту укажите наблюдение, решение и проверку результата.

[Ввод](#input) · [Пропуски](#missing) · [Выбросы](#outliers) · [Категории](#cats) · [Модели](#models) · [Время и группы](#split) · [Ошибки](#errors)

<a id="input"></a>
## A1–A3. Данные не читаются или лежат в нескольких файлах

- Один столбец вместо всей таблицы — проверьте SEP. Для «12,5» нужны DECIMAL = "," и обычно SEP = ";".
- Коды 001, 010 задайте в AS_CATEGORY до чтения. Уберите уникальный ID через DROP. Если код нужен для соединения, уберите его после merge.
- Если дана размеченная train.csv и отдельная test.csv без ответа, A и B выполняйте на train.csv. Файл без ответов загрузите в C. Не добавляйте его в локальную оценку качества.

~~~python
# A2. Ровно одна строка справочника на код
ref = pd.read_excel("districts.xlsx", dtype={"district_id": str})
assert ref.district_id.notna().all() and ref.district_id.is_unique
n = len(df)
df = df.merge(ref, on="district_id", how="left", validate="many_to_one", indicator=True)
print(df.pop("_merge").value_counts())
assert len(df) == n
~~~

Для таблиц с одинаковым набором полей используйте pd.concat. Если несколько строк справа относятся к одному объекту, сначала агрегируйте их. Учитывайте только события, известные до момента прогноза.

~~~python
# A2. Убираем пробелы в цене и явно находим строки, которые не распознаны
s = df[TARGET].astype("string").str.replace(r"\s+", "", regex=True).str.replace(",", ".", regex=False)
parsed = pd.to_numeric(s, errors="coerce")
display(df.loc[parsed.isna() & df[TARGET].notna()].head())
# После проверки. Строки без известной цели исключаются в A3.
df[TARGET] = parsed
~~~

**Дубликаты.** Полные повторы записей проверяйте до удаления ID. Если два разных дома имеют одинаковые параметры, сохраните оба. При нескольких измерениях одного объекта используйте группы. Не усредняйте разные значения цели без предметного основания.

<a id="missing"></a>
## A4–A5. Пропуски и масштабирование

Если меняете стандартную обработку для всех моделей, повторите замену в make_prep в A5 и B4. Эксперимент для одной модели можно провести через processor в B4.2. После выбора весь конвейер сохранится в B6.

| Ситуация | Вариант | Что проверить |
|---|---|---|
| Нет ответа y | Исключить из обучения | Сохранить строки отдельно для прогноза |
| Числа без заметной асимметрии | SimpleImputer(strategy="mean") | Чувствительность к крупным значениям |
| Длинный хвост | SimpleImputer(strategy="median") | Сравнить MAE с заполнением средним |
| Сам пропуск информативен | SimpleImputer(strategy="median", add_indicator=True) | Изменилась ли ошибка на CV |
| Пропуск категории имеет смысл | SimpleImputer(strategy="constant", fill_value="Нет данных") | Не совпадает ли метка с существующим значением |
| Столбец целиком пуст на обучении | Добавить в DROP, перезапустить A | Не удалять по одному проценту без обоснования |
| Разные масштабы и крайние значения | RobustScaler() | Центрирует по медиане, масштабирует по IQR. Выбросы остаются |
| Нужен диапазон 0–1 | MinMaxScaler(clip=True) | На обучении границы определяются минимумом и максимумом |

<a id="outliers"></a>
## A4 и B4. Что делать с выбросами

**1. Оставить.** Сначала посмотрите исходные строки. В Housing на обучении у 58 из 436 домов хотя бы один числовой признак выходит за IQR. Удаление их всех исключит 13,3% данных. Вариант с робастным масштабированием можно проверить отдельно.

~~~python
# После A4
display(train.loc[outside[num].any(axis=1)].head(10))
display(train.nlargest(5, TARGET))
~~~

**2. Исправить невозможное значение.** Если по описанию площадь строго положительна, перед A3 выполните `df.loc[df["area"] <= 0, "area"] = np.nan`. После числового преобразования в app.py повторите то же для inputs. Правила из документации можно применять заранее. Статистические пороги вычисляйте только на обучающей части.

**3. Удалить из обучения или ограничить значения.** Ниже сравнение трёх вариантов по MAE для непрерывного поля. Вставьте после B4.1 с заменой feature. В каждом сгибе считаем границы заново. Сохраняем все проверочные строки. При удалении фильтруем X и y одним индексом. При ограничении используем те же границы на проверке.

~~~python
from sklearn.metrics import mean_absolute_error
feature = "area"
experiments = []
for fit, val in (cv if isinstance(cv, list) else cv.split(X_train, y_train)):
    left, right = X_train.iloc[fit], X_train.iloc[val]
    target = y_train.iloc[fit]
    q1, q3 = left[feature].quantile([.25, .75])
    lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    keep = left[feature].isna() | left[feature].between(lo, hi)
    for mode in ["оставить", "удалить", "ограничить"]:
        a, b, y = left.copy(), right.copy(), target.copy()
        if mode == "удалить":
            a, y = a.loc[keep], y.loc[keep]
        elif mode == "ограничить":
            for frame in (a, b):
                frame[feature] = frame[feature].clip(lo, hi)
        model = make_pipeline(clone(prep), Ridge(alpha=10, solver="lsqr"))
        model.fit(a, y)
        experiments.append({"Способ": mode, "Строк": len(a),
                            "MAE": mean_absolute_error(y_train.iloc[val], model.predict(b))})
display(pd.DataFrame(experiments).groupby("Способ").mean())
~~~

Это самостоятельный эксперимент. Он не меняет победителя в leaderboard. Если выбрали удаление для финального Ridge, после B4.3 обучите его заново на очищенном train. Если выбрали ограничение, границы нужны и в C. Ниже пример встраивания в конвейер средствами pandas и sklearn без внешнего класса. Используйте его перед B6 только после решения по CV. Перестановочную важность B5 для этого эксперимента считайте на отдельном сгибе с его собственными границами.

~~~python
# Выберите один режим. Пересчитываем пороги на всём train
from sklearn.preprocessing import FunctionTransformer
mode = "ограничить"
q1, q3 = X_train[feature].quantile([.25, .75])
lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
a, y = X_train.copy(), y_train.copy()
steps = []
if mode == "удалить":
    keep = a[feature].isna() | a[feature].between(lo, hi)
    a, y = a.loc[keep], y.loc[keep]
elif mode == "ограничить":
    # Ограничиваем только выбранное числовое поле через ColumnTransformer
    clip = FunctionTransformer(np.clip, kw_args={"a_min": lo, "a_max": hi},
                               feature_names_out="one-to-one")
    limiter = ColumnTransformer([("limit", clip, [feature])], remainder="passthrough",
                                verbose_feature_names_out=False).set_output(transform="pandas")
    steps.append(limiter)
winner = "Ridge • " + mode
best = make_pipeline(*steps, clone(prep), Ridge(alpha=10, solver="lsqr")).fit(a, y)
# При удалении в B6 замените rows=len(X_train) на rows=len(a)
~~~

<a id="cats"></a>
## B4.2. Категории и альтернативная предобработка

**Номинальные поля.** У районов нет порядка. Оставьте OneHotEncoder. При большом числе редких значений попробуйте min_frequency. Для бинарных yes/no можно убрать один индикатор через drop="if_binary". Не кодируйте названия районов произвольными числами 1, 2, 3.

~~~python
from sklearn.preprocessing import RobustScaler
alt = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              RobustScaler()), num),
    ("groups", make_pipeline(SimpleImputer(strategy="constant", fill_value="Нет данных"),
                             OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                           drop="if_binary")), cat)
])
display(add_model("Ridge • редкие категории", ridge, {"alpha": [1, 10]}, processor=alt))
~~~

**Порядковая шкала.** Применяйте только при содержательном порядке. Например, степень меблировки в Housing. У линейной модели код 0–1–2 дополнительно предполагает равные шаги. Сравните с OneHot. В A1 добавьте поле в AS_CATEGORY, если оно числовое.

~~~python
from sklearn.preprocessing import OrdinalEncoder
ordered = "furnishingstatus"
levels = ["unfurnished", "semi-furnished", "furnished"]
other = [c for c in cat if c != ordered]
ordinal_prep = ColumnTransformer([
    ("order", make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OrdinalEncoder(categories=[levels], handle_unknown="use_encoded_value",
                                           unknown_value=-1)), [ordered]),
    ("rest", make_prep(num, other), num + other)
])
display(add_model("Ridge • порядок", ridge, {"alpha": [1, 10]}, processor=ordinal_prep))
~~~

<a id="models"></a>
## B4.2. Как добавить свою модель в таблицу

~~~python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import ExtraTreesRegressor
display(add_model("Линейная", LinearRegression(), select=False))
display(add_model("Extra Trees", ExtraTreesRegressor(random_state=SEED, n_estimators=80),
                  {"min_samples_leaf": [1, 3], "max_depth": [6, None]}))
~~~

**Цель с длинным правым хвостом.** Для неотрицательных цен попробуйте логарифм. Обёртка вернёт прогнозы в исходные единицы до подсчёта ошибок. Убедитесь, что редкие дорогие дома не стали прогнозироваться хуже.

~~~python
from sklearn.compose import TransformedTargetRegressor
assert y_train.min() >= 0
log_model = TransformedTargetRegressor(regressor=Ridge(solver="lsqr"),
                                       func=np.log1p, inverse_func=np.expm1)
display(add_model("Ridge • log", log_model, {"regressor__alpha": [1, 10, 100]}))
~~~

**Отдельная функция для уже обученных моделей.** Если в задании требуется ручное сравнение без поиска, отделите validation от train. Не подбирайте модель на финальном тесте. Не смешивайте эту таблицу с результатами CV.

~~~python
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
Xa, Xv, ya, yv = train_test_split(X_train, y_train, test_size=.2, random_state=SEED)
manual = {}
def record(name, actual, predicted):
    mse = mean_squared_error(actual, predicted)
    manual[name] = {"MAE": mean_absolute_error(actual, predicted),
                    "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(actual, predicted)}
    return pd.DataFrame(manual).T.sort_values("MAE")

for name, reg in [("Ridge", ridge), ("Лес", forest), ("Дерево", tree)]:
    fitted = make_pipeline(clone(prep), clone(reg)).fit(Xa, ya)
    record(name, yv, fitted.predict(Xv))
display(pd.DataFrame(manual).T.sort_values("MAE"))
~~~

После новых вызовов add_model повторите B4.3, B5 и единственную итоговую оценку в B6. При смене метрики заново выполните B начиная с B1. Варианты из manual надо отдельно переобучить на всём train.

<a id="split"></a>
## A3 и B4. Если есть даты или повторные объекты

**Прогноз будущего.** В A2 преобразуйте дату через pd.to_datetime, отсортируйте df по времени и добавьте исходную дату в DROP. В A3 поставьте shuffle=False в train_test_split. В B4.1 используйте `from sklearn.model_selection import TimeSeriesSplit` и `cv = TimeSeriesSplit(n_splits=3)`. При перекрывающихся горизонтах задайте gap. Не используйте случайную проверку из раздела manual.

**Несколько строк на клиента.** В A1 задайте GROUP_COL. Шаблон сам исключит поле из X, разделит по группам, сохранит их для B и применит GroupKFold. ID_COL задаёт поле выгрузки и может совпадать с GROUP_COL. JOIN_KEY нужен для уникальной строки, он не должен повторяться. Проверьте непересечение групп и объясните, почему обычное перемешивание завысило бы качество.

**Готовое разбиение.** Если оба набора содержат целевую величину, добавьте столбец принадлежности в DROP и замените случайный блок A3 следующим. Если тест без цели, используйте его только как вход C. Не подставляйте вымышленные ответы для метрик.

~~~python
part = data["part"]  # в A1 добавьте "part" в DROP
assert set(part) == {"train", "test"}
tr = part.eq("train")
X_train, X_test = X.loc[tr], X.loc[~tr]
y_train, y_test = y.loc[tr], y.loc[~tr]
~~~

**Отдельная таблица ответов.** В A1 укажите Y_FILE и Y_SEP. Если есть уникальный ключ строки, задайте JOIN_KEY и проверьте тип в обеих таблицах. Без ключа используйте BY_POSITION только при подтверждённом общем порядке. Совпадения числа строк недостаточно. Применяйте EXCLUDE, сортировку и удаление дублей только после присоединения цели.

**Много записей на один ID.** Для прогноза средней величины по объекту после C можно использовать следующий вариант. Для суммы применяйте sum только для непересекающихся слагаемых. Если нужен один прогноз на строку, агрегирование не требуется.

~~~python
assert id_col and output[id_col].notna().all()
summary = output.groupby(id_col, as_index=False, sort=False)[prediction_name].mean()
assert len(summary) == output[id_col].nunique()
summary.to_csv("by_object.csv", index=False, encoding="utf-8-sig")
~~~

<a id="errors"></a>
## Быстрая диагностика

| Что случилось | Как поступить |
|---|---|
| Ошибка KeyError | Выведите df.columns.tolist(), проверьте пробелы, SEP и регистр |
| Столбец чисел стал текстом | Проверьте разделитель дробной части и единицы в ячейках |
| Единственный числовой признак | Не строить корреляцию признака с собой. Для двух категорий использовать V Крамера, для числа и категории — сравнение распределений по группам |
| Нет числовых признаков в X | Использовать категориальный блок B2. Парные графики непрерывных признаков и числовые линии уровня неприменимы, укажите причину |
| После отбора осталось 0 полей | Уберите константы, проверьте заполненность на каждом сгибе и вызовите add_model с select=False |
| Долго обучается | Сократите сетку, число деревьев и выборку для pairplot. Оставьте три семейства моделей |
| Нули в цели | Не интерпретировать MAPE. Сравнить MAE и RMSE |
| R² ниже нуля | Модель уступает среднему проверочной цели по квадрату ошибки. Проверьте сдвиг данных, разбиение и признаки |
| Изменили A, а приложение выдаёт старый результат | Обновите data.zip, заново выполните B и проверьте путь к model.joblib |
