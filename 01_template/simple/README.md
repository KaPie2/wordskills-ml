# Простой шаблон регрессии

[Открыть ноутбук](Простой_шаблон.ipynb) · [Признаки](features.csv) · [Цены](target.csv) · [Другие способы обработки](../Variants.md)

**С чего начать.** Запусти ноутбук в этой папке. Оба CSV получены из [Housing](../../03_housing/Housing.csv). В них добавлен общий ID. В A2 есть три варианта загрузки. Выбери один. Для поиска по странице нажми Ctrl+F и введи номер шага.

| Что нужно | Куда перейти |
|---|---|
| Объединить два файла и понять assert | [A2](#files) |
| Проверить пропуски, дубли и выбросы | [A3–A7](#clean) |
| Заполнить пропуски и закодировать категории | [A8](#prepare) |
| Построить графики и оценить связи | [B1–B3](#links) |
| Собрать метрики в таблицу | [B4](#record) |
| По одной обучить и сравнить модели | [B5–B6](#fit) |
| Сохранить результат | [B9](#save) |
| Проверить приложение | [C](#app) |

Для своих данных проверь названия в A2, A4, A6, A7, B2 и описание в B9. Пример рассчитан на независимые строки, два и более числовых признака и хотя бы одну категорию. Для времени и групп используй [расширенный шаблон](../Шаблон.ipynb). В простом примере CV использует три последовательных сгиба уже перемешанного обучения, поэтому результаты могут немного отличаться от большого решения.

# Регрессия с нуля · простой шаблон

Открой ноутбук в его папке и выполни ячейки сверху вниз. Для тренировки рядом лежат две части [Housing](../../03_housing/Housing.csv). Порядок строк в них одинаковый, а для тренировки добавлен номер дома. На экзамене меняй строки с пометкой **ЗАМЕНИ**. Примеры выводов относятся только к Housing.

**Как читать шаблон.** Ячейки с кодом запускай по порядку. Варианты в тексте нужны на замену конкретному шагу. Их не нужно запускать все подряд.

# A · Готовим данные
## A1. Подключаем библиотеки

~~~python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
~~~

<a id="files"></a>

## A2. Читаем признаки и цену из разных файлов

**ЗАМЕНИ** имя цели и пути. Если весь заголовок оказался в одном столбце, проверь разделитель. Например, для точки с запятой укажи sep=";".

~~~python
target = "price"
~~~

~~~python
df = pd.read_csv("features.csv")
df.head()
~~~

~~~python
answers = pd.read_csv("target.csv")
answers.head()
~~~

В таблице признаков 12 характеристик и ID. В таблице ответов — ID и цена. Сравним размеры.

~~~python
print(df.shape)
print(answers.shape)
~~~

### Зачем нужен assert?

Это проверка предположения. Когда условие верно, Python молча идёт дальше. Если оно ложно, ячейка останавливается с ошибкой AssertionError и твоим сообщением. Строки не удаляются и не исправляются.

Например, при 545 домах и 544 ответах нельзя просто склеить строки. Но даже если строк поровну, ответы могут идти в другом порядке.

~~~python
assert len(df) == len(answers), "Число домов и цен не совпадает"
~~~

### Основной вариант. Есть общий ID

Проверим, что идентификаторы заполнены и для каждого дома есть ответ. merge соединяет по значению ID, даже если строки перемешаны. validate проверяет, что каждый ID встречается по одному разу с обеих сторон.

~~~python
assert df["id"].notna().all() and answers["id"].notna().all(), "Есть пустые ID"
assert set(df["id"]) == set(answers["id"]), "Наборы ID различаются"
~~~

~~~python
df = df.merge(answers, on="id", how="left", validate="one_to_one")
df.head()
~~~

**Вариант 2. Два файла без ID.** Вместо проверок ID и merge вставь этот код после чтения. Используй его, только если в задании подтверждён одинаковый порядок. До объединения не сортируй и не удаляй отдельные строки.

~~~python
assert len(df) == len(answers), "Разное число строк"
df[target] = answers[target].to_numpy()
~~~

**Вариант 3. Всё в одном файле.** Вместо чтения двух файлов и объединения оставь только target и одну строку чтения.

~~~python
target = "price"
df = pd.read_csv("train.csv")  # или pd.read_excel("train.xlsx")
~~~

**Пример вывода.** Получена общая таблица из 545 домов. Я сопоставила признаки и цены по уникальному ID. После соединения число строк сохранилось.

<a id="clean"></a>

## A3. Смотрим, что внутри таблицы

~~~python
df.info()
~~~

~~~python
df.describe(include="all").T
~~~

~~~python
df.isna().sum()
~~~

~~~python
df.duplicated().sum()
~~~

**Пример вывода.** В исходной таблице нет пропусков. Уникальный ID может скрыть повторы содержимого, поэтому дополнительно проверю строки без него.

## A4. Чистим данные

**ЗАМЕНИ** список исключаемых полей. Если ID нет, укажи drop_cols = []. Убери также признаки, которые становятся известны после события. Если по условию надо исключить определённые записи, сделай это до разделения X и y. Например, для заказов можно использовать `df = df[df["status"] != "отменён"].copy()`.

~~~python
drop_cols = ["id"]
~~~

~~~python
df = df.dropna(subset=[target])
~~~

~~~python
df.drop(columns=drop_cols).duplicated().sum()
~~~

Удаляй строки только при подтверждённом техническом повторе. Если у разных домов совпали характеристики, оставь оба. При необходимости используй `df = df.drop_duplicates()` для полных копий.

**Пример вывода.** Полных повторов не обнаружено. ID нужен для сопоставления, но его порядковый номер не описывает дом. В этой таблице дома отсортированы по цене, поэтому номер особенно опасен для модели.

## A5. Отделяем ответ и делим выборку

X — то, что известно до прогноза. y — число, которое хотим предсказать.

~~~python
X = df.drop(columns=drop_cols + [target])
y = df[target]
~~~

~~~python
from sklearn.model_selection import train_test_split
~~~

~~~python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
~~~

~~~python
print("Обучение", X_train.shape)
print("Тест", X_test.shape)
~~~

**Пример вывода.** Для обучения оставила 436 домов, для теста 109. Строки упорядочены по цене, поэтому перемешала их. Считаю дома независимыми. Для прогноза будущего выбирай разбиение по времени, для повторных измерений одного объекта — по группам. [Альтернативы](../Variants.md#split).

## A6. Разбираем признаки

~~~python
num = X_train.select_dtypes(include="number").columns.tolist()
cat = X_train.columns.drop(num).tolist()
print("Числа", num)
print("Категории", cat)
~~~

**ЗАМЕНИ** словарь по своему описанию. Если район записан числовым кодом, до A5 можно перевести его в текст через `df["district"] = df["district"].astype("string")`. Следи за сохранением пропусков и за типами при загрузке новых данных.

~~~python
meaning = {
    "area": "Площадь", "bedrooms": "Спальни", "bathrooms": "Ванные комнаты",
    "stories": "Этажи", "parking": "Парковочные места", "mainroad": "Выход на дорогу",
    "guestroom": "Гостевая комната", "basement": "Подвал", "hotwaterheating": "Водяное отопление",
    "airconditioning": "Кондиционер", "prefarea": "Предпочтительный район",
    "furnishingstatus": "Меблировка", "price": "Цена, денежные единицы"
}
~~~

~~~python
train = X_train.copy()
train[target] = y_train
~~~

~~~python
schema = pd.DataFrame(index=train.columns)
schema["Описание"] = pd.Series(meaning)
schema["Тип"] = train.dtypes.astype(str)
schema["Пропуски"] = train.isna().sum()
schema["Уникальных"] = train.nunique()
schema
~~~

~~~python
train.describe(include="all").T
~~~

~~~python
train.hist(figsize=(11, 6), bins=20)
plt.tight_layout()
plt.show()
~~~

**Пример вывода.** В X пять числовых и семь категориальных полей. У цены длинный правый хвост. Проверю крупные значения отдельно.

## A7. Ищем выбросы

**ЗАМЕНИ** area на непрерывный признак. IQR — расстояние от первого квартиля до третьего. Сначала найдём подозрительные строки.

~~~python
feature = "area"
q1 = X_train[feature].quantile(0.25)
q3 = X_train[feature].quantile(0.75)
iqr = q3 - q1
~~~

~~~python
low = q1 - 1.5 * iqr
high = q3 + 1.5 * iqr
outliers = (X_train[feature] < low) | (X_train[feature] > high)
print("За границами", outliers.sum())
~~~

~~~python
X_train.loc[outliers].head()
~~~

### Ящик с усами · проверяем крайние значения

Гистограмма показывает, где сосредоточено большинство наблюдений. Ящик с усами помогает увидеть медиану, разброс и необычные значения. Строим графики только на обучающей выборке, для каждого поля используем свою шкалу.

**Как читать слева направо.** Края ящика — первый и третий квартили. Между ними лежит центральная половина распределения. Черта внутри — медиана. Усы доходят до крайних наблюдений в пределах от Q1 − 1,5 × IQR до Q3 + 1,5 × IQR. Отдельные точки за усами — кандидаты на проверку. Несколько точек могут совпасть, поэтому точное число строк берём из расчёта IQR.

~~~python
plt.figure(figsize=(9, 2.5))
sns.boxplot(data=X_train, x=feature, color="skyblue", whis=1.5)
plt.axvline(low, color="darkred", linestyle="--", label="Границы IQR")
plt.axvline(high, color="darkred", linestyle="--")
plt.title("Проверка признака " + feature)
plt.legend()
plt.tight_layout()
plt.show()
~~~

Пунктир показывает расчётные границы. Усы могут закончиться раньше, поскольку в самих границах может не быть наблюдений. Для другого признака замени feature и пересчитай квартильные границы.

**Отдельно посмотрим на цену.** Здесь ищем необычные значения ответа. Удалять дорогие дома только из-за цены рискованно — модель потеряет примеры, на которых должна научиться их оценивать.

~~~python
plt.figure(figsize=(9, 2.3))
sns.boxplot(data=train, x=target, color="lightgreen", whis=1.5)
plt.title("Распределение целевой переменной")
plt.tight_layout()
plt.show()
~~~

**Как объяснить график цены.** Справа за верхним усом видны дорогие дома. Проверю, не перепутаны ли единицы и нет ли ошибок ввода. Если цена достоверна, оставлю наблюдение.

**Пример вывода.** За границами IQR оказалось 11 домов. Большая площадь возможна, поэтому оставляю эти строки.

**Если в условии требуется удалить ошибочные записи**, применяй одно и то же условие к признакам и ответам. Например, для невозможной площади после разбиения:

~~~python
bad = X_train[feature] <= 0
X_train = X_train.loc[~bad].copy()
y_train = y_train.loc[~bad].copy()
~~~

Не удаляй неудобные наблюдения из теста ради улучшения оценки. [Как сравнить удаление, ограничение и сохранение](../Variants.md#outliers).

<a id="prepare"></a>

## A8. Готовим числа и категории

Эту часть достаточно понять один раз. Чтобы при проверке и в приложении применялись те же преобразования, объединим шаги в конвейер. В нём нет собственных функций.

~~~python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
~~~

Числа. Пустое значение заменяем медианой. Масштабирование нужно для Ridge. Для симметричных распределений вместо median можно попробовать mean.

~~~python
numbers = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)
~~~

Категории. Заполняем модой и создаём индикаторы. Неизвестные значения не вызовут ошибку. Для отдельной категории пропуска можно заменить первый шаг на `SimpleImputer(strategy="constant", fill_value="Нет данных")`.

~~~python
categories = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)
~~~

Указываем, какие столбцы направить в каждую ветку.

~~~python
prep = ColumnTransformer([
    ("numbers", numbers, num),
    ("categories", categories, cat)
])
~~~

Проверяем результат. В B передадим в модели исходный X_train. Каждый раз при проверке модель сама заново обучит преобразования на нужных строках.

~~~python
train_ready = prep.fit_transform(X_train)
test_ready = prep.transform(X_test)
print(train_ready.shape, test_ready.shape)
~~~

**Пример вывода.** Пропусков в Housing нет. Заполнение предусмотрено для новых таблиц. После кодирования получилось 20 столбцов признаков. В тесте сохранён тот же порядок полей.

## A9. Сохраняем результат

Сохраним три CSV рядом с ноутбуком. ZIP создадим вручную через проводник. Для B оставляем в памяти исходные X_train и X_test. Если ядро перезапустилось, выполни A ещё раз.

### 1. Возвращаем названия столбцов

После кодирования у одного признака может появиться несколько столбцов. Получим их названия из prep.

~~~python
columns = prep.get_feature_names_out()
print(columns)
~~~

В Housing сразу переходи к созданию таблиц. Если после кодирования получилась разреженная матрица, перед следующей ячейкой выполни этот блок. Для обычных массивов он не нужен. Если категорий очень много, сначала проверь размер матрицы — плотная копия может занять много памяти.

~~~python
train_ready = train_ready.toarray()
test_ready = test_ready.toarray()
~~~

~~~python
train_final = pd.DataFrame(train_ready, columns=columns)
~~~

~~~python
test_final = pd.DataFrame(test_ready, columns=columns)
~~~

### 2. Возвращаем целевую переменную

После разделения y_train и y_test сохранили исходные индексы, а новые таблицы нумеруются с нуля. Через to_numpy() добавляем цены в текущем порядке строк. Между этими шагами ничего не сортируем.

~~~python
train_final[target] = y_train.to_numpy()
test_final[target] = y_test.to_numpy()
~~~

### 3. Проверяем результат

~~~python
display(train_final.head())
display(test_final.head())
~~~

~~~python
print("Обучение", train_final.shape)
print("Тест", test_final.shape)
~~~

~~~python
print("Пропусков в обучении", train_final.isna().sum().sum())
print("Пропусков в тесте", test_final.isna().sum().sum())
~~~

Для Housing ожидаем 436 и 109 строк, по 21 столбцу с учётом цены и ноль пропусков. Если видишь пропуски в цене, проверь шаг 2.

### 4. Сохраняем CSV

В таблицах с домами номера строк не нужны, поэтому ставим index=False. В schema оставляем индекс, потому что в нём названия полей.

~~~python
train_final.to_csv("train.csv", index=False)
test_final.to_csv("test.csv", index=False)
~~~

~~~python
schema.to_csv("schema.csv", encoding="utf-8-sig")
~~~

### 5. Создаём архив вручную

В проводнике выдели только train.csv, test.csv и schema.csv. Нажми правой кнопкой мыши и выбери сжатие в ZIP. Назови архив data.zip, открой его и проверь три файла внутри. Исходные features.csv и target.csv в архив не добавляй.

Перед сдачей A сохрани копию отчёта, закончив её следующей ячейкой. Подставь свои числа и фактический состав архива.

**Результаты модуля A**

После предобработки получила 20 входных признаков и числовую цель. В обучающей выборке 436 домов, в тестовой — 109. Пропущенных значений в подготовленных таблицах нет.

В архиве data.zip три файла:

- train.csv — обработанная обучающая выборка с ценой.
- test.csv — обработанная тестовая выборка с ценой.
- schema.csv — описания исходных полей, их типы, число пропусков и уникальных значений.

# B · Исследуем связи и сравниваем модели

<a id="links"></a>

## B1. Связи между признаками X–X

Смотрим только на числовые признаки обучения. Пирсон показывает линейную связь, Спирмен сравнивает ранги, Кендалл — согласованность порядка пар.

~~~python
X_num = X_train[num]
~~~

~~~python
sns.heatmap(X_num.corr(method="pearson"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
plt.title("Пирсон")
plt.show()
~~~

~~~python
sns.heatmap(X_num.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
plt.title("Спирмен")
plt.show()
~~~

~~~python
sns.heatmap(X_num.corr(method="kendall"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
plt.title("Кендалл")
plt.show()
~~~

**Пример вывода.** Число спален и этажность связаны положительно. У Пирсона коэффициент около 0,41, у Спирмена 0,50, у Кендалла 0,45. Эти поля не дублируют друг друга.

## B2. Графики X–X и X–Y

### 1. X–X · как признаки связаны между собой?

В pairplot входят только числовые признаки обучения. На диагонали показано распределение каждого поля. Ниже диагонали каждая точка обозначает один объект. Посмотри, растёт ли один признак вместе с другим. Если числовых полей меньше двух, пропусти парные графики и линии уровня.

~~~python
sns.pairplot(X_num, diag_kind="hist", corner=True)
plt.show()
~~~

**Пример вывода X–X.** У домов с большим числом спален чаще встречается несколько этажей. Связь положительная, но по числу спален нельзя однозначно определить этажность.

**Линии уровня плотности.** Смотрим, какие сочетания двух признаков встречаются чаще. У дискретных признаков контуры сглажены, поэтому сверяй их с точками на парном графике.

~~~python
sns.kdeplot(data=X_train, x=num[0], y=num[1], levels=7)
plt.title("Линии уровня плотности")
plt.show()
~~~

### 2. X–Y · как числовой признак связан с целью?

По горизонтали — площадь, по вертикали — цена. Каждая точка соответствует одному дому. Сначала посмотри на общее направление облака точек, затем сравни цены при близкой площади. **ЗАМЕНИ** area на свой числовой признак. Имя цели уже записано в target.

~~~python
sns.scatterplot(data=train, x="area", y=target, alpha=0.6)
plt.title("Связь площади и цены")
plt.show()
~~~

**Пример вывода X–Y.** С увеличением площади цена обычно растёт. При близкой площади цены различаются. Сохраняю площадь для обучения и проверю, улучшают ли прогноз остальные характеристики.

### 3. X–Y · как цель различается между группами?

Сравниваем медианы и разброс целевой величины в группах. **ЗАМЕНИ** название категории. Если категорий нет, можно построить один ящик через `sns.boxplot(y=y_train)`.

~~~python
group = "furnishingstatus"
sns.boxplot(data=train, x=group, y=target)
plt.show()
~~~

~~~python
train.groupby(group)[target].median()
~~~

**Пример вывода.** Медианная цена меблированных домов — 4,83 млн, без мебели — 3,43 млн. Группы могут отличаться и по площади, поэтому нельзя приписать всю разницу мебели.

<a id="b3"></a>

## B3. Связь с целью и отбор признаков

Сначала проверим связь с числовым ответом двумя способами. Затем сравним рейтинги. Только в конце проверим, есть ли постоянные столбцы. Все расчёты выполняем на обучающей выборке.

~~~python
from sklearn.feature_selection import f_regression, VarianceThreshold
from sklearn.ensemble import RandomForestRegressor
~~~

~~~python
columns = prep.get_feature_names_out()
~~~

### B3.1. F-тест · какие поля линейно связаны с ответом?

Проверяем каждый столбец отдельно. При одинаковом числе строк выше F означает более выраженную линейную связь. Знак связи смотри на диаграмме рассеяния. Малое p-value даёт основания сомневаться в отсутствии линейной связи, но не измеряет размер эффекта.

~~~python
F, p = f_regression(train_ready, y_train)
~~~

~~~python
f_results = pd.DataFrame({
    "Признак": columns,
    "F-статистика": F,
    "p-value": p
})
f_results = f_results.sort_values("F-статистика", ascending=False)
f_results
~~~

~~~python
plt.figure(figsize=(9, 5))
sns.barplot(data=f_results.head(10), x="F-статистика", y="Признак", color="skyblue")
plt.title("Линейная связь с целью")
plt.tight_layout()
plt.show()
~~~

**Пример вывода.** Площадь и число ванных получили наиболее высокие значения F. Учитываю оба поля при обучении. Слабая линейная связь не исключает нелинейную.

### B3.2. Feature Importance · какие признаки использует лес?

Обучим отдельный лес для анализа. Он может учитывать пороги и сочетания признаков. Важность показывает долю суммарного снижения неоднородности в деревьях. Окончательную модель выберем в B5.

~~~python
analysis_forest = RandomForestRegressor(n_estimators=80, random_state=42)
analysis_forest.fit(train_ready, y_train)
~~~

~~~python
forest_results = pd.DataFrame({
    "Признак": columns,
    "Важность": analysis_forest.feature_importances_
})
forest_results = forest_results.sort_values("Важность", ascending=False)
forest_results
~~~

~~~python
plt.figure(figsize=(9, 5))
sns.barplot(data=forest_results.head(10), x="Важность", y="Признак", color="seagreen")
plt.title("Важность признаков в случайном лесе")
plt.tight_layout()
plt.show()
~~~

**Пример вывода.** Лес чаще всего опирается на площадь по суммарному снижению неоднородности. Большая важность не означает, что цена растёт именно из-за этого поля.

### B3.3. Сравнение двух методов

У F и важности разные шкалы. Сравним места, а не сами числа. Первое место — наибольшее значение. Равные оценки получают одинаковый ранг.

~~~python
ranks = f_results.merge(forest_results, on="Признак")
ranks["Место по F"] = ranks["F-статистика"].rank(ascending=False, method="min").astype(int)
ranks["Место в лесе"] = ranks["Важность"].rank(ascending=False, method="min").astype(int)
ranks[["Признак", "Место по F", "Место в лесе"]]
~~~

**Пример вывода.** Площадь занимает первое место по обоим методам. Сохраняю её для обучения. При расхождении рейтингов проверю, нет ли нелинейной связи или похожих полей. После OneHot разные значения одной категории показаны отдельно. В B7 проверим исходные поля целиком.

### B3.4. VarianceThreshold · есть ли постоянные столбцы?

Этот шаг не использует y. При пороге 0 удаляются только столбцы, у которых на обучении одно значение. Вывод первых десяти строк рейтинга ничего не удалял.

~~~python
selector = VarianceThreshold()
X_selected = selector.fit_transform(train_ready)
~~~

~~~python
names = selector.get_feature_names_out(columns)
removed = columns[~selector.get_support()]
print("До отбора", train_ready.shape[1])
print("После отбора", X_selected.shape[1])
print("Удалены", removed.tolist())
~~~

**Пример вывода.** Постоянных столбцов не обнаружено. На этом шаге оставлены все признаки. В B5 повторяем проверку внутри конвейера на каждом разбиении, поэтому в модели передаём исходный X_train.

<a id="record"></a>

## B4. Функция сравнения моделей

Ячейку с пустой таблицей запускай один раз перед обучением. Если запустить её снова, таблица очистится.

~~~python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
~~~

~~~python
results = pd.DataFrame(columns=["MAE", "MSE", "RMSE", "R2"])
~~~

name — название модели, actual — настоящие значения, predicted — прогнозы. Строка results.loc[name] создаёт или обновляет запись по имени. Метрики считаем в исходных единицах цели, кроме MSE (квадрат единиц) и R² (безразмерная величина).

~~~python
def add_result(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)
    results.loc[name] = [mae, mse, rmse, r2]
    return results.sort_values("MAE").round(3)
~~~

<a id="fit"></a>

## B5. Обучение и подбор гиперпараметров

Для каждой модели меняется только алгоритм и его настройки. make_pipeline соединяет подготовку, удаление констант и модель. GridSearchCV проверяет варианты на трёх разбиениях train. В sklearn ошибка возвращается со знаком минус, поэтому выводим отрицание best_score_. Лучший вариант автоматически обучается на всём train.

**Как выбрать победителя.** Сначала выбери модель по минимальной MAE на CV. Затем сравни уже зафиксированные модели на тесте без повторного подбора параметров.

~~~python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
~~~

### B5.1. Ridge

Линейная модель со штрафом за большие коэффициенты. Подбираем силу штрафа.

~~~python
model_ridge = make_pipeline(prep, VarianceThreshold(), Ridge(solver="lsqr"))
~~~

~~~python
params_ridge = {"ridge__alpha": [0.1, 1, 10, 100]}
~~~

~~~python
search_ridge = GridSearchCV(model_ridge, params_ridge, cv=3, scoring="neg_mean_absolute_error")
search_ridge.fit(X_train, y_train)
~~~

~~~python
print(search_ridge.best_params_)
print("MAE на CV", -search_ridge.best_score_)
~~~

**Пример вывода.** Для модели «Ridge» лучшая настройка `alpha = 10`, средняя MAE на трёх разбиениях 757 792.
### B5.2. Дерево

Дерево делит дома на группы по порогам. Ограничиваем глубину, чтобы проверить, насколько сложное дерево нужно.

~~~python
model_tree = make_pipeline(prep, VarianceThreshold(), DecisionTreeRegressor(random_state=42))
~~~

~~~python
params_tree = {"decisiontreeregressor__max_depth": [3, 5, 8, None]}
~~~

~~~python
search_tree = GridSearchCV(model_tree, params_tree, cv=3, scoring="neg_mean_absolute_error")
search_tree.fit(X_train, y_train)
~~~

~~~python
print(search_tree.best_params_)
print("MAE на CV", -search_tree.best_score_)
~~~

**Пример вывода.** Для модели «Дерево» лучшая настройка `max_depth = 5`, средняя MAE на трёх разбиениях 861 619.
### B5.3. Лес

Лес усредняет деревья. Проверяем несколько вариантов максимальной глубины.

~~~python
model_rf = make_pipeline(prep, VarianceThreshold(), RandomForestRegressor(n_estimators=80, random_state=42))
~~~

~~~python
params_rf = {"randomforestregressor__max_depth": [5, 8, None]}
~~~

~~~python
search_rf = GridSearchCV(model_rf, params_rf, cv=3, scoring="neg_mean_absolute_error")
search_rf.fit(X_train, y_train)
~~~

~~~python
print(search_rf.best_params_)
print("MAE на CV", -search_rf.best_score_)
~~~

**Пример вывода.** Для модели «Лес» лучшая настройка `max_depth = 8`, средняя MAE на трёх разбиениях 761 485.

### Выбор по обучению

~~~python
cv_mae = pd.Series({
    "Ridge": -search_ridge.best_score_,
    "Дерево": -search_tree.best_score_,
    "Лес": -search_rf.best_score_
})
cv_mae.sort_values()
~~~

~~~python
models = {"Ridge": search_ridge, "Дерево": search_tree, "Лес": search_rf}
winner = cv_mae.idxmin()
best = models[winner].best_estimator_
print("Выбрана модель", winner)
~~~

**Пример вывода.** Среди трёх моделей минимальную среднюю MAE показала Ridge (757 792 ден. ед.). На новых данных проверяю этот выбор без повторного подбора.

## B6. Качество на тестовой выборке

~~~python
y_pred_ridge = search_ridge.predict(X_test)
~~~

~~~python
add_result("Ridge", y_test, y_pred_ridge)
~~~

~~~python
y_pred_tree = search_tree.predict(X_test)
~~~

~~~python
add_result("Дерево", y_test, y_pred_tree)
~~~

~~~python
y_pred_rf = search_rf.predict(X_test)
~~~

~~~python
add_result("Лес", y_test, y_pred_rf)
~~~

~~~python
comparison = results.copy()
comparison["MAE на CV"] = cv_mae
comparison.sort_values("MAE на CV").round(3)
~~~

~~~python
comparison.to_csv("comparison.csv", encoding="utf-8-sig")
~~~

~~~python
results["MAE"].sort_values().plot.barh(title="Средняя абсолютная ошибка на тесте")
plt.show()
~~~

**Пример вывода.** На тесте MAE выбранной модели равна 975 663 ден. ед. Это средняя величина промаха без учёта направления. Для MAE, MSE и RMSE лучше меньше, для R² — больше.

## B7. Перестановочная важность признаков

Берём первый проверочный сгиб из обучения. Обучаем на оставшейся части копию модели, чтобы не изменить уже выбранную модель. Это пояснение результата, оно не меняет победителя.

~~~python
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
~~~

~~~python
i, j = next(KFold(n_splits=3).split(X_train))
probe = clone(best)
probe.fit(X_train.iloc[i], y_train.iloc[i])
~~~

~~~python
perm = permutation_importance(probe, X_train.iloc[j], y_train.iloc[j],
                              scoring="neg_mean_absolute_error", random_state=42)
~~~

~~~python
importance = pd.Series(perm.importances_mean, index=X_train.columns)
importance.sort_values().plot.barh(title="Рост MAE после перемешивания")
plt.tight_layout()
plt.show()
~~~

~~~python
importance.sort_values(ascending=False).head(3)
~~~

**Пример вывода.** Наибольший рост ошибки дало перемешивание поля area. Оно важно для прогноза этой модели. Важность не доказывает причинную связь.

## B8. Анализ ошибок

~~~python
y_pred = best.predict(X_test)
residuals = y_test - y_pred
~~~

~~~python
plt.scatter(y_test, y_pred)
plt.axline((0, 0), slope=1, color="red")
plt.xlabel("Настоящая цена")
plt.ylabel("Прогноз")
plt.show()
~~~

~~~python
plt.scatter(y_pred, residuals)
plt.axhline(0, color="red")
plt.xlabel("Прогноз")
plt.ylabel("Факт минус прогноз")
plt.show()
~~~

~~~python
errors = pd.DataFrame({"Факт": y_test, "Прогноз": y_pred, "Остаток": residuals})
errors.loc[residuals.abs().nlargest(5).index]
~~~

**Пример вывода.** Положительный остаток означает, что дом оценён слишком дёшево. Для самой большой по модулю ошибки фактическая цена равна 13,3 млн, прогноз — 7,92 млн. Для дорогих домов результаты нужно проверять отдельно.

<a id="save"></a>

## B9. Сохранение модели и результатов

**ЗАМЕНИ** описание и единицы. В словаре ниже лежит сама модель и информация, которую показывает готовое приложение. Если в другом задании нужен только конвейер, достаточно `joblib.dump(best, "regressor.joblib")`. Готовое приложение использует словарь.

~~~python
import joblib
~~~

~~~python
bundle = {
    "model": best,
    "winner": winner,
    "target": target,
    "description": "Предсказываем цену дома по его характеристикам.",
    "unit": "ден. ед.",
    "rows": len(X_train),
    "schema": schema.drop(index=target),
    "num": num,
    "cat": cat,
    "metrics": results.loc[winner].to_dict()
}
~~~

~~~python
joblib.dump(bundle, "model.joblib")
~~~

~~~python
saved = joblib.load("model.joblib")
np.testing.assert_allclose(saved["model"].predict(X_test), y_pred)
~~~

~~~python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

Path("B").mkdir(exist_ok=True)
with ZipFile("B/data.zip", "w", ZIP_DEFLATED) as archive:
    archive.write("model.joblib")
    archive.write("comparison.csv")
    archive.writestr("train.csv", train.to_csv(index=False))
    archive.writestr("test.csv", X_test.assign(**{target: y_test}).to_csv(index=False))
~~~

**Пример вывода B.** В B/data.zip сохранены сравнение моделей, конвейер с предобработкой и разбиения в исходных единицах. Проверила загрузку модели. Повторные прогнозы совпали.

<a id="app"></a>

# C · Проверяем приложение

Сохраним десять строк без ответа. Укажи в приложении этот файл, чтобы не вводить признаки вручную.

~~~python
example = X_test.head(10).copy()
example.to_csv("example.csv", index=False, encoding="utf-8-sig")
~~~

~~~python
example["prediction"] = saved["model"].predict(example)
example
~~~

**Запуск.** Скопируй [app.py](../../04_streamlit/app.py) в папку с model.joblib. В терминале этой папки выполни `python -m streamlit run app.py`. Выбери «Прогноз», загрузи example.csv и скачай predictions.csv. Сравни десять строк с таблицей выше. Для отдельного ID верни его в пример из df по индексам X_test до записи CSV и выбери короткий формат в приложении.

**Пример вывода после проверки.** Для десяти домов получено десять числовых прогнозов. Первая строка совпадает с расчётом ноутбука. В отчёте укажи свою фактическую проверку и ограничения модели.

**Для сдачи.** Сделай четыре скриншота — приветствие, страница прогноза, загруженный файл и открытый CSV с результатом. Подготовь презентацию. Если это требуется, положи в архив C код приложения, презентацию и модель. [План модуля C](../../02_modules/Module_C.md) · [Чек-лист](../../02_modules/Checklist.md).

**Последняя ячейка отчёта.** Опиши содержимое каждого реально отправляемого архива. Замени учебные выводы своими и переименуй копию ноутбука по заданию.
