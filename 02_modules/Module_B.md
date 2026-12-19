# Модуль B · Анализ связей и обучение регрессоров

## B1. Связи между признаками X–X

### Восстанавливаем данные из рабочего архива
После перерыва достаточно архива из A и ячеек ниже. Если в PDF задана конкретная метрика, измените METRIC. Для MAE и RMSE меньшее значение лучше, для R² — большее. До B6 тест не участвует в выборе модели.

Если выдали готовую таблицу, а рабочего архива нет, укажите её в FILE и при необходимости подключите Y_FILE в A1. Выполните A1–A6 для восстановления структуры. Проверьте уже выполненные преобразования, исключения и единицы измерения. Не применяйте повторно логарифмирование или пересчёт единиц. Если предоставлено готовое разбиение, сохраняйте его. Замените блок разбиения A3 на отделение по служебной колонке с заранее заданной частью выборки. Пример есть в памятке.

#### Импорты для запуска после перерыва

~~~python
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
~~~

#### Выбираем основную метрику

~~~python
METRIC = "MAE"  # ЗАМЕНИТЬ, если нужно "RMSE", "MSE" или "R2"
scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error",
           "MSE": "neg_mean_squared_error", "R2": "r2"}[METRIC]
~~~

#### Читаем рабочий архив

~~~python
with ZipFile("data.zip") as z:
    meta = json.loads(z.read("settings.json"))
    TARGET, num, cat, SEED = (meta[k] for k in ["target", "num", "cat", "seed"])
    group_train = None
    if meta.get("group_col"):
        group_train = pd.read_csv(z.open("groups.csv"), dtype=str, keep_default_na=False).iloc[:, 0]
    def read_part(name):
        # Оставляем текстовые коды вроде 001 строками
        return pd.read_csv(z.open(name), dtype={c: str for c in cat + [meta.get("id_col")] if c},
                           keep_default_na=False, na_values=[""])
    train, test = read_part("train.csv"), read_part("test.csv")
    schema = pd.read_csv(z.open("schema.csv"), index_col=0, keep_default_na=False)
~~~

#### Восстанавливаем X и y

~~~python
X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]
print(TARGET, meta["unit"], X_train.shape, X_test.shape)
~~~

### Выбираем методы исследования
Пирсон оценивает линейную связь, Спирмен сравнивает ранги, Кендалл — согласованность порядка пар. Знак показывает направление. Для читаемости оставлены первые восемь непостоянных числовых полей. Подставьте содержательно важные названия в cols. Если числовых полей мало, используйте блок для категорий.

#### Три способа сравнить числовые признаки

~~~python
cols = [c for c in num if X_train[c].nunique() > 1][:8]
if len(cols) >= 2:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, method in zip(axes, ["pearson", "spearman", "kendall"]):
        corr = X_train[cols].corr(method=method)
        sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
        ax.set_title(method)
        pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().dropna()
        if len(pairs):
            pair = pairs.abs().idxmax()
            print(method, pair, round(pairs.loc[pair], 3))
    plt.tight_layout()
    plt.show()
~~~

#### Связь категорий, если их хотя бы две

~~~python
if len(cat) >= 2:
    from scipy.stats.contingency import association
    from sklearn.metrics import normalized_mutual_info_score
    a, b = cat[:2]
    pair_data = X_train[[a, b]].dropna()
    counts = pd.crosstab(pair_data[a], pair_data[b])
    if min(counts.shape) > 1:
        print("V Крамера:", association(counts.to_numpy(), method="cramer"))
        print("T Чупрова:", association(counts.to_numpy(), method="tschuprow"))
        print("Нормированная взаимная информация:", normalized_mutual_info_score(pair_data[a], pair_data[b]))
        sns.heatmap(counts.iloc[:12, :12], cmap="Blues")
        plt.show()
~~~

## B2. Графики X–X и X–Y

### 1. X–X · как признаки связаны между собой?

В pairplot входят только числовые признаки обучения. На диагонали показано распределение каждого поля. Ниже диагонали каждая точка обозначает один объект. Посмотри, растёт ли один признак вместе с другим. Если числовых полей меньше двух, пропусти парные графики и линии уровня.

~~~python
sample = X_train.sample(min(500, len(X_train)), random_state=SEED)
if len(cols) >= 2:
    sns.pairplot(sample[cols[:4]], diag_kind="hist", corner=True)
    plt.show()
~~~

**Пример вывода X–X.** В учебном примере чем больше площадь, тем больше комнат. Точки расположены ступенями, потому что число комнат целое.

**Линии уровня плотности.** Смотрим, какие сочетания двух признаков встречаются чаще. У дискретных признаков контуры сглажены, поэтому сверяй их с точками на парном графике.

~~~python
if len(cols) >= 2:
    a, b = cols[:2]
    sns.scatterplot(data=sample, x=a, y=b, alpha=.35)
    sns.kdeplot(data=sample, x=a, y=b, levels=7, color="darkred", warn_singular=False)
    plt.title("Плотность наблюдений")
    plt.show()
~~~

### 2. X–Y · как числовой признак связан с целью?

По горизонтали — площадь, по вертикали — цена. Каждая точка соответствует одному дому. Сначала посмотри на общее направление облака точек, затем сравни цены при близкой площади. В учебном примере площадь идёт первой. Для своих данных замени cols[0] на название нужного числового поля.

~~~python
if cols:
    feature = cols[0]
    sns.scatterplot(data=train, x=feature, y=TARGET, alpha=0.6)
    plt.title(f"Связь {feature} и {TARGET}")
    plt.show()
~~~

**Пример вывода X–Y.** С увеличением площади цена обычно растёт. При близкой площади цены различаются. Сохраняю площадь для обучения и проверю, улучшают ли прогноз остальные характеристики.

### 3. X–Y · как цель различается между группами?

Сравниваем медианы и разброс целевой величины в группах. Если категорий нет, делим числовой признак по квантилям.

~~~python
if cat or cols:
    group = X_train[cat[0]] if cat else pd.qcut(X_train[cols[0]], 4, duplicates="drop")
    display(y_train.groupby(group, observed=True).agg(["count", "median"]))
    sns.boxplot(x=group, y=y_train, order=group.value_counts().head(8).index)
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.show()
~~~

**Как написать вывод.** «Самая сильная линейная связь у … и …, r = … . По Спирмену …, по Кендаллу … . На графике видно … . В группе … медиана цели выше на …». В примере площадь и комнаты связаны, поэтому важность может распределяться между ними.

<a id="b3"></a>

## B3. Связь с целью и отбор признаков

Сначала проверим связь с числовым ответом двумя способами. Затем сравним рейтинги. Только в конце проверим, есть ли постоянные столбцы. Все расчёты выполняем на обучающей выборке.

#### Импортируем модели и методы отбора

~~~python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold, SelectPercentile, f_regression
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.base import clone
~~~

#### Восстанавливаем правила преобразования

~~~python
def make_prep(num, cat):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat)
    ])
~~~

~~~python
prep = make_prep(num, cat)
train_ready = prep.fit_transform(X_train)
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

**Пример вывода.** Площадь и число комнат получили наиболее высокие значения F. Учитываю оба поля при обучении. Слабая линейная связь не исключает нелинейную.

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

**Дополнительно.** Для направления связи можно посмотреть коэффициенты Ridge. Они зависят от масштаба и других полей в модели.

~~~python
coef = Ridge(solver="lsqr").fit(X_selected, y_train).coef_
pd.Series(coef, index=names).sort_values()
~~~

## B4. Функция сравнения моделей

### B4.1. Одна функция для всех экспериментов
Выполните эту ячейку один раз. Вызов add_model принимает название, модель и при необходимости сетку параметров. Функция проверяет варианты на одинаковых разбиениях train. В таблицу попадает лучшая настройка каждого алгоритма, в models — готовый конвейер. Повторный вызов с тем же названием обновляет строку. Для отдельного эксперимента дайте новое имя.

Все значения — средние по сгибам CV. У MAE, MSE и RMSE лучше меньше, у R² — больше. Столбец σ показывает разброс основной метрики. После подбора эти оценки могут быть оптимистичными, поэтому один раз оцениваем победителя на отложенном тесте.

#### Фиксируем одинаковые разбиения для всех моделей

~~~python
if group_train is None:
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
else:
    from sklearn.model_selection import GroupKFold
    assert len(group_train) == len(X_train)
    splitter = GroupKFold(n_splits=min(3, group_train.nunique()))
    cv = list(splitter.split(X_train, y_train, group_train))
    for i, j in cv:
        assert set(group_train.iloc[i]).isdisjoint(group_train.iloc[j])
~~~

#### Задаём метрики и очищаем таблицу перед новой серией

~~~python
scores = {"MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error",
          "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
results, models = {}, {}
~~~

#### Как отсортировать результаты

~~~python
def leaderboard():
    return (pd.DataFrame.from_dict(results, orient="index")
            .rename_axis("Модель").sort_values(METRIC, ascending=METRIC != "R2"))
~~~

#### Как обучить одну модель и записать её результат

~~~python
def add_model(name, model, params=None, *, processor=None, select=True):
    # В params пишем обычные параметры модели, например {"max_depth": [3, 6]}.
    transform = prep if processor is None else processor
    pipe = Pipeline([("prep", clone(transform)), ("var", VarianceThreshold()),
                     ("select", SelectPercentile(f_regression)), ("model", clone(model))])
    grid = {"model__" + key: values for key, values in (params or {}).items()}
    grid["select__percentile"] = [50, 100] if select and len(names) >= 2 else [100]
    search = GridSearchCV(pipe, grid, cv=cv, scoring=scores, refit=METRIC,
                          error_score="raise", n_jobs=1)
    search.fit(X_train, y_train)
    idx, report = search.best_index_, search.cv_results_
    row = {}
    for key in scores:
        value = report["mean_test_" + key][idx]
        row[key] = value if key == "R2" else -value
    row["σ " + METRIC] = report["std_test_" + METRIC][idx]
    row["Отбор, %"] = search.best_params_["select__percentile"]
    row["Параметры"] = {k[7:]: v for k, v in search.best_params_.items() if k.startswith("model__")}
    results[name] = row
    models[name] = search.best_estimator_
    return leaderboard().round(4)
~~~

## B5. Обучение и подбор гиперпараметров

### B5.1. Запуск моделей
Для нового алгоритма добавьте строку с add_model перед выбором победителя. Для сравнения без подбора используйте например display(add_model("Ridge без отбора", Ridge(solver="lsqr"), select=False)). Перезапустите B4.1, если изменились данные или метрика.

Ridge проверяет линейную связь, дерево ищет пороги, лес усредняет деревья, бустинг последовательно исправляет ошибки. Сравним их с постоянным прогнозом. Сетка отбора проверяет половину и все признаки внутри каждого обучающего разбиения.

#### Создаём три регрессора

~~~python
ridge = Ridge(solver="lsqr")
tree = DecisionTreeRegressor(random_state=SEED)
forest = RandomForestRegressor(n_estimators=80, random_state=SEED)
~~~

#### Точка отсчёта · прогноз константой

~~~python
from sklearn.ensemble import GradientBoostingRegressor
dummy = DummyRegressor(strategy="median" if METRIC == "MAE" else "mean")
add_model("Константа", dummy, select=False)
~~~

#### Ridge · подбираем силу регуляризации

~~~python
add_model("Ridge", ridge, {"alpha": [0.1, 1, 10, 100]})
~~~

#### Дерево · ограничиваем глубину и размер листа

~~~python
add_model("Дерево", tree, {"max_depth": [3, 6, None], "min_samples_leaf": [2, 8]})
~~~

#### Случайный лес · настраиваем деревья

~~~python
add_model("Случайный лес", forest, {"max_depth": [6, None], "min_samples_leaf": [1, 4]})
~~~

#### Бустинг · сравниваем число шагов и скорость обучения

~~~python
add_model("Бустинг", GradientBoostingRegressor(random_state=SEED),
          {"n_estimators": [60, 120], "max_depth": [1, 2], "learning_rate": [0.05, 0.1]})
~~~

#### Сводная таблица

~~~python
display(leaderboard().round(4))
~~~

### B5.2. Итог сравнения на обучении
Сортируем по выбранному критерию до округления. Выполните эту ячейку снова после добавления модели. Сохраните таблицу для отчёта.

#### Выгружаем показатели CV

~~~python
table = leaderboard()
table.to_csv("comparison.csv", encoding="utf-8-sig")
~~~

#### Получаем модель с лучшей средней оценкой

~~~python
winner = table.index[0]
best = models[winner]
print("Победитель:", winner, results[winner]["Параметры"])
print("Оставлены:", best[:-1].get_feature_names_out())
~~~

#### Сравниваем средние значения и разброс

~~~python
ax = table[METRIC].plot.barh(xerr=table["σ " + METRIC], capsize=4, color="#157c80",
                             title=METRIC + " на CV · среднее и стандартное отклонение")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
~~~

## B6. Качество на тестовой выборке
MAE — средний модуль ошибки в единицах цели. MSE измеряется в квадрате единиц. RMSE сильнее реагирует на крупные промахи. Отрицательный R² означает результат хуже постоянного прогноза средним тестовой цели. MAPE нестабилен вблизи нуля, используйте его только для подходящих величин.

Ниже выводим показатели всех зафиксированных моделей на одной отложенной выборке. Победитель уже выбран по CV. Не настраивайте параметры по итоговым ошибкам. Если в условии явно требуется ранжирование по тесту, покажите первый результат второй таблицы и укажите, что эта выборка участвовала в выборе.

#### Единый расчёт метрик для всех моделей

~~~python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def test_scores(model):
    forecast = model.predict(X_test)
    mse = mean_squared_error(y_test, forecast)
    return {"MAE": mean_absolute_error(y_test, forecast), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_test, forecast)}
~~~

#### Сопоставляем результаты на тесте и на CV

~~~python
test_table = pd.DataFrame({name: test_scores(model) for name, model in models.items()}).T
test_table = test_table.sort_values(METRIC, ascending=METRIC != "R2")
test_table.index.name = "Модель"
display(test_table.round(4))
print("Первое место на тесте:", test_table.index[0], "Выбор по CV:", winner)
print("Тест минус CV у победителя:", test_table.loc[winner, METRIC] - table.loc[winner, METRIC])
~~~

#### Считаем метрики выбранной модели

~~~python
pred = best.predict(X_test)
mse = mean_squared_error(y_test, pred)
metrics = {"MAE": mean_absolute_error(y_test, pred), "MSE": mse,
           "RMSE": np.sqrt(mse), "R2": r2_score(y_test, pred)}
if (y_test > 0).all():
    metrics["MAPE, %"] = 100 * np.mean(np.abs((y_test - pred) / y_test))
display(pd.Series(metrics).round(4))
~~~

## B7. Перестановочная важность признаков
Перемешиваем один столбец и смотрим, насколько растёт ошибка или падает R². Используем часть train. Эта оценка помогает объяснить выбор модели, строки уже участвовали в CV. При сильной связи двух признаков один может заменять другой.

#### Обучаем копию модели на части train

~~~python
from sklearn.inspection import permutation_importance

i, j = cv[0] if isinstance(cv, list) else next(cv.split(X_train, y_train))
probe = clone(best).fit(X_train.iloc[i], y_train.iloc[i])
~~~

#### Перемешиваем каждый столбец и считаем изменение качества

~~~python
perm = permutation_importance(probe, X_train.iloc[j], y_train.iloc[j],
                              scoring=scoring, n_repeats=5, random_state=SEED)
importance = pd.Series(perm.importances_mean, index=X_train.columns).sort_values()
display(importance.tail(10))
~~~

#### Показываем наиболее важные поля

~~~python
importance.tail(10).plot.barh(title="Падение R²" if METRIC == "R2" else "Рост " + METRIC)
plt.tight_layout()
plt.show()
~~~

## B8. Анализ ошибок

Остаток равен факту минус прогноз. Точки выше нуля указывают на занижение. Проверьте, где разброс ошибок особенно велик.

#### Проверяем пять крупнейших промахов

~~~python
errors = pd.DataFrame({"Факт": y_test, "Прогноз": pred, "Остаток": y_test - pred})
display(errors.loc[errors["Остаток"].abs().nlargest(5).index])
~~~

#### Сравниваем прогноз с фактом и смотрим остатки

~~~python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(y_test, pred, alpha=.6)
bounds = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax[0].plot(bounds, bounds, "r--")
ax[0].set(xlabel="Факт", ylabel="Прогноз", title="Ближе к диагонали — точнее")
ax[1].scatter(pred, y_test - pred, alpha=.6)
ax[1].axhline(0, color="red", linestyle="--")
ax[1].set(xlabel="Прогноз", ylabel="Факт − прогноз", title="Остатки")
plt.tight_layout()
plt.show()
~~~

#### Проверяем смещение и сравниваем с константой

~~~python
print("Средний остаток:", errors["Остаток"].mean())
print("Прогноз константой на тесте, MAE:", mean_absolute_error(y_test, models["Константа"].predict(X_test)))
~~~

### Дополнительно · линии равной прогнозируемой величины
Меняем два признака в пределах 5–95-го процентилей. Остальные фиксируем как у первой строки. Это срез модели, некоторые сочетания могут редко встречаться на практике.

~~~python
if len(cols) >= 2:
    a, b = cols[:2]
    xx, yy = np.meshgrid(*[np.linspace(*X_train[c].quantile([.05, .95]), 40) for c in (a, b)])
    points = X_train.iloc[[0] * xx.size].copy()
    points[a], points[b] = xx.ravel(), yy.ravel()
    surface = best.predict(points).reshape(xx.shape)
    plt.contourf(xx, yy, surface, levels=10, cmap="viridis")
    plt.colorbar(label=TARGET)
    plt.xlabel(a)
    plt.ylabel(b)
    plt.show()
~~~

## B9. Сохранение модели и результатов

#### Сохраняем конвейер и описание данных

~~~python
bundle = dict(meta, model=best, schema=schema.drop(index=TARGET), rows=len(X_train), metrics=metrics, winner=winner)
joblib.dump(bundle, "model.joblib")
~~~

#### Загружаем модель и проверяем совпадение прогнозов

~~~python
loaded = joblib.load("model.joblib")
np.testing.assert_allclose(loaded["model"].predict(X_test), pred)
print("Модель сохранена, прогнозы после загрузки совпадают")
~~~

**Вывод B.** «По итогам кросс-валидации выбрана … с параметрами … . Значение … на CV составило … против … у константы. На тесте прогноз в среднем отклоняется на … [единиц] по MAE. Наибольший рост ошибки при перемешивании дали … . На графике остатков …». Положительный остаток означает заниженный прогноз. Если разброс увеличивается вместе с прогнозом, укажите, где модель менее надёжна.

#### Собираем архив для сдачи B

~~~python
from pathlib import Path
from zipfile import ZIP_DEFLATED
Path("B").mkdir(exist_ok=True)
with ZipFile("B/data.zip", "w", ZIP_DEFLATED) as z:
    # Сохраняем исходную схему входа, поскольку преобразования уже входят в модель
    for name, frame in [("train", train), ("test", test)]:
        z.writestr(name + ".csv", frame.to_csv(index=False).encode("utf-8-sig"))
    z.writestr("schema.csv", schema.to_csv().encode("utf-8-sig"))
    z.write("model.joblib")
    z.write("comparison.csv")
    z.writestr("test_metrics.csv", test_table.to_csv().encode("utf-8-sig"))
    print("Сдача B:", z.namelist())
~~~

**Архив B/data.zip.** train.csv и test.csv — очищенные разбиения в формате входа конвейера с целью. schema.csv — описание полей. comparison.csv — средние оценки CV, разброс и настройки. test_metrics.csv — результаты на тесте. model.joblib — выбранная модель вместе с предобработкой и описанием. Для прогноза удалите из таблицы столбец цели. Объясните выбор метрики и минимум один крупный промах в единицах цели.
