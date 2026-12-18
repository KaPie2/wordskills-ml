# Модуль A · Подготовка данных
**Участник 13** · Замените номер, название задачи и текст выводов. Укажите, что означает одна строка, в какой момент нужен прогноз и как измеряется успех.

### A1. Настройки и загрузка
Для тренировки оставьте FILE = None. Для экзамена задайте файл, цель, служебные поля и разделитель. Числовые коды классов тоже могут означать классификацию.

```python
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split

TASK = "classification"  # или "regression"
FILE = None              # например "data/train.csv"
TARGET = "target"
DROP = []                # например ["id", "результат_после_события"]
SEP = ","
SEED = 42
assert TASK in ("classification", "regression")
clf = TASK == "classification"

if FILE is None:
    demo = load_iris if clf else load_diabetes
    df = demo(as_frame=True).frame.copy()
    # Имитируем смешанные данные и пропуски только в тренировочном примере
    df["source"] = np.random.default_rng(SEED).choice(["A", "B", "C"], len(df))
    df.iloc[::13, 0] = np.nan
    df.loc[::17, "source"] = np.nan
    df = pd.concat([df, df.head(2)], ignore_index=True)
elif FILE.lower().endswith((".xlsx", ".xlsm")):
    df = pd.read_excel(FILE)
else:
    df = pd.read_csv(FILE, sep=SEP)  # при необходимости encoding="cp1251", decimal=","

# Если справа одна строка на клиента, а слева много заказов
# clients = pd.read_csv("clients.csv")
# df = df.merge(clients, on="client_id", how="left", validate="many_to_one", indicator=True)
# print(df.pop("_merge").value_counts())  # left_only — нет соответствия
display(df.head())
df.info()
display(df.describe(include="all").T)
```

### A2. Очистка и разбиение
Удаляйте полные повторы только если это ошибки копирования. Для нескольких строк одного человека делите по идентификатору, для прогноза будущего отделяйте последние даты. Ниже предполагаются независимые наблюдения.

```python
assert TARGET in df and TARGET not in DROP
print("Пустая цель:", df[TARGET].isna().sum(), "Полные повторы:", df.duplicated().sum())
data = df.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)
X = data.drop(columns=[TARGET] + DROP).replace([np.inf, -np.inf], np.nan)
y = data[TARGET] if clf else pd.to_numeric(data[TARGET], errors="raise")
print("Итоговые поля:", X.columns.tolist())
if clf:
    display(y.value_counts())
    assert y.value_counts().min() >= 2, "Проверьте редкие классы до разбиения"
else:
    assert np.isfinite(y).all(), "Проверьте бесконечные значения цели"
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y if clf else None)
print("Train / test:", X_train.shape, X_test.shape)
```

### A3. Словарь признаков, распределения и выбросы
Дополните таблицу смыслом и единицами из задания. Исключите поля, которые становятся известны после прогнозируемого события. При изменении DROP перезапустите ноутбук.

```python
num = X_train.select_dtypes(include="number").columns.tolist()
cat = [c for c in X_train if c not in num]
schema = pd.DataFrame({"тип": X_train.dtypes.astype(str),
                       "пропуски %": (100 * X_train.isna().mean()).round(2),
                       "уникальных": X_train.nunique()})
schema["обработка"] = ["медиана + масштаб" if c in num else "мода + OneHot" for c in schema.index]
display(schema, X_train.describe(include="all").T)
if num:
    X_train[num[:12]].hist(figsize=(12, 7), bins=20)
    plt.tight_layout()
    plt.show()
    q1, q3 = X_train[num].quantile(.25), X_train[num].quantile(.75)
    span = 1.5 * (q3 - q1)
    display(((X_train[num] < q1-span) | (X_train[num] > q3+span)).sum().rename("за границами IQR"))
if clf:
    y_train.value_counts().plot.bar(title="Число объектов по классам")
else:
    y_train.hist(bins=25)
    plt.title("Распределение цели")
plt.show()
```

Значения за границами IQR требуют проверки. В примере оставляем их, поскольку нет подтверждения ошибки. Для заведомо невозможных значений задайте предметное правило до разбиения, например замену отрицательного возраста на NaN. Применяйте такое же правило при прогнозе.

### A4. Предобработка и архив
В архиве оставляем исходные шкалы и категории. Для просмотра строим отдельную обучающую матрицу. В модуле B все преобразования будут заново обучаться внутри каждого разбиения кросс-валидации.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import clone

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat)
])
preview = clone(prep).fit_transform(X_train)
print("После преобразования:", preview.shape, "Пропуски:",
      np.isnan(preview if isinstance(preview, np.ndarray) else preview.data).sum())
out = Path("data_out")
out.mkdir(exist_ok=True)
with ZipFile("data.zip", "w", compression=8) as z:
    for name, table in {"train": X_train.assign(**{TARGET: y_train}),
                        "test": X_test.assign(**{TARGET: y_test}),
                        "example": X_test.head(10)}.items():
        path = out / (name + ".csv")
        table.to_csv(path, index=False, encoding="utf-8-sig")
        z.write(path, path.name)
    print(z.namelist())
```

**Состав data.zip** — train.csv и test.csv содержат признаки и цель в разбиении 80/20. example.csv содержит до десяти строк без цели для проверки приложения. Формат CSV, UTF-8 с BOM, разделитель — запятая. Пропуски и категории обрабатывает конвейер модели. Сверьте состав архива с PDF.

# Модуль B · Связи и модели
### B1. Три способа проверить связь внутри X
Пирсон измеряет линейную связь, Спирмен сравнивает ранги, Кендалл оценивает согласованность порядка пар. Рассматриваем числовые признаки. Для двух категорий используйте таблицу сопряжённости и V Крамера. Константы не дают определённой корреляции.

```python
cols = [c for c in num if X_train[c].nunique() > 1][:10]
if len(cols) >= 2:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for method, ax in zip(["pearson", "spearman", "kendall"], axes):
        corr = X_train[cols].corr(method=method)
        sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="vlag", ax=ax,
                    annot=len(cols) <= 5, fmt=".2f")
        ax.set_title(method)
        pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().dropna()
        if len(pairs):
            pair = pairs.abs().idxmax()
            print(method, pair, round(pairs.loc[pair], 3))
    plt.tight_layout()
    plt.show()
if len(cat) >= 2:
    from scipy.stats.contingency import association
    counts = pd.crosstab(X_train[cat[0]], X_train[cat[1]])
    if min(counts.shape) > 1:
        print("V Крамера:", association(counts.to_numpy(), method="cramer"))
        sns.heatmap(counts, cmap="Blues")
        plt.show()
```

### B2. Парные графики, линии уровня плотности и ящики с усами
На контурном графике линии соединяют точки одинаковой оценённой плотности наблюдений. Если по заданию нужны линии равного прогноза, см. отдельный пример в README.

```python
if len(cols) >= 2:
    sample = X_train[cols[:4]].sample(min(500, len(X_train)), random_state=SEED)
    sns.pairplot(sample, diag_kind="hist", corner=True)
    plt.show()
    a, b = cols[:2]
    sns.scatterplot(data=sample, x=a, y=b, alpha=.35)
    sns.kdeplot(data=sample, x=a, y=b, levels=7, color="darkred")
    plt.title("Плотность наблюдений")
    plt.show()
if cols:
    groups = y_train.astype(str) if clf else pd.qcut(y_train, 4, duplicates="drop").astype(str)
    sns.boxplot(x=groups, y=X_train[cols[0]])
    plt.xlabel("Класс" if clf else "Интервал цели")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.show()
```

**Пример вывода для Iris.** Длина и ширина лепестка растут вместе. Проверьте согласованность знаков у трёх коэффициентов и впишите значения. Сильная связь может сделать важность отдельных признаков нестабильной. Решение об удалении проверяем на кросс-валидации.

### B3. Связь X с y и отбор признаков
VarianceThreshold убирает константы без участия y. Для связи с целью используем F-тест и перестановочную важность, дополнительно смотрим коэффициенты линейной модели и важность в лесу. Варианты с половиной полей и со всеми полями сравниваем внутри CV. После OneHot отбор идёт по отдельным индикаторам.

```python
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.inspection import permutation_importance

f_test = f_classif if clf else f_regression
base = Pipeline([("prep", prep), ("var", VarianceThreshold())])
Z = clone(base).fit(X_train, y_train)
matrix = Z.transform(X_train)
names = Z.get_feature_names_out()
F, p = f_test(matrix, y_train)
linear = LogisticRegression(max_iter=2000) if clf else Ridge(solver="lsqr")
tree = (DecisionTreeClassifier if clf else DecisionTreeRegressor)(random_state=SEED)
forest = (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=80, random_state=SEED)
coef = np.atleast_2d(clone(linear).fit(matrix, y_train).coef_)
imp = clone(forest).fit(matrix, y_train).feature_importances_
stats = pd.DataFrame({"F": F, "p": p, "max_abs_coef": abs(coef).max(axis=0),
                      "forest": imp}, index=names)
display(stats.sort_values("F", ascending=False).head(15))
stats.nlargest(10, "forest")["forest"].sort_values().plot.barh(title="Важность по снижению неоднородности")
plt.tight_layout()
plt.show()
```

### B4. Сравнение трёх моделей
Основная метрика здесь — F1 с весами по числу объектов или MAE. Замените по PDF. В sklearn отрицательный MAE максимизируется, поэтому для отчёта меняем знак. Одинаковые разбиения позволяют сравнить модели.

```python
score = "f1_weighted" if clf else "neg_mean_absolute_error"
k = min(3, int(y_train.value_counts().min())) if clf else 3
assert k >= 2, "Слишком мало примеров редкого класса для CV"
cv = (StratifiedKFold if clf else KFold)(n_splits=k, shuffle=True, random_state=SEED)
pipe = Pipeline([("prep", prep), ("var", VarianceThreshold()),
                 ("select", SelectPercentile(f_test)), ("model", linear)])
grid = [
    {"model": [linear], ("model__C" if clf else "model__alpha"): [0.1, 10]},
    {"model": [tree], "model__max_depth": [3, None]},
    {"model": [forest], "model__max_depth": [5, None]},
]
for params in grid:
    params["select__percentile"] = [50, 100] if len(names) >= 2 else [100]
search = GridSearchCV(pipe, grid, scoring=score, cv=cv, n_jobs=1, error_score="raise")
search.fit(X_train, y_train)
results = pd.DataFrame(search.cv_results_)
results["CV"] = results.mean_test_score * (1 if clf else -1)
display(results.sort_values("rank_test_score")[["params", "CV", "std_test_score", "rank_test_score"]])
best = search.best_estimator_
print("Выбор:", search.best_params_)
print("Оставлены:", best[:-1].get_feature_names_out())
```

### B5. Насколько важны исходные столбцы
Обучаем копию выбранной конфигурации на части train. Проверяем падение качества после перемешивания столбца на оставшейся части. Оценка разведочная, эти строки участвовали в CV. Для регрессии положительная величина показывает рост MAE.

```python
fit_idx, val_idx = next(cv.split(X_train, y_train))
probe = clone(best).fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
perm = permutation_importance(probe, X_train.iloc[val_idx], y_train.iloc[val_idx],
                              scoring=score, n_repeats=5, random_state=SEED)
importance = pd.Series(perm.importances_mean, index=X_train.columns).sort_values()
importance.tail(12).plot.barh(title="Падение F1" if clf else "Рост MAE")
plt.tight_layout()
plt.show()
print("Максимум:", importance.idxmax(), round(importance.max(), 4))
```

### B6. Финальный тест и сохранение
Уточните формулу weighted accuracy в задании. Здесь для каждого объекта берём вес, обратный частоте его класса на тесте. Это даёт среднюю полноту классов (balanced accuracy). При заданных весах замените w. ROC-AUC считаем по вероятностям в порядке classes_.

```python
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, ConfusionMatrixDisplay,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.utils.class_weight import compute_sample_weight

pred = best.predict(X_test)
if clf:
    w = compute_sample_weight("balanced", y_test)
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Weighted accuracy:", accuracy_score(y_test, pred, sample_weight=w))
    print("F1 weighted:", f1_score(y_test, pred, average="weighted", zero_division=0))
    proba = best.predict_proba(X_test)
    labels = best.classes_
    if y_test.nunique() != len(labels):
        print("ROC-AUC не определена для всех классов, проверьте разбиение")
    elif len(labels) == 2:
        print("ROC-AUC для", labels[1], roc_auc_score(y_test == labels[1], proba[:, 1]))
    else:
        print("ROC-AUC OvR:", roc_auc_score(y_test, proba, labels=labels,
                                            multi_class="ovr", average="weighted"))
    ConfusionMatrixDisplay.from_predictions(y_test, pred)
else:
    print("MAE:", mean_absolute_error(y_test, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
    print("R²:", r2_score(y_test, pred))
    plt.scatter(y_test, pred, alpha=.6)
    bounds = [y_test.min(), y_test.max()]
    plt.plot(bounds, bounds, "r--")
    plt.xlabel("Факт")
    plt.ylabel("Прогноз")
plt.show()
joblib.dump({"model": best, "task": TASK, "target": TARGET, "schema": schema,
             "numeric": num, "rows": len(X_train)}, "model.joblib")
restored = joblib.load("model.joblib")
np.testing.assert_array_equal(restored["model"].predict(X_test), pred)
```

### Вывод для отчёта
Укажите победителя и параметры, разницу с ближайшим конкурентом на CV и метрику на тесте. Для классификации назовите чаще всего путаемые классы. Для регрессии объясните MAE в единицах цели. Приведите два важных признака с числами и одно ограничение модели. Не приписывайте корреляции причинный смысл.
