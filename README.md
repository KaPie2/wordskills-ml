# WordSkills · Регрессия

**Начни здесь → [Простой шаблон](01_template/simple/Простой_шаблон.ipynb)** · [Два файла и assert](01_template/simple/README.md#files) · [Функция add_result](01_template/simple/README.md#record)

| Папка | Что открыть |
|---|---|
| [01_template](01_template/) | [Шаблон](01_template/Шаблон.ipynb) для своих данных и [шпаргалка](01_template/Variants.md) |
| [02_modules](02_modules/) | Код и пояснения по каждому модулю |
| [03_housing](03_housing/) | [Готовое решение](03_housing/Housing.ipynb), [эксперименты](03_housing/Experiments.ipynb), данные и отчёт |
| [04_streamlit](04_streamlit/) | [Приложение](04_streamlit/app.py) и [демонстрация со скриншотами](04_streamlit/Demo.md) |

### Модуль B в обоих шаблонах

[Простой вариант](01_template/simple/README.md#b3) · [Расширенный вариант](02_modules/Module_B.md#b3)

B1–B2 — связи и графики. B3 — F-тест, важность в лесу, сравнение рейтингов и проверка констант. B4–B5 — функция сравнения, обучение и подбор параметров. B6–B9 — тест, перестановочная важность, ошибки и сохранение.

### План на четыре часа

| Модуль | Что сделать | Результат |
|---|---|---|
| [A · 90 мин](02_modules/Module_A.md) | Проверить цель, типы, пропуски и выбросы. Разделить данные и подготовить признаки | Отчёт и data.zip |
| [B · 90 мин](02_modules/Module_B.md) | Исследовать связи, сравнить четыре регрессора, проверить победителя на тесте | [Таблица моделей](03_housing/comparison.csv) и model.joblib |
| [C · 60 мин](02_modules/Module_C.md) | Запустить [приложение](04_streamlit/app.py), загрузить файл, проверить выгрузку | [Четыре скриншота для защиты](04_streamlit/Demo.md) и [прогнозы](03_housing/predictions.csv) |

### Перед сдачей

[Короткая проверка модулей A–C](02_modules/Checklist.md) · [Как объединять таблицы и разделять группы](01_template/Variants.md#split)

В шаблоне A и B создают отдельные архивы в папках `A/` и `B/`. Для C сначала подготовьте презентацию, затем включите BUILD_C в последней ячейке кода. Рабочий архив рядом с ноутбуком нужен для перезапуска B. Состав сдачи сверьте с условиями своего задания.

### Расширенный шаблон на экзамене

В **A1** замените FILE, TARGET, DROP, AS_CATEGORY, описание и единицы. Проверьте разделители в A2. В **B1** укажите METRIC по заданию. Переименуйте свою копию шаблона по PDF. Ссылки A, B и C открывают код по ячейкам прямо в браузере.

В **B5.1** после создания функции добавляйте модели по одной. Таблица обновляется по имени, сортируется по основной метрике и сохраняется в B5.2.

~~~python
display(add_model("Дерево 5", DecisionTreeRegressor(max_depth=5, random_state=42), select=False))
display(add_model("Моя Ridge", ridge, {"alpha": [1, 10, 100]}))
~~~

Для уже полученных прогнозов есть [функция record](01_template/Variants.md#models). [Как объяснить результаты](03_housing/REPORT.md).

### Репетиция на Housing

[Housing.csv](03_housing/Housing.csv) взят из [Housing Prices Dataset на Kaggle](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset), версия 1, лицензия CC0. В таблице 545 домов. Единица площади и валюта не уточнены.

1. В окружении с [библиотеками](requirements.txt) откройте `03_housing/Housing.ipynb` с рабочей папкой `03_housing` и выполните все ячейки. Готовые графики уже видны на GitHub.
2. По желанию выполните Experiments.ipynb после A на том же архиве. Сравните удаление и ограничение выбросов, кодирование и логарифм цели.
3. Из корня репозитория запустите `python -m streamlit run 04_streamlit/app.py` и загрузите [example.csv](03_housing/example.csv). Модель и архив создаются локально. Загружайте только собственные joblib-файлы.

В шаблоне FILE = None запускает независимый пример с пропусками и дублями. Запускайте каждый ноутбук в его папке. Приложение находит модели из обеих папок. Если доступны обе, выберите нужную в боковом меню.

[Предобработка](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html) · [Метрики](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Важность](https://scikit-learn.org/stable/modules/permutation_importance.html) · [Streamlit](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
