# WordSkills · Регрессия

**[Шаблон для экзамена](Шаблон.ipynb)** · [Решение на Kaggle с графиками](Housing.ipynb) · [Варианты обработки](Variants.md) · [Сравнение экспериментов](Experiments.ipynb)

| Модуль | Что сделать | Результат |
|---|---|---|
| [A · 90 мин](Module_A.md) | Проверить цель, типы, пропуски и выбросы. Разделить данные и подготовить признаки | Отчёт и data.zip |
| [B · 90 мин](Module_B.md) | Исследовать связи, сравнить четыре регрессора, проверить победителя на тесте | [Таблица моделей](comparison.csv) и model.joblib |
| [C · 60 мин](Module_C.md) | Запустить [приложение](app.py), загрузить файл, проверить выгрузку | [Четыре скриншота для защиты](Demo.md) и [прогнозы](predictions.csv) |

### Завтра на экзамене

В **A1** замените FILE, TARGET, DROP, AS_CATEGORY, описание и единицы. Проверьте разделители в A2. В **B1** укажите METRIC по заданию. Переименуйте свою копию шаблона по PDF. Ссылки A, B и C открывают код по ячейкам прямо в браузере.

В **B4.2** после создания функции добавляйте модели по одной. Таблица обновляется по имени, сортируется по основной метрике и сохраняется в B4.3.

~~~python
display(add_model("Дерево 5", DecisionTreeRegressor(max_depth=5, random_state=42), select=False))
display(add_model("Моя Ridge", ridge, {"alpha": [1, 10, 100]}))
~~~

Для уже полученных прогнозов есть [функция record](Variants.md#models). [Как объяснить результаты](REPORT.md).

### Репетиция на Housing

[Housing.csv](Housing.csv) взят из [Housing Prices Dataset на Kaggle](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset), версия 1, лицензия CC0. В таблице 545 домов. Единица площади и валюта не уточнены.

1. В окружении с [библиотеками](requirements.txt) откройте Housing.ipynb рядом с CSV и выполните все ячейки. Готовые графики уже видны на GitHub.
2. По желанию выполните Experiments.ipynb после A на том же архиве. Сравните удаление и ограничение выбросов, кодирование и логарифм цели.
3. Выполните в терминале `python -m streamlit run app.py` и загрузите [example.csv](example.csv). Модель и архив создаются локально. Загружайте только собственные joblib-файлы.

В шаблоне FILE = None запускает независимый пример с пропусками и дублями. У двух ноутбуков одинаковые имена выходных файлов. Запускайте их в разных папках или сохраняйте результаты перед новой тренировкой.

[Предобработка](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html) · [Метрики](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Важность](https://scikit-learn.org/stable/modules/permutation_importance.html) · [Streamlit](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
