# WordSkills · Регрессия за 4 часа

**[Открыть Report_13.ipynb](Report_13.ipynb)** · [Примеры выводов](REPORT.md)

| Модуль | Что делаем | Что получаем |
|---|---|---|
| [A · 90 мин](Module_A.md) | Загружаем таблицы, проверяем цель, пропуски и повторы, делим выборку, исследуем выбросы и готовим признаки | Отчёт, data.zip и example.csv |
| [B · 90 мин](Module_B.md) | Строим графики, проверяем связи, отбираем признаки, сравниваем Ridge, дерево и лес, анализируем ошибки | Метрики, выводы и model.joblib |
| [C · 60 мин](Module_C.md) | Запускаем [app.py](app.py), загружаем файл и проверяем прогнозы | predictions.csv и четыре скриншота |

**На экзамене** откройте ссылку нужного модуля для просмотра кода без скачивания. Каждый блок Python — одна ячейка. Сверьте имена файлов и требования с PDF.

1. В **A1** укажите FILE, TARGET, DROP, описание и единицы. Проверьте разделитель CSV и коды категорий. В A2 посмотрите имена столбцов. Сохраните копию после A6.
2. В **B1** выберите METRIC по заданию. По умолчанию MAE. Если ядро перезапустилось, положите data.zip рядом с ноутбуком и начните с B1.
3. Для **C** положите app.py рядом с model.joblib и выполните `python -m streamlit run app.py`. Проверьте example.csv.

**Для тренировки** оставьте FILE = None и выполните ноутбук целиком. Он создаст пример про квартиры без скачивания данных. Новый запуск заменяет учебные файлы. Смените номер 13 и заполните выводы своими результатами.

[Соединение таблиц](https://pandas.pydata.org/docs/reference/api/pandas.merge.html) · [Предобработка](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html) · [Метрики](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Важность](https://scikit-learn.org/stable/modules/permutation_importance.html) · [Streamlit](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
