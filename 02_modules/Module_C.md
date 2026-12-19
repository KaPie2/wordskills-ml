# Модуль C · Приложение и защита

**В репозитории** из корня выполните `python -m streamlit run 04_streamlit/app.py`. Для отдельной сдачи положите app.py и model.joblib рядом и выполните `python -m streamlit run app.py`. Используйте свой файл модели и то же окружение, что при обучении.

**Формат выхода.** Сверьте нужные имена, порядок столбцов, разделитель и единицу прогноза. В приложении выберите всю таблицу или только идентификатор и результат. Введите точное имя прогноза. ID не входит в признаки. Несколько строк на ID могут означать разные наблюдения. Если требуется один ответ на объект, заранее уточните правило агрегации и используйте его только по смыслу задачи.

**Презентация PowerPoint (.pptx или .ppt).** Подготовьте минимум четыре отдельных слайда, если это требуется в задании.

1. Приветствие с описанием набора, принципом работы модели и качеством.
2. Страница прогноза до выбора файла, обязательные поля и настройки.
3. Загруженный файл, предпросмотр строк и расчёт.
4. Открытый скачанный CSV с требуемыми полями. Покажите сохранность ID и число записей.

**Вывод по всем модулям.** «Прогнозируем … по … . После очистки осталось … строк. Разбиение … выбрано потому, что … . Из … моделей выбрана … с параметрами … . На тесте MAE … [единиц], R² … . Основной источник ошибок … . В приложении обработано … строк, выгружено … . Ограничение …». Приложите выводы с обоснованиями по каждому этапу. Проверьте реакцию на файл без одного обязательного поля.

Контроль на примере из A. При заданном ID ниже показана краткая выгрузка.

~~~python
import joblib
import pandas as pd
import numpy as np
from zipfile import ZipFile

# Самостоятельная проверка C после перерыва. Используйте только свою модель.
loaded = joblib.load("model.joblib")
id_col = loaded.get("id_col")
types = {key: str for key in loaded["cat"] + [id_col] if key}
with ZipFile("data.zip") as z:
    example = pd.read_csv(z.open("example.csv"), dtype=types, keep_default_na=False, na_values=[""])
    reference = pd.read_csv(z.open("test.csv"), dtype=types, keep_default_na=False,
                            na_values=[""], nrows=len(example))
fields = list(loaded["model"].feature_names_in_)
prediction_name = "prediction"  # замените по заданию и в интерфейсе
assert prediction_name not in example
forecast = loaded["model"].predict(example[fields])
np.testing.assert_allclose(forecast, loaded["model"].predict(reference[fields]))
output = example[[id_col]].copy() if id_col else example.copy()
output[prediction_name] = forecast
output.to_csv("predictions.csv", index=False, encoding="utf-8-sig")
display(output)
~~~

### Сборка C после подготовки слайдов

Поместите презентацию рядом с ноутбуком. Для сборки поставьте BUILD_C = True, при необходимости исправьте пути. Приложите файл модели, если он нужен для запуска и разрешён условиями. Откройте архив и проверьте его состав. Отчёт сохраняйте под требуемым номером отдельно.

~~~python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
BUILD_C = False
if BUILD_C:
    app = Path("app.py")
    if not app.exists():
        app = Path("../04_streamlit/app.py")
    slides = Path("presentation.pptx")
    files = [app, slides, Path("model.joblib")]
    assert all(f.is_file() and f.stat().st_size for f in files), "Проверьте пути к файлам"
    Path("C").mkdir(exist_ok=True)
    with ZipFile("C/data.zip", "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
        print("Сдача C:", z.namelist())
~~~

**Состав архивов.** В папке A — подготовленные таблицы и словарь. В B — данные, сравнение моделей на CV и тесте, обученный конвейер. В C после сборки — исходный код приложения, презентация и модель. Сверьте перечень с фактической выгрузкой и оставьте в отчёте только созданные файлы.
