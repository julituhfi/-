# Машинное обучение

| Работа | Отчёт | Код | Данные |
| --- | --- | --- | --- |
| 1. Анализ данных о пассажирах «Титаника» | [DOCX](Lab01/report.docx) | [Jupyter Notebook](Lab01/titanic.ipynb) | [Titanic](Lab01/titanic_train.csv) |
| 2. Генерация и фильтрация данных в pandas | [DOCX](Lab02/report.docx) | [lab2.py](Lab02/lab2.py) | [Таблица значений функции](Lab02/data.csv) |
| 3. Линейная и гребневая регрессия | [DOCX](Lab03/report.docx) | [lab3.py](Lab03/lab3.py) | [KDD Cup 1998](Lab03/cup98LRN.txt.gz) |
| 4. Классификация состояния глаз по ЭЭГ | [DOCX](Lab04/report.docx) | [lab4.py](Lab04/lab4.py) | [EEG Eye State](Lab04/EEG%20Eye%20State.arff) |
| 5. Кластеризация временных рядов | [DOCX](Lab05/report.docx) | [l5.py](Lab05/l5.py) | [Synthetic Control](Lab05/synthetic_control.data) |
| 6. Классификация изображений одежды | [DOCX](Lab06/report.docx) | [Обучение](Lab06/train_cnn.py), [проверка](Lab06/test_cnn.py) | [Fashion-MNIST](Lab06/dataset) |

## Запуск

Установите зависимости из корня репозитория командой `python -m pip install -r requirements.txt`. Откройте папку нужной работы и запустите скрипт из неё, например `cd Lab03` и затем `python lab3.py`.

- Для первой работы откройте блокнот в Jupyter и выполните ячейки по порядку.
- Во второй работе программа заново создаёт `data.csv` и сохраняет результат фильтрации в `filtered_data.csv`.
- В третьей работе pandas читает сжатый файл напрямую. Распаковывать его не требуется.
- В шестой работе можно сразу запустить `python test_cnn.py` и выбрать изображение. Повторное обучение перезапишет [готовую модель](Lab06/cnn_model.keras).

Исходные наборы данных доступны на [сайте KDD Cup](https://kdd.org/kdd-cup/view/kdd-cup-1998), в UCI ([EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state), [Synthetic Control](https://archive.ics.uci.edu/dataset/139/synthetic+control+chart+time+series)) и в [репозитории Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
