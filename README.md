# Системи штучного інтелекту · Варіант 10

Вихідний код семи лабораторних робіт та розрахунково-графічної роботи. Кожне посилання відкриває папку з програмами відповідної роботи.

| Робота | Завдання | Порядок запуску |
|---|---|---|
| [ЛР №1](lab_1/code) | Аналіз економічності автомобілів | main.py, distributions.py |
| [ЛР №2](lab_2/code) | Класифікація вин та XGBoost | main.py |
| [ЛР №3](lab_3/code) | Конвеєр підготовки ознак EPA | main.py, year2019.py |
| [ЛР №4](lab_4/code) | Кластеризація діамантів і пошук аномалій | main.py |
| [ЛР №5](lab_5/code) | Порівняння трьох режимів навчання CNN | main.py |
| [ЛР №6](lab_6/code) | ResNet-18, YOLOE та YOLO26n | Див. нижче |
| [ЛР №7](lab_7/code) | Іронія в твітах, TF-IDF, E5 та пошук | main.py, baseline.py, review_search.py |
| [РГР](lab_RGR/code) | Локальний агент служби доставки | main.py, check.py |

## Умови відтворення

Код виконано на Windows із Python 3.12. Для перегляду програм достатньо відкрити їх на GitHub. Репозиторій містить лише вихідний код та інструкцію. Для запуску створіть поруч із кожною папкою code каталоги data, plots і results. Встановіть бібліотеки з імпортів відповідної роботи. Для ЛР №6 потрібна CUDA.

- ЛР №1 і №4 використовують [mpg.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv) і [diamonds.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv) у відповідних папках data. ЛР №2 завантажує Wine з пакета scikit-learn.
- Для ЛР №3 розпакуйте [архів EPA](https://raw.githubusercontent.com/mattharrison/datasets/master/data/vehicles.csv.zip) до data/vehicles.csv.
- У ЛР №5 і №6 замініть D:/Temp/Zadumin_AI10 на шлях до своєї папки даних. Для ЛР №5 у ній має бути [архів Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) з назвою chest.zip.
- Для ЛР №6 у спільній папці потрібні [PathMNIST 64](https://zenodo.org/records/10519652/files/pathmnist_64.npz) та розпакований [carparts-seg](https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip) із папками images, labels та carparts-seg.yaml. У lab_6/data розмістіть ваги ResNet-18 ImageNet як resnet18.pth та файли Ultralytics yolo26n.pt, yoloe-26s-seg.pt і mobileclip2_b.ts.
- Для ЛР №7 у data потрібні train.parquet і test.parquet з [tweet_eval/irony](https://huggingface.co/datasets/cardiffnlp/tweet_eval/tree/main/irony), а також tokenizer.json та onnx/model.onnx із [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) без вкладеної папки onnx.
- Для РГР запустіть llama-server на 127.0.0.1, порт 18891, з [Qwen2.5-0.5B-Instruct GGUF Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF). Скрипт створює тестову базу SQLite. Імена й номери клієнтів тестові.

### Послідовність команд для ЛР №6

```powershell
python lab_6/code/main.py
python lab_6/code/detect.py plain prompt
python lab_6/code/inspection.py plain
python lab_6/code/detect.py train
python lab_6/code/detect.py tuned
python lab_6/code/inspection.py tuned
python lab_6/code/summary.py
```

## Додаткові експерименти

Після базових команд виконайте experiment.py у папці відповідної роботи. Для графіків та оцінок застосовано NumPy, pandas, SciPy, Matplotlib, seaborn і scikit-learn. Додаткові модулі виконуються в такому порядку.

| Робота | Скрипти після основного досліду |
|---|---|
| 1 | experiment.py обчислює квартилі, групові статистики та часткові кореляції. |
| 2 | experiment.py перевіряє масштабування, криву навчання та перестановочну важливість. |
| 3 | experiment.py і residuals.py порівнюють набори факторів, часове перенесення та залишки. |
| 4 | experiment.py і validation.py перевіряють стійкість і рейтинг нульових вимірів на всьому наборі. |
| 5 | experiment.py відновлює моделі з results. repeat.py повторює навчання у тимчасовій папці. uncertainty.py оцінює інтервали. |
| 6 | Скопіюйте runs/parts_fast/weights/best.pt з каталогу даних до lab_6/results/best.pt. Запустіть experiment.py та examples.py. |
| 7 | experiment.py порівнює прогнози на однакових рядках. masking.py оцінює вплив явних тегів. |
| РГР | experiment.py і probes.py запускають сервер самостійно. Попередньо звільніть порт 18891. |

Для РГР необхідні requests, psutil, локальний llama-server для Windows і ваги Qwen2.5 Instruct Q4_K_M у lab_RGR/data. Файли qwen.gguf і qwen15.gguf відповідають моделям 0.5B та [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Шлях до llama-server.exe можна встановити у змінній середовища LLAMA_SERVER. Скрипт planning.py порівнює збережений перший прогін results/initial_probes.csv та results/probes.csv. Щоб відтворити перший прогін, у тимчасовій копії замініть у функції agent розпізнавання одиниць на попередню реалізацію з [початкового коміту](https://github.com/designerpromax/sshi-variant-10/blob/10fe2d9/lab_RGR/code/main.py), зберігаючи перевірку __name__. Запустіть probes.py, збережіть результат як initial_probes.csv, поверніть поточну функцію й повторіть probes.py. Дані тестів синтетичні.
