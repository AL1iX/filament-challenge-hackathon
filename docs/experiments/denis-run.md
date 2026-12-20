# Воспроизведение экспериментов Дениса

Все команды выполняются в PowerShell из корня ветки `research/denis-filaments`. Проверено на Windows, CPU, Python 3.13.7, NumPy 2.5.4, SciPy 1.18.1, Pillow 12.2.0, tifffile 2024.8.30, scikit-image 0.26.0 и PyTorch 2.15.0+cpu. Нужен Git с доступом к коммиту Егора. В опубликованной ветке сохранены исходники, таблицы и небольшие иллюстрации. Веса A уже есть в main. Веса B нужны только для запуска на TIFF.

## Быстрая сверка без исходных видео

Скрипт [denis_verify.py](../../Пилот%20A/experiments/denis_verify.py) повторно сопоставляет сохранённые координаты с разметкой Егора через максимальное паросочетание, проверяет статистику A по пиксельным счётчикам и записывает `docs/experiments/denis-paired.csv`. Используйте обычный запуск Python без `-O`. При наличии объекта `cab43f8` первый шаг с Git можно пропустить.

```powershell
git fetch origin feature/track-b-intersections
$pin = 'cab43f80f81e98c8a1b4a7df213105934687f6b5'
git rev-parse --verify "$pin^{commit}"
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install numpy==2.5.4 scipy==1.18.1
& $py 'Пилот A/experiments/denis_verify.py'
```

## Повторное сравнение

Для расчёта на исходных кадрах потребуются только архивы `S0001 S0018 S0053 S0067` и `S0005 S0009 S0021 S0025 S0039 S0047 S0055 S0060 S0065` в `Датасеты/filament-synth-0.1`. В [списке входов](../../Пилот%20A/experiments/denis_inputs.py) проверяются ID, разбиение и хеши. Веса и исходные записи берутся из проекта. Кэш масок создаётся один раз. В повторном запуске пропустите `crossing_masks.py`, если кэш уже существует. Каждому новому прогону задайте новый каталог вывода.

```powershell
& $py -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install pillow==12.2.0 tifffile==2024.8.30 scikit-image==0.26.0
$env:OPENBLAS_NUM_THREADS = '1'
$run = 'Пилот A/прогоны'
$exp = 'Пилот A/experiments'
& $py "$exp/crossing_masks.py" --synthetic-dir 'Датасеты/filament-synth-0.1' --output "$run/crossings-v1-masks"
& $py "$exp/denis_mask.py" --output "$run/check-mask"
& $py "$exp/denis_compare.py" --output "$run/check-fusion"
& $py "$exp/denis_rescue.py" --output "$run/check-rescue"
& $py "$exp/denis_fragments.py" --output "$run/check-fragments"
```

Сверьте `summary.csv` и `records.csv` в каждом каталоге с [масками](denis-mask-results/summary.csv), [основным сравнением B](denis-fusion-results/summary.csv), [возвратом слабых точек](denis-rescue-results/summary.csv) и [фрагментами](denis-fragments-results/summary.csv). Для B команды читают через Git исходные таблицы и два модуля оценки зафиксированной версии Егора. Точки Static берутся из предсказаний на тех же кадрах. Сеть B во время этого сравнения заново не обучается и не запускается. Программа [denis_examples.py](../../Пилот%20A/experiments/denis_examples.py) строит иллюстрации по опубликованным CSV в `docs/experiments`. Тест фрагментов использует координаты из [первого прогона A + B → C](track-abc-report.md).

## Демонстрация на одном TIFF

Для нового файла A достаточно `denis_predict.py` и весов Егора. Для B подготовьте отдельную копию программы Static. Она не меняет ни ветку, ни файлы Егора. Для самопроверки `denis_smoke.py` создаёт пятикадровый пример, запускает три команды и проверяет TIFF и CSV.

```powershell
$stage = "$run/static-for-denis"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
git archive --format=zip -o "$stage/runtime.zip" $pin -- 'Пилот B/static/src' 'Пилот B/static/configs/static.json' 'Пилот B/static/weights/static.pt'
Expand-Archive -LiteralPath "$stage/runtime.zip" -DestinationPath $stage
$static = "$stage/Пилот B/static"
& $py "$exp/denis_smoke.py" --static $static
```

Для своей записи укажите путь в `$raw`. В сравнении B используются исходные маски Егора, чтобы влияние изменений A и B не смешивалось. Укажите новые имена для выходных файлов при повторе.

```powershell
$raw = 'Датасеты/real-motility-assay/motility_assay_sequence_01.tif'
& $py "$exp/denis_predict.py" --input $raw --output "$run/denis-a.tif"
& $py 'Пилот A/src/cuda_unet.py' predict --input $raw --output "$run/egor-a.tif" --weights 'Пилот A/результаты/finetune/control/best.pt' --threshold 0.60 --tta --recover --device cpu
& $py "$static/src/predict.py" --device cpu --input $raw --record demo --output "$run/static.csv"
& $py "$exp/denis_fusion.py" --raw $raw --mask "$run/egor-a.tif" --static "$run/static.csv" --record demo --method filtered_gap --output "$run/denis-fused.csv"
& $py "$exp/denis_fusion.py" --raw $raw --mask "$run/egor-a.tif" --static "$run/static.csv" --record demo --method denis --output "$run/denis-only.csv"
& $py "$exp/denis_rescue.py" --raw $raw --mask "$run/egor-a.tif" --static $static --output "$run/denis-rescue.csv"
```

Выход A — бинарный TIFF, 0 и 1. Выход B — `record,frame,x,y`, нумерация с нуля. В режиме `denis` координаты получаются из изображения и маски независимо от Static. Общая команда читает таблицу Static для параллельных вариантов, можно передать только заголовок `record,frame,x,y,score`. В режиме `rescue` ID берётся из имени TIFF. Для реального видео нет эталона, по нему можно оценить видимые дефекты, но нельзя посчитать проверенный Dice или F1.
