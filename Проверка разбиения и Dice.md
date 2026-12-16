# Проверка разбиения и повторный расчёт Dice

## Разбиение 45/9/18 подтвердилось

В манифесте 72 уникальных идентификатора. Для разработки выделено 45 записей, для валидации — 9, для отложенного теста — 18. Пересечений по идентификаторам между группами нет. Список из 45 записей разработки совпадает со списком обучения в конфигурации U-Net. В каждой из девяти групп «плотность × отношение сигнала к шуму» сохраняется соотношение 5/1/2. [Манифест разбиения](<Пилот A/configs/synthetic_split.csv>) · [Конфигурация обучения](<Пилот A/результаты/unet/training_config.json>)

## Dice совпал после повторного запуска на исходных кадрах

Оба алгоритма заново обработали одни и те же девять валидационных записей, по 30 кадров в каждой. Предсказанные маски сравнили с эталонными. Для классического алгоритма использовали порог 4,5, для U-Net — сохранённые веса и фиксированный порог 0,65. Запуск выполнили на CPU под Windows с PyTorch 2.15.0. Дополнительный экспорт иллюстраций разработки был отключён при повторном прогоне.

| Запись | Dice · классический, порог 4,5 | Dice · U-Net, порог 0,65 |
|---|---:|---:|
| S0005 | 0,751260 | 0,909562 |
| S0009 | 0,704127 | 0,917435 |
| S0021 | 0,729440 | 0,945672 |
| S0025 | 0,801539 | 0,916573 |
| S0039 | 0,761983 | 0,926834 |
| S0047 | 0,688676 | 0,935854 |
| S0055 | 0,812980 | 0,911057 |
| S0060 | 0,785416 | 0,923637 |
| S0065 | 0,820518 | 0,933894 |
| **Среднее по записям** | **0,761771** | **0,924502** |

Dice и попиксельные счётчики TP, FP и FN совпали с сохранённой оценкой во всех 18 строках. U-Net показала более высокий Dice на каждой из девяти записей, а средний прирост составил 0,162731. Это результат на валидационной выборке. [Сохранённые метрики для сверки](<Пилот A/результаты/unet/validation_metrics.csv>) · [Разбор пропусков S0025 и S0055](<Разбор пропусков S0025 и S0055.md>)

## Как повторить прогон в PowerShell на Windows

Откройте PowerShell в корне репозитория. Положите девять ZIP из таблицы в `Датасеты/filament-synth-0.1`. Для U-Net используются сохранённые `unet.pt` и `training_config.json` из `Пилот A/результаты/unet`. [Подготовка данных](DATA.md)

Создайте окружение на Python 3.13 с версиями пакетов повторного прогона и подготовьте выходную папку.

```powershell
$runDir = 'Пилот A/прогоны/dice-windows'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
py -3.13 -m venv "$runDir/.venv"
$python = Join-Path $runDir '.venv/Scripts/python.exe'
& $python -m pip install numpy==2.5.4 scipy==1.18.1 Pillow==12.2.0 tifffile==2024.8.30 torch==2.15.0
Set-Content -LiteralPath "$runDir/examples-empty.csv" -Value 'record' -Encoding ascii
```

Запустите следующий блок в том же окне. Скрипту оценки нужен аргумент `--examples`, поэтому передаём CSV с одним заголовком. В этом запуске заменяем только функцию `render_examples` на пустую. Это отключает экспорт окон из набора разработки и позволяет выполнить расчёт с девятью ZIP валидации. Сам скрипт оценки остаётся в репозитории в исходном виде.

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("Пилот A") / "src"))
import evaluate_unet

def skip_development_illustrations(*args, **kwargs):
    print("Skipped the optional development illustrations.", flush=True)

evaluate_unet.render_examples = skip_development_illustrations
run_dir = Path("Пилот A") / "прогоны" / "dice-windows"
sys.argv = [
    "evaluate_unet.py",
    "--synthetic-dir", "Датасеты/filament-synth-0.1",
    "--split", "Пилот A/configs/synthetic_split.csv",
    "--examples", str(run_dir / "examples-empty.csv"),
    "--model-dir", "Пилот A/результаты/unet",
    "--output", str(run_dir),
    "--threshold", "0.65",
    "--device", "cpu",
]
evaluate_unet.main()
'@ | & $python -
```

Проверьте `Global threshold: 0.65` в консоли и средние Dice в `summary.csv`. В `paired_dice.csv` будут значения по девяти записям. Ожидаемые средние — **0,761771** для классического метода и **0,924502** для U-Net. [CSV повторного прогона](<Пилот A/результаты/проверка-дениса/paired_dice.csv>)
