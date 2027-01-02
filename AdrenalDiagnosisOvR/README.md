# AdrenalDiagnosisOvR

Бинарные классификаторы диагнозов надпочечников на КТ. Этот каталог лежит внутри `AdrenalTumorDetector` и не меняет каскад фенотип → диагноз.

## Задача

Для каждой метки диагноза обучается своя модель `torchvision.models.video.r3d_18`: опухоль **принадлежит** этому диагнозу или **нет**. Это one-vs-rest: восемь независимых бинарных классификаторов.

Фенотипы (`benign` / `indeterminate` / `malignant`) в обучении не используются.

Для модели диагноза `D` метка равна 1, если `diagnosis == D`, иначе 0. Все остальные диагнозы, включая `indeterminate`, идут в отрицательный класс.

Инстансы с пустой маской (`mask_voxels == 0`) исключаются. Все доступные фазы одного очага считаются отдельными примерами. Patient-level split берётся из CSV, утечки по пациенту нет.

## Данные

Датасет: [CT_adrenal_mephi](https://www.kaggle.com/datasets/kukhtikov8/ct-adrenal-mephi)

В архиве каталог `kaggle/`:

```
kaggle/
├── instances.csv
├── patients.csv
├── README.md
└── videos/
    └── <folder>/
        ├── *.mp4                  # сканы, обычно 160×512×512
        └── <lesion_id>_<phenotype>_<diagnosis>/
            └── *_MASK_*.mp4       # маски радиологов
```

`instances.csv`: `instance_id`, `lesion_id`, `patient_id`, `folder`, `split`, `phase`, `diagnosis`, `phenotype`, `scan_mp4`, `mask_mp4`, `mask_voxels`, …

Пути в CSV относительные, например `videos/001/ID1_ARTERIAL_SE6.mp4`. Маски бинаризуются порогом `>= 128`. Данные в этот репозиторий не копируются.

Число инстансов (очаг × фаза):

| Диагноз | Инстансов |
|---------|-----------|
| `adenoma` | 153 |
| `nodular_hyperplasia` | 91 |
| `cyst` | 48 |
| `myelolipoma` | 45 |
| `neurogenic` | 18 (5 пациентов; метрики будут шумными) |
| `pheochromocytoma` | 244 |
| `carcinoma` | 121 |
| `indeterminate` | 129 |

Split seed 42: train 122 / val 41 / test 42 пациента.

## Как подключить датасет на Kaggle

1. Создайте notebook и включите GPU.
2. Справа откройте **Add Input**.
3. Найдите `CT_adrenal_mephi` / `kukhtikov8/ct-adrenal-mephi` и добавьте датасет.
4. После монтирования файлы обычно лежат в `/kaggle/input/ct-adrenal-mephi/kaggle/` или `/kaggle/input/datasets/kukhtikov8/ct-adrenal-mephi/kaggle/`.
5. Загрузите `notebooks/train_diagnosis_ovr.ipynb` и выполните все ячейки.

Ноутбук сам ищет `instances.csv` у `kukhtikov8/ct-adrenal-mephi`. Артефакты на Kaggle пишутся в `/kaggle/working/artifacts/`.

## Один диагноз за сессию

По умолчанию ноутбук учит только `adenoma`. Так безопаснее для лимита RAM сессии Kaggle.

В первой кодовой ячейке:

```python
TRAIN_DIAGNOSIS = "adenoma"   # любой из 8 диагнозов
# TRAIN_DIAGNOSIS = "cyst"
# TRAIN_DIAGNOSIS = "all"     # все 8 подряд, только если сессия выдерживает
RESUME = True
```

То же можно задать переменной окружения `ADRENAL_TRAIN_DIAGNOSIS`. Несколько диагнозов через запятую: `adenoma,cyst`.

`BATCH_SIZE = 4`, `pin_memory` выключен. После проверки одного инстанса `sample_scan` и `sample_mask` удаляются. После каждого диагноза модель снимается с памяти.

## Как продолжить после обрыва ядра

После каждой эпохи пишутся:

- `artifacts/models/r3d18_<diagnosis>_last.pth` — веса, optimizer, номер эпохи, patience, history
- `artifacts/models/r3d18_<diagnosis>_best.pth` — лучший val F1 положительного класса
- `artifacts/metrics/<diagnosis>_history.json` — loss, val-метрики, RAM/VRAM

`RESUME = True` по умолчанию. Если last-checkpoint есть в `artifacts/models/`, обучение продолжается со следующей эпохи.

На Kaggle `/kaggle/working` пропадает вместе с сессией. Чтобы продолжить в новой сессии:

1. Сохраните output предыдущего notebook version.
2. Добавьте этот output через **Add Input**.
3. Снова добавьте датасет `kukhtikov8/ct-adrenal-mephi`.
4. Запустите ноутбук с тем же `TRAIN_DIAGNOSIS`. Он найдёт `r3d18_<diagnosis>_last.pth` во входе.

Можно указать каталог явно: `ADRENAL_RESUME_DIR=/kaggle/input/<saved-output>/artifacts/models`.

Чтобы начать диагноз заново, удалите его last/best checkpoint или задайте `ADRENAL_RESUME=0`.

Финальные val/test и confusion matrix считаются с `*_best.pth`, не с последней эпохи.

## Состав каталога

```
AdrenalDiagnosisOvR/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── train_diagnosis_ovr.ipynb
```

Локальные артефакты пишутся в `AdrenalDiagnosisOvR/artifacts/` и в git не входят.

## Установка

Из каталога `AdrenalDiagnosisOvR/`:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Как запустить ноутбук локально

Путь к данным:

- `ADRENAL_KAGGLE_DIR` или `DATA_DIR` — каталог с `instances.csv` или его родитель
- локально: `C:\Users\kkukh\CursorProjects\CT_mephi_newdata\data\kaggle`

```bash
jupyter notebook notebooks/train_diagnosis_ovr.ipynb
```

Либо без UI:

```bash
jupyter nbconvert --to notebook --execute notebooks/train_diagnosis_ovr.ipynb --output train_diagnosis_ovr.executed.ipynb
```
