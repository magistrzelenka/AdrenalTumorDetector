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
4. После монтирования файлы обычно лежат в `/kaggle/input/ct-adrenal-mephi/kaggle/`.
5. Загрузите `notebooks/train_diagnosis_ovr.ipynb` и выполните все ячейки.

Ноутбук сам ищет `instances.csv` в `/kaggle/input/ct-adrenal-mephi` и во вложенном `kaggle/`. Артефакты на Kaggle пишутся в `/kaggle/working/artifacts/`.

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

Ноутбук последовательно обучает все 8 моделей и сохраняет веса и метрики в `artifacts/`.
