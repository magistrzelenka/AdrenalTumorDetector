# AdrenalDiagnosisOvR

Бинарные классификаторы диагнозов надпочечников на КТ. Этот каталог лежит внутри `AdrenalTumorDetector` и не меняет каскад фенотип → диагноз.

## Задача

Для каждой метки диагноза обучается своя модель `torchvision.models.video.r3d_18`: опухоль **принадлежит** этому диагнозу или **нет**. Это one-vs-rest: восемь независимых бинарных классификаторов.

Фенотипы (`benign` / `indeterminate` / `malignant`) в обучении не используются.

Для модели диагноза `D` метка равна 1, если `diagnosis == D`, иначе 0. Все остальные диагнозы, включая `indeterminate`, идут в отрицательный класс.

Инстансы с пустой маской (`mask_voxels == 0`) исключаются. Все доступные фазы одного очага считаются отдельными примерами. Patient-level split берётся из CSV, утечки по пациенту нет.

## Диагнозы

Источник данных: `CT_mephi_newdata/data/kaggle` — маски радиологов, `instances.csv`, готовый patient-level split seed 42 (train 122 / val 41 / test 42). Данные в этот репозиторий не копируются.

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

## Состав каталога

```
AdrenalDiagnosisOvR/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── train_diagnosis_ovr.ipynb
```

Артефакты обучения пишутся в `AdrenalDiagnosisOvR/artifacts/` и в git не входят:

- `artifacts/roi_cache/`
- `artifacts/models/r3d18_<diagnosis>_best.pth`
- `artifacts/metrics/<diagnosis>.json`
- сводная таблица по всем диагнозам

## Установка

Из каталога `AdrenalDiagnosisOvR/`:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

В корневом `requirements.txt` каскада уже есть torch, torchvision, opencv, numpy, pandas и scikit-image. Для ноутбука дополнительно нужны scikit-learn, matplotlib, tqdm и jupyter — они перечислены в `AdrenalDiagnosisOvR/requirements.txt`.

## Как запустить ноутбук

Путь к данным:

- локально: `C:\Users\kkukh\CursorProjects\CT_mephi_newdata\data\kaggle`
- переменные окружения `ADRENAL_KAGGLE_DIR` или `DATA_DIR`, если Windows-путь недоступен
- на Kaggle: поиск `instances.csv` в `/kaggle/input`

Запуск из `AdrenalDiagnosisOvR/`:

```bash
jupyter notebook notebooks/train_diagnosis_ovr.ipynb
```

Либо без UI:

```bash
jupyter nbconvert --to notebook --execute notebooks/train_diagnosis_ovr.ipynb --output train_diagnosis_ovr.executed.ipynb
```

Ноутбук последовательно обучает все 8 моделей и сохраняет веса и метрики в `artifacts/`.
