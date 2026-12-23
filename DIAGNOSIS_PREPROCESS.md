# Препроцессинг диагноза и новые веса `stage2_malignant.pth`

Модели диагноза учились на ROI **100×100** с `/255`, клиппингом по train-перцентилям и z-score по объёму. Модуль после маски уже получал 100×100, но затем растягивал кадр до **112×112** и только делил на 255. Из‑за этого новый `stage2_malignant.pth` на полном пайплайне схлопывался в один класс: все предсказанные Malignant уходили в карциному.

## Что изменено

- Заменены веса [`model_files/stage2_malignant.pth`](model_files/stage2_malignant.pth): чекпоинт MedicalNet ResNet-18 с головой на 2 класса, 104/104 тензора.
- В [`nnmodel/settings.py`](nnmodel/settings.py) зафиксированы размер диагноза `(100, 100)` и клиппинг:
  - malignant: `p_low=1.359e-08`, `p_high=0.788`
  - benign: `p_low=1.359e-08`, `p_high=0.859`
- [`ClassificationModel.prepare_roi_tensor`](nnmodel/models/ClassificationModel.py) больше не ресайзит до 112×112. Вход диагноза: 100×100, `/255`, clip, z-score, clamp `[-5, 5]`.
- [`CTModel.predict`](nnmodel/CTModel.py) передаёт фенотип в `prepare_roi_tensor`, чтобы выбрать клиппинг ветки.
- Тесты в [`tests/test_classification.py`](tests/test_classification.py) проверяют форму `(1, 1, 53, 100, 100)` и z-score.

Клиппинг посчитан по train-сплиту seed=42:

- malignant: `video_mask_mult_mal (1).npy` + `diagnosis_malignant.npy`
- benign: `video_mask_mult_ben (1).npy` + `diagnosis_benign.npy`

## Проверка

Изолированный val `stage2_malignant` на trainpack, без YOLO и фенотипа:

- препроцессинг обучения: **F1-macro=0.790**, accuracy=0.810, матрица `[[16, 7], [5, 35]]` — как в чекпоинте
- старый вход модуля 112×112 + `/255`: F1-macro=0.267, все 63 случая → карцинома

Полный `CTModel` на тех же 50 стратифицированных случаях (`seed=42`):

| Метрика | До правки | После правки |
|---|---|---|
| Детекция | 50/50 | 50/50 |
| Фенотип | 42/50 | 42/50 |
| Стадия 2, GT Malignant и фенотип верный | 6/20 | 11/20 |
| Феохромоцитома | 0/16 | 8/16 |
| Карцинома | 6/8 | 3/8 |
| Диагноз end-to-end | 20/49 | 22/49 |
| Аденома | 9/9 | 5/9 |

`pytest tests/ -v`: 36 passed.

Полный пайплайн всё ещё ниже изолированных 0.79: обучение шло на trainpack ROI, модуль использует YOLO-маски.
