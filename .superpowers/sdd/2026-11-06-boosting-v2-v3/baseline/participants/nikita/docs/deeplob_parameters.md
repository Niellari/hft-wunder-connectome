# Параметры DeepLOB

Схема связывает настройки YAML со слоями и формами тензоров.
Конфиги: [общая база](../notebooks/configs/models/deeplob/base.yaml),
[v2](../notebooks/configs/models/deeplob/v2.yaml),
[v3](../notebooks/configs/models/deeplob/v3.yaml).

## Схема

Ниже схема с именами параметров. Размеры показаны **для каждого инструмента отдельно**: `B` — число батчей в группе батчей PyTorch, `T` — длина чанка. В submission `B=T=1`; временная история передаётся через состояния.

![Схема слоёв и параметров DeepLOB](assets/deeplob_parameters.png)

Открыть отдельно: [PNG](assets/deeplob_parameters.png) ·
[SVG для увеличения](assets/deeplob_parameters.svg).

<details>
<summary>Исходник схемы Mermaid</summary>

```mermaid
flowchart TD
    X["input_size = 112<br/>B × T × 112"] --> P["Фиксированная перестановка<br/>Разделение: i0=52, i1=52, a=8"]
    P --> I["Каждый из i0 и i1<br/>B × 1 × T × 52"]
    P --> A["Ветка a<br/>B × T × 8"]
    I --> PR["use_projection<br/>true: отдельная обучаемая матрица 52 × 52<br/>false: Identity"]
    PR --> S1["Пространственная Conv 1 × 2, stride 1 × 2<br/>Cc = conv_channels<br/>B × Cc × T × 26"]
    S1 --> E1["early_temporal_layers = E<br/>E временных Conv 4 × 1<br/>B × Cc × T × 26"]
    E1 --> S2["Пространственная Conv 1 × 2, stride 1 × 2<br/>B × Cc × T × 13"]
    S2 --> E2["early_temporal_layers = E<br/>E временных Conv 4 × 1<br/>B × Cc × T × 13"]
    E2 --> S3["Пространственная Conv 1 × 13<br/>Ci = instrument_channels<br/>B × Ci × T × 1"]
    S3 --> L["late_temporal_layers = L<br/>L временных Conv 4 × 1<br/>B × Ci × T × 1"]
    A --> AE["auxiliary_encoder = cnn или mlp<br/>Ca = auxiliary_channels<br/>Выход: B × Ca × T × 1"]
    L --> CAT["Объединение i0 + i1 + a<br/>B × (2Ci + Ca) × T × 1"]
    AE --> CAT
    CAT --> INC["Inception: три ветки<br/>Conv 1 × 1 → Conv 3 × 1<br/>Conv 1 × 1 → Conv 5 × 1<br/>MaxPool 3 × 1 → Conv 1 × 1<br/>I = inception_channels на каждую ветку"]
    INC --> SEQ["Объединение и смена расположения осей<br/>B × T × (3I)"]
    SEQ --> R["LSTM<br/>H = hidden_size<br/>B × T × H"]
    R --> Y["Linear H → output_size = 2<br/>B × T × 2"]
    G["grouped_instruments=true<br/>Два инструмента исполняются через groups=2<br/>Веса и проекции остаются отдельными"] -.-> I
    ACT["negative_slope<br/>Коэффициент LeakyReLU после Conv<br/>и после Linear в MLP-ветке a"] -.-> S1
    ACT -.-> AE
```

</details>

## Ветка a

- `cnn`: проекция 8×8 при `use_projection=true`, ширины 8→4→2→1, те же E временных слоёв после каждого из первых двух пространственных слоёв и L после последнего; выходных каналов Ca.
- `mlp`: `Linear(8, Ca) → LeakyReLU`. Отдельных временных слоёв и отдельной проекции у неё нет.

## Значения пресетов

| Параметр | v2 | v3 |
|---|---:|---:|
| input_size / output_size | 112 / 2 | 112 / 2 |
| conv_channels (Cc) | 16 | 16 |
| instrument_channels (Ci) | 32 | 32 |
| auxiliary_channels (Ca) | 16 | 16 |
| inception_channels (I) | 64 | 32 |
| hidden_size (H) | 64 | 64 |
| early_temporal_layers (E) | 0 | 0 |
| late_temporal_layers (L) | 2 | 1 |
| auxiliary_encoder | cnn | mlp |
| use_projection | true | true |
| grouped_instruments | true | true |
| negative_slope | 0.01 | 0.01 |

## Настройка

`input_size=112` и `output_size=2` фиксированы текущим контрактом модели. Остальные значения можно менять для нового обучения в пределах описанных в YAML ограничений. `_target_` выбирает класс `hft.models.deeplob.DeepLOBModel`, отдельному слою он не соответствует. Начальная матрица каждой включённой проекции — единичная. Временные Conv и pooling причинные; T сохраняется.

Источник: [обсуждение в PR №9](https://github.com/NIKITA420240/wunder-connectome/pull/9#issuecomment-6397819797).
