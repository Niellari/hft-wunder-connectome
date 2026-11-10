# Ревью M4: нелинейные residual-головы

Дата: 2026-11-09. Reviewer: `gpt-6-luna high`. Объект: [`M4 design`](../specs/2026-11-09-M4-nonlinear-heads-design.md) и [`M4 plan`](../plans/2026-11-09-M4-nonlinear-heads.md). Итог: **PASS для узкого posthoc-пакета после уточнений**. Это дизайн-ревью, не запуск и не подтверждение качества модели.

Подтверждено:

- Общий residual target, scorer weights, clipping, статические prefix-100 inputs, train-only transforms, row99 и suffix scoring заданы последовательно.
- Известная база split champion — неизвестная; спецификация прямо запрещает утверждать held-out sequence generalization, независимую валидацию или predictor quality. Разрешён только сравнительный retrospective conditional анализ на frozen cache.
- Fold manifest наследуется от M3; folds по целым `seq_ix`, не временные, зависимость групп неизвестна.
- Пять кандидатных форм и фиксированные параметры, единственный inner-only выбор общего shrinkage `alpha`, фиксированный sampling и MLP weighted-resampling описаны до запуска.
- MoE использует нормированный weighted-mean loss с явными штрафуемыми параметрами. MLP/MoE получают fold-only масштабированные inputs; spline extrapolation, bias и interaction columns зафиксированы.
- Ресурсный предел: 200 последовательных fits, 4 GiB RSS, 4 часа, chunked evaluation, MLP 60 epochs. Превышение завершает пакет как incomplete; неполное сравнение не ранжируется.
- Outer results только описательные; winner по ним не выбирается.

Первичный reviewer audit отметил отсутствие provenance base predictions и недоопределённость конфигов/objective/ресурсов. Они разрешены честным ограничением claim и последующими спецификациями. Проверено существующими файлами: H15/VALID и champion split ранее использовались неизвестным образом; train ancestry champion не восстановлен. Поэтому результаты M4 не будут held-out assessment.

Измерения, обучение, реализация и код-ревью не выполнялись. Для запуска требуется явное пользовательское утверждение именно этого пакета.
