# Какие вычислительные backend действительно проверены?

## Коротко

Это технические preflight, а не измерения качества моделей. CatBoost GPU был проверен на реальном F0 smoke и остаётся доступным. LightGBM GPU в Windows не был собран с OpenCL GPU; в WSL CUDA-library прошла синтетический smoke, но реальный F0 runner segfault-ится до чтения данных. Поэтому у LightGBM нет допустимой скорости или quality baseline.

## CatBoost GPU

На NVIDIA GTX 1650 (4 096 MiB) проверен реальный F0-protocol: 16 train batches по 4 096 равномерно выбранных post-warm-up строк, 4 независимых dev batches со всеми допустимыми строками, seed 42. Артефакты включали manifest, две `.cbm` модели и row-aligned dev predictions вне Git. Это smoke, не сравнение feature families: не запускались полный matrix, MLP, selection и protected holdout.

Измеренный preflight подтверждает возможность CatBoost GPU fit и сохранения артефактов. Его короткие timings не масштабируются автоматически на полные серии: они исключают feature generation, ширины F1–F4, I/O и feature-specific VRAM. Исторический runner удалён вместе с legacy tree; факт проверки сохранён здесь и в ignored `outputs/hft_micro/catboost_gpu_preflight_v2/`.

## LightGBM GPU: Windows OpenCL

На том же реальном F0 smoke PyPI LightGBM 4.7.0 с `device_type="gpu"` завершился до первого boosting round:

```text
GPU Tree Learner was not enabled in this build.
Please recompile with CMake option -DUSE_GPU=1
```

GPU была видна и простаивала (4 096 MiB, 0 MiB in use), но не было ни GPU model, ни valid fit time. CPU-часть чтения 65 536 train + 79 604 dev строк и двух `Dataset.construct()` заняла 1.260 s; это только нижняя граница, не forecast GPU серии. Никакой CPU LightGBM series не запускался, временная зависимость была удалена из lockfile.

## LightGBM CUDA: WSL

Проверялись две WSL-конфигурации. Первоначально в Ubuntu отсутствовали `nvcc`, CMake и доступный без интерактивной авторизации Toolkit; пользовательский CUDA wheel содержал runtime/headers, но не компилятор. После установки CUDA 12.6, GCC/G++ 13 и CMake source build v4.7.0 сначала блокировался несовместимостью CUDA math headers и Ubuntu 26.04 libc.

В отдельной Ubuntu-24.04 среде затем был собран LightGBM 4.7.0 CUDA (`CUDAARCHS=75`, GTX 1650, shared NCCL). Синтетический 2 048×16 `float32` smoke выполнил 8 rounds и дал finite predictions (`SMOKE_OK`); второй 1 024×16 logger smoke тоже прошёл. Это подтверждает library path, но не F0 pipeline.

Реальный ограниченный F0 benchmark (16 train batches × 4 096 rows, 4 dev batches, 112 F0 features, 40 rounds) дважды падал в `lightgbm.train()`/`Booster.__init__` до чтения F0 arrays, cache, model, predictions или timing artifacts. Были проверены explicit `gpu_device_id=0` и удаление concurrent `nvidia-smi` polling; оба варианта segfault-ились. Дальнейший repair остановлен по двухпопытному лимиту.

## Практическое решение

| Backend | Реальный data smoke | Статус | Можно считать baseline? |
| --- | --- | --- | --- |
| CatBoost GPU | Да | доступен | Да, при отдельном полном experiment run |
| LightGBM OpenCL Windows | Нет, build blocker до fit | blocked | Нет |
| LightGBM CUDA WSL | Только synthetic CUDA smoke; F0 падает до чтения | blocked | Нет |

Не следует выдавать успешный synthetic CUDA smoke за результат на соревновательных данных. Для повторного LightGBM investigation нужен новый ограниченный task с проверенным WSL runtime, а не повтор той же команды. Исходные bounded runners сохранены как [`run_catboost_gpu_preflight.py`](run_catboost_gpu_preflight.py) и [`run_wsl_cuda_preflight.py`](run_wsl_cuda_preflight.py); без реальных локальных data paths они не являются готовой командой запуска.
