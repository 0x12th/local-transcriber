# Оптимизация local-transcriber: решения и измерения

Стенд: **MacBook Pro M1 Pro, 8 CPU cores (6P+2E), 16 GB, macOS 27.2 arm64**. Работа 2026-11-16–2026-11-21, ветка `master`, HEAD `6f9c9c58ca5c20656d4f7c5d2e03a8effeed1851`. Коммитов/push/PR, изменений бота и подключения wavo нет. Пользовательский `prototypes/` не изменялся. Частное аудио не передавалось сервисам; платных API не было.

## Текущая миграция: MLX default и managed models

Этот раздел описывает текущую миграцию, **не новую серию измерений**. Все разделы ниже, начиная с «Исторический статус», сохраняют результаты и условия завершённой итерации 2026-11-16–2026-11-21. Их Torch default, opt-in MLX, установленные транзитивные зависимости и `.dev`-пути относятся к прежнему состоянию, а не к нынешней пользовательской установке. Исторические времена, тестовые итоги и ограничения не являются проверкой текущей интеграции.

На **Darwin arm64** штатный Whisper backend теперь **MLX turbo**; `just setup` устанавливает MLX-профиль, `just dev` — **MLX + GigaAM + dev без Torch**. `just setup gigaam` остаётся GigaAM-only. На остальных платформах Whisper использует legacy Torch; на Apple Silicon для него нужны **и `just setup whisper`, и `--whisper-backend torch`**. Модели кроме turbo, например `small`, также требуют явного Torch backend. Автоматического fallback MLX → Torch/CPU нет.

Обычная установка из корня проекта, без экспериментальных `.dev`-путей:

```sh
just setup
just install-whisper
just transcribe "recording.m4a" --language ru
# Для speaker labels: сначала установить Nemotron и его Metal runtime.
just install-nemotron
just transcribe "recording.m4a" --language ru --diarize --debug
```

`just install-whisper` получает native MLX artifact с закреплёнными revision/SHA-256: **F16 storage → F32**, без Torch и без загрузки OpenAI `.pt`. Полная native-конверсия и сравнение всех **586 learned tensors** с прежним валидированным F32 artifact уже прошли: names/shapes и значения после promotion совпадают **bit-exact**. Это не новая lossy quantization и не заявление о bitwise-эквивалентности вычислений разных runtimes. Alignment metadata остаётся закреплённой; inference не меняет precision и не скачивает модель.

Объём загрузки ~**1.61 GB**, F32 output ~**3.23 GB**; при установке нужны место для обоих одновременно (~**4.84 GB**, плюс окружение/build overhead). Managed cache по умолчанию находится **вне репозитория и `.dev`**: `${XDG_CACHE_HOME:-~/.cache}/local-transcriber/models/`, MLX bundle — `whisper-turbo-mlx-f32-v1`. При переопределении `XDG_CACHE_HOME` использовать одинаковое значение для install и transcribe. Для optional import уже подготовленного валидированного F32 bundle есть `just install-whisper --from-model-dir PREPARED_DIR`; это не обязательный этап обычной установки. Явный install `--model-dir` требует соответствующего `--mlx-model-dir` при transcription. Существующие чужие файлы не перезаписываются, точный pinned install перепроверяется.

Зависимости воспроизводятся через **uv 0.12.5**: `[[tool.uv.dependency-metadata]]` scoped **строго на `mlx-whisper==0.4.3`** исключает только ненужный для native install/inference `torch`, сохраняя все остальные upstream requires. Официальный wheel, код и установленный METADATA не переписаны. Project-aware `uv pip check` проходит; **`uv --no-config pip check` честно сообщает missing Torch** по исходному METADATA. Generic pip без project override может снова установить Torch. Это ограничение tooling, а не скрытое исправление пакета.

**Проверка миграции:** `just dev --offline` обновил основную `.venv` (Python 3.13), удалив Torch и OpenAI Whisper; project-aware `uv pip check` прошёл. Чистый `just setup` (Python 3.13, с прогретым uv-кэшем) установил только MLX-профиль: 31 пакет, без Torch, OpenAI Whisper, ONNX Runtime и dev-инструментов. GigaAM-only также проверен в отдельном окружении. На этом Mac ранее проверенные MLX и Nemotron перенесены в `~/.cache/local-transcriber/models/` без повторных загрузок; повторные `just install-whisper` и `just install-nemotron` прошли.

На локальном фрагменте RU (16 с) из основной `.venv` прошли `just transcribe … --language ru` и `just transcribe … --language ru --diarize --debug` — без выбора backend, путей моделей и `XDG_CACHE_HOME`. Оба JSON имеют schema v2 и `whisper_backend: "mlx"`. Диаризация вернула `success`: 3 RAW-сегмента, 42 словные метки в пределах аудио, текст `words` совпадает с текстом RAW-сегментов, сохранены индексы происхождения, записан Markdown с говорящим. Это проверка работоспособности и формата, не новый сравнительный benchmark и не оценка точности. `just check` (Ruff, ty, 265 тестов), `uv lock --check --offline` и `git diff --check` прошли. Актуальные команды — [README](../README.md#quick-start).

**Очистка локальных артефактов:** исторические команды ниже больше не запускаются без восстановления экспериментальных окружений и моделей. Дубликаты весов MLX и файлов Nemotron заменены ссылками на проверенный штатный кэш; удалены публичные исходные веса, побайтно воспроизведённые конверсии whisper.cpp, тестовые окружения и их локальные кэши. Ссылки, SHA-256 для восстановления и версии окружений сохранены в локальном `.dev/mlx-default-migration/cleanup-verify/removed-artifacts.json`. Аудио, транскрипты, разметка, логи и скрипты сохранены. Штатный MLX + Nemotron повторно прошёл `--diarize --debug` после очистки, без загрузок.

## Исторический статус: итерация оптимизации закрыта

Практический результат — готовый **быстрый opt-in сценарий MLX turbo FP32 на проверенном M1 Pro**, с обычной транскрипцией и полным `--diarize`. Дополнительное ручное прослушивание не является обязательным условием его использования. Штатный CLI default остаётся Torch: полной эквивалентности качества на независимом корпусе не заявляем.

Подтверждённые изменения оставлены в коде. Подсказка терминов не внедряется; перебор новых prompts, моделей и runtime в рамках этой итерации прекращён. GigaAM GPU, узкое окно пауз, дополнительные проверки speaker/word timing и negative PTS остаются явно ограниченными отдельными кандидатами, **не незавершёнными обязательными этапами текущего результата**. Обычный sample coverage не заменяет оценку полноты текста; важных ошибок ASR по-прежнему следует ожидать и проверять по аудио.

На этой машине уже подготовлены и проверены зависимости, FP32 turbo и Nemotron. Из корня репозитория можно использовать их без установки и повторного скачивания:

```sh
XDG_CACHE_HOME=.dev/audio-optimization/stage2/cache \
  .dev/audio-optimization/stage2/clean-mlx/bin/python -m local_transcriber "recording.m4a" \
  --whisper-backend mlx --mlx-model-dir .dev/audio-optimization/stage2/mlx-installed \
  --language ru --diarize --debug
```

Заменить только путь к входному файлу. Для обычного текста без говорящих убрать `--diarize`; `--debug` нужен для сохранения RAW/provenance. Это локальные подготовленные пути, не переносимая поставка: установка на другой машине описана в README. Модели, частные результаты и воспроизводимые эксперименты остаются в игнорируемом `.dev`; автоматическая очистка не выполнялась. Бот, общая библиотека, коммиты/push/PR — вне этой итерации.

При закрытии повторно пройдены Ruff, ty, **236 tests OK (19.223 s)**, `uv lock --check` и `git diff --check`. Подготовленные MLX model hashes и Nemotron model hash/runtime paths проверены без inference/downloads; пользовательский `prototypes/` сохранён. Новых ASR экспериментов для закрытия не запускалось.

## Что внедрено

**Этап 1 сохранён:** RNNT predictor cache после blank (инвалидация после каждого emission, включая повтор ID); strided FFT-окна вместо индексной матрицы; удаление лишнего ffprobe; отдельные extras Whisper/GigaAM; регрессионные тесты. Int8 bundle, float32 интерфейсы и RNNT cap=3 не менялись.

**Сверх этапа 1:**

1. **Опциональный MLX Whisper turbo FP32** — `--whisper-backend mlx --mlx-model-dir LOCAL_DIR`, включая `--diarize`. Штатный backend **остаётся Torch**. Другие постоянные ASR реализации не добавлены. Модель готовится явно, оригинальный checkpoint и преобразованные файлы проверяются по SHA-256; inference не скачивает модель и не переключает precision/device/runtime. Singleton MLX освобождается и GPU cache очищается до Nemotron. Сохранены RAW, обычный view/source indices и schema v2; только MLX добавляет `whisper_backend` и `model_identity`.
2. **Один проход GigaAM audio:** нормализация и silencedetect в одном ffmpeg, с file-backed WAV. Сохранены автоматический выбор аудиодорожки и PCM-шкала прежнего двухпроходного пути; весь длинный PCM не загружается в Python RAM. Общие функции в `local_transcriber/audio.py` получают sample rate, пороги, min/max/search limits и stream/PTS policy явно.
3. **Не изменён выбор production-границ** GigaAM: прежняя последняя пауза после 3 s до 24 s, иначе hard cut, без overlap. Шестисекундное окно осталось экспериментальной конфигурацией, не новым default. Словных меток из GigaAM emissions не создаём.

Код: `local_transcriber/whisper_mlx.py`, `benchmarks/prepare_mlx.py`, CLI/metadata adapters, `local_transcriber/audio.py` и GigaAM integration. Новые проверки: `tests/test_whisper_mlx.py`, `tests/test_mlx_cli.py`, `tests/test_audio.py`, обновлённый batch regression. Актуальная инструкция установки — [README](../README.md#mlx-model-and-managed-cache); ниже описана историческая подготовка.

## Серии, исходная точка и ограничения

**Этап 2 не сравнивается с историческими скоростями этапа 1.** Его baseline — принятые изменения этапа 1, не голый Git HEAD. Пакет зафиксирован в `.dev/audio-optimization/stage2/baseline/local_transcriber`; SHA-256 исходного tracked patch: `048a6829a8c4bfa13754eaa2e36bcd4ebe4cd1275799760e92d64ae54bc96a20` (`.dev/audio-optimization/stage1.patch`). Отдельные manifests содержат hashes исходников, моделей, скриптов и входов.

- **E60:** английская речь, 60 s. **R300:** русская речь, 300 s; смещение относительно исходника проверено по PCM и сохранено локально. **LONG:** реальная английская речь **981.5075 s**, не повтор короткого файла.
- Python **3.13.3**, OpenAI Whisper **20250625**, Torch **2.11.0**, NumPy **2.4.4**, ORT **1.30.0**. MLX **0.32.4**, mlx-metal **0.32.4**, mlx-whisper **0.4.3**, safetensors **0.8.0**, SciPy **1.18.1**, Numba **0.65.1**. Конкретные effective imports, а не только установленные metadata, записаны в provenance.
- Этап 2 проводился от **AC Power**, GPU-эксперименты сериализованы. Actual CLI сохраняет `pmset`, пять наиболее активных процессов CPU, свободный диск, source hashes до/после каждого запуска. Машина не выделенный изолированный стенд: OS caches, температура и фон не зафиксированы полностью.
- Cold означает новый процесс/model/session при существующих filesystem/Metal/JIT caches. Кэши не чистили. Парные серии чередуют порядок; времена первого init, повторных процессов и вызовов внутри одного worker **не объединяются**. Синхронизация включена там, где измеряется GPU stage.
- RSS — high-water/оценка resident CPU memory, **не вся unified CPU/GPU память**. MLX active/cache/peak и RSS дочернего Nemotron записаны отдельно. На macOS `/usr/bin/time -l` также не заменяет измерение всех Metal allocations.
- На момент экспериментальных серий независимого текстового эталона не было; агент не прослушивал аудио. Позднее полученные пользовательские тексты первых четырёх фрагментов разобраны ниже отдельно. WER/CER не вычислялись. Различие двух ASR не определяет победителя; совпадение с baseline не доказывает правильность текста.

## Whisper turbo: веса и decoding

Один официальный `large-v3-turbo.pt`, SHA-256 **`aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a`**, [OpenAI URL][turbo]. В MLX и cpp конвертированы **те же веса**, без integer quantization. Learned tensors MLX и cpp проверены против значений checkpoint, повышенных до F32. MLX regenerates encoder sinusoidal positional embedding, как upstream converter; это не bitwise model equivalence.

MLX conversion: rename `mlp.0→mlp1`, `mlp.2→mlp2`, conv axes swap, contiguous FP32, generated encoder positional embedding omitted. Reference: [Apple converter][converter], commit `796f5b53cab69a3d48a44233ce21aae889e94a08`, SHA-256 файла `1f1de41ac5d3faeb241bcea97a3f99c760b802cd92e02715699c17b5658f5cb2`. **Commit ID и hash файла — разные идентификаторы.** Trusted turbo alignment-head metadata сохраняется явно; не используется generic last-half-heads fallback.

cpp: закреплённый [whisper.cpp][cpp] `aba02defd6bb6ff5de63721c21e3456645c153e2`, существующая Metal сборка. **F32 storage не равно FP32 всех вычислений:** в этом runtime intrinsic F16 intermediates/KV. Бинарник не патчился. Поэтому cpp-цифры ниже — comparison runtime с отмеченной mixed precision, **не чистое ускорение эквивалентных FP32 kernels**. Нет отдельного эксперимента integer quants/FP16-весов.

### A. Короткие проверки и matched-greedy worker

Сначала 16 s EN `[24,40]` и RU `[0,16]`: три независимых повтора с чередованием порядка. Explicit en/ru, temperature 0, one candidate, без temperature fallback, previous context **False**, non-speech suppression. Torch MPS fallback **0**, threads **4**. MLX/Torch FP32. Cpp frontend, thresholds, segmentation и suppression не полностью алгоритмически эквивалентны Python. Для обычного OpenAI CPU выполнен отдельный короткий контроль; он также показал RU end=16.04, т.е. эта особенность не является регрессией MLX/MPS.

| 16 s / режим | OpenAI MPS ASR / worker wall | cpp Metal ASR / worker wall | MLX ASR / worker wall |
|---|---:|---:|---:|
| EN normal | 4.22 / 11.01 s | 1.31 / 2.77 s | 1.78 / 5.31 s |
| RU normal | 4.44 / 10.69 s | 1.37 / 2.82 s | 1.86 / 5.38 s |
| EN words | 8.23 / 15.54 s | — | 3.50 / 6.88 s |
| RU words | 8.35 / 14.84 s | — | 3.70 / 7.37 s |

После коротких gates — полные E60/R300, 3 alternating rounds, те же greedy controls. Python ASR включает audio/mel и исключает load; cpp ASR — сумма native timers, другая граница измерения. Worker wall включает startup/load/нормализацию/release/output.

| Runtime | E60 ASR / worker wall | R300 ASR / worker wall |
|---|---:|---:|
| OpenAI MPS | 10.255 / 17.397 s | 54.151 / 60.714 s |
| cpp Metal, mixed intermediates | 3.727 / 5.597 s | 20.656 / 22.933 s |
| MLX FP32 | 4.356 / 8.547 s | 22.291 / 26.459 s |

### B. Matched-greedy words → Nemotron worker

Три чередующиеся пары на каждом входе. Существующие normalization, word alignment, cleanup, `TranscriptResult`, serializer и четыре настоящих файла; реальный Nemotron. **Это worker, не actual CLI.** Независимые stage medians не обязаны суммироваться в median total.

| R300 stage | OpenAI MPS | MLX |
|---|---:|---:|
| Normalization | 0.114 s | 0.117 s |
| Model load | 4.483 s | 0.862 s |
| ASR + alignment | 124.914 s | 36.621 s |
| ↳ Alignment, внутри ASR | 72.808 s | 13.902 s |
| Release/cache clear | 0.362 s | 0.418 s |
| Nemotron subprocess | 13.445 s | 13.303 s |
| Assignment/serialization/write | 0.016 s | 0.015 s |
| **Startup → four files ready** | **144.466 s** | **53.726 s** |

E60 worker four-files medians: **31.755 / 14.305 s**. Отдельные **однопарные** R300 probes, не часть primary sample: native defaults normal worker wall **64.572 / 40.181 s**; technical prompt normal **67.662 / 31.353 s**; technical prompt words pipeline **155.783 / 68.004 s**. Defaults включали previous context и temperature fallback tuple; все R300 segments вернулись при temperature 0. Prompt меняет текст, но точность терминов этим не доказана.

### C. Настоящий CLI — главный результат внедрения

Без instrumentation в primary runs: `/usr/bin/time -l python -m local_transcriber ...` от startup до завершения после записи файлов. Одинаковый interpreter, explicit turbo/ru/mps, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, локальные models/cache, `--debug`. **Native defaults** обоих runtimes: previous context **True**, обычная temperature fallback sequence, без prompt. Не подменены на greedy ради ускорения.

Три пары R300: Torch→MLX, MLX→Torch, Torch→MLX. Каждый вызов — новый CLI process. Normal пишет 3 файла, diarize — 4. В `--diarize` входит штатный Nemotron model/inference preflight, которого нет в worker total.

| Режим | Torch, три запуска | MLX, три запуска | Median Torch / MLX | Ratio |
|---|---|---|---:|---:|
| Normal | 68.44 / 62.60 / 61.69 s | 38.05 / 35.51 / 35.79 s | **62.60 / 35.79 s** | **1.75×** |
| `--diarize` | 198.94 / 162.31 / 180.21 s | 82.06 / 81.22 / 68.75 s | **180.21 / 81.22 s** | **2.22×** |

Максимальный `/usr/bin/time` RSS среди этих повторов, не GPU budget: normal Torch/MLX **4.373 / 3.263 GiB**, diarize **3.712 / 3.264 GiB**. Первые короткие CLI init **49.30 / 12.76 s** не включены в эту таблицу и не считаются строгой cold-compile парой. E60 actual `--diarize`: **60.57 / 37.83 s**, только одна пара; оба runtime использовали fallback вплоть до temperature **1.0**, поэтому это не greedy speedup. R300 actual RAW temperatures — **0.0**.

**17 actual CLI runs: exit 0**, ожидаемые файлы, schema v2, exact RAW word concatenation, finite/audio bounds ±0.05 s, ordinary view/source indices и MLX identity/hash прошли. Acoustic correctness и strict word-inside-segment containment этими проверками не установлены.

### D. Длинная запись и память

Выбранный **реальный MLX CLI `--diarize`** обработал **981.5075 s** за **171.91 s**, instrumentation включён, cap 900 s. Native MLX inclusive **118.15 s**, из них alignment **47.77 s**; Nemotron inclusive **46.38 s**. Вложенные timers не суммируются; hooks/synchronization добавляют overhead. Файлы и конец временной шкалы прошли проверки — это не доказательство отсутствия пропущенных слов в конце.

- Process RSS high-water: **3,575,087,104 B**. Отдельный sampled peak RSS Nemotron: **532,791,296 B**.
- MLX peak allocation: **5,054,936,120 B**. Перед Nemotron: **116,308 B active, 0 cache**, пустой ModelHolder; при выходе около 116 KB active. **Torch не импортирован** на MLX пути.
- Отдельный matched-greedy long worker имел sampled **active+cache ~10.36 GB**; это другая конфигурация/метрика, не RSS и не тот же peak API. Он завершился за 156.657 s. Не смешивать с actual CLI.
- Первый instrumented R300 sidecar перезаписал resource-tracker process: он помечен invalid; повтор `v2` валиден. Незаинструментированные primary пары не затронуты.

## Качество, слова и очередь проверки

OpenAI/MLX words на коротких и длинных входах проверены как настоящий `words[{word,start,end,...}]`: конкатенация соответствует исходному segment text, числовые времена конечны, RAW не изменяется. Модели освобождаются до запуска Nemotron. Existing MPS DTW-to-CPU shim для OpenAI сохранён; без него upstream alignment падает на float64. Cpp token/DTW positions — **не** нужный word-interval contract; он не интегрирован в diarization.

В экспериментальном fixed-greedy режиме обнаружены native timing особенности: RU normal **16.04 s при 16 s** у OpenAI CPU/MPS и MLX; R300 normal end **300.52 s**; отдельное word end **114.80 s** за segment end **114.66 s**. Сырые значения сохранены, не обрезаны. Actual-default CLI прошёл audio-bound checks; это не устраняет более строгий вопрос segment envelope. Нельзя выдать точность сетки/DTW за акустически проверенные границы слова или точность speaker attribution.

Для независимой человеческой проверки подготовлены **13 локальных WAV-фрагментов** с source offsets и вариантами распознавания:

**`.dev/audio-optimization/stage2/whisper/review-queue/queue.json`**

Категории: числа, отрицания, технические термины, смешанная речь, quiet-speech candidates, смена говорящего и ASR/chunk стыки. Это эвристически отобранные **спорные кандидаты**, не подтверждённая разметка: без прослушивания нельзя гарантировать даже наличие предполагаемого слова/категории. RU offsets сопоставлены с исходным PCM. Нужно проверить точные слова/числа/«не», terms/prompt, пропуски/дубли и говорящего; записать согласованный reference отдельно. Только после этого возможны WER/CER и решение о default backend. Изменение текстов само по себе не означает ни улучшения, ни ухудшения.

### Первая пользовательская разметка — 2026-11-21

Получены тексты `05-ru-numbers`, `06-ru-negation`, `08-ru-mixed`, `03-en-technical`. Оригинальный экспорт и его SHA-256 сохранены локально; пользовательская разметка не публикуется. Queue hash и четыре WAV hash совпали. В экспорте все `reviewed_by_user=false`; эти поля и исходная очередь **не изменены автоматически**. Пользователь позднее явно подтвердил в чате, что тексты проверены по аудио. Подтверждение записано отдельно в `review-queue/submissions/confirmed-first4-2026-11-21.json`: три разборчивых reference и один частичный с `[неразборчиво]`. Исходный экспорт с false-флагами не переписывался. После использования для выбора словаря этот набор считается **development, не held-out**.

Сравнение сохранено в `review-queue/comparison-first4-2026-11-21.json`; script `compare-first4.py`. Дополнительно переиспользованы **8 уже сохранённых actual CLI outputs**, проверенных по SHA-256: по три R300 repeats каждого backend и по одному E60. Новых ASR запусков не было. Сравниваются только слова, пересекающие тот же интервал; crossing words помечены, целые соседние segments не оцениваются против snippet-only текста. Нормализация — NFC/casefold/лексические tokens, без подмены терминов и без удаления различий ё/е.

- EN technical: слова OpenAI и MLX совпали с присланным текстом и в очереди, и в actual CLI. Это один короткий фрагмент, не доказательство общей эквивалентности.
- RU enumeration: оба runtime имеют общие лексические расхождения с пользовательским текстом; крайние пересекающие clip слова не объявляются галлюцинацией. Здесь перечисление, а не проверка точных численных величин.
- RU mixed/terms: у обоих backend остаются расхождения технической терминологии. В старой fixed-greedy word-очереди часть выражения отсутствует, в actual-default CLI она распознана, но неточно — **режимы не смешаны в один quality result**. Для каждого backend R300 excerpts одинаковы 3/3 repeats.
- RU negation: пользователь оставил `[неразборчиво]`; глобальное выравнивание этого reference и числовая оценка отключены, неизвестное слово не считается удалением ASR.

WER/CER и общий победитель не выставлены: подтверждение пользователя получено, но неизвестный участок и слова, пересекающие аудиограницы, не превращаются в достоверную полную разметку. По этой порции нет основания менять default backend; MLX остаётся opt-in. Полные частные тексты остаются только в игнорируемых артефактах, не в этом документе.

### Точечный initial_prompt experiment — 2026-11-21

Проверена **одна заранее выбранная подсказка** `Delivery, фреймворк, тимлид` против отсутствия prompt на **полном R300**. Это новая серия `.dev/audio-optimization/stage3-prompt/`, не продолжение старых timing samples. MLX turbo FP32, locale ru, mps, native context/fallback defaults, слова и реальный Nemotron через существующий CLI `--diarize --debug`; единственное намеренное ASR-изменение — initial_prompt. Новых моделей/зависимостей не было, production source hashes неизменны все шесть запусков.

Три независимые пары с порядком no-prompt→prompt, prompt→no-prompt, no-prompt→prompt. Питание **от батареи, 30%→18% на измеренных запусках**; CPU load/power сохранены для каждого запуска. Эти числа нельзя сравнивать как speedup с прежней AC-серией. Время — настоящий startup→готовые четыре файла→выход процесса:

| Вариант | Три запуска CLI | Медиана | Максимальный time RSS |
|---|---|---:|---:|
| Без prompt | 71.66 / 64.04 / 62.89 s | 64.04 s | 3,584,507,904 B |
| С prompt | 61.02 / 60.27 / 63.81 s | 61.02 s | 3,584,819,200 B |

Разница времени не объявляется подтверждённым вычислительным ускорением: выборка мала, текст/тайминги отличаются, battery/фон не изолированы. RSS не равен GPU footprint. Во всех случаях exit 0, schema 2, word concatenation/audio bounds и четыре файла прошли проверки; temperature у всех segments **0.0**, fallback не отключался.

**Результат качества:** каждый вариант воспроизводит собственный полный текст 3/3. Подсказка **не исправила** два целевых русских термина; латинское написание Delivery тоже не появилось (кириллическое написание само по себе не считается смысловой ошибкой). В проверенных интервалах отрицания сохранены в обоих режимах. Частичный reference с `[неразборчиво]` не получил глобальной числовой оценки. Изменились некоторые соседние слова и word timestamps; это не доказанное улучшение. Новых вхождений отслеживаемых терминов за пределами прежней фразы не обнаружено, но отсутствие любых галлюцинаций на неразмеченных 300 s **не установлено**.

Решение: **подсказку не добавлять по умолчанию и не вводить принудительную замену терминов**. Отрицательный вывод относится к этой строке, длинной записи и текущим defaults. В `mlx-whisper==0.4.3` initial_prompt документирован как prompt первого окна, не гарантированный глобальный словарь; фактическое сохранение hint в каждом последующем decode не измерялось. Перебор новых prompts/настроек не выполнялся. Подтверждение общего выигрыша потребует других, ещё не использованных для подбора фрагментов.

Воспроизведение: `.venv/bin/python -B .dev/audio-optimization/stage3-prompt/experiment.py preflight`, затем `pair --pair 1`, `pair --pair 2`, `pair --pair 3`, затем `summarize`. Existing result paths защищены от перезаписи; для новой серии нужны отдельные paths. Точные argv/env/model/reference/source hashes — `preflight.json` и `pair*/command.json`; приватные RAW, различия с reference и term positions — `summary.json`. Старые результаты и оригинальная очередь не менялись. `validation.json` фиксирует проверку всех шести native JSON на finite numbers, hashes, точное восстановление обычного view/source indices и сохранность проверяемых отрицаний. Целевые `tests.test_whisper_mlx` + `tests.test_mlx_cli`: **31 tests OK**, 0.204 s; `git diff --check` прошёл. Production-код на этом этапе не изменялся.

## Аудио и адаптивные границы

### Один проход — подтверждён и внедрён

`normalize_and_find_silences()` выполняет downmix/resample/PCM16 перед silencedetect и пишет WAV на диск. **`asetpts=N`** после resample задаёт целочисленный clock 1/sample_rate, как у повторно открытого WAV. Выражение `N/SR/TB` давало расхождение на один sample и не используется. GigaAM передаёт явно `audio_stream="auto"` (без `-map`) и `reset_timestamps=True`: прежний автоматический выбор дорожки сохранён; source PTS gaps не превращаются в добавленные samples, как и раньше. Diarization с её `aresample=async=1:first_pts=0` не заменялась этим путём.

Точная идентичность PCM и pause midpoints проверена на E60/R300, downmix/resampling/очень тихом сигнале, multitrack и positive-shift/gap PTS fixtures. Настоящий negative-PTS fixture получить не удалось: ffprobe показал нормализацию к нулю muxer; **negative PTS не проверены**.

| Подготовка аудио, paired3 median | Два прохода | Один проход |
|---|---:|---:|
| E60 | 122 ms | 71 ms |
| R300 | 250 ms | 161 ms |
| Multitrack fixture | 116 ms | 66 ms |

Отдельная ранняя серия synthetic 600 s: **763 → 662 ms**; её не объединяем с таблицей. Short-input overhead относительно одной конвертации, 9 alternating pairs: **−2.0 / +2.6 / +1.8 ms** для **1 / 12 / 24 s**. Preprobe/whole-PCM RAM load не добавлены. После normalization frame count определяет длительность; для ≤24 s найденные pauses игнорируются. Тишина и тихая речь не удаляются. Финальный R300 int8 smoke сохранил токены/chunks/segments/duration принятого этапа 1 точно; его время во время dependency setup **не** используется для speedup.

### Окно 6 s — эффект качества не подтверждён, default не меняем

Сравнивались **только** границы: min offset 3 s, max 24 s; прежнее полное допустимое окно против последних 6 s. Без overlap, нового decoder, удаления тишины и dedup. Samples покрываются непрерывно и ровно один раз, короткий хвост сохраняется.

На целых E60/R300 **границы совпали**, chunks **3 / 13** в обоих режимах, тексты совпали. Alternating3 CPU pipeline medians original/windowed: E60 **1.883 / 2.705 s**, R300 **7.845 / 7.747 s**. Это не преимущество planner: входы/границы те же, времена шумят.

На реальном EN context **283.455–331.455 s** из LONG границы изменились: legacy **14.9095 / 22.4725 / 10.618 s**, windowed **24 / 24 s**. Один CPU GigaAM pair: **1.376 / 1.308 s**, текст различается (**94 / 91 whitespace words**, не accuracy). **RU-only GigaAM на EN не является проверкой русского ASR**; не делаем из этого quality/speed winner. Координаты и review WAV — `stage2/audio/changed-boundary.json`.

В R300 и первых 600 s длинного RU источника при неизменных **−35 dB / 0.3 s нет silence events**: все 48–72 s offset excerpts дают одинаковые hard cuts. Порог не меняли ради искусственного успеха. Значит сравнение чисел/отрицаний/повторов на **изменившемся русском стыке остаётся открытым**. Нужен подходящий источник или отдельно оценённый детектор границ, а не объявление тихой речи отсутствующей.

## GigaAM: отдельный подходящий GPU путь

Отклонённый int8 CoreML experiment этапа 1 **не повторялся**. Использован официальный **v3_e2e_rnnt** encoder, [source][giga-source] `7447938d791c4f3e643386ee22c33777004293a5`, [HF revision][giga-weights] `ec1dc1f01d0d627ab2c0d3acc1e235702300d95e`, checkpoint SHA-256 **`afc6dcbae8320ea56f2cddebc0f13fbf62c9d59b6ddcad899782623c8610826a`**, 448,928,167 B. Strict encoder load **220,681,728 parameters**, config/frontend/head и tokenizer совместимы, tokenizer byte-identical текущему bundle.

Официальные encoder weights хранятся **FP16**, загружены в **FP32 parameters/compute без autocast**. Повышение dtype не возвращает исходную FP32 точность. Это не dequantize int8. **Точная identity pre-quantization весов старого int8 export не установлена**. Predictor/joint оставлены прежними CPU; рабочий int8 bundle не заменён.

8 s gate подтвердил MPS input/output tensors у **128 linear + 16 attention ops**, outputs всех **16 Conformer layers** и все parameters на MPS, CPU fallback выключен. Для captured heavy ops non-MPS операций нет. Signposts emitted, **захваченного Metal hardware trace нет** (`xctrace` недоступен). Это сильнее имени provider, но не hardware utilization/energy measurement. Encoder timing синхронизирован и включает CPU↔GPU transfers.

| Новая серия, 3 warm alternating pairs | Int8 CPU, threads=4 | Official encoder MPS FP32 | Ratio |
|---|---:|---:|---:|
| 8 s encoder median | 0.169 s | 0.087 s | 1.94× |
| E60 full frozen-baseline pipeline | 1.663 s | 0.776 s | 2.14× |
| R300 full frozen-baseline pipeline | 8.620 s | 3.103 s | 2.78× |

Здесь pipeline включает прежний file-backed preprocessing и decoding, исключает model load/hash и CLI serialization; это **не** новая one-pass production серия и не pure-kernel сравнение одной precision. First pipeline E60 **1.747 / 1.484 s**, R300 **8.714 / 3.839 s**; warm encoder-stage E60 **1.397 / 0.521 s**, R300 **7.860 / 2.334 s**.

Same-weight FP32 CPU vs MPS на 8 s: max abs **4.11e−6**, mean **6.09e−7**, lengths совпали. Vs int8 max abs **0.333**, 8 s tokens совпали. Полные outputs различаются: E60 **391→393 tokens**, 2/3 chunks; R300 **1879→1906**, 9/13 chunks, при тех же boundaries/duration. Результаты каждого варианта повторяемы. Это не WER и не доказательство ухудшения.

Peak process RSS: gate **1652.9 MiB**, E60 **1647.2**, R300 **1639.5**; оба artifacts/runtimes resident — не isolated candidate footprint. Конечная MPS allocation около **844 MiB**, driver value — snapshot, не peak. Путь перспективен и практически работает, но **остаётся изолированным экспериментом**, пока нет независимой оценки качества и полного происхождения исходных int8 весов. Никаких custom Metal kernels/runtime не создано.

## Историческая установка, воспроизведение и артефакты

На момент завершённой итерации (не текущей миграции) `just dev` ставит Whisper/Torch + GigaAM + dev tools, **не MLX**. `just setup whisper-mlx` ставит выбранный opt-in extra; новая чистая установка проверена отдельно. В ней нет OpenAI Whisper/ORT, реальная MLX turbo diarization работает **без импортов `torch`/`whisper`**. Но **mlx-whisper 0.4.3 объявляет Torch как install dependency**: это не Torch-free поставка. Runtime/private singleton API закреплён версией; общая библиотека/платформа plugins не создавалась.

`benchmarks/prepare_mlx.py` реально выполнен на pinned checkpoint в новый `stage2/mlx-installed`; затем чистое окружение обработало RU 16 s с `--diarize --debug`. Подготовка offline, `weights_only=True`, FP32-only, existing output не перезаписывается, manifest публикуется последним. Manifest фиксирует SHA файлов и self-reported source; не криптографически доказывает происхождение произвольных чужих весов. Runtime проверяет hashes до создания output и перед load.

Пример **actual CLI** на уже подготовленных локальных артефактах; для каждой новой серии выбирать отдельный `--out-dir`, чередовать порядок и не объединять результаты автоматически:

```sh
just check
# Из корня проекта; cache содержит ранее проверенные turbo/Nemotron, downloads не нужны.
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=0 XDG_CACHE_HOME=.dev/audio-optimization/stage2/cache /usr/bin/time -l .dev/audio-optimization/stage2/whisper/env/bin/python -m local_transcriber path/to/local-r300.wav --whisper-backend torch --whisper-model turbo --device mps --language ru --diarize --debug --out-dir .dev/turbo-new-series/torch
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=0 XDG_CACHE_HOME=.dev/audio-optimization/stage2/cache /usr/bin/time -l .dev/audio-optimization/stage2/whisper/env/bin/python -m local_transcriber path/to/local-r300.wav --whisper-backend mlx --mlx-model-dir .dev/audio-optimization/stage2/whisper/mlx-f32 --device mps --language ru --diarize --debug --out-dir .dev/turbo-new-series/mlx
```

Всё частное/крупное находится в **игнорируемом** `.dev/audio-optimization/`, не в Git. Основные stage2 evidence и команды:

- `whisper/provenance.json`, `weights-audit.json`, `full-provenance.json`; `run.py`/`worker.py` — короткие gates; `campaign.py`/`full-handoff.json` — full worker argv/settings; `full-experiment-summary.json`, `full-contract-audit.json` — результаты. Scripts используют явно локальные weights и сохраняют native outputs.
- **`cli/summary.json`, `cli/commands.json`** — actual CLI primary, source/power/load conditions; `benchmark.py`, `finalize.py`, `runs/*` — точные argv/env, логи, samples, JSON и valid/invalid instrumentation sidecars. Existing run directories защищены от перезаписи.
- `audio/auto-proof.json`, `helper-results.json`, `changed-boundary{,-pair}.json`, `ru-boundary-scan.json`; `auto_onepass.py`, `run_changed_boundary_pair.py --gpu-benchmark-finished` — preprocessing/boundary proofs. `tests/test_audio.py` воспроизводит synthetic PCM/PTS/multitrack invariants через настоящий ffmpeg.
- `gpu/readiness.json` — immutable подготовительная provenance, не текущий статус; **`gpu/execution_summary.json`** — завершённое выполнение. `experiment.py encoder --audio ... --seconds 8 --repeats 3 --timeout 180`, затем `pipeline --seconds 60|300 --repeats 3 --timeout 300|600`, через `gpu/env/bin/python`; exact audio/model/source hashes проверяются самим script.

Nemotron для actual CLI явно переиспользован из имеющихся source build/model: source **97a15afa5caa9bce5baaa86c1184103877af4101**, ggml **c03b4e2bcece5134827881af90242086daf75be5**, model SHA **08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1**; штатные hash/preflight проверки прошли. Во время inference model downloads отсутствовали. Offline clean sync сначала не нашёл закреплённый Torch wheel в cache; разрешённый network sync загрузил тот же **2.11.0**, без смены версии.

## Что переносить в OpenRouter-бот позже

| Подтверждённый независимый кандидат / tests | Что нужно перепроверить в боте |
|---|---|
| Однопроходный file-backed PCM normalization + silence coordinates; `FileBackedNormalizationTest`, error/multitrack/PTS tests | Реальные accepted formats, stream policy, PTS gaps/negative PTS; API upload bytes/seconds. Для compressed файлов проверять фактический размер каждого upload, не PCM estimate. Изменения preprocessing/codec/stream/clock включать в cache key. |
| Sample-domain planning invariants и явные min/max/search limits; `SamplePlannerTest`, прежний `GigaAMChunkingTest` | Конкретный narrow-window default **не подтверждён**; проверить реальные изменившиеся RU стыки, числа/«не»/повторы и short tail. API max duration/bytes передавать явно; не переносить 24 s, 16 kHz или −35 dB как универсальные константы. |
| `TranscriptResult`, RAW/source indices, отдельно обычный view и speaker turns; transcript/processing/MLX CLI tests | Семантика OpenRouter segments/words, offsets, partial responses, model identity. Сохранять RAW и schema compatibility; в cache key учитывать model/request/normalizer versions и границы. |
| Отделение detector удобных разрезов от проверки полноты | Тихая речь не отсутствие речи. Полное sample coverage и конец timestamp не доказывают полноту текста. Изменение detector/chunks инвалидирует соответствующий кэш. |

Overlap/dedup **не реализованы и не подтверждены**; ordinary adjacent merge не является дедупликацией. Без words должен оставаться честный segment/text fallback, а не равномерные фиктивные интервалы или выдуманные говорящие. Локальные MLX/DTW/GigaAM capabilities нельзя приписывать OpenRouter. RNNT cache, FFT, GPU encoder и модельные installers в API-распознавание не переносятся. Бот и общая библиотека не менялись.

## Исторические итоговые проверки этапа 2

`just check`: **236 tests OK**, 17.568 s tests, Ruff и ty прошли (старт этапа 2: 192). `git diff --check`, `uv lock --check` и offline sdist/wheel build прошли. Архивы проверены: нет `.dev`, личного аудио и модельных weights; preparation script входит в sdist, MLX adapter — в wheel. Отдельные clean environments проверены реальным inference: GigaAM-only без Torch/Whisper/MLX; MLX-only extra без OpenAI Whisper/ORT, с настоящей диаризацией и без импорта Torch. Наличие Torch как транзитивной install dependency MLX явно отражено выше. Hash пользовательского `prototypes/diarization_pilot.py` не изменился. Независимое read-only review stage2 не выявило подтверждённых ошибок; 47 targeted tests дополнительно пройдены reviewer, GPU-замеры им не повторялись.

## История этапа 1 — не baseline новых времён

Тогда tests **183→192**, stage2 стартовал с 192. RNNT paired decode medians baseline/cache: E60 **0.244→0.132 s (1.85×)**, R300 **1.552→0.575 s (2.70×)**; tokens/segments совпали 4/4. FFT framing **1.030→0.180 ms** и отказ от **6,141,440 B** индексов; не обещание такого же снижения полного RSS. Лишний ffprobe median **37.9 ms**, уже читаемый WAV header **0.114 ms**.

Исторический int8 CoreML: **244 partitions**, 998 CPU nodes, тяжёлые MatMulInteger/DynamicQuantizeLinear остались CPU; load **4.553 s**, inference **3.203→2.609/1.648/1.123 s**, CPU около **0.60 s**, process RSS **5.83 GiB**. GPU/ANE внутри CoreML не наблюдались. Отрицательный вывод относится **к этому графу**, не ко всему GigaAM GPU.

Исторический Whisper **base**, не turbo: cpp F32-storage warm CLI около 3.1–3.5× быстрее warm MPS transcribe при разных границах измерения; текст отличался без эталона. Это не доказательство худшего качества и не повод переносить base-цифры на turbo. Исторические raw evidence сохранены в корне `.dev/audio-optimization/`. wavo [decoder][wavo-decoder]/[split][wavo-split] изучались как идеи, не dependency; общий native executor на этапе 2 не исследовался.

## Гипотеза следующего эксперимента: Parakeet/Core ML + акустический словарь CTC

**Статус: не проверено; в production не внедрять до измерений.**
Референс — [Voice Dictation](https://github.com/IlyasYOY/voice-dictation):
Parakeet/TDT распознаёт речь и возвращает временные метки токенов, затем
дополнительная CTC-модель уточняет кандидаты из пользовательского словаря
по аудио и этим меткам. Гипотеза: такой второй проход повысит точность
русскоязычных записей с именами, англоязычными терминами и аббревиатурами
без заметного роста ложных замен. Сходство с диктовкой не доказывает
пригодность для длительных записей.

### Порядок проверки (до разработки нового backend)

1. **Совместимость и доступность.** Зафиксировать точные ревизии Voice Dictation,
   FluidAudio, Parakeet и CTC, контрольные суммы артефактов и лицензии. Проверить
   поддержку русского языка и смешанной RU/EN речи обеими моделями, покрытие
   кириллицы и латиницы токенизатором CTC, выгрузку текста и временных меток.
   На Apple Silicon выполнить короткий локальный smoke test без сети после
   установки. Проверить слова с известными ошибками ASR и близкими по звучанию
   альтернативами. Если CTC не поддерживает нужный язык, гипотезу в этой
   конфигурации отклонить, baseline Parakeet можно оценить отдельно.
2. **Изолированное сравнение.** Использовать текущие закреплённые версии
   Whisper turbo (MLX FP32) и GigaAM v4 (ONNX CPU), Parakeet без словаря и тот
   же Parakeet с CTC rescoring. Дополнительный полезный контроль — Whisper
   с явным `--initial-prompt` и тем же списком терминов. Одинаковые локальные
   записи, нормализованное аудио и ручные эталоны; фиксировать версии, команду,
   параметры, словарь и пороги. Не менять production pipeline и lockfile.
3. **Данные и качество.** Начать с нескольких коротких фрагментов, затем
   проверить 5–10 и 30–60 минут непрерывной речи: совещания, техническая
   лексика, имена, RU/EN code-switching, шум, паузы и смена говорящих.
   Словарь сформировать до оценки; включить отсутствующие в аудио термины,
   близкие по звучанию обычные слова и записи без специальной лексики.
   Настроить пороги на отдельной выборке, итог считать на отложенной.
   Оценивать WER/CER по `benchmarks/score_asr.py`, по ручной разметке —
   precision/recall/F1 вхождений словарных терминов, ложные вставки и замены
   (особенно фонетически похожих слов); показывать результаты отдельно по
   типам записей, с абсолютным числом ошибок. Не считать наличие термина в
   словаре доказательством того, что он произнесён.
4. **Производительность и контракт.** На одной машине сравнить cold/warm
   wall time, RTF, peak RSS (и доступные показатели памяти ускорителя),
   отдельно цену CTC-стадии; минимум три повторения с чередованием порядка.
   Проверить длинный файл без OOM, пропусков/дублей на стыках чанков,
   сохранение исходного текста при отказе CTC, перевод исправленных
   token/word timings в абсолютную шкалу и совместимость с Nemotron.
   Не подменять отсутствующие word timestamps искусственными.
5. **Решение.** Продолжать исследование CTC только при воспроизводимом
   улучшении recall/F1 терминов относительно Parakeet без CTC, без
   существенной деградации WER/CER, новых ложных замен на контрольной
   выборке и неприемлемых затрат времени/памяти. Для следующего шага
   предложить заранее согласовать численные бюджеты, например +10 п.п.
   recall терминов, не более +1 п.п. WER, не более 20% дополнительного
   warm RTF против Parakeet без CTC; это предварительные пороги, не
   результаты эксперимента. Отдельно решить, даёт ли сам Parakeet
   преимущество перед Whisper/GigaAM. Если подтвердится — отдельный PR
   с opt-in backend и отключаемым словарём, закреплёнными моделями,
   offline inference и тестами; дефолты не менять без доказательств.

Артефакты и аудио держать локально в игнорируемом каталоге; в Git — методика,
агрегированные метрики без частных данных и воспроизводимые скрипты.
Текущий PR добавляет подготовку к сравнению и сохранение ASR, а не новый
runtime или акустический словарь.

[turbo]: https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt
[converter]: https://github.com/ml-explore/mlx-examples/blob/796f5b53cab69a3d48a44233ce21aae889e94a08/whisper/convert.py
[cpp]: https://github.com/ggml-org/whisper.cpp/tree/aba02defd6bb6ff5de63721c21e3456645c153e2
[giga-source]: https://github.com/salute-developers/GigaAM/tree/7447938d791c4f3e643386ee22c33777004293a5
[giga-weights]: https://huggingface.co/ai-sage/GigaAM-v3/tree/ec1dc1f01d0d627ab2c0d3acc1e235702300d95e
[wavo-decoder]: https://github.com/vladkens/wavo/blob/3ba24051420c20923fa17fd15a4560bae2318f4e/src/gigaam/decoder.rs
[wavo-split]: https://github.com/vladkens/wavo/blob/3ba24051420c20923fa17fd15a4560bae2318f4e/src/split.rs
