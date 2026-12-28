# 01 — BUILD AND CLI PIPELINE

> Всё описанное ниже проверено чтением исходников на commit `b1394d60` (ветка `main`).
> Файлы: `CMakeLists.txt` (1601 строк), `CMakePresets.json`, `cmake/*.cmake*`,
> `src/cli/main.cpp`, `src/cli/args.{h,cpp}`, `src/cli/serve_args.cpp`,
> `src/cli/serve.cpp`, `src/cli/plan_core.cpp`, `src/engine/options.{h,cpp}`,
> `include/seppia/engine.h`, `include/seppia/memory_cost.h`, `include/seppia/vram.h`.

---

## 1. CMake: опции, стандарты, архитектуры GPU

### 1.1 Опции проекта (`CMakeLists.txt:5-11`)

| Опция | Дефолт | Что делает |
|---|---|---|
| `SEPPIA_ENABLE_CUDA` | `ON` | CUDA-бэкенд, ядра, GPU-тесты |
| `SEPPIA_BUILD_TESTS` | `ON` | CTest-цели |
| `SEPPIA_BUILD_CLI` | `ON` | бинарник `seppia` |
| `SEPPIA_STATIC_CRT` | `OFF` | Windows: статический `/MT` CRT + статический cudart; требует `SEPPIA_BUILD_CLI=ON` |
| `SEPPIA_ENABLE_FAULT_INJECTION` | `=SEPPIA_BUILD_TESTS` | internal fault-injection hooks → define `SEPPIA_ENABLE_FAULT_INJECTION` в `seppia_core` (PUBLIC, `CMakeLists.txt:247-249`) |
| `SEPPIA_BUILD_CUPTI_LEDGER` | `OFF` | Linux: `.so`-инъекция CUPTI kernel-launch ledger (`tools/cupti_kernel_ledger.cpp`, `CMakeLists.txt:1438-1473`) |
| `SEPPIA_WARNINGS_AS_ERRORS` | `OFF` | `/WX` (MSVC) / `-Werror` (GCC/Clang) |

### 1.2 Стандарты и флаги компиляции

- `CMAKE_CXX_STANDARD 20`, `CMAKE_CUDA_STANDARD 20` (`:36-46`), extensions OFF.
- MSVC: `/utf-8 /Zc:__cplusplus /bigobj`, defines `_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN` (`:73-79`).
- GCC/Clang (`seppia_apply_warnings`, `:91-141`): `-Wall -Wextra -Werror=switch -Werror=return-type -Wformat -Wformat-security -Woverloaded-virtual`; для не-Debug конфигураций добавляется `-Wframe-larger-than=32768` (65536 для `test_*`), если не включён `-fsanitize=`.
- CUDA: `--Werror=cross-execution-space-call`; в RelWithDebInfo — `-lineinfo`; в Release — `--ptxas-options=--warn-on-local-memory-usage` (`:125-130`).

### 1.3 Архитектуры CUDA и `sm_120a`/`sm_120f` (ключ к RTX 5070)

- По умолчанию `CMAKE_CUDA_ARCHITECTURES = 86 89 120` (`:48-50`), если не задано явно.
- Пресеты `CMakePresets.json`:
  - `dev`: `86;89;120` (3090+4090+5090);
  - `sm80` (A100), `sm86` (3090), `sm89` (4090), **`sm120` (RTX 5090 / Blackwell consumer, `CMAKE_CUDA_ARCHITECTURES=120`)**, `sm121` (DGX Spark GB10);
  - `gpu-cov`: RelWithDebInfo + CUPTI ledger;
  - `release`: без тестов и fault injection;
  - `cpu-tests` / `cpu-asan` / `cpu-tsan`: CUDA OFF.
- **RTX 5070 — это тоже `sm_120`** (Blackwell consumer). Пресет `sm120` подходит; отдельного пресета под 5070 нет, достаточно `-DCMAKE_CUDA_ARCHITECTURES=120`.
- Логика `SEPPIA_HAS_SM120A_ENABLED` (`:42-71`): если среди архитектур есть `120`/`121` (с суффиксами `a`/`f`/`-real`/`-virtual`) и CUDA ≥ 12.8, то:
  - define `SEPPIA_HAS_SM120A=1`;
  - CUDA ≥ 12.9 → additionally `SEPPIA_HAS_SM120F=1`; иначе per-arch defines `SEPPIA_HAS_SM120A_ARCH=1` / `SEPPIA_HAS_SM121A_ARCH=1`.
- `seppia_configure_120a_target()` (`:152-179`): для целей с `sm_120a`-источниками выбирает способ компиляции по версии CMake/CUDA:
  - CUDA ≥ 12.9 и CMake ∈ [3.31.8, 4.0) или ≥ 4.0.2 → `CUDA_ARCHITECTURES "120f-real"`;
  - иначе ручной `-gencode=arch=compute_120f,code=sm_120f` (или `compute_XXa,code=sm_XXa` для старых CMake < 3.31);
  - `CUDA_SEPARABLE_COMPILATION OFF` всегда.
- Макрос `seppia_static_library` (`:181-206`): источники `*_120a.cu` выносятся в отдельный OBJECT-либ `${name}_120a`, компилируемый только если `SEPPIA_HAS_SM120A_ENABLED`; остальные `.cu/.cpp` — в обычную STATIC-либу. Так `sm_120a`-когда не ломает сборки на старых GPU/CUDA.
  - Файлы `*_120a.cu` в репо: `src/kernels/common/nvfp4_quant_120a.cu`, `src/kernels/dense/block_gemm_120a.cu`, `src/kernels/dense/nvfp4_quant_120a.cu`, `src/kernels/moe/{down,up,wgemm,wgemm_mxfp4,wgemm_mxfp8}_120a.cu`, `src/kernels/moe/nvfp4_bf16tc_120a.cu`, `src/kernels/attn/{gqa_prefill_sparse,qsa_select}_120a.cu`.
- LTO: **в явном виде `INTERPROCEDURAL_OPTIMIZATION`/`-flto` в CMakeLists нет** — только `Release`-конфиг с `-lineinfo`/ptxas-warnings. (Проверено: grep по LTO пуст.)

### 1.4 Цели-библиотеки и DAG зависимостей

Порядок слоёв (см. также `AGENTS.md`: `core/ -> cuda/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`):

```
seppia_core            src/core/* (os, parse, perf, log, dma_wave, load_plan, layout, fault)
seppia_nvml            src/cuda/nvml.cpp
seppia_weights_io      src/weights/{io/*,exl3,host_table,nvfp4_reorder,policy,qcache,repack_*}
seppia_mem_core        src/mem/{admission,profile}
seppia_mem_plan        src/mem/{plan,solver}
seppia_tier_host       src/tier/{chunked_slab,disk,slab}
seppia_text            src/text/*
seppia_lora_host       src/lora/{keys,stack,stack_parse}
seppia_models_common_host  src/models/common/* (host-часть: footprint, expert_tier_plan, spec policy, spill/*)
seppia_model_<family>_host (inkling2, qwen35, qwen4, deepseek, nemochonk, muse_glimmer)
seppia_models_registry_host src/models/common/registry.cpp (+ генерируемые .inc)
seppia_engine_host     src/engine/{kv_pool*, kv_state, loop*, memory_map, options, plan, scheduler, sources, grammar_async, kv_hash}
seppia_serve           src/serve/*
seppia_cli_args_host   src/cli/{args,plan_format,serve_args}
--- только при SEPPIA_ENABLE_CUDA ---
seppia_cuda            src/cuda/{buffer,device,device_probe.cu,dma,graph,heap,probe,uploader,vmm}
seppia_kernels_common  (nvfp4_quant_120a OBJECT если sm120a)
seppia_kernels_blas    src/kernels/blas (+ CUDA::cublasLt)
seppia_kernels_dense / _control / _moe / _head / _attn / _norm / _rope / _gdn
seppia_lora            src/lora/fold.cu
seppia_weights_gpu     src/weights/{edit_upload,exl3_upload,host_table_uva}
seppia_nn              src/nn/*
seppia_models_common   src/models/common/* (CUDA-часть: dflash2, elastic, kv_*, expert_tier, loader, sampler, spec/*, spill/forward, vision)
seppia_model_<family>  (CUDA-рантаймы)
seppia_tier_cuda       src/tier/{host_ram,make}
seppia_engine_cuda     src/engine/{live,validate}
seppia (executable)    src/cli/*
```

Генерация при configure/build:
- `cmake/GenerateWebUI.cmake`: из `web/index.html`, `web/admin.html`, `web/i18n/*.json` (8 локалей: en, zh-CN, zh-TW, ja, ko, fr, de, es) генерит `generated/serve/{web_ui,admin_ui,web_i18n}.h` (hex-строковые литералы).
- `cmake/GenerateShortlist.cmake`: из бинарника `src/models/inkling2/shortlist.bin` генерит `generated/models/inkling2/shortlist.inc` (массив `0x…u` слов, по 8 на строку).
- `file(GENERATE ...)` для `generated/{probe_headers,runtime_headers,probe_entries,runtime_entries,synthetic_headers,synthetic_entries}.inc` — реестр семейств моделей (`SEPPIA_RUNTIME_FAMILIES = inkling2 qwen4 qwen35 deepseek nemochonk muse_glimmer`, `:435`).
- Экспорт SDK: `cmake/SeppiaTargets.cmake` (функция `seppia_add_test` для тестов), `cmake/SeppiaConfig.cmake.in` → `SeppiaConfig.cmake` + version file; install-компоненты `cli` / `sdk`.

### 1.5 Тесты (`SEPPIA_BUILD_TESTS`)

- Метки CTest: `cpu`, `mt` (многопоточные), `l0` (GPU-юниты), `l1` (реальные веса), `sanitizer_kernel`, `sanitizer_lifecycle`. `seppia_add_test()` (`cmake/SeppiaTargets.cmake`) ставит дефолтные таймауты: cpu=60s, l0=120s; l0/l1 — `RESOURCE_LOCK gpu`.
- Формальные проверки: `prove_memory_layout` (CBMC + `tests/formal/memory_cost.cpp`), `test_allocation_trace` (Linux, `--wrap=` на cudaMalloc/cudaMemcpyAsync/... + `scripts/check_allocation_trace.py`).
- Pre-merge гейты описаны в `AGENTS.md` (`scripts/premerge_gate.py` и т.д.).

---

## 2. Точка входа: `main` и диспетч команд

`src/cli/main.cpp` (66 строк):
1. `seppia::os::configure_allocator()`, `enable_utf8_output()`.
2. `argv[1]` ищется в статической таблице `k_commands` (8 команд): `serve`, `bench`, `ppl`, `validate`, `warmup`, `suffix-build`, `doctor`, `plan` → вызов `run(argc-1, argv+1)`.
3. `--version/-V/version` → печать `seppia::cli::k_version` (= `seppia::k_version`).
4. `help <topic>` → `CommandSchema::parser.help(false)`.
5. Иначе usage-текст в stderr (код 2) или stdout (код 0).

Каждая команда описана схемой `CommandSchema` (`args.h:389-397`): id, имя, описание, `FlagsStorage` (variant из `ServeFlags/BenchFlags/PplFlags/ValidateFlags/WarmupFlags/SuffixBuildFlags/DoctorFlags/PlanFlags`) и `ArgParser`. `all_command_schemas()` (`args.cpp:1325-1353`) конструирует их все; `make_command_schema<FlagsT>` вызывает `add_flags(ap, flags)` — единая точка регистрации флагов.

### 2.1 Парсер `ArgParser` (`args.cpp:127-529`)

- Типы значений (`ValueKind`): `flag` (bool*), `string`, `string_list` (repeatable), `integer` (int*), `floating` (double*). `Target` — variant указателей.
- Поддержка: `--opt=value` inline; алиасы (`alias()` — могут форсировать значение, напр. `--no-vision` → `--vision off`); toggle-опции (`toggle()` с `bare` значением и `accepts`/`positional_accepts` предикатами — например `--vision on` vs `--vision <path>`); `--` (только позиционные); `-h/--help` бросает `HelpRequested` (с флагом `all` для `--help-all`), который ловится в `parse()` → печать help + `exit(0)`; `ArgError` → usage + error в stderr + `exit(2)`.
- Normalization: `--opt_underscore` → `--opt-kebab` (`resolve_option`, `:232-237`).
- Подсказки при опечатках: `suggest()` — prefикс-совпадение, иначе левенштейн (`edit_distance`, `:66-79`) с порогом `max(2, len/3)+1`.
- Exklusive-группы (`exclusive()`) и позиционные эксклюзивы (`positional_exclusive()`) проверяются в `check_groups`/`finish`.
- Help: advanced-опции скрыты без `--help-all`; секции (`section()`) рендерятся заголовками; в help автоматически дописывается "(mutually exclusive with ...)".

---

## 3. Флаги движка (`EngineFlags`, `add_engine_flags`, `args.cpp:645-830`)

Позиционный аргумент: `MODEL` — «checkpoint directory (Safetensors) or .gguf file».

### 3.1 Квантование `--quant COMP=FMT[,...]` (repeatable)

Компоненты: `dense`, `exl3-dense`, `drafter`/`draft`, `kv`, `vision`.
- `dense`: `auto|native|bf16|fp8|mxfp8|int8|int4` → `weights::parse_dense()`; `native`/`auto` сбрасывают override и ставят `dense_repack = DenseRepackMode::native|auto_pick`; явный fp8 → `DenseRepackMode::fp8`, иначе `native` (`args.cpp:851-868`).
- `drafter`: только `int4|int8|bf16` (`k_drafter_quant_names`, `args.cpp:87-91`).
- `kv`: `kv::parse()` / `kv::k_format_names` (форматы KV — см. документ 04).
- `vision`: `auto|bf16|fp8|mxfp8|nvfp4|int8|int4` (`gpu::parse_vision`).

### 3.2 Контекст и планирование

| Флаг | Значения | Куда идёт в `Options` |
|---|---|---|
| `--ctx N\|auto` | N ≥ 16 или `auto`/`auto:CAP` | `overrides.ctx = parse_ctx_limit()` → `gpu::CtxLimit{mode, tokens}`; `auto` = `CtxMode::auto_uncapped()`, `auto:CAP` = `auto_fit` с cap (options.cpp:255-270) |
| `--profile {auto,3090,4090,5090,none}` | пресет GPU | `preset` (`gpu::Preset`) |
| `--prefill-chunk N` | > 0 | `overrides.prefill_chunk_tokens` |
| `--device N` | ≥ 0 | `device_index` |
| `--gpu-plan` | флаг | dry-run план памяти без загрузки весов (`run_gpu_plan_dry_run`) |

### 3.3 Бюджеты памяти

- `--vram-budget SIZE|auto` (`args.cpp:694-696`): «auto: free VRAM; MoE experts spill to pinned host RAM». Парсится `parse_vram_budget()` (options.cpp:334-346): `auto`/off-токены → **0** (= авто), иначе обязательный суффикс единиц, диапазон `(0, 1024gb]` (`k_max_vram_budget_bytes = 1024<<30`). Итог → `Options.vram_budget_bytes`.
- `--vram-reserve SIZE|off` / `--vram-reserve-mib N` (взаимоисключающие): `parse_vram_reserve()` — bare-число трактуется как MiB; off → 0. → `Options.vram_reserve_bytes` (`optional<size_t>`).
- `--kv-host-budget SIZE|auto|off` → `parse_host_budget()` (options.cpp:292-320): `auto` → `tier::HostMode::auto_size`; off/0 → `disabled`; иначе `fixed_bytes` с `host_budget_bytes` ≤ `k_max_ram_budget_bytes` (16384 GB). → `Options.tier` (`tier::Settings`).
- `--kv-disk off|auto|DIR` (+alias `--kv-disk-dir`): `auto` → `default_kv_disk_dir()` = `$SEPPIA_KV_DISK_DIR` → `$XDG_CACHE_HOME/seppia/kv` → `~/.cache/seppia/kv` (options.cpp:204-228). off → сброс `tier.disk_dir`/`disk_budget_bytes`.
- `--kv-disk-budget SIZE`: только если задан `--kv-disk` (или env); иначе `ArgError`. Дефолт при включённом disk_dir: `tier::k_default_disk_budget_bytes` (help-текст: «default: 16gb», options.cpp:1062-1064).
- `--moe-host-budget SIZE|auto|off` / legacy `--moe-host-mb` (взаимоисключающие): `parse_moe_host()` → `parse_auto_off_mib_bytes` — `auto`→nullopt, off→0, bare-число = MiB. → `Options.moe_host_bytes`.
- `--spill-mode {auto,hybrid,gpu}` → `Options.spill_mode` (`SpillMode`, enum из `k_spill_mode_names`; «auto, hybrid (CPU miss + GPU LRU), or gpu»).
- `--lm-head-q6 on|off` (дефолт off): квантовать lm_head в Q6_K при загрузке → `Options.lm_head_q6`.
- `--peer-gpus LIST`, `--plan-reclaim CARD:SIZE` / `--plan-reclaim-mib` (взаимоисключающие) — multi-GPU/Tier-1 offload и dry-run planning.
- `--ple-cache auto|off|SIZE`, `--ple-io {…}`, `--ple-path` — PLE (per-layer embeddings) n-gram таблица.
- `--model-cache SIZE|off` (serve): RAM-парковка выгруженных моделей через Linux VMM (`parse_model_cache_bytes`, serve_args.cpp:408-421, off → 0).

### 3.4 KV-пул и парковка

- `--kv-grow on|off` (дефолт on, bare=on): рост KV через CUDA VMM → `Options.kv_grow`.
- `--kv-resident auto|off|N`: «host-RAM-streamed sparse KV with VRAM resident window of N tokens» → `kv_resident_mode` (`auto_pick|off|fixed`) + `kv_resident_tokens` (options.cpp:272-290).
- `--kv-pool-tokens N|off`, `--kv-pool-floor-tokens N` (advanced): cap extent пула / минимум отображённых токенов при загрузке.
- `--min-park-tokens N` (дефолт 256): минимум длины промпта для KV-парковки → `tier.min_park_tokens`.
- `--cache-isolation {global,tenant,off}` (дефолт global): изоляция prefix-кэша; `off` конфликтует с `--kv-host-budget`/`--kv-disk`/`--kv-disk-budget`/`--checkpoint-slots>0` (args.cpp:1084-1098).
- `--max-batch auto|N` (1..64): `max_batch_slots` (0 = auto).
- `--checkpoint-slots auto|N` (0..32): рекуррентные чекпоинты в VRAM.
- `--itl-target-ms N` (0=off): целевая inter-token latency для chunked prefill.
- `--kv-idle-reclaim-ms MS` (дефолт 60000, 0=off): задержка перед elastic VMM shrink KV.
- `--multi-slot-spec on|off` (дефолт on): multi-slot спекул. декодирование.

### 3.5 Drafter / speculative

- `--drafter {auto,none,dspark,dflash2,mtp,suffix,hybrid}` (значения из `draft::k_kind_names`, `auto` добавляется первым; `args.cpp:657-661`). `--spec` = шорткат `--drafter dspark`; `--drafter` и `--spec` взаимоисключающие.
- `--drafter-path PATH` (дефолт-поиск: `<MODEL>/dflash2` или `<MODEL>-DFlash2`), `--draft-shortlist`, `--suffix-corpus`, `--min-confidence F` (дефолт 0.8), `--draft-tokens N` (дефолт 7, диапазон [1,16], клампится по drafter-у: ≤7 для dspark/mtp/suffix, ≤block_size-1 для dflash2), `--draft-experts N` (0=all, [3,128]), `--draft-profile PATH`.
- `--prompt-skip on|off` (дефолт on), `--embed-host auto|on|off` (bare=on), `--cuda-graphs on|off` (дефолт on), `--strict-fastpath on|off` (дефолт off), `--qcache on|off` (дефолт on) + `--qcache-dir`.
- Прочее: `--lora PATH[:SCALE]` (repeatable, fold в dense при загрузке), `--extra-weights`, `--verify-pack` (SHA-256 всех архивов Pack v3), `--layer-policy SPEC`, `--quant-override-dir`, `--ablate`, `--steer`/`--steer-scale`, `--control-vector [PATH[:SCALE]...]`, `--control-vector-layer-range START:END`, `--vision {auto,on,off,resident,dynamic,PATH}` (+`--no-vision`), `--vision-path`/`--mmproj`.

### 3.6 Серверные флаги (`serve_args.cpp:155-251`, кратко — подробности в документе 06)

`--host` (дефолт `127.0.0.1`), `--port` (дефолт **8003**), `--listen HOST:PORT` (взаимоисключ. с host/port; IPv6 `[::1]:port`), `--admin-host/--admin-port` (0=shared), `--api-key/--api-key-file` (+env `SEPPIA_API_KEY`), `--admin-api-key[-file]` (+env), `--unsafe-admin-no-auth`, `--model ID=PATH[:cards=0]` (repeatable multi-model), `--models-config JSON`, `--models-preset INI` (env `SEPPIA_MODELS_PRESET`), `--max-loaded-models` (дефолт 1), `--queue-timeout-s` (60), `--drain-timeout-s` (30), `--max-connections` (1024), `--max-queue` (64), `--zdr` (zero data retention: запрещает `--kv-disk`, `--kv-disk-budget`, `--kv-host-budget`, `--checkpoint-slots>0`, `--cache-isolation != off`), `--max-model-len`, `--model-id`, `--log-level` (TRACE..OFF, дефолт INFO), `--log-format text|json`, `--banner on|off` (env `SEPPIA_BANNER`), `--hud`, `--cors-origin` (дефолт `*`, `off` отключает; env `SEPPIA_CORS_ORIGIN`), `--lang` (env `SEPPIA_LANG`, `auto` → `LC_ALL`/`LANG`), сэмплинг-дефолты: `--temperature` (дефолт поля `-1.0` = «не задан»), `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty` (1.0), `--repeat-last-n`, `--structured-outputs on|off` (дефолт on), `--default-effort`, `--thinking-max-tokens` (0=off), **`--thinking-answer-reserve N` (дефолт 512, 0=off)**, **`--thinking-loop-guard off|on|N` (дефолт off; on = `text::k_default_thinking_loop_ngram_tokens`; N ∈ [8,128]; `parse_thinking_loop_guard`, serve_args.cpp:423-434)**, `--thinking-close-note`, `--thinking-loop-note`, `--image-max-tokens` (4096), `--max-images` (16), `--max-image-tokens` (32768), `--stats-history` (240), `--rpm-limit`, `--tpm-limit`, `--lora-dir`.

---

## 4. Поток: флаг → `Options` → `ResolvedOptions` → план памяти

### 4.1 `build_engine_options()` (`args.cpp:832-1132`)

Порядок:
1. `Options opt = options_from_env()` — **все настройки сначала читаются из окружения** (options.cpp:470-739): `SEPPIA_MODEL`/`SEPPIA_MODEL_PATH`, `SEPPIA_VISION_PATH`, `SEPPIA_PLE_PATH`, `SEPPIA_PLE_IO`, `SEPPIA_PLE_CACHE`, `SEPPIA_DEVICE`, `SEPPIA_PROFILE`, `SEPPIA_QUANT`, `SEPPIA_DENSE`, `SEPPIA_EXL3_DENSE`, `SEPPIA_DRAFT_QUANT`/`SEPPIA_DRAFTER_QUANT`, `SEPPIA_KV`, `SEPPIA_VISION_QUANT`, `SEPPIA_CTX`, `SEPPIA_PREFILL_CHUNK`, `SEPPIA_DRAFTER`, `SEPPIA_DRAFTER_PATH`, `SEPPIA_DRAFT_SHORTLIST`, `SEPPIA_SUFFIX_CORPUS`, `SEPPIA_MIN_CONFIDENCE`, `SEPPIA_DRAFT_TOKENS`, `SEPPIA_DRAFT_EXPERTS`, `SEPPIA_DRAFT_PROFILE`, `SEPPIA_PROMPT_SKIP`, `SEPPIA_DFLASH2_VOCAB`, `SEPPIA_DFLASH2_HOST_CODEBOOKS`, `SEPPIA_DFLASH2_SUFFIX`, `SEPPIA_EMBED_HOST`, `SEPPIA_VISION`, `SEPPIA_VISION_RESIDENT`, `SEPPIA_VRAM_BUDGET`, `SEPPIA_VRAM_RESERVE_MIB`, `SEPPIA_VRAM_RESERVE`, `SEPPIA_MOE_HOST_MB`, `SEPPIA_MOE_HOST_BUDGET`, `SEPPIA_SPILL_MODE`, `SEPPIA_LM_HEAD_Q6`, `SEPPIA_PEER_GPUS`, `SEPPIA_VERIFY_PACK`, `SEPPIA_LAYER_POLICY`, `SEPPIA_QUANT_OVERRIDE_DIR`, `SEPPIA_ABLATE`, `SEPPIA_STEER`, `SEPPIA_STEER_SCALE`, `SEPPIA_CONTROL_VECTOR`, `SEPPIA_CONTROL_VECTOR_LAYER_RANGE`, `SEPPIA_KV_HOST_BUDGET`, `SEPPIA_KV_DISK_DIR`, `SEPPIA_KV_DISK_BUDGET`, `SEPPIA_MIN_PARK_TOKENS`, `SEPPIA_CUDA_GRAPHS`, `SEPPIA_STRICT_FASTPATH`, `SEPPIA_MULTI_SLOT_SPEC`, `SEPPIA_KV_GROW`, `SEPPIA_KV_POOL_TOKENS`, `SEPPIA_KV_POOL_FLOOR_TOKENS`, `SEPPIA_KV_RESIDENT`, `SEPPIA_PRUNED_UNEMBED`, `SEPPIA_MAX_BATCH`, `SEPPIA_CHECKPOINT_SLOTS`, `SEPPIA_CACHE_ISOLATION`, `SEPPIA_ITL_TARGET_MS`, `SEPPIA_KV_IDLE_RECLAIM_MS`, `SEPPIA_L2_HINTS`, `SEPPIA_PDL`, `SEPPIA_MOE_MMA`.
2. CLI-флаги перекрывают env только при `ap.given(...)` (явно задан) — каждый блок `if (ap.given("--..."))` в `build_engine_options`.
3. qcache: `SEPPIA_NO_QCACHE`/`SEPPIA_QCACHE` env + `--qcache*`; `weights::qcache::configure()`.
4. `validate_options(opt)` (options.cpp:741-980) — полный набор инвариантов: диапазоны `max_batch_slots [0,64]`, `checkpoint_slots [0,32]`, `kv_pool_tokens ≥ 16` и `floor ≤ pool`, `drafter.max_tokens [1,16]`, `max_active_experts 0|[3,128]`, `draft-profile` (JSON-массив или список ID, [0,128), без дублей), `--kv-resident fixed` несовместим с sealed KV-форматом, `--peer-gpus` не содержат primary device, и т.д.

### 4.2 `resolve_options()` (options.cpp:1000-1012)

`ResolvedOptions { Options options; gpu::Profile profile; weights::Policy weight_policy; }`:
- `gpu::pick(facts, options.preset, options.overrides, model)` → профиль GPU (precision.dense/kv/vision/draft, drafter по дефолту, prefill_chunk_tokens, vision_mode);
- `resolve_weight_policy()` → `weights::Policy` (применяет `--layer-policy` overrides, `--lm-head-q6` → `head = q6_k`).

### 4.3 `plan_model_memory()` (options.cpp:1386-1633) — ядро авто-бюджетинга

Ключевые шаги (подробная математика — в документе 02):
1. `out.facts` из `gpu::Facts` первичного устройства (`total_vram_bytes`, `mem_bw_gbps`, …).
2. Если задан `vram_budget_bytes > 0`: `probe.vram_budget_bytes = vram::effective_vram_budget_bytes(budget, process_used_bytes, cap_safety)`, где `cap_safety = min(reserve, k_min_safety_bytes=128MiB)` или `k_min_safety_bytes` (`memory_cost.h:142-148`).
3. `models::probe_footprint()` → `ModelFootprint` (байты dense/experts/KV/drafter/vision/edit-blob).
4. `resolve_drafter()` (options.cpp:1079-1143): явный `--drafter` > profile-default > auto-detection (DFlash2 path → `dflash2`; иначе family `default_drafter` при наличии MTP; suffix-corpus поднимает до `hybrid`); при нехватке VRAM — fallback на `none` с причиной `"insufficient VRAM"`.
5. `build_plan_request()` (options.cpp:1145-1194): заполняет `gpu::PlanRequest` — ctx, max_batch (явный или 64), `max_decode_m = has_drafter ? 8 : 1`, kv_format, kv_grow/resident/pool, host-бюджеты, `lm_head_q6`, vision preference, `charge_park_bounce` (cache_isolation≠off И host_mode≠disabled), `charge_blas_workspace=true`.
6. `mem::plan(devices, host, footprint, req)` → `gpu::MemoryPlan` (раскладка по VRAM/RAM/disk, `is_feasible`, `fitted_ctx_tokens`, residency). При нехватки места и не-обязательном drafter — повтор без drafter (`drafter_dropped_for_vram`).
7. DFlash2-специфика: `place_dflash2()` (options.cpp:1280-1348) — measure-хук `measure_drafter`, перебор форматов drafter, бинарный поиск `largest_fitting` по контексту при `auto_fit`.
8. `plan_auto_spec()` → `draft::solve_auto_spec_budget()` — авто-подбор `max_verify_nodes`, `initial_mtp_depth`, формата drafter (детали в документе 05).
9. Итог: `cfg.max_ctx_tokens` = `fitted_ctx_tokens` или (uncapped auto ? `max_position_embeddings` : profile.ctx.tokens) (options.cpp:1250-1258); `steady_vram_floor_bytes` = min(planned floor, `vram::steady_floor_bytes(is_wddm, vram, reserve)`).

### 4.4 Формулы резерва VRAM (`include/seppia/memory_cost.h`)

```
safety_bytes(raw)          = clamp(raw/16, 128 MiB, 512 MiB)
wddm_steady_floor(vram)    = vram<6GiB ? 448MiB : <10GiB ? 640MiB : <15GiB ? 960MiB : 1280MiB
steady_floor               = explicit_reserve | (is_wddm ? wddm_steady_floor(total) : 128 MiB)
startup_floor              = explicit_reserve | max(safety_bytes(free), steady_floor)
effective_vram_budget(u, used, safety) = max(1, u - (used + safety))     // u=0 → 0 (auto)
usable_with_floor(free, floor, cap, fixed, owned)
    = min(free-floor, cap ? cap-owned : free-floor) - fixed
free = min(cuda_free, nvml_free) (если NVML доступен); UMA: min(free, host_avail)
```

- `k_min_safety_bytes = 128 MiB`, `k_max_safety_bytes = 512 MiB` (`memory_cost.h:9-10`).
- **На 12 GB GPU (RTX 5070) без WDDM и без явного reserve**: steady floor = 128 MiB, startup floor = max(free/16 в границах [128,512] MiB, 128 MiB). На Windows WDDM — 448/640/960/1280 MiB по размеру VRAM (12 GB → 960 MiB).
- Host pin-бюджет: `compute_pin_headroom_bytes()` (`memory_cost.h:201-219`): Linux `clamp(total_ram/16, 1-2 GiB)`, WDDM-host `clamp(total_ram/8, 2-4 GiB)`, <4 GiB RAM → `total_ram/4`. `compute_pin_budget()` (`:221-244`): Windows commit-cap `min(4352 MiB, total/4)`; unified memory → 0.
- `auto_host_kv_budget_bytes()` (`vram.h:184-193`): `min(avail_pin, max(2*snapshot, total_ram/2 - pinned))`, округлено вниз до страницы.
- KV-extent: `compute_kv_extent()` (`memory_cost.h:287-339`) — страницы × stride планов (K/V/aux/index), выравнивание по granularity; режим `kv_resident`: VRAM только для index-плана + slab-планы в pinned host RAM (`k_kv_resident_slab_pages=512`, align 256 B).
- `reconcile_pages()` (`:372-406`): бинарный поиск (≤31 итераций) максимального числа KV-страниц, влезающих в `free - steady_floor + elastic_reclaimable` и host-бюджет.

### 4.5 `auto`-дефолты сводкой

| Значение `auto` | Что подставляется |
|---|---|
| `--vram-budget auto` | `vram_budget_bytes=0` → бюджет = free VRAM минус floor/safety (см. 4.4); MoE-эксперты spill-ятся в pinned RAM |
| `--ctx auto` | `CtxMode::auto_uncapped` → fit по памяти; итог `max_position_embeddings` или 65536 (options.cpp:1253-1256) |
| `--drafter auto` | profile default; при наличии DFlash2-чекпоинта → `dflash2`; family `default_drafter` (напр. `mtp`/`dspark`) при наличии native MTP |
| `--kv-host-budget auto` | `HostMode::auto_size` → `auto_host_kv_budget_bytes()` |
| `--kv-disk auto` | `$SEPPIA_KV_DISK_DIR` → `$XDG_CACHE_HOME/seppia/kv` → `~/.cache/seppia/kv` |
| `--embed-host auto` | `overrides.is_embed_host = nullopt` → решается планировщиком |
| `--kv-resident auto` | `KvResidentMode::auto_pick` |
| `--spill-mode auto` | `SpillMode::auto_pick` (hybrid/gpu по данным) |
| `--max-batch auto` | `max_batch_slots=0` → `auto_expand_slots` в pool limits |
| `--checkpoint-slots auto` | `nullopt` → family default |
| `--profile auto` | `gpu::Preset::auto_pick` |

---

## 5. Команды: что делают

- **`serve`** (`src/cli/serve.cpp`): `add_flags(ServeFlags)` → `parse` → `resolve_serve_env` (ключи из env/file, locale) → `check_flags` → `build_engine_options` → (опц.) `--gpu-plan` dry-run → `resolve_sampling` → `ModelSpec` (preset/config/CLI) → `open_engine()` (или lazy `ModelRouter`) → `serve::Server` + `bind(host, port)` → поток `listen()`, главный поток ждёт сигнал (`os::SignalWaiter`), затем `start_drain(drain_timeout_s)`.
- **`plan`** (`plan_core.cpp`): `validate_options` → hardware probe → `models::detect_model` → `plan_model_memory` → `format_plan(plan, json)`; infeasible → rc=2 + `reject_reason`.
- **`bench`, `ppl`, `validate`, `warmup`, `suffix-build`, `doctor`**: обёртки над тем же `EngineFlags`/`build_engine_options`; см. `src/cli/{bench,ppl_eval,validate_core,warm,suffix_build,doctor_core}.cpp`.

## 6. Замечания для оптимизации под RTX 5070 (12 GB, sm_120)

- Сборка: `cmake --preset sm120` (`CMAKE_CUDA_ARCHITECTURES=120`) — но `sm_120a`-ядра (block-scaled MMA, NVFP4 TC) компилируются только при `SEPPIA_HAS_SM120A_ENABLED`, которое требует явного указания `120a`/`120f` в `CMAKE_CUDA_ARCHITECTURES` (например `120a`) и CUDA ≥ 12.8. Пресет `sm120` ставит просто `120` — для 5070 (consumer Blackwell, compute capability 12.0) это корректно; ветки `120a` — для «advanced»-фич (RTX PRO 6000). Проверять фактическую поддержку: `gpu::Facts.supports_nvfp4_gemm`, `SEPPIA_HAS_SM120A` defines.
- 12 GB VRAM: `--vram-budget auto` посчитает бюджет как free−(128..512 MiB safety); при WDDM-аналоге (не наш случай, Linux) — другие флаворы. MoE-эксперты будут spill-иться в pinned RAM (`--moe-host-budget auto`).
- Сторона CLI: все горячие переключатели (`--spill-mode`, `--kv-*`, `--ctx auto`) маппятся прямо в `Options`/`tier::Settings`/`gpu::PlanRequest` — см. таблицу в §3.