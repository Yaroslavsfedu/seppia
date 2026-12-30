# OPT_MAP.md — карта оптимизации seppia (цель: RTX 5070 12 GB, sm_120)

Навигационный слой поверх пофайловой базы знаний. Срез по коммиту `f6590195`.
База: 736 файлов, 711 630 строк. Все факты — из исходников и томов deep_XX.

## 0. Структура базы знаний

| Файл | Что это |
|---|---|
| `deep_01…deep_07` | канон: пофайловая документация (структуры/функции/алгоритмы), порядок = дерево исходников |
| `TOPICS.md` | индекс 736 разделов по томам (путь → том) |
| `FILES_INDEX.tsv` | машиночитаемый индекс: `path / lines / volume / category`, отсортирован по пути |
| `00_INDEX.md … 06_SERVER_SCHEDULER_AND_BATCHING.md` | тематические документы (hot path, загрузка, ядра, KV, spec-dec, сервер) |
| `PROGRESS.md` | чек-лист покрытия 736/736 |
| `OPT_MAP.md` | этот файл: домены оптимизации + runtime-ручки |

## 1. Раскладка кодовой базы (FILES_INDEX.tsv, сводка)

| Категория | Файлов | Строк | Том |
|---|---:|---:|---|
| public-api (include/seppia) | 16 | 4 370 | deep_01 |
| core | 35 | 13 331 | deep_01 |
| cuda | 26 | 6 326 | deep_01 |
| mem | 11 | 5 275 | deep_02 |
| tier | 12 | 4 165 | deep_02 |
| weights | 31 | 10 587 | deep_02 |
| lora | 7 | 3 290 | deep_02 |
| kernels-common | 23 | 5 179 | deep_03 |
| kernels-dense | 42 | 27 715 | deep_03 |
| kernels-moe | 41 | 25 473 | deep_03 |
| kernels-blas | 2 | 1 174 | deep_03 |
| kernels-attn | 48 | 31 575 | deep_04 |
| kernels-gdn | 9 | 8 095 | deep_04 |
| kernels-head | 11 | 8 651 | deep_04 |
| kernels-norm | 4 | 824 | deep_04 |
| kernels-rope | 2 | 340 | deep_04 |
| kernels-control | 2 | 415 | deep_04 |
| nn | 21 | 5 311 | deep_05 |
| models-common | 106 | 53 191 | deep_05 |
| models-deepseek | 29 | 11 036 | deep_06 |
| models-inkling2 | 35 | 20 238 | deep_06 |
| models-muse_glimmer | 20 | 7 510 | deep_06 |
| models-nemochonk | 31 | 17 064 | deep_06 |
| models-qwen35 | 17 | 7 723 | deep_06 |
| models-qwen4 | 26 | 17 745 | deep_06 |
| engine | 27 | 16 232 | deep_07 |
| serve | 34 | 16 912 | deep_07 |
| text | 23 | 13 883 | deep_07 |
| image | 4 | 940 | deep_07 |
| cli | 41 | 11 245 | deep_07 |

## 2. Hot path одного токена (decode)

```
HTTP-поток (serve/reactor.cpp, shard_loop) ──handle──▶ engine/scheduler.cpp
    ──Job──▶ engine/loop.cpp (Loop::generate, единственный GPU-поток)
      ├─ admit_one → prefill-чанки (SEPPIA_PREFILL_CHUNK, по умолчанию 2048)
      ├─ drafter.propose_slots (models/common/*, без sync)
      ├─ verify-батч: CUDA graph (cuda/graph.h + loop_decode.cpp)
      ├─ KV: page-append, seal_step (engine/kv_pool.cpp, kernels/attn/*seal*)
      ├─ Sampler::download_and_commit — ЕДИНСТВЕННЫЙ sync на раунд
      │    (только через src/cuda/check.h: cuda::sync_download)
      └─ on_tokens → Job::push_bounded → SSE pump (serve/reactor.cpp pump_sse)
```

Точки синхронизации изолированы в `src/cuda/check.h`; perf_lint запрещает
`cudaDeviceSynchronize`/hot-loop sync-alloc где угодно ещё (AGENTS.md §1).

## 3. Домены оптимизации

### 3.1 VRAM и бюджет памяти (цель 12 GB)
- `src/mem/` (11 файлов) — планирование headroom, pin-бюджет; `src/core/os/mem.cpp`.
- `src/cuda/`: `arena.h`, `vmm.h`, `heap.h`, `buffer.h`, `pinned_ring.h`, `l2_window.h`, `dma.h`, `doorbell.h`, `uploader.h`.
- Ручки: `SEPPIA_VRAM_BUDGET`, `SEPPIA_VRAM_RESERVE`, `SEPPIA_VRAM_RESERVE_MIB` (engine/options.cpp); `SEPPIA_HOST_RAM_MB`, `SEPPIA_HOST_PIN_LIMIT_MB`, `SEPPIA_HOST_PIN_HEADROOM_MB` (core/os/mem.cpp); `SEPPIA_EMBED_HOST`, `SEPPIA_MOE_HOST_BUDGET`, `SEPPIA_MOE_HOST_MB`, `SEPPIA_KV_HOST_BUDGET`.
- Том: deep_01 (cuda), deep_02 (mem/tier).

### 3.2 KV-кэш и tiering
- `src/engine/`: `kv_pool.cpp`, `kv_pool_tier.cpp`, `kv_pool_vmm.cpp`, `kv_state.cpp`, `kv_hash.cpp` (deep_07).
- `src/tier/` (12 файлов) — SealKV CPTC-кодек, eviction, чекпоинты (deep_02; тематически 04_KV_CACHE_AND_SEALKV.md).
- Ядра кодеков: `src/kernels/attn/kv_codec.cuh`, `kv_codec_bits.cuh`, `seal_codec.cuh`, `kv_resident.cu`, `decode_seal*.cu` (deep_04).
- Ручки: `SEPPIA_KV`, `SEPPIA_KV_GROW`, `SEPPIA_KV_POOL_TOKENS`, `SEPPIA_KV_POOL_FLOOR_TOKENS`, `SEPPIA_KV_RESIDENT`, `SEPPIA_KV_DISK_DIR`, `SEPPIA_KV_DISK_BUDGET`, `SEPPIA_KV_IDLE_RECLAIM_MS`, `SEPPIA_MIN_PARK_TOKENS`, `SEPPIA_LAYER_POLICY`, `SEPPIA_NO_QCACHE`/`SEPPIA_QCACHE`/`SEPPIA_QCACHE_DIR` (weights/qcache.cpp), `SEPPIA_DEBUG_POISON_KV` (models/common/elastic.cpp).

### 3.3 Вычислительные ядра
- `src/kernels/blas/` (2 файла) — GEMM/cublasLt; heuristic только здесь (perf-lint `uncached-lt-heuristic`).
- `src/kernels/dense/` (42) — dense GEMV/GEMM; `block_gemm_120a.cu`, `nvfp4_quant_120a.cu`.
- `src/kernels/moe/` (41) — route/wgemm/spill; `wgemm_120a.cu`, `wgemm_mxfp4_120a.cu`, `wgemm_mxfp8_120a.cu`, `nvfp4_bf16tc_120a.cu`, `down_120a.cu`, `up_120a.cu`.
- `src/kernels/attn/` (48) — decode (m1/tc/paged/seal), prefill, `gqa_*`, `mla_*`, `qsa_*`, `sparse_indexer.cu`, `gqa_prefill_sparse_120a.cu`, `qsa_select_120a.cu`.
- `src/kernels/{gdn,head,norm,rope,common,control}` — GDN, lm-head/pruned-unembed, RMSNorm/LayerNorm, RoPE, arch.cuh/mma.cuh/nvfp4_quant.cuh, dispatch.
- Ручки: `SEPPIA_MOE_MMA`, `SEPPIA_L2_HINTS`, `SEPPIA_PDL`, `SEPPIA_CUDA_GRAPHS`, `SEPPIA_STRICT_FASTPATH`, `SEPPIA_DENSE`, `SEPPIA_EXL3_DENSE`, `SEPPIA_LM_HEAD_Q6`, `SEPPIA_PRUNED_UNEMBED`, `SEPPIA_QUANT`, `SEPPIA_SPILL_MODE`.
- Том: deep_03 (common/dense/moe/blas), deep_04 (attn/gdn/head/norm/rope/control).

### 3.4 CUDA-графы и конвейер запуска
- `src/cuda/graph.h`, `stream.h`, `dma.h`, `doorbell.h`, `pinned_ring.h`, `uploader.h`, `l2_window.h`; `src/core/dma_wave.{h,cpp}`.
- Ручки: `SEPPIA_CUDA_GRAPHS`, `SEPPIA_PDL`.
- Том: deep_01.

### 3.5 Планировщик и батчинг
- `src/engine/`: `loop.cpp`, `loop_decode.cpp`, `loop_tier.cpp`, `scheduler.cpp`, `plan.cpp`, `live.cpp`, `memory_map.cpp`, `options.cpp`.
- Ручки: `SEPPIA_MAX_BATCH`, `SEPPIA_PREFILL_CHUNK`, `SEPPIA_ITL_TARGET_MS`, `SEPPIA_CHECKPOINT_SLOTS`, `SEPPIA_CTX`, `SEPPIA_DEVICE`, `SEPPIA_ABLATE`, `SEPPIA_PROMPT_SKIP`.
- Том: deep_07.

### 3.6 Спекулятивное декодирование
- Drafter'ы в `src/models/common/` (dspark/dflash2/mtp/suffix/hybrid) — deep_05; verify/tree — deep_07 (`engine/loop_decode.cpp`).
- Ручки: `SEPPIA_DRAFTER`, `SEPPIA_DRAFTER_PATH`, `SEPPIA_DRAFTER_QUANT`, `SEPPIA_DRAFT_QUANT`, `SEPPIA_DRAFT_TOKENS`, `SEPPIA_DRAFT_EXPERTS`, `SEPPIA_DRAFT_SHORTLIST`, `SEPPIA_DRAFT_PROFILE`, `SEPPIA_TREE_SPEC` (inkling2/dspark), `SEPPIA_MULTI_SLOT_SPEC`, `SEPPIA_MIN_CONFIDENCE`, `SEPPIA_MTP_STEPS`/`SEPPIA_MTP_SUFFIX`/`SEPPIA_MTP_VOCAB` (qwen4/mtp), `SEPPIA_DFLASH2_HOST_CODEBOOKS`/`SEPPIA_DFLASH2_SUFFIX`/`SEPPIA_DFLASH2_VOCAB`, `SEPPIA_SUFFIX_CORPUS`, `SEPPIA_VERIFY_PACK`.

### 3.7 Загрузка весов и tiering
- `src/weights/` (31 файл) — GGUF/Safetensors/pack_v3/EXL3, `qcache.cpp`; `src/core/load_plan.cpp`; per-family `load.cpp`.
- Ручки: `SEPPIA_MODEL`, `SEPPIA_MODEL_PATH`, `SEPPIA_MODELS` (weights/io/checkpoint.cpp), `SEPPIA_MODELS_PRESET` (cli/serve_args.cpp), `SEPPIA_QUANT`, `SEPPIA_QUANT_OVERRIDE_DIR`, `SEPPIA_PLE_PATH`/`SEPPIA_PLE_CACHE`/`SEPPIA_PLE_IO`/`SEPPIA_PLE_PREFAULT` (qwen4/ple.cpp), `SEPPIA_VISION`/`SEPPIA_VISION_PATH`/`SEPPIA_VISION_QUANT`/`SEPPIA_VISION_RESIDENT`.
- Том: deep_02; тематически 02_MODEL_LOADER_AND_MEMORY_MANAGER.md.

### 3.8 семейства моделей
- qwen4 (26 файлов + `kernels/`: ple_dequant.cuh, hc_cluster.cu, ops.cu, slots.cu), qwen35, deepseek, inkling2, nemochonk, muse_glimmer; общий код — `models/common` (106 файлов). Том: deep_05/deep_06.

### 3.9 Токенизация и text-конвейер
- `src/text/tokenizer.cpp` — BPE hot/cold grid, rank-BPE (tekken/tiktoken), added-token buckets, параллельный `EncodePool`; ручка `SEPPIA_TOKENIZER_THREADS` (clamp 1..16, по умолчанию ~физ.ядра/2 с учётом cgroup-квоты).
- `jinja`, `grammar` (GBN), `chat*`, `pretokenize`, `pyjson`, `unicode` — том deep_07.

### 3.10 Сервер
- `src/serve/reactor.cpp` — шардированный non-blocking HTTP/1.1 (до 4 шардов), inbox-очередь, SSE-пампинг с heartbeat; `router.cpp`, `pipeline.cpp` (Zdr/кэши), `protocol.*` (OpenAI/Anthropic/Responses), `chat.cpp`, `admin.*`, `metrics/telemetry/trace`.
- Ручки: `SEPPIA_LISTEN`, `SEPPIA_API_KEY`, `SEPPIA_ADMIN_API_KEY`, `SEPPIA_CORS_ORIGIN`, `SEPPIA_LANG`, `SEPPIA_BANNER`, `SEPPIA_STEER`, `SEPPIA_STEER_SCALE`, `SEPPIA_CACHE_ISOLATION`, `SEPPIA_CONTROL_VECTOR`, `SEPPIA_CONTROL_VECTOR_LAYER_RANGE`, `SEPPIA_PEER_GPUS`.

### 3.11 Диагностика и профилирование
- `src/core/perf.cpp` (runtime `[seppia:perf]`), `src/core/log.cpp` (zdr-санитизация), `src/serve/{metrics,telemetry,trace}.cpp`, `src/cli/bench.cpp`, `bench_suite.cpp`.
- Ручки: `SEPPIA_PROFILE`, `SEPPIA_STRICT_FASTPATH`, `SEPPIA_SIMULATE_WSL2`, `SEPPIA_DEBUG_POISON_KV`.
- Ворота (AGENTS.md): `scripts/premerge_gate.py`, `scripts/check_spills.py --strict-hot`, `scripts/release_gate_gpu.py`, `scripts/check_serve_identity.py`, `scripts/profile_nsys.sh`, `scripts/profile_ncu.sh`.

## 4. Runtime-ручки (90 env-ключей → файл-владелец)

| Ключ | Файл | Ключ | Файл |
|---|---|---|---|
| SEPPIA_ABLATE | engine/options.cpp | SEPPIA_MAX_BATCH | engine/options.cpp |
| SEPPIA_ADMIN_API_KEY | cli/serve_args.cpp | SEPPIA_MIN_CONFIDENCE | engine/options.cpp |
| SEPPIA_API_KEY | cli/serve_args.cpp | SEPPIA_MIN_PARK_TOKENS | engine/options.cpp |
| SEPPIA_BANNER | cli/serve.cpp | SEPPIA_MODEL | engine/options.cpp |
| SEPPIA_CACHE_ISOLATION | engine/options.cpp | SEPPIA_MODELS | weights/io/checkpoint.cpp |
| SEPPIA_CHECKPOINT_SLOTS | engine/options.cpp | SEPPIA_MODELS_PRESET | cli/serve_args.cpp |
| SEPPIA_CONTROL_VECTOR | engine/options.cpp | SEPPIA_MODEL_PATH | engine/options.cpp |
| SEPPIA_CONTROL_VECTOR_LAYER_RANGE | engine/options.cpp | SEPPIA_MOE_HOST_BUDGET | engine/options.cpp |
| SEPPIA_CORS_ORIGIN | cli/serve_args.cpp | SEPPIA_MOE_HOST_MB | engine/options.cpp |
| SEPPIA_CTX | engine/options.cpp | SEPPIA_MOE_MMA | engine/options.cpp |
| SEPPIA_CUDA_GRAPHS | engine/options.cpp | SEPPIA_MTP_STEPS | models/qwen4/mtp/load.cpp |
| SEPPIA_DEBUG_POISON_KV | models/common/elastic.cpp | SEPPIA_MTP_SUFFIX | models/qwen4/mtp/load.cpp |
| SEPPIA_DENSE | engine/options.cpp | SEPPIA_MTP_VOCAB | models/qwen4/mtp/load.cpp |
| SEPPIA_DEVICE | engine/options.cpp | SEPPIA_MULTI_SLOT_SPEC | engine/options.cpp |
| SEPPIA_DFLASH2_HOST_CODEBOOKS | engine/options.cpp | SEPPIA_NO_QCACHE | cli/args.cpp, weights/qcache.cpp |
| SEPPIA_DFLASH2_SUFFIX | engine/options.cpp | SEPPIA_PDL | engine/options.cpp |
| SEPPIA_DFLASH2_VOCAB | engine/options.cpp | SEPPIA_PEER_GPUS | engine/options.cpp |
| SEPPIA_DRAFTER | engine/options.cpp | SEPPIA_PLE_CACHE | engine/options.cpp |
| SEPPIA_DRAFTER_PATH | engine/options.cpp | SEPPIA_PLE_IO | engine/options.cpp |
| SEPPIA_DRAFTER_QUANT | engine/options.cpp | SEPPIA_PLE_PATH | engine/options.cpp, cli/doctor_core.cpp |
| SEPPIA_DRAFT_EXPERTS | engine/options.cpp | SEPPIA_PLE_PREFAULT | models/qwen4/ple.cpp |
| SEPPIA_DRAFT_PROFILE | engine/options.cpp | SEPPIA_PREFILL_CHUNK | engine/options.cpp |
| SEPPIA_DRAFT_QUANT | engine/options.cpp | SEPPIA_PROFILE | engine/options.cpp |
| SEPPIA_DRAFT_SHORTLIST | engine/options.cpp | SEPPIA_PROMPT_SKIP | engine/options.cpp |
| SEPPIA_DRAFT_TOKENS | engine/options.cpp | SEPPIA_PRUNED_UNEMBED | engine/options.cpp |
| SEPPIA_EMBED_HOST | engine/options.cpp | SEPPIA_QCACHE | cli/args.cpp |
| SEPPIA_EXL3_DENSE | engine/options.cpp | SEPPIA_QCACHE_DIR | weights/qcache.cpp |
| SEPPIA_HOST_PIN_HEADROOM_MB | core/os/mem.cpp | SEPPIA_QUANT | engine/options.cpp |
| SEPPIA_HOST_PIN_LIMIT_MB | core/os/mem.cpp | SEPPIA_QUANT_OVERRIDE_DIR | engine/options.cpp |
| SEPPIA_HOST_RAM_MB | core/os/mem.cpp | SEPPIA_SIMULATE_WSL2 | core/os/proc.cpp |
| SEPPIA_ITL_TARGET_MS | engine/options.cpp | SEPPIA_SPILL_MODE | engine/options.cpp |
| SEPPIA_KV | engine/options.cpp | SEPPIA_STEER | engine/options.cpp |
| SEPPIA_KV_DISK_BUDGET | engine/options.cpp | SEPPIA_STEER_SCALE | engine/options.cpp |
| SEPPIA_KV_DISK_DIR | engine/options.cpp | SEPPIA_STRICT_FASTPATH | engine/options.cpp |
| SEPPIA_KV_GROW | engine/options.cpp | SEPPIA_SUFFIX_CORPUS | engine/options.cpp, cli/doctor.cpp |
| SEPPIA_KV_HOST_BUDGET | engine/options.cpp | SEPPIA_TOKENIZER_THREADS | text/tokenizer.cpp |
| SEPPIA_KV_IDLE_RECLAIM_MS | engine/options.cpp | SEPPIA_TREE_SPEC | models/inkling2/dspark/load.cpp |
| SEPPIA_KV_POOL_FLOOR_TOKENS | engine/options.cpp | SEPPIA_VERIFY_PACK | engine/options.cpp |
| SEPPIA_KV_POOL_TOKENS | engine/options.cpp | SEPPIA_VISION | engine/options.cpp |
| SEPPIA_KV_RESIDENT | engine/options.cpp | SEPPIA_VISION_PATH | engine/options.cpp |
| SEPPIA_L2_HINTS | engine/options.cpp | SEPPIA_VISION_QUANT | engine/options.cpp |
| SEPPIA_LANG | cli/serve_args.cpp | SEPPIA_VISION_RESIDENT | engine/options.cpp |
| SEPPIA_LAYER_POLICY | engine/options.cpp | SEPPIA_VRAM_BUDGET | engine/options.cpp |
| SEPPIA_LISTEN | cli/serve_args.cpp | SEPPIA_VRAM_RESERVE | engine/options.cpp |
| SEPPIA_LM_HEAD_Q6 | engine/options.cpp | SEPPIA_VRAM_RESERVE_MIB | engine/options.cpp |

Парсинг опций — `src/engine/options.cpp` (deep_07); CLI-флаги — `src/cli/args.cpp`/`serve_args.cpp`.

## 5. специфика sm_120 (RTX 5070)

- Файлы под архитектуру: `kernels/attn/gqa_prefill_sparse_120a.cu`, `kernels/attn/qsa_select_120a.cu`, `kernels/{common,dense}/nvfp4_quant_120a.cu`, `kernels/dense/block_gemm_120a.cu`, `kernels/moe/{down,up,wgemm,wgemm_mxfp4,wgemm_mxfp8,nvfp4_bf16tc}_120a.cu`.
- Макроси ветвления: `SEPPIA_HAS_SM120_FAMILY` (30 использований), `SEPPIA_HAS_SM120A` (21), `SEPPIA_HAS_BLACKWELL_CVT`, `SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT`, `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT` — определения в `kernels/common/arch.cuh`.
- RTX 5070 = sm_120 (без `a`-фич); ядра с суффиксом `_120a` требуют sm_120a — проверять, какие пути активны на целевом GPU.
- Аудит spill'ей: `check_spills.py --strict-hot` покрывает sm_86/89/120/120a (0 hot spills: STACK:0 LOCAL:0, STL/LDL).
- Пресеты сборки: `CMakePresets.json` (sm86/sm89); для sm_120-сборки добавлять пресет/арх-флаги по аналогии.

## 6. Инварианты (не нарушать при оптимизации)

1. Единственный GPU-поток — `engine/loop.cpp`; sync только через `cuda::sync_*` (src/cuda/check.h).
2. `perf_lint.py --strict` блокирует: device-sync, hot-loop sync-alloc, raw getenv вне cli/options/os, upward-include'и слоёв, model-identifiers в shared-слоях (AGENTS.md §1).
3. Runtime-телеметрия `[seppia:perf]` печатается на каждый запрос; красный флаг = `decode_graph=OFF`/`spec_graph=OFF` (провал в eager).
4. Запрещены тихие fast-path fallback'ы без `perf::state().note(...)`.
5. Слои DAG ацикличны: `core → cuda → kernels → lora → nn → models → engine → serve → cli`; ветви `mem/weights/tier/text/image` feeding-only.

## 7. Быстрый индекс «симптом → файлы»

| Симптом | Смотреть |
|---|---|
| медленный decode | engine/loop_decode.cpp, models/common (sampler/drafter), SEPPIA_PROFILE, nsys `decode_round` |
| не влезает в 12 GB VRAM | mem/, options.cpp (`vram_budget`), SEPPIA_KV_POOL_TOKENS, SEPPIA_MOE_HOST_*, tier/ |
| медленный prefill | kernels/attn/gqa_prefill*, kernels/dense/block_gemm*, SEPPIA_PREFILL_CHUNK |
| MoE spill/троттлинг | kernels/moe/*spill*, SEPPIA_SPILL_MODE, SEPPIA_MOE_MMA |
| KV-eviction/диск | engine/kv_pool_tier.cpp, tier/, SEPPIA_KV_DISK_DIR, SEPPIA_KV_RESIDENT |
| токенизация CPU-bound | text/tokenizer.cpp (EncodePool), SEPPIA_TOKENIZER_THREADS |
| HTTP-задержка/SSE | serve/reactor.cpp (shards, pump_sse), serve/pipeline.cpp (Zdr) |
| graph replay пропал | cuda/graph.h, SEPPIA_CUDA_GRAPHS, `[seppia:perf]` decode_graph=OFF |
| spills на sm_120 | kernels/*_120a.cu, check_spills.py, arch.cuh/mma.cuh |
---

## 8. Статус-аддендум (2026-12-30, main `32d68a3c`)

- Эмпирическая проверка на RTX 5070 (рабочий `build/perf120a`, CUDA 13.5): `moe_mma=ON`, все графы ON, `l2_persist=OFF` («state exceeds L2», `cuda/l2_window.h:214`), spill активен в режиме `gpu` (11.7 ГБ экспертов вне GPU, 40/40 слоёв, MoE-кэш 90/96), scratch ≈1.25 ГБ, KV seal2 до 511760 токенов. Подробности — в `03_COMPUTE_KERNELS_AND_ARCHITECTURES.md` §12.
- Тезис §5/§11 (03) о некомпиле `*_120a` в пресете `sm120` опровергнут: regex архитектур матчит и голое `120`.
- Апстрим уже-incorporated: SM-aware grid'ы (`pick_persistent_grid`, `eff_sms`, per-device кэши SM), hardware e2m1/e4m3 cvt с fallback (`nvfp4_quant.cuh`), динамический crossover и profitable-гейт (`moe/isa.cpp`), prefill-prefetch (`schedule_prefetch_into`).
- Остаток резерва (требует nsys/ncu и A/B): кросс-слоевой prefetch промахов во время decode (I1), m-aware `require_profitable` (I4), windowing L2 persist под состояние GDN, rewrite GQA-decode (KV-трафик ÷8).
- Grid'ы `kv_resident`: SM-aware (ветка `perf/sm-aware-grid-sizing`, commit `9651a08d`).

### Аддендум-2 (тот же день, второй цикл): закрытые пункты и факты хоста

- **Нули в `/v1/stats` — не баг.** Сервер работает в режиме spill `gpu` (`--spill-mode {auto,hybrid,gpu}`, `include/seppia/types.h:184`): в `gpu`-режиме движок `SpillMoe` (crossover/profitability/CPU-miss) не создаётся, поэтому `hit_pct/cpu_misses/crossover_tokens/measured_pcie_gbps` legitimately нулевые; `mode` и слоты берутся из `summarize_spill_stats_plan` (`src/moe/cache_plan.cpp:211`). Гибридный движок — opt-in (`--spill-mode hybrid`), его поляpopulate'ятся только в нём.
- **Задача I8 (`cudaMemcpyBatchAsync`) уже реализована** в `src/cuda/dma.cpp` (`DmaBatch::copy_async`): CUDART ≥ 13000, wave-планирование, device-alias, note `pageable_h2d`, latched fallback на per-op `cudaMemcpyAsync` с `perf::state().note_engine("dma_batch_fallback")`. Делать нечего.
- **Fleet-аудит grid'ов завершён:** все decode-ядра attention SM-aware (`decode_m1.cu:515`, `decode_lb.cu:524`, `decode_tc.cu:784` — splits из `facts.sms`; `decode_paged.cu:1056` — work-proportional); `kv_resident` был единственным hardcoded-дефолтом (128 CTA) и исправлен в `perf/sm-aware-grid-sizing` (`9651a08d`). Остатков нет.
- **Факты хоста (2026-12-30):** PCIe Gen5 x16 активен; `vm.swappiness=100` (рекомендация P5 — 10); `HugePages_Total=0` (P5 — 2M-страницы под pinned-арены); probe PCIe = 16 МБ (адекватно); свободной RAM ~3 ГБ из 32 — машина в дефиците, тяжёлые сборки/профилирование только по отдельному окну.

### Аддендум-3 (третий цикл): аудит hot-path и spill-механики

- **TODO/FIXME/HACK в `src/`+`include/`: ноль.** Запуски ядер вне `src/kernels/` (lora/fold.cu, dspark.cu) — work-proportional (`blocks_for`, tokens), не требуют SM-коррекции.
- **`pick_persistent_grid`: все вызовы** (`gemv_native.cu:718,722`, `up_fast.cuh:457`, `up_kquant.cu:683`) берут `sms` из `facts`/`policy`. Единственный defensive-дефолт: `up_fast.cuh:447` — fallback `82` (SM-count RTX 3090), когда `policy.sms == 0`; путь практически мёртв (policy всегда из facts), помечено как observation, не правилось.
- **Raw `cudaMemcpyAsync` вне `DmaBatch`**: `uploader.cpp:549-557` — путь загрузки/перекишки весов (`reuse_copies`, per-device streams), не decode; `cache.cu:510` — seed LRU-таблицы (инициализация); `live.cpp:855-986` — park bounce. Hot decode-путь экпортов уже через `DmaBatch`/ring.
- **Гибридный spill уже имеет I1-соседние механики** (`src/moe/spill.cpp:1552-1595`, `kernels/moe/spill_ring.h`): асинхронный ring на отдельном `moe_stream` с doorbell-парой `MoeBell` (ring_ticket/done_ticket), `start_spec_window()` по слоям, L2-prefetch следующих dense-весов в merge (`prefetch_bytes ≤ L2/2`, гейт `use_l2_prefetch`). Кросс-слоевой router-prepass (точный I1) не реализован, но асинхронность есть.
- **Режим spill рабочего сервера**: `gpu` (auto). При Gen5 x16 DMA-промах дешёв; hybrid-режим упирается в RAM (pinned 19.8/21.3 ГБ бюджета, swap 1.67 ГБ) — рекомендация задачи «RAM 64 ГБ» подтверждается телеметрией. Переключение `--spill-mode hybrid` — только с A/B и запасом RAM.

### Аддендум-4 (четвёртый цикл): аудит здоровья репозитория — чисто

- **Мёртвые пути в доках верхнего уровня:** найдено ровно 2, исправлены в `docs/audit-fixes` (`1d3f9785`): `MODULES.md` (draft.h → `include/seppia/spec.h`, `seppia::spec`; `make()` из поверхности убран, `TreeMode` добавлен) и `sealkv.md` (снесённый `src/engine/session.cpp` → `loop_impl.h`/`scheduler.cpp`).
- **Дрейф CLI-флагов (трёхсторонний: бинарник ↔ исходники ↔ `docs/CLI.md`):** реально отсутствовал только `--kv-resident` + `SEPPIA_KV_RESIDENT` — исправлен в `docs/cli-kv-resident` (`b8f180c6`). `--drafter-*`/`--control-vector-scaled` — алиасы канонических имён (`src/cli/args.cpp:753-794`), в `--help-all` не печатаются, но в доке задокументированы верно. `--file`/`--flag` — плейсхолдеры прозы доки.
- **Env-ручки:** все 90+ ключей таблицы §4 присутствуют в коде (6 «missing» при проверке — compile-time макросы `SEPPIA_HAS_*` и обрезанный токен, не ручку).
- **CMake:** все 192 пути тестов из `seppia_add_test` существуют; все пресеты, упоминаемые в доках/AGENTS.md, есть в `CMakePresets.json`.
- **Собственные тесты тулинга green:** `test_check_dead_kernels` 4/4, `test_check_refactor_parity` 5/5, `test_profile_mem` 40/40 багов + 0 FP, `test_check_cuda_sanitizers` (skip — нет sanitizer-бинарника на хосте).
- **Полированные функции покрыты CPU-тестами:** `compute_crossover_tokens`, `is_pinned_hybrid_spill_profitable` (`tests/cpu/models/spill_moe.cpp`), `pick_cpu_moe_isa` (`spill_all_quants.cpp`), `compute_spilled_prefill_split_tokens` (`spill_moe.cpp:1021+`).
- **Seal-decode SM-aware:** `decode_seal.cuh:505-511` — `cs = clamp(sms*2/k_hkv, 1, k_max_splits=32)`; на 5070 grid=(32,2)=64 CTA при occupancy 2/SM — весь grid резидентен, хвостов нет.
- **Upstream** `origin/main` не двигался с `32d68a3c` (база всех рабочих веток) на момент аудита.

### Плейбук замеров (для A/B после любой правки hot-path)

Машина в дефиците RAM (pinned 19.8/21.3 ГБ, swap 1.67 ГБ) — гонять только в controlled-окно или после controlled-рестарта сервера:

1. **Базалина/после:** `./build/perf120a/seppia bench <MODEL> --quant dense=mxfp8,kv=seal2 --ctx 512000 --drafter hybrid ...` (те же флаги, что у сервера) — apples-to-apples, фиксированный промпт, temp 0.
2. **Индвариантность:** `./build/perf120a/seppia validate <MODEL> ...` (logits + greedy + spec-invariance) — обязательно для любых правок spec/verify/ядер.
3. **Профили:** `scripts/profile_nsys.sh` / `scripts/profile_ncu.sh` (см. AGENTS.md §3), гейт регресса — `scripts/check_nsys_budget.py --strict`.
4. **Serve-детерминизм:** `scripts/check_serve_identity.py --url http://127.0.0.1:8003 --concurrency 4 --long-prompt`.
5. **Эксперименты задачи E1-E3** (drafter none vs hybrid, глубина дерева, crossover) — через env/CLI-ручки из таблицы §4, без пересборки; фиксировать `last_request.decode_tok_s`, `accept/rnd`, spill-счётчики из `/v1/stats`.
6. **Spill-режимы:** `--spill-mode {auto,hybrid,gpu}` — A/B только при достаточном запасе RAM (hybrid требует pinned-бюджета под CPU-пути).

### Аддендум-5 (пятый цикл): перепись local-memory spill'ей (ptxas, сборка 29.12, `build/perf120a`)

Из `~/Desktop/seppia-audit/build_perf120a.log`: **13 предупреждений** ptxas «Local memory used», фреймы 8B ×11, 16B ×1, 24B ×1. Шесть семейств ядер:

| Ядро | ×Warning | Фрейм | Горяче для конфига Qwen4 (mxfp8+nvfp4+seal2, drafter=hybrid int8)? |
|---|---|---|---|
| `q4_topk_mma_ksplit_kernel` (dflash2) | 2 | **16B/24B** | **ДА** — каждый drafter-раунд |
| `s8tc_silu_q8_fused_kernel` | 5 | 8B | вероятно (drafter int8) — проверить ncu |
| `moe_up_q8_multi_cpasync_kernel` | 2 | 8B | вероятно (drafter int8) — проверить ncu |
| `wgemm_q8_kernel` | 2 | 8B | вероятно (drafter int8) — проверить ncu |
| `kv_resident_stage_prefill_kernel` | 1 | 8B | нет (`--kv-resident` не включён) |
| `swa_ring_commit_slots_layers_kernel` (muse_glimmer) | 1 | 8B | нет (другая модель) |

**Подозреваемый по `q4_topk` (статика, `src/spec/dflash2/kernels/q4_topk.cu`):** inlined `q4_mma_block_step` (стр. 602-606) держит `const uint32_t a[4] = {...}` (стр. 607) — 16B, ровно размер фрейма; `acc[MB][4]` передаётся по ссылке `float(&)[MB][4]`. План фикса в окно сборки: переписать `a[4]` в именованные скаляры (`a0..a3`) / разложить фрагменты так, чтобы ptxas не выводил массив в local memory; гейт — `check_spills.py --strict-hot` (0 hot spills) + `cuobjdump -sass` до/после. **Не делать вслепую**: правка без ptxas-подтверждения может как не помочь, так и worsen.

**Приоритет честно:** 8-24B local memory на тред обычно поглощается L1/L2; ожидаемый эффект для tok/s мал, но это нарушение гейта репо (ROOFLINE_WARLORD: STACK:0 LOCAL:0 для hot) и единственная из позиций списка, которая точно на горячем пути конфига пользователя (`q4_topk`). Остальные — после ncu-триажа (горячи ли s8tc/q8-пути для int8-drafter).

**Запрет на эксперименты с компиляцией на этой машине (до решения владельца):** свободно ~3 ГБ RAM, сервер держит 24 ГБ; OOM-killer может убить рабочий сервер. Любая сборка/ptxas-прогон — только в controlled-окно.

### Аддендум-6 (шестой цикл): runbook окна сборки (для spill-фиксов и A/B)

Машина: ~3 ГБ свободной RAM, рабочий сервер держит 24 ГБ + 11.7 ГБ VRAM. **Полная сборка и даже одиночные TU-компиляции — только в controlled-окно** (риск OOM-killer'а для сервера). Когда окно есть:

1. **Точечная компиляция одного TU** (без `ninja` всего проекта):
   ```bash
   ninja -C build/perf120a -t commands | grep -F 'q4_topk.cu'   # точная команда nvcc из build.ninja
   # …перейти в каталог сборки и выполнить её; ptxas-предупреждения печатаются в stderr
   ```
   Альтернатива для spill-гейта: `python3 scripts/check_spills.py build/perf120a --strict-hot`.
2. **Кандидат-фикс `q4_topk_mma_ksplit_kernel`** (16B/24B фреймы): в `src/spec/dflash2/kernels/q4_topk.cu:602-640` inlined `q4_mma_block_step` объявляет `const uint32_t a[4] = {...}` (стр. 607). Гипотеза: ptxas не держит массив в регистрах при двух вызовах с разными фрагментами (`q_cur.x/y` и `q_cur.z/w`, стр. 719-722). Фикс-кандидат: переписать `a[4]` в именованные скаляры `a0..a3` (значения и порядок битов не менять — semantically identical), либо разнести два вызова в `__noinline__`-хелпер на фрагмент. **Гейты:** 0 ptxas-предупреждений по этому TU + `check_spills.py --strict-hot` + `seppia validate` (побитовая инвариантность draft-логистики) + A/B `bench` до/после.
3. **Порядок для остальных семейств** (s8tc_silu_q8_fused, moe_up_q8_multi_cpasync, wgemm_q8): сначала ncu-триаж — горячи ли они для int8-DFlash2 drafter'а (`ncu --set full` на 640 токенов, топ-8 ядер); чинить только подтверждённо-горячие.
4. **После любого hot-path фикса:** `scripts/check_serve_identity.py` (детерминизм) + `check_nsys_budget.py --strict` (≤3% регресс по категориям) + durable-тест в `tests/` (право на жизнь поaudит-правилам репо).
5. **Никогда не запускать** `ninja`/cmake-configure при незагруженном сервере без явного окна владельца: pinned-бюджет (19.8/21.3 ГБ) уже исчерпан, компилятор добавит 1-3 ГБ.

### Аддендум-7 (седьмой цикл): аудит свежести базы знаний против `origin/main` (`32d68a3c`)

`FILES_INDEX.tsv` (срез по `f6590195`) устарел на **130 путей из 736 (17.7%)** после wave5-«collapse»-рефакторингов:

- **55 путей** уверенно смаплены, **16 неоднозначны** (после family-схлопов у нескольких правдоподобных-кандидатов; перечислены в таблице через `|`) — всё в **`RENAME_MAP_2026-12-30.tsv`** (в этом каталоге; `GONE` = удалён/слит; скоринг и override-таблица — внутри).
- **59 путей** удалены или слиты в общие блоки (wave5a/b: nemochonk+deepseek, qwen4+inkling2 → shared `nn/common`).
- Доминанта: `src/models/common` — 86 из 130 (family-код схлопнут в shared-слои); затем `src/models/{deepseek,nemochonk,inkling2}` (переезд dflash2-ядер в `src/spec/`, spill в `src/moe/` и т.п.).
- Практическое следствие: **tom-а deep_03/deep_05/deep_06 для затронутых доменов описывают ПРЕД-wave5 структуру**. Факты, проверенные поживее (аддендумы 1-6 выше + `RENAME_MAP`), приоритетнее при навигации; перед правками в `src/models/`, `src/moe/`, `src/spec/` сверяться с `git ls-tree origin/main`, а не с tom-ами.
- Полная регенерация томов/индекса под текущее дерево — отдельная большая работа (документационная, без рантайм-риска) — вернёмся к ней по факту надобности.
