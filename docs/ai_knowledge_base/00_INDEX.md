# 00 — INDEX: полная карта кодовой базы seppia

> Проверено по коду на commit `b1394d60` (ветка `main` upstream `sfumato-ai/seppia`). Документы:
>
> |Doc|Тема|
> |---|---|
> |[01](01_BUILD_AND_CLI_PIPELINE.md)|Build (CMake/пресеты/sm_120), CLI-парсер, Options, env `SEPPIA_*`, memory-планирование, VRAM-floor|
> |[02](02_MODEL_LOADER_AND_MEMORY_MANAGER.md)|Загрузка весов (GGUF/Safetensors/pack_v3/EXL3), vram-budget auto, tiering L1/L2/L3, PLE host-streamed, VMM, загрузка|
> |[03](03_COMPUTE_KERNELS_AND_ARCHITECTURES.md)|Ядра: arch.cuh/mma.cuh, dispatch, dense GEMV/GEMM, MoE route/wgemm/spill, attention, GDN, семейства моделей|
> |[04](04_KV_CACHE_AND_SEALKV.md)|KV-форматы (12), SealKV CPTC-кодек, KV-пул (radix/чекпоинты/eviction), VMM-страницы, tier KV|
> |[05](05_SPECULATIVE_DECODING_AND_SAMPLING.md)|Drafter'ы (dspark/dflash2/mtp/suffix/hybrid), verify, tree-spec, Sampler, thinking-guard|
> |[06](06_SERVER_SCHEDULER_AND_BATCHING.md)|HTTP/SSE-сервер, роутер моделей, Scheduler/Job, continuous batching в Loop, метрики|

## 0. Hot path одного токена (decode)

```
HTTP-поток (reactor) ──Job──▶ Scheduler worker ──Loop::generate──▶ waiting_ [cv]
                                                                        │
serving-поток Loop (единственный GPU-поток):                            ▼
  admit_one → prefill-чанки (2048 tok) → step_batched_decode
    ├─ drafter.propose_slots (device, без sync)          [05 §1–3]
    ├─ verify-батч: CUDA graph decode/verify             [03, 05 §2]
    ├─ KV: page-append, seal_step (graph-captured)       [04 §3.3]
    ├─ Sampler::download_and_commit — ЕДИНСТВЕННЫЙ sync  [05 §4]
    └─ on_tokens → Job::push_bounded → pump (SSE ≤16 tok)[06 §4–5]
```

Правил «нет sync на токен» соблюдает: все `cudaStreamSynchronize` изолированы в `src/cuda/check.h` (`cuda::sync_download`) и вызываются только на границе раунда/запроса.

---

## 1. `include/seppia/` — публичный API (16 файлов)

| Файл | Роль | Документ |
|---|---|---|
| `types.h` | Базовые типы: `Sampling`, `Prompt`, `TokenLogprob`, `GenerateStats`, `FinishReason`, `CancelToken/CancelReason`, `WarmStats` | 01, 06 |
| `engine.h` | `Engine` (абстракция рантайма: `generate`, `max_batch_slots`, `sleep_to_ram`, `live_stats`, `memory_map`), `Options`, `MemoryMap`, `LiveStats`, `LoraAdapterSpec`, `TokenConstraint` (грамматики), `MemoryTier/Budget` | 01, 06 |
| `kv.h` | `kv::Format` (12 форматов KV), `Spec`/`MlaSpec`, seal-константы, `seal_boundary`, `fixed_bytes` | 04 |
| `draft.h` | `draft::Drafter`/`Settings`/`Proposal`/`TreeConfig`/`Placement` — спекулятивный стек | 05 |
| `tier.h` | `tier::Store` (L1 VRAM / L2 host / L3 disk), `CacheIsolation`, `TenantKey`, `TierMask`, `BlockState` | 02, 04 |
| `memory_cost.h` | Формулы стоимости VRAM (floor steady/safety, per-layer), `plan_model_memory` | 01 |
| `memory_plan.h` | `MemoryPlan` — итоговый бюджет загрузки | 01, 02 |
| `vram.h` | VRAM-факты устройства, reserve-политики | 01 |
| `gpu.h` / `gpu_facts.h` | Факты GPU (SM, cc, has_fp8, paths) для dispatch | 01, 03 |
| `weights.h` | Описание весов модели (тензоры, кванты, layout) | 02 |
| `weights_policy.h` | политики размещения весов (tier/формат) | 02 |
| `model_config.h` | Конфиг модели (архитектура, размерности) | 02 |
| `admission.h` | Admission-контракт сервера | 06 |
| `edit.h` / `edit_visit.h` | Точечное редактирование чекпоинтов (LoRA-стопа, патчи) | 02 |

## 2. `src/cli/` — точка входа и команды (41 файл)

| Файл(ы) | Роль | Документ |
|---|---|---|
| `main.cpp`, `commands.h` | Диспетчер подкоманд (`run/serve/bench/plan/validate/warm/ppl/doctor/suffix-build/...`) | 01 |
| `args.{h,cpp}`, `serve_args.cpp` | `ArgParser`: все CLI-флаги → `Options` | 01 |
| `serve.cpp` | `seppia serve`: bootstrap router/engine, дефолтный порт 8003 | 01, 06 |
| `plan_core.{h,cpp}`, `plan.{cpp,h}`, `plan_format.{h,cpp}` | `seppia plan`: раскладка памяти без запуска | 01 |
| `bench.cpp`, `bench_suite.{h,cpp}` | Бенчмарки (prefill/decode/e2e) | 01 |
| `validate_core.{h,cpp}`, `validate.cpp` | Логит-паритет/детерминизм | 01 |
| `warm.{h,cpp}`, `warmup.cpp` | Прогрев графов/кэшей | 01, 06 |
| `ppl.{cpp,h}`, `ppl_eval.{h,cpp}` | Perplexity-оценка | 01 |
| `doctor.{h,cpp}`, `doctor_core.{h,cpp}` | Диагностика окружения (драйверы, VRAM, диск) | 01 |
| `suffix_build.cpp` | Построение suffix-корпуса для spec-декода | 05 |
| `models_preset.{h,cpp}` | Пресеты известных моделей | 01 |
| `history.{h,cpp}`, `hud.cpp`, `sfumato_ui.{h,cpp}`, `opencode.{h,cpp}` | UI-утилиты (HUD, история, интеграции) | 06 |
| `sampling_defaults.{h,cpp}` | Дефолты сэмплинга per-модель | 05 |
| `seppia.manifest` | Манифест пакета | 01 |

## 3. `src/core/` — фундамент (16+ файлов)

`math.h` (simd-хелперы), `log.{h,cpp}` (structured-лог, `log::is_zdr`), `perf.{h,cpp}` (`[seppia:perf]`-телеметрия, `perf::state().note`), `check.h`/`checked.h` (assert-утилиты), `convert.h`, `layout.cpp`, `load_plan.cpp`, `fault.{h,cpp}` (fault-injection для тестов), `parse.{h,cpp}` (парсер чисел/JSON-хелпер), `string_map.h`, `url.cpp`, `json.h`, `bump.h`, `dma_wave.{h,cpp}`, `os/` (`os.h`: cpu/direct_io(O_DIRECT)/fs/iommu/mapped/mem/net/proc/term/tls — системные примитивы: affinity, pinned-аллокации, mmap, NVML-обходы). → 01, 02.

## 4. `src/cuda/` — hardware-слой (26 файлов)

`device.{h,cpp}`+`device_probe.cu` (properties, VMM-гранулярность), `stream.h` (`cuda::sync_download/sync_stage/drain_teardown` — ЕДИНСТВЕННАЯ точка sync), `graph.{h,cpp}` (CUDA graph capture/replay), `check.h` (обёртки cuda-вызовов), `buffer/heap/pinned_ring/vmm/dma/doorbell` (аллокаторы, pinned-кольца, VMM-маппинг, DMA-пайплайны), `l2_window.h` (L2 persisting window), `nvml.{h,cpp}`, `uploader.{h,cpp}`, `arena.h`, `error.h`, `probe.{h,cpp}`. → 02, 03.

## 5. `src/engine/` — рантайм-движок (27 файлов)

| Файл | Роль | Документ |
|---|---|---|
| `options.{h,cpp}` | `Options`+env `SEPPIA_*`, resolve, auto-дефолты, `plan_auto_spec` | 01 |
| `plan.{h,cpp}` | Memory-солвер: слоты, страницы KV, чанки prefill | 01, 02 |
| `live.{h,cpp}` | `LiveEngine` — реализация `seppia::Engine`, `open_engine` | 06 |
| `loop.{h,cpp}`, `loop_decode.cpp`, `loop_tier.cpp` | **Ядро**: serving-поток, admission, prefill-чанки, batched decode, tier-парковка | 05, 06 |
| `scheduler.{h,cpp}` | `Job`/`Scheduler`: воркеры=слоты, очередь, отмена, backpressure | 06 |
| `kv_pool.{h,cpp}` | KV-пул: страницы, radix-префиксы, чекпоинты, eviction | 04 |
| `kv_pool_tier.cpp`, `kv_pool_vmm.cpp`, `kv_hash.cpp` | Tier-индекс пула, VMM-маппинг страниц, SHA-256 chain-hash | 04 |
| `kv_state.{h,cpp}` | Состояние KV-слотов (admit/commit/trim) | 04 |
| `grammar_async.{h,cpp}` | Асинхронная сборка грамматик (XGrammar) | 05, 06 |
| `memory_map.{h,cpp}` | `MemoryMap` для admin-эндпоинтов | 02, 06 |
| `sources.{h,cpp}` | Источники моделей (локаль/hf) | 01 |
| `validate.{h,cpp}` | Валидация Options | 01 |

## 6. `src/serve/` — HTTP-сервер (34 файла)

`reactor.{h,cpp}` (epoll-яддро, шарды, таймауты), `http.{h,cpp}` (HTTP/1.1), `routes.h` (таблица маршрутов+auth), `auth.h` (API/admin key), `router.{h,cpp}` (`ModelRouter`: каталог моделей, LRU-evict, RAM-park, watchdog), `chat.{h,cpp}` (chat-completions конвейер, SSE-pump), `openai.{h,cpp}`/`anthropic.cpp`/`responses.cpp`/`completions.cpp` (4 API-протокола), `protocol.{h,cpp}` (SSE-форматы), `pipeline.{h,cpp}` (TaskPool, ZDR, tenants, caches), `history.{h,cpp}` (StatsHistory), `media.{h,cpp}` (image-cache), `admin.{h,cpp}` (admin UI/API), `metrics.{h,cpp}` (Prometheus), `telemetry.{h,cpp}` (OTLP), `trace.{h,cpp}`, `i18n.{h,cpp}`, `openapi.cpp`. → 06.

## 7. `src/text/` — токенизация/грамматики/чаты (23 файла)

`tokenizer.{h,cpp}` (BPE/SP), `pretokenize`, `pyjson`, `unicode`, `jinja.{h,cpp}` (шаблоны чата), `chat*.{h,cpp}` (диалоги, tool-calls, стрим), `tool_args`, `grammar.{h,cpp}` (XGrammar-обёртка, `GrammarCache`, **`ThinkingGuardConstraint`** — loop-guard/answer-reserve), `limits.h` (константы thinking-guard), `channels`. → 05, 06.

## 8. `src/kernels/` — CUDA-яддра (≈200 файлов)

- `common/`: `arch.cuh` (SM-макросы, sm_120), `mma.cuh` (mma-примитивы), `dispatch.cuh`, `quant_dispatch.cuh`, `convert.cuh` (квант-декондер), `l2.cuh` (evict-политики), `pdl.cuh` (programmatic dependent launch), `topk.cuh`, `tree_spec.h`, `slot_input.h`, `sync.cuh`, `numerics.cuh`, `exl3_device.cuh`, `fp8x/nvfp4/q8/iq_grids`. → 03.
- `attn/` (48): `decode*.cu` (M1/paged/seal/tc/lb), `prefill*.cu`, `gqa_*` (группированные heads, sparse 120a), `mla_*` (DeepSeek MLA), `seal_codec.cuh`/`kv_codec*.cuh`/`decode_seal.cuh` (SealKV CPTC), `qsa_*` (sparse attention indexer), `kv_resident.*`. → 03, 04.
- `dense/` (42): `gemv*` (decode-путь), `w8a8_gemm`, `s8tc*` (int8 tensor-core), `fp8_a16`, `block_gemm_120a`, `mx_decode`, `router` (MoE routing), `embed`, `gates` (silu/swiglu), `grouped_proj`. → 03.
- `moe/` (41): `route.cu`, `up/down*.cu` (+`_120a`), `wgemm*` (w8a8/mxfp4/mxfp8/fp8/q8/int8), `nvfp4_*`, `spill_ring`, `cache`, `lora`, `exl3_*`, `repack`. → 02, 03.
- `gdn/` (9): `conv1d`, `recurrent`, `norm_gated`, `prefill`, `slots*`, `tree_plan` — Gated DeltaNet (линейное внимание). → 03.
- `head/` (11): `topk_lm_head`, `pruned_unembed`, `penalties`, `bitmask`, `radix`, `select`, `slots` — сэмплинг-голова. → 05.
- `blas/blas.cpp`: кешированный cublasLt heuristic (единственное разрешённое место). `norm/`, `rope/`, `control/`. → 03.

## 9. `src/models/` — семейства и общее (≈150 файлов)

- `common/`: `model.h` (интерфейс `models::Model`), `registry.cpp` (реестр семейств), `loader.cpp` (загрузка весов), `batch.h` (`k_max_active_slots`), `sampler.{h,cpp}` (GPU-сэмплинг), `spec/*` (drafter-стек: make/policy/verify/suffix/mtp/round/window/auto_budget), `dflash2*`, `kv_{lifecycle,mirror,resident}.*`, `spill/` (CPU-деградация MoE: avx2/avx512), `vision/` (ViT), `elastic*`, `expert_tier*`, `footprint`, `graph*`, `step_graph`, `reclaim`, `head_policy`, `hybrid/`. → 02–05.
- Семества (каноничный набор файлов `arch.h/internal.h/probe/prompt/names/load/state/forward/batch/spec`): `qwen4/` (Qwen4-35B-A3B: GDN+full-attn, PLE, MTP, `kernels/ple_*`), `qwen35/`, `nemochonk/` (GDP-яддра, MTP), `deepseek/` (MLA, engram, dspark), `inkling2/` (dspark-драфтер, `kernels/draft/`), `muse_glimmer/`. → 03.

## 10. `src/nn/`, `src/lora/`, `src/mem/`, `src/tier/`, `src/weights/`, `src/image/`

- `nn/` (21): CPU-дискпетчер слоёв `dispatch.{h,cpp}` (`seppia_nn_dispatch`), примитивы `tensor/ctx/norm/linear/embedding/mlp/moe/head/attn/mla` — чистое описание вычислений без GPU. → 02, 03.
- `lora/` (7): `fold.cu` (слияние адаптеров в веса), `stack*` (стек адаптеров), `keys`. → 01, 02.
- `mem/` (11): `solver.{h,cpp}` (VRAM-солвер), `plan`, `admission`, `profile`, `pool`, `layout`, `vmm_layout` — вся арифметика headroom/pin-бюджетов. → 01, 02.
- `tier/` (12): `Store` (L1/L2/L3): `host_ram`, `chunked_slab`, `slab`, `disk` (O_DIRECT), `make`, `prefix`, `state`, `budget` — парковка весов/KV/drafter. → 02.
- `weights/` (20): загрузчики `io/{gguf,safetensors,pack_v3,checkpoint}`, `exl3*`, `host_table*` (PLE host-streamed), `repack*`, `qcache`, `policy`, `edit*`, `nvfp4_reorder`. → 02.
- `image/` (4): `image.cpp` (декод PNG/JPEG через stb), `resize`. → 02, 06.

## 11. Как читать дальше

- «Где берётся токен?» → 06 §1 (сквозной поток) → 05 §4 (sampler) → 06 §6.3 (sync-точки).
- «Сколько VRAM и почему?» → 01 §4 (планирование) → 02 §1 (vram-budget auto).
- «Почему KV ест X байт/токен?» → 04 §1 (таблица форматов) → 04 §6 (практика 12 GB).
- «Почему спекуляция не помогла?» → 05 §1.3 (policy) → 05 §3.3 (suffix/hybrid выбор).
- Оптимизация под RTX 5070: пресет `sm120` (01), seal2+k8v4 (04), `--max-batch-slots` (06 §9), drafter в pinned RAM (05 §7).