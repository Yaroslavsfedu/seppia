# 02 — MODEL LOADER AND MEMORY MANAGER

> Проверено по коду на commit `b1394d60`. Ключевые файлы:
> `src/weights/io/{checkpoint,gguf,safetensors,pack_v3}.{h,cpp}`, `src/weights/{exl3,host_table,host_table_uva,policy,qcache,repack_moe,repack_mxfp4,nvfp4_reorder}.*`,
> `src/mem/{plan,solver,admission,profile,pool,vmm_layout}.*`, `include/seppia/{memory_cost,vram,tier,memory_plan}.h`,
> `src/tier/{make,host_ram,slab,chunked_slab,disk,budget,internal,prefix,state}.*`,
> `src/cuda/{vmm,heap,dma,pinned_ring,stream,uploader,buffer,device}.*`,
> `src/models/common/{loader,footprint,expert_tier,expert_tier_plan,elastic,reclaim}.*`, `src/models/common/spill_moe.h`, `src/models/common/spill/host.h`, `src/models/qwen4/{ple.h,ple.cpp}`.

---

## 1. Контейнеры весов: как детектируется формат и что парсится

### 1.1 `checkpoint::Bundle` (`src/weights/io/checkpoint.h/.cpp`, 1218 строк)

Единая точка доступа к весам. `Bundle(path, extra_paths, BundleOptions{allow_override})`:
- `resolve_model_path()` / `try_resolve_model_path()` — вход может быть directory, `.gguf`-файлом или sidecar-набором.
- `Meta = std::variant<GgufMeta, JsonMeta>`: `GgufMeta{path, pack::File, gguf::File}` или `JsonMeta{path, text}` (config.json).
- `try_read_meta(path, meta_files={"config.json"})` — читает метаданные; `open_gguf_meta()`.
- Sidecar-логика: `is_mmproj_gguf()`, `is_mtp_sidecar_gguf()`, `is_sidecar_gguf()`, `is_sidecar_drafter_entry()`, `sidecar_quant_rank()`, `probe_sidecar_ggufs(matcher, search_parent)` — поиск `mmproj-*.gguf` (vision), `*-DFlash2` (drafter), MTP-sidecar в `SidecarSearchDirs{primary_dir, parent_dir, model_file}`.
- `TensorInfo{name, storage, source_container, shape, data (mmapped ptr), file_offset, bytes, file_path, mapped (os::MappedFile*), external}` — **нулевое копирование**: все тензоры живут в `os::MappedFile` (mmap), `data` — указатель в mapped-память.
- `Bundle::find/require/contains(name)`, `read_bytes`, `read_f32`; `gguf_of(tensor_name)` — какой GGUF-файл владеет тензором (мультифайл); `safetensors()`, `pack()`, `verify_all_packs()` (SHA-256 всех секций pack v3), `pack_ids()`.
- `collect_fingerprint_sources()` — список файлов + pack-id для fingerprint кэша.

### 1.2 GGUF (`src/weights/io/gguf.h/.cpp`)

- `k_version_v3 = 3`, выравнивание по умолчанию 32 B. Полноценный GGUF-парсер: `ValueType` (uint8..float64, string, array, bool), `Array`/`Value` variant-структуры, `StringMap`-индекс.
- Чтение: заголовок → KV-метаданные → таблица тензоров (имя, тип, shape, offset) → данные маппятся по offset (без копирования в RAM; `data` — указатель в mmap).
- Поддерживаются квантовые GGML-типы (см. `weights::Storage`/`QuantFormat`: q4_0..iq*, nvfp4_ggml и др.) — маппинг в `seppia::weights` делается в `policy.cpp`/loader.

### 1.3 Safetensors (`src/weights/io/safetensors.h/.cpp`)

- `parse_dtype(dtype_name)` → `weights::Storage`; `TensorInfo{name, dtype_name, storage, shape, data, file_offset, bytes}`.
- JSON-заголовок в начале файла; `data_offset()` — смещение полезных данных; всё мапится (`os::MappedFile`), `read_bytes` копирует из mapped-указателя.
- `StringMap<std::size_t> index_` в `Bundle` — хэш-таблица имя→id для быстрого `find`.

### 1.4 Pack v3 (`src/weights/io/pack_v3.h/.cpp`) — родной формат seppia

- Magic: `seppia_mf=0`, `basalt_mf=1`; версии v2/v3 (`k_version_v3=3`).
- Заголовок 64 KiB (`k_header_bytes = 64<<10`), секции выровнены по 2 MiB (`k_section_align_bytes`), до 511 секций, до 99 частей (`k_max_parts=99`) — multipack из нескольких файлов-частей.
- `Section{name, offset, bytes, sha256[32], part, mapped, data}` — **SHA-256 на каждую секцию**; `verify_section/verify_all` (используется `--verify-pack`).
- Свой SHA-256 (`Sha256::compress_block`, state[8]) — без OpenSSL.
- `pack_id` = хэш идентичности пака; используется в fingerprint кэшей.

### 1.5 EXL3 (`src/weights/exl3.h/.cpp`)

- Trellis-квантование: `is_supported_exl3_bits(bits)`: 2/3/4/6/8 бит.
- `exl3_trellis_bytes(rows, cols, bits)`: требует `rows%128==0 && cols%128==0`; `kt=cols/16, nt=rows/16`; размер = `kt*nt*bits*16*sizeof(int16_t)`.
- `probe_exl3_codebook(bundle, stem)` — codebook (напр. `Exl3Codebook::mcg`); `exl3_dense_layout()`; `parse_exl3_trellis_bits()`; `check_exl3_vec()`.
- Флаги: `k_exl3_flag_moe_strips`, `k_exl3_flag_shared_w13_suh` (см. `spill/host.h`) — MoE-эксперты в EXL3 хранятся strip-ами w13/w2 с общими scale-заголовками.
- Загрузка на GPU: `src/weights/exl3_upload.cpp` (отдельная либа `seppia_weights_gpu`).

### 1.6 Репак под ядра

- `src/weights/repack_moe.cpp`, `repack_mxfp4.cpp`, `nvfp4_reorder.cpp`, `quant_blocks.h`, `tile_layout.h`, `repack.h`: переупаковка тензоров в tile/layout-формат, ожидаемый CUDA-ядрами (`s8tc`, `w8a8`, `nvfp4` block-scaled). `gpu::DenseRepackMode{native, auto_pick, fp8}` из `--quant dense=...` (`DenseRepackMode::fp8` требует GPU с FP8, `plan.cpp:1724-1728`: reject "dense FP8 repack requires an FP8-capable GPU (sm_89+)").
- `qcache.cpp` — on-disk кэш квантованных dense-весов (`--qcache`, `--qcache-dir`, env `SEPPIA_QCACHE`/`SEPPIA_NO_QCACHE`), чтобы не квантовать заново при каждом старте.
- `policy.cpp` (`weights::resolve`) — решает целевой `QuantFormat` для dense/head/embed по `--quant`, `--layer-policy`, `--lm-head-q6` (→ `q6_k` для head).

---

## 2. Математика `--vram-budget auto` (12 GB GPU)

Всё в `include/seppia/memory_cost.h` + `include/seppia/vram.h` + `src/mem/plan.cpp`.

### 2.1 Формулы headroom

```
safety_bytes(raw) = clamp(raw/16, 128 MiB, 512 MiB)
wddm_steady_floor(vram):  <6GiB→448MiB | <10GiB→640MiB | <15GiB→960MiB | ≥15GiB→1280MiB
steady_floor  = explicit_reserve ? reserve
              : (is_wddm ? wddm_steady_floor(total) : 128 MiB)
startup_floor = explicit_reserve ? reserve
              : max(safety_bytes(free), steady_floor)
free          = has_nvml ? min(cuda_free, nvml_free) : cuda_free
              (unified memory: min(free, host_effective_avail))
effective_vram_budget(user_budget, process_used, safety)
              = user_budget==0 ? 0 : max(1, user_budget - (process_used + safety))
usable_with_floor(free, floor, cap, fixed, owned)
              = min(free-floor, cap ? cap-owned : free-floor) - fixed
```

- **`--vram-budget auto` → `vram_budget_bytes = 0`** → `effective_vram_budget=0` → cap отсутствует, бюджет = всё, что влезает выше floor. Явный `--vram-budget 12gb` → cap = `12gb - (process_used + safety)`.
- На Linux (не WDDM) для 12 GB карты: steady floor = **128 MiB**, startup floor = max(free/16 ∈ [128,512] MiB, 128 MiB).
- `plan.cpp:262-304 observe_snapshot()`: на каждый device записывается `Limit{resource=device, account={free=free+reclaim, floor=startup_floor, cap=vram_budget_bytes}}`; плюс аккаунты `ram` (available), `commit` (commit_available), `pin` (probe_host_budget), `file` (SIZE_MAX).

### 2.2 Host pin-бюджет (`memory_cost.h:201-244`)

```
pin_headroom(total_ram): <4GiB → max(user, total/4)
                         WDDM-host → clamp(total/8, 2..4 GiB)
                         Linux → clamp(total/16, 1..2 GiB)
compute_pin_budget: unified → 0
  Windows: commit_cap = min(4352 MiB, total/4); cap = min(avail-headroom, commit-headroom, pin_limit-pinned)
  Linux:   cap = min(pin_limit - pinned, effective_avail - headroom)
  + platform_pin_budget (SEPPIA_HOST_PIN_LIMIT_MB override)
avail_pin_for_host_kv(avail) = avail - min(avail/4, 256 MiB)
```

### 2.3 KV-Extent (`memory_cost.h:246-339`)

`compute_kv_extent(KvExtentInput)`: для каждой плоскости (K/V/aux/index) `pages * stride_bytes`, выровненное до `granularity_bytes` (VMM granularity), умнонное на `copies`. Режим `kv_resident`: в VRAM только index-плоскость + метаданные; slab-планы (по 512 страниц, `k_kv_resident_slab_pages`) живут в pinned host RAM (`k_kv_resident_slab_pages`, align 256 B).

---

## 3. Планировщик памяти `mem::plan_memory()` (`src/mem/plan.cpp`, 2425 строк)

Вход: `devices[] (DeviceSnapshot), host (HostSnapshot), footprint (ModelFootprint), request (PlanRequest)`. Выход: `MemoryPlan`.

### 3.1 Этапы

1. `validate_inputs()` — проверки shape/диапазонов (ctx≥16, max_batch≥1, kv_pool_tokens≥16, MoE-слой `top_k ≤ experts`, `slot_weight>0`, peer-GPU без дублей и без primary и т.д.).
2. `resolve_kv_format()` — приоритет: явный `--quant kv=` → `footprint.default_kv_format` (если `prefer_default_kv_format`) → `kv_fallback[]` → первый поддерживаемый. Поддерживаемость = `page_tokens>0 && bytes_per_page()>0`.
3. `PlannerState::choose(preferred_format)`:
   - `resolve_pre_spill_mode()`: hybrid spill запрещён на unified-memory; условия hybrid: `supports_cpu_miss_compute && host.supports_avx2 && usable_physical_cores≥4 && !dynamic_moe_lora`; иначе fallback `gpu` с `fallback_reason`.
   - Перебор топологий `examine_topology(use_peers)`: `place_experts(...)` с `SpillMode::{gpu,hybrid}` × `ExpertBacking::{none, pinned_ram, file_mmap}` × `promoted_layers` (бинарный поиск `choose_pin_headroom_promoted` / `fit_spilled_experts_with_pin_reserve`).
   - Внутри — перебор `PolicyVariant`: vision_mode × drafter placement × ple_io × embed_host × dense_repack; для каждого — `search_formats()` по всем KV-форматам; `search_candidate()` ищет **максимальный контекст** бинарным поиском `largest_fitting({min_ctx..cap}, fits_context)`.
   - `evaluate_candidate()` строит `Choice` с costs по фазам (`load/prepare/fill/prefill/grow/shrink/release`) и отдаёт в `Frontier::consider()` (Pareto-фронт по `Preference`: ctx_tokens, profile_order, working_set_order, tier_order, upgrade_order, protected_work[7]).
4. Итог: `MemoryPlan{is_feasible, fitted_ctx_tokens, kv_reserved_pages, kv_initial_mapped_pages, pool (PoolConfig), expert_layers[], cards[], resolved_kv_format, ...}` или `reject_reason` + подсказка (`format_kv_fit_hint`: "try --quant kv=...").

### 3.2 `place_experts()` — раскладка MoE-экспертов (plan.cpp:492-649)

На каждый MoE-слой:
- `backing==none || resident_only || experts==1 || idx<promoted_layers` → все.experts в VRAM primary (`primary_vram_slots=experts`).
- Иначе: peer-GPU (`supports_p2p_to_primary` + в `peer_gpu_ids`) → `peer_vram_slots=experts`.
- Иначе spill: `floor_slots` = min(max(top_k*max_decode_m, 1), experts-1) (hybrid: max(1, min(max_slots, top_k))); `max_slots = experts - (direct_elastic?0:1) - fetch_scratch_slots`; `ram_slots = experts` (или урезается под pin-бюджет с бинарным поиском `largest_fitting`, остаток → `nvme_slots` при `uses_tier`).
- Pin-charge: `measure_tier(...).pinned_bytes` или `round_up(slots*expert_slab_bytes, page)`; превышение → `moe_host_budget_exceeded` / `host_pin_deficit_bytes` → reject.
- `CacheSchedule` (solver.h:38-48): расписание инкрементальных slot-добавок по весам `integer_slot_weight(slot_weight*65536)`.

### 3.3 Пул и KV-страницы (`fit_pool_config`, plan.cpp:737-846)

- `PoolConfig{max_slots, checkpoint_slots, max_spec_verify_rows, neural_slots, suffix_slots, ctx_tokens, prefill_chunk_tokens, reserved_kv_pages, initial_kv_pages}`.
- Бакеты слотов: `k_slot_buckets={1,2,4,8,16,32,64}`; verify-rows: `{1,2,4,6,8,12,16,20,24,32,48,64,80,96,112,128}` (`src/mem/pool.h`).
- `auto_expand_slots` (max_batch=auto): сначала констрейним verify-rows до `k_initial_auto_expand_verify_rows=48`, потом расширяем слоты до `recommended_max_slots`.
- `recommended_batch_slots()` (plan.cpp:708-735): для каждого spill-слоя подбирает число slots, при котором ожидаемое число уникальных экспертов `E*(1-(1-top_k/E)^slots) ≤ 0.75*floor_slots` — т.е. LRU-кэш покрывает ≥75% рабочих наборов.
- KV: `kv_reserved_pages = ceil(ctx/page_tokens)`; при `kv_grow` + VMM: `kv_floor_pages` и `kv_initial_mapped_pages = ceil(min(ctx, max(floor_tokens, k_kv_grow_steady_tokens=8192))/page_tokens)`.
- Graph-байты: `prepare_graph_bytes()` (plan.cpp:2193-2242): `16 MiB baseline + layers * total_graphs * dispatch_sets * 512 KiB` + drafter `32 MiB (+12 MiB при neural_slots≥8)`; total_graphs = `2 + extra_slot_buckets*2 + verify_buckets*slot_buckets`.
- Прочие константы prepare: BLAS workspace `32 MiB`, park-bounce `clamp(headroom/64, 16..64 MiB)` (`choose_vram_park_bounce_bytes`).

### 3.4 Admission Ledger (`src/mem/admission.{h,cpp}`, `include/seppia/admission.h`)

- `Ledger` с `Limit{resource, account{free, floor, cap, owned, pending}}`; `Reserve(Amount[]) → Grant` (RAII), `Grant::back(acquire, undo)` / `release(fence_and_return)` / `teardown()`.
- `Exhausted` exception с `resource, shortfall_bytes, demand_bytes, is_ownership` → `retry_on_pressure()` (solver.h:128-171): при отказе рантайма план пересчитывается с записанным `Pressure` (петля, без повторов одного `PathId+PreparationId`).
- `observe_device_reading()` — единая формула observation: `free = reported_free - owned - nvml_process_usage - external_baseline - graph_pool_reserved - mempool_reserved` (с поправками UMA).
- `plan_memory()` (include/seppia/memory_plan.h): формальная проверка фаз `Snapshot + PhaseCost[] → Fit{status, shortfall_bytes, projection}`.

---

## 4. Тиринг KV: VRAM (L1) → pinned RAM (L2) → NVMe (L3)

### 4.1 Иерархия хранилищ (`src/tier/make.cpp`)

`tier::make(Settings, Fingerprint, full_snapshot_bytes)`:
- `HostMode::disabled` + нет disk → `nullptr` (тиринг выключен).
- `fixed_bytes`: бюджет клампится `plan_auto_host_budget()` (pin-cap); если live pin budget = 0 → throw с подсказкой `SEPPIA_HOST_PIN_LIMIT_MB`; если кламп < запрошено → warn + `perf note tier_host_budget_clamped`.
- `auto_size`: `plan_auto_host_budget()` → `auto_host_kv_budget_bytes(total_ram, pinned, avail_pin, full_snapshot, page)` = `min(avail_pin, max(2*snapshot, total/2 - pinned))`, округлено вниз до страницы. Если 0 → только disk-tier.
- Disk-tier оборачивается в `CudaDisk` (декоратор поверх `disk::DiskStore`).

### 4.2 Host RAM tier (`host_ram.cpp`, `chunked_slab.{h,cpp}`, `slab.{h,cpp}`)

- `CudaHostRam : CudaSlotFence, HostRam` — chunked slab из **pinned** буферов (`cuda::PinnedHost::unpinned(bytes)` через `try_pin`), chunk = `pick_host_chunk_bytes(budget, page)` ∈ [64 MiB, 64 MiB] (константы `k_host_chunk_min/max_bytes = 64<<20`).
- `Slab`: bump-аллокатор со слотами `{id, offset, aligned_bytes, last_used_tick, in_flight_pins, state, meta}`; LRU-eviction (`evict_lru`, `pick_lru_victim` с `protected_id`), pin/unpin (счётчик `in_flight_pins` блокирует eviction), `find_gap` (дыры без evictions), `shrink_budget/restore_budget`.
- `BlockState` (state.h): `empty, staging, resident_l1, spilling_l2, resident_l2, spilling_l3, resident_l3, restoring, tombstoned, poisoned` — явная машина состояний L1/L2/L3.
- `ChunkedSlab`: массив чанков + `pin_clamp` (при нехватке pin-бюджета clamp с cooldown 30 s, `k_default_pin_clamp_cooldown`), `grow_backing_locked`, `slices_locked` (виртуальный offset → список чанков).
- `HostRam : Store`: `park/restore` через `park_chunked/restore_chunked` c `copy_spans_slice` (`cudaMemcpyAsync`/`cudaMemcpy2DAsync`, internal.h:48-143); spill в `spill_tier_` (disk) при нехватке — `alloc_with_spill_locked`, `drain_evicted_locked`, handle-маппинг `host_handles_/disk_handles_/handles_` (внешний id → (location, inner_id)); `flush_to_disk()` — дамп живых слотов на disk; `SlotFence` (CudaSlotFence) пишет `cudaEvent` на каждый park и синхронизирует их при reuse слота (`sync(id)` → `cuda::sync_download`).
- Prefix search: `find_longest_prefix()` (prefix.h) — линейный перебор слотов, фильтр по `tenant_ns`, `image_digests_match_prefix`, `tokens` префиксу промпта; `is_superseded_by` — дедуп одинаковых entry.

### 4.3 Disk tier (`disk.cpp`, 1663 строки)

- Формат файла: magic `{'S','P','K','V'}`, version 5, заголовок 128 B (`k_header_bytes`, meta 112 B), payload после; лимиты: `k_max_tokens = 2^22`, drafter context `2^20`, runtime metadata `2^20`, image digests `2^16`, digest 40 B.
- Именование: `has_seppia_kv_filename()`, warm-префиксы `*.warm.kv`.
- **O_DIRECT**: `k_direct_io_min_bytes = 64 KiB`, `k_direct_io_chunk_bytes = 4 MiB`, `k_restore_chunk_bytes = 16 MiB`; запись через `DiskWrite`: staged temp-file (`unique_temp_path`) → `write_direct_file` (если ≥64 KiB и FS поддерживает) → `atomic_replace`; fallback buffered. Ошибки классифицируются: `enospc`, `unsupported_direct` (atomic-флаг `direct_io_supported_` гасит повторные попытки), `io_error`, `budget_exceeded`.
- Чтение: `read_payload_direct()` — aligned pread чанками по 4 MiB в `os::alloc_host` буфер, скобы по align; `read_payload()` — direct для ≥64 KiB, иначе `pread_all`.
- `DiskStore : Store`: скан существующих файлов при старте (`scan_existing`), LRU-sweep чужих/протухших `.kv` при старте (`peer_files`, `should_evict_peer_locked`, note `tier_disk_lru_evict`), бюджет `budget_bytes_` (default `k_default_disk_budget_bytes = 16 GiB`), tombstones, `evicted_ids_` (до 65536).
- `park/restore` (device-версии) в чистом `DiskStore` бросают — их реализует `CudaDisk` (make.cpp:157-296): try_pin → `copy_spans<true>` (D2H) → `park_bytes`; если pin не удался — staged `PinnedRing` (`try_pin_stage_ring`: полудомина бюджета, 1-2 слота, halving до 4 MiB floor) или pageable fallback c `perf note tier_disk_pageable_d2h/h2d`.

### 4.4 Fingerprint и изоляция

`Fingerprint{model_hash, policy_hash, edit_hash, drafter_hash, kv_format, layout_version=5, kv_page_tokens=16, recurrent_state_dtype}` — ключ совместимости кэша. `CacheIsolation{global, tenant, off}` + `TenantKey{ns, parkable}` — мультитенантность парковки.

---

## 5. Host-streamed PLE (Qwen4 Per-Layer Embeddings)

`src/models/qwen4/ple.{h,cpp}` + `src/weights/host_table.{h,cpp}` + `host_table_uva.cpp`:

- `PleParams`: n-gram таблица (`k_ple_ngram_size`, `heads_per_ngram`, `n_heads`, `head_dim`, `embed_dim`, `conv_k`), `multipliers[k_max_ple_ngram]` (хэш n-gram → row), `head_vocab_sizes/head_offsets`, `eos_token_id=248044`, `image_token_id=248056`. `hash_tokens(params, tokens, prev_tokens, out_rows, tree_parents)` — вычисление row-id по n-грамме (с поддержкой tree-spec parents).
- `PleHostTable` оборачивает `weights::HostTable`: shards из bundle (`load_from_bundle(params, bundle, auto_prefault)`), `storage` (bf16/fp8 + `fp8_scale`), `row_bytes()`, `total_rows()`.
- **Три I/O-режима** (`HostTableIoMode`): `mmap` (mapped файл, page-fault driven), `direct` (O_DIRECT pread чанками, `is_unbuffered_direct()`), `ram` (полная таблица в RAM/pinned). Выбор: `pick_host_table_io_mode(table_bytes, avail_ram)` / `select_ple_host_io_mode()`; `--ple-io` переопределяет (`PleIoPreference{auto_pick, mmap, ram, direct}`), `--ple-cache SIZE` — bounded RAM-кэш поверх direct (`plan_host_table_cache_bytes`, `resolve_host_table_cache_bytes` в vram.h:206-225: бюджет = `min(spare/4, table_bytes)`, порог 64 MiB, reserve = `clamp(total/8, 1..4 GiB)`).
- `HostTablePrefetchWorker`: фоновый поток, `submit(HostTablePrefetchJob{slot, table, row_ids, host_dst, before/after_gather})`, `wait_slot(slot)`, dedup через `dedup_row_ids_u64` (unique rows + inverse mapping), статистика `HostTableCacheStats{hits, misses, dedup_hits, disk_reads}`.
- **UVA-режим** (`host_table_uva.h/.cpp`): `UvaSlicePlan{total_rows, row_bytes, rows_per_slice, row_shift, row_mask, slice_count≤16, slice_rows[], slice_bytes[]}` — таблица режется на ≤16 slice'ов по 2 GiB (`k_default_uva_slice_bytes = 2<<30`), GPU видит их как managed/UVA-указатели (`HostTableUvaView{slice_ptrs[16], slice_count, row_shift, row_mask}`) — ядро attention может читать строки таблицы напрямую без явного H2D.
- `PleStagingRing` (ple.h:71-123): **двойная буферизация** — 2 слота (`k_slots=2`), `active_slot_/prefetch_slot_`, состояния `host_in_flight / dev_in_use / tree_spec_d2h_pending`, `staged_tree_rows/staged_unique_rows/staged_deduped`; prefetch следующий слот пока текущий используется ядром (`acquire_prefetch_slot()` чередует 0/1).
- `PlePrefetchWorker` — обёртка над `HostTablePrefetchWorker` для PLE.
- В планировщике: `footprint.aux_mmap_bytes` (PLE table), `PleIoPreference` в `PlanRequest`; `plan.ple_host_ram_bytes` = aux (режим ram) или resolved cache (direct); pin-учёт в `non_expert_pin_bytes()`.

---

## 6. Hybrid MoE Expert Spill (ECS: Expert Cache/Spill)

### 6.1 `ExpertTier` (`src/models/common/expert_tier.{h,cpp}`, plan: `expert_tier_plan.{h,cpp}`)

- На каждый MoE-слой: `LayerRuntime{experts, fetch_scratch_slots, max_lru_slots, live_lru_slots, ram_slots, nvme_slots, peer_device_id, peer_vram_slots, table_buf (GPU LRU-таблица), kernels::moe::cache::Table, planes[k_max_planes], host_expert_to_slot, host_slot_to_expert, host_slot_stamp, host_lru_clock, ram_expert_to_slot}`.
- `PlaneRuntime`: `vmm_heap (cuda::Heap)` или `fallback_buf`, `peer_buf`, `ram_pinned (cuda::PinnedHost)`, `external_host_src`, `nvme_file + nvme_offset (+ nvme_file_hi)` — источник данных: `PlaneSourceKind{none, external_host, nvme_file, ram_pinned, peer_vram}`.
- Операции: `fetch_nvme_expert_to_slot`, `fetch_nvme_experts_batch`, `resolve_and_fetch_nvme(expert_ids→out_slots)` (LRU-resolve на GPU-таблице), `seed_lru_experts`, `fetch_peer_expert_to_slot` (P2P), `begin_async_swap/step_async_swap/unwind_active_swap` (асинхронный promote/demote слот), `release_vmm_chunks/reclaim_vmm_chunks` (elastic VMM), `set_cache_slots`.
- Асинхронность: отдельный `copy_stream_` (OwnedStream), события `compute_done_ev_`, `copy_done_ev_`, `DmaBatch dma_batch_`, `swap_stage_dev_`; NVMe staging: `nvme_stage_pinned_` (pinned буфер, align 4096) или `nvme_stage_fallback_` (vector) — `ensure_nvme_staging/min_bytes`, `stage_nvme_expert()`.

### 6.2 `SpillMoe` (`spill_moe.h` + `spill/host.{h,cpp}`, 2343 строк host-части)

- `SpillLayerSpec{layer, vram_slots, slot_weight, w13_stride_bytes, w2_stride_bytes, plane_strides[k_spill_planes=8], host_experts (weights::Expert), shape, w13_file/w2_file (MappedFile* — NVMe mmap), plane_files[], is_host_unpinned, is_drafter_layer, initial_slots}`.
- 8 «плосостей»(expert tensor planes, host.h:37-64): `w13, w13_scale, w13_factor, w2, w2_scale, w2_factor, w13_svh, w2_svh`.
- `CpuMoeIsa{scalar, ...}` — CPU-исполнение miss (AVX2/AVX512/VNNI: `spill/avx2.cpp, avx2_vnni.cpp, avx512.cpp, quant_avx2.cpp, quant_avx512.cpp`); `supports_cpu_miss_compute_format()` — какой квант можно считать на CPU (mxfp4 row/col_g32; nvfp4/mxfp8/bf16/fp8/fp8_block/int8/q*_*/exl3/iq* — только row_major; f32/f16/fp8_e5m2/mxfp6/int4/aqlm/tq*/q8_* — нельзя).
- `SpillMoeConfig{device_id, max_decode_rows=32, use_l2_prefetch, use_vmm, require_profitable, LruConfig policy, layers, host_owners}`.
- API рантайма: `begin_window(compute_stream)`, `record_layer_ring(layer, rows, ids_dev, remapped_ids_dev, x_bf16_dev, moe_stream, enable_pdl, record_log)` — запись router-результатов в ring; `record_layer_merge(layer, rows, ids_dev, wts_dev, out_f32_dev, is_per_slot_output, next_dense_weight, next_dense_bytes, moe_stream, enable_pdl, record_done_event)` — fused merge с следующим dense weights; `after_graph_launch`, `settle_accepted(accepted_rows)` (spec-decode rollback), `begin_prefill(prompt_tokens, scratch, stream, chunk_tokens, per_token_state_bytes) → PrefillGuard`, `abort/recover`, `set_kv_lend_bytes` (одолжание VRAM под KV), `fill`, `finalize_floor_slots`, `fence_lending`, `commit_slots`, `set_reservoir(VmmReservoir*)`, `stats() → SpillStats{is_active, mode, hit_pct, cpu_misses, promotions, crossover_tokens, miss_frac_ema, measured_pcie_gbps, off_gpu_expert_bytes, elastic_layers, spilled_layers, min_layer_live_slots, max_layer_slots, direct_experts}`.
- Prefill-планирование (`plan_prefill_span`, spill_moe.h:50-154): если state на токен не влезает в span — делит промпт на passes; `plan_prefill_span_with_vmm_borrow` добавляет VMM-borrow с cost-моделью `passes*(off_gpu_pass_bytes + gross_borrow) + gross_borrow`, `gross = net*layer_count/(layer_count-2)`.
- `compute_spilled_prefill_split_tokens(off_gpu_expert_bytes, pcie_gbps)`: `stream_ms = bytes/(bw*1e6)`, bw по умолчанию 12 GB/s; split = степень двойки в [4096, 65536] токенов, `raw = stream_ms * 24 tok/ms`.
- `measure_spill_hybrid_stage_bytes()` (host.h:170-211): stage = `2*plane_bytes` на плоскость (double buffering) + mapping tables (`2*experts + 256*top_k + 32*top_k` int32) — это `inventory.stage_bytes` из планировщика.
- `k_spill_max_decode_rows = 32`, `spill_decode_wave_rows()` — decode разбивается на волны по 32 строки.

### 6.3 Пайплайн перекачки (PCIe)

`DmaBatch::copy_async(ops, stream)` (`cuda/dma.{h,cpp}`, `core/dma_wave.h`): коалесцирует `DmaCopy{src,dst,bytes}` в wave-операции (`k_max_wave_ops`), batch может быть отключен (`is_batch_disabled`) или разложен по-операционно (`copy_per_op_async`). `PinnedRing<T>` (pinned_ring.h): N слотов pinned-памяти, `acquire() → DmaSlot` (lease + auto-sync предыдущего события слота через `sync_stage`), `enqueue_h2d/d2h(_bytes)`, `enqueue_2d_*` (cudaMemcpy2DAsync), `commit(stream)` → `record_slot_event` + release lease; cross-stream DMA запрещён (`require_stream_affinity`), stream capture запрещён (`require_uncaptured`). `sync_download` (d2h) / `sync_setup` (h2d) / `drain_teardown` — единые точки синхронизации (perf-lint требует их вместо сырых `cudaEventSynchronize`).

---

## 7. CUDA VMM (`src/cuda/vmm.{h,cpp}`, `heap.{h,cpp}`, `mem/vmm_layout.h`)

- `cuda::Heap`: reservation + mapped extents поверх `cuMemCreate/cuMemMap` (granularity = `vmm_granularity_bytes` из device probe); `reserve(bytes)`, `grow(bytes, chunk, elastic)`, `shrink`, `mapped_bytes()`, `used_bytes()`, `detach_tail_chunks(keep, bytes)` / `attach_tail_chunks(chunks)` — передача физических chunk'ов между heap'ами и reservoir'ом.
- `VmmReservoir`: кэш физических chunk'ей (`deposit`, `acquire(device, target, granularity)`, `trim`, `clear`) — переиспользование при elastic grow/shrink без cuMemCreate-латентности.
- `transfer_vmm(heaps, targets, pool)`: атомарная перестановка extents между кучами с полным rollback при сбое (`VmmTarget{bytes, cold, donated, borrowed}`; `VmmTarget::for_plane` — какие chunk'и «холодные»/одолженные); WDDM-устройства синхронизируются `detail::sync_wddm_device` после map.
- `vmm_grow_elastic(heap, target, reservoir, chunk)`: сначала пытается взять тёплые chunk из reservoir, иначе `heap.grow`; при исключении — откат/deposit.
- `vmm_shrink_elastic`: detach tail → reservoir (или `heap.shrink`).
- `grow_vmm_plane(heap, total, floor, is_elastic, elastic_chunk)`: резерв всего сразу, маппинг floor'а + elastic tail чанками (`tail = clamp(elastic_chunk or total/4, gran, total)`); fallback-режим (нет VMM) — обычный `heap.grow(total,total)`.
- `mem/vmm_layout.h`: `take_compatible(pool, device, remaining, granularity, take)` — greedy-подбор chunk под target; проверка «retained VMM tail» (каждый chunk кратен granularity).
- Elastic KV: `kv_grow` (по умолчанию on) + `supports_kv_grow()` + VMM → `is_growing`; `kv_elastic_reclaimable_bytes` (plan.cpp:1054) — сколько VRAM можно вернуть при shrink; `kv_idle_reclaim_ms` (60000 по умолчанию) — триггер фонового shrink; `reconcile_pages()` (memory_cost.h:372-406) — бинарный поиск числа страниц по `free - steady_floor + reclaimable`.

---

## 8. Загрузка весов на GPU (`src/models/common/loader.cpp`, 2196 строк)

Паттерны (проверено по сигнатурам):
- `cuda::Uploader` + `cuda::UploadSlice{dst, src, bytes}` — батч H2D-копий одним вызовом (`uploader.upload(slices, stream)`), затем `cuda::sync_setup(stream)`.
- `read_tensor_range(bundle, ti, offset, len, scratch, uploader)` — чтение диапазона тензора из mmap (или `uploader.read_host` для direct-I/O источника).
- Chunked repack при загрузке: `upload_repack_s8tc_chunked` (s8tc-репак по stage-буферу `DeviceBuffer`, чанками по `max_stage_bytes`), `upload_split_q8_0_chunked` (разделение Q8_0 на q+s), `upload_gguf_nvfp4_dense[_parts]` (GGUF NVFP4 → GPU heap, cols%64==0, fused scale), `upload_gguf_nvfp4_separate_gate_up_experts` (gate/up по отдельности + `moe_pinned` — pinned-копии для spill), `dequant_gguf_nvfp4_rows_to_bf16`.
- `quantize_dense_rows(bf16, format, rows, cols)` — квантование на лету, если чекпоинт в bf16 а нужен квант.
- `validate_upload_parts/build_part_slices` — проверка multipart-тензоров (GGUF split) и нарезка на slices.
- EXL3-загрузка: `src/weights/exl3_upload.cpp` (lib `seppia_weights_gpu`).
- Edit-режимы (ablation/steer/control vectors): `src/weights/edit_upload.cpp`.

---

## 9. Что остаётся в VRAM / RAM / Disk (сводка правил планировщика)

| Компонент | VRAM | Pinned RAM | Disk | Заметки |
|---|---|---|---|---|
| Dense weights (embeddings, attention, norms) | да | — | — | `is_embed_host` может унести embed-таблицу в host (pinned), `embed_host_bytes(page)` |
| lm_head | да (или Q6_K при `--lm-head-q6`) | — | — | `lm_head_q6_bytes < lm_head_bytes` |
| MoE experts (floor/top_k + LRU) | `primary_vram_slots` слотов | `ram_slots` (pinned, page-aligned) | `nvme_slots` (файл/mmap) | `expert_backing = pinned_ram \| file_mmap \| none` |
| MoE spill stage | `stage_bytes` (hybrid: 2×plane double-buffer) | `pinned_stage_bytes` | — | `measure_spill_hybrid_stage_bytes` |
| KV cache | `kv_initial_mapped_pages` → `kv_reserved_pages` (VMM grow) | host parking (`host_kv_budget_bytes`) | disk tier (16 GiB default) | `kv_resident`: slab-планы в pinned RAM, VRAM только index+meta |
| Drafter (MTP/DFlash2/DSPark) | `drafter_placement.device_bytes` (+load_peak) | `pinned_host_bytes` (codebooks) | — | `place_dflash2` перебирает форматы |
| PLE table (Qwen4) | — | `ram` режим / RAM-кэш direct | mmap-файл (mmap/direct) | UVA-slices до 16×2 GiB |
| Vision tower | `vision_bytes` (resident) или dynamic peak | — | — | `VisionMode{off, resident, dynamic}` |
| CUDA graphs | `prepare_graph_bytes` | — | — | в prepare-фазе |
| Scratch/workspace | `prefill/decode_scratch`, BLAS 32 MiB, slot/checkpoint/verify state | — | — | per-slot-state по формату KV |

## 10. Замечания для RTX 5070 (12 GB)

- 35B-A3B-class MoE при 12 GB: dense-часть + KV + graphs должны влезть в ~11 GB (floor 128 MiB + safety), остальное — spill экспертов в pinned RAM (`--moe-host-budget auto` → `auto_host_kv_budget_bytes`-логика и pin-headroom `clamp(RAM/16, 1..2 GiB)`; можно поднять через `SEPPIA_HOST_PIN_LIMIT_MB`).
- `hybrid` spill-mode требует AVX2 + ≥4 физических ядер + формат с CPU-miss support (mxfp4/nvfp4/fp8/int8/q*-k/exl3 row-major) — на.typично современном CPU выполняется; `--spill-mode gpu` форсирует GPU-режим.
- KV: при 12 GB выгодно `--quant kv=fp8` (если GPU его поддерживает — sm_89+; 5070 sm_120 — да) и/или `--kv-resident N` (sparse KV с resident-окном в VRAM иslabs в pinned RAM); disk-tier (`--kv-disk auto`) паркует префиксы на NVMe (default budget 16 GiB).
- VMM elastic KV (`kv_grow=on`) экономит VRAM на пустом контексте: мапятся только floor-страницы, grow по 8192-token steady-шагу.