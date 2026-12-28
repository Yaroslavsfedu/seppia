# deep_02 — ПОФАЙЛОВЫЙ СПРАВОЧНИК: `src/mem/` + `src/tier/` + `src/weights/` + `src/lora/`

> Проверено по коду на commit `b1394d60`. Pure-CPU слой: весь запас памяти, pin-бюджеты, планирование загрузки, tiered-KV-хранилище, квантованные таблицы весов и LoRA. Порядок: `src/mem/` (11 файлов) → `src/tier/` (12) → `src/weights/` (31) → `src/lora/` (7).

---

# ЧАСТЬ I. `src/mem/`

---

## src/mem/plan.h (3 строки)

Пустая заготовка-ретрансляция: `#pragma once` + `#include "mem/layout.h"`. Вся реальность — в `mem/layout.h` (см. ниже) и `mem/plan.cpp`.

---

## src/mem/profile.h (4 строки)

Аналогично: `#pragma once` + `#include "seppia/gpu.h"` + `#include "seppia/gpu_facts.h"`. Профиль устройства типизируется публичными `gpu::Facts`/`gpu::Paths`; реализация — `mem/profile.cpp`.

---

## src/mem/vmm_layout.h (57 строк)

Лёгкие структуры для VMM-переездов (используются `cuda/vmm.cpp` и планировщиками). Namespace `seppia::cuda`.

### `struct VmmExtent { std::size_t bytes; int device; }`
Размер VMM-области и устройство-владелец.

### `struct VmmTarget`
Целевое состояние одной кучи после переезда:
- `std::size_t bytes = 0` — целевой mapped-объём;
- `std::size_t cold = 0` — байты, которые нужно создать заново (не занимая из пула);
- `std::size_t donated = 0` — сколько чанков куча отдаёт в пул;
- `std::vector<std::size_t> borrowed` — индексы чанков в пуле, которые куча забирает.
- `template <class Plane> static VmmTarget for_plane(const Plane& plane, std::size_t target)`:
  1. `out = {.bytes = target}`;
  2. plane — fallback или `target >= plane.mapped_bytes` → вернуть (ничего не отдаём);
  3. `remaining = mapped_bytes - target`; идём по хвосту `plane.chunks` (span размеров): пока `remaining > 0` и чанки есть: размер хвостового чанка `size`; невалидный (`size == 0`, `size > remaining`, нет granularity или `size % granularity`) → `logic_error("invalid retained VMM tail")`; `remaining -= size`; `++out.donated`; отрезаем хвост;
  4. возврат `out` (донат = хвостовые чанки, покрывающие «лишние» байты).

### `template <class Chunk, class Take> std::size_t take_compatible(std::span<Chunk> pool, int device, std::size_t remaining, std::size_t granularity, Take take)`
Жадный отбор чанков из пула **с хвоста** (свежие крупнее):
1. `granularity == 0` → `invalid_argument("zero VMM granularity")`;
2. цикл с конца пула, пока `remaining > 0`: чанк не подходит (другое устройство, нулевой/слишком большой размер, не кратен granularity) → пропуск; иначе `remaining -= chunk.bytes`; `take(index)` (колбэк-забор чанка);
3. возврат остатка `remaining` (0 = всёбрано).

---

## src/mem/pool.h (104 строки)

Бакетизация слотов и verify-строк для планировщика пула. Namespace `seppia::gpu` (+ ре-экспорт в `seppia::mem`).

### Константы и функции (gpu)
- `inline constexpr std::array<int, 7> k_slot_buckets = {1, 2, 4, 8, 16, 32, 64}` — ступени числа слотов;
- `constexpr int warm_slot_bucket_count(int max_slots)` — сколько бакетов «прогреть»: если `max_slots <= 1` → 1; иначе считать бакеты до первого `>= max_slots`;
- `constexpr int pick_slot_bucket(int active_slots, int max_slots = 64)`:
  - `max_slots <= 1` → 1; `clamped = min(active, max_slots)`; `clamped <= 1` → 1;
  - первый бакет `>= clamped`; если он `>= max_slots` — вернуть `max_slots`, иначе бакет;
  - запасной путь: последний бакет (или max_slots);
- `constexpr int slot_bucket_index(int bucket_slots)` — индекс бакета в `k_slot_buckets` (первый `>= bucket_slots`, иначе последний);
- `inline constexpr std::array<int, 16> k_verify_bucket_rows = {1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128}` — ступени строк spec-verify;
- `constexpr int floor_verify_bucket_rows(int cap_rows)` — наибольший бакет `<= cap_rows` (0 если все больше);
- `constexpr int pick_verify_bucket_rows(int total_rows)` — наименьший бакет `>= total_rows` (0 при `total <= 0`; переполнение → последний бакет).

### `struct PoolConfig` (trivially copyable)
Вход планировщика пула: `max_slots`, `reserved_kv_pages`, `initial_kv_pages`, `checkpoint_slots`, `max_spec_verify_rows`, `ctx_tokens`, `neural_slots`, `suffix_slots`, `prefill_chunk_tokens`; `operator==` default.

### `struct PoolLimits` (trivially copyable)
Выход: `max_slots`, `recommended_max_slots`, `target_active_slots`, `checkpoint_slots`, `target_checkpoint_slots`, `max_spec_verify_rows`, `max_neural_slots`, `max_suffix_slots`, `hybrid_max_decode_rows`, `auto_expand_slots`, `use_multi_slot_spec`, `use_drafter_placement_neural_cap`.

### Namespace `seppia::mem`
`using`-реэкспорт: `floor_verify_bucket_rows`, `k_slot_buckets`, `k_verify_bucket_rows`, `pick_slot_bucket`, `pick_verify_bucket_rows`, `PoolConfig`, `PoolLimits`, `slot_bucket_index`, `warm_slot_bucket_count`.

---

## src/mem/solver.h (188 строк)

Солвер выбора конфигурации движка (path × preparation) с обработкой давления ресурсов. Namespace `seppia::gpu`.

### `struct Interval { int first, last; bool is_monotone; }` + `std::optional<int> largest_fitting(std::span<const Interval>, const std::function<bool(int)>& fits)`
Поиск максимального `x ∈ [first, last]` с `fits(x)` (реализация — бинарный поиск по монотонным интервалам в `solver.cpp`; немонотонные — линейный).

### `struct CacheLayer { int layer, floor_slots, max_slots; uint32_t weight = 1; }`
### `class CacheSchedule`
Планировщик «дополнительных» слотов KV по слоям:
- `explicit CacheSchedule(std::span<const CacheLayer> layers)`;
- `std::size_t extra_slots() const` — суммарный запас слотов;
- `std::vector<int> prefix(std::size_t extra_slots) const` — распределение `extra_slots` по слоям (префикс-расписание: сколько добавить каждому слою).

### `struct Preference`
Комфорт-параметры выбора: `ctx_tokens`, порядки `profile_order/working_set_order/tier_order/upgrade_order`, `array<int,7> protected_work`, `uses_kv_resident`, `has_pinned_host_table`, `downgraded_host_table_mmap`.

### `struct Capacity { bool is_fully_resident; size_t resident_experts; int min_cached_slots, active_slots = 1, checkpoint_slots; operator==; }`

### Идентификаторы
- `struct PathId { uint64_t policy_index; uint32_t format_rank; bool has_drafter; bool uses_kv_resident; int static_prefix_slots; <=>; }` — путь исполнения (политика + ранг формата + drafter + KV-rezident);
- `struct PreparationId { int ctx_tokens, max_slots, checkpoint_slots, max_spec_verify_rows, neural_slots, suffix_slots; <=>; }` — форма подготовки;
- `struct ChoiceId { PathId path; PreparationId preparation; uint64_t extension; <=>; }`.

### `struct Choice`
Полный кандидат: `id`, `preference`, `base`/`capacity` (Capacity), фазовые стоимости `prepare/protected_path/fill/filled_path` (векторы `PhaseCost` из `memory_plan.h`).

### `struct Pressure`
Зафиксированное давление ресурса: `attempted (ChoiceId)`, `phase`, `step`, `resource`, `demand_bytes`, `optional<size_t> shortfall_bytes`, `is_ownership`.

### `std::optional<Pressure> record_pressure(const Snapshot&, const Choice&, Phase, uint64_t step, Resource, optional<size_t> shortfall, bool is_ownership = false, size_t observed_demand = 0)`
Пересчитать давление выбранного кандидата на фактическом снимке (для истории повторных попыток).

### `template <class PlanFn, class OpenFn, class OnExhaustedFn> retry_on_pressure(...)`
Главный цикл открытия движка с ретраями:
1. `history` (вектор Pressure), `failure` (exception_ptr), `adjustment` (строка для логов);
2. бесконечный цикл: `candidate = plan_fn(history)`;
   - `!candidate.is_feasible` → если есть `failure` — rethrow; иначе `runtime_error("open_engine: " + reject_reason)`;
   - `phase = load`; попытка `open_fn(candidate, adjustment, phase)`;
   - при `admission::Exhausted e`: сохранить исключение; `on_exhausted()`; `record_pressure(...)`; если не записалось — пробросить `e`; если в истории уже есть такой `(path, preparation)` — пробросить (бесконечный цикл невозможен); иначе положить в историю и сформировать `adjustment`-строку (`load/prepare pressure resource=... id=... path=...:... shape=.../.../... demand_bytes=... projected_bytes=... shortfall_bytes=...`); следующий виток `plan_fn` учтёт давление.

### `bool outranks(const Choice& a, const Choice& b)` — приоритет кандидатов.

### `class Frontier`
Пуло вершин Парето-фронта Selection:
- `explicit Frontier(Snapshot snapshot, span<const Pressure> history = {})`;
- `Fit consider(const Choice& choice, bool publish = true)` — рассмотреть кандидата; `publish` — включить в победители;
- `const optional<Choice>& winner() const`;
- приватно: `snapshot_`, `history_`, `winner_`, `minima_` (вектор `(вектор-метрик, Choice)` — недоминируемые точки).

---
## src/mem/admission.h (352 строки)

Внутренний API реестра ресурсов (реализация — `admission.cpp`). Namespace `seppia::admission` (+ хвост `seppia::cuda`).

### `struct Exhausted : std::runtime_error`
Исключение «ресурс исчерпан»:
- `Resource resource; optional<size_t> shortfall_bytes; size_t demand_bytes; bool is_ownership = false;`
- ctor `(Resource target, const char* operation, optional<size_t> shortfall = {}, size_t demand = 0, bool ownership = false)`; `shortfall` хранится только если `> 0`.

### Свободные функции
- `bool valid(Resource) noexcept` — валиден ли ресурс;
- `bool covers_sources(span<const Limit>, const Limit& scope, size_t direct_return) noexcept` — покрывает ли набор лимитов скоуп;
- `optional<Resource> invalid_limit(span<const Limit>) noexcept` — первый невалидный лимит.

### `struct Amount { Resource resource; size_t bytes; size_t floor_bytes = 0; }` — запрос на резерв.
### `struct Reading { size_t free_bytes; optional<size_t> cap_bytes; size_t used_bytes; }` — результат наблюдения.
### `struct Balance { vector<Limit> limits; uint64_t epoch = 1; bool healthy = true; }` — снимок.

### `class Ledger`
Ядро адмиссии. Вложенные типы:

**`struct State`** (неопределён здесь — определение в `admission.cpp`; общий shared-стейт лимитов).

**`class GateToken`** — RAII-замок скоупов: move-only; приватный ctor `(shared_ptr<State>, vector<size_t> indices, bool exclusive, bool all_scopes)`; `release()`; friend `Ledger`.

**`class Grant`** — маркер резервированного блока (move-only; деструктор — `withdraw()`):
- `template <class AcquireFn> void back(AcquireFn&& acquire)` — «якорить» реальную аллокацию: `back(acquire, []{})`;
- `template <class AcquireFn, class UndoFn> void back(AcquireFn&&, UndoFn&&)`:
  1. `start_back()` (GateToken);
  2. `validate_back_locked()`; `started = true`; `acquire()`;
  3. при исключении: если уже стартовали — `undo()` (при его исключении — `poison_and_detach()` + rethrow); иначе `cancel_and_detach()` + rethrow;
  4. успех — `commit_back_locked()`;
- `template <class F> void release(F&& fence_and_return)` — «отпустить через fence-барьер»: `start_release()` → `validate_release_locked()` → `fence_and_return()` (исключение → `poison_and_detach()` + rethrow) → `commit_release_locked()`;
- `template <class F> void teardown(F&&) noexcept` — `release` с перехватом: ошибки печатаются в stderr («memory teardown failed: ...») и глотятся;
- приватно: `withdraw()`, `start_back()`, `validate_back_locked()`, `cancel_and_detach()`, `poison_and_detach()`, `commit_back_locked()`, `start_release()`, `validate_release_locked()`, `commit_release_locked()`;
- `struct Debit { size_t index, bytes, floor_bytes; }`; поля: `shared_ptr<State> owner_; vector<Debit> debits_; uint64_t epoch_ = 0; bool backed_ = false;`.

**`struct Ceiling { Resource resource; size_t floor_bytes; optional<size_t> cap_bytes; }`** и **`class Budget`** — временный лифт потолка: `Budget(Ledger&, vector<Ceiling>)`; деструктор снимает; копирование запрещено; friend `Ledger`; поля `ledger_`, `ceilings_`.

#### Публичный API Ledger
- `using DiscoverFn = Limit (*)(Resource)`;
- `explicit Ledger(vector<Limit> limits, DiscoverFn discover = nullptr)`; деструктор; копирование запрещено;
- `[[nodiscard]] Grant reserve(span<const Amount> requests)` — резерв (бросает `Exhausted`/`overflow_error`);
- `optional<Limit> inspect(Resource) const noexcept`;
- `Balance snapshot() const`;
- `template <class ProbeFn> void refresh(ProbeFn&& observe, bool invalidate_pending = false, span<const Resource> resources = {})` — переснять наблюдения: `resolve_indices` → exclusive-гард → `sample_scope(observe, invalidate_pending, indices, all_scopes)`;
- `template <class FenceFn, class ProbeFn, class OpFn> void opaque(Fence&& fence, Probe&& observe, Op&& operation, optional<Resource> target = {})` — «непрозрачная» операция (graph launch, cudaMalloc внутри): если target — `include(target)` + `resolve_affected_indices`; exclusive-гард; **boundary-протокол**: `fence()` + `sample_scope` (при исключении — `poison_state` + rethrow); `verify_scope`; выполнить `operation` (исключение сохранить); повторный boundary; если ошибка — rethrow (для `Exhausted` — предварительный `verify_scope`); финальный `verify_scope`;
- `static void release_opaque(state, fence, observe, release_fn, target)` + нестатический обёртчик — освобождение ресурсов под наблюдением: exclusive-гард → `fence()` → `release_fn()` (исключение сохранить) → `fence()` → `sample_scope` → rethrow; при любом сбое — `poison_state`;
- `void verify(span<const Resource> = {}) const` — инварианты учёта;
- `void fail_cleanup(const char* operation) noexcept` + static-вариант `(state, operation)` — пометить состояние «тронутымcleanup-ошибкой» (для perf-заметок);
- `shared_ptr<State> state() const`.

#### Приватное
- `struct SampleTarget { size_t index; Limit copy; }`, `struct SampleResult { size_t index; optional<Reading> reading; }`;
- `include(Resource)`, `resolve_indices`, `resolve_affected_indices(state, target, allow_missing)`, `acquire_exclusive`, `collect_sample_targets`, `commit_sample_results`, `verify_scope`, `poison_state`;
- `template <class ProbeFn> static void sample_scope(state, observe, invalidate_pending, indices, all_scopes)` — собрать цели, вызвать `observe(copy)` для каждой, закоммитить результаты;
- поле `shared_ptr<State> shared_`.

### `std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem, size_t floor_bytes = 0) noexcept`
Сколько RAM свободно сверху пола (с учётом ledger, если задан).

### Хвост `namespace seppia::cuda`
- `struct DeviceObservationInput { reported_free_bytes, total_bytes, owned_bytes, optional<nvml_process_usage_bytes>, optional<external_baseline_used_bytes>, graph_pool_reserved_bytes, default_mempool_reserved_bytes, is_unified_memory, host_total_ram_bytes; }`;
- `admission::Reading observe_device_reading(const DeviceObservationInput&) noexcept` — чистая арифметика «наблюдение устройства → Reading» (free/cap/used с поправками на пулы и NVML).

---

## src/mem/layout.h (656 строк)

Центральный заголовок планирования памяти: снапшоты устройства/хоста, footprint модели, план памяти. Namespace `seppia::gpu` (+ ре-экспорт в `seppia::mem`).

### Enum'ы
- `ExpertBacking { none = 0, pinned_ram = 1, file_mmap = 2 }` + `k_expert_backing_names` + `name_of`;
- `KvDisableReason { none, kv_resident_active, unsupported_model, user_disabled, unified_memory, insufficient_free_ram, no_mapped_host_memory, sealed_unsupported }` + `name_of` (строковые имена; `sealed_unsupported` → «kv_resident_sealed_unsupported»);
- `KvBacking { linear, vmm, vmm_when_growing }` — бэкинг KV-памяти.

### `struct DeviceSnapshot`
Снапшот одного GPU: `device_id`, `Facts facts`, `cuda_free_bytes`, `nvml_free_bytes`, `has_nvml_free`, `total_vram_bytes`, `process_used_bytes`, `is_wddm`, `is_unified_memory`, `supports_p2p_to_primary`, `is_blas_prewarmed`, `supports_nvfp4_gemm`, `vmm_granularity_bytes`, `array<char,8> luid`, `luid_node_mask`, `has_luid`. (Заполняется `cuda::snapshot_device` — см. deep_01.)

### `struct HostSnapshot`
`HostMemInfo mem`, `pinned_bytes`, `pin_limit_bytes`, `pin_headroom_bytes`, `page_bytes = 4096`, `has_pin_limit_override`, `is_windows`, `is_wddm_host`, `supports_avx2`, `usable_physical_cores = 1`, `optional<size_t> platform_pin_budget_bytes`.

### `struct KvFormatFootprint`
Footprint KV-кэша для одного формата:
- вложенный `Plane { stride_bytes, copies = 1 }`;
- `page_tokens`, `fixed_bytes`, `granularity_bytes`; плоскости `keys/values/auxiliary/index`;
- `optional<bool> has_slot_checkpoints`; `bytes_per_slot_state`, `bytes_per_checkpoint`, `bytes_per_verify_row`, `vmm_grow_chunk_bytes`;
- ctor `(tokens, stride, fixed = 0)`;
- `static layered(tokens, layers, k, v, aux = 0, pool = 0)` — copies = layers для всех четырёх плоскостей;
- `static planes_extent(pages, granularity, base_bytes, initializer_list<Plane>) -> optional<size_t>` — `pages < 0` → nullopt; иначе суммирование через `vram::add_aligned_plane` (false → nullopt);
- `extent(pages, granularity)` — все 4 плоскости; `kv_planes_extent` — без index; `index_plane_extent` — только index (base 0);
- `bytes_per_page()` — `extent(1, 0) - fixed` (0 при ошибке);
- `mapped_bytes(pages)` — `extent(pages, granularity).value_or(SIZE_MAX)`;
- `fitting_pages(budget, cap)` — сколько страниц влезает в бюджет: `stride = bytes_per_page()`; нулевые случаи → 0; `raw = (budget - fixed)/stride`, кламп по cap; если `granularity <= 1` → hi; иначе бинарный поиск (`mid = hi - (hi-lo)/2`) по `extent(mid, granularity) <= budget`;
- `extent_input(pages, granularity, uses_kv_resident, host_page_bytes = 4096)` — сборка `vram::KvExtentInput` (slab-константы из `vram.h`).

### `struct TierBytes { device_bytes, pinned_bytes, shared_stage_bytes, shared_pinned_stage_bytes }`

### `struct LayerExpertFootprint`
Footprint MoE-слоя: `layer`, `experts`, `top_k`, `expert_slab_bytes`, `u16 size_class_id`, `float slot_weight = 1`, `array<size_t,6> plane_strides`, `fetch_slots`, `resident_only`, `supports_peer_vram = true`, функциональный указатель `measure_tier(footprint, int, int, size_t, size_t) -> TierBytes`.

### `struct WorkingSet { minimum_bytes, preferred_bytes }`
+ ctor `explicit WorkingSet(fixed)` (min = pref = fixed) и `(min, pref)`.

### `struct DrafterLayout`
`WorkingSet storage`, `neural_slot_bytes`, `max_neural_slots`, `tap_count`, `weights::Dense unembed`, `vector<draft::Placement> choices`, `draft::Kind native`.

### `struct KvResidentCapability` (trivially copyable)
`supported`, `sparse_block_tokens = 1`, `max_selected_blocks_per_row`, `min_resident_pages = 1024`.

### `struct ModelFootprint` — полный отпечаток модели для планировщика
Поля: `static_dense_bytes`, `embed_bytes`, `lm_head_bytes`, `lm_head_q6_bytes`, `pruned_unembed_bytes`, `vision_bytes`, `vision_dynamic_peak_bytes`, `DrafterLayout drafter`, `lora_stage_bytes`, `aux_pinned_ram_bytes`, `aux_mmap_bytes`, `embed_host_payload_bytes`, `supports_ple_ram = true`;
- `constexpr embed_host_bytes(page)` — `pin_charge(payload ?: embed_bytes, page)`;
- `vector<LayerExpertFootprint> moe_layers`; `array<KvFormatFootprint, 12> kv_by_format`; `default_kv_format = fp8`; `prefer_default_kv_format`; `array<kv::Format, 12> kv_fallback`;
- `has_slot_checkpoints`, `bytes_per_slot_state`, `bytes_per_checkpoint`, `bytes_per_verify_row`;
- `WorkingSet prefill`; `decode_scratch_bytes`; `aliases_prefill_decode_scratch`; `has_lowbit_gguf_dense`; `has_gguf_quant_dense`; `dense_fp8_repack_delta_bytes`; `supports_nvme_experts`; `supports_mmap_experts`; `supports_cpu_miss_compute`;
- `size_t (*measure_hybrid_stage_bytes)(span<const LayerExpertFootprint>, span<const int>)`;
- `KvBacking kv_backing = vmm`; `KvResidentCapability kv_resident`;
- `constexpr supports_kv_grow()` — `kv_backing != linear`; `constexpr uses_vmm(grow)` — `vmm || (grow && vmm_when_growing)`;
- `supports_embed_host = true`, `supports_tier_parking = true`, `max_position_embeddings`, `num_layers`, `max_prefill_chunk_tokens`, `min_prefill_chunk_tokens`, `min_verify_rows`, `expected_warm_graph_count`;
- per-format-хелперы: `format_has_slot_checkpoints(fmt)` (per-format override или общий), `format_bytes_per_slot_state(fmt)`, `format_bytes_per_checkpoint(fmt)` (0 если формат явно без чекпойнтов), `format_bytes_per_verify_row(fmt)`.

### `struct PlanRequest` — запрос на планирование
Поля: `ctx (CtxLimit)`, `max_batch_slots = 1`, `is_max_batch_explicit`, `max_decode_m = 1`, `kv_format = fp8`, `is_kv_format_explicit`, `kv_grow = true`, `kv_resident_mode = auto_pick`, `kv_resident_tokens`, `kv_pool_tokens (optional)`, `kv_pool_floor_tokens`, `kv_host_mode (tier::HostMode)`, `kv_host_budget_bytes`, `vram_budget_bytes (optional)`, `vram_reserve_bytes (optional)`, `moe_host_bytes (optional)`, `is_embed_host (optional<bool>)`, `vision_preference = off`, `has_drafter`, `dense_repack = auto_pick`, `ple_io = auto_pick`, `ple_cache_bytes (optional)`, `peer_gpu_ids`, `reclaim_bytes`, `spill_mode = auto_pick`, `has_dynamic_moe_lora`, `lm_head_q6`, `pool_limits (optional<PoolLimits>)`, `pressures (span<const Pressure>)`, `preferred_prefill_tokens`, `use_cuda_graphs`, `charge_park_bounce`, `charge_blas_workspace`.
- `constexpr CtxLimit context_limit(const ModelFootprint&, size_t primary_vram_bytes = 0) const`:
  1. задан `kv_pool_tokens` → `{fixed, оно}`;
  2. `ctx.is_uncapped_auto()` → если `max_position_embeddings > 0` → `{auto_fit, оно}`; иначе оценить VRAM-потолок: по всем форматам — `fitting_pages(primary_vram, INT_MAX/page_tokens) * page_tokens`, максимум; возврат `{auto_fit, max(16, vram_cap)}`;
  3. `auto_fit` и модельный лимит меньше запрошенного → `{auto_fit, max_position_embeddings}`;
  4. иначе — как есть.

### `effective_vram_budget` (две перегрузки)
1. `(DeviceSnapshot, optional<size_t> requested, optional<size_t> explicit_reserve)`: нет/нулевой запрос → nullopt; `cap_safety = explicit ? min(explicit, 128MiB) : 128MiB`; `vram::effective_vram_budget_bytes(requested, dev.process_used, cap_safety)`;
2. `(DeviceSnapshot, PlanRequest)` — делегат с `req.vram_budget_bytes/vram_reserve_bytes`.

### `struct LayerExpertPlan`
План по MoE-слою: `layer`, `fetch_scratch_slots`, `primary_vram_slots`, `peer_device_id = -1`, `peer_vram_slots`, `ram_slots`, `nvme_slots`, `is_elastic`.

### `struct CardAllocation`
На одну видеокарту: `device_id`, `vram_floor_bytes`, `static_weights_bytes`, `expert_vram_bytes`, `kv_reserved_bytes`, `kv_initial_mapped_bytes`, `scratch_and_graph_bytes`, `estimated_free_vram_bytes`, `expert_slots_total`.

### `struct ResidencySummary` (trivially copyable)
`resident_layers`, `total_layers`, `resident_ratio = 1.0`, `is_spilled`.

### `struct SpecPlanSummary`
`is_auto = true`, `kind = none`, `max_verify_nodes = 1`, `initial_mtp_depth`, `drafter_format = bf16`, `label`.

### `struct Backing { const void* base; size_t bytes; operator== }` — адресный диапазон арены.

### `struct MemoryPlan` — итоговый план
Поля (полный список): `pool (PoolConfig)`, `source_id`, `snapshot_id`, `vram_budget_bytes (optional)`, `has_unresolved_costs`, `is_feasible`, `drafter_placement (optional<draft::Placement>)`, `reject_reason`, `resolved_kv_format = fp8`, `is_embed_host`, `dense_fp8_repack`, `dense_fp8_repack_bytes`, `vision_mode = off`, `fitted_ctx_tokens`, `mem_bw_gbps`, `resident_layers/total_layers/resident_ratio`, `cards (vector<CardAllocation>)`, `expert_layers (vector<LayerExpertPlan>)`, `expert_ram_bytes`, `expert_mmap_bytes`, `expert_disjoint_host_bytes`, `expert_backing = none`, `lm_head_q6`, `resolved_ple_io`, `ple_host_ram_bytes`, `kv_reserved_pages`, `kv_initial_mapped_pages`, `kv_floor_pages`, `resident_pages`, `kv_resident_disable_reason`, `kv_elastic_reclaimable_bytes`, `uses_kv_resident()` (`resident_pages > 0`), `kv_layout`, `recommended_max_slots = 1`, `host_kv_budget_bytes`, `host_kv_disable_reason`, `is_wddm`, `vmm_ram_parking`, `host_pin_limit_bytes`, `runtime_pin_overhead_bytes`, `resolved_spill_mode = gpu`, `spill_mode_explicit`, `gpu_floor_fits_reserved_kv`, `has_spilled_experts`, `spill_mode_fallback_reason`, `array<int,12> max_startable_ctx_by_fmt`, `spec_plan (optional<SpecPlanSummary>)`, `observed (Snapshot)`, `selected (Choice)`, `refusal (Fit)`, `adjustment (string)`.

### `struct PoolLimitsInput` + `build_pool_limits`
Вход: `max_slots`, `recommended_max_slots`, `checkpoint_slots`, `max_spec_verify_rows`, `requested_max_batch_slots`, `requested_checkpoint_slots (optional)`, `cache_isolation_enabled = true`, `use_multi_slot_spec = true`, `max_neural_slots`, `max_suffix_slots`, `hybrid_max_decode_rows`, `auto_expand_slots`, `use_drafter_placement_neural_cap`.
`constexpr PoolLimits build_pool_limits(in)`:
- `target_checkpoints = !cache_isolation ? 0 : min(checkpoint_slots, requested_checkpoint_slots ?: 1)`;
- `target_active_slots = requested_max_batch_slots ?: 2`;
- остальные поля — напрямую.

### `constexpr int kv_resident_max_step_rows(verify_rows, max_decode_m, max_slots)` — `max({1, verify_rows, max_decode_m, max_slots})`.

### `struct ReconcileInput`
`planned_reserved_pages`, `initial_mapped_pages = 1`, `free_vram_bytes`, `steady_floor_bytes`, `cap_bytes (optional)`, `observed_used_bytes`, `vmm_granularity_bytes`, `elastic_reclaimable_bytes`, `KvFormatFootprint kv_layout`, `uses_kv_resident`, `host_pin_headroom_bytes`, `host_ram_headroom_bytes = SIZE_MAX`, `host_page_bytes = 4096`, `is_auto_ctx`.
`int reconcile_pages(const ReconcileInput&) noexcept` — обёртка над `vram::reconcile_pages` (реализация в `plan.cpp`).

### Свободные функции (объявления)
- `DeviceSnapshot snapshot_device(int device_id, int primary_device_id = 0, bool is_blas_prewarmed = false)`;
- `ResidencySummary summarize_residency(const MemoryPlan&, int total_layers, int experts_per_layer = 0)`;
- `PoolConfig select_pool(const PoolLimits&, const MemoryPlan&, int prefill_chunk_tokens, const function<bool(const PoolConfig&)>& accepts, bool prepare_only = false)`;
- `size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter, const PoolConfig&, int expected_warm_graph_count = 0, bool dual_dispatch_graphs = false)`;
- `size_t estimate_second_graph_set_bytes(..., size_t measured_first_set_bytes, int extra_resident_verify_pairs = 0)`;
- `size_t compute_elastic_fill_headroom_bytes(planned_graph_bytes, graph_pool_reserved_bytes, use_cuda_graphs, graphs_captured = false, pending_second_graph_set_bytes = 0)`;
- `MemoryPlan plan_memory(span<const DeviceSnapshot>, const HostSnapshot&, const ModelFootprint&, const PlanRequest&)` — главный вход;
- `string format_layout(const MemoryPlan&, string_view stage, uint64_t generation, span<const Backing> arenas, const admission::Account&)`.

### Namespace `seppia::mem`
Ре-экспорт всех вышеперечисленных имён из `gpu` + convenience-обёртка `inline MemoryPlan plan(devices, host, footprint, request)` → `gpu::plan_memory`.

---

## src/mem/solver.cpp (357 строк)

Реализация солвера выбора конфигурации. Namespace `seppia::gpu` (+ `inline namespace v084` для `plan_memory` из публичного `memory_plan.h`).

### Анонимный namespace: `bool project(Limit& limit, const PhaseCost& cost, Fit& fit)`
Проекция одной фазовой стоимости на лимит:
1. `fit.resource = limit.resource`; лимит неразрешён → `FitStatus::unresolved`, false;
2. `cost.return_bytes > account.owned_bytes` → false (возврат большего, чем есть);
3. `owned -= return`; `observed_used = sat_sub(observed_used, return)` (если > 0); `returned += return`;
4. `gap = account.check(cost.acquire_bytes, cost.acquire_bytes)`;
5. чистый возврат (return > 0, acquire == 0) → true;
6. любой shortfall → `exhausted` (`is_ownership = ownership > physical`; `shortfall = max(physical, ownership)`), false;
7. иначе `owned += acquire`; `observed_used += acquire` (если > 0); `charged += acquire`; true.

### `Fit plan_memory(const Snapshot& snapshot, span<const PhaseCost> costs)` (v084)
Симуляция последовательности фаз (реализация публичного `gpu::plan_memory` из `memory_plan.h`):
1. пустой снапшот → `Fit{invalid}`;
2. копия `next = snapshot`; поиск лимитов по resource; `admission::invalid_limit` → `Fit{invalid, resource}`;
3. по каждому `cost`:
   - `cost.phase > release` или невалидный ресурс → `invalid`;
   - источник не найден/неразрешён → `unresolved`;
   - источник UMA, но лимита `ram` нет → `unresolved` (resource = ram);
   - фаза `fill`: накопительный учёт «fill-owned» по каждому лимиту (`fill_owned[i]`): `return > extra` → invalid; иначе `extra = return + acquire`;
     прочие фазы: `fill_owned.clear()`; если есть return — `admission::covers_sources(limits, source, return)` (иначе invalid);
   - проекция на **все** применимые лимиты (`admission::applies(source, limit.resource)` — учитывает UMA-расширение): любой false → выход с текущим `fit`;
4. `overflow_error` (checked-арифметика) → `Fit{overflow}`;
5. успех → `Fit{fits, projection = next}`.

### `optional<int> largest_fitting(span<const Interval>, function<bool(int)> fits)`
Максимальное входящее значение по интервалам:
1. невалидный интервал (`first < 0 || last < first`) → `invalid_argument`;
2. интервалы обрабатываются с pruning: `range.last <= best` → пропуск; `first = max(best+1, range.first)`;
3. если `fits(last)` → best = last;
4. иначе бинарный поиск в `[first, last]`: точка = `midpoint` (монотонный интервал) или `last - 1` (линейный спад); `fits(point)` → best = point, first = point+1; иначе last = point;
5. возврат best (nullopt если ничего).

### `CacheSchedule` (constructor)
1. пустой набор → выход;
2. **быстрый путь** (однородные слои): у первого `layer >= 0`, `floor_slots >= 0`, `max >= floor`, `weight != 0`, все слои идентичны по (floor, max, weight), и `layer` строго возрастают (`adjacent_find(greater_equal) == end`) → `floors_` = константа; `extra_slots = layers × (max - floor)`;
3. **общий путь** — жадный priority-queue:
   - валидация каждого слоя (иначе `invalid_argument("invalid cache layer")`; дубликаты layer-номеров запрещены);
   - `floors_.push_back(floor)`; если `floor < max` — в очередь `{i, floor+1}`;
   - компаратор очереди `later`: больше «веса» → раньше; при равенстве `count_a * weight_b` vs `count_b * weight_a` — выше `layer`;
   - цикл: извлечь топ; `extra_slots += 1`; `increments_[index].push_back(extra_slots)` (ordinal этого шага для слоя); если `count < max` — вернуть `{index, count+1}` в очередь.
   Итог: `increments_[i]` — ординальные номера шагов расширения слоя i в глобальном порядке жадности.

### `vector<int> CacheSchedule::prefix(extra_slots) const`
Распределить `extra_slots` по слоям:
1. `extra > extra_slots_` → `out_of_range("cache prefix exceeds reservation")`;
2. быстрый путь (пустые increments): равномерно `whole = extra/n`, остаток `partial` — первым слоям (+1);
3. общий: для каждого слоя `upper_bound(increments[i], extra)` — сколько его шагов попало в префикс; `slots[i] = floor + count`.

### `optional<Pressure> record_pressure(snapshot, choice, phase, step, resource, shortfall, is_ownership, observed_demand)`
Пересчёт давления выбора на снимке:
1. `shortfall == 0` → `invalid_argument("zero shortfall")`;
2. поиск скоупа ресурса в снимке; не найден: `cgroup` → заменить на `ram`; `graph_keys` → `{device, id}`; повторный поиск; не найден → nullopt;
3. `live = max(owned, observed_used)`;
4. лямбда `scan(costs, match_pin_grow)`: для каждой стоимости — найти владельца; пропустить неприменимые; `live >= return` (иначе `invalid_argument("unowned return in preparation")`); `live = live - return + acquire`; если фаза совпадает (или special-case: `match_pin_grow && !step && phase == prepare && ресурс == pin && cost.phase == grow`) и `(!step || step == cost.step)` → `peak = max(peak, live)`;
5. `scan(choice.prepare, false)`; если peak не найден и есть `protected_path` — `scan(protected_path, true)`;
6. peak не найден → nullopt;
7. коррекция shortfall: `underestimate = sat_sub(observed_demand, peak)`; если > 0 — `shortfall += underestimate`;
8. возврат `Pressure{choice.id, phase, step, effective_resource, peak, shortfall, is_ownership}`.

### Анонимный namespace: `preserves` / `evaluate`
- `bool preserves(const Choice&)` — инварианты кандидата-выбора: `ctx_tokens > 0`; base: `active_slots > 0`, `checkpoint_slots >= 0`, `min_cached_slots >= 0`; capacity не хуже base по всем трём счётчикам + `resident_experts`; `(fill.is_fully_resident || !base.is_fully_resident)`; и `(fill не пусто || (base == capacity && filled_path пусто))`;
- `Fit evaluate(snapshot, choice)`:
  1. `!preserves` → `invalid`;
  2. `base = plan_memory(snapshot, choice.prepare)`; провал → возврат;
  3. `protected_path` не пуст → `plan_memory(base.projection, protected_path)`; провал → возврат;
  4. `fill` пуст → `base`;
  5. все стоимости fill должны быть `Phase::fill` (иначе invalid);
  6. `filled = plan_memory(base.projection, choice.fill)`;
  7. маршрут `route = filled_path.empty() ? protected_path : filled_path`; не пуст → `plan_memory(filled.projection, route)`;
  8. возврат `filled`.

### `bool outranks(const Choice& a, const Choice& b)`
Лексикографический приоритет (tuple, больше = лучше):
`ctx_tokens` ↓, `~profile_order` ↓, `protected_work` ↓, `is_fully_resident` ↓, `~tier_order` ↓, `has_pinned_host_table` ↓, `resident_experts` ↓, `min_cached_slots` ↓, `!uses_kv_resident` ↓, `~working_set_order` ↓, `active_slots` ↓, `~upgrade_order` ↓, `checkpoint_slots` ↓; при равенстве — меньший `id` (детерминизм).

### `Frontier`
- ctor — сохранение снапшота и истории давлений;
- **`Fit consider(const Choice& choice, bool publish)`**:
  1. `fit = evaluate(snapshot_, choice)`; не- fits → возврат;
  2. фильтр по истории давлений: для каждого записанного давления:
     - `same_path = (id.path == pressure.attempted.path)`;
     - `current = record_pressure(...)` для этого давления;
     - `reduction = shortfall ?: 1`;
     - отклонить (вернуть `unresolved` с параметрами давления), если: (same_path && (preparation совпадает || current не вычислимо)) || (current && (demand не упал || падение < reduction));
     - если у давления не было shortfall — копить `current->demand_bytes` (или 0) в `opaque`;
  3. `!publish` → возврат fit;
  4. `opaque` пуст → обновить `winner_` если `outranks(choice, winner)`;
  5. иначе (есть непрозрачные давления): найти в `minima_` запись с тем же `path`; если нет — добавить; если есть — заменить когда `opaque` меньше или (равно и `outranks`); иначе — простой возврат fit;
  6. после возможной замены: `winner_ = argmax outranks` по всем `minima_`;
  7. возврат fit.

---

## src/mem/profile.cpp (411 строк)

Реализация выбора профиля под устройство (`gpu::pick` и companhia). Namespace `seppia::gpu`.

### `bool has_sm120a_image(int cc) noexcept`
Компиляционная логика наличия sm_120a-образа:
- `SEPPIA_HAS_SM120F` → `cc >= 120 && cc < 130` (fam-вариант: any sm_12x);
- иначе `SEPPIA_HAS_SM120A` → `cc == 120` (при `SEPPIA_HAS_SM120A_ARCH`) или `cc == 121` (при `SEPPIA_HAS_SM121A_ARCH`);
- иначе false.

### Анонимный namespace
- Константы: `k_gib = 1 GiB`; `k_min_l2_persist_cache_bytes = 32 MiB`; `k_min_l2_persist_max_bytes = 16 MiB`; `k_min_ctx_tokens = 16`; `k_default_prefill_chunk_tokens = 2048`; `k_hc_24g_prefill_chunk_tokens = 4096`; `k_sparse_idx_24g_prefill_chunk_tokens = 8192`; `k_sparse_idx_120_prefill_chunk_tokens = 16384`;
- `is_static_hc_sparse_idx(model)` — `hc_count > 1 && hc_lowrank == 0 && indexer_budget > 0` (статичные hyper-connections + sparse indexer);
- `default_sub30g_prefill_chunk(facts, model)` — если static-hc-sparse и VRAM ≥ 20 GiB → 8192; иначе `hc_count > 1 ? 4096 : 2048`;
- `default_120_prefill_chunk(model)` — static-hc-sparse → 16384; иначе 8192;
- `supports_l2_persist(facts)` — `l2_bytes >= 32 MiB && persisting_l2_max_bytes >= 16 MiB`;
- `slide_bias_1024_bytes(model)` — `1024 * q_heads * 1024 * sizeof(uint16)` (байты bias-таблицы sliding-prefill на 1024 токена);
- `is_tested_arch(f)` — `cc ∈ {86, 89, 120}`;
- **`Paths default_paths(facts, model)`** — дефолтный набор путей:
  - `attn = has_clusters ? cluster_reduce : atomic_reduce`;
  - `dense_m1 = auto_pick`;
  - `dense_mma = has_block_scaled_mma ? block_scaled_120a : bf16_dequant`;
  - `moe_down = (has_clusters || cc >= 90) ? fused_persistent : split_k`;
  - `moe_mma = has_block_scaled_mma ? block_scaled_120a : bf16_dequant`;
  - `prefill_gemm = prefers_pinned_prefill_gemm(facts) ? pinned_algo : heuristic` (cc == 89);
  - `sliding_prefill = (l2_bytes >= slide_bias_1024) ? split_1024_l2 : whole_chunk`;
  - `gates_router = non_coop`; `l2_evict_first = has_l2_evict_first`; `l2_persist_state = supports_l2_persist`; `pdl = has_pdl`;
- **`Profile build_preset(facts, preset, support, model)`**:
  - база: `support`; `w13_expert = w2_expert = nvfp4`; `vision = nullopt`;
  - `Preset::none`: dense = bf16; kv = has_fp8 ? fp8 : int8; gates_router = non_coop; l2_evict_first = facts; ctx = {fixed, 65536}; prefill_chunk = 2048; drafter = none; embed_host = false; vision = resident; возврат;
  - иначе `paths = default_paths(...)` и по пресету:
    - **rtx_3090**: dense = int8; kv = k8v4; moe_down = split_k; prefill_gemm = heuristic; sliding = whole_chunk; ctx = auto_uncapped; prefill_chunk = default_sub30g; drafter = dspark; embed_host = true; vision = resident;
    - **rtx_4090**: то же, но prefill_gemm = pinned_algo; sliding = split_1024_l2;
    - **rtx_5090**: dense = fp8; kv = fp8; moe_down = fused_persistent; prefill_gemm = heuristic; sliding = split_1024_l2 если `l2 == 0 || l2 >= slide_bias` иначе whole_chunk; prefill_chunk = default_120; embed_host = false;
    - **auto_pick**: VRAM ≥ 30 GiB → dense = has_fp8 ? fp8 : bf16; kv = has_fp8 ? fp8 : int8; ctx = auto_uncapped; prefill_chunk = (cc ≥ 120 ? default_120 : (VRAM ≥ 48 GiB ? 4096 : 2048)); drafter = dspark; embed_host = false; иначе (< 30 GiB) → dense = (cc ≥ 120 && has_fp8) ? fp8 : int8; kv = k8v4; ctx = auto_uncapped; prefill_chunk = default_sub30g; drafter = dspark; embed_host = true; vision = resident.
- `const char* unsupported_path_reason(paths, facts)` — первая причина неподдержки (иначе nullptr): cluster_reduce attn без clusters; cluster_reduce gates_router без clusters; coop_grid gates_router без coop launch; block_scaled_120a dense/moe без sm_120a; l2_evict_first без поддержки; l2_persist без 32/16 MiB; pdl без sm_90+.

### Публичные функции
- `bool is_supported(kv::Format, facts)` — `!spec.is_hw_fp8_required || facts.has_fp8`;
- `bool is_supported(QuantFormat, Role, facts)`:
  - dense: cap dense И (формат != fp8 || has_fp8);
  - expert: только cap expert;
  - vision: cap vision И (!= fp8 || has_fp8);
- `bool is_supported(Paths, facts)` — `unsupported_path_reason == nullptr`;
- **`Profile pick(facts, preset, overrides, model)`**:
  1. `support = (preset != none && is_tested_arch) ? tested : untested`;
  2. `p = build_preset(...)`;
  3. оверрайды (каждый с валидацией → `invalid_argument`):
     - `dense` (проверка поддержки) иначе `dense_repack == native` → bf16;
     - `kv` (проверка); `vision` (проверка); `exl3_dense`; `draft`;
     - `ctx`: не-uncapped и `tokens < 16` → ошибка;
     - `prefill_chunk_tokens <= 0` → ошибка;
     - `drafter`; `is_embed_host`;
     - `vision_preference`: enabled/resident → resident; dynamic → dynamic; off → off;
  4. оверрайды путей (`PathOverrides`): attn, dense_m1, dense_mma, moe_down, moe_mma, prefill_gemm, sliding_prefill, gates_router, l2_evict_first, pdl;
  5. финальная валидация: dense/kv/vision-форматы на sm_X; l2_evict_first (с причиной из `l2_hints_off_reason`); `unsupported_path_reason`;
  6. возврат `p`.
- **`void fill_facts_flags(Facts&, const FactsFlagInput&)`**:
  - `k_min_cluster_size = 16`; `k_graph_cond_min_cuda = 12080`;
  - копирование cc/версий/coop;
  - `has_fp8 = cc >= 89`; `has_pdl = cc >= 90`;
  - `has_l2_evict_first = compiled && cc >= 80 && runtime >= 12040 && driver >= 12040`;
  - `max_cluster = (cc >= 90 && cluster_attr) ? max(1, max_potential_cluster_size) : 1`; `has_clusters = max_cluster >= 16`;
  - `has_graph_conditionals = compiled && runtime >= 12080 && driver >= 12080`;
  - `has_block_scaled_mma = has_sm120a_image`.
- `std::string format_cuda_version(int version)` — `version/1000 . (version%1000)/10` (напр. 12080 → "12.8"); ≤ 0 → пусто.
- `std::string l2_hints_build_off_reason(int toolkit_version)`: ≥ 13040 → «disabled at build time (SEPPIA_L2_HINTS=0)»; ≤ 0 → «needs CUDA 13.4+ toolkit»; иначе «built with CUDA X, needs 13.4+».
- `std::string l2_hints_off_reason(const Facts&)` — порядок проверок: «disabled by profile» → «requires sm_80+» → runtime < 12.4 → driver < 12.4 → build-причина → «unsupported on this GPU/driver».
- `std::string describe(const Precision&)` — «dense=X expert=Y[/Z] kv=W» + опционально « exl3_dense=M» (если exl3 involvement) + « [sm120a]» (block_scaled mma).

---

## src/mem/admission.cpp (718 строк)

Реализация Ledger (см. `admission.h`). Namespace `seppia::admission::v084` + `seppia::cuda`.

### Методы Account
- **`Shortfall Account::check(physical_bytes, ownership_bytes) const`**:
  - `available = add(free_bytes, returned_bytes)`;
  - `required = add(add(floor_bytes, charged_bytes), add(pending_bytes, physical_bytes))`;
  - `effective_owned = max(owned_bytes, observed_used_bytes)`;
  - `owned = add(add(effective_owned, pending_owned_bytes), ownership_bytes)`;
  - возврат `{physical: required > available ? required - available : 0, ownership: cap && owned > cap ? owned - cap : 0}` (всё через `checked::add` — переполнение → `overflow_error`).
- **`size_t Account::headroom_bytes(extra_floor) const noexcept`**:
  - `available = sat_add(free, returned)`; `effective_floor = max(floor, extra_floor)`;
  - `committed = sat_add(effective_floor, sat_add(charged, pending))`;
  - `physical = sat_sub(available, committed)`;
  - без cap → physical; иначе `owned = sat_add(max(owned, observed), pending_owned)`; `min(physical, sat_sub(cap, owned))`.

### `struct Ledger::State` (определение здесь)
- `struct ResourceGate { thread::id exclusive_owner; size_t exclusive_depth = 0; vector<thread::id> shared_owners; }` — пер-ресурсный rw-gate;
- поля: `mutex stats_`; `condition_variable gate_cv_`; `Balance state_`; `bool retired_`; `DiscoverFn discover_`; `vector<Ceiling> defaults_`; `vector<Budget*> budgets_`; `vector<ResourceGate> gates_`; `thread::id all_exclusive_owner_`; `size_t all_exclusive_depth_`;
- методы: `check_healthy()`, `poison()`, `sync_ceilings()`, `can_acquire_shared/can_acquire_exclusive`.

### Анонимный namespace
- `void require(const Limit&, size_t extra, size_t floor_override = 0)`:
  1. неразрешённый лимит → `runtime_error("required memory observation unavailable")`;
  2. `effective = account` с `floor = max(floor, override)`; `gap = effective.check(extra, extra)`;
  3. shortfall → диагностика `"memory admission denied (kind=N id=N free=N floor=N owned=N shortfall=N)"` + `throw Exhausted(resource, detail, shortfall, demand + extra, is_ownership)`.
- `void verify_indices_locked(state, indices, all_scopes)` — `check_healthy` + `require(..., 0)` по всем/выбранным лимитам.
- `void cancel(Account&, size_t bytes)` — откат pending: `pending -= bytes; pending_owned -= bytes`.
- `bool gate_free_for_exclusive(gate, self)` — нет чужого exclusive-владельца и все shared-владельцы = self.

### GateToken (rw-блокировка)
- **ctor**: под `stats_`:
  - exclusive: обнаружение «upgrade» (уже держим shared на этих gate'ах) → `logic_error("cannot upgrade shared ledger gate")`; иначе `gate_cv_.wait(can_acquire_exclusive)`; затем регистрируем: all_scopes → `all_exclusive_owner_ = self, ++depth`; иначе по каждому индексу `gate.exclusive_owner = self, ++exclusive_depth`;
  - shared: `wait(can_acquire_shared)`; reserve capacity shared_owners; push self.
- `release()` — под lock: all_scopes → `--all_exclusive_depth_` (ноль → сброс владельца); exclusive → по gate'ам `--exclusive_depth` (ноль → сброс); shared → erase self из shared_owners; затем `gate_cv_.notify_all()` + `owner_.reset()`.
- move-операции — exchange.

### Свободные функции
- `bool valid(Resource)` — `id >= 0 && kind <= graph_keys`;
- `bool covers_sources(limits, scope, direct_return)` — может ли scope «поглотить» возврат: `direct_return <= owned`; затем для каждого другого применимого источника: его owned/pending/pending_owned не должны превышать вычеты по scope (иначе false); вычитаем;
- `optional<Resource> invalid_limit(limits)` — первый лимит, где: невалиден, дубликат, `is_unified_memory` не на device, или `!covers_sources(..., 0)`.

### State-методы
- `can_acquire_shared(indices, self)` — нет чужого all-exclusive и нет чужих exclusive на выбранных gate'ах;
- `can_acquire_exclusive(indices, all_scopes, self)` — нет чужого all-exclusive; все затронутые gate'ы свободны (`gate_free_for_exclusive`);
- `check_healthy()` — `retired_` → `logic_error("closed memory ledger")`; `!healthy` → `runtime_error("memory backing lost during cleanup")`;
- `poison()` — `healthy = false`;
- `sync_ceilings()` — для каждого лимита: floor/cap из defaults; затем все активные Budget'ы: floor = max, cap = min (если задан).

### Ledger
- **ctor `(limits, discover)`**: валидация (`invalid_limit` / пустой → `invalid_argument("invalid memory limits")`; любой UMA-лимит требует наличия `ram`-лимитита → иначе `"missing shared memory resource"`); заполнение `defaults_` (resource, floor, cap) и `gates_`;
- **dtor** — под lock: `retired_ = true`;
- `include(resource)` — леникое добавление устройства: уже есть → выход; нет discover/невалиден → `invalid_argument("unknown memory resource")`; `discover(resource)`; валидация «свежего» лимита (device-kind, пустые owned/pending); повторная проверка под lock; UMA без ram → ошибка; push в limits/defaults/gates + `sync_ceilings`;
- `inspect(resource)` / `snapshot()` — под lock;
- `verify(resources)` — пусто → все scope; иначе `resolve_indices` + `verify_scope`;
- `fail_cleanup(state, operation)` — poison + печать в stderr; нестатический вариант;
- `resolve_indices(state, resources)` — индексы уникальных ресурсов (неизвестный → `invalid_argument("unknown memory observation resource")`);
- `resolve_affected_indices(state, target, allow_missing)` — все индексы, к которым primеняется target (через `applies`); отсутствующий при !allow_missing → ошибка;
- **`reserve(requests)`** — ядро:
  1. пусто → `invalid_argument("empty memory reservation")`; `include` для каждого ресурса;
  2. под lock: для каждого запроса найти источник; для каждого применимого лимита: слить дебет (bytes суммируются, floor — max);
  3. shared-GateToken по индексам + lock; `check_healthy`; `require` для каждого дебета (с floor);
  4. инкремент `pending_bytes`/`pending_owned_bytes`;
  5. собрать `Grant{debits, epoch, owner}`.
- **Grant**:
  - move-ctor/assign (assign сначала `withdraw()`); dtor → `withdraw()`;
  - `withdraw()`: если `backed_` → `healthy = false` (poison — нельзя просто откатить уже закоммиченную аллокацию); иначе `cancel` всех дебетов;
  - `start_back()` — shared-gate по индексам дебетов (не-backeed grant → `logic_error("memory grant is not pending")`);
  - `validate_back_locked()` — health + `epoch == grant.epoch_` (иначе `logic_error("stale memory grant")`) + `require(..., floor)` + checked-сложение потенциальных charged/owned/observed;
  - `cancel_and_detach()` — откат pending + detach;
  - `poison_and_detach()` — poison + detach;
  - `commit_back_locked()` — для каждого дебита: cancel pending; `charged += bytes; owned += bytes; observed += bytes` (если observed > 0); `backed_ = true`;
  - `start_release()` — только backed (`logic_error("memory grant is not backed")`);
  - `validate_release_locked()` — `owned >= debit.bytes` (иначе `logic_error("memory ownership lost")`) + checked `returned += bytes`;
  - `commit_release_locked()` — `owned -= bytes; returned += bytes; observed = max(0, observed - bytes)`; detach owner.
- `collect_sample_targets` / `commit_sample_results` / `verify_scope` / `poison_state` — поheader-описанию; `commit_sample_results`: при `invalidate_pending` — `epoch++`; для каждого результата: `is_resolved`, `free_bytes`, `observed_used_bytes`, опциональный `cap_bytes` в defaults, сброс `charged/returned`; затем `sync_ceilings`.

### `available_ram_above_floor(ledger, mem, floor)`
1. `raw_avail = sat_sub(effective_available, floor)`;
2. без ledger → raw;
3. три скоупа `{ram, commit, cgroup}`: для каждого найденного: неразрешён → 0; `headroom = min(headroom, account.headroom_bytes(floor))`;
4. ни одного скоупа → raw; иначе `total > 0 ? min(headroom, raw) : headroom`.

### `seppia::cuda::observe_device_reading(input)`
Чистая арифметика наблюдения устройства:
1. `pool_reserved = sat_add(graph_pool_reserved, default_mempool_reserved)`;
2. `owned_plus_pools = sat_add(owned, pool_reserved)`;
3. `device_used = sat_sub(total, reported_free)`;
4. `fallback_used = (!UMA && есть external_baseline) ? sat_sub(device_used, baseline) : owned_plus_pools`;
5. `observed_used = nvml_process ? max(nvml, owned_plus_pools) : max(fallback_used, owned_plus_pools)`;
6. `cap = (UMA && host_ram > 0) ? min(total, host_ram) : total`;
7. `remaining = sat_sub(cap, max(owned, observed_used))`;
8. `Reading{free = min(reported_free, remaining), cap, used = observed_used}`.

---

## src/mem/plan.cpp (2425 строк)

Ядро планирования памяти: `plan_memory`, раскладка MoE-экспертов, подбор пула слотов, форматирование отчёта. Namespace `seppia::gpu`.

### Константы и хелперы (анонимный namespace)
- `k_min_ctx_tokens = 16`; `k_kv_resident_slab_pages = 512`; `k_kv_resident_plane_align_bytes = 256`; `k_kv_resident_transient_prefill_stage_budget_bytes = 64 MiB`; `k_prepare_blas_workspace_bytes = 32 MiB`; `k_prepare_graph_context_baseline_bytes = 16 MiB`; `k_prepare_graph_per_layer_per_graph_bytes = 512 KiB`; `k_prepare_verify_base_rows = 32`; `k_prepare_verify_bucket_step_rows = 16`; `k_initial_auto_expand_verify_rows = 48`; `k_prepare_drafter_graph_bytes = 32 MiB`; `k_prepare_drafter_batch8_graph_bytes = 12 MiB`;
- ресурсы-константы: `k_ram`, `k_commit`, `k_pin`, `k_file`;
- `sum_bytes(initializer_list)` — checked-сумма;
- `find_reclaim_bytes(request, device_id)` — запись reclaim для устройства (0 если нет).

### `validate_inputs(devices, footprint, request) -> string` (пусто = ок)
Проверки: непустой список устройств; валидность KV-форматов (request и default); валидность working sets (drafter/prefill: min ≤ preferred, slots ≥ 0); `min_prefill_chunk_tokens ≥ 0` и ≤ max; `min_verify_rows ≥ 0`; устройства: `device_id ≥ 0`, уникальность, `cuda_free ≤ total_vram`; peer-ids: не primary, известны, уникальны; reclaim: уникальны, устройство известно, ≤ total_vram; `ctx.tokens ≥ 16` (если не uncapped-auto); `max_batch_slots ≥ 1`; `max_decode_m ≥ 1`; `kv_pool_tokens ≥ 16`; `kv_pool_floor_tokens ≥ 0` и ≤ kv_pool_tokens; MoE-слои: `experts > 0`, `0 ≤ top_k ≤ experts`, `slot_weight` finite > 0.

### `is_kv_supported(layout)` — `page_tokens > 0 && bytes_per_page() > 0`.

### `resolve_kv_format(footprint, request, error_out) -> optional<Format>`
1. не-явный запрос + `prefer_default_kv_format` + default поддерживается → default;
2. запрошенный формат поддерживается → он;
3. явный запрос без поддержки → ошибка со списком поддерживаемых;
4. fallback из `footprint.kv_fallback[requested]`;
5. default-формат;
6. первый поддерживаемый; иначе ошибка «no supported KV format».

### `SpillModeDecision resolve_pre_spill_mode(primary, host, footprint, request)`
- UMA → reject («spilled MoE unsupported on unified-memory GPUs»);
- явный `gpu` → gpu;
- проверка hybrid-пригодности: `supports_cpu_miss_compute`, `supports_avx2`, `usable_physical_cores >= 4`, нет dynamic MoE LoRA;
- пригоден → hybrid; иначе если запрошен hybrid → reject с причиной; иначе fallback-причина (gpu).

### `format_kv_fit_hint(max_ctx_by_fmt, current_format, target)` — подсказка «try --ctx N or --quant kv=X».

### `Snapshot observe_snapshot(devices, host, request)`
Строит начальный снапшот лимитов:
- на каждое устройство: `free = min(cuda_free, nvml_free)`; `occupied = total - free`; `reclaim = min(occupied, request.reclaim)`; UMA: reclaim добавляется к available/commit и ограничивается RAM; `usable_free = free + reclaim`; `floor = vram::startup_floor_bytes(is_wddm, usable_free, total, vram_reserve)`; UMA: `available = min(available, usable_free)`, общий floor = max; лимит `{device, {usable_free, floor, 0, vram_budget}, resolved, is_uma}`;
- хост: `pin_budget = vram::probe_host_budget(...)`; лимиты `ram {available, shared_floor}`, `commit {commit}`, `pin {pin_budget}`, `file {SIZE_MAX}`.

### `find_account(snapshot, resource)` — ссылка на Account (invalid_argument если нет).

### Charge-хелперы
- `charge_resource(costs, phase, resource, acquire, release = 0)` — push PhaseCost с инкрементальным `step = costs.size()+1`;
- `charge_host(costs, phase, bytes, is_pinned)` — ram + commit (+ pin если pinned);
- `release_host(...)` — то же с release-байтами.

### KV-хелперы
- `kv_extent_bytes(layout, pages)` / `kv_planes_extent_bytes` / `index_plane_extent_bytes` — обёртки над extent с `overflow_error` при nullopt;
- `kv_resident_min_pages(cap, active_slots)` — `pages_per_row = max(0, max_selected_blocks_per_row) + 2`; `row_bound = slots × pages_per_row`; возврат `max(1024, cap.min_resident_pages, row_bound)`;
- `kv_resident_slab_pin_bytes(layout, host_page)` — сумма по K/V/aux-плоскостям `kv_resident_plane_span_bytes(512, stride, 256) × copies`, затем `round_up` до host-страницы;
- `kv_resident_host_bytes(layout, reserved_pages, host_page)` — `slab_count × slab_pin_bytes`;
- `kv_resident_metadata_vram_bytes(layout, cap, reserved_pages, resident_pages, max_step_rows, prefill_chunk_tokens)` — VRAM-метаданные KV-resident: на слой (`layers = max(k.copies, v.copies)`): reserved-массив int32, resident-массив int32, used-биты (ceil(resident/32) слов), resident uint32, miss-массивы `2 × max_misses` int32 (max_misses = min(resident, max(1024, max_step_rows × pages_per_row))), + 256 B; всё round_up до 256; плюс `d_chunks` (slabs × 8 B), плюс stage-буферы: `single_stage` (2 шт.) и `transient_stage` (≤ 64 MiB бюджет, страницы ≤ reserved).

### `layer_plane_bytes(layer, slots, granularity)` — сумма round_up(stride × slots) по ненулевым plane_strides; если все нулевые — round_up(slots × slab); без granularity — slots × slab.

### `struct Inventory` — измеренное состояние: `layers (vector<LayerExpertPlan>)`, `resident_bytes[card]`, `device_slots[card]`, `reserve_bytes`, `host_bytes`, `mapped_bytes`, `disjoint_bytes`, `stage_bytes`, `pinned_stage_bytes`, `capacity`.

### `struct ExpertPlacement` — результат раскладки: `fixed (Inventory)`, `cache_layers (vector<CacheLayer>)`, `cache_indices`, `backing`, `mode`, `granularity_bytes`, `is_elastic`, `uses_tier`, `is_valid`, `moe_host_budget_exceeded`, `host_pin_deficit_bytes`.

### `integer_slot_weight(float)` — `round(weight × 65536)` в [1, u32max], иначе invalid_argument.

### `place_experts(snapshot, devices, host, footprint, request, mode, backing, use_peers, promoted_layers, reserved_pin_bytes = 0)`
Раскладка MoE-экспертов:
1. `uses_tier = supports_nvme_experts && mode == gpu`; `is_elastic = backing != none && kv_grow && supports_kv_grow && !uses_tier && vmm_granularity > 0`; `granularity` для elastic/tier;
2. `pin_headroom = sat_sub(pin.free, reserved_pin)`; `available_pin = min(moe_host_budget ?: MAX, pin_headroom)`;
3. tier + pinned_ram: для каждого не-promoted-слоя с `measure_tier`: полная RAM-потребность и NVMe-stage; если полная > available: stage ≤ available → резерв stage; иначе → невалидно (дефицит);
4. по слоям:
   - `assign_resident(card)`: peer (card > 0) или primary (card 0); обновляет resident_bytes/device_slots/resident_experts;
   - peer-ветка (use_peers && supports_peer_vram && !measure_tier): первый peer с P2P (и в списке peer_gpu_ids если задан), где чек account проходит;
   - иначе resident (backing none / resident_only / experts == 1 / idx < promoted);
   - иначе spill-слой: `max_slots = experts - (direct_elastic ? 0 : 1) - fetch_scratch`; `floor_slots`: tier → 0; hybrid → max(1, min(max_slots, top_k)); gpu → clamp(top_k × max_decode_m, 1, experts-1); невалидно если max < floor;
   - `primary_vram_slots = floor_slots`; `ram_slots = experts`; file_mmap → mapped_bytes += всё; иначе RAM-charge через `measure_tier` (или round_up(slab × slots)); tier-режим: если не влезает — `largest_fitting` по интервалу [0, experts] и остаток в nvme_slots; дефицит pin → невалидно;
   - запись в `cache_indices`/`cache_layers` `{layer, floor, max, weight}`;
5. пустые cache_layers → `is_elastic = false`.

### `measure_inventory(placement, footprint, prefix_counts, page_bytes) -> Inventory`
Измерение с учётом prefix-расписания слотов: для каждого cache-слоя `live_slots = prefix_counts[idx]`; `device_bytes_for(slots)` (measure_tier или layer_plane_bytes); `reserve_bytes += live - base` (для elastic); resident/device_slots/capacity-обновления; `is_fully_resident` если все слои полные; `min_cached_slots`; `disjoint_bytes += (experts - live) × slab`; hybrid: `offloaded_slots` → `measure_hybrid_stage_bytes` → stage_bytes.

### `recommended_batch_slots(footprint, layers, max_batch_slots)`
Для неполностью resident-слоёв кандидаты: {1,2,4,8,16,32,64}; `miss_prob = 1 - top_k/experts`; `expected_unique = experts × (1 - miss_prob^slots)`; слой «удерживает» slots пока `expected_unique ≤ 0.75 × primary_vram_slots`; best = min по слоям и cap; `primary_vram_slots <= 0` → 1.

### `fit_pool_config(limits, plan, prefill_chunk_tokens, accepts, prepare_only) -> PoolConfig`
Подбор пула жадным максимизированием через `largest_fitting`:
1. валидация dimension'ов (иначе invalid_argument);
2. hybrid+spilled → `max_slots/max_verify_rows = min(..., hybrid_max_decode_rows)`;
3. drafter-placement neural cap;
4. базовый pool из plan (ctx, prefill_chunk, kv pages, checkpoint_slots); проверка `accepts(pool)`;
5. `maximize(field, cap)` — бинарный поиск максимального значения поля, при котором `accepts(candidate)`; special-case `max_spec_verify_rows` → bucket-округление вниз + минимальный neural/suffix slot;
6. порядок: auto_expand → checkpoint(≤1) → max_slots(active_cap) → verify-строки (initial cap 48 при auto_expand) → draft-слоты; иначе max_slots → checkpoint → verify → draft;
7. не-prepare_only + auto_expand: paired-расширение (max_slots вместе с neural/suffix), повторные maximize;
8. финальный maximize checkpoint до checkpoint_cap.

### `struct PolicyVariant` — вариант политики: drafter-placement, vision, ple_io, embed_host, dense_repack + порядки (profile/working_set/tier/upgrade) + `policy_index`.

### `struct PlannerState` — состояние планировщика
Поля: ссылки на входы, `observed` (снапшот), `frontier`, `best` (MemoryPlan), `max_ctx_by_fmt[12]`, `gpu_floor_max_ctx_by_fmt[12]`, `refusal` (Fit), `minimum_only` (есть давление без shortfall), `moe_host_budget_exceeded`, `host_pin_deficit_bytes`.
Методы:
- `align_pin_bytes(bytes)` — round_up до host-страницы;
- `effective_aux_pin_bytes()` — aux pin, если влезает в pin-free;
- `fit_spilled_experts_with_pin_reserve(base, use_peers, promoted, reserved_pin)` — tier: повторный place_experts; иначе бинарный поиск минимального `promoted_layers`, при котором раскладка влезает в pin-бюджет с резервом;
- `non_expert_pin_bytes(policy, uses_kv_resident)` — ple pin (ram-режим) + fixed KV host pin + aux + embed-host + drafter pin;
- **`evaluate_candidate(policy, placement, inventory, format, format_rank, ctx_tokens, prefix_slots, record_refusal, publish_winner, prepare_only, fixed_pool, chosen_pool_out, resident_pages)`** — ядро оценки одного кандидата:
  1. fills MemoryPlan: kv_layout с granularity (VMM если растёт), страницы (`to_pages = ceil_div(tokens, page_tokens)`), reserved/initial/floor pages (grow-логика с `k_kv_grow_steady_tokens = 8192`), resident-pages;
  2. KV-байты: resident → vram pool + index planes + host slabs; иначе extent(initial) + grow-bytes;
  3. заполнение полей плана (формат, embed_host, vision, repack, ple, lm_head_q6, spill, expert-байты, drafter);
  4. веса: `target_weights = static_dense + embed (если не host) + lm_head + vision (resident) + pruned_unembed + repack_delta`; drafter-байты отдельно;
  5. pin-байты: aux + embed-host + drafter + expert host + stage; PLE RAM (pinned) отдельно;
  6. per-format checkpoint/slot/verify-байты;
  7. host-KV бюджет: resident → 0 + disable_reason; !supports_tier_parking → unsupported; disabled → user_disabled; fixed_bytes → align(request); auto_size → UMA → unified_memory; иначе `min(pin_free - load_pin, ram_free - load_ram, commit_free - load_ram)` → `avail_pin_for_host_kv` → `auto_host_kv_budget_bytes`; ноль → insufficient_free_ram;
  8. `Choice`: PathId (policy_index, format_rank, has_drafter, uses_kv_resident, static_prefix_slots), extension = prefix_slots; Preference (ctx, profile_order = format_rank×12 + policy.profile_order, порядки, protected_work — заполняется в score_pool, kv_resident-флаги, pinned-host-table, downgraded mmap);
  9. PhaseCost'ы load: веса на primary; host-charges (pinned_aux, ple); file (mapped + aux_mmap); expert-bytes по картам (primary + reserve если resident); lora stage (acquire+release); drafter-веса + load-peak-дельта;
  10. `score_pool(pool_candidate, should_publish)` — lambda: проверка resident-min-pages; `protected_work` (7 полей: prefill_chunk, checkpoint, slots, verify_rows, neural, suffix, initial_kv_pages — порядок полей зависит от auto_expand); PreparationId; capacity; prepare-стоимость: scratch (prefill/decode с aliasing), fixed (park bounce + blas workspace), graph bytes (`prepare_graph_bytes`), KV-resident metadata, slot/checkpoint/verify-строки, neural ring; charge prepare (working + initial KV + host KV init); protected_path (grow KV + vision dynamic peak + shrink-возврат); fill-путь (elastic reserve: fill + grow/shrink-возврат); `frontier.consider(choice, publish)`; при успехе и публикации — заполнение плана (cards с projection-аккаунтами, UMA-кламп), `best = plan`;
  11. пул: fixed_pool или `fit_pool_config` (с minimum_only-фильтром и suppress_auto_expand при не-polной резидентности); финальный `score_pool`.
- `struct CandidateSpec` — спецификация кандидата (variant, placement, schedule, format, ranks, cap_tokens, probe/min_res_pages, competitive, coupled_hybrid);
- `search_candidate(spec, floor_inventory, target, format_max_ctx)`:
  1. min_ctx = max(16, kv_pool_floor); не-конкурентный → +1 к форматному максимуму; fixed+давления → cap;
  2. `fits_context(ctx)` = evaluate_candidate (prepare_only); coupled_hybrid → перебор prefix 1..extra_slots;
  3. `fitted_ctx = largest_fitting([min_ctx, max_ctx])`; обновление форматных максимумов;
  4. доминирование-фильтр (profile_order и т.д.);
  5. выбор prefix (coupled_hybrid: largest_fitting по [0, extra]; иначе protected pool + largest по [1, extra]);
  6. resident auto_pick: подбор оптимальных resident-страниц (`largest_fitting` по [probe, fitted-1]);
  7. финальный `evaluate_candidate(..., publish = true)`;
- `search_formats(variant, placement, schedule, formats, target, use_peers, promoted)` — по всем формат-кандидатам: non-resident-прогон + resident-прогон (если разрешён: not sealed, supported, не UMA, can_map_host; pin-резерв под KV-resident → возможная перестановка experts через `fit_spilled_experts_with_pin_reserve`);
- **`choose(preferred_format) -> MemoryPlan`** — главный проход:
  1. `target = request.context_limit(footprint, primary.total_vram)`; список форматов (preferred + поддерживаемые);
  2. ранние отказы: dense FP8 repack без FP8 GPU; все проверки `--kv-resident` (tokens > 0, supported, не UMA, can_map_host, не sealed, min pages);
  3. `spill = resolve_pre_spill_mode(...)`;
  4. векторы политик: vision_modes (auto: resident [+dynamic] + off; enabled/resident/dynamic/off), repack_modes, embed_modes, ple_modes, drafter_choices (валидация placement'ов);
  5. отказы: embed host без поддержки; PLE RAM без поддержки; moe_host_budget > pin free;
  6. `explore_placement(base, tier_order, use_peers, promoted)` — вложенные циклы vision × drafter-формат × ple × embed × repack → `eval_policy` (pin-коррекция через `fit_spilled_experts_with_pin_reserve` → `search_formats`);
  7. `examine_topology(use_peers)`: сначала gpu/none-backing; если есть MoE и не reject: ранний выход при идеальном плане; spill-режимы (hybrid [+gpu при auto]); для каждого `promoted` от 0 до числа слоёв: place_experts(pinned_ram) → (при promoted == 0: pin-headroom-подбор минимального promoted бинарным поиском) → explore; hybrid + mmap-эксперты → file_mmap-вариант;
  8. `examine_topology(false)`; при > 1 устройстве — `examine_topology(true)`;
  9. пост-обработка: kv-resident disable reasons; is_wddm; vmm_ram_parking; pin limit; max_startable_ctx_by_fmt; refusal;
  10. при не-feasible: reject_reason (spill reject / moe budget / pin deficit / ple / generic) + KV-fit hint; finalize_infeasible;
  11. успешный: spill fallback reason; gpu_floor_fits_reserved_kv; residency summary.

### Свободные функции
- `append_json_escaped(out, s)` — JSON-эскейп строк (управляющие → \uXXXX);
- `append_int_array(out, layers, field)` — `[1,2,3]` по поле LayerExpertPlan;
- **`int reconcile_pages(const ReconcileInput&)`** — обёртка: `eff_gran = max(vmm_granularity, vmm_grow_chunk)`; заполнение `vram::ReconcilePagesInput` (включая `kv = kv_layout.extent_input(initial_mapped_pages, eff_gran, uses_kv_resident, host_page)`); вызов `vram::reconcile_pages`;
- **`prepare_graph_bytes(num_layers, use_cuda_graphs, has_drafter, pool, expected_warm_graph_count, dual_dispatch_graphs)`**:
  1. нет слоёв/графов → 0;
  2. `extra_buckets = max(0, warm_slot_bucket_count(max_slots) - 1)`;
  3. `capped_verify_rows = min(max_spec_verify_rows, max(48, max(1, max_slots) × 16))`;
  4. `extra_verify_buckets = ceil((capped - 32)/16)` при capped > 32;
  5. `default_decode_graphs = 2 + extra_buckets × 2`; `verify_graphs = extra_verify_buckets × max(1, extra_buckets)`;
  6. коррекция по `expected_warm_graph_count` (если задано: масштабирование через reference 5 buckets);
  7. `graph_bytes = layers × total_graphs × dispatch_sets × 512 KiB`;
  8. drafter: 32 MiB (+12 MiB при neural_slots ≥ 8);
  9. итог: 16 MiB baseline + graph + drafter;
- `estimate_second_graph_set_bytes(...)` — `max(measured_first, dual - single)` + extra verify graphs (≥ 6 при extra_pairs) + drafter ×2;
- `compute_elastic_fill_headroom_bytes(planned, pool_reserved, use_graphs, captured, pending_second)` — без графиков → 128 MiB; captured → max(128 MiB, pending); иначе max(128 MiB, planned - pool_reserved, pending);
- `select_pool(limits, plan, prefill_chunk, accepts, prepare_only)` — делегат `fit_pool_config`;
- **`MemoryPlan plan_memory(devices, host, footprint, request)`** — вход: validate_inputs → host page power-of-two → resolve_kv_format → `PlannerState(...).choose(format)`; перехват `overflow_error` (FitStatus::overflow) и `invalid_argument` (FitStatus::invalid) в reject_reason;
- `summarize_residency(plan, total_layers, experts_per_layer)` — резидентность: для spill-плана суммарные VRAM-слоты vs общие; `resident_ratio = clamp(vram/total)`; `resident_layers = round(dense + ratio × moe)`, кламп `≤ total - 1`;
- `format_layout(plan, stage, generation, arenas, account)` — JSON-отчёт: stage, generation, source_id (hex), snapshot_id, shape {ctx, kv_format, prefill_chunk, pool_slots, checkpoint_slots, verify_rows, neural_slots, suffix_slots, mapped_pages, reserved_pages, expert_slots[], fetch_slots[], layer_ids[]}, vram_budget, adjustment/reject, completion (unresolved/acquired/preview), observed_owned/pending, arenas [{id (адрес), bytes}].

---

---

# src/tier/ — KV-кэш многоярусного паркинга (L2 host RAM, L3 disk)

## src/tier/budget.h (63 строки)

Namespace `seppia::tier::detail`. Pure-constexpr-математика бюджетов парковки.

- **`constexpr size_t align_down_pages(bytes, page_bytes)`** — `(bytes / page_bytes) * page_bytes`; `page_bytes == 0` → вернуть как есть.
- **`constexpr size_t pick_host_stage_bytes(total_bytes, avail_pin_bytes)`**:
  - `total == 0 || avail == 0` → 0;
  - `k_min_stage_bytes = 4 MiB`, `k_max_stage_bytes = 256 MiB`;
  - `scaled = bit_floor(avail / 32)` (pin-бюджет делим на 32 и округляем вниз до степени двойки);
  - `clamped = clamp(scaled, 4 MiB, 256 MiB)`;
  - результат `min(total, min(avail, clamped))`.
- **`constexpr size_t pick_bg_park_budget_bytes(effective_avail_ram_bytes)`** — фоновый парковочный бюджет: `clamp(avail / 16, 256 MiB, 1 GiB)`.
- **`struct AutoHostBudgetInput`** — входной набор: `HostMemInfo mem`; `currently_pinned_bytes`; `pin_limit_bytes`; `pin_headroom_bytes`; `page_bytes = 4096`; `full_snapshot_bytes` (полный размер снапшота KV); `planned_budget_bytes` (optional — плановый бюджет из planner'а); `has_pin_limit_override`; `is_windows`; `is_wddm_host`; `platform_pin_budget_bytes` (optional).
- **`constexpr size_t plan_auto_host_budget(in)`**:
  1. `planned == 0` → 0 (явный «выключить»);
  2. `pin_cap = vram::probe_host_budget(mem, currently_pinned, pin_limit, pin_headroom, has_override, is_windows, is_wddm_host || is_windows, false, platform_pin_budget)`;
  3. если задан `planned` → `align_down_pages(min(planned, pin_cap), page_bytes)`;
  4. иначе `avail_pin = vram::avail_pin_for_host_kv(pin_cap)`; результат `vram::auto_host_kv_budget_bytes(mem.total_bytes, currently_pinned, avail_pin, full_snapshot_bytes, page_bytes)`.

## src/tier/disk.h (14 строк)

`seppia::tier::disk`: единственный интерфейс — `std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes, const Fingerprint& fingerprint)`. Реализация `DiskStore` в `disk.cpp`.

## src/tier/state.h (43 строки)

`enum class BlockState : uint8_t` — состояния блока слота: `empty = 0`, `staging = 1`, `resident_l1 = 2`, `spilling_l2 = 3`, `resident_l2 = 4`, `spilling_l3 = 5`, `resident_l3 = 6`, `restoring = 7`, `tombstoned = 8`, `poisoned = 9`. `k_block_state_count = 10`; static_assert'ы: `empty == 0`, `poisoned + 1 == count`.

`constexpr bool is_restorable_block(BlockState)` — true только для `resident_l1/l2/l3`; все остальные состояния (включая staging, spilling, restoring, tombstoned, poisoned) — false.

## src/tier/prefix.h (73 строки)

Хелперы поиска префиксов KV-парковки.

- **`inline bool is_superseded_by(existing, incoming)`** — incoming «заменяет» existing: совпадают `tenant_ns`, `image_digests` и полные `tokens` (vector equality). Используется для вытеснения устаревших версий того же промпта.
- **`inline bool same_entry(a, b)`** — `is_superseded_by(a,b)` + равенство `runtime_metadata`, `drafter_context`, `warmed_prefix`.
- **`inline bool image_digests_match_prefix(stored, query, prefix_tokens)`** — сверка image-дайджестов внутри префикса: идём по `stored`, пока `start_token < prefix_tokens`; каждый должен совпадать с очередным `query` (иначе false); после цикла — ни один оставшийся `query` не должен попадать в префикс.
- **`template<class SlotT> optional<PrefixMatch> find_longest_prefix(slots, prompt, min_tokens, location, allow_equal = false, tenant_ns = 0, image_digests = {})`**:
  - `min_len = max(0, min_tokens)`;
  - по каждому слоту: если у типа есть поле `state` (requires-выражение) — пропустить не-restorable (`is_restorable_block`); проверить `tenant_ns`; `tokens.size() >= min_len` и (`allow_equal` ? `tokens.size() <= prompt.size()` : `tokens.size() < prompt.size()` — иначе пропуск); пропустить, если текущий best уже не меньше; проверить image-дайджесты на префиксе; `std::equal(tokens, prompt.begin())` → кандидат;
  - победитель — самый длинный подходящий; возврат `PrefixMatch{best->id, tokens.size(), location}`.

## src/tier/internal.h (145 строк)

Внутренние примитивы работы со спанами (device-память KV ↔ host).

- `std::unique_ptr<Store> open_host(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier)` — фабрика host-слоя (реализация в `host_ram.cpp`).
- **`template<class SpanT> size_t validate_spans(spans, owner, op)`** — валидация и суммарный размер: для каждого спана `effective_stride_bytes() >= row_bytes` (иначе `invalid_argument "stride_bytes < row_bytes"`); переполнение `rows × row_bytes` (u64 max); `packed_bytes() > 0` при `ptr == nullptr` — ошибка; переполнение общей суммы. Возврат `total_bytes`.
- **`template<bool k_d2h, class HostPtr, class SpanT> void copy_spans(HostPtr host, spans, Stream)`** — прямой копировать: для каждого спана: если `rows == 1 || stride == row_bytes` → `cudaMemcpyAsync` 1D (направление по `k_d2h`, `cudaMemcpyDefault`); иначе `cudaMemcpy2DAsync` (dst/src меняются местами по направлению). `host += packed` после каждого спана.
- **`template<bool k_d2h, class HostPtr, class SpanT> void copy_spans_slice(HostPtr host, offset_bytes, chunk_bytes, spans, Stream)`** — копирование только пересечения `[offset, offset+chunk)` с объединением спанов: для каждого спана вычисляем `[span_start, span_end)`, пересечение `[lo, hi)`; `local_off = lo - span_start`; 1D-случай — один `cudaMemcpyAsync`; 2D-случай — цикл по строкам: если смещение выровнено по строке и остаток ≥ row_bytes → `cudaMemcpy2DAsync` на полные строки, иначе частичный хвост `cudaMemcpyAsync`.

## src/tier/slab.h (144 строки)

- **`struct SlabAllocation`** — `{id, offset_bytes, payload_bytes, aligned_bytes, shared_ptr<const Meta> meta}`.
- **`struct SlabEvicted`** — то же + `bool superseded`.
- **`class Slab`** — first-fit slab-аллокатор внутри фиксированного бюджета (host RAM для KV):
  - ctor `Slab(budget_bytes, align_bytes = 256)` (align — степень двойки, иначе `invalid_argument`);
  - `alloc(entry, payload_bytes, evicted_out = nullptr, protected_id = 0, restorable = true)` + rvalue-перегрузка;
  - `commit_resident(id)`, `contains_slot(id)`, `free(id)`, `evict_lru(protected_id = 0)`, `pick_lru_victim(protected_id = 0)`, `has_gap_without_eviction(payload)`, `clear()`;
  - pin-API: `pin(id)`, `unpin(id)`, `pin_count(id)`, `has_pinned_slots()`;
  - `find_prefix(prompt, min_tokens, tenant_ns, images)`; `lookup(id)`, `list_mru()`, `meta(id)`, `touch(id)`;
  - `usage()`, `highest_live_end_bytes()`, `shrink_budget(new)`, `restore_budget(new)`, `plan_alloc_end_bytes(entry, payload, protected_id, restorable)`;
  - private: `struct Slot {id, offset_bytes, aligned_bytes, last_used_tick, in_flight_pins, state, meta}`; поля `budget_bytes_, align_bytes_, used_bytes_, next_id_ = 1, clock_, vector<Slot> slots_`; `align_size`, `find_gap`, `can_fit_around_immobile`, `erase_at`.
- **`class SlabPin`** — RAII-пин слота: ctor вызывает `slab.pin(id)` (при неудаче — пустой); move-only; `reset()` → `unpin`; `operator bool`, `id()`.

## src/tier/slab.cpp (398 строк)

Реализация `Slab`:

- `find_gap_in_spans(spans, need, budget)` (анонимный namespace): сортировка спанов по offset; курсорный проход — ищем зазор `off - cursor >= need`; в конце — хвост `[cursor, budget)`. `need == 0` → offset 0; `need > budget` → nullopt.
- **ctor** — проверка `is_pow2(align_bytes)`.
- **`align_size(bytes)`** — 0 → 0; переполнение → `SIZE_MAX`; иначе `math::align_up(bytes, align_bytes_)`.
- **`find_gap(need)`** — собрать спаны всех слотов (`aligned_bytes > 0`) → `find_gap_in_spans`.
- **`can_fit_around_immobile(need, protected_id)`** — зазор только среди «неподвижных» спанов (protected или in_flight_pins > 0).
- **`erase_at(index, superseded)`** — удалить слот, вычесть `used_bytes_`, вернуть `SlabEvicted`.
- **`alloc(entry, payload, evicted_out, protected_id, restorable)`**:
  1. fault-инъекция `host_pin_oom` по `payload_bytes`;
  2. `need = align_size(payload)`; `can_fit_around_immobile` — иначе nullopt;
  3. если `restorable` — сначала выбросить superseded-слоты (обратный проход: `is_superseded_by(slot.meta.entry, entry)`, не protected, не pinned, state == resident_l2) — они считаются «сдаваемыми на Milgram»;
  4. `find_gap`; если gap нет и `!restorable` — второй проход: поочерёдно выбрасывать superseded и перепроверять gap;
  5. пока gap нет — `evict_lru(protected_id)`;
  6. создать `Meta{id, entry, payload, Location::host_ram}`; state: restorable → `resident_l2`, иначе `staging`; `push_back` слот, `used_bytes_ += need`; вернуть `SlabAllocation`.
- **`commit_resident(id)`** — state → `resident_l2`, `last_used_tick = ++clock_`.
- **`free(id)`** — только если `in_flight_pins == 0`; иначе nullopt.
- **`evict_lru(protected_id)`** — минимальный `last_used_tick` среди unpinned/не protected; `erase_at(best, false)`.
- **`pick_lru_victim(protected_id)`** — то же, но только `resident_l2`-слоты; вернуть `SlabAllocation` (без удаления).
- **`clear()`** — оставить только pinned-слоты; остальные → `SlabEvicted`.
- **`pin/unpin/pin_count/has_pinned_slots`** — линейный поиск по id.
- **`find_prefix`** — делегат `find_longest_prefix(slots_, ..., Location::host_ram, true, ...)`.
- **`lookup(id)`** — только `resident_l2`.
- **`list_mru()`** — сортировка по убыванию `last_used_tick` (resident_l2).
- **`meta(id)`** — `shared_ptr<const Meta>` для resident_l2.
- **`touch(id)`** — `last_used_tick = ++clock_`.
- **`usage()`** — `Usage{slots_used, used_bytes_, budget_bytes_}`.
- **`highest_live_end_bytes()`** — max(offset + aligned) среди слотов.
- **`shrink_budget(new)`** — только если `new >= highest_live_end_bytes()`; иначе false.
- **`restore_budget(new)`** — только вверх.
- **`plan_alloc_end_bytes(entry, payload, protected_id, restorable)`** — симуляция аллокации без мутации: строим вектор `SimSlot` (immobile/superseded-флаги; superseded при restorable отбрасываются); в цикле: ищем gap среди симулированных спанов → вернуть `gap + need`; иначе выбить «жертву» (приоритет: superseded, затем минимальный tick; immobile — нельзя) и повторить; если жертв нет → nullopt. Используется `ChunkedSlab`/`HostRam` для предвычисления needed-end до роста chunk-бэкинга.

## src/tier/chunked_slab.h (211 строк)

- Константы: `k_host_chunk_min_bytes = k_host_chunk_max_bytes = 64 MiB`.
- **`constexpr pick_host_chunk_bytes(budget, page_bytes)`** — `clamped = clamp(min(budget, 64M), min(budget, 64M), 64M)`; если page валиден и нет переполнения — `min(budget, align_up(clamped, page))`.
- **`struct ByteSlice {byte* ptr; size_t bytes; bool is_pinned}`**; **`struct ChunkBuffer {byte* data; size_t bytes; shared_ptr<void> owner; bool is_pinned}`** + `operator bool`.
- **`using AllocChunkFn = function<optional<ChunkBuffer>(bytes, string* error_out)>`**.
- **`class ChunkedSlab`**: бюджет разбит на chunk'и по `chunk_bytes_` (ленивый pin-бэкинг). Публичное:
  - `k_default_pin_clamp_cooldown = 30s`;
  - ctor `(budget, chunk_bytes, alloc_chunk, align = 256, cooldown = default)`;
  - `ensure_backing_and_alloc_locked(lock, entry, total_bytes, evicted_out, protected_id, restorable)`;
  - `try_clear_pin_clamp_locked()`, `try_grow_backing_locked(lock, need_end)`, `clear_chunks_locked()`;
  - `slices_locked`, `slices_const_locked`, `copy_from_bytes_locked`, `copy_to_bytes_locked`;
  - `slab()`, `mutex()`, `pin_cv()`, `has_pin_in_flight_locked()`, `allocated_bytes_locked()`, `max_budget_bytes()`;
  - test-hooks: `allocated_bytes()`, `is_pin_clamped()`, `set_pin_clamp_cooldown()`.
  - private: `for_each_slice_locked`, `chunk_size_for`; поля `mu_`, `pin_cv_`, `slab_`, `initial_budget_bytes_`, `chunk_bytes_`, `chunks_`, `allocated_chunks_`, `allocated_bytes_`, `pin_in_flight_`, `pin_clamped_`, `pin_clamped_until_`, `pin_clamp_cooldown_`, `alloc_chunk_`.
- **`struct SlotFence`** — виртуальный интерфейс отложенной синхронизации: `record(id, stream, slab)`, `sync(id)`, `drain(id)`, `drain_stream(stream)`.
- **`class HostRam : public Store`** — хост-слой KV (chunked slab + spill-tier):
  - ctor `(budget, chunk_bytes, alloc_chunk, spill_tier = nullptr, align = 256, pin_clamp_cooldown = default, fence = nullptr)`; dtor;
  - весь Store-API: `kind`, `find_prefix`, `meta`, `park`, `restore`, `park_bytes`, `restore_bytes`, `park_chunked`, `restore_chunked`, `remove`, `clear`, `stats`, `list_entries`, `flush_to_disk`, `drain_evicted_ids`;
  - private: `struct HandleTarget {Location location; uint64_t inner_id; shared_ptr<const Meta> inner_meta; cached_meta}` — внешний id ↔ внутренний (host/disk); `record_slot_locked`, `sync_slot_locked`, `drain_slot_locked`, `drain_all_slots_locked`, `drain_stream_noexcept`, `host_handle_locked`, `disk_handle_locked`, `lookup_handle_locked`, `forget_host_slot_locked`, `forget_disk_slot_locked`, `evict_superseded_host_locked`, `alloc_with_spill_locked`, `drain_evicted_locked`; поля `chunks_`, `spill_tier_`, `fence_`, `evicted_ids_`, `next_handle_id_ = 1`, `handles_`, `host_handles_`, `disk_handles_`.

## src/tier/chunked_slab.cpp (906 строк)

Namespace-константы: `k_restore_subchunk_bytes = 16 MiB`; `k_max_pending_evicted_ids = 65536`; `push_evicted_id_bounded(out, id)` — при переполнении отбрасывает первую половину очереди. `struct SlotRollback` — RAII-освобождение слота при исключении.

### ChunkedSlab
- **ctor**: `chunk_bytes_ = budget == 0 ? 0 : min(budget, chunk_bytes > 0 ? chunk_bytes : budget)`; при budget > 0: `SEPPIA_CHECK` на ненулевой chunk и заданный колбэк; `chunks_.resize(ceil_div(budget, chunk_bytes_))`.
- **`chunk_size_for(idx)`** — `min(chunk_bytes_, initial_budget - idx*chunk_bytes_)` (последний chunk короче).
- **`try_clear_pin_clamp_locked()`** — если clamp активен и cooldown истёк: снять флаг, `slab_.restore_budget(initial)`.
- **`try_grow_backing_locked(lock, need_end)`**:
  1. `need_end <= allocated_bytes_` → true;
  2. снять pin-clamp; если всё ещё pinned → false;
  3. `target_chunks = min(chunks_.size(), ceil_div(need_end, chunk_bytes_))`; поднять флаг `pin_in_flight_` через RAII `PinFlightScope` (по деструктору: lock, `pin_in_flight_ = false`, `cv.notify_all()`);
  4. **разблокировать mutex** и аллоцировать новые chunk'и через `alloc_chunk_` (перехват `admission::Exhausted` → текст ошибки);
  5. снова lock; закоммитить успешные chunk'и (`allocated_chunks_`, `allocated_bytes_ += chunk_size_for(idx)`);
  6. при провале: `pin_clamped_ = true`, `pin_clamped_until_ = now + cooldown`, perf-заметка `tier_host_pin_clamped`, `slab_.shrink_budget(allocated_bytes_)` (SEPPIA_CHECK);
  7. вернуть `need_end <= allocated_bytes_`.
- **`clear_chunks_locked()`** — обнулить все chunk'и, счётчики, clamp-состояние; восстановить бюджет.
- **`ensure_backing_and_alloc_locked`** — цикл: wait на `!pin_in_flight_`; снять clamp; `plan_alloc_end_bytes` (nullopt → провал); еслиneed_end покрывается — `slab_.alloc(...)` (с проверкой `offset + aligned <= allocated_bytes_`); иначе если pin_clamped → nullopt; иначе `try_grow_backing_locked` и повтор.
- **`for_each_slice_locked`** — итерация по chunk'ам диапазона `[offset, offset+len)`: индекс chunk'а = `cursor / chunk_bytes_`, остаток = `cursor % chunk_bytes_`; проверка аллоцированности; `emit(ptr, take, is_pinned)`.
- `slices_locked` / `slices_const_locked` / `copy_from_bytes_locked` / `copy_to_bytes_locked` — тривиальные обёртки (memcpy по срезам).

### HostRam
- **ctor** — инициализация `chunks_`, `spill_tier_`, `fence_`. **dtor** — под lock: `drain_all_slots_locked()`.
- `record/sync/drain_slot_locked`, `drain_all_slots_locked`, `drain_stream_noexcept` — прокси к `fence_`.
- **`host_handle_locked(inner_id)` / `disk_handle_locked(inner_id)`** — ленивая выдача внешнего id: при отсутствии в маппинге `next_handle_id_++`, запись в `handles_` с `HandleTarget{location, inner_id}`.
- **`lookup_handle_locked(ext_id)`** — поиск `HandleTarget`.
- **`forget_host_slot_locked` / `forget_disk_slot_locked`** — удалить оба отображения; при `push_evicted` — `push_evicted_id_bounded(evicted_ids_, ext_id)`.
- **`evict_superseded_host_locked(keep_inner_id, committed_entry, host_protected)`** — по `list_mru()`: пропустить keep/protected/pinned; собрать superseded; для каждого — `drain_slot_locked` + `free` + forget.
- **`kind()`** — `host_and_disk` при наличии spill_tier, иначе `host_ram`.
- **`find_prefix`** — поиск в slab + в spill_tier; внешний id через handle-маппинг; победитель по `matched_tokens`.
- **`meta(id)`** — по handle: disk → `spill_tier_->meta`; host → `slab().meta`; кэширование `cached_meta` с подменой `id` на внешний (при смене внутреннего meta — пересоздать).
- **`park` / `restore`** — `throw runtime_error` (CUDA-пути реализованы в `CudaHostRam` из `host_ram.cpp`).
- **`park_bytes(entry, blob, protected_id)`**:
  1. lock; `host_protected`/`disk_protected` из lookup protected handle;
  2. `blob.size() > max_budget` → `spill_direct_to_disk()` (unlock → `spill->park_bytes` → lock → disk handle);
  3. `alloc_with_spill_locked(..., restorable = false)`; при неудаче — spill на диск;
  4. `SlotRollback` на слот; `copy_from_bytes_locked`; `commit_resident`; rollback.slot_id = 0;
  5. `evict_superseded_host_locked`; вернуть `host_handle_locked`.
- **`restore_bytes(id, out_blob)`** — lookup; disk → делегат; host: `slab().lookup` (только resident_l2), проверка размера (`invalid_argument` при несовпадении), `sync_slot_locked` (дождаться event'ов), `copy_to_bytes_locked`, `touch`.
- **`park_chunked(entry, total, write_chunk, stream, protected_id)`** — аналогично `park_bytes`, но данные пишутся колбэком по срезам: `SlabSlotScope` (RAII: при неудаче — drain stream + drain slot + free); `slices_locked`; для каждого среза `write_chunk(offset, bytes, ptr, is_pinned, stream)`; затем `record_slot_locked` + `commit_resident`.
- **`restore_chunked(id, total, read_chunk, stream, cancel, requires_host_visible_sync)`** — самый сложный метод:
  - early cancel-check; lookup;
  - **disk-ветка**: `spill_tier_->meta`; проверка размера; попытка promotion в host: если `total <= max_budget` — `alloc_with_spill_locked` + `SlabPin` + `RestoreRollback` (RAII: при неуспехе — unlock, drain stream, drain slot, pin.reset, free, notify); колбэк-копирование disk→host slice-by-slice (`memcpy`, валидация offset/size колбэка, cancel-проверки); затем обратный вызов `read_chunk` по host-срезам (`k_restore_subchunk_bytes = 16 MiB` на вызов); повторная проверка meta (гонка eviction); `record_slot_locked` + `commit_resident` + `host_handle_locked`; при неудаче promotion — прямой `spill->restore_chunked`;
  - **host-ветка**: `slab().lookup`; проверка размера; `SlabPin`; `sync_slot_locked`; `slices_locked`; unlock; `RestoreRollback` с pin; колбэк `read_chunk` по срезам; lock; `record_slot_locked` + `touch`; commit.
- **`remove(id)`** — disk: forget + `spill->remove`; host: wait на `pin_count == 0`, drain, free, forget.
- **`clear(mask)`** — L2: wait на отсутствие pin-in-flight и pinned-слотов; drain all; `slab().clear()` + forget; clear chunks. L3: `spill->clear(mask)` + forget всех disk-хендлов.
- **`stats()`** — `Usage{slots_used, used, budget}` из slab + `allocated_bytes` из chunks + disk-статистика.
- **`list_entries()`** — MRU-порядок host + disk; каждый meta с подменённым внешним id.
- **`flush_to_disk()`** — для каждого MRU-слота: sync, slices, `spill->park_chunks`; счётчик persisted.
- **`drain_evicted_ids(out)`** — disk-evicted → forget; затем слив `evicted_ids_`.
- **`alloc_with_spill_locked(lock, entry, total, host_protected, disk_protected, restorable)`** — ядро eviction:
  1. wait `!pin_in_flight`; снять clamp;
  2. `plan_alloc_end_bytes`; если не покрывается — `try_grow_backing_locked`; при неудаче повторный план (clamp) — иначе nullopt; `continue`;
  3. если есть spill_tier и нет gap без eviction:
     a. поиск superseded-жертвы (не protected, не pinned) → drain + free + forget → `continue`;
     b. `pick_lru_victim`: если victim superseded → free и `continue`; иначе — `SlabPin` victim, sync, slices, **unlock** → `spill->park_chunks(victim_entry, spans, disk_protected)` → relock (RAII `SpillRelockScope`: pin.reset + notify); при успехе — disk handle, drain, free, forget, perf-заметка `tier_lru_evict` → `continue`;
  4. `slab().alloc(entry, total, &evicted, host_protected, restorable)`; проверка границ; `drain_evicted_locked(evicted)`; вернуть.
- **`drain_evicted_locked(evicted)`** — для каждого: forget + drain slot; если не superseded — perf-заметка `tier_lru_evict`.

## src/tier/host_ram.cpp (136 строк)

CUDA-обвязка host-слоя.

- **`make_cuda_chunk_allocator()`** — лямбда-аллокатор chunk'ей: `cuda::PinnedHost::unpinned(bytes)` (pageable-хост, не pin); при `admission::Exhausted` — пишет в `error_out` и возвращает nullopt. Возвращает `ChunkBuffer{data, bytes, holder, false}` (is_pinned = false).
- **`class CudaSlotFence : public SlotFence`** — учёт CUDA-событий на слоты:
  - `record(id, stream, slab)`: удалить выполненные события (`cudaEventQuery == cudaSuccess`; при иной ошибке — `cudaGetLastError`); создать `Event::create(cudaEventDisableTiming)`, `record(stream)`, push; при росте карты свыше `max(slots_used, 0) + 16` — вычистить события слотов, которых уже нет в slab (`cuda::drain_teardown`);
  - `sync(id)`: `cuda::sync_download` по всем событиям слота, затем clear;
  - `drain(id)`: `id == 0` — все; иначе — по слоту (`cuda::drain_teardown`);
  - `drain_stream(stream)`: `cuda::drain_teardown(stream)`;
  - поле `unordered_map<uint64_t, vector<Event>> events_`.
- **`class CudaHostRam final : private CudaSlotFence, public HostRam`**:
  - ctor: `HostRam(budget, pick_host_chunk_bytes(budget, os::page_size_bytes()), make_cuda_chunk_allocator(), spill_tier, 256, k_default_pin_clamp_cooldown, this)`;
  - `park(entry, src, stream, protected_id)` — `validate_spans`; `park_chunked` с колбэком: `StreamDrain drain(s)`; `copy_spans_slice<true>(host_dst, offset, chunk, src, s)`; если хост не pinned — `cuda::sync_download(s)`; `drain.disarm()`;
  - `restore(id, dst, stream)` — `validate_spans`; `restore_chunked` с колбэком: `copy_spans_slice<false>`; если не pinned — `cuda::sync_setup(s)`; disarm.
- **`open_host(budget_bytes, spill_tier)`** — `make_unique<CudaHostRam>(...)`.

## src/tier/make.cpp (369 строк)

Фабрика tier-стека. Namespace-константа: `k_disk_stage_min_bytes = 4 MiB`.

- **`try_pin_stage_ring(total_bytes, platform_pin_budget_bytes)`** — попытка создать pinned staging-кольцо для disk-пути: `probe_host_budget` (те же аргументы, что в budget.h); `floor = min(total, 4 MiB)`; `want = pick_host_stage_bytes(total, avail)`; при нуле — floor; цикл: если `want >= 8 MiB && total > want/2` — пробуем `PinnedRing::create(2, half)` и `create(1, half)`; иначе `create(1, want)`; при неудаче — `want = max(want/2, floor)` до floor.
- **`template<bool k_d2h> copy_spans_staged(host, spans, ring, stream)`** — копирование через pinned-кольцо: `pending[2]` (dst-указатель, байты, armed); `xfer_1d` — `ring.acquire()`, при D2H если слот был armed — докопировать предыдущее (`memcpy` из slot data), затем `copy_d2h_bytes_and_commit`/`copy_h2d_bytes_and_commit`; `xfer_2d` — аналогично 2D-вариант; стратегия по спану: contiguous (rows==1 или stride==row) → 1D-чанками по `cap`; иначе если `row_bytes <= cap` → 2D-чанками (`rows_per_chunk = cap / row_bytes`); иначе — построчно 1D; в конце — flush всех слотов (D2H: `wait_slot_read` + memcpy; H2D: `wait_slot_read`).
- **`class CudaDisk final : public Store`** — обёртка над `disk::Store` с GPU-путями:
  - `kind/find_prefix/meta` — делегаты;
  - **`park`**: `validate_spans`; пусто → `inner_->park_bytes`; иначе `cuda::try_pin(total)` — если pin удался: `StreamDrain` + `copy_spans<true>` + `sync_download` + disarm → `park_bytes`; иначе — pageable-вектор + попытка stage-кольца (`copy_spans_staged<true>`), либо perf-заметка `tier_disk_pageable_d2h` + pageable-копия;
  - **`restore`**: валидация; meta; проверка размера (`invalid_argument` при несовпадении); `restore_bytes_toctou_safe` (перехват `invalid_argument` → false); pin-путь: буфер из pin → restore → `copy_spans<false>` → `sync_setup` → disarm; pageable-путь: вектор → restore → stage-кольцо или perf-заметка `tier_disk_pageable_h2d`;
  - `park_bytes/park_chunks/restore_bytes/restore_chunked/remove/clear/stats/list_entries/flush_to_disk/drain_evicted_ids` — делегаты;
  - **`park_chunked`**: проверка бюджета (`total > disk_stats->budget_bytes` → nullopt); `blob.resize(total)`; единый `write_chunk(0, total, ...)` + `sync_download`; затем `park_bytes`.
- **`detail::AutoHostBudgetInput live_host_budget_input(full_snapshot, planned, platform_pin)`** — сбор входных данных из `os::host_mem_info()`, `PinnedHost::total_pinned_bytes()`, `os::host_pin_limit_bytes()` и т.д.
- **`std::unique_ptr<Store> make(Settings, Fingerprint, full_snapshot_bytes)`**:
  1. `disk_budget = settings.disk_budget_bytes.value_or(k_default_disk_budget_bytes)`; `has_disk = disk_dir задан && бюджет > 0`;
  2. `host_mode == disabled && !has_disk` → nullptr;
  3. `make_disk_tier()` — лямбда: `CudaDisk(disk::open(dir, budget, fingerprint), platform_pin_budget)`;
  4. `host_mode == fixed_bytes`: бюджет 0 → только disk; иначе `safe_cap = plan_auto_host_budget(live_host_budget_input(...))`; `safe_cap == 0` → `runtime_error` с подсказкой ( понизить `--kv-host-budget` / raise `SEPPIA_HOST_PIN_LIMIT_MB` / `off`); `safe_cap < budget` → warn + perf-заметка `tier_host_budget_clamped`; `open_host(safe_cap, disk)`;
  5. иной режим (не auto_size) → только disk;
  6. `auto_size`: `initial_budget = plan_auto_host_budget(...)`; 0 → info «auto host KV parking disabled» + perf `tier_host_disabled` + disk-only; иначе `open_host(initial, disk)`.

## src/tier/disk.cpp (1663 строк)

Реализация `DiskStore` — L3-хранилище KV-префиксов на диске. Namespace `seppia::tier::disk`.

### Константы и формат файла
- `k_magic = {'S','P','K','V'}` (4 байта); `k_version = 5`; `k_header_bytes = 128`; `k_header_meta_bytes = 112`; `k_image_digest_bytes = 40` (start_token u32 + token_count u32 + 4×u64 sha256-фрагментов); `k_warm_prefix_suffix = ".warm.kv"`; лимиты: `k_max_tokens = 2^22`, `k_max_drafter_context_tokens = 2^20`, `k_max_runtime_metadata = 2^20`, `k_max_image_digests = 2^16`; `k_direct_io_min_bytes = 64 KiB`; `k_direct_io_chunk_bytes = 4 MiB`; `k_restore_chunk_bytes = 16 MiB`; `k_max_pending_evicted_ids = 65536`.
- Имя файла: `<hex64(fingerprint_digest)>_<hex64(hash_entry_key)>.kv` (или `.warm.kv`).
- **`FileHeader`**: fingerprint (4×u64 hash + kv_format/layout_version/kv_page_tokens/recurrent_state_dtype u32), token_count, drafter_context_count, runtime_metadata_count, image_digest_count, payload_bytes, last_used_tick, tenant_ns, meta_checksum, payload_checksum.
- `encode_header`/`decode_header` — LE-сериализация в 128 байт (write_le/read_le — побайтовый сдвиг); decode валидирует magic, версию, диапазоны enum'ов.
- `hash_meta_checksum(header, body)` — `math::Checksum64` по первым 112 байт заголовка + тело меты.
- `fingerprint_digest(fp)` — `hash_combine` от seed `0x9e3779b97f4a7c15` по всем полям fingerprint.
- `hash_entry_key(tokens, tenant_ns, images)` — `fnv1a64` по токенам + combine размера, tenant (если ≠ 0), image-дайджестов (start, count, 4 слова).
- `encode_image_digest`/`decode_image_digest` — 40-байтовый формат.

### Запись
- **`serialize_meta_prefix(header, entry)`** — заголовок (128 B) + tokens + drafter_context + runtime_metadata + image_digests; в смещение 112 вписан `meta_checksum`.
- **`write_direct_file(tmp_path, meta_prefix, chunks, payload_bytes)`** — O_DIRECT-путь: `prealloc = align_up(total, DirectWriter::k_align_bytes)`; буфер `min(prealloc, 4 MiB)` через `os::alloc_host`; цикл по `pos`: fault-точки `disk_enospc` / `disk_torn_write`; сборка буфера из meta_prefix + chunks; выравнивание хвоста нулями; `writer.write_at` + `flush_range`; в конце `truncate_and_close(total)`. Возврат `WriteStatus`.
- **`write_buffered_file`** — `fopen`-путь: `open_temp_file_exclusive`; `write_span` с fault-точками и `errno`-диагностикой (ENOSPC/EDQUOT → `enospc`); torn-write — записать половину и пометить `budget_exceeded`; `fflush` + `os::sync_file` + `fclose`.
- `enum class WriteStatus : uint8_t { ok, io_error, budget_exceeded, enospc, unsupported_direct }`.
- **`class DiskWrite`** — двухфазная запись: `stage(header, entry, chunks, payload)`: fault `disk_eio`; выбор пути — direct, если `total >= 64 KiB && direct_io_supported_` (атомик); `os::IoError`-классификация (enospc / unsupported_direct → атомик off / io_error); при любой ошибке — `cleanup_temp()` + perf-заметки (`tier_disk_enospc`, `tier_disk_io_error`); fallback — buffered. `commit()` — `os::atomic_replace(tmp, target)`; `discard()`; `cleanup_temp()` — remove tmp если не committed.

### Чтение
- **`read_payload_direct(path, offset, out)`** — `open_direct_readonly`; проверка границ; не-direct → `pread_all`; direct: выравнивание `[aligned_start, aligned_end)`, буфер ≤ 4 MiB, цикл `pread_direct` с пропуском префикса (`skip`), memcpy в out.
- **`read_payload(path, offset, out)`** — если `out >= 64 KiB` — попытка direct; иначе и при ошибке — `open_readonly` + `pread_all`.

### DiskStore
Поля: `mu_`, `dir_`, `budget_bytes_`, `fingerprint_`, `live_used_bytes_`, `tombstone_bytes_`, `next_id_ = 1`, `clock_`, `atomic<bool> direct_io_supported_{true}`, `slots_`, `tombstones_`, `evicted_ids_`.

Внутренние структуры:
- `Slot {id, file_path, payload_offset_bytes, payload_checksum, last_used_tick, meta, state = resident_l3, in_flight_reads}`;
- `Tombstone {id, file_path, payload_bytes, in_flight_reads, accounted}` — «карантин» удалённого, но ещё открытого файла;
- `LoadedEntry {file_path, payload_offset_bytes, payload_checksum, payload_bytes, header_tick, mtime_ticks, entry}`;
- `PeerFile {file_path, payload_bytes, mtime_ticks, warmed_prefix}` — чужой `.kv`-файл (другой fingerprint);
- `AdmissionPlan {victim_ids, peer_victims, replaced_live_bytes, replaced_tombstone_bytes, evicted_lru}`.

Методы:
- **ctor** — непустой dir; `os::create_dir_private`; `scan_existing()`.
- **`kind()`** — `Kind::disk`.
- **`find_prefix`** — `find_longest_prefix(slots_, ..., Location::disk, allow_equal = true, ...)`.
- **`meta(id)`** — только `resident_l3`.
- **`park` / `restore`** — `throw runtime_error` (CUDA-путь через `CudaDisk`).
- **`park_bytes`** — делегат в `park_chunks` (один span).
- **`park_chunked`** — бюджет-проверка; единый буфер; `write_chunk(0, total, ...)`; `park_bytes`.
- **`park_chunks(entry, chunks, protected_id)`** — ядро записи:
  1. checksum по всем чанкам (`math::Checksum64`); переполнение размера → nullopt;
  2. lock + `DirLock::lock_exclusive(dir_)`; `sweep_tombstones_locked()`;
  3. `payload > budget` → nullopt; `remaining = budget - payload`;
  4. `target = entry_path(...)`; если target — директория → nullopt;
  5. обход слотов: protected-слот с тем же ключом → вернуть его id (дедупликация); слот с `file_path == target` → nullopt (конфликт); pinned/warmed-слоты учитываются в `pinned_bytes`;
  6. `collect_peer_files_locked(target)` — чужие файлы;
  7. `pinned_bytes > remaining` → nullopt;
  8. `plan_admission_locked(...)` — план вытеснения;
  9. заголовок + `DiskWrite::stage`; при ошибке — discard + `sweep_orphan_temps_locked` + nullopt;
  10. `commit_victims_locked(plan)` — фактическое удаление жертв;
  11. повторная арифметика бюджета: `kept_live + kept_tomb + unfreed_peer + payload > budget` → discard + nullopt;
  12. `writer.commit()` (atomic rename); очистка tombstones по target;
  13. замена/добавление слота (старый id → `push_evicted_id_locked`); `live_used_bytes_` пересчёт; `++next_id_`; вернуть id.
- **`restore_bytes(id, out_blob)`** — поиск слота (resident_l3); проверка размера; `read_and_verify` (чтение + checksum64); при провале — `probe_file`: ok → обновить метаданные слота и повторить чтение (при совпадении размера — touch mtime и успех; иначе poison + erase); corrupt/unreadable → poison; иначе — eviction-слот; успех → `last_used_tick = ++clock_` + touch mtime.
- **`restore_chunked(id, total, read_chunk, stream, cancel, ...)`**:
  1. cancel-check; под lock: найти слот, инкрементировать `in_flight_reads`, сохранить meta/path/offset/checksum; `ReadPin` RAII (`end_read_locked` при разрушении);
  2. чтение: `dynamic_stage_bytes = pick_host_stage_bytes(total, effective_avail_ram)`; `chunk_cap = dynamic > 0 ? dynamic : min(total, 16 MiB)`; малый путь — один `pread_all` в полный буфер; большой — два прохода: (а) чтение всех chunk'ов с проверочным checksum, (б) повторное чтение + `read_chunk` колбэк (cancel-проверки на каждом chunk);
  3. под lock заново: слот мог исчезнуть (tombstone — допустимый путь возврата); `it->meta != source` — гонка (замена) → false; checksum-провал → poison + erase;
  4. `DirLock` + `probe_file` текущего файла: бюджет-проверка; расхождение метаданных → синхронизация слота и false;
  5. успех: tick + mtime; вернуть `!cancel`.
- **`remove(id)`** — lock + DirLock + sweep tombstones; `erase_at_locked`.
- **`clear(mask)`** — если нет `l3_disk` — выход; удалить все слоты.
- **`stats()`** — `Usage{live_slots, live_used + tombstone_bytes, budget}`.
- **`list_entries()`** — MRU-сортировка по `last_used_tick`.
- **`flush_to_disk()`** — число live-слотов (диск уже персистентен).
- **`drain_evicted_ids`** — слив очереди.

### Приватные методы DiskStore
- **`entry_path(tokens, tenant_ns, images, warmed_prefix)`** — `dir / (hex(fingerprint_digest) + "_" + hex(hash_entry_key) + suffix)`.
- **`sort_peer_files`** — не-warmed раньше warmed; затем по mtime; затем по пути.
- **`should_evict_peer_locked(best_own, peer)`** — если своих жертв нет — true; иначе: warmed-флаг решает; затем сравнение mtime (`peer.mtime <= own.mtime`).
- **`collect_peer_files_locked(exclude)`** — обход каталога: regular-файлы, `.kv`-расширение, не `.kv.tmp.`, не принадлежит слотам/tombstones; `probe_file` → foreign/ok → PeerFile.
- **`plan_admission_locked(entry, target, remaining, protected_id, peers)`**:
  1. `planned[]` — отмеченные жертвы; посчитать peer-байты;
  2. `mark(idx)` — пометить (пропуск, если target — директория);
  3. superseded-слоты (не protected, не warmed, `is_superseded_by`) → mark;
  4. `total_live_bytes = (live - replaced_live) + (tomb - replaced_tomb) + peer_bytes - freed`;
  5. цикл: пока `total > remaining`: `pick_lru_victim_locked` + выбор между своей жертвой и peer (`should_evict_peer_locked`); при исчерпании обоих → nullopt;
  6. вернуть план.
- **`commit_victims_locked(plan)`** — удалить victim-слоты; удалить peer-файлы (fault `disk_eacces_unlink` → uncompensated); perf-заметка `tier_disk_lru_evict`; вернуть `unfreed_peer_bytes`.
- **`pick_lru_victim_locked(allow_warmed, protected_path, protected_id, skip)`** — приоритет `pair<warmed_prefix, last_used_tick>` (warmed — последняя линия защиты); пропуск protected/planned/warmed-при-запрете.
- **`push_evicted_id_locked(id)`** —bounded-очередь (при переполнении — отбросить первую половину).
- **`sweep_tombstones_locked()`** — удалить tombstone-файлы без in-flight reads (fault `disk_eacces_unlink` → пропуск); вычесть из `tombstone_bytes_`.
- **`end_read_locked(slot_id)`** — декремент `in_flight_reads`; при нуле — удалить tombstone (файл + бюджет).
- **`erase_at_locked(idx)`** — удалить слот: вычесть из live; push evicted; если `in_flight_reads > 0` — tombstone с `accounted = false`; иначе unlink (fault-точка); при неудаче unlink — tombstone `accounted = true` + бюджет + perf `tier_tombstone_quarantined`.
- **`sweep_orphan_temps_locked()`** — удалить `.kv.tmp.*` файлы.
- **`evict_lru_locked(allow_warmed, protected_path, protected_id)`** — pick + erase + perf-заметка.
- **`probe_file(p)`** — полная диагностика файла:
  - `ProbeStatus {ok, foreign, corrupt, unreadable, unrelated}`; `FileProbe {status, entry, foreign_payload_bytes, foreign_mtime_ticks, foreign_warmed_prefix}`;
  - размер < 128: seppia-имя → corrupt; есть magic → corrupt; иначе unrelated;
  - чтение заголовка; magic-проверка (без magic и без seppia-имени → unrelated);
  - decode_header; лимиты счётчиков; `payload_offset` ≤ размер и `payload_bytes == file_size - offset`;
  - чужой fingerprint: seppia-имя должно начинаться с своего префикса → иначе corrupt; иначе `foreign` (payload + mtime + warmed-флаг из суффикса);
  - проверка `meta_checksum`; десериализация Entry (tokens/drafter/runtime/images); warmed-флаг из суффикса имени;
  - контроль: пересчитать `entry_path` — имя файла должно совпадать (иначе corrupt);
  - успех: `LoadedEntry` с mtime.
- **`remove_duplicates(found)`** — для пар (warmed, non-warmed) с одинаковым non-warmed именем и равными entry — удалить non-warmed (warmed приоритетнее).
- **`scan_existing()`** — startup-скан каталога под `DirLock`:
  1. обход: `.kv.tmp.*` → удалить (swept); не `.kv` → пропуск; `probe_file`: ok → found; foreign → peer-список; corrupt → удалить;
  2. `remove_duplicates`; сортировка found (mtime, header_tick, путь); сортировка peers;
  3. загрузка слотов: id/tick, Meta, live_used;
  4. бюджет-цикл: пока `live + tomb + peer > budget`: выбор между своей LRU-жертвой и peer (по `should_evict_peer_locked`); удаление; perf-заметки;
  5. итоговый лог «kv-disk startup sweep reclaimed N stale/over-budget .kv artifact(s)».

### Свободная функция
- `std::unique_ptr<Store> open(dir, budget_bytes, fingerprint)` — `make_unique<DiskStore>`.

---

---

# src/weights/ — загрузка и репак весов модели

## src/weights/repack.h (37 строк)

`seppia::weights` — репак MoE-квантов под ядра:

- **`struct MoeS8tcJob`** — `{void* data; int experts, rows, cols; QuantFormat format = QuantFormat::iq4_xs}` — описание одного MoE-тензора для пакетного репака.
- `void repack_moe_s8tc_inplace(void* data, int experts, int rows, int cols, QuantFormat format)` — инвентарный репак «s8tc»-раскладки (sign-8 + trellis-codebook) под column-major GEMM.
- `void repack_moe_s8tc_batch(span<const MoeS8tcJob>)` — пакетный вариант (несколько экспертов/слоёв за один проход).
- `void repack_mxfp4_even_odd_to_split_half(const uint8_t* raw_u8, const uint8_t* scale_e8m0, void* dst_blocks, int rows, int cols)` — преобразование MXFP4 «even/odd»-упаковки (HF-стиль) в split-half-блоки GGML.
- `void repack_mxfp4_hf_to_ggml(span<const uint8_t> hf_codes, span<const uint8_t> hf_scales, span<uint8_t> ggml_blocks, int rows, int cols)` — тот же префикс для HF-раскладки кодов/скейлов.
- `void repack_mxfp4_row_to_col_g32(const uint8_t* src_row_major, uint8_t* dst_col_g32, int hidden, int inter)` — row-major → column-major с группой 32 (для GEMM-ядер MXFP4).
- `void repack_mxfp4_even_odd_to_col_g32(const uint8_t* raw_u8, const uint8_t* raw_sc, uint8_t* dst_col_g32, int hidden, int inter)` — even/odd → col-g32 за один шаг.
- `void repack_mxfp4_experts_col_g32_inplace(uint8_t* base, int experts, int hidden, int inter, int threads = 1)` — инвентарный col-g32-репак всех экспертов MoE (многопоточный).

## src/weights/exl3.h (38 строк)

EXL3-кванты (trellis/quantized codebook-формат exllamav3):

- `constexpr bool is_supported_exl3_bits(int bits)` — поддерживаемые: 2, 3, 4, 6, 8 бит.
- `constexpr size_t exl3_trellis_bytes(rows, cols, bits)` — 0 при невалидных размерностях (некратность 128) или неподдерживаемых битах; иначе `kt × nt × bits × 16 × sizeof(int16_t)`, где `kt = cols/16`, `nt = rows/16` (tile-сетка 16×16).
- `bool has_exl3_module(const checkpoint::Bundle&, string_view stem)` — наличие EXL3-модуля в bundle.
- `Exl3Codebook probe_exl3_codebook(const checkpoint::Bundle&, string_view stem)` — чтение codebook-тензоров.
- `Dense exl3_dense_layout(const checkpoint::Bundle&, string_view stem, int rows, int cols)` — описание dense-раскладки (scale/qweight-тензоры).
- `int parse_exl3_trellis_bits(const checkpoint::TensorInfo& tr, int rows, int cols, string_view tag)` — извлечение числа бит из trellis-тензора (с проверкой размерностей).
- `void check_exl3_vec(const checkpoint::TensorInfo& t, int expect_len, string_view tag)` — проверка векторного тензора (scale и т.п.) на ожидаемую длину.

## src/weights/edit.h (44 строки)

Активационные правки (ablation/steering) — `seppia::weights::edit`:

- `k_no_offset = SIZE_MAX` — маркер «нет смещения».
- **`struct VisitOffsets`** — смещения и параметры для одного visit-слоя: `ablation_dir_off`, `ablation_detector_off`, `ablation_params_off`, `steer_vec_off`, `steer_alpha`, `ablation` (AblationKind). Методы: `has_ablation()` (kind != none), `has_steer()` (есть вектор и alpha != 0), `is_active()`.
- **`struct ParsedPlan`** — `{Kind kind; uint64_t hash; int hidden; vector<VisitOffsets> attn, mlp; vector<byte> blob}` — разобранный план правок.
- `ParsedPlan parse(const Settings&, const ModelConfig&)` — парсинг файла правок (формат — seppia/edit.h публичного API).
- `#if SEPPIA_HAS_CUDA: Plan upload(const ParsedPlan&, Stream, const ModelConfig&)` — загрузка плана на устройство (реализация в `edit_upload.cpp`).

## src/weights/exl3_upload.h (45 строк)

- **`struct Exl3ExpertSlabRequest`** — `{prefix, gate_name, up_name, down_name, num_experts, inter, hidden, vector<PinnedHost>* host_pinned}` — запрос на загрузку slab-экспертов EXL3 MoE.
- `void verify_exl3_mcg_scalar(const checkpoint::TensorInfo& mcg_ti, cuda::Uploader&, string_view stem)` — проверка MCG-скаляра (константа квантования).
- `Dense upload_exl3_dense(bundle, uploader, cuda::Heap&, Stream, stem, rows, cols, DeviceBuffer* stage = nullptr, size_t* gpu_bytes_out = nullptr)` — загрузка dense-весов EXL3 в VMM-heap (вариант с `Bump& dst_bump` — для bump-аллокатора).
- `Expert upload_exl3_expert_slab(bundle, uploader, Heap&, Stream, Exl3ExpertSlabRequest, stage, gpu_bytes_out)` — загрузка slab-раскладки экспертов.

## src/weights/host_table_uva.h (45 строк)

- **`class HostTableUvaSlices`** — RAII-обёртка над `cuda::SlicedPinnedHost` для UVA-доступа к host-таблице весов:
  - `static optional<HostTableUvaSlices> try_create(HostTable&, max_slice_bytes = k_default_uva_slice_bytes, headroom_bytes = 0, string* error_out, const char* perf_key = "host_pin_pageable")` — попытка создать слайс-пиннинг (при неудаче — nullopt, вызывающий решает fallback);
  - `active()`, `view()` (HostTableUvaView), `plan()` (UvaSlicePlan), `slice_count()`, `total_bytes()`, `reset()`;
  - move-only; поля `pinned_`, `view_`, `plan_`.

## src/weights/io/pack_v3.h (84 строки)

`seppia::weights::pack` — собственный упакованный формат (seppia pack v3, совместим с basalt):

- Константы: `k_header_bytes = 64 KiB`; `k_section_align_bytes = 2 MiB`; `k_version_v3 = 3`, `k_version_v2 = 2`; `k_max_parts = 99`; `k_max_sections = 511`; `Sha256Digest = array<uint8_t, 32>`.
- `enum class Magic : uint8_t { seppia_mf = 0, basalt_mf = 1 }`.
- **`struct Section`** — `{name, offset, bytes, sha256, part (0-based), const MappedFile* mapped, const byte* data}` — метаданные секции в pack-файле.
- **`class Sha256`** —own реализация SHA-256: `update(data, bytes)`, `finalize()`, `static hash(data, bytes)`; private `compress_block(const uint8[64])`, состояние: `state_[8]`, `buf_[64]`, `total_bytes_`, `buf_len_`.
- `bool is_pack_file(path)` — проверка сигнатуры файла.
- **`class File`** — открытый pack:
  - ctor `File(part1_path)` (copy forbidden, move allowed);
  - `magic()`, `version()`, `pack_id()` (SHA-256 идентификатор), `part_count()`, `part_file(part_0based)`;
  - `sections()`, `find_section(name)` (через `StringMap<size_t> section_index_`), `require_section(name)` (throw при отсутствии);
  - `verify_section(name)` / `verify_all()` — пересчёт SHA-256 секций и сверка;
  - поля: `magic_`, `version_`, `pack_id_`, `vector<unique_ptr<MappedFile>> parts_`, `vector<Section> sections_`, `section_index_`.

## src/weights/io/safetensors.h (119 строк)

`seppia::weights::safetensors` — чтение/запись safetensors:

- `optional<Storage> parse_dtype(string_view)` / `string_view dtype_name_of(Storage)` — маппинг имён dtype («F32», «BF16», «F16», «Q8_0» и т.п.) ↔ `weights::Storage`.
- **`struct TensorInfo`** — `{name, dtype_name, optional<Storage>, vector<int64_t> shape, const byte* data, uint64_t file_offset, size_t bytes}`; методы `numel()` (произведение shape), `require_storage()` (throw при неизвестном dtype).
- **`class File`** — один safetensors-файл (mmap):
  - ctor `File(path)`; `path()`, `mapped_file()`, `file_size()`, `data_offset()`, `metadata()` (StringMap<string>), `tensors()`, `names()`;
  - `find(name)` / `require(name)` / `contains(name)`;
  - `read_bytes(name, dst, dst_bytes)` / `read_bytes(name)` (вектор байт) / `read_f32(name)`;
  - поля: `mapped_`, `data_offset_`, `metadata_`, `tensors_`, `index_`.
- **`struct Entry`** — `{const File* file; const TensorInfo* tensor}` + `operator bool/->/*`.
- `vector<path> source_paths(path)` — все shard-файлы по имени (мультиточечный формат).
- **`class Bundle`** — набор safetensors-шардов: ctor `Bundle(path)`; `path()`, `files()`, `size()`, `names()`, `find/require/contains` (Entry), `read_bytes`/`read_f32`; поля `files_`, `index_` (StringMap<Entry>).
- **`struct WriteTensor`** — `{name, Storage storage = f32, vector<int64_t> shape, span<const byte> data}`.
- `void write_file(path, span<const WriteTensor>, metadata = {})` — запись safetensors.

## src/weights/io/gguf.h (153 строки)

`seppia::weights::gguf` — чтение GGUF:

- Константы: `k_version_v3 = 3`; `k_default_alignment_bytes = 32`.
- **`enum class ValueType : uint32_t`** — GGUF-типы: uint8..float64, bool, string, array (коды 0–12).
- **`struct Array`** — `{ValueType elem_type; variant<векторы всех типов, вложенный Array> data}` + `size()`.
- **`struct Value`** — `{ValueType type; variant<скаляр/строка/Array> data}`.
- `optional<Storage> storage_from_ggml_type(uint32_t)` — маппинг GGML-типа к рантайм-хранилищу.
- **`struct TensorInfo`** — `{name, Storage, uint32_t ggml_type, vector<int64_t> ne, const byte* data, uint64_t rel_offset, file_offset, size_t bytes}` + `numel()`.
- **`class File`**:
  - ctor `File(path)`; `static File open_slice(backing_mapped, base_offset, slice_bytes)` — слайс внешнего mmap (для sidecar-файлов внутри pack);
  - `mapped_file()` (внешний или собственный), `path()`, `file_size()` (= slice_bytes), `slice_base_offset()`, `version()`, `alignment()`, `data_offset()`;
  - KV-доступ: `kv()`, `find_kv(key)`, типизированные `kv_string/kv_u64/kv_i64/kv_f64/kv_bool/kv_array/kv_string_array/kv_i32_array`;
  - тензоры: `tensors()`, `names()`, `find/require/contains`, `read_bytes(name, dst, bytes)`, `read_bytes(name)`, `read_f32(name)`;
  - private: `parse_header_and_tensors()`; поля `owned_mapped_`, `external_mapped_`, `base_offset_`, `slice_bytes_`, `version_`, `alignment_`, `data_offset_`, `kv_` (StringMap<Value>), `tensors_`, `index_`.

## src/weights/io/checkpoint.h (179 строк)

`seppia::weights::checkpoint` — единая точка доступа к чекпойнтам (safetensors / GGUF / pack):

- Детект файлов: `is_gguf_file(path)`; `is_mmproj_gguf(lower_name)` (мультимодальный проект); `is_mtp_sidecar_gguf` (MTP-сайдкар); `is_sidecar_gguf`; `is_sidecar_drafter_entry(lower, is_file)`; `is_checkpoint_file(path)`; `sidecar_quant_rank(path)` — ранг кванта сайдкара; `resolve_model_path` / `try_resolve_model_path` — разрешение пути модели (GGUF-файл или директория).
- **`struct SidecarSearchDirs`** — `{primary_dir, parent_dir, model_file}`; `sidecar_search_dirs(model_path)`.
- `vector<path> probe_sidecar_ggufs(model_path, matcher, search_parent = true)` — поиск sidecar-GGUF поmatcher-функции.
- **`struct GgufMeta`** — `{path, unique_ptr<pack::File> pack, unique_ptr<gguf::File> gguf}` + `operator*/->` (move-only).
- **`struct JsonMeta`** — `{path, text}`; `using Meta = variant<GgufMeta, JsonMeta>`.
- `k_default_meta_files = {"config.json"}`; `open_gguf_meta(resolved)`; `try_read_meta(path, meta_files)`; `read_meta(path, meta_files)`; `read_optional_meta_text(resolved, filename)`; `find_meta_file(resolved, filename)`.
- **`struct FingerprintSources`** — `{vector<path> files, vector<array<uint8_t,32>> pack_ids}`; `collect_fingerprint_sources(model_path, allow_partial_trailing)` — источники для fingerprint модели (sha256 pack-идентификаторов).
- **`struct TensorInfo`** — `{name, Storage storage = bf16, Container source_container = safetensors, shape, data, file_offset, bytes, file_path, const MappedFile* mapped, bool external}` + `numel()`.
- **`struct BundleOptions { bool allow_override = false; }`**.
- **`class Bundle`** — главный класс загрузки:
  - ctors: пустой; `Bundle(path)`; `Bundle(path, extra_path)`; `Bundle(path, extra_paths, options)`; move-only;
  - `container()`, `path()`, `size()`, `tensors()`, `names()`, `find/require/contains`, `read_bytes`/`read_f32`;
  - `gguf()` (первый GGUF-файл), `gguf_of(tensor_name)` (какой файл владеет тензором), `gguf_files()`, `safetensors()`, `pack()`, `verify_all_packs()`, `pack_ids()`;
  - private: `add_source(path, is_primary, external, allow_override, allow_partial_trailing)`; `register_gguf(gf, external, allow_override, source_seen)`; `register_safetensors(sb, external, allow_override)`; поля `path_`, `container_`, `packs_`, `safetensors_bundles_`, `gguf_files_`, `tensors_`, `tensor_gguf_owner_`, `index_`.

## src/weights/edit_upload.cpp (63 строк)

Загрузка edit-плана на устройство (`#if SEPPIA_HAS_CUDA`):

- `resolve_ptr(base, offset)` — `k_no_offset` → nullptr; иначе `reinterpret_cast<const float*>(base + offset)`.
- **`Plan upload(parsed, stream, config)`**:
  1. `kind == none || blob.empty()` → пустой план;
  2. `SEPPIA_CHECK`: `visits = config.effective_visits() > 0`, `parsed.hidden == config.hidden`, размеры `attn`/`mlp` == visits;
  3. аллокация `cuda::DeviceBuffer(blob.size())` + `copy_from_host_async` + `cuda::sync_setup(stream)`;владение через `unique_ptr<void, deleter>` (деаллокатор `delete static_cast<DeviceBuffer*>`);
  4. `populate`: для каждого visit — разрешение четырёх ptr-ов (`ablation_dir`, `ablation_detector`, `ablation_params`, `steer_vec`) по смещениям из blob + `steer_alpha` + `ablation`;
  5. заполнение `plan.kind/hash`, `device_owner = move(owner)`; возврат.

## src/weights/host_table_uva.cpp (76 строк)

- **`optional<HostTableUvaSlices> HostTableUvaSlices::try_create(table, max_slice_bytes, headroom_bytes, error_out, perf_key)`**:
  1. проверка таблицы: `loaded()`, `total_rows() > 0`, `row_bytes() > 0` — иначе ошибка «table is not loaded»;
  2. `plan = plan_uva_slices(total_rows, row_bytes, eff_slice_bytes)`; цикл: если план невалиден — удвоить `eff_slice_bytes` (с защитой от переполнения, потолок — total_bytes) и перепланировать;
  3. `cuda::try_pin_sliced(plan.total_bytes, plan.slice_bytes[0], headroom, error_out, perf_key)` — sliced pinned-аллокация; проверка `slice_count()`;
  4. заполнение: `dst_ptrs[]` (host-указатели срезов), `slice_rows[]`, `ext_slices[]` (`HostTable::ExternalSlice{data, rows}`), `view.slice_ptrs[]` (device-указатели через `pinned->slice_device_ptr(s)`; nullptr → ошибка);
  5. `table.copy_all_shards_to_slices(dst_ptrs, slice_rows)` — копирование шардов в пинованные срезы;
  6. `table.adopt_external_slices(ext_slices)` — таблица переходит на внешние (пинованные) буферы;
  7. возврат `HostTableUvaSlices{pinned, view, plan}`.

## src/weights/exl3.cpp (77 строк)

Реализация EXL3-детекции (см. `exl3.h`):

- **`has_exl3_module(bundle, stem)`** — presence трёх тензоров: `<stem>.trellis`, `<stem>.suh`, `<stem>.svh`.
- **`probe_exl3_codebook(bundle, stem)`** — `<stem>.mcg` → `Exl3Codebook::mcg`; `<stem>.mul1` → `mul1`; иначе `inst3`.
- **`parse_exl3_trellis_bits(tr, rows, cols, tag)`**:
  1. `SEPPIA_CHECK`: rows/cols > 0 и кратны 128;
  2. storage == `Storage::i16`;
  3. ранг 3: `[K/16, N/16, 16*bits]`, где `kt = cols/16`, `nt = rows/16`; `shape[2] ∈ (0, 128]`, кратно 16;
  4. `bits = shape[2] / 16`; `is_supported_exl3_bits(bits)`;
  5. `tr.bytes == exl3_trellis_bytes(rows, cols, bits)`;
  6. вернуть bits.
- **`check_exl3_vec(t, expect_len, tag)`** — suh/svh: storage == f16; ранг 1 длина `expect_len`; `bytes == expect_len × sizeof(uint16_t)`.
- **`exl3_dense_layout(bundle, stem, rows, cols)`** — `require` трёх тензоров; `parse_exl3_trellis_bits`; `check_exl3_vec(suh, cols)` и `(svh, rows)`; `probe_exl3_codebook`; заполнить `Dense`: `rows, cols, group_elems = 128, format = QuantFormat::exl3, exl3_bits, exl3_codebook, exl3_flags = k_exl3_flag_strips`.

## src/weights/repack_moe.cpp (95 строк)

Хост-репак MoE «s8tc» (sign-8 trellis-codebook) под GEMM-ядра:

- **`template<QuantFormat k_fmt> repack_strips_host(base, experts, rows, cols)`** (анонимный namespace):
  - `TileT = MoeS8tcTile<k_fmt>`; `k_blk_bytes = moe_s8tc_block_bytes(k_fmt)`;
  - `n_strips_per_exp = rows / k_moe_s8tc_tile_rows`; `n_sb = cols / k_moe_s8tc_tile_cols`;
  - `total_strips = experts × n_strips_per_exp`; `row_bytes = n_sb × k_blk_bytes`; `strip_bytes = k_moe_s8tc_tile_rows × row_bytes`;
  - временный буфер `strip_buf(strip_bytes)`;
  - для каждого strip: memcpy в буфер; для каждого sub-block `sb`: `TileT tile{}`; для 32 lane'ов — `s8tc_repack_lane<k_fmt>(strip_buf, row_bytes, sb_off, lane, &tile)` (сборка тайла из строк); memcpy тайла в `strip_ptr + sb × sizeof(TileT)`.
- **`repack_moe_s8tc_inplace(data, experts, rows, cols, format)`** — проверки (non-null, experts > 0, `supports_moe_s8tc`); `dispatch_moe_s8tc_fmt(format, ...)` — compile-time-диспетч по формату → `repack_strips_host<fmt::value>`.
- **`repack_moe_s8tc_batch(jobs)`** — многопоточный пакетный репак:
  - `n_threads = min(jobs.size(), clamp(effective_cpu_count(), 1, 8))`;
  - ≤ 1 потока — последовательно;
  - иначе — worker-пул с атомарным счётчиком `next` (`fetch_add`, relaxed), общим `exception_ptr` под мьютексом; после join — rethrow.

## src/weights/policy.cpp (230 строк)

Разрешение политики квантования (`seppia::weights`, публичный `seppia/weights_policy.h`):

### Анонимный namespace
- **`parse_layer_index(token, num_layers, full_entry)`** — `from_chars`-парсинг индекса слоя; ошибки: пустой токен, нечисловой, отрицательный, `>= num_layers` → `invalid_argument`.
- **`parse_layer_range(range_sv, num_layers, full_entry)`** — пустая строка → `[0, num_layers-1]`; без дефиса → `[idx, idx]`; с дефисом → `[lo, hi]` (инверсия → ошибка).
- **`parse_overrides_impl(spec, num_layers)`** — парсинг строки override'ов «target:format[,target:format...]»:
  - при `num_layers > 0` — векторы `dense/wproj/wo` размера num_layers;
  - trim + split по запятым; каждый entry: `target:format` (обязательны двоеточие и непустые части);
  - `parse_dense(fmt_str)` — имя формата (ошибка «unknown dense format»);
  - цели: `all` (все dense + head), `head`, `embed`, `wproj[диапазон]`, `wo[диапазон]`, `l[диапазон]` (dense-слои); неизвестная цель → ошибка.
- **`append_runs(out, prefix, formats)`** — компактная печать Runs-ов: подряд идущие одинаковые форматы → `prefix<lo>[-<hi>]:<fmt>`.

### Публичные функции
- `void validate_overrides_syntax(spec)` — синтаксическая валидация (num_layers = 0).
- `LayerOverrides parse_overrides(spec, cfg)` — `cfg.num_layers > 0` обязательено; делегат impl.
- **`Policy resolve(base_dense, is_embed_host, overrides, cfg)`**:
  - для каждого слоя i: `layer_dense = overrides.dense[i] ?: base_dense`; `wproj[i] = overrides.wproj[i] ?: layer_dense`; `wo[i] = overrides.wo[i] ?: layer_dense`;
  - `w13_expert[i] = w2_expert[i] = QuantFormat::nvfp4` (MoE-эксперты всегда NVFP4);
  - `default_head = (base_dense == mxfp8) ? fp8 : base_dense`; `head = overrides.head ?: default_head`; `embed = overrides.embed ?: bf16`;
  - `is_embed_host`, `quant_override_dir` — из аргументов/overrides.
- **`string summarize(policy)`** — человекочитаемое резюме: если все wproj одинаковы и равны head и embed == bf16 → одно имя формата (+ `,dense_fp8_repack`); иначе — Runs-перечисления (`L...` или `wproj...`/`wo...`), `head:`, `embed:` (если не bf16), `dense_fp8_repack`.
- **`uint64_t hash(policy)`** — FNV-1a-хеш всего policy: по байту на каждый формат wproj/wo/w13_expert/w2_expert/head/embed + флаги `dense_fp8_repack`, наличие `quant_override_dir` (+ путь как байты); финал — `splitmix64`.

## src/weights/host_table.h (214 строк)

Хост-таблица эмбеддингов/голов с mmap/direct/RAM-режимами:

- `enum class HostTableIoMode : uint8_t { mmap, direct, ram }`.
- **`struct HostTableCacheStats`** — `{hits, misses, dedup_hits, disk_reads}`.
- Константы: `k_max_uva_slices = 16`; `k_default_uva_slice_bytes = 2 GiB`.
- **`struct UvaSlicePlan`** — план нарезки таблицы на UVA-срезы: `total_rows, row_bytes, rows_per_slice, row_shift, row_mask, slice_count, slice_rows[16], slice_bytes[16], valid`; `total_bytes()` (constexpr). Trivially copyable.
- **`struct HostTableUvaView`** — `{slice_ptrs[16], slice_count, row_shift, row_mask, total_rows}` + `active()`.
- `UvaSlicePlan plan_uva_slices(total_rows, row_bytes, max_slice_bytes)` — планировщик срезов.
- `size_t dedup_row_ids_u64(row_ids, unique_out, inverse_out)` — дедупликация id строк (обратный массив).
- `HostTableIoMode pick_host_table_io_mode(table_bytes, avail_ram)` — выбор режима.
- `size_t plan_host_table_cache_bytes(table_bytes, requested, mem, clamp_note_key, label)` (+ перегрузка с `avail_ram_bytes`) — планирование RAM-кэша.
- **`class HostTable`**:
  - `reset()`, `set_row_bytes(row_bytes)`, `append_mapped_shard(file_path, file_offset, row_count)`, `set_memory_view(data, row_count, row_bytes)`;
  - `loaded()`, `is_single_shard()`, `io_mode()`, `is_unbuffered_direct()`, `row_bytes()`, `total_rows()`, `total_bytes()`;
  - `struct ExternalSlice {const byte* data; uint64_t row_count}`;
  - `copy_all_shards_to(dst)`, `copy_all_shards_to_slices(dst_slices, slice_row_counts)`, `adopt_external_contiguous(data)`, `adopt_external_slices(slices)`;
  - `enable_direct_io(cache_bytes, alloc_fail_note)`, `has_ram_cache()`, `ram_cache_bytes()`, `ram_cache_slots()`, `cache_stats()`;
  - `start_prefault(override_flag, avail_ram)`, `prefault_done()`, `prefaulted_bytes()`, `stop_prefault()`;
  - `gather_rows_raw(span<int32_t> row_ids, dst)`, `gather_rows_u64(span<uint64_t>, dst)`;
  - private: `struct Shard {data, row_begin, row_count, file_index, file_offset}`; `RamCache` (pimpl); `map_or_reuse_file`, `find_shard`, `gather_rows_direct`; поля `row_bytes_`, `total_rows_`, `file_index_by_path_`, `owned_files_` (vector<MappedFile>), `shards_`, `direct_align_bytes_`, `max_direct_align_bytes_`, `io_mode_`, `is_unbuffered_direct_`, `ram_cache_`, `prefaulter_` (os::AsyncPrefaulter).
- **`struct HostTablePrefetchJob`** — `{slot, table*, row_ids (int32), row_ids_u64, host_dst, before_gather, after_gather}`.
- **`class HostTablePrefetchWorker`** — фоновый воркер prefetch:
  - `submit(job)`, `wait_slot(slot)`, `cancel_pending()`, `drain()`, `cancel_noexcept()`, `close()`;
  - private: `QueueItem {seq, job}`; `run_loop()`, `drop_pending_unlocked()`; поля: `thread_`, `mu_`, `work_cv_`, `done_cv_`, `deque<QueueItem> queue_`, `submitted_seq_[2]`, `completed_seq_[2]`, `next_seq_`, `stop_`, `exception_ptr err_`.

## src/weights/repack_mxfp4.cpp (182 строки)

Репак MXFP4 (4-битный FP с E8M0-скейлом на 32-элементную группу):

- Константы: `k_mxfp4_qk = 32` (квант-группа); `k_mxfp4_block_bytes = 17` (1 байт скейла + 16 байт кодов); `k_max_repack_threads = 32`.
- **`repack_mxfp4_even_odd_to_split_half(raw_u8, scale_e8m0, dst_blocks, rows, cols)`**:
  - валидация (ptr, dims, `cols % 32 == 0`); `checked::mul` для переполнений;
  - на каждый блок (16 байт входных кодов + 1 байт скейла): `dst[0] = scale_e8m0[blk]`;
  - перепacketизация «even/odd → split-half»: для `m` в 0..7: `qs[2m] = (lo & 0x0F) | ((hi & 0x0F) << 4)`; `qs[2m+1] = (lo >> 4) | (hi & 0xF0)` — чередование младших/старших полубайт из двух групп по 8.
- **`repack_mxfp4_hf_to_ggml(hf_codes, hf_scales, ggml_blocks, rows, cols)`** — обёрка с проверками размеров (`SEPPIA_CHECK`) → `repack_mxfp4_even_odd_to_split_half`.
- **`repack_mxfp4_row_to_col_g32(src_row_major, dst_col_g32, hidden, inter)`**:
  - `n_groups = inter / 32`; `half_d = hidden / 2`; `group_bytes = hidden × 17`;
  - для группы g: `dst_sc = dst + g × group_bytes` (скейлы), `dst_cols = dst_sc + hidden` (коды);
  - для пары строк `d0 = 2j`, `d1 = 2j+1`: скайлы в `dst_sc[d0/d1]`; коды: Interleaving двух 16-байтовых квантов: `dst_cols[m × half_d + j] = (qs0[m] & 0x0F) | ((qs1[m] & 0x0F) << 4)`; `dst_cols[(16+m) × half_d + j] = (qs0[m] >> 4) | (qs1[m] & 0xF0)` — column-major с группой 32 (GEMM-формат).
- **`repack_mxfp4_even_odd_to_col_g32(raw_u8, raw_sc, dst_col_g32, hidden, inter)`** — то же, но вход — raw even/odd коды + отдельный массив скейлов (индексы `idx0/idx1` по `(d × n_groups + g)`); интерливинг по 16 байт: `dst_cols[2b × half_d + j]`, `dst_cols[(2b+1) × half_d + j]`.
- **`repack_mxfp4_experts_col_g32_inplace(base, experts, hidden, inter, threads)`**:
  - `expert_bytes = hidden × (inter/32) × 17`;
  - `worker_count = clamp(threads, 1, min(experts, 32))`;
  - 1 поток: scratch-буфер + `repack_mxfp4_row_to_col_g32` + memcpy обратно, по каждому эксперту;
  - многопоточно: пул потоков с блочным разделением `[experts×t/W, experts×(t+1)/W)`; каждый — свой scratch; ошибки — через `exception_ptr` + мьютекс; join + rethrow.

## src/weights/qcache.h (114 строк)

`seppia::weights::qcache` — кэш квантованных весов на диске (формат SPQC):

- Константы: `k_magic = {'S','P','Q','C'}`; `k_version = 3`; `k_blob_align_bytes = 64`; `k_max_entries = 4096`.
- **`struct Config`** — `{bool enabled = true; path dir}`.
- **`struct Header`** (48 байт, static_assert): magic, version, header_bytes, entry_bytes = 56, cache_key (u64), total_file_bytes, entry_count, flags, payload_checksum.
- **`struct EntryRecord`** (56 байт): `{role u32, layer i32, format u32, reserved u32, rows i32, cols i32, data_offset_bytes u64, data_bytes u64, scales_offset_bytes u64, scales_bytes u64}`.
- **`struct EntryView`** — разобранный элемент: role, layer, QuantFormat, rows, cols, `const byte* data`, data_offset/bytes, `const byte* scales`, scales_offset/bytes.
- **`struct TensorBlob`** — вход для записи: role, layer, format, rows, cols, `span<const byte> data`, `span<const byte> scales`.
- **`class Archive`** — открытый кэш: ctor из `(MappedFile, cache_key, vector<EntryView>, index)`; `find(role, layer)`, `path()`, `mapped_file()`, `cache_key()`, `size()`, `entries()`; поля `file_`, `cache_key_`, `entries_`, `index_` (unordered_map key→idx).
- Свободные функции:
  - `path default_dir()`; `Config config()`; `void configure(Config)`;
  - `uint64_t fingerprint(model_path, extra_weights = {}, allow_partial_trailing = false)` — ключ модели;
  - `uint64_t key(model_fingerprint, QuantFormat)` и `key(model_fingerprint, policy_hash)` — ключ кэша;
  - `path path(dir, cache_key)` — путь файла кэша;
  - `optional<Archive> load(file_path, expected_key)`;
  - `bool save(file_path, cache_key, span<const TensorBlob>)`.

## src/weights/nvfp4_reorder.h (153 строки)

NVFP4 (4-битный FP4 E2M1 + FP8-скейлы на подблок 16) — заголовочные константы и объявления:

- Константы: `k_nvfp4_ggml_block_elems = 64`; `k_nvfp4_subblock_elems = 16`; `k_nvfp4_chunk_bytes = 32 MiB`.
- **`struct Nvfp4ExpertPlanes`** — размеры планов MoE-экспертов: `gate_w_bytes, gate_sc_bytes, down_w_bytes, down_sc_bytes, w13_total_bytes, w13_scale_total_bytes, w2_total_bytes, w2_scale_total_bytes, factor_total_bytes`; `aligned_total_bytes()` — сумма с выравниванием по 256 (w13 + w13-scale + w2 + w2-scale + 2 × factor).
- **`constexpr Nvfp4ExpertPlanes nvfp4_expert_planes(num_experts, inter, hidden)`** — вычисление: при невалидных dims (<= 0, неkrатно 16) — нулевой план; иначе `gate_w = inter × hidden/2`; `gate_sc = inter × hidden/16`; `down_w = hidden × inter/2`; `down_sc = hidden × inter/16`; w13 = e × 2 × gate; w2 = e × down; factor = e × sizeof(float).
- `bool has_modelopt_nvfp4_experts(bundle, experts_prefix)` — наличие ModelOpt-NVFP4-экспертов в чекпойнте.
- **`struct BlockNvfp4Ggml { uint8_t d[4]; uint8_t qs[32]; }`** (36 байт) — GGML-блок NVFP4.
- **`struct Nvfp4Chunk { int rows; size_t codes; size_t scales; }`**; `inline Nvfp4Chunk nvfp4_chunk(rows, cols)` — валидация (`cols % 64 == 0`); размер строки = блок-источник + codes (cols/2) + scales (cols/16); `n = clamp(32 MiB / row, 1, rows)`.
- Таблицы значений: `k_e2m1_values[16]` (FP4 E2M1: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6); `k_mxfp4_values[16]` (int8-эквиваленты MXFP4: 0,1,2,3,4,6,8,12 и отрицательные); `k_iq4nl_values[16]` (-127..113 — нелинейная сетка IQ4_NL).
- `float ue4m3_to_f32(uint8_t bits)` — декод E2M1-байта (через `f16_to_f32`).
- `void unpack_mxfp8_ggml_row(src, cols, out_codes, out_scales)` — распаковка MXFP8-строки.
- Reorder-функции (GGML-блоки → компактные codes+scales):
  - `reorder_nvfp4_row(ggml_blocks, cols, out_codes, out_scales)`;
  - `reorder_nvfp4_matrix(ggml_data, rows, cols, ...)`;
  - `reorder_nvfp4_gate_up_experts(ggml_data, experts, inter, hidden, ...)`;
  - `reorder_nvfp4_separate_gate_up_experts(gate_ggml, gate_factors, up_ggml, up_factors, experts, inter, hidden, out_codes, out_scales, out_factors)`;
  - `reorder_nvfp4_down_experts(ggml_data, experts, hidden, inter, ...)`.
- Скейлы: `string gguf_nvfp4_scale_name(weight_name)`; `float read_gguf_nvfp4_dense_scale(bundle, weight_name)`; `vector<float> read_gguf_nvfp4_expert_scales(bundle, weight_name, num_experts, required = false)`.
- Пакетирование ModelOpt: `float pack_modelopt_nvfp4_gate_up_expert(gate_codes, gate_scales, gate_scale_2, up_codes, up_scales, up_scale_2, inter, hidden, out_codes, out_scales)`; `void pack_modelopt_nvfp4_gate_up_batch(...)` (пакет по `count` экспертам с `span<float> scale_2` и `out_factors`); `void resolve_nvfp4_factors(gguf_scale, experts, out_factors)`.
- Деквант: `void dequant_row_f32(Storage type, src, cols, out, global_scale = 1.0f)`; `void dequant_nvfp4_native_row_f32(codes, scales, cols, out, global_scale)`; `vector<float> read_tensor_f32(bundle, TensorInfo|string, global_scale)`; `vector<float> read_norm_f32(bundle, name, count, add_one)`.

## src/weights/quant_blocks.h (405 строк)

Header-only библиотека GGML-квантблоков: структуры блоков, unaligned-загрузка, декодирование в f32. Работает и на хосте, и в CUDA (`SEPPIA_QUANT_HD` = `__host__ __device__ __forceinline__` под `__CUDACC__`, иначе `inline`).

### Константы квант-групп (`k_qk_*`)
- Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/MXFP4: 32; Q2_0: 64; K-форматы (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS): 256; MXFP8_GGML: 128.

### Структуры блоков (с static_assert размеров)
- `BlockQ4_0 {u16 d; u8 qs[16]}` — 18 B;
- `BlockQ4_1 {u16 d; u16 m; u8 qs[16]}` — 20 B;
- `BlockQ5_0 {u16 d; u8 qh[4]; u8 qs[16]}` — 22 B;
- `BlockQ5_1 {u16 d; u16 m; u8 qh[4]; u8 qs[16]}` — 24 B;
- `BlockQ8_0 {u16 d; i8 qs[32]}` — 34 B;
- `BlockQ2_0 {u16 d; u8 qs[16]}` — 18 B;
- `BlockQ2_K {u8 scales[16]; u8 qs[64]; u16 d; u16 dmin}` — 84 B;
- `BlockQ3_K {u8 hmask[32]; u8 qs[64]; u8 scales[12]; u16 d}` — 110 B;
- `BlockQ4_K {u16 d; u16 dmin; u8 scales[12]; u8 qs[128]}` — 144 B;
- `BlockQ5_K {u16 d; u16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}` — 176 B;
- `BlockQ6_K {u8 ql[128]; u8 qh[64]; i8 scales[16]; u16 d}` — 210 B;
- `BlockIQ4_NL {u16 d; u8 qs[16]}` — 18 B;
- `BlockIQ4_XS {u16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]}` — 136 B;
- `BlockMXFP4 {u8 e; u8 qs[16]}` — 17 B;
- `BlockIQ1_S {u16 d; u8 qs[32]; u16 qh[8]}` — 50 B;
- `BlockIQ1_M {u8 qs[32]; u8 qh[16]; u8 scales[8]}` — 56 B;
- `BlockIQ2_XXS {u16 d; u16 qs[32]}` — 66 B;
- `BlockIQ2_XS {u16 d; u16 qs[32]; u8 scales[8]}` — 74 B;
- `BlockIQ2_S {u16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]}` — 82 B;
- `BlockIQ3_XXS {u16 d; u8 qs[96]}` — 98 B;
- `BlockIQ3_S {u16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]}` — 110 B;
- `BlockMXFP8 {u8 e[4]; u8 qs[128]}` — 132 B.

### Хелперы загрузки/конверсии
- `load_u16_unaligned(ptr)` / `load_u32_unaligned(ptr)` — побайтовая LE-сборка (без UB-выравнивания).
- `template<BlockT> load_block_unaligned(base, block_idx)` — memcpy блока по индексу.
- `bits_to_f32(bits)` — `__uint_as_float` в CUDA, иначе memcpy.
- `quant_f16_to_f32(bits)`:
  - CUDA: `__half2float` + branchless-фильтр `(fabsf(f) <= 65504) ? f : 0` (комментарий: evita diamond CFG / spill GPR);
  - хост: Inf/NaN (`exp == 0x1F`) → 0; denorm (exp == 0): mant × 2^-24 со знаком; иначе — ручной перенос в f32: `sign | ((exp + 112) << 23) | (mant << 13)`.
- `quant_e8m0_to_f32_half(bits)` — 0xFF → 0; иначе `ue8m0_to_f32_half(min(bits, 0xFC))`.
- `iq4nl_value(idx)` — таблица IQ4_NL из двух u64-констант (`k_lo = 0xF6EADDCFBFAD9881`, `k_hi = 0x7159453526190D01`): выбор половины по битам 3, байт по битам 0–2.
- `mxfp4_value(idx)` — magnitudes `0x0C08060403020100` (0,1,2,3,4,6,8,12); знак по биту 3.
- `decode_k4_scale_min(j, scales, sc, m)` — распаковка 6-битных scale/min для K-форматов: j < 4 — прямые байты; иначе — склейка полубайт из двух байт.
- `q3_k_scale_at(scales, is)` — 6-битный scale Q3_K с офсетом -32 (четыре варианта раскладки по `is`).

### Перегрузки `dequant_block(blk, out)`
- **Q2_K**: d/dmin из f16; два полублока по 32; для каждой пары scale-байтов (sc0: младшие 4 бита — scale, старшие — min) — 16 элементов из `qs` (2-битные, сдвиг `2j`): `y = d×(sc0&0xF)×q - dmin×(sc0>>4)`.
- **Q3_K**: d; hmask-биты (по одному на элемент, `m` — битовая маска, сдвигается на каждой итерации): `v = q2bit - (hmask ? 0 : 4)`; scale через `q3_k_scale_at`.
- **Q4_0**: `out[j] = (qs[j]&0xF) - 8)×d`; `out[j+16] = ((qs[j]>>4) - 8)×d`.
- **Q4_1**: `(qs&0xF)×d + m` и `((qs>>4))×d + m`.
- **Q5_0**: high-биты из `qh` (u32): `xh0 = ((qh >> j) << 4) & 0x10`; значение `((qs&0xF) | xh0) - 16)×d`.
- **Q5_1**: то же + `m`: `((qs&0xF)|xh0)×d + m`.
- **Q8_0**: `qs[j]×d` (знаковые i8).
- **Q2_0**: 2-битные из `qs[j>>2]` со сдвигом `(j&3)×2`; `(q - 1)×d`.
- **IQ4_NL**: `d × iq4nl_value(qs&0xF / >>4)`.
- **MXFP4**: `mxfp4_value(...) × quant_e8m0_to_f32_half(e)`.

## src/weights/edit.cpp (412 строк)

Парсинг activation-правок (ablation/steering/control-vectors) в `ParsedPlan`. `seppia::weights::edit`.

### Анонимный namespace
- `k_vec_align_bytes = 16` — выравнивание векторов в blob.
- `is_gguf_path(path)` — расширение `.gguf` (lowercase).
- **`read_checked_f32(file, name, expected_elems, kind_label)`** — чтение тензора с проверками: storage F32/BF16; `numel == expected_elems`; все значения конечны (`isfinite`); иначе `runtime_error`.
- **`normalize_rows(dirs, visit_count, hidden_elems)`** — L2-нормализация каждой строки (dir) в double-аккумуляторе; знаменатель `max(sqrt(sum_sq), 1e-12)`.
- **`append_aligned_floats(blob, src, count)`** — дописать float-массив в blob с выравниванием по 16 байт (`checked::align_up/mul/add`); вернуть смещение.
- **`canonical_f32_bits(v)`** — `-0.0f → 0u`, иначе `bit_cast<uint32_t>` (канонизация для хеша).
- **`hash_parsed(plan)`** — FNV-1a по: kind, hidden, sizes attn/mlp; для каждого visit: ablation-kind, canonical steer_alpha, четыре slice-хеша (`ablation_params_off` 4 float, `ablation_dir_off`, `ablation_detector_off`, `steer_vec_off` по hidden); отсутствие смещения → байт 0, наличие → 1 + данные; финал `splitmix64` (0 → 1).
- **`load_ablation_into(path, cfg, plan)`**:
  1. `visit_count = cfg.effective_visits()`, `hidden_elems = cfg.hidden`, `dirs_elems = visits × hidden`;
  2. открыть safetensors; режимы: `is_plain` (есть `attn_w`), `has_det` (есть `attn_det`/`mlp_det`); `floor_val` = 0 если есть ненулевой тензор `gate`, иначе `-FLT_MAX`;
  3. `load_branch(prefix, target)`: `<prefix>_dirs` (нормализованные), `<prefix>_w`/`<prefix>_weight`, `<prefix>_offset` (нули для plain), опционально `<prefix>_det` + `<prefix>_threshold`; `active_kind` = plain/detected/gated;
  4. для каждого visit: проверка конечности весов/оффсетов/порогов; при нулевом весе — пропуск; иначе — запись `params = {weight, offset, floor, threshold}` (4 float), dir (hidden), при has_det — detector (hidden) в blob;
  5. вызов для `attn` и `mlp`.
- **`load_steer_into(path, steer_scale, cfg, plan)`**:
  1. проверка `isfinite(steer_scale)`;
  2. обязательные пары `attn_vecs`+`attn_alpha` и/или `mlp_vecs`+`mlp_alpha` (иначе — ошибка);
  3. `load_branch`: `<prefix>_vecs` (visits×hidden) + `<prefix>_alpha`; `effective_alpha = alpha × steer_scale` (проверка overflow); при нулевом — пропуск; запись вектора в blob + `steer_alpha`.
- **`direction_layer(name)`** — парсинг имени `direction.<k>`: без префикса → -1; невалидный k → ошибка; иначе k.
- **`validate_cvec_tensor(t, expected_hidden)`** — storage F32/F16/BF16; 1D-размерность (после `squeeze_trailing_ones`) == hidden.
- **`load_control_vectors_into(cvecs, layer_start, layer_end, cfg, plan)`**:
  1. валидация: `layer_start <= layer_end`; `num_layers > 0`, `hidden > 0`, `effective_visits >= num_layers`;
  2. диапазон `[lo, hi]` (по умолчанию 1..num_layers-1);
  3. `accum[n_layers]` — double-аккумуляторы по слоям;
  4. на каждый ControlVector: открыть GGUF; для каждого тензора `direction.<k>`: проверить диапазон слоя; `validate_cvec_tensor`; пропустить вне `[lo, hi]` или при scale == 0; иначе — accumulation `accum[k][d] += scale × vals[d]` (проверка конечности);
  5. хотя бы один валидный direction обязателен;
  6. для слоёв 1..n-1: если уже есть steer — добавить `prev_alpha × prev_vec` в аккумулятор; проверка конечности суммы; нулевой итог → сброс steer; иначе — запись в blob с `steer_alpha = 1.0`.

### Публичная функция
- **`ParsedPlan parse(Settings, ModelConfig)`**:
  1. флаги: `has_ablation`, `has_steer_path`, `steer_is_gguf`; если steer — GGUF-путь, он добавляется в `cvecs` (с `steer_scale`);
  2. если ничего нет — пустой план;
  3. валидацияdims (`effective_visits > 0`, `hidden > 0`); `plan.hidden = cfg.hidden`; resize attn/mlp по visits;
  4. `load_ablation_into` (если задан); `load_steer_into` (если safetensors-steer); `load_control_vectors_into` (если есть cvecs);
  5. определение `Kind`: combined (и ablation, и steer) / ablation / steer / none (blob очищается);
  6. `plan.hash = hash_parsed(plan)`; возврат.

## src/weights/tile_layout.h (470 строк)

Header-only: layout-константы и constexpr-хелперы для s8tc/MoE-тайлов и decode-форм. `SEPPIA_TILE_HD` = `__host__ __device__ __forceinline__` в CUDA.

### Константы
- `k_s8tc_repack_chunk_rows = 16384`; тайлы MoE s8tc: `k_moe_s8tc_tile_rows = 16`, `k_moe_s8tc_tile_cols = 256`, `k_moe_s8tc_k_tile_cols = 8192`; размеры блоков: IQ4_XS 136 B, Q4_K 144 B, Q2_K 84 B, Q3_K 110 B; `k_wgemm_q8_tn = 128`.
- Decode-лимиты: `k_moe_max_decode_m = 8`; MXFP4: max_m 32, max_slots 320; NVFP4: max_m 32, max_slots 256; s8tc: max_m 64, max_slots 512; EXL3 MoE: max_m 16, max_topk 16, `k_exl3_v2_wave_slots = 128`; `k_moe_tile_rows_decode = 16`.

### Структуры и конст-вычисления
- **`struct Q8WorkspaceView {void* data; size_t bytes}`** (trivially copyable).
- `swizzled_scale_128x4_bytes(rows, cols, group_elems)` — swizzled-размер scale-матрицы: `rows_pad = (rows+127) & ~127`; `k_sf = cols/group`; `k_sf_pad = (k_sf+3) & ~3`; произведение.
- `mxfp8_swizzled_scale_bytes(rows, cols)` — group 32; `nvfp4_swizzled_scale_bytes` — group 16.
- `s8tc_supports_format(fmt)` / `s8tc_tile_bytes(fmt)` — через `format_spec(fmt).dense_s8tc_tile_bytes`.
- `s8tc_matrix_bytes(fmt, rows, cols)` — 0 при невалиде (cols не кратен 32/qk или переполнение); иначе `row_tiles × col_tiles × tile_bytes`, где `row_tiles = ceil(rows/16)`, `col_tiles = cols/32`.
- `q4_0_s8tc_chunk_scratch_bytes(rows, cols, chunk_rows)` — scratch для репака: `min(rows, chunk) × (cols/32) × 18`.
- **Тайл-структуры** (alignas 16, trivially copyable):
  - `S8tcU32x2 {x, y}` (8 B), `S8tcU32x4 {x, y, z, w}` (16 B);
  - `MoeS8tcTileIQ4_XS {S8tcU32x4 ql[4][32]; S8tcU32x2 hdr[16]}` — 2176 B; комментарий: MMA m16n8k32 operand-A lane-coalesced 16×256 super-tile, `lane = gid*4 + gth`, `ql[g][lane]` пакует подблоки (2g, 2g+1) для 16-байтного коалесцированного LDG.E.128 (512 B/warp);
  - `MoeS8tcTileQ4_K {ql[4][32]; hdr[16] (U32x4)}` — 2304 B;
  - `MoeS8tcTileQ2_K {qs[2][32]; sc[16]; dm[16]}` — 1344 B;
  - `MoeS8tcTileQ3_K {qs[2][32]; hm[32]; sc[16][3]; d[16]}` — 1760 B.
- `moe_s8tc_ql_sub(ql, sub, lane)` — выбор подблоки-пары (z,w или x,y).
- `supports_moe_s8tc(fmt, rows, cols)` — формат имеет `moe_s8tc_tile_bytes`, rows кратны 16, cols кратны 256.
- `supports_moe_s8tc_gate_up(fmt, gate_up, inter, hidden)` — nongated: (inter, hidden); split: inter кратен 16; gated: (2×inter, hidden).
- `moe_s8tc_block_bytes(fmt)` / `moe_s8tc_tile_bytes(fmt)` — из FormatSpec.
- `MoeS8tcTileTrait<fmt>` + `MoeS8tcTile<fmt>` — trait-маппинг формат→тайл (iq4_xs/q4_k/q2_k/q3_k).
- `dispatch_moe_s8tc_fmt(fmt, fn)` — compile-time-диспетч через `integral_constant`.
- `s8tc_load_u16/u32` — memcpy-загрузка.
- **`s8tc_pack_ql<fmt>(blk_row0, blk_row1, sub, gth)`** — паковка кодов двух строк блока:
  - IQ4_XS: смещение `8 + sub×16 + gth×4` — два u32 (строки 0 и 1);
  - Q4_K: 4-битные коды: `grp = sub >> 1`, `shift = (sub & 1) × 4`; загрузка двух u32 на строку со смещением `16 + grp×32 + gth×4` (+16); маска `0x0F0F0F0F`; `{a0 | (a2 << 4), a1 | (a3 << 4)}`.
- **`s8tc_pack_hdr<fmt>(blk_row)`** — заголовок блока: IQ4_XS → U32x2 (8 B); Q4_K → U32x4 (16 B: d, dmin, scales).
- **`s8tc_repack_lane<fmt>(strip_src, row_bytes, sb_off, lane, tile)`** — ядро репака: `gid = lane >> 2`, `gth = lane & 3`; строки b0 = gid, b1 = gid+8; для IQ4_XS/Q4_K: 4 группы по два подблока → `ql[g][lane]`; hdr для lane < 16; для Q2_K: `qs[n][lane]` (4 u32: lo/hi × две строки), `sc[lane]`, `dm[lane]` (смещение 80); для Q3_K: `qs`, `hm` (hmask), `sc[lane][0..2]` (смещения 96/100/104), `d[lane]` (u16, смещение 108).
- `wgemm_q8_k_align(fmt)` — из FormatSpec.
- `wgemm_q8_supported_shape(fmt, layout, is_up, m, n, k, is_swiglu)` — проверка: dims > 0; согласованность up/nongated/swiglu; `k % k_align == 0`; `n % 128 == 0`.
- `supports_s8tc_decode_shape(w13_fmt, w2_fmt, gate_up, m, hidden, inter, experts, top_k, is_swiglu)` — `1 < m <= 64`; `m × top_k <= 512`; `inter % 32 == 0`; gate_up-поддержка.
- `is_split_q8_0_weight(Dense)` — q8_0 row_major + scales + data выровнены по 16.
- `supports_q8_tc_gemm_shape(Dense, Facts)` — cc >= 8; q8_0 row_major; без row_map/zeros/group_elems; rows >= 64, cols >= 256, cols % 64 == 0; выравнивание data/scales.
- `moe_down_tiles(hidden)` — `ceil_div(hidden, 16)`.
- `is_supported_exl3_moe_bits(bits)` — 2, 3, 4.
- `supports_nvfp4_bf16tc_decode_shape(Expert, MoeShape)` — act-layout поддержан; hidden/inter % 32 == 0; форматы w13/w2 == nvfp4.
- `supports_mxfp4_decode_shape(Expert, MoeShape)` — mxfp4 w13/w2; w13 row_major; w2: row_major или mxfp4_col_g32 (последний — hidden % 64 == 0); dims > 0, % 32.
- `supports_exl3_v2_decode_shape(Expert, MoeShape)` — нет swiglu_limit; exl3 w13/w2; биты ∈ {2,3,4}; codebook == mcg; флаг `k_exl3_flag_moe_strips`; hidden/inter % 128 == 0; top_k ∈ [1, 128].
- **`struct MoeSplitFillCaps {fused_s8tc, aux_ready, pdl}`**; `can_split_moe_fill(rows, live_slots, experts, plane_count, caps)` — `1 < rows <= k_moe_max_decode_m`, live_slots < experts, plane_count == 2, fused_s8tc && aux_ready && !pdl.
- `clamp_decode_rows(max_rows, max_slots, top_k)` — `min(max_rows, max_slots/top_k)`, минимум 1.
- **`struct MoeDecodeCaps {has_conv, has_tree_mask, has_lora_up, has_lora_down}`**.
- **`moe_decode_chunk_limit(Expert, MoeShape, caps)`** — лимит строк decode-чанка: conv/tree_mask/невалидные dims → `k_moe_max_decode_m` (8); s8tc-тайлы без lora_down → `clamp(64, 512, top_k)`; NVFP4 без lora_down → `clamp(32, 256, top_k)`; MXFP4 без lora → `clamp(32, 320, top_k)`; EXL3 v2 без lora → 16; иначе 8.

## src/weights/io/pack_v3.cpp (620 строк)

Реализация pack-формата. Anon-namespace:

- Константы: `k_file_header_bytes = 64`; `k_section_entry_bytes = 128`; `k_part_entry_bytes = 40`; `k_section_name_bytes = 64`; `k_verify_chunk_bytes = 4 MiB`.
- `k_sha256_k[64]` — стандартные константы SHA-256; `rotr32`; `read_be32/write_be32/write_be64` (SHA-блок — big-endian); `read_le32/read_le64/write_le64` (заголовок — little-endian); `all_zero`; `is_all_zero_digest`.
- **`struct ParsedHeader`** — `{magic, version, n_sections, file_bytes, part, extra_parts, pack_id}`; **`ParsedPartEntry`** — `{bytes, pack_id}`.
- `fail_pack(path, msg)` — `runtime_error` с именем файла.
- **`parse_header(base, path)`**: магия `SEPPIAMF` → seppia_mf, `BASALTMF` → basalt_mf; version из +8; n_sections +12; file_bytes +16 (LE64); part +24; extra_parts +25; reserved +26 (6 байт) — обязаны нулевые; pack_id +32 (32 байта). Версии: v3 или v2 без extra_parts; part-счёт ≤ 99.
- **`parse_section_entry(raw, path, total_parts)`** — 128-байтовая запись: имя (64 байта, NUL-terminated, без `/`-префикса/суффикса, `..`, `\`, не-печатных символов); reserved +113 (15 байт) — нули; offset +64 (LE64); bytes +72; sha256 +80 (32); part +112. Валидация: part < total_parts; offset ≥ 64 KiB и кратен 2 MiB.
- **`compute_canonical_pack_id(sections)`** — SHA-256 по канонической последовательности (name + NUL + part + offset LE64 + bytes LE64 + sha256) — «pack_id».
- **`sibling_part_path(part1, part_1based)`** — stem обязан заканчиваться на `-01`; замена на `-%02u`.
- `AlignedBufferGuard` / `FileHandleGuard` — RAII.

### Sha256
- ctor — стандартные IV; `compress_block` — полная реализация SHA-256 (w[64], 64 раунда, s0/s1, ch/maj); `update` — потоковый (буфер 64 байта); `finalize` — копия состояния + padding (0x80, нули до 56 mod 64, длина в битах BE64) + BE32-вывод состояния; `hash` — статический хелпер.

### File
- **ctor `File(part1_path)`**:
  1. mmap part 1; размер ≥ 64 KiB; `parse_header`; part == 0 (иначе ошибка — передавать part 1); точное соответствие размера `file_bytes`;
  2. `n_sections ∈ [1, 511]`; таблицы секций + частей влезают в 64 KiB заголовка;
  3. при `total_parts > 32` — проверка fd/vma headroom (`os::check_fd_vma_headroom`); insufficient → throw; low_warning → log + perf-заметка `loader_fd_headroom_low`;
  4. парсинг всех записей секций (индекс по имени; дубликаты → ошибка);
  5. сверка pack_id: одиночный файл — допустимы нулевой или равный каноническому; multipart — обязателен равен каноническому;
  6. part-таблица: размеры частей + pack_id каждой (расхождение → ошибка);
  7. для каждой дополнительной части: файл-сосед существует; mmap; заголовок: тот же magic/version v3/part-index/extra_parts/pack_id; точный размер; подмножество секций части (если есть) — валидация: имя принадлежит части, присутствует в part 1, метаданные совпадают;
  8. границы секций в пределах размера своей части; привязка `sec.mapped`/`sec.data`;
  9. проверка перекрытий секций внутри каждой части (сортировка интервалов).
- `part_file(idx)` — с `out_of_range`; `find_section`/`require_section` — по индексу.
- **`verify_section(name)`** — SHA-верификация: пустая секция — сравнение с хешем пустоты; выбор пути: direct-read (`read_direct`) если aligned-условия выполняются (direct_align > 0, ≤ 4 MiB, делит 4 MiB и offset), иначе `pread_all` из отдельного fd; буфер 4 MiB (выровнен); чанками; сравнение finalize.
- **`verify_all()`** — все секции.

## src/weights/io/safetensors.cpp (650 строк)

Реализация safetensors-чтения/записи.

### Анонимный namespace
- `k_max_header_bytes = 100 MiB`.
- **`k_dtype_table[16]`** — `{name, elem_bytes, optional<Storage>}`: BOOL/U8/I8/F8_E4M3/F8_E5M2/F8_E8M0 (1 B), U16/I16/F16/BF16 (2 B), U32/I32/F32 (4 B), U64/I64/F64 (8 B); часть без Storage (BOOL, U16, U32, U64, F64).
- `fail(path, what)` — `runtime_error` «safetensors <путь>: <что>».
- `dtype_elem_bytes(dtype)` — поиск по таблице; `checked_byte_size(shape, elem_bytes, out)` — произведение размерностей с переполнением; `decode_tensor_f32(t)` — `decode_scalar_f32(storage, data, bytes, numel, label, strict)`.

### Методы
- `parse_dtype(name)` / `dtype_name_of(storage)` — по таблице; обратный поиск бросает `invalid_argument` при отсутствии.
- `TensorInfo::numel()` — с проверкой отрицательных размерностей и переполнения; `require_storage()` — throw при неподдерживаемом dtype.
- **`File::File(path)`**:
  1. mmap; первые 8 байт — LE64 длина заголовка; лимиты (100 MiB, размер файла);
  2. `data_offset_ = 8 + header_len`; JSON-заголовок через `parse::json_checked` (ordered_json);
  3. `__metadata__` — строковые/числовые значения в `metadata_`;
  4. для каждого тензора: обязательные поля `dtype`/`shape`/`data_offsets` (пара unsigned); проверка границ offsets; согласованность `bytes` с shape×elem_bytes;
  5. сортировка по `file_offset` (затем по имени); построение `index_`.
- `names()`, `find`, `require`, `read_bytes` (сверка размера), `read_f32`.

### Discovery (анонимный namespace)
- **`validate_lexical_relative_shard(index_path, shard_name)`** — анти-traversal-проверка: непустое; без `\`; без drive-префикса (`X:`); относительный; без `..`-компонентов (до и после `lexically_normal`); не пустой после нормализации.
- **`parse_consolidated_shard_index(filename)`** — `consolidated.<NNNNNN>.safetensors` (2–5 цифр) → optional<u32>.
- **`probe_numbered_safetensors_siblings(path, shard)`** — все `k` от 1 до total; отсутствующий → fail.
- **`verify_safetensors_fd_headroom(shard_count)`** — при > 32 шардов: `check_fd_vma_headroom`; insufficient → throw; low → warn + perf `loader_fd_headroom_low`.
- **`struct Manifest {index, shards, tensors (name → shard position)}`**.
- **`discover(path)`** — разрешение входного пути:
  - директория: `model.safetensors.index.json` → иначе единственный `*.safetensors.index.json` (ambiguity → fail); иначе `model.safetensors`; иначе нумерованные шарды (`parse::numbered_shard`: общий prefix/total, индексы 1..total без пропусков/дубликатов); иначе consolidated-шарды (индексы без разрывов, старт с 0 или 1); иначе единственный `.safetensors`; иначе ambiguity/none → fail;
  - файл `.json` → index; файл `.safetensors` с нумерованным именем и total > 1 → соседи; иначе одиночный файл;
  - для index: чтение JSON, `weight_map` (обязателен); для каждой записи — валидация shard-пути и Position-карта тензоров.
- `source_paths(path)` — manifest.shards (+ index в начало).

### Bundle
- **ctor**: `discover`; fd-headroom; открытие всех шардов; при наличии index — построение `index_` по weight_map (отсутствующий тензор → fail); иначе — обход всех тензоров всех шардов (дубликаты имён → fail).
- `names()` (сортировка), `find`/`require`, `read_bytes` (сверка размера), `read_f32`.

### write_file
- header: `__metadata__` (если есть); на каждый тензор: dtype-имя, shape, data_offsets (накопительный offset); проверка `data.size() == shape × elem_bytes`;
- JSON → текст,дополняя пробелами до кратности 8; запись: LE64 длина + текст + данные; ошибки → fail.

## src/weights/io/gguf.cpp (460 строк)

Реализация чтения GGUF v3.

### Анонимный namespace
- `k_max_array_depth = 8`; `fail(path, what)` — «gguf <путь>: <что>».
- **`struct Cursor`** — `{base, size, pos, path*}`; `remaining()`; `need(n)` (unexpected end of file); `read_pod<T>()` (memcpy LE); `read_bool()` (байт ≤ 1); `read_string()` (LE64 длина + байты).
- `min_elem_bytes(ValueType)` — минимальный размер элемента (1/2/4/8/12 для array).
- `parse_value_type(c, raw)` — валидация ≤ float64.
- `read_pod_vec<T>(c, count)` — проверка `count ≤ remaining/sizeof(T)`, memcpy.
- **`read_array(c, depth)`** — рекурсивно (глубина ≤ 8): elem_type + count (LE64); проверка `count ≤ remaining/min_bytes`; switch по типу: POD-векторы, bool-вектор, string-вектор, вложенные массивы.
- **`read_value(c)`** — type + данные по switch (включая array).

### Публичное
- `Array::size()` — visit по variant.
- **`storage_from_ggml_type(ggml_type)`** — таблица: 0→f32, 1→f16, 2→q4_0, 3→q4_1, 6→q5_0, 7→q5_1, 8→q8_0, 10–14→q2_k/q3_k/q4_k/q5_k/q6_k, 16–23→iq2_xxs/iq2_xs/iq3_xxs/iq1_s/iq4_nl/iq3_s/iq2_s/iq4_xs, 24–27→i8/i16/i32/i64, 29→iq1_m, 30→bf16, 39→mxfp4, 40→nvfp4_ggml, 42→q2_0, 43→fp8_e4m3, 46→mxfp8_ggml; иначе nullopt.
- `TensorInfo::numel()` — произведение `ne` (проверка > 0 и переполнения).
- **`File::File(path)`** — делегат в основной ctor.
- **`File::open_slice(backing, base_offset, slice_bytes)`** — валидация границ слайса; ≥ 24 байта; внешний backing.
- **`File::File(owned, external, base_offset, slice_bytes)`** — `slice_bytes_` = внешний или размер owned; `parse_header_and_tensors()`.
- **`parse_header_and_tensors()`**:
  1. magic `GGUF`; version == 3;
  2. tensor_count/kv_count (LE64) с проверкой на правдоподобность (`kv_count ≤ remaining/12`, `tensor_count ≤ remaining/16`);
  3. KV-параы: ключ (string) + `read_value`; `insert_or_assign`;
  4. `general.alignment` — обязан быть положительной степенью двойки → `alignment_`;
  5. тензоры: имя, ndim ∈ [1, 4], размерности (u64 → i64, > 0), ggml_type (обязан маппиться в Storage), rel_offset (LE64);
  6. `data_offset_ = align_up(cur.pos, alignment)` (или cur.pos, если тензоров нет и выравнивание вышло за файл);
  7. для каждого тензора: `rows = prod(ne[1..])`; `bytes = storage_bytes(storage, ne[0], rows)` (проверка совместимости ширины строки с типом); проверка `rel_offset + bytes ≤ data_size`; `file_offset = base + data_offset + rel_offset`; `data = backing + file_offset`; дубликаты имён → fail;
- KV-геттеры: `find_kv`; типизированные `kv_string/kv_u64/kv_i64/kv_f64/kv_bool` (с кросс-конверсиями: u64 принимает любые беззнаковые и неотрицательные знаковые; i64 — аналогично; f64 — double/float); `kv_array/kv_string_array/kv_i32_array`;
- `names()`, `find`, `require`; `read_bytes(name, dst, bytes)` (сверка размера); `read_bytes(name)` (вектор); `read_f32(name)` — `decode_scalar_f32(..., strict = false)`.

## src/weights/io/checkpoint.cpp (1218 строк)

Единая точка доступа к чекпойнтам. `seppia::weights::checkpoint`.

### Анонимный namespace — детекция и разрешение путей
- `canonical_file_key(p)` — `weakly_canonical` или `absolute().lexically_normal()`.
- `has_gguf_extension` / `has_safetensors_extension` / `has_pack_extension` (`.seppia`, `.basalt`).
- `is_non_part1_pack_stem` — stem заканчивается на `-NN`, кроме `-01`.
- `has_safetensors_in_dir(dir)` — есть ли `.safetensors` в каталоге.
- `is_safe_path_component(comp)` — без `/ \ \0 :`, не `.`/`..`; `is_safe_relative_subpath(subpath)` — посегментная проверка.
- `snapshot_has_model_files(snap_dir)` — HF-snapshot: config.json/params.json/safetensors/gguf/pack в корне или в не-скрытых подкаталогах.
- `make_gguf_shard_path(sample, shard, idx)` — путь i-го шарда.
- `read_gguf_split_count(path)` — KV `split.count`.
- **`probe_split_gguf_all(path, allow_partial_trailing)`**:
  1. нумерованный шард с total ≤ 1 → `{path}`;
  2. сбор всех существующих k = 1..total; если все есть — возврат;
  3. пропуск: если `split.count` отсутствует/≤ 1 — лог + single-file; если `allow_partial_trailing` и пропущен только хвост — лог + частичный список; иначе throw «missing split GGUF shard».
- `split_key(info)` — `prefix|total|width`.
- `check_shard_headroom(count)` — fd/vma headroom (> 32 шардов).
- **`find_primary_checkpoints_in_dir(dir)`** — первичные чекпойнты каталога: GGUF (не sidecar) + pack-файлы (part 1); отсечение «хвостовых» шардов (index > 1, если есть first-shard с тем же split_key); сортировка по имени.
- `throw_ambiguous_checkpoint(root, choices, hint)` — список относительных путей в ошибке.
- `section_has_gguf_magic(sec)` — секция pack начинается с «GGUF».
- **`validate_split_gguf_metadata(shards, allow_partial_trailing)`** — сверка `split.count` (равен числу шардов или ≥ при partial), `split.no` (== индекс), `split.tensors.count` (== суммарное число тензоров или ≥ при partial).

### Функции уровня модуля
- `GgufMeta` — move-only; `SEPPIA_CHECK(gguf != nullptr)`.
- **`is_gguf_file(path)`** — расширение или чтение первых 4 байт («GGUF»).
- `is_mmproj_gguf(lower)` — `.gguf` + подстрока «mmproj».
- **`is_mtp_sidecar_gguf(lower)`** — начинается с «mtp» или суффиксы `-mtp.gguf`/`_mtp.gguf` или подстроки `-mtp-`/`_mtp_`.
- `matches_neural_drafter_prefix(lower, include_dflash)` — префиксы из `draft::k_kind_names` (кроме none/suffix/hybrid; dflash2 — только при include_dflash).
- **`is_sidecar_gguf(lower)`** — mmproj || mtp || neural-drafter || starts_with("ple").
- **`is_sidecar_drafter_entry(lower, is_file)`** — каталог: «mtp»; файл: `mtp.safetensors` || mtp-GGUF || drafter-GGUF (без dflash).
- **`sidecar_quant_rank(path)`** — приоритет кванта sidecar: bf16 → 0, f16 → 1, q8_0 → 2, f32 → 3, прочее → 4.
- `is_checkpoint_file(path)` — safetensors || pack || gguf.
- `expand_tilde_path(raw)` — `~`/`~/...` → home.
- `trim_ascii(s)`; `is_disabled_env(v)` — «off»/«none»; `is_explicit_relative_spec(raw)` — `.`/`..`/`./`/`../`.
- **`seppia_model_roots()`** — `SEPPIA_MODELS` (если задан и не off — единственный корень); иначе `~/.seppia/models` и `~/.cache/seppia/models` (уникализация через `fs::equivalent`).
- **`hf_hub_cache_root()`** — `HF_HUB_CACHE` → `HF_HOME/hub` → `XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`.
- **`resolve_hf_hub_entry(hub_root, spec)`** — разбор «org/repo[@rev][/subpath]»:
  1. нормализация `\` → `/`; org/repo/rev/subpath; валидация безопасных компонент;
  2. каталог `models--org--repo`;
  3. `snapshots/<rev>` (или ref-файл `refs/<rev>` → sha → snapshot); для rev == main — требуется наличие модельных файлов;
  4. fallback: самый свежий snapshot с модельными файлами (mtime, тай-брейк по имени);
  5. проверка subpath; возврат пути или пустой.
- **`locate_existing_model_root(input, searched*)`** — расширение тильды; существование → возврат; иначе поиск по `seppia_model_roots()`; затем HF-hub (spec с `/`); `searched` — трассировка для диагностики.
- **`resolve_model_path(path)`**:
  1. `locate_existing_model_root` (не найден → ошибка со списком поисков + подсказка SEPPIA_MODELS);
  2. файл: GGUF-шард → редирект на шард 1 (проверка split.count);
  3. каталог с config.json/params.json + safetensors → сам каталог;
  4. иначе: единственный первичный чекпойнт в каталоге; > 1 — ambiguous-ошибка; вложенные каталоги (без скрытых) — аналогично; иначе — сам каталог.
- `try_resolve_model_path(path)` — без исключений (при ошибке — исходный путь).
- **`sidecar_search_dirs(model_path)`** — `{primary_dir, parent_dir, model_file}` (resolve + canonical).
- **`probe_sidecar_ggufs(model_path, matcher, search_parent)`** — обход primary_dir (+parent): regular-файлы `.gguf`, не сам model_file, matcher(lower); сортировка по `sidecar_quant_rank`, затем по имени.
- **`open_gguf_meta(resolved)`** — pack с секцией «gguf» (magic) → GgufMeta{pack + slice}; иначе GGUF-файл; иначе nullopt.
- **`try_read_meta(path, meta_files)`**:
  - файл: pack → секция «gguf» или мета-файлы (JSON-валидация); GGUF → GgufMeta; иначе — мета-файл в родительском каталоге;
  - каталог — мета-файлы в нём;
  - JSON-валидация через `parse::json_checked`.
- `read_meta` — throw при отсутствии.
- **`read_optional_meta_text(resolved, filename)`** — pack-секция (или `tokenizer/<filename>`) → текст; иначе `find_meta_file` + чтение.
- **`find_meta_file(resolved, filename)`** — каталог модели или родитель (для файла: только если каталог — не dir или есть safetensors).
- **`collect_fingerprint_sources(model_path, allow_partial_trailing)`**:
  - resolve; pack → pack_id + пути частей;
  - GGUF → все шарды split-группы;
  - файл safetensors/index → `safetensors::source_paths`;
  - каталог: index → source_paths + meta-файлы; иначе шарды + meta; иначе meta + fallback (невидимые пропущены); сортировка по имени.

### Bundle
- **ctor(path, extra_paths, options)**: `path_ = resolve_model_path(path)`; `add_once` (дедуп по canonical key): primary (is_primary=true, external=false, allow_override=false, partial = options.allow_override && есть extra); затем каждый extra (external=true, allow_override=options.allow_override).
- **`add_source(source_path, is_primary, external, allow_override, allow_partial_trailing)`**:
  - pack: открыть; container = gguf (если секция «gguf») или safetensors (для primary); register_gguf для slice;
  - GGUF: container = gguf (primary); `probe_split_gguf_all`; headroom; открыть все шарды (external для всех кроме первого); `validate_split_gguf_metadata`;
  - иначе safetensors: container = safetensors (primary); `register_safetensors(Bundle)`.
- **`register_gguf(gf, external, allow_override, source_seen)`** — для каждого тензора: дедуп внутри источника (`seen_set`);строим TensorInfo (storage, shape, data, offset, bytes, file_path, mapped, external); при существующем имени: без allow_override → throw, с ним — replacement; `tensor_gguf_owner_` — указатель на gguf::File.
- **`register_safetensors(sb, external, allow_override)`** — аналогично; тензоры без storage (неподдерживаемый dtype) — пропуск с warn-сводкой по dtype'ам; owner = nullptr.
- `names()`, `find`, `require`, `gguf_of(tensor_name)`, `verify_all_packs()`, `pack_ids()`, `read_bytes` (сверка размера), `read_f32` (`decode_scalar_f32`, strict для safetensors).
- `TensorInfo::numel()` — произведение shape (проверки > 0 и переполнения).

## src/weights/host_table.cpp (1102 строки)

Реализация хост-таблицы (эмбеддинги/головы) с тремя режимами I/O: mmap / direct / ram.

### Анонимный namespace
- Константы: `k_direct_fallback_align_bytes = 4096`; `k_min_cache_slots = 1024`; `k_cache_ways = 8`; `k_cache_shards = 64`; `k_direct_batch_max_ops = 64`; `k_direct_coalesce_max_bytes = 64 KiB`; `k_mib_bytes`.
- `struct DirectMiss {row_id, out_idx}`; `struct UniqueDirectMiss {file_index, file_offset, row_id, miss_begin, miss_end, slab_offset}`.
- **`struct DirectBounce`** — RAII-slab (align-аллокация) с `ensure(need_bytes, need_align)`.
- **`struct DirectGatherScratch`** — `misses`, `unique`, `ops` (DirectReadOp), `slab` (thread_local-кэш).
- `sort_misses_by_row` — insertion sort при n ≤ 32, иначе std::sort.
- **`dispatch_range(count, fn, min_parallel = 1024, max_threads = 4)`** — многопоточное разбиение: при count < min_parallel — один вызов; иначе до `min(4, effective_cpu_count())` потоков (главный + рабочие), ошибки через `exception_ptr`.
- `touch_row(src, rb)` — volatile-чтение первого/последнего байта строки (prefault без копирования).

### Свободные функции
- **`plan_uva_slices(total_rows, row_bytes, max_slice_bytes)`**:
  1. валидация (ненулевые, переполнение total);
  2. `max_rows_per_slice = max_slice_bytes / row_bytes`;
  3. `shift = bit_width(max_rows_per_slice) - 1`; `rows_per_slice = 1 << shift` (степень двойки — для row_mask);
  4. `slice_count = ceil(total_rows / rows_per_slice)`; обязан быть ≤ 16;
  5. заполнение `slice_rows[]`/`slice_bytes[]` (последний срез — остаток); `row_shift`, `row_mask`.
- **`dedup_row_ids_u64(row_ids, unique_out, inverse_out)`**:
  - при `n ≤ 1024` — open-addressing хеш-таблица (2048 слотов, splitmix64-хеш, линейное проbing, `k_empty = 0xFFFF`);
  - иначе — линейный поиск по unique-массиву;
  - заполнение `inverse_out[i]` — индекс уникального id.
- **`pick_host_table_io_mode(table_bytes, avail_ram)`** — 0 → mmap; задан avail → mmap/direct по порогову; иначе — `has_ram_headroom(table_bytes, vram::host_table_ram_headroom_bytes(mem))`.
- **`plan_host_table_cache_bytes(...)`** — `vram::resolve_host_table_cache_bytes`; при clamp — perf-заметка + лог «host cache clamped from X MiB to Y MiB»; вторая перегрузка — с явным `avail_ram_bytes` (min с available/commit).

### HostTable::RamCache (pimpl)
- 64 шард-мьютексов; `tags[]` (u32 на слот), `vals[]` (row_bytes на слот), `set_lru[]` (8×3-битных полей на set); атомарные счётчики hits/misses/dedup_hits/disk_reads.
- `k_init_lru` — начальная раскладка.way (0,1,...,7 по 3 битам).
- `promote_way(order, way)` — перестановка way в MRU-позицию.
- `set_of(row_id)` — `splitmix64(row_id) % set_count`.
- `lookup_set(row_id, rb, dst)` — под lock: поиск тега (`row_id + 1`), promote + memcpy.
- `insert_set(row_id, rb, src)` — victim: LRU-хвост или пустой слот; запись тега + значения + promote.

### HostTable
- move-ctor/assign — перенос всех полей с обнулением источника; `reset()` — полный сброс (prefaulter stop, кэш, шарды, файлы).
- `set_row_bytes(rb)` —согласованность (единый row_bytes для всех шардов).
- `map_or_reuse_file(path)` — дедуп по пути (index в `file_index_by_path_`).
- **`append_mapped_shard(file_path, file_offset, row_count)`** — валидации; mmap-шард: `{data + file_offset, total_rows_, row_count, fidx, file_offset}`; `total_rows_ += row_count`.
- **`set_memory_view(data, row_count, row_bytes)`** — reset; один шард в RAM; `io_mode_ = ram`.
- **`copy_all_shards_to(dst)`** — stop prefaulter; один шард: окна по 256 MiB, чанки по 4 MiB, `dispatch_range(..., 2, 8)` + `advise_dontneed`; несколько шардов: параллельно по шардам.
- **`copy_all_shards_to_slices(dst_slices, slice_row_counts)`** — валидация (сумма строк == total_rows); один срез → делегат; иначе — послойный обход шардов × срезов с теми же окнами/чанками.
- **`adopt_external_slices(slices)`** — stop prefaulter; валидация покрытия; `advise_dontneed` по всем старым шардам; перестроить `shards_` из внешних срезов; сбросить кэш/файлы; `io_mode_ = ram`.
- `adopt_external_contiguous(data)` — один срез на все строки.
- **`enable_direct_io(cache_bytes, alloc_fail_note)`**:
  1. stop prefaulter; сброс RAM-кэша;
  2. попытка создать RamCache: `slot_stride = row_bytes + 4`; `raw_slots = cache_bytes / stride`; `sets = raw_slots / 8`; при `slots ≥ 1024` — аллокация tags/vals/set_lru (при сбое — perf-заметка «continuing uncached»);
  3. `direct_align_bytes_[f]` — из `direct_align_bytes()` файла (или fallback 4096); `all_unbuffered` — все файлы have direct align;
  4. `advise_dontneed` по шардам; `release_buffered_mapping()` — снятие mmap; обнуление `sh.data` у освобождённых файлов;
  5. `io_mode_ = direct`; `is_unbuffered_direct_ = all_unbuffered`; возврат.
- `has_ram_cache/ram_cache_bytes/ram_cache_slots/cache_stats` — тривиальные.
- **`start_prefault(override_flag, avail_ram)`** — только mmap-режим; решение: override → явно; avail → `total ≤ avail`; иначе headroom-проверка; при отказе — `advise_random` по шардам; иначе `prefaulter_.start(ranges)`.
- **`find_shard(row)`** — один шард: прямая проверка; иначе `upper_bound` по `row_begin + row_count`.
- **`gather_rows_direct(row_ids, dst)`** — direct-режим:
  1. валидация индексов; thread_local scratch;
  2. при наличии кэша: `lookup_set` по каждой строке (hits/misses); miss → в `misses`;
  3. сортировка misses по row_id; дедуп в `unique` (границы `[miss_begin, miss_end)`); dedup_hits;
  4. при нескольких шардах — сортировка unique по (file_index, file_offset);
  5. батч-чтение по файлам: коалесцинг перекрывающихся/близких отступов (`req_off = offset & ~(align-1)`, `req_end = align_up(offset + rb)`; слияние, если покрывается предыдущей операцией или `req_end - prev_end ≤ 64 KiB`); лимит 64 операции на батч; slab-выравнивание;
  6. `read_direct_batch(ops)`;копирование в dst (по всем дублям); вставка в кэш; счётчик disk_reads.
- **`gather_rows_u64(row_ids, dst)`**:
  - direct-режим → `gather_rows_direct` (dst может быть nullptr при кэше);
  - mmap/ram: `gather_range` с software-prefetch на distance 8 (`os::prefetch_read`); один шард — прямой доступ; несколько — `find_shard`; `dst == nullptr` → `touch_row` (prefault без записи); параллелизация через `dispatch_range`.
- **`gather_rows_raw(span<int32_t>, dst)`** — расширение в u64 (проверка ≥ 0) → `gather_rows_u64`.

### HostTablePrefetchWorker
- **`run_loop()`** — цикл: wait на `work_cv_` (stop || очередь); извлечение; при отсутствии ошибки — `before_gather` → gather (u64 или raw) → `after_gather`; ошибки — в `err_`; `completed_seq_[slot] = seq`; `done_cv_.notify_all`.
- **`drop_pending_unlocked()`** — пометить отброшенные задачи завершёнными (по slot), очистить очередь, notify.
- **`submit(job)`** — slot ∈ {0, 1}; wait пока слот не освободился (`completed == submitted`); rethrow err_; ленивый spawn потока; очередь + `submitted_seq_[slot] = seq`; notify.
- **`wait_slot(slot)`** — wait до завершения слота; rethrow err_.
- **`cancel_pending()`** — drop + drain.
- **`drain()`** — wait завершения обоих слотов; rethrow.
- **`cancel_noexcept()`** — drop + wait + сброс err_ (no-throw вариант).
- **`close()`** — stop_ = true; пометить очередь завершённой; забрать поток; notify; join; сброс err_.

## src/weights/nvfp4_reorder.cpp (1139 строк)

Реализация NVFP4/MXFP4-репак и декванта в f32. `seppia::weights`.

### Анонимный namespace (часть 1)
- `require_divisible(cols, qk, what)` — проверка кратности.
- **`dequant_blocks_32/64/256<BlockT>(src, cols, out, what)`** — обобщённый деквант: `nb = cols / qk` блоков; `load_block_unaligned` + `dequant_block` (из quant_blocks.h) в `out + i × qk`.
- **`dequant_q4_1`** — ручной: d/m из f16; `y[j] = (qs[j]&0xF)×d + m`; `y[j+16] = (qs[j]>>4)×d + m`.
- **`dequant_q4_k`** — 256-элементные блоки: d/dmin; 4 подблока по 64; `decode_k4_scale_min` для каждой пары (scale, min); `y = d1×(q&0xF) - m1` (младшие 4 бита) и `d2×(q>>4) - m2`.
- **`dequant_q5_k`** — аналогично + high-биты из `qh` (маски u1/u2 со сдвигом ×2 на итерацию): `hi = (qh[l] & u) ? 16 : 0`.
- **`dequant_q6_k`** — 6-битные коды: ql (младшие 4) + qh (старшие 2); `q = (ql & 0xF) | ((qh >> k) & 3) << 4) - 32`; масштаб `sc[is]` (int8) × d.
- **`dequant_iq4_xs`** — 256-элементный блок: d + 16 6-битных scale (scales_h 2 бита + scales_l 4 бита на субблок): `ls = ((scales_l[ib/2] >> 4×(ib%2)) & 0xF) | ((scales_h >> 2ib) & 3) << 4)`; `dl = d × (ls - 32)`; коды через `k_iq4nl_values`.
- **`dequant_nvfp4_ggml(src, cols, out, global_scale)`** — блоки по 64: 4 субблока по 16; `scale = ue4m3_to_f32(d[sb])`; `y = k_e2m1_values[code] × scale × global_scale`.
- `iq1_grid_elem(g32, j)` — из 32-битной сетки IQ1: 4-битные элементы, смещение -1.
- **`dequant_iq1_s`** — блок 50 B: d; qs (32 B) + qh (8×u16); на каждый u16: `dl = d × (2×((qh>>12)&7) + 1)`; `delta = ±0.125` (бит 15); индекс `idx = qs[4ib+l] | ((qh >> 3l) & 7) << 8)`; сетка `iq_tables::k_iq1s_grid[idx]` (8 элементов).
- **`dequant_iq1_m`** — блок 56 B: qs/qh/scales (4×u16); d собирается из 4 u16 (побитовая склейка); на каждый субблок: два масштабa `dl0/dl1` (биты 0–2 и 3–5 каждого u16); idx из qs + qh-биты; delta из битов 3/7 каждого qh-байта.
- **`dequant_iq2_xxs`** — блок 66 B: d; qs (32×u16); на каждый u16-индекс: `db = d × (0.5 + (a1 >> 28)) × 0.25`; сетка `k_iq2xxs_grid[byte]` (8 значений); знаки `k_ksigns_iq2xs[(a1 >> 7l) & 0x7F]` × `k_kmask_iq2xs`.
- **`dequant_iq2_xs`** — блок 74 B: + scales (8 B, по полубайта на субблок); db из 4-битных scale; сетка `k_iq2xs_grid[q & 511]`; знаки из `q >> 9`.
- **`dequant_iq2_s`** — блок 82 B: qs + signs_base + qh + scales; idx = qs | (qh-биты); signs — отдельные байты.
- **`dequant_iq3_xxs`** — блок 98 B: sas (4×u32 на субблок): `db = d × (0.5 + (a >> 28)) × 0.5`; сетка `k_iq3xxs_grid` (4 значения на байт); знаки из 7-битных полей.
- **`dequant_iq3_s`** — блок 110 B: qs + qh + signs + scales (4-битные, `db = d × (1 + 2×sc)`); сетка `k_iq3s_grid` с 9-битным индексом (qs | qh-бит).
- **`dequant_mxfp8_ggml`** — блоки по 128: 4 субблока по 32; `sc = ue8m0_to_f32(blk[sb])`; `y = fp8_e4m3_to_f32(q[j]) × sc`.
- **`struct MergedNvfp4FactorPair {merged, rescale_gate, rescale_up, gate_ratio, up_ratio}`**; **`merge_nvfp4_factor_pair(gf, uf, what)`** — валидация (finite, ≥ 0); `merged = max(gf, uf)`; флаги рескала и отношения `gf/merged`, `uf/merged`.
- **`rescale_fp8_scales_inplace(scales, n, ratio)`** — ratio == 0 → memset 0; иначе `f32_to_fp8_e4m3(ue4m3_to_f32(s) × ratio)`.
- `ranges_overlap(a, a_bytes, b, b_bytes)` — пересечение адресных диапазонов.
- **`parallel_experts(experts, fn)`** — при experts < 16 — последовательно; иначе пул до `min(experts, 8, effective_cpu_count)` потоков с блочным разделением; ошибки — вектор `exception_ptr`, rethrow после join.

### Публичные функции
- **`ue4m3_to_f32(bits)`** — magnitude 0x7F → 0; иначе `fp8_e4m3_to_f32(mag)`.
- **`unpack_mxfp8_ggml_row(src, cols, out_codes, out_scales)`** — расщепление блоков MXFP8: 4 байта скейлов + 128 байт кодов на блок.
- **`reorder_nvfp4_row(ggml_blocks, cols, out_codes, out_scales)`** — на каждый блок 64: 4 субблока; скейл `mag == 0x7F → 0`, иначе mag; коды: интерливинг `c[i] = (q[2i]&0xF) | ((q[2i+1]&0xF) << 4)`, `c[4+i] = (q[2i]>>4) | (q[2i+1] & 0xF0)`.
- **`reorder_nvfp4_matrix(ggml_data, rows, cols, ...)`** — построчно.
- **`reorder_nvfp4_gate_up_experts(ggml_data, experts, inter, hidden, ...)`** — gate/up-слои чередуются: строка r gate → `2r`, up → `2r+1`; `parallel_experts`.
- **`reorder_nvfp4_separate_gate_up_experts(gate_ggml, gate_factors, up_ggml, up_factors, experts, inter, hidden, out_codes, out_scales, out_factors)`** — раздельные gate/up-массивы + factors; проверка aliasing (выход не должен пересекаться с входом); для каждого эксперта: `merge_nvfp4_factor_pair`; reorder + при необходимости `rescale_fp8_scales_inplace`.
- **`gguf_nvfp4_scale_name(weight_name)`** — `.weight` → `.scale`.
- **`read_gguf_nvfp4_dense_scale(bundle, weight_name)`** — 1.0 если нет тензора; иначе finite > 0.
- **`read_gguf_nvfp4_expert_scales(bundle, weight_name, num_experts, required)`** — длина 1 или num_experts; `resolve_nvfp4_factors`.
- **`reorder_nvfp4_down_experts(ggml_data, experts, hidden, inter, ...)`** — down-матрицы: `reorder_nvfp4_matrix` на каждый эксперт (parallel).
- **`has_modelopt_nvfp4_experts(bundle, experts_prefix)`** — наличие `0.gate_proj.weight` (u8), `.weight_scale` (fp8_e4m3), `.weight_scale_2` (float).
- **`pack_modelopt_nvfp4_gate_up_expert(...)`** — memcpy gate/up-кодов и скейлов в чередующийся порядок + рескейл скейлов при разных factor; возврат merged.
- **`pack_modelopt_nvfp4_gate_up_batch(...)`** — пакетно по экспертам (parallel_experts).
- **`resolve_nvfp4_factors(gguf_scale, experts, out_factors)`** — пусто → все 1.0; длина 1 → broadcast; длина experts → copy; иначе ошибка.
- **`dequant_row_f32(type, src, cols, out, global_scale)`** — switch по Storage: q4_0/q5_0/q5_1/q8_0/iq4_nl/mxfp4 → `dequant_blocks_32`; q2_0 → 64; q2_k/q3_k → 256; q4_1/q4_k/q5_k/q6_k/iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq4_xs/iq1_* — собственные функции; nvfp4_ggml/mxfp8_ggml — собственные; иначе `invalid_argument`.
- **`dequant_nvfp4_native_row_f32(codes, scales, cols, out, global_scale)`** — нативная NVFP4-раскладка (отдельные codes/scales): субблоки по 16, `fp8_e4m3_to_f32(scales[b])`.
- `is_scalar_fp8_storage(type)` — fp8_e4m3/e5m2/e8m0; `supports_dequant_row_f32(type)` — список квант-хранилищ.
- **`read_tensor_f32(bundle, info, global_scale)`**:
  1. float-хранилище (или safetensors-scalar-fp8) → `bundle.read_f32`;
  2. scalar-fp8 (GGUF) — при отсутствии data читать байты, `decode_scalar_f32`;
  3. квант: проверка поддержки; dims (GGUF: cols = shape[0], строки — произведение shape[1..]; safetensors: наоборот); `storage_bytes`-проверки; при отсутствии data — чтение; построчный `dequant_row_f32`.
- `read_tensor_f32(bundle, name, global_scale)` — overload.
- **`read_norm_f32(bundle, name, count, add_one)`** — проверка размера; опционально +1.0 к каждому элементу.

## src/weights/iq_grids.h (696 строк)

Таблицы декодирования IQ-квантов (imatrix). Namespace `seppia::weights::iq_tables`; данные заданы макросами инициализации:

- `SEPPIA_IQ_KMASK_IQ2XS_INIT` — 8 масок знаков (биты 0–7) для IQ2_XS-семейства.
- `SEPPIA_IQ_KSIGNS_IQ2XS_INIT` — 128 байт знаковых масок (индексация 7-битными индексами знаков).
- `SEPPIA_IQ_IQ2XXS_GRID_INIT` — 256 × u64: сетка величин IQ2_XXS (8 байт-элементов на u64, значения 0x08/0x19/0x2B = 8/25/43 — magnitude-уровни).
- `SEPPIA_IQ_IQ2XS_GRID_INIT` — 512 × u64 (аналогично, расширенная сетка).
- `SEPPIA_IQ_IQ2S_GRID_INIT` — 1024 × u64.
- `SEPPIA_IQ_IQ3XXS_GRID_INIT` — 256 × u32 (4 элемента на u32).
- `SEPPIA_IQ_IQ3S_GRID_INIT` — 512 × u32.
- `SEPPIA_IQ_IQ1S_GRID_INIT` — 2048 × u32 (8 4-битных элементов).
- `k_iq4nl_values[16]` (alignas 16) — нелинейная сетка IQ4_NL: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.

Экспортируемые массивы: `k_kmask_iq2xs[8]`, `k_ksigns_iq2xs[128]`, `k_iq2xxs_grid[256]`, `k_iq2xs_grid[512]`, `k_iq2s_grid[1024]`, `k_iq3xxs_grid[256]`, `k_iq3s_grid[512]`, `k_iq1s_grid[2048]`, `k_iq4nl_values[16]` — все `inline constexpr` (header-only, используются деквант-функциями nvfp4_reorder.cpp).

## src/weights/layout.h (679 строк)

Layout-логика dense-тензоров: planes, выбор формата, NVFP4-детекция.

- `k_align_bytes = 256`.
- **`struct DensePlanes`** — `{data_bytes, scale_bytes, swizzled_bytes}` + вложенный `Buffers {void* data; void* scales; void* swizzled}`:
  - `allocate(Alloc)` — выделение через колбэк (null для нулевых размеров);
  - `bind(Heap)` — через `heap.alloc(n, 256)`;
  - `payload_bytes()` — checked-сумма;
  - `reserved_bytes()` — измерение через `Bump::measure()` (реальный bump-объём с выравниванием).
- `add_matrix_rows(rows, extra)` — проверка переполнения int.
- `matrix_elements(rows, cols)` — проверка положительности и переполнения (через sizeof(float)).
- `vector_planes<Scalar>(elements)` — bytes = elements × sizeof(Scalar) с проверкой переполнения.
- **`effective_tensor_shape(info, min_rank)`** — для GGUF: `squeeze_trailing_ones` (GGUF-порядок размерностей обратный); иначе — как есть.
- **`tensor_shape_matches(info, want_row_major)`** — сравнение с учётом reverse-порядка GGUF.
- **`check_tensor(src, row_major)`** — проверка формы + `storage_bytes(storage, cols, rows) == src.bytes`.
- Планировщики плоскостей:
  - `row_quant_planes(rows, cols)` — `{elems, rows × sizeof(float)}` (пер-строковые FP8/INT8 скейлы);
  - `split_q8_planes(rows, cols)` — `{elems, elems/32 × sizeof(u16)}` (cols % 32);
  - `nvfp4_planes(rows, cols)` — `{elems/2, elems/16}` (cols % 16);
  - `mxfp8_planes(rows, cols, has_swizzle)` — `{elems, elems/32, swizzle?}` (cols % 32).
- **`pick_online_format(fmt, facts)`** — mxfp8 без block-scaled MMA → fp8; fp8 без FP8-поддержки → int8.
- `pick_head_format(fmt, facts)` — mxfp8 → fp8 → pick_online_format.
- `can_quantize_mxfp8_rows(rows, cols)` — rows ≥ 32, cols % 32 == 0.
- **`stacked_float_planes(fmt, rows, cols)`** — mxfp8 (при условиях) → mxfp8_planes (swizzle при rows ≥ 64, rows % 16 == 0, cols ≥ 256); rows ≥ 32 && cols % 16 == 0 && (fp8|int8) → row_quant_planes; иначе f16-плоскость (elems × 2).
- **`struct ScaledDenseLayout {QuantFormat format; DensePlanes planes}`**.
- **`folded_projection(rows, cols, target, quantized, repack_fp8)`** — LoRA-цели: cols % 32; квант: repack_fp8 && rows ≥ 32 → fp8 row_quant; иначе q8_0 split; не-квант: stacked_float_planes (format = target при наличии scale, иначе bf16).
- `fp8_scale_shape(src, rows, cols)` — fp8: {rows, 1}; fp8_block: {ceil(rows/group_rows), ceil(cols/qk)}.
- `fp8_scale_count` — произведение.
- **`fp8_layout(src, target, rows, cols)`** — mxfp8-conditions → mxfp8 planes; иначе {src, {elems, scale_count × 4}}.
- **`struct Fp8DenseSource {QuantFormat format; const TensorInfo& scales}`** + `stackable(rows, cols)` (fp8 или 128-кратность); **`probe_fp8_dense(bundle, weight, rows, cols)`** — storage fp8_e4m3; `<name>_scale_inv` → fp8_block, иначе `<name>_scale` → fp8; проверка формы скейлов (scalar или grid).
- **`storage_to_quant_format(Storage)`** — таблица соответствий (bf16, q4_0..q6_k, iq1_s..iq4_xs, mxfp4); иначе nullopt.
- **`struct QuantizedProjection`** — выбор раскладки квантованной проекции:
  - `Part = pair<const TensorInfo*, int rows>`; `Options {allow_tiles, allow_fp8, repack_fp8, allow_raw}`; `Encoding {raw, split_q8, tiled, fp8}`;
  - **`pick(parts, cols, opts)`** — единый storage всех частей; суммарные rows/raw_bytes; `can_repack` (fp8-репак при rows ≥ 32, cols % 16); приоритет: repack_fp8 → fp8; tiles (s8tc_matrix_bytes > 0) → tiled; q8_0 → split_q8; иначе raw (при allow_raw);
  - **`upload(loader, parts)`** — fp8 → `upload_fp8_repack`; tiled → `upload_s8tc`; split_q8 → `upload_q8_split`; raw → bump-плоскость + `queue_slice` по частям;
  - `single(loader, src, rows, cols, opts)` — одна матрица;
  - `stacked(loader, spec, cols, opts)` — стек с LoRA-проверкой (`has_lora` → пустой Dense).
- `host_embedding_format(Storage)` — float → bf16; иначе storage_to_quant_format.
- **`host_embedding_layout(src, rows, cols)`** — `{format, bytes}` (float: elems × 2; квант: src.bytes).
- **`struct Nvfp4DenseNames {weight, weight_scale, weight_global_scale, input_scale, invert_global}`**:
  - `probe_ct_nvfp4(bundle, prefix)` — Comfy-Tensor-имена: `weight_packed`/`weight_scale`/`weight_global_scale` (+опц. `input_global_scale`); u8 + fp8_e4m3 + float; invert_global = true;
  - `probe_modelopt_nvfp4(bundle, prefix)` — ModelOpt-имена: `weight`/`weight_scale`/`weight_scale_2` (+опц. `input_scale`); invert_global = false;
  - `probe_nvfp4_dense` — ModelOpt сначала, затем CT.
- `has_dense_weight(bundle, name)` — presence или CT-NVFP4-модуль по stem.
- **`probe_hf_prefix(bundle)`** — HF-префикс: `model.language_model.` или `model.` (по embed_tokens/layernorm-тензорам); GGUF → пусто.
- `output_weight_name(gguf, hf_prefix, embed, has_linear)` — `output.weight`/`lm_head.weight`/embed-дельта.
- **`struct Nvfp4DenseScales {global_scale = 1, act_scale = 0}`**; `Nvfp4SwizzleJob {src_scales, dst_swizzled, rows, cols}`.
- `decode_nvfp4_scale(raw, invert_global)` — invert ? 1/raw : raw.
- `should_swizzle_nvfp4_dense(rows, cols, act_scale, act_mode, allow_nvfp4_lt)` — allow && auto_pick && act_scale > 0 && rows % 16 == 0 && cols % 32 == 0.
- **`read_scalar_f32(bundle, name)`** — scalar-тензор (0D или [1]), float, конечный.
- **`read_nvfp4_input_scale(bundle, name, invert_global)`** — ≥ 0; 0 → 0; иначе decode + проверка обратимости.
- **`read_nvfp4_dense_scales(bundle, names)`** — global (> 0, decode) + act.
- **`nvfp4_layout(rows, cols, act_scale, allow_swizzle, repack_to_fp8)`** — repack → fp8 row_quant; иначе nvfp4 planes (+swizzle по условию).
- **`struct Nvfp4DenseSource {packed, scales, factors}`** + `upload(rows, cols, dst, pending, queue)` — постановка на очередь packed/scales; при act_scale ≤ 0 — `act.decode/prefill = a16`; swizzle-задача в pending.
- **`read_nvfp4_dense_source(bundle, names, rows, cols)`** — проверка кодировки (u8 packed cols/2, fp8 scales cols/16).
- `gguf_u64_array(file, key)` — u64-массив из KV (u64/i64/u32/i32).
- `bump_offset(b, bytes, align)` — смещение в bump-арене.
- **`struct ResolvedLayerFormats {optional<QuantFormat> wproj, wo, w13, w2}`**.
- **`resolve_loaded_policy(base, num_layers, embed, head, is_embed_host, layer_formats)`** — заполнение Policy по слоям: дефолты из первого найденного формата (dense/w13/w2); embed/head/is_embed_host — из аргументов.

## src/weights/qcache.cpp (431 строк)

Реализация кэша квантованных весов (SPQC).

### Анонимный namespace
- Глобальное состояние: `g_cfg_mu`/`g_cfg` (кэш конфигурации), `g_active_temps_mu`/`g_active_temps` (имена активных временных файлов).
- **`ActiveTempGuard`** — RAII-регистрация имени temp-файла в `g_active_temps` (защита от удаления свипером).
- **`FileGuard`** — RAII `FILE*` с `close()`.
- **`sweep_stale_temps(dir)`** — под `DirLock::try_lock_exclusive`: удалить regular-файлы с `.qcache.tmp.` в имени, не активные.
- `entry_id(role, layer)` — `(role << 32) | (u32)layer`.
- `is_row_quant_format(fmt)` — int8 или fp8.
- `write_all(fp, data, bytes)` — fwrite с полной записью.
- `write_zeros(fp, count, cs)` — нули чанками по 64 байта (+ checksum).
- `range_within(offset, len, min, limit)` — проверка границ.

### Публичное
- **`Archive`** — ctor (move всех полей); `find(role, layer)` — по `entry_id`.
- **`default_dir()`** — `SEPPIA_QCACHE_DIR` или `~/.cache/seppia/qcache`.
- **`config()`** — кэшированный конфиг: `enabled = !SEPPIA_NO_QCACHE`, dir = default.
- **`configure(cfg)`** — под мьютексом.
- **`fingerprint(model_path, extra_weights, allow_partial_trailing)`**:
  1. resolve + canonical пути; `h = fnv1a64(filename)`;
  2. `collect_fingerprint_sources` (основной + каждый extra): для каждого файла — `os::file_version` (ошибка, если неопознан) → combine(fnv1a64(filename), version->fingerprint()); pack_ids → fnv1a64;
  3. возврат h.
- **`key(model_fingerprint, format/policy_hash)`** — hash_combine(fingerprint, policy) + версия + sizeof(Header).
- **`path(dir, cache_key)`** — `<hex_u64>.qcache`.
- **`load(file_path, expected_key)`**:
  1. sweep stale temps в родительском каталоге;
  2. stat: только regular-файл;
  3. mmap; проверка: magic, version, header_bytes, entry_bytes, cache_key, total_file_bytes, entry_count ≤ 4096;
  4. `checksum64` всего payload после заголовка — сверка;
  5. таблица записей: формат ∈ row-quant, dims > 0, `data_bytes == rows × cols`, `scales_bytes == rows × 4`, границы в файле, уникальность id;
  6. `EntryView` с указателями в mmap; возврат Archive.
- **`save(file_path, cache_key, blobs)`**:
  1. лимит 4096 записей; create_directories;
  2. валидация каждого blob (формат, dims, размеры data/scales); уникальность id;
  3. раскладка: заголовок + записи, затем data/scales с выравниванием 64 байта;
  4. temp-файл (`unique_temp_path` + ActiveTempGuard); запись: header (checksum позже) + records + данные с нулевыми паузерами; `payload_checksum = Checksum64.finish()`; rewind + перезапись заголовка + fflush + `os::sync_file` + close;
  5. `os::atomic_replace(tmp, file)`; при сбое rename — если целевой файл уже валиден (load succeeds) — успех, иначе fail + warn.

## src/weights/exl3_upload.cpp (357 строк)

Загрузка EXL3-весов на устройство.

### Анонимный namespace
- `k_stage_default_bytes = 64 MiB`; `k_align_bytes = 256`.
- **`struct PlanePtrs {host_ptr, dev_ptr}`**.
- `upload_tensor(t, dst, uploader, stream)` — один `cuda::UploadSlice` (mapped или data-указатель).
- `copy_to_plane(t, dst, on_host, gpu_slices, host_slices)` — маршрутизация: host → `HostReadSlice`, иначе → `UploadSlice`.
- **`alloc_plane(bytes, tag, host_pinned, heap)`** — при `host_pinned != nullptr`: `cuda::try_pin(bytes, headroom)` + `device_ptr` (UVA) → PlanePtrs{host data, dev ptr}; иначе — `heap.alloc(bytes, 256)`.
- **`upload_exl3_dense_impl(bundle, uploader, alloc_gpu, stream, stem, rows, cols, stage, gpu_bytes_out)`**:
  1. require `.trellis`/`.suh`/`.svh`; `exl3_dense_layout`; при codebook == mcg — `verify_exl3_mcg_scalar`;
  2. аллокация `d_tr`; stage: внешний (если достаточно ёмкий) или локальный `DeviceBuffer(align_up(trellis))`;
  3. `upload_tensor(trellis → stage)`; `kernels::dense::exl3_repack_strips(stage, d_tr, rows, cols, bits, stream)`; sync при локальном stage;
  4. аллокация и загрузка suh/svh;
  5. учёт `gpu_bytes_out` (align_up каждого);
  6. `Dense{data = d_tr, scales = d_suh, zeros = d_svh, ...}`.

### Публичное
- **`verify_exl3_mcg_scalar(mcg_ti, uploader, stem)`** — I32-скаляр; `read_host` 4 байта; сверка с `k_exl3_mcg_mult`.
- `upload_exl3_dense` (Heap-вариант и Bump-вариант) — делегаты impl с разными аллокаторами.
- **`upload_exl3_expert_slab(bundle, uploader, heap, stream, req, stage, gpu_bytes_out)`**:
  1. валидация dims (inter/hidden кратны 128);
  2. режимы: `on_host = host_pinned != nullptr`; `gated = gate_name не пуст` (w13_halves = 2, иначе 1);
  3. проверка битрейтов w13/w2 (`parse_exl3_trellis_bits` + `is_supported_exl3_moe_bits`); codebook + mcg-верификация;
  4. расчёт размеров планов: w13 = e × halves × trellis; w13.svh = e × halves × inter×2; w2 = e × trellis; w2.suh/svh;
  5. `alloc_plane` для пяти планов;
  6. обход экспертов: gate (если gated) + up + down; проверка битрейтов/codebook/векторов; сбор `w13_trs`/`w2_trs`, svh/suh-копий (gpu_slices или host_slices), suh-чтений в общий буфер;
  7. батч-загрузки: `uploader.upload(gpu_slices)`; `read_host_batch(host_slices)`; `read_host_batch(suh_reads)`;
  8. stage: `max(64 MiB, min_stage)`; `repack_list` — чанками по stage-ёмкости: `upload` + `exl3_repack_strips_batched` + `sync_setup`;
  9. дедупликация suh: если все suh-векторы идентичны — один план (`shared_w13_suh`), иначе полный; копирование в план (host memcpy или cudaMemcpyAsync + sync);
  10. заполнение `Expert`: w13/w13_scale/w13_svh/w2/w2_scale/w2_svh, форматы exl3, gate_up split/nongated, битрейты, codebook, flags (`k_exl3_flag_moe_strips` | shared);
  11. `gpu_bytes_out` — сумма align_up планов.


---

# src/lora/ — LoRA/Kron/LoHA/Diff-адаптеры

## src/lora/lora.h (313 строк)

Публичный интерфейс слоя LoRA. `seppia::lora`.

- `enum class AdapterKind : uint8_t { lora, kron, loha, diff }`.
- **`struct File`** — `{path, strength = 1.0f}`.
- **`struct Linear`** — описание цели: `{key, rows, cols, base_rows, has_bias, experts}`.
- **`struct Alias`** — `{target_key, row_offset, swap_up_halves}` — алиас ключа (для fused-моделей).
- **`struct GlobalAliasRule`** — `{alias, canonical, row_offset, swap_up_halves}`.
- **`struct LayerAliasRule`** — послойные правила: `{alias, gguf_name, hf_name, fused_name, fused_row_offset, fuse_on_gguf = true, fuse_on_hf = false, layer_mask_bit, row_offset, force_gguf_prefix}`.
- **`struct AliasTable`** — `{bundle*, is_gguf, hf_prefix, num_layers, layer_kinds, globals, layer_rules, exact_aliases, expected_arch}` + `resolve(raw_key) -> optional<Alias>`.
- **`struct FactorMeta`** — `{out_rows, row_offset, scale, alpha_scale = 1, strength = 1, dora_scale*, dora_input_axis}`.
- **`struct Factors`** — результат адаптера: общие поля (kind, out_rows, row_offset, scale, alpha_scale, strength, dora_scale, dora_input_axis) + union-платежи:
  - `Lora {const uint16_t* a; const uint16_t* b; int rank}`;
  - `Kron {w1*, w2*, r1, c1, r2, c2, swap_halves}`;
  - `Loha {w1_a*, w1_b*, w2_a*, w2_b*, r1, r2}`;
  - `Diff {delta*}`;
  - фабрики `make_lora/make_kron/make_loha/make_diff` (kron: out_rows по умолчанию r1×r2; diff: alpha_scale = 1);
  - trivially copyable.
- **`struct MoeFactors`** — MoE-факторы: `{a*, b*, a_experts, b_experts, rank, out_rows, row_offset, scale}`.
- **`struct HostFactors`** — `{vector<byte> storage; vector<Factors> items}` (move-only).
- **`struct FileStats`** — `{matched_adapters, skipped_tensors, matched_params, skipped_params, skipped_samples}`.
- **`struct Stack`** — pimpl: `{files, stats, unique_ptr<Impl>}`; move-only.
- **`enum class KeyRole`** — роли тензоров: lora_down/up/mid, lokr_w1/w2/w1_a/w1_b/w2_a/w2_b/t2, hada_w1_a/w1_b/w2_a/w2_b/t1/t2, diff/diff_b, alpha, dora_scale.
- **`struct ParsedKey`** — `{stem, adapter_name, role}`.
- Функции парсинга ключей:
  - `bool parse_layer_key(key, layers, int& layer, string_view& part)`;
  - `optional<ParsedKey> parse_adapter_key(name)`;
  - `string_view strip_prefixes(sv)`;
  - `strip_weight_suffix(sv)` — отсечь `.weight`;
  - `float resolve_scale(map, path, stem, adapter_name, rank, strength)` — масштаб из safetensors-метаданных.
- **`struct FactorLayout {resident_bytes, stage_bytes}`**; `factor_layout(stack)`.
- Операции над стеком:
  - `Stack open(files, linears, aliases = nullptr)`;
  - `const Linear* active_linear(stack, key)`; `bool has_bias_entries(stack, key)`;
  - `vector<string> matched_targets(stack)`; `void verify_all_applied(stack, applied, context)`;
  - `size_t factor_bytes(stack, key)`;
  - `vector<Factors> read_factors(stack, key, memory, stream, uploader = nullptr)` — на устройство;
  - `vector<Factors> read_factors_host(stack, key, host_dst, va_base)` — на хост по VA;
  - `HostFactors read_host(stack, key)`;
  - MoE: `size_t moe_factor_bytes`, `read_moe_factors_host`, `read_moe_factors`;
  - `void fold_bias(stack, key, span<float> host_bias)` — свёртка bias-поправки.
- Утилиты:
  - `Factors rebase(f, old_base, new_base)` — смена базового адреса указателей;
  - `uint64_t hash(f)` / `hash_files(seed, loras)`;
  - `bool try_slice_factors(src, row_begin, count, dst)` — срез по строкам;
  - `uint32_t seed_of(key)`.
- Фолдинг (применение адаптеров к весам):
  - `void fold_f32(float* w, rows, cols, factors, stream, scratch = nullptr, scratch_bytes = 0)`;
  - `void fold_bf16(void* w_bf16, rows, cols, factors, stream, scratch, scratch_bytes)`.

## src/lora/fold_layout.h (126 строк)

Раскладка рабочей памяти фолдинга.

- `detail::k_align_bytes = 256`; `detail::k_blas_ws_bytes = 4 MiB`.
- **`struct FoldWorkspace`** — `{minimum, full}`:
  - `static column_sums(cols)` — align_up(cols × 4, 256) (DoRA column-sums);
  - `include(kind, rows, cols, input_dora)`: strips = loha → 2, diff → 0, иначе 1; blas-память для lora/loha; fixed = blas ? 4 MiB : 0 + dora ? column_sums : 0; payload = strips × align_up(count × cols × 2, 256); `minimum = max(minimum, bytes(1))`, `full = max(full, bytes(rows))`;
  - `bytes(supplied)`: minimum == 0 → 0; supplied ≥ minimum → supplied; иначе max(minimum, min(64 MiB, full)).
- **`struct FoldLayout`** — `{factor_bytes, scratch_bytes, bf16_bytes, raw_bytes}` + `Buffers {factors*, scratch*, bf16*, raw span}` с `source(bytes)` (overflow_error при нехватке); `bind(Bump)` — четыре bump-слота по 256; `bytes()` — измерение через `Bump::measure()`.
- `FoldLayout fold_layout(const Stack&, key, supplied_scratch = 0)`.
- **`class FoldArena`** (под `SEPPIA_HAS_CUDA`): `bind(layout, stream)` — DeviceBuffer-арена (пересоздание при нехватке, с `sync_setup`); `finish(layout, retain_limit, stream)` — если любой из bf16/raw/factor превышает retain_limit — sync + reset; `operator bool`, `reset()`.

## src/lora/stack_types.h (159 строк)

Внутренние типы стека адаптеров. `seppia::lora::detail`.

- **`struct AdapterConfig`** — `{optional<double> lora_alpha; bool use_rslora; unordered_map<string, double> alpha_pattern}`.
- Функции alpha: `metadata_alpha(map, path)` (метаданные safetensors), `read_alpha_checked(map, path, name)` (скаляр-тензор), `read_adapter_config(weights_path)` (adapter_config.json), `config_alpha_for(cfg, stem)`.
- **`struct SourceFile`** — variant safetensors/GGUF: `{unique_ptr<safetensors::File> st; unique_ptr<gguf::File> gf}`; `is_gguf()`, `path()`, `read_f32(name)`, `raw_bf16_if_exact(name, dr, dc, swap_halves)`, `read_bf16_2d(name, sr, sc, dr, dc, swap_halves)`.
- Имена тензоров адаптеров: **`LoraNames {down, up, mid}`**; **`KronNames {w1, w2, w1_a, w1_b, w2_a, w2_b, t2}`**; **`LohaNames {w1_a, w1_b, w2_a, w2_b, t1, t2}`**; **`DiffNames {delta}`**; `using TensorNames = variant<...>`.
- **`struct DenseAdapter`** — `{file_idx, kind, row_offset, out_rows, in_cols, swap_up_halves, alpha_scale = 1, strength = 1, scale = 0, dora_name, dora_input_axis, dora_elems, rank, rank_in, r1, c1, r2, c2, loha_r1, loha_r2, names}`.
- **`struct MoeAdapter`** — `{file_idx, row_offset, out_rows, in_cols, alpha_scale, strength, scale, rank, a_experts, b_experts, t_down, t_up}`.
- `using Entry = variant<DenseAdapter, MoeAdapter>`.
- **`struct BiasEntry`** — `{file_idx, name, row_offset, rows, swap_halves, strength}`.
- **`struct ParsedAdapter`** — `{source, vector<pair<string, Entry>> entries, vector<pair<string, BiasEntry>> bias_entries, FileStats stats, resolved_path}` (move-only).
- `unordered_map<string, const Linear*> index_linears(span<const Linear>)`; `ParsedAdapter parse_adapter_file(file_idx, file, by_key, aliases)`; `string join_samples(vector<string>)`.

## src/lora/keys.cpp (457 строк)

Парсинг ключей адаптеров и утилиты Factors.

### detail-namespace
- `shift_ptr(p, delta)` — сдвиг указателя на байтовую дельту (nullptr-безопасно).
- `read_scalar_f64(map, path, name)` — скаляр-тензор (numel == 1) → double.
- **`metadata_alpha(map, path)`** — поиск в метаданных safetensors ключей `lora_alpha`/`alpha`/`ss_network_alpha` (строгий stod: полный разбор, конечность); ошибка при невалидном значении.
- **`read_alpha_checked(map, path, name)`** — скаляр + конечность.
- **`read_adapter_config(weights_path)`** — `adapter_config.json` рядом с весами; лимит 1 MiB; JSON: `lora_alpha` (число, конечное), `use_rslora` (bool), `alpha_pattern` (object: имя → число).
- **`config_alpha_for(cfg, stem)`** — приоритет alpha_pattern: точное совпадение с stem или stripped-stem, либо суффикс-граница по точке; иначе `cfg.lora_alpha`.

### Публичные функции
- **`strip_prefixes(sv)`** — итеративное снятие префиксов: `base_model.`, `model.`, `language_model.`, `llm.`, `diffusion_model.`, `transformer.`, `unet.`.
- **`parse_layer_key(key, layers, layer, part)`** — префиксы `blk.`/`layers.`; `from_chars` индекса; отбраковка: отрицательный, `>= layers`, пустая часть; возврат `(layer, part)`.
- **`parse_adapter_key(name)`** — таблица суффиксов (в порядке приоритета): `.lora_linear_layer.down/up.weight`, `.lora_down/up.weight`, `.lora_mid.weight`, `.lora_A/B.weight`, `.lora.down/up.weight`, `_lora.down/up.weight`, `.lora_A/B`, `.lora_a/b`, `.lokr_w1_a/w1_b/w2_a/w2_b`, `.lokr_t2`, `.lokr_w1/w2`, `.hada_w1_a/w1_b/w2_a/w2_b`, `.hada_t1/t2`, `.diff_b`, `.diff`, `.dora_scale`, `.lora_magnitude_vector.weight`, `.lora_magnitude_vector`, `.alpha`; затем infix-правила для имён вида `<stem>.<adapter>.lora_A.weight` (adapter — без точек).
- **`AliasTable::resolve(raw_key)`**:
  1. точные алиасы (raw → stripped → stripped+.weight → bare);
  2. глобальные правила по `strip_prefixes(strip_weight_suffix(raw))`;
  3. послойные: `parse_layer_key`; правило по `part`; маска типа слоя (`layer_kinds[il] & layer_mask_bit`); fused-имя (если контейнер совпадает с `fuse_on_gguf/hf` и bundle содержит) → Alias{fused_full, fused_row_offset}; иначе gguf/hf-лист с префиксами `blk.<i>.` / `<hf_prefix>layers.<i>.`.
- **`resolve_scale(map, path, stem, adapter_name, rank, strength)`** — rank > 0, strength конечен; alpha: `<stem>.<adapter>.alpha` → `<stem>.alpha` → метаданные; иначе rank; возврат `strength × alpha / rank`.
- **`rebase(f, old_base, new_base)`** — сдвиг всех указателей (dora_scale + по kind).
- **`hash(f)`** — FNV-1a-подобный хеш: kind, (out_rows, row_offset), (scale, alpha_scale), (strength, dora_input_axis), dora_scale-указатель + поля по kind.
- **`try_slice_factors(src, row_begin, count, dst)`** — срез адаптеров по строкам: пропуск нулевых (strength == 0 или scale == 0 без dora); unsupported (dora или не lora/kron) → false; пересечение `[row_begin, row_begin+count)` с `[row_offset, row_offset+out_rows)`:
  - lora: сдвиг `b` на `rel_lo × rank`;
  - kron: требуется `!swap_halves`, `r2 > 0`, кратность `rel_lo`/`rel_len` по `r2`; сдвиг `w1` на `(rel_lo/r2) × c1`, `r1 = rel_len/r2`;
  - пересчёт `out_rows`/`row_offset` в локальные.
- **`seed_of(key)`** — CRC32 (полином 0xEDB88320, инициализация/финализация 0xFFFFFFFF).

## src/lora/fold.cu (497 строк)

CUDA-реализация фолдинга адаптеров в веса. `seppia::lora`.

### Ядра
- **`tiled_gemm_bf16_kernel(x, w, y, m, n, k)`** — tiled BF16 GEMM (fallback, когда cublasLt-эвристика промахнулась): 32×32 тайл, SMEM-стадия K=16 с паддингом (+1 против 32-way bank conflicts), block (16,16), 256 потоков, 4 аккумулятора на поток (a00/a01/a10/a11), `__syncthreads` на итерацию K-шага; комментарий «0 spills».
- **`mul_bf16_inplace_kernel(a, b, n)`** — поэлементное умножение BF16 (для LoHA: d1 × d2).
- **`kron_strip_kernel(out, w1, w2, r0, m, eff_rows, cols, c1, r2, c2, row_shift)`** — Кронекер-произведение: `out[i] = w1[src_row / r2 × c1 + col / c2] × w2[src_row % r2 × c2 + col % c2]`; `src_row` с учётом `row_shift` (swap_halves: вторая половина строк сначала).
- **`apply_delta_kernel<WeightT>(w, delta, n, scale, aligned_vec4)`** — `w += scale × delta`; vec4-путь (`load_bf16x4`/`store_bf16x4` или float4) при выравнивании; хвост — поэлементно.
- **`apply_dora_row_kernel<WeightT>(w, delta, dora_scale, r0, m, cols, alpha_scale, strength)`** — DoRA по строкам: для каждой строки (blockIdx.x = r): сумма квадратов `v = alpha_scale×delta + w` (block_reduce_sum_256), `inv = dora_scale[r0+r] / norm` (при norm > 1e-12); `w' = w + strength × (v×inv - w)`.
- **`dora_col_norm_accum_kernel<WeightT>(w, delta, col_sq, m, cols, alpha_scale)`** — накопление сумм квадратов по столбцам (blockIdx.x = c; редукция по строкам; атомарного нет — один блок на столбец).
- **`apply_dora_col_kernel<WeightT>(w, delta, col_sq, dora_scale, m, cols, alpha_scale, strength)`** — DoRA по столбцам: `inv = dora_scale[c] / sqrt(col_sq[c])`; та же формула.

### Вспомогательные функции
- `load_weight/store_weight` — bf16/f32-специфичные load/store.
- **`bf16_gemm_nt(x, w, y, m, n, k, ws, ws_bytes, stream)`** — при aligned16 (k%8==0, n%8==0, указатели кратны 16): `kernels::blas::try_bf16_gemm` (NT-раскладка); при промахе — perf-заметка `lora_tiled_gemm` + tiled-ядро.
- **`validate_factor(f, eff_rows, cols)`** — проверки по kind: lora (rank ≥ 1, указатели), kron (r1×r2 == eff_rows, c1×c2 == cols, swap → чётность), loha (4 указателя, r1/r2 ≥ 1), diff (delta ≠ nullptr).
- **`materialize_strip(f, r0, m, eff_rows, cols, d1, d2, blas_ws, blas_ws_bytes, stream)`** — материализация дельта-полосы:
  - lora: `bf16_gemm_nt(b + r0×rank, a, d1, m, cols, rank, ...)`;
  - loha: два GEMM (w1_a×w1_b → d1; w2_a×w2_b → d2) + `mul_bf16_inplace_kernel`;
  - kron: `kron_strip_kernel`;
  - diff: прямой сдвиг указателя delta.

### `fold_impl<WeightT>(w, rows, cols, factors, stream, scratch, scratch_bytes)`
1. пропуск пустых/нулевых факторов (strength == 0 или scale == 0 без dora);
2. валидация среза строк (`row_offset + eff_rows ≤ rows`, иначе `out_of_range`); `validate_factor`; `workspace.include(kind, eff_rows, cols, dora_input_axis)`;
3. рабочая память: внешний scratch; при нехватке — `cuda::Arena` (`workspace.bytes()`); `ArenaSyncGuard` (drain_teardown при исключении);
4. на каждый фактор:
   - blas workspace (4 MiB) для lora/loha, если влезает;
   - col_sq-буфер для DoRA input-axis (cudaMemsetAsync);
   - размер strip: `per_strip = (rem / n_strips) & ~255`; `strip = min(eff_rows, per_strip / row_bytes)` (≥ 1, иначе ошибка);
   - **DoRA input-axis**: два прохода по strip'ам: (1) `dora_col_norm_accum_kernel`; (2) `apply_dora_col_kernel`;
   - иначе по strip'ам: `materialize_strip` → `apply_dora_row_kernel` (при dora_scale) или `apply_delta_kernel` (vec4 при выравнивании `sizeof(WeightT)×4` и delta % 8 == 0);
5. при локальной арене — `cuda::sync_setup(stream)`.

### Публичные функции
- **`read_factors(stack, key, memory, stream, uploader)`** — `factor_bytes` → stage-вектор → `read_factors_host(..., va = memory)` → загрузка на устройство (uploader или cudaMemcpyAsync + sync_setup).
- **`read_moe_factors`** — аналог для MoE-факторов.
- `fold_f32` / `fold_bf16` — делегаты `fold_impl<float>` / `fold_impl<__nv_bfloat16>`.

## src/lora/stack.cpp (764 строки)

Реализация стека адаптеров: парсинг файлов, упаковка факторов, фолдинг bias.

### Анонимный namespace — хелперы
- `swap_halves_vec(v, rows, cols, name)` — чётность строк обязательна; `std::rotate` первой половины во вторую.
- `matmul_f32(a, m, k, b, n, trans_a)` — наивный matmul в double-аккумуляторе.
- `to_bf16_padded(src, sr, sc, dr, dc, swap_halves, name)` — конвертация f32 → bf16 с паддингом строк/столбцов до (dr, dc).
- **`struct PlannedItem`** — план одного адаптера: kind, row_offset, out_rows, in_cols, pad_rank, scale, alpha_scale, strength, dora_input_axis, dora_elems, r1/c1/r2/c2, swap_kron_halves, loha_r1/r2, `const DenseAdapter* entry`.
- `pack_lora_a(src, e, n, pad_rank)` — при наличии `mid`: `eff = mid × down` (matmul) → bf16 с паддингом; иначе — прямой bf16-чтение down с паддингом.
- `pack_kron_w1(src, e, n, swap_now)` — готовый w1 или `w1_a × w1_b`.
- `pack_kron_w2(src, e, n)` — готовый w2, либо `w2_a × w2_b`, либо с t2: `(w2_a × t2ᵀ) × w2_b`.
- `pack_loha_wa(src, wa_name, t_name, out_rows, rank, swap_halves)` — с t: `wa × tᵀ`; иначе прямой рид.
- `read_dora(src, e)` — dora-вектор; при swap_up_halves (не input-axis) — swap-половин.
- **`tensor_is_all_zero(src, name)`** — быстрый путь по битам: f32 — `(bits & 0x7FFFFFFF) == 0` (нуль и -0.0); f16/bf16 — `(bits & 0x7FFF) == 0`; иначе — поэлементно через read_f32 (NaN считается ненулевым).
- **`is_zero_delta_dense(src, e)`** — все ли входные тензоры адаптера нулевые (по kind; dora-адаптеры никогда).
- `is_active_entry(entry)` — strength ≠ 0 и (dora или scale ≠ 0).

### detail
- **`SourceFile::raw_bf16_if_exact(name, dr, dc, swap_halves)`** — если тензор уже bf16 Exact-формата: GGUF — (dc, dr) или (dc×dr свёрнутые) или 1×dc при dr == 1; safetensors — (dr, dc) или (dr×dc → 3D); иначе nullptr.
- **`SourceFile::read_bf16_2d(name, sr, sc, dr, dc, swap_halves)`** — bf16-чтение: точный формат → memcpy (построчно при паддинге); иначе read_f32 → to_bf16_padded; опциональный swap-половин.

### Stack::Impl
`{vector<SourceFile> sources; unordered_map<string, Target> by_target; unordered_map<string, vector<BiasEntry>> bias_by_target}`; `Target = {Linear linear; vector<Entry> entries}`.

### Функции модуля
- **`plan_target(stack, key)`** — по stripped-ключу: активные dense-адаптеры; `pad_rank = align_up(rank, 8)` при lora и `in_cols % 8 == 0`; `swap_kron_halves` при kron + swap_up_halves + нечётный r1.
- **`struct FactorPack`** — упаковка факторов в bump-арену: `cursor = Bump::measure()` (измерение) или `Bump::over(host, bytes)` (запись); `base` — VA-база; `put<T>(count, build, raw)` — аллокация + memcpy (или raw-указатель), возврат VA-адреса (`base + offset`); `view(src, name, sr, sc, dr, dc, swap)` — точный bf16 или чтение+конверсия.
- **`pack_dense(stack, items, pack)`** — для каждого плана: dora-вектор (если dora_elems > 0); FactorMeta; по kind:
  - lora: `a` (mid-умножение или view с паддингом), `b` (view с swap);
  - kron: w1 (swap при чётном r1), w2;
  - loha: w1_a/w2_a (с t-умножением или view), w1_b/w2_b;
  - diff: delta;
  - `Factors::make_*` с VA-указателями.
- **`pack_experts(stack, key, pack)`** — MoE-адаптеры: a = t_down (a_experts × rank, in_cols), b = t_up (b_experts × out_rows, rank); `MoeFactors`.
- **`open(files, linears, aliases)`**:
  1. индекс linears по ключам;
  2. на каждый файл: проверка конечности strength; `parse_adapter_file`;
  3. детекция «нулевых» адаптеров (is_zero_delta_dense / нулевые t_down/t_up) → scale = 0 (отключение);
  4. группировка по target (первый запись Linear); bias-записи отдельно;
  5. sources + stats; лог «loaded N adapter(s); skipped M unmatched tensor(s) (X% of params)» при пропусках.
- **`factor_layout(stack)`** — resident_bytes = сумма MoE-байтов; stage_bytes = max dense-байтов по target'ам.
- `active_linear(stack, key)` — есть ли активный адаптер на цели.
- `has_bias_entries(stack, key)` — активный bias?
- `matched_targets(stack)` — отсортированный уникальный список целей с активными адаптерами/bias.
- `verify_all_applied(stack, applied, context)` — SEPPIA_CHECK: все ли matched-цели фолднуты (до 8 имён в сообщении).
- **`fold_layout(stack, key, supplied_scratch)`** — plan_target → FoldWorkspace.include по каждому → FactorPack + pack_dense → `{pack.bytes(), workspace.bytes(supplied)}`.
- `factor_bytes` — делегат.
- **`read_factors_host(stack, key, host_dst, va_base)`** — два прохода: измерение (Bump::measure) и запись (Bump::over(host_dst)).
- `read_host` — HostFactors (storage + items).
- `moe_factor_bytes` / `read_moe_factors_host` — аналогично для MoE.
- **`fold_bias(stack, key, host_bias)`** — для каждого bias-записи: валидация среза; read_f32; swap при необходимости; `host_bias[row_offset + i] += strength × vals[i]`.
- **`hash_file_contents(h, path)`** — размер + Checksum64 по содержимому (16 KiB буфер).
- **`hash_files(seed, loras)`** — для каждого файла (strength ≠ 0): хеш пути + strength + хеш содержимого (adapter_model.safetensors или директория → этот файл) + adapter_config.json (если есть).

## src/lora/stack_parse.cpp (974 строки)

Парсинг файлов адаптеров (safetensors и GGUF). `seppia::lora::detail`.

### Анонимный namespace — валидация и разрешение целей
- `k_role_count = dora_scale + 1`; `role_idx(r)`.
- `is_adapter_storage(s)` — f32/f16/bf16/fp8_e4m3; `is_gguf_float_storage(s)` — f32/f16/bf16.
- **`check_finite_raw(where, name, data, numel, storage)`** — битовая проверка на Inf/NaN: f32 (маска 0x7F800000), bf16 (0x7F80), f16 (0x7C00), fp8_e4m3 (0x7F).
- `check_finite_st(where, map, name)` — обёртка для safetensors.
- `format_shape(shape)` — «[d0, d1, ...]».
- `dot_to_under(sv)` — точки → подчёркивания.
- **`struct TargetMatch {const Linear* linear; int row_offset; bool swap_up_halves; bool from_alias}`**.
- **`struct StemGroup`** — `{TargetMatch target; string adapter_name; array<string, k_role_count> tensors; string peft_alpha}` + `has(role)/at(role)`.
- **`check_out_rows(where, actual, lin, row_offset, from_alias)`** — alias: срез должен помещаться в `[0, lin.rows)`; иначе — точное совпадение или «prefix» (base_rows при partial-загрузке).
- `check_2d_storage(where, name, v)` — dtype адаптера + 2-D форма.
- `check_tucker_1x1(where, name, v)` — 2-D или 4-D [r_a, r_b, 1, 1].
- `is_overlay_tensor(name, by_key)` — тензор модели, перезаписываемый адAPTER-файлом (суффиксы .weight/.weight_scale/.comfy_quant).
- `lookup_linear(by_key, key)` — точный ключ, затем stripped.
- **`resolve_target(raw_stem, by_key, aliases)`** — canonical → linear; затем raw; затем AliasTable::resolve (canonical и raw) → TargetMatch{lin, row_offset, swap_up_halves, from_alias = true}.
- `record_skip(st, name, numel)` — счётчики пропусков (до 3 примеров).
- **`validate_dora(where, map, name, out_rows, in_cols, input_axis, elems)`** — форма [out_rows] / [out_rows, 1] / [out_rows,1,1,1] → output-axis; [1, in_cols] → input-axis; конечность всех значений.
- `check_3d_storage(where, name, v)` — 3-D [experts, rows, cols].
- **`parse_moe_lora_entry(where, map, g, lin, tensor_alpha, cfg_alpha, meta_alpha, use_rslora, file_idx, strength)`**:
  1. пара down/up обязательна; 3-D-формы; experts == lin.experts или 1;
  2. запрет lora_mid/DoRA/swap для 3-D;
  3. rank_in == rank_out; `check_out_rows`;
  4. alpha-приоритет: tensor → cfg → meta → rank; rsLoRA: знаменатель sqrt(rank);
  5. `MoeAdapter` + проверка конечности тензоров.
- **`parse_lora_entry(...)`** — аналогично для dense: 2-D-формы; lora_mid (Tucker 1×1) согласован с рангами; rank_in == rank_out без mid; alpha_scale/scale; LoraNames.
- **`parse_kron_entry(...)`** — LoKr: строгая взаимоисключаемость w1 (direct XOR decomposed) и w2 (direct XOR decomposed); decomposed-требования (w1_a+w1_b, w2_a+w2_b, опц. t2 с проверкой форм); `c1 × c2 == lin.cols`; `r1 × r2 ≤ lin.rows`; чётность при swap; alpha_scale = tensor_alpha / dim (dim — внутреннее ранговое измерение).
- **`parse_loha_entry(...)`** — LoHa: все четыре w-тензора; t1/t2 парно (Tucker); формы: w1a[out_rows, r1], w1b[r1, cols], w2a[out_rows, r2], w2b[r2, cols]; alpha_scale = tensor_alpha / loha_r1.
- `resolve_adapter_path(path)` — директория → `adapter_model.safetensors`.
- `read_gguf_alpha(gf, path)` — KV `adapter.lora.alpha` (f64/i64/u64); конечность и ≥ 0.

### parse_gguf_file
1. открытие GGUF; проверка `general.type == adapter`, `adapter.type == lora`; сверка `general.architecture` с `aliases->expected_arch`;
2. alpha из GGUF;
3. обход тензоров: суффиксы `.lora_a`/`.lora_b` → StemGroup по stem; overlay-тензоры — пропуск (claimed_by_overlay); прочее — skip;
4. для каждой группы: complete pair; float-хранилище; формы (MoE: 3-D [cols, rank, experts] / [rank, rows, experts]; dense: [cols, rank] или [cols]; lora_b [rank, rows] или [rows]); rank_a == rank_b; cols == lin.cols; check_out_rows; finite-проверки;
5. построение MoeAdapter или DenseAdapter (alpha_scale = alpha/rank при alpha > 0);
6. при нуле совпадений и нет overlay — ошибка «0 adapter tensors matched».

### parse_safetensors_file
1. открытие safetensors; `read_adapter_config`; `metadata_alpha`;
2. обход тензоров: `parse_adapter_key`; alpha-тензоры — отдельно; overlay — пропуск; stem-группировка; проверка конфликтов PEFT-имён и дублей ролей;
3. привязка alpha-тензоров к группам (прямая или через `<base>.<adapter>`); orphaned `.alpha` на совпавшей линии — ошибка;
4. для каждой группы: детекция семейства (lora/kron/loha/diff/diff_b); не более одного семейства + diff_b; orphaned-проверки;
5. alpha: peft_alpha → tensor alpha → cfg_alpha → meta_alpha → rank;
6. построение адаптера (MoE при experts > 0 — только LoRA); dora_scale + validate_dora; finite-проверки всех тенёров через visit по names;
7. diff_b (bias): 1-D float/FP8; check_out_rows; чётность при swap; BiasEntry;
8. статистика matched/skipped; ошибка при нуле совпадений без overlay.

### Публичные функции
- `join_samples(samples)` — «a, b, c».
- **`index_linears(linears)`** — карта ключ → Linear с дублями: полный ключ, stripped, stripped-stem, а также псевдонимы LoRA-экосистем: `lora_unet_<under>`, `lycoris_<under>`, `lora_transformer_<under>` (точки → `_`).
- **`parse_adapter_file(file_idx, file, by_key, aliases)`** — fault-точка `lora_load_oom`; resolve пути; GGUF → parse_gguf_file; иначе parse_safetensors_file.

