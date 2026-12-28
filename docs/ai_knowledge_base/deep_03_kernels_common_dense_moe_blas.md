# deep_03 — kernels: common / dense / moe / blas

Полный пофайловый разбор `src/kernels/common/` (23 файла), `src/kernels/dense/` (42), `src/kernels/moe/` (41), `src/kernels/blas/` (2). Каждый файл — заголовок `## <путь>`; для каждой структуры/функции/ядра — сигнатура, входы/выходы, пошаговый алгоритм, вызываемые функции, аллокации/копирования/синхронизации, математика и битовые операции.

## src/kernels/blas/blas.h (51 строк)

Интерфейс cuBLAS/cuBLASLt-обёрток. `seppia::kernels::blas`.

- `k_default_workspace_bytes = 32 MiB`.
- `void prewarm(int device_id, Stream stream = nullptr)` — прогрев библиотек/контекста устройства.
- `void bf16_gemm(x, ldx, w, ldw, y, ldy, y_f32, m, n, k, workspace, workspace_bytes, stream, path = heuristic, sms = 0)` — BF16 GEMM (без возврата статуса; x: m×k с ведущим ldx, w: n×k, y: m×n; `y_f32` — выход F32 или BF16).
- `bool try_bf16_gemm(..., trans_w = true, path, sms)` — попытка BF16 GEMM; false, если эвристика не нашла алгоритм.
- `bool fp8_gemm(x_fp8, ldx, w_fp8, ldw, y, ldy, y_f32, m, n, k, fast_accum, workspace, workspace_bytes, stream, path, sms)` — FP8 (E4M3) GEMM.
- `bool int8_gemm(x_i8, ldx, w_i8, ldw, y_i32, ldy, m, n, k, workspace, workspace_bytes, stream, path, sms)` — INT8 GEMM с INT32-выходом.
- `bool supports_mxfp8_gemm(device_id = -1)` / `bool mxfp8_gemm(x_fp8, x_scales_swz, ldx, w_fp8, w_scales_swz, ldw, y_bf16, ldy, m, n, k, workspace, workspace_bytes, stream)` — block-scaled MXFP8 (скейлы E8M0 в swizzled-раскладке).
- `bool supports_nvfp4_gemm(device_id = -1)` / `bool nvfp4_gemm(x_fp4, x_scales_swz, ldx, w_fp4, w_scales_swz, ldw, y_bf16, ldy, m, n, k, alpha_scale, workspace, workspace_bytes, stream)` — NVFP4 GEMM (FP4-коды + FP8-скейлы + глобальный alpha_scale).
- `void f32_gemm_strided_batched(a, lda, stride_a, trans_a, b, ldb, stride_b, trans_b, c, ldc, stride_c, m, n, k, batch_count, alpha, beta, allow_tf32, workspace, workspace_bytes, stream)` — batched F32 GEMM (cublasGemmStridedBatchedEx).

## src/kernels/common/arch.cuh (30 строк)

Архитектурные макросы:

- `SEPPIA_HAS_SM120_FAMILY` — 1, если компилируемся под SM120/SM121 family-specific (`__CUDA_ARCH_FEAT_SM120_ALL`/`SM121_ALL` или `__CUDA_ARCH_FAMILY_SPECIFIC__ ∈ [1200, 1300)`).
- `SEPPIA_HAS_BLACKWELL_CVT` — 1 для Blackwell-семейства (SM120 family или `__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000`, включая SM100).
- `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT` — Blackwell + CUDA ≥ 13.1 (аппаратный конвертер E2M1 (FP4) ↔ BF16).
- `SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT` — Blackwell + CUDA ≥ 13.2 (аппаратный конвертер FP8 ↔ BF16).

## src/kernels/common/atomic.cuh (32 строки)

Device-атомники с acquire-release-семантикой:

- **`atom_add_acq_rel_gpu(uint32_t* p, uint32_t val)`** — inline PTX `atom.acq_rel.gpu.global.add.u32`; возвращает старое значение; память-барьер не нужен: атомик с acquire-release упорядочивает записи продюсера перед L2-чтением консьюмера.
- **`splitk_arrive_last_u32(uint32_t* split_done, int tile_idx, int arrivals)`** — ticket-счётчик прихода CTAs в split-K: `atom.add.acq_rel.gpu.global.u32` по `split_done[tile_idx]`; `is_last = (ticket == arrivals - 1)`; если последний — сброс счётчика через `__stcg` (streaming cache global store); возврат флага «последний».

## src/kernels/common/attr_cache.h (130 строк)

Кэш атрибутов ядер (dynamic SMEM / carveout / non-portable cluster) — чтобы не дёргать driver-вызовы на каждый запуск:

- `k_max_cuda_devices = 64`; `enum class KernelAttrKind : uint8_t { max_dynamic_smem, preferred_carveout, non_portable_cluster }`.
- detail: `k_attr_cache_slots = 1024`; `k_carveout_default = -1`; `k_carveout_unset = -2`; упаковка state: бит 31 — cluster-флаг, младшие 31 бит — carveout+2 (`k_carveout_mask`).
- **`struct KernelAttrSlot`** (16 байт, lock-free): `atomic<const void*> fn`; `atomic<uint32_t> smem`; `atomic<uint32_t> state`.
- **`template<slots, max_devices> class KernelAttrCache`**:
  - `configure(dev, kernel, smem_bytes, carveout, non_portable_cluster, set_attr)`:
    1. вычисление `want_smem` (smem+1 или 0), `want_carveout` (carveout+2 в mask-диапазоне, иначе 0); если ничего не задавать — выход;
    2. fast path без блокировки: поиск слота; если smem уже ≥ want, carveout совпадает, cluster-бит установлен — выход;
    3. под мьютексом: повторный поиск/вставка слота; `need_smem/need_carveout/need_cluster`; вызовы `set_attr(dev, kernel, kind, value)`; обновление атомиков (release).
  - `find_slot(dev, kernel, insert)` — открытая адресация: хеш `(addr >> 4) ^ (addr >> 13) ^ (addr >> 22)` & mask; линейный probing до k_slots; при insert — запись fn (release);
  - таблица `table_[max_devices][slots]` + мьютекс.

## src/kernels/blas/blas.cpp (1123 строки)

Реализация cuBLASLt-обёрток. `seppia::kernels::blas`.

### Анонимный namespace — инфраструктура
- Константы: `k_max_cached_algos = 1024`; `k_pinned_algo_id = 21` (algorithm ID «pinned»-тактики); `k_pinned_min_k = 1024`; `k_heuristic_candidates = 16`.
- `enum class BlockScaleMode : uint8_t { none, mxfp8_vec32, nvfp4_vec16 }`.
- `check(status, what)` — бросок при неуспешном cublasStatus_t.
- **`handle(device_id)`** — ленивый per-device `cublasLtHandle_t`:
  - статическая карта device→handle под мьютексом; деструктор уничтожает все хендлы (с NothrowDeviceGuard);
  - при создании: `DeviceGuard`; `CaptureRelaxedGuard` (перевод stream-capture в Relaxed-режим на время создания, иначе restore);
  - создание через `cuda::memory_ledger().opaque(...)` — учёт в admission-леджере; `CUBLAS_STATUS_ALLOC_FAILED` → `admission::Exhausted(device, "cublasLtCreate")`.
- **`struct Gemm`** — полное описание GEMM: w/x/y-указатели, w_scales/x_scales, m/n/k, ab_type/cd_type (по умолчанию CUDA_R_16BF), compute (COMPUTE_32F), ldw/ldx/ldy, workspace, alpha = 1, fast_accum, trans_w = true, block_scale, gemm_path, sms.
- **`struct Int8Pin {tile, stages, valid}`** — закреплённая INT8-тактика для SM86.
- `device_cc(device)` — thread_local-кэш compute capability (16 устройств).
- `tile_grid_count(m, n, tm, tn)` — число тайлов сетки.
- **`pick_sm86_int8_pin(g)`** — для SM86 + INT8 + k ≥ 1024: выбор tile/stages по размеру M/N и заполнению сетки относительно половины SM: 128×128/64×5 → 128×64/64×6 → 64×64/128×5.
- **`struct Descs`** — RAII-набор cublasLt-дескрипторов (op, w/x/y layouts, preference); move-only; `reset()` уничтожает в обратном порядке.
- **`struct AlgoKey`** + FNV-хеш — ключ кэша алгоритма (device, m/n/k, ldw/ldx/ldy, типы, compute, workspace, fast_accum, want_pinned, trans_w, block_scale).
- `struct CachedAlgo {found, used_pinned, algo, descs}`.
- **`struct RefAlgoKey`** + хеш — ключ «эталонного» алгоритма (device, n, k, ld*, типы, fast_accum, trans_w, prefer_fp8_pin) — без M (алгоритм подбирается при M = 128 и переиспользуется).
- `is_streamk_algo(algo)` — SPLITK_NUM < 0 (stream-K тактика).
- **`pick_first_non_streamk(picks, found, max_ws, out, fell_back)`** — первый валидный не-stream-K алгоритм; если все stream-K — первый валидный с флагом fallback.
- `pick_fp8_tile_candidate(picks, found, ws, out)` — поиск тактики TILE_128x128 + STAGES_64x3 (FP8-пин).
- **`lookup_ref_algo(lt, device, g, d, ldw, ldx, ldy, prefer_fp8_pin)`** — кэш эталонных алгоритмов:
  - `k_ref_m = 128`; если M == 128 — используются существующие layouts; иначе временные layouts (k × 128);
  - эвристика с 16 кандидатами; при prefer_fp8_pin — попытка FP8-пина; иначе первый не-stream-K;
  - кэш с лимитом 1024 (при переполнении — полная очистка).
- **`struct BatchedF32Key`** + хеш — ключ batched F32 GEMM; **`build_batched_f32_descs(key, compute, d)`** — построение описаний (TRANSA/TRANSB с перестановкой A↔B, layouts с BATCH_COUNT и STRIDED_BATCH_OFFSET).
- **`try_pinned_algo(h, d, compute, scale_type, ab, cd, tile, stages, ws, out)`** — принудительная инициализация алгоритма ID 21 (`cublasLtMatmulAlgoInit`), установка TILE/STAGES/SPLITK=1/REDUCTION_NONE/SWIZZLE=0/CUSTOM=0, проверка `AlgoCheck` + workspace.
- **`qualifies_for_pinned(g, ldw, ldx, ldy)`** — условия pinned-пути: trans_w, gemm_path == pinned_algo, k ≥ 1024; FP8: m ≥ 128, n ≥ 256; BF16: cd BF16 + кратность 8 всем ld; INT8: кратность 16 (k, ldw, ldx) и 4 (n, ldy); сетка > половины SM (или sms не задан).
- **`build_descs(g, d, ldw, ldx, ldy)`**:
  - scale_type = 32I для COMPUTE_32I, иначе 32F;
  - TRANSA = trans_w ? T : N; TRANSB = N;
  - block-scale (CUDA ≥ 12.8): A_SCALE_MODE/B_SCALE_MODE = VEC16_UE4M3 (nvfp4) или VEC32_UE8M0 (mxfp8) + A/B_SCALE_POINTER (w_scales/x_scales);
  - иначе FP8: FAST_ACCUM-атрибут;
  - layouts: W (trans ? k×n : n×k, ldw), X (k×m, ldx), Y (n×m, ldy).
- **`select_algo(device, cc, g, d, ldw, ldx, ldy, ws, want_pinned, sm86_pin)`** — выбор алгоритма:
  1. pinned-путь: BF16 → try_pinned_algo(128x128, 32x5); INT8 → tile из sm86_pin; при отказе — perf-счётчик `prefill_gemm_pin.hit(false, "algo_check_rejected")`;
  2. preference: workspace + reduction-mask; `fp8_no_splitk` (cc ≥ 89, FP8, без block-scale) — split-K меняетусечение K-аккумуляции → запрещён; `lock_ref_algo` (BF16 или fp8_no_splitk): workspace = 0, reduction NONE;
  3. ref-алгоритм (lookup_ref_algo): при M == 128 — сразу; иначе AlgoCheck;
  4. эвристика: 16 кандидатов при lock_ref/scan_fp8/scan_nvfp4/scan_mxfp8, иначе 1;
  5. fallback-цепочка: FP8 без алгоритма → workspace + reduction-mask (perf `cublaslt_fp8_splitk_fallback`); BF16 → COMPUTE_TYPE-reduction, затем полный mask (perf `cublaslt_reduction_fallback`);
  6. выбор из кандидатов: scan_fp8 → FP8-пин; scan_nvfp4 → первый валидный; scan_mxfp8 → не-stream-K (иначе perf `cublaslt_mxfp8_streamk_fallback`); lock_ref → не-stream-K; иначе picks[0].
- **`run_gemm(g, stream)`** — ядро запуска:
  1. нулевые dims → true; проверки указателей;
  2. effective ld (ldw/ldx/ldy по умолчанию);
  3. `device_cc`; block-scale при cc < 120 → false;
  4. SM86 INT8-пин; `want_pinned` (без block-scale, cc < 120, qualifies или sm86_pin);
  5. thread_local-кэш `AlgoKey → CachedAlgo` (лимит 1024): при промахе — build_descs + select_algo; сохранение descs в кэш;
  6. при block-scale — обновление scale-указателей в закэшированном op ( CUDA ≥ 12.8);
  7. alpha/beta: f32 (alpha = g.alpha, beta = 0) или i32 (1/0);
  8. `cublasLtMatmul(handle, op, alpha, w, W, x, X, beta, y, Y, y, Y, algo, workspace, ws, stream)`.
- **`probe_block_scaled_gemm(device_id, mode)`** — поддержка block-scaled GEMM:
  - кэш probe по (device, mode); только CUDA ≥ 12.8 и cc ≥ 120;
  - тестовый запуск: 128×16×128, dummy-скейлы, ab_type = E2M1 (nvfp4) или E4M3 (mxfp8), scale mode VEC16_UE4M3/VEC32_UE8M0;
  - `AlgoGetHeuristic` с 1 кандидатом; supported = успех + found > 0 + state SUCCESS.

### Публичные функции
- **`prewarm(device_id, stream)`** — однократный прогрев устройства: проверка драйвера; дедуп по множеством; DeviceGuard; локальный stream при отсутствии; 16×16 BF16-матрицы + 1 MiB workspace; zero + try_bf16_gemm + sync_setup.
- **`try_bf16_gemm`** — делегат run_gemm (BF16, compute 32F, cd = F32 если y_f32).
- **`bf16_gemm`** — try_bf16_gemm(trans_w = true) + throw при отсутствии алгоритма.
- **`fp8_gemm`** — E4M3, compute 32F, fast_accum-флаг.
- **`int8_gemm`** — CUDA_R_8I / CUDA_R_32I, compute 32I.
- `supports_mxfp8_gemm` / `mxfp8_gemm` — block-scale VEC32_UE8M0; требования: скейлы != nullptr, m/n кратны 16, k кратен 32; выход BF16.
- `supports_nvfp4_gemm` / `nvfp4_gemm` — VEC16_UE4M3; требования: указатели, finite alpha_scale, m/n кратны 16, k кратен 32, ld ≥ соответствующих dims; alpha = alpha_scale.
- **`f32_gemm_strided_batched`** — batched F32:
  1. effective lda/ldb/ldc;
  2. thread_local-кэш по BatchedF32Key: построение описаний + preference + эвристика (1 кандидат); primary = TF32 (при allow_tf32) или 32F; fallback: без workspace; затем TF32→32F (perf `cublaslt_tf32_fallback`);
  3. `cublasLtMatmul` с перестановкой (b как A-операнд из-за column-major-инверсии): alpha/beta как есть.

## src/kernels/common/convert.cuh (369 строк)

Конверсии и упаковка числовых форматов (device-инлайны). `seppia::kernels`.

- `k_int8_sm_unit = 64.0f` — квантовый шаг INT8 по умолчанию.
- `to_f32(float/__nv_bfloat16/__half)` — перегруженные расширения в F32.
- `bf16_lo_to_f32(u)` / `bf16_hi_to_f32(u)` — нижние/верхние 16 бит слова как BF16 (`u << 16` / `u & 0xFFFF0000`).
- `bf16_bits_to_f32(u16)`, `f32_to_bf16_bits(x)` (`__float2bfloat16_rn`), `round_bf16(x)`.
- `squared_relu_tanh_act(x, clamp)` — активация: round_bf16 → при x ≤ 0 → 0; иначе `t = clamp·tanh(x/clamp)` (или t = x при clamp ≤ 0); результат `r²`; NaN сквозной.
- `pack_bf16x2(lo, hi)` — упаковка двух F32 в BF16×2 (`__floats2bfloat162_rn`).
- `load_bf16x4` (3 перегрузки: из `uint16_t*`, `__nv_bfloat16*` → float4/массив) — чтение 8 байт как uint2, поэлементный lo/hi-разбор.
- `store_bf16x4` (4 перегрузки) — запись 8 байт uint2 из 4 F32.
- `unpack_bf16x8(uint4, out[8])` — распаковка 16 байт в 8 F32.
- `pack_f16x2` / `unpack_f16x2` / `load_f16x4` / `store_f16x4` — аналогично для FP16; `clamped_f16x2(lo, hi)` — клип в ±65504 перед паковкой.
- `bf16x2_to_f16x2(u)` / `bf16x2_to_f16x2_clamped(u)` — BF16×2 → FP16×2.
- `f32_to_i8_byte(v, inv_s)` — квантование F32 → INT8-байт (round по `inv_s`); `f32x4_to_i8x4` — 4 значения в слово.
- `i8_sm_lo_to_bf16x2(word)` / `i8_sm_hi_to_bf16x2(word)` — INT8 (lower/upper байты) → BF16×2 через масштаб `1/64`.
- `i8_sm_word_to_i8x4(word)` — распаковка слова в 4 INT8.
- `unpack_i8_sm_x16(uint4, out[16])` — 16 INT8 → F32.
- `lop3_and_or(a, b, c)` — PTX `lop3.b32` с truth-table `0xCA` ((A&B)|C) в одном инструкции.
- `ex2_approx_ftz(x)` — `ex2.approx.ftz.f32` (аппроксимация 2^x).
- `sincos_cody_waite(angle, &s, &c)` — sin/cos с редукцией аргумента по Коуди–Уэйту.
- `sigmoid_f32(x)`, `silu_f32(x)` (через ex2), `gelu_tanh_f32(x)`, `gelu_exact_f32(x)` (erf), `softplus_f32(x)`.
- `dot4(float4, float4)` — скалярное произведение.
- `pick4(p[4], t)` — выбор указателя по индексу (для multi-head адресации).
- `lane_group_mask<k_lanes>()` — маска lanes группы (для subwarp-редукций).
- `group_reduce_sum<k_lanes>(v)` — редукция внутри группы lanes через `__shfl_xor_sync`.
- `warp_reduce_sum/max(v)` — 5-шаговое `__shfl_down_sync` (полный варп).
- `half_warp_reduce_sum(v)` — 4-шаговый вариант (16 lanes).
- `block_reduce_sum<kMaxThreads>(v, smem)` — варп-редукция + межварповая через shared memory + финальная варп-редукция.
- `block_reduce_sum_256` / `block_reduce_max_256` — specialize-варианты под 256 потоков (smem на 8 варпов).
- `float_order_key(f)` — монотонный битовый ключ F32 (для сортировки/аргмакса по битам).
- `pack_argmax(score, index)` — упаковка (score-ключ, индекс) в uint64; `unpack_argmax_index`.
- `fwht128(x[4], lane)` — быстрый хэммингов преобразованной функции (WHT) по 4 регистрам на lane (для Hadamard-оподобных редукций).

## src/kernels/common/dispatch.cuh (176 строк)

Host-обвязка запуска ядер: атрибуты, сетки, булевы диспетчеры. `seppia::kernels` / `detail`.

- `StreamCaptureModeGuard` — RAII-обмен режима stream-capture (`cudaThreadExchangeStreamCaptureMode`), восстановление в деструкторе.
- `apply_cuda_kernel_attr(dev, kernel, kind, value)` — установка атрибута ядра (`MaxDynamicSharedMemorySize` / `PreferredSharedMemoryCarveout` / `NonPortableClusterSizeAllowed`) с обработкой ошибки.
- **`configure_kernel_attrs(kernel, smem_bytes, carveout)`** — пакетная настройка через `KernelAttrCache` (кэш атрибутов, чтобы не дёргать драйвер на каждом запуске); `smem_bytes < 0` — не трогать SMEM, `carveout < 0` — не трогать carveout.
- `dispatch_m_step<k_cur, k_max>(m, msg, fn)` — рекурсивный компайт-тайм обход M от k_cur до k_max (call-фрейм на каждый шаг) с сообщением об ошибке.
- `bool_pack_step` / `dispatch_bool(flag, fn)` / `for_bools(fn, bs...)` — компайт-тайм обход булевых параметров (избегание runtime-branch по флагам типа `enable_pdl`).
- `blocks_for(items, per_block)` — число блоков сетки: `(items + per_block - 1) / per_block`.
- **`pick_persistent_grid(total_tasks, tasks_per_cta, sms, waves = 4)`** — constexpr-выбор размера persistent-сетки: `ceil(total_tasks / (tasks_per_cta × waves × sms))`-подобная формула, ограниченная сверху числом задач; static_assert-проверки (например, `pick_persistent_grid(9216, 8, 82, 4) == 328`).
- `has_high_tail(total, rows_per_cta, sms)` — «хвост» сетки: последний блок существенно неполный (проблема балансировки).
- `set_dynamic_smem_once(kernel, smem_bytes, max_carveout)` — однократная установка dynamic SMEM (+опционально carveout MaxShared); проверка int-диапазона.
- `set_smem_carveout_once(kernel, carveout)` — однократная установка carveout.
- `set_non_portable_cluster_once(kernel)` — флаг non-portable cluster (для кластеров > portable size).
- Шаблонные перегрузки `<Kernel*>` — делегаты на `const void*`-версии.

## src/kernels/common/exl3_device.cuh (262 строки)

Device-декодирование EXL3 (3-битные коды + MCG-перемешивание, стиль exllamav3). `seppia::kernels::exl3`.

- `k_had_scale = 0.08838834764831845f` — масштаб Хэдамара (1/√128 ≈ normalize).
- `k_mcg_mult = 0xCBAC1FED` — множитель MCG (murmurchain-style) хеш-перемешивания.
- `is_supported_bits(bits)` — 2/3/4/6/8 допустимые битрейты; `is_supported_moe_bits` — 2/3/4 для MoE.
- `tile_words<K>()` — constexpr: число 32-битных слов на тайл при K ∈ {2,3,4,6,8} бит: `8·K`.
- **`lop3_mcg(x)`** — PTX `lop3.b32` с truth table `0x6A` = `(A & B) ^ C`: `(x & 0x8FFF8FFF) ^ 0x3B603B60` — маска/скрэмбл битов кодов.
- **`decode_mcg2(s0, s1)`** — декодирование двух 16-битных кодов: умножение на `k_mcg_mult`, `lop3_mcg`, перестановка байт `__byte_perm(0x5410/0x7632)`, сложение `__hadd2` (FP16×2) → 32-битное слово BF16-пары.
- `decode_k2_mcg_word(comb, b0[2], b1[2])` — распаковка 16-битного комбинированного слова на 8 полей по 2 бита (сдвиги 14/12/10/8/6/4/2/0) и декодирование 4×decode_mcg2.
- `decode_k3_mcg_words(v_lo, v_hi, b0, b1)` — распаковка 3-битных полей через `__funnelshift_r` (сдвиги 21/18/15/12/9/6/3) из двух слов.
- `decode_k4_mcg_words(a, b, b0, b1)` — 4-битные поля из двух слов;
- `decode_k6_mcg_words(v_lo, v_hi, b0, b1)` — 6-битные поля;
- `decode_k8_mcg_words(u0, u1, u2, b0, b1)` — 8-битные поля из трёх слов.
- **`ldg_decode_mcg<K>(tile, lane, b0, b1)`** — загрузка тайла из global memory (`__ldg`) и декодирование по K-битам на lane;
- **`smem_decode_mcg<K>(tile, lane, b0, b1)`** — то же из shared memory (выравнивание/сдвиги под K ∈ {2,3,4,6,8}; для K=6 — funnelshift-комбинация `tile[wb+1]/tile[wb]`, для K=8 — три слова `tile[(2·lane+63)&63]`, `tile[2·lane]`, `tile[2·lane+1]`).
- `store_f32x4(p, v[4])` — запись float4.
- `finish_had_out(v[4], lane, svh, bias, col)` — финализация EXL3-выхода: `fwht128(v, lane)` (внутри варпа) → умножение на `k_had_scale × sv[j]` (load_f16x4 из `svh + col`) → опциональное добавление bias.

## src/kernels/common/fp8x.cuh (195 строк)

Пакетные FP8 E4M3 ↔ FP16/BF16 конверсии. `seppia::kernels::fp8x`.

- **`e4m3x2_to_f16x2_sw(u)`** — программный путь: `__byte_perm(0x4140)` раскладывает два E4M3 в FP16-подобные биты; `(w << 7) & 0x3F803F80 | (w << 8) & 0x80008000` — перенос экспоненты (E4M3 bias 7 → FP16 bias 15, масштаб 2^-8); умножение на 2^8 (`0x5C00`); NaN-коррекция `0x7F/0xFF → qNaN` через `(raw & 0x7FFF7FFF + 0x20802080) & 0x80008000`.
- **`e4m3x2_to_f16x2(u)`** — на `__CUDA_ARCH__ >= 890` аппаратный `cvt.rn.f16x2.e4m3x2`; иначе SWAR-путь.
- **`f16x2_e4m3_to_bf16x2(h)`** — FP16 (из E4M3) → BF16×2: знак/мантисса/экспонента разнесены; SWAR-сдвиги с bias-коррекцией `(m << 3) - m`; все 14 субнормальных E4M3 и qNaN сохраняются.
- **`e4m3x2_to_bf16x2_sw(u)`** — полностью программный путь inline PTX: `prmt.b32` раскладка, сдвиги, `fma.rn.bf16x2` масштабирование на 2^120, детекция NaN-порога `0x43E0`.
- **`e4m3x2_to_bf16x2(u)`** — три пути: Blackwell `SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT` → `cvt.rn.bf16x2.e4m3x2`; sm_120 без конвертера → `f16x2_e4m3_to_bf16x2(e4m3x2_to_f16x2(u))` (удерживает 72-регистровый бюджет `moe_down_16_4wred_kernel` без spills); иначе SWAR.
- `e4m3x2_to_f32x2(u16)` — E4M3×2 → F32×2 (через FP16).
- `unpack_e4m3x4(u32, out[4])` — четыре E4M3 → четыре F32; `unpack_e4m3x16(uint4, out[16])` — шестнадцать.
- **Квантование F32 → E4M3**: `f32x2_to_e4m3x2_sw(lo, hi)` — программный SWAR-путь (round-to-nearest, насыщение); `f32_to_e4m3(x)` — одиночный; `f32x2_to_e4m3x2(lo, hi)` — аппаратный `cvt.rn.satfinite.e4m3x2.f32` на sm_89+, иначе SWAR; `f32x4_to_e4m3x4(a, b, c, d)` — четыре значения в uint32.
- `dot_e4m3x4_bf16(w, xlo, xhi, ...)` — dot-произведение E4M3×4 с BF16 (смешанное точечное произведение для квантованных путей).
- `e4m3_pos_to_f32(u)` / `e4m3_round(x)` — положительные E4M3 → F32; округление F32 до сетки E4M3.
- `amax_to_ue8m0(amax, &ue8m0, &inv)` — вычисление UE8M0-скейла (MX-формат) и обратного множителя.
- `sf_128x4_swizzle_idx(r, k_blk, k_sf_tiles)` — swizzle-индекс scale-factor буфера 128×4 (MX-раскладка).

## src/kernels/common/iq_grids.cuh (35 строк)

Device-экспорт GGUF-квантованных grid-таблиц (макросы инициализации из `weights/iq_grids.h`). `seppia::kernels::iq_dev`.

- `k_kmask_iq2xs[8]`, `k_ksigns_iq2xs[128]` — маски ключей/знаков IQ2_XS.
- `k_iq2xxs_grid[256]`, `k_iq2xs_grid[512]` (uint64), `k_iq2s_grid[1024]` (uint64), `k_iq3xxs_grid[256]` (uint32), `k_iq3s_grid[512]` (uint32), `k_iq1s_grid[2048]` (uint32) — таблицы кодов IQ-квантований.
- `stage_iq_grid_smem<Fmt>(smem, ...)` — копирование таблицы нужного формата в shared memory блока для быстрого поэлементного декванта.
- Всё под `#ifdef __CUDACC__` с `[[maybe_unused]]`.

## src/kernels/common/l2.cuh (293 строки)

L2-кэш-подсказки и hinted-загрузки (evict-first/last/normal). `seppia::kernels::l2`.

- `enum class Evict : uint8_t { none, first, normal, last }`.
- `k_hinted<E>` — `(SEPPIA_L2_HINTS != 0) && (E != none)`; `k_cs_fallback<E>` — `(SEPPIA_L2_HINTS == 0) && (E == first)` (compile-time выбор пути).
- `dispatch_evict(evict_first, fn)` — запуск `fn` с `integral_constant<Evict, first|none>` (runtime-флаг → compile-time ветки).
- **`policy<E>()`** — PTX `createpolicy.fractional.L2::evict_first/last/normal.b64 %0, 1.0` → 64-битный policy-регистр (на `__CUDA_ARCH__ >= 800`).
- Загрузки (все `__device__ __forceinline__`, volatile asm сохраняет порядок относительно `pdl_wait_fenced`):
  - `ld_stream<E>(ptr, pol)` — 128-бит: hinted `ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32`; fallback `ld.global.cs.v4.u32`; иначе `ld.global.nc.L1::no_allocate.v4.u32`;
  - `ld_stream_256b<E>` — 256-битный вариант (два v4 или v8 на architectures);
  - `ld_stream_u32/u16/u8<E>` — потоковые scalar-загрузки;
  - `ld_u32_hinted/u16_hinted/u8_hinted(ptr, pol)` — обычные загрузки с L2-подсказкой;
  - `ld_stream_u2_256b<E>` / `ld_stream_u2<E>` — 64-битные потоковые загрузки (256-битный вариант — два слова);
  - `ld_kv<E>(ptr, pol)` — 128-битная загрузка KV с `memory`-clobber (порядок после `pdl_wait` для строк KV, записанных ранее на шаге);
  - `ld_kv_u2<E>`, `ld_kv_u32<E>` — 64/32-битные KV-загрузки;
  - `ld_kv_f32x4_256b<E>(ptr, pol)` — 256-битная float4 KV-загрузка;
  - `ld_nc_u4<E>` / `ld_ca_u4<E>` — non-coherent / cache-all 128-битные загрузки;
  - `cp_async16<E>(smem, gmem, pol)` и `cp_async16<E>(smem, gmem, src_bytes, pol)` — асинхронная G→S копия с L2-подсказкой; `cp_async16_slice<E>` — срез с возвратом смещения;
  - `st16<E>(ptr, v, pol)` — 128-битная запись с подсказкой;
  - `load_f32x4_cs/load_f32x2_cs/load_u32x2_cs/load_u32_cs` и `store_f32x4_cs/store_f32x2_cs/store_u32x2_cs/store_u32_cs` — cache-streaming (`ld/st.global.cs`) загрузки/записи;
  - `discard_128b(ptr)` — PTX `discard` (invalidate 128-байтной строки без записи); `discard_range_128b(base, bytes, tid, ...)` — по-потоочно; `discard_after_last_cta(counter, total_ctas, ...)` — discard после счёта всех CTA;
  - `ld_ro_weight_i32/u32/u8/u16/f32/f32x4/u32x2/u128` — read-only weight-загрузки (`__ldg`), вариант `ld_ro_weight_u128(ptr, pol)` — с L2-подсказкой.
- Назначение: удержание «горячих» страниц (KV, активные веса) в L2 через evict_last и вытеснение потоковых данных через evict_first/cs.

## src/kernels/common/mma.cuh (181 строк)

Обёртки Tensor Core MMA и cp.async. `seppia::kernels`.

- `smem_addr(ptr)` — 32-битный адрес shared memory для PTX.
- **MMA-ядра** (PTX `mma.sync.aligned.m16n8k*.row.col`, F32-аккумулятор в `d[4]`):
  - `mma_m16n8k16_bf16(d[4], a[4], b[2], c[4])` — BF16 вход (две перегрузки: с/без c-аккумулятора);
  - `mma_m16n8k16_f16(...)` — FP16 вход;
  - `mma_u4_f16(d[4], a(uint4), b0, ...)` — 4-битный (INT4/FP4) вход;
  - `mma_m16n8k32_s8(int32 d[4], ...)` — INT8 вход, INT32 аккумулятор (две перегрузки);
  - `mma_m16n8k32_e4m3(...)` — FP8 E4M3 вход (две перегрузки).
- **`ldmatrix`**: `ldmatrix_x2(r[2], addr)` / `ldmatrix_x4(r[4], addr)` и `_trans` (транспонированные) — загрузка фрагментов A/B из shared memory (`ldmatrix.sync.aligned.x2/x4.m8n8[.trans].shared.b16`); перегрузки от `const void*`.
- `movmatrix_x1(x)` — `movmatrix.sync.aligned.m8n8.trans.b16.b16` (транспонирование B-фрагмента в регистрах).
- **cp.async**: `cp_async16(dst, src, src_bytes)` (16-байтная загрузка G→S, опциональный predicated size), `cp_async_commit()` (`cp.async.commit_group`), `cp_async_ca16` (cache-all вариант), `cp_async4` (4 байта), `cp_async4_z` (4 байта с предикатом/нулением), `cp_async8` (8 байт), `cp_async_wait<k_groups>()` / `cp_async_wait_all()` (`cp.async.wait_group N`).
- `swizzle_chunk<k_chunks>(row, chunk)` — XOR-свиззл shared memory адресов против bank conflicts.

## src/kernels/common/numerics.cuh (276 строк)

Численные утилиты: насыщения, квант-скейлы, softmax, RMSNorm, RoPE. `seppia::kernels`.

- Константы: `k_f16_max = 65504.0f`, `k_bf16_max = 3.38953139e38f`, `k_quant_min_amax = 1e-30f`.
- `clamp_f16_f32(v)` / `clamp_bf16_f32(v)` — клип в диапазоны форматов.
- `f32_to_f16_sat(v)` / `f32_to_f16_clamped(v)` / `f32x2_to_f16x2_clamped(lo, hi)` / `pack_f16x2_sat(lo, hi)` — насыщающая конверсия F32 → FP16.
- `bf16x2_to_f16x2_sat(w)` — BF16×2 → FP16×2 с насыщением.
- `store_f16x4_sat(p, v[4])` — запись 4 FP16 с насыщением.
- `split_f16_sat(v, hi, lo, ...)` — разложение FP16 на старшую/младшую части (двухчастотное представление).
- `split_bf16_3_sat(x, b0, b1, ...)` / `split_bf16x2_3_sat(x0, x1, p0, p1, ...)` — трёхчастное (triple-split) BF16-представление для high-precision суммирования.
- `valid_quant_amax(amax)` — конечность и ≥ `k_quant_min_amax`.
- `quant_scale_pair(amax, qmax, &d, &inv_d, ...)` — вычисление scale `d = amax / qmax` и `inv_d = qmax / amax` (защита от деления на ноль).
- `safe_quant_scale<kQmax=127>(amax, &d, &inv_d, ...)` — обёртка с валидацией.
- `safe_f16_scale_to_f32(bits)` — интерпретация FP16-скейла.
- `e4m3_scale_f32(sb)` — FP8 E4M3-скейл → F32.
- `ue4m3x2_to_bf16x2_splat_safe(s, &lo, &hi)` — упаковка UE4M3×2 (NVFP4-скейлы) → BF16×2 splat.
- `ue8m0_scale_f32(bits, max_exp = 0xF6)` — MXFP8 E8M0-скейл → F32 (спецификация: exponent bits → power of two); `safe_ue8m0_to_f32`; `ue8m0_scale_half_f32(bits, max_exp = 0xFC)` — половинный диапазон.
- `safe_exp_sub(x, m)` — `exp(x − m)` с защитой от переполнения.
- **Online softmax**: `online_softmax_alpha(m_old, m_new)` — `exp(m_old − m_new)`; `online_softmax_step(score, &m, &l, &alpha, ...)` — обновление running max/sum; `safe_inv_l(l)` — `1/l` с защитой; `safe_sink_inv_l(m_log2, l, sink_nlog, ...)` — вариант с attention sink.
- `safe_inv_rms(mean_sq, eps)` — `rsqrt(mean_sq + eps)`; `safe_rmsnorm_inv(mean_sq, eps)`.
- `fp16_scale_exp_safe<kMaxExp=109>(amax)` — экспонента FP16-скейла с клампом.
- `pow2_f32_safe(e)` — `2^e` через битовый сдвиг экспоненты (с клампом).
- **RoPE**: `rope_base_inv_freq_f64<pair, ...>` — базовая inv-frequency `1/θ^(2i/d)` в double; `yarn_inv_freq_f64<pair, neg_2_log2_theta_over_d, ...>` — YaRN-расширение частот; `sincos_cody_waite_f64(angle, &s, &c)` — точные sin/cos в double с редукцией аргумента; `rope_sincos_exact(angle, &s, &c)` — обёртка; `rope_rotate_pair(x0, x1, ce, se, &y0, &y1)` — поворот пары: `y0 = fmaf(x0, ce, −x1·se)`, `y1 = fmaf(x0, se, x1·ce)`.

## src/kernels/common/pdl.cuh (403 строки)

Programmatic Dependent Launch (sm_90+): сигнал и ожидание зависимых ядер, «безопасные» загрузки. `seppia::kernels`.

- **`pdl_device_enabled()`** — ленивый per-device probing: битовая маска в атомиках; PDL включён при `cc_major >= 9` (Hopper+).
- `pdl_launch_dependents()` / `pdl_trigger()` — PTX `griddepcontrol.launch_dependents` (разрешение запуска зависимых ядер).
- `pdl_wait()` — PTX `griddepcontrol.wait` (ожидание завершения продюсера).
- `pdl_wait_fenced(zero_opaque)` — wait в цикле `#pragma unroll 1` с нулевой границей: не даёт ptxas «уронить» независимые weight-LDG ниже `griddepcontrol.wait`.
- **GPU-scope relaxed загрузки** (обход устаревших L1/RO-строк при PDL-overlap на sm_90+; на sm_80..89 — обычные): `pdl_load_gpu_relaxed_i32/u32/u8/u16/i64/u64/f32/f32x2/f32x4/u2/i32x2/u4` — PTX `ld.relaxed.gpu.global.*`.
- `pdl_load_dep_u4/i32/i64/f32` — volatile inline-PTX `ld.global.*` (порядок вокруг wait сохраняется); `pdl_load_dep_u4<CacheGlobal>` — вариант `ld.global.cg` для read-only весов.
- `pdl_ldg_dep_i32/f32/f32x2/f32x4/u4/bf16` — «ldg-подобные» загрузки, на sm_90+ через ordered PTX, иначе `__ldg`.
- `atomic_add_acq_rel(addr, val)` — `atom.acq_rel.gpu.global.add.u32` (sm_70+), иначе `atomicAdd`.
- **`pdl_launch(kernel, grid, block, smem, stream, enable_pdl, args...)`** — `cudaLaunchKernelEx` с атрибутом `cudaLaunchAttributeProgrammaticStreamSerialization`.
- **`pdl_cluster_max_size_for(kernel, block, smem)`** (CUDART ≥ 11.8) — кэш на 32 слота (открытая адресация по хешу kernel/dev/block/smem с golden-ratio константами); `cudaOccupancyMaxPotentialClusterSize` при cc ≥ 9 и поддержке cluster launch; capture-mode Relaxed на время опроса; CAS-вставка в кэш.
- **`pdl_cluster_launch(...)`** — запуск с кластером: проверка `cluster_x ≥ 2`, делимости grid.x и доступного max cluster; атрибуты `ClusterDimension` (+ PDL).

## src/kernels/common/quant_dispatch.cuh (278 строк)

Компайт-тайм диспетчер по квант-форматам и cap-ограничениям. `seppia::kernels::quant`.

- `using weights::QuantFormat`.
- `expert_spec_hd(fmt)` / `dense_spec_hd(fmt)` — `weights::FormatSpec` (host+device).
- `expert_block_qk(fmt)` — квантовый блок (K) формата.
- `expert_row_bytes(fmt, cols)` — байт строки expert-тензора: при `block_bytes == qk` — `cols`, иначе `(cols / qk) · block_bytes`.
- `detail::invoke_dense_if_cap<Cap, Fmt>(fn)` / `invoke_expert_if_cap<Cap, Fmt>(fn)` — если `weights::has_cap(Fmt, Cap)` — вызов `fn(integral_constant<Fmt>)` и `true`, иначе `false` (compile-time отбрасывание неподходящих форматов).
- **`dispatch_dense_cap<Cap>(fmt, fn)`** — switch по всем dense-форматам с `invoke_dense_if_cap`.
- **`dispatch_expert_cap<Cap>(fmt, fn)`** — switch по всем expert-форматам (bf16, fp8, fp8_block, int8, q4_0…q8_0, q2_k…q6_k, iq4_nl, iq4_xs, mxfp4, exl3, q4_1, q5_1, q2_0, iq1_s/m, iq2_xxs/xs/s, iq3_xxs/s, mxfp8_block32); неподдерживаемые (f32, f16, fp8_e5m2, mxfp6, int4, aqlm, tq*, q8_1, q8_k) — пропуск; если не обработан ни один — `std::invalid_argument("quant::dispatch_expert_cap: unsupported format")`.

## src/kernels/common/q8_quant.cuh (39 строк)

INT8-квантование строки на варп. `seppia::kernels::q8`.

- `k_min_amax = 1e-30f`.
- **`quantize_f32_warp32<NeedsSum>(xf, dst_qs, dst_d, dst_s, lane)`** — квантование 32 F32-значений (по одному на lane варпа):
  1. `amax = warp_reduce_max(fabsf(xf))`;
  2. `safe_quant_scale<127>(amax, d, inv_d)` — scale `d = amax/127`, `inv_d = 127/amax` (или 0 при amax < min);
  3. `q = clamp(round(xf·inv_d), −127, 127)` (round-to-nearest);
  4. упаковка четырёх последовательных INT8 в одно 32-битное слово через `__shfl_xor_sync(…, 1)` и `(…, 2)`: lane с `(lane & 3) == 0` пишет `b0 | b1<<8 | b2<<16 | b3<<24` в `dst_qs[lane >> 2]`;
  5. при `NeedsSum`: `qsum = warp_reduce_sum(q)`; lane 0 пишет `dst_s = d · qsum` (сумма деквантованного ряда — для точных reductions);
  6. lane 0 пишет `dst_d = d`.

## src/kernels/common/q8_emit.cuh (45 строк)

Эмиссия Q8-блоков (4 значения на lane → блок из 32) в выходной буфер. `seppia::kernels`.

- **`emit_q8_warp32_f32(v, q8_qs_out, q8_ds_out, blk, lane)`**:
  1. `amax` — варп-редукция `fabsf(v)` через `__shfl_xor_sync` (5 шагов);
  2. `safe_quant_scale<127>` → `d`, `inv_d`;
  3. `q = clamp(round(v·inv_d), ±127)`;
  4. `sum_q` — варп-сумма q;
  5. упаковка 4 байт в слово (xor-шаги 1 и 2), lane `(lane & 3) == 0` пишет в `q8_qs_out[blk·8 + lane>>2]`;
  6. lane 0 пишет `q8_ds_out[blk] = float2(d, d·sum_q)` — блок-скейл и сумма.
- `emit_q8_warp32(bf_bits, ...)` — обёртка: BF16-биты → F32 → `emit_q8_warp32_f32`.

## src/kernels/common/nvfp4_quant.cuh (162 строки)

NVFP4-квантование: BF16 → E2M1-коды + UE4M3-скейлы (блок 16). `seppia::kernels::nvfp4`.

- Константы: `k_e2m1_max = 6.0f`, `k_e4m3_max = 448.0f`, `k_amax_floor = 1e-36f`.
- `prmt_b32(a, b, sel)` — PTX `prmt.b32` (байтовая перестановка).
- **`bf16x2_from_e2m1x2_pair_sw(two_bytes, &h0, &h1)`** — 4 упакованных E2M1-нибла → 2 BF16×2 слова через 6 `prmt.b32`-LUT-операций (точная таблица: `lo4 = prmt(0xC0800000, 0xC0804000, sel)`, `hi4m = prmt(0x3F3F3F00, 0x40404040, sel)`, знак через `s4 << 7`, финальная сборка `prmt(lo4, hi4, 0x5140/0x7362)`); без субнормальных FTZ-потерь.
- **`bf16x2_from_e2m1x4(w, b[4])`** — 8 E2M1 → 4 BF16×2: на Blackwell+CUDA≥13.1 — 4× `cvt.rn.bf16x2.e2m1x2`; на Blackwell без нового конвертера — `cvt.rn.f16x2.e2m1x2` + конверсия F16→BF16; иначе SWAR-путь (два вызова pair_sw).
- `e4m3x2_to_bf16x2_splat(s, &lo, &hi)` — делегат `ue4m3x2_to_bf16x2_splat_safe`.
- **`f32x8_to_e2m1x8(f0..f7)`** (только `SEPPIA_HAS_SM120_FAMILY`) — 8 F32 → 32-битное слово из 8 E2M1-ниблов через 4× `cvt.rn.satfinite.e2m1x2.f32` (второй аргумент → младший ниббл).
- `bf16x8_finite_amax(v)` — амплитуда 8 BF16 (NaN/Inf → 0).
- `f32_to_ue4m3_rn(x)` — F32 → UE4M3-байт (round-to-nearest, клип до 448; `0x7F` (NaN-код) → `0x7E` (макс)).
- **`quantize_bf16x8_to_e2m1x8(v, inv_q)`** — 8 BF16 → E2M1-слово: `f·inv_q` (неконечные → 0) → `f32x8_to_e2m1x8`.
- **`emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, dst_code, dst_scale)`** — квантование блока 16 (два uint4 = 16 BF16):
  1. `raw_sc = (blk_amax · inv_row_factor) / 6.0`;
  2. `sc = f32_to_ue4m3_rn(raw_sc)` — скейл блока;
  3. `denom = e4m3_pos_to_f32(sc) · row_factor`; `inv_q = rcp(denom)` (0 если sc = 0 или denom ≤ 0);
  4. коды: `quantize_bf16x8_to_e2m1x8(v0/v1, inv_q)` → uint2;
  5. запись `dst_code`, `dst_scale = sc`.
- `compute_row_factors(row_amax, &row_factor, &inv_row_factor)` — row-скейл: `row_factor = max(row_amax / (6·448), floor)` при валидном amax, иначе 0; `inv_row_factor = 1/row_factor`.
- `void launch_quantize_bf16(x_bf16, rows, cols, out_codes, out_scales, out_factors, stream, tag)` — публичный лончер ядра квантования (реализация в `nvfp4_quant_120a.cu`).

## src/kernels/common/nvfp4_quant_120a.cu (165 строк)

Ядра NVFP4-квантования (только sm_120a/sm_121a/sm_120f; `#error` иначе). `seppia::kernels::nvfp4`.

- **`quantize_warp_kernel(x, rows, n_blks, out_codes, out_scales, out_factors)`** — `__launch_bounds__(256)`: 8 строк на блок (по варпу на строку). Каждый lane < n_blks грузит два uint4 (`pdl_load_gpu_relaxed_u4` — PDL-безопасные загрузки), считает `blk_amax = max(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1))`; `warp_reduce_max` → `row_amax`; `compute_row_factors`; lane 0 пишет `out_factors[row]`; lane < n_blks — `emit_block16` в `out_codes` (uint2 на блок) и `out_scales` (байт на блок).
- **`quantize_cta_kernel<k_threads>`** — одна строка на блок, до 128 блоков: варп-редукция amax в `sm[k_warps]`, `__syncthreads`, варп-0 редукция по варпам (shfl-xor), `__syncthreads`; затем по-блочная `emit_block16` (tid < n_blks).
- **`quantize_large_kernel`** — строка на блок, > 512 блоков: два прохода (сначала amax по сетке `blk = tid; blk += 256`, затем повторная загрузка и `emit_block16`); редукция `block_reduce_max_256`.
- **`launch_quantize_bf16(x_bf16, rows, cols, out_codes, out_scales, out_factors, stream, tag)`**:
  1. проверки: `rows ≥ 0`, `cols > 0`, `cols % 16 == 0`, ненулевые указатели, выравнивание x (16 байт) и codes (8 байт);
  2. `n_blks = cols / 16`; выбор ядра по размеру: ≤ 32 — warp (сетка `(rows+7)/8`, 256 потоков); ≤ 128/256/512 — `quantize_cta_kernel<128/256/512>` (по строке на блок); иначе `quantize_large_kernel` (256 потоков);
  3. `CUDA_CHECK(cudaGetLastError())`.

## src/kernels/common/quant_blocks.cuh (176 строк)

Device-хелперы декодирования GGUF/MX-блоков (реэкспорт `weights/quant_blocks.h` + PTX-трюки). `seppia::kernels`.

- using-реэкспорт из `weights`: все `Block*`-структуры (IQ1_M/S, IQ2_S/XS/XXS, IQ3_S/XXS, IQ4_NL/XS, MXFP4, MXFP8, Q2_0, Q2_K, Q3_K, Q4_0/1/K, Q5_0/1/K, Q6_K, Q8_0), `bits_to_f32`, `dequant_block`, `iq4nl_value`, `mxfp4_value`, `q3_k_scale_at`, `load_block_unaligned`, `load_u16/u32_unaligned`, `quant_e8m0_to_f32_half`, `quant_f16_to_f32`, константы `k_qk_*`.
- **`iq4nl_sel_to_s8x4(sel)`** — 4 упакованных 4-битных селектора → 4 знаковых INT8 через два `__byte_perm`-LUT (`0xBFAD9881/0xF6EADDCF` — низ, `0x26190D01/0x71594535` — верх) + high-bit blend (`__byte_perm(0x0000FF00, 0, (sel>>3) & 0x1111)`); значения IQ4_NL (−8..+7).
- `iq4nl_decode4_nibbles(nibs)` — распаковка 4 нибблов и декод через LUT.
- `q6_sub32_u32(u)` — `(u + 0x60606060) ^ 0x80808080`: безветвящееся вычитание 96 из 4 байт Q6_K (значения 0..63 → −33..−33+96-код); перенос между байтами исключён (+0x60 < 0x100).
- `ld16_b2(p)` / `ld32_b2(p)` — `__ldg`-загрузки 16/32 бит.
- `apply_sign_nib4(mag4, nib4)` — 4 знаковых бита (нибблы 0..3) инвертируют соответствующие байты упакованных беззнаковых модулей (< 128): маска через `__vcmpne4((nib4·0x01010101) & 0x08040201, 0)`, затем `__vsub4(mag ^ mask, mask)` (двухкомплементное отрицание).
- `unpack_iq_ksigns(v7)` — 7-битный IQ-код знака → 8-битная маска с чётностью: `v | (popc(v) & 1) << 7`.
- `e2m1x4_lut(nib4)` — 4 упакованных E2M1 → 4 удвоенных INT8 ∈ [−12, +12] через prmt-LUT (`0x03020100/0x0C080604`) + знаковый blend.
- **`load_u32_tail_safe(p, row_end)`** — безопасная загрузка uint32 с хвостовой обработкой: если адрес не выровнен (rem = ua & 3), читаем выровненное слово + funnel-shift; если хвост за границей строки — побайтовая доборка.
- **`mxfp4_load_qs_u4_safe(qs, row_end)`** — загрузка 16 байт MXFP4-кодов с tail-safe-выравниванием: 4–5 выровненных uint32 + `__funnelshift_r`-сборка uint4 (хвостовой байт добирается поштучно, если за `row_end`).
- `mxfp4_load_qs_safe(qs, row_end, w[4])` — обёртка в массив.

## src/kernels/common/quant_decode.cuh (589 строк)

Device-декодирование квант-блоков и dp4a-матвемы для GEMV/GEMM. `seppia::kernels::qdec` (под `__CUDACC__`).

### Базовые хелперы
- `expand_4bits_to_b4(nib4)` — 4×4-бит в 4 байта-маски: `((nib4 & 0xF) · 0x00204081) & 0x01010101`.
- `unpack_i8x4_f32(packed, scale, out[4])` — 4 INT8-байта → 4 F32 с масштабированием.

### Декодирование 8 элементов (`decode8_*`, blk + sub_k → out[8])
- **`decode8_q4_1`** — Q4_1 (d, m FP16; 4-бит коды): выбор half-ниппла по `sub_k >= 16`; `out[i] = fmaf(nib, d, m)`.
- **`decode8_q5_1`** — Q5_1: 4-бит qs + 5-й бит в qh (бит `j+12` или сдвиг); `nib | xh`.
- **`decode8_q2_0`** — Q2_0 (2-бит коды, 4 значения на байт через `__byte_perm`-деинтерливер `0x020100FF` + склейка `0x5140/0x7362`); `unpack_i8x4_f32` с d.
- **`decode8_iq1_s`** — IQ1_S (1.69 bpw, grid-таблица `k_iq1s_grid`): локальный scale `dl = d·(2·((qh>>12)&7)+1)`; delta `±0.125` по биту 15 qh; индекс grid = qs-байт | (3-бит-ший бит << 8); `out = dl·(g + (delta − 1))`.
- **`decode8_iq1_m`** — IQ1_M: 4 FP16-скейла s0..s3 (байты 48+), общий d из 4×4-бит полей; per-sub-block scale `dl = d·(2·((sc>>shift)&7)+1)`; sign из `qhl & 8`; та же grid-логика.
- **`decode8_iq2_xxs`** — IQ2_XXS: `db = d·(0.5 + (a1>>28))·0.25`; grid `k_iq2xxs_grid[8 бит]` (uint64); знаки через `unpack_iq_ksigns(a1 >> 7l)` + `apply_sign_nib4`.
- **`decode8_iq2_xs`** — IQ2_XS: `db = d·(0.5 + ls)·0.25` (ls — 4-бит scale из байта 66+ib); grid `k_iq2xs_grid[9 бит]` (q16 & 511), знаки из `q16 >> 9`.
- **`decode8_iq2_s`** — IQ2_S: qs-байт + qh-бит (индекс `qs | ((qh << (8−2l)) & 0x300)`); grid `k_iq2s_grid`; знаки из s-байта.
- **`decode8_iq3_xxs`** — IQ3_XXS: `db = d·(0.5 + (a>>28))·0.5`; два grid-индекса (bajty 0xFF); знаки из `a >> 7l`.
- **`decode8_iq3_s`** — IQ3_S: `db = d·(1 + 2·ls)`; 9-битные grid-индексы i0/i1 (qh-биты); знаки из s-байта.
- **`decode8_mxfp4_safe(blk, row_end, sub_k, out)`** — MXFP4: E8M0-скейл `quant_e8m0_to_f32_half`; tail-safe загрузка 8 байт кодов (`load_u32_tail_safe`); half-нипплы; `e2m1x4_lut` (удвоенные INT8 ±12) → F32 с масштабированием d.

### dp4a-матвемы (`dp4a_256_*`, шаблон M — строк активаций на lane; lane разбит: sb = lane>>2 (sub-block), g = lane&3 (группа 4 Q8-элементов))
Общая схема: weight-коды декодируются в INT32-кваплеты `q0/q1`, затем `__dp4a(q1, x_hi, __dp4a(q0, x_lo, 0))` против Q8-квантованных activations `q8_qs` (8 INT8 на блок), `acc[m] += scale · dp`; sum-член `__dp4a(0x01010101, x)` даёт sum x для минус-членов (m/dmin).
- `dp4a_256_q4_1` — Q4_1: `acc = fmaf(d·xd.x, dp, acc)`; при g == 0: `+ mn·xd.y` (m-член).
- `dp4a_256_q5_1` — Q5_1: 5-й бит через `expand_4bits_to_b4(qh >> 4g) << 4` | 4-битные коды.
- `dp4a_256_q2_0` — Q2_0: deinterleave через `__byte_perm`; блоки по 64 байта (blk64 = chunk·4 + sb>>1).
- `dp4a_256_iq1_s` — IQ1_S: grid-значения → `__vsub4(g, 0x01010101)` (вычет 1 из 4-битных полей); `acc += dl·xd.x·dp`; при g == 0: `+ dl·delta·xd.y`.
- `dp4a_256_iq1_m` — IQ1_M: как iq1_s, но scale-байты s0..s3 и `sum_x8`-член: `acc += dl·xd.x·(dp + delta·sum_x8)`.
- `dp4a_256_iq2_xxs/xs/s`, `dp4a_256_iq3_xxs/s` — аналогично decode8-вариантам, но коды сразу в INT32-кваптлетах для dp4a.
- **`dp4a_256_q2_k<M, Evict>`** — Q2_K: вся 256-байтная загрузка блока через `l2::ld_stream_u32<Evict>` (lane < 21) + `__shfl_sync`-раздача слов (dm с lane 20, qs с lane 4+half·8+g, scales с lane sb>>1); 2-битные коды `q0/q1 = (qs >> 2j) & 0x03030303`; scale-байты: `ds = d·(sc & 0xF)`, `dm = dmin·(sc >> 4)`; `acc += xd.x·(ds·dp − dm·su)` по двум sub-block'ам (sb0/sb1).
- **`load_iq3_xxs_s8tc_elem(blk, sub8, gth, idx_lo/hi, s_lo/hi, dw)`** — подготовка элементов для INT8-Tensor-Core-пути IQ3_XXS: dw = локальный scale; idx — 8-битные grid-индексы lo/hi (половины gth); s — 4-битные знаки.
- **`load_iq3_s_s8tc_elem`** — аналог для IQ3_S (9-битные индексы с qh-битом, знаки из s-байтов).

## src/kernels/common/sync.cuh (433 строки)

Синхронизация: occupancy-кэш, cooperative-гриды, барьеры, spin-wait, хеш-вставки. `seppia::kernels::sync`.

### Константы и detail-кэш
- `k_default_spin_timeout_cycles = 1 << 34`; `k_default_spin_timeout_hi_ticks` (старшие 32 бита).
- `detail::k_occ_cache_cap = 128`; `struct OccCacheEntry { atomic<uintptr_t> key; atomic<int> value; }`.
- `occ_cache_key(dev, kernel, block_threads, smem, tag)` — XOR-хеш с golden-ratio-константами; `(h & ~1) | 2` (чётный, ненулевой).
- **`cached_device_query(kernel, block_threads, smem, tag, compute)`** — кэш occupancy-запросов: поиск по открытой адресации (acquire-загрузка key); промах → `compute(dev)` в режиме `cudaStreamCaptureModeRelaxed`; вставка через CAS (key=1 → value → key release).

### Публичные функции хоста
- **`max_active_blocks_per_sm(kernel, block_threads, smem)`** — (при smem > 0) `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`; `cudaOccupancyMaxActiveBlocksPerMultiprocessor`; кэш tag=1.
- **`max_coop_grid_blocks(kernel, ...)`** — `cudaDevAttrCooperativeLaunch` + SM count × bpsm; tag=2.
- **`max_active_clusters(kernel, grid, block, smem, cluster_x)`** (CUDART ≥ 11.8) — cc ≥ 9; при cluster_x > 8 — `NonPortableClusterSizeAllowed`; `cudaOccupancyMaxActiveClusters` с атрибутом ClusterDimension; tag = 100 + cluster_x.

### Cooperative-гриды
- **`struct CoopGrid`** — пустой маркер-параметр ядра (trivially copyable, не полиморфный); конструктор приватный, друзья — `try_launch_coop`/`launch_coop`.
- **`try_launch_coop(kernel, grid, block, smem, stream, enable_pdl, args...)`** — проверка residency: `total_blocks ≤ max_coop_grid_blocks`; иначе false; `cudaLaunchKernelEx` с атрибутом `Cooperative` (+ PDL при `pdl_device_enabled()`).
- `launch_coop` — обёртка с `SEPPIA_CHECK` («grid exceeds cooperative residency»).

### Device-примитивы памяти
- `ld_acquire_gpu_u32(ptr)` — `ld.acquire.gpu.global.u32` (sm_70+), иначе обычное чтение.
- `st_release_gpu_u32` / `st_release_sys_u32` — `st.release.gpu/sys.global.u32` (doorbell-записи для perf-lint `sys-release-plain-store`).
- `atom_add_acq_rel_gpu_u32(ptr, val)` — `atom.add.acq_rel.gpu.global.u32`, иначе `atomicAdd`.
- `spin_pause(sleep_ns = 32)` — PTX `nanosleep.u32`.
- `clock_hi_u32()` — `%clock_hi` (старшие 32 бита глобальных тиков SM).
- **`bounded_spin_wait(done, sleep_ns, max_hi_ticks, fault_flag_sys)`** — spin с ограничением по `%clock_hi`; при таймауте — `st.release.sys` в fault-флаг и false.

### Барьеры
- **`coop_barrier_arrive_mono<B>(cnt, target)`** — monotonically-increasing барьер: ticket = atom_add; `target = (ticket & ~(B−1)) + B` (округление до кратности B); `is_last = ticket + 1 == target`.
- **`coop_barrier_wait(cnt, target, ...)`** — thread 0 spin-ждёт `ld.acquire(cnt) − target ≥ 0` (знаковое сравнение для переполнения); `__syncthreads_and`.
- **`coop_wait_producers(cnt_prod, expected, ...)`** — ожидание счётчика продюсеров ≥ expected.
- **`coop_grid_barrier(bar[2], expected, gen, ...)`** — полногридовой барьер с generation-счётчиком: последний CTA сбрасывает `bar[0]` и пишет `gen` в `bar[1]` (release); остальные ждут `bar[1] == gen`.
- **`arrive_last_cta_u32(cnt, total_ctas, s_last, reset_on_last)`** — ticket-счётчик; последний CTA (опционально) сбрасывает счётчик; результат через `__syncthreads`.
- **`arrive_last_cta_mono<Cl>(cnt, s_last)`** — монолитный вариант: последний в каждом «круге» Cl (степень двойки): `(ticket & (Cl−1)) == Cl−1`.

### Хеш-таблица в global memory
- **`bounded_hash_insert(table, cap_mask, empty_sentinel, tag_mask, tag, payload_bit, start_slot, max_probes)`** — `atomicCAS(slot, empty, tag|payload)`; при совпадении тега — `atomicOr(payload_bit)`; линейный probing.
- `bounded_hash_lookup(...)` — поиск по тегу (возврат entry или 0).

### PDL-обёртки
- `pdl_launch_safe(kernel, grid, block, smem, stream, enable_pdl, args...)` — `pdl_launch` с `enable_pdl && pdl_device_enabled()`.
- `pdl_wait_safe(zero_opaque)` — `pdl_wait_fenced`; `pdl_trigger_safe()` — `pdl_launch_dependents`.

## src/kernels/common/slot_input.h (29 строк)

Вход слота decode-ядер (тривиально копируемая структура между host и kernel). `seppia::kernels`.

- `k_max_active_slots = 64`; `k_max_spec_verify_rows = 128`.
- `enum class SlotError : uint8_t { none = 0, invalid_logits = 1 }`.
- **`struct SlotInput`**: `slot_id` (−1 = пусто), `token_id`, `seq_tokens`, `new_page_id`, `new_logical_page`, `draft_tokens`, `offset_rows` — всё `int32_t`.
- static_assert: trivially copyable, не полиморфный (безопасная передача в ядра по значению).

## src/kernels/common/tree_spec.h (84 строки)

Спецификация draft-дерева для speculative decoding. `seppia::kernels`.

- `k_max_tree_nodes = draft::k_max_tree_nodes` (static_assert == 64); `k_max_commit_tokens = 128`; `k_max_batch_tree_slots = 32` (≤ `draft::k_max_handle_slots`).
- **`struct alignas(16) TreeSpec`**: `uint64_t attn_mask[64]` (битовые маски внимания), `uint64_t child_mask[64]`, `int32_t tokens[64]`, `int8_t parent[64]`, `int8_t depth[64]`, `int32_t num_nodes`, `int32_t max_depth`, `uint32_t pad[2]`; размер ровно 1424 байт (static_assert), кратность 16.
- **`struct TreeCommit`**: `int32_t count`; `int16_t path[128]` — принятый путь по дереву.
- Оба — trivially copyable, не полиморфные.

## src/kernels/common/topk.cuh (478 строк)

Top-K экспертов MoE-роутера (битонические сортировки в варпе). `seppia::kernels::common`.

### Константы и базовые операции
- `k_max_generic_topk_experts = 65536`; `k_max_generic_topk = 32`.
- `effective_top_k(requested, row_stride)` — clamp запрошенного K к ширине строки.
- `topk_better(v_a, id_a, v_b, id_b)` — «лучше» = больше значение; при равенстве — меньше индекс.
- `insert_topk_smem(sm_vals, sm_ids, top_k, v, id)` — вставка в отсортированный shared-массив (сдвиг хвоста).
- `softplus_sqrt_f32(z)` — `sqrt(max(softplus(z), 0))` с порогом z > 20 (линейно).
- `k_topk_index_bits = 16`; `k_topk_index_mask`; `k_topk_nan_ord = 1` (ранг NaN).
- `pack_topk_key(ord, expert, experts)` — `(ord << 16) | (experts − 1 − expert)`: лексикографический ключ «скор затем индекс».
- `unpack_topk_expert(key, experts)` — обратное expert-индексирование.

### Битонические сети в варпе
- `warp_bitonic_merge32_desc(v, id, lane)` — merge-фаза (j = 16..1) по `topk_better`.
- `warp_bitonic_sort32_asc(v, id, lane)` — полная сеть: k = 2..32, j = k/2..1.
- `warp_argmax_id(val, id)` — argmax по (val, id) через xor-шафлы.
- `warp_bitonic_merge_key<Width>(key, lane, desc)` — merge 64-битных ключей (want_hi по `(lane & j) == 0` и desc).
- `warp_bitonic_merge_pair_key<Width>(k_a, k_b, lane, desc_a)` — парный merge (один ключ вверх, второй вниз).
- `warp_bitonic_sort32_desc_key(key, lane)` — сортировка 32 ключей (фазы 2/4/8/16/32).
- `warp_bitonic_sort32_pair_key(k_desc, k_asc, lane)` — парная сортировка.
- `warp8_argmax_key(key)` — argmax по 8 lane (off = 4..1).
- `warp_argmax_key_val(key, val)` — argmax ключа с переносом значения.

### Скоринг роутера
- **`eval_non_softmax_expert<Score>(logit, b, out_ord, out_w)`** — скоринг без softmax: `s = softplus_sqrt ? softplus_sqrt(logit) : sigmoid(logit)`; валидность (`!isnan(logit) && isfinite(s)`, иначе s = 0); `sel_base = (normalized_sigmoid_logit_bias) ? logit : s`; `score = sel_base + b`; `out_ord = float_order_key(score)` (или `k_topk_nan_ord` для NaN); `out_w = s`.
- **`store_topk_lane<Score, CountExperts>(lane, top_k, expert, weight, weight_sum, routed_scaling_factor, irow, wrow, counts)`** — запись строки top-k: масштаб `scale`: softmax → `rsf / weight_sum`; sigmoid → `top_k·rsf / (sum + 1e-20)`; иначе `rsf / (sum + 1e-20)`; `irow[lane] = expert`, `wrow[lane] = weight·scale`; при CountExperts — `atomicAdd(counts[expert])`.

### Блочный top-k
- **`block_topk_256<Score, CountExperts, UseLdcg>(lrow, bias, experts, top_k, irow, wrow, counts, routed_scaling_factor)`**:
  - **Fast path (experts ≤ 1024)**: 4 ключа на поток (tid + s·256);
    - softmax: локальный max → `block_reduce_max_256` → exp/logits → `block_reduce_sum_256` → вероятности в `sh_w`, ключи `pack_topk_key(float_order_key(prob), e)`;
    - иначе: `eval_non_softmax_expert` на каждый эксперт;
    - битоника в варпе: ≤ 256 — одна последовательность; ≤ 512 — парная сортировка + merge; иначе 4 последовательности + парные merge;
    - запись `sh_key[warp][lane]`, `__syncthreads`; варп-0 сливает 8×32 ключей (варианты top_k ≤ 8 / ≤ 16 / прочие) битоникой; распаковка экспертов, weights из `sh_w`, сумма по shuffle, `store_topk_lane`.
  - **Generic path (experts > 1024)**: для каждого из top_k раундов — проход по всем экспертам с пропуском уже выбранных (проверка по `sh_key`), поиск локального максимума ключа, `warp_argmax_key_val`, запись в `sh_key[warp][r]` / `sh_w[warp·32 + r]`; затем варп-0 последовательно извлекает победителей (`warp8_argmax_key` по 8 варпам) и пишет строку.
  - Shared: `sh_key[8][40]` (stride 40 → 80 слов = 16 mod 32 банков — без конфликтов для LDS.64), `sh_w[1024]`.
- **`dispatch_router_score(score, fn)`** — компайт-тайм диспетчер по `RouterScore` (softmax, sigmoid, softplus_sqrt, normalized_sigmoid_score_bias, normalized_sigmoid_logit_bias) через `integral_constant`.

## src/kernels/dense/grouped_proj.h (28 строк)

Аргументы grouped-projection (постобучение/adapters-группы). `seppia::kernels::dense`.

- **`struct GroupedProjArgs`** (trivially copyable, не полиморфный): `x_bf16` (вход), `out_bf16` (выход), `weight`, `scales`, `tokens`, `groups`, `group_out`, `group_in`, `format` (QuantFormat, по умолчанию bf16), `global_scale` (1.0).
- `void grouped_proj(const GroupedProjArgs& args, Stream stream)` — запуск ядра групповых проекций (реализация в `grouped_proj.cu`).

## src/kernels/dense/fp8_common.cuh (61 строка)

Общие хелперы FP8-ядер. `seppia::kernels::dense::fp8_detail`.

- `is_aligned_16(ptr)` — выравнивание 16 байт.
- `pdl_coherent<T>(ptr)` — пустой inline-asm `"" : "+l"(ptr)` срывает provenance параметра ядра, чтобы ptxas эмитил coherent-загрузки, упорядоченные после `pdl_wait`.
- `shared_col_swizzle_64(row, col)` — XOR-swizzle: `(((col >> 3) ^ (row & 7)) << 3) | (col & 7)` (8-байтные группы против bank conflicts).
- `cp_async_ca16_zfill(dst, src, src_bytes)` — `cp.async.ca.shared.global [dst], [src], 16, src_bytes` (zero-fill хвоста); до sm_80 — побайтовый цикл.
- **`template<int Values> struct alignas(Values) CodePack`** — упаковка 8 или 16 4-битных кодов (2 или 4 uint32); static_assert на Values ∈ {8, 16}.
- `load_code_pack<Evict, Values>(ptr, wpol)` — загрузка кодов: Values = 8 → `ld_stream_u2_256b`; Values = 16 → `ld_stream_256b`.

## src/kernels/dense/gemv_q8_quant.cu (110 строк)

Q8-квантование входа X перед dp4a-GEMV. `seppia::kernels::dense`.

### Константы workspace
- `k_qs_bytes = k_q8_max_inputs · k_q8_max_m · k_q8_max_blocks · 8 · sizeof(int32_t)` — буфер квантованных кодов;
- `k_ds_bytes = … · sizeof(float2)` — буфер (d, sum);
- `k_base_partial_bytes = k_q8_splitk_max_tiles · k_q8_splitk · 16 · k_max_decode_m · sizeof(float)`;
- `k_silu_partial_bytes = k_q8_splitk_max_tiles · k_silu_splitk_max · 32 · k_max_decode_m · sizeof(float)`;
- `k_partial_bytes = k_q8_partial_floats · sizeof(float)`; static_assert: базовый и silu-частичные ≤ k_partial_bytes;
- `k_done_bytes = k_q8_done_max_tiles · sizeof(uint32_t)`;
- `k_total_q8_ws_bytes` — сумма; static_assert совпадает с `q8_workspace_bytes()`.

### Ядро
- **`quantize_x_q8_1_flat_kernel<NeedsSum>(x, m_rows, cols, nblocks, q8_qs, q8_ds)`** — `__launch_bounds__(128)`: 4 варпа на блок; `idx = blockIdx.x·4 + warp`; строка `m = idx / nblocks`, блок `b = idx % nblocks`; `quantize_x32_warp<NeedsSum>` квантует 32 BF16-элемента (один Q8-блок) в `q8_qs + idx·8`; lane 0 пишет `q8_ds[idx] = float2(d, s)`.

### Функции
- **`bind_q8_workspace_dev(ws)`** — проверка «caller-owned workspace» (`ws.data != nullptr && ws.bytes ≥ k_total`); разбивка базового указателя на 4 секции (qs / ds / partial / done) → `Q8ScratchDev`.
- `init_q8_workspace(base, bytes, stream)` — `cudaMemsetAsync` секции done в ноль.
- `q8_1_scratch(q8_ws, slot)` — `slot_of(bind(...), slot)` → `Q8Scratch{qs, (float*)ds}`.
- **`can_prepare_q8_1(w, m)`** — eligibility: `dp4a_eligible(w) || q8_smallk_eligible(w)`; max_m = `k_q8_max_m` для s8tc_16x32 с поддерживаемым форматом, иначе `k_max_decode_m`; m ∈ [1, max_m].
- **`prepare_q8_1(x_bf16, m, cols, needs_sum, q8_ws, stream, slot)`** — проверки (m ∈ 1..32; cols > 0, кратность 32, `(cols >> 5) ≤ k_q8_max_blocks`); сетка `(m·nblocks + 3)/4` блоков × 128 потоков; запуск `quantize_x_q8_1_flat_kernel<needs_sum>`; `cudaGetLastError`.

## src/kernels/dense/gate_common.cuh (132 строки)

Общие структуры гейт-ядер (GatedDeltaNet-подобные gates). `seppia::kernels::dense::detail::gate`.

- **`struct Args`** — вход ядра: `h` (F32), `h_shared` (флаг shared-входа), `msg`, `w_down/w_forget/w_gain` (указатели весов), `w_*_scales` (F32-скейлы квантованных весов), `norm_w`, `out_bf16`, `out_f32`, `ws_down`/`ws_ss` (рабочие буферы), `zero_opaque` (для `pdl_wait_fenced`).
- **`template<QuantFormat Fmt> struct FmtTraits`**:
  - `k_is_bf16` — компайт-флаг; `k_elem_bytes` = 2 (bf16) / 1; `Vec8` = uint4 / uint2;
  - `scale_unit()` — `k_int8_sm_unit` для int8, иначе 1.0;
  - `load8<Evict>(base, elem_off, wpol)` — 8 элементов: bf16 → `ld_stream_256b`; иначе → `ld_stream_u2_256b`;
  - `unpack8(v, out[8])` — bf16: `unpack_bf16x8`; int8: `i8_sm_lo/hi_to_bf16x2` + `bf16_lo/hi_to_f32`; fp8: `fp8x::unpack_e4m3x4` ×2;
  - `load_scale(scales, row)` — bf16: 1.0; иначе `__ldg(scales + row) · scale_unit()`.
- `dispatch_fmt(fmt, fn)` — компайт-тайм диспетчер bf16/int8/fp8 (иначе `SEPPIA_CHECK(false)`).
- **`make_args(args)`** — валидация: ненулевые w_down/w_forget/w_gain; формат bf16 или 8-битный; для 8-бит — обязательные scales; сборка `Args`: ws_down = scratch, ws_ss = scratch + `gates_down_bytes(m)`, zero_opaque = 0.

## src/kernels/dense/embed.cu (225 строк)

Embedding-ядро: lookup строки таблицы + RMSNorm с записью в F32. `seppia::kernels::dense`.

- Ядра используют явный `__fadd_rn`/`__fmul_rn` и дерево редукции ATen (BW = 512 / последняя степень двойки M) для bit-exact embed-RMSNorm.
- **`template<int Bw> embed_bf16_kernel(tokens, table, vocab_rows, norm_w, out)`** — `__launch_bounds__(Bw)`, один блок на токен (m = blockIdx.x):
  1. `k_nv = k_h / 4` (k_h = 2304 — фиксированная скрытая размерность); `k_per = ceil(k_nv / Bw)` float4-чанков на поток; загрузка `norm_w` в регистры `g[k]`;
  2. `pdl_wait()` + `pdl_launch_dependents()`; токен через `pdl_load_dep_i64(tokens + m)` (PDL-совместимая загрузка);
  3. невалидный токен (`≥ vocab_rows`, беззнаковое сравнение) → запись нулей в out;
  4. иначе: строка `table + tok·k_h`; чтение uint2 (4 BF16) → F32 `v[k]`; накопление `acc[j] += v·v` (строгая RN-арифметика);
  5. сумма `s = ((acc0+acc1)+acc2)+acc3`; при Bw > 32 — древовидная редукция через `part[Bw]` (шаги Bw/2 → 32, `__syncthreads` на каждом шаге); затем варп-редукция `__shfl_down_sync` (16..1);
  6. t == 0: `rinv_s = rsqrtf(s/k_h + k_eps)` в shared; `__syncthreads`;
  7. запись: `out = round_bf16((v·rinv)·w)` float4-записями.
- **`template<Fmt> embed_quant_kernel(tokens, table (Dense), norm_w, out)`** — `__launch_bounds__(256)`, квантованная таблица: shared `row_buf[k_h]` + `warp_ss[8]`; PDL wait/trigger; невалидный токен → нули; `Tile = WeightTile<Fmt>`: `load_row_scale`, по 8 элементов на итерацию — `load_block(col / k_block_k)` + `decode8_f32` → `round_bf16(w·rscale)` в row_buf и накопление ss; `block_reduce_sum_256` → `rsqrt`; нормализация float4-записями.
- **`embed_bf16_generic_kernel(tokens, table, vocab_rows, norm_w, hidden, out)`** — произвольный `hidden`: ss-накопление по сетке, `block_reduce_sum_256`, запись `src·inv·norm_w` (без round_bf16 — F32-выход).
- **`embed(tokens, m, table_bf16, vocab_rows, norm_w, out, paths, stream, hidden)`** — проверки аргументов; `hidden != k_h` → generic-ядро; иначе выбор Bw по m: m == 1 → 512; m < 4 → 256; m < 8 → 128; иначе 64 (`launch_dense` с PDL из `paths.pdl`).
- **`embed(tokens, m, Dense table, norm_w, out, paths, stream)`** — перегрузка: bf16-таблица → делегат; квантованная — требует `cols == k_h`; `dispatch_dense_format` → `embed_quant_kernel<Fmt>` (int4 требует `group_elems == 128` и scales).

## src/kernels/dense/grouped_proj.cu (272 строки)

Grouped projection: `out[t, g, r] = Σ_i x[t, g, i] · w[g, r, i]` по форматам весов. `seppia::kernels::dense`.

Общие: `k_threads = 256`, `k_warps = 8`; один варп = одна выходная строка r; grid = (ceil(group_out/8), groups, tokens); все ядра — варп-редукция `warp_reduce_sum` + lane 0 пишет BF16.

- **`grouped_proj_bf16_kernel(x, w, out, tokens, groups, group_out, group_in)`** — BF16: `n_vec = group_in >> 3`; lane циклично по uint4-чанкам (8 BF16): `unpack_bf16x8` x и w, `fmaf` ×8; редукция; `out[...] = __float2bfloat16_rn(acc)`.
- **`grouped_proj_fp8_block32_kernel(x, w, scales, out, ..., is_2d_block)`** — MXFP8 (блок 32): `n_blk = group_in >> 5`; адресация скейлов: при `is_2d_block` (mxfp8_block32) — 2D-раскладка `((group_out+31)>>5)` строк на группу и `r >> 5`; иначе — per-row; на блок: `sc = ue8m0_to_f32(s_row[blk])`; 32 FP8-элемента: упаковка двух байт в uint16 → `fp8x::e4m3x2_to_f32x2` → fmaf с BF16-входом; `acc += bsum·sc`.
- **`grouped_proj_nvfp4_kernel(x, w, scales, global_scale, out, ...)`** — NVFP4 (блок 16): `n_blk = group_in >> 4`; строка весов `group_in >> 1` байт (2 кода на байт); скейлы — FP8 E4M3 на строку: `sc = e4m3x2_to_f32x2(s_row[blk]).x · global_scale`; 8 байт = 16 nibbles: `e2m1_nibble_to_f32(byte & 0xF / byte >> 4)` × BF16-вход.
- **`grouped_proj_mxfp4_kernel(x, w, out, ...)`** — MXFP4: блок 32, на блок 17 байт (1 E8M0-скейл + 16 байт кодов): `sc = ue8m0_to_f32(b[0])`; 16 байт × 2 nibble.
- **`grouped_proj_fp8_row_kernel(x, w, scales, out, ...)`** — FP8 per-row: поэлементно `e4m3x2_to_f32x2(w_row[i]).x`; итог `· scales[row_global]` (F32-скейл на строку).
- **`grouped_proj(args, stream)`** — валидация (tokens ≥ 0; группы/размеры > 0; указатели); сетка `dim3(ceil(group_out/8), groups, tokens)`; switch по формату: bf16 (group_in % 8 == 0), mxfp8/mxfp8_block32 (group_in % 32, scales), nvfp4 (group_in % 16, scales), mxfp4 (group_in % 32), fp8 (scales); иначе `SEPPIA_CHECK(false)`; `cudaGetLastError`.

## src/kernels/dense/reduce.cuh (322 строки)

Общие редукции/запуски dense-ядер. `seppia::kernels::dense::detail`.

- `max_active_blocks_per_sm(kernel, block_threads, smem)` — делегат `sync::max_active_blocks_per_sm`.
- `fits_resident_grid(kernel, grid_blocks, block_threads, smem, sms)` — влезает ли сетка в residency: `bpsm·sms ≥ grid_blocks` (int64-арифметика).
- Константы: `k_h = 2304` (скрытая размерность), `k_eps = 1e-6f`, `k_cl = 16`.
- `resolve_gates_router_mode(facts, paths)` — даунгрейд режима роутера гейтов: `cluster_reduce` без `facts.has_clusters` → `non_coop`; `coop_grid` без `facts.has_coop_launch` → `non_coop`.
- `warp_reduce_max_u32(v)` — `__reduce_max_sync` (sm_80+) либо shfl-xor дерево; `warp_reduce_min_i32(v)` — аналог min.
- **`warp_select_top8<GlobalCg>(m, logits, bias, idx, wts)`** — топ-8 из 128 экспертов в варпе (sigmoid-роутер):
  1. каждый lane держит 4 кандидата (e = r·32 + lane): `s[r] = sigmoid_f32(l)`, `sc = s + b`, `ord[r] = float_order_key(sc)` (NaN → 1);
  2. 8 раундов: максимум `ord` внутри lane (max01/max23) → `warp_reduce_max_u32` → победивший слот определяется сравнениями (порядок 3,2,1,0 → индекс 96+/64+/32+/lane); `warp_reduce_min_i32` даёт минимальный индекс при равенстве ключей;
  3. победитель обнуляет свой `ord` (исключение), `win_s` через `__shfl_sync`; lane == rank записывает (sel_e, sel_s);
  4. lane < 8: сумма `sel_s` по 8 lane (`__shfl_xor_sync` с маской 0xFF), `idx[m·8+lane] = sel_e`, `wts = sel_s/(sum+1e-20)·8`.
- Размеры workspace (constexpr): `gates_down_bytes(max_m)` = align256(k_max_gates·max_m·k_gate_rank·4); `gates_ss_bytes` = align256(k_max_gates·k_cl·max_m·4); `gates_gated_bytes` = align256(k_max_gates·max_m·k_h·4); `router_logits_bytes(max_m, experts=128)` = align256(max_m·experts·4).
- `pow2_ceil(n)` — рекурсивная степень двойки.
- **`transpose_stage<O, P>(t[P], mask, lane)`** — рекурсивный шаблон (предотвращает spill при P ≥ 16): обмен t[i] ↔ t[i+O] через `__shfl_xor_sync` + сложение (transpose-редукция).
- **`reduce_scatter<Lanes, N>(in[N])`** — редукция N значений по группе lanes с transpose-финалом: `t[k_pow2]` заполнение; shfl-xor по o = Lanes/2..k_pow2; `transpose_stage<k_pow2/2>`; возврат t[0].
- `block_sum_slots<N>()` — N < 6 → N, иначе 32.
- **`reduce_to_smem<N>(in[N], scratch, warp, lane)`** — N < 6: каждый lane редутит по `group_reduce_sum<32>` и пишет свой слот; иначе `reduce_scatter<32, N>` + запись pow2_ceil(N) значений; `__syncthreads`.
- **`block_sum_bcast<N, Nw>(v[N], scratch)`** — блочная сумма N значений с broadcast: `reduce_to_smem` → сумма по Nw варпам → `__shfl_sync` broadcast всем lane.
- Cluster-примитивы (sm_90+): `cluster_arrive_relaxed()` (`barrier.cluster.arrive.relaxed.aligned`), `cluster_wait()` (`barrier.cluster.wait.acquire.aligned`), `dsmem_remote(addr, rank)` (`mapa.shared::cluster`), `dsmem_st_async4(addr, float4, mb)` (`st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32`), `dsmem_mb_init` (`mbarrier.init`), `dsmem_fence_mb_init` (`fence.mbarrier_init.release.cluster`), `dsmem_mb_expect(mb, bytes)` (`mbarrier.arrive.expect_tx`), `dsmem_mb_wait(mb)` (цикл `mbarrier.try_wait.parity`).
- **`launch_dense(kernel, grid, block, smem, cluster_dim, coop, use_pdl, stream, args...)`** — универсальный лончер: cluster_dim > 8 → NonPortableClusterSizeAllowed; smem > 0 → MaxDynamicSharedMemorySize; cluster ≤ 1 и !coop → `sync::pdl_launch_safe`; иначе `cudaLaunchKernelEx` с атрибутами ClusterDimension/Cooperative/ProgrammaticStreamSerialization.

## src/kernels/dense/s8tc_tiles.cuh (331 строка)

S8TC-тайлы квантованных весов для INT8-Tensor-Core GEMM + распаковщики. `seppia::kernels::dense::detail`.

### Константы и тайлы
- `k_q8_done_max_tiles = 1024`; `k_q8_partial_floats = 262144`.
- Тайлы (alignas(16), static_assert размеров):
  - `S8tcTileQ4_0 { uint2 ql[32]; __half d[16]; }` — 288 байт;
  - `S8tcTileQ5_0 { uint2 ql[32]; uint16_t qh[32]; __half d[16]; }` — 352;
  - `S8tcTileQ8_0 { uint4 q[32]; __half d[16]; }` — 544;
  - `S8tcTileQ3_K { uint32_t ql[32]; uint16_t qh[32]; __half2 sc[16]; }` — 256;
  - `S8tcTileQ4_K { uint2 ql[32]; __half2 dm[16]; }` — 320;
  - `S8tcTileQ5_K { uint2 ql[32]; uint16_t qh[32]; __half2 dm[16]; }` — 384;
  - `S8tcTileQ6_K { uint2 ql[32]; uint32_t qh[32]; __half2 sc[16]; }` — 448;
  - `S8tcTileIQ4_NL { uint2 ql[32]; __half d[16]; }` — 288;
  - `S8tcTileIQ4_XS { uint2 ql[32]; float d[16]; }` — 320;
  - `S8tcTileIQ3_XXS { uint32_t ql[32]; uint16_t signs[32]; float d[16]; }` — 256;
  - `S8tcTileIQ3_S { uint32_t ql[32]; uint16_t signs[32]; uint8_t qh[32]; float d[16]; }` — 288.
- `s8tc_tile_bytes_ct<Fmt>()` — constexpr-размер тайла по формату (0 для неподдерживаемых).

### Распаковщики
- `unpack_iq3_xxs_4(ql, sg, a0..a3)` — 4 grid-загрузки `k_iq3xxs_grid` (байты ql) + `apply_sign_nib4` с 4-битными группами знаков sg.
- `unpack_iq3_s_4(ql, sg, qh, a0..a3)` — 9-битные индексы `k_iq3s_grid` (ql-байт | qh-бит << 8) + знаки.
- **`unpack_s8tc_tile<Fmt, Evict>(tile_ptr, lane, gid, wpol, a0..a3, dw0, dm0, dw1, dm1)`** — распаковка тайла в 4 INT32-кваптлета + скейлы (dw = weight-scale, dm = dmin для K-форматов):
  - q4_0: `ld_stream_u2` → 4×4-бит → `__vsub4(x, 0x08080808)` (вычет 8); d из `t->d[gid]`/`[gid+8]`;
  - q5_0: + 5-й бит из qh (`__byte_perm(qh16, qh16>>4, 0x5140)`, сдвиги 4/3/2/1, `| 0x10101010`, вычет 0x10101010);
  - q8_0: `ld_stream` uint4 → прямые INT8-кваптлеты;
  - q3_k: 2-бит ql + qh-бит; `(+0x7C7C7C7C) ^ 0x80808080` (декод в −4..+3); sc = half2 (dw, dm);
  - q4_k: 4-бит без смещения; dm = half2 second;
  - q5_k: 4-бит + 5-й бит (сдвиги 4/3/2/1);
  - q6_k: 4-бит + 2-бит qh (`| 0x30303030`, вычет 0x20202020 → −32..+31);
  - iq4_nl / iq4_xs: `iq4nl_decode4_nibbles`; iq4_xs — d в F32;
  - iq3_xxs / iq3_s: grid-таблицы + знаки.

### Epilogue и публичные объявления
- **`store_dense_bf16(dst, off, v, epi)`** — запись BF16 с epilogue: `add_residual` — `dst[off] += v` (в BF16-арифметике через F32); `squared_relu_tanh` — `squared_relu_tanh_act(v, act_clamp)`; иначе — прямая конверсия.
- Объявления (реализации в сородичах): `s8tc_dequant_rows`, `s8tc_dequant_fp8_rows`, `s8tc_dequant_int8_rows`, `s8tc_gemv_q8(..., split_partial, split_done, epi)`, `s8tc_tiled_gemm_q8`, `s8tc_gated_mix_q8`, `s8tc_silu_q8_fused`, `s8tc_swiglu_q8` — Q8-вход (qs/ds), опциональный split-K, epilogue-выходы.

## src/kernels/dense/nvfp4_quant_120a.cu (224 строки)

NVFP4-квантование активаций с swizzled-скейлами (sm_120a+). `seppia::kernels::dense`.

- Требование: `SEPPIA_HAS_SM120_FAMILY` (иначе `#error`).

### Ядра
- **`quantize_bf16_to_nvfp4_swz_kernel(x_bf16, m, m_pad16, n_blks, k_sf_tiles, inv_act_scale, out_fp4, out_scales_swz)`** — `__launch_bounds__(256)`; один поток = один блок 16 элементов (r = blockIdx.x, kb = blockIdx.y·256 + tid):
  1. `sf_idx = fp8x::sf_128x4_swizzle_idx(r, kb, k_sf_tiles)` — swizzled-индекс скейла;
  2. строка-паддинг (r ≥ m): нули в out_fp4 (при r < m_pad16) + нулевой скейл;
  3. kb ≥ n_blks: только нулевой скейл;
  4. загрузка двух uint4 (`pdl_load_gpu_relaxed_u4`); `blk_amax = max(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1))`;
  5. `raw_sc = (blk_amax · inv_act_scale) / 6.0`; `sc = f32_to_ue4m3_rn(raw_sc)`; `sc_f = e4m3_pos_to_f32(sc)`; `inv_q = inv_act_scale · rcp(sc_f)` (0 если sc = 0);
  6. запись: `out_fp4[(r·n_blks + kb)·8]` = uint2 из двух `quantize_bf16x8_to_e2m1x8`; `out_scales_swz[sf_idx] = sc`.
- `swiglu_f32(g, u)` — BF16-округлённое `silu(g)·u` (`(g/(1+exp(−g)))·u` → `__float2bfloat16_rn` → float).
- `swiglu_bf16x8_to_f32x8(g, u, y[8])` — попарная BF16→F32 + swiglu.
- **`swiglu_quantize_bf16_to_nvfp4_swz_kernel(gate_up_bf16, m, m_pad16, n_blks, k_sf_tiles, inv_act_scale, out_fp4, out_scales_swz)`** — fused SwiGLU + квантование: строка удвоенной ширины (`2·inter`), gate-половина и up-половина; y0/y1 = swiglu по 8; blk_amax по 16; тот же скейл-путь; на SM120 — `f32x8_to_e2m1x8` (isfinite-страховка), иначе нули.

### Публичные функции
- **`quantize_bf16_to_nvfp4_swz(x_bf16, m, k, inv_act_scale, out_fp4, out_scales_swz, stream)`** — проверки (m ≥ 0, k > 0, k % 16 == 0, inv_act_scale конечен > 0; указатели; выравнивание x — 16 B, out_fp4 — 8 B); `n_blks = k >> 4`; `k_sf_tiles = (n_blks + 3) >> 2`; `n_blks_pad = k_sf_tiles << 2`; `m_pad16/m_pad128`; сетка `(m_pad128, ceil(n_blks_pad/256))` × 256 потоков.
- **`swiglu_quantize_bf16_to_nvfp4_swz(gate_up_bf16, m, inter, inv_act_scale, out_fp4, out_scales_swz, stream)`** — аналог для fused gate_up (inter вместо k).

## src/kernels/dense/gemv_topk.cu (362 строки)

Fused GEMV + top-K для MoE-роутера (MMA-путь, bf16/fp8/int8). `seppia::kernels::dense`.

- `k_gemv_topk_max_m = 32`.

### Ядро
- **`mma_k_loop_mb<Fmt, NJ, U, Evict, Pred, Use256B, MB>(acc[MB][4], wa, wb, x, K, m, g, c0, la, lb, wpol, zero_opaque, waited)`** — внутренний K-цикл:
  - `k_cpl` = 16 (квант) / 8 (bf16) элементов на «column-pass»; `k_span = 4·k_cpl`;
  - внешним циклом `jb += U` грузятся `U` двойок uint4 весовых строк (A — строка ra, B — строка rb) через `ld_stream_256b`/`ld_stream` (L2-подсказка); при `Pred` — условные загрузки (нули при невалидности);
  - первый вызов — `pdl_wait_fenced(zero_opaque)` (флаг `waited`);
  - по MB подблокам: строка x `row_x = mb·8 + g` (валидна при row_x < m); `load_x_u4` x0 (и x1 для квант-форматов); `mma_step<Fmt, true>(acc[mb], a_vec, b_vec, x0, x1)` — Tensor Core шаг.
- **`gemv_topk_kernel<Fmt, K, U, Evict, MB>`** — `__launch_bounds__(128, MB==4 ? 2 : 4)`; persistent-сетка по валидным строкам:
  1. shared: `sm_vals/sm_ids[m_cap][k_gemv_topk_max_k]` (текущий топ), `sm_cvals/sm_cids[m_cap][k_tile_rows]` (кандидаты тайла), `sm_cnt`, `sm_kth_val/sm_kth_id` (k-й порог); инициализация: vals = −INFINITY, ids = 0x7FFFFFFF;
  2. варп = 16 строк весов (k_tile_rows = 64); lane: g = lane>>2 (группа строк), t = lane&3 (колонный сдвиг c0 = t·k_cpl);
  3. на тайл: `mma_k_loop_mb` (полный тайл — без предикатов; хвост — Pred=true); `native_row_scale<Fmt>` × acc → `round_bf16`; невалидные строки → −INFINITY;
  4. сравнение с порогом k-го (`topk_better`); если хоть один кандидат beating — `__syncthreads_or`; atomicAdd в `sm_cnt[m]` → слоты кандидатов; затемtid < m: `insert_topk_smem` в отсортированный топ, обновление порога, сброс счётчика;
  5. финал: каждый блок пишет свой срез топ в `stage_vals/stage_ids[(pm·n_blocks + blk)·top_k + pk]`; `pdl_trigger()`.
- **`launch_gemv_topk_mb`** — выбор U: предпочтительный `k_mma_u_bf16`/`k_mma_u_q_proj` (MB = 1) или 2; fallback по делимости K.
- **`launch_gemv_topk`** — MB по m: ≤ 8 → 1; ≤ 16 → 2; иначе 4.
- **`dispatch_gemv_topk_fmt<K, Evict>`** — switch по формату (bf16/fp8/int8; иначе CHECK).

### Публичные функции
- **`supports_gemv_topk(w, m, top_k)`** — m ∈ [1, 32]; top_k ∈ [1, k_gemv_topk_max_k]; `is_native_format(w.format)`; cols ∈ {2304, 2048, 3072}.
- **`gemv_topk(x_bf16, m, k, w, valid_rows, top_k, stage_vals, stage_ids, facts, paths, stream)`**:
  1. проверки (указатели; supports; k == w.cols; `top_k ≤ valid_rows ≤ w.rows`; `validate_weight(w, k, true)`);
  2. `n_blocks = gemv_topk_blocks(valid_rows)`; `use_pdl = paths.pdl && facts.has_pdl`; `use_l2 = paths.l2_evict_first && facts.has_l2_evict_first`;
  3. диспетч по K ∈ {2048, 3072, 2304} × Evict ∈ {first, none}.

## src/kernels/dense/w8a8_gemm.cu (369 строк)

W8A8 INT8 GEMM с BF16-выходом (Tensor Cores, multi-stage cp.async). `seppia::kernels::dense`.

- `k_group_m = 8` — группа M-блоков для L2-локальности (swizzled order обхода блоков).
- `swizzle_u4_byte_off(row, chunk16)` — XOR `((row >> 1) & 3)` раскидывает 8 consecutive 64B-строк по 32 банкам SMEM: `(row·4 + swiz)·16`.
- `ld_b_tile_raw<k_n_tiles>(read_base, ks_xor, b_ld_off, rb)` — `ldmatrix_x4` B-фрагментов (по 2 тайла на вызов), XOR-смещение для второй половины K.
- `unpack_b_tile_in_place<k_n_tiles, k_sign_mag>(rb)` — при sign-magnitude: `i8_sm_word_to_i8x4` (превращение знака/модуля в двуполостный INT8).

### Ядро `w8a8_gemm_bf16_kernel<k_bm, k_bn, k_bk, k_wm, k_wn, k_stages, k_min_ctas, k_sign_mag>`
- `__launch_bounds__(k_wm·k_wn·32, k_min_ctas)`; static_assert: k_bk == 64; k_stages ≥ 2; кратность тайлов варпам; k_m_tiles ≥ 2; SMEM-эпилог влезает; (k_bm·4) и (k_bn·4) кратны числу потоков.
- Dynamic SMEM (обход 48 KiB статического лимита sm_120): `extern __shared__ uint4`; stage = A-блок (k_bm×k_bk) + B-блок (k_bn×k_bk).
- Order блоков: `group_id = blockIdx.x / (k_group_m·grid_n)`; внутри группы — swizzle (rem % group_size_m, rem / group_size_m) → bm/bn.
- cp.async-адресация: `cp_chunk = tid & 3`, `cp_row0 = tid >> 2`;предвычисленные указатели строк A/B (с валидацией границ) и swizzled-смещения назначения.
- `issue_stage(stage_idx, kt)` — 16-байтные cp.async с zero-fill (`bytes = 0`) за границами K.
- Пайплайн: предзагрузка k_stages−1 стадий; в цикле kt: `cp_async_wait<k_stages−2>` + `__syncthreads`; issuance следующей стадии; `ldmatrix_x4` A-фрагментов (ra[2] — двойная буферизация по mt) и B; MMA `mma_m16n8k32_s8`** по (mt, ks): чётные mt — прямой порядок nt, нечётные — обратный (bank-friendly); перелистывание k_sub (0→1) XOR-ит смещение на 32 (вторая половина 64-го K-шага).
- Эпилог: повторное использование SMEM под выход `smem_y` (stride k_bn + 8): `pack_bf16x2(acc·sx·sw)` (x_scales по строкам, w_scales по столбцам, валидация границ → 0); `__syncthreads`; выгрузка в global: векторный uint4-путь (если полный тайл, ldy кратен 8, y выровнен) или поэлементный.

### Лончер и API
- `launch_w8a8_cfg<...>` — dynamic SMEM > 32 KiB → `set_dynamic_smem_once`; запуск `<<<ctas, threads, smem>>>`.
- `launch_w8a8_gemm<k_sign_mag>(args, facts, stream)` — выбор конфига: m ≥ 128, n ≥ 128, ctas ≥ sms → `<128,128,64,2,4,3,2>`; m ≥ 128, ctas_128x64 ≥ sms → `<128,64,64,4,2,4,2>`; иначе `<64,64,64,2,2,4,3>`.
- **`supports_w8a8_gemm(m, n, k, ldx, ldw, ldy, facts)`** — cc_major ≥ 8; m, n > 0; k ≥ 32 и k % 32 == 0; ldx/ldw ≥ k и кратны 16; ldy ≥ n.
- **`w8a8_gemm(args, facts, stream)`** — проверки (нулевые размеры → выход; supports; указатели; 16-байтное выравнивание x_i8/w_i8); `w_sign_mag` → шаблонный флаг распаковки.

## src/kernels/dense/q8_tc_gemm.cu (451 строка)

Q8 (INT8-активации × Q8_0-веса) GEMM на Tensor Cores с FP16-скейлами. `seppia::kernels::dense`.

### Хелперы
- `k_group_m = 8` (группы M-блоков для L2-локальности).
- **`mma_m16n8k32_s8_bias(d[4], a[4], b0, b1)`** — PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` с фиксированным C-операндом `k_bias = 0x4B400000` (= 12582912.0 в F32-битовании): результат `d = A·B + bias` в INT32; вычитание bias делается позже как `float(d) − 12582912.0f` (трюк: INT32-битовое представление 12582912.0 как float совмещает «bias» и точное вычитание через F32-арифметику).
- `cp_async8_z(smem_dst, gmem_src, src_bytes)` — 8-байтовый cp.async с zero-fill.
- `swizzle_u4_byte_off(row, chunk16)` — XOR `((row >> 1) & 3)` (bank-конфликты).

### Ядро квантования активаций
- **`quantize_act_q8_tc_kernel(x, total_blocks, out_i8, out_d)`** — `__launch_bounds__(256)`; 64 блока-по-32 на CTA; `gl = tid & 3` (четверть блока), `blk = blockIdx.x·64 + (tid >> 2)`; загрузка uint4 (8 BF16) → F32; amax по 8 + shuffle-xor (2, 1) — редукция по 4 lane; `valid_quant_amax` + `quant_scale_pair(amax, 127, d, inv_d)`; `q[i] = clamp(round(f·inv_d), ±127)`; упаковка 4+4 байт в uint2; gl == 0 пишет `out_d[blk] = d`.

### Основное ядро
- **`q8_tc_gemm_bf16_kernel<k_split_w>(x_i8, x_d, w_data, w_scales, y_bf16, ldy, m, n, k)`** — `__launch_bounds__(256, 2)`; фиксированная геометрия: k_bm = 128, k_bn = 64, k_bk = 64, k_wm = 4, k_wn = 2, k_stages = 3; SMEM-стадия 13824 байта (static_assert), всего 41472 ≤ 49152: A (128×64 i8) + B (64×64 i8) + A-скейлы (float2 на строку: 2 float на K-половину) + B-скейлы (512 байт: uint16 FP16 на столбец × 2 K-половины).
- Обход блоков — групповой swizzle (k_group_m = 8): bm/bn из group_id/rem.
- cp.async-загрузка стадии: A — 2 итерации × 16 байт на строку (swizzled); A-скейлы — `cp_async8_z` (tid < 128); B:
  - `k_split_w` (веса с отдельными FP16-скейлами): B-код — cp_async16; B-скейлы — `cp_async4_z` из `w_scales + row·n_blks_k`;
  - иначе (встроенные Q8_0-блоки по 68 байт на K-блок): распаковка через `__ldg` + `__byte_perm(prev, nxt, 0x5432)` (сборка 4-байтных слов из потока 32-битных загрузок); bd_dst — FP16-скейлы; невалидные строки — нули.
- главный цикл kt: `cp_async_wait<k_stages−2>` + `__syncthreads`; выдача следующей стадии; по ks ∈ {0, 1} (половины K-шага 32): `ldmatrix_x4` B-фрагментов и A-фрагментов с XOR-смещениями; A-скейлы `ad_s` (float2: x для ks=0, y для ks=1); B-скейлы `bd_s` (uint32:lower/upper half); **`mma_m16n8k32_s8_bias`** на каждый (mt, nt); накопление: `acc = fma(float(t) − 12582912.0f, ad·bd, acc)`; asm-барьер `"" : "+f"(acc...)` против оптимизаций.
- Эпилог: `pack_bf16x2` в SMEM (stride k_bn + 8); `__syncthreads`; выгрузка в global: векторный uint4-путь (vec_ok: полный тайл, ldy кратен 8, кол-база кратна 8, y выровнен) или поэлементный с проверкой `col4 + j < n_rem`.

### Публичные функции
- `supports_q8_tc_gemm_shape(w, facts)` — делегат `weights::supports_q8_tc_gemm_shape`.
- `supports_q8_tc_gemm(w, m, facts)` — + `m ≥ k_q8_tc_min_m`.
- **`quantize_act_q8_tc(x_bf16, m, k, out_i8, out_d, stream)`** — проверки (k % 32 == 0; выравнивание x — 16 B, out_i8 — 8 B); `total_blocks = m·(k/32)`; сетка `ceil(total_blocks/64)` × 256.
- **`q8_tc_gemm(args, facts, stream)`** — проверки (w != null; m ≥ 1; supports; указатели; ldy ≥ rows; выравнивание x_i8/x_d); grid = grid_m·grid_n; `split_w = (w->scales != nullptr)`; `dispatch_bool` → шаблонный флаг; запуск `<<<grid, 256, 41472>>>`; `cudaGetLastError`.

## src/kernels/dense/s8tc_tiled.cu (471 строка)

Tiled S8TC GEMM: Q8-активации × тайловые S8TC-веса (Tensor Cores), multi-stage cp.async. `seppia::kernels::dense`.

### Константы SMEM
- `k_s8tc_tiled_k_stage = 4` (K-блоков на стадию), `k_s8tc_tiled_stages = 3`, `k_s8tc_tiled_qs_stride = 36`, `k_s8tc_tiled_ds_stride = 4`.
- `s8tc_tiled_qs_stage_elems<NOCT>() = NOCT·8·36`; `s8tc_tiled_ds_stage_elems<NOCT>() = NOCT·8·4`; `s8tc_tiled_qs_total_bytes` (align 16); `s8tc_tiled_smem_bytes<NOCT>()` = qs + ds (align 16).
- static_assert: NOCT 4/8 ≤ 49152; NOCT 16 — > 49152 и ≤ 101376 (нужен opt-in).

### Ядро `s8tc_tiled_gemm_q8_kernel<Fmt, RowWarps, KWarps, NOCT, Evict>`
- `__launch_bounds__(RowWarps·KWarps·32, (NOCT ≤ 8 && warps ≤ 8) ? 2 : 1)`; static_assert KWarps ∈ {1, 2, 4}.
- `k_bn = NOCT·8` (M-строек на блок); `k_tb = s8tc_tile_bytes_ct<Fmt>()`; `k_prefetch_w` — предзагрузка тайлов (NOCT ≤ 8 или warps ≤ 8; не для iq3_xxs/iq3_s).
- SMEM: `sm_qs` (int32) + `sm_ds` (float2) после qs-области.
- Сетка: `m_off = blockIdx.x·k_bn` (проверка `active_m`); `blockIdx.y` — полоса RowWarps·16 строк N; `rw`/`kw` — роли варпов (KWarps = 1: kw = 0); `tile_idx = blockIdx.y·RowWarps + rw`; `row0 = tile_idx·16`; валидность тайла.
- Указатели: `tp` — тайловый массив весов (`tile_idx·n_blks·k_tb`); `q8_qs_sub`/`q8_ds_sub` — Q8-активации; `wpol = l2::policy<Evict>()`.
- **`issue_stage(stage_idx, buf_idx)`** — cp.async-загрузка стадии: qs (`k_bn·8` чанков по 16 байт, stride 36 int32; невалидные строки → 0 байт) и ds (`k_bn·2` чанков float2, stride 4).
- **`mma_one_blk(rt, qs_buf, ds_buf, k)`** — MMA одного K-блока: `unpack_raw_tile<Fmt>` → a0..a3 (INT32-кваптлеты весов) + dw0/dm0/dw1/dm1 (скейлы); по октетам oct: `b0 = qs[mg·36 + k·8 + gth]`, `b1 = qs[... + 4]`; три ветки формата:
  - **q6_k/q3_k**: два MMA (a_lo = {a0, a1, 0, 0} с b0 → dw-вклад; a_hi = {0, 0, a2, a3} с b1 → dm-вклад); `acc += fma(scale·ds, s, acc)`;
  - **q4_k/q5_k**: один MMA; `acc = fma(dw·ds.x, s, fma(−dm, ds.y, acc))` (d + dmin-член из float2);
  - **прочие**: один MMA; `acc += fma(dw·ds.x, s, acc)`.
- **`compute_stage(stage_idx, buf_idx)`** — KWarps == 1: последовательно по k с программным конвейером prefetch (rt_nxt грузится до mma_one_blk текущего); иначе — по `k = kw; k += KWarps` (каждый варп-группа K).
- Пайплайн: `pdl_wait()`; issue stage 0/1 + commit; цикл `n_stages − 2`: `cp_async_wait<1>` + sync → compute → sync → issue (s+2) в next_buf (кольцо из 3 буферов: `(buf + 2 >= 3) ? buf − 1 : buf + 2`); финальные две стадии с `wait<1>`/`wait<0>`.
- **Эпилог**:
  - KWarps == 1: прямая запись `store_dense_bf16(out_bf16, (m_off + lm)·rows + r, acc, epi)` (r0 = row0 + gid, r1 = r0 + 8; валидация границ);
  - KWarps > 1: cross-warp редукция через SMEM (`sm_red`, stride `k_red_stride = 9`; static_assert влезает): каждый kw пишет свои acc; sync; по `k_bm·8` элементам: сумма по KWarps → `store_dense_bf16`; по октетам с `__syncthreads`;
  - `pdl_trigger()`.

### Лончеры
- **`launch_s8tc_tiled_impl<Fmt, RowWarps, KWarps, NOCT, Evict>`** — SMEM > 49152 → `set_dynamic_smem_once(..., true)` (max carveout); `n_tiles = (rows + 15) >> 4`; gm/gy; `pdl_launch(...)`.
- **`launch_s8tc_tiled_noct<Fmt, NOCT>`** — `evict = use_l2 && (gm == 1)` (evict-first только при одном M-блоке); `use_k1 = (n_blks ≤ 8) && (ceil(n_tiles/4) ≥ eff_sms)` (мало K-блоков и много тайлов → KWarps = 1); `l2::dispatch_evict`; выбор (RowWarps, KWarps): use_k1 → (8, 1), иначе (2, 4).
- **`s8tc_tiled_gemm_q8(w, m, q8_qs, q8_ds, out_bf16, facts, use_pdl, use_l2, stream, epi)`**:
  1. проверки: layout == s8tc_16x32, row_map == null, указатели, `0 < m ≤ k_small_gemm_max_m`, cols ≥ 256 и кратность 256, `s8tc_matrix_bytes > 0`;
  2. `fits_l2_half = l2_bytes > 0 && 2·wb ≤ l2_bytes`; `want_noct16 = (m > 64) && (!fits_l2_half || n_tiles ≥ eff_sms·4)`; `can_noct16 = smem_block_optin_bytes ≥ smem_bytes<16>`; при m > 64 и !can_noct16 — `perf::state().note("s8tc_tiled_noct8_fallback", ...)`;
  3. `use_noct4 = (m ≤ 32)`; `dispatch_s8tc_fmt` → лончер с NOCT ∈ {16, 4, 8}.

## src/kernels/dense/mix.cu (489 строк)

Слои «смешивания» (residual-mix + RMSNorm + опциональный MoE-роутер, fused). `seppia::kernels::dense`.

### Prefill-ядро
- **`mix_prefill_one<Ns, Q, HasOutBf16, HasOutF32>(a, m, bp, pol_first, red2, red3)`** — обработка одной строки (4 канала на поток, `ch = 4·tid`):
  - загрузка Ns блоков-слагаемых (`bp[i]`, `ld_stream_256b<Evict::none>`) + base (`a.base`) + write (`a.write`, evict-first с `pol_first`); `nw` = сумма; `a.partial` — сохранение промежуточной суммы;
  - **skip-путь** (`Ns == 1 && Q == 1`): прямой выход — F32-копия nw; при BF16-выходе: sumsq-редукция (`mix_sum_part`/`mix_sum_total` через red3), `rinv = rsqrt(ss/k_h + eps)`, умножение на `norm_w`, `store_bf16x4`;
  - иначе: `p[i] = dot4(s[i], s[i])`; для каждого запроса j: `p[Ns + j·Ns + i] = dot4(q_j, s[i])`; блочные редукции (red2); `rinv[i] = rsqrt(v[i]/k_h + eps)`; нормализация s[i]; для каждого запроса: `softmax_weights<Ns>` → смешанная сумма `o = Σ pr[i]·s[i]`; выход F32 (при Q ≥ 3 и только-F32 — `l2::st16<Evict::first>`); при BF16-выходе — sumsq по mixed, редукция (red3), нормализация и `store_bf16x4` с norm_w[j].
- **`mix_prefill_kernel<Ns, Q, HasOutBf16, HasOutF32>`** — `__launch_bounds__(k_mix_t_pf)`; shared red2/red3; один блок на строку (blockIdx.x = m); `pol_first = l2::policy<Evict::first>()`.
- **`mix_pair_prefill_kernel<Ns, Q>`** — два набора аргументов (a: Ns блоков; b: 2 блока, Q = 4): индексы < a.m → путь a, иначе путь b (индекс − a.m).

### Decode-ядро
- **`mix_kernel<Ns, Q, HasCopies, HasEdit>`** — `__launch_bounds__(k_mix_t_dec)`; red1/red2/red3; делегат `mix_token<k_mix_t_dec, Ns, Q, HasCopies, HasEdit, true, false, true>` (реализация в `mix_device.cuh`).
- **`mix_pair_kernel<Ns, Q>`** — pair-версия: a-путь (индекс < a.m) и b-путь (`mix_token<..., 2, 4, false, true, false, false, true>`).

### fused Mix+Router ядра
- **`router_fast_kernel<Cl, M, Evict>`** — `__launch_bounds__(k_l2_nt, 2)`; Cl ∈ {64, 128}; `k_rpc = k_experts / Cl` (экспертов на ранг); shared red + s_last; `prefetch_router_weights<k_rpc, Evict>` в регистры; `pdl_wait_fenced(rt.zero_opaque)`; `router_dot_finish<Cl, M, false>` (dot-произведение x×w + редукция + счётчики).
- **`mix_router_local_kernel<Ns, Cl, M, Evict>`** — `__launch_bounds__(k_l2_nt, 1)`; shared `sx[M][k_h]` (BF16-выход mix) + union MixSmem/RouterSmem; цикл по m: `mix_token<...>` (без редукционных буферов наружу); затем `router_dot_finish<Cl, M, false>` по `sx`.
- **`mix_router_kernel<Ns, Cl, M, HasCopies, Evict>`** — cooperative-версия: `__launch_bounds__(k_l2_nt, (Cl == 32 && M == 8) ? 1 : 2)`; блоки < M — mix-путь + `release_prod_counter(cnt_prod)`; остальные — ранги роутера: prefetch весов, `sync::coop_wait_producers(coop, cnt_prod, M)`, `router_dot_finish<Cl, M, true>`.

### Лончеры
- **`launch_mix_ns_q<Ns, Q>(m, a, use_pdl, stream)`** — prefill-путь (m > k_max_batch_decode_m, без copies/edit/new_bf16/out_copy): `dispatch_bool` по out_bf16/out_f32 → `mix_prefill_kernel` (без PDL); decode-путь: `dispatch_bool` по copies/edit → `mix_kernel` (с PDL).
- **`launch_pair_q<Ns>(q, m, a, b, use_pdl, stream)`** — q ∈ {1, 3}; pf-условие (prefill для обоих, только F32-выходы); `mix_pair_prefill_kernel` / `mix_pair_kernel` с сеткой 2·m.
- **`launch_mix_router_cl<Ns, M, HasCopies, Evict>(sms, ma, rt, counters, use_pdl, stream)`** — M ≤ 2 и без copies: `mix_router_local_kernel` если `fits_resident_grid`; иначе cooperative `mix_router_kernel` (`try_launch_coop`, need = M + Cl); выбор Cl: M ≤ 2 → 32; иначе при sms ≥ 160 — 128, fallback 32.
- `launch_mix_router_m<M, Evict>` — `dispatch_bool(has_copies)` × `dispatch_ns` → `launch_mix_router_cl`.
- `launch_router_fast_l2_impl<M, Evict>` — Cl = 128 при sms > k_experts, иначе 64; `router_fast_kernel` с `router_counter_slot<Cl>`.

### Публичные функции
- **`validate_mix_args(p)`** — проверки: base или write; m ≥ 1; nblocks ∈ 0..5 (k_max_mix_blocks); blocks при nblocks > 0; queries_count ∈ 1..4; ablation-требования (ablation_dir/params; detector для detected); queries при non-skip; norm_w при out_bf16; кратность stride 4; out_copy требует out_bf16 и queries_count == 1; copies — 16-байтная кратность; хотя бы один выход; сборка `MixKernelArgs` (zero_opaque = 0).
- `launch_router_fast_l2(args, sms, use_pdl, use_l2, stream)` — `make_router_l2_args`; `dispatch_m(m)` (1..8) × `dispatch_evict` → `launch_router_fast_l2_impl`.
- **`mix(args, paths, stream)`** — validate; `dispatch_ns(nblocks + 1)` × `dispatch_m<1, 4>(queries_count)` → `launch_mix_ns_q`.
- **`mix_pair(primary, msg, paths, stream)`** — проверки (msg: nblocks == 1, queries_count == 4; равные m; без copies); `dispatch_ns(primary.nblocks + 1)` (1..4 → k_ns 2..5) → `launch_pair_q`.
- **`mix_router(mix_args, router_args, facts, paths, stream)`** — `resolve_gates_router_mode`; `can_fuse`: mode == non_coop && facts.has_coop_launch && is_fast_m(m) && без edit && m равны && queries_count == 1 && out_bf16 == router x_bf16 && sms > 0 && scratch/counters достаточны; при fusion — `dispatch_fast_m` × `dispatch_evict` → `launch_mix_router_m`; если не запустилось — fallback: `mix(...)` + `router(...)` раздельно.

## src/kernels/dense/mix_device.cuh (638 строк)

Device-ядро «смешивания» и fused-роутера (общие примитивы для mix.cu). `seppia::kernels::dense::detail`.

### Константы
- `k_ref_w = k_h / 4 / 32 = 18` (варпов на строку при 4 каналах на поток); `k_mix_t_pf = 576` (потоков prefill); `k_mix_t_dec = 192`;
- `k_experts = 128`; `k_l2_nw = 9` (варпов роутера); `k_l2_nt = 288` (потоков); `k_l2_grps = 36`;
- static_assert: k_h % k_l2_nt == 0 (8 элементов на поток); k_ref_w % k_l2_nw == 0; k_mix_t_pf == 576.

### Структуры
- **`MixKernelArgs`** — `blocks` (массив указателей F32-блоков), `base`, `write`, `visit` (weights::edit::Visit), `partial`, `queries`, `norm_w`, `out_bf16`, `out_f32`, `new_bf16` + stride, `out_copy` + stride, `copies[2]` (MixRowCopy), `m`, `zero_opaque`.
- **`RouterL2Args`** — `x`, `w` (BF16), `bias`, `idx`, `wts`, `ws_logits` (scratch), `zero_opaque`.
- **`MixSmem<Red2Slots, Red3Slots>`** — `red1[1]`, `red2[k_ref_w·Red2Slots]`, `red3[k_ref_w·Red3Slots]`.
- **`RouterSmem`** — `red[k_l2_nw·32]`, `s_last`.
- **`GateSmem<M>`** — `gall[M][k_gate_rank]` (align 16), `red`, `s_rinv[M]`, `s_last`.

### Хелперы
- `u4_to_f4(u)` — битовая интерпретация uint4 → float4.
- `sumsq4(a)` — явный порядок FMA (`__fmaf_rn`/`__fmul_rn`) для bit-exact совпадения с эталонным round-порядком Kernel.
- `sumsq4_fma(v)` — вариант без RN-гарантий.
- `scale4(a, s)` — масштабирование float4.
- `softmax_weights<Ns>(scores, rinv, pr)` — `lg[i] = scores[i]·rinv[i]/48`; max-стабилизация; exp; нормализация.
- `mix_sum_part<Kw, N>(v, scratch, u)` — частичная редукция: N == slots → `group_reduce_sum<32>` + запись lane 0; иначе `reduce_scatter<32, N>`.
- `mix_sum_total<N>(out, scratch)` — сумма по k_ref_w варпам + `__shfl_sync` broadcast.

### `mix_token<Threads, Ns, Q, HasCopies, HasEdit, HasOutBf16, WriteNormBf16, LaunchDep, LocalOut>`
Основное device-функция-ядро (Threads ∈ {192, 288}):
1. `k_w = Threads/32`; `k_v = k_ref_w/k_w` (итераций на поток); `k_skip = (Ns == 1 && Q == 1)`; `k_nv = Ns + Q·Ns`; префетч-флаги queries/norm_w (192 потока или Q == 1);
2. префетч: queries q[j][u], ablation-направление r4[u], norm_w g4[j][u]; параметры абляции aw/ac/alo/atau из `ablation_params` (float4);
3. `pdl_wait_fenced(a.zero_opaque)`; при `LaunchDep` — `pdl_launch_dependents()`;
4. **copies** (HasCopies, do_global): загрузка `pdl_load_dep_u4` строк src → запись dst (квантами по Threads·4); хвост — прямой float4-цикл;
5. загрузка блоков s[i][u], base nw[u], write y[u];
6. **write-путь**: ablation — coeff: detected-режим — два dot-произведения (y·r4 и y·detector) через red1; `coeff = (d[1] > atau) ? aw·max(d[0] − ac, alo) : 0`; иначе `coeff = aw·max(d − ac, alo)`; вычитание `y −= coeff·r4`; затем `nw += y` (или nw = y без base);
7. **steer**: `nw += steer_alpha · steer_vec`;
8. выходы partial/new_bf16 (`store_bf16x4`);
9. **skip-путь** (Ns == 1, Q == 1): sumsq → редукция red3 → rinv → out_f32; BF16: нормализация × norm_w → out_bf16 (+ out_copy для j == 0); WriteNormBf16 — отдельный BF16-выход (global или local);
10. **общий путь**: p[i] = dot4(s[i], s[i]); p[Ns + j·Ns + i] = dot4(q_j, s[i]); редукция red2; rinv[i]; нормализация s[i]; по запросам j: `softmax_weights` → pr; mixed[o] = Σ pr[i]·s[i][u]; out_f32 (global/local); BF16-выход: sumsq mixed → red3 → r → нормализация × norm_w[j] → out_bf16 (+ out_copy j == 0; local_bf16); WriteNormBf16 — слоты j < norm_bf16_max_q.

### Роутерные хелперы
- `router_counter_slot<Cl>()` — 1 (Cl = 128) / 2 (Cl = 64); `mix_router_counter_slot<Cl>()` — 5 / 33.
- `release_prod_counter(cnt_prod)` — `__syncthreads` + `atom.add.release.gpu.global.u32` (flush записей продюсера в L2 для консьюмеров).
- `round_bf16x8(a, b, s, out[8])` — round_bf16(a·s), round_bf16(b·s).
- `dot_f32x8(a, b)` — FMA-скалярное произведение 8 элементов.
- `sum_l2_warps(red, slot, stride = 32)` — сумма по k_l2_nw варпам.
- `prefetch_router_weights<Rpc, Evict>(w, e0, col, wpol, wv)` — Rpc×256-битных загрузок строк весов.
- **`router_dot_finish<Cl, M, UseCgX>(rt, rank, x_src, wv, red, cnt_rt, s_last, cnt_prod_to_reset)`**:
  1. acc[k_rpc·M]: распаковка x (BF16→F32) и весов, `dot_f32x8`;
  2. `reduce_to_smem<k_n>`; t < k_n: `__stcg(ws_logits + m·k_experts + e0 + r, sum)`;
  3. `arrive_last_cta_mono<Cl>` — последний CTA: сброс prod-счётчика (release), `pdl_trigger_safe`, по варпу на строку: `warp_select_top8<true>` (top-8 из 128 logits).
- `has_visit_edit(v)` — ablation с направлением или steer; `is_fast_m(m)` — m ∈ {1, 2, 4, 6, 8}.
- `make_router_l2_args(args)` — сборка RouterL2Args из `Router`.
- `dispatch_ns(ns, err, fn)` — `dispatch_m<1, 6>`; `dispatch_fast_m(m, fn)` — switch по {1,2,4,6,8}.
- `MixKernelArgs validate_mix_args(const Mix& p)` — объявление (реализация в mix.cu).

## src/kernels/dense/small_gemm.cu (538 строк)

Малые GEMM (m ≤ k_small_gemm_max_m): Q8-квантованные веса, fused gated-mix, bf16 dot. `seppia::kernels::dense`.

- Константы: `k_gated_mix_max_m = k_small_gemm_max_m`; `k_gated_mix_max_rows = 1024`; `k_gated_mix_max_groups = 8`.
- `dp4a_u4_q8(a, b)` — 4×`__dp4a` по uint4 (16 INT8-пар) → INT32.

### Ядра
- **`quantize_x_q8_1_dyn_kernel<NeedsSum>(x, m_total, cols, nblocks, q8_qs, q8_ds)`** — `__launch_bounds__(128)`; 4 варпа на блок; idx = blockIdx·4 + warp; m = idx/nblocks, b = idx%nblocks; `quantize_x32_warp` (32 BF16 → 8 INT32 + (d, s)); lane 0 пишет ds.
- **`small_gemm_q8_0_down_f32_kernel<Evict>(w_qs, w_ds, rows, cols, in_qs, in_ds, m, out_f32)`** — `__launch_bounds__(256, 3)`; split-Q8_0 down-проекция в F32: варп = строка (blockIdx.x·8 + wid); m-октады по 8 (blockIdx.y); цикл по Q8-блокам kb (lane-шаг 32): загрузка весов `ld_stream<Evict>` (2×uint4 = 32 INT8) + FP16-скейл; по mi < m_cnt: dp4a вес×вход; `acc[mi] += wd·xd·dp`; финал: `warp_reduce_sum` → lane 0 пишет `out_f32[(m_base+mi)·rows + row]`.
- **`small_gemm_silu_q8_emit_kernel(down_f32, m, w_rows, tail_out, q8_qs_out, q8_ds_out, silu_rows, tail_rows, silu_nblocks, pre_scale, tail_scale)`** — blockIdx.x = mi; row = blockIdx.y·256 + tid; строки < silu_rows: SiLU (`scaled = round_bf16(total)·pre_scale`; `sv = scaled/(1+exp(−scaled))`) → BF16-биты → `quantize_f32_warp32<true>` (квантование 32 элементов варпом) → q8_qs_out/q8_ds_out; block 0: tail-строки — `tail_out = tail_scale/(1+exp(−scaled))`.
- **`small_gemm_q8_0_gated_mix_kernel<Evict>(w_qs, w_ds, silu_rows, groups, group_dim, lo_qs, lo_ds, xn, m, out_bf16, tap_out, tap_row_elems, tap_col_offset, q8_qs_out, q8_ds_out)`** — `__launch_bounds__(256, 4)`; shared `s_out[8][32]` (BF16-биты выхода); варп = 4 канала × 8 K-lane; d = tile32·32 + ch; по группам g: dot-произведение весов (split Q8_0) с lo-квантами; редукция по 8 lane (xor 4/2/1); `sig = sigmoid(round_bf16(v))`; `acc[mi] += xn[(m·groups + g)·group_dim + d]·sig`; финал: `acc/groups` → BF16-биты в out_bf16 + tap_out; при q8_qs_out — `emit_q8_blk_warp32` (квантование выхода в Q8).
- **`bf16_row1_dot_kernel(x, w, cols, out)`** — dot-произведение BF16-строки на 1-строечные веса: uint4-чанки по 8 элементов; FMA-пары; варп-редукция + shared sm_red[8] + варп-0 редукция; `out[m] = __float2bfloat16_rn(v)`.

### Публичные функции
- **`supports_small_gemm_q8(w, m)`** — m ∈ (k_max_decode_m, k_small_gemm_max_m]; layout s8tc_16x32; row_map == null; rows > 0; cols ≥ 256 и кратность 256; data выровнена (или null); `s8tc_supports_format`.
- `small_gemm_q8_scratch_bytes(m, cols)` — align256(m·nblocks·8·4) + align256(m·nblocks·8) (qs + ds).
- **`prepare_small_gemm_q8(x_bf16, m, cols, needs_sum, ws, ws_bytes, stream)`** — проверки; разбивка ws на qs/ds; запуск `quantize_x_q8_1_dyn_kernel` (сетка (m·nblocks+3)/4 × 128).
- **`small_gemm_bf16(x_bf16, m, cols, w, out_bf16, ws, ws_bytes, x_q8_ready, facts, paths, stream, epi, q8_ws)`** — если !x_q8_ready — prepare; маршрутизация: `m > k_max_batch_decode_m || (m > 16 && epi ≠ none)` → `s8tc_tiled_gemm_q8`; иначе → `s8tc_gemv_q8` (split_partial/split_done из q8_ws).
- **`supports_small_gemm_gated_mix(down_w, up_w, m, silu_rows, tail_rows, groups, group_dim)`** — groups ∈ 1..8; silu_rows > 0, кратность 32; tail_rows ∈ 0..32; silu_rows + tail_rows == down_w.rows ≤ 1024; group_dim > 0 кратность 32; groups·group_dim == up_w.rows; up_w.cols == silu_rows; split-Q8_0-ветка: m ∈ (k_max_decode_m, k_gated_mix_max_m], down cols > 0 кратность 32; иначе: m ∈ (k_max_batch_decode_m, k_gated_mix_max_m]; groups == 4; silu_rows == 256; оба веса s8tc_16x32 + поддерживаемый формат + row_map == null + выравнивание 16; down cols кратность 256 и cols >> 8 ≥ 8.
- `small_gemm_gated_mix_scratch_bytes(m, in_cols, down_rows, silu_rows)` — in_qs/in_ds/lo_qs/lo_ds/part (align 256 каждая).
- **`small_gemm_gated_mix(xn_bf16, m, in_cols, down_w, up_w, silu_rows, tail_rows, groups, group_dim, pre_scale, tail_scale, tail_out, out_bf16, tap_out, tap_row_elems, tap_col_offset, ws, ws_bytes, facts, paths, stream, q8_out_slot, q8_ws)`**:
  1. проверки + разбивка ws (in_qs/in_ds/lo_qs/lo_ds/part);
  2. квантование xn (`quantize_x_q8_1_dyn_kernel`, needs_sum по формату down_w);
  3. down-проекция: split_q8 → `small_gemm_q8_0_down_f32_kernel` (Evict first/none по use_l2); иначе → `s8tc_gemv_q8` (out = part);
  4. SiLU + эмиссия: `small_gemm_silu_q8_emit_kernel` (сетка m × ceil(silu_rows/256));
  5. up-проекция: split_q8 → `small_gemm_q8_0_gated_mix_kernel` (сетка (group_dim>>5) × ceil(m/8)); иначе → `s8tc_gated_mix_q8` (GatedMixSpec: groups/group_dim/emit_q8/tap);
  6. emit_q8 (q8_out_slot ≥ 0) требует m ≤ k_max_batch_decode_m и (group_dim>>5) ≤ k_q8_max_blocks.
- **`supports_bf16_row1_dot(w)`** — bf16; rows == 1; cols > 0 кратность 8; row_map == null; data выровнена.
- **`bf16_row1_dot(x_bf16, m, w, out_bf16, stream)`** — проверки; `bf16_row1_dot_kernel<<<m, 256>>>`.
- Заглушки без `SEPPIA_HAS_SM120A`: `pick_block_gemm_120a_path` → none; `supports_block_gemm_120a` → false; `block_gemm_120a_scratch_bytes` → 0; `block_gemm_120a` → `SEPPIA_CHECK(false)`.

## src/kernels/dense/s8tc_topk_stage1.cu (546 строк)

Stage-1 top-K/argmax по Q6_K-тайлам (logits-таблица MoE). `seppia::kernels::dense`.

- **`s8tc_q6k_argmax_stage1_kernel<BT, Evict>(w_tiles, cols, valid_vocab, m_total, q8_qs, q8_ds, stage_vals, stage_ids)`** — `__launch_bounds__(128, BT ≥ 8 ? 3 : 4)`; argmax (top_k = 1):
  - shared `sm_best_v/sm_best_i[4 варпа][BT·8]`; инициализация −INFINITY / 0x7FFFFFFF;
  - m_base = blockIdx.y·k_m_tile; persistent-цикл по tile_idx (варпы: tile = blockIdx.x·4 + warp, шаг gridDim.x·4);
  - на тайл: `fetch_q6k_stream_tile<Evict>` (программный конвейер cur/nxt по nblocks); `mma_raw_tile_step<q6_k, BT>` — MMA-шаг по K-блоку;
  - argmax по строкам: r0 = tile·16 + gid, r1 = r0 + 8; `round_bf16(acc)`; `topk_better`; варп-редукция `__shfl_xor_sync` (off 16..4); gid == 0 обновляет sm_best;
  - финал: tid < m_rem — слияние 4 варпов → `stage_vals/stage_ids[(m_base+tid)·n_blocks + blk]`.
- **`s8tc_q6k_topk_b8_8w_kernel<MaxK, Evict>`** — `__launch_bounds__(256, 3)`; вариант «8 варпов, весь K в SMEM»: shared `sm_qs[64][8][9]` (Q8-коды входов), `sm_d[64][8]`, `sm_red[2][8][8][17]`, `sm_vals/sm_ids[8][MaxK]`, `sm_kth_v/i[8]`; загрузка входов в SMEM (`__ldg`); по тайлам: ручной Q6_K-decode (a0..a3 через `__vsub4`), два `mma_m16n8k32_s8` (a_lo/a_hi), накопление acc0..acc3 с d0/d1 и half2-скейлами f0/f1; запись sm_red; `tid < 128`: сумма 8 варпов (фиксированный порядок скобок), `round_bf16`, сравнение с kth-порогом, `__ballot_sync`; ri == 0 вставляет победителей через `insert_topk_smem`; обновление kth; финал — запись stage.
- **`s8tc_q6k_topk_stage1_kernel<BT, MaxK, Evict>`** — `__launch_bounds__(128, BT ≥ 8 ? 2 : 4)`;универсальный вариант: 4 варпа, K-блоки делятся между варпами (blk0/blk1 = warp·nblocks >> 2); `mma_raw_tile_step<q6_k, BT>`; по bt-подблокам: sm_red → sync → сумма 4 варпов → `topk_better` с kth → ballot → `insert_topk_smem` → kth; финал — stage-запись.
- **`launch_s8tc_argmax_bt<BT>`** — сетка (n_blocks, ceil(m/(BT·8))); Evict first/none по use_l2.
- **`launch_s8tc_topk_cfg<BT, MaxK>`** — BT == 1 и (cols>>5) ≤ 64 → `topk_b8_8w` (256 потоков, `set_smem_carveout_once(fn, 100)`); иначе `topk_stage1_kernel` (128 потоков, carveout 100).
- **`detail::launch_s8tc_q6k_topk_stage1(...)`** — top_k == 1 → argmax BT = 1; top_k ≤ 32 → cfg<1, 32>; иначе cfg<1, 64>.

## src/kernels/dense/fp8_a16.cu (554 строки)

FP8-веса × BF16-активации (A16-путь) с эпilogue-библиотекой. `seppia::kernels::dense`.

### Хелперы
- `make_weight_view(w)` — `WeightView{w0 = w.data, s0 = w.scales, w1/s1 = null, row_map, rows, cols}`.
- `make_pair_weight_view(w_gate, w_up)` — stacked-режим (w_up == null): чётные rows, half = rows >> 1, w1 = w0 + half·cols, s1 = s0 + half; иначе — проверка совместимости (fp8, row_major, scales, row_map == null) и две независимые половины.
- `validate_fp8_dense(w, allow_row_map)` — `weights::validate_dense` + формат fp8 + row_major + scales.
- `dispatch_residual_streams<HasAdd, HasBias, DstIsF32>` — `ScaledResidualAdd<..., k_s>` (k_s = stream_count: 1, 4, или 0-общий); `launch_epilogue`.

### Ядра
- **`fp8_proj_kernel<M, Evict>(w, scales, row_map, rows, cols, xin, segments, nseg, out, zero_opaque)`** — `__launch_bounds__(128, 4)`; сегментированный проекшн: warp = строка (blockIdx.x·4 + warp); поиск сегмента (b, e, in_idx) линейным просмотром `segments` (3 int на сегмент, `pdl_coherent`); row_map → wr; фазы по 256 колонок: конвейер `ld_stream_u2_256b` (cur/nxt); распаковка E4M3 (`e4m3x2_word_to_f32x2` ×4: low/high половина cur.x/cur.y); FMA с BF16-входом (bf16_lo/hi_to_f32); `pdl_wait_fenced` + `pdl_launch_dependents`; финал: `warp_reduce_sum(acc)·scale` → `round_bf16` → `out[m·rows + row]`.
- **`fp8_proj_conv_kernel<M, Tree, Evict>(...)`** — аналог + свёрточный эпilogue: `ConvEpiState<M, Tree>{act, conv_w, conv_state, out, conv_hist, tree_mask}`; lane 0 вызывает `epi.store_row(c, vals)` (tree-маска для speculative-деревьев).
- `launch_fp8_proj_m<M>` / `launch_fp8_proj_conv_mt<M, Tree>` — сетка (rows+3)/4, 128 потоков, `pdl_launch` с Evict first/none.

### Публичные функции
- **`supports_fp8_a16(w, m)`** — m ∈ [1, k_fp8_a16_max_m]; fp8; row_major; data/scales != null; rows/cols > 0; cols % 16 == 0.
- `fp8_a16_scratch_bytes(rows, cols, m, facts, pair_rows)` — `split_k_bytes(...)` (m ≤ 1 → 0).
- **`fp8_a16_bf16(x_bf16, m, w, out_bf16, out_ld, ws, facts, paths, stream, epi)`** — чанки по k_fp8_a16_max_m (при m > макс — `note_fallback_once("m_gt_32_chunked")`); epilogue: add_residual / squared_relu_tanh / none → `StoreBf16<...>` → `launch_epilogue`.
- **`fp8_a16_f32(..., out_f32, out_ld, round_to_bf16, logit_softcap, ...)`** — `StoreF32{dst, ld, round_to_bf16, logit_softcap}`.
- **`fp8_a16_swiglu_bf16(..., w_gate, w_up, ...)`** — pair-view; `SwiGlu{dst, ld}` epilogue.
- **`fp8_a16_silu_tail(..., spec (SiluQ8Spec), silu_bf16_out, tail_out, ...)`** — `SiluTail{silu_dst, tail_dst, silu_rows, tail_rows, pre_scale, tail_scale}`.
- **`fp8_a16_sigmoid_gate_add(..., spec (SigmoidGateSpec), ...)`** — `SigmoidGateAdd{dst, gate_logit, gate_stride, ld, dst_is_f32, gate_is_f32, add_to_dst}`.
- **`fp8_a16_gated_mix(x_bf16, xn_bf16, m, w, spec (GatedMixSpec), out_bf16, ...)`** — группы == 4; group_dim > 0; groups·group_dim == rows; без emit_q8; `GatedMix{dst, xn, tap_out, tap_row_elems, tap_col_offset, group_dim}`; rows = group_dim (на чанк).
- **`fp8_a16_scaled_residual_add(..., spec (ResidualSpec), ...)`** — потоковый residual: dst stride = stream_count·rows; `dispatch_residual_streams<HasAdd, HasBias, DstIsF32>` (4 комбинации × f32/bf16 dst).
- **`detail::fp8_a16_proj(xin, m, w, segments, nseg, out, facts, paths, stream)`** — `dispatch_m` (1..8) → `launch_fp8_proj_m`.
- **`detail::fp8_a16_proj_conv(x, m, w, conv_w, conv_state, out, conv_hist, tree_mask, facts, paths, stream)`** — tree-режим (tree_mask != null && m > 1) → `<M, true>`; `dispatch_m`.

## src/kernels/dense/gemv_silu.cu (555 строк)

Fused GEMV + SiLU (+ tail-строги + Q8-эмиссия) для Q8/native/FP8/S8TC-весов. `seppia::kernels::dense`.

### Device-функции и ядра
- **`silu_q8_tile_epilogue<M>(bx, tid, total, silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, silu_rows, tail_rows, silu_nblocks, pre_scale, tail_scale)`** — эпilogue тайла 32 строк: pm = tid>>5, pr = tid&31; `scaled = round_bf16(total)·pre_scale`; строки < silu_rows: SiLU → BF16-биты → `emit_q8_blk_warp32`; tail-строки: `tail_scale/(1+exp(−scaled))`.
- **`gemv_silu_q8_mma_part_kernel<M, Evict>(w, q8_qs, q8_ds, split_partial)`** — `__launch_bounds__(128, 6)`; split-K MMA-путь: `MmaQ8TileSmem<M>`; phys_rows (row_map); `mma_q8_split_reduce<M, Evict, true>`; запись локальных сумм в `split_partial[(sk·M + pm)·rows + r]`.
- **`silu_q8_reduce_emit_kernel<M>(split_partial, split_k, w_rows, ...)`** — `__launch_bounds__(256)`; редукция split-K: block = (m, строки); сумма по sk; SiLU/tail; `emit_q8_blk_warp32`.
- **`gemv_silu_q8_dp4a_1row_kernel<M, Evict>(...)`** — `__launch_bounds__(256, 4)`; dp4a-путь по одной строке: special-case `nchunks512 == 16` (полная загрузка строк весов через `ld_stream` + shuffle-раздача FP16-скейлов + dp4a против Q8-входов); иначе `dot512_q8_0_split`; варп-редукция → sm_red[8][M]; tail-строки; SiLU-выход в stage_bf; `splitk_arrive_last_u32(split_done, tile32, 32)` — последний CTA делает финальную Q8-эмиссию (`emit_q8_blk_warp32` по 32-строчным тайлам).
- **`gemv_silu_q8_dp4a_nosplit_kernel<Fmt, M, Evict>(...)`** — `__launch_bounds__(256, 2)`; без split-K: 32 строки на блок; 4 итерации по варпам (`rl = warp + i·8`); `dp4a_row_accum<Fmt, M, 1, Evict>`; sm_red[32][M]; `silu_q8_tile_epilogue`.
- **`gemv_silu_native_kernel<Fmt, M, Block, Evict>(w, scales, row_map, cols, x, silu_bf16_out, tail_out, silu_rows, tail_rows, pre_scale, tail_scale, zero_opaque)`** — native-форматы (bf16/int8/fp8): Block ∈ {256, 512}; ветки по `total_u4 = cols/k_epc`: == Block (одна загрузка), == 2·Block, == 4·Block (конвейер prefetch r0/r1), общий цикл с двойным prefetch; `accum_native_u4_m<Fmt, M>`; `pdl_wait_fenced` перед FMA; варп-редукция; `pdl_launch_dependents`; итог: `native_row_scale`, `round_bf16`, SiLU или tail.

### Лончеры
- **`launch_silu_q8_evict<M, Evict>(w, q8_in, q8_out, silu_bf16_out, tail_out, spec, stream)`** — `use_q8_512` = q8_0 + scales + чётное число 512-чанков + выравнивание 16: M ≥ 2 → MMA split-K (сетка row_tiles × split_k ≤ 8) + `silu_q8_reduce_emit_kernel`; M == 1 и nchunks512 ≥ 8 → `gemv_silu_q8_dp4a_1row_kernel` (stage_bf в split_partial); иначе — `gemv_silu_q8_dp4a_nosplit_kernel` (сетка (rows+31)/32, `dispatch_dp4a_format`).
- `launch_silu_q8<M>` — `l2::dispatch_evict` → `launch_silu_q8_evict`.

### Публичные функции
- **`can_gemv_silu_q8(w, m, silu_rows, tail_rows, require_q8_out)`** — fp8: без q8_out + supports_fp8_a16 + silu/tail-условия; native: без q8_out + m ∈ 1..k_max_batch_decode_m + native_fused_weight_ok; иначе: s8tc-проверка; m ≤ k_max_batch_decode_m; can_prepare_q8_1; silu_rows > 0, кратность 32, (silu_rows>>5) ≤ k_q8_max_blocks; tail_rows ∈ 0..32; silu+tail == rows; (rows+31)>>5 ≤ k_q8_splitk_max_tiles.
- **`gemv_silu_q8(x_bf16, m, cols, w, spec, x_q8_ready, silu_bf16_out, tail_out, facts, paths, stream, q8_ws)`**:
  1. проверки (cols, can_gemv_silu_q8, validate_weight);
  2. fp8 + row_major → `fp8_a16_silu_tail`;
  3. native: m ≤ 2 → `dispatch_native_m12` (Block 512 при cols ≥ 8192, иначе 256); bf16 + m ≤ 4 + rows 32..512 → native_block M = 3/4; иначе → `detail::launch_native_mma_silu`;
  4. Q8-путь: проверка непересечения slot'ов; prepare_q8_1 при необходимости; s8tc_16x32 → `detail::s8tc_silu_q8_fused`; иначе `dispatch_m` → `launch_silu_q8`.

## src/kernels/dense/gates.cu (583 строки)

Fused-гейты (GatedDeltaNet-подобные: down-проекция + forget/gain tanh-смешение + RMSNorm). `seppia::kernels::dense`.

- Внешнее объявление: `detail::try_launch_gates_l2_fused(args, sms, use_pdl, use_l2, stream)` (реализация в `mix_fused_l2.cu`).

### Конфигурация
- **`template<int Cl, Fmt> struct GateCfg`**: `k_rpc = k_gate_rank / Cl` (рядов на ранг); `k_nw = 2·k_rpc` (варпов); `k_nt = 32·k_nw` (потоков); `k_cpc = k_h / Cl` (колонок на ранг); `k_row = k_gate_rank · elem_bytes`; `k_rs = k_row + 16` (pad); `k_slice = k_cpc·k_rs`; `k_smem = 2·k_slice` (forget + gain); `k_xmax = 4`; static_assert: k_cpc ≤ k_nt, k_row % 16 == 0, k_rpc == 4.

### Ядра
- **`gates_fused_kernel<Cl, M, UseCluster, Evict, Fmt>(a)`** — `__launch_bounds__(k_nt, M ≤ 2 ? 2 : 1)`; grid = num_gates·Cl (rank = blockIdx % Cl, g = blockIdx / Cl); shared: extern `fg` (веса forget/gain), `gall[M][k_gate_rank]`, `xs[M][2·k_h]` (BF16-нормализованные входы), `part[M][2][k_rpc]`, `ssall[Cl][4·k_mq]`, `red/red2`, mbar[2] (sm_90+):
  1. cluster: инициализация mbar (`dsmem_mb_init`, expect 16·Cl·M и 16·Cl·k_mq), `cluster_arrive_relaxed`;
  2. загрузка весов forget/gain в `fg` через `l2::cp_async16<Evict>` (по 16 байт, pad k_rs);
  3. загрузка down-весов в регистры `wv[k_dch]` (`Traits::load8<Evict>`, строка = rank·k_rpc + rl, половина half);
  4. `sync::pdl_wait_safe`; по группам m (k_xg = min(M, 4)): загрузка h/msg, сумма квадратов, `block_sum_bcast<2·k_xg>`; нормализация `rh = rsqrt(ss/k_h + eps)`; BF16-запись в xs;
  5. dot-произведение down-весов с xs (k_dch чанков по 8): `group_reduce_sum<32>` → `part[m][half][rl]`;
  6. `scale_down4`: сумма половин + `round_bf16` (+ скейлы `w_down_scales` для квантованных форматов);
  7. UseCluster: `cluster_wait`; `dsmem_st_async4` в gall удалённых рангов (mbar); иначе: запись в `ws_down` (global workspace);
  8. non-cluster: `cg::this_grid().sync()`; загрузка gall из ws_down (`__ldcg`); cluster: `dsmem_mb_wait(mb_g)`;
  9. gate-вычисление (владеющие колонки `own`): df/dg — dot forget/gain-весов с gall (8-элементные чанки, FMA-четвёрки); `hv[m] = (1 − tanh(df·sf))·h + tanh(dg·sg)·m` (sf/sg — `Traits::load_scale`); sq = hv²; out_f32;
  10. `block_sum_bcast<M>` (sq); кросс-ранг-сумма: cluster — `dsmem_st_async4` в ssall (mb_s) + wait; иначе — ws_ss + grid sync + `__ldcg`-загрузка;
  11. `sync::pdl_trigger_safe`; финал: `out_bf16 = bf16(hv·rsqrt(ss/k_h + eps)·norm_w)`.
- **`gates_down_non_coop_kernel<Cl, M, Evict, Fmt>`** — только down-фаза (без cluster/coop): xs-нормализация + dot + запись `ws_down`; `pdl_wait_safe` + `pdl_trigger_safe`.
- **`gates_apply_norm_non_coop_kernel<M, Evict, Fmt>`** — вторая фаза: 256 потоков, один блок на гейт; gall из ws_down; по m: df/dg через w_forget/w_gain (load8 + unpack8), `v = (1 − tanh(df·sf))·h + tanh(dg·sg)·m` в s_hv; sq; `block_sum_bcast<1>`; `rinv`; out_bf16 = bf16(s_hv·rinv·norm_w).

### Лончер и API
- **`launch_gates_m_fmt<M, Fmt>(num_gates, a, mode, has_coop_launch, sms, use_pdl, use_l2, stream)`** — grid = num_gates·k_cl; `l2::dispatch_evict`: mode == cluster_reduce → `gates_fused_kernel<..., true>` (cluster = k_cl); иначе coop-путь при `fits_resident_grid` → `gates_fused_kernel<..., false>` (coop); иначе fallback: `perf::state().note("dense_gates_non_coop_fallback", ...)` + две фазы (down_non_coop + apply_norm_non_coop).
- **`workspace_bytes(facts, paths, max_m, experts)`** — проверки (max_m ∈ 1..32; experts > 0); `WorkspaceBytes{dense_scratch_bytes(max_m, experts), dense_counter_bytes()}`.
- **`gates(args, facts, paths, stream)`**:
  1. проверки: hidden == k_h (2304); num_gates ∈ 1..3; m ∈ 1..8; указатели;
  2. `resolve_gates_router_mode`; при non-cluster — проверка scratch (`gates_down_bytes + gates_ss_bytes`);
  3. `gate::make_args`; use_pdl/use_l2;
  4. non_coop + has_coop_launch → попытка `try_launch_gates_l2_fused`;
  5. иначе `dispatch_m` × `gate::dispatch_fmt` → `launch_gates_m_fmt`.

## src/kernels/dense/dequant.cu (665 строк)

Деквантование/квантование строк весов (все форматы) + утилиты Q8_0/Q4_0. `seppia::kernels::dense`.

### Device-хелперы и ядра квантования
- `warp_bf16_row_amax(wr, cols, lane)` — амплитуда BF16-строки (isfinite-фильтр) + `warp_reduce_max`.
- **`fp8_rows_kernel(w, rows, cols, q, scales)`** — `__launch_bounds__(256)`; варп на строку; `s = amax / 448`; lane 0 → scales; поэлементно `fp8x::f32_to_e4m3(x / s)` (0 при s ≤ 0 или неконечном x).
- **`int8_rows_kernel(w, rows, cols, q, scales)`** — sign-magnitude упаковка: `s = amax / 127`; слово `[m0|s2, m3|s0, m1|s3, m2|s1]` (lower-модуль | знаковый бит) — совместимо с `i8_sm_{lo,hi}_to_bf16x2`; `rintf(x/s)`, клип 127.

### Q8_0-утилиты
- **`split_q8_0_kernel(src_raw, num_blocks, dst_qs, dst_ds)`** — `__launch_bounds__(256)`; shared `smem[8][272]` (32 блока Q8_0 = 1088 байт = 272 u32, 64B-выравнивание): загрузка через u32 (избегание unaligned global loads); распаковка: ds (FP16-скейлы, s16[lane·17]) и qs (16 слов на блок: `lo | hi << 16`); хвостовой путь — поштучно.
- **`pack_bf16_to_q8_0_kernel(src, num_blocks, dst_raw)`** — варп на блок 32: amax; `dh = f32_to_f16_sat(amax/127)`; d = half2float; inv_d; lane 0 пишет 2 байта FP16-скейла; `dst[2+lane] = f32_to_i8_byte(x, inv_d)`.

### Деквант-ядра
- **`dequant_8bit_rows_kernel<IsFp8>(q, scales, row_map, cols, total16, max_source_rows, out)`** — 16 элементов на поток; row_map → phys_row (отрицательный/за границей → нули); `s = scales[phys_row]·(IsFp8 ? 1 : k_int8_sm_unit)`; `unpack_e4m3x16` / `unpack_i8_sm_x16`; `pack_bf16x2(f·s)` ×8 → два uint4.
- **`dequant_tile_rows_kernel<Fmt>(w, total8, max_source_rows, out_u4)`** — 8 элементов на поток; `WeightTile<Fmt>`: `load_block` + `decode8` (BF16-слова) → uint4.
- `i8_sm_word_to_e4m3x4(word)` — sm_89+: `i8_sm_lo/hi_to_bf16x2` + `fma.rn.bf16x2` на 64.0 (0x42804280) — точные BF16-целые + канонизация −0 → +0; `f32x4_to_e4m3x4`; иначе — программный путь через `i8_sm_word_to_i8x4`.
- `unpack_int8_u4<ToFp8>(u)` — 4 слова: e4m3 или i8x4.
- **`unpack_int8_linear_kernel<ToFp8>(q, valid16, total16, out)`** — потоковая распаковка (evict-first): быстрый путь 4×256 uint4 при `base + 768 < valid16`; хвост — поэлементно с нулевым паддингом.
- **`unpack_int8_mapped_kernel<ToFp8>(q, row_map, valid_rows, cols16, out)`** — по строкам (blockIdx.x = строка): row_map → phys_row; невалид → нули; `ld_stream<first>` + распаковка.
- **`dequant_tile_8bit_rows_kernel<Fmt, k_to_int8>(w, out, out_scales)`** — варп на строку: decode8_f32 по 8-элементным чанкам → amax → `warp_reduce_max` → `quant_scale_pair(amax, 127 или 448)`; out_scales[row]; повторный проход: квантование `f32x4_to_i8x4` или `f32x4_to_e4m3x4(f·inv_s)`; невалидный amax → нули.

### Публичные функции
- **`dequant_rows(w, out_bf16, stream, max_source_rows)`** — маршрутизация: exl3 → `exl3_dequant_rows_bf16`; s8tc_16x32 → `detail::s8tc_dequant_rows`; fp8/int8 → `dequant_8bit_rows_kernel` (total16 = rows·cols/16); иначе tile-путь: bf16/mxfp8/mxfp8_block32/fp8_block/nvfp4 — прямой integral_constant; int4 — проверка group_elems == 128 и cols % 128; `k_block_k > 8` — проверка кратности; `dispatch_quant_format` для прочих.
- **`quantize_fp8_rows(w_bf16, rows, cols, out_fp8, out_scales, stream)`** — `fp8_rows_kernel` (сетка (rows+7)/8).
- **`quantize_int8_rows(...)`** — cols % 16 == 0; `int8_rows_kernel`.
- **`split_q8_0(src_raw, num_blocks, dst_qs, dst_ds, stream)`** — проверки (выравнивание 4/4/2); сетка по варпам.
- **`pack_bf16_to_q8_0(src_bf16, rows, cols, dst_raw, stream)`** — cols % 32 == 0; num_blocks = rows·cols/32.
- `launch_unpack_int8<ToFp8>(w, out, pad_rows, ...)` — int8-формат; cols % 16; row_map == null → `unpack_int8_linear_kernel` (valid16/total16); иначе → `unpack_int8_mapped_kernel`.
- **`unpack_int8_rows(w, out_i8, pad_rows, stream)`** / **`unpack_int8_to_fp8(w, out_fp8, stream)`** (pad_rows = rows).
- `launch_dequant_8bit_rows<k_to_int8>(w, out_q, out_scales, ...)` — s8tc → `s8tc_dequant_int8_rows`/`s8tc_dequant_fp8_rows`; int8→int8: копирование scales (cudaMemcpyAsync D2D) + `unpack_int8_rows`; иначе tile-ядро `dequant_tile_8bit_rows_kernel` (проверки форматов, как в dequant_rows).
- **`dequant_fp8_rows`** / **`dequant_int8_rows`** — обёртки (exl3 требует отдельного stage — ошибка).
- **`pack_dense_to_q4_0_kernel<k_fmt, k_q8_split>(data, scales, rows, cols, out)`** — блок 32 значения: источники — bf16 / mxfp8 (ue8m0-скейл на блок) / fp8 (per-row скейл) / q8_0 split (int8 + FP16-скейлы на блок) / q8_0 (BlockQ8_0); amax; `d = amax/7` (≥ 1e-30); квантование `clamp(round(v·inv) + 8, 0, 15)`; упаковка двух 4-битных в байт; `dst.d = f32_to_f16_sat(d)`.
- **`pack_dense_to_q4_0(src, out_q4_0, stream)`** — проверки (row_major, row_map == null, cols % 32); `dispatch_dense_cap<draft_q4_pack>`; q8_0 — две ветки (split/целый).

## src/kernels/dense/s8tc_device.cuh (656 строк)

Device-примитивы S8TC-ядер: тайлы, распаковка, MMA-шаги, split-K. `seppia::kernels::dense::detail`.

### Хелперы выбора и загрузок
- **`pick_s8tc_split_k(row_tiles, n_blks, max_sk, target_ctas)`** — кандидаты {32, 16, 8, 4, 2}: первый, делящий n_blks и влезающий в target_ctas; иначе первый, влезающий по ctas; иначе 1.
- **`pick_wave_split_k(row_tiles, n_blks, max_sk, eff_sms)`** — cap = min(max_sk, eff_sms / row_tiles); cap < 2 → 1; min_div_ctas = eff_sms·3/4; наибольший делящий cand с `row_tiles·cand ≥ min_div_ctas`; иначе cap.
- `m1_use_dp4a(fmt)` — всегда false (точка расширения).
- `ld_s8tc_u4/u2/u32/u16<E>(ptr, pol)` — загрузка: sm_89+ → `l2::ld_stream*`; иначе `__ldg` (Evict::none) или `__ldcs` (evict-first).

### RawTile (сырой тайл на lane)
- `template<Fmt> struct RawTile` — специализации: q4_0 {uint2 ql; half d0, d1}; q5_0 {+ uint16 qh}; q8_0 {uint4 q; d0, d1}; q3_k {uint32 ql; uint16 qh; half2 sc0, sc1}; q4_k {uint2 ql; half2 dm0, dm1}; q5_k {+ qh}; q6_k {uint2 ql; uint32 qh; half2 sc0, sc1}; iq4_nl {uint2 ql; d0, d1}; iq4_xs {d0, d1 — float}; iq3_xxs {uint32 ql; uint16 signs; float d0, d1}; iq3_s {uint32 ql; uint32 signs_qh; float d0, d1}.
- **`fetch_raw_tile<Fmt, Evict>(tile_ptr, lane, gid, wpol)`** — загрузка по формату: ql/qh/signs через `ld_s8tc_*` (streaming); d/sc через `__ldg` (gid-индексация: d[gid], d[gid+8]); iq3_s — signs_qh = signs | (qh << 16).
- `fetch_q6k_stream_tile<Evict>` — специализация для q6_k (topk-ядра).
- `gth_reduce_sum(v)` — редукция по gth-оси (xor 1, 2).

### MMA-шаги
- **`dp4a_q8_tile_step_m1(rt, q8_qs, q8_ds, blk, gth, acc0, acc1)`** — dp4a-путь для q8_0 при M = 1: `pdl_ldg_dep_i32` (PDL-ordered) загрузка b0/b1/dsx; `__dp4a(q.x, b0) + __dp4a(q.z, b1)` и `(q.y, q.w)`; `acc += half2float(d)·dsx·s`.
- **`unpack_raw_tile<Fmt>(rt, a0..a3, dw0, dm0, dw1, dm1)`** — распаковка в INT32-кваптлеты + скейлы (те же битовые операции, что в `unpack_s8tc_tile`, но из RawTile в регистрах).
- **`mma_raw_tile_step<Fmt, BT, IsM1, UseDp4aM1>(rt, q8_qs, q8_ds, nblocks, blk, loc_m, gid, gth, acc[BT][4])`**:
  - dp4a-подпуть (IsM1 && BT == 1 && UseDp4aM1 && m1_use_dp4a);
  - загрузка b0/b1 (q8_qs) и ds0/ds1 (q8_ds) через `pdl_ldg_dep_*`;
  - **q6_k/q3_k**: два MMA (a_lo = {a0, a1, 0, 0}×b0 → s; a_hi = {0, 0, a2, a3}×b1 → h); `acc[bt][j] = ds0/ds1 · (dw·s + dm·h)`;
  - **q4_k/q5_k**: один MMA; `acc = dw·ds·s + (−dm)·ds·y` (ds.y — член минимума);
  - **прочие**: `acc = dw·ds·s`;
  - IsM1: только acc[0], acc[2] (gid == 0 грузит b0/b1; gth == 0 — ds0).
- `splitk_arrive_last(split_done, tile_idx, split_k)` — делегат `splitk_arrive_last_u32`.
- **`sum_splitk_partials_cg(base, split_k, stride)`** — сумма частичных split-K (`__ldcg`; unroll ×4; дерево (s0+s1)+(s2+s3)).
- **`accumulate_s8tc_k_loop<Fmt, BT, Evict>(tp, n_blks, lane, gid, gth, wpol, q8_qs_sub, q8_ds_sub, loc_m, acc)`** — K-цикл по тайлам:
  - iq3-форматы: `pdl_wait()` затем последовательный цикл (fetch + mma_raw_tile_step);
  - **n_blks == 8** (специализация): BT == 1 — развёртка 4×4 с двойной буферизацией (r0..r3; fetch следующего во время MMA); BT ≤ 4 — конвейер cur/nxt; BT > 4 — fetch-before-mma;
  - общий случай: аналогичный конвейер (BT > 4 — fetch до mma; иначе cur/nxt);
  - n_blks == 0 — только `pdl_wait()`.
- **`dispatch_s8tc_fmt(fmt, msg, fn)`** — switch по 11 s8tc-форматам (q4_0..iq3_s); иначе `SEPPIA_CHECK(false)`.
- Объявление: `launch_s8tc_q6k_topk_stage1(...)` (реализация в s8tc_topk_stage1.cu).

## src/kernels/dense/s8tc.cu (675 строк)

S8TC GEMV: Q8-активации × S8TC-тайлы (Tensor Cores), split-K, эпilogue. `seppia::kernels::dense`.

### Device-функции
- **`s8tc_accumulate_strided_k<Fmt, BT, IsM1, Step, Evict, FullK>(tp, q8_qs, q8_ds, n_blks, first_blk, blk_end_arg, loc_m, lane, gid, gth, wpol, acc)`** — K-цикл с шагом Step по варпам:
  - `k_no_prefetch` = (BT ≥ 2 и iq3) или (BT == 4 и q3_k): простой цикл fetch→mma;
  - `k_two_stage` (двойная буферизация r0/r1/r2): селективные (Step, BT, Fmt) комбинации — двухстадийный конвейер fetch(next+2Step) до mma(cur);
  - BT == 1 или 3: конвейер cur/nxt;
  - иначе: fetch nxt до mma cur, финальный mma после цикла;
  - пустой диапазон — только `pdl_wait()`.

### Ядра
- **`s8tc_gemv_16r_sk_kernel<Fmt, BT, Warps, OutF32, Evict, IsM1>`** — `__launch_bounds__(Warps·32)`; 16 строк weights на варп (Warps = 4); blockIdx.x — M-офсет (BT·8 строк activations), blockIdx.y — тайл строк; `s8tc_accumulate_strided_k<..., true>` (полный K); эпилоги:
  - IsM1: `gth_reduce_sum` (dp4a-путь); sm1[Warps][16]; tid < 16: сумма по варпам → out (F32: `round_bf16`; BF16: `store_dense_bf16` с epilogue);
  - BT ≤ 2: sm[Warps][16][BT·8]; tid < 128: по (lr, tm) сумма → `store_dense_bf16`;
  - BT > 2: по bt-итерациям с `__syncthreads` (sm[Warps][16][8]);
  - `pdl_trigger()`.
- **`s8tc_gemv_16r_splitk_fused_kernel<Fmt, BT, OutF32, IsM1, Evict>`** — `__launch_bounds__(128)`; split-K: grid (n_tiles, split_k); blk0/blk1 = (sk·n_blks)/split_k; static_assert `!IsM1 || BT == 1`; `first_blk = blk0 + wid`; K-цикл по диапазону;
  - IsM1: sm1[4][16]; варп 0: lane < 16 пишет частичную сумму `__stcg(split_partial + (tile·split_k + sk)·16 + lane)`; `splitk_arrive_last` → последний CTA: `sum_splitk_partials_cg` + финальный вывод;
  - общий: sm[4][16][8] + s_last; по bt: запись частичных в split_partial (stride active_m·16); `splitk_arrive_last`; последний CTA: сумма partials → out (BT ≤ 2 — epilogue; BT > 2 — `f32_to_bf16_bits`).
- **`s8tc_gemv_64r_kernel<Fmt, BT, OutF32, Evict>`** — `__launch_bounds__(128)`; 4 варпа = 4 тайла (blockIdx.y·4 + wid); `accumulate_s8tc_k_loop`; прямой эпилог без shared-редукции (r0 = row0 + gid, r1 = r0 + 8; store1 с валидацией).

### Лончеры и путь
- **`launch_s8tc_gemv_bt<Fmt, BT, OutF32, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, epi, stream)`** — `pdl = (m ≤ 32) && use_pdl`; выбор: `(n_blks ≤ 8 && ceil(n_tiles/4) ≥ eff_sms) || (OutF32 && ceil(n_tiles/4) ≥ 4·eff_sms)` → `s8tc_gemv_64r_kernel`; иначе `s8tc_gemv_16r_sk_kernel` (m == 1 && BT == 1 → IsM1 = true); Evict: none при gm > 1, иначе заданный.
- **`compute_s8tc_split_k(n_tiles, n_blks, m, eff_sms, has_split_scratch)`** — условия: m ∈ 1..32; n_tiles < eff_sms; scratch есть; n_tiles ≤ k_q8_done_max_tiles; n_blks ≥ 32; `max_sk = min(16, n_blks/4, k_q8_partial_floats/(n_tiles·32·16))`; target_ctas: partial_wave (n_tiles < eff_sms && 2·n_tiles > eff_sms) → 4·eff_sms; иначе n_tiles·8 < eff_sms → 5·eff_sms/2; иначе 2·eff_sms; `pick_s8tc_split_k`; если 1 и max_sk ≥ 2 → 2.
- **`launch_s8tc_gemv_fmt<Fmt, Evict>`** — `pick_s8tc_path`; split-K-пути: `launch_sk<BT, OutF32, M1>` (grid n_tiles × split_k; проверка переполнения partial); пути bt1..bt4 → `launch_s8tc_gemv_bt`.
- `launch_s8tc_gemv_evict<Fmt>` — `l2::dispatch_evict` → fmt.

### Публичные функции
- **`pick_s8tc_path(w, m, out_f32, sms, has_split_scratch)`** — none при неверном layout/row_map/нулевом размере; split-K если `compute_s8tc_split_k > 1`: m == 1 → splitk_bt1_m1; ≤ 8 → splitk_bt1; ≤ 16 → splitk_bt2; ≤ 24 → splitk_bt3; иначе splitk_bt4; без split: bt1..bt4 по m.
- **`detail::s8tc_gemv_q8(w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, use_pdl, use_l2, stream, split_partial, split_done, epi)`** — проверки (layout s8tc_16x32; row_map == null; размер > 0; fused epilogue только при m ≤ 16); `dispatch_s8tc_fmt` → `launch_s8tc_gemv_evict`.

## src/kernels/dense/gemv_common.cuh (683 строки)

Общие примитивы GEMV/dp4a/MMA-ядер. `seppia::kernels::dense::detail`.

### Константы
- `k_mma_u_bf16 = 3`, `k_mma_u_q = 3`, `k_mma_u_q_proj = 4` (U —unroll по K-чанкам в mma_k_loop);
- `k_proj_splitk = 3`, `k_conv_splitk = 8`, `k_head_splitk = 3`;
- `k_q8_max_inputs = 3`, `k_q8_max_m = k_max_batch_decode_m` (32), `k_q8_max_blocks = 1024`, `k_q8_slot_blocks = k_q8_max_m · k_q8_max_blocks`, `k_q8_splitk = 8`, `k_q8_splitk_max_tiles = 32`, `k_silu_splitk_max = 16`.

### Q8-workspace
- **`struct Q8ScratchDev`** — `qs` (int32), `ds` (float2), `split_partial` (float), `split_done` (uint32).
- `slot_of(q8, slot)` — сдвиг на `slot·k_q8_slot_blocks` (qs: ×8; ds: ×1); проверка slot ∈ 0..2.

### Eligibility
- **`q8_smallk_eligible(w)`** — q8_0 + row_major; cols ≤ 1024 и кратность 32; data выровнена на 8; scales (если есть) на 4.
- **`dp4a_eligible(w)`** — `supports_dp4a_format`; cols кратность 256; (cols>>5) ≤ k_q8_max_blocks; q8_0: data 8-байт / scales 4-байт; q2_0/iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s: чётный адрес; прочие: 4-байтный.
- **`native_fused_weight_ok(w, allow_row_map)`** — native-формат; row_major; data != null; row_map (если не allow); scales (кроме bf16); rows/cols > 0; cols кратность 256.
- **`pick_native_mma_split_k(rows, cols, num_mats, fmt, sms, warps = 4)`** — k_unit = warps·(64 квант / 32 bf16); cols % k_unit == 0; row_tiles ≤ k_q8_done_max_tiles; per_sk = row_tiles·num_mats·128 ≤ k_q8_partial_floats; cap_sk = min(16, partial/per_sk); split_k — степень двойки до target = sms (или 128), пока base_ctas·split_k < target.

### Загрузки и PDL
- `load_x_u4(ptr)` — sm_90+: `pdl_load_dep_u4` (memory-clobber: активации после griddepcontrol.wait); иначе `__ldg`.
- `pdl_fence_and_launch(zero_opaque)` — wait_fenced + launch_dependents.

### Эпилоги (структуры с k_inputs/k_scatter/k_allow_splitk)
- **`ProjEpi<M>`** — 3 входа, scatter, без split-K: `input_of(row)` — линейный поиск сегмента (b, e, in_idx); `x_of(i)`; `store1` — `out[m·rows + row] = round_bf16(v)`.
- **`HeadEpi<M>`** — 1 вход: `store1` — `__stcs(out + m·vocab + row, tanhf(round_bf16(v)/30)·30)` (logit softcap 30).
- **`GemvEpi<M>`** — 1 вход, scatter, split-K разрешён: out_bf16 (`store_dense_bf16` с epi) или out_f32 (`round_bf16`).
- **`ConvEpiState<M, Tree>`** — свёрточный эпилог (3 исторических + M текущих): `load_ext` (state[0..2] + round_bf16(acc)); `pick_ext` — select-цепочка (registers, без dynamic indexing → без spills); `emit_token` — Tree: `anc = tree_mask[m] & prefix_bitmask_u64(m)`; топ-3 старших бит → индексы ext (и1/и2/и3); иначе последовательные v3/v2/v1; `s = cw.x·v3 + cw.y·v2 + cw.z·v1 + cw.w·v0`; `out = (s + v0)/√5`; hist = v0; `store` — по lane gl == m (не-Tree: обновление state через `__syncwarp(mask)`); `store_row` — все m (lane 0-путь). Алиасы: `ConvEpi<M>`, `ConvTreeEpi<M>`.

### MMA-шаги
- `native_row_scale<Fmt>(scales, wrow)` — bf16: 1.0; fp8: `__ldg`; int8: `__ldg · k_int8_sm_unit`.
- **`mma_step<Fmt, HasB>(c[4], av, bv, x0, x1)`** — BF16: два `mma_m16n8k16_bf16` (af0/af1 из av/bv interleaved); квант (int8/fp8): распаковка слов в BF16×2 (lo/hi) и 4 MMA-шага по 16 K-элементам (x0/x1 — 8 слов активаций (uint4)).
- `mma_load_x_step<Fmt>(c, av, bv, xp, lx)` — загрузка x (с предикатом lx) + mma_step.
- `ld_stream_256b_pred<Evict>(ptr, pred, wpol)` — условная 256-битная загрузка.
- `mma_store_tile_smem(sm[8][17], c[4], g, t)` — запись MMA-фрагмента в SMEM (stride 17).
- **`mma_k_loop<Fmt, NJ, U, Evict, Pred, Use256B>(c[4], wa, wb, xp, la, lb, lx, wpol, zero_opaque, waited)`** — K-цикл: загрузка U пар uint4 (a/b) с предикатами; однократный `pdl_wait_fenced`; по U: загрузка x0/x1 + mma_step.
- `unpack_native8<Fmt>(w0, w1, wf[8])` — fp8: `unpack_e4m3x4` ×2; int8: i8_sm lo/hi → BF16 → F32.
- `accum_wf8_m<M>(wf, x_base, x_stride, col, acc)` — FMA 8 весов × M строк активаций.
- `accum_native_u2_m<Fmt, M>` — uint2 (8 элементов): M == 1 + fp8 → `dot_e4m3x4_bf16` (аппаратный dot); иначе unpack + accum_wf8_m.
- `accum_native_u4_m<Fmt, M>` — uint4 (16 элементов): bf16 → unpack_bf16x8; квант → два u2-шага (col, col+8).

### dp4a и MMA-split-reduce
- **`dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, phys_row, sk, nchunks, q8_qs, q8_ds, nblocks, wpol, lane, acc)`** — q8_0 со scales: чётные nchunks512 → `dot512_q8_0_split`; иначе `dot256_q8_0<..., true>`; q8_0 без scales → `dot256_q8_0<..., false>`; прочие форматы → `dot256_dp4a<Fmt, M, Evict>`.
- **`union MmaQ8TileSmem<M>`** — `q.w[16][132]` (stride 132: 4 mod 32, 16B — без bank conflicts на STS.128/MMA) + `q.d[16][17]`; альтернатива — `red[4][M][17]`.
- **`mma_q8_split_reduce<M, Evict, CheckValid>(w, phys_rows[4], sk, split_k, nchunks512, q8_qs, q8_ds, wpol, warp, lane, sm, sync_after_last)`** — split-K MMA: цикл по чанкам c (шаг split_k): загрузка 4×uint4 весов + 4×u32 скейлов (streaming); запись в SMEM (w: lane·4 words; d: FP16→F32); `__syncthreads`; по ws (4 подблока): a_op из SMEM (rg/t-индексы), b0/b1 из q8_qs (rg < M), `mma_m16n8k32_s8`; `acc[j] = fma(d·xd, s, acc)`; синхронизация по условию; финал: запись acc в `sm.red[warp][m][rg/rg+8]` + sync.
- `emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane)` — квантование 32 BF16-значений (варп) в Q8-блок.
- `ld_cg_u16(p)` — `ld.global.cg.u16`.

### Диспетчеры
- `dispatch_native_evict<Fmt>(use_l2, fn)` — fn(Fmt, Evict::first|none).
- `dispatch_native_mma(fmt, use_l2, fn)` — CHECK: fp8 не проходит (маршрут fp8_a16); int8/bf16.
- `DispatchNativeM12` + `dispatch_native_m12(fmt, m, use_l2, fn)` — m == 1 или 2 (integral_constant).

### Объявления (реализации в сородичах)
- `bind_q8_workspace_dev`, `validate_weight`, `launch_native_mma_silu`, `launch_native_mma_swiglu`, `launch_dp4a_or_tile_proj/conv/head/gemv`, `launch_dp4a_gemv_prepared`, `launch_native_gemv`, `fp8_a16_proj`, `fp8_a16_proj_conv`.

## src/kernels/dense/dense.h (728 строк)

Публичный интерфейс dense-ядер. `seppia::kernels::dense`.

### Константы
- `k_max_decode_m = 8`; `k_mx_mma_max_m = 63`; `k_mxfp8_lt_min_m = 33`, `k_mxfp8_lt_mid_min_m = 48`, `k_mxfp8_lt_wide_min_m = 96`; `k_max_batch_decode_m = 32`; `k_native_wide_bf16_max_m = 128`; `k_q8_tc_min_m = 49`; `k_small_gemm_max_m = 256`; `k_max_mix_blocks = 5`; `k_max_mix_queries = 4`; `k_max_gates = 3`; `k_gate_rank = 64`; `k_gemv_topk_max_k = 32`; `k_gemv_topk_max_blocks = 2048`; `k_fp8_a16_max_m = 32`.
- using-реэкспорт из `weights`: `mxfp8_swizzled_scale_bytes`, `nvfp4_swizzled_scale_bytes`, `q4_0_s8tc_chunk_scratch_bytes`, `Q8WorkspaceView`, `s8tc_matrix_bytes`, `s8tc_supports_format`, `s8tc_tile_bytes`, `swizzled_scale_128x4_bytes`, `k_s8tc_repack_chunk_rows`.

### Workspace
- `struct WorkspaceBytes {scratch_bytes, counter_bytes}`; `struct Workspace {scratch, scratch_bytes, counters, counter_bytes}`.
- **`dense_scratch_bytes(max_m, experts = 128, hidden = 2304)`** — max(gates-блок: g_down + g_ss + g_gated (align 256 каждая), router: max_m·experts·4 (align 256)).
- `dense_counter_bytes() = 256`; `router_workspace_bytes(max_m, experts)`; `workspace_bytes(facts, paths, max_m, experts)` (реализация в gates.cu).

### Проекции и head
- `proj(xin, m, w, segments, nseg, out, facts, paths, stream, q8_ws)` — сегментированная проекция (F32-выход);
- `proj_conv(...)` / `proj_conv_tree(...)` — свёрточная проекция (+ tree_mask);
- `head(x, m, w, out, facts, paths, stream, q8_ws)` — head-проекция;
- `head_logits(x, w, out, stream)`.

### GEMV
- `supports_gemv(w, rows)`, `supports_native_wide_gemv(w, rows)`;
- **`DenseEpilogueKind {none, add_residual, squared_relu_tanh}`** + **`DenseEpilogue {kind, act_clamp}`** (trivially copyable);
- `gemv(x, m, k, w, out, facts, paths, stream, q8_ws)` — F32-выход;
- `gemv_bf16(x, m, k, w, out_bf16, facts, paths, stream, epi, q8_ws)`;
- `gemv_bf16_wide(x, m, cols, w, out_bf16, facts, paths, stream, q8_ws)`;
- `gemv_bf16_prepared(...)` — две перегрузки (q8_slot или готовый Q8Scratch).

### Small GEMM / gated mix
- `supports_small_gemm_q8`, `small_gemm_q8_scratch_bytes`, `prepare_small_gemm_q8`, `small_gemm_bf16`;
- `supports_small_gemm_gated_mix`, `small_gemm_gated_mix_scratch_bytes`, `small_gemm_gated_mix(...)` (tap_out, q8_out_slot);
- `supports_bf16_row1_dot`, `bf16_row1_dot`.

### MX-MMA (block-scaled форматы)
- `struct MxMmaWorkspace {scratch, scratch_bytes}`;
- `enum class MxMmaPath {none, gemv_m1, narrow, ksplit_mma, fallback_m8}`;
- `pick_mx_mma_path(w, m, facts, paths, pair_rows)`, `supports_mx_mma`, `supports_mx_mma_pair`, `mx_mma_scratch_bytes`, `mx_mma_bf16`, `mx_mma_gate_up_bf16`.

### Block GEMM (sm_120a)
- `enum class BlockGemm120aPath {none, nvfp4_tile32, nvfp4_tile128, mxfp8_tile32, mxfp8_tile128}`;
- `pick_block_gemm_120a_path(w, m, facts, paths, allow_small_nvfp4)`, `supports_block_gemm_120a`, `block_gemm_120a_scratch_bytes`, `block_gemm_120a`.

### Q8-scratch и prepare
- `struct Q8Scratch {qs, ds}`; `q8_1_scratch_bytes(m, cols)` (align 256); `bind_q8_1_scratch(base, bytes, m, cols)`;
- `q8_workspace_bytes()` — 3 входа × (32·1024 блоков) × (8·i32 + 2·f32) + 262144·f32 partial + 1024·u32 done;
- `init_q8_workspace`, `q8_1_scratch(q8_ws, slot)`, `can_prepare_q8_1`, `prepare_q8_1`.

### SiLU / gated mix / swiglu (Q8)
- **`SiluQ8Spec`** — `{silu_rows, tail_rows, pre_scale = 1, tail_scale = 2, q8_in_slot = 0, q8_out_slot = 1}`;
- `can_gemv_silu_q8`, `gemv_silu_q8`;
- **`GatedMixSpec`** — `{groups, group_dim, q8_in_slot = 1, q8_out_slot = 0, emit_q8, tap_out, tap_row_elems, tap_col_offset}`;
- `can_gemv_gated_mix`, `gemv_gated_mix`;
- `supports_gemv_swiglu`, `can_gemv_swiglu_q8`, `gemv_swiglu_bf16_prepared`.

### FP8 A16
- `struct Fp8A16Workspace {scratch, scratch_bytes}`;
- **`SigmoidGateSpec`** — `{dst, gate_logit, gate_stride, ld, dst_is_f32, gate_is_f32, add_to_dst}`;
- **`ResidualSpec`** — `{dst, stream_weights, stream_count, dst_is_f32, add_bf16, add_gate_logit, add_gate_is_f32, bias_vec}`;
- `supports_fp8_a16`, `fp8_a16_scratch_bytes`, `fp8_a16_bf16`, `fp8_a16_f32`, `fp8_a16_swiglu_bf16`, `fp8_a16_silu_tail`, `fp8_a16_sigmoid_gate_add`, `fp8_a16_gated_mix`, `fp8_a16_scaled_residual_add`.

### Top-K
- `gemv_topk_blocks(valid_rows)` — ceil(valid_rows/64), capped k_gemv_topk_max_blocks;
- `supports_gemv_topk`, `gemv_topk`.

### Деквант/квант-утилиты
- `dequant_rows`, `dequant_fp8_rows`, `dequant_int8_rows`, `quantize_fp8_rows`, `quantize_int8_rows`, `split_q8_0`, `pack_bf16_to_q8_0`, `unpack_int8_rows`, `unpack_int8_to_fp8`, `pack_dense_to_q4_0`, `pack_dense_to_q4_0_s8tc_chunked`.

### W8A8 / Q8-TC GEMM
- **`W8A8Gemm`** — `{x_i8, ldx, w_i8, ldw, x_scales, w_scales, y_bf16, ldy, m, n, k, w_sign_mag}`; `supports_w8a8_gemm`, `w8a8_gemm`;
- **`Q8TcGemm`** — `{x_i8, x_d, w (Dense*), y_bf16, ldy, m}`; `supports_q8_tc_gemm_shape`, `supports_q8_tc_gemm`, `quantize_act_q8_tc`, `q8_tc_gemm`.

### S8TC
- `enum class S8tcPath {none, splitk_bt1_m1, splitk_bt1, splitk_bt2, splitk_bt3, splitk_bt4, bt1, bt2, bt3, bt4}`; `pick_s8tc_path`; `repack_to_s8tc`.

### EXL3
- `exl3_supports_gemv`, `exl3_gemv_topk_blocks(w, valid_rows)` (strip_map → map_strips; иначе ceil(valid_rows/128), capped rows/128), `exl3_supports_gemv_topk`, `exl3_gemv_scratch_bytes`, `exl3_dequant_fp8_stage_bytes`, `exl3_gemv_topk`, `exl3_repack_strips`, `exl3_repack_strips_batched`, `exl3_gemv`, `exl3_dequant_rows_bf16/f32`, `exl3_dequant_fp8_rows/int8_rows` (caller-owned stage), `exl3_quant_f32/bf16_to_split_q8_0`, `exl3_transcode_dense_chunked`.

### Mix / Gates / Router
- **`MixRowCopy`** — `{src, src_stride, dst, dst_stride, cols}`;
- **`Mix`** — `{blocks, nblocks, base, write, visit, partial_out, queries, queries_count, norm_w, out_bf16, out_f32, new_bf16 + stride, out_copy + stride, copies[2], m, hidden = 2304}`;
- `mix`, `mix_pair`, `mix_router`, `mix_pair_gates`, `mix_gate_router`, `block_residual_prefill`;
- **`Gates`** — `{h, h_shared, msg, num_gates, m, w_down/w_forget/w_gain + scales, weight_format, norm_w, out_bf16, out_f32, hidden, workspace}`; `gates`;
- **`Router`** — `{x_bf16, m, w_bf16, bias, idx, wts, hidden, experts = 128, top_k = 8, workspace, score, routed_scaling_factor, bias_alt, alt_bias_mask, extra_row_w_bf16, extra_row_out_bf16, active_rows_dev}`; `router`;
- **`GateRows`** — `{h[3], msg[3]}`; `gate_inputs`, `gate_apply`.

### Прочие утилиты
- `embed` (две перегрузки: bf16-таблица / weights::Dense);
- `rms_norm`, `static_conv`, `conv_state_update`, `static_conv_slots`, `conv_state_commit_slots`, `widen_ids`, `put_rows`, `cast_bf16_to_f32`, `store_tap`, `quantize_act_fp8`, `quantize_bf16_to_nvfp4_swz`, `swiglu_quantize_bf16_to_nvfp4_swz`, `swizzle_nvfp4_scales_128x4`, `quantize_mxfp8_rows`, `quantize_act_int8`, `scale_bf16_unpad`, `scale_bf16_rows_cols`, `scale_wproj_bf16`;
- **`mxfp8_cublaslt_min_m(w, facts)`** — grid_n = ceil(rows/128): grid_n·4 ≤ sms → 33; grid_n·2 < sms → 48; иначе 96;
- **`supports_mxfp8_cublaslt_shape(w, m, facts)`** — block-scaled MMA + mxfp8 + row_major + swizzled_scales + без zeros/group_elems; rows ≥ 64 кратность 16; cols ≥ 256 кратность 32; m ≥ min_m;
- `supports_s8tc_q6k_topk`, `s8tc_q6k_topk_scratch_bytes`, `s8tc_q6k_topk`.

## src/kernels/dense/mix_fused_l2.cu (750 строк)

Cooperative-fused ядра: gates (+ роутер), mix_pair_gates, mix_gate_router. `seppia::kernels::dense`.

### Device-хелперы
- `reduce_scatter_8<M>(in[M])` — редукция по 8 lane (sub-группы): pow2-заполнение, shfl-xor (o = 4..pow2), `transpose_stage<pow2/2>`.
- `dot_gall_f32_reduce8<M>(w[8], gall, sub)` — dot-произведение 8 весов с gall-строками (float4×2) + reduce_scatter_8.
- `dot_gall_reduce8<Fmt, M>(u, gall, sub)` — unpack8 + dot.
- `gate_counter_base<B>()` — 16 (B = 32) / 24 (B = 16); `mix_pair_gates_counter_base<B>()` — 36 / 49.
- `gates_l2_ss_arrive<B, M>(coop, my_sq, red, ws_ss_g, rank, t, warp, lane, cnt_ss, target)` — shuffle-xor (8, 16) по my_sq; запись red; `__stcg(ws_ss_g + t·B + rank, sum_l2_warps)`; `coop_barrier_arrive_mono<B>`.
- `gates_l2_ss_rinv<B, M>(coop, ws_ss_g, s_rinv, warp, lane, sub, cnt_ss, target)` — barrier wait; warp < M: сумма по B (ldcg) + warp_reduce_sum → `s_rinv[warp] = rsqrt(s/k_h + eps)`; возврат `s_rinv[sub]`.

### `gates_l2_body<B, M, PreNormBf16, FuseRouter, Evict, Fmt>` — тело fused-gates
- Конфигурация: `k_rpc = k_gate_rank/B`; `k_cpc = k_h/B`; `k_c_iters = k_cpc/k_l2_grps`; `k_n = k_rpc·M`; static_assert (k_rpc ∈ {2, 4}).
- Роли: rank = blockIdx % B; g = blockIdx / B; sub = t & 7; grp = t >> 3; col = t·8.
- **down-фаза**: загрузка wdh/wdm (w_down, две половины строки) в регистры; ранний prefetch forget/gain (PreNormBf16 && !FuseRouter); пред-распаковка весов (k_pre_unpack); PreNormBf16: `coop_wait_producers(cnt_prod)` → загрузка нормализованных BF16-входов (xh/xm из ws_norm через `__ldcg`) → dot_wd → `reduce_to_smem<k_n>` → `__stcg(ws_down)` (round_bf16, ×sd_pf для кванта); иначе: `pdl_wait_fenced` → по m: загрузка h/msg (float4×2), sumsq, редукция, rinv, round_bf16x8, dot_wd, запись ws_down;
- `coop_barrier_arrive_mono<B>(cnt_down)`; сброс prod-счётчиков (gate_done: два продюсера — gt == 2);
- prefetch forget/gain (если не ранний); загрузка h_reg/m_reg/sf_reg/sg_reg (sub < M); пред-распаковка fg-весов (k_pre_unpack_fg);
- `coop_barrier_wait(cnt_down)`; загрузка gall из ws_down (float4, t < k_g4);
- gate-вычисление: по it: df/dg через `dot_gall_*_reduce8` (или загрузка uf/ug); `gv = (1 − tanh(df·sf))·h + tanh(dg·sg)·m`; my_sq += gv²;
- `gates_l2_ss_arrive`; загрузка norm_w (nw_reg); `gates_l2_ss_rinv`;
- финал: по it: `ov = hv·rinv·nw`; shuffle-down (8, 16, 24) → float4; out_f32 (lane < M: float4-запись) и out_bf16 (`store_bf16x4`);
- **FuseRouter**: `k_r_rpc = k_experts/B`; `coop_barrier_arrive_mono(cnt_xm)`; `prefetch_router_weights`; `coop_barrier_wait`; `router_dot_finish<B, M, true>`; иначе `pdl_trigger_safe`.

### Ядра
- **`gates_l2_fused_kernel<B, M, Evict, Fmt>`** — `__launch_bounds__(k_l2_nt, (B ≥ 32 || M ≤ 1) ? 2 : 1)`; shared gall/red/s_rinv/s_last; counters: cnt_down = counters + base + 2g; тело без PreNormBf16/FuseRouter.
- **`mix_pair_gates_kernel<Ns, Q, B, M, Evict, Fmt>`** — `__launch_bounds__(k_l2_nt, ...)`; shared union MixSmem/GateSmem; bid < 2M: mix-путь (a: bid < M → `mix_token<Ns, Q, ..., WriteNormBf16 = true>` в ws_norm; b: `mix_token<2, 4, ...>` в ws_norm + slab); `release_prod_counter(cnt_prod = counters + 34)`; иначе gate-путь (rank = cid % B; cnt_prod = counters + 35; `gates_l2_body<..., PreNormBf16 = true, ...>` с xh/xm из ws_norm).
- **`mix_gate_router_kernel<Ns, M, HasCopies, Evict, Fmt>`** — `__launch_bounds__(k_l2_nt, (M ≤ 2 && !HasCopies) ? 2 : 1)`; cnt_prod = counters + 42; bid < M: mix-путь (WriteNormBf16 → ws_norm); M ≤ bid < 2M: нормализация msg (sumsq → rinv → BF16 в ws_norm + slab); иначе gate-путь с FuseRouter = true (cnt_down = 43/44; cnt_rt = 45/46; rt из RouterL2Args).

### Лончеры
- `launch_mix_pair_gates_impl<Ns, Q, M, Evict, Fmt>` — need = 2M + 3B; B ∈ {32, 16} (первый удачный); `sync::try_launch_coop`.
- `launch_mix_pair_gates_m<M, Evict, Fmt>(ns, q, ...)` — q == 1: ns ∈ {2, 3, 4}; q == 3: ns ∈ {3, 4}.
- `launch_mix_gate_router_impl<Ns, M, HasCopies, Evict, Fmt>` — need = 2M + 32; M == 1 + copies → CHECK(false).
- `launch_mix_gate_router_m<M, Evict, Fmt>(ns, ...)` — ns ∈ {3, 4}; dispatch_bool(has_copies).
- `try_launch_gates_l2_fused_impl<M, Evict, Fmt>(a, num_gates, scratch_bytes, sms, counters, use_pdl, stream)` — проверка scratch ≥ gates_down_bytes(M) + num_gates·B·M·4; need = num_gates·B; B ∈ {32, 16}.

### Публичные функции
- **`detail::try_launch_gates_l2_fused(args, sms, use_pdl, use_l2, stream)`** — проверка counters; `dispatch_m` × `dispatch_evict` × `dispatch_fmt` → impl; возврат «запустилось».
- **`mix_pair_gates(primary, msg, gate_args, facts, paths, stream)`**:
  - can_fuse: non_coop + has_coop_launch + is_fast_m(m) + без edit + равные m + num_gates == 3 + валидные (ns, q): (q == 1 && ns ∈ 1..3) или (q == 3 && ns ∈ {2, 3}); h_shared == (q == 1); msg: nblocks == 1, queries == 4; out_bf16 == null у обоих; out_f32 == h/msg; scratch ≥ gates_down + gates_gated; counters;
  - fusion: ws_norm = scratch + gates_down_bytes(m); `dispatch_fast_m` × evict × fmt → `launch_mix_pair_gates_m`;
  - fallback: `mix_pair` + `gates`.
- **`mix_gate_router(mix_args, gate_args, router_args, facts, paths, stream)`**:
  - can_fuse: non_coop + coop_launch + fast_m + без edit + !(m == 1 && copies) + равные m + num_gates == 1 + queries == 1 + ns ∈ {2, 3}; out_f32 == h; gate out_bf16 == router x_bf16; scratch/counters;
  - fusion: rt.ws_logits = ga.ws_down; `dispatch_fast_m` × evict × fmt → `launch_mix_gate_router_m`;
  - fallback: `mix` + `gates` + `router`.

## src/kernels/dense/s8tc_topk_wide.cu (763 строки)

Wide-вариант Q6_K top-K stage-1 (m > 8) + merge-ядра. `seppia::kernels::dense`.

- Константы: `k_s8tc_topk_max_m = 128`; `k_s8tc_topk_max_k = 64`; `k_s8tc_topk_max_blocks = 256`.

### Ядра
- **`quantize_x_q8_topk_s8tc_kernel<KBlockMajor>(x, m, cols, nblocks, q8_qs, q8_ds)`** — `__launch_bounds__(128)`; варп = Q8-блок (mi, b); NaN-детект (`__any_sync(isnan)`); amax-редукция (xor 16..1); `valid = !has_nan && valid_quant_amax`; при NaN — d = 0x7FC00000 (NaN-биты); q = clamp(round(xf·inv_d), ±127) (0 при !valid); упаковка 4 байт (xor 1, 2, b1^2); **KBlockMajor**: dst_idx = b·m + mi (иначе — линейный idx); ds = (d, 0).
- **`Q6kPackSmem<Warps>`** — `{uint4 a[Warps][32]; float2 sc[Warps][16];}` — SMEM-упаковка Q6_K-тайлов.
- **`TopkWideSmem<Warps, BT, MaxK, IsArgmax>`** — vals/ids/kth_v/kth_i + union {pack; cand[Warps][8][17]}; specialization для IsArgmax — только pack.
- **`s8tc_q6k_topk_wide_kernel<Warps, BT, MaxK, IsArgmax, Evict>`** — `__launch_bounds__(Warps·32, occupancy)`:
  - k_warp_m = BT·8 (строк activations на варп); k_cta_m = Warps·k_warp_m; m_base = blockIdx.y·k_cta_m;
  - инициализация: IsArgmax — best_v/best_i в регистрах; иначе — vals/ids/kth в SMEM;
  - цикл по тайлам (blockIdx.x + gridDim.x): по blk_base (шаг Warps): каждый варп грузит свой Q6_K-блок (`fetch_q6k_stream_tile`), ручной decode (a0..a3 через `__vsub4`), запись в SMEM pack (a + sc half2→float2); `__syncthreads`;
  - по ks (Warps подблоков): загрузка av/sc из SMEM; b0/b1 из q8_qs (KBlockMajor-раскладка `qs_b + (blk·m_total + m_w)·8`); два `mma_m16n8k32_s8` (a_lo/a_hi); acc[bt][j] += d·(f0.x·s + f0.y·h);
  - **IsArgmax**: per-bt: topk_better по r0/r1; shuffle-xor (16..4); gid == 0 обновляет best;
  - **top-K**: beat-детект по kth-порогу; `__any_sync`; кандидаты в SMEM cand; lane < 8: вставка 16 кандидатов через `insert_topk_smem`; обновление kth;
  - финал: stage-запись (IsArgmax: gid == 0, по bt/c0/c1; top-K: по lane-итерациям).
- **`launch_s8tc_topk_wide<Warps, BT, MaxK, IsArgmax>`** — сетка (n_blocks, ceil(m/k_cta_m)); carveout 100 (не для argmax); Evict first/none.
- **`s8tc_argmax_merge_kernel(stage_vals, stage_ids, num_chunks, ids_out, vals_out)`** — `__launch_bounds__(256)`; blockIdx.x = m; глобальный argmax по chunk'ам: локальный best → shuffle-редукция → sm_v/sm_i[8] → варп-0 редукция; `ids_out[m] = (wi == 0x7FFFFFFF) ? −1 : wi`.
- **`s8tc_topk32_merge_bitonic_kernel`** — слияние top-32: по варпам: итерации по chunk'ам; pass-фильтр по kth-порогу (shuffle из lane top_k−1); `warp_bitonic_sort32_asc` кандидатов; слияние с текущим (`warp_bitonic_merge32_desc`); затем cross-warp слияние (stride 4..1) через SMEM; warp 0 пишет ids/vals.
- **`s8tc_topk64_merge_kernel`** — слияние top-64: per-warp SM-топ (insert_topk_smem по ballot-маске, lane 0); cross-warp слияние tid == 0; запись.
- `choose_s8tc_topk_blocks(valid_vocab, sms, mult_cap)` — max_tiles = ceil(valid_vocab/16); mult = clamp(mult_cap, 1, max_blocks/sms); wave_cap = min(max_blocks, mult·sms); ответ min(wave_cap, max_tiles).

### Публичные функции
- **`supports_s8tc_q6k_topk(w, m, top_k)`** — m ∈ 1..128; top_k ∈ 1..64; q6_k; s8tc_16x32; rows/cols > 0; cols % 256 == 0; row_map == null.
- **`s8tc_q6k_topk_scratch_bytes(m, cols, valid_vocab, top_k)`** — qs + ds + stage_vals + stage_ids (align 256 каждая); chunks = min(256, ceil(valid_vocab/16)).
- **`s8tc_q6k_topk(x_bf16, m, w, valid_vocab, top_k, ids_out, vals_out, scratch, scratch_bytes, facts, paths, stream)`**:
  1. проверки (указатели; supports; valid_vocab ∈ [top_k, rows]; scratch);
  2. `use_wide = (m > 8)`; `mult_cap = (top_k == 1 || (top_k ≤ 32 && m ≤ 64)) ? 4 : 2`; `n_blocks = choose_s8tc_topk_blocks(...)`;
  3. разбивка scratch (take с align 256): q8_qs/q8_ds/stage_vals/stage_ids;
  4. квантование входа: KBlockMajor = use_wide;
  5. stage-1: !use_wide → `launch_s8tc_q6k_topk_stage1`; use_wide → `launch_s8tc_topk_wide` (Warps/BT/MaxK по m: ≤ 16 → 2/1; ≤ 32 → 4/1; ≤ 64 → 8/1; иначе 8/2; MaxK = 1/32/64 по top_k);
  6. merge: top_k == 1 → argmax_merge; ≤ 32 → topk32_merge_bitonic; иначе topk64_merge.

## src/kernels/dense/gemv_swiglu.cu (769 строк)

Fused SwiGLU GEMV (gate+up): dp4a / MMA split-K / native-форматы. `seppia::kernels::dense`.

### Ядра
- **`gemv_swiglu_dp4a_kernel<Fmt, M, WarpsPerRow, Evict>(w_gate, w_up, q8_qs, q8_ds, out_bf16, zero_opaque)`** — `__launch_bounds__(256, ...)` ( occupancy-зависит от версии CUDA и M/Fmt); WarpsPerRow ∈ {1, 2, 4}; k_rows_per_cta = 4/WarpsPerRow; warp-разбивка: lr (строка), sub (is_up + sk); `pdl_fence_and_launch`; `dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>` для gate и up; sm_red[k_rows][2][WarpsPerRow][M]; варп-редукция; tid < k_rows: сумма g/u по WarpsPerRow; `y = silu(g)·u`; `out_bf16[m·rows + out_row] = f32_to_bf16_bits(y)`.
- **`gemv_swiglu_mma_q8_split_kernel<M, Evict>(...)`** — `__launch_bounds__(128, M ≤ 4 ? 6 : 4)`; k_tile_rows = 16, k_sk = 4; `MmaQ8TileSmem<M>`; `pdl_wait_fenced`; phys_rows[4] (warp·4 + k); `run_half(w, slot)`: `mma_q8_split_reduce` + запись частичных в split_partial (layout: (bx·(2·k_sk) + slot·k_sk + sk)·16·M + pm·16 + pr); run_half(gate, 0), run_half(up, 1); `splitk_arrive_last_u32(split_done, bx, k_sk)`; последний CTA: сумма g/u по k_sk (`__ldcg`), y = silu(g)·u → out_bf16.
- **`swiglu_q8_tile_epilogue<M, Sk>(bx, by, tid, local_sum, split_partial, split_done, out_bf16, q8_qs_out, q8_ds_out, rows, sm_is_last)`** — запись частичных (layout (bx·2Sk + by)·M + pm)·32 + pr; arrive_last(2·Sk); последний CTA: сумма g/u; y; out_bf16 + `emit_q8_blk_warp32` (blk = pm·(rows>>5) + bx).
- **`gemv_swiglu_q8_mma_split_kernel<M, Evict>(g_data, g_scales, u_data, u_scales, rows, cols, q8_qs, q8_ds, split_partial, split_done, out_bf16, q8_qs_out, q8_ds_out)`** — `__launch_bounds__(256, 2)`; k_sk = 4; grid (rows>>5, 8): by: is_up = by >> 2, sk = by & 3; варпы: wg = warp >> 2 (полугруппа строк), lw = warp & 3; phys_rows = r0 + wg·16 + lw·4 + k; `mma_q8_split_reduce` в sm[wg]; local_sum из sm[hwg].red; epilogue.
- **`gemv_swiglu_q8_dp4a_split_kernel<M, Evict>(...)`** — `__launch_bounds__(256, 3)`; sm_red[32][M]; 4 итерации по варпам (rl = warp + i·8); `dot512_q8_0_split` по k_sk; epilogue.
- **`gemv_swiglu_native_kernel<Fmt, M, Evict>(wg, sg, wu, su, rows, cols, x, out_bf16, zero_opaque)`** — `__launch_bounds__(256, 4)`; native-форматы (bf16/int8/fp8): один блок на строку; `accum_u4_pair` (total_u4 == 256: прямая загрузка; иначе конвейер cg/cu с prefetch); special-case cols == 2048 (u2-загрузки, `accum_native_u2_m`); warp-редукции ag/au; sm_red[k_warps][2][M]; `pdl_launch_dependents`; tid < M: sc_g/sc_u (`native_row_scale`); gv/uv = round_bf16(сумма·scale); `out = silu_f32(gv)·uv`.
- **`gemv_swiglu_native_wide_mma_kernel<Fmt, Evict>(...)`** — `__launch_bounds__(128, 4)`; широкий MMA-путь (m > k_max_decode_m): k_unit = 4·k_span; сетка (rows/16, (m+7)/8); cs[4][8][17] + sm_g[8][17]; `run_mat(w)`: поUnits (u += 2): `ld_stream_256b_pred` (la/lb-предикаты) + однократный `pdl_wait_fenced` + `mma_load_x_step` ×2; хвостовой unit; `mma_store_tile_smem`; gate → sm_g (сумма 4 варпов); up → cs; `pdl_launch_dependents`; финал: gv/uv → out_bf16.

### Лончеры
- `launch_swiglu_q8_evict<M, Evict>` — сетка (rows>>5, 8); M ≥ 2 → MMA-split; иначе dp4a-split.
- `launch_swiglu_q8<M>` — `l2::dispatch_evict`.
- `launch_swiglu_dp4a_wpr<M, WarpsPerRow, Evict>` — сетка ceil(rows/(4/WPR)); `dispatch_dp4a_format`.
- `launch_swiglu_dp4a_evict<M, Evict>(..., target, nchunks, use_pdl, ...)` — M ≥ 2 + q8_0 + scales + чётные nchunks512 ≥ 4 + tiles ≤ k_q8_splitk_max_tiles + выравнивание 16 → MMA-split (сетка (tiles, 4)); иначе WPR-эвристика: rows ≤ target && nchunks ≥ 4 → 4; rows ≤ 2·target && nchunks ≥ 2 → 2; иначе 1.
- `launch_swiglu_dp4a<M>` — dispatch_evict.

### Публичные функции
- **`supports_gemv_swiglu(w_gate, w_up, m)`**:
  - fp8: supports_fp8_a16 для обоих + row_map == null + равные размеры;
  - native: m ∈ 1..32; native_fused_weight_ok (оба, без row_map); равные формат/размеры; m ≤ 2 или m > k_max_decode_m или (tiles ≤ max_tiles && tiles·256 ≤ partial_floats);
  - прочие: m ∈ 1..32; dp4a_eligible (оба); равные формат/размеры; row_map == null.
- **`can_gemv_swiglu_q8(w_gate, w_up, m)`** — supports + (s8tc_16x32: rows % 32 == 0, tiles ≤ 1024 и ≤ max_tiles, cols % 256 == 0) или (q8_0 row_major + scales + rows % 32 + tiles + cols % 512 == 0 + nchunks512 ≥ 4 + выравнивание 16 + partial-бюджет).
- **`gemv_swiglu_bf16_prepared(x_bf16, m, cols, w_gate, w_up, out_bf16, facts, paths, stream, q8_in_slot, q8_out_slot, q8_ws)`** → bool (true — если Q8-выход эмитирован):
  1. проверки + validate_weight (оба, без row_map);
  2. fp8 row_major → `fp8_a16_swiglu_bf16` (требует x/out, q8_out_slot < 0); false;
  3. native: m ≤ 2 → `dispatch_native_m12` → `gemv_swiglu_native_kernel` (сетка rows, 256); m > k_max_decode_m → `dispatch_native_mma` → `gemv_swiglu_native_wide_mma_kernel` (сетка (rows/16, (m+7)/8), 128); иначе → `detail::launch_native_mma_swiglu`; false;
  4. s8tc (оба, поддерживаемый формат, rows % 32 == 0) → `detail::s8tc_swiglu_q8` (emit = q8_out_slot ≥ 0; проверка алиасинга слотов); возврат emit;
  5. Q8-выход запрошен и can_gemv_swiglu_q8 → чанки по k_max_decode_m: сдвиг qs/ds под-слотов; `dispatch_m` → `launch_swiglu_q8`; true;
  6. иначе: чанки по k_max_decode_m; target = sms·4; nchunks = cols >> 8; `dispatch_m` → `launch_swiglu_dp4a`; false.
## src/kernels/dense/weight_tile.cuh (831 строка)

Тайловая абстракция веса: CRTP-специализации `WeightTile<Fmt>` с единым интерфейсом `load_row_scale / load_block / decode8_f32 / decode8 / dot8` для всех квант-форматов. `seppia::kernels::dense` (namespace `detail` — только три пакетных примитива).

### detail-примитивы
- `pack_f32x8_to_bf16x2(w[8], out_bf16x2[4])` — 4×`pack_bf16x2`;
- `dot_f32x8_bf16x2(w[8], x_bf16x2[4])` — распаковка x (bf16_lo/hi_to_f32) + 8 FMA;
- `dot_bf16x2_bf16x2(w_bf16x2[4], x_bf16x2[4])` — парные BF16-dot.

### Общие хелперы
- **`decode8_nibble_half<MapFn>(qs, rem, scale, map, out[8])`** — распаковка половины 8-nibble блока: `hi = rem >= 16`; байты `qs + (hi ? rem-16 : rem)`; nib = hi ? b>>4 : b&0xF; `out[i] = map(nib)·scale`;
- **`block_ptr<Block>(w, phys_row, block_idx, block_k)`** — `data + (phys_row·(cols/block_k) + block_idx)·sizeof(Block)`;
- **`BlockTileOps<Derived, BlockK>`** — CRTP-база: `load_row_scale` → 1.0f; `decode8` = `Derived::decode8_f32` + `pack_f32x8_to_bf16x2`; `dot8` = `decode8_f32` + `dot_f32x8_bf16x2`.

### WeightTile<Fmt> — специализации (k_block_k, BlockState, load_block, decode)
- **bf16** (k_block_k = 8): `BlockState{uint4 raw}`; load = 16B `__ldg` из `data + row·cols + block·8`; `decode8_f32` = `unpack_bf16x8`; `decode8` = копия raw.x..w; `dot8` = `dot_bf16x2_bf16x2`.
- **fp8** (k_block_k = 16): `load_row_scale` = `__ldg(scales + row)`; load = 16B из `data + row·cols + block·16`; `decode8_f32` = 2×`unpack_e4m3x4` (sub_k==0 → raw.x/y, иначе raw.z/w); `decode8` = 4×`e4m3x2_to_bf16x2`; `dot8` через decode8_f32.
- **int8** (k_block_k = 16): `load_row_scale` = `__ldg(scales+row) · k_int8_sm_unit`; `decode8` = `i8_sm_lo/hi_to_bf16x2` ×4; `decode8_f32` = decode8 + `unpack_bf16x8`; `dot8` = `dot_bf16x2_bf16x2`.
- **int4** (GPTQ, group_elems == 128; k_block_k = 128): `BlockState{const uint32_t* words; float scale; float neg_zero_scale}`; load_block: `num_groups = cols/128`; scale = `quant_f16_to_f32(__ldg(scales_h + row·num_groups + block_idx))`; zeros: байт `zbytes + row·((num_groups+1)/2) + (block_idx>>1)`, nibble = block_idx&1 ? hi : lo; `neg_zero_scale = -zero·scale`; `words = qwords + row·(cols/8) + block_idx·16`; `decode8_f32`: `q = (word >> 4i) & 0xF`, `out[i] = fmaf(q, scale, neg_zero_scale)`.
- **q4_0** (k_qk_q4_0): `BlockState{qs, d}`; load: `ptr = block_ptr<BlockQ4_0>`, `qs = ptr+2`, `d = f16→f32(load_u16_unaligned(ptr))`; decode: `decode8_nibble_half`, map = `nib - 8`.
- **q5_0** (k_qk_q5_0): `BlockState{qs, qh, d}`; load: `qs = ptr+6`, `qh = load_u32_unaligned(ptr+2)`, d из ptr; decode: hi-бит из `qh` (bit `j+12` если hi-половина, иначе `(qh>>j)<<4 & 0x10`), `out = (nib|xh) - 16)·d`.
- **q8_0** (k_qk_q8_0): `BlockState{const int8_t* qs, d}`; два layout-а: если `scales != null` — данные плоские int8 (`idx·32`, scale из `scales + idx`), иначе BlockQ8_0 (`qs = ptr+2`, d из ptr); decode: `qs[sub_k+i]·d`.
- **q2_k** (k_qk_q2_k): `BlockState{blk}`; decode: `half128 = sub_k>>7`, `shift = 2·((sub_k>>5)&3)`, `sc = blk[sub_k>>4]`, `dm = u32 @ blk+80` (aligned4 ? `__ldg` : unaligned), `ds = f16(dm&0xFFFF)·(sc&0xF)`, `ms = f16(dm>>16)·(sc>>4)`, q-слова `@ blk+16+half128·32+(sub_k&31)`, `q0/q1 = (w >> shift) & 0x03030303`, `out = fmaf(ds, q, -ms)`.
- **q3_k** (k_qk_q3_k): `BlockState{blk, d}` (d = f16 @ blk+108); decode: `sb = sub_k>>5`, `m_bit = 1<<sb`, `ds = d·q3_k_scale_at(blk+96, sub_k>>4)`, q = 2-бит из `blk+32+half128·32+l0`, high-bit из `hm = blk+l0` (`(hm[i]&m_bit) ? 0 : -4`), `out = ds·v`.
- **q4_k** (k_qk_q4_k): `BlockState{qs, scales, d, dmin}`; load: `qs = ptr+16`, `scales = ptr+4`, d/dmin из f16 @ ptr/ptr+2; decode: `chunk64 = sub_k>>6`, `half32 = (sub_k>>5)&1`, `decode_k4_scale_min(chunk64·2+half32, scales, sc, m)`, `ds = d·sc`, `ms = dmin·m`, nibble из `qs + chunk64·32 + off32`, `out = ds·nib - ms`.
- **q5_k** (k_qk_q5_k): `BlockState{blk, d, dmin}`; decode: scale/min из `blk+4` через `decode_k4_scale_min`; `ubit = 1 << (chunk64·2+half32)`; `ql = blk+48+chunk64·32+off32` (lower nibbles), `qh = blk+off32` (high bits); aligned4-ветвление загрузок; `out = ds·(lo+hi) - ms`.
- **q6_k** (k_qk_q6_k): `BlockState{blk, d}` (d = f16 @ blk+208); decode: `ql = blk + half128·64 + (quad32&1 ? 32 : 0) + l0` (lower 4 бит), `qh = blk+128+half128·32+l0` (upper 2 бита), scale int8 @ `blk+192 + half128·8`, `ds = d·sc[is + 2·quad32]`; `q = (low4 | (hi2<<4)) - 32`; `out = ds·q`.
- **iq4_nl** (k_qk_iq4_nl): `BlockState{qs, d}`; qs = ptr+2; decode: `decode8_nibble_half`, map = `iq4nl_value(nib)`.
- **iq4_xs** (k_qk_iq4_xs): `BlockState{qs, scales_l, scales_h, d}`; load: qs = ptr+8, scales_l = u32 @ ptr+4, scales_h = u16 @ ptr+2, d из ptr; decode: `ib = sub_k>>5`, `rem = sub_k&31`, `ls = ((scales_l >> 4ib) & 0xF) | (((scales_h >> 2ib) & 3) << 4)`, `dl = d·(ls-32)`, `decode8_nibble_half(qs + ib·16, rem, dl, iq4nl_value)`.
- **mxfp4** (k_qk_mxfp4): `BlockState{blk, row_end}`; decode = `qdec::decode8_mxfp4_safe(blk, row_end, sub_k, out)`.
- **QdecWeightTile<Block, BlockK, DecodeFn>** — CRTP-обёртка: `load_block = block_ptr<Block>`, `decode8_f32 = DecodeFn(blk, sub_k, out)`. Специализации: q4_1 (BlockQ4_1, decode8_q4_1), q5_1, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s.
- **Mxfp8WeightTile<k_block32>** (BlockK = 8): `BlockState{uint2 raw, float scale}`; load: `raw = __ldg(uint2 @ data + row·cols + block·8)`; `sc_cols = (cols+31)>>5`; `sc_row = k_block32 ? row>>5 : row`; `scale = ue8m0_scale_f32(scales[sc_row·sc_cols + (block·8)>>5])`; decode: 2×`unpack_e4m3x4` × scale. Специализации: **mxfp8** = `Mxfp8WeightTile<false>`, **mxfp8_block32** = `Mxfp8WeightTile<true>` (scale на 32 строки).
- **fp8_block** (BlockK = 8): `BlockState{uint2 raw, float scale}`; `sc_cols = (cols+127)>>7`; `scale = __ldg(f32 @ scales + (row>>7)·sc_cols + (block·8)>>7)`; decode как mxfp8.
- **nvfp4** (BlockK = 16): `BlockState{uint2 raw, float scale}`; off = `row·(cols>>1) + block·8`; `sc_byte = scales[row·(cols>>4) + block]`; `scale = e4m3_scale_f32(sc_byte) · w.global_scale · 0.5f`; decode: `word = sub_k==0 ? raw.x : raw.y`; по байтам: `mxfp4_value(byte & 0xF)` и `mxfp4_value(byte >> 4)` × scale.

### Диспетчеры
- **`dispatch_quant_format<Fmt>(fmt, err, fn)`** — switch по 22 квант-форматам (int4, q4_0, q5_0, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, mxfp4, q4_1, q5_1, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s) → `fn(integral_constant<Fmt>{})`; default → `SEPPIA_CHECK(false, err)`.
- **`dispatch_dense_format(fmt, err, fn)`** — bf16/fp8/int8 напрямую; иначе `dispatch_quant_format`.

## src/kernels/dense/weight_tile_dp4a.cuh (850 строк)

DP4A/MMA-пути dot-произведений квантованного веса с Q8-квантованными активациями. `seppia::kernels::dense`.

### Константы и детекторы
- **`supports_dp4a_format(fmt)`** — true для: q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_xs, q4_1, q5_1, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s.
- `k_dp4a_needs_sum<Fmt> = format_spec(Fmt).needs_q8_sum`.

### detail-хелперы
- `ld_u32_stream<E>(ptr, pol)` / `ld_u64_stream<E>(ptr, pol)` — обёртки `l2::ld_stream_u32/u2`.
- `lds_u32_u16(p)` — два u16 → u32.
- `load_x_bf16_f32(ptr)` — sm_90+: asm `ld.global.u16` + `bf16_bits_to_f32`; иначе `__bfloat162float(__ldg(ptr))`.
- **`decode_k4_sc_m_u32(j, s0, s1, s2, sc, m)`** — распаковка scale/min из K-заголовка: j < 4 → `sc = (s0 >> 8j) & 63`, `m = (s1 >> 8j) & 63`; иначе 4-битная часть из s2 + 2 бита из s0/s1 (см. код).

### Квантование активаций
- `quantize_f32_warp32<NeedsSum>(xf, dst_qs, dst_d, dst_s, lane)` — обёртка `q8::quantize_f32_warp32`.
- `quantize_x32_warp<NeedsSum>(x_ptr, ...)` — загрузка BF16 по lane + квантование.

### Загрузка весов
- **`load_q6k_raw_warp<Evict>(w_data, global_blk, wpol, lane, u0, u1, odd)`** — BlockQ6_K = 210B (2 mod 4): нечётные блоки stepping back 2B + `__byte_perm`-склейка; `odd = (global_blk & 1)`; u0 = lane-е u32; lane < 20 → u1 = base+32+lane; lane == 20 → odd ? base+52 : u16 @ ptr+208.

### Dot-ядра
- **`dot256_q8_0<M, Evict, SplitScales>(w, phys_row, chunk_idx, nchunks, q8_qs, q8_ds, nblocks, wpol, lane, acc[M])`** — 256-элементный q8_0-dot: SplitScales — data = uint2 @ global_blk·256, scales = u32 @ global_blk·8 (d-пары через shuffle); иначе interleaved BlockQ8_0 (8·34B на блок, word-склейка через `__byte_perm` + shuffle-цепочка u0x/u0y/u1x/u1y); sb = lane>>2, q = lane&3; `dp = dp4a(q1, xq.y, dp4a(q0, xq.x, 0))`; `acc[m] = fma(d·ds.x, dp, acc)`.
- **`dot256_dp4a<Fmt, M, Evict>(...)`** — диспетчер по формату:
  - q8_0 → `dot256_q8_0` (SplitScales = scales != null);
  - q2_k → `qdec::dp4a_256_q2_k`;
  - q3_k — inline: 110B блок (odd-склейка), hm-биты (blk+l0), s0/s1/s2 scale-слова, `ql0/ql1 = (qs_w >> 2j0) & 0x03030303`, `q = vsub4(ql | hm<<2, 0x04040404)`, ds из aux_w;
  - q4_k/q5_k — inline: K4-заголовок (d/dmin f16 + s0..s2), `decode_k4_sc_m_u32`, vl-слова; q5_k: hi-биты из `hdr[4+g]` (сдвиги по chunk64); min-вычет через `xd.y` при g == 0;
  - q6_k — inline: `load_q6k_raw_warp` + stitch; `q6_sub32_u32((vl & 0x0F0F0F0F) | hi2)`; int8-скейлы из u1a;
  - iq4_xs — inline: hdr (d + scales_l/h), `iq4nl_decode4_nibbles`, dl = d·(ls−32);
  - q4_1/q5_1/q2_0 → `qdec::dp4a_256_q4_1/q5_1/q2_0`; iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s → `qdec::dp4a_256_*`.
- **`dot512_q8_0_split<M, Evict>(...)`** — 512-элементный split-dot: data = uint4 @ global_blk·512 (split-формат), scales = u32-пары; sb = lane>>1, half = lane&1; 4×dp4a по qw.x..w; `acc[m] = fma(d·ds.x, dp, acc)`.

### SMEM-распаковка (для MMA-путей)
- **`unpack_q5k_to_smem(hdr, vl, lane, sm_w_row, sm_ds_row)`** — Q5_K → SMEM: `sm_w_row[sb·8+g] = (vl & 0x0F0F0F0F) | hi` (hi из vh = hdr[4+g], сдвиги по chunk64); lane < 8: `sm_ds_row[lane] = float2(d·sc, dmin·mn)` через `decode_k4_sc_m_u32`.
- **`unpack_q6k_to_smem(u0, u1, odd, lane, sm_w_row, sm_ds_row)`** — Q6_K → SMEM: stitch-цепочка (u0_next/u1_lane0/u1_next/u1_lane20), `q6_sub32_u32(...)`; lane < 16: `sm_ds_row[lane] = d·int8(sc)`.

### MMA-блоки (Tensor Core s8)
- **`mma_q5k_smem_block<M>(ra, rb, grp, rg, t, nblocks, blk_base, q8_qs, q8_ds, acc[4])`** — Q5_K: ra/rb — SMEM-строки двух подблоков; dma/dmb из half2; qha/qhb (hi-биты), qa0/qa1/qb0/qb1 (4-битные данные); `rsh = 2·grp`; lambda `decode_k4_fast(sb, y, z, w, sc, mn)`; lambda `do_sb(sb, a0, b0w, a1, b1w)`: a_op[4] = {a0, b0w, a1, b1w}, x0/x1 из q8_qs (rg < M), `mma_m16n8k32_s8(d_int, a_op, x0, x1)`, `acc[j] = fma(sa·xd.x, d_int[j], fma(ma, xd.y, acc[j]))`; два do_sb: sb = 2·grp (low nibbles, ha0_s<<4) и sb = 2·grp+1 (high nibbles, ha0_s<<3).
- **`mma_q6k_smem_block<M, LoadXd>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc[4])`** — Q6_K: d_a/d_b из f16 @ pa+208/pb+208; `lds_u32_u16` для qla0/qla1/qlb0/qlb1 (low 4 бита) и qha0/qha1/qhb0/qhb1 (high 2 бита); lambda `run_sub(sb, wa0, wb0, wa1, wb1)`: dsa/dsb из int8 @ pa+192; два MMA-вызова (a_op = {wa, wb, 0, 0}); `sh_lo = (q == 0) ? 4 : 2`; два run_sub: sb = half·4+q и sb = half·4+q+2.
- **`mma_q5k_smem_block_tiled<MT>(ra, rb, grp, rg, t, m_rem, nblocks, blk_base, q8_qs, q8_ds, acc[MT][4])`** — мульти-тайловая версия (MT подблоков по M; mr = mt·8 + rg; предикат mr < m_rem).
- **`mma_q6k_smem_block_tiled<MT>(pa, pb, half, q, rg, t, m_rem, nblocks, blk_base, q8_qs, q8_ds, acc[MT][4])`** — аналогично для Q6_K.

### Диспетчер и редукция
- **`dispatch_dp4a_format(fmt, err, fn)`** — switch по 17 dp4a-форматам → `fn(integral_constant)`; default → CHECK(false).
- **`mma_cpasync_reduce_row<M, Warps>(red[Warps][M][17], acc[4], tid, warp, rg, t, r0, rows)`** — `__syncthreads`; запись acc в `red[warp][m0][rg/rg+8]`; `__syncthreads`; pm = tid>>4, pr = tid&15; сумма по Warps для pm < M && r0+pr < rows.

## src/kernels/dense/s8tc_repack.cu (875 строк)

Репак GGUF-блоков в s8tc_16x32-тайлы + де-квант в BF16/FP8/INT8. `seppia::kernels::dense` (anon namespace, публичные `repack_to_s8tc`, `pack_dense_to_q4_0_s8tc_chunked`, `detail::s8tc_dequant_*`).

### Device-хелперы
- **`load_raw_row_32<Fmt>(row_ptr, blk, gth, a_lo, a_hi, dw, dm)`** — загрузка сырых 32-весовых подблоков по форматам: q4_0 (d + w4 nibbles), q5_0 (d + qh-биты + w4, сборка 5-битных значений), q8_0 (d + два int32), q3_k (kbx = blk>>3, sub8 = blk&7; d_all·q3_k_scale_at; hm-биты → hi0/hi1; a = (q>>shift)&0x03030303 | hi), q4_k (d/dmin + decode_k4_scale_min; half32-сдвиг), q5_k (аналогично q4_k + ubit-сборка hi-бита), q6_k (d @ +208; int8-скейлы @ +192; low4 | hi2<<4), iq4_nl (d + w4), iq4_xs (d + scales_l/h; ls = 4-бит | 2-бит<<4; dw = d·(ls−32)).
- **`decode_s8tc_4<Fmt>(word, dw, dm, hi_q6, f[4])`** — декод 4 байт-весов: q6_k/q3_k → (hi_q6 ? dm : dw)·int8(b); q4_k/q5_k → fma(dw, b, −dm); иначе dw·int8(b).

### Ядра
- **`repack_s8tc_kernel<Fmt>(src_raw, dst_tiles, rows, cols, row_bytes)`** — `__launch_bounds__(128)`; 4 варпа на блок (wid = blockIdx·4 + warp); wid < n_tiles·n_blks; tile_idx = wid/n_blks; blk = wid% n_blks; lane: gid = lane>>2, gth = lane&3; r0 = tile·16+gid, r1 = r0+8. Special-case iq3_xxs/iq3_s: `qdec::load_iq3_xxs_s8tc_elem`/`load_iq3_s_s8tc_elem` → ql/signs (+qh для iq3_s), d от gth==0. Общий путь: `load_raw_row_32` ×2 строки; затем упаковка по формату: q4_0/q5_0/iq4_nl/iq4_xs → ql = uint2((a0&0x0F0F0F0F)|(a2<<4), (a1&..)|(a3<<4)); q5_0/q3_k/q5_k → дополнительно qh (16-битная упаковка hi-битов); q8_0 → q = uint4(a0..a3); q3_k/q6_k/q4_k → sc/dm = f32x2_to_f16x2_clamped(dw, dm); padding-строки: q3_k → 0x04040404, q6_k → 0x20202020; d — f32_to_f16_sat (q4_0/q5_0/q8_0/iq4_nl) или f32 (iq4_xs).
- **`dequant_s8tc_bf16_kernel<Fmt>(w_tiles, dst_bf16, rows, cols)`** — `unpack_s8tc_tile` → `store4`-лямбда: декод 4 значений → `__floats2bfloat162_rn` ×2 → uint2-запись в dst_bf16 + r·cols + k_off; вызовы: store4(r0, k0, a0, dw0, dm0, false), store4(r0, k0+16, a2, ..., true), store4(r1, ...), store4(r1, k0+16, a3, ..., true).
- **`reduce_fp8_amax_range<Fmt>(tp, blk_begin, blk_end, wid, lane, gid, gth, sm_amax[4][16], amax0, amax1)`** — обход блоков с шагом 4: unpack → decode ×4 (a0/a2 hi_q6=false/true; a1/a3) → local amax; shuffle-xor 1, 2; sm_amax[wid][gid]; syncthreads; amax0/1 = max по 4 варпам.
- **`write_8bit_range<Fmt, k_to_int8>(tp, dst_q, rows, cols, blk_begin, blk_end, ...)`** — pack4-лямбда: k_to_int8 → `f32x4_to_i8x4`; иначе `fp8x::f32x4_to_e4m3x4(f·inv)`; обход блоков шагом 4, decode + запись uint32 в dst_q + r·cols + k0 (+16).
- **`dequant_s8tc_8bit_kernel<Fmt, k_to_int8>(w_tiles, dst_q, out_scales, rows, cols)`** — 1 блок = 1 тайл строк; k_qmax = 127 (int8) / 448 (fp8); reduce_fp8_amax_range; quant_scale_pair → s/inv; out_scales[r] = s (wid==0 && gth==0); write_8bit_range.
- **`dequant_s8tc_8bit_amax_kernel<Fmt, k_to_int8>(w_tiles, out_scales, rows, cols, blks_per_part)`** — сетка (n_tiles, splits); частичный amax по диапазону блоков; `atomicMax(out_scales + r, float_as_uint(sf))` где sf = m/k_qmax (valid_quant_amax).
- **`dequant_s8tc_8bit_write_kernel<Fmt, k_to_int8>(w_tiles, dst_q, scales, rows, cols, blks_per_part)`** — второй проход: inv = valid ? 1/s : 0; write_8bit_range.
- **`dequant_s8tc_8bit_q8_0_kernel<k_to_int8>(...)`** — special-case q8_0: amax по d-полям тайлов (worker = wid·4+gth, шаг 16); amax = max_d·127; quant_scale_pair; write_8bit_range<q8_0>.

### Хост
- `device_sms()` — thread_local-кэш cudaDevAttrMultiProcessorCount (dev < 16).
- **`launch_s8tc_dequant_8bit_rows<k_to_int8>(w, out_q, out_scales, err_desc, err_fmt, stream)`** — проверка s8tc_16x32 + row_map == null; target_ctas = 2·sms; k_splits: если n_tiles < target && n_blks ≥ 8 → clamp(ceil(target/n_tiles), 1, min(n_blks/4, 32)); q8_0 → одноядроный путь (grid = n_tiles × active_splits); k_splits == 1 → `dequant_s8tc_8bit_kernel`; иначе memsetAsync(out_scales) + amax-ядро + write-ядро (grid = n_tiles × splits).
- **`repack_to_s8tc(src_raw, fmt, rows, cols, dst_tiles, stream)`** — проверки (non-null, s8tc_matrix_bytes > 0); grid = ceil(n_tiles·n_blks/4); row_bytes по формату (cols/32 или cols/256 × sizeof(Block*)); `repack_s8tc_kernel`.
- **`pack_dense_to_q4_0_s8tc_chunked(src, dst_s8tc, stream, chunk_rows)`** — chunk_rows ≥ 16, % 16 == 0; scratch = q4_0_s8tc_chunk_scratch_bytes; цикл по чанкам: slice_rows → pack_dense_to_q4_0 → repack_to_s8tc в dst + s8tc_matrix_bytes(r0, cols); sync_setup + drain_guard.disarm.
- **`detail::s8tc_dequant_rows(w, out_bf16, stream)`** — `dequant_s8tc_bf16_kernel`.
- **`detail::s8tc_dequant_fp8_rows(w, out_fp8, out_scales, stream)`** — `launch_s8tc_dequant_8bit_rows<false>`.
- **`detail::s8tc_dequant_int8_rows(w, out_i8, out_scales, stream)`** — `launch_s8tc_dequant_8bit_rows<true>`.

## src/kernels/dense/gemv.cu (906 строк)

Ядра native-MMA GEMV (bf16/int8) + диспетчеризация gemv-пути. `seppia::kernels::dense`.

### Внутреннее
- `enum class NativeMmaOp { silu, swiglu, gemv }`.
- `sum_tile_partials_cg(base, count, stride = 128)` — суммирование split-K частичных через `__ldcg` (4-аккумуляторный цикл).

### Ядро `gemv_native_mma_wide_kernel<Fmt, Evict, Op, MBlocks, Warps>`
`__launch_bounds__(Warps·32, occupancy)`; static_assert: Fmt ∈ {bf16, int8}; Op ∈ {gemv, silu}; MBlocks ∈ 2..4; Warps ∈ {2, 4, 8}. Широкий путь (m > k_max_decode_m):
- k_cpl = 16 (int8) / 8 (bf16); k_span = 4·k_cpl; k_unit = Warps·k_span; SMEM `cs[Warps][8][17]` + `s_last`;
- сетка: bx — тайл 16 строк, blockIdx.y — split_k; u_beg/u_end — диапазон K-юнитов;
- ra = r0+g, rb = r0+g+8 (la/lb-предикаты); row_map → wra/wrb (только Op == silu);
- warp_c0 = (u_beg·Warps + warp·n_steps)·k_span + t·k_cpl; wa_base/wb_base — указатели весов;
- xp_base[MBlocks] — активации (lx-предикат по active_m);
- **BF16-цикл**: step_bf16-лямбда (af0 = {a0.x, b0.x, a0.y, a0.y?} — интерливы a/b-строк; 2×mma_m16n8k16_bf16 на MBlocks); unroll-2 загрузка (4×ld_stream_256b_pred) + однократный pdl_wait_fenced;
- **INT8-цикл**: lo/hi = i8_sm_lo/hi_to_bf16x2; af0..af3 из a0.x..w; 4 MMA-шага на шаг (x0/x1 = load_x_u4);
- epilogue: split_k == 1 → mma_store_tile_smem + sum_warps + store_out (gemv: out_bf16[gm·rows+row] = f32_to_bf16_bits(tot·scale); silu: round_bf16·pre_scale → silu_f32 или sigmoid tail); split_k > 1 → __stcg частичных в split_partial (tile_base = bx·split_k·MBlocks·128), splitk_arrive_last_u32, последний CTA: sum_tile_partials_cg + store_out; pdl_trigger.

### Пик-функции split-K
- **`pick_bf16_split_k(rows, cols, m_blocks, sms, warps)`** — k_unit = warps·32; cols % k_unit == 0; total_units ≥ 2; row_tiles ≤ k_q8_done_max_tiles; per_sk = row_tiles·m_blocks·128 ≤ k_q8_partial_floats; cap_sk = min(8, partial/per_sk); max_sk = min(total_units/2, cap_sk); split_k — степень двойки пока row_tiles·split_k·2 ≤ sms (или 128).
- **`pick_native_wide_split_k(rows, cols, m_blocks, fmt, sms, warps)`** — bf16 → pick_bf16_split_k; иначе k_unit = warps·64; total_units > 1; cap_sk = min(16, ...); max_sk = min(total_units, cap_sk); цикл пока row_tiles·split_k < target.
- **`pick_bf16_fused_split_k(rows, cols, sms)`** — k_unit = 4·32 = 128; per_sk = row_tiles·128; cap_sk = min(8, ...); max_sk = min(total_units/2, cap_sk).

### Лончеры wide
- **`launch_native_mma_wide_impl<Op, MBlocks, Warps>`** — scratch = split_k > 1 ? bind_q8_workspace_dev : {}; grid = (rows+15)/16 × split_k; dispatch_native_mma; исключения: bf16+Warps==2 и int8+Warps==8 → return; launch_dense(gemv_native_mma_wide_kernel, ..., zero_opaque = 0).
- **`dispatch_native_mma_wide<Op>`** — m_blocks = max(2, (m+7)/8); bf16: split_k = 1, warps = (cols == 8192 || 10240) ? 8 : 4; иначе sk4 = pick_native_wide_split_k(..., 4), sk2 = (row_tiles·sk4 < target) ? pick(..., 2) : 1; use_w2 = (sk4 < 4 && sk2 > sk4 && sk2 > 1); dispatch_warps по integral_constant m_blocks ∈ {2, 3, 4}.

### Ядро `gemv_native_mma_fused_kernel<Fmt, Evict, Op, Warps>` (Warps ∈ {2, 4})
Объединённый GEMV/SiLU/SwiGLU для m ≤ k_max_decode_m:
- mat = (Op == swiglu) ? blockIdx.z : 0; w = (swiglu && mat) ? w1 : w0;
- K-цикл: unroll-2 + `mma_load_x_step<Fmt>` (одиночная загрузка x с lx-предикатом);
- epilogue: local_sum из cs ( Warps-сумма); arrivals = split_k·k_mats (k_mats = 2 для swiglu); split_k > 1 → частичные в split_partial (layout: (mat·split_k + sk)·128 + slot), arrive_last, последний CTA: tot0/tot1 = sum_tile_partials_cg;
- выход: gemv → store_dense_bf16(out, epi) или tail_out = round_bf16(v); silu → silu_f32(scaled) / sigmoid tail (tail_scale/(1+exp(−scaled))); swiglu → out = silu_f32(gv)·uv.

### Диспетчер `run_gemv(x_bf16, m, k, w, out_f32, out_bf16, facts, paths, stream, epi, q8_ws)`
1. проверки: непустые x/out; validate_weight(w, k, true); exl3 → CHECK(false) (вызывать exl3_gemv);
2. **s8tc_16x32**: row_map == null, m ∈ 1..k_max_max_m; prepare_q8_1 (slot 0); use_pdl/use_l2; m > 16 + epi ≠ none + out_bf16 → `s8tc_tiled_gemm_q8`; иначе `s8tc_gemv_q8`;
3. **fp8 row_major** → `fp8_a16_bf16` / `fp8_a16_f32` (add_bias = true, bias = 0);
4. **не-native** → `launch_dp4a_or_tile_gemv`;
5. **native, не-specialized k** (is_specialized_native_k: cols ∈ {256, 512, 2048, 2304, 3072, 4096, 6144, 6912, 8192, 9216, 10240}), m ∈ 1..8, row_major, k ≥ 256, k % 256 == 0: bf16 → sk4 = pick_bf16_fused_split_k → launch_native_mma_gemv_splitk<4>; иначе sk4 = pick_native_mma_split_k(..., 4), sk2 = (row_tiles·sk4 < target) ? pick(..., 2) : 0; sk2 > sk4 > 1 → <2>, иначе <4>;
6. **native, m ∈ 2..8, k ≠ 3072, не bf16, row_tiles < target**: sk4/sk2 → launch_native_mma_gemv_splitk<2/4>;
7. fallback → `launch_native_gemv`.

### detail-реализации
- `validate_weight(w, expected_k, allow_row_map)` → weights::validate_dense;
- **`launch_native_mma_silu(w, x_bf16, m, out_bf16, tail_out, spec, sms, use_pdl, use_l2, stream, q8_ws)`** — m > k_max_decode_m → dispatch_native_mma_wide<silu>; иначе split_k = bf16 ? pick_bf16_fused_split_k : pick_native_mma_split_k; grid = (rows+15)/16 × split_k; gemv_native_mma_fused_kernel<silu> (128 threads);
- **`launch_native_mma_swiglu(w_gate, w_up, x_bf16, m, out_bf16, sms, use_pdl, use_l2, stream, q8_ws)`** — split_k = pick_native_mma_split_k(rows, cols, 2, fmt, sms); grid z = 2; fused kernel<swiglu> с w0/w1.

### Публичные функции
- **`supports_gemv(w, rows)`** — exl3 → exl3_supports_gemv; mxfp8/mxfp8_block32/nvfp4/fp8_block → false; rows ≤ 0 || > k_max_decode_m → false; не-native: layout != s8tc || row_map == null; native: row_major + zeros == null + group_elems == 0 + rows > 0 + cols ≥ 256 + cols % 256 == 0 + (bf16 || data == null || scales != null) + (data == null || 16-байт alignment);
- **`supports_native_wide_gemv(w, rows)`** — max_m = bf16 ? k_native_wide_bf16_max_m : k_max_batch_decode_m; rows ∈ (k_max_decode_m, max_m]; bf16/int8; row_major; row_map/zeros/group_elems пусты; cols % 256 == 0; те же условия data/scales;
- `gemv(x, m, k, w, out, facts, paths, stream, q8_ws)` → run_gemv (out_f32);
- `gemv_bf16(..., epi, q8_ws)` → run_gemv (out_bf16);
- **`gemv_bf16_wide(x, m, cols, w, out_bf16, facts, paths, stream, q8_ws)`** — проверки (supports_native_wide_gemv); чанки по k_max_batch_decode_m; dispatch_native_mma_wide<gemv>;
- **`gemv_bf16_prepared(x, m, cols, w, out_bf16, facts, paths, stream, q8_slot, q8_ws)`** — !can_prepare_q8_1 || cols != cols → gemv_bf16; иначе slot_of(bind_q8_workspace_dev, q8_slot); s8tc → s8tc_gemv_q8; иначе launch_dp4a_gemv_prepared;
- **`gemv_bf16_prepared(x, m, cols, w, out_bf16, q8 (Q8Scratch), facts, paths, stream, q8_ws)`** — вторая перегрузка с готовым Q8Scratch (qs/ds от вызывающего); Q8ScratchDev{qs, ds, null, null}; тот же routing.

## src/kernels/dense/gemv_gated_mix.cu (918 строк)

Fused gated-mix ядра: gate-dot (4 группы × 256 колонок) + sigmoid + mixture с xn. `seppia::kernels::dense`.

### Device-хелперы
- **`gated_mix_tile_epilogue<M>(bx, g, groups, group_dim, tid, gate_dot, xn, split_partial, split_done, out_bf16, tap_out, tap_row_elems, tap_col_offset, q8_qs_out, q8_ds_out, sm_is_last)`** — pm = tid>>5, pr = tid&31, d = bx·32+pr; g_bf = round_bf16(gate_dot); sig = sigmoid; xs_partial = float2(x_val, sig) в split_partial[((bx·groups+g)·M+pm)·32+pr]; syncthreads; splitk_arrive_last_u32(split_done, bx, groups); последний CTA: acc = Σ_k xs.x·xs.y; bf = f32_to_bf16_bits(acc/groups); out_bf16[pm·group_dim+d]; tap_out; emit_q8_blk_warp32.
- **`gated_mix_pair_emit_q8<M, Parts, Warps>(bx, tid, warp, lane, group_dim, out_bf16, split_done, q8_qs_out, q8_ds_out, sm_is_last)`** — k_shift = (Parts == 2) ? 1 : 2; tile32 = bx >> k_shift; arrive_last(tile32, Parts); последний: по m (шаг Warps): ld_cg_u16(out_bf16 + m·group_dim + r32 + lane); emit_q8_blk_warp32(blk = m·(group_dim>>5) + tile32).

### Ядра
- **`gemv_gated_mix_mma_q6k_32col_kernel<M, Evict>`** — `__launch_bounds__(256, 2)`; k_groups = 4; k_grp32_bytes = 32·sizeof(BlockQ6_K); k_u4_grp32 = ceil((k_grp32_bytes+14)/16); union Smem { q.raw[4][k_u4_grp32] + q.off[4]; acc[4][M][33] }; wid_g = warp>>1, wid_h = warp&1; cp_async16_slice загрузка 32 Q6_K-блоков группы (оффсеты в sm.q.off); MMA-цикл: half × q × run_sub (mma_m16n8k32_s8 + int8-скейлы из pa+192); epilogue: sm.acc[wid_g][m][lr] = xn·sigmoid(round_bf16(acc)); warp < M: mix = Σ sm.acc[0..3]·0.25 → out_bf16 + tap + emit_q8.
- **`gemv_gated_mix_mma_q8_16col_kernel<M, Evict>`** — `__launch_bounds__(128, 6)`; sm_w[2][16][68] (stride 68: 4 mod 32, 16B — cp.async.16 + conflict-free MMA), sm_d[2][16][8], sm_red[2][4][M][17]; issue_stage: cp_async16 весов (16 строк × 16 u32) + скейлов (tid < 16); двойная буферизация (cp_async_wait<1>/<0>); на группу g: 2 ws-итерации (sb = warp·2+ws): a_op из sm_w, mma_m16n8k32_s8, acc += d_a/d_b·xd; sm_red; mix += xn·sigmoid(round_bf16(Σ sm_red)); финал: out_bf16[pm·group_dim+d] = bf16(mix·0.25); tap; gated_mix_pair_emit_q8<M, 2, 4>.
- **`gemv_gated_mix_q8_dp4a_16col_kernel<M, Evict>`** — `__launch_bounds__(256, 4)`; hw = lane>>4, sub = lane&15, sb = sub>>1, half = sub&1; d = bx·16 + warp·2 + hw; xq[M]/xd[M] из q8_qs/q8_ds; qw[4] = ld_stream (uint4) + dp_raw (sub < 4); на g: dw через shuffle (hw<<4 | sb>>1); dp4a ×4 (qw.x..w × xq.x..w); v += (dw·xd)·dp; shuffle-xor 8/4/2/1; sub == 0: sig; mix[m] = fma(xn, sig, mix); финал: out_bf16 (sub == 0); gated_mix_pair_emit_q8<M, 2, 8>.
- **`gemv_gated_mix_q6k_dp4a_8col_kernel<M, Evict>`** — `__launch_bounds__(256, 4)`; d = bx·8 + warp; half128 = lane>>4, odd_quad = (lane>>3)&1, g_idx = lane&7, is = g_idx>>2; sc_lo_idx = half128·8 + is + 2·odd_quad; xq_lo/hi[M], xd_lo/hi[M]; load_q6k_raw_warp ×4 групп; stitch (u0_next/u1_lane0/u1_next/u1_lane20); q_lo/q_hi = q6_sub32_u32(...); ds_lo/hi из int8-скейлов; dp4a; warp_reduce_sum; lane == 0: sig; mix; финал: out_bf16; gated_mix_pair_emit_q8<M, 4, 8>.
- **`gemv_gated_mix_dp4a_kernel<Fmt, M, Evict>`** — `__launch_bounds__(256, 2)`; g = blockIdx.y; r0 = g·group_dim + bx·32; 4 итерации (rl = warp + i·8): dp4a_row_accum<Fmt, M, 1, Evict>; warp_reduce_sum → sm_red[rl][m]; epilogue: gate_dot = sm_red[pr][pm] (pm < M); gated_mix_tile_epilogue<M>.
- **`gemv_gated_mix_native_kernel<Fmt, M, Evict>`** — `__launch_bounds__(128, 8)`; c = tid>>5 (группа), d = blockIdx.x; k_cols = 256; bf16: ld_stream_256b (uint4) + accum_native_u4_m; int8: ld_stream_u2_256b (uint2) + accum_native_u2_m; sc = native_row_scale; warp_reduce_sum → sm_gate[c][m] = sigmoid(round_bf16(v·sc)); syncthreads; pdl_launch_dependents; tid < M: mix = Σ_g pdl_ldg_dep_bf16(xn)·sm_gate[g][tid]; out = bf16(mix·0.25); tap.
- **`gemv_gated_mix_native_mma_kernel<Fmt, Evict>`** — `__launch_bounds__(64, 8)`; k_warps = 2; k_ks = 128; k_cpl = 16/8; k_span = 4·k_cpl; k_nj = k_ks/k_span; k_u = 2; sm[2][8][17]; d0 = blockIdx.x·4; m_off = blockIdx.y·8; loc_m = min(8, active_m − m_off); grp_a = g>>2, grp_b = grp_a+2; mma_k_loop (два варианта: полный тайл / с pred); mma_store_tile_smem; syncthreads; tid < 32: pm = tid>>2, pd = tid&3; mix = Σ_grp (sm[0]+sm[1])·scale → sigmoid → fma(xn); out_bf16[gm·group_dim+d]; tap; pdl_trigger.

### Диспетчеры
- **`launch_gated_mix_evict<M, Evict>(w, q8_in, q8_out, xn, out_bf16, spec, stream)`** — grid (group_dim>>5, groups) / grid16 / grid8; q8_split_aligned = q8_0 + scales + 16B-выравнивание data/scales; spec.groups == 4 && cols == 256: M ≥ 2 → q6_k (16B align) → mma_q6k_32col (carveout 100); q8_split_aligned → mma_q8_16col; M == 1 → q6_k → q6k_dp4a_8col; q8_split_aligned → q8_dp4a_16col; иначе generic dp4a-путь (q6_k или q8_0 через integral_constant).
- **`launch_gated_mix<M>(w, q8_in, q8_out, xn, out_bf16, spec, use_l2, stream)`** — l2::dispatch_evict → launch_gated_mix_evict.

### Публичные функции
- **`can_gemv_gated_mix(w, m, groups, group_dim)`** — native: m ∈ 1..k_max_batch_decode_m + native_fused_weight_ok(false) + cols == 256 + groups == 4 + groups·group_dim == rows; иначе: can_prepare_q8_1 + row_map == null + (s8tc_16x32 + groups == 4 + s8tc_supports_format | q6_k | q8_0) + group_dim % 32 == 0 + groups·group_dim == rows + (group_dim>>5) ≤ k_q8_max_blocks/done_max_tiles + rows·8·sizeof(float2) ≤ k_q8_partial_floats·sizeof(float).
- **`gemv_gated_mix(x_bf16, xn_bf16, m, cols, w, spec, x_q8_ready, out_bf16, facts, paths, stream, q8_ws)`**:
  1. проверки (xn/out не null; w.cols == cols; can_gemv_gated_mix); validate_weight(w, cols, false);
  2. fp8 row_major → `fp8_a16_gated_mix`;
  3. native: x_bf16 != null + !emit_q8; m ≤ 2 → dispatch_native_m12 → gemv_gated_mix_native_kernel (grid = group_dim, 128); иначе grid ((group_dim+3)/4, (m+7)/8) → dispatch_native_mma → gemv_gated_mix_native_mma_kernel (64);
  4. !emit_q8 || q8_in_slot != q8_out_slot (алиасинг-проверка); !x_q8_ready → prepare_q8_1 (slot = spec.q8_in_slot);
  5. s8tc_16x32 + groups == 4 → `s8tc_gated_mix_q8`;
  6. иначе dispatch_m → launch_gated_mix<M>.

## src/kernels/dense/exl3_dense.cu (964 строки)

EXL3-формат (Hadamard-rotated trellis): GEMV/top-K + реконструкция + транскодинг. `seppia::kernels::dense`.

### Константы и структуры
- `k_dense_max_m_pass = 16`; `k_dense_max_partial_floats = 2 Mi`; `k_dense_max_counters = 2048`; `k_prefill_stage_default_bytes = 16 MiB`; `k_max_cuda_devices = 16`; `k_default_measure_sms = 256`.
- **`DenseScratch`** — `{xh (__half*), z (float*), counters (int*)}`.
- **`DenseScratchLayout`** — `{xh_bytes, z_bytes, cnt_bytes, total_bytes, wk = 4, sk = 1}`.
- `dense_strides(w, tw, stride_k, stride_nb)` — strips: stride_k = 8·tw, stride_nb = kt·stride_k; иначе stride_k = nt·tw, stride_nb = 8·tw (kt = cols>>4, nt = rows>>4).

### Ядра
- **`exl3_repack_strips_kernel<K>(src, dst, kt, nb)`** — `__launch_bounds__(256)`; перестановка strip-тайлов: k_u4_per_tile = tile_words<K>/4; k_u4_per_step = 8·k_u4_per_tile; dst_idx = (b·kt + k)·k_u4_per_step + in_step.
- **`exl3_repack_strips_batched_kernel<K>`** — то же + blockIdx.y = матрица (base = blockIdx.y·mat_u4).
- **`exl3_rot_in_bf16_kernel(x, suh, xh, kdim, counters, num_counters)`** — `__launch_bounds__(128)`; blk = blockIdx.x·4 + warp; сброс counters (blk 0,0); k = blk·128 + 4·lane; load_bf16x4(x) · load_f16x4(suh); fwht128(v, lane); × k_had_scale; store_f16x4(xh).
- **`warp_topk_128_store(v[4], lane, phys_col0, valid_vocab, top_k, out_vals, out_ids)`** — intra-warp top-K без syncthreads: alive-маска (base_id + j < valid_vocab); top_k итераций: локальный лучший (topk_better) → warp_argmax_id; lane == r сохраняет; удаление выбранного из alive; lane < top_k: запись.
- **`exl3_dense_linear_kernel<K, WK, OutKind, MaxM8>(DenseLinearArgs)`** — `__launch_bounds__(WK·32, 2)`; extern SMEM red[] + sm_last; nb = bid % nb_total; split = bid / nb_total; phys_nb = strip_map ? strip_map[nb] : nb; per_warp = (k>>4)/(sk·WK); kt0 = split·(per_warp·WK) + warp·per_warp; acc[8][2][4]; x0/x1 (r0 = g < m ? g : m−1; MaxM8 → u1/u3 = 0); цикл per_warp: u[0..3] = __ldg(x0/x1); 8× ldg_decode_mcg + mma_m16n8k16_f16 (acc[j][0]/[1]); reduce_half<hi>: запись float2 в red (warp·rh + g)·128 + col; syncthreads; sk == 1 → редукция по WK варпам + finish_had_out + вывод (OutKind: 0 = f32, 1 = bf16, 2 = stage top-K через warp_topk_128_store); sk > 1 → запись partial в z; threadfence; atomicAdd(counters + nb) == sk−1 → последний: __ldcg-сумма по sk + finish_had_out + вывод + сброс counter.
- **`had_smem_idx(r, c)`** — биъективный swizzle: r·128 + (c ^ ((r & 31) << 2)) (128×128 FP32 = 64 KiB SMEM).
- **`exl3_reconstruct_had_kernel<K, OutKind>(trellis, stride_k, stride_nb, suh, svh, nb_base, kdim, out)`** — `__launch_bounds__(256, 1)`; extern SMEM 64 KiB; nb = nb_base + blockIdx.x; kb = blockIdx.y; kt = kb·8 + warp; 8× ldg_decode_mcg → half2→float2 → запись в SMEM (swizzle); load_f16x4(svh + nb·128 + 4·lane) × k_had_scale; по r (шаг 8): float4 из SMEM → fwht128 → × sv → запись; load_f16x4(suh + kb·128 + 4·lane) × k_had_scale; по c (шаг 8): 4 скаляра SMEM → fwht128 → × su → store_f32x4/store_bf16x4 в out[(nb_rel·128 + c)·kdim + kb·128 + 4·lane].
- **`exl3_quant_to_split_q8_0_kernel<SrcIsBf16>(src, num_blocks, dst_qs, dst_ds, bad_cnt)`** — `__launch_bounds__(256)`; blk = blockIdx.x·8 + warp; elem = blk·32 + lane; non-finite → atomicAdd(bad_cnt) + x = 0; amax (shfl-xor 16..1); d_raw = amax/127 → f16 sat; inv_d; q = clamp(round(x·inv_d), ±127); dst_qs[elem] = q; lane == 0 → dst_ds[blk] = dh-биты.

### Хост-функции
- `init_reconstruct_had_smem<K, OutKind>()` — cudaFuncSetAttribute MaxDynamicSharedMemorySize = 64 KiB.
- `launch_reconstruct_had<K, OutKind>(w, n0, n_rows, out, stream)` — std::call_once на устройство (array<once_flag, 16>); grid = (n_rows>>7, cols>>7); 256 потоков, 64 KiB SMEM.
- **`pick_dense_launch(m, n, k, sms, wk, sk)`** — nb = n>>7; kt = k>>4; target_ctas = 2·sms; nb ≥ target || nb > k_dense_max_counters → wk = (kt ≥ 4 && kt%4==0) ? 4 : 2, sk = 1; иначе wk = (kt ≥ 32 && kt%4==0 && nb·(kt/4) ≥ target/2) ? 4 : 2; sk: степень-два делитель kt/wk с условиями per_warp ≥ 2 и z ≤ k_dense_max_partial_floats; останов при nb·sk ≥ target.
- `launch_linear_pass<K, OutKind>(a, wk, stream)` — rh = min(m, 8); smem = wk·rh·128·4; grid = (n>>7)·sk; MaxM8 = (m ≤ 8); WK ∈ {2, 4} → 64/128 потоков.
- `dispatch_exl3_bits(bits, fn)` — 2/3/4/6/8 → integral_constant; иначе CHECK(false).
- `validate_exl3_dense(w, tag)` — exl3; data/scales/zeros != null; row_map == null; rows/cols > 0, % 128 == 0; is_supported_bits(exl3_bits); codebook == mcg; strip_map → map_strips ∈ (0, rows>>7].
- **`plan_dense_scratch(rm, eff_rows, cols, sms)`** — pick_dense_launch; xh_bytes = align(rm·cols·2, 256); sk > 1 → z_bytes = align(sk·rm·eff_rows·4, 256), cnt_bytes = align((eff_rows>>7)·4, 256); total.
- `bind_dense_scratch(ws, ws_bytes, l, tag)` — проверка; xh = base; z/counters при sk > 1.
- `resolve_eff_rows(w, valid_vocab)` — valid_vocab > 0 → exl3_gemv_topk_blocks·128; strip_map → map_strips·128; иначе rows.

### Публичные API
- **`exl3_supports_gemv(w, rows)`** — exl3; rows ∈ 1..16; row_map == null; rows/cols % 128 == 0; is_supported_bits; strip_map валиден; codebook == mcg.
- **`exl3_supports_gemv_topk(w, m, top_k)`** — top_k ∈ 1..k_gemv_topk_max_k + supports_gemv.
- **`exl3_gemv_scratch_bytes(m, w, sms, valid_vocab)`** — max(plan(rm_full), plan(rm_tail)); rm_full = min(m, 16); rm_tail = остаток.
- **`exl3_dequant_fp8_stage_bytes(w)`** — max(128·row_bytes, min(rows·row_bytes, 16 MiB)).
- **`exl3_repack_strips(src, dst, rows, cols, bits, stream)`** — проверки; grid = ceil(total/256).
- **`exl3_repack_strips_batched(src, dst, count, rows, cols, bits, stream)`** — count == 1 → одиночный; grid = (ceil(mat_u4/256), count); count ≤ 65535.
- **`exl3_gemv(x_bf16, m, w, out_f32, out_bf16, ws, ws_bytes, sms, stream, bias_f16)`** — validate; ровно один out; eff_rows = strip_map ? map_strips·128 : rows; rot_gx = ceil((cols>>7)/4); чанки по 16 строк: plan + bind; exl3_rot_in_bf16_kernel (grid (rot_gx, rm), 128); DenseLinearArgs (y = out + r0·eff_rows); dispatch bits → launch_linear_pass<OutKind 0/1>.
- **`exl3_gemv_topk(x_bf16, m, w, valid_vocab, top_k, stage_vals, stage_ids, ws, ws_bytes, sms, stream, bias_f16)`** — n_blocks = exl3_gemv_topk_blocks; eff_rows = n_blocks·128; row_stage_stride = n_blocks·top_k; чанки по 16; OutKind = 2 (stage-запись top-K).
- **`exl3_dequant_rows_bf16(w, out_bf16, stream)`** / **`exl3_dequant_rows_f32`** — strip_map запрещён; launch_reconstruct_had<1/0>.
- **`exl3_dequant_8bit_rows<k_to_int8>(w, out_q, out_scales, stage_bf16, stage_bytes, stream)`** — chunk_rows = clamp((stage_bytes/row_bytes) & ~127, 128, rows); чанки: reconstruct → stage_bf16; quantize_act_int8 / quantize_fp8_rows.
- **`exl3_dequant_fp8_rows`** / **`exl3_dequant_int8_rows`** — обёртки.
- **`exl3_quant_f32_to_split_q8_0(src_f32, rows, cols, dst_qs, dst_ds, bad_cnt_dev, stream)`** / **`exl3_quant_bf16_to_split_q8_0`** — cols % 32 == 0; grid = ceil(num_blocks/8).
- **`exl3_transcode_dense_chunked(src_exl3, dst_qs, dst_ds, f32_stage, f32_stage_bytes, bad_cnt_dev, stream)`** — chunk_rows по f32-стадии; чанки: reconstruct (f32) → exl3_quant_f32_to_split_q8_0.

## src/kernels/dense/gemv_native.cu (969 строк)

Native GEMV (bf16/int8): vec/MMA/no-sync ядра + диспетчеры proj/proj_conv/head. `seppia::kernels::dense`.

### Device-хелперы
- `unpack_vec_weights<Fmt, Epc>(wv, wf[Epc])` — int8 → unpack_i8_sm_x16; bf16 → unpack_bf16x8.
- `dot_vec_weights<Epc>(wf, xm, acc)` — Epc == 16: два load_x_u4 + unpack_bf16x8 ×2 + 16 FMA; иначе 8 FMA.
- **`vec_k_accum<Fmt, K, M, Lanes, k_ch, k_batch, Evict>(wr, x, col_base, wpol, zero_opaque, acc[M], do_pdl)`** — K-цикл: load_w(s) = ld_stream_256b (16B на lane); accum_one: unpack + dot по M строкам; batch_step: k_batch загрузок → pdl_wait (base == 0) → accum; режимы: k_batch == k_ch (один шаг); M == 1 → ring-буфер (prefetch s + k_batch); иначе — поbatchно.
- **`gemv_vec_row<Fmt, K, M, Lanes, k_ch, k_batch, Epi, Gather, Evict>(w, scales, zero_opaque, epi, row_map, row, gl, wpol, do_pdl)`** — in = epi.input_of(row) (< 0 → false); x = epi.x_of(in); wrow = Gather ? row_map[row] : row; vec_k_accum; scale = native_row_scale; v[m] = group_reduce_sum<Lanes>(acc)·scale; k_scatter → epi.store1(row, m, v) при gl == 0; иначе epi.store(row, v, gl, lane_group_mask).
- **`mma_run_rows<Fmt, K, M, NJ, U, Epi, Evict>(c[4], w, rows, r0, ia, ib, wra, wrb, c0, c0_bytes, g, lx, wpol, zero_opaque, epi)`** — uniform_valid = (k_inputs == 1) ? (r0+16 ≤ rows) : (in0 ≥ 0 && all_sync(ia == in0 && ib == in0)); uniform → mma_k_loop<..., false, true>; иначе run_pred по каждому in (any_sync(ia == i || ib == i)).

### Ядра
- **`gemv_vec_kernel<Fmt, K, M, Lanes, Block, Epi, Gather, Evict>`** — `__launch_bounds__(Block, 512/Block)` (CUDA < 13); k_ch = K/(k_epc·Lanes); k_batch_step = 4/3/2; k_split_batch = (не bf16 && K % 512 == 0 && k_ch > 4) || k_ch > 9; k_batch = (M == 1) ? (split ? step : k_ch) : 1; k_rpc = Block/Lanes; M == 1: grid-stride по строкам (row0 = gid·gridDim.x + blockIdx.x; stride = k_rpc·gridDim.x; pdl_pending до первой успешной gemv_vec_row); иначе: row = blockIdx.x·k_rpc + gid; pdl_trigger.
- **`gemv_mma_nosync_kernel<Fmt, K, M, WarpsPerCta, U, Epi, Gather, Evict>`** — `__launch_bounds__(32·W, 4)`; static_assert Epi::k_scatter; r0 = (blockIdx.x·W + warp)·16; ia/ib = input_of(ra/rb); mma_run_rows; epilogue: epi.store1(ra, m0/m1, c[0/1]·sa), store1(rb, ..., c[2/3]·sb); pdl_trigger.
- **`gemv_mma_kernel<Fmt, K, M, SplitK, U, Epi, Gather, Evict>`** — `__launch_bounds__(32·SplitK, SplitK ≤ 4 ? 4 : 1)`; cs[SplitK][8][17] (stride 17 — bank conflicts); c0 = warp·k_ks + t·k_cpl; mma_run_rows; запись cs; syncthreads; total(r, m) — SumK по SplitK; scatter: k = tid..16·M шаг 32·SplitK → epi.store1(row, m, total·scale); иначе tid < 16: y[M] → epi.store_row; pdl_trigger.
- **`gemv_wo_vec_kernel<Fmt, K, Block, Epi, Evict>`** — «without-rowmap» вариант (K == 3072): k_wpb = Block>>5 варп = строка; k_batch = k_ch ≤ 6 ? k_ch : (k_ch%3 ? 2 : 3); vec_k_accum; warp_reduce_sum · scale; lane == 0 → epi.store_row.
- **`gemv_wo_mma_kernel<Fmt, K, M, SplitK, U, Epi, Evict>`** — без row_map/эпилогов: r0/r1 = b·rows/nb .. (b+1)·rows/nb (распределение строк по gridDim.x); cs[SplitK][8][17]; cnt == 16 → mma_k_loop<false, true>; иначе <true, true> с la/lb-предикатами; epilogue: tid < cnt: y[m] = Σ_k cs[k][m][r]·scale → epi.store_row.
- **`gemv_row_wide_kernel<Fmt, K, M, Block, Epi, Gather, Evict>`** — `__launch_bounds__(Block, Block ≤ 128 ? 8 : (Block ≤ 256 && M ≤ 2 ? 4 : 2))`; static_assert k_inputs == 1, M ∈ 1..4; k_use_u2 = (не bf16 && K == Block·8); k_epc = (bf16 || u2) ? 8 : 16; k_step_elems = Block·k_epc; sm_red[k_warps][M]; u2: ld_stream_u2_256b + accum_native_u2_m; k_steps == 1: ld_stream_256b + accum_native_u4_m; иначе: двойной конвейер (r0/r1 prefetch); warp_reduce_sum → sm_red; scatter: tid < M → tot → store1; иначе tid == 0 → store_row; pdl_trigger.

### Эвристики
- **`prefer_int8_m1_tc(facts, paths, allow_tc_hint)`** — paths.dense_m1 == tensor_core → true; иначе allow_tc_hint + cc ≥ 90 + sms/clock/bw > 0: issue_per_s = 4·sms·clock·1e3 < bytes_per_s = bw·1e9.
- `launch_wo_vec<k_f, K, E, k_evict>(rows, sms, use_pdl, stream, wp, sc, epi)` — Block: (rows % 6 == 0 && (rows/6) % sms == 0) → 192; has_high_tail(rows, 4, sms) → 64; иначе 128.
- `launch_wo_mma<k_f, K, k_m, k_sk, k_u, E, k_evict>(grid_x, ...)` — gemv_wo_mma_kernel, 32·k_sk потоков.
- `launch_row_wide<k_f, K, k_m, Block, E, Gather, k_evict>(rows, ...)` — сетка rows, Block потоков.
- `launch_mma_sk<k_f, K, k_m, k_sk, Uq, E, Gather, k_evict>` — k_span = 32 (bf16) / 64; k_u = k_ks % (k_span·k_u_pref) == 0 ? k_u_pref : (…4 ? 4 : (…2 ? 2 : 1)); сетка (rows+15)/16.
- `launch_vec<k_f, K, k_m, k_t, k_b, E, Gather, k_evict>(rows, ..., grid_override)` — k_rpc = k_b/k_t; nblocks = override или ceil(rows/k_rpc).

### Диспетчер `launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict, k_f>`
1. **k_is_wo** = !Gather && !E::k_scatter && K == 3072: k_m == 1 → launch_wo_vec; k_m ≥ 2: waves = ceil(rows/(16·sms)); grid_x = min(waves·sms, rows); waves == 1 → launch_wo_mma<…, 8, 3>; sms < 112 → <…, 2, k_u>; иначе <…, 4, k_u> (k_u = bf16 ? 3 : 4);
2. **k_vec_small_m** = !bf16 && k_scatter && K == 2304 && Block == 256 && ((k_m == 2) || (k_inputs == 1 && k_m ∈ 2..4)): compact_l2 = (cc < 89) || (l2_bytes ∈ (0, 32 MiB)); large_single = k_inputs == 1 && sms > 0 && rows ≥ sms·16 && (!compact_l2 || k_m ≤ 3); !prefer_int8_m1_tc && (k_m == 2 || large_single): k_inputs > 1 → cc < 89 ? vec<16, 128> : vec<16, 64>; иначе vec<16, 256>;
3. **k_nosync_mma** = k_scatter && k_inputs == 1 && K == 2304 && k_m ≥ 2: k_w = 4; blocks = ceil(rows/64); gemv_mma_nosync_kernel;
4. **run_mma**: !bf16 && ((K == 2048 && SplitK == 4) || (K == 8192 && SplitK == 8)) && blocks_x·SplitK < sms → launch_mma_sk<…, 16, …>; иначе launch_mma_sk<…, SplitK, Uq>;
5. **k_m == 1 && Block > 0**: force_tc = bf16 || dense_m1 == tensor_core; use_tc = int8 ? prefer_int8_m1_tc : force_tc → run_mma; k_t = (bf16 || (k_inputs == 1 && K % 512 == 0)) ? 32 : 16; !bf16 && Block == 256 && k_inputs > 1 → cc < 89 || cc ≥ 100: pick_persistent_grid(rows, 8, sms, 8) + vec<k_t, 128>; иначе pick_persistent_grid(rows, 4, sms, 16) + vec<k_t, 64>; Block == 256 && k_inputs == 1 && k_t == 32 && K ∈ {512, 2048, 4096} && sms > 0 && rows < 24·sms: K == 4096 → row_wide<128>; K == 2048 → rows ≤ 256 ? row_wide<256> : row_wide<128>; K == 512 → row_wide<64>; Block == 256 && k_inputs == 1 && k_t == 32: target_ctas = 2·sms; (rows+7)/8 < target → ((rows+3)/4 < target && rows ≥ 32) ? vec<32, 64> : vec<32, 128>; иначе vec<k_t, Block>;
6. **k_m == 1 && K == 8192 && k_inputs == 1 && !bf16**: rows ∈ 32..512 → row_wide<256>; иначе run_mma;
7. иначе run_mma.

### Диспетчеры
- `dispatch_gemv_m<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m>` — dispatch_evict; CHECK fp8 → «must route through fp8_a16»; int8/bf16 → launch_gemv_native.
- `dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, Gather, AllowInt8TcHint, Make>` — dispatch_m(1..8) → E = Epi<k_m> → dispatch_gemv_m.
- `dispatch_gemv<K, Block, SplitK, Uq, Epi, AllowInt8TcHint, Make>` — dispatch_bool(row_map != null) → dispatch_gemv_impl.

### detail::launch_native_gemv(x_bf16, m, k, w, out_f32, out_bf16, facts, paths, stream, epi)
make → GemvEpi<k_m>{x, w.rows, out_f32, out_bf16, epi}; по k: 256 → <256, 256, 2, 2>; 512 → <256, 256, 2, 4>; 2048 → <256, 256, 4, 4>; 2304 → <256, k_proj_splitk, k_mma_u_q_proj>; 3072 → <32, 16, k_mma_u_q>; 4096 → <256, 16, k_mma_u_q_proj>; 6144 → <0, 16, k_mma_u_q>; 6912 → <0, 12, k_mma_u_q>; 8192 → <0, 8, 4>; 9216 → <0, 16, k_mma_u_q>; 10240 → <0, 8, 4>; иначе CHECK(false). (Block = 0 → только MMA-ветки.)

### Публичные функции
- **`proj(xin_bf16, m, w, segments, nseg, out, facts, paths, stream, q8_ws)`** — validate_weight(w, k_h, true); fp8 row_major → fp8_a16_proj; !native → launch_dp4a_or_tile_proj; иначе dispatch_gemv<k_h, 256, k_proj_splitk, k_mma_u_q_proj, ProjEpi, true> (Gather = true).
- **`proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, facts, paths, stream, q8_ws)`** — w.rows == k_h; validate_weight(w, 3072, false); fp8 → fp8_a16_proj_conv (tree_mask = null); !native → launch_dp4a_or_tile_conv; иначе dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvEpi, false, false>.
- **`proj_conv_tree(..., tree_mask, ...)`** — tree_mask == null || m == 1 → proj_conv; иначе аналогично с ConvTreeEpi (tree_mask передаётся).
- **`head(x_bf16, m, w, out, facts, paths, stream, q8_ws)`** — validate_weight(w, k_h, true); fp8 → fp8_a16_f32 (add_bias = true, bias = 30.0); !native → launch_dp4a_or_tile_head; иначе dispatch_gemv<k_h, 256, k_head_splitk, k_mma_u_q_proj, HeadEpi, false>.

## src/kernels/dense/router.cu (975 строк)

Роутер MoE (128/256 экспертов): logits + top-K + softmax/sigmoid. `seppia::kernels::dense`.

### Константы и режимы
- `k_experts = 128`; `enum class RouterSync : uint8_t { coop_grid, cluster_reduce }`.

### Ядро `router_kernel<Cl, M, Mode, Evict>` (specialized: hidden == k_h, experts == 128, top_k == 8)
- `__launch_bounds__(32·128/Cl, (Cl == 16) ? 2 : 1)`; k_rpc = 128/Cl; k_nt = 32·k_rpc; k_epc = 8; k_ch = k_h/(8·32);
- SMEM: xs[M][k_h] (BF16), logits[128], mbar (sm_90+), part[M][k_rpc];
- row = rank·k_rpc + warp; загрузка wv[k_ch] (ld_stream_256b); pdl_wait_fenced;
- cp_async16 активаций в xs (M·k_h/8 элементов); cp_async_wait_all;
- acc[M]: по k_ch: unpack_bf16x8(wv) + unpack_bf16x8(xs[m][col]) + 8 FMA;
- `reduce_scatter<32, M>(acc)`; part[lane][warp] = logit (lane < M);
- **cluster_reduce** (sm_90+): dsmem_mb_init/dsmem_fence_mb_init/mb_expect(4·128); cluster_arrive_relaxed; cluster_wait; dsmem_st_async4 (float4 part → remote logits + mbar); rank ≥ M → pdl_trigger_safe + return; dsmem_mb_wait;
- **coop_grid**: запись part в ws_logits (tok·128 + rank·k_rpc + r); cg::this_grid().sync(); rank ≥ M → return; загрузка logits[e] = __ldcg(ws_logits + rank·128 + e);
- warp 0: `warp_select_top8<false>(rank, logits, bias, idx, wts)`.

### Диспетчеры specialized-роутера
- **`launch_router_sync_m<Cl, M, Mode>(args, sms, use_pdl, use_l2, stream)`** — block = 32·128/Cl; coop → fits_resident_grid проверка; launch_dense(k, dim3(Cl), block, 0, cluster_dim, coop, ...);
- **`launch_router_sync<Cl, Mode>`** — dispatch_m(1..8);
- **`pick_cluster_size_16_or_8()`** — CUDART ≥ 11.8: max_active_clusters(router_kernel<16, 8, cluster_reduce>, dim3(16), dim3(32·128/16), 0, 16) > 0 → 16; иначе 8.

### Top-K/softmax-хелперы
- **`f32_from_order_key(ord)`** — ord ≤ 1 → NaN (0x7FC00000); иначе monotonically-ordered float: (ord & 0x80000000) ? ord ^ 0x80000000 : ~ord.
- **`warp_softmax_top8_256_cg(lrow, irow, wrow)`** — логиты 256 на 32 lane (8 на lane, float4 ×2 ldcg); ord[i] = float_order_key (NaN → 1); 8 итераций: warp_reduce_max_u32(my_ord) → ballot → win_lane → win_slot (select-цепочка по ord[0..7], обнуление выбранного) → shfl win_slot; lane == r: sel_v = f32_from_order_key(best_ord), sel_i = win_lane·8 + win_slot; финал: max_v = shfl(sel_v, 0); lane < 8: raw_p = isfinite(max_v) ? exp(sel_v − max_v) : 0; sum по 8 lane (shfl_xor 4/2/1); inv = sum > 0 ? 1/sum : 0; irow[lane] = sel_i; wrow[lane] = p·inv.
- **`router_softmax_top8_256_kernel(ws_logits, idx, wts, active_rows_dev, zero_opaque)`** — `__launch_bounds__(32, 8)`; tok = blockIdx.x; pdl_wait_fenced; active_rows_dev && tok ≥ live → idx = −1, wts = 0; иначе warp_softmax_top8_256_cg; pdl_launch_dependents.

### Fused MMA-роутер (experts == 256, hidden == 2048, top_k == 8, softmax)
- **`router_softmax_256_mma_fused_kernel<MBlocks, RowsPerCta, FusedTopk, Evict>`** — `__launch_bounds__(256, 2)`; static_assert MBlocks ∈ {1, 2}, RowsPerCta ∈ {2, 4}, !FusedTopk || MBlocks == 1; k_grid = 256/RowsPerCta; k_steps = 256/(8·4) = 8; k_sm_stride = FusedTopk ? 9 : 33 (нечётный — bank conflicts); SMEM sm[8][RowsPerCta+1][k_sm_stride] + s_last;
- e0 = rank·RowsPerCta; has_extra = (rank == 0) && extra_w; is_extra_lane = has_extra && (g == RowsPerCta); w_base = extra_w или wu4 + (e0 + g)·256 + warp·4 + t;
- K-цикл (8 шагов): wv (ld_stream_256b) + prefetch wv_next; по MBlocks: xa = pdl_ldg_dep_u4(xu4 + ma·256 + col) (ma < active_m); xb (mb_row = ma+8, !FusedTopk); af0 = {xa.x, xb.x, xa.y, xb.y}, af1 = {xa.z, xb.z, xa.w, xb.w}; 2×mma_m16n8k16_bf16;
- запись sm[warp][2t/2t+1][mb·16+g (+8)]; extra: sm[warp][RowsPerCta][...]; syncthreads;
- tid < active_m·RowsPerCta: sum по 8 варпам → ws_logits (FusedTopk → __stcg); extra: extra_out[tid] = float2bfloat16;
- !FusedTopk → pdl_launch_dependents + return;
- FusedTopk: arrive_last_cta_mono<k_grid>(cnt_rt, s_last); последний CTA: warp < active_m: live_rows = active_rows_dev ? pdl_load : active_m; warp ≥ live → idx = −1/wts = 0; иначе warp_softmax_top8_256_cg.
- **`launch_router_softmax_256_mma<MBlocks, Evict>(...)`** — MBlocks == 1 && active_m ≤ k_max_decode_m: sms > 128 && cnt_bytes ≥ 8 → <1, 2, true> grid 128; иначе <1, 4, true> grid 64; иначе: sms > 128 → <MBlocks, 2, false> grid 128; иначе <MBlocks, 4, false> grid 64; + router_softmax_top8_256_kernel (grid active_m, 32).

### Generic-роутер
- **`router_generic_logits_vec_wide_kernel<Evict>(x, w, hidden_u4, experts, active_m, logits)`** — `__launch_bounds__(128)`; e = blockIdx.x; m_off = blockIdx.y·8; loc_m = min(8, active_m − m_off); acc[8]; e < experts: цикл idx = tid..hidden_u4 шаг 128: ld_stream_256b(wu4 + idx) + unpack + по i < loc_m: __ldg(xu4 + (m_off+i)·hidden_u4 + idx) + 8 FMA; sm[4][8]; warp_reduce_sum; logits[(m_off+tid)·experts + e] = сумма 4 варпов.
- **`router_extra_row_bf16_kernel(x, w, hidden, out)`** — `__launch_bounds__(256)`; tok = blockIdx.x; acc = Σ x[i]·w[i] (i = tid..hidden шаг 256); warp_reduce_sum → sm[8]; tid == 0: out[tok] = bf16(Σ sm).
- **`router_generic_logits_kernel(x, w, hidden, experts, logits)`** — `__launch_bounds__(256)`; e = blockIdx.x·8 + warp; acc по lane (шаг 32); group_reduce_sum<32>; lane == 0: logits[tok·experts + e].
- **`router_generic_topk_kernel<Score>(logits, bias, bias_alt, alt_bias_mask, experts, top_k, routed_scaling_factor, idx, wts, active_rows_dev)`** — `__launch_bounds__(256)`; tok = blockIdx.x; active_rows_dev && tok ≥ live → idx = −1, wts = 0; active_bias = (alt_bias_mask && mask[tok]) ? bias_alt : bias; common::block_topk_256<Score, false>.
- **`router_mask_inactive_rows_kernel(idx, wts, m, top_k, active_rows_dev, zero_opaque)`** — `__launch_bounds__(256)`; tid = blockIdx.x·256 + threadIdx.x; total = m·top_k; pdl_wait_fenced; live = pdl_load_gpu_relaxed_i32; tid/top_k ≥ live → idx = −1, wts = 0; pdl_launch_dependents.
- `launch_router_mask_inactive(idx, wts, m, top_k, active_rows_dev, use_pdl, stream)` — grid = ceil(total/256).
- **`router_strip_8(args, facts, paths, stream)`** — чанки по k_max_decode_m: sub = args (m, x_bf16, idx, wts, alt_bias_mask, extra_row_out сдвиги; active_rows_dev = null); router(sub, ...); затем launch_router_mask_inactive.

### Fused atomic top-K (m ∈ 1..2)
- **`router_fused_atomic_topk_kernel<k_m, Score, Evict>`** — `__launch_bounds__(256, 2)`; extern SMEM xs[] (uint4); e = blockIdx.x·8 + warp; pdl_wait_fenced; cache_x: xs[i] = pdl_load_gpu_relaxed_u4 (total = k_m·hidden_u4); e < experts: acc[k_m]; цикл c = lane..hidden_u4 шаг 32: ld_stream_256b(wu4 + c) + unpack; по mi: xv = cache_x ? xs[...] : pdl_load_gpu_relaxed_u4; 8 FMA; warp_reduce_sum → __stcg(ws_logits + mi·experts + e); syncthreads; tid == 0: `atom.add.acq_rel.gpu.global.u32` (ticket) → s_last = (ticket == grid_x − 1); последний CTA: по mi: mi ≥ live_rows → idx = −1/wts = 0; иначе active_bias (alt_bias_mask[mi]); common::block_topk_256<Score, false, true>(ws_logits + mi·experts, active_bias, experts, top_k, idx, wts, null, routed_scaling_factor); сброс cnt_rt = 0 + threadfence; pdl_launch_dependents.
- `launch_router_fused_atomic_score<Score>(args, ws_logits, use_pdl, use_l2, stream)` — cache_x = x_bytes ≤ 32768; smem = cache_x ? x_bytes : 0; grid = ceil(experts/8); dispatch_evict; m == 1 → k_m = 1; иначе 2.

### Публичный `router(args, facts, paths, stream)`
1. проверки: m ∈ 1..32; hidden/experts > 0; experts ≤ k_max_generic_topk_experts; top_k ∈ 1..min(k_max_generic_topk, experts); x/w/idx/wts не null; softmax без bias; extra_row_w/out парны;
2. **specialized-путь** (score == sigmoid && scaling == 1.0 && hidden == k_h && experts == 128 && top_k == 8 && bias != null && alt_bias_mask == null): m > 8 → router_strip_8; иначе mode = resolve_gates_router_mode; cluster_reduce → pick_cluster_size_16_or_8 → launch_router_sync<16/8, cluster_reduce>; coop_grid → launch_router_sync<16, coop_grid> (не удалось → perf note «dense_router_non_coop_fallback» → launch_router_fast_l2 или generic-путь); non_coop → launch_router_fast_l2; финал: launch_router_mask_inactive;
3. **generic-путь**: m > 8 && (scratch null || < router_logits_bytes) → router_strip_8; проверка scratch; vec_ok = hidden % 8 == 0 && x/w 16B; extra_aligned; **fused_256_ok** = softmax && scaling == 1 && experts == 256 && top_k == 8 && hidden == 2048 && vec_ok && extra_aligned && ws 16B && counters ≥ 4 → launch_router_softmax_256_mma<1/2>; **fused_atomic_ok** = m ∈ 1..2 && vec_ok && experts ≤ 1024 && top_k ≤ max && !extra_row && counters ≥ 4 → dispatch_router_score → launch_router_fused_atomic_score; vec_ok → router_generic_logits_vec_wide_kernel (grid (experts, ceil(m/8))) + router_generic_topk_kernel; иначе router_generic_logits_kernel + router_generic_topk_kernel; extra_row_w_bf16: m > 8 → router_extra_row_bf16_kernel; иначе gemv_bf16 с Dense{extra_row_w, bf16, rows = 1, cols = hidden}.

## src/kernels/dense/block_gemm_120a.cu (979 строк)

Block-scaled GEMM для sm_120a/121a/120f (mxfp8 / mxfp8_block32 / fp8_block / nvfp4): квантование активаций + MMA-ядро. `seppia::kernels::dense`.

### Константы и примитивы
- `k_tn = 128` (tile N); `k_nt = 256` (threads).
- `ring_step(off, size, count)` — ring-буфер офсетов.
- `swizzle_64(row, chunk)` = row·64 + ((chunk ^ ((row>>1)&3)) << 4); `swizzle_128(row, chunk)` = row·128 + ((chunk ^ (row&7)) << 4) — XOR-swizzle для ldmatrix_x4 (64B/128B строки).
- `cp_async16_z` / `cp_async8_z` / `cp_async4_z_u32` — cp.async с zero-fill (src_bytes может быть 0).
- **`mma_m16n8k32_mxfp8<kBidA, kTidA, kBidB, kTidB>(d[4], a[4], b0, b1, sfa, sfb)`** — PTX `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`.
- **`mma_m16n8k64_nvfp4<kBidA, kTidA, kBidB, kTidB>(...)`** — PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`.

### Квантование активаций
- **`quantize_mxfp8_bf16_kernel(x_bf16, rows, cols, out_codes, out_scales)`** — `__launch_bounds__(256)`; blk_in_cta = tid>>2; sub = tid&3; kb = blockIdx.y·64 + blk_in_cta; r = blockIdx.x; pdl_wait; base = r·cols + kb·32 + sub·8; raw = pdl_load_gpu_relaxed_u4 (8 BF16); v[8]; non-finite → 0; amax; group_mask = 0xF << ((tid&31) & ~3); shfl-xor 1/2 (группа по 4 lane); fp8x::amax_to_ue8m0(amax, ue8m0, inv); p0/p1 = f32x4_to_e4m3x4(v·inv); uint2-запись кодов; sub == 0 → out_scales[r·n_blks + kb] = ue8m0; pdl_trigger.

### Конфигурации
- **`Mxfp8GemmCfg<k_tm>`** — k_bk = 128; k_stages = (k_tm ≤ 32) ? 3 : 2; k_min_blocks = 1; k_warp_m = k_tm/2; k_mt = k_warp_m/16; k_a_bytes = k_tm·128; k_w_bytes = 128·128; k_w_sc_bytes = 128·4; k_a_sc_bytes = k_tm·4; смещения k_off_w/k_off_w_sc/k_off_a_sc; k_stage_bytes = align(256); k_smem_bytes = k_stages·k_stage_bytes; static_assert k_tm ∈ {32, 128}, k_smem ≤ 81920.
- **`Nvfp4GemmCfg<k_tm>`** — k_stages = (k_tm ≤ 32) ? 3 : 4; k_min_blocks = (k_tm ≤ 32) ? 2 : 1; k_a_bytes = k_tm·64; k_w_bytes = 128·64; k_w_sc_bytes = 128·8; k_a_sc_bytes = k_tm·8; k_stage_bytes % 256 == 0.
- **`BlockGemmArgs`** — `{w_codes, w_scales, a_codes, a_scales, a_factors, out_bf16, global_scale = 1, m, n, k, epi}`.

### MMA-хелперы
- **`mma_mxfp8_row_x4<k_bid, k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4×mma_m16n8k32_mxfp8 (tid 0..3; b0[0..1]/b0[2..3], b1[0..1]/b1[2..3]).
- **`mxfp8_mma_kstep<k_bid, k_mt>(rd_base, w_off0, a_off0, off_w, sfa0, sfa1, sfb, dst_acc[k_mt][4][4])`** — k_xor = k_bid<<5; w_k = rd_base + off_w + (w_off0 ^ k_xor); a_k = rd_base + (a_off0 ^ k_xor); ldmatrix_x4 b0/b1 (w_k, w_k+2048), a0 (a_k); k_mt == 1 → 1×row_x4; иначе a1 (a_k+2048), row_x4 ×4 (a0/a1 × sfa0/sfa1, +2048/+4096/+6144).
- **`mma_nvfp4_row_x4<k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4×mma_m16n8k64_nvfp4<0, k_tid_a, 0, 0..3>.
- `add_bf16x2_f32(a, b)` — покомпонентное BF16+BF16 в F32 → pack.

### Эпилог
- **`store_dense_epilogue<k_tm, k_mt, k_epi>(smem, acc[k_mt][4][4], m0, n0, m_total, n_total, tid, warp_m, warp_n, lane, row_scales, col_scales, scalar_scale, act_clamp, out_bf16)`** — k_epi_stride = 136; epi = uint16-указатель на SMEM; g_id = lane>>2; c = lane&3; m_base = warp_m·(k_tm/2); n_base = warp_n·32; m_lim/n_lim; по mt/half: r_loc = m_base + mt·16 + g_id + half·8 (< m_lim); rs = (row_scales ? pdl_load(row_scales + m0 + r_loc) : 1)·scalar_scale; по nt: cl = n_base + nt·8 + c·2; c0/c1 = acc·rs (× col_scales если есть); squared_relu_tanh_act если k_epi; pack_bf16x2 → epi[r_loc·136 + cl]; syncthreads; если n_lim == 128 && n_total % 8 == 0 && out 16B: uint4-копия (c8 = (tid&15)·8; r = tid>>4 шаг 16; add_residual → add_bf16x2_f32); иначе поэлементно (idx = tid..m_lim·n_lim шаг k_nt; r/cl; add_residual → f32-сложение).

### Ядро `block_gemm_mxfp8_120a_kernel<k_fmt, k_tm, k_epi>`
- `__launch_bounds__(k_nt, Mxfp8GemmCfg<k_tm>::k_min_blocks)`; n0 = blockIdx.x·128; m0 = blockIdx.y·k_tm; выход при m0 ≥ m || n0 ≥ n (pdl_wait + pdl_trigger);
- extern SMEM (align 128); warp_m = warp>>2; warp_n = warp&3; r_ld = tid>>3; ch_ld = tid&7; dst0 = swizzle_128(r_ld, ch_ld);
- **load_w_stage(ks, stage_off)**: 4 итерации (r = r_ld + i·32; w_valid = r < n_lim ? 16 : 0; wr = r < n_lim ? n0+r : n0) cp_async16_z(w_codes + wr·k + ks·128 + ch_ld·16 → smem k_off_w + dst0 + i·4096); tid < 128: скейлы — mxfp8: wr = n0+tid; mxfp8_block32: wr = (n0+tid)>>5; cp_async4_z_u32(w_scales + wr·sc_cols + ks·4 → k_off_w_sc + tid·4, 4 байта);
- **load_a_stage(ks, stage_off)**: k_a_iters = k_tm/32; cp_async16_z(a_codes + ar·k + k_off → dst0 + i·4096, a_valid); tid ∈ [128, 128+k_tm): a_scales u32 (pdl_load_gpu_relaxed_u32) → k_off_a_sc + r·4;
- конвейер: load_w_stage(0, 0) → pdl_wait → load_a_stage(0, 0) → commit; s = 1..k_stages−2: load_stage(s) + commit;
- a_off0 = swizzle_128(warp_m·k_warp_m + (lane&15), lane>>4); mat = lane>>3; w_row_ld = warp_n·32 + (mat>>1)·8 + (lane&7); w_off0 = swizzle_128(w_row_ld, mat&1); w_sc_off = (warp_n·32 + c·8 + g_id)·4; a_sc_off0 = k_tm == 32 ? (warp_m·16 + (c&1)·8 + g_id)·4 : (warp_m·64 + (c>>1)·16 + (c&1)·8 + g_id)·4;
- K-цикл (n_ks = k/128): cp_async_wait<k_stages−2>; syncthreads; prefetch (ks + k_stages−1) в wr_off (ring_step); commit; warp_active: sfb = w_sc (или 0x7F7F7F7F для fp8_block); sfa0/sfa1 из a_sc; fp8_block → blk_acc (отдельный) + 4×mxfp8_mma_kstep<k_bid 0..3> + ws = w_scales[(n0>>7)·n_k128 + ks] → fmaf(blk_acc, ws, acc); иначе 4×mxfp8_mma_kstep в acc; rd_off = ring_step;
- финал: cp_async_wait<0>; syncthreads; store_dense_epilogue(nullptr row_scales, nullptr col_scales, 1.0f, epi.act_clamp); pdl_trigger.

### Ядро `block_gemm_nvfp4_120a_kernel<k_tm, k_epi>`
- `__launch_bounds__(k_nt, Nvfp4GemmCfg<k_tm>::k_min_blocks)`; code_row_bytes = k>>1; scale_row_bytes = k>>4; r_ld = tid>>2; ch_ld = tid&3; dst0 = swizzle_64;
- load_w_stage: 2 итерации (r = r_ld + i·64); cp_async16_z(w_codes + wr·code_row_bytes + ks·64 + ch_ld·16); tid < 128: cp_async8_z(w_scales + wr·scale_row_bytes + ks·8 → k_off_w_sc + tid·8);
- load_a_stage: k_tm == 32 → tid < 128: cp_async16_z(a_codes + ar·code_row_bytes + k_off); иначе 2 итерации; tid ∈ [128, 128+k_tm): a_scales u64 (pdl_load_gpu_relaxed_u64) → k_off_a_sc + r·8;
- K-цикл: 2 подитерации kk (k_xor = kk<<5); w_k/a_k; sfb_k/sfa0_k из SMEM (+kk·4); ldmatrix_x4 b0/b1 (w_k, w_k+1024); a0 (a_k); k_mt == 1 → 1×mma_nvfp4_row_x4; иначе sfa1_k (+256), a1 (a_k+1024), 4×mma_nvfp4_row_x4 (a0/a1 × sfa0/sfa1, +1024/+2048/+3072);
- эпилог: store_dense_epilogue(g.a_factors row_scales, nullptr, g.global_scale, ...).

### Лончеры
- `launch_mxfp8_gemm_epi<k_fmt, k_epi>(m, n, use_pdl, stream, g)` — m ≤ 64 → k_tm = 32 (grid (n/128, (m+31)/32)); иначе k_tm = 128; set_dynamic_smem_once + pdl_launch(k_nt = 256 потоков);
- `launch_mxfp8_gemm<k_fmt>` — по epi.kind → epi-вариант;
- `launch_nvfp4_gemm_epi<k_epi>` — аналогично;
- `is_block_gemm_120a_format(fmt)` — mxfp8/mxfp8_block32/fp8_block/nvfp4.

### Публичные функции
- **`pick_block_gemm_120a_path(w, m, facts, paths, allow_small_nvfp4)`**:
  - !has_block_scaled_mma || dense_mma != block_scaled_120a → none;
  - m ≤ 0 || !is_block_gemm_120a_format → none;
  - layout != row_major || row_map != null || (data != null && scales == null) → none;
  - rows/cols ≤ 0 || cols % 128 != 0 → none; data != 16B → none;
  - limit_bytes = smem_block_optin_bytes ?: 101376; need_smem = nvfp4 ? Nvfp4GemmCfg<128> : Mxfp8GemmCfg<128>; need > limit → none;
  - nvfp4: act.prefill == a16 → none; scales != 8B → none; !allow_small_nvfp4 && m ≤ k_max_batch_decode_m → none; m ≤ 64 → nvfp4_tile32; иначе nvfp4_tile128;
  - mxfp8/mxfp8_block32: scales != 4B → none; m ≤ k_max_batch_decode_m → none; supports_mxfp8_cublaslt_shape → none;
  - fp8_block: m ≤ k_max_batch_decode_m → none;
  - m ≤ 64 → mxfp8_tile32; иначе mxfp8_tile128.
- `supports_block_gemm_120a(w, m, facts, paths, allow_small_nvfp4)` — path != none.
- **`block_gemm_120a_scratch_bytes(w, m)`** — nvfp4: align(m·cols/2, 256) + align(m·cols/16, 256) + align(m·4, 256); иначе align(m·cols, 256) + align(m·cols/32, 256).
- **`block_gemm_120a(x_bf16, m, w, out_bf16, ws, ws_bytes, facts, paths, stream, epi, allow_small_nvfp4)`**:
  1. проверки (nonnull; path != none; validate_dense(w, cols, false); ws_bytes ≥ need);
  2. nvfp4: a_codes/a_scales/a_factors из ws; nvfp4::launch_quantize_bf16(x, m, cols, a_codes, a_scales, a_factors, stream); BlockGemmArgs{w.data, w.scales, a_codes, a_scales, a_factors, out, w.global_scale, m, rows, cols, epi}; launch_nvfp4_gemm_epi по epi.kind;
  3. mxfp8-семейство: a_codes/a_scales; quantize_mxfp8_bf16_kernel (grid (m, ceil(n_blks/64)), 256); BlockGemmArgs{..., 1.0f, ...}; launch_mxfp8_gemm по формату.

## src/kernels/dense/gemv_dp4a.cu (980 строк)

DP4A/MMA-я GEMV для квантованных форматов (q8_0/q5_k/q6_k/прочие dp4a) + tile-путь. `seppia::kernels::dense`.

### Ядра
- **`gemv_tile_kernel<Fmt, M, Epi, Gather>`** — `__launch_bounds__(256, 4)` (CUDA < 13) / `(256)`; row = blockIdx.x·8 + warp; in = epi.input_of(row) (< 0 → return); phys_row = Gather ? row_map[row] : row; pdl_fence_and_launch; цикл col = lane·8 .. cols шаг 256: block_idx = col/Tile::k_block_k; sub_k = col%k_block_k; Tile::load_block; M == 1 → Tile::dot8(st, sub_k, xb); иначе decode8_f32 + dot_f32x8_bf16x2 по m; scale = Tile::load_row_scale; v[m] = warp_reduce_sum·scale; scatter → store1 (lane 0); иначе epi.store(row, v, lane, full_mask).
- **`quantize_x_q8_1_kernel<M, NeedsSum, Epi>(cols, nblocks, q8_qs, q8_ds, epi)`** — `__launch_bounds__(128)`; idx = blockIdx.x·4 + warp; total = M·nblocks; in = blockIdx.y; x_base = epi.x_of(in) (null → return); m = idx/nblocks; b = idx%nblocks; out_idx = in·total + idx; quantize_x32_warp<NeedsSum>(x_base + m·cols + b·32, q8_qs + out_idx·8, d, &s, lane); lane == 0 → q8_ds[out_idx] = (d, s).
- `k_smallk_min_blocks<M>` — CUDA < 13: (M ≤ 2 ? 4 : (M == 3 ? 3 : 2)); иначе (M ≤ 4 ? 4 : 2).
- **`gemv_dp4a_q8_smallk_kernel<M, L, Epi, Evict>(w, q8_qs, q8_ds, zero_opaque, epi)`** — `__launch_bounds__(256, k_smallk_min_blocks<M>)`; L ∈ {4, 8, 16}; static_assert k_inputs == 1 && k_scatter; k_rows_per_cta = 256/L; local_row = tid/L; gl = tid&(L−1); row = blockIdx.x·k_rows_per_cta + local_row; phys_row (row_map); split_aligned16 = scales != null && data 16B; pdl_fence_and_launch; цикл b = gl..nblocks шаг L: wq[8] (scales: split → 2×ld_stream uint4; иначе 4×ld_u64_stream; без scales: BlockQ8_0 → ld32_b2 ×8); по m: x0/x1 = pdl_load_gpu_relaxed_u4(q8_qs + xb·8); 8×dp4a; acc[m] = fma(d·xd.x, dp, acc); финал: group_reduce_sum<L>; valid && gl == 0 → store1.
- **`gemv_dp4a_kernel<Fmt, M, WarpsPerRow, Epi, Evict>`** — `__launch_bounds__(256, M ≤ 3 ? 4 : 3)`; WarpsPerRow ∈ {1, 2, 4, 8}; WPR == 1 || (k_inputs == 1 && k_scatter); k_rows_per_cta = 8/WPR; lr = warp/WPR; sk = warp%WPR; row = blockIdx.x·k_rpc + lr; dp4a_row_accum<Fmt, M, WPR, Evict>; WPR == 1: warp_reduce_sum → store1/store; иначе sm_red[k_rpc][WPR][M]; syncthreads; tid < k_rpc: сумма по WPR → store1.
- **`gemv_mma_q5q6_kernel<Fmt, M, Epi, Gather, Evict>`** — `__launch_bounds__(128, 8)`; Fmt ∈ {q5_k, q6_k}; k_warps = 4; k_tile_rows = 16; TileSmem { q.w[16][68] + q.ds {q5[16][9] float2 | q6[16][17]}; red[4][M][17] } (stride 68 — bank conflicts); phys_rows[4] (row = r0 + warp·4 + k); цикл c (nchunks = cols>>8): q5_k → hdr_r[4]/vl_r[4] (ld_u32_stream) + unpack_q5k_to_smem; q6_k → load_q6k_raw_warp + unpack_q6k_to_smem; syncthreads; blk_base = c<<3; ws (2): sb = warp·2+ws; q5_k → a_op из sm.q.w (rg/rg+8), b0/b1 из q8_qs, mma_m16n8k32_s8, dm_a/dm_b из sm.q.ds.q5, xd0/xd1 из q8_ds, acc[0..3] = fmaf(dm.x·xd.x, d_int, fmaf(−dm.y, xd.y, acc)); q6_k → p (2): a_op = {w[rg][sb·8+p·4+t], w[rg+8][...], 0, 0}, bx из q8_qs, ds из sm.q.ds.q6, acc = fmaf(ds·xd, d_int, acc); syncthreads (c+1 < nchunks); финал: sm.red[warp][m0/m1][rg/rg+8] = acc; syncthreads; pm = tid>>4, pr = tid&15; pm < M && r0+pr < rows: sum по 4 варпам → epi.store1.
- **`gemv_mma_q5k_cpasync_kernel<M, ChunksPerStep, Epi, Gather, Evict>`** — `__launch_bounds__(Chunks·128, Chunks == 2 ? 4 : 8)`; k_warps = Chunks·4; k_u4_row = Chunks·11; k_stride = 11 (Chunks == 1) / 23 (Chunks == 2) — нечётный stride против bank conflicts; Smem union { raw[2][16][k_stride]; red[k_warps][M][17] }; r_a/r_b/o_a/o_b (Chunks == 2: warp·2 / warp·2+1, lane; иначе warp·4 + lane/k_u4_row); issue_stage(step, st): cp_async16 (Chunks == 2: lane < k_u4_row → 2 строки; иначе lane + lane < 12); двойная буферизация (cp_async_wait<1>/<0>); mma_q5k_smem_block<M>(ra, rb, lw, rg, t, nblocks, (step·Chunks + cip)<<3, q8_qs, q8_ds, acc); финал: mma_cpasync_reduce_row + store1.
- **`gemv_mma_q6k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>`** — `__launch_bounds__(Chunks·128, ...)`; k_step_bytes = Chunks·210; k_u4_row = ceil((k_step_bytes+14)/16); k_stride = k_u4_row + 1 (15/29 — bank conflicts); Smem { q.raw[2][16][k_stride] + q.off[2][16]; red[...] }; r_a = tid/k_u4_row; idx_b = tid + k_threads (has_b); issue_stage: cp_async16_slice (offsets в q.off); pa/pb = raw + off + cip·210; mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc); load_xd = __ldg(q8_ds + mi·nblocks + blk).x; финал как q5k.
- **`gemv_mma_q8_split_kernel<M, SplitK, Epi, Gather, Evict>`** — `__launch_bounds__(128, 6)`; SplitK ∈ {1, k_q8_splitk (8)}; MmaQ8TileSmem<M> + sm_is_last; SplitK == 1 → pdl_fence_and_launch; иначе pdl_wait_fenced; sk = SplitK == 1 ? 0 : blockIdx.y; phys_rows[4]; mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, SplitK, nblocks, nchunks512, q8_qs, q8_ds, wpol, warp, lane, sm, false); SplitK == 1: сумма sm.red[0..3] → store1; иначе: __stcg в split_partial ((bx·SplitK + sk)·16·M + pm·16 + pr); splitk_arrive_last_u32(split_done, bx, SplitK); последний CTA: total = Σ __ldcg(split_partial[base + k·16·M]) → store1.

### Лончеры
- **`launch_mma_cpasync<Fmt, M, Chunks, Epi, Gather, Evict>`** — set_smem_carveout_once(k_fn, 100); launch_dense(k_fn, grid, Chunks·128, ...).
- **`launch_mma_q5q6_fmt<Fmt, M, Epi, Gather, Evict>(w, q8, sms, use_pdl, stream, epi)`** — grid = (rows+15)/16; data 16B: prefer_1 = q5_k && sms ≥ 100; !prefer_1 && nchunks чётно && ≥ 2 → Chunks = 2; иначе Chunks = 1; иначе (без 16B) gemv_mma_q5q6_kernel (128).
- **`try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)`** — условия: scales != null && cols % 512 == 0 && data 16B; k_allow_splitk && !Gather && split_partial/split_done != null && n_tiles ≤ k_q8_splitk_max_tiles && nchunks512 ≥ k_q8_splitk → grid (n_tiles, 8) gemv_mma_q8_split_kernel<M, 8>; иначе n_tiles ≥ 64 → grid n_tiles, SplitK = 1; иначе false.
- **`launch_dp4a_gemv_wpr<M, WarpsPerRow, Epi, Evict>`** — k_rpc = 8/WPR; grid = ceil(rows/k_rpc); dispatch_dp4a_format → gemv_dp4a_kernel (256).
- **`launch_dp4a_gemv_evict<M, Epi, Gather, Evict>`** — k_inputs == 1 && k_scatter: q8_smallk_eligible(w): nblocks ≤ 12 → smallk<L = 4> grid ceil(rows/64); ≤ 24 → L = 8 grid ceil(rows/32); иначе try_launch_mma_q8_split (true → return); иначе smallk<L = 16> grid ceil(rows/16); k_inputs == 1 && k_scatter: q5_k/q6_k → launch_mma_q5q6_fmt; q8_0 && try_launch_mma_q8_split → return; k_allow_splitk && !Gather: target = (sms ?: 82)·6; rows ≤ target && nchunks ≥ 8 → WPR 8; rows ≤ 2·target && nchunks ≥ 4 → WPR 4; rows ≤ 4·target && nchunks ≥ 2 → WPR 2; иначе WPR 1.
- **`launch_dp4a_gemv<M, Epi, Gather>`** — l2::dispatch_evict(k_allow_splitk && use_l2) → launch_dp4a_gemv_evict.
- **`launch_tile_format<M, Epi, Gather>(w, sms, use_pdl, use_l2, stream, q8_ws, epi)`** — use_dp4a = dp4a_eligible(w) || (k_inputs == 1 && k_scatter && q8_smallk_eligible(w)): qgrid = (ceil(M·nblocks/4), k_inputs); quantize_x_q8_1_kernel<NeedsSum>; launch_dp4a_gemv; иначе grid = ceil(rows/8); dispatch_quant_format → gemv_tile_kernel (256).
- **`launch_dp4a_gemv_prepared_m<M>(w, q8, x_bf16, out_bf16, sms, use_pdl, use_l2, stream)`** — GemvEpi<M>{x, rows, null, out}; Gather = row_map != null; launch_dp4a_gemv.

### detail-реализации
- **`launch_dp4a_or_tile_proj(w, m, xin_bf16, segments, nseg, out, sms, use_pdl, use_l2, stream, q8_ws)`** — dispatch_bool(row_map) × dispatch_m(1..8); ProjEpi<k_m>; launch_tile_format.
- **`launch_dp4a_or_tile_conv(w, m, x_bf16, conv_w, conv_state, out, conv_hist, tree_mask, sms, ...)`** — dispatch_m; tree_mask → ConvTreeEpi; иначе ConvEpi; launch_tile_format<..., false> (Gather = false).
- **`launch_dp4a_or_tile_head(w, m, x_bf16, out, sms, ...)`** — dispatch_bool × dispatch_m; HeadEpi<k_m>.
- **`launch_dp4a_or_tile_gemv(w, m, x_bf16, out_f32, out_bf16, sms, ..., epi)`** — dispatch_bool × dispatch_m; GemvEpi<k_m>{x, rows, out_f32, out_bf16, epi}.
- **`launch_dp4a_gemv_prepared(w, m, q8, x_bf16, out_bf16, sms, use_pdl, use_l2, stream)`** — dispatch_m → launch_dp4a_gemv_prepared_m.

## src/kernels/dense/rows.cu (1030 строк)

Построочные ядра dense-слоёв: RMSNorm, свёртка, gate-операции, квантование активаций, масштабирование BF16. `seppia::kernels::dense`.

### Константы
- `k_h = 2304`; `k_eps = 1e-6f`; `k_inv_sqrt5 = 1/√5`; `k_conv_rows = 64`; `k_row_t = k_h/4 = 576`; `k_row_t8 = k_h/8 = 288`; `k_row_w8 = k_row_t8/32 = 9`.
- Wproj-границы: `k_wproj_k_col = 6552`; `k_wproj_v_col = 7576`; `k_wproj_k_dyn_col = 8600`; `k_wproj_v_dyn_col = 8632`.

### Device-хелперы
- `ld_f4_stream_first(ptr, pol)` / `ld_u4_l2_first(ptr, pol)` — ld_stream Evict::first.
- `pack_bf16x4_pair_to_u4(p0, p1, lane)` — shuffle-склейка двух uint2 (lane & 15)·2 → uint4 (lane < 16 → a, иначе b).
- `pack_scaled_bf16x8(a, b, s, lane)` — 8 float × s → BF16 → uint4.
- `norm_pack_row8(row_ptr, c4_0, c4_1, lane, warp, pol, red)` — 2×float4 (ld_f4_stream_first); warp_reduce_sum(dot4(v0,v0)+dot4(v1,v1)); red[warp]; syncthreads; tot; rsqrt(tot/k_h + eps); pack_scaled_bf16x8.
- `tanh_fast(x)` — sm_75+: `tanh.approx.f32`; иначе tanhf.
- `gate_blend(h, msg, f, g)` = (1 − tanh(f))·h + tanh(g)·msg.
- `gate_blend4(h, msg, f, gn, off, pol, ss)` — 4×gate_blend + ss += Σy².
- `pack_act_8bit_u4<IsFp8>(f0[8], f1[8], inv_s)` — fp8: 4×f32x4_to_e4m3x4; int8: 4×f32x4_to_i8x4.
- `pack_scaled_bf16x8_u4(f[8], rs, cs0, cs1)` — f·(rs·cs) → 4×pack_bf16x2.
- `act_8bit_scales<IsFp8>(amax, s, inv_s)` — k_qmax = 448/127; valid = amax > 1e-30 && isfinite; s = amax/k_qmax; inv_s = k_qmax/amax.

### Ядра
- **`rms_norm_kernel(x, norm_w, cols, out_bf16, out_f32)`** — `__launch_bounds__(256)`; row = blockIdx.x; ss = Σ x² (шаг 256); rinv = rsqrt(block_reduce_sum_256(ss)/cols + eps); y = x·rinv·w (w = 1 если norm_w == null); запись BF16 и/или F32.
- **`static_conv_kernel(x, ld, tokens, cols, w, state, out)`** — c = blockIdx.x·256 + tid; t0 = blockIdx.y·64; w4 = float4(w + c·4); in(src) = src ≥ 0 ? bf16(x[src·ld + c]) : state[(3+src)·cols + c]; e0/e1/e2 = in(t0−3..t0−1); по t: e3 = x[t]; acc = w4.x·e0 + w4.y·e1 + w4.z·e2 + w4.w·e3 (строго __fmul_rn/__fadd_rn); out[t·cols + c] = (acc + e3)·k_inv_sqrt5; сдвиг e0..e2.
- **`conv_state_kernel(state, x, ld, tokens, cols)`** — c = blockIdx.x·blockDim.x + tid; i = 0..2: src = tokens−3+i; state[i·cols + c] = src ≥ 0 ? bf16(x) : state[(3+src)·cols + c].
- **`static_conv_slots_kernel(x, ld, cols, w, state_base, state_slot_stride_elems, slots_dev, update_state, out)`** — `__launch_bounds__(256)`; si = slots_dev[blockIdx.y]; si.slot_id < 0 → return; st = state_base + slot_id·stride; e0..e2 из st; cnt = 1 + max(draft_tokens, 0); по j: row = offset_rows + j; e3 = x[row·ld + c]; acc/out как static_conv; update_state → запись e0..e2 в st.
- **`conv_state_commit_slots_kernel(x, ld, cols, state_base, stride, slots_dev, slot_accepted_dev)`** — `__launch_bounds__(256)`; b = blockIdx.y; acc = slot_accepted_dev[b] ≤ 0 → return; s0..s2 из st; max_n = 1 + max(draft_tokens, 0); n = min(acc, max_n); по j: сдвиг s0=s1, s1=s2, s2 = x[row·ld + c]; запись.
- **`gate_inputs_kernel(rows, tokens, gin)`** — `__launch_bounds__(288)`; red[2][9]; row = blockIdx.x; g = row/tokens; t = row%tokens; c4_0 = warp·64 + lane; hg/mg = rows.h[g]/rows.msg[g]; ho = norm_pack_row8(hg + t·k_h, ...); mo = norm_pack_row8(mg + ...); gin[row·2k_h]: ho (uint4[tid]), mo (uint4[tid] + k_h).
- **`gate_inputs_shared_h_kernel(rows, tokens, gin)`** — `__launch_bounds__(288)`; red[4][9]; t = blockIdx.x; ho один раз; запись в 3 слота (o0, o0 + g_stride, o0 + 2·g_stride, где g_stride = tokens·2·k_h); по g: mo = norm_pack_row8(rows.msg[g] + ...); og = gin + g·g_stride + t·2k_h + k_h.
- **`gate_apply_kernel(h, msg, f, gn, norm_w, out)`** — `__launch_bounds__(288)`; red[9]; c4_0 = warp·64 + lane; c4_1 = c4_0 + 32; y0/y1 = gate_blend4 ×2; ss = warp_reduce_sum; red[warp]; tot; r = rsqrt(tot/k_h + eps); w0/w1 = norm_w float4; p0/p1 = pack(y·r·w); out = pack_bf16x4_pair_to_u4(p0, p1, lane).
- **`widen_kernel(in, tokens, out, negative_as)`** — out[i] = in[i] < 0 ? negative_as : in[i].
- **`put_rows_kernel(src, dst)`** — `__launch_bounds__(576)`; off = blockIdx.x·k_h + tid·4; float4 из 4 BF16.
- **`cast_bf16_to_f32_kernel(src, elems, dst)`** — `__launch_bounds__(256)`; dst[idx] = bf16_bits_to_f32(src[idx]).
- **`tap_kernel(x, out, stride)`** — `__launch_bounds__(576)`; t = blockIdx.x; c = tid·4; float4 v; store_bf16x4(out + t·stride + c, v).
- **`head_logits_kernel<Fmt>(x, w, out)`** — `__launch_bounds__(256)`; xs[k_h/2] — SMEM-копия x (uint32); row = blockIdx.x·8 + warp; phys_row = row_map ? row_map[row] : row; rscale = Tile::load_row_scale; col = lane·8 .. k_h шаг 256: Tile::load_block(col/k_block_k); fp8/int8 → decode8_f32 + round_bf16(wf·rscale) + FMA; иначе Tile::dot8; warp_reduce_sum; lane == 0: out[row] = tanhf(round_bf16(acc)/30)·30 (softcap 30).
- **`quantize_act_8bit_small_kernel<IsFp8>(x, slots, slot_rows, slot_stride, cols, out_u4, scales)`** — `__launch_bounds__(64)`; k_lanes = 16; k_rows_per_cta = 4; lane = tid & 15; out_row = blockIdx.x·4 + (tid>>4); total_out = slots·slot_stride; slot/local_r (slots == 1 → slot 0); local_r ≥ slot_rows → scales = 0, qr = 0; src_row = slot·slot_rows + local_r; v0/v1 = ld_u4_l2_first ×2; unpack f0/f1; amax; mask = 0xFFFF << (tid & 16); shfl-xor 8/4/2/1; act_8bit_scales; lane == 0 → scales[out_row]; lane < cols16 → qr[lane] = pack_act_8bit_u4.
- **`quantize_act_8bit_fast_kernel<IsFp8, BlockThreads>`** — `__launch_bounds__(BlockThreads)`; red[k_warps]; out_row = blockIdx.x; warp_reduce_max → red[warp]; syncthreads; row_max; act_8bit_scales; tid == 0 → scales; tid < cols16 → qr[tid] = pack.
- **`quantize_act_8bit_kernel<IsFp8>`** — `__launch_bounds__(256)`; out_row = (blockIdx.x·256 + tid) >> 5; lane; cols8 = cols>>3; amax-цикл (шаг 32); warp_reduce_max; act_8bit_scales; lane == 0 → scales; pack-цикл (i = lane..cols16 шаг 32).
- **`scale_bf16_multirow_kernel<BlockX, RowsPerThread>(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols8)`** — c8 = blockIdx.x·BlockX + tid; cs0/cs1 = float4 ×2; r_base = blockIdx.y·RowsPerThread; по i: rs = row_scales[r]; unpack; pack_scaled_bf16x8_u4.
- **`scale_bf16_kernel<Wproj>(src, src_ld, dst, dst_ld, row_scales, row_stride, col_scales, cols8)`** — `__launch_bounds__(128)`; r = blockIdx.y; Wproj: slot = col < 6552 ? 0 : (col < 7576 ? 1 : (col < 8600 ? 2 : (col < 8632 ? 1 : 2))); rs = row_scales[slot·row_stride + r]; cs0/cs1; pack.
- **`scale_bf16_unpad_scalar_kernel(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols)`** — `__launch_bounds__(256)`; scalar-путь: v·(rs·cs) → bf16.
- **`quantize_mxfp8_rows_kernel(x_bf16, rows, rows_pad, cols, out_fp8, out_scales_linear, out_scales_swz)`** — `__launch_bounds__(256)`; sub = tid & 3; n_blks = cols>>5; k_sf_tiles = ceil(n_blks/4); n_blks_pad = k_sf_tiles·4; kb = blockIdx.y·64 + (tid>>2); r = blockIdx.x; padding-строки (r ≥ rows): zero-коды + 0x7F-скейлы (linear + swz); kb ≥ n_blks: 0x7F swz; иначе: raw uint4; unpack; amax (group_mask shfl-xor 1/2); amax_to_ue8m0; f32x4_to_e4m3x4 ×2; uint2-запись; sub == 0: linear + swz (sf_128x4_swizzle_idx).
- **`swizzle_nvfp4_scales_128x4_kernel(scales_flat, rows, n_blks, k_sf_tiles, scales_swz)`** — `__launch_bounds__(256)`; kb = blockIdx.y·256 + tid; val = (r < rows && kb < n_blks) ? flat[r·n_blks + kb] : 0; swz[sf_128x4_swizzle_idx(r, kb, k_sf_tiles)] = val.

### Хост-функции
- **`rms_norm(x, norm_w, rows, cols, out_bf16, out_f32, stream)`** — grid = rows, 256.
- **`static_conv(x_bf16, ld, tokens, cols, w, state, out, stream)`** — grid (ceil(cols/256), ceil(tokens/64)), 256.
- **`conv_state_update(state, x_bf16, ld, tokens, cols, stream)`** — grid ceil(cols/128), 128.
- **`static_conv_slots(x_bf16, ld, cols, w, state_base, stride, slots_dev, bucket_slots, update_state, out, stream)`** — grid (ceil(cols/256), bucket_slots), 256.
- **`conv_state_commit_slots(x_bf16, ld, cols, state_base, stride, slots_dev, slot_accepted_dev, bucket_slots, stream)`** — аналогично.
- **`gate_inputs(rows, num_gates, tokens, gin_bf16, stream)`** — num_gates == 3 && h[1] == h[0] == h[2] → gate_inputs_shared_h_kernel (grid tokens); иначе gate_inputs_kernel (grid num_gates·tokens); 288 потоков.
- **`gate_apply(h, msg, f, g, norm_w, tokens, out_bf16, stream)`** — grid tokens, 288.
- **`block_residual_prefill(args, stream)`** — Paths{}.pdl = false; mix(args, paths, stream).
- **`widen_ids(in, tokens, out, negative_as, stream)`** — grid ceil(tokens/256), 256.
- **`put_rows(src_bf16, count, dst, stream)`** — grid count, 576.
- **`cast_bf16_to_f32(src_bf16, elems, dst, stream)`** — grid ceil(elems/256), 256.
- **`store_tap(x, tokens, out_bf16, out_stride, stream)`** — grid tokens, 576; out_stride ≥ k_h.
- **`head_logits(x_bf16, w, out, stream)`** — w.cols == k_h; grid ceil(rows/8), 256; dispatch_dense_format; fp8/int8 → scales required; int4 → group_elems == 128 + scales.
- **`quantize_act_fp8(x_bf16, rows, cols, out_fp8, out_scales, stream)`** — cols % 16 == 0; launch_quantize_act_8bit<true>(x, 1, rows, rows, cols, ...).
- **`quantize_mxfp8_rows(x_bf16, rows, rows_pad, cols, out_fp8, out_scales_linear, out_scales_swz, stream)`** — cols % 32 == 0; n_blks_pad/swz → (n_blks+3)&~3; grid_rows/swz → (rows_pad+127)&~127; grid (grid_rows, ceil(n_blks_pad/64)), 256.
- **`swizzle_nvfp4_scales_128x4(scales_flat, rows, cols, scales_swz, stream)`** — cols % 16 == 0; n_blks = cols>>4; k_sf_tiles; rows_pad = (rows+127)&~127; grid (rows_pad, ceil(n_blks_pad/256)), 256.
- **`quantize_bf16_to_nvfp4_swz` / `swiglu_quantize_bf16_to_nvfp4_swz`** — !SEPPIA_HAS_SM120A → CHECK(false) («binary built without sm_120a/sm_120f support»).
- **`quantize_act_int8(x_bf16, slots, slot_rows, slot_stride, cols, out_i8, out_scales, stream)`** — launch_quantize_act_8bit<false>.
- **`launch_quantize_act_8bit<IsFp8>(x, slots, slot_rows, slot_stride, cols, out_u4, out_scales, stream)`** — cols16 ≤ 16 → small (grid ceil(total_out/4), 64); ≤ 128 → fast<128>; ≤ 160 → fast<160>; ≤ 192 → fast<192>; ≤ 256 → fast<256>; ≤ 512 → fast<512>; иначе quantize_act_8bit_kernel (grid ceil(total_out/8), 256).
- **`scale_bf16_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols, stream)`** — vec_ok = cols/src_ld/dst_ld % 8 == 0 && src/dst/col_scales 16B; !vec_ok → scalar-ядро (grid (ceil(cols/256), rows), 256); vec: rows ≥ 64 && cols8 > 64 → multirow<128, 4> (grid (ceil(cols8/128), ceil(rows/4))); иначе scale_bf16_kernel<false> (grid (ceil(cols8/128), rows), 128).
- **`scale_bf16_rows_cols(y_bf16, ldy, row_scales, col_scales, rows, cols, stream)`** — → scale_bf16_unpad(y, ldy, y, ldy, ...).
- **`scale_wproj_bf16(proj_bf16, ldy, row_scales, row_stride, col_scales, rows, cols, stream)`** — scale_bf16_kernel<true> (grid (ceil(cols8/128), rows), 128); row_stride ≥ rows.

## src/kernels/dense/s8tc_fused.cu (1273 строки)

Fused s8tc-ядра: gated-mix, SiLU+Q8, SwiGLU+Q8 (split-K). `seppia::kernels::dense`.

### Device-хелпер
- **`emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk, lane)`** — gf = round_bf16(g_sum); uf = round_bf16(u_sum); bf = f32_to_bf16_bits((gf/(1+exp(−gf)))·uf); out_bf16[out_off] = bf; emit_q8_warp32(bf, ..., out_blk, lane).

### Ядра
- **`s8tc_gated_mix_kernel<Fmt, BT, Evict, MTile = BT·8>`** — `__launch_bounds__(256, 2)` (CUDA < 13); static_assert MTile ∈ 1..BT·8; m_off = blockIdx.y·MTile; loc_m = min(MTile, active_m − m_off); qblk = blockIdx.x; wid_dt = wid & 1; wid_s = wid >> 1; tiles_per_group = group_dim>>4; tile_idx = wid_s·tiles_per_group + qblk·2 + wid_dt; tp = w_tiles + tile_idx·n_blks·k_tb; q8_qs_sub/q8_ds_sub (сдвиг m_off); acc[BT][4]; `accumulate_s8tc_k_loop<Fmt, BT, Evict>`; SMEM s_acc[4][k_sm_m][32] (k_sm_m = min(MTile, 8)); lr0 = wid_dt·16 + gid; d0/d1 = qblk·32 + lr0/lr1; hc_dim = group_dim·4; grp_off = wid_s·group_dim; по bt: sig0..sig3 = sigmoid(round_bf16(acc[bt][0..3])); s_acc[wid_s][2gth][lr0/lr1] = sig·pdl_ldg_dep_bf16(xn + (m_off+lt)·hc_dim + grp_off); syncthreads; lt = m_base + wid < loc_m: mix = Σ s_acc[0..3][wid][lane]·0.25; out_bf16[gm·group_dim + d] = bf; tap_out; emit_q8_warp32; syncthreads между bt; pdl_trigger.
- **`s8tc_gated_mix_split_kernel<Fmt, SplitS, BT, IsM1, Evict>`** — `__launch_bounds__(512, BT ≥ 3 ? 1 : 2)`; SplitS ∈ {1, 4}; !IsM1 || BT == 1; k_groups_per_cta = 4/SplitS; k_k_warps = SplitS == 1 ? 2 : 8; k_m_slots = IsM1 ? 1 : 8; sp = blockIdx.y; wid_k = wid & (k_k_warps−1); wid_dt = SplitS == 4 ? wid>>3 : (wid>>1)&1; local_s = SplitS == 4 ? 0 : wid>>2; grp_s = sp·k_groups_per_cta + local_s; tile_idx = grp_s·tiles_per_group + qblk·2 + wid_dt; m_eff = IsM1 ? 1 : active_m; blk0 = wid_k·(8/k_k_warps); RawTile-загрузки (SplitS == 4: один fetch + mma_raw_tile_step; BT ≥ 2 || iq3: цикл 4 итераций; иначе 4 prefetch + 4 step); s_k[k_groups_per_cta][k_k_warps][k_m_slots][32]; **IsM1**: gth == 0 → s_k[local_s][wid_k][0][lr0/lr0+8] = acc[0][0]/[0][2]; syncthreads; SplitS == 4: wid != 0 → pdl_trigger + return; raw = Σ s_k[0][0..7][0][lane]; sig; mix = sig·xn[sp·gd + d]; __stcg(split_partial[(qblk·4+sp)·32 + lane]); splitk_arrive_last(split_done, qblk, 4); последний: mix = Σ __ldcg(pbase + 0/32/64/96); SplitS == 1: wid < k_groups_per_cta: raw = s_k[wid][0][0] + s_k[wid][1][0]; sig; s_k[wid][0][0][lane] = sig·xn; syncthreads; wid != 0 → return; mix = Σ s_k[0..3][0][0][lane]; bf = mix·0.25; out_bf16[d]; tap; emit_q8_warp32(qblk); pdl_trigger; **SplitS == 1, !IsM1**: по bt: s_k[local_s][wid_k][lt0/lt1][lr0/lr0+8] = acc[bt][0..3]; syncthreads; wid < 8 && gm < m_eff: g[ls] = sig(round_bf16(s_k[ls][0][wid][lane] + s_k[ls][1][wid][lane]))·xn[gm·hc_dim + ls·gd + d]; mix = Σ g[ls]·0.25; out/tap/emit_q8; **SplitS == 4, !IsM1**: s_k[0][wid_k][lt][lr]; wid < 8: raw = Σ s_k[0][0..7][wid][lane]; sig; mix = sig·xn[gm·hc_dim + sp·gd + d]; __stcg(split_partial[(qblk·4+sp)·step_stride + gm·32 + lane]); syncthreads; tid == 0 → s_last = splitk_arrive_last(split_done, qblk, 4); s_last == 0 → return; по gm (wid шаг 16): total = Σ __ldcg(pbase + k·step_stride); bf = total·0.25; out/tap/emit_q8.
- **`s8tc_silu_q8_fused_kernel<Fmt, BT, IsM1, Evict, Warps>`** — `__launch_bounds__(Warps·32, Warps == 16 ? (BT ≥ 3 ? 1 : 2) : 3)`; !IsM1 || BT == 1; Warps ∈ {8, 16}; tile_idx = blockIdx.x; bx = tile_idx>>1; sk = blockIdx.y; split_k = gridDim.y; single_tile = ((bx·2+1)·16 ≥ rows); row0 = tile_idx·16; blk0/blk1 = (sk·n_blks)/split_k .. ((sk+1)·n_blks)/split_k; blk_start = blk0 + wid; K-цикл: BT ≥ 2 && (iq3 || BT == 4 && K-форматы) → цикл blk += k_warps (fetch + mma_raw_tile_step); BT == 1 && !iq3 → 4/2/generic-варианты (prefetch r0..r3); иначе generic; **IsM1**: m1_use_dp4a → gth_reduce_sum; sm1[k_warps][16]; wid != 0 → pdl_trigger + return; lane < 16: s = Σ sm1[w][lane]; __stcg(split_partial[(tile_idx·split_k + sk)·16 + lane]); splitk_arrive_last(split_done, bx, arrivals); последний: r_base = bx·32; row = r_base + lane; ht = lane>>4; r16 = lane&15; rd_tile = bx·2 + ht; r_base < silu_rows: total = sum_splitk_partials_cg(p_base, split_k, 16); scaled = round_bf16(total)·pre_scale; sv = scaled/(1+exp(−scaled)); silu_bf16_out[row]; emit_q8_warp32(bx); иначе tail_out[lane] = tail_scale/(1+exp(−scaled)); **!IsM1**: sm[k_warps][16][8]; по bt: sm[wid][gid][2gth/2gth+1] = acc[bt][0..3]; sm[wid][gid+8][...] = acc[bt][2..3]; syncthreads; tid < loc_m·16: s = Σ_w sm[w][r16][mi]; __stcg(split_partial[(tile_idx·split_k + sk)·step_stride + gm·16 + r16]); syncthreads; tid == 0 → s_last = splitk_arrive_last(split_done, bx, arrivals); s_last == 0 → return; по gm (wid шаг k_warps): total = sum_splitk_partials_cg(p_base, split_k, step_stride); r_base < silu_rows: silu_bf16_out[gm·silu_rows + row]; emit_q8_warp32(gm·(silu_rows>>5) + bx); иначе tail_out[gm·tail_rows + lane].
- **`swiglu_k_pass<Fmt, BT, IsM1, Evict>(tp, q8_qs, q8_ds, n_blks, blk_start, blk1, active_m, lane, gid, gth, acc[BT][4])`** — обнуление acc; BT ≥ 2: цикл blk += 4 (fetch + mma_raw_tile_step); BT == 1: prefetch + цикл (cur/nxt) + хвостовой step.
- **`s8tc_swiglu_q8_kernel<Fmt, BT, IsM1, Evict>`** — `__launch_bounds__(256, BT ≥ 2 ? 2 : 3)`; !IsM1 || BT == 1; bx = blockIdx.x; sk = blockIdx.y; split_k = gridDim.y; half_tile = wid>>2; sub_w = wid&3; tile_idx = bx·2 + half_tile; blk0/blk1/blk_start = blk0 + sub_w; **BT == 1**: tp_g/tp_u; acc_g/acc_u; fetch cg/cu; pdl_wait; цикл blk += 4 (prefetch ng/nu; step g/u); **IsM1**: sm_g1/sm_u1[2][4][16]; gth == 0 → sm[half_tile][sub_w][gid/gid+8] = acc[0][0]/[0][2]; syncthreads; wid != 0 → return; ht = lane>>4; r16 = lane&15; g_sum/u_sum = Σ sm[ht][0..3][r16]; split_k > 1: __stcg(split_partial[bx·2·split_k + sk]·32 + lane, g_sum) и (+split_k·32, u_sum); splitk_arrive_last(split_done, bx, split_k); последний: g_sum/u_sum = Σ __ldcg(g_base/u_base + k·32); emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, bx·32+lane, q8_qs_out, q8_ds_out, bx, lane); **!IsM1, BT == 1**: sm_g/sm_u[2][4][16][8]; split_k == 1: wid < active_m: g_sum/u_sum = Σ sm[ht][0..3][r16][wid]; emit_swiglu_bf16_q8(out_off = wid·rows + bx·32+lane; out_blk = wid·(rows>>5) + bx); split_k > 1: tid < active_m·32: gs/us → __stcg(split_partial[(bx·2·split_k + sk)·slice_stride + mi·32 + lr] и +split_k·slice_stride); splitk_arrive_last; последний: wid < active_m: g_sum/u_sum = Σ __ldcg; emit; **BT ≥ 2**: sm[2][4][16][8] + sm_out[2][BT·8][32]; pass 0/1 (gate/up): swiglu_k_pass; по bt: sm[half_tile][sub_w][gid][2gth/2gth+1] = acc[bt][0..3]; sm[...][gid+8][...] = acc[bt][2..3]; syncthreads; tid < loc_m·32: val = Σ sm[ht][0..3][r16][mi]; split_k == 1 → sm_out[pass][gm][lr] = val; иначе __stcg(split_partial[(bx·2·split_k + sk + pass·split_k)·slice_stride + gm·32 + lr]); syncthreads; split_k > 1 → arrive_last; по gm (wid шаг 8): split_k == 1 → g_sum/u_sum = sm_out[0/1][gm][lane]; иначе Σ __ldcg(g_base/u_base + k·slice_stride); emit_swiglu_bf16_q8(out_off = gm·rows + bx·32+lane; out_blk = gm·(rows>>5) + bx).

### Лончеры
- `launch_gated_mix_split_one<Fmt, SplitS, BT, IsM1, Evict>(...)` — pdl_launch(s8tc_gated_mix_split_kernel, grid, 512, ...); SplitS == 4 → split_partial/split_done.
- `launch_gated_mix_split_bt<Fmt, SplitS, Evict>(...)` — m == 1 → <1, true>; ≤ 8 → <1, false>; ≤ 16 → <2, false>; ≤ 24 → <3, false>; иначе <4, false>.
- **`launch_s8tc_gated_mix_fmt<Fmt>(w, m, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, qs_o, ds_o, spec, sms, use_pdl, use_l2, stream)`** — n_blks = cols>>5; n_qblk = group_dim>>5; pdl = m ≤ k_max_batch_decode_m && use_pdl; split_s = 1; m ≤ k_max_batch_decode_m && split_partial/done != null && n_qblk ≤ k_q8_done_max_tiles && n_blks == 8 && sms > n_qblk && need = n_qblk·4·32·32 ≤ k_q8_partial_floats → split_s = 4; dispatch_evict: m ≤ k_max_batch_decode_m && n_blks == 8 → grid (n_qblk, split_s) → launch_gated_mix_split_bt<4 или 1>; m ≤ 8 → s8tc_gated_mix_kernel<1> (grid (n_qblk, 1), 256, pdl_launch); m ≤ 16 → <2>; иначе grid (n_qblk, ceil(m/16)) → <2> (обычный <<<>>>, без PDL).
- `launch_s8tc_silu_q8_one<Fmt, BT, IsM1, Evict, Warps>(...)` — pdl_launch(s8tc_silu_q8_fused_kernel, grid, Warps·32, ...).
- `launch_s8tc_silu_q8_bt<Fmt, BT, Evict>(..., use_16w, ...)` — use_16w → Warps = 16, иначе 8.
- **`launch_s8tc_silu_q8_fmt<Fmt>(w_bytes, rows, cols, m, grid, use_16w, ..., spec, use_pdl, use_l2, stream)`** — dispatch_evict; m == 1 → <1, true, k_ev, use_16w ? 16 : 8>; ≤ 8 → <1>; ≤ 16 → <2>; ≤ 24 → <3>; иначе <4>.
- `launch_s8tc_swiglu_q8_one<Fmt, BT, IsM1, Evict>(...)` — pdl_launch(s8tc_swiglu_q8_kernel, grid, 256, ...).
- **`launch_s8tc_swiglu_q8_fmt<Fmt>(wg, wu, rows, cols, m, grid, ..., emit_q8-указатели, use_pdl, use_l2, stream)`** — dispatch_evict; m == 1 → <1, true>; ≤ 8 → <1, false>; ≤ 16 → <2>; ≤ 24 → <3>; иначе <4>.

### detail-реализации
- **`s8tc_gated_mix_q8(w, m, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, q8_qs_out, q8_ds_out, spec, sms, use_pdl, use_l2, stream)`** — проверки (s8tc_16x32; groups == 4; group_dim % 32 == 0; rows == groups·group_dim; s8tc_supports_format); qs_o/ds_o = emit_q8 ? ... : null; dispatch_s8tc_fmt → launch_s8tc_gated_mix_fmt.
- **`s8tc_silu_q8_fused(w, m, q8_qs, q8_ds, split_partial, split_done, silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, spec, sms, use_pdl, use_l2, stream)`** — проверки (s8tc_16x32; формат поддерживается; rows/cols > 0; m ∈ 1..k_max_batch_decode_m; silu_rows % 32 == 0; tail_rows ∈ 0..32; silu_rows + tail_rows == rows); n_tiles = ceil(rows/16); row_pairs = ceil(rows/32); n_blks = cols>>5; split_partial/done != null && row_pairs ≤ k_q8_done_max_tiles; max_partial_tiles = k_q8_partial_floats/(32·16); max_sk = min(16, max(1, n_blks/16), max(1, max_partial_tiles/n_tiles)); target_ctas = 3·eff_sms; split_k = pick_s8tc_split_k(n_tiles, n_blks, max_sk, target_ctas); split_k == 1 && max_sk ≥ 2 → 2; use_16w = (n_blks/split_k ≥ 16) && (n_tiles·split_k ≤ 3·eff_sms); проверка n_tiles·split_k·m·16 ≤ k_q8_partial_floats; grid (n_tiles, split_k); dispatch_s8tc_fmt → launch_s8tc_silu_q8_fmt.
- **`s8tc_swiglu_q8(w_gate, w_up, m, q8_qs, q8_ds, split_partial, split_done, out_bf16, q8_qs_out, q8_ds_out, emit_q8, sms, use_pdl, use_l2, stream)`** — проверки (оба s8tc_16x32; одинаковый формат; supports; rows/cols > 0; m ∈ 1..k_max_batch_decode_m; rows % 32 == 0); row_pairs = rows>>5; max_partial_tiles = k_q8_partial_floats/(32·32); split_k = 1; row_pairs ≤ 64 && split_partial/done != null → max_sk = min(16, max(1, n_blks/4), max(1, max_partial_tiles/(2·row_pairs))); split_k = pick_s8tc_split_k(row_pairs, n_blks, max_sk, eff_sms); split_k == 1 && max_sk ≥ 2 → pick_wave_split_k; split_k > 1 → проверка row_pairs·2·split_k·m·32 ≤ k_q8_partial_floats; grid (row_pairs, split_k); dispatch_s8tc_fmt → launch_s8tc_swiglu_q8_fmt.

## src/kernels/dense/fp8_a16.cuh (1348 строк)

FP8-веса × BF16-активации (A16): GEMV/MMA/split-K ядра + output-эпилоги. `seppia::kernels::dense::fp8_a16` (заголовок; использует fp8_common.cuh).

### Хелперы
- `e4m3x2_word_to_f32x2(word, high)` — fp8x::e4m3x2_to_f32x2 (halfword).
- `warp_sum2(v0, v1, lane)` — upper16 = lane & 16; shfl-xor 16/8/4/2/1.
- `warp_sum4(v0..v3, lane)` — сначала upper16 (xor 16), затем upper8 (xor 8), затем 4/2/1.

### Структуры
- **`WeightView`** — `{w0, s0, w1, s1, row_map, rows, cols}`.
- **`StoreBf16<Kind>`** — `{dst, ld, act_clamp}`; store(row, token, v): add_residual → dst[off] = bf16(bf16_to_f32(dst[off]) + v); squared_relu_tanh → squared_relu_tanh_act(v, act_clamp); иначе bf16(v).
- **`StoreF32`** — `{dst, ld, round_to_bf16, logit_softcap}`; logit_softcap > 0 → tanh(round_bf16(v)/cap)·cap; round_to_bf16 → round_bf16(v).
- **`SwiGlu`** (k_pair = true) — `{dst, ld}`; store_pair(row, token, gate, up) = silu_f32(gate)·up.
- **`SiluTail`** — `{silu_dst, tail_dst, silu_rows, tail_rows, pre_scale = 1, tail_scale = 2}`; row < silu_rows → silu_f32(v·pre_scale); иначе tail → tail_scale·sigmoid(v·pre_scale).
- **`SigmoidGateAdd`** — `{dst, gate_logit, gate_stride, ld, dst_is_f32, gate_is_f32, add_to_dst}`; load_gate(token) = sigmoid(pdl_coherent(gate_logit)[token·gate_stride]); store: f32 → add_to_dst ? fmaf(g, v, out) : g·v; bf16 аналогично.
- **`GatedMix`** (k_gated_mix = true) — `{dst, xn, tap_out, tap_row_elems, tap_col_offset, group_dim}`; load_xn(d, token, stream_idx) = bf16(xn[(token·4 + stream_idx)·group_dim + d]); store_mix(d, token, sum) = bf16(0.25·sum) → dst + tap.
- **`ScaledResidualAdd<HasAdd, HasBias, DstIsF32, Streams = 4>`** — `{dst, stream_weights, rows, stream_count, add_bf16, add_gate_logit, add_gate_is_f32, bias_vec}`; store: HasAdd → g = sigmoid(logit); val = fmaf(g, add_v, v) (round_bf16 если bf16); HasBias → bias = ld_ro_weight_f32(bias_vec + row); по s: r = fmaf(sw[s], val, out[off]) (+ bias); DstIsF32 → f32; иначе bf16.

### Ядро `fp8_a16_gemv_kernel<RowWarps, RowsPerWarp, ValuesPerLane, KSplit, Evict, Output>`
- `__launch_bounds__(RowWarps·KSplit·32, (RowWarps·KSplit ≤ 4) ? 4 : 2)`; k_phase_elems = 32·ValuesPerLane; k_stored_per_warp = pair ? RowsPerWarp/2 : (gated ? 1 : RowsPerWarp); sm_red[KSplit][RowWarps][RowsPerWarp];
- row_warp = warp % RowWarps; k_slice = warp / RowWarps; out_row_begin = blockIdx.x·k_stored_per_cta + row_warp·k_stored_per_warp;
- total_phases = cols/k_phase_elems; p_beg/p_end = (total_phases·k_slice)/KSplit .. ((k_slice+1)·k_slice)/KSplit;
- w_ptrs/s_ptrs/row_valid: pair → (lr < half ? gate : up); gated → wr = lr·out_rows + d; иначе → row_map;
- load_phase: load_code_pack<Evict, ValuesPerLane>;
- цикл фаз: next_pack prefetch; accum_m1_codes<ValuesPerLane, RowsPerWarp>(cur_pack, act + col, acc0, acc1);
- редукция: RowsPerWarp == 4 → warp_sum4; gated && KSplit == 1 → sigmoid-путь (s = lane>>3; (lane&7)==0: xv = load_xn; sig = sigmoid(sum4·sc); shfl_down 8/16/24; lane == 0: mix = Σ sig·xv → store_mix); totals через shfl_sync;
- KSplit > 1: sm_red; k_slice != 0 → return; сумма по KSplit;
- выход: pair → store_pair(out_row_begin + lane, 0, gv·gs, uv·us); gated → store_mix; иначе store(row, 0, v·scale).

### `accum_m1_codes<Values, Rows>(codes[Rows], act_ptr, acc0[Rows], acc1[Rows])`
- Values == 8: act_words[4] из uint4; иначе act_words[8] из двух uint4;
- по pair: ax/ay = bf16_lo/hi_to_f32; по r: wf = e4m3x2_word_to_f32x2(codes[r].words[pair>>1], pair&1); acc0[r] = fma(wf.x, ax, acc0); acc1[r] = fma(wf.y, ay, acc1).

### `resolve_out_rows(output, w)` — k_gated_mix → group_dim; иначе w.rows.

### `Fp8KsplitSmem<KWarps, TokenMmas, SplitMode>`
- базовый (SplitMode = 0): k_tile_k = 64; k_group_k = KWarps·64; k_tile_tokens = TokenMmas·8; union { staging { codes[2][16][k_group_k]; acts[2][KWarps][k_tile_tokens·64] }; partial[KWarps·TokenMmas·32·4] };
- SplitMode = 2: + cluster_partial[1][TokenMmas][32]; SplitMode = 4: + cluster_partial[3][TokenMmas][32].

### Ядро `fp8_a16_ksplit_mma_kernel<KWarps, TokenMmas, Evict, Output, SplitMode>`
- `__launch_bounds__(KWarps·32, KWarps == 8 ? 2 : (TokenMmas ≤ 2 ? 4 : (TokenMmas == 3 ? 3 : 2)))`; k_cluster = (SplitMode == 2 || 4); k_splitk_out = (SplitMode == 1); KWarps ∈ {4, 8}; TokenMmas ∈ 1..4; static_assert KWarps == 4 || (TokenMmas ≤ 2 && SplitMode == 0);
- sm_90-early-return для cluster-режима; barrier.cluster.arrive.relaxed.aligned;
- sk/split_k: k_splitk_out → blockIdx.y/gridDim.y; k_cluster → %cluster_ctaid.x; bx = blockIdx.x/SplitMode;
- row0 = pair ? bx·8 : (gated ? bx·4 : bx·16); total_groups = cols/k_group_k; g_beg/g_end (split);
- resolve_row(local_r): pair → is_up = local_r ≥ 8, r = row0 + (local_r & 7); gated → grp = local_r>>2, d = row0 + (local_r&3), wr = grp·out_rows + d; иначе r = row0 + local_r (+ row_map);
- loader: item = lane + it·32; r = warp·k_rows_per_warp + item/k_chunks_per_row; chunk = item & (k_chunks_per_row−1);
- stage_codes(stage, group_k0): swz = chunk ^ (r & 7); cp_async16 (valid ? 16 : 0 байт);
- stage_acts(stage, group_k0, act_coh): k_items = k_tile_tokens·8; tok = item>>3; k8 = item&7; dst = act_sm[warp][tok·k_tile_k + shared_col_swizzle_64(tok, k8·8)]; src_tok = tok < active_m ? tok : 0; cp_async_ca16_zfill (16/0);
- multiply_group(stage): k_step (4): code_col = k_step·16 + lid·2; load_pair(r, c): chunk = (warp_k0 + c)>>4; off = (chunk ^ (r&7))·16 + (c&15); a[4] = e4m3x2_to_bf16x2 ×4 (gid/gid+8 × code/code+8); по tm: ldmatrix_x2(b, act_sm[warp][row·k_tile_k + swizzle]); mma_m16n8k16_bf16(acc[tm], a, b[0], b[1]);
- конвейер: stage_codes(0) → pdl_wait_fenced → stage_acts(0) → commit; цикл gi: cp_async_wait<0>; syncthreads; next_stage prefetch (codes + acts) + commit; multiply_group(cur_stage);
- редукция: partial = shared.partial; нечётные варпы → float4(acc); syncthreads; чётные: += partial(warp+1); warp != 0 → запись обратно; syncthreads;
- k_cluster: barrier.cluster.wait.acquire; warp == 0: sum по sp = 2..KWarps шаг 2; sk > 0 → mapa.shared::cluster + st.shared::cluster.v4.f32 (cluster_partial[sk−1][tm][lane]); barrier.cluster.arrive.release + wait.acquire; sk != 0 || warp != 0 → return; warp 0: += cluster_partial[c][tm][lane];
- k_splitk_out: dst_tile = split_partial + (bx·split_k + sk)·TokenMmas·128; запись dst_tile[t0·16 + gid (+1, +8)] = sum.x/y/z/w; pdl_launch_dependents;
- финал (warp 0): top_s_ptr/bot_s_ptr = resolve_row(gid/gid+8); top_scale/bot_scale; по tm: s0..s3 (+= partial sp = 2..KWarps); tok0 = tm·8 + 2·lid; pair → store_pair(row0+gid, tok0/tok0+1, s0/s1·top_scale, s2/s3·bot_scale); gated → d = row0 + (gid&3); s_top = gid>>2; s_bot = s_top+2; p_tok0 = fma(sigmoid(s0·top_scale), load_xn(d, tok0, s_top), 0) + fma(sigmoid(s2·bot_scale), load_xn(d, tok0, s_bot), ...); partner0 = shfl_xor(p_tok0, 16); gid < 4 && top_ok → store_mix(d, tok0, p_tok0 + partner0); аналогично tok0+1; иначе → store(row0+gid, tok0, s0·top_scale) + store(row0+gid+8, tok0, s2·bot_scale) и tok0+1.

### Ядро `fp8_a16_splitk_reduce_kernel<TokenMmas, Output>`
- `__launch_bounds__(128, 4)`; bx = blockIdx.x; tile_stride = TokenMmas·128; tile_base = pdl_coherent(split_partial) + bx·split_k·tile_stride; pdl_wait;
- pair: total_items = 8·active_m; idx = tid..step 128: tok = idx>>3; r_loc = idx&7; gs/us = Σ_sk p[g_off/u_off]; store_pair(r, tok, gs·s0[r], us·s1[r]);
- gated: total_items = 4·active_m; по s: off = tok·16 + s·4 + d_loc; sum = Σ_sk; mix = fma(sigmoid(sum·sc), load_xn(d, tok, s), mix); store_mix;
- иначе: total_items = 16·active_m; wr = row_map ? ... : r; sum = Σ_sk; store(r, tok, sum·s0[wr]);
- pdl_launch_dependents.

### Ядро `fp8_a16_simt_fallback_kernel<Output>`
- `__launch_bounds__(128, 4)`; r = blockIdx.x·4 + warp; pdl_wait; col_pairs = cols>>2; по tok:
- pair: wg/wu; ag/au; c4 = lane..col_pairs step 32: gword/uword/x2; e4m3x2 ×4; FMA-цепочка; warp_sum2; shfl 0/16; lane == 0 → store_pair;
- gated: acc[4]; по s: ws = w0 + (s·out_rows + r)·row_bytes; warp_sum4; shfl 0/8/16/24; lane == 0: mix = Σ fma(sigmoid(v[s]·sc), load_xn(r, tok, s)); store_mix;
- иначе: wrp = w0 + wr·row_bytes; a = FMA-цепочка; warp_reduce_sum; lane == 0 → store;
- pdl_launch_dependents.

### Планирование split-K
- **`SplitKPlan`** — `{kwarps = 4, split_mode = 0, sk = 1}`.
- **`pick_split_k_plan(out_rows, cols, m, sms, has_clusters, pair_rows, gated_mix)`** — cols < 512 || cols % 256 != 0 → {}; row_tiles = pair ? ceil/8 : (gated ? ceil/4 : ceil/16); target = sms ?: 128; row_tiles ≤ 0 || ≥ target → {}; tm = ceil(m/8); row_tiles·2 ≥ target && tm ≤ 2 && cols % 512 == 0 → {8, 0, 1}; has_clusters && tm ≤ 2: row_tiles·2 < target && total_groups ≥ 4 → {4, 4, 4}; total_groups ≥ 2 → {4, 2, 2}; иначе {}; max_sk = min(total_groups, 16); sk — степень двойки пока row_tiles·sk < target; sk ≤ 1 → {}; {4, 1, sk}.
- **`split_k_bytes(out_rows, cols, m, sms, pair_rows, gated_mix, has_clusters)`** — m ≤ 1 || m > k_fp8_a16_max_m → 0; plan.split_mode != 1 || sk ≤ 1 → 0; floats = row_tiles·sk·token_mmas·128; align_up(·4, 256).
- `note_fallback_once(reason)` — perf::state().note("fp8_a16_fallback", reason).

### Лончеры
- **`launch_m1_evict<Evict, Output>(x, w, out_rows, output, sms, use_pdl, stream)`** — gated: k_rw = 4 → grid ceil(out_rows/4), fp8_a16_gemv_kernel<4, 4, 8, 1>; pair: cols ≥ 2048 && out_rows ≤ target·4 && cols % 1024 == 0 → <2, 2, 8, 4> grid ceil(out_rows/2); иначе <4, 4, 8, 1> grid ceil(out_rows/8); иначе: cols ≥ 2048 && out_rows ≤ target·2 && cols % 2048 == 0 → <1, 1, 8, 8> grid out_rows; cols ≥ 1024 && out_rows ≤ target·4 && cols % 1024 == 0 → <2, 2, 8, 4>; иначе <4, 2, 8, 1> grid ceil(out_rows/8).
- **`launch_cluster_mma<TokenMmas, Evict, Output, ClusterK>`** — cudaLaunchKernelEx: grid = row_tiles·ClusterK, block = 128, ClusterDimension = {ClusterK, 1, 1} (+ ProgrammaticStreamSerialization если use_pdl); fp8_a16_ksplit_mma_kernel<4, TokenMmas, Evict, Output, ClusterK>.
- **`launch_mma_tm_evict<TokenMmas, Evict, Output>`** — row_tiles; plan = pick_split_k_plan; split_mode == 4 → launch_cluster_mma<..., 4>; == 2 → <..., 2>; == 1 && sk > 1: need = split_k_bytes; ws.scratch == null || < need → note_fallback_once("splitk_workspace_too_small") + plan = {}; всё ещё == 1 && sk > 1 → pdl_launch(ksplit_mma<4, TM, Evict, Output, 1>, grid (row_tiles, sk)) + pdl_launch(splitk_reduce<TM, Output>, grid row_tiles); TokenMmas ≤ 2 && plan.kwarps == 8 && cols % 512 == 0 → ksplit_mma<8, TM, ...> (256 потоков); иначе ksplit_mma<4, TM, ...> (128).
- **`launch_mma_evict<Evict, Output>`** — tm = ceil(m/8) → launch_mma_tm_evict<1/2/3/4>.
- **`launch_epilogue<Output>(x, m, w, out_rows, output, ws, facts, paths, stream)`** — проверки (x/w0/s0 non-null; out_rows > 0; cols > 0; cols % 16 == 0; m ∈ 1..k_fp8_a16_max_m; pair → w1/s1 non-null); use_pdl/use_l2; aligned = is_aligned_16(x) && is_aligned_16(w0) && (!pair || is_aligned_16(w1)); !aligned || cols % 256 != 0 → note_fallback_once("unaligned_ptr_simt"/"cols_not_mod256_simt") + fp8_a16_simt_fallback_kernel (grid ceil(out_rows/4), 128); m == 1 → launch_m1_evict (Evict::first/none); иначе → launch_mma_evict (Evict::first/none).

## src/kernels/dense/mx_decode.cu (1867 строк)

Block-scaled форматы (mxfp8/mxfp8_block32/fp8_block/nvfp4/bf16): GEMV m=1, narrow m∈2..4, split-K MMA, fallback m≤8. `seppia::kernels::dense`.

### Хелперы
- `is_mx_decode_format(fmt)` — mxfp8/mxfp8_block32/fp8_block/nvfp4/bf16.
- `select_u16_from_u2(lo, hi, gth)` — (gth & 2) ? hi : lo; (gth & 1) ? >>16 : &0xFFFF.
- `swiglu_bf16_from_f32(g, u)` — g_bf/u_bf = bf16(rn(g/u)); bf16(silu_f32(g_bf)·u_bf).
- **`load_block_scale<k_fmt>(scales, row, rows, n_blks, n_k128, blk)`** — row ≥ rows → 0; mxfp8: sc_row = row, ue8m0_scale_f32(u8 @ sc_row·n_blks + blk); mxfp8_block32: sc_row = row>>5; fp8_block: f32 @ (row>>7)·n_k128 + (blk>>2); nvfp4: e4m3_scale_f32(u8 @ row·n_blks + blk); bf16 → 1.0.
- **`load_block_scale_pair<k_fmt>(scales, row, valid, n_blks, n_k128, blk0, s0, s1)`** — !valid → 0/0; mxfp8: u16 packed → s0/s1 (lower/upper byte); fp8_block: s0 = s1 = sv; иначе 1.0/1.0.
- `mx_e4m3x2_to_f32x2(word, high)` — halfword → e4m3x2_to_f32x2.
- **`MxPack<k_fmt, Values>`** — k_words = nvfp4 ? Values/8 : Values/4; words[k_words]; static_assert Values ∈ {8, 16}.
- **`load_mx_pack<k_fmt, E, Values>(ptr, wpol)`** — nvfp4: Values == 8 → ld_stream_u32; иначе ld_stream_u2_256b; иначе load_code_pack<E, Values>.
- **`accum_mx_m1<k_fmt, Values, Slots>(codes[Slots], scales[Slots], act_ptr, acc0[Slots], acc1[Slots])`** — act_words[Values/2] (uint4 ×1/×2); nvfp4: по w/s: bf16x2_from_e2m1x4 → d0/d1 = fma(bf16_lo/hi); иначе: по pair: wf = mx_e4m3x2_to_f32x2(words[pair>>1], pair&1); d0 = fma(wf.x, ax, d0); d1 = fma(wf.y, ay, d1); финал: acc0[s] = fma(d0[s], scales[s], acc0[s]); acc1 аналогично.
- `store_mx_bf16(dst, off, v, epi)` — add_residual → bf16(f32(dst[off]) + v); squared_relu_tanh → squared_relu_tanh_act(v, act_clamp); иначе bf16(v).
- `swz_narrow_u4(v, values_per_lane)` — (values_per_lane == 16) ? v ^ ((v>>3)&1) : v.
- **`accum_mx_narrow<k_fmt, Values, Slots, UseSmem>(codes[Slots], scales[Slots], s_x, x_phase, cols, active_m, lane, acc[Slots][4])`** — k_chunks = Values/8; по ch: u4_idx = swz_narrow_u4(lane·k_chunks + ch, Values); wf[Slots][8] (nvfp4: bf16x2_from_e2m1x4; иначе e4m3x2 ×4); по t < active_m: xv = UseSmem ? s_x[t][u4_idx] : pdl_load_gpu_relaxed_u4(x_phase + t·cols + lane·Values + ch·8); a0..a7 = bf16_lo/hi; по s: 8 FMA в d[s][t]; финал: acc[s][t] = fma(d[s][t], scales[s], acc[s][t]).
- `shfl_e4m3_bf16x2(u, src_lane, gth)` — shfl u.x/u.y → e4m3x2_to_bf16x2(select_u16_from_u2(lo, hi, gth)).
- **`mma_mx_block32<k_fmt, E>(w_data, w_scales, rows, cols, n_blks, r0, r1, blk, gid, gth, has_hi, b_lo0, b_lo1, b_hi0, b_hi1, acc[4])`** — bf16: a_lo[4]/a_hi[4] из ld_stream_u32 (r0/r1, k_base>>1 + gth/+4/+8/+12); mma_m16n8k16_bf16(acc, a_lo, b_lo0, b_lo1) (+ a_hi если has_hi); nvfp4: u0/u1 = ld_stream_u32 (col_u32 = blk·4 + gth); mma_nvfp4_half(lane_off, sc_blk, b0, b1): w00/w01/w10/w11 = shfl(u0/u1, base_lane + lane_off (+1)); packed = (w00>>shift)&0xFF | (w01<<8) | (w10<<16) | (w11<<24); bf16x2_from_e2m1x4; a[4] = {bf2[0], bf2[2], bf2[1], bf2[3]}; t_acc = mma; s0/s1 = load_block_scale; acc[i] = fma(t_acc[i], s, acc[i]); вызовы: mma_nvfp4_half(0, blk·2, b_lo0, b_lo1) + (has_hi) (2, blk·2+1, b_hi0, b_hi1); иначе (fp8-семейство): u0/u1 = ld_stream_u2_256b (col_off = k_base + gth·8); a_lo[4] = shfl_e4m3_bf16x2(u0/u1, base_lane + 0/1, gth); t_acc = mma (+ a_hi если has_hi); s0/s1 = load_block_scale; acc = fma.
- `load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo[2], b_hi[2])` — gid < m: xr = x_u32 + gid·(cols>>1) + blk·16; b_lo[0] = pdl_load_gpu_relaxed_u32(xr + gth); b_lo[1] = (+4 + gth); b_hi[0/1] = has_hi ? (+8/+12 + gth) : 0; иначе 0.
- `reduce_4chain(s_red[4][16][8], r_loc, col_m)` — (v0 + v2) + (v1 + v3) (__fadd_rn).

### Ядра
- **`mx_gemv_m1_kernel<k_fmt, RowWarps, RowsPerWarp, ValuesPerLane, KSplit, E, k_pair>`** — `__launch_bounds__(RowWarps·KSplit·32, (RowWarps·KSplit ≤ 4) ? 4 : 2)`; k_slots = k_pair ? RowsPerWarp·2 : RowsPerWarp; k_phase_elems = 32·ValuesPerLane; k_blks_per_phase = nvfp4 ? phase/16 : phase/32; k_lane_blk_shift = nvfp4 ? (VPL==16 ? 0 : 1) : (VPL==16 ? 1 : 2); sm_red[KSplit][RowWarps][k_slots]; row_warp = warp % RowWarps; k_slice = warp / RowWarps; out_row_begin = blockIdx.x·k_rows_per_cta + row_warp·RowsPerWarp; total_phases = cols/k_phase_elems; p_beg/p_end; n_blks = nvfp4 ? cols>>4 : cols>>5; n_k128 = ceil(cols/128); row_bytes = nvfp4 ? cols>>1 : cols; w_ptrs/s_bases/s_rows/row_valid (pair: is_up = s ≥ RowsPerWarp); load_phase: elem_off = phase·k_phase_elems + lane·VPL; col_off = nvfp4 ? >>1 : =; blk = phase·k_blks_per_phase + (lane >> k_lane_blk_shift); load_mx_pack + load_block_scale; acc0/acc1; цикл фаз (prefetch next); totals[s] = warp_reduce_sum(acc0+acc1); KSplit > 1 → sm_red + сумма; выход: lane < RowsPerWarp: pair → swiglu_bf16_from_f32(gv, uv) (nvfp4: ×gs0/gs1); иначе store_mx_bf16(out_bf16, r, v, epi).
- **`mx_gemv_narrow_kernel<k_fmt, RowWarps, ValuesPerLane, KSplit, E, k_pair>`** — `__launch_bounds__(128, 4)`; static_assert RowWarps·KSplit == 4; k_use_smem = RowWarps > 1; k_slots = pair ? 2 : 1; s_x[KSplit][4][k_phase_u4] (align 16); sm_red[KSplit][RowWarps][k_slots][4]; out_row = blockIdx.x·RowWarps + row_warp; valid = out_row < rows; load_phase (аналог m1); k_use_smem: цикл фаз: stage s_x (slice_tid = row_warp·32 + lane; idx = slice_tid..active_m·k_phase_u4 шаг k_slice_threads; tok = idx>>k_phase_u4_shift; v = idx&(k_phase_u4−1); sv = swz_narrow_u4(v, VPL); s_x[k_slice][tok][sv] = pdl_load_gpu_relaxed_u4(x + tok·cols + phase_col + v·8)); syncthreads; accum_mx_narrow<..., true>; syncthreads; иначе accum_mx_narrow<..., false> (pdl_coherent); totals[s][t] = t < active_m ? warp_reduce_sum(acc[s][t]) : 0; KSplit > 1 → sm_red; выход: lane < active_m && valid: pair → out_bf16[lane·rows + out_row] = swiglu(gv, uv); иначе store_mx_bf16(out_bf16, lane·rows + out_row, v, epi).
- **`mx_ksplit_mma_kernel<k_fmt, E, k_pair, SplitKOut, k_m_tiles, k_mw>`** — `__launch_bounds__(128, k_m_tiles == 8 ? 2 : 4)`; static_assert k_m_tiles ∈ {1,2,4,8}; k_mw ∈ {1, 2 && !pair && tiles ≤ 2}; k_warps = 4; k_tile_k = 64; k_group_k = 256; k_group_bytes = nvfp4 ? 128 : 256; k_chunks_per_row = k_group_bytes/16; k_iters_per_tile = nvfp4 ? 1 : 2; k_rows_per_warp = 4; k_act_stages = k_m_tiles == 8 ? 1 : 2; k_tile_rows = 16·k_mw; k_acc_tiles = k_mw·k_m_tiles; SharedStorage union { staging { codes[2][k_tile_rows][k_group_bytes]; acts[k_act_stages][4][k_m_tiles·8·64] }; partial[k_acc_tiles][(4−1)·32·4] }; static_assert ≤ 49152; row0 = pair ? bx·8 : bx·k_tile_rows; total_groups = cols/256; g_beg/g_end (SplitKOut); active_m_pad8; loader_w/loader_valid/loader_row (item = lane + it·32; lr = warp·4 + item/k_chunks_per_row; is_up = pair && lr ≥ 8; r = row0 + (pair ? lr&7 : mw_i·16 + lr)); stage_codes: swz = chunk ^ (lr & 7); cp_async16 (valid ? 16 : 0); stage_acts: n_items = active_m_pad8·8; tok = item>>3; k8 = item&7; dst = act_sm[warp][tok·64 + shared_col_swizzle_64(tok, k8·8)]; cp_async16 (tok < active_m ? 16 : 0); r0_idx/r1_idx (row_map); load_nvfp4_scales: blk0 = (group_k0 + warp_k0)>>4; sc0/sc1 = ld_stream_u32 (r0_ok/r1_ok); multiply_group: nvfp4 → по k_step (4): swz_off = (((byte_base>>4) ^ (gid&7))·16) + (byte_base&15) + lid; packed = code_sm[sm_r0][swz_off] | <<8 | [sm_r0+8][swz_off]<<16 | [sm_r0+8][swz_off+4]<<24; bf16x2_from_e2m1x4; a[4] = {bf2[0], bf2[2], bf2[1], bf2[3]}; sa/sb = e4m3_scale_f32(sc_pack >> k_step·8); по mt < active_m: t_acc = mma_m16n8k16_bf16; accum_scaled; иначе (fp8-семейство) → load_block_scale_pair ×2; по blk_i (2): по sub (2): a[4] = e4m3x2_to_bf16x2(load_pair) ×4; по mt: mma; sa/sb = s0_0/s0_1; accum_scaled; конвейер: stage_codes(0) → pdl_wait_fenced → pdl_launch_dependents → stage_acts(0) + commit + (nvfp4) load_nvfp4_scales; цикл gi: cp_async_wait<0> + syncthreads; k_act_stages == 2 → next_stage prefetch (codes+acts+commit+scales) + multiply_group(cur, cur); иначе multiply_group(cur, 0) + (gi+1 < n) stage_acts(0, next) + commit; sc0_cur = sc0_next; редукция: warp != 0 → partial; syncthreads; warp == 0: s0..s3 = acc + p1/p2/p3; nvfp4 → ×gs0/gs_hi; SplitKOut → dst_tile[tok0·k_tile_rows + r_base + gid (+8)] = s; pair → out_bf16[tok0·rows + out_r0] = swiglu(s0, s2); иначе emit_tok (store_mx_bf16 r0/r1).
- **`mx_splitk_reduce_kernel<k_pair, k_mw>`** — `__launch_bounds__(128, 4)`; k_tile_rows = 16·k_mw; pdl_wait + pdl_launch_dependents; tile_base = split_partial + bx·split_k·tile_floats; pair: total_items = 8·active_m; tok = idx>>3; r_loc = idx&7; gs/us = Σ_sk pdl_load_gpu_relaxed_f32(p + g_off/u_off); out_bf16[tok·rows + r] = swiglu(gs, us); иначе: k_row_shift = k_mw == 2 ? 5 : 4; total_items = k_tile_rows·active_m; sum = split_k == 2 ? p0 + p0 + tile_floats : цикл; store_mx_bf16(out_bf16, tok·rows + r, sum, epi).
- **`mx_decode_bf16_kernel<k_fmt, k_wpb, E>`** — `__launch_bounds__(k_wpb·32)`; k_tiles = k_wpb/4; s_red[k_tiles][4][16][8]; tile_in_cta = warp>>2; kw = warp&3; row0 = (blockIdx.x·k_tiles + tile_in_cta)·16; pdl_wait; r0 = row0 + gid; r1 = r0 + 8; n_blks = ceil(cols/32); acc[4]; row0 < rows: по blk = kw..n_blks шаг 4: has_hi = blk·32 + 16 < cols; load_x_block32; mma_mx_block32; s_red[tile_in_cta][kw][gid][c0/c1] = acc[0..3]; syncthreads; kw == 0 && row0 < rows: emit(r_loc, row_idx, col_m): v = reduce_4chain(s_red[tile_in_cta], r_loc, col_m); nvfp4 → ×gs; store_mx_bf16(out_bf16, col_m·rows + row_idx, v, epi); r0/r1 × c0/c1; pdl_trigger.
- **`mx_decode_gate_up_bf16_kernel<k_fmt, k_wpb, E>`** — аналогично + s_gate/s_up; два прохода (gate/up); emit: gv/uv = reduce_4chain ×2; nvfp4 → ×gs_g/gs_u; out_bf16[col_m·rows + row_idx] = swiglu_bf16_from_f32(gv, uv).

### Планирование
- **`pick_mx_wpb(rows, sms)`** — n_tiles16 = ceil(rows/16); sm_count = sms ?: 1; n_tiles16 ≥ 8·sm_count → 32; ≥ 4·sm_count && ≥ 48 → 16; иначе 8.
- **`MxKsplitPlan`** — `{m_tiles = 1, mw = 1, row_ctas = 0, split_k = 1}`.
- **`MxMmaPlan`** — `{path = MxMmaPath::none, ksplit = {}}`.
- **`pick_mx_m_tiles(m)`** — ≤ 8 → 1; ≤ 16 → 2; ≤ 32 → 4; иначе 8.
- **`pick_mx_split_k(row_ctas, cols, sms)`** — row_ctas ≤ 0 || cols < 512 || cols % 256 != 0 → 1; sm_count = sms ?: 128; row_ctas ≥ 4·sm_count → 1; total_groups = cols>>8; max_sk = row_ctas ≥ sm_count ? min(total_groups/8, 4) : min({total_groups/2, 2·sm_count/row_ctas, 16}); best_sk = 1; best_cost = ceil(row_ctas/sm_count)·total_groups; по sk = 2..max_sk: waves = ceil(row_ctas·sk/sm_count); g_per_sk = ceil(total_groups/sk); cost = waves·g_per_sk; cost·100 < best_cost·90 → best; возврат best_sk.
- **`plan_mx_ksplit(rows, cols, m, sms, pair_rows)`** — m ≤ 0 || m > k_mx_mma_max_m → {}; m_tiles = pick_mx_m_tiles(m); mw = (m_tiles ≤ 2 && !pair_rows && rows ≥ 32) ? 2 : 1; mw == 2: ctas_mw2 = ceil(rows/32); ctas_mw2·2 < 3·sm_count && pick_mx_split_k(ctas_mw2, cols, sms) == 1 → mw = 1; row_tile_rows = pair ? 8 : 16·mw; row_ctas = ceil(rows/row_tile_rows); split_k = pick_mx_split_k(row_ctas, cols, sms).
- **`mx_splitk_partial_bytes(row_ctas, sk, mw, m)`** — m_pad8 = align_up(m, 8); tile_floats = 16·mw·m_pad8; floats = row_ctas·sk·tile_floats; align_up(·4, 256).
- **`can_fast_mx_weight(w)`** — bf16 || cols % 256 != 0 → false; scale_mask = (fp8_block || nvfp4) ? 3 : 1; is_aligned_16(data) && (scales & mask) == 0.
- **`use_mx_narrow_path(fmt, rows, cols, m, sms)`** — m < 2 || m > 4 || cols < 256 || cols % 256 != 0 → false; row_tiles16 = ceil(rows/16); target = sms ?: 128; nvfp4 → row_tiles16 < target && m ≤ 3; иначе row_tiles16 ≤ target.
- **`plan_mx_mma(w, m, facts, paths, pair_rows, w_up = null, x_aligned16 = true)`** — cc < 80 || m ≤ 0 || m > k_mx_mma_max_m → {}; !is_mx_decode_format → {}; layout != row_major || data == null → {}; row_map && (pair || bf16) → {}; rows/cols ≤ 0 || cols % 16 != 0 → {}; data & 7 → {}; bf16: dense_m1 != tensor_core || m > k_max_decode_m → {}; path = fallback_m8; dense_m1 == cuda_core → {}; scales == null → {}; mxfp8 && cols % 32 != 0 → {}; fast_ok = x_aligned16 && can_fast_mx_weight(w) && (!w_up || can_fast_mx_weight(*w_up)); !fast_ok: row_map == null && m ≤ k_max_decode_m → fallback_m8; return {}; row_map → ksplit_mma (plan_mx_ksplit, m == 1 → split_k = 1); m == 1 → gemv_m1; use_mx_narrow_path → narrow; иначе ksplit_mma.

### Лончеры
- `launch_mx_m1_cfg<k_fmt, RowWarps, RowsPerWarp, ValuesPerLane, KSplit, E, k_pair>` — grid = ceil(rows/(RowWarps·RowsPerWarp)); mx_gemv_m1_kernel (RowWarps·KSplit·32 потоков).
- **`launch_mx_m1_vals<k_fmt, ValuesPerLane, E, k_pair>`** — total_phases = cols/(32·VPL); rows ≤ 512 && phases % 8 == 0 → <1, 1, VPL, 8>; rows ≤ 512 && phases % 4 == 0 → <1, 1, VPL, 4>; k_rpw = pair ? 1 : 2; rows ≤ 2048 && phases % 2 == 0 → <2, k_rpw, VPL, 2>; rows ≤ 2048 → <4, 1, VPL, 1>; иначе → <4, k_rpw, VPL, 1>.
- `launch_mx_narrow_cfg<k_fmt, RowWarps, ValuesPerLane, KSplit, E, k_pair>` — grid = ceil(rows/RowWarps); mx_gemv_narrow_kernel (128).
- **`launch_mx_narrow_vals<k_fmt, ValuesPerLane, E, k_pair>(..., sms, ...)`** — target = 2·sms ?: 256; rows ≤ 2·target && phases % 4 == 0 → <1, VPL, 4>; rows ≤ 4·target && phases % 2 == 0 → <2, VPL, 2>; иначе → <4, VPL, 1>.
- **`MxLaunchArgs`** — `{x_bf16, m, w0, w1, out, ws (MxMmaWorkspace), plan, epi, sms, use_pdl, stream}`.
- **`launch_mx_ksplit_cfg<k_fmt, E, k_pair, k_m_tiles, k_mw>(a)`** — sk = ws.scratch ? ks.split_k : 1; sk > 1 && scratch_bytes < mx_splitk_partial_bytes → perf note "mx_mma_splitk_ws_small" + sk = 1; sk > 1 → pdl_launch(mx_ksplit_mma_kernel<..., true, tiles, mw>, grid (row_ctas, sk)) + pdl_launch(mx_splitk_reduce_kernel<k_pair, mw>, grid row_ctas); иначе mx_ksplit_mma_kernel<..., false, tiles, mw> grid row_ctas.
- **`launch_mx_ksplit<k_fmt, E, k_pair>(a)`** — !k_pair && mw == 2 → <1, 2> / <2, 2>; switch m_tiles: 1/2/4/8 → <tiles, 1>; default CHECK(false).
- **`launch_mx_single<k_fmt, E>(x_u32, m, w, out, epi, wpb, use_pdl, stream)`** — wpb == 32 → grid (n_tiles16+7)>>3, 1024; 16 → (n_tiles16+3)>>2, 512; иначе (n_tiles16+1)>>1, 256; mx_decode_bf16_kernel.
- **`launch_mx_pair<k_fmt, E>(...)`** — аналогично mx_decode_gate_up_bf16_kernel.
- **`dispatch_mx_evict_impl<k_fmt, k_pair, E>(a)`** — switch plan.path: gemv_m1 → !bf16: cols % 512 == 0 ? launch_mx_m1_vals<16> : <8>; bf16 → CHECK(false); narrow → аналогично <16>/<8>; ksplit_mma → !bf16 → launch_mx_ksplit; fallback_m8 → m ≤ k_max_decode_m; wpb = pick_mx_wpb(w0.rows, sms); pair → launch_mx_pair; иначе launch_mx_single; none → CHECK(false).
- `dispatch_mx_evict<k_fmt, k_pair>(a, use_l2)` — Evict::first/none.
- `dispatch_mx_fmt_typed<k_pair>(a, use_l2)` — switch w0->format: mxfp8/mxfp8_block32/fp8_block/nvfp4/bf16 → dispatch_mx_evict; default CHECK(false).

### Публичные функции
- **`pick_mx_mma_path(w, m, facts, paths, pair_rows)`** → plan_mx_mma(...).path.
- **`supports_mx_mma(w, m, facts, paths)`** — path != none (pair_rows = false).
- **`supports_mx_mma_pair(w_gate, w_up, m, facts, paths)`** — форматы/rows/cols равны + оба path != none (pair_rows = true).
- **`mx_mma_scratch_bytes(rows, cols, m, facts, pair_rows)`** — m ≤ 1 || m > k_mx_mma_max_m || rows ≤ 0 || cols < 512 || cols % 256 != 0 → 0; ks = plan_mx_ksplit; split_k ≤ 1 → 0; mx_splitk_partial_bytes(row_ctas, split_k, mw, m).
- **`mx_mma_bf16(x_bf16, m, w, out_bf16, facts, paths, stream, ws, epi)`** — проверки; plan = plan_mx_mma(w, m, facts, paths, false, null, is_aligned_16(x)); path != none; validate_dense(w, cols, true); use_l2; MxLaunchArgs; dispatch_mx_fmt_typed<false>.
- **`mx_mma_gate_up_bf16(x_bf16, m, w_gate, w_up, out_bf16, facts, paths, stream, ws)`** — supports_mx_mma_pair; plan = plan_mx_mma(w_gate, ..., true, &w_up, aligned); validate_dense ×2; dispatch_mx_fmt_typed<true>.

## src/kernels/moe/up_120a.cu (33 строки)

Тонкая обёртка sm_120a: `SEPPIA_MOE_KERNEL_NS = sm120a` + include `up_fast.cuh`.

- **`detail::up_120a(x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl, shape, stream, delta_gu)`** — dispatch_tile_spec(shape) → dispatch_bool(shape.softcap_act) → dispatch_fast_fmt(expert.w13_format) → `launch_up_fast_impl<D::k_h, D::k_i, D::k_experts, fmt, softcap>`(x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl, stream, delta_gu, shape.swiglu_limit).

## src/kernels/moe/down_120a.cu (35 строк)

Обёртка sm_120a: `SEPPIA_MOE_KERNEL_NS = sm120a` + include `down_fast_mma.cuh`.

- **`detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, evict_first, enable_pdl, shape, stream)`** — use_tree = tree_mask != null && m > 1; dispatch_tile_spec → dispatch_bool(use_tree) → dispatch_fast_fmt(expert.w2_format) → `launch_down_fast_impl<D::k_h, D::k_i, D::k_experts, fmt, tree>`(...).

## src/kernels/moe/nvfp4_decode.h (59 строк)

Публичные объявления NVFP4-decode. `seppia::kernels::moe`.

- `supports_nvfp4_bf16tc_decode(expert, m, shape)`;
- `up_nvfp4_bf16tc(x_bf16, m, idx, expert, out_bf16, ws, policy, stream, shape, delta_gu = null)`;
- `down_nvfp4_bf16tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape, y_shared = null)`;
- `down_nvfp4_bf16tc_slots(act_bf16, m, idx, wts, expert, slots_f32, ws, policy, stream, shape)`;
- `down_nvfp4_bf16tc_residual(act_bf16, m, idx, wts, expert, dst_f32, y_shared, scale, ws, policy, stream, shape)`;
- `down_nvfp4_bf16tc_sigmoid_gate(act_bf16, m, idx, wts, expert, dst_f32, y_shared, gate, per_token_gate, ws, policy, stream, shape)`;
- **`HcWrite`** — `{hc_state, hc_inject, y_shared, shared_gate, hc_count = 4, state_is_f32, y_shared_is_f32, shared_gate_is_f32}`;
- `down_nvfp4_bf16tc_hc_write(act_bf16, m, idx, wts, expert, hc, ws, policy, stream, shape)`;
- `up_down_nvfp4_slots(x_bf16, m, idx, wts, expert, ws, policy, stream, shape, delta_gu = null)` → const float*.

## src/kernels/moe/spill_ring.h (64 строки)

Spill-ring (выгрузка expert-весов в host-pinned память). `seppia::kernels::moe`.

- **`MoeBell`** (alignas 64, sizeof == 128) — `{ring_ticket, meta, pad0[14], done_ticket (offset 64), abort, pad1[14]}`; trivially copyable.
- **`SpillRingArgs`** — `{layer, rows, top_k, hidden, experts, slot_table_dev, ids_dev, remapped_ids_dev, log_dst_dev, x_bf16_dev, seq_dev, bell_dev, ids_host_dev, x_host_dev}`; trivially copyable.
- **`SpillMergeArgs`** — `{rows, top_k, hidden, experts, is_per_slot_output, slot_table_dev, ids_dev, wts_dev, seq_dev, merge_state_dev, bell_dev, out_host_dev, out_f32_dev, prefetch_ptr, prefetch_bytes}`; trivially copyable.
- `launch_spill_ring(args, stream, enable_pdl = false)`; `launch_spill_merge(args, stream, enable_pdl = false)`.

## src/kernels/moe/nvfp4_bf16tc_120a.cu (68 строк)

Обёртки sm_120a для NVFP4 (include `nvfp4_bf16tc.cuh`, `SEPPIA_NVFP4_BF16TC_NS = sm120a`). `detail`:

- `up_nvfp4_bf16tc_120a(...)` → `launch_up_nvfp4_bf16tc_impl`;
- `down_nvfp4_bf16tc_120a(...)` → `launch_down_nvfp4_bf16tc_default_impl`;
- `down_nvfp4_bf16tc_slots_120a(...)` → `launch_down_nvfp4_bf16tc_slots_impl`;
- `down_nvfp4_bf16tc_residual_120a(...)` → `launch_down_nvfp4_bf16tc_epilogue(..., nvfp4_epilogue::ScaledResidualAdd{dst_f32, y_shared, scale})`;
- `down_nvfp4_bf16tc_sigmoid_gate_120a(...)` → `launch_down_nvfp4_bf16tc_epilogue(..., nvfp4_epilogue::SigmoidGateAdd{dst_f32, y_shared, gate, per_token_gate})`;
- `down_nvfp4_bf16tc_hc_write_120a(...)` → `launch_down_nvfp4_bf16tc_hc_write_impl`.

## src/kernels/moe/wgemm_mx_common.cuh (113 строк)

Общие примитивы block-scaled WGMEM. `seppia::kernels::moe::detail`.

- **`WgemmMxArgs`** — `{codes, scales, a_codes, a_scales, w (RouteWork), out, out_mx_codes, out_mx_scales, hidden, inter, k}`.
- `swizzle_128(row, chunk)` = row·128 + ((chunk ^ (row & 7)) << 4).
- `cp_async4_z_u32(smem_dst, gmem_src, src_bytes)` — cp.async.ca 4B с zero-fill.
- **`amax_to_ue8m0(amax, inv_max_code, ue8m0, inv)`** — isfinite && amax > 0: req = amax·inv_max_code; e = exponent(req) − 127 (+1 если mantissa != 0); clamp [−126, 126]; ue8m0 = e + 127; inv = 2^(127−e); иначе ue8m0 = 0x7F, inv = 0.
- **`store_wgemm_mx_epilogue<k_mode, k_tm, k_mt, k_softcap, k_nongated>(smem, acc[k_mt][4][4], n, pb, n0, tid, warp_m, warp_n, lane, g)`** — k_epi_stride = (up && !nongated) ? 72 : 136; по mt/half/nt: row = m_base + mt·16 + g_id + half·8; cl = n_base + nt·8 + c·2; up && nongated → pack_bf16x2(squared_relu_tanh_act(c0/c1, act_clamp)); up → epi[row·stride + (cl>>1)] = f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1, swiglu_limit)); иначе pack_bf16x2(c0, c1); финал: flush_wgemm_smem_epilogue<k_mode, k_nongated>.
- **`discard_down_tile_a_codes(smem, tiles, tile_idx, ntiles_n, a_codes, pb, n, row_bytes, tid, stride_threads)`** — static_assert sizeof(pad) == 4; l2::discard_after_last_cta(pad_ptr, ntiles_n, smem, a_codes + pb·row_bytes, n·row_bytes, tid, stride_threads).

## src/kernels/moe/cache.h (121 строк)

Кэш expert-весов (slot-таблица). `seppia::kernels::moe::cache`.

- Константы: `k_ctl_words = 4`; `k_max_experts = 1024`; `k_max_planes = 6`; `k_max_stage_planes = 4`.
- **`Plane`** — `{src (const byte*), dst (byte*), stride_bytes}`.
- **`StagePlanes`** — `{planes[4], plane_count}`.
- **`Stats`** — `{hits, misses (unsigned long long)}`.
- **`Table`** — `{expert_slot, slot_expert, slot_stamp, job_slot, job_expert, ctl, stats, experts, slots, live_slots, fetch_scratch_slots, min_occupied_slots, has_remapped, planes[6], plane_count}`; `is_backed()` = slots > 0 || fetch_scratch_slots > 0; `active()` = is_backed && (live_slots < experts || has_remapped || fetch_scratch_slots > 0); trivially copyable.
- **`pack(b, experts, slots, fetch, initial = {})`** — проверки (experts ∈ 1..1024; slots ∈ 0..experts; fetch ∈ 0..experts−slots; live ∈ (fetch ? 0..1) .. slots); storage = max(1, slots); alloc: expert_slot[experts], slot_expert[storage], slot_stamp[storage], job_slot[slots+fetch], job_expert[slots+fetch], ctl[4], Stats[1]; has_remapped = live < experts || fetch > 0.
- `bytes(experts, slots, fetch = 0)` — Bump::measure + pack.
- `bind(base, experts, slots, fetch = 0, initial = {})` — Bump::over + pack; проверка extent.
- Объявления: `seed(t, stream)`; `resize(t, live_slots, stream)`; `remap(t, idx, n, out, stream, enable_pdl = false)`; `split_tiles(t, work, hit_tiles, hit_n, miss_tiles, miss_n, miss_experts, miss_exp_n, stream)`; `split_tiles_by_slot_map(slot_table_dev, miss_slot_map_dev, experts, work, hit_tiles, hit_n, miss_tiles, miss_n, stream)`; `filter_miss_tiles_wave(miss_work, wave_start, wave_slots, wave_tiles, wave_n, stream)`; `stage_batch(experts, miss_tiles, miss_n, miss_experts, miss_exp_n, start, cap, out_tiles, out_n, batch_count, stage, sms, stream)`; `fill(t, sms, stream, enable_pdl = false)`; `fill_split(t, sms, stream, aux, up_ready, down_ready)`.

## src/kernels/moe/repack.cu (171 строка)

In-place репак GGUF-блоков в MoE s8tc-тайлы. `seppia::kernels::moe`.

- static_assert: sizeof(MoeS8tcTileIQ4_XS) == 16·sizeof(BlockIQ4_XS); аналогично Q4_K/Q2_K/Q3_K.
- **`repack_s8tc_inplace_kernel<k_fmt>(data, n_sb)`** — `__launch_bounds__(128, 2)`; static_assert k_fmt ∈ {iq4_xs, q4_k, q2_k, q3_k}; extern SMEM; row_bytes = n_sb·k_blk_bytes; strip_bytes = 16·row_bytes; strip_idx = blockIdx.y·gridDim.x + blockIdx.x; strip_ptr = data + strip_idx·strip_bytes; загрузка strip в SMEM (uint4, шаг 128); __syncthreads (fence до in-place перезаписи); по sb = warp..n_sb шаг 4: `s8tc_repack_lane<k_fmt>(smem, row_bytes, sb·k_blk_bytes, lane, dst_tiles + sb)`.
- **`repack_s8tc_wide_inplace_kernel<k_fmt>(data, n_sb)`** — `__launch_bounds__(128, 2)`; k_blk_u16 = k_blk_bytes>>1; k_tile_bytes = 16·k_blk_bytes; k_tile_u4 = k_tile_bytes>>4; static_assert чётность; tile_smem[4][k_tile_bytes] (alignas 16); strip_bytes = n_sb·k_tile_bytes; src_of(idx) = (idx & 15)·n_sb + (idx >> 4) — permutation-цикл; по start = warp..total_blocks шаг 4: цикл-обход перестановки (is_leader: cur < start → break); tmp_u16 = save start; цикл: strip[cur] = strip[next_src]; tmp → strip[cur]; syncthreads; затем по sb = warp..n_sb шаг 4: warp_tile = загрузка tile из strip (uint4, шаг 32); s8tc_repack_lane(warp_tile, k_blk_bytes, 0, lane, dst_tiles + sb); syncwarp.
- **`repack_s8tc_inplace(data, experts, rows, cols, format, stream)`** — проверки (data != null; experts > 0; supports_moe_s8tc(format, rows, cols); data 16B); n_strips = rows/16; n_sb = cols/k_moe_s8tc_tile_cols; strip_bytes = 16·n_sb·block_bytes; grid (n_strips, experts); dispatch_moe_s8tc_fmt; strip_bytes ≤ 49152 → inplace_kernel (SMEM = strip_bytes); иначе wide_inplace_kernel (0 SMEM).

## src/kernels/moe/nvfp4_bf16tc.cu (266 строк)

Публичные NVFP4×BF16 TC-я MoE (up/down + epilogue-варианты). `seppia::kernels::moe`.

- **`nvfp4_build_worklist_kernel(idx, nslots, top_k, wl)`** — `__launch_bounds__(128)`; pdl_wait; build_nvfp4_worklist_cta128(idx, nslots, top_k, wl); pdl_trigger.
- `validate_nvfp4_up(x_bf16, m, idx, expert, out_bf16, shape)` — shape > 0; m ∈ 1..k_nvfp4_max_decode_m && m·top_k ≤ k_nvfp4_max_slots; hidden % 32 == 0; non-null (x/idx/out/w13/w13_scale/w13_factor); w13_format == nvfp4.
- `validate_nvfp4_down(act_bf16, m, idx, wts, expert, out_ptr, shape, tag)` — то же + inter % 32 == 0; w2-указатели; w2_format == nvfp4.
- `dispatch_up_with_wl(...)` — SEPPIA_HAS_SM120A && policy.block_scaled_mma → detail::up_nvfp4_bf16tc_120a; иначе launch_up_nvfp4_bf16tc_impl.
- `dispatch_down_slots_with_wl(...)` — аналогично (slots_120a / slots_impl).
- `detail::launch_nvfp4_build_worklist(idx, m, top_k, wl, enable_pdl, stream)` — pdl_launch(nvfp4_build_worklist_kernel, dim3(1), dim3(128), ..., idx, m·top_k, top_k, wl).
- **`supports_nvfp4_bf16tc_decode(expert, m, shape)`** — m ∈ 1..max; is_supported_moe_act_layout(gate_up, act); shape > 0; m·top_k ≤ max_slots; hidden/inter % 32 == 0; w13/w2-указатели; форматы nvfp4.
- **`up_nvfp4_bf16tc(x_bf16, m, idx, expert, out_bf16, ws, policy, stream, shape, delta_gu)`** — validate; need_wl = (m > k_max_decode_m || top_k > 8); ws->scratch ≥ k_nvfp4_wl_bytes → build worklist; dispatch_up_with_wl(..., as_float2(delta_gu)).
- **`down_nvfp4_bf16tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape, y_shared)`** — validate; (conv_w == null) == (conv_state == null); conv_w != null || conv_hist == null; SM120A + block_scaled_mma → down_nvfp4_bf16tc_120a; иначе launch_down_nvfp4_bf16tc_default_impl.
- **`down_nvfp4_bf16tc_slots(act_bf16, m, idx, wts, expert, slots_f32, ws, policy, stream, shape)`** — validate; need_wl → scratch ≥ k_nvfp4_wl_bytes + build; dispatch_down_slots_with_wl.
- **`down_nvfp4_bf16tc_residual(...)`** — validate; SM120A → residual_120a; иначе launch_down_nvfp4_bf16tc_epilogue(..., ScaledResidualAdd{dst_f32, y_shared, scale}).
- **`down_nvfp4_bf16tc_sigmoid_gate(...)`** — validate + gate != null; SM120A → sigmoid_gate_120a; иначе epilogue(..., SigmoidGateAdd{dst_f32, y_shared, gate, per_token_gate}).
- **`down_nvfp4_bf16tc_hc_write(...)`** — validate (hc_state как out_ptr) + hc_inject != null && hc_count > 0 + (shared_gate == null || y_shared != null); SM120A → hc_write_120a; иначе launch_down_nvfp4_bf16tc_hc_write_impl.
- **`up_down_nvfp4_slots(x_bf16, m, idx, wts, expert, ws, policy, stream, shape, delta_gu)`** — supports; non-null; need = nvfp4_bf16tc_scratch_bytes(m, shape); ws.scratch ≥ need; layout: wl = base; off = align(k_nvfp4_wl_bytes); slots_f32 = base + off; off += align(nslots·hidden·4); act_bf16 = base + off; need_wl → build worklist; dispatch_up_with_wl(→ act_bf16); dispatch_down_slots_with_wl(act_bf16 → slots_f32); return slots_f32.

## src/kernels/moe/iq_dp4a.cu (335 строк)

DP4A-декодирование MoE up/down для IQ-форматов (iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/q2_k) через Q8_1 квантование активаций. `seppia::kernels::moe::detail`.

### Константы/хелперы
- `k_iq_max_slots = 128`.
- `is_iq_dp4a_format(fmt)` — weights::has_cap(fmt, QuantCap::iq_dp4a).
- **`iq_q8_qs_bytes(rows, cols)`** — nblks = rows·(cols>>5); align_up(nblks·32, k_workspace_align_bytes).
- **`iq_q8_total_bytes(rows, cols)`** — rows/cols ≤ 0 или cols & 31 → 0; иначе qs_bytes + align_up(nblks·sizeof(float2), align).

### Ядро квантования
- **`iq_quantize_bf16_q8_1_kernel<NeedsSum>(src, rows, cols, nblocks, q8_qs, q8_ds)`** — `__launch_bounds__(128)`; warp = tid>>5; idx = blockIdx.x·4 + warp; idx ≥ rows·nblocks → return; r = idx/nblocks; b = idx − r·nblocks; xf = bf16_bits_to_f32(src[r·cols + b·32 + lane]); d = s = 0; `q8::quantize_f32_warp32<NeedsSum>(xf, q8_qs + idx·8, d, &s, lane)`; lane == 0 → q8_ds[idx] = float2(d, s).

### Шаблон dp4a
- **`dp4a_256_one<Fmt, Evict>(blk, blk_base, q8_qs, q8_ds, nblocks, wpol, lane, acc)`** — a[1] = {acc}; if constexpr: iq1_s → `qdec::dp4a_256_iq1_s<1>`; iq1_m → iq1_m; iq2_xxs; iq2_xs; iq2_s; iq3_xxs; iq3_s; q2_k → `dp4a_256_q2_k<1, Evict>`; acc = a[0].

### Ядра GEMV
- **`moe_up_iq_dp4a_kernel<Fmt, ActMode, Evict>`** — `__launch_bounds__(256, 4)`; k_nongated = ActMode == nongated_sqrelu_tanh; k_split = gated_split || gated_split_softcap; col = blockIdx.x·8 + warp; col ≥ inter → return; slot = blockIdx.y; tok = slot/top_k; e = idx[slot]; e < 0 → lane 0 пишет out[slot·inter + col] = 0, return; nblocks = hidden>>5; nchunks = hidden>>8; blk_bytes = expert_row_bytes(Fmt, 256); rb = nchunks·blk_bytes; rows_per_e = nongated ? inter : 2·inter; ebase = e·rows_per_e; row_g = nongated ? col : (split ? col : 2·col); row_u = split ? (inter + col) : (2·col + 1); wg_row = w + (ebase + row_g)·rb; wu_row = nongated ? null : w + (ebase + row_u)·rb; q_off = tok·nblocks; xq = q8_qs + q_off·8; xd = q8_ds + q_off; wpol = l2::policy<Evict>(); acc_g = acc_u = 0; цикл ch < nchunks: dp4a_256_one(wg_row + ch·blk_bytes, ch<<3, ...) → acc_g; !nongated → dp4a_256_one(wu_row...) → acc_u; g_val = warp_reduce_sum(acc_g); u_val = nongated ? 0 : warp_reduce_sum(acc_u); lane == 0: wf = expert_factor(wfactor, e); out[slot·inter + col] = eval_up_act_bf16<ActMode>(g_val·wf, u_val·wf, swiglu_limit, act_clamp).
- **`moe_down_iq_dp4a_kernel<Fmt, Evict>`** — `__launch_bounds__(256, 4)`; ch = blockIdx.x·8 + warp; ch ≥ hidden → return; nblocks = inter>>5; nchunks = inter>>8; blk_bytes = expert_row_bytes(Fmt, 256); rb = nchunks·blk_bytes; wpol; цикл mi < m: acc = 0; цикл k < top_k: slot = mi·top_k + k; e = idx[slot]; e < 0 → continue; wk = wts[slot]; w_row = w + (e·hidden + ch)·rb; q_off = slot·nblocks; aq = q8_qs + q_off·8; ad = q8_ds + q_off; partial = 0; цикл c < nchunks: dp4a_256_one(w_row + c·blk_bytes, c<<3, aq, ad, nblocks, wpol, lane, partial); dot = warp_reduce_sum(partial); lane == 0: acc = fmaf(wk·expert_factor(wfactor, e), dot, acc); конец k; lane == 0: out_f32[mi·hidden + ch] = acc.

### Диспетчеры/лончеры
- `dispatch_iq_dp4a_format(fmt, fn)` — switch: iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/q2_k → integral_constant; default SEPPIA_UNREACHABLE.
- **`launch_iq_up_act<Fmt, Evict>(q8_qs, q8_ds, idx, w_ptr, wfactor, m, shape, mode, out_bf16, stream)`** — grid (ceil_div(inter, 8), m·top_k), 256 потоков; dispatch_up_act_mode → moe_up_iq_dp4a_kernel<Fmt, k_mode, Evict>; CUDA_CHECK(cudaGetLastError).
- **`launch_iq_up_fmt<Fmt>(...)`** — Fmt == q2_k → l2::dispatch_evict(use_l2) → launch_iq_up_act<Fmt, ev>; иначе launch_iq_up_act<Fmt, Evict::none>.
- **`launch_iq_down_fmt<Fmt>(...)`** — grid (ceil_div(hidden, 8)); q2_k → dispatch_evict → moe_down_iq_dp4a_kernel<Fmt, ev>; иначе <Fmt, none>; CUDA_CHECK.
- **`quantize_bf16_q8_1(src, rows, cols, needs_sum, q8_qs, q8_ds, stream)`** — nblocks = cols>>5; grid = (rows·nblocks + 3)/4; iq_quantize_bf16_q8_1_kernel<true/false><<<grid, 128>>>; CUDA_CHECK.

### Публичные функции
- **`supports_iq_dp4a_up_decode(expert, m, shape, delta_gu, ws)`** — !is_iq_dp4a_format(w13_format) || w13_layout != row_major → false; !is_supported_moe_act_layout(gate_up, act) → false; delta_gu != null → false; m < 1 || m > k_max_decode_m || top_k < 1 || m·top_k > 128 → false; hidden/inter ≤ 0 || hidden % 256 != 0 → false; ws == null || scratch == null || scratch_bytes < iq_q8_total_bytes(m, hidden) → false; иначе true.
- **`supports_iq_dp4a_down_decode(expert, m, shape, conv_w, ws)`** — аналогично для w2_format/w2_layout; conv_w != null → false; inter % 256 != 0 → false; scratch < iq_q8_total_bytes(m·top_k, inter) → false.
- **`up_iq_dp4a(x_bf16, m, idx, expert, out_bf16, ws, policy, stream, shape)`** — SEPPIA_CHECK(supports_iq_dp4a_up_decode(expert, m, shape, null, &ws)); base = ws.scratch; q8_qs = (int32_t*)base; q8_ds = (float2*)(base + iq_q8_qs_bytes(m, hidden)); needs_sum = format_spec(w13_format).needs_q8_sum; quantize_bf16_q8_1(x_bf16, m, hidden, needs_sum, ...); mode = resolve_up_act_mode(gate_up, shape); dispatch_iq_dp4a_format(w13_format) → launch_iq_up_fmt<fmt>(q8_qs, q8_ds, idx, w13, w13_factor, m, shape, mode, out_bf16, policy.l2_evict_first, stream).
- **`down_iq_dp4a(act_bf16, m, idx, wts, expert, out_f32, ws, policy, stream, shape)`** — SEPPIA_CHECK(supports_iq_dp4a_down_decode); nslots = m·top_k; q8_qs/q8_ds из scratch (iq_q8_qs_bytes(nslots, inter)); needs_sum по w2_format; quantize_bf16_q8_1(act_bf16, nslots, inter, ...); dispatch_iq_dp4a_format(w2_format) → launch_iq_down_fmt<fmt>(..., wts, w2, w2_factor, m, shape, out_f32, l2_evict_first, stream).

## src/kernels/moe/moe.h (554 строки)

Центральный заголовок MoE-ядер: константы, структуры, публичный API up/down/wgemm/route/lora/exl3. `seppia::kernels::moe`.

### Константы
- `k_max_decode_m = weights::k_moe_max_decode_m`; `k_mxfp4_max_decode_m`; `k_mxfp4_max_slots`; `k_nvfp4_max_decode_m`; `k_nvfp4_max_slots`; `k_s8tc_max_decode_m`; `k_s8tc_max_slots`; `k_exl3_moe_max_m`; `k_exl3_moe_max_topk`; `k_exl3_v2_wave_slots`; `k_tile_rows_decode = weights::k_moe_tile_rows_decode`; `k_max_batch_decode_m = 32`; `k_workspace_align_bytes = 256`.
- Using-декларации из `weights`: can_split_moe_fill, MoeDecodeCaps, MoeSplitFillCaps, dispatch_moe_s8tc_fmt, Exl3Codebook, Expert, ExpertLayout, GateUpLayout, is_supported_exl3_moe_bits, is_supported_moe_act_layout, k_exl3_flag_moe_strips, k_exl3_flag_shared_w13_suh, k_exl3_flag_strips, k_exl3_mcg_mult, moe_s8tc_block_bytes, moe_s8tc_ql_sub, moe_s8tc_tile_bytes, MoeS8tcTile(+IQ4_XS/Q2_K/Q3_K/Q4_K), PrefillMissStage, PrefillWaveSource, QuantFormat, s8tc_repack_lane, S8tcU32x2, S8tcU32x4, `Shape = MoeShape`, supports_exl3_v2_decode_shape, supports_moe_s8tc, supports_moe_s8tc_gate_up, supports_mxfp4_decode_shape, supports_nvfp4_bf16tc_decode_shape, supports_s8tc_decode_shape, w13_rows.

### Функции-обёртки
- `down_tiles(hidden)` = weights::moe_down_tiles(hidden).
- `decode_chunk_limit(experts, shape, caps = {})` = weights::moe_decode_chunk_limit.

### Структуры
- **`LaunchConfig`** — `{cc, sms, smem_block_optin_bytes, has_fp8, has_clusters, pdl, l2_evict_first, block_scaled_mma, split_down = true}`; trivially copyable.
- **`WorkspaceBytes`** — `{scratch_bytes, counter_bytes}`.
- **`Workspace`** — `{scratch (void*), scratch_bytes, counters (uint32_t*), counter_bytes}`.
- **`TileArgs`** (alignas 16, sizeof == 16) — `{expert, pair_begin, pairs, pad}` (int32); trivially copyable.
- **`RouteWork`** — `{counts, tiles_n, tiles (TileArgs*), pair_token, pair_dst, max_tiles, tile_rows, shape}`.
- **`LoraProj`** — `{a (uint16*), b, a_experts, b_experts, rank, scale}`; trivially copyable.
- **`ExpertLora`** — `k_max_adapters = 4`; `w1[4]/w3[4]/w2[4]` (LoraProj); `n_w1/n_w3/n_w2`; `has_up() = n_w1 > 0 || n_w3 > 0`; `has_down() = n_w2 > 0`; `empty()`; `max_up_rank()` = max rank по w1/w3; `max_down_rank()` = max rank по w2; trivially copyable.
- **`SharedExpert`** — `{gate, up, down (weights::Dense), out_bf16 (void*)}`; `inter() = gate.rows`; trivially copyable.

### Хелперы планирования
- **`has_specialized_fast_tile(shape)`** — act == swiglu && (matches(2304, 1152, 128) || matches(2048, 512, 256)).
- **`tile_rows(tokens)`** — tokens ≤ 512 ? 32 : 128.
- **`max_tiles(tokens, shape)`** — tokens ≤ 0 → 0; ceil_div(tokens·top_k, tile_rows(tokens)) + experts.
- **`tiles_capacity(max_prefill_tokens, shape)`** — ≤ 0 → 0; small_tok = min(max_prefill_tokens, 512); small = ceil_div(small_tok·top_k, 32) + experts; full_tr = max_prefill_tokens ≤ 512 ? 32 : 96; full = ceil_div(max_prefill_tokens·top_k, full_tr) + experts; max(small, full).
- **`decode_scratch_bytes(max_m, shape)`** — m = min(max_m, k_max_decode_m); elems = down_tiles(hidden)·(top_k·m)·k_tile_rows_decode·m; align_up(elems·2, 256).
- **`decode_counter_bytes(max_m, shape)`** — align_up(down_tiles(hidden)·4, 256).
- **`decode_split_u_bytes(hidden)`** — align_up(down_tiles(hidden)·4·k_max_decode_m·k_tile_rows_decode·4, 256).
- `k_s8tc_wl_bytes = 12288`; `k_nvfp4_wl_bytes = 8192`.
- **`nvfp4_down_slots_scratch_bytes(max_m, shape)`** — wl_bytes = align_up(k_nvfp4_wl_bytes, 256); part_bytes = align_up(nslots·hidden·4, 256); сумма.
- **`nvfp4_bf16tc_scratch_bytes(max_m, shape)`** — то же + act_bytes = align_up(nslots·inter·2, 256).
- **`s8tc_decode_scratch_bytes(max_m, shape, shared_inter = 0)`** — wl_bytes; x_blks = m·(hidden/32); x_q8_bytes = align_up(x_blks·32) + align_up(x_blks·8); inter_blks = nslots·(inter/32); inter_q8_bytes аналогично; sh_q8_bytes (shared_inter > 0: sh_blks = m·(shared_inter/32), те же два align_up); part_bytes = align_up(nslots·hidden·4); tail = max(x_q8_bytes, part_bytes); итог = wl + inter_q8 + sh_q8 + tail.
- **`route_scratch_bytes(max_prefill_tokens, shape)`** — align_up(experts·4) + align_up(4) + align_up(cap_tiles·16) + align_up(pairs·4) + align_up(pairs·4), где pairs = tokens·top_k, cap_tiles = tiles_capacity.
- **`workspace_bytes(policy, max_m, max_prefill_tokens, shape)`** — m_clamped = min(max_m, k_max_decode_m); has_split_u = m_clamped ≥ 1 && hidden > 0 && inter > 0; need_decode_split = has_specialized_fast_tile(shape) && (split_down || ((sms ≥ 100 || sms > down_tiles(hidden)) && max_m > 1)); q8_blks = m_clamped·top_k·(inter/32); q8_dec = align_up(q8_blks·32) + align_up(q8_blks·8); split_u_dec; split_dec = decode_scratch_bytes(max_m, shape); s8tc_m = min(max_m, k_s8tc_max_decode_m); s8tc_dec = s8tc_m > 1 ? s8tc_decode_scratch_bytes(s8tc_m, shape) : 0; dec_base = max(split_dec, q8_dec + split_u_dec); dec = max(dec_base, s8tc_dec); pre = route_scratch_bytes; need_counters = need_decode_split || has_split_u; возврат {max(dec, pre), need_counters ? decode_counter_bytes(max_m, shape) : 0}.
- **`bind_route_work(ws, max_prefill_tokens, shape)`** — SEPPIA_CHECK(max_prefill_tokens > 0; scratch != null && scratch_bytes ≥ route_scratch_bytes); take(n) = base + off, off += align_up(n, 256); counts = take(experts·4); tiles_n = take(4); tiles = take(cap_tiles·16); pair_token = take(pairs·4); pair_dst = take(pairs·4); max_tiles = cap_tiles; tile_rows = tile_rows(max_prefill_tokens); shape.

### enum и прототипы API
- **`enum class UpPath : uint8_t`** — `{s8tc, nvfp4_bf16tc, mxfp4_decode, iq_dp4a, fast_tile, runtime}`.
- `pick_up_path(expert, m, shape, delta_gu, ws)`; `up(x_bf16, m, idx, expert, out_bf16, policy, stream, shape, delta_gu = null, ws = null)`.
- **`enum class DownPath : uint8_t`** — те же значения.
- `pick_down_path(expert, m, shape, conv_w, ws)`.
- `supports_fused_s8tc_decode(expert, m, shape)`; `supports_fused_s8tc_shared_decode(expert, shared, m, shape)`.
- `up_down_s8tc(x_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape, delta_gu = null, x_q8_qs = null, x_q8_ds = null, down_ready = null)`.
- `up_down_s8tc_slots(x_bf16, m, idx, wts, expert, ws, policy, stream, shape, delta_gu = null, x_q8_qs = null, x_q8_ds = null, shared = null, down_ready = null)` → const float*.
- `down(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, policy, stream, shape)`; `down_tree(..., tree_mask, ...)` — аналогично.
- `dequant_experts(codes, scales, factor, experts, n, rows, cols, format, out_bf16, stream, layout = row_major)`.
- `repack_s8tc_inplace(data, experts, rows, cols, format, stream)`.
- `topk(logits_f32, bias_f32, tokens, idx, wts, counts, stream, shape, score = RouterScore::sigmoid, routed_scaling_factor = 1.0, bias_alt_f32 = null, alt_bias_mask = null, active_rows_dev = null)`.
- `route(idx, tokens, work, stream)`.
- WGMМ-семейство (prefill, tile-based): `wgemm_gate_up(expert, x_bf16, tokens, work, act_bf16, policy, stream, delta_gu = null)`; `wgemm_down(expert, act_bf16, tokens, work, down_bf16, policy, stream)`; поддерживающие проверки `wgemm_{nvfp4,mxfp4,mxfp4_w4a8,mxfp8_120a,fp8,int8,q8}_supported(format, layout, is_up, policy, shape)`; квантование активаций `quantize_{nvfp4(x_codes,x_scales,x_factors),mxfp4,mxfp8,fp8(x_scales),int8(out_i8,out_scales),q8(out_i8,out_ds)}(x_bf16, rows, cols, ...)`; `wgemm_gate_up_{nvfp4(x_codes,x_scales,x_factors,...),mxfp4,mxfp4_w4a8_quant(→act_mx_codes,act_mx_scales),mxfp8_120a,fp8,int8,q8}`; `wgemm_down_{...}`; `wgemm_gate_up_mxfp4_w4a8_quant(expert, x_codes, x_scales, tokens, work, act_mx_codes, act_mx_scales, policy, stream)`.
- `combine(down_bf16, wts, tokens, out_bf16, stream, shape)`.
- LoRA: `lora_gate_up_decode(x_bf16, m, idx, lora, delta_gu, z_buf, shape, stream)`; `lora_gate_up_prefill(x_bf16, tokens, idx, work, lora, delta_gu, z_buf, shape, stream)`; `lora_down_decode(act_bf16, m, idx, wts, lora, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, z_buf, z_sum, shape, stream)`; `lora_down_prefill(act_bf16, tokens, idx, wts, work, lora, out_bf16, slot_to_pos, z_buf, z_sum, shape, stream)`.
- EXL3: `exl3_supports_v2(expert, m, shape)`; `exl3_v2_scratch_bytes(m, shape)`; `exl3_up_down_slots(x_bf16, m, idx, wts, expert, ws, ws_bytes, policy, stream, shape, opt_act_bf16 = null)` → const float*; `exl3_reduce_slots_f32(slot_partials, m, top_k, hidden, out_f32, stream)`; `exl3_prefill_v2_supported(expert, shape)`; `exl3_prefill_rot_x(x_bf16, tokens, w13_suh_f16, xh_f16, hidden, stream)`; `exl3_wgemm_gate_up_v2(expert, xh_f16, tokens, work, act_xh_f16, stream, opt_act_bf16 = null)`; `exl3_wgemm_down_v2(expert, act_xh_f16, tokens, work, down_bf16, stream)`.

## src/kernels/moe/down_fast_mma.cuh (444 строки)

Fused down-projection (MMA) для fast-tile форматов; обёртка `SEPPIA_MOE_KERNEL_NS` (по умолчанию `portable`, переопределяется `_120a`-файлами). `seppia::kernels::moe::detail::<NS>`.

### Загружчик весов
- **`load_down_weights_16<k_fmt, E, kH, kI>(e, tile, g, c, wpol, w, ws, fw)`** — k_cb = FastLayout<k_fmt>::code_bytes(kI); row0 = e·kH + tile·k_tile + g; row1 = row0 + 8; fw.r0 = load_fast_chunk<k_fmt, E>(w + row0·k_cb, FastLayout<k_fmt>::scale_row_ptr(ws, row0, kI), c, wpol); fw.r1 = аналогично для row1.

### Ядро compact
- **`moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt, E, Tree>`** — `__launch_bounds__((kI/128)·32, 3)`; D = MoeDims<kH, kI, kExperts>; SMEM: part[2][k_split_warps][32][4] (float), yslot[k_max_m][k_topk][k_tile] (uint16), sbuf[k_max_m][k_tile] (float), uexp/umask/swts[k_topk·k_max_m], first_lo_slot[kExperts] (uint8), hi_for_lo[32] (uint32), nuniq (int); lane = tid&31; warp = tid>>5; g = lane>>2; t = lane&3; tile = blockIdx.x; c = 4·warp + t; nslots = m·k_topk; wpol = l2::policy<E>(); warp == 0 → `load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq, first_lo_slot, hi_for_lo)`; обнуление yslot (grid-stride по yslot_count = m·k_topk·k_tile); __syncthreads; u_count = nuniq; load_w lambda → load_down_weights_16; prefetch nxt = load_w(0); pdl_wait; цикл u < u_count (`#pragma unroll 1`): cur = nxt; prefetch (u+1); mask = umask[u]; xrow = `xrow_for_mask<kI>(act, mask, g, m)`; d[4] = 0; `mma_fast_weights<k_fmt>(cur, xrow, c, d)`; buf = u&1; part[buf][warp][lane][v] = d[v]; __syncthreads; warp < 2: r = (warp<<5)|lane; hi = r>>5; rr = r&31; p = rr>>2; t2 = rr&3; s0/s1 = Σ_j part[buf][j][rr][hi?2:0 / hi?3:1]; row_out = p + (hi?8:0); scatter_slot(n, val): n ≥ m → return; km = (mask >> 8n) & 0xFF; km == 0 → return; vb = f32_to_bf16_bits(val); по битам km: kk = ffs−1; km &= km−1; yslot[n][kk][row_out] = vb; scatter_slot(2·t2, s0); scatter_slot(2·t2+1, s1); __syncthreads; total_out = m·k_tile; threadIdx.x < total_out: mm = tid>>4; col = tid&15; s = Σ_kk fmaf(swts[mm·k_topk+kk], bf16_bits_to_f32(yslot[mm][kk][col]), s); sbuf[mm][col] = round_bf16(s); __syncthreads; `apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask)`.

### Ядро 4-warp reduce (+Stream-K)
- **`moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt, k_streamk, E, Tree>`** — `__launch_bounds__((kI/128)·32, 3)`; SMEM: part[2][4][k_split_warps][32], sbuf[k_max_m][k_tile], uexp/umask/swts, first_lo_slot, hi_for_lo, nuniq, sched[6] (int), last (bool); lane/warp/g/t/c как выше; warp == 0 → load_wts_and_compact_warp0; __syncthreads; u_count = nuniq; my_n = 2·t + (warp&1); my_r = g + ((warp&2) ? 8 : 0); k_streamk: u_count == 0 → pdl_wait/pdl_trigger; bid < k_down_tiles: warp < 4 && my_n < m → sbuf[my_n][my_r] = 0; syncthreads; warp == 0 → apply_down_epilogue<16,...>; return; иначе tid == 0: total_work = k_down_tiles·u_count; grid_n = gridDim.x; wb = bid·total_work/grid_n; we = (bid+1)·total_work/grid_n; wb ≥ we → sched[0] = 0; иначе t0 = wb/u_count; u0 = wb − t0·u_count; t0_end = (t0+1)·u_count; we ≤ t0_end → sched = {1, t0, u0, u0+(we−wb)}; иначе sched = {2, t0, u0, u_count, t0+1, we−t0_end}; __syncthreads. n_phases = k_streamk ? sched[0] : 1; pdl_wait; цикл ph: tile = k_streamk ? (ph == 0 ? sched[1] : sched[4]) : blockIdx.x; u_start/u_stop из sched (не-streamk: 0..u_count); prefetch load_w(u_start); acc = 0; цикл u (`#pragma unroll 1`): cur = nxt; prefetch; mask; xrow; d[4]; mma_fast_weights; part[buf][0..3][warp][lane] = d[0..3]; __syncthreads; warp < 4 && my_n < m: km = (mask >> 8·my_n) & 0xFF; km != 0: s = Σ_j part[buf][warp][j][lane]; b = round_bf16(s); по битам km: acc = fadd_rn(acc, fmul_rn(swts[my_n·k_topk + k], b)); не-streamk: pdl_trigger; warp < 4 && my_n < m → sbuf[my_n][my_r] = round_bf16(acc); syncthreads; warp == 0 → apply_down_epilogue<16, Tree, kH>; streamk: total_work; tw0 = tile·u_count; tw1 = tw0 + u_count − 1; b0 = ceil(tw0·grid_n/total_work); b1 = ceil(tw1·grid_n/total_work); n_sharers = b1 − b0 + 1; n_sharers == 1 → sbuf + do_epi = (warp == 0); иначе slot = blockIdx.x − b0; stride = m·k_tile; warp < 4 && my_n < m → scratch[(tile·max_sharers + slot)·stride + my_n·k_tile + my_r] = acc; __threadfence; syncthreads; tid == 0 → last = atomicAdd(&arrived[tile], 1) == n_sharers−1; syncthreads; last → __threadfence; tid == 0 → arrived[tile] = 0; warp == 0: по i = lane..stride шаг 32: r = i&15; n = i>>4; s = Σ_sh fadd_rn(s, __ldcg(scratch[(tile·max_sharers+sh)·stride + i])); sbuf[n][r] = round_bf16(s); __syncwarp; do_epi = true; do_epi → apply_down_epilogue<16, Tree, kH>; ph+1 < n_phases → __syncthreads.

### Лончер
- **`launch_down_fast_impl<kH, kI, kExperts, k_fmt, Tree>(act, m, idx, wts, expert, conv_w, conv_state, out, conv_hist, tree_mask, ws, policy, evict_first, enable_pdl, stream)`** — static_assert k_fmt ∈ {1, 2}; D = MoeDims; w = expert.w2; sc = expert.w2_scale; dispatch_evict(evict_first):
  - **m == 1**: k_fmt == 1 && kI == 1152 → `moe_down_m1_stream2_mxfp8_kernel<ev>` grid (kH/2), 128 потоков, pdl=false; иначе k_fmt == 2 && kI % 512 == 0 && kH % 4 == 0 → `moe_down_m1_fp8_block_kernel<kH, kI, ev, 4>` grid (kH/4), (k_topk·32); иначе kI % 256 == 0 && policy.sms > 0 && (kH/8) < 2·policy.sms → `moe_down_m1_warp_kernel<kH, kI, k_fmt, ev, 4>` grid (kH/4), (k_topk·32); иначе `moe_down_m1_warp_kernel<..., 8>` grid (kH/8), (k_topk·32); return.
  - k_fmt == 2 && kI % 512 == 0 && kH % 128 == 0 && (policy.has_fp8 || m ≤ 4) → `moe_down_multi_fp8_block_kernel<kH, kI, kExperts, 2, 4, ev, Tree>` grid (kH/2), (4·32); return.
  - kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1 && m ≤ 2 → `moe_down_multi_stream_mxfp8_kernel<2304, 1152, 128, ev, Tree>` grid (kH/2), 128, pdl=false; return.
  - lambda `launch_16(streamk_c, grid_n, scr, cnt, max_sh)`: pdl = streamk ? false : enable_pdl; `moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt, streamk, ev, Tree>` grid (grid_n), (D::k_split_warps·32).
  - policy.sms > 0: want_streamk = (sms ≥ 100) || (m ≥ 5); want_streamk → grid_n = max(k_down_tiles + 1, 2·sms); max_sharers = ceil(grid_n/k_down_tiles) + 1; need_scratch_bytes = k_down_tiles·max_sharers·m·k_tile·4; need_counter_bytes = k_down_tiles·4; ws достаточен → launch_16(true_type, grid_n, scratch, counters, max_sharers), return; иначе launch_16(false_type, k_down_tiles, null, null, 1), return.
  - иначе (sms == 0) → `moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt, ev, Tree>` grid (k_down_tiles), (k_split_warps·32), enable_pdl.

## src/kernels/moe/wgemm_common.cuh (447 строк)

Общие примитивы WGMМ (prefill tile-based GEMM) для MoE. `seppia::kernels::moe::detail`. `SEPPIA_INLINE_LAMBDA` = always_inline (GCC/clang).

### Константы/enum
- **`enum class WgemmMode { up, down }`**.
- `k_tn = 128`; `k_nt = 256`; `k_bk = 64`; `k_kch = k_bk/8 = 8`; `k_fmt_nvfp4 = 0`; `k_fmt_mxfp8 = k_fast_mxfp8`; `k_fmt_fp8_block = k_fast_fp8_block`.

### Device-хелперы
- `ring_step(off, size, count)` — off + size == size·count ? 0 : off + size.
- `swizzle_a64(row, chunk)` — row·64 + ((chunk ^ ((row>>1) & 3)) << 4) (размазка 8 подряд 64B-строк по 32 банкам для ldmatrix_x4).
- `cp_async16_256b(smem_dst, gmem_src)` — cp.async.cg.shared.global.L2::256B (arch ≥ 800), иначе cp_async16.
- `cp_async8_z(smem_dst, gmem_src, src_bytes)` — cp.async.ca.shared.global 8B с zero-fill.
- **`mma_m16n8k64_nvfp4<kBidA, kTidA, kBidB, kTidB>(d[4], a[4], b0, b1, sfa, sfb)`** (только SEPPIA_HAS_SM120_FAMILY) — PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`; static_assert kBidA == 0, kTidA ∈ {0,1}, kBidB == 0, kTidB ∈ 0..3; using nvfp4::f32x8_to_e2m1x8.
- **`flush_wgemm_smem_epilogue<k_mode, k_nongated>(epi, epi_stride, n, pb, n0, tid, hidden, inter, w, out)`** — __syncthreads; up && !nongated: c8 = (tid&7)·8; по r = tid>>3..n шаг 32: uint4 v = epi[r·stride + c8]; out[(pb+r)·inter + (n0>>1) + c8] = v; up && nongated: c8 = (tid&15)·8; r шаг 16; out[(pb+r)·inter + n0 + c8]; down: dst = w.pair_dst[pb+r]; out[dst·hidden + n0 + c8].
- `fast_smem_fits(policy, smem_bytes)` — limit = policy.smem_block_optin_bytes > 0 ? optin : 101376; smem_bytes ≤ limit.
- `zero_acc<k_mt>(acc[k_mt][2][4])` — обнуление.
- `accum_scaled_mma(acc[2][4], t0[4], t1[4], s0x, s0y, s1x, s1y)` — acc[0][i] = fmaf(t0[i], {s0x,s0y,s0x,s0y}[i], acc[0][i]); acc[1][i] аналогично с s1.
- **`init_a_ptrs_8bit<k_tm, AType>(a, w, k_cols, pb, n, tid, asrc[k_tm/32], asz[k_tm/32])`** — по i: r = (tid>>3) + 32·i; rr = r < n ? r : 0; arow = up ? a + pair_token[pb+rr]·k_cols : a + (pb+rr)·k_cols; asrc[i] = arow + (tid&7)·16; asz[i] = r < n ? 16 : 0.
- **`load_a_stage_8bit<k_tm, k_bk_bytes, AType>(a_smem_addr, stage, adst0, asrc, asz)`** — cp_async16(a_smem_addr + stage + adst0 + i·32·k_bk_bytes, asrc[i], asz[i]); asrc[i] += k_bk_bytes.
- **`load_w_stage_8bit<k_load_nvfp4_scales, k_wcode_bytes, k_wstride_bytes>(w_smem, slot, wdst0, tid, second_half_bytes, wsrc, ssrc)`** — ws = w_smem + slot; cp_async16(ws + wdst0, wsrc); cp_async16(ws + wdst0 + 64·k_wstride_bytes, wsrc + second_half_bytes); wsrc += k_wcode_bytes; k_load_nvfp4_scales && tid < k_tn → cp_async8(ws + tid·k_wstride_bytes + k_wcode_bytes, ssrc); ssrc += 8.
- `dispatch_mact<k_tm>(mact, fn)` — switch 1..7 → integral_constant (с guard k ≤ k_tm/16); default → k_tm/16.
- **`store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap, k_split, k_nongated>(acc[k_tm/16][2][4], mact, n, pb, n0, warp, lane, c, factor, a_scales, w, out, h_rt, i_rt)`** — hidden/inter из kH/kI или runtime; по mt < mact, half: row = mt·16 + (lane>>2) + half·8; row ≥ n → skip; xs = a_scales[pair_token|pb+row]; row_scale = xs·factor; dst = down ? pair_dst[pb+row] : 0; up+split: g0/u0/g1/u1 = acc·row_scale; col = (n0>>1) + warp·8 + c·2; out[(pb+row)·inter + col] = pack_bf16x2(swiglu_act(g0,u0), swiglu_act(g1,u1)); up+nongated: по nt: cl = warp·16 + nt·8 + c·2; pack_bf16x2(squared_relu_tanh_act(c0/c1, act_clamp)); иначе up: out[(pb+row)·inter + (n0+cl)/2] = f32_to_bf16_bits(swiglu_act(c0,c1)); down: out[dst·hidden + n0 + cl] = pack_bf16x2(c0, c1).
- `maybe_scale<k_scale>(v, s)` — k_scale ? v·s : v.
- **`store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, k_has_a_scales, k_nongated, k_has_w_factor>(smem, acc, mact, n, pb, n0, tid, warp, lane, c, hidden, inter, a_scales, w, out, w_factor = 1.0f)`** — k_epi_stride = (up && !nongated) ? 72 : 136; epi = (uint16_t*)smem; по mt/half: row; xs = w_factor (× a_scale если k_has_a_scales); up+split: packed = pack_bf16x2(swiglu(g0,u0), swiglu(g1,u1)) → epi[row·stride + warp·8 + c·2]; up+nongated: epi[row·stride + cl] = pack_bf16x2(squared_relu_tanh(c0), squared_relu_tanh(c1)); up: epi[row·stride + warp·8 + nt·4 + c] = f32_to_bf16_bits(swiglu(g0,u0)); down: epi[row·stride + cl] = pack_bf16x2(c0, c1); финал flush_wgemm_smem_epilogue.
- `mma_m16n8k32_s8_bias(d[4], a[4], b0, b1)` — k_bias = 0x4B400000; PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 с bias-регистром.
- `unbias_s32x4(t[4], f[4])` — f[i] = __uint_as_float(t[i]) − 12582912.0f.

### Host-хелперы
- **`plan_wgemm_grid<k_mode, k_allow_n_tail, k_allow_tr96>(tokens, work, tr, tag, layout = interleaved)`** — tr = work.tile_rows ?: tile_rows(tokens); SEPPIA_CHECK(tr ∈ {32, 128} (+96 при k_allow_tr96)); shape > 0; row_tiles = ceil(tokens·top_k/tr) + experts; ne = up ? w13_rows(layout, inter) : hidden; !k_allow_n_tail: ne % k_tn == 0 → (ne/k_tn)·row_tiles; иначе ne % 2 == 0 → ceil_div(ne, k_tn)·row_tiles.
- **`launch_dyn_smem(kernel, grid, smem_bytes, stream, g)`** — set_dynamic_smem_once; cudaLaunchConfig_t {grid, blockDim = k_nt, dynamicSmemBytes, stream}; cudaLaunchKernelEx.
- **`dispatch_wgemm_shape<k_mode>(shape, fn)`** — swiglu && matches(2304,1152,128) → invoke<2304,1152>; swiglu && matches(2048,512,256) → invoke<2048,512>; иначе invoke<0,0>; up → dispatch_bool(softcap_act), down → false_type.
- **`Wgemm8BitArgs<AType>`** — `{codes, scales, factors, a, a_scales, w (RouteWork), out, hidden, inter, k, sc_row_shift}`.
- **`validate_wgemm_8bit_grid<k_mode, k_nongated>(codes, scales, a_8bit, a_scales, out_bf16, tokens, work, tr, tag)`** — SEPPIA_CHECK всех указателей (up → pair_token, down → pair_dst); return plan_wgemm_grid.
- `launch_quantize_8bit(is_fp8, x_bf16, rows, cols, out_8bit, out_scales, stream, shape_tag, null_tag)` — объявление (реализация в wgemm_fp8.cu).

## src/kernels/moe/decode_formats.cuh (1099 строк)

Декодирование всех квант-форматов в bf16/x2-вид для MoE-ядер + fast-chunk примитивы. `seppia::kernels::moe::detail`.

### Битовые хелперы
- `q5k_hi_bit(vh, sub)` — ((sub ≤ 4) ? vh << (4−sub) : vh >> (sub−4)) & 0x10101010.
- `q6k_hi2_bits(qh, q_idx)` — ((q_idx ≤ 2) ? qh << (4−2·q_idx) : qh >> 2) & 0x30303030.
- `prmt(a, b, sel)` — asm prmt.b32.
- **`load_u32_b2_perm(ptr)`** — odd = (ptr & 2); p32 = odd ? ptr−2 : ptr; w0 = __ldg(p32); odd ? __byte_perm(w0, __ldg(p32+1), 0x5432) : w0 (чтение 4B по 2B-выровненному адресу).
- **`load_2b_words_4l<k_words, E>(blk, g, pol, out_w, out_tail, odd_out)`** — odd-проверка; p32; out_w[j] = l2::ld_stream_u32<E>(p32 + j·4 + g, pol); g == 0 → out_tail = odd ? ld_stream_u32(p32 + k_words·4) : ld_stream_u16(blk + k_words·16).
- `stitch_2b_word_4l(w, next_in_j, next_j0, g, odd)` — odd ? prmt(w, g == 3 ? next_j0 : next_in_j, 0x5432) : w.
- `e2m1x4_lut_e4m3x4(u16, lut_lo, lut_hi)` — mag = prmt(lut_lo, lut_hi, u16 & 0x7777); s = prmt(u16, 0, 0x1100); mag | ((s<<4) & 0x00800080) | (s & 0x80008000) (4×E2M1 → 4×E4M3).
- `mma_m16n8k32_e4m3_z(d, a, b0, b1)` — arch ≥ 890: PTX mma.sync.m16n8k32.f32.e4m3.e4m3.f32 с zero-аккумулятором; иначе d = 0.
- `mma_m16n8k32_e4m3_acc(...)` — накопляющий вариант (+f).
- `e4m3_pos_to_f32(u)` = fp8x::e4m3_pos_to_f32.
- **`e2m1_lut_u8x4(m0..m3, r)`** — u_i = __float_as_uint(fmaf(m_i, r, 12582912.0f)); prmt(prmt(u0,u1,0x0040), prmt(u2,u3,0x0040), 0x5410) (RNE-упаковка в байты без XU F2I).
- `max_u8x4(x)` — max 4 байт.
- **`e2m1x4_lut_s8x4(u16, lut_lo, lut_hi)`** — mag = prmt(lut); neg = (0x80808080 − mag) ^ 0x80808080; smask = prmt(0x0000FF00, 0, (u16>>3) & 0x1111); (mag & ~smask) | (neg & smask).
- `mma_m16n8k32_s8_z(d, a, b0, b1)` — s32.s8.s8.s32 с zero.

### FastChunk/FastLayout
- **`FastChunk<0>`** — `{uint4 q; uint16_t s}` (nvfp4). **`FastChunk<1>`** — `{uint4 q0, q1; uint8_t s}` (mxfp8). **`FastChunk<2>`** — `{uint4 q0, q1; float s}` (fp8_block).
- **`FastLayout<k_fmt>`** — code_bytes(k) = k; scale_bytes(k): k_fmt == 1 → k/32, иначе (k>>7)·4; scale_row_ptr(ws, global_row, k): k_fmt == 2 → ws + (row>>7)·scale_bytes(k), иначе ws + row·scale_bytes(k).
- **`load_fast_chunk<k_fmt, E>(codes, scales, c, pol)`** — k_fmt 1: q0 = ld_stream_256b(codes + 32c), q1 = ld_stream_256b(codes + 32c + 16), s = ld_u8_hinted(scales + c); k_fmt 2: q0/q1 те же, s = load_ro_f32((float*)scales + (c>>2)).
- `e8m0_to_f32(s)` = ue8m0_scale_f32(s).
- **`mxfp8_scale_bf16x2(s)`** — c = min(s, 0xF6); bits = s == 0xFF ? 0 : (c ? c<<7 : 0x0040); bf16x2 broadcast.
- **`decode_fast_chunk<FastChunk<0>>(ch, factor, o[16])`** — e4m3x2_to_bf16x2_splat(ch.s, slo, shi); по w < 4: bf16x2_from_e2m1x4(q[w], b); sc = w < 2 ? slo : shi; по k < 4: cs = hmul2(b[k], sc); k_apply_factor → pack_bf16x2(v.x·factor, v.y·factor), иначе raw.
- `mxfp8_pair_bf16x2(u32, sel, sc2)` — b = e4m3x2_to_bf16x2(sel == 0x4140 ? u32&0xFFFF : u32>>16); hmul2(b, sc2).
- **`decode_fast_chunk<FastChunk<1>>(ch, _, o[16])`** — sc2 = mxfp8_scale_bf16x2(ch.s); по w < 8: o[2w] = pair(w, 0x4140), o[2w+1] = pair(w, 0x4342).
- **`mma_fast_chunks<k_fmt>(r0, r1, x[16], d[4])`** — k_fmt 1: sc0/sc1 = mxfp8_scale_bf16x2(r0.s/r1.s); по i < 8: am[4] = {pair(w0[i],0x4140,sc0), pair(w1[i],0x4140,sc1), pair(w0[i],0x4342,sc0), pair(w1[i],0x4342,sc1)}; mma_m16n8k16_bf16(d, am, x[2i], x[2i+1]); k_fmt 2: am[4] = e4m3x2_to_bf16x2(lo/hi w0[i]/w1[i]); mma в ld[4]; d[i] = fmaf(ld[i], r0.s/r0.s/r1.s/r1.s, d[i]).

### Декодирование GGUF/K-квантов (chunk32 → bf16x2[16])
- `decode_iq4_chunk32(qs, scale, out)` — по j < 4: q4 = load_u32_unaligned(qs + 4j); lo = iq4nl_decode4_nibbles(q4 & 0x0F0F0F0F); hi = ((q4>>4)) & mask; out[2j]/[2j+1] из lo (байты 0/8/16/24), out[8+2j]/[8+2j+1] из hi; масштаб scale·int8.
- `decode_qdec_chunk32<Block, BlockK, DecodeFn>(row_data, chunk32, out)` — elem0 = chunk32·32; blk = row_data + (elem0/BlockK)·sizeof(Block); sub0 = elem0 % BlockK; по g < 4: DecodeFn(blk, sub0 + g·8, v[8]); pack 4 пар.
- `decode_q3_k_scales(blk, sub, ds0, ds1)` — half = sub>>2; lo_pair = u16 @ blk+96+2(sub&3); hi_pair = u16 @ blk+104+2(sub&1); d = f16 @ blk+108; ds0 = d·(((lo_pair>>lo_sh)&0xF) | ((hi_pair>>hi_sh)&3)<<4) − 32)); ds1 — те же сдвиги +8.
- `decode_q3_k_quarter8(blk, sub, v, ds, out[4])` — hm = blk + 8v; q = blk + 32 + half·32 + 8v; по i < 4: qp/hp = u16; q0 = (qp>>shift)&3 − (hp & m_bit ? 0 : 4); q1 — +8; pack(ds·q0, ds·q1).
- `decode_q6_k_scales(blk, sub, ds0, ds1)` — sc_base = (int8*)(blk+192) + half·8 + q_idx·2; d = f16 @ blk+208; ds = d·sc_base[0/1].
- `decode_q6_k_quarter8(blk, sub, v, ds, out[4])` — ql = blk + half·64 + ((q_idx&1)?32:0) + 8v; qh = blk + 128 + half·32 + 8v; hi_nib = q_idx ≥ 2; qh_shift = q_idx·2; lo-нимблы из ql, hi 2-битные из qh; значение = (lo | hi<<4) − 32; ·ds.
- **`decode_row_chunk32<k_fmt>(row_data, scales, factors, expert_idx, global_row, k_cols, chunk32, out[16])`** — if-constexpr цепочка:
  - nvfp4: sc_row = scales + global_row·(k_cols/16); FastChunk<0>: q = uint4 @ row_data + chunk32·16; s = u16 @ sc_row + chunk32·2; decode_fast_chunk(ch, factors[expert_idx], out).
  - mxfp8/mxfp8_block32: sc_row_idx = block32 ? global_row>>5 : global_row; sc_row = scales + sc_row_idx·(k_cols/32); FastChunk<1>: q0/q1 = uint4 @ +chunk32·32 (+16); s = sc_row[chunk32]; decode_fast_chunk(ch, 1.0f, out).
  - bf16: 4×uint4 @ row_data + chunk32·64 → прямая копия.
  - fp8/fp8_block: sc = fp8_block ? ((float*)scales)[(global_row>>7)·(k_cols>>7) + (chunk32>>2)] : (scales ? scales[global_row] : 1.0); 8 слов e4m3x2 → e4m3x2_to_f32x2 → pack(·sc).
  - int8: sc = scales ? scales[global_row] : 1.0; 16 пар int8 → pack(·sc).
  - iq4_nl: blk = row_data + chunk32·sizeof(BlockIQ4_NL); decode_iq4_chunk32(blk+2, f16(blk), out).
  - iq4_xs: sb = chunk32>>3; ib = chunk32&7; blk = row_data + sb·sizeof(BlockIQ4_XS); d = f16(blk); scales_h = u16(blk+2); scales_l = blk+4; ls = ((scales_l[ib>>1] >> 4(ib&1)) & 0xF) | (((scales_h >> 2ib) & 3) << 4); decode_iq4_chunk32(blk + 8 + ib·16, d·(ls−32), out).
  - q2_k: blk = row_data + sb·sizeof(BlockQ2_K); d = f16(blk+80); dmin = f16(blk+82); sc0/sc1 = blk[2sub]/[2sub+1]; dl0 = d·(sc0&0xF); ml0 = −dmin·(sc0>>4); аналогично dl1/ml1; q = blk + 16 + half·32; по i < 16: dl/ml = i < 8 ? 0 : 1; qpair = u16(q+2i); q0/q1 = 2-битные; out = pack(fmaf(dl, q0, ml), fmaf(dl, q1, ml)).
  - q3_k: decode_q3_k_scales + 4×decode_q3_k_quarter8 (v < 2 ? ds0 : ds1).
  - q4_k/q5_k: decode_k4_scale_min(sub, blk+4, sc, m); d_sub = f16(blk)·sc; neg_m = −f16(blk+2)·m; ql = blk + (q5 ? 48 : 16) + (sub>>1)·32; nib_sh = (sub&1) ? 4 : 0; по i < 16: q0/q1 = 4-битные; q5: hpair = u16(blk+16+2i); бит sub/sub+8 → +16; out = pack(fmaf(d_sub, q0, neg_m), ...).
  - q6_k: decode_q6_k_scales + 4×decode_q6_k_quarter8.
  - mxfp4: sc = ue8m0_to_f32(__ldg(blk))·0.5f; q4 = mxfp4_load_qs_u4_safe(blk+1, row_end); emit_word(w, lo_idx, hi_idx): lo_nib/hi_nib из 4-битных полей; e2m1x4_lut; pack(sc·int8); вызовы (q4.x, 0, 8), (q4.y, 2, 10), (q4.z, 4, 12), (q4.w, 6, 14).
  - q4_1/q5_1/q2_0/iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s → decode_qdec_chunk32<Block*, k_qk_*, qdec::decode8_*>.
  - else q4_0/q5_0/q8_0: dequant_block(load_block_unaligned<B>, vals); pack.
- `iq4_lo_to_s8x4(q32)` — p = (q32 & 0x000F000F) | ((q32>>4) & 0x00F000F0); iq4nl_sel_to_s8x4(__byte_perm(p, 0, 0x4420)).
- `iq4_hi_to_s8x4(q32)` — p = ((q32>>4) & 0x000F000F) | ((q32>>8) & 0x00F000F0); то же.
- `decode_q4k_subblock(h, sidx, dm, d_out, mn_out)` — sidx < 4: sh = 8·sidx; sc = (h.y>>sh)&63; mn = (h.z>>sh)&63; иначе sh = 8(sidx−4): sc = ((h.w>>sh)&0xF) | (((h.y>>(sh+6))&3)<<4); mn = ((h.w>>(sh+4))&0xF) | (((h.z>>(sh+6))&3)<<4); d_out = dm.x·sc; mn_out = dm.y·mn.
- `decode_iq4xs_subblock(hy, sh, d_sup, sidx)` — ls = ((hy >> 4sidx) & 0xF) | (((sh >> 2sidx) & 3) << 4); d_sup·(ls−32).
- `decode_q3k_subblock_scales(s0, s1, s2, d_all, sub, dl0, dl1)` — lo_src = (sub < 2 || (sub ≥ 4 && sub < 6)) ? s0 : s1; lo_w = ((sub ≥ 4) ? lo_src>>4 : lo_src) & 0x0F0F0F0F; hi_sh = (sub>>1)·2; packed = lo_w | (((s2 >> hi_sh) & 0x03030303) << 4); bsh = (sub&1)·16; dl0 = d_all·((packed>>bsh)&0xFF − 32); dl1 — +8.
- **`decode_s8tc_row_chunk32<k_fmt>(codes, expert_idx, local_row, rows_per_expert, k_cols, chunk32, out[16])`** — static_assert iq4_xs/q4_k/q2_k/q3_k; n_rt = rows_per_expert>>4; n_sb = k_cols>>8; rt = local_row>>4; r_in_tile = local_row&15; gid = r_in_tile&7; hi_row = r_in_tile ≥ 8; sb = chunk32>>3; sub = chunk32&7; tile_idx = (expert_idx·n_rt + rt)·n_sb + sb; tile = (MoeS8tcTile<k_fmt>*)codes + tile_idx;
  - q2_k: sc = tile->sc[r_in_tile]; dm = half22float2(tile->dm[r_in_tile]); w = sc.x/y/z/w по sub; b_lo/b_hi = байты; dl0 = dm.x·(b_lo&0xF); ml0 = −dm.y·(b_lo>>4); dl1/ml1 — b_hi; по gth < 4: qp = tile->qs[half][gid·4+gth]; qlo/qhi = 2-битные поля (hi_row ? y/w : x/z); out[2gth+0/1] = pack(fmaf(dl0, byte, ml0)); out[8+2gth+0/1] — dl1/ml1.
  - q3_k: d_all = f16(tile->d[r_in_tile]); decode_q3k_subblock_scales(tile->sc[r][0..2]); dec4(qw, hw): lo = (qw>>shift)&0x03030303; hi = ((sub ≤ 2) ? hw << (2−sub) : hw >> (sub−2)) & 0x04040404; ((lo|hi) + 0x7C7C7C7C) ^ 0x80808080; по gth: qp = qs[half][l]; hp = hm[l]; qlo/qhi = dec4(...); out = pack(dl0·int8).
  - iq4_xs: hdr = tile->hdr[r] (U32x2); d = f16(hdr.x & 0xFFFF); d_sub = decode_iq4xs_subblock(hdr.y, hdr.x>>16, d, sub); q4_k: hdr = U32x4; dm = half22float2(h4.x); decode_q4k_subblock; unpack4(w): val(sh) = iq4_xs ? d_sub·int8(w>>sh) : fmaf(d_sub, (w>>sh)&0xFF, −mn_sub); dst = pack(val(0), val(8)), pack(val(16), val(24)); по gth: lp = moe_s8tc_ql_sub(tile->ql, sub, gid·4+gth); q4 = hi_row ? lp.y : lp.x; lo/hi = iq4_*_to_s8x4 или 4-битные маски; unpack4 в out[2gth]/out[8+2gth].

### FastWeights и dot-примитивы
- **`FastWeights<k_fmt>`** — `{r0, r1}` (FastChunk).
- **`mma_fast_weights<k_fmt>(fw, xrow, c, d[4])`** — load_x_chunk_or_zero(xrow, c, x); mma_fast_chunks.
- **`dot_fp8_chunk<k_fmt>(ch, xv[16])`** — acc = Σ_{w<8} fp8x::dot_e4m3x4_bf16(words[w], xv[2w], xv[2w+1], acc); sc = k_fmt 1 ? e8m0_to_f32(ch.s) : ch.s; acc·sc.
- `dot_fp8_u4_bf16(wq, x0, x1)` — 4-шаговый dot_e4m3x4_bf16 по компонентам uint4.
- `unpack_e2m1x8_f32(w, wf[8])` — bf16x2_from_e2m1x4(w, b); wf[2i] = b[i]<<16; wf[2i+1] = b[i] & 0xFFFF0000.
- `dot_f32x8_bf16u4(wf[8], xv, acc)` — 8 fmaf(wf[i], bf16→f32(xv), acc) (сдвиг/маска 16 бит).
- `dot_e2m1x8_bf16u4(w, xv, acc)` — unpack + dot.
- `unpack_e4m3x8_f32(q (uint2), wf[8])` — arch ≥ 890 && !Blackwell-cvt: e4m3x2_to_f32x2; иначе e4m3x2_to_bf16x2 + сдвиг/маска.
- `load_stream_u32_16<k_words, E>(dst, src, hl, pol)` — блоки по 16 слов: dst[base+hl] = ld_stream_u32; остаток k_rem при hl < k_rem.
- `dot_mxfp8_u4_bf16_vals(q, s8, x0, x1)` — unpack (q.x,q.y) → dot с x0; (q.z,q.w) → dot с x1; ·e8m0_to_f32(s8).
- `dot_mxfp8_u4_bf16(q, s8, xptr)` — __ldg двух uint4.
- `dot_mxfp8_u4_bf16_2(q, s8, xptr0, xptr1)` — float2 (два независимых x-потока).
- `pack_i8x2_bf16(q4, sh, sc)` — pack_bf16x2(int8((q4>>sh)&0xFF)·sc, int8((q4>>(sh+8))&0xFF)·sc).
- **`decode_mxfp4_chunk32_lane4(row_data, chunk32, c, out_b[4])`** — blk = row_data + chunk32·sizeof(BlockMXFP4); sc = ue8m0_to_f32(__ldg(blk)); qs = blk+1; b0..b3 = __ldg(qs + 2c, 2c+1, 8+2c, 8+2c+1); сборка w (4×4-битных полей); bf16x2_from_e2m1x4(w, raw); out_b[i] = pack_bf16x2(bf16_lo·sc, bf16_hi·sc).
- **`decode_iq_chunk32_lane4<k_fmt>(row_data, chunk32, c, out_b[4])`** — sb = chunk32>>3; ib = chunk32&7; hi_half = c ≥ 2; sh = (c&1)·16;
  - iq1_s: d = f16(blk); qh = ld16_b2(blk+34+ib·2); dl = d·(2·((qh>>12)&7)+1); bias = ((qh & 0x8000) ? −0.125 : 0.125) − 1.0; по l < 4: idx = __ldg(blk+2+ib·4+l) | ((qh>>3l)&7)<<8; g32 = __ldg(iq_dev::k_iq1s_grid + idx); g = hi_half ? (g32>>4)&mask : g32&mask; out_b[l] = pack(dl·((g>>sh)&0xF + bias), dl·((g>>(sh+8))&0xF + bias)).
  - iq1_m: sc16 = blk+48; s0..s3; d_bits = (s0>>12) | ((s1>>8)&0xF0) | ((s2>>4)&0xF00) | (s3&0xF000); sc_w = s0/s1/s2/s3 по ib; dl0 = d·(2·((sc_w >> 6(ib&1)) & 7) + 1); dl1 = d·(2·((sc_w >> (6(ib&1)+3)) & 7) + 1); по l: qhb = __ldg(blk+32+2ib+(l>>1)); qhl = (l&1) ? qhb>>4 : qhb&0xF; idx = __ldg(blk+ib·4+l) | ((qhl&7)<<8); bias = ((qhl&8) ? −0.125 : 0.125) − 1.0; g из k_iq1s_grid.
  - iq2_xxs: a0 = ld32_b2(blk+2+ib·8); a1 = ld32_b2(blk+6+ib·8); db = d·(0.5 + (a1>>28))·0.25; по l: g64 = k_iq2xxs_grid[(a0>>8l)&0xFF]; signs = unpack_iq_ksigns(a1 >> 7l); q4 = apply_sign_nib4(g64 или g64>>32, signs-нимбл); out = pack_i8x2_bf16(q4, sh, db).
  - iq2_xs: sc_b = __ldg(blk+66+ib); db0/db1 = d·(0.5 + низ/верх.4бит)·0.25; по l: q16 = ld16_b2(blk+2+(ib·4+l)·2); g64 = k_iq2xs_grid[q16 & 511]; signs = unpack_iq_ksigns(q16>>9); out = pack_i8x2_bf16(q4, sh, l<2 ? db0 : db1).
  - iq2_s: qh_b = __ldg(blk+66+ib); sc_b = __ldg(blk+74+ib); по l: qs_b = __ldg(blk+2+ib·4+l); s_b = __ldg(blk+34+ib·4+l); idx = qs_b | ((qh_b << (8−2l)) & 0x300); g64 = k_iq2s_grid[idx]; out = pack_i8x2_bf16(q4, sh, l<2 ? db0 : db1).
  - iq3_xxs: a = ld32_b2(blk+66+ib·4); db = d·(0.5 + (a>>28))·0.5; по l: q2 = ld16_b2(blk+2+(ib·4+l)·2); g = k_iq3xxs_grid[hi_half ? q2>>8 : q2&0xFF]; signs = unpack_iq_ksigns(a>>7l); out = pack_i8x2_bf16(q4, sh, db).
  - iq3_s: sc_b = __ldg(blk+106+(ib>>1)); ls = (ib&1) ? sc_b>>4 : sc_b&0xF; db = d·(1 + 2·ls); qh_b = __ldg(blk+66+ib); по l: idx = hi_half ? ((q2>>8) | ((qh_b << (7−2l)) & 0x100)) : ((q2&0xFF) | ((qh_b << (8−2l)) & 0x100)); g = k_iq3s_grid[idx]; s_b = __ldg(blk+74+ib·4+l); q4 = apply_sign_nib4(g, s-нимбл); out = pack_i8x2_bf16(q4, sh, db).

## src/kernels/moe/common.cuh (859 строк)

Общие константы/примитивы MoE-ядер (tile-геометрия, активации, компакция, epilogue, квантование Q8_1). `seppia::kernels::moe::detail`.

### Константы
- `k_h = 2304`; `k_i = 1152`; `k_experts = 128`; `k_topk = 8`; `k_max_m = k_max_decode_m`; `k_tile = k_tile_rows_decode`; `k_up_warps = k_h/128 = 18`; `k_up_slot_div = 4`; `k_down_groups = k_i/128 = 9`; `k_down_par = 2`; `k_down_warps = 18`; `k_split_warps = k_down_groups = 9`; `k_split_slot_div = 4`.
- **`MoeDims<kH, kI, kExperts>`** — k_h/k_i/k_experts; k_up_warps = kH/128; k_down_groups = kI/128; k_down_warps = groups·2; k_split_warps = groups; k_down_tiles = kH/k_tile.
- `k_fast_mxfp8 = 1`; `k_fast_fp8_block = 2`.

### Загрузки (PDL-безопасные)
- `load_ro_u4(ptr)` — arch ≥ 900: pdl_load_dep_u4; иначе __ldg.
- `load_ro_i32(ptr)` — pdl_load_dep_i32 / __ldg.
- `load_ro_f32(ptr)` — pdl_load_dep_f32 / __ldg.
- `load_rw_f32(ptr)` — pdl_load_dep_f32 / *ptr.
- `is_kquant_fast_format(fmt)` — QuantCap::kquant_fast.
- `k_q8_needs_sum<k_fmt>` = format_spec(k_fmt).needs_q8_sum.
- `is_fast_expert_format(fmt)` — QuantCap::fast_fp8_expert.
- **`dispatch_fast_fmt(fmt, fn)`** — quant::dispatch_expert_cap<fast_fp8_expert> → integral_constant<int, k_code>, k_code = mxfp8 ? k_fast_mxfp8 : k_fast_fp8_block.
- **`load_x_chunk<k_dep>(xptr, x[16])`** — 4×pdl_load_gpu_relaxed_u4 по 16B (x[4v+0..3] = q.x..w).
- **`load_x_chunk_or_zero<k_dep>(xrow, c, x[16])`** — xrow != null → load_x_chunk(xrow + 32c); иначе нули.
- `expert_factor(wfactor, e)` — wfactor ? ld_ro_weight_f32(wfactor + e) : 1.0f.
- **`slot_mask(e, lo, hi)`** — m0 = ballot(lo == e); m1 = ballot(hi == e); (uint64)m0 | m1<<32.

### Активации
- `using kernels::squared_relu_tanh_act`.
- **`swiglu_act<k_softcap>(gate_f32, up_f32, swiglu_limit)`** — gate/up = round_bf16; softcap: sig = 1/(1+exp(−gate)); __fmul_rn(__fmul_rn(tanhf(gate·0.25)·4, sig), tanhf(up·0.04)·25); иначе g = limit > 0 ? min(gate, limit) : gate; u = clamp(up, ±limit); sig; __fmul_rn(__fmul_rn(g·sig), u).
- **`enum class UpActMode : uint8_t`** — {nongated_sqrelu_tanh = 0, gated_interleaved = 1, gated_interleaved_softcap = 2, gated_split = 3, gated_split_softcap = 4}.
- **`resolve_up_act_mode(layout, shape)`** — nongated → nongated_sqrelu_tanh; split → gated_split(_softcap по shape.softcap_act); иначе gated_interleaved(_softcap).
- `as_float2(Float2*)` — reinterpret в float2 (static_assert размера).
- **`eval_up_act_bf16<ActMode>(a, b, swiglu_limit, act_clamp)`** — nongated → f32_to_bf16_bits(squared_relu_tanh_act(a, act_clamp)); softcap-режимы → swiglu_act<true>(a, b, limit); иначе swiglu_act<false>.
- `expert_block_qk(fmt)` / `expert_row_bytes(fmt, cols)` — прокси quant::.
- **`exl3_swiglu<Softcap>(g, u)`** — Softcap: k_cap = 30; gs = (30·tanhf(g/30))/(1+exp(−g)); gs·(30·tanhf(u/30)); иначе (g/(1+exp(−g)))·u.
- **`conv4_residual(cw (float4), v3, v2, v1, v0)`** — k_inv_sqrt5 = 1/2.2360679774997896; acc = cw.x·v3 + cw.y·v2 + cw.z·v1 + cw.w·v0 (fmul/fadd_rn); (acc + v0)·k_inv_sqrt5.
- **`up_row_pair<k_split, kI>(e, tile, g, row0, row1)`** — k_r = 2·kI; row0 = split ? e·k_r + tile·8 + g : e·k_r + tile·k_tile + g; row1 = split ? row0 + kI : row0 + 8.
- **`for_each_unique_slot<k_loop>(idx, nslots, lo, hi, fn)`** — !k_loop: slot = blockIdx.y; e = pdl_load_dep_i32(idx + slot); e < 0 → return; mask = slot_mask(e, lo, hi); ffsll(mask)−1 == slot → fn(slot, e, mask); k_loop: цикл slot = blockIdx.y..nslots шаг gridDim.y; e = __shfl_sync(slot < 32 ? lo : hi, slot & 31); аналогично.
- **`xrow_for_mask<kI>(act, mask, g, m)`** — kmask = g < m ? (mask >> 8g) & 0xFF : 0; kmask != 0 → act + (g·k_topk + ffs(kmask)−1)·kI; иначе null.
- **`load_act_chunk_or_zero<k_dep, kI>(act, mask, g, m, c, x[16])`** — kmask != 0 → load_x_chunk(act + (g·k_topk + ffs−1)·kI + 32c); иначе нули.
- **`store_up_tile<k_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d[4], red[k_warps][32][4], tile_out[k_tile][k_max_m+1], out, delta_gu, swiglu_limit)`** — red[warp][lane][v] = d[v]; __syncthreads; warp != 0 → return; s[v] = Σ_ww red[ww][lane][v]; tile_out[g][2t]/[2t+1] = s[0]/s[1]; tile_out[g+8][2t]/[2t+1] = s[2]/s[3]; __syncwarp; по idx2 = lane..8m шаг 32: p = idx2&7; n = idx2>>3; kmask = (mask >> 8n) & 0xFF; kmask != 0: gate = k_split ? tile_out[p][n] : tile_out[2p][n]; up = k_split ? tile_out[p+8][n] : tile_out[2p+1][n]; delta_gu == null → ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up, limit)); по битам kmask: out[(n·k_topk + k)·kI + tile·8 + p] = ab; иначе: dg = delta_gu[oi]; out[oi] = bf16(swiglu(gate + dg.x, up + dg.y)).
- `dot_bf16x2_16(a[16], b[16])` — Σ fmaf(lo, lo, fmaf(hi, hi)) по 16 словам.
- **`decode_tree_ancestors(mask, mm, i1, i2, i3)`** — anc = mask & prefix_bitmask_u64(mm); i1 = 2, i2 = 1, i3 = 0; anc != 0: p1 = 63−clzll(anc); i1 = 3 + p1; anc ^= 1<<p1; anc != 0: p2 = 63−clzll; i2 = 3 + p2; anc ^= 1<<p2; i3 = anc ? 3 + 63−clzll(anc) : 2; иначе i2 = 2, i3 = 1.
- **`apply_down_epilogue<TileCols, Tree, kH>(tile, m, sbuf[k_max_m][TileCols], conv_w, conv_state, out, conv_hist, tree_mask, hidden_rt)`** — hidden = kH ?: hidden_rt; col = threadIdx.x; col ≥ TileCols → return; ch = tile·TileCols + col; kH == 0 && ch ≥ hidden → return; conv_w == null → по mm < m: out[mm·hidden + ch] = sbuf[mm][col]; return; cw = float4(conv_w + 4ch); Tree: load_e(idx) = idx < 3 ? conv_state[idx·hidden + ch] (pdl_load_dep_f32) : sbuf[idx−3][col]; по mm < m: decode_tree_ancestors(tree_mask[mm] (pdl_load_gpu_relaxed_u64), mm, i1, i2, i3); v0 = sbuf[mm][col]; out[mm·hidden + ch] = conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0); conv_hist → v0; return; иначе ext[k_max_m+3]: ext[0..2] = conv_state[ch], [hidden+ch], [2·hidden+ch] (pdl_load_dep_f32); ext[mm+3] = mm < m ? sbuf[mm][col] : 0; по mm < m: out = conv4_residual(cw, ext[mm], ext[mm+1], ext[mm+2], ext[mm+3]); conv_hist → ext[mm+3]; затем select-цикл (избегает spill в local memory): по j < 3: v = ext[j]; по mm = 1..k_max_m: v = mm ≤ m ? ext[mm+j] : v; conv_state[j·hidden + ch] = v.
- **`compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo)`** — lane; lo = lane < nslots ? pdl_load_dep_i32(idx+lane) : −1; hi = lane+32 < nslots ? idx[lane+32] : −1; m_lo = __match_any_sync(lo); first_lo = lo ≥ 0 && ffs(m_lo)−1 == lane; nslots ≤ 32: b_lo = ballot(first_lo); first_lo → u = popc(b_lo & ((1<<lane)−1)); uexp[u] = lo; umask[u] = m_lo; lane == 0 → *nuniq = popc(b_lo); return; иначе: сброс first_lo_slot[0..kExperts/4) = 0xFFFFFFFF; hi_for_lo[lane] = 0; syncwarp; first_lo → first_lo_slot[lo] = lane; syncwarp; m_hi = match_any(hi); first_hi_local; prev = first_lo_slot[hi]; first_hi_local && prev != 0xFF → hi_for_lo[prev] = m_hi; syncwarp; first_hi = first_hi_local && prev == 0xFF; b_lo/b_hi; n_lo = popc(b_lo); first_lo → uexp[u] = lo; umask[u] = m_lo | hi_for_lo[lane]<<32; first_hi → u = n_lo + popc(b_hi & lower); uexp[u] = hi; umask[u] = m_hi<<32; lane == 0 → nuniq = n_lo + popc(b_hi).
- **`load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, nuniq, first_lo_slot, hi_for_lo)`** — lane < nslots → swts[lane] = pdl_load_dep_f32(wts+lane); lane+32 < nslots → swts[lane+32]; compact_unique_warp0.
- **`finish_down_16r_tile<kH, kWarps, Tree, SplitU>(tile, sp, tid, m, wred[kWarps][k_max_m][16], sbuf[k_max_m][16], split_partial, split_counters, conv_w, conv_state, out, conv_hist, tree_mask, hidden_rt)`** — k_rows = 16; hidden; tile_row = tile·16; active = tid < m·16; r = tid&15; mi = tid>>4; s = Σ_wp fadd_rn(wred[wp][mi][r]); SplitU: __stcg(split_partial + (tile·2 + sp)·(k_max_m·16) + tid, s); syncthreads; tid == 0: ticket = atom.add.acq_rel.gpu.global.u32(split_counters + tile); s_last = ticket == 1; s_last → split_counters[tile] = 0; syncthreads; s_last == 0 → pdl_trigger; return; иначе active: s = fadd_rn(__ldcg(p0), __ldcg(p0 + tile_stride)); иначе pdl_trigger; active: rounded = round_bf16(s); !Tree && conv_w == null → out[mi·hidden + tile_row + r] = rounded; иначе sbuf[mi][r] = rounded; Tree || conv_w → syncthreads + apply_down_epilogue<16, Tree, kH>; SplitU → pdl_trigger.
- **`compact_unique_any_experts_warp0(idx, wts, nslots, uexp, umask, swts, nuniq)`** — swts: lane/lane+32 < nslots → pdl_load_dep_f32; lo/hi как выше; m_lo = match_any; first_lo; b_lo = ballot; n_lo = popc; first_lo → uexp[u]/umask[u] = m_lo; nslots ≤ 32 → nuniq = n_lo, return; syncwarp; m_hi = match_any(hi); first_hi_local; matched_u: линейный поиск hi в uexp[0..n_lo); найдено → umask[matched_u] |= m_hi<<32; first_hi = first_hi_local && !matched; b_hi = ballot(first_hi); first_hi → u = n_lo + popc(b_hi & lower); uexp[u] = hi; umask[u] = m_hi<<32; lane == 0 → nuniq = n_lo + popc(b_hi).
- **`apply_down_epilogue_m1<kH>(ch, s0, conv_w, conv_state, out, conv_hist, hidden_rt)`** — conv_w == null → out[ch] = s0; cw = float4(conv_w + 4ch); e0/e1/e2 = load_rw_f32(conv_state + {0, hidden, 2·hidden} + ch); out[ch] = conv4_residual(cw, e0, e1, e2, s0); conv_hist → s0; conv_state[ch] = e1; [hidden+ch] = e2; [2·hidden+ch] = s0.

### Диспетчеры/объявления
- `using l2::dispatch_evict`.
- **`dispatch_tile_spec(shape, err, fn)`** — swiglu && matches(2304,1152,128) → MoeDims<2304,1152,128>; matches(2048,512,256) → MoeDims<2048,512,256>; иначе SEPPIA_CHECK(false).
- **`dispatch_expert_format(fmt, fn)`** — switch: nvfp4, mxfp8, bf16, fp8, fp8_block, int8, q4_0, q5_0, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, mxfp4, q4_1, q5_1, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, mxfp8_block32 → integral_constant; exl3/f32/f16/fp8_e5m2/mxfp6_e3m2/mxfp6_e2m3/int4/aqlm/tq1_0/tq2_0/q8_1/q8_k → break (не поддерживаются); SEPPIA_UNREACHABLE.
- **`Q8SumBuf<kNeed, kRows, kBlocks>`** — {int16_t v[kRows][kBlocks]}; specialization false → {int16_t v[1][1]}.
- **`quantize_q8_1_coop<kThreads, kMaxRows, kCols, kNeedSum>(src, rows, q_qs[kMaxRows][kCols/32][8], q_d[kMaxRows][kCols/32], q_sum)`** — k_blocks = kCols/32; k_groups = kThreads>>2; grp = tid>>2; t = tid&3; gmask = 0xF << ((tid&31) & ~3); total = rows·k_blocks; цикл bi = grp..total шаг k_groups: r = bi/k_blocks; b = bi − r·k_blocks; v = pdl_load_gpu_relaxed_u4(src + r·kCols + b·32 + t·8); vm = hmax2(habs2(v.x/y), hmax2(habs2(v.z/w))) (amax по 8 bf16); fm = bfloat1622float2(vm); amax = fmax; amax = fmax(shfl_xor(gmask, amax, 2)); (…, 1); nonzero = amax ≥ 1e-30; d = nonzero ? amax/127 : 0; inv_d = nonzero ? 127·frcp_rn(amax) : 0; q0/q1 = f32x4_to_i8x4(f0/f1/f2/f3, inv_d); q_qs[r][b][2t]/[2t+1]; kNeedSum: sq = dp4a(q0, 0x01010101, dp4a(q1, 0x01010101, 0)); sq += shfl_xor(2); += shfl_xor(1); t == 0 → q_sum.v[r][b] = int16(sq); t == 0 → q_d[r][b] = d.
- Объявления: `launch_quantize_q8_mma_u4(act, nslots, inter, q8_qs, q8_ds, enable_pdl, stream)`; `up_s8tc(x_bf16, m, idx, expert, out_bf16, policy, stream, shape, delta_gu = null, ws = null)`; `down_s8tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape)`; `supports_mxfp4_up_decode/down_decode`; `up_mxfp4_decode`; `down_mxfp4_decode`; `supports_iq_dp4a_up_decode/down_decode`; `up_iq_dp4a`; `down_iq_dp4a`.
- **`is_accelerated_decode_moe_fmt(fmt)`** — mxfp4 || iq1_s || iq1_m || iq2_xxs || iq2_xs || iq2_s || iq3_xxs || iq3_s || q2_k.
- **`dispatch_up_act_mode(mode, fn)`** — switch UpActMode → integral_constant; SEPPIA_UNREACHABLE.
- **`dispatch_exl3_moe_bits(bits, fn)`** — 2/3/4 → integral_constant; иначе SEPPIA_CHECK(false, "moe::exl3: unsupported bitrate (expected 2, 3, or 4)").
- Объявления: `up_kquant(x_bf16, m, idx, expert, out_bf16, policy, split, softcap, evict_first, enable_pdl, stream)`; `down_kquant(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask, ws, policy, use_tree, evict_first, enable_pdl, stream)`; при SEPPIA_HAS_SM120A: `up_120a(x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl, shape, stream, delta_gu = null)`; `down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, evict_first, enable_pdl, shape, stream)`.

## src/kernels/moe/down_fast_stream.cuh (576 строк)

Потоковые down-ядра m==1/m>1 для fast-форматов (fp8_block, mxfp8). `seppia::kernels::moe::detail::<SEPPIA_MOE_KERNEL_NS>`.

### Хелпер
- **`finish_down_m1_ybuf<k_rows, k_stride, kH>(tile, ybuf[k_topk][k_stride], wts, conv_w, conv_state, out, conv_hist)`** — __syncthreads; pdl_trigger; threadIdx.x < k_rows: r = tid; s = Σ_u fadd_rn(fmul_rn(pdl_load_gpu_relaxed_f32(wts + u), ybuf[u][r])); apply_down_epilogue_m1<kH>(tile·k_rows + r, round_bf16(s), ...).

### Ядра
- **`moe_down_m1_fp8_block_kernel<kH, kI, E, kRows = 4>`** — `__launch_bounds__(k_topk·32, 4)`; static_assert kI % 512 == 0, kH % kRows == 0; k_steps = kI/512; k_cb = FastLayout<2>::code_bytes(kI); SMEM ybuf[k_topk][kRows+1]; warp = tid>>5; lane; tile = blockIdx.x; wpol; e = pdl_load_dep_i32(idx + warp); e < 0 → pdl_wait, lane == 0 → ybuf[warp][r] = 0; иначе row0 = e·kH + tile·kRows; xrow = act + warp·kI; acc[kRows] = 0; prefetch nxt[r] = ld_stream_256b<E>(w + (row0+r)·k_cb + lane·16); pdl_wait; accum_step(cur, s): xoff = s·512 + lane·16; x0/x1 = pdl_ldg_dep_u4(xrow + xoff/+8); sb = s·4 + (lane>>3); по r: acc[r] = fmaf(dot_fp8_u4_bf16(cur[r], x0, x1), ld_ro_weight_f32(sr + sb), acc[r]), sr = (float*)FastLayout<2>::scale_row_ptr(ws, row0+r, kI); k_steps == 1 → accum_step(nxt, 0); иначе цикл с prefetch следующего шага; по r: warp_reduce_sum(acc[r]); lane == 0 → ybuf[warp][r] = round_bf16(v); finish_down_m1_ybuf<kRows, kRows+1, kH>.
- **`moe_down_multi_fp8_block_kernel<kH, kI, kExperts, kRows, kWarps, E, Tree>`** — `__launch_bounds__(kWarps·32, kWarps ≤ 4 ? 8 : 4)`; static_assert kI % 512 == 0, kH % 128 == 0, 128 % kRows == 0, kRows ∈ {2, 4}; k_steps = kI/512; k_row_shift = kRows == 4 ? 2 : 1; SMEM: uexp/umask/swts[k_topk·k_max_m], first_lo_slot[kExperts], hi_for_lo[32], nuniq, wacc[kWarps][k_max_m][kRows], sbuf[k_max_m][kRows]; warp == 0 → load_wts_and_compact_warp0; lane < m·kRows → wacc[warp][lane>>k_row_shift][lane & (kRows−1)] = 0; __syncthreads; u_count = nuniq; row_off = tile·kRows; **k_steps == 1**: warp < u_count → prefetch nxt[r] (row0 = uexp[warp]·kH + row_off); pdl_wait; цикл u = warp..u_count шаг kWarps: cur = nxt; sc = ld_ro_weight_f32(scale_row_ptr + (lane>>3)); prefetch следующего u; mask = umask[u]; по битам sl: xrow = act + sl·kI + lane·16; x0/x1 = pdl_ldg_dep_u4; mi = sl>>3; wt = swts[sl]; по r: v = warp_reduce_sum(dot_fp8_u4_bf16(cur[r], x0, x1)·sc); lane == 0 → wacc[warp][mi][r] = fadd_rn(wacc, fmul_rn(wt, round_bf16(v))); **иначе**: pdl_wait; цикл u: по битам sl: acc[r] = 0; по s < k_steps: xoff = s·512 + lane·16; x0/x1 из act; sc = ld_ro_weight_f32(sr + s·4 + (lane>>3)); по r: cw = ld_stream_256b(w + (row0+r)·k_cb + xoff); acc[r] = fmaf(dot_fp8_u4_bf16(cw, x0, x1), sc, acc[r]); mi/wt; по r: warp_reduce_sum → wacc += wt·round_bf16(v); финал: __syncthreads; pdl_trigger; tid < m·kRows: r = tid & (kRows−1); mi = tid>>k_row_shift; s = Σ_wp wacc[wp][mi][r]; rounded = round_bf16(s); !Tree && conv_w == null → out[mi·kH + row_off + r] = rounded; иначе sbuf[mi][r]; Tree || conv_w → __syncthreads + apply_down_epilogue<kRows, Tree, kH>.
- **`moe_down_m1_warp_kernel<kH, kI, k_fmt, E, kRows = 8>`** — `__launch_bounds__(k_topk·32, kRows ≤ 2 ? 6 : 4)`; static_assert k_fmt ∈ {1,2}, kRows ∈ {2,4,8}; k_k = kI; k_r = kH; k_lpr = 32/kRows; k_lpr_shift = kRows == 8 ? 2 : (kRows == 4 ? 3 : 4); k_steps = kI/(k_lpr·32); static_assert kI % (k_lpr·32) == 0; k_cb = FastLayout<k_fmt>::code_bytes; SMEM ybuf[k_topk][kRows+1]; g = lane>>k_lpr_shift; t = lane & (k_lpr−1); tile = blockIdx.x; e = pdl_load_dep_i32(idx + warp); e < 0 → pdl_wait; t == 0 → ybuf[warp][g] = 0; иначе row = e·k_r + tile·kRows + g; wrow = w + row·k_cb; srow = FastLayout<k_fmt>::scale_row_ptr(ws, row, k_k); xrow = act + warp·k_k; nxt = load_fast_chunk<k_fmt, E>(wrow, srow, t, wpol); pdl_wait; acc = 0; accum_chunk(cur, c): xv[16] = load_x_chunk(xrow + 32c); acc += dot_fp8_chunk<k_fmt>(cur, xv); k_steps == 1 → accum_chunk(nxt, t); иначе цикл: cur = nxt; c = k_lpr·step + t; prefetch (c + k_lpr); accum_chunk; редукция по off = k_lpr/2..1: acc += shfl_xor(acc, off); t == 0 → ybuf[warp][g] = round_bf16(acc); finish_down_m1_ybuf<kRows, kRows+1, kH>.
- **`moe_down_m1_stream2_mxfp8_kernel<E>`** — `__launch_bounds__(128, 8)`; k_k = k_i (1152); k_r = k_h (2304); k_cb/k_sb = FastLayout<1>; k_u4_row = k_cb/16; k_rows = 2; SMEM: sc_sh[k_topk][k_rows·k_sb] (uint8), ybuf[k_topk][k_rows]; exp_slot = tid>>4; hl = tid&15; tile = blockIdx.x; e = __ldg(idx + exp_slot); e < 0 → pdl_wait; hl == 0 → ybuf = 0; иначе row_base = e·k_r + tile·k_rows; wbase = w + row_base·k_cb; xrow = act + exp_slot·k_k; hmask = lane_group_mask<16>(); load_stream_u32_16<(k_rows·k_sb)/4, E>(sc_u32, ws + row_base·k_sb, hl, wpol); ring[3]: ring[s] = ld_stream_256b(wbase + 16·(16s + hl)); __syncwarp(hmask); pdl_wait; a0 = a1 = 0; цикл base = 0, 3, 6: по b < 3: s = base + b; q = ring[b]; s+3 < 9 → ring[b] = ld_stream_256b(wbase + 16·(16(s+3) + hl)); iu = 16s + hl; is_r1 = s > 4 || (s == 4 && hl ≥ 8); u_in_row = is_r1 ? iu − k_u4_row : iu; d = dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu>>1], xrow + 16·u_in_row); a0/a1 += d; half_warp_reduce_sum(a0/a1); hl == 0 → ybuf[exp_slot][0/1] = round_bf16; finish_down_m1_ybuf<2>.
- **`moe_down_multi_stream_mxfp8_kernel<kH, kI, kExperts, E, Tree>`** — `__launch_bounds__(128, 8)`; static_assert kH == 2304 && kI == 1152; k_cb/k_sb = FastLayout<1>; k_rows = 2; k_tiles = kH/2; k_row_units = k_cb/16; SMEM: uexp/umask/swts, first_lo_slot, hi_for_lo, nuniq, sc_sh[8][k_rows·k_sb] (alignas 16), wacc[8][k_max_m][k_rows], sbuf[k_max_m][k_rows]; hw = tid>>4; hl = tid&15; hmask; grid_x = gridDim.x; tid < 32 → load_wts_and_compact_warp0; __syncthreads; pdl_wait; u_count = nuniq; accum_slot(sl, a0, a1): half_warp_reduce_sum ×2; hl == 0: mi = sl>>3; wt = swts[sl]; wacc[hw][mi][0/1] += wt·round_bf16(a0/a1); цикл tile = blockIdx.x..k_tiles шаг grid_x: hl == 0 → обнуление wacc[hw][mi][0/1] (mi < m); tile_row = tile·k_rows; цикл u = hw..u_count шаг 8: e = uexp[u]; mask = umask[u]; mask == 0 → continue; row_base = e·kH + tile_row; wbase = w + row_base·k_cb; load_stream_u32_16 (scale в SMEM); load_step(s) = ld_stream_256b(wbase + 16·(16s + hl)); q0 = load_step(0); q1 = load_step(1); __syncwarp(hmask); по битам mask: sl0/sl1 (попарная обработка двух слотов: dot_mxfp8_u4_bf16_2 по x0/x1; один слот — dot_mxfp8_u4_bf16); 9 шагов s: q = q0; q0 = q1; s+2 < 9 → q1 = load_step(s+2); iu = 16s + hl; is_r1; u_idx = is_r1 ? iu − k_row_units : iu; d = dot(q, sc_sh[hw][iu>>1], x + 16·u_idx); a0/a1 накопление; accum_slot(sl0/sl1); mask != 0 → q0/q1 = load_step(0/1); u + 8 < u_count → __syncwarp(hmask); __syncthreads; tid < m·k_rows: r = tid&1; mi = tid>>1; s = Σ_g wacc[g][mi][r]; sbuf[mi][r] = round_bf16(s); __syncthreads; last_tile = tile + grid_x ≥ k_tiles; last_tile → pdl_trigger; apply_down_epilogue<k_rows, Tree, kH>; !last_tile → __syncthreads.

## src/kernels/moe/up_fast.cuh (503 строки)

Up-проекции (gate/up) для fast-форматов: compact, m1 fp8_block, mxfp8-потоковые. `seppia::kernels::moe::detail::<SEPPIA_MOE_KERNEL_NS>`.

### Хелпер
- **`store_swiglu_slot<k_softcap>(oi, ag, au, delta_gu, out, swiglu_limit)`** — delta_gu != null → dg = delta_gu[oi]; ag += dg.x; au += dg.y; out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au, limit)).

### Ядра
- **`moe_up_compact_kernel<kH, kI, kExperts, k_fmt, k_split, k_m1, k_softcap, E>`** — `__launch_bounds__((kH/128)·32, 1)`; k_k = kH; k_cb = FastLayout<k_fmt>::code_bytes(k_k); SMEM: red[k_up_warps][32][4], tile_out[k_tile][k_max_m+1], uexp/umask[k_topk·k_max_m], first_lo_slot[kExperts], hi_for_lo[32], nuniq; lane/warp; g = lane>>2; t = lane&3; tile = blockIdx.x; c = 4·warp + t; pol = l2::policy<E>(); pdl_wait; pdl_trigger;
  - **k_m1**: u = blockIdx.y; e = pdl_load_dep_i32(idx + u); e < 0 → warp == 0 && lane < 8: out[u·kI + tile·8 + lane] = 0; return; up_row_pair<k_split, kI>(e, tile, g, row0, row1); fw = {load_fast_chunk(row0), load_fast_chunk(row1)} (scale_row_ptr); d[4] = 0; mma_fast_weights<k_fmt>(fw, g == 0 ? x : null, c, d); t == 0 → red[warp][g][0] = d[0]; red[warp][g][2] = d[2]; __syncthreads; warp != 0 → return; lane < k_tile: r = lane&7; hi = lane>>3; s = Σ_ww red[ww][r][hi ? 2 : 0]; tile_out[lane][0] = s; __syncwarp; lane < 8: gate = k_split ? tile_out[lane][0] : tile_out[2·lane][0]; up = k_split ? tile_out[lane+8][0] : tile_out[2·lane+1][0]; oi = u·kI + tile·8 + lane; delta_gu → gate/up += dg; out[oi] = bf16(swiglu_act<k_softcap>); return.
  - **multi**: nslots = m·k_topk; warp == 0 → compact_unique_warp0; __syncthreads; u_count = nuniq; blockIdx.y ≥ u_count → return; цикл u = blockIdx.y..u_count шаг gridDim.y: e = uexp[u]; up_row_pair; fw; on = g < m && ((umask[u] >> 8g) & 0xFF) != 0; d = 0; mma_fast_weights(fw, on ? x + g·k_k : null, c, d); store_up_tile<k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, umask[u], d, red, tile_out, out, delta_gu, swiglu_limit); u + gridDim.y < u_count → __syncthreads.
- **`moe_up_m1_fp8_block_kernel<kH, kI, k_split, k_softcap, E>`** — `__launch_bounds__(128, 8)`; static_assert kH % 512 == 0, kI % 4 == 0; k_steps = kH/512; k_cb = FastLayout<2>::code_bytes(kH); warp; lane; task = blockIdx.x·4 + warp; exp_slot = task & (k_topk−1); col = task >> 3; wpol; pdl_wait; e = pdl_load_dep_i32(idx + exp_slot); e < 0 → lane == 0: out[exp_slot·kI + col] = 0; pdl_trigger; return; g_row = k_split ? e·2kI + col : e·2kI + 2·col; u_row = k_split ? g_row + kI : g_row + 1; wg_row/wu_row; sg_row/su_row = (float*)scale_row_ptr; ng/nu = ld_stream_256b(wg/wu_row + lane·16); ag = au = 0; по s < k_steps: cg/cu = ng/nu; s+1 < k_steps → prefetch (noff = (s+1)·512 + lane·16); xoff = s·512 + lane·16; x0/x1 = pdl_ldg_dep_u4(x + xoff/+8); sb = s·4 + (lane>>3); scg/scu = ld_ro_weight_f32(sg/su_row + sb); ag = fmaf(dot_fp8_u4_bf16(cg, x0, x1), scg, ag); au — SCU; ag/au = warp_reduce_sum; pdl_trigger; lane == 0 → store_swiglu_slot<k_softcap>(exp_slot·kI + col, ag, au, delta_gu, out, swiglu_limit).
- **`moe_up_m1_stream_mxfp8_interleaved_kernel<kH, kI, k_softcap, E>`** — `__launch_bounds__(128, 8)`; static_assert kH == 2304 && kI == 1152 && k_topk == 8; k_cb/k_sb = FastLayout<1>; k_u4_row = k_cb/16; k_total_tasks = k_topk·kI; SMEM: sc_sh[k_topk][2·k_sb] (uint8), x_sh[2][k_u4_row] (uint4); hw = tid>>4; hl = tid&15; stride = k_topk·grid_x; task0 = hw·grid_x + blockIdx.x; exp_slot = task0 & (k_topk−1); hmask = lane_group_mask<16>(); pdl_wait; по u = tid..k_u4_row шаг 128: x_sh[0][u] = pdl_load_gpu_relaxed_u4(x + 16u); x_sh[1][u] = (... + 16u + 8); e = pdl_load_gpu_relaxed_i32(idx + exp_slot); exp_row_base = e ≥ 0 ? e·2kI : 0; out_exp_base = exp_slot·kI; __syncthreads; e < 0 → hl == 0: по task: out[out_exp_base + (task>>3)] = 0; pdl_trigger; return; цикл task = task0..k_total_tasks шаг stride: col = task>>3; row = exp_row_base + 2·col; wbase = w + row·k_cb; load_stream_u32_16<(2·k_sb)/4, E>(sc_u32, ws + row·k_sb, hl, wpol); ring[3] = ld_stream_256b(wbase + 16·(16s + hl)); __syncwarp(hmask); ag = au = 0; цикл base = 0..18 шаг 3: по b < 3: s = base + b; q = ring[b]; s+3 < 18 → ring[b] = prefetch; iu = 16s + hl; is_up = s ≥ 9; u_in_row = is_up ? iu − k_u4_row : iu; d = dot_mxfp8_u4_bf16_vals(q, sc_sh[hw][iu>>1], x_sh[0][u_in_row], x_sh[1][u_in_row]); ag/au += d; ag/au = half_warp_reduce_sum; hl == 0 → store_swiglu_slot<k_softcap>(out_exp_base + col, ag, au, delta_gu, out, swiglu_limit); task + stride < k_total_tasks → __syncwarp(hmask); pdl_trigger.
- **`moe_up_multi_stream_mxfp8_interleaved_kernel<kH, kI, kExperts, k_softcap, E>`** — `__launch_bounds__(128, 6)`; static_assert kH == 2304 && kI == 1152; k_steps = 18; k_row_units = k_cb/16; SMEM: uexp/umask, first_lo_slot, hi_for_lo, nuniq, sc_sh[8][2·k_sb] (alignas 16); hw/hl; pdl_wait; tid < 32 → compact_unique_warp0<kExperts>(idx, m·k_topk, ...); __syncthreads; total_tasks = nuniq·kI; stride = gridDim.x·8; цикл task = blockIdx.x·8 + hw..total_tasks шаг stride: u = task/kI; col = task − u·kI; e = uexp[u]; mask = umask[u]; tok_mask = Σ mi < m && (mask >> 8mi) & 0xFF → 1<<mi; tok_mask == 0 → continue; row = e·2kI + 2·col; wg = w + row·k_cb; load_stream_u32_16 (scale в SMEM); load_w_step(s) = ld_stream_256b(wg + 16·(16s + hl)); finish_tok(mi, ag, au): half_warp_reduce_sum ×2; hl == 0: km = (mask >> 8mi) & 0xFF; delta_gu == null → ab = bf16(swiglu(ag, au)); по битам km: out[(mi·k_topk + k)·kI + col] = ab; иначе store_swiglu_slot по битам; q0 = load_w_step(0); q1 = load_w_step(1); __syncwarp(hmask); по битам tok_mask: mi0; x0 = x + mi0·kH; tok_mask == 0 → один токен: 18 шагов (q0/q1 ring, s+2 < 18 → prefetch; ic = 16s + hl; is_up = s ≥ 9; u_idx; d = dot_mxfp8_u4_bf16(q, sc_sh[hw][ic>>1], x0 + 16·u_idx); ag/au); finish_tok(mi0); иначе mi1; x1; два потока d = dot_mxfp8_u4_bf16_2 (ag0/au0/ag1/au1); finish_tok(mi0/mi1); tok_mask != 0 → q0/q1 = load_w_step(0/1); task + stride < total_tasks → __syncwarp(hmask); pdl_trigger.

### Лончер
- **`launch_up_fast_impl<kH, kI, kExperts, k_fmt, k_softcap>(x, m, idx, expert, out, policy, split, evict_first, enable_pdl, stream, delta_gu, swiglu_limit)`** — static_assert k_fmt ∈ {1, 2}; D = MoeDims; w = expert.w13; ws = expert.w13_scale; sms = policy.sms > 0 ? policy.sms : 82; gy = m == 1 ? k_topk : min(m·k_topk, k_fmt == 2 ? (sms ≥ 100 ? 48 : 24) : 16); grid = (2·kI/k_tile, gy); dispatch_bool(split) × dispatch_evict(evict_first):
  - kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1 && !split: m == 1 → grid_x = pick_persistent_grid(k_topk·kI, k_topk, sms, 4); moe_up_m1_stream_mxfp8_interleaved_kernel<2304, 1152, k_softcap, ev> grid (grid_x), 128, enable_pdl; m ∈ 2..6 → grid_x = sms·8; moe_up_multi_stream_mxfp8_interleaved_kernel<2304, 1152, 128, k_softcap, ev> grid (grid_x), 128, pdl=false;
  - k_fmt == 2 && kH % 512 == 0 && kI % 4 == 0 && m == 1 → moe_up_m1_fp8_block_kernel<kH, kI, split, k_softcap, ev> grid ((k_topk·kI)/4), 128, enable_pdl;
  - иначе dispatch_bool(m == 1) → moe_up_compact_kernel<kH, kI, kExperts, k_fmt, split, m1, k_softcap, ev> grid (2·kI/k_tile, gy), (k_up_warps·32), enable_pdl.

## src/kernels/moe/spill_ring.cu (512 строк)

Spill-ring: выгрузка off-card expert-строк в host-pinned память + слияние результатов. `seppia::kernels::moe` (+ `cache`).

### Константы/PTX-хелперы
- `k_ring_threads = 256`; `k_merge_threads = 256`; `k_warm_ctas = 64`; `k_max_ring_rows = 32`.
- `bell_load_acquire_sys(ptr)` — ld.acquire.sys.global.u32.
- `bell_store_release_sys(ptr, val)` — st.release.sys.global.u32.
- `sys_store_relaxed_i32/u32/f32(ptr, val)` — st.relaxed.sys.global.{s32,u32,f32}.
- `sys_load_relaxed_f32(ptr)` — ld.relaxed.sys.global.f32.
- `gpu_load_acquire_u32(ptr)` — ld.acquire.gpu.global.u32; `gpu_store_release_u32` — st.release.gpu.
- `prefetch_l2_line(ptr)` — prefetch.global.L2.
- `warp_reduce_or(v)` — shfl_xor 16..1.
- `is_off_card(e, experts, slot_table)` — e ≥ 0 && (experts ≤ 0 || e < experts) && slot_table[e] < 0.

### Ядро ring
- **`moe_ring_kernel(args, zero_opaque)`** — `__launch_bounds__(256)`; pdl_wait_fenced(zero_opaque); SMEM: sh_off_row_mask, sh_ticket, sh_abort (tid == 0 обнуляет); total_pairs = rows·top_k; цикл i = tid..total_pairs шаг 256: e = pdl_load_dep_i32(ids_dev + i); valid_e = 0 ≤ e < experts; slot = valid_e ? slot_table_dev[e] : −1; log_dst_dev → e; remapped_ids_dev[i] = slot; valid_e && slot < 0 → local_row_mask |= 1 << (i/top_k); warp_reduce_or; lane == 0 && mask → atomicOr(&sh_off_row_mask, warp_mask); __syncthreads; off_mask == 0 → pdl_launch_dependents; return; tid == 0: next_seq = (gpu_load_acquire_u32(seq_dev) + 1) & 0x3FFFFFFF; next_seq == 0 → 1; gpu_store_release_u32(seq_dev, next_seq); sh_ticket = next_seq; sh_abort = bell_load_acquire_sys(bell->abort) != 0; __syncthreads; sh_abort → pdl_launch_dependents; return; цикл i: sys_store_relaxed_i32(ids_host_dev + i, (valid_e && slot < 0) ? e : −1); по r < rows с битом в off_mask: src = x_bf16_dev + r·hidden; dst = x_host_dev + r·hidden; по ch = tid..hidden шаг 256: sys_store_relaxed_f32(dst + ch, bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(src + ch))); __syncthreads; tid == 0: meta = (rows << 16) | ((layer & 0xFF) << 8) | 1; sys_store_relaxed_u32(&bell->meta, meta); __threadfence_system(); bell_store_release_sys(&bell->ring_ticket, sh_ticket); pdl_launch_dependents.

### Ядро merge
- **`layer_has_any_miss(args, tid, lane, sh_any_miss)`** — tid == 0 → sh_any_miss = 0; __syncthreads; по i = tid..rows·top_k шаг 256: e = pdl_load_dep_i32(ids_dev + i); is_off_card → local_miss = 1; warp_miss = ballot(local_miss != 0); lane == 0 && warp_miss → atomicOr(&sh_any_miss, 1); __syncthreads; return sh_any_miss != 0.
- **`moe_merge_kernel(args, warm_ctas, ch_tiles, safe_prefetch_bytes, zero_opaque)`** — `__launch_bounds__(256)`; pdl_wait_fenced; bid = blockIdx.x; bid < warm_ctas: !layer_has_any_miss → pdl_launch_dependents; return; иначе prefetch: stride_lines = warm_ctas·256; по line = bid·256 + tid; (line+1)·128 ≤ safe_prefetch_bytes; line += stride_lines: prefetch_l2_line(prefetch_ptr + line·128); pdl_launch_dependents; return; merge_block = bid − warm_ctas; is_per_slot_output → target_pair = merge_block/ch_tiles; need_merge = is_off_card(ids[target_pair]); иначе target_row = merge_block/ch_tiles; по k < top_k: is_off_card(ids[target_row·top_k + k]) → need_merge; !need_merge → pdl_launch_dependents; return; tid == 0: expected = gpu_load_acquire_u32(seq_dev); expected == 0 → aborted = 1; иначе claim_val = (expected << 2) | 1; sync::bounded_spin_wait(64): state = gpu_load_acquire_u32(merge_state_dev); (state >> 2) == expected: (state & 2) → aborted = state & 1, завершено; иначе atomicCAS(merge_state_dev, state, claim_val) == state → is_poller; !claimed_or_done → aborted = 1; is_poller → bounded_spin_wait: bell->abort → aborted; bell->done_ticket == expected → done; !done → aborted = 1; gpu_store_release_u32(merge_state_dev, (expected << 2) | 2 | aborted); иначе (не poller, !aborted) → bounded_spin_wait на abort/done_ticket; sh_abort = aborted; __syncthreads; sh_abort → pdl_launch_dependents; return; ch = (merge_block % ch_tiles)·256 + tid; ch < hidden: is_per_slot_output → val = sys_load_relaxed_f32(out_host_dev + target_pair·hidden + ch); w = pdl_load_dep_f32(wts_dev + target_pair); out_f32_dev[target_pair·hidden + ch] = w·val; иначе add = Σ_k fmaf(wts_dev[p], sys_load_relaxed_f32(out_host_dev + p·hidden + ch), add) по off-card p; out_f32_dev[target_row·hidden + ch] += add; pdl_launch_dependents.
- **`split_block_rank(flag, warp_base, total)`** — ballot(flag); lane == 0 → warp_base[warp] = popc; __syncthreads; warp == 0: v = lane < warps ? warp_base[lane] : 0; incl = v; shfl_up-скан (o = 1..32); lane < warps → warp_base[lane] = incl − v; lane == 31 → warp_base[32] = incl; __syncthreads; total = warp_base[32]; rank = warp_base[warp] + popc(ballot & ((1<<lane)−1)); __syncthreads.
- **`SplitSlotMapSmem`** — `{int32_t slot_of[1024]; int32_t miss_slot_of[1024]; int warp_base[33]}`.
- **`split_tiles_by_slot_map_kernel(slot_table_dev, miss_slot_map_dev, experts, in_tiles, in_tiles_n, hit_tiles, hit_n, miss_tiles, miss_n)`** — `__launch_bounds__(1024)`; SMEM SplitSlotMapSmem; tid < experts → slot_of[tid] = slot_table_dev[tid]; miss_slot_of[tid] = miss_slot_map_dev ? map[tid] : −1; __syncthreads; по i0 = 0..tiles шаг stride: i = i0 + tid; td = in_tiles[i]; slot ≥ 0 → is_hit; иначе m_slot ≥ 0 (или miss_slot_map_dev == null) → is_miss; split_block_rank(is_hit) → hit_tiles[hit_base + h_pos] (expert = slot); hit_base += h_cnt; split_block_rank(is_miss) → miss_tiles (expert = m_slot если map); tid == 0 → *hit_n/*miss_n.
- **`filter_miss_tiles_wave_kernel(miss_tiles, miss_n, wave_start, wave_end, wave_tiles, wave_n)`** — `__launch_bounds__(256)`; SMEM warp_base[33]; по i0: take = wave_start ≤ td.expert < wave_end; split_block_rank; wave_tiles[out_base + pos] (expert −= wave_start); tid == 0 → *wave_n.

### Публичные функции
- **`launch_spill_ring(args, stream, enable_pdl)`** — rows == 0 → return; SEPPIA_CHECK(rows ∈ [1, 32]; top_k/hidden/experts > 0; все указатели); pdl_launch(moe_ring_kernel, dim3(1), dim3(256), ..., args, zero_opaque).
- **`launch_spill_merge(args, stream, enable_pdl)`** — rows == 0 → return; проверки; safe_prefetch_bytes = prefetch_bytes & ~127; warm_ctas = (prefetch_ptr && safe ≥ 128) ? 64 : 0; ch_tiles = ceil_div(hidden, 256); merge_units = is_per_slot_output ? rows·top_k : rows; merge_ctas = merge_units·ch_tiles; pdl_launch(moe_merge_kernel, dim3(warm_ctas + merge_ctas), dim3(256), ..., args, warm_ctas, ch_tiles, safe_prefetch_bytes, zero_opaque).

### namespace cache
- **`split_tiles_by_slot_map(slot_table_dev, miss_slot_map_dev, experts, work, hit_tiles, hit_n, miss_tiles, miss_n, stream)`** — SEPPIA_CHECK(experts ∈ 1..1024; указатели); threads = align_up(experts, 32); kernel <<<1, threads>>>; CUDA_CHECK(cudaGetLastError).
- **`filter_miss_tiles_wave(miss_work, wave_start, wave_slots, wave_tiles, wave_n, stream)`** — SEPPIA_CHECK(wave_start ≥ 0, wave_slots > 0; указатели); kernel <<<1, 256>>>(miss_work.tiles, miss_work.tiles_n, wave_start, wave_start + wave_slots, ...); CUDA_CHECK.

## src/kernels/moe/cache.cu (595 строк)

Реализация slot-кэша expert-весов: seed/resize/remap/split_tiles/stage_batch/fill/fill_split. `seppia::kernels::moe::cache`.

### Константы/структуры (анонимный namespace)
- `k_fill_threads = 256`; `k_fill_unroll = 4`; `k_chunk_vec = 256·4 = 1024`; `k_fill_max_blocks = 16`; `k_pinned_key = ~0ull`.
- **`RemapSmem`** — `{uint64_t key[1024]; int32_t slot_of[1024]; int32_t victim[1024]; uint8_t state[1024]; int warp_base[33]}`.
- **`SplitSmem`** — `{int32_t slot_of[1024]; uint8_t seen[1024]; int warp_base[33]}`.
- **`StageSelectSmem`** — `{int32_t slot_of[1024]; int warp_base[33]}`.
- `block_rank(flag, warp_base, total)` — ballot + popc + shfl_up-скан по warp'ам; rank = warp_base[warp] + popc(ballot & lower).
- **`copy_plane_jobs<k_pdl_dep>(pl, jobs, job_expert, job_slot)`** — load_i32 = pdl_ldg_dep_i32 или *ptr; stride % 16 == 0: vec = stride>>4; chunks = ceil(vec/k_chunk_vec); items = chunks·jobs; цикл it = blockIdx.x..items шаг gridDim.x: job = it/chunks; v0 = (it − job·chunks)·k_chunk_vec + tid; dst_slot = job_slot ? load_i32(job_slot + job) : job; exp_id = load_i32(job_expert + job); src = (uint4*)(pl.src + exp_id·stride); dst = (uint4*)(pl.dst + dst_slot·stride); uint4 r[4]: по u: v = v0 + u·256 < vec → r[u] = __ldcs(src + v); затем запись dst[v] = r[u]; иначе (unaligned): по job: байтовый цикл b = tid..stride шаг 256.
- **`seed_kernel(t)`** — tid < experts: expert_slot[tid] = tid < live_slots ? tid : −1; tid < slots: slot_expert[tid] = tid < live_slots ? tid : −1; slot_stamp[tid] = 0; tid < k_ctl_words: ctl[tid] = tid == 3 ? live_slots : 0; tid == 0 → *stats = Stats{}.
- **`resize_kernel(t, new_live)`** — old_live = ctl[3]; new_live < old_live: tid ∈ [new_live, old_live): e = slot_expert[tid]; e ≥ 0 → expert_slot[e] = −1; slot_expert[tid] = −1; slot_stamp[tid] = 0; new_live > old_live: tid ∈ [old_live, new_live): slot_expert = −1; stamp = 0; __syncthreads; tid == 0 → ctl[3] = new_live.
- **`remap_kernel(t, idx, n, out_idx, zero_opaque)`** — `__launch_bounds__(1024)`; SMEM RemapSmem; clock = ctl[0] + 1; fs_base = fetch_scratch_slots; pdl_wait_fenced(zero_opaque); **быстрый путь** (n ≤ 64 && n ≤ stride && ctl[3] > 0): lane/warp; warp_base[0] = 0 (tid == 0); warp_base[1..32] = 0; __syncthreads; in = tid < n; e = pdl_ldg_dep_i32(idx + tid); valid_e; slot = expert_slot[e]; warp < 2: wmiss = any_sync(valid_e && slot < 0); lane == 0 && wmiss → atomicOr(&warp_base[0], 1); __syncthreads; warp_base[0] == 0 (все хиты): n ≤ 32 → in: valid_e → out_idx[tid] = fs_base + slot; slot_stamp[slot] = clock; иначе out_idx[tid] = −1; active = n == 32 ? 0xFFFFFFFF : (1<<n)−1; peers = match_any_sync(active, e); first = valid_e && (peers & ((1<<tid)−1)) == 0; unique_hits = popc(ballot_sync(active, first)); tid == 0: ctl[0] = clock; ctl[2] = 0; stats->hits += unique_hits; __syncthreads; pdl_launch_dependents; return; 32 < n ≤ 64: in: valid_e → out_idx = fs_base + slot; stamp; atomicOr(&warp_base[1 + (e>>5)], 1 << (e&31)); иначе −1; __syncthreads; warp == 0: cnt = lane < 32 ? popc(warp_base[1+lane]) : 0; shfl_xor-сумма; lane == 0: ctl[0] = clock; ctl[2] = 0; stats->hits += cnt; __syncthreads; pdl_launch_dependents; return. **Медленный путь (LRU)**: live = ctl[3]; tid < experts → state[tid] = 0; tid < live: stamp = slot_expert[tid] < 0 ? 0 : slot_stamp[tid] + 1; key[tid] = (stamp << 32) | tid; __syncthreads; по i: ei = pdl_ldg_dep_i32(idx + i); in-range → state[ei] = 1; __syncthreads; e = tid; slot = live > 0 ? expert_slot[e] : −1; want = state[e] != 0; slot_of[e] = slot ≥ 0 ? fs_base + slot : −1; hit = want && slot ≥ 0; miss = want && slot < 0; hit → key[slot] = k_pinned_key; slot_stamp[slot] = clock; block_rank(hit) → hits; block_rank(miss) → rank/misses; free_lru = live > hits ? live − hits : 0; accepted = min(misses, free_lru); accepted > 0 && tid < live && key[tid] != pinned: r = Σ_j (key[j] < key[tid]); r < accepted → victim[r] = tid; __syncthreads; take_lru = miss && rank < accepted; overflow_rank = rank − accepted; take_scratch = miss && rank ≥ accepted && overflow_rank < fs_base; victim = take_lru ? victim[rank] : −1; take_lru: old = slot_expert[victim]; old ≥ 0 → expert_slot[old] = −1; slot_of[old] = −1; __syncthreads; take_lru: phys_slot = fs_base + victim; expert_slot[e] = victim; slot_expert[victim] = e; slot_stamp[victim] = clock; job_slot[rank] = phys_slot; job_expert[rank] = e; slot_of[e] = phys_slot; иначе take_scratch: job_slot[rank] = overflow_rank; job_expert[rank] = e; slot_of[e] = overflow_rank; __syncthreads; по i: ei; out_idx[i] = in-range ? slot_of[ei] : −1; total_jobs = accepted + min(misses − accepted, fs_base); tid == 0: ctl[0] = clock; ctl[2] = total_jobs; stats->hits += hits; stats->misses += total_jobs; __syncthreads; pdl_launch_dependents.
- **`split_tiles_kernel(t, in_tiles, in_tiles_n, hit_tiles, hit_n, miss_tiles, miss_n, miss_experts, miss_exp_n)`** — `__launch_bounds__(1024)`; SplitSmem; tiles = *in_tiles_n; live = ctl[3]; fs_base; tid < experts: slot_of[tid] = live > 0 ? expert_slot[tid] : −1; seen[tid] = 0; __syncthreads; цикл i0: i = i0 + tid; td; i < tiles: seen[td.expert] = 1; slot = slot_of[td.expert]; is_hit = slot ≥ 0; is_miss = !is_hit; block_rank(is_hit) → hit_tiles[hit_base + h_pos] (expert = fs_base + slot); hit_base += h_cnt; block_rank(is_miss) → miss_tiles[miss_base + m_pos]; miss_base += m_cnt; __syncthreads; seen = tid < experts && seen[tid]; is_hit_exp = seen && slot_of ≥ 0; is_miss_exp = seen && slot_of < 0; block_rank(is_hit_exp) → hits; block_rank(is_miss_exp) → miss_rank/misses; is_miss_exp → miss_experts[miss_rank] = tid; tid == 0: *hit_n/*miss_n/*miss_exp_n; stats->hits/misses += .
- **`stage_select_kernel(experts, miss_tiles, miss_n, miss_experts, miss_exp_n, start, cap, out_tiles, out_n, batch_count)`** — `__launch_bounds__(1024)`; total_exp = *miss_exp_n; count = max(0, min(cap, total_exp − start)); count == 0 → out_n = 0; batch_count = 0; return; tid < experts → slot_of[tid] = −1; __syncthreads; tid < count → slot_of[miss_experts[start + tid]] = tid; __syncthreads; цикл i0: keep = slot_of[td.expert] ≥ 0; block_rank(keep) → out_tiles[out_base + pos] (expert = slot); tid == 0: *out_n = out_base; *batch_count = count.
- **`fill_kernel(t, zero_opaque)`** — `__launch_bounds__(256)`; pdl_wait_fenced; jobs_i = pdl_ldg_dep_i32((int32_t*)(ctl + 2)); jobs ≤ 0 → pdl_launch_dependents; return; по p < plane_count: copy_plane_jobs<true>(planes[p], jobs, job_expert, job_slot); pdl_launch_dependents.
- **`stage_fill_kernel(stage, miss_experts, start, batch_count)`** — `__launch_bounds__(256)`; jobs = *batch_count; jobs == 0 → return; по p < k_max_stage_planes && p < plane_count: copy_plane_jobs<false>(planes[p], jobs, miss_experts + start, null).
- `block_threads(experts)` = align_up(experts, 32).
- `validate(t)` — SEPPIA_CHECK: experts ∈ 1..1024; slots/fetch ≥ 0; slots > 0 || fetch > 0; live_slots ≥ (fetch ? 0 : 1) && ≤ slots; fetch > 0 → fetch < experts − slots; иначе slots ≤ experts; expert_slot/ctl/stats != null; plane_count ∈ 0..6.

### Публичные функции
- **`seed(t, stream)`** — validate; по plane: SEPPIA_CHECK(src/dst != null, stride > 0, 16B-выравнивание); cudaPointerGetAttributes(src) → gpu_readable (Device/Managed/Host с devicePointer == src); SEPPIA_CHECK; seed_kernel <<<1, block_threads>>>; CUDA_CHECK; по plane: live_slots > 0 → lru_dst = dst + fetch·stride; cudaMemcpyAsync(lru_dst, src, live·stride, cudaMemcpyDefault, stream).
- **`resize(t, live_slots, stream)`** — validate; min_live = fetch ? 0 : 1; SEPPIA_CHECK(live ∈ [min_live, slots]); resize_kernel <<<1, block_threads>>>; t.live_slots = live_slots; min_occupied_slots = min(·, live_slots); live < experts → has_remapped = true.
- **`remap(t, idx, n, out, stream, enable_pdl)`** — SEPPIA_CHECK(idx/out != null, n > 0; n ≤ live + fetch || live == experts); pdl_launch(remap_kernel, dim3(1), dim3(block_threads), 0, stream, enable_pdl, t, idx, n, out, zero_opaque).
- **`split_tiles(t, work, hit_tiles, hit_n, miss_tiles, miss_n, miss_experts, miss_exp_n, stream)`** — SEPPIA_CHECK(указатели); split_tiles_kernel <<<1, block_threads>>>; CUDA_CHECK.
- **`stage_batch(experts, miss_tiles, miss_n, miss_experts, miss_exp_n, start, cap, out_tiles, out_n, batch_count, stage, sms, stream)`** — SEPPIA_CHECK(входы); stage_select_kernel <<<1, block_threads(experts)>>>; grid = (sms > 0 && sms < 16) ? sms : 16; stage_fill_kernel <<<grid, 256>>>.
- **`fill(t, sms, stream, enable_pdl)`** — grid = (sms > 0 && sms < 16) ? sms : 16; pdl_launch(fill_kernel, dim3(grid), dim3(256), 0, stream, enable_pdl, t, zero_opaque).
- **`fill_split(t, sms, stream, aux, up_ready, down_ready)`** — SEPPIA_CHECK(plane_count == 2; aux != null && aux != stream; up_ready/down_ready != null && различны); plane = t (plane_count = 1); fill(plane, sms, stream); cudaEventRecord(up_ready, stream); cudaStreamWaitEvent(aux, up_ready); plane.planes[0] = t.planes[1]; fill(plane, sms, aux); cudaEventRecord(down_ready, aux).

## src/kernels/moe/s8tc_device.cuh (635 строк)

Device-примитивы s8tc-тайлового MMA (q2_k/q3_k/iq4_xs/q4_k) + worklist-построение. `seppia::kernels::moe::detail`.

### Константы/структуры
- static_assert: sizeof(MoeS8tcTileIQ4_XS/Q4_K/Q2_K/Q3_K) == 16·sizeof(Block*).
- `k_s8tc_m1_max_slots = 64`.
- `dp4a_u4(a, b)` — __dp4a по 4 компонентам uint4 (a.x..a.w с b.x..b.w), цепочка.
- **`S8tcWorklist`** (alignas 16) — `{int32_t n_active; int32_t pad[3]; int32_t uexp[64]; int32_t exp_start[64]; int32_t exp_cnt[64]; int32_t sorted_tok[64]; int32_t sorted_slot[64]}`; static_assert sizeof ≤ k_s8tc_wl_bytes.
- **`S8tcScratch`** — `{S8tcWorklist* wl; uint32_t* inter_qs; float2* inter_ds; uint32_t* sh_inter_qs; float2* sh_inter_ds; uint32_t* x_qs; float2* x_ds; float* part_f32}`.
- **`bind_s8tc_scratch(ws, m, shape, shared_inter = 0)`** — SEPPIA_CHECK(m ∈ 1..k_s8tc_max_decode_m; scratch_bytes ≥ s8tc_decode_scratch_bytes); nslots = m·top_k; inter_blks = nslots·(inter>>5); inter_qs_bytes = align_up(inter_blks·32); inter_ds_bytes = align_up(inter_blks·8); x_blks = m·(hidden>>5); x_qs_bytes = align_up(x_blks·32); layout: wl = base; off = align(k_s8tc_wl_bytes); inter_qs; inter_ds; shared_inter > 0 → sh_inter_qs/sh_inter_ds; x_qs; x_ds = (float2*)(base + off_x + x_qs_bytes); part_f32 = (float*)(base + off_x) (перекрывает x_qs/x_ds).

### Квантование
- **`quantize_block32_q8<k_neg_s>(src_blk, t, gmask, dst_qs8, dst_ds)`** — v = pdl_load_gpu_relaxed_u4(src_blk + t·8); vm = hmax2(habs2(x/y), hmax2(habs2(z/w))); amax = fmaxf(…, shfl_xor(gmask, 2), shfl_xor(gmask, 1)); valid = valid_quant_amax(amax); quant_scale_pair(amax, 127, d, inv_d); f0..f3 = bfloat1622float2; q0/q1 = valid ? f32x4_to_i8x4(…) : 0; sq = dp4a(q0, 0x01010101, dp4a(q1, …, 0)); sq += shfl_xor(2); += shfl_xor(1); s = d·sq; dst_qs8[t·2]/[t·2+1] = q0/q1; t == 0 → *dst_ds = float2(d, k_neg_s ? −s : s).

### Worklist
- **`build_s8tc_worklist_warp0(idx, nslots, top_k, s_uexp, s_umask, s_nuniq, wl_global, s_sorted_slot, s_nvalid = null)`** — compact_unique_any_experts_warp0(idx, null, nslots, s_uexp, s_umask, null, s_nuniq); __syncwarp; uc = *s_nuniq; cnt_lo = lane < uc ? popcll(s_umask[lane]) : 0; cnt_hi = lane+32 < uc ? popcll(s_umask[lane+32]) : 0; shfl_up-скан scan_lo/scan_hi (off = 1..16); total_lo = shfl(scan_lo, 31); total_hi = uc > 32 ? shfl(scan_hi, 31) : 0; start_lo = scan_lo − cnt_lo; start_hi = total_lo + scan_hi − cnt_hi; scatter_u(u, start, cnt): u ≥ uc → return; wl_global → uexp/exp_start/exp_cnt; rem = s_umask[u]; по битам: sorted_tok[p] = sl/top_k; sorted_slot[p] = sl; s_sorted_slot → sl; ++p; scatter_u(lane, start_lo, cnt_lo); uc > 32 → scatter_u(lane+32, start_hi, cnt_hi); lane == 0: wl->n_active = uc; s_nvalid → total_lo + total_hi.
- **`build_s8tc_worklist_cta256(idx, nslots, top_k, s_e, s_rep_cnt, s_start, wl_global)`** — s0 = tid; s1 = tid + 256; e0/e1 = idx (или −1); s_e[s0/s1] = e; s_rep_cnt = 0; all_lt_256 = syncthreads_and(e0 < 256 && e1 < 256); **all_lt_256**: rank0/rank1 = atomicAdd(&s_rep_cnt[e], 1) (или −1); __syncthreads; c = s_rep_cnt[tid]; nz = c > 0; shfl_up-скан (sc_nz, sc_c) по warp; s_warp_nz/s_warp_c[8] (lane == 31); __syncthreads; wid == 0 && lane < 8: второй скан по 8 warp'ам; __syncthreads; base_u = (wid > 0 ? s_warp_nz[wid−1] : 0) + sc_nz − nz; base_pos = аналогично sc_c; s_start[tid] = base_pos; c > 0 → wl->uexp[base_u] = tid; exp_start = base_pos; exp_cnt = c; tid == 255 → wl->n_active = s_warp_nz[7]; __syncthreads; rank ≥ 0 → p = s_start[e] + rank; wl->sorted_tok[p] = s/top_k; sorted_slot[p] = s; return. **Иначе** (есть experts ≥ 256): по k < 2: first-поиск s_e[j] == e (j < s); my_cnt = счётчик j > s; s_rep_cnt[s] = is_rep ? my_cnt : 0; __syncthreads; tid == 0: u = pos = 0; по i < nslots: c > 0 → uexp[u] = s_e[i]; exp_start[u] = pos; exp_cnt[u] = c; s_start[i] = pos; pos += c; ++u; иначе s_start[i] = −1; wl->n_active = u; __syncthreads; по is_rep: p = s_start[s]; по j = s..nslots: s_e[j] == e → sorted_tok[p] = j/top_k; sorted_slot[p] = j; ++p.

### MMA-примитивы
- **`s8tc_mma_sub_q4_iq4<k_fmt, k_m1, BT>(blk, qx, qy, h0, h1, dm0, dm1, sh0, sh1, sub, load_b, load_ds, acc[BT][4])`** — a_op[4]: iq4_xs → {iq4_lo_to_s8x4(qx), iq4_lo_to_s8x4(qy), iq4_hi_to_s8x4(qx), iq4_hi_to_s8x4(qy)}; иначе {qx & 0x0F0F0F0F, qy & mask, (qx>>4) & mask, (qy>>4) & mask}; BT > 1 → decode d0/mn0/d1/mn1 (iq4_xs: decode_iq4xs_subblock(h0.y, sh0, dm0.x, sub); иначе decode_q4k_subblock(h0, sub, dm0, d0, mn0)); по bt < BT: load_b(bt, blk, b0, b1); d_int[4]; mma_m16n8k32_s8_z(d_int, a_op, b0, b1); load_ds(bt, blk, xd0, xd1); BT == 1 → decode здесь; iq4_xs: acc[bt][0] = fmaf(d0·xd0.x, d_int[0], acc[bt][0]); acc[bt][2] — d1·xd0.x·d_int[2]; !k_m1: acc[bt][1]/[3] — xd1.x·d_int[1]/[3]; иначе (q4_k): acc[bt][0] = fmaf(d0·xd0.x, d_int[0], fmaf(−mn0, xd0.y, acc[bt][0])); acc[bt][2] — d1; !k_m1: acc[bt][1]/[3] — xd1.
- **`s8tc_mma_tile_sb_bt<k_fmt, k_m1, BT, E>(tile_ptr, sb, lane, gid, load_b, load_ds, acc[BT][4])`** — static_assert BT ∈ {1, 2}; pol = l2::policy<E>();
  - **q2_k**: tile = MoeS8tcTileQ2_K*; dm0/dm1 = half22float2(tile->dm[gid]/[gid+8]); sc0/sc1_u32 = &tile->sc[gid]/[gid+8]; gth = lane & 3; по n < 2: qv = ld_stream<E>(&tile->qs[n][lane]); по j < 4: sub = n·4 + j; shift = 2j; a_lo[4] = {(qv.x>>shift)&0x03030303, (qv.y>>shift)&…, 0, 0}; a_hi[4] = {0, 0, (qv.z>>shift)&…, (qv.w>>shift)&…}; blk = sb·8 + sub; w0/w1 = __ldg(sc0/sc1_u32 + (sub>>1)); bsh = (sub&1)·16; b0_lo/b0_hi/b1_lo/b1_hi = байты w0/w1; dl0_r0 = dm0.x·(b0_lo & 0xF); ml0_r0 = dm0.y·(b0_lo >> 4); dl1_r0/ml1_r0 — b0_hi; dl0_r1/ml0_r1/dl1_r1/ml1_r1 — b1; t0_lane = k_m1 ? 0 : (2·gth)·4; по bt < BT: load_b(bt, blk, b0, b1); d_lo/d_hi = mma_m16n8k32_s8_z(a_lo/a_hi, b0/0, 0/b1); s0/s1 = dp4a(b0/b1, 0x01010101, 0) + shfl_xor(1) + shfl_xor(2); sum_lo0/sum_hi0 = shfl(s0/s1, t0_lane); load_ds(bt, blk, xd0, xd1); v00 = fmaf(dl0_r0, d_lo[0], fmaf(−ml0_r0, sum_lo0, fmaf(dl1_r0, d_hi[0], −ml1_r0·sum_hi0))); v20 — d_lo[2]/d_hi[2] с r1-масштабами; acc[bt][0] = fmaf(xd0.x, v00, acc[bt][0]); acc[bt][2] — xd0.x·v20; !k_m1: t1_lane = (2·gth+1)·4; sum_lo1/sum_hi1 = shfl(…, t1_lane); v01/v21 — d_lo[1]/d_hi[1]/[3]; acc[bt][1]/[3] = fmaf(xd1.x, v01/v21, …).
  - **q3_k**: tile = MoeS8tcTileQ3_K*; d_r0/d_r1 = f16(tile->d[gid]/[gid+8]); r0_s0..r0_s2 = tile->sc[gid][0..2]; r1_s* — sc[gid+8]; hm = ld_stream<E>(&tile->hm[lane]); по n < 2: qv = ld_stream<E>(&tile->qs[n][lane]); по j < 4: sub = n·4+j; shift = 2j; dec_q3(qw, hw): lo = (qw>>shift)&0x03030303; hi = ((sub ≤ 2) ? hw << (2−sub) : hw >> (sub−2)) & 0x04040404; ((lo|hi) + 0x7C7C7C7C) ^ 0x80808080; a_lo[4] = {dec_q3(qv.x, hm.x), dec_q3(qv.y, hm.y), 0, 0}; a_hi = {0, 0, dec_q3(qv.z, hm.z), dec_q3(qv.w, hm.w)}; blk = sb·8 + sub; decode_q3k_subblock_scales(r0_s*, d_r0, sub, dl0_r0, dl1_r0) и r1; по bt: load_b; d_lo/d_hi = mma_s8_z; load_ds; acc[bt][0] = fmaf(xd0.x, fmaf(dl0_r0, d_lo[0], dl1_r0·d_hi[0]), acc[bt][0]); acc[bt][2] — r1; !k_m1: acc[bt][1]/[3] — xd1.x, d_lo[1]/[3], d_hi[1]/[3].
  - **iq4_xs/q4_k**: tile = MoeS8tcTile<k_fmt>*; HdrU = iq4_xs ? uint2 : uint4; h0/h1 = __ldg(&tile->hdr[gid]/[gid+8]); iq4_xs: dm0.x = f16(h0.x & 0xFFFF); sh0 = h0.x >> 16; иначе dm0 = half22float2(h0.x); ql = ld_stream<E>(&tile->ql[0][lane]); по g < 4: cur = ql; g+1 < 4 → ql = ld_stream(&tile->ql[g+1][lane]); s8tc_mma_sub_q4_iq4(sb·8 + 2g, cur.x, cur.y, …, sub = 2g); s8tc_mma_sub_q4_iq4(sb·8 + 2g + 1, cur.z, cur.w, …, sub = 2g+1).
- **`s8tc_mma_tile_sb<k_fmt, k_m1, E>(tile_ptr, sb, lane, gid, load_b, load_ds, acc[4])`** — acc1[1][4] = {acc}; lb/ld-лямбды; s8tc_mma_tile_sb_bt<…, 1, E>; копирование обратно.
- **`s8tc_mma_strip<k_fmt, k_m1, E>(w_strip, sb_start, sb_step, n_sb, lane, gid, load_b, load_ds, acc[4])`** — k_tile_bytes = moe_s8tc_tile_bytes(k_fmt); по sb = sb_start..n_sb шаг sb_step: s8tc_mma_tile_sb(w_strip + sb·k_tile_bytes, sb, …).

### Объявления
- `up_s8tc_fused_emit_q8(s, x_bf16, idx, m, expert, policy, shape, delta_gu, x_qs, x_ds, has_x_q8, stream)`.
- `up_s8tc_shared_emit_q8(s, x_bf16, idx, m, expert, shared, policy, shape, delta_gu, x_qs, x_ds, has_x_q8, stream)`.

## src/kernels/moe/route.cu (661 строка)

Router: top-k маршрутизация, построение RouteWork, combine. `seppia::kernels::moe`.

### Константы
- `k_experts = 128`; `k_topk = 8`; `k_max_smem_experts = 1024`.

### Ядра
- **`topk_kernel(logits, bias, tokens, idx, wts, counts, active_rows_dev)`** — `__launch_bounds__(256)`; SMEM sh_counts[128] (counts != null → tid < 128 → 0; __syncthreads); live_rows = active_rows_dev ? pdl_load_gpu_relaxed_i32(active_rows_dev) : tokens; t = blockIdx.x·8 + (tid>>5); lane = tid&31; t < tokens: t ≥ live_rows → lane < 8: idx/wts = −1/0; иначе lrow = logits + t·128; sc[4]/key[4]: по i < 4: e = lane + 32i; o = k_topk_nan_ord; common::eval_non_softmax_expert<sigmoid>(__ldg(lrow+e), __ldg(bias+e), o, sc[i]); key[i] = (o << 7) | (127 − e); top-8 итеративно: best = max(key[0..3]); shfl_xor-максимум (o = 16..1); win_e = 127 − (best & 127); win_lane = win_e & 31; win_slot = win_e >> 5; my_s = sc[win_slot]; lane == win_lane → key[win_slot] = 0; win_s = shfl(my_s, win_lane); lane == k → sel_e/sel_s; lane < 8: sum = sel_s; shfl_xor-сумма по маске 0xFF (o = 4..1); idx[t·8 + lane] = sel_e; wts = sel_s/(sum + 1e-20)·8.0; counts → atomicAdd(&sh_counts[sel_e], 1); финал: counts != null → __syncthreads; tid < 128 && sh_counts > 0 → atomicAdd(counts + tid, sh_counts[tid]).
- **`block_prefix_sum2<k_max_warps>(tid, experts, c, tc, offs, tile0, warp_c, warp_t)`** — nwarps = (experts + 31)>>5; warp < nwarps: shfl_up-скан (sc, st) по warp; lane == 31 → warp_c/warp_t[warp]; tid < experts → offs[tid] = sc − c; tile0[tid] = st − tc; __syncthreads; warp == 0: второй скан по k_max_warps; lane < nwarps → warp_c/warp_t[lane] = excl; __syncthreads.
- **`route_coop_kernel<k_vec_topk8>(idx, tokens, experts, top_k, tr, w)`** — `__launch_bounds__(256, 4)`; cooperative; extern SMEM: sh_counts[experts], offs[experts], tile0[experts]; __shared__ warp_c[8], warp_t[8], sh_range[2], sh_chunk_tot[2]; сброс sh_counts; tid == 0: total_units = k_vec_topk8 ? (tokens·8)>>2 : tokens·top_k; sh_range = [b·total/g_n, (b+1)·total/g_n); __syncthreads; подсчёт: k_vec_topk8 → int4-чтения __ldg(idx4 + p4), atomicAdd по 4 компонентам; иначе поэлементно; __syncthreads; w.pair_dst[b·experts + e] = sh_counts[e]; cg::this_grid().sync(); b == 0: по base = 0..experts шаг 256: chunk_n = min(256, experts − base); по g < g_n: c = pair_dst[g·experts + e]; pair_dst = running; running += c; sh_counts[e] = running; counts → running; tc = ceil(c/tr); block_prefix_sum2<8>; tid < chunk_n: o = offs[e] + warp_c[warp]; t0 = tile0[e] + warp_t[warp]; + chunk_off; tid == chunk_n−1 → sh_chunk_tot; e == experts−1 → *tiles_n = t0 + tc; по i: tiles[t0 + i] = {e, o + i·tr, min(tr, running − i·tr), 0}; по g: pair_dst[g·experts + e] += o; __syncthreads ×2 (chunk_off accumulation); cg::this_grid().sync(); sh_counts[e] = pair_dst[b·experts + e]; cg::this_grid().sync(); запись пар: k_vec_topk8 → int4; p0 = p4<<2; tok = p0>>3; по j < 4: e in-range → pos = atomicAdd(&sh_counts[e], 1); pair_token[pos] = tok; pair_dst[pos] = p0 + j; иначе поэлементно (pos = atomicAdd; pair_token = p/top_k; pair_dst = p).
- `max_coop_route_ctas<k_vec>(experts)` — bucket = experts ≤ 256 ? 256 : 1024; smem = bucket·3·4; sync::max_coop_grid_blocks(route_coop_kernel, 256, smem).
- **`route_smem_kernel<kTopK8>(idx, tokens, experts, top_k, tr, w)`** — `__launch_bounds__(1024, 1)`; extern SMEM: sh_counts/offs/tile0/cursor (по experts); warp_c/warp_t[32]; tid < experts: sh_counts/cursor = 0; __syncthreads; total_pairs = tokens·(kTopK8 ? 8 : top_k); kTopK8 → int4-подсчёт; иначе поэлементно; __syncthreads; c_exp = tid < experts ? sh_counts[tid] : 0; tid < experts && counts → counts[tid] = c_exp; block_prefix_sum2<32>(tid, experts, c_exp, ceil(c_exp/tr), offs, tile0, warp_c, warp_t); tid < experts: o = offs[tid] + warp_c[warp]; t0 = tile0[tid] + warp_t[warp]; offs[tid] = o; tid == experts−1 → *tiles_n = t0 + ceil(c/tr); по i: tiles[t0+i] = {tid, o + i·tr, min(tr, c − i·tr), 0}; __syncthreads; запись пар (аналогично coop, pos = offs[e] + atomicAdd(&cursor[e], 1)).
- **`route_generic_kernel(idx, tokens, experts, top_k, tr, w)`** — `__launch_bounds__(256)`; по e: w.counts[e] = 0; __syncthreads; подсчёт atomicAdd(&w.counts[e]); __syncthreads; tid == 0: pair_off/tile_off = 0; по e: c = counts[e]; nt = c > 0 ? ceil(c/tr) : 0; по i: tiles[tile_off + i] = {e, pair_off + i·tr, min(tr, c − i·tr), 0}; counts[e] = pair_off; pair_off += c; tile_off += nt; *tiles_n = tile_off; __syncthreads; запись пар (pos = atomicAdd(&w.counts[e], 1)).
- **`combine_vec_top8_kernel(down, wts, row_u4, out)`** — `__launch_bounds__(512)`; t = blockIdx.x; pol_first/pol_last = l2::policy<first/last>; w4 = (float4*)(wts + t·8); w0/w1 = __ldg; ws[8]; stride = row_u4; t_base = down + t·8·stride; dst_row = out + t·stride; по c = tid..row_u4 шаг blockDim.x: base = t_base + c; d_cur = ld_stream_256b<first>(base); acc[8]; по k < 8: d_next = (k+1 < 8) ? ld_stream_256b(base + (k+1)·stride) : {}; p[8] = __fmul_rn(bf16_lo/hi_to_f32(d_cur.x/y/z/w), wk); acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]); packed = uint4(pack_bf16x2(acc[0..7] попарно)); l2::st16<last>(dst_row + c, packed, pol_last).
- **`combine_vec_generic_kernel(down, wts, row_u4, top_k, out)`** — `__launch_bounds__(256)`; аналогично с произвольным top_k (tw = wts + t·top_k; wk = __ldg(tw + k)).
- **`topk_generic_kernel<Score>(logits, bias, bias_alt, alt_bias_mask, tokens, experts, top_k, routed_scaling_factor, idx, wts, counts, active_rows_dev)`** — `__launch_bounds__(256)`; t = blockIdx.x; t ≥ tokens → return; live_rows; t ≥ live_rows → по k = tid..top_k шаг 256: idx/wts = −1/0; return; active_bias = (alt_bias_mask && alt_bias_mask[t]) ? bias_alt : bias; common::block_topk_256<Score, true>(logits + t·experts, active_bias, experts, top_k, idx + t·top_k, wts + t·top_k, counts, routed_scaling_factor).
- **`combine_generic_kernel(down, wts, hidden, top_k, out)`** — `__launch_bounds__(256)`; по c = tid..hidden шаг 256: acc = Σ_k __fadd_rn(__fadd_rn(acc, __fmul_rn(bf16_lo_to_f32(base[k·hidden + c]), tw[k]))); dst[c] = pack_bf16x2(acc, 0) & 0xFFFF.

### Публичные функции
- **`topk(logits_f32, bias_f32, tokens, idx, wts, counts, stream, shape, score, routed_scaling_factor, bias_alt_f32, alt_bias_mask, active_rows_dev)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; experts ∈ 1..k_max_generic_topk_experts; top_k ∈ 1..k_max_generic_topk && ≤ experts; logits/idx/wts != null; score != softmax || (bias == null && bias_alt == null)); counts → cudaMemsetAsync(counts, 0, experts·4); быстрый путь: score == sigmoid && scaling == 1.0 && experts == 128 && top_k == 8 && bias != null && alt_bias_mask == null → topk_kernel<<<ceil(tokens/8), 256>>>; иначе dispatch_router_score → topk_generic_kernel<k_score><<<tokens, 256>>> (bias/bias_alt/mask → null при softmax); CUDA_CHECK.
- **`route(idx, tokens, work, stream)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; указатели; shape > 0); tr = work.tile_rows ?: tile_rows(tokens); SEPPIA_CHECK(tr ∈ {32, 96, 128}); need_tiles = ceil(tokens·top_k/tr) + experts; max_tiles == 0 || ≥ need_tiles; experts ≤ 1024: aligned_u4 = idx & 15 == 0; vec_topk8 = top_k == 8 && aligned_u4; total_pairs ≥ 16·experts → max_c = max_coop_route_ctas<vec>; g_n: total_pairs ≥ 32·experts && max_c ≥ 32 → 32; max_c ≥ 16 → 16; g_n > 0 → smem = experts·3·4; cudaLaunchCooperativeKernel(route_coop_kernel<vec>, dim3(g_n), dim3(256), kargs, smem, stream); return; иначе smem = experts·4·4; route_smem_kernel<vec><<<1, 1024, smem>>>; иначе (experts > 1024): SEPPIA_CHECK(counts != null); route_generic_kernel<<<1, 256>>>; CUDA_CHECK.
- **`combine(down_bf16, wts, tokens, out_bf16, stream, shape)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; hidden/top_k > 0; указатели); vec_ok = (hidden & 7) == 0 && down/out 16B; vec_ok: row_u4 = hidden>>3; top_k == 8 && wts 16B → blk = (row_u4 ≤ 512 && (row_u4 & 31) == 0) ? row_u4 : 256; combine_vec_top8_kernel<<<tokens, blk>>>; иначе combine_vec_generic_kernel<<<tokens, 256>>>; иначе combine_generic_kernel<<<tokens, 256>>>; CUDA_CHECK.

## src/kernels/moe/down.cu (705 строк)

Down-проекции MoE: generic fused/split ядра, runtime-декодирование, выбор пути. `seppia::kernels::moe`.

### Хелперы (анонимный namespace)
- `down_y_offset(tile, slot, r, n, m)` = ((tile·(k_topk·m) + slot)·k_tile + r)·m + n.
- **`compact_unique_with_slot_map_warp0(idx, nslots, uexp, umask, slot_u, nuniq)`** — lo/hi = pdl_load_dep_i32(idx + lane/+32); slot_u = 0xFF; valid_lo/hi = ballot(≥ 0); remaining = valid_lo | valid_hi<<32; поremaining: s = ffsll−1; e = shfl(s < 32 ? lo : hi, s&31); mask = slot_mask(e, lo, hi); remaining &= ~mask; lane == 0 → uexp[u] = e; umask[u] = mask; бит mask по lane → slot_u[lane] = u; lane == 0 → nuniq = u.
- **`reduce_down_par_tile<k_groups, k_warps>(warp, lane, g, t, base, u_count, d[4], part[k_warps][32][4], ybuf[k_topk·k_max_m][k_tile][k_max_m])`** — part[warp][lane][v] = d[v]; __syncthreads; threadIdx.x < k_down_par·32 && base + (tid>>5) < u_count: pp = tid>>5; s[4] = Σ_j part[pp·k_groups + j][lane][v]; y = ybuf[base + pp]; y[g][2t]/[2t+1] = round_bf16(s[0]/s[1]); y[g+8][2t]/[2t+1] = round_bf16(s[2]/s[3]); __syncthreads.
- **`combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf)`** — tid < k_tile·m: r = tid & (k_tile−1); n = tid/k_tile; s = Σ_k (u = slot_u[n·k_topk + k]; u != 0xFF → s = fadd_rn(s, fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[u][r][n]))); sbuf[n][r] = round_bf16(s); __syncthreads.
- **`store_down_split_tile<k_swarps>(warp, lane, g, t, tile, slot, m, d[4], part, down_y)`** — part[warp][lane][v] = d[v]; __syncthreads; warp == 0: s[4] = Σ_j part[j][lane][v]; 2t < m → down_y[down_y_offset(tile, slot, g, 2t, m)] = bf16(s[0]); down_y[...(g+8, 2t)] = bf16(s[2]); 2t+1 < m → (g, 2t+1) = bf16(s[1]); (g+8, 2t+1) = bf16(s[3]); __syncthreads.
- **`finish_down_split<Tree, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state, out, conv_hist, down_y, arrived, first, sbuf, last, tree_mask)`** — __threadfence; __syncthreads; tid == 0 → last = atomicAdd(&arrived[tile], 1) == gridDim.y − 1; __syncthreads; !last → return; __threadfence; tid == 0 → arrived[tile] = 0; warp == 0: по i = lane..kExperts шаг 32: first[i] = k_topk·k_max_m; __syncwarp; lo ≥ 0 → atomicMin(&first[lo], lane); hi ≥ 0 → atomicMin(&first[hi], lane+32); __syncwarp; first[kExperts + lane] = lo ≥ 0 ? first[lo] : −1; first[kExperts + lane + 32] = hi ≥ 0 ? first[hi] : −1; __syncthreads; tid < k_tile·m: r/n; s = Σ_k (fs = first[kExperts + sl]; fs ≥ 0 → y = __ldcg(down_y[down_y_offset(tile, fs, r, n, m)]); s = fadd_rn(s, fmul_rn(wts[sl], bf16_bits_to_f32(y)))); sbuf[n][r] = round_bf16(s); __syncthreads; apply_down_epilogue<k_tile, Tree, kH>.

### Ядра
- **`moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>`** — `__launch_bounds__((kI/128)·k_down_par·32[, 1])` (CUDA < 13); D = MoeDims; k_rb = expert_row_bytes(k_fmt, kI); SMEM: part[k_down_warps][32][4], ybuf[k_topk·k_max_m][k_tile][k_max_m], uexp/umask/slot_u[k_topk·k_max_m], nuniq, sbuf[k_max_m][k_tile]; lane/warp/g/t; tile = blockIdx.x; nslots = m·k_topk; warp == 0 → compact_unique_with_slot_map_warp0; __syncthreads; pdl_wait; u_count = nuniq; p = warp/D::k_down_groups; c = 4·(warp % k_down_groups) + t; цикл base = 0..u_count шаг k_down_par (`#pragma unroll 1`): u = base + p; d[4] = 0; u < u_count: e = uexp[u]; row0 = e·k_r + tile·k_tile + g; row1 = row0 + 8; a0/a1[16] = decode_row_chunk32<k_fmt>(w + row0/row1·k_rb, ws, wfactor, e, row, k_k, c, a); xv[16] = load_act_chunk_or_zero<true, kI>(act, umask[u], g, m, c, xv); по i < 8: am[4] = {a0[2i], a1[2i], a0[2i+1], a1[2i+1]}; mma_m16n8k16_bf16(d, am, xv[2i], xv[2i+1]); k_fmt != nvfp4 && wfactor → d[v] *= ld_ro_weight_f32(wfactor + e); reduce_down_par_tile<k_down_groups, k_down_warps>(...); pdl_trigger; combine_ybuf_to_sbuf; apply_down_epilogue<k_tile, Tree, kH>.
- **`moe_down_split_generic_kernel<kH, kI, kExperts, k_fmt, k_loop, Tree>`** — `__launch_bounds__((kI/128)·32, 1)`; SMEM: part[k_split_warps][32][4], first[k_topk·k_max_m + kExperts], sbuf, last; lo/hi из idx (pdl_load_dep_i32); c = 4·warp + t; for_each_unique_slot<k_loop>(idx, nslots, lo, hi, lambda): row0/row1; a0/a1 = decode_row_chunk32; xv = load_act_chunk_or_zero; d = mma ×8; wfactor (не nvfp4); store_down_split_tile<k_split_warps>(...); finish_down_split<Tree, kH, kExperts>.

### Лончер/валидация
- **`launch_down_generic<kH, kI, kExperts>(act, m, idx, wts, expert, conv_w, conv_state, out, conv_hist, tree_mask, ws, use_split, enable_pdl, stream)`** — w = expert.w2; !use_split → moe_down_fused_generic_kernel grid (k_down_tiles), (k_down_warps·32), enable_pdl; иначе gy = m == 1 ? k_topk : max(k_topk, m·k_topk/k_split_slot_div); dispatch_bool(gy < m·k_topk) → moe_down_split_generic_kernel grid (k_down_tiles, gy), (k_split_warps·32), pdl=false, down_y = ws.scratch, counters = ws.counters.
- **`validate_down_args(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, shape)`** — SEPPIA_CHECK: shape > 0; down_ex = expert (w13_format = w2_format; w13_layout = s8tc_16x256 или row_major); max_m = max(k_max_m, decode_chunk_limit(down_ex, shape, {.has_conv = conv_w != null})); m ∈ 1..max_m; act/idx/wts/w2/out != null; (conv_w == null) == (conv_state == null); conv_w != null || conv_hist == null; fmt != exl3 ("exl3 requires exl3_up_down_slots"); nvfp4 → w2_scale && w2_factor; mxfp8/mxfp8_block32 → w2_scale (+ block32: hidden/inter % 32 == 0); fp8_block → w2_scale + hidden/inter % 128 == 0; inter % 32 == 0 && inter % expert_block_qk(fmt) == 0; s8tc_16x256 → supports_moe_s8tc(fmt, hidden, inter).

### down_impl и runtime
- **`down_impl<kH, kI, kExperts>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream)`** — fmt = w2_format; use_split: mxfp8 → policy.split_down; fp8_block/mxfp8_block32 → false; kH == 2048 && kI == 512 && kExperts == 256 && is_kquant_fast_format → false; иначе policy.split_down && scratch/counters != null; use_split → SEPPIA_CHECK(scratch ≥ decode_scratch_bytes(m, {kH,kI,kExperts,k_topk}); counters ≥ decode_counter_bytes); enable_pdl = policy.pdl; evict_first = policy.l2_evict_first; use_tree = tree_mask && m > 1; SEPPIA_HAS_SM120A && block_scaled_mma && is_fast_expert_format → detail::down_120a(..., Shape{kH, kI, kExperts, k_topk, false}, stream), return; is_fast_expert_format → dispatch_fast_fmt × dispatch_bool(use_tree) → launch_down_fast_impl, return; kH/kI/kExperts == 2048/512/256 && is_kquant_fast_format(fmt) && w2_factor == null → detail::down_kquant, return; dispatch_expert_format → (fast/nvfp4 → UNREACHABLE; kI % block_qk == 0) → dispatch_bool(use_tree) → launch_down_generic; иначе UNREACHABLE.
- **`decode_mxfp4_col_g32_row_chunk32(codes, e, row, rows, cols, chunk32, wv[16])`** — n_groups = cols>>5; half_d = rows>>1; j = row>>1; is_odd = row & 1; group_bytes = rows·sizeof(BlockMXFP4); g_ptr = codes + (e·n_groups + chunk32)·group_bytes; sc = ue8m0_to_f32_half(g_ptr[row]); col_base = g_ptr + rows + j; по p < 16: p0/p1 = col_base[2p·half_d]/[(2p+1)·half_d]; n0/n1 = is_odd ? >>4 : &0xF; wv[p] = pack_bf16x2(mxfp4_value(n0)·sc, mxfp4_value(n1)·sc).
- **`moe_down_runtime_kernel<k_fmt, Tree, k_s8tc, k_col_g32>`** — `__launch_bounds__(256, 1)`; SMEM sbuf[k_max_m][8]; tid/lane/warp; tile = blockIdx.x; ch = tile·8 + warp; pdl_wait; ch < hidden: rb = expert_row_bytes(k_fmt, inter); n_chunks = inter>>5; по mi < m: acc = 0; по k < top_k: sl = mi·top_k + k; e = pdl_load_dep_i32(idx + sl); e < 0 → continue; wk = pdl_load_dep_f32(wts + sl); row = e·hidden + ch; a_row = act + sl·inter; partial = 0; по chunk = lane..n_chunks шаг 32: wv/xv[16]; k_s8tc → decode_s8tc_row_chunk32<k_fmt>(w, e, ch, hidden, inter, chunk, wv); k_col_g32 → decode_mxfp4_col_g32_row_chunk32; иначе decode_row_chunk32<k_fmt>(w + row·rb, ws, wfactor, e, row, inter, chunk, wv); load_x_chunk<true>(a_row + chunk·32, xv); partial += dot_bf16x2_16(wv, xv); dot = warp_reduce_sum(partial); k_fmt != nvfp4 && !k_col_g32 → lane == 0: dot *= expert_factor(wfactor, e); lane == 0: acc = fadd_rn(acc, fmul_rn(wk, round_bf16(dot))); lane == 0: sbuf[mi][warp] = round_bf16(acc); __syncthreads; pdl_trigger; apply_down_epilogue<8, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask, hidden).
- **`launch_down_runtime_s8tc<k_f>(grid, ...)`** — dispatch_bool(use_tree) → moe_down_runtime_kernel<k_f, tree, true>.
- **`down_runtime(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, policy, shape, stream)`** — SEPPIA_CHECK(conv_w == null || m ≤ k_max_m); grid = ceil_div(hidden, 8); по m0 = 0..m шаг k_max_m: mc = min(k_max_m, m − m0); slot_off = m0·top_k; use_tree = tree_mask && mc > 1; act_c/idx_c/wts_c/out_c — сдвиги; w2_layout == s8tc_16x256 → dispatch_moe_s8tc_fmt → launch_down_runtime_s8tc; continue; w2_layout == mxfp4_col_g32 → SEPPIA_CHECK(fmt == mxfp4 && w2_factor == null && hidden % 2 == 0); moe_down_runtime_kernel<mxfp4, tree, false, true>; continue; иначе dispatch_expert_format × dispatch_bool(use_tree) → moe_down_runtime_kernel<fmt, tree, false> (ws = w2_scale, wfactor = w2_factor).

### Диспетчер
- **`down_dispatch(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape, err)`** — validate_down_args; tree_mask && conv_w → SEPPIA_CHECK(m ≤ k_max_m); switch pick_down_path: s8tc → detail::down_s8tc; nvfp4_bf16tc → down_nvfp4_bf16tc; mxfp4_decode → detail::down_mxfp4_decode; iq_dp4a → detail::down_iq_dp4a; fast_tile → dispatch_tile_spec(shape, err) → down_impl<D::k_h, D::k_i, D::k_experts>; runtime → is_accelerated_decode_moe_fmt(w2_format) && conv_w == null → perf::state().note("moe_down_runtime_fallback", ...); down_runtime; SEPPIA_UNREACHABLE.
- **`pick_down_path(expert, m, shape, conv_w, ws)`** — s8tc_16x256: top_k ≤ 0 || > 64 || (conv_w && m·top_k > 64) || !supports_moe_s8tc → runtime; max_m_chunk = max(1, 64/top_k); mc = min(m, max_m_chunk); mc > 1 && (scratch == null || < s8tc_decode_scratch_bytes(mc, shape)) → runtime; иначе s8tc; mxfp4_col_g32 → supports_mxfp4_down_decode ? mxfp4_decode : runtime; nvfp4 && m·top_k ≤ k_nvfp4_max_slots && hidden/inter % 32 == 0: need_ws = m > k_max_m || top_k > 8; !need_ws || scratch ≥ nvfp4_down_slots_scratch_bytes → nvfp4_bf16tc; supports_mxfp4_down_decode → mxfp4_decode; supports_iq_dp4a_down_decode → iq_dp4a; w2_format != nvfp4 && !(is_fast_expert_format && w2_factor != null) && has_specialized_fast_tile(shape) && m ≤ k_max_m → fast_tile; иначе runtime.
- **`down(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, ws, policy, stream, shape)`** — down_dispatch(..., nullptr tree_mask, ..., "moe::down: unsupported MoE shape").
- **`down_tree(..., tree_mask, ...)`** — down_dispatch(..., tree_mask, ..., "moe::down_tree: unsupported MoE shape").

## src/kernels/moe/up.cu (664 строки)

Up-проекции MoE: generic ядро, runtime-декодирование, деоптимизация experts, выбор пути. `seppia::kernels::moe`.

### Ядро
- **`moe_up_generic_kernel<kH, kI, kExperts, k_fmt, k_split, k_loop, k_softcap>`** — `__launch_bounds__((kH/128)·32, 1)`; D = MoeDims; k_rb = expert_row_bytes(k_fmt, kH); SMEM: red[k_up_warps][32][4], tile_out[k_tile][k_max_m+1]; lane/warp/g/t; tile = blockIdx.x; nslots = m·k_topk; chunk = 4·warp + t; pdl_wait; pdl_trigger; lo/hi из idx; for_each_unique_slot<k_loop>(idx, nslots, lo, hi, lambda(slot, e, mask)): up_row_pair<k_split, kI>(e, tile, g, row0, row1); on = g < m && ((mask >> 8g) & 0xFF) != 0; xp = on ? x + g·kH + 32·chunk : null; d[4] = 0; **q3_k/q6_k**: k_blk_bytes = sizeof(BlockQ3_K/Q6_K); sb = chunk>>3; sub = chunk&7; blk0/blk1 = w + row0/row1·k_rb + sb·k_blk_bytes; decode_q3_k_scales/q6_k_scales(blk, sub, ds_0, ds_1); по v < 4: a0/a1[4] = decode_q3_k_quarter8/q6_k_quarter8(blk, sub, v, v < 2 ? ds_0 : ds_1, a); qx = xp ? pdl_load_gpu_relaxed_u4(xp + 16v) : 0; am0[4] = {a0[0], a1[0], a0[1], a1[1]}; mma_m16n8k16_bf16(d, am0, qx.x, qx.y); am1 = {a0[2], a1[2], a0[3], a1[3]}; mma(d, am1, qx.z, qx.w); **иначе**: a0/a1[16] = decode_row_chunk32<k_fmt>(w + row0/row1·k_rb, ws, wfactor, e, row, kH, chunk, a); по v < 4: qx; am0[4] = {a0[4v], a1[4v], a0[4v+1], a1[4v+1]}; mma(d, am0, qx.x, qx.y); am1 = {a0[4v+2], a1[4v+2], a0[4v+3], a1[4v+3]}; mma(d, am1, qx.z, qx.w); k_fmt != nvfp4 && wfactor → d[v] *= ld_ro_weight_f32(wfactor + e); store_up_tile<k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d, red, tile_out, out, delta_gu, swiglu_limit); k_loop → __syncthreads.

### Валидация
- **`validate_up_args(x_bf16, m, idx, expert, out_bf16, shape, delta_gu)`** — SEPPIA_CHECK: shape > 0; is_supported_moe_act_layout(gate_up, act); nongated → delta_gu == null; up_ex = expert (w2_format = w13_format; w2_layout = s8tc/row_major); max_m = max(k_max_m, decode_chunk_limit(up_ex, shape, {.has_lora_up = delta_gu != null})); m ∈ 1..max_m; x/idx/w13/out != null; fmt != exl3; nvfp4 → w13_scale && w13_factor; mxfp8/mxfp8_block32 → w13_scale (+ block32: hidden/inter % 32 == 0; gate_up != interleaved); fp8_block → w13_scale + hidden/inter % 128 == 0 + gate_up != interleaved; hidden % 32 == 0 && hidden % expert_block_qk(fmt) == 0; s8tc_16x256 → supports_moe_s8tc_gate_up(fmt, gate_up, inter, hidden).

### up_impl
- **`up_impl<kH, kI, kExperts, k_softcap>(x_bf16, m, idx, expert, out_bf16, policy, stream, delta_gu, swiglu_limit)`** — split = gate_up == split; enable_pdl/evict_first из policy; gy = has_clusters ? m·k_topk : max(k_topk, m·k_topk/k_up_slot_div); grid = (2·kI/k_tile, gy); loop = gy < m·k_topk; SEPPIA_HAS_SM120A && block_scaled_mma && is_fast_expert_format → detail::up_120a(x, m, idx, expert, out, policy, split, evict_first, enable_pdl, Shape{kH, kI, kExperts, k_topk, k_softcap, swiglu_limit}, stream, delta_gu), return; is_fast_expert_format → dispatch_fast_fmt → launch_up_fast_impl, return; kH/kI/kExperts == 2048/512/256 && is_kquant_fast_format(fmt) && w13_factor == null && delta_gu == null && swiglu_limit ≤ 0 → detail::up_kquant, return; dispatch_expert_format → (fast/nvfp4 → UNREACHABLE; kH % block_qk == 0) → dispatch_bool(split) × dispatch_bool(loop) → moe_up_generic_kernel grid (2·kI/k_tile, gy), (k_up_warps·32), enable_pdl.

### Деоптимизация experts
- `k_e2m1_const[16]` — {0, 0.5, 1, 1.5, 2, 3, 4, 6, −0, −0.5, −1, −1.5, −2, −3, −4, −6}.
- **`dequant_nvfp4_kernel(codes, scales, factor, experts, out, blocks_per_expert, total)`** — b = blockIdx.x·blockDim.x + tid; b ≥ total → return; slot = b/bpe; within = b % bpe; e = experts[slot]; src = e·bpe + within; scale = (float)scales[src]; f = factor[e]; c = uint2 @ codes + src·8; по i < 8: byte = (w[i/4] >> 8(i%4)) & 0xFF; v[2i] = bf16((k_e2m1_const[byte & 0xF]·scale)·f); v[2i+1] = bf16((k_e2m1_const[byte>>4]·scale)·f); dst = uint4 @ out + (slot·bpe + within)·16; dst[0]/dst[1] = v.
- **`dequant_mxfp8_kernel(codes, scales, factor, experts, out, blocks_per_expert, total)`** — s = ue8m0_scale_f32(scales[src])·(factor ? factor[e] : 1.0); c = uint4 @ codes + src·32; по q < 2: raw = c[q]; по i < 16: v[i] = bf16((float)f[i]·s); dst[2q]/[2q+1].
- **`dequant_mxfp4_col_g32_kernel(codes, experts, rows, cols, out, total_chunks)`** — n_groups = cols>>5; chunks_per_expert = rows·n_groups; slot/rem; row = rem/n_groups; g = rem % n_groups; e = experts[slot]; half_d = rows>>1; j = row>>1; is_odd = row & 1; group_bytes = rows·sizeof(BlockMXFP4); g_ptr = codes + (e·n_groups + g)·group_bytes; sc = ue8m0_scale_half_f32(g_ptr[row]); col_base = g_ptr + rows + j; по k < 32: packed = col_base[k·half_d]; nib = is_odd ? >>4 : &0xF; v[k] = bf16(mxfp4_value(nib)·sc); dst[0..3] = v.
- **`dequant_chunk32_kernel<k_fmt, k_s8tc>(codes, scales, factor, experts, rows, cols, out, total_chunks)`** — chunks_per_row = cols/32; chunks_per_expert = rows·chunks_per_row; slot/rem; row/chunk; e; k_s8tc → decode_s8tc_row_chunk32<k_fmt>(codes, e, row, rows, cols, chunk, packed); иначе global_row = e·rows + row; rb = expert_row_bytes; decode_row_chunk32<k_fmt>(codes + global_row·rb, scales, factor, e, global_row, cols, chunk, packed); k_fmt != nvfp4 && factor → packed[i] = pack_bf16x2(lo·wf, hi·wf); dst[0..3] = uint4(packed[4i..4i+3]).

### Runtime
- **`moe_up_runtime_kernel<k_fmt, k_act, k_s8tc>`** — `__launch_bounds__(256, 1)`; k_nongated = k_act == nongated_sqrelu_tanh; k_split = gated_split(_softcap); k_softcap = gated_interleaved_softcap || gated_split_softcap; col = blockIdx.x·8 + warp; col ≥ inter → return; pdl_wait; slot = blockIdx.y; tok = slot/top_k; e = pdl_load_dep_i32(idx + slot); e < 0 → pdl_trigger; return; rb = expert_row_bytes(k_fmt, hidden); local_g = (nongated || split) ? col : 2·col; local_u = split ? inter + col : 2·col + 1; ebase = e·(nongated ? inter : 2·inter); row_g/row_u = ebase + local_g/u; x_row = x + tok·hidden; n_chunks = hidden>>5; acc_g = acc_u = 0; по chunk = lane..n_chunks шаг 32: xv[16] = load_x_chunk<true>(x_row + chunk·32); k_s8tc → decode_s8tc_row_chunk32<w>(e, local_g, s8_rows, hidden, chunk, wv); acc_g += dot_bf16x2_16(wv, xv); !nongated → local_u → acc_u; иначе decode_row_chunk32<k_fmt>(w + row_g/row_u·rb, ws, wfactor, e, row_g/u, hidden, chunk, wv); gate = warp_reduce_sum(acc_g); up = nongated ? 0 : warp_reduce_sum(acc_u); lane == 0: k_fmt != nvfp4 → wf = expert_factor(wfactor, e); gate/up *= wf; oi = slot·inter + col; nongated → out[oi] = bf16(squared_relu_tanh_act(gate, act_clamp)); иначе delta_gu → dg; gate/up += dg; out[oi] = bf16(swiglu_act<k_softcap>(gate, up, swiglu_limit)); pdl_trigger.
- **`launch_up_runtime_s8tc<k_f>(grid, ...)`** — dispatch_up_act_mode → moe_up_runtime_kernel<k_f, k_mode, true>.
- **`up_runtime(x_bf16, m, idx, expert, out_bf16, policy, shape, stream, delta_gu)`** — fmt = w13_format; w = w13; act_mode = resolve_up_act_mode(gate_up, shape); grid = (ceil_div(inter, 8), m·top_k); s8tc_16x256 → dispatch_moe_s8tc_fmt → launch_up_runtime_s8tc; иначе dispatch_expert_format × dispatch_up_act_mode → moe_up_runtime_kernel<fmt, act, false> (ws = w13_scale, wfactor = w13_factor).

### Публичные функции
- **`pick_up_path(expert, m, shape, delta_gu, ws)`** — delta_f2 = as_float2(delta_gu); valid_act = is_supported_moe_act_layout(gate_up, act); gated_swiglu = gate_up != nongated && act == swiglu; s8tc_16x256: !valid_act || top_k ≤ 0 || > 64 || !supports_moe_s8tc_gate_up → runtime; max_m_chunk = max(1, 64/top_k); mc = min(m, max_m_chunk); mc > 1 && (ws == null || scratch < s8tc_decode_scratch_bytes(mc, shape)) → runtime; иначе s8tc; valid_act && nvfp4 && m·top_k ≤ k_nvfp4_max_slots && hidden % 32 == 0 → nvfp4_bf16tc; supports_mxfp4_up_decode → mxfp4_decode; supports_iq_dp4a_up_decode → iq_dp4a; gated_swiglu && fmt != nvfp4 && !(is_fast && w13_factor != null) && has_specialized_fast_tile(shape) && m ≤ k_max_m → fast_tile; иначе runtime.
- **`up(x_bf16, m, idx, expert, out_bf16, policy, stream, shape, delta_gu, ws)`** — validate_up_args; switch pick_up_path: s8tc → detail::up_s8tc(..., delta_f2, ws); nvfp4_bf16tc → up_nvfp4_bf16tc(..., delta_gu); mxfp4_decode → detail::up_mxfp4_decode; iq_dp4a → detail::up_iq_dp4a(..., *ws, ...); fast_tile → dispatch_tile_spec(shape, "moe::up: unsupported MoE shape") × dispatch_bool(softcap_act) → up_impl<D::k_h, D::k_i, D::k_experts, softcap>; runtime → is_accelerated_decode_moe_fmt(w13_format) && delta_gu == null → perf::state().note("moe_up_runtime_fallback", ...); up_runtime; SEPPIA_UNREACHABLE.
- **`dequant_experts(codes, scales, factor, experts, n, rows, cols, format, out_bf16, stream, layout)`** — SEPPIA_CHECK(n ≥ 0, rows/cols > 0; n == 0 → return; codes/experts/out != null; cols % block_qk == 0); k_threads = 256; s8tc_16x256 → supports_moe_s8tc; total_chunks = n·rows·(cols/32); dispatch_moe_s8tc_fmt → dequant_chunk32_kernel<fmt, true><<<grid, 256>>>; mxfp4_col_g32 → SEPPIA_CHECK(mxfp4 && rows % 128 == 0 && cols % 32 == 0); dequant_mxfp4_col_g32_kernel; nvfp4 → scales/factor != null; bpe = rows·(cols/16); dequant_nvfp4_kernel; mxfp8 → scales != null; bpe = rows·(cols/32); dequant_mxfp8_kernel; mxfp8_block32 → scales != null, rows/cols % 32 == 0; fp8_block → scales != null, rows/cols % 128 == 0; cols % 32 == 0; total_chunks; dispatch_expert_format → dequant_chunk32_kernel<k_f> (nvfp4/mxfp8 → UNREACHABLE); CUDA_CHECK.

## src/kernels/moe/lora.cu (762 строки)

LoRA-проекции для MoE up (gate/up delta) и down (additive). `seppia::kernels::moe`.

### Константы
- `k_threads = 256`; `k_warps = 8`; `k_b_group = 8`; `k_b_rows_per_block = 256/8 = 32`; `k_z_tile = 256`.

### Device-хелперы
- **`dot_bf16_vec(a_row, x_row, cols, tid)`** — aligned16 = (a_row & 15) == 0 && (x_row & 15) == 0; aligned16: n8 = cols>>3; по i = tid..n8 шаг 256: av = __ldg(a4 + i); xv = x4[i]; 8 fmaf(bf16_lo/hi_to_f32); tail_start = n8<<3; хвост: по c = tail_start + tid..cols шаг 256: fmaf(bf16_bits_to_f32(__ldg(a_row + c)), bf16_bits_to_f32(x_row[c])).
- **`dot_b_row_chunk(b_ptr, sh_z, r_end, lane8, vec8)`** — vec8 && 16B: n8 = r_end>>3; по v = lane8..n8 шаг k_b_group: bv = __ldg(b4 + v); k0 = v<<3; 8 fmaf(bf16_lo/hi(bv), sh_z[k0+i]); иначе по k = lane8..r_end шаг 8: fmaf(bf16_bits_to_f32(__ldg(b_ptr + k)), sh_z[k]).
- `reduce_group8(v)` — shfl_xor 4, 2, 1.
- `reduce_block_f32(v, sh[8])` — warp_reduce_sum; lane == 0 → sh[warp]; __syncthreads; warp != 0 → 0; s = lane < 8 ? sh[lane] : 0; shfl_xor (off = 4..1).

### Ядра
- **`proj_a_shared_kernel(x, a, cols, rank, z)`** — `__launch_bounds__(256)`; tok = blockIdx.x; r = blockIdx.y; x_row = x + tok·cols; a_row = a + r·cols; sum = reduce_block_f32(dot_bf16_vec(a_row, x_row, cols, tid), sh); tid == 0 → z[tok·rank + r] = sum.
- **`proj_a_dual_shared_kernel(x, a0, a1, cols, rank, tokens, z0, z1)`** — is_second = blockIdx.z != 0; a/z = a1/a0 или a0/z0; sum; tid == 0 && tok < tokens → z[tok·rank + r] = sum.
- **`proj_a_expert_kernel<k_routed, k_per_slot_x>(x, idx, pair_token, pair_dst, a, a_experts, cols, rank, top_k, z)`** — pos = blockIdx.x; r = blockIdx.y; x_idx = k_per_slot_x ? pos : (k_routed ? pair_token[pos] : pos/top_k); e = (a_experts == 1) ? 0 : idx[k_routed ? pair_dst[pos] : pos]; e < 0 → tid == 0: z[pos·rank + r] = 0; return; x_row = x + x_idx·cols; a_row = a + (e·rank + r)·cols; sum; tid == 0 → z[pos·rank + r] = sum.
- **`proj_b_gu_dual_kernel<k_routed>(z1, z3, idx, pair_token, pair_dst, b1, b3, b1_experts, b3_experts, inter, rank, top_k, scale1, scale3, delta_gu)`** — SMEM sh_z1/sh_z3[256]; row_local = tid/8; lane8 = tid&7; pos = blockIdx.x; col = blockIdx.y·32 + row_local; slot = k_routed ? pair_dst[pos] : pos; e = idx[slot]; e < 0 → lane8 == 0 && col < inter: delta_gu[pos·inter + col] = (0, 0); return; tok = k_routed ? pair_token[pos] : pos/top_k; z_off = tok·rank; vec8 = (rank & 7) == 0; acc1/acc3 = 0; по r0 = 0..rank шаг 256: r_end = min(rank − r0, 256); tid < r_end → sh_z1/sh_z3[tid] = z1/z3[z_off + r0 + tid]; __syncthreads; col < inter: b1_off = ((b1_experts == 1) ? 0 : e)·inter + col)·rank + r0; acc1 += dot_b_row_chunk(b1 + b1_off, sh_z1, r_end, lane8, vec8); b3_off аналогично; __syncthreads; acc1/acc3 = reduce_group8; lane8 == 0 && col < inter: delta_gu[pos·inter + col] = (acc1·scale1, acc3·scale3).
- **`proj_b_gu_kernel<k_field, k_routed>(z, idx, pair_token, pair_dst, b, a_experts, b_experts, inter, rank, top_k, scale, zero_other, accum, delta_gu)`** — SMEM sh_z[256]; tok/slot/e (e = b_experts == 1 ? 0 : idx[slot]); e < 0 → lane8 == 0 && col < inter && !accum: delta_gu = (0,0); return; z_row_idx = a_experts == 1 ? tok : pos; z_row = z + z_row_idx·rank; b_row = col < inter ? b + (e·inter + col)·rank : null; vec8; acc = 0; по r0: sh_z[tid] = z_row[r0 + tid]; __syncthreads; b_row → acc += dot_b_row_chunk(b_row + r0, sh_z, r_end, lane8, vec8); __syncthreads; acc = reduce_group8(acc); lane8 == 0 && col < inter: val = acc·scale; oi = pos·inter + col; !accum && !zero_other → ((float*)(delta_gu + oi))[k_field] = val; иначе cur = accum ? delta_gu[oi] : (0,0); k_field == 0: cur.x = accum ? cur.x + val : val; zero_other → cur.y = 0; k_field == 1: cur.y = …; zero_other → cur.x = 0; delta_gu[oi] = cur.
- **`build_slot_to_pos_kernel(pair_dst, total_pairs, slot_to_pos)`** — pos = blockIdx.x·256 + tid; pos < total_pairs → slot_to_pos[pair_dst[pos]] = pos.
- **`weighted_sum_z_kernel<k_routed>(z, wts, slot_to_pos, tokens, top_k, rank, z_sum)`** — tok = blockIdx.x; r = blockIdx.y·256 + tid; r ≥ rank || tok ≥ tokens → return; acc = 0; по k < top_k: slot = tok·top_k + k; src_pos = k_routed ? slot_to_pos[slot] : slot; acc = fmaf(wts[slot], z[src_pos·rank + r], acc); z_sum[tok·rank + r] = acc.
- `add_out_elem<OutT>(dst, idx, delta)` — float → dst[idx] += delta; иначе dst[idx] = bf16(bf16_to_f32(dst[idx]) + delta).
- **`down_b_broadcast_add_kernel<OutT>(z_sum, b, hidden, rank, scale, out)`** — SMEM sh_z[256]; tok = blockIdx.x; ch = blockIdx.y·32 + row_local; z_row = z_sum + tok·rank; b_row = ch < hidden ? b + ch·rank : null; vec8; acc = 0; по r0: sh_z[tid] = z_row[r0 + tid]; __syncthreads; b_row → acc += dot_b_row_chunk; __syncthreads; acc = reduce_group8; lane8 == 0 && ch < hidden: add_out_elem(out, tok·hidden + ch, acc·scale).
- **`down_b_expert_add_kernel<OutT, k_routed>(z, idx, wts, slot_to_pos, b, hidden, top_k, rank, scale, out)`** — total = 0; по k < top_k: slot = tok·top_k + k; src_pos = k_routed ? slot_to_pos[slot] : slot; e = idx[slot]; e < 0 → continue; b_row = ch < hidden ? b + (e·hidden + ch)·rank : null; acc = 0; по r0: sh_z[tid] = z[src_pos·rank + r0 + tid]; acc += dot_b_row_chunk(b_row + r0, …); total = fmaf(wts[slot], acc, total); total = reduce_group8(total); lane8 == 0 && ch < hidden: add_out_elem(out, tok·hidden + ch, total·scale).
- **`apply_conv_ch<k_tree>(ch, m, hidden, s[k_max_m], conv_w, conv_state, out, conv_hist, tree_mask)`** — cw = float4(conv_w + 4ch); cs0/cs1/cs2 = conv_state[ch]/[hidden+ch]/[2·hidden+ch]; k_tree: load_e(idx) = idx == 0 ? cs0 : idx == 1 ? cs1 : idx == 2 ? cs2 : s[idx−3]; по mm < m: decode_tree_ancestors(tree_mask[mm], mm, i1, i2, i3); v0 = s[mm]; out[mm·hidden + ch] = conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0); conv_hist → v0; return; иначе ext[k_max_m+3]: ext[0..2] = cs0..cs2; ext[mm+3] = mm < m ? s[mm] : 0; по mm < m: out = conv4_residual(cw, ext[mm], ext[mm+1], ext[mm+2], ext[mm+3]); conv_hist → ext[mm+3]; по j < 3: v = ext[j]; по mm = 1..k_max_m: v = mm ≤ m ? ext[mm+j] : v; conv_state[j·hidden + ch] = v.
- **`down_b_broadcast_conv_decode_kernel<k_tree>(z_sum, b, m, hidden, rank, scale, conv_w, conv_state, out, conv_hist, tree_mask)`** — SMEM sh_z[k_max_m][256]; ch = blockIdx.x·32 + row_local; b_row = ch < hidden ? b + ch·rank : null; vec8; acc[k_max_m] = 0; по r0: r_end; tid < r_end: по mm < m: sh_z[mm][tid] = z_sum[mm·rank + r0 + tid]; __syncthreads; b_row: vec8 && 16B → по v = lane8..n8 шаг 8: bv = __ldg(b4 + v); f0..f7 = bf16_lo/hi(bv.x/y/z/w); по mm < m: 8 fmaf(f_i, sh_z[mm][k0+i], acc[mm]); иначе по k = lane8..r_end шаг 8: bf = bf16_bits_to_f32(__ldg(bp + k)); по mm < m: acc[mm] = fmaf(bf, sh_z[mm][k], acc[mm]); __syncthreads; по mm < m: acc[mm] = reduce_group8(acc[mm]); lane8 != 0 || ch ≥ hidden → return; s[mm] = mm < m ? out[mm·hidden + ch] + acc[mm]·scale : 0; conv_w == null → по mm < m: out = s[mm]; return; apply_conv_ch<k_tree>(ch, m, hidden, s, conv_w, conv_state, out, conv_hist, tree_mask).
- **`down_conv_epilogue_kernel<k_tree>(m, hidden, conv_w, conv_state, out, conv_hist, tree_mask)`** — ch = blockIdx.x·256 + tid; ch ≥ hidden → return; s[mm] = mm < m ? out[mm·hidden + ch] : 0; apply_conv_ch<k_tree>.

### Host-оркестрация
- **`run_gate_up_lora<k_routed>(x_bf16, tokens, idx, pair_token, pair_dst, lora, delta_gu, z_buf, shape, stream)`** — SEPPIA_CHECK(tokens > 0; указатели); total_pairs = tokens·top_k; b_blocks_x = ceil_div(inter, 32); **быстрый путь** (n_w1 == 1 && n_w3 == 1 && top_k ≥ 2 && w1[0].a_experts == 1 && w3[0].a_experts == 1 && rank равны > 0 && scale ≠ 0 && a/b != null): z1 = z_buf; z3 = z_buf + tokens·p1.rank; proj_a_dual_shared_kernel<<<(tokens, rank, 2), 256>>>(x, p1.a, p3.a, hidden, rank, tokens, z1, z3); proj_b_gu_dual_kernel<k_routed><<<(total_pairs, b_blocks_x), 256>>>(z1, z3, idx, pair_token, pair_dst, p1.b, p3.b, p1.b_experts, p3.b_experts, inter, rank, top_k, scale1, scale3, delta_gu); return; **общий путь** run_list(projs, count, field, zero_other): по i: p = projs[i]; p.a/p.b == null || rank ≤ 0 || scale == 0 → continue; p.a_experts == 1 → proj_a_shared_kernel<<<(tokens, rank), 256>>>; иначе proj_a_expert_kernel<k_routed, false><<<(total_pairs, rank), 256>>>; accum = wrote; z_other = !wrote && zero_other; wrote = true; field == 0 → proj_b_gu_kernel<0, k_routed><<<(total_pairs, b_blocks_x), 256>>>(z_buf, idx, pair_token, pair_dst, p.b, a_experts, b_experts, inter, rank, top_k, scale, z_other, accum, delta_gu); field == 1 → <1, …>; has_w1 = n_w1 > 0; has_w3 = n_w3 > 0; has_w1 → run_list(w1, n_w1, 0, !has_w3); has_w3 → run_list(w3, n_w3, 1, !has_w1).
- **`run_down_lora_add<OutT, k_routed>(act_bf16, tokens, idx, wts, pair_token, pair_dst, slot_to_pos, lora, out, z_buf, z_sum, shape, stream)`** — total_pairs; h_blocks = ceil_div(hidden, 32); по i < n_w2: p = w2[i]; невалиден → continue; proj_a_expert_kernel<k_routed, true><<<(total_pairs, rank), 256>>>(act_bf16, idx, pair_token, pair_dst, p.a, a_experts, inter, rank, top_k, z_buf); p.b_experts == 1 → r_blocks = ceil_div(rank, 256); weighted_sum_z_kernel<k_routed><<<(tokens, r_blocks), 256>>>(z_buf, wts, slot_to_pos, tokens, top_k, rank, z_sum); down_b_broadcast_add_kernel<OutT><<<(tokens, h_blocks), 256>>>(z_sum, p.b, hidden, rank, scale, out); иначе down_b_expert_add_kernel<OutT, k_routed><<<(tokens, h_blocks), 256>>>(z_buf, idx, wts, slot_to_pos, p.b, hidden, top_k, rank, scale, out).

### Публичные функции
- **`lora_gate_up_decode(x_bf16, m, idx, lora, delta_gu, z_buf, shape, stream)`** — m ≤ 0 || !lora.has_up() → return; run_gate_up_lora<false>(x_bf16, m, idx, null, null, lora, as_float2(delta_gu), z_buf, shape, stream).
- **`lora_gate_up_prefill(x_bf16, tokens, idx, work, lora, delta_gu, z_buf, shape, stream)`** — tokens ≤ 0 || !has_up() → return; run_gate_up_lora<true>(x_bf16, tokens, idx, work.pair_token, work.pair_dst, …).
- **`lora_down_decode(act_bf16, m, idx, wts, lora, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, z_buf, z_sum, shape, stream)`** — m ≤ 0 → return; SEPPIA_CHECK(указатели); conv_w → SEPPIA_CHECK(m ≤ k_max_m); **быстрый путь** (m ≤ k_max_m && n_w2 == 1 && w2[0].b_experts == 1 && валиден): proj_a_expert_kernel<false, true><<<(m·top_k, rank), 256>>>(act_bf16, idx, null, null, p.a, a_experts, inter, rank, top_k, z_buf); weighted_sum_z_kernel<false><<<(m, ceil_div(rank, 256)), 256>>>(z_buf, wts, null, m, top_k, rank, z_sum); h_blocks = ceil_div(hidden, 32); conv_w → SEPPIA_CHECK(conv_state); tree_mask && conv_w → down_b_broadcast_conv_decode_kernel<true><<h_blocks, 256>>>(z_sum, p.b, m, hidden, rank, scale, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask); иначе <false>(…, null); return; lora.has_down() → run_down_lora_add<float, false>(act_bf16, m, idx, wts, null×3, lora, out_f32, z_buf, z_sum, shape, stream); conv_w → SEPPIA_CHECK(conv_state); blocks = ceil_div(hidden, 256); down_conv_epilogue_kernel<tree_mask ? true : false><<blocks, 256>>>(m, hidden, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask).
- **`lora_down_prefill(act_bf16, tokens, idx, wts, work, lora, out_bf16, slot_to_pos, z_buf, z_sum, shape, stream)`** — tokens ≤ 0 || !has_down() → return; SEPPIA_CHECK(указатели, включая work.pair_token/pair_dst/slot_to_pos); total_pairs = tokens·top_k; p_blocks = ceil_div(total_pairs, 256); build_slot_to_pos_kernel<<<p_blocks, 256>>>(work.pair_dst, total_pairs, slot_to_pos); run_down_lora_add<uint16_t, true>(act_bf16, tokens, idx, wts, work.pair_token, work.pair_dst, slot_to_pos, lora, out_bf16, z_buf, z_sum, shape, stream).

## src/kernels/moe/wgemm_q8_formats.cuh (651 строка)

Конфигурация и загрузка/декодирование Q8-форматов в SMEM для WGMМ. `seppia::kernels::moe::detail`.

### Конфигурация
- **`WgemmQ8Cfg<k_tm, k_fmt>`** — k_bk = 128; k_kch = k_bk/16 = 8; k_as = 2; k_ws = 2; k_has_min = (q4_k || q5_k); k_sub16 = (q6_k || q3_k); k_sub16_min = q2_k; k_blk32 = (q4_0 || q8_0 || iq4_nl || mxfp4); k_wstride_bytes = q8_0 ? 144 : ((q5_k || q6_k) ? 112 : (q2_k ? 48 : 80)); k_a_bytes = k_tm·128; k_ads_bytes = k_tm·4·sizeof(float2); k_w_bytes = k_tn·k_wstride; k_off_ads = k_as·k_a_bytes; k_off_w = k_off_ads + k_as·k_ads_bytes; k_smem_bytes = k_off_w + k_ws·k_w_bytes; static_assert k_tm ∈ {32, 64}; q8_0 → k_tm == 32; k_smem_bytes ≤ 49152; ≥ k_tm·136·2.

### Декод-хелперы
- `dec_q3k_word(qw, hw, sub, shift)` — lo = (qw>>shift)&0x03030303; hi = ((sub ≤ 2) ? hw << (2−sub) : hw >> (sub−2)) & 0x04040404; ((lo|hi) + 0x7C7C7C7C) ^ 0x80808080.
- **`mxfp4_sel_to_s8x4(sel)`** — k_pos_lo = 0x03020100; k_pos_hi = 0x0C080604; k_neg_lo = 0xFDFEFF00; k_neg_hi = 0xF4F8FAFC; sel7 = sel & 0x7777; pos = byte_perm(k_pos_lo, k_pos_hi, sel7); neg = byte_perm(k_neg_lo, k_neg_hi, sel7); smask = byte_perm(0x0000FF00, 0, (sel>>3)&0x1111); (pos & ~smask) | (neg & smask).
- **`mxfp4_u32_to_s8x4_pair(q32, lo_out, hi_out)`** — q4 = q32>>4; p_lo = (q32 & 0x000F000F) | (q4 & 0x00F000F0); p_hi = (q4 & 0x000F000F) | ((q32>>8) & 0x00F000F0); lo/hi = mxfp4_sel_to_s8x4(byte_perm(p, 0, 0x4420)).
- **`load_w_mxfp4_half(ws, tid, wbase0, wbase1, row_bytes, ks)`** — k_wstride = 80; ks_off = ks·68; grp = tid>>4; col_off = (tid&15)·4; base_off = grp·row_bytes + ks_off + col_off; step16 = 16·row_bytes; по i < 4: r = grp + i·16; cp_async4(ws + r·80 + col_off, p0); cp_async4(ws + (64+r)·80 + col_off, p1); p0/p1 += step16; tid < 128: tb = tid < 64 ? wbase0 : wbase1; cp_async4(ws + tid·80 + 64, tb + (tid&63)·row_bytes + ks_off + 64).
- `mxfp4_pack4_nibs(w, hi)` — v = hi ? w>>4 : w; (v & 0xF) | ((v>>4) & 0xF0) | ((v>>8) & 0xF00) | ((v>>12) & 0xF000).
- **`load_w_mxfp4_col_g32_half(ws, tid, expert_base, n0, hidden, ks)`** — group_bytes = hidden·sizeof(BlockMXFP4); half_d = hidden>>1; n0_half = n0>>1; tid < 32: kk = tid>>3; off16 = (tid&7)·16; src_sc = expert_base + (ks·4 + kk)·group_bytes + n0 + off16; cp_async16(ws + 8192 + kk·128 + off16, src_sc); по iter < 2: idx16 = tid + iter·256; kk = idx16>>7; k = (idx16>>2)&31; off16 = (idx16&3)·16; src_c = expert_base + (ks·4+kk)·group_bytes + hidden + k·half_d + n0_half + off16; cp_async16(ws + idx16·16, src_c).

### Загрузка весовой половины
- **`load_w_half_q8<k_fmt, k_s8tc, k_col_g32>(w_smem, slot, tid, wbase0, w_half_bytes, row_bytes, ks)`** — k_wstride = WgemmQ8Cfg<32, k_fmt>; ws = w_smem + slot;
  - k_col_g32 → load_w_mxfp4_col_g32_half; return.
  - sb = ks>>1; half = ks&1;
  - **k_s8tc**: q2_k (tile == 1344B): st = tid>>5; lane; src_strip = wbase0 + (st ≥ 4 ? w_half_bytes : 0) + (st&3)·strip_bytes + sb·k_tile_bytes; cp_async16_256b(ws + st·512 + lane·16, src_strip + half·512 + lane·16); lane < 16: cp_async8(ws + 4096 + st·128 + lane·8, src_strip + 1024 + lane·16 + half·8); cp_async4(ws + 5120 + st·64 + lane·4, src_strip + 1280 + lane·4); q3_k (tile == 1760B): cp_async16_256b(ws + st·512 + off16, src_strip + half·512 + off16); cp_async16_256b(ws + 4096 + st·512 + off16, src_strip + 1024 + off16); lane < 14: cp_async16(ws + 8192 + st·224 + off16, src_strip + 1536 + off16); иначе (iq4_xs/q4_k): st = tid>>6; off16 = (tid&63)·16; ql_src_off = st·strip_bytes + sb·k_tile_bytes + half·1024 + off16; cp_async16_256b(ws + st·1024 + off16, wbase0 + ql_src_off); cp_async16_256b(ws + (4+st)·1024 + off16, wbase1 + ql_src_off); k_hdr_threads = iq4_xs ? 32 : 64; k_hdr_shift = 3/4; k_hdr_mask = 7/15; k_hdr_strip_bytes = 128/256; tid < k_hdr_threads: hst = tid>>shift; hoff = (tid&mask)·16; src_off = hst·strip_bytes + sb·k_tile_bytes + 2048 + hoff; cp_async16(ws + 8192 + hst·strip_bytes + hoff, wbase0 + src_off); cp_async16(ws + 8192 + (4+hst)·strip_bytes + hoff, wbase1 + src_off).
  - **iq4_xs (row-major)**: sb_off = sb·136; qs_off = sb_off + 8 + half·64; r0 = tid>>3; c8 = (tid&7)·8; по i < 2: r = r0 + i·32; cp_async8(ws + r·80 + 16 + c8, wbase0 + r·row_bytes + qs_off + c8); cp_async8(ws + (64+r)·80 + 16 + c8, wbase1 + …); tid < 64: cp_async8(ws + tid·80, wbase0 + tid·row_bytes + sb_off); tid ∈ [64,128): cp_async8(ws + tid·80, wbase1 + (tid−64)·row_bytes + sb_off).
  - **q4_k**: sb_off = sb·144; r = tid>>2; c16 = (tid&3)·16; cp_async16_256b(ws + r·80 + 16 + c16, wbase0 + r·row_bytes + sb_off + 16 + half·64 + c16); (64+r) аналогично wbase1; c16 == 0: cp_async16(ws + r·80, p0); cp_async16(ws + (64+r)·80, p1).
  - **q5_k**: sb_off = sb·176; cp_async16_256b(ws + r·80 + 48 + c16, wbase0 + r·row_bytes + sb_off + c16 + 48 + half·64); (64+r) wbase1; c16 < 48: cp_async16(ws + r·80 + c16, p0); (64+r).
  - **mxfp4** → load_w_mxfp4_half.
  - **iq4_nl/q4_0**: r = tid>>2; b = tid&3; blk_off = (ks·4 + b)·sizeof(BlockQ4_0); по hn < 2: bp = (hn ? wbase1 : wbase0) + r·row_bytes + blk_off; dst = ws + (hn·64 + r)·80; *(uint16*)(dst + b·2) = ld16_b2(bp); qd = (uint32*)(dst + 16 + b·16); по j < 4: qd[j] = load_u32_b2_perm(bp + 2 + j·4).
  - **q2_k**: sb_off = sb·sizeof(BlockQ2_K); grp = tid>>3; col_off = (tid&7)·4; qs_base = grp·row_bytes + sb_off + 16 + half·32 + col_off; step32 = 32·row_bytes; по i < 2: r = grp + i·32; cp_async4(ws + r·80 + 16 + col_off, p0); cp_async4(ws + (64+r)·80 + 16 + col_off, p1); p += step32; sr = tid>>1; sc_off = (tid&1)·4; sc_base = sr < 64 ? wbase0 : wbase1; cp_async4(ws + sr·80 + 8 + sc_off, sc_base + (sr&63)·row_bytes + sb_off + half·8 + sc_off); tid < 128: dm_base = tid < 64 ? wbase0 : wbase1; cp_async4(ws + tid·80, dm_base + (tid&63)·row_bytes + sb_off + 80).
  - **iq3_s**: r = tid>>2; c = tid&3; sb_off = sb·sizeof(BlockIQ3_S); по hn < 2: bp = (hn ? wbase1 : wbase0) + r·row_bytes + sb_off; dst = ws + (hn·64 + r)·80; qs_dst = (uint32*)(dst+16); sg_dst = (uint32*)(dst+48); qs_dst[c·2] = load_u32_b2_perm(bp + 2 + half·32 + c·8); qs_dst[c·2+1] = (… + 4); sg_dst[c] = load_u32_b2_perm(bp + 74 + half·16 + c·4); c == 0: *(uint16*)dst = ld16_b2(bp); *(uint16*)(dst+2) = ld16_b2(bp + 106 + half·2); *(uint32*)(dst+4) = load_u32_b2_perm(bp + 66 + half·4).
  - **q8_0**: r = tid>>2; b = tid&3; blk_off = (ks·4 + b)·sizeof(BlockQ8_0); по hn: *(uint16*)(dst + b·2) = ld16_b2(bp); qd = (uint32*)(dst + 16 + b·32); по j < 8: qd[j] = load_u32_b2_perm(bp + 2 + j·4).
  - **q3_k**: r = tid>>2; c = tid&3; sb_off = sb·sizeof(BlockQ3_K); по hn: hm_dst = (uint32*)(dst+16); qs_dst = (uint32*)(dst+48); hm_dst[c·2]/[c·2+1] = load_u32_b2_perm(bp + c·8 / +4); qs_dst[c·2]/[+1] = load_u32_b2_perm(bp + 32 + half·32 + c·8 / +4); c < 3: ((uint32*)dst)[c] = load_u32_b2_perm(bp + 96 + c·4); иначе: *(uint16*)(dst+12) = ld16_b2(bp + 108).
  - **q6_k**: ql_dst = (uint32*)(dst+48); qh_dst = (uint32*)(dst+16); по j < 4: ql_dst[c·4+j] = load_u32_b2_perm(bp + half·64 + (c·4+j)·4); qh_dst[c·2]/[+1] = load_u32_b2_perm(bp + 128 + half·32 + c·8 / +4); c < 2: ((uint32*)dst)[c] = load_u32_b2_perm(bp + 192 + half·8 + c·4); c == 2: *(uint16*)(dst+8) = ld16_b2(bp + 208).

### Масштабы
- **`decode_q8_scale<k_fmt, k_s8tc, k_col_g32>(ws, col, ib, kk_g, s_a, s_b)`** — k_col_g32: s_a = quant_e8m0_to_f32_half(ws[8192 + kk_g·128 + col]); s_b = 0; k_s8tc && q3_k: strip = col>>4; r = col&15; hstrip = ws + 8192 + strip·224; sc = (uint32*)(hstrip + r·12); d = f16(hstrip + 192 + r·2); decode_q3k_subblock_scales(sc[0..2], d, ib, s_a, s_b); row_blk = k_s8tc ? ws + 8192 + col·(iq4_xs ? 8 : 16) : ws + col·k_wstride; iq4_xs: hdr = uint2(row_blk); ls = ((hdr.y >> 4ib) & 0xF) | (((hdr.x >> (16 + 2ib)) & 3) << 4); s_a = half2float(hdr.x & 0xFFFF)·(ls − 32); s_b = 0; q4_k/q5_k: hdr = uint4(row_blk); kk = ib&3; sc = ib < 4 ? (hdr.y >> 8kk) & 0x3F : ((hdr.w >> 8kk) & 0xF) | ((hdr.y >> (8kk + 2)) & 0x30); mv = ib < 4 ? (hdr.z >> 8kk) & 0x3F : ((hdr.w >> (8kk + 4)) & 0xF) | ((hdr.z >> (8kk + 2)) & 0x30); s_a = f16(hdr.x)·sc; s_b = f16(hdr.x>>16)·mv; mxfp4: s_a = quant_e8m0_to_f32_half(row_blk[kk_g·17]); s_b = 0; iq4_nl/q4_0/q8_0: s_a = f16(row_blk + kk_g·2); s_b = 0; iq3_s: d = f16(row_blk); sc_b = row_blk[2 + (kk_g>>1)]; ls = (kk_g&1) ? sc_b>>4 : sc_b&0xF; s_a = d·(1 + 2·ls); s_b = 0; q2_k: s_a = s_b = 0; q3_k: sc = (uint32*)row_blk; d = f16(row_blk + 12); decode_q3k_subblock_scales(sc[0..2], d, ib, s_a, s_b); q6_k: d = f16(row_blk + 8); sc0/sc1 = int8(row_blk[kk_g·2]/[+1]); s_a = d·sc0; s_b = d·sc1.

### Декод B-фракции
- **`decode_w_half_q8<k_fmt, k_mode, k_split, k_s8tc, k_col_g32>(ws, warp, lane, g, c, kk, ib, b0[2], b1[2])`** — k_wstride = WgemmQ8Cfg<32>; k_col_g32 (mxfp4, down, !split): is_odd = g & 1; k_base = (is_odd ? 16 : 0) + c·4; по nt < 2: j = (warp·16 + nt·8 + g)>>1; col_base = ws + (kk·32 + k_base)·64 + j; my4 = col_base[0] | col_base[64]<<8 | col_base[128]<<16 | col_base[192]<<24; peer4 = shfl_xor(my4, 4); w_lo = is_odd ? peer4 : my4; w_hi = is_odd ? my4 : peer4; b0[nt] = mxfp4_sel_to_s8x4(mxfp4_pack4_nibs(w_lo, is_odd)); b1[nt] = …(w_hi); return. k_s8tc: q2_k — qs_u32 = (uint32*)ws; shift = 2·kk; up+split: strip0 = warp>>1; h = warp&1; r_loc = h·8 + g; sc0 = ws + 4096 + strip0·128 + r_loc·8 + 2kk; sc1 = ws + 4096 + (4+strip0)·128 + …; idx0 = (strip0·32 + lane)·4 + h; b0[0] = ((qs_u32[idx0] >> shift) & 0x03030303)·(sc0[0] & 0xF); b1[0] = …(idx0+2, sc0[1]); idx1 = ((4+strip0)·32 + lane)·4 + h; b0[1]/b1[1] — sc1; иначе: sc0 = ws + 4096 + warp·128 + g·8 + 2kk; sc1 = … + (8+g)·8; idx = (warp·32 + lane)·4; b0[0] = ((qs_u32[idx]>>shift)&mask)·(sc0[0]&0xF); b1[0] = (idx+2, sc0[1]); asm volatile("" : "+r"); b0[1] = (idx+1, sc1[0]); b1[1] = (idx+3, sc1[1]); q3_k — qs_u32/hm_u32 = ws/ws+4096; up+split: b0[0] = dec_q3k_word(qs[idx0], hm[idx0], ib, shift); b1[0] = (idx0+2); b0[1]/b1[1] = (idx1/idx1+2); иначе idx = (warp·32+lane)·4; b0[0] = (idx); b1[0] = (idx+2); asm; b0[1] = (idx+1); b1[1] = (idx+3); иначе (iq4_xs/q4_k): ql_base = (uint4*)ws; qg = kk>>1; q_odd = kk&1; up+split: strip0 = warp>>1; hi_half = warp&1; p0 = ql_base[(strip0·2 + qg)·32 + lane]; p1 = ql_base[((4+strip0)·2 + qg)·32 + lane]; w0 = q_odd ? (hi_half ? p0.w : p0.z) : (hi_half ? p0.y : p0.x); w1 — p1; иначе p = ql_base[(warp·2 + qg)·32 + lane]; w0 = q_odd ? p.z : p.x; w1 = q_odd ? p.w : p.y; iq4_xs: b0[0] = iq4_lo_to_s8x4(w0); b1[0] = iq4_hi_to_s8x4(w0); b0[1]/b1[1] — w1; иначе: b0[0] = w0 & 0x0F0F0F0F; b1[0] = (w0>>4) & mask; b0[1]/b1[1] — w1. **row-major** (по nt < 2): base_n = (up && split) ? nt·64 + warp·8 : warp·16 + nt·8; rb = ws + (base_n + g)·k_wstride; mxfp4: off = kk·17 + 1 + c·4; w_idx = off>>2; rem = (kk+1)&3; w0 = rw[w_idx]; q32 = rem == 0 ? w0 : funnelshift_r(w0, rw[w_idx+1], rem·8); mxfp4_u32_to_s8x4_pair(q32, b0[nt], b1[nt]); q4_0: q32 = *(uint32*)(rb + 16 + kk·16 + c·4); b0 = ((q32 & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080; b1 = (((q32>>4) & mask) + …) ^ …; iq4_xs/iq4_nl: q32 = *(uint32*)(rb + 16 + kk·16 + c·4); b0 = iq4_lo_to_s8x4(q32); b1 = iq4_hi_to_s8x4(q32); q2_k: sc_lo = rb[8 + 2kk] & 0xF; sc_hi = rb[8 + 2kk + 1] & 0xF; b0 = ((*(uint32*)(rb + 16 + c·4) >> shift) & 0x03030303)·sc_lo; b1 = ((*(uint32*)(rb + 32 + c·4) >> shift) & mask)·sc_hi; iq3_s: qh_b = rb[4 + kk]; idx_lo = rb[16 + kk·8 + c] | ((qh_b >> c) & 1)<<8; idx_hi = rb[16 + kk·8 + 4 + c] | ((qh_b >> (4+c)) & 1)<<8; sg_lo = rb[48 + kk·4 + (c>>1)]; sg_hi = rb[48 + kk·4 + 2 + (c>>1)]; s_lo/s_hi = (c&1) ? >>4 : &0xF; b0 = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + idx_lo), s_lo); b1 — idx_hi/s_hi; q8_0: b0 = *(uint32*)(rb + 16 + kk·32 + c·4); b1 = (… + 16 + c·4); q4_k: ql = rb + 16 + (kk>>1)·32; u0 = *(uint32*)(ql + c·4); u1 = *(uint32*)(ql + 16 + c·4); kk&1 → b0 = (u0>>4)&mask, b1 = (u1>>4)&mask; иначе b0 = u0&mask, b1 = u1&mask; q5_k: ql = rb + 48 + (kk>>1)·32; u0/u1; h0 = *(uint32*)(rb + 16 + c·4); h1 = (rb + 32 + c·4); lo0/lo1 = (kk&1) ? >>4 : &mask; b0 = lo0 | q5k_hi_bit(h0, ib); b1 = lo1 | q5k_hi_bit(h1, ib); q3_k: q0 = *(uint32*)(rb + 48 + c·4); q1 = (rb + 64 + c·4); h0 = (rb + 16 + c·4); h1 = (rb + 32 + c·4); b0 = dec_q3k_word(q0, h0, ib, 2kk); b1 = dec_q3k_word(q1, h1, ib, 2kk); q6_k: ql = rb + 48 + (kk&1)·32; u0/u1; h0/h1 = rb+16/+32 + c·4; lo0/lo1 = (kk ≥ 2) ? >>4 : &mask; b0 = q6_sub32_u32(lo0 | q6k_hi2_bits(h0, kk)); b1 аналогично; asm volatile barrier.

## src/kernels/moe/kquant_down_codec.cuh (770 строк)

Кодек K-квантов (q4_k/q5_k/q6_k/iq4_xs) для down-пути: загрузка 256-строк, декомпозиция, dot-произведения с Q8-активациями и bf16-активациями. `seppia::kernels::moe::detail`.

### Хелперы
- **`decode_kquant_dm_scales(hdr (uint4), g, d0, d1, mn0, mn1)`** — dm = half22float2(hdr.x); g < 2: sh = 16g; sc0 = (hdr.y>>sh)&63; sc1 = (hdr.y>>(sh+8))&63; m0 = (hdr.z>>sh)&63; m1 = (hdr.z>>(sh+8))&63; иначе sh = 16(g−2): sc0 = ((hdr.w>>sh)&0xF) | (((hdr.y>>(sh+6))&3)<<4); sc1 = ((hdr.w>>(sh+8))&0xF) | (((hdr.y>>(sh+14))&3)<<4); m0 = ((hdr.w>>(sh+4))&0xF) | (((hdr.z>>(sh+6))&3)<<4); m1 = ((hdr.w>>(sh+12))&0xF) | (((hdr.z>>(sh+14))&3)<<4); d0 = dm.x·sc0; d1 = dm.x·sc1; mn0 = dm.y·m0; mn1 = dm.y·m1.

### Sb256Lane (строчная загрузка)
- **`Sb256Lane<iq4_xs>`** — `{int32_t w0[8]; int32_t w1[8]; float dl0, dl1}`; **`<q4_k>`** — `{uint4 ql0, ql1; float d0, d1, mn0, mn1}`; **`<q5_k>`** — `{int32_t w0[8], w1[8]; float d0, d1, mn0, mn1}`; **`<q6_k>`** — `{int32_t w0[8], w1[8]; float d0_lo, d0_hi, d1_lo, d1_hi}`.
- **`load_sb256_lane<k_fmt, E>(row_ptr, sb, g, sb_base_lane, pol)`** — iq4_xs: blk = row_ptr + sb·sizeof(BlockIQ4_XS); g == 0 → hdr0/hdr1 = ld_u32_hinted(blk/+4); shfl от sb_base_lane; d = f16(hdr0 & 0xFFFF); sh = hdr0>>16; sl_b = (hdr1 >> 8g) & 0xFF; ls0 = (sl_b & 0xF) | ((sh >> 4g) & 3)<<4; ls1 = (sl_b>>4) | ((sh >> (4g+2)) & 3)<<4; dl0 = d·(ls0−32); dl1 = d·(ls1−32); qp = blk + 8 + 32g; a0/a1/b0/b1 = ld_stream_u2(qp + 0/8/16/24); qa/qb[4]; по j < 4: w0[j] = iq4nl_decode4_nibbles(qa[j] & mask); w0[j+4] = (qa[j]>>4) & mask; w1 — qb. q4_k: blk = row_ptr + sb·sizeof(BlockQ4_K); g == 0 → hdr = ld_stream_256b(blk); shfl ×4; decode_kquant_dm_scales(hdr, g, d0, d1, mn0, mn1); ql0 = ld_stream_256b(blk + 16 + 32g); ql1 = (blk + 32 + 32g). q5_k: aux = (g < 3) ? ld_stream_256b(blk + 16g) : 0; hdr = shfl(aux, sb_base_lane); qh0 = shfl(aux, sb_base_lane+1); qh1 = (sb_base_lane+2); decode_kquant_dm_scales; ql0 = (blk + 48 + 32g); ql1 = (blk + 64 + 32g); qv/hv[8]; по j < 8: w0[j] = (qv[j] & mask) | q5k_hi_bit(hv[j], 2g); w1[j] = ((qv[j]>>4) & mask) | q5k_hi_bit(hv[j], 2g+1). q6_k: odd = sb & 1; p32 = odd ? blk−2 : blk; half = g>>1; hi_nib = g&1; ql_base = half·16; qh_base = 32 + half·8; read_u32(idx): a = ld_stream_u32(p32 + idx); !odd → a; иначе prmt(a, ld_stream_u32(p32+idx+1), 0x5432); sc_w = read_u32(48 + g); d_raw = g == 0 ? (odd ? ld_stream_u32(p32+52) : ld_stream_u16(blk+208)) : 0; d_w = shfl(d_raw, sb_base_lane); d = f16(odd ? d_w>>16 : d_w & 0xFFFF); d0_lo = d·int8(sc_w & 0xFF); d0_hi = d·int8((sc_w>>8)&0xFF); d1_lo/d1_hi — байты 2/3; q_idx0 = 2·hi_nib; q_idx1 = +1; по j < 8: qla = read_u32(ql_base + j); qlb = read_u32(ql_base + 8 + j); qh = read_u32(qh_base + j); lo0/lo1 = hi_nib ? >>4 : &mask; w0[j] = q6_sub32_u32(lo0 | q6k_hi2_bits(qh, q_idx0)); w1[j] — q_idx1.

### dot_sb256_q8 (Q8-активации)
- **`dot_sb256_q8<k_fmt, kBlocks, kNeedSum>(w, b0, b1, x_qs[kBlocks][8], x_d[kBlocks], x_sum)`** — iq4_xs: по j < 8: s0 = dp4a(w.w0[j], x_qs[b0][j], s0); s1 — w1/b1; return fmaf(w.dl0·x_d[b0], s0, (w.dl1·x_d[b1])·s1); q4_k: qv[8] = ql0/ql1; по j: s0 = dp4a(qv[j] & mask, x_qs[b0][j], s0); s1 = dp4a((qv[j]>>4) & mask, x_qs[b1][j], s1); t0 = x_d[b0]·fmaf(w.d0, s0, −w.mn0·x_sum[b0]); t1 — b1/d1/mn1; t0 + t1; q5_k: аналогично q4_k по w0/w1; q6_k: по j < 4: s0/s0_hi/s1/s1_hi = dp4a(w.w0[j]/[j+4], …); t0 = x_d[b0]·fmaf(w.d0_lo, s0, w.d0_hi·s0_hi); t1 — d1_lo/d1_hi; t0 + t1.

### Q8Block и Sb256Raw8L/Sb256Dec8L
- **`Q8Block`** (alignas 16, sizeof == 48) — `{int32_t qs[8]; float d; int32_t sum; int32_t pad[2]}`.
- **`Sb256Raw8L<q4_k>`** — `{uint4 hdr, ql}`; **`<iq4_xs>`** — `{uint2 hdr, q0, q1}`; **`<q5_k>`** — `{uint4 hdr_qh, ql}`; **`<q6_k>`** — `{uint32_t ql[4], qh[2], sc_d}`.
- **`Sb256Dec8L<q4_k>`** — `{uint4 ql; float d0, d1, mn0, mn1}`; **`<iq4_xs>`** — `{int32_t w0[4], w1[4]; float dl0, dl1}`; **`<q5_k>`** — `{int32_t w0[4], w1[4]; float d0, d1, mn0, mn1}`; **`<q6_k>`** — `{int32_t w[8]; uint32_t sc0, sc1; float d}`.
- **`load_sb256_raw_8l<k_fmt, E>(row_ptr, sb, l8, pol)`** — q4_k: l16 = (sb<<3)|l8; raw.ql = ld_stream_256b(row_ptr + 16·l16); l16 < 2 → raw.hdr = ld_stream_256b(row_ptr + 256 + 16·l16); iq4_xs: blk = row_ptr + sb·sizeof(BlockIQ4_XS); l8 == 0 → raw.hdr = ld_stream_u2(blk); raw.q0 = ld_stream_u2(blk + 8 + 8·l8); raw.q1 = (blk + 72 + 8·l8); q5_k: blk = …BlockQ5_K; raw.ql = ld_stream_256b(blk + 48 + 16·l8); l8 < 3 → raw.hdr_qh = (blk + 16·l8); q6_k: odd = sb&1; p32 = odd ? blk−2 : blk; raw.ql[0..3] = ld_stream_u32(p32 + 0/8/16/24 + l8); raw.qh[0/1] = (p32 + 32/40 + l8); l8 < 4 → raw.sc_d = (p32 + 48 + l8); l8 == 4 → sc_d = odd ? (p32+52) : u16(blk+208).
- **`decode_sb256_8l<k_fmt>(raw, l8, sb_base, hmask)`** — q4_k: hw_base = sb_base & ~15; sb = (sb_base>>3)&1; hdr_src = hw_base + (sb == 0 ? 0 : 9); hdr = shfl(raw.ql, hdr_src) ×4; ql_src = sb == 0 ? hw_base + 1 + l8 : (l8 < 6 ? hw_base + 10 + l8 : hw_base + l8 − 6); q_a = shfl(raw.ql, ql_src); q_b = shfl(raw.hdr, ql_src); from_tail = sb == 1 && l8 ≥ 6; dec.ql = from_tail ? q_b : q_a; g = l8>>1; decode_kquant_dm_scales(hdr, g, d0, d1, mn0, mn1); iq4_xs: hdr.x/y = shfl(hmask, raw.hdr.x/y, sb_base); d = f16(hdr.x & 0xFFFF); sh = hdr.x>>16; ib0 = l8>>1; ib1 = ib0+4; ls0 = ((hdr.y >> 4ib0) & 0xF) | ((sh >> 2ib0) & 3)<<4; ls1 — ib1; dl0 = d·(ls0−32); dl1 = d·(ls1−32); w0[0..3] = iq4nl_decode4_nibbles(q0.x/y & mask, (q0.x/y)>>4 & mask); w1 — q1; q5_k: hdr = shfl(raw.hdr_qh, sb_base); qh_src = sb_base + 1 + (l8&1); qh[4] = shfl(raw.hdr_qh, qh_src); ql[4] = raw.ql; g = l8>>1; decode_kquant_dm_scales(hdr, g, …); по j < 4: w0[j] = (ql[j] & mask) | q5k_hi_bit(qh[j], 2g); w1[j] = ((ql[j]>>4) & mask) | q5k_hi_bit(qh[j], 2g+1); q6_k: odd = ((sb_base>>3)&1) != 0; u[6] = {ql[0..3], qh[0], qh[1]}; sc0_l0 = shfl(raw.sc_d, sb_base); по k < 6: next_l = shfl_down(u[k], 1); next_0 = k < 5 ? shfl(u[k+1], sb_base) : sc0_l0; u[k] = odd ? prmt(u[k], l8 == 7 ? next_0 : next_l, 0x5432) : u[k]; sc_next = shfl_down(raw.sc_d, 1); sc_a = odd ? prmt(raw.sc_d, sc_next, 0x5432) : raw.sc_d; d_w = shfl(raw.sc_d, sb_base + 4); d = f16(odd ? d_w>>16 : d_w & 0xFFFF); sw0..sw3 = shfl(sc_a, sb_base + 0..3); sel = l8 < 4 ? 0x6420 : 0x7531; sc0 = prmt(sw0, sw1, sel); sc1 = prmt(sw2, sw3, sel); w[0..7] = q6_sub32_u32((u[0/1] & mask) | (u[4/5] << 4 / << 2 / & 0x30303030 / >> 2 & mask) — 8 вариантов);

### dot_sb256_8l_smem / _global
- **`dot_sb256_8l_smem<k_fmt, kBlocks, kNeedSum>(dec, sb, l8, x_qs[kBlocks][8], x_d[kBlocks], x_sum)`** — q4_k: g = l8>>1; h = l8&1; b0 = sb·8 + 2g; b1 = b0+1; woff = h·4; по j < 4: s0 = dp4a(qv[j] & mask, x_qs[b0][woff+j], s0); s1 = dp4a((qv[j]>>4) & mask, x_qs[b1][woff+j], s1); t0 = x_d[b0]·(h == 0 ? fmaf(d0, s0, −mn0·x_sum[b0]) : d0·s0); t1 — b1; t0 + t1; iq4_xs: b0 = sb·8 + (l8>>1); b1 = b0+4; h = (l8&1)·2; s0 = dp4a(w0[0], x_qs[b0][h+0]) + w0[1]@[h+1] + w0[2]@[h+4] + w0[3]@[h+5]; s1 — w1/b1; fmaf(dl0·x_d[b0], s0, (dl1·x_d[b1])·s1); q5_k — аналогично q4_k по w0/w1; q6_k: по sub < 8: b = sb·8 + sub; scp = sub < 4 ? sc0 : sc1; sc_i = int8((scp >> 8(sub&3)) & 0xFF); dp = dp4a(w[sub], x_qs[b][l8], 0); acc = fmaf(d·x_d[b], sc_i·dp, acc).
- **`dot_sb256_8l_global<k_fmt>(dec, sb, l8, qrow (Q8Block*))`** — q4_k: qb0/qb1 = qrow + b0/b1; x0/x1 = load_ro_u4(qb->qs + h·4); s0/s1 = dp4a по xv0/xv1; xd0/xd1 = load_ro_f32(&qb->d); t0/t1 с load_ro_i32(&qb->sum) при h == 0; iq4_xs: x0a/x0b/x1a/x1b = load_ro_u4(qb->qs + 0/4); s0 = dp4a(w0[0], h == 0 ? x0a.x : x0a.z) + …; fmaf(dl0·load_ro_f32(&qb0->d), s0, (dl1·qb1->d)·s1); q5_k — аналогично q4_k; q6_k: по sub < 8: qb = qrow + sb·8 + sub; dp = dp4a(w[sub], load_ro_i32(qb->qs + l8), 0); acc = fmaf(d·load_ro_f32(&qb->d), sc_i·dp, acc).

### bf16-активации
- **`dot_q4k_8l_bf16(dec, sb, l8, act_row)`** — g = l8>>1; h = l8&1; col0 = sb·256 + g·64 + h·16; col1 = col0 + 32; qv[4] = dec.ql; k128 = bf16x2(128); s0/s1/sx0/sx1 = bf16x2(0); accum_pair(qword, ax0, ax1, bx0, bx1): lo = qword & 0x0F0F0F0F; hi = (qword>>4) & mask; wl0_u = prmt(lo, 0x43, 0x4140); wl1_u = prmt(lo, 0x43, 0x4342); wh0/wh1 — hi; wl0/wl1/wh0/wh1 = hsub2(bf16x2(u), k128); a0/a1/b0/b1 = bf16x2(ax0/ax1/bx0/bx1); sx0 = hadd2(sx0, hadd2(a0, a1)); s0 = hfma2(wl0, a0, s0); s0 = hfma2(wl1, a1, s0); sx1/s1 — b0/b1; x0a/x1a = load_ro_u4(act_row + col0/col1); accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y); accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w); x0b/x1b = (col0+8 / col1+8); accum_pair(qv[2], …); accum_pair(qv[3], …); fs0/fs1/fx0/fx1 = bfloat1622float2; return fmaf(d0, fs0.x + fs0.y, −mn0·(fx0.x + fx0.y)) + fmaf(d1, fs1.x + fs1.y, −mn1·(fx1.x + fx1.y)).
- **`dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act_row)`** — q4_k → dot_q4k_8l_bf16; q5_k: g/h/col0/col1; k128; accum_pair(w0, w1, ax0, ax1, bx0, bx1): wl0_u = prmt(w0, 0x43, 0x4140); wl1_u = prmt(w0, 0x43, 0x4342); wh0/wh1 — w1; wl/wh = hsub2(…, k128); sx0 = hadd2(sx0, hadd2(a0, a1)); s0 = hfma2(wl0, a0, s0); hfma2(wl1, a1, s0); sx1/s1 — b; x0a/x1a = load_ro_u4(act_row + col0/col1); accum_pair(w0[0], w1[0], x0a.x, x0a.y, x1a.x, x1a.y); accum_pair(w0[1], w1[1], x0a.z, x0a.w, x1a.z, x1a.w); x0b/x1b (col+8): accum_pair(w0[2], w1[2], …); accum_pair(w0[3], w1[3], …); итог как в q4_k; иначе (q6_k): k160 = bf16x2(160); acc = 0; по sub < 8: x = __ldg(uint2*)(act_row + sb·256 + sub·32 + l8·4); u_raw = (dec.w[sub] ^ 0x80808080) − 0x60606060; w0_u = prmt(u_raw, 0x43, 0x4140); w1_u = (0x4342); w0/w1 = hsub2(…, k160); x0/x1 = bf16x2(x.x/x.y); f = bfloat1622float2(hfma2(w1, x1, hmul2(w0, x0))); scp = sub < 4 ? sc0 : sc1; sc = int8((scp >> 8(sub&3)) & 0xFF); acc = fmaf(d·sc, f.x + f.y, acc).

## src/kernels/moe/wgemm_mxfp8_120a.cu (501 строка)

WGMМ mxfp8/mxfp8_block32/fp8_block для sm_120a (block-scaled MMA). `seppia::kernels::moe`.

### MMA-примитив
- **`mma_m16n8k32_mxfp8<kBidA, kTidA, kBidB, kTidB>(d[4], a[4], b0, b1, sfa, sfb)`** (SEPPIA_HAS_SM120_FAMILY) — PTX `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`; static_assert kBidA/kBidB ∈ 0..3, kTidA/kTidB ∈ 0..3.

### Квантование активаций
- **`quantize_mxfp8_bf16_kernel(x_bf16, rows, cols, out_codes, out_scales)`** — `__launch_bounds__(256)`; n_blks = cols>>5; total = rows·n_blks; bi = blockIdx.x·256 + tid; bi ≥ total → return; src = (uint4*)(x_bf16 + bi·32); v[4] = pdl_load_gpu_relaxed_u4(src + q); amax = max по nvfp4::bf16x8_finite_amax(v[q]); sc = 0x7F; inv = 0; amax_to_ue8m0(amax, 1/nvfp4::k_e4m3_max, sc, inv); out_scales[bi] = sc; dst = (uint2*)(out_codes + bi·32); по q < 4: f[8] = unpack_bf16x8(v[q]); dst[q] = uint2(f32x4_to_e4m3x4(f[0..3]·inv), f32x4_to_e4m3x4(f[4..7]·inv)).

### Конфигурация
- **`WgemmMxfp8Cfg<k_tm>`** — k_bk = 128; k_stages = k_tm ≤ 32 ? 3 : 2; k_min_blocks = k_tm ≤ 32 ? 2 : 1; k_warp_m = k_tm/2; k_mt = k_warp_m/16; k_a_bytes = k_tm·128; k_w_bytes = k_tn·128; k_w_sc_bytes = k_tn·4; k_a_sc_bytes = (k_tm·4 + 255) & ~255; k_off_w = k_a_bytes; k_off_w_sc = k_off_w + k_w_bytes; k_off_a_sc = k_off_w_sc + k_w_sc_bytes; k_stage_bytes = (k_off_a_sc + k_a_sc_bytes + 255) & ~255; k_smem_bytes = k_stages·k_stage_bytes; static_assert k_tm ∈ {32, 128}; k_smem_bytes ≤ 81920; k_tm·136·2 ≤ k_smem_bytes.

### Device-шаги
- **`mma_mxfp8_row_x4<k_bid, k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4×mma_m16n8k32_mxfp8<k_bid, k_tid_a, k_bid, 0..3>(row_acc[i], a, b0[2i]/b1[2i], b0[2i+1]/b1[2i+1], sfa, sfb).
- **`mxfp8_kstep_1mt<k_kk, k_mt_idx>(rd_base, w_off0, a_off0, off_w, sfa, sfb, blk_acc[4][4])`** — k_xor = k_kk << 5; w_k = rd_base + off_w + (w_off0 ^ k_xor); a_k = rd_base + (a_off0 ^ k_xor) + k_mt_idx·2048; ldmatrix_x4(b0, w_k); ldmatrix_x4(b1, w_k + 2048); ldmatrix_x4(a0, a_k); mma_mxfp8_row_x4<k_kk, k_mt_idx & 1>(blk_acc, a0, b0, b1, sfa, sfb).
- **`mxfp8_fp8blk_mt<k_mt_idx>(rd_base, w_off0, a_off0, off_w, sfa, sfb, ws0, ws1, acc_row[4][4])`** — blk_acc = 0; mxfp8_kstep_1mt<0..3>; по nt: acc_row[nt][i] = fmaf(blk_acc[nt][i], {ws0, ws1, ws0, ws1}[i], acc_row[nt][i]); asm volatile("" : "+f"(acc_row[0][0]), "+f"(acc_row[3][3])).
- **`mxfp8_kstep<k_kk, k_mt>(rd_base, w_off0, a_off0, off_w, sfa0, sfa1, sfb, acc[k_mt][4][4])`** — k_xor = k_kk << 5; w_k/a_k; ldmatrix_x4 b0/b1/a0; k_mt == 1: mma_mxfp8_row_x4<0>(acc[0], a0, b0, b1, sfa0, sfb); k_mt == 4: a1 = ldmatrix(a_k + 2048); mma(acc[0], a0, …, sfa0); a0 = ldmatrix(a_k + 4096); mma(acc[1], a1, …, sfa0); a1 = ldmatrix(a_k + 6144); mma(acc[2], a0, …, sfa1); mma(acc[3], a1, …, sfa1); asm volatile barrier.

### Ядро
- **`wgemm_mxfp8_120a_kernel<k_fmt, k_mode, k_split, k_tm, k_softcap>(g (WgemmMxArgs))`** — `__launch_bounds__(k_nt, k_min_blocks)`; k_is_up = mode == up; k_is_fp8_blk = k_fmt == fp8_block; k_cols = g.k; n_ks = k_cols/128; sc_cols = k_cols>>5; ne = up ? 2·inter : hidden; ntiles_n = ne/k_tn; tile_idx = blk/ntiles_n; tile_idx ≥ *g.w.tiles_n → return; tile_p = g.w.tiles + tile_idx; e/pb/n = expert/pair_begin/pairs; n ≤ 0 → return; n_tile = blk % ntiles_n; n0 = n_tile·k_tn; extern SMEM (align 128); smem_base = smem_addr(smem); tid/lane/warp; warp_m = warp>>2; warp_n = warp&3; g_id = lane>>2; c = lane&3; r_ld = tid>>3; ch_ld = tid&7; dst0 = swizzle_128(r_ld, ch_ld); w_global_row(smem_row) = e·ne + (up&&split ? n_tile·64 + (row>>1) + ((row&1) ? inter : 0) : n0 + row); wsrc[i] = codes + w_global_row(r_ld + i·32)·k_cols + ch_ld·16 (i < 4); k_a_iters = k_tm/32; asrc[i]/asz_mask: r = r_ld + i·32; rr = r < n ? r : 0; arow = up ? a_codes + pair_token[pb+rr]·k_cols : a_codes + (pb+rr)·k_cols; asrc[i] = arow + ch_ld·16; r < n → asz_mask |= 1<<i; ssrc: tid < k_tn → mxfp8: scales + w_global_row(tid)·sc_cols; mxfp8_block32: scales + (w_global_row(tid)>>5)·sc_cols; tid ∈ [k_tn, k_tn+k_tm) → a_scales + (up ? pair_token[pb+rr] : pb+rr)·sc_cols; a_ssz = r < n ? 4 : 0; **load_stage(stage_off)**: по i < 4: cp_async16_256b(base + k_off_w + dst0 + i·4096, wsrc[i]); wsrc[i] += k_bk; по i < k_a_iters: cp_async16(base + dst0 + i·4096, asrc[i], (asz_mask >> i) & 1 ? 16 : 0); asrc[i] += k_bk; tid < k_tn && !k_is_fp8_blk: cp_async4_z_u32(base + k_off_w_sc + tid·4, ssrc, 4); ssrc += 4; tid ∈ [k_tn, k_tn+k_tm): cp_async4_z_u32(base + k_off_a_sc + (tid−k_tn)·4, ssrc, a_ssz); ssrc += 4; пребуферизация s < k_stages−1: s < n_ks → load_stage(s·k_stage_bytes); cp_async_commit; a_off0 = swizzle_128(warp_m·k_warp_m + (lane&15), lane>>4); mat = lane>>3; w_row_ld = warp_n·32 + (mat>>1)·8 + (lane&7); w_off0 = swizzle_128(w_row_ld, mat&1); w_sc_off = (warp_n·32 + c·8 + g_id)·4; a_sc_off0 = k_tm == 32 ? (warp_m·16 + (c&1)·8 + g_id)·4 : (warp_m·64 + (c>>1)·16 + (c&1)·8 + g_id)·4; fp8_s0/fp8_s1 (k_is_fp8_blk): sc_all = (float*)scales; sb_stride = k_cols>>7; e_sb = e·(ne>>7)·sb_stride; up&&split: g_blk = (n_tile·64 + warp_n·16)>>7; u_blk = (inter + n_tile·64 + warp_n·16)>>7; fp8_s0 = sc_all + e_sb + g_blk·sb_stride; fp8_s1 = … + u_blk·sb_stride; иначе fp8_s0 = sc_all + e_sb + n_tile·sb_stride; fp8_s1 = fp8_s0; acc[k_mt][4][4] = 0; warp_active = warp_m·k_warp_m < n; rd_off = 0; wr_off = (k_stages−1)·k_stage_bytes; цикл ks < n_ks (`#pragma unroll 1`): k_stages == 3 → cp_async_wait<1>, иначе <0>; __syncthreads; ks + k_stages−1 < n_ks → load_stage(wr_off); wr_off = ring_step(wr_off, k_stage_bytes, k_stages); cp_async_commit; warp_active: rd_base = smem_base + rd_off; st_ptr = smem + rd_off; sfb = k_is_fp8_blk ? 0x7F7F7F7F : *(uint32*)(st_ptr + k_off_w_sc + w_sc_off); sfa0 = *(uint32*)(st_ptr + k_off_a_sc + a_sc_off0); sfa1 = k_mt == 4 ? *(uint32*)(st_ptr + k_off_a_sc + a_sc_off0 + 128) : 0; k_is_fp8_blk: ws0/ws1 = __ldg(fp8_s0/s1 + ks); mxfp8_fp8blk_mt<0..3>; иначе mxfp8_kstep<0..3, k_mt>; rd_off = ring_step(rd_off, k_stage_bytes, k_stages); cp_async_wait<0>; __syncthreads; store_wgemm_mx_epilogue<k_mode, k_tm, k_mt, k_softcap>(smem, acc, n, pb, n0, tid, warp_m, warp_n, lane, g); down → discard_down_tile_a_codes(smem, tiles, tile_idx, ntiles_n, a_codes, pb, n, k_cols, tid, k_nt).

### Лончер/публичное API
- **`launch_wgemm_mxfp8_fmt<k_f, k_mode>(split, tr, soft, grid, stream, g)`** — for_bools(sp_c, tr32_c, sf_c): k_tm = tr32 ? 32 : 128; launch_dyn_smem(wgemm_mxfp8_120a_kernel<k_f, k_mode, sp, k_tm, sf>, grid, k_smem_bytes, stream, g).
- **`run_wgemm_mxfp8<k_mode>(codes, scales, fmt, layout, exp_layout, a_codes, a_scales, tokens, work, out_bf16, policy, stream, tag)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; exp_layout == row_major; wgemm_mxfp8_120a_supported; указатели + (up ? pair_token : pair_dst); коды 16B / scale 4B / out 16B); tr; grid = plan_wgemm_grid<k_mode, false>(tokens, work, tr, tag); k_val = up ? hidden : inter; g = WgemmMxArgs{codes, scales, a_codes, a_scales, work, out, null, null, hidden, inter, k_val}; split = up && layout == split; soft = up && softcap_act; fmt == mxfp8 → launch_wgemm_mxfp8_fmt<mxfp8>; mxfp8_block32 → <mxfp8_block32>; иначе → <fp8_block>.
- **`wgemm_mxfp8_120a_supported(format, layout, is_up, policy, shape)`** — !policy.block_scaled_mma → false; is_up && (layout == nongated || act != swiglu) → false; format ∉ {mxfp8, mxfp8_block32, fp8_block} → false; is_up && (mxfp8_block32 || fp8_block) && layout != split → false; k = is_up ? hidden : inter; n = is_up ? 2·inter : hidden; k/n ≤ 0 || k % 128 != 0 || n % k_tn != 0 → false; fp8_block && (hidden % 128 || inter % 128) → false; return fast_smem_fits(policy, WgemmMxfp8Cfg<128>::k_smem_bytes).
- **`quantize_mxfp8(x_bf16, rows, cols, out_codes, out_scales, stream)`** — SEPPIA_CHECK(rows ≥ 0, cols > 0, cols % 32 == 0; rows == 0 → return; указатели; x/out_codes 16B); total = rows·(cols>>5); grid = ceil(total/256); quantize_mxfp8_bf16_kernel<<<grid, 256>>>; CUDA_CHECK.
- **`wgemm_gate_up_mxfp8_120a(expert, x_codes, x_scales, tokens, work, act_bf16, policy, stream)`** — run_wgemm_mxfp8<up>(expert.w13, w13_scale, w13_format, gate_up, w13_layout, x_codes, x_scales, tokens, work, act_bf16, policy, stream, "moe::wgemm_gate_up_mxfp8_120a: invalid arguments").
- **`wgemm_down_mxfp8_120a(expert, act_codes, act_scales, tokens, work, down_bf16, policy, stream)`** — run_wgemm_mxfp8<down>(expert.w2, w2_scale, w2_format, interleaved, w2_layout, …, "moe::wgemm_down_mxfp8_120a: invalid arguments").

## src/kernels/moe/wgemm_120a.cu (726 строк)

NVFP4 WGMМ для sm_120a (block-scaled MMA, k=128 и k=256 варианты). `seppia::kernels::moe`.

### Структуры
- **`WgemmNvfp4Args`** — `{codes, scales, factors, a_codes, a_scales, a_factors, w (RouteWork), out, hidden, inter, k}`.
- `swizzle_a128(row, chunk)` = row·128 + ((chunk ^ (row & 7)) << 4).
- **`WgemmNvfp4Cfg<k_tm>`** — k_bk = 128; k_stages = k_tm ≤ 32 ? 3 : 4; k_min_blocks = k_tm ≤ 32 ? 2 : 1; k_warp_m = k_tm/2; k_mt = k_warp_m/16; k_a_bytes = k_tm·64; k_w_bytes = k_tn·64; k_w_sc_bytes = k_tn·8; k_a_sc_bytes = k_tm·8; k_off_w = k_a_bytes; k_off_w_sc = k_off_w + k_w_bytes; k_off_a_sc = k_off_w_sc + k_w_sc_bytes; k_stage_bytes = k_off_a_sc + k_a_sc_bytes; k_smem_bytes = k_stages·k_stage_bytes; static_assert k_tm ∈ {32, 128}; k_stage_bytes % 256 == 0; k_smem_bytes ≤ 81920; k_tm·136·2 ≤ k_smem_bytes.
- **`WgemmNvfp4Cfg256`** — k_tm = 128; k_bk = 256; k_stages = 2; k_min_blocks = 1; k_warp_m = 64; k_a_bytes = 128·128; k_w_bytes = k_tn·128; k_w_sc_bytes = k_tn·16; k_a_sc_bytes = 128·16; k_off_w/k_off_w_sc/k_off_a_sc аналогично; k_stage_bytes = k_off_a_sc + k_a_sc_bytes; k_off_epi = k_stages·k_stage_bytes; k_epi_bytes = 128·72·2; k_smem_bytes = k_off_epi + k_epi_bytes; static_assert k_stage_bytes % 256 == 0; 64·136·2 ≤ k_epi_bytes; k_smem_bytes ≤ 98304.

### Epilogue
- **`store_wgemm_2x4_smem_epilogue<k_mode, k_tm, k_softcap>(smem, acc[k_mt][4][4], n, pb, n0, tid, warp_m, warp_n, lane, w_factor, g)`** — k_epi_stride = up ? 72 : 136; epi = (uint16_t*)smem; g_id = lane>>2; c = lane&3; m_base = warp_m·k_warp_m; n_base = warp_n·32; по mt/half: row = m_base + mt·16 + g_id + half·8; row ≥ n → skip; a_factor = pdl_load_gpu_relaxed_f32(a_factors + (up ? pair_token[pb+row] : pb+row)); row_scale = a_factor·w_factor; по nt < 4: cl = n_base + nt·8 + c·2; c0/c1 = acc[mt][nt][2half/2half+1]·row_scale; up → epi[row·stride + (cl>>1)] = bf16(swiglu_act<k_softcap>(c0, c1, swiglu_limit)); down → *(uint32*)(epi + row·stride + cl) = pack_bf16x2(c0, c1); flush_wgemm_smem_epilogue<k_mode>.
- **`store_wgemm_2x4_dedicated_epilogue<k_mode, k_softcap>(epi_smem, acc[4][4][4], n, pb, n0, tid, warp_m, warp_n, lane, w_factor, g)`** — up → store_wgemm_2x4_smem_epilogue<…, 128, …>; down: k_epi_stride = 136; по hp < 2, mt_loc < 2 (mt = hp·2 + mt_loc), half < 2: row = warp_m·64 + mt·16 + g_id + half·8; row ≥ n → skip; row_scale = a_factors[pb+row]·w_factor; s_row = warp_m·32 + mt_loc·16 + g_id + half·8; по nt: cl = n_base + nt·8 + c·2; *(uint32*)(epi + s_row·136 + cl) = pack_bf16x2(c0, c1); __syncthreads; по s_row = tid>>4..64 шаг 16: actual_row = s_row < 32 ? hp·32 + s_row : 64 + hp·32 + (s_row − 32); actual_row < n → dst = pair_dst[pb + actual_row]; v = uint4(epi + s_row·136 + c8); out[dst·hidden + n0 + c8] = v; hp == 0 → __syncthreads.

### MMA
- **`mma_nvfp4_row_x4<k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4×mma_m16n8k64_nvfp4<0, k_tid_a, 0, 0..3>.

### Ядро k=128
- **`wgemm_nvfp4_120a_kernel<k_mode, k_tm, k_softcap>(g)`** — `__launch_bounds__(k_nt, k_min_blocks)`; k_cols = g.k; n_ks = k_cols/128; ne = up ? 2·inter : hidden; ntiles_n = ne/k_tn; code_row_bytes = k_cols>>1; scale_row_bytes = k_cols>>4; total_blks = tiles_n·ntiles_n; total_blks ≤ 0 → return; SMEM (align 128); tid/lane/warp; warp_m = warp>>2; warp_n = warp&3; g_id/c; r_ld = tid>>2; ch_ld = tid&3; adst0 = wdst0 = swizzle_a64(r_ld, ch_ld); second_half_bytes = 64·code_row_bytes; a_off0 = swizzle_a64(warp_m·k_warp_m + (lane&15), lane>>4); mat = lane>>3; w_row_ld = warp_n·32 + (mat>>1)·8 + (lane&7); w_off0 = swizzle_a64(w_row_ld, mat&1); w_sc_off = (warp_n·32 + c·8 + g_id)·8; a_sc_off0 = k_tm == 32 ? (warp_m·16 + (c&1)·8 + g_id)·8 : (warp_m·64 + (c>>1)·16 + (c&1)·8 + g_id)·8; blk_stride = gridDim.x; цикл blk = blockIdx.x..total_blks шаг blk_stride: tile_idx = blk/ntiles_n; tile = tiles[tile_idx]; e/pb/n; n ≤ 0 → continue; n0 = (blk % ntiles_n)·k_tn; code_tile = codes + (e·ne + n0)·code_row_bytes; scale_tile = scales + (e·ne + n0)·scale_row_bytes; wsrc = code_tile + r_ld·code_row_bytes + ch_ld·16; k_a_iters = k_tm ≤ 64 ? 1 : k_tm/64; asrc[i]/asz_mask (r = r_ld + 64i; r < k_tm: rr = r < n ? r : 0; arow = up ? a_codes + pair_token[pb+rr]·code_row_bytes : a_codes + (pb+rr)·code_row_bytes; asrc[i] = arow + ch_ld·16; r < n → asz_mask |= 1<<i; иначе nullptr); ssrc: tid < k_tn → scale_tile + tid·scale_row_bytes; tid < k_tn + k_tm → a_scales + (up ? pair_token[pb+rr] : pb+rr)·scale_row_bytes; a_ssz = r < n ? 8 : 0; **load_stage(stage_off)**: cp_async16_256b(base + k_off_w + wdst0, wsrc); cp_async16_256b(base + k_off_w + wdst0 + 4096, wsrc + second_half_bytes); wsrc += 64; k_tm == 32: tid < 128 → cp_async16(base + adst0, asrc[0], (asz_mask&1) ? 16 : 0); asrc[0] += 64; иначе по i < k_a_iters: cp_async16(base + adst0 + i·4096, asrc[i], mask ? 16 : 0); asrc[i] += 64; tid < k_tn: cp_async8_z(base + k_off_w_sc + tid·8, ssrc, 8); ssrc += 8; tid ∈ [k_tn, k_tn+k_tm): cp_async8_z(base + k_off_a_sc + (tid−k_tn)·8, ssrc, a_ssz); ssrc += 8; пребуферизация s < k_stages−1 (s < n_ks → load_stage); cp_async_commit; acc[k_mt][4][4] = 0; warp_active = warp_m·k_warp_m < n; rd_off = 0; wr_off = (k_stages−1)·k_stage_bytes; цикл ks < n_ks (`#pragma unroll 1`): cp_async_wait<k_stages−2>; __syncthreads; ks + k_stages−1 < n_ks → load_stage(wr_off); wr_off = ring_step; cp_async_commit; warp_active: по kk < 2: k_xor = kk<<5; w_k = rd_base + k_off_w + (w_off0 ^ k_xor); a_k = rd_base + (a_off0 ^ k_xor); sfb_k = *(uint32*)(rd_ptr + k_off_w_sc + w_sc_off + kk·4); sfa0_k = *(uint32*)(rd_ptr + k_off_a_sc + a_sc_off0 + kk·4); b0/b1 = ldmatrix_x4(w_k / w_k + 1024); a0 = ldmatrix_x4(a_k); k_mt == 1: mma_nvfp4_row_x4<0>(acc[0], a0, b0, b1, sfa0_k, sfb_k); k_mt == 4: sfa1_k = *(uint32*)(… + 256 + kk·4); a1 = ldmatrix(a_k + 1024); mma<0>(acc[0], a0, …, sfa0); a0 = ldmatrix(a_k + 2048); mma<1>(acc[1], a1, …, sfa0); a1 = ldmatrix(a_k + 3072); mma<0>(acc[2], a0, …, sfa1); mma<1>(acc[3], a1, …, sfa1); rd_off = ring_step; cp_async_wait<0>; __syncthreads; ep_tile = tiles[blk/ntiles_n]; ep_n0 = (blk % ntiles_n)·k_tn; w_factor = __ldg(factors + ep_tile.expert); store_wgemm_2x4_smem_epilogue(smem, acc, ep_tile.pairs, ep_tile.pair_begin, ep_n0, tid, warp_m, warp_n, lane, w_factor, g); blk + blk_stride < total_blks → __syncthreads.

### Ядро k=256 (persistent)
- **`wgemm_nvfp4_k256_120a_kernel<k_mode, k_softcap>(g)`** — `__launch_bounds__(k_nt, 1)`; C = WgemmNvfp4Cfg256; n_ks = k_cols/256; code_row_bytes = k_cols>>1; scale_row_bytes = k_cols>>4; total_tiles = tiles_n·ntiles_n; cur_blk = blockIdx.x ≥ total_tiles → return; r_ld = tid>>3; ch_ld = tid&7; dst0 = swizzle_a128(r_ld, ch_ld); row32_bytes = 32·code_row_bytes; a_off0 = swizzle_a128(warp_m·64 + (lane&15), lane>>4); mat = lane>>3; w_row_ld = warp_n·32 + (mat>>1)·8 + (lane&7); w_off0 = swizzle_a128(w_row_ld, mat&1); w_sc_off = (warp_n·32 + c·8 + g_id)·16; a_sc_off0 = (warp_m·64 + (c>>1)·16 + (c&1)·8 + g_id)·16; **TaskState** — `{wsrc, asrc[4], ssrc, asz_mask, a_ssz, n, pb, n0, w_factor}`; **init_task(blk, ts)**: tile = tiles[blk/ntiles_n]; e; ts.pb/pairs/n0 = (blk % ntiles_n)·k_tn; ts.w_factor = __ldg(factors + e); code_tile/scale_tile; ts.wsrc = code_tile + r_ld·code_row_bytes + ch_ld·16; по i < 4: r = r_ld + 32i; r < n → ts.asrc[i] = arow + ch_ld·16 (up: pair_token[pb+r]); asz_mask |= 1<<i; иначе ts.asrc[i] = a_codes; tid < k_tn → ts.ssrc = scale_tile + tid·scale_row_bytes; a_ssz = 16; иначе r = tid − k_tn; r < n → ts.ssrc = a_scales + (up ? pair_token[pb+r] : pb+r)·scale_row_bytes; a_ssz = 16; иначе a_scales/0; **load_stage(ts, stage_off)**: по i < 4: cp_async16_256b(base + k_off_w + dst0 + i·4096, ts.wsrc + i·row32_bytes); ts.wsrc += 128; по i < 4: cp_async16(base + dst0 + i·4096, ts.asrc[i], mask ? 16 : 0); ts.asrc[i] += 128; tid < k_tn → cp_async16_256b(base + k_off_w_sc + tid·16, ts.ssrc); иначе cp_async16(base + k_off_a_sc + (tid−k_tn)·16, ts.ssrc, ts.a_ssz); ts.ssrc += 16; cp_async_commit; init_task(cur_blk, ts); cur_stage = 0; load_stage(ts, 0); цикл for(;;): next_blk = cur_blk + gridDim.x; has_next_blk = next_blk < total_tiles; ep_n/ep_pb/ep_n0/ep_wf; warp_active = warp_m·64 < ep_n; acc[4][4][4] = 0; по ks < n_ks (`#pragma unroll 1`): cp_async_wait<0>; __syncthreads; nxt_stage = cur_stage ^ 1; nxt_off = nxt_stage·k_stage_bytes; ks + 1 < n_ks → load_stage(ts, nxt_off); иначе has_next_blk → init_task(next_blk, ts) + load_stage(ts, nxt_off); warp_active: по kk < 4: k_xor = kk<<5; w_k/a_k; sfb_k/sfa0_k/sfa1_k (sfa1_k = +512 + kk·4); b0/b1 = ldmatrix(w_k / +2048); a0/a1 = ldmatrix(a_k / +2048); mma<0>(acc[0], a0, …sfa0); a0 = ldmatrix(a_k + 4096); mma<1>(acc[1], a1, …sfa0); a1 = ldmatrix(a_k + 6144); mma<0>(acc[2], a0, …sfa1); mma<1>(acc[3], a1, …sfa1); cur_stage = nxt_stage; ep_n > 0 → store_wgemm_2x4_dedicated_epilogue(smem + k_off_epi, acc, ep_n, ep_pb, ep_n0, tid, warp_m, warp_n, lane, ep_wf, g); !has_next_blk → break; cur_blk = next_blk.

### Лончер/API
- **`launch_wgemm_nvfp4_tile<k_mode, k_softcap>(tr, max_grid, policy, stream, g)`** — sms = policy.sms; use_k256 = tr == 128 && k % 256 == 0 && scales/a_scales 16B && fast_smem_fits(policy, Cfg256::k_smem_bytes); use_k256 → cap = sms > 0 ? sms·1 : max_grid; grid = min(max_grid, cap); launch_dyn_smem(wgemm_nvfp4_k256_120a_kernel, grid, k_smem_bytes, stream, g); tr == 32 → wgemm_nvfp4_120a_kernel<mode, 32, softcap>, cap = sms > 0 ? sms·2 : max_grid; иначе <mode, 128, softcap>, cap = sms·1.
- **`run_wgemm_nvfp4<k_mode>(codes, scales, factors, fmt, layout, exp_layout, a_codes, a_scales, a_factors, tokens, work, out_bf16, policy, stream, tag)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; row_major; wgemm_nvfp4_supported; указатели; codes/a_codes/out 16B; scales/a_scales 8B); tr; grid = plan_wgemm_grid; k_val = up ? hidden : inter; g = WgemmNvfp4Args{…}; up → softcap_act ? launch_wgemm_nvfp4_tile<mode, true> : <mode, false>; down → <mode, false>.
- **`wgemm_nvfp4_supported(format, layout, is_up, policy, shape)`** — !block_scaled_mma → false; format != nvfp4 → false; is_up && (layout != interleaved || act != swiglu) → false; k = is_up ? hidden : inter; n = is_up ? 2·inter : hidden; k/n ≤ 0 || k % 128 || n % k_tn → false; return fast_smem_fits(policy, WgemmNvfp4Cfg<128>::k_smem_bytes).
- **`quantize_nvfp4(x_bf16, rows, cols, out_codes, out_scales, out_factors, stream)`** — nvfp4::launch_quantize_bf16(…, "moe::quantize_nvfp4: invalid arguments").
- **`wgemm_gate_up_nvfp4(expert, x_codes, x_scales, x_factors, tokens, work, act_bf16, policy, stream)`** — run_wgemm_nvfp4<up>(expert.w13, w13_scale, w13_factor, w13_format, gate_up, w13_layout, x_codes, x_scales, x_factors, tokens, work, act_bf16, policy, stream, "moe::wgemm_gate_up_nvfp4: invalid arguments").
- **`wgemm_down_nvfp4(expert, act_codes, act_scales, act_factors, tokens, work, down_bf16, policy, stream)`** — run_wgemm_nvfp4<down>(expert.w2, w2_scale, w2_factor, w2_format, interleaved, w2_layout, …, "moe::wgemm_down_nvfp4: invalid arguments").

## src/kernels/moe/wgemm_int8.cu (714 строк)

WGMМ int8-активации × nvfp4/mxfp8-веса (s8 MMA с LUT-декодированием). `seppia::kernels::moe`.

### Константы/хелперы
- `k_e2m1_int_scale = 20.0f`.
- **`pack_8bit_x8<k_is_fp8>(f[8], inv_s)`** — fp8: uint2(f32x4_to_e4m3x4(f[0..3]·inv), f32x4_to_e4m3x4(f[4..7]·inv)); иначе uint2(f32x4_to_i8x4(f[0..3], inv), f32x4_to_i8x4(f[4..7], inv)).
- **`quantize_8bit_row_kernel<k_is_fp8, k_cols, k_lanes>(x, rows, out, scales)`** — `__launch_bounds__(256)`; static_assert k_cols % (8·k_lanes) == 0; k_u4 = k_cols/(8·k_lanes); k_qmax = fp8 ? 448 : 127; lane = tid & (k_lanes−1); row = blockIdx.x·(256/k_lanes) + tid/k_lanes; row ≥ rows → return; xr = (uint4*)(x + row·k_cols); buf[k_u4]; vmax = bf16x2(0); по i < k_u4: v = pdl_load_gpu_relaxed_u4(xr + i·k_lanes + lane); buf[i] = v; vmax = hmax2(vmax, habs2(v.x/y/z/w)); fm = bfloat1622float2(vmax); amax = fmax; mask = lane_group_mask<k_lanes>(); shfl_xor-максимум (off = k_lanes/2..1); valid = valid_quant_amax(amax); quant_scale_pair(amax, k_qmax, scale, inv_s); lane == 0 → scales[row] = scale; qr = (uint2*)(out + row·k_cols); по i: !valid → qr[i·k_lanes + lane] = (0,0); иначе f[8] = unpack_bf16x8(buf[i]); qr = pack_8bit_x8<k_is_fp8>(f, inv_s).
- **`quantize_8bit_generic_kernel<k_is_fp8>(x, rows, cols, out, scales)`** — `__launch_bounds__(256)`; lane = tid&31; row = (blockIdx.x·256 + tid)>>5; row ≥ rows → return; cols8 = cols>>3; amax = 0; по i = lane..cols8 шаг 32: f[8] = unpack_bf16x8(pdl_load_gpu_relaxed_u4(xr + i)); amax = max |f[j]|; amax = warp_reduce_max; valid/quant_scale_pair; lane == 0 → scales[row]; по i = lane..cols8 шаг 32: !valid → (0,0); иначе pack_8bit_x8.
- `k_e4m3_to_s8_q4[256]` — LUT e4m3-байта → s8 (0x00..0x70 / 0x80..0xF8, центр 0x80 → 0).
- `e4m3x4_to_s8x4_lut(u)` — b0..b3 = __ldg(LUT по байтам u); b0 | b1<<8 | b2<<16 | b3<<24.
- `int8_smem_bytes(fmt, k, tm)` — tm ≤ 32: a_stages = fmt == nvfp4 ? 3 : 2; w_stages = 3; sc_bytes = nvfp4 ? 0 : k_tn·(k/32); return a_stages·tm·128 + w_stages·k_tn·80 + sc_bytes; иначе a_stages = nvfp4 ? 3 : 2; w_stages = nvfp4 ? 3 : 2; w_stride = nvfp4 ? 48 : 80; return a_stages·tm·64 + w_stages·k_tn·w_stride.
- **`WgemmInt8Cfg<k_fmt, k_k, k_tm>`** — k_bk = k_tm ≤ 32 ? 128 : 64; k_kch = k_bk/16; k_mt_max = k_tm/16; k_as = nvfp4 ? 3 : 2; k_ws = (nvfp4 || k_tm ≤ 32) ? 3 : 2; k_code_row_bytes = nvfp4 ? k_k/2 : k_k; k_scale_row_bytes = nvfp4 ? k_k/16 : k_k/32; k_wcode_bytes = (k_tm ≤ 32 || mxfp8) ? 64 : 32; k_wstride_bytes = (k_tm > 32 && nvfp4) ? 48 : 80; k_a_bytes = k_tm·k_bk; k_w_bytes = k_tn·k_wstride; k_sc_bytes = (k_tm ≤ 32 && mxfp8) ? k_tn·k_scale_row_bytes : 0; k_off_w = k_as·k_a_bytes; k_off_sc = k_off_w + k_ws·k_w_bytes; k_smem_bytes = k_off_sc + k_sc_bytes; k_min_blocks = 2; static_assert (k_k == 0 || (k_k % 128 == 0 && k_scale_row_bytes % 4 == 0)) && k_smem_bytes ≤ 49152.

### Ядро
- **`wgemm_int8_kernel<kH, kI, k_fmt, k_mode, k_k, k_tm, k_softcap, k_split, k_nongated>(g (Wgemm8BitArgs<int8_t>))`** — `__launch_bounds__(k_nt, 2)`; static_assert !(split && nongated); nongated → up; hidden/inter/k_cols из kH/kI/k_k или g; n_ks = k_cols/k_bk; ne = up ? (nongated ? inter : 2·inter) : hidden; ntiles_n = ne/k_tn; code_row_bytes = k_k > 0 ? C::k_code_row_bytes : (nvfp4 ? k_cols/2 : k_cols); scale_row_bytes аналогично; sc_bytes = (k_tm ≤ 32 && mxfp8) ? k_tn·scale_row_bytes : 0; SMEM: a_smem = smem; w_smem = smem + k_off_w; sc_smem = smem + k_off_sc; tid/lane/warp; c = lane&3; blk = blockIdx.x; tile_idx = blk/ntiles_n; tile_idx ≥ tiles_n → return; tile = tiles[tile_idx]; e/pb/n; n_tile = blk % ntiles_n; n0 = n_tile·k_tn; w_n0 = (up && split) ? n_tile·64 : n0; exp_row0 = e·ne; code_tile = codes + (exp_row0 + w_n0)·code_row_bytes; second_half_bytes = (up && split) ? inter·code_row_bytes : 64·code_row_bytes; second_half_scale_rows = (up && split) ? inter : 64; k_tm ≤ 32 && mxfp8: загрузка scale в SMEM (id = tid..sc_bytes/4 шаг k_nt: row = (id·4)/scale_row_bytes; col = (id·4) % scale_row_bytes; g_row = exp_row0 + w_n0 + (row < 64 ? row : row − 64 + second_half_scale_rows); cp_async4(sc_smem + id·4, scales + (g_row >> sc_shift)·scale_row_bytes + col), sc_shift = g.sc_row_shift); a_smem_addr = smem_addr(a_smem); adst0 = k_bk == 64 ? swizzle_a64(tid>>2, tid&3) : 2·swizzle_chunk<k_kch>(tid>>3, tid&7); a_off0 = k_bk == 64 ? swizzle_a64(lane&15, lane>>4) : 2·swizzle_chunk<k_kch>(lane&15, lane>>4); k_cpr = k_wcode_bytes/16; w_r = tid/k_cpr; wsrc = code_tile + (w_r < 64 ? w_r·code_row_bytes : (w_r−64)·code_row_bytes + second_half_bytes) + (tid % k_cpr)·16; wdst0 = w_r·k_wstride_bytes + (tid % k_cpr)·16; s_row = exp_row0 + w_n0 + (tid < 64 ? tid : tid − 64 + second_half_scale_rows); ssrc = nvfp4 ? scales + s_row·scale_row_bytes : null; k_a_iters = k_bk == 64 ? k_tm/64 : k_tm/32; k_a_rstep = k_bk == 64 ? 64 : 32; asrc[i]/asz_mask (r = (k_bk == 64 ? tid>>2 : tid>>3) + k_a_rstep·i; rr = r < n ? r : 0; arow = up ? a + pair_token[pb+rr]·k_cols : a + (pb+rr)·k_cols; asrc[i] = arow + (k_bk == 64 ? tid&3 : tid&7)·16; r < n → mask); **load_a(stage)**: по i: cp_async16(a_smem_addr + stage + adst0 + i·k_a_rstep·k_bk, asrc[i], mask ? 16 : 0); asrc[i] += k_bk; **load_w(w_slot)**: ws = w_smem + w_slot; cp_async16(ws + wdst0, wsrc); k_cpr == 4: cp_async16(ws + wdst0 + 64·k_wstride_bytes, wsrc + second_half_bytes); wsrc += k_wcode_bytes; nvfp4: tid < k_tn: k_tm ≤ 32 → cp_async8(ws + tid·k_wstride + k_wcode_bytes, ssrc); ssrc += 8; иначе cp_async4(…); ssrc += 4; load_w(0); load_a(0); cp_async_commit; nvfp4: n_ks > 1 → load_w(k_w_bytes) + load_a(k_a_bytes) + commit; иначе k_tm ≤ 32: load_w(k_w_bytes) + commit; mact = min((n+15)/16, k_mt_max); acc[k_mt_max][2][4] = 0; lut_m0..m3 = (c&1) ? {2,3,4,6} : {0,0.5,1,1.5}; base_lane = lane & ~3; a_rd = 0; w_rd = 0; a_wr = (k_as−1)·k_a_bytes; w_wr = (k_ws−1)·k_w_bytes;
  - **run_nvfp4_64(a_stage, ws, half)**: my_nt = c>>1; my_row = (up&&split) ? my_nt·64 + warp·8 + (lane>>2) : warp·16 + my_nt·8 + (lane>>2); my_sc = *(uint32*)(ws + my_row·k_wstride + k_wcode_bytes + half·4); smax_b = max_u8x4(my_sc); smax_f = e4m3_pos_to_f32(smax_b); my_inv = smax_f > 0 ? 20·frcp_rn(smax_f) : 0; row_inv[2] = shfl(my_inv, base_lane|0/2); sc_w[2] = shfl(my_sc, base_lane|0/2); sm[2] = float2(shfl(smax_f, (2c)·4+0/2), shfl(smax_f, (2c+1)·4+0/2)); по lkk < 2: kk = half·2 + lkk; по nt < 2: shift = lkk·16 + ((c&2) ? 8 : 0); sb_cur = (sc_w[nt] >> shift) & 0xFF; r = e4m3_pos_to_f32(sb_cur)·row_inv[nt]; lut = e2m1_lut_u8x4(lut_m0..m3, r); l0_lo/l0_hi = shfl(lut, base_lane|0/1); l1_lo/l1_hi = (base_lane|2/3); row = (up&&split) ? nt·64 + warp·8 + (lane>>2) : warp·16 + nt·8 + (lane>>2); u0 = uint16 @ ws + row·k_wstride + kk·16 + c·2; u1 = (+8); b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi); b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi); a_kk0/a_kk1 = a_stage + (a_off0 ^ ((half·2/2+1) << 5)); af0 = ldmatrix_x4(a_kk0); по mt < k_mt_max && mt < mact: af1 = ldmatrix_x4(a_kk1 + mt·16·k_bk); t0/t1 = mma_m16n8k32_s8_bias(af0, b0[0][0]/b0[0][1], b1[0][0]/b1[0][1]); mt+1 < mact → af0 = ldmatrix(a_kk0 + (mt+1)·16·k_bk); t0/t1 = mma_m16n8k32_s8(t0/t1, af1, b0[1][0]/b0[1][1], b1[1][0]/b1[1][1]); f0/f1 = unbias_s32x4; accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y); asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0])).
  - **run_mxfp8_kk(a_kk, b0[2], b1[2], sm[2])**: a0/a1 = ldmatrix_x4(a_kk); по mt < mact: ac/an = (mt&1) ? a1 : a0 / (mt&1) ? a0 : a1; mt+1 < mact → ldmatrix(an, a_kk + (mt+1)·16·k_bk); t0/t1 = mma_m16n8k32_s8_bias(ac, b0[0]/b0[1], b1[0]/b1[1]); f0/f1 = unbias; accum_scaled_mma(acc[mt], …); asm barrier.
  - **run_mxfp8_64(a_stage, ws, kk_base, sc_base)** (`#pragma unroll 1` по lkk < 2): по nt < 2: row = (up&&split) ? nt·64 + warp·8 + (lane>>2) : warp·16 + nt·8 + (lane>>2); r0 = uint32 @ ws + row·k_wstride + lkk·32 + c·4; r1 = (+16); b0[nt] = e4m3x4_to_s8x4_lut(r0); b1[nt] = (r1); col0 = (up&&split) ? nt·64 + warp·8 + c·2 : warp·16 + nt·8 + c·2; sc_col = sc_base + lkk; k_tm ≤ 32: sm[nt] = float2(e8m0_to_f32(sc_smem[col0·scale_row_bytes + sc_col]), e8m0_to_f32(sc_smem[(col0+1)·scale_row_bytes + sc_col])); иначе g_row0 = exp_row0 + w_n0 + (col0 < 64 ? col0 : col0 − 64 + second_half_scale_rows); sm[nt] = float2(e8m0_to_f32(__ldg(scales + (g_row0 >> sc_shift)·scale_row_bytes + sc_col)), e8m0_to_f32(__ldg(scales + ((g_row0+1) >> sc_shift)·scale_row_bytes + sc_col))); a_kk = a_stage + (a_off0 ^ ((kk_base + lkk) << 5)); run_mxfp8_kk(a_kk, b0, b1, sm).
  - цикл ks < n_ks (`#pragma unroll 1`): **nvfp4**: cp_async_wait<1>; __syncthreads; ks + 2 < n_ks → load_a(a_wr) + load_w(w_wr) + ring_step a_wr/w_wr; cp_async_commit; a_stage = a_smem_addr + a_rd; ws = w_smem + w_rd; run_nvfp4_64(a_stage, ws, 0); k_bk == 128 → run_nvfp4_64(…, 1); a_rd/w_rd = ring_step; **k_tm ≤ 32 (mxfp8)**: a_stage = a_smem_addr + a_rd; cp_async_wait<1>; __syncthreads; ks + 1 < n_ks → load_a(a_wr) + load_w(w_wr); a_wr ^= k_a_bytes; w_wr = ring_step; cp_async_commit; run_mxfp8_64(a_stage, w_smem + w_rd, 0, ks·4); w_rd = ring_step; cp_async_wait<1>; __syncthreads; ks + 1 < n_ks → load_w(w_wr) + ring_step; cp_async_commit; run_mxfp8_64(a_stage, w_smem + w_rd, 2, ks·4 + 2); w_rd = ring_step; a_rd ^= k_a_bytes; **иначе (k_tm == 128)**: cp_async_wait<0>; __syncthreads; ks + 1 < n_ks → load_a/load_w; a_wr ^= k_a_bytes; w_wr ^= k_w_bytes; cp_async_commit; run_mxfp8_64(a_smem_addr + a_rd, w_smem + w_rd, 0, ks·2); a_rd ^= k_a_bytes; w_rd ^= k_w_bytes; cp_async_wait<0>; factor = nvfp4 ? __ldg(factors + e)·(1/20) : expert_factor(factors, e)·4; store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap, k_split, k_nongated>(acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter).

### Host
- **`run_wgemm_int8<kH, kI, k_mode, k_softcap, k_split, k_nongated>(codes, scales, factors, fmt, layout, a_i8, a_scales, tokens, work, out_bf16, policy, stream, tag)`** — k_k = up ? kH : kI; k_val = k_k > 0 ? k_k : (up ? hidden : inter); SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; wgemm_int8_supported; nvfp4 → factors != null); tr; grid = validate_wgemm_8bit_grid<k_mode, k_nongated>(codes, scales, a_i8, a_scales, out_bf16, tokens, work, tr, tag); g = Wgemm8BitArgs<int8_t>{codes, scales, factors, a_i8, a_scales, work, out, hidden, inter, k_val, mxfp8_block32 ? 5 : 0}; dispatch_bool(fmt == nvfp4) × dispatch_bool(tr == 32): k_f = nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8; k_tm = tr32 ? 32 : 128; smem = k_k > 0 ? WgemmInt8Cfg<k_f, k_k, k_tm>::k_smem_bytes : int8_smem_bytes(k_f, k_val, k_tm); launch_dyn_smem(wgemm_int8_kernel<…>, grid, smem, stream, g).
- **`launch_quantize_8bit<k_is_fp8>(x_bf16, rows, cols, out_8bit, out_scales, stream, shape_tag, null_tag)`** — SEPPIA_CHECK(rows ≥ 0, cols > 0, cols % 16 == 0; rows == 0 → return; указатели); cols == 2304 → quantize_8bit_row_kernel<is_fp8, 2304, 32><<<(rows+7)/8, 256>>>; 2048 → <…, 2048, 32>; 1152 → <…, 1152, 16><<<(rows+15)/16, 256>>>; 512 → <…, 512, 16>; иначе quantize_8bit_generic_kernel<is_fp8><<<(rows+7)/8, 256>>>; CUDA_CHECK.
- `detail::launch_quantize_8bit(is_fp8, …)` — диспетчер на <true>/<false>.
- **`wgemm_int8_supported(format, layout, is_up, policy, shape)`** — policy.cc < 80 → false; is_up && !is_supported_moe_act_layout(layout, act) → false; format ∉ {nvfp4, mxfp8, mxfp8_block32} → false; mxfp8_block32 && is_up && layout == interleaved → false; k = is_up ? hidden : inter; n = is_up ? w13_rows(layout, inter) : hidden; k/n ≤ 0 || k % 128 || n % k_tn → false; fmt = nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8; need_smem = max(int8_smem_bytes(fmt, k, 32), int8_smem_bytes(fmt, k, 128)); return need_smem ≤ 49152 && fast_smem_fits(policy, need_smem).
- **`quantize_int8(x_bf16, rows, cols, out_i8, out_scales, stream)`** — detail::launch_quantize_8bit(false, …, "moe::quantize_int8: invalid shape", "moe::quantize_int8: null pointer").
- **`wgemm_gate_up_int8(expert, x_i8, x_scales, tokens, work, act_bf16, policy, stream)`** — SEPPIA_CHECK(w13_layout == row_major); nongated → run_wgemm_int8<0, 0, up, false, false, true>; split → dispatch_bool(softcap_act) → run_wgemm_int8<0, 0, up, soft, true, false>; иначе dispatch_wgemm_shape<up> → run_wgemm_int8<h, i, up, soft> (теги "moe::wgemm_gate_up_int8: invalid arguments").
- **`wgemm_down_int8(expert, act_i8, act_scales, tokens, work, down_bf16, policy, stream)`** — SEPPIA_CHECK(w2_layout == row_major); dispatch_wgemm_shape<down> → run_wgemm_int8<h, i, down, soft>(expert.w2, w2_scale, w2_factor, w2_format, interleaved, act_i8, act_scales, …, "moe::wgemm_down_int8: invalid arguments").

## src/kernels/moe/wgemm_fp8.cu (739 строк)

WGMМ fp8-активации × fp8_block/nvfp4/mxfp8-веса (E4M3 MMA + блочные масштабы). `seppia::kernels::moe`.

### Константы/хелперы
- `k_nvfp4_fp8_lut_lo = 0x6C686000`; `k_nvfp4_fp8_lut_hi = 0x7C787470` (статические LUT e4m3-значений {0, 0.5, 1, 1.5} / {2, 3, 4, 6} в байтах e4m3: 0x00, 0x30 (0.5), 0x38 (1), 0x3C (1.5) / 0x40 (2), 0x44 (3), 0x48 (4), 0x4C (6)).
- `fp8_block_smem_bytes(is_up, tm)` — k_stages = 3; bk = (is_up && tm == 128) ? 128 : 64; return 3·(tm·bk + k_tn·bk).
- `fp8_smem_bytes(fmt, k, tm, is_up = true)` — fp8_block → fp8_block_smem_bytes; иначе a_stages = 3; w_stages = mxfp8 ? 4 : 3; a_bytes = 3·tm·128; w_bytes = w_stages·k_tn·80; sc_bytes = mxfp8 ? k_tn·(k/32) : 0; сумма.
- **`WgemmFp8BlockCfg<k_mode, k_tm>`** — k_wide_k = (up && k_tm == 128); k_bk = k_wide_k ? 128 : 64; k_stages = 3; k_min_blocks = k_wide_k ? 1 : 2; k_a_bytes = k_tm·k_bk; k_w_bytes = k_tn·k_bk; k_off_w = 3·k_a_bytes; k_smem_bytes = k_off_w + 3·k_w_bytes; static_assert k_tm ∈ {32, 128}; k_smem_bytes ≤ 101376; static_assert'ы совпадения с fp8_block_smem_bytes для всех 4 комбинаций.

### Ядро fp8_block
- **`wgemm_fp8_block_kernel<kH, kI, k_mode, k_k, k_tm, k_softcap, k_nongated>(g (Wgemm8BitArgs<uint8_t>))`** — `__launch_bounds__(k_nt, k_min_blocks)`; static_assert !nongated || up; k_split = up && !nongated; k_mt_max = k_tm/16; hidden/inter/k_cols; n_ks = k_cols/k_bk; n_sblks = k_cols>>7; ne = up ? (nongated ? inter : 2·inter) : hidden; ntiles_n = ne/k_tn; a_smem = smem; w_smem = smem + k_off_w; tid/lane/warp/c; blk = blockIdx.x; tile_idx = blk/ntiles_n; tile_idx ≥ tiles_n → return; tile = tiles[tile_idx]; e; n_tile = blk % ntiles_n; n0 = n_tile·k_tn; code_tile = codes + (e·ne + (split ? n_tile·64 : n0))·k_cols; second_half_bytes = split ? inter·k_cols : 64·k_cols; sf = (float*)scales; split: inter_blks = inter>>7; blk_scale_g = sf + (e·2·inter_blks + (n_tile>>1))·n_sblks; blk_scale_u = blk_scale_g + inter_blks·n_sblks; иначе row_blks = ne>>7; blk_scale_g = sf + (e·row_blks + n_tile)·n_sblks; blk_scale_u = blk_scale_g; k_t_per_row = k_bk/16; k_rows_per_pass = k_nt/k_t_per_row; r_ld_g = tid/k_t_per_row; ch_ld_g = tid & (k_t_per_row−1); adst0 = wdst0 = k_wide_k ? 2·swizzle_chunk<8>(r_ld_g, ch_ld_g) : swizzle_a64(r_ld_g, ch_ld_g); a_off0 = k_wide_k ? 2·swizzle_chunk<8>(lane&15, lane>>4) : swizzle_a64(lane&15, lane>>4); mat = lane>>3; w_row_ld = split ? (mat>>1)·64 + warp·8 + (lane&7) : warp·16 + (mat>>1)·8 + (lane&7); w_off0 = k_wide_k ? 2·swizzle_chunk<8>(w_row_ld, mat&1) : swizzle_a64(w_row_ld, mat&1); pb/n; mact = min((n+15)/16, k_mt_max); k_a_iters = ceil(k_tm/k_rows_per_pass); asrc[i]/asz_mask (r = r_ld_g + k_rows_per_pass·i; r < k_tm: rr = r < n ? r : 0; arow = up ? a + pair_token[pb+rr]·k_cols : a + (pb+rr)·k_cols; asrc[i] = arow + ch_ld_g·16; r < n → mask); wsrc = code_tile + r_ld_g·k_cols + ch_ld_g·16; **load_stage(a_slot, w_slot)**: k_wide_k: cp_async16_256b(w_smem + w_slot + wdst0 + {0, 4096, 8192, 12288}, wsrc + {0, 32·k_cols, second_half_bytes, second_half + 32·k_cols}); иначе 2×cp_async16_256b(+0/+4096, wsrc/wsrc+second_half); wsrc += k_bk; по i < k_a_iters: k_tm ≥ k_rows_per_pass: cp_async16(a_slot + adst0 + i·4096, asrc[i], mask ? 16 : 0); asrc[i] += k_bk; иначе tid < k_tm·k_t_per_row: cp_async16(a_slot + adst0, asrc[0], mask ? 16 : 0); asrc[0] += k_bk; load_stage(0, 0); commit; n_ks > 1 → load_stage(k_a_bytes, k_w_bytes); commit; acc[k_mt_max][2][4] = 0; a_rd = 0; w_rd = 0; a_wr = 2·k_a_bytes; w_wr = 2·k_w_bytes; цикл ks < n_ks (`#pragma unroll 1`): cp_async_wait<1>; __syncthreads; ks + 2 < n_ks → load_stage(a_wr, w_wr) + ring_step a_wr/w_wr (k_stages); commit; sblk = k_wide_k ? ks : ks>>1; sg = __ldg(blk_scale_g + sblk); su = split ? __ldg(blk_scale_u + sblk) : sg; **k_wide_k**: по half_k < 2: w_k0/w_k1 = w_stage + (w_off0 ^ ((half_k·2/+1) << 5)); b0/b1 = ldmatrix_x4(w_k0/w_k1); a_k0/a_k1 = a_stage + (a_off0 ^ …); a0 = ldmatrix(a_k0); по mt < mact: a1 = ldmatrix(a_k1 + mt·2048); t0/t1 = mma_m16n8k32_e4m3_z(a0, b0[0/1], b0[2/3]); mt+1 < mact → a0 = ldmatrix(a_k0 + (mt+1)·2048); t0/t1 = mma_m16n8k32_e4m3_acc(a1, b1[0/1], b1[2/3]); accum_scaled_mma(acc[mt], t0, t1, sg, sg, su, su); asm barrier; **иначе**: w_base = w_smem_addr + w_rd + w_off0; b0/b1 = ldmatrix(w_base / ^32); a_k0/a_k1 = a_smem_addr + a_rd + a_off0 / ^32; по mt < mact: a0/a1 = ldmatrix(a_k0/a_k1 + mt·1024); t0/t1 = e4m3_z(a0, b0[0/1], b0[2/3]); t0/t1 = e4m3_acc(a1, b1[0/1], b1[2/3]); accum_scaled_mma(acc[mt], t0, t1, sg, sg, su, su); asm barrier; a_rd/w_rd = ring_step; cp_async_wait<0>; __syncthreads; store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, true, k_nongated, true>(smem, acc, mact, n, pb, n0, tid, warp, lane, c, hidden, inter, g.a_scales, g.w, g.out, expert_factor(g.factors, e)).

### Конфигурация nvfp4/mxfp8
- **`WgemmFp8Cfg<k_fmt, k_k, k_tm>`** — k_bk = 128; k_kch = 8; k_as = 3; k_ws = mxfp8 ? 4 : 3; k_min_blocks = k_tm ≤ 32 ? 2 : 1; k_code_row_bytes = nvfp4 ? k_k/2 : k_k; k_scale_row_bytes = nvfp4 ? k_k/16 : k_k/32; k_wcode_bytes = 64; k_wstride_bytes = 80; k_a_bytes = k_tm·128; k_w_bytes = k_tn·80; k_sc_bytes = mxfp8 ? k_tn·k_scale_row_bytes : 0; k_off_w = 3·k_a_bytes; k_off_sc = k_off_w + k_ws·k_w_bytes; k_smem_bytes = k_off_sc + k_sc_bytes; static_assert (k_k == 0 || (k_k % 128 == 0 && k_scale_row_bytes % 4 == 0)) && ≤ 101376.

### Ядро nvfp4/mxfp8
- **`wgemm_fp8_kernel<kH, kI, k_fmt, k_mode, k_k, k_tm, k_softcap, k_split, k_nongated>(g)`** — `__launch_bounds__(k_nt, k_min_blocks)`; static_assert !(split && nongated); nongated → up; hidden/inter/k_cols; n_ks = k_cols/128; ne; ntiles_n; code_row_bytes/scale_row_bytes (k_k > 0 ? C:: : runtime); sc_bytes = mxfp8 ? k_tn·scale_row_bytes : 0; a_smem/w_smem/sc_smem; tid/lane/warp/c; blk/tile_idx/tile/e/pb/n/n_tile/n0; w_n0 = (up && split) ? n_tile·64 : n0; exp_row0 = e·ne; code_tile = codes + (exp_row0 + w_n0)·code_row_bytes; second_half_bytes = (up && split) ? inter·code_row_bytes : 64·code_row_bytes; scales_base; second_half_scale_rows = (up && split) ? inter : 64; a_smem_addr; adst0 = 2·swizzle_chunk<k_kch>(tid>>3, tid&7); k_cpr = 4; wsrc0 = code_tile + (tid/k_cpr)·code_row_bytes + (tid%k_cpr)·16; wdst0 = (tid/k_cpr)·80 + (tid%k_cpr)·16; s_row = exp_row0 + w_n0 + (tid < 64 ? tid : tid − 64 + second_half_scale_rows); ssrc = nvfp4 ? scales_base + s_row·scale_row_bytes : null; mxfp8: загрузка scale в SMEM (id = tid..sc_bytes/4 шаг k_nt: row/col; g_row = exp_row0 + w_n0 + (row < 64 ? row : row − 64 + second_half_scale_rows); cp_async4(sc_smem + id·4, scales_base + (g_row >> sc_shift)·scale_row_bytes + col), sc_shift = g.sc_row_shift); a_off0 = 2·swizzle_chunk<k_kch>(lane&15, lane>>4); lut_m0..m3 = (c&1) ? {2,3,4,6} : {0,0.5,1,1.5}; base_lane = lane & ~3; factor = nvfp4 ? __ldg(factors + e)·(1/64) : expert_factor(factors, e); asrc/asz[k_tm/32] = init_a_ptrs_8bit<k_mode, k_tm>(g.a, g.w, k_cols, pb, n, tid, asrc, asz); load_a(stage) = load_a_stage_8bit<k_tm, 128>; load_w(slot) = load_w_stage_8bit<nvfp4, 64, 80>(w_smem, slot, wdst0, tid, second_half_bytes, wsrc0, ssrc); mxfp8: load_w(0) + load_a(0) + commit; load_w(k_w_bytes) + commit; load_w(2·k_w_bytes) + load_a(k_a_bytes) + commit; иначе load_w(0) + load_a(0) + commit; load_w(k_w_bytes) + load_a(k_a_bytes) + commit; mact = min((n+15)/16, k_tm/16); acc[k_tm/16][2][4] = 0; **kloop(mt_c)**: k_mt = mt_c; a_rd = 0; w_rd = 0; a_wr = (k_as−1)·k_a_bytes; w_wr = (k_ws−1)·k_w_bytes; цикл ks < n_ks (`#pragma unroll 1`):
  - **nvfp4**: cp_async_wait<1>; __syncthreads; ks + 2 < n_ks → load_a(a_wr) + load_w(w_wr) + ring_step; commit; a_stage = a_smem_addr + a_rd; ws = w_smem + w_rd; **decode_nv(kk, b0[2], b1[2], sm[2])**: my_nt = c>>1; my_row = (up&&split) ? my_nt·64 + warp·8 + (lane>>2) : warp·16 + my_nt·8 + (lane>>2); sb = uint16 @ ws + my_row·80 + 64 + kk·2; s0_b = sb & 0xFF; s1_b = sb >> 8; my_dom = s0_b ≥ s1_b; sf = e4m3x2_to_f32x2(sb); smax_f = my_dom ? sf.x : sf.y; smin_f = my_dom ? sf.y : sf.x; r = smax_f > 0 ? 64·smin_f·frcp_rn(smax_f) : 0; my_lut = f32x4_to_e4m3x4(lut_m0·r, …); dyn_lo[2] = shfl(my_lut, base_lane|0/2); dyn_hi[2] = shfl(my_lut, base_lane|1/3); b0_dom[2] = shfl(my_dom, base_lane|0/2) != 0; sm[0] = float2(shfl(smax_f, (2c)·4), shfl(smax_f, (2c+1)·4)); sm[1] = (…, (2c)·4+2, (2c+1)·4+2); по nt < 2: row = …; l0_lo = b0_dom[nt] ? k_nvfp4_fp8_lut_lo : dyn_lo[nt]; l0_hi = b0_dom ? lut_hi : dyn_hi; l1_lo = b0_dom ? dyn_lo : lut_lo; l1_hi = b0_dom ? dyn_hi : lut_hi; u0 = uint16 @ ws + row·80 + kk·16 + c·2; u1 = (+8); b0[nt] = e2m1x4_lut_e4m3x4(u0, l0_lo, l0_hi); b1[nt] = e2m1x4_lut_e4m3x4(u1, l1_lo, l1_hi); decode_nv(0, b0_a, b1_a, sm_a); **run_kk(kk_c, bc0, bc1, smc, bn0, bn1, smn)**: a_kk = a_stage + (a_off0 ^ (k_kk << 5)); a0/a1 = ldmatrix(a_kk); по mt < k_mt: ac/an = (mt&1) ? a1 : a0 / (mt&1) ? a0 : a1; mt+1 < k_mt → ldmatrix(an, a_kk + (mt+1)·16·128); k_kk < 3 && mt == k_mid → decode_nv(k_kk+1, bn0, bn1, smn); t0/t1 = mma_m16n8k32_e4m3_z(ac, bc0[0/1], bc1[0/1]); accum_scaled_mma(acc[mt], t0, t1, smc[0].x, smc[0].y, smc[1].x, smc[1].y); run_kk<0>(b0_a, b1_a, sm_a → b0_b, b1_b, sm_b); run_kk<1>(b_b → a); run_kk<2>(a → b); run_kk<3>(b → a); a_rd/w_rd = ring_step;
  - **иначе (mxfp8)**: a_stage = a_smem_addr + a_rd; **run_half(sub, ws)** (`#pragma unroll 1` по lkk < 2): kk = sub·2 + lkk; по nt < 2: b0[nt] = uint32 @ ws + row·80 + lkk·32 + c·4; b1[nt] = (+16); по nt: col0 = (up&&split) ? nt·64 + warp·8 + c·2 : warp·16 + nt·8 + c·2; s0[nt] = e8m0_to_f32(sc_smem[col0·scale_row_bytes + ks·4 + kk]); s1[nt] = e8m0_to_f32(sc_smem[(col0+1)·… + kk]); a_kk = a_stage + (a_off0 ^ (kk << 5)); a0/a1 = ldmatrix(a_kk); по mt < k_mt: ac/an; mt+1 < k_mt → ldmatrix(an, a_kk + (mt+1)·16·128); t0/t1 = e4m3_z(ac, b0[0/1], b1[0/1]); accum_scaled_mma(acc[mt], t0, t1, s0[0], s1[0], s0[1], s1[1]); cp_async_wait<2>; __syncthreads; ks + 1 < n_ks → load_w(w_wr) + ring_step; commit; run_half(0, w_smem + w_rd); w_rd = ring_step; cp_async_wait<2>; __syncthreads; ks + 2 < n_ks → load_a(a_wr) + load_w(w_wr) + ring_step; commit; run_half(1, w_smem + w_rd); w_rd/a_rd = ring_step; cp_async_wait<0>;
  - dispatch_mact<k_tm>(mact, kloop); store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap, k_split, k_nongated>(acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter).

### Host
- **`run_wgemm_fp8<kH, kI, k_mode, k_softcap, k_split, k_nongated>(codes, scales, factors, fmt, layout, a_fp8, a_scales, tokens, work, out_bf16, policy, stream, tag)`** — k_k = up ? kH : kI; k_val; SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; wgemm_fp8_supported; nvfp4 → factors != null); tr; grid = validate_wgemm_8bit_grid; g = Wgemm8BitArgs<uint8_t>{…, mxfp8_block32 ? 5 : 0}; **fp8_block**: up && !split && !nongated → SEPPIA_UNREACHABLE; иначе dispatch_bool(tr == 32) → launch_dyn_smem(wgemm_fp8_block_kernel<kH, kI, k_mode, k_k, k_tm, k_softcap, k_nongated>, grid, k_smem_bytes, stream, g); return; иначе dispatch_bool(fmt == nvfp4) × dispatch_bool(tr == 32): k_f = nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8; k_tm = tr32 ? 32 : 128; smem = k_k > 0 ? WgemmFp8Cfg<k_f, k_k, k_tm>::k_smem_bytes : fp8_smem_bytes(k_f, k_val, k_tm); launch_dyn_smem(wgemm_fp8_kernel<…>, grid, smem, stream, g).
- **`wgemm_fp8_supported(format, layout, is_up, policy, shape)`** — !policy.has_fp8 → false; is_up && !is_supported_moe_act_layout → false; fp8_block: is_up && layout == interleaved → false; hidden/inter ≤ 0 || % 128 → false; k = is_up ? hidden : inter; return fast_smem_fits(policy, fp8_smem_bytes(k_fmt_fp8_block, k, 128, is_up)); формат ∉ {nvfp4, mxfp8, mxfp8_block32} → false; k/n; k ≤ 0 || n ≤ 0 || k % 128 || n % k_tn → false; mxfp8_block32 && is_up && interleaved → false; fmt = nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8; return fast_smem_fits(policy, fp8_smem_bytes(fmt, k, 128)).
- **`quantize_fp8(x_bf16, rows, cols, out_fp8, out_scales, stream)`** — detail::launch_quantize_8bit(true, …, "moe::quantize_fp8: invalid shape", "moe::quantize_fp8: null pointer").
- **`wgemm_gate_up_fp8(expert, x_fp8, x_scales, tokens, work, act_bf16, policy, stream)`** — SEPPIA_CHECK(w13_layout == row_major); nongated → run_wgemm_fp8<0, 0, up, false, false, true>; split → dispatch_bool(softcap_act) → run_wgemm_fp8<0, 0, up, soft, true, false>; иначе dispatch_wgemm_shape<up> → run_wgemm_fp8<h, i, up, soft> ("moe::wgemm_gate_up_fp8: invalid arguments").
- **`wgemm_down_fp8(expert, act_fp8, act_scales, tokens, work, down_bf16, policy, stream)`** — SEPPIA_CHECK(w2_layout == row_major); dispatch_wgemm_shape<down> → run_wgemm_fp8<h, i, down, soft>(expert.w2, w2_scale, w2_factor, w2_format, interleaved, …) ("moe::wgemm_down_fp8: invalid arguments").

## src/kernels/moe/wgemm_q8.cu (786 строк)

WGMМ int8-активаций × GGUF-кванты (mxfp4/iq4_xs/q4_k/q2_k/q3_k/q5_k/q6_k/q4_0/iq4_nl/iq3_s/q8_0) на s8-MMA. `seppia::kernels::moe`. Формат-декодеры и конфиг `WgemmQ8Cfg` — в `wgemm_q8_formats.cuh` (документирован ранее).

### Структуры/хелперы
- **`WgemmQ8Args`** — `{codes (uint8*), a (int8*), a_ds (float2*), w (RouteWork), out (uint16*), hidden, inter, k}`.
- **`smem_for_tile<k_fmt>(tile_m)`** — q8_0 → WgemmQ8Cfg<32, q8_0>::k_smem_bytes; иначе tile_m == 32 ? Cfg<32, k_fmt> : Cfg<64, k_fmt>.
- **`q8_smem_bytes(tile_m, fmt)`** — static_assert'ы равенства k_smem_bytes mxfp4/q4_k для tm=32 и tm=64; q8_0 → smem_for_tile<q8_0>(32); q2_k → smem_for_tile<q2_k>(tile_m); q5_k/q6_k → smem_for_tile<q5_k>(tile_m); иначе smem_for_tile<q4_k>(tile_m).

### Квантование активаций
- **`quantize_q8_kernel(x, total_blocks, out_i8, out_ds)`** — `__launch_bounds__(256)`; gl = tid&3; blk = blockIdx.x·64 + (tid>>2); active = blk < total_blocks; active → src = (uint4*)(x + blk·32 + gl·8); unpack_bf16x8(pdl_load_gpu_relaxed_u4(src), f[8]); amax = max|f[i]|; amax = shfl_xor-макс (offset 2, 1); valid = valid_quant_amax(amax); quant_scale_pair(amax, 127, d, inv_d); q[i] = valid ? min(127, max(−127, __float2int_rn(f[i]·inv_d))) : 0; sum_q = Σq[i]; sum_q += shfl_xor(2); sum_q += shfl_xor(1); active → w0/w1 = упаковка q[0..3]/q[4..7] по байтам &0xFF << 8i; *(uint2*)(out_i8 + blk·32 + gl·8) = (w0, w1); gl == 0 → out_ds[blk] = float2(d, d·sum_q) (d + сумма квантов — поправка zero-point).

### Загрузка A
- **`load_a_half_q8<k_tm, k_fmt>(a_smem_addr, slot, tid, asrc, asz_mask, dssrc, dssz)`** — adst0 = 2·swizzle_chunk<C::k_kch>(tid>>3, tid&7); a_base = a_smem_addr + slot·C::k_a_bytes; по i < k_tm/32: cp_async16(a_base + adst0 + i·32·C::k_bk, asrc[i], (asz_mask & (1<<i)) ? 16 : 0); asrc[i] += C::k_bk; tid < k_tm·2: dsr = tid>>1; sw_h = (tid&1) ^ ((dsr>>2)&1); ds_dst = a_smem_addr + C::k_off_ads + slot·C::k_ads_bytes + (dsr·2 + sw_h)·16; cp_async16(ds_dst, dssrc, dssz); dssrc += 4 (десейл-множители float2 с XOR-перестановкой половин).

### Одна стадия MMA
- **`run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt, k_s8tc, k_col_g32>(ws, a_stage, ads_stage, warp, lane, c, ks, acc[k_tm/16][2][4])`** — a_off0 = 2·swizzle_chunk<C::k_kch>(lane&15, lane>>4); g = lane>>2; half = ks&1; nt_g = g>>2; kk_g = g&3; ib_g = C::k_blk32 ? kk_g : half·4 + kk_g; base_n_g = (up&&split) ? nt_g·64 + warp·8 : warp·16 + nt_g·8; col0_g = base_n_g + c·2;
  - **масштабы**: C::k_sub16_min → lambda decode_q2k(col, d_out, m_lo_out, m_hi_out): s8tc → dm_raw = uint32 @ ws + 5120 + (col>>4)·64 + (col&15)·4; sc_p = ws + 4096 + (col>>4)·128 + (col&15)·8; s_lo/s_hi = sc_p[2·kk_g]/[2·kk_g+1]; иначе rb = ws + col·C::k_wstride_bytes; dm_raw = uint32 @ rb; s_lo/s_hi = rb[8+2·kk_g]/[8+2·kk_g+1]; dm = __half22float2(dm_raw); d_out = dm.x; m_lo = dm.y·(s_lo>>4); m_hi = dm.y·(s_hi>>4); decode_q2k(col0_g → d0, s0_a, s0_b); decode_q2k(col0_g+1 → d1, s1_a, s1_b); q2_d = (kk_g&1) == 0 ? d0 : d1; иначе decode_q8_scale<k_fmt, k_s8tc, k_col_g32>(ws, col0_g/+1, ib_g, kk_g, s0_a, s0_b, s1_a, s1_b).
  - цикл kk < 4 (`#pragma unroll 1`): ib = C::k_blk32 ? kk : half·4 + kk; decode_w_half_q8<k_fmt, k_mode, k_split, k_s8tc, k_col_g32>(ws, warp, lane, g, c, kk, ib, b0[2], b1[2]); !C::k_sub16 && !C::k_sub16_min && !C::k_has_min → sa[nt][0/1] = shfl(s0_a/s1_a, (nt·4+kk)·4 + c); a_kk = a_stage + (a_off0 ^ (kk<<5)); kk_sw = kk ^ (((g>>2)&1)<<1); k_single_a = (k_tm == 64) || C::k_sub16 || C::k_sub16_min || C::k_has_min; !k_single_a → ldmatrix_x4(a0, a_kk); по mt < k_mt: ac/an = (!k_single_a && mt&1) ? a1/a0 : a0/a1; k_single_a → ldmatrix_x4(a0, a_kk + mt·16·C::k_bk); иначе mt+1 < k_mt → ldmatrix_x4(an, a_kk + (mt+1)·16·C::k_bk);
    - **C::k_sub16_min (q2_k)**: ar0x = ads_stage[(mt·16+g)·4 + kk_sw].x; ar8x = ads_stage[(mt·16+g+8)·4 + kk_sw].x; reduce4(v) = v + shfl_xor(v,1) + shfl_xor(v,2); slo0 = reduce4(__dp4a(ac[0], 0x01010101, 0)); slo8/shi0/shi8 аналогично по ac[1..3]; по nt < 2: src_lane = (nt·4+kk)·4 + c; mma_m16n8k32_s8_bias(t, ac, b0[nt], b1[nt]); d0 = shfl(q2_d, (nt·4)·4 + c); d1 = shfl(q2_d, (nt·4+1)·4 + c); m0_lo/m0_hi = shfl(s0_a/s0_b, src_lane); m1_lo/m1_hi = shfl(s1_a/s1_b, src_lane); acc[mt][nt][0] = fmaf(ar0x, fmaf(__uint_as_float(t[0]) − 12582912.0f, d0, −fmaf(m0_lo, slo0, m0_hi·shi0)), acc[mt][nt][0]); [1] — d1/m1 по t[1]; [2] — ar8x/slo0/shi0 по t[2]; [3] — ar8x по t[3]; asm volatile barrier.
    - **C::k_sub16**: ar0x/ar8x из ads_stage; по nt: sa0/sa1 = shfl(s0_a/s1_a, src_lane); mma_m16n8k32_s8_bias(t, ac, b0[nt], 0u); acc += (uint_as_float(t) − 12582912)·(sa0/sa1)·(ar0x/ar8x); sb0/sb1 = shfl(s0_b/s1_b, src_lane); mma_m16n8k32_s8_bias(t, ac, 0u, b1[nt]); acc += с sb; barrier.
    - **C::k_has_min**: ar0/ar8 = float2 из ads_stage; по nt: sa0/sa1/sb0/sb1 = shfl; mma_m16n8k32_s8_bias(t, ac, b0[nt], b1[nt]); acc[mt][nt][0..3] = fmaf(−ar0.y/ar8.y, sb0/sb1, acc) (вычет минимума); затем acc += (t − 12582912)·(sa0/sa1)·(ar0.x/ar8.x).
    - **mxfp4**: mma_m16n8k32_s8_z(t, ac, b0[0], b1[0]); acc[mt][0][0..3] = fmaf(__int2float_rn(t[0..3]), sa[0][0/1]·ar0x/ar8x, acc); mma_m16n8k32_s8_z(t, ac, b0[1], b1[1]); acc[mt][1] аналогично с sa[1].
    - **иначе (generic int8)**: mma_m16n8k32_s8_bias(t, ac, b0[0], b1[0]); acc[mt][0] += (t − 12582912)·sa[0]·ar; mma с b0[1]/b1[1]; acc[mt][1]; asm volatile barrier (запрет overlap mt-tiles и spill acc).

### K-петля
- **`wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_mt, k_s8tc, k_col_g32>(smem, tid, warp, lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc)`** — eff_half = k_col_g32 ? w_half_bytes : ((up&&split) ? w_half_bytes : 64·row_bytes); a_smem_addr = smem_addr(smem); w_smem = smem + C::k_off_w; ads_smem = (float2*)(smem + C::k_off_ads); load_w_half_q8<k_fmt, k_s8tc, k_col_g32>(w_smem, 0, tid, wbase0, eff_half, row_bytes, 0); load_a_half_q8(..., 0, ...); cp_async_commit; zero_acc(acc); cur = 0; цикл ks < n_ks (`#pragma unroll 1`): nxt = cur^1; cp_async_wait<0>; __syncthreads; ks+1 < n_ks → load_w_half_q8(w_smem, nxt·C::k_w_bytes, ..., ks+1) + load_a_half_q8(nxt) + cp_async_commit; run_q8_stage<w_smem + cur·C::k_w_bytes, a_smem_addr + cur·C::k_a_bytes, ads_smem + cur·k_tm·4, ..., ks, acc>; cur = nxt; cp_async_wait<0>.

### Тело ядра
- **`wgemm_q8_body<k_fmt, k_mode, k_split, k_tm, k_softcap, k_s8tc, k_nongated, k_col_g32, k_has_factor>(g, factors)`** — static_assert !(split && nongated); !nongated || up; !col_g32 || (mxfp4 && down); extern SMEM (align 128); __shared__ tile_hdr[4], tile_wf; tid/lane/warp/c; ne = up ? (nongated ? inter : 2·inter) : hidden; ntiles_n = ne/k_tn; init_tile_idx = blockIdx.x/ntiles_n; ≥ *tiles_n → return; tid == 0 → tile_hdr = {expert, pair_begin, pairs, blockIdx.x % ntiles_n}; k_has_factor → tile_wf = expert_factor(factors, expert); __syncthreads; e = tile_hdr[0]; init_n_tile = tile_hdr[3]; n_ks = g.k/C::k_bk; row_bytes = expert_row_bytes(k_fmt, g.k); col_g32 → exp_bytes = hidden·(k/32)·sizeof(BlockMXFP4); wbase0 = codes + e·exp_bytes; w_half_bytes = init_n_tile·k_tn; row_bytes = hidden; up&&split → wbase0 = codes + (e·ne + init_n_tile·64)·row_bytes; w_half_bytes = inter·row_bytes; иначе wbase0 = codes + (e·ne + init_n_tile·k_tn)·row_bytes; w_half_bytes = 64·row_bytes; ds_cols = k/32; цикл sub < tile_hdr[2] шаг k_tm (`#pragma unroll 1`): sub > 0 → __syncthreads; pb = tile_hdr[1] + sub; n = min(k_tm, tile_hdr[2] − sub); mact = (n+15)/16; asrc[k_tm/32]/asz_mask: r = (tid>>3) + 32i; rr = r < n ? r : 0; arow = up ? a + pair_token[pb+rr]·k : a + (pb+rr)·k; asrc[i] = arow + (tid&7)·16; r < n → mask; dsr = tid>>1; dsrr = dsr < n ? dsr : 0; dsr < k_tm → dsrow = a_ds + (up ? pair_token[pb+dsrr] : pb+dsrr)·ds_cols; dssrc = dsrow + (tid&1)·2; dssz = dsr < n ? 16 : 0; acc[k_tm/16][2][4]; switch (mact): case 1 → wgemm_q8_kloop<..., 1>; case 2 → if (2 ≤ k_tm/16) kloop<..., 2>; case 3 → kloop<..., 3>; default → kloop<..., k_tm/16>; __syncthreads; epi_n0 = tile_hdr[3]·k_tn; k_has_factor → store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false, k_nongated, true>(smem, acc, mact, n, pb, epi_n0, tid, warp, lane, c, hidden, inter, nullptr, w, out, tile_wf); иначе версия без tile_wf.
- **`wgemm_q8_kernel<k_fmt, k_mode, k_split, k_tm, k_softcap, k_s8tc, k_nongated, k_col_g32>(g)`** — `__launch_bounds__(k_nt, 2)`; body<..., false>(g, nullptr).
- **`wgemm_q8_factor_kernel<k_fmt, k_mode, k_split, k_softcap, k_s8tc, k_nongated, k_col_g32>(g, factors)`** — `__launch_bounds__(k_nt, 2)`; body<..., 32, ..., true>(g, factors) (k_tm = 32 фиксирован).

### Лончеры
- **`launch_wgemm_q8_tile<k_fmt, k_mode, k_split, k_softcap, k_s8tc, k_nongated, k_col_g32>(tile_m, grid, stream, g, factors)`** — factors != null → k_smem = WgemmQ8Cfg<32, k_fmt>::k_smem_bytes; set_dynamic_smem_once(fn, k_smem); fn<<<grid, k_nt, k_smem, stream>>>(g, factors); CUDA_CHECK(cudaGetLastError()); return; q8_0 || (q3_k && s8tc) || (q2_k && softcap) || (softcap && !s8tc) → k_tm = 32; tile_m == 32 → k_tm = 32; иначе k_tm = 64; launch_dyn_smem(wgemm_q8_kernel<...>, grid, WgemmQ8Cfg<k_tm, k_fmt>::k_smem_bytes, stream, g).
- **`launch_wgemm_q8_fmt<k_fmt, k_mode, k_s8tc>(split, nongated, softcap, tile_m, grid, stream, g, factors)`** — up: nongated → launch_wgemm_q8_tile<k_fmt, up, false, false, k_s8tc, true>; иначе for_bools(split, softcap) → <k_fmt, up, split_c, soft_c, k_s8tc>; down → <k_fmt, down, false, false, k_s8tc>.

### Публичное API
- **`run_wgemm_q8<k_mode>(codes, factors, fmt, layout, exp_layout, a_i8, a_ds, tokens, work, out_bf16, policy, stream, tag)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; wgemm_q8_supported; exp_layout == s8tc_16x256 → supports_moe_s8tc_gate_up(fmt, layout, inter, hidden) (up) / supports_moe_s8tc(fmt, hidden, inter) (down); codes/a_i8/a_ds/out/work.tiles_n/work.tiles + (up ? pair_token : pair_dst) != null); mxfp4: down → (row_major || mxfp4_col_g32) && codes 4B; mxfp4_col_g32 → codes 16B && hidden % 128 == 0; up → row_major && codes 4B; q2_k → codes 4B; s = work.shape; tr = tile_rows > 0 ? tile_rows : tile_rows(tokens); tr ∈ {32, 128}; k = up ? hidden : inter; ne = up ? w13_rows(layout, inter) : hidden; row_tiles = ceil(tokens·top_k/tr) + experts; grid = (ne/k_tn)·row_tiles; split = up && layout == split; nongated = up && layout == nongated; softcap = up && !nongated && s.softcap_act; tile_m = (tr == 32 || q8_0) ? 32 : 64; g = WgemmQ8Args{codes, a_i8, (float2*)a_ds, work, out, hidden, inter, k}; is_s8tc = exp_layout == s8tc_16x256; switch fmt: mxfp4 → down && mxfp4_col_g32 → launch_wgemm_q8_tile<mxfp4, down, false, false, false, false, true>; иначе launch_wgemm_q8_fmt<mxfp4, k_mode, false>; iq4_xs/q4_k/q2_k/q3_k → dispatch_bool(is_s8tc) → launch_wgemm_q8_fmt<fmt, k_mode, s8_c>; q5_k/q6_k/q4_0/iq4_nl/iq3_s → launch_wgemm_q8_fmt<fmt, k_mode, false>; q8_0 → launch_wgemm_q8_fmt<q8_0, k_mode, false> с tile_m = 32; default → SEPPIA_UNREACHABLE.
- **`wgemm_q8_supported(format, layout, is_up, policy, shape)`** — policy.cc < 80 → false; is_up && !is_supported_moe_act_layout(layout, shape.act) → false; k = is_up ? hidden : inter; n = is_up ? w13_rows(layout, inter) : hidden; !wgemm_q8_supported_shape(format, layout, is_up, 1, n, k, shape.act == swiglu) → false; max_tile_m = q8_0 ? 32 : 64; return fast_smem_fits(policy, q8_smem_bytes(max_tile_m, format)).
- **`quantize_q8(x_bf16, rows, cols, out_i8, out_ds, stream)`** — SEPPIA_CHECK(rows ≥ 0, cols > 0, cols % 32 == 0; rows == 0 → return; указатели); total_blocks = rows·(cols/32); grid = (total_blocks + 63)/64; quantize_q8_kernel<<<grid, 256, 0, stream>>>(x, total_blocks, out_i8, (float2*)out_ds); CUDA_CHECK.
- **`wgemm_gate_up_q8(expert, x_i8, x_ds, tokens, work, act_bf16, policy, stream)`** — run_wgemm_q8<up>(expert.w13, expert.w13_factor, expert.w13_format, expert.gate_up, expert.w13_layout, x_i8, x_ds, tokens, work, act_bf16, policy, stream, "moe::wgemm_gate_up_q8: invalid arguments").
- **`wgemm_down_q8(expert, act_i8, act_ds, tokens, work, down_bf16, policy, stream)`** — run_wgemm_q8<down>(expert.w2, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved, expert.w2_layout, act_i8, act_ds, tokens, work, down_bf16, policy, stream, "moe::wgemm_down_q8: invalid arguments").

## src/kernels/moe/wgemm_mxfp4_120a.cu (1049 строк)

WGMМ mxfp4 для sm_120a (block-scaled mxf4 MMA) + w4a8-вариант (e4m3 × e2m1). `seppia::kernels::moe`.

### MMA-примитивы (SEPPIA_HAS_SM120_FAMILY)
- **`mma_m16n8k64_mxfp4<kBidA, kTidA, kBidB, kTidB>(d[4], a[4], b0, b1, sfa, sfb)`** — PTX `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`; static_assert kBidA ∈ {0, 2}, kTidA ∈ {0, 1}, kBidB ∈ {0, 2}, kTidB ∈ 0..3.
- **`mma_m16n8k32_w4a8<kBidA, kTidA, kBidB, kTidB>(d[4], a[4], b0, b1, sfa, sfb)`** — PTX `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`; kBidA/kBidB ∈ 0..3, kTidA ∈ {0,1}, kTidB ∈ 0..3.

### Квантование
- **`quantize_mxfp4_bf16_kernel(x_bf16, rows, cols, out_codes, out_scales)`** — `__launch_bounds__(256)`; n_blks = cols>>5; total = rows·n_blks; bi = blockIdx.x·256 + tid; bi ≥ total → return; src = (uint4*)(x_bf16 + bi·32); v[0..3] = pdl_load_gpu_relaxed_u4(src + q); amax = max по nvfp4::bf16x8_finite_amax(v[q]); sc = 0x7F; inv = 0; amax_to_ue8m0(amax, 1/nvfp4::k_e2m1_max, sc, inv); out_scales[bi] = sc; *(uint4*)(out_codes + bi·16) = (quantize_bf16x8_to_e2m1x8(v[q], inv) ×4).

### Конфигурации
- **`WgemmMxfp4Cfg<k_tm>`** — k_bk = 128; k_as = k_tm ≤ 32 ? 3 : 2; k_min_blocks = 2; k_warp_m = k_tm/2; k_mt = k_warp_m/16; k_a_bytes = k_tm·(k_bk/2); k_a_sc_bytes = (k_tm·4 + 255) & ~255; k_a_stage_bytes = k_a_bytes + k_a_sc_bytes; k_w_bytes = k_tn·(k_bk/2); k_w_sc_bytes = k_tn·4; k_off_w = k_as·k_a_stage_bytes; k_off_w_sc = k_off_w + k_w_bytes; k_loop_bytes = k_off_w_sc + k_w_sc_bytes; k_epi_bytes = k_tm·136·sizeof(uint16_t); k_smem_bytes = max(k_loop_bytes, k_epi_bytes); static_assert k_tm ∈ {32, 128}; k_smem_bytes ≤ 49152.
- **`WgemmMxfp4W4A8Cfg<k_tile_m>`** — k_tm = k_tile_m; k_bk = 128; k_as = 2; k_min_blocks = 2; k_warp_m = k_tm/2; k_mt = k_warp_m/16; k_a_bytes = k_tm·k_bk (e4m3, 1 байт/эл); k_a_sc_bytes/k_a_stage_bytes/k_w_bytes/k_w_sc_bytes/k_off_w/k_off_w_sc/k_loop_bytes/k_epi_bytes/k_smem_bytes аналогично WgemmMxfp4Cfg; static_assert k_tm ∈ {32, 64, 96}; k_smem_bytes ≤ 49152.

### Пакующие хелперы
- **`mxfp4_ggml_to_mma_u4(qs, row_end)`** — mxfp4_load_qs_safe(qs, row_end, w[4]); pack_lo(a, b): t0 = (a & 0x000F000F) | ((a>>4) & 0x00F000F0); t1 аналогично по b; __byte_perm(t0, t1, 0x6420); pack_hi: t0 = ((a>>4) & 0x000F000F) | ((a>>8) & 0x00F000F0); …; возвращает uint4(pack_lo(w0,w1), pack_lo(w2,w3), pack_hi(w0,w1), pack_hi(w2,w3)) — GGML-упаковка nibble → порядок MMA-регистров.
- **`mxfp4_col_g32_to_mma_u4(g_ptr, hidden, row)`** — half_d = hidden>>1; j = row>>1; is_odd = row&1; col_base = g_ptr + hidden + j; nib(k) = __ldg(col_base + k·half_d), is_odd ? p>>4 : p&0xF; pack8(k0) = Σ nib(k0+i) << 4i; uint4(pack8(0/8/16/24)).
- **`ld_shared_u32(addr)`** — asm ld.shared.u32.
- **`st_shared_u8(addr, v)`** — asm st.shared.u8.
- **`ld_shared_u8x4_stride64(addr)`** — 4× asm ld.shared.u8 по addr/addr+64/addr+128/addr+192; b0 | b1<<8 | b2<<16 | b3<<24.

### W4A8-путь
- **`mma_mxfp4_row_x4<k_bid, k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4× mma_m16n8k64_mxfp4<k_bid, k_tid_a, k_bid, 0..3>(row_acc[i], a, b0[2i]/b0[2i+1] или b1[...], sfa, sfb).
- **`mxfp4_w4a8_load_b<k_kk, k_nt, k_col_g32>(w_smem, w_smem_base, warp_n, g_id, c, b0, b1)`** — w_row = warp_n·32 + k_nt·8 + g_id; k_col_g32: j = w_row>>1; is_odd = (g_id&1) != 0; k_base = (is_odd ? 16 : 0) + c·4; col_addr = w_smem_base + (k_kk·32 + k_base)·64 + j; my4 = ld_shared_u8x4_stride64(col_addr); peer4 = __shfl_xor_sync(my4, 4); b0 = is_odd ? (peer4>>2)&0x3C3C3C3C : (my4 & 0x0F0F0F0F)<<2; b1 = is_odd ? (my4>>2)&0x3C3C3C3C : (peer4 & 0x0F0F0F0F)<<2; иначе: x = uint32 @ w_smem + w_row·64 + k_kk·16 + c·4; b0 = (x & 0x0F0F0F0F)<<2; b1 = (x>>2) & 0x3C3C3C3C.
- **`mxfp4_w4a8_mma_row_x4<k_kk, k_tid_a>(row_acc[4][4], a[4], b0[4], b1[4], sfa, sfb)`** — 4× mma_m16n8k32_w4a8<k_kk, k_tid_a, k_kk, 0..3>.
- **`mxfp4_w4a8_kstep<k_kk, k_mt, FullTile, k_col_g32>(a_base, a_off0, w_smem, w_smem_base, warp_n, g_id, c, sfa0, sfa1, sfb, live_mt, acc[k_mt][4][4])`** — k_xor = k_kk<<5; a_k = a_base + (a_off0 ^ k_xor); по nt < 4: mxfp4_w4a8_load_b<k_kk, nt, k_col_g32> → b0[nt], b1[nt]; ldmatrix_x4(a, a_k); mxfp4_w4a8_mma_row_x4<k_kk, 0>(acc[0], a, b0, b1, sfa0, sfb); k_mt ≥ 2: FullTile || live_mt ≥ 2 → ldmatrix_x4(a, a_k + 2048); mma_row_x4<k_kk, 1>(acc[1], …, sfa0, sfb); k_mt ≥ 3: FullTile || live_mt ≥ 3 → ldmatrix(a_k + 4096); mma_row_x4<k_kk, 0>(acc[2], …, sfa1, sfb).
- **`mxfp4_w4a8_load_a<k_mode, k_tm, FullTile>(smem_base, stage_off, a_dst0, asrc, row32_stride, asz_mask, a_ssrc, a_ssz, tid)`** — C = W4A8Cfg; k_a_iters = k_tm/32; base = smem_base + stage_off; по i < k_a_iters: valid = FullTile || (asz_mask & (1<<i)); sz = valid ? 16 : 0; up → src_p = asrc[i]; asrc[i] += C::k_bk; down → src_p = valid ? asrc[0] + i·row32_stride : asrc[0]; cp_async16(base + a_dst0 + i·4096, src_p, sz); down → asrc[0] += C::k_bk; tid < k_tm → cp_async4_z_u32(base + C::k_a_bytes + tid·4, a_ssrc, FullTile ? 4 : a_ssz); a_ssrc += 4.
- **`mxfp4_w4a8_kloop<k_mode, k_tm, FullTile, k_col_g32>(smem, smem_base, g, e, n0, ne, pb, n, k_cols, tid, acc)`** — static_assert !col_g32 || !is_up; k_a_iters = k_tm/32; w_smem = smem + C::k_off_w; w_sc_smem = smem + C::k_off_w_sc; n_ks = k_cols/C::k_bk; sc_cols = k_cols>>5; w_rb = sc_cols·sizeof(BlockMXFP4); row32_stride = k_cols·32; lane/warp/warp_m/warp_n/g_id/c; r_ld_a = tid>>3; ch_ld_a = tid&7; a_dst0 = swizzle_128(r_ld_a, ch_ld_a); r_ld_w = tid>>2; ch_ld_w = tid&3; col_grp_b = ne·sizeof(BlockMXFP4); col_g32: w_exp_base = g.codes + e·ne·w_rb; kk0 = tid>>7; k0 = (tid>>2)&31; off16 = (tid&3)·16; w_col_src0 = w_exp_base + kk0·col_grp_b + ne + k0·(ne>>1) + (n0>>1) + off16; w_sc_src0 = w_exp_base + (tid&1)·2·col_grp_b + n0 + (tid>>1); иначе wrow0 = g.codes + (e·ne + n0 + r_ld_w)·w_rb; wrow1 = wrow0 + 64·w_rb; a_off0 = swizzle_128(warp_m·C::k_warp_m + (lane&15), lane>>4); asrc/asz_mask (up: r = r_ld_a + i·32; rr = FullTile ? r : (r < n ? r : 0); asrc[i] = g.a_codes + pair_token[pb+rr]·k_cols + ch_ld_a·16; !FullTile && r < n → mask; down: rr0 = FullTile ? r_ld_a : (r_ld_a < n ? r_ld_a : 0); asrc[0] = g.a_codes + (pb+rr0)·k_cols + ch_ld_a·16; по i: r_ld_a + i·32 < n → mask); a_ssrc/a_ssz: tid < k_tm → rr = FullTile ? tid : (tid < n ? tid : 0); a_ssrc = g.a_scales + (up ? pair_token[pb+rr] : pb+rr)·sc_cols; !FullTile → a_ssz = tid < n ? 4 : 0; warp_rows_valid = FullTile ? C::k_warp_m : n − warp_m·C::k_warp_m; live_mt = FullTile ? C::k_mt : (warp_rows_valid > 0 ? (warp_rows_valid + 15) >> 4 : 0); n_ks > 0 → mxfp4_w4a8_load_a(…, 0u, …); cp_async_commit; a_rd = 0; a_wr = C::k_a_stage_bytes; цикл ks < n_ks (`#pragma unroll 1`): col_g32 → cp_async16(smem_base + C::k_off_w + tid·16, w_col_src0, 16); cp_async16(… + (tid+256)·16, w_col_src0 + 2·col_grp_b, 16); sc_addr = smem_base + C::k_off_w_sc + (tid>>1)·4 + (tid&1)·2; st_shared_u8(sc_addr, __ldg(w_sc_src0)); st_shared_u8(sc_addr+1, __ldg(w_sc_src0 + col_grp_b)); w_col_src0/w_sc_src0 += 4·col_grp_b; cp_async_commit; иначе blk_off = (ks·4 + ch_ld_w)·sizeof(BlockMXFP4); p0/p1 = wrow0/wrow1 + blk_off; *(uint4*)(w_smem + r_ld_w·64 + ch_ld_w·16) = mxfp4_load_qs_u4_safe(p0+1, wrow0+w_rb); *(uint4*)(w_smem + (r_ld_w+64)·64 + …) = mxfp4_load_qs_u4_safe(p1+1, wrow1+w_rb); w_sc_smem[r_ld_w·4 + ch_ld_w] = __ldg(p0); w_sc_smem[(r_ld_w+64)·4 + ch_ld_w] = __ldg(p1); cp_async_wait<0>; __syncthreads; ks+1 < n_ks → mxfp4_w4a8_load_a(a_wr) + a_wr = ring_step; cp_async_commit; run_mma = FullTile || live_mt > 0; run_mma → a_base = smem_base + a_rd; w_sc_off = (warp_n·32 + c·8 + g_id)·4; a_sc_off0 = k_tm == 32 ? (warp_m·16 + (c&1)·8 + g_id)·4 : (warp_m·C::k_warp_m + (c>>1)·16 + (c&1)·8 + g_id)·4; sfb = ld_shared_u32(smem_base + C::k_off_w_sc + w_sc_off); sfa0 = ld_shared_u32(a_base + C::k_a_bytes + a_sc_off0); C::k_mt ≥ 3 → a_sc_off1 = (warp_m·C::k_warp_m + 32 + (c&1)·8 + g_id)·4; FullTile || live_mt ≥ 3 → sfa1 = ld_shared_u32(…); w_smem_base = smem_base + C::k_off_w; mxfp4_w4a8_kstep<0..3, C::k_mt, FullTile, k_col_g32>(a_base, a_off0, w_smem, w_smem_base, warp_n, g_id, c, sfa0, sfa1, sfb, live_mt, acc); a_rd = ring_step; __syncthreads.

### Epilogue w4a8
- **`store_wgemm_sqrelu_mxfp8_epilogue<k_tm, k_mt>(acc, sub_n, sub_pb, n0, warp_m, warp_n, lane, live_mt, g)`** — k_warp_m = k_tm/2; g_id/c; m_base = warp_m·k_warp_m; col_blk = (n0>>5) + warp_n; col_base = n0 + warp_n·32; clamp = g.w.shape.act_clamp; по mt < k_mt (mt ≥ live_mt → break), half < 2: row = m_base + mt·16 + g_id + half·8; v[8]; amax = 0; по nt < 4: v0/v1 = squared_relu_tanh_act(acc[mt][nt][2half/2half+1], clamp); v[2nt/2nt+1]; amax = max |v|; amax = shfl_xor-макс (1, 2); sc = 0x7F; inv = 0; amax_to_ue8m0(amax, 1/nvfp4::k_e4m3_max, sc, inv); row < sub_n → out_row = sub_pb + row; code_row = g.out_mx_codes + out_row·g.inter + col_base; по nt < 4: p4 = fp8x::f32x4_to_e4m3x4(v[2nt]·inv, v[2nt+1]·inv, 0, 0); *(uint16*)(code_row + nt·8 + c·2) = p4 & 0xFFFF; c == 0 → g.out_mx_scales[out_row·(g.inter>>5) + col_blk] = sc.

### Ядро w4a8
- **`wgemm_mxfp4_w4a8_120a_kernel<k_mode, k_tm, k_emit_mx8, k_col_g32>(g (WgemmMxArgs))`** — `__launch_bounds__(k_nt, W4A8Cfg::k_min_blocks)`; static_assert !k_emit_mx8 || is_up; !k_col_g32 || !is_up; k_cols = g.k; ne = is_up ? g.inter : g.hidden; ntiles_n = ne/k_tn; blk = blockIdx.x; tile_idx = blk/ntiles_n; ≥ tiles_n → return; tile_p; e/pb_all/n_all; n_all ≤ 0 → return; n_tile = blk % ntiles_n; n0 = n_tile·k_tn; extern SMEM (align 128); smem_base; цикл m_sub < n_all шаг k_tm: pb = pb_all + m_sub; n = min(k_tm, n_all − m_sub); acc[k_mt][4][4] = 0; n ≥ C::k_tm → mxfp4_w4a8_kloop<…, true, …> иначе <…, false, …>; cp_async_wait<0>; __syncthreads; tid/lane/warp/warp_m/warp_n; k_emit_mx8 → warp_rows_valid = n − warp_m·C::k_warp_m; live_mt = >0 ? (…+15)>>4 : 0; live_mt > 0 → store_wgemm_sqrelu_mxfp8_epilogue; __syncthreads; иначе store_wgemm_mx_epilogue<k_mode, k_tm, C::k_mt, false, is_up>(smem, acc, n, pb, n0, tid, warp_m, warp_n, lane, g); down → discard_down_tile_a_codes(smem, tiles, tile_idx_end, ntiles_n, a_codes, pb_all, n_all, k_cols, tid_end, k_nt).

### Ядро mxfp4×mxfp4
- **`wgemm_mxfp4_120a_kernel<k_mode, k_split, k_nongated, k_tm, k_softcap, k_col_g32>(g)`** — `__launch_bounds__(k_nt, WgemmMxfp4Cfg<k_tm>::k_min_blocks)`; static_assert !(split && nongated); !col_g32 || down; k_cols; n_ks = k_cols/C::k_bk; ne = up ? (nongated ? inter : 2·inter) : hidden; ntiles_n; a_code_rb = k_cols>>1; a_sc_rb = k_cols>>5; w_rb = (k_cols>>5)·sizeof(BlockMXFP4); blk/tile_idx/tile_p/e/pb/n; n ≤ 0 → return; n_tile/n0; extern SMEM; w_smem = smem + C::k_off_w; w_sc_smem = smem + C::k_off_w_sc; tid/lane/warp/warp_m/warp_n/g_id/c; r_ld = tid>>2; ch_ld = tid&3; adst0 = swizzle_a64(r_ld, ch_ld); **w_row_ptr(smem_row)**: up&&split → local_r = n_tile·64 + (smem_row>>1) + ((smem_row&1) ? inter : 0); иначе local_r = n0 + smem_row; return codes + (e·ne + local_r)·w_rb; wrow0 = w_row_ptr(r_ld); wrow1 = w_row_ptr(r_ld + 64); k_a_iters = k_tm ≤ 64 ? 1 : k_tm/64; asrc[i]/asz_mask (r = r_ld + 64i; r < k_tm: rr = r < n ? r : 0; arow = up ? a_codes + pair_token[pb+rr]·a_code_rb : a_codes + (pb+rr)·a_code_rb; asrc[i] = arow + ch_ld·16; r < n → mask; иначе nullptr); a_ssrc/a_ssz (tid < k_tm: rr = tid < n ? tid : 0; a_ssrc = a_scales + (up ? pair_token[pb+rr] : pb+rr)·a_sc_rb; a_ssz = tid < n ? 4 : 0); **load_a(stage_off)**: k_tm == 32 → tid < 128: cp_async16(base + adst0, asrc[0], mask ? 16 : 0); asrc[0] += 64; иначе по i < k_a_iters: cp_async16(base + adst0 + i·4096, asrc[i], …); asrc[i] += 64; tid < k_tm → cp_async4_z_u32(base + C::k_a_bytes + tid·4, a_ssrc, a_ssz); a_ssrc += 4; пребуферизация s < C::k_as−1: s < n_ks → load_a(s·C::k_a_stage_bytes); cp_async_commit; a_off0 = swizzle_a64(warp_m·C::k_warp_m + (lane&15), lane>>4); mat = lane>>3; w_row_ld = warp_n·32 + (mat>>1)·8 + (lane&7); w_off0 = swizzle_a64(w_row_ld, mat&1); w_sc_off = (warp_n·32 + c·8 + g_id)·4; a_sc_off0 = k_tm == 32 ? (warp_m·16 + (c&1)·8 + g_id)·4 : (warp_m·64 + (c>>1)·16 + (c&1)·8 + g_id)·4; acc = 0; warp_active = warp_m·C::k_warp_m < n; a_rd = 0; a_wr = (C::k_as−1)·C::k_a_stage_bytes; цикл ks < n_ks (`#pragma unroll 1`): col_g32 → col_group_bytes = ne·sizeof(BlockMXFP4); g_ptr = codes + (e·(k_cols>>5) + ks·4 + ch_ld)·col_group_bytes; *(uint4*)(w_smem + adst0) = mxfp4_col_g32_to_mma_u4(g_ptr, ne, n0 + r_ld); *(uint4*)(w_smem + adst0 + 4096) = …(n0 + r_ld + 64); w_sc_smem[r_ld·4 + ch_ld] = __ldg(g_ptr + n0 + r_ld); w_sc_smem[(r_ld+64)·4 + ch_ld] = __ldg(g_ptr + n0 + r_ld + 64); иначе blk_off = (ks·4 + ch_ld)·sizeof(BlockMXFP4); p0/p1 = wrow0/wrow1 + blk_off; *(uint4*)(w_smem + adst0) = mxfp4_ggml_to_mma_u4(p0 + 1, wrow0 + w_rb); *(uint4*)(w_smem + adst0 + 4096) = …(p1 + 1, wrow1 + w_rb); w_sc_smem[r_ld·4 + ch_ld] = __ldg(p0); w_sc_smem[(r_ld+64)·4 + ch_ld] = __ldg(p1); C::k_as == 3 → cp_async_wait<1> иначе <0>; __syncthreads; ks + C::k_as−1 < n_ks → load_a(a_wr) + a_wr = ring_step; cp_async_commit; warp_active: a_base = smem_base + a_rd; a_ptr = smem + a_rd; sfb = uint32 @ w_sc_smem + w_sc_off; sfa0 = uint32 @ a_ptr + C::k_a_bytes + a_sc_off0; sfa1 = C::k_mt == 4 ? uint32 @ a_ptr + C::k_a_bytes + a_sc_off0 + 128 : 0; **run_kk(bid_c, k_xor)**: k_bid = bid_c; w_k = smem_base + C::k_off_w + (w_off0 ^ k_xor); a_k = a_base + (a_off0 ^ k_xor); b0/b1/a0 = ldmatrix_x4(w_k / w_k+1024 / a_k); C::k_mt == 1 → mma_mxfp4_row_x4<k_bid, 0>(acc[0], a0, b0, b1, sfa0, sfb); иначе (k_mt == 4): a1 = ldmatrix(a_k + 1024); mma<0>(acc[0], a0, …sfa0); a0 = ldmatrix(a_k + 2048); mma<1>(acc[1], a1, …sfa0); a1 = ldmatrix(a_k + 3072); mma<0>(acc[2], a0, …sfa1); mma<1>(acc[3], a1, …sfa1); asm volatile barrier; run_kk(<0>, 0); run_kk(<2>, 32); a_rd = ring_step; __syncthreads; cp_async_wait<0>; __syncthreads; store_wgemm_mx_epilogue<k_mode, k_tm, C::k_mt, k_softcap, k_nongated>(smem, acc, n, pb, n0, tid, warp_m, warp_n, lane, g); down → discard_down_tile_a_codes(smem, tiles, tile_idx, ntiles_n, a_codes, pb, n, a_code_rb, tid, k_nt).

### API
- **`run_wgemm_mxfp4<k_mode>(codes, fmt, layout, exp_layout, a_codes, a_scales, tokens, work, out_bf16, policy, stream, tag)`** — SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; up → exp_layout == row_major; down → row_major || mxfp4_col_g32; wgemm_mxfp4_supported; codes/a_codes/a_scales/out/tiles_n/tiles/(up ? pair_token : pair_dst); a_codes 16B / a_scales 4B / out 16B); tr; grid = plan_wgemm_grid<k_mode, false>(tokens, work, tr, tag, layout); k_val = up ? hidden : inter; g = WgemmMxArgs{codes, null, a_codes, a_scales, work, out, null, null, hidden, inter, k_val}; up && nongated → dispatch_bool(tr == 32) → k_tm = 32/128 → launch_dyn_smem(wgemm_mxfp4_120a_kernel<mode, false, true, k_tm, false>, grid, Cfg<k_tm>::k_smem_bytes, stream, g); return; down && mxfp4_col_g32 → dispatch_bool(tr == 32) → <mode, false, false, k_tm, false, true>; return; split = up && layout == split; soft = up && softcap_act; for_bools(sp, tr32, sf) → k_tm = tr32 ? 32 : 128 → launch_dyn_smem(<mode, sp, false, k_tm, sf>, grid, …).
- **`wgemm_mxfp4_supported(format, layout, is_up, policy, shape)`** — !block_scaled_mma || format != mxfp4 → false; is_up && !is_supported_moe_act_layout → false; k = is_up ? hidden : inter; n = is_up ? w13_rows(layout, inter) : hidden; k/n ≤ 0 || k % 128 || n % k_tn → false; return fast_smem_fits(policy, WgemmMxfp4Cfg<128>::k_smem_bytes).
- **`wgemm_mxfp4_w4a8_supported(format, layout, is_up, policy, shape)`** — !block_scaled_mma || format != mxfp4 → false; is_up && (layout != nongated || act != squared_relu_tanh) → false; k = is_up ? hidden : inter; n = is_up ? inter : hidden; k/n ≤ 0 || k % 128 || n % k_tn → false; return fast_smem_fits(policy, WgemmMxfp4W4A8Cfg<96>::k_smem_bytes).
- **`quantize_mxfp4(x_bf16, rows, cols, out_codes, out_scales, stream)`** — SEPPIA_CHECK(rows ≥ 0, cols > 0, cols % 32 == 0; rows == 0 → return; указатели; x/out_codes 16B); total = rows·(cols>>5); grid = (total + 255)/256; quantize_mxfp4_bf16_kernel<<<grid, 256, 0, stream>>>; CUDA_CHECK.
- **`wgemm_gate_up_mxfp4(expert, x_codes, x_scales, tokens, work, act_bf16, policy, stream)`** — run_wgemm_mxfp4<up>(expert.w13, expert.w13_format, expert.gate_up, expert.w13_layout, x_codes, x_scales, tokens, work, act_bf16, policy, stream, "moe::wgemm_gate_up_mxfp4: invalid arguments").
- **`wgemm_down_mxfp4(expert, act_codes, act_scales, tokens, work, down_bf16, policy, stream)`** — run_wgemm_mxfp4<down>(expert.w2, expert.w2_format, interleaved, expert.w2_layout, …, "moe::wgemm_down_mxfp4: invalid arguments").
- **`wgemm_gate_up_mxfp4_w4a8_quant(expert, x_codes, x_scales, tokens, work, act_mx_codes, act_mx_scales, policy, stream)`** — tag "moe::wgemm_gate_up_mxfp4_w4a8_quant: invalid arguments"; SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; w13_layout == row_major; wgemm_mxfp4_w4a8_supported(w13_format, gate_up, true, …); w13/x_codes/x_scales/act_mx_codes/act_mx_scales/tiles_n/tiles/pair_token; x_codes 16B, x_scales 4B, act_mx_codes 16B); tr; grid = plan_wgemm_grid<up, false, true>(tokens, work, tr, tag, expert.gate_up); g = WgemmMxArgs{w13, null, x_codes, x_scales, work, null, act_mx_codes, act_mx_scales, hidden, inter, hidden}; dispatch_bool(tr == 32) → k_tm = 32/96 → launch_dyn_smem(wgemm_mxfp4_w4a8_120a_kernel<up, k_tm, true>, grid, W4A8Cfg<k_tm>::k_smem_bytes, stream, g).
- **`wgemm_down_mxfp4_w4a8(expert, act_codes, act_scales, tokens, work, down_bf16, policy, stream)`** — tag "moe::wgemm_down_mxfp4_w4a8: invalid arguments"; SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; w2_layout ∈ {row_major, mxfp4_col_g32}; col_g32 → w2 16B; wgemm_mxfp4_w4a8_supported(w2_format, nongated, false, …); w2/act_codes/act_scales/down_bf16/tiles_n/tiles/pair_dst; act_codes 16B, act_scales 4B, down_bf16 16B); tr; grid = plan_wgemm_grid<down, false, true>(tokens, work, tr, tag, interleaved); g = WgemmMxArgs{w2, null, act_codes, act_scales, work, down_bf16, null, null, hidden, inter, inter}; col_g32 = w2_layout == mxfp4_col_g32; for_bools(tr32, col) → k_tm = tr32 ? 32 : 96 → launch_dyn_smem(wgemm_mxfp4_w4a8_120a_kernel<down, k_tm, false, col>, grid, W4A8Cfg<k_tm>::k_smem_bytes, stream, g).

## src/kernels/moe/wgemm.cu (990 строк)

Базовый bf16-activations WGMМ для всех GGUF/MX форматов (декодирование весов в bf16 + bf16 MMA). `seppia::kernels::moe`.

### Структуры
- **`WgemmArgs`** — `{codes (uint8*), scales (void*), factors (float*), a (uint16*), w (RouteWork), out (uint16*), hidden, inter, k}`.

### Декодеры chunk32 (lane4)
- **`decode_kquant_chunk32_lane4<k_fmt>(row_data, chunk32, c, b_out[4])`** — q2_k: sb = chunk32>>3; sub = chunk32&7; blk = row_data + sb·sizeof(BlockQ2_K); half = sub>>2; shift = 2·(sub&3); d = quant_f16_to_f32(load_u16_unaligned(blk+80)); dmin = …(blk+82); sc0/sc1 = blk[2sub/2sub+1]; dl0 = d·(sc0&0xF); ml0 = −dmin·(sc0>>4); dl1/ml1 аналогично по sc1; q = blk + 16 + half·32; по p < 4: l0 = p·8 + 2c; l1 = l0+1; dl/ml = (p<2) ? 0/1-вариант; q0/q1 = (q[l0/l1] >> shift) & 3; b_out[p] = pack_bf16x2(fmaf(dl, q0, ml), fmaf(dl, q1, ml)). q3_k: blk = row_data + sb·sizeof(BlockQ3_K); m_bit = 1<<sub; d = …(blk+108); ds0/ds1 = d·q3_k_scale_at(blk+96, 2sub/2sub+1); hm = blk; q = blk + 32 + half·32; q0 = ((q[l0]>>shift)&3) − ((hm[l0]&m_bit) ? 0 : 4); b_out[p] = pack_bf16x2(ds·q0, ds·q1). q4_k/q5_k: blk = row_data + sb·(q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K)); decode_k4_scale_min(sub, blk+4, sc, m); d_sub = f16(blk)·sc; m_sub = f16(blk+2)·m; qh = blk+16; ql = blk + (q5 ? 48 : 16) + (sub>>1)·32; hi_nib = (sub&1) != 0; u_mask = 1<<sub; lo0/lo1 = hi_nib ? ql[l]>>4 : ql[l]&0xF; hi0/hi1 = (q5 && (qh[l]&u_mask)) ? 16 : 0; b_out[p] = pack_bf16x2(d_sub·(lo0+hi0) − m_sub, …). q6_k (иначе): blk = row_data + sb·sizeof(BlockQ6_K); q_idx = sub&3; ql = blk + half·64 + ((q_idx&1) ? 32 : 0); qh = blk + 128 + half·32; sc_base = (int8*)(blk+192) + half·8 + q_idx·2; d = f16(blk+208); hi_nib = q_idx ≥ 2; qh_shift = q_idx·2; lo = hi_nib ? ql[l]>>4 : ql[l]&0xF; hi = (qh[l] >> qh_shift) & 3; q = (lo | hi<<4) − 32; b_out[p] = pack_bf16x2(d·sc_base[p>>1]·q0, …).
- **`is_iq_lane4_format(fmt)`** — iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s → true.
- **`decode_mxfp4_col_g32_chunk32_lane4(codes, e, row, rows, cols, chunk32, c, out_b[4])`** — n_groups = cols>>5; half_d = rows>>1; j = row>>1; is_odd = row&1; group_bytes = rows·sizeof(BlockMXFP4); g_ptr = codes + (e·n_groups + chunk32)·group_bytes; sc = ue8m0_scale_f32(__ldg(g_ptr + row)); col_base = g_ptr + rows + j; nib(k) = __ldg(col_base + k·half_d), is_odd ? p>>4 : p&0xF; w = (nib(2c) | nib(2c+1)<<4) | ((nib(8+2c) | nib(8+2c+1)<<4) << 8) | (… << 16) | (… << 24); nvfp4::bf16x2_from_e2m1x4(w, raw[4]); по i < 4: out_b[i] = pack_bf16x2(bf16_lo_to_f32(raw[i])·sc, bf16_hi_to_f32(raw[i])·sc).

### Generic body
- **`wgemm_generic_body<kH, kI, k_fmt, k_mode, k_split, k_k, k_tm, k_softcap, k_has_delta, k_s8tc, k_nongated, k_col_g32>(g, delta_gu)`** — static_assert !(split && nongated); k_cols = k_k > 0 ? k_k : g.k; n_ks = k_cols/k_bk; ne = up ? (nongated ? kI : 2·kI) : kH; ntiles_n = kH > 0 ? ne/k_tn : ceil(ne/k_tn); rb = expert_row_bytes(k_fmt, k_cols); __shared__ a_smem[k_tm·k_bk] (uint16); tid/lane/warp/c; tile_idx = blockIdx.x/ntiles_n; ≥ tiles_n → return; tile; e/pb/n; n_tile = blockIdx.x % ntiles_n; n0 = n_tile·k_tn; mact = min((n+15)/16, k_tm/16); local_row[2]/global_row[2]: up&&split → pair_row = n_tile·64 + warp·8 + (lane>>2); clamped = (kH == 0 && pair_row ≥ inter) ? 0 : pair_row; row = nt == 0 ? clamped : inter + clamped; иначе raw_row = n0 + warp·16 + nt·8 + (lane>>2); row = (kH == 0 && raw_row ≥ ne) ? 0 : raw_row; global_row[nt] = e·ne + row; arow[k_tm/32] (up: r = (tid>>3) + 32i; arow[i] = g.a + pair_token[pb+rr]·k_cols; down: arow[0] = g.a + pb·k_cols); a_off0 = 2·swizzle_chunk<k_kch>(lane&15, lane>>4); a_smem_addr; acc[k_tm/16][2][4] = 0; цикл ks < n_ks: загрузка A — по i < k_tm/32: r = (tid>>3) + 32i; ch = tid&7; dst = (uint4*)(a_smem + swizzle_chunk<k_kch>(r, ch)); r < n → src = up ? arow[i] : arow[0] + r·k_cols; *dst = uint4 @ src + ks·k_bk + ch·8; иначе *dst = 0; __syncthreads; по sub < 2: chunk32 = ks·2 + sub; **mma_sub_k(sk, b00, b01, b10, b11)**: kk = sub·2 + sk; a_kk = a_smem_addr + (a_off0 ^ (kk<<5)); по mt < k_tm/16 (mt ≥ mact → break): a_frag = ldmatrix_x4(a_kk + mt·16·k_bk·2); mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01); mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11); !s8tc && (q2_k/q3_k/q4_k/q5_k/q6_k/mxfp4/iq_lane4) → по nt < 2: row_ptr = codes + global_row[nt]·rb; mxfp4 && col_g32 → decode_mxfp4_col_g32_chunk32_lane4; mxfp4 → decode_mxfp4_chunk32_lane4(row_ptr, chunk32, c, b_lane[nt]); iq → decode_iq_chunk32_lane4<k_fmt>; иначе decode_kquant_chunk32_lane4<k_fmt>; по sk < 2: mma_sub_k(sk, b_lane[0][sk·2], b_lane[0][sk·2+1], b_lane[1][sk·2], b_lane[1][sk·2+1]); иначе (s8tc или прочие форматы): w16[2][16]; по nt < 2: s8tc → decode_s8tc_row_chunk32<k_fmt>(codes, e, local_row[nt], ne, k_cols, chunk32, w16[nt]); иначе decode_row_chunk32<k_fmt>(codes + global_row[nt]·rb, scales, factors, e, global_row[nt], k_cols, chunk32, w16[nt]); sel4(c)(v0..v3) = выбор по c; по sk < 2: mma_sub_k(sk, sel4(w16[0][sk·8+0..3]), sel4(w16[0][sk·8+4..7]), sel4(w16[1][…]), sel4(w16[1][…])); __syncthreads; wf = (fmt != nvfp4 && !col_g32) ? expert_factor(factors, e) : 1.0f; epilogue: по mt < k_tm/16 (mt ≥ mact → continue), half < 2: row = mt·16 + (lane>>2) + half·8; row ≥ n → continue; up&&split → pair_base = n_tile·64 + warp·8 + c·2; kH == 0 && pair_base ≥ inter → continue; g0/u0/g1/u1 = acc[mt][0/1][2half/2half+1]·wf; k_has_delta → d0 = delta_gu[(pb+row)·inter + pair_base]; g0 += d0.x; u0 += d0.y; d1 = …[+1]; g1/u1 += …; dst = out + (pb+row)·inter + pair_base; dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0, swiglu_limit)); (kH > 0 || pair_base+1 < inter) → dst[1] = …(g1, u1); иначе по nt < 2: cl = warp·16 + nt·8 + c·2; kH == 0 && n0 + cl ≥ ne → continue; c0/c1 = acc[mt][nt][2half/2half+1]·wf; up && nongated → oi = (pb+row)·inter + n0 + cl; a0/a1 = squared_relu_tanh_act(c0/c1, act_clamp); (kH > 0 || n0+cl+1 < ne) → *(uint32*)(out + oi) = pack_bf16x2(a0, a1) иначе out[oi] = bf16(a0); up (interleaved) → oi = (pb+row)·inter + (n0+cl)/2; k_has_delta → dg = delta_gu[oi]; c0 += dg.x; c1 += dg.y; out[oi] = bf16(swiglu_act<c_softcap>(c0, c1, swiglu_limit)); down → dst = pair_dst[pb+row]; *(uint32*)(out + dst·hidden + n0 + cl) = pack_bf16x2(c0, c1).

### Ядра
- **`wgemm_generic_kernel<kH, kI, k_fmt, k_mode, k_split, k_k, k_tm, k_softcap>(g)`** — CUDA < 13: `__launch_bounds__(k_nt, (k_tm ≤ 32 && k_fmt != q5_1) ? 2 : 1)`; иначе `(k_tm ≤ 32 ? 2 : 1)`; body<…>.
- **`wgemm_generic_runtime_kernel<k_fmt, k_mode, k_split, k_tm, k_softcap>(g)`** — `__launch_bounds__(k_nt, 1)`; body<0, 0, k_fmt, k_mode, k_split, 0, k_tm, k_softcap, false>.
- **`wgemm_generic_nongated_kernel<k_fmt, k_tm>(g)`** — `__launch_bounds__(k_nt, 1)`; body<0, 0, k_fmt, up, false, 0, k_tm, false, false, false, true>.
- **`wgemm_generic_s8tc_nongated_kernel<k_fmt, k_tm>(g)`** — `__launch_bounds__(k_nt, 1)`; body<…, true (s8tc), true (nongated)>.
- **`wgemm_generic_lora_kernel<k_fmt, k_split, k_tm, k_softcap>(g, delta_gu)`** — `__launch_bounds__(k_nt, 1)`; body<0, 0, k_fmt, up, k_split, 0, k_tm, k_softcap, true (has_delta)>(g, delta_gu).
- **`wgemm_generic_s8tc_kernel<k_fmt, k_mode, k_split, k_tm, k_softcap, k_has_delta>(g, delta_gu)`** — `__launch_bounds__(k_nt, 1)`; body<…, k_has_delta, true>.

### Q6K bf16-декодирование
- **`u6_to_f32(q)`** — __uint_as_float(0x4B400000 | q) − 12582912.0f.
- **`load_u32x4_2b(p, out[4])`** — addr 4B-выровнен → 4× __ldg(uint32*); иначе v0..v4 = __ldg((uint32*)(addr−2)); out[i] = prmt(v[i], v[i+1], 0x5432).
- **`pack_u8x4_bf16(q4, sd, sm, b0, b1)`** — b0 = pack_bf16x2(fmaf(u6_to_f32(q4&0xFF), sd, sm), fmaf(u6_to_f32((q4>>8)&0xFF), sd, sm)); b1 аналогично по байтам 2/3.
- **`dequant_q6k_64_bf16(wbase0, wbase1, row_bytes, ks, tid, w_bf16_smem)`** — r0 = tid>>2; t4 = tid&3; sb = ks>>2; q64 = ks&3; sb_half = q64>>1; hi = (q64&1) != 0; q_idx = (hi ? 2 : 0) + (t4>>1); half16 = t4&1; по half_n < 2: row = r0 + half_n·64; blk = (half_n ? wbase1 : wbase0) + r0·row_bytes + sb·210; d_f = __half2float(__ushort_as_half(__ldg((uint16*)(blk+208)))); sc_base = (int8*)(blk+192) + sb_half·8; sd = d_f·sc_base[q_idx·2 + half16]; sm = −32·sd; ql_ptr = blk + sb_half·64 + (t4>>1)·32 + half16·16; qh_ptr = blk + 128 + sb_half·32 + half16·16; load_u32x4_2b(ql_ptr/qh_ptr); по w < 4: lo = hi ? (qlw[w]>>4)&0x0F0F0F0F : qlw[w]&0x0F0F0F0F; q4 = lo | q6k_hi2_bits(qhw[w], q_idx); pack_u8x4_bf16(q4, sd, sm, bf[2w], bf[2w+1]); *(uint4*)(w_bf16_smem + 2·swizzle_chunk<8>(row, t4·2)) = (bf[0..3]); *(uint4*)(… + 2·swizzle_chunk<8>(row, t4·2+1)) = (bf[4..7]).

### Конфигурация/ядро q6_k
- **`WgemmKquantBf16Cfg<k_tm>`** — k_bk = 64; k_as = k_tm ≤ 32 ? 3 : 2; k_min_blocks = 2; k_a_bytes = k_tm·k_bk·2; k_w_bytes = k_tn·k_bk·2; k_off_w = k_as·k_a_bytes; k_smem_bytes = k_off_w + k_w_bytes; static_assert k_tm ∈ {32, 128}; k_smem_bytes ≤ 49152.
- **`wgemm_q6k_bf16_kernel<k_mode, k_split, k_tm, k_softcap>(g)`** — `__launch_bounds__(k_nt, k_min_blocks)`; k_mt_max = k_tm/16; hidden/inter/k_cols; n_ks = k_cols/C::k_bk; ne = up ? 2·inter : hidden; ntiles_n = ne/k_tn; extern SMEM (align 128); a_smem = smem; w_smem = smem + C::k_off_w; tid/lane/warp/c; blk/tile_idx/tile/e/pb/n; mact; n_tile/n0; row_bytes = expert_row_bytes(q6_k, k_cols); up&&split → wbase0 = codes + (e·ne + n_tile·64)·row_bytes; wbase1 = codes + (e·ne + inter + n_tile·64)·row_bytes; иначе wbase0 = codes + (e·ne + n0)·row_bytes; wbase1 = wbase0 + 64·row_bytes; a_smem_addr/w_smem_addr; r_ld_g = tid>>3; ch_ld_g = tid&7; adst0 = 2·swizzle_chunk<8>(r_ld_g, ch_ld_g); a_off0 = 2·swizzle_chunk<8>(lane&15, lane>>4); mat = lane>>3; w_row_ld = (up&&split) ? (mat>>1)·64 + warp·8 + (lane&7) : warp·16 + (mat>>1)·8 + (lane&7); w_off0 = 2·swizzle_chunk<8>(w_row_ld, mat&1); k_a_iters = k_tm/32; asrc[i]/asz_mask (r = r_ld_g + 32i; rr = r < n ? r : 0; arow = up ? a + pair_token[pb+rr]·k_cols : a + (pb+rr)·k_cols; asrc[i] = arow + ch_ld_g·8; r < n → mask); **load_a(slot)**: по i: cp_async16(a_smem_addr + slot + adst0 + i·4096, asrc[i], mask ? 16 : 0); asrc[i] += C::k_bk; load_a(0); commit; C::k_as == 3 → n_ks > 1 → load_a(C::k_a_bytes) + commit; acc = 0; a_rd = 0; a_wr = (C::k_as−1)·C::k_a_bytes; цикл ks < n_ks (`#pragma unroll 1`): dequant_q6k_64_bf16(wbase0, wbase1, row_bytes, ks, tid, w_smem); C::k_as == 3 → cp_async_wait<1> иначе <0>; __syncthreads; ks + C::k_as−1 < n_ks → load_a(a_wr) + a_wr = ring_step; commit; a_stage = a_smem_addr + a_rd; по kk < 4: b[4] = ldmatrix_x4(w_smem_addr + (w_off0 ^ (kk<<5))); a_kk = a_stage + (a_off0 ^ (kk<<5)); a0/a1 = ldmatrix_x4(a_kk); по mt < k_mt_max (mt < mact): ac/an = (mt&1) ? a1/a0 : a0/a1; mt+1 < mact → ldmatrix_x4(an, a_kk + (mt+1)·2048); mma_m16n8k16_bf16(acc[mt][0], ac, b[0], b[1]); mma(acc[mt][1], ac, b[2], b[3]); a_rd = ring_step; __syncthreads; cp_async_wait<0>; __syncthreads; ep_ne = up ? 2·inter : hidden; ep_e = tiles[blockIdx.x/(ep_ne/k_tn)].expert; store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false, false, true>(smem, acc, mact, n, pb, n0, tid, warp, lane, c, hidden, inter, nullptr, w, out, expert_factor(factors, ep_e)).

### Лончеры
- **`launch_wgemm_q6k_bf16<k_mode, k_softcap>(split, tr, grid, stream, g)`** — up: dispatch_bool(split) × dispatch_bool(tr == 32) → k_tm = tr32 ? 32 : 128 → launch_dyn_smem(wgemm_q6k_bf16_kernel<up, split_c, k_tm, softcap>, grid, Cfg<k_tm>::k_smem_bytes, stream, g); down: dispatch_bool(tr == 32) → <down, false, k_tm, false>.
- **`launch_wgemm_bf16_s8tc_typed<k_fmt, k_mode, k_split, k_tm, k_softcap>(grid, stream, g, delta_gu)`** — up && delta_gu → wgemm_generic_s8tc_kernel<k_fmt, up, k_split, k_tm, softcap, true><<<grid, k_nt, 0, stream>>>(g, delta_gu); CUDA_CHECK; return; иначе wgemm_generic_s8tc_kernel<k_fmt, k_mode, k_split, k_tm, softcap, false><<<grid, k_nt, 0, stream>>>(g, nullptr); CUDA_CHECK.
- **`wgemm_mxfp4_col_g32_down_kernel<k_tm>(g)`** — `__launch_bounds__(k_nt, k_tm ≤ 32 ? 2 : 1)`; body<0, 0, mxfp4, down, false, 0, k_tm, false, false, false, true>.
- **`launch_wgemm_bf16_s8tc_fmt<k_fmt, k_mode, k_softcap>(split, tr, grid, stream, g, delta_gu)`** — for_bools(split, tr == 32) → k_tm = tr32 ? 32 : 128 → launch_wgemm_bf16_s8tc_typed<k_fmt, k_mode, k_sp, k_tm, softcap>.

### Main runner
- **`run_wgemm_bf16<kH, kI, k_mode, k_softcap>(codes, scales, factors, fmt, layout, exp_layout, a_bf16, tokens, work, out_bf16, stream, tag, delta_gu)`** — k_k = up ? kH : kI; k_val = k_k > 0 ? k_k : (up ? hidden : inter); SEPPIA_CHECK(tokens ≥ 0; tokens == 0 → return; codes/a_bf16/out/tiles_n/tiles/(up ? pair_token : pair_dst); fmt != exl3; up → is_supported_moe_act_layout(layout, act) && (nongated → delta_gu == null && (exp_layout ∈ {row_major, s8tc_16x256})); s8tc_16x256 → supports_moe_s8tc_gate_up(fmt, layout, inter, hidden) / supports_moe_s8tc(fmt, hidden, inter); nvfp4 → scales/factors != null; mxfp8 → scales; mxfp8_block32 → scales + hidden/inter % 32 == 0 + up → layout != interleaved; fp8_block → scales + hidden/inter % 128 == 0 + up → layout != interleaved; k_val > 0 && k_val % k_bk == 0 && k_val % expert_block_qk(fmt) == 0); tr; grid = plan_wgemm_grid<k_mode, kH == 0>(tokens, work, tr, tag, layout); split/nongated; g = WgemmArgs{codes, scales, factors, a_bf16, work, out, hidden, inter, k_val}; up && nongated: s8tc → dispatch_moe_s8tc_fmt × dispatch_bool(tr == 32) → wgemm_generic_s8tc_nongated_kernel<fmt_tag, k_tm><<<grid, k_nt, 0, stream>>>(g); иначе dispatch_expert_format × tr32 → wgemm_generic_nongated_kernel<fmt_tag, k_tm>; s8tc_16x256 → dispatch_moe_s8tc_fmt → launch_wgemm_bf16_s8tc_fmt<fmt_tag, k_mode, softcap>; down && mxfp4_col_g32 → SEPPIA_CHECK(fmt == mxfp4 && factors == null && hidden % 128 == 0); dispatch_bool(tr32) → wgemm_mxfp4_col_g32_down_kernel<k_tm><<<grid, k_nt, 0, stream>>>(g); ne = up ? w13_rows(layout, inter) : hidden; delta_gu == null && q6_k && ne % k_tn == 0 && k_val % 256 == 0 → launch_wgemm_q6k_bf16<k_mode, softcap>; иначе dispatch_expert_format → if (k_k == 0 || k_k % expert_block_qk(fmt_tag) == 0): dispatch_bool(split) × dispatch_bool(tr32) → up && delta_gu → wgemm_generic_lora_kernel<fmt_tag, split_c, k_tm, softcap><<<grid, k_nt, 0, stream>>>(g, delta_gu); kH > 0 → wgemm_generic_kernel<kH, kI, fmt_tag, k_mode, split_c, k_k, k_tm, softcap>; иначе wgemm_generic_runtime_kernel<fmt_tag, k_mode, split_c, k_tm, softcap>; CUDA_CHECK; иначе SEPPIA_UNREACHABLE.

### Публичное API
- **`wgemm_gate_up(expert, x_bf16, tokens, work, act_bf16, policy, stream, delta_gu)`** — dispatch_wgemm_shape<up>(work.shape, …) → run_wgemm_bf16<h_c, i_c, up, soft_c>(expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up, expert.w13_layout, x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args", as_float2(delta_gu)).
- **`wgemm_down(expert, act_bf16, tokens, work, down_bf16, policy, stream)`** — dispatch_wgemm_shape<down> → run_wgemm_bf16<h_c, i_c, down, soft_c>(expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format, interleaved, expert.w2_layout, act_bf16, tokens, work, down_bf16, stream, "moe::wgemm_down: invalid args").
- **!SEPPIA_HAS_SM120A** (заглушки): `wgemm_nvfp4_supported` → false; `quantize_nvfp4`/`wgemm_gate_up_nvfp4`/`wgemm_down_nvfp4`/`quantize_mxfp4`/`wgemm_gate_up_mxfp4`/`wgemm_down_mxfp4`/`wgemm_gate_up_mxfp4_w4a8_quant`/`wgemm_down_mxfp4_w4a8`/`quantize_mxfp8`/`wgemm_gate_up_mxfp8_120a`/`wgemm_down_mxfp8_120a` → SEPPIA_CHECK(false, "moe::<имя>: requires sm_120a/sm_120f build"); `wgemm_mxfp4_supported`/`wgemm_mxfp4_w4a8_supported`/`wgemm_mxfp8_120a_supported` → false.

## src/kernels/moe/up_kquant.cu (697 строк)

Fused up-projection (gate+up) для k-квантов (iq4_xs/q4_k/q5_k/q6_k) при кванте активаций в int8; specialised под kH = 2048, kI = 512, top-k = 8, 256 экспертов. `seppia::kernels::moe::detail`.

### Raw-загрузчик суперблоков
- **`Sb256Raw4L<k_fmt>`** — specialization'ы: iq4_xs `{uint2 hdr; uint2 q[4]}`; q4_k `{uint4 hdr; uint2 q[4]}`; q5_k `{uint4 hdr; uint2 qh; uint2 q[4]}`; q6_k `{uint32 w[13]; uint32 tail}`.
- **`load_sb256_raw_4l<k_fmt, E>(row_ptr, sb, g, pol)`** — iq4_xs: blk = row_ptr + sb·sizeof(BlockIQ4_XS); g == 0 → hdr = l2::ld_stream_u2<E>(blk); по s < 4: q[s] = ld_stream_u2<E>(blk + 8 + 32s + 8g); q4_k: blk = row_ptr + sb·sizeof(BlockQ4_K); g == 0 → hdr = ld_stream_256b<E>(blk); q[s] = ld_stream_u2<E>(blk + 16 + 32s + 8g); q5_k: blk = row_ptr + sb·sizeof(BlockQ5_K); hdr аналогично; qh = ld_stream_u2<E>(blk + 16 + 8g); q[s] = ld_stream_u2<E>(blk + 48 + 32s + 8g); q6_k: load_2b_words_4l<13, E>(blk, g, pol, raw.w, raw.tail, odd).

### Dot-product в SMEM
- **`dot_sb256_4l_smem<k_fmt, kBlocks, kNeedSum>(raw, sb, g, sb_base, x_qs[kBlocks][8], x_d[kBlocks], x_sum[kNeedSum ? kBlocks : 1])`** — iq4_xs: hx/hy = shfl(raw.hdr.x/y, sb_base); d = f16(hx & 0xFFFF); sh = hx>>16; h = (g&1)·2; по s < 4: ib = 2s + (g>>1); b = sb·8 + ib; ls = ((hy >> 4ib) & 0xF) | ((sh >> 2ib) & 3)<<4); dl = d·(ls − 32); dp = __dp4a(iq4nl_decode4_nibbles(qv.x & 0x0F0F0F0F), x_qs[b][h+0], 0) → +h+1 (qv.y) → +(qv.x>>4) (h+4) → +(qv.y>>4) (h+5); acc = fmaf(dl·x_d[b], dp, acc). q4_k/q5_k: hdr.x/y/z/w = shfl(…, sb_base); dm = __half22float2(hdr.x); по s < 4: sc0/sc1/m0/m1 — s < 2: sh = 16s; sc0 = (hdr.y>>sh)&63; sc1 = (hdr.y>>(sh+8))&63; m0/m1 = (hdr.z>>…)&63; иначе sh = 16(s−2); sc0 = (hdr.w>>sh)&0xF | ((hdr.y>>(sh+6))&3)<<4; sc1 = (hdr.w>>(sh+8))&0xF | ((hdr.y>>(sh+14))&3)<<4; m0 = (hdr.w>>(sh+4))&0xF | ((hdr.z>>(sh+6))&3)<<4; m1 = (hdr.w>>(sh+12))&0xF | ((hdr.z>>(sh+14))&3)<<4; b0 = sb·8 + 2s; b1 = b0+1; w0_x = qv.x & 0x0F0F0F0F; w0_y = qv.y & …; w1_x = (qv.x>>4) & …; w1_y = (qv.y>>4) & …; q5_k → w0_x |= q5k_hi_bit(raw.qh.x, 2s); w0_y |= q5k_hi_bit(qh.y, 2s); w1_x/y |= q5k_hi_bit(…, 2s+1); s0 = dp4a(w0_x, x_qs[b0][2g+0], 0) → dp4a(w0_y, x_qs[b0][2g+1], s0); s1 аналогично по b1; d0 = dm.x·sc0; d1 = dm.x·sc1; mn0 = dm.y·m0; mn1 = dm.y·m1; t0 = x_d[b0]·(g == 0 ? fmaf(d0, s0, −mn0·x_sum[b0]) : d0·s0); t1 аналогично; acc += t0 + t1. q6_k: odd = (sb&1) != 0; tail0 = shfl(raw.tail, sb_base); d = f16(odd ? tail0>>16 : tail0&0xFFFF); по j < 13: next_in_j = shfl_down(raw.w[j], 1); next_j0 = j < 12 ? shfl(raw.w[j+1], sb_base) : tail0; aw[j] = stitch_2b_word_4l(raw.w[j], next_in_j, next_j0, g, odd); по k < 4: sc_w[k] = shfl(aw[12], sb_base + k); по half < 2: qh_lo/qh_hi = aw[8+2half]/aw[9+2half]; ql_a0/a1/b0/b1 = aw[4half+0..3]; по q_idx < 4: sub = 4half + q_idx; b = sb·8 + sub; ql0/ql1 = (q_idx&1) ? ql_b0/ql_b1 : ql_a0/ql_a1; lo0/lo1 = (q_idx ≥ 2) ? (ql>>4)&0x0F0F0F0F : ql&…; w_lo/w_hi = q6_sub32_u32(lo | q6k_hi2_bits(qh_lo/qh_hi, q_idx)); dp0 = dp4a(w_lo, x_qs[b][g], 0); dp1 = dp4a(w_hi, x_qs[b][g+4], 0); sw = sc_w[sub>>1]; sh = (sub&1)·16; sc0/sc1 = (int8)((sw>>sh/(sh+8)) & 0xFF); acc = fmaf(d·x_d[b], sc0·dp0 + sc1·dp1, acc).

### M=1 ядро
- **`moe_up_q8_m1_fast_kernel<kH, kI, k_fmt, k_split, k_softcap, E>(x, idx, w, out)`** — `__launch_bounds__(256, k_fmt == q6_k ? 3 : 4)`; static_assert kH == 2048 && k_topk == 8; k_warps = 8; k_blocks = kH/32; k_total_tasks = k_topk·kI; k_need_sum = k_q8_needs_sum<k_fmt>; k_rb = expert_row_bytes(k_fmt, kH); __shared__ q_qs[1][k_blocks][8], q_d[1][k_blocks], q_sum; tid/lane/warp; sb = lane>>2; g = lane&3; sb_base = lane & ~3; grid_x = gridDim.x; stride = k_warps·grid_x; task0 = warp·grid_x + blockIdx.x; slot = task0 & (k_topk−1); pol = l2::policy<E>(); pdl_wait(); e = pdl_load_dep_i32(idx + slot); ebase = e ≥ 0 ? e·(2kI) : 0; gate_row(col) = split ? ebase + col : ebase + 2col; up_row(col) = split ? ebase + kI + col : ebase + 2col + 1; quantize_q8_1_coop<256, 1, kH, k_need_sum>(x, 1, q_qs, q_d, q_sum); __syncthreads(); e < 0 → lane == 0: по task: out[slot·kI + (task>>3)] = 0; pdl_trigger; return; warp_sum(v) = shfl_xor-сумма (off = 16..1); цикл task < k_total_tasks шаг stride (`#pragma unroll 1`): col = task>>3; r_gate = load_sb256_raw_4l<k_fmt, E>(w + gate_row(col)·k_rb, sb, g, pol); dg = warp_sum(dot_sb256_4l_smem(…)); r_up аналогично по up_row(col); du; lane == 0 → out[slot·kI + col] = f32_to_bf16_bits(swiglu_act<k_softcap>(dg, du)); pdl_trigger.

### Декодирование half-row
- **`DecodedHalfRow<k_fmt>`** — `{int32 w[8]; float d; float mn}`.
- **`decode_sb_lane<k_fmt>(sw, sb, l8)`** — iq4_xs: blk = sw + sb·34; hx/hy = blk[0]/blk[1]; d = f16(hx & 0xFFFF); sh = hx>>16; ls = ((hy >> 4l8) & 0xF) | ((sh >> 2l8) & 3)<<4); dec.d = d·(ls − 32); q01 = uint2 @ blk + 2 + 4l8; q23 = uint2 @ blk + 4 + 4l8; dec.w[0..3] = iq4nl_decode4_nibbles(q01.x/y & 0x0F0F0F0F); dec.w[4..7] = iq4nl_decode4_nibbles((q01.x/y >> 4) & …); q4_k/q5_k: k_blk_words = q5_k ? 44 : 36; k_qs_off = q5_k ? 12 : 4; blk = sw + sb·k_blk_words; hdr = uint4 @ blk; dm = half2(hdr.x); s = l8>>1; p = l8&1; sc/mn: s < 2 → sh = 16s + 8p; sc = (hdr.y>>sh)&63; mn = (hdr.z>>sh)&63; иначе sh = 16(s−2) + 8p; sc = (hdr.w>>sh)&0xF | ((hdr.y>>(sh+6))&3)<<4; mn = (hdr.w>>(sh+4))&0xF | ((hdr.z>>(sh+6))&3)<<4; dec.d = dm.x·sc; dec.mn = dm.y·mn; qa/qb = uint4 @ blk + k_qs_off + 8s / +8s+4; shn = 4p; w0..w7 = (qa.x/y/z/w, qb.x/y/z/w >> shn) & 0x0F0F0F0F; q5_k → qh_a/qh_b = uint4 @ blk+4/blk+8; w0..w7 |= q5k_hi_bit(qh_a.x/y/z/w | qh_b.x/y/z/w, l8); dec.w[j] = (int32)w_j; q6_k: blk_bytes = (uint8*)sw + sb·sizeof(BlockQ6_K); odd = (sb&1) != 0; b32 = (uint32*)(odd ? blk_bytes − 2 : blk_bytes); read_u32(i) = !odd ? b32[i] : prmt(b32[i], b32[i+1], 0x5432); half = l8>>2; q_idx = l8&3; ql_base = half·16 + ((q_idx&1) ? 8 : 0); qh_base = 32 + half·8; по j < 8: ql = read_u32(ql_base + j); qh = read_u32(qh_base + j); lo = (q_idx ≥ 2) ? (ql>>4)&0x0F0F0F0F : ql&…; dec.w[j] = (int32)q6_sub32_u32(lo | q6k_hi2_bits(qh, q_idx)); d = f16(uint16 @ blk_bytes + 208); dec.d = d·(int8)blk_bytes[192 + 2·l8]; dec.mn = d·(int8)blk_bytes[192 + 2·l8 + 1].
- **`dot_half_lane<k_fmt>(dec, xlo, xhi, xd, xsum)`** — q6_k: dp0 = dp4a-цепочка по dec.w[0..3]/xlo; dp1 по dec.w[4..7]/xhi; return xd·fmaf(dec.d, dp0, dec.mn·dp1); iq4_xs: dp по всем 8; return (dec.d·xd)·dp; иначе (q4_k/q5_k): dp по всем 8; return xd·fmaf(dec.d, dp, −dec.mn·xsum).

### Multi-M ядро (cp.async)
- **`k_up_cpasync_warps<k_fmt>`** — q5_k/q6_k → 16; иначе 20.
- **`moe_up_q8_multi_cpasync_kernel<kH, kI, kExperts, k_fmt, k_split, k_softcap, E>(x, idx, w, m, out)`** — `__launch_bounds__(k_up_cpasync_warps·32, 2)`; static_assert kH == 2048; k_blocks = kH/32; k_rb; k_sw_words = k_rb/4; k_full_passes = k_rb/512; k_tail = (k_rb % 512)/16; __shared__ q_qs[k_max_m][132] (int4), q_d[k_max_m][k_blocks], q_sum, s_w[k_warps][k_sw_words] (alignas 16), s_gate[k_warps][k_max_m], uexp[k_topk·k_max_m], umask[k_topk·k_max_m], nuniq; tid/lane/warp; sb_a = lane>>3; sb_b = 4 + sb_a; l8 = lane&7; pdl_wait(); warp == 0 → compact_unique_warp0<kExperts>(idx, m·k_topk, uexp, umask, &nuniq, first_lo_slot = s_w[0], hi_for_lo = s_w[1]); __syncthreads(); total_tasks = nuniq·kI; ncta = gridDim.x; cid = blockIdx.x; stride = ncta·k_warps; **task_for_round(base)**: rem = total_tasks − base; rem ≥ stride → base + cid·k_warps + warp; per_cta = rem/ncta; extra = rem − per_cta·ncta; cta_cnt = per_cta + (cid < extra ? 1 : 0); warp ≥ cta_cnt → total_tasks; иначе base + cid·per_cta + (cid < extra ? cid : extra) + warp; **cp_async_row(row_idx)**: pol = l2::policy<E>(); src = w + row_idx·k_rb; dst = s_w[warp]; по pass < k_full_passes: l2::cp_async16<E>(dst + pass·512 + lane·16, src + …, pol); k_tail > 0 → lane < k_tail → cp_async16(dst + k_full_passes·512 + lane·16, …); cp_async_commit; gate_row(task): u = task/kI; col = task − u·kI; ebase = uexp[u]·2kI; split ? ebase + col : ebase + 2col; task = task_for_round(0); task < total_tasks → cp_async_row(gate_row(task)); квантование x: grp = tid>>2; t = tid&3; gmask = 0xF << ((tid&31) & ~3); total = m·k_blocks; по bi = grp..total шаг k_warps·8: mi = bi/k_blocks; b = bi − mi·k_blocks; v = pdl_load_gpu_relaxed_u4(x + mi·kH + b·32 + t·8); vm = hmax2(habs2(v.x/v.y)) vs (v.z/v.w); fm = bfloat1622float2(vm); amax = fmax(fm.x, fm.y); amax = shfl_xor(gmask, 2/1)-макс; d = amax·(1/127); inv_d = amax > 0 ? 127·frcp_rn(amax) : 0; f0..f3 = bfloat1622float2(v.x/y/z/w); q0/q1 = f32x4_to_i8x4(f, inv_d); peer0/peer1 = shfl_xor(gmask, q0/q1, 1); (t&1) == 0 → q_qs[mi][(t>>1)·68 + b] = int4(q0, q1, peer0, peer1); k_need_sum → sq = dp4a(q0, 0x01010101, dp4a(q1, …)); sq += shfl_xor(gmask, 2/1); t == 0 → q_sum.v[mi][b] = (int16)sq; t == 0 → q_d[mi][b] = d; __syncthreads; warp_sum; цикл base = 0, task < total_tasks шаг stride: u = task/kI; col; ebase; ur = split ? ebase + kI + col : ebase + 2col + 1; mask = umask[u]; cp_async_wait<0>; __syncwarp; ga = decode_sb_lane<k_fmt>(s_w[warp], sb_a, l8); gb = decode_sb_lane(…, sb_b, l8); __syncwarp; cp_async_row(ur); m_rem = mask; по mi из __ffsll-байтов mask (сброс 0xFF-байта): acc = dot_half_lane(ga, q_qs[mi][lane], q_qs[mi][68+lane], q_d[mi][lane], q_sum[mi][lane]); acc += dot_half_lane(gb, q_qs[mi][32+lane], q_qs[mi][100+lane], q_d[mi][32+lane], …); dg = warp_sum(acc); lane == 0 → s_gate[warp][mi] = dg; cp_async_wait<0>; __syncwarp; ua/ub = decode_sb_lane(ua по s_w[warp] для up-строки); __syncwarp; next_base = base + stride; next_task = next_base < total_tasks ? task_for_round(next_base) : total_tasks; next_task < total_tasks → cp_async_row(gate_row(next_task)); по mi из mask: acc = dot_half_lane(ua/ub …); du = warp_sum(acc); lane == 0 → bits = f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][mi], du)); km = (mask >> 8mi) & 0xFF; по k из __ffs(km)−1 (km &= km−1): out[(mi·k_topk + k)·kI + col] = bits; task = next_task; pdl_trigger.

### Лончер/API
- **`launch_up_q8_multi_cpasync<kH, kI, kExperts, k_fmt, k_split, k_softcap, E>(x_bf16, idx, w, m, policy, enable_pdl, out_bf16, stream)`** — k_fn = moe_up_q8_multi_cpasync_kernel<…>; set_smem_carveout_once(k_fn, 100); k_warps = k_up_cpasync_warps<k_fmt>; sms = policy.sms > 0 ? policy.sms : 128; max_tasks = m·k_topk·kI; grid_x = min(sms·2, ceil(max_tasks/k_warps)); CUDA_CHECK(pdl_launch(k_fn, dim3(grid_x), dim3(k_warps·32), 0, stream, enable_pdl, x, idx, w, m, out)).
- **`up_kquant(x_bf16, m, idx, expert, out_bf16, policy, split, softcap, evict_first, enable_pdl, stream)`** — k_h = 2048; k_i = 512; k_experts = 256; w = expert.w13; dispatch_fmt по expert.w13_format (iq4_xs/q4_k/q5_k/q6_k → integral_constant; иначе SEPPIA_UNREACHABLE); for_bools(split, softcap, evict_first): k_e = evict_c ? l2::Evict::first : none; m == 1 → grid_x = pick_persistent_grid(k_topk·k_i, 8, policy.sms, q6_k ? 2 : 3); CUDA_CHECK(pdl_launch(moe_up_q8_m1_fast_kernel<k_h, k_i, k_f, k_sp, k_sc, k_e>, dim3(grid_x), dim3(256), 0, stream, enable_pdl, x, idx, w, out)); иначе launch_up_q8_multi_cpasync<k_h, k_i, k_experts, k_f, k_sp, k_sc, k_e>(…).

## src/kernels/moe/down_kquant.cu (891 строк)

Down-projection (inter→hidden) с k-квантами (iq4_xs/q4_k/q5_k/q6_k) и int8-квантованными активациями; specialized под kI = 512, kH = 2048, top-k = 8, 256 экспертов. `seppia::kernels::moe::detail`. Использует `kquant_down_codec.cuh` (load_sb256_raw_8l/decode_sb256_8l/dot_* /load_wts_and_compact_warp0/apply_down_epilogue*/finish_down_16r_tile/launch_quantize_q8_mma_u4 — задокументированы там).

### Квантование активаций
- **`quantize_q8_1_global_kernel<kCols, kNeedSum>(src, rows, dst)`** — `__launch_bounds__(64, 8)`; k_blocks = kCols/32; r = blockIdx.x; r ≥ rows → return; tid; grp = tid>>2; t = tid&3; gmask = 0xF << ((tid&31) & ~3); pdl_wait(); по b = grp..k_blocks шаг 16: v = pdl_load_gpu_relaxed_u4(src + r·kCols + b·32 + t·8); vm = hmax2(habs2(v.x/v.y)) vs (v.z/v.w); fm = bfloat1622float2(vm); amax = fmax; amax = shfl_xor(gmask, 2/1)-макс; d = amax·(1/127); inv_d = amax > 0 ? 127·frcp_rn(amax) : 0; f0..f3 = bfloat1622float2(v.x/y/z/w); q0/q1 = f32x4_to_i8x4(f, inv_d); blk = dst + r·k_blocks + b; blk->qs[2t]/[2t+1] = q0/q1; kNeedSum → sq = dp4a(q0/q1, 0x01010101); sq += shfl_xor(gmask, 2/1); t == 0 → blk->sum = sq; t == 0 → blk->d = d; pdl_trigger.

### M=1 direct kernel
- **`moe_down_kquant_m1_direct_kernel<kH, kI, k_fmt, E, kWarpsPerRow>(act, idx, wts, w, conv_w, conv_state, out, conv_hist)`** — `__launch_bounds__(64·kWarpsPerRow, (q4_k ? 16 : 12)/kWarpsPerRow)`; static_assert kI == 512, k_topk == 8, kWarpsPerRow ∈ {1, 2}; k_rows = 2; k_steps = 4/kWarpsPerRow; k_rb = expert_row_bytes(k_fmt, kI); tid/lane/warp; row_local = kWarpsPerRow == 1 ? warp : warp&1; slot_grp = kWarpsPerRow == 1 ? 0 : warp>>1; hw = lane>>4; l16 = lane&15; sb = l16>>3; l8 = l16&7; sb_base = lane & ~7; row_i = blockIdx.x·k_rows + row_local; row_off; pol = l2::policy<E>; **load_slot(slot, out_e)**: out_e = __ldg(idx + slot); out_e < 0 → Sb256Raw8L{}; иначе row = out_e·kH + row_off; return load_sb256_raw_8l<k_fmt, E>(w + row·k_rb, sb, l8, pol); hmask = hw ? 0xFFFF0000 : 0x0000FFFF; nxt_e = −1; nxt = load_slot(slot_grp·2k_steps + hw, nxt_e); pdl_wait(); acc = 0; по step < k_steps (`#pragma unroll`): slot = slot_grp·2k_steps + 2step + hw; cur_e = nxt_e; cur = nxt; step+1 < k_steps → nxt = load_slot(slot + 2, nxt_e); dot = 0; cur_e ≥ 0 → dec = decode_sb256_8l(cur, l8, sb_base, hmask); dot = dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act + slot·kI); dot += shfl_xor(8/4/2/1); l16 == 0 && cur_e ≥ 0 → acc = fadd_rn(acc, fmul_rn(__ldg(wts + slot), round_bf16(dot))); acc = fadd_rn(acc, shfl_xor(acc, 16)); kWarpsPerRow == 1 → lane == 0 → apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist); иначе __shared__ s_row[k_rows]; slot_grp == 1 && lane == 0 → s_row[row_local] = acc; __syncthreads; slot_grp == 0 && lane == 0 → acc = fadd_rn(acc, s_row[row_local]); apply_down_epilogue_m1; pdl_trigger.

### M=1 SMEM-квант ядро
- **`moe_down_q8_m1_fast_kernel<kH, kI, k_fmt, E>(act, idx, wts, w, conv_w, conv_state, out, conv_hist)`** — `__launch_bounds__(256, q6_k ? 3 : 4)`; static_assert kI == 512; k_rows = 8; k_blocks = kI/32; k_need_sum; k_rb; __shared__ q_qs[k_topk][k_blocks][8], q_d[k_topk][k_blocks], q_sum, s_idx[k_topk], s_wts[k_topk]; tid/lane/warp/hw/l16/sb/l8/sb_base; tile = blockIdx.x; pol; row_off = tile·k_rows + warp; pdl_wait(); tid < k_topk → s_idx[tid] = pdl_load_gpu_relaxed_i32(idx + tid); s_wts[tid] = pdl_load_gpu_relaxed_f32(wts + tid); quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum); __syncthreads(); hmask; acc = 0; цикл step < 4 (`#pragma unroll 1`): slot = 2step + hw; e = s_idx[slot]; dot = 0; e ≥ 0 → row = e·kH + row_off; raw = load_sb256_raw_8l<k_fmt, E>(w + row·k_rb, sb, l8, pol); dec = decode_sb256_8l(raw, l8, sb_base, hmask); dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]); dot += shfl_xor(8/4/2/1); l16 == 0 && e ≥ 0 → acc = fadd_rn(acc, fmul_rn(s_wts[slot], round_bf16(dot))); acc = fadd_rn(acc, shfl_xor(acc, 16)); pdl_trigger; lane == 0 → apply_down_epilogue_m1<kH>(row_off, round_bf16(acc), …).

### Multi-M prequant ядро
- **`moe_down_q8_multi_preq_kernel<kH, kI, kExperts, k_fmt, Tree, E>(q_act, idx, wts, w, m, conv_w, conv_state, out, conv_hist, tree_mask)`** — `__launch_bounds__(256, 4)`; static_assert kI == 512; k_rows = 4; k_blocks = kI/32; k_max_slots = k_topk·k_max_m; k_rb; __shared__ uexp[k_max_slots], umask[k_max_slots], swts[k_max_slots], first_lo_slot[kExperts], hi_for_lo[32], nuniq, wred[2][k_max_m][k_rows], sbuf[k_max_m][k_rows]; lane/warp; r_in_blk = warp&3; wgrp = warp>>2; hw/l16/sb/l8/sb_base; tile = blockIdx.x; nslots = m·k_topk; pol; warp == 0 → load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq, first_lo_slot, hi_for_lo); pdl_wait; __syncthreads; u_count = nuniq; row_off = tile·k_rows + r_in_blk; load_u(u): row = uexp[u]·kH + row_off; return load_sb256_raw_8l(…); acc[k_max_m] = 0; hmask; u0 = wgrp·2 + hw; nxt{}; u0 < u_count → nxt = load_u(u0); цикл u = u0..u_count шаг 4 (`#pragma unroll 1`): cur = nxt; u + 4 < u_count → nxt = load_u(u + 4); dec = decode_sb256_8l(cur, …); mask = umask[u]; по mi < k_max_m: km = mi < m ? (mask >> 8mi) & 0xFF : 0; по k из __ffs(km)−1 (km &= km−1): sl = mi·k_topk + k; dot = dot_sb256_8l_global<k_fmt>(dec, sb, l8, q_act + sl·k_blocks); dot += shfl_xor(hmask, 8/4/2/1); l16 == 0 → acc[mi] = fadd_rn(acc[mi], fmul_rn(swts[sl], round_bf16(dot))); по mi: acc[mi] = fadd_rn(acc[mi], shfl_xor(acc[mi], 16)); lane == 0 → wred[wgrp][mi][r_in_blk] = acc[mi]; __syncthreads; pdl_trigger; !Tree && conv_w == null → threadIdx.x < k_rows·m: r = tid&3; mi = tid>>2; out[mi·kH + tile·k_rows + r] = round_bf16(fadd_rn(wred[0][mi][r], wred[1][mi][r])); return; иначе tid < k_rows·m → sbuf[mi][r] = round_bf16(wred[0]+wred[1]); __syncthreads; apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask).

### Multi-M fused-квант ядро
- **`moe_down_q8_multi_kernel<kH, kI, kExperts, k_fmt, Tree, E>(act, idx, wts, w, m, conv_w, conv_state, out, conv_hist, tree_mask)`** — `__launch_bounds__(128, 2)`; static_assert kI == 512; k_rows = 8; k_blocks; k_max_slots; k_need_sum; k_rb; __shared__ union sm { {q_qs[k_max_slots][k_blocks][8], q_d[k_max_slots][k_blocks], q_sum} q; {pbuf[2][k_max_m][k_rows], sbuf[k_max_m][k_rows]} epi; }; uexp/umask/swts/first_lo_slot/hi_for_lo/nuniq; lane/warp; r_grp = warp&1; p = warp>>1; r_in_w = lane>>3; sb = (lane>>2)&1; g = lane&3; sb_base = lane & ~3; b0 = sb·8 + 2g; b1 = b0 + 1; tile; nslots; pol; warp == 0 → load_wts_and_compact_warp0; pdl_wait; quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, sm.q.q_qs, sm.q.q_d, sm.q.q_sum); __syncthreads; u_count; acc[k_max_m] = 0; цикл u = p..u_count шаг 2 (`#pragma unroll 1`): e = uexp[u]; mask = umask[u]; row = e·kH + tile·k_rows + r_grp·4 + r_in_w; wl = load_sb256_lane<k_fmt, E>(w + row·k_rb, sb, g, sb_base, pol); по mi < k_max_m: km = (mask >> 8mi) & 0xFF (mi < m); по k: sl = mi·k_topk + k; dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(wl, b0, b1, sm.q.q_qs[sl], sm.q.q_d[sl], sm.q.q_sum.v[…]); dot += shfl_xor(4/2/1); acc[mi] = fadd_rn(acc[mi], fmul_rn(swts[sl], round_bf16(dot))); __syncthreads; (lane&7) == 0 → r = r_grp·4 + r_in_w; по mi: sm.epi.pbuf[p][mi][r] = acc[mi]; __syncthreads; pdl_trigger; tid < k_rows·m → r = tid & (k_rows−1); mi = tid>>3; sm.epi.sbuf[mi][r] = round_bf16(fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r])); __syncthreads; apply_down_epilogue<k_rows, Tree, kH>(tile, m, sm.epi.sbuf, …).

### S8 sub-block MMA ядро
- **`read_smem_u32_even(base, off)`** — u32p = (uint32*)(base + (off & ~3)); (off & 2) ? __byte_perm(u32p[0], u32p[1], 0x5432) : u32p[0].
- **`k_s8_sb_u4<kF>`** — q5_k → 11; q6_k → 14; иначе 9.
- **`moe_down_kquant_s8_sb_db_kernel<kH, kI, kExperts, kF, Tree, SplitU, E>(q8_qs, q8_ds, idx, wts, w, m, conv_w, conv_state, out, conv_hist, tree_mask, split_partial, split_counters)`** — `__launch_bounds__(128, q6_k ? 3 : 4)`; static_assert kI == 512; kF ∈ {q4_k, q5_k, q6_k, iq4_xs}; k_warps = 4; k_rows = 16; k_max_slots; k_rb; k_u4_sb = k_s8_sb_u4<kF>; k_sb_u4 = k_rows·k_u4_sb; k_full_cp = k_sb_u4/32; k_rem_cp = k_sb_u4 − k_full_cp·32; k_n_cp = k_full_cp + (k_rem_cp > 0); __shared__ uexp/umask/swts/nuniq/wred[k_warps][k_max_m][k_rows]/sbuf/s_w[k_warps][2][k_sb_u4] (uint4, alignas 16); tid/warp/lane; g = lane>>2; t = lane&3; tile = blockIdx.x; sp = SplitU ? blockIdx.y : 0; nslots; pol; warp == 0 → first_lo_slot = (uint8*)s_w[0][0]; hi_for_lo = (uint32*)s_w[0][0] + kExperts/4; load_wts_and_compact_warp0<kExperts>(…); pdl_wait; __syncthreads; u_count = nuniq; tile_row = tile·k_rows; r_cp[k_n_cp]/o_cp[k_n_cp]: lin = i·32 + lane; r_cp = lin/k_u4_sb; o_cp = lin − r_cp·k_u4_sb; **issue_sb(u, sb, st)**: row_base = uexp[u]·kH + tile_row; q6_k → sb_off = sb·sizeof(BlockQ6_K); по i < k_full_cp: lin = i·32 + lane; roff = (row_base + r_cp[i])·k_rb + sb_off; aligned = roff & ~15; l2::cp_async16<E>(&s_w[warp][st][lin], w + aligned + o_cp[i]·16, pol); иначе sb_off = iq4_xs ? sb·128 : sb·(k_rb/2); rp = w + row_base·k_rb + sb_off; по i < k_full_cp: cp_async16(&s_w[warp][st][lin], rp + r_cp[i]·k_rb + o_cp[i]·16); k_rem_cp > 0 → lane < k_rem_cp → cp_async16(lin = k_full_cp·32 + lane); cp_async_commit; col0 = 2t; col1 = 2t+1; out_r0[2]/out_r1[2] = 0; u_start = warp + sp·k_warps; u_step = SplitU ? 2·k_warps : k_warps; u_start < u_count → issue_sb(u_start, 0, 0); цикл u = u_start..u_count шаг u_step (`#pragma unroll 1`): issue_sb(u, 1, 1); cp_async_wait<1>; __syncwarp; mask = umask[u]; m_g = (mask >> 8g) & 0xFF; sl_g = (g < m && m_g != 0) ? g·k_topk + __ffs(m_g)−1 : −1; m_c0/m_c1 по col0/col1; sl_c0/sl_c1; acc[4] = 0; **run_sb(sb, st)**: b0 = &s_w[warp][st][g·k_u4_sb]; b1 = &s_w[warp][st][(g+8)·k_u4_sb]; q4_k/q5_k → h0/h1 = b0[0]/b1[0]; dm0/dm1 = half22float2(h0.x/h1.x); qh0/qh1 = (uint32*)(b0+1)/(b1+1); q0/q1 = (uint32*)(b0 + (q5_k ? 3 : 1))/(b1 + …); по grp < 4: w0_lo = q0_u32[grp·8 + t]; w0_hi = q0_u32[grp·8 + 4 + t]; w1_lo/w1_hi; **do_sub(sidx, shift)**: sub_global = sb·8 + sidx; a_op[4] = {(w0_lo>>shift)&0x0F0F0F0F, (w1_lo>>shift)&…, (w0_hi>>shift)&…, (w1_hi>>shift)&…}; q5_k → a_op[0..3] |= q5k_hi_bit(qh0/qh1_u32[t/4+t], sidx); x0/x1 = sl_g ≥ 0 ? __ldg(q8_qs + (sl_g·16 + sub_global)·8 + t/+4+t) : 0; d_int[4] = {0}; mma_m16n8k32_s8(d_int, a_op, x0, x1); decode_q4k_subblock(h0/h1, sidx, dm0/dm1, d0/d1, mn0/mn1); xd0/xd1 = sl_c0/sl_c1 ≥ 0 ? __ldg(q8_ds + sl_c·16 + sub_global) : (0,0); acc[0] = fmaf(d0·xd0.x, d_int[0], fmaf(mn0, xd0.y, acc[0])); acc[1] — d0·xd1.x/d_int[1]/mn0·xd1.y; acc[2] — d1·xd0.x/d_int[2]/mn1·xd0.y; acc[3] — d1·xd1.x/d_int[3]/mn1·xd1.y; do_sub(2grp, 0); do_sub(2grp+1, 4); iq4_xs → w_off = sb·2; blk0/blk1 = (uint32*)b0/b1 + w_off; hx0/hy0/hx1/hy1 = blk[0]/blk[1]; d0_sup/d1_sup = f16(hx & 0xFFFF); sh0/sh1 = hx>>16; по sidx < 8: sub_global; w0/w1 = blk[2 + sidx·4 + t]; a_op[4] = iq4nl_decode4_nibbles(w0/w1 & 0x0F0F0F0F, (w>>4) & …); x0/x1; mma_m16n8k32_s8(d_int, a_op, x0, x1); ls0/ls1 = ((hy >> 4sidx) & 0xF) | ((sh >> 2sidx) & 3)<<4); d0/d1 = d_sup·(ls − 32); xd0/xd1; acc[0..3] = fmaf(d·xd.x, d_int, acc); иначе (q6_k): row_base; sb_off = sb·sizeof(BlockQ6_K); lead0/lead1 = ((row_base + g/+8)·k_rb + sb_off) & 15; p0_base/p1_base = (uint8*)b0/b1; d0/d1 = f16(uint16 @ p + lead + 208); sc0_p/sc1_p = (int8*)(p + lead + 192); по sidx < 8: half = sidx>>2; q_idx = sidx&3; ql_off = half·64 + ((q_idx&1) ? 32 : 0); qh_off = 128 + half·32; sh = (q_idx ≥ 2) ? 4 : 0; ql0_lo/ql0_hi/qh0_lo/qh0_hi = read_smem_u32_even(p0_base, lead0 + ql/qh_off (+16) + t·4); ql1/qh1 аналогично; a0..a3 = q6_sub32_u32(((ql>>sh)&0x0F0F0F0F) | q6k_hi2_bits(qh, q_idx)); x0/x1; s_lo[4]: a_lo = {a0, a1, 0, 0}; mma_m16n8k32_s8(s_lo, a_lo, x0, 0); s_hi[4]: a_hi = {0, 0, a2, a3}; mma(s_hi, a_hi, 0, x1); sc0_lo/hi = d0·sc0_p[2sidx/2sidx+1]; sc1_lo/hi = d1·sc1_p[…]; xd0/xd1; acc[0] = fmaf(xd0.x, fmaf(sc0_lo, s_lo[0], sc0_hi·s_hi[0]), acc[0]); acc[1..3] аналогично; run_sb(0, 0); __syncwarp; next_u = u + u_step; next_u < u_count → issue_sb(next_u, 0, 0) + cp_async_wait<1> иначе cp_async_wait<0>; __syncwarp; run_sb(1, 1); __syncwarp; sl_c0 ≥ 0 → w0 = swts[sl_c0]; out_r0[0] = fadd_rn(out_r0[0], fmul_rn(w0, round_bf16(acc[0]))); out_r1[0] = …(acc[2]); sl_c1 ≥ 0 → out_r0[1]/out_r1[1] = …(acc[1]/acc[3]); wred[warp][col0][g] = out_r0[0]; wred[warp][col1][g] = out_r0[1]; wred[warp][col0][g+8] = out_r1[0]; wred[warp][col1][g+8] = out_r1[1]; __syncthreads; finish_down_16r_tile<kH, k_warps, Tree, SplitU>(tile, sp, tid, m, wred, sbuf, split_partial, split_counters, conv_w, conv_state, out, conv_hist, tree_mask).

### Диспетчер
- **`launch_down_q4_fast<kH, kI, kExperts, kF, kE>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask, ws, policy, use_tree, enable_pdl, stream)`** — w = expert.w2; m == 1: q4_k/q5_k/q6_k → use_2w = (kH/2) < policy.sms·8; dispatch_bool(use_2w) → k_wpr = 2/1; CUDA_CHECK(pdl_launch(moe_down_kquant_m1_direct_kernel<kH, kI, kF, kE, k_wpr>, dim3(kH/2), dim3(64·k_wpr), 0, stream, false, act, idx, wts, w, conv_w, conv_state, out, conv_hist)); иначе moe_down_q8_m1_fast_kernel<kH, kI, kF, kE>, dim3(kH/8), dim3(256), pdl = enable_pdl; m ≥ 4 && policy.cc ≥ 80 && is_kquant_fast_format(kF) → nslots; total_blks = nslots·(kI/32); qs_bytes = align_up(total_blks·8·4, 256); ds_bytes = total_blks·sizeof(float2); q8_total = align_up(qs + ds, 256); split_u_bytes = decode_split_u_bytes(kH); cnt_need = down_tiles(kH)·4; want_split_u = policy.sms > down_tiles(kH) && ws.counters && ws.counter_bytes ≥ cnt_need; use_s8_sb = ws.scratch && ws.scratch_bytes ≥ qs + ds; use_s8_sb → q8_qs = (uint32*)ws.scratch; q8_ds = (float2*)(scratch + qs_bytes); split_u = want_split_u && scratch_bytes ≥ q8_total + split_u_bytes; split_p = split_u ? (float*)(scratch + q8_total) : null; launch_quantize_q8_mma_u4(act, nslots, kI, q8_qs, q8_ds, enable_pdl, stream); for_bools(tree, split_u) → k_fn = moe_down_kquant_s8_sb_db_kernel<kH, kI, kExperts, kF, tree, split_u, kE>; set_smem_carveout_once(k_fn, 100); CUDA_CHECK(pdl_launch(k_fn, dim3(kH/16, split_u ? 2 : 1), dim3(128), 0, stream, false, q8_qs, q8_ds, idx, wts, w, m, conv_w, conv_state, out, conv_hist, active_tree_mask, split_p, ws.counters)); return; иначе dispatch_bool(use_tree) → moe_down_q8_multi_kernel, dim3(kH/8), dim3(128); иначе (мало слотов/старый cc): q8_bytes = nslots·(kI/32)·sizeof(Q8Block); ws.scratch ≥ q8_bytes → q_act = (Q8Block*)ws.scratch; CUDA_CHECK(pdl_launch(quantize_q8_1_global_kernel<kI, k_q8_needs_sum<kF>>, dim3(nslots), dim3(64), 0, stream, enable_pdl, act, nslots, q_act)); dispatch_bool(use_tree) → moe_down_q8_multi_preq_kernel, dim3(kH/4), dim3(256), pdl = false; иначе (нет scratch) dispatch_bool(use_tree) → moe_down_q8_multi_kernel, dim3(kH/8), dim3(128).
- **`down_kquant(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask, ws, policy, use_tree, evict_first, enable_pdl, stream)`** — k_h = 2048; k_i = 512; k_experts = 256; dispatch_fmt по expert.w2_format (iq4_xs/q4_k/q5_k/q6_k; иначе SEPPIA_UNREACHABLE); dispatch_evict(evict_first) → launch_down_q4_fast<k_h, k_i, k_experts, fmt, evict>.

## src/kernels/moe/exl3_decode.cu (1031 строка)

EXL3 (MCM/pack-quant) decode-пайплайн MoE: группировка слотов по экспертам + Hadamard-вращение входов + fused gate/up (K-бит веса, f16 MMA) + fused down + редукция слотов. `seppia::kernels::moe`. Использует `exl3_device.cuh` (smem_decode_mcg/tile_words/k_had_scale/fwht128) и `moe/common.cuh`.

### Константы/структуры
- `k_exl3_moe_max_counters = 2048`; `k_exl3_dec_m = 16`.
- **`Exl3V2Layout`** — `{wave_rows, sk_up, num_counters, uids_bytes, ucnt_bytes, mem_bytes, cnt_bytes, xh0_bytes, xh1_bytes, z_up_sep_bytes, z_bytes, total_bytes}`.
- **`Exl3V2Scratch`** — `{uids, ucount, members, counters (int*), xh0, xh1 (__half*), z_up, z (float*)}`.
- **`select_sk_up(m, p_count, hidden, inter, shared_suh = true)`** — n_nb_up = inter>>7; k_unit = shared_suh ? hidden>>5 : hidden>>7; sk = m == 1 ? 8 : (m ≤ 3 ? 2 : 1); while (sk > 1 && (k_unit % sk != 0 || p_count·n_nb_up > 2048)) sk >>= 1; return sk.
- **`plan_v2_layout(m, shape)`** — wave_rows = min(m, max(1, k_exl3_v2_wave_slots/top_k)); wave_p = wave_rows·top_k; p_count = m·top_k; sk_up = select_sk_up(wave_rows, wave_p, …); num_counters = sk_up > 1 ? wave_p·(inter>>7) : 0; uids_bytes = align_up(wave_p·4, 256); ucnt_bytes = 256; mem_bytes = align_up(wave_p·16·4, 256); cnt_bytes = num_counters > 0 ? align_up(num_counters·4, 256) : 0; xh0_bytes = align_up(wave_rows·hidden·2, 256); xh1_bytes = align_up(wave_p·inter·2, 256); z_up_bytes = sk_up > 1 ? wave_p·2·sk_up·inter·4 : 0; z_dn_bytes = p_count·hidden·4; multi_wave = m > wave_rows; multi_wave && z_up > 0 → z_up_sep = align_up(z_up, 256); z = align_up(z_dn, 256); иначе z_up_sep = 0; z = align_up(max(z_up, z_dn), 256); total = сумма.
- **`bind_v2_scratch(ws, ws_bytes, l)`** — SEPPIA_CHECK(ws && ws_bytes ≥ total, "moe::exl3_up_down_slots: workspace smaller than exl3_v2_scratch_bytes"); последовательно режет: uids, ucount, members, counters, xh0, xh1, z_up_sep (опц.), z; z_up = z_up_sep ? z_up_sep : z.

### Ядро 1: группировка + Hadamard
- **`exl3_moe_group_rot_kernel<MaskWords, ChunkCap>(pick, p_count, experts, uids, ucount, members, x, w13_suh, xh0, m, hidden, rot_ctas_per_row, counters, num_counters)`** — `__launch_bounds__(256)`; static_assert MaskWords ∈ {1,2,4}, ChunkCap ∈ {8, k_exl3_dec_m}; blockIdx.x == 0: __shared__ sh_pick[k_exl3_v2_wave_slots], warp_tot[8]; tid < p_count → sh_pick[tid] = (e ≥ 0 && e < experts) ? e : −1; __syncthreads; my_exp = tid < p_count ? sh_pick[tid] : −1; is_leader = my_exp ≥ 0; по j < tid: sh_pick[j] == my_exp → is_leader = false; is_leader → по j = tid..p_count: совпадение → bit = 1 << (j&31); MaskWords 1 → w0 |= bit; 2 → j < 32 ? w0 : w1; 4 → word = j>>5 по w0..w3; ++cnt; used_chunks = is_leader ? ((ChunkCap == 8) ? (cnt+7)>>3 : (cnt+15)>>4) : 0; lane/warp; inc = used_chunks; shfl_up-префикс (o = 1..16); lane == 31 → warp_tot[warp] = inc; __syncthreads; warp == 0 → v = lane < 8 ? warp_tot[lane] : 0; shfl_up-префикс по 8; lane < 8 → warp_tot[lane] = s − v; lane == 7 → ucount[0] = s; __syncthreads; is_leader → place = warp_tot[warp] + inc − used_chunks; uids[place] = my_exp; emit_word(mw, base_idx): по битам __ffs: chunk_pos == ChunkCap → ++place; uids[place] = my_exp; chunk_pos = 0; members[place·16 + chunk_pos++] = base_idx + bit; emit_word(w0, 0); MaskWords ≥ 2 → emit_word(w1, 32); ≥ 4 → w2/64, w3/96; chunk_pos < ChunkCap → members[place·16 + chunk_pos] = −1; по i = tid..num_counters шаг 256: counters[i] = 0; return. Иначе: r_idx = blockIdx.x − 1; row = r_idx/rot_ctas_per_row; cta_in_row = r_idx − row·rot_ctas_per_row; blk = cta_in_row·8 + (tid>>5); lane; row ≥ m || blk·128 ≥ hidden → return; k = blk·128 + 4·lane; v[4]/s[4]; load_bf16x4(x + row·hidden + k, v); load_f16x4(w13_suh + k, s); v[j] *= s[j]; fwht128(v, lane); v[j] *= k_had_scale; store_f16x4(xh0 + row·hidden + k, v).
- **`launch_group_rot<ChunkCap>(idx, p_count, experts, sc, x_ptr, w13_suh, m, hidden, rot_ctas_per_row, num_counters, grid, stream)`** — p_count ≤ 32 → <1, ≤ 64 → <2>, иначе <4>; exl3_moe_group_rot_kernel<<<grid, 256, 0, stream>>>; CUDA_CHECK.

### Ядро 2: gate/up fused
- **`MoeV2GateUpArgs`** — `{w13 (uint32*), w13_suh, w13_svh, w2_suh (__half*), x_bf16, xh0, xh1, out_bf16, z (float*), counters (int*), uids, ucount, members, p_count, top_k, hidden, inter, sk, act_clamp}`.
- **`k2_finish_slot<Nongated, Softcap>(gv[4], uv[4], lane, e, slot, col, a)`** — fwht128(gv, lane); Nongated → act[j] = squared_relu_tanh_act(gv[j]·k_had_scale·sg[j], act_clamp), sg = load_f16x4(w13_svh + e·inter + col); иначе fwht128(uv, lane); sg/su = load_f16x4(w13_svh + (e·2+0/1)·inter + col); g/u = gv/uv·k_had_scale·sg/su; act[j] = exl3_swiglu<Softcap>(g, u); b01/b23 = __floats2bfloat162_rn(act[0/1], act[2/3]); out_bf16 != null → *(uint2*)(out_bf16 + slot·inter + col) = (b01, b23); f01/f23 = __bfloat1622float2; r2 = {f01.x, f01.y, f23.x, f23.y}; s2 = load_f16x4(w2_suh + e·inter + col); r2[j] *= s2[j]; fwht128(r2, lane); r2[j] *= k_had_scale; store_f16x4(xh1 + slot·inter + col, r2).
- **`exl3_moe_dec_gateup_fused_kernel<K, Nongated, Softcap, Ev, MaxM8, SharedSuh>(a)`** — `__launch_bounds__(256, (MaxM8 && SharedSuh) ? 3 : 2)`; static_assert K ∈ {2,3,4}; !(Nongated && Softcap); k_rm = MaxM8 ? 8 : 16; k_tw = tile_words<K>(); k_half_u32 = 2·8·k_tw; k_half_u4 = k_half_u32/4; k_ring_u32 = Nongated ? k_half_u32 : 2·k_half_u32; k_red_halves = Nongated ? 1 : 2; K2PipeShared {ring[3][k_ring_u32]}; K2PipePerExpert {ring[3][k_ring_u32]; xh[k_red_halves][k_rm][128]}; K2Pipe = conditional_t<SharedSuh, …>; union K2Smem {K2Pipe p; float red[k_red_halves][8][128]}; __shared__ sm; rows_sh[k_rm]; sm_last; ucnt = a.ucount[0]; ucnt ≤ 0 → return; n_nb = inter>>7; sk = a.sk; total = ucnt·n_nb·sk; tid/wn/lane/g/t; ktiles = hidden>>4; n_steps = (ktiles>>1)/sk; nb_stride = ktiles·(8·k_tw); mat_words = n_nb·nb_stride; pol = l2::policy<Ev>(); load_up = !Nongated && tid ≥ 128; load_lane = tid & 127; do_load = Nongated ? tid < k_half_u4 : load_lane < k_half_u4; load_u32 = load_lane·4; dst_u32 = (load_up ? k_half_u32 : 0) + load_u32; цикл wid = blockIdx.x..total шаг gridDim.x: split = wid % sk; unb = wid/sk; nb = unb % n_nb; u = unb/n_nb; tid < k_rm → rows_sh[tid] = members[u·16 + tid]; __syncthreads; rows_sh[0] < 0 → __syncthreads; continue; e = uids[u]; kt0 = split·(n_steps·2); e_off = e·(Nongated ? 1 : 2)·mat_words + nb·nb_stride + kt0·(8·k_tw); load_base = w13 + e_off + (load_up ? mat_words : 0) + load_u32; r0 = rows_sh[g]; p0 = SharedSuh ? (r0 < 0 ? null : xh0 + (r0/top_k)·hidden + kt0·16 + 2t) : …; !MaxM8 → p1 по rows_sh[g+8]; v1 = !SharedSuh && !MaxM8 ? rows_sh[g+8] ≥ 0 : false; v0 = r0 ≥ 0; acc_g[2][4]/acc_u[2][4] = 0; пребуферизация st < 2: st < n_steps && do_load → l2::cp_async16<Ev>(sm.p.ring[st] + dst_u32, load_base + st·k_half_u32, pol); cp_async_commit; цикл i < n_steps (`#pragma unroll 1`): cp_async_wait<1>; __syncthreads; s_cur = i%3; nxt = i+2; nxt < n_steps && do_load → cp_async16(ring[nxt%3] + dst_u32, load_base + nxt·k_half_u32); commit; !SharedSuh && (i&3) == 0 → k128 = (kt0 + i·2)·16; sg_suh = load_f16x4(w13_suh + (e·(Nongated?1:2))·hidden + k128 + 4·lane); !Nongated → su_suh = load_f16x4(w13_suh + (e·2+1)·hidden + …); по r = wn..k_rm шаг 8: slot = rows_sh[r]; slot < 0 → continue; xraw = load_bf16x4(x_bf16 + (slot/top_k)·hidden + k128 + 4·lane); vg[j] = xraw[j]·sg_suh[j]; fwht128(vg, lane); vg[j] *= k_had_scale; store_f16x4(&sm.p.xh[0][r][4·lane], vg); !Nongated → vu аналогично по su_suh → sm.p.xh[1]; __syncthreads; st_ptr = sm.p.ring[s_cur]; по kk < 2: SharedSuh → koff = (i·2+kk)·16; xv[0]/xv[2] = p0 ? __ldg(uint32*)(p0 + koff/+8) : 0; MaxM8 → xv[1]/xv[3] = 0; иначе xv[1]/xv[3] по p1; иначе k_in = ((i&3)·2 + kk)·16 + 2t; xv по sm.p.xh[0][g/g+8][k_in/+8]; b0[2]/b1[2]; t_off = (kk·8 + wn)·k_tw; smem_decode_mcg<K>(st_ptr + t_off, lane, b0, b1); mma_m16n8k16_f16(acc_g[0], xv, b0); mma(acc_g[1], xv, b1); !Nongated → !SharedSuh: xv по sm.p.xh[1]; smem_decode_mcg<K>(st_ptr + k_half_u32 + t_off, …); mma(acc_u[0/1], xv, b0/b1); cp_async_wait<0>; __syncthreads; col = nb·128 + 4·lane; rlo_lim = 8; !MaxM8 && rows_sh[8] ≥ 0 → k_rm; по rlo < k_rm шаг 8 (!MaxM8 && rlo ≥ rlo_lim → break), h < 2: sc = wn·16 + h·8 + 2t; *(float2*)&sm.red[0][g][sc] = (rlo != 0) ? (acc_g[h][2], acc_g[h][3]) : (acc_g[h][0], acc_g[h][1]); !Nongated → sm.red[1] аналогично по acc_u; __syncthreads; slot = rows_sh[rlo + wn]; slot ≥ 0 → fg = float4 @ sm.red[0][wn][4·lane]; fu = float4 @ sm.red[1][…] (!Nongated); sk == 1 → gv/uv = fg/fu; k2_finish_slot<Nongated, Softcap>(gv, uv, lane, e, slot, col, a); иначе *(float4*)(z + (split·p_count + slot)·inter + col) = fg; !Nongated → *(float4*)(z + ((sk+split)·p_count + slot)·inter + col) = fu; __syncthreads; sk > 1 → __threadfence; __syncthreads; tid == 0 → sm_last = (atomicAdd(counters + unb, 1) == sk − 1) ? 1 : 0; __syncthreads; sm_last → __threadfence; по r = wn..rlo_lim шаг 8: slot = rows_sh[r]; slot < 0 → continue; gv/uv = 0; по s < sk: fg = __ldcg(float4*)(z + (s·p_count + slot)·inter + col); gv += fg; !Nongated → fu = __ldcg(z + ((sk+s)·p_count + slot)·inter + col); uv += fu; k2_finish_slot(gv, uv, lane, e, slot, col, a); __syncthreads; tid == 0 → counters[unb] = 0; __syncthreads.

### Ядро 3: down fused
- **`MoeV2DownArgs`** — `{w2 (uint32*), w2_svh, xh1, wts, z, uids, ucount, members, p_count, hidden, inter}`.
- **`exl3_moe_dec_down_fused_kernel<K, Ev, MaxM8>(a)`** — `__launch_bounds__(128, 4)`; static_assert K ∈ {2,3,4}; k_rm = MaxM8 ? 8 : 16; k_tw = tile_words<K>(); k_stage_u32 = 2·8·k_tw; k_stage_u4 = k_stage_u32/4; union K3Smem {uint32 ring[3][k_stage_u32]; float red[8][128]}; __shared__ sm; rows_sh[k_rm]; ucnt = a.ucount[0]; ≤ 0 → return; n_nb = hidden>>7; total = ucnt·n_nb; tid/wn/lane/g/t; ktiles = inter>>4; n_steps = ktiles>>1; nb_stride = ktiles·(8·k_tw); mat_words = n_nb·nb_stride; pol; do_load = tid < k_stage_u4; цикл wid: nb = wid % n_nb; u = wid/n_nb; tid < k_rm → rows_sh[tid] = members[u·16 + tid]; __syncthreads; rows_sh[0] < 0 → __syncthreads; continue; e = uids[u]; load_base = w2 + e·mat_words + nb·nb_stride + tid·4; r0 = rows_sh[g]; p0 = r0 < 0 ? null : xh1 + r0·inter + 2t; !MaxM8 → p1 по rows_sh[g+8]; acc[2][2][4] = 0; пребуферизация st < 2: st < n_steps && do_load → cp_async16(sm.ring[st] + tid·4, load_base + st·k_stage_u32, pol); commit; цикл i < n_steps (`#pragma unroll 1`): cp_async_wait<1>; __syncthreads; s_cur = i%3; nxt = i+2; nxt < n_steps && do_load → cp_async16(ring[nxt%3] + tid·4, load_base + nxt·k_stage_u32); commit; st_ptr = ring[s_cur]; по kk < 2: koff = (i·2+kk)·16; xv[0]/xv[2] = p0 ? __ldg(p0 + koff/+8) : 0; MaxM8 → xv[1]/xv[3] = 0; иначе по p1; по j < 2: b0/b1; smem_decode_mcg<K>(st_ptr + (kk·8 + wn·2 + j)·k_tw, lane, b0, b1); mma_m16n8k16_f16(acc[j][0], xv, b0); mma(acc[j][1], xv, b1); cp_async_wait<0>; __syncthreads; col = nb·128 + 4·lane; sv = load_f16x4(w2_svh + e·hidden + col); rlo_lim = 8; !MaxM8 && rows_sh[8] ≥ 0 → k_rm; по rlo < k_rm шаг 8 (!MaxM8 && rlo ≥ rlo_lim → break), по j < 2, h < 2: sc = (wn·2 + j)·16 + h·8 + 2t; *(float2*)&sm.red[g][sc] = (rlo != 0) ? (acc[j][h][2/3]) : (acc[j][h][0/1]); __syncthreads; по r = wn..8 шаг 4: slot = rows_sh[rlo + r]; slot < 0 → continue; f = float4 @ sm.red[r][4·lane]; v = {f.x..w}; fwht128(v, lane); wk = wts[slot]·k_had_scale; v[j] = v[j]·sv[j]·wk; store_f32x4(z + slot·hidden + col, v); __syncthreads.

### Редукция
- **`exl3_reduce_slots_f32_kernel(slot_partials, m, top_k, hidden, out_f32)`** — `__launch_bounds__(256)`; vec_cols = hidden>>2; idx = blockIdx.x·256 + tid; idx ≥ m·vec_cols → return; row = idx/vec_cols; col4 = idx − row·vec_cols; src = (float4*)slot_partials; base = row·top_k·vec_cols + col4; sum = 0; по k < top_k: v = __ldg(src + base + k·vec_cols); sum += v; (float4*)out_f32[idx] = sum.

### Лончеры
- **`launch_exl3_gateup_mode<K, SharedSuh>(nongated, max_m8, softcap, use_l2, k2_grid, k2_args, stream)`** — l2::dispatch_evict(use_l2): nongated → max_m8 ? <K, true, false, Ev, true, SharedSuh> : <K, true, false, Ev, false, SharedSuh>; иначе max_m8 → softcap ? <K, false, true, Ev, true, …> : <K, false, false, Ev, true, …>; иначе softcap ? <K, false, true, Ev, false, …> : <K, false, false, Ev, false, …>; <<<k2_grid, 256, 0, stream>>>.
- **`launch_exl3_gateup<K>(nongated, max_m8, softcap, shared_suh, use_l2, k2_grid, k2_args, stream)`** — shared_suh ? launch_exl3_gateup_mode<K, true> : <K, false>.
- **`launch_exl3_down<K>(max_m8, use_l2, k3_grid, k3_args, stream)`** — dispatch_evict(use_l2): max_m8 ? exl3_moe_dec_down_fused_kernel<K, Ev, true> : <K, Ev, false>, <<<k3_grid, 128, 0, stream>>>.

### Публичное API
- **`exl3_supports_v2(expert, m, shape)`** — exl3_prefill_v2_supported(expert, shape); m ∈ [1, k_exl3_moe_max_m]; top_k ∈ [1, k_exl3_v2_wave_slots]; shape.experts ≥ 1.
- **`exl3_v2_scratch_bytes(m, shape)`** — m ≤ 0 || top_k ≤ 0 || hidden ≤ 0 || inter ≤ 0 || hidden % 128 || inter % 128 → 0; иначе plan_v2_layout(m, shape).total_bytes.
- **`exl3_up_down_slots(x_bf16, m, idx, wts, expert, ws, ws_bytes, policy, stream, shape, opt_act_bf16)`** → `const float*` — SEPPIA_CHECK(exl3_supports_v2, "moe::exl3_up_down_slots: expert or shape does not satisfy V2 requirements"; x_bf16/idx/wts/w13/w13_scale/w13_svh/w2/w2_scale/w2_svh != null, "…null pointer"); n_nb_up = inter>>7; n_nb_dn = hidden>>7; lay = plan_v2_layout(m, shape); sc = bind_v2_scratch(ws, ws_bytes, lay); rot_ctas_per_row = ((hidden>>7) + 7)/8; x_base = (bf16*)x_bf16; w13_suh = (half*)expert.w13_scale; max_grid = max(1, (policy.sms > 0 ? policy.sms : 128)·4); use_l2 = policy.l2_evict_first; nongated = gate_up == nongated; shared_suh = (exl3_flags & k_exl3_flag_shared_w13_suh) != 0; sk_up = select_sk_up(lay.wave_rows, lay.wave_rows·top_k, hidden, inter, shared_suh); num_counters = sk_up > 1 ? lay.wave_rows·top_k·n_nb_up : 0; цикл r0 < m шаг lay.wave_rows: w_m = min(wave_rows, m − r0); w_p = w_m·top_k; w_slot0 = r0·top_k; max_m8 = w_m ≤ 8; k1_grid = shared_suh ? 1 + w_m·rot_ctas_per_row : 1; x_ptr = x_base + r0·hidden; max_m8 → launch_group_rot<8>(idx + w_slot0, w_p, experts, sc, x_ptr, w13_suh, w_m, hidden, rot_ctas_per_row, num_counters, k1_grid, stream) иначе <k_exl3_dec_m>; k2_args = MoeV2GateUpArgs{w13, w13_suh, w13_svh, w2_scale (as __half*), x_ptr, sc.xh0, sc.xh1, opt_act_bf16 ? (bf16*)(opt_act_bf16 + w_slot0·inter) : null, sc.z_up, sc.counters, sc.uids, sc.ucount, sc.members, w_p, top_k, hidden, inter, sk_up, act_clamp}; k2_grid = min(w_p·n_nb_up·sk_up, max_grid); dispatch_exl3_moe_bits(exl3_w13_bits) → launch_exl3_gateup<K>(nongated, max_m8, softcap_act, shared_suh, use_l2, k2_grid, k2_args, stream); CUDA_CHECK; k3_args = MoeV2DownArgs{w2, w2_svh, sc.xh1, wts + w_slot0, sc.z + w_slot0·hidden, sc.uids, sc.ucount, sc.members, w_p, hidden, inter}; k3_grid = min(w_p·n_nb_dn, max_grid); dispatch_exl3_moe_bits(exl3_w2_bits) → launch_exl3_down<K>(max_m8, use_l2, k3_grid, k3_args, stream); CUDA_CHECK; return sc.z.
- **`exl3_reduce_slots_f32(slot_partials, m, top_k, hidden, out_f32, stream)`** — SEPPIA_CHECK(m ≥ 0, top_k > 0, hidden > 0, hidden % 4 == 0, "moe::exl3_reduce_slots_f32: invalid shape"; m == 0 → return; указатели, "…null pointer"); total = m·(hidden>>2); grid = (total + 255)/256; exl3_reduce_slots_f32_kernel<<<grid, 256, 0, stream>>>; CUDA_CHECK.

## src/kernels/moe/exl3_prefill.cu (652 строки)

EXL3 prefill-пайплайн: Hadamard-вращение входов + fused gate/up (K-бит, f16 MMA) + down. `seppia::kernels::moe`. Те же exl3-примитивы, что и в exl3_decode.cu.

### Хелперы
- **`swz32_f16(row, col8)`** — (col8 ^ ((row>>1) & 3)) << 3 — 2-битный XOR-swizzle по 4×16B-чанкам на строку BK = 32 FP16 (против bank-conflict ldmatrix.x4).

### Ядро вращений
- **`exl3_moe_prefill_rot_x_kernel(x, w13_suh, xh, hidden)`** — `__launch_bounds__(128)`; blk = blockIdx.x·4 + (tid>>5); row = blockIdx.y; lane = tid&31; blk·128 ≥ hidden → return; k = blk·128 + 4·lane; v[4]/s[4]; load_bf16x4(x + row·hidden + k, v); load_f16x4(w13_suh + k, s); v[j] *= s[j]; fwht128(v, lane); v[j] *= k_had_scale; store_f16x4(xh + row·hidden + k, v).

### Ядро gate/up
- **`exl3_moe_prefill_gu_v2_kernel<K, Nongated, Softcap, SharedSuh>(w13, x_in, w13_suh, w13_svh, w2_suh, work (RouteWork), act_xh, opt_act_bf16, hidden, inter, act_clamp)`** — `__launch_bounds__(256, 2)`; static_assert K ∈ {2,3,4}; !(Nongated && Softcap); k_bm = (SharedSuh || Nongated) ? 64 : 32; k_mt = k_bm>>4; k_tw = tile_words<K>(); k_half_u32 = 2·8·k_tw; k_half_u4 = k_half_u32/4; k_ring_u32 = Nongated ? k_half_u32 : 2·k_half_u32; k_red_halves = Nongated ? 1 : 2; nb = blockIdx.x; tile_idx = blockIdx.y; tile_idx ≥ tiles_n → return; td = tiles[tile_idx]; td.pairs ≤ 0 → return; e = td.expert; tid/wn/lane/g/t; PipeShared {__half sA[3][k_bm][32]; uint32 sW[3][k_ring_u32]}; PipePerExpert {__half sA[k_red_halves][k_bm][136] (pad +8 half = 272B stride против 8-way bank conflicts); sW[3][k_ring_u32]}; Pipe = conditional_t<SharedSuh>; union Smem {Pipe p; float red[k_red_halves][8][128]}; __shared__ sm; tok_sh[k_bm]; dst_sh[k_bm]; k_steps = hidden>>5; n_nb = inter>>7; nb_stride = (hidden>>4)·(8·k_tw); mat_words = n_nb·nb_stride; e_off = e·(Nongated ? 1 : 2)·mat_words + nb·nb_stride; load_up = !Nongated && tid ≥ 128; load_lane = tid & 127; do_load_w = Nongated ? tid < k_half_u4 : load_lane < k_half_u4; w_dst_u32 = (load_up ? k_half_u32 : 0) + load_lane·4; w_base = w13 + e_off + (load_up ? mat_words : 0) + load_lane·4; xh = (half*)x_in; x_bf16 = (bf16*)x_in; a_row = tid>>2; a_c8 = tid&3; a_dst_col = swz32_f16(a_row, a_c8); lm_r = lane&15; lm_c8 = lane>>4; lm_col0 = swz32_f16(lm_r, lm_c8); lm_col1 = swz32_f16(lm_r, lm_c8+2); col = nb·128 + 4·lane; цикл m0 < td.pairs шаг k_bm: cnt = min(pairs − m0, k_bm); tid < k_bm → tid < cnt ? (tok_sh[tid] = pair_token[pair_begin + m0 + tid]; dst_sh[tid] = pair_dst[…]) : (tok_sh/dst_sh = −1); __syncthreads; SharedSuh → tok = tok_sh[a_row]; a_src_bytes = tok ≥ 0 ? 16 : 0; a_row_ptr = tok ≥ 0 ? xh + tok·hidden + a_c8·8 : xh; acc_g[k_mt][2][4]/acc_u = 0; пребуферизация st < 2: st < k_steps → SharedSuh: cp_async16(&sA[st][a_row][a_dst_col], a_row_ptr + (tok ≥ 0 ? st·32 : 0), a_src_bytes); do_load_w → cp_async16(sW[st] + w_dst_u32, w_base + st·k_half_u32, 16); cp_async_commit; цикл i < k_steps (`#pragma unroll 1`): cp_async_wait<1>; __syncthreads; nxt = i + 2; nxt < k_steps → ns = nxt%3; SharedSuh → cp_async16(sA[ns][a_row][a_dst_col], …); do_load_w → cp_async16(sW[ns] + w_dst_u32, w_base + nxt·k_half_u32, 16); cp_async_commit (безусловный — баланс глубины wait_group на хвосте); !SharedSuh && (i&3) == 0 → k128 = (i>>2)·128; sg_suh = load_f16x4(w13_suh + (e·(Nongated?1:2))·hidden + k128 + 4·lane); !Nongated → su_suh = load_f16x4(w13_suh + (e·2+1)·hidden + …); по r = wn..k_bm шаг 8: r < cnt → xraw = load_bf16x4(x_bf16 + tok_sh[r]·hidden + k128 + 4·lane); vg[j] = xraw[j]·sg_suh[j]; fwht128(vg, lane); vg[j] *= k_had_scale; store_f16x4(&sA[0][r][4·lane], vg); !Nongated → vu аналогично по su_suh → sA[1]; иначе z4 = 0 → store_f16x4 в sA[0] (и sA[1]); __syncthreads; cs = i%3; по kk < 2: toff = (kk·8 + wn)·k_tw; smem_decode_mcg<K>(sW[cs] + toff, lane, bg0, bg1); !Nongated → smem_decode_mcg<K>(sW[cs] + k_half_u32 + toff, lane, bu0, bu1); SharedSuh → coff = (kk == 0) ? lm_col0 : lm_col1; по mt < k_mt (mt·16 < cnt): xv = ldmatrix_x4(&sA[cs][mt·16 + lm_r][coff]); mma_m16n8k16_f16(acc_g[mt][0], xv, bg0); mma(acc_g[mt][1], xv, bg1); !Nongated → mma(acc_u[mt][0], xv, bu0); mma(acc_u[mt][1], xv, bu1); иначе k_off = ((i&3)·2 + kk)·16 + lm_c8·8; по mt: xv = ldmatrix_x4(&sA[0][mt·16 + lm_r][k_off]); mma_g; !Nongated → xv = ldmatrix_x4(&sA[1][…][k_off]); mma_u; cp_async_wait<0>; __syncthreads (дренаж перед алиасингом sm.p → sm.red); Nongated → sg = load_f16x4(w13_svh + e·inter + col); sg[j] *= k_had_scale; иначе sg/su = load_f16x4(w13_svh + (e·2+0/1)·inter + col); sg/su[j] *= k_had_scale; по mt < k_mt (mt·16 ≥ cnt → break), по rlo < 16 шаг 8, h < 2: sc = wn·16 + h·8 + 2t; *(float2*)&sm.red[0][g][sc] = rlo ? (acc_g[mt][h][2/3]) : (acc_g[mt][h][0/1]); !Nongated → sm.red[1] по acc_u; __syncthreads; r = mt·16 + rlo + wn; r < cnt → fg = float4 @ sm.red[0][wn][4·lane]; gv = fg; fwht128(gv, lane); Nongated → act[j] = squared_relu_tanh_act(gv[j]·sg[j], act_clamp); иначе fu = float4 @ sm.red[1][wn][…]; uv = fu; fwht128(uv, lane); act[j] = exl3_swiglu<Softcap>(gv[j]·sg[j], uv[j]·su[j]); b01/b23 = __floats2bfloat162_rn(act[0/1], act[2/3]); dst = dst_sh[r]; opt_act_bf16 != null → *(uint2*)(opt_act_bf16 + dst·inter + col) = (b01, b23); s2 = load_f16x4(w2_suh + e·inter + col); f01/f23 = __bfloat1622float2(b01/b23); r2 = {f01.x·s2[0], f01.y·s2[1], f23.x·s2[2], f23.y·s2[3]}; fwht128(r2, lane); r2[j] *= k_had_scale; store_f16x4(act_xh + dst·inter + col, r2); __syncthreads.

### Ядро down
- **`exl3_moe_prefill_down_v2_kernel<K>(w2, act_xh, w2_svh, work, down_bf16, hidden, inter)`** — `__launch_bounds__(256, 3)`; static_assert K ∈ {2,3,4}; k_bm = 64; k_mt = 4; k_tw = tile_words<K>(); k_stage_u32 = 2·8·k_tw; k_stage_u4 = k_stage_u32/4; nb = blockIdx.x; tile_idx = blockIdx.y; ≥ tiles_n → return; td; pairs ≤ 0 → return; e; tid/wn/lane/g/t; union Smem {{__half sA[3][64][32]; uint32 sW[3][k_stage_u32]} p; float red[8][128}}; __shared__ sm; dst_sh[k_bm]; k_steps = inter>>5; n_nb = hidden>>7; nb_stride = (inter>>4)·(8·k_tw); mat_words = n_nb·nb_stride; w_base = w2 + e·mat_words + nb·nb_stride; dummy_x = act_xh; a_r0 = tid>>2; a_c8 = tid&3; col0 = swz32_f16(a_r0, a_c8); load_w = tid < k_stage_u4; w_u32 = tid·4; lm_r/lm_c8/lm_col0/lm_col1; цикл m0 < pairs шаг 64: cnt = min(pairs − m0, 64); tid < k_bm → dst_sh[tid] = tid < cnt ? pair_dst[pair_begin + m0 + tid] : −1; __syncthreads; dst0 = dst_sh[a_r0]; sb0 = dst0 ≥ 0 ? 16 : 0; ptr0 = dst0 ≥ 0 ? act_xh + dst0·inter + a_c8·8 : dummy_x; acc[k_mt][2][4] = 0; пребуферизация st < 2: st < k_steps → cp_async16(&sA[st][a_r0][col0], ptr0 + (dst0 ≥ 0 ? st·32 : 0), sb0); load_w → cp_async16(sW[st] + w_u32, w_base + st·k_stage_u32 + w_u32, 16); commit; цикл i < k_steps (`#pragma unroll 1`): cp_async_wait<1>; __syncthreads; nxt = i + 2; nxt < k_steps → cp_async16(sA[ns][a_r0][col0], ptr0 + …) + load_w → cp_async16(sW[ns] + w_u32, w_base + nxt·k_stage_u32 + w_u32, 16); commit; cs = i%3; по kk < 2: b0/b1; smem_decode_mcg<K>(sW[cs] + (kk·8 + wn)·k_tw, lane, b0, b1); coff = (kk == 0) ? lm_col0 : lm_col1; по mt < k_mt (mt·16 < cnt): xv = ldmatrix_x4(&sA[cs][mt·16 + lm_r][coff]); mma_m16n8k16_f16(acc[mt][0], xv, b0); mma(acc[mt][1], xv, b1); cp_async_wait<0>; __syncthreads; sv = load_f16x4(w2_svh + e·hidden + nb·128 + 4·lane); sv[j] *= k_had_scale (после K-цикла — нулевой register pressure); по mt < k_mt (mt·16 ≥ cnt → break), rlo < 16 шаг 8, h < 2: sc = wn·16 + h·8 + 2t; *(float2*)&sm.red[g][sc] = rlo ? (acc[mt][h][2/3]) : (acc[mt][h][0/1]); __syncthreads; r = mt·16 + rlo + wn; r < cnt → f = float4 @ sm.red[wn][4·lane]; v = f; fwht128(v, lane); v[j] *= sv[j]; store_bf16x4(down_bf16 + dst_sh[r]·hidden + nb·128 + 4·lane, v); __syncthreads.

### Лончер
- **`launch_exl3_prefill_gu_mode<K, SharedSuh>(nongated, softcap, grid, w13, x_in, w13_suh, svh, w2_suh, work, out_xh, out_bf, hidden, inter, act_clamp, stream)`** — nongated → exl3_moe_prefill_gu_v2_kernel<K, true, false, SharedSuh><<<grid, 256, 0, stream>>>; softcap → <K, false, true, SharedSuh>; иначе <K, false, false, SharedSuh>.

### Публичное API
- **`exl3_prefill_v2_supported(expert, shape)`** — shape.swiglu_limit > 0 → false; !is_supported_moe_act_layout(expert.gate_up, shape.act) → false; w13_format != exl3 || w2_format != exl3 → false; !is_supported_moe_bits(exl3_w13_bits) || !is_supported_moe_bits(exl3_w2_bits) → false; exl3_codebook != mcg → false; (exl3_flags & k_exl3_flag_moe_strips) != k_exl3_flag_moe_strips → false; return hidden > 0 && inter > 0 && hidden % 128 == 0 && inter % 128 == 0.
- **`exl3_prefill_rot_x(x_bf16, tokens, w13_suh_f16, xh_f16, hidden, stream)`** — SEPPIA_CHECK(tokens ≥ 0, "moe::exl3_prefill_rot_x: negative tokens"; tokens == 0 → return; x/w13_suh/xh != null && hidden > 0 && hidden % 128 == 0, "…invalid args"); gx = ((hidden>>7) + 3)/4; exl3_moe_prefill_rot_x_kernel<<<dim3(gx, tokens), 128, 0, stream>>>; CUDA_CHECK.
- **`exl3_wgemm_gate_up_v2(expert, xh_f16, tokens, work, act_xh_f16, stream, opt_act_bf16)`** — SEPPIA_CHECK(tokens ≥ 0, "moe::exl3_wgemm_gate_up_v2: negative tokens"; tokens == 0 → return; s = work.shape; exl3_prefill_v2_supported, "…expert/shape unsupported"; w13/w13_scale/w13_svh/w2_scale != null, "…null weight pointer"; xh/act_xh/tiles_n/tiles/pair_token/pair_dst != null, "…null pointer"); tr = tile_rows > 0 ? tile_rows : tile_rows(tokens); row_tiles = ceil(tokens·top_k/tr) + experts; grid = dim3(inter>>7, row_tiles); nongated/shared_suh из expert; dispatch_exl3_moe_bits(exl3_w13_bits) → launch_exl3_prefill_gu_mode<K, shared_suh>(nongated, softcap_act, grid, w13, xh_f16, w13_suh, svh, w2_suh, work, out_xh, out_bf, hidden, inter, act_clamp, stream); CUDA_CHECK.
- **`exl3_wgemm_down_v2(expert, act_xh_f16, tokens, work, down_bf16, stream)`** — SEPPIA_CHECK(tokens ≥ 0, "moe::exl3_wgemm_down_v2: negative tokens"; tokens == 0 → return; exl3_prefill_v2_supported, "…unsupported"; w2/w2_svh != null, "…null weight pointer"; act_xh/down/tiles_n/tiles/pair_dst != null, "…null pointer"); tr; row_tiles; grid = dim3(hidden>>7, row_tiles); dispatch_exl3_moe_bits(exl3_w2_bits) → exl3_moe_prefill_down_v2_kernel<K><<<grid, 256, 0, stream>>>(w2, act_xh, w2_svh, work, down_bf16, hidden, inter); CUDA_CHECK.

## src/kernels/moe/s8tc_down.cu (874 строки)

Down-projection в s8tc_16x256-раскладке (16×256 суперблоки, int8-активации, MMA s8). `seppia::kernels::moe`. Использует `s8tc_device.cuh` (quantize_block32_q8/build_s8tc_worklist_warp0/s8tc_mma_tile_sb[_bt]/moe_s8tc_tile_bytes/S8tcWorklist/S8tcScratch/bind_s8tc_scratch — задокументированы там).

### Квантование
- **`quantize_q8_mma_u4_rt_kernel(act, nslots, inter, qs, ds)`** — `__launch_bounds__(128)`; blks_per_slot = inter>>5; tid = blockIdx.x·128 + threadIdx.x; blk = tid>>2; t = tid&3; blk ≥ nslots·blks_per_slot → return; pdl_wait; gmask = 0xF << ((threadIdx.x&31) & ~3); quantize_block32_q8<true>(act + blk·32, t, gmask, qs + blk·8, ds + blk); pdl_trigger.
- **`s8tc_prep_down_kernel(act_bf16, idx, m, inter, top_k, inter_qs, inter_ds, wl)`** — `__launch_bounds__(256)`; __shared__ s_uexp/s_umask/s_sorted_slot[k_s8tc_m1_max_slots], s_nuniq, s_nvalid; nslots = m·top_k; n_blks = inter>>5; blk = (bid·256 + tid)>>2; t = tid&3; gmask; pdl_wait; (tid>>5) == 0 → build_s8tc_worklist_warp0(idx, nslots, top_k, s_uexp, s_umask, &s_nuniq, bid == 0 ? wl : null, s_sorted_slot, &s_nvalid); __syncthreads; total_blks = s_nvalid·n_blks; blk < total_blks → pos = blk/n_blks; b = blk − pos·n_blks; sl = s_sorted_slot[pos]; quantize_block32_q8(act_bf16 + sl·inter + b·32, t, gmask, inter_qs + blk·8, inter_ds + blk); pdl_trigger.

### Run SB
- **`moe_down_run_sb<k_fmt, BT, E>(w_strip, inter_qs, inter_ds, start_chunk, m_chunk, n_sb, n_blks, lane, gid, gth, acc[BT][4])`** — k_tile_bytes = moe_s8tc_tile_bytes(k_fmt); t0 = 2·gth; n_q = n_blks·8; BT == 1 → off_g0 = (gid < m_chunk) ? (start_chunk + gid)·n_q + gth : −1; off_00/off_10 по t0/t0+1; load_b: off_g0 ≥ 0 → idx_q = off_g0 + blk·8; b0 = inter_qs[idx_q]; b1 = inter_qs[idx_q + 4]; load_ds: xd0/xd1 = inter_ds[off_00/10 + blk] или (0,0); цикл sb < n_sb (`#pragma unroll 1`): s8tc_mma_tile_sb_bt<k_fmt, false, 1, E>(w_strip + sb·k_tile_bytes, sb, lane, gid, load_b, load_ds, acc); BT == 2 → load_b: mi = bt·8 + gid; mi < m_chunk → idx_q = (start_chunk + mi)·n_q + blk·8 + gth; load_ds: m0 = bt·8 + t0; xd0/xd1 по m0/m0+1; цикл sb: s8tc_mma_tile_sb_bt<k_fmt, false, 2, E>(…).

### Persistent ядро
- **`moe_down_s8tc_persistent_kernel<k_fmt, MaxBT, Warps, E>(wl, inter_qs, inter_ds, wts, w, wfactor, hidden, inter, part_f32)`** — `__launch_bounds__(Warps·32, …)` (CUDA ≥ 1000: Warps == 8 → MaxBT == 2 ? 2 : 3; иначе MaxBT == 1 ? 8 : 4; CUDA < 1000: Warps == 8 → (MaxBT == 2 && iq4_xs) ? 2 : 3; иначе MaxBT == 1 ? 8 : (iq4_xs ? 4 : 6)); static_assert MaxBT ∈ {1,2}, Warps ∈ {4,8}; k_tile_bytes; k_rows_per_cta = Warps·16; __shared__ s_slot[MaxBT·8], s_tw[MaxBT·8], s_wf; tile_cta = blockIdx.x; u = blockIdx.y; pdl_wait; u ≥ pdl_load_gpu_relaxed_i32(&wl->n_active) → pdl_trigger; return; cnt = wl->exp_cnt[u]; cnt ≤ 0 → trigger; return; e = wl->uexp[u]; start = wl->exp_start[u]; tid == 0 → s_wf = expert_factor(wfactor, e); __syncthreads; wid = tid>>5; lane; gid = lane>>2; gth = lane&3; n_sb = inter>>8; n_blks = inter>>5; row_base = tile_cta·k_rows_per_cta + wid·16; strip_bytes = n_sb·k_tile_bytes; w_strip = w + (e·(hidden>>4) + tile_cta·Warps + wid)·strip_bytes; цикл chunk < cnt шаг MaxBT·8 (`#pragma unroll 1`): m_chunk = min(MaxBT·8, cnt − chunk); tid < m_chunk → sl = wl->sorted_slot[start + chunk + tid]; s_slot[tid] = sl; s_tw[tid] = wts[sl]·s_wf; __syncthreads; row_base < hidden → t0 = 2·gth; t1 = t0 + 1; acc[MaxBT][4] = 0; MaxBT == 2 → has_bt1 = m_chunk > 8; has_bt1 → moe_down_run_sb<…, 2, …>; иначе run_sb<…, 1, …> в acc1 → acc[0] = acc1[0]; MaxBT == 1 → run_sb<…, 1, …>; r0 = row_base + gid; r1 = r0 + 8; по bt < MaxBT (bt > 0 && !has_bt1 → break): m_base = bt·8; m_base + t0 < m_chunk → base = s_slot[m_base + t0]·hidden; tw = s_tw[…]; part_f32[base + r0] = fmul_rn(tw, round_bf16(acc[bt][0])); part_f32[base + r1] = …(acc[bt][2]); m_base + t1 < m_chunk → part_f32[base + r0] = …(acc[bt][1]); [base + r1] = …(acc[bt][3]); chunk + MaxBT·8 < cnt → __syncthreads; pdl_trigger.

### Редукция
- **`s8tc_down_reduce_kernel<Tree>(part_f32, idx, m, hidden, top_k, conv_w, conv_state, out, conv_hist, tree_mask)`** — `__launch_bounds__(128)`; __shared__ sbuf[k_max_m][16]; tid; tile = blockIdx.x; mi = blockIdx.y·k_max_m + (tid>>4); r = tid&15; ch = tile·16 + r; pdl_wait; mi < m && ch < hidden → acc = 0; slot_base = mi·top_k; по k < top_k (`#pragma unroll 1`): idx != null && pdl_load_gpu_relaxed_i32(idx + slot_base + k) < 0 → continue; acc = fadd_rn(acc, pdl_load_gpu_relaxed_f32(part_f32 + (slot_base + k)·hidden + ch)); rounded = round_bf16(acc); conv_w == null → out[mi·hidden + ch] = rounded; иначе sbuf[tid>>4][r] = rounded; conv_w != null → __syncthreads; apply_down_epilogue<16, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask, hidden); pdl_trigger.

### M=1 ядро
- **`moe_down_s8tc_m1_kernel<k_fmt, SplitU, SplitK, E>(act_bf16, idx, wts, w, wfactor, hidden, inter, top_k, conv_w, conv_state, out, conv_hist, split_partial, split_counters)`** — `__launch_bounds__(SplitK ? 512 : 256, SplitK ? 1 : 2)`; static_assert !(SplitK && SplitU); k_warps = SplitK ? 16 : 8; k_tile_bytes; extern SMEM dyn_smem (align 16); __shared__ uexp/swts[k_s8tc_m1_max_slots], wred[k_warps][SplitK ? 1 : k_max_m][16], wred_sp[1][SplitK ? k_max_m : 1][SplitK ? 16 : 1], sbuf[k_max_m][16]; tid/warp/lane/gid/gth; tile = blockIdx.x; sp = SplitU ? blockIdx.y : 0; n_sb = inter>>8; k_tile_sb = weights::k_moe_s8tc_k_tile_cols >> 8; tile_sb_cap = min(n_sb, k_tile_sb); pdl_wait; warp == 0 → lane < top_k: uexp[lane] = pdl_load_dep_i32(idx + lane); swts[lane] = pdl_load_dep_f32(wts + lane); lane + 32 < top_k → uexp/swts[lane+32]; __syncthreads; strip_bytes = n_sb·k_tile_bytes; exp_strips = hidden>>4; gmask = 0xF << (lane & ~3);
  - **SplitK**: eu = warp>>1; kw = warp&1; sb_mid = (n_sb + 1)>>1; sb_begin/sb_end = kw == 0 ? 0/sb_mid : sb_mid/n_sb; split_tile_sb = min(sb_mid, k_tile_sb); warp_blks = split_tile_sb·8; warp_q_bytes = warp_blks·40; w_smem = dyn_smem + warp·warp_q_bytes; w_qs = (uint32*)w_smem; w_ds = (float2*)(w_smem + warp_blks·32); acc[4] = 0; eu < top_k && sb_begin < sb_end → exp_id = uexp[eu]; exp_id ≥ 0 → a_row = act_bf16 + eu·inter; w_e = w + (exp_id·exp_strips + tile)·strip_bytes; по sb0 = sb_begin..sb_end шаг split_tile_sb (`#pragma unroll 1`): cur_end = min(sb0 + split_tile_sb, sb_end); blk0 = sb0·8; blk_cnt = (cur_end − sb0)·8; по lb = gid..blk_cnt шаг 8: quantize_block32_q8(a_row + (blk0+lb)·32, gth, gmask, w_qs + lb·8, w_ds + lb); __syncwarp; load_b: gid == 0 → off = (blk − blk0)·8; b0/b1 = w_qs[off + gth/+4+gth]; load_ds: xd0 = w_ds[blk − blk0]; по sb < cur_end: s8tc_mma_tile_sb<k_fmt, true, E>(w_e + sb·k_tile_bytes, sb, lane, gid, load_b, load_ds, acc); __syncwarp; gth == 0 → wred[warp][0][gid] = acc[0]; wred[warp][0][gid+8] = acc[2]; __syncthreads; tid < 16 → s = 0; по e_idx < 8: e_idx < top_k && uexp[e_idx] ≥ 0 → wf = expert_factor(wfactor, uexp[e_idx]); dot = fadd_rn(wred[2e_idx][0][tid], wred[2e_idx+1][0][tid])·wf; s = fadd_rn(s, fmul_rn(swts[e_idx], round_bf16(dot))); wred_sp[0][0][tid] = s; finish_down_16r_tile<0, 1, false, false>(tile, 0, tid, 1, wred_sp, sbuf, split_partial, split_counters, conv_w, conv_state, out, conv_hist, null, hidden); return.
  - **иначе**: u_start = warp + sp·k_warps; u_step = SplitU ? 2·k_warps : k_warps; warp_blks = tile_sb_cap·8; warp_q_bytes; w_smem/w_qs/w_ds; out_r0/out_r1 = 0; цикл u = u_start..top_k шаг u_step (`#pragma unroll 1`): exp_id = uexp[u]; exp_id < 0 → continue; a_row = act_bf16 + u·inter; w_e = w + (exp_id·exp_strips + tile)·strip_bytes; acc[4] = 0; по sb0 = 0..n_sb шаг tile_sb_cap (`#pragma unroll 1`): cur_end = min(sb0 + tile_sb_cap, n_sb); blk0/blk_cnt; по lb = gid..blk_cnt шаг 8: quantize_block32_q8(a_row + (blk0+lb)·32, gth, gmask, w_qs + lb·8, w_ds + lb); __syncwarp; load_b/load_ds (как выше); по sb < cur_end: s8tc_mma_tile_sb<k_fmt, true, E>(…); __syncwarp; gth == 0 → wt = swts[u]; wf = expert_factor(wfactor, exp_id); out_r0 = fadd_rn(out_r0, fmul_rn(wt, round_bf16(acc[0]·wf))); out_r1 = …(acc[2]·wf); __syncwarp; gth == 0 → wred[warp][0][gid] = out_r0; wred[warp][0][gid+8] = out_r1; __syncthreads; !SplitK → finish_down_16r_tile<0, k_warps, false, SplitU>(tile, sp, tid, 1, wred, sbuf, split_partial, split_counters, conv_w, conv_state, out, conv_hist, null, hidden).

### Shared-expert ядро
- **`moe_down_shared_s8tc_kernel<k_fmt, E>(wl, inter_qs, inter_ds, wts, w, wfactor, m, hidden, inter, part_f32, sh_inter_qs, sh_inter_ds, sh_down_qs, sh_down_ds, shared_inter, sh_out_bf16)`** — `__launch_bounds__(128, 8)`; k_tile_bytes; k_warps = 4; k_rows_per_cta = 64; tile_cta = blockIdx.x; by = blockIdx.y; tid/wid/lane; row_base = tile_cta·64 + wid·16; pdl_wait; by == 0 → row_base ≥ hidden → pdl_trigger; return; half_w = lane>>4; k_lane = lane&15; sh_blks = shared_inter>>5; pol = l2::policy<E>(); по rp < 8 (`#pragma unroll 1`): row = row_base + rp·2 + half_w; row ≥ hidden → break; row_q_off = row·shared_inter; row_d_off = row·sh_blks; по m0 < m шаг 2 (`#pragma unroll 1`): has1 = (m0+1) < m; a0/a1 = 0; по kb = k_lane..sh_blks шаг 16 (`#pragma unroll 1`): wq0/wq1 = l2::ld_stream<E>(sh_down_qs + row_q_off + kb·32 / +16, pol); wd = quant_f16_to_f32(ld_ro_weight_u16(sh_down_ds + row_d_off + kb)); xb0 = m0·sh_blks + kb; xq00/xq01 = pdl_load_gpu_relaxed_u4(sh_inter_qs + xb0·8 / +4); xd0 = pdl_load_gpu_relaxed_f32(&sh_inter_ds[xb0].x); dp0 = dp4a_u4(wq0, xq00) + dp4a_u4(wq1, xq01); a0 = fmaf(wd·xd0, dp0, a0); has1 → xb1/xq10/xq11/xd1/dp1; a1 = fmaf(wd·xd1, dp1, a1); a0 += shfl_xor(8/4/2/1); k_lane == 0 → sh_out_bf16[m0·hidden + row] = f32_to_bf16_bits(a0); has1 → a1 += shfl_xor(…); k_lane == 0 → sh_out_bf16[(m0+1)·hidden + row] = …; pdl_trigger; return; __shared__ s_slot[8], s_tw[8]; u = by − 1; u ≥ wl->n_active → trigger; return; cnt = wl->exp_cnt[u]; cnt ≤ 0 → trigger; e = wl->uexp[u]; start = wl->exp_start[u]; gid/gth; n_sb/n_blks; strip_bytes; w_strip = w + (e·(hidden>>4) + tile_cta·4 + wid)·strip_bytes; цикл chunk < cnt шаг 8 (`#pragma unroll 1`): m_chunk = min(8, cnt − chunk); tid < m_chunk → s_slot[tid] = wl->sorted_slot[start + chunk + tid]; s_tw[tid] = wts[sl]·expert_factor(wfactor, e); __syncthreads; row_base < hidden → t0/t1; acc[1][4] = 0; moe_down_run_sb<k_fmt, 1, E>(w_strip, inter_qs, inter_ds, start + chunk, m_chunk, n_sb, n_blks, lane, gid, gth, acc); r0/r1; t0 < m_chunk → base = s_slot[t0]·hidden; tw = s_tw[t0]; part_f32[base + r0] = fmul_rn(tw, round_bf16(acc[0][0])); part_f32[base + r1] = …(acc[0][2]); t1 < m_chunk → …(acc[0][1]/acc[0][3]); chunk + 8 < cnt → __syncthreads; pdl_trigger.

### Лончеры
- **`launch_down_s8tc_shared_fmt<k_fmt>(s, m, wts, w, wfactor, shared, policy, shape, stream)`** — max_active = min(m·top_k, experts); k_warps = 4; k_rows_per_cta = 64; n_tiles = ceil(hidden/64); grid = dim3(n_tiles, 1 + max_active); sh_down_qs = (uint8*)shared.down.data; sh_down_ds = (uint16*)shared.down.scales; sh_out_bf16 = (uint16*)shared.out_bf16; dispatch_evict(policy.l2_evict_first) → CUDA_CHECK(pdl_launch(moe_down_shared_s8tc_kernel<k_fmt, k_ev>, grid, dim3(128), 0, stream, policy.pdl, s.wl, s.inter_qs, s.inter_ds, wts, w, wfactor, m, hidden, inter, s.part_f32, s.sh_inter_qs, s.sh_inter_ds, sh_down_qs, sh_down_ds, shared.inter(), sh_out_bf16)).
- **`launch_down_s8tc_slots_fmt<k_fmt>(s, m, wts, w, wfactor, policy, shape, stream)`** — max_active; k_warps = 4; n_tiles; grid = dim3(n_tiles, max_active); dispatch_evict → m > 8 → pdl_launch(moe_down_s8tc_persistent_kernel<k_fmt, 2, 4, k_ev>, grid, dim3(128), 0, stream, policy.pdl, s.wl, s.inter_qs, s.inter_ds, wts, w, wfactor, hidden, inter, s.part_f32); иначе <k_fmt, 1, 4, k_ev>.
- **`launch_down_reduce(part_f32, idx, m, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask, policy, use_tree, shape, stream)`** — n_tiles = down_tiles(hidden); gy = conv_w == null ? ceil(m/k_max_m) : 1; dispatch_bool(use_tree) → CUDA_CHECK(pdl_launch(s8tc_down_reduce_kernel<k_tr>, dim3(n_tiles, gy), dim3(128), 0, stream, policy.pdl, part_f32, idx, m, hidden, top_k, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask)).
- **`launch_down_s8tc_fmt<k_fmt>(act_bf16, m, idx, wts, w, wfactor, conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask, ws, policy, use_tree, shape, stream)`** — m == 1 → n_tiles = down_tiles(hidden); split_u_bytes = decode_split_u_bytes(hidden); cnt_need = n_tiles·4; has_cnt = ws.counters && ws.counter_bytes ≥ cnt_need; eff_sms = policy.sms > 0 ? : 128; split_u = top_k > 8 && n_tiles < eff_sms·2 && has_cnt && ws.scratch && ws.scratch_bytes ≥ split_u_bytes; tile_blks = min(inter, k_moe_s8tc_k_tile_cols)>>5; dyn_smem = 8·tile_blks·40; split_p = split_u ? (float*)ws.scratch : null; dispatch_evict → split_u → k_fn = moe_down_s8tc_m1_kernel<k_fmt, true, false, k_ev>; dyn_smem > 0 → set_dynamic_smem_once(k_fn, dyn_smem, true); pdl_launch(k_fn, dim3(n_tiles, 2), dim3(256), dyn_smem, stream, policy.pdl, act, idx, wts, w, wfactor, hidden, inter, top_k, conv_w, conv_state, out, conv_hist, split_p, ws.counters); иначе <k_fmt, false, false, k_ev>, dim3(n_tiles, 1); return; иначе s = bind_s8tc_scratch(ws, m, shape); total_blks = m·top_k·(inter>>5); qgrid = max(1, (total_blks + 63)/64); CUDA_CHECK(pdl_launch(s8tc_prep_down_kernel, dim3(qgrid), dim3(256), 0, stream, policy.pdl, act, idx, m, inter, top_k, s.inter_qs, s.inter_ds, s.wl)); launch_down_s8tc_slots_fmt<k_fmt>; launch_down_reduce(s.part_f32, idx, m, conv_w, conv_state, out, conv_hist, active_tree_mask, policy, use_tree, shape, stream).

### Публичное API
- **`supports_fused_s8tc_decode(expert, m, shape)`** — w13/w2 != null; w13_layout == w2_layout == s8tc_16x256; return supports_s8tc_decode_shape(w13_format, w2_format, gate_up, m, hidden, inter, experts, top_k, act == swiglu).
- **`supports_fused_s8tc_shared_decode(expert, shared, m, shape)`** — m ∈ [1, k_max_decode_m]; gate_up != nongated && act == swiglu; hidden/inter/experts/top_k > 0; hidden % 256 == 0 && inter % 32 == 0 && m·top_k ≤ k_s8tc_m1_max_slots; w13/w2 != null; layout'ы s8tc_16x256; supports_moe_s8tc_gate_up(w13_format, gate_up, inter, hidden) && supports_moe_s8tc(w2_format, hidden, inter); shared_inter = shared.inter() > 0 && % 32 == 0; gate.rows == shared_inter && gate.cols == hidden; up.rows == shared_inter && up.cols == hidden; down.rows == hidden && down.cols == shared_inter; return is_split_q8_0_weight(gate/up/down).
- **`up_down_s8tc_slots(x_bf16, m, idx, wts, expert, ws, policy, stream, shape, delta_gu, x_q8_qs, x_q8_ds, shared, down_ready)`** → `const float*` — SEPPIA_CHECK(shared ? supports_fused_s8tc_shared_decode : supports_fused_s8tc_decode, "moe::up_down_s8tc_slots: unsupported format, layout, or shape"); has_x_q8 = x_q8_qs && x_q8_ds; SEPPIA_CHECK((has_x_q8 || x_bf16) && idx && wts, "…null argument"); shared → shared->out_bf16 != null, "…null shared output"; s = bind_s8tc_scratch(ws, m, shape, shared ? shared->inter() : 0); w2 = expert.w2; x_qs = has_x_q8 ? (uint32*)x_q8_qs : s.x_qs; x_ds = has_x_q8 ? (float2*)x_q8_ds : s.x_ds; shared → detail::up_s8tc_shared_emit_q8(s, x_bf16, idx, m, expert, *shared, policy, shape, as_float2(delta_gu), x_qs, x_ds, has_x_q8, stream) иначе detail::up_s8tc_fused_emit_q8(…); down_ready != null → CUDA_CHECK(cudaStreamWaitEvent(stream, down_ready, 0)); dispatch_moe_s8tc_fmt(expert.w2_format) → shared ? launch_down_s8tc_shared_fmt<fmt>(s, m, wts, w2, expert.w2_factor, *shared, policy, shape, stream) : launch_down_s8tc_slots_fmt<fmt>(s, m, wts, w2, expert.w2_factor, policy, shape, stream); return s.part_f32.
- **`up_down_s8tc(x_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape, delta_gu, x_q8_qs, x_q8_ds, down_ready)`** — SEPPIA_CHECK(out_f32 != null, "moe::up_down_s8tc: null output"; conv_w == null || m ≤ k_max_decode_m, "…conv_w requires m <= 8"; (conv_w == null) == (conv_state == null), "…conv_w and conv_state must both be null or both non-null"; conv_w != null || conv_hist_f32 == null, "…conv_hist_f32 requires conv_w"); part_f32 = up_down_s8tc_slots(…, nullptr, down_ready); use_tree = tree_mask != null && m > 1; launch_down_reduce(part_f32, idx, m, conv_w, conv_state, out_f32, conv_hist_f32, use_tree ? tree_mask : null, policy, use_tree, shape, stream).
- **`detail::launch_quantize_q8_mma_u4(act, nslots, inter, q8_qs, q8_ds, enable_pdl, stream)`** — total_blks = nslots·(inter>>5); qgrid = (total_blks + 31)/32; CUDA_CHECK(pdl_launch(quantize_q8_mma_u4_rt_kernel, dim3(qgrid), dim3(128), 0, stream, enable_pdl, act, nslots, inter, q8_qs, q8_ds)).
- **`detail::down_s8tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, policy, stream, shape)`** — SEPPIA_CHECK(supports_moe_s8tc(expert.w2_format, hidden, inter), "moe::down(s8tc): unsupported format or shape"; top_k ≤ k_s8tc_m1_max_slots, "…top_k exceeds 64"; conv_w == null || m·top_k ≤ k_s8tc_m1_max_slots, "…conv_w requires m * top_k <= 64"); w = expert.w2; max_m_chunk = max(1, k_s8tc_m1_max_slots/top_k); цикл m0 < m шаг max_m_chunk: mc = min(max_m_chunk, m − m0); slot_off = m0·top_k; use_tree = tree_mask != null && mc > 1; active_tree = use_tree ? tree_mask : null; dispatch_moe_s8tc_fmt(expert.w2_format) → launch_down_s8tc_fmt<fmt>(act_bf16 + slot_off·inter, mc, idx + slot_off, wts + slot_off, w, expert.w2_factor, conv_w, conv_state, out_f32 + m0·hidden, conv_hist_f32, active_tree, ws, policy, use_tree, shape, stream).

## src/kernels/moe/s8tc_up.cu (1256 строк)

Up-projection (hidden→gate/up) в s8tc_16x256-раскладке: kвант-активации + MMA s8 по суперблокам, fused worklist, emit q8-активаций. `seppia::kernels::moe` (+ `detail`). Примитивы `s8tc_device.cuh` задокументированы ранее.

### Prep-ядро
- **`s8tc_prep_up_kernel<Wide>(x_bf16, idx, m, hidden, top_k, x_qs, x_ds, wl)`** — `__launch_bounds__(256)`; total_blks = m·(hidden>>5); gtid = bid·256 + tid; blk = gtid>>2; t = tid&3; gmask = 0xF << ((tid&31) & ~3); pdl_wait; Wide → __shared__ s_e/s_rep_cnt/s_start[k_s8tc_max_slots]; bid == 0 → build_s8tc_worklist_cta256(idx, m·top_k, top_k, s_e, s_rep_cnt, s_start, wl); иначе __shared__ s_uexp/s_umask[k_s8tc_m1_max_slots], s_nuniq; bid == 0 && (tid>>5) == 0 → build_s8tc_worklist_warp0(idx, m·top_k, top_k, s_uexp, s_umask, &s_nuniq, wl, nullptr); blk < total_blks → quantize_block32_q8(x_bf16 + blk·32, t, gmask, x_qs + blk·8, x_ds + blk); pdl_trigger.

### Хелпер записи слота
- **`store_up_slot_val<k_softcap>(mask, mi, top_k, inter, out_col, g_val, u_val, out, delta_gu, swiglu_limit)`** — sl_lo = mi·top_k; tok_mask = top_k ≥ 64 ? mask : (mask >> sl_lo) & ((1<<top_k)−1); tok_mask == 0 → return; delta_gu == null → bits = f32_to_bf16_bits(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit)); по k из __ffsll-битов tok_mask: out[(sl_lo + k)·inter + out_col] = bits; иначе по битам: oi = (sl_lo + k)·inter + out_col; dg = delta_gu[oi]; out[oi] = bf16(swiglu_act(g_val + dg.x, u_val + dg.y, limit)).

### M=1 ядро
- **`moe_up_s8tc_m1_kernel<k_fmt, k_split, k_softcap, E, k_nongated>(x, idx, w, wfactor, hidden, inter, top_k, out, delta_gu, swiglu_limit, act_clamp = 0)`** — `__launch_bounds__(256, 2)`; static_assert !(nongated && (split || softcap)); k_warps = 8; k_tile_bytes; static_assert k_max_decode_m ≤ 8; extern SMEM dyn_smem (align 16); __shared__ uexp/umask[k_s8tc_m1_max_slots], nuniq, s_red_g[2][32], s_red_u[2][32]; tid/warp/lane/gid/gth; n_sb = hidden>>8; n_blks = hidden>>5; k_tile_sb = k_moe_s8tc_k_tile_cols>>8; tile_sb_cap = min(n_sb, k_tile_sb); tile_blks_cap = tile_sb_cap·8; q_qs = (uint32*)dyn_smem; q_ds = (float2*)(dyn_smem + tile_blks_cap·32); pdl_wait; warp == 0 → compact_unique_any_experts_warp0(idx, null, top_k, uexp, umask, null, &nuniq); grp = tid>>2; gmask = 0xF << (lane & ~3); n_sb ≤ k_tile_sb → по b = grp..n_blks шаг 64: quantize_block32_q8(x + b·32, gth, gmask, q_qs + b·8, q_ds + b); __syncthreads; u_count = nuniq; n_blk = (inter + 31)>>5; total_tasks = u_count·n_blk; strip_bytes = n_sb·k_tile_bytes; exp_strips = (nongated ? inter : 2·inter)>>4; wid_k = nongated ? warp>>1 : warp>>2; wid_r = (split || nongated) ? warp&1 : warp&3; wid_gu = split ? (warp>>1)&1 : 0; sb_mid = (n_sb+1)>>1; sb_begin = nongated ? (wid_k·n_sb)>>2 : (wid_k == 0 ? 0 : sb_mid); sb_end = nongated ? ((wid_k+1)·n_sb)>>2 : (wid_k == 0 ? sb_mid : n_sb); load_b(blk): gid == 0 → b0/b1 = q_qs[blk·8 + gth/+4+gth]; load_ds(blk): xd0 = q_ds[blk]; цикл task = blockIdx.x..total_tasks шаг gridDim.x (`#pragma unroll 1`): u = task/n_blk; blk = task − u·n_blk; e = uexp[u]; mask = umask[u]; base_strip = e·exp_strips + (nongated ? blk·2 + wid_r : (split ? blk·2 + wid_r + (wid_gu ? inter>>4 : 0) : blk·4 + wid_r)); w_p = w + base_strip·strip_bytes; acc[4] = 0; row_valid = blk·32 + ((split || nongated) ? wid_r·16 : wid_r·8) < inter; n_sb ≤ k_tile_sb → row_valid && sb_begin < sb_end → по sb < sb_end: s8tc_mma_tile_sb<k_fmt, true, E>(w_p + sb·k_tile_bytes, sb, lane, gid, load_b, load_ds, acc); иначе по sb0 < n_sb шаг k_tile_sb: cur_sb = min(k_tile_sb, n_sb − sb0); blk0 = sb0·8; cur_blks = cur_sb·8; по lb = grp..cur_blks шаг 64: quantize_block32_q8(x + (blk0+lb)·32, …); __syncthreads; t_mid = (cur_sb+1)>>1; t_begin/t_end по wid_k (nongated: 4-частей, иначе 2); load_b_tile/load_ds_tile по blk − blk0; row_valid && t_begin < t_end → по sb: s8tc_mma_tile_sb(…); sb0 + k_tile_sb < n_sb → __syncthreads; gth == 0 → nongated: dst_sm = (wid_k ≥ 2) ? s_red_u[wid_k&1] : s_red_g[wid_k]; lr0 = wid_r·16 + gid; dst_sm[lr0] = acc[0]; [lr0+8] = acc[2]; split: dst_sm = wid_gu ? s_red_u[wid_k] : s_red_g[wid_k]; lr0 = wid_r·16 + gid; …; иначе dst_sm = (gid&1) ? s_red_u[wid_k] : s_red_g[wid_k]; lr0 = wid_r·8 + (gid>>1); dst_sm[lr0] = acc[0]; [lr0+4] = acc[2]; __syncthreads; tid < 32 && blk·32 + tid < inter → wf = expert_factor(wfactor, e); nongated → g_val = (s_red_g[0][tid] + s_red_g[1][tid] + s_red_u[0][tid] + s_red_u[1][tid])·wf; bits = bf16(squared_relu_tanh_act(g_val, act_clamp)); по битам mask: out[slot·inter + blk·32 + tid] = bits; иначе g_val = (s_red_g[0][tid] + s_red_g[1][tid])·wf; u_val = (s_red_u[0][tid] + s_red_u[1][tid])·wf; store_up_slot_val<k_softcap>(mask, 0, top_k, inter, blk·32 + tid, g_val, u_val, out, delta_gu, swiglu_limit); task + gridDim.x < total_tasks → __syncthreads; pdl_trigger.

### Fused worklist builder
- **`build_s8tc_wl_warp0_fused(idx, nslots, top_k, s_uexp, s_umask, s_exp_start, s_nuniq, wl_global)`** — lane; lo = lane < nslots ? pdl_load_gpu_relaxed_i32(idx + lane) : −1; hi = lane + 32 < nslots ? …(idx + lane + 32) : −1; m_lo = __match_any_sync(0xFFFFFFFF, lo); first_lo = lo ≥ 0 && __ffs(m_lo)−1 == lane; b_lo = __ballot_sync(first_lo); n_lo = popc(b_lo); first_lo → u = popc(b_lo & ((1<<lane)−1)); s_uexp[u] = lo; s_umask[u] = m_lo; uc = n_lo; nslots > 32 → __syncwarp; m_hi = match_any(hi); first_hi_local = hi ≥ 0 && __ffs(m_hi)−1 == lane; first_hi_local → по u < n_lo: s_uexp[u] == hi → matched_u = u; matched_u ≥ 0 → s_umask[matched_u] |= m_hi << 32; first_hi = first_hi_local && matched_u < 0; b_hi = ballot(first_hi); first_hi → u = n_lo + popc(b_hi & ((1<<lane)−1)); s_uexp[u] = hi; s_umask[u] = m_hi << 32; uc = n_lo + popc(b_hi); lane == 0 → *s_nuniq = uc; __syncwarp; cnt_lo = lane < uc ? popcll(s_umask[lane]) : 0; cnt_hi = lane + 32 < uc ? … : 0; scan_lo/scan_hi = cnt; shfl_up-префикс (off = 1..16; uc > 32 → и scan_hi); total_lo = shfl(scan_lo, 31); start_lo = scan_lo − cnt_lo; start_hi = total_lo + scan_hi − cnt_hi; lane < uc → s_exp_start[lane] = start_lo; lane + 32 < uc → s_exp_start[lane+32] = start_hi; wl_global != null → scatter_u(u, start, cnt): u ≥ uc → return; wl->uexp[u] = s_uexp[u]; exp_start[u] = start; exp_cnt[u] = cnt; по битам s_umask[u]: p++; wl->sorted_tok[p] = sl/top_k; sorted_slot[p] = sl; scatter_u(lane, start_lo, cnt_lo); uc > 32 → scatter_u(lane+32, start_hi, cnt_hi); lane == 0 → wl->n_active = uc.
- **`s8tc_build_worklist_wide_kernel(idx, nslots, top_k, wl)`** — `__launch_bounds__(256)`; __shared__ s_e/s_rep_cnt/s_start[k_s8tc_max_slots]; pdl_wait; build_s8tc_worklist_cta256(idx, nslots, top_k, s_e, s_rep_cnt, s_start, wl); pdl_trigger.

### Run SB
- **`moe_up_run_sb<k_fmt, BT, k_precompute_off, E>(w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks, sb_begin, sb_end, lane, gid, gth, acc[BT][4])`** — k_tile_bytes; static_assert k_max_decode_m ≤ 8; t0 = 2·gth; n_x_q = n_x_blks·8; k_precompute_off → static_assert BT == 1; off_g0 = (gid < m_chunk) ? s_tok[gid]·n_x_q + gth : −1; off_00/off_10 по t0/t0+1; load_b: off_g0 ≥ 0 → idx_q = off_g0 + xb·8; b0/b1 = x_qs[idx_q/+4]; load_ds: xd0/xd1 = x_ds[off_00/10 + xb] или (0,0); по sb < sb_end: s8tc_mma_tile_sb_bt<k_fmt, false, 1, E>(…); иначе load_b: mi = bt·8 + gid; mi < m_chunk → idx_q = s_tok[mi]·n_x_q + xb·8 + gth; load_ds: m0 = bt·8 + t0; xd0/xd1 по m0/m0+1; по sb: s8tc_mma_tile_sb_bt<k_fmt, false, BT, E>(…).

### Persistent ядро
- **`moe_up_s8tc_persistent_kernel<k_fmt, k_split, k_softcap, k_emit_q8, k_fuse_wl, MaxBT, KWarps, E, k_nongated>(wl, idx, nslots, top_k, x_qs, x_ds, w, wfactor, hidden, inter, out_bf16, inter_qs, inter_ds, delta_gu, swiglu_limit, act_clamp = 0)`** — `__launch_bounds__(KWarps·128, …)` (CUDA ≥ 1000: KWarps == 4 ? 1 : (MaxBT == 2 ? 2 : 3); иначе KWarps == 4 ? 2 : 3); static_assert !(nongated && (split || softcap || KWarps != 2)); MaxBT ∈ {1,2}; KWarps == 2 || (KWarps == 4 && MaxBT == 1); !k_fuse_wl || MaxBT == 1; k_tile_bytes; k_max_decode_m ≤ 8; __shared__ s_tok/s_slot[MaxBT·8], s_g/s_u[KWarps][8][32]; blk = blockIdx.x; u = blockIdx.y; tid/wid/lane; pdl_wait; !k_fuse_wl → u ≥ wl->n_active → trigger; return; cnt = wl->exp_cnt[u]; cnt ≤ 0 → trigger; e = wl->uexp[u]; start = wl->exp_start[u]; k_fuse_wl → __shared__ s_uexp/s_umask/s_exp_start/s_nuniq; wid == 0 → build_s8tc_wl_warp0_fused(idx, nslots, top_k, s_uexp, s_umask, s_exp_start, &s_nuniq, (blk == 0 && u == 0) ? wl : null); __syncthreads; u ≥ s_nuniq → trigger; e = s_uexp[u]; start = s_exp_start[u]; fused_mask = s_umask[u]; cnt = popcll(fused_mask); cnt ≤ 0 → trigger; gid/gth; n_sb = hidden>>8; n_x_blks = hidden>>5; wid_k = nongated ? wid>>1 : wid>>2; wid_r = (split || nongated) ? wid&1 : wid&3; wid_gu = split ? (wid>>1)&1 : 0; strip_bytes = n_sb·k_tile_bytes; exp_strips = (nongated ? inter : 2·inter)>>4; base_strip = e·exp_strips + (nongated ? blk·2 + wid_r : (split ? blk·2 + wid_r + (wid_gu ? inter>>4 : 0) : blk·4 + wid_r)); w_strip = w + base_strip·strip_bytes; KWarps == 4 || nongated → sb_begin = (wid_k·n_sb)>>2; sb_end = ((wid_k+1)·n_sb)>>2; иначе sb_mid = (n_sb+1)>>1; sb_begin/sb_end = wid_k == 0 ? 0/sb_mid : sb_mid/n_sb; warp_valid = (k_emit_q8 || (blk·32 + ((split || nongated) ? wid_r·16 : wid_r·8) < inter)) && sb_begin < sb_end; цикл chunk < cnt шаг MaxBT·8 (`#pragma unroll 1`): m_chunk = min(MaxBT·8, cnt − chunk); has_bt1 = MaxBT == 2 && m_chunk > 8; !k_fuse_wl → tid < m_chunk: pos = start + chunk + tid; s_tok[tid] = wl->sorted_tok[pos]; (!k_emit_q8 || delta_gu) → s_slot[tid] = wl->sorted_slot[pos]; k_fuse_wl → tid < 64: (fused_mask >> tid) & 1 → rank = popcll(fused_mask & ((1<<tid)−1)); rank ∈ [chunk, chunk+8) → s_tok[rank−chunk] = tid/top_k; (!k_emit_q8 || delta_gu) → s_slot[rank−chunk] = tid; __syncthreads; acc[MaxBT][4] = 0; warp_valid → MaxBT == 2 → has_bt1 ? moe_up_run_sb<…, 2, false, …> : k_bt1_pre = (k_fmt != q4_k); moe_up_run_sb<…, 1, k_bt1_pre, …>(… reinterpret_cast<float(&)[1][4]>(acc[0])); MaxBT == 1 → k_bt1_pre = (k_fmt != q4_k || KWarps == 2); moe_up_run_sb<…, 1, k_bt1_pre, …>; col = blk·32 + lane; по bt < MaxBT (MaxBT > 1: bt > 0 && !has_bt1 → break; bt > 0 → __syncthreads): m_base = bt·8; m_bt = min(8, m_chunk − m_base); t0 = 2·gth; t1 = t0+1; nongated → dst_sm = (wid_k ≥ 2) ? s_u[wid_k&1] : s_g[wid_k]; lr0 = wid_r·16 + gid; lr1 = lr0+8; t0 < m_bt → dst_sm[t0][lr0] = acc[bt][0]; [lr1] = acc[bt][2]; t1 < m_bt → dst_sm[t1][lr0] = acc[bt][1]; [lr1] = acc[bt][3]; split → dst_sm = wid_gu ? s_u[wid_k] : s_g[wid_k]; lr0/lr1 как nongated; иначе dst_sm = (gid&1) ? s_u[wid_k] : s_g[wid_k]; lr0 = wid_r·8 + (gid>>1); lr1 = lr0+4; …; __syncthreads; wid < m_bt && (k_emit_q8 || col < inter) → wf = expert_factor(wfactor, e); v = 0; nongated → g_val = (s_g[0][wid][lane] + s_g[1][wid][lane] + s_u[0][wid][lane] + s_u[1][wid][lane])·wf; v = round_bf16(squared_relu_tanh_act(g_val, act_clamp)); иначе g_val = s_g[0][wid][lane] + s_g[1][wid][lane]; u_val = s_u[0][wid][lane] + s_u[1][wid][lane]; KWarps == 4 → g_val/u_val += s_[g/u][2/3][wid][lane]; g_val *= wf; u_val *= wf; delta_gu → oi = s_slot[m_base + wid]·inter + col; dg = delta_gu[oi]; g_val += dg.x; u_val += dg.y; v = round_bf16(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit)); k_emit_q8 → amax = warp_reduce_max(|v|); d/inv_d; valid = valid_quant_amax(amax); quant_scale_pair(amax, 127, d, inv_d); q = valid ? clamp(__float2int_rn(v·inv_d), −127, 127) : 0; b0 = q & 0xFF; b1 = shfl_xor(b0, 1); b2 = shfl_xor(b0, 2); b3 = shfl_xor(b1, 2); pos_blk = (start + chunk + m_base + wid)·(inter>>5) + blk; (lane&3) == 0 → inter_qs[pos_blk·8 + (lane>>2)] = b0 | b1<<8 | b2<<16 | b3<<24; sum_q = q; shfl_xor-сумма (16..1); lane == 0 → inter_ds[pos_blk] = (d, d·sum_q); иначе oi = s_slot[m_base + wid]·inter + col; out_bf16[oi] = f32_to_bf16_bits(v); chunk + MaxBT·8 < cnt → __syncthreads; pdl_trigger.

### Shared-ядро
- **`s8tc_quantize_x_q8_kernel(x_bf16, m, hidden, x_qs, x_ds)`** — `__launch_bounds__(256)`; total_blks = m·(hidden>>5); blk = (blockIdx.x·256 + tid)>>2; t = tid&3; gmask; pdl_wait; blk < total_blks → quantize_block32_q8(x_bf16 + blk·32, t, gmask, x_qs + blk·8, x_ds + blk); pdl_trigger.
- **`moe_up_shared_s8tc_kernel<k_fmt, k_split, k_softcap, KWarps, E>(wl, idx, m, nslots, top_k, x_qs, x_ds, w, wfactor, hidden, inter, inter_qs, inter_ds, delta_gu, swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs, sh_up_ds, shared_inter, sh_inter_qs, sh_inter_ds)`** — `__launch_bounds__(KWarps·128, …)` (CUDA ≥ 1000: KWarps == 4 ? 1 : 3; иначе KWarps == 4 ? 2 : 3); static_assert KWarps ∈ {2, 4}; k_tile_bytes; k_max_decode_m ≤ 8; __shared__ s_tok[8], s_slot[8], s_g/s_u[KWarps][8][32]; blk = blockIdx.x; by = blockIdx.y; tid/wid/lane; n_x_blks = hidden>>5; pdl_wait; by == 0 → sh_blks = shared_inter>>5; blk ≥ sh_blks → trigger; return; pol = l2::policy<E>; k_ch_per_warp = KWarps == 4 ? 2 : 4; по cl < k_ch_per_warp (`#pragma unroll 1`): ch = wid·k_ch_per_warp + cl; row = blk·32 + ch; row_q_off = row·hidden; row_d_off = row·n_x_blks; по m0 < m шаг 2 (`#pragma unroll 1`): has1 = m0+1 < m; g0/g1/u0/u1 = 0; по kb = lane..n_x_blks шаг 32: gq0/gq1 = l2::ld_stream<E>(sh_gate_qs + row_q_off + kb·32 / +16, pol); gd = quant_f16_to_f32(ld_ro_weight_u16(sh_gate_ds + row_d_off + kb)); xb0 = m0·n_x_blks + kb; xq00/xq01 = pdl_load_gpu_relaxed_u4(x_qs + xb0·8 / +4); xd0 = pdl_load_gpu_relaxed_f32(&x_ds[xb0].x); g0 = fmaf(gd·xd0, dp4a_u4(gq0, xq00) + dp4a_u4(gq1, xq01), g0); uq0/uq1/ud аналогично по sh_up_*; u0 = fmaf(ud·xd0, dp4a_u4(uq0, xq00) + dp4a_u4(uq1, xq01), u0); has1 → xb1/xq10/xq11/xd1; g1/u1 = fmaf(gd/ud·xd1, dp4a…, …); gv0 = warp_reduce_sum(g0); uv0 = warp_reduce_sum(u0); lane == 0 → sig = 1/(1 + expf(−gv0)); s_g[0][m0][ch] = round_bf16((gv0·sig)·uv0); has1 → gv1/uv1; lane == 0 → s_g[0][m0+1][ch] = round_bf16((gv1·sig)·uv1); __syncthreads; wid < m → v = s_g[0][wid][lane]; amax = warp_reduce_max(|v|); d/inv_d/valid/quant_scale_pair/amax 127; q = clamp(round(v·inv_d), −127, 127) или 0; b0 = q & 0xFF; b1/b2/b3 = shfl_xor(b0, 1/2, и b1 xor 2); dst_blk = wid·sh_blks + blk; (lane&3) == 0 → sh_inter_qs[dst_blk·8 + (lane>>2)] = b0 | b1<<8 | b2<<16 | b3<<24; sum_q = q; shfl_xor-сумма; lane == 0 → sh_inter_ds[dst_blk] = (d, d·sum_q); pdl_trigger; return; u = by − 1; blk ≥ inter>>5 → trigger; return; __shared__ s_uexp/s_umask/s_exp_start/s_nuniq, s_fused_mask; wid == 0 → build_s8tc_wl_warp0_fused(idx, nslots, top_k, s_uexp, s_umask, s_exp_start, &s_nuniq, (blk == 0 && u == 0) ? wl : null); __syncthreads; u ≥ s_nuniq → trigger; e = s_uexp[u]; start = s_exp_start[u]; m_u = s_umask[u]; tid == 0 → s_fused_mask = m_u; cnt = popcll(m_u); cnt ≤ 0 → trigger; __syncthreads; gid/gth; n_sb = hidden>>8; wid_k = wid>>2; wid_r = split ? wid&1 : wid&3; wid_gu = split ? (wid>>1)&1 : 0; strip_bytes; exp_strips = (2·inter)>>4; base_strip = e·exp_strips + (split ? blk·2 + wid_r + (wid_gu ? inter>>4 : 0) : blk·4 + wid_r); w_strip = w + base_strip·strip_bytes; KWarps == 4 → sb_begin/sb_end = четверти n_sb по wid_k; иначе половина; цикл chunk < cnt шаг 8 (`#pragma unroll 1`): m_chunk = min(8, cnt − chunk); tid < 64: mask = s_fused_mask; бит tid → rank = popcll(mask & ((1<<tid)−1)); rank ∈ [chunk, chunk+8) → s_tok[rank−chunk] = tid/top_k; delta_gu → s_slot[rank−chunk] = tid; __syncthreads; acc[1][4] = 0; sb_begin < sb_end → moe_up_run_sb<k_fmt, 1, false, E>(w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks, sb_begin, sb_end, lane, gid, gth, acc); t0/t1; split → dst_sm = wid_gu ? s_u[wid_k] : s_g[wid_k]; lr0 = wid_r·16 + gid; lr1 = lr0+8; t0 < m_chunk → dst_sm[t0][lr0] = acc[0][0]; [lr1] = acc[0][2]; t1 < m_chunk → …acc[0][1]/[0][3]; иначе dst_sm = (gid&1) ? s_u[wid_k] : s_g[wid_k]; lr0 = wid_r·8 + (gid>>1); lr1 = lr0+4; …; __syncthreads; col = blk·32 + lane; wid < m_chunk → wf = expert_factor(wfactor, e); g_val = s_g[0][wid][lane] + s_g[1][wid][lane]; u_val = s_u[0][wid][lane] + s_u[1][wid][lane]; KWarps == 4 → += s_[g/u][2][wid][lane] + s_[g/u][3][wid][lane]; g_val *= wf; u_val *= wf; delta_gu → oi = s_slot[wid]·inter + col; dg; g_val += dg.x; u_val += dg.y; v = round_bf16(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit)); amax = warp_reduce_max(|v|); d/inv_d/valid/quant_scale_pair/q/b0..b3 (как выше); pos_blk = (start + chunk + wid)·(inter>>5) + blk; (lane&3) == 0 → inter_qs[pos_blk·8 + (lane>>2)] = …; sum_q = q; shfl_xor-сумма; lane == 0 → inter_ds[pos_blk] = (d, d·sum_q); chunk + 8 < cnt → __syncthreads; pdl_trigger.

### Лончеры
- **`launch_prep_up(x_bf16, idx, m, hidden, top_k, s, enable_pdl, stream)`** — wide = m·top_k > k_s8tc_m1_max_slots; total_blks = m·(hidden>>5); grid = max(1, (total_blks + 63)/64); CUDA_CHECK(pdl_launch(s8tc_prep_up_kernel<wide>, dim3(grid), dim3(256), 0, stream, enable_pdl, x_bf16, idx, m, hidden, top_k, s.x_qs, s.x_ds, s.wl)).
- **`launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, k_fuse_wl, MaxBT, KWarps = 2>(s, idx, x_qs, x_ds, m, w, wfactor, split, nongated, softcap, evict_first, enable_pdl, shape, out_bf16, delta_gu, stream)`** — nslots = m·top_k; max_active = min(nslots, experts); n_blk = (inter + 31)>>5; grid = dim3(n_blk, max_active); nongated → KWarps == 2 → dispatch_evict → k_fn = moe_up_s8tc_persistent_kernel<k_fmt, false, false, k_emit_q8, k_fuse_wl, MaxBT, 2, k_ev, true>; pdl_launch(k_fn, grid, dim3(KWarps·128), 0, stream, enable_pdl, s.wl, idx, nslots, top_k, x_qs, x_ds, w, wfactor, hidden, inter, out_bf16, s.inter_qs, s.inter_ds, delta_gu, swiglu_limit, act_clamp); return; иначе SEPPIA_UNREACHABLE; for_bools(split, softcap, evict_first) → k_fn = <k_fmt, k_sp, k_sc, k_emit_q8, k_fuse_wl, MaxBT, KWarps, k_ev, false>; pdl_launch(…).
- **`launch_up_s8tc_persistent_fmt<k_fmt, k_emit_q8, k_fuse_wl>(s, idx, x_qs, x_ds, m, w, wfactor, split, nongated, softcap, evict_first, enable_pdl, sms, shape, out_bf16, delta_gu, stream)`** — !k_fuse_wl && m > 8 → launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, false, 2, 2>(…); return; launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, k_fuse_wl, 1, 2>(…).
- **`launch_up_s8tc_fmt<k_fmt>(x_bf16, m, idx, w, wfactor, split, nongated, softcap, evict_first, enable_pdl, sms, shape, out_bf16, delta_gu, ws, stream)`** — m == 1 → n_blk = (inter + 31)>>5; max_tasks = top_k·n_blk; eff_sms = sms > 0 ? : 128; tile_blks = min(hidden, k_moe_s8tc_k_tile_cols)>>5; dyn_smem = tile_blks·40; grid_x = min(max_tasks, eff_sms·4); nongated → dispatch_evict → k_fn = moe_up_s8tc_m1_kernel<k_fmt, false, false, k_ev, true>; set_dynamic_smem_once(k_fn, dyn_smem, true); pdl_launch(k_fn, dim3(grid_x), dim3(256), dyn_smem, stream, enable_pdl, x_bf16, idx, w, wfactor, hidden, inter, top_k, out_bf16, delta_gu, swiglu_limit, act_clamp); return; for_bools(split, softcap, evict_first) → k_fn = <k_fmt, k_sp, k_sc, k_ev, false>; set_dynamic_smem_once; pdl_launch(dim3(grid_x), dim3(256), dyn_smem, …); return; иначе SEPPIA_CHECK(ws != null, "moe::up(s8tc): m > 1 requires workspace scratch"); s = bind_s8tc_scratch(*ws, m, shape); launch_prep_up(x_bf16, idx, m, hidden, top_k, s, enable_pdl, stream); launch_up_s8tc_persistent_fmt<k_fmt, false, false>(s, null, s.x_qs, s.x_ds, m, w, wfactor, split, nongated, softcap, evict_first, enable_pdl, sms, shape, out_bf16, delta_gu, stream).
- **`detail::up_s8tc_fused_emit_q8(s, x_bf16, idx, m, expert, policy, shape, delta_gu, x_qs, x_ds, has_x_q8, stream)`** — w13 = expert.w13; split/nongated из gate_up; !has_x_q8 → launch_prep_up(…); dispatch_moe_s8tc_fmt(expert.w13_format) → launch_up_s8tc_persistent_fmt<fmt, true, false>(s, null, x_qs, x_ds, m, w13, expert.w13_factor, split, nongated, softcap_act, policy.l2_evict_first, policy.pdl, policy.sms, shape, null, delta_gu, stream); return; nslots = m·top_k; wide = nslots > k_s8tc_m1_max_slots; wide → CUDA_CHECK(pdl_launch(s8tc_build_worklist_wide_kernel, dim3(1), dim3(256), 0, stream, policy.pdl, idx, nslots, top_k, s.wl)); dispatch_moe_s8tc_fmt → wide ? launch_up_s8tc_persistent_fmt<k_f, true, false>(s, null, …) : launch_up_s8tc_persistent_fmt<k_f, true, true>(s, idx, …).
- **`detail::launch_up_shared_fmt<k_fmt, KWarps>(grid, stream, pdl, split, softcap, evict_first, wl, idx, m, nslots, top_k, x_qs, x_ds, w13, w13_factor, hidden, inter, inter_qs, inter_ds, delta_gu, swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs, sh_up_ds, shared_inter, sh_inter_qs, sh_inter_ds)`** — for_bools(split, softcap, evict_first) → k_fn = moe_up_shared_s8tc_kernel<k_fmt, k_sp, k_sc, KWarps, k_ev>; CUDA_CHECK(pdl_launch(k_fn, grid, dim3(KWarps·128), 0, stream, pdl, wl, idx, m, nslots, top_k, x_qs, x_ds, w13, w13_factor, hidden, inter, inter_qs, inter_ds, delta_gu, swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs, sh_up_ds, shared_inter, sh_inter_qs, sh_inter_ds)).
- **`detail::up_s8tc_shared_emit_q8(s, x_bf16, idx, m, expert, shared, policy, shape, delta_gu, x_qs, x_ds, has_x_q8, stream)`** — !has_x_q8 → total_blks = m·(hidden>>5); qgrid = max(1, (total_blks + 63)/64); CUDA_CHECK(pdl_launch(s8tc_quantize_x_q8_kernel, dim3(qgrid), dim3(256), 0, stream, policy.pdl, x_bf16, m, hidden, s.x_qs, s.x_ds)); w13 = expert.w13; split; nslots; max_active = min(nslots, experts); shared_inter = shared.inter(); n_blk = max(inter>>5, shared_inter>>5); grid = dim3(n_blk, 1 + max_active); sh_gate_qs/ds = shared.gate.data/scales; sh_up_qs/ds = shared.up.data/scales; dispatch_moe_s8tc_fmt(expert.w13_format) → launch_up_shared_fmt<k_f, 2>(grid, stream, policy.pdl, split, softcap_act, policy.l2_evict_first, s.wl, idx, m, nslots, top_k, x_qs, x_ds, w13, expert.w13_factor, hidden, inter, s.inter_qs, s.inter_ds, delta_gu, swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs, sh_up_ds, shared_inter, s.sh_inter_qs, s.sh_inter_ds).
- **`detail::up_s8tc(x_bf16, m, idx, expert, out_bf16, policy, stream, shape, delta_gu, ws)`** — SEPPIA_CHECK(supports_moe_s8tc_gate_up(expert.w13_format, expert.gate_up, inter, hidden), "moe::up(s8tc): unsupported format or shape"; top_k ≤ k_s8tc_m1_max_slots, "moe::up(s8tc): top_k exceeds 64"); w = expert.w13; split/nongated; max_m_chunk = max(1, k_s8tc_m1_max_slots/top_k); цикл m0 < m шаг max_m_chunk: mc = min(max_m_chunk, m − m0); x_off = m0·hidden; slot_off = m0·top_k; x_c = x_bf16 + x_off; idx_c = idx + slot_off; out_c = out_bf16 + slot_off·inter; dg_c = delta_gu ? delta_gu + slot_off·inter : null; dispatch_moe_s8tc_fmt(expert.w13_format) → launch_up_s8tc_fmt<fmt>(x_c, mc, idx_c, w, expert.w13_factor, split, nongated, softcap_act, policy.l2_evict_first, policy.pdl, policy.sms, shape, out_c, dg_c, ws, stream).

## src/kernels/moe/mxfp4_decode.cu (1388 строк)

Decode-пути mxfp4 up/down (row_major + mxfp4_col_g32 sparse-col): блочное деко e2m1 → dot с bf16-активациями; grouped-эксперты через ballot-маски. `seppia::kernels::moe::detail`.

### Константы/хелперы
- `k_mask_words = 10`; static_assert k_mask_words·32 ≥ k_mxfp4_max_slots.
- **`e2m1x4_to_s8x4_doubled(nib4)`** — k_pos_lo = 0x03020100; k_pos_hi = 0x0C080604; k_neg_lo = 0xFDFEFF00; k_neg_hi = 0xF4F8FAFC; sel7 = nib4 & 0x7777; pos = __byte_perm(k_pos_lo, k_pos_hi, sel7); neg = __byte_perm(k_neg_lo, k_neg_hi, sel7); return __byte_perm(pos, neg, 0x3210 | ((nib4 & 0x8888) >> 1)) — e2m1-байт → два s8 (low/high byte).
- **`mask_any(m[10])`** — OR всех слов.
- **`mxfp4_pack_lo(a, b)`** — t0 = (a & 0x000F000F) | ((a>>4) & 0x00F000F0); t1 по b; __byte_perm(t0, t1, 0x6420).
- **`mxfp4_pack_hi(a, b)`** — t0 = ((a>>4) & 0x000F000F) | ((a>>8) & 0x00F000F0); t1 по b; __byte_perm(t0, t1, 0x6420).
- **`load_mxfp4_block_words(blk, row_end, w4[4], scale)`** — scale = ue8m0_scale_f32(ld_ro_weight_u8(blk), 0xFC); q = mxfp4_load_qs_u4_safe(blk+1, row_end); w4 = {pack_lo(q.x,q.y), pack_lo(q.z,q.w), pack_hi(q.x,q.y), pack_hi(q.z,q.w)}.
- **`st_gpu_relaxed_u32(ptr, val)`** — CUDA ≥ 700: asm st.relaxed.gpu.global.u32; иначе *ptr = val.
- **`load_mxfp4_block_smem(blk, w4[4], scale)`** — scale = ue8m0_scale_f32(blk[0], 0xFC); ua = (uintptr)(blk+1); rem = ua & 3; a = (uint32*)(ua & ~3); w0..w3 = a[0..3]; rem != 0 → w4_tail = a[4]; bits = rem·8; qx/qy/qz/qw = __funnelshift_r(w0,w1/bits) …; w4 = {pack_lo(qx,qy), pack_lo(qz,qw), pack_hi(qx,qy), pack_hi(qz,qw)}.
- **`dot_mxfp4_words_x(w4[4], scale, x_blk)`** — x0..x3 = pdl_load_gpu_relaxed_u4(x_blk + 0/8/16/24); d = dot_e2m1x8_bf16u4(w4[0], x0, 0) → (w4[1], x1) → (w4[2], x2) → (w4[3], x3); return d·scale.
- **`dot_mxfp4_words_smem(w4[4], scale, s_blk)`** — sx = (uint4*)s_blk; d = dot_e2m1x8_bf16u4(w4[0], sx[0], 0) → …; d·scale.
- **`set4_at(arr[4], idx, val)`** — arr[idx] = val по idx == 0/1/2/3.
- **`group_unique_experts_warp0(s_idx, nslots, s_uexp, s_uoff, s_uslot, s_nuniq, lane)`** — seen_word = 0; nuniq = 0; out_pos = 0; по s0 < nslots: w = shfl(seen_word, s0>>5); (w & (1<<(s0&31))) → continue; e = s_idx[s0]; e < 0 → lane == s0>>5 → seen_word |= 1<<(s0&31); continue; lane == 0 → s_uexp[nuniq] = e; s_uoff[nuniq] = out_pos; по base = (s0 & ~31)..nslots шаг 32: s = base + lane; match = s ≥ s0 && s < nslots && s_idx[s] == e; m_bits = ballot(match); match → rank = popc(m_bits & ((1<<lane)−1)); s_uslot[out_pos + rank] = s; out_pos += popc(m_bits); lane == base>>5 → seen_word |= m_bits; ++nuniq; lane == 0 → s_uoff[nuniq] = out_pos; *s_nuniq = nuniq.
- **`cp_async16_cg(smem_dst, gmem_src)`** — CUDA ≥ 800: asm cp.async.cg.shared.global [dst], [src], 16; иначе uint4-copy.
- **`cp_async_commit_wait0()`** — cp.async.commit_group; cp.async.wait_group 0.
- **`dot_mxfp4_words_smem_multi<k_n>(w4[4], scale, s_base, tok_stride_elems, b_local, cnt, acc[k_n])`** — cnt == 1 → acc[0] += dot_mxfp4_words_smem(w4, scale, s_base + b_local·32); return; d[k_n] = 0; по j < 4: wf[8] = unpack_e2m1x8_f32(w4[j]); по i < k_n (i < cnt): sx = (uint4*)(s_base + i·tok_stride + b_local·32); d[i] = dot_f32x8_bf16u4(wf, sx[j], d[i]); по i: i < cnt → acc[i] = fmaf(d[i], scale, acc[i]).

### Staged-768 ядро
- **`mxfp4_up_staged_768_kernel<k_m1>(x, idx, w, m, inter, top_k, out, act_clamp)`** — `__launch_bounds__(256, 2)`; k_hidden = 768; k_nblocks = 24; k_row_bytes = 24·sizeof(BlockMXFP4); k_pair_bytes = 2·k_row_bytes (static_assert == 816, % 16 == 0); __shared__ s_w[8][k_pair_bytes + 16] (alignas 16, pad 16B против OOB 4B-загрузок); __shared__ s_x[k_m1 ? 1 : 4][768] (uint16); pdl_wait; tid/warp/lane; slot = blockIdx.y; nslots = k_m1 ? top_k : m·top_k; e = pdl_load_dep_i32(idx + slot); e < 0 → pdl_trigger; return; !k_m1 → по w_i < 10: s = w_i·32 + lane; eq = s < nslots && pdl_load_dep_i32(idx + s) == e; match_bits[w_i] = ballot(eq); first_slot = первый бит; first_slot != slot → trigger; return; col_pair0 = blockIdx.x·16 + warp·2; valid_pair = col_pair0 + 1 < inter; valid_pair → w_pair_src = w + (e·inter + col_pair0)·k_row_bytes; по v = lane..k_pair_vecs шаг 32: cp_async16_cg(&s_w[warp][v·16], w_pair_src + v·16); k_m1 → tid < 96: s_x[0][tid·8..] = pdl_load_gpu_relaxed_u4(x + tid·8); cp_async_commit_wait0; __syncthreads; valid_pair → half = lane>>4; gl = lane&15; rptr = &s_w[warp][half·k_row_bytes]; acc = 0; по b = gl..24 шаг 16: load_mxfp4_block_smem(rptr + b·17, w4, sc); acc += dot_mxfp4_words_smem(w4, sc, &s_x[0][b·32]); acc = group_reduce_sum<16>(acc); gl == 0 → out[slot·inter + col_pair0 + half] = eval_up_act_bf16<nongated_sqrelu_tanh>(acc, 0, 0, act_clamp); pdl_trigger; return; иначе cp_async_commit_wait0; __syncthreads; rem[10] = match_bits; while (mask_any(rem) != 0): b_slots[4]/b_toks[4]/cnt = 0; по w_i: while (rem[w_i] && cnt < 4): bit = __ffs−1; rem &= rem−1; s = w_i·32 + bit; b_slots[cnt]/b_toks[cnt] = s / top_k; ++cnt; по i < 4 (i < cnt && tid < 96): s_x[i][tid·8..] = pdl_load_gpu_relaxed_u4(x + b_toks[i]·768 + tid·8); __syncthreads; valid_pair → half/gl; rptr; acc[4] = 0; по b = gl..24 шаг 16: load_mxfp4_block_smem(rptr + b·17, w4, sc); dot_mxfp4_words_smem_multi<4>(w4, sc, &s_x[0][0], 768, b, cnt, acc); по i < cnt: sum = group_reduce_sum<16>(acc[i]); gl == 0 → out[b_slots[i]·inter + col_pair0 + half] = eval_up_act_bf16<nongated_sqrelu_tanh>(sum, 0, 0, act_clamp); __syncthreads; pdl_trigger.

### Up decode
- **`mxfp4_up_decode_kernel<ActMode, Lanes, k_m1>(x, idx, w, m, hidden, inter, top_k, out, swiglu_limit, act_clamp)`** — `__launch_bounds__(256, 2)`; static_assert Lanes ∈ {8, 16, 32}; k_rows_per_cta = 256/Lanes; k_nongated = (ActMode == nongated_sqrelu_tanh); k_split = (gated_split || gated_split_softcap); pdl_wait; tid/lane; gl = tid & (Lanes−1); local_row = tid/Lanes; col = blockIdx.x·k_rows_per_cta + local_row; slot = blockIdx.y; nslots; e = pdl_load_dep_i32(idx + slot); e < 0 → trigger; return; !k_m1 → match_bits[10]/first_slot (как staged-768); first_slot != slot → trigger; return; nblocks = hidden>>5; rb = nblocks·sizeof(BlockMXFP4); rows_per_e = nongated ? inter : 2·inter; ebase = e·rows_per_e; row_g_local = nongated ? col : (split ? col : 2·col); row_u_local = split ? inter + col : 2·col + 1; valid = col < inter; wg_row = w + (ebase + (valid ? row_g_local : 0))·rb; wg_end = wg_row + rb; wu_row/wu_end (nongated → null); k_m1 → acc_g/acc_u = 0; valid → по b = gl..nblocks шаг Lanes: xb = x + b·32; x0..x3 = pdl_load_gpu_relaxed_u4(xb + 0/8/16/24); load_mxfp4_block_words(wg_row + b·17, wg_end, wg4, sg); dg = dot_e2m1x8_bf16u4(wg4[0], x0, 0) → …; acc_g = fmaf(sg, dg, acc_g); !nongated → load_mxfp4_block_words(wu_row + b·17, …, wu4, su); du = dot-цепочка; acc_u = fmaf(su, du, acc_u); acc_g = group_reduce_sum<Lanes>(acc_g); !nongated → acc_u = group_reduce_sum<Lanes>(acc_u); valid && gl == 0 → out[slot·inter + col] = eval_up_act_bf16<ActMode>(acc_g, acc_u, swiglu_limit, act_clamp); иначе rem[10] = match_bits; while (mask_any(rem) != 0): b_slots/b_toks/cnt (как staged); acc_g[4]/acc_u[4] = 0; valid → по b = gl..nblocks шаг Lanes: load_mxfp4_block_words(wg_row + b·17, …, wg4, sg); !nongated → load_mxfp4_block_words(wu_row + b·17, …, wu4, su); off = b·32; по i < 4 (i < cnt): xb = x + b_toks[i]·hidden + off; x0..x3; dg = dot-цепочка(wg4, x*); acc_g[i] = fmaf(sg, dg, acc_g[i]); !nongated → du; acc_u[i] = fmaf(su, du, acc_u[i]); по i < cnt: g_sum = group_reduce_sum<Lanes>(acc_g[i]); u_sum = nongated ? 0 : group_reduce_sum(acc_u[i]); valid && gl == 0 → out[b_slots[i]·inter + col] = eval_up_act_bf16<ActMode>(g_sum, u_sum, swiglu_limit, act_clamp); pdl_trigger.

### Down decode (row-major)
- **`mxfp4_down_decode_kernel<Lanes, SplitU, k_m1, kMaxM>(act, idx, wts, w, m, hidden, inter, top_k, out_f32, split_partials, split_counters)`** — `__launch_bounds__(Lanes·16, (Lanes == 32) ? ((SplitU == 1 && !k_m1) ? 1 : 2) : 3)`; static_assert Lanes ∈ {16, 32}; SplitU ∈ {1,2,4,8}; kMaxM ∈ {4,8,16,32}; SplitU == 1 || SplitU·(k_m1 ? 1 : kMaxM) ≤ 4·k_max_decode_m; k_rows_per_cta = 16; k_nt = Lanes·16; k_smem_act_max = k_m1 ? 4096 : 8192; __shared__ s_act[k_smem_act_max] (uint16, alignas 16; static_assert ≤ 32768); pdl_wait; tid; gl = tid & (Lanes−1); local_row = tid/Lanes; tile = blockIdx.x; ch = tile·16 + local_row; valid = ch < hidden; nblocks = inter>>5; rb = nblocks·sizeof(BlockMXFP4); split = SplitU > 1 ? blockIdx.y : 0;
  - **k_m1**: stage_act = inter ≤ k_smem_act_max; acc = 0; по k = split..top_k шаг SplitU: e = pdl_load_dep_i32(idx + k); e < 0 → continue; wk = pdl_load_dep_f32(wts + k); a_row = act + k·inter; stage_act → по v = tid..inter>>3 шаг k_nt: s_act[v] = pdl_load_gpu_relaxed_u4(a_row + v·8); __syncthreads; partial = 0; valid → w_row = w + (e·hidden + ch)·rb; w_end = w_row + rb; по b = gl..nblocks шаг Lanes: load_mxfp4_block_words(w_row + b·17, w_end, w4, sc); partial += stage_act ? dot_mxfp4_words_smem(w4, sc, s_act + b·32) : dot_mxfp4_words_x(w4, sc, a_row + b·32); stage_act → __syncthreads; dot = group_reduce_sum<Lanes>(partial); valid && gl == 0 → acc = fmaf(wk, dot, acc); SplitU == 1 → valid && gl == 0 → out_f32[ch] = acc; pdl_trigger; return; иначе __shared__ s_last; p_off = (tile·SplitU + split)·16 + local_row; gl == 0 → __stcg(split_partials + p_off, valid ? acc : 0); __syncthreads; tid == 0 → ticket = atom.add.acq_rel.gpu.global.u32(split_counters + tile, 1); s_last = ticket == SplitU−1 ? 1 : 0; s_last → st_gpu_relaxed_u32(split_counters + tile, 0); __syncthreads; s_last && tid < 16 → out_ch = tile·16 + tid; out_ch < hidden → base = tile·SplitU·16 + tid; sum = Σ_sp __ldcg(split_partials + base + sp·16); out_f32[out_ch] = sum; pdl_trigger; return.
  - **иначе (multi-M)**: __shared__ s_idx/s_wts/s_uexp[k_mxfp4_max_slots], s_uoff[max+1], s_uslot[max], s_tok_acc[kMaxM][16], s_nuniq; nslots = m·top_k; по s = tid..nslots шаг k_nt: s_idx[s] = idx[s]; s_wts[s] = wts[s]; по i = tid..m·16 шаг k_nt: s_tok_acc[i>>4][i&15] = 0; __syncthreads; tid < 32 → group_unique_experts_warp0(s_idx, nslots, s_uexp, s_uoff, s_uslot, &s_nuniq, tid); __syncthreads; nuniq = s_nuniq; по wave: wave·SplitU < nuniq: u = wave·SplitU + ((wave&1) ? SplitU−1−split : split); u ≥ nuniq → continue; e = s_uexp[u]; beg/end = s_uoff[u]/[u+1]; w_row = valid ? w + (e·hidden + ch)·rb : null; w_end; по pos = beg..end шаг 4: cnt = min(4, end − pos); part[4] = 0; chunk_blks = cnt == 1 ? 256 : (cnt == 2 ? 128 : 64); chunk_stride = chunk_blks·32; по b0 < nblocks шаг chunk_blks: cur_blks = min(chunk_blks, nblocks − b0); cur_u4 = cur_blks·4; elem_off = b0·32; по i < 4 (i < cnt): sl = s_uslot[pos+i]; a_src = act + sl·inter + elem_off; s_dst = (uint4*)(s_act + i·chunk_stride); по v = tid..cur_u4 шаг k_nt: s_dst[v] = pdl_load_gpu_relaxed_u4(a_src + v·8); __syncthreads; valid → по bl = gl..cur_blks шаг Lanes: load_mxfp4_block_words(w_row + (b0+bl)·17, w_end, w4, sc); dot_mxfp4_words_smem_multi<4>(w4, sc, s_act, chunk_stride, bl, cnt, part); __syncthreads; по i < 4 (i < cnt): dot = group_reduce_sum<Lanes>(part[i]); valid && gl == 0 → sl = s_uslot[pos+i]; mi = sl/top_k; s_tok_acc[mi][local_row] = fmaf(s_wts[sl], dot, s_tok_acc[mi][local_row]); __syncthreads; SplitU == 1 → по idx_out = tid..m·16 шаг k_nt: mi = idx_out>>4; r = idx_out&15; out_ch = tile·16 + r; out_ch < hidden → out_f32[mi·hidden + out_ch] = s_tok_acc[mi][r]; pdl_trigger; иначе __shared__ s_last; tile_base = split_partials + tile·SplitU·kMaxM·16; по idx_out: __stcg(tile_base + (split·kMaxM + mi)·16 + r, out_ch < hidden ? s_tok_acc[mi][r] : 0); __syncthreads; tid == 0 → ticket = atom.add.acq_rel(split_counters + tile); s_last = ticket == SplitU−1; s_last → reset; __syncthreads; s_last → по idx_out: sum = Σ_sp __ldcg(tile_base + (sp·kMaxM + mi)·16 + r); out_f32[mi·hidden + out_ch] = sum; pdl_trigger.

### Sparse-col (mxfp4_col_g32) ядра
- **`mxfp4_down_sparse_col_m1_kernel<kSplitG>(act, idx, wts, w, hidden, inter, top_k, out_f32, split_partials, split_counters)`** — `__launch_bounds__(256, 2)`; static_assert kSplitG ∈ {1, 2}; k_tile_d = 64; k_blk_bytes = sizeof(BlockMXFP4); __shared__ s_red[8][64], s_last; pdl_wait; tid/warp/lane; d_tile = blockIdx.x; part_idx = blockIdx.y; total_parts = top_k·kSplitG; slot = kSplitG == 1 ? part_idx : part_idx>>1; sg = kSplitG == 1 ? 0 : part_idx&1; d0 = d_tile·64; half_d = hidden>>1; j = (d0>>1) + lane; n_groups = inter>>5; group_bytes = hidden·k_blk_bytes; e = pdl_load_dep_i32(idx + slot); t0/t1 = 0; e ≥ 0 → g_beg/g_end = kSplitG == 1 ? 0/n_groups : (sg == 0 ? 0/n_groups : n_groups>>1/n_groups); w_e = w + e·n_groups·group_bytes; a_row = act + slot·inter; по g = g_beg + warp..g_end шаг 8: bits = pdl_load_gpu_relaxed_u16(a_row + g·32 + lane); nz = ballot((bits & 0x7FFF) != 0); nz == 0 → continue; a_val = bf16_bits_to_f32(bits); w_g = w_e + g·group_bytes; sc2 = uint16 @ w_g + d0 + lane·2; cols = w_g + hidden; g0/g1 = 0; while (nz != 0): k = __ffs−1; nz &= nz−1; ak = shfl(a_val, k); q = ld_ro_weight_u8(cols + k·half_d + j); s8 = e2m1x4_to_s8x4_doubled(q); g0 = fmaf(ak, (float)(int8_t)s8, g0); g1 = fmaf(ak, (float)(int8_t)(s8>>8), g1); t0 = fmaf(g0, ue8m0_scale_half_f32(sc2 & 0xFF), t0); t1 = fmaf(g1, ue8m0_scale_half_f32(sc2 >> 8), t1); s_red[warp][2·lane] = t0; s_red[warp][2·lane+1] = t1; __syncthreads; tid < 64 → sum = Σ_w_i s_red[w_i][tid]; val = e ≥ 0 ? sum·pdl_load_dep_f32(wts + slot) : 0; total_parts == 1 → out_f32[d0 + tid] = val; иначе p_off = (d_tile·total_parts + part_idx)·64 + tid; __stcg(split_partials + p_off, val); total_parts == 1 → pdl_trigger; return; __syncthreads; tid == 0 → ticket = atom.add.acq_rel(split_counters + d_tile); s_last = ticket == total_parts−1; s_last → st_gpu_relaxed_u32(split_counters + d_tile, 0); __syncthreads; s_last && tid < 64 → base = d_tile·total_parts·64 + tid; sum = Σ_p __ldcg(split_partials + base + p·64); out_f32[d0 + tid] = sum; pdl_trigger.
- **`mxfp4_down_sparse_col_multi_kernel<SplitU, kMaxM>(act, idx, wts, w, m, hidden, inter, top_k, out_f32, split_partials, split_counters)`** — `__launch_bounds__(256, 2)`; static_assert SplitU ∈ {1,2,4,8,16}, kMaxM ∈ {4,8,16,32}; k_tile_d = 64; k_nt = 256; __shared__ s_idx/s_wts/s_uexp/s_uoff/s_uslot, s_tok_acc[kMaxM][64], s_red[8][64], s_nuniq, s_last; pdl_wait; tid/warp/lane; d_tile = blockIdx.x; split = SplitU > 1 ? blockIdx.y : 0; d0/half_d/j/n_groups/group_bytes; nslots = m·top_k; по s: s_idx/s_wts; по i = tid..m·64: s_tok_acc[i>>6][i&63] = 0; __syncthreads; tid < 32 → group_unique_experts_warp0; __syncthreads; nuniq; по wave: u = wave·SplitU + ((wave&1) ? SplitU−1−split : split); u ≥ nuniq → continue; e/beg/end; w_e = w + e·n_groups·group_bytes; по pos = beg..end шаг 4: cnt; sl_arr[4]; t0[4]/t1[4] = 0; по g = warp..n_groups шаг 8: a_val[4]/nz[4] = 0; union_nz = 0; по i < cnt: bits = pdl_load_gpu_relaxed_u16(act + sl_arr[i]·inter + g·32 + lane); nz[i] = ballot((bits & 0x7FFF) != 0); union_nz |= nz[i]; a_val[i] = bf16_bits_to_f32(bits); union_nz == 0 → continue; w_g = w_e + g·group_bytes; sc2 = uint16 @ w_g + d0 + lane·2; cols = w_g + hidden; g0[4]/g1[4] = 0; while (union_nz != 0): k = __ffs−1; union_nz &= −; q = ld_ro_weight_u8(cols + k·half_d + j); s8 = e2m1x4_to_s8x4_doubled(q); w0/w1 = (float)(int8_t)s8 / (s8>>8); по i < cnt ((nz[i]>>k)&1) → ak = shfl(a_val[i], k); g0[i] = fmaf(ak, w0, g0[i]); g1[i] = fmaf(ak, w1, g1[i]); sc0/sc1 = ue8m0_scale_half_f32(sc2 &/>> 8); по i < cnt: t0[i] = fmaf(g0[i], sc0, t0[i]); t1[i] = fmaf(g1[i], sc1, t1[i]); по i < cnt: s_red[warp][2·lane] = t0[i]; s_red[warp][2·lane+1] = t1[i]; __syncthreads; tid < 64 → sum = Σ_w_i s_red[w_i][tid]; sl = sl_arr[i]; mi = sl/top_k; s_tok_acc[mi][tid] = fmaf(s_wts[sl], sum, s_tok_acc[mi][tid]); __syncthreads; SplitU == 1 → по idx_out = tid..m·64 шаг 256: mi = idx_out>>6; r = idx_out&63; out_f32[mi·hidden + d0 + r] = s_tok_acc[mi][r]; pdl_trigger; иначе tile_base = split_partials + d_tile·SplitU·m·64; по idx_out: __stcg(tile_base + (split·m + mi)·64 + r, s_tok_acc[mi][r]); __syncthreads; tid == 0 → ticket/s_last/reset; __syncthreads; s_last → по idx_out: sum = Σ_sp __ldcg(tile_base + (sp·m + mi)·64 + r); out_f32[mi·hidden + d0 + r] = sum; pdl_trigger.

### Лончеры
- **`launch_mxfp4_up_lanes<ActMode, Lanes>(x_bf16, m, idx, w_ptr, out_bf16, policy, stream, shape)`** — k_rpc = 256/Lanes; grid = dim3(ceil_div(inter, k_rpc), m·top_k); m == 1 → pdl_launch(mxfp4_up_decode_kernel<ActMode, Lanes, true>, grid, dim3(256), 0, stream, policy.pdl, x, idx, w, 1, hidden, inter, top_k, out, swiglu_limit, act_clamp); иначе <…, false> с m.
- **`launch_mxfp4_down_lanes<Lanes>(act_bf16, m, idx, wts, w_ptr, out_f32, ws, split_u, policy, stream, shape)`** — n_tiles = down_tiles(hidden); block = dim3(Lanes·16); sp_buf = split_u > 1 ? (float*)ws.scratch : null; sp_cnt = split_u > 1 ? ws.counters : null; grid = dim3(n_tiles, split_u); m == 1 → split_u == 4 → mxfp4_down_decode_kernel<Lanes, 4, true, 4> с sp_buf/sp_cnt; иначе <Lanes, 1, true, 4> с null; return; m ≤ 4 → split_u == 8 → <Lanes, 8, false, 4>; split_u == 4 → <Lanes, 4, false, 4>; иначе <Lanes, 1, false, 4>; return; m ≤ 8 → split_u == 4 → <Lanes, 4, false, 8>; иначе <Lanes, 1, false, 8>; return; m ≤ 16 → split_u == 2 → <Lanes, 2, false, 16>; иначе <Lanes, 1, false, 16>; return; grid1 = dim3(n_tiles, 1); <Lanes, 1, false, 32>.
- **`launch_mxfp4_down_sparse_col(act_bf16, m, idx, wts, w_ptr, out_f32, ws, policy, stream, shape)`** — n_dtiles = hidden/64; row_bytes = hidden·4; has_counters = ws.counters && ws.counter_bytes ≥ n_dtiles·4; sp_buf = ws.scratch; sp_cnt = ws.counters; m == 1 → max_parts = (scratch && has_counters) ? scratch_bytes/row_bytes : 0; can_split2 = inter ≥ 512 && max_parts ≥ top_k·2 && n_dtiles·top_k < sms·2; can_split1 = top_k == 1 || max_parts ≥ top_k; can_split2 → mxfp4_down_sparse_col_m1_kernel<2>, grid(n_dtiles, top_k·2); return; can_split1 → <1>, grid(n_dtiles, top_k); return; <multi, 1, 4>, grid(n_dtiles, 1); return; split_u = 1; scratch && counters && sms > 0 → max_splits = scratch_bytes/(m·row_bytes); nslots = m·top_k; max_splits ≥ 16 && nslots ≥ 16 && n_dtiles·16 ≤ sms·2 → 16; ≥ 8 && nslots ≥ 8 && n_dtiles·8 ≤ sms·2 → 8; ≥ 4 && nslots ≥ 4 && n_dtiles·4 ≤ sms·2 → 4; ≥ 2 && nslots ≥ 2 && n_dtiles·2 ≤ sms·2 → 2; grid = dim3(n_dtiles, split_u); launch_multi(split_c, max_m_c) → mxfp4_down_sparse_col_multi_kernel<k_su, k_mm>, sp_buf/sp_cnt при k_su > 1; dispatch_m: m ≤ 4 → <4>; m ≤ 8 → <8>; m ≤ 16 → <16>; иначе <32>; split_u → dispatch_m(<split_u>).
- **`pick_mxfp4_down_split_u(m, n_tiles, top_k, sms, ws_ready)`** — !ws_ready || sms ≤ 0 → 1; nslots = m·top_k; m == 1 → top_k ≥ 4 && n_tiles < sms ? 4 : 1; target_ctas = sms·2; m ≤ 4 → nslots ≥ 8 && n_tiles·4 < sms → 8; nslots ≥ 4 && n_tiles < target_ctas → 4; иначе 1; m ≤ 8 → nslots ≥ 4 && n_tiles < target_ctas ? 4 : 1; m ≤ 16 → nslots ≥ 2 && n_tiles < target_ctas ? 2 : 1; иначе 1.

### Публичное API
- **`supports_mxfp4_up_decode(expert, m, shape, delta_gu)`** — w13_format != mxfp4 || w13_layout != row_major || w13_factor != null → false; !is_supported_moe_act_layout(gate_up, act) → false; delta_gu != null → false; m ∉ [1, k_mxfp4_max_decode_m] || top_k < 1 || m·top_k > k_mxfp4_max_slots → false; return hidden > 0 && inter > 0 && hidden % 32 == 0 && inter % 32 == 0.
- **`supports_mxfp4_down_decode(expert, m, shape, conv_w)`** — w2_format != mxfp4 || w2_factor != null → false; w2_layout == mxfp4_col_g32 → hidden % 64 != 0 → false; иначе w2_layout != row_major → false; conv_w != null → false; m/top_k/slots-проверки как up; return hidden/inter % 32 == 0.
- **`up_mxfp4_decode(x_bf16, m, idx, expert, out_bf16, policy, stream, shape)`** — SEPPIA_CHECK(supports_mxfp4_up_decode(expert, m, shape, null), "moe::up_mxfp4_decode: unsupported shape or expert"); w_ptr = expert.w13; mode = resolve_up_act_mode(gate_up, shape); mode == nongated_sqrelu_tanh && hidden == 768 && inter % 16 == 0 → grid(inter/16, m·top_k); m == 1 → pdl_launch(mxfp4_up_staged_768_kernel<true>, grid, dim3(256), 0, stream, policy.pdl, x, idx, w, 1, inter, top_k, out, act_clamp); иначе <false> с m; return; nblocks = hidden>>5; dispatch_up_act_mode(mode) → nblocks ≤ 24 → launch_mxfp4_up_lanes<mode, 8>; ≤ 48 → <mode, 16>; иначе <mode, 32>.
- **`down_mxfp4_decode(act_bf16, m, idx, wts, expert, out_f32, ws, policy, stream, shape)`** — SEPPIA_CHECK(supports_mxfp4_down_decode(expert, m, shape, null), "moe::down_mxfp4_decode: unsupported shape or expert"); w_ptr = expert.w2; w2_layout == mxfp4_col_g32 → launch_mxfp4_down_sparse_col(…); return; n_tiles = down_tiles(hidden); ws_ready = scratch && scratch_bytes ≥ decode_split_u_bytes(hidden) && counters && counter_bytes ≥ decode_counter_bytes(m, shape); split_u = pick_mxfp4_down_split_u(m, n_tiles, top_k, policy.sms, ws_ready); nblocks = inter>>5; nblocks ≤ 32 → launch_mxfp4_down_lanes<16>(…); иначе <32>.

## src/kernels/moe/nvfp4_bf16tc.cuh (1477 строк)

Header-only: nvfp4-веса × bf16-активации через bf16 Tensor Cores (mma_m16n8k16_bf16) для MoE up/down; worklist-построение; epilogue-полисы (StoreF32/StoreSlotsF32/ScaledResidualAdd/SigmoidGateAdd/HcWrite/Conv4Residual). `seppia::kernels::moe` (+ `detail`). Пространство имён `SEPPIA_NVFP4_BF16TC_NS` (по умолчанию `portable`).

### namespace nvfp4_epilogue
- **`StoreF32`** — k_is_slots = false; k_is_conv = false; `{float* out; const float* y_shared}`; operator()(n, ch, hidden, acc): off = n·hidden + ch; y_shared → acc += pdl_load_gpu_relaxed_f32(y_shared + off); out[off] = round_bf16(acc).
- **`StoreSlotsF32`** — k_is_slots = true; `{float* slots_f32}`; store_slot(slot, ch, hidden, val): slots_f32[slot·hidden + ch] = val.
- **`ScaledResidualAdd`** — `{float* dst; const float* y_shared; const float* scale}`; operator(): off; y_shared → acc += …; s = scale ? …(scale + n) : 1.0f; dst[off] = fmaf(s, acc, dst[off]).
- **`SigmoidGateAdd`** — `{float* dst; const float* y_shared; const float* gate; bool per_token_gate = true}`; operator(): off; y_shared → acc += …; logit = per_token_gate ? gate[n] : gate[off]; g = 1/(1 + expf(−logit)); dst[off] = fmaf(g, acc, dst[off]).
- **`HcWrite<DstIsF32>`** — `{void* hc_state; const float* hc_inject; const void* y_shared; const void* shared_gate; int hc_count = 4; bool y_shared_is_f32; bool shared_gate_is_f32}`; operator(): val = acc; y_shared → sh_v = y_shared_is_f32 ? f32 : bf16_bits_to_f32(u16); shared_gate → logit (f32/bf16 по shared_gate[n]); sh_g = sigmoid; val = DstIsF32 ? fmaf(sh_g, sh_v, val) : round_bf16(fmaf(sh_g, sh_v, val)); иначе val += sh_v (или round_bf16); injp = hc_inject + n·hc_count; tok_base = n·hc_count·hidden + ch; DstIsF32 → dst = (float*)hc_state; по s < hc_count (hc_count == 4 → #pragma unroll): dst[tok_base + s·hidden] = fmaf(injp[s], val, dst[off]); иначе dst = (uint16_t*)hc_state; prev = bf16_bits_to_f32(dst[off]); dst[off] = f32_to_bf16_bits(fmaf(injp[s], val, prev)).
- **`Conv4Residual<Tree>`** — k_is_conv = true; `{const float* conv_w; float* conv_state; float* out; float* conv_hist; const uint64_t* tree_mask}`; apply(tile, m, hidden, sbuf[k_max_m][k_tile]): detail::apply_down_epilogue<k_tile, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask, hidden).

### Структуры/загрузка чанков
- **`Nvfp4Worklist`** (alignas 16) — `{int32 n_chunks; int32 pad[3]; int32 chunk_exp/chunk_start/chunk_cnt/sorted_tok/sorted_slot[k_nvfp4_max_slots]}`; static_assert sizeof ≤ k_nvfp4_wl_bytes.
- **`Nvfp4Chunk`** — `{uint4 q; uint16 s}`; **`Nvfp4WeightPair`** — `{Nvfp4Chunk r0, r1}`.
- **`load_nvfp4_chunk<E>(codes, scales, c, pol)`** — ch.q = l2::ld_stream_256b<E>(codes + c·16, pol); ch.s = l2::ld_u16_hinted<E>(scales + c·2, pol).

### MMA-хелперы
- **`mma_nvfp4_bf16_word(w0, w1, sc0, sc1, xw, d[4])`** — SEPPIA_HAS_BLACKWELL_CVT → nvfp4::bf16x2_from_e2m1x4(w0, a[4]); (w1, b[4]); по k < 4: ca = hmul2(a[k], sc0); cb = hmul2(b[k], sc1); am0 = {a[0], b[0], a[1], b[1]}; mma_m16n8k16_bf16(d, am0, xw.x, xw.y); am1 = {a[2], b[2], a[3], b[3]}; mma(d, am1, xw.z, xw.w); иначе bf16x2_from_e2m1x2_pair_sw(w0, a0, a1); (w1, b0, b1); ca0/ca1 = hmul2(·, sc0); cb0/cb1 = hmul2(·, sc1); am0 = {ca0, cb0, ca1, cb1}; mma(d, am0, xw.x, xw.y); pair_sw(w0>>16, a0, a1); (w1>>16, b0, b1); ca2/ca3/cb2/cb3; am1; mma(d, am1, xw.z, xw.w).
- **`mma_nvfp4_bf16_stream_x(r0, r1, xrow, c, d[4])`** — s0_lo/s0_hi = e4m3x2_to_bf16x2_splat(r0.s); s1_lo/s1_hi = (r1.s); xp = xrow ? (uint8*)(xrow + c·32) : null; x0 = xp ? pdl_load_dep_u4(xp + 0) : 0; mma_nvfp4_bf16_word(r0.q.x, r1.q.x, s0_lo, s1_lo, x0, d); x1 = (+16) → q.y; x2 = (+32) → q.z с s*_hi; x3 = (+48) → q.w с s*_hi.
- **`mma_nvfp4_bf16_u4(r0, r1, x0..x3, d[4])`** — splat-масштабы; word(r0.q.x, r1.q.x, s0_lo, s1_lo, x0, d); q.y с x1; q.z/q.w с s*_hi и x2/x3.

### Worklist
- **`build_nvfp4_worklist_cta128(idx, nslots, top_k, wl)`** — __shared__ s_e/s_cnt/s_pos[k_nvfp4_max_slots], s_warp_c[4], s_warp_k[4]; tid/wid/lane; e0_in = tid < nslots ? idx[tid] : −1; e1_in = tid + 128 < nslots ? idx[tid+128] : −1; s_e[tid]/[tid+128]; s_cnt = 0; all_lt_256 = syncthreads_and(e0_in < 256 && e1_in < 256); all_lt_256 → rank0 = (tid < nslots && e0_in ≥ 0) ? atomicAdd(&s_cnt[e0_in], 1) : −1; rank1 аналогично; __syncthreads; exp0 = 2·tid; exp1 = exp0+1; c0/c1 = s_cnt[exp0/1]; k0/k1 = (c+7)>>3; sum_c/sum_k; shfl_up-префикс sc_c/sc_k; lane == 31 → s_warp_c/k[wid]; __syncthreads; wid == 0 && lane < 4 → shfl_up-префикс по 4; __syncthreads; woff_c/woff_k; base_pos0 = woff_c + sc_c − sum_c; base_pos1 = base_pos0 + c0; base_chk0 = woff_k + sc_k − sum_k; base_chk1 = base_chk0 + k0; s_pos[exp0/1]; по ci < k0/k1: wl->chunk_exp/chunk_start/chunk_cnt[base_chk + ci] = exp / base_pos + ci·8 / min(8, c − ci·8); tid == 127 → wl->n_chunks = s_warp_k[3]; __syncthreads; rank0 ≥ 0 → p = s_pos[e0_in] + rank0; wl->sorted_tok[p] = tid/top_k; sorted_slot[p] = tid; rank1 аналогично (tid + 128); __syncthreads; return; иначе tid == 0 → n_chunks = 0; pos = 0; по i < nslots: e = s_e[i]; e < 0 || s_cnt[i] != 0 → continue; start = pos; по j = i..nslots: s_e[j] == e → s_cnt[j] = 1; sorted_tok[pos] = j/top_k; sorted_slot[pos] = j; ++pos; cnt = pos − start; по off < cnt шаг 8: chunk_exp/chunk_start/chunk_cnt[n_chunks] = e / start + off / min(8, cnt − off); ++n_chunks; wl->n_chunks = n_chunks; __syncthreads.
- **`load_bf16_tile128_to_smem(src, row_idx, m_chunk, k_cols, k_base, smem_x[4][34])`** — stride 34 u4 (против bank-conflict); tid; row = tid>>4; hl = tid&15; t = hl>>2; v = hl&3; row < m_chunk → k_off = k_base + hl·8; smem_x[v][row·4 + t] = k_off < k_cols ? pdl_load_dep_u4(src + row_idx[row]·k_cols + k_off) : 0; иначе 0.
- **`store_bf16tc_swiglu<k_softcap>(oi, ag, au, delta_gu, out, swiglu_limit)`** — delta_gu → dg = pdl_load_gpu_relaxed_f32x2(delta_gu + oi); ag += dg.x; au += dg.y; out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au, swiglu_limit)).
- **`launch_nvfp4_build_worklist(idx, m, top_k, wl, enable_pdl, stream)`** — объявление (реализация в .cu-единице).

### 120a-объявления (SEPPIA_HAS_SM120A)
`up_nvfp4_bf16tc_120a`, `down_nvfp4_bf16tc_120a`, `down_nvfp4_bf16tc_slots_120a`, `down_nvfp4_bf16tc_residual_120a`, `down_nvfp4_bf16tc_sigmoid_gate_120a`, `down_nvfp4_bf16tc_hc_write_120a` — объявления (реализации в nvfp4_bf16tc_120a.cu).

### Decode-ядро up
- **`moe_up_nvfp4_bf16tc_decode_kernel<k_split, k_softcap, E, k_nongated>(x, idx, w, ws, wfactor, m, hidden, inter, top_k, out, delta_gu, swiglu_limit, act_clamp = 0)`** — `__launch_bounds__(k_up_warps_bf16tc·32, 8)` (k_up_warps_bf16tc = 4); static_assert !(nongated && (split || softcap)); __shared__ red[4][32][4], s_mask, s_expert; lane/warp/g/t; tile = blockIdx.x; slot = blockIdx.y; nslots = m·top_k; pdl_wait; pdl_trigger; lo = lane < nslots ? idx[lane] : −1; hi = lane + 32 < nslots ? … : −1; e = idx[slot]; e < 0 → return; mask = slot_mask(e, lo, hi); __ffsll(mask)−1 != slot → return; tid == 0 → s_mask = mask; s_expert = e; n_chunks = hidden>>5; row_cb = hidden>>1; row_sb = hidden>>4; exp_base = e·(nongated ? inter : 2·inter); r0_local = split ? tile·8 + g : tile·16 + g; r1_local = split ? inter + r0_local : r0_local + 8; v0/v1 (nongated: < inter; split: < inter; иначе < 2·inter); w0/s0/w1/s1 = w/ws + (exp_base + r0/r1_local)·row_cb/row_sb; tok_bits = (1<<top_k)−1; on = g < m && ((mask >> (g·top_k)) & tok_bits) != 0; xrow = on ? x + g·hidden : null; wpol = l2::policy<E>; load_wp(f, c): f.r0 = v0 ? load_nvfp4_chunk<E>(w0, s0, c, wpol) : {0,0}; f.r1 аналогично; d[4] = 0; c = 4·warp + t; nxt; c < n_chunks → load_wp(nxt, c); while (c < n_chunks) (`#pragma unroll 1`): cur = nxt; cn = c + 16; cn < n_chunks → load_wp(nxt, cn); mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xrow, c, d); c = cn; по v < 4: red[warp][lane][v] = d[v]; __syncthreads; warp != 0 → return; exp_id = s_expert; smask = s_mask; factor = ld_ro_weight_f32(wfactor + exp_id); s[4] = 0; по ww < 4, v < 4: s[v] += red[ww][lane][v]; s[v] *= factor; n0 = 2t; n1 = 2t+1; nongated → p0 = tile·16 + g; p1 = p0 + 8; emit_ng_tok(n, v0_f, v1_f): km = n < m ? (smask >> (n·top_k)) & tok_bits : 0; km == 0 → return; a0/a1 = bf16(squared_relu_tanh_act(v, act_clamp)); по k из __ffs(km)−1: base = (n·top_k + k)·inter; p0 < inter → out[base + p0] = a0; p1 < inter → out[base + p1] = a1; emit(n0, s[0], s[2]); emit(n1, s[1], s[3]); !split → u0..u3 = shfl_xor(s[0..3], 4); (g&1) == 0 → p0 = tile·8 + (g>>1); p1 = p0 + 4; emit_tok(n, g0, up0, g1, up1): km; delta_gu == null → a0/a1 = bf16(swiglu_act<k_softcap>); по k: out[base + p0/p1]; иначе store_bf16tc_swiglu по p0/p1; emit_tok(n0, s[0], u0, s[2], u2); emit_tok(n1, s[1], u1, s[3], u3); split → p = tile·8 + g; p < inter → emit_split_tok(n, gv, uv): km; delta_gu == null → a = bf16(swiglu_act(gv, uv)); по k: out[(n·top_k + k)·inter + p] = a; иначе store_bf16tc_swiglu; emit_split_tok(n0, s[0], s[2]); emit_split_tok(n1, s[1], s[3]).

### Combine-ядро down
- **`moe_down_nvfp4_bf16tc_combine_kernel<kMaxM, kDownPar, kSingleK512, E, Epilogue>(act, idx, wts, w, ws, wfactor, m, hidden, inter, top_k, epilogue)`** — `__launch_bounds__(k_down_groups_bf16tc·kDownPar·32, kDownPar == 4 ? 1 : 2)` (k_down_groups_bf16tc = 4); k_down_warps = 4·kDownPar; k_part_stages = 2; k_topk_cap = 8; k_ybuf_stride = k_tile + 2 (stride 18 → 8·18 = 144 = 16 mod 32, без bank-conflict); __shared__ part[2][k_down_warps][4][32], ybuf[kMaxM][8][18], uexp/umask/swts[8·kMaxM], s_valid_mask, nuniq; lane/warp/g/t; tile = blockIdx.x; nslots = m·top_k; warp == 0 → lo/hi (kMaxM > 4 → hi); swts[lane]/[lane+32]; valid_mask = ballot(lo ≥ 0) | ballot(hi ≥ 0)<<32; по remaining: s = __ffsll−1; e = shfl(s < 32 ? lo : hi, s&31); mask = slot_mask(e, lo, hi); remaining &= ~mask; lane == 0 → uexp[u] = e; umask[u] = mask; lane == 0 → nuniq = u; s_valid_mask; __syncthreads; u_count = nuniq; p = warp/4; j_warp = warp&3; c0 = 4·j_warp + t; n_k_chunks = inter>>5; row_cb = inter>>1; row_sb = inter>>4; r0_local = tile·k_tile + g; r1_local = r0_local + 8; v0/v1 = r < hidden; wpol; tok_bits; **xrow(u)**: kmask = g < m ? (umask[u] >> (g·top_k)) & tok_bits : 0; kmask != 0 ? act + (g·top_k + __ffs(kmask)−1)·inter : null; **load_w(u, c, f)**: ebase = uexp[u]·hidden; row0/row1 = ebase + r0/r1_local; f.r0 = v0 ? load_nvfp4_chunk<E>(w + row0·row_cb, ws + row0·row_sb, c, wpol) : {0,0}; f.r1 аналогично; p < u_count && (kSingleK512 || c0 < n_k_chunks) → load_w(p, c0, nxt); pdl_wait; pdl_trigger; stage = 0; цикл base < u_count шаг kDownPar (`#pragma unroll 1`): st = k_part_stages > 1 ? stage : 0; u = base + p; d[4] = 0; kSingleK512 → cur = nxt; u + kDownPar < u_count → load_w(u + kDownPar, c0, nxt); u < u_count → mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xrow(u), c0, d); иначе u < u_count → xr = xrow(u); c = c0; while (c < n_k_chunks) (`#pragma unroll 1`): cur = nxt; cn = c + 16; cn < n_k_chunks → load_w(u, cn, nxt); иначе u + kDownPar < u_count && c0 < n_k_chunks → load_w(u + kDownPar, c0, nxt); mma_nvfp4_bf16_stream_x(cur.r0, cur.r1, xr, c, d); c = cn; по v < 4: part[st][warp][v][lane] = d[v]; __syncthreads; u < u_count → sum = 0; по grp < 4: sum += part[st][p·4 + grp][j_warp][lane]; sum = round_bf16(sum·ld_ro_weight_f32(wfactor + uexp[u])); n = 2t + (j_warp&1); ch_local = g + ((j_warp>>1)<<3); n < m → km = (umask[u] >> (n·top_k)) & tok_bits; по k из __ffs(km)−1: ybuf[n][k][ch_local] = sum; stage ^= 1; __syncthreads; valid_mask = s_valid_mask; Epilogue::k_is_slots → total = nslots·k_tile; по idx_o = tid..total шаг blockDim.x: r = idx_o & (k_tile−1); sl = idx_o>>4; n = sl/top_k; k = sl − n·top_k; ch = tile·k_tile + r; ch < hidden → val = (valid_mask >> sl) & 1 ? __fmul_rn(swts[sl], ybuf[n][k][r]) : 0; epilogue.store_slot(sl, ch, hidden, val); k_is_conv → __shared__ sbuf[k_max_m][k_tile]; tid < k_tile·m → r = tid & (k_tile−1); n = tid>>4; acc = 0; по k < top_k: sl = n·top_k + k; valid → acc = fadd_rn(acc, fmul_rn(swts[sl], ybuf[n][k][r])); sbuf[n][r] = round_bf16(acc); __syncthreads; epilogue.apply(tile, m, hidden, sbuf); иначе tid < k_tile·m → r/n/ch; ch < hidden → acc = 0; по k < top_k: valid → acc += …; epilogue(n, ch, hidden, acc).

### Persistent-ядро up
- **`moe_up_nvfp4_bf16tc_persistent_kernel<k_split, k_softcap, k_smem_wl, E, k_nongated>(x, idx, wl, w, ws, wfactor, m, hidden, inter, top_k, out, delta_gu, swiglu_limit, act_clamp = 0)`** — `__launch_bounds__(128, 4)`; static_assert !(nongated && (split || softcap)); union SmemBuf {uint4 x[4][34]; float gu[32][8]}; __shared__ smem, s_tok[8], s_slot[8], smem_wl (conditional_t<k_smem_wl, Nvfp4Worklist, int32>); tid/wid/lane/g/t; grid_x = gridDim.x; n_col_tiles = nongated ? (inter+63)>>6 : (inter+31)>>5; n_k_chunks = hidden>>5; row_cb/row_sb; wpol; pdl_wait; active_wl = wl; k_smem_wl → build_nvfp4_worklist_cta128(idx, m·top_k, top_k, &smem_wl); active_wl = &smem_wl; n_chunks = k_smem_wl ? smem_wl.n_chunks : pdl_load_gpu_relaxed_i32(&active_wl->n_chunks); total_work = n_chunks·n_col_tiles; цикл work = blockIdx.x..total_work шаг grid_x (`#pragma unroll 1`): ch = work/n_col_tiles; col_tile = work − ch·n_col_tiles; e/start/m_chunk = (k_smem_wl ? прямой : pdl_load_gpu_relaxed_i32) chunk_exp/start/cnt[ch]; tid < m_chunk → s_tok/s_slot[tid] = sorted_tok/slot[start + tid]; __syncthreads; nongated → local_r0 = col_tile·64 + wid·16 + g; local_r1 = local_r0 + 8; valid0/1 = local_r < inter; split → is_up = wid>>1; local_ch0 = col_tile·32 + (wid&1)·16 + g; local_ch1 = +8; valid0/1 = local_ch < inter; local_r0 = is_up ? inter + local_ch0 : local_ch0; local_r1 аналогично; иначе local_r0 = col_tile·64 + wid·16 + g; local_r1 = +8; valid0/1 = local_r < 2·inter; exp_base = e·(nongated ? inter : 2·inter); w0/s0/w1/s1; acc[4] = 0; цикл k_base < hidden шаг 128 (`#pragma unroll 1`): load_bf16_tile128_to_smem(x, s_tok, m_chunk, hidden, k_base, smem.x); c = (k_base>>5) + t; r0/r1 = {0,0}; c < n_k_chunks → valid0 → r0 = load_nvfp4_chunk<E>(w0, s0, c, wpol); valid1 → r1; __syncthreads; mma_nvfp4_bf16_u4(r0, r1, smem.x[0][g·4+t], smem.x[1][…], smem.x[2][…], smem.x[3][…], acc); __syncthreads; wfac = ld_ro_weight_f32(wfactor + e); t0 = 2t; t1 = t0+1; nongated → t0 < m_chunk → sb = s_slot[t0]·inter; valid0 → out[sb + local_r0] = bf16(squared_relu_tanh_act(acc[0]·wfac, act_clamp)); valid1 → out[sb + local_r1] = …(acc[2]·wfac); t1 < m_chunk → …(acc[1]/acc[3]); !split → a0..a3 = acc·wfac; u0..u3 = shfl_xor(a, 4); (g&1) == 0 → ch0 = col_tile·32 + wid·8 + (g>>1); ch1 = ch0 + 4; t0 < m_chunk → sb; ch0 < inter → store_bf16tc_swiglu(sb + ch0, a0, u0, …); ch1 → (sb + ch1, a2, u2); t1 → (sb + ch0, a1, u1); (sb + ch1, a3, u3); split → wid < 2 → gr0 = wid·16 + g; gr1 = gr0 + 8; smem.gu[gr0][t0] = acc[0]·wfac; [gr0][t1] = acc[1]·wfac; [gr1][t0] = acc[2]·wfac; [gr1][t1] = acc[3]·wfac; __syncthreads; wid ≥ 2 → lr0 = (wid−2)·16 + g; lr1 = lr0 + 8; ch0 = col_tile·32 + lr0; ch1 = ch0 + 8…; t0 < m_chunk → sb; ch0 < inter → store_bf16tc_swiglu(sb + ch0, smem.gu[lr0][t0], acc[0]·wfac, …); ch1 → (sb + ch1, smem.gu[lr1][t0], acc[2]·wfac); t1 → smem.gu[lr0][t1]/acc[1], smem.gu[lr1][t1]/acc[3]; work + grid_x < total_work → __syncthreads; pdl_trigger.

### Persistent-ядро slots
- **`moe_down_nvfp4_bf16tc_slots_persistent_kernel<E>(act, wl, wts, w, ws, wfactor, hidden, inter, slots_f32)`** — `__launch_bounds__(128, 4)`; __shared__ smem_x[4][34], s_slot[8], s_tw[8]; tid/wid/lane/g/t; grid_x; n_row_tiles = (hidden + 63)>>6; n_k_chunks = inter>>5; row_cb = inter>>1; row_sb = inter>>4; wpol; pdl_wait; n_chunks = wl->n_chunks; total_work = n_chunks·n_row_tiles; цикл work (как выше): ch/row_tile; e/start/m_chunk из wl; tid < m_chunk → sl = wl->sorted_slot[start + tid]; s_slot[tid] = sl; s_tw[tid] = wts[sl]; __syncthreads; r0 = row_tile·64 + wid·16 + g; r1 = r0 + 8; valid0/1 = r < hidden; exp_base = e·hidden; w0/s0/w1/s1; acc[4] = 0; цикл k_base < inter шаг 128: load_bf16_tile128_to_smem(act, s_slot, m_chunk, inter, k_base, smem_x); c = (k_base>>5) + t; rw0/rw1 = 0; c < n_k_chunks → valid0 → load_nvfp4_chunk; valid1 → load; __syncthreads; mma_nvfp4_bf16_u4(rw0, rw1, smem_x[0..3][g·4+t], acc); __syncthreads; wfac = ld_ro_weight_f32(wfactor + e); t0/t1; t0 < m_chunk → base = s_slot[t0]·hidden; tw = s_tw[t0]; valid0 → slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0]·wfac)); valid1 → [base + r1] = …(acc[2]·wfac); t1 < m_chunk → …(acc[1]/acc[3]); work + grid_x < total_work → __syncthreads; pdl_trigger.

### Epilogue-редукция
- **`nvfp4_down_reduce_epilogue_kernel<Epilogue>(slots_f32, idx, m, hidden, top_k, epilogue)`** — `__launch_bounds__(128)`; tid; tile = blockIdx.x; mi = blockIdx.y·k_max_m + (tid>>4); r = tid&15; ch = tile·16 + r; pdl_wait; pdl_launch_dependents; k_is_conv → __shared__ sbuf[k_max_m][16]; mi < m && ch < hidden → acc = 0; slot_base = mi·top_k; по k < top_k (`#pragma unroll 1`): idx != null && idx[slot_base + k] < 0 → continue; acc = fadd_rn(acc, slots_f32[(slot_base+k)·hidden + ch]); sbuf[tid>>4][r] = round_bf16(acc); __syncthreads; epilogue.apply(tile, m, hidden, sbuf); иначе mi < m && ch < hidden → acc = 0; по k: …; epilogue(mi, ch, hidden, acc).

### Лончеры
- **`launch_up_nvfp4_bf16tc_impl(x, m, idx, expert, out, wl, policy, shape, stream, delta_gu)`** — w = expert.w13; ws = expert.w13_scale; wf = expert.w13_factor; split/nongated; (m == 1 || (m ≤ k_max_decode_m && policy.block_scaled_mma)) && top_k ≤ 8 → nongated: grid((inter+15)>>4, m·top_k); dispatch_evict → pdl_launch(moe_up_nvfp4_bf16tc_decode_kernel<false, false, k_ev, true>, grid, dim3(128), 0, stream, policy.pdl, x, idx, w, ws, wf, m, hidden, inter, top_k, out, delta_gu, swiglu_limit, act_clamp); return; иначе grid((inter+7)>>3, m·top_k); for_bools(split, softcap_act, l2_evict_first) → <k_sp, k_sc, k_ev, false>; return; sms = policy.sms > 0 ? : 82; n_col_tiles = nongated ? (inter+63)>>6 : (inter+31)>>5; max_chunks = m·top_k; grid_x = max(1, min(max_chunks·n_col_tiles, sms·8)); smem_wl = wl == null; nongated → for_bools(smem_wl, l2_evict_first) → moe_up_nvfp4_bf16tc_persistent_kernel<false, false, k_sm, k_ev, true>, dim3(grid_x), dim3(128); return; for_bools(split, softcap_act, smem_wl, l2_evict_first) → <k_sp, k_sc, k_sm, k_ev, false>.
- **`launch_down_nvfp4_bf16tc_combine_epilogue<Epilogue>(act, m, idx, wts, expert, policy, shape, stream, epilogue)`** — w = expert.w2; sc = expert.w2_scale; wf = expert.w2_factor; grid(down_tiles(hidden)); m1 = m == 1; par4 = policy.cc ≥ 90 || policy.has_clusters; single_k512 = inter == 512; for_bools(m1, par4, single_k512, l2_evict_first) → k_max_m_t = m1 ? 1 : k_max_decode_m; k_par = par4 ? 4 : 2; pdl_launch(moe_down_nvfp4_bf16tc_combine_kernel<k_max_m_t, k_par, k_single, k_ev, Epilogue>, grid, dim3(4·k_par·32), 0, stream, policy.pdl, act, idx, wts, w, sc, wf, m, hidden, inter, top_k, epilogue).
- **`launch_down_nvfp4_bf16tc_slots_persistent_impl(act, m, wl, wts, expert, slots_f32, policy, shape, stream)`** — w/sc/wf; sms; n_row_tiles = (hidden + 63)>>6; max_chunks = m·top_k; grid_x = max(1, min(max_chunks·n_row_tiles, sms·8)); dispatch_evict → pdl_launch(moe_down_nvfp4_bf16tc_slots_persistent_kernel<k_ev>, dim3(grid_x), dim3(128), 0, stream, policy.pdl, act, wl, wts, w, sc, wf, hidden, inter, slots_f32).
- **`launch_down_nvfp4_bf16tc_epilogue<Epilogue>(act, m, idx, wts, expert, ws, policy, shape, stream, epilogue)`** — m ≤ k_max_decode_m && top_k ≤ 8 → launch_down_nvfp4_bf16tc_combine_epilogue(…, epilogue); return; need = nvfp4_down_slots_scratch_bytes(m, shape); SEPPIA_CHECK(ws.scratch && ws.scratch_bytes ≥ need, "moe::down_nvfp4_bf16tc: wide decode requires workspace scratch"); base = ws.scratch; wl = (Nvfp4Worklist*)base; wl_off = align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes); slots_f32 = (float*)(base + wl_off); launch_nvfp4_build_worklist(idx, m, top_k, wl, policy.pdl, stream); launch_down_nvfp4_bf16tc_slots_persistent_impl(act, m, wl, wts, expert, slots_f32, policy, shape, stream); n_tiles = down_tiles(hidden); gy = k_is_conv ? 1 : ceil(m/k_max_decode_m); CUDA_CHECK(pdl_launch(nvfp4_down_reduce_epilogue_kernel<Epilogue>, dim3(n_tiles, gy), dim3(128), 0, stream, policy.pdl, slots_f32, idx, m, hidden, top_k, epilogue)).
- **`launch_down_nvfp4_bf16tc_slots_impl(act, m, idx, wl, wts, expert, slots_f32, policy, shape, stream)`** — m ≤ k_max_decode_m && top_k ≤ 8 → launch_down_nvfp4_bf16tc_combine_epilogue(…, StoreSlotsF32{slots_f32}); return; SEPPIA_CHECK(wl != null, "moe::down_nvfp4_bf16tc_slots: wide decode requires worklist"); launch_down_nvfp4_bf16tc_slots_persistent_impl(act, m, wl, wts, expert, slots_f32, policy, shape, stream).
- **`launch_down_nvfp4_bf16tc_default_impl(act, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, y_shared, ws, policy, shape, stream)`** — conv_w != null → use_tree = tree_mask != null && m > 1; use_tree → launch_down_nvfp4_bf16tc_epilogue(…, Conv4Residual<true>{conv_w, conv_state, out_f32, conv_hist_f32, tree_mask}); иначе Conv4Residual<false>{…, null}; return; launch_down_nvfp4_bf16tc_epilogue(…, StoreF32{out_f32, y_shared}).
- **`launch_down_nvfp4_bf16tc_hc_write_impl(act, m, idx, wts, expert, hc, ws, policy, shape, stream)`** — hc.state_is_f32 → launch_down_nvfp4_bf16tc_epilogue(…, HcWrite<true>{hc.hc_state, hc.hc_inject, hc.y_shared, hc.shared_gate, hc.hc_count, hc.y_shared_is_f32, hc.shared_gate_is_f32}); иначе HcWrite<false>{…}.

