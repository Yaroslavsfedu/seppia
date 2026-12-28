# deep_01 — ПОФАЙЛОВЫЙ СПРАВОЧНИК: `src/core/` + `src/cuda/`

> Проверено по коду на commit `b1394d60`. Каждый файл описан полностью: все структуры/классы/enum/константы и все функции с алгоритмами, формулами и точками синхронизации. Порядок: сначала `src/core/` (35 файлов), затем `src/cuda/` (26 файлов).

---

# ЧАСТЬ I. `src/core/`

---

## src/core/bump.h (51 строка)

Бамповый аллокатор поверх произвольного буфера. Namespace `seppia`.

### `struct Bump`
Поля:
- `std::byte* base = nullptr` — начало буфера (или `nullptr` в режиме «measure only»);
- `std::size_t offset = 0` — текущий смещение-указатель;
- `std::size_t limit = 0` — ёмкость в байтах.

Методы:
- `static constexpr Bump measure() noexcept` — возвращает `{nullptr, 0, 0}`: режим только подсчёта объёма (аллокации дают `nullptr`, но двигают `offset`). Ключ к двухпроходному паттерну «посчитать → аллоцировать → повторить».
- `static Bump over(void* data, std::size_t bytes)` — обёртка над чужим буфером. Валидация: `data == nullptr` → `throw std::invalid_argument("bump: null buffer")`. Возвращает `{(std::byte*)data, 0, bytes}`.
- `template <class T = std::byte> T* alloc(std::size_t count, std::size_t align_bytes = 256)` — основная аллокация:
  1. `Elem = std::conditional_t<std::is_void_v<T>, std::byte, T>` (позволяет `alloc<void>` для «голых байт»);
  2. `nbytes = checked::mul(count, sizeof(Elem))` — checked-умножение (см. `checked.h`: бросает при переполнении);
  3. `at = used_bytes(align_bytes)` = `checked::align_up(offset, align_bytes)`;
  4. `end = checked::add(at, nbytes)`;
  5. если `base != nullptr && end > limit` → `throw std::runtime_error("bump: overflow (need N bytes, limit M bytes)")`;
  6. `offset = end`; возвращает `base != nullptr ? (T*)(base + at) : nullptr`.
  Дефолтное выравнивание 256 байт (страница кэша GPU ×64).
- `Bump fork() const noexcept` — копия `{base, offset, limit}`: ветвление плана для отката (speculative layout).
- `void take_max(const Bump& branch) noexcept` — `offset = max(offset, branch.offset)`: слияние ветвей (принимает худший случай).
- `std::size_t used_bytes(std::size_t align_bytes = 256) const noexcept` — `checked::align_up(offset, align_bytes)`.
- `std::size_t limit_bytes() const noexcept` — геттер `limit`.

Вызовов CUDA нет; чистый CPU-код. Используется `core/layout.h` и планировщиками памяти.

---

## src/core/checked.h (56 строка)

Арифметика с переполнением. Namespace `seppia::checked`, все функции `constexpr`, требуют `std::integral` аргументы; бросают `std::overflow_error`/`std::invalid_argument`.

- `template <std::integral T> constexpr T narrow(std::integral auto value)` — сужающее приведение: если `std::cmp_less(value, 0)` или `!std::in_range<T>(value)` → `throw std::overflow_error("count out of range")`; иначе `static_cast<T>`.
- `constexpr std::size_t add(std::integral auto a, std::integral auto b)` — оба через `narrow<size_t>`; проверка `x > SIZE_MAX - y` → `"sum overflow"`; иначе `x + y`.
- `constexpr std::size_t mul(std::integral auto a, std::integral auto b)` — narrow обоих; проверка `y != 0 && x > SIZE_MAX / y` → `"product overflow"`; иначе `x * y`.
- `constexpr std::size_t ceil_div(std::integral auto value, std::integral auto divisor)` — narrow divisor; `unit == 0` → `invalid_argument("zero divisor")`; иначе делегирует `math::ceil_div` (см. ниже).
- `constexpr std::size_t round_up(std::integral auto value, std::integral auto unit)` — `mul(ceil_div(value, unit), unit)`.
- `constexpr std::size_t align_up(std::integral auto value, std::integral auto alignment)` — если `!math::is_pow2(alignment)` → `invalid_argument("alignment must be a power of two")`; иначе `round_up`.

Зависимость: `core/math.h` (для `is_pow2`/`ceil_div`). Используется повсюду: `bump.h`, `uploader`, `probe`, `nvml.cpp` (`checked::narrow<unsigned int>`).

---

## src/core/check.h (41 строка)

Макро-asserты. Namespace `seppia::detail`:

- `[[noreturn]] inline void check_failed(const char* expr, std::string_view msg, const char* file, int line)` — собирает строку `"file:line: check failed (expr): msg"` и бросает `std::runtime_error`.
- `inline bool as_bool(bool v) noexcept` — identity (нужен для явного `static_cast<bool>` в/macros).
- `[[noreturn]] inline void unreachable_hit(const char* file, int line) noexcept` — `fprintf(stderr, "file:line: unreachable\n")` + `std::abort()`.

Макросы:
- `SEPPIA_CHECK(cond, msg)` — `do { if (!as_bool(static_cast<bool>(cond))) check_failed(#cond, msg, __FILE__, __LINE__); } while(false)`. Строгое типизирование через `static_cast<bool>` (запрет implicit-conversion warnings).
- `SEPPIA_UNREACHABLE()` — вызывает `unreachable_hit`.

---

## src/core/convert.h (284 строки)

Числовые конверсии float↔низкие форматы, **host+device** (`SEPPIA_CONVERT_HD` = `__host__ __device__ __forceinline__` под nvcc, иначе `constexpr`). Namespace `seppia`.

### Вспомогательные (`convert_detail`)
- `float u32_to_f32(uint32_t u)` — под `__CUDA_ARCH__`: `__uint_as_float(u)`; иначе `std::bit_cast<float>(u)`.
- `uint32_t f32_to_u32(float v)` — симметрично (`__float_as_uint` / `bit_cast`).

### Конверсии в float
- `float ue8m0_to_f32(uint8_t bits)` — формат E8M0 (scale-блок FP8/MX): `bits == 0xFF` → NaN-паттерн `0x7FC00000` (quiet NaN); `bits == 0x00` → `0x00400000` = 2^-126 (минимальная нормализованная, convention «0 ⇒ 2^-127»? нет: код даёт 2^-126); иначе `(uint32_t(bits) << 23)` → битовое представление float с экспонентой = bits. Т.е. значение = 2^(bits-127).
- `float ue8m0_to_f32_half(uint8_t bits)` — «половинный» вариант (MX-блоки с общим scale): `0xFF` → NaN; `bits < 2` → `0x00200000 << bits` (субформальные 2^-127·2^bits); иначе `((bits-1) << 23)` → 2^(bits-128)? Точнее: экспонента = bits-1, значение = 2^(bits-1-127).
- `float e2m1_nibble_to_f32(uint8_t nib)` — FP4 E2M1 (4 бита: sign|exp|mant): `mag = nib & 7`; `abs_u = mag==0 ? 0 : mag==1 ? 0x3F000000 (1.0) : ((126 + (mag>>1)) << 23) | ((mag&1) << 22)`; знак: `(nib & 8) << 28` (бит 7 → бит 31). Значения: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (и отрицательные).
- `float fp8_e5m2_to_f32(uint8_t bits)` — E5M2: `sign = (bits & 0x80) << 24`; `exp = (bits >> 2) & 0x1F`; `mant = bits & 3`. Ветвление:
  - `exp == 0`: если `mant == 0` → ±0 (`sign`); иначе денормал: цикл `while ((m & 0x04) == 0) { m <<= 1; --e; }` при старте `e = 127 - 14 = 113`, затем `m &= 3`, результат `sign | (e << 23) | (m << 21)` (2 бита мантиссы → биты 22..21).
  - `exp == 31`: Inf/NaN: `nan_payload = mant ? (0x00400000 | (mant << 21)) : 0`; результат `sign | 0x7F800000 | nan_payload`.
  - иначе: `sign | ((exp + 112) << 23) | (mant << 21)` (bias 15→127: +112).
- `float bf16_to_f32(uint16_t bits)` — `bit_cast<float>((uint32_t)bits << 16)` (bf16 = старшие 16 бит float).
- `float f16_to_f32(uint16_t bits)` — E5M10-десятеричная раскладка: `sign = (bits & 0x8000) << 16`; `exp = (bits >> 10) & 0x1F`; `mant = bits & 0x3FF`. Ветки: exp==0 (денормал/ноль: цикл нормализации `while ((m & 0x400) == 0) { m <<= 1; --e; }` при `e = 127-14 = 113`, затем `m &= 0x3FF`, `sign | (e<<23) | (m<<13)`); exp==31 (Inf/NaN: `nan_payload = mant ? 0x00400000 | (mant<<13) : 0`); иначе `sign | ((exp + 112) << 23) | (mant << 13)`.

### Конверсии из float
- `uint16_t f32_to_bf16(float value)` — RNE-округление: `u = bit_cast<uint32_t>(value)`; если `(u & 0x7FFFFFFF) > 0x7F800000` (NaN) → `(u >> 16) | 0x0040` (quiet NaN); иначе `bias = 0x7FFF + ((u >> 16) & 1)` (round-half-to-even: добавка 0x7FFF + бит переноса), результат `(u + bias) >> 16`. Переполнение в Inf не обрабатывается отдельно ( mantissa overflow переносится в экспоненту корректно).
- `uint16_t f32_to_f16(float value)` — полный E5M10-энкодер с RNE:
  - `sign = (u >> 16) & 0x8000`; `abs_u = u & 0x7FFFFFFF`;
  - `abs_u >= 0x7F800000`: NaN (`> 0x7F800000`) → `sign | 0x7E00 | ((u >> 13) & 0x3FF)`; Inf → `sign | 0x7C00`;
  - `abs_u < 0x38800000` (меньше минимальной нормализованной f16 2^-14): если `< 0x33000000` (меньше половины минимального денормала → округление в ноль) → только `sign`; иначе денормальный путь: `exp = abs_u >> 23`, `mant = (abs_u & 0x7FFFFF) | 0x800000`, `shift = 126 - exp`, `half = 1 << (shift-1)`, `lsb = (mant >> shift) & 1`, `rounded = (mant + half - 1 + lsb) >> shift` (RNE), результат `sign | rounded`;
  - `abs_u > 0x477FEFFF` (переполнение в Inf f16) → `sign | 0x7C00`;
  - иначе нормальный путь: `exp = (abs_u >> 23) - 112`, `mant = abs_u & 0x7FFFFF`, `bias = 0x0FFF + ((mant >> 13) & 1)`, `combined = (exp << 23) + mant + bias`, результат `sign | (combined >> 13)`.

### FP8 E4M3 ↔ BF16/FP16 (bit-exact таблицы)
- `uint16_t e4m3_to_bf16_bits(uint8_t bits)`:
  - `sign = (bits & 0x80) << 8`; `mag = bits & 0x7F`;
  - нормальный (`mag >= 8`): `norm = (mag == 0x7F) ? 0x7FC0 : ((mag << 4) + 0x3C00)` (0x3C00 = экспонента BF16 для 2^-6: E4M3 bias 7, BF16 bias 127, нормальный минимум E4M3 = 2^-6);
  - денормальный (`mag < 8`): `off = (0xBA986400 >> ((mag & 7) * 4)) & 0xF` — ** упакованная таблица из 8 полу-байтов**: для каждого денормального кода 0..7Stored 4-битный «хвост» BF16-денормалы (0x6,0x4,0x3,0x2,0x1,0x1,0x0,0x0 в порядке mag=7..0); `sub = (mag == 0) ? 0 : (0x3B00 + (off << 5))` (0x3B00 = экспонента BF16-денормала 2^-133? — это минимальная денормальная зона, см. ниже);
  - результат `sign | (mag >= 8 ? norm : sub)`.
- `uint16_t e4m3_to_f16_bits(uint8_t bits)` — аналог для FP16: `norm = (mag == 0x7F) ? 0x7E00 : ((mag << 7) + 0x2000)`; `sub = (mag == 0) ? 0 : (0x1800 + (off << 8))` (0x1800 = FP16-денормальная экспонента 2^-14; `off << 8` сдвигает 4-битный хвост в биты 11..8FP16-денормала).
- `uint32_t e4m3x2_to_bf16x2_bits(uint32_t u)` / `e4m3x2_to_f16x2_bits` — упаковка двух байт: `lo | (hi << 16)` (помечены `dead-wiring-ok: test-hook`).
- `float fp8_e4m3_to_f32(uint8_t bits)` — `u32_to_f32(e4m3_to_bf16_bits(bits) << 16)` (через BF16, bit-exact).
- `float e4m3_pos_to_f32(uint32_t u)` — «положительная» ветка (без знака, для sparse-индексов): `mag = u & 0x7F`; нормальный: `mag == 0x7F ? 0x7FC00000 : ((mag << 20) + 0x3C000000)`; денормальный: `0x3C800000 | (mag << 20)` минус `0x3C800000` (приём «вычесть смещение» для точности); выбор по `mag >= 8`.
- `uint8_t f32_to_fp8_e4m3(float value)` — энкодер с RNE:
  - `u = f32_to_u32(value)`; `sign = (u >> 24) & 0x80`; `abs_u = u & 0x7FFFFFFF`;
  - `abs_u > 0x7F800000` (NaN) → `sign | 0x7F`; `abs_u >= 0x43E00000` (≥ 480, максимум E4M3 = 448? 0x43E00000 = 448.0) →→ насыщающее `sign | 0x7E`;
  - `abs_u < 0x3C800000` (< 2^-6, зона денормалов): если `< 0x3A800000` (< 2^-9, половина минимального денормала) → `sign` (ноль); иначе RNE-сдвиг: `exp = abs_u >> 23`, `mant = (abs_u & 0x7FFFFF) | 0x800000`, `shift = 141 - exp`, `half = 1 << (shift-1)`, `lsb = (mant >> shift) & 1`, `rounded = (mant + half - 1 + lsb) >> shift` → `sign | rounded`;
  - нормальный путь: `exp = abs_u >> 23`, `mant = abs_u & 0x7FFFFF`, `rounded = mant + 0x0007FFFF + ((mant >> 20) & 1)` (RNE к 3 битам мантиссы), `e_fp8 = exp - 120 + (rounded >> 23)`, `m_fp8 = (rounded >> 20) & 7`; если `e_fp8 > 15 || (e_fp8 == 15 && m_fp8 >= 7)` →→ насыщающее `sign | 0x7E`; иначе `sign | (e_fp8 << 3) | m_fp8`.

### `decode_scalar_f32` (inline, host-only)
`std::vector<float> decode_scalar_f32(weights::Storage storage, const std::byte* data, std::size_t bytes, std::size_t numel, std::string_view context, bool allow_fp8 = true)` — десериализация скалярного тензора весов в float32:
- switch по `storage`: `f32` (проверка `bytes == numel*4`, `memcpy`), `bf16` (побайтово `memcpy(&bits, data + i*2, 2)` + `bf16_to_f32`), `f16` (аналогично `f16_to_f32`), `fp8_e4m3`/`fp8_e5m2`/`fp8_e8m0` (по одному байту, только если `allow_fp8`, иначе `break` → исключение);
- каждое ветвление проверяет точное соответствие байтов (`bytes != numel * N` → `runtime_error(context + ": ... byte mismatch")`);
- по умолчанию (неизвестный storage или `!allow_fp8`) → `runtime_error(context + ": cannot be decoded as scalar f32")`.

---

## src/core/dma_wave.h (212 строк) + src/core/dma_wave.cpp (181 строка)

Планировщик «волн» DMA-копий для батчинга `cudaMemcpyBatchAsync` (CUDA 13+). Namespace `seppia::dma`.

### Константы и структуры (header)
- `inline constexpr std::size_t k_max_wave_ops = 128` — максимум операций в одной волне.
- `struct DmaCopy { void* dst; const void* src; std::size_t bytes; }` — одна копая.
- `struct DeviceSegment { void* ptr; std::size_t bytes; }` — сегмент на устройстве.
- `struct PackPlan { std::vector<DeviceSegment> segments; std::size_t total_bytes; }`:
  - `void clear()` — очищает;
  - `void push(void* ptr, std::size_t bytes)` — `bytes == 0` → no-op; `ptr == nullptr` → `invalid_argument("dma::PackPlan::push: null segment pointer")`; иначеpush + `total_bytes += bytes`.
- `void append_coalesced_plane_segments(PackPlan&, void* base_ptr, std::size_t page_stride_bytes, std::span<const int32_t> page_ids, int mapped_kv_pages, std::size_t copy_bytes = 0)` — (реализация в .cpp, см. ниже) добавляет слитые сегменты KV-страниц.
- `std::size_t total_segment_bytes(std::span<const DeviceSegment>) noexcept` — сумма.

### `class SegmentCursor`
Итератор по сегментам для pack/unpack:
- Поля: `segments_` (span), `seg_idx_`, `seg_off_`, `cur_pos_`.
- `explicit SegmentCursor(std::span<const DeviceSegment>)`.
- `void seek(std::size_t byte_offset)` — линейный перебор сегментов до нужной позиции (O(n)); устанавливает `seg_idx_`/`seg_off_`/`cur_pos_`; если offset за концом — `cur_pos_ = byte_offset` (дальше `done()`).
- `std::size_t next_pack_ops(void* stage_dev, std::size_t max_bytes, std::vector<DmaCopy>& out_ops)` — генерирует операции «сегмент → staging» (src=сегмент, dst=stage+copied); вызывает `advance_ops<true>`.
- `std::size_t next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes, std::vector<DmaCopy>& out_ops)` — «staging → сегмент»; `advance_ops<false>`.
- `position()`, `done()` — геттеры.
- Приватный шаблон `template <bool k_pack, class StagePtr> std::size_t advance_ops(StagePtr stage_dev, std::size_t limit_bytes, std::vector<DmaCopy>& out_ops)`: цикл по сегментам, пропуск пустых/исчерпанных (`seg.bytes == 0 || seg_off_ >= seg.bytes` → инкремент); `seg.ptr == nullptr` → `invalid_argument`; `take = min(limit - copied, seg.bytes - seg_off_)`; пуш `DmaCopy` (направление зависит от `k_pack`); двигает `seg_off_`/`cur_pos_`; при исчерпании сегмента — переход к следующему.

### Аттрибуты указателей и волны
- `enum class DmaPtrKind : uint8_t { unregistered = 0, host_registered = 1, device = 2, managed = 3, unknown = 4 }`.
- `struct DmaPtrAttrs { DmaPtrKind kind; void* device_ptr; }`, `struct DmaCopyAttrs { DmaPtrAttrs dst, src; }`.
- `struct DmaResolvedWave`: `std::array<void*, 128> dsts; std::array<const void*, 128> srcs; std::array<std::size_t, 128> sizes; std::size_t count; std::size_t next_offset; bool saw_pageable_src; bool saw_pageable_dst;` — результат разреза списка копий на «безопасную волну».
- `class DmaDeviceAliasCache`: кэш «нужен ли device-alias для host-указателей» на устройство:
  - `static constexpr int k_max_devices = 64`;
  - `std::array<std::atomic<int8_t>, 64> state_` (-1 = не известно, 0 = alias не нужен, 1 = нужен) + `std::mutex mu_`;
  - `void reset()`;
  - `template <class CanUseHostPtrFn> bool needs_device_alias(int device, CanUseHostPtrFn&& query)`: при `device < 0` → true; при `device >= 64` → `query(device) <= 0`; иначе double-checked locking: atomic-load (acquire) → при -1 берёт mutex, повторно loads (relaxed), вызывает `query` (это `cudaDeviceGetAttribute(cudaDevAttrCanUseHostPointerForRegisteredMem)`), кэширует `can_use == 0 ? 0 : 1` (release).
- `void* / const void* resolve_dma_operand(ptr, bool needs_alias, const DmaPtrAttrs& attrs, bool* is_pageable_out = nullptr)`: если `!needs_alias || ptr == nullptr` → как есть; если `attrs.kind == host_registered && attrs.device_ptr != nullptr` → возвращает `device_ptr` (UVA-алиас); если `unregistered` → помечает `*is_pageable_out = true`.
- `bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes)`: `a0 <= b0 ? (b0 - a0) < a_bytes : (a0 - b0) < b_bytes` (беззнаковая арифметика адресов; nullptr/0 → false).

### Планирование волн
- `namespace detail { template <class FetchAttrsFn> DmaResolvedWave plan_dma_wave_impl(std::span<const DmaCopy> ops, std::size_t start_offset, bool needs_alias, FetchAttrsFn&& fetch_attrs) }`:
  - цикл по `ops` от `start_offset`, пока `wave.count < 128`;
  - `op.bytes == 0` → пропуск;
  - `fetch_attrs(offset, op)` → `DmaCopyAttrs`;
  - `resolve_dma_operand` для dst и src (с captura pageable-флагов);
  - **hazard-проверка**: для каждой уже принятой операции волны `i` проверяет пересечение `ranges_overlap` пары (src_i, src_new), (src_i, dst_new), (dst_i, src_new), (dst_i, dst_new) — при любом пересечении волна **обрывается** (next_offset указывает на непроинтегрированную операцию);
  - иначе операция добавляется в волну, обновляются `saw_pageable_*`.
- `DmaResolvedWave plan_dma_wave(std::span<const DmaCopy> ops, std::span<const DmaCopyAttrs> attrs, std::size_t start_offset, bool needs_alias)` — версия с готовыми(attrs);
- `template <class QueryPtrFn> DmaResolvedWave plan_dma_wave(std::span<const DmaCopy> ops, std::size_t start_offset, bool needs_alias, QueryPtrFn&& query_ptr)` — версия с лямбдой-запросом атрибутов (только если `needs_alias`, иначе attrs пустые).

### Реализация (.cpp)
- `append_coalesced_plane_segments`: валидации (`page_ids.empty() || page_stride_bytes == 0` → return; `base_ptr == nullptr` → invalid_argument; `copy_bytes > page_stride` → invalid_argument); `page_copy_bytes = copy_bytes > 0 ? copy_bytes : page_stride`; жадное слияние **последовательных** page_id: старт с `page_ids[idx]` (проверка диапазона `[0, mapped_kv_pages)`, иначе `out_of_range`); если `can_coalesce` (`page_copy_bytes == page_stride_bytes`) — продлевает run до первого неразрывного id; `byte_off = run_start * page_stride`; `run_bytes = run_len * page_copy_bytes`; `plan.push(base + byte_off, run_bytes)`; `idx += run_len`.
- `total_segment_bytes` — простая сумма.
- `SegmentCursor::seek` — линейный.
- `advance_ops<k_pack>` — как описано в header.
- `DmaDeviceAliasCache::reset()` — под mutex'ом ставит все слоты в -1.
- `resolve_dma_operand_*` — делегация `resolve_dma_operand_impl`.
- `ranges_overlap` — как выше.
- `plan_dma_wave(ops, attrs, ...)` — обёртка над impl с лямбдой, читающей `attrs[offset]` (или пустые attrs за границей).

---

## src/core/fault.h (182 строки) + src/core/fault.cpp (106 строк)

Инъекция сбоев для тестов (fault injection). Namespace `seppia::fault`.

### fault.h
- `#ifndef SEPPIA_ENABLE_FAULT_INJECTION → #define ... 0`; `inline constexpr bool k_enabled = (SEPPIA_ENABLE_FAULT_INJECTION != 0)`.
- `enum class Kind : uint8_t { Recoverable = 0, Fatal = 1 }`.
- `enum class Point : uint8_t` — 12 точек: `vram_oom=0, host_pin_oom=1, disk_enospc=2, disk_eio=3, disk_torn_write=4, disk_eacces_unlink=5, dma_stream_throw=6, http_midstream_rst=7, lora_load_oom=8, clock_jump=9, cuda_device_lost=10, cuda_watchdog_timeout=11`.
- `inline constexpr std::size_t k_point_count = 12`; `static_assert(k_point_count <= 64)`.
- `k_point_names` — `std::array<std::pair<std::string_view, Point>, 12>` (имя ↔ enum).
- `constexpr Kind kind_of(Point)` — `cuda_device_lost`/`cuda_watchdog_timeout` → Fatal; остальные → Recoverable; default Fatal.
- `constexpr std::string_view name_of(Point)` — по индексу из таблицы.
- `constexpr uint64_t point_bit(Point)` — `1 << (uint8_t)point` (битовая маска для 12 точек влезает в uint64).
- `struct Rule { Point point; uint64_t trigger_after_hits = 0; uint64_t max_triggers = 0; std::size_t byte_limit = 0; int64_t param = 0; bool thread_local_only = false; }` — правило срабатывания: после N хитов, не более M раз, только для байтов > byte_limit, опционально только в потоке-владельце, с параметром `param`.
- `struct Stats { uint64_t hits, triggers; }`.
- Под `#ifndef __CUDA_ARCH__` (только host):
  - `namespace detail`: `extern std::atomic<uint64_t> g_active_mask;` + `bool eval_slow(Point, std::size_t bytes, int64_t* out_param)`; `uint64_t install_rule(const Rule&)`; `void uninstall_rule(Point, uint64_t token)`; `Stats point_stats(Point)`.
  - `inline bool should_fail(Point point, std::size_t bytes = 0, int64_t* out_param = nullptr)`: при `!k_enabled` → false (compile-time); иначе быстрая проверка `(g_active_mask.load(acquire) & point_bit(point)) == 0` → false; иначе `eval_slow`.
  - `inline Stats stats(Point)` — делегация.
  - `class Scope` — RAII-установка правила: конструкторы `(const Rule&)` и `(Point, bool thread_local_only)`; move-only; `reset()` — uninstall по токену; `is_active()`; деструктор → reset.

### fault.cpp
- `std::atomic<uint64_t> g_active_mask{0}` — битовая маска активных точек (быстрый путь `should_fail`).
- анонимный namespace: `struct SavedEntry { uint64_t token; Rule rule; uint64_t thread_filter; uint64_t skip_remaining; uint64_t triggers_remaining; }`; `std::mutex g_install_mu`; `std::array<std::vector<SavedEntry>, 12> g_stacks` (стек правил на точку); `std::array<Stats, 12> g_stats`; `std::atomic<uint64_t> g_next_token{1}`, `g_next_tid{1}`.
- `current_thread_token()` — thread-local `tid` через `g_next_tid.fetch_add` (уникальный id потока).
- `sync_mask_locked(idx)` — если стек пуст → сброс бита в маске (`fetch_and(~bit)`), иначе установка (`fetch_or(bit)`), оба release.
- `eval_slow(point, bytes, out_param)`: проверка индекса; `tid = current_thread_token()`; под `g_install_mu`: обход стека **с вершины** (LIFO — позднее правило приоритетнее): пропуск записей с чужим `thread_filter`; `rule.byte_limit > 0 && bytes <= byte_limit` → false; `++hits`; если `skip_remaining > 0` → декремент и false; если `triggers_remaining` определён и == 0 → false; иначе декремент, `++triggers`, `*out_param = rule.param`, true.
- `install_rule(rule)`: token = `g_next_token.fetch_add`; `tf = rule.thread_local_only ? current_thread_token() : 0`; `max_tr = rule.max_triggers == 0 ? UINT64_MAX : rule.max_triggers`; push `SavedEntry{token, rule, tf, rule.trigger_after_hits, max_tr}`; sync_mask; return token.
- `uninstall_rule(point, token)`: поиск по токену с конца, erase, sync_mask.
- `point_stats(point)`: копия `g_stats[idx]` под mutex.

Использование: `send_nonblock` (net.cpp) проверяет `fault::should_fail(fault::Point::http_midstream_rst, src.size())`; loop.cpp — `clock_jump`.

---

## src/core/json.h (40 строк)

Обёртки над nlohmann::json с защитой от вложенности/размера. Namespace `seppia::parse`:
- `inline constexpr int k_default_json_max_depth = 64`;
- `inline constexpr std::size_t k_default_json_max_bytes = 64 << 20` (64 MiB);
- `template <class JsonT = nlohmann::json> [[nodiscard]] JsonT json_checked(std::string_view raw, int max_depth = 64, std::size_t max_bytes = 64MiB)`: если `max_bytes > 0 && raw.size() > max_bytes` → `runtime_error("JSON payload exceeds maximum size limit")`; если `!check_json_depth(raw, max_depth)` (см. parse.cpp) → `runtime_error("JSON nesting depth exceeds maximum limit")`; иначе `JsonT::parse(raw)` (бросает собственное исключение при синтаксических ошибках);
- `template <class JsonT = nlohmann::json> [[nodiscard]] std::optional<JsonT> try_json_checked(...)`: те же проверки → `nullopt`; парсинг через `JsonT::parse(raw.begin(), raw.end(), nullptr, false)` (non-throwing), `is_discarded()` → `nullopt`.

---

## src/core/layout.h (23 строки) + src/core/layout.cpp (74 строки)

Packing слотов с учётом времени жизни (интервалы birth/death) — для планировщика памяти. Namespace `seppia::layout`.

### layout.h
- `struct Slot { std::size_t bytes = 0; int birth = 0; int death = 0; std::size_t align_bytes = 0; }` — слот: размер, интервал жизни, выравнивание (0 = общее).
- `struct Placement { std::vector<std::size_t> offsets; std::size_t total_bytes = 0; }` — результат: offset'ы и общий объём.
- `Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256)`.

### layout.cpp
- анонимный namespace: `bool is_overlapping(const Slot& a, const Slot& b)` — `a.birth <= b.death && b.birth <= a.death` (классический интервальный overlap).
- `pack_slots`:
  1. Валидация: `align_bytes` — степень двойки (иначе `invalid_argument`); каждый слот: `birth <= death` (иначе invalid_argument); `slot.align_bytes != 0` → степень двойки;
  2. `order` = индексы, отсортированные **по убыванию размера** (при равенстве — по возрастанию birth): `stable_sort` с компаратором `slots[a].bytes != slots[b].bytes ? a.bytes > b.bytes : a.birth < b.birth` (first-fit по крупным — классическая эвристика);
  3. Для каждого слота в порядке: пропуск нулевых; `eff_align = slot.align_bytes ? slot.align_bytes : align_bytes`;
  4. `rivals` = уже размещённые слоты, пересекающиеся по времени с текущим; сортировка rivals по возрастанию offset;
  5. `Bump cursor = Bump::measure()` (measure-режим!); для каждого rival в порядке offset: `aligned = cursor.used_bytes(eff_align)`; если `aligned <= offsets[j] && slot.bytes <= offsets[j] - aligned` → **break** (слот влезает в существующую «дыру» до rival j — first-fit); иначе `cursor.offset = max(cursor.offset, offsets[j] + slots[j].bytes)` (обход занятого);
  6. `cursor.alloc(slot.bytes, eff_align)` — вычисляет конец; `offsets[i] = cursor.offset - slot.bytes`; `total_bytes = max(total_bytes, cursor.offset)`;
  7. Результат: offsets могут **переиспользовать** один и тот же диапазон для непересекающихся по времени слотов.

---

## src/core/load_plan.h (110 строк) + src/core/load_plan.cpp (591 строка)

Планировщик загрузки весов с диска: коалесценция reads, dedup, direct I/O. Namespace `seppia::load`.

### load_plan.h — типы
- `using ConvertFn = std::function<void(void* dst, const void* src, std::size_t bytes)>` — конвертер (деквантование при загрузке);
- `using HookFn = std::function<void()>`;
- `enum class DstKind : uint8_t { host = 0, device = 1 }`;
- `struct LoadItem { const os::MappedFile* file; uint64_t file_offset; std::size_t bytes; DstKind dst_kind; void* dst; int device_id; const std::byte* host_src; ConvertFn conv_fn; bool allow_reuse; }` — элемент плана: кусок файла (или host-источник) → приёмник;
- `enum class CopyKind : uint8_t { host_to_host = 0, host_to_device = 1, device_to_device = 2 }`;
- `struct ReuseCopy { CopyKind kind; const void* src; int src_device_id; void* dst; int dst_device_id; std::size_t bytes; ConvertFn conv_fn; }` — дедуп-копия (один и тот же файл-куstick в несколько приёмников);
- `struct DirectWindow { uint64_t aligned_offset; uint64_t aligned_bytes; uint64_t valid_bytes; uint64_t head_pad; }` — окно выровненное под O_DIRECT;
- `struct CoalescedSpan { const os::MappedFile* file; uint64_t start_offset; uint64_t end_offset; DirectWindow direct; std::vector<std::size_t> item_indices; }` — слитый диапазон файла с индексами элементов;
- `struct LoadPlanStats { total_items, primary_items, host_src_items, reused_items, coalesced_spans (size_t); logical_bytes, disk_read_bytes, saved_dedup_bytes (uint64_t) }`;
- `struct CompiledLoadPlan { primary_items; host_src_items; spans; after_reads_hooks; reuse_copies; stats }`;
- `class LoadPlan`:
  - `void add_host(file, file_offset, bytes, dst_host, conv_fn = {}, host_src = nullptr)`;
  - `void add_device(file, file_offset, bytes, dst_dev, device_id = 0, conv_fn = {}, host_src = nullptr)`;
  - `void append_reusing(LoadItem item)` — помечает `allow_reuse = true`;
  - `void after_reads(HookFn)`;
  - `size()`, `empty()`;
  - `CompiledLoadPlan compile(std::size_t coalesce_gap_bytes = 64 KiB, std::size_t max_span_bytes = 16 MiB, std::size_t direct_align_bytes = 4096) const`;
  - поля `items_`, `hooks_`.
- `DirectWindow align_direct_window(uint64_t offset, uint64_t bytes, uint64_t file_size, std::size_t align_bytes = 4096)`;
- `struct HostExecResult { uint64_t bytes; bool used_direct_io; bool fell_back_to_buffered; }`;
- `HostExecResult execute_host(const CompiledLoadPlan&, int threads = 8, bool release_pages = true)`.

### load_plan.cpp — константы и хелперы
- `k_host_chunk_bytes = 16 MiB`, `k_direct_align_cap_bytes = 4096`, `k_parallel_direct_min_bytes = 256 KiB`, `k_parallel_warm_min_bytes = 4 MiB`, `k_conv_ram_headroom_bytes = 64 MiB`.
- `struct ReuseKey { file, offset, bytes }` с `operator<` (tie) — ключ дедуп-групп.
- `struct AlignedScratch` — RAII-буфер `os::alloc_aligned(bytes, align)` / `free_aligned`.
- `is_direct_dst_aligned(dst, file_off, bytes, align)` — все три выровнены по `align` (маска `align-1`), align — степень двойки.
- `template <class SliceFn> void run_parallel_slices(int threads, std::size_t total_units, SliceFn&& fn)`: `n_workers = clamp(threads, 1, 32)`; при `<=1` — вызов `fn(0,1)`; иначе создаёт пул `std::thread` (active-1 воркеров + главный выполняет `fn(0, active)`); exceptions собираются в `std::vector<std::exception_ptr> errs`, после join — rethrow первого; граница куска: `begin = ((units * t) / n) * align`, `end = (t+1==n) ? total : ((units*(t+1))/n)*align`.
- `read_direct_parallel(file, aligned_off, dst, aligned_bytes, align, threads)`: если `< 256 KiB` или `threads <= 1` или `units <= 1` → одиночный `file->read_direct`; иначе параллельные слайсы по `align`-границам.
- `read_buffered_parallel(file, offset, dst, bytes, use_read_cached, threads)`: `min_par = use_read_cached ? 256KiB : 4MiB`; `k_line = 64` (кэш-линия как граница слайсов); если мало — `read_cached` или `os::copy_stream(data()+offset)`; иначе параллельные слайсы по 64-байтовым границам.
- `struct ReadOutcome { base_offset; used_direct; fell_back_buffered; }`.
- `read_window_into_buffer(file, start_off, span_bytes, aligned_buf, threads, release_pages)`:
  - если `file->is_cached(off, span)` → buffered-путь (`prefers_cached_read()`);
  - если `prefers_cached_read_cold()` → buffered с `use_read_cached = true`;
  - иначе если `direct_align_bytes()` ∈ (0, 4096] и степень двойки → `align_direct_window` + `read_direct_parallel`; если вдруг `direct_align_bytes()` стал 0 (фолбэк на лету) → `fell_back_buffered = true`, `perf::state().note_engine("loader_buffered_io", "direct_io_unavailable")`, `advise_dontneed`;
  - иначе buffered + та же нотификация.

### `LoadPlan::compile` (алгоритм по шагам)
1. Валидация `direct_align_bytes` (степень двойки), `max_span_bytes >= direct_align_bytes`.
2. Проход по `items_`: пропуск `bytes == 0`; `dst == nullptr` → invalid_argument; нет `file` и нет `host_src` → invalid_argument; device с `device_id < 0` → invalid_argument; проверка границ файла (`file_offset + bytes <= file->size()`, иначе out_of_range); файлы → `file_items`, host_src → `host_src_items`; счётчики `total_items`, `logical_bytes`.
3. **Дедуп**: `std::map<ReuseKey, vector<size_t>>` по `allow_reuse`-элементам; для каждой группы выбирается «первичный» элемент: приоритет 1 — host-приёмник без conv_fn; приоритет 2 — любой без conv_fn; если нет — все остаются первичными. Остальные: если primary — host и cur — host/device → `ReuseCopy{host_to_host|host_to_device}` с `conv_fn = cur.conv_fn`, `saved_dedup_bytes += cur.bytes`; если primary — device и cur — device без conv_fn → `ReuseCopy{device_to_device}`, иначе cur возвращается в primary_items.
4. **Коалесценция**: primary_items сортируются по `(file, file_offset, bytes)`; жадное слияние в `spans`: если предыдущий span того же файла и `gap <= coalesce_gap_bytes` (или перекрытие) и длина кандидата ≤ `max_span_bytes` и его direct-окно ≤ max_span — слить; иначе новый span. Для каждого span считается `align_direct_window(start, len, file_size, direct_align)`.
5. Статистика: `disk_read_bytes = Σ span.direct.valid_bytes`.

### `align_direct_window`
`aligned_offset = offset & ~(align-1)`; `head_pad = offset - aligned_offset`; при `bytes == 0` → `{aligned_offset, 0, 0, head_pad}`; `aligned_end = (offset + bytes + mask) & ~mask` (с проверкой переполнения uint64); `aligned_bytes = aligned_end - aligned_offset`; `valid_bytes = min(aligned_bytes, file_size - aligned_offset)`.

### `execute_host` (CPU-путь загрузки)
1. Валидация: все primary/host_src — host-kind; все reuse — host_to_host (иначе invalid_argument).
2. `host_src_items`: `conv_fn ? conv_fn(dst, host_src, bytes) : os::copy_stream`.
3. Лямбда `get_bounce(need)`: ленивый переиспользуемый `AlignedScratch` размером `max(need, 16MiB + 2*4096)`, выровненный 4096.
4. По каждому span:
   - **одиночный элемент без conv и ≤ 16 MiB**: если файл не в кэше, не «cold-cached», direct-align ∈ (0,4096] и приёмник/оффсет/длина выровнены → `read_direct_parallel` прямо в приёмник (без bounce); фолбэк-обработка как выше;
   - **span > 16 MiB, один элемент без conv**: чанками по 16 MiB: `read_window_into_buffer` в bounce → `copy_stream` в приёмник со сдвигом `cur_off - ro.base_offset`;
   - **span > 16 MiB с conv**: проверка `os::has_ram_headroom(need, 64MiB)` (иначе runtime_error); единый `AlignedScratch need`; чтение окна; `conv_fn(dst, big + (file_offset - base), bytes)`;
   - **обычный span**: bounce = `get_bounce(direct.aligned_bytes)`; `read_window_into_buffer`; по каждому элементу: `conv_fn` или `copy_stream` из `bounce + (item.file_offset - base_offset)`.
5. Вызов `after_reads_hooks`.
6. `reuse_copies`: conv или copy_stream.
7. Возврат `HostExecResult{bytes, used_direct_io, fell_back_to_buffered}`.
---

## src/core/log.h (97 строк) + src/core/log.cpp (398 строк)

Структурированное логирование: spdlog-бэкенд, ZDR-режим (zero-data-retention), ring-буфер последних записей, sink'и. Namespace `seppia::log`.

### log.h — объявления
- `enum class Level : uint8_t { trace, debug, info, warn, error, off }`.
- `enum class Format : uint8_t { text, json }`.
- `struct LogContext { std::string_view request_id, trace_id, span_id, model; }`; `static_assert(!std::is_polymorphic_v<LogContext>)`.
- `class ScopedContext` — RAII-вкладка контекста в thread-local: хранит владеющие `std::string`-копии (`request_id_` и т.д.), `ctx_` (view на них), `prev_` (предыдущий контекст). Копирование запрещено; move тоже (поле `prev_` не копируется).
- `const LogContext* current_context() noexcept`.
- `struct Entry { uint64_t seq; std::string time, level, message, ts_utc, request_id, trace_id, span_id, model; }`.
- `using Sink = std::function<void(std::string_view word, std::string_view fields)>`; `using EntrySink = std::function<void(const Entry&)>`; `using EntrySinkId = uint64_t`.
- API: `init(Level = info)`, `set_format(Format)`, `format()`, `set_zdr(bool)`, `is_zdr()`, `set_sink(Sink)`, `set_entry_sink(EntrySink)`, `add_entry_sink(EntrySink) → EntrySinkId`, `remove_entry_sink(id)`, `sanitize_error_for_log(msg)`, `progress(word, fields)`, `set_console_echo(bool)`, `set_level(Level)`, `emit(word, fields)`, `info/warn/error(msg)`, `record(level, msg)`, `recent(max_entries = 200)`, `clear_recent()`.

### log.cpp — внутреннее устройство
- `constexpr std::size_t k_ring_capacity = 512` — ёмкость ring-буфера.
- `thread_local const LogContext* t_current_ctx = nullptr` — текущий контекст потока.
- `struct RingState { std::mutex mu; std::deque<Entry> entries; uint64_t next_seq = 1; }` + синглтон `ring_state()` (function-local static).
- `struct SinkState { std::mutex mu; Sink sink; EntrySink entry_sink; uint64_t next_entry_sink_id = 1; std::vector<std::pair<EntrySinkId, EntrySink>> entry_sinks; std::atomic<bool> echo{true}; std::atomic<uint8_t> fmt{text}; std::atomic<bool> zdr{false}; }` + синглтон.
- `std::mutex& stderr_mutex()` — сериализация записи в stderr.
- `suppress_request_log()` — `zdr && t_current_ctx != nullptr`: в ZDR-режиме все логи, привязанные к запросу, подавляются.
- `is_token_char(c)` — `[A-Za-z0-9\-_./+=]`.
- `match_icase_at(s, pos, pat)` — регистронезависимое сравнение по позиции (через `parse::iequals_ascii`).
- `skip_spaces(s, pos)` — пропуск ' '/'\t'.
- **`redact_secrets(std::string_view msg) → std::string`** — редактирование секретов:
  - `[json.exception.` (icase) → копия до `]` + `" (redacted)"`, немедленный возврат (nlohmann-исключения несут данные пользователя);
  - `bearer` + пробел/таб → `"bearer [REDACTED]"` + пропуск токена;
  - `sk-`/`sk_` префикс (граница слова) → `[REDACTED]` + пропуск token-chars;
  - заголовки `x-api-key`, `x-admin-key`, `authorization`, `cookie` (icase) + `:`/`=` → имя+разделитель сохранены, значение `[REDACTED]` (для cookie — до конца строки; для остальных — до пробела/запятой/точки с запятой/кавычек).
- `make_entry(level, message)`:
  1. `cleaned = is_zdr() ? redact_secrets(message) : message` (в ZDR редактируются только явные вызовы — см. ниже `suppress_request_log`);
  2. заполняет `time = os::local_time_hms_ms()`, `ts_utc = os::utc_time_iso8601_ms()`, level, message;
  3. если есть `t_current_ctx` — копирует request/trace/span/model;
  4. под mutex ring-состояния: `seq = next_seq++`, при переполнении — `pop_front`, push;
  5. под mutex sink-состояния: снимает `entry_sink` и список дополнительных sink'ов;
  6. вызывает все sink'ы вне своих mutex'ов, глотая исключения (`catch (...)`).
- `write_json_stderr(entry)` — `nlohmann::ordered_json` {ts, level, msg, + request/trace/span/model если непустые}; `dump(-1, ' ', false, error_handler_t::replace)`; под `stderr_mutex()` — `fwrite` + `fflush(stderr)`.
- `to_spdlog(Level)` — прямое отображение; `off` → `spdlog::level::off`; unreachable → `SEPPIA_UNREACHABLE()`.
- `ScopedContext::ScopedContext(LogContext)` — сохраняет владеющие строки, ставит `t_current_ctx = &ctx_`; деструктор — восстанавливает `prev_`.
- `init(level)` — `std::call_once`: `spdlog::stderr_color_mt("seppia")`, паттерн `"[%H:%M:%S.%e] [%^%l%$] %v"`, `set_default_logger`; затем `set_level`.
- `set_format/format/set_zdr/is_zdr` — атомарные поля SinkState (release/acquire).
- `set_level` → `spdlog::set_level(to_spdlog(level))`.
- `set_sink/set_entry_sink/add_entry_sink/remove_entry_sink` — под mutex SinkState; `add_entry_sink` возвращает инкрементирующийся id (0 — отказ для пустого вызова-функции).
- `set_console_echo(bool)` — атомарный `echo`.
- `sanitize_error_for_log(msg)` = `redact_secrets(msg)`.
- **`emit(word, fields)`** — главный «словарный» лог (BSE-формат `word key=value ...`):
  1. если `suppress_request_log()` — выход;
  2. `line = word + (' ' + fields)`;
  3. `make_entry("info", line)`;
  4. под mutex — снимок legacy-`sink` и `echo`;
  5. legacy-sink вызывается (исключения глотятся);
  6. если `!echo` — выход;
  7. если формат json → `write_json_stderr(entry)`; иначе `fwrite(line + '\n')` в stderr под `stderr_mutex`.
- `progress(word, fields)` — как emit, но **только** legacy-sink (без stderr/ring-энтри) — для частых прогресс-событий.
- `info/warn/error(msg)` — если `suppress_request_log()` → выход; `make_entry`; если `!echo` → выход (но ring-энтри уже создан); json → `write_json_stderr`; иначе `spdlog::info/warn/error("{}", message)`.
- `record(level, msg)` — только `make_entry` (ring + sinks), без вывода.
- `recent(max_entries)` — под mutex ring: возвращает хвост (последние N).
- `clear_recent()` — под mutex очищает deque.

Синхронизация: три mutex'а (ring, sink, stderr) + атомики; все вызовы sink'ов — вне mutex'ов (защита от рекурсивного логирования).

---

## src/core/math.h (137 строк)

Математические утилиты и хэши. Namespace `seppia::math`, всё `constexpr`/`inline`.

### Константы
- `k_fnv1a64_offset = 14695981039346656037ULL` (FNV offset basis);
- `k_fnv1a64_prime = 1099511628211ULL` (FNV prime);
- `k_checksum64_seed = 0x243f6a8885a308d3ULL` (цифра π).

### Функции
- `constexpr bool is_pow2(std::size_t x)` — `x != 0 && (x & (x - 1)) == 0`.
- `template <class T, class U> constexpr T ceil_div(T value, U divisor)` — `value == 0 ? 0 : (T)((value - 1) / (T)divisor + 1)`.
- `template <class T, class U> constexpr T align_up(T value, U alignment)` — `value == 0 ? 0 : ceil_div(value, a) * a`.
- `constexpr uint64_t fmix64(uint64_t x)` — MurmurHash3 finalizer: `x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9; x = (x ^ (x >> 27)) * 0x94d049bb133111eb; return x ^ (x >> 31)`.
- `constexpr uint64_t splitmix64(uint64_t x)` — `fmix64(x + 0x9e3779b97f4a7c15)`.
- `constexpr uint64_t fnv1a64(std::string_view text, uint64_t seed = k_fnv1a64_offset)` — по байтам: `h ^= c; h *= prime`.
- `inline uint64_t fnv1a64(const void* data, std::size_t bytes, seed)` — то же по буферу.
- `constexpr uint64_t hash_combine(uint64_t h, uint64_t v)` — boost-стиль: `h ^ (splitmix64(v) + 0x9e3779b9 + (h << 6) + (h >> 2))`.

### `class Checksum64` — поточный чексумм (xxhash-подобный)
- Константы-праймы: `k_p1 = 0x9e3779b185ebca87`, `k_p2 = 0xc2b2ae3d27d4eb4f`, `k_p4 = 0x85ebca77c2b2ae63`, `k_p5 = 0x27d4eb2f165667c5`.
- `explicit constexpr Checksum64(uint64_t seed = k_checksum64_seed)`: `v1 = seed + p1 + p2; v2 = seed + p2; v3 = seed; v4 = seed - p1` (инициализация как в xxhash64).
- `void update(const void* data, std::size_t bytes)`:
  - пустые входы — no-op; `total_bytes_ += bytes`;
  - если остался хвост `tail_len_ > 0`: добирает до 32 байт (`take = min(bytes, 32 - tail_len_)`, memcpy в `tail_`), при заполнении — `consume_stripe(tail_)`, `tail_len_ = 0`;
  - основной цикл: пока есть полные 32-байтные стрипы — `consume_stripe(p)`, `p += 32`;
  - остаток копируется в `tail_`, `tail_len_ = end - p`.
- `consume_stripe(p)` (приватно): четыре 64-битных слова `rd64(p+0/8/16/24)`, каждое: `v_i = rotl(v_i + rd64 * k_p2, 31) * k_p1` (xxhash-раунд).
- `rd64(p)` (приватно): little-endian memcpy или побайтовая сборка (endian-зависимая ветка `if constexpr`).
- `uint64_t finish() const`:
  - `h = v3_ + k_p5`;
  - если `total_bytes_ >= 32`: `h = rotl(v1,1) + rotl(v2,7) + rotl(v3,12) + rotl(v4,18)`; затем финальный раунд по всем четырём: `h = (h ^ (rotl(v * k_p2, 31) * k_p1)) * k_p1 + k_p4`;
  - `h += total_bytes_`;
  - хвост: 8-байтные слова — `h = rotl(h ^ (rotl(rd64 * k_p2, 31) * k_p1), 27) * k_p1 + k_p4`; остаточные байты — `h = rotl(h ^ (byte * k_p5), 11) * k_p1`;
  - возврат `fmix64(h)`.
- Поля: `v1_..v4_`, `total_bytes_`, `std::array<uint8_t,32> tail_`, `tail_len_`.
- `inline uint64_t checksum64(const void* data, std::size_t bytes, seed)` — одноShot: create+update+finish.
- `inline bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes)` — `a0 < b0 + b_bytes && b0 < a0 + a_bytes` (без nullptr-проверок — вызывающий обязан передать валидные диапазоны).

Использование: `fnv1a64` — хэширование префиксов KV/моделей; `Checksum64` — целостность пакетов весов; `overlaps` — валидация DMA-диапазонов.

---

## src/core/parse.h (306 строк) + src/core/parse.cpp (33 строки)

Парсинг CLI/конфига/строк. Namespace `seppia::parse`.

### Функции (header, все inline)
- `[[noreturn]] void fail(std::string_view key, std::string_view value, std::string_view why)` — бросает `std::invalid_argument("key=value: why")`.
- `std::string ascii_lower/ascii_upper(std::string_view)` — побайтовый `tolower/toupper`.
- `std::string replace_all(text, from, to)` — линейный поиск-замена; пустой `from` → копия.
- `std::string normalize_display_glyphs(text, bool unicode)` — если `unicode`: `replace_all("T<=" → "T≤")` (UTF-8 `\xe2\x89\xa4`); иначе обратная замена `·`→`|` и `≤`→`<=` (для tty без UTF-8).
- `bool starts_with_icase/ends_with_icase(text, pat)` — регистронезависимое сравнение по префиксу/суффиксу.
- `bool iequals_ascii(a, b)` — равные длины + `starts_with_icase`.
- `struct NumberedShard { std::string prefix; uint32_t index, total, width = 5; }` — разбор шардов MultiFile Tensors (`model-00001-of-00004.safetensors`).
- `std::optional<NumberedShard> numbered_shard(std::string_view filename, std::string_view expected_suffix)`:
  - пустой suffix или имя короче suffix → nullopt; `ends_with_icase` не совпало → nullopt;
  - stem = имя без suffix; ищет `rfind("-of-")` (позиция ≥ 2);
  - `total_sv` после `-of-`: длина ≤ 5, только цифры, > 0;
  - `width = total_sv.size()`; проверяет `stem[of_pos - width - 1] == '-'`;
  - `index` — `width` цифр перед `-of-`; `0 < index <= total`;
  - `prefix` — всё до индекса (не пустой); возвращает `{prefix, index, total, width}`.
- `std::string format_numbered_shard(shard, index_1based, suffix)` — `prefix + "-" + zero_pad(index, width) + "-of-" + zero_pad(total, width) + suffix`.
- `std::vector<std::string_view> split(text, delim = ',')` — views без копирования.
- `std::string_view trim_ascii(text)` — срез пробельных символов с обоих концов.
- `template <class T> T number(key, value, text)`:
  - trim; пусто → `fail("empty number")`;
  - целые: `std::from_chars` (требует полного потребления и `errc{}`), иначе `fail("'X' is not a whole number")`;
  - с плавающей: `std::strtod` в std::string-буфер, проверка полного потребления и `isfinite`, иначе `fail("'X' is not a finite number")`; каст к T.
- `template <class T> T named(key, value, names, text = nullopt)` — поиск по `span<const pair<string_view, T>>`; не найдено → `fail("must be one of ...")`; три перегрузки (span / std::array / C-array).
- `template <class T> constexpr std::string_view name_of(names, choice)` — обратный поиск имени (для логов/ошибок); не найдено → "unknown".
- `std::optional<std::size_t> try_bytes(std::string_view raw)`:
  - lower+trim; пусто → nullopt;
  - `strtod` мантиссы; `end` — остаток = суффикс;
  - суффиксы: `""`/`b` → ×1; `k/kb/kib` → ×2^10; `m/mb/mib` → ×2^20; `g/gb/gib` → ×2^30; `t/tb/tib` → ×2^40; иначе nullopt;
  - `scaled = val * scale`; проверка finite и `< SIZE_MAX`; возврат `size_t(scaled)`.
- `std::size_t bytes(key, value)` — `try_bytes` или `fail("expected non-negative byte size (e.g. 512M, 24G, 1.5GiB)")`; `bytes(value)` — overload с key="bytes".
- `std::string format_mib(bytes)` — `"%.1f"` MiB; `format_gib(bytes)` — `"%.2f"` GiB.
- `[[nodiscard]] bool check_json_depth(std::string_view raw, int max_depth = 64) noexcept` — реализация в parse.cpp.

### parse.cpp
- `check_json_depth`: `max_depth < 0` → false; конечный автомат: `depth`, `in_string`, `escaped`; внутри строки: `\\` → escaped, `"` → out; вне строки: `"` → in; `{`/`[` → `++depth` (при `depth > max_depth` → false); `}`/`]` → `--depth` (не ниже 0). Возврат true.

---

## src/core/perf.h (315 строк) + src/core/perf.cpp (778 строк)

Runtime-телеметрия «быстрых путей» (`[seppia:perf]`). Namespace `seppia::perf`.

### perf.h — структуры
- **`struct Gate`** — флаг быстрого пути: `atomic<bool> seen, off, warn_off`; `mutable std::mutex reason_mu`; `std::string reason, mode`.
  - `reset()` — сброс всего под mutex;
  - `hit(bool active, string_view off_reason = {}, bool is_warn = true, string_view on_mode = {})` — если есть текущий `RequestScope` с `engine_perf` — маршрутизирует в соответствующий слот EnginePerf (см. ниже), иначе `hit_direct`;
  - `hit_direct(...)` — `seen = true` (release); если active: пишет `mode` под mutex; если inactive: под mutex — если ещё не off (или новый warn-тип) → `reason = off_reason.empty() ? "unknown" : ...`, `warn_off/off = true`;
  - `reason_str()` — под mutex, по умолчанию "unknown";
  - `format()` — `"N/A"` (не seen) / `"OFF(reason)"` / `"ON"` / `"ON(mode)"`.
- **`struct GraphStats : Gate`** — + `atomic<int> captures, replays`:
  - `reset()`, `reset_request()` (снимает warn_off/off/reason — состояние на запрос);
  - `record_capture()` / `record_replay()` — если есть RequestScope: инкремент в scope-слоте + в engine-слоте (relaxed); иначе в самих атомах + `seen` (release);
  - `record_off(off_reason, is_warn)` — аналогично маршрутизирует;
  - `format()` — `"ON(replays=N)"`, `"ON(replays=N, partial=reason)"`, `"OFF(reason)"`, `"ON"`, `"N/A"`.
- `inline constexpr std::size_t k_max_perf_note_tags = 64`.
- `enum class NoteSeverity : uint8_t { info, warn }`.
- `struct NoteEntry { std::string tag; size_t count; std::string reason; NoteSeverity severity = warn; bool persist = false; bool already_counted = false; }`.
- **`struct EnginePerf`** — пер-движчиковая телеметрия: `atomic<bool> strict_fastpath`; пять `GraphStats` (`decode_graph, spec_graph, mega_graph, wide_suffix, batch_tree`); пять `Gate` (`l2_hints, l2_persist, prefill_gemm_pin, sliding_l2_split, moe_mma`); `atomic<uint64_t> live_graph_instantiations`; `mutable std::mutex fallback_mu`; `unordered_map<string, uint64_t> fallback_counts`; `unordered_map<string, NoteEntry> engine_notes`; `vector<NoteEntry> pending_worker_notes`; `int dropped_worker_notes`.
  - `record_live_graph_inst(delta = 1)` — relaxed fetch_add;
  - `record_fallback(tag, delta = 1)`; `note_engine(tag, reason, severity = warn)`; `engine_note_count(tag)`; `snapshot_engine_notes()`; `record_worker_note(...)`; `drain_worker_notes(RequestScope&)`; `snapshot_fallbacks()`.
- `struct ScopedGraph { int captures, replays; bool seen, off, warn_off; std::string off_reason; }` — упрощённый слот в RequestScope.
- `static_assert(!std::is_polymorphic_v<...>)` для Gate/GraphStats/EnginePerf/ScopedGraph.
- **`class RequestScope`** — thread-local телеметрия одного запроса:
  - `static constexpr int k_max_notes = 16`;
  - конструктор `(EnginePerf* engine_perf_in = nullptr, bool forward_notes_to_engine_in = false)` — ставит себя в `t_current_scope`, сохраняет `prev_`; деструктор — восстанавливает;
  - `static RequestScope* current()`;
  - `record_note(tag, reason, delta = 1, already_counted = false, severity = warn)` — линейный поиск по `notes[0..note_count)`; при переполнении (16) — счётчики `dropped_notes`/`dropped_counted_notes` (только warn);
  - публичные поля: `engine_perf`, `forward_notes_to_engine`, `std::array<NoteEntry, 16> notes`, `note_count`, `dropped_notes`, `dropped_counted_notes`, decode/spec-графы (`decode_captures/replays/seen/off/warn_off/off_reason`, то же spec_), `ScopedGraph mega_graph/wide_suffix/batch_tree`.
- `using Sink = std::function<void(const Summary&)>`; `set_sink(Sink)`, `set_console_echo(bool)`.
- **`struct Summary`** — всё, что печатается в `[seppia:perf]`: `kv_format, reuse_mode` (string_view, дефолты "unknown"/"none"), `prompt_tokens, reused_tokens, generated_tokens, spec_rounds, spec_accepted_tokens` (int), `prefill_s, decode_s, ttft_s` (double), `vram_used_bytes, vram_total_bytes` (size_t), `has_spill, spill_mode ("gpu"), spill_hit_pct, spill_cpu_misses, spill_promotions, spill_crossover_tokens`, `has_kv_resident, kv_resident_pages, kv_resident_hit_pct`.
- **`struct State`** — глобальное состояние (синглтон `state()`): те же пять GraphStats/Gate + `live_graph_instantiations` + `mutable mutex notes_mu` + `unordered_map<string, NoteEntry> notes`.
  - `reset()`, `reset_request()` ( erase_if !persist ), `record_live_graph_inst`, `record_mega_graph/record_wide_suffix/record_batch_tree(active, off_reason, is_warn)`, `note(tag, reason, severity)`, `note_engine(...)`, `engine_note_count(tag)`, `snapshot_notes()`, `format_summary(Summary)`, `format_warnings()`, `emit(Summary, strict_fastpath = false)`.
- Свободные функции: `format_summary(RequestScope, Summary)`, `format_warnings(RequestScope)`, `emit(RequestScope, Summary)`.
- **`struct Range`** — NVTX-обёртка: при `SEPPIA_HAS_NVTX` (`__has_include(<nvtx3/nvToolsExt.h>)`) — `nvtxRangePushA/Pop` в ctor/dtor; иначе no-op. Копирование запрещено.

### perf.cpp — реализация
- `k_gib_bytes = 1024^3`; `thread_local RequestScope* t_current_scope`.
- `write_stderr(line)` — `fwrite` + `'\n'`.
- `PerfSinkState { mutex; Sink sink; atomic<bool> echo{true} }` + синглтон `active_sink()`.
- `format_scoped_graph(seen, replays, is_off, reason, fallback)` — строковое представление: `"N/A"`/fallback, `"ON(replays=N, partial=r)"`, `"ON(replays=N)"`, `"OFF(r)"`, `"ON"`.
- `ScopedGraphRefs` + `resolve_scoped_graph(self, scope)` — если вызывающий `GraphStats` — один из пяти глобальных слотов `State`, возвращает ссылки на соответствующие поля RequestScope (+ engine-слот); иначе пустые refs.
- `record_fast_path(slot, active, off_reason, is_warn)` — active → `record_replay`, иначе `record_off`.
- **`format_summary_line(...)`** — формирует строку:
  `[seppia:perf] decode_graph={} spec_graph={} mega_graph={} wide_suffix={} batch_tree={} l2_hints={} l2_persist={} prefill_gemm_pin={} sliding_l2_split={} moe_mma={} kv_format={} reuse={} reused={} prefilled={} generated={} accept={:.2f}/rnd prefill={:.3f}s decode={:.3f}s ttft={:.3f}s total={:.3f}s` + опционально `vram={:.2f}/{:.2f}GiB` + `spill_mode=... spill_hit=...% cpu_misses=... promotions=... m_cross=...` + `kv_res=ON(W=...,hit=...%)`.
  `accept = spec_accepted_tokens / spec_rounds` (0 если раундов нет); `safe_reused = clamp(reused, 0, prompt)`.
- `emit_formatted(summary, line, warns, strict)`:
  - снимает sink/echo под mutex; вызывает `cb(summary)`;
  - если `log::is_zdr()`: при non-empty warns и `strict_fastpath` → `throw runtime_error("seppia: strict_fastpath violated: " + warns)`; возврат (ничего не печатается);
  - JSON-формат лога → `log::emit("perf", line)` + `log::warn("[seppia:perf:warn] " + warns)`;
  - text + echo → `write_stderr(line)`; warns → stderr + `log::record("warn", ...)`;
  - без echo, но с warns → `log::warn(...)`;
  - в конце: warns && strict → throw.
- `upsert_note_map(dst, tag, reason, severity, persist)` — инкремент счётчика заметки; при достижении `k_max_perf_note_tags`distinct тегов — агрегирует в тег `"other"` (reason "fallback tag cap reached"); severity эскалируется до warn; `persist` помечает заметку как surviving `reset_request()`.
- `add_capped_count(counts, tag, delta)` — то же для fallback-счётчиков (кап 64, излишек → "other").
- `RequestScope` ctor/dtor/current — thread-local стек.
- `RequestScope::record_note` — как в header; `already_counted=false` сбрасывает флаг у существующей записи.
- `Gate::hit` — если есть scope с engine_perf: сравнивает `this` с десятью слотами `State` (decode_graph, spec_graph, mega_graph, wide_suffix, batch_tree, l2_hints, l2_persist, prefill_gemm_pin, sliding_l2_split, moe_mma) и вызывает `hit_direct` соответствующего слота EnginePerf; иначе `hit_direct` на себе.
- `GraphStats::record_capture/record_replay/record_off` — маршрутизация scope→engine (см. header).
- `EnginePerf::record_fallback/note_engine/engine_note_count/snapshot_engine_notes/record_worker_note/drain_worker_notes/snapshot_fallbacks` — под `fallback_mu`; worker-notes колятся в `pending_worker_notes` (кап 64), `drain_worker_notes` перекладывает в RequestScope.
- `state()` — function-local static.
- `State::reset/reset_request/record_live_graph_inst/record_mega_graph/record_wide_suffix/record_batch_tree/note/note_engine/snapshot_notes/engine_note_count` — note(): если есть scope — в scope (или forward в engine при `forward_notes_to_engine`), иначе в глобальный map под mutex.
- `set_sink/set_console_echo`.
- `State::format_summary` — вызывает `format_summary_line` со своими полями.
- `State::format_warnings` — обход десяти гейтов: `warn_off` → `"name=OFF(reason)"`; затем warn-заметки `"tag(xN: reason)"`.
- `State::emit` — `emit_formatted(s, format_summary(s), format_warnings(), strict)`.
- `format_summary(RequestScope, Summary)` — берёт строки из scope-полей (decode/spec/mega/wide/batch) с fallback на engine или global State.
- `format_warnings(RequestScope)` — scope-гейты + engine-заметки (persist && warn) или глобальные + scope-заметки + `"notes_dropped(xN)"`.
- `emit(RequestScope, Summary)` — `strict = engine_perf->strict_fastpath`; non-counted warn-заметки → `record_fallback`; dropped → fallback "other"; затем `emit_formatted`.

---

## src/core/string_map.h (22 строки)

- `struct StringHash { using is_transparent = void; std::size_t operator()(std::string_view s) const; }` — transparent-хэш для heterogeneous lookup.
- `template <class V> using StringMap = std::unordered_map<std::string, V, StringHash, std::equal_to<>>` — стандартный map с хэшем от string_view (позволяет `find(string_view)` без аллокаций).

---

## src/core/url.h (53 строки) + src/core/url.cpp (849 строк)

Безопасный HTTPS-fetcher (для image-URL в мультимодальных запросах) с SSRF-защитой. Namespace `seppia::url`.

### url.h
- `struct FetchOptions { std::size_t max_bytes = 20 MiB; int max_redirects = 3; int timeout_ms = 10000; bool allow_http = false; CancelToken cancel{}; }`.
- `struct ParsedUrl { std::string scheme, host; uint16_t port = 0; std::string path_and_query; }`.
- `struct FetchResult { std::vector<uint8_t> body; std::string content_type, final_url; }`.
- API: `parse(raw, allow_http)`, `is_private_ip(ip)`, `is_blocked_host(host)`, `resolve(host, port)`, `fetch(raw, opts)`.
- `namespace detail`: `ResolveFn`, `resolve_redirect_target(base, location)`, `fetch_with(raw, opts, resolver)`.

### url.cpp — константы
`k_max_url_bytes = 8192`, `k_max_host_bytes = 253`, `k_max_header_bytes = 64 KiB`, `k_max_chunk_line_bytes = 4096`, `k_io_chunk_bytes = 16384`, `k_max_initial_reserve_bytes = 256 KiB`, `k_cancel_poll_slice_ms = 50`, `k_connect_cancel_initial_slice_ms = 200`, `k_connect_cancel_max_slice_ms = 1000`.

### SSRF-защита (анонимный namespace)
- `is_timeout_error_msg(msg)` — список строк тайматов (tls read/write, connect).
- `has_uri_scheme(s)` — схема до первого `/?#`, начинается с буквы, только `[A-Za-z0-9+.-]`.
- `read_u32_be(ptr)`.
- **`is_private_ipv4(uint32_t ip)`** — полный список приватных/специальных диапазонов (big-endian): 0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10 (CGNAT), 127.0.0.0/8, 169.254.0.0/16 (link-local), 172.16.0.0/12, 192.0.0.0/24, 192.0.2.0/24 (TEST-NET-1), 192.168.0.0/16, 198.18.0.0/15 (benchmark), 198.51.100.0/24 (TEST-NET-2), 203.0.113.0/24 (TEST-NET-3), 224.0.0.0/4 (multicast), 240.0.0.0/4 (reserved).
- `bytes_zero(b, begin, end)`; **`is_private_ipv6(array<uint8_t,16>)`** — `::/128`, `::ffff:0:0/96` (через is_private_ipv4), `::/96`, 64:ff9b::/96 (NAT64), 100::/64 (discard-only), 2001:db8::/32 (documentation), 2001:0::/32 (TEREDO), 2002::/16 (6to4 → рекурсия в IPv4-проверку), fc00::/7 (ULA), fe80::/10 (link-local), ff00::/8 (multicast).
- `is_private_addr(ResolvedAddr)` — диспетч по `is_ipv6`.
- `parse_ipv4_number(part, out)` — поддержка десятичных/`0x`/`0`-octal форм (обфускация IPv4: `2130706433`, `0x7f000001`, `0177.0.0.1`), переполнение → false.
- `is_obfuscated_ipv4(host)` — если все части парсятся как числа и не являются валидным IP-literal (`os::parse_ip_literal` == nullopt) → обфускация → блокировать.
- `last_label_all_digits(host)` — последний label чисто числовой (например `127.0.0.1` без точек-разделителей? — защита от числовых хостов).
- `strip_brackets`, `trim_ows`.
- `is_valid_dns_host(host)` — длина ≤ 253, не начинается с `.`, labels `[a-z0-9-]`, не начинаются/заканчиваются на `-`, label ≤ 63.
- `parse_port_str(port_str)` — ≤ 5 цифр, `from_chars`, диапазон 1..65535, иначе invalid_argument.

### Парсинг и резолв
- `format_host_header(u)` — `[v6]` если есть `:`; порт опускается если дефолтный (443/80).
- `canonical_url_string(u)` — `scheme://host_header + path_and_query`.
- `resolve_redirect_target_impl(base, location)` — полная RFC-разрешающая логика: абсолютная схема → как есть; `//host` → `base.scheme:` + location; `/path` → origin+location; `?query` → origin+base_path+location; `#frag` → canonical+location; иначе relative → origin + directory(base_path) + location.
- `deadline_remaining_ms(deadline, cancel)` — если cancel запрошен → throw "request cancelled"; если дедлайн прошёл → throw "request timed out"; иначе остаток (clamp в INT_MAX).
- `wait_socket_cancellable(fd, want_read, want_write, deadline, cancel)` — цикл: slice = при cancel `min(rem, 50ms)`, иначе всё; `os::wait_socket`; проверка cancel/deadline.
- **`struct Connection`** — RAII-сокет: `fd`, `use_tls`, `os::TlsStream tls`, `CancelToken cancel`; move-only; деструктор закрывает tls+socket.
  - `write_all(data, deadline)`: TLS-путь — wait-then-write с slice ≤ 1000ms при cancel; plain — цикл `os::send_nonblock` + `wait_socket_cancellable`.
  - `read_some(dst, deadline)`: TLS — slice-чтение с обработкой "tls: read timed out"; plain — `os::recv_nonblock` + wait.
- `struct HttpResponseHead { int status; std::string location, content_type; optional<uint64_t> content_length; bool is_chunked; }`.
- `struct BufferedStream { Connection& conn; vector<uint8_t> buf; size_t pos; }`:
  - `avail()`; `fill(deadline)` — memmove остатка + дочитка 16 KiB;
  - `read_header_block(deadline)` — поиск `\r\n\r\n`; если буфер > 64 KiB → "response headers exceed limit";
  - `read_crlf_line(deadline)` — строка chunk-заголовка (кап 4096);
  - `read_exact(count, out, deadline)`; `consume_crlf(deadline)`.
- `parse_response_head(block)` — проверка `HTTP/1.`; статус-код 100..599; заголовки: `location`, `content-type`, `content-length` (from_chars, конфликт дублей → ошибка), `transfer-encoding: chunked`.
- `read_chunked_body(stream, max_bytes, deadline)` — hex-размер chunk (`from_chars` base 16), `chunk_len == 0` → конец; превышение `max_bytes` → ошибка; `read_exact` + `consume_crlf`.
- `read_response_body(stream, head, max_bytes, deadline)` — chunked / content-length (reserve ≤ 256 KiB) / до EOF.
- `open_pinned_connection(target, pinned_ips, deadline, cancel)` — по каждому IP: `os::connect_tcp_ip(ip, port, slice)`; при https — `os::TlsStream::connect(fd, host, is_ip_host, slice)`; slice-эскалация при cancel: 200ms → ×2 → 1000ms cap; ошибки таймаута при живом cancel — retry.
- `is_redirect_status(status)` — 301/302/303/307/308.
- `parse_authority(authority, scheme, host_out, port_out)` — запрет userinfo (`@`) и percent-encoding; IPv6 в `[...]` (через `os::parse_ip_literal`, обязателен v6); дефолтный порт 443/80; иначе DNS-host с валидацией.

### Публичные функции
- **`ParsedUrl parse(std::string_view raw, bool allow_http)`**:
  1. пустой/> 8192 → invalid_argument;
  2. controle/space/backslash-символы (`<= 0x1F`, `0x7F`, ' ', '\\') → invalid_argument;
  3. поиск `"://"` (не в нуле) → scheme (lower); только `https` (или `http` при allow_http);
  4. отрезание фрагмента (`#`); authority = до первого `/?`;
  5. `parse_authority`;
  6. path_and_query: пусто → "/"; начинается с `?` → "/"+rest; иначе rest.
- **`bool is_private_ip(string_view ip)`** — strip brackets → `os::parse_ip_literal`; не распарсилось → **true** (fail-closed); иначе `is_private_addr`.
- **`bool is_blocked_host(string_view host)`** — пусто → true; IP-literal → `is_private_addr`; strip trailing точек; `localhost`, `*.localhost`, `*.local`, `*.internal` → true; `is_obfuscated_ipv4` или last-label-цифры → true.
- **`vector<string> resolve(host, port)`** — blocked → throw; literal IP: private → throw, иначе `{literal}`; иначе `os::resolve_host` (DNS): пусто → throw; каждый адрес private → throw; возврат списка literal'ов.
- `detail::resolve_redirect_target` — обёртка.
- **`detail::fetch_with(raw, opts, resolver)`** — главный цикл:
  1. валидация opts (timeout > 0, redirects >= 0, max_bytes > 0, resolver);
  2. `deadline = now + timeout_ms`;
  3. цикл hops: cancel-check; `parse(current_raw, allow_http)`; `is_blocked_host` → throw; `resolver(host, port)` → pinned IPs;
  4. `open_pinned_connection`;
  5. запрос: `GET path HTTP/1.1`, `Host`, `User-Agent: seppia/1.0`, `Accept: image/*,*/*;q=0.8`, `Accept-Encoding: identity`, `Connection: close`;
  6. `BufferedStream` → header block → `parse_response_head`;
  7. redirect: hop >= max_redirects → throw; иначе `resolve_redirect_target` и continue;
  8. status вне [200,300) → throw "upstream returned HTTP N";
  9. `read_response_body` → `FetchResult{body, content_type, final_url = canonical_url_string(target)}`.
- **`FetchResult fetch(raw, opts)`** — `fetch_with` с резолвером `resolve`.

---

# ЧАСТЬ I-Бis. `src/core/os.h` и `src/core/os/`

---

## src/core/os.h (730 строк)

Центральный системный API. Namespace `seppia::os` (+ `seppia::env`).

### Константы и типы
- `k_is_windows` / `k_is_linux` — compile-time флаги платформы.
- `bool is_wsl() noexcept` — WSL-детект (кэшируется).
- `is_wddm_host()` — `k_is_windows || is_wsl()`.
- `using FileHandle = std::intptr_t`; `k_invalid_file = -1`.
- `using seppia::HostMemInfo` (из `seppia/types.h`).
- `using SocketHandle = std::intptr_t`; `k_invalid_socket = -1`.
- `enum class NetEventMask : uint8_t { none=0, readable=1, writable=2, hangup=4, error=8 }` + `operator|`, `operator&`, `has_mask`.
- `struct NetEvent { SocketHandle fd; uint64_t tag; NetEventMask mask; }`.
- `struct ResolvedAddr { bool is_ipv6; std::array<uint8_t,16> bytes; std::string literal; }`.

### Сетевые функции (реализация — os/net.cpp)
- `listen_tcp(host, port, backlog, bound_port_out) → SocketHandle`;
- `accept_nonblock(listen_fd)`, `recv_nonblock(fd, dst, would_block)`, `send_nonblock(fd, src, would_block)`;
- `shutdown_socket_write(fd)`, `close_socket(fd)`;
- `set_tcp_options(fd, keepalive_idle_s=10, keepalive_interval_s=3, keepalive_probes=3, user_timeout_ms=15000)`;
- `parse_ip_literal(text) → optional<ResolvedAddr>`, `resolve_host(host, port) → vector<ResolvedAddr>`;
- `wait_socket(fd, want_read, want_write, timeout_ms)`, `socket_peer_reset(fd)`;
- `connect_tcp_ip(ip_literal, port, timeout_ms)`;
- `recommended_reactor_shards()`; `format_http_host_port(host, port)`.
- `namespace detail`: `k_max_tls_renegotiations_per_read = 8`; `struct TlsRenegotiateBudget { int count; bool try_consume(); }` (++count ≤ 8); `verify_loopback_peer_match(reader, writer)`.
- `class TlsStream` — pImpl TLS-стрим над сокетом: `connect(fd, server_name, is_ip_host, timeout_ms)`, `write_all(data, timeout_ms)`, `read_some(dst, timeout_ms)`, `close()`; move-only.
- `class NetReactor` — pImpl epoll/kqueue/WSAPoll-реактор: `add/modify/remove(fd, tag, mask)`, `wait(out, timeout_ms)`, `wake()`.
- `class SignalWaiter` — pImpl: `wait(timeout_ms)`, `is_signaled()`, `trigger()`.

### Файлы и память
- `bool supports_vmm_ram_parking()` — VMM-парковка в RAM только Linux без WSL.
- `struct FileVersion { volume, file, size_bytes (u64); change_s, change_ns, write_s, write_ns (i64); fingerprint(); operator== }` — идентичность файла; `file_version(handle|path)`.
- `struct DirectReadOp { aligned_offset_bytes; aligned_dst; aligned_bytes; }`.
- `class MappedFile` — mmap-файл + direct-I/O: `data()`, `size()`, `empty()`, `version()`, `path()`; advises `advise_sequential/random/willneed/dontneed/dontneed_range`; `resident_bytes(offset, bytes)`; `offset_of(ptr, bytes)`; `is_cached(offset, bytes)`; `prefers_file_backed_tail(need)` (static); `prefers_cached_read()`, `prefers_cached_read_cold()`; `direct_align_bytes()`; `release_buffered_mapping()`; `read_direct(...)`, `read_direct_batch(ops)`, `read_cached(...)`; move-only; pImpl `DirectState`.
- `class DirectWriter` — O_DIRECT-писатель с fallback: `k_align_bytes = 4096`; `write_at(aligned_offset, src, bytes)`, `flush_range(...)`, `truncate_and_close(exact_bytes)`, `close()`, `is_direct()`; `pwrite_aligned` (приватно).
- `struct PrefaultRange { const std::byte* data; std::size_t bytes; }`; `class AsyncPrefaulter` — фоновая предзагрузка страниц: `start(ranges)`, `stop()`, `active()`, `finished()`, `prefaulted_bytes()`.
- `read_file(path) → vector<byte>`, `read_text(path) → string`; `open_file_write(path, exclusive) → FILE*`, `open_temp_file_exclusive(path)`, `create_dir_private(dir)`, `sync_file(fp, path)`.
- `enum class IoErrorClass : uint8_t { io_error=0, enospc=1, unsupported_direct=2 }`; `class IoError : std::runtime_error { kind() }`.
- `open_readonly(path) → FileHandle`, `open_direct_readonly(path, is_direct_out)`, `file_size_bytes(handle)`, `close_file(handle)`, `pread_all(handle, offset, size, dst)`, `pread_direct(handle, aligned_offset, aligned_bytes, dst)`.
- `sync_parent_dir(path)`, `atomic_replace(tmp, final_path, accept_existing_on_race)`.
- `class DirLock` — эксклюзивная блокировка каталога (flock/LockFileEx): `lock_exclusive(dir)`, `try_lock_exclusive(dir)`, `unlock()`, `is_locked()`, move-only; приватно `acquire(dir, blocking)`.
- Динамические библиотеки: `open_library(names, system_only)`, `library_symbol(lib, symbol)`, `open_cuda_driver_library()`, `load_nvml_library()`, `invoke_seh_guarded(fn, arg, faulted_out, fault_return)` (SEH-фильтр access violation на Windows).
- Аллокаторы: `alloc_aligned(bytes, align=64)`, `free_aligned(ptr)`, `alloc_host(bytes)`, `alloc_host_huge(bytes)`, `has_translating_gpu_iommu()`, `free_host(ptr, bytes)`, `reserve_host(bytes)`, `commit_host/decommit_host/release_host`, `copy_stream(dst, src, bytes)`, `prefetch_read(ptr)`, `page_size_bytes()`.
- `struct HostCapacity { HostMemInfo memory; optional<size_t> cgroup_available_bytes; size_t pin_limit_bytes, pin_headroom_bytes; }`; `host_capacity()`, `host_mem_info()`, `host_pin_limit_bytes()`, `has_host_pin_limit_override()`, `host_pin_headroom_bytes()`, `windows_dxgi_non_local_budget_bytes(luid, node_mask)`, `trim_working_set(min_reclaimable)`, `trim_heap()`, `configure_allocator()`.
- `namespace detail`: `is_wsl_osrelease`; `supports_vmm_ram_parking(is_linux, is_wsl) = is_linux && !is_wsl`; `k_cma_free_adjust_threshold_bytes = 256 MiB`; `CmaMemInfo{total, free, has_total}`; `ProcMemInfo{total, available, cma_total, cma_free, has_cma_total, commit_limit, committed, swap_total, swap_free}`; `parse_proc_meminfo`, `parse_proc_meminfo_cma_bytes`, `effective_linux_cma_free_bytes`, `apply_linux_cma_free_adjustment` (вычет CMA-free из available, если CMA-free ≥ 256 MiB), `pin_limit_base_bytes(total, cma_total) = total > cma ? total - cma : 0`, `windows_commit_available_bytes(avail_pagefile, growth, live)`; `CgroupMemCap{limit, available}`; `read_cgroup_mem`, `read_cgroup_v1_mem`, `clamp_cgroup_mem`, `finalize_host_capacity(info, cg, cma_total, ram_cap, pin_limit_override, pin_headroom_override, live, wddm_host)`; `k_pagefile_reserve_bytes = 4 GiB`; `Pagefile{size, max, drive_free, drive}`; `pagefile_drive(nt_path)`, `pagefile_growth_bytes(files)`; `is_translating_iommu_type`, `sysfs_gpu_has_translating_iommu`; `direct_writer_sync_count()`; `read_cgroup_cpu_quota`; `WinGroupMask{group, mask}`, `WinNumaNodeRecord`, `WinCacheRecord`, `WinCoreRecord`.
- `within_pin_limit(bytes)`, `has_ram_headroom(bytes, headroom_bytes)`.
- `k_max_checkpoint_shards = 4096`; `FdLimitInfo{soft_limit, open_fds, max_map_count, current_map_count}` + `fd_headroom()/map_headroom()`; `HeadroomStatus{ok, low_warning, insufficient}`; `HeadroomCheck{status, message}`; `fd_limit_info()`, `check_fd_vma_headroom(shard_count, info)`.
- CPU: `CpuFeatures{has_avx2, has_f16c, has_fma, has_avx_vnni, has_avx512f/bw/vl/dq/vnni/vbmi/bf16}`; `CpuL3Group{numa_node, physical_cpu_ids, l3_size_bytes}`; `CpuTopology{logical_cpus, physical_cores, perf_cores, eff_cores, usable_physical_cores, cgroup_cpu_quota, numa_node_count, l3_groups}`; `probe_cpu_features()`, `probe_cpu_topology()`, `effective_cpu_count()`, `pci_device_numa_node(bus_id)`, `numa_node_free_bytes(node)`, `is_numa_node_allowed(node)`, `pin_current_thread(cpu_ids)`.
- `cpu_relax()` — `_mm_pause` / `__yield` / `asm("yield")`.
- `CpuTicks{total, idle, valid}`; `SwapInfo{total_bytes, used_bytes}`; `ram_total_bytes()`, `ram_available_bytes()`, `swap_info()`, `cpu_name()`, `cpu_ticks()`.
- Терминал: `is_tty(fd)`, `is_tty_stdout()`, `terminal_cols()`, `enable_vt_output()`, `enable_utf8_output()`.
- Прочее: `home_dir()`, `env_var/has_env/set_env/unset_env`, `cuda_visible_devices()`, `try_random_bytes/random_bytes`, `process_id()`, `hex_u64`, `local_time_hms_ms()`, `utc_time_iso8601_ms()`, `unique_temp_path(target)`, `path_utf8/path_from_utf8`.

### `namespace seppia::env` — типизированные env-хелперы
- `str(name)`, `integer(name) → optional<int>` (strtol, строгий полный разбор), `integer_or(name, fallback)`, `floating(name) → optional<float>` (strtof), `floating_or`, `flag(name) → optional<bool>` ("1/true/TRUE/on/ON/yes/YES" → true; "0/false/FALSE/off/OFF/no/NO" → false; иначе целое ≠ 0; иначе nullopt).

---

## src/core/os/iommu.cpp (86 строк)

IOMMU-детект для решения о hugepage/pinning (влияет на `alloc_host_huge`).

- Анонимный namespace: `read_sysfs_hex_u32(path)` — читает первую строку sysfs-файла, ожидает `0x`-prefixed hex, `from_chars` base 16; исключения → nullopt.
- `detail::is_translating_iommu_type(type)` — trim; `"DMA"` или `"DMA-FQ"` → true (транслирующий IOMMU; identity не считается).
- `detail::sysfs_gpu_has_translating_iommu(sysfs_pci_root)` — обход `/sys/bus/pci/devices/*`: читает `vendor` (ожидает `0x10de` = NVIDIA) и `class` (base class `0x03` = display, сравнение `(pci_class >> 16) == 0x03`); затем `iommu_group/type` — если тип транслирующий → true. Все исключения глотаются; `directory_iterator` с `skip_permission_denied`.
- `has_translating_gpu_iommu()` — на Linux: `static const bool` (кэш при первом вызове) = `sysfs_gpu_has_translating_iommu("/sys/bus/pci/devices")`; иначе false.

---

## src/core/os/term.cpp (77 строк)

Терминальные утилиты:
- `is_tty(fd)` — `_isatty` (Win) / `isatty` (POSIX); `fd < 0` → false.
- `is_tty_stdout()` — `_fileno(stdout)` / `STDOUT_FILENO`.
- `terminal_cols()` — Win: `GetConsoleScreenBufferInfo` → `srWindow.Right - Left + 1`, если ≥ 40; POSIX: `ioctl(TIOCGWINSZ)` → `ws_col` если ≥ 40; иначе 0.
- `enable_vt_output()` — Win: `GetConsoleMode` + установка `ENABLE_VIRTUAL_TERMINAL_PROCESSING`; POSIX: всегда true.
- `enable_utf8_output()` — Win: `SetConsoleOutputCP(CP_UTF8)` если ещё не UTF-8; POSIX: true.

---

## src/core/os/direct_io_internal.h (32 строки)

Внутренний интерфейс direct-I/O (общий для direct_io.cpp / mapped.cpp / fs.cpp):
- `k_direct_align_min_bytes = 4096`; `k_direct_batch_max_ops = 64`.
- `using DirectFallbackFn = void (*)(const void* ctx, const DirectReadOp& op)` — callback фолбэка (buffered-чтение одного оп-а).
- `void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept` — prefetch-советование (реализация в fs.cpp).
- Платформенные объявления: Win — `read_overlapped(handle, label, tag, offset_bytes, dst, req_bytes, expected_bytes, align, invalid_param_out)` и `read_direct_batch_async(void* handle, file_size, align, ops, fallback, ctx)`; Linux — `read_direct_batch_async(int fd, ...)` с теми же аргументами.

---

## src/core/os/direct_io.cpp (911 строк)

Direct-I/O: чтение батчами (io_uring → libaio → fallback) и `DirectWriter`.

### Константы и Win-ветка
- `k_max_win_read_bytes = 64 MiB`.
- `reopen_buffered_no_reparse(path, access, out_err)` — `CreateFileW` с `FILE_FLAG_OPEN_REPARSE_POINT`; проверяет через `GetFileInformationByHandle`, что файл не reparse point (иначе `ERROR_ACCESS_DENIED`) — защита от symlink-атак.
- `struct WinBatchEvents` — до 64 manual-reset events (ленивый `CreateEventW`), RAII-закрытие.
- `thread_overlapped_event()` — thread_local event (создаётся при первом использовании).
- `is_aligned_direct_op(op, align, max_bytes)` — `aligned_bytes ∈ (0, max_bytes]`, offset/bytes/dst выровнены по `align`.

### Linux-ветка: io_uring
- `std::atomic<bool> g_uring_disabled{false}` — глобальный kill-switch (ENOSYS/EPERM/EACCES при setup).
- `is_read_complete(op, file_size, res)` — `res >= min(op.aligned_bytes, file_size - offset)`.
- `ring_ptr<T>(base, off)` — пересчёт mmap-смещений.
- **`struct DirectUring`** — обёртка io_uring:
  - поля: `ring_fd`, указатели/размеры mmap'ов SQ/CQ ring и SQE-массива, `sq_head/tail/ring_mask/array`, `cq_head/tail/ring_mask`, `cqes`, `max_batch`, `attempted`;
  - `close()` — munmap всех трёх отображений + close(fd);
  - `ensure_open()` — однократно: `syscall(__NR_io_uring_setup, 64, &params)`; при ENOSYS/EPERM/EACCES ставит `g_uring_disabled`; `FD_CLOEXEC`; вычисляет размеры sq_ring/cq_ring (с учётом `IORING_FEAT_SINGLE_MMAP` — один общий mmap); `mmap(MAP_SHARED|MAP_POPULATE)` SQ ring, CQ ring, SQEs; заполняет указатели по `params.sq_off/cq_off`; `max_batch = min(sq_entries, cq_entries)`;
  - `submit_chunk(fd, file_size, batch, ok_out)` — ядро батча:
    1. для каждой операции: memset SQE, `opcode = IORING_OP_READ`, fd/off/addr/len, `user_data = i`; `sq_array[idx] = idx`; `ok_out[i] = false`; `++tail`;
    2. **release-barrier** `__atomic_store_n(sq_tail, tail, RELEASE)` — публикация SQE перед чтением ядром;
    3. цикл `io_uring_enter(ring_fd, to_submit, min_complete, IORING_ENTER_GETEVENTS)`: при фатальной ошибке (не EINTR/EAGAIN/EBUSY) → `drain_in_flight()` + close + return false;
    4. `reap_cqes()` — **acquire-load** `cq_tail`, обход CQE: `ok_out[user_data] = is_read_complete(...)`; release-store `cq_head`;
    5. transient-retry счётчик (>EINTR-простоев без прогресса > 64 → drain+close+false).
- **`struct DirectAio`** — fallback libaio: `io_setup(64)`; `submit_chunk`: заполняет `iocb` (IOCB_CMD_PREAD), `io_submit`, затем блокирующий `io_getevents` до сбора всех событий; при неудаче — `io_destroy` + false.
- **`read_direct_batch_async(fd, file_size, align, ops, fallback, ctx)`** (Linux): thread_local `DirectUring` + `DirectAio`; пытается uring, иначе aio, иначе все op'ы через fallback; `max_req = 0x7ffff000 & ~(align-1)`; чанкует по `max_chunk = min(64, ring.max_batch)`; невалидные оп-ы → fallback сразу; при сбое submit'а — fallback для чанка и остатка.
- Платформа без io_uring: все op'ы → fallback.

### Классификация ошибок
- Win: `classify_win32_error(err)` — `ERROR_DISK_FULL/ERROR_HANDLE_DISK_FULL` → enospc; `ERROR_INVALID_PARAMETER/ERROR_NOT_SUPPORTED` → unsupported_direct; иначе io_error.
- POSIX: `classify_errno(err)` — `ENOSPC`/`EDQUOT` → enospc; `EINVAL/EOPNOTSUPP/ENOTSUP` → unsupported_direct; иначе io_error.

### `DirectWriter` (реализация в этом же файле)
- Конструктор `(path, preallocate_bytes)`: валидация (ненулевой, кратный 4096); Win — `CreateFileW(CREATE_NEW, FILE_FLAG_NO_BUFFERING)`, при `ERROR_INVALID_PARAMETER` — повтор без NO_BUFFERING; `SetFilePointerEx+SetEndOfFile` для преаллокации (при ошибке — удаление файла + IoError); POSIX — `open(O_CREAT|O_EXCL|O_NOFOLLOW|O_RDWR|O_CLOEXEC [| O_DIRECT], 0600)` с EINTR-retry; при EINVAL/EOPNOTSUPP — повтор без O_DIRECT (`is_direct_ = false`); `ftruncate(preallocate)`.
- Move-конструктор/присваивание — exchange handle/fd + `is_direct_`.
- `truncate_and_close(exact_bytes)`: закрывает direct-хендл; Win — переоткрывает buffered (reopen_buffered_no_reparse), `SetFilePointerEx+SetEndOfFile+FlushFileBuffers`; POSIX — `ftruncate` + `fsync` (EINTR-retry); обе — инкремент `g_direct_writer_sync_count` при успехе; ошибка → IoError.
- `close()` — CloseHandle/close + `is_direct_ = false`.
- `pwrite_aligned(offset, buf, bytes)`: Win — циклы `WriteFile` чанками ≤ 64 MiB, при `ERROR_INVALID_PARAMETER` и активном direct — переход на buffered-хендл; POSIX — `pwrite` чанками ≤ 64 MiB, EINTR-retry, при EINVAL на Linux — сброс флага O_DIRECT через `fcntl(F_SETFL, flags & ~O_DIRECT)` и повтор; ошибка → IoError(classify).
- `write_at(aligned_offset, src, bytes)`: валидация (offset кратен 4096); если src выровнен или не direct: прямая запись full-частей + добивка хвоста zero-Pad-буфером 4096; иначе bounce-путь: `alloc_host(min(align_up(bytes), 4 MiB))`, RAII-гард `free_host`, чанками по `buf_bytes` с memset-добивкой до кратности 4096.
- `flush_range(offset, bytes)`: только для **не**-direct (иначе no-op): Win — `trim_working_set(256 MiB)`; Linux — `sync_file_range(SYNC_FILE_RANGE_WRITE|WAIT_AFTER)` + `posix_fadvise(POSIX_FADV_DONTNEED)`; прочее — no-op.
- `direct_writer_sync_count()` — геттер счётчика fsync (test-hook).

---

## src/core/os/fs.cpp (774 строки)

Файловые операции: чтение, атомарная запись, блокировки, prefault.

### Анонимный namespace
- `template <class Out> Out read_stream(path)` — `ifstream(binary|ate)`; `tellg` для размера (отрицательный → ошибка); читает весь файл в `Out` (vector<byte> или string); ошибки открытия/чтения → runtime_error с путём.
- Win: `is_transient_win32_fs_error(err)` — `ERROR_ACCESS_DENIED`, `ERROR_SHARING_VIOLATION`, `ERROR_LOCK_VIOLATION`, `ERROR_DELETE_PENDING` (повторяемые при atomically-rename).

### `detail::advise_willneed_ptr(ptr, bytes)`
- Win: динамический импорт `PrefetchVirtualMemory` из kernel32 (`GetModuleHandleW` + `GetProcAddress`, кэш в static); один range → prefetch.
- POSIX: выравнивание начала вниз по странице; `madvise(MADV_POPULATE_READ)` (если доступен), иначе `MADV_WILLNEED`; длина с учётом head-отступа.

### `AsyncPrefaulter` (реализация здесь)
- `struct State { atomic<bool> stop, finished; atomic<size_t> active_workers, prefaulted_bytes; vector<thread> workers; }` — деструктор ставит stop и join'ит.
- `start(ranges)`: filtr пустых; `k_parallel_min_bytes = 256 MiB`; `n_workers = total >= 256MiB ? clamp(hw/4, 1, 4) : 1`, где `hw = max(1, effective_cpu_count())`; нарезка ranges на шарды по `stripe_bytes = align_up(ceil_div(total, n_workers), page)` (равномерное распределение байтов, границы страниц);
- воркер-лямбда: по каждому range — чанками `k_chunk = 16 MiB`: `advise_willneed_ptr` на текущий и следующий чанк; затем **побайтовое touch-чтение** каждой страницы (`acc ^= base[p]`, volatile sink против оптимизации), обновляя `prefaulted_bytes` каждые 256 страниц; проверка `stop` каждые 256 страниц и на чанках;
- при завершении всех воркеров (`active_workers.fetch_sub == 1` и не stop) — `finished = true`.
- `stop()` — `state_.reset()`; `active()/finished()/prefaulted_bytes()` — атомарные геттеры.

### Чтение/запись файлов
- `read_file(path)` / `read_text(path)` — обёртки `read_stream`.
- `open_file_write(path, exclusive)`: Win — проверка reparse-point для не-exclusive, `CreateFileW(CREATE_NEW|CREATE_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT)`, повторная проверка атрибутов, `_open_osfhandle` + `_fdopen("wb")`; POSIX — `open(O_WRONLY|O_CREAT|O_NOFOLLOW|O_CLOEXEC [| O_EXCL | O_TRUNC], 0600)` с EINTR-retry + `fdopen`.
- `open_temp_file_exclusive(path)` = `open_file_write(path, true)`.
- `create_dir_private(dir)`: пустой путь → invalid_argument; `create_directories`; если каталог создан нами (не существовал) — `chmod 0700` (POSIX).
- `sync_file(fp, path)`: null → runtime_error; Win — `_commit(fileno)`; POSIX — цикл `fsync` с EINTR-retry.

### Дескрипторы и предчтение
- `open_readonly(path)`: Win — до 16 попыток `CreateFileW(GENERIC_READ, SHARE_READ|WRITE|DELETE, OPEN_EXISTING, FILE_FLAG_OVERLAPPED)` с экспоненциальной задержкой `min(25, 1 << min(attempt,5)) + (thread_id & 3)` ms и выходом при directory-атрибуте; POSIX — `open(O_RDONLY|O_CLOEXEC)` с EINTR-retry.
- `open_direct_readonly(path, is_direct_out)`: Win — `FILE_FLAG_NO_BUFFERING|OVERLAPPED`, при `ERROR_INVALID_PARAMETER` — fallback на buffered; Linux — `O_DIRECT`, при EINVAL/EOPNOTSUPP/ENOTSUP — fallback; прочее — IoError.
- `file_size_bytes(handle)` — Win `GetFileSizeEx`; POSIX `fstat` (только регулярные файлы).
- `FileVersion::fingerprint()` — `math::fnv1a64` по массиву из 7 полей (volume, file, size, change_s/ns, write_s/ns).
- `file_version(path)` — open_readonly + file_version(handle) + close; `file_version(handle)` — Win: `GetFileInformationByHandle` + `FileBasicInfo` (ticks → s/ns: `/10000000`, `%10000000*100`); POSIX: `fstat` (st_dev/st_ino/st_size/st_ctim/st_mtim).
- `close_file(handle)` — CloseHandle/close.
- `pread_all(handle, offset, size, dst)` — Win: `detail::read_overlapped` (align=0) + проверка полноты; POSIX: цикл `pread` чанками ≤ 1 GiB, EINTR-retry, EOF → runtime_error.
- `pread_direct(handle, aligned_offset, aligned_bytes, dst)` — Win: `read_overlapped` с align=4096 и `invalid_param` → IoError(unsupported_direct); POSIX: цикл pread, EINVAL/EOPNOTSUPP → unsupported_direct; возврат фактического числа байт.

### Атомарная замена и блокировки
- `sync_parent_dir(path)` — POSIX: `open(parent, O_RDONLY|O_DIRECTORY)` + `fsync` (Win — no-op).
- `atomic_replace(tmp, final_path, accept_existing_on_race)`:
  - Win: до 16 попыток: (1) если доступны `FILE_RENAME_FLAG_POSIX_SEMANTICS|REPLACE_IF_EXISTS` — `SetFileInformationByHandle(FileRenameInfoEx)` с буфером `FILE_RENAME_INFO` (выравнивание по uintptr_t), затем `FlushFileBuffers`; (2) иначе `MoveFileExW(REPLACE_EXISTING|WRITE_THROUGH)`; при transient-ошибке — sleep `min(30, 2 << min(attempt,4)) + (tid & 3)` ms; после всех попыток: если `accept_existing_on_race` и цель — валидный regular-файл ≥ 8 байт — удалить tmp и выйти; иначе throw;
  - POSIX: `fs::rename` + `sync_parent_dir`.
- `unique_temp_path(target)` — `target + ".tmp." + pid + "." + seq(fetch_add) + "." + hex_u64(nonce)`, где nonce — thread_local mt19937_64, затравленный random_device.
- `DirLock`: POSIX — `open(dir, O_RDONLY|O_DIRECTORY|O_CLOEXEC)` + `flock(LOCK_EX [| LOCK_NB])`; Win — `CreateFileW(dir/.seppia.lock, GENERIC_READ|WRITE, OPEN_ALWAYS, HIDDEN)` + `LockFileEx(EXCLUSIVE [| FAIL_IMMEDIATELY])`; `unlock()` — `flock(LOCK_UN)+close` / `UnlockFileEx+CloseHandle`; move-семантика через exchange.

---

## src/core/os/mapped.cpp (699 строк)

Реализация `MappedFile`: mmap + direct-I/O + кэш-политики.

### `struct MappedFile::DirectState`
- Поля: `FileVersion version`; `std::once_flag open_once`; `atomic<size_t> align_bytes`; Win: `cached_open_once`, `direct_handle`, `cached_handle`; Linux: `direct_fd`, `cached_open_once`, `atomic<int> cached_fd`, `cache_fit_once`, `bool cold_use_cached`;
- `matches_inode(fd)` — `file_version(fd)` совпадает по (volume, file);
- деструктор — закрывает все хендлы/фд.

### Конструктор `MappedFile(path)`
1. `open_readonly(path)` → handle; `file_version(handle)` → version (ошибка/не-regular → close + runtime_error);
2. `size_ = version.size_bytes` (проверка in_range<size_t>); нулевой размер — ранний выход;
3. Win: `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`; POSIX: `mmap(PROT_READ, MAP_PRIVATE, fd, 0)` + close(fd);
4. сохраняет path, direct_.

### Advice и residency
- `advise_sequential()` — `madvise(MADV_SEQUENTIAL)` на весь диапазон (non-Win).
- `advise_random(offset, bytes)` — `MADV_RANDOM` на page-выровненный диапазон.
- `advise_willneed(offset, bytes)` — делегат `detail::advise_willneed_ptr`.
- `advise_dontneed(offset, bytes)`: Win (0,0) → `trim_working_set(256 MiB)`; POSIX — `MADV_DONTNEED` на page-границах + (Linux) `posix_fadvise(POSIX_FADV_DONTNEED)` через existing cached_fd или временно открытый fd с проверкой inode.
- `advise_dontneed_range(ptr, bytes)` — вычисляет offset от data_.
- `resident_bytes(offset, bytes)` — `mincore` батчами по 1024 страниц (Linux/Apple): считает резидентные страницы × page_size, clamp по len; иначе 0.
- `offset_of(ptr, bytes)` — проверка включения в диапазон + границ.

### Кэш-политики
- `is_cached(offset_bytes, bytes)`:
  - Win: `K32QueryWorkingSetEx` (динамически из kernel32) по 16 семплам страниц; если резидентных ≥ половины — true; иначе (и если len < 256 KiB) — эвристический timing-тест: XOR-чтение 16 семплов, `elapsed < 20 µs × sample_count` → кэш;
  - Linux: `mincore` по всем страницам (если ≤ 16) или 16 равномерным семплам; `resident*2 >= total` → true;
  - прочее — true.
- `prefers_file_backed_tail(need_bytes)` (static): WDDM-хост → всегда true; иначе `reserve = min(total/4, clamp(total/8, 512 MiB, 4 GiB))`; `avail = effective_available`; true если `avail <= reserve || need > avail - reserve`.
- `prefers_cached_read()` — есть direct_ && size > 0 && путь непустой (Win/Linux).
- `prefers_cached_read_cold()` — Linux-only: не WDDM; однократно (`cache_fit_once`): `headroom = clamp(total/8, 2 GiB, 8 GiB)`; `cold_use_cached = avail > headroom && size <= avail - headroom` (большой файл целиком влезает в RAM → читать через page cache, а не O_DIRECT).

### Direct-чтение
- `direct_align_bytes()` — `call_once(open_once)`: Win — `ReOpenFile(GENERIC_READ, FILE_FLAG_NO_BUFFERING|OVERLAPPED)` + `FileStorageInfo.LogicalBytesPerSector` (если > 4096 и степень двойки → align = sector); Linux — `open(O_RDONLY|O_CLOEXEC|O_DIRECT)` + проверка inode; хранит атомарно (0 = недоступен).
- `release_buffered_mapping()` — если direct доступен: munmap/UnmapViewOfFile + закрытие mapping-хендлов и cached-хендлов (освобождение RAM для больших моделей).
- `read_direct(aligned_offset, aligned_dst, aligned_bytes)`:
  1. валидации (dst != null, offset < size);
  2. `expected = min(aligned_bytes, size - offset)`;
  3. лямбда `fallback_copy(done)` — догоняет через `copy_stream` из mmap (если mappingreleased — ошибка);
  4. если align == 0 или offset/bytes/dst не выровнены → fallback сразу;
  5. Win: `read_overlapped` (NO_BUFFERING), при invalid_param — align := 0 + fallback;
  6. POSIX: `pread` чанками ≤ `0x7ffff000 & ~(align-1)`; короткий невыровненный read → fallback; EINVAL → align := 0 + fallback; EOF → runtime_error.
- `read_direct_batch(ops)`: 0 ops → return; 1 op → read_direct; валидация всех; `align == 0` → последовательный fallback; иначе `detail::read_direct_batch_async(handle/fd, size, align, ops, fallback_one, this)` (io_uring/aio батч, фолбэк-колбэк на каждый неудавшийся оп).
- `read_cached(offset, dst, bytes)`: Win — `ReOpenFile(SEQUENTIAL_SCAN|OVERLAPPED)` + read_overlapped; Linux — однократный `open(O_RDONLY)` + `posix_fadvise(SEQUENTIAL)` + цикл pread ≤ 1 GiB; иначе `copy_stream(data_ + offset, ...)`.

---

## src/core/os/mem.cpp (1208 строк)

Хост-память: capacity, pin-лимиты, cgroup, copy_stream с non-temporal stores.

### Константы и x86-копии
- `k_stream_min_bytes = 256 KiB` — порог non-temporal копирования; `k_huge_page_bytes = 2 MiB`.
- `copy_nt_avx2(dst, src, n)` (`noinline`, target avx2): head-выравнивание dst по 32 (memcpy), затем циклы по 128 байт (`4×_mm256_loadu_si256` + `4×_mm256_stream_si256`), затем по 32, остаток memcpy; **в конце `_mm_sfence()`** — non-temporal stores слабовпоряддочны, sfence делает их видимыми для CUDA DMA.
- `copy_nt_sse2(dst, src, n)` — аналог на SSE (head по 16, циклы 64/16, sfence).

### Вспомогательные (POSIX)
- `round_up_page(bytes)` = `align_up(bytes, page_size_bytes())`; `round_up_page_checked` — с проверкой переполнения (bad_alloc).
- `parse_u64(sv)` — trim + from_chars (только цифры).
- `read_limit(path)` — одна строка числа из файла (иначе nullopt; многострочность → nullopt).
- `read_cgroup_stat_field(path, field)` — поиск "field value" в stat-файле.
- `saturating_add_bytes(a, b)` — `a <= MAX - b ? a+b : MAX`.
- `reclaimable_file_bytes(inactive_file, dirty, writeback)` — `inactive_file - saturating(dirty+writeback)` (не ниже 0).
- `read_cgroup_v1_reclaimable_file(path)` — парсит total_inactive_file/total_dirty/total_writeback (или локальные inactive_file/dirty/writeback).
- `cgroup_controllers_has_controller(controllers, wanted)` — поиск "memory" в CSV-списке.
- `parse_env_mib(name)` — `SEPPIA_HOST_RAM_MB` / `SEPPIA_HOST_PIN_LIMIT_MB` / `SEPPIA_HOST_PIN_HEADROOM_MB`: strtoll MiB → bytes (насыщение до SIZE_MAX).
- `ram_override_bytes()` = `parse_env_mib("SEPPIA_HOST_RAM_MB").value_or(0)`.
- `read_proc_meminfo()` — читает `/proc/meminfo` (буфер 16 KiB, EINTR-retry) → `detail::parse_proc_meminfo`.
- `free_huge_buddy_bytes()` (Linux + MADV_HUGEPAGE) — парсит `/proc/buddyinfo`: для каждой зоны (пропуская DMA) суммирует блоки порядка ≥ huge_order (2 MiB / page_size); насыщение до SIZE_MAX при переполнении.

### Windows-специфика
- `struct VmCountersEx2` — ABI ProcessVmCounters(3) (static_assert: sizeof == 112, working_set_size @32, private_working_set_size @96).
- `query_reclaimable_ws_bytes()` — `NtQueryInformationProcess` (динамически из ntdll): `reclaim = max(0, working_set - private_working_set - 64 MiB DLL allowance)`; fallback `K32GetProcessMemoryInfo`.
- `struct PagefileInfoEx` (ABI SystemPageFileInformationEx(144), sizeof == 40) + `parse_pagefile` — из имени `\Device\HarddiskVolumeN` извлекает букву диска (`pagefile_drive`), `GetDiskFreeSpaceExW` для free bytes.
- `job_limits_memory()` — `IsProcessInJob` + `QueryInformationJobObject`: есть ли memory-лимиты job-объекта.
- `query_pagefile_growth_bytes()` — если job лимитит память → 0; иначе NtQuerySystemInformation(144) с ростом буфера (4 KiB → 64 KiB, статус `STATUS_INFO_LENGTH_MISMATCH`); парсит до 16 pagefile-записей; `pagefile_growth_bytes(files)`: по каждому уникальному диску — `min(room_to_max, free - 4 GiB reserve)`, суммирует.
- `win_alloc_error(fn, bytes)` — текст ошибки с `ullAvailPageFile`.

### Публичные функции
- `prefetch_read(ptr)` — `__builtin_prefetch(ptr, 0, 1)` / `_mm_prefetch(T1)`.
- `alloc_aligned(bytes, align)` — валидации (ненулевой, степень двойки); Win `_aligned_malloc`, POSIX `posix_memalign(max(align, sizeof(void*)))`; bad_alloc при неудаче.
- `free_aligned(ptr)` — `_aligned_free` / `std::free`.
- `alloc_host(bytes)` — Win: `VirtualAlloc(MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE)` (ошибки коммита → bad_alloc); POSIX: `mmap(PROT_READ|WRITE, PRIVATE|ANONYMOUS|NORESERVE)` page-aligned + **`madvise(MADV_NOHUGEPAGE)`** (защита от THP-compaction stalls).
- `alloc_host_huge(bytes)` — Linux: если < 2 MiB → alloc_host; иначе mmap с запасом 2 MiB, выравнивание начала по 2 MiB (munmap хвостов), решение `use_huge = has_translating_gpu_iommu() && free_huge_buddy_bytes() >= mapped` (THP только при транслирующем IOMMU и достаточных buddy-блоках), `madvise(MADV_HUGEPAGE|NOHUGEPAGE)`.
- `free_host(ptr, bytes)` — VirtualFree(MEM_RELEASE) / `munmap(round_up_page(bytes))`.
- `reserve_host(bytes)` — Win: `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)`; POSIX = alloc_host.
- `commit_host(base, offset, bytes)` — Win: page-align границ + `VirtualAlloc(MEM_COMMIT, PAGE_READWRITE)`; POSIX — no-op.
- `decommit_host(base, offset, bytes)` — Win: `VirtualFree(MEM_DECOMMIT)` на page-границах; POSIX: `madvise(MADV_DONTNEED)`.
- `release_host` = free_host.
- **`copy_stream(dst, src, bytes)`** — 0 или dst==src → return; `< 256 KiB` → memcpy; x86_64: `has_avx2` (кэш `probe_cpu_features()`) → `copy_nt_avx2`, иначе `copy_nt_sse2`; прочее архитектуры → memcpy.
- `page_size_bytes()` — кэш: Win `GetSystemInfo`, POSIX `sysconf(_SC_PAGESIZE)`, дефолт 4096.

### Host capacity (анонимный namespace + detail)
- `pin_limit_bytes(pin_base, host_total_known, override, wddm)` — override → override; неизвестно total → SIZE_MAX; иначе `seppia::default_host_pin_limit_bytes(pin_base, wddm)` (из `seppia/vram.h`).
- `pin_headroom_bytes(total, override, wddm)` — override или `vram::host_pin_headroom_bytes(total, 0, wddm)`.
- `read_host_capacity(live)`:
  - Win: `GlobalMemoryStatusEx` → total/avail_phys; `commit_available = windows_commit_available_bytes(avail_pagefile, query_pagefile_growth_bytes(), live)`; `reclaimable_ws = live ? 0 : query_reclaimable_ws_bytes()` (capped по total-avail); `available = raw + capped_reclaim`;
  - Apple: `sysctlbyname(hw.memsize)` + `host_statistics64(HOST_VM_INFO64)`: available = (free + inactive + speculative) × page;
  - Linux: `read_proc_meminfo()`; `avail_adj = apply_linux_cma_free_adjustment(available, cma)`; если `vm.overcommit_memory == 2` — commit_available = commit_limit - committed (или 0); затем cgroup v2 (`read_cgroup_mem("/proc/self/cgroup", "/sys/fs/cgroup")`) или v1 (`read_cgroup_v1_mem`);
  - возврат `finalize_host_capacity(info, cg, cma_total, ram_override, pin_limit_env, pin_headroom_env, live, is_wddm_host())`.
- `host_mem_info()` = `read_host_capacity(false).memory`; `host_capacity()` = `read_host_capacity(true)`.
- `detail::finalize_host_capacity` — применяет cgroup-кламп (если !live), RAM-cap (env), считает `pin_base = min(non_cma_total, total)`, pin_limit/pin_headroom (с env-override).
- `detail::parse_proc_meminfo(text)` — построчный парсер: MemTotal, MemAvailable, MemFree, CmaTotal, CmaFree, CommitLimit, Committed_AS, SwapTotal, SwapFree (КБ → байты ×1024, насыщение); если нет MemAvailable — available = MemFree.
- `detail::read_cgroup_mem` — v2: ищет строку `0::<rel>` в /proc/self/cgroup; обход dirs от корня (до 64 уровней, запрещён `..`); для каждого.dir читает `memory.max`/`memory.high` (минимум), `memory.current`, `memory.stat` (inactive_file, file_dirty, file_writeback → reclaimable); `available = min(limit - (current - reclaim_file))`.
- `detail::read_cgroup_v1_mem` — аналог для v1: контроллер "memory"; `memory.limit_in_bytes` (sentinel `< 1<<60` и `< host_total`), `memory.usage_in_bytes`, reclaimable из memory.stat.
- `detail::clamp_cgroup_mem(info, cg)` — клампит total/available/commit/reclaimable по limit.
- `detail::pagefile_drive(nt_path)` — `\Device\...\X:` → буква (lower/upper).
- `detail::pagefile_growth_bytes(files)` — как описано выше.

### Публичные утилиты
- `has_host_pin_limit_override()`, `host_pin_limit_bytes()`, `host_pin_headroom_bytes()` — через read_host_capacity.
- `windows_dxgi_non_local_budget_bytes(luid, node_mask)` — Win: `CreateDXGIFactory1` → `EnumAdapterByLuid` → `QueryVideoMemoryInfo(NON_LOCAL)`: `remaining = Budget - CurrentUsage` (clamp SIZE_MAX).
- `trim_working_set(min_reclaimable)` — Win: если reclaimable < min — no-op; иначе `SetProcessWorkingSetSize(-1, -1)`.
- `trim_heap()` — Linux glibc: `malloc_trim(0)`.
- `configure_allocator()` — Linux: `mallopt(M_MMAP_THRESHOLD, 64KiB)`, `M_TRIM_THRESHOLD, 64KiB`, `M_ARENA_MAX, 4` (мелкие аллокации → heap, минимум arena'ов).
- `within_pin_limit(bytes)`, `has_ram_headroom(bytes, headroom)` (через `vram::has_ram_headroom_bytes`).
- `ram_total_bytes()`, `ram_available_bytes()`, `swap_info()` (Linux: из meminfo), `supports_vmm_ram_parking()`.

---

## src/core/os/net.cpp (1203 строки)

Сокеты, Reactor, DNS.

### Анонимный namespace
- Win: `WsaInit` (WSAStartup 2.2, WSACleanup в деструкторе), `ensure_wsa()`; `to_native/from_native`; `set_nonblocking` (ioctlsocket FIONBIO).
- POSIX: `set_nonblocking` — `fcntl(F_SETFL, flags|O_NONBLOCK)` + `F_SETFD fd|FD_CLOEXEC`.
- `extract_port(sockaddr_storage)` — ntohs для v4/v6.

### Сокеты
- `listen_tcp(host, port, backlog, bound_port_out)`: валидация порта; снятие `[...]`; `getaddrinfo(AI_PASSIVE)`; по каждому результату: socket (SOCK_NONBLOCK|SOCK_CLOEXEC на POSIX), `set_nonblocking`, `SO_REUSEADDR` (POSIX) / `SO_EXCLUSIVEADDRUSE` (Win), `IPV6_V6ONLY` (если адрес не unspecified), `bind`, `listen(eff_backlog = backlog > 0 ? backlog : 512)`, `getsockname` → bound_port; первый успех — возврат.
- `accept_nonblock(listen_fd)`: Linux — `accept4(SOCK_NONBLOCK|SOCK_CLOEXEC)`; Win/POSIX — `accept` + `set_nonblocking`.
- `recv_nonblock(fd, dst, would_block)`: Win — chunk ≤ INT_MAX, WSAEWOULDBLOCK → would_block; POSIX — цикл с EINTR-retry, EAGAIN/EWOULDBLOCK → would_block.
- `send_nonblock(fd, src, would_block)`: **сначала fault-инъекция** `fault::should_fail(fault::Point::http_midstream_rst, src.size())` → -1; Win/POSIX аналогично recv (MSG_NOSIGNAL на POSIX).
- `shutdown_socket_write(fd)` — SD_SEND/SHUT_WR; `close_socket(fd)`.
- `set_tcp_options(fd, idle, interval, probes, user_timeout)`: `TCP_NODELAY` + `SO_KEEPALIVE`; Win — `WSAIoctl(SIO_KEEPALIVE_VALS)`; Linux — `TCP_KEEPIDLE/KEEPINTVL/KEEPCNT/USER_TIMEOUT`; Apple — `TCP_KEEPALIVE` + `SO_NOSIGPIPE`.
- `recommended_reactor_shards()` — cores ≤ 4 → 1; ≤ 12 → 2; иначе 4.
- `format_http_host_port(host, port)` — `[v6]:port`.
- `detail::verify_loopback_peer_match(reader, writer)` — `getpeername(reader)` == `getsockname(writer)` (семейство+порт+адрес) — защита wake-сокетов от чужих подключений.
- `parse_ip_literal(text)` — ≤ 64 байт, без NUL/'%'; `inet_pton` v4 → v6; нормализация через `inet_ntop` в `literal`; bytes копируются в ResolvedAddr.
- `resolve_host(host, port)` — `getaddrinfo` (SOCK_STREAM); дедуп по literal; возврат вектора ResolvedAddr.
- `wait_socket(fd, want_read, want_write, timeout_ms)` — Win WSAPoll; POSIX poll с дедлайн-циклом (EINTR-retry до deadline).
- `socket_peer_reset(fd)` — `getsockopt(SO_ERROR)` + poll(0) на POLLERR/POLLHUP/POLLNVAL.
- `connect_tcp_ip(ip_literal, port, timeout_ms)` — `getaddrinfo(AI_NUMERICHOST)`; socket + nonblocking; `connect`: при EINPROGRESS/WSAEWOULDBLOCK — `wait_socket(write, timeout)` + `getsockopt(SO_ERROR)`; затем `set_tcp_options(fd)`.

### `NetReactor::Impl` — три реализации
- **Linux (epoll)**: `epoll_create1(EPOLL_CLOEXEC)` + `eventfd(EFD_NONBLOCK|CLOEXEC)` для wake; маппинг `fd_to_tag`/`tag_to_fd` (unordered_map); `k_wake_tag = UINT64_MAX`; `to_epoll_events` (EPOLLIN/OUT + всегда EPOLLRDHUP); `add/modify` (epoll_ctl + маппинги), `remove`; `wait`: `epoll_wait` в EINTR-цикл, фильтр wake-события, дренаж eventfd (пока read == 8; повторный write если wake_pending снова); `wake`: exchange wake_pending + write(1).
- **Apple/FreeBSD (kqueue)**: `EVFILT_USER` (ident=1) для wake; `apply(fd, tag, mask)` — EV_SET на EVFILT_READ/WRITE с EV_ENABLE/EV_DISABLE; `wait` — kevent с timespec; маппинг EV_EOF → hangup, EV_ERROR → error.
- **Windows (WSAPoll)**: wake —(loopback TCP-пара: listener + writer, accept с верификацией `verify_loopback_peer_match`, до 16 попыток за 1000 ms); `wait` — WSAPoll по всем fd + wake-socket; обработка revents (POLLHUP дополнительно выставляется как readable для дренажа).
- **Прочее POSIX (poll+pipe)**: pipe для wake; poll по всем.
- Фасад `NetReactor` — pImpl, move-only; все методы делегируют (при отсутствии impl — false/-1).

---

## src/core/os/proc.cpp (995 строк)

Процесс, окружение, сигналы, CPU-имена.

### Вспомогательное
- Win: `win_utf8_to_wide/win_wide_to_utf8` (MultiByteToWideChar CP_UTF8), `win_env_wide` (GetEnvironmentVariableW с ростом буфера).
- `detail::is_wsl_osrelease(osrelease)` — icase-поиск "microsoft" или "wsl".
- `is_wsl()` — кэшировано: Win — env `SEPPIA_SIMULATE_WSL2 == "1"`; Linux — `SEPPIA_SIMULATE_WSL2`, затем `access("/dev/dxg")`, затем чтение `/proc/sys/kernel/osrelease` (256 байт) + `is_wsl_osrelease`.

### Библиотеки
- `open_library(names, system_only)` — Win: `LoadLibraryExW` с `LOAD_LIBRARY_SEARCH_SYSTEM32[|_DLL_LOAD_DIR]` при system_only; POSIX: `dlopen(RTLD_LAZY|RTLD_LOCAL)`.
- `library_symbol(lib, symbol)` — GetProcAddress/dlsym.
- `open_cuda_driver_library()` — `{"nvcuda.dll", "libcuda.so.1", "libcuda.so"}`, system_only=true.
- `load_nvml_library()` — Win: `nvml.dll` или `%ProgramFiles%\NVIDIA Corporation\NVSMI\nvml.dll`; POSIX: `libnvidia-ml.so.1`.
- `invoke_seh_guarded(fn, arg, faulted_out, fault_return)` — MSVC: `__try/__except` на `EXCEPTION_ACCESS_VIOLATION|EXCEPTION_IN_PAGE_ERROR` (фильтр `seh_access_violation_filter`); прочее — прямой вызов.

### Лимиты дескрипторов
- `fd_limit_info()` — Win: `GetProcessHandleCount`, soft_limit = 16711680 (фикция), max_map_count = 0; POSIX: `getrlimit(RLIMIT_NOFILE)` (RLIM_INFINITY → 0), счётот fd через `opendir("/proc/self/fd")` (минус сам каталог), `max_map_count` из `/proc/sys/vm/max_map_count`, `current_map_count` — подсчёт строк `/proc/self/maps` (буфер 16 KiB).
- `check_fd_vma_headroom(shard_count, info)`: `shard_count > k_max_checkpoint_shards (4096)` → insufficient; `<= 32` → ok; `need_fds = shards*2 + 64`, `need_maps = shards*2 + 256`; нехватка fd → insufficient с текстом "raise the limit with 'ulimit -n N'"; нехватка maps → insufficient с "sysctl -w vm.max_map_count=N"; запас < 2×need → low_warning; иначе ok.

### CPU-информация
- `cpu_name()` — Linux: `/proc/cpuinfo` "model name" (fallback Hardware/cpu model/Model Name); Win x64: CPUID 0x80000002-4 (brand string), иначе `PROCESSOR_IDENTIFIER`; Apple: `sysctlbyname machdep.cpu.brand_string`.
- `cpu_ticks()` — Linux: первая строка `/proc/stat` (user/nice/sys/idle/iowait/irq/softirq/steal; idle_all = idle+iowait); Win: `GetSystemTimes` (idle vs kernel+user).
- `home_dir()` — Win: HOME → USERPROFILE → HOMEDRIVE+HOMEPATH; POSIX: HOME.

### Окружение (mutex-защищённое)
- `posix_env_mutex()` — глобальный mutex (getenv/setenv не thread-safe при конкурентных setenv).
- `env_var(name)` — Win: wide-конверсия; POSIX: под mutex `getenv`.
- `has_env(name)` — Win: GetEnvironmentVariableW + `GetLastError != ERROR_ENVVAR_NOT_FOUND`; POSIX: getenv != nullptr.
- `set_env/unset_env` — Win SetEnvironmentVariableW; POSIX setenv(name, value, 1)/unsetenv под mutex.
- `cuda_visible_devices()` = `env_var("CUDA_VISIBLE_DEVICES")`.

### CSPRNG
- `try_random_bytes(dst)` — Win: `BCryptGenRandom` чанками ≤ 16 MiB; BSD: `arc4random_buf`; Linux: `getrandom` (EINTR/ENOSYS-обработка) + fallback `/dev/urandom`; `random_bytes` — бросает при неудаче.

### Прочее
- `process_id()`, `hex_u64` (`%016llx`), `local_time_hms_ms` (`%02d:%02d:%02d.%03d`, localtime_r/_s), `utc_time_iso8601_ms` (`%04d-%02d-%02dT%02d:%02d:%02d.%03dZ`, gmtime_r/_s).

### SignalWaiter (impl в этом файле)
- Глобальные: `k_max_signal_waiters = 16`; `g_sig_mu`, `g_sig_refcount`, `g_sig_flag` (atomic bool), `g_sig_count`; Win: `g_sig_events[16]` (atomic<void*>), `g_sig_in_flight`, prev-handlers, `g_ctrl_installed`; POSIX: `g_sig_write_fds[16]` (AtomicFd), prev sigaction, `g_installed_sighup`.
- Win-колбэки: `win_wake_all_events()` — SetEvent по всем slot'ам (in_flight счётчик); `win_crt_signal_handler(signo)` — при повторном(signo) сигнале — сброс на SIG_DFL + raise; `win_console_ctrl_handler` — аналог для Ctrl-C/Close.
- POSIX-колбэки: `posix_wake_all_pipes()` — write('s') во все write-fd; `posix_signal_handler(signo)` — сохраняет errno, при повторном — SIG_DFL + unblock + raise.
- **Win Impl**: слот event'а (CreateEventW manual-reset); при refcount==0 — сброс флага/счётчика, `SetConsoleCtrlHandler` + `signal(SIGINT/SIGTERM)`; если флаг уже поднят — SetEvent сразу; `wait(timeout)`: проверка флага, `WaitForSingleObject` с slice ≤ 25 ms и дедлайном; `trigger()` — флаг + wake all + свой event.
- **POSIX Impl**: `pipe2(O_NONBLOCK|O_CLOEXEC)` (или pipe + fcntl); слот write-fd; при refcount==0 — `SIGPIPE → SIG_IGN`, `sigaction(SIGINT/SIGTERM, SA_RESTART)`, SIGHUP (только если не SIG_IGN); `wait`: poll по read-fd с дедлайном, дренаж pipe; `trigger()` — флаг + posix_wake_all_pipes + свой write.
- Деструкторы: снятие слота, восстановление handler'ов при refcount==0, спин на `g_sig_in_flight == 0` (cpu_relax), закрытие pipe/event.

---

## src/core/os/tls.cpp (723 строки)

TLS-клиент без линковки: **dlopen OpenSSL (POSIX) или Schannel (Win)**.

### Общие константы
- `k_tls_io_chunk_bytes = 16384`; Win: `k_max_enc_buffer_bytes = 2 MiB`.
- `remaining_ms(deadline)`, `send_socket_all(fd, data, deadline)` (цикл send_nonblock + wait_socket), `recv_socket_some(fd, dst, deadline)`.

### POSIX: динамический OpenSSL
- Константы протокола: `k_ssl_verify_peer = 1`, `k_ssl_ctrl_set_tlsext_hostname = 55`, `k_tlsext_nametype_host_name = 0`, `k_ssl_ctrl_set_min_proto_version = 123`, `k_tls1_2_version = 0x0303`, `k_x509_check_no_partial_wildcards = 0x4`, `k_ssl_error_want_read = 2`, `want_write = 3`, `zero_return = 6`, `k_x509_v_ok = 0`.
- `struct OpenSslApi` — 27 function-пойнтеров (TLS_client_method, SSL_CTX_new/free/set_default_verify_paths/set_verify/ctrl, SSL_new/free/set_bio/ctrl/set1_host/set_hostflags/get0_param/connect/read/write/shutdown/get_error/get_verify_result, BIO_s_mem/new/free/read/write/ctrl_pending, X509_VERIFY_PARAM_set1_ip_asc).
- `bind_sym(primary, fallback, name, fn)` — ищет символ в ssl-библиотеке, при отсутствии в crypto.
- `struct OpenSslRuntime` — однократно (function-local static): `open_library({"libssl.so.3", "libssl.so.1.1", "libssl.so", "libssl.3.dylib", "libssl.dylib"})` + crypto-аналог; биндит все символы; создаёт ctx: `tls_client_method()`, `SSL_CTX_set_default_verify_paths`, `SSL_CTX_ctrl(SET_MIN_PROTO_VERSION, TLS1_2)`, `SSL_CTX_set_verify(VERIFY_PEER)`; при любом сбое ctx == nullptr.
- `openssl_runtime()` — бросает `"tls: system OpenSSL library unavailable"` при отсутствующем ctx.
- **`TlsStream::Impl` (POSIX)**: `api`, `ssl`, `rbio/wbio` (memory BIO), `fd`.
  - `close()` — SSL_shutdown + SSL_free;
  - `flush_wbio(deadline)` — цикл: `bio_ctrl_pending(wbio) > 0` → `bio_read` в буфер 16 KiB → `send_socket_all`;
  - `pump_rbio(deadline)` — `recv_socket_some` → `bio_write(rbio)` (EOF → false);
  - `handshake(server_name, is_ip_host, deadline)`: IP-хост → `ssl_get0_param` + `X509_VERIFY_PARAM_set1_ip_asc`; иначе `SSL_ctrl(SET_tlsext_hostname)` (SNI) + `SSL_set_hostflags(NO_PARTIAL_WILDCARDS)` + `SSL_set1_host`; затем цикл `SSL_connect`: rc==1 → проверка `SSL_get_verify_result == X509_V_OK`; `SSL_ERROR_WANT_READ` → pump_rbio; `WANT_WRITE` → flush_wbio; иначе throw;
  - `write_all(data, timeout)` — чанками ≤ 16 KiB `SSL_write` + flush + обработка WANT_*;
  - `read_some(dst, timeout)` — `SSL_read`; `SSL_ERROR_ZERO_RETURN` → 0 (EOF); WANT_READ → pump (EOF → 0); WANT_WRITE → flush.
- `TlsStream::connect(fd, server_name, is_ip_host, timeout)` — валидации, SSL_new, два memory-BIO, `SSL_set_bio`, handshake; возврат stream.

### Windows: Schannel
- `utf8_to_wide_strict(input)` — MultiByteToWideChar с `MB_ERR_INVALID_CHARS`.
- **`TlsStream::Impl` (Win)**: `CredHandle cred`, `CtxtHandle ctx`, `SecPkgContext_StreamSizes sizes`, `has_cred/has_ctx`, `target_name` (wstring), `enc_buf/dec_buf` + `dec_off`.
  - `close()` — `ApplyControlToken(SCHANNEL_SHUTDOWN)` + `DeleteSecurityContext` + `FreeCredentialsHandle`;
  - `recv_into_enc(deadline)` — лимит enc_buf 2 MiB; recv 16 KiB → append;
  - `send_and_free_token(token, deadline)` — send_socket_all + FreeContextBuffer (исключение → free + rethrow);
  - `acquire_client_credentials(expiry)` — флаги `SCH_CRED_NO_DEFAULT_CREDS | AUTO_CRED_VALIDATION | USE_STRONG_CRYPTO`; при наличии `SCH_CREDENTIALS_VERSION` — `SCH_CREDENTIALS` с `grbitDisabledProtocols = SSL2|SSL3|TLS1_0|TLS1_1` (запрет старых протоколов); иначе legacy `SCHANNEL_CRED` с `grbitEnabledProtocols = TLS1_2 [| TLS1_3]`;
  - `drive_handshake_loop(st, allow_empty_first_step, deadline)` — цикл `SEC_I_CONTINUE_NEEDED/SEC_E_INCOMPLETE_MESSAGE`: recv в enc_buf (если нужно), `InitializeSecurityContextW` с `req_flags = ISC_REQ_SEQUENCE_DETECT|REPLAY_DETECT|CONFIDENTIALITY|ALLOCATE_MEMORY|STREAM`, отправка token'а, обработка `SECBUFFER_EXTRA` (memmove остатка в enc_buf);
  - `query_stream_sizes()` — `QueryContextAttributesW(SECPKG_ATTR_STREAM_SIZES)`;
  - `handshake(server_name, is_ip, deadline)` — IP: снятие скобок + `parse_ip_literal` (валидация); `acquire_client_credentials`; первый `InitializeSecurityContextW`; `drive_handshake_loop`; `query_stream_sizes`;
  - `write_all(data, timeout)` — чанками ≤ `sizes.cbMaximumMessage`: буфер `cbHeader + chunk + cbTrailer`, три SecBuffer (STREAM_HEADER/DATA/STREAM_TRAILER), `EncryptMessage`, `send_socket_all`;
  - `read_some(dst, timeout)` — отдача из `dec_buf`; иначе recv + `DecryptMessage` (4 SecBuffer); `SEC_E_INCOMPLETE_MESSAGE` → recv+повтор; `SEC_I_CONTEXT_EXPIRED` → 0; `SEC_I_RENEGOTIATE` → **budget** `TlsRenegotiateBudget::try_consume()` (≤ 8 renegotiations на вызов read_some, иначе throw "renegotiation limit exceeded") + `drive_handshake_loop(CONTINUE_NEEDED, true)` + `query_stream_sizes`; накопление `SECBUFFER_DATA` в dec_buf, `SECBUFFER_EXTRA` → memmove в enc_buf.
- `TlsStream::connect` (Win) — Impl + handshake.
- Фасад `TlsStream` — move-only pImpl; `write_all/read_some` бросают `"tls: stream is closed"` при отсутствии impl; `close()` делегирует.

---

## src/core/os/cpu.cpp (954 строки)

CPUID, топология, NUMA, affinity.

### Anon namespace
- `query_cpuid(leaf, subleaf, regs[4])` — `__cpuidex` (MSVC) / `__cpuid_count`.
- `read_xcr0()` — `_xgetbv(0)` / inline asm `xgetbv`.
- `detect_cpu_features_uncached()` — leaf 0 (max_leaf), leaf 1 (ECX: OSXSAVE bit27, AVX bit28), xcr0 (YMM-состояние bits 1|2 = 0x6, ZMM bits 1|2|5|6|7 = 0xE6), leaf 7.0 (AVX2 bit5, AVX512F bit16), leaf 7.1 (USING); делег `detail::decode_cpu_features`.
- `parse_i64_sv`, `read_first_line`, `read_sysfs_int` — парсинг sysfs.
- `cgroup_has_controller(controllers, wanted)` — CSV-поиск.
- Linux: `parse_cpu_list(text)` — "0-3,8" → set<int> (диапазоны + одиночные, < 65536); `read_cgroup_cpu_quota_linux()`; `parse_cache_size_bytes(sv)` — "32768K"/"32M" → байты (K/M/G/B); `read_cpu_l3_info_linux(cpu_dir, numa, key_out, size_out)` — `cache/index3` (level==3) или перебор `index*`: key = "numa:shared_cpu_list", size из `size`; `read_cpu_numa_node_linux(cpu_dir)` — каталог `nodeN`;
- `probe_cpu_topology_linux()`:
  1. `sched_getaffinity` → разрешённые CPU;
  2. perf/eff-множества из `/sys/devices/cpu_core/cpus` и `cpu_atom/cpus`;
  3. обход `/sys/devices/system/cpu/cpuN`: online-фильтр; `topology/physical_package_id`, `topology/core_id`, numa, L3; группировка в `CoreInfo` по (pkg, core_id); representative = минимальный cpu_id;
  4. fallback при пустом sysfs: `hardware_concurrency`;
  5. подсчёт: `usable_cores` (ядра с разрешённым CPU), perf/eff-счётчики; `cgroup_cpu_quota = read_cgroup_cpu_quota_linux()`; `usable_physical_cores = max(1, min(usable, quota))`; L3-группы по ключу; сортировки;
- Win: `query_win_process_groups()` — GetProcessGroupAffinity + mask; `probe_cpu_topology_windows()` — `GetLogicalProcessorInformationEx(RelationAll)`: NUMA-записи, L3-кэши, ProcessorCore (EfficiencyClass); делег `detail::build_win_cpu_topology`.

### detail
- `decode_cpu_features(max_leaf, r1, xcr0, r7_0, r7_1)` — чистая функция декодирования (тестируемая): OSXSAVE+AVX обязательны; YMM-state (xcr0 & 0x6); `has_fma` (r1[2] bit12), `has_f16c` (bit29); leaf 7: `has_avx2` (r7_0[1] bit5), `has_avx_vnni` (r7_1[0] bit4); при ZMM-state: avx512f (bit16), dq (bit17), bw (bit30), vl (bit31), vbmi (r7_0[2] bit1), vnni (bit11), bf16 (r7_1[0] bit5, только при avx512f).
- `read_cgroup_cpu_quota(proc_cgroup_path, cgroup_root)` — v2: строка `0::rel` → обход вверх по `cpu.max` ("quota period", "max" → пропуск), `capped = max(1, quota/period)`, минимум по цепочке; v1: строка с контроллером "cpu" → обход `cpu.cfs_quota_us`/`cfs_period_us` по кортам `cpu`, `cpu,cpuacct`, `cpuacct,cpu`, ``;
- `build_win_cpu_topology(numa, l3, cores, allowed_groups)` — cpu_to_numa из group-masks; CoreSummary (encoded_cpu, allowed_cpu, efficiency_class, logical_count); perf/eff по разнице EfficiencyClass; L3-группы из cache-записей (fallback — по NUMA-нодам);
- `is_win_numa_node_allowed(numa_node, numa_nodes, process_groups)` — пересечение group-masks.

### Публичные функции
- `probe_cpu_features()` — static-кэш `detect_cpu_features_uncached()`.
- `probe_cpu_topology()` — Linux/Win-реализации; прочее — hardware_concurrency-заглушка.
- `effective_cpu_count()` — Linux: `hardware_concurrency` ∩ `sched_getaffinity` ∩ cgroup-quota; Win: `GetActiveProcessorCount`; прочее — hardware_concurrency; минимум 1.
- `pci_device_numa_node(pci_bus_id)` — нормализация BDF (добавление "0000:" при одном двоеточии, lower); `/sys/bus/pci/devices/<bdf>/numa_node`.
- `numa_node_free_bytes(node)` — `/sys/devices/system/node/nodeN/meminfo`: `(MemFree + FilePages) × 1024`.
- `is_numa_node_allowed(node)` — Linux: `Mems_allowed_list` из `/proc/self/status`; Win: `GetNumaNodeProcessorMaskEx` + process groups; прочее — только node 0.
- `pin_current_thread(cpu_ids)` — Linux: `cpu_set_t` + `pthread_setaffinity_np`; Win: `GROUP_AFFINITY` (группа = id/64, бит = id%64) + `SetThreadGroupAffinity`; прочее — false.


---

# ЧАСТЬ II. `src/cuda/`

Слой «единственная граница с железом»: все примитивы CUDA живут здесь (`src/cuda/`), а вся арифметика headroom/pin-бюджета — в чистом CPU-слое `src/mem/` (см. deep_02). Потокобезопасность: все классы move-only либо явно документированы; единственные точки stream-sync — `cuda::sync_download/sync_setup/drain_teardown` (perf-lint запрещает сырые `cudaStreamSynchronize`/`cudaDeviceSynchronize` в горячих путях).

---

## src/cuda/arena.h (51 строка)

`class Arena` — обёртка над одним `DeviceBuffer` как «ареной» для workspace-раскладок (`layout::Placement`). Namespace `seppia::cuda`.

Поля: `DeviceBuffer storage_`.

Методы:
- `Arena() = default`; `explicit Arena(std::size_t bytes)` — сразу аллоцирует `storage_(bytes)`.
- `void resize(std::size_t bytes, Stream stream)`:
  1. `bytes == storage_.bytes()` → no-op;
  2. если арена непуста: **при непустом `stream` — `cuda::sync_setup(stream)`** (гарантия, что предыдущие работы по Storage завершены, прежде чем освобождать буфер), затем `storage_.reset()` (cudaFree);
  3. если `bytes > 0` — `storage_ = DeviceBuffer(bytes)` (cudaMalloc).
- `void resize(const layout::Placement& placement, Stream stream)` — делегат `resize(placement.total_bytes, stream)`.
- `void resize(std::size_t bytes)` (без stream): `SEPPIA_CHECK(!storage_ || bytes == storage_.bytes(), "cuda::Arena::resize: pass Stream when resizing non-empty arena")` — **без stream разрешён только no-resize непустой арены** (иначе был бы unsynchronized free); затем reset + аллокация.
- `void resize(const layout::Placement&)` — делегат.
- `void release() noexcept` — `storage_.reset()`.
- `std::byte* at(std::size_t offset_bytes) const noexcept` — `data() + offset` (наружу отдаётся «сырой» указатель внутри арены; валидность offset'а не проверяется).
- `void* data() const noexcept`, `std::size_t capacity_bytes() const noexcept`, `explicit operator bool()` — геттеры.

Использование: workspace'ы графов/ядер, где размер известен из `layout::Placement` (см. `core/layout.h`); перерасмершение только вне горячего пути.

---

## src/cuda/device.h (14 строк)

Фасад двух ф-ций детекта устройства:
- `seppia::cuda::detail::l2_hints_enabled() noexcept -> bool` — включены ли L2-persist hints (реализация в `device.cpp`; учитывает `SEPPIA_L2_HINTS` env и версию CUDA);
- `seppia::cuda::detail::cuda_toolkit_version() noexcept -> int` — скомпилированная версия CUDA runtime в формате `1000*major + 10*minor + patch` (например 12080 для 12.8).

Публичные inline-обёртки `seppia::cuda::l2_hints_enabled()` / `cuda_toolkit_version()` просто проксируют `detail::`. Используются ядрами/blas-слоем для ветвления «hints available» и `graph.cpp` (conditional graph capture требует CUDART ≥ 12080).

---

## src/cuda/probe.h (29 строк)

API зондавания VRAM/RAM и admission-ledger'а. Namespace `seppia::cuda`.

### `struct DeviceVramInfo`
- `std::size_t free_bytes = 0` — свободная VRAM (учёт seppia: free − зарезервировано движком);
- `std::size_t total_bytes = 0` — всего VRAM устройства.

### Функции
- `DeviceVramInfo device_vram_info(int device = -1)` — бросает при неудаче; `device = -1` → текущее устройство.
- `std::optional<DeviceVramInfo> try_device_vram_info(int device = -1) noexcept` — без исключений (nullopt при ошибке).
- `std::optional<DeviceVramInfo> telemetry_vram_info(int device = -1) noexcept` — вариант для телеметрии (моет NVML/атомарный кэш; не трогает admission-счётчики).
- `std::size_t available_vram_above_floor(int device, std::size_t floor_bytes)` — сколько VRAM можно занять, не опускаясь ниже `floor_bytes` (учёт ledger-резерва); бросает при ошибке.
- `std::optional<std::size_t> try_available_vram_above_floor(int device = -1, std::size_t floor_bytes = 0) noexcept`.
- `std::size_t available_ram_above_floor(std::size_t floor_bytes = 0) noexcept` — хост-RAM-аналог (pin-бюджет).
- `std::size_t graph_pool_reserved_bytes(int device = -1) noexcept` — байты, зарезервированные graph-пулом cudaMallocAsync (входит в «занятое» при планировании).
- `std::optional<std::size_t> nvml_free_bytes(int device)` — «сырой» free из NVML (для сверки).
- `std::optional<std::size_t> process_usage_bytes(int device)` — память процесса на устройстве по NVML.
- `admission::Ledger& memory_ledger()` — глобальный реестр резервов VRAM (reserve/commit/release; см. `include/seppia/admission.h`).
- `std::optional<admission::Reading> observe_memory(const admission::Limit& limit)` — снимок текущего потребления относительно лимита (для planner'ов).
- `std::size_t refresh_host_memory()` — перечитать хост-память (os::host_capacity) и обновить кэш pin-бюджета; возвращает актуальный доступный объём.

Реализация — `probe.cpp` (см. ниже). Все `noexcept`-варианты — обёртки с `try/catch(...)` для телеметрии в горячих путях.

---

## src/cuda/dma.h (48 строк)

Публичный фасад DMA-батчинга поверх `core/dma_wave.h`. Namespace `seppia::cuda`.

### Re-exports
`using dma::append_coalesced_plane_segments; dma::DeviceSegment; dma::DmaCopy; dma::PackPlan; dma::SegmentCursor; dma::total_segment_bytes;` — см. разбор `src/core/dma_wave.{h,cpp}`.

### `class DmaBatch`
Некопируемый, move-only исполнитель батч-копий.
- `static constexpr std::size_t k_max_wave_ops = dma::k_max_wave_ops` (= 128).
- `void copy_async(std::span<const DmaCopy> ops, Stream stream)` — публичный вход: разбивает `ops` на «волны» ≤ 128 операций с hazard-проверками пересечений (plan_dma_wave) и выполняет каждую волну через `cudaMemcpyBatchAsync` (CUDA 13+), при недоступности батча — fallback на пооперационный `cudaMemcpyAsync` (`copy_per_op_async`). Флаги `batch_disabled_`/`force_fail_`/`force_alias_` позволяют тестам эмулировать отсутствие batch-пути и device-alias.
- Приватно: `void copy_per_op_async(std::span<const DmaCopy> ops, Stream stream)` — последовательные `cudaMemcpyAsync` (fallback).
- Тест-хуки (помечены `dead-wiring-ok: test-hook`): `is_batch_disabled()`, `force_batch_failure_for_test(bool)`, `force_device_alias_for_test(bool)`.

Поля: `bool batch_disabled_ = false; bool force_fail_ = false; bool force_alias_ = false;`.

Реализация — `dma.cpp`.

---

## src/cuda/error.h (80 строк)

Классификаторы кодов ошибок CUDA/NVML без исключений. Namespace `seppia::cuda`.

- `constexpr bool nvml_available_status(int nvml_status)` — `nvml_status == 0`.
- `enum class PinStatus : uint8_t { ok = 0, exhausted = 1, unavailable = 2, error = 3 }` — статус host-pin аллокации.
- `constexpr PinStatus classify_pin_status(int cuda_error_code, bool device_healthy = false)`:
  - `0` (cudaSuccess) → ok;
  - `2` (CUDA_ERROR_OUT_OF_MEMORY — подтверждено `static_assert` в `heap.cpp`) → exhausted (лимит pin-памяти исчерпан);
  - `304` (CUDA_ERROR_OPERATING_SYSTEM) → exhausted если устройство здорово, иначе error (ОС отказала в маппинге — обычно исчерпание lockable-лимита);
  - `35`, `100` (нет CUDA-устройства), `801` (CUDA_ERROR_NOT_SUPPORTED) → unavailable (операция не поддерживается на этой платформе/драйвере);
  - прочее → error.
- `enum class VmmErrorKind : uint8_t { ok = 0, exhausted = 1, unsupported = 2, error = 3 }`.
- `constexpr VmmErrorKind classify_vmm_error(int cu_result_code, bool device_healthy = false)`:
  - `0` → ok; `2` → exhausted; `304` → exhausted/error (по здоровью); `801` (CU_ERROR_NOT_SUPPORTED) → unsupported; прочее → error.
- `constexpr bool is_fatal_cuda_error_code(int cuda_error_code)` — список кодов, после которых контекст/устройство считаются безнадёжными (дальнейшие вызовы бессмысленны, нужен сброс процесса). Точно по коду: `3, 4, 35, 46, 100, 127, 201, 214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 802, 803, 805, 806, 807, 808, 809, 810, 999`. Известные интерпретации: `4` = invalid device pointer, `100` = no CUDA-capable device, `201` = invalid context, `700` = illegal address, `702` = launch out of resources, `999` = unknown error; остальные — «системные»/hardware-ошибки (ECC, отвал устройства, несовместимость драйвера). Точные имена enum-констант CUDA для редких кодов в документации не приводятся (нет офлайн-заголовка под рукой) — важен сам факт классификации «фатально / не фатально». Вызывается из `device.cpp`/`vmm.cpp`/`uploader.cpp` при обработке ошибок: фатальный код → устройство помечается мёртвым, дальнейшие аллокации отклоняются без обращений к драйверу.

---

## src/cuda/check.h (230 строк)

Центральная обработка ошибок CUDA + RAII-гарды устройства/потока. Namespace `seppia::cuda`.

### Статические утверждения соответствия кодов (строки 15–38)
`static_assert`-ы фиксируют бинарные значения `cudaError_t`, на которые опирается классификация в `error.h`: `cudaSuccess=0`, `cudaErrorMemoryAllocation=2`, `cudaErrorInitializationError=3`, `cudaErrorCudartUnloading=4`, `cudaErrorInsufficientDriver=35`, `cudaErrorDevicesUnavailable=46`, `cudaErrorNoDevice=100`, `cudaErrorDeviceUninitialized=201`, `cudaErrorECCUncorrectable=214`, `cudaErrorOperatingSystem=304`, `cudaErrorIllegalAddress=700`, `cudaErrorLaunchTimeout=702`, `cudaErrorContextIsDestroyed=709`, `cudaErrorAssert=710`, `cudaErrorHardwareStackError=714`, `cudaErrorIllegalInstruction=715`, `cudaErrorMisalignedAddress=716`, `cudaErrorInvalidAddressSpace=717`, `cudaErrorInvalidPc=718`, `cudaErrorLaunchFailure=719`, `cudaErrorNotSupported=801`, `cudaErrorSystemNotReady=802`, `cudaErrorSystemDriverMismatch=803`, `cudaErrorUnknown=999`. Если CUDA переопределит эти номера — сборка не пройдёт.

### Функции
- `constexpr bool is_fatal_error(cudaError_t)` — делегат `is_fatal_cuda_error_code` (см. `error.h`).
- `inline void clear_nonfatal_error() noexcept` — `cudaPeekAtLastError()`; если ошибка есть и она НЕ фатальна — `cudaGetLastError()` (сброс sticky-состояния). Фатальные не трогаем (их нельзя «проигнорировать»).
- `class Error : public seppia::DeviceError` — два конструктора: `(cudaError_t, message)` и `(cudaError_t, force_fatal, message)`; оба вычисляют `fatal = force_fatal || is_fatal_error(error)` и кладут `(code, fatal, message)` в базовый `DeviceError` (из `seppia/types.h`).
- `inline void check(cudaError_t error, const char* expr, const char* file, int line)` — при `error != cudaSuccess` бросает `Error` с сообщением `"<file>:<line>: <expr>: <cudaGetErrorName>: <cudaGetErrorString>"`.
- `inline void check_driver(int code, const char* error_name, const char* what, bool force_fatal = false)` — для Driver API (CUresult): `code == 0` → выход; иначе `DeviceError(code, fatal, "<what> failed: <error_name>")`.
- **`sync_download(Stream)` / `sync_setup(Stream)`** — обе: `check(cudaStreamSynchronize(stream), ...)`. Это ЛЕГАЛИЗОВАННЫЕ точки stream-sync (perf-lint). `sync_download` — после H2D/D2H-копий, которые нужно завершить; `sync_setup` — перед освобождением/переаллокацией памяти, занятой стримом (например `Arena::resize`).
- **`drain_teardown(Stream) noexcept`** — `(void)cudaStreamSynchronize(stream)`: без проверок, для деструкторов/teardown-путей (ошибки игнорируются сознательно).
- `bind_thread_device(int target_device)` — `target_device < 0` → no-op; иначе `check(cudaSetDevice(...))`.

### RAII-гарды
- **`class DeviceGuard`** (`[[nodiscard]]`, не полиморфен):
  -ctor: `target_device < 0` → ничего (guard «пустой», `active_device_ = -1`); иначе `cudaGetDevice(&prev_device_)`, запоминает `active_device_ = target_device`; если отличается — `cudaSetDevice(target_device)` + `switched_ = true`.
  -dtor: если `switched_` — `cudaSetDevice(prev_device_)`; при ошибке `clear_nonfatal_error()` (не бросаем из деструктора).
  - `int device() const` — целевое устройство. Копирование запрещено.
- **`class NothrowDeviceGuard`** (`[[nodiscard]]`): вариант без исключений: `ok()` показывает, удалось ли переключиться. ctor: `cudaGetDevice`/`cudaSetDevice` без проверок; при любом сбое `clear_nonfatal_error()` и `ok_ = false`. Деструктор — симметричный возврат с `clear_nonfatal_error()`.
- **`class StreamDrain`** (`[[nodiscard]]`): RAII-дренаж стрима при разрушении (teardown-путь):
  - поля `stream_`, `device_`, `armed_`; move-only (move-конструктор/присваивание обменивают поля через `std::exchange`; move-assign сначала дренирует себя);
  - `disarm()` — отменяет будущий дренаж;
  - `drain_now() noexcept`: если `armed_` — гасит флаг, поднимает `NothrowDeviceGuard(device_)` (при `device_ >= 0 && !guard.ok()` — выход), затем `drain_teardown(stream_)`;
  - деструктор вызывает `drain_now()`.
- `static_assert(!std::is_polymorphic_v<...>)` для всех трёх гардов (нулевой vtable, дёшево копировать ссылки).

### Диагностика живости устройства
- `inline bool is_device_healthy_after_os_error(int device) noexcept` — пошаговая проверка после `cudaErrorOperatingSystem`:
  1. `cudaPeekAtLastError()`: фатальная ошибка → false; `cudaErrorOperatingSystem` → сбросить через `cudaGetLastError()`;
  2. `NothrowDeviceGuard guard(device)`: если `device >= 0` и guard не ок → false;
  3. `cudaStreamQuery(nullptr)` (null-стрим = текущее устройство): `cudaSuccess`/`cudaErrorNotReady` → ок (второй сбрасывается через `cudaGetLastError()`); любая другая ошибка: фатальная → false; иначе `clear_nonfatal_error()` + false;
  4. определить целевое устройство (явное или `cudaGetDevice`); ошибка → false;
  5. `cudaDeviceGetAttribute(cudaDevAttrPciBusId)` — живое обращение к драйверу; ошибка → false; иначе true.
  Используется `uploader.cpp`/`heap.cpp` для решения «пробовать ли повторные операции после OS-ошибки».

### Макрос
`#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)` — канонический способ проверять любой `cudaError_t` в кодовой базе.

---

## src/cuda/stream.h (164 строки)

Владение CUDA-стримами и событиями + семантические обёртки синхронизации. Namespace `seppia::cuda`.

### `class OwnedStream`
Move-only владелец `cudaStream_t`:
- `static OwnedStream create(bool high_priority = false)`:
  - `high_priority`: `cudaDeviceGetStreamPriorityRange(&least, &greatest)` → `cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest)` (наивысший приоритет из диапазона устройства);
  - иначе `cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)` (без блокировки legacy-стрима — важно для конкурентности с runtime-стримами);
  - оба пути через `CUDA_CHECK`.
- `Stream get() const`, `explicit operator bool()`.
- `void reset() noexcept` — `cudaStreamDestroy` (результат не проверяется) + обнуление.
- Деструктор → `reset()`. Move-ctor/move-assign через `std::exchange`.

### `class Event`
Move-only владелец `cudaEvent_t`:
- `static Event create(unsigned int flags = cudaEventDisableTiming)` — `CUDA_CHECK(cudaEventCreateWithFlags)`. Дефолт: без timing-аппаратуры (дешевле).
- `void record(Stream)` — пустой event → `std::logic_error("cuda::Event::record: empty event")`; иначе `cudaEventRecord`.
- `void record_external(Stream)` — **capture-корректная запись**: `cudaStreamIsCapturing(stream, &status)`; если стрим в capture (`cudaStreamCaptureStatusActive`) → флаги `cudaEventRecordExternal` (позволяет записать event из захваченного графа), иначе `cudaEventRecordDefault`; затем `cudaEventRecordWithFlags`. Пустой event → logic_error.
- `bool is_ready() const` — `cudaEventQuery`: `cudaSuccess` → true; `cudaErrorNotReady` → сброс sticky-ошибки + false; прочее → `CUDA_CHECK` (бросит). Пустой event → logic_error.
- `void wait(Stream) const` — `cudaStreamWaitEvent(stream, event_, 0)`.
- `void sync() const` — `cudaEventSynchronize` с проверкой; `void sync_noexcept() const noexcept` — без проверки.
- `get()`, `operator bool`, `reset()` (уничтожение event), деструктор → reset.

### Семантические обёртки синхронизации Event (perf-lint точки)
- `sync_download(const Event&)` / `sync_stage(...)` / `sync_setup(...)` / `sync_diagnostic(...)` — все четыре = `ev.sync()` ( diagnostic помечен `dead-wiring-ok: test-hook`). Семантика: download — «копия на хост завершена», stage — «промежуточная стадия», setup — «перед освободлением ресурса», diagnostic — «для отладочных проверок». Разные имена = разные категории в perf-lint, реализация одна.
- `drain_teardown(const Event&) noexcept` — `ev.sync_noexcept()`.

### `class ActivityFence` (`[[nodiscard]]`)
RAII-«забор активности»: в деструкторе записывает external-event на стрим, чтобы последующий `sync` дождялся всей активности:
-ctor: принимает `Event& ev`, `bool& armed`, `Stream stream` (владеющие ссылки не хранит — обязан жить дольше).
-dtor: если `ev_ != nullptr && *ev_` (event ещё жив): `ev_->record_external(stream_)` и `*armed_ = true`; при любом исключении — `drain_teardown(stream_)` (garbage-collect: не даём стриму зависнуть с незаписанным event).
Некопируемый. Использование: функции, которые могут выйти по исключению после постановки работы на стрим, но до явного record event.

---

## src/cuda/graph.h (59 строк)

`class Graph` — обёртка над `cudaGraph_t` + `cudaGraphExec_t` с захватом, инстанциацией и replay. Namespace `seppia::cuda`.

### Публичный API
- `Graph() noexcept = default`; `~Graph() noexcept` (реализация в `graph.cpp`: уничтожает exec/graph, дренирует event).
- Move-only (`Graph(Graph&&)`, `Graph& operator=(Graph&&)`; копирование deleted).
- `void capture(Stream stream, const std::function<void()>& body)` — начинает `cudaStreamBeginCapture` на `stream`, выполняет `body()` (постановка ядер/копий), `cudaStreamEndCapture` → `graph_`; затем автоматом инстанцирует (см. graph.cpp).
- `void instantiate(Stream upload_stream = nullptr)` — `cudaGraphInstantiateWithFlags`; при отсутствии флага `cudaGraphInstantiateFlagUseNodePriority` — fallback на обычный инстанциация (детект поддержки в cpp).
- `void launch(Stream stream) const` — `cudaGraphLaunch(exec_, stream)` + `arm_done_event` (см. ниже).
- `void release()` / `void reset() noexcept` / `void destroy_handles()` — освобождение exec/graph (release — с дренажом; reset — noexcept-вариант; destroy_handles — только дескрипторы).
- `bool is_ready() const noexcept` — `exec_ != nullptr`.
- `bool has_replayed() const noexcept` — `exec_ && has_replayed_` (участие в replay для perf-телеметрии).

### Conditional-capture (CUDART ≥ 12080)
```cpp
#if CUDART_VERSION >= 12080
    using ConditionalHandle = cudaGraphConditionalHandle;
    static Graph capture_switch(Stream capture_stream, Stream upload_stream, int branch_count,
                                const std::function<void(Stream, ConditionalHandle)>& head,
                                const std::function<void(Stream, int)>& branch);
#endif
```
Статический фабричный метод: захватывает граф с **conditional nodes** (switch/IF): `head` строит «голову» графа и создаёт conditional handle (через `cudaGraphCreateConditionalHandle`/`cudaGraphSetConditional`), `branch` вызывается для каждой из `branch_count` ветвей (индекс 0..branch_count-1) — каждая ветвь добавляет свои узлы. Это позволяет держать несколько режимовdecode (dense/MoE/spec) в одном графе и переключаться на устройстве без ре-захвата. Возврат: готовый `Graph` или бросает исключение.

### Приватное
- `static Graph create(Stream stream)` — пустой граф-контейнер (инициализация `cudaGraphCreate`).
- `void arm_done_event(Stream stream) const` — после `cudaGraphLaunch`: если `last_stream_id_ != stream` (другой стрим) или event не взведён — сбрасывает/перезаписывает `done_event_` (`cudaEventRecord` на `stream`), обновляя `last_stream_id_`, `event_armed_`, `has_replayed_ = true`. Поля `mutable` (launch константен).
- Поля: `cudaGraph_t graph_`, `cudaGraphExec_t exec_`, `int device_ = -1`, `mutable Event done_event_`, `mutable unsigned long long last_stream_id_ = 0`, `mutable bool event_armed_ = false`, `mutable bool has_replayed_ = false`, `std::shared_ptr<admission::Ledger::State> ledger_` (удержание ledger-state: graph может жить дольше владельца).

### Свободные функции
- `void trim_device_mem_pools(Stream stream) noexcept` — `cudaMemPoolTrim` пулов (освобождение кэшированных блоков обратно драйверу).
- `void release_graphs_and_trim(Stream stream, const std::function<void()>& destroy_handles) noexcept` — сначала вызывает `destroy_handles()` (уничтожение графов владельца), затем тримит пулы.

---

## src/cuda/vmm.h (56 строк)

VMM-слой (virtual memory management API CUDA: `cuMemCreate`/`cuMemMap`) поверх `Heap`. Namespace `seppia::cuda`.

### `class VmmReservoir`
Поток-буфер VMM-чанков (переиспользование карт без пересоздания):
- `explicit VmmReservoir(std::size_t max_bytes = 0) noexcept` — `max_bytes_` — потолок кэша (0 = без ограничений); деструктор → `clear()`.
- Move-запрещён (копирование и присваивание deleted); внутри — `mutable std::mutex mu_`.
- `void deposit(std::vector<VmmChunk> chunks) noexcept` — кладёт чанки в `pool_` (под mutex; учитывает `cached_bytes_`; при превышении `max_bytes_` лишние освобождаются).
- `std::vector<VmmChunk> acquire(int device, std::size_t target_bytes, std::size_t granularity_bytes)` — выдаёт чанки под `target_bytes` для устройства `device` с выравниванием по `granularity_bytes` (берёт подходящие из пула; недостающее количество создаётся через Heap-путь).
- `std::vector<VmmChunk> take_all()` — забирает всё содержимое пула.
- `std::size_t trim(std::size_t target_bytes = 0) noexcept` — урезает пул до `target_bytes` (или 0); возвращает освобождённые байты.
- `void clear() noexcept` — полный сброс (освобождение всех чанков).
- Геттеры: `cached_bytes()`, `chunk_count()`, `max_bytes()`.
- Приватно: `void trim_locked(std::size_t target_bytes) noexcept` (вызывается под mutex).
- `using KvReservoir = VmmReservoir;` — псевдоним для KV-кэша (тот же механизм).

### Свободные функции
- `void transfer_vmm(std::span<Heap* const> heaps, std::span<const VmmTarget> targets, std::vector<VmmChunk>& pool)` — перераспределение VMM-чанков между кучами (переезд KV между устройствами/планами) с откатом при неудаче (rollback: неудачная часть возвращает чанки в pool).
- `void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir = nullptr, std::size_t chunk_bytes = 0)` — эластичный рост кучи до `target_bytes` чанками по `chunk_bytes` (из reservoir, если задан). Помечен `dead-wiring-ok: test-hook`.
- `std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream, VmmReservoir* reservoir = nullptr)` — эластичное ужатие до `target_bytes`; дренирует `drain_stream` перед освобождением; возвращает ужатые байты. `dead-wiring-ok: test-hook`.
- `std::size_t grow_vmm_plane(Heap& heap, std::size_t total_bytes, std::size_t floor_bytes, bool is_elastic, std::size_t elastic_chunk_bytes = 0)` — рост «плоскости» (plane) кучи: гарантированный пол `floor_bytes` + эластичная часть (если `is_elastic` —chunkами `elastic_chunk_bytes`); возвращает фактический размер.

`VmmChunk`/`VmmTarget` определены в `mem/vmm_layout.h` и `cuda/heap.h` (см. ниже).

---

## src/cuda/buffer.h (176 строк)

Базовые буферы: device-память, pinned-host, mapped-host, sliced-pinned. Namespace `seppia::cuda`.

### `bool has_driver() noexcept`
Есть ли загруженный драйвер (кэш результата; `false` → все буферные операции должны отключаться). Реализация в `buffer.cpp`.

### `class DeviceBuffer`
Move-only владение `cudaMalloc`-буфером с admission-учётом:
- Поля: `void* data_`, `std::size_t bytes_`, `int device_`, `admission::Ledger::Grant grant_` (резерв в глобальном ledger VRAM — освобождается при reset/деструкторе).
- `explicit DeviceBuffer(std::size_t bytes)` — `cudaMalloc` + reserve в ledger (бросает при OOM/отказе admission).
- `void zero_async(Stream stream)` — `cudaMemsetAsync(data_, 0, bytes_, stream)`.
- `void copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream, std::size_t offset_bytes = 0)` — `cudaMemcpyAsync` H2D; previamente `require_range(offset_bytes, count_bytes, op)` — проверяет `offset+count <= bytes_` (иначе `std::out_of_range`/invalid_argument).
- `data()`, `bytes()`, `operator bool`, `reset()` (cudaFree + release grant).
- Приватно: `void require_range(std::size_t offset_bytes, std::size_t count_bytes, const char* op) const`.

### `class PinnedHost`
Pageable-или-pinned хост-буфер с ленивой регистрацией страниц:
- Поля: `std::byte* data_` (хост-указатель), `std::byte* pinned_base_` (начало зарегистрированной области, nullptr = не pinned), `void* device_ptr_` (UVA-совместимый device-alias), `bytes_`, `mapped_bytes_` (сколько байт реально зарезервировано/отображено), `pinned_bytes_`, `int device_`, два grant'а: `backing_` (хост-RAM) и `pin_` (pin-квота).
- `explicit PinnedHost(std::size_t bytes, std::size_t headroom_bytes = 0)` — выделяет хост-память (через `os::alloc_host`/`VirtualAlloc`), резервирует backing в ledger; pin НЕ делается (лениво).
- `static PinnedHost unpinned(std::size_t bytes)` — фабричный «только хост-память без pin» (для временных буферов).
- `static std::size_t total_pinned_bytes() noexcept` — глобальный счётчик всех зарегастренных байт (для диагностики/лимитов).
- `bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0, const char* perf_key = "host_pin_pageable", std::string* error_out = nullptr)` — регистрирует диапазон `[offset, offset+bytes)` через `cudaHostRegister` (или `cudaHostAlloc`-путь), ведёт accounting pin-квоты; при исчерпании квоты — `false` + текст в `error_out` + perf-заметка `perf_key`.
- `void unpin()` — снимает регистрацию (cudaHostUnregister) + освобождает pin-квоту.
- `data()`, `bytes()`, `is_pinned()` (`pinned_base_ != nullptr`), `operator bool`.
- `void* device_ptr() const noexcept` — UVA device-alias (бросает/возвращает nullptr если не pinned? — noexcept-версия возвращает закешированный `device_ptr_`); `void* device_ptr(std::string* error_out) const` — версия с диагностикой (ленивая `cudaHostGetDevicePointer`).
- `reset()` — unpin + освобождение хост-памяти + grant'ы.
- Приватный ctor `(bytes, mapped_bytes, backing)` и `try_pin` — friend; `register_pages(base, span, pin)` / `unregister_pages()` / `clear_views()`.

### `class MappedHost`
Полностью отображённый (mapped) хост-буфер: `cudaHostAlloc(cudaHostAllocMapped)` — доступен и хосту, и устройству без cudaMemcpy:
- Поля: `void* data_` (host-вид), `void* device_ptr_` (device-вид), `bytes_`, `device_`, `grant_`.
- `explicit MappedHost(bytes, headroom_bytes = 0)`, деструктор освобождает (`cudaFreeHost`), move-only.
- `data()`, `device_ptr()`, `bytes()`, `operator bool`, `reset()`.

### `namespace detail`
- `using parse::format_mib;`
- `constexpr bool fits_pin_quota(std::size_t bytes, std::size_t pinned_bytes, std::size_t limit_bytes, std::size_t page_bytes) noexcept`:
  `span = vram::align_pin_bytes(bytes, page_bytes)` (выравнивание вверх до страниц pin); `span.has_value() && *span <= limit_bytes && pinned_bytes <= limit_bytes - *span` — влезает ли аллокация в pin-квоту с учётом уже занятаго.

### `class SlicedPinnedHost`
Несколько независимых `PinnedHost`-слайсов под один большой буфер (обход лимитов pin на один вызов / фрагментации):
- `static constexpr std::size_t k_max_slices = 16`;
- `static constexpr std::size_t k_default_slice_bytes = 2u << 30` (2 GiB на слайс);
- move-only (defaulted move);
- `slice_count()`, `total_bytes()`, `slice_bytes()`, `empty()`, `operator bool`;
- `const PinnedHost& slice(std::size_t idx) const` / `PinnedHost& slice(std::size_t idx)` — `.at(idx)` (проверка границ);
- `std::byte* slice_data(idx)`, `void* slice_device_ptr(idx)`;
- `reset()` — очищает вектор слайсов + счётчики;
- friend `try_pin_sliced`.
- Поля: `std::vector<PinnedHost> slices_; std::size_t total_bytes_ = 0; std::size_t slice_bytes_ = 0;`.

### Фабрики (optional-семантика, без исключений)
- `std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes = 0, std::string* error_out = nullptr, const char* perf_key = "host_pin_pageable")` — пытается создать+pinned `PinnedHost`; при неудаче — nullopt + текст в `error_out` + perf-заметка.
- `std::optional<SlicedPinnedHost> try_pin_sliced(std::size_t total_bytes, std::size_t slice_bytes = k_default_slice_bytes, std::size_t headroom_bytes = 0, std::string* error_out = nullptr, const char* perf_key = ...)` — нарезает на слайсы ≤ `k_max_slices`; если нужно больше 16 слайсов — ошибка.
- `std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes = 0)` — mapped-аллокация или nullopt.

Все три — единственные легальные способы получить host-память в горячих путях (perf-lint `unbounded-pin`: любая `cudaHostAlloc`/`cudaMallocHost`/`cudaHostRegister` вне этих фабрик без проверки бюджета запрещена).

---

## src/cuda/heap.h (173 строки)

VMM-куча (heap) поверх CUDA virtual memory management. Namespace `seppia::cuda`.

### `struct VmmChunk`
Один физический чанк VMM (`cuMemCreate`-дескриптор):
- Поля: `unsigned long long handle` (дескриптор cuMem), `std::size_t bytes`, `int device`, приватно `std::uintptr_t address_` (карта-адрес, 0 = не отображён), `admission::Ledger::Grant grant_` (резерв в ledger).
- `VmmChunk(std::size_t size, int device)` — создание чанка (cuMemCreate + ledger reserve; бросает при ошибке).
- Move-only (копирование deleted); move-ctor переносит handle/bytes/device/address_/grant_ через `std::exchange`; move-assign — реализация в cpp (освобождает старые ресурсы).
- `void reset() noexcept` — полный сброс: unmap + release дескриптора + grant.
- `explicit operator bool()` — `handle != 0`.
- Приватные методы (friend `class Heap`): `void map_only(std::uintptr_t address)` (только установить адрес без cuMemMap), `void unmap()` (cuMemUnmap), `void drop()` (освободить дескриптор), `void release()` (unmap + drop).

### Константы WDDM-клиппинга
- `inline constexpr std::size_t k_wddm_max_grow_chunk_bytes = 2u << 20` (2 MiB) — потолок роста чанка на WDDM-хостах для **эластичных** растущих регионов;
- `inline constexpr std::size_t k_wddm_static_grow_chunk_bytes = 32u << 20` (32 MiB) — для **статических** (неэластичных) регионов.
Смысл: на Windows WDDM большие `cuMemMap`-операции дороги/ограничены, поэтому шаг роста дробится.

### `constexpr std::size_t choose_vmm_grow_step_bytes(remain_bytes, chunk_bytes, granularity_bytes, is_wddm, is_elastic = true)`
Выбор размера одного шага роста:
1. `granularity_bytes == 0 || remain_bytes == 0` → 0;
2. `step = granularity_bytes` (базовый минимум);
3. если `chunk_bytes > 0`: `capped = min(chunk_bytes, remain_bytes)`; `rem = capped % granularity`; если `rem == 0` → `step = capped`; иначе если переполнение при сложении → `step = remain_bytes`; иначе `step = capped + (granularity - rem)` (выравнивание вверх до granularity);
4. если `is_wddm`: `raw_cap = is_elastic ? 2 MiB : 32 MiB`; `wddm_cap = raw_cap >= granularity ? (raw_cap / granularity) * granularity : granularity`; `step = min(step, wddm_cap)`.
Возврат: `step`.

### `namespace detail`
- `bool is_wddm_device(int device) noexcept` — WDDM ли устройство (реализация: `os::is_wddm_host()` + атрибут integrated);
- `void sync_wddm_device(int device)` —drain-синхронизация WDDM-устройства перед освободлением VMM-ресурсов;
- `uint64_t wddm_sync_count() noexcept` — счётчик выполненных WDDM-sync (тест-хук).

### Свободные функции
- `std::size_t choose_default_reserve_bytes(std::size_t total_vram_bytes, std::size_t min_bytes = 0) noexcept` — сколько зарезервировать по умолчанию при старте (эвристика от общего VRAM, не ниже `min_bytes`).
- `std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes, std::size_t granularity_bytes) noexcept` — следующий размер попытки резерва при частичном отказе (экспоненциальный рост с клампом по granularity).
- `std::size_t vmm_granularity_bytes(int device = -1)` — гранулярность VMM устройства (0 = не поддерживается).
- `inline bool vmm_supported(int device = -1)` — `vmm_granularity_bytes(device) != 0`.

### `class Heap`
Основной контейнер VMM-памяти: набор чанков + bump-аллокатор внутри + fallback-режим на обычных `cudaMalloc`.

Публичное:
- `Heap() noexcept = default`; `~Heap() noexcept`; move-only.
- `static Heap make_fallback() noexcept` — куча в принудительном fallback-режиме (приватный ctor `Heap(bool force_fallback)`).
- `void reserve(std::size_t bytes)` — резервирование (cuMemAddressReserve + создание чанков под `bytes`).
- `void grow(std::size_t target_bytes, std::size_t chunk_bytes = 0, bool is_elastic = true)` — рост до `target_bytes` чанками (шаг из `choose_vmm_grow_step_bytes`); `is_elastic` влияет на WDDM-клип.
- `void shrink(std::size_t target_bytes)` — ужатие (unmap хвостовых чанков).
- `void trim()` — отдача драйверу неиспользуемых карт.
- `void release() noexcept` — полный выпуск (unmap всех + cuMemFree + cudaFree fallback-слабов).
- `std::vector<VmmChunk> detach_tail_chunks(std::size_t min_keep_bytes, std::size_t max_detach_bytes)` — отсоединить хвостовые чанки (не больше `max_detach_bytes`, оставляя ≥ `min_keep_bytes`) для передачи в reservoir/другую кучу.
- `void attach_tail_chunks(std::vector<VmmChunk>& chunks, bool sync_wddm = true)` / rvalue-перегрузка — подключить чанки к хвосту (при `sync_wddm` — WDDM-синхронизация перед маппингом).
- `void* alloc(std::size_t bytes, std::size_t align_bytes = 256)` — bump-аллокация внутри карты (быстрый путь); бросает при исчерпании.
- `void* reserve_slice(std::size_t bytes, std::size_t align_bytes = 256)` — аллокация среза (для VMM-плоскостей; см. cpp).
- Геттеры: `base()`, `reserved_bytes()`, `mapped_bytes()`, `used_bytes()`, `granularity_bytes()`, `device()`, `is_fallback()`, `chunk_sizes()` (span размеров чанков).
- Парковка (WDDM/RAM-swap): `bool can_park_to_host() const noexcept` — можно ли паркровать (Linux без WSL, см. `os::supports_vmm_ram_parking`); `bool park_to_host(Stream stream, std::size_t ram_floor_bytes)` — скопировать содержимое в pinned-RAM (`parked_host_`) и освободить VRAM; `bool restore_from_host(Stream stream)` — обратная загрузка; `std::size_t parked_bytes()`, `bool is_parked()`.

Приватное:
- `struct Slab { DeviceBuffer storage; std::size_t used_bytes = 0; }` — fallback-слабы (обычные cudaMalloc-блоки, когда VMM недоступен).
- `void enter_fallback()` — переход в fallback-режим (освободить VMM, создавать слабы); фиксирует `fallback_noted_` для perf-заметки.
- `void ensure_reserved(std::size_t min_bytes)` — гарантировать резерв ≥ min_bytes (дозаказ чанков).
- `void* fallback_slab_alloc(std::size_t bytes, std::size_t align_bytes)` — bump внутри fallback-слаба.
- `void* bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op)` — общий bump-путь (commit = нужно ли гарантировать карту); `op` — имя операции для ошибок.
- `void unmap_from(std::size_t keep_chunks, bool sync_device = true)` — отmapить чанки начиная с индекса `keep_chunks`.
- Поля: `std::uintptr_t base_`, `reserved_bytes_`, `mapped_bytes_`, `used_bytes_`, `granularity_bytes_`, `int device_ = 0`, `bool is_fallback_`, `bool force_fallback_`, `bool fallback_noted_`, `std::shared_ptr<admission::Ledger::State> ledger_`, `std::vector<VmmChunk> handles_`, `std::vector<std::size_t> chunk_bytes_`, `std::vector<Slab> slabs_`, `DeviceBuffer contiguous_` (fallback-непрерывный буфер), `PinnedHost parked_host_`, `std::size_t parked_bytes_`, `std::vector<std::size_t> parked_chunk_bytes_`, `bool is_parked_`.

---

## src/cuda/nvml.h (165 строк)

Клиент NVML без линковки: таблица функций `NvmlOps` заполняется через dlsym/GetProcAddress. Namespace `seppia::cuda`.

### Типы и константы
- `using NvmlDevice = void*`; `using NvmlReturn = int`.
- Коды возврата (inline constexpr): `k_nvml_success = 0`, `k_nvml_err_uninitialized = 1`, `k_nvml_err_invalid_argument = 2`, `k_nvml_err_not_supported = 3`, `k_nvml_err_no_permission = 4`, `k_nvml_err_not_found = 6`, `k_nvml_err_insufficient_size = 7`, `k_nvml_err_driver_not_loaded = 9`, `k_nvml_err_gpu_is_lost = 15`, `k_nvml_err_reset_required = 16`, `k_nvml_err_unknown = 999`.
- `k_nvml_temperature_gpu = 0` (sensor id), `k_nvml_ecc_corrected = 0` / `k_nvml_ecc_uncorrected = 1`, `k_nvml_volatile_ecc = 0`.
- `constexpr bool is_nvml_tdr_fault(NvmlReturn status)` — `status == 15 (GPU_IS_LOST) || status == 16 (RESET_REQUIRED)` — TDR/отвал GPU.

### ABI-структуры (с static_assert на размеры)
- `struct NvmlMemory { u64 total, free, used; }` — `sizeof == 24`.
- `struct NvmlProcessInfo { u32 pid; u64 used_gpu_memory; u32 gpu_instance_id; u32 compute_instance_id; }` — `sizeof == 24` (поле `gpu_instance_id`/`compute_instance_id` — `[[maybe_unused]]`, помечены `dead-wiring-ok: nvml-abi-layout`: нужны только для точности ABI).
- `struct NvmlUtilization { u32 gpu, memory; }` — `sizeof == 8`.

### `struct NvmlOps` — vtable из 14 функциональных указателей
`init()`, `device_count(u32*)`, `device_by_index(u32, NvmlDevice*)`, `device_by_uuid(const char*, NvmlDevice*)`, `device_by_pci(const char*, NvmlDevice*)`, `memory_info(NvmlDevice, NvmlMemory*)`, `compute_running_processes(NvmlDevice, u32*, NvmlProcessInfo*)`, `graphics_running_processes(...)`, `utilization_rates(NvmlDevice, NvmlUtilization*)`, `power_usage(NvmlDevice, u32*)` (милливатты), `power_limit(NvmlDevice, u32*)`, `temperature(NvmlDevice, u32 sensor, u32*)`, `total_ecc_errors(NvmlDevice, u32 error_type, u32 counter_type, u64*)`, `clocks_throttle_reasons(NvmlDevice, u64* mask)`. `static_assert(is_trivially_copyable_v<NvmlOps>)`.

### `class NvmlClient`
Некопируемый, неmovable (все операции запрещены deleted — синглтон-семантика через `nvml_client()`):
- `explicit NvmlClient(NvmlOps ops, bool notify_telemetry = false) noexcept` — копирует таблицу функций.
- `static NvmlOps load_system_ops() noexcept` — загрузка символов из системной NVML-библиотеки (`os::load_nvml_library` + `library_symbol`); при отсутствии библиотеки — все указатели null.
- Состояние fault-latch: `mutable std::atomic<bool> faulted_`, `mutable std::atomic<NvmlReturn> fault_status_`, `mutable std::atomic<bool> unavailable_noted_`.
- `bool is_ready() const` — `init_ok_ && !is_faulted()`; `bool is_faulted()` — acquire-load `faulted_`; `NvmlReturn last_fault_status()` (test-hook).
- Capability-флаги (все: `is_ready() && ops_.<fn> != nullptr`): `has_device_by_pci`, `has_device_by_index`, `has_device_by_uuid`, `has_device_count`, `has_memory_info`, `has_compute_running_processes`, `has_graphics_running_processes`, `has_utilization_rates`, `has_power_usage`, `has_power_limit`, `has_temperature`, `has_total_ecc_errors`, `has_clocks_throttle_reasons`.
- Методы (все `noexcept`, возвращают NvmlReturn): `device_count`, `device_by_index`, `device_by_uuid`, `device_by_pci`, `lookup_device(pci_bus_id, uuid, index, allow_index_fallback = true)` (приоритет: PCI BDF → UUID → index; index только если `nvml_index_fallback_safe`), `memory_info`, `compute_running_processes`, `graphics_running_processes`, `process_usage_bytes(dev, pid, min_owned_bytes = 0) -> std::optional<std::size_t>` (сумма `used_gpu_memory` всех процессов с данным pid; `min_owned_bytes` — порог «нашего» процесса), `note_unavailable(status)` (отметить недоступность + perf-заметка), `utilization_rates`, `power_usage`, `power_limit`, `temperature`, `total_ecc_errors`, `clocks_throttle_reasons`.
- Приватно: `template <class Fn, class... Args> NvmlReturn guard_call(Fn, Args...) const noexcept` — обёртка вызова: при `EXCEPTION_ACCESS_VIOLATION` (через SEH-гард `os::invoke_seh_guarded` на Windows) или TDR-статусе — `trip_fault_latch`; `void trip_fault_latch(NvmlReturn status, bool seh_fault) const noexcept` — ставит `faulted_ = true` (release), сохраняет статус; после срабатывания все последующие вызовы отклоняются.

### `constexpr bool nvml_index_fallback_safe(bool has_cuda_visible_devices, bool pci_bus_id_order, unsigned nvml_device_count, unsigned index)`
Правила безопасности fallback-а по индексу:
1. задан `CUDA_VISIBLE_DEVICES` → false (порядок NVML не соответствует видимым устройствам);
2. NVML-устройство одно → только `index == 0`;
3. иначе — только если порядок BDF совпадает (`pci_bus_id_order`) и `index < nvml_device_count`.

### `const NvmlClient& nvml_client() noexcept`
Глобальный синглтон-клиент (ленивая инициализация: load_system_ops + init). Используется `probe.cpp`, телеметрией и `device.cpp`.

---

## src/cuda/doorbell.h (289 строк)

«Дверной звонок» GPU→CPU: mapped-host буфер `Bell`, который ядро/стрим «звонит», а отдельный **сервер-поток** на хосте обрабатывает звонок. Namespace `seppia::cuda`. Шаблон по типу звонка `Bell` (trivially copyable — leжат в mapped-памяти).

### `template <class Bell> class [[nodiscard]] DoorbellScope`
RAII-окно работы с doorbell'ом:
- move-only (move-ctor/assign через `std::exchange(owner_, nullptr)`; assign сначала `abort()`);
- `void commit(const Event& completion_ev)`: забирает `owner` (exchange → nullptr); если nullptr — no-op; иначе под `DeviceGuard(owner->device())` вызывает `sync_download(completion_ev)` (ждём completition-событие); при исключении — `owner->abort_and_wait_idle()` + rethrow; успех → `owner->close_clean_and_check()` (закрыть окно + проверить здоровье сервера);
- `void commit_stream(Stream stream)` — аналог, но `sync_setup(stream)`;
- `void abort() noexcept` — если owner есть: `owner->abort_and_wait_idle()`;
- `explicit operator bool()` — `owner_ != nullptr`;
- приватный ctor `DoorbellScope(Doorbell<Bell>*)` — friend `Doorbell<Bell>`.

### `template <class Bell> class Doorbell`
- `static_assert(std::is_trivially_copyable_v<Bell>)`.
- **ctor** `(int device_id, std::function<void(const Bell&)> on_ring)`:
  1. `SEPPIA_CHECK(on_ring)` — колбэк обязателен;
  2. `DeviceGuard guard(device_id_)`;
  3. `try_map(sizeof(Bell), os::host_pin_headroom_bytes())` — mapped-host буфер (виден и хосту, и устройству); при неудаче — `throw admission::Exhausted(Resource{pin}, "cuda::Doorbell")`;
  4. `memset(bell_mapped_.data(), 0, sizeof(Bell))`;
  5. запуск `server_thread_ = std::thread([this]{ server_loop(); })` (при исключении — reset буфера + rethrow).
- `~Doorbell() noexcept` → `stop()`. Копирование запрещено.
- **`[[nodiscard]] DoorbellScope<Bell> open_window()`**:
  1. `check_healthy()` — rethrow сохранённой ошибки сервер-потока;
  2. `SEPPIA_CHECK(atomic_ref<uint32_t>(host_ptr()->abort).load(acquire) == 0, "cuda::Doorbell::open_window: doorbell aborted; call recover() first")`;
  3. под `server_mu_`: `window_active_.store(true, release)`;
  4. `server_cv_.notify_one()` (пробуждение server_loop);
  5. возврат `DoorbellScope(this)`.
- **`void abort() noexcept`**: если буфер жив — `atomic_ref<uint32_t>(host_ptr()->abort).store(1, release)`; затем `std::atomic_thread_fence(seq_cst)` — **system-wide fence**, чтобы запись в mapped-память была видна устройству/потоку до засыпания сервера; затем `window_active_.store(false, release)`.
- `void wait_idle() noexcept` — под lock ждём `server_idle_cv_`, пока `!server_in_window_`.
- `void abort_and_wait_idle() noexcept` — abort + wait_idle.
- **`void recover(Stream compute_stream)`** — восстановление после abort:
  1. `abort()`;
  2. `NothrowDeviceGuard` + `drain_teardown(compute_stream)` (если устройство доступно);
  3. `wait_idle()`;
  4. под `err_mu_`: `server_err_ = nullptr`;
  5. сброс звонка: `ring_ticket = 0` (relaxed), `meta = 0`, `done_ticket = 0` (relaxed), `abort = 0` (release) + `atomic_thread_fence(seq_cst)`; `last_served_ticket_ = 0` (release);
  6. диагностика CUDA: `cudaPeekAtLastError()` — фатальная ошибка → `CUDA_CHECK(sticky)` (бросит); иначе `clear_nonfatal_error()`; `cudaStreamQuery(compute_stream)` — ошибка не Success/NotReady: фатальная → бросок, иначе clear.
- `void check_healthy() const` — под `err_mu_`: если `server_err_` — `std::rethrow_exception`.
- `void record_error(std::exception_ptr) noexcept` — под `err_mu_`: сохраняет первую ошибку.
- **`void stop() noexcept`**: `abort()`; `stop_server_ = true` (release); пустой lock `server_mu_` (гарантия, что сервер не в середине wait); `server_cv_.notify_all()`; `join()`; `NothrowDeviceGuard` + `bell_mapped_.reset()`.
- `Bell* host_ptr()` / `const Bell* host_ptr() const` — хост-вид буфера; `Bell* device_ptr() const` — device-вид (mapped); `int device() const`; `bool is_window_active() const` (test-hook).

#### Приватное
- `friend class DoorbellScope<Bell>`;
- `void close_clean_and_check()`: `window_active_ = false` (release); `wait_idle()`; `check_healthy()`;
- **`void server_loop() noexcept`** — главный цикл сервер-потока:
  ```
  Bell* bell = host_ptr();
  atomic_ref ring_ticket(bell->ring_ticket), done_ticket(bell->done_ticket), abort_flag(bell->abort);
  while (true):
    { unique_lock(server_mu_);
      server_in_window_ = false; server_idle_cv_.notify_all();
      server_cv_.wait(lk, []{ return stop_server_ || window_active_; });   // acquire-предикаты
      if (stop_server_) break;
      server_in_window_ = true; }
    while (window_active_ && !stop_server_):
      if (abort_flag.load(acquire) != 0) { cpu_relax(); continue; }        // abort — ждём recover/stop
      ticket = ring_ticket.load(acquire);
      prev = last_served_ticket_.load(relaxed);
      if (ticket == 0 || ticket == prev) { cpu_relax(); continue; }        // spin без нового звонка
      try:
        on_ring_(*bell);                                                     // пользовательский колбэк
        last_served_ticket_ = ticket (relaxed);
        done_ticket.store(ticket, release);                                   // ответ устройству
      catch (...):
        record_error(current_exception());
        abort_flag.store(1, release); atomic_thread_fence(seq_cst);
        window_active_ = false (release); break;
  ```
  Спин-ожидание (`cpu_relax`) вместо condvar — латентность звонка критична (doorbell должен обрабатываться за микросекунды).
- Поля: `int device_id_ = -1`; `std::function<void(const Bell&)> on_ring_`; `MappedHost bell_mapped_`; `std::mutex server_mu_`; `std::condition_variable server_cv_`, `server_idle_cv_`; `bool server_in_window_`; `std::atomic<bool> window_active_{false}`, `stop_server_{false}`; `std::atomic<uint32_t> last_served_ticket_{0}`; `mutable std::mutex err_mu_`; `std::exception_ptr server_err_`; `std::thread server_thread_`.

Протокол звонка (со стороны устройства): ядро пишет payload, затем `st.release.sys` в `ring_ticket++`; сервер видит изменение, вызывает `on_ring_(bell)`, затем пишет `done_ticket` — устройство может ждать его через `ld.acquire.sys` в цикле. Поля `Bell` (`ring_ticket`, `done_ticket`, `abort`, `meta`) определяет пользователь (см. использование в `src/models/.../spec` и `src/engine`).

---

## src/cuda/l2_window.h (319 строк)

L2-кэш: persist-окна и partition-менеджмент. Namespace `seppia::cuda` + `seppia::l2`.

### Компиляционный флаг
`SEPPIA_L2_HINTS`: если не задан пользователем — включается автоматически только при `__CUDACC_VER_MAJOR__ >= 13 && minor >= 4` (комментарий: «13.1 left cache_hint operands uninitialized on some fills» — баг ptxas 13.1, поэтому минимум 13.4).

### `namespace detail`
- `struct L2PersistDeviceState { int refcount = 0; std::size_t active_bytes = 0; }`;
- `struct L2PersistTable { static constexpr int k_max_devices = 32; std::mutex mu; std::array<L2PersistDeviceState, 32> devs{}; }`;
- `inline L2PersistTable& l2_persist_registry() noexcept` — function-local static (синглтон реестра partitions);
- `inline bool is_stream_capturing(Stream) noexcept` — `cudaStreamIsCapturing`; nullptr → false; ошибка → сброс sticky + false.

### `struct L2WindowSpec`
Параметры access-policy-окна: `void* base_ptr`, `std::size_t num_bytes`, `float hit_ratio = 0.0f`, `cudaAccessProperty hit_prop = cudaAccessPropertyPersisting`, `cudaAccessProperty miss_prop = cudaAccessPropertyStreaming`.

### Функции применения окна
- `inline bool apply_l2_access_window(Stream stream, const L2WindowSpec& spec) noexcept`:
  1. `stream == nullptr || is_stream_capturing(stream)` → false (во время graph-capture менять атрибуты нельзя);
  2. заполняет `cudaStreamAttrValue`: `base_ptr` (null если `num_bytes == 0`), `num_bytes` (0 если base null), `hit_ratio = clamp(spec.hit_ratio, 0, 1)` (0 если окно пустое), hit/miss props;
  3. `cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr)`; ошибка → сброс sticky + false; успех → true.
- `inline bool clear_l2_access_window(Stream)` — `apply_l2_access_window(stream, L2WindowSpec{})` (пустое окно = сброс).

### `class L2PersistPartition`
Refcount-менеджер лимита persisting-L2 на устройство:
- `explicit L2PersistPartition(std::size_t bytes, int device = -1)`:
  - `bytes == 0` → no-op (активность не включается);
  - `device < 0` → `cudaGetDevice`; проверка `0 <= dev < 32`;
  - под `reg.mu`: если `refcount == 0` — `DeviceGuard` + `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes)` + `active_bytes = bytes`; затем `++refcount`; `device_`, `bytes_ = st.active_bytes`, `active_ = true`.
  - **Важно**: при первом владельце лимит выставляется; последующие владельцы видят уже установленный `active_bytes` (первый выигрывает).
- `~L2PersistPartition()` → `reset()`. Move-only (move ctor/assign через exchange; assign сначала reset).
- `void reset() noexcept`: если не активен — выход; обнуляет поля; под mutex: `--refcount`; если стал 0 — `NothrowDeviceGuard` + `cudaDeviceSetLimit(..., 0)` + `active_bytes = 0`.
- `bool active()`, `std::size_t bytes()`, `int device()`.
- `[[nodiscard]] static int refcount(int device) noexcept` — счётчик device-а (для тестов/диагностики).
- Поля: `int device_ = -1; std::size_t bytes_ = 0; bool active_ = false;`.

### `class L2PersistSuspendGuard`
RAII-временная приостановка persist-окон на стримах (например, на время «грязной» фазы):
- ctor `(Stream primary, Stream aux = nullptr)`: `suspend_stream(primary)`; если `aux` отличается — `suspend_stream(aux)`;
- `suspend_stream(stream)`: пропуск при null / `count_ >= 2` / capture; `cudaStreamGetAttribute(...AccessPolicyWindow, &cur)`; если `cur.num_bytes == 0` — нечего приостанавливать; копирует `cur` в `zero` с `num_bytes = 0, hitRatio = 0`, применяет; сохраняет `(stream, cur)` в массивы;
- dtor: обратный порядок (от `count_-1` до 0): пропуск null/capture; `cudaStreamSetAttribute` восстановленным `saved_[i]`;
- копирование и перемещение запрещены;
- поля: `std::array<Stream, 2> streams_{}`, `std::array<cudaStreamAttrValue, 2> saved_{}`, `int count_ = 0`.

### `namespace seppia::l2`
- `struct PersistBudget { bool enabled; std::size_t l2_bytes; std::size_t persisting_l2_max_bytes; std::size_t access_policy_max_window_bytes; }` — бюджет из GPU-фактов.
- `class Persist` —_high-level_-обёртка «персистентное окно для KV/весов»:
  - move-only (move defaulted), деструктор → `reset()`;
  - **`void configure(const PersistBudget& budget, void* base_ptr, std::size_t rec_bytes, std::size_t total_state_bytes, Stream primary, Stream aux = nullptr)`**:
    1. `reset()`;
    2. условия включения: `budget.enabled && base_ptr != nullptr && rec_bytes > 0 && budget.persisting_l2_max_bytes > 0 && total_state_bytes * 10 <= budget.l2_bytes * 9` (состояние должно занимать ≤ 90% L2);
    3. `max_win = budget.access_policy_max_window_bytes > 0 ? оно : rec_bytes`; `win_bytes = min(rec_bytes, max_win)`; `part_bytes = min(win_bytes, budget.persisting_l2_max_bytes)`;
    4. если `part_bytes > 0 && win_bytes > 0`: создать `L2PersistPartition(part_bytes)`; `hit_ratio = min(1, part_bytes / win_bytes)` (float-деление); `L2WindowSpec{base_ptr, win_bytes, hit_ratio, Persisting, Streaming}`; применить к `primary` (и `aux` если задан); при успехе — `suspended_ = false` + `perf::state().l2_persist.hit(true)`; при неудаче — `partition_.reset()` + `hit(false, "apply_failed", true)`;
    5. ветки отказа: `!budget.enabled` → `hit(false, "disabled by profile", false)`; состояние > 90% L2 → `hit(false, "state exceeds L2", false)`; иначе → `hit(false, "unavailable", false)`.
  - `void set_suspended(bool suspend, Stream primary, Stream aux = nullptr) noexcept` — если окно есть и состояние изменилось: suspend → `clear_l2_access_window` на обоих стримах; resume → повторный `apply_l2_access_window(spec_)`; обновить `suspended_`;
  - `void reset() noexcept` — `partition_.reset()`, обнулить spec/window/suspended;
  - `bool active()`, `std::size_t window_bytes()`, `static int refcount(int device)`;
  - поля: `cuda::L2PersistPartition partition_; cuda::L2WindowSpec spec_{}; std::size_t window_bytes_ = 0; bool suspended_ = false;`.

Использование: `src/engine`/`src/models` создают `l2::Persist` на KV-плоскости; `sliding_l2_split`-гейт в perf-телеметрии соответствует `perf::state().l2_persist`.

---

## src/cuda/pinned_ring.h (438 строк)

Кольцевой буфер pinned-слотов для асинхронных H2D/D2H-копий с lease-арендой. Namespace `seppia::cuda`.

### `enum class PinMode : uint8_t { require_pinned = 0, allow_unpinned = 1, allow_empty = 2 }`
Политика при неудаче pin: бросить / использовать pageable / вернуть пустое кольцо.

### `template <class T = std::byte> class [[nodiscard]] DmaSlot`
Арендованный слот кольца (`static_assert(is_trivially_copyable_v<T>)`):
- move-only; деструктор → `release()`;
- `std::span<T> span()` — вид слота (пустой если слот не взят);
- `T* data()`, `std::size_t size()` (элементов), `std::size_t size_bytes()`, `std::size_t slot_index()`, `operator bool`;
- **enqueue-методы** (все через общий `enqueue_with`):
  - `enqueue_h2d_bytes(void* dst_dev, std::size_t nbytes, Stream, std::size_t src_offset_bytes = 0)` — `cudaMemcpyAsync(dst, host_ptr, nbytes, HostToDevice, stream)`;
  - `enqueue_h2d(void* dst_dev, std::size_t count_elems, Stream, src_offset_elems = 0)` — байты через `checked::mul(count, sizeof(T))`;
  - `enqueue_2d_h2d_bytes(dst_dev, dst_pitch, row_bytes, rows, stream, src_offset = 0)` — `cudaMemcpy2DAsync`;
  - `enqueue_d2h_bytes` / `enqueue_d2h` / `enqueue_2d_d2h_bytes` — симметрично в обратную сторону;
- **`void commit(Stream stream)`** — фиксация слота после enqueue:
  1. `SEPPIA_CHECK(ring_)`; `require_stream_affinity`; `DeviceGuard(ring_->device())`; `require_uncaptured(stream)` (DMA слот во время graph-capture запрещён — `std::logic_error`);
  2. `owner->record_slot_event(idx, stream)` (record done-события) + `owner->release_lease(idx)`; сброс `ring_`/`stream_`, `state_ = committed`;
  3. при исключении: drain-гард (`drain_teardown(stream)`), `clear_slot_armed`, `release_lease`, возврат в `empty`, rethrow;
- **`copy_*_and_commit`** — шесть обёрток «enqueue + commit» (h2d/2d_h2d/d2h/2d_d2h по байтам и по элементам);
- **`void release() noexcept`** — ранний отпуск слота: если состояние `queued` — drain pending-стрима + `clear_slot_armed`; затем `release_lease`;
- приватное:
  - `enum class State : uint8_t { empty = 0, acquired = 1, queued = 2, committed = 3 }`;
  - `DmaSlot(PinnedRing<T>*, std::size_t slot)` — friend-ctor кольца;
  - `template <class Fn> void enqueue_with(const char* op, const void* dev_ptr, const char* ptr_name, std::size_t offset_bytes, std::size_t nbytes, Stream, Fn&& launch)`:
    1. `require_active` (границы `[offset, offset+nbytes) <= slot_bytes` — иначе `std::out_of_range`);
    2. `require_stream_affinity` (нельзя менять стрим у queued-слота — `SEPPIA_CHECK` «cross-stream DMA forbidden»);
    3. `nbytes == 0` → выход;
    4. `dev_ptr == nullptr` → `SEPPIA_CHECK` («null dst_dev/src_dev»);
    5. `DeviceGuard` + `require_uncaptured`;
    6. `state_ = queued; stream_ = stream; CUDA_CHECK(launch(slot_bytes_ptr(slot_) + offset_bytes))`;
  - `require_active`, `require_stream_affinity`, `require_uncaptured` (см. выше);
  - поля: `PinnedRing<T>* ring_; std::size_t slot_; Stream stream_; State state_`.

### `template <class T> class PinnedRing`
Кольцо из `slot_count` слотов; `static_assert(is_trivially_copyable_v<T>)`:
- move-only; деструктор → `reset()`.
- **`static PinnedRing create(std::size_t slot_count, std::size_t slot_elems, int device_id = -1, PinMode mode = require_pinned, std::size_t headroom_bytes = 0, const char* perf_key = "host_pin_pageable", std::string* error_out = nullptr)`**:
  1. очистить `error_out`; нулевые параметры → пустое кольцо;
  2. `bytes = checked::mul(slot_elems, sizeof(T))`; устройство по умолчанию → `cudaGetDevice`; `DeviceGuard`;
  3. `effective_headroom = headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes()`;
  4. для каждого слота: `try_pin(bytes, effective_headroom, error_out, perf_key)`; если получен и `is_pinned()` — использовать; иначе: `require_pinned` → `throw admission::Exhausted(Resource{pin}, "cuda::PinnedRing::create")`; `allow_empty` → `ring.reset(); return {}` (частично собранное сбрасывается); `allow_unpinned` → `PinnedHost::unpinned(bytes)`;
  5. каждый слот: `Slot{buf, done = Event::create(cudaEventDisableTiming)}`.
- **`[[nodiscard]] DmaSlot<T> acquire()`**:
  1. `SEPPIA_CHECK(!slots_.empty())`;
  2. `idx = cursor_ % slots_.size()`; `SEPPIA_CHECK(!s.leased)` («slot already leased»);
  3. если `s.armed` (предыдущая копия ещё не завершена) — `DeviceGuard` + `sync_stage(s.done)` (ждём event) + `s.armed = false`;
  4. `s.leased = true`; `cursor_ = (idx + 1) % size`; возврат `DmaSlot(this, idx)`.
- `std::span<const T> wait_slot_read(std::size_t idx)` — для D2H: проверить индекс; `SEPPIA_CHECK(!s.leased)`; если armed — `sync_download(s.done)` + disarm; возврат span на данные слота.
- `std::size_t ready_count() const noexcept` — сколько слотов подряд от курсора готовы (не leased и не armed-или-event завершён); `break` при первом незаработанном; исключения `done.is_ready()` глотятся (`clear_nonfatal_error` + break).
- `void drain_all() noexcept` — для каждого armed-слота: если нет фатальной sticky-ошибки — `drain_teardown(s.done)`; disarm.
- `void reset() noexcept` — drain_all + очистка вектора + сброс полей.
- Геттеры: `empty()`, `operator bool`, `device()`, `slot_count()`, `slot_elems()`, `slot_bytes()` (= `slot_elems_ * sizeof(T)`), `is_pinned()` (все слоты pinned).
- Приватно:
  - `struct Slot { PinnedHost buf; Event done; bool armed = false; bool leased = false; }`;
  - `std::byte* slot_bytes_ptr(std::size_t idx)` → `slots_[idx].buf.data()`;
  - `record_slot_event(idx, stream)` — `done.record(stream)` + `armed = true`;
  - `clear_slot_armed(idx)`, `release_lease(idx)`;
  - поля: `int device_ = -1; std::size_t slot_elems_ = 0; std::vector<Slot> slots_; std::size_t cursor_ = 0;`.
- `static_assert(!is_polymorphic_v<DmaSlot<std::byte>>)`, `!is_polymorphic_v<PinnedRing<std::byte>>`.

Использование: uploader и engine-пайплайны (batched H2D весов/KV без аллокаций на запрос).

---

## src/cuda/uploader.h (149 строк)

Многопоточный загрузчик весов с диска в VRAM. Namespace `seppia::cuda`.

### Структуры-данные
- `struct UploadSlice { const os::MappedFile* file; uint64_t file_offset_bytes; std::size_t size_bytes; void* dst_dev; const std::byte* host_src; }` — слайс загрузки (из файла или из host-памяти);
- `struct HostReadSlice { file; file_offset_bytes; size_bytes; void* dst_host; host_src; }` — слайс чтения в host-память;
- `struct UploadStats { std::size_t bytes; double elapsed_s; }`;
- `struct DeviceStream { int device_id; Stream stream; }` — стрим на устройство;
- `struct LoadPlanResult { UploadStats upload; load::LoadPlanStats plan; bool used_direct_io; bool fell_back_to_buffered; }`.

### `class Uploader`
Константы:
- `k_bounce_count = 2` — два bounce-буфера (DoubleBuffer: пока один заполняется диском, второй отдаётся в копирование);
- `k_bounce_bytes = 64 MiB` — размер bounce;
- `k_min_chunk_bytes = 256 KiB` — минимальный кусок parallel-чтения;
- `k_parallel_min_bytes = 4 MiB` — порог включения параллельного ридера;
- `k_headroom_bytes = 512 MiB` — запас хост-памяти;
- `k_direct_align_bytes = 4096`;
- `k_coalesce_gap_bytes = 64 KiB` — зазор склейки соседних Regions;
- `k_host_bounce_bytes = 16 MiB`;
- `k_reader_threads = 8`.

API:
- `explicit Uploader(std::size_t bounce_bytes = k_bounce_bytes, int reader_threads = k_reader_threads)`; деструктор;
- `LoadPlanResult execute(const load::CompiledLoadPlan& compiled, std::span<const DeviceStream> device_streams, bool release_pages = true, bool release_staging_after = false)` — основной путь: выполнение скомпилированного плана загрузки (см. `core/load_plan.h`);
- `LoadPlanResult execute(const load::LoadPlan& plan, Stream stream, int device_id = 0, bool release_pages = true, bool release_staging_after = false)` — компиляция «на лету» + выполнение;
- `UploadStats upload(std::span<const UploadSlice> slices, Stream stream)` — ручная загрузка слайсов;
- `void read_host(void* dst_host, const os::MappedFile* file, uint64_t file_offset_bytes, std::size_t size_bytes, const std::byte* host_src = nullptr)`;
- `void read_host_batch(std::span<const HostReadSlice> copies)`;
- `void drain() noexcept` — дождаться всех фоновых работ;
- `void release_gpu() noexcept` — освободить GPU-ресурсы загрузчика.

Приватное:
- `enum class JobKind : uint8_t { copy_warm, read_direct, read_cached }` — тип задачи: копирование из уже тёплого mmap / direct-I/O / buffered-чтение;
- `struct FilePlan { JobKind kind = copy_warm; std::size_t align = 0; bool is_cold = false; }` — решение о способе чтения для региона;
- `struct Job { JobKind kind; std::byte* dst; const std::byte* src; const os::MappedFile* file; std::size_t file_off; std::size_t bytes; std::size_t align = 64; }`;
- `struct FillResult { std::size_t base_off; bool used_direct; bool fell_back_buffered; }`;
- `static FilePlan plan_read(const os::MappedFile*, std::size_t file_off, std::size_t bytes) noexcept` — эвристика выбора канала (см. uploader.cpp);
- `bool ensure_gpu()` — ленивая инициализация GPU-состояния загрузчика;
- `std::byte* ensure_host_bounce()` — ленивый host-bounce;
- `FillResult fill_from_file(std::byte* dst, const os::MappedFile*, std::size_t span_start, std::size_t span_bytes, FilePlan plan, bool release_pages)` — заполнение региона из файла;
- `void run_copy/run_direct/run_cached(...)` — исполнители каналов;
- `static void run_slice(const Job& j, int tid, int nthreads)` — слайс задачи (параллельное чтение);
- `void run_job(const Job&)`, `void worker_loop(int tid)` — пул ридеров;
- `void clear_gpu_buffers() noexcept`, `void stop_workers() noexcept`;
- поля: `std::size_t bounce_bytes_; int threads_; std::array<PinnedHost, k_bounce_count> buf_;` — два pinned bounce-буфера; `bool gpu_init_attempted_, ready_;`; `std::byte* host_bounce_; std::size_t host_bounce_alloc_bytes_;`; `std::vector<std::thread> workers_; std::mutex mu_; std::condition_variable cv_, done_cv_; Job job_; std::exception_ptr job_err_; uint64_t gen_; int pending_; bool stop_;` — однопоточная очередь задач (один Job за раз: генерация `gen_`, счётчик незавершённых `pending_`).

Реализация — `uploader.cpp` (см. ниже).

---

## src/cuda/device.cpp (237 строк)

Реализация `gpu::read` (сбор фактов об устройстве) и снапшота устройства. Namespace `seppia::gpu` (+ объявление приватных `detail`-функций из `device_probe.cu`).

### `gpu::Facts gpu::read(int device_index)`
1. `cuda::has_driver()` — нет драйвера → `runtime_error("gpu::read: NVIDIA CUDA driver not found")`;
2. `cudaGetDeviceCount(&count)`; `count <= 0` → runtime_error; `device_index` вне `[0, count)` → `invalid_argument`;
3. `cuda::DeviceGuard guard(device_index)`;
4. `cudaGetDeviceProperties(&prop, device_index)`;
5. Заполнение `Facts f`:
   - `name` — strncpy из `prop.name` (лимит `f.name.size()-1`);
   - `pci_bus_id` — `cudaDeviceGetPCIBusId` (ошибка → пустая строка + сброс sticky);
   - `cc_major/cc_minor` — `prop.major/minor`; `sms = prop.multiProcessorCount`;
   - `smem_per_sm_bytes = prop.sharedMemPerMultiprocessor`; `smem_block_bytes = prop.sharedMemPerBlock`;
   - `smem_block_optin_bytes` — атрибут `cudaDevAttrMaxSharedMemoryPerBlockOptin` (CUDA_CHECK);
   - `sm_clock_khz` — `cudaDevAttrClockRate` (best-effort);
   - `mem_bw_gbps` — если `cudaDevAttrMemoryClockRate` и `cudaDevAttrGlobalMemoryBusWidth` оба успешны и > 0: `(mem_clock_khz * 2 * bus_width_bits / 8) / 1000000` (DDR: ×2; результат в ГБ/с, целочисленно);
   - `l2_bytes`, `persisting_l2_max_bytes`, `access_policy_max_window_bytes` — из `prop.l2CacheSize/persistingL2CacheMaxSize/accessPolicyMaxWindowSize` (отрицательные → 0);
   - `vram_bytes = prop.totalGlobalMem`;
   - `cuda_runtime_version = cudaRuntimeGetVersion`; `cuda_driver_version = cudaDriverGetVersion`;
6. **Проба исполнимого image**: `cuda::detail::probe_kernel_image()` (см. `device_probe.cu`): ошибка →
   - собрать diagnostic-строку (`device N (name, sm_X, driver CUDA A, runtime CUDA B): <error name>`);
   - если ошибка одна из «image-ошибок» (`cudaErrorNoKernelImageForDevice`, `cudaErrorInvalidDeviceFunction`, `cudaErrorUnsupportedPtxVersion`, `cudaErrorInvalidPtx`, `cudaErrorJitCompilerNotFound`) → бросить `runtime_error` с подсказкой: «no runnable CUDA kernel image ...; select a supported sm_86/sm_89/sm_120 GPU (--device / CUDA_VISIBLE_DEVICES), update your NVIDIA driver or use the cu128 build, or rebuild with -DCMAKE_CUDA_ARCHITECTURES=<cc>»;
   - иначе — общий `runtime_error("gpu::read: CUDA kernel probe failed on ...")`;
7. `can_map_host_memory` — `cudaDevAttrCanMapHostMemory` (best-effort);
8. `is_unified_memory` — `cudaDevAttrIntegrated` (CUDA_CHECK);
9. Windows: `cudaDevAttrTccDriver` → `is_wddm = is_wddm_driver(k_is_windows, os::is_wsl(), is_unified_memory, tcc_driver)` (логика в `seppia/vram.h`);
10. `cudaDevAttrCooperativeLaunch` → coop;
11. `cudaDevAttrClusterLaunch` (только CUDART ≥ 11080, ошибка атрибута → 0); `max_cluster = (cc >= 90 && cluster_attr) ? detail::max_potential_cluster_size() : 0`;
12. `fill_facts_flags(f, FactsFlagInput{cc_major, cc_minor, cuda_toolkit_version (compile-time), runtime/driver versions, has_coop_launch, has_cluster_attr, max_potential_cluster_size, has_l2_hints_compiled = detail::l2_hints_enabled(), has_graph_conditionals_compiled = (CUDART_VERSION >= 12080), has_sm120a_image = has_sm120a_image(cc)})` — вычисление булевых флагов khả năng (реализация в `include/seppia/gpu_facts.h`);
13. возврат `f`.

### `std::vector<std::string> gpu::device_pci_bus_ids()`
BDF-идентификаторы всех устройств (для сопоставления NVML↔CUDA): без драйвера/ошибок → пустой вектор; на каждое устройство `cudaDeviceGetPCIBusId(buf[32])`; ошибка → пустая строка на этой позиции.

### `DeviceSnapshot gpu::snapshot_device(int device_id, int primary_device_id, bool is_blas_prewarmed)`
Полный снапшот для planner'ов/сервера:
1. валидация драйвера/счёта/индекса (как в `read`);
2. `DeviceGuard`; `snap.device_id`; `snap.facts = gpu::read(device_id)`;
3. `snap.vmm_granularity_bytes = cuda::vmm_granularity_bytes(device_id)`;
4. `device_vram_info(device_id)` → `cuda_free_bytes`, `total_vram_bytes`;
5. `nvml_free_bytes` → `has_nvml_free`, `nvml_free_bytes = min(nvml, total)`;
6. `process_used_bytes = process_usage_bytes(device_id).value_or(0)`;
7. `is_unified_memory`, `is_wddm` из facts;
8. Windows: `luid` + `luidDeviceNodeMask` (для NUMA-бюджетов DXGI; `static_assert(sizeof(prop.luid) == sizeof(snap.luid))`);
9. если устройство не primary и primary валиден: `cudaDeviceCanAccessPeer(primary, device)` → `supports_p2p_to_primary`;
10. `is_blas_prewarmed` — флаг из аргумента.

---

## src/cuda/dma.cpp (140 строк)

Реализация `DmaBatch` (см. `dma.h`). Namespace `seppia::cuda`.

### Вспомогательные (только при `CUDART_VERSION >= 13000`, анонимный namespace)
- `int query_current_device() noexcept` — `cudaGetDevice`, ошибка → -1;
- `int query_can_use_host_ptr(int device) noexcept` — атрибут `cudaDevAttrCanUseHostPointerForRegisteredMem` (1/0/-1);
- `dma::DmaPtrAttrs query_cuda_ptr(const void* ptr) noexcept` — `cudaPointerGetAttributes`: `cudaMemoryTypeHost` → `{host_registered, devicePointer}`; `Device` → `{device, devicePointer}`; `Managed` → `{managed, devicePointer}`; `Unregistered` → `{unregistered, nullptr}`; ошибка/прочее → `{unregistered|unknown, nullptr}`;
- `dma::DmaDeviceAliasCache& device_alias_cache() noexcept` — function-local static кэш «нужен ли device-alias».

### `void DmaBatch::copy_per_op_async(std::span<const DmaCopy> ops, Stream stream)`
Fallback-путь: для каждой операции с `bytes != 0` — `CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDefault, stream))`.

### `void DmaBatch::copy_async(std::span<const DmaCopy> ops, Stream stream)`
1. пусто → выход;
2. валидация: для ненулевых операций `dst`/`src` не могут быть nullptr (`invalid_argument`); если все операции нулевые — выход;
3. `stream == nullptr || batch_disabled_` → `copy_per_op_async` (null-стрим = синхронная семантика);
4. `cudaStreamIsCapturing(stream)`: если стрим захватывается графом → fallback per-op (batch-capture не поддерживается); ошибка опроса → считать «не capturится»;
5. **Путь CUDA 13+ (`CUDART_VERSION >= 13000`)**:
   - `cudaMemcpyAttributes attr`: `srcAccessOrder = cudaMemcpySrcAccessOrderStream`, `flags = cudaMemcpyFlagPreferOverlapWithCompute`;
   - `needs_alias = force_alias_ || device_alias_cache().needs_device_alias(current_device, query_can_use_host_ptr)` — нужен ли device-alias для host-указателей (см. `dma_wave.h`);
   - цикл по волнам: `plan_dma_wave(ops, offset, needs_alias, query_cuda_ptr)` → `wave` (≤ 128 операций без пересечений); `offset = wave.next_offset`;
   - `wave.count == 0` → break;
   - `wave.saw_pageable_src` → `perf::state().note("pageable_h2d", ...)` (телеметрия: pageable-источник);
   - если `needs_alias && (pageable_src || pageable_dst)` → fallback per-op для этой волны (alias-режим несовместим с pageable);
   - иначе `cudaMemcpyBatchAsync(wave.dsts, wave.srcs, wave.sizes, wave.count, &attr, &attr_idx, 1, stream)` (или `force_fail_` → синтетический `cudaErrorNotSupported` для тестов);
   - ошибка batch-вызова: сброс sticky; если batch не отключён принудительно — `batch_disabled_ = true` + `perf::state().note_engine("dma_batch_fallback", "cudaMemcpyBatchAsync unavailable; latched per-op cudaMemcpyAsync")`; затем per-op fallback для остатка и возврат;
6. **Путь CUDA < 13**: `(void)force_alias_; copy_per_op_async(ops, stream);`.

---

## src/cuda/device_probe.cu (49 строк)

JIT-проба исполнимости бинарника и детект cluster-возможностей. Namespace `seppia::cuda::detail`.

- `__global__ void cluster_probe_kernel() {}` — пустое ядро-«закладка» (нужно, чтобы `cudaFuncGetAttributes`/`cudaFuncSetAttribute`/occupancy-API имели что опрашивать; его presence в бинарнике гарантирует, что probe ловит отсутствие image для данной arch).
- `cudaError_t probe_kernel_image() noexcept`:
  1. `cudaFuncAttributes attr{}`;
  2. `cudaFuncGetAttributes(&attr, cluster_probe_kernel)`;
  3. при ошибке — сброс sticky (`cudaGetLastError`); возврат кода.
  Смысл: если бинарник собран только под другие `sm_`, эта функция вернёт `cudaErrorNoKernelImageForDevice`/`cudaErrorInvalidDeviceFunction` — `gpu::read` превратит это в понятную ошибку (см. выше).
- `int max_potential_cluster_size() noexcept`:
  1. `max_cluster = 1` (дефолт);
  2. при `CUDART_VERSION >= 11080`: `cudaFuncSetAttribute(cluster_probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)` — разрешить непортабельный размер кластера; ошибка → вернуть 1;
  3. `cudaLaunchConfig_t cfg{gridDim = dim3(16), blockDim = dim3(128)}`;
  4. `cudaOccupancyMaxPotentialClusterSize(&max_cluster, cluster_probe_kernel, &cfg)` — максимальный потенциальный размер кластера при occupancy-оптимуме; ошибка → 1.
- `bool l2_hints_enabled() noexcept` — `SEPPIA_L2_HINTS != 0` (компиляционный флаг из `l2_window.h`: CUDA ≥ 13.4).
- `int cuda_toolkit_version() noexcept` — `__CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10` (компилятор nvcc), иначе `CUDART_VERSION`.

---

## src/cuda/probe.cpp (342 строки)

Реализация зондов VRAM/RAM и admission-ledger (см. `probe.h`). Namespace `seppia::cuda`.

### Анонимный namespace — вспомогательное
- `void format_device_uuid(const cudaUUID_t&, char (&out)[64])` — hex-строка `GPU-xx..` из 16 байт UUID.
- `NvmlDevice lookup_nvml_device(const NvmlClient&, int device)`:
  1. клиент не готов / `device < 0` → nullptr;
  2. `cudaDeviceGetPCIBusId(pci[64])` (ошибка → нет PCI);
  3. `cudaGetDeviceProperties` → `format_device_uuid(prop.uuid)` (ошибка → нет UUID);
  4. `allow_index_fallback = !os::has_env("CUDA_VISIBLE_DEVICES")`; если разрешён и `nvml.has_device_count()`: `device_count(&count)`, `pci_order = env CUDA_DEVICE_ORDER == "PCI_BUS_ID"`, затем `allow = nvml_available_status(rc) && nvml_index_fallback_safe(false, pci_order, count, device)`;
  5. `nvml.lookup_device(pci|null, uuid|null, device, allow_index_fallback)`.
- `std::size_t query_graph_pool_reserved_bytes(int device) noexcept` — `cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrReservedMemCurrent, &bytes)` (ошибка → 0).
- `std::size_t query_default_mempool_reserved_bytes(int device) noexcept` — `cudaDeviceGetDefaultMemPool` + `cudaMemPoolGetAttribute(cudaMemPoolAttrReservedMemCurrent)` (ошибка → 0).
- `DeviceVramInfo query_vram_locked(int device)` — проверка индекса (`invalid_argument`), `DeviceGuard`, `cudaMemGetInfo(&free, &total)`; невалидное чтение (`total == 0 || free > total`) → `runtime_error("invalid CUDA memory reading")`.
- `std::size_t free_device_bytes(int device)` — `min(cuda_free, nvml_free.or(cuda_free))` — консервативный минимум CUDA и NVML.
- `std::size_t record_or_get_external_baseline(int device, std::size_t initial_external_bytes, bool record) noexcept` — static-таблица `unordered_map<int, size_t>` под mutex: «внешний» расход VRAM (чужие процессы), зафиксированный при первом наблюдении; `record = (owned == 0)` — записывать только когда наше владение ещё 0 (иначе baseline contaminated).
- `std::optional<std::size_t> process_usage_bytes_for(int device, std::size_t min_owned_bytes)` — NVML-процессы (compute + graphics): нет соответствующих ops → nullopt; `lookup_nvml_device`; `nvml.process_usage_bytes(handle, os::process_id(), min_owned_bytes)`.
- `Reading sample_device(int device, std::size_t owned_bytes, bool is_unified_memory)` — полный снимок устройства:
  1. `query_vram_locked`; `nvml_free_bytes`; `reported_free = min(cuda_free, nvml_free)`;
  2. `nvml_proc = process_usage_bytes_for(device, owned_bytes)`;
  3. `device_used = total > reported_free ? total - reported_free : 0`;
  4. `baseline = record_or_get_external_baseline(device, device_used, owned_bytes == 0)`;
  5. `host_total = is_unified_memory ? os::ram_total_bytes() : 0`;
  6. сборка `DeviceObservationInput` → `observe_device_reading(...)` (реализация в `seppia/memory_cost.h` — чистая арифметика free/cap/used с поправками на graph-пул, дефолт-мемпул, NVML-процесс, внешний baseline).
- `Limit discover_device(Resource resource)` — первичное разрешение лимита устройства: только `ResourceKind::device` (иначе `invalid_argument("missing resource")`); `cudaDevAttrIntegrated` → `is_uma`; `sample_device(id, 0, is_uma)`; возврат `Limit{resource, Account{free, cap, observed_used}, is_resolved = true, is_uma}`.
- `constexpr std::array k_host_scopes{ram, commit, pin, cgroup}` — четыре хост-скоупов лимитов.
- `std::optional<Reading> observe_host(const Limit& limit, const os::HostCapacity& host)`:
  - нет памяти / не нулевой ресурс → nullopt;
  - `ram`: `free = min(mem.available_bytes, total - owned)`, `cap = total`;
  - `commit`: `free = mem.commit_available_bytes`;
  - `cgroup`: если есть `host.cgroup_available_bytes` → `free = оно`; иначе если `limit.is_resolved` → вернуть закешированный account; иначе nullopt;
  - `pin`: собрать `vram::PinBudgetInput` (total/available/effective_available/commit RAM, pinned_bytes = owned, pin_limit/headroom из host, override-флаг, платформенные флаги, `is_unified_memory = false`) → `vram::compute_pin_budget(in)` → `free = min(budget.usable_bytes, total - owned)`, `cap = budget.effective_cap_bytes`;
  - прочее → nullopt.

### Публичные функции
- `DeviceVramInfo device_vram_info(int device)` — `device == -1` → `cudaGetDevice`; `query_vram_locked`.
- `try_device_vram_info` — обёртка try/catch (сброс sticky + nullopt).
- `telemetry_vram_info` — псевдоним `try_device_vram_info`.
- **`std::size_t available_vram_above_floor(int device, std::size_t floor_bytes)`**:
  1. нормализация `device`;
  2. `free_bytes = free_device_bytes(device)`;
  3. если в ledger есть инспект `Resource{device, device}` — `ledger.refresh(observe_memory, false, span{target})` + повторный inspect → `account.headroom_bytes(floor_bytes)` (учёт всех резервов seppia);
  4. иначе — `max(0, free_bytes - floor_bytes)`.
- `try_available_vram_above_floor` — try/catch-обёртка.
- `std::size_t available_ram_above_floor(std::size_t floor_bytes) noexcept`:
  1. `refresh_host_memory()`;
  2. `admission::available_ram_above_floor(&memory_ledger(), os::host_mem_info(), floor_bytes)`;
  3. при исключении — повтор без ledger (`nullptr`).
- `std::size_t graph_pool_reserved_bytes(int device) noexcept` — нормализация + `query_graph_pool_reserved_bytes`.
- `std::optional<std::size_t> nvml_free_bytes(int device)` — клиент готов + `has_memory_info`; `lookup_nvml_device`; `memory_info(handle)`; ошибка статуса → `note_unavailable` + nullopt; невалидные данные (`!total || free > total`) → `runtime_error("invalid NVML memory reading")`; успех → `checked::narrow<size_t>(info.free)`.
- `process_usage_bytes(int device)` → `process_usage_bytes_for(device, 0)`.
- `std::optional<Reading> observe_memory(const Limit& limit)` — диспетч: `device` → `sample_device(...)`; иначе → `observe_host(limit, os::host_capacity())`.
- **`admission::Ledger& memory_ledger()`** — function-local static лениво:
  1. хост-скоринги: для каждого из `k_host_scopes` (cgroup пропускается если нет `cgroup_available_bytes`) — `Limit{scope, {}}` + `observe_host` → `is_resolved`, `free_bytes`, `cap_bytes`;
  2. фабрика лимитов устройств: `discover_device` (ledger лениво обнаруживает устройства через `cudaGetDeviceCount`).
- `std::size_t refresh_host_memory()`:
  1. `has_cgroup = ledger.inspect({cgroup}).has_value()`;
  2. `scopes = k_host_scopes` без хвостового cgroup-элемента если его нет;
  3. `ledger.refresh(observe_host-лямбда с однократным host_capacity(), false, scopes)`;
  4. возврат `host->pin_headroom_bytes`.

---

## src/cuda/buffer.cpp (560 строк)

Реализация `DeviceBuffer`/`PinnedHost`/`MappedHost`/фабрик (см. `buffer.h`). Namespace `seppia::cuda`.

### Анонимный namespace — хелперы admission-резервирования
- Константы-ресурсы: `k_ram`, `k_commit`, `k_cgroup`, `k_pin` (`Resource` с соответствующими kind).
- `struct PinUnavailable : std::runtime_error` — «pin-операция недоступна на этой платформе» (не «кончилась память»).
- `std::size_t align_page_checked(bytes)` — 0 → `invalid_argument("host buffer size must be nonzero")`; иначе `checked::align_up(bytes, page_size)`.
- `void check_host_headroom_overflow(const Ledger&, std::span<const Amount> demand)` — защита от переполнения при расчёте headroom: для каждого требования с `floor_bytes > 0`: `bytes > MAX - floor` → `Exhausted`; иначе inspect ресурса: `eff_floor = max(account.floor_bytes, req.floor)`; проверка переполнения `eff_floor + charged`, `pending + req.bytes`, суммы — при любом → `Exhausted`.
- **`Ledger::Grant reserve_host(std::size_t bytes, std::optional<std::size_t> pin_bytes = {}, std::size_t floor_bytes = 0)`**:
  1. требования: `{k_ram, bytes, floor}`, `{k_commit, bytes, floor}`; если ledger знает cgroup — добавить `{k_cgroup, bytes, floor}`; если задан `pin_bytes` — `{k_pin, *pin, 0}`;
  2. `reserve_checked` = overflow-проверка + `ledger.reserve(demand)`; `std::overflow_error` при `floor == 0` пробрасывается, иначе конвертируется в `Exhausted(k_ram, "host headroom", MAX, bytes)`;
  3. **Windows-retry-путь**: при `Exhausted` на Windows и ресурсе ram/commit: если `bytes + floor` не переполняется и pin-квота НЕ исчерпана (`fits_pin_quota` проходит) — `os::trim_working_set()` (сброс рабочего набора) + `refresh_host_memory()` + повторная попытка. Иначе — проброс.
- `void fault_host_pages(std::byte* data, std::size_t mapped_bytes) noexcept` — запись нуля в каждую страницу (гарантирует физическое выделение pages до register).
- `void report_pressure(const Exhausted&, std::size_t span_bytes, std::size_t headroom_bytes, const char* perf_key, std::string* error_out)`:
  - `is_quota = ресурс == k_pin && есть shortfall`;
  - perf-заметка: reason = `pin_quota` / `low_host_ram` / `cudaHostRegister_fallback` (если нет shortfall);
  - текст ошибки: при quota — «requested X MiB + currently pinned Y MiB exceeds host pin limit Z MiB (override via SEPPIA_HOST_PIN_LIMIT_MB)»; иначе — «requested X MiB exceeds available host RAM Y MiB (headroom Z MiB)».
- `int pin_device(const char* operation)` — проверка драйвера (`has_driver()`); `cudaGetDevice`; `cudaErrorNoDevice`/`cudaErrorInsufficientDriver` → `PinUnavailable`; иначе `CUDA_CHECK`; возврат device.
- `void check_pin_status(cudaError_t status, const char* operation, int device)`:
  - `healthy = (status == cudaErrorOperatingSystem) ? is_device_healthy_after_os_error(device) : false`;
  - по `classify_pin_status`: ok → выход; exhausted → `clear_nonfatal_error()` + `throw Exhausted(k_pin, operation)`; unavailable → clear + `PinUnavailable`; error → если OS-ошибка — `Error(status, force_fatal=true, ...)`; иначе обычный `check(...)`.

### `bool has_driver() noexcept`
`static const bool present = os::open_cuda_driver_library() != nullptr` — однократная попытка `dlopen`/`LoadLibrary` драйвера.

### `DeviceBuffer`
- **ctor `(bytes)`**: 0 → пустой; нет драйвера → runtime_error; `cudaGetDevice(&device_)`; **admission**: `memory_ledger().reserve({{device-resource, bytes}})` → `grant_`; затем `grant_.back(allocate, rollback)`:
  - allocate: `cudaMalloc(&ptr, bytes)`; `cudaErrorMemoryAllocation` → сброс sticky + `Exhausted(device, "cudaMalloc")`; иная ошибка → `CUDA_CHECK`;
  - rollback: `cudaFree(ptr)`.
- move-ctor/move-assign — exchange полей + reset.
- `require_range(offset, count, op)` — `[offset, offset+count) ⊆ [0, bytes_)` иначе `out_of_range`.
- `zero_async(stream)` — `cudaMemsetAsync(data_, 0, bytes_, stream)`.
- `copy_from_host_async(src, count, stream, offset)` — проверка диапазона; 0 bytes → выход; null-проверки → `invalid_argument`; `cudaMemcpyAsync(..., HostToDevice, stream)`.
- `reset() noexcept` — если `data_`: `grant_.teardown(free-lambda)` (teardown выполняется с учётом grant-семантики: `NothrowDeviceGuard(device_)` + `CUDA_CHECK(cudaFree)`), `data_ = nullptr`, `bytes_ = 0`.

### `PinnedHost`
- **Приватный ctor `(bytes, mapped_bytes, backing)`**: хранитgrant; `backing_.back(allocate, rollback)`: allocate — `os::alloc_host_huge(mapped_bytes_)` (bad_alloc → `Exhausted(k_ram, "host allocation")`); rollback — нет (хост-память освобождается grant'ом при teardown).
- **`static PinnedHost unpinned(bytes)`**: `mapped = align_page_checked(bytes)`; `refresh_host_memory()`; `PinnedHost(bytes, mapped, reserve_host(mapped))`; `fault_host_pages` (фолт страниц, чтобы последующий register не платил за commit); возврат.
- **`static std::size_t total_pinned_bytes()`** — `pin-account.owned + pending_owned` из ledger.
- **Публичный ctor `(bytes, headroom_bytes)`**: делегат в приватный с `mapped = align(bytes)`, `reserve_host(mapped, nullopt, max(headroom, refresh_host_memory()))`; затем попытка `pin(0, bytes_, headroom)`; при неудаче — `fault_host_pages`.
- **`register_pages(base, span_bytes, pin)`**: `pin.back(allocate, rollback)`:
  - allocate: `device_ = pin_device("cudaHostRegister")`; `cudaHostRegister(base, span, Portable | Mapped)` через `check_pin_status`; `pinned_base_ = base`; если `base == data_` — `cudaHostGetDevicePointer(&device_ptr_, base, 0)`: `cudaErrorNotSupported` → сброс sticky + `device_ptr_ = nullptr`; иначе `CUDA_CHECK`;
  - rollback: `unregister_pages()`;
  - затем `pinned_bytes_ = span_bytes; pin_ = move(pin)`.
- **`bool pin(offset_bytes, bytes, headroom_bytes, perf_key, error_out)`** — ядро логики pin:
  1. очистить error_out; `bytes == 0` → `unpin()` + true;
  2. границы: `offset >= bytes_ || bytes > bytes_ - offset` → `out_of_range`;
  3. page-выравнивание: `first = offset - offset % page`; `span = align_page_checked(offset + bytes) - first`;
  4. `floor = max(headroom, refresh_host_memory())`;
  5. если уже есть `prev_base`: если он совпадает с `(data_ + first, span)` — уже сделано, true; иначе `delta = max(0, span - prev_bytes)`, при delta>0 — временный `delta_grant = reserve_host(0, delta, floor)`; `unpin()`; grant обнулён;
  6. попытка `register_pages(data_ + first, span, reserve_host(0, span, floor))` → true;
  7. при исключении: если был prev — попытка восстановить `register_pages(prev_base, prev_bytes, reserve_host(0, prev_bytes))` (при неудаче — perf-заметка `cudaHostRegister_rollback_failed`); затем rethrow;
  8. `Exhausted` → `report_pressure(...)` → false; `PinUnavailable` → error_out + perf-заметка → false.
- `unregister_pages()` — `NothrowDeviceGuard` + `cudaHostUnregister(pinned_base_)`; при исключении — обнулить все views + rethrow; успех — обнулить views.
- `unpin()` — если `pinned_base_`: `pin_.release(unregister-lambda)` (освобождение pin-квоты откладывается до unregister).
- `device_ptr() const noexcept` — закешированный `device_ptr_`;
- `device_ptr(error_out)` — если null: текст «mapping unsupported» (если база == data_) или «buffer is not pinned».
- move-операции — через assign; **`reset()`**: если pinned — `pin_.teardown(unregister)` (исключение → `unregister_ok = false` и rethrow внутри grant-механики); если unregister прошёл и буфер не pinned — `backing_.teardown(free_host)` (ошибка → runtime_error); если unregister не прошёл — `backing_ = {}` (grant сбрасывается без teardown — память «потеряна» сознательно, чтобы не падать дважды); затем `clear_views()`.
- `clear_views()` — обнуление всех полей.

### `MappedHost`
- **ctor `(bytes, headroom)`**: `span = align_page_checked(bytes)`; `floor = max(headroom, refresh_host_memory())`; `grant_ = reserve_host(span, span, floor)` (и RAM, и pin-квота — mapped-буфер всегда «занимает» pin-лимит); `grant_.back(allocate, rollback)`: allocate — `pin_device("cudaHostAlloc")` + `cudaHostAlloc(&ptr, span, Portable | Mapped)` + `cudaHostGetDevicePointer(&dev, ptr)` + `SEPPIA_CHECK(dev != null)` + `memset(ptr, 0, bytes)`; rollback — `cudaFreeHost(ptr)`.
- move-операции; `reset()` — `grant_.teardown(cudaFreeHost)` + обнуление.

### Фабрики
- **`try_pin(bytes, headroom, error_out, perf_key)`**:
  1. `span = vram::align_pin_bytes(bytes, page)`; нет (переполнение) → error_out («size overflows page alignment» / «0 bytes») + nullopt;
  2. `floor = max(headroom, refresh_host_memory())`;
  3. `backing = reserve_host(*span, nullopt, floor)`; `pin = reserve_host(0, *span, floor)`;
  4. `PinnedHost buffer(bytes, *span, move(backing))`; `buffer.register_pages(buffer.data_, *span, move(pin))`; возврат;
  5. `Exhausted` → `report_pressure` (perf_key только если нет shortfall) → nullopt; `PinUnavailable` → error_out + perf-заметка → nullopt.
- **`try_pin_sliced(total, slice_bytes, headroom, error_out, perf_key)`**:
  1. нулевые параметры → error_out + nullopt;
  2. `slice_count = total / slice_bytes + (остаток ? 1 : 0)`; `> k_max_slices (16)` → error_out + nullopt;
  3. цикл по слайсам: `chunk = min(slice_bytes, total - offset)`; `try_pin(chunk, ...)`; если слайд пуст или `device_ptr == null` — `out.reset()` + nullopt (откат частично собранного);
  4. заполнение `total_bytes_`/`slice_bytes_`, возврат.
- **`try_map(bytes, headroom)`**: проверка выравнивания; `MappedHost(bytes, headroom)` в try; `Exhausted`/`PinUnavailable` → nullopt.

---

## src/cuda/graph.cpp (382 строки)

Реализация `Graph` (см. `graph.h`). Namespace `seppia::cuda`.

### Анонимный namespace
- `thread_local int t_capture_depth = 0` — глубина вложенного захвата в текущем потоке.
- `struct CaptureDepthScope` — RAII ++/-- глубины.
- `unsigned long long stream_id_of(Stream) noexcept` — `cudaStreamGetId` (ошибка → clear + 0).
- `void require_uncaptured(Stream)` — `cudaStreamIsCapturing`; при активном захвате → `logic_error("cannot fence a stream during graph capture")`.
- `template <class Fn> void acquire(int device, Stream stream, const char* operation, Fn&& call)` — обёртка admission-учёта: `memory_ledger().opaque(pre-sync, observe_memory, body, target)`, где pre-sync = `sync_setup(stream)`; тело: `call()`; `cudaErrorMemoryAllocation` → сброс sticky + `Exhausted(device-resource, operation)`; иначе `check(status, operation, ...)`. `opaque` — операция, не меняющая баланс ledger напрямую (граф может аллоцировать память internally).
- `template <class Fn> void record(Stream stream, cudaGraph_t target, Fn&& body)`:
  1. `cudaStreamBeginCaptureToGraph(stream, target, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)`;
  2. `CaptureDepthScope depth; body();`
  3. при исключении: `cudaStreamEndCapture` (ошибку глотаем), если полученный граф ≠ target — `cudaGraphDestroy`; rethrow;
  4. успех: `CUDA_CHECK(cudaStreamEndCapture(stream, &captured))`; `captured != target` → `logic_error("capture did not return its target graph")`.
- `void trim_pools_on_device(int device)`:
  1. `CUDA_CHECK(cudaDeviceGraphMemTrim(device))`;
  2. если `cudaDevAttrMemoryPoolsSupported` — `cudaDeviceGetDefaultMemPool` + `cudaMemPoolTrimTo(pool, 0)`; `cudaErrorNotSupported` → сброс sticky; иначе `CUDA_CHECK`.

### Публичные свободные функции
- `void trim_device_mem_pools(Stream stream) noexcept` — `release_graphs_and_trim(stream, {})`.
- `void release_graphs_and_trim(Stream stream, const std::function<void()>& destroy_handles) noexcept`:
  1. `require_uncaptured(stream)`; `cudaGetDevice`;
  2. `memory_ledger().release_opaque(sync_setup, observe_memory, body, target)`, где body: `destroy_handles()` (если задан) + `trim_pools_on_device(device)`;
  3. при любом исключении — `memory_ledger().fail_cleanup("cuda::trim_device_mem_pools")`.

### `Graph`
- `~Graph()` → `reset()`. Move-ctor/move-assign — перенос всех полей через exchange/move (assign сначала `reset()`).
- **`static Graph create(Stream stream)`** (приватная фабрика): `require_uncaptured`; `last_stream_id_ = stream_id_of(stream)`; `ledger_ = memory_ledger().state()`; `device_ = cudaGetDevice`; `acquire(device, stream, "cudaGraphCreate", cudaGraphCreate(&graph_, 0))`.
- **`void capture(Stream stream, const std::function<void()>& body)`**: `next = create(stream)`; `record(stream, next.graph_, body)`; `release()` (освободить старое); `*this = move(next)`.
- **`void instantiate(Stream upload_stream = nullptr)`**:
  1. пустой граф → `logic_error`;
  2. `DeviceGuard guard(device_)`; `require_uncaptured(upload_stream)`;
  3. конструировать `next`: device, новый `done_event_` (disable timing), `last_stream_id_ = stream_id_of(upload_stream)`, `ledger_` (старый или текущий);
  4. попытка `cudaGraphInstantiateWithFlags(&next.exec_, graph_, cudaGraphInstantiateFlagUseNodePriority)` через `acquire`;
  5. **fallback**: при `Error` с кодом `cudaErrorNotSupported` и пустом exec — сброс sticky + perf-заметка `graph_node_priority_unsupported` + повторный `cudaGraphInstantiate(&next.exec_, graph_, 0)`;
  6. пустой exec после всего → `logic_error("CUDA returned an empty graph executable")`;
  7. `acquire(... "cudaGraphUpload", cudaGraphUpload(next.exec_, upload_stream))`;
  8. `next.arm_done_event(upload_stream)`; `release()`; `*this = move(next)`.
- **`void arm_done_event(Stream stream) const`**: `done_event_.record(stream)` + `event_armed_ = true`; при исключении — `drain_teardown(stream)` + `event_armed_ = false` + rethrow.
- **`void launch(Stream stream) const`**:
  1. пустой exec → `logic_error`;
  2. `DeviceGuard`; `require_uncaptured(stream)`; ленивый `done_event_`;
  3. `sid = stream_id_of(stream)`; если `event_armed_ && (sid == 0 || last_stream_id_ != sid)` — **сериализация**: `done_event_.wait(stream)` (предыдущий replay на другом стриме должен завершиться);
  4. **первый replay** (`!has_replayed_`): через `memory_ledger().opaque` — `cudaGraphLaunch`; `cudaErrorMemoryAllocation` → `Exhausted(device, "cudaGraphLaunch")`; успех → `has_replayed_ = true`; при `Exhausted` — если уже запустились (`launched`) — тоже пометить replay;
  5. **последующие replay**: прямой `CUDA_CHECK(cudaGraphLaunch(exec_, stream))` (без ledger-обвязки — горячий путь);
  6. `arm_done_event(stream)`; `last_stream_id_ = sid`.
- **`void destroy_handles()`**: если нет ни exec ни graph — выход; `DeviceGuard`; уничтожить exec (запомнить первую ошибку), затем graph; `has_replayed_ = false`; `check(first_err, ...)`.
- **`void release()`**:
  1. если нет дескрипторов — выход;
  2. `t_capture_depth > 0` → `logic_error("cannot release a graph during stream capture")`;
  3. `DeviceGuard`; lambda `destroy_handles` — уничтожить exec + graph с сбором первой ошибки в `exception_ptr` и rethrow;
  4. `admission::Ledger::release_opaque(ledger_, pre = [если event_armed && done_event → sync_setup(done_event) + disarm], observe_memory, destroy_handles, target)`;
  5. при исключении: `event_armed_ = false`; попытка `destroy_handles()` (исключения глотятся); rethrow;
  6. успех: `done_event_.reset()`, `last_stream_id_ = 0`, `event_armed_ = false`, `has_replayed_ = false`.
- `void reset() noexcept` — `release()` в try; при исключении — `admission::Ledger::fail_cleanup(ledger_, "CUDA graph release")`.

### `capture_switch` (CUDART ≥ 12080)
**`static Graph Graph::capture_switch(Stream capture_stream, Stream upload_stream, int branch_count, head, branch)`**:
1. `branch_count <= 0` → `invalid_argument`;
2. `result = create(capture_stream)`;
3. `cudaGraphConditionalHandleCreate(&handle, result.graph_, 0, 0)` через `acquire`;
4. `record(capture_stream, result.graph_, ...)`:
   - `head(capture_stream, handle)` — пользовательская «голова» (например, вычисление условия);
   - `cudaStreamGetCaptureInfo(capture_stream, &status, nullptr, &g, &deps, [&edges, &dep_count], &dep_count)` — сигнатура различается: CUDART ≥ 13000 добавляет `cudaGraphEdgeData** edges`;
   - `cudaGraphNodeParams params`: `type = cudaGraphNodeTypeConditional`, `conditional.handle = handle`, `conditional.type = cudaGraphCondTypeSwitch`, `conditional.size = branch_count`;
   - `cudaGraphAddNode(&node, g, deps, [edges,] dep_count, &params)` → `bodies = params.conditional.phGraph_out` (массив `branch_count` графов-тел);
   - `cudaStreamUpdateCaptureDependencies(capture_stream, &node, [nullptr,] 1, cudaStreamSetCaptureDependencies)`;
5. для каждой ветви `i`: `record(capture_stream, bodies[i], [&]{ branch(capture_stream, i); })` — тело ветви захватывается в свой подграф;
6. `result.instantiate(upload_stream)`; возврат.

Семантика: при replay устройство само выбирает ветвь по значению conditional-handle (записывается ядром внутри графа) — несколько режимовdecode в одном графе.

---

## src/cuda/vmm.cpp (343 строки)

Реализация reservoir'а и перераспределения VMM-чанков. Namespace `seppia::cuda`.

### `VmmReservoir`
- **`deposit(std::vector<VmmChunk> chunks) noexcept`** — под mutex: для каждого чанка: пустой/нулевой → пропуск; `max_bytes_ > 0 && chunk.bytes > max_bytes_` → `chunk.reset()` (утилизация) + пропуск; иначе `cached_bytes_ += bytes`, push в `pool_`. После цикла: если переполнен `max_bytes_` — `trim_locked(max_bytes_)`.
- **`acquire(int device, std::size_t target_bytes, std::size_t granularity_bytes)`**:
  1. нулевые параметры → пустой вектор;
  2. под mutex: `take_compatible(span(pool_), device, target_bytes, granularity_bytes, callback)` (вспомогательная функция из `mem/vmm_layout.h`: отбирает чанки, совместимые с устройством и granularity, пока не набрано `target_bytes`); callback: вычитает из `cached_bytes_` + move в `out`;
  3. `std::erase_if(pool_, пустые)`; возврат.
- `take_all()` — под mutex: `cached_bytes_ = 0`; `exchange(pool_, {})`.
- `trim_locked(target_bytes)` — с головы пула: до `cached_bytes_ <= target` — вычитать + `chunk.reset()`; затем `erase` префикса.
- `trim(target_bytes) noexcept` — под mutex: `before - after`.
- `clear()` — `trim(0)`.
- Геттеры `cached_bytes/chunk_count/max_bytes` — под mutex.

### `transfer_vmm(std::span<Heap* const> heaps, std::span<const VmmTarget> targets, std::vector<VmmChunk>& pool)`
Атомарное перераспределение чанков между кучами с полным откатом. `VmmTarget` (из `mem/vmm_layout.h`): `bytes` (целевой размер), `donated` (сколько чанков отдаётся в pool), `cold` (сколько байт «холодно» создаётся заново), `borrowed` (индексы чанков в pool, которые нужно забрать).

Алгоритм:
1. **Валидация плана** (по каждой куче `i`):
   - sizes совпадают, иначе `logic_error("incomplete VMM plan")`;
   - куча null или fallback: если при этом есть донат/cold/borrowed → `logic_error("unbacked VMM transfer")`; иначе пропуск;
   - `before[i] = heap->mapped_bytes()`; `capacity += t.donated`;
   - проверки инвариантов: `t.bytes <= reserved_bytes`, `t.bytes >= used_bytes`, гранулярность ненулевая, `t.cold % gran == 0`, `t.bytes % gran == 0`, знак изменения размера согласован с донатом/бороу (`(t.bytes < before) != (t.donated != 0)`, `(t.bytes > before) != (t.cold || borrowed не пусто)`), иначе `logic_error("invalid VMM transfer extent")`;
   - резерв подstage: `chunks[i].reserve(max(donated, borrowed.size() + cold/gran))`; `resize(borrowed.size())`; для cold-байтов — создать новые чанки `emplace_back(gran, device)`;
2. **Admission**: собрать уникальные device-ресурсы куч с cold-частью; `memory_ledger().verify(cold_resources)` (проверка квот до изменений);
3. **Фаза доноров**: `cached = pool.size()`; для каждой кучи с `t.donated > 0`: `tail = detach_tail_chunks(t.bytes, before - t.bytes)`; если `tail.size() != donated || mapped != t.bytes` — вернуть чанки обратно + `logic_error("VMM donor changed after planning")`; иначе переложить tail в `pool`;
4. **Фаза получателей**: для каждой кучи `bound`: stage-чанки: borowed-индексы → move из `pool.at(idx)`; `attach_tail_chunks(stage, false)` (без WDDM-sync); `record_wddm_device(device)`;
5. **Синхронизация WDDM**: для каждого записанного устройства — `detail::sync_wddm_device(dev)`;
6. **Финальная проверка**: у каждой живой кучи `mapped_bytes == t.bytes`, иначе `logic_error("VMM transfer extent mismatch")`;
7. **Откат (catch ...)**:
   - для каждой кучи с `bound`-индексом и выросшей картой: `detach_tail_chunks(before, mapped - before)` → stage; borowed-чанки вернуть в `pool.at(borrowed[j])`;
   - для куч, у которых карта уменьшилась: вернуть донатные чанки из `pool` (cursor от `cached`) + `attach_tail_chunks`;
   - если хоть что-то не сошлось (`mapped != before`) → `rollback_err = logic_error("VMM transfer rollback failed")`;
   - повторная WDDM-синхронизация затронутых устройств;
   - `pool.resize(min(pool.size(), cached))` + erase пустых;
   - при `Exhausted` внутри отката — `logic_error("could not restore VMM donor backing")`;
   - rethrow исходного исключения (или rollback_err).

### `vmm_grow_elastic(Heap& heap, target_bytes, VmmReservoir* reservoir, chunk_bytes)`
1. `prev_mapped = heap.mapped_bytes()`; `target <= prev_mapped` → выход;
2. **Путь reservoir** (не fallback, карта есть, gran > 0, target ≤ reserved): `aligned_target = align_up(target, gran)`; `need = aligned_target - mapped`; `warm = reservoir->acquire(device, need, gran)`; если непусто — `heap.attach_tail_chunks(warm)`; при исключении — `reservoir->deposit(move(warm))` + rethrow;
3. если всё ещё нужно: `heap.grow(target, chunk_bytes)`; при `Exhausted`: если reservoir пуст — rethrow; иначе `reservoir->clear()` + повторный `grow`;
4. при любом исключении: если карта выросла выше `prev_mapped` — вернуть хвост в reservoir (`deposit(detach_tail_chunks(prev_mapped, delta))`) либо `heap.shrink(prev_mapped)`; вложенные исключения глотаются (последняя попытка shrink); rethrow.

### `vmm_shrink_elastic(Heap& heap, target_bytes, Stream drain_stream, VmmReservoir* reservoir)`
1. `before = mapped`; `floor_bytes = max(target, heap.used_bytes())` (нельзя ужать ниже используемого);
2. fallback или `before <= floor` → 0;
3. если `drain_stream != null` — `sync_setup(drain_stream)` (дождаться работ, использующих память);
4. если reservoir задан и карта есть: `detached = detach_tail_chunks(floor, before - floor)`; непусто → `reservoir->deposit(move(detached))`; возврат `before - mapped`;
5. иначе `heap.shrink(floor)`; возврат дельты.

### `grow_vmm_plane(Heap& heap, total_bytes, floor_bytes, is_elastic, elastic_chunk_bytes)`
Рост «плоскости» с гарантией пола:
1. `total == 0` → 0;
2. `heap.reserve(total_bytes)`;
3. fallback → `heap.grow(total, total)`; возврат 2 MiB (условная единица «шаг»);
4. `gran`; `aligned_total = align_up(total, gran)`;
5. **неэластично или пол ≥ aligned_total**: `heap.grow(aligned_total, aligned_total, false)`; возврат `gran`;
6. **эластично**: `want_tail = elastic_chunk > 0 ? align_up(min(elastic_chunk, aligned_total), gran) : (aligned_total/4 >= gran ? 4*gran : aligned_total)`; `tail_chunk = clamp(want_tail, gran, aligned_total)`; `floor_handle_bytes = (floor / tail_chunk) * tail_chunk`;
7. попытка: если пол > 0 — `heap.grow(floor_handle, floor_handle, false)` (жёсткая часть); затем если `aligned_total > mapped` — `heap.grow(aligned_total, tail_chunk, true)` (эластичный хвост);
8. при исключении: если карта выросла — сброс sticky + `heap.shrink(prev_mapped)` (при ошибке — `memory_ledger().fail_cleanup("grow_vmm_plane rollback")`); rethrow;
9. возврат `tail_chunk`.

---

## src/cuda/nvml.cpp (287 строк)

Реализация NVML-клиента. Namespace `seppia::cuda`.

### Анонимный namespace
- `template <class Fn, class... Args> NvmlReturn invoke_nvml_seh(Fn fn, bool* faulted_out, Args... args) noexcept` — упаковка `(fn, args)` в `CallBox` + `std::tuple`; thunk-лямбда `+[](void* p)` разворачивает через `std::apply`; вызов через `os::invoke_seh_guarded(thunk, &box, faulted_out, k_nvml_err_gpu_is_lost)` — на Windows это `__try/__except (EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR)`; при сбое возвращает код `GPU_IS_LOST (15)` и ставит `*faulted_out = true`.
- `template <class Fn> bool load_sym(void* lib, Fn& fn, const char* symbol) noexcept` — `dlsym`/`GetProcAddress` + приведение типа; true если найдено.

### `NvmlOps NvmlClient::load_system_ops() noexcept`
1. `os::load_nvml_library()` (см. proc.cpp: `libnvidia-ml.so.1` / `nvml.dll` / ProgramFiles-путь); null → пустые ops;
2. загрузка символов с **fallback-цепочками версий**:
   - init: `nvmlInit_v2` → `nvmlInit` (нет init → пустые ops);
   - device_count: `nvmlDeviceGetCount_v2` → `nvmlDeviceGetCount`;
   - device_by_index: `nvmlDeviceGetHandleByIndex_v2` → без суффикса;
   - device_by_uuid: `nvmlDeviceGetHandleByUUID`;
   - device_by_pci: `nvmlDeviceGetHandleByPciBusId_v2` → без суффикса;
   - memory_info: `nvmlDeviceGetMemoryInfo`;
   - compute_running_processes: `..._v3` → `..._v2`;
   - graphics_running_processes: `..._v3` → `..._v2`;
   - utilization_rates / power_usage / temperature / total_ecc_errors / clocks_throttle_reasons: одноимённые;
   - power_limit: `nvmlDeviceGetEnforcedPowerLimit` → `nvmlDeviceGetPowerManagementLimit`.

### `NvmlClient::NvmlClient(NvmlOps ops, bool notify_telemetry)`
1. копировать ops; если `ops.init == nullptr` — клиент «не инициализирован» (`init_ok_ = false`);
2. иначе `invoke_nvml_seh(init)`: SEH-сбой или TDR-статус → `trip_fault_latch(rc, seh_fault)` + выход; иначе `init_ok_ = (rc == success)`.

### `void trip_fault_latch(NvmlReturn status, bool seh_fault) const noexcept`
1. `fault_status_.store(status, release)`;
2. `faulted_.exchange(true, acq_rel)` — если уже сработано → выход (один раз логируем);
3. если не `notify_telemetry_` → выход;
4. текст: SEH → «access violation in nvml.dll (TDR); NVML disabled»; иначе → «NVML GPU lost/reset (status N); NVML disabled»;
5. `log::warn("nvml: " + detail)` + `perf::state().note("nvml_tdr_fault", detail)` (исключения глотятся).

### `template <class Fn, class... Args> NvmlReturn guard_call(Fn fn, Args... args) const noexcept`
1. `faulted_` (acquire) → вернуть `k_nvml_err_gpu_is_lost` (15);
2. `!init_ok_ || fn == nullptr` → `k_nvml_err_not_supported` (3);
3. `invoke_nvml_seh(fn, &seh_fault, args...)`;
4. SEH/TDR → `trip_fault_latch` + вернуть 15; иначе — код NVML.

### Методы-обёртки (все через `guard_call`)
`device_count`, `device_by_index`, `device_by_uuid`, `device_by_pci`, `memory_info`, `compute_running_processes`, `graphics_running_processes`, `utilization_rates`, `power_usage`, `power_limit`, `temperature`, `total_ecc_errors`, `clocks_throttle_reasons`.

### `note_unavailable(NvmlReturn status) const noexcept`
Если нет telemetry-уведомлений или статус — TDR → выход; `unavailable_noted_.exchange(true)` — однократно; perf-заметка `nvml_unavailable` с текстом «NVML query unavailable (status N)».

### `NvmlDevice lookup_device(pci_bus_id, uuid, index, allow_index_fallback) const noexcept`
Приоритетный поиск:
1. не ready → nullptr;
2. PCI BDF (не пустой, есть ops) → `device_by_pci`; успех → возврат; faulted → nullptr;
3. UUID → `device_by_uuid`; аналогично;
4. index-fallback (если разрешён и есть ops) → `device_by_index`;
5. если последний статус неудачен (не success) — `note_unavailable`; возврат nullptr.

### `std::optional<std::size_t> process_usage_bytes(dev, pid, min_owned_bytes) const`
Сумма/максимум памяти процесса на устройстве:
1. нет ни compute-, ни graphics-процессных ops → nullopt;
2. `k_used_memory_na = ULLONG_MAX` (маркер «NVDA не знает»);
3. лямбда `scan_list(query_fn, is_compute)`:
   - до `k_max_attempts = 8` попыток: `query_fn(&count, entries.data())`;
   - `insufficient_size`: если `count <= entries.size()` или `count > 65536` (кап) или попытки кончились — `note_unavailable` + выход; иначе `entries.resize(count)` + повтор;
   - прочая ошибка статуса — `note_unavailable` + выход;
   - `count > entries.size()` при успехе — аномалия → `note_unavailable(unknown)` + выход; иначе `resize(count)` + break;
   - обход записей: пропуск `used_gpu_memory == NA`; для compute-списков — `++compute_valid_count`, `single_compute_usage = bytes`; при совпадении pid — `max_usage = max(max_usage, bytes)`;
4. скан compute-списка (если есть), затем graphics-списка (если есть);
5. faulted → nullopt;
6. **эвристика «нашего» процесса**: если `max_usage` пуст, но `min_owned_bytes > 0` и ровно один compute-процесс с usage ≥ `min_owned_bytes` — вернуть его usage (случай, когда NVML не видит pid процесса-владельца, но процесс один и большой);
7. иначе `max_usage` (nullopt если не найдено).

### Синглтон
`const NvmlClient& nvml_client() noexcept` — function-local static: `NvmlClient(load_system_ops(), /*notify_telemetry=*/true)`.

---

## src/cuda/heap.cpp (816 строк)

Реализация VMM-кучи (см. `heap.h`). Namespace `seppia::cuda`.

### Статические утверждения и счётчики
- `static_assert`: `CUDA_SUCCESS == 0`, `CUDA_ERROR_OUT_OF_MEMORY == 2`, `CUDA_ERROR_OPERATING_SYSTEM == 304`, `CUDA_ERROR_NOT_SUPPORTED == 801` (Driver API коды — согласованы с runtime).
- `std::atomic<uint64_t> g_wddm_sync_count{0}` — счётчик WDDM-синхронизаций.

### Анонимный namespace — загрузка Driver API
- `bool probe_wddm_device(int device) noexcept`:
  - `device < 0` → `os::is_wddm_host()`;
  - атрибут `cudaDevAttrIntegrated` неудачен → `os::is_wddm_host()`;
  - integrated → false (UMA не WDDM-сценарий);
  - WSL → true; не-Windows → false;
  - Windows: атрибут `cudaDevAttrTccDriver` (ошибка → true); WDDM = `tcc == 0` (TCC-режим — не WDDM).
- Константы: `k_fallback_granularity_bytes = 256`; `k_fallback_slab_bytes = 16 MiB`; `k_max_cached_devices = 64`.
- `struct DriverApi` — 12 функций Driver API: `init`, `get_error_name`, `device_get`, `device_get_attribute`, `mem_create`, `mem_map`, `mem_release`, `mem_set_access`, `mem_unmap`, `mem_address_free`, `mem_get_granularity`, `mem_address_reserve` (все `CUresult(CUDAAPI*)(...)`, по умолчанию nullptr).
- `struct DriverLoad { DriverApi api; const char* missing_sym; bool lib_missing; bool loaded; }`.
- `const DriverLoad& load_driver() noexcept` — function-local static: `os::open_cuda_driver_library()`; при отсутствии — `lib_missing`; загрузка символов по порядку: `cuInit`, `cuGetErrorName`, `cuDeviceGet`, `cuDeviceGetAttribute`, `cuMemCreate`, `cuMemMap`, `cuMemRelease`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemAddressFree`, `cuMemGetAllocationGranularity`, `cuMemAddressReserve`; первый отсутствующий → `missing_sym` + ранний выход; успех → `loaded = true`.
- `const DriverApi& driver()` — если loaded → api; иначе `runtime_error` («cannot load CUDA driver library» / «missing driver symbol X»).
- `void check_driver(CUresult result, const char* what, bool force_fatal = false)` — при `CUDA_SUCCESS` — выход; иначе `cuGetErrorName(result)` + `cuda::check_driver((int)result, name, "cuda::Heap: <what>", force_fatal)`.
- `CUmemAllocationProp make_prop(int device) noexcept` — `type = CU_MEM_ALLOCATION_TYPE_PINNED`, `location = {CU_MEM_LOCATION_TYPE_DEVICE, device}`.
- `void set_access_range(int device, uintptr_t address, size_t bytes)` — `bytes == 0` → выход; `CUmemAccessDesc{location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}` + `cuMemSetAccess(ptr, bytes, &access, 1)` через `check_driver`.
- `std::size_t fallback_padded_bytes(bytes, align_bytes)` — `pad = align > 256 ? align : 0`; переполнение → `bad_alloc`; возврат `bytes + pad`.
- `std::size_t probe_vmm(int device)` — детект поддержки VMM:
  1. `cudaGetDeviceCount`; `device >= count` → `invalid_argument("invalid CUDA device")`;
  2. `cuInit(0)`, `cuDeviceGet(&dev, device)`;
  3. атрибут `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`: не поддержан → 0;
  4. `cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)`; `gran == 0` → runtime_error; возврат `gran`.

### `namespace detail`
- `bool is_wddm_device(int device) noexcept` — кэш на 64 устройства: `atomic<int8_t>` (0 = неизвестно, 1 = WDDM, -1 = не WDDM); вне диапазона — прямой `probe_wddm_device`; внутри: acquire-load → кэш; иначе probe + release-store.
- `void sync_wddm_device(int device)` — `DeviceGuard` + `cuda::sync_setup(nullptr)` (полная синхронизация дефолтного стрима — на WDDM освобождение VMM-ресурсов требует завершённой активности) + инкремент счётчика.
- `uint64_t wddm_sync_count() noexcept` — тест-хук.

### Свободные функции
- `choose_default_reserve_bytes(total, min)` — `max(total, min)` (резерв = весь VRAM по умолчанию).
- `next_reserve_retry_bytes(current, floor, gran)` — при неудаче `cuMemAddressReserve`: `halved = align_up(current/2, gran)`; `next = halved < current ? max(floor, halved) : floor`; если `next < current` — возврат, иначе 0 (дальше не снижаться).
- `vmm_granularity_bytes(device)` — `-1` → `cudaGetDevice`; кэш на 64 устройств (`atomic<size_t>`, relaxed); при промахе — `probe_vmm`.

### `VmmChunk`
- **ctor `(size, id)`**: `DeviceGuard`; `prop = make_prop(id)`; **admission**: `memory_ledger().reserve({{device-resource, size}})` → `grant_`; `grant_.back(allocate, rollback)`:
  - allocate: `cuMemCreate(&allocation, bytes, &prop, 0)`; при `CUDA_ERROR_OPERATING_SYSTEM` — проверка здоровья устройства; `classify_vmm_error`: exhausted → `Exhausted(resource, "cuMemCreate")`; иначе `check_driver(result, "cuMemCreate", force_fatal = (result == 304))`;
  - rollback: `cuMemRelease(allocation)`.
- `map_only(address)` — валидация (`address_`/`address`/`handle`); `cuMemMap(address, bytes, 0, handle, 0)`; `address_ = address`.
- `unmap()` — `cuMemUnmap(address_, bytes)`; `address_ = 0`.
- `drop()` — `NothrowDeviceGuard`; если отображён — `unmap()` (исключение запоминается, адрес обнуляется); `cuMemRelease(exchange(handle, 0))`; rethrow отложенной ошибки unmap.
- `release()` — `grant_.release([this]{ drop(); })` (освобождение через ledger-grant).
- `~VmmChunk()` → `reset()`. Move-assign — reset + exchange всех полей.
- `reset() noexcept` — если handle: `grant_.teardown(drop)`; обнуление всех полей.

### `Heap`
- `make_fallback()` → `Heap(true)` (force_fallback).
- `~Heap()` → `release()`. Move-ctor/move-assign — перенос всех полей (assign сначала `release()`).
- **`void enter_fallback()`** — `is_fallback_ = true`; `granularity_bytes_ = 256`; однократная perf-заметка `vmm_fallback` («cuda: VMM unavailable; using cudaMalloc fallback»).
- **`void reserve(bytes)`**:
  1. 0 → `invalid_argument`; уже зарезервировано: `bytes <= reserved` → выход; иначе `logic_error("already reserved with smaller VA range")`; fallback-слабы уже есть → `logic_error`;
  2. `cudaGetDevice(&device_)`; `gran = force_fallback ? 0 : vmm_granularity_bytes(device_)`;
  3. `gran == 0` → fallback-путь: `contiguous_ = DeviceBuffer(bytes)`; `base_ = data()`; `reserved_bytes_ = bytes`; `mapped_bytes_ = 0`; `enter_fallback()`; возврат;
  4. иначе: проверка переполнения `align_up`; `cuMemAddressReserve(&ptr, aligned, 0, 0, 0)`; `ledger_ = memory_ledger().state()`; `granularity_bytes_ = gran`; `reserved_bytes_ = aligned`; `base_ = ptr`.
- **`void ensure_reserved(min_bytes)`** — ленивый резерв для bump-аллокации:
  1. уже есть база (или fallback уже нотифицирован) → выход;
  2. `cudaGetDevice`; `gran` (0 если force/is_fallback);
  3. `gran == 0` → `enter_fallback()`; возврат;
  4. `total = device_vram_info(device).total_bytes`; `floor = align_up(max(min_bytes, gran), gran)`; `desired = min(choose_default_reserve_bytes(total, min_bytes), max_alignable)`; `target = align_up(max(desired, floor), gran)`;
  5. цикл `cuMemAddressReserve`: успех → зафиксировать состояние; `CUDA_ERROR_OUT_OF_MEMORY` → `next_reserve_retry_bytes` (снижение target); иная ошибка или исчерпание попыток → `check_driver` (бросит).
- **`void grow(target_bytes, chunk_bytes = 0, is_elastic = true)`**:
  1. 0 → выход; `ensure_reserved(target)`;
  2. **fallback**: слабы уже есть → `logic_error("unsupported after fallback slab alloc")`; нет базы → `reserve(target)`; `target > reserved` → `bad_alloc`; иначе `mapped_bytes_ = max(mapped, target)`; возврат;
  3. `target > reserved` → `bad_alloc`; `aligned_target = align_up(target, gran)`; `aligned <= mapped` → выход;
  4. `remain = aligned_target - mapped`; `wddm = detail::is_wddm_device(device_)`; `step = choose_vmm_grow_step_bytes(remain, chunk_bytes, gran, wddm, is_elastic)`;
  5. `extra_chunks = ceil_div(remain, step)`; reserve ёмкости векторов;
  6. `DeviceGuard`; цикл: `delta = min(step, aligned - mapped)`; `VmmChunk chunk(delta, device_)` (admission + cuMemCreate); `chunk.map_only(base + mapped)`; push в `handles_`/`chunk_bytes_`; `mapped += delta`;
  7. `set_access_range(device, base + start_offset, mapped - start_offset)`; `access_granted = true`; если WDDM — `sync_wddm_device`;
  8. при исключении: `unmap_from(prev_chunks, access_granted)` + rethrow.
- **`void shrink(target_bytes)`** — fallback/пусто → выход; `keep_bytes = max(target, used_bytes_)`; подсчёт `keep_chunks` (префикс-сумма чанков ≥ keep_bytes); `unmap_from(keep_chunks)`.
- **`void unmap_from(keep_chunks, sync_device = true)`** — `DeviceGuard`; если `sync_device` — **`cudaDeviceSynchronize()`** (помечено `perf-lint-ok: cold VMM teardown before cuMemUnmap`) + `CUDA_CHECK`; затем цикл: `handles_.back().release()` (unmap + cuMemRelease + grant-release), вычесть из `mapped_bytes_`, pop_back обоих векторов.
- **`std::vector<VmmChunk> detach_tail_chunks(min_keep_bytes, max_detach_bytes)`**:
  1. fallback/пусто/`max_detach == 0` → пустой вектор;
  2. `keep_floor = max(used_bytes_, min_keep_bytes)`; с хвоста: пока `rem_mapped >= cb && rem_mapped - cb >= keep_floor && cb <= max_detach - detach_bytes` — накапливать;
  3. если detach-кандидатов нет → вернуть пустой вектор;
  4. `DeviceGuard`; цикл: `handles_.back().unmap()` (только unmap, дескриптор сохраняется); move в `detached`; обновить счётчики;
  5. при исключении: развернуть `detached` и `attach_tail_chunks(detached)` (откат) + rethrow;
  6. `reverse(detached)` (порядок хвост→голова → естественный) + возврат.
- **`attach_tail_chunks(vector<VmmChunk>& chunks, bool sync_wddm = true)`** (+ rvalue-перегрузка):
  1. пусто → выход; fallback → `logic_error`; нет VA-резерва → `logic_error`;
  2. валидация каждого чанка: handle != 0; устройство совпадает; `bytes > 0 && bytes % gran == 0`; переполнение суммы → `bad_alloc`;
  3. `total_add > reserved - mapped` → `bad_alloc`;
  4. `DeviceGuard`; для каждого чанка: `map_only(base + cursor)`; `set_access_range` на весь добавленный диапазон; если `sync_wddm && is_wddm_device` — `sync_wddm_device`;
  5. при исключении: unmap уже отображённых (исключения глотаются) + rethrow;
  6. успех: push чанков в векторы; `chunks.clear()`; `mapped_bytes_ = cursor`.
- `trim()` — `shrink(used_bytes_)`.
- **`void release() noexcept`**:
  1. `NothrowDeviceGuard`; сброс parked-состояния;
  2. fallback: `contiguous_.reset()`; `slabs_.clear()`; `is_fallback_ = force_fallback_`; `fallback_noted_ = false`;
  3. VMM: `skip_sync = is_fatal_error(cudaPeekAtLastError())`; попытка `unmap_from(0, !skip_sync)`; при исключении — повтор `unmap_from(0, false)`, при неудаче — просто очистить векторы; затем `cuMemAddressFree(base_, reserved_bytes_)`;
  4. при наличии ошибки: `Ledger::fail_cleanup(ledger_, what)` + очистить векторы;
  5. обнулить все поля (`base_ = 0` и т.д.).
- **`void* fallback_slab_alloc(bytes, align_bytes)`** — обход слабов **в обратном порядке** (сначала свежие): найти слаб, где `align_up(base + used, align) + bytes <= capacity`; обновить счётчики; если не нашлось — новый слаб `max(fallback_padded_bytes(bytes, align), 16 MiB)` через `DeviceBuffer`; обновить `mapped_bytes_`/`used_bytes_`; возврат выровненный указатель.
- **`void* bump_alloc(bytes, align_bytes, commit, op)`** — ядро аллокации:
  1. `bytes == 0` → `invalid_argument`; `align` не степень двойки → `invalid_argument`;
  2. `aligned_used = used == 0 ? 0 : align_up(used, align)`; переполнение → `bad_alloc`;
  3. `ensure_reserved(aligned_used + bytes)`;
  4. fallback: если `base_ == 0 && commit` → `fallback_slab_alloc`; если `base_ == 0` → `reserve(padded bytes)`;
  5. `cur = base_ + used`; `aligned = align_up(cur, align)`; переполнение → `bad_alloc`; `offset = aligned - base_`; выход заreserved → `bad_alloc`;
  6. `end = offset + bytes`; если `commit && end > mapped` → `grow(end, end - mapped, false)`;
  7. `used_bytes_ = end`; возврат `base_ + offset`.
- `alloc(bytes, align)` → `bump_alloc(..., commit = true, "alloc")`; `reserve_slice(...)` → `commit = false, "reserve_slice"` (резерв VA без маппинга).
- **Парковка в RAM** (только Linux без WSL, не fallback, карта есть — `can_park_to_host`):
  - `park_to_host(stream, ram_floor_bytes)`:
    1. уже parked → true; нельзя → false; `mapped == 0` → пометить parked + true;
    2. `refresh_host_memory()`; проверка `available_ram_above_floor(...) >= mapped_bytes_` (иначе false);
    3. `PinnedHost::unpinned(mapped_bytes_)` (Exhausted → false);
    4. `DeviceGuard`; `cudaMemcpyAsync(host.data(), base(), saved, D2H, stream)` + `cuda::sync_setup(stream)`; флаг `dma_started`;
    5. `unmap_from(0)` (освободить VRAM); при исключении — `drain_teardown(stream)` + rethrow;
    6. сохранить `parked_host_`, `parked_bytes_`, `parked_chunk_bytes_`, `is_parked_ = true`.
  - `restore_from_host(stream)`:
    1. не parked → true; `parked_bytes_ == 0` → снять флаг + true;
    2. инварианты (parked_host_/base_/не fallback/mapped == 0) иначе `logic_error`;
    3. лямбда `rollback_mapped` — drain + `unmap_from(0, !fatal)`;
    4. восстановление чанков: для каждого `delta` из `parked_chunk_bytes_`: `grow(mapped + delta, delta)`;
    5. `cudaMemcpyAsync(base(), parked_host_.data(), parked, H2D, stream)` + sync;
    6. `admission::Exhausted` → rollback + false; иное исключение → rollback + rethrow;
    7. успех: сброс parked-состояния, `is_parked_ = false`, true.


---

## src/cuda/uploader.cpp (730 строк)

Реализация `Uploader` (см. `uploader.h`). Namespace `seppia::cuda`.

### Анонимный namespace
- `k_conv_staging_headroom_bytes = 64 MiB` — обязательный запас RAM для oversized-конверсий.
- `struct AlignedStagingGuard` — RAII-буфер `os::alloc_aligned(bytes, align)` / `free_aligned`.
- **`struct ExecSlotSync`** — синхронизация двойного bounce-буфера по устройствам:
  - поля: `vector<DeviceStream> devices`; `unordered_map<int, size_t> dev_to_idx`; `vector<array<Event, k_bounce_count>> events` (по event на устройство на слот); `array<vector<bool>, k_bounce_count> in_flight` (какой слот «занят» на каком устройстве); `vector<bool> stream_dirty`; `int slot = 0` (текущий слот, чередуется 0↔1);
  - ctor: валидация уникальности `device_id` (`invalid_argument("duplicate device_id")`); для каждого устройства — `DeviceGuard` + создание `k_bounce_count` событий (`cudaEventDisableTiming`);
  - dtor: для «грязных» стримов — `drain_teardown(stream)`; для in-flight слотов — `drain_teardown(event)`;
  - `index_of(dev_id)` — индекс устройства (`invalid_argument("missing device_id")` если нет);
  - `wait_slot(s)` — для каждого устройства с `in_flight[s][d]`: `sync_stage(events[d][s])` + сброс флага;
  - `record_slot(s, touched)` — для каждого затронутого устройства: `events[d][s].record(stream)` + `in_flight[s][d] = true` (при исключении — drain стрима + rethrow); если был хоть один — `slot ^= 1` (чередование слотов);
  - `drain_all_streams()` — `sync_setup(stream)` для всех + сброс всех in_flight-флагов.

### Конструктор / деструктор
- `Uploader(bounce_bytes, reader_threads)`: `bounce_bytes_ = max(bounce_bytes, k_min_chunk_bytes)`; `threads_ = clamp(reader_threads, 1, 32)`; ограничение `effective_cpu_count()`; при `threads_ > 1` — запуск `threads_ - 1` воркеров (`worker_loop(t)`); при исключении запуска — `stop_workers()`, `threads_ = 1`, perf-заметка `uploader_unpinned` («worker_thread_failed»).
- `~Uploader()`: `stop_workers()`; `release_gpu()`; освобождение `host_bounce_` (`os::free_host`).

### `bool ensure_gpu()`
Ленивая инициализация pinned-bounce:
1. однократно (`gpu_init_attempted_`);
2. `alloc_bytes = bounce_bytes_ + 2 * k_direct_align_bytes` (запас на direct-I/O-выравнивание);
3. проверка хост-RAM: `2 * alloc_bytes > avail` или `k_headroom_bytes (512 MiB) > avail - 2*alloc_bytes` → fail «low_host_ram» (без очистки);
4. создание двух `PinnedHost(alloc_bytes, k_headroom_bytes)`; неподтверждённый pin или исключение → fail «pinned_alloc_failed» + `clear_gpu_buffers()`;
5. успех → `ready_ = true`.

### `std::byte* ensure_host_bounce()`
Ленивый pageable-резерв: `max(bounce_bytes_, k_host_bounce_bytes (16 MiB)) + 2*4096` через `os::alloc_host`.

### `run_copy` / `run_direct` / `run_cached`
Тонкие обёртки, формирующие `Job` и вызывающие `run_job`.

### `FilePlan plan_read(file, file_off, bytes) noexcept`
Эвристика канала чтения:
1. нет файла/пусто → `{copy_warm, 0, false}`;
2. `prefers_cached_read() && prefers_cached_read_cold()` → `read_cached`;
3. `is_cached(file_off, bytes)` → `read_cached` (если prefers_cached_read) или `copy_warm` (mmap уже тёплый);
4. `prefers_cached_read_cold()` → `read_cached`;
5. `align = direct_align_bytes()`; если `0 < align <= 4096` и степень двойки → `read_direct` с этим align, `is_cold = true`;
6. иначе → `read_cached`/`copy_warm` по `prefers_cached_read()`, `is_cold = true`.

### `FillResult fill_from_file(dst, file, span_start, span_bytes, plan, release_pages)`
- `read_direct`: `aligned_off = span_start & ~(align-1)`; `read_len = align_up((span_start - aligned_off) + span_bytes, align)`; `run_direct`; если `direct_align_bytes()` вдруг стал 0 (отвалился на лету) — `fell_back_buffered = true` + perf-заметка `loader_buffered_io/direct_io_unavailable` + `advise_dontneed`; иначе `used_direct = true`;
- `read_cached` → `run_cached`; иначе `copy_warm` → `run_copy(dst, file->data() + span_start, span_bytes)`;
- `base_off = span_start` (или aligned_off для direct); `plan.is_cold` → `fell_back_buffered = true` + та же заметка + dontneed.

### `LoadPlanResult execute(const CompiledLoadPlan&, span<const DeviceStream>, release_pages, release_staging_after)`
Главный путь загрузки:
1. `perf::Range("uploader::execute")`; замер времени `t0`;
2. **детект device-работы**: любой `primary_items`/`host_src_items` с `dst_kind == device` или любой `reuse_copies` не-host_to_host;
3. **чисто host-путь**: дедупликация `device_streams` (дубликат → `invalid_argument`); `load::execute_host(compiled, threads_, release_pages)`; заполнение результата; возврат;
4. **device-путь**:
   - `ExecSlotSync sync(device_streams)`; валидация: все упоминаемые устройства присутствуют в `device_streams` (через `index_of`);
   - `pinned_ok = ensure_gpu()`; `cap_bytes = pinned_ok ? bounce_bytes_ : max(bounce_bytes_, 16 MiB)`;
   - лямбды: `acquire_buf()` (pinned: `wait_slot(slot)` + данные слота; иначе host-bounce); `commit_slot(touched)` (pinned: `record_slot`; иначе `sync_setup` по грязным стримам); `h2d_async(dev, dst, src, bytes, touched)` (`cudaMemcpyAsync` H2D + mark_dirty); `stage_device_conv_and_copy(dev, dst, src, bytes, conv_fn)`:
     - если `bytes <= cap_bytes`: конвертировать прямо в слот-буфер → h2d → commit;
     - иначе: проверка `os::has_ram_headroom(bytes, 64 MiB)` (иначе runtime_error); `AlignedStagingGuard tmp(bytes, 4096)`; `conv_fn(tmp, src)`; затем чанками по `cap_bytes`: copy в слот → h2d → commit;
5. **обход `host_src_items`**: host-приёмники — conv или copy; device с conv — `stage_device_conv_and_copy`; device без conv — чанками по cap через слот;
6. **обход `spans`** (слитые диапазоны файла):
   - если `direct.aligned_bytes > cap_bytes` (span не влезает в слот) — поочерёдная обработка элементов:
     - без conv: чанками по cap: `plan_read` → `fill_from_file` в слот → `src_ptr = slot_buf + (file_offset - base_off)` → host-копия или h2d+commit;
     - с conv: `align_direct_window` для элемента; проверка RAM-headroom; `AlignedStagingGuard raw_buf(aligned_bytes)`; `fill_from_file` в raw; затем conv (host) или `stage_device_conv_and_copy` (device);
   - иначе (влезает): `plan_read` + `fill_from_file` в слот один раз; по элементам: host → conv/copy; device без conv → `h2d_async` (накопление `touched`); device с conv → отложить (`deferred_dev_convs`);
   - если есть отложенные conv: **сохранить raw-копии** элементов в отдельные векторы байт (слот может быть переиспользован), затем `commit_slot`, затем по каждому — `stage_device_conv_and_copy`; иначе — `commit_slot`;
7. `sync.drain_all_streams()`;
8. вызов `after_reads_hooks`;
9. **обход `reuse_copies`**: host_to_host — conv/copy; host_to_device — conv-путь или прямой `cudaMemcpyAsync`; device_to_device — `cudaMemcpyAsync(D2D)` при равных устройствах или `cudaMemcpyPeerAsync` между устройствами;
10. повторный `drain_all_streams()`; `release_staging_after` → `release_gpu()`; замер времени; возврат.

### `execute(const LoadPlan&, Stream, int device_id, ...)`
Компиляция плана (`plan.compile(k_coalesce_gap_bytes, bounce_bytes_, k_direct_align_bytes)`) + вызов основной версии с одним `DeviceStream`.

### `UploadStats upload(span<const UploadSlice>, Stream)`
Построение `LoadPlan` из слайсов (`add_device` с `host_src`); валидация (null dst → invalid_argument; нет файла и host_src → invalid_argument); пустой план → пустая статистика; иначе `execute(..., release_pages = false, release_staging_after = false).upload`.

### `read_host` / `read_host_batch`
Чтение в host-память: построение `LoadPlan` с `add_host`; компиляция с `k_host_bounce_bytes`; `load::execute_host(compiled, threads_, release_pages = false)`.

### Параллельное исполнение
- `run_slice(j, tid, nthreads)`:
  - `read_direct`: юниты = `bytes / align`; границы `begin = ((units*t)/nt)*align`, `end = (t == nt-1) ? bytes : ((units*(t+1))/nt)*align`; `file->read_direct(file_off + begin, dst + begin, end - begin)`;
  - прочее: юниты по 64 байт (`k_line` — кэш-линия); аналогичные границы; `read_cached` или `os::copy_stream`;
- `run_job(job)`:
  - 0 байт → выход; порог параллелизма: `copy_warm` → 4 MiB, чтение → 256 KiB; мало работы или нет воркеров → `run_slice(job, 0, 1)`;
  - иначе: под mutex — `job_ = job`, `job_err_ = null`, `pending_ = threads_ - 1`, `++gen_`; `cv_.notify_all()`; главный поток выполняет свой слайс (исключение → `main_err`); ожидание `done_cv_` пока `pending_ == 0`; rethrow main/worker ошибки;
- `worker_loop(tid)`: цикл — ожидание `gen_ != seen` (или `stop_`); выполнение `run_slice(j, tid, threads_)`; сохранение первой ошибки; декремент `pending_`; при нуле — `done_cv_.notify_one()`;
- `stop_workers()`: `stop_ = true` под mutex + notify + join всех.

### Прочее
- `drain() noexcept` — пустая (все работы синхронны внутри execute);
- `clear_gpu_buffers()` — reset всех bounce-буферов + `ready_ = false`;
- `release_gpu()` — clear + `gpu_init_attempted_ = false` (позволяет повторную инициализацию после освобождения памяти).

---

# ЧАСТЬ III. `include/seppia/` — публичные заголовки

Публичный API движка (то, что видит внешний код и тесты). Версионирование через `inline namespace v084`.

---

## include/seppia/admission.h (57 строк)

Реестр-адмиссия ресурсов (VRAM, RAM, pin-квота и т.д.). Namespace `seppia::admission::v084`.

### `enum class ResourceKind : uint8_t`
`device, process, ram, pageable, file, commit, cgroup, pin, disk, descriptors, address, graph_keys` — 12 видов учитываемых ресурсов.

### `struct Resource`
- `ResourceKind kind = device; int id = 0;` — тип + идентификатор (для device — номер устройства);
- `operator==` — default.

### `struct Shortfall`
- `std::size_t physical_shortfall_bytes` — нехватка «физически» (свободных байт меньше запроса);
- `std::size_t ownership_shortfall_bytes` — нехватка «по владению» (превышен лимит/квота владельца).

### `struct Account` — учёт одного ресурса
Поля: `free_bytes`, `floor_bytes` (нижний порог неприкосновенности), `owned_bytes` (занято нами), `optional<size_t> cap_bytes` (жёсткий потолок, если есть), `pending_bytes` / `pending_owned_bytes` (в процессе резерва), `charged_bytes` / `returned_bytes` (статистика), `observed_used_bytes` (наблюдаемое потребление).
Методы:
- `[[nodiscard]] Shortfall check(std::size_t physical_bytes, std::size_t ownership_bytes) const` — проверка: влезает ли запрос и по физическому свободному месту, и по владению (реализация — в `src/mem/admission.cpp`);
- `[[nodiscard]] std::size_t headroom_bytes(std::size_t extra_floor_bytes = 0) const noexcept` — сколько ещё можно занять с учётом floor/ceil/pending.

### `struct Limit`
- `Resource resource; Account account; bool is_resolved = true; bool is_unified_memory = false;` — лимит с флагом «измерен» и флагом UMA (unified memory: RAM == VRAM).

### `constexpr bool applies(const Limit& source, Resource scope) noexcept`
Применим ли источник к скоупу:
1. точное совпадение ресурса → true;
2. источник не device → false;
3. скоуп `process` с тем же id → true;
4. источник UMA и `scope.id == 0` и скоуп — `ram`/`commit`/`cgroup` → true (устройство с unified memory покрывает хост-ресурсы).

---

## include/seppia/edit_visit.h (40 строк)

Данные «визита» правок весов (steering/ablation) — передаются в ядра. Namespace `seppia::weights::edit`.

### `enum class AblationKind : uint8_t { none, plain, gated, detected }`
Тип аблации: выключение (plain), через гейт (gated), обнаруженную (detected — автопоиск направлений правки).

### `struct Visit`
- `const float* ablation_dir` — направление аблации (по размеру скрытого измерения);
- `const float* ablation_detector` — детектор;
- `const float* ablation_params` — параметры аблации;
- `const float* steer_vec` — вектор steering;
- `float steer_alpha = 0.0f` — сила steering;
- `AblationKind ablation = none`;
- `constexpr bool has_ablation()` / `has_steer()` (`steer_vec != null && alpha != 0`) / `is_active()` — все `__host__ __device__` под nvcc.
- `static_assert(is_trivially_copyable_v<Visit>)`; `static_assert(sizeof(Visit) <= 40)` — Visit передаётся в ядра по значению компактно.

---

## include/seppia/memory_plan.h (51 строка)

Планирование памяти по фазам жизненного цикла запроса. Namespace `seppia::gpu::v084`.

### Типы
- re-export: `admission::Limit`, `Resource`, `ResourceKind`.
- `enum class Phase : uint8_t { load, prepare, fill, prefill, decode, grow, shrink, restore, release }` — фазы конвейера.
- `struct Snapshot { std::vector<Limit> limits; uint64_t id = 0; }` — снимок всех лимитов (вход планировщика).
- `struct PhaseCost { Phase phase; uint64_t step; Resource resource; std::size_t acquire_bytes; std::size_t return_bytes; }` — одна операция: фаза+шаг, ресурс, запрос/возврат байт.
- `enum class FitStatus : uint8_t { fits, exhausted, unresolved, invalid, overflow }`.
- `struct Fit { FitStatus status; Phase phase; uint64_t step; Resource resource; std::size_t shortfall_bytes; bool is_ownership; Snapshot projection; explicit operator bool() = (status == fits); }` — результат: всё влезает или первая точка отказа + проекция снимка.

### API
- `[[nodiscard]] Fit plan_memory(const Snapshot&, std::span<const PhaseCost> costs)` — симуляция последовательности PhaseCost поверх снимка лимитов; бросает исключений нет — все провалы кодируются в `Fit` (реализация — `src/mem/`).

---

## include/seppia/weights_policy.h (58 строк)

Политики квантования слоёв. Namespace `seppia::weights`.

### `struct LayerOverrides`
Переопределения кванта по слоям (CLI `--quant-overrides`):
- `vector<optional<QuantFormat>> dense, wproj, wo` — по слоям (nullopt = наследовать политику);
- `optional<QuantFormat> head, embed`;
- `optional<path> quant_override_dir` — каталог с готовыми квантованными тензорами;
- `int num_layers() const` — `dense.size()`.

### `struct Policy`
Итоговая политика:
- `vector<QuantFormat> wproj, wo, w13_expert, w2_expert` — кванты проекций и MoE-тензоров (по слоям/типу);
- `QuantFormat head = bf16, embed = bf16`;
- `bool is_embed_host` (эмбеддинг в RAM), `bool dense_fp8_repack` (переупаковка dense в FP8 на лету);
- `optional<path> quant_override_dir`;
- `num_layers()`, `operator==` (default).

### Функции
- `void validate_overrides_syntax(std::string_view spec)` — проверка синтаксиса строки overrides (бросает при ошибке);
- `LayerOverrides parse_overrides(std::string_view spec, const ModelConfig& cfg)` — парсинг (формат вида `layer:format,layer:format,...`);
- `Policy resolve(QuantFormat base_dense, bool is_embed_host, const LayerOverrides& overrides, const ModelConfig& cfg)` — свёртка базового кванта + overrides + конфигурации модели в политику;
- `std::string summarize(const Policy& policy)` — человекочитаемое описание;
- `uint64_t hash(const Policy& policy) noexcept` — хэш политики (для кэширования/сравнения);
- `constexpr bool can_repack_dense_to_fp8(Storage)` — `bf16 | f16 | f32 | q8_0`;
- `constexpr bool can_repack_dense_to_fp8(QuantFormat)` — `bf16 | q8_0`.

---

## include/seppia/gpu_facts.h (113 строк)

Факты об устройстве + булевы возможности + выбор путей исполнения. Namespace `seppia::gpu`.

### `struct Facts`
Полный снимок возможностей GPU (заполняется `gpu::read`, см. `src/cuda/device.cpp`):
- строки: `array<char,128> name`, `array<char,32> pci_bus_id`;
- compute capability: `cc_major`, `cc_minor` (+ `constexpr int cc() = cc_major*10 + cc_minor`);
- SM: `sms`, `smem_per_sm_bytes`, `smem_block_bytes`, `smem_block_optin_bytes`;
- такты: `sm_clock_khz`; версии: `cuda_toolkit_version` (компиляция), `cuda_runtime_version`, `cuda_driver_version`;
- память: `l2_bytes`, `persisting_l2_max_bytes`, `access_policy_max_window_bytes`, `vram_bytes`, `mem_bw_gbps`;
- флаги: `has_fp8`, `has_clusters`, `has_pdl`, `has_l2_hints_compiled`, `has_l2_evict_first`, `has_coop_launch`, `has_graph_conditionals`, `has_block_scaled_mma`, `can_map_host_memory`, `is_unified_memory`, `is_wddm`;
- `int max_cluster_size = 1`.

### `inline constexpr int k_l2_hints_min_runtime = 12040`
Минимальная runtime-версия CUDA для L2-hints (12.4).

### `struct FactsFlagInput` + `fill_facts_flags(Facts&, const FactsFlagInput&) noexcept`
Вход для вычисления производных флагов (trivially copyable): cc, версии, coop/cluster-атрибуты, `max_potential_cluster_size`, `has_l2_hints_compiled`, `has_graph_conditionals_compiled`, `has_sm120a_image`. Реализация — в `src/cuda`/`src/models` (заполняет `has_fp8`, `has_clusters`, `has_pdl`, `has_l2_evict_first`, `has_block_scaled_mma`, `max_cluster_size` по правилам соответствия cc/версий).

### `constexpr bool is_wddm_driver(bool is_windows, bool is_wsl, bool is_integrated, int tcc_driver)`
`is_integrated` → false; иначе `is_wsl || (is_windows && tcc_driver == 0)`.

### `bool has_sm120a_image(int cc) noexcept`
Есть ли в бинарнике образ sm_120a (Blackwell-specific PTX) — реализация вне заголовка.

### `constexpr bool prefers_pinned_prefill_gemm(const Facts&)`
`cc == 89` (Ada) — для неё prefill GEMM предпочтительно с pinned-алгоритмом cuBLASLt.

### Enum'ы путей исполнения
- `AttnPath { atomic_reduce, cluster_reduce }` — редукция attn: атомарная или cluster-shared;
- `DenseM1Path { auto_pick, cuda_core, tensor_core }` — dense-путь при M=1;
- `DenseMmaPath { bf16_dequant, block_scaled_120a }` — MMA dense;
- `MoeDownPath { fused_persistent, split_k }` — down-проекция MoE;
- `MoeMmaPath { bf16_dequant, block_scaled_120a }`;
- `PrefillGemmPath { heuristic, pinned_algo }`;
- `SlidingPrefillPath { whole_chunk, split_1024_l2 }` — sliding-window prefill: целиком или чанками по 1024 с L2-контролем;
- `GatesRouterPath { coop_grid, non_coop, cluster_reduce }` — router MoE;
- `VisionMode { off, resident, dynamic }`; `VisionPreference { auto_pick = 0, enabled = 1, resident = 2, dynamic = 3, off = 4 }`;
- `KvResidentMode { off, auto_pick, fixed }` — резидентность KV в VRAM.

### `struct Paths`
Выбранный набор путей (дефолты: `atomic_reduce`, `auto_pick`, `bf16_dequant`, `split_k`, `bf16_dequant`, `heuristic`, `whole_chunk`, `non_coop`, `l2_evict_first = false`, `l2_persist_state = false`, `pdl = false`); `operator==` default; trivially copyable. Заполняется из `Facts` логикой моделей (см. deep_05/06).

---

## include/seppia/types.h (253 строки)

Базовые типы всего движка. Namespace `seppia`.

### Константы и псевдонимы
- `inline constexpr std::string_view k_version = "0.9.0"`;
- `using Stream = CUstream_st*` / `using Event = CUevent_st*` (forward-declared structs CUDA driver API).

### Числовые типы
- `struct alignas(2) Bf16 { uint16_t bits = 0; }` — brain-float16 как битовая обёртка (static_assert: размер/выравнивание 2, trivially copyable);
- `struct alignas(2) F16 { uint16_t bits = 0; }` — half-precision;
- `struct alignas(8) Float2 { float x, y; }` — пара float (векторизованные загрузки).

### `enum class Activation : uint8_t`
`none = 0, swiglu, gelu_tanh, gelu_exact, silu, squared_relu_tanh` — 6 активаций; таблица `k_activation_names` (имя ↔ enum) + `k_activation_count = 6` (static_assert: `squared_relu_tanh + 1 == count` —enum плотный).

### `struct HostMemInfo`
- `total_bytes`, `available_bytes`, `commit_available_bytes`, `reclaimable_ws_bytes` (возвращаемый рабочий набор Windows);
- `constexpr effective_available_bytes()` — `total > 0 ? min(available, commit_available) : 0` (консервативный минимум двух ограничений);
- trivially copyable.

### `constexpr std::size_t default_host_pin_limit_bytes(total_bytes, is_wddm_host)`
Дефолтный лимит pin-памяти (сколько RAM можно зафиксировать):
- `total == 0` → 0; `k_os_reserve_bytes = 4 GiB`;
- **WDDM-хост** (Windows/WSL): если `total >= 8 GiB`: `pool_reserve = clamp(total/16, 1 GiB, 2 GiB)`; возврат `max(0, total/2 - pool_reserve)` (половина минус пул WDDM); иначе `min(total/2, total - 4 GiB)` при `total > 4 GiB`, иначе `total/2`;
- **обычный хост**: `frac = total > 4 GiB ? (total*3/4 с точностью до байта: (total/4)*3 + (total%4)*3/4) : total/2`; возврат `min(frac, total - 4 GiB)` при `total > 4 GiB`, иначе `frac`.

### `template <class Ptr> struct BasicDeviceSpan`
2D-вид device-памяти: `Ptr ptr; row_bytes; stride_bytes; rows`.
- `effective_stride_bytes()` — `stride == 0 ? row_bytes : stride`;
- `packed_bytes()` — `row_bytes * rows`;
- неявный конверсионный ctor из `BasicDeviceSpan<void*>` в `BasicDeviceSpan<const void*>` (требование `requires`);
- `DeviceSpan = BasicDeviceSpan<void*>`, `ConstDeviceSpan = BasicDeviceSpan<const void*>`; trivially copyable.

### Template-хелперы таблиц
- `lookup_name(table, val)` — имя по enum (линейный поиск, "unknown" если нет);
- `lookup_value(table, key)` — enum по имени (nullopt если нет);
- `name_of(Activation)` / `parse_activation(string_view)`;
- `name_of(PleIoPreference)`; `name_of(SpillMode)` / `parse_spill_mode`.

### Enum'ы с таблицами
- `PleIoPreference { auto_pick, direct, mmap, ram }` — способ I/O для PLE (per-layer embeddings): auto / direct-I/O / mmap / RAM;
- `SpillMode { auto_pick = 0, hybrid = 1, gpu = 2 }` — режим spill KV/весов;
- `CancelReason { none, stop_sequence, client_disconnect, admin_cancel, timeout, shutdown }` — причина отмены запроса (таблица: "admin" → admin_cancel).

### `struct CancelToken`
- `const std::atomic<uint8_t>* reason` — указатель на атомарную причину (владелец живёт дольше);
- `is_requested()` — `reason && load(acquire) != 0`;
- `cancel_reason()` — приведение к enum (acquire);
- `is_stop_sequence()` — частный случай.

### `class DeviceError : public std::runtime_error`
- ctor `(int code, bool fatal, string message)`;
- `int code()`, `bool is_fatal()` — код ошибки CUDA и флаг «устройство потеряно» (см. `cuda::Error`).

---

## include/seppia/vram.h (237 строк)

Чистая арифметика VRAM/RAM-бюджетов (constexpr-ядро планировщика памяти). Namespace `seppia::vram`. Зависит от `memory_cost.h` (`sat_add`, `sat_sub`, `safety_bytes`, `align_pin_checked_bytes`, `compute_headroom`, `compute_pin_budget`, `compute_pin_headroom_bytes`, `usable_with_floor` — см. следующий раздел).

### Выравнивание pin-байт
- `constexpr optional<size_t> align_pin_bytes(bytes, page_bytes)` — `align_pin_checked_bytes`; 0 (переполнение/некорректно) → nullopt;
- `constexpr size_t pin_charge(bytes, page_bytes)` — `bytes == 0 ? 0 : align_pin_bytes(...).value_or(SIZE_MAX)` (сколько pin-квоты «стоит» запрос).

### `constexpr size_t mul_div_floor(val, num, den)`
Вычисление `floor(val * num / den)` **без переполнения** промежуточного произведения:
1. `den == 0 || val == 0 || num == 0` → 0;
2. `q = val / den`, `r = val % den`; если `q > MAX / num` → Saturate `MAX`;
3. `high = q * num`;
4. остаточная часть `r * num / den`: если `r <= MAX / num` — напрямую; иначе — **побитовое умножение-сложение** (double-and-add): аккумулятор `acc_q/acc_r`, удвоение `cur_q/cur_r` с переносом через `den`, nasыщение через `sat_add` (защита от переполнения при огромных `num`);
5. возврат `sat_add(high, rem_div)`.

### Floor-функции (обёртки над `compute_headroom`)
- `steady_floor_bytes(is_wddm, vram_bytes, explicit_reserve)` — «устойчивый» пол VRAM (сколько держать свободным в стационарном режиме): заполняет `VramProbeInput` → `compute_headroom(...).steady_floor_bytes`;
- `startup_floor_bytes(is_wddm, usable_free, vram_bytes, explicit_reserve)` — пол на старте (с учётом фактически свободного).

### Бюджеты
- `budget_from_raw(raw_bytes)` — `sat_sub(raw, safety_bytes(raw))` (сырой бюджет минус запас безопасности);
- `usable_above_floor(cuda_free, nvml_free, has_nvml_free, floor)` — `free = has_nvml ? min(cuda, nvml) : cuda`; `sat_sub(free, floor)`;
- `usable_above_floor_uma(cuda_free, nvml_free, has_nvml, host_effective_avail, is_unified_memory, floor)` — то же + для UMA (`is_unified_memory`) дополнительное ограничение `host_effective_avail` (RAM и VRAM — одна память);
- `usable_from_free(cuda_free, nvml_free, has_nvml, owned_bytes, cap_bytes, fixed_bytes = 0)` — `usable_with_floor(free, safety_bytes(free), cap, fixed, owned)`.

### Подбор resident-блоков
- `inline int fit_resident(avail_bytes, span<const size_t> block_bytes, span<const size_t> extra_block_bytes = {})` — жадный подбор: сколько первых блоков (с учётом `extra`-добавок, например KV-страниц) влезают в `avail`; saturating-сложение; возврат количество (0..N).

### Pin-бюджет хоста
- `host_pin_headroom_bytes(total_ram, pin_headroom, is_wddm_host)` — делегат `compute_pin_headroom_bytes`;
- **`probe_host_budget(mem, pinned_bytes, pin_limit_bytes, pin_headroom_bytes, has_pin_limit_override, is_windows, is_wddm_host, is_unified_memory, platform_pin_budget = nullopt)`** — сборка `PinBudgetInput` из полей + `compute_pin_budget(in).usable_bytes`;
- перегрузка без `is_wddm_host`/platform (старый API: `is_wddm_host = is_windows`).

### Константы и KV-бюджет
- `k_min_host_headroom_bytes = 1 GiB`;
- `k_host_kv_runtime_pin_reserve_bytes = 256 MiB`;
- `avail_pin_for_host_kv(avail_pin)` — резерв `min(avail/4, 256 MiB)` из доступной pin-памяти под рантайм-KV;
- `auto_host_kv_budget_bytes(total_ram, pinned, avail_pin, full_snapshot, page)` — автобюджет host-KV: `two_snap = 2*snapshot`; `half_cap = total/2 - pinned`; `capped = min(avail_pin, max(two_snap, half_cap))`; выравнивание вниз до `page`;
- `host_table_ram_headroom_bytes(mem)` — резерв под host-таблицы весов: `clamp(total/8, 1 GiB, 4 GiB)`.

### Host-table кэш
- `struct HostTableCacheChoice { size_t bytes; size_t unclamped_bytes; bool clamped; }`;
- `resolve_host_table_cache_bytes(table_bytes, requested, mem)`:
  - `k_min_bytes = 64 MiB`; пустая таблица → пустой выбор;
  - `reserve = host_table_ram_headroom_bytes(mem)`; `spare = sat_sub(effective_available, reserve)`;
  - явный запрос: 0 → пустой; иначе `want = min(requested, table_bytes)`; если `want > spare` → `{spare, want, clamped = true}`; иначе `{want, want, false}`;
  - без запроса: `budget = min(spare/4, table_bytes)`; если `>= 64 MiB` → выбор, иначе пустой.

### Park bounce
- `choose_vram_park_bounce_bytes(full_snapshot, vram_headroom)` — размер bounce-буфера при парковке VRAM→RAM: `cap = clamp(headroom/64, 16 MiB, 64 MiB)`; возврат `min(snapshot, cap)` (0 если snapshot пуст).

---

## include/seppia/gpu.h (192 строки)

Публичное API выбора пресета/точности под устройство. Namespace `seppia::gpu`.

### Enum'ы
- `Support { tested, untested }` — протестирована ли конфигурация на данном GPU;
- `Preset { auto_pick, rtx_3090, rtx_4090, rtx_5090, none }` + таблица `k_preset_names` ("auto", "3090", "4090", "5090", "none");
- `CtxMode { fixed, auto_fit }`.

### `struct CtxLimit`
- `CtxMode mode = fixed; int tokens = 65536; bool is_uncapped = false;`
- `static constexpr auto_uncapped()` — `{auto_fit, 0, true}` (контекст без жёсткого верхнего предела, растёт по мере необходимости);
- `is_uncapped_auto()`, `operator==`.

### `struct PathOverrides`
Пользовательские переопределения путей исполнения (всё `optional`): `attn, dense_m1, dense_mma, moe_down, moe_mma, prefill_gemm, sliding_prefill, gates_router, l2_evict_first (bool), pdl (bool)`.

### `struct Precision`
Целевая точность модели: `dense = bf16`, `w13_expert = nvfp4`, `w2_expert = nvfp4`, `kv = int8` (kv::Format), `optional<QuantFormat> vision`, `Exl3DenseMode exl3_dense = native`, `optional<QuantFormat> draft`, `Paths paths{}`; `operator==`.

### `enum class DenseRepackMode { auto_pick = 0, native = 1, fp8 = 2 }` — режим переупаковки dense-тензоров.

### `struct Overrides`
Пользовательские оверрайды запуска: `dense`, `dense_repack`, `draft`, `kv`, `vision`, `exl3_dense`, `ctx`, `prefill_chunk_tokens`, `drafter` (draft::Kind), `is_embed_host`, `vision_preference`, `paths (PathOverrides)`.

### `struct Profile`
Итоговый выбранный профиль: `support`, `precision`, `ctx`, `prefill_chunk_tokens = 2048`, `drafter = none`, `is_embed_host = false`, `vision_mode = resident`.

### Функции
- `#if SEPPIA_HAS_CUDA`: `Facts read(int device_index = 0)` (реализация — `src/cuda/device.cpp`, см. выше); `std::vector<std::string> device_pci_bus_ids()`.
- `bool is_supported(kv::Format, const Facts&)` — поддерживается ли формат KV данным GPU;
- `bool is_supported(weights::QuantFormat, weights::Role, const Facts&)` — квант для роли (dense/expert/head/embed/vision);
- `bool is_supported(const Paths&, const Facts&)` — достижимость набора путей;
- `Profile pick(const Facts&, Preset, const Overrides& = {}, const ModelConfig& = {})` — главный селектор профиля (реализация в `src/models/common/`);
- `std::string format_cuda_version(int)` — «12.8»-style из числа;
- `inline std::string format_bandwidth(size_t mem_bw_gbps)` — «0.9 TB/s» / «936 GB/s»;
- `std::string l2_hints_build_off_reason(int cuda_toolkit_version)` — причина отключения L2-hints по версии сборки;
- `std::string l2_hints_off_reason(const Facts&)` — причина по фактам устройства;
- `std::string describe(const Precision&)` — человекочитаемое описание точности;
- `name_of(Preset)` / `parse(string_view)` — таблицы пресетов;
- `name_of_vision(optional<QuantFormat>)` — «auto» если nullopt;
- `parse_vision(string_view)` — «auto» → nullopt-optional; «w4a8» → `QuantFormat::int4`; иначе `parse_quant_format` + проверка `has_cap(fmt, QuantCap::vision)`;
- `name_of(VisionMode)` / `parse_vision_mode`; `name_of(VisionPreference)`;
- `vision_preference_from_mode(VisionMode)` — off→off, resident→resident, dynamic→dynamic.

---

## include/seppia/model_config.h (242 строки)

Архитектурный конфиг модели — единый язык для всех семейств. Namespace `seppia`.

### Enum'ы
- `RopeKind { none = 0, neox, interleaved, alibi_rel }` — вариант RoPE: GPT-NeoX-стиль ( HALF-интерливинг), полный интерливинг, ALiBi-relative (для inkling2);
- `RouterScore { softmax, sigmoid, softplus_sqrt, normalized_sigmoid_score_bias, normalized_sigmoid_logit_bias }` — схема скоринга MoE-роутера.

### `struct ModelConfig` — все поля (int, если не указано)
- Базовые: `hidden`, `num_layers`, `q_heads`, `kv_heads`, `head_dim`, `inter_size`, `experts`, `top_k`, `vocab_size`, `vocab_padded`;
- Слоение/визиты: `num_visits`, `full_visits`, `sliding_visits`, `sliding_window`, `full_attn_interval`, `loop_start`, `loop_end`, `loop_passes = 1` (циклическиеvisit-блоки);
- Относительные позиции: `d_rel`, `rel_extent` (ALiBi-подобные относительные эмбеддинги);
- GDN (gated delta net): `gdn_k_heads`, `gdn_v_heads`, `gdn_head_dim`, `gdn_conv_k`;
- Indexer (разреженное внимание): `indexer_q_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`;
- PLE (per-layer embeddings): `ple_layer_idx = -1`, `ple_embed_dim`, `ple_ngram_size`, `ple_heads_per_ngram`, `ple_conv_k`, `ple_eos_token_id`, `ple_image_token_id`, `ple_vocab_base`, `ple_vocab_divisor`;
- MLA: `kv_lora_rank`, `qk_rope_head_dim`, `mla_page_tokens`;
- LoRA-внимания: `q_lora_rank`, `o_lora_rank`, `o_groups`;
- MTP: `num_nextn_predict_layers`, `max_mtp_depth`, `candidate_topk_blocks`, `candidate_block_size`;
- Прочее: `rotary_dim`, `shared_inter_size`, `hc_count = 1` (hyper-connections), `hc_lowrank`, `hc_sinkhorn_iters`, `gate_rank`, `kv_bytes_per_token_fp8`, `kv_bytes_per_token_fp16`;
- float: `routed_scaling_factor = 1.0f`, `swiglu_limit`, `hc_eps = 1e-6f`, YaRN: `yarn_rope_theta`, `yarn_factor = 1.0f`, `yarn_beta_fast = 32.0f`, `yarn_beta_slow = 1.0f`, `yarn_mscale = 1.0f`; `orig_max_pos`, `max_position_embeddings`, `rope_theta = 10000.0f`, `rms_norm_eps = 1e-6f`;
- enum'ы: `rope_kind = neox`, `router_score = softmax`;
- булевы: `has_vision`, `has_mtp`.

### Методы (все constexpr)
- `gqa()` — `kv_heads > 0 ? q_heads / kv_heads : 0`;
- `kv_dim()` — `kv_heads * head_dim`;
- `is_moe()` — `experts > 0 && top_k > 0`;
- `is_mla()` — `kv_lora_rank > 0`;
- `is_looped()` — `loop_passes > 1 && loop_end > loop_start`;
- `effective_mla_page_tokens()` — `mla_page_tokens > 0 ? оно : 64`;
- `effective_visits()` — `num_visits > 0 ? оно : num_layers`;
- `effective_full_visits()` — `full_visits > 0 ? оно : effective_visits()`;
- `effective_vocab_padded()` — `vocab_padded > 0 ? оно : vocab_size`;
- `effective_rotary_dim()` — `rotary_dim > 0 ? оно : head_dim`;
- `operator==` default; `static_assert(is_trivially_copyable_v<ModelConfig>)`.

### Встроенные пресеты (static constexpr фабрики)
1. **`qwen35_35b_a3b()`**: hidden 2048, 40 слоёв, 40 визитов (10 full), 16 q / 2 kv голов, head_dim 256, inter 512, 256 экспертов top-8, vocab 248320, rotary_dim 64, shared_inter 512, hc_count 1, full_attn_interval 4, GDN 16/32/128/conv4, MTP depth 3, max_pos 262144, rope_theta 1e7, vision + mtp.
2. **`qwen4_35b_a3b()`**: то же ядро + `hc_count = 4`, `hc_lowrank = 256`, indexer (4 q / 1 kv головы, dim 128, budget 2048, compress 4), PLE (layer_idx 1, embed 2048, ngram 3, heads 8, conv 4, vocab_base 1e7, divisor 512), max_pos 1048576.
3. **`inkling2_mini()`**: hidden 2304, 24 слоя, 48 визитов (8 full + 40 sliding), 24 q / 8 kv, head_dim 128, d_rel 16, rel_extent 1024, sliding_window 1024, inter 1152, 128 экспертов top-8, vocab 200058 (padded 201024), loop 6..18 ×3 прохода, gate_rank 64, max_pos 512000, rope_kind = alibi_rel, vision + mtp depth 3.

---

## include/seppia/kv.h (299 строк)

Форматы KV-кэша и арифметика их байтовых объёмов. Namespace `seppia::kv`.

### `enum class Format : uint8_t` — 12 форматов
`bf16, fp8, int8, k8v4, int4, fp4, tq4, tq3, seal4, seal42, seal3, seal2`.
Таблица `k_format_names` (имена: "bf16", "fp8", "int8", "k8v4", "int4", "fp4", "tq4", "tq3", "seal4", "seal42", "seal3", "seal2"); static_assert: плотность (индекс == значение enum) и счётчик 12.

### Константы SEAL-схемы
- `k_max_full_visits = 256`;
- `k_seal_sink_tokens = 128` (sink-токены всегда резидентны);
- `k_seal_ring_tokens = 256` (ring-окно);
- `k_seal_eff_tail_tokens = 240`;
- `k_seal_distance_tokens = 208`;
- `k_seal_block_tokens = 16`.

### `struct Spec` — размер блока на 1 KV-голову
- `Format format; bool is_low_bit; bool has_rotation; bool is_hw_fp8_required; int block_tokens = 1; size_t k_block_bytes, v_block_bytes, aux_block_bytes;` (trivially copyable).

### `constexpr Spec spec(Format fmt, int head_dim = 128)`
Таблица байтов на блок (d = head_dim, h = head_dim/128 если >= 128 иначе 1):
- `bf16`: block 1, k = 2d, v = 2d, aux 0;
- `fp8`: block 1, k = d, v = d;
- `int8`: block 16, k = 16d + 32 (scale на блок), v = 16d + 32;
- `k8v4`: block 16, k = 16d + 32, v = 8d (V в 4-бит? — v-блок вдвое меньше);
- `fp4`: block 16, k = 9d, v = 9d (4 бита + scale-оверхед);
- `int4`: block 16, k = 8d + 32, v = 8d;
- `tq4`: block 16, k = 8d + 32, v = 8d (TwoQuad-4);
- `tq3`: block 16, k = 6d + 32, v = 6d;
- `seal4`: block 16, k = 8d + 32h, v = 8d + 32h, aux = 144h;
- `seal42`: block 16, k = 8d + 32h, v = 4d + 32h, aux = 144h;
- `seal3`: block 16, k = 6d + 32h, v = 6d + 32h, aux = 144h;
- `seal2`: block 16, k = 4d + 32h, v = 4d + 32h, aux = 144h.
Compile-time static_assert: все блоки кратны 16 байт.

### `struct MlaSpec` + `mla_spec(fmt, cfg)`
MLA-KV (DeepSeek-подобный латентный кэш): `format`, `page_tokens`, `latent_pos_bytes`, `compressed_pos_bytes`, `indexer_pos_bytes`; методы `pos_bytes()` (сумма трёх) и `page_bytes()` (= page_tokens × pos_bytes).
`mla_spec` по форматам (rank = kv_lora_rank, rope = qk_rope_head_dim, idx = indexer_head_dim, page = effective_mla_page_tokens; rank == 0 → пустой spec):
- `bf16`: latent = (rank + rope) × 2; indexer = idx × 2;
- `fp8`: latent = rank + rope + ceil(rank/128) (scale на 128); compressed = ceil(rank/2) + ceil(rank/32); indexer = ceil(idx/2) + ceil(idx/32);
- `int8`/`k8v4`: latent = rank + rope + ceil(rank/32) (scale на 32); indexer = idx + ceil(idx/32);
- 4-битные (`int4, fp4, tq4, seal4, seal42`): latent = ceil(rank/2) + rope + ceil(rank/32); indexer как у fp8;
- 3-битные (`tq3, seal3`): latent = ceil(rank×3/8) + rope + ceil(rank/32);
- `seal2`: latent = ceil(rank/4) + rope + ceil(rank/32).

### SEAL-функции границ (`__host__ __device__` под nvcc)
- `seal_boundary(tokens)`: если `tokens < 128 + 240`: `tokens < 128 ? max(tokens, 0) : 128`; иначе `stage = ceil(tokens/16)*16`; возврат `stage - 240`;
- `seal_pack_block_begin(tokens)`: `k_sink_blocks = 128/16 = 8`; `b = seal_boundary/16`; `max(b, 8)`;
- `seal_pack_block_end(tokens)`: `delta_hi = tokens - 208 + 15`; `seal_hi = max(boundary, delta_hi)`; если `seal_hi > 128` → `seal_hi/16` иначе 8.

### Байтовые функции
- `is_low_bit(fmt)` / `is_sealed(fmt)` (seal4/seal42/seal3/seal2);
- `seal_sink_visit_bytes(cfg)` = kv_heads × 128 × head_dim × 2;
- `seal_win_visit_bytes(cfg)` = kv_heads × 256 × head_dim × 2;
- `fixed_bytes(fmt, cfg)` — для sealed: `full_visits × 2 × (sink + win)` (×2 = K и V); иначе 0;
- `blocks(fmt, tokens)` — `ceil(tokens / block_tokens)`;
- `k_bytes/v_bytes/aux_bytes(fmt, tokens, cfg)` — `blocks × kv_heads × соответствующий block_bytes`;
- `mla_visit_bytes(fmt, tokens, cfg)` — `ceil(tokens/page_tokens) × page_bytes` (только для MLA-конфигов);
- `visit_bytes(fmt, tokens, cfg)` — MLA → `mla_visit_bytes`; иначе `k + v + aux`;
- `total_bytes(fmt, tokens, cfg)` — 0 при tokens ≤ 0; если заданы `kv_bytes_per_token_fp8/fp16` в конфиге — прямой пересчёт (приоритет: bf16-формат + fp16-поле → fp16-поле; иначе fp8-поле; иначе fp16); иначе `full_visits × visit_bytes`.

### `struct CacheView`
Вью кэша для ядер: массивы указателей `k[256], v[256], aux[256], k_sink[256], v_sink[256], k_win[256], v_win[256]` + `full_visits`, `capacity_tokens`, `format` (trivially copyable — передаётся в ядра по значению/через memory).

### Имена/парсинг
- `name_of(Format)`;
- `parse(string_view)` — с алиасом: `"q8_0"` → `Format::int8`; иначе lookup по таблице.

---

## include/seppia/tier.h (269 строк)

Публичный интерфейс tiered-KV-хранилища (RAM/диск). Namespace `seppia::tier`.

### Enum'ы
- `Kind { host_ram, disk, host_and_disk }` — чем реализован store;
- `Location { host_ram, disk }` — где физически лежит объект;
- `HostMode { auto_size, fixed_bytes, disabled }` — режим хост-бюджета;
- `CacheIsolation { global = 0, tenant = 1, off = 2 }` + таблица `k_cache_isolation_names` + `name_of`/`parse_cache_isolation`;
- `RecurrentStateDtype { fp32 = 0, fp16 = 1, bf16 = 2 }` + таблица + `name_of` (тип рекуррентного состояния GDN-слоёв в кэше);
- `TierMask : uint8_t` — битовая маска уровней: `none = 0`, `l1_vram = 1`, `l2_ram = 2`, `l3_disk = 4`, `all = 7`; операторы `|`, `&`, `has_tier(mask, bit)`, `parse_tier_mask("all"|"l1"|"l1_vram"|"l2"|"l2_ram"|"l3"|"l3_disk")`.

### `struct TenantKey { uint64_t ns = 0; bool parkable = true; }`
Ключ арендатора (namespace); `effective_tenant_ns(mode, ns)` — при `CacheIsolation::off` всегда 0.

### `struct ImageDigest { int32_t start_token; int32_t token_count; array<uint64_t,4> sha256; }`
Дайджест мультимодального изображения в промпте (SHA-256 как 4×u64) — для инвариантности префикс-кэша к картинкам.

### `struct Fingerprint`
Идентичность кэша: `model_hash`, `policy_hash`, `edit_hash`, `drafter_hash`, `kv_format` (int8 по умолчанию), `layout_version = 5`, `kv_page_tokens = 16`, `recurrent_state_dtype = fp32`; `operator==` default. Несовпадение → кэш считается чужим.

### `struct Entry` — запись кэша
`vector<int32_t> tokens` (токены префикса), `vector<int32_t> drafter_context`, `vector<int32_t> runtime_metadata`, `bool warmed_prefix`, `uint64_t tenant_ns`, `vector<ImageDigest> image_digests`.

### `struct Meta` — метаданные хранимой записи
`uint64_t id; Entry entry; size_t payload_bytes; Location resident`.

### `struct PrefixMatch { uint64_t id; int matched_tokens; Location resident; }` — результат поиска префикса.
### `struct Usage { int slots_used; size_t used_bytes; size_t budget_bytes; size_t allocated_bytes; }`; `struct Stats { optional<Usage> host, disk; }`.

### `struct Settings`
`host_mode = auto_size`; `host_budget_bytes`; `planned_host_budget_bytes` (optional); `platform_pin_budget_bytes` (optional); `disk_dir` (optional path); `disk_budget_bytes` (optional); `min_park_tokens = 256` (минимальная длина префикса, стоящая парковки).

### `class Store` — абстрактный store (pure virtual)
- `virtual Kind kind() const = 0`;
- `virtual optional<PrefixMatch> find_prefix(span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns = 0, span<const ImageDigest> images = {}) const = 0` — поиск самого длинного совпадающего префикса;
- `virtual shared_ptr<const Meta> meta(uint64_t id) const = 0`;
- тип-функции: `ChunkWriter = function<bool(offset_bytes, chunk_bytes, byte* host_dst, bool host_is_pinned, Stream)>`; `ChunkReader` — симметрично;
- `virtual optional<uint64_t> park(Entry, span<const ConstDeviceSpan> src, Stream, uint64_t protected_id = 0) = 0` — парковка KV из device-спана (много плоскостей);
- `virtual bool restore(uint64_t id, span<const DeviceSpan> dst, Stream) = 0`;
- `virtual optional<uint64_t> park_bytes(Entry, span<const byte> blob, protected_id) = 0`;
- `virtual optional<uint64_t> park_chunks(Entry, span<span<const byte>>, protected_id)` — **реализация по умолчанию**: 0/1 чанк → `park_bytes`; иначе слить в один вектор (с проверкой переполнения суммы → `overflow_error`) и `park_bytes`;
- `virtual bool restore_bytes(uint64_t id, span<byte> out_blob) = 0`;
- `virtual optional<uint64_t> park_chunked(Entry, total_bytes, ChunkWriter, Stream, protected_id)` — default: буферизовать всё в один blob через writer и `park_bytes`;
- `virtual bool restore_chunked(uint64_t id, total_bytes, ChunkReader, Stream, CancelToken = {}, bool requires_host_visible_sync = false)` — default: cancel-check → `restore_bytes` в blob → cancel-check → `read_chunk`;
- `virtual void remove(uint64_t id) = 0`; `virtual void clear(TierMask = all) = 0`; `virtual Stats stats() const = 0`;
- с дефолтами: `list_entries() → {}`; `flush_to_disk() → 0`; `drain_evicted_ids(out) → no-op`.

### Фабрика
- `inline constexpr k_default_disk_budget_bytes = 16 GiB`;
- при `SEPPIA_HAS_CUDA`: `unique_ptr<Store> make(const Settings&, const Fingerprint&, size_t full_snapshot_bytes)` — реализация в `src/tier/` (выбор host/disk/hybrid по настройкам и fingerprint).

---

## include/seppia/edit.h (93 строки)

Планы «правoк» активаций (steering/ablation) — применяемых к attn/mlp-visit'ам. Namespace `seppia::weights::edit`.

### `enum class Kind : uint8_t { none, ablation, steer, combined }`
+ таблица `k_kind_names` и `name_of(Kind)`.

### `struct ControlVector { filesystem::path path; float scale = 1.0f; }`
Путь к вектору управления + масштаб.

### `struct Settings`
- `optional<path> ablation_path, steer_path`;
- `float steer_scale = 1.0f`;
- `vector<ControlVector> control_vectors`;
- `int control_layer_start = -1, control_layer_end = -1` — диапазон слоёв применения.

### `struct Plan`
Скомпилированный план правок:
- `Kind kind; uint64_t hash` (хэшcontents для кэширования);
- `vector<Visit> attn, mlp` — по на visit (см. `edit_visit.h`);
- `unique_ptr<void, void(*)(void*)> device_owner` — тип-erase-владелец device-памяти с настраиваемым deleter'ом (по умолчанию no-op); переносит владение буфером Visit'ов на GPU;
- move-only (копирование deleted); move-ctor/assign через exchange/move;
- `bool is_active() const` — `kind != none`;
- `Visit attn_at(int visit) const` / `mlp_at(int visit) const` — безопасный доступ (вне диапазона → пустой `Visit{}`).

---

## include/seppia/draft.h (392 строки)

Публичный контракт drafter'ов (speculative decoding). Namespace `seppia::draft`.

### Константы и enum'ы
- `k_max_tree_nodes = 64`, `k_max_tree_probes = 4`;
- `TreeMode { auto_pick = 0, off = 1, fixed = 2 }`;
- `struct TreeConfig { bool enabled; int target_nodes, evict_nodes; float temp = 1.25f, depth_decay = 0.95f; int max_width = 4; }` (trivially copyable) — параметры дерева blackwell-предложений;
- `Kind { none, dspark, dflash2, mtp, suffix, hybrid }` + таблица `k_kind_names` + static_assert-ы (плотность, 6 элементов);
- `Mode { distribution, greedy_only }` — режим proposals (дистрибутивный семплинг vs только greedy);
- `Source { none = 0, suffix = 1, neural = 2 }` — источник черновика (суффикс-матчинг vs нейросеть);
- `k_max_handle_slots = 64`, `k_max_round_widths = 4`.

### Слотовые структуры (batch speculative decoding)
- `struct SlotCaps { int max_neural_slots, max_suffix_slots; size_t neural_slot_bytes; max_slots() = max(...) }` — возможности drafter'а по слотам;
- `struct ProposeSlot { int32_t slot_id, anchor_token_id, token_pos, max_draft_tokens; float temperature, top_p = 1.0f, min_p, softcap; uint64_t rng_seed, rng_counter; bool has_gumbel_coupling, want_tree; }` — параметры 제안-слота (trivially copyable);
- `struct ObserveSlot { int32_t slot_id, start_pos, offset_rows, accepted_tokens; bool has_tree_path; array<int8_t, 64> tree_path; }` — наблюдение результата verify для слота;
- `struct BatchProposeHandle { int32_t slot_count, max_draft_tokens; bool pending, has_slot_trees; int32_t tree_nodes; const int32_t* draft_tokens_dev; const void* slot_trees_dev; int32_t draft_stride_tokens; array<int8_t,64> request_to_batch_idx, draft_counts; bool has_slot_draft_counts; }` — результат begin-фазы batch-предложения (trivially copyable).

### `struct Placement`
Размещение весов drafter'а: `format`, `codebook_format` (QuantFormat), `host_codebooks`, `compact_tier = -1`, `full_ring_cap`, `device_bytes`, `load_peak_bytes`, `pinned_host_bytes`, `neural_slot_bytes`, `max_neural_slots`, `source_id`; `operator==`.

### `struct Settings`
Настройки drafter'а: `min_confidence = 0.8f` (+ `min_confidence_explicit`), пути `weights_path`/`shortlist_path`/`suffix_corpus_path`, `max_tokens = 7` (+ explicit), `max_verify_nodes`, `tree_mode`/`tree_nodes`, `initial_mtp_depth`, `weight_format = bf16` (+ explicit), `host_codebooks` (optional bool), `has_dflash2_suffix = true`, `max_active_experts`, `expert_profile_path`, `vram_reserve_bytes`, `placement` (optional), `vocab_override`.

### `struct TreeDraftMeta` (trivially copyable)
Метаданные древовидного черновика: `probe_count`, `probe_nodes[4]`, `probe_exp_tokens[4]`, `exp_spine`, `deep_prob`, `spine_len`, `spine_tokens[64]`.

### `struct Proposal`
Результат предложения (указатели на device-буферы): `mode`, `tokens_dev`, `logits_dev`, `confidences_dev`, `count_dev`, `logits_stride_elems`, `max_tokens`, `host_count = -1` (-1 = асинхронно), sparse-поля (`sparse_ids_dev`, `sparse_probs_dev`, `sparse_stride_elems`, `sparse_k_elems`), tree-поля (`tree_spec_dev`, `tree_spec_evict_dev`, `tree_meta_dev`).

### `struct SharedWeights`
Общие веса для drafter'ов: `Dense embed`, `embed_norm_dev`, `Dense unembed`, `valid_vocab_size`, `image_placeholder_token_id`, `embed_on_host`, `q8_workspace_dev` + его размер.

### `struct RoundBinding` / `struct GraphStepIo`
Связка раунда для graph-режима: `taps_bf16[4]` (указатели на tap-строки), `widths[4]`, `num_widths`, `width_dev`, `accepted_dev`, `next_greedy_dev`, `next_sampled_dev`;
`GraphStepIo` (trivially copyable): device-указатели `taps_bf16_dev`, `anchor_token_dev`, `accepted_count_dev`, `commit_start_pos_dev`, `next_pos_dev`, `tree_commit_dev`, `max_rows`, `active_slots = 1`, флаги `tree_mode`, `use_preprojected_ctx`, `skip_draft`.

### `class Drafter` — абстрактный интерфейс (virtual)
**Чистые виртуальные**: `kind()`, `has_taps()`, `max_tokens()`, `fingerprint_hash()`, `proposal_buffers()`, `reset(Stream)`, `note_prompt(tokens, taps_bf16_dev, start_token_pos, Stream)`, `propose(anchor_token, token_pos, temperature, seed, Stream)`, `advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev, first_verified_pos, temperature, seed, Stream)`, `finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev, first_accepted_pos, Stream)`, `save_checkpoint(Stream)`, `restore_checkpoint(Stream)`, `checkpoint_read_spans()`, `checkpoint_write_spans()`, `context_tokens()`, `adopt_checkpoint(ctx_tokens, Stream)`.

**Виртуальные с дефолтами**:
- `display_name() → {}`; `requested_tap_layers() → {}`; `last_tap_layer() → -1`;
- `supports_bg_context_proj(rows) → false`; `emit_graph_context_proj(taps, rows, bg_stream)` (no-op); `note_context_preprojected(taps, rows, row_indices)` (no-op);
- `emit_graph_draft_step(GraphStepIo, Stream) → false` — участие в CUDA-graph-шаге;
- `max_verify_nodes() → max_tokens() + 1`;
- `set_sampling(top_k, top_p)`; `supports_tree_mode() → false`; `set_tree_config(cfg)`; `set_max_verify_nodes(n)`; `set_suffix_hint(match_len, tokens)`;
- `supports_device_overlap() → false`; `native_tree_proposal_dev() → nullptr`; `native_tree_enabled_at(pos) → false`;
- `has_round_binding(RoundBinding) → false`; `bind_round(in, stream)`;
- `advance_device(round_start_pos, stream) → {}` — device-side advance (без хост-синхронизации);
- `finish_overlapped(tokens, committed_rows, stream)`;
- `wide_draft_tokens(span, temp) → 0`; `on_wide_round(a, b)`;
- `cascade_draft_tokens(anchor, base_pos, rope_offset, temperature, seed, out_tokens, out_confs, stream) → 0` — каскад (несколько drafter'ов подряд);
- слот-API: `slot_caps() → {}`; `init_slots(neural, suffix, stream)`; `warm_slots(slot_counts, verify_row_cap, stream, vram_floor)`; `reset_slot(id, stream)`; `retain_slot_prefix(id, prefix_tokens, stream)`; `observe_slot(id, start_pos, tokens, taps, stream)`;
- **`observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems, stream)`** — реализация по умолчанию: для каждого ObserveSlot с `slot_id >= 0 && accepted_tokens > 0`: вырезать принятые токены из `accepted_token_ids` (`offset_rows..+accepted_tokens`), вычислить `slot_taps` (если taps задан и stride > 0 — сдвиг на `offset_rows * tap_row_stride_elems`), вызвать `observe_slot`;
- batch-API: `propose_slots_begin(source, slots, verify_row_cap, stream) → {}`; `propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens, stream)` (default: обнулить counts); `consume_pending_device_draft(handle, stream)`; **`propose_slots(...)`** — default: begin → если `pending` — end, иначе обнулить counts;
- `extend_slot_suffix(slot_id, neural_draft, out_extra, out_confs) → 0` — достроить суффикс после нейронного черновика;
- `can_adopt_checkpoint(ctx_tokens) → true`;
- сон в RAM: `can_sleep_to_ram() → false`; `sleep_to_ram(ram_floor) → false`; `wake_from_ram() → false`; `clear_caches()`; `workspace_bytes() → 0`.

### Свободные функции
- `name_of(Kind)` / `parse(string_view)`;
- при `SEPPIA_HAS_CUDA`: `unique_ptr<Drafter> make(Kind, const Settings&, const gpu::Facts&, bool use_cuda_graphs, const path& model_path, const SharedWeights*, int max_ctx_tokens, Stream)` — фабрика (реализация в `src/models/*/spec.cpp` / `src/engine`).

---

## include/seppia/memory_cost.h (420 строк)

Чистое ядро арифметики памяти (все функции constexpr, без исключений). Namespace `seppia::vram` + хвост `seppia::gpu`.

### Константы и базовые операции
- `k_size_max = SIZE_MAX`; `k_min_safety_bytes = 128 MiB`; `k_max_safety_bytes = 512 MiB`;
- `k_kv_resident_slab_pages = 512`; `k_kv_resident_plane_align_bytes = 256`;
- `min_size/max_size/clamp_size`;
- `sat_add(a,b)` — насыщающее сложение (`a > MAX - b ? MAX : a+b`);
- `sat_sub(a,b)` — насыщающее вычитание (не ниже 0);
- `sat_mul(a,b)` — насыщающее умножение (на GCC/Clang через `__int128`, иначе делением);
- `is_pow2_size(val)`;
- `align_up_sat(val, align)` — выравнивание вверх с насыщением (.align ≤ 1 → val);
- `align_pin_checked_bytes(bytes, page)` — выравнивание pin-байтов; 0 при переполнении (используется как «ошибка»).

### RAM-headroom и KV-resident
- `has_ram_headroom_bytes(total, avail, need, headroom)` — `total > 0 && need > 0 && need <= avail && (avail - need) >= headroom`;
- `vram_reclaim_deficit_bytes(need, free)` — `sat_sub(need, free)`;
- `kv_resident_slab_count(max_pages, slab_pages)` — ceil-деление;
- `kv_resident_plane_span_bytes(slab_pages, page_stride, align)` — `align_up_sat(sat_mul(...))`.

### Safety и floors
- `safety_bytes(raw)` — `clamp(raw/16, 128 MiB, 512 MiB)`;
- `wddm_steady_floor_bytes(vram)`: < 6 GiB → 448 MiB; < 10 GiB → 640 MiB; < 15 GiB → 960 MiB; иначе 1280 MiB (эмпирический «устойчивый пол» для WDDM-хостов);
- `usable_with_floor(free, floor, cap, fixed = 0, owned = 0)`:
  - `physical = sat_sub(free, floor)`;
  - `remaining = cap ? sat_sub(cap, owned) : physical`;
  - возврат `sat_sub(min(physical, remaining), fixed)`;
- `phase_peak(transient, scratch, initial_kv)` — `max(transient, scratch + initial_kv)`;
- `fits(budget, weights, experts, runtime, shared_host)` — каскадная проверка влезания четырёх компонент в бюджет (каждая seguinte вычитается).

### VRAM-проба (`VramProbeInput` → `VramHeadroom`)
Вход: `cuda_free_bytes`, `nvml_free_bytes`, `has_nvml_free`, `total_vram_bytes`, `host_effective_avail_bytes`, `is_wddm`, `is_unified_memory`, `explicit_reserve_bytes`, `has_explicit_reserve`, `user_vram_budget_bytes`, `process_used_bytes`.
Выход `VramHeadroom`: `free_bytes`, `steady_floor_bytes`, `startup_floor_bytes`, `effective_budget_bytes`, `usable_startup_bytes`, `usable_steady_bytes`.

`compute_headroom(in)`:
1. `free = has_nvml ? min(cuda_free, nvml_free) : cuda_free`; UMA → `min(free, host_effective_avail)`;
2. `steady_floor = explicit ? explicit_reserve : (wddm ? wddm_steady_floor(total) : 128 MiB)`;
3. `startup_floor = explicit ? explicit_reserve : max(safety_bytes(free), steady_floor)`;
4. `cap_safety = explicit ? min(explicit_reserve, 128 MiB) : 128 MiB`;
5. `eff_budget = effective_vram_budget_bytes(user_budget, process_used, cap_safety)`;
6. заполнение выхода через `usable_with_floor`.

`effective_vram_budget_bytes(user_budget, process_used, safety = 128 MiB)`: 0-бюджет → 0; иначе `max(1, sat_sub(user_budget, sat_add(process_used, safety)))`.

### Pin-бюджет хоста
`PinBudgetInput`: total/available/effective_available/commit_available RAM, pinned_bytes, pin_limit_bytes, pin_headroom_bytes, has_pin_limit_override, is_windows, is_wddm_host, is_unified_memory, platform_pin_budget (+ флаг).

`compute_pin_headroom_bytes(total, pin_headroom, is_wddm)`:
- total == 0 → 0;
- total < 4 GiB → `max(pin_headroom, total/4)`;
- WDDM → `max(pin_headroom, clamp(total/8, 2 GiB, 4 GiB))`;
- иначе (Linux-подобный) → `max(pin_headroom, clamp(total/16, 1 GiB, 2 GiB))`.

`compute_pin_budget(in) -> HostPinBudget {avail_headroom, commit_headroom, usable, effective_cap}`:
1. UMA → пустой (0);
2. `avail_headroom = compute_pin_headroom_bytes(...)`;
3. `pin_rem = sat_sub(pin_limit, pinned)`;
4. Windows: `commit_headroom = min(4352 MiB, total/4)`; `avail_cap = min(sat_sub(available, avail_headroom), sat_sub(commit_available, commit_headroom))`; `cap = min(avail_cap, pin_rem)`;
   иначе: `cap = min(pin_rem, sat_sub(effective_available, avail_headroom))`;
5. если нет override и задан platform-бюджет → `cap = min(cap, platform_pin_budget)`;
6. `usable = cap`; `effective_cap = min(pin_limit, pinned + cap)`.

### KV-extent (`KvExtentInput` → `KvExtent`)
Вход: `pages`, `fixed_bytes`, `granularity_bytes`, stride'ы и copies для K/V/aux/index-плоскостей, `uses_kv_resident`, `resident_slab_pages` (512), `resident_plane_align_bytes` (256), `host_page_bytes` (4096).
Выход: `vram_bytes`, `host_bytes`, `valid`.

`add_aligned_plane(pages, stride, copies, granularity, &total)` — добавить плоскость: `bytes = pages*stride` (с проверкой переполнения); pad до granularity; проверка остатка места; `total += (bytes + pad) * copies`; false при переполнении.

`compute_kv_extent(in)`:
- **не resident**: `total = fixed`; добавить K, V, aux, index плоскости (по одной, с granularity); `vram_bytes = total`, `host_bytes = 0`, valid;
- **resident** (slab-архитектура KV):
  1. в VRAM только index-плоскость (`add_aligned_plane(pages, index_stride, index_copies, granularity)`);
  2. `slab_pages = resident_slab_pages ?: 512`; `align_b = resident_plane_align ?: 256`; `slabs = kv_resident_slab_count(pages, slab_pages)`;
  3. `per_slab` = K + V + aux плоскости slab-размера (align_b);
  4. `aligned_slab = align_up_sat(per_slab, align_b)`; проверка насыщения;
  5. `pinned_slab` = `align_pin_checked_bytes(aligned_slab, host_page)` (0 если slab пуст); проверка переполнения `slabs * pinned_slab`;
  6. `vram_bytes = vram_total` (index), `host_bytes = slabs * pinned_slab`, valid.

### Reconcile страниц KV
`ReconcilePagesInput`: `planned_reserved_pages`, `initial_mapped_pages = 1`, `is_auto_ctx`, `free_vram_bytes`, `steady_floor_bytes`, `cap_bytes`/`has_cap`, `observed_used_bytes`, `elastic_reclaimable_bytes`, `host_pin_headroom_bytes`, `host_ram_headroom_bytes = SIZE_MAX`, `kv (KvExtentInput)`.

- `reconcile_pages_fits(in, base_ext, pages, avail_vram, avail_host)` — влезет ли расширение до `pages`: дельта VRAM (`sat_sub(next.vram, base.vram)`) ≤ avail_vram; для resident — дельта host ≤ avail_host;
- `reconcile_pages(in, max_iters = 31)`:
  1. `floor_pages = max(initial_mapped, 1)`; не auto-ctx или план ≤ пола → план;
  2. `raw_free = sat_sub(free_vram, steady_floor)`; с cap — `min(raw_free, sat_sub(cap, observed_used))`;
  3. `avail_vram = raw_free + elastic_reclaimable`; `avail_host = min(pin_headroom, ram_headroom)`;
  4. базовый extent на floor-страницах (невалиден → floor);
  5. если план влезает — план;
  6. иначе **бинарный поиск** максимального влезшего числа страниц: `lo = floor`, `hi = plan`; `mid = lo + (hi - lo + 1)/2`; fits → `lo = mid`, иначе `hi = mid - 1`; ≤ 31 итераций;
  7. возврат `lo`.

### `namespace seppia::gpu` (хвост)
- `k_kv_grow_steady_tokens = 8192`;
- `unbacked_growth_bytes(target, mapped, reclaimable)` — `sat_sub(sat_sub(target, mapped), reclaimable)` (сколько VRAM придётся занять без backing).

---

## include/seppia/weights.h (1090 строк)

Словарь форматов весов и дескрипторы тензоров. Namespace `seppia::weights`.

### Container / Role / Storage
- `enum class Container : uint8_t { safetensors, gguf }` — контейнер чекпойнта;
- `enum class Role : uint8_t { dense, expert, vision }` — роль тензора;
- `enum class Storage : uint8_t` — 34 физических storage-типа: `f32, f16, bf16, fp8_e4m3, u8, i8, i16, i32, i64, q4_0, q4_1, q5_0, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, mxfp4, nvfp4_ggml (== 21), fp8_e5m2, fp8_e8m0, q5_1, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, mxfp8_ggml`;
- таблица `k_storage_names` + static_assert-ы (34, плотность, `nvfp4_ggml == 21`);
- `is_float_storage(s)` — bf16/f16/f32; `is_e8m0_scale_storage(s)` — fp8_e8m0/u8.

### `enum class QuantFormat : uint8_t` — 40 логических форматов
`f32, f16, bf16, fp8_e4m3 (= fp8), fp8_e5m2, fp8_block, mxfp8, mxfp8_block32, mxfp6_e3m2, mxfp6_e2m3, mxfp4, nvfp4, int8, int4, exl3, aqlm, tq1_0, tq2_0, q4_0, q4_1, q5_0, q5_1, q8_0, q8_1, q2_0, q2_k, q3_k, q4_k, q5_k, q6_k, q8_k, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_nl, iq4_xs`.
Таблица `k_quant_format_names` (40 имён; «fp8» → fp8_e4m3) + static_assert-и плотности.

### EXL3-константы
- `Exl3DenseMode { native = 0, q8_0 = 1 }` + таблица;
- `Exl3Codebook { inst3 = 0, mcg = 1, mul1 = 2 }` + таблица;
- `k_exl3_mcg_mult = 0xCBAC1FED` (мультипликативный генератор кодовой книги MCG);
- флаги: `k_exl3_flag_strips = 1<<0`, `k_exl3_flag_shared_w13_suh = 1<<1`, `k_exl3_flag_moe_strips = 1<<2` (static_assert-ы непересечения).

### Layout-enum'ы
- `GateUpLayout { interleaved, split, nongated }`; `w13_rows(layout, inter)` = `nongated ? inter : 2*inter`;
- `DenseLayout { row_major = 0, s8tc_16x32 = 1 }` (s8tc = INT8 tensor-core тайл 16×32);
- `ExpertLayout { row_major = 0, s8tc_16x256 = 1, mxfp4_col_g32 = 2 }`;
- таблицы имён для всех трёх + `k_*_count` static_assert-ы.

### Активации экспертов
- `ActMode { none = 0, auto_pick, a16, f32, fp8, mxfp8, nvfp4, int8, q8_0, q8_k, q8_small, q8_tc, exl3_had128 }`;
- `struct ActConfig { ActMode decode = auto_pick, prefill = auto_pick; float scale = 0; }` (trivially copyable);
- `is_supported_moe_act_layout(layout, act)` — nongated ⇔ squared_relu_tanh; иначе ⇔ swiglu;
- `struct MoeShape { hidden, inter, experts, top_k, softcap_act, swiglu_limit, act = swiglu, act_clamp; matches(h,i,e,k) }`.

### Дескрипторы тензоров (trivially copyable)
**`struct Dense`**: `data, scales, zeros, row_map` (указатели), `rows, cols, group_elems`, `format = bf16`, `exl3_bits, exl3_codebook, exl3_flags`, `layout = row_major`, `strip_map, map_strips`, `global_scale = 1.0f`, `swizzled_scales`, `act (ActConfig)`.

**`struct Expert`**: `w13, w13_scale, w13_factor (float*), w2, w2_scale, w2_factor`, форматы `w13_format = w2_format = nvfp4`, `gate_up = interleaved`, `w13_layout = w2_layout = row_major`, exl3-поля, `w13_svh, w2_svh` (svh = scale-value-hierarchy? — доп. плоскости масштабирования).

**`struct PrefillWaveSource`** — абстракция волн MoE при prefill: `prepare_wave(wave_idx, stream) → Expert`, `finish_wave(wave_idx, stream)`.
**`struct PrefillMissStage`** — staged-эксперты для miss-слотов: `staged_experts`, `slot_table_dev`, `miss_slot_map_dev`, `wave_slots`, `wave_count = 1`, `waves (PrefillWaveSource*)`.

### QuantCap — битовые возможности формата
`none = 0; row_dequant_8bit = 1<<0; wgemm_q8 = 1<<1; kquant_fast = 1<<2; fast_fp8_expert = 1<<3; moe_s8tc = 1<<4; dense_s8tc = 1<<5; cpu_vnni_q8_0 = 1<<6; cpu_vnni_q8_k = 1<<7; block_scaled = 1<<8; iq_dp4a = 1<<9; grouped_proj = 1<<10; draft_q4_pack = 1<<11; dense = 1<<12; expert = 1<<13; vision = 1<<14; dense_tail_cols = 1<<15`.
Операторы `|` (QuantCap×QuantCap и uint32×QuantCap) + `has_cap(mask, cap)` — все `__host__ __device__`.

### FormatSpec + format_spec()
`struct FormatSpec { int qk = 1; int group_rows = 1; size_t block_bytes; bool needs_scales, needs_q8_sum; size_t dense_s8tc_tile_bytes, moe_s8tc_tile_bytes; int wgemm_q8_k_align; uint32_t caps; }`.

`constexpr FormatSpec format_spec(QuantFormat)` — полная таблица (qk = квант-блоков на строку, block_bytes = байт на блок):
- f32 {1,1,4}; f16 {1,1,2}; bf16 {1,1,2, caps: dense|vision|grouped|draft_q4};
- fp8_e4m3 {1,1,1, scales, dense|vision|grouped|draft_q4}; fp8_e5m2 {1,1,1, scales, нет caps};
- fp8_block {qk=128, group_rows=128, 128 B, dense|tail_cols|fast_fp8|block_scaled};
- mxfp8 {32,1,32, dense|vision|fast_fp8|block_scaled|grouped|draft_q4}; mxfp8_block32 {32,32,32, dense|tail|block_scaled|grouped};
- mxfp6_e3m2/e2m3 {32,1,24, scales, нет caps};
- mxfp4 {32,1,17, dense|dequant8|wgemm_q8|block_scaled|grouped, moe_s8tc_tile = 128};
- nvfp4 {16,1,8, scales, dense|vision|dequant8|block_scaled|grouped};
- int8 {1,1,1, scales, dense|vision|cpu_vnni_q8_0}; int4 {128,1,64, scales, dense|vision|dequant8};
- exl3 {128,128,0, scales, dense|dequant8}; aqlm {8,1,0, scales, нет caps};
- tq1_0 {256,1,54}; tq2_0 {256,1,66};
- q4_0 {32,1,18, dense_s8tc_tile 288, wgemm_q8_k_align 128}; q4_1 {32,1,20, q8_sum}; q5_0 {32,1,22, tile 352}; q5_1 {32,1,24, q8_sum}; q8_0 {32,1,34, tile 544, align 128, draft_q4}; q8_1 {32,1,36, q8_sum};
- q2_0 {64,1,18}; q2_k {256,1,84, moe_tile 1344, align 256}; q3_k {256,1,110, dense_tile 256, moe_tile 1760}; q4_k {256,1,144, q8_sum, tiles 320/2304, kquant_fast}; q5_k {256,1,176, q8_sum, dense_tile 384}; q6_k {256,1,210, dense_tile 448}; q8_k {256,1,292, q8_sum};
- iq1_s {256,1,50,q8_sum}; iq1_m {256,1,56}; iq2_xxs {256,1,66}; iq2_xs {256,1,74}; iq2_s {256,1,82}; iq3_xxs {256,1,98,q8_sum,dense_tile 256}; iq3_s {256,1,110,q8_sum,dense 288}; iq4_nl {32,1,18,tile 288}; iq4_xs {256,1,136,tiles 320/2176,kquant_fast}.

Производные:
- `k_format_specs` — массив 40 specs (constexpr-цикл);
- `count_formats_with_cap(cap)`; `k_dense_format_count == 30`, `k_expert_format_count == 29`, `k_vision_format_count == 6` (static_assert);
- static_assert-согласованность: tile-bytes ⇔ соответствующий cap; `qk/group_rows >= 1`;
- `has_cap(fmt, cap)` / `has_role(fmt, role)` — `__host__ __device__`.

### Байтовые вычисления
- `expert_scale_plane_bytes(fmt, rows, cols)`: int8/fp8_e4m3 → rows×4; fp8_block → (rows/128)×(cols/128)×4; mxfp8 → rows×(cols/32); mxfp8_block32 → (rows/32)×(cols/32); nvfp4 → rows×(cols/16); exl3 → cols×2; прочие → 0;
- `detail::checked_mul_bytes(a,b)` — optional-умножение с проверкой;
- `detail::dense_row_bytes(w, spec)`: q8_0 со scales → cols (при cols%32==0); dense_tail_cols → cols (при cols%16==0); иначе `(cols/qk) * block_bytes` (при cols%qk==0);
- `detail::dense_scale_row_bytes(w)`: fp8_e4m3/int8 → 4; int4 → (cols/group)×2 (group ∈ {128,32}); q8_0 → (cols/32)×2; mxfp8(_block32) → ceil(cols/32); fp8_block → ceil(cols/128)×4; nvfp4 → cols/16; прочие → nullopt.

### `slice_rows(w, row_off, rows, allow_null_data = false) -> optional<Dense>`
Срез dense-тензора по строкам:
1. отбраковка: null data (без allow), невалидные границы, `row_map`/`strip_map` присутствуют, exl3-формат, нет dense-cap → nullopt;
2. **s8tc_16x32-ветка**: валидация (нет scales/zeros/group, tile != 0, cols%32==0, cols%qk==0, row_off%16==0, rows%16==0); `data += (row_off/16) * (cols/32 * tile_bytes)`;
3. **row_major-ветка**: `block_bytes != 0`; `group_rows > 1` → row_off кратен group_rows; int4 → group ∈ {128,32} (zeros только при 128); прочие форматы → group == 0 и нет zeros; согласованность scales-указателя с `needs_scales`;
4. `data += row_off * dense_row_bytes`; `scales += (row_off/group_rows) * scale_row_bytes`; `zeros += row_off * ((cols/128 + 1)/2)`;
5. swizzled_scales (mxfp8/nvfp4): при row_off%128==0 и rows%128==0 — `grp = 16 (nvfp4) | 32 (mxfp8)`; `sf_col_tiles = (cols/grp + 3)/4`; `tile_row_bytes = sf_col_tiles * 512`; `swizzled += (row_off/128) * tile_row_bytes`.

### Валидаторы
- `validate_dense(w, expected_k = 0, allow_row_map = true)` — бросает `runtime_error` при: пустом матрице, неподдерживаемом dense-формате, несовпадении cols, запрещённом row_map, невалидном `global_scale` (finite, > 0; != 1 только для nvfp4), невалидном `act` (scale finite ≥ 0; override только nvfp4), рассогласованных layout-правилах (s8tc/bf16/fp8/int8/int4/exl3/tail-cols/qk-выравнивание/scales-наличие);
- `validate_expert(e, hidden, inter, experts, top_k)` — nullptr-проверки w13/w2, валидность shape (top_k ≤ experts), затем `check_role` для w13 и w2: cap expert, scales-наличие (кроме exl3), fp8_block → dims %128 + w13 split-layout + inter%128; mxfp8_block32 → dims %32 + split + inter%32; qk-выравнивание; s8tc_16x256 → tile != 0, rows%16, cols%256, split w13 inter%16.

### Имена/парсинг
`name_of/parse_storage`, `name_of/parse_quant_format` (алиас "fp8_e4m3"), `parse_dense`/`parse_expert` (фильтр по cap), `name_of/parse_exl3_dense`, `name_of/parse_dense_layout`, `name_of/parse_expert_layout`, `name_of/parse_gate_up_layout`, `name_of/parse_exl3_codebook`.

### `storage_bytes(type, row_elems, rows = 1)`
Таблица (qk, block_bytes) для всех 34 storage-типов (см. выше); валидация `row_elems % qk == 0`; `rows == 0` → 0; проверка переполнения `blocks_per_row * block_bytes * rows` → nullopt; возврат байт.

### `squeeze_trailing_ones(shape, min_rank = 1)`
Усечение хвостовых единиц из rank-shape (safetensors-специфика): пока `rank > min_rank && shape[rank-1] == 1` — `--rank`; возврат subspan.

---

## include/seppia/engine.h (564 строки)

Публичный контракт движка + image-математика решётки. Namespace `seppia::image` + `seppia`.

### Часть 1: `seppia::image` — решётка vision-входа
- `enum class ResizePolicy : uint8_t { area_u8 = 0, max_side_deferred_f32 = 1, smart_resize_deferred = 2 }` — политика ресайза изображения;
- `enum class AlphaBg : uint8_t { checkerboard = 0, white = 1 }` — фон для альфа-каналов;
- `struct GridDims { int rows, cols, tokens; operator==; }` (trivially copyable);
- `constexpr int round_half_even_pos(double x)` — banker's rounding для неотрицательных: `lo = (int64)x; frac = x - lo; frac > 0.5 → lo+1; frac == 0.5 && lo нечётно → lo+1; иначе lo`;
- `constexpr double constexpr_sqrt_pos(double x)` — итеративный sqrt (64 итерации Ньютона, стартовое `g = max(x, 1)`), для x ≤ 0 → 0 (constexpr-безопасно, без <cmath>);
- `struct GridSpec` — спецификация vision-решётки: `tile_px = 40`, `row_extra_tokens`, `image_extra_tokens`, `min_pixels`, `max_tokens = 4096`, `max_side_px`, `resize_policy = area_u8`, `alpha_bg = checkerboard`;
  - **`constexpr GridDims dims(height_px, width_px) const`**:
    - невалидные размеры/отрицательные extra → пустой `{0,0,0}`;
    - `step = tile_px > 0 ? tile_px : 40`;
    - **smart_resize_deferred**: `rows/cols = round_axis(h/w, step)`; `tiles = rows*cols`; `cap = max_tokens ?: 4096`; если `tiles > cap` — пересчёт через `floor_root(cap*h/w)` и `floor_root(cap*w/h)`; если `min_pixels > 0 && tiles <= (min_pixels-1)/tile_area` — расширение до min_pixels (`1 + floor_root((min_pixels*h - 1)/w/tile_area)` и симметрично); финальный кламп `rows*cols <= cap` (делёжная коррекция по большей стороне);
    - **иначе (area_u8/max_side)**: если `max_side_px > 0 && longest > max_side` — масштабирование сторон через `round_axis(side*max_side, longest)`; `rows = 1 + (h-1)/step`, `cols = 1 + (w-1)/step`;
    - `count = rows * (cols + row_extra_tokens) + image_extra_tokens`; вне int-диапазона → пустой; возврат `{rows, cols, count}`;
  - `constexpr int tokens(h, w)` — `dims(h,w).tokens`;
  - приватно: `round_axis(numerator, denominator)` — round-half-even для `num/den` (`twice_remainder > den || (== den && whole нечётно)` → +1, минимум 1); `floor_root(value)` — целочисленный корень через `bit_width`-стартовую точку + итерации Ньютона (`root = (root + value/root)/2` пока `root² > value`);
  - static_assert trivially-copyable для GridDims/GridSpec.

### Часть 2: `seppia` — контракт Engine

#### `class TokenConstraint` (абстракция грамматических/словарных ограничений)
Чистые виртуальные: `is_active()`, `fill_bitmask(uint32_t* dst_words, int word_count)` (заполнить битовую маску допустимых токенов), `try_accept(int32_t token)`, `accept(int32_t token)`, `checkpoint() -> int`, `rollback_to(int mark)`.
С дефолтами: `may_activate_mid_round() → false`; `may_activate_within(tokens) → may_activate_mid_round()`; `remaining_before_forced_close() → -1`; `pending_forced_tokens() → {}`; `commit() {}`.

#### `struct Sampling`
`temperature = 1.0f`, `top_p = 1.0f`, `optional<int> top_k`, `min_p = 0`, `presence_penalty = 0`, `frequency_penalty = 0`, `repeat_penalty = 1.0f`, `repeat_last_n = 0`, `vector<pair<int32_t,float>> logit_bias`, `optional<uint64_t> seed`, `bool logprobs`, `int logprobs_top_k`, `span<const int32_t> forced` (принудительные токены), `shared_ptr<TokenConstraint> constraint`.
Методы: `has_penalties()` (presence/frequency != 0 или repeat != 1); `has_logit_modifiers()` (penalties или непустой logit_bias).
`k_max_logit_bias = 1024`.

#### Мультимодальность
- `struct PromptImageDigest { image::GridSpec grid; array<uint64_t,4> sha256; bool valid; }`;
- `struct PromptImage { int token_pos, height_px, width_px; shared_ptr<const vector<uint8_t>> rgb; PromptImageDigest cached_digest; }`;
- `struct Prompt { span<const int32_t> ids; span<const PromptImage> images; array<int,4> checkpoint_splits; int checkpoint_split_count; uint64_t tenant_ns; bool cache_parkable = true; bool cache_prompt = true; tenant_key() -> tier::TenantKey{tenant_ns, cache_parkable}; }`.

#### Reuse/finish
- `enum class ReuseMode { none, extend, checkpoint, parked }` + таблица + `name_of` (режимы повторного использования KV-кэша);
- `enum class FinishReason { stop, length, ctx_limit, cancelled }` + таблица + `name_of`.

#### `struct GenerateStats`
`prompt_tokens, reused_tokens, cache_created_tokens, generated_tokens` (int), `prefill_s, decode_s, ttft_s, queue_wait_s` (double), `spec_rounds, spec_draft_tokens, spec_accepted_tokens` (int), `reuse`, `reuse_location`, `finish`.

#### `struct TokenLogprob { Alt{token_id, logprob}; token_id; logprob; vector<Alt> top; }` — logprobs по токенам (top отсортирован по убыванию).

#### `struct WarmStats { prefix_tokens, reused_tokens; reuse; prefill_s; parked; tier::Fingerprint fingerprint; tier::Stats parking; }`.

#### LoRA
- `enum class LoraMode { folded, dynamic }` + таблица + `name_of`;
- `struct LoraAdapterSpec { string id; path path; float strength = 1; LoraMode mode = folded; }`;
- `struct LoraAdapterInfo { string id; string path_utf8; float strength; LoraMode mode; }`.

#### `struct PerfGates` — строковое состояние всех гейтов (decode_graph, spec_graph, mega_graph, wide_suffix, batch_tree, l2_hints, l2_persist, prefill_gemm_pin, sliding_l2_split, moe_mma) + `live_graph_inst_count` + `fallback_notes`.

#### `struct SpillStats` (trivially copyable)
`is_active`, `mode (SpillMode)`, `hit_pct`, `cpu_misses`, `promotions`, `crossover_tokens`, `miss_frac_ema`, `measured_pcie_gbps`, `off_gpu_expert_bytes`, `elastic_layers`, `spilled_layers`, `min_layer_live_slots`, `max_layer_slots`, `direct_experts`.

#### Memory-интроспекция
- `enum class MemoryTier : uint8_t { vram = 0, pinned_ram = 1, system_ram = 2, disk = 3 }` + `name_of`;
- `struct MemoryTierBudget { tier, label, total_bytes, used_bytes, budget_cap_bytes, floor_bytes, pinned_bytes; }`;
- `struct MemorySegment { tier, kind, owner, label, used_bytes, reserved_bytes, slots_used, slots_max; }`;
- `struct LayerResidency { u16 layer_idx, gpu_slots, total_slots; }` (trivially copyable);
- `struct MemoryMap { vector<MemoryTierBudget> tiers; vector<MemorySegment> segments; vector<LayerResidency> layers; }`.

#### `struct LiveStats` — полный снимок живого движка (для `/v1/stats`-эндпоинтов):
идентичность GPU (`model_id`, `gpu_name`, `gpu_pci_bus_id`, `gpu_cc`, `gpu_has_sm120a`, `gpu_sms`, `mem_bw_gbps`), память (`vram_used_bytes`, `vram_total_bytes`, `ready_s`), точность (`precision_name`, `dense_summary`), слои (`resident_layers`, `total_layers`, `embed_on_host`), KV (`kv_format`, `kv_bytes`, `kv_vmm_committed_bytes`, `kv_vmm_reserved_bytes`, `kv_mapped_pages`, `kv_reserved_pages`, `kv_resident_active`, `kv_resident_pages`, `kv_resident_hit_pct`), MoE-кэш (`moe_cache_live_slots`, `moe_cache_max_slots`, `moe_cache_direct_experts`), скорость (`live_prefill_tok_s`, `live_decode_tok_s`), контекст (`max_ctx_tokens`, `used_ctx_tokens`, `prefill_chunk_tokens`), слоты (`active_slots`, `max_slots`), drafter (`drafter`, `drafter_label`, `drafter_is_auto`, `drafter_min_confidence`, `drafter_workspace_bytes`), edits/vision (`edit_kind`, `has_vision`, `pruned_unembed_active`), батчинг (`batch_size_current`, `batch_size_max`, `preemptions`, `parked_requests`), `perf_gates`, `spill`, `active_loras`, `parking`, `last_request` (GenerateStats), `memory_map`.

#### `struct Options` — параметры открытия движка
`model_path`; `vision_path`, `ple_path`, `ple_io` (PleIoPreference), `ple_cache_bytes`; `loras (vector<LoraAdapterSpec>)`; `device_index = 0`; `use_cuda_graphs = true`; `strict_fastpath = false`; `use_pruned_unembed = true`; `kv_grow = true`; `kv_resident_mode` + `kv_resident_tokens`; `allow_prompt_skip = true`; `max_batch_slots = 0`; `cache_isolation = global`; `itl_target_ms = 0`; `kv_idle_reclaim_ms = 60000`; `use_multi_slot_spec = true`; `vram_budget_bytes = 0`; `vram_reserve_bytes`; `moe_host_bytes`; `spill_mode = auto_pick`; `lm_head_q6 = false`; `peer_gpu_ids`; `plan_reclaim_bytes`; `kv_pool_tokens` + `kv_pool_floor_tokens`; `preset` + `overrides` (gpu::Preset/Overrides); `layer_policy_spec`; `weight_overrides` (weights::LayerOverrides); `drafter` (draft::Settings); `tier` (tier::Settings); `edit` (weights::edit::Settings); `extra_weights`; `verify_pack = false`; `prefer_vision_resident = false`; `checkpoint_slots`.

#### `class Engine` — абстрактный движок
Чистые виртуальные: `model_id()`, `max_ctx_tokens()`, `has_vision()`, `live_stats()`, `generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel, on_prefill, on_token_logprobs, on_prefill_progress)`.
С дефолтами: `supports_logprobs() → false`; `supports_prompt_logprobs() → false`; `supports_batched_submit() → max_batch_slots() > 1`; `max_batch_slots() → 1`; `vision_grid() → {}`; `supports_sliced_vision() → false`; `vision_tile_px() → vision_grid().tile_px`; `device_indices() → {device_index_}`; `resident_vram_bytes() → 0`; `can_sleep_to_ram() → false`; `sleep_to_ram/wake_from_ram → false`; `is_parked() → false`; `clear_caches(mask)` no-op; `flush_kv_to_disk() → 0`; `max_batch() → 1`; `set_max_batch_limit(n) → (n == 1)`; `is_healthy() → true`; `memory_map() → {}`;
`warm_prefix(prefix)` — реализация по умолчанию: `generate(Prompt{prefix,...}, 0 токенов, ...)` + сбор WarmStats.
Защищённое поле: `int device_index_ = 0`.

#### Фабрика (при `SEPPIA_HAS_CUDA`)
- `std::unique_ptr<Engine> open_engine(const Options&)` — основной вход в движок (реализация в `src/engine/`);
- `std::optional<path> find_dflash2(const path& model_path)` — поиск dflash2-драфтера в каталоге модели.
