# deep_05 — src/nn + src/models/common

Пофайловый разбор слоя `src/nn/` (примитивы nn::Ctx) и `src/models/common/` (общая инфраструктура моделей: loader, sampler, spec, kv_*, elastic, expert_tier, dflash2, spill, vision, hybrid).
## src/nn/attn.cpp (88 строк)

Обёртки nn::Attention над kernels::attn. `seppia::nn`.

### Внутренние хелперы (анонимный неймспейс)
- **`bind_kv_decode(dst, kv, default_window, default_log_scaling)`** — заполнение kernels::attn::Decode из KvView: k/v/aux/sinks/win, format, cache_rows = kv.capacity_rows, kpos, window = kv.window > 0 ? kv.window : default_window, log_scaling = default_log_scaling.
- **`bind_kv_prefill(dst, kv, default_window)`** — то же для Prefill.

### Методы Attention
- **`workspace_bytes(max_m, format)`** — kernels::attn::workspace_bytes(resolve_facts(facts), resolve_paths(paths), max_m, max_ctx_tokens, format, shape).
- **`decode(c, args)`** — args.m ≤ 0 → return; m > k_max_decode_m → std::invalid_argument; resolve facts/paths; ctx_rows = call.cache_rows > 0 ? : max_ctx_tokens; wb = workspace_bytes(...); detail::bind_scratch(c, call.workspace, wb) (false при measuring → return); kernels::attn::decode(call, f, p, c.stream).
- **`decode(c, args, kv, counters, counter_bytes)`** — call.shape = shape; bind_kv_decode(call, kv, window, log_scaling); counters != null → подстановка workspace.counters; decode(c, call).
- **`prefill(c, args)`** — tokens ≤ 0 || c.is_measuring() → return; kernels::attn::prefill(args, facts, paths, stream).
- **`prefill(c, args, kv)`** — call.shape = shape; bind_kv_prefill; prefill(c, call).

## src/nn/attn.h (67 строк)

Интерфейс Attention-примитива. `seppia::nn`. Зависит от kernels/attn/attn.h, nn/ctx.h, nn/tensor.h, seppia/{gpu_facts,kv}.h.

- **`KvView`** (trivially copyable) — {void* k/v/aux/k_sink/v_sink/k_win/v_win; int64_t* kpos; kv::Format format = bf16; int64_t capacity_rows; int window}; is_sliding() = window > 0; is_sealed() = kv::is_sealed(format); static from_cache(cache, full_visit_idx) — выборка кэша по полному индексу визита.
- **`Attention`** (trivially copyable) — {const gpu::Facts* facts; const gpu::Paths* paths; kernels::attn::Shape shape; int max_ctx_tokens; int window; bool log_scaling}; workspace_bytes(max_m, format); decode ×2; prefill ×2 (сигнатуры в .cpp).

## src/nn/ctx.h (163 строки)

Ctx — bump-аллокатор scratch-памяти на forward + Tap-хуки. `seppia::nn`. Зависит от core/bump.h, nn/tensor.h, seppia/types.h, weights/tile_layout.h.

- **`detail::throw_bad_scope(off, cur)`** — std::logic_error "Ctx::rewind_to: LIFO violation".
- **`TapScalar = Bf16`**.
- **`Tap`** — {Fn fn (void(*)(void* ctx, int slot, const TapScalar* x, int rows, int row_begin, Stream)); void* ctx; int slot_base}; active() = fn != null; shift(delta); emit(slot_offset, x, row_begin, stream) — вызов fn при active.
- **`Workspace`** — {void* data; size_t bytes}.
- **`Ctx`** (move-only, не копируется) — {Bump scratch; size_t peak_bytes; Stream stream; Tap tap; weights::Q8WorkspaceView q8_ws}; measure(tap) — Bump::measure(); over(mem, bytes, s, tap, q8) — Bump::over; is_measuring() = scratch.base == null; alloc<T>(rows, cols, align = 256) — scratch.alloc + обновление peak_bytes → Tensor<T>; alloc_ws(bytes, align) → Workspace; **`Scope`** — RAII: {Ctx* ctx; size_t saved}; move-only; rewind() — exchange(ctx, null) → c->rewind_to(saved); деструктор reset_nothrow (rewind если saved ≤ offset); scope() → Scope{this, scratch.offset}; rewind_to(off) — off > offset → throw_bad_scope; обновление peak; scratch.offset = off; total_bytes(align = 256) — align_up(max(offset, peak)).
- **`PrefillMeasureGrid`** (trivially copyable) — {array<int, 32> values; int count}; begin()/end(); constexpr prefill_measure_grid(cap) — фиксированный набор кандидатов {cap, cap−1, cap−15, 1024, 1023, 512, 511, 256, 255, 129, 128, 127, 97, 96, 95, 65, 64, 63, 49, 48, 47, 33, 32, 31, 17, 16, 15, 9, 8, 1}, фильтрация m < 1 || m > cap и дублей, до 32 точек.

## src/nn/tensor.h (90 строк)

Лёгкий Tensor<T> над scratch-памятью. `seppia::nn`.

- **`detail::throw_oob(op, r0, n, rows)`** — std::out_of_range; **`throw_bad_view(got, want)`** — std::invalid_argument.
- **`Tensor<T>`** (trivially copyable для float/Bf16/F16) — {T* data; int rows; int cols}; конструкторы: default, (p, r, c), const-U-конверсия, reinterpret-конверсии между class-типами одного размера (SFINAE-ограничения); empty(); has_data(); numel(); bytes(); row(r); as<U>() — reinterpret с static_assert одного размера; slice(r0, n) — OOB-проверка → throw_oob; view_as<U>(r, c) — проверка r·c·sizeof(U) == bytes() → throw_bad_view.

## src/nn/internal.h (57 строк)

Внутренние хелперы nn-слоя. `seppia::nn::detail`.

- **`enum OutKind : uint8_t { write_y, add_h }`**.
- **`as_bf16/as_f16`** — reinterpret Bf16/F16 ↔ __nv_bfloat16/__half.
- **`effective_chunk(rows, chunk_rows)`** — chunk_rows ∈ (0, rows) ? chunk_rows : rows.
- **`resolve_facts/resolve_paths`** — static default при null-указателе.
- **`bind_scratch<Wb>(c, ws, wb)`** — ws.scratch != null → !is_measuring(); иначе alloc_ws(wb.scratch_bytes); counters: ws.counters == null && wb.counter_bytes > 0 → alloc + cudaMemsetAsync(0); measuring → false; возврат true.

