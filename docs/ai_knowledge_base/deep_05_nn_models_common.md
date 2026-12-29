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

## src/nn/dispatch.h (202 строки)

Диспетчер путей выполнения linear/head/moe/mlp. `seppia::nn`. Зависит от kernels/moe/moe.h, seppia/{gpu_facts,types,weights}.h, weights/tile_layout.h.

### Константы/enums
`k_w4a4_min_tokens = 16`. **`enum LinearPath : uint8_t`** — bf16_row1, mxfp8_lt, nvfp4_lt, block_gemm_120a, mx_mma, fp8_a16, gemv, native_fp8, native_wide, q8_tc, fp8_dequant, w8a8, small_gemm_q8, bf16_dequant. **`enum HeadPath : uint8_t`** — exl3_gemv, mxfp8_lt, block_gemm_120a, mx_mma, fp8_a16, gemv, small_gemm_q8_strip, mx_mma_strip, gemv_strip, bf16_dequant. **`enum PrefillGemmKind : uint8_t`** — nvfp4, mxfp4_120a, mxfp8_120a, fp8, q8, int8, bf16. **`enum SplitMlpPath : uint8_t`** — fused_mx_mma_pair, separate_linear_swiglu.

### Структуры
- **`QuantAct`** (trivially copyable) — {ActMode kind; const void* data; const void* scales; size_t ws_bytes; int rows; int cols; bool has_sum; bool has_bf16_source}; valid() = kind != none; static fused(kind, data, scales, rows, cols, ws_bytes, has_sum).
- **`k_dispatch_has_sm120a`** — true при SEPPIA_HAS_SM120A или без CUDA.
- **`detail::probe_dense_for_measure(w)`** — копия Dense с заменой null data/scales на статический 16-байтовый буфер (для measure-проходов).
- **`moe_launch_config(facts, paths)`** — kernels::moe::LaunchConfig{cc, sms, smem_block_optin_bytes, has_fp8, has_clusters, pdl = paths.pdl && facts.has_pdl, l2_evict_first, block_scaled_mma = paths.moe_mma == block_scaled_120a && facts.has_block_scaled_mma, split_down = paths.moe_down == split_k}.
- **`supports_row_dequant_8bit_format(w)`** — cap row_dequant_8bit; mxfp4: row_major && cols % qk == 0; int4: row_major && group_elems == 128 && scales && cols % 128 == 0; nvfp4: row_major && (data null || scales) && cols % qk == 0; exl3: strip_map null, rows/cols % 128 == 0, exl3_bits ∈ {2,3,4,6,8}, codebook == mcg; иначе cols % qk == 0.
- **`LinearDispatchArgs`** — {const Dense& w; int rows; const Facts&; const Paths&; bool x_aligned16 = true; const QuantAct* prefill_act; bool allow_block_scaled_lt = true; allow_native_wide = true; prefer_a16_decode = true}.
- **`HeadDispatchArgs`** — {w; rows; facts; paths; allow_mxfp8_lt = true; x_aligned16 = true}.
- **`MoeDispatchArgs`** — {QuantFormat format = bf16; GateUpLayout layout = split; is_gate_up = true; rows; const LaunchConfig&; const MoeShape&; force_bf16; has_non_nvfp4_factor}.
- **`MlpDispatchArgs`** — {const Dense& fc1_w; const Dense& up_w; Activation act = swiglu; has_bias; act_clamp; hidden; rows; facts; paths; allow_native_wide; prefer_a16_decode}.

### Объявления
`pick_linear_path`, `pick_head_path`, `pick_moe_path`, `pick_mlp_path`, `preferred_quant_act_kind(w, rows, facts, paths, allow_block_scaled_lt)`, `supports_fused_quant_act(w, rows, kind, facts, paths, allow_block_scaled_lt)`.

## src/nn/dispatch.cpp (593 строки)

Реализация выбора путей. `seppia::nn` (анонимный неймспейс + extern).

### Внутренние константы/предикаты
`k_head_strip_max_rows = 128`; `k_exl3_dense_max_m_pass = 16`; `k_wgemm_tn = 128`; `k_fmt_nvfp4 = 0`, `k_fmt_mxfp8 = 1`, `k_fmt_fp8_block = 3`.
- **`is_exl3_dense_bits(bits)`** — 1/2/3/4/5/6/8.
- **`is_mx_decode_format(fmt)`** — mxfp8/mxfp8_block32/fp8_block/nvfp4/bf16.
- **`is_block_gemm_120a_format(fmt)`** — mxfp8/mxfp8_block32/fp8_block/nvfp4.
- **`is_aligned_16(p)`**; **`is_native_format(fmt)`** — bf16/fp8/int8.
- **`exl3_supports_gemv_cpu(w, rows)`** — exl3, 1 ≤ rows ≤ 16, row_map null, rows/cols % 128 == 0, bits ∈ dense-set, strip_map-валидность, codebook == mcg.
- **`supports_bf16_row1_dot_cpu(w)`** — bf16, rows == 1, cols > 0 && % 8 == 0, row_map null, data null || 16-выравнена.
- **`supports_fp8_a16_cpu(w, m)`** — 1 ≤ m ≤ k_fp8_a16_max_m, fp8 row_major, data/scales, cols % 16 == 0.
- **`supports_gemv_cpu(w, rows)`** — exl3 → exl3_supports_gemv_cpu; mx-форматы → false; rows ∈ 1..k_max_decode_m; не-native → (layout != s8tc_16x32 || row_map null); native → row_major, zeros/group null, cols ≥ 256 && % 256 == 0, bf16 || scales, data 16-выравнена.
- **`supports_native_wide_gemv_cpu(w, rows)`** — max_m = bf16 ? k_native_wide_bf16_max_m : k_max_batch_decode_m; k_max_decode_m < rows ≤ max_m; bf16/int8; row_major; cols % 256 == 0.
- **`supports_small_gemm_q8_cpu(w, m)`** — k_max_decode_m < m ≤ k_small_gemm_max_m; s8tc_16x32; row_map null; cols ≥ 256 && % 256 == 0; s8tc_supports_format.
- **`can_fast_mx_weight(w)`** — не bf16, cols % 256 == 0, data 16-выравнена, scales выравнены (маска 3 для fp8_block/nvfp4, иначе 1).
- **`can_native_fp8(w, step, facts)`** — has_fp8, fp8 row_major, scales без zeros, step > k_fp8_a16_max_m, rows ≥ 64, cols ≥ 256 && % 16 == 0.
- **`can_nvfp4_lt(w, step, facts, allow_block_scaled_lt, prefer_a16_decode)`** — prefer_a16_decode && act.decode == a16 && step ≤ k_mx_mma_max_m → false; иначе block_scaled_mma && nvfp4 row_major && act.prefill != a16 && scale > 0 && (!prefer_a16_decode || step > k_max_batch_decode_m) && row_map null && rows % 16 == 0 && cols % 32 == 0 && scales/data-выравнены.
- **`fast_smem_fits(policy, smem_bytes)`** — limit = smem_block_optin_bytes > 0 ? : 101376.
- **`wgemm_fp8_smem_bytes(fmt, k, tm, is_up)`** — fp8_block: bk = (is_up && tm == 128) ? 128 : 64; 3·(tm·bk + 128·bk); иначе w_stages = mxfp8 ? 4 : 3; sc_bytes = mxfp8 ? 128·(k/32) : 0; 3·tm·128 + w_stages·128·80 + sc_bytes.
- **`wgemm_int8_smem_bytes(fmt, k, tm)`** — tm ≤ 32: a_stages = nvfp4 ? 3 : 2; sc = nvfp4 ? 0 : 128·(k/32); a_stages·tm·128 + 3·128·80 + sc; иначе: w_stages = nvfp4 ? 3 : 2; w_stride = nvfp4 ? 48 : 80; a_stages·tm·64 + w_stages·128·w_stride.
- **`wgemm_q8_smem_bytes(tile_m, fmt)`** — eff_m = q8_0 ? 32 : tile_m; wstride: q8_0 → 144; q5_k/q6_k → 112; q2_k → 48; иначе 80; 2·(eff_m·128) + 2·(eff_m·32) + 2·(128·wstride).
- **`k_block_nvfp4_128_smem = 4·(128·64 + 128·64 + 128·8 + 128·8)`**; **`k_block_mxfp8_128_smem`** — 2·round256(128·128 + 128·128 + 128·4 + 128·4); **`k_wgemm_mxfp4_128_smem = 128·136·2`**; **`k_wgemm_mxfp8_128_smem`** — round256-выражение.
- **`can_w8a8_linear(w)`** — row_map null, rows ≥ 512, cols % 32 == 0; int8: cols ≥ 512, row_major, scales, без zeros/group, data-выравнена; иначе cols ≥ 1024 && supports_row_dequant_8bit_format.
- **`can_prefill_fp8_dequant(w, step, facts, prefer_a16_decode)`** — min_step = (!prefer && nvfp4) ? 16 : 64; has_fp8, step ≥ min_step, row_map null, rows ≥ 64, cols ≥ 256 && % 16 == 0, row_dequant_8bit.
- **`supports_block_gemm_120a_dispatch(w, m, facts, paths, allow_small_nvfp4 = false)`** — !k_dispatch_has_sm120a → false; block_scaled_mma && paths.dense_mma == block_scaled_120a; формат из block_gemm_120a-набора; row_major; data⇒scales; cols % 128 == 0; data 16-выравнена; need_smem (nvfp4 ? k_block_nvfp4_128_smem : k_block_mxfp8_128_smem) ≤ limit; nvfp4: act.prefill != a16; (!allow_small && act.decode == a16 && m ≤ k_mx_mma_max_m) → false; scales 8-выравнены; allow_small_nvfp4 || m > k_max_batch_decode_m; mxfp8/mxfp8_block32: scales 4-выравнены, m > k_max_batch_decode_m, !supports_mxfp8_cublaslt_shape; fp8_block: m > k_max_batch_decode_m.
- **`supports_mx_mma_dispatch(w, m, facts, paths, pair_rows = false)`** — cc ≥ 80, 1 ≤ m ≤ k_mx_mma_max_m; mx-decode-формат; row_major; data; (row_map && (pair_rows || bf16)) → false; cols % 16 == 0; data 8-выравнена; bf16: dense_m1 == tensor_core && m ≤ k_max_decode_m; dense_m1 == cuda_core → false; scales обязательны; mxfp8: cols % 32 == 0; !can_fast_mx_weight → (row_map null && m ≤ k_max_decode_m); иначе true.
- **`supports_mx_mma_pair_dispatch(w_gate, w_up, m, facts, paths)`** — одинаковые format/rows/cols + оба supports_mx_mma_dispatch(pair_rows = true).

### pick_linear_path(a) — порядок приоритетов
1. prefill_act int8 + int8 row_major + условия → **w8a8**.
2. x_aligned16 && bf16_row1 → **bf16_row1**.
3. allow_block_scaled_lt && supports_mxfp8_cublaslt_shape → **mxfp8_lt**.
4. can_nvfp4_lt → **nvfp4_lt**.
5. supports_block_gemm_120a_dispatch(!prefer_a16_decode) → **block_gemm_120a**.
6. !prefer_a16_decode && nvfp4 && can_prefill_fp8_dequant → **fp8_dequant**.
7. (rows ≤ k_max_decode_m && row_map null || x_aligned16) && supports_mx_mma_dispatch → **mx_mma**.
8. supports_fp8_a16_cpu → **fp8_a16**.
9. supports_gemv_cpu → **gemv**.
10. can_native_fp8 → **native_fp8**.
11. allow_native_wide && cc ≥ 80 && supports_native_wide_gemv_cpu → **native_wide**.
12. cc ≥ 80 && supports_small_gemm_q8_cpu → **small_gemm_q8**.
13. can_prefill_fp8_dequant → **fp8_dequant**.
14. rows ≥ k_q8_tc_min_m && supports_q8_tc_gemm_shape → **q8_tc**.
15. exl3 && rows < 64 && gemv(1) → **gemv**.
16. cc ≥ 80 && rows ≥ (int8 ? 33 : 64) && can_w8a8_linear → **w8a8**.
17. иначе **bf16_dequant**.

### pick_head_path(a)
exl3_gemv → mxfp8_lt (allow_mxfp8_lt && cublaslt shape) → block_gemm_120a → mx_mma (rows ≤ k_mx_mma_max_m && dispatch) → fp8_a16 → gemv → small_gemm_q8_strip (cc ≥ 80, rows ≤ 128) → mx_mma_strip (x_aligned16, rows ≤ 128) → gemv_strip (не bf16, rows ≤ 128) → bf16_dequant.

### pick_moe_path(a)
force_bf16 → bf16. SM120A-блок: nvfp4 (tokens ≥ 16, block_scaled_mma, gate_up interleaved+swiglu, k/n % 128/128, smem fits) → **nvfp4**; mxfp4 (!has_non_nvfp4_factor, tokens ≥ 16, is_supported_moe_act_layout) → **mxfp4_120a**; mxfp8-блок (tokens > k_max_decode_m, …) → **mxfp8_120a**. Затем: has_fp8 && act layout → fp8_block/nvfp4/mxfp8 → **fp8**; cc ≥ 80 && wgemm_q8_supported_shape → **q8**; cc ≥ 80 && nvfp4/mxfp8 && int8 smem ≤ 49152 → **int8**; иначе **bf16**.

### pick_mlp_path(a)
act != swiglu || has_bias → separate. is_split = up_w.rows > 0: split → gate/up из w; иначе act_clamp != 0 || hidden ≤ 0 || fc1_w.rows != 2·hidden → separate; slice_rows gate/up. !supports_mx_mma_pair_dispatch → separate. split: pick_linear_path(gate) != mx_mma || pick_linear_path(up) != mx_mma → separate; иначе fused. non-split: rows ∈ [2, 16] → separate; pick_linear_path(fc1) != mx_mma → separate; иначе **fused_mx_mma_pair**.

### preferred_quant_act_kind / supports_fused_quant_act
- **preferred_quant_act_kind** — rows ≤ k_max_decode_m || data null → none; по pick_linear_path: mxfp8_lt → mxfp8; native_fp8/fp8_dequant → fp8; q8_tc → q8_tc; w8a8 → int8; small_gemm_q8 → q8_small; остальные → none.
- **supports_fused_quant_act** — валидные размеры, data, kind != none; probe QuantAct::fused; pick_linear_path с prefill_act; mxfp8 → path == mxfp8_lt && rows ≥ k_mxfp8_lt_min_m; nvfp4 → nvfp4_lt; fp8 → (native_fp8 || fp8_dequant) && rows ≥ 16; int8 → w8a8; q8_tc → q8_tc; q8_small → small_gemm_q8;:auto_pick/a16/f32/q8_0/q8_k/exl3_had128/none → false.

## src/nn/embedding.h (51 строка)

Embedding-примитив. `seppia::nn`. Зависит от nn/{ctx,tensor}.h, seppia/{gpu_facts,weights}.h.

- **`Embedding`** (trivially copyable) — {weights::Dense table; const float* norm_w; const gpu::Paths* paths; float norm_eps = 1e-6f}; vocab_size() = table.rows; dim() = table.cols; has_norm() = norm_w != null; operator()(Ctx, int32 tokens, tokens) → Tensor<Bf16> (alloc + forward); forward(Ctx, int32*, tokens, Tensor<Bf16>); operator()(Ctx, int64*, tokens) → Tensor<float>; forward(Ctx, int64*, tokens, Tensor<float>); forward_host(Ctx, span<int32>, ...) → Tensor<Bf16>; forward_host(Ctx, span, Tensor<Bf16>).
- **`release_host_embed_staging()`** — освобождение pinned-staging буферов.

## src/nn/embedding.cpp (228 строк)

Реализация Embedding: gather через dequant_rows либо kernels::dense::embed; host-путь с pinned staging.

### Внутреннее
- `k_host_embed_stage_bytes = 2 MiB`; `k_max_stage_devices = 16`.
- **`HostEmbedStage`** — {mutex mu; cuda::PinnedRing<byte> ring; size_t failed_pin_limit; bool pin_failed}; ensure_pinned_locked(dev) — ring уже есть → true; иначе PinnedRing::create(2, 2 MiB, dev, allow_empty), fallback create(1, …); провал → pin_failed = true, failed_pin_limit = os::host_pin_limit_bytes(); release() — ring.reset + сброс флагов.
- **`host_embed_stages()`** — static array<HostEmbedStage, 16> (new, никогда не освобождается).
- **`host_embed_stage()`** — cudaGetDevice (ошибка → clear_nonfatal_error, dev = 0); clamp [0, 15]; возвращает {dev, &stages[dev]}.
- **`is_host_ptr_pinned(ptr)`** — cudaPointerGetAttributes → type == Host.
- **`stream_is_capturing(stream)`** — cudaStreamIsCapturing → Active.

### Методы
- **`forward(c, int32* token_ids, tokens, Tensor<Bf16> out)`** — shape-проверка (invalid_argument); tokens == 0 || measuring → return; null-проверки; gather = table с rows = tokens, row_map = token_ids; kernels::dense::dequant_rows(gather, out.data, stream, table.rows); has_norm → kernels::norm::rms_norm(in-place).
- **`forward(c, int64* token_ids, tokens, Tensor<float> out)`** — требует has_norm; kernels::dense::embed(token_ids, tokens, table, norm_w, out.data, resolve_paths(paths), stream).
- **`forward_host(c, span<int32> host_token_ids, Tensor<Bf16> out)`** — shape-проверка; table.format == bf16 (иначе invalid_argument); tokens == 0 || measuring → return; range-проверка id ∈ [0, vocab_size) (out_of_range); table_pinned = is_host_ptr_pinned(table.data); путь 1: tokens == 1 && table_pinned → единственный cudaMemcpyAsync строки; путь 2: !stream_is_capturing → host_embed_stage + ensure_pinned_locked: row_bytes ≤ slab → чанками rows_per_chunk = slab/row_bytes: acquire slot, memcpy строк, copy_h2d_bytes_and_commit; row_bytes > slab → построчно по slab-чанкам; copied = true; путь 3 (fallback): copied = false → perf::state().note("pageable_h2d", …) (если unpinned) + построчный cudaMemcpyAsync; has_norm → rms_norm in-place.
- **`release_host_embed_staging()`** — release() по всем 16 устройствам.

## src/nn/head.h (86 строк)

LmHead/Sampler примитивы. `seppia::nn`. Зависит от kernels/{blas/blas.h, head/head.h, head/pruned_unembed.h}, nn/{ctx,dispatch,tensor}.h, seppia/{gpu_facts,weights}.h.

- **`enum FastHeadMode : uint8_t`** — pruned_argmax = 0; pruned_topk = 1; s8tc_q6k_topk = 2; exl3_gemv_topk = 3; gemv_topk = 4.
- **`HeadTopkArgs`** (trivially copyable) — {FastHeadMode mode; int top_k = 1; int32* ids_out; float* vals_out; const pruned::Handle* pruned; const int32* active_k_dev; bool round_bf16_out}.
- **`LmHead`** (trivially copyable) — {weights::Dense w; const Facts* facts; const Paths* paths; size_t blas_workspace_bytes = k_default_workspace_bytes; float output_multiplier = 1.0f; float softcap = 0.0f; int valid_vocab}; vocab_size() = w.rows; effective_vocab() = valid_vocab > 0 ? : w.rows; in_features() = w.cols; supports_pruned() = pruned::supports_weights(w); operator()(Ctx, Tensor<const Bf16>) → Tensor<float>; forward(Ctx, x, logits); topk(Ctx, x, HeadTopkArgs).
- **`Sampler`** (trivially copyable) — {kernels::head::SamplingParams params}; static workspace_bytes(max_m); argmax(Ctx, Tensor<const float>, out, stride_elems, ws); sample(Ctx, logits, rng, out, stride, ws); verify(Ctx, target_logits, draft::Proposal, rng, AcceptResult*, stride, VerifyScratch, ws).

## src/nn/head.cpp (446 строк)

Реализация LmHead/Sampler.

### Внутреннее
- `k_head_vocab_strip_rows = 16384`.
- **`slice_head_vocab_strip(w, row_off, chunk_rows)`** — optional<Dense>: row_map → row_major-подслайс (row_map + row_off); s8tc_16x32 → tile-адресация (row_off % 16 == 0, cols % 32/qk == 0, без scales/zeros/group; data += (row_off/16)·row_tile_bytes); иначе weights::slice_rows(w, row_off, chunk_rows, true).

### LmHead::forward(c, x, logits)
Shape-проверка; x.empty() || vocab ≤ 0 → return; facts/paths resolve; x_aligned16; path = pick_head_path(allow_mxfp8_lt = blas::supports_mxfp8_gemm()); finalize_logits = apply_logit_softcap при multiplier != 1 || softcap > 0 (не measuring). Цикл switch по path (после measuring-проверок — continue с переприоритизацией):
- **mxfp8_lt**: m_pad = align_up(rows, 16); alloc x_fp8 (m_pad×in), x_sc_ws (mxfp8_swizzled_scale_bytes), y_bf16, blas_ws; measuring → allow_mxfp8_lt = false, continue; quantize_mxfp8_rows; blas::mxfp8_gemm успеха → bf16_to_f32 + finalize + return; иначе perf note "mxfp8_gemm_fallback", allow_mxfp8_lt = false, continue.
- **exl3_gemv**: exl3_gemv_scratch_bytes; exl3_gemv(x, rows, w, logits, …).
- **block_gemm_120a**: y_bf16 + block_gemm_120a_scratch_bytes; block_gemm_120a → bf16_to_f32.
- **mx_mma**: mx_mma_scratch_bytes; MxMmaWorkspace; mx_mma_bf16 → bf16_to_f32.
- **fp8_a16**: fp8_a16_scratch_bytes; fp8_a16_f32 (прямой вывод в logits).
- **gemv**: dense::gemv (прямой вывод, c.q8_ws).
- **small_gemm_q8_strip**: strip_rows = min(rows, k_small_gemm_max_m); small_gemm_q8_scratch_bytes; по стрипам small_gemm_bf16 + bf16_to_f32.
- **mx_mma_strip**: strip_rows = min(rows, k_mx_mma_max_m); mx_ws = max по чанкам; по стрипам mx_mma_bf16 + bf16_to_f32.
- **gemv_strip**: по k_max_decode_m-чанкам gemv.
- **bf16_dequant**: need_dequant = format != bf16 || row_map; use_vocab_strip = need_dequant && vocab > 16384 && slice доступен; dequant_rows_n = strip ? 16384 : vocab; w_dequant/x_aligned/blas_ws; !x_aligned16 → cudaMemcpyAsync D2D; vocab-strip: по 16384-строковым срезам dequant_rows + bf16_gemm (perf note "head_dequant_fallback"); иначе полный dequant_rows + bf16_gemm.

### LmHead::topk(c, x, args)
shape-проверка; x.empty() || effective_vocab ≤ 0 || top_k ≤ 0 → return; scope. По mode:
- **s8tc_q6k_topk**: s8tc_q6k_topk_scratch_bytes; dense::s8tc_q6k_topk(…, top_k == 1 ? nullptr : vals_out, …); apply_logit_softcap на vals при необходимости.
- **exl3_gemv_topk**: n_blocks = exl3_gemv_topk_blocks(w, eff_vocab); stage_vals/stage_ids (rows × n_blocks·top_k); exl3_gemv_scratch_bytes(…, eff_vocab); exl3_gemv_topk; topk_merge(stage…, n_blocks, top_k, output_multiplier, softcap, ids_out, vals_out ?: dummy, null row_map).
- **gemv_topk**: n_blocks = gemv_topk_blocks(eff_vocab); gemv_topk; topk_merge.
- **pruned_argmax/pruned_topk**: k_strip_rows = pruned::k_max_batch_rows (32); need_wide_ws = max_chunk > k_max_rows (8) → workspace_bytes(max_chunk, eff_vocab, in_features); pruned handle ready (SEPPIA_CHECK); по стрипам 32 строки: argmax(…, eff_vocab) или topk(…, round_bf16_out, active_k_dev); apply_logit_softcap на vals.

### Sampler методы
- **argmax** — empty → return; bind_scratch(workspace_bytes(rows)); stride = stride_elems > 0 ? : cols; kernels::head::argmax.
- **sample** — то же + kernels::head::sample(params, rng).
- **verify** — empty → return; live = bind_scratch; vsc.probs_f32 == null && temperature > 0 → alloc verify_probs_bytes + verify_resid_bytes в vsc; !live → return; kernels::head::verify_accept(…, vsc, …).

## src/nn/linear.h (71 строка)

Linear-примитив. `seppia::nn`. Зависит от kernels/{blas, dense}, nn/{ctx,dispatch,norm,tensor}.h, seppia/{gpu_facts,weights}.h.

- **`prepare_quant_act(c, x, ws (span<const Dense* const>), facts, paths) → QuantAct`** + initializer_list-перегрузка (inline):Shared-квантизация входа для нескольких linear (см. .cpp).
- **`Linear`** (trivially copyable) — {weights::Dense w; const Bf16* bias; const Facts* facts; const Paths* paths; int chunk_rows = 4096; size_t blas_workspace_bytes = k_default_workspace_bytes; bool allow_native_wide = true; prefer_a16_decode = true}; out_features() = w.rows; in_features() = w.cols; has_bias(); operator()(Ctx, x, prefill_act) → Tensor<Bf16> (alloc + forward); forward(c, x, y, prefill_act); forward_with_epilogue(c, x, y, DenseEpilogue, prefill_act); operator()(Ctx, RmsNormRef, x) → Tensor<Bf16>; forward(c, norm, x, y); add_to(c, x, h, prefill_act); add_to(c, norm, x, h).

## src/nn/linear.cpp (1002 строки) — часть 1: хелперы и run_linear

### Внутренние хелперы (анонимный неймспейс)
- **`copy_unpad_bf16(dst, src, rows, cols, src_ld, stream)`** — cudaMemcpy2DAsync (unpad).
- **`zero_pad_tail<T>(base, valid_rows, pad_rows, row_elems, stream)`** — cudaMemsetAsync хвоста.
- **`can_block_scaled_lt(w, step, facts)`** — nvfp4: has_block_scaled_mma && blas::supports_nvfp4_gemm(); иначе supports_mxfp8_cublaslt_shape && blas::supports_mxfp8_gemm().
- **`is_unexpected_dequant_fallback(w, step, facts)`** — не bf16 и (step ≤ k_max_decode_m || (exl3 && step < 64 && gemv) || block_scaled-формат || expect_prefill_fast (fp8-cap || cc ≥ 80 w8a8) || row_map) → true (для perf-note).
- **`can_fuse_epilogue(path, lin)`** — bias → false; gemv → не exl3; mx_mma/fp8_a16/block_gemm_120a/small_gemm_q8 → true; остальные → false.
- **`uses_prequant_act(path, w, prefill_act)`** — mxfp8_lt ↔ ActMode::mxfp8; nvfp4_lt ↔ nvfp4; native_fp8/fp8_dequant ↔ fp8; w8a8 ↔ int8; q8_tc ↔ q8_tc; small_gemm_q8 ↔ q8_small && (!q8_1_needs_sum || has_sum); остальные → false.
- **`apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, fuse_add_h, fuse_sqrelu)`** — bias → norm::add_bias; epi == squared_relu_tanh && !fuse_sqrelu → norm::squared_relu_tanh; out_kind == add_h && !fuse_add_h → add_inplace(slice_dst, y_tmp).
- **`run_bf16_fallback_chunk(...)`** — dequant (опц.) → bf16_gemm → copy_unpad (опц.).
- **`run_gemv_chunk(...)`** — write_y/fuse_add_h: exl3 → dense::exl3_gemv(slice_dst) иначе gemv_bf16(slice_dst, kernel_epi, q8_ws); bias → add_bias; sqrelu → squared_relu_tanh. Иначе (add_h без fuse): exl3_gemv/gemv в y_f32; bias → f32_to_bf16 + add_bias + add_inplace; иначе add_f32_to_bf16(slice_dst, y_f32).

### run_linear(lin, c, norm, x, out_kind, dst_buf, prefill_act, epi)
- epi.kind == add_residual → out_kind = add_h, epi = {}; проверки: add_h + активный epi → CHECK fail; norm.active() + prefill_act → CHECK fail; shape-проверки (invalid_argument); rows/in/out ≤ 0 → return.
- has_prefill_act → shape-проверка QuantAct; step = has_prefill_act ? rows : effective_chunk(rows, chunk_rows); x_aligned16 = measuring || norm.active() || 16-выравнен; allow_block_scaled_lt = (measuring && !prefill_act) || can_block_scaled_lt; path = pick_linear_path(...).
- reuse_prequant = uses_prequant_act; !reuse → CHECK has_bf16_source.
- fuse_epi = can_fuse_epilogue; fuse_add_h = add_h && fuse_epi; fuse_sqrelu = squared_relu_tanh && write_y && fuse_epi; kernel_epi = fuse_add_h ? {add_residual} : (fuse_sqrelu ? epi : {}); need_y_tmp = add_h && !fuse_add_h && (path != gemv || bias).
- prepare_input(r0, n, norm_tmp) — slice x; norm.active() → norm.apply(c, in, norm_tmp).
- **Ветви по path** (каждая в scope на чанк, measuring → continue):
  - **bf16_row1**: bf16_row1_dot + post-epilogue (без fuse).
  - **gemv**: gemv_max_m = exl3 ? 16 : k_max_decode_m; need_y_f32 = !write_y && !fuse_add_h; exl3_ws (с учётом остатка n % gemv_max_m); по подчанкам run_gemv_chunk.
  - **block_gemm_120a**: block_gemm_120a_scratch_bytes; kernel block_gemm_120a(…, kernel_epi, !prefer_a16_decode).
  - **mx_mma**: mx_mma_scratch_bytes; mx_mma_bf16(…, kernel_epi).
  - **fp8_a16**: fp8_a16_scratch_bytes; fp8_a16_bf16(…, kernel_epi).
  - **native_wide**: gemv_bf16_wide.
  - **q8_tc**: x_i8/x_d (или prequant); quantize_act_q8_tc; q8_tc_gemm{Q8TcGemm}.
  - **small_gemm_q8**: small_gemm_q8_scratch_bytes (или prequant ws); small_gemm_bf16(…, reuse_prequant, …, kernel_epi, q8_ws).
  - **w8a8**: w_native_i8; unpack_native_i8 = native && step ≥ 1024; w_i8_buf/w_scales (не-native → dequant_int8_rows или exl3_dequant_int8_rows; native unpack → unpack_int8_rows); по чанкам: quantize_act_int8 (или prequant); w8a8_gemm{W8A8Gemm(… w_sign_mag = native && !unpack)}.
  - **mxfp8_lt**: blas_ws; run_mx = n ≥ k_mxfp8_lt_min_m; m_pad = align_up(n, 16); measuring → аллокации-заглушки; quantize_mxfp8_rows (или prequant); blas::mxfp8_gemm успеха → (m_pad != n → D2D-copy) done; иначе perf note "mxfp8_gemm_fallback" + run_bf16_fallback_chunk.
  - **nvfp4_lt**: validate_dense; need_w_swz = swizzled_scales == null → nvfp4_swizzled_scale_bytes + swizzle_nvfp4_scales_128x4; m_pad; quantize_bf16_to_nvfp4_swz(scale = 1/w.act.scale) (или prequant); blas::nvfp4_gemm(global_scale·act.scale) успеха → copy; иначе perf note "nvfp4_lt_fallback" + bf16-fallback.
  - **native_fp8 / fp8_dequant**: fp8_n_pad = align_up(out_cols, 16); zero_copy_w = native && !pad; w_fp8_buf/w_fp8_sc_buf (exl3 → exl3_dequant_fp8_rows; native pad → D2D-copy + zero_pad_tail; иначе dequant_fp8_rows); run_fp8 = n ≥ 16; m_pad; pad_y_fp8; quantize_act_fp8 + zero_pad_tail (или prequant); blas::fp8_gemm успеха → scale_bf16_rows_cols (без pad, out_cols % 8 == 0) или scale_bf16_unpad; иначе perf note "fp8_gemm_fallback" + bf16-fallback.
  - **bf16_dequant**: unexpected → perf note "dense_dequant_fallback"; need_dequant = формат != bf16 || row_map; pad_bf16_n = (out_cols % 8 != 0) && step > k_max_decode_m && out_cols ≤ 1024 && in_cols ≥ 256 && in_cols % 16 == 0 && (need_dequant || bf16-row_major-no-map); bf16_n_pad = align_up(out_cols, 8); w_bf16_buf (dequant_rows или D2D-copy + zero_pad_tail); по чанкам bf16_gemm + copy_unpad.

## src/nn/linear.cpp — часть 2: prepare_quant_act и методы Linear

- **`prepare_quant_act(c, x, ws, facts, paths)`** — x.rows ≤ k_max_decode_m || x.cols < 256 || cols % 16 != 0 → пустой QuantAct. Счётчики по всем w ∈ ws (data != null): preferred_quant_act_kind(w, x.rows, …, can_block_scaled_lt) → mx_n/q8tc_n/fp8_n/i8_n (cols % 32 == 0)/small_n (+ small_sum = q8_1_needs_sum). Приоритет: mx_n ≥ 2 → mxfp8 (m_pad = align_up(rows, 16); quantize_mxfp8_rows; QuantAct{mxfp8, data, sc, 0, rows, cols, false, true}); q8tc_n ≥ 2 → q8_tc (quantize_act_q8_tc; x_d = cols/32); fp8_n ≥ 2 → fp8 (quantize_act_fp8 + zero_pad_tail); i8_n ≥ 2 → int8 (quantize_act_int8); allow_small (cc ≥ 80, rows ≤ k_small_gemm_max_m, cols % 256 == 0) && small_n ≥ 2 → q8_small (prepare_small_gemm_q8, ws_bytes); иначе пустой.
- **`Linear::forward(c, x, y, prefill_act)`** — run_linear(write_y).
- **`Linear::forward_with_epilogue(c, x, y, epi, prefill_act)`** — run_linear(write_y, epi).
- **`Linear::forward(c, norm, x, y)`** — run_linear с fused RmsNorm.
- **`Linear::add_to(c, x, h, prefill_act)`** / **`add_to(c, norm, x, h)`** — run_linear(add_h).

## src/nn/mla.h (115 строк)

Dual-latent attention (MLA) примитив. `seppia::nn`. Зависит от kernels/attn/{mla.h, sparse_indexer.h}, kernels/{blas, dense/grouped_proj}, nn/{ctx,tensor}.h, seppia/{gpu_facts,weights}.h.

- **`MlaResidentHooks`** (polymorphic) — virtual: on_compressed_ready(comp_bf16, count, prev_comp_row, stream) → bool; on_before_attn(selected_indices, tokens, top_k, view, stream); on_run_prefill(DualBranchArgs, Ctx) → bool.
- **`DualLatentCacheView`** (trivially copyable) — {void* window_ring; void* compressed_kv; void* indexer_k; const int32* block_table; const int32* res_table; int res_table_pages; KvResidentWrite resident_write; CompressState compress_state; int ring_slots; page_tokens = k_default_page_tokens; int compress_len; max_compress_len; const int32* compress_len_dev; const int32* post_compress_len_dev; int32* post_compress_len_mut_dev; const int64* comp_pos_i64_dev; const int32* batch_slot_ids; size_t window_slot_stride_bytes; int block_table_stride; size_t state_kv_slot_stride_elems; state_score_slot_stride_elems; int compress_ratio = 2; LatentKvFormat kv_format = fp8_fp4; MlaResidentHooks* resident_hooks}.
- **`MlaForwardArgs`** (trivially copyable) — {int pos_base; const int32* pos_dev; const int64* pos_i64_dev; const int32* external_selected_indices; int32* out_selected_indices; bool update_cache = true; const uint8* candidate_block_mask; uint8* out_candidate_block_mask; int candidate_mask_stride}.
- **`DualLatentAttention`** (trivially copyable) — веса {wq_a, wq_b, wkv_a, wo_a, wo_b, compress_kv_w, compress_gate_w_mat (Dense)}; norm-векторы {q_norm_w, kv_norm_w, compress_gate_w, compress_norm_w, attn_sink (float*)}; indexer {indexer_wq, indexer_wk, indexer_w_proj (Dense), indexer_k_norm_w, indexer_k_norm_b}; {facts, paths}; RopeSpec rope; dims {hidden, q_heads, head_dim, rope_dim, q_lora_rank, o_lora_rank, o_groups, window_size, indexer_heads, indexer_head_dim, indexer_topk, candidate_block_size, candidate_topk_blocks}; float rms_eps = 1e-6f; bool is_kv_source = true; is_index_source = true; is_bidirectional_block = false; blas_workspace_bytes; **forward(c, x, cache, out, args = {})**.

## src/nn/mla.cpp (617 строк)

Реализация DualLatentAttention::forward.

### Хелперы
- **`supports_fused_grouped_proj(fmt)`** — has_cap(grouped_proj).
- **`to_rope_params(rope_spec, head_dim)`** — kernels::rope::Params из RopeSpec.

### forward — поток вычислений
1. Shape-проверка (invalid_argument); x.rows ≤ 0 → return; scope; facts/paths.
2. Аллокации: q_low (tokens × q_lora_rank), q_buf (tokens × q_heads·head_dim), o_attn (то же), o_grouped (tokens × o_groups·o_lora_rank).
3. update_cache → kv_lat (tokens × head_dim); is_kv_source → comp_lat, idx_k_unrot (indexer_head_dim); use_mat_comp (is_kv_source && compress_kv_w) → comp_kv_in (+ comp_sc_in при compress_gate_w_mat); multi_slot или measuring → slot_dst_rows/slot_comp_pos.
4. ratio = max(1, compress_ratio); new_comp_est = (update_cache && is_kv_source && (measuring || compressed_kv || resident_write.active() || hooks)) ? (pos_base + tokens)/ratio − pos_base/ratio : 0; post_compress_len = compress_len + max(0, new_comp_est).
5. run_indexer = is_index_source && !external_selected_indices && (measuring || (indexer_k && (post_compress_len > 0 || compress_len_dev))). При run_indexer: local_sel (tokens × indexer_topk), iq_buf (indexer_heads·indexer_head_dim), iw_buf (indexer_heads float); score_scratch при measuring || post_compress_len > indexer_topk || compress_len_dev: cap_len = max(bound_len, indexer_topk); score_tile_tokens = min(tokens, 64 MiB / (cap_len·4)); score_scratch (tile × cap_len).
6. Q-путь: lin_qa.forward(x → q_low); RmsNorm(q_norm_w) in-place; lin_qb.forward(q_low → q_buf).
7. KV-путь (update_cache && wkv_a): lin_kv.forward(x → kv_lat); RmsNorm(kv_norm_w) in-place.
8. Компрессия (update_cache && is_kv_source && kv_lat && (measuring || has_comp_target)): use_mat_comp → lin_ckv.forward(x → comp_kv_in); ratio == 2 && compress_gate_w_mat → lin_cg.forward(x → comp_sc_in). Не measuring: multi_slot → CompressSlotsArgs + compress_pool_slots (slot-aware); затем indexer_wk → idx_k_unrot + layer_norm/rms_norm(indexer_k_norm) + pack_k_mxfp4 (slot-aware); затем rope::apply_interleaved на comp_lat (positions = slot_comp_pos); затем pack_compressed_fp16/fp4. Одно-slot: compress_pool_scored (use_mat_comp) или compress_pool; new_comp > 0 → indexer pack (dst_offset = prev_comp / compress_len_dev) + rope (pos_offset = prev_comp·ratio или comp_pos_i64_dev) + hooks.on_compressed_ready (true → пропуск pack) иначе pack_compressed_fp16/fp4; cache.compress_len += new_comp. Без has_comp_target, но indexer_wk → lin_ik.forward(comp_lat → idx_k_unrot).
9. Indexer query (run_indexer && indexer_wq && indexer_w_proj): lin_iq.forward(q_low → iq_buf); weights (indexer_w_proj.format == bf16): supports_gemv → dense::gemv(x → iw_buf) иначе bf16_gemm; не bf16 → Linear lin_iw.forward(x → iw_bf16) + bf16_to_f32.
10. Не measuring: rope::apply_interleaved на q_buf (+ kv_lat как k, kv_heads = 1); pack_window_fp16/fp8 (update_cache && kv_lat && window_ring); run_indexer → rope на iq_buf (rope_offset = indexer_head_dim − rope_dim) + score_and_select по тайлам score_tile_tokens (SelectArgs: iq/iw/ik_cache/block_table/masks/compress_len(dev)/mode). sel_mode: compress_len > candidate_topk_blocks·candidate_block_size → level2; > indexer_topk → level1; иначе full. active_sel = sel_dst. hooks.on_before_attn.
11. DualBranchArgs (q/window/compressed/selected/block_table/res_table/attn_sink/out/batch/heads/rope_dim/window_size/ring_slots/max_selected/page_tokens/compress_ratio/pos/compress_len(dev)/batch_slot_ids/strides/is_bidirectional_block/apply_inverse_rope = true/rope/kv_format): hooks.on_run_prefill (tokens > 1, !multi_slot) → иначе tokens == 1 || multi_slot → dual_branch_decode; иначе dual_branch_prefill.
12. O-путь: group_in = q_heads·head_dim / o_groups; supports_fused_grouped_proj(wo_a.format) → dense::grouped_proj (один вызов); иначе по группам g: slice_rows(wo_a, g·o_lora_rank, o_lora_rank); tokens == 1 → прямой Linear на срезе; иначе cudaMemcpy2DAsync grp_in (pitch = o_groups·row_in) → lin_g.forward → cudaMemcpy2DAsync обратно.
13. lin_ob.forward(o_grouped → out).

## src/nn/mlp.h (48 строк)

MLP-примитив. `seppia::nn`. Зависит от nn/{ctx,dispatch,linear,norm,tensor}.h, seppia/types.h.

- **`Mlp`** (trivially copyable) — {Linear fc1; Linear up; Linear fc2; Activation act = swiglu; int chunk_rows = 4096; float act_clamp = 0.0f}; is_split_gate() = up.out_features() > 0; in_features() = fc1.in_features(); hidden_features() = fc2.in_features(); out_features() = fc2.out_features(); operator()(Ctx, x) → Tensor<Bf16>; forward(c, x, y); operator()(Ctx, RmsNormRef, x); forward(c, norm, x, y); add_to(c, x, h); add_to(c, norm, h).

## src/nn/mlp.cpp (250 строк)

- **`SwigluPair`** — {Dense gate; Dense up; bool valid}.
- **`resolve_swiglu_pair(mlp, allow_null_data)`** — act != swiglu → {}; split-gate: bias у fc1/up → {}; иначе {fc1.w, up.w, true}; fused: act_clamp != 0 || fc1.bias → {}; hidden ≤ 0 || fc1.out != 2·hidden → {}; slice_rows(0/hidden) → {g, u, true} либо {}.
- **`run_activation_inplace(act, act_clamp, buf, stream)`** — gelu_tanh/gelu_exact/silu/squared_relu_tanh (kernels::norm).
- **`run_mlp(mlp, c, norm, x, out_kind, dst_buf)`**:
  - Shape-проверки (invalid_argument): x.cols; split → act == swiglu && fc1.out == up.out == hidden && up.in == in_cols; fused → fc1.out == (swiglu ? 2·hidden : hidden); dst shape; dim ≤ 0 → return.
  - step = effective_chunk(rows, chunk_rows); swiglu_pair = resolve_swiglu_pair(…, measuring).
  - По чанкам r0 (scope): in = slice; norm.active() → norm.apply в norm_tmp.
  - in_aligned16 = measuring || norm.active() || 16-выравнен; use_fused_mx_pair = swiglu_pair.valid && (n ≤ k_max_decode_m || in_aligned16) && pick_mlp_path(...) == fused_mx_mma_pair.
  - **fused_mx_pair**: act_buf (n × hidden); mx_mma_scratch_bytes(hidden, in_cols, n, facts, true); mx_mma_gate_up_bf16(in → act_buf).
  - **split**: gate_buf + up_buf (scope); fc1.forward(in → gate); up.forward(in → up); swiglu_split(gate, up → gate).
  - **swiglu (fused)**: fuse_swiglu_nvfp4 = !fc2.bias && fc2.format == nvfp4 && act.scale > 0 && hidden % 16 == 0 && n ≤ fc2.chunk_rows && supports_fused_quant_act(fc2_probe, n, nvfp4, …, allow_nvfp4_lt): m_pad = align_up(n, 16); x_fp4 (m_pad × hidden/2); x_sc_ws (nvfp4_swizzled_scale_bytes); fc1.forward(in → fc1_out); swiglu_quantize_bf16_to_nvfp4_swz(fc1_out → x_fp4, scale = 1/fc2.act.scale); QuantAct::fused(nvfp4, …); fc2.forward/add_to(empty_in, slice, &act); continue. Иначе: act_buf; fc1.forward(in → fc1_out); norm::swiglu(fc1_out → act_buf).
  - **иначе**: fc1_out (n × hidden); fuse_sqrelu_q8 = squared_relu_tanh && write_y && !fc2.bias && n ≤ k_max_decode_m && hidden % 32 == 0 && can_prepare_q8_1(fc2.w, n); squared_relu_tanh && !fuse → fc1.forward_with_epilogue(squared_relu_tanh, act_clamp); иначе fc1.forward; fuse_sqrelu_q8 → q8_1_scratch_bytes + bind_q8_1_scratch + squared_relu_tanh_to_q8_1 + gemv_bf16_prepared(fc1_out → dst slice); continue; иначе run_activation_inplace.
  - fc2: write_y → fc2.forward(act_in, slice); add_h → fc2.add_to.
- **Методы**: forward(c, x, y) → run_mlp(write_y); forward(c, norm, x, y); add_to(c, x, h) → run_mlp(add_h); add_to(c, norm, h) → run_mlp(add_h) с x = h (in-place residual).

## src/nn/moe.h (102 строки)

MoE-примитив. `seppia::nn`. Зависит от kernels/{blas, moe/cache, moe/moe}, nn/{ctx,dispatch,tensor}.h, seppia/{gpu_facts,model_config,weights}.h.

- **`moe_shape(cfg, has_softcap)`** — kernels::moe::Shape{hidden, inter = inter_size, experts, top_k, softcap_act, swiglu_limit}.
- **`can_split_moe_fill(rows, cache, experts, caps)`** — cache.active() && kernels::moe::can_split_moe_fill(...) && planes[0].dst == experts.w13 && planes[1].dst == experts.w2.
- **`MoE`** (trivially copyable) — {weights::Expert experts; const Bf16* router_w; const float* router_bias; facts; paths; Shape shape; blas_workspace_bytes; const ExpertLora* lora; RouterScore router_score = sigmoid; float routed_scaling_factor = 1.0f; const float* router_bias_alt}; workspace_bytes(max_m, max_prefill_tokens); decode(c, x, idx, wts, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, down_ready, lora_idx); decode_chunked(...); can_prefill_routed(tokens, cache, prefill_miss_stage); prefill_routed(c, x, router_logits, down_out, wts_out, ws, cache, score, alt_bias_mask, prefill_miss_stage, top_idx_out); prefill(c, x, router_logits, out, …) + operator()-перегрузка (alloc + prefill).

## src/nn/moe.cpp (896 строк) — часть 1: prefill-инфраструктура

`k_prefill_stage_slots = 32`.

- **`StageBinding`** — {weights::Expert experts; cache::StagePlanes planes}.
- **`find_plane(t, dst_ptr)`** — поиск Plane по dst.
- **`run_router_proj(c, x, router_w, experts, hidden, logits, blas_ws_bytes, f, p)`** — Dense{data = router_w, rows = experts, cols = hidden, bf16}; supports_gemv → dense::gemv; иначе bf16_gemm.
- **`bind_stage(c, cached, t, is_gate_up, stage_slots)`** — stage-копия весов в scratch: stage_ptr для w13/w13_scale/w13_svh (+ w2_scale при exl3) / w2/w2_scale/w2_svh + factor-указатели; planes в StagePlanes.
- **`MissContext`** — {cache; prefill_stage; miss_work; miss_experts; miss_exp_n; max_tiles; max_misses; active}.
- **`is_block_scaled_moe_fmt(fmt)`** — has_cap(block_scaled).
- **`dispatch_stage_with_misses(c, experts, is_gate_up, work, miss, policy, shape, launch_fn)`** — reserve_stage = miss && miss->cache && !prefill_stage; stage_slots = min(32, measuring ? experts : max(1, max_misses)); bind_stage; tile_ws (max_tiles·TileArgs + 2·i32); measuring → return; launch_fn(experts, work); miss: prefill_stage → launch_fn(staged_experts, miss_work); иначе батчи по stage_slots: cache::stage_batch + launch_fn(stage.experts, batch_work).
- **`run_prefill_stage(c, experts, fmt, layout, is_gate_up, in_bf16, q_rows, q_cols, tokens, work, miss, out_bf16, policy, shape, force_bf16, delta_gu)`** — force_bf16 ||= delta_gu; has_non_nvfp4_factor = fmt != nvfp4 && factor != null; kind = pick_moe_path(...); mma_min_tokens = (nvfp4 || mxfp4) ? k_w4a4_min_tokens : k_max_decode_m + 1; не measuring: block_scaled && tokens ≥ min → perf moe_mma.hit (120a-пути true; иначе false с причиной); kind == bf16 && fmt != bf16 && !force → perf note "moe_prefill_bf16_fallback". Ветви по kind: **nvfp4** (quantize_nvfp4 → wgemm_gate_up/down_nvfp4); **mxfp4_120a** (quantize_mxfp4 → wgemm_*_mxfp4); **mxfp8_120a** (quantize_mxfp8 → wgemm_*_mxfp8_120a); **fp8** (quantize_fp8 → wgemm_*_fp8); **q8** (quantize_q8 → wgemm_*_q8); **int8** (quantize_int8 → wgemm_*_int8); **bf16** (wgemm_gate_up(ex, in, …, delta_gu) / wgemm_down). Все через dispatch_stage_with_misses.

## src/nn/moe.cpp — часть 2: run_prefill_routed_impl и методы MoE

- **`run_prefill_routed_impl(self, c, x, router_logits, down_out, wts_out, combine_out, ws, cache, score, alt_bias_mask, prefill_miss_stage, top_idx_out)`**:
  - facts/paths; tokens; use_stage = prefill_miss_stage != null; use_cache = !use_stage && cache active; reserve_cache = !use_stage && cache && (measuring ? is_backed : active); has_lora_up/down.
  - idx_ptr = top_idx_out ?: локальный buf (tokens × top_k).
  - route_ws: scratch null → route_scratch_bytes(tokens, shape).
  - logits null && router_w → logits_buf + run_router_proj.
  - use_exl3_v2 = !use_stage && !has_lora_up && exl3_prefill_v2_supported; use_mxfp4_w4a8 = tokens > k_max_batch_decode_m && !use_exl3_v2 && !lora && w13/w2_factor null && w13/w2_format == mxfp4 && wgemm_mxfp4_w4a8_supported(gate_up) && supported(nongated down).
  - !measuring: work = bind_route_work(route_ws, tokens, shape); use_mxfp4_w4a8 && tokens > 512 → work.tile_rows = 96; active_score = score.value_or(router_score); kernels::moe::topk(logits, router_bias, tokens, idx, wts_out, counts, stream, shape, score, routed_scaling_factor, router_bias_alt, alt_bias_mask); route(idx, tokens, work).
  - act (tokens·top_k × inter) если !use_mxfp4_w4a8.
  - **use_exl3_v2 && !reserve_cache**: shared_suh → exl3_prefill_rot_x; exl3_wgemm_gate_up_v2 + exl3_wgemm_down_v2.
  - **иначе**: reserve_split = use_stage || (cache && is_backed); hit_work/miss_work/wave_work; MissContext; reserve_split → max_tiles = tiles_capacity; one_bytes = align_up(max_tiles·TileArgs + 4, 256); hit_ws/miss_ws (+ wave_ws при use_stage); use_stage: stage_active = slot_table_dev && miss_slot_map_dev → split_tiles_by_slot_map; иначе cache: exp_ws (experts + 1)·4; miss_experts/miss_exp_n; max_misses = min(unique_max, max(0, experts − min_occupied)); split_tiles.
  - multi_wave_stage = use_stage && active && wave_count > 1 && wave_slots > 0.
  - **use_exl3_v2 (с reserve)**: exl3_prefill_rot_x (shared_suh) → dispatch_stage_with_misses gate_up (exl3_wgemm_gate_up_v2) → dispatch down (exl3_wgemm_down_v2).
  - **use_mxfp4_w4a8**: x_codes/x_scales (mxfp8-квант x); act_codes/act_scales; quantize_mxfp8 + perf moe_mma.hit(true); run_w4a8_pair = wgemm_gate_up_mxfp4_w4a8_quant + wgemm_down_mxfp4_w4a8; multi_wave: hit-пара + по волнам (prepare_wave/filter_miss_tiles_wave/пара/finish_wave); иначе dispatch gate_up/down + finish_wave(0).
  - **multi_wave_stage (обычный)**: lora_gate_up_prefill (has_lora_up → delta_gu); run_pair = run_prefill_stage(gate_up) + run_prefill_stage(down); hit-пара + волны.
  - **иначе**: delta_gu (lora); run_prefill_stage(hit_work, gate_up, …, has_lora_up, dgu) + run_prefill_stage(down) + finish_wave(0).
  - combine_out не пуст → kernels::moe::combine(down_u16, wts_out, tokens, out_u16, stream, shape); has_lora_down → slot_to_pos/z_down/z_sum + lora_down_prefill.

### Методы MoE
- **`workspace_bytes(max_m, max_prefill_tokens)`** — moe::workspace_bytes(moe_launch_config, …); nvfp4-форматы → max(scratch, nvfp4_bf16tc_scratch_bytes(nv_m, shape)), nv_m = max(max_m, min(max_prefill_tokens, k_nvfp4_max_decode_m)).
- **`decode(c, x, idx, wts, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask, ws, down_ready, lora_idx)`** — проверка gate_up-layout ↔ act; x.rows ≤ 0 → return; max_decode_rows = max(k_max_decode_m, decode_chunk_limit(experts, shape, {conv, tree_mask, lora_up, lora_down})); shape mismatch → invalid_argument; wide_nvfp4 = !conv && !tree_mask && !lora_down && supports_nvfp4_bf16tc_decode; use_exl3_v2 = … exl3_supports_v2; use_exl3_v2 → exl3_v2_scratch_bytes + exl3_up_down_slots + exl3_reduce_slots_f32 (down_ready wait); fused_s8tc = !lora_down && supports_fused_s8tc_decode; act (если не fused_s8tc); delta_gu/z_up (lora_up); z_down/z_sum (lora_down); wb = workspace_bytes(pol, x.rows, 0, shape) (+ nvfp4_down_slots_scratch при wide_nvfp4); bind_scratch; lora_gate_up_decode; fused_s8tc → up_down_s8tc(...) return; иначе moe::up → (down_ready wait) → lora_down: down_tree/down + lora_down_decode; tree_mask → down_tree; иначе down.
- **`decode_chunked(...)`** — step = decode_chunk_limit; x.rows ≤ step → decode; иначе по чанкам (idx/wts/lora_idx со смещением pair_off = r0·top_k; out со смещением r0·hidden).
- **`can_prefill_routed(tokens, cache, prefill_miss_stage)`** — tokens ≤ 0 → false; has_lora_down → false; use_nvfp4_bf16tc = !use_cache && !lora_up && tokens ≤ k_nvfp4_max_decode_m && supports_nvfp4_bf16tc_decode; return !use_nvfp4_bf16tc.
- **`prefill_routed(...)`** — shape-проверки (invalid_argument); gate_up↔act; x.empty → return; !measuring && logits null && router_w null → invalid_argument; run_prefill_routed_impl(combine_out = {}).
- **`prefill(...)`** — shape-проверки; use_cache; nvfp4_bf16tc_eligible = !lora_up && !lora_down && top_idx_out null && tokens ≤ k_nvfp4_max_decode_m && supports; use_nvfp4_bf16tc = !use_cache && eligible; eligible → путь: idx/wts/act/out_f32/counts alloc; logits (router_proj); wb.scratch = nvfp4_down_slots_scratch_bytes; bind_scratch success → topk + up_nvfp4_bf16tc + down_nvfp4_bf16tc + f32_to_bf16(out) + perf moe_mma.hit(true) + return; иначе общий путь: wts + down_buf (tokens·top_k × hidden) + run_prefill_routed_impl(combine_out = out).

## src/nn/norm.h (76 строк)

Нормализационные примитивы. `seppia::nn`. Зависит от nn/{ctx,tensor}.h, seppia/types.h.

- **`RmsNorm<ActT, WeightT = ActT>`** (static_assert: ActT ∈ {Bf16, F16}; WeightT ∈ {ActT, float}; trivially copyable) — {const WeightT* weight; float eps = 1e-6f}; operator()(Ctx, x) → Tensor<ActT>; forward(c, x, out).
- **`RmsNormRef`** (trivially copyable) — {enum WeightKind : uint8_t {none = 0, bf16 = 1, f32 = 2}; kind; const void* weight; float eps}; constexpr-конструкторы из RmsNorm<Bf16> и RmsNorm<Bf16, float>; active() = kind != none; apply(c, x, out) — диспатч по kind.
- **`LayerNorm<ActT, WeightT>`** (static_assert ActT/WeightT ∈ {Bf16, F16, float}; trivially copyable для (float, Bf16)) — {const WeightT* weight; const WeightT* bias; float eps = 1e-6f}; operator(); forward.
- **`add_inplace(c, dst, src)`** — in-place сложение Bf16.

## src/nn/norm.cpp (63 строки)

- **`to_dev_ptr<T>(p)`** — Bf16/const Bf16 → as_bf16; F16/const F16 → as_f16; иначе как есть.
- **`RmsNorm<ActT, WeightT>::forward`** — shape mismatch → invalid_argument; x.empty() || measuring → return; kernels::norm::rms_norm(to_dev_ptr(x), to_dev_ptr(weight), rows, cols, eps, to_dev_ptr(out), stream).
- **`LayerNorm<ActT, WeightT>::forward`** — аналогично kernels::norm::layer_norm (+ bias).
- Явные инстанциации: RmsNorm<Bf16,Bf16>, <Bf16,float>, <F16,F16>, <F16,float>; LayerNorm<Bf16,Bf16>, <Bf16,float>, <F16,F16>, <float,Bf16>, <float,float>.
- **`add_inplace`** — shape-проверка; kernels::norm::add_inplace(as_bf16(dst), as_bf16(src), numel, stream).

## src/models/common/adapter_stage.h (69 строк)

LoRA-fold staging для квантованных projection-весов. `seppia::model`. Зависит от lora/{fold_layout,lora}.h, weights/{exl3,nvfp4_reorder,layout}.h.

- **`quantized_fold_source(src, rows, cols) → size_t`** — размер fold-источника: nvfp4_ggml → nvfp4_chunk(rows, cols) DensePlanes{codes, scales}.reserved_bytes(); иначе storage_bytes(storage, cols, rows) + CHECK (bytes && storage_to_quant_format); split = q8_0 ? split_q8_planes(rows, cols).payload_bytes() : 0; DensePlanes{bytes, split}.reserved_bytes().
- **`projection_fold_stage(bundle, stack, key, rows, cols, scratch) → lora::FoldLayout`** — target = lora::active_linear(stack, key); CHECK rows/cols/cols % 32 == 0; layout = fold_layout(stack, key, scratch); layout.bf16_bytes = matrix_elements·2; stem = strip_weight_suffix(key); src = bundle.find(key): null || u8 → probe_nvfp4_dense → read_nvfp4_dense_source → DensePlanes{packed, scales}; иначе exl3_dense_layout + DensePlanes{.trellis, .suh, .svh}; fp8_e4m3 → probe_fp8_dense (CHECK) + DensePlanes{src->bytes, fp8_scale_count·4}; иначе check_tensor({rows, cols}) + не-float storage → quantized_fold_source.

## src/models/common/batch.h (218 строк)

Batch-спеки и слот-типы для моделей. `seppia::models`. Зависит от core/{checked,math}, mem/pool, kernels/common/{slot_input,tree_spec}, kernels/head/head, seppia/engine.

### Псевдонимы/константы
SlotInput/SlotError/SlotSampling из kernels; wants_logprobs(SlotSampling) = want_logprobs || logprobs_top_k > 0; wants_logprobs(Sampling) = s.logprobs; k_max_active_slots/k_max_checkpoint_slots (= kernels), k_max_spec_verify_rows; using gpu::{floor_verify_bucket_rows, k_slot_buckets, k_verify_bucket_rows, pick_slot_bucket, pick_verify_bucket_rows, slot_bucket_index}; using gpu::PoolConfig.

### Типы
- **`enum BranchMode : uint8_t`** — any_page = 0; checkpointed = 1.
- **`enum SlotKind : uint8_t`** — active = 0; checkpoint = 1.
- **`SlotRef`** (trivially copyable) — {int32_t id = −1; SlotKind kind}.
- **`BatchSpec`** (trivially copyable) — {branch_mode; page_tokens = 16; min_prefix_align_tokens = 16; max_slots = 1; recommended_max_slots = 1; max_kv_pages; mapped_kv_pages; checkpoint_slots; kv_page_bytes; slot_state_bytes; checkpoint_bytes; max_neural_spec_slots; max_suffix_spec_slots; max_spec_verify_rows; spec_verify_row_bytes; packed_prefill_cap_tokens; has_offloaded_experts; supports_device_drafts; supports_batch_trees}; supports_batching() = max_slots > 1; supports_packed_prefill() = packed_prefill_cap_tokens > 0; supports_spec_verify() = max_spec_verify_rows > 0 && (neural || suffix).
- **`validate_batch_spec(s) → const char*`** — page_tokens > 0 и степень двойки; min_prefix_align_tokens > 0; max_slots ≥ 1; recommended_max_slots ≥ 1; kv page counts ≥ 0; mapped ≤ max; checkpoint_slots ≥ 0; max_slots > 1 → kv_page_bytes > 0; batch_trees → device_drafts; иначе nullptr.
- **`ElasticCtxBounds`** (trivially copyable) — {reserved_ctx_tokens = 16; initial_mapped_ctx_tokens = 16; reserved_kv_pages = 1; initial_kv_pages = 1}.
- **`resolve_elastic_ctx_bounds(cfg, page_tokens, cap_ctx_tokens = 0)`** — валидация геометрии (invalid_argument); physical = reserved_kv_pages·page_tokens; limit = cap ? min(cap, physical) : physical; ctx = cfg.ctx_tokens ?: limit; pages = ceil_div(ctx, page_tokens); несогласованность → invalid_argument; initial = min(pages, initial_kv_pages ?: pages); → {ctx, min(ctx, initial·page_tokens), pages, initial}.
- **`SlotSampleResult`** — {int32_t token_id = −1; SlotError error; optional<TokenLogprob> logprob}.
- **`PageKey`** — {uint64 chain_hash; array<uint64,4> image_digest; bool has_image; uint64 tenant_ns; vector<int32> tokens}; operator== default.
- **`DeviceDraftSource`** (trivially copyable) — {const int32* tokens_dev; const TreeSpec* slot_trees_dev; int stride_tokens; bool use_trees; array<int8, k_max_active_slots> slot_src_idx}.
- **`BatchRequest`** — {bucket_slots = 1; verify_bucket_rows; active_slots; total_rows; span<const SlotInput> slots; span<const SlotSampling> sampling; span<const int32> draft_token_ids; span<const TreeSpec> slot_trees; DeviceDraftSource dev_drafts; const uint32* bitmasks_host; int bitmask_stride_words; bool record_taps; bool allow_graph = true}; is_spec_verify() = verify_bucket_rows > 0; has_batch_trees() = slot_trees не пуст || (dev_drafts.use_trees && slot_trees_dev).
- **`BatchResult`** — {span<const int32> sampled_tokens; span<const int32> slot_accepted_tokens; span<const SlotError> slot_errors; span<const SlotTreeCommit> slot_tree_commits; span<const TokenLogprob> logprobs; const uint16* verified_taps_bf16_dev; int tap_row_stride_elems; const float* logits_dev; int64 logits_row_stride_elems; bool was_graph_capture}.
- `k_penalty_chunk_tokens = 1024`; `k_penalty_align_bytes = 256`.

## src/models/common/dflash2/config.cpp (976 строк)

Парсинг/валидация/планирование DFlash2 draft-конфига. `seppia::dflash2`. Зависит от dflash2_config.h, weights/io/{checkpoint,gguf}, weights/{nvfp4_reorder,layout}, core/{check,convert,math,os,json}.

### Внутренние хелперы
- **`ring_row_bytes(cfg)`** — CHECK kv width; 2·kv_dim()·sizeof(uint16).
- **`with_checkpoint(base, ring_bytes)`** — CHECK overflow; base + 2·ring_bytes.
- **`is_dflash2_arch_name(arch)`** — ends_with "DFlash2DraftModel" || "DFlash2BeamDraftModel".
- **`extract_dflash2_arch_prefix(arch)`** — суффиксы {DFlash2BeamDraftModel, DFlash2DraftModel} → ascii_lower префикса.
- **`is_dflash_sidecar_gguf(lower_filename)`** — starts_with "dflash" && ends_with ".gguf".
- **`json_opt<T>(obj, key, fallback)`**.

### Методы Config
- **`effective_ring_slots_for(layer, max_ctx_tokens, full_ring_cap)`** — base = max(max_ctx_tokens, block_size); sliding-слой с sliding_window > 0 → sliding_window; full_ring_cap > 0 → max(block_size, min(base, cap)); иначе base.
- **`effective_ring_slots(max_ctx_tokens, full_ring_cap)`** — max по слоям (≥ block_size).
- **`full_attention_ring_bytes_per_token()`** — Σ with_checkpoint(0, row) по full-слоям.
- **`total_kv_ring_bytes(max_ctx_tokens, full_ring_cap, slots, offsets)`** — по слоям: count = effective_ring_slots_for; layer_bytes = count·row; slots[idx] = count; offsets[idx] = {total, total + layer_bytes/2}; total += layer_bytes.
- **`validate()`** — скрытые проверки: hidden_size > 0 && % 8 == 0; intermediate_size ∈ (0, INT_MAX/2]; num_layers > 0; heads > 0 && attention_heads % kv_heads == 0; head_dim ∈ {64, 128}; переполнение ширины проекций; vocab_size > 0; block_size ∈ [2, k_max_block_size]; mask_token_id ∈ [0, vocab); rms_norm_eps > 0; rope_theta > 1; target_layer_ids непусты; layer_is_sliding/layer_uses_rope длины == num_layers (sliding-слои требуют sliding_window > 0); conv_kernel_size ≤ k_max_conv_taps, conv_group_size делит hidden; selector_rank ∈ (0, k_max_selector_rank]; selector_top_k ∈ [1, k_max_top_k].

### Парсинг
- **`parse_config_json(json_text)`** — обязательные: hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, vocab_size; опции: num_key_value_heads, head_dim, num_target_layers, sliding_window, use_sliding_window, is_causal, rms_norm_eps (1e-6), rope_theta (rope_parameters.rope_theta || rope_theta); dflash_config: block_size (8), mask_token_id (обязателен), conv_kernel_size (0), conv_group_size (0), selector_rank (0), selector_top_k (16), final_logit_softcapping (0), output_multiplier (1), shift_label (false), valid_vocab_size (0), num_target_layers, selector_softcap_mode ("before_correction"/"after_correction"), target_layer_ids; tap_mode ("hidden"/"block_readout"); layer_types (sliding_attention/full_attention → layer_is_sliding); no_rope_layers (j || dc); target_architecture/target_model_type (dc || j || architectures[] через extract_dflash2_arch_prefix); validate().
- **`parse_config_gguf(file)`** — general.architecture == "dflash"; req_int/opt_int/opt_float лямбды; ключи dflash.* (embedding_length, feed_forward_length, block_count, attention.head_count, head_count_kv, key_length, num_target_layers, sliding_window, use_sliding_window, causal, layer_norm_rms_epsilon, rope.freq_base, block_size, conv_kernel_size, conv_group_size, selector_rank, selector_top_k, final_logit_softcapping, output_multiplier, shift_label, valid_vocab_size); vocab_size: dflash.vocab_size || tokenizer.ggml.tokens.size || selector_predecessor/successor.weight ne[1]; mask_token_id: dflash.mask_token_id || tokenizer.ggml.mask_token_id; selector_softcap_mode; dflash.target_layers (обязателен; 1-based → 0-based; int32/uint32/int64/uint64); tap_mode; sliding_window_pattern (bool-массив); no_rope_layers; target_architecture/target_model_type; validate().
- **`load_config(checkpoint_path)`** — read_meta → visit(GgufMeta → parse_config_gguf; иначе parse_config_json).
- **`is_dflash2_checkpoint(path)`** — try_read_meta; GGUF → general.architecture == "dflash"; JSON → architectures содержит dflash2-имя || dflash_config.selector_rank > 0.
- **`is_compatible(cfg, model_cfg, arch_matcher)`** — arch_matcher(target_architecture); hidden; vocab: cfg.vocab_size ≥ target_vocab; mask_token_id < target_embed_rows; valid_vocab_size ∈ {target_vocab, target_embed_rows}; vocab_size ≤ target_embed_rows + min(4096, embed/32); layers: num_target_layers ∈ {target_layers, effective_visits}; target_layer_ids ≤ max_tap_id.
- **`discover_checkpoint(model_path, model_cfg, arch_matcher)`** — sidecar_search_dirs; каталоги-кандидаты {dflash2, stem-dflash2, stem_dflash2, stem-assistant} в dir/parent; точные GGUF "dflash-<stem>.gguf" (сначала точные, потом любые dflash-sidecar); accept_candidate = is_dflash2_checkpoint && (model_cfg ? is_compatible).
- **`wants_hybrid_dflash2(kind, settings, model_path)`** — dflash2 → settings.has_dflash2_suffix; hybrid → weights_path ? is_dflash2_checkpoint : (discover_checkpoint || is_dflash2_checkpoint(model_path)).

### Планирование памяти
- **`estimate_dflash2_vram_bytes(cfg, weight_fmt, max_ctx_tokens, host_codebooks, full_ring_cap, format_spec)`** — mat_bytes(rows, cols, fmt, group): bf16 → r·c·2; int8/fp8 → r·c + r·4; int4 → r·c/2 + r·ceil(c/grp)·2; nvfp4 → r·c/2 + r·c/16; иначе spec.block_bytes·r·c/qk; align 256. eff_fmt: int4 без % 128 → int8; use_int4_g32_heavy; fc/qkv/heavy/conv/sel форматы из format_spec ?: eff; total = mat(hidden, tap_cols) + mat(selector_rank, hidden) + 2 norm-вектора + num_layers·per_layer (qkv q_dim + 2·kv_dim; heavy q_dim×hidden; 2·inter×hidden; hidden×inter; norm-векторы; conv (2·mat(conv_proj_out) + conv state); codebook (plan_codebook_layout если !host_codebooks); + with_checkpoint(total_kv_ring_bytes) при max_ctx_tokens > 0.
- **`ShortlistTierPlan::fill_map(map)`** — по тирам: length = map_length(t); hot = length − hot_slots(); prefix = hot − tail_count(); iota 0..prefix, hot-strips, tail; CHECK полного использования.
- **`estimate_dflash2_runtime_footprint(cfg, weight_fmt, mode, vocab_override, target_vocab, max_ctx_tokens, full_ring_cap) → RuntimeFootprint`** — neural_slot_bytes = total_kv_ring_bytes(ctx, cap); max_neural_slots = k_max_batch_draft_slots; total = vram(0) + commit_taps_stage + ctx_kv_proj + max(commit_ws_est, draft_ws_est) (k_blas_ws = 4 MiB); shortlist = plan_shortlist_tiers(effective_vocab, …); bytes = with_checkpoint(total + shortlist.map_bytes()); headroom_bytes = shortlist.preferred().bytes.
- **`plan_codebook_layout(rows, cols, fmt) → CodebookLayout`** — bf16/int8/int4 (cols % 128 == 0); offsets pred_data/pred_scale/succ_data/succ_scale с align 256; total_bytes.
- **`plan_tree_suffix(suffix, tree_wide_win, wide_max_tokens, out_tokens, placeholder_id, vocab_size) → TreeSuffixPlan`** — probe_cap (wide_cap ≥ 15 → min(wide_cap, k_suffix_wide_max_tokens); иначе hint cap); suffix.lookup_wide(prefix); trigger: count ≥ 8 && (corpus ? match_len ≥ k_suffix_wide_min_match_len : match_len ≥ min || (tree_wide_win ≥ 16 && match_len ≥ hint_min)); eff_win эскалация (count ≥ 64 → min(128, wide_cap+1); ≥ 32 → 64; ≥ 16 → 32); k ∈ {127, 63, 31, 15} по eff_win/count/wide_cap; pad_tok = out_tokens[count−1]; wide_tokens = k. Иначе hint: count > 0 && match_len ≥ hint_min → sanitize_token_id + vocab-проверка.
- **`gguf_name_for_logical(name)`** — маппинг логических имён в GGUF: fc.weight→fc.weight; hidden_norm.weight→enc.output_norm.weight; norm.weight→output_norm.weight; candidate_selector.*→selector_*; layers.N.field→blk.N.* (input_layernorm→attn_norm; post_attention_layernorm→ffn_norm; q/k_norm; q/k/v/o_proj→attn_*; gate/up/down_proj→ffn_*; conv base/kernel).
- **`find_tensor(bundle, name)`** — name || "model."+name || fc.weight→encoder.fc.weight || hidden_norm.weight→encoder.output_norm_enc.weight || gguf_name_for_logical.
- **`require_tensor`** — find_tensor ?: runtime_error.
- **`check_tensor_shape(info, want)`** — rank + shape match.
- **`read_tensor_bf16_into(bundle, t, dst, expect_elems)`** — read_tensor_f32 → f32_to_bf16.

## src/models/common/dflash2_config.h (487 строк)

Конфиг и планирование DFlash2 drafter-а. `seppia::dflash2`. Зависит от core/check, kernels/common/tree_spec, kernels/head/topk_lm_head, models/common/spec/suffix, seppia/{draft,gpu_facts,model_config,types,weights}.

### Константы
`k_max_block_size = 16`; `k_max_batch_draft_slots = 64`; `k_min_full_ring_tokens = 4096`; `k_max_batch_draft_rows = 128`; `k_max_batch_draft_graphs = 96`; `k_max_batch_layers = 16`; `k_draft_temp_scale = 0.80f`; `k_slot_tau_slope = 0.02f`; `k_max_top_k = head::k_topk_max_k`; `k_max_selector_rank = 1024`; `k_max_conv_taps = 4`; `k_ctx_chunk_rows = 256`; `k_topk_chunks`/`k_q6k_topk_max_blocks` из head; `k_q4_tile_bytes = 288`; `k_q4_topk_max_blocks = 256`; `k_q4_max_top_k = 32`; `k_shortlist_tier0 = 98304`; `k_shortlist_hot_slots = 512`; `k_max_shortlist_tiers = 4`; exl3-shortlist: hot_strips = 64, tail_strips = 4, tier0_strips = 324, tier1_strips = 640, tier2_strips = 1152 (static_assert: hot_strips степень двойки и ≤ hot_slots); `k_shortlist_graph_headroom_bytes = 8 MiB`; `k_suffix_hint_min_match_len = 6`; `k_suffix_wide_min_match_len = 12`; `k_max_suffix_hint_tokens = k_max_block_size − 1`.
- **`q4_lm_head_bytes(rows, cols)`** — cols > 0 && % 32 == 0 → ceil(rows/16)·(cols/32)·288; иначе 0.
- **`q4_topk_blocks(prefix_vocab)`** — ceil(vocab/16), ≤ 256.
- **`q4_hot_tail_blocks(hot_count)`** — ceil(hot/4), ≤ 128.

### Shortlist
- **`enum ShortlistMode : uint8_t`** — full, rows, compact_q4, strips.
- **`CompactQ4`** — {int tier = −1; int rows; size_t bytes}.
- **`is_boundary_shortlist_tier(tier, tier_count)`** — tier_count ≤ 2 || tier == 0 || tier == count − 1.
- **`should_warm_middle_shortlist_tiers(tier_count, avail_vram_above_floor, extra_graphs, remaining_graph_slots = 1)`** — tier_count ≤ 2 || extra ≤ 0 || remaining < extra → false; needed = extra·8 MiB ≤ avail.
- **`should_build_compact_q4(avail, reserve, compact_bytes)`** — compact > 0 && avail ≥ reserve && compact ≤ avail − reserve.
- **`ShortlistTierPlan`** (trivially copyable) — {array<int, 4> vocabs; int count; size_t map_elems; int total_strips; array<CompactQ4, 2> compact}; map_bytes() = map_elems·4; map_length(tier) = total_strips ? vocabs/128 : vocabs; tail_count() = total_strips ? 4 : 0; fill_map(span) (реализация в config.cpp); hot_slots() = total_strips ? 64 : 512; hot_pin_bytes(); preferred(free, reserve) — последний подходящий CompactQ4 (reverse).
- **`plan_shortlist_tiers(valid_vocab, selector_top_k, cols = 0, vocab_override = 0, mode = compact_q4)`** — невалидно → пустой; k_min_margin = 4096, k_min_step = 8192, k_align = 4096; override/full/малый vocab → 1 tier; strips-режим: total_strips = ceil(vocab/128); тиры {324, 640, 1152}·128 пока strips ≥ total − 32; + full tier; иначе push_tier(98304), push_tier(196608), mid = (prev + (vocab − prev)/2) & ~4095, + full tier; compact_q4-тиры: rows = v − 512, bytes = q4_lm_head_bytes(rows, cols) при top_k ≤ 32.

### Батчинг
- **`bucket_batch_slots(active_slots, max_slots)`** — 1/2/4/8/16/32/64; clamp к max_slots; max(b, active).
- **`batch_block_size(active_slots, verify_row_cap, max_block, has_offloaded_experts)`** — active ≤ 1 → max_block; eff_cap_rows = verify_row_cap ?: 48; want = eff_cap/active; slot_cap по active (≥ 9: 3/4; ≥ 5: 4/6; 4: 5/7; 3: 6/8; 2: 7/8); row_cap = 128/active; want ∈ [2, max_block] → min(want, max_block).

### Enums/структуры
- **`SoftcapMode : uint8_t`** — before_correction = 0; after_correction = 1. **`TapMode : uint8_t`** — hidden = 0; block_readout = 1.
- **`RingOffsets`** — {size_t k; size_t v}.
- **`Config`** — {hidden_size; intermediate_size; num_layers; num_attention_heads; num_kv_heads; head_dim; vocab_size; valid_vocab_size; num_target_layers; sliding_window; use_sliding_window; is_causal; rms_norm_eps = 1e-6; rope_theta = 10000; block_size = 8; mask_token_id; conv_kernel_size; conv_group_size; selector_rank; selector_top_k = 16; final_logit_softcapping; output_multiplier = 1; softcap_mode; tap_mode; shift_label; vector<int> target_layer_ids; vector<uint8> layer_is_sliding; vector<uint8> layer_uses_rope; string target_architecture}; effective_vocab(target_vocab); num_taps(); num_draft_tokens() = block_size > 1 ? block_size − 1 : 0; q_dim() = heads·head_dim; kv_dim() = kv_heads·head_dim; conv_num_groups(); conv_proj_out() = 2·conv_kernel_size·conv_num_groups; is_sliding_layer(layer); sliding_window_for(layer); uses_rope(layer); has_full_attention_layer(); full_attention_ring_bytes_per_token(); effective_ring_slots_for(layer, max_ctx, full_ring_cap); effective_ring_slots(max_ctx, full_ring_cap); total_kv_ring_bytes(max_ctx, full_ring_cap, slots, offsets); validate().
- **`validate_shared_weights(cfg, shared)`** — embed/unembed data; cols == hidden_size; mask_token_id < embed.rows; unembed.rows ≤ vocab_size; host-embed → bf16.
- **`CodebookLayout`** — {pred_data_off_bytes; pred_scale_off_bytes; succ_data_off_bytes; succ_scale_off_bytes; scale_bytes; total_bytes}; plan_codebook_layout(rows, cols, fmt).
- **`should_use_host_codebooks(explicit_pref, avail_vram, reserve, base_vram, codebook_bytes)`** — explicit ?: (avail < reserve + base + codebook).
- **`WeightFormatSpec`** (trivially copyable) — {fc/qkv/heavy/conv_proj/selector_proj QuantFormat = bf16; heavy_group_elems = 128}.
- **`default_full_ring_cap(free_above_floor, full_ring_bytes_per_token = 0, max_ctx_tokens = 0)`** — ring_budget = free/4; bpt = full_ring_bytes ?: 8192; fit = budget/bpt; target = max_ctx ?: 524288; fit ≥ target → 0; clamp(fit, 4096) & ~1023.
- **`RuntimeFootprint`** (trivially copyable) — {bytes; headroom_bytes; neural_slot_bytes; max_neural_slots}; estimate_dflash2_vram_bytes / estimate_dflash2_runtime_footprint.
- **`PlacementInput`** — {drafter_path; gpu::Facts; unembed Dense; format; target_vocab; max_ctx_tokens; full_ring_cap; embed_on_host; host_codebooks; max_tokens; vocab_override}; effective_max_tokens(cfg); MeasurePlacementsFn; measure_placements(in); resize_placement(cfg, choice, max_ctx_tokens).
- **`ArchMatcherFn`**; parse_config_json/gguf; load_config; is_compatible; find_tensor; require_tensor; check_tensor_shape; read_tensor_bf16_into; is_dflash2_checkpoint; discover_checkpoint; wants_hybrid_dflash2.
- **`SuffixHint`** (trivially copyable) — {match_len; count; tokens[15]}; **`TreeSuffixPlan`** — {wide_tokens; hint}; plan_tree_suffix(suffix, tree_wide_win, wide_max_tokens, out_tokens, placeholder_id, vocab_size).

## src/models/common/dflash2/forward.cpp (1150 строк)

DFlash2-драфтер: proposal/advance/checkpoint/CUDA-graphs, shortlist-тиры, suffix-hybrid. `seppia::dflash2`.

### HybridDFlash2 (анонимный неймспейс)
`final : models::SuffixHybridMixin<DFlash2>` (key "seppia.draft.hybrid_dflash2.v1"); placeholder_id_ = config().mask_token_id_; display_name "DFlash2 + Suffix drafter"; прокси last_tap_layer/supports_bg_context_proj/emit_graph_context_proj/note_context_preprojected/emit_graph_draft_step/set_sampling; set_tree_config — при смене enabled сбрасывает tree_wide_win_ = 8; lookup_override(temperature) — temperature ≤ 0 → strong_suffix_match(0); иначе solo_suffix().lookup(min(max_tokens, k_suffix_max_tokens)): count ≥ 2 && match_len ≥ k_suffix_t1_min_len → match; wide_draft_tokens — tree-режим → plan_tree_suffix(...).wide_tokens; on_wide_round — tree: t_round = proposed + 1, n_acc = accepted + 1; n_acc ≥ t_round → win = min(k_suffix_wide_max_tokens + 1, max(win, t_round)·2); n_acc·2 < t_round → win = max(8, min(win, t_round)/2); иначе win = max(win, t_round); reset/reset_slot(0)/restore_checkpoint → win = 8; propose — tree: plan_tree_suffix → wide ≥ 15 → override_proposal(wide_probe); иначе set_suffix_hint + inner.propose; не-tree: lookup_wide_suffix ≥ 15 → override; lookup_override → override; inner.propose; advance — аналогично + commit_taps_only при override.

### Методы DFlash2
- **`resolved_tree_target_nodes()`** — tree_target_nodes_ ≥ 4 → clamp(4, k_max_tree_nodes); иначе fallback = max_verify_nodes_ ≥ 4 ? : block_size, clamp.
- **`resolved_tree_evict_nodes(target)`** — 4 ≤ evict < target → evict; иначе 0.
- **`make_proposal(stochastic)`** — Proposal{mode = greedy_only; tokens_dev = draft_tokens; confidences_dev = min_confidence_ > 0 ? draft_confidences : null; count_dev = &draft_count; max_tokens; host_count = −1}; tree → tree_spec_dev/evict/meta + host_count = target_nodes − 1; stochastic → sparse_ids/probs (stride k_max_top_k, k = selector_top_k).
- **`observe_tokens(tokens)`** — num_tiers_ ≤ 1 → return; по токенам: sanitize; key = exl3 ? id >> 7 : id; is_special = key ≥ special_cut; не-special → win_pos_ = (win_pos_ + 1) & 31; obs_count_ < 32 → ++; по прунен-тирам: covered = (exl3 ? key < prefix_strips || key ≥ pinned_tail_begin_ : key < hot_offset) || hot_mask bit; не покрыт → evict hot_ring[cur] (снять бит у вытесненного), записать key, ++hot_gen; miss_mask бит (slot_bit = 1 << slot_bit_pos): covered → сброс, иначе установка. Выбор: obs_count_ ≥ 16 → правило: misses·16 > obs_count → chosen = t + 1, иначе break; active_tier_ = chosen.
- **`sync_active_shortlist(stream)`** — tiers ≤ 1 → return; t = active_tier_ ≥ num_tiers_ − 1 → return; synced_gen == hot_gen → return; wait_slot/record_slot (event-ping-pong shortlist_h2d_*); exl3: slot = pin_phase·pruned + t (flip phase); memcpy hot_ring (64 strips) → pinned → cudaMemcpyAsync → strip_map_dev + hot_offset; row-режим: slot = t; memcpy 512 → row_map_dev + hot_offset; synced_gen = hot_gen.
- **`reset_staged_embed_anchors(stream)`** — embed_on_host && staged → mask_row → stage_rows-строк cudaMemcpyAsync H2D; сброс счётчиков.
- **`commit_taps_only(taps_bf16_dev, rows, start_pos, stream)`** — ActivityFence; use_preproj = taps == preprojected_taps_dev_ && rows ≤ preprojected_rows_ && rows ≤ ring_slots_ && ctx_kv_proj_dev_; сброс preproj-состояния; rows ≤ 0 → return; CHECK taps/start_pos; use_preproj: preproj_idx_count == rows → сегментация непрерывныхRuns (BatchCommitSegment{0, row_start, run_len, start_pos + i}) → store_preprojected_commit_rings; иначе по слоям fused_kv_norm_rope_store(kv, k_norm, k_ring, v_ring, rows, kv_heads, head_dim, rms_eps, rope_theta, null, start_pos, ring_slots, stream, uses_rope); length_ = start_pos + rows; return. Иначе: tap_stride = num_taps·hidden; cuda-graphs ready && rows ≤ block_size && rows ≤ ring_slots → D2D-copy taps → stage; set_commit_pos; launch_commit_graph; return. Иначе: skip = max(0, rows − ring_slots); по чанкам k_ctx_chunk_rows (256): graphs && n ≤ 64 → replay_small_graphed (по block_size-подчанкам: copy + set_commit_pos + launch_commit_graph); иначе Ctx::over + run_commit(chunk). length_ = start_pos + rows.
- **`launch_draft(anchor_token, anchor_dev, token_pos, temperature, seed, stream)`** — ActivityFence; raw_temp = max(0, temperature); embed_on_host → CHECK anchor_dev null; reset_staged_embed_anchors; anchor_row H2D; use_tree = tree_mode_ && supports_tree_mode(); target/evict nodes; sync_active_shortlist; hint = suffix_hint_ (сброс); kernels::set_params(params_dev_, anchor, anchor_dev, mask_token_id, block_size, token_pos, raw_temp, stream, top_k, top_p, seed, tree ? tree_temp_ : 0, depth_decay, max_width, hint, 0, vocab_size, target_nodes, evict_nodes); use_tree → graphs ? launch_tree_graph(max_nodes_tier, target) : run_draft_pass(tree); иначе graphs ? launch_draft_graph : run_draft_pass.
- **`clear_caches()`** — синхронизации batch-pending/h2d/activity; release_graphs_and_trim: destroy draft_graphs_/draft_tree_graphs_/commit_graphs_; сброс ready-флагов; clear batch-графиков.
- **`launch_commit_graph(rows, stream)` / `launch_draft_graph(stream)` / `launch_tree_graph(max_nodes_tier, target_nodes, stream)`** — generic-паттерн: graph не ready → capture(emit_eager)/instantiate; admission::Exhausted → reset + trim_device_mem_pools + perf note "dflash2_graph_recapture_eager" + emit_eager; launch → Exhausted → reset/trim/note; emit_eager только если ещё не запускался. Tree: tier_idx = max_nodes_tier > 0; tier_nodes = 16 или k_max_tree_nodes; capture с tier_nodes.
- **`rebuild_hot_mask()`** — tiers > 1: hot_mask_ = 0; по тирам/слотам: валидные id → бит; ++hot_gen.
- **`reset(stream)`** — ActivityFence; сброс length_/suffix_hint_/preproj/has_checkpoint_/obs_count_/win_pos_/miss_mask_/active_tier_; tiers > 1 → hot_ring[t][s] = base + s (base = prefix_strips/hot_offset), cursor = 0; rebuild_hot_mask; cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_).
- **`note_prompt(tokens, taps_bf16_dev, start_token_pos, stream)`** — ActivityFence; пусто → return; observe_tokens; taps null → return; commit_taps_only.
- **`propose(anchor_token, token_pos, temperature, seed, stream)`** — sanitize anchor (CHECK range); CHECK token_pos ≥ 0; observe_tokens([anchor]); launch_draft; make_proposal(temperature > 0).
- **`advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev, first_verified_pos, temperature, seed, stream)`** — CHECK непусто, first_verified_pos ≥ 1; observe_tokens; commit_rows = size; commit_start = pos − 1; next_pos = commit_start + rows; taps null → сброс preproj; length_ = next_pos; verified_tokens_dev && !embed_on_host → launch_draft(0, dev + rows − 1, …) иначе sanitize + launch_draft; return. use_preproj → commit_taps_only + тот же launch. Иначе graphs && rows ≤ block_size && ≤ ring_slots → D2D copy taps; set_advance_params (device-anchor или host-anchor + staged embed); sync_active_shortlist; launch_commit_graph; launch_tree_graph/launch_draft_graph; length_ = next_pos; return. Иначе commit_taps_only + launch_draft.
- **`finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev, first_accepted_pos, stream)`** — CHECK pos ≥ 1, taps != null; observe_tokens; commit_rows = size + 1; commit_taps_only.
- **`override_proposal(tokens, stream)`** — count = min(size, max_tokens_); kernels::override_draft_tokens(params_dev_, tokens, count, stream); p = make_proposal(false); tree-поля null; host_count = count.
- **`cascade_draft_tokens(anchor_token, base_pos, rope_offset, temperature, seed, out_tokens, out_confs, stream)`** — валидация → 0; ActivityFence; sanitize anchor; embed_on_host → staged anchor; sync_active_shortlist; set_params(…, rope_offset); graphs ? launch_draft_graph : run_draft_pass; CascadeIoHost{count; tokens[16]; confs[16]} (static_assert ≤ 256); D2H count/tokens/confs (max_copy = min(max_tokens_, 16, sizes)); cuda::sync_download; copy n = clamp(count) в out; return n.
- **`set_sampling(top_k, top_p)`**; **`set_tree_config(cfg)`** — tree_mode_ = enabled && supports; temp/depth_decay/max_width/target_nodes/evict_nodes.
- **`set_max_verify_nodes(max_nodes)`** — max_verify_nodes_ = max(0, …); new_max = clamp(max_verify_nodes_ − 1, 1, base_max_tokens_) ?: base; изменение → max_tokens_; !supports → tree_mode_ = false; live graphs → sync activity + release_graphs_and_trim(destroy); tree_graph_ready_ = false; clear batch-графиков.
- **`set_suffix_hint(match_len, tokens)`** — сброс; match_len ≤ 0 || пусто → return; n = min(size, 15); sanitize токенов (≥ vocab → mask_token_id).
- **`save_checkpoint(stream)`** — ActivityFence; D2D kv_ring → checkpoint_buf_; checkpoint_length_ = length_; ckpt_shortlist_ = {active_tier, obs_count, win_pos, miss_mask, hot_cursor, hot_ring}; meta: magic 0x44463231, ver 1, length, pruned_tiers, active_tier, obs, win, по тирам (miss_mask, cursor, hot_ring[hot_slots]); has_checkpoint_ = true.
- **`restore_checkpoint(stream)`** — ActivityFence; сброс hint/preproj; CHECK has_checkpoint_; D2D checkpoint_buf_ → kv_ring_base_; length_/shortlist из ckpt; rebuild_hot_mask.
- **`checkpoint_read_spans()/checkpoint_write_spans()`** — {checkpoint_buf_, kv_ring_bytes_, 0, 1}.
- **`context_tokens()`** — ckpt_ctx_meta_.
- **`parse_checkpoint_meta(ctx_tokens, out_length, out_state)`** — expected_size = 7 + pruned·(2 + hot_slots); magic/ver; проверки (ckpt_len ≥ 0; pruned == expected; tier ∈ [0, max(1, num_tiers)); obs ∈ [0, 32]; win ∈ [0, 32); cursor/hot_ring id-диапазоны); заполнение ShortlistState.
- **`can_adopt_checkpoint(ctx_tokens)`** — parse_checkpoint_meta в dummy.
- **`adopt_checkpoint(ctx_tokens, stream)`** — ActivityFence; parse → checkpoint_length_/ckpt_shortlist_/ckpt_ctx_meta_/has_checkpoint_.
- **`make_dflash2(...)` / `make_hybrid_dflash2(...)`** — фабрики unique_ptr<draft::Drafter> (DFlash2 / HybridDFlash2).

## src/models/common/dflash2/graph.cpp (1547 строк)

Графы draft/commit DFlash2, измерение scratch, warmup CUDA-graphs. `seppia::dflash2`. Зависит от internal.h, mem/admission, cuda/probe, core/{check,math,perf}, kernels/{dense,norm}, nn/{ctx,embedding,head}.

### Внутренние структуры (анонимный неймспейс)
- **`DraftView`** — всё для run_draft_graph: {cfg; ring_slots; span<layer_ring_slots>; valid_vocab; global_valid_vocab; row_map_dev; strip_map_dev; map_strips; max_tokens; min_confidence/step_cost_ratio/c0_ratio; Embedding embed; LmHead lm_head; RmsNorm final_norm; Linear selector_proj; Dense pred_codebook/succ_codebook; span<LayerWeights> layers; DeviceParams* params; BatchDeviceParams* batch_params; batch_num_slots/batch_block_size; embed_stage_dev; compact_q4_dev; compact_q4_prefix_vocab; tree_mode; tree_target_nodes}.
- **`CommitView`** — {cfg; ring_slots; span<layer_ring_slots>; Linear fc; RmsNorm hidden_norm; span<LayerWeights> layers; BatchCommitRings* commit_rings_dev}.

### Linear-примитивы
- **`dispatch_weight(w)`** — при data == nullptr подставляет 256-байтный aligned static-буфер (и scales, если формат требует).
- **`can_fp8_a16_forward(lin, rows)`** — rows > 0 && нет bias && формат fp8 && supports_fp8_a16(dispatch_weight, min(rows, k_fp8_a16_max_m)).
- **`fp8_a16_forward(lin, c, x, y)`** — facts = lin.facts ?: пустые; strip_m = min(rows, k_fp8_a16_max_m); alloc_ws(fp8_a16_scratch_bytes); !measuring → цикл по стрипам: fp8_a16_bf16(x+off, m, w, y+off·cols, y.cols, fws, facts, paths, stream).
- **`dequant_strip_rows(rows, cols)`** — bf16_row_bytes = max(1, cols)·2; budget = 16 MiB; raw = max(128, budget/row_bytes); min(rows, max(128, raw & ~127)).
- **`is_compact_quant_linear(lin)`** — нет bias && (nvfp4 || (!is_native_format && не int4 && не exl3)).
- **`stripped_dequant_linear_forward(lin, c, x, y)`** — strip_rows = dequant_strip_rows; alloc strip_rows×cols bf16 + blas ws; по стрипам: slice_rows → dequant_rows → bf16_gemm(x, cols, w_dq, cols, y+r_off, y.cols, false, x.rows, r_chunk, cols, ...).
- **`can_linear_forward_bg(lin, rows)`** — rows > 0 && нет bias && data != null && (supports_int4_gemv || can_fp8_a16_forward).
- **`linear_forward(lin, c, x, y)`** — приоритеты: (1) int4_gemv (нет bias, supports_int4_gemv при min(rows, 128)) → int4_gemv_bf16 по стрипам k_max_batch_draft_rows; (2) fp8_a16_forward; (3) dense::gemv_bf16 (supports_gemv, нет bias; q8_ws); (4) dense::gemv_bf16_wide (supports_native_wide_gemv); (5) nvfp4 без bias при rows ≤ max(a16→128, k_mx_mma_max_m): block_gemm_120a (supports_block_gemm_120a) → mx_mma_bf16 по стрипам; measuring без facts → только alloc mx scratch (sms = 188); иначе stripped_dequant_linear_forward; (6) компактные форматы (не native, не int4/exl3): supports_gemv при k_max_decode_m → gemv_bf16 стрипами; иначе stripped_dequant; (7) int8/fp8 без bias, если bf16-полная > 16 MiB → stripped_dequant; (8) lin.forward(c, x, y).
- **`linear_forward_bg(lin, c, x, y)`** — int4_gemv (без стрипов) → fp8_a16 → linear_forward.
- **`linear_add_to(lin, c, x, h)`** — int4_gemv с add=true; compact-quant: tmp = alloc + linear_forward + norm::add_inplace; иначе lin.add_to.
- **`project_qkv_packed(ly, c, x, qkv, q_dim, kv_dim)`** — нет split: linear_forward(qkv_proj); split: три линейных в q_tmp/k_tmp/v_tmp, затем три cudaMemcpy2DAsync в packed-буфер (pitch = (q_dim+2·kv_dim)·2).
- **`project_kv_packed(ly, c, x, kv, kv_dim, bg)`** — нет split: kv_proj (bg ? linear_forward_bg : linear_forward); split: k_tmp/v_tmp + два cudaMemcpy2DAsync.
- **`mlp_run(mlp, c, x, out, add_to_out)`** — ветки: (1) split-gate swiglu + compact-quant fc1/up: gate_buf/up_buf линейно, swiglu_split(gate, up → gate), fc2 → out; (2) non-split swiglu + supports_int4_gemv_swiglu: int4_gemv_swiglu_bf16 → act_buf → fc2; (3) non-split swiglu + native format, rows = 2·inter, x.rows ≤ k_max_batch_decode_m, cols % 256 == 0: slice_rows gate/up → supports_gemv_swiglu → gemv_swiglu_bf16_prepared → act_buf → fc2; (4) fast_fc1 (не split, swiglu, supports_int4_gemv || supports_gemv || compact-quant): linear_forward(fc1) → norm::swiglu → fc2; (5) иначе mlp.add_to/forward.

### run_draft_graph(draft_view, c)
- batched = batch_params != null; num_slots = batched ? batch_num_slots : 1; blk = batched ? batch_block_size : cfg.block_size; total_rows = num_slots·blk.
- pred_per_slot: batched → blk−1; tree → min(max_tokens ?: num_draft_tokens(), k_max_tree_nodes − 1); иначе max_tokens ?: num_draft_tokens(); num_pred = num_slots·pred_per_slot.
- alloc residual/total_rows×hidden и h; embed: embed_stage_dev → memcpy D2D + rms_norm (если embed.has_norm); иначе embed.forward(ids_dev); layers[0].input_norm → h.
- По слоям: conv (conv_taps > 0): linear attn_conv_proj → conv_coeffs; grouped_conv(h → h_in). attn: qkv alloc + project_qkv_packed + fused_qkv_norm_rope (prefix_ptr = batched ? batch prefix_lens : &params->prefix_len; rope_off = batched ? null : &rope_pos_offset); block_attention (batched: per-slot кольца из batch_params->in.k_rings[l]/v_rings[l], layer_ring из layer_ring_slots; иначе ly.k_ring/v_ring, prefix 0, sliding из cfg). Выход: conv → o_proj + grouped_conv_add_norm (post_attn_norm, residual); иначе linear_add_to(o_proj → residual) + post_attn_norm → h.
- MLP-часть: conv → mlp_conv_proj + grouped_conv; h_in → mlp_run → grouped_conv_add_norm(next_norm); иначе mlp_run(add=true) в residual + input_norm[l+1] или final_norm.
- pred_hidden: batched && num_slots > 1 → gather_pred_rows_bf16(h, num_pred, ..., shift_label); иначе h.slice(shift_label ? 0 : 1, num_pred).
- LM-голова: cand_ids/num_pred×top_k i32, unary_logits float; hw = lm_head.w + row_map; pre_cap = before_correction ? softcap : 0; strip_max = min(num_pred, 8). Ветки:
  - **exl3**: CHECK без row_map; strip_map → hw.strip_map/map_strips; mask_limit = strip_map ? global_valid_vocab : valid_vocab; supports_gemv_topk → exl3_gemv_topk по 8-строчным чанкам + topk_merge; иначе pruned strip_map = null, align rows ((valid_vocab+127)/128·128 если exl3_flag_strips), supports_gemv → exl3_gemv + topk_candidates по чанкам strip_max; measuring → CHECK провал.
  - **compact_q4** (compact_q4_dev && prefix_vocab > 0 && supports_q4_lm_head_topk): q4_lm_head_topk(num_pred, hidden, compact, prefix_vocab, hw, valid_vocab, top_k, q8_qs, q8_d, stages) + topk_merge(..., hw.row_map).
  - **gemv_topk** (supports_gemv_topk при min(num_pred, 32)): gemv_topk_blocks(valid_vocab) блоков; чанки 32; gemv_topk + topk_merge.
  - **q6k** (supports_q6k_lm_head_topk): q6k_lm_head_topk + topk_merge.
  - **fallback**: pruned rows = min(rows, valid_vocab); gemv_strip = min(num_pred, k_max_decode_m); mx_strip = min({num_pred, 16, k_mx_mma_max_m}); can_gemv → gemv + topk_candidates; can_mx_head → mx_mma_bf16 → bf16_to_f32 → topk_candidates; measuring && facts == null && формат bf16/nvfp4/mxfp8/mxfp8_block32/fp8_block → alloc mx scratch (sms = 188); иначе dequant: need_dequant = формат != bf16 || row_map; can_strip_dequant (rows > dq_strip_rows && (row_map || slice_rows ok)) → построчные сегменты dequant_rows + bf16_gemm; иначе полный dequant_rows + bf16_gemm по чанкам; topk_candidates с hw.row_map.
- Selector: h_sel = linear_forward(selector_proj, pred_hidden, rank); post_cap = after_correction ? softcap : 0; batched → selector_tree_slots (tree: max_nodes_tier = target > 16 ? 64 : 16) / selector_walk; tree → selector_tree; solo → selector_walk с sampling-параметрами (params->top_k/top_p/seed, sparse_ids/probs, step_cost_ratio, c0_ratio, draft_tokens/draft_count/draft_confidences, min_confidence).

### run_commit_graph (шаблон по UploadRingsFn)
rows ≤ 0 → return. ctx_hidden = alloc(rows, hidden); fc: taps_t{taps, rows, tap_cols} → linear_forward → hidden_norm → ctx_hidden. По слоям: kv = alloc(rows, 2·kv_dim); project_kv_packed(kv_proj, false); layer_ring из layer_ring_slots; segments → commit_rings_dev[l % k_max_batch_layers] + fused_kv_norm_rope_store_dev (+ upload_rings(l, min(k_max_batch_layers, num_layers − l)) при l % k_max_batch_layers == 0); иначе fused_kv_norm_rope_store(k_ring, v_ring, start_pos_dev/start_pos).

### Публичные функции
- **`measure_scratch(cfg, core, in, plan, compact) → Scratch`** — commit: для rows = 1..k_ctx_chunk_rows(256): Ctx::measure + run_commit_graph → max total. draft: DraftView с lm_head = {unembed, facts, paths, k_blas_ws}; по тирам t (valid_vocab = plan.vocabs[t]; row_map/strip_map для пруненных; compact_q4 для t ≤ compact.tier; map_strips = valid/128): pred = 1..effective_max_tokens → measure; batched (num_layers ≤ k_max_batch_layers): slots = 1..k_max_batch_draft_slots, block = 2..min(block_size, k_max_batch_draft_rows/slots) → measure. Возвращает {commit, draft}.
- **`measure_draft_scratch_bytes(cfg, weight_format, unembed, valid_vocab, with_strip_map, map_strips, batch_num_slots, batch_block_size, with_compact_q4, format_spec)`** — validate; CHECK unembed.shape; clamped_vocab; форматы (use_int4_g32_heavy: не bf16 && native && hidden/q_dim/intermediate % 128 == 0 → int4 g32); синтетические LayerWeights (norms nullptr, qkv/kv/o/fc1/fc2 desc, conv при conv_kernel_size > 0, act swiglu, chunk_rows = k_ctx_chunk_rows); DraftView с сентинел-указателями; Ctx::measure + run_draft_graph → total_bytes.
- **`measure_commit_scratch_bytes(cfg, weight_format, max_chunk_rows, format_spec)`** — слои только k_norm + kv_proj; CommitView; run_commit_graph → total.
- **`DFlash2::last_tap_layer()`** — max target_layer_ids.
- **`DFlash2::supports_bg_context_proj(rows)`** — ctx_kv_proj_dev_ != null && rows ∈ (0, ctx_kv_proj_max_rows_] && !layers_.empty() && can_linear_forward_bg(fc_, rows) && can_linear_forward_bg(layers_[0].kv_proj, rows).
- **`DFlash2::note_context_preprojected(taps_dev, rows, row_indices)`** — запоминает preprojected_taps_dev_/rows; row_indices ≤ k_max_block_size и все ∈ [0, rows) → preprojected_row_indices_/count.
- **`DFlash2::run_commit_proj(c, taps_bf16_dev, rows)`** — guard (taps/rows/ctx_kv_proj_dev_/max_rows); q8_ws из shared_; ctx_hidden = fc → hidden_norm; по слоям: dst = ctx_kv_proj_dev_ + l·stride; project_kv_packed(kv_t, bg = true).
- **`DFlash2::emit_graph_context_proj(taps_dev, rows, bg_stream)`** — supports_bg_context_proj → Ctx::over(scratch_base_, scratch_bytes_, bg_stream, q8_ws) → run_commit_proj(bf16 taps).
- **`DFlash2::emit_graph_draft_step(io, stream)`** — ActivityFence; active_slots ≤ 1: Ctx::over; taps && max_rows ≤ ctx_kv_proj_max_rows_: use_preprojected_ctx && ctx_kv_proj_dev_ && нет tree_commit → по слоям fused_kv_norm_rope_store из precomputed KV; иначе run_commit; io.skip_draft → true; run_draft_pass(c, active_tier_, tree, 0, 0, target_nodes); true. Многослотовый режим: skip_draft → false? (сначала skip_draft → true); num_layers > k_max_batch_layers → false; exec_slots = bucket_batch_slots(active_slots, slot_count_); ≤ 0 → false; block_tokens = batch_block_size(exec_slots, max_rows, block_size); run_draft_pass(c, active_tier_, false, exec_slots, block_tokens); true.
- **`DFlash2::run_draft_pass(c, tier_idx, tree_mode, num_slots, block_size, tree_target_nodes)`** — q8_ws; DraftView из tiers_[tier_idx] (valid_vocab = st.vocab, row_map/strip_map, compact_q4 при compact_q4_buf_ && st.hot_offset ∈ (0, compact_q4_vocab_] && row_map_dev → compact_q4_prefix_vocab = hot_offset); embed/lm_head из shared_; params/batch_params; run_draft_graph; !measuring → CHECK peak ≤ scratch_bytes_.
- **`DFlash2::run_commit(c, taps, rows, start_pos_dev, start_pos)`** — CommitView + run_commit_graph (segments = null).
- **`DFlash2::run_commit(c, taps, total_rows, segments, segment_count)`** — commit_rings из batch_params_dev_; span сегментов; upload-лямбда upload_commit_rings(seg_span, layer_begin, layer_count, stream).
- **`DFlash2::ensure_graph(stream, vram_floor_bytes)`** — graph_ready_ → return; stage_rows = max(block_size, k_max_batch_draft_rows); memset stage; set_advance_params; warm commit r = 1..block_size (run_commit из stage); tree_tiers = tree ? (target > 16 ? 2 : 1) : 0; middle_tiers = num_tiers_ − 2; extra_middle_graphs = middle·(1 + tree_tiers); avail = try_available_vram_above_floor(−1, floor); warm_middle = should_warm_middle_shortlist_tiers(...); !warm_middle && extra > 0 → perf note "dflash2_middle_tier_warmup_skipped"; warm boundary-тиров run_draft_pass; sync_setup; capture+instantiate+launch commit-графиков r = 1..block_size; capture draft-графиков boundary-тиров; warm_middle → capture middle-тиров (admission::Exhausted → reset + trim + note + warm_middle = false); tree: для tier ∈ {0, 1}: nodes = tier ? max : min(max, 16); set_params(tree); ensure_tree_graph; запуск ready-графиков (boundary всегда; middle при warm_middle; иначе reset). graph_ready_ = true.
- **`DFlash2::ensure_tree_graph(stream, max_nodes_tier, warm_middle_tiers)`** — tier_idx = max_nodes_tier > 0 ? 1 : 0; ready/support → return; tier_nodes = 16 или k_max_tree_nodes; capture_tree_tier: capture {run_draft_pass(c, t, true, 0, 0, tier_nodes)} + instantiate; boundary-тиры; middle при warm_middle_tiers (Exhausted → reset + trim + note + флаг = false); tree_graph_ready_[tier_idx] = true.

## src/models/common/dflash2.h (453 строки)

Публичный интерфейс DFlash2-драфтера. `seppia::dflash2`. Зависит от cuda/{graph,buffer,stream}, models/common/{dflash2/kernels.h, dflash2_config.h, graph.h}, nn/{linear,mlp,norm}.

### Структуры (все trivially-copyable, не polymorphic — static_assert)
- **`LayerWeights`** — {RmsNorm input_norm/post_attn_norm/q_norm/k_norm; Linear qkv_proj/kv_proj/q_proj/k_proj/v_proj/o_proj; Mlp mlp; Linear attn_conv_proj/mlp_conv_proj; const bf16* attn_conv_base/mlp_conv_base; bf16* k_ring/v_ring}. `has_split_qkv()` = q_proj.out_features() > 0.
- **`DeviceParams`** — {int32 block_ids[k_max_block_size]; int64 prefix_len/rope_pos_offset/commit_start_pos; float temperature; int32 top_k; float top_p; uint64 seed; int32 draft_tokens/draft_confidences[k_max_block_size]; int32/float sparse_ids/sparse_probs[k_max_block_size·k_max_top_k]; int32 draft_count; TreeSpec tree_spec/tree_spec_evict; draft::TreeDraftMeta tree_meta; SuffixHint suffix_hint; float tree_temp/tree_depth_decay; int32 tree_max_width/tree_target_nodes/tree_evict_nodes/tree_exhausted}.
- **`BatchCommitSegment`** — {slot_id = −1; row_offset; row_count; start_pos; uint8 has_tree_path; int8 tree_path[k_max_tree_nodes]}.
- **`BatchCommitRings`** — {bf16* k_rings/v_rings[k_max_batch_draft_slots]; BatchCommitSegment segments[k_max_batch_draft_slots]; int32 segment_count}.
- **`BatchDeviceInputs`** — {int32 block_ids[k_max_batch_draft_rows]; int64 prefix_lens[k_max_batch_draft_slots]; int32 anchor_tokens[slots]; float temperatures[slots]; uint64 rng_seeds/rng_counters[slots]; uint8 has_gumbel[slots]; const bf16* k_rings/v_rings[k_max_batch_layers][slots]; int32 num_slots/block_size/tree_target_nodes}.
- **`BatchDeviceOutputs`** — {int32 draft_tokens[slots·k_max_block_size]; float draft_confidences[same]; int32 draft_counts[slots]; TreeSpec slot_trees[k_max_batch_tree_slots]}.
- **`BatchDeviceParams`** — {BatchDeviceInputs in; BatchDeviceOutputs out; BatchCommitRings commit_rings[k_max_batch_layers]}.
- **`BatchGraphKey`** — {num_slots; block_size; tier_idx; tree_mode; target_nodes}; operator== default.
- **`BatchCommitGraphKey`** — {rows; include_proj}; operator== default.

### Свободные функции
- `measure_draft_scratch_bytes(cfg, weight_format, unembed, valid_vocab = 0, with_strip_map = false, map_strips = 0, batch_num_slots = 0, batch_block_size = 0, with_compact_q4 = false, format_spec = null)`.
- `measure_commit_scratch_bytes(cfg, weight_format, max_chunk_rows = k_ctx_chunk_rows, format_spec = null)`.

### Класс DFlash2 final : draft::Drafter
- **Конструктор** — (settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens, stream); деструктор override; копирование deleted.
- **Drafter-интерфейс**: kind() = Kind::dflash2; has_taps() = true; requested_tap_layers() = cfg_.target_layer_ids; last_tap_layer(); supports_bg_context_proj(rows); emit_graph_context_proj; note_context_preprojected; emit_graph_draft_step; max_tokens(); max_verify_nodes() = max_verify_nodes_ ?: max_tokens_ + 1; fingerprint_hash(); proposal_buffers(); reset; note_prompt; propose; advance; finish_round; save/restore_checkpoint; checkpoint_read/write_spans; context_tokens; can_adopt_checkpoint; adopt_checkpoint; set_sampling; supports_tree_mode() = block_size ≥ 4 && selector_rank > 0 && selector_top_k ≤ k_max_top_k; set_tree_config; set_max_verify_nodes; set_suffix_hint; cascade_draft_tokens; slot_caps; init_slots; warm_slots(slot_counts, verify_row_cap, stream, vram_floor = 0); reset_slot; retain_slot_prefix; observe_slot; observe_slots; propose_slots_begin; propose_slots_end; consume_pending_device_draft; clear_caches.
- **Интроспекция**: config(); kv_ring_bytes(); scratch_bytes(); codebooks_on_host(); codebook_bytes(); heap_bytes() = arena_.bytes(); workspace_bytes() = arena + compact_q4_buf; length(); compact_q4_vocab(); num_shortlist_tiers().
- **Дополнительно**: commit_taps_only(taps, rows, start_pos, stream); override_proposal(tokens, stream).
- **Приватное `ShortlistTier`** — {vocab; hot_offset; int32* row_map_dev; uint32 synced_gen; prefix_strips; map_strips; int32* strip_map_dev}.
- **Приватные методы**: init_shortlist(plan, chosen, stream); observe_tokens; sync_active_shortlist; run_draft_pass(c, tier_idx, tree, slots, block, target); run_commit_proj; run_commit ×2 (positional / segments); upload_commit_rings; store_preprojected_commit_rings; reset_staged_embed_anchors; slot_ring_base; slot_layer_k_ring/slot_layer_v_ring; make_proposal(stochastic); resolved_tree_target_nodes; resolved_tree_evict_nodes; launch_draft; prepare_draft_buckets; prepare_commit_buckets; ensure_graph(stream, vram_floor); ensure_tree_graph(stream, tier, warm_middle&); launch_commit_graph; launch_draft_graph; launch_tree_graph(tier, target, stream); rebuild_hot_mask; parse_checkpoint_meta(ctx, out_length, out_state).
- **Приватные поля**: cfg_; facts_/paths_; use_cuda_graphs_ = true; weight_format_ = bf16; min_confidence_/step_cost_ratio_/c0_ratio_ = 0; ring_slots_; full_ring_cap_; layer_ring_slots_; layer_ring_offsets_; max_tokens_/base_max_tokens_/max_verify_nodes_; valid_vocab_; length_/checkpoint_length_; has_checkpoint_; sampling_top_k_ = 0; sampling_top_p_ = 1; fingerprint_hash_; trim_stream_; activity_done_/activity_armed_; arena_; q8_workspace_owned_; codebooks_host_ (PinnedHost); codebooks_on_host_; codebook_bytes_; shared_ (SharedWeights); fc_/hidden_norm_/final_norm_/selector_proj_; pred_codebook_/succ_codebook_; layers_; kv_ring_base_/kv_ring_bytes_; checkpoint_buf_; scratch_base_/scratch_bytes_; params_dev_; embed_stage_dev_; commit_taps_stage_dev_; ctx_kv_proj_dev_/ctx_kv_proj_layer_stride_elems_/ctx_kv_proj_max_rows_; preprojected_taps_dev_/preprojected_rows_; embed_on_host_; tiers_[k_max_shortlist_tiers]; num_tiers_; active_tier_; exl3_strip_mode_; total_strips_; pinned_tail_begin_/pinned_tail_count_; shortlist_pin_phase_; shortlist_map_dev_; shortlist_hot_pinned_; k_shortlist_pin_events = 2·(k_max_shortlist_tiers − 1); shortlist_h2d_ev_/inflight_; hot_mask_; hot_ring_[k_max_shortlist_tiers−1][k_shortlist_hot_slots]; hot_cursor_/hot_gen_; obs_count_; win_pos_; miss_mask_; ShortlistState {active_tier; obs_count; win_pos; miss_mask; hot_cursor; hot_ring}; ckpt_shortlist_; ckpt_ctx_meta_; draft_graphs_[k_max_shortlist_tiers]; draft_tree_graphs_[tiers][2]; commit_graphs_[k_max_block_size]; graph_ready_; tree_graph_ready_[2]; tree_mode_; tree_temp_ = 0; tree_depth_decay_ = 0.95; tree_max_width_ = 4; tree_target_nodes_/tree_evict_nodes_; suffix_hint_; compact_q4_buf_/compact_q4_vocab_; slot_count_ = 1; slots_initialized_; extra_kv_rings_; batch_params_dev_; batch_io_pinned_; cascade_io_pinned_; batch_embed_host_stage_; batch_draft_done_/batch_commit_h2d_done_/batch_draft_h2d_done_; batch_commit_h2d_inflight_/batch_draft_h2d_inflight_; batch_draft_graphs_ (GraphCache<BatchGraphKey, monostate, k_max_batch_draft_graphs>); batch_commit_graphs_ (GraphCache<BatchCommitGraphKey, monostate, 24>); batch_request_indices_[k_max_batch_draft_slots]; batch_max_draft_tokens_[same]; batch_pending_slots_; staged_embed_block_tokens_/staged_embed_slot_count_; preprojected_row_indices_[k_max_block_size]; preprojected_row_index_count_.
- static_assert: &DFlash2::clear_caches — void (DFlash2::*)().

### Фабрики
- **`make_dflash2(settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens, stream) → unique_ptr<draft::Drafter>`**.
- **`make_hybrid_dflash2(...)`** — тот же профиль.

## src/models/common/dflash2/internal.h (46 строк)

Внутренние константы и хелперы DFlash2. `seppia::dflash2`. Зависит от dflash2.h.

- Константы: **`k_blas_ws_bytes = 4 MiB`** (4 << 20); **`k_default_step_cost_ratio = 0.095f`**; **`k_default_c0_ratio = 0.80f`**; **`k_min_selector_top_k = 16`**; **`k_suffix_t1_min_len = 8`**.
- **`WeightSet`** — {Linear fc; RmsNorm hidden_norm/final_norm; Linear selector_proj; vector<LayerWeights> layers}.
- **`Scratch`** — {size_t draft; size_t commit}; peak() = max(draft, commit).
- **`measure_scratch(cfg, weights, in, plan, compact) → Scratch`** — объявление (реализация в graph.cpp).
- **`make_linear_desc(rows, cols, fmt, facts, paths, int4_group_elems = 128) → nn::Linear`** (inline) — Linear с Dense{null×4, rows, cols, group_elems = (fmt == int4 ? int4_group_elems : 0), fmt}; facts/paths; chunk_rows = k_ctx_chunk_rows; blas_workspace_bytes = k_blas_ws_bytes.

## src/models/common/dflash2/kernels/attn.cu (1320 строк)

CUDA-ядра DFlash2: grouped conv, fused QKV/KV norm+RoPE, block-attention MMA, gather pred rows. `seppia::dflash2::kernels`. Все ядра используют PDL (pdl_wait_fenced / pdl_launch_dependents), bf16, zero_opaque-параметр.

### Внутренние ядра (анонимный неймспейс)
- **`grouped_conv_add_norm_vec_kernel<k_threads, k_taps_eq_2>`** (launch_bounds k_threads) — grid = tokens. conv+residual+RMSNorm по строкам: pos_in_block = row % block_size; delta-строка = delta + row·delta_row_stride + delta_side_offset. По 8 элементов на поток (hidden8 = hidden >> 3): unpack x/base/residual (ld_ro_weight_u128 для base), acc[j] = (base + delta_g)·x; тапы: k_taps_eq_2 — specialization (pos ≥ 1: bt/pt из base + hidden, x[row−1], dt из d_row + num_groups + g); иначе цикл tap = 1..taps. residual += round_bf16(acc); ss = Σu²; warp_reduce_sum → sm_red → rsqrtf(ss/hidden + eps) в sm_red[0]; h_out = up·inv·norm_w (pack_bf16x2, uint4-запись).
- **`grouped_conv_add_norm_scalar_kernel`** (256 потоков) — тот же смысл скалярно: col = tid..hidden шаг 256; coef = base[col] + delta; acc по тапам; residual update; ss; нормализация; h_out.
- **`fused_qkv_norm_rope_kernel<HeadDim, Batched, ApplyRope>`** (32 потока) — grid (total_rows, q_heads + 2·kv_heads); block.y = голова: V-головы (h_idx ≥ q_heads + kv_heads) — чистая копия v_src → v_dst (uint2/uint32 через load_dep_u2/u32); Q/K: pos = Batched ? prefix_len_dev[slot] + local : (prefix_len_dev ? load : scalar) + rope_off + token; HeadDim == 128: 4 элемента на лэйн (lane, lane+64, lane+32, lane+96), warp_reduce_sum ss, inv = rsqrtf(ss/128 + eps), ha/hb = a·inv·nw; apply_neox_rope_pair для (lane, lane+64) и (lane+32, lane+96). HeadDim == 64: 2 элемента (lane, lane+32), inv = rsqrtf(ss/64 + eps), один rope-pair. Без RoPE — прямая запись.
- **`fused_kv_norm_rope_store_kernel<HeadDim, Segmented, ApplyRope>`** (32 потока) — grid (tokens, 2·kv_heads). Segmented: поиск сегмента в BatchCommitRings (tree_path: token == row_offset + tree_path[j]; иначе диапазон [off, off+count)); pos = seg.start_pos + step_in_seg; dst-кольца r.k_rings/r.v_rings[seg_idx]; сегмент не найден → return. Non-segmented: pos = (start_pos_dev ? load : scalar) + token. slot = pos % ring_slots. V-головы → копия в v_ring[slot·kv_dim + vh·HeadDim]; K-головы → RMSNorm(k_norm_w) + опциональный RoPE → k_ring[slot·kv_dim + h·HeadDim]. Та же логика HeadDim 128/64.
- **`gather_pred_rows_bf16_kernel`** (256 потоков) — grid = num_slots·(block_size − 1); pred_per_slot = block_size − 1; slot = dst_row / pred_per_slot; pos = остаток; src_row = slot·block_size + (shift_label ? pos : pos + 1); копирование uint4 (hidden % 8 == 0) или поэлементно.
- **`grouped_conv_kernel`** (256 потоков) — grid (tokens, ceil(work/256)); work = hidden >> 3 если оба % 8 == 0 иначе hidden. Векторная ветка: col = (blockIdx.y·256 + tid) << 3; xf/bf unpack; acc = (base + delta)·x; тапы; add_to_out → rf + round(acc); pack uint4. Скалярная ветка: аналогично scalar grouped_conv_add_norm.
- Константы: **`k_attn_bc = 16`** (KV tile); **`k_attn_q_warps = 2`**; **`k_attn_q_tile = 32`**.
- **`attn_split_count(block_size, q_heads, kv_heads, num_slots = 1) → int`** — gqa = q_heads/kv_heads; q_tiles = ceil(gqa·block_size / 32); total = num_slots·kv_heads·q_tiles; s = 128/max(total, 1); clamp [1, 32].
- **`block_attention_mma_kernel<HeadDim, SplitK, Batched>`** (64 потока = 2 варпа) — grid (kv_heads, slots·q_tiles[, splits]). Flash-attention по кольцевому буферу:
  - Q-тайл в sm_q (swizzle_chunk), k_dch = HeadDim/8 чанков по 8.
  - Границы: r_lo_all = max(prefix_len − ring_slots, 0); sliding: k_min = max(r_lo, prefix_len − (window − 1)); ctx_count = prefix_len − k_min; total_k = ctx_count + block_size.
  - SplitK: тайлы по k_attn_bc; t_begin/t_end по split; пустой сплит пишет m = −INFINITY, l = 0 в split_scratch.
  - Основной цикл: cp_async16 K/V строк (кольцо: slot = (k_min + t) % ring_slots; блоки: bi = t − ctx_count); mma_m16n8k16_bf16 Q·Kᵀ (ldmatrix_x4); softmax online: scale_log2e = rsqrtf(HeadDim)·log2(e); маска k_lo/k_hi (causal: k_hi = q_pos; sliding: k_lo); ex2_approx_ftz; alpha-рескейл o; l-суммы; mma P·V (ldmatrix_x4_trans по V).
  - Эпилог: l-редукция shuffle (xor 1, 2); SplitK → запись (m, l, o·float2) в split_scratch с шагом HeadDim + 4; иначе inv = 1/l, запись pack_bf16x2 в out.
- **`block_attention_reduce_kernel<HeadDim, Batched>`** (32 потока) — grid (q_heads, slots·block_size); merge split-частей: w_old/w_new через ex2_approx_ftz(m_all − m_new); acc по float4/float2; inv = 1/l_all; вывод pack_bf16x2 (uint2 для 128).

### Ланчеры
- **`launch_block_attention<HeadDim, Batched>(grid, rgrid, splits, ...)`** — pdl = pdl_device_enabled(); splits > 1 → mma-ядро + reduce-ядро; иначе только mma (SplitK = false, scratch null).
- **`launch_block_attention_checked<Batched>(...)`** — batched: num_slots/block_size > 0; CHECK указатели (batched: k/v_rings_dev + prefix_lens_dev; иначе k_ring/v_ring); CHECK shape (block_size/q_heads/kv_heads/ring_slots > 0, q_heads % kv_heads == 0, head_dim ∈ {64, 128}); q_tiles = ceil(gqa·block_size/32); need_ws = block_attention_scratch_bytes(...); splits = scratch достаточно ? attn_split_count : 1; solo && splits > 1 && prefix_lens_dev == null → обрезать splits по total_max = min(prefix_len, ring_slots) + block_size (max_useful тайлов); grid = (kv_heads, slots·q_tiles, splits); rgrid = (q_heads, slots·block_size); head_dim 128/64 → launch_block_attention.

### Публичные функции
- **`grouped_conv_add_norm(x, delta, base, norm_w, residual, h_out, tokens, hidden, block_size, taps, group_size, delta_row_stride, delta_side_offset, rms_norm_eps, stream)`** — tokens ≤ 0 → return; CHECK non-null + shape (hidden/block_size/taps/group_size > 0, hidden % group_size == 0); num_groups = hidden/group_size; can_vec = (hidden & 7) == 0 && (group_size & 7) == 0 && hidden ≤ 8192 && все 16-байтные; can_vec && hidden ≤ 4096 → vec_kernel<256, taps == 2>; can_vec → vec_kernel<512, ...>; иначе scalar_kernel<256>. grid = (tokens).
- **`fused_qkv_norm_rope(qkv, q_norm_w, k_norm_w, q, k, v, block_size, q_heads, kv_heads, head_dim, rms_norm_eps, rope_theta, prefix_lens_dev, prefix_len, stream, num_slots, rope_offset_dev, apply_rope)`** — num_slots/block_size ≤ 0 → return; num_slots > 1 → Segmented = true (batched prefix_lens_dev); apply_rope → ApplyRope; neg_2_log_theta_over_d = −2·ln(theta)/head_dim; grid = (total_rows, q_heads + 2·kv_heads); head_dim 128/64; иначе invalid_argument.
- **`fused_kv_norm_rope_store(kv, k_norm_w, k_ring, v_ring, tokens, kv_heads, head_dim, rms_norm_eps, rope_theta, start_pos_dev, start_pos, ring_slots, stream, apply_rope)`** — tokens ≤ 0 → return; launch_fused_kv_norm_rope_store<false, ApplyRope>; grid = (tokens, 2·kv_heads).
- **`fused_kv_norm_rope_store_dev(kv, k_norm_w, rings_dev, total_rows, kv_heads, head_dim, rms_norm_eps, rope_theta, ring_slots, stream, apply_rope)`** — total_rows ≤ 0 || rings_dev null → return; launch<true, ApplyRope> (Segmented).
- **`gather_pred_rows_bf16(h, out, num_slots, block_size, hidden, shift_label, stream)`** — num_slots ≤ 0 || block_size ≤ 1 → return; CHECK h/out/hidden; grid = num_slots·(block_size − 1), 256 потоков.
- **`grouped_conv(x, delta, base, out, tokens, hidden, block_size, taps, group_size, delta_row_stride, delta_side_offset, add_to_out, stream)`** — CHECK; num_groups; work = hidden >> 3 или hidden; grid = (tokens, ceil(work/256)); grouped_conv_kernel.
- **`block_attention_scratch_bytes(block_size, q_heads, kv_heads, head_dim, num_slots) → size_t`** — невалидно → 0; splits = attn_split_count; splits ≤ 1 → 0; иначе num_slots·splits·q_heads·block_size·(head_dim + 4)·sizeof(float).
- **`block_attention(q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads, kv_heads, head_dim, prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal, stream, split_scratch, split_scratch_bytes)`** — solo-перегрузка → launch_block_attention_checked<false>(..., num_slots = 1).
- **`block_attention(q, k_blk, v_blk, k_rings_dev, v_rings_dev, out, num_slots, block_size, q_heads, kv_heads, head_dim, prefix_lens_dev, ring_slots, sliding_window, is_causal, stream, split_scratch, split_scratch_bytes)`** — batched-перегрузка → launch_block_attention_checked<true>(..., prefix_len = 0).

## src/models/common/dflash2/kernels/device.cuh (91 строк)

Device-хелперы DFlash2-ядер. `seppia::dflash2::kernels::detail`. Зависит от kernels/common/{convert,pdl}.cuh.

- **`load_dep_u4(const void*) → uint4`** — sm_90+: pdl_load_dep_u4; иначе обычное чтение uint4.
- **`load_dep_u32(const void*) → uint32`** — sm_90+: asm volatile "ld.global.u32"; иначе cast.
- **`load_dep_u2(const void*) → uint2`** — sm_90+: asm "ld.global.v2.u32"; иначе cast.
- **`load_dep_i64(const int64_t*) → int64`** — sm_90+: pdl_load_dep_i64; иначе cast.
- **`dot_wf8_bf16x8(wf[8], xv uint4, acc float) → float`** — 8 fmaf: bf16_lo/hi_to_f32 по словам xv.x..x.w, умножение на wf[0..7].
- **`dot_wf4_bf16x4(wf[4], xv uint2, acc float) → float`** — 4 fmaf аналогично.
- **`i4_byte_to_bf16x2(byte_pair uint32) → uint32`** — упаковка int4-пары в bf16x2: packed = (bp & 0xF) | ((bp & 0xF0) << 12) | 0x43004300; вычитание bias 0x43084308 через __hsub2 → точные bf16 (q − 8) для q ∈ [0, 15].
- **`apply_neox_rope_pair(x0, x1, pair, pos, neg_2_log_theta_over_d, out0, out1)`** — inv_freq = expf(pair · neg_2_log_theta_over_d); sincos_cody_waite(pos · inv_freq) → s, c; out0 = fmaf(x0, c, −x1·s); out1 = fmaf(x0, s, x1·c) (NEO/X-style RoPE-поворот пары).

## src/models/common/dflash2/kernels/gemv.cu (809 строк)

int4 GEMV/GEMV-SwiGLU ядра DFlash2 + params-ядра. `seppia::dflash2::kernels`. Зависит от dflash2.h, device.cuh, kernels/common/{convert,l2,mma,numerics,pdl}.cuh.

### Внутреннее
- **`DraftTokenPack`** — {int32 tokens[k_max_block_size]} (передача override-токенов по значению).
- **`set_params_kernel`** (32 потока) — block_ids[tid] (tid < block_size): a = anchor_dev ? *anchor_dev : anchor_token; вне [0, vocab) → mask_token_id; block_ids[0] = a, остальные = mask. tid == 0: commit_start_pos (если write_commit_pos), prefix_len, rope_pos_offset, temperature, top_k, top_p, seed, draft_count = block_size − 1, tree_temp/depth_decay/max_width/target_nodes/evict_nodes, tree_exhausted = 0, suffix_hint.
- **`set_commit_pos_kernel`** — tid 0 пишет commit_start_pos.
- **`override_draft_tokens_kernel`** — draft_tokens[tid] = pack.tokens[tid], confidences = 1.0f (tid < count); draft_count = count.
- **`quantize_int4_g128_kernel`** (128 потоков, 4 варпа) — warp = группа 128 элементов; amax = warp_reduce_max(|f|); valid = valid_quant_amax(amax); scale f16 = amax/7 (clamp); q = clamp(round(f/s) + 8, 0, 15) (invalid → 8); lo16 = q0 | q1<<4 | q2<<8 | q3<<12; hi16 = shfl_down(lo16, 1); чётные lanes пишут u32 (row·cols/8 + grp·16 + lane/2); lane 0 → scale f16.
- **`quantize_int4_g32_kernel`** — та же квантизация, но sub-группы по 32: s = lane >> 3, sub = lane & 7; amax по xor-shuffle (4, 2, 1) внутри 8-лейн-подгруппы; вывод: out_qwords[row·cols/8 + sg·16 + t·4 + s]; scales[sg_idx·4 + s].
- **`int4_g32_mma_accum<SplitK, MBlocks, Evict>`** (device) — для g32-весов (4 scales на 128-группу): load_sg читает uint4 квантов + uint2 scales (ld_stream с L2-политикой; invalid → 0x88888888 = q = 8); конвейер (k_pipe = MBlocks == 1 || SplitK ≤ 4): prefetch следующей группы; по 4 под-группам s: af0/af1 = i4_byte_to_bf16x2 (low/high байты); mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y) и (af1, xv.z, xv.w); acc += gacc · scale (valid_a → acc[0..1], valid_b → acc[2..3]).
- **`int4_g128_mma_accum<SplitK, MBlocks, Evict>`** (device) — g128-веса: 1 scale на группу; load_grp; k_pipe = MBlocks == 1 || (MBlocks ≤ 3 && SplitK ≤ 4); gacc по MBlocks; acc += gacc · {sa, sb}.
- **`int4_g32_gemv_bf16_kernel<SplitK, AddToOut, MBlocks, Evict>`** (SplitK·32 потоков) — grid (ceil(rows/16), ceil(m/(MBlocks·8))); r0 = blockIdx.x·16; ra/rb = r0 + g / r0 + g + 8 (valid_a/valid_b < rows); accum → cs[SplitK][8][16] shared; редукция по SplitK; вывод bf16 (AddToOut → read-modify-write).
- **`int4_gemv_bf16_kernel<SplitK, AddToOut, MBlocks, Evict>`** (launch_bounds SplitK·32, minBlocks (SplitK == 4 && MBlocks == 1) ? 8 : 1) — то же с g128-аккумулятором.
- **`int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, IsG32, Evict>`** (2·SplitK·32 потоков) — варпы [0, SplitK) = gate, [SplitK, 2·SplitK) = up (is_up); row_base = up ? inter + r0 : r0; valid по inter; cs[2][SplitK][8][16]; y = sigmoid(g_sum)·u_sum = (g/(1 + exp(−g)))·u; вывод bf16 в out[(m_base + mb·8 + mi)·inter + out_col].
- **`launch_int4_gemv_split<SplitK, MBlocks, Evict>`** — выбор g32/g128 × AddToOut ядра.
- **`dispatch_int4_gemv_mb<MBlocks, Evict>`** — grid ((rows + 15)/16, ceil(m/(MBlocks·8))); SplitK: rows ≤ 2560 && num_groups == 16 → 16; rows ≤ 2560 && num_groups ≥ 8 → 8; иначе 4.
- **`launch_int4_swiglu_split` / `dispatch_int4_swiglu_mb`** — inter = rows/2; grid ((inter + 15)/16, ...); SplitK: inter ≤ 2560 && num_groups ≥ 8 → 8; иначе 4.
- **`dispatch_int4_gemv/swiglu<Evict>`** — MBlocks по m: ≤ 8 → 1; ≤ 16 → 2; ≤ 24 → 3; иначе 4.

### Публичные функции
- **`set_params(params_dev, anchor_token, anchor_dev, mask_token_id, block_size, prefix_len, temperature, stream, top_k, top_p, seed, tree_temp, tree_depth_decay, tree_max_width, suffix_hint, rope_pos_offset, vocab_size, tree_target_nodes, tree_evict_nodes)`** — CHECK (params_dev, block_size ∈ [2, k_max_block_size]); set_params_kernel<<<1, 32>>> (write_commit_pos = false); cudaGetLastError.
- **`set_commit_pos(params_dev, commit_start_pos, stream)`** — CHECK ≥ 0; kernel<<<1, 32>>>.
- **`set_advance_params(params_dev, anchor_token, anchor_dev, mask_token_id, block_size, commit_start_pos, prefix_len, temperature, stream, top_k, top_p, seed, tree_temp, tree_depth_decay, tree_max_width, suffix_hint, rope_pos_offset, vocab_size, tree_target_nodes, tree_evict_nodes)`** — CHECK commit_start_pos ≥ 0; тот же kernel с write_commit_pos = true.
- **`supports_int4_gemv(w, m) → bool`** — m ∈ [1, k_max_batch_draft_rows]; формат int4; group_elems ∈ {128, 32}; zeros/row_map null; rows/cols > 0; cols % 128 == 0.
- **`supports_int4_gemv_swiglu(w, m)`** — supports_int4_gemv && rows % 2 == 0.
- **`quantize_int4_g128(w_bf16, rows, cols, out_qwords, out_scales_f16, stream)`** — CHECK cols % 128 == 0; grid = ceil(rows·cols/128 / 4); kernel<<<128>>>.
- **`quantize_int4_g32(...)`** — аналогично.
- **`int4_gemv_bf16(x, m, w, out, add_to_out, facts, paths, stream)`** — m ≤ 0 → return; CHECK non-null + supports; use_l2 = paths.l2_evict_first && facts.has_l2_evict_first; dispatch_int4_gemv<Evict::first | none>.
- **`int4_gemv_swiglu_bf16(x, m, w, out, facts, paths, stream)`** — аналогично, dispatch_int4_swiglu.
- **`override_draft_tokens(params_dev, host_tokens, count, stream)`** — CHECK count ∈ [0, k_max_block_size]; DraftTokenPack по значению; kernel<<<1, 32>>>.

## src/models/common/dflash2/kernels.h (156 строк)

Объявления CUDA-ядер DFlash2. `seppia::dflash2::kernels`. Зависит от kernels/head/topk_lm_head.h, dflash2_config.h, seppia/gpu_facts.h. Forward: DeviceParams, BatchCommitRings, BatchDeviceParams.

- using-реэкспорт из kernels/head: prewarm_topk_attributes, q6k_lm_head_topk, supports_q6k_lm_head_topk, topk_candidates, topk_merge.
- **`set_params(params_dev, anchor_token, anchor_dev, mask_token_id, block_size, prefix_len, temperature, stream, top_k = 0, top_p = 1, seed = 0, tree_temp = 0, tree_depth_decay = 0.95, tree_max_width = 4, suffix_hint = {}, rope_pos_offset = 0, vocab_size = 0, tree_target_nodes = 0, tree_evict_nodes = 0)`**.
- **`set_commit_pos(params_dev, commit_start_pos, stream)`**.
- **`set_advance_params(...)`** — тот же профиль + commit_start_pos обязателен (пишет его).
- **`supports_int4_gemv(w, m)` / `supports_int4_gemv_swiglu(w, m)`** — noexcept-предикаты.
- **`quantize_int4_g128/g32(w_bf16, rows, cols, out_qwords, out_scales_f16, stream)`**.
- **`int4_gemv_bf16(x, m, w, out, add_to_out, facts, paths, stream)`**; **`int4_gemv_swiglu_bf16(x, m, w, out, facts, paths, stream)`**.
- **`supports_compact_q4_head(w)` / `supports_q4_lm_head_topk(w, m, top_k)`** — noexcept.
- **`repack_to_q4_tiles(w, max_rows, dst_q4_tiles, stream)`**.
- **`q4_lm_head_topk(x, m, k, q4_tiles, prefix_vocab, hot_w, total_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids, facts, paths, stream)`**.
- **`grouped_conv_add_norm(x, delta, base, norm_w, residual, h_out, tokens, hidden, block_size, taps, group_size, delta_row_stride, delta_side_offset, rms_norm_eps, stream)`**.
- **`fused_qkv_norm_rope(qkv, q_norm_w, k_norm_w, q, k, v, block_size, q_heads, kv_heads, head_dim, rms_norm_eps, rope_theta, prefix_lens_dev, prefix_len, stream, num_slots = 1, rope_offset_dev = null, apply_rope = true)`**.
- **`fused_kv_norm_rope_store(kv, k_norm_w, k_ring, v_ring, tokens, kv_heads, head_dim, rms_norm_eps, rope_theta, start_pos_dev, start_pos, ring_slots, stream, apply_rope = true)`**.
- **`fused_kv_norm_rope_store_dev(kv, k_norm_w, rings_dev, total_rows, kv_heads, head_dim, rms_norm_eps, rope_theta, ring_slots, stream, apply_rope = true)`**.
- **`gather_pred_rows_bf16(h, out, num_slots, block_size, hidden, shift_label, stream)`**.
- **`override_draft_tokens(params_dev, host_tokens, count, stream)`**.
- **`grouped_conv(x, delta, base, out, tokens, hidden, block_size, taps, group_size, delta_row_stride, delta_side_offset, add_to_out, stream)`**.
- **`block_attention_scratch_bytes(block_size, q_heads, kv_heads, head_dim, num_slots = 1) → size_t`** (noexcept).
- **`block_attention` ×2** — solo (k_ring/v_ring, prefix_len_dev/prefix_len, split_scratch) и batched (k_rings_dev/v_rings_dev, prefix_lens_dev, num_slots).
- **`selector_walk` ×2** — solo (anchor_dev/anchor_token, temperature_dev/temperature, conf_threshold, draft_tokens/count/confidences out, top_k_dev/top_p_dev/seed_dev, sparse_ids/probs out, step_cost_ratio, c0_ratio) и batched (BatchDeviceParams, num_slots, draft_slots_per_req).
- **`selector_tree(cand_ids, unary_logits, h_sel, pred_codebook, succ_codebook, params_dev, pred_slots, top_k, rank, post_softcap, stream, max_nodes_tier = 16)`**.
- **`selector_tree_slots(..., BatchDeviceParams, num_slots, pred_slots_per_req, ..., max_nodes_tier = 16)`**.

## src/models/common/dflash2/kernels/q4_topk.cu (1136 строк)

Compact-Q4 LM-head topk: квантизация x в Q8_1, repack весов в Q4-тайлы, k-split MMA topk + hot-tail. `seppia::dflash2::kernels`. Зависит от dflash2.h, device.cuh, kernels/common/{convert,l2,mma,numerics,pdl,quant_blocks,topk}.cuh, kernels/dense/{s8tc_tiles,weight_tile,weight_tile_dp4a}.cuh.

### Внутреннее
- **`quantize_x_q8_1_dflash2_kernel<BlockMajor>`** (128 потоков) — warp = блок 32; idx = blockIdx.x·4 + warp; amax = warp_reduce_max(|x|); valid_quant_amax; quant_scale_pair(amax, 127) → d, inv_d; q = clamp(round(xf·inv_d), ±127) (invalid → 0); упаковка 4 байт через shfl_xor (1, 2, (b1,2)); lane % 4 == 0 → packed i32 в q8_qs (BlockMajor: dst = ((b·2 + half)·m + mi)·4 + word; иначе idx·8 + lane/2); lane 0 → q8_d[idx] (BlockMajor: b·m + mi).
- **`Q4BlockTile`** — alignas(16) {uint2 q[32]; uint32 d[8]}; static_assert sizeof == k_q4_tile_bytes (288). **`Q4BlockTile2K`** — {uint4 q[32]; uint2 d[8]}; sizeof == 2·288.
- **`store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1)`** — чётные blk → парные Q4BlockTile2K (half = blk & 1); нечётный хвост → одиночный Q4BlockTile после paired_blks = n_blks & ~1; scale — f16x2 clamp (f32x2_to_f16x2_clamped), gid == 0 пишет.
- **`quant_q4_lane_pair(v_lo[4], v_hi[4], q_pack, d_out)`** — amax по 8 значениям + shfl_xor (1, 2); valid = isfinite && amax > 1e-12; d = amax/7; inv_d = 7/amax; q = clamp(round(v·inv_d) + 8, 1, 15) (invalid → 8); pack по 8 бит на элемент (ql | qh << 4) << j·8.
- **`decode_s8tc_word4<Fmt>(word, dw, dm, hi_half, out[4])`** — q6_k/q3_k: (b − ?) — out = (hi ? dm : dw)·b (int8); q4_k/q5_k: out = fmaf(dw, b, −dm) (uint8 смещение); иначе out = dw·b.
- **`repack_row_major_to_q4_tiles_kernel<Fmt>`** (128, grid = ceil(n_tiles·n_blks/4)) — WeightTile<Fmt> декод: gid = lane >> 2, gth = lane & 3; col_lo = blk·32 + (gth >> 1)·8; col_hi = col_lo + 16; hi4 = gth & 1; decode_row(r): load_row_scale + load_block/decode8_f32 → v_lo/v_hi · rs; r0 = tile_idx·16 + gid; decode_row(r0) → q0/d0, decode_row(r0 + 8) → q1/d1; store_q4_block_paired.
- **`repack_s8tc_to_q4_tiles_kernel<Fmt>`** — unpack_s8tc_tile (a0..a3, dw0/dm0, dw1/dm1) → decode_s8tc_word4 (r0: a0/a2; r0+8: a1/a3) → quant_q4_lane_pair → store.
- **`q4_hot_tail_epilogue(fast_1row, ..., sm_vals[4][8][k_q4_max_top_k], sm_ids, stage_vals, stage_ids)`** — fast_1row: только pad (−INFINITY / 0x7FFFFFFF) для pk ≥ 4; иначе merge 4 warp-списков в sm[0] (topk_better/insert_topk_smem) + запись stage.
- **`q4_hot_tail_row_major_kernel<Fmt>`** (128, launch_bounds(128, 4)) — grid (hot_blocks, ceil(m/8)); chunk = chunk_offset + blockIdx.x; hot_count = total_vocab − start_row; fast_1row = hot_count ≤ gridDim.x·4 && top_k ≥ 4; физ. строка через row_map (ld_ro_weight_i32); Tile::load_row_scale + decode8_f32 → dot_wf8_bf16x8 по 8 строкам x; warp_reduce_sum · rs; fast: stage vals/ids по строкам; иначе topk в smem с шагом row_stride = gridDim.x·4; epilogue.
- **`q4_hot_tail_s8tc_kernel<Fmt>`** — аналог для s8tc-тайлов: score_row lambda (tile_idx = phys >> 4, r_in_tile = phys & 15, gid/is_hi_row, t_lane; b0 по 8 блока; unpack_s8tc_tile → decode_s8tc_word4 → dot_wf4_bf16x4 ×2).
- **`q4_mma_block_step<MB>(qx, qy, d_bits, q8_qs, q8_d, blk, m, rg, t, col0, col1, acc[MB][4])`** — a[4] = __vsub4((q >> 0/4 & 0x0F0F0F0F) − 0x08080808) (int4 → signed); dw = half22float2(d_bits); b0/b1 = q8_qs[blk·8·m + 4·m + row·4 + t] (pdl_ldg_dep_i32); mma_m16n8k32_s8(d_int, a, b0, b1); acc += (dw.x·xd0)·d_int / (dw.y·xd1) и т.д. (xd из q8_d).
- **`q4_topk_mma_ksplit_kernel<MB, Evict>`** (256 потоков; launch_bounds 256, minBlocks 1/2 по CUDA-версии) — k_groups = 2, k_warps_per_grp = 4; smem: sm_red[2][2][4][8][17], sm_vals/sm_ids[2][MB·8][k_q4_max_top_k], sm_kth_v/kth_i; инициализация −INFINITY/0x7FFFFFFF; 2 группы по 128 потоков; tile-цикл: tile_idx = it·tile_stride + blockIdx.x·2 + grp; пары Q4BlockTile2K (ld_stream) → q4_mma_block_step ×2 на пару; хвост (нечётный блок) warp 0; редукция в smem: sm_red[st][grp][warp][col][rg/rg+8]; sum по 4 варпам; topk_better против sm_kth; ballot → insert_topk_smem по битам; merge группы 1 в группу 0; запись stage_vals/ids; pad-чанки до q4_blocks.
- **`supports_compact_q4_head_base(w)`** — rows/cols > 0, cols % 32 == 0; s8tc_16x32 → s8tc_supports_format; row_major: bf16 → true; fp8/int8/mxfp8/mxfp8_block32/fp8_block/nvfp4 → scales || data null; int4 → group 128 && cols % 128 == 0 && (scales || data null); q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl/mxfp4/q2_0 → true; q2_k..iq3_s → cols % 256 == 0.
- Ланчеры-шаблоны: launch_repack_row_major_fmt / launch_repack_s8tc_fmt / launch_q4_hot_tail_row_major_fmt / launch_q4_hot_tail_s8tc_fmt.
- **`launch_q4_hot_tail(x, m, prefix_vocab, hot_w, total_vocab, top_k, q4_blocks, hot_blocks, total_chunks, stage_vals, stage_ids, stream)`** — hot_blocks ≤ 0 → return; grid (hot_blocks, ceil(m/8)); s8tc_16x32 → switch по формату (q4_0, q5_0, q8_0, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, iq3_xxs, iq3_s; иначе CHECK false); row_major → switch (bf16, fp8, int8, int4, mxfp8, mxfp8_block32, fp8_block, nvfp4, q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, mxfp4, q2_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s).
- **`dflash2_device_sms() → int`** — кэш atomic<int>[32] по устройству; ошибка/невалидно → 128; cudaDeviceGetAttribute(MultiProcessorCount).
- **`pick_q4_wave_blocks(prefix_vocab, q4_blocks, warps) → int`** — n_tiles = ceil(prefix_vocab/16); max_useful = min(q4_blocks, max(1, ceil(n_tiles/warps))); sms = dflash2_device_sms(); max_useful < sms → max_useful; иначе (max_useful/sms)·sms.
- **`launch_q4_topk_ksplit<MB>(...)`** — active_blocks = pick_q4_wave_blocks(prefix_vocab, q4_blocks, 2); use_l2 → Evict::first иначе none; pdl_launch(q4_topk_mma_ksplit_kernel, grid(active_blocks), 256).

### Публичные функции
- **`supports_compact_q4_head(w)`** — row_map == null && supports_compact_q4_head_base(w).
- **`supports_q4_lm_head_topk(w, m, top_k)`** — m ∈ [1, k_max_batch_draft_rows], top_k ∈ [1, k_q4_max_top_k (32)], base-предикат.
- **`repack_to_q4_tiles(w, max_rows, dst_q4_tiles, stream)`** — CHECK (data/dst non-null, supported, max_rows ∈ (0, rows]); grid = ceil(n_tiles·n_blks/4); s8tc → repack_s8tc (11 форматов), иначе repack_row_major (29 форматов); cudaGetLastError.
- **`q4_lm_head_topk(x, m, k, q4_tiles, prefix_vocab, hot_w, total_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids, facts, paths, stream)`** — m ≤ 0 → return; CHECK non-null + (supports_q4_lm_head_topk(hot_w, m, top_k) && k == hot_w.cols && prefix_vocab ∈ (0, total_vocab] && total_vocab ≤ hot_w.rows); nblocks = k >> 5; use_l2; q4_blocks = q4_topk_blocks(prefix_vocab); hot_blocks = q4_hot_tail_blocks(total_vocab − prefix_vocab); total_chunks = сумма; по чанкам m по 32: quantize_x_q8_1_dflash2_kernel<true> (grid ceil(chunk·nblocks/4)); k-split по chunk ≤ 8/16/24/else → MB = 1/2/3/4; launch_q4_hot_tail.

## src/models/common/dflash2/kernels/select_common.cuh (255 строк)

Device-хелперы селектора (codebook pred/succ). `seppia::dflash2::kernels::detail`. Зависит от dflash2.h, device.cuh, kernels/common/{convert,l2,pdl,topk}.cuh.

- using: i8_sm_word_to_i8x4, pdl_ldg_dep_bf16, warp_reduce_sum, QuantFormat.
- **`read_codebook<Fmt>(data, scales, row, col, rank) → float`** — int4: qw[row·(rank>>3) + col>>3], q = (word >> (col&7)·4) & 0xF − 8; scale g_idx = row·(rank>>7) + col>>7 (f16); результат q·scale. int8: word i32 → i8_sm_word_to_i8x4, v = (unpacked >> (col&3)·8) & 0xFF (int8); v·scales[row] (float). Иначе (bf16): b[row·rank + col].
- **`load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank, tid, sm_ph)`** — pred_tok вне [0, pred_vocab) → sm_ph = 0; rank % 8 == 0: int8 — ps = scales[pred_tok]·k_int8_sm_unit; строка uint2 qw; по 8: i8_sm_lo/hi_to_bf16x2 → bf16_lo/hi_to_f32 · ps · hf[j] → float4 ×2 в sm_ph. bf16 — unpack_bf16x8 строки и h_sel → поэлементно pf·hf. int4 — слово w, ps из f16-масштаба (r >> 7), (w nibble − 8)·ps·hf. Иначе (rank % 8 ≠ 0): поэлементно read_codebook · h_sel.
- **`dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane) → float`** — cand_tok вне диапазона → 0; rank % 8 == 0: int8 — ss = scales[cand_tok]·k_int8_sm_unit; строка qw; по 8 (lane·8, шаг 256): fmaf(ph, bf16_lo/hi) → ·ss в конце. bf16 — sf unpack → fmaf. int4 — gacc по 8 nibbles → ·ss. Иначе: поэлементно fmaf(sm_ph[r], read_codebook) шаг 32. Возврат warp_reduce_sum(acc).
- **`dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, launch)`** — CHECK форматы равны; int4 → CHECK scales + group_elems == 128 + rank % 128 == 0, launch(integral_constant<int4>, scales×2); int8 → CHECK scales; bf16 → launch(nullptr, nullptr); иначе invalid_argument.

## src/models/common/dflash2/kernels/select_tree.cu (734 строки)

Tree-селектор DFlash2: жадный рост дерева кандидатов по codebook-скорам. `seppia::dflash2::kernels`. Зависит от select_common.cuh.

### Device-хелперы
- **`pack_dfs_tree_spec<MaxNodes>(n_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_first_ch, sm_next_sib, sm_sub_sz, sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, ts, draft_tokens_out)`** — инициализация first_ch/next_sib = −1, sub_sz = 1; очистка TreeSpec (parent = −1, depth/masks/tokens = 0, pad = 0); справа налево: sub_sz[p] += sub_sz[r], next_sib[r] = first_ch[p], first_ch[p] = r; DFS-стек от корня: порядок обхода — дети отсортированы по sub_sz (спуск) и id (при равенстве): вставка key в стек сдвигом (sub_sz больше → раньше; равные — больший id позже); mapping raw↔dfs; заполнение ts: tokens[b] = raw_tok[dfs→raw]; parent = raw_to_dfs[raw_par]; depth; child_mask[par] |= 1 << b; attn_mask[b] = attn_mask[par] | (1 << b); attn_mask[0] = 1; draft_tokens_out[b−1] = token (b ∈ (0, k_max_block_size]); max_depth.
- **`write_linear_tree_spec(ts, n_nodes, anchor)`** — линейная цепь: parent[i] = i−1 (i = 0 → −1); depth = i; attn_mask = prefix_bitmask_u64(i+1); child_mask = 1 << (i+1); tokens[0] = anchor; хвост обнулён; max_depth = n_nodes − 1.
- **`copy_tree_spec(dst, src)`** — покомпонентное копирование TreeSpec.
- **`zero_tree_meta(meta)`** — probe_count/spine_len/deep_prob/exp_spine = 0; массивы probe_nodes/probe_exp_tokens/spine_tokens обнулены.
- **`fill_tree_meta<MaxNodes>(actual_nodes, evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_true_prob, sm_probes, meta)`** — push_probe (уникальные k ∈ [1, actual_nodes]): nodes ≤ 4 → {actual}; ≤ 8 → {p0 = evict ∈ [4, n) ? evict : max(4, 5n/8), actual}; иначе q0 = max(4, n/4), q1 = max(q0+1, n/2), q2 = max(q1+1, 3n/4), замена ближайшего к evict_nodes, сортировка; probe_exp_tokens = кумулятивная сумма sm_true_prob до k; минимальная глубина каскада min(5, max(1, n−1)); лучший лист: dep ≥ min_depth, приоритет p ≥ 0.35, затем глубота/ prob; spine_tokens — путь от листа к корню; exp_spine = Σ prob.
- **`selector_tree_impl<Fmt, MaxNodes, IsSolo>(...)`** — основной device-алгоритм (512 потоков):
  - smem: sm_ph[k_max_selector_rank], sm_scores[k_max_top_k], sm_cand_prob/true_prob[MaxNodes][k_max_top_k], sm_cand_used, sm_raw_tok/prob, sm_true_prob, sm_raw_par/dep/nch/on_suf, sm_suf_slot/inj, sm_wbest_p/i[16], sm_expand_u, sm_actual_nodes, sm_exhausted, sm_first_ch/next_sib/sub_sz/stk/raw_to_dfs/dfs_to_raw, sm_probes.
  - Параметры: raw_temp; tree_temp = IsSolo ? params->tree_temp : (raw > 0 ? 1.25 : 1.60); depth_decay = solo ? params : 0.95; max_width = solo ? min(top_k, max(1, tree_max_width)) : min(top_k, 4); target_nodes = req > 0 ? min(MaxNodes, max(1, req)) : min(MaxNodes, pred_slots + 1); req_evict (solo); suffix hint (solo: suf_ml/suf_cnt).
  - **Solo greedy-ретрейд** (tree_temp ≤ 0 || max_width ≤ 1): lin_nodes = min(target, pred_slots + 1); linear tree_spec (+ evict-спека при evict ∈ [4, lin_nodes)); meta probes; цикл по слотам: load_pred_h_to_smem → dot_succ_warp → sm_scores (post_softcap tanh) → argmax → sm_raw_tok[s+1], tokens в tree_spec/tree_spec_evict/draft_tokens; draft_count = lin_slots; tree_exhausted = (lin_nodes < target); возврат.
  - Инициализация: sm_raw_tok[0] = anchor (block_ids[0] / anchor_tokens[bi]); par/dep/nch = −1/0/0; prob = 1; on_suf = (solo && suf_ml ≥ 6 && suf_cnt > 0); expand_u = 0 (при pred_slots > 0 && target > 1); actual = target.
  - **Цикл роста** (step = 0..target−2): u = expand_u; s = dep[u]; pred_tok = raw_tok[u]; h_off = slot_h_base + s·rank; load_pred_h_to_smem; dot по top_k (16 варпов) → sm_scores (+ softcap); suffix-инъекция (solo, on_suf, s < suf_cnt): токен suffix_hint.tokens[s] найден в кандидатах → sm_scores[hit] += 0.35·(suf_ml − 5), suf_slot = hit, suf_inj = 0; не найден → suf_slot = argmin, suf_inj = 1; softmax по top_k с inv_t = 1/tree_temp и inv_t_raw = 1/(raw_temp·k_draft_temp_scale): prob = raw_prob[u]·depth_decay·e/Σe; true_prob = true_prob[u]·e_raw/Σe_raw; suffix-инъекция заменяет prob/true_prob на raw_prob·p_cond (p_cond = u == 0 ? min(0.5, 0.08·(suf_ml − 4)) : 0.80); sm_cand_prob/true_prob/used.
  - Выбор расширения: по всем u ≤ step с dep < pred_slots && nch < max_width && !used: локальный max по (lane) → warp shfl_down → sm_wbest_p/i[16 warp] → tid 0 глобальный argmax (tie → меньший индекс); best_p < 0 → exhausted (actual = step + 1, expand_u = −1); иначе v = step + 1: used-бит, nch++, raw_tok[v] = suffix-токен (inj) или cand_ids; par/dep/nch/prob/true_prob/on_suf; expand_u = (dep[v] < pred_slots && step + 1 < max_steps) ? v : −1.
  - Эпилог (tid 0): solo → pack_dfs_tree_spec(tree_spec, draft_tokens); evict-спека (req_evict ≥ 4 && < actual) или copy; fill_tree_meta; draft_count = actual − 1; tree_exhausted. batch → pack в out.slot_trees[bi] + tok_out; conf_out[s] = true_prob[dfs s+1]; draft_counts[bi] = actual − 1.
- **`selector_tree_solo_kernel<Fmt, MaxNodes>`** / **`selector_tree_slots_kernel<Fmt, MaxNodes>`** (512 потоков) — обёртки impl (IsSolo = true/false).

### Публичные функции
- **`selector_tree(cand_ids, unary_logits, h_sel, pred_codebook, succ_codebook, params_dev, pred_slots, top_k, rank, post_softcap, stream, max_nodes_tier = 16)`** — CHECK non-null + pred_slots ∈ [1, k_max_block_size), top_k ∈ [1, k_max_top_k], rank ∈ [1, k_max_selector_rank]; wide = max_nodes_tier > 16 → MaxNodes = 64 иначе 16; dispatch_codebook_fmt → selector_tree_solo_kernel<<<1, 512>>>.
- **`selector_tree_slots(..., BatchDeviceParams, num_slots, pred_slots_per_req, top_k, rank, post_softcap, stream, max_nodes_tier = 16)`** — num_slots/pred_slots ≤ 0 → return; CHECK num_slots ≤ k_max_batch_tree_slots, pred_slots_per_req < k_max_block_size; wide → 64/16; grid = (num_slots).

## src/models/common/dflash2/kernels/select_walk.cu (387 строк)

Walk-селектор (последовательный draft) solo и batch. `seppia::dflash2::kernels`. Зависит от select_common.cuh, kernels/head/head_device.cuh.

### Device-хелперы
- **`bellman_step(step_prob, slot, step_cost_ratio, cum_surv, exp_toks, best_rate, best_k, sm_stop)`** — cum_surv ·= step_prob; exp_toks += cum_surv; k = slot + 1; rate = exp_toks / (1 + (k−1)·step_cost_ratio); rate > best_rate → best; cum_surv ≤ best_rate·step_cost_ratio → sm_stop = 1.
- **`warp_argmax_scores(sm_scores, top_k, lane, val, best_val, best_idx) → bool`** — NaN-детект (__any_sync val != val): есть NaN → best = первый NaN (lane 0 сканирует), return true; иначе shfl_xor-редукция max (tie → меньший индекс), return false.

### Ядра
- **`selector_walk_kernel<Fmt>`** (512 потоков, launch_bounds(512, 1), grid 1) — smem sm_ph[k_max_selector_rank], sm_scores[k_max_top_k], sm_pred_tok, sm_stop. Адаптивный режим: adaptive = step_cost_ratio > 0; best_k = (adaptive && c0_ratio > 0) ? 0 : slots; best_rate = 1/c0_ratio. Цикл по slot: load_pred_h_to_smem(pred_tok) → dot_succ_warp по кандидатам (warp по c, lane 0: s = unary + dot, softcap tanh) → warp 0: raw_temp (temp_dev ?: scalar); slot_scale = clamp(k_draft_temp_scale + slot·k_slot_tau_slope, 0.05, 4); temperature = raw·scale; stochastic = temperature > 0 && sparse-выходы:
  - **Stochastic**: top_k_req/top_p/seed из dev-указателей (relaxed); u — splitmix64 от seed ^ slot·0xD1B54A32D192ED03 (+ 0x9E3779B97F4A7C15, умножения 0xBF58476D1CE4E5B9/0x94D049BB133111EB, >> 40 · 2⁻²⁴); warp_sample_sparse_topk(s_val, s_cid, top_k, temperature, top_k_req, top_p, u, lane, sparse_ids/probs, &top_p0); confidence = conf_threshold > 0 ? (top_p0 > thr ? 1 : 0) : top_p0; chosen; sm_pred_tok; adaptive → bellman_step(0.90·top_p0, ...).
  - **Greedy**: warp_argmax_scores; max_prob = 1/Σexp((val − best)·inv_t); confidence аналогично; chosen = cand_ids[best_idx]; bellman_step(max_prob, ...).
  - adaptive → sm_stop → break. Эпилог: draft_count = adaptive ? best_k : slots.
- **`selector_walk_segs_kernel<Fmt>`** (512, grid = num_slots) — batch по слотам (bi = blockIdx.x): anchor = in.anchor_tokens[bi]; use_gumbel = has_gumbel[bi] && raw_temp > 0; seed/counter0 из rng_seeds/rng_counters; цикл s = 0..draft_slots_per_req−1: slot_scale = gumbel ? 1 : clamp-формула; slot_temp; inv_t; load_pred_h_to_smem (global_row = bi·draft_slots_per_req + s); dot по кандидатам; warp 0: argmax; p = exp((val − best)·inv_t); sum_p; use_gumbel && !any_nan → g = gumbel(seed, counter0 + s, 0, my_tok); g_val = val·inv_t + g; shfl-argmax → chosen_idx; lane 0: tok_out[s] = cand_ids[chosen_idx]; conf_out[s] = max_prob; sm_pred_tok; draft_counts[bi] = draft_slots_per_req.

### Публичные функции
- **`selector_walk(cand_ids, unary_logits, h_sel, pred_codebook, succ_codebook, anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k, rank, post_softcap, draft_tokens_out, draft_count_out, draft_confidences_out, conf_threshold, stream, top_k_dev, top_p_dev, seed_dev, sparse_ids_out, sparse_probs_out, step_cost_ratio, c0_ratio)`** — CHECK non-null + slots ≥ 1, top_k ∈ [1, k_max_top_k], rank ∈ [1, k_max_selector_rank]; dispatch_codebook_fmt → selector_walk_kernel<<<1, 512>>> (pred_vocab = pred_codebook.rows, succ_vocab = succ_codebook.rows).
- **`selector_walk(cand_ids, unary_logits, h_sel, pred_codebook, succ_codebook, params_dev, num_slots, draft_slots_per_req, top_k, rank, post_softcap, stream)`** — num_slots/draft_slots ≤ 0 → return; CHECK num_slots ≤ k_max_batch_draft_slots, draft_slots ≤ k_max_block_size; selector_walk_segs_kernel<<<num_slots, 512>>>.

## src/models/common/dflash2/load.cpp (1209 строк)

Загрузка весов DFlash2, планирование размещения (placement), конструктор/деструктор DFlash2, init_shortlist. `seppia::dflash2`. Зависит от internal.h, core/bump, cuda/probe, weights/io/checkpoint, cuda/{buffer,uploader}, kernels/{blas,dense}, weights/{nvfp4_reorder,layout}, seppia/vram.

### Внутреннее (анонимный неймспейс)
- **`detect_nvfp4_module(bundle, weight_name) → optional<Nvfp4DenseNames>`** — GGUF → nullopt; суффикс ".weight"; probe_nvfp4_dense(stem), затем "model." + stem; special: "fc.weight" → "encoder.fc".
- **`upload_raw_tensor(t, dst_dev, uploader, stream)`** — UploadSlice{mapped, file_offset, bytes, dst, mapped ? null : data}.
- **`upload_tensor_as_bf16(bundle, t, dst_dev, uploader, stream)`** — bf16 storage → raw; иначе read_tensor_f32 → f32_to_bf16 → upload из RAM.
- **`Upload`** — {DeviceBuffer& stage; Uploader&; Stream}.
- **`WeightPass`** — {Bump heap = Bump::measure(); stage_bytes; Upload* io}; stage(bytes) — max stage_bytes, io ? CHECK ≤ stage.bytes : null; raw(t, dst, off) / bf16(bundle, t, dst, off) —upload через io.
- **`DenseSliceBytes`** — {data_bytes; scale_bytes}.
- **`dense_slice_bytes(rows, cols, fmt, int4_group = 128)`** — CHECK dims > 0; bf16 → r·c·2; int8/fp8 → r·c, r·4; int4 → CHECK cols % 128 == 0 && group ∈ {32, 128}; r·c/2, r·(c/group)·2; nvfp4 → CHECK cols % 16; r·c/2, r·c/16; иначе format_spec: block_bytes && qk && !needs_scales && cols % qk → r·(c/qk)·block_bytes; иначе invalid_argument.
- **`quantize_dense_bf16(bf16_dev, rows, cols, fmt, int4_group, q_dst, s_dst, stream)`** — int4 → quantize_int4_g32/g128; fp8 → quantize_fp8_rows; int8 → quantize_int8_rows; иначе CHECK.
- **`load_nvfp4_matrix(bundle, names, rows, cols, pass)`** — require weight/weight_scale; CHECK u8/fp8_e4m3 + размеры; read_nvfp4_dense_scales; heap.alloc(align 256); raw ×2; Dense{nvfp4, global_scale, act.scale}; act_scale ≤ 0 → ActMode::a16 decode/prefill.
- **`try_load_stacked_nvfp4(bundle, names_list, row_counts, cols, pass) → optional<Dense>`** — scale-совпадение close_f32 (1e-7); иначе nullopt; total_rows; единый буфер data+scales; по частям raw сoff; Dense с ref-масштабами.
- **`load_raw_quant_stacked(entries, row_counts, cols, fmt, pass)`** — check_tensor_shape; total; alloc; CHECK bytes; raw подряд; Dense{group 0}.
- **`load_stacked_dense(bundle, entries, row_counts, cols, fmt, pass, int4_group = 128, allow_raw_quant = true)`** — все entries одинаковый квант-storage && allow_raw_quant → storage_to_quant_format → load_raw_quant_stacked; иначе: bf16-конвертация в stage (или heap при fmt == bf16); fmt == bf16 → Dense; иначе alloc q/s + quantize_dense_bf16; group_elems = int4 ? int4_group : 0.
- **`load_dense_matrix(bundle, logical_name, rows, cols, fallback_fmt, pass, int4_group)`** — detect_nvfp4 → load_nvfp4_matrix; иначе require_tensor + load_stacked_dense (1 entry).
- **`k_max_cb_chunk_rows = 16384`**; **`codebook_quant_stage_bytes(rows, cols, fmt)`** — align256(bf16) + align256(q) + align256(scale).
- **`load_codebook_to_host(bundle, t, rows, cols, fmt, host_data_dst, host_scale_dst, dev_data_dst, dev_scale_dst, stage, uploader, stream) → Dense`** — bf16-формат: bf16 storage → mapped ? uploader.read_host : memcpy; иначе read_tensor_bf16_into; Dense{dev_data, ...}. Квант: chunk_rows = min(rows, 16384); CHECK stage ≥ codebook_quant_stage_bytes; converted_bf16 при не-bf16 storage; по чанкам: upload bf16-строки → quantize_dense_bf16 → cudaMemcpyAsync D2H q/s → cuda::sync_setup; Dense{dev_data, dev_scale, group = int4 ? 128 : 0}.
- **`Codebooks`** — {Dense pred; Dense succ}.
- **`load_codebooks(cfg, bundle, fmt, layout, host, pass, pinned, mapped)`** — lambda load(key, data_off, scale_off): require_tensor; rows = vocab, cols = selector_rank; !host → load_stacked_dense(allow_raw_quant = false); host → CHECK shape; stage; CHECK pinned/mapped; load_codebook_to_host(pinned + off, mapped + off). Возвращает {pred("candidate_selector.predecessor_codebook"), succ("candidate_selector.successor_codebook")}.
- **`load_bf16_tensor(bundle, t, want, pass) → const bf16*`** — check_tensor_shape; alloc elems·2; pass.bf16.
- **`load_weights(cfg, bundle, format, facts, paths, pass) → WeightSet`** — ctx_proj_fmt = int8 && has_fp8 && (tap_cols/hidden/q_dim/kv_dim % 16 == 0) ? fp8 : format; use_int4_g32_heavy = format != bf16 && hidden/q_dim/inter % 128 == 0; float_heavy_fmt = int4 : format; heavy_grp = 32 : 128; native_nvfp4_heavy = detect layers.0.mlp.down_proj; conv_proj_target = native ? (has_fp8 && != bf16 && hidden/conv_proj_out % 16 ? fp8 : bf16) : format; selector_proj_target = native ? bf16 : format; лямбды linear/matrix/norm/stack (stack: все parts native nvfp4 → try_load_stacked_nvfp4; частичные native → nullopt; mismatch scales → perf note "dflash2_nvfp4_scale2_mismatch" один раз; иначе load_stacked_dense). out: fc = matrix("fc.weight", hidden, tap_cols, ctx); hidden_norm/final_norm; selector_proj = matrix("candidate_selector.hidden_projection.weight", rank, hidden); по слоям: norms (input_layernorm, post_attention_layernorm, self_attn.q/k_norm head_dim); qkv stack {q_dim, kv_dim, kv_dim} → qkv_proj + slice_rows kv_proj; иначе отдельные q/k/v_proj; o_proj (hidden, q_dim, heavy); gate/up stack {inter, inter} → fc1; иначе fc1/up; fc2 = down_proj; act = swiglu; chunk_rows = k_ctx_chunk_rows; conv_taps > 0 → attn_conv_base {2, taps, hidden} + attn_conv_proj (conv_proj_out, hidden, conv_target) + mlp_conv-аналог.
- **`RuntimeBuffers`** — {ring, checkpoint, scratch, params, batch_params, taps, kv_proj, embed, map}.
- **`k_stage_rows = k_max_batch_draft_rows` (128); `k_cascade_io_bytes = 256`**; static_assert k_stage_rows ≥ k_max_block_size.
- **`allocate_runtime(heap, cfg, plan, slot_bytes, scratch, embed_on_host)`** — ring/checkpoint = slot_bytes; scratch = peak; params/batch_params; taps = k_stage_rows·hidden·num_taps·2; kv_proj = k_stage_rows·2·kv_dim·num_layers·2; embed (host) = k_stage_rows·hidden·2; map = plan.map_elems·4.
- **`pinned_bytes(cfg, plan, embed_on_host, host_codebook_bytes)`** — uploads = k_bounce_count · align2(page)(k_bounce_bytes + 2·align); runtime = align(cascade 256) + align(BatchDeviceParams) + align(hot_pin) + align(embed);возвращает pin(codebooks) + max(uploads, runtime).
- **`Candidate`** — {Placement choice; Scratch scratch; CompactQ4 compact; ShortlistTierPlan shortlist; arena_bytes; stage_bytes}. **`Layout = vector<Candidate>`**.
- **`draft_paths(facts)`** — {l2_evict_first = facts.has_l2_evict_first; pdl = facts.has_pdl}.
- **`supports_format(cfg, format)`** — bf16 || int8 || (int4 && hidden/q_dim/inter % 128 == 0).
- **`prepare_config(cfg, in) → int valid`** — CHECK head shape (rows > 0, cols == hidden, rows ≤ vocab); valid = min(head.rows, effective_vocab(target_vocab)); CHECK valid ≥ selector_top_k; selector_top_k = min(valid, clamp(selector_top_k, k_min_selector_top_k, k_max_top_k)); CHECK max_ctx > 0, ring_cap ≥ 0.
- **`shortlist_for(cfg, in, valid_vocab)`** — row_map/override → full; exl3 + exl3_supports_gemv_topk → strips; иначе compact_q4-head → compact_q4; иначе rows; plan_shortlist_tiers(valid, top_k, head.cols, override_rows, mode).
- **`fit_shortlist(plan, layout, tier)`** — s8tc_16x32 только: урезать тиры ≥ tier+1 (map_elems -= map_length; vocabs[keep] = vocabs[full]; count = tier + 2; compact обнулить).
- **`source_id(path, cfg, in, valid_vocab)`** — fnv1a64(path) + hash_combine всех dims/format-полей.
- **`measure_layout(cfg, bundle, in, valid_vocab) → Layout`** — tiers = shortlist_for; paths; WeightPass; core = load_weights; native = fc2.w.format == nvfp4; slot = total_kv_ring_bytes; source; standard = (int4 && rank % 128 == 0) ? int4 : (bf16 ? bf16 : int8); peaks[3] (по tier+1); циклы host × fmt {bf16, int8, int4} (fmt != standard && !(bf16 && native && format == int8) → skip): cb = plan_codebook_layout; load_codebooks (state); tiers {1, 0, −1} (compact.tier); fit_shortlist; pinned = pinned_bytes; scratch peak (measure_scratch один раз на tier); heap = state.heap + allocate_runtime; bytes = heap.used_bytes; CHECK overflow; Placement{format, codebook_format, host_codebooks, compact_tier, full_ring_cap, device_bytes = bytes + compact, load_peak_bytes = bytes + max(compact, stage), pinned_host_bytes, neural_slot_bytes, max_neural_slots = k_max_batch_draft_slots, source_id}; Candidate push.
- **`choose_direct(layout, free_bytes, host_opt) → const Candidate*`** — первый с load_peak ≤ free; иначе минимальный (load_peak, device).
- **`re_admit(layout, grant, allow_host)`** — первый candidate с тем же source_id/format/full_ring_cap/neural_slot/max_neural_slots (host по allow_host) ибайты ≤ grant → pointer.
- **`bind_choice(layout, cfg, bundle, in, valid_vocab, grant) → const Candidate*`** — точное равенство choice == grant; иначе embed_on_host → remeasure без staged embed (perf note "dflash2_embed_stage") + re_admit(allow_host = true); иначе throw runtime_error.
- **`meta_path(meta)`** — visit → m.path.
- **`resolve_dflash2_path(settings, model_path)`** — weights_path ? meta_path(read_meta) : discover_checkpoint(model_path) ?: (is_dflash2_checkpoint(model_path) ? meta_path : throw "no DFlash2 checkpoint").

### Публичные функции и методы
- **`measure_placements(input) → vector<Placement>`** — drafter_path = meta_path(read_meta); load_config; prepare_config; !supports_format → пусто; Bundle; measure_layout; choices.
- **`DFlash2::DFlash2(settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens, stream)`** — weight_format_ = int4/int8/bf16 из settings; min_confidence_ = explicit || |min_conf − 0.8| > 1e-6 ? value : 0; step_cost_ratio_ = (explicit && min_conf ≤ 0) ? 0 : k_default; c0_ratio_ = k_default; paths_ = draft_paths; ckpt_path = resolve; cfg_ = load_config; validate_shared_weights; shared_; embed_on_host_; grant = settings.placement: full_ring_cap_ = grant ?: (free_above_floor = available_vram_above_floor(−1, reserve); has_full_attention → default_full_ring_cap); cap && max_ctx > cap → perf note "dflash2_full_ring_capped"; !supports_format → CHECK !grant; weight_format_ = int8 + note "dflash2_int4_align_fallback"; base_max_tokens_ = explicit ? clamp(settings.max_tokens, 1, num_draft_tokens) : num_draft_tokens; max_verify_nodes_; max_tokens_ = verify > 0 ? clamp(verify − 1, 1, base) : base; PlacementInput in{...}; valid_vocab_ = prepare_config; Bundle; layout = measure_layout; selected = grant ? bind_choice : choose_direct(free, host_codebooks); CHECK selected; host_codebooks → try_pin(codebook bytes, host_pin_headroom) → codebooks_host_/on_host_ (note "dflash2_host_codebooks") или fail → note "dflash2_codebook_vram" + re_admit/choose_direct(false); cb_layout = plan_codebook_layout; codebook_bytes_; scratch draft/commit/peak; ring_slots_ = effective_ring_slots; layer_ring_slots_/offsets; kv_ring_bytes_ = total_kv_ring_bytes; CHECK == choice.neural_slot_bytes; trim_stream_/activity_done_; arena_ = DeviceBuffer(arena_bytes); Uploader + stage + StreamDrain guard; WeightPass over arena; load_weights; fc_/hidden_norm_/final_norm_/selector_proj_/layers_; load_codebooks → pred/succ_codebook_; CHECK stage_bytes == selected; allocate_runtime; CHECK heap.used == arena; буферы (ring/checkpoint/scratch/params/batch/taps/kv_proj stride/embed/map); ly.k_ring/v_ring = slot_layer_k/v_ring(0, l); embed_on_host → staging mask-строк (k_stage_rows memcpy H2D); memset kv_ring/params/batch_params; q8_workspace (shared или own + init); sync_setup; release_gpu; stage.reset; try_pin cascade_io (256) / batch_io (sizeof BatchDeviceParams) (fail → note "unpinned_host" + unpinned fallback); events batch_draft_done_/batch_commit_h2d_done_/batch_draft_h2d_done_; init_shortlist(plan, compact, stream); sync_setup; CHECK workspace_bytes == choice.device_bytes; fingerprint_hash_ = fnv1a64("seppia.draft.dflash2.v1") + hash_combine(num_layers, hidden, block_size, selector_rank, ring_slots, weight_format, fc2 format; exl3_strip_mode → + "exl3_strips.v2" hash + total_strips/pinned_tail/hot_strips/num_tiers); drain_guard.disarm(); log::info "dflash2: loaded %d layers, block=..., ring=..., format=... (proj, ctx), codebooks=host/vram(MiB), draft_ws/commit_ws/scratch/heap MiB[, exl3_strips=... (tail, hot)]".
- **`DFlash2::~DFlash2()`** — drain_teardown по inflight-событиям (shortlist_h2d_ev_, batch_draft_h2d_done_, batch_commit_h2d_done_, activity_done_).
- **`DFlash2::init_shortlist(plan, chosen, stream)`** — CHECK plan.count > 0; num_tiers_; pruned_tiers = count − 1; vocab = vocabs[pruned]; is_exl3 = unembed.format == exl3; pruned == 0 → tiers_[0] = {vocab, vocab, map (row_map или null для exl3), 0, strips, strips, null}; return; exl3_strip_mode_ = is_exl3; total_strips_; pinned_tail_count_/begin_; keys = exl3 ? total_strips : vocab; tiers_[pruned] = {vocab, keys, null, 0, total_strips, total_strips, null}; try_pin(hot_pin_bytes) (fail → note "unpinned_host"); shortlist_hot_pinned_; hot_mask_(keys, 0); host_init(plan.map_elems) = plan.fill_map; по прунен-тирам t: rows = vocabs[t]; elems = map_length(t); hot = elems − hot_slots; prefix = hot − pinned_tail; map = shortlist_map_dev_ + off; tiers_[t] = exl3 ? {rows, hot, null, 0, prefix, elems, map} : {rows, hot, map, 0}; бит 1 << t в hot_mask_[key] для hot_ring[t][s] = host_init[off + hot + s]; off += elems; preferred().bytes > 0: chosen.bytes > 0 → compact_q4_buf_ = DeviceBuffer + repack_to_q4_tiles(unembed, chosen.rows) + compact_q4_vocab_ = chosen.rows; иначе note "dflash2_compact_q4_skipped_vram"; memcpyAsync host_init → shortlist_map_dev_; sync_setup.

## src/models/common/dflash2/slots.cpp (948 строк)

Мультислотовый batch-путь DFlash2: slot rings, observe/commit, batch propose. `seppia::dflash2`. Зависит от dflash2.h, models/common/spec/{round,policy}, mem/admission, cuda/probe, core/{check,perf}, nn/ctx.

### Внутреннее
- **`pick_commit_proj_bucket(rows, max_rows) → int`** —бакеты {4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128}: первый b ≥ rows && b ≤ max_rows; иначе max_rows.

### Методы DFlash2
- **`slot_ring_base(slot_id)`** — slot 0 → kv_ring_base_; иначе extra_kv_rings_[slot_id − 1].
- **`slot_layer_k_ring/v_ring(slot_id, layer)`** — slot_ring_base + layer_ring_offsets_[layer].k/.v.
- **`slot_caps()`** — {max_neural_slots = slots_initialized_ ? slot_count_ : k_max_batch_draft_slots; max_suffix_slots = 0; neural_slot_bytes = kv_ring_bytes_}.
- **`init_slots(neural_slots, suffix_slots, stream)`** — ActivityFence; sync_stage по inflight batch-событиям; clear batch-графиков + extra_kv_rings_; slot_count_ = clamp(neural_slots, 1, k_max_batch_draft_slots); slots_initialized_ = true; batch_pending_slots_ = 0; reset_staged_embed_anchors; slot_count_ > 1 → по кольцу DeviceBuffer(kv_ring_bytes_) zero_async; embed_on_host → try_pin(stage_bytes = k_max_batch_draft_rows·hidden·2) (fail → note "unpinned_host") + batch_embed_host_stage_ (memcpy mask-строк); иначе reset.
- **`warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes)`** — !use_cuda_graphs_ || пусто → return; batch_draft_graphs_.prepare(vram_floor, [&]{ init_slots если нужно; prewarm_topk_attributes; sync_active_shortlist; clear-лямбда (reset_slot ×slot_count_, memset params/batch_params, sync_setup); try { ensure_graph; num_layers ≤ k_max_batch_layers → prepare_draft_buckets; ctx_kv_proj && commit_taps_stage → batch_commit_graphs_.prepare(prepare_commit_buckets) } catch → clear + throw; clear; }).
- **`prepare_draft_buckets(slot_counts, verify_row_cap, stream, vram_floor_bytes)`** — DraftWarmItem {active_slot_count; target_nodes; block_tokens; tree_tier; is_tree}; host_params = batch_io_pinned_; tier_count = max(1, num_tiers_); по count: active = bucket_batch_slots(count, slot_count_); slot_row_cap = (active ≥ 5 && cap > 32) ? 32 : cap; lin_block = batch_block_size(...); tree_block = tree ? batch_tree_nodes(active, cap, block_size − 1) : 0; configs: {lin_block, false} + canonical_batch_tree_widths(active, 32, tree_block).widths (tree); по конфигу: block_tokens = tree ? min(block_size, target) : target; tree_tier = tree ? (target ≤ 16 ? 16 : 64) : 0; пропуск block < 2 || active·block > k_max_batch_draft_rows; дубликаты отсев; items; по тирам: prepared → skip; boundary → ++boundary_needed; else ++middle_needed. remaining_slots = k_max_batch_draft_graphs − entries; slots_for_middle = max(0, remaining − boundary); avail = try_available_vram_above_floor; warm_middle = should_warm_middle_shortlist_tiers(...); !warm && middle > 0 → note. По item: need_any_tier (boundary или warm_middle, не prepared); sync inflight draft-h2d; host_in = {} + num_slots/block_size/tree_target_nodes; по batch_idx: anchor = mask, prefix 0, temp 0, seeds 0, gumbel 0, block_ids = mask, k/v_rings[layer][batch_idx] = slot_layer_*_ring(batch_idx, layer); memcpyAsync in → device; record batch_draft_h2d_done_ (throw → drain_teardown); prepare_tier(tier): Ctx::over + run_draft_pass(tier, is_tree, active, block, tree_tier); run_pass; sync_setup; inflight = false; model::prepare_graph(cache, key, stream, run_pass); boundary-тиры; warm_middle → middle (Exhausted → trim + note + warm_middle = false).
- **`prepare_commit_buckets(verify_row_cap, stream)`** — stage_rows = min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows); rows = cap > 0 ? min(stage, cap) : stage; rows ≤ 0 → return; memset commit_taps_stage (stage_rows·stride·2); tokens = mask·rows; slots array; цикл first = 1..rows: bucket = pick_commit_proj_bucket(first, stage_rows); n = min(rows, bucket); first = bucket + 1; count = min(slot_count_, n); direct = count == 1 && n ≤ block_size && n ≤ ring_slots_; projected/fused keys {bucket, false/true}; project = supports_bg_context_proj(n) && !prepared(projected); fuse = !direct && !prepared(fused); ни того ни другого → continue; accepted = n/count + (i < n % count) по слотам; Ctx::over + run_commit_proj(taps, bucket); sync_setup; commit-лямбда = observe_slots(slots, tokens, taps, stride, stream); project → note_context_preprojected + commit; fuse → commit.
- **`reset_slot(slot_id, stream)`** — ActivityFence; сброс preproj; невалидный slot → return; batch_pending → wait batch_draft_done_; slot 0 → reset(stream); иначе extra_kv_rings_[slot−1].zero_async.
- **`retain_slot_prefix(slot_id, prefix_tokens, stream)`** — slot 0 → length_ = max(0, prefix_tokens).
- **`observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream)`** — ActivityFence; валидность; preproj-совпадение (taps == preprojected && rows ≥ total && ctx_kv_proj_dev_) → observe_slots({{slot_id, start_pos + 1, 0, total_rows}}, ...); slot 0 → note_prompt; иначе observe_tokens; skip_rows = max(0, total − ring_slots); чанки k_ctx_chunk_rows: BatchCommitSegment{slot_id, 0, chunk, start + offset}; run_commit(taps + offset·stride, chunk, &segment, 1).
- **`upload_commit_rings(segments, layer_begin, layer_count, stream)`** — CHECK batch_params/pinned + диапазон слоёв + segmento ≤ k_max_batch_draft_slots; CHECK не в capture; sync inflight commit-h2d; по слоям: host_params->commit_rings[offset]: segment_count; segments[i] + k/v_rings = slot_layer_*_ring(seg.slot_id, layer); memcpyAsync commit_rings H2D (layer_count · sizeof(BatchCommitRings)); record batch_commit_h2d_done_ (throw → drain_teardown).
- **`store_preprojected_commit_rings(segments, max_row_end, stream)`** — по слоям: (l % k_max_batch_layers == 0) → upload_commit_rings(l, min(k_max_batch_layers, num_layers − l)); kv = ctx_kv_proj_dev_ + l·stride; rings_dev = commit_rings[l % k_max_batch_layers]; fused_kv_norm_rope_store_dev(kv, k_norm, rings_dev, max_row_end, kv_heads, head_dim, eps, theta, layer_ring_slots_[l], stream, uses_rope(l)).
- **`observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems, stream)`** — ActivityFence; захват и сброс preproj-состояния; пусто/stride ≤ 0 → return; tap_cols = num_taps·hidden; массивы segments/sparse_segments/source_row_offsets/seg_has_tree/seg_tree_paths; is_contiguous = (stride == tap_cols); overflow = false; по slot: валидность (slot_id ∈ [0, slot_count_), accepted > 0, offset + count ≤ size); overflow при segment_count ≥ k_max_batch_draft_slots; offset != total_rows → !contiguous; commit_start = max(0, start_pos − 1); segments[u] = {slot_id, total_rows, accepted, commit_start}; sparse_segments[u] = {slot_id, offset_rows, accepted, commit_start}; tree_path (accepted ≤ k_max_tree_nodes): копирование, non-contig → has_tree_path + !contiguous; total_rows += accepted; max_row_end = max(offset + max(p + 1)); segment_count++. segment_count == 0 || total_rows == 0 → return.
  - **run_graphed_commit_store(segs, rows, include_proj) → bool** — условия (use_cuda_graphs_, batch_params/pinned, num_layers ≤ k_max_batch_layers, ctx_kv_proj, rows ≤ max_rows/k_max_batch_draft_rows) иначе false; upload_commit_rings(0, num_layers); row_bucket = pick_commit_proj_bucket(rows, min(max_rows, k_max_batch_draft_rows)); emit_commit: include_proj → run_commit_proj(taps, bucket); по слоям fused_kv_norm_rope_store_dev(kv, k_norm, &commit_rings[l], bucket, ...); key = {row_bucket, include_proj}; capture_or_replay; fallback → note "dflash2_batch_commit_graph_fallback" + emit_commit; true.
  - Ветка preproj: !overflow && preproj_taps == taps && preproj_rows ≥ max_row_end && max_row_end > 0 && ctx_kv_proj → по сегментам observe_tokens(subspan); slot 0 → length_ = start_pos + row_count; run_graphed_commit_store(sparse, max_row_end, false) → return; иначе store_preprojected_commit_rings; return.
  - can_pack = !overflow && total_rows ≤ k_ctx_chunk_rows && (contiguous || (total ≤ stage_rows && commit_taps_stage)); !can_pack → поslot observe_slot(...) (slot_taps = taps + offset·stride); return.
  - observe_tokens по сегментам (source_row_offsets).
  - !contiguous → упаковка taps в commit_taps_stage: tree-сегменты → построчные cudaMemcpyAsync (src_row = src_row_offsets + tree_path[j]); stride == tap_cols → один memcpy; иначе cudaMemcpy2DAsync; commit_ptr = stage.
  - Соло-путь: segment_count == 1 && slot 0 && total ≤ block_size && total ≤ ring_slots && graphs && graph_ready → (копия в stage если нужно) + set_commit_pos + launch_commit_graph(total); length_; return.
  - Batch-путь: graphs && ctx_kv_proj && commit_taps_stage && total ≤ max_rows && total ≤ k_max_batch_draft_rows → (копия) + run_graphed_commit_store(segments, total, true) ?: run_commit(segments); length_ по slot 0; return.
  - Иначе run_commit(commit_ptr, total, segments) + length_.
- **`propose_slots_begin(source, slots, verify_row_cap, stream) → BatchProposeHandle`** — ActivityFence; pending → sync_download(batch_draft_done_); batch_pending_slots_ = 0; !neural || пусто || num_layers > k_max_batch_layers → {}; !slots_initialized_ → init_slots; valid_indices (slot_id ∈ [0, slot_count_), max_draft_tokens > 0, ≤ k_max_batch_draft_slots); пусто → {}; sort по slot_id; exec_slots = bucket_batch_slots(active, slot_count_); want_tree = supports_tree_mode() && exec_slots ≤ k_max_batch_tree_slots; row_budget = cap > 0 ? min(cap, k_max_batch_draft_rows) : k_max_batch_draft_rows; target_nodes = min(k_max_tree_nodes, row_budget/exec_slots); по запросам: !want_tree → break; target_nodes = min(target_nodes, max_draft_tokens + 1); want_tree → tree_cap = batch_tree_nodes(exec_slots, row_budget, block_size − 1); snapped = canonical_batch_tree_widths(...).floor_width(target_nodes); snapped < 4 || exec·snapped > k_max_batch_draft_rows → want_tree = false; иначе target_nodes = snapped; block_tokens = tree ? min(block_size, target) : batch_block_size(exec, cap, block_size); tree_nodes/tree_tier; sync inflight draft-h2d; host_in: num_slots/block_size/tree_target_nodes; по batch_idx: safe_anchor = sanitize_token_id; observe_tokens({anchor}); anchor_tokens/prefix_lens(token_pos)/temperatures/rng_seeds/rng_counters/has_gumbel (gumbel_coupling && temp > 0); block_ids[0] = anchor, остальные mask; k/v_rings[layer][batch_idx] = slot_layer_*_ring(req.slot_id, layer); batch_request_indices_/batch_max_draft_tokens_ = min({max_draft_tokens, max_tokens_, block_tokens − 1}); padding-слоты (active..exec): mask/0/rings slot 0; embed_on_host → staged embed: host_stage && total_rows ≤ k_max_batch_draft_rows → memcpy anchor/mask-строк + один H2D; иначе построчный H2D anchor (reset staged при смене block_tokens); staged_embed_block_tokens_/slot_count_; sync_active_shortlist; memcpyAsync in H2D; record batch_draft_h2d_done_; run_pass = Ctx::over + run_draft_pass(active_tier_, want_tree, exec_slots, block_tokens, tree_tier); use_cuda_graphs_ → prewarm_topk_attributes + capture_or_replay(batch_draft_graphs_, {exec_slots, block_tokens, active_tier_, want_tree, tree_tier}) (fallback → note "dflash2_batch_graph_fallback" + run_pass); иначе run_pass; memcpyAsync out D2H (BatchDeviceOutputs); record batch_draft_done_; batch_pending_slots_ = active; handle{slot_count, max_draft_tokens = tree ? tree_nodes − 1 : block_tokens − 1, pending = true, has_slot_trees = want_tree, tree_nodes, draft_tokens_dev = out.draft_tokens, slot_trees_dev, draft_stride_tokens = k_max_block_size, request_to_batch_idx.fill(−1), draft_counts.fill(0), has_slot_draft_counts = true, counts/request_map по batch}.
- **`consume_pending_device_draft(handle, stream)`** — !pending → return; batch_pending_slots_ = 0.
- **`propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens, stream)`** — fill counts 0; !pending/batch_pending ≤ 0/stride ≤ 0 → return; sync_download(batch_draft_done_); host_out из pinned; по batch_idx: request_idx; copy_tokens = clamp(draft_counts, 0, min(max_draft_tokens, stride)); копирование tokens/conf в dst_offset = request_idx·stride; out_counts[request_idx] = copy_tokens; batch_pending_slots_ = 0.

## src/models/common/elastic.h (231 строк)

Эластичный MoE-кэш и VMM-плоскости KV. `seppia::model`. Зависит от core/math, cuda/{heap,vmm}, mem/layout, elastic_plan.h, seppia/{engine,weights,types}. Forward: draft::Drafter, kernels::moe::cache::{Stats,Table}, models::{Model,SpillMoe,ElasticCacheState}.

### Структуры
- **`MoeCacheView`** — {vector<gpu::CacheLayer> layers; vector<int> live; vector<MoePlaneSpec> planes; vector<cuda::Heap*> heaps}.
- **`MoeCachePlane`** — {cuda::Heap heap; stride_bytes; chunk_bytes; fetch_scratch_slots; max_slots; layer_index}; `spec()` → MoePlaneSpec{mapped_bytes, stride_bytes, granularity_bytes, fetch_scratch_slots, max_slots, is_fallback, used_bytes, chunks, reserved_bytes, layer_index}.
- **`MoeCache`** — planes/layers/tables/layer_live_slots/layer_max_slots/max_slots/live_slots/floor_slots/runtime_headroom_bytes/spill/partial. Методы: has_planes(); can_become_direct(); bytes_to_full_direct(); is_degraded() (partial || любой layer_live < layer_max || live < max); add_layer(id, experts, slots, fetch, floor, elastic, weights::Expert&, Table&, span<PinnedHost>, Heap&, stream) → size_t; bind_spill(SpillMoe&); bind_dispatch_owner(Model*); direct_experts(); report(span<LayerExpertPlan>); fill(device, stream, bind_dispatch, allow_direct) (шаблон) и fill(device, stream, allow_direct); finalize_floor_slots(); cache_view(); commit_slots(span<int>, stream); lent_bytes(); lend_vram(target, stream, reservoir); restore_vram(target, stream) / restore_vram(stream). Приватное: FillPassResult{counts; ready_for_direct; partial; kept_min; req_min}; fill_prepare; fill_pass(device, stream, remap_only); fill_verify_device; fill_rollback_direct; fill_finalize_counts; mapped_bytes(); sync_slot_summary(); поля dispatch_owner_, desired_live_slots_, initial_vmm_bytes_, lent_bytes_, direct_dispatch_ready_.
- **`MoeCache::fill(device, stream, bind_dispatch, allow_direct)`** (inline template) — fill_prepare иначе return; remap_only = !allow_direct; direct_dispatch_ready_ = false; цикл: fill_pass; ready && !remap_only → try bind_dispatch(true, false) + fill_verify_device + direct_dispatch_ready_ = true; catch admission::Exhausted → remap_only = true + fill_rollback_direct + bind_dispatch(false, true) + fill_verify_device + continue; break; fill_finalize_counts(counts, partial, kept_min, req_min).
- **`KvVmmPlane`** (trivially copyable) — {cuda::Heap* heap; void* base; size_t page_stride_bytes}.
- **`ElasticVmmContext`** (не polymorphic) — {span<KvVmmPlane> kv_planes; VmmReservoir* reservoir; MoeCache* moe_bank; SpillMoe* spill_moe; Model* model; Drafter* drafter; uint32* kv_generation; Stream stream; span<Stream> aux_sync_streams; size_t vram_floor_bytes; optional<size_t> retry_vram_floor_bytes; size_t elastic_headroom_bytes; int init_mapped_pages = 1; max_pages = 1; current_mapped_pages = 0; min_target_pages = 0; bool is_initial_map/is_wddm/release_to_driver/invalidate_before_remap; const char* log_prefix = "vmm"}.
- **`ElasticVmmResult`** (trivially copyable) — {mapped_pages; prev_moe_slots; next_moe_slots; graphs_invalidated; oom_clamped}.

### Объявления
- `elastic_vmm_grow(ctx, target_pages) / elastic_vmm_shrink(ctx, target_pages) → ElasticVmmResult`.
- `elastic_restore_moe_view(view, device, reservoir, stream, spill_moe = null) → ElasticApplyResult`.
- `summarize_elastic_cache_state(bank, spill) → models::ElasticCacheState` (noexcept).
- `summarize_spill_stats(bank, spill, plan) → SpillStats` (noexcept).
- `report_moe_cache_stats(tag, span<Stats* const>, stream)` (noexcept).

## src/models/common/elastic.cpp (1035 строк)

Реализация MoE-кэша и VMM-резайза. `seppia::model`. Зависит от elastic.h, core/{checked,log,os,perf}, cuda/{check,graph,probe}, kernels/moe/cache.h, models/common/{model.h,spill_moe.h}.

### Внутреннее (анонимный неймспейс)
- **`debug_poison_kv_enabled()`** — env SEPPIA_DEBUG_POISON_KV.
- **`snapshot_kv_specs(planes)`** — KvPlaneSpec{mapped_bytes, page_stride_bytes, granularity_bytes, is_fallback (heap null || heap->is_fallback), used_bytes, chunks, reserved_bytes}.
- **`snapshot_moe_specs(bank)`** — spec() каждой плоскости.
- **`PoolReturnGuard`** — RAII: {reservoir; pool; pre_pool_size; release_donated; release_all_pool; active}; release(): reservoir → clear или resize(pre) + deposit(move(pool)); иначе clear.
- **`ElasticDriverRefs`** — {kv_planes; moe_bank; spill_moe; model; drafter; kv_generation; budget (unique_ptr<Ledger::Budget>*); floor_bytes; stream; invalidate_before_remap}.
- **`apply_elastic(input, cache, initial_kv, ordered_heaps, reservoir, driver) → ElasticApplyResult`** — проверка device-совпадения heap; ledger refresh; pool = reservoir->take_all(); PoolReturnGuard; лямбды extents_of/refresh_budget (ledger.refresh(observe_memory) + snapshot)/invalidate_graphs (++kv_generation + model->invalidate_graphs)/snapshot_kv/snapshot_moe (spill ? cache_view : bank ? specs : cache.planes; max_slots = min(spec, layers[idx].max_slots)); ElasticStepper stepper(input); циклы: cmd = stepper.advance(obs): done → release guard (flags из cmd) + trim_pools + take_outcome; fail_oom → release + outcome; reclaim → invalidate (если нужно) + trim + drop_pool_indices (mask) + retry_floor (reset budget с новым ceiling) + reclaim_caches (invalidate + drafter->clear_caches + trim) + refresh obs; settle_wddm → sync_setup + sleep 5ms + refresh; commit_vmm → prepare_remap → invalidate; try transfer_vmm(ordered, targets, pool); catch Exhausted → healthy ? obs.vmm_commit_failed = true + failed_resource/shortfall : throw logic_error; snapshot specs + extents + budget.

### Методы MoeCache
- **`add_layer(id, experts, slots, fetch, floor, elastic, ex, table, pinned, storage, stream) → size_t`** — metadata = cache::bytes(experts, slots, fetch); count = slots + fetch (checked); is_exl3 = w13/w2 формат exl3; exl3_shared_w13_suh; pointers[6] = {w13, (shared ? null : w13_scale), w13_svh, w2, w2_scale, w2_svh} (exl3) или {w13, w13_scale, w13_factor, w2, w2_scale, w2_factor}; stride[i]: не-exl3 i ∈ {2, 5} → sizeof(float); иначе поиск в pinned по device_ptr (bytes % experts == 0) → bytes/experts (иначе return 0); granularity = elastic ? vmm_granularity_bytes() : 0; can_lend(step) = granularity && count·step ≥ granularity; live = any_of(can_lend) ? floor : slots; table = cache::bind(storage.alloc(metadata, 256), experts, slots, fetch, live); по плоскостям: total = count·stride; can_lend → MoeCachePlane{layer_index = layers.size(), max_slots = slots, fetch_scratch_slots = fetch, stride, chunk = granularity}; heap.reserve(total); heap.grow((fetch + live)·stride, granularity); dst = heap.base(); иначе storage.alloc(total, 256); table.planes[plane_count++] = {src, dst, stride}; pointers[i] = dst; cache::seed(table, stream); ex.w13/w13_scale/w2/w2_scale (+ svh или factor); planes/layers/tables/layer_live_slots/layer_max_slots push; initial_vmm_bytes_ = mapped_bytes(); sync_slot_summary(); return backed.
- **`mapped_bytes()`** — Σ heap.mapped_bytes().
- **`sync_slot_summary()`** — live_slots = min(layer_live_slots); max_slots = max(layer_max_slots); floor_slots = min по layers; partial = любой live < max.
- **`bind_spill(owner)`** — duplicate → logic_error; spill = &owner.
- **`can_become_direct()`** — нет spill, planes/layers не пусты, tables == layers; по слоям: table != null && fetch_scratch_slots == 0 && max_slots ≥ experts.
- **`bytes_to_full_direct()`** — !can → max; иначе moe_bytes_to_full_direct(snapshot).
- **`direct_experts()`** — spill → 0; Σ experts.backed && !active.
- **`report(placement)`** — по слоям: найти LayerExpertPlan (иначе logic_error); primary_vram_slots = live; fetch_scratch_slots.
- **`fill_prepare(device, stream)`** — DeviceGuard; spill → spill->fill(stream), false; иначе planes && layers не пусты.
- **`fill_verify_device(device, stream)`** — DeviceGuard; sync_setup; ledger.refresh + verify.
- **`fill_pass(device, stream, remap_only) → FillPassResult`** — verify; base = snapshot; observe-лямбда; grow_to(counts): plane.heap.grow(moe_plane_target_bytes) если больше; shrink_to: sync_setup; target = max(base.mapped, moe_plane_target_bytes); shrink если больше; !равно → logic_error "failed to restore the protected cache"; seed(counts): cache::resize + cache::seed при live != counts; fill_res = fill_cache(device, layers, base, observe, grow_to, shrink_to); seed(committed); remap_only → min_occupied_slots = committed, has_remapped = true; verify; direct = все live == experts && !fetch; direct && !remap_only → has_remapped = false, min_occupied = experts; FillPassResult{counts, ready_for_direct = direct, partial, kept_min = min(committed), req_min = min(requested)}.
- **`fill_rollback_direct(device, stream)`** — sync_setup; floor_counts = layers.floor_slots; resize+seed при отличии; sync; base = snapshot; shrink к moe_plane_target_bytes(base, floor) (иначе logic_error); min_occupied_slots = floor, has_remapped = true; note_engine("expert_dispatch_pressure", "recalculated expert storage for the prepared graphs").
- **`fill_finalize_counts(counts, partial_fill, kept_min, req_min)`** — partial → note_engine("expert_fill_pressure", "retained partial expert cache (kept/req slots)"); finalize_startup_fill_max_slots(layers, counts); plane.max_slots = counts; layer_live/max_slots = counts; initial_vmm_bytes_; lent_bytes_ = 0; sync_slot_summary; live > floor → log "moe-cache live/max slots × layers (filled)".
- **`fill(device, stream, allow_direct)`** — template-версия с bind_expert_dispatch(dispatch_owner_).
- **`finalize_floor_slots()`** — spill → spill->finalize_floor_slots(); иначе committed = live_slots floors; finalize_startup_fill_max_slots; plane.max_slots; layer_live/max = committed; initial_vmm_bytes_; lent = 0; sync.
- **`cache_view()`** — MoeCacheView{layers, planes = snapshot, live = table->live_slots, heaps}.
- **`commit_slots(counts, stream)`** — resize layer_max_slots при необходимости; по таблицам: live != counts → cache::resize (+ seed при росте); min_occupied_slots = counts; has_remapped = !allow_direct_expert_dispatch(direct_dispatch_ready_, live == experts && !fetch); any_shrunk → bind_expert_dispatch(false, false); any_grew → all_direct ? try bind(true, false) catch Exhausted → direct_ready = false + has_remapped + bind(false, true) + note "expert_dispatch_pressure"; lent_bytes_ = max(0, initial − mapped); sync_slot_summary.
- **`lend_vram(target_lent, stream, reservoir) → size_t`** — spill → spill->set_kv_lend_bytes; !planes/layers → 0; sync_setup; target ≤ cur → cur; desired_live_slots_ ?: view.live; plan = plan_moe_borrow_counts(layers, live, planes, delta); freed == 0 || counts == live → cur; targets = VmmTarget::for_plane(bytes ≤ mapped иначе logic_error); transfer_vmm(heaps, targets, donated); donated.clear(); reservoir->clear(); commit_slots(plan.counts); ledger.refresh; return lent_bytes_.
- **`restore_vram(target_lent, stream)`** — spill → set_kv_lend_bytes при превышении; !planes || desired не совпадает по размеру → return; target ≥ lent → return; sync_setup; view; target_counts = plan_moe_restore_counts(layers, live, desired, planes, initial_vmm, target); live == target → desired == live ? clear : return; max_slots = min; apply_elastic(shrink) с driver{moe_bank, stream}; applied && counts → commit_slots; live == desired → clear; иначе != target → note "expert_restore_pressure".

### Свободные функции
- **`resize_kv(ctx, target_pages, shrink) → ElasticVmmResult`** (внутренняя) — bank/spill; cur = max(0, current_mapped_pages); prior = bank.live_slots; cache = !is_initial_map ? (spill ? spill->cache_view : bank->cache_view) : пустой; heaps = kv_planes (page_stride != 0) + cache.heaps; device из heap или cudaGetDevice; DeviceGuard; ledger; floor_bytes = ctx.vram_floor_bytes; !is_initial_map → min с ledger floor и retry_floor (shrink); Budget{resource, floor}; kv = snapshot_kv_specs; sync_setup(stream + aux); spill->fence_lending; elastic_headroom = (!initial && cache.layers) ? (ctx.headroom ?: (!shrink && bank ? bank->runtime_headroom_bytes : 0)) : 0; ElasticStepInput{...}; ElasticDriverRefs{...}; applied = apply_elastic(...); graphs_invalidated |= (caches_reclaimed && !invalidate_before_remap && (model || kv_generation)); oom_clamped; plan.is_noop && !applied → return; !applied: is_initial_map → throw Exhausted("initial VMM backing"); !shrink → oom_clamped = true + note "kv_grow_oom_clamped"; return; commit_moe_counts-лямбда (spill/bank commit_slots + лог "kv-grow/shrink cur -> pages, moe-cache a -> b/c slots"); fill_byte = poison ? 0xFF : 0x00; try: по kv-плоскостям: fallback && target > before → grow; base && target > before → cudaMemsetAsync(base + before, fill, target − before); result.mapped_pages = clamped_target_pages; commit_moe_counts; catch → drain_teardown + shrink обратно (try/catch) + throw; shrink && cache.layers && clamped ≤ max(1, init_mapped_pages) → still_degraded → note "expert_restore_pressure".
- **`elastic_vmm_grow(ctx, target_pages)` / `elastic_vmm_shrink(...)`** — resize_kv(false/true).
- **`elastic_restore_moe_view(view, device, reservoir, stream, spill_moe)`** — apply_elastic(shrink) с driver{spill_moe, stream}.
- **`summarize_elastic_cache_state(bank, spill)`** — spill → spill_lent_bytes + layer_residency (live/max/total per layer, try/catch); иначе direct_experts + (planes) live/max/partial + layer_residency из tables/layers.
- **`summarize_spill_stats(bank, spill, plan)`** — off_gpu_bytes = Σ (total − live)·stride по плоскостям; MoeCacheSnapshot{has_planes, is_degraded, table_count, live/max_slots, direct_experts, off_gpu_expert_bytes}; spill->stats(); summarize_spill_stats_plan(snap, spill_stats?, plan).
- **`report_moe_cache_stats(tag, stat_ptrs, stream)`** — stream null/empty → return; по stat_ptrs: cudaMemcpyAsync D2H + drain_teardown (ошибка → return); sum.hits/misses; loads == 0 → return; log "tag: moe-cache hit rate X% (hits, misses, layers)".

## src/models/common/elastic_plan.h (344 строки)

Планировщик эластичного MoE-кэша и VMM-шагов. `seppia::model`. Зависит от core/checked, mem/{admission,layout,solver,vmm_layout}, seppia/engine.

### Структуры (trivially copyable, static_assert)
- **`MoePlaneSpec`** — {mapped_bytes; stride_bytes; granularity_bytes; fetch_scratch_slots; max_slots; is_fallback; used_bytes; chunks span; reserved_bytes = max; layer_index}.
- **`KvPlaneSpec`** — {mapped_bytes; page_stride_bytes; granularity_bytes; is_fallback; used_bytes; chunks; reserved_bytes = max}.
- **`ElasticStepInput`** — {current_mapped_pages; init_mapped_pages = 1; max_pages = 1; target_pages; min_target_pages; shrink; is_initial_map; is_wddm; release_to_driver; invalidate_before_remap; device; retry_vram_floor_bytes; elastic_headroom_bytes; gpu::Snapshot budget; span<VmmExtent> reservoir; span<gpu::CacheLayer> layers; span<int> live}.
- **`ElasticStepPlan`** — {clamped_target_pages; is_noop = true; kv_delta_bytes; cold_bytes; vector<int> counts; vector<VmmTarget> targets; gpu::Fit fit}.
- **`ElasticApplyResult`** — {plan; applied; graphs_invalidated; oom_clamped; wddm_settled; caches_reclaimed; shortfall_bytes}.
- **`enum ElasticCmdKind : uint8`** — done = 0; reclaim; settle_wddm; commit_vmm; fail_oom.
- **`ElasticCmd`** — {kind; trim_pools; reclaim_caches; invalidate_before_remap; retry_floor_bytes; drop_pool_indices; prepare_remap; targets; release_donated; release_all_pool}.
- **`ElasticObservation`** — {budget; pool; kv_planes; moe_planes; vmm_commit_failed; failed_resource; failed_shortfall_bytes}.

### ElasticStepper (class)
- ctor(ElasticStepInput); advance(obs) → ElasticCmd; outcome(); take_outcome().
- Приватно: **`Phase`** — initial; after_partial_restore_reclaim; after_reclaim_or_settle; primary_vmm_committed; kv_only_shrink_committed; bisect_moe_restore; finished. Методы: is_partial_full_restore(kv_planes); finish_done(release_donated); evaluate_plan(obs); start_bisect_moe_restore(mapped_pages_now, obs); step_bisect_moe_restore(obs). Поля: input_, outcome_, phase_, tried_drop_unborrowed_/tried_before_remap_/tried_soft_reclaim_/tried_cache_reclaim_/tried_wddm_settle_/remap_prepared_/pools_trimmed_, bisect_mapped_pages_/lo_/hi_/pending_mid_, bisect_committed_counts_/pending_counts_.

### Планирование fill
- **`ElasticFillCeilings`** — {floor_bytes; cap_bytes optional}.
- **`StartupElasticFillInput`** — {use_cuda_graphs; can_become_direct; num_layers; has_drafter; PoolConfig pool; expected_warm_graph_count; graph_pool_bytes; spent_graph_bytes; extra_resident_verify_pairs; bytes_to_full_direct; steady_primary_floor_bytes; cur_free_bytes; cur_owned_bytes; budget_cap_bytes}.
- **`StartupElasticFillPlan`** — {should_fill; allow_direct; expects_dual_dispatch; planned_graph_bytes; second_graph_est_bytes; fill_headroom_bytes; cap_headroom_bytes; fill_ceilings}.
- **`CacheFillResult`** — {requested_counts; committed_counts; requested_extra_slots; committed_extra_slots; partial; attempts}.
- **`MoeBorrowPlan`** — {counts; freed_bytes}.
- **`compute_elastic_fill_ceilings(vram_floor, budget_cap, cur_free, cur_owned, headroom) → ElasticFillCeilings`** (noexcept).
- **`plan_startup_elastic_fill(in) → StartupElasticFillPlan`** (noexcept).
- **`finalize_startup_fill_max_slots(layers, committed_counts)`**.
- **`kv_plane_target_bytes(plane, pages) → size_t`** / **`moe_plane_target_bytes(plane, slots) → size_t`**.
- **`allow_direct_expert_dispatch(direct_graphs_prepared, all_slots_direct) → bool`** (constexpr: конъюнкция).
- **`moe_bytes_to_full_direct(planes) → size_t`**.
- **`fit_cache_prefix(snapshot, device, layers, planes) → vector<int>`**.
- **`plan_moe_borrow_counts(layers, live, planes, need_bytes) → MoeBorrowPlan`**.
- **`plan_moe_restore_counts(layers, live, desired, planes, initial_vmm_bytes, target_lent_bytes) → vector<int>`**.

### fill_cache (template)
**`fill_cache<ObserveFn, ApplyFn, RollbackFn>(device, layers, base_planes, observe_snapshot, apply_prefix, rollback_to_prefix) → CacheFillResult`** — k_max_backoff_probes = 8; CacheSchedule(layers); extra_of(counts) = Σ max(0, counts − floor); requested = fit_cache_prefix(observe); extra == 0 → результат; попытка apply_prefix(requested); catch Exhausted → rollback(prefix(0)); бинарный поиск lo = 0, hi = extra − 1: свежий refresh (observe → fit; refreshed ∈ (0, hi] → попытка apply; успех → lo = hi = refreshed; неудача → hi = refreshed − 1); цикл while lo < hi && probes < 8: mid = lo + (hi − lo + 1)/2; apply(prefix(mid)): успех → lo = mid; Exhausted → rollback(lo), hi = mid − 1; committed = prefix(lo); partial = lo < extra.

### Прочее
- **`plan_elastic_step(in, kv_planes, moe_planes) → ElasticStepPlan`**.
- **`plan_largest_fitting_grow(base, min_pages, max_pages, kv, moe) → optional<ElasticStepPlan>`**.
- **`MoeCacheSnapshot`** (trivially copyable) — {has_planes; is_degraded; table_count; live_slots; max_slots; direct_experts; off_gpu_expert_bytes}.
- **`summarize_spill_stats_plan(bank, spill_moe_stats, plan) → SpillStats`** (noexcept).

## src/models/common/elastic_plan.cpp (901 строка)

Реализация elastic_plan.h. `seppia::model`. Зависит от elastic_plan.h, core/checked, mem/admission, seppia/vram.

### Внутреннее
- **`mapped_target_bytes<Plane>(plane, count, stride)`** — stride == 0 → mapped_bytes; bytes = max(count·stride, used); target = round_up(bytes, fallback ? 1 : granularity); target > reserved → length_error; target ≥ mapped || chunks пусто → target; иначе вычёт хвостовых чанков (reverse): retained −= chunk пока chunk > retained − target.
- **`build_kv_only_shrink_targets(target_pages, kv, moe)`** — KV: kv_plane_target_bytes; MoE: без изменений (mapped_bytes).
- **`collect_unborrowed_pool_indices(pool_count, targets)`** — borrowed-маска из target.borrowed; индексы не-borrowed → drop.

### Функции
- **`compute_elastic_fill_ceilings(vram_floor, budget_cap, cur_free, cur_owned, headroom)`** — desired_floor = sat_add(floor, headroom); out.floor = cur_free > floor ? min(cur_free, desired) : floor; budget_cap > 0 → desired_cap = sat_sub(cap, headroom); out.cap = cur_owned < cap ? max(cur_owned, desired_cap) : cap.
- **`plan_startup_elastic_fill(in)`** — second_graph_est = (graphs && can_direct) ? estimate_second_graph_set_bytes(...) : 0; graphs && can_direct → dual_planned = prepare_graph_bytes(..., dual = true); dual_fill_headroom = compute_elastic_fill_headroom_bytes(dual, spent, true, true, second_est); dual_cap_headroom = sat_add(headroom, k_min_safety/2); dual_ceilings = compute_elastic_fill_ceilings(steady_floor, cap, free, owned, dual_headroom); cap при headroom-разнице; direct_fill_avail = sat_sub(free, floor) (− cap-avail); allow_direct = bytes_to_full_direct ≤ avail; иначе allow_direct = true; expects_dual_dispatch = graphs && can_direct && allow_direct; planned_graph_bytes = prepare_graph_bytes(..., expects_dual); fill_headroom = compute_elastic_fill_headroom_bytes(planned, spent, graphs, true, second_reserve если dual); cap_headroom = dual ? sat_add(fill, safety/2) : fill; should_fill = !cap || owned < cap; fill_ceilings = compute(...); cap-коррекция при разнице headroom.
- **`finalize_startup_fill_max_slots(layers, committed)`** — размеры равны иначе invalid_argument; committed ∈ [floor, max] иначе invalid_argument; layers[i].max_slots = committed.
- **`kv_plane_target_bytes(plane, pages)`** — pages < 0 → invalid_argument; mapped_target_bytes(pages, page_stride).
- **`moe_plane_target_bytes(plane, slots)`** — fallback → mapped; отрицательные → invalid_argument; capped = min(slots, max_slots при max > 0); count = capped + fetch_scratch; mapped_target_bytes(count, stride).
- **`moe_bytes_to_full_direct(planes)`** — Σ sat_add(0, target(max_slots) − mapped) при target > mapped.
- **`fit_cache_prefix(snapshot, device, layers, planes)`** — CacheSchedule; Interval[0, extra_slots]; largest_fitting(n): counts = prefix(n); cost = {Phase::fill, 1, device}; по плоскостям: CHECK (idx < layers, max_slots равен, floor-backeered) иначе logic_error; target = moe_plane_target_bytes(counts[idx]); target > mapped → cost += delta; plan_memory; exhausted → false; иначе CHECK true; !best → throw Exhausted("expert cache floor"); return prefix(best).
- **`plan_moe_borrow_counts(layers, live, planes, need_bytes)`** — need == 0 / пусто → live; размеры равны иначе logic_error; live ∈ [floor, max] иначе logic_error; live_prefix = Σ(live − floor); == 0 → live; freed_for_counts(counts) = Σ (mapped − target) по не-fallback; largest_fitting(prefix): freed ≥ need; chosen; counts = prefix(chosen); freed_bytes.
- **`plan_moe_restore_counts(layers, live, desired, planes, initial_vmm_bytes, target_lent)`** — размеры равны иначе logic_error; capped[i].max_slots = min(max, desired) (≥ floor); out = min(live, capped.max); target_lent == 0 → out = capped.max; max_bytes = sat_sub(initial, target); mapped_for(counts) = Σ target; largest_fitting(prefix): mapped ≤ max_bytes; target = prefix(best); out = max(out, target).
- **`plan_elastic_step(in, kv_planes, moe_planes) → ElasticStepPlan`** — cur = max(0, current); floor = min(cur, max(1, init)); pages = shrink ? clamp(target, floor, cur) : clamp(target, cur, max(cur, max_pages)); CHECK размеры layers/live; live_prefix; degraded; pages == cur && !degraded → noop; kv_targets по плоскостям (kv_delta_bytes = |target − prior| по не-fallback); unit/monotoneinspect по reservoir-чанкам (device == in.device), granularity + хвосты чанков KV (shrink) и MoE (до floor-base; !backed floor → logic_error; invalid tail → logic_error); CacheSchedule; Interval[live_prefix (shrink || pages == cur) : 0, extra_slots, monotone]; price(prefix, allow_zero_cold_below_floor, active_budget, enforce_balance): counts = prefix; targets = for_plane по KV + MoE (donated-чанки в pool); acquire по не-fallback с ростом: take_compatible(pool, device, delta, granularity, callback → borrowed + donated-учёт); cold_bytes; unborrowed_donated → return_bytes = min(unborrowed, owned) при resolved-лимите; phase = shrink ? restore : grow; plan_memory (2 фазы при cold + return, иначе 1); overflow → overflow_error; enforce_balance → projection check (physical/ownership shortfall → exhausted); exhausted && allow_zero_cold && cold == 0 → fits; иначе false/throw. Выбор: elastic_headroom > 0 && layers → headroom_budget (floor += headroom, cap −= headroom) + largest_fitting(balance); иначе largest_fitting(budget); иначе largest_fitting(allow_zero_cold = true) → used_zero_cold; price(best); is_noop = pages == cur && (!best || counts == live).
- **`plan_largest_fitting_grow(base, min, max, kv, moe)`** — min > max → nullopt; бинарный поиск mid: probe = base с target = mid; fit && !noop → best = cand, lo = mid + 1; иначе hi = mid − 1.
- **`ElasticStepper`**:
  - ctor — move input.
  - **`is_partial_full_restore(kv)`** — !shrink/layers/fit → false; kv не пусто && clamped > max(1, init) → false; любой planned < max_slots → true.
  - **`finish_done(release_donated)`** — phase = finished; cmd done; release_all_pool = release_donated && (release_to_driver || (shrink && clamped ≤ max(1, init))); trim_pools = release_all_pool && !pools_trimmed_.
  - **`start_bisect_moe_restore(mapped_pages_now, obs)`** — пусто → finish_done(true); live_prefix = Σ(live − floor); bisect lo = live_prefix, hi = extra_slots; committed = live; phase = bisect; step_bisect.
  - **`step_bisect_moe_restore(obs)`** — while hi > lo: mid = lo + (hi − lo + 1)/2; capped layers max = prefix(mid); retry_in = input с current/target = bisect_mapped, budget/reservoir из obs; capped moe max_slots; plan = plan_elastic_step; !fit/noop → hi = mid − 1; иначе pending_mid/pending_counts; cmd commit_vmm(targets); return; иначе counts = committed; finish_done(true).
  - **`evaluate_plan(obs)`** — !fit && pool не пусто && !tried_drop_unborrowed → reclaim(drop unborrowed); is_noop_shrink = !fit && shrink && clamped == cur; !initial_map && !fit && !noop_shrink: invalidate_before_remap && !prepared → reclaim(invalidate); !shrink && !tried_soft_reclaim → reclaim(trim + drop all + retry_floor); !shrink && !tried_cache_reclaim → reclaim(reclaim_caches); wddm && !tried_wddm_settle → settle_wddm; !shrink && !fit: min_pages = clamp(min_target ?: clamped); min > cur && min < clamped → plan_largest_fitting_grow(min, clamped − 1) → oom_clamped; !fit: initial_map → fail_oom(shortfall); shrink → clamped < cur ? kv_only commit (prepare_remap при необходимости, phase kv_only) : start_bisect; иначе oom_clamped + fail_oom; fit → prep = invalidate && !prepared; commit_vmm(targets), phase primary_vmm_committed.
  - **`advance(obs)`** — refresh_and_plan = input.budget/reservoir = obs + plan_elastic_step; фазы: initial → plan; noop → finish_done(full_shrink_release); partial_full_restore → reclaim(trim + drop unborrowed + retry_floor, phase after_partial_restore_reclaim); иначе evaluate_plan; after_partial_restore_reclaim/after_reclaim_or_settle → plan; noop → finish; evaluate; primary_vmm_committed → !failed → applied + graphs_invalidated + finish_done(shrink || release); failed → shortfall + fit exhausted; shrink → clamped < cur ? kv_only : bisect; иначе oom_clamped (!initial) + fail_oom; kv_only_shrink_committed → failed → fail_oom; иначе applied + start_bisect(clamped); bisect_moe_restore → !failed → counts = pending + applied + finish(true); failed → hi = pending_mid − 1 + step_bisect; finished → done.
- **`summarize_spill_stats_plan(bank, spill_stats, plan)`** — elastic = Σ is_elastic; planned_spilled = Σ (!elastic && peer_vram == 0 && (ram || nvme > 0)); spill_stats → copy + elastic_layers; иначе: is_active = has_spilled || degraded; mode = gpu; spilled_layers = degraded ? max(planned, table_count) : (has_spilled ? (planned ?: table_count) : 0); planes/tables → min/max/direct; active → off_gpu = bank.off_gpu ?: plan.expert_disjoint_host_bytes.

## src/models/common/expert_tier.cpp (1048 строк)

Многоярусный кэш experts (VRAM/RAM-pinned/NVMe/peer-GPU) с асинхронным swap. `seppia::models`. Зависит от expert_tier.h, core/{check,checked,math,perf}, cuda/{check,vmm}, expert_tier_host.h.

### Внутреннее (анонимный неймспейс)
- Константы: **`k_nvme_align_fallback_bytes = 4096`**; **`k_nvme_coalesce_gap_bytes = 64 KiB`**; **`k_nvme_coalesce_max_bytes = 4 MiB`**.
- **`NvmeSeg`** — {file; file_off; len; dst_ptr; slab_off}.
- **`CoalescedRead`** — {file; aligned_off; aligned_len; slab_base; seg_begin; seg_end}.
- **`coalesce_and_read_segments(segs, slab_cap, alloc_slab, on_chunk)`** — сортировка по (file, file_off); max_align = max(direct_align, 4096); runs: объединение соседних сегментов одного файла с зазором ≤ 64 KiB и длиной ≤ min(4 MiB, slab_cap); выравнивание run_off/run_end по f_align; раскладка slab_base по chunk_cursor с max_align (при slab_cap > 0 — ограничение ёмкости); slab_off каждого сегмента; alloc_slab(chunk_cursor, max_align); read_direct_batch по файлам (DirectReadOp{aligned_off, slab + slab_base, len}); on_chunk(slab_base, span сегментов).

### Методы ExpertTier
- **`~ExpertTier()`** — release().
- **`init(primary_device_id, layers, ram_budget_bytes, model_hash, compute_stream, on_clear_graphs)`** — release(); флаги; DeviceGuard; copy_stream_/compute_done_ev_/copy_done_ev_; CHECK experts > 0, plane_count ∈ [0, k_max_planes]; policy_.reset(experts_per_layer, model_hash); по слоям: LayerRuntime из desc; has_nvme/non_p2p_peer → supports_in_graph_fill_ = false (+ note_engine "peer_non_p2p_bounce" один раз); total_primary_slots = fetch + max_lru; host-массивы (expert_to_slot/slot_to_expert/stamp = −1/0); has_cache_table = 0 < total < experts → table_buf = DeviceBuffer(cache::bytes) + cache::bind; по плоскостям: PlaneRuntime из desc; peer_vram_slots > 0 && peer_device ≥ 0 && stride > 0 → (supports_p2p → cudaDeviceEnablePeerAccess (AlreadyEnabled ок; ошибка → p2p off + in_graph_fill off); peer_buf = DeviceBuffer(peer_slots·stride); host_src → copy_from_host_async + sync_setup); ram_slots > 0 && stride > 0 && !host_src → payload = stride·ram_slots; charge = align_up(payload, page); ram_used > бюджет → Exhausted(pin, "pin budget exceeded"); try_pin (fail → Exhausted "pin failed"); sources_ready = false; total_primary_slots > 0 && stride > 0 → vmm_supported ? (min_live = fetch > 0 ? 0 : 1; floor = stride·(fetch + min_live); heap.reserve(pool); vmm_chunk_bytes = grow_vmm_plane(heap, pool, floor, true, 2·gran)) : fallback_buf = DeviceBuffer(pool); swap_stage_bytes = max(stride); has_nvme → max_nvme_plane_stride; has_cache_table && stride > 0 → uva_src = peer_buf (p2p && peer_slots ≥ experts) : ram_pinned.device_ptr : external_host_src; table.planes[plane_count++] = {uva_src, gpu_dst_base, stride}; seed (plane_count = 0 если !sources_ready); swap_stage_dev_ = DeviceBuffer(max); nvme_stage_bytes = nvme_stage_slab_bytes(max_stride, page) → try_pin (fail → Exhausted "NVMe stage pin failed"); !supports_in_graph_fill_ → note_engine "decode_graph_off_offload_tier"; sync_setup(compute + copy).
- **`live_slots/max_lru_slots/fetch_scratch_slots(layer_index)`** — из layers_ (0 при выходе).
- **`table(layer_index)`** (const/non-const) — CHECK диапазон; layers_[i].table.
- **`ensure_nvme_staging(min_bytes)`** — need = round_up(min, align); достаточно pinned/fallback → return; reset pinned; try_pin(need) → pinned (fallback clear) : fallback.resize + note_engine "nvme_stage_pageable".
- **`nvme_stage_buffer(min_bytes)`** — ensure; CHECK размер; data().
- **`stage_nvme_expert(pr, expert_id)`** — CHECK nvme_file/stride; in-flight → sync_stage(copy_done_ev_); align = max(file->direct_align, 4096); raw_off = nvme_offset + expert_id·stride; aligned_off/lead/aligned_len = round_up(lead + stride, align); stage = nvme_stage_buffer(aligned_len); DirectReadOp{aligned_off, stage, aligned_len} → read_direct_batch; return stage + lead.
- **`select_promote_source(lr, pr, expert_id) → PlaneSourceKind`** — невалидно/stride 0 → none; peer_buf && peer_device ≥ 0 && expert < peer_vram_slots → peer_vram; external_host_src → external_host; nvme_file → nvme_file; ram_pinned && end ≤ bytes → ram_pinned; иначе none.
- **`fetch_nvme_expert_to_slot(layer, plane, expert_id, phys_slot, compute_stream)`** — CHECK всё; staged = stage_nvme_expert; DeviceGuard; compute_done record/wait(copy); dst = gpu_dst_base + phys_slot·stride; DmaCopy → dma_batch_.copy_async(copy_stream); copy_done record; nvme_stage_in_flight_ = true; copy_done.wait(compute).
- **`plane_gpu_base(layer, plane)`** — nullptr при невалиде; gpu_dst_base().
- **`seed_ram_from_nvme(layer, ram_experts)`** — ram_slots ≤ 0/ пусто → return; in-flight → sync_stage; take = min(ram_slots, size); по слотам: ram_expert_to_slot[eid] = slot; по плоскостям (stride && nvme_file && ram_pinned): dst = ram_base + slot·stride; nvme_file_hi → два сегмента по half; иначе один; coalesce_and_read_segments(slab_cap, alloc = nvme_stage_buffer, on_chunk = memcpy в dst).
- **`fetch_nvme_experts_batch(layer, items, compute_stream)`** — пусто → return; по item: CHECK диапазоны; ram_slot = ram_expert_to_slot[eid]; по плоскостям: ram_pinned покрывает → direct_copies (H2D из pinned); external_host_src → direct_copies; иначе nvme_segs (hi → 2 сегмента); пусто → return; DeviceGuard; wait_compute_once-лямбда (record compute_done → wait copy); nvme: slab_cap; sent_direct; chunk_copies; coalesce_and_read_segments(alloc с sync_stage если in-flight; on_chunk: direct-копии один раз + сегменты → copy_async + record copy_done + in-flight); иначе direct-копии одним batch; copy_done.wait(compute).
- **`resolve_and_fetch_nvme(layer, expert_ids, out_slots, compute_stream)`** — CHECK размеры; пусто → return; avail = fetch + live_lru; CHECK > 0; step_stamp = ++host_lru_clock; по id: slot = host_expert_to_slot[eid]; hit (< avail) → stamp + out_slots; иначе victim-поиск (первый пустой или минимальный stamp, пропуская текущий step); CHECK victim; eviction: старый expert → −1; slot_to_expert/expert_to_slot/stamp; out_slots; misses; misses → fetch_nvme_experts_batch.
- **`seed_lru_experts(layer, preferred_experts, compute_stream)`** — avail ≤ 0/ пусто → return; take = min(avail, size); unique_ids (фильтр диапазона, дедуп, до take); dummy_slots = −1; resolve_and_fetch_nvme.
- **`fetch_peer_expert_to_slot(layer, plane, expert_id, phys_slot, compute_stream)`** — CHECK всё (peer_buf/peer_device/stride; expert < peer_vram_slots); DeviceGuard; compute_done record/wait(copy); dst = gpu_dst_base + phys_slot·stride; src = peer_buf + expert·stride; cudaMemcpyPeerAsync(dst, primary, src, peer_device, stride, copy_stream); copy_done record/wait(compute).
- **`begin_async_swap(job, compute_stream) → bool`** — валидация layer/plane/promote/dst_slot → false; DeviceGuard; !policy_.try_begin_swap() → false; try { compute_done record/wait(copy); active_swap_ = job } catch → unwind + throw; true.
- **`step_async_swap(compute_stream) → SwapState`** — st = policy_.swap_state(); idle/нет job → idle; try: usage_in_flight → advance(demote_copy); demote_copy → advance(promote_copy); CHECK stride ≤ swap_stage; src_kind = select_promote_source(promote); CHECK != none; external_host → DmaCopy(stage, src + off); nvme_file → stage_nvme_expert + copy + in-flight; ram_pinned → copy; peer_vram → cudaMemcpyPeerAsync(stage, primary, peer_src, peer_device); copy_done record; promote_copy → advance(finalize); finalize → CHECK dst pool; compute_done record/wait(copy); commit_copy(dst_slot, stage) → copy_async; copy_done record/wait(compute); active_swap_.reset(); policy_.unwind_swap(); idle; catch → unwind + throw; return policy state.
- **`unwind_active_swap(compute_stream)`** — drain_streams_noexcept; active_swap_.reset(); policy_.unwind_swap().
- **`sync_layer_live_slots(lr, next_live, compute_stream)`** — равно → return; table backed && planes > 0 → cache::resize; новые слоты [new_avail, size) → очистка host-массивов; live_lru_slots = next_live.
- **`release_vmm_chunks(max_detach_bytes, compute_stream) → LentVmmBatch`** — 0/ пусто → batch; !policy_.begin_vmm_reclaim() → batch; ReclaimScope (end_vmm_reclaim в деструкторе); DeviceGuard; sync_setup(compute + copy); in-flight = false; active_swap_.reset(); on_clear_graphs_; по слоям (remaining > 0): live ≤ 0 → skip; по плоскостям (не fallback, mapped > 0, stride > 0): floor = align_up(fetch·stride, gran) (или gran); mapped ≤ floor → skip; can_detach = min(remaining, mapped − floor); aligned = (can/gran)·gran; 0 → skip; avail_for_lru = max(0, after − fs); plane_live = min(live, avail/stride); min_remaining_live = min; keep_floors push; пусто → skip; min_allowed_live = fetch > 0 ? 0 : 1; target_live = max(min_allowed, min_remaining); sync_layer_live_slots; sync_setup; по keep_floors (remaining > 0): keep = max(floor, (fetch + live)·stride); chunks = detach_tail_chunks(keep, remaining); got = Σ bytes; remaining −= got; total_bytes += got; entries push {li, p, chunks}.
- **`reclaim_vmm_chunks(batch, compute_stream)`** — пусто → return; DeviceGuard; sync_setup(compute + copy); in-flight = false; по entries (валидация индексов): attach_tail_chunks(move(chunks)); touched; по touched-слоям: cap_live = min(max_lru, по плоскостям (mapped − fs)/stride); != live → sync_layer_live_slots + any_resized; any_resized → on_clear_graphs_ + sync_setup; batch clear.
- **`set_cache_slots(target_live_slots, compute_stream) → bool`** — DeviceGuard; sync_setup(compute + copy); in-flight = false; active_swap_.reset(); policy_.unwind_swap(); по слоям (max_lru > 0): min_live = fetch > 0 ? 0 : 1; clamped = clamp(target, min_live, max_lru); равно → skip; shrink → sync_layer_live_slots + sync + по плоскостям heap.shrink((fetch + clamped)·stride); grow → по плоскостям heap.grow(need, chunk = vmm_chunk_bytes ?: granularity) + sync_layer_live_slots + sync; changed = true; changed → on_clear_graphs_; return changed.
- **`drain_streams_noexcept(compute_stream)`** — NothrowDeviceGuard; drain_teardown(compute + copy); in-flight = false.
- **`release()`** — drain; active_swap_.reset(); policy_.unwind_swap(); NothrowDeviceGuard; по слоям/плоскостям: peer_buf → NothrowDeviceGuard(peer) + reset; fallback_buf.reset; vmm_heap.release; ram_pinned.reset; table_buf.reset; layers_.clear; swap_stage_dev_/nvme_stage_pinned_/nvme_stage_fallback_/copy_done_ev_/compute_done_ev_/copy_stream_.reset; on_clear_graphs_ = null.

## src/models/common/expert_tier.h (196 строк)

Интерфейс ExpertTier. `seppia::models`. Зависит от cuda/{dma,heap,buffer,stream}, core/os, kernels/moe/cache.h, expert_tier_plan.h, mem/layout, seppia/types.

### Структуры
- **`ExpertPlaneSpec`** — {stride_bytes; host_src; nvme_file; nvme_offset_bytes; nvme_file_hi; nvme_offset_hi_bytes}.
- **`ExpertFetchItem`** — {expert_id; phys_slot}.
- **`ExpertLayerSpec`** — {layer; experts; fetch_scratch_slots; lru_slots; peer_device_id = −1; peer_vram_slots; ram_slots; nvme_slots; supports_p2p; array<ExpertPlaneSpec, k_max_planes> planes; plane_count}.
- **`ExpertSwapJob`** — {layer; plane; promote_expert; demote_expert; dst_slot}.
- **`LentVmmBatch`** — {Entry{layer_index; plane_index; vector<VmmChunk> chunks}; entries; total_bytes}.

### Класс ExpertTier (не копируемый)
- ctor default; ~dtor noexcept.
- **`init(primary_device_id, layers, ram_budget_bytes, model_hash, compute_stream, on_clear_graphs = {})`**.
- Интроспекция: supports_in_graph_fill(); primary_device_id(); layer_count(); live_slots(i); max_lru_slots(i); fetch_scratch_slots(i); table(i) const&/&; policy() &/const; copy_stream().
- Операции: fetch_nvme_expert_to_slot(layer, plane, expert, phys_slot, stream); fetch_nvme_experts_batch(layer, items, stream); resolve_and_fetch_nvme(layer, expert_ids, out_slots, stream); seed_lru_experts(layer, preferred, stream); seed_ram_from_nvme(layer, ram_experts); plane_gpu_base(layer, plane); fetch_peer_expert_to_slot(layer, plane, expert, phys_slot, stream); begin_async_swap(job, stream) → bool; step_async_swap(stream) → SwapState; unwind_active_swap(stream); release_vmm_chunks(max_detach_bytes, stream) → LentVmmBatch; reclaim_vmm_chunks(batch&&, stream); set_cache_slots(target, stream) → bool; release().
- Приватное **`PlaneRuntime`** — {stride_bytes; vmm_chunk_bytes; Heap vmm_heap; DeviceBuffer fallback_buf/peer_buf; PinnedHost ram_pinned; external_host_src; nvme_file/offset; nvme_file_hi/offset_hi; peer_device_id; supports_p2p}; gpu_dst_base() = vmm_heap.base() ?: fallback_buf.data().
- Приватное **`LayerRuntime`** — {layer; experts; fetch_scratch_slots; max_lru_slots; live_lru_slots; ram_slots; nvme_slots; peer_device_id; peer_vram_slots; table_buf; Table table; planes[k_max_planes]; plane_count; host_expert_to_slot/host_slot_to_expert/host_slot_stamp/host_lru_clock; ram_expert_to_slot}.
- Приватное **`enum PlaneSourceKind : uint8`** — none; external_host; nvme_file; ram_pinned; peer_vram.
- Приватные методы: ensure_nvme_staging(min_bytes); nvme_stage_buffer(min_bytes); stage_nvme_expert(pr, expert_id); select_promote_source(lr, pr, expert_id); drain_streams_noexcept(compute); sync_layer_live_slots(lr, next_live, compute).
- Поля: primary_device_id_ = 0; supports_in_graph_fill_ = true; non_p2p_noted_; on_clear_graphs_; copy_stream_; compute_done_ev_/copy_done_ev_; dma_batch_; swap_stage_dev_; policy_ (ExpertTierPlanner); nvme_stage_pinned_; nvme_stage_fallback_; nvme_stage_align_bytes_ = 4096; nvme_stage_in_flight_; layers_; active_swap_ (optional<ExpertSwapJob>).

## src/models/common/expert_tier_host.h (57 строк)

Host-хелперы expert-тиров. `seppia::models`. Зависит от core/checked, mem/layout, kernels/moe/cache.

- **`k_nvme_stage_min_bytes = 16 MiB`** (16 << 20).
- **`nvme_stage_slab_bytes(max_plane_stride_bytes, page_bytes) → size_t`** (inline) — stride == 0 → 0; align = page ?: 4096; single_aligned = align_up(stride + align, align); max(single_aligned, align_up(16 MiB, align)).
- **`expert_plane_bytes(stride, slots, unit = 0) → size_t`** (inline) — mul(stride, slots); unit → align_up.
- **`measure_expert_tier(layer, lru, ram, device_unit, page_bytes) → gpu::TierBytes`** (inline) — CHECK (resident_only || fetch > 0 || ram ∈ [0, experts] || (ram && page)); cost.device_bytes = cache::bytes(experts, lru, fetch); по plane_strides: slab += stride; device = expert_plane_bytes(stride, lru + fetch, device_unit); pinned = expert_plane_bytes(stride, ram, page); device/pinned += ; shared_stage = max(stride); CHECK slab == expert_slab_bytes; ram < experts && page && shared_stage → shared_pinned_stage = nvme_stage_slab_bytes(shared_stage, page).

## src/models/common/expert_tier_plan.cpp (476 строк)

Планировщик expert-тиров: EMA-профиль, swap-кандидаты, persistent profile. `seppia::models`. Зависит от expert_tier_plan.h, core/os.

### Внутреннее (анонимный неймспейс)
- **`k_profile_magic = {'S','E','P','E','U','P','0','1'}`**; **`k_profile_version = 1`**.
- **`crc32_ieee(data) → uint32`** — побитовый CRC-32 (полином 0xEDB88320, init/final ~).
- **`append_u32_le/append_u64_le/append_f32_le(out, v)`** — LE-сериализация в vector<byte>.
- **`read_u32_le/read_u64_le/read_f32_le(buf, off, out) → bool`** — LE-десериализация с проверкой остатка.
- **`FileWriteGuard`** — RAII: {tmp_path; FILE* fp; committed}; деструктор: fclose + (не committed → remove tmp); close_file() (fclose != 0 → runtime_error); mark_committed().

### ExpertTierPlanner
- **ctor(experts_per_layer, model_hash)** — reset.
- **`reset(experts_per_layer, model_hash)`** — lock; сброс hash/tokens/swap/reclaim; по слоям: count ∈ (0, k_max_profile_experts] иначе invalid_argument; LayerEma{ema_short/ema_long[count] = 0}.
- **`record_hits(layer, expert_ids, tokens = 1)`** — lock; невалидный layer → return; ds/dl = decay^(tokens == 1 ? 1 : tokens) (pow); ema *= f (весь массив); по id ∈ [0, size): ema_short[id] += 1 − decay_short; ema_long[id] += 1 − decay_long; layer == 0 → total_tokens_ += tokens.
- **`combined_score(layer, expert) → float`** — lock; 0.65·ema_short + 0.35·ema_long (иначе 0).
- **`total_tokens()`** — lock.
- **`select_swaps(layer, is_resident, max_swaps, active_rows = 1) → vector<ExpertSwapCandidate>`** — lock; max ≤ 0/layer невалиден/размер не совпал → пусто; score по каждому expert; cold_res (resident, возраст.) и hot_off (non-resident, убыв.) сортировки (tie → меньший id); limit = min(max_swaps, размеры); по i: delta = hot − cold ≤ 0 → break; иначе candidate{layer, promote = hot, demote = cold, active_rows, score_delta}.
- **`swap_state()`** — lock; swap_state_.
- **`try_begin_swap() → bool`** — lock; reclaim активен || state != idle → false; state = usage_in_flight; true.
- **`advance_swap(expected, next) → bool`** — lock; reclaim || state != expected → false; state = next; true.
- **`unwind_swap()`** — lock; state = idle.
- **`begin_vmm_reclaim() → bool`** — lock; уже активен → false; активен; state = idle; true.
- **`end_vmm_reclaim()`** — lock; false.
- **`is_vmm_reclaim_active()`** — lock.
- **`snapshot_profile() → ExpertUsageProfile`** — lock; {model_hash, total_tokens, scores[l][e] = 0.65·short + 0.35·long}.
- **`apply_profile(profile)`** — lock; hash/layer-count mismatch → invalid_argument; по слоям: размер experts mismatch → invalid_argument; не-finine/negative → invalid_argument; ema_short = ema_long = scores; total_tokens = profile.total_tokens.

### Свободные функции
- **`bus_by_rows(candidates) → vector<ExpertSwapCandidate>`** — stable_sort: active_rows убыв., score_delta убыв., layerвозр.
- **`compute_size_class_floor(layers, budget_bytes) → vector<int>`** — slots = 0; classes (map size_class_id → member indices) для max_extra_slots > 0 && slab_bytes > 0; по классам (порядок map): cost = Σ slab_bytes (overflow-проверка); cost ≤ rem → slots = 1, rem −= cost.
- **`save_usage_profile(path, profile) → bool`** — total_tokens < k_min_profile_tokens (256) → false; scores пусто/> k_max_profile_layers (512) → invalid_argument; payload: magic + version u32 + model_hash u64 + num_layers u32 + total_tokens u64; по строкам: (пусто/> 4096 → invalid_argument); u32 count + f32 LE (не-finine/negative → invalid_argument); crc32_ieee(payload) + u32; tmp = os::unique_temp_path(path); open_file_write (null → runtime_error); FileWriteGuard; fwrite/fflush/sync_file/close_file; atomic_replace(tmp, path); mark_committed; true.
- **`load_usage_profile(path, expected_model_hash, expected_experts_per_layer) → ExpertUsageProfile`** — read_file; размер < header(8+4+8+4+8) + crc(4) → runtime_error("truncated"); magic mismatch → "bad magic"; stored_crc != crc32(body) → "CRC32 mismatch"; header: version/model_hash/num_layers/total_tokens (corrupt → "corrupt header"); version != 1 → "unsupported version"; model_hash mismatch → "model_hash mismatch"; num_layers ∈ [1, 512] иначе "num_layers out of bounds"; expected sizes mismatch → "layer count mismatch"; по слоям: num_experts u32 (truncated → "truncated layer header"; ∈ [1, 4096] иначе "expert count out of bounds"; expected mismatch → "expert count mismatch on layer N"); need_bytes = num_experts·4 (body остаток → "truncated layer payload"); по значениям: read_f32 + finite + ≥ 0 ("invalid score value"); off != body.size() → "trailing bytes after payload".

## src/models/common/expert_tier_plan.h (102 строки)

Объявления планировщика expert-тиров. `seppia::models`. Только стандартная библиотека.

### Константы/типы
- **`k_ema_decay_short = 0.9785720620877001`**; **`k_ema_decay_long = 0.9999653432599562`**; **`k_min_profile_tokens = 256`**; **`k_max_profile_layers = 512`**; **`k_max_profile_experts = 4096`**.
- **`enum class SwapState : uint8`** — idle = 0; usage_in_flight = 1; demote_copy = 2; promote_copy = 3; finalize = 4.
- **`ExpertSwapCandidate`** — {layer; promote_expert = −1; demote_expert = −1; active_rows; score_delta}.
- **`SizeClassFloorInput`** — {layer; size_class_id uint16; slab_bytes; max_extra_slots}.
- **`ExpertUsageProfile`** — {model_hash; total_tokens; vector<vector<float>> scores}.

### ExpertTierPlanner (не копируемый)
- ctor(); ctor(experts_per_layer, model_hash = 0); default.
- reset(experts_per_layer, model_hash); record_hits(layer, expert_ids, tokens = 1); combined_score(layer, expert); total_tokens(); select_swaps(layer, is_resident, max_swaps, active_rows = 1); swap_state(); try_begin_swap(); advance_swap(expected, next); unwind_swap(); begin_vmm_reclaim(); end_vmm_reclaim(); is_vmm_reclaim_active(); snapshot_profile(); apply_profile(profile).
- Приватное: **`LayerEma`** — {vector<float> ema_short; ema_long}; mutable mutex mu_; model_hash_; total_tokens_; vector<LayerEma> layers_; swap_state_; vmm_reclaim_active_.

### Свободные функции
- `bus_by_rows(candidates) → vector<ExpertSwapCandidate>`.
- `compute_size_class_floor(layers, budget_bytes) → vector<int>`.
- `save_usage_profile(path, profile) → bool`.
- `load_usage_profile(path, expected_model_hash, expected_experts_per_layer = {}) → ExpertUsageProfile`.

## src/models/common/footprint.cpp (97 строк)

Реализация footprint-хелперов. `seppia::models`. Зависит от footprint.h.

- **`resolve_default_kv_format(facts, profile, supported_kv_mask) → kv::Format`** — has_fp8 = facts.cc_major > 0 ? facts.has_fp8 : (profile kv == fp8 || dense == fp8/mxfp8); has_fp8 && mask-бит fp8 → fp8; иначе mask-бит int8 → int8; bf16 → bf16; иначе первый поддерживаемый формат; fallback fp8.
- **`finalize_family_footprint(fp, spec, in)`** — default_kv = spec.force_default_kv ?: resolve_default_kv_format; full_layers = spec.full_layers ≥ 0 ?: cfg.effective_full_visits(); is_mla = spec.kv_layout == mla → fill_mla_kv_footprints иначе fill_gqa_kv_footprints(..., spec.page_tokens, extra_kv_bytes_per_page, use_gqa_qsa_bytes = layout == gqa_qsa); fp.default_kv_format/prefer_default_kv; sampler_slot/sampler_verify; base_slot = spec.base_slot_state_bytes ?: fp.bytes_per_slot_state; default_verify = spec.family_verify_row_bytes ?: max(0, vocab)·4; по форматам: kv_fallback[i] = default;не поддерживается → пустой; sealed = kv::is_sealed(fmt); seal_ckpt = (!mla && sealed) ? seal_slot_state_bytes : 0; has_ckpt = spec.family_has_checkpoints || (!mla && sealed); ckpt = has_ckpt ? sat_add(family_checkpoint_bytes, seal_ckpt) : 0; kv_fp: has_slot_checkpoints/bytes_per_checkpoint/bytes_per_slot_state = sat_add(max(base_slot, ckpt), sampler_slot)/bytes_per_verify_row = sat_add(sat_add(default_verify, sealed ? seal_verify_row_extra : 0), sampler_verify)/fixed_bytes += sat_add(base_fixed_bytes, sealed ? seal_fixed_extra : 0)/vmm_grow_chunk_bytes = spec; probe_kv_fmt = (mask & profile kv) ? profile kv : default; fp.has_slot_checkpoints/bytes_per_checkpoint/bytes_per_slot_state/bytes_per_verify_row из probe; min_prefill_chunk_tokens/min_verify_rows из spec (> 0).

## src/models/common/footprint.h (1187 строк)

Footprint-модели и probe-логика чекпоинтов. `seppia::models`. Зависит от core/{bump,check,checked,math,os,parse}, kernels/{attn/gqa_qsa,dense/head,head/{head,pruned_unembed}}, lora, mem/layout, models/common/{adapter_stage,dflash2_config,registry,spill/host,vision/probe}, seppia/{kv,model_config,vram,weights_policy}, weights/{layout,exl3,io/checkpoint}.

### Константные хелперы
- **`sampler_per_slot_state_bytes(vocab)`** (constexpr) — align256(vocab·4) + align256(k_max_logit_bias·(4 + 4)) + align256(bm_stride·4), где bm_words = ceil(vocab/32), bm_stride = align64(bm_words).
- **`sampler_per_verify_row_bytes(vocab)`** (constexpr) — align256(head::workspace_bytes(1).scratch_bytes + 8).
- **`step_down_prefill_chunk(chunk, min_chunk)`** (constexpr) — floor = max(1, min); chunk ≤ floor → floor; chunk > 1024 → max(floor, ((chunk−1)/1024)·1024); иначе max(floor, chunk/2).
- **`kv_format_bit(fmt)`** (constexpr) — 1 << fmt; **`k_all_kv_formats_mask`** = (1 << k_format_count) − 1; **`k_high_bit_kv_formats_mask`** = bf16|fp8|int8 биты.
- **`seal_slot_state_bytes(cfg, full_layers)`** (constexpr) — full_layers·2·(align256(seal_sink_visit_bytes) + align256(seal_win_visit_bytes)).

### Заполнение KV-footprint
- **`fill_gqa_kv_footprints(cfg, fp, default_fmt = fp8, allow_low_bit = true, extra_bytes_per_token = 0, supported_kv_mask = all, full_layers_override = −1, page_tokens_override = k_kv_page_tokens, extra_bytes_per_page = 0, use_gqa_qsa_bytes = false)`** (inline noexcept) — max_position_embeddings; layers = override ?: effective_full_visits; sampler_slot; base_verify_row = sampler_verify + vocab·4; по форматам: sp = kv::spec(fmt, head_dim); mask/low-bit → пустой; block_tokens = max(1, sp.block_tokens); page_tokens = max(block, override ?: block); pool_bytes = extra_per_page ?: extra_per_token·page; k/v/aux bytes: gqa_qsa → kernels::attn::gqa_{k,v,aux}_bytes иначе blocks_per_page·heads·sp.{k,v,aux}_block_bytes; layout = KvFormatFootprint::layered(page_tokens, layers, k, v, aux, pool); sealed → has_slot_checkpoints/bytes_per_checkpoint = seal; bytes_per_slot_state = sampler_slot + seal; bytes_per_verify_row = base_verify_row; vmm_grow_chunk = 2 MiB.
- **`fill_mla_kv_footprints(cfg, fp, default_fmt = fp8, allow_low_bit = true, extra_bytes_per_token = 0, supported_kv_mask = all, full_layers_override = −1)`** (inline noexcept) — sp = kv::spec(fmt, head_dim ?: 128); mla = kv::mla_spec(fmt, cfg); layout = layered(mla.page_tokens, layers, page·latent_pos_bytes, page·compressed_pos_bytes, page·indexer_pos_bytes); extra_bytes_per_token → index.stride += extra·page (copies ≥ 1); has_slot_checkpoints = false; bytes_per_slot_state = sampler_slot; vmm 2 MiB.

### FamilyFootprintSpec / finalize
- **`enum class KvLayoutKind : uint8`** — gqa_qsa; gqa_spec; mla.
- **`FamilyFootprintSpec`** (не polymorphic) — {kv_layout = gqa_qsa; supported_kv_mask = all; force_default_kv; prefer_default_kv = true; full_layers = −1; page_tokens = k_kv_page_tokens; extra_kv_bytes_per_token/per_page; base_slot_state_bytes; family_checkpoint_bytes; family_has_checkpoints; family_verify_row_bytes; seal_verify_row_extra_bytes; seal_fixed_extra_bytes; base_fixed_bytes; vmm_grow_chunk_bytes = 2 MiB; min_prefill_chunk_tokens; min_verify_rows}.
- **`finalize_family_footprint(fp, spec, in)`** — объявление (реализация в footprint.cpp).

### TensorNamingSchema и имена
- **`NativeDrafter = draft::Kind (*)(Bundle&, const ModelConfig&)`**; **`SidecarDrafter = draft::Kind (*)(Bundle&)`**.
- **`TensorNamingSchema`** (trivially copyable, не polymorphic) — spans {embed_stems; head_stems; vision_prefixes; drafter_prefixes; layer_prefixes; expert_markers; host_table_markers}; safetensors_sublayer_to_layer span<int>; native_drafter; sidecar_drafter.
- Дефолтные наборы: **`k_default_embed_stems`** (7: token_embd, tok_embeddings, model.embed_tokens, embed_tokens, model.language_model.embed_tokens, language_model.tok_embeddings, language_model.embed_tokens); **`k_default_head_stems`** (6: output, lm_head, model.lm_head, model.language_model.lm_head, language_model.output, language_model.lm_head); **`k_default_vision_prefixes`** (15: model.visual., visual., model.vision_tower., model.vision_adapter., model.vision_projection., vision_tower., vision_encoder., vision_language_adapter., vision_language_projection., patch_merger., pre_mm_projector_norm., v., mm., vision_adapter., vision_projection.); **`k_default_drafter_prefixes`** (4: mtp., model.mtp., language_model.mtp., mtp_); **`k_default_layer_prefixes`** (4: blk., model.layers., model.language_model.layers., layers.); **`k_default_expert_markers`** (4: _exps.weight, _exps.scale, .mlp.experts., .experts.); **`k_default_host_table_markers`** (2: per_layer_token_embd, .ple_embedding.).
- **`standard_tensor_schema(native_drafter = null)`** — schema из дефолтов.
- **`strip_tensor_weight_suffix(name)`** — 15 суффиксов (.weight, .weight_scale_2, .weight_scale_inv, .weight_scale, .weight_packed, .weight_global_scale, .scales, .trellis, .suh, .svh, .mcg, .mul1, .scale, .input_scale, .input_global_scale) → stem или пусто.
- **`is_input_scale_tensor_name` / `is_scale_tensor_name` / `is_weight_payload_tensor_name`** — по суффиксам.
- **`is_embed_tensor_name/is_head_tensor_name/is_vision_tensor_name/is_drafter_tensor_name/is_host_table_tensor_name/is_moe_expert_tensor_name`** — schema + дефолты (exact/prefix/substr).
- **`span_contains_exact/span_has_prefix/span_has_substr`** — линейный поиск.
- **`parse_layer_index_with_prefix(name, pfx)` / `parse_layer_index(name, schema)`** — from_chars после префикса до '.'; −1 при ошибке.
- **`is_embedded_mtp_layer_tensor(name, num_layers)`** — "blk."-префикс && index ≥ num_layers.
- **`is_moe_aux_meta_tensor(name)`** — bias/scale/suh/svh/mcg/mul1/amax/denominator-суффиксы.
- **`f32_vector(name)` / `router_matrix(name)` / `bf16_projection(name)` / `is_excluded_fp8_repack_tensor(name)`** — по суффиксам (norm.weight/bias, ssm_*, linear_attn.*, mlp.gate.weight/ffn_gate_inp.weight; embed/head stems + bf16_projection).

### DenseTensor и layouts
- **`enum class DenseRole`** — dense; embed; head.
- **`DenseTensor`** — {const TensorInfo& src; DenseRole role; const lora::Stack* adapters; weights::Dense weight; can_repack; fold_bytes}. ctor: effective_tensor_shape(2); не-payload → пусто; CHECK dim ∈ (0, INT_MAX]; reversed = gguf → rows/cols swapped; check_tensor; format = storage_to_quant_format ?: bf16. Методы: adapted(key); folded_linear() (stem + ".weight"); floating(); tiled_bytes() = s8tc_matrix_bytes; encoded(allow_tiles, split_q8) (rows 0 → {src.bytes}; floating → elems·2; nvfp4_ggml → nvfp4_planes; tiles → s8tc_16x32; q8_0 split → split_q8_planes; иначе {src.bytes}); stacked(fmt, allow_tiles) (не floating → encoded; stacked_float_planes; scale_bytes != 0 → format = fmt); row_quant(fmt) (fp8/int8 → row_quant_planes; иначе encoded).
- **`stacked_layout(tensor, in, allow_tiles = true)`** — embed → encoded; head → stacked(pick_head_format(head policy), allow_tiles && q6_k); dense → stacked(pick_online_format(fmt, facts), allow_tiles).
- **`stack_matching_rows(tensor, bundle, suffixes, eligible)`** — по суффиксу: префикс; все части (cols равны, eligible, не adapted) → rows = Σ add_matrix_rows; tensor.weight.rows = (part == первый ? rows : 0); true.
- **`stack_float_rows(tensor, bundle, suffixes)`** — stack_matching_rows с floating().
- **`ProjectionConfig`** — {native_fp8; retain_quantized_folds; fold_scratch; extra_bf16_projection fn; extra_fp8_repack_exclude fn}; is_bf16_projection/is_excluded_fp8_repack.
- **`folded_layout(tensor, target, in, bundle, policy) → DensePlanes`** — не-payload → {}; stage = projection_fold_stage(...); fold_bytes = stage.bytes(); bf16 = embed || is_bf16_projection || block_inject_weight; fmt = bf16 ? bf16 : head ? pick_head_format : pick_online_format; quantized = retain && !floating && !bf16 && !(head && bf16); repack = dense && !excluded && DenseRepackMode::fp8 && has_fp8; layout = folded_projection(rows, cols, fmt, quantized, repack); q8_0 → fold_bytes += k_align_bytes; weight.rows/cols/format; return planes.
- **`scaled_projection_layout(tensor, in, bundle, policy) → optional<DensePlanes>`** — weight_scale/inv: nvfp4 probe → {} ; fp8 payload → {}; не-payload → nullopt; u8 → probe_nvfp4_dense (names->weight == name иначе CHECK incomplete NVFP4 + nullopt); cols doubling; read_nvfp4_dense_source; swizzle = dense && !shared_expert && block_scaled_mma && supports_nvfp4_gemm; repack = fp8 && shared && !block_scaled && has_fp8; nvfp4_layout; fp8_e4m3 → probe_fp8_dense (нет → nullopt); CHECK native_fp8; dense && stackable → stack q/k/v (или linear_attn in_proj_qkv/z) с accepts; w.rows == 0 → {}; target = dense && !bf16_projection ? pick_online_format : bf16; fp8_layout.
- **`gguf_projection_layout(tensor, in, bundle, tiles, allow_fp8) → DensePlanes`** — repack = fp8-mode && has_fp8; stack-лямбда: части (.attn_q/.attn_k/.attn_v raw; .attn_qkv_gate/.ssm_beta_alpha); Projection::pick; qkv → gdn → single pick → encoded(tiles).
- **`has_merged_projection(bundle, name)`** — .weight → stem; part == attn_q/k/v → attn_qkv.weight; attn_qkv/attn_gate → attn_qkv_gate.weight; ssm_beta/alpha → ssm_beta_alpha.weight; ffn_norm → post_attention_norm.weight.
- **`stacked_projection_layout(tensor, in, bundle, policy, allow_tiles = true) → DensePlanes`** — folded_linear → folded_layout; dense: gguf merged → {}; f32_vector → vector_planes<float>; router_matrix → vector_planes<uint16>; gguf quantized → gguf_projection_layout; safetensors non-floating → scaled_projection_layout; не-dense/не-floating → stacked_layout; safetensors dense floating → stack_float_rows (q/k/v; linear_attn in_proj_qkv/z/b/a; qkv/z; b/a) → stacked/encoded; bf16_projection → encoded; иначе stacked_layout.
- **`s8tc_repacked_bytes(ti)`** / **`storage_tensor_bytes(ti, dense_fmt)`** — DenseTensor-обёртки.
- **`is_host_scalar_scale_tensor(name, ti)`** — scale-суффиксы && (shape пусто || [1]).

### Probe
- **`probe_external_drafter_footprint(drafter_path, profile, target_vocab = 0, mode = compact_q4, vocab_override = 0, sidecar_drafter = null) → gpu::DrafterLayout`** — CHECK path; format = profile.precision.draft ?: (dense == bf16 ? bf16 : int8); is_dflash2_checkpoint → load_config + estimate_dflash2_runtime_footprint → storage{bytes, sat_add(bytes, headroom)} + neural_slot/max_neural_slots/tap_count; иначе Bundle (CHECK не пусто); sidecar → layout.native; Σ storage_tensor_bytes (кроме embed/head) → WorkingSet{total}.
- **`StackedLayout`** — functor operator() → stacked_layout.
- **`infer_moe_expert_format(ti, bundle) → optional<QuantFormat>`** — nvfp4_ggml → nvfp4; "blk." → storage_to_quant_format; fp8_e4m3 → (_scale_inv ? fp8_block : nullopt); u8 → (weight_scale_2 || weight_global_scale ? nvfp4 : nullopt); .trellis i16 → (.mcg ? exl3 : nullopt); storage_to_quant_format.
- **`WordTableConfig`** — {reload_tied_head; native_host_only; host_table fn; fold_policy ProjectionConfig}.
- **`probe_standard_footprint<SelectLayout = StackedLayout, OpenAdapters = nullptr>(in, schema = {}, bundle_out = null, select = {}, tables = {}, open_adapters = {}) → gpu::ModelFootprint`** — fp.num_layers; MLA/GQA fill (fp8); hidden/vocab/prefill_chunk; decode_scratch = max(64 MiB, hidden·16384) + q8_workspace; prefill = max(128 MiB, chunk·hidden·32); max_prefill_chunk_tokens; aux_pinned_ram = 64 MiB; bytes_per_slot_state = 16 MiB; extras (+ ple_path override); model_path пуст → CHECK loras; embed/lm_head = vocab·hidden·2; pruned_unembed (use_pruned_unembed); external drafter probe; drafter.unembed = {vocab, hidden}; return; иначе Bundle(model_path, extras, allow_override = ple); loras → OpenAdapters (nullptr → invalid_argument); measure-лямбда (folded_linear ? folded_layout : select; lora_stage_bytes = max); по тензорам: input_scale → skip; host_table → aux_mmap_bytes (+ tables.host_table); vision → skip; drafter/embedded-MTP → drafter.alloc; embed/head → host-scalar skip; DenseTensor; measure; selected (payload: embed_source; .trellis → exl3_dense_layout; u8 nvfp4 probe → format/cols); planes.bind; MoE experts (cfg.experts > 0 && marker): layer index (+ safetensors_sublayer_to_layer); bytes; planes (nvfp4_ggml → codes/scales + global; иначе plane); aux-meta → infer_moe_expert_format + supports_cpu_miss_compute_format; has_moe_weight_tensor/all_moe_cpu_miss_supported; dense → measure.bind(dense); has_gguf_quant_dense |= can_repack; embed_bytes/head_bytes; factors (lora::factor_layout); static_dense_bytes = dense + resident; lora_stage; tables.host_table; native_host_only → host_embedding_layout; tied head (reload_tied_head && !exl3 → measure tied; иначе lm_head = embed && !reload → embed = 0); pruned_unembed; drafter (exl3 head → strips mode; external path → probe; иначе profile.drafter не none/suffix/dflash2 → WorkingSet{drafter.used} + native_drafter); tap_count; unembed = selected_head (rows/cols fallback); MoE layers (align_up(bytes, k_align); slab = ceil_div(payload, experts); plane % experts → invalid_argument; LayerExpertFootprint); supports_cpu_miss_compute; measure_hybrid_stage_bytes; bundle_out move; return fp.

## src/models/common/graph.h (61 строк)

CUDA-graph операции и алиасы кэшей. `seppia::model`. Зависит от cuda/{probe,check,graph}, models/common/graph_host.h.

- **`struct CudaGraphOps`** — статические утилиты:
  - **`with_prepare_budget(floor_bytes, body)`** (template) — cudaGetDevice; ledger; Budget{device, floor}; refresh + verify; body().
  - **`release_and_trim(stream, destroy_handles)`** (template, noexcept) — cuda::release_graphs_and_trim.
  - **`capture_unsupported_reason(error) → const char*`** (noexcept) — dynamic_cast<const cuda::Error*>; коды capture-ошибок (StreamCaptureUnsupported/Invalidated/Merge/Unmatched/Unjoined/Isolation/Implicit) → cudaGetErrorName (иначе nullptr; cudaGetLastError).
- Алиасы: **`GraphCacheEntry<Key, Payload = monostate>`** = BasicGraphCacheEntry<Key, Payload, cuda::Graph>; **`GraphCache<Key, Payload, MaxEntries = k_max_graph_entries>`** = BasicGraphCache<..., cuda::Graph, CudaGraphOps, false>; **`StepGraphCache<Payload, MaxEntries>`** = BasicGraphCache<StepKey, Payload, MaxEntries, cuda::Graph, CudaGraphOps, true>.

## src/models/common/graph_host.h (333 строки)

Host-кэш CUDA-графиков (LRU + required). `seppia::model`. Зависит от mem/admission, core/{checked,perf}, seppia/types.

### Константы/типы
- **`k_max_graph_entries = 4`**.
- **`enum class StepHeadKind : uint8`** — dense_logits = 0; pruned_argmax = 1; pruned_topk = 2.
- **`enum class StepKind : uint8`** — linear_decode = 0; wide_verify = 1; batch_verify = 2; solo_verify_only = 3; solo_drafter_mega = 4.
- **`StepKey`** (trivially copyable, не polymorphic) — {uint16 bucket_rows/bucket_slots; uint8 head_kind/step_kind/kv_format/flags; uint32 kv_generation; int32 device_index; uint64 active_lora_hash/edit_plan_hash/family_bits}; operator== default.
- **`concept StepKeyLike<K>`** — trivially copyable, не polymorphic, все поля StepKey + сравнение.
- **`enum class GraphReplay : uint8`** — hit; captured; fallback; executed_uncached.
- **`GraphCaptureResult`** — {GraphReplay status = fallback; const char* error}.
- **`record_graph_result(stats, r, fallback_reason = "capture_fallback")`** — fallback → record_off(error ?: reason, true); executed_uncached → record_off(error ?: "vram_pressure", true); captured → record_capture; record_replay.

### BasicGraphCacheEntry / BasicGraphCache
- **`BasicGraphCacheEntry<Key, Payload, GraphHandle>`** — {key; payload; graph; last_use; is_required; direct_experts}.
- **`BasicGraphCache<Key, Payload, MaxEntries, GraphHandle, Ops, EnforceStepKey = false>`** — static_assert MaxEntries > 0; EnforceStepKey → StepKeyLike; entries nothrow-move. Поля: entries (reserve MaxEntries); direct_experts; preparing; clock_; sealed_. Методы:
  - ctor/dtor (dtor → release_all_noexcept); копирование deleted.
  - **`seal()/is_sealed()`**.
  - **`prepare(floor_bytes, dispatch)`** — preparing → logic_error("recursive graph preparation"); Ops::with_prepare_budget(floor, Restore + dispatch).
  - **`contains(key)`** — any_of(direct_experts == && key ==).
  - **`trim_where(pred, stream)`** — есть совпадения → Ops::release_and_trim(destroy_handles по pred) + erase_if.
  - **`bind_experts(direct, stream, trim_inactive = false)`** — direct_experts = direct; trim_inactive → trim_where(инcompatible).
  - **`clear(stream)`** — release_and_trim + clear + clock_ = 0 + sealed_ = false.
  - **`find(key) → Entry*`**; **`prepared(key)`** — find && is_required && has_replayed.
  - **`touch(entry)`** — is_required → return; preparing → is_required = true; иначе last_use = ++clock_.
  - **`vacancy() → Entry*`** — размер < MaxEntries → null; иначе LRU-victim (не is_required, минимальный last_use); нет → throw Exhausted(graph_keys, "required graph keys exceed cache capacity").
  - приватно **`release_all_noexcept()`** — reset + clear + clock_ = 0.

### Функции
- **`prepare_graph<mode = prepare, ...>(cache, key, stream, run_capture, make_payload = null, out_entry = null) → GraphCaptureResult`** — prepare-режим: find → hit (не has_replayed → launch; is_required = true; {hit, null}); replay-режим: sealed && !preparing → note "graph_live_capture_blocked" + {fallback, "graph_cache_sealed"}; slot = vacancy(); next{key, graph, is_required = mode != replay, direct_experts}; try capture + payload + instantiate + (replay && !preparing → record_live_graph_inst) + launch; catch Exhausted: prepare → throw; replay: preparing → throw; иначе release_and_trim(destroy); reason = graph_keys ? "graph_cache_full" : "vram_pressure"; already_executed → note "graph_uncached_pressure" + {executed_uncached, reason} : {fallback, reason}; catch std::exception: prepare → throw; replay: preparing || capture_err null → throw; reset + {fallback, capture_err}; touch; slot → note "step_graph_lru_evict" + release_and_trim(slot) + move; иначе emplace_back; {captured, null}.
- **`capture_or_replay<...>(cache, key, stream, run_capture, make_payload = null, out_entry = null)`** — find → launch + touch + {hit}; иначе prepare_graph<replay>.
- **`replay_or_emit<...>(cache, key, stream, metric, fallback_note_tag, fallback_reason, emit_body)`** — capture_or_replay(emit_body); fallback → note(tag, reason) + emit_body(); record_graph_result; return.

## src/models/common/head_policy.h (54 строки)

Выбор пути LM-головы. `seppia::models`. Зависит от kernels/head/pruned_unembed.h.

- **`enum class HeadPath : uint8`** — dense_logits = 0; pruned_argmax; pruned_topk; s8tc_q6k_topk; exl3_gemv_topk; gemv_topk.
- **`HeadQuery`** — {m = 1; top_k = 0; pruned_max_m = pruned::k_max_rows; pruned_max_k = pruned::k_max_top_k; has_pruned/has_s8tc_q6k/has_exl3_topk/has_gemv_topk = false}.
- **`select_head_path(q) → HeadPath`** (constexpr) — m/top_k ≤ 0 → dense_logits; pruned_ok = has_pruned && m ≤ pruned_max_m && top_k ≤ pruned_max_k; top_k == 1 → pruned_ok ? pruned_argmax : s8tc_q6k ? s8tc_q6k_topk : exl3 ? exl3_gemv_topk : gemv ? gemv_topk : dense_logits; иначе: has_s8tc_q6k && m > 1 → s8tc_q6k_topk; pruned_ok → pruned_topk; s8tc → s8tc_q6k_topk; exl3 → exl3_gemv_topk; gemv → gemv_topk; dense_logits.
- **`supports_graphed_tree_verify(q, has_dense_logits) → bool`** (constexpr) — m ≤ 0 → false; has_dense_logits → true; select_head_path != dense_logits.

## src/models/common/hybrid.h (186 строк)

Объявления hybrid-операций (kernel-лаунчеры). `seppia::models::hybrid_ops`. Зависит от kernels/common/{slot_input,tree_spec}, kernels/head/head.h, seppia/{kv,model_config}.

- Константы: **`k_max_decode_m = 8`**; **`k_max_ple_ngram = 4`**.
- **`QsaDirectKvStore`** (trivially copyable, не polymorphic) — {void* k_cache/v_cache/aux_cache; kv::Format kv_fmt = bf16; int64 kv_pos0; const int64* kv_pos_dev; const int32* block_tables; int max_pages_per_slot; int64 k/v/aux_page_stride_bytes}.
- **`SoloStepArgs`** (trivially copyable) — {int64 verify_pos[2]; int64 commit_pos0; uint64 rng_seed/rng_counter; float temperature/top_p/min_p/softcap; int32 ple_prev[4]; int32 ple_prev_count; int32 top_k}.
- **`SoloStepOut`** (trivially copyable) — {head::AcceptResult accept; int32 emitted[8]}.
- Объявления функций (все bool/void, cudaStream_t):
  - `grouped_rms_norm_bf16(x, w float*, out, tokens, groups, group_dim, eps, stream, q8_qs = null, q8_ds = null) → bool`.
  - `hc_post_combine(hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir = null) → bool`.
  - `hc_post_combine_moe_slots(hc_state, moe_slots_f32, slot_idx, top_k, experts, shared_out, shared_gate_logit, inject_w, next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir = null) → bool`.
  - `q_extract_rmsnorm(qg, q_norm_w, q_out, tokens, q_heads, head_dim, eps, stream)`.
  - `split_cols_bf16(src, dst_a, dst_b, tokens, cols_a, cols_b, stream)`.
  - `split_qkv_bf16(src, dst_q, dst_k, dst_v, tokens, cols_q, cols_k, cols_v, stream)`.
  - `qsa_qkv_prep_bf16(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out, k_out, v_out, tokens, q_heads, kv_heads, head_dim, rotary_dim, eps, rope_theta, pos0, pos_dev, apply_rope, stream, tree_depth_dev = null, kv_store = null, q_scale = 1.0f, rope_kind = neox, q_head_stride = 0)`.
  - `qsa_qkv_prep_slots_bf16(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out, k_out, v_out, slots_dev, bucket_slots, max_rows, q_heads, kv_heads, head_dim, rotary_dim, eps, rope_theta, apply_rope, stream, kv_store = null, slot_trees_dev = null, slot_rope_deltas_dev = null, q_scale = 1.0f, rope_kind = neox, q_head_stride = 0)`.
  - `gdn_compute_gates_strided(ba, ba_row_stride, a_log, dt_bias, tokens, v_heads, g_out, beta_out, stream, a_is_neg_exp = false)`.
  - `scale_bf16_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols, stream)`.
  - `select_row_bf16(src, row_idx, cols, dst, stream)`.
  - `select_last_row_bf16(src, active_rows_dev, max_rows, cols, dst, stream)`.
  - `compact_rows_u16(buf, row_elems, commit_dev, stream)`.
  - `compact_batch_rows_u16(bufs_dev, num_bufs, row_elems, commit_dev, stream)`.
  - `apply_imrope_neox_bf16(q, k, mrope_thw, tokens, q_heads, kv_heads, head_dim, rotary_dim, rope_theta, stream)`.
  - `mtp_concat_eh_bf16(e_norm, h_norm, out, tokens, hidden, hc_count, stream)`.
  - `mtp_gather_slot_hc(pool, slot_ids_dev, exec_slots, hc_dim, out, stream)`.
  - `mtp_gather_step_tokens(draft_tokens_mat, exec_slots, stride, src_step, out_step_toks, stream)`.
  - `mtp_scatter_draft_step_tokens(step_toks, exec_slots, stride, dst_step, draft_tokens_mat, stream)`.
  - `mtp_sample_batch_step_tokens(cand_ids, cand_logits, exec_slots, k_elems, temp_dev, top_k_dev, top_p_dev, seed_dev, step_idx, stride, draft_tokens_mat, stream)`.
  - `copy_strided_bf16(src, src_row_stride, dst, dst_row_stride, rows, cols, stream)`.
  - `zero_inactive_rows_bf16(rows_bf16, slots_dev, bucket_slots, batch_rows, cols, stream)`.
  - `mask_inactive_router_rows(top_idx, top_wts, tokens, top_k, active_rows_dev, stream)`.
  - `patch_batch_draft_tokens(batch_tokens, sampler_draft_tokens, slots_dev, bucket_slots, src_tokens_ptr_dev, src_stride_dev, src_slot_idx_dev, max_rows, stream)`.
  - `patch_batch_tree_specs(batch_tokens, dst_trees_dev, slots_dev, bucket_slots, src_trees_ptr_dev, src_slot_idx_dev, max_rows, stream)`.
  - `apply_solo_step_args(args_dev, dev_pos, dev_ple_prev, ple_prev_cap, stream)`.
  - `verify_accept_tree_topk_dev(topk_ids, topk_vals, top_k, tree_spec_dev, args_dev, accept_out, commit_out, emitted_out, stream)`.

## src/models/common/hybrid/kernels/device.cuh (307 строк)

Device-хелперы hybrid-операций. `seppia::models::hybrid_ops::detail`. Зависит от kernels/attn/gqa_common.cuh, kernels/common/{convert,numerics,pdl}.cuh, kernels/common/slot_input.h.

- **`Bf16x8`** (alignas 16) — {__nv_bfloat162 p0..p3}; static_assert sizeof/alignof == 16.
- **`u4_to_bf16x8(uint4)` / `bf16x8_to_u4(Bf16x8)`** — reinterpret.
- **`ld_dep_bf16x8(const Bf16x8*)`** — pdl_ldg_dep_u4 → u4_to_bf16x8.
- **`is_aligned_16(const void*) → bool`** (host inline).
- **`pack_q8x4(q0..q3) → int32`** — упаковка 4 int8-квантов в слово.
- **`emit_q8_1_lane4(Bf16x8 v, int32* dst_qs, float2* dst_ds, int sub4)`** — 8 значений (p0..p3 low/high); amax по 8 + shfl_xor (1, 2); valid_quant_amax; quant_scale_pair(amax, 127) → d, inv_d; q = clamp(round(f·inv_d), ±127) (invalid → 0); int2-запись (pack_q8x4 ×2) в dst_qs[sub4]; qsum + shfl_xor (1, 2); sub4 == 0 → dst_ds = {d, d·qsum}.
- **`emit_q8_1_warp32(float xf, int32* dst_qs, float2* dst_ds, int lane)`** — amax по варпу (shfl 16..1); quant_scale_pair; q; b0..b3 через shfl_xor (1, 2, (b1,2)); lane % 4 == 0 → слово; qsum по варпу; lane 0 → dst_ds.
- **`rope_sincos_cody_waite(pair, pos, neg_2_log2_theta_over_d, s, c)`** — inv_freq = rope_base_inv_freq_f64(pair, ...); sincos_cody_waite_f64(pos·inv_freq).
- **`block_reduce_max_n<k_n_threads>(v, smem) → float`** — shfl_down max → smem[warp] → warp 0 редукция → smem[0] (двойной syncthreads).
- **`rmsnorm_neox_rope_head<k_n_threads>(src, norm_w, dst, head_dim, rotary_dim, eps, neg_2_log2_theta_over_d, pos, apply_rope, smem, s_rot, dst_fp8 = null, dst_fp8_scale = null, dst_i8 = null, dst_i8_scales = null, post_scale = 1, interleaved_rope = false)`** — v = src[tid] (tid < head_dim); ss = block_reduce_sum(v²); inv_rms = safe_inv_rms(ss/head_dim, eps) (isfinite) иначе fallback: amax → v_scaled = v/amax, второй проход (eps·inv_m²); w = norm_w[tid]·post_scale; normed = bf16(v_scaled·inv_rms·w); !apply_rope || rotary ≤ 0 → store (fp8/i8/bf16); rope: s_rot[tid] = normed; half_dim = rotary/2; tid < half → sincos; i0/i1 = interleaved ? (tid·2, +1) : (tid, tid + half); поворот в bf16; store.
- **`find_slot_row(slots, bucket_slots, row_idx) → int`** — линейный поиск слота с offset_rows ≤ row_idx ≤ offset_rows + draft_tokens; −1 если нет.
- **`slot_rmsnorm_neox_rope<k_nt>(src, norm_w, dst_data, head_dim, rotary_dim, eps, neg_2_log2_theta_over_d, pos, apply_rope, smem, s_rot, dst_aux = null, dst_fmt = bf16, post_scale = 1, interleaved_rope = false)`** — стридовый вариант (d += k_nt): ss/local_max; total_ss; inv_rms (fallback amax-путь); s_rot[d] = bf16(src·inv_m·inv_rms·w); rope по half_rot парам; store: fp8 → gqa_fp8_store_block; int8 → gqa_i8_store_warp32; иначе bf16-запись.

## src/models/common/hybrid/kernels/ops.cu (2238 строк)

Реализация hybrid-операций (kernel-лаунчеры). `seppia::models::hybrid_ops`. Зависит от hybrid.h, device.cuh, core/{check,math}, cuda/check, kernels/{attn/gqa_common,common/{convert,fp8x,l2,pdl,quant_blocks,topk},head/head_device}.cuh. k_threads = 256.

### Внутреннее (анонимный неймспейс)
- **`combine_pair<HasShared, AccumSs, HasCvec>(h_pair, b0, b1, s_pair, sh_g, inj, ss, c0, c1) → __nv_bfloat162`** — a = b (+ shared: sh_g·s); r = inj·a + h; + cvec; h_new = bf16(r); AccumSs → ss += v².
- **`combine_vec8<HasShared, AccumSs, HasCvec>(h_old, b0, b1, s_val, sh_g, inj, cvec_dir, tid, ss) → Bf16x8`** — 4×combine_pair; HasCvec → ld_ro_weight_f32x4 cvec.
- **`grouped_rms_norm_bf16_vec8_kernel`** (256) — grid = tokens·groups; tg = blockIdx.x; g = tg % groups; n_vec = group_dim >> 3; w0/w1 = ld_ro_weight_f32x4; pdl_wait; xv = x[row_off]; ss; inv_rms = rsqrtf(block_reduce_sum/group_dim + eps); yv = x·inv_rms·w; out; q8_qs → emit_q8_1_lane4 (blk = tg·(n_vec >> 2) + tid >> 2); pdl_trigger.
- **`grouped_rms_norm_bf16_kernel`** (256) — скалярный вариант (d += 256).
- **`block_reduce_sum_fast_256(v, smem)`** — shfl_down → smem[warp] → float4-сумма 8 варпов.
- **`hc_post_combine_vec8_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec, EvictHcState, StreamsPerCta>`** (256; launch_bounds 256/2 до CUDA 13) — groups_per_tok = hc_count/StreamsPerCta; t/c0 из bid (спец-кейсы 4/2); n_vec = hidden >> 3; w0/w1 (WithNorm && StreamsPerCta == 1); pdl_wait_fenced; sh_g = sigmoid(shared_gate_logit[t]) (HasShared); vmask (FromSlots: top_k ≤ 32 → ballot slot_idx < experts); b0/b1 (FromSlots: top_k == 8 && vmask == 0xFF → 8-слотовое суммирование float4; иначе по валидным слотам; round через bf16; BlockIsF32 → float4; иначе bf16); HasShared → sh_g-смешивание; цикл по streams: hc_vec_off; inj = inject_w[tc] ?: 1; h_old (EvictHcState → l2::ld_kv first); h_new = combine_vec8<false, WithNorm, HasCvec>; store (st16 evict first/none); WithNorm → block_reduce_sum_fast_256 → inv_rms → normed → st16 + emit_q8_1_lane4; pdl_trigger.
- **`hc_post_combine_scalar_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec>`** (256) — tc = blockIdx.x; t/c; pdl_wait; inj; sh_g; по d (+= 256): blk (FromSlots: сумma по слотам, round bf16; иначе f32/bf16); HasShared → round(sh_g·shared + blk); res = hc_state; val = inj·blk + res (+ cvec); h_new; hc_state[d] = h_new; WithNorm → ss; редукция → hc_norm_out = v·inv_rms·w[c·hidden + d]; pdl_trigger.
- **`launch_hc_post_combine_vec8<...>`** — grid = tokens·(hc_count/StreamsPerCta); pdl_launch.
- **`launch_hc_post_combine<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec> → bool`** — grid = tokens·hc_count; use_pdl = tokens ≤ 16 && pdl_device_enabled; aligned = 16-байты по ролям; hidden ∈ (0, 2048] && % 8 == 0 && aligned → emit_q8 = WithNorm && q8 && hidden % 256 == 0; FromSlots: hc_count == 4 && tokens ≥ 128 → StreamsPerCta = 4; ≥ 64 → 2; иначе (не FromSlots) tokens ≥ 64 → EvictHcState = true, StreamsPerCta = 1; иначе StreamsPerCta = 1; иначе scalar-ядро; return emit_q8.
- **`dispatch_hc_post_combine<HasShared, BlockIsF32, FromSlots> → bool`** — cvec/with_norm комбинаторика → launch_hc_post_combine.
- **`q_extract_rmsnorm_kernel`** (256) — grid = tokens·q_heads; src_off = th·2·head_dim; head_dim ≤ 256 → один проход; иначе стридовый.
- **`split_cols_kernel<VecT>` / `split_qkv_kernel<VecT>`** (256) — поэлементное разбиение строки [width_a | width_b] / [q | k | v].
- **`select_row_bf16_kernel` / `select_last_row_bf16_kernel`** (256) — выбор строки (последняя активная: active = *active_rows_dev ?: max_rows; row = clamp(active − 1)).
- **`compact_rows_u16_kernel` / `compact_batch_rows_u16_kernel`** (256) — compaction по TreeCommit.path (i ≥ 1; src != i → buf[dst] = buf[src]; #pragma unroll 1 против спекулятивных записей ptxas sm_120).
- **`qsa_qkv_prep_bf16_kernel`** (256) — grid = tokens·total_slots; blk → token/slot; map_kv_ptok-лямбда (kv_pos → block_tables[lp] << 4 | sub); V-головы: direct_kv (fp8/int8/bf16 store) или v_out; Q/K: src/dst/norm_w/post_scale по типу головы; delta = tree_depth_dev ? depth : token; pos = pos_dev[0] + delta или pos0 + delta; rmsnorm_neox_rope_head; pdl_trigger.
- **`qsa_qkv_prep_bf16_hd128_warp_kernel<k_apply_rope>`** (128 = 4 варпа) — head_slot = blockIdx.x·4 + warp; V: store_head (bf16/fp8/i8); Q/K: warp_reduce_sum ss (4 значения на лэйн), inv_rms (fallback amax), norm wlo/whi, rope (interleaved: pair0 = lane, pair1 = lane + 32; NeoX: pair0 = 2·lane, pair1 = 2·lane + 1), store_head.
- **`gdn_compute_gates_strided_kernel`** (256) — idx → t/h; neg_a = a_is_neg_exp ? a_log[h] : −expf(a_log[h]); g = neg_a·softplus(ba[row + v_heads + h] + dt_bias[h]); beta = sigmoid(ba[row + h]).
- **`scale_unpad_vec4_multirow_kernel<SrcT, BlockThreads, RowsPerThread>`** — cols4-блоки; cs = col_scales float4; r0 = blockIdx.y·RowsPerThread; v (bf16x4 или int4→float4); dst = v·rs·cs.
- **`launch_scale_unpad_multirow`** — grid (ceil(cols4/BlockThreads), ceil(rows/RowsPerThread)).
- **`scale_unpad_kernel<SrcT>`** — поэлементно.
- **`launch_scale_unpad<SrcT>(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols, err, stream)`** — CHECK; выровненный путь (cols/ld % 4 == 0, 8/16-байтное выравнивание): rows ≥ 16 → cols4 ≤ 64 → (64, 2); ≤ 96 → (96, 2); ≤ 128 → (128, 4); иначе (256, 4); rows < 16 → (256, 1); иначе scalar.
- **`qsa_qkv_prep_slots_kernel`** (256) — grid = max_rows·total_slots; row_idx/slot; tid 0: find_slot_row → s_pos = seq_tokens + rope_delta + pos_off (pos_off = slot_trees.depth[dt] или dt); direct_kv: s_kv_sub/s_phys_page из block_tables[slot_id·max_pages + lp]; s_pos < 0 → pdl_launch_dependents + return; V-головы → store в page (fp8/int8/bf16) или v_out; Q/K → slot_rmsnorm_neox_rope с dst_data/dst_aux/dst_fmt; pdl_launch_dependents.
- **`imrope_neox_bf16_kernel`** (256) — grid (tokens, ceil(total_heads·half_dim/256)); head/pair; pos = mrope_thw[token·3 + pair % 3]; rope_sincos; vec = q или k; поворот пары (pair, pair + half_dim).
- **`mtp_concat_eh_kernel<VecT>`** (256) — idx → row/d; t = row/hc_count; out[row·2w + d] = e_norm[t·w + d]; out[... + w + d] = h_norm[idx]; pdl_wait/trigger.
- **`mask_inactive_router_rows_kernel`** (256) — idx → row; active = *active_rows_dev; row ≥ active → top_idx = −1, top_wts = 0; pdl.
- **`copy_strided_bf16_kernel`** (256) — idx → r/c; dst[r·dst_stride + c] = src[r·src_stride + c]; pdl_wait_fenced/launch_dependents.
- **`apply_solo_step_args_kernel`** (32) — tid 0: dev_pos[0..1] = verify_pos; dev_ple_prev[0..n) = ple_prev (n = min(count, cap, k_max_ple_ngram)); pdl.
- **`solo_compute_sorted_topk_probs(vals, k, temperature, top_p, min_p, softcap, probs)`** (device) — inv_t = 1/max(temp, 1e-6); inv_sc; zmax = transform_logit(vals[0], ...); min_z = min_p > 0 ? min(zmax + log(min_p), zmax) (min_p ≥ 1 → zmax) : −inf; z_i = transform_logit(vals[i]); w = (i == 0 || z ≥ min_z) ? exp(z − zmax) : 0; нормализация (sum > 0 иначе probs[0] = 1); top_p ∈ (0, 1): cdf-обрезка (keep i == 0 || (p > 0 && cdf < top_p)); renorm kept.
- **`solo_sample_cdf_topk(ids, probs, k, u) → int32`** (device) — cdf-проход по валидным id (≥ 0, != 0x7FFFFFFF); cdf > u → id; иначе last_valid.
- **`verify_accept_tree_topk_dev_kernel`** (32, только thread 0) — smem probs[k_max_pruned_topk]; eff_k = effective_top_k(top_k, row_stride); цикл: probs = solo_compute_sorted_topk_probs; u = random_bits(seed, counter + accepted, 0x544F504B)·2⁻²⁴; pred = solo_sample_cdf_topk; emitted[accepted] = pred; cm = child_mask[cur] & prefix_bitmask(n_nodes); поиск ребёнка с token == pred; нет/accepted + 1 ≥ n_nodes → accept{accepted, next = pred}, commit{count = accepted + 1}; иначе path[accepted] = next_c; cur = next_c.
- **`zero_inactive_rows_bf16_kernel`** (256) — row = blockIdx.x; active = любой слот покрывает row; !active → обнуление строки (uint4 или поэлементно); pdl.
- **`mtp_gather_slot_hc_vec8_kernel` / `mtp_gather_slot_hc_scalar_kernel`** (256) — b = blockIdx.y; sid = slot_ids[b]; sid < 0 → ноль; иначе pool[sid·hc_dim + col].
- **`mtp_gather_step_tokens_kernel` / `mtp_scatter_draft_step_tokens_kernel`** (64) — out[b] = mat[b·stride + step] / mat[b·stride + dst_step] = step_toks[b].
- **`mtp_sample_batch_step_tokens_kernel`** (32) — b = blockIdx.x; temp ≤ 0 → row_ids[0]; иначе val/cid по lane; u = random_bits(seed, step_idx, 0x53504152)·2⁻²⁴ (lane 0, shfl); warp_sample_sparse_topk → chosen; lane 0 → mat[b·stride + step_idx].
- **`patch_batch_draft_tokens_kernel`** (32) — src_tokens = *src_tokens_ptr_dev; stride = *src_stride_dev; по слотам b (src_idx ≥ 0, slot_id ≥ 0, draft_tokens > 0): draft_base = offset_rows − b; по j (lane-стрйд 32): tok = src_row[j]; batch_tokens[offset_rows + 1 + j] = tok (< max_rows); sampler_draft_tokens[draft_base + j] = tok.
- **`patch_batch_tree_specs_kernel`** (32) — по слотам: копия TreeSpec (uint4-векторами); lane 0: n_nodes = clamp(num_nodes, 1, min(1 + draft_tokens, k_max_tree_nodes)); keep_mask = prefix_bitmask(n_nodes); child_mask/attn_mask &= keep_mask; max_depth; tokens[0] = batch_tokens[offset_rows]; tokens[j] → batch_tokens[offset_rows + j].

### Публичные функции
- **`grouped_rms_norm_bf16(x, w, out, tokens, groups, group_dim, eps, stream, q8_qs, q8_ds) → bool`** — tokens ≤ 0 → false; grid = tokens·groups; use_pdl = tokens ≤ 16; vec8-путь (group_dim ≤ 2048, % 8, 16-байты) + emit_q8 (group_dim % 32 == 0) → true; иначе scalar → false.
- **`hc_post_combine(...) → bool`** — tokens ≤ 0 → false; has_shared/block_is_f32/with_norm; CHECK block output + shared_gate_logit; dispatch_hc_post_combine<HasShared, BlockIsF32> (f32 без shared → CHECK).
- **`hc_post_combine_moe_slots(...) → bool`** — CHECK moe slot inputs; dispatch<HasShared, true, true> со slot_idx/top_k/experts.
- **`q_extract_rmsnorm(qg, q_norm_w, q_out, tokens, q_heads, head_dim, eps, stream)`** — grid = tokens·q_heads; kernel<<<256>>>.
- **`split_cols_bf16(src, dst_a, dst_b, tokens, cols_a, cols_b, stream)`** — выровненный → Bf16x8-путь; иначе scalar.
- **`split_qkv_bf16(src, dst_q, dst_k, dst_v, tokens, cols_q, cols_k, cols_v, stream)`** — аналогично.
- **`select_row_bf16(src, row_idx, cols, dst, stream)`**; **`select_last_row_bf16(src, active_rows_dev, max_rows, cols, dst, stream)`** (CHECK src/dst).
- **`compact_rows_u16(buf, row_elems, commit_dev, stream)`**; **`compact_batch_rows_u16(bufs_dev, num_bufs, row_elems, commit_dev, stream)`** (grid.y = num_bufs).
- **`apply_imrope_neox_bf16(q, k, mrope_thw, tokens, q_heads, kv_heads, head_dim, rotary_dim, rope_theta, stream)`** — CHECK; neg_2_log2_theta_over_d = −2·log2(theta)/rotary_dim; grid (tokens, ceil(total_heads·half/256)).
- **`mtp_concat_eh_bf16(e_norm, h_norm, out, tokens, hidden, hc_count, stream)`** — CHECK; use_pdl = tokens ≤ 16; Bf16x8 или scalar.
- **`qsa_qkv_prep_bf16(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out, k_out, v_out, tokens, q_heads, kv_heads, head_dim, rotary_dim, eps, rope_theta, pos0, pos_dev, apply_rope, stream, tree_depth_dev, kv_store, q_scale, rope_kind, q_head_stride)`** — CHECK (non-null, direct kv формат, head_dim ≤ 256, rotary чётный, rope_theta > 1); need_v = direct_kv || (v_out && v_src && v_out != v_src); total_slots = q_heads + kv_heads + (need_v ? kv_heads : 0); do_rope = apply_rope && rotary > 0; eff_q_head_stride = q_head_stride > 0 ?: 2·head_dim; interleaved_rope = rope_kind == interleaved; use_hd128_warp = head_dim == 128 && (!do_rope || rotary == 128) && все 8-байтные выравнивания → warp-ядро (grid = ceil(total_head_slots/4), 128 потоков, k_apply_rope); иначе qsa_qkv_prep_bf16_kernel (grid = tokens·total_slots, 256).
- **`gdn_compute_gates_strided(ba, ba_row_stride, a_log, dt_bias, tokens, v_heads, g_out, beta_out, stream, a_is_neg_exp)`** — CHECK; grid = ceil(tokens·v_heads/256).
- **`scale_bf16_unpad(...)`** — launch_scale_unpad<__nv_bfloat16>.
- **`mask_inactive_router_rows(top_idx, top_wts, tokens, top_k, active_rows_dev, stream)`** — CHECK; pdl_launch.
- **`qsa_qkv_prep_slots_bf16(qg, ..., slots_dev, bucket_slots, max_rows, q_heads, kv_heads, head_dim, rotary_dim, eps, rope_theta, apply_rope, stream, kv_store, slot_trees_dev, slot_rope_deltas_dev, q_scale, rope_kind, q_head_stride)`** — bucket_slots/max_rows ≤ 0 → return; direct kv → CHECK block_tables + max_pages + формат; дефолтные page strides (gqa_k_bytes/gqa_aux_bytes); total_slots = q_heads + 2·kv_heads; grid = max_rows·total_slots; qsa_qkv_prep_slots_kernel.
- **`copy_strided_bf16(src, src_row_stride, dst, dst_row_stride, rows, cols, stream)`** — CHECK strides ≥ cols; pdl_launch.
- **`zero_inactive_rows_bf16(rows_bf16, slots_dev, bucket_slots, batch_rows, cols, stream)`** — CHECK; grid = batch_rows.
- **`apply_solo_step_args(args_dev, dev_pos, dev_ple_prev, ple_prev_cap, stream)`** — CHECK args; kernel<<<1, 32>>>.
- **`verify_accept_tree_topk_dev(topk_ids, topk_vals, top_k, tree_spec_dev, args_dev, accept_out, commit_out, emitted_out, stream)`** — CHECK (top_k ∈ (0, k_max_pruned_topk]); kernel<<<1, 32>>>.
- **`patch_batch_draft_tokens(batch_tokens, sampler_draft_tokens, slots_dev, bucket_slots, src_tokens_ptr_dev, src_stride_dev, src_slot_idx_dev, max_rows, stream)`** — CHECK; kernel<<<1, 32>>>.
- **`patch_batch_tree_specs(batch_tokens, dst_trees_dev, slots_dev, bucket_slots, src_trees_ptr_dev, src_slot_idx_dev, max_rows, stream)`** — CHECK; kernel<<<1, 32>>>.
- **`mtp_gather_slot_hc(pool, slot_ids_dev, exec_slots, hc_dim, out, stream)`** — CHECK; vec8 (hc_dim % 8 == 0, 16-байты) или scalar; grid (ceil(dim/256), exec_slots).
- **`mtp_gather_step_tokens(draft_tokens_mat, exec_slots, stride, src_step, out_step_toks, stream)`** — CHECK src_step ∈ [0, stride); kernel<<<ceil(exec/64), 64>>>.
- **`mtp_scatter_draft_step_tokens(step_toks, exec_slots, stride, dst_step, draft_tokens_mat, stream)`** — аналогично.
- **`mtp_sample_batch_step_tokens(cand_ids, cand_logits, exec_slots, k_elems, temp_dev, top_k_dev, top_p_dev, seed_dev, step_idx, stride, draft_tokens_mat, stream)`** — CHECK (k_elems ∈ [1, 32], step_idx ∈ [0, stride)); kernel<<<exec_slots, 32>>>.

## src/models/common/kv_lifecycle.cpp (562 строк)

Реализация KV-лайфсайкла. `seppia::model`. Зависит от kv_lifecycle.h, core/{check,math,perf}, cuda/check, seppia/draft.h.

### Внутреннее (анонимный неймспейс)
- **`byte_add(void* base, idx, stride_bytes)` / `byte_add_const(...)`** — арифметика std::byte* по индексу страницы.
- **`run_paged_kv_elastic(kv, target_pages, min_target_pages, is_grow, release_to_driver, args) → ElasticVmmResult`** — kv_res = resident.is_active(); is_initial = is_grow && mapped_pages == 0; planes = kv.collect_vmm_planes(); any_fallback = любая heap->is_fallback(); ElasticVmmContext (kv_planes, reservoir, moe_bank/spill_moe = null если kv_res, model, drafter, kv_generation = &kv.generation (если model), stream, aux_sync_streams, vram_floor_bytes, retry_vram_floor_bytes, elastic_headroom_bytes, init_mapped_pages = max(1, ...), max_pages = max(1, ...), current_mapped_pages = prev_pages, min_target_pages, is_initial_map, is_wddm, release_to_driver, invalidate_before_remap = any_fallback && model, log_prefix); elastic_vmm_grow/shrink; kv_res && is_grow && mapped вырос → resident.ensure_pages(новое); catch admission::Exhausted → откат shrink к prev_pages (rb: current_mapped_pages = res.mapped_pages, init_mapped_pages = max(1, prev_pages), model/kv_generation = null, invalidate = false) и возврат {prev_pages, prev_moe_slots ×2, graphs_invalidated, oom_clamped = true}; kv.mapped_pages = res.mapped_pages; kv.mapped_ctx = min(max_ctx, mapped·page_tokens).

### PagedKv
- **`collect_vmm_planes()`** — reserve layers·(kv_res ? 1 : 4); по слоям: без resident — k/v/aux-planes (heap, ptr, page_bytes если > 0); index-plane всегда.
- **`is_moe_degraded(args)`** — resident активен → false; spill_moe != null && !is_fallback_vmm → any layer live_slots < max_slots; иначе moe_cache && is_degraded.
- **`grow_pages(target, min_target, args)`** — num_layers ≤ 0 → clamp [0, max_pages], mapped_pages = max(...), mapped_ctx; иначе clamp [max(1, init_mapped_pages), max_pages]; clamped ≤ mapped && !degraded → no-op результат; иначе run_paged_kv_elastic(is_grow = true, release = false).
- **`shrink_pages(target, release_to_driver, args)`** — симметрично: clamp [max(1, init), max]; clamped ≥ mapped && !degraded → no-op; иначе run_paged_kv_elastic(is_grow = false).
- **`clamp_max_ctx(new_max_ctx_tokens)`** — ≤ 0 или ≥ max_ctx → no-op; max_ctx = new; max_pages = min(max_pages, ceil_div(max_ctx, page_tokens)); mapped_pages/mapped_ctx/init_mapped_pages/init_mapped_ctx поджаты.
- **`copy_kv_pages(dst_pages, src_pages, stream)`** — CHECK размеры равны; CHECK page_id ∈ [0, mapped_pages); resident активен → resident.copy_pages; по парам: dst != src → по слоям cudaMemcpyAsync D2D для k/v/aux (без resident) и index (всегда), byte_add по page_bytes.
- **`describe_kv_segments(page_ids, phys_seal_slot, plan)`** — по слоям append_coalesced_plane_segments для k/v/aux (без resident) и index; sealed-формат + seal-слот ≥ 0 → push sink-слотов (k/v) и win-слотов (k/v) по slot-stride.
- **`reset_seal_slot(phys_slot, stream)`** — sealed + slot ≥ 0 → cudaMemsetAsync(0) sink k/v и win k/v по слоям.
- **`copy_seal_slot(dst, src, stream)`** — sealed + оба ≥ 0 + dst != src → cudaMemcpyAsync D2D sink k/v, win k/v.
- **`kv_memory_stats(extra_committed, extra_reserved)`** — accumulate по k/v/aux/index heap: mapped_bytes/reserved_bytes.
- **`invalidate_kv_pages(page_ids, stream)`** — resident активен → resident.invalidate_pages.
- **`host_kv_pages_bytes(page_ids)`** — resident ? resident.host_pages_bytes : 0.
- **`pack_host_kv_pages` / `unpack_host_kv_pages`** — делегирование resident.pack/unpack_host_pages.
- **`kv_resident_stats()`** — не активен → {}; иначе cached_stats → KvResidentRuntimeStats{is_active, resident_pages, hits, misses, hit_pct}.

### KvSlots
- **`~KvSlots`** — drain_uploads.
- **move-ctor / move-assign** — std::exchange всех полей; assign сначала drain_uploads.
- **`drain_uploads()`** — для каждого ring-слота i: h2d_in_flight && h2d_done → cuda::drain_teardown; сброс флага.
- **`ensure_staging_capacity(min_pages)`** — capacity достаточна и ring-указатели валидны → true; иначе drain; per_ring = align_up(min_pages·4, 64); cuda::try_pin(per_ring·2) — нет → false; staging_ring_[0/1] = base / base + per_ring; staging_cap_ = per_ring/4; события созданы; ring_slot_ = 0.
- **`init(max_slots_in, checkpoint_slots_in, max_pages_per_slot_in, dev_block_tables_in)`** — drain; поля; host_slot_pages.assign(max_slots, {}); host_slot_pos.assign(total, 0); ensure_staging_capacity(max_pages_per_slot).
- **`set_slot_pages(slot_id, page_ids, stream)`** — CHECK slot_id ∈ [0, max_slots), size ≤ max_pages_per_slot; host_slot_pages[slot] = page_ids; пусто/net → return; staging-путь: idx = ring_slot_, ring ^= 1; if h2d_in_flight[idx] → sync_stage(h2d_done[idx]) + сброс; memcpy в staged; cudaMemcpyAsync H2D; record; in_flight = true; иначе perf note "pageable_h2d" + pageable cudaMemcpyAsync.
- **`record_page(slot_id, logical_page, phys_page)`** — границы; host_slot_pages[slot][logical] = phys (resize при необходимости).
- **`clear_slot(slot_id)`** — clear страниц + pos = 0.
- **`copy_slot_meta(dst, src)`** — pos и страницы.
- **`resolve_phys_slot(ref)`** — checkpoint → CHECK id ∈ [0, checkpoint_slots), return max_slots + id; иначе CHECK id ∈ [0, max_slots), return id.

### Прочее
- **`wake_heap_from_ram(weight_heap, stream)`** — не parked → true; иначе restore_from_host.
- **`sample_slot_logits(sampler, slot_id, max_slots, batch_logits_dev, batch_logits_rows, fallback_logits_dev, vocab_size, sampling, bitmask_host, bitmask_stride_words, stream)`** — CHECK slot; logits_ptr = batch-строка slot_id (если batch != null и slot < rows) иначе fallback; CHECK non-null; sampler.sample_single_logits(..., vocab_size, ...).
- **`sample_logits_row(..., logits_stride_elems, row_idx, ...)`** — base = logits ?: fallback; stride = logits_stride_elems > 0 ?: vocab; CHECK base/row/stride; ptr = base + row·stride; sample_single_logits(..., stride, ...).
- **`set_slot_modifiers(sampler, slot_id, sampling, history_tokens, stream)`** — инициализирован → set_slot_modifiers.
- **`copy_logits_to_host(logits_dev, out_host, min_vocab_size, stream)`** — пусто → return; CHECK; cudaMemcpyAsync D2H + cuda::sync_download.

## src/models/common/kv_lifecycle.h (217 строк)

Объявления KV-лайфсайкла. `seppia::model`. Зависит от cuda/{buffer,dma,heap,stream,vmm}, kernels/attn/attn.h, models/common/{elastic,kv_resident,model,sampler,spill_moe}, seppia/{draft,kv,types}. Forward-decl `seppia::draft::Drafter`.

### Структуры
- **`ElasticKvArgs`** (не polymorphic) — {MoeCache* moe_cache; models::SpillMoe* spill_moe; models::Model* model; draft::Drafter* drafter; Stream stream; span<const Stream> aux_sync_streams; size_t vram_floor_bytes; optional<size_t> retry_vram_floor_bytes; size_t elastic_headroom_bytes; bool is_wddm; const char* log_prefix = "kv"}.
- **`PagedKv`** (не polymorphic) — {kv::Format format = bf16; int page_tokens = k_kv_page_tokens, num_layers, max_ctx, init_mapped_ctx, mapped_ctx, max_pages, init_mapped_pages, mapped_pages; uint32 generation; size_t k/v/aux/index_page_bytes; cuda::VmmReservoir reservoir; vector<Heap> k/v/aux/index_heaps; vector<void*> k/v/aux/index_ptrs; vector<void*> k/v_sink_ptrs; size_t sink_slot_stride_bytes, win_slot_stride_bytes; KvResident resident}. Методы: collect_vmm_planes, is_moe_degraded, grow_pages, shrink_pages, clamp_max_ctx, copy_kv_pages, describe_kv_segments, reset_seal_slot, copy_seal_slot, kv_memory_stats, invalidate_kv_pages, host_kv_pages_bytes, pack/unpack_host_kv_pages, kv_resident_stats.
- **`KvSlots`** (не polymorphic) — {int max_slots, checkpoint_slots, max_pages_per_slot; int32* dev_block_tables; vector<vector<int32>> host_slot_pages; vector<int> host_slot_pos}. Приватно: ensure_staging_capacity(min_pages); PinnedHost staging_buf_; array<int32*, 2> staging_ring_; int staging_cap_, ring_slot_; array<Event, 2> h2d_done_; array<bool, 2> h2d_in_flight_. Методы: init, set_slot_pages, record_page, clear_slot, copy_slot_meta, resolve_phys_slot, drain_uploads.

### Шаблоны
- **`reset_slot_lifecycle<FlushDeferredFn, FamilyResetFn>(kv*, slots, sampler, slot_id, stream, flush_deferred, family_reset)`** — flush_deferred(stream); slot вне [0, max_slots + checkpoint_slots) → return; kv → reset_seal_slot; family_reset(slot, stream); slots.clear_slot; slot < max_slots && sampler.is_initialized → sampler.reset_slot.Перегрузка для `PagedKv&`.
- **`sleep_heap_to_ram<FlushDeferredFn, ClearCachesFn>(weight_heap, ram_floor_bytes, stream, flush_deferred, clear_caches) → bool`** — flush + clear_caches; !can_park_to_host → false; park_to_host(stream, ram_floor).
- **`wake_heap_from_ram(heap, stream)`** (объявление).
- **`clear_runtime_caches<ClearGraphsFn, ReleaseVisionFn, ExtraClearFn>(clear_graphs, release_vision, drafter, extra_clear = null)`** — clear_graphs; release_vision; extra_clear (если не null); drafter → clear_caches.

### Функции (объявления)
- `sample_slot_logits(...)`, `sample_logits_row(...)`, `set_slot_modifiers(...)`, `copy_logits_to_host(...)` — см. .cpp.

## src/models/common/kv_mirror.cpp (241 строка)

Зеркалирование host-slabs KV. `seppia::model`. Зависит от kv_mirror.h, core/{check,checked,math}.

### Функции
- **`plan_kv_mirror_layout(max_pages, planes, slab_pages, plane_align_bytes) → KvMirrorLayout`** — CHECK slab_pages > 0, max_pages > 0, plane_align — степень двойки, planes не пусто; max_slabs = vram::kv_resident_slab_count(max_pages, slab_pages); по каждому слою: CHECK k_stride > 0, sparse_block_tokens ≥ 0; layout {k/v/aux strides, sparse_block_tokens}; cursor = round_up(cursor, align); k_slab_offset = cursor; cursor += slab_pages·k_stride; то же для v (если v_stride > 0) и aux; slab_bytes = round_up(cursor, align); CHECK > 0.
- **`KvMirror(max_pages, planes, slab_pages, plane_align)`** — layout_ = plan_kv_mirror_layout(...).
- **move-ctor / move-assign** — перенос layout_/sync_/slabs_/device_addrs_; sync_ восстанавливается если null.
- **`admit_grow(target_pages) → KvSlabGrowPlan`** — CHECK sync_ != null (не moved-from), target ∈ [0, max_pages]; 0 → пустой план; unique_lock; cv.wait(!growing); need_slabs = ceil_div(target, slab_pages); have ≤ need → {have, 0, slab_bytes}; иначе growing = true; {have, need − have, slab_bytes}.
- **`commit_grow(added)`** — CHECK sync_; GrowReleaseGuard (RAII: growing = false + notify_all); валидация каждого слага (host_ptr, device_addr, bytes ≥ slab_bytes) → runtime_error; lock: CHECK growing; next_count ≤ max_slabs; reserve; push slabs + device_addrs; growing = false; guard.active = false; notify_all.
- **`rollback_grow()`** — lock; growing = false; notify_all.
- **`reset()`** — lock; clear slabs/device_addrs; growing = false; notify_all.
- **`layer_layout(layer)`** — CHECK границы; layers[layer].
- **`slab_count()` / `mapped_pages()` / `total_pinned_bytes()` / `device_addrs_snapshot()`** — под lock'ом; mapped_pages = min(slabs·slab_pages, max_pages).
- **`host_plane_ptr(layer, hpid, kind)`** — CHECK sync_; v/aux при нулевом stride → null; CHECK hpid ∈ [0, max_pages); s_idx = slab_index(hpid); p_in_slab; lock; CHECK s_idx ∈ [0, slabs); base + offset + p·stride по kind.
- **`host_k_ptr` / `host_v_ptr` / `host_aux_ptr`** — обёртки над host_plane_ptr.

## src/models/common/kv_mirror.h (123 строки)

Типы зеркала KV. `seppia::model`. Зависит от seppia/memory_cost.h.

- Константы: **`k_kv_resident_slab_pages = vram::k_kv_resident_slab_pages`**; **`k_kv_resident_plane_align_bytes = vram::k_kv_resident_plane_align_bytes`**.
- **`KvResidentPlaneSpec`** (trivially copyable) — {size_t k/v/aux_page_stride_bytes; int sparse_block_tokens}.
- **`KvResidentLayerLayout`** (trivially copyable) — {k/v/aux_page_stride_bytes; k/v/aux_slab_offset_bytes; int sparse_block_tokens}; **`page_bytes() = k + v + aux strides`**.
- **`KvMirrorLayout`** — {int slab_pages = k_kv_resident_slab_pages, max_pages, max_slabs; size_t slab_bytes; vector<KvResidentLayerLayout> layers}.
- **`KvSlab`** (trivially copyable) — {byte* host_ptr; uint64 device_addr; size_t bytes}.
- **`KvSlabGrowPlan`** (trivially copyable) — {int start_slab, new_slabs; size_t slab_bytes}.
- **`plan_kv_mirror_layout(max_pages, planes, slab_pages = k_kv_resident_slab_pages, plane_align_bytes = k_kv_resident_plane_align_bytes) → KvMirrorLayout`**.
- **`class KvMirror`** — ctor(max_pages, planes, slab_pages, plane_align); copy deleted; move noexcept; [[nodiscard]] admit_grow(target_pages); commit_grow(span<const KvSlab>); rollback_grow; reset; геттеры slab_pages/max_pages/max_slabs/slab_bytes/layer_layout(layer); slab_index(hpid) = hpid / slab_pages; page_in_slab(hpid) = hpid % slab_pages; slab_count/mapped_pages/total_pinned_bytes/device_addrs_snapshot; host_k_ptr/host_v_ptr/host_aux_ptr(layer, hpid). Приватно: enum PlaneKind {k, v, aux}; struct SyncState {mutex mu; condition_variable cv; bool growing}; host_plane_ptr(layer, hpid, kind); поля layout_, unique_ptr<SyncState> sync_, vector<KvSlab> slabs_, vector<uint64> device_addrs_.

## src/models/common/kv_resident.cpp (1144 строки)

Реализация resident-KV (KV на host-RAM с pinned/mapped slabs и sparse-доступом). `seppia::model`. Зависит от kv_resident.h, mem/admission, core/{bump,check,math,os,perf}, cuda/{probe,check}, weights/layout, seppia/vram.

### Внутреннее (анонимный неймспейс)
- **`bump_off(Bump&, bytes)`** — weights::bump_offset(b, bytes, k_align_bytes).
- **`build_copy_runs(lay, vram_k/v/v_aux, out KvResidentCopy)`** — по каждому ненулевому stride+ptr: run {vram_base, vram_page_stride, host_slab_offset, host_page_stride, copy_bytes}.
- **`build_stage_runs(lay, vram_k/v/aux, stage_k/v/aux, out KvResidentStagePrefill)`** — аналогично + stage_base/stage_page_stride.

### KvResident
- **`~KvResident`** — release.
- **`release()`** — NothrowDeviceGuard; drain_teardown для chunks_h2d_ev_/stats_ev_/plan_ev_/stage_ready_ev_[2]/d2h_done_ev_[2]/copy_stream_; сброс всех pending-флагов, maps_, stage_views_, device-указателей, арен, mirror_.reset(), slabs_, staging-буферов; active_ = false; счётчики.
- **`init(cfg, compute_stream)`** — release; Rollback-guard (dtor → release); CHECK num_layers > 0, max_pages > 0, page_tokens > 0, resident_pages ≥ k_kv_resident_min_pages_floor, planes.size() == num_layers; min_res = kv_resident_min_resident_pages(max_active_slots, max_selected_blocks_per_row) → CHECK; min_misses = kv_resident_min_max_misses(max_step_rows, max_selected_blocks, resident_pages); max_misses = min(resident_pages, max(floor, min_misses)); поля; sparse_block_tokens per-layer: CHECK sbt > 0 && page_tokens % sbt == 0; headroom_bytes_ = cfg ?: os::host_pin_headroom_bytes(); layout = plan_kv_mirror_layout(...); Bump-разметка map_arena_: per-layer {page_table max_pages·4, slot_to_hpid resident_pages·4, used_bits ceil_div(resident,32)·4, slot_pin_epoch resident·4, miss_hpids max_misses·4, miss_vslots max_misses·4, counters align}; + d_chunks max_slabs·8, inv k_inv_stage_cap·4, slot k_solo_slot_ring·sizeof(SlotInput), identity_bt prefill_stage_pages·4, plan (k_kv_resident_max_plan_spans + 1)·4; map_arena_.resize; maps_[f] = KvResidentMap{... counters: clock_hand +0, step_epoch +4, miss_count +8, overflow_flag +12, hit_count +16, miss_total +24, overflow_total +32}; d_chunks_dev_/inv_dev_/slot_dev_/identity_bt_dev_/plan_dev_; cudaMemsetAsync d_chunks 0; stage_arena_: per buf b ∈ {0,1} sk/sv/sa offsets (max strides × prefill_stage_pages); stage_views_[b]; pin_required lambda (try_pin, иначе admission::Exhausted pin): d_chunks_stage_, inv_stage_, slot_stage_, stats_stage_ (num_layers·3·8), plan_stage_; copy_stream_ = OwnedStream::create; cudaGetDevice; события stage_ready_ev_[2], d2h_done_ev_[2], chunks_h2d_ev_, stats_ev_, plan_ev_; identity_bt i = 0..sp → cudaMemcpyAsync H2D + sync_setup; slabs_.reserve(max_slabs); mirror_ = KvMirror(...); init_pages = clamp(initial ?: 1, 1, max_pages); grow_slabs_locked(init_pages); CHECK device_addrs == slab_count; active_ = true; reset_maps; rollback.self = null.
- **`publish_device_addrs(start_slab, addrs, stream)`** — пусто → return; DeviceGuard; chunks_h2d_pending → sync_stage(chunks_h2d_ev_); memcpy addrs в d_chunks_stage_ + start_slab; StreamDrain(stream, device_); cudaMemcpyAsync H2D d_chunks_dev_ + start_slab; record chunks_h2d_ev_; pending = true; drain.disarm().
- **`grow_slabs_locked(target_pages, stream) → int`** — plan = mirror_.admit_grow(target); new_slabs == 0 → 0; staged_storage/descs/addrs; для каждого нового слага: fail_slab_index_ совпал → throw Exhausted(ram); avail_ram = cuda::available_ram_above_floor(headroom); < slab_bytes → throw Exhausted(ram); WSL → alloc_wsl_kv_slab иначе MappedHost(slab_bytes, headroom); reserve; publish_device_addrs; mirror_.commit_grow; перенос staged_storage в slabs_; catch(...) → NothrowDeviceGuard + drain chunks_h2d + mirror_.rollback_grow + throw; return new_slabs.
- **`uses_pinned_slabs()`** — все slabs PinnedHost.
- **`res_table(layer)`** — map(layer).page_table. **`map(layer)`** — CHECK active + границы.
- **`ensure_pages(target_pages, stream) → int`** — !active → 0; grow_slabs_locked(clamp(target, 1, max_pages)).
- **`reset_maps(stream)`** — !active → return; wait_d2h_on_compute; last_overflows_ = 0; по картам kv_resident_reset(m, stream).
- **`invalidate_pages(hpids, stream)`** — !active/пусто → return; wait_d2h_on_compute; чанками по k_inv_stage_cap: memcpy в inv_stage_; cudaMemcpyAsync H2D inv_dev_; по картам kv_resident_invalidate(m, inv_dev_, take, stream); если осталось — sync_setup.
- **`wait_d2h_on_compute(stream)`** — для bufs 0/1: d2h_pending_compute_[b] → d2h_done_ev_[b].wait(stream); флаг.
- **`drain_d2h_host()`** — d2h_pending_host_[b] → sync_stage(d2h_done_ev_[b]); сброс обоих флагов.
- **`layer_sparse_block_tokens(layer)`** — lay.sparse_block_tokens > 0 ?: sparse_block_tokens_.
- **`pack_view(layer) → KvResidentPackView`** — res_table/res_table_pages/host_chunks/host_slab_pages/offsets/strides из mirror_ + map.
- **`fill_pack_fields_impl<PackArgs>(layer, pk)`** — копирование полей pack_view в pk; обёртки fill_pack_fields для GqaPackKvPaged / GqaPackKvSlots.
- **`resolve_and_copy(layer, slots_dev, bucket_slots, block_tables, max_pages_per_slot, selected_blocks, top_blocks, read_only_verify, vram_k/v/aux, stream)`** — CHECK active; wait_d2h_on_compute; kv_resident_resolve({map, slots, block_tables, sbt, page_tokens, read_only_verify}, stream); KvResidentCopy{map, d_chunks, slab_pages} + build_copy_runs; kv_resident_copy(cp, stream).
- **`resolve_and_copy_solo(layer, pos0, tokens, block_table, max_pages, selected_blocks, top_blocks, read_only_verify, vram_k/v/aux, stream)`** — CHECK active && tokens > 0; ring_idx = solo_slot_ring_idx_; инкремент по модулю k_solo_slot_ring; slot_host = SlotInput{0, pos0, tokens − 1, 0}; cudaMemcpyAsync H2D в slot_dev_ + ring_idx; resolve_and_copy(..., slot_dst, 1, ...).
- **`flush_slab_slice_d2h(layer, buf_idx, stage_start, count, first_hpid)`** — по k/v/aux: cudaMemcpyAsync D2H из stage_views_[buf] в mirror_.host_*_ptr(layer, first_hpid), n·stride, на copy_stream_.
- **`start_prefill_stage(layer, first_page, num_pages, preserve_first_page, block_table_dev, host_slot_pages, vram_k/v/aux, stream, buf_idx_out) → KvResidentStageTarget`** — CHECK active, first_page ≥ 0, num_pages > 0, num_pages ≤ prefill_stage_pages_, last_page < host_slot_pages.size(); b = stage_buf_idx_ & 1; stage_buf_idx_ ^= 1; d2h_pending_compute_[b] → wait d2h_done_ev_[b]; preserve_first_page → wait_d2h_on_compute + KvResidentStagePrefill{hpids = block_table + first_page, num_pages = 1, res_table, reserved_max_pages, d_chunks, slab_pages} + build_stage_runs + kv_resident_stage_prefill; return target{sv.k/v/aux, identity_block_table, num_pages, page_tokens, sbt}.
- **`commit_prefill_stage(layer, first_page, num_pages, block_table_dev, host_slot_pages, stream, b)`** — kv_resident_invalidate(map, block_table + first_page, num_pages, stream); stage_ready_ev_[b].record(stream); stage_ready_ev_[b].wait(copy_stream_); по страницам: first_hpid = host_slot_pages[first_page + i]; slab_id = first_hpid / sp; run = длинна непрерывной последовательности (next_hpid == first + run && тот же slab); flush_slab_slice_d2h(layer, b, i, run, first_hpid); d2h_done_ev_[b].record(copy_stream_); pending-флаги; catch(...) → если ужеqueued: record d2h_done (если успешно — pending-флаги) иначе drain_teardown(copy_stream_) + cudaGetLastError; throw.
- **`prefill_pack_and_d2h(layer, fmt, shape, k, v, tokens, pos0, block_table_dev, host_slot_pages, vram_k/v/aux, stream)`** — CHECK active && tokens > 0; p_first = pos0/pt; p_last = (pos0 + tokens − 1)/pt; prefill_stage_and_d2h(layer, p_first, n_pages, (pos0 % pt) != 0, ...) с лямбдой: gqa_pack_kv_paged({format, k, v, tokens, pos0 % pt, identity block table, capacity, caches, strides, shape}, stream).
- **`transient_stage_cap_pages(layer, budget_bytes) → int`** — per_page = lay.page_bytes(); pad_overhead = 3·k_align_bytes; cap = (budget − overhead)/per_page; min(max_pages_).
- **`transient_stage_bytes(layer, num_pages)`** — Bump по k/v/aux strides.
- **`stage_prefill_into_scratch(layer, block_table_dev, num_pages, vram_k/v/aux, scratch_ptr, scratch_bytes, stream) → StageView`** — CHECK; Bump-офсеты k/v/aux; CHECK fits scratch; wait_d2h_on_compute; StageView из scratch; KvResidentStagePrefill + build_stage_runs + kv_resident_stage_prefill.
- **`stage_prefill_dense(layer, block_table_dev, num_pages, vram_k/v/aux, stream) → StageView`** — CHECK num_pages ≤ prefill_stage_pages_; wait_d2h; b = stage_buf_idx_ & 1; flip; sv = stage_views_[b]; stage_prefill.
- **`plan_sparse_prefill_spans(layer, pos0, num_rows, selected_blocks, top_blocks, max_pages, row_align, stream) → span<int32>`** — CHECK active/num_rows/top_blocks/selected; host_buf = plan_stage_; max_span_pages = min(resident_pages, map.max_misses); seq_pages = min(max_pages, ceil_div(pos0 + num_rows, page_tokens)); worst_pages = num_rows·(top_blocks + 2); seq_pages ≤ max_span || worst ≤ max_span → single span {1, num_rows}; иначе num_rows ≤ max_out CHECK; seq_pages > k_kv_resident_plan_max_pages → step = max(1, max_span/(top_blocks + 2)); счётные спаны; иначе kv_resident_plan_prefill_spans({...plan_dev_...}, stream); cudaMemcpyAsync D2H plan_dev_ → host_buf; plan_ev_.record; sync_stage(plan_ev_); num_spans = clamp(host_buf[0], 1, min(num_rows, max_out)).
- **`measure_prefill_stage(layer, c)`** — cap > 0 → alloc_ws(transient_stage_bytes(cap)) в scope.
- **`run_prefill(layer, pf, vram_k/v/aux, c, allow_transient_stage)`** — CHECK active && pf.block_table && !pf.pos_dev; q_dim = q_heads·head_dim; gate_rs; run_prefill_staged с лямбдой: spf = pf; q/out сдвиг на row_offset·q_dim; gate сдвиг; tokens = num_rows; pos0 = pf.pos0 + row_offset; kv_len = pos0 + row_offset + num_rows; caches из slice; linear_staged → block_table = null, strides = 0, res_table = null; иначе res_table из slice; dense_prefix → selected_blocks = null; иначе сдвиг selected_blocks; gqa_prefill(spf, c.stream).
- **`copy_pages(dst_pages, src_pages, stream)`** — CHECK размеры; !active/пусто → return; проверка границ dst/src; max_pid; drain_d2h_host; sync_download(compute_stream); ensure_pages(max_pid + 1); по слоям/страницам: memcpy k/v/aux host→host; invalidate_pages(dst).
- **`host_pages_bytes(page_ids)`** — sum layers·page_ids.size()·page_bytes.
- **`visit_host_page_slice<CopyFn>(page_ids, offset_bytes, len_bytes, copy_fn) → size_t`** — cursor/moved; visit_plane(ptr, stride): пересечение [cursor, cursor + stride) с [offset, offset + len) → copy_fn(ptr + (lo − cursor), moved, n); обход layers × page_ids × planes (k, v, aux).
- **`pack_host_pages(page_ids, offset_bytes, len_bytes, dst)`** — CHECK dst; visit_host_page_slice с memcpy в dst; CHECK written == len_bytes.
- **`unpack_host_pages(page_ids, offset_bytes, len_bytes, src, stream)`** — CHECK src; offset == 0 → ensure_pages(max_pid + 1); visit с memcpy из src; CHECK consumed == len_bytes.
- **`poll_stats(stream)`** — !active/пусто → return; stats_copy_pending_ → cudaEventQuery(stats_ev_) != success → return (cudaGetLastError); суммирование hits/misses/overflows по layers; cached_hits_/misses_.store(relaxed); overflows > last_overflows_ → perf note "kv_resident_overflow"; stats_copy_pending_ = false; затем по layers cudaMemcpyAsync D2D→host hit_count (3·u64) в stats_stage_; ошибка → partial: record stats_ev_ + pending, иначе drain_teardown; record stats_ev_; stats_copy_pending_ = true.
- **`cached_stats()`** — !active → {}; is_active = true; resident_pages; hits/misses из атомиков; hit_pct = total > 0 ? 100·hits/total : 100.

### seppia::models::detail
- **`default_try_pin_silent(bytes, headroom_bytes, error_out)`** — cuda::try_pin(bytes, headroom, error_out, null).

## src/models/common/kv_resident.h (419 строк)

Объявления resident-KV. `seppia::model`. Зависит от core/{check,math,perf}, cuda/{arena,buffer,stream}, kernels/attn/{gqa_qsa,kv_resident}, models/common/kv_mirror.h, nn/ctx.h, seppia/{kv,types}.

### Структуры
- **`KvResidentConfig`** — {int num_layers, max_pages, resident_pages, initial_pages, max_active_slots = 1, page_tokens = k_kv_resident_page_tokens, sparse_block_tokens = 4, max_selected_blocks_per_row = 512, max_step_rows = 16, prefill_stage_pages = 128; span<const KvResidentPlaneSpec> planes; size_t headroom_bytes}.
- **`KvResidentPackView`** (trivially copyable) — {const int32* res_table; int res_table_pages; const uint64* host_chunks; int host_slab_pages = k_kv_resident_slab_pages; size_t host_k/v/aux_slab_offset_bytes; int64 host_k/v/aux_page_stride_bytes}.
- **`KvResidentStageTarget`** (trivially copyable) — {void* k/v/aux; const int32* identity_block_table; int capacity_pages; int page_tokens; int sparse_block_tokens = 1}.
- **`KvResidentPrefillSlice`** (trivially copyable) — {int row_offset, num_rows; void* k/v/aux_cache; const int32* res_table; int res_table_pages; bool is_linear_staged, is_dense_prefix}.
- **`KvResidentStats`** — {bool is_active; int resident_pages; uint64 hits, misses; double hit_pct}.

### class KvResident
- **`k_transient_prefill_stage_budget_bytes = 64 MiB`** (static constexpr).
- copy/move deleted; dtor → release.
- Публичные: init(cfg, compute_stream); release; is_active; uses_pinned_slabs; slab_count; max_pages; page_tokens; layer_sparse_block_tokens(layer); res_table(layer); pack_view(layer); ensure_pages(target_pages, stream); reset_maps(stream); invalidate_pages(hpids, stream); wait_d2h_on_compute(stream); drain_d2h_host; fill_pack_fields(layer, GqaPackKvPaged/GqaPackKvSlots); resolve_and_copy(...); resolve_and_copy_solo(...); **`prefill_stage_and_d2h<PackFn>(layer, first_page, num_pages, preserve_first_page, block_table_dev, host_slot_pages, vram_k/v/aux, stream, pack_fn)`** — start_prefill_stage → pack_fn(target) → commit_prefill_stage; **`prefill_pack_and_d2h(...)`**; measure_prefill_stage(layer, c); **`run_prefill_staged<AttnFn>(layer, pos0, num_rows, kv_len, block_table_dev, max_pages, selected_blocks, top_blocks, budget_tokens, vram_k/v/aux, c, attn_fn, allow_transient_stage = true)`** — stage_cap = allow_transient ? transient_stage_cap_pages : 0; seq_pages ≤ stage_cap → scratch-стадия (alloc_ws) + attn_fn(linear staged slice); иначе sparse: dense_limit = use_sparse ? max(budget_tokens, top_blocks·sbt) : 0; dense_prefix = clamp(dense_limit − pos0, 0, num_rows); dense_prefix > 0 → dense_pages ≤ prefill_stage_pages → stage_prefill_dense + attn_fn(dense slice), иначе resolve_and_copy_solo + attn_fn(vram slice); хвост dense_prefix..num_rows чанками по k_kv_resident_max_plan_spans: plan_sparse_prefill_spans → по спанам resolve_and_copy_solo(sub_sel) + attn_fn; **`run_prefill(layer, pf, vram_k/v/aux, c, allow_transient_stage)`**; copy_pages; host_pages_bytes; pack_host_pages; unpack_host_pages; poll_stats(stream); cached_stats; set_fail_slab_index_for_test (test-hook).
- Приватно: struct StageView {void* k/v/aux; int capacity_pages}; k_inv_stage_cap = 2048; k_solo_slot_ring = 1024 (степень двойки); num_layers/map(layer)/grow_slabs_locked/publish_device_addrs/start_prefill_stage/commit_prefill_stage/fill_pack_fields_impl/visit_host_page_slice/transient_stage_cap_pages/transient_stage_bytes/stage_prefill_into_scratch/stage_prefill_dense/plan_sparse_prefill_spans/flush_slab_slice_d2h.
- Поля: active_, device_, max_pages_, resident_pages_, page_tokens_, sparse_block_tokens_ = 4, prefill_stage_pages_, headroom_bytes_, fail_slab_index_; vector<variant<MappedHost, PinnedHost>> slabs_; KvMirror mirror_; PinnedHost d_chunks_stage_/inv_stage_/slot_stage_/stats_stage_/plan_stage_; Arena map_arena_/stage_arena_; uint64* d_chunks_dev_; int32* inv_dev_; SlotInput* slot_dev_; int32* identity_bt_dev_; int32* plan_dev_; vector<KvResidentMap> maps_; StageView stage_views_[2]; OwnedStream copy_stream_; Event stage_ready_ev_[2]/d2h_done_ev_[2]/chunks_h2d_ev_/stats_ev_/plan_ev_; bool d2h_pending_compute_[2]/d2h_pending_host_[2]/chunks_h2d_pending_/stats_copy_pending_; int stage_buf_idx_, solo_slot_ring_idx_; atomic<uint64> cached_hits_/cached_misses_; uint64 last_overflows_.

### seppia::models::detail
- **`KvSlabStorage = variant<cuda::MappedHost, cuda::PinnedHost>`**.
- **`default_try_pin_silent(bytes, headroom_bytes, error_out) → optional<PinnedHost>`**.
- **`alloc_wsl_kv_slab<PinFn>(bytes, headroom_bytes, slabs, pin_fn) → KvSlab`** — pin_fn; pinned && is_pinned && device_ptr → KvSlab{data, device_ptr, bytes} + emplace в slabs; иначе MappedHost(bytes, headroom) + emplace + perf note "kv_resident_wsl_mapped_fallback".

## src/models/common/loader.cpp (2196 строк)

Реализация загрузчика весов. Два неймспейса: `seppia::model` (free-функции upload/quantize) и `seppia::models` (Loader). Зависит от loader.h, core/{check,convert,math,os}, cuda/check, mem/admission, weights/{tile_layout,layout,exl3,exl3_upload,nvfp4_reorder,qcache}, kernels/dense/dense.h, models/common/{adapter_stage,moe_lora}.h.

### seppia::model — внутреннее (анонимный неймспейс)
- **`validate_upload_parts(parts, total_rows, row_bytes, tag) → size_t`** — CHECK: parts не пусто; total_rows/row_bytes > 0; нет overflow total_rows·row_bytes; каждый part: info != null, (mapped || data) != null, rows ≥ 0, rows > 0 → info->bytes == rows·row_bytes; суммарные bytes без overflow; sum == total_rows·row_bytes; return expect_bytes.
- **`build_part_slices(parts, stream_off, stream_len, dst_dev, out_slices)`** — нарезка parts на slices, пересекающие [stream_off, stream_off + stream_len): UploadSlice{ti.mapped, ti.file_offset + local_off, take_len, dst_dev + dst_off, mapped ? null : ti.data + local_off}; CHECK dst_off == stream_len.
- **`read_tensor_range(bundle, ti, offset_bytes, len_bytes, scratch, uploader) → const void*`** — mapped: prefers_cached_read() || !is_cached(file_offset + offset, len) → scratch.resize(len) + uploader.read_host → scratch.data; иначе ti.data + offset; !mapped && data → data + offset; иначе scratch.resize(ti.bytes) + bundle.read_bytes(name) → scratch + offset.

### seppia::model — публичные функции
- **`quantize_dense_rows(bf16, format, rows, cols, dst, stream) → weights::Dense`** — CHECK scales != null; mxfp8 → kernels::dense::quantize_mxfp8_rows(bf16, rows, rows, cols, data, scales, swizzled, stream); int8 → quantize_int8_rows; fp8 → quantize_fp8_rows; иначе CHECK "unsupported"; out{dst.data, dst.scales, null, null, rows, cols, 0, format}; out.swizzled_scales = dst.swizzled.
- **`upload_repack_s8tc_chunked(parts, total_rows, cols, fmt, dst_s8tc, uploader, stream, max_stage_bytes)`** — CHECK dst/shape/s8tc_matrix_bytes > 0; spec = format_spec(fmt); CHECK qk/block_bytes > 0, cols % qk == 0; row_bytes = (cols/qk)·block_bytes; validate_upload_parts; min_stage = row_bytes·16; CHECK max_stage ≥ min_stage; cap_rows = (max_stage/row_bytes) & ~15; step_rows = min(cap_rows, INT_MAX & ~15); stage_rows = min(total_rows, cap_rows); DeviceBuffer stage(stage_rows·row_bytes); цикл r0 += step_rows: cur = min(step_rows, total − r0); build_part_slices → uploader.upload(slices) → dst_off = r0 > 0 ? s8tc_matrix_bytes(fmt, r0, cols) : 0 → repack_to_s8tc(stage, fmt, cur, cols, dst + dst_off, stream) → sync_setup(stream).
- **`upload_split_q8_0_chunked(parts, total_rows, cols, dst_qs, dst_ds, uploader, stream, max_stage_bytes)`** — CHECK dsts; cols > 0, cols % 32 == 0; blocks_per_row = cols/32; row_bytes = blocks·34; validate; CHECK max_stage ≥ row_bytes; cap_rows = max_stage/row_bytes; step_rows = min(cap_rows, total_rows); stage = DeviceBuffer(step_rows·row_bytes); цикл: build_part_slices → upload → split_q8_0(stage, cur·blocks, qs + r0·cols, ds + r0·blocks·2, stream) → sync_setup.
- **`upload_gguf_nvfp4_dense_parts(bundle, parts, total_rows, cols, heap, uploader, stream, raw_scratch) → weights::Dense`** — CHECK parts не пусто, total_rows/cols > 0, cols % 64 == 0; src_row_bytes = (cols/64)·sizeof(BlockNvfp4Ggml); code_row_bytes = cols/2; scale_row_bytes = cols/k_nvfp4_subblock_elems; global_scale = read_gguf_nvfp4_dense_scale(bundle, parts[0].info->name); по частям: CHECK storage == nvfp4_ggml, rows > 0, bytes ≥ rows·src_row && bytes % src_row == 0; parts > 1 → bytes == min_bytes; i > 0 → part_scale == global_scale; copy_rows_total = add_matrix_rows; CHECK ≤ total_rows; planes = nvfp4_planes(total_rows, cols); dst = planes.bind(heap); copy_rows < total → cudaMemsetAsync нуление хвоста codes/scales; (chunk_rows, chunk_codes, chunk_scales) = nvfp4_chunk(copy_rows_total, cols); по частям/чанкам r: read_tensor_range → reorder_nvfp4_matrix(src, cur, cols, codes_buf, scales_buf) → slices {codes_buf → d_codes + dst_row·code_row, scales_buf → d_scales + dst_row·scale_row} → upload; out{d_codes, d_scales, null, null, total_rows, cols, 0, nvfp4, global_scale, act.scale = 0}.
- **`upload_gguf_nvfp4_dense(bundle, tensor, rows, cols, heap, uploader, stream, raw_scratch, copy_rows = -1) → Dense`** — eff_copy = copy_rows > 0 ?: rows; copy_rows ≤ 0 → CHECK shape + tensor.bytes == rows·(cols/64)·sizeof(BlockNvfp4Ggml); один part → upload_gguf_nvfp4_dense_parts.
- **`dequant_gguf_nvfp4_rows_to_bf16(bundle, tensor, first_row, rows, cols, stage_buf, dst_bf16, uploader, stream, raw_scratch)`** — CHECK storage nvfp4_ggml, dst != null, shape, границы slice; src_row_bytes; code/scale_row_bytes; (chunk_rows, chunk_code, chunk_scale) = nvfp4_chunk(rows, cols); code_aligned = align_up(chunk_code, k_align); CHECK stage_buf ≥ chunk.reserved_bytes; global_scale; циклы по чанкам: read_tensor_range → reorder_nvfp4_matrix → upload slices (codes → stage_base, scales → stage_base + code_aligned) → Dense src{stage, stage + code_aligned, cur, cols, nvfp4, global_scale} → dequant_rows(src, dst + r·cols·2, stream) → sync_setup.
- **`upload_gguf_nvfp4_separate_gate_up_experts(bundle, wg, wu, num_experts, inter, hidden, heap, moe_pinned, uploader, stream, out_w13_host) → GgufNvfp4SeparateGateUpOut`** — on_host = moe_pinned != null; CHECK storage nvfp4_ggml ×2, dims > 0, hidden % 64 == 0; src_exp_bytes = inter·(hidden/64)·sizeof(BlockNvfp4Ggml); CHECK wg.bytes == wu.bytes == num_experts·src_exp_bytes; gate_factors/up_factors = read_gguf_nvfp4_expert_scales(bundle, name, num_experts); exp_code_bytes = 2·inter·(hidden/2); exp_scale_bytes = 2·inter·(hidden/subblock); alloc_plane-лямбда: on_host → cuda::try_pin(bytes, host_pin_headroom) (нет → admission::Exhausted{pin}), push в moe_pinned, dev_out = device_ptr, host_out = data; иначе heap.alloc(bytes, k_align); out.factors.resize(num_experts, 0); dst_codes = alloc_plane(total_code, tag, out.w13, out_w13_host); dst_scales = alloc_plane(total_scale, tag, out.w13_scale, null); CHECK указатели; per_exp_working = 2·src_exp_bytes + (on_host ? 0 : code + scale); chunk_experts = clamp(k_nvfp4_chunk_bytes/per_exp_working, 1, num_experts); stage-буферы если !on_host; циклы по чанкам экспертов: read_tensor_range(gate/up) → reorder_nvfp4_separate_gate_up_experts(gate, gate_factors[eu..], up, up_factors[eu..], cur, inter, hidden, codes_dst, scales_dst, factors out) → !on_host → upload slices.

### seppia::models — внутреннее
- `k_mib_bytes = 1048576.0`; **`float_storage_elem_bytes(st)`** — f32 → 4; bf16/f16 → 2; иначе 0.
- **`Fp8BlockPlanes`** — {gate_w_bytes, gate_sc_bytes, down_w_bytes, down_sc_bytes, w13_total_bytes, w13_scale_total_bytes, w2_total_bytes, w2_scale_total_bytes}; **`measure_fp8_block_planes(num_experts, inter, hidden)`** — dims > 0 && inter/hidden % 128 == 0, иначе нули; gate_w = i·h; gate_sc = (i/128)·(h/128)·4; down_w = h·i; down_sc = (h/128)·(i/128)·4; w13 = e·2·gate_w; w13_scale = e·2·gate_sc; w2 = e·down_w; w2_scale = e·down_sc.
- **`mixed_gate_up_format(sg, su)`** — любой float-storage → bf16, иначе q8_0.
- **`mixed_half_bytes(fmt, inter, hidden)`** — storage_bytes(bf16 или q8_0, hidden, inter).value_or(0).
- **`split_half_off(expert, half_idx, half_bytes)`** = (expert·2 + half_idx)·half_bytes.
- **`host_src_at(t, off)`** — !mapped → (data ? data + off : null).

### seppia::models — свободные функции
- **`compute_model_hash(bundle, resolved, loras, extra_weights, seed, allow_partial_trailing) → uint64`** — h = seed ?: fnv1a64(os::path_utf8(filename)); hash_combine(container, size, weights::hash(resolved)); try qcache::fingerprint(path, extra_weights, allow_partial_trailing) catch(...) {}; по pack_ids: fnv1a64; по extra_weights: path_utf8 + file_size + last_write_time (hash_combine); return lora::hash_files(h, loras).
- **`repack_moe_s8tc_layer(ex, moe_pinned, host_jobs, experts, inter, hidden, stream)`** — repack_one-лямбда: pinned-указатель совпал → host_jobs->push_back(MoeS8tcJob{pin.data(), experts, rows, cols, fmt}), layout = s8tc_16x256; иначе kernels::moe::repack_s8tc_inplace(ptr, experts, rows, cols, fmt, stream), layout = s8tc_16x256; w13: supports_moe_s8tc_gate_up(w13_format, gate_up, inter, hidden) → repack_one(w13, w13_rows(gate_up, inter), hidden, w13_format, w13_layout); w2: supports_moe_s8tc(w2_format, hidden, inter) → repack_one(w2, hidden, inter, ...).
### Loader (seppia::models)
- **ctor(bundle, uploader, heap, stream, target_dense, dense_fp8_repack, allow_nvfp4_lt, lora_stack, exl3_dense_mode, retain_quantized_folds)** — поля; is_gguf_ = container == gguf; hf_prefix_ = is_gguf ? "" : probe_hf_prefix(bundle).
- **dtor** — any_staging_allocated() && stream → cuda::drain_teardown(stream_).
- **`any_staging_allocated()`** — staging_ever_allocated_ || любой из quant/s8tc/exl3/exl3_f32/exl3_bad_cnt/mixed stage.
- **`ensure_exl3_bad_cnt() → uint32*`** — staging_ever_allocated_ = true; нет буфера → DeviceBuffer(k_align) + cudaMemsetAsync(0, 4 байта); return data.
- **`read_exl3_bad_count() → uint32`** — нет → 0; cudaMemcpyAsync D2H + cuda::sync_download.
- **`flush()`** — pending_slices_ → uploader.upload + clear; pending_nvfp4_swizzle_ → по job: kernels::dense::swizzle_nvfp4_scales_128x4(src_scales, rows, cols, dst_swizzled, stream) + clear; pending_host_ → uploader.read_host_batch + clear; host_stage_.flush(uploader_, stream_); pending_exl3_transcode_: bad_ptr = ensure_exl3_bad_cnt(); по job: is_bf16 → exl3_quant_bf16_to_split_q8_0(base + tr_off, rows, cols, dst_data, dst_scales, bad_ptr, stream); иначе min_f32 = 128·cols·4; exl3_f32_stage_ мал → (sync_setup) пересоздать max(min_f32, 4 MiB); Dense src{base + tr_off, base + suh_off, base + svh_off, rows, cols, group_elems = 128, exl3, exl3_bits = bits, codebook = mcg, flags = 0} → exl3_transcode_dense_chunked(src, dst_data, dst_scales, f32_stage, bytes, bad_ptr, stream); clear; exl3_stage_used_ = 0.
- **`release_scratch()`** — any_staging → sync_setup(stream_); reset всех stage-буферов; exl3_stage_used_ = 0; nvfp4_raw_/codes_/scales_ clear + shrink_to_fit.
- **`queue_slice(t, dst, off = 0, len = 0)`** — bytes = len ?: t.bytes − off; CHECK границы; pending_slices_.push_back(UploadSlice{t.mapped, t.file_offset + off, bytes, dst, mapped ? null : (data ? data + off : null)}).
- **`queue_host_slice(...)`** — то же в pending_host_ (HostReadSlice).
- **`raw_upload(t) → void*`** — d = heap_.alloc(t.bytes, k_align); queue_slice(t, d); return d.
- **`upload_f32(vals)` / `upload_bf16_from_f32(vals)`** — делегирование host_stage_.
- **`load_norm_f32(name, expect_numel, add_one_hf)`** — upload_f32(weights::read_norm_f32(bundle_, name, expect, add_one_hf && !is_gguf_)).
- **`load_bf16_matrix(name, rows, cols)`** — host_stage_.load_bf16_matrix<uint16_t>(bundle_, name, rows, cols, heap_, uploader_, stream_, queue_slice-лямбда).
- **`acquire_stage(retained, need_bytes, cap_bytes, temp_out) → void*`** — staging_ever_allocated_ = true; aligned = align_up(need, k_align); aligned > cap → temp_out = DeviceBuffer(aligned), return data; retained.bytes() < aligned → (retained ? sync_setup : —) retained = DeviceBuffer(aligned); return retained.data().
- **`can_stack_float(parts)`** — пусто → false; каждый: rows > 0, !has_lora, tensor найден, is_float_storage.
- **`load_stacked_float(parts, cols, force_fmt) → Dense`** — total_rows = add_matrix_rows; CHECK > 0; req = force_fmt ?: target_dense_; planes = stacked_float_planes(req, total_rows, cols); row_b = cols·2; scale_bytes == 0 (bf16-путь): planes.bind(heap); по частям: require; bf16 → CHECK bytes == part_elems·2, queue_slice; иначе read_f32 → CHECK numel → host_stage_.upload_bf16_to; return Dense{d, null×3, total_rows, cols, 0, bf16}. Иначе (квантованный): stage_bytes = elems·2; acquire_stage(quant_stage_, ...); по частям: bf16 → slices.push_back(UploadSlice{mapped, file_offset, bytes, dst, data}); иначе read_f32 → upload_bf16_to; upload(slices); host_stage_.flush; quantize_dense_rows(stage, req, total_rows, cols, planes.bind(heap), stream); temp → sync_setup.
- **`append_fp8_row_scales(sc_name, rows, tag, out)`** — sc = read_f32; size == 1 → CHECK isfinite && ≥ 0 → вставить rows копий; иначе CHECK size == rows, каждый isfinite && ≥ 0; append.
- **`upload_fp8_to_mxfp8(parts, total_rows, cols, scales, src_fmt, dst) → Dense`** — total_elems; w_aligned = align_up(total_elems, k_align); sc_bytes; acquire_stage(s8tc_stage_, w_aligned + sc_bytes, cap, temp_raw); slices по частям (CHECK fp8_e4m3 && bytes == rows·cols) + scales-slice; upload; staged Dense{raw_base, raw_base + w_aligned, ..., src_fmt}; bf16 = acquire_stage(quant_stage_, elems·2, cap, temp_bf16); dequant_rows(staged, bf16, stream); quantize_dense_rows(bf16, mxfp8, total_rows, cols, dst, stream); temp → sync_setup.
- **`try_load_fp8(parts, cols, force_fmt, block_only = false) → Dense`** — is_gguf/пусто/cols ≤ 0 → {}; по частям: rows ≤ 0 || has_lora → {}; tensor не найден → {}; fp8 = probe_fp8_dense(bundle, t, rows, cols) — нет || (block_only && format != fp8_block) || (parts > 1 && !stackable) || формат не совпадает → {}; source = fp8->format; scale_parts; rows += . layout = fp8_layout(source, force ?: target_dense, rows, cols); dst = planes.bind(heap); direct = format == fp8_block && одна часть && scale f32 → queue_slice(scale); иначе: count = fp8_scale_count; по частям: fp8_block → read_f32 append; иначе append_fp8_row_scales; CHECK count; mxfp8 → upload_fp8_to_mxfp8; иначе host_stage_.stage_bytes(dst.scales, ...); codes: по частям queue_slice(t, codes); codes += t.bytes; return {dst.data, dst.scales, null, null, rows, cols, 0, source}.
- **`stage_nvfp4_dense(tp, ts, rows, cols, global_scale, raw_base) → Dense`** — w_aligned = align_up(tp.bytes); slices {tp → raw_base, ts → raw_base + w_aligned}; upload; src{raw_base, raw_base + w_aligned, rows, cols, nvfp4, global_scale}.
- **`load_nvfp4_dense(nv, rows, cols, repack_to_fp8, allow_swizzle) → Dense`** — src = read_nvfp4_dense_source(bundle_, nv, rows, cols); layout = nvfp4_layout(rows, cols, src.factors.act_scale, allow_swizzle && allow_nvfp4_lt_, repack_to_fp8); dst = layout.planes.bind(heap); format == fp8 → acquire s8tc_stage_ (align(pack) + align(scales)); stage_nvfp4_dense; dequant_fp8_rows(staged, dst.data, dst.scales, stream); temp → sync_setup; return {dst.data, dst.scales, ..., layout.format}; иначе src.upload(rows, cols, dst, pending_nvfp4_swizzle_, queue_slice-лямбда).
- **`dequant_nvfp4_to_bf16(nv, rows, cols, wbf_ptr, buffers)`** — src = read_nvfp4_dense_source; raw_need = align(pack) + align(scales); stage_nvfp4_dense(..., buffers.source(raw_need)); dequant_rows(staged, wbf_ptr, stream).
- **`dequant_fp8_to_bf16(tw, rows, cols, scales, src_fmt, tag, wbf_ptr, buffers)`** — CHECK fp8_e4m3 && bytes == rows·cols; w_aligned; sc_bytes; raw_base = buffers.source(w_aligned + sc_bytes); slices {tw, scales}; upload; Dense src; dequant_rows(src, wbf_ptr, stream).
- **`load_dense_lora(name, rows, cols, force_fmt, allow_fp8_repack) → Dense`** — staging_ever_allocated_ = true; CHECK rows/cols > 0, cols % 32 == 0; stage = model::projection_fold_stage(bundle_, *lora_stack_, name, rows, cols, k_lora_fold_scratch_bytes); buffers = fold_arena_.bind(stage, stream_); wbf_ptr = buffers.bf16; float_base = false; stem = lora::strip_weight_suffix(name); ветки dequant в wbf_ptr: (1) !is_gguf && probe_nvfp4_dense(stem) → dequant_nvfp4_to_bf16; (2) !is_gguf && !contains(name) && has_exl3_module(stem) → flush pending; Bump src_bump over buffers.raw; upload_exl3_dense → dequant_rows; (3) иначе t = require(name): fp8_e4m3 + stem + ".weight_scale_inv" → expect_elems = ceil_div(rows,128)·ceil_div(cols,128); eb = float_storage_elem_bytes(ts.storage); CHECK; read_f32; CHECK numel; dequant_fp8_to_bf16(fp8_block); fp8_e4m3 + stem + ".weight_scale" → append_fp8_row_scales → dequant_fp8_to_bf16(fp8); float storage → float_base = true: bf16 → CHECK bytes == wbf_bytes → upload slice; иначе read_f32 → CHECK elems → upload_bf16_to + flush; nvfp4_ggml → dequant_gguf_nvfp4_rows_to_bf16(bundle_, t, 0, rows, cols, buffers.raw, wbf_ptr, uploader_, stream_, nvfp4_raw_); иначе fmt = storage_to_quant_format(t.storage) (CHECK), expect_b = storage_bytes(storage, cols, rows) (CHECK), raw_a = align_up(t.bytes), split_a = q8_0 ? align_up(elems + (elems/32)·2) : 0; raw_base = buffers.source(raw_a + split_a); upload; Dense src; q8_0 → split_q8_0(raw_base, n_blk, qs, qs + elems) → src = {qs, qs + elems, ...}; dequant_rows(src, wbf_ptr, stream). Далее: factors = lora::read_factors(*lora_stack_, name, buffers.factors, stream_, &uploader_); lora::fold_bf16(wbf_ptr, rows, cols, factors, stream_, buffers.scratch, stage.scratch_bytes); quantized = retain_quantized_folds_ && !float_base && force_fmt != bf16; (fmt, planes) = weights::folded_projection(rows, cols, force ?: target_dense_, quantized, dense_fp8_repack_ && allow_fp8_repack); dst = planes.bind(heap_); q8_0 → exl3_quant_bf16_to_split_q8_0(wbf_ptr, rows, cols, d, d + elems, ensure_exl3_bad_cnt(), stream_) → Dense{d, d + elems, ..., q8_0}; planes.scale_bytes > 0 → quantize_dense_rows(wbf_ptr, fmt, ...); иначе cudaMemcpyAsync D2D (dst ← wbf, wbf_bytes) → Dense{dst.data, ..., bf16}; fold_arena_.finish(stage, k_quant_stage_cap_bytes, stream_); lora_applied_.insert(strip_prefixes(name)); ++lora_tensors_; lora_bytes_ += planes.payload_bytes(); return out.
- **`reserve_exl3_stage(bytes) → size_t`** — need = align_up(bytes, k_align); CHECK ≤ k_exl3_batch_bytes; нет буфера || размер < batch → (если есть: flush + sync_setup) exl3_stage_ = DeviceBuffer(k_exl3_batch_bytes), used = 0; иначе used + need > bytes → flush(); off = used; used += need; return off.
- **`queue_exl3_transcode_slice(stem, rows, cols, base_data, base_scales, row_offset)`** — tr/suh/svh = require(stem + ".trellis"/".suh"/".svh"); bits = parse_exl3_trellis_bits(tr, rows, cols, stem); CHECK bits == 4 || 8; check_exl3_vec(suh, cols); check_exl3_vec(svh, rows); cb = probe_exl3_codebook(stem); CHECK mcg; !exl3_mcg_verified_ → verify_exl3_mcg_scalar(require(stem + ".mcg"), uploader_, stem), флаг; CHECK rows/cols % 128 == 0; tr_a/suh_a/svh_a = align_up; base_off = reserve_exl3_stage(tr_a + suh_a + svh_a); queue_slice tr/suh/svh в stage; dst_d = base_data + row_offset·cols; dst_s = base_scales + row_offset·(cols/32)·2; pending_exl3_transcode_.push_back(Exl3TranscodeJob{base_off, base_off + tr_a, base_off + tr_a + suh_a, dst_d, dst_s, rows, cols, bits, false}).
- **`queue_bf16_to_q8_slice(name, rows, cols, base_data, base_scales, row_offset)`** — ti = require(name); elems; bf_bytes = elems·2; off = reserve_exl3_stage(bf_bytes); bf16 → CHECK bytes → queue_slice; иначе read_f32 → CHECK numel → upload_bf16_to; dst_d/dst_s; push job{off, 0, 0, dst_d, dst_s, rows, cols, 0, is_bf16 = true}.
- **`try_load_stacked_exl3_q8(parts, cols) → Dense`** — gguf || mode != q8_0 || пусто || cols ≤ 0 || cols % 128 → {}; по частям: rows ≤ 0 || has_lora → {}; !contains(name) && has_exl3_module(stem) → rows % 128 != 0 → {}; need = align_up(trellis) + align_up(suh) + align_up(svh); need > batch → {}; any_exl3 = true; иначе float storage → bf_bytes align ≤ batch иначе {}; иначе → {}; total_rows += ; !any_exl3 → {}; qs_b = total_rows·cols; ds_b = total_rows·(cols/32)·2; d = heap_.alloc(qs_b + ds_b); s = d + qs_b; по частям: exl3-модуль → queue_exl3_transcode_slice, иначе queue_bf16_to_q8_slice; row_off += rows; return Dense{d, s, null, null, total_rows, cols, 0, q8_0}.
- **`load_mixed_half_float(t, half_idx, num_experts, inter, hidden, dst, on_host)`** — exp_elems = inter·hidden; dst_half_bytes = exp_elems·2; is_f32 = storage f32; src_exp_bytes = exp_elems·(4 | 2); chunk = max(1, min(num_experts, 16 MiB / dst_half_bytes)); raw_buf/bf_buf/slices; по чанкам e0: cnt; src_off; uploader_.read_host(raw_buf, t.mapped, file_offset + src_off, cnt·src_exp_bytes, host_src_at(t, src_off)); по элементам: f32 → f32_to_bf16; иначе f16_to_f32 → f32_to_bf16; on_host → memcpy по экспертам в dst + split_half_off; иначе slices по экспертам → upload.
- **`load_mixed_half_quant(t, half_idx, num_experts, inter, hidden, dst, on_host, target_fmt, dst_half_bytes)`** — src_fmt = storage_to_quant_format(t.storage) (CHECK); need_pack = target q8_0; src_exp_bytes = t.bytes / num_experts; bf16_half_bytes = inter·hidden·2; per_exp_stage = src + bf16 + (need_pack ? dst_half : 0); k_mixed_chunk_budget = 32 MiB; chunk = max(1, min(num_experts, budget/per_exp_stage)); raw_a/bf_a/out_a = align_up(chunk·...); acquire_stage(mixed_stage_, raw_a + bf_a + out_a, cap, temp_stage); raw_dev/bf_dev/out_dev; copy_kind = on_host ? D2H : D2D; по чанкам: UploadSlice{t.mapped, file_offset + src_off, cnt·src_exp_bytes, raw_dev, host_src_at} → upload; Dense src{raw_dev, cnt·inter, hidden, src_fmt} → dequant_rows(src, bf_dev, stream); need_pack → pack_bf16_to_q8_0(bf_dev, cnt·inter, hidden, out_dev, stream); cudaMemcpy2DAsync(dst + split_half_off(e0, half_idx, dst_half_bytes), 2·dst_half_bytes, out_dev, dst_half_bytes, dst_half_bytes, cnt, copy_kind, stream); temp → sync_setup.
- **`load_mixed_separate_gate_up(wg, wu, num_experts, inter, hidden, dst, on_host, target_fmt, dst_half_bytes)`** — target_storage = bf16 | q8_0; total_rows = inter·num_experts; по половине: CHECK float || quant-формат; expect_b = storage_bytes(storage, hidden, total_rows) (CHECK); load_direct-лямбда: по экспертам HostReadSlice (on_host) или queue_slice; read_host_batch; проход 1: storage == target_storage → load_direct; float storage → load_mixed_half_float; проход 2: иначе → load_mixed_half_quant.
- **`upload_s8tc(parts, layout) → Dense`** — up_parts; dst = layout.planes.bind(heap_).data; upload_repack_s8tc_chunked(up_parts, layout.rows, layout.cols, layout.format, dst, uploader_, stream_); Dense{dst, null×3, rows, cols, 0, layout.format}; out.layout = s8tc_16x32.
- **`upload_q8_split(parts, layout) → Dense`** — elems = rows·cols; upload_split_q8_0_chunked(up_parts, rows, cols, dst, dst + elems, uploader_, stream_); Dense{dst, dst + elems, ..., q8_0}.
- **`upload_fp8_repack(parts, layout) → Dense`** — elems; raw_a = align_up(layout.raw_bytes); split_a = q8_0 ? align_up(elems + (elems/32)·2) : 0; acquire s8tc_stage_ (raw_a + split_a, temp_raw) + quant_stage_ (elems·2, temp_bf16); slices по частям; upload; Dense src{raw_base, ..., layout.format}; q8_0 → split_q8_0 → src = {qs, qs + elems}; dequant_rows(src, bf16_ptr, stream); quantize_dense_rows(bf16_ptr, fp8, rows, cols, layout.planes.bind(heap_), stream); temp → sync_setup.
- **`load_dense(name, rows, cols, cfg) → Dense`** — stamp_act-лямбда (только nvfp4: cfg.force_a16 → act.decode/prefill = a16; иначе cfg.decode_a16 → act.decode = a16); has_lora(name) → stamp_act(load_dense_lora(name, rows, cols, cfg.force_fmt, cfg.allow_fp8_repack)); !is_gguf_: stem; probe_nvfp4_dense(stem) → stamp_act(load_nvfp4_dense(*nv, rows, cols, cfg.repack_nvfp4_to_fp8, cfg.allow_nvfp4_swizzle)); cfg.allow_exl3 && !contains(name) && has_exl3_module(stem): cfg.allow_exl3_transcode && exl3_dense_mode_ == q8_0 → try_load_stacked_exl3_q8({name, rows}, cols) — data != null → return; flush pending; staging_ever_allocated_ = true; return stamp_act(upload_exl3_dense(bundle_, uploader_, heap_, stream_, stem, rows, cols, &exl3_stage_)); tensor fp8_e4m3 → try_load_fp8({name, rows}, cols, cfg.force_fmt) — data → return; t = require(name); nvfp4_ggml → stamp_act(upload_gguf_nvfp4_dense(bundle_, t, rows, cols, heap_, uploader_, stream_, nvfp4_raw_)); !is_float_storage → stamp_act(QuantizedProjection::single(*this, t, rows, cols, {allow_tiles = cfg.allow_s8tc, allow_fp8 = cfg.allow_fp8_repack && force_fmt != bf16, repack_fp8 = dense_fp8_repack_, allow_raw = cfg.allow_raw})); иначе stamp_act(load_stacked_float({name, rows}, cols, cfg.force_fmt)).
- **`load_dense_stacked(parts, cols, cfg) → Dense`** — пусто → {}; одна часть → load_dense; stamp_act; по частям: rows ≤ 0 || has_lora → {}; !is_gguf_: try_load_fp8 → data → return; allow_exl3 && allow_exl3_transcode && q8_0 → try_load_stacked_exl3_q8 → data → return; can_stack_float → stamp_act(load_stacked_float(parts, cols, force)); qparts + all_gguf_nvfp4: все storage == nvfp4_ggml → stamp_act(upload_gguf_nvfp4_dense_parts(bundle_, up_parts, total_rows, cols, heap_, uploader_, stream_, nvfp4_raw_)); иначе layout = QuantizedProjection::pick(qparts, cols, {allow_tiles, allow_fp8, repack_fp8, allow_raw}); !layout → {}; return stamp_act(layout->upload(*this, qparts)).
- **`load_moe_experts(spec) → weights::Expert`** — ex.gate_up = split; on_host = spec.moe_pinned != null; alloc_host-лямбда (try_pin; провал → SEPPIA_CHECK false с MiB-сообщением; push в moe_pinned); alloc_plane-лямбда (on_host → alloc_host; иначе heap.alloc); queue_dst-лямбда (on_host → queue_host_slice; иначе queue_slice); upload_expert_factors-лямбда (on_host → pinned-копия → device_ptr; иначе upload_f32); load_single_3d-лямбда(t, rows_per_exp, cols, is_gate_up, out_w, out_sc, out_fac, out_fmt, host_ptr): nvfp4_ggml → read_cold_tensor(t, nvfp4_raw_, uploader_); codes/scales-векторы; is_gate_up → reorder_nvfp4_gate_up_experts(raw, num_experts, rows_per_exp/2, cols, ...) + ex.gate_up = interleaved; иначе reorder_nvfp4_down_experts; on_host → pinned codes/scales + memcpy (host_ptr = mc.data()); иначе upload_pair; factors = read_gguf_nvfp4_expert_scales → upload_expert_factors; fmt = nvfp4. fp8_e4m3 → sc = require(t.name + "_scale_inv"); w_dst = alloc_plane(t.bytes); queue_dst(t); sc f32 → queue_dst(sc); иначе read_f32 → alloc_plane + (on_host ? memcpy : upload); fmt = fp8_block. float && != bf16 → read_f32; on_host → pinned + f32_to_bf16 цикл; иначе upload_bf16_from_f32; fmt = bf16. иначе fmt = storage_to_quant_format (CHECK); alloc_plane + queue_dst; out_fmt = fmt. Ветвление !is_gguf_: pfx = hf_layer_prefix.empty() ? hf_prefix_ + "layers." + layer + ".mlp.experts." : hf_layer_prefix + "mlp.experts."; allow_exl3 && has_exl3_module(pfx + "0.gate_proj") → flush; Exl3ExpertSlabRequest{prefix, gate/up/down names, num_experts, inter, hidden, host_pinned} → upload_exl3_expert_slab(bundle_, uploader_, heap_, stream_, req, &exl3_stage_); contains(pfx + "0.gate_proj.weight") && contains(".weight_scale_inv") → fp8-block-эксперты: planes = measure_fp8_block_planes; CHECK w13_total > 0; alloc w13/w13_scale/w2/w2_scale (out_w13_host/out_w2_host); по экспертам e: require ep + gate/up/down_proj.weight + .weight_scale_inv; all_sc_f32 = все scale f32; queue_dst весов (w13: (2e)·gate_w, (2e+1)·gate_w; w2: e·down_w); all_sc_f32 → queue_dst scale-тензоров; иначе read_f32 по каждому → memcpy в w13_f32/w2_f32 (или host-плоскости) → !on_host → upload 2 slices; ex.w13_format = ex.w2_format = fp8_block; gate_up = split; return. is_modelopt = has_modelopt_nvfp4_experts(bundle, pfx); is_ct = !modelopt && probe_ct_nvfp4(gate/up/down) все есть; (modelopt || ct) → nvfp4_expert_planes; CHECK; alloc плоскости; w_sfx = ct ? ".weight_packed" : ".weight"; s2_sfx = ct ? ".weight_global_scale" : ".weight_scale_2"; по экспертам: require весов/scale; queue_dst down weight/scale; s2_vals[i] = read_f32 → CHECK size 1 && finite; s2 = ct ? 1/v : v; chunk_experts = max(1, min(num_experts, k_nvfp4_chunk_bytes/per_exp_b)); по чанкам: nvfp4_raw_.resize(2·(gw_chunk + gs_chunk)); gu_reads (gate weight, gate scale, up weight, up scale) → read_host_batch; pack_codes/pack_scales = host-плоскости или nvfp4_codes_/nvfp4_scales_; pack_modelopt_nvfp4_gate_up_batch(g_raw, gs_raw, gate_s2[e0..], u_raw, us_raw, up_s2[e0..], chunk, inter, hidden, pack_codes, pack_scales, factors[e0..]); !on_host → upload slices; ex.w13_factor/ex.w2_factor = upload_expert_factors; форматы nvfp4; gate_up = interleaved; return. contains(pfx + "0.gate_proj.weight") → bf16-эксперты: gate_b = inter·hidden·2; w13 = e_cnt·2·gate_b; w2 = e_cnt·gate_b; по экспертам queue_dst gate/up/down; форматы bf16; gate_up = split; return; w13 = require(pfx + "gate_up_proj"); w2 = require(pfx + "down_proj"); load_single_3d(w13, 2·inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor, ex.w13_format, spec.out_w13_host); load_single_3d(w2, hidden, inter, false, ex.w2, ...); return. Ветка gguf: pfx = "blk." + layer + "."; merged = find(pfx + "ffn_gate_up_exps.weight") → load_single_3d(merged, 2·inter, hidden, true, ...); иначе wg = require(ffn_gate_exps.weight), wu = require(ffn_up_exps.weight): оба nvfp4_ggml → upload_gguf_nvfp4_separate_gate_up_experts → ex.w13/w13_scale/w13_factor = upload_expert_factors(res.factors, wg.name + "+" + wu.name + ".factors"); fmt = nvfp4; gate_up = interleaved; иначе fmt_opt = storage_to_quant_format(wg.storage); wg.storage == wu.storage && wg.bytes == wu.bytes && fmt && bytes % num_experts == 0 → exp_bytes = bytes/num_experts; dst = alloc_plane(wg.bytes + wu.bytes); по экспертам: queue_dst(wg, dst + e·2·exp_bytes, e·exp_bytes, exp_bytes); queue_dst(wu, dst + e·2·exp_bytes + exp_bytes, e·exp_bytes, exp_bytes); w13_format = fmt; иначе shapes = effective_tensor_shape(wg/wu, 3); CHECK 3D, совпадение, [hidden, inter, num_experts]; CHECK dims > 0, hidden % 32 == 0; target_fmt = mixed_gate_up_format(wg.storage, wu.storage); dst_half_bytes = mixed_half_bytes(target_fmt, inter, hidden); dst_total = num_experts·2·dst_half; dst = alloc_plane; load_mixed_separate_gate_up(wg, wu, num_experts, inter, hidden, dst, on_host, target_fmt, dst_half_bytes); w13_format = target_fmt; w2 = require(pfx + "ffn_down_exps.weight"); load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor, ex.w2_format, spec.out_w2_host); return ex.
- **`load_experts_lora(layer_idx, moe_inter, hidden) → kernels::moe::ExpertLora`** — !lora_stack_ → {}; gp = "blk." + layer_idx + "."; alloc_dev = heap_.alloc(bytes, k_align); on_applied = (lora_applied_.insert(strip_prefixes(key)); ++lora_tensors_; lora_bytes_ += bytes); model::load_expert_lora_proj(*lora_stack_, gp + "ffn_gate_exps.weight", moe_inter, out.w1, out.n_w1, alloc_dev, stream_, &uploader_, on_applied, "models::Loader"); то же ffn_up_exps → w3/n_w3; ffn_down_exps → hidden → w2/n_w2; return out.
## src/models/common/loader.h (505 строк)

Объявления загрузчика весов. `seppia::model` + `seppia::models`. Зависит от core/{convert,math,perf}, cuda/{buffer,heap,uploader}, kernels/moe/moe.h, lora/{fold_layout,lora}.h, models/common/footprint.h, seppia/{types,weights}.h, weights/{io/checkpoint,nvfp4_reorder,repack,layout}.h.

### seppia::model
- **`quantize_dense_rows(bf16, format, rows, cols, dst, stream) → weights::Dense`** (объявление).
- **`upload_host_embedding<Copy>(embed_mapped, embed_pinned, embed, embed_on_host, bundle, name, rows, cols, copy)`** (template) — src = bundle.require(name); layout = host_embedding_layout(src, rows, cols) (CHECK); bytes = layout->bytes; headroom = os::host_pin_headroom_bytes(); cuda::try_map(bytes, headroom) → mapped (host/device); иначе try_pin → pinned (quantized без device-маппинга → admission::Exhausted{pin}); иначе (только bf16) PinnedHost::unpinned + perf note "unpinned_host"; bf16/quantized → copy(src, host); float → read_f32 → f32_to_bf16 цикл; embed_on_host = !device; embed = {device ?: host, null×3, rows, cols, 0, layout->format}. Перегрузка для `Owner&` (out.embed_mapped/embed_pinned/embed/embed_on_host).
- **`class HostStage`** — k_flush_bytes = 16 MiB. Методы: **`stage_bytes(dst_dev, src, bytes, uploader, stream)`** — reserve → memcpy; иначе одиночный UploadSlice upload; **`upload_f32(vals, heap, uploader, stream) → const float*`** — vector_planes<float>.bind(heap).data + stage_bytes; **`upload_bf16_to(dst_dev, vals, uploader, stream)`** — reserve → f32_to_bf16 цикл; иначе вектор bf + upload; **`upload_bf16_from_f32<T = uint16>(vals, heap, uploader, stream) → const T*`** — vector_planes<uint16> + upload_bf16_to; **`load_bf16_matrix<T, Upload>(bundle, name, rows, cols, heap, uploader, stream, upload) → const T*`** — require; CHECK numel == matrix_elements; planes = vector_planes<uint16>(n); bf16 → CHECK bytes → upload(t, dst); иначе read_tensor_f32 → CHECK → upload_bf16_to; **`flush_to(pending, uploader, stream)`** — copies_ → UploadSlice{null, 0, bytes, dst_dev, buf + off} → upload → clear; **`flush(uploader, stream)`**; **`clear()`**. Приватно: struct Copy{dst_dev, off, bytes}; reserve(dst_dev, bytes, uploader, stream) — bytes ≥ k_flush_bytes → null; off = align_up(buf_.size(), 16); переполнение → flush; buf_.resize(aligned_off + bytes); copies_.push_back; buf_ + aligned_off. Поля buf_, copies_.
- **`read_cold_tensor(t, scratch, uploader) → const void*`** (inline) — mapped && (prefers_cached_read() || !is_cached(file_offset, bytes)) → scratch.resize + read_host → scratch.data; иначе t.data.
- **`upload_pair(a, a_bytes, b, b_bytes, heap, uploader, stream, out_a, out_b)`** (inline) — heap.alloc ×2 (выравнивание 256); два UploadSlice; upload; out-указатели.
- **`TensorUploadPart`** — {const TensorInfo* info; int rows}.
- **`k_chunked_upload_stage_bytes = 16 MiB`**.
- Объявления: `upload_repack_s8tc_chunked`, `upload_split_q8_0_chunked` (max_stage_bytes = k_chunked_upload_stage_bytes), `upload_gguf_nvfp4_dense_parts`, `upload_gguf_nvfp4_dense(..., copy_rows = -1)`, `dequant_gguf_nvfp4_rows_to_bf16`, **`GgufNvfp4SeparateGateUpOut`** {const void* w13; const void* w13_scale; vector<float> factors}, `upload_gguf_nvfp4_separate_gate_up_experts(..., out_w13_host = null)`.

### seppia::models
- Объявления: `compute_model_hash(bundle, resolved, loras = {}, extra_weights = {}, seed = 0, allow_partial_trailing = false) → uint64`; `repack_moe_s8tc_layer(ex, moe_pinned, host_jobs, experts, inter, hidden, stream)`.
- **`DenseLoadConfig`** (не polymorphic) — {optional<QuantFormat> force_fmt; bool allow_s8tc = true; allow_fp8_repack = true; repack_nvfp4_to_fp8 = false; allow_nvfp4_swizzle = true; allow_exl3 = true; allow_exl3_transcode = true; allow_raw = true; force_a16 = false; decode_a16 = false}.
- **`StackedPart`** (trivially copyable) — {string_view name; int rows = 0}.
- **`MoeLoadSpec`** (не polymorphic) — {int layer, num_experts, inter, hidden; string_view hf_layer_prefix; vector<PinnedHost>* moe_pinned; const void** out_w13_host; const void** out_w2_host; bool allow_exl3 = true}.
- **`class Loader`** (friend weights::QuantizedProjection; не polymorphic) — константы: k_quant_stage_cap_bytes = 96 MiB; k_nvfp4_chunk_bytes = 32 MiB; k_lora_fold_scratch_bytes = 32 MiB; k_exl3_batch_bytes = 64 MiB. ctor(bundle, uploader, heap, stream, target_dense, dense_fp8_repack = false, allow_nvfp4_lt = false, lora_stack = null, exl3_dense_mode = native, retain_quantized_folds = false); dtor; copy deleted. Публичные: is_gguf/hf_prefix/bundle/heap/uploader/stream; lora_applied_targets/lora_tensors/lora_bytes/read_exl3_bad_count; has_lora(name) = lora_stack_ && lora::active_linear(*lora_stack_, name); flush; release_scratch; queue_slice; queue_host_slice; raw_upload; upload_f32; upload_bf16_from_f32; load_norm_f32; load_bf16_matrix; can_stack_float; load_dense; load_dense_stacked (span + initializer_list); load_moe_experts; load_experts_lora. Приватно: any_staging_allocated; acquire_stage; append_fp8_row_scales; load_stacked_float; try_load_fp8; upload_fp8_to_mxfp8; stage_nvfp4_dense; load_nvfp4_dense; dequant_nvfp4_to_bf16; dequant_fp8_to_bf16; load_dense_lora; ensure_exl3_bad_cnt; reserve_exl3_stage; queue_exl3_transcode_slice; queue_bf16_to_q8_slice; try_load_stacked_exl3_q8; load_mixed_half_float; load_mixed_half_quant; load_mixed_separate_gate_up; upload_s8tc; upload_q8_split; upload_fp8_repack; struct Exl3TranscodeJob{tr_off, suh_off, svh_off, dst_data, dst_scales, rows, cols, bits, is_bf16}. Поля: bundle_, uploader_, heap_, stream_, target_dense_, exl3_dense_mode_ = native, dense_fp8_repack_, allow_nvfp4_lt_, retain_quantized_folds_, is_gguf_, hf_prefix_, lora_stack_; pending_slices_, pending_host_, pending_nvfp4_swizzle_, pending_exl3_transcode_; host_stage_; quant_stage_, s8tc_stage_, exl3_stage_, exl3_stage_used_, exl3_f32_stage_, exl3_bad_cnt_, mixed_stage_; fold_arena_; nvfp4_raw_/nvfp4_codes_/nvfp4_scales_; lora_applied_ (unordered_set<string>), lora_tensors_, lora_bytes_; exl3_mcg_verified_, staging_ever_allocated_.

## src/models/common/logprob_capture.cpp (72 строки)

Реализация захвата logprobs. `seppia::models`. Зависит от logprob_capture.h, core/{check,os}, logprob_math.h.

- **`LogprobCapture::init(vocab, k, rows, stride, error_out) → bool`** — ring_.reset(); pending_slots_.clear(); vocab_ = vocab; k_ = k > 0 ?: 0; rows_ = rows > 0 ?: 0; stride_ = stride > 0 ?: vocab; active_ = false; vocab/rows ≤ 0 → error_out = "invalid logprobs dimensions", false; try: ring_ = PinnedRing<float>::create(rows, stride, -1, PinMode::allow_empty, os::host_pin_headroom_bytes(), "host_pin_pageable", error_out); catch → reset + error_out = e.what(), false; !ring_ → error_out = "pinned ring allocation failed", false; pending_slots_.reserve(rows); active_ = true; true.
- **`capture(logits_dev, stream)`** — !active_ || null → return; CHECK pending_slots_.size() < rows_ ("logprobs capture ring overflow"); slot = ring_.acquire(); idx = slot.slot_index(); slot.copy_d2h_and_commit(logits_dev, vocab_, stream); pending_slots_.push_back(idx).
- **`drain(tokens, emit)`** — !active_ || пусто || !emit → return; n = min(pending_slots_.size(), tokens.size()); stats_.clear()/resize(n); по j: row = ring_.wait_slot_read(pending_slots_[j]); one = span(tokens + j, 1); stats_[j] = compute_token_logprob(row.data(), vocab_, one, k_); оставшиеся слоты → wait_slot_read (дрен); pending_slots_.clear(); emit(stats_).

## src/models/common/logprob_capture.h (44 строки)

`seppia::models::LogprobCapture` — захват logprob-строк в pinned-кольце. Зависит от cuda/pinned_ring.h, seppia/engine.h.

- Публично: default ctor/dtor; copy deleted; **`active() → bool`**; **`init(vocab, k, rows, stride, error_out = null) → bool`**; **`capture(logits_dev, stream)`**; **`drain(tokens, emit)`** (emit = function<void(span<const TokenLogprob>)>).
- Приватно: int vocab_, k_, rows_, stride_; bool active_; cuda::PinnedRing<float> ring_; vector<size_t> pending_slots_; vector<TokenLogprob> stats_.

## src/models/common/logprob_math.cpp (75 строк)

`seppia::models::compute_token_logprob(row, vocab, tokens, k) → TokenLogprob`:

- row == null || vocab ≤ 0 || tokens пусто → пустой out.
- m = max из isfinite(row[i]); !isfinite(m) → return out.
- sum = Σ exp(double(v) − double(m)) по isfinite; lse = m + float(log(sum)).
- k > 0: priority_queue<Item{float, int}, WorstFirst> (сравнение: value убыв., при равенстве index возр.); пропуск не-isfinite; heap.size() < k → emplace; иначе v > heap.top().first → pop + emplace; drain в top-вектор; sort (value убыв., index возр.); out.top.push_back(Alt{id, v − lse}).
- chosen = tokens.front(); chosen ∈ [0, vocab) && isfinite(row[chosen]) → out.token_id = chosen; out.logprob = row[chosen] − lse.

## src/models/common/logprob_math.h (13 строк)

`seppia::models`: объявление **`TokenLogprob compute_token_logprob(const float* row, int vocab, span<const int32_t> tokens, int k)`**. Зависит от seppia/engine.h (тип TokenLogprob).

## src/models/common/model.h (477 строк)

Базовый интерфейс модели + рантайм-конфигурация. `seppia::models`. Зависит от cuda/dma.h, core/perf.h, lora/lora.h, models/common/{batch,vision/layout}.h, seppia/{draft,edit,engine,gpu,kv,types,model_config,weights_policy}.h, mem/layout.h. Forward: seppia::model::MoeCache, seppia::draft::SpecGate.

### ArchFamily и маски
- **`enum class ArchFamily : uint8`** — unknown = 0; inkling2; qwen3; qwen35; qwen4; llama; gemma; deepseek; nemochonk; muse_glimmer.
- **`k_arch_family_names`** — to_array<pair<string_view, ArchFamily>>; **`name_of(family)`** = lookup_name.
- static_assert kv::k_format_count < 64; draft::k_kind_names.size() < 64.
- **`kv_mask_bit(fmt) → uint64`** — idx < 64 ? 1 << idx : 0; **`drafter_mask_bit(kind)`** — аналогично.
- **`kv_mask<Formats...>(...)` / `drafter_mask<Kinds...>(...)`** — fold-or по битам.
- **`k_all_kv_mask`** = (1 << k_format_count) − 1; **`k_gqa_kv_mask`** = kv_mask(bf16, fp8, int8, seal4, seal42, seal3, seal2); **`k_sealkv_mask`** = kv_mask(seal4, seal42, seal3, seal2).

### FamilyCaps / DetectedModel / RuntimeConfig
- **`FamilyCaps`** (trivially copyable, не polymorphic) — {has_runtime = false; supports_lora = false; supports_logprobs = false; default_drafter = none; default_drafter_requires_mtp = false; supported_kv_mask = 0; supported_drafter_mask = 0; supports_native_hybrid = false; supports_peer_vram_experts = false; supports_ablation = false; supports_vision_resident = false; supports_tier_parking = true; supports_per_layer_policy = false; supports_embed_policy = false; supports_quant_override_dir = false; max_verify_nodes = 16; max_dflash2_cascade_passes = 1; BatchSpec batch}; constexpr supports_kv(fmt)/supports_drafter(kind)/supports_sealkv().
- **`DetectedModel`** — {ArchFamily family = unknown; string arch_name; ModelConfig config}.
- **`RuntimeConfig`** — {path model_path; optional paths vision_path/ple_path/drafter_path; PleIoPreference ple_io = auto_pick; optional ple_cache_bytes; vector<lora::File> loras; gpu::VisionMode vision_mode = resident; bool is_vision_explicit; optional<vision_host::Layout> vision_layout; ModelConfig model = ModelConfig::inkling2_mini(); gpu::Facts facts; gpu::Profile profile; weights::Policy policy; gpu::MemoryPlan memory_plan; size_t vram_floor_bytes/steady_vram_floor_bytes; bool has_user_vram_limit/has_explicit_vram_reserve; int max_ctx_tokens = 65536; cap_ctx_tokens = 65536; bool use_cuda_graphs = true; use_pruned_unembed = true; kv_grow = true; allow_prompt_skip = true; enable_spec = false; vector<path> extra_weights; bool verify_pack = false}. constexpr: inference_vram_floor_bytes() = has_explicit_vram_reserve ? vram_floor : (steady > 0 ? steady : vram_floor); required_vram_floor() = has_user_vram_limit ? vram_floor : nullopt; inference_required_floor() = has_user_vram_limit ? inference_vram_floor : nullopt.

### Запросы/статистика
- **`PrefillRequest`** — {span<const int32> tokens; span<const PromptImage> images; int start_pos = 0; bool record_taps = false; CancelToken cancel; int slot_id = 0; span<const int32> page_ids; int total_seq_tokens = 0; bool wants_logits = true}.
- **`SpecRoundHook`** — {function<bool(int pos_tokens, int max_verify_tokens)> before_round; function<bool(int new_pos_tokens, span<const int32> committed_tokens)> after_round; draft::SpecGate* spec_policy; function<steady_clock::time_point()> clock}.
- **`PrefillResult`** — {const float* last_logits_dev; int processed_tokens = 0; bool cancelled = false}.
- **`KvResidentRuntimeStats`** (trivially copyable) — {bool is_active; int resident_pages; uint64 hits/misses; double hit_pct}.
- **`KvMemoryStats`** (trivially copyable) — {size_t committed_bytes; reserved_bytes}.
- **`StateBundle`** (не polymorphic) — {cuda::PackPlan vram_segments; size_t host_mirror_bytes; bool requires_host_visible_sync; uint32 family_magic; uint32 schema_version = 1; vector<int32> slot_metadata}; total_bytes() = vram_segments.total_bytes + host_mirror_bytes; empty().
- **`ElasticCacheState`** (не polymorphic) — {int live_slots; max_slots; size_t spill_lent_bytes; bool partial; vector<LayerResidency> layer_residency; int direct_experts}; is_degraded() = partial || (max_slots > 0 && live < max) || spill_lent > 0.
- **`SpecStats`** — {int generated_tokens; rounds; draft_tokens; accepted_tokens; FinishReason finish = stop; bool drafter_synced = true}.
- **`finish_reason_of(cancel, stop, len, ctx = false) → FinishReason`** — stop → stop; len → length; ctx → ctx_limit; cancel → cancelled; иначе ctx_limit.

### Perf-гейты и арены
- **`init_perf_gates(facts, paths, graphs_enabled, has_s8tc_moe, is_moe = true)`** (inline) — ps = perf::state(); decode_graph.hit(graphs_enabled, "disabled by config", false); l2_on = paths.l2_evict_first && facts.has_l2_evict_first && facts.has_l2_hints_compiled; l2_hints.hit(l2_on, ..., l2_mode = "cache_hint"); prefill_gemm == pinned_algo → hit(true); иначе prefers_pinned_prefill_gemm → hit(false, "heuristic cuBLASLt", false); is_moe → moe_mma.hit(paths.moe_mma == block_scaled_120a || has_s8tc_moe, "bf16 dequant MMA", false); иначе hit(false, "dense model", false).
- **`arena_backings(arenas...) → vector<gpu::Backing>`** (inline variadic) — {{data, capacity_bytes}...}.

### class Model (абстрактный)
- virtual dtor; pure virtual: config/facts/paths/stream/edit_plan/resolved_policy/model_hash/family_name/default_model_id/vocab_size/max_ctx_tokens/clamp_max_ctx_tokens/kv_format/has_vision/has_drafter/has_width(int m)/verify_widths/shared_drafter_weights/bind_drafter/batch_spec/init_batch_pool/warm_batch_graphs/reset_state/reset_slot/set_slot_modifiers/copy_slot/set_inputs/run_step(int m)/run_step_eager/run_greedy_step1/decode_logits/prefill/run_spec_decode/copy_logits_to_host/clear_caches/kv_memory_stats.
- с дефолтами: sync_pending_draft_prompt; recover; family_caps() = {}; **default_drafter_kind()** (caps.default_drafter == none → none; requires_mtp && !has_native_mtp → none; иначе caps.default_drafter); logits_row_stride() = vocab_size; kv_bytes_for(ctx) = kv::total_bytes(kv_format, ctx, config); vision_grid() = {}; supports_sliced_vision() = false; vision_tile_px() = grid.tile_px; vision_encode_scratch_bytes(images) (пусто/нет vision → 0; иначе logic_error); recurrent_state_dtype() = fp32; has_native_mtp() = false; pruned_unembed_active() = false; make_native_drafter → nullptr; working_arenas() = {}; grow_kv_pages/shrink_kv_pages → batch_spec().mapped_kv_pages; set_slot_pages/copy_kv_pages/invalidate_kv_pages/host_kv_pages_bytes (0)/pack_host_kv_pages/unpack_host_kv_pages — no-op; kv_resident_stats() = {}; sample_logits_row → {}; prefill_batch — цикл prefill; supports_logprobs() = family_caps().supports_logprobs; supports_paged_solo_spec() = false; prepare_transfer/describe_state_bundle (false)/finalize_unpack/apply_slot_metadata (metadata.empty()); can_sleep_to_ram() = false; sleep_to_ram/wake_from_ram → false; invalidate_graphs() {}; spill_stats() = {}; expert_cache() → nullptr; bind_expert_dispatch → logic_error("no expert cache"); elastic_cache_state() = {}; effective_prefill_chunk_tokens() → 0.
- **`resolve_seed(optional<uint64> seed) → uint64`** (inline) — seed ?: thread_local mt19937_64 (random_device seed_seq)().

## src/models/common/moe_lora.h (39 строк)

`seppia::model`. Зависит от core/check.h, kernels/moe/moe.h, lora/lora.h.

- **`load_expert_lora_proj<AllocFn, RecordFn>(stack, key, expected_rows, dst LoraProj*, dst_n int&, alloc_dev, stream, uploader, on_applied, tag) → void`** (template) — key пустой || lora::active_linear(stack, key) == null → return; bytes = lora::moe_factor_bytes(stack, key); 0 → return; mem = alloc_dev(bytes); items = lora::read_moe_factors(stack, key, mem, stream, uploader); CHECK dst != null, dst_n ≥ 0, dst_n + items.size() ≤ ExpertLora::k_max_adapters; по mf: CHECK mf.row_offset == 0 && mf.out_rows == expected_rows; dst[dst_n++] = LoraProj{mf.a, mf.b, mf.a_experts, mf.b_experts, mf.rank, mf.scale}; on_applied(key, bytes).

## src/models/common/probe.h (131 строк)

JSON/GGUF-зонды конфигурации моделей. `seppia::models`. Зависит от weights/io/gguf.h, models/common/registry.h, weights/layout.h, nlohmann/json.

- **`JsonProbeView`** — {const json& root; const json& text}.
- **`json_int(j, key, fallback) → int`** — find; не integer → fallback; get<int>.
- **`json_float(j, key, fallback) → float`** — не number → fallback; get<float>.
- **`gguf_int(file, prefix, suffix, fallback) → int`** — prefix пустой → fallback; key = prefix + suffix; kv_u64 → kv_i64 → fallback.
- **`gguf_float(file, prefix, suffix, fallback) → float`** — kv_f64 → fallback.
- **`gguf_u64_arr(file, prefix, suffix) → vector<uint64>`** — gguf_u64_array(prefix + suffix).
- **`parse_common_json(view, cfg)`** — hidden = hidden_size; num_layers = num_hidden_layers; q_heads = num_attention_heads; kv_heads = num_key_value_heads (fallback kv_heads > 0 ?: q_heads); derived_hd = hidden/q_heads; head_dim = head_dim (fallback head_dim > 0 ?: derived_hd); inter_size = moe_intermediate_size → intermediate_size; experts = num_experts → num_local_experts → n_routed_experts; top_k = num_experts_per_tok; vocab_size; max_position_embeddings; sliding_window; rope_theta = rope_theta; partial_rotary = partial_rotary_factor; rope_parameters-объект → rope_theta/partial_rotary_factor; partial_rotary > 0 && head_dim > 0 → rotary_dim = int(partial·head_dim + 0.5); rms_norm_eps; root.vision_config-объект → has_vision = true.
- **`parse_common_gguf(file, pfx, cfg)`** — hidden = embedding_length; num_layers = block_count; q_heads = attention.head_count; kv_heads = attention.head_count_kv; head_dim = attention.key_length (fallback derived); inter_size = expert_feed_forward_length → feed_forward_length; experts = expert_count; top_k = expert_used_count; rope_theta = rope.freq_base; rms_norm_eps = attention.layer_norm_rms_epsilon; sliding_window = attention.sliding_window; max_position_embeddings = context_length; tokenizer.ggml.tokens (vocab_size == 0) → size; vocab_size key > 0 → override; rotary_dim = rope.dimension_count.
- **`finalize_standard_transformer(view, cfg)`** — vocab_padded == 0 → vocab_size; num_visits = num_layers; full_cnt = num_layers; view: layer_types-массив → full_cnt = count "full_attention"; иначе full_attn_interval > 0 → num_layers/interval; без view: interval → num_layers/interval; full_visits = full_cnt; sliding_visits = 0; rope_kind = neox.

## src/models/common/pruned_head.h (154 строки)

Pruned-unembed head. `seppia::model::PrunedHead`. Зависит от cuda/{probe,buffer}.h, core/{log,perf}.h, kernels/head/pruned_unembed.h, seppia/{gpu_facts,vram}.h.

- Поля: DeviceBuffer index_buf/ws_buf; pruned::Index index; pruned::Workspace ws; weights::Dense weights; bool ready. Copy/move deleted.
- **`reset()`** — ready = false; index/ws/weights = {}; reset буферов.
- **`handle() → pruned::Handle`** — {index, ws, weights, ready}.
- **`argmax_rows(x_bf16, rows, out_ids, stream, stats_dev = null, softcap = 30.0f, max_prob_out = null, vocab_limit = 0)`** — чанками по pruned::k_max_rows: pruned::argmax(x + r0·weights.cols, cur, weights, index, out_ids + r0, ws, stream, stats_dev, softcap, max_prob_out + r0, vocab_limit).
- **`topk_rows(x_bf16, rows, top_k, ids_out, vals_out, stream, stats_dev = null, round_bf16_out = true, active_k_dev = null)`** — чанками по k_max_rows: pruned::topk(x + r0·cols, cur, top_k, weights, index, ids + r0·top_k, vals + r0·top_k, ws, stream, stats_dev, round_bf16_out, active_k_dev).
- **`supports(w) → bool`** (static constexpr) — pruned::supports_weights(w).
- **`can_use(enabled, w)`** — enabled && supports(w).
- **`reserve_bytes(w, vocab_rows) → size_t`** — ready || !supports → 0; иначе pruned::reserve_bytes(w, vocab_rows).
- **`try_init(enabled, w, vocab_rows, facts, stream, vram_floor_bytes = 0, oom_msg = "insufficient free VRAM for pruned unembed index", headroom_bytes = 0) → bool`** — !can_use → false; init(...).
- **`guard_floor_bytes(vram_floor, headroom)`** — max.
- **`fits_usable_vram(usable, idx_bytes, ws_bytes)`** — idx > 0 && ws > 0 && usable ≥ sat_add(idx, ws).
- **`fits_vram(cuda_free, nvml_free, has_nvml_free, vram_floor, headroom, idx_bytes, ws_bytes)`** — usable = vram::usable_above_floor(..., guard_floor); fits_usable_vram.
- **`report_oom(oom_msg)`** (static) — msg непустой → log::warn; perf::state().note_engine("pruned_unembed_oom", oom_msg).
- **`init(w, vocab_rows, facts, stream, headroom_bytes, oom_msg, vram_floor_bytes = 0) → bool`** — ready || !supports → ready; (rows, idx_bytes, ws_bytes) = pruned::allocation(w, vocab_rows); rows ≤ 0 → false; usable_vram = cuda::available_vram_above_floor(-1, guard_floor); !fits → report_oom + false; try: DeviceBuffer next_idx/next_ws; next_index = pruned::bind_index(next_idx.data(), idx_bytes, rows, w.cols, facts.sms, pruned::default_mma_mode(facts.cc_major)); next_workspace{next_ws.data(), ws_bytes}; sliced = w; sliced.rows = rows; pruned::build(sliced, next_index, stream); move в поля; ready = true; true; catch admission::Exhausted → report_oom + false.

## src/models/common/reclaim.cpp (214 строк)

Реализация reclaim-логики VRAM. `seppia::models`. Зависит от reclaim.h, core/perf.h, cuda/{arena,check,graph,probe,vmm}.h, models/common/{elastic,model,spill_moe}.h, seppia/draft.h.

- **`drain_reclaim_teardown(stream)`** — cuda::drain_teardown.
- **`~VramLoan`** — release.
- **move-ctor / move-assign** — std::exchange всех полей (assign сначала release).
- **`VramLoan::release()`** — !armed_ → did_reclaim_ = false, return; armed_ = false; did_reclaim_ = false; try: spill_moe_ → lent_bytes() > prev_lent → set_kv_lend_bytes(prev_lent, stream); иначе moe_bank_ → lent > prev → restore_vram(prev, stream); catch → cudaGetLastError; сброс полей.
- **`reclaim_vram(targets, need_bytes) → VramLoan`** — need == 0 → пустой loan; spill = targets.spill_moe ?: (moe_bank ? moe_bank->spill : null); bank = (spill == null && moe_bank && has_planes) ? moe_bank : null; has_live_scratch = any arena capacity > 0; флаги reservoir_cleared/scratch_released/caches_cleared/moe_lent; цикл for(;;): free_above_floor = cuda::try_available_vram_above_floor(-1, floor); res_bytes = !reservoir_cleared && reservoir ? cached_bytes : 0; can_scratch = !scratch_released && has_live_scratch; can_caches = !caches_cleared && (model || drafter); can_moe = !moe_lent && ((spill && !is_fallback_vmm) || (bank && has_planes)); prev_lent = can_moe ? (spill ? lent_bytes : bank->lent_bytes) : 0; step = next_reclaim_step({free, need, res_bytes, can_scratch, can_caches, can_moe, prev_lent, mode, floor = 0}); switch: none → deficit > 0 → perf note "vram_reclaim_tight" → return loan; clear_reservoir → reservoir->clear(), флаг, loan.did_reclaim_ = true; release_scratch → sync_setup(stream); по аренам capacity > 0 → resize(0, stream); флаг; lend_moe → moe_lent = true; actual = prev_lent; spill: pending_spill_settle_rows > 0 → settle_accepted(rows), сброс; actual = spill->set_kv_lend_bytes(target_lent, stream); actual > prev →armed loan (spill_moe_, stream_, prev_lent, lent, armed, did_reclaim); bank: actual = bank->lend_vram(target_lent, stream, reservoir); actual > prev →armed loan; reservoir cached > 0 → clear + флаг; clear_caches → sync_setup; model->clear_caches(); drafter->clear_caches(); cuda::trim_device_mem_pools(stream); флаг.
- **`grow_arena(arena, need_bytes, targets) → VramLoan`** — need ≤ capacity → пустой; delta = need − capacity; local_targets = targets; scratch == &arena → null; loan = reclaim_vram(local_targets, delta); arena.resize(need, targets.stream); return loan.

## src/models/common/reclaim.h (172 строки)

Объявления reclaim. `seppia::models`. Зависит от core/checked.h, seppia/{gpu_facts,memory_cost,types}.h. Forward: cuda::{Arena, VmmReservoir}, draft::Drafter, model::MoeCache, Model, SpillMoe.

- **`enum class ReclaimMode : uint8`** — advisory = 0; strict_floor = 1.
- **`enum class ReclaimAction : uint8`** — none = 0; clear_reservoir; release_scratch; lend_moe; clear_caches.
- **`ReclaimStep`** (trivially copyable) — {action = none; size_t deficit_bytes; target_lent_bytes}.
- **`ReclaimState`** (trivially copyable) — {optional<size_t> free_vram_bytes; size_t need_bytes; reservoir_bytes; bool can_release_scratch; can_clear_caches; can_lend_moe; size_t prev_lent_bytes; ReclaimMode mode = advisory; size_t floor_bytes}.
- **`next_reclaim_step(state) → ReclaimStep`** (constexpr) — need == 0 → {}; !free_vram → strict_floor → runtime_error("reclaim: cannot verify configured VRAM limit"), иначе {}; required = sat_add(need, floor); deficit = vram::vram_reclaim_deficit_bytes(required, free); deficit == 0 → {}; reservoir > 0 → {clear_reservoir, deficit, 0}; can_release_scratch → {release_scratch, ...}; can_lend_moe → {lend_moe, deficit, sat_add(prev_lent, deficit)}; can_clear_caches → {clear_caches, ...}; strict_floor → runtime_error("reclaim: request exceeds configured VRAM limit"); иначе {none, deficit, 0}.
- **`should_release_vision_scratch(mode, loan_armed, did_reclaim) → bool`** — dynamic || loan_armed || did_reclaim.
- **`ReclaimTargets`** — {Stream stream; size_t vram_floor_bytes; ReclaimMode mode = advisory; cuda::VmmReservoir* reservoir; array<cuda::Arena*, 4> scratch_arenas; model::MoeCache* moe_bank; SpillMoe* spill_moe; int* pending_spill_settle_rows; Model* model; draft::Drafter* drafter}.
- **`class VramLoan`** ([[nodiscard]]) — default ctor; dtor; copy deleted; move noexcept; is_armed/did_reclaim/borrowed_bytes (armed && lent > prev ? lent − prev : 0; test-hook); release; friend reclaim_vram. Приватно: moe_bank_, spill_moe_, stream_, prev_lent_bytes_, lent_bytes_, armed_, did_reclaim_.
- **`reclaim_vram(targets, need_bytes) → VramLoan`**; **`grow_arena(arena, need_bytes, targets) → VramLoan`** ([[nodiscard]]).
- **`template <Encoder> class VisionScratchGuard`** — ctor(encoder, stream, release_on_exit = true); dtor → release; copy deleted; release: encoder null → return; stream → drain_reclaim_teardown; if constexpr (requires Encoder::release_scratch()) → encoder_->release_scratch(); encoder_ = null.
- **`drain_reclaim_teardown(stream)`** (объявление).

## src/models/common/registry.cpp (482 строки)

Реестр семейств моделей. `seppia::models`. Зависит от core/os.h, registry.h, core/{check,json}, weights/io/{checkpoint,gguf}.h, models/common/{footprint,probe}.h, text/chat.h, probe_headers.inc (включение заголовков семейств), nlohmann/json.

### Внутреннее (анонимный неймспейс)
- **`standard_transformer_json(view, cfg)`** — finalize_standard_transformer(&view, cfg).
- **`standard_transformer_gguf(file, prefix, cfg)`** — finalize_standard_transformer(null, cfg).
- **`resolve_json_arch(root, text) → string`** — root.model_type (string) → arch_str; probe_family(arch) == null → text.model_type → если найден, заменить; всё ещё null → root.architectures[0] (string).
- **`parse_json_config(root, out DetectedModel&)`** — text = root.text_config (object) ?: root; view{root, text}; out.arch_name = resolve_json_arch; fam = probe_family(arch_name); null → перебор families(): matches_json(view) → fam (arch_name пустой → имя семьи); out.family = fam ? id : unknown; cfg = fam->default_config() ?: ModelConfig{}; parse_common_json(view, cfg); fam == null → finalize_standard_transformer; иначе fam->parse_json; out.config = cfg.
- **`parse_gguf_config(file, out)`** — arch = file.kv_string("general.architecture") ?: ""; out.arch_name = arch; fam = probe_family(arch); out.family; cfg = default ?: {}; pfx = arch.empty() ? "" : arch + "."; parse_common_gguf(file, pfx, cfg); fam null → finalize_standard_transformer(null); иначе fam->parse_gguf(file, pfx, cfg); out.config.
- **`registered_dialects(preferred) → vector<ChatDialect>`** — fam(preferred)->chat_dialect → push; затем все семьи с chat_dialect != preferred.
- **`RegistryState`** — {mutex mu; array<MakeRuntimeFn, k_arch_family_names.size()> factories{}}; **`registry_state()`** — static.
- **`scan_sidecar_drafter_dir(root, model_file, family) → optional<path>`** — root пустой/не директория → nullopt; directory_iterator: файл/директория; пропуск совпадения с model_file (сравнение + fs::equivalent); name = ascii_lower(filename); is_sidecar_drafter_entry(name, is_file) → matches; sort по (sidecar_quant_rank, filename); по кандидатам: kind = family.drafter_for_path(candidate) (catch runtime_error → continue); kind != none && != dflash2 → return candidate.

### Публичные функции
- **`families() → span<const Family>`** — static k_families[]: #include "probe_entries.inc" + qwen3/llama/gemma (matches_arch = подстрока в lower-arch; parse_json/gguf = standard_transformer_*); static_assert size + 1 == k_arch_family_names.size().
- **`find_family(id)`** — линейный поиск по id.
- **`probe_family(arch_name)`** — пустой → null; low = ascii_lower; matches_arch(low).
- **`has_runtime(id)`** — fam && caps.has_runtime.
- **`classify_arch(name)`** — probe_family ? id : unknown.
- **`detect_model(model_path) → DetectedModel`** — пустой → invalid_argument; resolved = resolve_model_path; open_gguf_meta → parse_gguf_config → return; read_optional_meta_text("config.json") → json_checked → parse_json_config → return; "params.json" → то же; иначе пустой out.
- **`discover_sidecar_drafter(family, model_path)`** — пустой/fam/drafter_for_path null → nullopt; dirs = sidecar_search_dirs(model_path); primary_dir пустой → nullopt; scan(primary) → found; parent_dir → scan.
- **`resolve_vision(family, in) → VisionSource`** — vision_mode == off → {}; fam/probe_vision null → in.vision_path ? invalid_argument("model does not support vision") : {}; inspect lambda (path, optional): Bundle(path) (catch runtime_error → optional ? {} : throw); layout = probe_vision(bundle, in); !resident_bytes → {}; fmt = profile.precision.vision; fmt && fmt != layout.format → invalid_argument; return {path, layout}; in.vision_path → пустой → invalid_argument; inspect; !path → invalid_argument("incompatible vision checkpoint"); model_path пустой → {}; model = resolve_model_path; inspect(model) → path ? return; probe_sidecar_ggufs(model, is_mmproj_gguf, true) → inspect(candidate, true).
- **`probe_footprint(detected, in)`** — effective = in; effective.config.hidden == 0 → = detected.config; return probe_footprint(detected, effective, resolve_vision(detected.family, effective)).
- **`probe_footprint(detected, in, vision)`** — fam CHECK probe_footprint != null; fp = fam->probe_footprint(in); fp.supports_tier_parking = caps.supports_tier_parking; fp.vision_bytes = vision.layout.resident_bytes; fp.vision_dynamic_peak_bytes = vision.layout.stage_bytes.
- **`load_chat_format(model_path)`** — resolved; preferred = try detect_model(resolved).family catch ...; dialects = registered_dialects(preferred); text::ChatFormat::load(resolved, dialects).
- **`register_factory(family, factory)`** — idx = family; CHECK idx < factories.size(); lock; factories[idx] = factory.
- **`validate_family_plan(family, plan)`** — fam null → return; !supports_peer_vram_experts → expert_layers с peer_vram_slots > 0 → invalid_argument; supported_kv_mask != 0 && ((is_sealed(resolved_kv_format) && !supports_sealkv) || !supports_kv(format)) → invalid_argument; vision_mode != off && probe_vision == null → invalid_argument; spec_plan && supported_drafter_mask != 0 && !supports_drafter(kind) → invalid_argument.
- **`validate_family_plan(family, plan, policy, base_dense)`** — выше; !supports_quant_override_dir && policy.quant_override_dir непустой → invalid_argument; !supports_embed_policy && policy.embed != bf16 → invalid_argument; !supports_per_layer_policy: has_override(wproj/wo) (any fmt != base_dense) → invalid_argument.
- **`open_model(cfg, edit_plan) → unique_ptr<Model>`** — detected = detect_model(cfg.model_path); fam null || !has_runtime → runtime_error("unsupported model architecture"); effective = cfg; effective.model.hidden == 0 → detected.config; !loras.empty() && !supports_lora → invalid_argument; supported_kv_mask != 0 && !supports_kv(precision.kv) → invalid_argument; drafter != none && mask != 0 && !supports_drafter → invalid_argument; vision_mode != off && !vision_layout → FootprintProbeInput{model_path, vision_path, model, profile(+vision_mode), facts}; source = resolve_vision; !source.path && is_vision_explicit → invalid_argument("requested vision unavailable"); source.path → vision_path/vision_layout/precision.vision = layout.format; иначе vision_mode = off; validate_family_plan(family, memory_plan, policy, precision.dense); fn = registry_state().factories[idx] (под lock); fn null → runtime_error; return fn(effective, move(edit_plan)).

## src/models/common/registry.h (107 строк)

Объявления реестра семейств. `seppia::models`. Зависит от mem/layout.h, models/common/{model,vision/layout}.h. Forward: weights::gguf::File, text::{ChatDialect, ChatFormat}, JsonProbeView.

- **`enum class EmbedResidency : uint8`** — vram = 0; mapped_host = 1; pinned_host = 2.
- **`embed_needs_host_stage(residency) → bool`** — residency == pinned_host.
- **`FootprintProbeInput`** — {path model_path; optional vision_path/ple_path/drafter_path; vector<path> extra_weights; vector<lora::File> loras; ModelConfig config; gpu::Profile profile; bool has_drafter = false; use_pruned_unembed = true; gpu::Facts facts; bool supports_nvfp4_gemm = false; int drafter_vocab_override = 0; drafter_tap_count = 0; gpu::DenseRepackMode dense_repack = auto_pick; optional<weights::Policy> weight_policy; optional<gpu::HostSnapshot> host; optional<size_t> vram_budget_bytes}.
- **`VisionSource`** — {optional<path> path; vision_host::Layout layout}.
- **`MakeRuntimeFn`** = unique_ptr<Model>(*)(const RuntimeConfig&, weights::edit::Plan).
- **`Family`** (trivially copyable, не polymorphic) — {ArchFamily id = unknown; string_view name; bool (*matches_arch)(string_view) noexcept; ModelConfig (*default_config)() noexcept; void (*parse_json)(const JsonProbeView&, ModelConfig&); void (*parse_gguf)(const gguf::File&, string_view, ModelConfig&); const text::ChatDialect& (*chat_dialect)() noexcept; gpu::ModelFootprint (*probe_footprint)(const FootprintProbeInput&); bool (*matches_json)(const JsonProbeView&) noexcept; Sampling (*default_sampling)(); FamilyCaps caps; draft::Kind (*drafter_for_path)(const path&); vision_host::Layout (*probe_vision)(const Bundle&, const FootprintProbeInput&)}.
- Функции: families/find_family/probe_family/has_runtime/classify_arch/detect_model/discover_sidecar_drafter/resolve_vision/probe_footprint (×2)/load_chat_format/register_factory/validate_family_plan (×2)/open_model — см. .cpp.
## src/models/common/sampler.cpp (946 строк)

Реализация сэмплера. `seppia::models`. Зависит от sampler.h, core/perf.h, kernels/head/pruned_unembed.h, models/common/{footprint,logprob_math,model}.h.

### Внутреннее (анонимный неймспейс)
- `k_align = 256`; **`BumpCalc`** — {size_t bytes; add(n, align = k_align) → off (align_up + возврат офсета)}.
- **`prepare_slots<Fn>(runtime, first_slot, slots, rows, dispatch)`** — spec = runtime.batch_spec(); CHECK-условия (first_slot ∈ [0, max_slots), slots ∈ [1, min(max_slots − first_slot, k_max_active_slots)], rows ∈ [slots, k_max_spec_verify_rows], page_tokens ≥ 1) → invalid_argument; inputs(slots); pages(rows) = iota 0..; clear-лямбда: sync_setup; по слотам reset_slot + set_slot_pages({}); sync_setup; try: offset/page = 0; по слотам i: count = rows/slots + (i < rows % slots); need = ceil_div(count, page_tokens); page + need > mapped_kv_pages → logic_error("preparation batch exceeds mapped KV pages"); reset_slot; set_slot_pages(span(pages).subspan(page, need)); inputs[i] = {slot_id = first_slot + i, draft_tokens = count − 1, offset_rows = offset}; dispatch(inputs); catch → clear + throw; clear.
- **`prepare_solo(runtime, rows, dispatch)`** — prepare_slots(0, 1, rows, лямбда: tokens(rows); dispatch(tokens)).
- **`prepare_batch(runtime, WarmBatch)`** — деструктуризация {slots, rows, head, record_taps, use_tree, allow_graph, first_slot}; prepare_slots; masked = head == masked; stride = masked ? ceil_div(vocab, 32) : 0; masks(slots·stride, ~0u); trees(use_tree ? slots : 0); sampling(slots); drafts(rows − slots); по слотам: use_tree → trees[i] = make_linear_tree_spec(1 + draft_tokens); greedy/masked → temperature = 0; topk → top_k = pruned::k_max_top_k; has_bitmask = masked; step_batch({bucket_slots = slots, verify_bucket_rows = rows > slots ? rows : 0, active_slots, total_rows, slots, sampling, draft_token_ids, slot_trees, bitmasks_host, bitmask_stride_words, record_taps, allow_graph}); any slot_errors != none → runtime_error("invalid decode result during graph preparation").
- **`prepare_decode(runtime, slots, fast_head, record_taps, first_slot, warm_dense)`** — prepare_batch({slots, slots, first_slot}); slots == 1 && first_slot == 0 → head = masked + prepare_batch; fast_head: (solo || warm_dense) → dense + prepare_batch; head = topk + prepare_batch; record_taps → greedy + record_taps = true + prepare_batch; (fast_head && warm_dense) → dense + prepare_batch.
- **`prepare_verify(runtime, slots, rows, fast_head, record_taps, use_tree, warm_dense)`** — greedy; fast_head → topk (+ dense если warm_dense); use_tree → greedy с use_tree = true (+ topk с use_tree если fast_head).
- **`fill_constrained_bitmasks(constraint, draft_tokens, host_dst, words, stride_words) → bool`** — null → false; rows = draft_tokens.size() + 1; CHECK rows ≤ 32; RollbackGuard (mark = constraint->checkpoint(); dtor → rollback_to(mark)); any_masked = false; unmasked_bits = 0; по r: row_dst = host_dst + r·stride; constraint->is_active() && fill_bitmask(row_dst, words) → any_masked = true; иначе unmasked_bits |= 1 << r; r < draft_tokens.size() → constraint->accept(draft_tokens[r]); !any_masked → false; по r: unmasked-бит → memset(row_dst, 0xFF, words·4); true.
- **`apply_single_bitmask(bm, logits_dev, dst_logits_dev, vocab, stride, constraint, stream) → const float*`** — !constraint/!is_active → logits_dev; !fill_bitmask(host_words, words) → logits_dev; logits != dst → cudaMemcpyAsync D2D (vocab·4); H2D bm.host_words → bm.dev_words (words·4); kernels::head::apply_bitmask(dst, dev_words, 1, vocab, stride, bm.stride_words, stream); return dst.
- **`apply_batch_bitmask(bm, logits_dev, vocab, stride, draft_tokens, constraint, stream)`** — !fill_constrained_bitmasks → return; rows = draft_tokens.size() + 1; bytes = rows·stride·4; H2D; apply_bitmask(logits, dev_words, rows, vocab, stride, stride_words, stream).

### Sampler
- **dtor** — stage_h2d_inflight_ → drain_teardown(stage_h2d_ev_); bias_h2d_inflight_ → drain_teardown(bias_h2d_ev_).
- **`per_slot_state_bytes/per_verify_row_bytes(vocab)`** — делегирование sampler_per_slot_state_bytes/sampler_per_verify_row_bytes.
- **`init(vocab_size, max_slots, max_rows, stream, default_softcap = 0, pruned_max_m = k_max_rows, pruned_max_k = k_max_top_k)`** — CHECK vocab > 0, max_slots ∈ [1, k_max_active_slots], max_rows ∈ [max_slots, k_max_spec_verify_rows], stream != null; поля; bitmask_words_ = (vocab + 31)/32; bitmask_stride_words_ = align_up(words, 64); head_wb = kernels::head::workspace_bytes(max_rows); BumpCalc dev: off_in (k_max_active_slots·SlotInput), off_samp (SlotSampling), off_mods (SlotModifierArgs), off_draft (k_max_spec_verify_rows·i32), off_out (i32), off_acc (slots·i32), off_err (slots·SlotError), off_tree_commits (slots·SlotTreeCommit), off_bm (max_slots·stride·4), off_counts (max_slots·vocab·4), off_ptok (k_penalty_chunk_tokens·4), off_bids/off_bvals (max_slots·k_max_logit_bias·4/float), off_single (vocab·4), off_hws (head_wb.scratch_bytes), off_hzero (counter_bytes); dev_arena_.resize; указатели dev_*; head_ws_{scratch, scratch_bytes, counters, counter_bytes}; memsetAsync dev_slot_modifiers_ (0); memsetAsync dbase + off_out (off_bm − off_out); dev_modifiers_dirty_slots_ = 0; counter_bytes > 0 → memset counters; BumpCalc host (hoff_in/samp/mods/draft/out/acc/err/tree_commits/bm/ptok/bids/bvals); drain stage/bias events; host_pinned_ = {}; host_pageable_.clear(); события stage_h2d_ev_/bias_h2d_ev_ (cudaEventDisableTiming); pinned = cuda::try_pin(host.bytes, 0, null, "slot_meta_pageable") → host_pinned_/host_base_; иначе perf note_engine "slot_meta_pageable" + host_pageable_.resize; host_*-указатели; fill_n(host_slot_modifiers_, k_max_active_slots, {}); slot_penalties_.assign(max_slots_, {}); host_logprobs_.clear(); logprob_row_pinned_ = {}; host_logprob_row_.clear().
- **`reset_slot(slot_id, stream)`** — границы; sp = slot_penalties_[slot]; had_penalties; sp = {}; had && dev_penalty_counts_ → memsetAsync(slot_counts_dev, 0, vocab·4, stream).
- **`copy_slot(dst, src, stream)`** — границы/равенство → return; slot_penalties_[dst] = [src]; dst.has_penalties → cudaMemcpyAsync D2D counts; dst.num_biases > 0 → D2D bias_ids + bias_vals (num_biases·4).
- **`set_slot_modifiers(slot_id, sampling, history_ids, stream)`** — CHECK границы; sp = {}; sp.params = PenaltyParams{presence_penalty, frequency_penalty, repeat_penalty}; sp.has_penalties = sampling.has_penalties(); sp.repeat_last_n; !logit_bias.empty(): off = slot·k_max_logit_bias; bias_h2d_inflight_ → sync_stage(bias_h2d_ev_); по (id, bias): num_biases ≥ k_max_logit_bias → break; id < 0 || ≥ vocab || bias == 0 || !finite → continue; host ids/vals; num_biases > 0 → cudaMemcpyAsync H2D ids + vals; try record bias_h2d_ev_ + inflight = true; catch → drain_teardown + inflight = false + throw; sp.active = has_penalties || num_biases > 0; !has_penalties → return; memsetAsync counts 0; repeat_last_n > 0 → ring.reserve; !history_ids.empty(): seed_span = history_ids (обрезка до repeat_last_n); repeat_last_n > 0 → ring.assign(seed) + ring_head = 0; чанками по k_penalty_chunk_tokens: memcpy host_penalty_tokens_; cudaMemcpyAsync H2D; kernels::head::update_token_counts(counts, tokens, chunk, 1, vocab, stream); sync_download; сброс inflight-флагов.
- **`slot_has_modifiers(slot_id)`** — границы; slot_penalties_[slot].active.
- **`slot_uses_modifiers(req, slot_idx)`** (приватно) — idx ∈ [0, active_slots); sampling.has_modifiers || slot_has_modifiers(slot_id).
- **`select_graph_key(req, has_pruned, has_s8tc_q6k) → SamplerGraphKey`** — can_fast_head = active_slots > 0; max_top_k = 0; по слотам: has_slot_modifiers; slot_wants_lp = wants_logprobs(sampling); key.has_bitmask/has_modifiers/has_logprobs |= ...; has_gumbel |= has_gumbel_coupling || temperature > 0; bitmask/modifiers/logprobs → can_fast_head = false, continue; is_greedy = temperature ≤ 0 || top_k == 1; requested_top_k = is_greedy ? 1 : top_k; requested ≤ 0 || > pruned_max_k_ → can_fast_head = false; иначе max_top_k = max; can_fast_head && max_top_k > 0 && !bitmask/modifiers/logprobs → total_rows = verify_bucket_rows > 0 ?: bucket_slots; HeadQuery{m = total_rows, top_k = max_top_k, pruned_max_m/k, has_pruned, has_s8tc_q6k}; key.head_path = select_head_path(query); key.pruned_top_k = head_path == dense ? 0 : max_top_k; иначе dense_logits/0.
- **`stage_request(req, stream)`** — CHECK bucket_slots ∈ [1, k_max_active_slots], active_slots ∈ [0, bucket_slots]; stage_h2d_inflight_ → sync_stage; по slot_idx < bucket_slots: host_slot_modifiers_[i] = {}; i < active_slots → host_slot_inputs_/sampling_ = req; softcap ≤ 0 && default_softcap_ > 0 → softcap = default; slot_uses_modifiers → any_modifiers = true; penalty.active → mod_desc{has_penalties, penalties, counts_dev, num_biases, bias_ids_dev/bias_vals_dev}; иначе пустые SlotInput/SlotSampling; cudaMemcpyAsync H2D dev_slot_inputs_/dev_slot_sampling_ (bucket_slots); any_modifiers → H2D dev_slot_modifiers_ + dev_modifiers_dirty_slots_ = max(..., bucket_slots); иначе dirty > 0 → обнулить host-хвост + H2D dirty-область + dirty = 0; !draft_token_ids.empty() → draft_count = min(size, k_max_spec_verify_rows); memcpy host; H2D dev_draft_token_ids_; bitmasks_host && stride > 0 && active_slots > 0 → по слотам memcpy copy_words = min(stride, bitmask_stride_words_); H2D dev_bitmasks_ (active·stride·4); stage_h2d_ev_.record (try/catch → drain_teardown + throw).
- **`stage_prefill_slot(slot_id, start_pos, token_count, stream)`** — CHECK initialized/slot/token_count ∈ [1, max_rows]; sync stage; host_slot_inputs_[0] = {slot_id, token_id = 0, seq_tokens = start_pos, new_page_id = −1, new_logical_page = −1, draft_tokens = token_count − 1, offset_rows = 0}; H2D sizeof(SlotInput); host_slot_accepted_tokens_[0] = token_count; H2D 4 байта; record event.
- **`emit_apply_and_sample(logits_dev, stride, req, stream, has_modifiers = true, slot_trees_dev = null)`** — has_modifiers → kernels::head::apply_slot_modifiers_slots(logits, bucket_slots, vocab, stride, dev_slot_inputs_, dev_slot_modifiers_, dev_draft_token_ids_, stream); bitmasks_dev = dev_bitmasks_ && stride_words > 0 ? dev_bitmasks_ : null; req.is_spec_verify() → kernels::head::verify_coupled(logits, bucket_slots, verify_bucket_rows, vocab, stride, dev_slot_inputs_, dev_slot_sampling_, dev_draft_token_ids_, bitmasks_dev, stride_words, dev_sampled_tokens_, dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream, slot_trees_dev, slot_trees_dev ? dev_slot_tree_commits_ : null); иначе kernels::head::sample_slots(logits, bucket_slots, vocab, stride, dev_slot_inputs_, dev_slot_sampling_, bitmasks_dev, stride_words, dev_sampled_tokens_, dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream).
- **`emit_sample_argmax(argmax_dev, req, stream, slot_trees_dev = null)`** — kernels::head::verify_coupled_argmax_slots(...).
- **`emit_sample_topk(topk_ids_dev, topk_vals_dev, top_k, req, stream, slot_trees_dev = null)`** — kernels::head::verify_coupled_topk_slots(...).
- **`commit_slot_tokens(slot_id, tokens, stream)`** — границы/пусто → return; !sp.has_penalties → return; n = tokens.size(); CHECK n·2 ≤ k_penalty_chunk_tokens; memcpy host_penalty_tokens_; repeat_last_n > 0: по токенам — ring неполон → push_back; иначе host_penalty_tokens_[n + evicted] = ring[ring_head]; ++evicted; ring[ring_head] = tok; ring_head = (ring_head + 1) % cap; total = n + evicted; H2D dev_penalty_tokens_; update_token_counts(counts, tokens, n, 1, vocab, stream); evicted > 0 → update_token_counts(counts + n, evicted, −1, vocab, stream); sync_download; сброс inflight-флагов.
- **`download_and_commit(req, stream, logits_dev = null, logits_stride_elems = 0) → BatchResult`** — out_rows = max(total_rows, active_slots); out_rows > 0 → D2H sampled_tokens; active_slots > 0 → D2H accepted_tokens + slot_errors (+ tree_commits если has_batch_trees); sync_download; сброс inflight; any_logprobs = любой wants_logprobs; host_logprobs_.clear(); any_logprobs && logits_dev && stride ≥ vocab → resize(active_slots); row_bytes = vocab·4; lp_row_dst: logprob_row_pinned_ достаточно → data; иначе try_pin(row_bytes, 0, null, "logprob_row_pageable") → pinned; иначе perf note_engine "logprob_row_pageable" + host_logprob_row_; по слотам b: !wants_logprobs || slot_id < 0 || error != none || accepted ≤ 0 → continue; tok = host_sampled_tokens_[slot.offset_rows]; row_dev = logits_dev + offset_rows·stride; cudaMemcpyAsync D2H lp_row_dst (row_bytes); sync_download; host_logprobs_[b] = compute_token_logprob(lp_row_dst, vocab, {tok, 1}, top_k); по слотам: slot_id < 0/error/accepted ≤ 0 → continue; commit_slot_tokens(slot_id, host_sampled_tokens_ + offset_rows (acc), stream); res: sampled_tokens/slot_accepted_tokens/slot_errors/slot_tree_commits (has_batch_trees)/logprobs/logits_dev/logits_row_stride_elems; return res.
- **`sample_single_logits(slot_id, logits_dev, stride, sampling, bitmask_host, bitmask_stride_words, stream) → SlotSampleResult`** — CHECK slot/логиты; cudaMemcpyAsync D2D dev_single_logits_scratch_ ← logits_dev (vocab·4); SlotInput si{slot_id, offset_rows = 0}; SlotSampling ss = sampling (+ default softcap); BatchRequest req{bucket_slots = 1, active_slots = 1, total_rows = 1, slots = {si}, sampling = {ss}, bitmasks_host, bitmask_stride_words}; stage_request(req, stream); emit_apply_and_sample(scratch, vocab, req, stream, sampling.has_modifiers && slot_has_modifiers(slot_id)); br = download_and_commit(req, stream, scratch, vocab); out.error = br.slot_errors[0] ?: none; out.token_id = (none && !empty) ? sampled_tokens[0] : −1; none && wants_logprobs && !logprobs.empty() → out.logprob = logprobs[0]; return out.

## src/models/common/sampler.h (220 строк)

Объявления сэмплера. `seppia::models`. Зависит от cuda/{arena,buffer,stream}.h, core/{check,math}.h, cuda/check.h, kernels/head/head.h, models/common/{batch,head_policy}.h, seppia/{engine,types}.h.

- Forward: class Model.
- **`enum class WarmHead`** — greedy; dense; topk; masked.
- **`WarmBatch`** — {int slots; rows; WarmHead head = greedy; bool record_taps = false; use_tree = false; allow_graph = true; int first_slot = 0}.
- Объявления: `prepare_batch(runtime, WarmBatch)`, `prepare_decode(runtime, slots, fast_head, record_taps, first_slot = 0, warm_dense = false)`, `prepare_verify(runtime, slots, rows, fast_head, record_taps, use_tree, warm_dense = false)`, `prepare_solo(runtime, rows, dispatch)`.
- **`BitmaskBuf`** — {uint32* host_words; uint32* dev_words; int words; stride_words}.
- Объявления: `fill_constrained_bitmasks(constraint, draft_tokens, host_dst, words, stride_words) → bool`; `apply_single_bitmask(bm, logits_dev, dst_logits_dev, vocab, stride, constraint, stream) → const float*`; `apply_batch_bitmask(bm, logits_dev, vocab, stride, draft_tokens, constraint, stream)`.
- **`SamplerGraphKey`** — {HeadPath head_path = dense_logits; uint16 pruned_top_k = 0; bool has_bitmask/has_modifiers/has_logprobs/has_gumbel = false}; operator== default.
- **`class Sampler`** — default ctor; dtor; copy deleted. Статики: per_slot_state_bytes(vocab)/per_verify_row_bytes(vocab). init(vocab_size, max_slots, max_rows, stream, default_softcap = 0, pruned_max_m = k_max_rows, pruned_max_k = k_max_top_k). Геттеры: is_initialized/using_pinned_staging/vocab_size/max_slots/max_rows/bitmask_words/bitmask_stride_words; slot_inputs_dev/slot_sampling_dev/draft_token_ids_dev/sampled_tokens_dev/slot_accepted_tokens_dev/slot_errors_dev/slot_tree_commits_dev. Методы: reset_slot; copy_slot; set_slot_modifiers; slot_has_modifiers; select_graph_key(req, has_pruned, has_s8tc_q6k); stage_request(req, stream); stage_prefill_slot(slot_id, start_pos, token_count, stream); draft_token_ids_dev_mut; head_workspace; emit_apply_and_sample(logits_dev, stride, req, stream, has_modifiers = true, slot_trees_dev = null); emit_sample_argmax; emit_sample_topk; download_and_commit(req, stream, logits_dev = null, stride = 0) → BatchResult; sample_single_logits(slot_id, logits_dev, stride, sampling, bitmask_host, bitmask_stride_words, stream) → SlotSampleResult; commit_slot_tokens(slot_id, tokens, stream). Приватно: struct SlotPenalty{bool active; has_penalties; int repeat_last_n; num_biases; PenaltyParams params; vector<int32> ring; size_t ring_head}; slot_uses_modifiers(req, slot_idx); slot_counts_dev(slot_id) = dev_penalty_counts_ + slot·vocab. Поля: vocab_size_, max_slots_, max_rows_, default_softcap_, pruned_max_m_, pruned_max_k_, bitmask_words_, bitmask_stride_words_; Arena dev_arena_; PinnedHost host_pinned_; vector<byte> host_pageable_; byte* host_base_; dev-указатели (slot_inputs/sampling/modifiers/draft_token_ids/sampled_tokens/slot_accepted_tokens/slot_errors/slot_tree_commits/bitmasks/penalty_counts/penalty_tokens/bias_ids/bias_vals/single_logits_scratch); head::Workspace head_ws_; host-указатели (аналогично); vector<SlotPenalty> slot_penalties_; vector<TokenLogprob> host_logprobs_; PinnedHost logprob_row_pinned_; vector<float> host_logprob_row_; Event stage_h2d_ev_/bias_h2d_ev_; bool stage_h2d_inflight_/bias_h2d_inflight_; int dev_modifiers_dirty_slots_.

## src/models/common/spec/auto_budget.cpp (134 строки)

Автобюджет spec-декода. `seppia::draft`. Зависит от auto_budget.h.

- **`short_format_name(fmt, is_mtp) → string_view`** — MTP && (int4 || nvfp4) → "q4"; иначе weights::name_of(fmt).
- **`dflash2_formats(preferred, explicit_format) → span<const QuantFormat>`** — static array {bf16, int8, int4}; first = find(preferred); не найден → {}; else {first, explicit ? first+1 : end}.
- **`format_auto_spec_summary(in, plan) → string`** — mode_tag = plan.is_auto ? "auto" : "user"; Kind::none → off_reason непустой ? "off (" + reason + ")" : ""; Kind::suffix → "Suffix (" + mode_tag + ")"; is_dflash2 (dflash2 || (hybrid && has_dflash2_checkpoint)) → tree = (checkpoint_block_size ≥ 8 && max_verify_nodes ≥ 8); "Tree-DFlash2 (" или "DFlash2 (" + short_format_name(drafter_format, false) + " · T<=" + max_verify_nodes + " " + mode_tag + ")"; hybrid → " + Suffix"; MTP (mtp || (hybrid && !dflash2_ckpt)) → ("Adaptive MTP-" | "MTP-") + max(1, initial_mtp_depth) + " (" + short_format_name(fmt, true) + " · " + mode_tag + ")" (+ " + Suffix" для hybrid); иначе name_of(kind) + " (" + mode_tag + ")".
- **`solve_auto_spec_budget(in) → AutoSpecPlan`** — plan.is_auto = !drafter_kind_explicit && !weight_format_explicit && !max_tokens_explicit; plan.drafter_format = in.drafter_format; none → max_verify_nodes = 1, depth = 0, summary; model_cap = clamp(model_max_verify_nodes > 0 ?: 16, 2, 16); mtp_cap = clamp(model_max_mtp_depth > 0 ?: 3, 1, model_cap − 1); dflash2: blk = clamp(checkpoint_block_size > 0 ?: 8, 2, 16); explicit && > 0 → max_verify_nodes = clamp(explicit_max_tokens, 1, model_cap − 1) + 1; иначе passes = clamp(max_dflash2_cascade_passes, 1, model_cap); max_verify_nodes = min(blk·passes, model_cap); depth = 0; mtp: explicit → depth = clamp(explicit, 1, mtp_cap), nodes = clamp(depth + 1, 2, model_cap); иначе depth = min(2, mtp_cap), nodes = clamp(mtp_cap + 1, 2, model_cap); иначе (suffix/иное): nodes = explicit ? clamp(explicit, 1, model_cap − 1) + 1 : model_cap; depth = 0; summary_label.

## src/models/common/spec/auto_budget.h (42 строки)

`seppia::draft`. Зависит от seppia/{draft,weights}.h.

- **`AutoSpecInput`** — {Kind drafter_kind = none; bool has_dflash2_checkpoint = false; int checkpoint_block_size = 8; max_dflash2_cascade_passes = 1; model_max_verify_nodes = 16; model_max_mtp_depth = 3; QuantFormat drafter_format = bf16; bool drafter_kind_explicit/weight_format_explicit/max_tokens_explicit = false; int explicit_max_tokens = 0; string off_reason}.
- **`AutoSpecPlan`** — {int max_verify_nodes = 8; initial_mtp_depth = 2; QuantFormat drafter_format = bf16; bool is_auto = true; string summary_label}.
- Объявления: `dflash2_formats(preferred, explicit_format)`, `format_auto_spec_summary(in, plan)`, `solve_auto_spec_budget(in)`.

## src/models/common/spec/draft_io.h (41 строк)

`seppia::models`. Зависит от cuda/check.h, seppia/{draft,types}.h.

- **`download_draft_tokens(prop, max_tokens, host_count_pinned, host_tokens_pinned, stream) → int`** (inline) — max_tokens ≤ 0 || tokens_dev null → 0; prop.host_count ≥ 0 → k = min(host_count, max_tokens); k > 0 → cudaMemcpyAsync D2H (k·4) + cuda::sync_download; return k; иначе: count_dev != null → D2H count (4 байта); D2H токенов (max_tokens·4); sync_download; dev_k = count_dev ? *host_count_pinned : max_tokens; return clamp(dev_k, 0, max_tokens).

## src/models/common/spec/make.cpp (55 строк)

Фабрика drafter-ов. `seppia::draft::make(kind, settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens, stream) → unique_ptr<Drafter>`:

- none → nullptr; dspark → invalid_argument("family-native drafter must be created via Model::make_native_drafter");
- dflash2 → CHECK shared_weights != null; dflash2::wants_hybrid_dflash2(kind, settings, model_path) → make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path, *shared_weights, max_ctx_tokens, stream); иначе make_dflash2(...);
- mtp → invalid_argument("mtp requires a model with native MTP weights");
- suffix → vocab_size = shared_weights ? (valid_vocab_size > 0 ?: embed.rows) : 0; make_suffix_drafter(settings, max_ctx_tokens, stream, vocab_size);
- hybrid → CHECK shared_weights; wants_hybrid_dflash2 → make_hybrid_dflash2; иначе invalid_argument("non-DFlash2 hybrid requires Model::make_native_drafter");
- иначе invalid_argument("unknown drafter kind").

## src/models/common/spec/mtp.cpp (1028 строк)

Реализация MTP-drafter хоста. `seppia::models::spec`. Зависит от spec/mtp.h, core/bump.h, cuda/probe.h, core/{check,os,perf}, cuda/check, models/common/spec/suffix.h, models/common/step_graph.h, weights/layout.h.

### Внутреннее
- `k_solo_align_bytes = 256`; **`SpillSettleScope`** — RAII: dtor → spill->settle_accepted(0) (try/catch).

### MtpHost
- **ctor(MtpOps ops, max_ctx_tokens, stream)** — ops_/max_ctx_tokens_ = max(16, ...)/init_stream_; SelfGuard (dtor → ops.destroy_self(ops.self)); CHECK ops.config/make_pool_spec/emit_kv_only_slot/emit_step/scratch_ctx != null; CHECK hidden_row_elems > 0; ckpt_row_bytes_ = hidden_row_elems·2; Bump db: off_stage (MtpSoloStage), off_tok (k_mtp_max_batch_observe_rows·4), off_ckpt (ckpt_row_bytes_), все align 256; solo_dev_arena_.resize; dev_solo_stage_/dev_tok_in_/dev_ckpt_h_; Bump hb (stage/tok/step i32); pin = cuda::try_pin(host_bytes, headroom, null, "unpinned_host") — провал → perf note "unpinned_host"; solo_host_pinned_ = pin ?: PinnedHost::unpinned(host_bytes); memset 0; host_solo_stage_/host_tok_stage_/host_step_tok_; tok_stage_done_ = Event::create; batch_staging_.init(stream); init_pool(max_ctx_tokens_, 1, stream); self_guard.ops = null.
- **dtor** — tok_stage_in_flight_ → drain_teardown(tok_stage_done_); batch_staging_.drain_teardown(); draft_graphs_.clear(init_stream_); destroy_self.
- **display_name()** — cfg().display_name пустой → "MTP drafter".
- **has_taps()/requested_tap_layers()/max_tokens()** — cfg().has_taps; cfg().requested_tap_layers; clamp(max_steps, 1, k_mtp_staging_max_steps).
- **workspace_bytes()** — extra = ops_.extra_workspace_bytes ? (ops_.self) : 0; slot_pool_.pool_bytes() + batch_staging_.workspace_bytes() + solo_dev_arena_.capacity_bytes() + extra.
- **fingerprint_hash()** — cfg().fingerprint_hash.
- **proposal_buffers()** — toks = ops_.dev_draft_tokens ? (ops_.self) : null; make_greedy_proposal(toks, max_tokens()).
- **set_sampling(top_k, top_p)** — ops_.set_sampling ? (self, top_k, top_p).
- **maybe_sanitize(tok, c)** — sanitize_placeholder_id ≥ 0 → draft::sanitize_token_id(tok, id) : tok.
- **rope_delta_for(slot_id)** — slot_rope_deltas null || slot < 0 → 0; span валиден → deltas[slot] : 0.
- **wait_tok_stage()** — in_flight → sync_stage(tok_stage_done_); флаг.
- **init_pool(ctx_tokens, target_slots, stream)** — batch_staging_.drain_in_flight(); draft_graphs_.clear(stream); floor_bytes = ops_.vram_floor_bytes ? (self) : 0; live_usable = cuda::available_vram_above_floor(-1, floor); usable = live + (pool initialized ? pool_bytes : 0); eff_slots = clamp(target, 1, k_mtp_max_neural_slots); spec = ops_.make_pool_spec(self, max(16, ctx_tokens), usable, eff_slots); slot_pool_.init(spec, eff_slots, usable, stream); max_ctx_tokens_ = spec.slot0_ctx_tokens; on_pool_rebuilt ? (self, slot_pool_).
- **slot_caps()** — slots_initialized_ && pool initialized → slot_pool_.slot_caps(); иначе floor/usable как выше; planned = 1; plan_mtp_slot_caps(make_pool_spec(self, max(16, max_ctx_tokens_), usable, k_mtp_max_neural_slots), k_mtp_max_neural_slots, usable, planned).
- **init_slots(neural_slots, suffix_slots, stream)** — target = clamp(neural, 1, k_mtp_max_neural_slots); slots_initialized_ = true; init_pool(max_ctx_tokens_, target, stream); has_checkpoint_ = false.
- **warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes)** — !graphs_enabled || embed_on_host || пусто → return; пул не инициализирован → init_slots(max(1, slot_count), 0, stream); k_base_buckets{2, 4, 8}; steps = max_tokens(); draft_vocab = c.vocab_size; extra_bucket = 0; gflags = graph_flags_for ? (self, steps, false, steps, draft_vocab, extra_bucket) : 0; spill = spill_moe ? (self) : null; SpillSettleScope + spill::Window; batch_staging_.warm_batch_graphs(draft_graphs_, slot_counts, buckets, slot_pool_, steps, vram_floor, stream, key-лямбда → MtpGraphKey{batch_propose, 0, steps, draft_vocab, null, exec_slots, false, gflags & 0xFFFF, extra_bucket}, run-лямбда → ctx = scratch_ctx; emit_batch_propose(ctx, exec_slots, steps, draft_vocab, false, gflags)); spill_win.commit(0).
- **reset(stream)** — drain_in_flight; wait_tok_stage; has_checkpoint_ = false; ckpt_h_pos_ = −1; ckpt_pos_base_ = 0; ckpt_ctx_meta_.clear(); pool initialized → reset_slot(0) + (zero_kv_on_reset → zero_slot_kv(0)); on_reset ? (self, stream).
- **clear_caches()** — drain_in_flight; draft_graphs_.clear(init_stream_); on_clear_caches ? (self).
- **reset_slot(slot_id, stream)** — границы; drain; slot 0 → reset(stream); иначе slot_pool_.reset_slot + zero_kv_on_reset → zero_slot_kv.
- **retain_slot_prefix(slot_id, prefix_tokens, stream)** — границы; drain; slot 0 && prefix ≤ 0 → reset; prev_h = prefix > 0 && ops_.prev_chunk_last_h ? (self, slot_id, prefix − 1) : null; prev_h null && prefix > 0 → sl.pending_h_pos == prefix − 1 → prev_h = sl.pending_h_bf16; slot_pool_.retain_slot_prefix(slot_id, prefix_tokens, prev_h, stream).
- **run_kv_pairs_slot(slot_id, tokens, h_rows_dev, abs_pos0, stream)** — n ≤ 0/h null/границы → return; sv = slot(slot_id); chunk_cap = clamp(kv_chunk_tokens, 1, k_mtp_max_batch_observe_rows); rope_delta = rope_delta_for(slot_id); по чанкам off += chunk_cap: cur = min(chunk_cap, n − off); cur_abs = abs_pos0 + off; cell0 = sv.window.cell_of(cur_abs); cell0 < 0 || cell0 + cur > max_ctx → continue; wait_tok_stage; по i: host_tok_stage_[i] = maybe_sanitize(tokens[off + i]); cudaMemcpyAsync H2D (cur·4); tok_stage_done_.record; in_flight = true; h_src = h_rows_dev + off·hidden_row_elems; ctx = scratch_ctx; ops_.emit_kv_only_slot(self, ctx, slot_id, cur, dev_tok_in_, host_span, {h_src, cur, hidden_row_elems}, cell0, cur_abs + rope_delta, null).
- **note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_token_pos, stream)** — границы → return; observe_tokens_hook ? (self, tokens); sv; skip = sv.window.reanchor_for_prompt(start_token_pos, n); skip == 0 && start > 0 && pending_h_pos == start − 1 && window.contains(start − 1) → run_kv_pairs_slot(slot, {tokens[0]}, pending_h_bf16, start − 1, stream); pair_start = skip; pair_count = n − 1 − pair_start; pair_count > 0 → abs_pos0 = start + pair_start; take = min(pair_count, window.remaining_from(abs_pos0)); take > 0 → h_src = taps + pair_start·hidden; run_kv_pairs_slot(slot, tokens.subspan(pair_start + 1, take), h_src, abs_pos0, stream); row_bytes = hidden·2; last_h = taps + (n − 1)·hidden; cudaMemcpyAsync D2D sv.pending_h_bf16 ← last_h; sv.pending_h_pos = start + n − 1.
- **finish_round_slot(slot_id, accepted_tokens, verified_taps_bf16_dev, first_accepted_pos, stream)** — границы → return; keep_acc = accepted_tokens.size(); cell0 = first_accepted_pos − 1; sv; keep_acc > 0 → observe hook; take = min(keep_acc, window.remaining_from(cell0)); take > 0 → run_kv_pairs_slot(slot, accepted.subspan(0, take), verified_taps, cell0, stream); last_h = verified_taps + keep_acc·hidden; D2D pending_h_bf16; sv.pending_h_pos = cell0 + keep_acc.
- **note_prompt/finish_round** — обёртки slot 0.
- **observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream)** — границы/пусто → return; has_taps && taps null → return; note_prompt_slot.
- **observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems, stream)** — пусто/taps null/пул → return; n_slots; ops_batch = emit_kv_only_slots != null && (can_batch_observe == null || can_batch_observe(self)); plan = batch_staging_.analyze_observe_slots(slots, accepted_token_ids, slot_pool_, tap_row_stride_elems, hidden_row_elems, !embed_on_host && ops_batch); plan.valid_slots == 0 → return; plan.can_batch → drain_in_flight; observe hook по слотам (off/cnt из accepted_token_ids); deltas = slot_rope_deltas; plan.total_rows == 0 → stage_observe_batch(..., null, null, stream) + return; wait_tok_stage; ctx; sc; h_in = ctx.alloc<TapScalar>(total_rows, hidden); active_kv_slots = stage_observe_batch(slots, accepted, taps, hidden, slot_pool_, deltas, sanitize_id, h_in.data, host_tok_stage_, stream); cudaMemcpyAsync H2D dev_tok_in_ (total_rows·4); record; ops_.emit_kv_only_slots(self, ctx, total_rows, active_kv_slots, dev_tok_in_, {h_in, total_rows, hidden}, device_params()->in.step_slots[0], slot_rope_pos_offset); return. Иначе: valid_slots ≥ 2 → perf note "mtp_batch_observe_fallback"; по слотам: границы; keep_acc = accepted − 1; taps_ptr = tap_row_stride > 0 ? taps + offset_rows·stride : null; finish_round_slot(slot, accepted.subspan(off, keep_acc), taps_ptr, sl.start_pos, stream).
- **emit_batch_propose(c, exec_slots, steps, draft_vocab, stochastic, graph_flags)** — sc; first_h = alloc<TapScalar>(exec_slots, hidden); batch_staging_.gather_slot_hidden(slot_pool_, exec_slots, hidden, first_h.data, stream); h_cur = ops_.dev_h_cur ? (self) : null; по j < steps: tok_ptr = batch_staging_.prepare_step_tokens(exec_slots, j, stream); h_in = j == 0 ? first_h : {h_cur, exec_slots, hidden}; ops_.emit_step(self, c, exec_slots, j, tok_ptr, null, h_in, null, step_slots[j], slot_rope_pos_offset, draft_vocab, stochastic, graph_flags).
- **propose_slots_begin(source, slots, verify_row_cap, stream) → BatchProposeHandle** — drain_in_flight; source != neural || пусто || пул не инициализирован || kv_k_slab null → {}; slots.size() > k_mtp_max_batch_slots → perf note "mtp_batch_slot_chunk_fallback"; batch = batch_staging_.filter_slots(slots, slot_pool_, max_tokens()); active_count == 0 || max_effective_steps ≤ 0 → {}; observe hook по anchor_token_id; deltas; max_end_cell = stage_propose_inputs(slots, batch, slot_pool_, deltas, sanitize_id, stream); draft_vocab/extra_bucket/gflags = graph_flags_for(self, max_effective_steps, has_stochastic, max_end_cell, draft_vocab, extra_bucket); spill + SpillSettleScope + spill::Window; embed_on_host → CHECK stage_host_embed/dev_embed_stage; perf note "mtp_batch_embed_host"; step_toks[exec_slots] = anchor_tokens; ctx; first_h = alloc; gather_slot_hidden; emb_stage = dev_embed_stage(self); по j < max_effective_steps: stage_host_embed(self, ctx, step_toks span, emb_stage); h_in; emit_step(self, ctx, exec_slots, j, null, emb_stage, h_in, null, step_slots[j], rope_pos_offset, draft_vocab, has_stochastic, gflags); j + 1 < steps → wait_tok_stage; download_step_tokens(exec_slots, j, host_tok_stage_, stream); step_toks[bi] = maybe_sanitize(host_tok_stage_[bi]); иначе run_pass-лямбда: ctx = scratch_ctx; emit_batch_propose; graphs_enabled → MtpGraphKey{batch_propose, 0, steps, draft_vocab, null, exec_slots, has_stochastic, gflags & 0xFFFF, extra_bucket} + model::replay_or_emit(draft_graphs_, key, stream, spec_graph, "mtp_batch_graph_fallback", "spec::MtpHost: batch graph capture failed", run_pass); иначе run_pass(); spill_win.commit(0); return batch_staging_.launch_d2h_and_build_handle(batch, stream).
- **consume_pending_device_draft(handle, stream)** — batch_staging_.consume_device_draft(handle).
- **propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens, stream)** — batch_staging_.finish_outputs(handle, ..., cfg().default_confidence).
- **propose_slots(source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens, stream)** — chunk_msg; MtpBatchStaging::dispatch_propose_slots(source, slots, ..., chunk_msg, begin-лямбда → propose_slots_begin, end-лямбда → propose_slots_end).
- **stage_solo_inputs(anchor_token, kv_tokens, kv_pos0, chain_pos0, steps, temperature, seed, stream)** — wait_tok_stage; sv = slot(0); delta = rope_delta_for(0); host_solo_stage_->anchor_tok = maybe_sanitize(anchor); kv_n = min(kv_tokens.size, k_mtp_max_batch_observe_rows); по i: kv_toks[i] = maybe_sanitize(kv_tokens[i]); kv_pos[0] = window.cell_of(kv_pos0); kv_pos[1] = kv_pos0 + delta; eff_steps = clamp(steps, 1, k_mtp_staging_max_steps); по j: step_pos[j·2] = cell_of(chain_pos0 + j); step_pos[j·2 + 1] = chain_pos0 + j + delta; cudaMemcpyAsync H2D dev_solo_stage_ (sizeof(MtpSoloStage)); record; in_flight = true; stage_solo_sampling ? (self, temperature, seed, eff_steps, stream).
- **emit_chain(c, start_step, end_step, first_h, draft_vocab, stochastic, graph_flags)** — draft_toks = dev_draft_tokens; h_cur = dev_h_cur; по j ∈ [start, end): tok_ptr = j == 0 ? &dev_solo_stage_->anchor_tok : draft_toks + (j − 1); pos_ptr = step_pos + j·2; h_in = j == start_step ? first_h : {h_cur, 1, hidden}; emit_step(self, c, 1, j, tok_ptr, null, h_in, pos_ptr, null, null, draft_vocab, stochastic, graph_flags).
- **build_proposal(count, stochastic, draft_vocab) → Proposal** — make_proposal ? (self, count, stochastic, draft_vocab) : make_greedy_proposal(dev_draft_tokens, count).
- **run_chain(anchor_token, abs_pos0, first_h, temperature, seed, stream) → Proposal** — sv; rem = window.remaining_from(abs_pos0); rem ≤ 0 → build_proposal(0, false, vocab); steps = min(max_tokens(), rem); steps ≤ 0 → build_proposal(0); stochastic = temperature > 0; gflags = graph_flags_for(self, steps, stochastic, cell_of(abs_pos0) + steps, draft_vocab, extra_bucket); stage_solo_inputs(anchor, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream); h_cur/draft_toks; spill + scope + window; !embed_on_host → ctx; emit_chain(ctx, 0, steps, first_h, draft_vocab, stochastic, gflags); spill_win.commit(0); return build_proposal(steps, stochastic, draft_vocab); иначе CHECK stage_host_embed/dev_embed_stage; cur_tok = maybe_sanitize(anchor); emb_stage; по j < steps: ctx; stage_host_embed(self, ctx, {cur_tok, 1}, emb_stage); pos_ptr; h_in = j == 0 ? first_h : {h_cur, 1, hidden}; emit_step(self, ctx, 1, j, null, emb_stage, h_in, pos_ptr, null, null, draft_vocab, stochastic, gflags); j + 1 < steps && draft_toks → cudaMemcpyAsync D2H host_step_tok_ ← draft_toks + j (4 байта); sync_download; cur_tok = maybe_sanitize(*host_step_tok_); spill_win.commit(0); return build_proposal(steps, stochastic, draft_vocab).
- **propose(anchor_token, token_pos, temperature, seed, stream) → Proposal** — observe hook (anchor, 1); abs_pos0 = token_pos − 1; sv; abs_pos0 < 0 || pending_h_pos != abs_pos0 → build_proposal(0, false, vocab); !window.contains(abs_pos0) → reanchor_at(abs_pos0); pending_h = {sv.pending_h_bf16, 1, hidden}; stochastic = temperature > 0; !embed_on_host && graphs_enabled → steps = min(max_tokens(), remaining_from(abs_pos0)); steps ≤ 0 → build_proposal(0); gflags; stage_solo_inputs(anchor, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream); MtpGraphKey{propose_full, 0, steps, draft_vocab, null, 1, stochastic, gflags & 0xFFFF, extra_bucket}; spill scope; model::replay_or_emit(draft_graphs_, key, stream, spec_graph, "mtp_graph_fallback", "spec::MtpHost: solo propose graph failed", лямбда: ctx; emit_chain(ctx, 0, steps, pending_h, draft_vocab, stochastic, gflags)); spill_win.commit(0); return build_proposal(steps, stochastic, draft_vocab); иначе run_chain(anchor, abs_pos0, pending_h, temperature, seed, stream).
- **advance(verified_tokens, verified_taps_bf16_dev, first_verified_pos, temperature, seed, stream) → Proposal** — CHECK не пусто && taps != null; observe hook; accepted = size − 1; abs_pos0 = first_verified_pos − 1; chain_pos0 = abs_pos0 + accepted; sv; commit_acc = accepted; chain_pos0 ≥ 0 && !window.contains(chain_pos0) → reanchor_at(chain_pos0), commit_acc = 0; иначе commit_acc > 0 && !contains(abs_pos0) → commit_acc = 0; anchor_h = {h_rows + accepted·hidden, 1, hidden}; stochastic; stable_taps = ops_.stable_taps_ptr ? (self) : null; stable_ptr = stable_taps == null || verified_taps == stable_taps; !embed_on_host && graphs_enabled && commit_acc ≤ max_decode_m && stable_ptr → steps = min(max_tokens(), remaining_from(chain_pos0)); steps ≤ 0 → commit_acc > 0 → commit_verified_kv(verified.subspan(0, commit_acc), taps, abs_pos0, stream); return build_proposal(0); gflags; stage_solo_inputs(verified[accepted], verified.subspan(0, commit_acc), commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature, seed, stream); MtpGraphKey{advance_full, commit_acc, steps, draft_vocab, h_rows, 1, stochastic, gflags & 0xFFFF, extra_bucket, anchor_h.data}; replay_or_emit(..., лямбда: ctx; commit_acc > 0 → emit_kv_only_slot(self, ctx, 0, commit_acc, dev_solo_stage_->kv_toks, {}, {h_rows, commit_acc, hidden}, 0, 0, dev_solo_stage_->kv_pos); emit_chain(ctx, 0, steps, anchor_h, draft_vocab, stochastic, gflags)); spill_win.commit(0); return build_proposal(steps, stochastic, draft_vocab). Иначе: commit_acc > 0 → take = min(commit_acc, remaining_from(abs_pos0)); take > 0 → run_kv_pairs_slot(0, verified.subspan(0, take), taps, abs_pos0, stream); return run_chain(verified[accepted], chain_pos0, anchor_h, temperature, seed, stream).
- **commit_pending_kv(anchor_token, abs_pos0, stream)** — sv; abs_pos0 < 0 || pending_h_pos != abs_pos0 || !contains → return; run_kv_pairs_slot(0, {anchor, 1}, pending_h_bf16, abs_pos0, stream).
- **commit_verified_kv(verified_tokens, taps, abs_pos0, stream)** — пусто/taps null → return; take = min(size, remaining_from(abs_pos0)); take > 0 → run_kv_pairs_slot(0, subspan(0, take), taps, abs_pos0, stream).
- **override_proposal(tokens, stream) → Proposal** — n = min(size, k_suffix_max_tokens); dst = dev_draft_tokens; n ≤ 0 || dst null → make_greedy_proposal(dst, 0); wait_tok_stage; copy_n(tokens, n, host_solo_stage_->override_toks); cudaMemcpyAsync H2D (n·4); record; in_flight = true; return make_greedy_proposal(dst, n).
- **has_pending_h(abs_pos0)/in_window(abs_pos0)** — pool initialized && slot(0).pending_h_pos == abs_pos0 / window.contains.
- **save_checkpoint(stream)** — cudaMemcpyAsync D2D dev_ckpt_h_ ← sv.pending_h_bf16 (ckpt_row_bytes_); ckpt_h_pos_ = pending_h_pos; ckpt_pos_base_ = window.pos_base; ckpt_ctx_meta_ = window.encode_meta(ckpt_h_pos_); has_checkpoint_ = true.
- **restore_checkpoint(stream)** — CHECK has_checkpoint_; cudaMemcpyAsync D2D sv.pending_h_bf16 ← dev_ckpt_h_; pending_h_pos = ckpt_h_pos_; window.pos_base = ckpt_pos_base_.
- **checkpoint_read_spans() → vector<ConstDeviceSpan>** — {dev_ckpt_h_, ckpt_row_bytes_, 0, 1} + slot_pool_.append_slot0_checkpoint_spans.
- **checkpoint_write_spans()** — MtpSlotPool::to_write_spans(read_spans).
- **context_tokens()** — ckpt_ctx_meta_.
- **can_adopt_checkpoint(ctx_tokens)** — pool initialized && slot(0).window.can_adopt_meta.
- **adopt_checkpoint(ctx_tokens, stream) → bool** — !initialized → false; window.decode_meta(ctx_tokens, pos, base) → false → false; ckpt_h_pos_ = pos; ckpt_pos_base_ = base; ckpt_ctx_meta_ = {pos, base}; has_checkpoint_ = true; true.

