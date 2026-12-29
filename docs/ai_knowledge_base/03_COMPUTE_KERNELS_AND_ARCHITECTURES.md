# 03 — COMPUTE KERNELS AND ARCHITECTURES

> Проверено по коду на commit `b1394d60`. Область: `src/kernels/{common,dense,moe,attn,gdn,norm,rope,head,control,blas}` (~109k строк), `src/nn/`, `src/models/qwen4/` (эталон), обзорно `src/models/{qwen35,deepseek,nemochonk,muse_glimmer,inkling2}/`.

---

## 1. Карта каталогов ядер

```
src/kernels/
  common/   arch.cuh, mma.cuh, convert.cuh, quant_decode.cuh, quant_dispatch.cuh,
            dispatch.cuh, sync.cuh, topk.cuh, l2.cuh, pdl.cuh, numerics.cuh,
            nvfp4_quant{,_120a}.cu, fp8x.cuh, exl3_device.cuh, q8_{quant,emit}.cuh,
            quant_blocks.cuh, iquant_grids.cuh (iq_grids), attr_cache.h, slot_input.h, tree_spec.h
  dense/    gemv*.cu (8 вариантов), s8tc*.cu, w8a8_gemm.cu, fp8_a16.cu, exl3_dense.cu,
            dequant.cu, embed.cu, gates.cu, mix*.cu, mx_decode.cu, nvfp4_quant_120a.cu,
            q8_tc_gemm.cu, router.cu, rows.cu, small_gemm.cu, grouped_proj.cu,
            block_gemm_120a.cu, weight_tile{,_dp4a}.cuh
  moe/      wgemm*.cu (bf16/fp8/int8/q8/mxfp4/mxfp8/nvfp4/s8tc × up/down), route.cu,
            cache.cu/.h (GPU LRU-таблица экспертов), repack.cu, spill_ring.cu/.h,
            lora.cu, exl3_{decode,prefill}.cu, mxfp4_decode.cu, nvfp4_bf16tc*.cu,
            iq_dp4a.cu, up_kquant.cu, down_kquant.cu, decode_formats.cuh
  attn/     decode_{m1,lb,paged,tc,seal,seal_low}.cu, gqa_{decode,prefill,pack}*.cu,
            prefill{,_lb,_seal}.cu, mla_{decode,prefill,pack}.cu, qsa_*.cu (sparse
            indexer: score/select/append/radix/prefill_u16), seal_codec.cuh,
            kv_codec{,_bits}.cuh, kv_resident.cu/.h, sparse_indexer.cu/.h,
            gqa_qsa.h, dispatch.cpp (host-диспетч)
  gdn/      conv1d.cu, recurrent.cu, prefill.cu, slots.cu, slots_commit.cu,
            norm_gated.cu, gdn_device.cuh, tree_plan.h   (Gated DeltaNet)
  norm/     norm.cu/.h (rms_norm, layer_norm, activations), mhc.cu/.h (multi-head cache?)
  rope/     rope.cu/.h
  head/     topk_lm_head.cu/.h, penalties.cu, radix.cu, select.cu, slots.cu,
            bitmask.cu, pruned_unembed.cu/.h (3825 строк — прунинг словаря)
  control/  ops.cu, control.h
  blas/     blas.cpp (обёртки cuBLAS/cuBLASLt, 1123 строки)
```

DAG зависимостей (из AGENTS.md + CMake): `core → cuda → kernels → lora → nn → models/{common,<family>} → engine → serve → cli`.

## 2. Диспетчеризация и ABI ядер

### 2.1 Арх-детект (`common/arch.cuh`)

```
SEPPIA_HAS_SM120_FAMILY  = __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL ||
                           (__CUDA_ARCH_FAMILY_SPECIFIC__ in [1200,1300))
SEPPIA_HAS_BLACKWELL_CVT = SM120_FAMILY || SM100 (≥1000)
SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT = BLACKWELL_CVT && CUDA ≥ 13.1   (hardware cvt e2m1<->bf16)
SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT  = BLACKWELL_CVT && CUDA ≥ 13.2
```
Ядра ветвятся по этим макро-определениям внутри `#if` — один бинарник работает и на sm_86/89, и на sm_120/121.

### 2.2 MMA-примитивы (`common/mma.cuh`)

- `mma_m16n8k16_bf16/f16`: PTX `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`, 4 регистра-аккумулятора на lane (2×2 f32: строки `t/4, t/4+8`, колонки `(t%4)*2+{0,1}`).
- `mma_m16n8k32_s8`: `m16n8k32.row.col.s32.s8.s8.s32`.
- `mma_m16n8k32_e4m3`: на SM120 — **block-scaled** `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` с юнит-скейлом `0x7F7F7F7F` (ue8m0=127); на sm_89+ — обычный `m16n8k32 e4m3`.
- `ldmatrix_x2/x4/x4_trans`, `movmatrix_x1` (транспонирование 8×8 b16 между lane'ами), `smem_addr()` (`__cvta_generic_to_shared`).
- Async copy: `cp_async16/8/4/4_z` (`cp.async.cg/ca`), `cp_async_commit`, `cp_async_wait<N>`, `cp_async_wait_all`.
- Swizzle: `swizzle_chunk<k_chunks>(row, chunk) = row*(chunks*8) + ((chunk ^ (row&7))<<3)` — XOR по `row&7` разводит 8 подряд идущих строк по разным 16-байтным банкам SMEM (conflict-free `ldmatrix`).

### 2.3 Host-диспетч (`common/dispatch.cuh`)

- `configure_kernel_attrs(kernel, smem, carveout, non_portable_cluster)`: кэширует (`KernelAttrCache<>`) и выставляет `cudaFuncAttributeMaxDynamicSharedMemorySize` / `PreferredSharedMemoryCarveout` / `NonPortableClusterSizeAllowed` под `StreamCaptureModeGuard(Relaxed)` (чтобы не ронять capture).
- `dispatch_m<k_min=1,k_max=8>(m, msg, fn)`: компайл-тайм рекурсия по числу строк M (batch/spec rows) → `fn(integral_constant<int,M>)`; используется decode-ядрами для специализации под M=1..8.
- `dispatch_bool`, `for_bools` — булевы комбо-параметры как template-пакеты.
- `pick_persistent_grid(total_tasks, tasks_per_cta, sms, max_ctas_per_sm)`: persistent-грид с кратностью SM-волнам (static_assert-примеры: 9216 задач/8 на CTA/82 SM/4 → 328 блоков).
- `blocks_for(items, per_block)`, `has_high_tail()` — grid sizing и детект «хвостастого» распределения.
- `set_dynamic_smem_once`, `set_smem_carveout_once`, `set_non_portable_cluster_once` — идемпотентная настройка атрибутов.

### 2.4 Квант-диспетч (`common/quant_dispatch.cuh`)

`dispatch_dense_cap<Cap>(fmt, fn)` / `dispatch_expert_cap<Cap>(fmt, fn)`: switch по `weights::QuantFormat` (~35 форматов: bf16, fp8, int8, int4, q4_0/q5_0/q8_0/q2_k/q3_k/q4_k/q5_k/q6_k, iq4_nl/iq4_xs/iq1_s/iq1_m/iq2_*/iq3_*, mxfp4, mxfp8, mxfp8_block32, nvfp4, fp8_block, exl3, …) → `invoke_*_if_cap<Cap,Fmt>` через `weights::has_cap(Fmt, Cap)` (compile-time cap-таблицы в `seppia/weights.h`). Непокрытые форматы (f32/f16/fp8_e5m2/mxfp6/aqlm/tq*/q8_1/q8_k) — throw `invalid_argument`. Размер строки эксперта: `expert_row_bytes(fmt, cols) = (cols/qk)*block_bytes` (или `cols`, если `block_bytes==qk`).

## 3. Dense-ядра (`src/kernels/dense/`)

- **GEMV** (decode, M=1..8): `gemv.cu` (общий), `gemv_native.cu` (bf16 native), `gemv_dp4a.cu` (INT8 dp4a на SM<89), `gemv_q8_quant.cu`, `gemv_silu.cu`, `gemv_swiglu.cu` (fused SwiGLU: gate+up одним проходом), `gemv_gated_mix.cu`, `gemv_topk.cu`. Weight-тайлы: `weight_tile.cuh` (831 строка) / `weight_tile_dp4a.cuh` — layouts под конкретные кванты.
- **Tensor Core GEMM**: `w8a8_gemm.cu` (INT8×INT8→INT32, mma m16n8k32), `q8_tc_gemm.cu`, `fp8_a16.cu/.cuh` (FP8 weights × BF16 activations, `fp8_common.cuh`), `block_gemm_120a.cu` (sm_120a block-scaled), `mx_decode.cu` (1867 строк — MXFP4/MXFP8 decode), `small_gemm.cu`, `grouped_proj.cu/.h` (grouped projections для MoE gate/up).
- **S8TC** (squeezed INT8 tensor-core формат): `s8tc.cu`, `s8tc_fused.cu`, `s8tc_tiled.cu`, `s8tc_tiles.cuh`, `s8tc_repack.cu`, `s8tc_topk_stage1.cu`, `s8tc_topk_wide.cu`, `s8tc_device.cuh` — репак INT4/INT8-весов в tile-формат под MMA.
- **Декодирование кванта**: `dequant.cu`, `common/quant_decode.cuh` (589 строк: decoding q4_K/q6_K/iq4_* grid'ов — `common/iq_grids.cuh` — sign- grids).
- **NVFP4 квантование активаций**: `nvfp4_quant_120a.cu` + `common/nvfp4_quant.cuh/.cu` (e2m1 + e4m3 block scale, hardware cvt на Blackwell).
- **Прочее**: `embed.cu` (embedding lookup), `gates.cu`/`gate_common.cuh` (gate-логики), `mix.cu`/`mix_fused_l2.cu`/`mix_device.cuh` (смешивание выходов, fused L2), `rows.cu` (row-gather), `router.cu` (dense router), `exl3_dense.cu` (EXL3 trellis decode), `reduce.cuh`.

## 4. MoE-ядра (`src/kernels/moe/`)

### 4.1 Роутинг (`route.cu`)

`topk_kernel`: `__launch_bounds__(256)`, по 8 токенов на блок (`blockIdx.x*8 + tid>>5`, lane = tid&31); каждый warp обрабатывает один токен: 128 экспертов (`k_experts=128` для generic-яра; конкретные модели параметризуются), score = `eval_non_softmax_expert<RouterScore::sigmoid>(logit, bias)` (sigmoid-роутер как у Qwen), packed key `(ord<<7)|(E-1-e)` для детерминированного tie-break, итеративный selection top-8 (`k_topk=8`) через регистровый массив `sc[4]/key[4]`; NaN-порядок `common::k_topk_nan_ord`. Выход: `idx[tokens][topk]`, `wts`, опционально `counts` (shared-memory гистограмма `sh_counts[128]`). Поддержка `active_rows_dev` (PDL-load `pdl_load_gpu_relaxed_i32`) — только «live»-строки батча.

### 4.2 Weight GEMM (`wgemm*.cu`)

- `wgemm.cu` (990 строк): generic-ядра `wgemm_generic_runtime_kernel`, `wgemm_generic_nongated_kernel`, `wgemm_generic_s8tc_nongated_kernel` + типизированные `launch_wgemm_bf16_s8tc_typed/fmt`, `launch_wgemm_q6k_bf16`, `run_wgemm_bf16`; публичные API: `wgemm_gate_up(expert, x_bf16, tokens, ...)`, `wgemm_down(expert, act_bf16, tokens, ...)`.
- Формат-специфичные: `wgemm_fp8.cu`, `wgemm_int8.cu`, `wgemm_q8.cu` (+`wgemm_q8_formats.cuh`), `wgemm_mxfp4_120a.cu`, `wgemm_mxfp8_120a.cu`, `wgemm_120a.cu` (block-scaled MMA на sm_120a), `nvfp4_bf16tc.cu/.cuh` + `_120a` (NVFP4 через BF16 tensor cores), `s8tc_up.cu`/`s8tc_down.cu`, `up.cu`/`down.cu` (+`up_kquant.cu`, `down_kquant.cu`, `kquant_down_codec.cuh`), `up_fast.cuh`, `down_fast_mma.cuh`, `down_fast_stream.cuh`, `mxfp4_decode.cu`, `exl3_decode.cu`, `exl3_prefill.cu`, `iq_dp4a.cu` (IQ-форматы через dp4a).
- W4A8-путь: `wgemm_gate_up_mxfp4_w4a8_quant` / `wgemm_down_mxfp4_w4a8` — квантование активаций в INT8 на лету + INT8 MMA.
- `cache.cu/.h`: GPU LRU-таблица экспертов (`kernels::moe::cache::Table`) — отображение expert_id → phys slot для spill-режима; `spill_ring.cu/.h`: кольцевой буфер H2D/D2H для streamed experts.
- `lora.cu`: LoRA-взвешенное сложение внутри MoE.
- Ограничения: `k_max_decode_m = weights::k_moe_max_decode_m`, `k_max_batch_decode_m = 32`, per-format caps (`k_mxfp4_max_decode_m/slots`, `k_nvfp4_*`, `k_s8tc_*`, `k_exl3_moe_max_m/topk`) — в `moe.h`.

### 4.3 Spill-исполнение (hybrid)

`src/models/common/spill/host.{h,cpp}` + `spill_moe.h` (см. документ 02 §6): miss-эксперты считаются на CPU (AVX2/AVX512/VNNI ядра в `spill/avx*.cpp`, `quant_avx*.cpp`), GPU-часть — LRU-кэш слотов; `record_layer_ring/record_layer_merge` пишут в ring-буферы и fused-merge с следующим dense-слоем; `PrefillGuard`/`plan_prefill_span` планируют prefill-проходы при нехватке VRAM под expert-state.

## 5. Attention (`src/kernels/attn/`)

- **Host-интерфейс** (`attn.h`): `Decode{...}` + `decode(args, facts, paths, stream)`, `Prefill`, `DecodePaged`, `SealStep`, `CompactKv`, `CompactConv`, `PackKv`, `PackKvPaged`, `Prep`, `rel_logits`, `ring_gather/ring_update`, `key_tile_bounds`, `CommitConvKvSlots`, `CommitSlidingSlots`, `CommitFullKvSlots`, `SealStepSlots`. `dispatch.cpp` выбирает реализацию по `gpu::Facts` (cc, has_fp8, paths).
- **Decode-ядра**: `decode_m1.cu` (M=1 специализация), `decode_lb.cu` (low-batch), `decode_paged.cu` (paged KV, 1120 строк), `decode_tc.cu` (tensor-core decode), `decode_seal.cu/.cuh` + `decode_seal_low.cu` (SealKV-квантованный KV: `seal_codec.cuh` 977 строк — кодек seal4/seal2), `gqa_decode.cu` + `gqa_decode_device.cuh` (814 строк, GQA-специфичная раскладка), `gqa_decode_paged.cu` (1906 строк), `gqa_decode_tc.cu`, `mla_decode.cu` (MLA — DeepSeek-стиль).
- **Prefill-ядра**: `prefill.cu`, `prefill_lb.cu`, `prefill_seal.cu`, `gqa_prefill.cu` + `gqa_prefill_device.cuh` (945), `gqa_prefill_seal.cu`, `gqa_prefill_sparse.cu` (1730, sparse/QSA-путь), `gqa_prefill_sparse_120a.cu`, `gqa_prefill_sparse_fp8tc.cuh`, `gqa_prefill_sparse_i8tc.cuh`, `mla_prefill.cu`.
- **Pack/упаковка KV**: `gqa_pack.cu`, `gqa_pack_paged.cu`, `pack_paged.cu`, `seal_pack.cu`, `mla_pack.cu`, `kv_resident.cu/.h` (resident-window KV), `kv_codec.cuh`/`kv_codec_bits.cuh` (fp8/int8/seal4/seal2 кодеки — детали в документе 04).
- **QSA (sparse attention indexer)**: `qsa_score.cu`, `qsa_select.cu`, `qsa_select_120a.cu`, `qsa_append.cu`, `qsa_radix.cuh`, `qsa_prefill_u16.cuh`, `sparse_indexer.cu/.h`, `gqa_qsa.h` — индексация блоков KV (radix-select top-блоков) для разреженного prefill; используется Qwen4 (`k_idx_*` параметры, см. §7).
- **Sliding window**: `commit_sliding_slots`, ring-буферы K/V (`ring_gather/ring_update`) — для GDN-слоёв с окном.

## 6. GDN — Gated DeltaNet (`src/kernels/gdn/`)

Реализация линейного attention (DeltaNet-вариант) для гибридных слоёв Qwen3.5/Qwen4:

- `gdn.h`: `Shape{k_heads=16, v_heads=32, head_dim=128, conv_k=4, rms_eps=1e-6, HeadMap{grouped,tiled}, persist_state_l2, GateAct{sigmoid,silu}}`; `key_dim=k_heads*head_dim`, `value_dim=v_heads*head_dim`, `qkv_dim=2*key_dim+value_dim`; `conv_state_elems=(conv_k-1)*qkv_dim`; `recurrent_state_elems = v_heads*head_dim*head_dim` (матрица S на каждую v-голову).
- `conv1d.cu`: `conv1d_silu` (bf16/f32 weight, state_in/out, опциональные `state_snapshots` + `commit_tokens`/`snap_tokens` — для spec-rollback), `conv1d_silu_strided`, `conv1d_silu_deferred` (с `TreeSpec*` — tree-speculative режим).
- `recurrent.cu` (2189 строк): `recurrent_step(shape, q, k, v, strides, g, beta, state_in, state_out, out, tokens, stream, snapshots...)` — шаговое рекуррентное обновление `S ← g*S + β*k⊗(v - g'*kᵀS)`-типа (delta-rule); шаблоны по `k_head_dim`, `StateT` (fp32/fp16/bf16), `OutT`, `k_tiled_heads`, `k_fused_gates`, `k_evict` (L2-evict hints через `l2.cuh`); `__launch_bounds__(k_threads, 6)`; gated RMSNorm (`norm_gated.cu`) перед обновлением.
- `prefill.cu` (1566 строк): chunked-проход для длинных последовательностей (матричная форма delta-rule внутри чанка + рекуррентный междучанковый перенос состояния).
- `slots.cu` (2138 строк) / `slots_commit.cu`: слотирование conv/recurrent-state по batch-slots + commit/rollback (spec decoding).
- `tree_plan.h`: планирование tree-speculative hooks (ветки GDN-state).
- `gdn_device.cuh`: device-хелперы (векторные load/store state, `V::load_state<StateT,k_evict>` и т.п.).

## 7. Qwen4 (Qwen4-35B-A3B) — эталонный гибрид (`src/models/qwen4/`)

### 7.1 Константы архитектуры (`arch.h`)

```
k_hidden=2048, k_layers=40, k_full_interval=4 → k_full_layers=10 (full attention),
k_gdn_layers=30 (Gated DeltaNet)
Attention: k_q_heads=16, k_kv_heads=2 (GQA 8:1), k_head_dim=256, k_rotary_dim=64 (partial RoPE)
GDN:       k_gdn_k_heads=16, k_gdn_v_heads=32, k_gdn_head_dim=128, k_gdn_conv_k=4,
           key_dim=2048, val_dim=4096, qkv_dim=2*2048+4096=8192
QSA indexer: k_idx_q_heads=4, k_idx_kv_heads=1, k_idx_head_dim=128, k_idx_budget=2048,
           k_idx_compress=4, k_idx_top_blocks=512
MoE:       k_experts=256, k_top_k=8, k_moe_inter=512, k_shared_inter=512 (shared expert)
PLE:       k_ple_layer=1, embed_dim=2048, ngram_size=3, heads_per_ngram=8,
           n_heads=(3-1)*8=16, head_dim=2048/16=128, conv_k=4, conv_hist=(4-1)*3=9
Прочее:    k_max_decode_m=8, k_max_prefill_chunk_tokens=16384, k_min_vram_clamped_chunk=2048,
           PLE ring: floor 8MiB / default 32MiB / max 128MiB, align 256B,
           k_ple_async_min_tokens=256, k_qwen4_base_pinned_ram_bytes=64MiB
```

### 7.2 Проход модели (`forward.cpp`, 4449 строк)

Ключевые функции (по сигнатурам):
- `run_router_chunked(x_bf16, tokens, w_bf16, ..., gate_w_bf16, gate_out_bf16, ...)` — роутер чанками.
- `QsaDims`, `SlotKvViews{k_sink,v_sink,k_win,v_win}` — QSA-измерения и sink/window-вирутки KV.
- `qsa_prep_qkv`, `qsa_prep_idx`, `qsa_pack_and_append`, `qsa_select_blocks`, `qsa_run_prefill_slices` — sparse-attention pipeline (indexer → select блоков → prefill по выбранным блокам).
- `fill_qsa_append_layers`, `emit_solo_deferred_commit`, `emit_batch_deferred_commit` — commit KV/GDN-state с отложенными слотами (spec).
- `upload_slot_ple_prev`, `reset_slot_prefill_state` — per-slot состояние PLE.
- `Model::run_ple_layer`, `stage_ple_rows_deduped`, `stage_ple_from_slot`, `submit_ple_prefetch[_rows]` — PLE staging (см. doc 02 §5): dedup row-ids, prefetch в 2-слотовом ring, `PlePrefetchGuard`.
- `Model::run_linear_bf16_prepared`, `emit_attn_out`, `stage_embed_if_host`, `wait_step_in_consumed`, `emit_hc_read_prefill` (HC = hyper-connections? `hc_cluster.cu`), `run_moe_and_combine` — MoE + shared expert combine (`launch_forked_shared`, `early_aux_fork` — ранний fork shared-expert ветки), `kernels_q4::hc_post_combine[_moe_slots]`.
- `seal_stash = kv::is_sealed(...) ? st.seal_kv_stash[fi] : nullptr` — SealKV stash для квантованных full-attention слоёв.
- Ядра модели: `src/models/qwen4/kernels/{ops.cu, hc_cluster.cu, slots.cu, ple_dequant.cuh, ple_tree.h}` + `src/models/qwen4/kernels.h`.
- Spec/MTP: `src/models/qwen4/spec.cpp` (1108 строк), `mtp/{forward,load}.cpp` — MTP-головы (см. doc 05).

### 7.3 Роутер/MoE в Qwen4

256 экспертов, top-8, sigmoid-скоринг (route.cu generic), shared expert (inter=512) всегда активен; `run_moe_and_combine` объединяет routed+shared выходы; при spill — `SpillMoe` (doc 02 §6) с CPU-miss compute для форматов из `supports_cpu_miss_compute_format`.

## 8. Norm / RoPE / Head / Control

- `norm.cu`: `rms_norm` (bf16/f16/f32 входы, eps), `layer_norm` (weight+bias), активации: `gelu_tanh`, `gelu_exact`, `silu`, `squared_relu_tanh(+clamp)`, `squared_relu_tanh_to_q8_1` (fused квант), `swiglu`; конверсии `f32_to_bf16`, `bf16_to_f32`, `add_f32_to_bf16`, `add_inplace`, `add_bias`.
- `mhc.cu/.h` — multi-head cache норм (отдельный тип нормы для MLA/GDN-траекторий; 301 строка).
- `rope.cu/.h` (277 строк): RoPE для `k_rotary_dim=64` (partial), theta/precompute — see файл; вызывается из attn-ядер и GDN.
- `head/`: `topk_lm_head.cu/.h` (fused unembed+topk для спекуляции), `penalties.cu` (presence/frequency/repeat), `radix.cu`/`select.cu`/`slots.cu` (radix-select top-k по словарю), `bitmask.cu` (grammar bitmask), `pruned_unembed.cu/.h` (3825 строк — прунинг vocab-строк lm_head под активные токены/грамматики).
- `control/ops.cu` (312 строк): control-операции графа (memcpy-like, barriers между ветками).
- `blas/blas.cpp`: обёртки cuBLAS/cuBLASLt (perf-lint требует кэшировать `cublasLtMatmulAlgoGetHeuristic` — только здесь).

## 9. `src/nn/` — оркестрация ядер

`attn.{h,cpp}`, `embedding`, `head`, `linear`, `mla`, `mlp`, `moe`, `norm`, `dispatch.{h,cpp}` (чистый CPU-диспетчер форматов/путей), `tensor.h`, `ctx.h` ( scratch-аллокатор `nn::Ctx` — единый источник sizing per AGENTS.md), `internal.h`. `nn::*` вызывает `kernels::*` через `dispatch` — это уровень «ops», на нём собраны forward-циклы моделей (`models/<family>/forward.cpp`).

## 10. Краткая карта остальных архитектур

| Семейство | Файлы | Отличия от Qwen4 |
|---|---|---|
| **qwen35** | `src/models/qwen35/{arch.h,forward.cpp,batch.cpp,qwen35.cpp,state.cpp,mtp/}` | Qwen3.5: также гибрид GDN+full-attn; `arch.h` задаёт свои константы; MTP-головы; меньше интеграций (нет PLE/QSA/HC) |
| **deepseek** | `src/models/deepseek/{deepseek.cpp,forward.cpp,engram*,dspark/,kernels/{dspark,engram,vision}.cu}` | MLA-attention (`mla_*` ядра), Engram-память (`engram.cpp`, `engram_host.cpp`), DSPark drafter, vision-ветка |
| **nemochonk** | `src/models/nemochonk/{nemochonk.cpp,forward,decode,prefill,kernels/{gdp,gdp_wy,wide_residual,vision}.cu,mtp/}` | GDP/GDP-WY ядра (gated delta product?), wide-residual, MTP, vision |
| **muse_glimmer** | `src/models/muse_glimmer/{muse_glimmer.cpp,forward,batch,kernels/ops.cu,vision*}` | собственная ops-ветка + vision |
| **inkling2** | `src/models/inkling2/{inkling2.cpp,forward,dspark/,kernels/{draft/{attention,block,fold,markov,ops_dyn,rng},vision},shortlist.bin}` | DSpark drafter с draft-ядрами (block/fold/markov/rng), `shortlist.bin` → `generated/shortlist.inc` (CMake GenerateShortlist), vision |

Реестр семейств: `src/models/common/registry.cpp` + `models::register_family()` (генерируемые `runtime_entries.inc`); `models::detect_model(path)` → `DetectedModel{family, config, arch_name}`.

## 11. Замечания для RTX 5070 (sm_120)

- 5070 = CC 12.0: доступны `SEPPIA_HAS_SM120_FAMILY` ветки (block-scaled mxf8f6f4 MMA, e4m3/e2m1 hardware cvt при CUDA ≥13.1/13.2), но **не** `sm_120a`-специфичные цели CMake (`SEPPIA_HAS_SM120A_ENABLED` требует `120a/120f` в arch-списке; пресет `sm120` ставит `120`) — ядра `*_120a.cu` (block_gemm, wgemm_mxfp4/mxfp8/nvfp4_bf16tc_120a, qsa_select_120a, gqa_prefill_sparse_120a, nvfp4_quant_120a) **не компилируются** в пресете `sm120`; диспетчер откатывается на generic-пути (`quant_dispatch` caps, `moe.h` caps, `paths`). Это первый кандидат на проверку при «скорость упала после обновления»: сравни `pick_*_path()` hit_count и `perf_gates` (`decode_graph`, `moe_mma`, `l2_hints`) в `[seppia:perf]`-телеметрии.
- Hot decode-путь: `attn::decode` → `gqa_decode*`/`decode_seal*` (зависит от KV-формата), MoE → `wgemm*`/`s8tc*`, head → `topk_lm_head`/`pruned_unembed`.
---

## 12. Аддендум: верификация по факту (2026-12-30, main `32d68a3c`, RTX 5070)

**§11 требует поправки.** Утверждение, что ядра `*_120a.cu` не компилируются в пресете `sm120`, коду не соответствует: regex архитектур в `CMakeLists.txt` (`^(12[01])(a|f)?(-(real|virtual))?$`) матчит и голое `120`, `SEPPIA_HAS_SM120A_ENABLED` включается (CUDA ≥ 12.8), а `seppia_configure_120a_target()` собирает object-lib `*_120a` как `120f-real` (CUDA ≥ 12.9 + CMake ≥ 3.31.8), `-gencode compute_120a/sm_120a` (CMake < 3.31) либо `120a-real` (прочее). Эмпирическое подтверждение с работающего сервера (`build/perf120a`, CUDA 13.5): `/v1/stats` → `precision: "...[sm120a]"`, `perf_gates.moe_mma = ON`.

**Hardware cvt уже внедрён.** При CUDA 13.5 доступны `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT` / `SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT`; `kernels/common/nvfp4_quant.cuh` содержит цепочку `cvt.rn.bf16x2.e2m1x2` → `cvt.rn.f16x2.e2m1x2` → fallback. LUT `k_e4m3_to_s8_q4` в `kernels/moe/wgemm_int8.cu` остаётся (холодный путь; замена — только после замеров).

**Переезды структуры (wave5).** Spill: `src/models/common/spill*` → `src/moe/spill.{h,cpp}`; модель кроссовера в `src/moe/isa.{h,cpp}` (`CrossoverInput` isa.h:401, `compute_crossover_tokens` isa.cpp:129, `is_pinned_hybrid_spill_profitable` isa.cpp:154). Хуки `pending_spill_settle_rows` / `next_spill_settle_rows` больше не существуют. Prefill-prefetch есть (`schedule_prefetch_into`, банки/волны); кросс-слоевой prefetch промахов во время decode (задача I1) не реализован.

**Аудит SM-awareness (2026-12-30).** `gemv_native.cu`, `up_fast.cuh` — `pick_persistent_grid(..., facts.sms, ...)`; `s8tc*.cu`, `mx_decode.cu` — `eff_sms`/`sms` в split-k; `qsa_select.cu`, `pruned_unembed.cu`, `dflash2/q4_topk.cu` — per-device кэш SM; `gqa_decode.cu` — `args.sms`; `kv_resident.cu` — с ветки `perf/sm-aware-grid-sizing` (commit `9651a08d`): `kv_resident_default_ctas(sms)` вместо константы 128. GDN `recurrent.cu`: grid `v_heads × head_dim/k_cta_rows` (~256 CTA на Qwen4) — уже распараллелен.

**L2 persist.** Гейт `src/cuda/l2_window.h:214`: отказ при `total_state_bytes * 10 > l2_bytes * 9` («state exceeds L2») — на целевой машине это и есть `l2_persist=OFF` в телеметрии (состояние GDN 30 слоёв, ~60 МБ fp32, выше 90% L2 карты). Windowing persist (`hit_ratio`, `access_policy_max_window`) в коде уже есть, но гейтом не достигается; ослабление гейта — только после A/B-замеров.
