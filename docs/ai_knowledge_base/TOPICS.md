# TOPICS.md — тематический индекс документации движка

Канонические пофайловые описания — в томах `deep_01`…`deep_07` (порядок обхода = дерево исходников, алфавит внутри директорий).
Этот файл — тематическая навигация: тема → файлы → том с разбором. Строка: `файл(ы) — том`.
Индекс пересобирается скриптом по заголовкам томов; по мере завершения томов он дополняется.

## 00. Публичный API (include/seppia)

- `include/seppia/admission.h` (57 строк) — deep_01
- `include/seppia/draft.h` (392 строк) — deep_01
- `include/seppia/edit.h` (93 строк) — deep_01
- `include/seppia/edit_visit.h` (40 строк) — deep_01
- `include/seppia/engine.h` (564 строк) — deep_01
- `include/seppia/gpu.h` (192 строк) — deep_01
- `include/seppia/gpu_facts.h` (113 строк) — deep_01
- `include/seppia/kv.h` (299 строк) — deep_01
- `include/seppia/memory_cost.h` (420 строк) — deep_01
- `include/seppia/memory_plan.h` (51 строк) — deep_01
- `include/seppia/model_config.h` (242 строк) — deep_01
- `include/seppia/tier.h` (269 строк) — deep_01
- `include/seppia/types.h` (253 строк) — deep_01
- `include/seppia/vram.h` (237 строк) — deep_01
- `include/seppia/weights.h` (1090 строк) — deep_01
- `include/seppia/weights_policy.h` (58 строк) — deep_01

## 01. Ядро и CUDA-инфраструктура (core, cuda)

- `src/core/bump.h` (51 строк) — deep_01
- `src/core/check.h` (41 строк) — deep_01
- `src/core/checked.h` (56 строк) — deep_01
- `src/core/convert.h` (284 строк) — deep_01
- `src/core/dma_wave.h; src/core/dma_wave.cpp` (212 строк) — deep_01
- `src/core/fault.h; src/core/fault.cpp` (182 строк) — deep_01
- `src/core/json.h` (40 строк) — deep_01
- `src/core/layout.h; src/core/layout.cpp` (23 строк) — deep_01
- `src/core/load_plan.h; src/core/load_plan.cpp` (110 строк) — deep_01
- `src/core/log.h; src/core/log.cpp` (97 строк) — deep_01
- `src/core/math.h` (137 строк) — deep_01
- `src/core/os.h` (730 строк) — deep_01
- `src/core/os/cpu.cpp` (954 строк) — deep_01
- `src/core/os/direct_io.cpp` (911 строк) — deep_01
- `src/core/os/direct_io_internal.h` (32 строк) — deep_01
- `src/core/os/fs.cpp` (774 строк) — deep_01
- `src/core/os/iommu.cpp` (86 строк) — deep_01
- `src/core/os/mapped.cpp` (699 строк) — deep_01
- `src/core/os/mem.cpp` (1208 строк) — deep_01
- `src/core/os/net.cpp` (1203 строк) — deep_01
- `src/core/os/proc.cpp` (995 строк) — deep_01
- `src/core/os/term.cpp` (77 строк) — deep_01
- `src/core/os/tls.cpp` (723 строк) — deep_01
- `src/core/parse.h; src/core/parse.cpp` (306 строк) — deep_01
- `src/core/perf.h; src/core/perf.cpp` (315 строк) — deep_01
- `src/core/string_map.h` (22 строк) — deep_01
- `src/core/url.h; src/core/url.cpp` (53 строк) — deep_01
- `src/cuda/arena.h` (51 строк) — deep_01
- `src/cuda/buffer.cpp` (560 строк) — deep_01
- `src/cuda/buffer.h` (176 строк) — deep_01
- `src/cuda/check.h` (230 строк) — deep_01
- `src/cuda/device.cpp` (237 строк) — deep_01
- `src/cuda/device.h` (14 строк) — deep_01
- `src/cuda/device_probe.cu` (49 строк) — deep_01
- `src/cuda/dma.cpp` (140 строк) — deep_01
- `src/cuda/dma.h` (48 строк) — deep_01
- `src/cuda/doorbell.h` (289 строк) — deep_01
- `src/cuda/error.h` (80 строк) — deep_01
- `src/cuda/graph.cpp` (382 строк) — deep_01
- `src/cuda/graph.h` (59 строк) — deep_01
- `src/cuda/heap.cpp` (816 строк) — deep_01
- `src/cuda/heap.h` (173 строк) — deep_01
- `src/cuda/l2_window.h` (319 строк) — deep_01
- `src/cuda/nvml.cpp` (287 строк) — deep_01
- `src/cuda/nvml.h` (165 строк) — deep_01
- `src/cuda/pinned_ring.h` (438 строк) — deep_01
- `src/cuda/probe.cpp` (342 строк) — deep_01
- `src/cuda/probe.h` (29 строк) — deep_01
- `src/cuda/stream.h` (164 строк) — deep_01
- `src/cuda/uploader.cpp` (730 строк) — deep_01
- `src/cuda/uploader.h` (149 строк) — deep_01
- `src/cuda/vmm.cpp` (343 строк) — deep_01
- `src/cuda/vmm.h` (56 строк) — deep_01

## 02. Память и тиры (mem, tier)

- `src/mem/admission.cpp` (718 строк) — deep_02
- `src/mem/admission.h` (352 строк) — deep_02
- `src/mem/layout.h` (656 строк) — deep_02
- `src/mem/plan.cpp` (2425 строк) — deep_02
- `src/mem/plan.h` (3 строк) — deep_02
- `src/mem/pool.h` (104 строк) — deep_02
- `src/mem/profile.cpp` (411 строк) — deep_02
- `src/mem/profile.h` (4 строк) — deep_02
- `src/mem/solver.cpp` (357 строк) — deep_02
- `src/mem/solver.h` (188 строк) — deep_02
- `src/mem/vmm_layout.h` (57 строк) — deep_02
- `src/tier/budget.h` (63 строк) — deep_02
- `src/tier/chunked_slab.cpp` (906 строк) — deep_02
- `src/tier/chunked_slab.h` (211 строк) — deep_02
- `src/tier/disk.cpp` (1663 строк) — deep_02
- `src/tier/disk.h` (14 строк) — deep_02
- `src/tier/host_ram.cpp` (136 строк) — deep_02
- `src/tier/internal.h` (145 строк) — deep_02
- `src/tier/make.cpp` (369 строк) — deep_02
- `src/tier/prefix.h` (73 строк) — deep_02
- `src/tier/slab.cpp` (398 строк) — deep_02
- `src/tier/slab.h` (144 строк) — deep_02
- `src/tier/state.h` (43 строк) — deep_02

## 03. Загрузка и квантование весов (weights)

- `src/weights/edit.cpp` (412 строк) — deep_02
- `src/weights/edit.h` (44 строк) — deep_02
- `src/weights/edit_upload.cpp` (63 строк) — deep_02
- `src/weights/exl3.cpp` (77 строк) — deep_02
- `src/weights/exl3.h` (38 строк) — deep_02
- `src/weights/exl3_upload.cpp` (357 строк) — deep_02
- `src/weights/exl3_upload.h` (45 строк) — deep_02
- `src/weights/host_table.cpp` (1102 строк) — deep_02
- `src/weights/host_table.h` (214 строк) — deep_02
- `src/weights/host_table_uva.cpp` (76 строк) — deep_02
- `src/weights/host_table_uva.h` (45 строк) — deep_02
- `src/weights/io/checkpoint.cpp` (1218 строк) — deep_02
- `src/weights/io/checkpoint.h` (179 строк) — deep_02
- `src/weights/io/gguf.cpp` (460 строк) — deep_02
- `src/weights/io/gguf.h` (153 строк) — deep_02
- `src/weights/io/pack_v3.cpp` (620 строк) — deep_02
- `src/weights/io/pack_v3.h` (84 строк) — deep_02
- `src/weights/io/safetensors.cpp` (650 строк) — deep_02
- `src/weights/io/safetensors.h` (119 строк) — deep_02
- `src/weights/iq_grids.h` (696 строк) — deep_02
- `src/weights/layout.h` (679 строк) — deep_02
- `src/weights/nvfp4_reorder.cpp` (1139 строк) — deep_02
- `src/weights/nvfp4_reorder.h` (153 строк) — deep_02
- `src/weights/policy.cpp` (230 строк) — deep_02
- `src/weights/qcache.cpp` (431 строк) — deep_02
- `src/weights/qcache.h` (114 строк) — deep_02
- `src/weights/quant_blocks.h` (405 строк) — deep_02
- `src/weights/repack.h` (37 строк) — deep_02
- `src/weights/repack_moe.cpp` (95 строк) — deep_02
- `src/weights/repack_mxfp4.cpp` (182 строк) — deep_02
- `src/weights/tile_layout.h` (470 строк) — deep_02

## 04. Ядра: attention и GDN/state-space

- `src/kernels/attn/attn.h` (445 строк) — deep_04
- `src/kernels/attn/common.cuh` (536 строк) — deep_04
- `src/kernels/attn/decode_lb.cu` (733 строк) — deep_04
- `src/kernels/attn/decode_m1.cu` (530 строк) — deep_04
- `src/kernels/attn/decode_paged.cu` (1120 строк) — deep_04
- `src/kernels/attn/decode_seal.cu` (39 строк) — deep_04
- `src/kernels/attn/decode_seal.cuh` (554 строк) — deep_04
- `src/kernels/attn/decode_seal_low.cu` (14 строк) — deep_04
- `src/kernels/attn/decode_tc.cu` (902 строк) — deep_04
- `src/kernels/attn/dispatch.cpp` (306 строк) — deep_04
- `src/kernels/attn/gqa_common.cuh` (872 строк) — deep_04
- `src/kernels/attn/gqa_decode.cu` (559 строк) — deep_04
- `src/kernels/attn/gqa_decode_device.cuh` (814 строк) — deep_04
- `src/kernels/attn/gqa_decode_paged.cu` (1906 строк) — deep_04
- `src/kernels/attn/gqa_decode_tc.cu` (827 строк) — deep_04
- `src/kernels/attn/gqa_pack.cu` (807 строк) — deep_04
- `src/kernels/attn/gqa_pack_paged.cu` (1201 строк) — deep_04
- `src/kernels/attn/gqa_prefill.cu` (508 строк) — deep_04
- `src/kernels/attn/gqa_prefill_device.cuh` (945 строк) — deep_04
- `src/kernels/attn/gqa_prefill_seal.cu` (679 строк) — deep_04
- `src/kernels/attn/gqa_prefill_sparse.cu` (1730 строк) — deep_04
- `src/kernels/attn/gqa_prefill_sparse_120a.cu` (20 строк) — deep_04
- `src/kernels/attn/gqa_prefill_sparse_fp8tc.cuh` (545 строк) — deep_04
- `src/kernels/attn/gqa_prefill_sparse_i8tc.cuh` (670 строк) — deep_04
- `src/kernels/attn/gqa_qsa.h` (769 строк) — deep_04
- `src/kernels/attn/kv_codec.cuh` (843 строк) — deep_04
- `src/kernels/attn/kv_codec_bits.cuh` (511 строк) — deep_04
- `src/kernels/attn/kv_resident.cu` (725 строк) — deep_04
- `src/kernels/attn/kv_resident.h` (168 строк) — deep_04
- `src/kernels/attn/mla.h` (195 строк) — deep_04
- `src/kernels/attn/mla_common.cuh` (212 строк) — deep_04
- `src/kernels/attn/mla_decode.cu` (815 строк) — deep_04
- `src/kernels/attn/mla_pack.cu` (911 строк) — deep_04
- `src/kernels/attn/mla_prefill.cu` (623 строк) — deep_04
- `src/kernels/attn/pack_paged.cu` (779 строк) — deep_04
- `src/kernels/attn/prefill.cu` (811 строк) — deep_04
- `src/kernels/attn/prefill_lb.cu` (435 строк) — deep_04
- `src/kernels/attn/prefill_seal.cu` (519 строк) — deep_04
- `src/kernels/attn/qsa_append.cu` (762 строк) — deep_04
- `src/kernels/attn/qsa_prefill_u16.cuh` (726 строк) — deep_04
- `src/kernels/attn/qsa_radix.cuh` (892 строк) — deep_04
- `src/kernels/attn/qsa_score.cu` (423 строк) — deep_04
- `src/kernels/attn/qsa_select.cu` (997 строк) — deep_04
- `src/kernels/attn/qsa_select_120a.cu` (18 строк) — deep_04
- `src/kernels/attn/seal_codec.cuh` (977 строк) — deep_04
- `src/kernels/attn/seal_pack.cu` (425 строк) — deep_04
- `src/kernels/attn/sparse_indexer.cu` (693 строк) — deep_04
- `src/kernels/attn/sparse_indexer.h` (84 строк) — deep_04
- `src/kernels/gdn/conv1d.cu` (583 строк) — deep_04
- `src/kernels/gdn/gdn.h` (429 строк) — deep_04
- `src/kernels/gdn/gdn_device.cuh` (183 строк) — deep_04
- `src/kernels/gdn/norm_gated.cu` (398 строк) — deep_04
- `src/kernels/gdn/prefill.cu` (1566 строк) — deep_04
- `src/kernels/gdn/recurrent.cu` (2189 строк) — deep_04
- `src/kernels/gdn/slots.cu` (2138 строк) — deep_04
- `src/kernels/gdn/slots_commit.cu` (379 строк) — deep_04
- `src/kernels/gdn/tree_plan.h` (230 строк) — deep_04

## 05. Ядра: LM-head / unembed / logits

- `src/kernels/head/bitmask.cu` (53 строк) — deep_04
- `src/kernels/head/head.h` (344 строк) — deep_04
- `src/kernels/head/head_device.cuh` (347 строк) — deep_04
- `src/kernels/head/penalties.cu` (52 строк) — deep_04
- `src/kernels/head/pruned_unembed.cu` (3825 строк) — deep_04
- `src/kernels/head/pruned_unembed.cu` — deep_04
- `src/kernels/head/pruned_unembed.cu` — deep_04
- `src/kernels/head/pruned_unembed.cu` — deep_04
- `src/kernels/head/pruned_unembed.h` (345 строк) — deep_04
- `src/kernels/head/radix.cu` (697 строк) — deep_04
- `src/kernels/head/select.cu` (906 строк) — deep_04
- `src/kernels/head/slots.cu` (958 строк) — deep_04
- `src/kernels/head/topk_lm_head.cu` (1086 строк) — deep_04
- `src/kernels/head/topk_lm_head.h` (38 строк) — deep_04

## 06. Ядра: norm и rope

- `src/kernels/norm/mhc.cu` (301 строк) — deep_04
- `src/kernels/norm/mhc.h` (35 строк) — deep_04
- `src/kernels/norm/norm.cu` (426 строк) — deep_04
- `src/kernels/norm/norm.h` (62 строк) — deep_04
- `src/kernels/rope/rope.cu` (277 строк) — deep_04
- `src/kernels/rope/rope.h` (63 строк) — deep_04

## 07. Ядра: dense/quant/moe/blas/common

- `src/kernels/blas/blas.cpp` (1123 строк) — deep_03
- `src/kernels/blas/blas.h` (51 строк) — deep_03
- `src/kernels/common/arch.cuh` (30 строк) — deep_03
- `src/kernels/common/atomic.cuh` (32 строк) — deep_03
- `src/kernels/common/attr_cache.h` (130 строк) — deep_03
- `src/kernels/common/convert.cuh` (369 строк) — deep_03
- `src/kernels/common/dispatch.cuh` (176 строк) — deep_03
- `src/kernels/common/exl3_device.cuh` (262 строк) — deep_03
- `src/kernels/common/fp8x.cuh` (195 строк) — deep_03
- `src/kernels/common/iq_grids.cuh` (35 строк) — deep_03
- `src/kernels/common/l2.cuh` (293 строк) — deep_03
- `src/kernels/common/mma.cuh` (181 строк) — deep_03
- `src/kernels/common/numerics.cuh` (276 строк) — deep_03
- `src/kernels/common/nvfp4_quant.cuh` (162 строк) — deep_03
- `src/kernels/common/nvfp4_quant_120a.cu` (165 строк) — deep_03
- `src/kernels/common/pdl.cuh` (403 строк) — deep_03
- `src/kernels/common/q8_emit.cuh` (45 строк) — deep_03
- `src/kernels/common/q8_quant.cuh` (39 строк) — deep_03
- `src/kernels/common/quant_blocks.cuh` (176 строк) — deep_03
- `src/kernels/common/quant_decode.cuh` (589 строк) — deep_03
- `src/kernels/common/quant_dispatch.cuh` (278 строк) — deep_03
- `src/kernels/common/slot_input.h` (29 строк) — deep_03
- `src/kernels/common/sync.cuh` (433 строк) — deep_03
- `src/kernels/common/topk.cuh` (478 строк) — deep_03
- `src/kernels/common/tree_spec.h` (84 строк) — deep_03
- `src/kernels/control/control.h` (103 строк) — deep_04
- `src/kernels/control/ops.cu` (312 строк) — deep_04
- `src/kernels/dense/block_gemm_120a.cu` (979 строк) — deep_03
- `src/kernels/dense/dense.h` (728 строк) — deep_03
- `src/kernels/dense/dequant.cu` (665 строк) — deep_03
- `src/kernels/dense/embed.cu` (225 строк) — deep_03
- `src/kernels/dense/exl3_dense.cu` (964 строк) — deep_03
- `src/kernels/dense/fp8_a16.cu` (554 строк) — deep_03
- `src/kernels/dense/fp8_a16.cuh` (1348 строк) — deep_03
- `src/kernels/dense/fp8_common.cuh` (61 строк) — deep_03
- `src/kernels/dense/gate_common.cuh` (132 строк) — deep_03
- `src/kernels/dense/gates.cu` (583 строк) — deep_03
- `src/kernels/dense/gemv.cu` (906 строк) — deep_03
- `src/kernels/dense/gemv_common.cuh` (683 строк) — deep_03
- `src/kernels/dense/gemv_dp4a.cu` (980 строк) — deep_03
- `src/kernels/dense/gemv_gated_mix.cu` (918 строк) — deep_03
- `src/kernels/dense/gemv_native.cu` (969 строк) — deep_03
- `src/kernels/dense/gemv_q8_quant.cu` (110 строк) — deep_03
- `src/kernels/dense/gemv_silu.cu` (555 строк) — deep_03
- `src/kernels/dense/gemv_swiglu.cu` (769 строк) — deep_03
- `src/kernels/dense/gemv_topk.cu` (362 строк) — deep_03
- `src/kernels/dense/grouped_proj.cu` (272 строк) — deep_03
- `src/kernels/dense/grouped_proj.h` (28 строк) — deep_03
- `src/kernels/dense/mix.cu` (489 строк) — deep_03
- `src/kernels/dense/mix_device.cuh` (638 строк) — deep_03
- `src/kernels/dense/mix_fused_l2.cu` (750 строк) — deep_03
- `src/kernels/dense/mx_decode.cu` (1867 строк) — deep_03
- `src/kernels/dense/nvfp4_quant_120a.cu` (224 строк) — deep_03
- `src/kernels/dense/q8_tc_gemm.cu` (451 строк) — deep_03
- `src/kernels/dense/reduce.cuh` (322 строк) — deep_03
- `src/kernels/dense/router.cu` (975 строк) — deep_03
- `src/kernels/dense/rows.cu` (1030 строк) — deep_03
- `src/kernels/dense/s8tc.cu` (675 строк) — deep_03
- `src/kernels/dense/s8tc_device.cuh` (656 строк) — deep_03
- `src/kernels/dense/s8tc_fused.cu` (1273 строк) — deep_03
- `src/kernels/dense/s8tc_repack.cu` (875 строк) — deep_03
- `src/kernels/dense/s8tc_tiled.cu` (471 строк) — deep_03
- `src/kernels/dense/s8tc_tiles.cuh` (331 строк) — deep_03
- `src/kernels/dense/s8tc_topk_stage1.cu` (546 строк) — deep_03
- `src/kernels/dense/s8tc_topk_wide.cu` (763 строк) — deep_03
- `src/kernels/dense/small_gemm.cu` (538 строк) — deep_03
- `src/kernels/dense/w8a8_gemm.cu` (369 строк) — deep_03
- `src/kernels/dense/weight_tile.cuh` (831 строк) — deep_03
- `src/kernels/dense/weight_tile_dp4a.cuh` (850 строк) — deep_03
- `src/kernels/moe/cache.cu` (595 строк) — deep_03
- `src/kernels/moe/cache.h` (121 строк) — deep_03
- `src/kernels/moe/common.cuh` (859 строк) — deep_03
- `src/kernels/moe/decode_formats.cuh` (1099 строк) — deep_03
- `src/kernels/moe/down.cu` (705 строк) — deep_03
- `src/kernels/moe/down_120a.cu` (35 строк) — deep_03
- `src/kernels/moe/down_fast_mma.cuh` (444 строк) — deep_03
- `src/kernels/moe/down_fast_stream.cuh` (576 строк) — deep_03
- `src/kernels/moe/down_kquant.cu` (891 строк) — deep_03
- `src/kernels/moe/exl3_decode.cu` (1031 строк) — deep_03
- `src/kernels/moe/exl3_prefill.cu` (652 строк) — deep_03
- `src/kernels/moe/iq_dp4a.cu` (335 строк) — deep_03
- `src/kernels/moe/kquant_down_codec.cuh` (770 строк) — deep_03
- `src/kernels/moe/lora.cu` (762 строк) — deep_03
- `src/kernels/moe/moe.h` (554 строк) — deep_03
- `src/kernels/moe/mxfp4_decode.cu` (1388 строк) — deep_03
- `src/kernels/moe/nvfp4_bf16tc.cu` (266 строк) — deep_03
- `src/kernels/moe/nvfp4_bf16tc.cuh` (1477 строк) — deep_03
- `src/kernels/moe/nvfp4_bf16tc_120a.cu` (68 строк) — deep_03
- `src/kernels/moe/nvfp4_decode.h` (59 строк) — deep_03
- `src/kernels/moe/repack.cu` (171 строк) — deep_03
- `src/kernels/moe/route.cu` (661 строк) — deep_03
- `src/kernels/moe/s8tc_device.cuh` (635 строк) — deep_03
- `src/kernels/moe/s8tc_down.cu` (874 строк) — deep_03
- `src/kernels/moe/s8tc_up.cu` (1256 строк) — deep_03
- `src/kernels/moe/spill_ring.cu` (512 строк) — deep_03
- `src/kernels/moe/spill_ring.h` (64 строк) — deep_03
- `src/kernels/moe/up.cu` (664 строк) — deep_03
- `src/kernels/moe/up_120a.cu` (33 строк) — deep_03
- `src/kernels/moe/up_fast.cuh` (503 строк) — deep_03
- `src/kernels/moe/up_kquant.cu` (697 строк) — deep_03
- `src/kernels/moe/wgemm.cu` (990 строк) — deep_03
- `src/kernels/moe/wgemm_120a.cu` (726 строк) — deep_03
- `src/kernels/moe/wgemm_common.cuh` (447 строк) — deep_03
- `src/kernels/moe/wgemm_fp8.cu` (739 строк) — deep_03
- `src/kernels/moe/wgemm_int8.cu` (714 строк) — deep_03
- `src/kernels/moe/wgemm_mx_common.cuh` (113 строк) — deep_03
- `src/kernels/moe/wgemm_mxfp4_120a.cu` (1049 строк) — deep_03
- `src/kernels/moe/wgemm_mxfp8_120a.cu` (501 строк) — deep_03
- `src/kernels/moe/wgemm_q8.cu` (786 строк) — deep_03
- `src/kernels/moe/wgemm_q8_formats.cuh` (651 строк) — deep_03

## 08. NN-примитивы (nn)

- `src/nn/attn.cpp` (88 строк) — deep_05
- `src/nn/attn.h` (67 строк) — deep_05
- `src/nn/ctx.h` (163 строк) — deep_05
- `src/nn/dispatch.cpp` (593 строк) — deep_05
- `src/nn/dispatch.h` (202 строк) — deep_05
- `src/nn/embedding.cpp` (228 строк) — deep_05
- `src/nn/embedding.h` (51 строк) — deep_05
- `src/nn/head.cpp` (446 строк) — deep_05
- `src/nn/head.h` (86 строк) — deep_05
- `src/nn/internal.h` (57 строк) — deep_05
- `src/nn/linear.cpp` (1002 строк) — deep_05
- `src/nn/linear.cpp` — deep_05
- `src/nn/linear.h` (71 строк) — deep_05
- `src/nn/mla.cpp` (617 строк) — deep_05
- `src/nn/mla.h` (115 строк) — deep_05
- `src/nn/mlp.cpp` (250 строк) — deep_05
- `src/nn/mlp.h` (48 строк) — deep_05
- `src/nn/moe.cpp` (896 строк) — deep_05
- `src/nn/moe.cpp` — deep_05
- `src/nn/moe.h` (102 строк) — deep_05
- `src/nn/norm.cpp` (63 строк) — deep_05
- `src/nn/norm.h` (76 строк) — deep_05
- `src/nn/tensor.h` (90 строк) — deep_05

## 09. LoRA (lora)

- `src/lora/fold.cu` (497 строк) — deep_02
- `src/lora/fold_layout.h` (126 строк) — deep_02
- `src/lora/keys.cpp` (457 строк) — deep_02
- `src/lora/lora.h` (313 строк) — deep_02
- `src/lora/stack.cpp` (764 строк) — deep_02
- `src/lora/stack_parse.cpp` (974 строк) — deep_02
- `src/lora/stack_types.h` (159 строк) — deep_02

## 10. KV-кэш: resident/paged/elastic/spill (models/common)

- `src/models/common/elastic.cpp` (1035 строк) — deep_05
- `src/models/common/elastic.h` (231 строк) — deep_05
- `src/models/common/elastic_plan.cpp` (901 строк) — deep_05
- `src/models/common/elastic_plan.h` (344 строк) — deep_05
- `src/models/common/kv_lifecycle.cpp` (562 строк) — deep_05
- `src/models/common/kv_lifecycle.h` (217 строк) — deep_05
- `src/models/common/kv_mirror.cpp` (241 строк) — deep_05
- `src/models/common/kv_mirror.h` (123 строк) — deep_05
- `src/models/common/kv_resident.cpp` (1144 строк) — deep_05
- `src/models/common/kv_resident.h` (419 строк) — deep_05

## 11. Спекулятивное декодирование (models/common/spec)

- `src/models/common/spec/auto_budget.cpp` (134 строк) — deep_05
- `src/models/common/spec/auto_budget.h` (42 строк) — deep_05
- `src/models/common/spec/draft_io.h` (41 строк) — deep_05
- `src/models/common/spec/make.cpp` (55 строк) — deep_05
- `src/models/common/spec/mtp.cpp` (1028 строк) — deep_05
- `src/models/common/spec/mtp.h` (162 строк) — deep_05
- `src/models/common/spec/mtp_ops.h` (94 строк) — deep_05
- `src/models/common/spec/mtp_pool.cpp` (777 строк) — deep_05
- `src/models/common/spec/mtp_pool.h` (309 строк) — deep_05

## 12. Загрузка моделей: loader/footprint/registry (models/common)

- `src/models/common/footprint.cpp` (97 строк) — deep_05
- `src/models/common/footprint.h` (1187 строк) — deep_05
- `src/models/common/loader.cpp` (2196 строк) — deep_05
- `src/models/common/loader.h` (505 строк) — deep_05
- `src/models/common/model.h` (477 строк) — deep_05
- `src/models/common/probe.h` (131 строк) — deep_05
- `src/models/common/registry.cpp` (482 строк) — deep_05
- `src/models/common/registry.h` (107 строк) — deep_05

## 13. Сэмплирование и logprobs (models/common)

- `src/models/common/head_policy.h` (54 строк) — deep_05
- `src/models/common/logprob_capture.cpp` (72 строк) — deep_05
- `src/models/common/logprob_capture.h` (44 строк) — deep_05
- `src/models/common/logprob_math.cpp` (75 строк) — deep_05
- `src/models/common/logprob_math.h` (13 строк) — deep_05
- `src/models/common/pruned_head.h` (154 строк) — deep_05
- `src/models/common/sampler.cpp` (946 строк) — deep_05
- `src/models/common/sampler.h` (220 строк) — deep_05

## 14. Инфраструктура моделей: graphs/batch/reclaim/dflash2/moe (models/common)

- `src/models/common/adapter_stage.h` (69 строк) — deep_05
- `src/models/common/batch.h` (218 строк) — deep_05
- `src/models/common/dflash2.h` (453 строк) — deep_05
- `src/models/common/dflash2/config.cpp` (976 строк) — deep_05
- `src/models/common/dflash2/forward.cpp` (1150 строк) — deep_05
- `src/models/common/dflash2/graph.cpp` (1547 строк) — deep_05
- `src/models/common/dflash2/internal.h` (46 строк) — deep_05
- `src/models/common/dflash2/kernels.h` (156 строк) — deep_05
- `src/models/common/dflash2/kernels/attn.cu` (1320 строк) — deep_05
- `src/models/common/dflash2/kernels/device.cuh` (91 строк) — deep_05
- `src/models/common/dflash2/kernels/gemv.cu` (809 строк) — deep_05
- `src/models/common/dflash2/kernels/q4_topk.cu` (1136 строк) — deep_05
- `src/models/common/dflash2/kernels/select_common.cuh` (255 строк) — deep_05
- `src/models/common/dflash2/kernels/select_tree.cu` (734 строк) — deep_05
- `src/models/common/dflash2/kernels/select_walk.cu` (387 строк) — deep_05
- `src/models/common/dflash2/load.cpp` (1209 строк) — deep_05
- `src/models/common/dflash2/slots.cpp` (948 строк) — deep_05
- `src/models/common/dflash2_config.h` (487 строк) — deep_05
- `src/models/common/expert_tier.cpp` (1048 строк) — deep_05
- `src/models/common/expert_tier.h` (196 строк) — deep_05
- `src/models/common/expert_tier_host.h` (57 строк) — deep_05
- `src/models/common/expert_tier_plan.cpp` (476 строк) — deep_05
- `src/models/common/expert_tier_plan.h` (102 строк) — deep_05
- `src/models/common/graph.h` (61 строк) — deep_05
- `src/models/common/graph_host.h` (333 строк) — deep_05
- `src/models/common/hybrid.h` (186 строк) — deep_05
- `src/models/common/hybrid/kernels/device.cuh` (307 строк) — deep_05
- `src/models/common/hybrid/kernels/ops.cu` (2238 строк) — deep_05
- `src/models/common/moe_lora.h` (39 строк) — deep_05
- `src/models/common/reclaim.cpp` (214 строк) — deep_05
- `src/models/common/reclaim.h` (172 строк) — deep_05

---
Разделов: 406; файлов покрыто: 414.
