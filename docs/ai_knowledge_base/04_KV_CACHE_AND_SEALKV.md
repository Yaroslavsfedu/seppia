# 04 — KV CACHE AND SEALKV

> Проверено по коду на commit `b1394d60`: `include/seppia/kv.h`, `src/engine/kv_pool.{h,cpp}` (1896 строк), `kv_pool_tier.cpp`, `kv_pool_vmm.cpp`, `kv_hash.cpp`, `kv_state.{h,cpp}`, `src/kernels/attn/{seal_codec.cuh, kv_codec.cuh, kv_codec_bits.cuh, decode_seal.cuh, decode_seal.cu, prefill_seal.cu, gqa_prefill_seal.cu, seal_pack.cu, kv_resident.*}`, `src/models/common/{kv_lifecycle,kv_mirror,kv_resident}.*`, `docs/sealkv.md` (сверено с кодом).

---

## 1. Форматы KV (`include/seppia/kv.h`)

`kv::Format` — 12 значений: `bf16, fp8, int8, k8v4, int4, fp4, tq4, tq3, seal4, seal42, seal3, seal2`. Алиас парсинга: `"q8_0"` → `int8`.

`kv::spec(fmt, head_dim=128)` → `Spec{format, is_low_bit, has_rotation, is_hw_fp8_required, block_tokens, k_block_bytes, v_block_bytes, aux_block_bytes}` (байты на блок на голову; `static_assert`: все блоки кратны 16):

| fmt | block_tokens | k_block_bytes | v_block_bytes | aux |
|---|---|---|---|---|
| bf16 | 1 | 2d | 2d | 0 |
| fp8 | 1 | d | d | 0 |
| int8 | 16 | 16d+32 | 16d+32 | 0 |
| k8v4 | 16 | 16d+32 | 8d | 0 |
| fp4 | 16 | 9d | 9d | 0 |
| int4 / tq4 | 16 | 8d+32 | 8d | 0 |
| tq3 | 16 | 6d+32 | 6d | 0 |
| seal4 | 16 | 8d+32h | 8d+32h | 144h |
| seal42 | 16 | 8d+32h | 4d+32h | 144h |
| seal3 | 16 | 6d+32h | 6d+32h | 144h |
| seal2 | 16 | 4d+32h | 4d+32h | 144h |

где `d = head_dim`, `h = head_dim/128` (для 128: h=1). `is_sealed(fmt)` = seal4/seal42/seal3/seal2.

**SealKV-константы**: `k_seal_sink_tokens=128`, `k_seal_ring_tokens=256`, `k_seal_eff_tail_tokens=240` (W_eff), `k_seal_distance_tokens=208` (Δ), `k_seal_block_tokens=16`.

**Трёхзонная раскладка** (на полную-attention голову, `seal_boundary()`):
1. **Sink**: позиции 0..127 — ротированный BF16 (всегда точный).
2. **Sealed interior**: позиции 128..M-1 — полные 16-токенные блоки CPTC-кванта; `seal_boundary(tokens)` = `min(tokens,128)` при токенах < 368, иначе `ceil16(tokens) - 240`.
3. **Recent ring**: последние 256 слотов ротированного BF16, логический хвост W_eff=240 при физическом кольце 256 — запас 16 слотов под spec-rollback (до 8 verify-токенов при commit=1: последний sealed-блок минимум на 193 токена позади frontier, 10 guard-слотов).

Фиксированные байты sealed-формата: `fixed_bytes(fmt,cfg) = effective_full_visits * 2 * (seal_sink_visit_bytes + seal_win_visit_bytes)`, где visit = `kv_heads * {128|256} * head_dim * 2` (BF16 sink+ring на каждый full-visit). Для Qwen4-35B-A3B: 10 full-visits → ~12 MiB (docs/sealkv.md: «fixed 12 MiB rotated BF16 buffer»).

**MLA** (`MlaSpec`, `mla_spec(fmt,cfg)`): отдельная раскладка для DeepSeek-MLA: `page_tokens = effective_mla_page_tokens()`, pos-bytes = latent+compressed+indexer; для seal2: `lat = ceil(rank/4) + rope + ceil(rank/32)` и т.д.

## 2. Кодировки форматов (`kv_codec_bits.cuh`, namespace `kvf`)

Блок = 16 токенов (`k_lb_blk=16`), `k_d = head_dim`. Побиновая укладка (формулы из кода):

- **i4** (`int4`/`tq4`-семейство): `k_step=0.3352f`; код `code_of(x) = clamp(round-ish(x/step)+8, 0, 15)` (offset-binary вокруг нуля: `n = int(t≥0? t : t-1) + 8`); слово `k_word(j,kk,t4) = ((j&7)*4+t4)*8 + kk*2 + (j>>3)`; scale-офсеты `k_scale_off(j) = 16d/2 + 2*((j&7)*2+(j>>3))` — half-scale на 8-токенную группу; `k_k_bytes = 16d/2 + 32`, `k_v_bytes = 16d/2`.
- **i8**: `k_bytes = 16d + 32`; scale `scale_of(amax) = f2h(amax/127)` (half, на 16-токенную группу по 2 scale: `k_scale_off(j) = 16d + 4*(j&7) + 2*(j>>3)`); код `clamp(round(x/s), -127, 127)`; побайтовая развёртка `k_byte(j,d)`/`v_byte(j,d)` с interleave под `ldmatrix`/mma-фрагменты (lane-маппинг `(j&7)*4 + ((d&15)&7)>>1`).
- **f4** (FP4 e2m1 + FP8-.scale): `k_bytes = 16d/2 + 16d/16`; `scale_of(amax)` упаковывает в 1 байт: exponent в битах 7..3 (`(e+15)<<3`) + 3-битная мантисса `r` (round-to-nearest-even по `rem`), `scale_val(b) = h2f(b<<7)/1024`; магнитуда `mag_of(t)` — 3-битный код порогов 0.25/0.75/1.25/1.75/2.5/3.5...
- **k8v4**: K в int8 (16d+32), V в 4-бит (8d).

Чтение/декод в ядрах: `K4Tile<Tq>`, `KTq3Regs`, `K8Regs`, `KFRegs`, `V4Tile<Tq>`, `VTq3Regs` (`kv_codec.cuh`) — `load_k/load_v` через `ld_blk*` с L2-evict политикой (`l2::Evict`), `unpack_k/unpack_v` → mma-фрагменты `a[4]`, `k_scale()` (half2→float2). Декод выполняется **в регистрах** прямо перед `mma.m16n8k16` — отдельного прохода по памяти нет.

## 3. SealKV: квантование (encode) и декод (decode)

### 3.1 Encode (`seal_codec.cuh` + Viterbi-энкодер)

Конвейер на завершённый 16-токенный блок (по `docs/sealkv.md` + коду):
1. **Rotation**: нормализованное Walsh-Hadamard преобразование 128-мерных векторов + фиксированный знаковый вектор: `seal_sign(d)` из `k_seal_sign_lo=0x2638575833613CF3`, `k_seal_sign_hi=0x1D8EB24658C92DBULL` (бит d&63); `rotate_seal(x[4], lane)`: `x[e] *= sign * k_rsqrt_d; fwht128(x, lane)`; обратное — `unrotate_seal`.
2. **Block mean**: per-channel среднее блока фиксированным pairwise FP32-деревом (bitwise-идемпотентно между prefill/extend/decode); квантуется в **offset-binary INT4 с одним BF16 scale на блок**: `mu[e] = m_val * ((u_pack >> (4e)) & 0xF) - 8` (`decode_seal_half_aux`: packed nibbles по 2 на lane, `m_val` — BF16 по смещению 128 aux-блока).
3. **Residual coding (CPTC L=10)**: остаток нормируется по population-std против целевой std `k_seal_sigma_c = 2.0f`; кодируется warp-специализированным **tail-biting Viterbi с L=10** и 12-шаговой boundary-padding.
4. **Кодбук**: 10-битные sliding-windows хэшируются `a0=0x39C0`, `a1=0x4E00` в симметричную 64-entries E2M5-таблицу; полная 1024-entries таблица (`k_seal_lut_entries=1024`, `k_cptc10_tab64_f16_c[64]` в `__constant__`): 127 различных значений, zero-mean, std 2.000764, диапазон [-6.75, +6.75], ≤5 мантисс-бит, bit-exact в FP16 и BF16. Декод: `cptc10_f16(w)`: `x0=((0x39C0*w)&0xFFFF)>>10; x1=((0x4E00*w)&0xFFFF)>>10; h=x0+x1; h<64 ? tab[h] : tab[126-h]|0x8000`.
5. **Aux-блок (144 B на голову, `k_seal_aux_bytes=144`)**: 64 B K-nibble-упаковка (`ab+2*lane` uint16 на lane), 64 B V-nibble (`ab+64+2*lane`), BF16 K-mean (`ab+128`), BF16 V-mean (`ab+130`), + scale-полосы. Блочная раскладка: `SealTag<B_K,B_V>`: `k_key_block_bytes = B_K*256+32`, `k_val_block_bytes = B_V*256+32` (256 B кодовых слов на 16 токенов × B бит/токен... фактически `B*16 tokens*16 bits` words + 32 B scales).

**Viterbi SMEM** (`ViterbiWarpSmem<B>`): `k_ns = 1<<(10-B)` состояний; cost-массив `2*k_ns*4 B`, z-массив, bp-матрица `128 * k_bp_row_bytes` (32 B при B=4, 64 B при B<4); `seal_viterbi_b2_smem_bytes<Rows> = 2*256*4 + Rows*64`.

### 3.2 Decode в attention-ядрах (`attend_seal_block_direct`)

Без декомпрессии в память — декод прямо в MMA-фрагменты:
1. `load_cptc_words<B,E>(blk, w0, w1, lane, pol)`: B=4 → два `uint4` (`ld_blk16` по смещениям 0 и 512); B=3 → три `ld_blk4` (0/384 + 12*lane); B=2 → два `uint2` (`ld_blk8`, 0 и 256 + 8*lane).
2. `decode_cptc_slice<B>(w0,w1,ks,s_lut,lane,a[4])`: для среза из `B*16*ks` бит: `word0 = (B*16*ks)>>5`, word-индексы `(word0+i)% (4B)`; слова собираются через `__shfl_sync` из lane-владельцев (`select_cptc_word<B>`); 10-битные окна извлекаются `extract_w10<B>` (`__funnelshift_r(s0,s1,rel) & 0x3FF`; для B=2 — 2 слова, для B=3 — 3); каждое окно → `read_seal_lut` → два FP16 packing'ятся в `a[0..3]` (`pack2`: `ha | hb<<16`).
3. Q·K: 8 срезов (`ksl=0..7`) × `mma_m16n8k16_f16(s[nn], a, qfrag, qfrag)`; затем correction: `sc = fmaf(ak, s, dot_k) * k_q_scale`, где `ak` — K-scale из `load_cptc_scales` (два BF16: `ks&0xFFFF`, `ks>>16` по `gid=lane>>2`), `dot_k` — скалярное произведение Q с block-mean (считается один раз на блок: `s_dot_k[row]`), `fix()` — mask/valid-keys.
4. Softmax online (`SealSoft<Ntn>`): `update_max` (warp-reduce max через `__shfl_xor_sync` 4..32, rescale accumulator `ex2_approx_ftz`), `exp_weights_scaled` → `pb[nn]` (P-фрагменты через `pack_f16x2` + `movmatrix_x1` — транспонирование в B-operand layout), `pj` — сумма весов для V-mean поправки.
5. V: `decode_cptc_slice<B_V>` → `raw[4]` → `movmatrix_x1` ×4 (транспонирование) → `mma_m16n8k16_f16(acc[dt], av, pb)` + поправка среднего: `acc = fmaf(pj, muv, acc)`, где `muv = mv * ((uv_word >> uv_nib_sh) & 0xF) - 8` (V-mean из aux, nibble-шэф по `gid&3`).

Итого: **scale/zero-point-эквивалент** = BF16 block-mean + INT4-nibble offsets (K и V) + FP16 block-scales (2 на блок: `ak0/ak1`, `av0/av1`); распаковка побитово через funnel-shift + LUT, всё в регистрах, без shared-memory LUT-реплик на consumer-GPU (64 KiB packed-пары codebook для M≤2, fallback 2 KiB LUT для M>2/prefill — см. sealkv.md; в коде: `fill_seal_lut` строит 1024×2 B LUT в SMEM по требованию).

### 3.3 Ядра

- `decode_seal.cu/.cuh` (554): decode-путь seal-форматов; K и V half-блоки стримятся отдельно (eliminate register spills на sm_86/89, `STACK:0 LOCAL:0`).
- `prefill_seal.cu` / `gqa_prefill_seal.cu`: chunk 0 — BF16 FlashAttention; continuation-чанки — cooperative decode 4 sealed-блоков на CTA-стадию по 8 warps.
- `seal_step` (attn.h `SealStep`): выполняется один раз в начале `Decoder::decode`, читает `*pos_dev` **на устройстве** (ноль host-sync), корректно захватывается в CUDA graphs.
- `seal_pack.cu`: упаковка/переупаковкаsealed-блоков (append path).
- `gqa_seal_win_copy_kernel` (в `gqa_decode.cu`): snapshot/restore ротированного BF16 tail-ring по всем 10 full-слоям внутри captured graphs — mechanism spec-rollback (doc 05).
- `kv_resident.cu/.h` + `src/models/common/kv_resident.cpp` (1144): resident-window режим (VRAM-окно N токенов + slab-планы в pinned RAM, см. doc 02 §2.3/§7).

## 4. KV-пул: страницы, radix-префиксы, чекпоинты

### 4.1 Структуры (`src/engine/kv_pool.h`)

`KvPoolConfig{page_tokens=16, min_prefix_align_tokens=16, max_slots, reserved_max_pages, mapped_pages, grow_step_pages=512, checkpoint_slots, branch_mode (BranchMode::any_page|checkpointed), isolation, kv_format}`.

- `PageSlot{state (engine::PageState), refcount, radix_node, checkpoint_slot, epoch, is_freed_pending}` — физическая страница пула.
- `RadixNode{parent, hash_next, child_count, self_pin_count, ckpt_pin_count, direct_ckpt_slot, tenant_ns, last_used_tick, is_alive, is_in_evict_queue, has_any_image, pages[], tokens[], page_chain_hashes[], page_has_image[], page_image_digests[], children: unordered_map<hash→node>}` — **radix-дерево по хэш-цепочкам страниц** для prefix caching.
- `CheckpointSlot{state (tier::BlockState), epoch, tenant_ns, last_used_tick, owner_radix_node, sealed_pages, is_intermediate, tail_pages[], tokens[], images[]}`; `is_live()` = staging|resident_l1, `is_restorable()` = resident_l1.
- `ActiveSlot{is_active, request_id, admit_order, tenant_ns, sealed_pages, prompt_end_ckpt_slot, pages[]}`.
- `EvictEntry{tick, node_id}` — min-куча LRU-eviction (`evict_heap_size()`).

### 4.2 Хэширование (`kv_hash.cpp`)

Собственная реализация SHA-256 (64 раунда, `rotr32`, `update_u32_le/u64_le`, padding по стандарту) — без OpenSSL. `kv_page_chain_hash(parent_hash, tenant_ns, has_image, image_digest[4], tokens)` → `array<uint64_t,4>`: цепочка «родительский хэш → tenant → image-digest → токены страницы». Image-участвует: `compute_image_rgb_digest(w,h,rgb,grid)`, `compute_page_image_digest(page_start,page_tokens,images,&has_image)` — страница помечается `has_image`, и match требует совпадения digest'ов (иначе false-hit на одинаковых токенах с разными картинками).

### 4.3 Операции пула

- `match_prefix(prompt, images, tenant_ns) → KvMatchResult{reused_tokens, checkpoint_slot, tier_store_id, page_ids, checkpoint_tail_pages, match_epoch}` — обход radix-дерева по page-chain-хэшам; учитывает `isolation` (tenant) и image-digests.
- `admit_slot(request_id, match, initial_extra_pages, tenant, preferred_slot, evict_policy)`; `try_reserve_step` (batch-резерв страниц под шаг декодирования/верификации); `reserve_slot_pages`, `trim_tail_pages` (spec-rollback: отрезать хвостовые страницы).
- `cow_page(slot, logical_page_idx)` — copy-on-write страницы при ветвлении (branch); `KvCowResult{old,new,is_copied,copies[]}`.
- `seal_pages(slot, all_tokens, images, force_tail)` — пометка страниц как sealed (запечатанных); `KvSealResult{newly_sealed, deduplicated}`.
- `attach_checkpoint/commit_checkpoint/discard_checkpoint` — чекпоинты префиксов (для `--checkpoint-slots`); `find_checkpoint_slot` — для sealed-форматов линейный перебор чекпоинтов с точным сравнением токенов+images, иначе обход radix-цепочки до `direct_ckpt_slot`.
- Eviction: `evict_cached_above(page_limit)`, `evict_unpinned_excluding(protected)`, `evict_one_checkpoint_leaf_locked`, `evict_one_seal_checkpoint_locked`, `preempt_slot` (вытеснение активного слота при нехватке), `needs_eviction_park` (нужен ли парк в tier перед выделением); LRU по `last_used_tick`/`EvictEntry.tick`.
- Elastic VMM: `grow_mapped(new_pages)`, `shrink_mapped`, `begin/commit/rollback_shrink_mapped`, `clamp_reserved_max_pages`, `highest_live_page_id` — страницы мапятся/размапляются через `kv_pool_vmm.cpp` (cuMemMap, granularity из device probe); `take_freed_pages()`, `ReclaimBatch{need_fence, pages}` + `begin_reclaim/finish_reclaim` + `set_managed_reclaim(cb)` — фоновый reclaim (связан с `kv_idle_reclaim_ms`).
- Статистика: `KvPoolStats{reserved/mapped/free/active/cached_unpinned_pages, active/max_slots, checkpoint_slots, radix_nodes, prefix_queries/hit_tokens/query_tokens, evictions, preemptions, active_pinned_checkpoint_pages}`.

### 4.4 Тиринг KV (`kv_pool_tier.cpp`, `tier::Store`)

- `attach_tier_entry(prefix_tokens, images, tenant, tier_store_id, level, generation)`: паркованный в tier снапшот привязывается к radix-узлу (`tier_index_.attach`, выравнивание по `min_prefix_align_tokens`, LRU-tick обновляется); `find_tier_entry_id` / `detach_tier_entry` / `clear_tier_entries`.
- `recent_unparked_branches(min_tokens, max_branches=8, min_page_id)`кандидаты веток для парковки — branch_mode=checkpointed → живые чекпоинты; иначе — листовые radix-узлы без детей; фильтр по tenant/images/tier-наличию; сортировка по `last_used_tick` desc.
- Eviction-в-tier: `needs_eviction_park` → `tier::Store::park` (host RAM или disk, doc 02 §4); restore при match: `capture_restore/owns_restore` (epoch-защита от гонки), `KvRestoreTarget{slot_id, request_id, admit_order, page_epoch, page_ids}`.
- `kv_mirror.{h,cpp}`: зеркало KV для multi-slot spec (версии страниц для отката); `kv_lifecycle.{h,cpp}`: жизненный цикл слот-страниц в loop-движке.

## 5. Взаимодействие с планировщиком (кратко, детали в doc 06)

- `KvPool` создаётся из `MemoryPlan` (`kv_reserved_pages`, `kv_initial_mapped_pages`, `kv_format`, pool_limits); рост — по `grow_step_pages=512` страниц через VMM; `reconcile_pages()` (doc 02 §2.3) ограничивает число страниц при старте.
- Seal-форматы требуют `fixed_bytes` (sink+ring) и несовместимы с `--kv-resident` (validate_options, doc 01 §4.1).
- `seal_step`/`gqa_seal_win_copy` захватываются в CUDA graphs — ноль host-синхронизаций на шаге декодирования.

## 6. Практика для RTX 5070 (12 GB)

- Qwen4-35B-A3B: SealKV только на 10 full-attention слоях (2 KV-heads × 256 dim); GDN-слои имеют фиксированный recurrent state (не растёт с контекстом) → `seal2` даёт ~4.8 KiB/токен (docs/sealkv.md: 2417.7 MiB @512K, 4939.4 MiB @1M для Inkling-2-Mini; для Qwen4 growth ещё меньше из-за 2 KV-head).
- Качество seal2 (замерено на Inkling-2-Mini, RTX 4090): 4K Mean KL 0.0046, Top-1 97.06%, 0 spec-violations, needle-ok — компромисс VRAM/качество; seal3/seal42 — серединка; k8v4/tq4 — «дороже но провереннее».
- На 12 GB: `--quant kv=seal2` + `--kv-host-budget auto` + `--kv-disk auto` позволяет 1M+ ctx при парковке хвостов; VMM elastic (`--kv-grow on` дефолт) мапит только активные страницы.