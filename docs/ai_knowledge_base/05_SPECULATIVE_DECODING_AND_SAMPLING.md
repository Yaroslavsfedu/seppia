# 05 — SPECULATIVE DECODING AND SAMPLING

> Проверено по коду на commit `b1394d60`: `include/seppia/draft.h`, `src/models/common/spec/*` (make/policy/verify/verify_cuda/suffix/suffix_drafter/mtp/mtp_pool/pending_commits/auto_budget/round/window), `src/models/common/dflash2.h`, `src/models/common/sampler.{h,cpp}`, `src/engine/loop.cpp`/`loop_decode.cpp` (2679/2274 строк), `src/text/grammar.cpp` (ThinkingGuardConstraint), `src/models/qwen4/spec.cpp`, `src/models/nemochonk/{spec,mtp}/*`.

---

## 1. Архитектура спекулятивного стека

### 1.1 Абстракция `draft::Drafter` (`include/seppia/draft.h`)

Виртуальный интерфейс драфтераа. Kind'ы: `none, dspark, dflash2, mtp, suffix, hybrid` (`k_kind_names`). Ключевые виртуалы:

- `kind()`, `display_name()`, `has_taps()` / `requested_tap_layers()` / `last_tap_layer()` — «taps» = скрытые состояния (hidden states) слоёв основной модели, которые neural-drafter использует как контекст.
- `max_tokens()` (число черновых токенов за раунд), `max_verify_nodes()` (по умолчанию `max_tokens()+1`), `fingerprint_hash()` (для tier-fingerprint кэша).
- `proposal_buffers() → Proposal{mode(distribution|greedy_only), tokens_dev, logits_dev, confidences_dev, count_dev, max_tokens, host_count, sparse_ids/probs (sparser-представление), tree_spec_dev, tree_spec_evict_dev, tree_meta_dev}` — всё **на устройстве**; `host_count=-1` означает «не синхронизироваться с host».
- Основной цикл: `propose(anchor_token, token_pos, temperature, seed, stream)` → `Proposal`; `advance(verified_tokens..., first_verified_pos, ...)` — продолжение после верификации; `finish_round(accepted...)`; `reset(stream)`.
- **Device-overlap путь**: `supports_device_overlap()`, `advance_device(round_start_pos, stream)`, `finish_overlapped(tokens, committed_rows, stream)`, `bind_round(RoundBinding, stream)` — драфтера может продолжать черзать пока верификатор работает.
- **Batch slots**: `slot_caps() → SlotCaps{max_neural_slots, max_suffix_slots, neural_slot_bytes}`, `init_slots`, `warm_slots(slot_counts, verify_row_cap, stream, vram_floor)`, `reset_slot`, `retain_slot_prefix(slot, prefix_tokens)`, `observe_slot/observe_slots(ObserveSlot{slot_id, start_pos, offset_rows, accepted_tokens, has_tree_path, tree_path[64]})`, `propose_slots_begin/end`, `consume_pending_device_draft`, `propose_slots(source, slots, out_tokens, out_confs, out_counts, stride, stream)`, `extend_slot_suffix(slot, neural_draft, out_extra, out_confs)` (suffix-надстройка поверх neural draft).
- `BatchProposeHandle{slot_count, max_draft_tokens, pending, has_slot_trees, tree_nodes, draft_tokens_dev, slot_trees_dev, draft_stride_tokens, request_to_batch_idx[64], draft_counts[64], has_slot_draft_counts}` — асинхронный батч-propose.
- **Tree mode**: `TreeMode{auto_pick, off, fixed}`, `TreeConfig{enabled, target_nodes, evict_nodes, temp=1.25, depth_decay=0.95, max_width=4}`, `supports_tree_mode()`, `set_tree_config()`, `native_tree_proposal_dev()`, `native_tree_enabled_at(pos)`, `TreeDraftMeta{probe_count, probe_nodes[4], probe_exp_tokens[4], exp_spine, deep_prob, spine_len, spine_tokens[64]}`; `k_max_tree_nodes=64`, `k_max_tree_probes=4`.
- **Checkpointing**: `save_checkpoint/restore_checkpoint/checkpoint_read_spans/checkpoint_write_spans` (DeviceSpan'ы для tier-парковкиdrafter-состояния), `context_tokens()`, `can_adopt_checkpoint/adopt_checkpoint` — Drafter-состояние паркуется в host RAM/NVMe вместе с KV (см. doc 02/04).
- `can_sleep_to_ram/sleep_to_ram/wake_from_ram`, `clear_caches`, `workspace_bytes`.
- Фабрика: `draft::make(kind, settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens, stream)` (`spec/make.cpp`).

`draft::Settings` (из CLI): `min_confidence=0.8`, `weights_path`, `shortlist_path`, `suffix_corpus_path`, `max_tokens=7`, `max_verify_nodes`, `tree_mode/tree_nodes`, `initial_mtp_depth`, `weight_format` (int4/int8/bf16), `host_codebooks`, `has_dflash2_suffix`, `max_active_experts`, `expert_profile_path`, `vram_reserve_bytes`, `placement (draft::Placement{format, codebook_format, host_codebooks, compact_tier, full_ring_cap, device_bytes, load_peak_bytes, pinned_host_bytes, neural_slot_bytes, max_neural_slots, source_id})`, `vocab_override`.

`SharedWeights{embed, embed_norm_dev, unembed, valid_vocab_size, image_placeholder_token_id, embed_on_host, q8_workspace_dev/bytes}` — drafter переиспользует embedding/unembed основной модели.

### 1.2 Kind'ы и где живут

| Kind | Реализация | Суть |
|---|---|---|
| `dspark` | `src/models/inkling2/dspark/`, `src/models/deepseek/dspark/` | neural drafter с draft-ядрами (`kernels/draft/{attention,block,fold,markov,ops_dyn,rng}.cu`), shortlist.bin |
| `dflash2` | `src/models/common/dflash2*` + `dflash2.h` | «flash»-drafter: tap'ы скрытых состояний + собственная голова; `GraphStepIo` для CUDA-graph |
| `mtp` | `src/models/{qwen4,qwen35,nemochonk}/mtp/`, `spec/mtp.{h,cpp}`, `spec/mtp_pool.{h,cpp}` | Multi-Token-Prediction головы, встроенные в чекпоинт (`config.has_mtp`, `num_nextn_predict_layers`); slot-пул на `mtp_pool.cpp` (777 строк) |
| `suffix` | `spec/suffix.{h,cpp}`, `spec/suffix_drafter.{h,cpp}` | Staged speculative decoding по suffix-автомату из корпуса (`suffix-build`); `suffix.h` (379), `suffix.cpp` (827) |
| `hybrid` | `spec/suffix_hybrid.h` (541) | suffix + neural (dflash2/dspark/mtp) одновременно; selection по `expected_accept_sum` |

### 1.3 Policy / auto-budget / rounds

- `spec/policy.{h,cpp}` (452/1123): `draft::solve_policy` / `plan_auto_spec` — решает, какой drafter доступен (наличие MTP-весов, shared embeddings, DFlash2-чекпоинта), какой формат весов, `max_verify_nodes`, `initial_mtp_depth`. Вызывается из `engine/options.cpp plan_auto_spec()` (doc 01 §4.3).
- `spec/auto_budget.{h,cpp}`: авто-бюджет черновых токенов под VRAM-давление (utilization-aware): уменьшает `max_tokens`/tree при нехватке памяти.
- `spec/round.h` (279): `RoundBinding`-хелперы, `to_sampling_params(Sampling) → kernels::head::SamplingParams{temperature, top_k, top_p, softcap=0, min_p}`, `is_stop_token`, `validate_sampled_token(s)` (bounds-check → `invalid_logits`), `clip_constrained_draft(constraint, draft_tokens)` — обрезка черновых токенов под активную грамматическую констраинт с rollback-guard'ом.
- `spec/window.h` (330): окно accept-статистики для адаптивных решений.
- `spec/pending_commits.{h,cpp}` + `pending_commits_host.cpp`: отложенные коммиты верифицированных токенов в KV/state (batching commit'ов, чтобы не синхронизроваться каждый токен).

## 2. Верификация (`spec/verify.{h,cpp}`, `verify_cuda.cpp`)

- `VerifyStepRequest{pos, m (число верифицируемых строк), exec_rows, generated_tokens, is_tree, is_mega, is_wide, is_cascade, is_forced, is_device_handoff, is_device_overlap, record_taps, allow_bg_ctx_proj, snap_mega_rollback, constrain_round, ...}` — один шаг верификации батчем.
- `VerifyCaps` (bitmask возможностей: tree, mega, wide, cascade, device-overlap, graph...), `k_min_wide_draft_tokens=15`, `k_max_spec_step_rows=128`.
- `StateCommit{round_pos, verified_rows, raw_accepted_rows, keep_rows, keep_emitted, is_tree, is_mega, is_wide, is_cascade, is_terminal, record_taps, truncated, used_device_overlap}` — итог раунда: сколько строк принято/отброшено.
- `TreeMetaEma::harvest(TreeDraftMeta)` — EMA-статистика по tree-черновикам (probe nodes, exp_spine, deep_prob) для адаптации.
- Поток (loop_decode.cpp): `hook.before_round(pos_tokens, max_verify_tokens)` → drafter propose → verify батчем (rows = min(max_verify_tokens, limit-pos)) → accept/reject → `finish_round`. `expected_accept_sum(probs, count)` — ожидаемое число принятых токенов по confidence драфтераа; используется для выбора между suffix- и neural-ветками (см. §3.3) и для решения «стоит ли верифицировать».
- **Откат при reject**: KV-страницы отрезаются `trim_tail_pages` (doc 04 §4.3), GDN/MTP state — через `slots_commit`/`pending_commits` (commit только принятых строк; `snap_mega_rollback` — snapshot для mega-режима); drafter state — `restore_checkpoint`/`rollback` через checkpoint spans. Для SealKV tail-ring — `gqa_seal_win_copy_kernel` snapshot/restore внутри graph (doc 04 §3.3).

## 3. Drafter-реализации

### 3.1 DFlash2 (`src/models/common/dflash2.h`, 453 строки)

- Tap-механизм: Drafter получает `taps_bf16` (скрытые состоянияBF16) основных слоёв; `GraphStepIo{taps_bf16_dev, anchor_token_dev, accepted_count_dev, commit_start_pos_dev, next_pos_dev, tree_commit_dev, max_rows, active_slots, tree_mode, use_preprojected_ctx, skip_draft}` — весь шаг drafter описан device-указателями → захватывается в CUDA graph (`emit_graph_draft_step`).
- `RoundBinding{taps_bf16[4], widths[4], num_widths, width_dev, accepted_dev, next_greedy_dev, next_sampled_dev}` — привязка раунда к буферам (до 4 ширины).
- Placement: `draft::Placement` из планировщика (`format`, `codebook_format`, `host_codebooks`, `compact_tier`, `full_ring_cap`, `device_bytes`, `load_peak_bytes`, `pinned_host_bytes`, `neural_slot_bytes`, `max_neural_slots`); codebooks могут жить в pinned host RAM (`host_codebooks`).
- Кванты weights drafter: int4/int8/bf16 (`--quant drafter=`); `vocab_override` для урезанного словаря.

### 3.2 MTP (`spec/mtp.{h,cpp}`, `mtp_pool.{h,cpp}`, `mtp_ops.h`)

- MTP-головы встроены в чекпоинт модели (Qwen4/Qwen3.5/Nemochonk): `mtp/forward.cpp`, `mtp/load.cpp` в каждой семье.
- `mtp_pool` — пул MTP-слотов (per-slot state: pos, accepted, taps), `initial_mtp_depth` из auto-spec; каскад: несколько MTP-голов подряд (depth) → черновик до `max_tokens`.
- `mtp_ops.h` — операции над MTP-state (commit/rollback/clone).

### 3.3 Suffix + hybrid (`spec/suffix*.{h,cpp}`, `suffix_hybrid.h`)

- Suffix-автомат строится из корпуса (`seppia suffix-build`, doc 01): `suffix_corpus_path` → mmap-корпус n-грамм/суффиксов; `suffix_drafter.cpp` (218) — drafter-обвязка; `suffix.cpp` (827) — поиск продолжений по суффикс-дереву истории.
- `set_suffix_hint(match_len, tokens)` — подсказка độngному matcher'у.
- **Hybrid**: `propose_slots(Source::suffix, ...)` и neural-source чернут раздельно; loop_decode.cpp выбирает ветку по `expected_accept_sum(suffix_conf, suffix_count)` vs neural — более вероятный источник черновика (строки ~783, ~860). `extend_slot_suffix(slot, neural_draft, out_extra, out_confs)` — доклейка suffix-хвоста к neural-черновику.
- `batch_draft_policy_.is_batch_spec_paused()`, `batch_tree_nodes(n, eff_verify_cap, drafter_max_tokens, ...)` — адаптация к батч-давлению.

### 3.4 Tree-спекуляция

`TreeConfig{temp=1.25, depth_decay=0.95, max_width=4}`; `TreeSpec` (kernels/common/tree_spec.h) описывает дерево кандидатов на устройстве; `tree_spec_dev/tree_spec_evict_dev`; verify-батч прогоняет все nodes дерева одной строкой (`max_verify_nodes ≤ 128`); `ObserveSlot.tree_path[64]` — какой путь дерева реально принят; `SlotTreeCommit` (sampler) — коммит tree-пути. `kernels/qwen4/kernels/ple_tree.h`, `dflash2/kernels/select_{tree,walk}.cu` — ядра выбора tree-ветвей.

## 4. Сэмплинг (`src/models/common/sampler.{h,cpp}`, 220/946)

- `Sampler` держит device-структуры: `SlotInput`, `SlotSampling` (temperature/top_k/top_p/min_p/softcap/seed/rng_counter/gumbel_coupling — см. `ProposeSlot`), `dev_draft_token_ids_`, `dev_sampled_tokens_`, `dev_slot_accepted_tokens_`, `SlotError`, `SlotTreeCommit`, `dev_bitmasks_` (грамматические битмаски на vocab), `dev_penalty_counts_/tokens_` (presence/frequency/repeat penalties: `SlotPenalty{active, has_penalties, repeat_last_n, num_biases, PenaltyParams, ring[], ring_head}` — ring-buffer истории токенов для repeat_penalty), bias ids/vals, logprobs (pinned).
- `SamplerGraphKey{head_path (HeadPath::dense_logits|...), pruned_top_k, has_bitmask, has_modifiers, has_logprobs, has_gumbel}` — ключ CUDA-graph'а сэмплинга (отдельные графы на комбинации фич).
- Пайплайн: `stage_request(BatchRequest)` (H2D slot inputs, события `stage_h2d_ev_`/`bias_h2d_ev_`, overlap со staged copy) → head-ядро (`kernels/head/topk_lm_head.cu`, pruned_unembed) → `emit_apply_and_sample(logits_dev, stride, req, stream, has_modifiers, slot_trees_dev)` (применение penalties+bitmask+softcap и сэмплинг на GPU) либо `emit_sample_argmax` / `emit_sample_topk` → `download_and_commit(req, stream, logits_dev, stride) → BatchResult` (D2H принятых токенов; logits опционально для logprobs).
- `sample_single_logits(slot, logits_dev, ..., bitmask_host, stride, stream)` — solo-путь (один слот, host bitmask).
- `fill_constrained_bitmasks(constraint, draft_tokens, host_dst, words, stride)` + `apply_single_bitmask/apply_batch_bitmask` — грамматические маски (XGrammar) применяются к логитам до сэмплинга; `BitmaskBuf{host_words, dev_words, words, stride_words}`.
- Penalties: `set_slot_modifiers(slot, Sampling, history_ids, stream)`; `slot_uses_modifiers`; dirty-slot tracking (`dev_modifiers_dirty_slots_`).
- Logprobs: `host_logprobs_`, `logprob_row_pinned_` (pinned D2H строк), `TokenLogprob{token, logprob, top[]}`.
- Gumbel coupling (`has_gumbel_coupling` в ProposeSlot) — связанный шум для spec-сэмплинга (чтобы drafter и verifier сэмплировали из одного распределения).

## 5. Thinking guard (`--thinking-loop-guard`, `--thinking-answer-reserve`)

Реализация — **на уровне грамматической констраинты**, не генерационного цикла:

- `src/text/limits.h`: `k_min_thinking_loop_ngram_tokens=8`, `k_max=128`, `k_default=32`, `k_thinking_loop_window_tokens=2048`.
- `GrammarCache::wrap_thinking_guard(ThinkingGuardOptions{budget_tokens, loop_ngram_tokens, close_note, loop_note, ...}, prefill_ids, inner)` (grammar.cpp:2626+): оборачивает существующую констраинту в `ThinkingGuardConstraint : TokenConstraint` (grammar.cpp:2063-2159).
- `ThinkingGuardConstraint` ведёт `ThinkState think_` (state-machine: open thinking → budget/loop → forcing close → post-close ban) + `tokenizer_` + `inner_`:
  - `fill_bitmask`: при `is_forcing_close()` — битмаска разрешает ровно один токен `next_forced_token()` (принудительное закрытие thinking, вставка `close_note`/`loop_note` перед `</think>`); при `is_post_close_ban()` — запрещает `banned_token()` (повторный open); иначе проксирует `inner_`.
  - `try_accept/accept`: `think_.can_accept(token)` + `inner_->try_accept` + `think_.advance(token, tokenizer, inner_mark)`; `checkpoint/rollback_to/commit` — проксируются (spec-rollback безопасен); `commit()` при `is_loop_cut()` пишет `perf::state().note("thinking_loop_cut", ...)` — детект зацикливания.
  - Loop-guard: скользящее окно `k_thinking_loop_window_tokens=2048` токенов; при повторении n-gram'а длины `loop_ngram_tokens` (по умолчанию 32 при `on`) внутри окна — `is_loop_cut()` → forced close с `loop_note`.
- `--thinking-answer-reserve N` (дефолт 512): `effective_thinking_budget(max_new_tokens, thinking_budget_tokens, answer_reserve, has_tools, thinking_max_tokens)` (serve/chat.cpp:1111-1113) — бюджет thinking = max_new_tokens − reserve; когда бюджет исчерпан, guard переходит в `is_forcing_close()` и вынуждает модель закончить reasoning. Это **чистно на стороне bitmask'а**: никаких дополнительных CPU-GPU синхронизаций — сэмплинг просто получает ещё один обязательный токен в маске.
- Синхронизации: bitmask'и обновляются на host (`fill_bitmask` пишет `BitmaskBuf.host_words`) и копируются H2D через sampler staging (`stage_h2d_ev_`); forced-close токен known-on-device → граф сэмплинга не пересобирается.Дополнительных D2H-синхронизаций guard не вводит (решения принимаются из уже принятых токенов в `think_.advance`).

## 6. Где всё склеивается (`src/engine/loop.cpp`, `loop_decode.cpp`)

- `Loop` (loop.cpp, 2679) — оркестратор: prefill → decode-раунды; `loop_decode.cpp` — decode-путь: `make_propose_slot(ActiveReq, max_allowed_drafts)` (строит `ProposeSlot` из sampling+pos+seed), `drafter_->propose_slots(...)`, verify-батч, `consume_pending_device_draft`, `retain_slot_prefix`/`reset_slot`/`observe_slot` для slot-жизненного цикла драфтераа, `reset_slot_and_drafter(0)`.
- Multi-slot spec: `cfg_.use_multi_slot_spec`, `batch_spec_.supports_batch_trees`, `drafter_->supports_tree_mode()`; `max_slot_draft_tokens(ar, n, eff_verify_cap, drafter_max_tokens)` — клип по `min(drafter_max_tokens, remaining_gen_tokens-1, limit-pos, max_verify_rows-active_decode_count)`.
- Статистика: `spec_stats.accepted_tokens`, `drafter_synced`, `neural_synced_pos` — для `[seppia:perf]`-телеметрии (`accept=...` в строке perf-вывода, AGENTS.md).
- Qwen4-spec: `src/models/qwen4/spec.cpp` (1108) — интеграция MTP/DFlash2 с GDN-слоями (tap-сборы, slot-commit); Nemochonk: `src/models/nemochonk/spec.cpp`, `mtp/forward.cpp`.

## 7. Замечания для RTX 5070

- На 12 GB drafter-веса конкурируют с KV: `draft::Placement.pinned_host_bytes` позволяет держать codebooks/taps в pinned RAM (`host_codebooks=true`), а `compact_tier`/`full_ring_cap` — урезать ring; auto-budget (`spec/auto_budget.cpp`) сам урезает `max_tokens` при VRAM-давлении.
- `--drafter auto` на Qwen4 подберёт MTP (если есть в чекпоинте) или DFlash2 (если найден `<MODEL>/dflash2`); hybrid включает suffix-ветку при наличии `--suffix-corpus`.
- Tree-mode (`tree_nodes`, `max_width=4`) увеличивает verify-rows до 128 — следить за `k_max_spec_step_rows` и `PoolConfig.max_spec_verify_rows` (doc 02 §3.3).