# 06 — SERVER, SCHEDULER AND BATCHING

> Проверено по коду на commit `b1394d60`: `src/serve/*` (reactor/http/router/chat/openai/anthropic/responses/protocol/admin/metrics/telemetry), `src/engine/scheduler.{h,cpp}` (641 строк), `src/engine/live.cpp` (`LiveEngine`), `src/engine/loop.{h,cpp}` (2679 строк, continuous batching), `src/serve/routes.h`, `include/seppia/engine.h`. Слои: `serve/ → engine/ → models/` (DAG из AGENTS.md, ацикличный).

---

## 1. Поток запроса (сквозной)

```
TCP → reactor (shards) → http.cpp парсинг → routes.h маршрутизация+auth
    → chat.cpp submit() → TaskPool (parse/template) → Scheduler::submit(Job)
    → worker-поток Scheduler → Loop::generate() [ставит Request в waiting_]
    → serving-поток Loop: admit → prefill-chunks → batched decode (CUDA graph)
    → on_tokens колбэк → Job::push_bounded → JobBatch
    → chat.cpp pump() (SSE-фреймы ≤16 токенов за pump) → AsyncResponseHandle → TCP
```

Ключевой инвариант: **один serving-поток** внутри `Loop` держит весь GPU-конвейер; все HTTP-воркеры только кладут `Request` в очередь и блокируются на `done_cv`. Параллелизм запросов = multiplexing слотов в одном decode-потоке (continuous batching), а не поток-на-запрос.

## 2. HTTP-слой (`src/serve/reactor.{h,cpp}`, `http.cpp`, 900/1728 строк)

- Собственный HTTP/1.1-сервер (без внешних зависимостей): `AsyncServerOptions{max_connections=1024, max_header_bytes=64KiB, max_body_bytes=32MiB, read_timeout_ms=30000, write_stall_timeout_ms=30000, keep_alive_timeout_ms=15000, heartbeat_interval_ms=5000, write_ring_bytes=12288, parse_threads=0(=авто), reactor_shards=1}`.
- `reactor_shards` — шардинг по epoll-циклам; `parse_threads` — пул `TaskPool` (pipeline.h:65-102, bounded `max_pending`, `cancel_queued(id)`) для парсинга JSON/шаблонов вне I/O-потока.
- `WriteBuf` (pipeline.h:44-63): кольцевой буфер с `head/compact()/append_chunked()/clear_and_trim()` — backpressure: при stalled-клиенте `write_stall_timeout_ms` рвёт соединение.
- Роутинг: `routes.h` — таблица `RouteId` с `PathMatch::{exact, model_card_id, admin_request_cancel, ...}`, `MethodMask` (GET/HEAD/POST/PATCH/OPTIONS), режимами доступа (`k_public_only`, `k_admin_mode_b`, `k_mode_a_and_admin`) и `AuthMode` (none/api_key/admin_key). Маршруты: `/livez /ready /readyz /health /openapi.json / /index.html /hud /admin`, `/v1/models[/{id}]`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages[+/count_tokens]`, `/v1/stats[+/history]`, `/v1/logs`, `/metrics`, `/admin/{events,requests,requests/{id}/cancel,drain,resume,cache/flush,cache/park,models/load,models/unload,models/sleep,...}`.
- Auth: `auth.h` (193) — API-key/admin-key; i18n ошибок (`i18n.{h,cpp}`); trace/span id (`trace.cpp`).

## 3. Протоколы и SSE (`src/serve/protocol.{h,cpp}`, openai/anthropic/responses)

- `SseWriter` — фасад над `std::variant<OpenAiSse, LegacySse, AnthropicSse, ResponsesSse>`: четыре формата стриминга за одним интерфейсом (`write_delta/write_logprobs/finish`). `sse_frame(payload)` = `data: {...}\n\n`; финал OpenAI-потока — `data: [DONE]` через `finish(finish_reason)`.
- `openai.cpp` (1283): парсинг chat-completions (включая multimodal `image_url` data:/https:), `parse_stream_options` (`stream`, `stream_options.include_usage` только при stream=true), usage-блоки.
- `anthropic.cpp` (587) — `/v1/messages` (Anthropic-событийная SSE-схема), `responses.cpp` (624) — OpenAI Responses API; `completions.cpp` (240) — legacy `/v1/completions`; `openai.cpp`+`openapi.cpp` (752) — генерация OpenAPI-спеки.
- **ZDR (zero-data-retention)** (`pipeline.h:106-131`): `Zdr{enabled, salt[2]}` — при активном ZDR: `should_cache_prompt()=false` (prefill не кэшируется в KV-пул), `allows_remote_fetch()/allows_telemetry_payload()=false`, `suppress_grammar_if_zdr` (грамматики не персистятся), ошибки редактируются (`redact_error`). `derive_tenant(cache_ns_header, api_key, isolation)` → `tier::TenantKey` — изоляция KV-кэша по тенанту (siphash24, `compute_prefix_hash_hex`).

## 4. Chat-конвейер (`src/serve/chat.{h,cpp}`, 1820 строк)

- `submit(HttpRequest, AsyncResponseHandle, ApiProtocol, ...)`: валидация → `TaskPool`-задача: рендер чат-шаблона (`text::ChatFormat`/chat template из `ModelHandle::fmt`), построение `Prompt{ids, images, checkpoint_splits, tenant_ns, cache_parkable, cache_prompt}`, resolution grammar (`text::GrammarCache`, включая `wrap_thinking_guard`, doc 05 §5) → `Scheduler::submit(Job)`.
- Ответ: класс потомка с `pump(std::string& out) -> PumpStatus{more, eof_clean, abort_close}`: под `lock` забирает `Job::try_take()`/`take(timeout)`, режет на **≤ `k_max_sse_tokens_per_pump = 16` токенов на pump-итерацию** (chat.cpp:26) — защита от голодания других соединений при лаг-клиенте; `finish_sse_locked()` дописывает финальный чанк + `[DONE]`; при `abort_close` (обрыв TCP) — отмена Job (`CancelReason::client_disconnect`).
- `History`/`StatsHistory` (history.cpp, 667): кольцевая история запросов для `/v1/stats/history` (дефолт capacity из `stats_history_capacity`, интервал `stats_history_interval_ms=1000`).
- Медиа: `media.{h,cpp}` — загрузка image-URL в `ImageCache` (лимиты конфига), digest'ы для KV image-aware match (doc 04 §4.2).

## 5. Scheduler (`src/engine/scheduler.{h,cpp}`)

Тонкий пул воркеров **поверх** `Engine::generate` (весь batching — внутри Loop, см. §6):

- `JobSpec{prompt_ids, images, checkpoint_splits[4], tenant_ns, cache_parkable, max_new_tokens, sampling, request_id, prefix_hash_hex, trace_id/span_id, model_id, cache_prompt}` → `Job` с `id="chatcmpl-"+random_hex32()` (32 hex, mt19937_64).
- `Scheduler(Engine&, stop_ids, max_queue)`: `max_slots_ = clamp(engine.max_batch_slots(), 1, 64)` — **столько же воркер-потоков** (`workers_`); `waiting_` (deque, FIFO) + `active_`. `submit()` отбивает, если `in_flight >= max_slots_ + max_queue_` (backpressure → `RouterError::queue_full` у роутера).
- `worker_loop()`: ждёт `cv_`, берёт голову `waiting_`, `run_job()`:
  - `on_tokens`-колбэк: буферизует токены; стоп-условия — `stop_set_.contains(tok)`, `emitted >= max_new_tokens`, `is_cancelled()`; logprobs матчатся по `token_id` из `pending_lp`; **каждые ≥200 мс** — `log::progress("decode", ...)`; `constraint->commit()` на каждый выданный батч (грамматика, doc 05); `push_bounded` — если клиент не читает и буфер переполнен (`k_max_buffered_tokens=512`), генерация **останавливается** (отмена slow-consumer).
  - `engine_.generate(prompt, max_new_tokens, sampling, stop_list_, on_tokens, cancel_token, on_prefill, on_token_logprobs, on_prefill_progress)` → `GenerateStats` → `job.record_stats` + лог `request id=... reuse=... reused=... prefilled=... generated=... prefill_s=... decode_s=...`.
- Отмена: `cancel()` — атомарный CAS `cancel_reason_` (idempotent); `withdraw` (из очереди — удалить+finish); `cancel_by_id` (active или waiting, по `id` или `request_id`); `close()` — drain очереди с `fail("server shutting down", 500)` + cancel всех active.
- `Job`-стриминг клиенту: `take(timeout)` (condvar) / `try_take()`; `set_wake_callback` — колбэк на каждое событие (используется reactor'ом для пробуждения записи); `completion_sentinel` — shared_ptr-замок «клиент ещё держит ответ» для graceful shutdown.
- `JobSnapshot` — снимок для `/admin/requests`: `phase ∈ {queued, prefill, decode}`, `queue_wait_s`, `tok_s = (generated-1)/(now-first_token)`, `elapsed_s`, `cancel_requested`.

## 6. Engine: `LiveEngine` и continuous batching в `Loop`

### 6.1 `LiveEngine` (`src/engine/live.cpp`, 1552+ строк)

- Реализует `seppia::Engine` (`include/seppia/engine.h:505`): `generate(...)`, `max_batch_slots() = runtime_->batch_spec().max_slots`, `set_max_batch_limit(n) → loop_->set_max_active_slots(n)`, `sleep_to_ram/wake_from_ram/is_parked` (tiering, doc 02), `flush_kv_to_disk`, `live_stats()`, `memory_map()`.
- `generate()` прокидывает всё в `loop_->generate(...)`; статистика под `stats_mu_`; warm-графия solo/batch (`warm_batch_graphs(slot_buckets, verify_buckets, vram_floor)`) — раздельные CUDA-графы на размер батча и verify-строки (см. `verify_caps.solo_rows vs batch_rows`, live.cpp:1402).
- `open_engine(options)` (live.cpp:1552) — фабрика из CLI (`src/cli/serve.cpp`).

### 6.2 `Loop` (`src/engine/loop.{h,cpp}`) — ядро batching

- **Потоки**: `worker_` (роль `serving` — единственный, кто трогает GPU) + опционально `bg_park_worker_` (роль `parking` — фоновая парковка KV-страниц в tier, `sync_bg_park`), + `grammar_worker_`. Конструктор стартует их через `std::promise`-handshake; при старте serving-воркер перезапрашивает `batch_spec` и `clamp_reserved_max_pages`.
- **Приём**: `Loop::generate()` (loop.cpp:169) валидирует план (`plan::max_prompt_tokens`, `plan::validate`), строит `Request` (seed через `models::resolve_seed`, image-digest'ы, billing-флаги), пушит в `waiting_` под `mu_`, `cv_.notify_one()`, и **блокируется на `req->done_cv`** до `done`. Все вызовы из воркеров Scheduler — так N конкурентных HTTP-запросов = N потоков, спящих на своём cv.
- **Admission control**: `try_admit_waiting()/admit_one(req)` — при каждом пробуждении worker пытается засадить заявки из `waiting_` в свободные слоты; `compute_admit_headroom(req)` считает запас VRAM/KV-страниц; `try_admit_idle_warm` — «тёплые» idle-слоты; при нехватке — `preempt_slot` (вытеснение KV пула, doc 04 §4.3) или `force_release_orphan_slots_and_evict_l1()`.
- **Слоты**: `ActiveReq` в `std::array<..., models::k_max_active_slots>` (`src/models/common/batch.h`): `slot_ids[64], anchor_tokens[], seq_tokens[], suffix_slot_ids[], suffix_anchor_tokens[], suffix_seq_tokens[], suffix_counts[], suffix_strong[]` — per-slot состояние spec-драфтера (doc 05 §1.1 batch-slots); `max_active_slots_` ← `kv_pool_.config().max_slots` ← `Options.max_batch_slots` (CLI `--max-batch-slots` / env `SEPPIA_MAX_BATCH`, дефолт плана = 64, options.cpp:1148-1150; валидация ≤64).
- **Prefill**: чанками `prefill_chunk_tokens` (дефолт 2048, plan.h:65): `step_prefill(ar)` — solo; `step_prefill_batch(leader_idx, decode_count)` — **prefill нового запроса батчится вместе с decode-шагами активных слотов** (prefill-чанк подмешивается в тот же forward, что и decode-строки); `plan_prefill_split` + `SplitPlan` + `finish_prefill_slot` — 4-way split (checkpoint_splits из prompt: чекпоинты префикса, doc 04 §4.3).
- **Decode**: `step_batched_decode()` — один forward на все активные decode-слоты; spec-путь `step_solo_spec(ar)` для solo-режима; `collect_batch_proposals/reap_pending_batch_draft/commit_batch_results` — батч-спекуляция (draft по всем slot'ам, затем верификация батчем; `batch_tree_nodes` — tree-режим на слот, doc 05 §3.4); `make_propose_slot` строит `ProposeSlot`.
- **KV-жизнь**: `make_admit_scope(slot)` (`KvState::AdmitScope`) — резерв страниц при admit; prefill пишет KV, decode добавляет; при finish — `seal_pages`/чекпоинты; preemption — `trim_tail_pages`.
- **Здоровье**: `fatal_device_error_` (после CUDA-ошибки Loop отравлен: новые generate бросают `DeviceError`), `max_zero_progress_streak()` (детект stall), `LoopStats{active_slots, max_slots, used_ctx_tokens, preemptions, moe_cache_live/max_slots, ...}`.
- **Эластичный кэш**: `refresh_elastic_cache_gauges()` — VMM-маппинг страниц под текущий batch (doc 04 §4.3, `kv_pool_vmm.cpp`).

### 6.3 Где синхронизации host↔device

- Hot path **без** `cudaStreamSynchronize`: decode-шаг целиком в CUDA-graph (`decode_graph=ON` в `[seppia:perf]`); D2H happens только в `Sampler::download_and_commit` (`src/models/common/sampler.cpp`: `cuda::sync_download(stream)` на строках принятых токенов — один раз на round, не на токен) и при prefill-логитах.
- Все raw-синхронизации обёрнуты в `src/cuda/check.h`: `cuda::sync_setup` (init), `cuda::sync_download` (стрим-token'ов), `drain_teardown` (shutdown); perf_lint запрещает `cudaDeviceSynchronize` и sync в hot-пути (AGENTS.md §perf-lint).
- Callback'и `on_tokens`/`on_prefill` вызываются из serving-потока Loop **после** download-sync — то есть пользовательский код никогда не блокирует GPU-стрим.

## 7. `ModelRouter` (`src/serve/router.{h,cpp}`, 336/1878 строк)

Мультимодельный каталог (`--model-dir` / serve-конфиг; в single-model режиме — один `ModelSpec`):

- `ModelSlot{state: ModelPhase(unloaded→loading→ready→draining→parked), handle(shared_ptr<ModelHandle>), parked_bytes, ...}`; `ModelHandle{engine(unique_ptr<Engine>), fmt(ChatFormat), grammar(GrammarCache), scheduler(shared_ptr<Scheduler>), model_hash/edit_hash}`.
- `RouterOptions{max_loaded_models=1, max_queue_per_model=64, queue_timeout_s=60, ram_park_budget_bytes, ram_floor_bytes=8GiB, park_monitor_interval_ms=2000, mem_avail_fn}`.
- `acquire(id, cancel)` → `ModelAcquire{ModelPin/SlotPin, status}`: RAII-пин слота (pin держит модель загруженной на время запроса; `SlotPin` несёт ещё и `shared_ptr<Scheduler>`). LRU (`lru_clock_`), `cards_busy_locked` (исключает занятые GPU), `plan_victims_locked` + `evict_or_park_victim`: при `max_loaded_models` вытесняет LRU-жертву — сначала **park** (`engine->sleep_to_ram(ram_floor)` — веса уходят в RAM, `commit_parked_slot` считает `parked_total_bytes_`), при нехватке RAM — полный `unload`.
- `watchdog_loop()` — фоновый тред: `park_monitor_interval_ms` раз в тикает, паркует/размораживает по бюджету RAM; `try_reserve_ram_park_locked(vram, avail)` — резервирование RAM под парковку.
- Админ-операции: `load/unload/sleep/wake/clear_caches(TierMask)/force_park_caches/reload_with_loras/mutate_loras/configured_loras/cancel_request/cancel_all_requests/in_flight_requests/set_max_queue/set_max_batch_limit`; `start_drain()/close()` — graceful shutdown (drain → дождаться активных Job → unload).
- `adopt_loaded(id, engine, fmt)` — регистрация уже загруженного engine (single-model CLI-путь `src/cli/serve.cpp`).
- Lock-order fence (pipeline.h:36): `stop_mu → drain_mu → router_mu_ → slot_mu → loop_mu_ → kv_pool_mu_ → tier_mu_` — единый порядок захвата мьютексов (TSan-гейт в CI).

## 8. Метрики и телеметрия

- `metrics.{h,cpp}` (900): Prometheus-текст на `/metrics` (режим admin): counters галперации, queue, VRAM/RSS, KV hit/miss, spec accept, tier-stats.
- `telemetry.{h,cpp}` (308): OTLP-совместимый экспорт (span'ы trace_id/span_id из Job); при ZDR — payload'ы запрещены (`Zdr::allows_telemetry_payload`).
- `LiveStats` (engine.h:408): `batch_size_current/max`, prefill/decode tok/s (live-гейджи Loop: `live_prefill_tok_s_bits_` bit_cast atomic), parking, KV-страницы.
- `[seppia:perf]`-строка в stderr на каждый запрос (формат в AGENTS.md): `decode_graph=ON(replays=N) spec_graph=... reuse=... accept=x/rnd prefill/decode/ttft/total s vram=...` — red-флаги: `decode_graph=OFF`, `reuse=none` на мульти-туре.

## 9. Замечания для RTX 5070 (12 GB)

- `--max-batch-slots` прямо конвертируется в число scheduler-воркеров и KV-слотов; на 12 GB с Qwen4-35B-A3B (doc 02: ~9-10 GB весов при 4-bit) остаётся ~2 GB на KV → реален batch 2-8 коротких контекстов; `recommended_max_slots` из `plan.cpp` считается тем же memory-солвером.
- Парковка (`sleep_to_ram`) при `max_loaded_models>1` даёт «горячий swap» моделей через RAM (budget `ram_park_budget_bytes`, floor 8 GiB) — на машине с 32+ GB RAM можно держать 2 модели.
- `queue_timeout_s=60` + `max_queue_per_model=64`: при переполнении — `503 queue_full` (RouterError), клиент ретраит.
- Для одного локального клиента баттинг не нужен: `--max-batch-slots 1` минимизирует KV-резерв (doc 01: `kv_reserved_pages` от batch=1).