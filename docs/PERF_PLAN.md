# PERF_PLAN — план бесконечной оптимизации движка под RTX 50xx

Документ-план цикла оптимизации. Журнал итераций: `PERF_LOG.md`.
Ветка работы: `master` (форк `Yaroslavsfedu/seppia`). База знаний по коду: ветка
`kb/seppia-knowledge-base` (`docs/ai_knowledge_base/`, 736 файлов задокументировано).

## Текущий статус (срез сессии 2026-12-30 ~04:05)

**Готово (в `fork/master`, см. `PERF_LOG.md`):**
- Код: итерация 1 (`e588a062`, счётчики MoE-кеша в `/v1/stats`) + итерация 3 (`a5785000`,
  ручка `SEPPIA_L2_PERSIST_FORCE`). Оба изменения статически верифицированы (предбенч-проверка
  в `PERF_LOG.md`): device-счётчики реальны, default-аргументы сохраняют поведение, guard-скоуп
  корректен. НЕ скомпилировано (запрет компиляции).
- Анализ: итерации 2 (анатомия раунда спека), 4 (PCIe-стриминг экспертов — узкое место),
  5 (overlap уже реализован), 6 (constraint-гейт не режет быстрые пути на reasoning).
- Протокол A/B: `docs/PERF_AB_PROTOCOL.md` — R0/R1/R2 + каталог рычагов (host-RAM, L2,
  drafter-ручки, `CUDA_DISABLE_PERF_BOOST`).

**Мяч у владельца:** пересобрать `build/perf120a` и прогнать A/B по `PERF_AB_PROTOCOL.md`
(базовый прогон + `SEPPIA_L2_PERSIST_FORCE=1` + опц. drafter/host-RAM). Прислать: tok/s,
`/v1/stats` JSON, строки `[seppia:perf]`.

**Дальше от агента (по данным владельца):** разобрать `hit_pct`/`accept` → выбрать итерацию из
бэклога (#2 VMM-заём, #5 drafter, #9 KV-resident, #10 default-значения 12GB). До прихода данных
слепые структурные правки MoE/драфтера не рекомендованы (система самонастраивающаяся).

## Протокол работы (обязателен для каждой итерации)

**Правило непрерывности**: цикл оптимизации не прерывается между ответами агента. Каждая
сессия/продолжение начинает с чтения этого файла + `PERF_LOG.md` и продолжает с последней
итерации; ответ агента не считается завершённым, пока есть незакрытые находки из бэклога.

1. **Анализ** — чтение кода/телеметрии, выбор конкретной мишени (не «улучшить всё»,
   одна итерация = одна связная проблема).
2. **Правка** — минимальный атомарный дифф; поведение на других GPU не ломается
   (runtime-dispatch или compile-time guard); тихие fast-path fallback запрещены без
   `perf::state().note(...)` (AGENTS.md §1).
3. **Верификация БЕЗ компиляции** (запрет владельца: full/partial build грузит машину):
   - `python3 scripts/perf_lint.py --strict` и `python3 scripts/style_scan.py . --strict`
     только по затронутым файлам (лёгкие, RAM не едят);
   - ручной review диффа: баланс скобок/кавычек, сигнатуры, include-гигиена;
   - компилятор (g++/nvcc/cmake/ninja) НЕ запускать вообще.
4. **Коммит** в стиле проекта: `type(scope): описание` (типы: feat/fix/perf/refactor/docs/
   chore/test; scope — модули через запятую; описание плотное, через тире/&).
5. **Push** в `fork/master`. Бенчмарки и сборку выполняет владелец (`~/Desktop/run_bench_full.sh`,
   A/B-тулкит `~/Desktop/p3/ab-bench/`). Каждая запись в PERF_LOG содержит «что проверить при сборке».

## Базовая линия (2026-12-30, замерено на живой сессии)

**Железо**: RTX 5070 12 GB (sm_120, 48 SM, GDDR7), Ryzen 5 9600X (6C/12T), 32 GB DDR5 + 32 GB swap,
NVMe L3. Драйвер 620.85.02, CUDA 13.5.

**Модель и запуск** (production-сервер, порт 8003):
`build/perf120a/seppia serve nvidia/Qwen4-35B-A3B-NVFP4 --vram-budget auto --drafter hybrid
--drafter-path ./DFlash2 --quant dense=mxfp8,kv=seal2 --ctx 512000 --kv-host-budget auto
--kv-disk auto --thinking-loop-guard on --thinking-answer-reserve 512 --port 8003`
Окружение: `CUDA_DISABLE_PERF_BOOST=1` (кандидат на removal — проверить при следующем рестарте).

**Сборка**: `build/perf120a` — Release, `CMAKE_CUDA_ARCHITECTURES=120`, ядра `*_120a.cu` →
sm_120f (CUDA ≥12.9). Прежний эксперимент «native preset» (auto-arch + `-march=native` + LTO):
+2.0% tok/s (126.7→129.2) — хост-компиляция не является узким местом; A/B-отчёт
`~/Desktop/p3/ab-bench/logs/STATISTICAL_SUMMARY.md`.

**Измерено** (`/v1/stats`, последнее решение):
- decode **121 tok/s**; prefill 1575 tok/s (reuse=extend, 244k/245k токенов из кеша);
- speculative: **1.83 токена/раунд**, ~66 раундов/с (15.1 мс/раунд); Tree-DFlash2 (int8, T≤16)
  + Suffix, min_confidence 0.8;
- VRAM 11.55/12.4 GB (98.9%); host RSS 24.5 GB, из них **1.8 GB в swap**; RAM системы 27.3/32.7 GB;
- MoE: 40 elastic-слоёв, **11.8 GB expert-весов вне GPU**; MoE-кеш 88/96 слотов live;
- KV: seal2, 248k/511k токенов, 856 MB; VMM reserved 1.78 GB / committed 0.9 GB (32000/15739 страниц);
- disk tier (NVMe L3): 17 GB занято парковкой;
- графы: decode_graph ON, spec_graph ON, mega_graph ON(partial=constraint), wide_suffix=OFF(constraint),
  l2_hints ON(cache_hint), **l2_persist OFF(state exceeds L2)**, moe_mma ON;
- телеметрия spill в `/v1/stats` полностью нулевая (hit_pct/promotions/pcie_gbps) — активный путь
  MoeCache (elastic.cpp), а SpillMoe (spill/forward.cpp) в этой конфигурации не используется;
  реальный hit-rate кеша только в stderr-логе (`report_moe_cache_stats`).

## Гипотезы узких мест (по убыванию ожидаемого эффекта)

- **H1. PCIe-стриминг expert-весов.** 11.8 GB вне GPU; при 66 раундах/с бюджет полосы на раунд
  ~0.7–0.9 GB — упирается в PCIe5 x16 (~50–55 GB/s effective) + пропускную способность host RAM.
  Рычаги: ёмкость MoE-кеша (VMM-заём у KV-резерва), политика eviction/LRU, prefetch-перекрытие
  (двойная буферизация слоёв), точность кванта experts.
- **H2. Acceptance speculative-декодера.** 1.83 ток/раунд умеренно; каждый лишний draft-токен
  — стоимость verify. Рычаги: ширина дерева, min_confidence, выбор drafter-бэкенда, tail-политика.
- **H3. Overhead раунда.** doorbell/VMM-рециклинг, graph-реплеи, sync-точки; «constraint»-фолбэки
  mega_graph/wide_suffix. Рычаги: покрытие графами, устранение partial-replay.
- **H4. L2-персистентность выключена** («state exceeds L2») — горячее состояние (эксперты/KV-страницы)
  не закрепляется в L2 (48 MB на 5070). Рычаги: cudaAccessPolicyWindow на hot-subset.
- **H5. Давление host-RAM/swap.** 1.8 GB сервера в swap → page-fault на горячих структурах.
  Рычаги: сокращение host-футпринта, корректный pin-бюджет, размер KV-host/disk-буферов.

## Бэклог направлений (рабочая очередь)

| # | Направление | Файлы-кандидаты | Тип итерации |
|---|---|---|---|
| 1 | Видимость MoE-кеша в `/v1/stats` (hits/misses/hit_pct) | serve/history.cpp, engine/live.cpp, models/common/elastic.{h,cpp} | observability |
| 2 | ёмкость MoE-кеша: заём VMM у KV-резерва при простое | models/common/elastic.cpp (lend_vram/restore_vram), elastic_plan.cpp | perf |
| 3 | Prefetch-перекрытие expert-загрузки с compute | models/common/spill/forward.cpp, kernels/moe/cache.cu | perf |
| 4 | L2 access-policy window для горячих expert-слотов/KV | kernels/moe/cache.cu, engine/loop_decode.cpp | perf |
| 5 | Тюнинг drafter (tree width, min_confidence) под 5070 | models/common (drafter), engine/options.cpp | perf/tuning |
| 6 | Сокращение host-RAM футпринта (swap-устойчивость) | mem/, tier/, weights/ | memory |
| 7 | «constraint»-фолбэки mega_graph/wide_suffix — что именно ломает граф | engine/live.cpp, models/qwen4/ | perf |
| 8 | Убрать `CUDA_DISABLE_PERF_BOOST=1` из launch-окружения | (внешний launcher владельца) | tuning |
| 9 | KV-resident политика (resident_active=false при 248k токенов) | tier/, engine/kv_pool*.cpp | memory |
| 10 | Пересмотр default-значений под 12 GB карт | engine/options.cpp, cli/serve_args.cpp | tuning |

## Блочный расчёт узкого места (итерация 4, 2026-12-30)

Геометрия Qwen4-35B-A3B (include/seppia/model_config.h:157): hidden 2048, 40 слоёв,
**256 экспертов/слой, top_k=8**, inter 512, GDN+full-attn (indexer_budget 2048 — разреженное
внимание уже в конфиге модели), vocab 248320.

Следствия для decode-пути (15.1 мс/раунд, 66 раундов/с):
- MoE-кеш VRAM: max 96 слотов/слой (plan.cpp:594: `max_slots = experts − 1 − scratch`) при
  256 экспертов → покрытие ~37%; hot-эксперты в VRAM, остальные стримятся из pinned host
  (ram_slots, plan.cpp:610-628) или NVMe.
- Раунд спека (~16 строк verify) поднимает union до десятков distinct-экспертов на слой;
  каждый miss = slab-копия по PCIe. Оценка: ~0.5-1 GB/раунд при effective PCIe5 ~50 GB/s
  ≈ 10-20 мс — **порядок совпадает с измеряемыми 15.1 мс/раунд** → decode упирается в
  PCIe-стриминг экспертов, не в compute (GPU util ~70%, power 117/250 W — память-баунд).
- Ёмкость VRAM исчерпана (98.9%): перераспределение KV-reserve (0.88 GB uncommitted) даёт
  ~+0.3 слота/слой — косметика. Реальные рычаги: (a) hit-rate (итерация 1 — измеримость),
  (b) overlap miss-загрузки с compute (`fill_split` с aux-потоком и событиями уже существует,
  kernels/moe/cache.h:117-119 — проверить эффективность на benche), (c) качество драфтера
  (меньше строк verify → меньше distinct-экспертов на раунд, но ниже accept), (d) L2-персист
  (итерация 3 — ручка).
- Вывод: слепые структурные правки MoE-пути не рекомендованы до первых A/B-данных владельца
  (hit-rate из итерации 1 + tok/s при SEPPIA_L2_PERSIST_FORCE).

## Анатомия раунда спекулятивного декода (итерация 2, 2026-12-30)

`spec::Verify::run` (src/models/common/spec/verify.cpp:147-830) — ядро раунда; qwen4 даёт
колбэки через `SpecSession` (src/models/qwen4/spec.cpp:1039-1108: verify_step, commit_or_rollback,
download_draft, observe_spill_miss_rate и т.д.).

Пайплайн одного раунда:
1. **Выбор пути** (verify.cpp:383-539): wide (линейный драфт ≥ `k_min_wide_draft_tokens`=15,
   verify.h:38) / cascade (двухпроходный, `k_cascade_bucket_rows`=16, policy.h:141) / tree
   (мега-граф если `VerifyCaps::solo_mega_graph` + `mega_gate.allow_mega`) / device_overlap /
   plain. Пути взаимно исключаются; constraint активен → tree/wide/mega запрещены
   (`SoloConstraintGate`, round.h:127-147).
2. **verify_step** (verify.cpp:652) — модельный forward (graph replay) + семплирование +
   accept/reject по дереву; `out.was_graph_capture` исключает пробы из таймирования.
3. **Commit** (verify.cpp:693-745): `commit_spec_round_tokens` (constraint-aware accept/rollback,
   round.h:176+), затем `commit_or_rollback` (KV/state).
4. **Обратная связь** (verify.cpp:747-773): `observe_spill_miss_rate` → cost_model + spec_gate;
   `observe_cost(exec_rows, verify_ms)` — **движок уже измеряет стоимость раунда** и адаптирует
   размеры дерева (`choose_solo_tree_rows`, `should_try_solo_cascade` — policy.cpp).
5. **Следующий драфт** (verify.cpp:809-819): `drafter.advance(committed...)` или overlapped proposal.

Выводы для оптимизации:
- Система самонастраивающаяся (EMA-модель стоимости, spill-miss feedback) — слепые правки
  порог `k_min_wide_draft_tokens`/`k_cascade_bucket_rows`/tree_temp дадут неизвестный эффект;
  только через A/B владельца.
- Реальные рычаги без изменения политики: (a) ёмкость MoE-кеша (иная цена промаха),
  (b) hit-rate кеша (итерация 1 дала измеримость), (c) качество драфтера (accept 1.83/раунд),
  (d) L2-persist для GDN-состояния (выключено guard'ом).
- `observe_spill_miss_rate` (verify.cpp:747) уже связывает miss-rate MoE с политикой драфта —
  после итерации 1 (счётчики) эту петлю можно анализировать по данным бенча.

## Constraint-гейт: thinking-loop-guard и быстрые пути спека (итерация 6, 2026-12-30)

Вопрос: почему в телеметрии `wide_suffix=OFF(constraint)` и `mega_graph=ON(partial=constraint)`
— не режет ли constraint быстрые спекулятивные пути (wide/cascade/mega) на большей части decode?

Цепочка (точными ссылками):
1. `sampling.constraint` создаётся в `src/serve/chat.cpp:1122` — `grammar.wrap_thinking_guard(...)`
   при `enable_thinking && (budget>0 || loop_ngram>0)`; иначе — голый inner (grammar/tool) или nullptr.
2. `ThinkingGuardConstraint` (`src/text/grammar.cpp:2063`) — обёртка `ThinkState` + опц. `inner_`.
3. **`is_active()` (grammar.cpp:2073-2076)**: `true` лишь при `think_.is_forcing_close() ||
   is_post_close_ban()` ИЛИ `inner_ && inner_->is_active()`. В обычной фазе `thinking` (не у предела
   бюджета, без tools/JSON) — **`false`**.
4. `eval_solo_constraint_gate` (`src/models/common/spec/round.h:127-147`):
   `constrain_round = constraint->is_active()`. Если ложь — раннего возврата НЕТ, и далее
   `allow_wide/cascade/mega = !may_activate_* && rem_spec > порог`.
5. `may_activate_within` (`src/text/channels.cpp:183-187`): `true` только когда
   `(budget_tokens - think_tokens_) <= margin` (у предела forced-close) либо `budget<=margin` в waiting.

**Вывод:** на чистом reasoning-ворклоаде (без tools/JSON) в основной фазе размышления
`is_active()==false` и `may_activate_*==false` → **быстрые пути wide/cascade/mega разрешены**.
Constraint гасит их только (a) у самой границы forced-close и (b) при активном grammar/tool
constraint. Значит `wide_suffix=OFF(constraint)` в финальном `[seppia:perf]` — это либо снимок
последнего раунда (переход к ответу у границы бюджета), либо ворклоад реально шлёт tools/JSON.

Следствия:
- Это НЕ узкое место для plain-reasoning; слепая «починка» гейта не нужна и опасна (constraint
  обеспечивает корректный forced-close и запрет answer-токенов до конца thinking).
- Единственный легитимный рычаг — на стороне владельца: если бенч-ворклоад не требует
  tools/JSON/thinking-guard, их отсутствие снимает constraint целиком (но ломает защиту от
  зацикливания thinking — не рекомендую отключать guard вслепую).
- Проверить по данным бенча (итерация 1 счётчики + PERF_AB_PROTOCOL): если `hit_pct` высокий,
  а accept низкий — дело не в constraint-гейте, а в драфтере/кеше.

## Политика замещения MoE-кеша: чистый LRU + pin текущего раунда (итерация 10, 2026-12-30)

Разбор `remap`/fill-ядра MoE-кеша (`src/kernels/moe/cache.cu:231-298`):
- Ключ эвикции: `sh.key[tid] = (slot_stamp << 32) | slot_id` (cache.cu:234-236) — сортировка
  по (метка последнего использования, id слота) → **чистый LRU** с тай-брейком по id.
- Слоты, попавшие в текущий раунд (`hit`), помечаются `k_pinned_key` (cache.cu:256-258) и
  **не вытесняются в этом раунде** (защита от eviction hit-слотов).
- Жертвы: для каждого miss берётся слот с минимальным key среди непинёных (`r < accepted`,
  cache.cu:266-271,274-290); `accepted = min(misses, live - hits)`.
- Статсы: `hits`/`misses` инкрементятся тут же (cache.cu:309-310) — это источник для итерации 1.

**Вывод:** политика замещения — адекватный LRU с pin-защитой; частотного (LFU) или
prefetch-компонента нет. Значит рычаг hit-rate — **ёмкость** (96 VRAM-слотов/слой против 256
экспертов → ~37% покрытие), а не политика. Слепая смена LRU на LFU/second-chance не рекомендована
(риск регресса на других ворклоадах, unverifiable без GPU). Ёмкость — бэклог #2 (VMM-заём),
только по данным `hit_pct` из итерации 1.

## Оркестрация decode: step_solo_spec лёгкая (итерация 12, 2026-12-30)

Аудит `Loop::step_solo_spec` (src/engine/loop_decode.cpp:292-464) — оркестратор solo-spec раундов:
- `hook.before_round` (:324-361): лёгкие проверки (stopping/range); резерв KV-страниц
  (`ensure_pages_for_step`) и `ensure_sealkv_private_page` — только на границе страницы
  (`needed_pages > current_pages`), не каждый раунд. `std::vector<KvStepAllocation> allocs` — stack,
  пустой (heap только при push_back внутри reserve).
- `hook.after_round` (:362-390): `now()`+`publish_live_decode` (лёгкая телеметрия);
  `seal_and_sync` — только на чанк-границе (`full_pages >= last_sealed + k_solo_page_chunk`).
- `on_tokens_chunk` (:392-411): amortized O(1) vector-insert + on_tokens callback.
- Тело (:413-463): один раз на вызов (не на раунд); все раунды крутит `run_spec_decode`
  → verify.cpp (итерация 2).

**Вывод:** per-round overhead оркестрации пренебрежим; decode hot-path
(verify.cpp + step_solo_spec + MoE-кеш) аудирован целиком, «дешёвых» рычагов не осталось.
perf_lint 0 violations это подтверждает. Рычаги — только ёмкость MoE-кеша / drafter / L2
(бэклог #2/#5/#3-ручка), все требуют данных владельца.

## Находки итерации 0.1 (2026-12-30, точные ссылки)

1. **L2-persist — это GDN-состояние, не KV.** `src/models/qwen4/qwen4.cpp:503` конфигурирует
   `l2::Persist` окном на `gdn_rec`-слот; guard в `src/cuda/l2_window.h:250` требует
   `total_state*10 ≤ l2_bytes*9`, иначе «state exceeds L2» (`l2_window.h:280-281`) → на этой
   машине всегда OFF. Идея: скользящее/частичное окно по горячим слотам. Риск: L2-thrashing —
   только через A/B-бенч владельца.
2. **Constraint-гейтинг спека.** `wide_suffix=OFF(constraint)` и `mega_graph partial=constraint`:
   при активном sampling-constraint (грамматика/forced tokens — типично для агентных сессий)
   solo-verify деградирует дерево/мега-граф: `src/models/common/spec/verify.cpp:387-406`
   (`SoloConstraintGate`, `eval_solo_constraint_gate`, `k_min_wide_draft_tokens`,
   `k_cascade_bucket`), выбор мега-графа `verify.cpp:497` (`VerifyCaps::solo_mega_graph`).
   Потенциал: constraint-стойкий wide-tree путь.
3. **Карта статистики MoE.** Device-счётчики `kernels::moe::cache::Stats{hits,misses}`
   (`src/kernels/moe/cache.h:32`) → `report_moe_cache_stats` (`models/common/elastic.cpp`, только
   stderr) → snapshot-поля `moe_cache_*` (`include/seppia/engine.h:433`, `src/engine/loop.h:83`) →
   заполнение `src/engine/live.cpp:1182,1459` → JSON `src/serve/history.cpp:285-288`. Блок `spill`
   в `/v1/stats` идёт через `summarize_spill_stats_plan` (`models/common/elastic_plan.cpp:862`);
   когда активен путь MoeCache (не SpillMoe), счётчики — дефолтный `SpillStats{}` (все нули);
   `hit_pct=0.0` вводить в заблуждение («не измерено», а не «0%»).
4. **`step_solo_spec`** (`src/engine/loop_decode.cpp:292-464`) — тонкая оркестрация; основной
   вес в `runtime_.run_spec_decode` → `models/common/spec/*` (следующая мишень анализа).
   Per-round мелочи: `kv_pool_.slot_pages()` возвращает `std::vector` по значению
   (аллокация/раунд), `ensure_sealkv_private_page` (`src/engine/loop.cpp:627`) вызывается
   каждый раунд — пренебрежимо на фоне ~15 мс/раунд, не трогать без бенча.
5. **`CUDA_DISABLE_PERF_BOOST=1`** — выставлен на уровне desktop-сессии (виден в env-дампах
   Firefox-крешей), не в launch-скриптах `~/Desktop` и не в `~/.bashrc`/`~/.profile`.
   Под нагрузкой наблюдено 2940/3120 МГц. Кандидат на снятие (решение владельца: нужен
   перелогин + рестарт сервера).
6. **Lint-базлайн**: `scripts/perf_lint.py --strict` — 0 violations; `style_scan.py` — только
   информационные LOC>1000-предупреждения.

## Инварианты (не нарушать)

- Один GPU-поток (`engine/loop.cpp`); sync только через `src/cuda/check.h` (`cuda::sync_*`).
- `perf_lint.py --strict` и `style_scan.py --strict` должны проходить на изменённых файлах.
- Слои DAG ацикличны; model-идентификаторы не протекают в shared-слои.
- Дефолтное поведение на других GPU (sm_86/89/121) не меняется; sm_120-пути gated макросами
  `SEPPIA_HAS_SM120*` / runtime-детектом.