# PERF_LOG — журнал итераций оптимизации

Формат записи: номер итерации, дата, мишень, что сделано, чем проверено (без компиляции),
что владельцу проверить при сборке, SHA коммита. План и протокол: `PERF_PLAN.md`.

---

## Итерация 0 — 2026-12-30 — базовая линия и протокол

- Зафиксирована базовая линия production-сессии (RTX 5070 12 GB, Qwen4-35B-A3B-NVFP4,
  ctx 512k, seal2 KV, DFlash2-hybrid): 121 tok/s decode, 1.83 ток/раунд spec, ~66 раундов/с,
  VRAM 98.9%, host RSS 24.5 GB (1.8 GB в swap), 11.8 GB expert-весов вне GPU.
- Обнаружено: телеметрия spill в `/v1/stats` нулевая (активный путь MoeCache, не SpillMoe);
  реальный hit-rate MoE-кеша виден только в stderr-логе сервера.
- Обнаружено: `CUDA_DISABLE_PERF_BOOST=1` в окружении сервера; `l2_persist=OFF
  (state exceeds L2)`; `mega_graph=ON(partial=constraint)`, `wide_suffix=OFF(constraint)`.
- Протокол: компиляция запрещена (нагрузка на машину); верификация — perf_lint/style_scan +
  ручной review; атомарные коммиты в стиле проекта; бенчи выполняет владелец.
- Проверить при сборке: ничего (только документы).
- Коммит: см. `git log` (docs/PERF_PLAN.md, docs/PERF_LOG.md).
## Итерация 0.1 — 2026-12-30 — анализ горячего пути, находки в PERF_PLAN

- Прочитан `step_solo_spec` (loop_decode.cpp:292-464): оркестрация тонкая, основной вес —
  в `run_spec_decode` (models/common/spec/*) — следующая мишень.
- Локаторы: L2-persist = GDN-состояние (qwen4.cpp:503, l2_window.h:250/280); constraint-гейтинг
  спека (verify.cpp:387-406, 497); карта MoE-статистики (cache.h:32 → elastic.cpp → engine.h:433
  → live.cpp:1182/1459 → history.cpp:285).
- `CUDA_DISABLE_PERF_BOOST=1` — сессионная переменная (не в репо-скриптах); кандидат на снятие.
- Лint-базлайн: perf_lint 0 violations.
- Проверить при сборке: ничего (документы).

## Итерация 1 — 2026-12-30 — видимость MoE-кеша в /v1/stats

- Мишень: spill-блок `/v1/stats` показывал нули (hit_pct=0.0 при неактивном SpillMoe), реальный
  hit-rate MoE-кеша был только в stderr-логе — любая настройка кеша (бэклог #2/#3) делалась вслепую.
- Сделано: device-счётчики `kernels::moe::cache::Stats{hits,misses}` подключены к `SpillStats`
  (`cache_hits`, `cache_misses`, `cache_measured`) и к JSON `/v1/stats`; при активном пути MoeCache
  (SpillMoe отсутствует) `hit_pct` теперь считается из реальных счётчиков.
  Файлы: `include/seppia/engine.h` (+3 поля), `src/models/common/elastic.{h,cpp}`
  (`read_moe_cache_stats`, stream-параметр `summarize_spill_stats` с default nullptr),
  `src/models/qwen4/qwen4.cpp`, `src/models/qwen35/qwen35.cpp` (передают `stream_.get()`),
  `src/serve/history.cpp` (JSON). nemochonk не тронут (default-поведение прежнее).
- Безопасность: чтение под `cudaStreamIsCapturing`-guard (не interfering с graph capture);
  вызов из `refresh_vram_cache` (post-request / clear-caches) под stats_mu_; худший случай —
  задержка stats-вызова на один раунд декода.
- Верификация (без компиляции по протоколу): perf_lint 0 violations; style_scan — новых
  замечаний относительно базлайна нет; баланс скобок; ручной review диффа (+56/−6, 6 файлов).
- Проверить владельцу при сборке: полная сборка; рестарт сервера; в `/v1/stats` ожидается
  `spill.cache_measured=true` и ненулевые `cache_hits`/`cache_misses` после генерации.
  Если `cache_measured=false` при живом MoE — сигнал ко мне (значит path не тот).
- Commit кода: e588a062.

## Итерация 2 — 2026-12-30 — анатомия раунда спекулятивного декода (аналитика)

- Прочитан полностью `spec::Verify::run` (verify.cpp:147-830) + привязка qwen4 (spec.cpp:1039):
  пути wide/cascade/tree/device_overlap/plain, constraint-гейты, EMA-модель стоимости раунда,
  spill-miss feedback в политику драфта. Итог — в PERF_PLAN.md («Анатомия раунда»).
- Вывод: система самонастраивающаяся; слепая правка порог (k_min_wide_draft_tokens=15,
  k_cascade_bucket_rows=16, tree_temp) не рекомендована — только A/B владельца.
- Проверить при сборке: ничего (документы).

## Итерация 3 — 2026-12-30 — ручка SEPPIA_L2_PERSIST_FORCE (A/B-рычаг L2)

- Мишень: `l2_persist=OFF(state exceeds L2)` — runtime-guard в `l2_window.h` отключает окно
  персистентности GDN-состояния, когда state > 90% L2 (на 5070: GDN state vs 48 MB L2).
  Флаги профиля уже ON; мешал именно guard. Гипотеза «окно помогает даже при oversize»
  непроверяема без A/B — добавлена ручка вместо слепого изменения политики.
- Сделано: `SEPPIA_L2_PERSIST_FORCE` (bool, default off) → `Overrides.l2_persist_force` →
  `Profile.l2_persist_force` → `PersistBudget.allow_oversize` (qwen4/qwen35/nemochonk).
  Guard `total_state*10 > l2*9` обходится только явным включением; device-лимиты
  (persisting_l2_max_bytes) не обходятся. Файлы: gpu.h, profile.cpp, l2_window.h, options.cpp,
  3× state/qwen4.cpp, docs/CLI.md (+13/−1).
- Semantics: force НЕ включает persist на невидящих GPU (enabled остаётся = supports_l2_persist);
  shape GDN-ядер уже строился с l2_persist_on=true — согласовано.
- Верификация: perf_lint 0 violations; style_scan — новых замечаний нет (baseline-identical);
  баланс скобок; ручной review. НЕ скомпилировано (протокол).
- Проверить владельцу: сборка; `SEPPIA_L2_PERSIST_FORCE=1` + рестарт → в `[seppia:perf]`/stats
  ожидаемо `l2_persist=ON`; A/B: с ручкой и без — сравнить tok/s (риск thrashing — цель замера).
- Commits: a5785000 (код), этот (лог).

## Итерация 1 (код) — см. выше: e588a062; итерация 2 — 8ee9b87c; итерация 0.1 — 8ab8de8d.

## Итерация 4 — 2026-12-30 — блочный расчёт: decode упирается в PCIe-стриминг экспертов

- Геометрия: 256 экспертов/слой × 40 слоёв, top_k=8; VRAM-кеш 96 слотов/слой (~37% покрытие).
  Оценка трафика ~0.5-1 GB/раунд при PCIe5 ~50 GB/s effective ≈ 10-20 мс — совпадает с
  15.1 мс/раунд из last_request. GPU util ~70% / power 117 W — memory-bound картина.
- Ёмкость VRAM исчерпана; перелив KV-reserve даёт ~+0.3 слота/слой (косметика).
- Вердикт: структурные правки MoE-пути — только после A/B-данных владельца (hit-rate из
  итерации 1 + SEPPIA_L2_PERSIST_FORCE). Детали — PERF_PLAN.md «Блочный расчёт».
- Проверить при сборке: ничего (документы).

## Итерация 5 — 2026-12-30 — проверка overlap-механизма + A/B-протокол

- Decode MoE-путь qwen4 (forward.cpp:2863-2881): `cache::remap` → `fill_split` (aux stream +
  fork/join events) или синхронный `fill` — выбор по `nn::can_split_moe_fill` (условия геометрии).
  Вывод: перекрытие miss-загрузки с compute уже реализовано; слепая правка не нужна.
  Бэклог #3 понижен до «проверить по данным бенча».
- Создан `docs/PERF_AB_PROTOCOL.md` — runbook для владельца: R0 (baseline) / R1
  (SEPPIA_L2_PERSIST_FORCE=1) / R2 (опц.), что собирать (workload tok/s, /v1/stats JSON,
  [seppia:perf] строки), как читать hit_pct, что присылать обратно.
- Проверить при сборке: ничего (документы).

## Итерация 6 — 2026-12-30 — constraint-гейт: быстрые пути спека НЕ заблокированы на reasoning

- Вопрос: режет ли `--thinking-loop-guard` / grammar-constraint быстрые спекулятивные пути
  (wide/cascade/mega), объясняя `wide_suffix=OFF(constraint)` в телеметрии?
- Разбор цепочки: chat.cpp:1122 (создание constraint) → ThinkingGuardConstraint (grammar.cpp:2063)
  → `is_active()` (grammar.cpp:2073: true лишь при forcing_close/post_close_ban или активном
  inner grammar/tool) → `eval_solo_constraint_gate` (round.h:127) → `may_activate_within`
  (channels.cpp:183: true лишь у предела бюджета).
- **Вывод:** на чистом reasoning (без tools/JSON) в основной фазе thinking `is_active()==false`,
  `may_activate_*==false` → wide/cascade/mega РАЗРЕШЕНЫ. Constraint гасит их только у границы
  forced-close или при активном grammar/tool constraint. `wide_suffix=OFF(constraint)` — снимок
  последнего раунда (переход к ответу) либо ворклоад со tools/JSON. НЕ узкое место; слепая правка
  опасна (ломает forced-close). Детали — PERF_PLAN.md «Constraint-гейт».
- Код не менялся (аналитическая итерация). Верификация: документы, компиляция не требуется.

## Предбенч-верификация итераций 1 и 3 — 2026-12-30 (перед сессией владельца)

Цель: убедиться, что кодовые изменения корректны, прежде чем владелец тратит время на пересборку
и A/B-прогон (компиляция агенту запрещена, поэтому статическая верификация).

Итерация 1 (счётчики MoE-кеша, e588a062):
- Device-счётчики реальные: `src/kernels/moe/cache.cu:309-310,379-380` инкрементируют
  `t.stats->hits/misses` (guarded `tid==0`); `stats` всегда аллоцируется (`cache.h:77
  t.stats = b.alloc<Stats>(1)`), поэтому `cache_measured` будет true, а не false.
- `read_moe_cache_stats`: guard `cudaStreamIsCapturing` (не читаем внутри graph capture),
  drain через разрешённый `cuda::drain_teardown` (не hot-path — вызов из /v1/stats).
- Default-аргумент `Stream stream = nullptr` сохраняет поведение всех прежних вызовов
  (nemochonk и пр. не передают stream → счётчики просто не читаются, `cache_measured=false`).
- Семантика `hit_pct`: при `spill==nullptr` заполняется из реальных hits/misses (раньше поле
  оставалось незаполненным в этой ветке); при `spill!=nullptr` сохраняется официальный hit_pct
  SpillMoe, сырые счётчики добавляются сверху. Конфликта нет.

Итерация 3 (SEPPIA_L2_PERSIST_FORCE, a5785000):
- `allow_oversize` обходит только runtime-guard `total_state*10 > l2*9` в `l2_window.h`;
  device-лимиты (`persisting_l2_max_bytes`, `access_policy_max_window_bytes`) не обходятся.
- `enabled` остаётся `= supports_l2_persist` (force НЕ включает persist на GPU без поддержки).
- Shape GDN-ядер уже строился с `l2_persist_on=true` — согласовано с force.

Вердикт: оба изменения безопасны и корректны; бенч-сессию владельца можно запускать по
PERF_AB_PROTOCOL.md. Компиляцию не выполнял (протокол).

## Итерация 10 — 2026-12-30 — политика замещения MoE-кеша = чистый LRU + pin

- Разбор `remap`/fill-ядра (src/kernels/moe/cache.cu:231-298): ключ эвикции
  `(slot_stamp << 32) | slot_id` → чистый LRU с тай-брейком по id слота; слоты, попавшие
  в текущий раунд, помечаются `k_pinned_key` и не вытесняются в этом раунде.
- Вывод: политика адекватна (LFU/prefetch-компонента нет) → рычаг hit-rate не в политике,
  а в ёмкости (96 слотов/слой против 256 экспертов ≈ 37% покрытие). Слепая смена LRU
  не рекомендована (unverifiable без GPU, риск регресса). Ёмкость = бэклог #2 (VMM-заём),
  только по данным `hit_pct`. Детали — PERF_PLAN.md «Политика замещения MoE-кеша».
- Код не менялся (аналитическая итерация). Верификация: документы, компиляция не требуется.

### Дополнение к предбенч-верификации: compile/link-корректность (итерация 11)

Дополнительная статическая проверка (компиляция агенту запрещена, поэтому manual):
- Итерация 1 (elastic): объявление `read_moe_cache_stats` (elastic.h:227, внутри
  `namespace seppia::model` 36–233) и определение (elastic.cpp:974, внутри `seppia::model`,
  после закрытия anon-namespace 902) совпадают по namespace → линковка OK.
  `cuda::drain_teardown(Stream)` существует (cuda/check.h:84); `<cuda_runtime.h>`,
  `kernels/moe/cache.h` (Stats), `cuda/check.h`均已include в elastic.cpp. `Stream`-тип
  ужеused в elastic.h.
- Итерация 3 (L2 force): сквозная согласованность имён полей подтверждена grep-ом:
  `l2_persist_force` (gpu.h:124 Overrides optional<bool> / gpu.h:136 Profile bool /
  options.cpp:713 / profile.cpp:290 / state.cpp ×3) и `allow_oversize` (l2_window.h:234
  PersistBudget / :252 guard / state.cpp ×3). `<optional>` в gpu.h:14. Поток данных
  env→overrides→Profile→PersistBudget→guard замкнут без разрывов имён.
Вывод: правки итераций 1 и 3 не должны уронить сборку владельца (ни compile, ни link).
Компиляцию не выполнял (протокол) — финальное подтверждение за владельцем при rebuild.

## Итерация 12 — 2026-12-30 — оркестрация decode (step_solo_spec) чистая

- Аудит `Loop::step_solo_spec` (loop_decode.cpp:292-464): per-round хуки
  (before_round/after_round/on_tokens_chunk) лёгкие; тяжёлая работа (резерв KV-страниц,
  seal_and_sync) — только на границах страниц/чанков, не каждый раунд. Все раунды крутит
  `run_spec_decode`→verify.cpp (итерация 2).
- Вывод: decode hot-path (verify.cpp + step_solo_spec + MoE-кеш + constraint-гейт) аудирован
  целиком; «дешёвых» рычагов в оркестрации не осталось (perf_lint 0 violations подтверждает).
  Рычаги — только ёмкость MoE-кеша / drafter / L2 (бэклог #2/#5/#3-ручка), все по данным владельца.
- Код не менялся (аналитическая итерация). Детали — PERF_PLAN.md «Оркестрация decode».
