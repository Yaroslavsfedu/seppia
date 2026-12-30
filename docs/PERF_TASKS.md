# PERF_TASKS — рабочая очередь оптимизаций (ровно 30 задач)

Очередь цикла оптимизации. Каждая задача ≈ 1 атомарный коммит. Порядок — по ожидаемому
эффекту внутри домена. Классы исполнимости (честно, без завышения):

- `[NOW]` — можно сделать и верифицировать (`perf_lint`/`style_scan`) сейчас, без GPU/данных.
- `[AB]`  — правка/ручка существует; валидация только A/B-бенчем владельца.
- `[GPU]` — правка ядра/памяти; нужен GPU-профиль или тест.
- `[OWN]` — действие владельца (env/launcher).
- `[OBS]` — телеметрия/наблюдаемость (чаще всего `NOW`).

Домены и счёт: MoE 7 · Drafter 6 · L2 4 · KV 5 · Prefill 4 · Engine 4 = **30**.

## MoE / стриминг экспертов (главное узкое место — PCIe)

1. `[GPU]` VMM-заём ёмкости: связать `lend_vram`/`restore_vram` (elastic.cpp:663/695) с
   политикой «простой → одолжить слоты KV, нагрузка → вернуть». Ёмкость кеша = прямой рычаг hit-rate.
2. `[GPU]` Eviction: чистый LRU (cache.cu:231-298) → clock/second-chance, снизить thrash при
   256 экспертов / 96 VRAM-слотов (~37% покрытие).
3. `[GPU]` Prefetch экспертов: подгружать experts следующего раунда на 1 слой вперёд (spill
   forward), скрыть PCIe-латентность за compute.
4. `[OBS]` fill_split reachability: аудит `can_split_moe_fill` (forward.cpp:2773) — срабатывает
   ли на decode-форме; если нет, расширить условия + `perf::state().note(...)`.
5. `[AB]` MoE host budget: тюнинг auto-эвристики `SEPPIA_MOE_HOST_BUDGET` (options.cpp:619)
   под 12 GB VRAM + 32 GB RAM.
6. `[GPU]` Off-GPU expert quant: уменьшить байты стриминга (int8/fp8 для RAM/NVMe-тиера) →
   меньше PCIe-трафика на miss.
7. `[AB]` Slot ceiling: поднять `max_slots` (plan.cpp:594), если есть VRAM-headroom после
   перелива из KV-резерва.

## Drafter / спекулятивное декодирование

8. `[AB]` Drafter defaults под 5070: `--draft-tokens` (деф. 7) / `--min-confidence` (деф. 0.8) —
   A/B под accept 1.83/раунд (options.cpp:554-560).
9. `[NOW]` Accept-распределение: гистограмма accept по позициям в `/v1/stats` (history.cpp) —
   диагностика drafter без GPU.
10. `[AB]` Drafter quant: влияние `SEPPIA_DRAFT_QUANT` / `SEPPIA_DRAFTER_QUANT` на accept/скорость.
11. `[AB]` Cascade/tree: `k_cascade_bucket_rows` (policy.h:141), `tree_m` под 48 SM.
12. `[AB]` Spec-gate: порог `should_speculate` (policy.cpp) — когда plain-декод лучше спека.
13. `[GPU]` Hybrid drafter: баланс источников DFlash2 + suffix (accept/раунд).

## L2 / иерархия памяти

14. `[AB]` L2 persist window: ручка `SEPPIA_L2_PERSIST_FORCE` готова (итерация 3) — прогнать A/B.
15. `[GPU]` L2 access-policy: pin горячих expert-слотов/KV в L2 (бэклог #4, l2_window.h).
16. `[AB]` L2 hints: A/B `SEPPIA_L2_HINTS` (`off` / `evict_first`).
17. `[GPU]` KV L2 residency: держать горячие KV-страницы в L2 (access policy window).

## KV / attention

18. `[AB]` KV-resident политика: `resident_active` при 248k токенов (бэклог #9, kv_resident.cpp).
19. `[AB]` KV pool sizing: `SEPPIA_KV_POOL_TOKENS` / `SEPPIA_KV_POOL_FLOOR_TOKENS`.
20. `[GPU]` seal2 efficiency: проверить, что квантованный KV (seal2) не добавляет decode-overhead.
21. `[AB]` KV host parking: `SEPPIA_KV_HOST_BUDGET` (swap-давление, backlog #6).
22. `[GPU]` Attention long-context: sliding/paged kernel для 248k+ контекста.

## Prefill

23. `[AB]` Prefill chunk/ITL: `SEPPIA_ITL_TARGET_MS` (chunked prefill latency target).
24. `[AB]` Prefill GEMM path: pinned vs heuristic (profile.cpp `prefill_gemm`).
25. `[AB]` Sliding prefill L2 split: путь `sliding_prefill` (split_1024_l2 vs whole_chunk).
26. `[AB]` Prompt skip: `SEPPIA_PROMPT_SKIP` (tail-only prompt skip).

## Engine / defaults / инфраструктура

27. `[AB]` Defaults под 12 GB: review vram/kv/moe defaults (бэклог #10, options.cpp).
28. `[NOW]` CUDA graph coverage: аудит OFF-reasons `decode_graph`/`spec_graph` (perf.cpp),
    свести eager fallback к нулю; сами правки графа — `[GPU]`.
29. `[GPU]` Host-RAM footprint: снизить pinned/RAM (бэклог #6, mem/plan) — swap-устойчивость.
30. `[OWN]` `CUDA_DISABLE_PERF_BOOST`: убрать из session-env, проверить clock boost (бэклог #8).

## Сводка по исполняемости

- Сразу безопасны к исполнению без данных/GPU: **#9, #28** (аудит-часть) — `NOW`.
- Требуют A/B-данных владельца: **#5, #7, #8, #10, #11, #12, #14, #16, #18, #19, #21, #23,
  #24, #25, #26, #27** — `AB`.
- Требуют GPU-профиля/теста: **#1, #2, #3, #6, #13, #15, #17, #20, #22, #29** — `GPU`.
- Действие владельца: **#30** — `OWN`.
- Наблюдаемость (часть NOW): **#4** — `OBS`.

Правило исполнения: берём задачи сверху вниз в рамках класса, который можно верифицировать сейчас;
`AB`/`GPU`-задачи не стартуют без данных владельца (см. `PERF_AB_PROTOCOL.md`), чтобы не править
самонастраивающуюся систему вслепую.