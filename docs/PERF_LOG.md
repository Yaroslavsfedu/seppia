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
