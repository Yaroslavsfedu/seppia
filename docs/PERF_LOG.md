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