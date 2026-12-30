# PERF_AB_PROTOCOL — runbook A/B-проверок оптимизаций

Для владельца. Каждый прогон: один и тот же бинарник, разные env; собираем данные; присылаешь
мне — я анализирую и выбираю следующую итерацию. Цикл: `PERF_PLAN.md` + `PERF_LOG.md`.

## Что уже в master (нужна пересборка `build/perf120a`)

1. **Итерация 1** (`e588a062`): `/v1/stats` → блок `spill` теперь содержит реальные
   `cache_hits`, `cache_misses`, `cache_measured` (device-счётчики MoE-кеша) и честный `hit_pct`.
2. **Итерация 3** (`a5785000`): env-ручка `SEPPIA_L2_PERSIST_FORCE` (bool, default 0) — обход
   runtime-guard «state exceeds L2» для окна персистентности GDN-состояния.

## Протокол прогона (на одной машине, сервер остановлен — как run_bench_full.sh)

Для каждого варианта R: 5×60s (твой `run_series.sh` или вручную):

| Вариант | Env | Что проверяем |
|---|---|---|
| R0 | (обычный запуск) | базовая линия + первые реальные счётчики кеша |
| R1 | `SEPPIA_L2_PERSIST_FORCE=1` | помогает ли L2-окно при oversize GDN-state |
| R2 (опц.) | `SEPPIA_L2_PERSIST_FORCE=1 SEPPIA_L2_HINTS=off` | изоляция вклада L2-hints |

Команда запуска (пример для R1):
```
SEPPIA_L2_PERSIST_FORCE=1 ./build/perf120a/seppia serve nvidia/Qwen4-35B-A3B-NVFP4 \
  --vram-budget auto --drafter hybrid --drafter-path ./DFlash2 \
  --quant dense=mxfp8,kv=seal2 --ctx 512000 --kv-host-budget auto --kv-disk auto \
  --thinking-loop-guard on --thinking-answer-reserve 512 --port 8010
```

## Что собирать на каждый прогон

1. `workload` tok/s (твой workload.py) — среднее/медиана по 5 прогонам.
2. `/v1/stats` до и после нагрузки: полный JSON (сохрани как `stats_<variant>.json`) —
   особенно `spill.{cache_hits,cache_misses,cache_measured,hit_pct,min_layer_live_slots}`,
   `live`, `last_request`.
3. `server.log` (stdout+stderr) — строки `[seppia:perf]` (accept/round, l2_persist, spill_hit).
4. `nvidia-smi dmon` или выборки power/clock (опционально).

## Как читать результат (мне пригодится точный вид)

- `cache_measured=false` → счётчики не подключились (сообщи — поправлю wiring).
- `hit_pct` high (≥80%) → кеш VRAM достаточен, узкое место не в нём; смотрим drafter/L2.
- `hit_pct` low (≤50%) → стриминг экспертов доминирует; кандидаты: ёмкость/политика кеша,
  prefetch-глубина (анализ уже в PERF_PLAN).
- R1 vs R0: Δ tok/s > +2% при том же accept → L2-окно включить дефолтом (обсудим);
  < −2% → guard оправдан, ручку оставляем для экспериментов.
- `accept=X/rnd` из `[seppia:perf]` — база для итераций по драфтеру.

## Присылать

Архив/папку с логами прогона (или текстом): summary tok/s + stats JSON + 3-5 строк
`[seppia:perf]`. Дальше я проанализирую и опубликую следующую итерацию в master.