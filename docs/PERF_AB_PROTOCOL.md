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

## Дополнительные рычаги (для последующих сессий, не в R0–R2)

Все ручек уже есть в бинарнике — менять можно без перекомпиляции, только env/флаги:

| Рычаг | Env / флаг | Дефолт | Когда трогать |
|---|---|---|---|
| MoE host-RAM (pinned) | `SEPPIA_MOE_HOST_BUDGET` / `--moe-host-budget` | `auto` | Если swap давит: `off`/уменьшить → меньше RAM, но больше NVMe-стриминга экспертов (может замедлить). Только A/B. |
| KV host-RAM (pinned parking) | `SEPPIA_KV_HOST_BUDGET` / `--kv-host-budget` | `auto` | Аналогично: уменьшение снижает RAM-футпринт, ценой parking-эффективности KV. |
| L2 hints | `SEPPIA_L2_HINTS=off` | GPU default | Изоляция вклада L2-evict-first (R2). |
| Pruned unembed | `SEPPIA_PRUNED_UNEMBED=0/1` | `1` | A/B точности/скорости unembed-пути. |

**Важно про `CUDA_DISABLE_PERF_BOOST=1`** (есть в твоём session-env, backlog #8): если эта
переменная действительно фиксирует GPU на базовых частотах (без boost), её снятие может дать
существенный прирост. Проверь источник (launcher/профиль сессии) и протестируй запуск БЕЗ неё
как отдельный вариант R-boost. Я не могу подтвердить семантику этой переменной из репо — она
внешняя; если не уверена, что она что-то делает, не трожь остальные параметры, меняй только её.

Порядок приоритета экспериментов: (1) R0 baseline + счётчики кеша → (2) R1 L2_PERSIST_FORCE →
(3) R-boost (без CUDA_DISABLE_PERF_BOOST) → (4) host-RAM рычаги, только если swap реально давит →
(5) drafter-ручки (ниже), только после того как (1)–(4) закрыты.

## Drafter-тюнинг (accept-rate, бэклог #5) — шаг 5

Твой drafter: `--drafter hybrid --drafter-path ./DFlash2`. Accept сейчас **1.83 токена/раунд** —
это главный рычаг скорости спека после MoE-кеша. Ручки уже в бинарнике (env или CLI-флаг),
менять **по одной за прогон**, смотреть `accept=X/rnd` в `[seppia:perf]` + tok/s:

| Рычаг | Env / CLI | Дефолт | Диапазон / смысл |
|---|---|---|---|
| Draft-токенов/раунд | `SEPPIA_DRAFT_TOKENS` / `--draft-tokens` | `7` | `[1,16]`; **clamp под drafter**: dspark/mtp/suffix ≤7, dflash2 ≤ block_size−1. Выше → больше верифицируемых токенов (растёт throughput, если accept держится), но тяжелее раунд. |
| Мин. уверенность drafter | `SEPPIA_MIN_CONFIDENCE` / `--min-confidence` | `0.8` | `[0,1]`, `0` = откл. адаптивный cutoff. Выше → строже (меньше, но точнее draft); ниже → смелее (больше draft, выше риск reject). |
| Эксперты drafter | `SEPPIA_DRAFT_EXPERTS` / `--draft-experts` | `0` (все) | Подмножество активных экспертов для native drafter; `0` = все. |
| Multi-slot spec | `SEPPIA_MULTI_SLOT_SPEC` / `--multi-slot-spec` | `on` | Мульти-слотовый спек; `off` для изоляции эффектов. |

Осторожно: `--draft-tokens` у dflash2 упирается в `block_size−1` модели-drafter — если ставишь
выше clamp, значение просто срежется (смотри `accept`/`rounds`, не верь «большее число = больше
токенов»). Гипотеза для A/B: при accept 1.83 из возможных ~7 снижение `--min-confidence`
(например 0.6–0.7) может поднять число принимаемых токенов/раунд; либо, наоборот, уменьшение
`--draft-tokens` (4–5) сократит wasted work, если drafter часто промахивается по хвосту. Проверит
только бенч — я не рекомендую слепое значение.

## Присылать

Архив/папку с логами прогона (или текстом): summary tok/s + stats JSON + 3-5 строк
`[seppia:perf]`. Дальше я проанализирую и опубликую следующую итерацию в master.