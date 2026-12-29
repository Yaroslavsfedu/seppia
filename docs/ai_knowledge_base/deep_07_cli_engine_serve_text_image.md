# deep_07 — cli / engine / serve / text / image

Пофайловая документация прикладных слоёв: src/cli (41 файл), src/engine (27), src/image (4), src/serve (34), src/text (23). Порядок = строгий алфавитный порядок PROGRESS.md внутри директорий.

## src/cli/args.cpp (1355 строк)

Разбор аргументов CLI seppia: общий ArgParser, конструкторы флагов всех подкоманд (serve/bench/ppl/validate/warmup/suffix-build/doctor/plan), валидация и сборка engine::Options. Неймспейс seppia::cli. Зависит от cli/args.h, core/os.h, core/parse.h, engine/options.h, weights/qcache.h, text/grammar.h.

### Анонимный неймспейс — хелперы
- **find_named<Args>(args, name)** — find_if по a.name == name; не найден → nullptr.
- **upper_metavar(name)** — срез "--", ascii_upper, '-' → '_'.
- **enum_choices<Enum, N>(table)** — имена из array<pair<sv, Enum>>.
- **join_names<Enum, N>(table)** — имена через ','.
- **format_help_row(left, help)** — "  " + left; size ≤ 22 → resize(24, ' '), иначе перенос строки + 24 пробела; + help + '\n'.
- **edit_distance(a, b)** — левинштейн с одной строкой (row), diag-оптимизация.
- **is_option_token(token)** — size ≥ 2 && token[0] == '-' && !isdigit(token[1]) && token[1] != '.'.
- k_drafter_quant_names = {int4, int8, bf16} (QuantFormat).
- **one_of(value, names)** — ascii_lower(value) ∈ names.
- **is_tri_toggle_token(value)** — ∈ {auto, on, off, 1, 0, true, false}.
- **parse_tri_toggle(key, value) → optional<bool>** — auto → nullopt; on/1/true → true; off/0/false → false; иначе fail "expected auto, on, off, 1, 0, true, or false".
- **require_unit_suffix(key, spec, allow_off, allow_auto = false)** — пусто → fail "empty size"; allow_auto && "auto" → ok; allow_off && is_off_token → ok; последний символ не alpha → fail "explicit unit suffix required (e.g. 512M, 4G, 16GiB)".
- **check_nonneg(v, msg)** — !(v ≥ 0 && isfinite) → invalid_argument(msg).

### ArgParser —ctor и регистрация
- **ArgParser(prog, description)** — сохраняет prog_/description_.
- **positional(metavar, help, out, required)** — Positional{metavar, help, out, required, given = false}.
- **section(heading)** — {args_.size(), heading}.
- **add_option(name, metavar, help, target, choices, required)** — !holds_alternative<bool*> && metavar.empty() → upper_metavar(name); Option в args_.
- **flag(name, help, out)** — bool*-opt без metavar. **advanced_flag** — flag + advanced = true.
- **option(...)** — перегрузки: string*/vector<string>*/int*/double* → add_option.
- **toggle(name, metavar, help, out, bare, accepts, positional_accepts)** — add_option + bare/accepts/positional_accepts.
- **alias(alias, name, value)** — Alias{alias, name, value}. **exclusive(names)** — ExclusiveGroup. **positional_exclusive(names)**.
- **lookup(name)** — прямой поиск по args_; не найден → alias → каноническое имя. **find(name)** (const/non-const) — find_named. **find_alias(name)**.
- **resolve_option(token) → ResolvedOption** — lookup_exact(token): find → {arg, nullopt, false}; alias → {find(canonical), alias.value, true}. Не найден && token starts_with "--" && содержит '_' → нормализация '_' → '-' и повтор.
- **suggest(token) → string** — best_dist = max(2, token.size()/3) + 1. Префиксное совпадение (token.size() > 2) → сразу имя. Иначе edit_distance по видимым опциям, видимым алиасам (starts_with "--"), builtins {--help, --help-all}.
- **store(arg, value)** — std::visit по variant target: bool* → true; string* → choices непусты && value ∉ choices → ArgError "invalid choice ... (choose from 'a', 'b')"; иначе *ptr = value. vector<string>* → push_back. int*/double* → parse::number<T>(name, value, value); invalid_argument → ArgError "invalid int/float value".
- **check_groups(arg)** — по exclusive-группам, содержащим arg.name: другой член группы given → ArgError "not allowed with argument <other>".
- **parse_or_throw(argc, argv)** — unrecognized; next_pos = 0; only_positionals = false. По i ∈ [1, argc):
  - !only_positionals: "-h"/"--help" → throw HelpRequested{}; "--help-all" → HelpRequested{all = true}; "--" → only_positionals = true.
  - only_positionals || !is_option_token → positional: next_pos < size → *out = token, given = true; иначе unrecognized.
  - "--name=value": inline_value = substr(eq + 1); token.resize(eq). resolve_option; !arg → unrecognized.
  - forced (алиас с значением): inline_value → ArgError "ignored explicit argument"; иначе store(forced).
  - is_flag(arg): inline_value → ArgError "ignored explicit argument"; *bool = true.
  - inline_value → store(inline_value).
  - is_toggle && !aliased → take_next: i + 1 < argc && (accepts(argv[i+1]) → true; positional_accepts(argv[i+1]) → need_pos = (!has_positional_exclusive && next_pos < size) ? size − next_pos : 0; take_next = need_pos == 0 || count_remaining_positionals(i + 2) ≥ need_pos). take_next → store(argv[++i]); иначе store(*bare). count_remaining_positionals(start): по j: "--" → tail_pos; tail_pos || !is_option_token → ++rem; иначе resolve: !arg || forced || inline || is_flag → continue; toggle && !aliased → j + 1 < argc && accepts(argv[j+1]) → ++j; иначе !is_option_token(argv[j+1]) → ++j.
  - Иначе (обычная опция): missing_val = i + 1 ≥ argc || is_option_token(argv[i+1]) → ArgError "expected one argument"; store(argv[++i]).
  - check_groups(*arg); arg->given = true.
  - finish(unrecognized).
- **finish(unrecognized)** — required positional !given → ArgError "missing required positional argument: <metavar>". required options !given → "the following arguments are required: ...". unrecognized.empty() → return. Иначе список + hint: первый option-токен → suggest(name до '=') → " (did you mean X?)". ArgError "unrecognized arguments: ...".
- **parse(argc, argv)** — try parse_or_throw; HelpRequested → cout << help(all) + exit(0); ArgError → cerr << usage() << prog_ << ": error: " + what + exit(2).
- **given(name)** — lookup && given. **has_option(name)** — find != null. **canonical_name(name)** — alias без value → canonical; иначе имя. **is_flag_option(name)**. **is_repeatable_option(name)** — value_kind == string_list. **conflicts_with(name)** — другие члены exclusive-групп.
- **usage()** — "usage: " + prog_ + positional ("metavar" | "[metavar]") + " [options]" (если options непусты) + '\n'.
- **help(all)** — usage + description; "positional arguments:" (format_help_row); "options:" + "-h, --help"/"--help-all". По args_: advanced && !all → hidden++. секции (sections_ по индексу args_). left = алиасы без value (не "--") + ", " + (flag ? name : toggle ? name + " [metavar]" : name + " " + metavar) + value-алиасы. help_text + "(mutually exclusive with ...)" из conflicts_with (скрытые advanced-конфликты пропускаются если !all). hidden > 0 → "N advanced options hidden; run '<prog> --help-all' to list them."

### Свободные хелперы парсинга
- **default_kv_disk_dir()** — делегат seppia::default_kv_disk_dir().
- **parse_concurrency_list(spec) → vector<int>** — split ','; пусто → invalid_argument "--concurrency contains empty entry"; number<int> в [1, 256] иначе "entries must be in 1..256"; пустой список → "list is empty".
- **validate_effort_value(key, value)** — trim; пусто → ok; "off" → ok; ∈ text::k_effort_levels → ok; иначе fail "expected none, off, minimal, low, medium, high, xhigh, or max".
- **check_range(v, lo, hi, msg)** — !isfinite || вне [lo, hi] → invalid_argument(msg).

### add_engine_flags(ap, EngineFlags& f)
- positional MODEL "model checkpoint directory (Safetensors) or .gguf file" → f.model (не обязателен).
- секция "engine options": --quant "COMP=FMT[,...]" (repeatable; dense={auto,native,bf16,fp8,mxfp8,int8,int4}, exl3-dense={...}, drafter={int4,int8,bf16}, kv={...}, vision={auto,bf16,fp8,mxfp8,nvfp4,int8,int4}); --ctx "N|auto"; --drafter "{auto,...draft kinds}" (choices = auto + draft::k_kind_names); --spec (flag, shorthand --drafter dspark); exclusive {--drafter, --spec}; --drafter-path PATH; --suffix-corpus PATH; --vision toggle "auto|on|off|resident|dynamic|PATH" (bare "on"; accepts: one_of(auto,on,off,resident,dynamic,1,0,true,false); positional_accepts: не пусто, не '-', .gguf или существующий путь); alias --no-vision → --vision=off; --vision-path PATH; alias --mmproj; --embed-host toggle auto|on|off (bare on; is_tri_toggle_token); alias --no-embed-host; --kv-grow toggle on|off (bare on); alias --no-kv-grow; --kv-resident "auto|off|N"; --kv-host-budget "SIZE|auto|off"; --vram-budget "SIZE|auto"; --gpu-plan (flag); --kv-disk "off|auto|DIR"; alias --kv-disk-dir; --kv-disk-budget SIZE; advanced --kv-pool-tokens "N|off"; advanced --kv-pool-floor-tokens N; --device N (default 0).
- секция "advanced engine options" (все advanced_option/advanced_toggle/advanced_flag): --profile {gpu::k_preset_names}; --prefill-chunk N; --moe-host-budget SIZE|auto|off; --moe-host-mb (legacy); exclusive {--moe-host-budget, --moe-host-mb}; --spill-mode {k_spill_mode_names}; --lm-head-q6 (alias --no-lm-head-q6); --vram-reserve SIZE|off; --vram-reserve-mib (exclusive с --vram-reserve); --peer-gpus LIST; --plan-reclaim CARD:SIZE; --plan-reclaim-mib (exclusive); --min-confidence F (alias --drafter-min-confidence); --draft-tokens N [1,16] (alias --drafter-tokens); --draft-shortlist PATH (alias --drafter-shortlist); --draft-experts N (alias --drafter-experts); --draft-profile PATH (alias --drafter-profile); --prompt-skip toggle (default on; alias --no-prompt-skip); --ple-path PATH (alias --ple); --ple-io {k_ple_io_names}; --ple-cache auto|off|SIZE; --lora PATH[:SCALE] (repeatable); --extra-weights PATH (repeatable); --verify-pack (flag); --layer-policy SPEC; --quant-override-dir DIR; --ablate PATH; --steer PATH; --steer-scale F; --control-vector PATH[:SCALE][,...] (alias --control-vector-scaled); --control-vector-layer-range START:END; --min-park-tokens N; --max-batch auto|N; --checkpoint-slots auto|N; --cache-isolation {global,tenant,off}; --itl-target-ms N; --kv-idle-reclaim-ms MS; --multi-slot-spec toggle (alias --no-multi-slot-spec); --qcache-dir DIR; --qcache toggle (alias --no-qcache); --cuda-graphs toggle (alias --no-cuda-graphs); --strict-fastpath toggle (alias --no-strict-fastpath).

### build_engine_options(ap, EngineFlags& f, bool default_kv_disk) → Options
- opt = options_from_env(). f.model не пуст → opt.model_path.
- ap.given("--profile") → opt.preset = parse::named(k_preset_names).
- --quant: по каждому raw → split ','; часть "COMP=FMT": comp = lower(trim), '_' → '-'; fmt = lower(trim). dense: "native" → overrides.dense.reset() + dense_repack = native; "auto" → reset + auto_pick; иначе parse_dense → fail "unknown dense format"; dense_repack = (fp8 ? fp8 : native). exl3-dense → overrides.exl3_dense = named(k_exl3_dense_names). drafter/draft → overrides.draft = named(k_drafter_quant_names). kv → kv::parse или named(k_format_names). vision → gpu::parse_vision или fail. Иначе comp → fail "unknown component".
- --ctx → overrides.ctx = parse_ctx_limit(f.ctx). --prefill-chunk → overrides.prefill_chunk_tokens.
- --drafter: "auto" → overrides.drafter.reset(); иначе named(k_kind_names). Иначе f.spec → overrides.drafter = dspark.
- --drafter-path → opt.drafter.weights_path. --draft-shortlist → opt.drafter.shortlist_path. --suffix-corpus → opt.drafter.suffix_corpus_path. suffix_corpus && (drafter == none || (preset == none && !overrides.drafter)) → ArgError "--suffix-corpus needs a drafter...".
- --min-confidence → opt.drafter.min_confidence + explicit. --draft-tokens → max_tokens + explicit. --draft-experts → max_active_experts. --draft-profile → expert_profile_path.
- --prompt-skip → allow_prompt_skip = parse_toggle_bool. --embed-host → overrides.is_embed_host = parse_tri_toggle. --kv-grow → opt.kv_grow. --kv-resident → parse_kv_resident(mode, tokens).
- --vision → parse_vision_spec(vision_preference, vision_path). --vision-path: пусто → fail; given("--vision") && preference == off → ArgError "cannot be combined with --vision off"; vision_path = path; preference ∈ {auto_pick, off} → enabled.
- --ple-path → opt.ple_path. --ple-io → parse_ple_io. --ple-cache → parse_ple_cache.
- --extra-weights: пусто → fail; opt.extra_weights.push_back. f.verify_pack → opt.verify_pack = true.
- --lora: parse_scale_suffix → LoraAdapterSpec{id = stem(path) ?: path, path, scale, LoraMode::folded}.
- --layer-policy → validate_overrides_syntax + layer_policy_spec. --quant-override-dir → weight_overrides.quant_override_dir.
- --ablate → edit.ablation_path. --steer → edit.steer_path. --steer-scale → edit.steer_scale.
- --control-vector → edit.control_vectors.clear() + append_control_vectors по каждому. --control-vector-layer-range → parse_control_layer_range → control_layer_start/end.
- --kv-host-budget → parse_host_budget(f.kv_host_budget, opt.tier). --vram-budget → parse_vram_budget.
- --vram-reserve → require_unit_suffix(allow_off = true) + parse_vram_reserve; иначе --vram-reserve-mib → parse_vram_reserve.
- --moe-host-budget → require_unit_suffix(allow_off = true, allow_auto = true) + parse_moe_host; иначе --moe-host-mib.
- --spill-mode → named(k_spill_mode_names). --lm-head-q6 → parse_toggle_bool. --peer-gpus → parse_peer_gpus.
- --plan-reclaim → clear + parse_plan_reclaim по каждому (require_unit_suffix для части после ':'); иначе --plan-reclaim-mib.
- --kv-disk: trim; пусто → fail "empty directory"; off-token → kv_disk_disabled = true, tier.disk_dir/disk_budget reset; иначе disk_dir = (auto ? default_kv_disk_dir() : path). --kv-pool-tokens: off → reset; иначе number<int>. --kv-pool-floor-tokens → number<int>.
- default_kv_disk && !kv_disk_disabled && !disk_dir → disk_dir = default_kv_disk_dir().
- --kv-disk-budget: !disk_dir → ArgError "requires --kv-disk (or SEPPIA_KV_DISK_DIR)"; disk_budget_bytes = parse_disk_budget. disk_dir && !disk_budget → k_default_disk_budget_bytes.
- --min-park-tokens → tier.min_park_tokens. --max-batch: "auto" → max_batch_slots = 0; иначе number ∈ [1, 64] иначе fail "expected auto or 1..64".
- --checkpoint-slots → parse_checkpoint_slots. --cache-isolation → named(k_cache_isolation_names). isolation == off → проверки совместимости: --kv-host-budget не off → ArgError; --kv-disk не off → ArgError; --kv-disk-budget given → ArgError; --checkpoint-slots has_value && > 0 → ArgError.
- --itl-target-ms < 0 → fail "must be >= 0". --kv-idle-reclaim-ms < 0 → fail. --multi-slot-spec/--cuda-graphs/--strict-fastpath → parse_toggle_bool. --device → device_index.
- qcache: qc.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false); SEPPIA_QCACHE env → qc.enabled; qc.dir = qcache::default_dir(); --qcache-dir → dir; --qcache → enabled. qcache::configure(move(qc)).
- validate_options(opt); return opt.

### Флаги подкоманд (add_flags / check_flags)
- **add_flags(ap, BenchFlags&)** — add_engine_flags(ap, f.engine); секция "bench options": --suite SUITE (v3 default/all/smoke/short/code/agent/long); --bench-dir DIR (llm-serving-bench v3.3 JSONL); --limit N (0 = all); --lengths LIST (4096,32768 или 4K,32K); --repeat-long N (> 32K, default 1); --json PATH; --tokens N (default 512); --runs N (default 3); --effort LEVEL; --temperature F (default 0.0); --concurrency LIST; --requests N (default C); --mixed-prefill (flag); --par-test (flag).
  **check_flags(f)** — tokens/runs/repeat_long > 0; limit/requests ≥ 0; temperature ∈ [0, 2]; validate_effort_value; concurrency непуст → parse_concurrency_list; mixed_prefill && concurrency.empty() → invalid_argument "--mixed-prefill requires --concurrency".
- **add_flags(ap, ValidateFlags&)** — add_engine_flags; секция "validate options": --golden DIR (manifest.json); --cases SUBSTR; --prompts FILE; --record-logits PATH; --compare-logits PATH; --verify-path FILE; --decode-steps N (default 8); --gen-tokens N; --effort; --temperature; --json PATH; --generate (flag); --path N; --tie-margin X (default 0.5); --max-gap-rate R; --max-kl X (default 0.25); --max-mean-kl X (default 0.01); --min-top1 F (default 0.95); exclusive {--record-logits, --compare-logits, --verify-path, --gen-tokens, --generate, --path}.
  **check_flags(ap, f)** — decode_steps ≥ 0; --gen-tokens > 0; --path > 0; temperature ∈ [0, 2]; effort; tie_margin ≥ 0 (check_nonneg); max_gap_rate (если given) ≥ 0; max_kl ≥ 0; max_mean_kl ≥ 0; min_top1 ∈ [0, 1].
- **add_flags(ap, WarmupFlags&)** — add_engine_flags; секция "warmup options": --preset NAME {opencode, opencode-build, opencode-plan, none}; --messages FILE (OpenAI request JSON); exclusive {--preset, --messages}; --effort LEVEL; --dry-run (flag).
  **check_flags(ap, f, opt)** — opt.model_path пуст → "MODEL is required"; effort; --kv-disk off → "--kv-disk off is not valid for warmup".
- **add_flags(ap, DoctorFlags&)** — positional MODEL (опционально); --device N (default 0); --json (flag). **check_flags(f)** — device ≥ 0.
- **add_flags(ap, PplFlags&)** — add_engine_flags; секция "ppl options": --corpus FILE (JSON-корпус или текст); alias --file; --out PATH; alias --json; --window N (default: model --ctx); --stride N (default window/2); --max-tokens N (0 = unlimited); --prefill-eval S; --prefill-tail N; exclusive {--prefill-eval, --prefill-tail}; --domains SUBSTR; --add-bos (flag); --special (flag).
  **check_flags(f, opt, gpu_plan)** — model_path пуст || (!gpu_plan && corpus пуст) → "MODEL and --corpus FILE are required"; window/stride/max_tokens ≥ 0; prefill_eval_stride/prefill_tail_tokens ≥ 0 && не оба > 0.
- **add_flags(ap, SuffixBuildFlags&)** — positional MODEL (обязателен, "model directory or GGUF path (for tokenizer)"); --out PATH (required); alias -o; --from SOURCE (opencode/claude/auto, repeatable); --since DURATION (default 90d); --input PATH (repeatable); --include-tools (flag, nullptr out); --no-tools (flag); exclusive {--include-tools, --no-tools}; --include-thinking (flag); --max-tokens N (default 16M); --stats (flag).
  **check_flags(f)** — sources: только opencode/claude/auto.
- **add_flags(ap, PlanFlags&)** — add_engine_flags; --json (flag, as_json).

### Реестр команд
- **make_command_schema<FlagsT>(id, name, desc) → CommandSchema** (анонимный неймспейс) — storage = make_unique<FlagsStorage>(in_place_type<FlagsT>); ap = ArgParser("seppia " + name, desc); add_flags(ap, get<FlagsT>(*storage)); return CommandSchema{id, name, desc, move(storage), move(ap)}.
- **all_command_schemas() → vector<CommandSchema>** — reserve(k_command_count); по порядку: serve ("OpenAI-compatible HTTP/SSE server and offline seppia chat UI."), bench ("End-to-end llm-serving-bench v3.3 and throughput benchmark."), ppl ("Compute exact teacher-forced cross-entropy NLL and perplexity via LogitsSession."), validate ("Verify logits, greedy generation, and speculative invariance."), warmup ("Park an agent prompt prefix in the NVMe KV cache for instant TTFT."), suffix_build ("Build read-only mmap Tier-2 suffix corpus cache (.bin)"), doctor ("Check build metadata, GPU, model sidecars, KV disk cache, and suffix corpora."), plan ("Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only).").

## src/cli/args.h (444 строки)

Публичный заголовок CLI-парсера: ArgParser, структуры флагов всех подкоманд, реестр команд. Неймспейс seppia::cli. Зависит от seppia/engine.h, seppia/types.h, text/grammar.h.

### Константы и исключения
- k_version = seppia::k_version (inline constexpr string_view).
- **ArgError : std::invalid_argument** — конструирующий using.
- **HelpRequested : std::exception** — {bool all = false}; what() = "help".

### class ArgParser
- Target = variant<bool*, string*, vector<string>*, int*, double*>; Accepts = function<bool(string_view)>.
- **ValueKind : uint8_t** — {flag = 0, string, string_list, integer, floating}.
- **Option** — {name, metavar, help, target, choices, required = false, given = false, advanced = false, bare (optional<string>), accepts, positional_accepts}; value_kind() — по variant; is_toggle() — bare.has_value().
- **Alias** — {name, canonical, value (optional<string>)}.
- **Positional** — {metavar, help, out (string*), required, given}.
- **ExclusiveGroup** — {names}.
- Методы регистрации: positional(metavar, help, out, required = false); section(heading); flag(name, help, out); option × 4 перегрузки (string*/vector<string>*/int*/double*, choices, required); toggle(name, metavar, help, out, bare, accepts, positional_accepts = {}); advanced_flag; advanced_toggle (inline: toggle + advanced = true); advanced_option<A...> (template: option + advanced = true); alias(alias, name, value = nullopt); exclusive(names); positional_exclusive(names).
- Разбор: parse_or_throw(argc, argv); parse(argc, argv); given(name); has_option(name); canonical_name(name); is_flag_option(name); is_repeatable_option(name); conflicts_with(name); usage(); help(all = false); suggest(token).
- Доступ: prog(); description(); options() → span<const Option>; aliases(); positionals(); exclusive_groups(); positional_exclusives() → span<const string>.
- Приватное: ResolvedOption{arg, forced (optional<string>), aliased}; is_flag(arg); add_option; lookup; find × 2; find_alias; resolve_option; store; check_groups; finish(unrecognized). Поля: prog_; description_; positionals_; args_; aliases_; sections_ (vector<pair<size_t, string>> — индекс в args_ + заголовок); groups_; positional_exclusive_.

### Структуры флагов
- **EngineFlags** — model; profile = "auto"; quant (vector); ctx; prefill_chunk = 0; drafter; spec = false; drafter_path; draft_shortlist; suffix_corpus; min_confidence = 0.8; draft_tokens = 7; draft_experts = 0; draft_profile; prompt_skip; embed_host; kv_grow; kv_resident; vision; vision_path; ple_path; ple_io; ple_cache; extra_weights (vector); verify_pack = false; lora (vector); layer_policy; quant_override_dir; ablate; steer; steer_scale = 1.0; control_vector (vector); control_layer_range; kv_host_budget; kv_pool_tokens; kv_pool_floor_tokens; vram_budget; vram_reserve; vram_reserve_mib; moe_host_budget; moe_host_mb; spill_mode; lm_head_q6; peer_gpus; plan_reclaim/plan_reclaim_mib (vector); gpu_plan = false; kv_disk; kv_disk_budget; min_park_tokens = 256; max_batch; checkpoint_slots; cache_isolation; itl_target_ms = 0; kv_idle_reclaim_ms = 60000; multi_slot_spec; qcache_dir; qcache; cuda_graphs; strict_fastpath; device = 0.
- **ServeFlags** — engine; host = "127.0.0.1"; listen; admin_host = "127.0.0.1"; model_id; models (vector); models_config; models_preset; model_cache; log_level = "INFO"; structured_outputs_opt = "on"; thinking_loop_guard_opt = "off"; default_effort; thinking_close_note = text::k_default_thinking_close_note; thinking_loop_note = text::k_default_thinking_loop_note; api_key; api_key_file; admin_api_key; admin_api_key_file; lora_dir; log_format = "text"; lang = "en"; cors_origin = "*"; port = 8003; admin_port = 0; stats_history = 240; rpm_limit = 0; tpm_limit = 0; max_queue = 64; max_connections = 1024; max_loaded_models = 1; queue_timeout_s = 60.0; drain_timeout_s = 30.0; max_model_len = 0; thinking_answer_reserve_tokens = 512; thinking_max_tokens = 0; image_max_tokens = 4096; max_images = 16; max_image_tokens = 32768; temperature = −1.0; top_p = −1.0; top_k = −1; min_p = 0.0; presence_penalty = 0.0; frequency_penalty = 0.0; repeat_penalty = 1.0; repeat_last_n = 0; banner = "on"; hud = false; zdr = false; unsafe_admin_no_auth = false.
- **BenchFlags** — engine; tokens = 512; runs = 3; repeat_long = 1; limit = 0; temperature = 0.0; effort; suite_spec = "v3"; bench_dir; lengths_spec; concurrency; requests = 0; mixed_prefill = false; par_test = false; json_out.
- **ValidateFlags** — engine; golden = "tests/golden/model"; cases_filter; prompts_path; record_logits_path; compare_logits_path; verify_path_file; json_out; effort; decode_steps = 8; gen_tokens = 0; temperature = 0.0; generate_mode = false; path_tokens = 0; tie_margin = 0.5; max_gap_rate = −1.0; max_kl = 0.25; max_mean_kl = 0.01; min_top1 = 0.95.
- **WarmupFlags** — engine; preset = "opencode"; messages; effort; dry_run = false.
- **DoctorFlags** — model; device = 0; json_out = false.
- **PplFlags** — engine; corpus_path; out_path; domains_filter; window = 0; stride = 0; max_tokens = 0; prefill_eval_stride = 0; prefill_tail_tokens = 0; add_bos = false; allow_special = false.
- **SuffixBuildFlags** — model; out_path; inputs/sources (vector); since = "90d"; max_tokens = "16M"; no_tools = false; thinking = false; stats = false.
- **PlanFlags** — engine; as_json = false.

### CommandId и CommandSchema
- **CommandId : uint8_t** — {serve = 0, bench, ppl, validate, warmup, suffix_build, doctor, plan}. k_command_count = plan + 1 = 8.
- **CommandSchema** — FlagsStorage = variant<ServeFlags, BenchFlags, PplFlags, ValidateFlags, WarmupFlags, SuffixBuildFlags, DoctorFlags, PlanFlags>; {id = serve, name (string_view), description (string_view), storage (unique_ptr<FlagsStorage>), parser (ArgParser)}.

### Свободные функции (объявления)
- is_toggle_token(value); parse_toggle_bool(key, value); parse_model_cache_bytes(spec) → size_t; parse_concurrency_list(spec) → vector<int>; validate_effort_value(key, value); check_range(v, lo, hi, msg); default_kv_disk_dir() → path; add_engine_flags(ap, flags); build_engine_options(ap, flags, default_kv_disk = false) → Options.
- **ServeEnvConfig** — {api_key, admin_api_key, resolved_lang}. add_flags(ap, ServeFlags&); resolve_serve_env(ap, flags) → ServeEnvConfig; check_flags(ap, ServeFlags&, max_single_image_tokens); parse_thinking_loop_guard(value) → int; parse_listen_addr(addr) → pair<string, int>.
- add_flags/check_flags для BenchFlags (check_flags(f)), ValidateFlags (check_flags(ap, f)), WarmupFlags (check_flags(ap, f, opt)), DoctorFlags (check_flags(f)), PplFlags (check_flags(f, opt, gpu_plan)), SuffixBuildFlags (check_flags(f)), PlanFlags (только add_flags).
- **all_command_schemas() → vector<CommandSchema>**.

## src/cli/banner.cpp (201 строка)

Баннер готового сервера seppia (CLI-строка). Неймспейс seppia::cli. Зависит от cli/banner.h, cli/args.h, cli/sfumato_ui.h, core/check.h, core/os.h, core/parse.h, seppia/draft.h, seppia/kv.h.

### Анонимный неймспейс
- k_label_width = 9.
- **elide_ascii(text, cells)** — text.size() ≤ cells → как есть; иначе resize(cells > 3 ? cells − 3 : 0) + "...".
- **residency_label(stats)** — total_layers ≤ 0 → embed_on_host ? "embed host" : "". is_spilled = spill.is_active || resident_layers < total_layers. shown_layers = is_spilled ? clamp(resident, 0, total − 1) : clamp(resident, 0, total). out = is_spilled ? "spilled (" : "resident ("; shown/total; is_spilled → " VRAM"; embed_on_host → ", embed host"; ")".
- **drafter_label(stats, is_tty)** — drafter_label не пуст → parse::normalize_display_glyphs(label, is_tty). Иначе по stats.drafter: dspark → "DSpark drafter"; dflash2 → "DFlash2 drafter"; mtp → "MTP drafter"; suffix → "Suffix drafter"; hybrid → "DSpark + Suffix drafter"; none → drafter_is_auto ? "off" : "off (user)". SEPPIA_UNREACHABLE().
- **parking_label(parking)** — host.has_value() && budget > 0 → "parking " + format_gb(budget) + (disk.has_value() && disk budget > 0 ? " + disk" : ""). Иначе disk budget > 0 → "parking disk " + format_gb. Иначе "parking off".
- **pad_label(label)** — добивка пробелами до k_label_width.

### Публичные функции
- **banner_uses_colour(is_tty)** — is_tty && env NO_COLOR пуст.
- **format_banner(stats, url, is_tty) → string** — sep = is_tty ? " · " (0xC2 0xB7) : " | ". ready_buf = "%.1f s" (ready_s). per_layer_dense = dense_summary содержит ':'. raw_dense = (dense_summary.empty() || (per_layer_dense && !precision_name.empty())) ? strip_kv_token(precision_name) : ascii_upper(dense_summary). dense_label = elide_ascii(raw_dense, 36). kv_label = kv::name_of(kv_format).
  - model_val = model_id; dense_label не пуст → + sep + dense_label; + sep + "kv " + kv_label; res_label не пуст → + sep + res_label.
  - gpu_val = short_gpu_name(gpu_name). gpu_spec: gpu_cc > 0 → "sm_" + cc + (has_sm120a && cc == 120 ? 'a' : ""); vram_total > 0 → (gpu_spec не пуст ? ", ") + format_gb(vram) + (bw не пуст ? sep + bw : ""); иначе bw не пуст → (gpu_spec не пуст ? ", ") + bw. gpu_spec не пуст → gpu_val += " (" + gpu_spec + ")". gpu_val += sep + format_commas(max_ctx_tokens) + " tok".
  - fields (до 5): model; gpu; drafter = drafter_label + sep + parking_label; url не пуст → listen; license = "BUSL-1.1 (free < $1M)" + sep + "enterprise@scrapegraphai.com".
  - Вывод: bayer_row(0, is_tty); is_tty → palette::bone_bold + "sfumato · seppia v" + k_version + reset + "  " + smoke400 + "ready in " + ready_buf + reset; иначе plain. '\n'. По полям: bayer_row(i + 1); is_tty → smoke500 lbl + reset + "  " + (license ? smoke400 : bone100) + value + reset; иначе plain. '\n'.
- **print_banner(stats, url, is_tty)** — fwrite(format_banner(stats, url, banner_uses_colour(is_tty))) в stdout + fflush.

## src/cli/banner.h (14 строк)

`#pragma once`; include seppia/engine.h. Неймспейс seppia::cli.
- **bool banner_uses_colour(bool is_tty) noexcept**.
- **std::string format_banner(const LiveStats& stats, std::string_view url, bool is_tty)** — rvalue-возврат строки баннера.
- **void print_banner(const LiveStats& stats, std::string_view url, bool is_tty)** — печать в stdout.

## src/cli/bench.cpp (363 строки)

Команда `seppia bench`: сквозной throughput-бенчмарк (smoke/concurrent/suite). Неймспейс seppia::cli. Зависит от cli/args.h, cli/bench_suite.h, cli/commands.h, core/os.h, core/parse.h, seppia/engine.h, models/common/registry.h, text/chat.h, nlohmann/json.

### Анонимный неймспейс
- k_bench_prompts = {("chat", "Explain how a hash map handles collisions, with a short Python example."), ("code", "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests.")}.
- **warmup_engine(engine, fmt, effort, long_item)** — stop = fmt.stop_ids(); chat_opts.reasoning_effort = effort (если не пуст); greedy temperature = 0. hi-prompt → engine.generate(Prompt{ids}, 8, greedy, stop, always-true). long_item && max_ctx ≥ 4096 → p = bench::long_item, 12000; probe-рендер; probe.ids.size() + 8 < max_ctx → generate(8).
- **run_smoke(engine, fmt, tokens, runs, temperature, effort, json_out) → int** — по k_bench_prompts: render messages; runs раз: sampling{temperature, seed = r}; generate с Collecting-колбэком; tok_s = decode_s > 0 ? max(0, generated − 1)/decode_s : 0; rates.push_back. r == 0 → обрезать out_ids до 120 + printf "--- <name>: <decode_lossy>". med = bench::median(rates). entry: decode_tok_s = med; runs = rates; last.spec_rounds > 0 → spec{rounds, accepted_tokens, tokens_per_verify = (accepted + rounds)/rounds}. report[name] = entry. printf "<name>: decode %.1f tok/s" + (spec ? ", %.2f tok/verify"). json_out не пуст → bench::write_json; иначе dump в stdout. return 0.
- **run_concurrent_bench(engine, fmt, f) → int** — base_prompts[4] (B-tree indexes; C++20 ring buffer; TCP vs QUIC HTTP/3; memory bandwidth LLM decode). mixed_prefill && rendered.size() == 3 → k-й промпт += 24× " Add concrete engineering details and edge cases." (удлинение для staggered prefill). render все.
  - f.par_test → ref_outs (greedy, последовательно); затем par_outs (4 потока параллельно); join; mismatches: par != ref → fprintf "par-test mismatch on prompt %zu at tok %zu (ref=%d, par=%d; len %zu vs %zu)" (первый отличающийся токен). printf "par-test: %zu prompts, %d mismatches". mismatches > 0 → return 1. concurrency пуст → return 0.
  - levels = parse_concurrency_list(f.concurrency). По conc: total_reqs = requests > 0 ? max(requests, conc) : conc; atomic next_req; req_stats[total_reqs]; wall_t0; conc потоков: idx = next_req.fetch_add; idx ≥ total → break; sampling{temperature, seed = idx + 1}; ids = rendered[(idx + w) % size]; generate → req_stats[idx]. Исключение → first_err (mutex). join; rethrow. wall_s; total_gen/total_spec_rounds/total_spec_acc/ttfts (ms). agg_tok_s = total_gen/wall_s. conc == 1 → c1_tok_s. scaling = c1 > 0 ? agg/c1 : 1. ttft_med = median(ttfts). printf "C=%-2d reqs=%-3d wall=%.2fs agg=%.1f tok/s (%.2fx) ttft_med=%.1fms spec_rounds=%lld". report["C=<conc>"] = {concurrency, requests, wall_s, generated_tokens, agg_tok_s, scaling, ttft_med_ms, spec_rounds, spec_accepted_tokens}. json_out → write_json. return 0.

### bench(argc, argv) → int
- BenchFlags f; ap = ArgParser("seppia bench", "End-to-end llm-serving-bench v3.3 and throughput benchmark."); add_flags(ap, f); ap.parse(argc, argv).
- check_flags(f) → invalid_argument → cerr "seppia bench: error: ..." + return 2.
- try: mask = bench::parse_suite(f.suite_spec); windows = bench::parse_lengths(f.lengths_spec); options = build_engine_options(ap, f.engine). model_path пуст → usage + "MODEL path is required" + return 2.
- f.engine.gpu_plan → return run_gpu_plan_dry_run(options, !json_out.empty(), json_out path).
- run_conc = !concurrency.empty() || par_test. !mask.smoke && !run_conc → resolved_dir = bench::ensure_suite(bench_dir, mask); suite_data = bench::load_suite(resolved_dir, mask).
- t0; engine = open_engine(options); load_s; live = engine->live_stats(); printf "load+capture %.1fs, GPU %.2f GB (%s, ctx=%d, max_slots=%d)" (vram_used/1e9).
- fmt = models::load_chat_format(model_path). run_conc → run_concurrent_bench. mask.smoke → run_smoke(tokens, runs, temperature, effort, json_out).
- warmup_long = long_items.empty() ? null : &long_items[0]; warmup_engine(effort, mask.run_long ? warmup_long : null).
- RunConfig cfg{temperature, effort, limit, max_tokens_override = ap.given("--tokens") ? tokens : 0, runs, repeat_long, windows}.
- SuiteReport report{model_id = engine->model_id(), gpu_name, max_ctx_tokens, bench_dir = resolved_dir}. mask.run_short || run_code → combined = short_prompts + code_prompts → report.short_result = bench::run_short. mask.run_agent → report.agent_result = run_agent(agent_sessions). mask.run_long && !long_items.empty() → report.long_result = run_long(long_items[0]).
- bench::print_report(report); json_out → write_json(report_json(report)). return 0.
- catch (exception) → fprintf "seppia bench: %s" + return 1.

## src/cli/commands.h (20 строк)

`#pragma once`; include seppia/engine.h, filesystem. Неймспейс seppia::cli. Точки входа подкоманд:
- **int serve(int argc, char** argv)**; **int bench(...)**; **int ppl(...)**; **int validate(...)**; **int warmup(...)**; **int suffix_build(...)**; **int doctor(...)**; **int plan(...)**.
- **int run_gpu_plan_dry_run(const Options& options, bool as_json = false, const std::filesystem::path& json_out_path = {})** — dry-run план памяти GPU/RAM/NVMe без загрузки весов.

## src/cli/bench_suite.cpp (846 строк)

Реализация bench-сюитов llm-serving-bench v3.3: скачивание/кэш JSONL, парсинг suite/lengths, прогон short/code/agent/long, отчёты (текст + JSON). Неймспейс seppia::bench. Зависит от cli/bench_suite.h, core/os.h, core/json.h; Windows: windows.h; POSIX: sys/wait.h, unistd.h.

### Анонимный неймспейс
- **parse_positive_int(sv, ctx)** — parse::number<int>; ≤ 0 → fail "must be a positive integer".
- **percentile_90(xs)** — sort; idx = min(size − 1, 0.9·size); xs[idx].
- **mean_of(xs)** / **stddev_of(xs)** — выборочное стандартное отклонение (n − 1); < 2 → 0.
- **weighted_decode_tok_s(decode_tokens, decode_s)** — tokens > 0 && s > 0 → tokens/s; иначе 0.
- **avg_tpv(accepted, rounds)** — rounds > 0 → (accepted + rounds)/rounds; иначе 0.
- **file_ready(path)** — exists && regular_file && file_size > 0 (error_code).
- **required_files(mask)** — run_short → "short.jsonl"; run_code → "code.jsonl"; run_agent → "agent.jsonl"; run_long → "long.jsonl".
- **all_ready(dir, files)** — all_of file_ready(dir/f).
- **_WIN32**: utf8_to_wide (MultiByteToWideChar CP_UTF8); quote_win_arg (кавычки + эскейп \ и ").
- **download_curl(url, dst)** — _WIN32: CreateProcessW(curl.exe -fsSL --retry 3 -o dst url) + WaitForSingleObject + код выхода ≠ 0 → runtime_error "failed to download ... (curl.exe exit N; check network or pass --bench-dir)". POSIX: fork + execvp("curl", ...) + waitpid (EINTR-цикл); WIFEXITED && WEXITSTATUS != 0 → runtime_error.
- **PromptRun** — {GenerateStats stats; std::string text}.
- **run_rendered(engine, fmt, rendered, max_tokens, cfg, seed) → PromptRun** — cap = max_tokens_override > 0 ? override : max_tokens. sampling{temperature, seed}. out_ids через engine.generate(Prompt{rendered.ids}, cap, sampling, stop, collect). comp = fmt.parse(out_ids, rendered.prefill_ids); text = comp.content; пусто && out_ids не пуст → tokenizer().decode_lossy(out_ids). return {stats, text}.
- **run_messages(engine, fmt, messages, max_tokens, cfg, seed)** — chat_opts.reasoning_effort = cfg.effort; rendered = fmt.render(messages, {}, chat_opts); run_rendered.
- **read_jsonl<JsonT>(path, on_row)** — ifstream; строки: trim пусто → skip; on_row(parse::json_checked<JsonT>(line)). Открытие не удалось → runtime_error "cannot open benchmark file".
- **read_short_file(path)** — по строкам: {id (value, ""), category (at), prompt (at), max_tokens (value, 256)}.
- **read_agent_file(path)** — {id, max_tokens (256), messages: [{role, content}]}.
- **read_long_file(path)** — ordered_json: {id, domain, question (at), answer (value ""), context (at), max_tokens (256), choices: items → (k, v)}; sort choices по key.
- **format_tpv(spec_rounds, avg_tpv)** — rounds ≤ 0 → "-"; иначе "%.2f".
- **calibrate_tok_per_char(fmt, item, effort)** — count_tokens(chars): long_prompt(item, chars) → render → ids.size(). hi_chars = min(context.size(), 12000); lo_chars = min(context.size(), 4000). hi > lo → diff = count(hi) − count(lo); diff > 0 → diff/(hi − lo). Иначе 0.3.
- **format_window_label(tokens)** — совпадение с k_default_windows → label; иначе to_string(tokens).

### Публичные функции
- **cache_dir(explicit_dir)** — explicit непуст → explicit. env LLM_SERVING_BENCH_CACHE непуст → путь. home пуст → runtime_error "HOME is not set; pass --bench-dir or set LLM_SERVING_BENCH_CACHE". Иначе home/.cache/llm-serving-bench.
- **ensure_suite(explicit_dir, mask = {false,true,true,true,true}, downloader = {}) → path** — files = required_files(mask); dir = cache_dir; files.empty() → dir. explicit пуст && env пуст && !all_ready(dir) → cwd all_ready? → cwd. create_directories(dir). fetch = downloader ?: download_curl. По name: dst = dir/name; file_ready → skip. tmp = dir/(name + ".part." + pid). url = k_base_url + "/" + name. remove(tmp); fetch(url, tmp); !file_ready(tmp) → throw "downloaded empty file"; atomic_replace(tmp, dst, true); catch → remove(tmp); throw. return dir.
- **parse_suite(spec) → SuiteMask** — lower = ascii_lower(trim). пусто/"v3"/"all" → {false, true, true, true, true}. "smoke" → {true, false×4}. Иначе по частям split(','): "short"/"code"/"agent"/"long" → флаг; "v3"/"all" → все 4; иначе invalid_argument "unknown suite '<part>' (choose from v3, all, smoke, short, code, agent, long)". Все false → "empty --suite specification".
- **parse_lengths(spec) → vector<WindowSpec>** — пусто → все k_default_windows. По частям: up = ascii_upper(part); совпадение с label → WindowSpec{label, tok}. Иначе up.size() > 1 && back == 'K' → k = positive_int(up[0..n)); k > 2097151 → "value overflow"; WindowSpec{up, k·1024}. Иначе tokens = positive_int(part); WindowSpec{format_window_label(tokens), tokens}. Пусто → "empty --lengths specification".
- **load_suite(dir, mask)** — run_short → read_short_file(dir/"short.jsonl"); run_code → "code.jsonl"; run_agent → read_agent_file("agent.jsonl"); run_long → read_long_file("long.jsonl").
- **long_prompt(item, budget_chars) → string** — ctx = item.context; budget > 0 && ctx.size() > budget → half = budget/2; ctx = ctx[0..half) + ctx[end−half..end) (голова+хвост). choices: "\n(" + k + ") " + v. Возврат: "Please read the following text and answer the question below.\n\n<text>\n" + ctx + "\n</text>\n\nWhat is the correct answer to this question: " + question + "\nChoices:" + choices + "\n\nFormat your response as follows: \"The correct answer is (insert answer here)\"."
- **parse_answer(text) → string** — k_prefix = "correct answer is "; pos = find; npos → "". i = pos + len; text[i] == '(' → ++i. text[i] ∈ 'A'..'D' → строка из 1 символа; иначе "".
- **run_short(engine, fmt, prompts, cfg) → ShortResult** — by_cat: unordered_map category → vector<const ShortPrompt*>; order: первый порядок появления; limit ≤ 0 || size < limit → push. По категориям: по промптам msgs = [{user, prompt}]; run = run_messages(max_tokens, cfg, seed = idx); ttft_ms = ttft_s·1000; generated > 1 && decode_s > 0 → dec_tokens += generated − 1; dec_s += decode_s; rounds/accepted += spec. ShortCategoryStats{category, prompt_count, decode_tok_s = weighted, avg_tokens_per_verify = avg_tpv, ttft_median_ms = median, ttft_p90_ms = percentile_90, spec_rounds, spec_accepted_tokens}. printf "%-18s %3d prompts  decode %6.1f tok/s" + (spec ? "  %4.2f tok/verify") + "  TTFT %6.1f ms\n". Итог: decode_tok_s/avg_tpv/median/p90 по всем.
- **run_agent(engine, fmt, sessions, cfg) → AgentResult** — n_sessions = limit > 0 ? min(size, limit) : size. По сессиям: prefix = массив messages до текущего; по каждому user-сообщению: run = run_messages(prefix, max_tokens, seed = si·64 + user_turn). user_turn == 0 → first_ttfts; иначе followup_ttfts + prompt_tokens/reused_tokens. dec_tokens/dec_s/spec accumulation; turn_count++; user_turn++. followup_reused_ratio = prompt_tokens > 0 ? reused/prompt : 0. printf "agent sessions     %d turns  decode %6.1f tok/s  follow-up TTFT %6.1f ms  reuse %.1f%%\n".
- **run_long(engine, fmt, item, cfg) → LongResult** — windows = cfg.windows.empty() ? parse_lengths({}) : cfg.windows. max_ctx; tok_per_char = calibrate_tok_per_char; corpus_chars; ran_full_corpus = false; full_corpus_tokens = 0. По окнам: w.tokens ≤ 0 || (max_ctx > 0 && > max_ctx) → fitted = false, status = "does not fit". target_prompt = w.tokens > 2048 ? w.tokens − 2048 : w.tokens/2. budget_chars = max(1, lround(target_prompt/tok_per_char)). exceeds_corpus = corpus_chars > 0 && budget_chars ≥ corpus_chars. exceeds && ran_full_corpus → status = "exceeds corpus (<N> tok)". exceeds (первый раз) → warning в stderr "window <label> (<N> target tokens) exceeds loaded long corpus; running full corpus once...". n_runs = w.tokens ≤ 32768 ? max(1, cfg.runs) : max(1, min(cfg.runs, cfg.repeat_long)).
  - По r < n_runs: tag = "[run r+1 of n]\n"; content = tag + long_prompt(budget_chars). render msgs_a. max_ctx > 0 && ids.size() + 2 > max_ctx → scaled = budget·max(1, max_ctx − 512)/ids.size(); budget_chars = max(1, scaled); пересчёт content/rendered. ra = run_rendered(item.max_tokens, cfg, seed = r). r == 0 → ws.prompt_tokens; ws.answer = parse_answer(ra.text); correct = (answer == item.answer) если оба не пусты. prefill_s > 0 → prefills.push_back(prompt_tokens/prefill_s). ttfts.push_back(ttft·1000). peak_vram = max(peak, live_stats().vram_used_bytes).
  - Follow-up: msgs_b = [user content, assistant ra.text, user "Explain your answer step by step."]; render; max_ctx ≤ 0 || ids + 2 ≤ max_ctx → rb = run_rendered(seed = r + 100); decode_s > 0 && generated > 1 → decodes.push_back((generated − 1)/decode_s); f_ttfts.push_back(ttft·1000); peak_vram max.
  - exceeds → ran_full_corpus = true; full_corpus_tokens = ws.prompt_tokens. fitted = true; status = "ok"; runs = n_runs; prefill_tok_s/prefill_std/ttft_ms/decode_at_depth_tok_s/decode_std/followup_ttft_ms = mean/stddev; peak_vram_mib = peak/1048576. printf "long %-6s %6d tok  prefill %7.1f tok/s  decode@depth %6.1f tok/s  VRAM %.0f MiB\n". Исключение → fitted = false; status = "failed: <what>".
- **median(values)** — пусто → 0; sort; чётное n → полусумма средних; нечётное → values[n/2].
- **write_json(path, doc)** — parent → create_directories; ofstream; не открылся → runtime_error "cannot write <path>"; doc.dump(2) + '\n'.
- **print_report(report)** — заголовок "llm-serving-bench v3.3  model=...  gpu=...  ctx=...". short_result → markdown-таблица "| set | prompts | decode tok/s | tok/verify | TTFT ms (med / p90) |" по категориям + "all short+code". agent_result → таблица agent (sessions/turns, decode, tpv, follow-up TTFT, prefix reuse %). long_result → таблица окон: !fitted → "| label | - | - | status | - | - | - | - |"; иначе prompt_tokens/runs/prefill ± std/ttft/decode ± std/VRAM/answer + verdict (" ok"/" wrong"/"").
- **report_json(report) → ordered_json** — bench = "llm-serving-bench v3.3"; model_id/gpu_name/max_ctx_tokens; bench_dir. short → {categories: {cat: {prompt_count, decode_tok_s, ttft_median_ms, ttft_p90_ms, avg_tokens_per_verify?}}, total_prompts, decode_tok_s, ttft_median_ms, ttft_p90_ms, avg_tokens_per_verify?}. agent → {session_count, turn_count, followup_count, decode_tok_s, first_ttft_median_ms, followup_ttft_median_ms, followup_reused_ratio, avg_tokens_per_verify?}. long → {label: status (!fitted) | {target_tokens, prompt_tokens, runs, prefill_tok_s, prefill_std, ttft_ms, decode_at_depth_tok_s, decode_std, followup_ttft_ms, peak_vram_mib, answer?, correct?}}.

## src/cli/bench_suite.h (182 строки)

Заголовок bench-сюитов. Неймспейс seppia::bench. Зависит от seppia/engine.h, text/chat.h, nlohmann/json.

### Константы и типы
- k_suite_version = "v3.3"; k_base_url = "https://huggingface.co/datasets/Francesco/llm-serving-bench/resolve/v3.3".
- **WindowSpec** — {label (string), tokens (int)}.
- **k_default_windows** — array<pair<sv, int>, 6>: {4K, 4096}, {8K, 8192}, {16K, 16384}, {32K, 32768}, {224K, 229376}, {512K, 512000}.
- **SuiteMask** — {smoke, run_short, run_code, run_agent, run_long} (bool).
- **ShortPrompt** — {id, category, prompt, max_tokens = 256}.
- **AgentMessage** — {role, content}. **AgentSession** — {id, messages, max_tokens = 256}.
- **LongItem** — {id, domain, question, choices (vector<pair<string,string>>), answer, context, max_tokens = 256}.
- **SuiteData** — {short_prompts, code_prompts, agent_sessions, long_items}.
- **RunConfig** — {temperature = 0.0, effort, limit = 0, max_tokens_override = 0, runs = 3, repeat_long = 1, windows}.
- **ShortCategoryStats** — {category, prompt_count, decode_tok_s, avg_tokens_per_verify, ttft_median_ms, ttft_p90_ms, spec_rounds (long), spec_accepted_tokens (long)}.
- **ShortResult** — {categories, total_prompts, decode_tok_s, avg_tokens_per_verify, ttft_median_ms, ttft_p90_ms, spec_rounds, spec_accepted_tokens}.
- **AgentResult** — {session_count, turn_count, followup_count, decode_tok_s, avg_tokens_per_verify, first_ttft_median_ms, followup_ttft_median_ms, followup_reused_ratio, spec_rounds, spec_accepted_tokens}.
- **LongWindowStats** — {label, target_tokens, fitted, status, prompt_tokens, runs, prefill_tok_s, prefill_std, ttft_ms, decode_at_depth_tok_s, decode_std, followup_ttft_ms, peak_vram_mib, answer, correct (optional<bool>)}.
- **LongResult** — {windows}.
- **SuiteReport** — {model_id, gpu_name, max_ctx_tokens, bench_dir (path), short_result/agent_result/long_result (optional)}.
- **DownloadFn** = function<void(const string& url, const path& dst)>.

### Объявления
- cache_dir(explicit_dir = {}); ensure_suite(explicit_dir = {}, mask = {false,true,true,true,true}, downloader = {}); parse_suite(spec) → SuiteMask; parse_lengths(spec) → vector<WindowSpec>; load_suite(dir, mask = {false,true,true,true,true}) → SuiteData; long_prompt(item, budget_chars) → string; parse_answer(text) → string.
- run_short(engine, fmt, prompts, cfg) → ShortResult; run_agent(engine, fmt, sessions, cfg) → AgentResult; run_long(engine, fmt, item, cfg) → LongResult.
- median(values) → double; write_json(path, doc); print_report(report); report_json(report) → ordered_json.

## src/cli/doctor_core.cpp (211 строк)

Проба модели для `seppia doctor`: Sidecar/токенизатор/MTP-детект. Неймспейс seppia::cli. Зависит от cli/doctor.h, weights/io/checkpoint.h, core/os.h, core/json.h, models/common/dflash2_config.h, models/common/registry.h, nlohmann/json.

### Анонимный неймспейс
- **has_shard_mtp(dir)** — index = dir/"model.safetensors.index.json"; не regular → false. json_checked(read_text(index)); weight_map object → по именам: starts_with "mtp." || "model.mtp." → true. catch → false.
- **detect_chat_template_meta(resolved)** — read_optional_meta_text(resolved, "chat_template.jinja") → "chat_template.jinja". Иначе tokenizer_config.json: json object && contains "chat_template" && string && не пуст → "tokenizer_config.json". Иначе "builtin".
- **detect_file_tokenizer(resolved)** — по {tokenizer.json, tekken.json, tiktoken.model}: read_optional_meta_text → имя; иначе nullopt.
- **find_mmproj_sidecar(model)** — probe_sidecar_ggufs(model, is_mmproj_gguf); пусто → nullopt; иначе matches.front().
- **check_split_gguf_shards(resolved, primary)** — fname = path_utf8(filename); shard = parse::numbered_shard(fname, ".gguf"). split_count = 1; primary.kv_u64("split.count") ≤ 100000 → split_count. total = shard ? max(shard->total, split_count) : split_count. total ≤ 1 → {} (ok). !shard → "split GGUF declares split.count=N but filename is not numbered". Иначе expected_shard.total = total; по idx ∈ [1, total]: p = parent/format_numbered_shard(expected, idx, ".gguf"); не regular → "missing split GGUF shard <idx> of <total>: <filename>". Иначе {}.

### probe_doctor_model(path) → DoctorModelReport
- m.requested = true; m.requested_path = path. !exists → m.error = "not found"; return.
- m.exists = true. resolved = checkpoint::resolve_model_path(path) (исключение → m.error = what; return). abs_path = fs::absolute(resolved); m.resolved_path = ec ? resolved : abs_path.
- is_dir = is_directory(resolved); is_ckpt_file = checkpoint::is_checkpoint_file(resolved). !is_dir && !is_ckpt_file → m.error = "expected model directory or checkpoint file (.gguf, .safetensors, .seppia, .basalt)"; return.
- primary = open_gguf_meta(resolved) (исключение → m.error; return). m.is_gguf = primary.has_value().
- **GGUF**: m.has_config = true. shard_err = check_split_gguf_shards → m.error. gguf_tok_model = kv_string("tokenizer.ggml.model"); has_gguf_tokens = find_kv("tokenizer.ggml.tokens") != null. Хотя бы одно → m.has_tokenizer = true; m.tokenizer = (gguf_tok_model не пуст ? "gguf (<model>)" : "gguf"). Иначе file_tokenizer → m.tokenizer = имя. Иначе m.has_tokenizer = false; m.tokenizer = "missing"; m.error пуст → "missing GGUF tokenizer metadata or sibling tokenizer". chat_template: kv_string("tokenizer.chat_template") не пуст → "gguf"; иначе detect_chat_template_meta.
- **Не GGUF**: meta_dir = is_dir ? resolved : parent. m.has_config = config.json || params.json. file_tok → has_tokenizer/tokenizer ("missing"). chat_template = detect_chat_template_meta. mtp_sidecar = is_regular(meta_dir/"mtp.safetensors"); mtp_inline = !sidecar && has_shard_mtp(meta_dir). m.has_mtp = sidecar || inline; m.mtp = sidecar ? "mtp.safetensors" : (inline ? "native" : "none"). !has_config → m.error = "missing config.json / params.json"; !has_tokenizer → "missing tokenizer.json / tekken.json / tiktoken.model".
- m.error пуст → try: det = models::detect_model(resolved); fam = find_family(det.family); m.family = fam ? fam->name : det.arch_name. !m.has_mtp → det.config.has_mtp || num_nextn_predict_layers > 0 → has_mtp = true, mtp = "native"; иначе discover_sidecar_drafter(det.family, resolved) → has_mtp = true, mtp = filename. m.ok = true. catch → m.error = what.
- find_sidecar-лямбда: fn(resolved) ? *p; resolved != path → fn(path) ? *p; иначе {}. m.dflash2_path = find_sidecar(dflash2::discover_checkpoint); m.mmproj_path = find_sidecar(find_mmproj_sidecar). m.ple_env = env SEPPIA_PLE_PATH. return m.

## src/cli/doctor.cpp (189 строк)

Команда `seppia doctor`: сбор отчёта (build/GPU/RAM/model/кэши/history) и вывод (текст или JSON). Неймспейс seppia::cli. Зависит от cli/doctor.h, cli/args.h, cli/commands.h, cli/history.h, cli/sfumato_ui.h, cuda/probe.h, core/os.h, core/parse.h, cuda/device.h, weights/qcache.h, seppia/engine.h, seppia/gpu.h, cuda_runtime.h, nlohmann/json.

### Анонимный неймспейс
- **nearest_existing_dir(dir)** — probe = dir.relative ? absolute(dir) : dir; while !exists && probe != parent → probe = parent. is_directory → probe; иначе {}.
- **probe_dir_writable(target)** — пусто → false. probe = target/(".seppia_probe_" + pid); open_file_write → fclose + remove → true; иначе false.
- **probe_dir_free_bytes(target)** — fs::space(target); ec || available == -1 → 0; иначе available.
- **scan_cache(key, label, dir, extension) → DoctorCacheEntry** — out.key/label/dir. exists = is_directory(dir). target = exists ? dir : nearest_existing_dir(dir). writable/free_bytes. !exists → return. directory_iterator: regular_file && extension == ext → files.push_back({filename, size}); total_bytes += sz. sort files по name.
- **probe_gpu_into(r, device)** — r.device = device. try: f = gpu::read(device); cuda_ok = true; gpu_name = short_gpu_name(f.name); cc = f.cc(); sms = f.sms; vram_total = f.vram_bytes. try_device_vram_info(device) → vram_free; total > 0 → vram_total. driver_version/runtime_version. has_fp8/has_pdl/has_sm120a (= f.has_block_scaled_mma)/has_l2_evict_first. !has_l2_evict_first → l2_evict_first_reason = l2_hints_off_reason(f). l2_bytes; mem_bw_gbps. support_status = pick(f, auto_pick).support == tested ? "supported" : "untested". catch → cuda_ok = false; gpu_error = what.
- **probe_history() → DoctorHistoryReport** — opencode_dir = history::opencode_root(); has_opencode_db = is_regular(db/opencode.db); has_opencode_storage = is_directory(storage/part); sqlite_ok = history::sqlite_available(); claude_dir = history::claude_root(); has_claude = is_directory. env SEPPIA_SUFFIX_CORPUS не пуст → suffix_corpus_env = path; has_suffix_corpus_env = is_regular.

### Публичные функции
- **collect_doctor_report(device, model_path) → DoctorReport** — version = k_version; build = BuildInfo::from(cuda_toolkit_version(), l2_hints_enabled()). SEPPIA_HAS_SM120A || SEPPIA_HAS_SM120F → has_sm120a_build = true. probe_gpu_into(r, device). ram_total/ram_avail. model_path не пуст → r.model = probe_doctor_model. caches: scan_cache("kv_disk", "kv disk", default_kv_disk_dir(), ".kv") (try/catch), scan_cache("qcache", "qcache", qcache::default_dir(), ".qcache"), home пуст ? {} : home/.cache/seppia → scan_cache("suffix", "suffix", ..., ".bin"). history = probe_history(). return r.
- **doctor(argc, argv) → int** — DoctorFlags f; ap = ArgParser("seppia doctor", "Check build metadata, GPU, model sidecars, KV disk cache, and suffix corpora."); add_flags; parse. check_flags → invalid_argument → fprintf "seppia doctor: error: %s" + return 2. report = collect_doctor_report(f.device, f.model). out = json_out ? to_json(report).dump(2) + "\n" : format_doctor_text(report, has_colour()). fwrite в stdout. return report.is_healthy() ? 0 : 1.

## src/cli/doctor.h (360 строк)

Заголовки doctor-отчёта: структуры отчёта, JSON-сериализация, текстовый формат. Неймспейс seppia::cli. Зависит от cli/sfumato_ui.h, core/os.h, seppia/gpu.h, nlohmann/json.

### Структуры
- **BuildInfo** — {cuda_toolkit (string), l2_hints (bool), l2_hints_reason (string)}. static from(cuda_toolkit_version, l2_hints_on) → {format_cuda_version, l2_hints_on, l2_hints_on ? "" : l2_hints_build_off_reason(v)}. to_json() → {cuda_toolkit, l2_hints, l2_hints_reason?}. l2_status() → "on" | "off (<reason|unknown>)".
- **DoctorCacheFile** — {name, bytes}. **DoctorCacheEntry** — {key, label, dir (path), exists, writable, total_bytes, free_bytes, files}.
- **DoctorModelReport** — {requested, exists, ok, is_gguf, requested_path, resolved_path, family, error, has_config, has_tokenizer, tokenizer, chat_template, has_mtp, mtp, dflash2_path, mmproj_path, ple_env}.
- **DoctorHistoryReport** — {opencode_dir, has_opencode_db, has_opencode_storage, sqlite_ok, claude_dir, has_claude, suffix_corpus_env, has_suffix_corpus_env}.
- **DoctorReport** — {version, build, has_sm120a_build, cuda_ok, device, gpu_name, gpu_error, cc, sms, support_status = "unknown", vram_free_bytes, vram_total_bytes, driver_version, runtime_version, has_fp8, has_pdl, has_sm120a, has_l2_evict_first, l2_evict_first_reason, l2_bytes, mem_bw_gbps, ram_total_bytes, ram_avail_bytes, model, caches, history}. **is_healthy()** = cuda_ok && (!model.requested || model.ok).

### namespace detail
- **fmt_gb_u64(bytes)** — "{:.1f} GB".
- **gpu_report_json(r)** — {ok, device, name, cc, sms, support, vram_free_mb (>>20), vram_total_mb, vram_free_bytes, vram_total_bytes, driver_version, runtime_version, cuda_driver, cuda_runtime, fp8, pdl, sm120a, l2_mb, mem_bw_gbps, has_l2_evict_first}; cuda_ok && !has_l2_evict_first && reason → l2_evict_first_reason; !cuda_ok && gpu_error → error.
- **model_report_json(m)** — {ok, exists, path (resolved ?: requested)}; error; !exists → return; format = gguf/safetensors; family; !is_gguf → config/tokenizer/chat_template/mtp; dflash2/mmproj (path_utf8 или ""); ple_env.
- **caches_report_json(caches)** — по entry: {dir, exists, writable, total_bytes, free_bytes, files: [{name, bytes}]}.
- **history_report_json(h)** — {opencode: {dir, db, storage, sqlite}, claude: {dir, exists}}; suffix_corpus_env не пуст → {path, exists}.
- **format_build_value(r, sep)** — cuda_str = build.cuda_toolkit.empty() ? "CUDA unknown" : "CUDA <ver>". l2_on = build.l2_hints && (!cuda_ok || has_l2_evict_first); l2_cs = !build.l2_hints && cuda_ok && has_l2_evict_first. l2_reason = !build.l2_hints ? build.l2_hints_reason : l2_evict_first_reason; пусто → "needs CUDA 13.4+ toolkit". l2_str = l2_on ? "l2_hints=on" : l2_cs ? "l2_hints=cs (<reason>)" : "l2_hints=off (<reason>)". out = cuda_str + sep + l2_str; drv = format_cuda_version(driver_version) не пуст → + sep + "driver <drv>"; rt не пуст && != toolkit → + sep + "runtime <rt>"; has_sm120a_build || has_sm120a → + sep + "sm120a"; cuda_ok && has_pdl → + sep + "pdl".
- **format_model_value(m, sep)** — path_str. !exists → "<path> (not found)". !ok → "<path> (invalid: <error|unreadable>)". fam = family.empty() ? "unknown" : family. out = "<path> [<fam> sep gguf|safetensors]"; !gguf && chat_template → + sep + "template=<tpl>"; has_mtp → + sep + "mtp=<mtp>"; dflash2_path → + sep + "dflash2=<filename>"; mmproj_path → + sep + "mmproj=<filename>"; ple_env → + sep + "ple=<env>".
- **format_cache_value(c, sep)** — "<dir> sep writable|read-only sep <N> files (size)" + free > 0 → + sep + "<size> free" + files: " [first3, ...]".
- **format_history_value(h, sep)** — oc = (db || storage) ? "ok" : "none"; теги: "db", "+storage", ", no libsqlite3" (!sqlite_ok). out = "opencode=<oc>(tags) sep claude=ok|none"; suffix_corpus_env → + sep + "corpus_env=<path> (ok|missing)".

### Свободные функции
- **to_json(r) → ordered_json** — {ok = is_healthy(), version, build (+ sm120a = has_sm120a_build), gpu, host {ram_total_mb, ram_avail_mb, ram_total_bytes, ram_avail_bytes}}; model.requested → model; caches; history.
- **format_doctor_text(r, is_colour) → string** — sep = is_colour ? " · " : " | ". mark = is_colour ? palette::sfumato_mark (обрамлён пробелами) : "  .:=#  ". row(idx, label, value): g = idx < 4 ? mark : 8 пробелов; is_colour → "{g}{smoke500}{label:<10}{reset}  {bone100}{value}{reset}\n" иначе "{g}{label:<10}  {value}\n". Заголовок: "sfumato · seppia doctor  v<version>" (цветной) или "sfumato - seppia doctor  v<version>". cc_tag = (has_sm120a && cc == 120) ? "sm_120a" : "sm_<cc>". gpu_val = cuda_ok ? "<name> (<cc_tag>) sep <free GB> / <total GB> free sep <support_status>[ sep <bw>]" : (gpu_error.empty() ? "not detected (CUDA device unavailable)" : "not detected (<error>)"). Строки: gpu, build, host ("<avail> / <total> free RAM" или "unknown"), model (requested), caches (label ?: key), history.
- **probe_doctor_model(path) → DoctorModelReport** (реализация в doctor_core.cpp).
- **collect_doctor_report(device = 0, model_path = {}) → DoctorReport** (реализация в doctor.cpp).

## src/cli/history.cpp (611 строк)

Чтение агентской истории (opencode DB/storage, Claude JSONL) для suffix-корпуса: парсинг duration/count/ISO8601, редaction секретов, извлечение сниппетов. Неймспейс seppia::cli::history. Зависит от cli/history.h, core/os.h, core/json.h, nlohmann/json, charconv, chrono.

### Анонимный неймспейс — константы и предикаты
- k_redacted = "[REDACTED]"; k_blob = "[BLOB]"; k_min_blob_bytes = 128; k_max_line_bytes = 8 MiB; k_ms_per_minute = 60000; k_ms_per_day = 86400000.
- Предикаты: is_digit/is_alpha/is_alnum/is_word (alnum + '_' + '-')/is_b64 (word + '+' + '/' + '=')/is_upper_alnum/is_space (' ' | '\t')/is_bearer (b64 + '.' + '~')/is_value (bearer + '!' + '@' + '%').
- **run(s, i, pred)** — длина последовательности pred-символов с позиции i.
- **is_mixed_alnum(s)** — есть и цифры, и буквы.
- **Prefix** — {head (sv), body (bool(*)(char)), min_body}. k_prefixes: sk- (word, 20), hf_ (alnum, 20), ghp_/gho_/ghs_/ghu_/ghr_ (alnum, 20), github_pat_ (word, 20), xoxa-/xoxb-/xoxp-/xoxr-/xoxs- (word, 10), AIza (word, 30).
- k_keys = {secret_access_key, client_secret, private_key, access_key, api_key, api-key, apikey, password, passwd, secret, token}.
- **match_prefix(s, i)** — по k_prefixes: starts_with(head) → body-run ≥ min_body → head.size() + n; иначе 0.
- **match_aws(s, i)** — "AKIA"/"ASIA" + ровно 16 upper_alnum → 20; иначе 0.
- **match_jwt(s, i)** — 3 части: части 0/1 должны начинаться с "eyJ"; каждая ≥ 8 word-символов; разделители '.'; иначе 0. return j − i.
- **match_pem(s, i)** — "-----BEGIN " ... "PRIVATE KEY" ... "-----END " ... "-----"; без END → s.size() − i; иначе tail_end + 5 − i.
- **match_data_url(s, i)** — starts_with_icase "data:"; до ',' или '\n' (лимит i + 105); должно заканчиваться ";base64"; затем b64-run > 0 → длина; иначе 0.
- **match_bearer(s, i)** — starts_with_icase "bearer" + пробелы + ≥ 8 bearer-символов → {head = 6 + gap, len}; иначе {0, 0}.
- **match_key(s, i)** — по k_keys (starts_with_icase): следующий символ не word; опциональная кавычка; пробелы; '=' или ':'; опциональный второй '='; пробелы; кавыченное значение (≤ 256, ≥ 6 символов, find_first_of(" \t\n\\") == npos, не начинается с $ { < %, при длине < 8 обязан содержать цифру) → {start − i, len}; иначе некавыченное значение: ≥ 6 is_value-символов + mixed_alnum → {j − i, n}. Иначе {0, 0}.
- **days_from_civil(y, m, d)** — алгоритм Howard Hinnant (era/yoe/doy/doe → дни от 1970-01-01).
- **digits(s, at, n, out)** — n цифр подряд → out; иначе false.
- **split_number(text, what)** — trim пробелов; from_chars int64; ошибка/отрицательное → invalid_argument "invalid <what>: '<text>'"; return {n, остаток}.
- **scaled(n, unit, text, what)** — переполнение → invalid_argument "<what> too large".
- **string_field(j, key)** — object && string → значение; иначе "".
- **compact_json(j)** — dump(-1, ' ', false, error_handler::replace).
- **parse_json_object(text)** — try_json_checked или discarded.
- **tool_text(name, input)** — input null → name; иначе name + " " + compact_json.
- **newest_first(snippets)** — stable_sort по time_ms убыв.
- **Sqlite** — таблица указателей C-API: open/prepare/bind/step/text/bytes/int64/finalize/close; column_text(stmt, col). k_sqlite_ok = 0; k_sqlite_row = 100; k_sqlite_readonly = 1. **resolve(lib, name, fn)** — library_symbol → fn. **load_sqlite()** — open_library({libsqlite3.so.0, libsqlite3.so, libsqlite3.dylib, /usr/lib/libsqlite3.dylib, winsqlite3.dll, sqlite3.dll}); все 9 символов разрешены → Sqlite; иначе nullopt. **sqlite()** — static optional.
- **Handle** — RAII {ptr, release(fn)}; деструктор → release(ptr).
- **utf8(path)** — u8string → string.
- **children(dir, dirs)** — directory_iterator (skip_permission_denied); dirs ? is_directory : is_regular_file; sort.
- **is_stale(file, filter)** — mtime; age > now_ms() − cutoff_ms + k_ms_per_day → true.

### Публичные функции
- **parse_duration_ms(text)** — split_number("duration"); unit: ms → 1; s → 1000; m → 60000; h → 3600000; d → 86400000; w → 60480000; иначе invalid_argument "invalid duration: ... (use e.g. 90d, 12h, 45m, 2w)". scaled.
- **parse_count(text)** — split_number("count"); unit пусто → 1; k/K → 1000; m/M → 1e6; g/G/b/B → 1e9; иначе invalid_argument "invalid count: ... (use e.g. 16M, 500k)". scaled.
- **parse_iso8601_ms(s) → optional<int64>** — YYYY-MM-DDTHH:MM:SS[.frac][Z|±HH[:]MM]; месяцы [1,12], дни [1,31], часы ≤ 23, минуты ≤ 59, секунды ≤ 60; fraction до 2 цифр (scale 100 → 10); offset в минутах. days_from_civil → secs = days·86400 + h·3600 + mi·60 + sec − offset_min·60; return secs·1000 + frac. Любое несоответствие → nullopt.
- **now_ms()** — system_clock epoch в мс.
- **scrub(s, redactions) → string** — по позиции i: boundary = i == 0 || !is_alnum(s[i−1]). boundary → match_pem → match_jwt → match_prefix → match_aws (первый непустой → "[REDACTED]", hits++). Иначе match_bearer → head сохраняется + "[REDACTED]". Иначе match_key → head + "[REDACTED]". Иначе match_data_url → "[BLOB]". Затем: i ≥ plain_until && is_b64(s[i]) && предыдущий не b64 → run b64; n ≥ 128 && mixed_alnum → "[BLOB]"; иначе plain_until = i + n. Иначе посимвольно. redactions → hits.
- **parse_claude_line(line, filter) → vector<Snippet>** — line.size() > 8 MiB || не содержит "\"assistant\"" → {}. j = parse_json_object; object && type == "assistant". ts = parse_iso8601_ms(timestamp); нет || ts < cutoff → {}. message object → content: string → Snippet{ts, content, ""}; array → по блокам: type == "text" → text; "thinking" && filter.thinking → thinking; "tool_use" && filter.tools → tool_text(name, input) с tool = name. erase_if text.empty().
- **parse_opencode_part(part_json, filter) → optional<Snippet>** — object; type == "text" → synthetic == false, text = text; "reasoning" && thinking → text; "tool" && tools → tool = tool; input из state.input → text = tool_text. text.empty() → nullopt.
- **opencode_root()** — XDG_DATA_HOME ? XDG/opencode : home/.local/share/opencode.
- **claude_root()** — home/.claude/projects.
- **sqlite_available()** — sqlite() != null.
- **read_opencode_db(db, filter) → optional<vector<Snippet>>** — api null || !is_regular_file → nullopt. open(readonly). prepare "SELECT m.data, p.data, m.time_created FROM part p JOIN message m ON m.id = p.message_id WHERE m.time_created >= ?1 ORDER BY m.time_created DESC, p.id ASC". bind(1, cutoff). step == 100: msg = column_text(0); смена msg → assistant = role == "assistant"; !assistant → skip; parse_opencode_part(column_text(1)) → time_ms = int64(2) → out. newest_first.
- **read_opencode_storage(storage, filter)** — по session-каталогам (children(storage/"message", dirs)): по .json-файлам: msg = parse_json_object(read_text); role != "assistant" → skip; created = time.created; created < cutoff → skip; id = msg.id ?: stem; по children(storage/"part"/id): .json → parse_opencode_part → time_ms = created → out. newest_first.
- **read_opencode(root, filter)** — read_opencode_db(root/"opencode.db") ? *db : read_opencode_storage(root/"storage").
- **read_claude(projects, filter)** — по project-каталогам: по .jsonl-файлам (!is_stale): построчно parse_claude_line → out. newest_first.

## src/cli/history.h (46 строк)

`#pragma once`. Неймспейс seppia::cli::history.
- **Filter** — {cutoff_ms (int64, 0), tools = true, thinking = false}.
- **Snippet** — {time_ms (int64), text, tool}.
- Объявления: parse_duration_ms(text) → int64; parse_count(text) → int64; parse_iso8601_ms(text) → optional<int64>; now_ms() → int64; scrub(text, redactions = nullptr) → string; parse_claude_line(line, filter) → vector<Snippet>; parse_opencode_part(part_json, filter) → optional<Snippet>; opencode_root()/claude_root() → path; sqlite_available() → bool; read_opencode_db(db, filter) → optional<vector<Snippet>>; read_opencode_storage(storage, filter) → vector<Snippet>; read_opencode(root, filter) → vector<Snippet>; read_claude(projects, filter) → vector<Snippet>.

## src/cli/hud.cpp (740 строк)

HUD сервера (live-табло): форматирование строк, HudStats (парсинг structured-логов), LoadProgressHud (прогресс загрузки), Hud (painter-поток). Неймспейс seppia::cli. Зависит от cli/hud.h, cli/sfumato_ui.h, core/log.h, core/os.h, core/perf.h, seppia/draft.h, seppia/kv.h, serve/i18n.h.

### Анонимный неймспейс — константы и хелперы
- k_bar_width = 24; k_history = 64; k_pending_cap = 32; k_message_rows = 4.
- **field(fields, key)** — парсинг "key=value key=value": поиск '=' с позиции at; name = substr(at, eq − at); end = следующий ' '; name == key → value; at = end + 1. Не найден → "".
- **field_tail(fields, key)** — как field, но value = всё до конца строки (для label со пробелами).
- **field_f64(fields, key)** — stod; исключение → 0.0. **field_int** — from_chars; ошибка → 0.
- **ratio_f32(value, total)** — total ≤ 0 → 0; clamp(value/total, 0, 1).
- **tint(out, color, code, text)** — color → code + text + reset.
- **append_sep(out, color)** — color → " " + smoke600 + "·" + reset + " "; иначе " | ".
- **append_line(out, line, term_cols)** — term_cols > 0 → clip_ansi(line, cols); + '\n'.
- **finish_tint(finish)** — stop/tool_calls/end_turn → palette::ok; length → warn; иначе err.
- **format_header_line(state, color)** — " " + mark + " " + bone_bold "seppia" + "  " + bone100 model_id + sep + smoke300 short_gpu_name + (url → sep + url).
- **format_vram_line** — "vram     " + sfumato_bar(ratio(vram_used/vram_total), 24) + "   " + bone100 "X / Y GB" (gib_number) + sep + smoke400 "util N%" + sep + "%.0f/%.0f W" + sep + "N °C" (color) / "N C".
- **format_ram_line** — аналогично: "ram      " + bar(ram_used/ram_total) + "X / Y GB" + "cpu N%" + "swap Z GB".
- **format_ctx_line** — "ctx      " + bar(used_ctx/max(max_ctx,1)) + "used / max tok" + "kv <name>" + (precision → sep + precision).
- **format_draft_line** — "draft    " + bone100 draft::name_of(drafter) + sep + "key <key_mode>" + sep + "schema on|off" + sep + "up Ns" (ready_s).
- **format_status_line** — lbl = serve::hud_labels(lang). !in_flight.active → mark + idle_pad (lbl.idle до 10 симв.) + lbl.waiting. !prefilled → prefill-бар: has_exact = prefill_total > 0 → bar(prefill_done/total) + "done / total tok"; has_est = rate_tok_s > 0 && prompt_tokens > 0 → bar(clamp(elapsed·rate/prompt, 0, 0.99)) + "cache reused / prompt" (reused > 0) или "prompt tok"; frac% или ~frac% est; "elapsed s". prefilled → decode_s = max(elapsed − prefill_s, 0.001); tok_s = generated/decode_s; lbl.decode_pad + "N tok" + "N tok/s" + "N s" + (reused → "cache reused / prompt").
- **format_request_line(r, color)** — " %-13s" time; " %7d %9d" prompt/prefilled; " %7d %8.1f %7.2f %6.2f  " completion/tok_s/accept/ttft; finish (tint по finish_tint).
- **format_message_line(m, color)** — " " + smoke600 time + "  " + body (text > 92 → substr(0, 89) + "..."); level error → err, warn → warn, иначе smoke500.
- **format_footer_line(state, color)** — "N <requests>" + sep + "<median> N tok/s" + sep + "<truncated> N (p%)" (warn если > 0) + sep + "<cancelled> N" (err если > 0).

### format_hud(state, color, rows, term_cols) → string
- reserve(2048). Строки: header, vram, ram, ctx, draft, '\n', status, '\n'.
- Заголовок таблицы: lang пуст/"en" → " time           prompt   prefill     out    tok/s  accept   ttft  finish"; иначе из lbl (time/prompt/prefill/out/tok/s/accept/ttft/finish).
- Показаны последние min(rows, recent.size()) запросов; добивка '\n' до rows.
- Сообщения: последние min(messages.size(), 4); добивка до 4.
- footer.

### HudStats
- **note_accept(accept)** — last_accept_ = accept.
- **reset_in_flight()** — in_flight = {}; rate_tok_s сохранён.
- **tick(elapsed_s)** — active → in_flight.elapsed_s = elapsed_s.
- **feed(word, fields)**:
  - "start" → reset_in_flight; active = true; prompt_tokens = field_int("prompt"); prefill_mark_s_ = 0.
  - "prefill" → !active → return; prefill_done = field_int("done"); prefill_total = field_int("total").
  - "prefilled" → prefilled = true; reused_tokens = field_int("reused"); prefill_s = elapsed_s; prefill_mark_s_ = elapsed_s.
  - "decode" → generated_tokens = field_int("generated").
  - "cancel" → ++cancelled; reset_in_flight.
  - "request" → Pending{reused, prefilled, prefill_s}; prefilled > 0 && prefill_s > 0.05 → rate = prefilled/prefill_s; rate_tok_s_ = EMA 0.5/0.5; in_flight.rate_tok_s. id = field("id"); поиск в recent (обратный) → обновить reused/prefilled/prefill_s; return. pending_.size() ≥ 32 → clear; pending_[id] = p.
  - "chat" → HudRequest{r.id = field("id"), r.time = os::local_time_hms_ms(), prompt/completion/tok_s/ttft_s, finish (пусто → "none"), accept = last_accept_}. pending_ содержит id → reused/prefilled/prefill_s; erase. ++total; finish == "length" → ++truncated. tok_s > 0 → speeds_.push_back; median = sorted[size/2]. recent.push_back; size > 64 → erase begin. reset_in_flight.
  - Иначе → return.

### LoadProgressHud
- **Impl** — {default_label, label, done, total, color, painted, stop_flag (atomic), mu, cv, painter, stage_start}.
  - **note_progress(word, fields)** — word != "load" → return. lock. done/total = field_int; label = field_tail("label"): пусто/"weights" → default_label ?: raw; иначе raw. label изменился || (total > 0) сменился → stage_start = now. cv.notify_one.
  - **paint()** — snapshot под lock; line = format_load_line(done, total, elapsed (now − stage_start), label ?: default, color); cols > 0 → clip_ansi. out: !painted && color → "\x1b[?25l"; '\r' + line + "\x1b[K". painted = true. fwrite + fflush.
- **ctor(enabled, default_label)** — !enabled → return (impl_ пуст). impl_ = Impl; color = has_colour(). log::set_sink(note_progress); log::set_console_echo(false); perf::set_console_echo(false). painter-поток: while !stop_flag → paint(); cv.wait_for(100 ms).
- **dtor** — stop(). **stop()** — !impl_ || !joinable → return. stop_flag = true; notify_all; join. log::set_sink(null); echo true; perf echo true. painted → clear: color ? "\r\x1b[K\x1b[?25h" : "\r\x1b[K".

### Hud
- **Impl** — {refresh (Refresh), rows = 8, painted = 0, color = true, stop_flag, painter, mu, cv, tracker (HudStats), started}.
  - **note_perf(s)** — lock; tracker.note_accept(spec_rounds > 0 ? (accepted + rounds)/rounds : 0).
  - **note_log(word, fields)** — lock; "start" → started = now. "prefill"/"prefilled"/"decode" → tracker.tick(now − started). tracker.feed(word, fields); cv.notify_one.
  - **is_structured(message)** — starts_with "start "/"request "/"chat "/"cancel ".
  - **collect_messages()** — log::recent(128): info && is_structured → skip; иначе picked. > 4 → хвост 4. tracker.state().messages = picked.
  - **paint() → bool** — lock: refresh(tracker.state()); collect_messages(); in_flight.active → tick(now − started); snapshot = state. frame = format_hud(snapshot, color, rows, terminal_cols). out: painted > 0 → "\x1b[<painted>A\r" (курсор вверх); иначе color → "\x1b[?25l". По строкам frame: append + "\x1b[K\n"; painted = lines. fwrite + fflush. return snapshot.in_flight.active && !prefilled (fast-режим).
- **Hud()** — impl_ = Impl. **~Hud()** — stop().
- **start(refresh, rows)** — refresh/rows/color = has_colour(). log::set_sink(note_log); log echo false; perf::set_sink(note_perf); perf echo false. painter-поток: while !stop → fast = paint(); cv.wait_for(fast ? 100 : 500 ms).
- **stop()** — !impl_ || !joinable → return. stop_flag = true; notify_all; join. log/perf sink null; echo true. painted > 0 && color → "\x1b[?25h" (курсор обратно).

## src/cli/hud.h (126 строк)

`#pragma once`; include seppia/engine.h, serve/telemetry.h. Неймспейс seppia::cli.

### Структуры состояния HUD
- **HudRequest** — {id, time, prompt_tokens, reused_tokens, prefilled_tokens, completion_tokens, prefill_s, tok_s, ttft_s, accept, finish}.
- **HudMessage** — {time, level, text}.
- **HudInFlight** — {active, prefilled, prompt_tokens, reused_tokens, prefill_done, prefill_total, generated_tokens, elapsed_s, prefill_s, rate_tok_s}.
- **HudState** — {stats (LiveStats), tel (telemetry::Snapshot), url, key_mode = "none", lang = "en", structured_outputs = true, in_flight, messages, recent, total, truncated, cancelled, median_tok_s}.
- **format_hud(state, color, rows, term_cols = 0) → string**.

### HudStats
- feed(word, fields); note_accept(accept); tick(elapsed_s); state() (mut/non-mut).
- Приватно: Pending{reused, prefilled, prefill_s}; reset_in_flight(); state_; speeds_ (vector<double>); pending_ (map<string, Pending>); last_accept_; rate_tok_s_; prefill_mark_s_.

### LoadProgressHud
- ctor(bool enabled, string default_label = {}); dtor; copy deleted; stop(). PImpl (Impl).

### Hud
- Refresh = function<void(HudState&)>. ctor(); dtor(); copy deleted. start(Refresh, rows); stop(). PImpl (Impl).

## src/cli/main.cpp (66 строк)

Точка входа CLI seppia: диспетч по argv[1]. Зависит от cli/args.h, cli/commands.h, core/os.h.

### Анонимный неймспейс
- Command = int(*)(int, char**).
- k_commands = array<pair<sv, Command>, 8>: serve→cli::serve, bench→cli::bench, ppl→cli::ppl, validate→cli::validate, warmup→cli::warmup, suffix-build→cli::suffix_build, doctor→cli::doctor, plan→cli::plan.

### main(argc, argv) → int
- os::configure_allocator(); os::enable_utf8_output(). cmd = argc > 1 ? argv[1] : "".
- Совпадение с k_commands → run(argc − 1, argv + 1).
- "--version" / "-V" / "version" → printf "seppia v<version>"; return 0.
- "help" && argc > 2 → topic = argv[2]; по all_command_schemas(): sc.name == topic → fwrite(sc.parser.help(false)); return 0.
- is_help = cmd.empty() || "-h" || "--help" || "help". !is_help → stderr "seppia: unknown command '<cmd>'\n\n". Usage-блок (stdout если help, иначе stderr): "usage: seppia <command> [MODEL] [options]" + список команд (serve/warmup/suffix-build/bench/ppl/validate/plan/doctor с описаниями) + "-V, --version print the version" + "seppia <command> --help lists common options; --help-all lists every option.". return is_help ? 0 : 2.

## src/cli/models_preset.cpp (488 строк)

Пресеты моделей (--models-preset): INI-парсинг, разрешение в ModelSpec, sampling-дефолты, ZDR, HUD-цель. Неймспейс seppia::cli. Зависит от cli/models_preset.h, core/os.h, core/json.h, image/image.h, models/common/registry.h, nlohmann/json.

### Анонимный неймспейс (часть 1)
- k_sampling_flags = {--temperature, --top-p, --top-k, --min-p, --presence-penalty, --frequency-penalty, --repeat-penalty, --repeat-last-n, --max-model-len}.
- k_rejected_flags = {--gpu-plan, --qcache, --qcache-dir} (process-wide, не per-model).
- k_per_model_only_keys = {model, id, alias, cards}. k_load_on_startup = "load-on-startup". k_global_only_keys = {load-on-startup, cache-isolation}. k_max_preset_file_bytes = 4 MiB.
- **contains(r, v)** — find != end.
- **normalize_key(raw)** — trim; срез ведущих '-'; ascii_lower; '_' → '-'.
- **unquote(v)** — симметричные кавычки '"' или '\'' → срез.
- **Layered** — {name, value, from_global}.
- **last_entry(section, key)** — последняя запись с normalize_key(key) == key.
- **section_value(sec, key)** — optional<string> из last_entry.

### parse_preset_ini(text) → PresetFile
- BOM (EF BB BF) → срез. По строкам (split '\n', trim): NUL-байт → invalid_argument "embedded NUL"; пусто/' ; '/' #' → skip.
- '[' → заголовок секции: не заканчивается ']' → "unterminated section header"; имя = trim(inner); пусто → "empty section name"; символы < 0x20 || 0x7F || '[' || ']' → "invalid character in section header". "*" → saw_global → "duplicate section [*]"; current = &file.global. Иначе дубликат имени → "duplicate section [name]"; file.models.push_back; current = &models.back().
- Иначе key = value: нет '=' → "expected 'key = value' or [section]". key = normalize_key; пусто → "empty key". value = unquote(trim). top_level: key != "version" → "key '<k>' outside a section"; value != "1" → "unsupported preset version '<v>'". Не top_level: key == "version" → "'version' is only valid before the first section". Иначе current->entries.push_back({key, value}).
- models.empty() → "--models-preset defines no model sections".

### load_preset_file(path)
- file_size > 4 MiB → "file exceeds 4 MiB limit (N bytes)". parse_preset_ini(read_text(path)).

### resolve_preset(file, cli) → PresetPlan
- probe_flags/probe = ArgParser("probe", ""); add_engine_flags(probe, probe_flags).
- canonical_flag(key, where): flag = probe.canonical_name("--" + key); known = (probe.has_option(flag) || contains(k_sampling_flags, flag)) && !contains(k_rejected_flags, flag). !known → server_wide = cli.has_option(flag) || contains(k_rejected_flags, flag); throw "key '<k>' is a process-wide option, not per-model (set it on the command line)" или "is not a known option".
- global.entries: per-model-only key → "key '<k>' is only valid inside a model section".
- plan.load_on_startup = last_entry(global, "load-on-startup")?.value. cache-isolation → parse_cache_isolation(lower trim); нет → "cache-isolation must be global, tenant, or off".
- По секциям: where = "--models-preset [<name>]: ". global-only key в секции → "only valid in [*]". id_val/alias_val: оба → "'id' and 'alias' cannot both be set". pm.id = id ?: alias ?: sec.name; пусто → "empty id"; дубликат → "duplicate model id '<id>'".
- model = section_value("model"); нет/пусто → "missing 'model = PATH'"; начинается с '-' → "model path must not start with '-'". pm.model = model.
- cards → любой entry с canonical "--device" → "'cards' and 'device' cannot both be set". split ','; number<int>; size != 1 || < 0 → "'cards' must specify a single non-negative device index".
- merged (Layered): add_layer(global, true) затем add_layer(sec, false): per-model-only и load-on-startup ключи → skip. flag = canonical_flag(key, from_global ? global-where : where). repeatable = probe.is_repeatable_option(flag). rivals = from_global ? {} : probe.conflicts_with(flag). erase_if merged: (!repeatable && same name) || (m.from_global && rival совпадает). value = flag == "--cache-isolation" ? lower(trim) : e.value. merged.push_back({flag, value, from_global}).
- По merged: cli_wins = !repeatable && cli.given(name); || по rivals: cli.given(rival). cli_wins → skip. is_flag_option → parse_toggle_bool(name, value) → tokens.push_back(name). Иначе tokens.push_back(name + "=" + value).
- out.push_back(pm). load_on_startup не найден среди id → "load-on-startup names unknown model '<id>'".

### strip_catalog_args(argc, argv) → vector<string>
- По argv[1..]: токен до '=' != "--models-preset" → keep. Иначе (== "--models-preset"): без '=' → пропустить и значение (++i).

### resolve_sampling(ap, f, opts) → ResolvedSampling
- opts.model_path не пуст → r.model = sampling::load(path). origin == builtin → try detect_model + find_family → fam->default_sampling → r.model.values (catch → pass).
- r.values = r.model.values. По ap.given: --temperature → values.temperature = f.temperature; --top-p; --top-k (> 0 → optional, иначе nullopt); --min-p; --presence-penalty; --frequency-penalty; --repeat-penalty; --repeat-last-n.
- r.cli = любой из 8 флагов given.

### apply_zdr(opts)
- tier.host_mode = disabled; host_budget_bytes = 0; disk_dir.reset(); disk_budget_bytes.reset(); checkpoint_slots = 0; cache_isolation = off.

### parse_model_cli_spec(raw, ap, f, base_opts) → serve::ModelSpec
- eq = raw.find('='); npos || eq == 0 || eq + 1 ≥ size → "--model expects ID=PATH[:cards=0]". spec.id = trim(raw[0..eq)); пусто → "id must not be empty". rest = trim(raw[eq+1..)). spec.engine_options = base_opts; device_indices = {base_opts.device_index}; max_model_len = f.max_model_len.
- cards_pos = rest.rfind(":cards=") → cards_sv = rest[cards_pos+7..]; rest = rest[0..cards_pos). device_indices.clear(); по частям split(','): number<int>; < 0 → "cards index must be non-negative"; push_back.
- rest пусто → "path must not be empty". engine_options.model_path = path. device_indices не пуст → device_index = [0]. sampling_defaults = resolve_sampling(...).values.

### load_models_config_file(path_str, ap, f, base_opts) → vector<ModelSpec>
- content = read_text; doc = json_checked. arr = doc.is_object() && contains("models") ? doc["models"] : doc. !arr.is_array() || empty → "must be a non-empty JSON array or {models:[...]}".
- По entry: !object → "entry must be an object". id = trim(entry["id"]); пусто → "id must not be empty"; дубликат → "duplicate model id". raw_path = trim(entry["path"]); пусто → "path must not be empty". engine_options = base_opts; model_path = path. max_model_len = entry.value("max_model_len", f.max_model_len); < 0 → "must be non-negative". device_indices = {base_opts.device_index}. "cards" array → clear + по элементу: < 0 → "cards index must be non-negative"; пусто → "cards must not be empty". Иначе "device" → < 0 → "device index must be non-negative"; device_indices = {dev}. engine_options.device_index = device_indices[0]. sampling_defaults = resolve_sampling. specs.push_back.

### pick_hud_target(snaps, fallback_id, fallback_device) → HudTarget
- best = nullptr. По snaps: phase != ready → skip. best null || s.active_pins > best->active_pins || (равно && s.id == fallback_id) → best = &s.
- best null → первый snap с id == fallback_id. Всё ещё null && !snaps.empty() → snaps.front().
- target.model_id = best ? best->id : fallback_id. device_index = (best && !device_indices.empty()) ? [0] : fallback_device. best->live → target.live.

### Анонимный неймспейс (часть 2) + plan_preset_specs
- **is_zdr_overridden_preset_token(tok)** — имя до '=' ∈ {--kv-disk, --kv-disk-budget, --kv-host-budget, --checkpoint-slots, --cache-isolation}.
- **plan_preset_spec(pm, cli_tokens, cli, zdr) → ModelSpec** — sf = ServeFlags; sap = ArgParser("seppia serve", "per-model preset"); add_flags(sap, sf). args = {"seppia serve", pm.model}. По pm.tokens: zdr && is_zdr_overridden → пропустить (с пропуском значения если нет '='); иначе push. По cli_tokens: "--models-preset" (с значением если нет '=') → пропустить; иначе push. argv = args. sap.parse_or_throw; check_flags(sap, sf, image::k_max_tokens). spec.id = pm.id; engine_options = build_engine_options(sap, sf.engine); model_path = pm.model; zdr → apply_zdr. sampling_defaults = resolve_sampling. max_model_len = sf.max_model_len. device_indices = (pm.cards.empty() || cli.given("--device")) ? {engine_options.device_index} : pm.cards. device_index = [0]. invalid_argument → обёртка "--models-preset [<id>]: <what>".
- **plan_preset_specs(plan, cli, cli_tokens, zdr)** — по plan.models: plan_preset_spec.

## src/cli/models_preset.h (74 строки)

`#pragma once`; include cli/args.h, cli/sampling_defaults.h, seppia/tier.h, serve/router.h. Неймспейс seppia::cli.

### Структуры
- **PresetEntry** — {key, value}. **PresetSection** — {name, entries}. **PresetFile** — {global (PresetSection), models (vector<PresetSection>)}.
- **PresetModel** — {id, model, cards (vector<int>), tokens (vector<string>)}.
- **PresetPlan** — {models, load_on_startup (string), cache_isolation (optional<tier::CacheIsolation>)}.
- **ResolvedSampling** — {model (sampling::Defaults), values (Sampling), cli (bool)}.
- **HudTarget** — {model_id, device_index = 0, live (optional<LiveStats>)}.

### Объявления
- parse_preset_ini(text) → PresetFile; load_preset_file(path) → PresetFile; resolve_preset(file, cli) → PresetPlan; strip_catalog_args(argc, argv) → vector<string>; resolve_sampling(ap, f, opts) → ResolvedSampling; apply_zdr(opts); parse_model_cli_spec(raw, ap, f, base_opts) → serve::ModelSpec; load_models_config_file(path_str, ap, f, base_opts) → vector<ModelSpec>; plan_preset_specs(plan, cli, cli_tokens, zdr) → vector<ModelSpec>; pick_hud_target(snaps, fallback_id, fallback_device) → HudTarget.

## src/cli/serve_args.cpp (436 строк)

Флаги и валидация команды `seppia serve`: реестр опций ArgParser, разрешение env-конфига, проверка диапазонов, парсинг listen/model-cache/thinking-loop-guard. Неймспейс seppia::cli. Зависит от cli/args.h, core/os.h, core/parse.h, engine/options.h, serve/auth.h, serve/i18n.h, serve/protocol.h, text/grammar.h.

### Анонимный неймспейс
- **one_of(value, choices)** — ascii_lower(value) ∈ choices.
- **is_signed_int_token(value)** — [+−]? цифры; "+"−alone → false.
- **add_admin_and_obs_flags(ap, f)** — --admin-api-key (option KEY), --admin-api-key-file (PATH), exclusive между ними; advanced_flag --unsafe-admin-no-auth; --stats-history (N, [0..4096], default 240); --lora-dir (DIR, jail для /admin/lora/load); --log-format (FMT, {text, json}); --lang (LOCALE: auto, en, zh-CN, zh-TW, ja, ko, fr, de, es); --rpm-limit (N, global RPM cap); --tpm-limit (N, global prompt TPM cap).
- **resolve_key_source(ap, flag_name, file_flag, inline_val, file_val, env_name) → string** — has_inline && has_file → invalid_argument "pass X or Y, not both". raw = inline; has_file → read_text(file_val) (ошибка → "cannot read <file>: <what>"). Ни того ни другого → raw = env::str(env_name), from_env = !empty. key = trim_ascii(raw). (inline|file) && empty → "<flag> is empty". from_env && empty → "<env> is set to whitespace only (refusing to disable auth)". key содержит \r\n → "must not contain a newline".
- **resolve_locale(raw) → string** — trim; ascii_lower == "auto" → sys = LC_ALL ?: LANG; resize до '.'; '_' → '-'; serve::match_locale(sys) ?: "en". пусто → "en". иначе match_locale(trimmed) ?: invalid_argument "unsupported --lang locale: <raw>".
- **check_admin_and_obs_flags(ap, f)** — stats_history ∈ [0, 4096]; rpm_limit ≥ 0; tpm_limit ≥ 0; log_format ∈ {text, json}; lang пуст или != auto → match_locale непуст; --admin-api-key given && trim пуст → "must not be empty"; admin_api_key содержит \r\n → ошибка; lora_dir непуст → существует и is_directory, иначе "--lora-dir must be an existing directory".

### add_flags(ap, f)
add_engine_flags(ap, f.engine); section "serve options". Опции: --host (ADDR, default 127.0.0.1), --port (PORT, default 8003), --listen (HOST:PORT или [ipv6]:port), exclusive {listen, host} и {listen, port}; --admin-host, --admin-port (0 = shared); --api-key, --api-key-file (exclusive); add_admin_and_obs_flags; --model (ID=PATH[:cards=0], repeatable), --models-config (JSON), --models-preset (INI, env SEPPIA_MODELS_PRESET); exclusive {models-preset, model}, {models-preset, models-config}; positional_exclusive {model, models-config, models-preset}; --max-loaded-models (default 1), --model-cache (SIZE|off, Linux VMM RAM parking), --queue-timeout-s (default 60), --drain-timeout-s (default 30), advanced --max-connections (default 1024), advanced --max-queue (default 64), flag --zdr, advanced --max-model-len, --model-id (NAME; exclusive с model/models-config/models-preset), --log-level, advanced_toggle --banner (on|off, default on; alias --no-banner), flag --hud, --cors-origin (default *, "off" отключает), sampling-дефолты: --temperature [0,2], --top-p (0,1], --top-k (0 = off), --min-p [0,1], --presence-penalty [−2,2], --frequency-penalty [−2,2], --repeat-penalty (> 0), --repeat-last-n; toggle --structured-outputs (on|off, default on; alias --no-structured-outputs); --default-effort (none/off, minimal, low, medium, high, xhigh, max); --thinking-max-tokens (default 0 = off); --thinking-answer-reserve (default 512); toggle --thinking-loop-guard (off|on|N, [8,128], default off/on=32; alias --no-thinking-loop-guard); --thinking-close-note (TEXT); --thinking-loop-note (TEXT); advanced --image-max-tokens (default 4096), advanced --max-images (default 16), advanced --max-image-tokens (default 32768).

### resolve_serve_env(ap, f) → ServeEnvConfig
- out.api_key = resolve_key_source(--api-key/--api-key-file, SEPPIA_API_KEY); out.admin_api_key = то же для admin (SEPPIA_ADMIN_API_KEY).
- !ap.given(--lang) && env SEPPIA_LANG не пуст → f.lang = env. out.resolved_lang = resolve_locale(f.lang).
- !given(--listen/--host/--port) && SEPPIA_LISTEN не пуст → f.listen = env.
- !given(--cors-origin) && SEPPIA_CORS_ORIGIN не пуст → f.cors_origin = env.
- !f.models_preset.empty() == false && !given(--models-preset) && нет каталожных аргументов → f.models_preset = SEPPIA_MODELS_PRESET.

### check_flags(ap, f, max_single_image_tokens)
- image_max_tokens ∈ [1, max]; max_images ≥ 0; max_image_tokens ≥ 0 → иначе "invalid image limits".
- max_model_len ≥ 0; cors_origin без \r\n\0; при given: temperature [0,2]; top-p (0,1]; top-k ≥ 0; min-p [0,1]; presence/frequency [−2,2]; repeat-penalty > 0 finite; repeat-last-n ≥ −1.
- max_queue ≥ 0; port ∈ [0, 65535]; admin-port ∈ [0, 65535]; --admin-host given && admin-port == 0 → ошибка; listen непуст → parse_listen_addr; max-connections ≥ 1; max-loaded-models ≥ 1; queue-timeout-s > 0 finite; drain-timeout-s ≥ 0 finite.
- positional MODEL + (--model | --models-config) → ошибка; models-preset + (positional | --model | --models-config) → ошибка; --model-id + multi-model → ошибка.
- model-cache непуст → parse_model_cache_bytes; parse_toggle_bool для structured-outputs и banner; --default-effort given && trim пуст → ошибка; serve::normalize_default_effort(default_effort); thinking-max-tokens ≥ 0; thinking-answer-reserve ≥ 0; parse_thinking_loop_guard.
- zdr: --kv-disk given && !is_off_token → ошибка; --kv-disk-budget given → ошибка; --kv-host-budget given && !off → ошибка; --checkpoint-slots given && (нет значения || > 0) → ошибка; --cache-isolation given && != "off" → ошибка.
- check_admin_and_obs_flags(ap, f).

### Парсеры
- **parse_listen_addr(addr) → pair<string, int>** — trim; пусто → "--listen requires <host:port>". '[' → ] обязателен, close+2 ≤ size, trimmed[close+1] == ':' → host = inner, port_sv = после; иначе rfind(':') → host/port; host пуст → "0.0.0.0"; port = parse::number<int>; [0, 65535].
- **parse_model_cache_bytes(spec) → size_t** — lower = ascii_lower(trim); пусто → fail; is_off_token → 0; последний символ не буква → fail "explicit unit suffix required (e.g. 512M, 4G, 16GiB, or off)"; bytes = parse::bytes; > k_max_ram_budget_bytes → fail "exceeds maximum allowed size".
- **parse_thinking_loop_guard(value) → int** — trim; off/false → 0; on/true → text::k_default_thinking_loop_ngram_tokens; иначе number<int>; 0 → 0; вне [k_min, k_max] → invalid_argument "--thinking-loop-guard must be 'off', 'on', 0, or in [8, 128]".

## src/cli/serve.cpp (349 строк)

Команда `seppia serve`: полный пайплайн запуска HTTP/SSE-сервера — разбор флагов, пресеты/каталоги моделей, построение Engine/ModelRouter/Server, HUD, сигналы, drain. Неймспейс seppia::cli. Зависит от cli/{args,banner,commands,hud,models_preset,sampling_defaults,sfumato_ui}.h, core/{log,os,parse}.h, image/image.h, models/common/registry.h, seppia/{engine,gpu}.h, serve/{auth,http,i18n,router,telemetry}.h, text/chat.h, nlohmann/json.

### Анонимный неймспейс
- k_log_levels = array<pair<sv, log::Level>, 7>: trace/debug/info/warn/warning/error/off.

### serve(argc, argv) → int
1. ServeFlags f; ArgParser("seppia serve", "OpenAI-compatible HTTP/SSE server and offline seppia chat UI."); add_flags; parse.
2. try: env_cfg = resolve_serve_env(ap, f); check_flags(ap, f, image::k_max_tokens); thinking_loop_ngram_tokens = parse_thinking_loop_guard; --listen → parse_listen_addr → (host, port). invalid_argument → cerr "seppia serve: error: <what>"; return 2.
3. structured_outputs_enabled = parse_toggle_bool(--structured-outputs). show_banner = parse_toggle_bool(--banner); !given(--banner) && env::flag("SEPPIA_BANNER") → override.
4. log::init(named(--log-level, f.log_level, k_log_levels, lower)) — неизвестный уровень → cerr + return 2. log::set_format(json ? json : text); log::set_zdr(f.zdr).
5. admin_port > 0 && !is_loopback_host(admin_host) && admin_api_key пуст && !unsafe_admin_no_auth → cerr "refusing to bind --admin-host ... without --admin-api-key (pass --unsafe-admin-no-auth to override)"; return 2.
6. base_options = build_engine_options(ap, f.engine); f.zdr → apply_zdr.
7. use_preset = !f.models_preset.empty(). preset_plan = resolve_preset(load_preset_file(path), ap); cache_isolation из плана && !given(--cache-isolation) && !zdr → base_options.cache_isolation.
8. lazy_start = use_preset && load_on_startup пуст. multi_model_cli = use_preset || models || models_config. !multi_model_cli && model_path пуст → usage + error; return 2.
9. t_start = steady_clock::now(). resolved = resolve_sampling(ap, f, base_options) (model sampling defaults + CLI-перекрытия + cli-флаг).
10. specs: use_preset → plan_preset_specs(*preset_plan, ap, strip_catalog_args(argc, argv), f.zdr); startup = find id == load_on_startup → rotate specs (startup первым). Иначе: models_config → load_models_config_file; по f.models → parse_model_cli_spec.
11. f.engine.gpu_plan → !multi_model_cli: run_gpu_plan_dry_run(base_options, false); иначе по каждому spec: "== model: <id>" + dry-run, worst_rc. return worst_rc.
12. telemetry::set_device_pci_bus_ids(gpu::device_pci_bus_ids()).
13. RouterOptions: max_loaded_models, max_queue_per_model = f.max_queue, queue_timeout_s; model_cache → ram_park_budget_bytes = parse_model_cache_bytes.
14. factory = lambda(spec) → {open_engine(spec.engine_options); models::load_chat_format(...); LoadedModel}.
15. Три ветки загрузки:
    - !multi_model_cli: LoadProgressHud loader(show_banner && is_tty, model_id ?: stem); engine = open_engine(base_options); fmt; initial_stats = engine->live_stats(); vision_grid = engine->vision_grid(); has_vision = engine->has_vision(); specs.push_back(single spec {id = model_id ?: engine->model_id(), device_indices = {device_index}, max_model_len, sampling_defaults}); router = ModelRouter(specs, opts, factory); router->adopt_loaded(specs[0].id, engine, fmt).
    - multi_model_cli && !lazy_start: router = ModelRouter; lr = router->load(specs[0].id); !ok → runtime_error "failed to load initial model"; snap → initial_stats/vision_grid/has_vision.
    - lazy_start: router = ModelRouter (ничего не загружено).
16. ServerOptions srv_opts: max_queue, structured_outputs, default_effort = normalize_default_effort, thinking_max_tokens, thinking_answer_reserve_tokens, thinking_loop_ngram_tokens, thinking_close_note, thinking_loop_note, api_key, admin_api_key, cache_isolation, cors_origin ("off" → пусто), max_model_len, model_id = specs[0].id, sampling = multi ? specs[0].sampling_defaults : default_sampling, lazy_models = lazy_start, images.enabled = serve::is_multi_model_vision_enabled(specs, {initial_has_vision, explicit_vision_off (--vision given && preference == off), use_preset}), images.limits {max_tokens = f.image_max_tokens, tile_px/grid = vision_grid}, images.max_images/max_total_tokens, zdr, admin_host/admin_port, separate_admin_listener = admin_port > 0, stats_history_capacity, lora_dir, default_lang, rpm_limit, tpm_limit, http.max_connections, initially_ready = true.
17. serve::Server server(*router, srv_opts); !server.bind(host, port) → log::error "cannot bind"; return 1.
18. os::SignalWaiter signals. initial_stats.model_id; ready_s <= 0 → elapsed от t_start. url = "http://" + format_http_host_port(host, server.port()). use_hud = f.hud && is_tty. show_banner && !use_hud && !lazy_start → print_banner(initial_stats, url, has_colour()).
19. Hud panel: f.hud && !tty → log::warn "--hud needs a terminal; falling back to per-request log lines". Иначе panel.start(refresh-lambda, 8): snaps = router->list(); target = pick_hud_target(snaps, hud_model_id, hud_device); target.live → st.stats; st.tel = telemetry::sample(target.device_index); st.url/key_mode/structured_outputs/lang.
20. api_key пуст && !loopback(host) → log::warn "anyone able to reach this port can submit prompts and spend this GPU"; иначе info "API key required on protected API/admin routes".
21. lazy_start → info "no model loaded; each of N models loads on its first request url=..."; иначе info "ready model=... url=... ready_s=...". multi_model_cli → по spec: info "sampling defaults [<id>]: <describe>"; иначе info "sampling defaults (<origin label>[ + CLI flags]): <describe>".
22. listener-поток: listened = server.listen() (catch → false); signals.trigger(). signals.wait(-1). panel.stop(). server.start_drain(f.drain_timeout_s). listener.join(). !listened → log::error "listen failed on host:port"; return 1. return 0.
23. catch exception → log::error(what); return 1.

## src/cli/sfumato_ui.cpp (300 строк)

UI-примитивы CLI в стиле sfumato: палитра, бары, клип ANSI, форматтеры. Неймспейс seppia::cli. Зависит от cli/sfumato_ui.h, core/os.h.

### Анонимный неймспейс
- k_gib = 1024^3 (double).
- k_colour_tones = array<sv, 5>: smoke700, smoke600, smoke500, smoke300, bone100.
- k_colour_glyphs = array<sv, 5>: "·" (C2 B7), "▒" (E2 96 91), "▓" (E2 96 92), "▓" (E2 96 93), "█" (E2 96 88).
- k_ascii_glyphs = array<char, 5>: {'.', ':', '=', '=', '#'}.
- **bar_levels(fraction, width) → vector<u8>** — lv(width, 0); f = clamp(fraction, 0, 1); width ≤ 0 || f ≤ 0.0001 → пустые; f ≥ 0.9999 → все 4. Иначе lead = f·width; по i: d = lead − i − 0.5; lv[i] = d > 1.5 ? 4 : d > 0.5 ? 3 : d > −0.5 ? 2 : d > −1.5 ? 1 : 0 (градиент Levels вокруг границы fill).
- **wave_levels(elapsed_s, width) → vector<u8>** — span = max(1, width − 1); phase = fmod(max(0, elapsed)·10, 2·span); center = phase ≤ span ? phase : 2·span − phase (треугольник туда-обратно); по i: d = |i − center|; lv[i] = d < 1.2 ? 4 : d < 2.4 ? 3 : d < 3.6 ? 2 : d < 4.8 ? 1 : 0 (белящая волна).
- **render_levels(levels, is_colour) → string** — пусто → "". Не цвет: по уровню глиф k_ascii_glyphs[min(raw, 4)]. Цвет: reserve(size·24 + 8); смена уровня → tones[lv]; глиф glyphs[lv]; в конец reset.

### Публичные функции
- **has_colour() noexcept** — os::is_tty_stdout() && NO_COLOR пуст && enable_vt_output() && enable_utf8_output().
- **bayer_row(row, is_colour) → string** — row вне [0, k_mark_rows) → k_mark_blank. Не цвет: чётные строки "  . : = +###   ", нечётные "   : = +####   ". Цвет: чётные — 2 пробела + smoke600 "· " + smoke500 "▒ " + smoke400 "▓ " + smoke300 "▓" + bone100 "███"; нечётные — 3 пробела + smoke500 "▒ " + smoke400 "▓ " + smoke300 "▓" + bone100 "████"; затем reset + 3 пробела.
- **sfumato_bar(fraction, width, is_colour)** — render_levels(bar_levels(...)).
- **sfumato_wave_bar(elapsed_s, width, is_colour)** — render_levels(wave_levels(...)).
- **clip_ansi(text, max_cols) → string** — max_cols ≤ 0 → "". Обход байтов: ESC '[' ... final-byte [@-~] → копия без учёта cols (ANSI-последовательности не считятся). Иначе UTF-8-символ по lead-байту (0xC0 → 2, 0xE0 → 3, 0xF0 → 4 байта, clamp по размеру); cols ≥ max_cols → clipped, break; иначе append + ++cols. clipped → + reset.
- **format_load_line(done, total, elapsed_s, label, is_colour, width = 24) → string** — shown_s = max(0, elapsed). total > 0: clamped = clamp(done, 0, total); frac; bar = sfumato_bar; count_str = "clamped/total"; clamped ∈ (0, total) && shown_s > 0.05 → est_s = max(shown_s, shown_s/frac) → eta_str = " / ~est s". total ≤ 0: bar = sfumato_wave_bar(shown_s). Без цвета: ".:=# loading    " + bar + "   " + [count " layers | "] + elapsed + eta + [" | " + label]. С цветом: sfumato_mark + " " + bone100 "loading   " + reset + " " + bar + "   " + [bone100 count + reset + " " + smoke500 "layers" + reset + " " + smoke600 "·" + reset + " "] + bone100 elapsed + reset + [smoke500 eta + reset] + [" " + smoke600 "·" + reset + " " + smoke300 label + reset].
- **short_gpu_name(name)** — префиксы "NVIDIA GeForce " / "NVIDIA " срезаются; пусто → "unknown GPU".
- **format_commas(value)** — to_string + запятые каждые 3 разряда справа (позиция i > 0 && raw[i−1] != '-' && (n − i) % 3 == 0).
- **gib_number(bytes)** — "%.1f" (bytes / k_gib).
- **format_gb(bytes)** — "%.1f GB".
- **strip_kv_token(precision)** — по токенам (пробел-разделённым): токен начинается с "kv=" → пропускается; остальные склеиваются через пробел.

## src/cli/sfumato_ui.h (46 строк)

`#pragma once`. Неймспейс seppia::cli.

### namespace palette (inline constexpr sv)
smoke700 = ESC[38;2;57;52;49m; smoke600 = 89;84;80; smoke500 = 132;127;122; smoke400 = 163;157;152; smoke300 = 200;195;189; bone100 = 244;239;231; bone_bold = 1;38;2;244;239;231; ok = 162;186;158; warn = 214;160;82; err = 210;120;110; reset = ESC[0m. **sfumato_mark** = smoke500 "▁" + smoke400 "▂" + smoke300 "▃" + bone100 "█" + reset (логотип-градиент).

### Константы и объявления
- k_mark_rows = 5; k_mark_blank = 15 пробелов.
- bool has_colour() noexcept.
- bayer_row(row, is_colour); sfumato_bar(fraction, width, is_colour); sfumato_wave_bar(elapsed_s, width, is_colour); clip_ansi(text, max_cols); format_load_line(done, total, elapsed_s, label, is_colour, width = 24).
- short_gpu_name(name); format_commas(value); gib_number(bytes); format_gb(bytes); strip_kv_token(precision).

## src/cli/suffix_build.cpp (203 строки)

Команда `seppia suffix-build`: сборка read-only mmap Tier-2 suffix-корпуса (.bin) из файлов/истории opencode/Claude. Неймспейс seppia::cli. Зависит от cli/{args,commands,history}.h, core/os.h, models/common/spec/suffix.h, text/tokenizer.h.

### Анонимный неймспейс
- k_max_source_file_bytes = 4 MiB; k_min_snippet_tokens = 4; k_top_tools = 10.
- **skip_dir_name(p)** — имя пустое || начинается с '.' || starts_with "build" || == "node_modules".
- **collect_files(root, out)** — regular file → push; не directory → return. recursive_directory_iterator (skip_permission_denied): директория && skip_dir_name → disable_recursion_pending; не regular → skip; размер ∈ (0, 4 MiB] → push.
- **Tally** — {name, found, kept, tokens, dupes, short_, redactions, tools (map<string, size_t>)}.
- **Corpus** — {tok_ (const Tokenizer&), budget_tokens_, tokens_ (vector<int32>), seen_ (unordered_set<size_t> хэшей), full_}.
  - is_full(); tokens().
  - **add(raw, tool, tally)** — full_ → return. ++found. text = history::scrub(raw, &redactions). Хэш text уже в seen_ → ++dupes, return. ids = tok_.encode(text, false); ids.size() < 4 → ++short_, return. tokens_.size() + ids.size() + 1 > budget → full_ = true, return. Иначе append ids + токен-разделитель -1; ++kept; tokens += ids.size(); tool не пуст → ++tools[tool].
- **Tagged** — {snippet (history::Snippet), tally (Tally*)}.
- **print_tally(t, stats)** — "suffix-build: <name> <kept> snippets, <tokens> tokens"; !stats → return; "  found <found>, duplicates <dupes>, under 4 tokens <short>, redactions <redactions>"; tools не пуст → stable_sort по count убыв., top 10, "  top tools: name=count ...".

### suffix_build(argc, argv) → int
- SuffixBuildFlags flags; ArgParser("seppia suffix-build", "Build read-only mmap Tier-2 suffix corpus cache (.bin)"); add_flags; parse.
- check_flags(flags). want_opencode/want_claude = true если sources пусты; по sources: "opencode" → want_opencode; "claude" → want_claude; "auto" → оба.
- filter: cutoff_ms = now_ms() − parse_duration_ms(since); tools = !no_tools; thinking = flags.thinking. budget_tokens = parse_count(max_tokens).
- tok = Tokenizer::load(flags.model); Corpus corpus(tok, budget).
- inputs: Tally "input"; collect_files по каждому input; sort; read_text; содержит '\0' → skip; corpus.add(text, {}, tally).
- gather(name, root, read): Tally; !exists → "suffix-build: <name> not found at <root>"; иначе read(root, filter) → Tagged в history_snippets.
- want_opencode → gather("opencode", history::opencode_root(), history::read_opencode); want_claude → gather("claude", history::claude_root(), history::read_claude).
- stable_sort history_snippets по time_ms убыв.; по ним corpus.add (break при is_full).
- draft::SuffixIndex::build_corpus_file(out_path, corpus.tokens()).
- print_tally по каждому Tally; итог: "suffix-build: total <snippets> snippets, <tokens> tokens[ (budget reached)], <redactions> redactions -> <path> (<MiB> MiB)". return 0.
- catch → fprintf "seppia suffix-build: <what>"; return 1.

## src/cli/validate_core.h (140 строк)

`#pragma once`. Неймспейс seppia::cli::validate_core. Зависит от text/chat.h, seppia/engine.h, seppia/gpu.h, nlohmann/json.

### Константы и enum
- k_logits_magic = array<char, 8> {'S','E','P','L','O','G','1','\0'}; k_default_fingerprint_top_k = 16.
- **LogitsFileFormat : uint8** — {binary_seplog1, json_golden}.

### Структуры
- **StageMetrics** — {kl, max_diff, rmse, cosine (double), top1, non_finite (bool)} — метрики сравнения стадии логитов.
- **Totals** — {stages, top1, non_finite_stages (int), max_kl, sum_kl, sum_rmse, max_rmse, sum_cosine, min_cosine = 1.0, max_diff (double)}. Методы: add(stage); top1_rate(); mean_kl(); mean_rmse(); mean_cosine(); passes(max_kl_limit, max_mean_kl_limit, min_top1_limit, check_kl = true).
- **Thresholds** — {max_kl = 0.15, max_mean_kl = 0.02, min_top1 = 0.99}.
- **GoldenDecodeStep** — {input_token (int32), pos (int), fingerprint (json)}.
- **GoldenCase** — {name, messages (optional<ordered_json>), effort, prompt_ids (vector<int32>), prefill (json), decode (vector<GoldenDecodeStep>), verify_m8 (vector<json>), greedy_tokens (vector<int32>)}.
- **GoldenDocument** — {schema_version = 1, family, checkpoint_id, reference_oracle, prompts_sha256, max_kl_budget = 0.05, max_mean_kl_budget (optional<double>), min_top1_agreement = 1.0, cases}.

### Объявления
- argmax_token(logits) → int32; argmax_logit_gap(logits, token_id) → double; compare_logits(golden, logits) → StageMetrics; compare_full_logits(ref, cand) → StageMetrics; make_stage_fingerprint(logits, top_k_count = k_default_fingerprint_top_k) → ordered_json; sniff_logits_format(path) → LogitsFileFormat; has_json_extension(path) → bool; parse_golden_document(root) → GoldenDocument; resolve_thresholds(doc, has_max_kl_override, max_kl_override, has_max_mean_kl_override, max_mean_kl_override, has_min_top1_override, min_top1_override) → Thresholds; verify_case_prompt_ids(fmt, item, default_effort, rendered_out = nullptr) → bool; build_summary_json(pass, totals, prompt_ids_match, reference_oracle, shapes = {}, cases = {}) → ordered_json.

### namespace seppia::cli (обёртки)
- using validate_core::k_logits_magic; k_max_logits_header_bytes = 64 MiB; k_max_logits_vocab_size = 16 Mi tokens; using StageMetrics.
- **LogitsBinaryHeader** — {vocab_size (size_t), doc (json)}.
- Объявления: make_phase2_logits_options(base) → Options; compute_path_ctx(opt, longest_prompt, path_tokens) → gpu::CtxLimit; argmax_token; argmax_logit_gap; compare_golden_logits; read_logits_binary_header(in) → LogitsBinaryHeader.

## src/cli/validate_core.cpp (546 строк)

Реализация ядра верификации логитов: метрики KL/RMSE/cosine, golden-документы, бинарный формат SEPLOG1. Неймспейс seppia::cli::validate_core (+ обёртки seppia::cli). Зависит от cli/validate_core.h, core/json.h.

### Анонимный неймспейс
- **non_finite_metrics()** — {kl = inf, max_diff = inf, rmse = inf, cosine = 0, top1 = false, non_finite = true}.
- **all_finite(values)** — все isfinite.

### validate_core
- **has_json_extension(path)** — extension в lower == ".json".
- **Totals::add(stage)** — ++stages; top1 += stage.top1. non_finite || !isfinite(kl) → ++non_finite_stages; max_kl/sum_kl/max_diff = inf; !isfinite(rmse) → max_rmse/sum_rmse = inf; return. Иначе sum_kl += kl; max_kl = max(max_kl, kl) (если finite); sum_rmse += rmse; max_rmse аналогично; sum_cosine += cosine; min_cosine = stages == 1 ? cosine : min; max_diff = max (если finite).
- **top1_rate()** — stages > 0 ? top1/stages : 0. **mean_kl()** — stages ≤ 0 → 0; non_finite_stages > 0 → inf; sum_kl/stages. **mean_rmse()** — аналогично через sum_rmse (inf если не finite). **mean_cosine()** — sum_cosine/stages.
- **passes(max_kl_limit, max_mean_kl_limit, min_top1_limit, check_kl)** — stages ≤ 0 || non_finite_stages > 0 → false. check_kl → !isfinite(max_kl) || !isfinite(mean) → false; max_kl > limit || mean > mean_limit → false. Возврат top1_rate() ≥ min_top1_limit.
- **argmax_token(logits)** — пусто → invalid_argument "empty logits vector"; !all_finite → "non-finite value in logits vector"; max_element индекс.
- **argmax_logit_gap(logits, token_id)** — best = argmax_token; token_id вне [0, size) → out_of_range "emitted token id N out of logits range [0, size)"; best == token_id → 0; иначе logits[best] − logits[token_id] (double).
- **compare_logits(golden, logits)** — валидация: logits не пуст; golden object с logsumexp/top_ids/top_logits; оба массива; ids не пуст; размеры равны. По ids: integer; [0, logits.size()); vals[k] null → non_finite_metrics; число; !isfinite → non_finite. logsumexp null → non_finite; число; !isfinite(lse_g) || !all_finite(logits) → non_finite. mx = max logits; lse_c = mx + log(Σ exp(v − mx)); !isfinite → non_finite. По top-k: lp = top_vals[k] − lse_g; lq = logits[id] − lse_c; p = exp(lp); kl += p·(lp − lq); p_in += p; q_in += exp(lq); max_diff = max(|top_vals − cand|). p_rem = max(0, 1 − p_in); q_rem = max(1e-30, 1 − q_in); p_rem > 0 → kl += p_rem·log(p_rem/q_rem). !isfinite(kl || max_diff) → non_finite. kl = max(0, kl); top1 = (arg == top_ids[0]).
- **compare_full_logits(ref, cand)** — размеры равны и не пуст; !all_finite → non_finite. max_r/max_c + arg_r/arg_c одним проходом; lse_r/lse_c через exp(v − max); !isfinite → non_finite. По элементам: kl += exp(lp)·(lp − lq); sq_err += d²; max_diff; dot/nr/nc. !isfinite(kl || sq_err) → non_finite. rmse = sqrt(sq_err/n); cosine = (nr > 0 && nc > 0) ? dot/sqrt(nr·nc) : 0; top1 = (arg_r == arg_c).
- **make_stage_fingerprint(logits, top_k_count)** — пусто/top_k ≤ 0/!all_finite → invalid_argument. k = min(top_k, size); order = iota; partial_sort по (logit убыв., id возр.); mx = logits[order[0]]; lse = mx + log(Σ exp(v − mx)); out = {logsumexp, top_ids: order[0..k), top_logits: их значения}.
- **sniff_logits_format(path)** — ifstream binary; не открылся → runtime_error "cannot open". Читаем 64 байта; magic "SEPLOG1\0" в начале → binary_seplog1. BOM EF BB BF → pos = 3; пропуск whitespace; '{' → json_golden. has_json_extension → json_golden. Иначе runtime_error "unrecognized logits reference format (expected SEPLOG1 or JSON)".
- **parse_golden_document(root)** — object; cases array не пуст. schema_version (default 1) != 1 → "unsupported golden schema_version". family/checkpoint_id/prompts_sha256 (default ""); reference_oracle default "unknown". max_kl_budget: число, finite ≥ 0. max_mean_kl_budget (не null): число, finite ≥ 0. min_top1_agreement: число ∈ [0, 1]. По case: object; name; effort (default ""); prompt_ids не пуст; messages (не null) → array → json_checked(dump()); prefill; decode → массив объектов {input_token, pos (default prompt_ids.size() + i), fingerprint = сам step}; verify_m8 (не null) → массив; greedy_tokens (не null) → vector<int32>.
- **resolve_thresholds(...)** — out.max_kl = override ?: doc.max_kl_budget; out.max_mean_kl = override ?: doc.max_mean_kl_budget.value_or(doc.max_kl_budget); out.min_top1 = override ?: doc.min_top1_agreement.
- **verify_case_prompt_ids(fmt, item, default_effort, rendered_out)** — messages нет → true. eff = item.effort ?: default_effort; не пуст → chat_opts.reasoning_effort. rendered = fmt.render(*messages, {}, chat_opts); rendered_out → ids; возврат rendered.ids == item.prompt_ids.
- **build_summary_json(...)** — finite_or_null(v) → v или null. doc: pass, max_kl, mean_kl, top1_rate, non_finite_stages, prompt_ids_match, reference_oracle, stages, top1_matches, mean_rmse, max_rmse, mean_cosine, min_cosine, max_abs_diff; shapes/cases не пуст → добавить.

### namespace seppia::cli (обёртки)
- **make_phase2_logits_options(base)** — копия base; overrides.drafter = draft::Kind::none; drafter.weights_path/suffix_corpus_path.reset().
- **compute_path_ctx(opt, longest_prompt, path_tokens)** — total = longest_prompt + max(0, path_tokens) + 64; needed = ceil(total/4096)·4096. ctx auto_fit: is_uncapped_auto → auto_uncapped; иначе auto_fit max(ctx.tokens, needed). Иначе fixed max(cur (default 8192), needed).
- argmax_token/argmax_logit_gap/compare_golden_logits — делегирование validate_core.
- **read_logits_binary_header(in)** — magic 8 байт != k_logits_magic → "invalid logits file header". header_bytes (u64): 0 или > 64 MiB → "invalid logits file header length". Чтение header_str; обрыв → "truncated logits file header". json_checked; object с vocab_size и cases-array; vocab_size ∈ (0, 16 Mi] → LogitsBinaryHeader{vocab_size, doc}.

## src/cli/validate.cpp (886 строк)

Команда `seppia validate`: верификация логитов (golden-сравнение, SEPLOG1 binary, JSON), greedy-генерации, спекулятивной инвариантности (gap-анализ), запись golden-референсов. Неймспейс seppia::cli. Зависит от cli/{args,bench_suite,commands,validate_core}.h, core/{os,json}.h, engine/validate.h, seppia/engine.h, models/common/registry.h, text/chat.h, nlohmann/json.

### Анонимный неймспейс — using и хелперы
- using из validate_core: GoldenCase, GoldenDocument, LogitsFileFormat, StageMetrics, Thresholds, Totals, argmax_token, build_summary_json, compare_full_logits, compare_logits, has_json_extension, k_logits_magic, make_stage_fingerprint, parse_golden_document, resolve_thresholds, sniff_logits_format, verify_case_prompt_ids.
- k_gap_edges[5] = {0.1, 0.25, 0.5, 1.0, 2.0}.
- **Gaps** — {tokens, other, over[5], over_margin (size_t), max (double)} — статистика gap'ов argmax по всем токенам.
- **load_json(path)** — json_checked(read_text(path)).
- **prompt_messages(item)** — item.messages → json_checked(dump()); иначе array [{role: user, content: item.prompt}].
- **render_prompt_item(fmt, item, default_effort)** — eff = item.effort ?: default_effort; не пуст → chat_opts.reasoning_effort; fmt.render(prompt_messages, {}, chat_opts).
- **matches_filter(name, filter)** — filter пуст → true; по частям split(filter, ','): name.find(part) != npos → true.
- **run_pieces(opt, cases, tot)** — validate::LogitsSession session(opt). По case: name, prompt_ids; pre_logits = session.prefill_logits(ids); pre = compare_golden_logits(c.prefill, pre_logits); tot.add(pre); printf "<name> prefill (<N> tokens): KL %.3e top1 ok|MISS max|dlogit| %.4f". По decode-шагам: dec_logits = session.decode_logits(input_token, pos); s = compare_golden_logits(step, dec_logits); tot.add; агрегаты sum_kl/max_kl/max_diff/agree/steps; printf "decode (<steps> steps): KL mean/max top1 a/b max|dlogit|".
- **run_generate(opt, cases, tot)** — engine = open_engine(opt). По case: want = greedy_tokens; got через engine->generate(Prompt{ids, {}}, want.size(), greedy{temperature = 0}, {}, chunk-callback). match = общий префикс; s.top1 = (match == want.size()); tot.add(s); printf "generate: <match>/<want> greedy tokens match (prefill/decode s, N tokens)".
- **PathGapResult** — {non_argmax, over_margin (size_t), first_diff (int, −1), max_gap (double)}.
- **check_token_gaps(session, prompt, out, tie_margin, gaps) → PathGapResult** — logits = prefill_logits(prompt); по k: k > 0 → decode_logits(out[k−1], prompt.size() + k − 1); gap = argmax_logit_gap(logits, out[k]); gap == 0 → continue; ++non_argmax; first_diff < 0 → k; max_gap = max; по e ∈ [0,5): gap > k_gap_edges[e] → ++gaps.over[e]; gap > tie_margin → ++over_margin (local и gaps). gaps.tokens += out.size(); gaps.other += non_argmax; gaps.max = max.
- **run_path(opt, cases, path_tokens, with_spec, tie_margin, max_gap_rate, tot, gaps)** — longest = max prompt_ids.size(); opt.overrides.ctx = compute_path_ctx(opt, longest, path_tokens). Этап 1: engine = open_engine(opt); по case: generate(path_tokens, greedy) → emitted[i]; printf "generated <N> tokens at <tok/s>[, <rounds> rounds]". Этап 2: opt = make_phase2_logits_options(opt); session = LogitsSession(opt); по case: r = check_token_gaps(...); margin_ok = max_gap_rate ≥ 0 || max_gap ≤ (with_spec ? tie_margin : 0); s.top1 = (out.size() == path_tokens) && margin_ok && non_argmax ≤ (with_spec ? path_tokens/20 : 0); s.max_diff = max_gap; tot.add(s); printf "path: <N> tokens, <non_argmax> not plain argmax (first at <k>), largest gap <g> logits ok|FAIL".
- **run_record_logits(opt, prompts_path, out_path, decode_steps, effort) → int** — prompts = load_json; fmt = load_chat_format; session = LogitsSession(opt).
  - JSON-ветка (has_json_extension(out_path)): по item: msgs = prompt_messages; rendered = render_prompt_item; pre_logits = prefill_logits(rendered.ids); pre_fp = make_stage_fingerprint(pre_logits); next_tok = argmax_token(pre_logits); total_stages++. decode_steps шагов: pos = rendered.ids.size() + s; dec_logits = decode_logits(next_tok, pos); step_fp = make_stage_fingerprint + input_token + pos; next_tok = argmax; greedy_tokens. entry = {name, messages, effort?, prompt_ids, prefill, decode, greedy_tokens}. doc = {schema_version: 1, family (fam->name ?: "unknown"), checkpoint_id (filename), reference_oracle: "seppia_bf16_eager", max_kl_budget: 0.005, min_top1_agreement: 1.0, cases}; bench::write_json. printf "recorded <stages> stages to <path>". return 0.
  - Бинарная ветка (SEPLOG1): по item: rendered; logits = prefill_logits; vocab_size (первый); stage_logits.push_back; decode_steps шагов: decode_tokens.push_back(next_tok); dec = decode_logits; next_tok = argmax; stage_logits.push_back. header = {vocab_size, cases: [{name, prompt_ids, decode_tokens}]}. create_directories(parent); ofstream binary: magic (8 B) + header_bytes (u64) + header_str + все stage_logits (float-массивы). printf "recorded <stages> stages (<vocab> vocab) to <path>". return 0.
- **eval_shape_totals(label, t, thr) → pair<bool, ordered_json>** — top1 = t.top1_rate(); mean_kl/mean_rmse/mean_cosine; pass = t.passes(thr.max_kl, thr.max_mean_kl, thr.min_top1). printf "  shape <label> PASS|FAIL: <stages> stages, top1 %.4f (<top1>/<stages>), KL mean/max, non_finite, RMSE, cos". json: {pass, stages, top1_matches, top1_rate, mean_kl, max_kl, non_finite_stages, mean_rmse, max_rmse, mean_cosine, min_cosine, max_abs_diff}.
- **run_compare_logits_json(opt, ref_path, overrides..., effort, json_out) → int** — doc = parse_golden_document(load_json(ref_path)); thr = resolve_thresholds(...). any_messages / any_verify_m8 по cases. chat_fmt = any_messages ? load_chat_format : nullopt. session = LogitsSession(opt, enable_multi_shape = any_verify_m8); has_m8 = any_verify_m8 && session.supports_verify_width(8). tot_m1/tot_m8; prompt_ids_match = true; case_reports. По case: messages → verify_case_prompt_ids(*chat_fmt, gc, effort, &rendered_ids); mismatch → prompt_ids_match = false + stderr "case '<name>' prompt_ids mismatch (rendered N != golden M)". case_tot: pre = compare_logits(gc.prefill, session.prefill_logits(gc.prompt_ids)); по decode-шагам: dec_logits = decode_logits(step.input_token, step.pos); m = compare_logits(step.fingerprint, dec_logits). has_m8 && verify_m8 не пуст && dec_toks не пуст → rows_m8 = session.verify_width_logits(gc.prompt_ids, dec_toks, 8); по r < min(rows, verify_m8): tot_m8.add(compare_logits(gc.verify_m8[r], rows_m8[r])). printf per-case; cr = {name, stages, top1_matches, top1_rate, mean_kl, max_kl, non_finite_stages, prompt_ids_match, max_abs_diff}. Итог: (m1_ok, m1_json) = eval_shape_totals("M=1", tot_m1, thr); shapes["m1"]; ok = m1_ok && prompt_ids_match; tot_m8.stages > 0 → shapes["m8"], ok &= m8_ok. printf итоговая строка PASS/FAIL. json_out → bench::write_json(build_summary_json(ok, tot_m1, prompt_ids_match, doc.reference_oracle, shapes, case_reports)). return ok ? 0 : 1.
- **run_compare_logits(opt, ref_path, overrides..., effort, json_out) → int** — sniff_logits_format(ref_path) == json_golden → run_compare_logits_json. Иначе SEPLOG1-путь: thr = {max_kl: override ?: 0.15, max_mean_kl: override ?: 0.02, min_top1: override ?: 0.99}. ifstream binary; read_logits_binary_header; vocab_size; session = LogitsSession(opt, enable_multi_shape = true); has_m8 = supports_verify_width(8); has_r20 = supports_batch_verify(4, 20). read_stage(dst) — resize(vocab_size) + read float-массив; обрыв → "truncated logits tensor data". По case header: ref_stages = 1 + dec_toks.size() стадий; pre = compare_full_logits(ref_stages[0], session.prefill_logits(ids)); по s: compare_full_logits(ref_stages[1+s], decode_logits(dec_toks[s], ids.size() + s)). has_m8 → rows_m8 = verify_width_logits(ids, dec_toks, 8) → tot_m8. has_r20 → rows_r20 = verify_batch_rounds_logits(ids, dec_toks, 4, 5, 2) → по row: step_index ≥ 0 && 1 + step_index < ref_stages.size() → tot_r20.add(compare_full_logits(ref_stages[1+step_index], row.logits)); row.round ≥ 1 → ++r20_round2_stages. printf per-case (KL/top1/RMSE/cos). Итог: m1/m8/r20 eval_shape_totals; r20_doc["round2_stages"]. json_out → build_summary_json(ok, tot_m1, true, "seplog1_binary", shapes, case_reports). return ok ? 0 : 1.
- **run_gen_prompts(opt, prompts_path, gen_tokens, effort, temperature, json_out) → int** — prompts = load_json; fmt = load_chat_format; stop = fmt.stop_ids(); engine = open_engine; live = engine->live_stats(). По item: rendered = render_prompt_item; cap = item.max_tokens ?: gen_tokens; sampling{temperature, seed = 0}; engine->generate(Prompt{rendered.ids, {}}, cap, sampling, stop, callback → out_ids); comp = fmt.parse(out_ids, rendered.prefill_ids); printf "prompt=<N> gen=<N> decode=<s> rounds=<r>". row = {name, prompt_ids, prompt_tokens, generated_tokens, token_ids, content, reasoning, raw_text (decode_lossy), prefill_s, decode_s, ttft_s, spec_rounds, spec_accepted_tokens}. doc = {model_id, gpu_name, max_ctx_tokens, items}; json_out → write_json. return 0.
- **run_verify_path(opt, gen_path, tie_margin, json_out) → int** — gen_doc = load_json; opt = make_phase2_logits_options(opt); session = LogitsSession(opt). По item gen_doc.items: ids = prompt_ids; out = token_ids; r = check_token_gaps(session, ids, out, tie_margin, gaps); printf "verify: <N> tok, <non_argmax> non-argmax (<over> > <margin>), max_gap <g>"; cr = {name, tokens, non_argmax, over_margin, first_diff, max_gap}. ok = gaps.over_margin == 0 && gaps.max ≤ tie_margin. printf PASS/FAIL. json_out → doc {pass, tokens, non_argmax, over_margin, tie_margin, max_gap, non_argmax_rate, cases}. return ok ? 0 : 1.

### validate(argc, argv) → int
- ValidateFlags f; ArgParser("seppia validate", "Verify logits, greedy generation, and speculative invariance."); add_flags; parse. check_flags → invalid_argument → cerr + return 2.
- base = build_engine_options(ap, f.engine); model_path пуст → usage + error; return 2. f.engine.gpu_plan → run_gpu_plan_dry_run(base, has_json, json_path).
- Диспетч: --record-logits (требует --prompts, иначе return 2) → run_record_logits; --compare-logits → run_compare_logits (с ap.given("--max-kl"/"--max-mean-kl"/"--min-top1") и f.json_out); --verify-path → run_verify_path; f.gen_tokens > 0 (требует --prompts) → run_gen_prompts.
- Golden-dir путь: golden_dir = f.golden; !base.edit.ablation_path → fallback golden_dir/ablation.safetensors (exists → установить). manifest = load_json(golden_dir/manifest.json). groups: map<pair<ablated bool, kv::Format>, vector<json>>; по case manifest: matches_filter(name, f.cases_filter); kv_format: c.kv_format → kv::parse (unknown → runtime_error) : c.kv_fp8 → fp8 : bf16; groups[{ablated, kv}].push_back(load_json(golden_dir/c.file)). groups пуст → "no golden cases selected"; return 1.
- with_spec = f.engine.spec || drafter override != none || (ap.given(--drafter) && f.engine.drafter == "auto") || base.drafter.weights_path.
- По group: opt = base; !given(--profile) && preset == auto_pick → preset = none; !ablated → ablation_path.reset(); !given kv override → opt.overrides.kv = group kv; !given dense override → dense_format manifest (parse_dense; unknown → runtime_error) : (dense_fp8 ?: fp8 : bf16); !given(--ctx) → ctx = fixed manifest.max_ctx (default 8192); !given(--prefill-chunk) → prefill_chunk_tokens = manifest.prefill_chunk (default 2048); vision_preference = off; !(generate_mode || path_tokens > 0) || !with_spec → drafter = none. printf "== <abliterated|original> model, <kv> full-attention KV". path_tokens > 0 → run_path; generate_mode → run_generate; иначе run_pieces.
- Итог: top1 = tot.top1_rate(); mean_kl = tot.mean_kl(); skip_kl = generate_mode || path_tokens > 0; ok = tot.passes(f.max_kl, f.max_mean_kl, path_tokens > 0 ? 1.0 : f.min_top1, !skip_kl). path_tokens > 0 → rate = 1e4 · over_margin/tokens; printf "gaps: ..."; max_gap_rate ≥ 0 → ok &= rate ≤ limit. printf итог PASS/FAIL. json_out → build_summary_json(ok, tot, true, manifest.reference_oracle ?: "golden_dir"). return ok ? 0 : 1. catch → fprintf "seppia validate: <what>"; return 1.

## src/cli/warm.cpp (106 строк)

Подготовка warmup-плана: пресеты opencode, загрузка JSON-плана, рендер общего префикса проб. Неймспейс seppia::cli::warm. Зависит от cli/warm.h, cli/opencode.h, core/json.h, core/math.h, core/os.h.

### Анонимный неймспейс
- k_tail_probes = array<sv, 4>: длинный env-блок "\nHere is some useful information...\n<env>\n  Working directory: /", "\n\nZ9", " q", "".
- k_user_probes = array<sv, 4>: {"a", "Z", "1", " ?"}.
- **probe_messages(plan, k) → Json** — msgs = plan.messages; plan.vary_tail → последняя system-строка (role == "system" && content string); нет → invalid_argument "warmup: preset has no system message". k_tail_probes[k] пуст → push {role: system, content: "<env>"}; иначе к content последней system добавить пробу. push {role: user, content: k_user_probes[k]}.

### Публичные функции
- **preset(name) → Plan** — "none" → пустой Plan. Не opencode/opencode-build/opencode-plan → invalid_argument "warmup: unknown preset '<name>' (expected opencode, opencode-build, opencode-plan, none)". Иначе: plan.tools = opencode::tools(name == "opencode-plan" ? Agent::plan : Agent::build); plan.messages = [{role: system, content: opencode::system_prompt()}]; plan.vary_tail = true.
- **load(file) → Plan** — body = json_checked(read_text(file)); не object → "warmup: <file> must hold a JSON object". tools (не null) → array, иначе "warmup: 'tools' must be an array". messages (не null) → array; иначе system (string) → messages = [{role: system, content}]. reasoning_effort → plan.effort. messages и tools пусты → "warmup: <file> has no 'messages', 'system', or 'tools'".
- **prefix(fmt, plan) → vector<int32>** — messages и tools пусты → invalid_argument "warmup: nothing to warm (preset none needs --messages FILE)". opts: reasoning_effort = plan.effort; enable_thinking = true. По k ∈ [0, 4): ids = fmt.render(probe_messages(plan, k), plan.tools, opts).ids; k == 0 → common = ids, shortest = ids.size(); иначе diverge = mismatch(common, ids).first; common.erase(diverge, end); shortest = min. common пуст → runtime_error "warmup: rendered probes share no common token prefix"; common.size() ≥ shortest → "warmup: warmed prefix is not a strict prefix".
- **digest(ids) noexcept** — math::fnv1a64(ids.data(), ids.size_bytes()).

## src/cli/warm.h (29 строк)

`#pragma once`. Неймспейс seppia::cli::warm. Зависит от text/chat.h, nlohmann/json.
- using Json = nlohmann::ordered_json.
- **Plan** — {tools (Json array), messages (Json array), effort (Json), vary_tail = false}.
- Объявления: preset(name) → Plan; load(file) → Plan; prefix(fmt, plan) → vector<int32>; digest(ids) noexcept → uint64.

## src/cli/warmup.cpp (125 строк)

Команда `seppia warmup`: однократный prefill системного промпта + tool-схем агента и парковка KV на NVMe, чтобы turn 1 новой сессии восстанавливал префикс. Неймспейс seppia::cli. Зависит от cli/{args,commands,warm}.h, core/os.h, seppia/engine.h, models/common/registry.h, text/chat.h.

### Анонимный неймспейс
- k_warm_only = {"--preset", "--messages", "--effort"}.
- **serve_command(argc, argv, disk_dir, has_disk_flag) → string** — "seppia serve"; по argv[1..]: "--dry-run" → skip; name = токен до '='; name ∈ k_warm_only → skip (и значение, если не было '='); иначе append. !has_disk_flag → + " --kv-disk <disk_dir>".
- **newest_kv(dir, model_hash) → optional<path>** — stem = hex_u64(model_hash) + "_"; directory_iterator: extension == ".kv" && filename starts_with stem; max last_write_time → best.

### warmup(argc, argv) → int
- WarmupFlags f; ArgParser("seppia warmup", "Prefill an agent's system prompt + tool schemas once and park the KV on NVMe,\nso turn 1 of every new session restores the prefix instead of prefilling it."); add_flags; ap.parse.
- opt = build_engine_options(ap, f.engine, true); check_flags(ap, f, opt). invalid_argument → fprintf "seppia warmup: error: <usage><what>"; return 2.
- f.engine.gpu_plan → run_gpu_plan_dry_run(opt, false).
- plan = f.messages.empty() ? warm::preset(f.preset) : warm::load(path_from_utf8(f.messages)); ap.given("--effort") → plan.effort = f.effort.
- fmt = models::load_chat_format(opt.model_path); ids = warm::prefix(fmt, plan); label = f.messages.empty() ? f.preset : f.messages.
- printf "warmup: <label>  <N> tokens  <M> tools  prefix <hex digest>". f.dry_run → return 0.
- has_disk_flag = ap.given("--kv-disk"); opt.tier.host_mode = disabled. ids.size() < tier.min_park_tokens → runtime_error "prefix has N tokens, below --min-park-tokens M; serve would never restore it".
- engine = open_engine(opt); st = engine->warm_prefix(ids); !st.parked → runtime_error "KV park failed; raise --kv-disk-budget".
- fp = st.fingerprint; kv_file = newest_kv(*tier.disk_dir, fp.model_hash); kv_bytes = file_size ?: 0.
- printf "warmup: prefilled <N> tokens in <s> s (<tok/s> tok/s)"; "warmup: fingerprint model <hex> policy <hex> edit <hex> drafter <hex> kv <kv::name_of>"; "warmup: parked <path> (<MiB> MiB)"; "serve with the same engine flags so the fingerprint matches:\n  <serve_command>".
- return 0. catch → fprintf "seppia warmup: <what>"; return 1.

## src/cli/opencode.cpp (614 строк)

Встроенный system prompt и схемы tool-вызовов агента opencode (для warmup-пресетов и plan). Неймспейс seppia::cli::opencode. Зависит от cli/opencode.h, core/json.h.

### Анонимный неймспейс
- **Tool** — {name (sv), description (sv), parameters (sv), read_only = true}.
- **k_system** — сырой литерал R"oc(...)oc": системный промпт opencode (политика отказа malware, тон/стиль, краткость < 4 строк, проактивность, конвенции кода, запрет комментариев, инструкции по git-commit/PR, code references file:line, примеры-диалоги).
- **k_tools** = array<Tool, 12>: bash (read_only = true), edit (false), webfetch (true), glob (true), grep (true), list (true), read (true), write (false), todowrite (true), todoread (true), task (true), question (true). У каждого — description (инструкции использования) и parameters (JSON-schema draft-07, additionalProperties: false).

### Публичные функции
- **system_prompt() noexcept → sv** — k_system.
- **tools(agent) → Json** — array; по Tool t: agent == plan && !t.read_only → skip; иначе push {type: "function", function: {name, description, parameters: json_checked<Json>(t.parameters)}}.

## src/cli/opencode.h (16 строк)

`#pragma once`. Неймспейс seppia::cli::opencode.
- using Json = nlohmann::ordered_json.
- **enum class Agent** — {build, plan}.
- Объявления: system_prompt() noexcept → string_view; tools(Agent) → Json.

## src/cli/plan_core.h (19 строк)

`#pragma once`. Неймспейс seppia::cli. Зависит от engine/options.h.
- using seppia::PlanHardware; using PlanHardwareProbe = std::function<PlanHardware(const Options&)>.
- Объявления: run_plan_options(options, as_json, probe_hw, out = cout, err = cerr) → int; run_plan(argc, argv, probe_hw, out, err) → int.

## src/cli/plan_core.cpp (81 строка)

Ядро команды `seppia plan`: dry-run GPU/RAM/NVMe-планera памяти. Неймспейс seppia::cli. Зависит от cli/{args,plan_format}.h, engine/options.h, models/common/registry.h.

### run_plan_options(options, as_json, probe_hw, out, err) → int
- validate_options(options) (исключение → catch ниже). model_path пуст → err "seppia plan: error: MODEL path is required"; return 2.
- !probe_hw → "hardware probe unavailable"; return 2. hw = probe_hw(options); hw.devices пуст → "no GPU devices detected"; return 2.
- detected = models::detect_model(model_path); !models::has_runtime(detected.family) → label = arch_name ?: name_of(family); err "unsupported model architecture '<label>'"; return 2.
- selection = plan_model_memory(options, move(detected), hw). selection.drafter_measurement_deferred → err "DFlash2 placement deferred until runtime measurement".
- plan = selection.plan; out << format_plan(plan, as_json) << "\n". !plan.is_feasible → !as_json → err "infeasible: <reject_reason>"; return 2. return 0.
- catch exception → err "seppia plan: error: <what>"; return 2.

### run_plan(argc, argv, probe_hw, out, err) → int
- PlanFlags flags; ArgParser("seppia plan", "Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only)."); add_flags.
- parse_or_throw: HelpRequested → out << ap.help(h.all); return 0. ArgError → err usage + "seppia plan: error: <what>"; return 2.
- opt = build_engine_options(ap, flags.engine); return run_plan_options(opt, flags.as_json, probe_hw, out, err). catch → err; return 2.

## src/cli/plan.cpp (51 строка)

Обвязка команды plan: запись JSON-отчёта в файл и точка входа. Неймспейс seppia::cli. Зависит от cli/{commands,plan_core}.h, core/os.h, engine/live.h.

### run_gpu_plan_dry_run(options, as_json, json_out_path) → int
- json_out_path пуст → run_plan_options(options, as_json, &probe_live_hardware).
- Иначе: ostringstream ss; rc = run_plan_options(options, true, &probe_live_hardware, ss, cerr); payload = ss.str(). payload не пуст → create_directories(parent); tmp_path = json_out_path + ".tmp." + process_id(); FileCloser (fclose); unique_ptr<FILE> out = open_file_write(tmp_path); !out → runtime_error "cannot write <path>"; fwrite != size → "write failed"; sync_file. os::atomic_replace(tmp_path, json_out_path, true). return rc.

### plan(argc, argv) → int — run_plan(argc, argv, &probe_live_hardware).

## src/cli/plan_format.h (11 строк)

`#pragma once`. Неймспейс seppia::cli. Зависит от mem/layout.h.
- format_plan(plan (gpu::MemoryPlan), as_json = false) → string.

## src/cli/plan_format.cpp (246 строк)

Форматирование MemoryPlan: JSON (machine-readable) и текст (человекочитаемо). Неймспейс seppia::cli. Зависит от cli/plan_format.h, core/os.h, core/parse.h, nlohmann/json.

### Анонимный неймспейс
- **layout_record(plan, stage, generation)** — ordered_json: {stage, generation, source_id: hex_u64(plan.source_id), snapshot_id, shape: {ctx_tokens, kv_format: kv::name_of(resolved_kv_format), prefill_chunk_tokens, pool_slots (max_slots), checkpoint_slots, verify_rows (max_spec_verify_rows), neural_slots, suffix_slots, mapped_pages (initial_kv_pages), reserved_pages (reserved_kv_pages), expert_slots[], fetch_slots[], layer_ids[], vram_budget_bytes (или null)}, adjustment: is_feasible ? plan.adjustment : reject_reason, completion: has_unresolved_costs ? "unresolved" : (generation ? "acquired" : "preview")}. По expert_layers: layer_ids.push(layer), expert_slots.push(primary_vram_slots), fetch_slots.push(fetch_scratch_slots).

### format_plan(plan, as_json) → string
- **as_json**: json = {is_feasible, layout_v1: layout_record(plan, "preview", 0), drafter_placement? {format, codebook_format, host_codebooks, compact_tier, full_ring_cap, device_bytes, load_peak_bytes, pinned_host_bytes, neural_slot_bytes, max_neural_slots}, reject_reason, resolved_kv_format, is_embed_host, dense_fp8_repack, dense_fp8_repack_bytes, vision_mode, fitted_ctx_tokens, mem_bw_gbps, resident_layers, total_layers, resident_ratio, elastic_layers (подсчёт is_elastic), expert_ram_bytes, expert_mmap_bytes, expert_disjoint_host_bytes, expert_backing, lm_head_q6, resolved_ple_io, ple_host_ram_bytes, kv_reserved_pages, kv_initial_mapped_pages, kv_floor_pages, resident_pages, kv_resident_disable_reason, kv_elastic_reclaimable_bytes, checkpoint_slots, recommended_max_slots, host_kv_budget_bytes, host_kv_disable_reason, is_wddm, vmm_ram_parking, host_pin_limit_bytes, runtime_pin_overhead_bytes, resolved_spill_mode, has_spilled_experts, spill_mode_fallback_reason, spec? {kind, is_auto, max_verify_nodes, initial_mtp_depth, drafter_format, summary}, cards[] {device_id, vram_floor_bytes, static_weights_bytes, expert_vram_bytes, kv_reserved_bytes, kv_initial_mapped_bytes, scratch_and_graph_bytes, estimated_free_vram_bytes, expert_slots_total}, expert_layers[] {layer, fetch_scratch_slots, primary_vram_slots, peer_device_id, peer_vram_slots, ram_slots, nvme_slots, is_elastic}, max_startable_ctx_by_fmt (по kv::k_format_count)}. dump(2).
- **текст**: "GPU Memory Plan: FEASIBLE|INFEASIBLE (<reason>)"; строка "kv_format=... ctx=... embed_host=on|off dense_fp8_repack=... vision=... rec_max_slots=N" (или requested_kv_format при !feasible); !feasible && refusal.shortfall_bytes > 0 → " shortfall=<MiB> MiB"; lm_head_q6 → " lm_head_q6=on"; uses_kv_resident() → " kv_resident=<pages>p"; has_spilled_experts → " spill_mode=... expert_backing=[(fallback_reason)]". total_layers > 0 → "  residency: spilled (R/T VRAM, P%) | resident (R/T)[, embed_host=on]". spec_plan → "  spec: <label|off|off (user)|name>". "  host_ram: expert_pinned=<GiB> GiB[, expert_mmap=<GiB> GiB (disjoint_off_gpu=<GiB> GiB)][, kv_budget=<GiB> GiB[(<disable_reason>)]][, ple=<GiB> GiB (<io>)]". По card: "  gpu[<id>]: static=<GiB> GiB, experts=<GiB> GiB (<slots> slots), kv_init=<MiB> MiB (res=<MiB> MiB), scratch=<MiB> MiB, floor=<MiB> MiB, est_free=<GiB> GiB[, bw=<bandwidth>]" (bw только для idx == 0).

## src/cli/sampling_defaults.h (23 строки)

`#pragma once`. Неймспейс seppia::cli::sampling. Зависит от seppia/engine.h.
- **enum class Origin : uint8** — {builtin, generation_config, gguf}.
- **Defaults** — {values (Sampling), origin = Origin::builtin}.
- Объявления: load(model_path) → Defaults; label(Origin) noexcept → string_view; describe(Sampling) → string.

## src/cli/sampling_defaults.cpp (129 строк)

Загрузка sampling-дефолтов из чекпойнта (GGUF general.sampling.* или generation_config.json). Неймспейс seppia::cli::sampling. Зависит от cli/sampling_defaults.h, weights/io/{checkpoint,gguf}.h, core/log.h, core/json.h.

### Анонимный неймспейс
- k_max_repeat_penalty = 1e9.
- **in_range(v, lo, hi, open_lo)** — (open_lo ? v > lo : v ≥ lo) && v ≤ hi.
- **clamp_int(v)** — clamp int64 → int.
- **read_gguf_kv(file, s) → bool** — found = false. read_f(key, lo, hi, dst, open_lo): kv_f64(key) → found = true; in_range → dst = float. Keys: general.sampling.temp [0,2] → temperature; top_p (0,1] → top_p; min_p [0,1]; top_k (kv_i64): found = true; > 0 → optional clamp_int, иначе nullopt. penalty_last_n (kv_i64): last_n; == 0 → return found. penalty_repeat (0, 1e9) → repeat_penalty; last_n ≥ −1 → repeat_last_n = clamp_int.
- **read_generation_config(raw_json, s) → bool** — json_checked; read_f(key, lo, hi, dst): number && in_range → dst. Keys: temperature [0,2]; top_p (0,1]; top_k (integer: > 0 → clamp, иначе nullopt); min_p [0,1]; presence_penalty [−2,2]; frequency_penalty [−2,2]; repetition_penalty (0,1e9] → repeat_penalty; repeat_penalty (то же поле). Исключение → false.

### Публичные функции
- **load(model_path) → Defaults** — resolved = checkpoint::resolve_model_path (исключение → дефолтный Defaults). open_gguf_meta(resolved) → read_gguf_kv → origin = gguf; runtime_error → log::warn "cannot read GGUF sampling defaults: <what>" + дефолт. Иначе read_optional_meta_text(resolved, "generation_config.json") → read_generation_config → origin = generation_config.
- **label(origin)** — gguf → "gguf general.sampling"; generation_config → "generation_config.json"; builtin → "built-in".
- **describe(s)** — "temperature=%.2f top_p=%.2f top_k=%s|off min_p=%.2f presence_penalty=%.2f frequency_penalty=%.2f repeat_penalty=%.2f repeat_last_n=%d".

## src/cli/ppl_eval.h (64 строки)

`#pragma once`. Неймспейс seppia::cli::ppl_eval. Зависит от seppia/engine.h, nlohmann/json.

### Структуры
- **KahanSum** — {sum, comp (double)}. add(x): y = x − comp; t = sum + y; comp = (t − sum) − y; sum = t (компенсированное суммирование).
- **CorpusDoc** — {id, domain, text, token_ids (vector<int32>), has_token_ids = false, eval_start = 1}.
- **EvalSpan** — {win_start, start_t, win_end (size_t)} — окно и границы оцениваемых токенов.
- **WindowPlan** — {window_tokens = 2, stride_tokens = 1, prefill_eval_stride = 0, prefill_tail_tokens = 0, max_tokens = 0}.

### Объявления
- split_csv(csv) → vector<string>; domain_selected(domain, filters) → bool; parse_json_docs(root) → vector<CorpusDoc>; load_corpus(path) → vector<CorpusDoc>; cross_entropy_nll(logits, target) → double; digest_tokens(ids) noexcept → uint64; format_hex64(value) → string; plan_spans(seq_tokens, eval_start, plan) → vector<EvalSpan>; make_ppl_options(base, vision_flag_given, vision_path_flag_given) → Options.

## src/cli/ppl_eval.cpp (213 строк)

Реализация ppl-хелперов: парсинг корпуса, кросс-энтропия, планирование окон, опции движка. Неймспейс seppia::cli::ppl_eval. Зависит от cli/ppl_eval.h, core/{math,os,json}.h.

### Анонимный неймспейс
- **find_doc_array(root)** — root array → сам; object с "documents"/"items"/"samples" (array) → он; иначе nullptr.
- **parse_single_doc(item, idx) → CorpusDoc** — id = to_string(idx), domain = "default". string → text. Не object → runtime_error "corpus entry N must be an object or string". id (не null): string → id; иначе dump(). name (string) → id. domain (string). token_ids (array) → token_ids + has_token_ids; иначе text (string); иначе runtime_error "missing string 'text' or integer array 'token_ids'". eval_start: > 1 → size, иначе 1.

### Публичные функции
- **split_csv(csv)** — parse::split по ','; trim_ascii; непустые части.
- **domain_selected(domain, filters)** — filters пуст → true; domain.find(f) != npos → true.
- **parse_json_docs(root)** — find_doc_array; nullptr → runtime_error "JSON corpus must be an array of {domain, text|token_ids} objects (or an object with a documents/items/samples array)". По элементам parse_single_doc.
- **load_corpus(path)** — raw = read_text; ext == ".json" → parse_json_docs(json_checked). Иначе: первый не-whitespace символ '[' или '{' → try_json_checked + find_doc_array → parse_json_docs. Иначе single doc {id: filename, domain: "default", text: raw}.
- **cross_entropy_nll(logits, target)** — target вне [0, size) → out_of_range "target token id N out of vocab range M". max_v по logits (!isfinite → runtime_error "non-finite logit in cross_entropy_nll"); sum_exp = Σ exp(v − max_v); lse = max_v + log(sum_exp); return lse − logits[target].
- **digest_tokens(ids)** — h = k_fnv1a64_offset; по id: 4 байта LE (u32); h = fnv1a64(b, 4, h).
- **format_hex64(value)** — "%016llx".
- **plan_spans(seq_tokens, eval_start, plan) → vector<EvalSpan>** — window < 2 || stride < 1 || stride ≥ window → invalid_argument "ppl: window must be >= 2 and stride must be in [1, window - 1]". prefill_eval_stride > 0 && prefill_tail_tokens > 0 → "ppl: --prefill-eval and --prefill-tail are mutually exclusive". seq_tokens < 2 → {}. start = clamp(eval_start, 1, seq); start ≥ seq → {}. remaining = max_tokens ?: max.
  - prefill_eval_stride > 0: по t = start; t < seq && remaining > 0; t += stride: ws = t > window ? t − window : 0; span {ws, t, t+1}; --remaining.
  - prefill_tail_tokens > 0: tail = min(tail_tokens, window − 1); s = seq > tail ? max(start, seq − tail) : start; we = s + min(seq − s, remaining); we > s → ws = we > window ? we − window : 0; span {ws, s, we}.
  - Иначе (decode): next_t = start; пока next_t < seq && remaining > 0: we = next_t < window ? min(seq, window) : min(seq, next_t + stride); we = next_t + min(we − next_t, remaining); ws = we > window ? we − window : 0; span {ws, next_t, we}; remaining −= we − next_t; next_t = we.
- **make_ppl_options(base, vision_flag_given, vision_path_flag_given)** — opt = base; drafter = none; weights_path/suffix_corpus_path reset; !vision_flag_given && !vision_path_flag_given && !vision_path → vision_preference = off.

## src/cli/ppl.cpp (276 строк)

Команда `seppia ppl`: точный teacher-forced cross-entropy NLL и perplexity через LogitsSession. Неймспейс seppia::cli. Зависит от cli/{args,bench_suite,commands,ppl_eval}.h, core/{math,os}.h, engine/validate.h, seppia/engine.h, text/tokenizer.h, nlohmann/json.

### Анонимный неймспейс
- **DomainAgg** — {docs (int), tokens (size_t), nll (KahanSum)}.
- **DocScore** — {scored_tokens, prefill_tokens (size_t), nll (KahanSum)}.
- **EvalResult** — {window, stride, vocab_size, total_docs (int), total_tokens, total_prefill_tokens (size_t), elapsed_s (double), corpus_digest = k_fnv1a64_offset (uint64), eval_mode (string), total_nll (KahanSum), by_domain (map<string, DomainAgg>), doc_reports (ordered_json array)}.
- **resolve_doc_tokens(doc, tok, allow_special, add_bos) → vector<int32>** — has_token_ids → token_ids. Иначе ids = tok->encode(text, allow_special); add_bos && bos_token_id → если ids пусты или front != bos → insert bos в начало.
- **validate_token_ids(ids, vocab_size, doc_id)** — ids[i] вне [0, vocab_size) → out_of_range "doc '<id>' token[i]=N out of vocab range [0, V)".
- **score_spans(session, ids, spans) → DocScore** — record(logits, target): nll.add(cross_entropy_nll(logits, target)); ++scored_tokens. По span: prefix_len = start_t − win_start; logits = prefill_logits(ids.subspan(win_start, prefix_len)); prefill_tokens += prefix_len; record(logits, ids[start_t]). По t ∈ [start_t + 1, win_end): rel_pos = (t − 1) − win_start; logits = decode_logits(ids[t−1], rel_pos); record(logits, ids[t]).
- **load_tokenizer_if_needed(model_path, docs, filters) → optional<Tokenizer>** — первый выбранный домен-документ без token_ids → Tokenizer::load(model_path); иначе nullopt.
- **evaluate_corpus(opt, args, docs, filters) → EvalResult** — tok = load_tokenizer_if_needed; session = LogitsSession(opt); max_ctx = session.max_ctx_tokens(); max_ctx < 2 → runtime_error "seppia ppl requires max_ctx >= 2". res.window = args.window > 0 ? clamp(window, 2, max_ctx) : max_ctx; res.stride = args.stride > 0 ? clamp(stride, 1, window − 1) : max(1, window/2); res.vocab_size = session.vocab_size(); eval_mode = prefill_eval_stride > 0 ? "prefill_eval" : (prefill_tail_tokens > 0 ? "prefill_tail" : "decode"); max_tokens = args.max_tokens ?: 0. По документам: !domain_selected → skip; max_tokens > 0 && total_tokens ≥ max_tokens → break. ids = resolve_doc_tokens; plan = WindowPlan{window, stride, prefill_eval_stride, prefill_tail_tokens, max_tokens ? max_tokens − total_tokens : 0}; spans = plan_spans(ids.size(), eval_start, plan); пусто → skip. validate_token_ids; sc = score_spans; doc_digest = digest_tokens(ids); corpus_digest = hash_combine; ++total_docs; total_tokens += scored; total_prefill_tokens += prefill; total_nll.add(sc.nll.sum). by_domain[doc.domain]: ++docs, += tokens, nll.add. doc_reports.push({index, id, domain, total_tokens, token_ids_fnv1a64 (hex), eval_start (clamp 1..size), scored_tokens, sum_nll, mean_nll, ppl = exp(mean_nll)}). elapsed_s.
- **print_domain_summary(by_domain) → ordered_json** — заголовок "domain docs tokens mean_nll ppl"; по домену: mean_nll = tokens > 0 ? nll/tokens : 0; ppl = exp(mean_nll); printf; reports.push({domain, docs, tokens, sum_nll, mean_nll, ppl}).
- **emit_ppl_report(opt, args, res)** — overall_mean = total_nll/total_tokens; overall_ppl = exp(mean); tok_per_s = elapsed > 0 ? tokens/elapsed : 0; domain_reports = print_domain_summary; printf "OVERALL" строку с (%.2fs, %.1f tok/s, mode=, win=, stride=). args.out_path пуст → return. Иначе bench::write_json: {model, corpus, mode, prefill_eval_stride, prefill_tail_tokens, prefill_tokens_processed, corpus_token_ids_fnv1a64, vocab_size, window, stride, docs, tokens, sum_nll, mean_nll, ppl, elapsed_s, tok_per_s, domains, documents}.

### ppl(argc, argv) → int
- PplFlags args; ArgParser("seppia ppl", "Compute exact teacher-forced cross-entropy NLL and perplexity via LogitsSession."); add_flags; parse.
- opt = build_engine_options(ap, args.engine); check_flags(args, opt, args.engine.gpu_plan) → invalid_argument → usage + error; return 2.
- opt = ppl_eval::make_ppl_options(opt, ap.given("--vision"), ap.given("--vision-path")); args.engine.gpu_plan → run_gpu_plan_dry_run(opt, has_out, out_path).
- docs = ppl_eval::load_corpus(path); filters = split_csv(args.domains_filter); res = evaluate_corpus. res.total_tokens == 0 → stderr "seppia ppl: no scoreable tokens found in <corpus>"; return 1. emit_ppl_report. return 0.
- catch → fprintf "seppia ppl: <what>"; return 1.

# Том deep_07: engine / image / serve / text

## src/engine/grammar_async.cpp (316 строк)

Асинхронный воркер грамматики (XGrammar TokenConstraint): prefetched bitmask на слот, double-buffering, пул воркеров. Неймспейс seppia::engine. Зависит от engine/grammar_async.h, core/check.h, core/os.h.

### Анонимный неймспейс
- **resolve_worker_threads(requested) noexcept** — requested > 0 → min(requested, k_grammar_async_max_workers); иначе clamp(effective_cpu_count()/4, 1, max_workers).
- **ensure_bank_capacity(words, stride_words)** — size < stride_words → resize(stride_words, 0xFFFFFFFF).
- **fill_bank_bitmask(constraint, dst_words, word_count, stride_words) → bool** — constraint/dst null || word_count ≤ 0 || !is_active → false. fill_n(dst, stride_words, 0xFFFFFFFF); return constraint->fill_bitmask(dst_words, word_count).

### GrammarAsyncWorker
- **ctor(max_slots, worker_threads)** — max_slots_ = clamp(max_slots, 1, k_max_slots); slots_(max_slots_); thread_count = resolve_worker_threads; workers_.emplace_back(worker_main) × thread_count. **dtor** — shutdown().
- **prefetch(slot_id, request_id, seq_tokens, constraint, word_count, stride_words)** — SEPPIA_CHECK: slot_id ∈ [0, max_slots_); word_count ∈ [0, k_max_bitmask_words]; stride_words ∈ [word_count, k_max_bitmask_words]. constraint null || word_count ≤ 0 || !is_active → cancel_slot(slot_id), return. Под mu_: is_stopping_ → return; slot = slots_[slot_id]; done_cv_.wait(state != running); is_stopping_ → return. dropped_constraint = move(slot.job_constraint); ++slot.generation; back_bank = front_bank ^ 1; bank = banks[back_bank]; ensure_bank_capacity; bank.is_valid = false; bank.error = nullptr. slot.job_request_id/seq_tokens/constraint/word_count/stride_words/bank = back_bank; state = queued; queue_.push_back({slot_id, generation}). work_cv_.notify_one().
- **acquire(slot_id, request_id, seq_tokens, constraint, word_count, stride_words) → GrammarBitmaskView** — те же SEPPIA_CHECK. Под mu_: state == queued → ++generation; dropped = move(job_constraint); state = idle. state == running → done_cv_.wait(state != running). state == ready → ready_bank = job_bank; bank = banks[ready_bank]; state = idle; is_match = bank.is_valid && bank.request_id == request_id && bank.seq_tokens == seq_tokens && bank.constraint_ptr == constraint && bank.word_count == word_count && bank.stride_words == stride_words. is_match → front_bank = ready_bank; job_error = move(bank.error); bank.error = nullptr; has_mask = bank.has_mask; words_ptr = bank.words.data(); unlock; job_error → rethrow_exception; return view{words = has_mask ? words_ptr : nullptr, word_count, stride_words, has_mask, is_async_hit = true}. Не match → bank.is_valid = false; bank.error = nullptr. constraint null || word_count ≤ 0 → пустой view. Иначе: next_front = front_bank ^ 1; front_bank = next_front; bank = banks[next_front]; ensure_bank_capacity; is_valid = false; error = nullptr; fallback_dst = bank.words.data() (под lock). Вне lock: has_mask = fill_bank_bitmask(constraint, fallback_dst, word_count, stride_words); return view{..., is_async_hit = false}.
- **cancel_slot(slot_id) noexcept** — slot_id вне диапазона → return. Под mu_: ++generation; queued → dropped = move(job_constraint), state = idle; running → done_cv_.wait(state != running); иначе state = idle. По банкам: is_valid = false; error = nullptr.
- **cancel_all() noexcept** — Под mu_: queue_.clear(); по слотам: ++generation; queued → dropped constraints, state = idle; ready → state = idle; банки сбрасываются. done_cv_.wait пока все state != running.
- **shutdown() noexcept** — Под mu_: is_stopping_ → return; is_stopping_ = true; queue_.clear(); по слотам (как cancel_all, но running не ждём). work_cv_.notify_all(). join всех workers; workers_.clear().
- **worker_main() noexcept** — цикл: Под mu_: work_cv_.wait(is_stopping_ || !queue_.empty()); queue пуст → is_stopping_ ? return : continue. item = queue_.front(); pop_front; slot_id вне диапазона → continue; slot.state != queued || slot.generation != item.generation → continue. slot.state = running; захват job-параметров (request_id, seq_tokens, constraint move, word_count, stride_words, bank_index, dst_words = banks[bank_index].words.data()). Вне lock: try has_mask = fill_bank_bitmask(...) catch → error = current_exception. Под lock_guard: slot.generation == generation && !is_stopping_ → bank.request_id/seq_tokens/constraint_ptr (constraint.get())/word_count/stride_words/has_mask/error move; bank.is_valid = true; slot.state = ready. Иначе bank.is_valid = false; error = nullptr; slot.state = idle. done_cv_.notify_all().

## src/engine/grammar_async.h (111 строк)

`#pragma once`. Неймспейс seppia::engine. Зависит от models/common/batch.h, seppia/engine.h.

### Константы и view
- k_grammar_async_max_slots = models::k_max_active_slots; k_grammar_async_max_workers = 4; k_grammar_async_max_bitmask_words = 1 << 20.
- **GrammarBitmaskView** — {words (const uint32_t*), word_count, stride_words (int), has_mask, is_async_hit (bool)}. static_assert trivially_copyable && !polymorphic.

### class GrammarAsyncWorker
- ctor(max_slots = k_max_slots, worker_threads = 0); dtor noexcept; copy/move deleted.
- prefetch(slot_id, request_id, seq_tokens, shared_ptr<TokenConstraint>, word_count, stride_words); acquire(slot_id, request_id, seq_tokens, TokenConstraint*, word_count, stride_words) → GrammarBitmaskView; cancel_slot(slot_id) noexcept; cancel_all() noexcept; shutdown() noexcept; max_slots() noexcept; worker_count() noexcept.
- Приватно: **SlotJobState : uint8** — {idle = 0, queued, running, ready}. **SlotBuf** — {words (vector<uint32>), request_id (u64), seq_tokens (int, −1), constraint_ptr (const TokenConstraint*), word_count, stride_words, has_mask, is_valid (bool), error (exception_ptr)}. **SlotEntry** — {banks (array<SlotBuf, 2>), front_bank (u8), state, generation (u64), job_request_id, job_seq_tokens, job_constraint (shared_ptr), job_word_count, job_stride_words, job_bank (u8, = 1)}. **QueueItem** — {slot_id (i32, −1), generation (u64)}. worker_main() noexcept.
- Поля: max_slots_ (int); mu_ (mutable mutex); work_cv_, done_cv_; is_stopping_ (bool); slots_ (vector<SlotEntry>); queue_ (deque<QueueItem>); workers_ (vector<thread>).

## src/engine/kv_hash.cpp (259 строк)

SHA-256 и хеши KV-страниц/изображений для KV-пула. Неймспейс seppia. Зависит от engine/kv_pool.h, core/math.h.

### Анонимный неймспейс
- **k_sha256_round** — array<uint32, 64> раундовых констант SHA-256 (0x428a2f98 ... 0xc67178f2).
- **rotr32(v, bits)** — (v >> bits) | (v << (32 − bits)).
- **class Sha256** — потоковый SHA-256:
  - **update(data, len_bytes)** — total_bytes_ += len. buf_len_ > 0 → take = min(len, 64 − buf_len_); memcpy в buf_; buf_len_ += take; buf_len_ == 64 → compress + buf_len_ = 0. Пока off + 64 ≤ len → compress(data + off), off += 64. Хвост → buf_.
  - **update_u32_le(v)** — 4 байта LE → update. **update_u64_le(v)** — два u32 LE (младшее слово первым).
  - **finish() → array<u64, 4>** — bit_len = total_bytes·8; pad 0x80; buf_len_ > 56 → 64 − buf_len_ нулей; иначе 56 − buf_len_ нулей; 8 байт длины big-endian; state → 4×u64 big-endian (state[2i] << 32 | state[2i+1]).
  - **compress(block[64])** — w[0..16) из block big-endian; w[16..64): s0 = rotr(w[i−15], 7) ^ rotr(w[i−15], 18) ^ (w[i−15] >> 3); s1 = rotr(w[i−2], 17) ^ rotr(w[i−2], 19) ^ (w[i−2] >> 10); w[i] = w[i−16] + s0 + w[i−7] + s1. Инициализация a..h = state_. 64 раунда: s1 = Σ rotr(e, 6/11/25); ch = (e & f) ^ (~e & g); temp1 = h + s1 + ch + k[i] + w[i]; s0 = Σ rotr(a, 2/13/22); maj = (a&b)^(a&c)^(b&c); temp2 = s0 + maj; сдвиг h=g, g=f, f=e, e=d+temp1, d=c, c=b, b=a, a=temp1+temp2. state_[i] += a..h.
  - state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19}; buf_[64]; buf_len_; total_bytes_.

### Публичные функции
- **sha256_bytes(data) → array<u64, 4>** — Sha256; data не пуст → update; finish.
- **compute_image_rgb_digest(width_px, height_px, rgb, grid) → array<u64, 4>** — d = grid.dims(height, width); update_u32_le: width, height, d.rows, d.cols, grid.tile_px, row_extra_tokens, image_extra_tokens, max_side_px, resize_policy; rgb не пуст → update(rgb); finish.
- **compute_image_digests(images, grid) → vector<tier::ImageDigest>** — grid.tile_px ≤ 0 → invalid_argument "tile_px must be > 0". По img: !rgb || height ≤ 0 || width ≤ 0 || token_pos < 0 → "invalid PromptImage metadata"; rgb.size() != height·width·3 → "RGB buffer size mismatch". digest = (cached_digest.valid && cached_digest.grid == grid) ? cached.sha256 : compute_image_rgb_digest(...). push {token_pos, d.tokens, digest}.
- **compute_page_image_digest(page_start_token, page_tokens, images, has_image_out) noexcept → array<u64, 4>** — has_image_out = false; images пусты || page_tokens ≤ 0 → {}. page_end = start + tokens. По img: token_count ≤ 0 → skip; img_end = start_token + token_count; пересечение [start_token, img_end) с [page_start, page_end) → первый: update_u32_le(page_start_token), update_u32_le(page_tokens); затем update_u32_le(img.start_token), update_u32_le(img.token_count), по word: update_u64_le. Не найден → {}. Иначе has_image_out = true; finish.
- **kv_page_chain_hash(parent_hash, tenant_ns, has_image, image_digest, tokens) noexcept → uint64** — h = splitmix64(parent_hash ^ tenant_ns). has_image → h = splitmix64(h ^ 0xd1b54a32d192ed03); по word: h = splitmix64(h ^ word). По токенам парами: lo = u32(tokens[i]), hi = u32(tokens[i+1]); h = splitmix64(h ^ (lo | (hi << 32))). Нечётный остаток → h = splitmix64(h ^ u32(tokens[i])).

## src/engine/kv_pool.cpp (1896 строк)

Ядро KV-пула: radix-дерево страниц KV с chain-хэшами, checkpoint-слоты, eviction (LRU + tiered), COW, seal/dedup, preempt. Неймспейс seppia. Зависит от engine/kv_pool.h, core/math.h.

### Анонимный неймспейс
- **require_logic(cond, msg)** — !cond → logic_error. **require_arg(cond, msg)** — !cond → invalid_argument.
- **any_image_overlaps_range(start_token, token_count, images)** — images пусты || token_count ≤ 0 → false; любое пересечение [img.start_token, img_end) с [start_token, range_end) → true.
- **node_page_has_image(node, page_idx)** — node.has_any_image && node.page_has_image[page_idx] != 0.
- **compact_node_images(node)** — has_any_image && все флаги нулевые → has_any_image = false; page_has_image/page_image_digests.clear().
- **CheckpointVictimCandidate** — {ckpt_slot, tenant_ns, last_used_tick, tokens, redundant_distance_tokens = INT32_MAX, is_intermediate, is_ancestor, is_redundant, is_slot_prompt_end}.
- **mark_redundant_candidates(candidates, near_dup_tokens, shared_prefix_tokens)** — по парам i,j (один tenant): j_dominates = j.is_ancestor || j.tokens > i.tokens || (равно && j.last_used_tick > i.last_used_tick); |i.tokens − j.tokens| ≤ near_dup_tokens; shared = shared_prefix_tokens(i, j) > 0; dist_i = i.tokens − shared; dist_j = j.tokens − shared; оба ≤ near_dup_tokens → i.is_redundant = true; redundant_distance_tokens = min(cur, dist_i + dist_j).
- **select_checkpoint_victim(candidates, target_tokens) → int32** — пусто → −1. ancestor_order: индексы is_ancestor, sort по (tokens возр., last_used_tick возр.). merged_gap[k] = max(0, next_pos − prev_pos) (границы: 0 и target_tokens). **victim_tier(c)**: is_slot_prompt_end → 5; !is_ancestor → (is_intermediate ? 0 : is_redundant ? 1 : 3); ancestor → (is_intermediate ? 2 : 4). Выбор минимального tier; внутри tier 1 — min redundant_distance, затем tick; tier 2/4 — min merged_gap, затем tick; иначе — min tick. Возврат candidates[best_idx].ckpt_slot.

### Конструктор KvPool(config)
- require_arg: page_tokens > 0; min_prefix_align_tokens ≥ page_tokens && кратен page_tokens; max_slots ∈ [1, k_max_active_slots]; mapped_pages ≥ 0 && ≤ reserved_max_pages; grow_step_pages > 0; checkpoint_slots ≥ 0.
- mapped_pages_ = cfg.mapped_pages; pages_.resize(reserved_max_pages); первые mapped_pages_ → state = Free, free_pages_.push; free_page_count_. slots_.resize(max_slots); nodes_.emplace_back (корень, is_alive = true); alive_radix_nodes_ = 1; checkpoints_.resize(checkpoint_slots); free_checkpoint_slots_ = [slots−1 .. 0].

### Вспомогательные
- **images_match_prefix(prefix_tokens, expected, actual)** — expected-итератор next_expected (пропуск start_token ≥ prefix_tokens); по actual: start_token ≥ prefix_tokens → skip; exp == null || *exp != img → false. В конце next_expected() == null.
- **effective_tenant(tenant_ns)** — tier::effective_tenant_ns(cfg.isolation, tenant_ns).
- **align_down_tokens(tokens, align)** — tokens ≤ 0 → 0; (tokens/align)·align.
- **align_down_pages(page_count)** — align_pages = min_prefix_align_tokens/page_tokens; ≤ 0 → 0; (count/align_pages)·align_pages.
- **alloc_node_locked()** — free_nodes_ не пуст → pop + nodes_[id] = RadixNode{}; иначе id = nodes_.size(), emplace_back. is_alive = true; ++alive_radix_nodes_.
- **free_node_locked(node_id)** — nodes_[id] = RadixNode{}; free_nodes_.push_back; −−alive_radix_nodes_.
- **compact_nodes_if_quiescent_locked()** — active_slot_count_ != 0 → return. limit = max(1, alive_radix_nodes_)·4 + 256; nodes_.size() ≤ limit → return. Пока size > 1 && !back.is_alive → pop_back. free_nodes_.clear(); перестройка: по nid ∈ [1, size): !is_alive → free_nodes_.push_back.
- **link_child_locked(parent_id, child_id)** — key = child.page_chain_hashes.front(); parent.children: нет ключа → child.hash_next = invalid, emplace; есть → child.hash_next = old head, head = child. child.parent = parent_id; ++parent.child_count.
- **unlink_child_locked(parent_id, child_id)** — найти bucket по front-хэшу (require_logic); обход hash_next-цепи до child (require_logic); prev == invalid → head == child ? (child.hash_next invalid ? erase : head = hash_next) : prev.hash_next = child.hash_next; child.hash_next/parent = invalid; −−child_count.
- **find_child_at_page_locked(parent_id, parent_hash, tenant_ns, tok_off, tokens, images)** — p0_digest = compute_page_image_digest(tok_off, page_tokens, images, p0_has_img); p0_toks = tokens.subspan(tok_off, page_tokens); p0_hash = kv_page_chain_hash(parent_hash, tenant_ns, p0_has_img, p0_digest, p0_toks). parent.children.find(p0_hash); по цепи hash_next: child.tenant_ns == tenant_ns && node_page_has_image(child, 0) == p0_has_img && (!p0_has_img || digest match) && memcmp(tokens, p0_toks) == 0 → child. Иначе invalid.
- **match_edge_pages_locked(child, tok_off, edge_limit, tokens, images)** — edge_limit ≤ 1 → 1. edge_has_img = child.has_any_image || any_image_overlaps_range(tok_off, edge_limit·page_tokens, images). Без изображений: memcmp остатка (edge_limit−1)·page_tokens токенов; совпало → edge_limit; иначе 1 + (mismatch offset)/page_tokens. С изображениями: по k ∈ [1, edge_limit): k_has_img/k_digest; рассогласование флагов или digest или memcmp → break; иначе ++matched.
- **release_checkpoint_slot_locked(ckpt_id)** — вне диапазона || !is_live → return. clear_prompt_end_pin_locked(ckpt_id). owner > 0 && alive → ckpt_pin_count > 0 → −−; direct_ckpt_slot == ckpt_id → −1. По tail_pages: require_logic(checkpoint_slot == ckpt_id && refcount == 0 && radix_node == invalid); checkpoint_slot = −1; −−cached_unpinned_page_count_; retire_page_locked. next_epoch = ++page_epoch_; ckpt = CheckpointSlot{} + epoch; free_checkpoint_slots_.push_back(ckpt_id). owner alive → schedule_evict_if_eligible_locked(owner).
- **release_checkpoints_for_node_locked(node_id, out_evicted)** — node_id ≤ 0 → return. По всем ckpt: is_live && owner_radix_node == node_id → out_evicted && is_restorable → collect_path_pages_locked + tail_pages → KvEvictedCheckpoint{slot, tenant, tokens.size, is_intermediate, pages, tokens, images}; release_checkpoint_slot_locked(c).
- **node_has_active_pinned_checkpoint_locked(node_id)** — node_id ≤ 0 → false; ckpt_pin_count ≤ 0 → false; по ckpt: is_live && owner == node_id && (state == staging || is_checkpoint_in_use_locked(c)) → true.
- **node_depth_tokens_locked(node_id)** — сумма pages.size() по цепи parent → ·page_tokens.
- **is_strict_ancestor_node_locked(ancestor_id, descendant_id)** — любой ≤ 0 или равны → false; обход parent-цепи descendant → ancestor найден.
- **node_lca_depth_tokens_locked(a, b)** — a/b ≤ 0 → 0; path_a = цепь a; первый узел цепи b, встречающийся в path_a → node_depth_tokens_locked(cur); иначе 0.
- **evict_one_checkpoint_leaf_locked(need_pages, skip_active_pinned) → int** — kv::is_sealed(cfg.kv_format) → 0. victim_node/victim_pinned/victim_intermediate/victim_tick. По restorable ckpt с owner > 0: owner alive && child_count == 0 && self_pin_count == 0; is_pinned = is_checkpoint_pinned_by_active_slot_locked(c); skip_active_pinned && is_pinned → skip. better = (нет victim) || (!is_pinned && victim_pinned) || (равно pinned && intermediate лучше) || (равно && tick < victim_tick). Нет victim → 0. node_pages = owner.pages.size(); reclaimed_before = free_page_count_ + retiring_page_count_. branch_mode == any_page && need_pages < node_pages → trim_leaf_tail_locked(victim, need_pages); иначе evict_leaf_node_locked(victim). Возврат дельты.
- **evict_one_seal_checkpoint_locked(protected_ckpt, skip_active_pinned, out_evicted) → int** — !is_sealed → 0. По ckpt != protected_ckpt: restorable; is_pinned = is_checkpoint_in_use_locked(c); better-критерий тот же (tick = ckpt.last_used_tick). Нет victim → 0. out_evicted → collect_path_pages_locked(owner) + tail_pages → KvEvictedCheckpoint. reclaimed = tail_pages.size(); release_checkpoint_slot_locked(victim); ++evictions_.
- **split_node_locked(node_id, split_pages) → int32** — prefix_id = alloc_node_locked(); node/prefix. old_parent = node.parent; unlink_child_locked(old_parent, node_id). prefix.tenant_ns/last_used_tick; prefix.pages = node.pages[0..sp); prefix.tokens = node.tokens[0..sp·page_tokens); prefix.page_chain_hashes[0..sp). has_any_image → page_has_image/page_image_digests[0..sp), erase у node; compact_node_images оба. moved_pins = Σ refcount по prefix.pages; prefix.self_pin_count = moved_pins; node.self_pin_count −= moved_pins; erase у node. link_child_locked(old_parent, prefix_id); link_child_locked(prefix_id, node_id); schedule_evict_if_eligible_locked(node_id). return prefix_id.

### Eviction / страницы
- **schedule_evict_if_eligible_locked(node_id)** — node_id ≤ 0 → return; !alive || child_count > 0 || self_pin_count > 0 || ckpt_pin_count > 0 || is_in_evict_queue → return. is_in_evict_queue = true; evict_heap_.push({last_used_tick, node_id}); heap_limit = max(0, alive_radix_nodes_)·2 + 64; size > limit → compact_evict_heap_locked().
- **compact_evict_heap_locked()** — по nid ∈ [1, size): alive && child_count == 0 && self_pin == 0 && ckpt_pin == 0 → is_in_evict_queue = true, live.push_back({tick, nid}); иначе is_in_evict_queue = false. evict_heap_ = priority_queue<greater>(move(live)).
- **pin_page_locked(page_id)** — require_logic state ∈ {SealedShared, ActivePrivate}; refcount == 0 → require_logic radix_node != invalid; −−cached_unpinned_page_count_; ++active_page_count_. ++refcount; radix_node != invalid → ++node.self_pin_count.
- **unpin_page_locked(page_id)** — require_logic refcount > 0; −−refcount. radix_node != invalid → require_logic node.self_pin_count > 0; −−; refcount == 0 → −−active_page_count_, ++cached_unpinned_page_count_; schedule_evict_if_eligible_locked(radix_node). Иначе refcount == 0 → −−active_page_count_; retire_page_locked.
- **pop_free_page_locked()** — require_logic heap не пуст; pid = top; pop; require_logic state == Free; state = ActivePrivate; refcount = 1; radix_node = invalid; checkpoint_slot = −1; epoch = ++page_epoch_; −−free_page_count_; ++active_page_count_.
- **pop_free_checkpoint_page_locked(ckpt_id, staged)** — как pop_free, но state = staged ? Staging : ActivePrivate; refcount = 0; checkpoint_slot = ckpt_id; −−free_page_count_; ++cached_unpinned_page_count_.
- **retire_page_locked(page_id)** — require_logic state ∉ {Free, Unmapped, Evicting, Invalidating} && refcount == 0 && radix_node == invalid && checkpoint_slot < 0. epoch = ++page_epoch_. managed_reclaim_: park_read_pending_ → state = Evicting, evicting_pages_.push_back; иначе state = Invalidating, invalidating_pages_.push_back; ++retiring_page_count_; return. Иначе state = Free; free_pages_.push; !is_freed_pending → is_freed_pending = true, freed_pages_.push_back; ++free_page_count_.
- **set_managed_reclaim(enabled, reclaim_cb)** / **set_park_read_pending(pending)** — под mu_.
- **begin_reclaim() → ReclaimBatch** — batch.need_fence = !evicting_pages_.empty(); по evicting: state == Evicting → Invalidating, invalidating_pages_.push_back; evicting_pages_.clear(); batch.pages.swap(invalidating_pages_).
- **finish_reclaim(pages)** — по pid: вне диапазона → skip; state != Invalidating → skip; state = Free; epoch = ++page_epoch_; free_pages_.push; −−retiring_page_count_; ++free_page_count_.
- **ensure_free_pages_locked(lock, need_pages, protected_ckpt, evict_policy, out_evicted, extra_protected_node) → bool** — drain_reclaim-lambda: managed_reclaim_ && callback && (evicting || invalidating не пуст) → unlock, cb() (catch → lock + throw), lock. free_page_count_ < need → drain_reclaim. Всё ещё мало && evict_policy != none → evict_pages_locked(need − free, protected_ckpt, policy, out_evicted, extra_protected_node); drain_reclaim. Возврат free_page_count_ ≥ need.
- **take_freed_pages() → vector<int32>** — swap(freed_pages_); по pid: is_freed_pending = false.
- Тест-хуки (dead-wiring-ok): **evict_heap_size()**, **freed_pages_size()** (freed + evicting + invalidating), **nodes_vector_size()**, **page_state_counts()** (array<int, k_page_state_count> по state), **staging_checkpoint_count()**.
- **evict_leaf_node_locked(node_id, out_evicted)** — require_logic node_id > 0 && alive && child_count == 0 && self_pin_count == 0. unlink_child_locked(parent); release_checkpoints_for_node_locked; по pages: radix_node = invalid; −−cached_unpinned_page_count_; retire_page_locked. ++evictions_; free_node_locked; schedule_evict_if_eligible_locked(parent).
- **trim_leaf_tail_locked(node_id, trim_pages, out_evicted)** — require_logic trim_pages ∈ (0, cur_pages); keep_pages = cur − trim; release_checkpoints_for_node_locked; по хвостовым pages: radix_node = invalid; −−cached_unpinned; retire. node.pages/tokens/page_chain_hashes.resize(keep); has_any_image → resize флагов/дайджестов + compact. ++evictions_; is_in_evict_queue = false; schedule_evict_if_eligible_locked(node).
- **evict_pages_locked(need_pages, protected_ckpt, evict_policy, out_evicted, extra_protected_node) → int** — need ≤ 0 || policy == none → 0. protected_node = owner защищённого ckpt. drain_heap(skip_active_pinned): пока reclaimed < need && heap не пуст: top; невалидный/не-eligible узел → is_in_evict_queue = false, continue; top.tick != node.last_used_tick → re-push, continue; protected/extra_protected → deferred, continue; skip_active_pinned && node_has_active_pinned_checkpoint → pinned_deferred, continue. remaining < node_pages && branch_mode == any_page → trim_leaf_tail_locked(remaining); иначе evict_leaf_node_locked. reclaimed += дельта. run_pass(skip): пока reclaimed < need: drain_heap; не хватает → sealed ? evict_one_seal_checkpoint_locked : evict_one_checkpoint_leaf_locked; freed ≤ 0 → break. run_pass(true); reclaimed < need && policy == all → pinned_deferred обратно в heap, run_pass(false). В конце pinned_deferred и deferred обратно в heap. Возврат reclaimed.
- **rebuild_free_heap_locked()** — по всем mapped: state == Free → rebuilt.push; free_page_count_ = count.
- **match_prefix(prompt, images, tenant_ns) → KvMatchResult** — под mu_; ++prefix_queries_; prefix_query_tokens_ += prompt.size(). isolation == off || prompt.size() ≤ 1 → {}. eff_tenant = effective_tenant. max_match_tokens = align_down_tokens(prompt.size() − 1, min_prefix_align_tokens); ≤ 0 → {}. max_match_pages = /page_tokens. Обход radix: cur = 0, cur_hash = 0, matched_pages = 0; path_pages/path_nodes/path_node_end_pages; best_pages/best_ckpt_slot = −1/best_seal_ckpt = −1/best_tier_id = 0. Пока matched_pages < max_match_pages: tok_off = matched_pages·page_tokens; child = find_child_at_page_locked(cur, cur_hash, eff_tenant, tok_off, prompt, images); invalid → break. edge_matched = match_edge_pages_locked(child, tok_off, min(child_pages, max_match_pages − matched_pages), prompt, images); path_pages += child.pages[0..edge_matched); matched_pages += edge_matched; path_nodes.push_back(child); path_node_end_pages.push_back(matched_pages). full_edge = (edge_matched == child_pages). branch_mode == any_page → aligned = align_down_pages(matched_pages) > best_pages → best. Иначе full_edge && (matched·page_tokens % min_prefix_align == 0) && child.direct_ckpt_slot ≥ 0 && restorable → best_pages/best_ckpt_slot/best_tier_id = 0. !full_edge → break; cur = child; cur_hash = child.page_chain_hashes.back().
  - sealed-формат && checkpoint_slots > 0: по ckpt: restorable && tenant == eff_tenant; ckpt_tokens = tokens.size(); ckpt_pages = /page_tokens; beats_best = (ckpt_pages > best_pages) || (равно && best_ckpt_slot < 0); ckpt_tokens > max_match_tokens || !beats_best → skip; ckpt_tokens % align != 0 → skip; sealed_pages > 0 && owner мёртв → skip; tokens не равны prompt.begin() → skip; !images_match_prefix → skip. Иначе best_pages/best_ckpt_slot/best_seal_ckpt/best_tier_id = 0.
  - (tier_pages, tier_handle) = tier_index_.match_prefix(prompt, images, eff_tenant, max_match_pages, page_tokens, min_prefix_align_tokens). best_pages ≤ 0 → tier_handle.valid() && tier_pages > 0 → prefix_hit_tokens_ += reused; KvMatchResult{reused, −1, store_id, {}, {}}; иначе {}. tier_handle.valid() && tier_pages > best_pages → tier-победа. Иначе reused_tokens = best_pages·page_tokens; prefix_hit_tokens_ += reused. best_seal_ckpt ≥ 0 → tick = ++lru_clock_; ckpt.last_used_tick = tick; по owner-цепи nodes.last_used_tick = tick; sealed_pages = collect_path_pages_locked(owner); KvMatchResult{reused, best_seal_ckpt, 0, sealed_pages, ckpt.tail_pages, page_epoch_}. branch_mode == checkpointed && best_ckpt_slot < 0 && tier == best_pages → tier-результат. tick = ++lru_clock_; best_ckpt_slot ≥ 0 → ckpt.last_used_tick = tick; по path_nodes: last_used_tick = tick, break когда path_node_end_pages[i] ≥ best_pages. path_pages.resize(best_pages). exact_tier_id = (tier_handle.valid() && tier_pages == best_pages) ? store_id : best_tier_id. KvMatchResult{reused, best_ckpt_slot, exact_tier_id, path_pages, {}, page_epoch_}.
- **has_free_slot_locked()** — active_slot_count_ < cfg.max_slots.
- **alloc_slot_id_locked(preferred)** — preferred валиден && !active → preferred; первый !is_active; иначе −1.
- **check_slot_active_locked(slot_id, caller)** — невалиден/неактивен → invalid_argument "KvPool::<caller>: invalid or inactive slot_id".
- **admit_slot(request_id, match, initial_extra_pages, tenant_ns, preferred_slot_id, evict_policy) → int32** — require_arg extra ≥ 0. Под unique_lock: !has_free_slot → −1. По match.page_ids: вне диапазона || state != SealedShared || radix_node == invalid || epoch > match_epoch → −1. match.checkpoint_slot ≥ 0: ≥ checkpoint_slots || !restorable || epoch > match_epoch → −1; sealed_pages > 0 && owner мёртв → −1. tail_copy_pages = checkpoint_tail_pages.size(); > 0 && checkpoint_slot < 0 → −1; по tail: вне диапазона || state != ActivePrivate || checkpoint_slot != match.checkpoint_slot || epoch > match_epoch → −1. total_extra_pages = tail_copy + initial_extra. По match.page_ids: pin_page_locked. PinRollback RAII (unpin при !committed). !ensure_free_pages_locked(lock, total_extra, tail_copy > 0 ? match.checkpoint_slot : −1, policy) → −1. slot_id = alloc_slot_id_locked(preferred); < 0 → −1. slot: is_active, request_id, admit_order = ++admit_clock_, tenant_ns = effective_tenant, sealed_pages = page_ids.size(), pages = page_ids + total_extra×pop_free_page_locked. ++active_slot_count_; pin_rollback.committed = true; return slot_id.
- **rebind_slot_request(slot_id, request_id)** — check_slot_active; slot.request_id = request_id; admit_order = ++admit_clock_.
- **try_reserve_step(requests, out_allocs, evict_policy) → bool** — unique_lock. total_needed = Σ extra_pages (require ≥ 0; 0 → skip; check_slot_active; overflow → false). total == 0 → out_allocs.clear(), true. !ensure_free_pages_locked(lock, total, −1, policy) → false. По запросам: по extra_pages: logical_idx = slot.pages.size(); pid = pop_free_page_locked(); slot.pages.push_back; out_allocs.push_back({slot_id, logical_idx, pid}). true.
- **reserve_slot_pages(slot_id, extra_pages, out_new_pages, evict_policy) → bool** — обёртка try_reserve_step с одним запросом; out_new_pages = page_id'ы.
- **trim_tail_pages(slot_id, keep_pages)** — check_slot_active; require_arg keep ∈ [sealed_pages, cur_pages]; по хвосту: unpin_page_locked; slot.pages.resize(keep).
- **cow_page(slot_id, logical_page_idx, evict_policy) → KvCowResult** — unique_lock; check_slot_active; idx вне [0, page_count) → out_of_range. end_idx = min(page_count, max(idx + 1, sealed_pages)). to_clone = индексы [idx, end_idx) с refcount > 1 || radix_node != invalid. first_old_pid = pages[idx]. to_clone пуст → slot.sealed_pages = min(sealed, idx); KvCowResult{first_old, first_old, false, true, {}}. need = to_clone.size(); !ensure_free_pages_locked → {first_old, −1, false, false, {}}. По to_clone: old_pid = pages[idx]; new_pid = pop_free_page_locked(); unpin(old); pages[idx] = new_pid; copies.push({old, new}). res.old/new_page_id = copies.front(); sealed_pages = min(sealed, idx).
- **seal_pages(slot_id, all_tokens, images, force_seal_tail) → KvSealResult** — lock_guard; check_slot_active; isolation == off → {}. sealable_tokens = all_tokens.size(); sealed-формат && !force_seal_tail → −= k_seal_eff_tail_tokens (min 0). full_pages = min(sealable/page_tokens, slot.pages.size()); ≤ slot.sealed_pages → {}. eff_tenant = slot.tenant_ns; tick = ++lru_clock_; cur = 0; cur_hash = 0; page_idx = 0; dedup_pages = 0; newly_sealed = 0. Пока page_idx < full_pages: child = find_child_at_page_locked(cur, cur_hash, eff_tenant, page_idx·page_tokens, all_tokens, images); invalid → break. child.last_used_tick = tick; edge_matched = match_edge_pages_locked(child, tok_off, min(child_pages, full_pages − page_idx), all_tokens, images). По k < edge_matched: existing_pid = child.pages[k]; cur_pid = slot.pages[page_idx + k]; отличаются → pin(existing); unpin(cur); slot.pages[page_idx + k] = existing; ++dedup_pages. page_idx += edge_matched. edge_matched < child_pages → cur = split_node_locked(child_id, edge_matched); cur_hash = cur.node.page_chain_hashes.back(); break. Иначе cur = child_id; cur_hash = back.
  - page_idx < full_pages → count = full_pages − page_idx; require_logic radix_node == invalid для новых страниц. new_node_id = alloc_node_locked(); node.tenant_ns = eff_tenant; last_used_tick = tick; node.tokens = all_tokens[page_idx·page_tokens .. full_pages·page_tokens). По k < count: p_digest/p_has_img = compute_page_image_digest; any_img → flags[k] = 1, digests[k]; running_hash = kv_page_chain_hash(running_hash, eff_tenant, p_has_img, p_digest, p_toks); node.page_chain_hashes.push_back; node.pages.push_back(slot.pages[page_idx + k]); ps.state = SealedShared; ps.radix_node = new_node_id; ps.epoch = ++page_epoch_; node.self_pin_count += ps.refcount. any_img → has_any_image/page_has_image/page_image_digests. link_child_locked(cur, new_node_id); newly_sealed = count.
  - slot.sealed_pages = full_pages; KvSealResult{newly_sealed, dedup_pages}.
- **find_or_split_node_at_prefix_locked(prefix_tokens, images, tenant_ns) → int32** — prefix пуст || size % page_tokens != 0 → invalid. total_pages = size/page_tokens. cur = 0; cur_hash = 0; page_idx = 0. Пока page_idx < total_pages: child = find_child_at_page_locked(cur, cur_hash, tenant_ns, page_idx·page_tokens, prefix, images); invalid → invalid. need = min(child_pages, total_pages − page_idx); match_edge_pages_locked < need → invalid. page_idx += need. need < child_pages → split_node_locked(child_id, need). cur = child_id; cur_hash = back. return cur.
- **collect_path_pages_locked(node_id) → vector<int32>** — chain от node к корню; pages в порядке корень→лист (реверс chain, конкатенация node.pages).
- **is_checkpoint_pinned_by_active_slot_locked(ckpt_slot)** — < 0 → false; любой active slot с prompt_end_ckpt_slot == ckpt_slot → true.
- **is_checkpoint_in_use_locked(ckpt_slot)** — < 0 || ≥ slots → false; pinned_by_active_slot → true; ckpt не live || owner ≤ 0 || sealed_pages ≤ 0 → false. last = sealed_pages − 1; any active slot: last < pages.size() && pages_[pages[last]].radix_node == owner → true.
- **clear_prompt_end_pin_locked(ckpt_slot)** — < 0 → return; по slots: prompt_end_ckpt_slot == ckpt_slot → −1.
- **attach_seal_checkpoint_locked(lock, slot_id, prefix_tokens, images, is_intermediate, pin_as_prompt_end, evict_policy, stage_only) → KvCheckpointResult** — prefix_len ≤ 0 || % page_tokens != 0 → {}. total_pages = /page_tokens; slot.pages.size() < total_pages → {}. sealable_tokens = max(0, prefix_len − k_seal_eff_tail_tokens); sealed_pages = /page_tokens; tail_count = total_pages − sealed_pages; ≤ 0 → {}. sealed_pages > 0 → sealed_node_id = find_or_split_node_at_prefix_locked(sealed_prefix, images, slot.tenant_ns); ≤ 0 → {}. Поиск существующего: restorable && tenant == slot.tenant && tokens.size() == prefix_len && equal(tokens, prefix) && images_match_prefix → last_used_tick = ++lru_clock_; is_intermediate &= ; pin_as_prompt_end && !is_intermediate → prompt_end_ckpt_slot = c; KvCheckpointResult{c, false, nullopt, {}, {}, {}}. NodeCkptPin RAII (++ckpt_pin_count на sealed_node; деструктор: не transferred && alive → −− + schedule_evict). Свободных ckpt-слотов нет → CheckpointVictimCandidate по restorable: is_ancestor = tenant == slot.tenant && owner_len < prefix_len && equal(owner.tokens, prefix.begin()) && images_match_prefix; is_slot_prompt_end = pinned_by_active || (!ancestor && in_use). mark_redundant_candidates(candidates, 4·page_tokens, shared_prefix = LCP tokens + images_match_prefix(lcp)). victim_ckpt = select_checkpoint_victim(candidates, prefix_len); < 0 → {}. victim_tail_pages = tail_pages.size(). free_page_count_ + victim_tail_pages < tail_count → ensure_free_pages_locked(lock, tail_count − victim_tail_pages, victim_ckpt, evict_policy, &res.extra_evicted, sealed_node_id). sealed_node_id мёртв → res. live_victim_pages; free + live_victim < tail_count → res. ckpt_id: есть свободный слот && free_page_count_ ≥ tail_count → back/pop; иначе victim live → evicted_pages = collect_path_pages_locked(owner) + tail_pages; res.evicted = KvEvictedCheckpoint{...}; release_checkpoint_slot_locked(victim); удалить victim из free_checkpoint_slots_; !ensure_free_pages_locked(lock, tail_count, −1, none) → free_checkpoint_slots_.push_back(victim); return res; ckpt_id = victim. Иначе → res. target = CheckpointSlot{}; state = stage_only ? staging : resident_l1; epoch = ++page_epoch_; is_intermediate; tenant_ns = slot.tenant_ns; last_used_tick = ++lru_clock_; owner_radix_node = sealed_node_id; sealed_pages; tokens = prefix; images (start_token < prefix_len). tail_count×: dst_pid = pop_free_checkpoint_page_locked(ckpt_id, stage_only); target.tail_pages.push_back; res.tail_src_pages.push_back(slot.pages[sealed_pages + k]); res.tail_dst_pages.push_back(dst_pid). sealed_node_pin.transferred = true. pin_as_prompt_end && !is_intermediate → prompt_end_ckpt_slot = ckpt_id. res.checkpoint_slot = ckpt_id; res.is_newly_attached = true.
- **attach_checkpoint(slot_id, prefix_tokens, images, is_intermediate, pin_as_prompt_end, evict_policy, stage_only) → KvCheckpointResult** — unique_lock; check_slot_active; isolation == off || checkpoint_slots == 0 → {}. is_sealed(kv_format) → attach_seal_checkpoint_locked. target_id = find_or_split_node_at_prefix_locked(prefix, images, slot.tenant_ns); ≤ 0 → {}. target.last_used_tick = ++lru_clock_; direct_ckpt_slot ≥ 0 → existing: tick обновить, is_intermediate &=, pin_as_prompt_end && !is_intermediate → prompt_end_ckpt_slot = direct_ckpt_slot; KvCheckpointResult{direct_ckpt_slot, false, ...}. Свободный слот есть → pop; иначе candidates по restorable ckpt с owner > 0: tokens = node_depth_tokens_locked(owner); is_ancestor = is_strict_ancestor_node_locked(owner, target_id); is_slot_prompt_end = pinned_by_active. mark_redundant_candidates(candidates, 4·page_tokens, shared = node_lca_depth_tokens_locked(nodes[i], nodes[j])). victim = select_checkpoint_victim(candidates, prefix_tokens.size()); < 0 → {}. evicted_pages = collect_path_pages_locked(owner); evicted_tokens = collect_path_tokens_locked(owner); res.evicted = KvEvictedCheckpoint{victim, tenant, evicted_pages.size()·page_tokens, is_intermediate, pages, tokens, images}; release_checkpoint_slot_locked(victim); удалить из free_checkpoint_slots_; ckpt_id = victim. ckpt = CheckpointSlot{}; state = stage_only ? staging : resident_l1; epoch = ++page_epoch_; tenant = target.tenant_ns; last_used_tick = target.last_used_tick; owner_radix_node = target_id; sealed_pages = prefix_tokens.size()/page_tokens; is_intermediate; tokens = prefix; images (start_token < prefix_len). target.direct_ckpt_slot = ckpt_id; ++target.ckpt_pin_count. pin_as_prompt_end && !is_intermediate → prompt_end_ckpt_slot = ckpt_id. res.checkpoint_slot = ckpt_id; res.is_newly_attached = true.
- **commit_checkpoint(checkpoint_slot)** — require_arg диапазон; state == staging → resident_l1; epoch = ++page_epoch_; по tail_pages: state == Staging → ActivePrivate.
- **discard_checkpoint(checkpoint_slot)** — require_arg диапазон; release_checkpoint_slot_locked.
- **release_slot_locked(slot_id)** — check_slot_active; по slot.pages: unpin_page_locked; slot = ActiveSlot{}; −−active_slot_count_; active_slot_count_ == 0 → compact_nodes_if_quiescent_locked().
- **preempt_slot(slot_id) → optional<KvPreemptedSlot>** — active_slot_count_ ≤ 1 || slot вне диапазона || !active → nullopt. req_id; reclaimed_before; release_slot_locked; ++preemptions_; KvPreemptedSlot{slot_id, req_id, дельта reclaimed}.
- **release_slot(slot_id)** — release_slot_locked под lock.
- **release_admission(slot_id, admit_order) → bool** — slot вне диапазона || !active || admit_order != slot.admit_order → false; release_slot_locked; true.
- **capture_restore(slot_id) → KvRestoreTarget** — check_slot_active; require_logic(!pages.empty() && sealed_pages == 0) "KV restore requires private destination pages"; {slot_id, request_id, admit_order, page_epoch_, pages}.
- **owns_restore(target) → bool** — slot вне диапазона || !active || request_id/admit_order не совпадают || sealed_pages != 0 || pages пусты || pages != target.page_ids → false. all_of pages: epoch ≤ target.page_epoch && refcount == 1 && radix_node == invalid && checkpoint_slot < 0.
- **slot_pages(slot_id) → vector<int32>** — check_slot_active; return pages.
- **active_slot_snapshots() → vector<KvSlotSnapshot>** — по активным слотам: {i, request_id, admit_order, pages.size()}.
- **is_slot_active(slot_id) → bool** — диапазон && is_active.
- **page_refcount(page_id) → int** — вне [0, reserved_max_pages) → out_of_range; return refcount.
- **count_unpinned_pages(page_ids) → int** — по pid: [0, mapped_pages_) && state != Free && refcount == 0 → ++unpinned.

## src/engine/kv_pool.h (465 строк)

`#pragma once`. Неймспейс seppia. Зависит от engine/kv_state.h, models/common/batch.h, seppia/{engine,kv,tier}.h.

### Структуры-значения
- **KvPoolConfig** — {page_tokens = 16, min_prefix_align_tokens = 16, max_slots = 1, reserved_max_pages = 0, mapped_pages = 0, grow_step_pages = 512, checkpoint_slots = 0, branch_mode = BranchMode::any_page, isolation = CacheIsolation::global, kv_format = kv::Format::fp8}.
- **KvMatchResult** — {reused_tokens (int), checkpoint_slot (i32, −1), tier_store_id (u64), page_ids (vector<i32>), checkpoint_tail_pages, match_epoch (u64)}.
- **KvRestoreTarget** — {slot_id, request_id, admit_order, page_epoch (u64), page_ids}.
- **KvStepReserveRequest** — {slot_id, extra_pages}. **KvStepAllocation** — {slot_id, logical_page_idx, page_id}.
- **KvSealResult** — {newly_sealed_pages, deduplicated_pages}.
- **KvEvictMode : uint8** — {none = 0, unpinned = 1, all = 2}.
- **KvCowCopy** — {old_page_id, new_page_id}. **KvCowResult** — {old_page_id, new_page_id, is_copied, is_ok, copies}.
- **KvEvictedCheckpoint** — {checkpoint_slot, tenant_ns, matched_tokens, is_intermediate, page_ids, tokens, image_digests}.
- **KvCachedBranch** — {checkpoint_slot, tenant_ns, last_used_tick, is_intermediate, page_ids, tokens, image_digests}.
- **KvCheckpointResult** — {checkpoint_slot, is_newly_attached, evicted (optional), extra_evicted (vector), tail_src_pages, tail_dst_pages}.
- **KvPreemptedSlot** — {slot_id, request_id, freed_pages}. **KvSlotSnapshot** — {slot_id, request_id, admit_order, page_count}.
- **KvPoolStats** — {reserved_max_pages, mapped_pages, free_pages, active_pages, cached_unpinned_pages, active_slots, max_slots, checkpoint_slots_used/total, radix_nodes, prefix_queries, prefix_hit_tokens, prefix_query_tokens, evictions, preemptions (u64), active_pinned_checkpoint_pages}. evictable_unpinned_pages() = max(0, cached_unpinned − active_pinned).

### Свободные функции (реализация в kv_hash.cpp)
- sha256_bytes(data); compute_image_rgb_digest(width, height, rgb, grid); compute_image_digests(images, grid); compute_page_image_digest(page_start_token, page_tokens, images, has_image_out); kv_page_chain_hash(parent_hash, tenant_ns, has_image, image_digest, tokens).

### class KvPool
- ctor(KvPoolConfig); copy deleted.
- Публичные: match_prefix(prompt, images = {}, tenant_ns = 0) → KvMatchResult; admit_slot(request_id, match, initial_extra_pages, tenant_ns = 0, preferred_slot_id = −1, evict_policy = all) → i32; rebind_slot_request(slot_id, request_id); try_reserve_step(requests, out_allocs, evict_policy) → bool; reserve_slot_pages(slot_id, extra_pages, out_new_pages, evict_policy) → bool; trim_tail_pages(slot_id, keep_pages); cow_page(slot_id, logical_page_idx, evict_policy) → KvCowResult; seal_pages(slot_id, all_tokens, images = {}, force_seal_tail = false) → KvSealResult; attach_checkpoint(slot_id, prefix_tokens, images = {}, is_intermediate = false, pin_as_prompt_end = false, evict_policy = all, stage_only = false) → KvCheckpointResult; commit_checkpoint(slot); discard_checkpoint(slot); next_tier_generation() → u64; attach_tier_entry(prefix, images, tenant_ns, tier_store_id, level = l2_ram, generation = 0) → bool; find_tier_entry_id(prefix, images, tenant_ns) → u64 noexcept; find_checkpoint_slot(prefix, images, tenant_ns) → i32 noexcept; detach_tier_entry(tier_store_id); clear_tier_entries(); tier_node_count() → size_t; recent_unparked_branches(min_tokens, max_branches = 8, min_page_id = 0) → vector<KvCachedBranch>; preempt_slot(slot_id) → optional<KvPreemptedSlot>; release_slot(slot_id); release_admission(slot_id, admit_order) → bool; capture_restore(slot_id) → KvRestoreTarget; owns_restore(target) → bool; slot_pages(slot_id) → vector<i32>; checkpoint_pages(ckpt_slot) → vector<i32>; active_slot_snapshots() → vector<KvSlotSnapshot>; is_slot_active(slot_id) → bool; page_refcount(page_id) → i32; count_unpinned_pages(page_ids) → int; grow_mapped(new_mapped_pages) → int; clamp_reserved_max_pages(new_reserved_max_pages); highest_live_page_id() → int; needs_eviction_park(extra_pages, allow_active_pinned = false) → bool; evict_cached_above(page_limit) → int; evict_unpinned_excluding(protected_pages) → int; shrink_mapped(desired) → int; begin_shrink_mapped(desired) → int; commit_shrink_mapped(target_pages, rt_after); rollback_shrink_mapped(target_pages).
- **ReclaimBatch** — {need_fence (bool), pages (vector<i32>)}; set_managed_reclaim(enabled, reclaim_cb = {}); set_park_read_pending(pending) noexcept; begin_reclaim() → ReclaimBatch; finish_reclaim(pages).
- stats() → KvPoolStats; take_freed_pages() → vector<i32>; evict_heap_size()/freed_pages_size()/nodes_vector_size() → size_t; page_state_counts() → array<int, k_page_state_count>; staging_checkpoint_count() → int; config() noexcept; verify_invariants().
- Приватно: k_invalid_node = −1. **PageSlot** — {state = Unmapped, refcount, radix_node, checkpoint_slot = −1, epoch (u64), is_freed_pending}. **CheckpointSlot** — {state = empty, epoch, tenant_ns, last_used_tick, owner_radix_node, sealed_pages, is_intermediate, tail_pages, tokens, images}; is_live() = staging || resident_l1; is_restorable() = resident_l1. **RadixNode** — {parent, hash_next, child_count, self_pin_count, ckpt_pin_count, direct_ckpt_slot = −1, tenant_ns, last_used_tick, is_alive, is_in_evict_queue, has_any_image, pages, tokens, page_chain_hashes, page_has_image, page_image_digests, children (unordered_map<u64, i32>)}. **ActiveSlot** — {is_active, request_id, admit_order, tenant_ns, sealed_pages, prompt_end_ckpt_slot = −1, pages}. **EvictEntry** — {tick, node_id}; operator> по (tick, node_id).
- Приватные методы: effective_tenant, align_down_tokens, align_down_pages, alloc_node_locked, free_node_locked, compact_nodes_if_quiescent_locked, link_child_locked, unlink_child_locked, find_child_at_page_locked, match_edge_pages_locked, images_match_prefix (static), release_checkpoint_slot_locked, release_checkpoints_for_node_locked, node_has_active_pinned_checkpoint_locked, node_depth_tokens_locked, is_strict_ancestor_node_locked, node_lca_depth_tokens_locked, evict_one_checkpoint_leaf_locked, evict_one_seal_checkpoint_locked, attach_seal_checkpoint_locked, is_checkpoint_pinned_by_active_slot_locked, is_checkpoint_in_use_locked, count_active_pinned_checkpoint_pages_locked, clear_prompt_end_pin_locked, split_node_locked, schedule_evict_if_eligible_locked, pin_page_locked, unpin_page_locked, pop_free_page_locked, pop_free_checkpoint_page_locked, retire_page_locked, ensure_free_pages_locked, evict_pages_locked, compact_evict_heap_locked, evict_leaf_node_locked, trim_leaf_tail_locked, rebuild_free_heap_locked, find_or_split_node_at_prefix_locked, collect_path_pages_locked, checkpoint_pages_locked, collect_path_tokens_locked, release_slot_locked, highest_live_page_id_locked, has_free_slot_locked, alloc_slot_id_locked, check_slot_active_locked, verify_pages_locked, verify_nodes_locked.
- Поля: cfg_; mu_ (mutable mutex); mapped_pages_, free_page_count_, active_page_count_, cached_unpinned_page_count_, retiring_page_count_, shrinking_page_count_, active_slot_count_, alive_radix_nodes_ (int); lru_clock_, admit_clock_, page_epoch_ = 1, prefix_queries_, prefix_hit_tokens_, prefix_query_tokens_, evictions_, preemptions_ (u64); managed_reclaim_, park_read_pending_ (bool); reclaim_callback_; pages_ (vector<PageSlot>); free_pages_ (priority_queue<i32, greater>); evicting_pages_, invalidating_pages_, freed_pages_ (vector<i32>); slots_ (vector<ActiveSlot>); nodes_ (vector<RadixNode>); free_nodes_; evict_heap_ (priority_queue<EvictEntry, greater>); free_checkpoint_slots_; checkpoints_; tier_index_ (engine::TierIndex).

## src/engine/kv_pool_tier.cpp (229 строк)

Tier-интеграция KvPool: checkpoint-страницы, tier-index (attach/find/detach), recent_unparked_branches. Неймспейс seppia. Зависит от engine/kv_pool.h.

### Методы KvPool
- **checkpoint_pages_locked(ckpt_slot)** — вне диапазона || !is_live → {}. pages = owner_radix_node > 0 ? collect_path_pages_locked(owner) : {}; + tail_pages.
- **checkpoint_pages(ckpt_slot)** — lock_guard; checkpoint_pages_locked.
- **collect_path_tokens_locked(node_id)** — chain к корню; токены в порядке корень→лист (реверс chain, конкатенация node.tokens).
- **next_tier_generation()** — lock; tier_index_.next_generation().
- **attach_tier_entry(prefix_tokens, images, tenant_ns, tier_store_id, level, generation) → bool** — tier_store_id == 0 → false. lock. isolation == off → false. eff_tenant = effective_tenant. !tier_index_.attach(prefix, images, eff_tenant, store_id, level, page_tokens, min_prefix_align_tokens, generation) → false. aligned_tokens = align_down_tokens(prefix.size(), min_prefix_align_tokens); > 0 → aligned_prefix = subspan(0, aligned_tokens); l1_id = find_or_split_node_at_prefix_locked(aligned_prefix, images, eff_tenant); l1_id > 0 → nodes_[l1_id].last_used_tick = ++lru_clock_. true.
- **find_tier_entry_id(prefix, images, tenant_ns) → u64 noexcept** — lock; isolation == off → 0; tier_index_.find_exact_id(prefix, images, effective_tenant, page_tokens, min_prefix_align_tokens).
- **find_checkpoint_slot(prefix, images, tenant_ns) → i32 noexcept** — lock. isolation == off || prefix_len == 0 || % page_tokens != 0 → −1. eff_tenant. is_sealed(kv_format) → по ckpt: restorable && tenant == eff_tenant && tokens.size() == prefix_len && equal(tokens, prefix) && images_match_prefix → c; иначе −1. Иначе: обход radix по страницам (find_child_at_page_locked; child_pages > total_pages − page_idx || match_edge_pages < child_pages → −1); в конце cur: ckpt_id = nodes_[cur].direct_ckpt_slot; restorable → ckpt_id; иначе −1.
- **detach_tier_entry(tier_store_id)** — 0 → return; lock; tier_index_.detach(store_id).
- **clear_tier_entries()** — lock; tier_index_.clear().
- **tier_node_count()** (dead-wiring-ok: test-hook) — lock; tier_index_.node_count().
- **recent_unparked_branches(min_tokens, max_branches = 8, min_page_id = 0) → vector<KvCachedBranch>** — lock. isolation == off || max_branches == 0 → {}. has_page_at_or_above(pages): min_page_id ≤ 0 → !empty; иначе любой pid ≥ min_page_id. floor_tokens = max(min_prefix_align_tokens, min_tokens).
  - branch_mode == checkpointed: по ckpt: restorable; tok_count ≥ floor_tokens; tier_index_.find_exact_id(ckpt.tokens, ...) != 0 → skip (уже в tier); pages = checkpoint_pages_locked(c); !has_page_at_or_above → skip. branch{checkpoint_slot = c, tenant_ns, last_used_tick, is_intermediate, page_ids = pages, tokens, image_digests}.
  - Иначе: по nid ∈ [1, nodes.size()): !alive || child_count > 0 → skip. ckpt_images = direct_ckpt_slot ≥ 0 && restorable ? images : {}. path_has_image = любой узел цепи has_any_image. path_has_image && ckpt_images.empty() → skip. pages = collect_path_pages_locked(nid); tok_count = pages.size()·page_tokens; < floor || !has_page_at_or_above → skip. tokens = collect_path_tokens_locked(nid); tier_index_.find_exact_id(tokens, ckpt_images, node.tenant_ns, ...) != 0 → skip. branch{checkpoint_slot = direct_ckpt_slot, tenant_ns = node.tenant_ns, last_used_tick = node.last_used_tick, is_intermediate = direct ckpt.is_intermediate, page_ids, tokens, image_digests}.
  - sort по last_used_tick убыв.; resize(max_branches).

## src/engine/kv_pool_vmm.cpp (485 строк)

Управлениеmapped-страницами KvPool: grow/shrink (VMM), eviction кэша выше порога, инварианты. Неймспейс seppia. Зависит от engine/kv_pool.h, core/math.h.

### Анонимный неймспейс
- require_logic / require_arg (как в kv_pool.cpp).

### Методы KvPool
- **grow_mapped(new_mapped_pages) → int** — require_arg: new ∈ [mapped_pages_, reserved_max_pages]. По p ∈ [mapped_pages_, new): require_logic state == Unmapped; state = Free; free_pages_.push; ++free_page_count_. mapped_pages_ = new. return mapped_pages_.
- **clamp_reserved_max_pages(new_reserved_max_pages)** — new ≥ reserved → return. require_arg new ≥ max(1, mapped_pages_). cfg_.reserved_max_pages = new; cfg_.grow_step_pages = min(grow_step, reserved); pages_.resize(reserved).
- **highest_live_page_id_locked() noexcept** — последний p с state ∉ {Free, Shrinking}; иначе −1. **highest_live_page_id()** — под lock.
- **needs_eviction_park(extra_pages, allow_active_pinned = false) → bool** — reclaimable_free = free_page_count_ + retiring_page_count_; extra ≤ reclaimable || cached_unpinned ≤ 0 → false. branch_mode != checkpointed → true. mark_ancestors(nid): цепь parent до ckpt_node[cur] == 1. ckpt_unpinned = 0; has_evictable_ckpt = true. is_sealed: по live ckpt: in_use || staging → has_pinned_ckpt; иначе has_unpinned_ckpt; ckpt_unpinned += tail_pages.size(); mark_ancestors(owner). has_evictable_ckpt = has_unpinned || (allow_active_pinned && has_pinned). Не sealed: mark_ancestors(owner) для live ckpt с owner > 0. По всем alive узлам с self_pin_count > 0 → mark_ancestors. По ckpt-узлам: refcount == 0 страницы → ++ckpt_unpinned. non_ckpt_evictable = max(0, cached_unpinned − ckpt_unpinned). return has_evictable_ckpt && (reclaimable_free + non_ckpt_evictable) < extra_pages.
- **evict_cached_above(page_limit) → int** — is_sealed: по restorable ckpt не in_use с tail_pages, pid ≥ page_limit → release_checkpoint_slot_locked(c); ++evictions_; evicted += tail.size(). node_has_high(nid) — любая страница ≥ limit. Цикл progressed: по leaf-узлам (alive, child_count == 0, self_pin == 0, нет active-pinned ckpt): блокировка = цепь до корня с self_pin > 0 || active-pinned → break; node_has_high(cur) → blocks. !blocks → skip. evict_leaf_node_locked(nid); evicted += дельта. evicted > 0 → compact_evict_heap_locked + compact_nodes_if_quiescent_locked.
- **evict_unpinned_excluding(protected_pages) → int** — is_protected[mask] по protected_pages. is_sealed: restorable ckpt не in_use без пересечения tail с protected → release. Цикл progressed: leaf-узлы без пересечения pages с protected → evict_leaf_node_locked. compact при evicted > 0.
- **begin_shrink_mapped(desired_mapped_pages) → int** — require_logic shrinking_page_count_ == 0 (нет вложенного shrink). highest_live → raw_floor = highest_live + 1 ?: 0. actual = clamp(desired, raw_floor, mapped_pages_). actual == mapped → return mapped. По p ∈ [actual, mapped): require_logic state == Free && refcount == 0 && radix == invalid && ckpt < 0; state = Shrinking; ++shrinking_page_count_. rebuild_free_heap_locked. return actual.
- **commit_shrink_mapped(target_pages, rt_after)** — require_arg rt_after ∈ [target, mapped]. По p ∈ [target, mapped): state == Shrinking → −−shrinking; state = p < rt_after ? Free : Unmapped. mapped_pages_ = rt_after. rebuild_free_heap; compact_evict_heap; compact_nodes_if_quiescent.
- **rollback_shrink_mapped(target_pages)** — begin = clamp(target, 0, mapped). По p ∈ [begin, mapped): Shrinking → Free, −−shrinking. rebuild_free_heap.
- **shrink_mapped(desired) → int** — target = begin_shrink_mapped(desired); commit_shrink_mapped(target, target); return target.
- **count_active_pinned_checkpoint_pages_locked() → int** — checkpoint_slots ≤ 0 || cached_unpinned ≤ 0 → 0. pinned_pages = 0; pinned_node[mask]; mark_ancestors. По live ckpt: state != staging && !in_use → skip; pinned_pages += tail_pages.size(); owner > 0 → mark_ancestors. По pinned-узлам: refcount == 0 страницы → ++pinned_pages. return min(pinned_pages, cached_unpinned).
- **stats() → KvPoolStats** — {reserved_max_pages, mapped − shrinking, free + retiring, active_page_count_, cached_unpinned, active_slot_count_, max_slots, checkpoint_slots − free_ckpt_slots, checkpoint_slots, alive_radix_nodes_, prefix_queries_, prefix_hit_tokens_, prefix_query_tokens_, evictions_, preemptions_, count_active_pinned_checkpoint_pages_locked()}.
- **verify_pages_locked()** — conservation: free + active + cached_unpinned + retiring + shrinking == mapped_pages_; free_pages_.size() == free_page_count_. expected_refs по активным слотам (pid ∈ [0, mapped)); counted_slots == active_slot_count_. По всем pages: refcount == expected_refs; p ≥ mapped → Unmapped && refcount == 0 && radix invalid && ckpt < 0. Иначе по state: Unmapped → false; Free → refcount == 0 && radix invalid && ckpt < 0, ++counted_free; Evicting/Invalidating → то же, ++counted_retiring; Shrinking → то же, ++counted_shrinking; Staging/ActivePrivate/SealedShared → refcount > 0: ckpt < 0, ++counted_active; иначе: (radix != invalid) XOR (ckpt ≥ 0), ++counted_cached; Poisoned → false. Бакет-счётчики == счётчикам полей.
- **verify_nodes_locked()** — по live ckpt: ++counted_ckpts; owner > 0 → owner < nodes.size() && alive, ++expected_ckpt_pins[owner]; иначе require is_sealed && sealed_pages == 0 && owner == 0. expected_pages = tokens.size()/page_tokens; sealed_pages + tail_pages.size() == expected_pages. По tail_pages: pid ∈ [0, mapped); ps.checkpoint_slot == c && refcount == 0 && radix invalid. По alive узлам: ++counted_nodes; nid == 0 → skip; по pages: ps.radix_node == nid; pin_sum == self_pin_count; ckpt_pin_count == expected_ckpt_pins[nid]; direct_ckpt_slot ≥ 0 → checkpoints[direct].owner_radix_node == nid. counted_nodes == alive_radix_nodes_; counted_ckpts + free_checkpoint_slots_.size() == checkpoint_slots. tier_index_.verify_invariants().
- **verify_invariants()** — lock; verify_pages_locked; verify_nodes_locked.

## src/engine/kv_state.cpp (590 строк)

Состояние KV-слоёв: TierIndex (префиксный индекс tier-хэндлов), KvState (admit/checkpoint scopes, park-read fencing, VMM shrink, slot states, idle-warm). Неймспейс seppia::engine. Зависит от engine/kv_state.h, core/check.h, core/perf.h, engine/kv_pool.h.

### Анонимный неймспейс
- require_logic (logic_error).

### note_reuse_miss(reason, detail)
- none_cold/hit_l1_extend/hit_l1_checkpoint/hit_l2_ram/hit_l3_disk/isolation_off/unaligned_prefix/cache_disabled_req/vmm_shrunk_evicted/tier_evicted_before_restore/restore_cancelled → return.
- tier_eio_quarantined → perf note "tier_disk_io_error" (detail ?: "disk KV entry quarantined after I/O error").
- tier_enospc_unparked → "tier_disk_enospc" ("disk KV park skipped due to ENOSPC/EDQUOT").
- tier_checksum_corrupt → "tier_checksum_corrupt" ("tier KV checksum mismatch; entry poisoned").
- tier_metadata_mismatch → "tier_metadata_mismatch" ("tier KV slot metadata magic/version mismatch").
- restore_host_pin_oom → "tier_restore_pressure" ("tier KV restore failed under host pin pressure").
- bundle_unsupported → "tier_bundle_unsupported" ("model runtime state bundle unsupported").

### invalidate_restored_host_pages(runtime, page_ids) — page_ids не пуст → runtime.invalidate_kv_pages(page_ids).

### TierIndex
- **ctor** — nodes_.emplace_back (корень, is_alive); alive_nodes_ = 1.
- **alloc_node()** — free_nodes_ не пуст → pop + Node{} reset; иначе emplace_back. is_alive = true; ++alive_nodes_.
- **prune_node(node_id)** — пока node_id > 0 && < size: node не alive || handle.valid() || children не пуст → break. parent_children.find(chain_hash) → bucket.erase(node_id); bucket пуст → erase. node = Node{}; free_nodes_.push_back; −−alive_nodes_; node_id = parent. В конце compact_trailing_nodes().
- **compact_trailing_nodes()** — size ≤ max(1, alive_nodes_)·4 + 256 → return. Пока size > 1 && !back.is_alive → pop_back. free_nodes_.clear(); перестройка: по i ∈ [1, size): !is_alive → push_back.
- **attach(prefix_tokens, images, eff_tenant, store_id, level, page_tokens, min_prefix_align_tokens, generation = 0) → bool** — store_id == 0 || level == none || page_tokens ≤ 0 || align ≤ 0 → false. detached_ids_ содержит store_id → false. effective_gen = generation ?: next_generation_++; effective_gen ≤ clear_watermark_ → false; ≥ next_generation_ → next_generation_ = effective_gen + 1. aligned_tokens = (raw_len/align)·align; ≤ 0 → false. total_pages = aligned/page_tokens. nodes_ пуст → корень. store_index_ содержит store_id → erase; prev_nid > 0 && handle.store_id == store_id → handle = {}; prune_node. По страницам p: page_toks = subspan; img_dig/has_img = compute_page_image_digest; h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks). children.find(h): по bucket — alive && tenant == eff_tenant && has_image == has_img && (!has_img || digest match) && tokens.size() == page_tokens && equal(tokens, page_toks) → next_id. Не найден → alloc_node; parent = cur; tenant_ns; chain_hash = h; has_image; image_digest; tokens; children[h].push_back. cur = next_id; cur_hash = h. leaf = nodes_[cur]: handle.valid() && store_id != store_id → generation != 0: effective_gen < leaf.handle.generation → false; иначе leaf.handle.level == level && store_id < leaf.handle.store_id → false. store_index_.erase(leaf.handle.store_id). leaf.handle = {effective_gen, store_id, level}; store_index_[store_id] = cur; true.
- **match_prefix(prompt, images, eff_tenant, max_match_pages, page_tokens, min_prefix_align) → pair<int32, TierHandle> noexcept** — nodes_ ≤ 1 || max_match_pages ≤ 0 || page_tokens ≤ 0 || align ≤ 0 → {0, {}}. По p < max_match_pages: page_toks; img_dig/has_img; h = kv_page_chain_hash. children.find(h) → нет → break. По bucket: совпадение (alive/tenant/image/tokens) → next_id; нет → break. cur = next_id; cur_hash = h. matched_pages = p + 1; node.handle.valid() && (matched_pages·page_tokens % align == 0) → best_pages/best_handle. Возврат {best_pages, best_handle}.
- **find_exact_id(prefix, images, eff_tenant, page_tokens, min_prefix_align) → u64 noexcept** — aligned_tokens = (raw/align)·align; ≤ 0 || page_tokens ≤ 0 → 0. need_pages = /page_tokens. (matched_pages, handle) = match_prefix(subspan(0, aligned), images, eff_tenant, need_pages, ...). (matched_pages == need_pages && handle.valid()) ? store_id : 0.
- **detach(store_id)** — 0 → return. detached_ids_.insert(store_id).second → detached_ring_.push_back; ring > k_max_detached_ids (4096) → erase front из detached_ids_, pop_front. store_index_.find(store_id) → нет → return. nid = it->second; erase. nid валиден && alive && handle.store_id == store_id → handle = {}; prune_node(nid).
- **clear()** — clear_watermark_ = next_generation_++; nodes_/free_nodes_/store_index_/detached_ids_/detached_ring_.clear(); корень заново; alive_nodes_ = 1.
- **verify_invariants()** — по alive узлам: ++counted_alive; handle.valid() → ++counted_handles; store_index_[store_id] == nid; handle.generation > clear_watermark_. counted_alive == alive_nodes_; counted_handles == store_index_.size().

### KvState
- **ctor(pool, runtime, fence_park_reads_fn)** — pool_, runtime_, fence_park_reads_fn_, slot_states_(max_slots, Free). pool_.set_managed_reclaim(true, quiesce_reclaim).
- **quiesce_reclaim()** — batch = pool_.begin_reclaim(); batch.need_fence || park_read_pending_ → fence_park_reads(). batch.pages не пуст → runtime_.invalidate_kv_pages(batch.pages); pool_.finish_reclaim(batch.pages).
- **fence_park_reads() noexcept** — !park_read_pending_ → return. Маски/флаги сброс; pool_.set_park_read_pending(false). !fence_park_reads_fn_ → return. try fn_ catch → perf note "park_read_fence_error" (what / "unknown error while fencing KV park reads").
- **force_fence_park_reads()** — сброс масок/флагов; pool_.set_park_read_pending(false); fn_ → вызов (без catch).
- **record_park_read(state_slot) noexcept** — park_read_pending_ = true; pool_.set_park_read_pending(true). !state_slot → return. id вне [0, 64) → park_read_overflow_ = true. bit = 1 << id. kind == checkpoint → park_read_ckpt_mask_ |= bit; иначе park_read_active_mask_ |= bit.
- **fence_park_slot(dst_slot) noexcept** — !park_read_pending_ → return. mask = ckpt ? ckpt_mask : active_mask. overlaps = overflow || (id вне [0, 64) ? mask != 0 : (mask & bit) != 0). overlaps → fence_park_reads().
- **AdmitScope::commit(next_state = Prefilling) noexcept** — state_ && slot_id_ ≥ 0 → set_slot_state(slot_id_, next_state); slot_id_ = −1.
- **AdmitScope::discard() noexcept** — state_ null || slot_id_ < 0 → return. sid; slot_id_ = −1. try: restore_order != 0 && !release_admission(sid, restore_order) → return; on_discard_ → on_discard_(sid, spec_bound); restore_order == 0 → release_slot(sid). catch (...) → pass.
- **kv_admit(slot_id, on_discard)** — set_slot_state(Admitting); return AdmitScope(*this, slot_id, move(on_discard)).
- **CheckpointScope::commit() noexcept** — state_ && ckpt_slot_ ≥ 0 → try pool_.commit_checkpoint(ckpt_slot_) catch; ckpt_slot_ = −1.
- **CheckpointScope::rollback() noexcept** — state_ null || ckpt_slot_ < 0 → return. cid; ckpt_slot_ = −1. try: pool_.discard_checkpoint(cid); quiesce_reclaim(). catch pass.
- **kv_checkpoint(ckpt_slot)** — return CheckpointScope(*this, ckpt_slot).
- **kv_shrink(desired_pages, release_to_driver) → int** — quiesce_reclaim(); fence_park_reads(); target = pool_.begin_shrink_mapped(desired). ShrinkRollback RAII (!committed → try rollback_shrink_mapped(target) + perf note "kv_vmm_shrink_rollback"). rt_after = runtime_.shrink_kv_pages(target, release_to_driver). SEPPIA_CHECK(rt_after ≥ target, "runtime shrank below KvPool live page floor"). pool_.commit_shrink_mapped(target, rt_after). rollback.committed = true. return rt_after.
- **restore_expert_cache(mapped_pages)** — !runtime_.elastic_cache_state().is_degraded() || pool_.stats().mapped_pages != mapped_pages → return. fence_park_reads(). runtime_.shrink_kv_pages(mapped_pages) != mapped_pages || batch_spec().mapped_kv_pages != mapped_pages → logic_error "expert restoration changed the committed KV mapping".
- **release_slot(slot_id)** — set_slot_state(Releasing); pool_.release_slot; set_slot_state(Free); quiesce_reclaim().
- **release_admission(slot_id, admit_order) → bool** — released = pool_.release_admission; released → set_slot_state(Free) + quiesce_reclaim(). return released.
- **preempt_slot(slot_id) → optional<KvPreemptedSlot>** — prev = slot_state; set Preempting; res = pool_.preempt_slot; res → set Free + quiesce_reclaim; иначе set prev. return res.
- **trim_tail_pages(slot_id, keep_pages)** — pool_.trim_tail_pages; quiesce_reclaim().
- **evict_cached_above(page_limit) → int** — pool_.evict_cached_above; quiesce_reclaim; return.
- **evict_unpinned_excluding(protected_pages) → int** — pool_.evict_unpinned_excluding; quiesce_reclaim; return.
- **cow_page(slot_id, logical_page_idx, evict_policy) → KvCowResult** — pool_.cow_page; quiesce_reclaim; return.
- **slot_state(slot_id) noexcept** — вне диапазона → Free; иначе slot_states_[slot_id]. **set_slot_state(slot_id, state)** — вне диапазона → return.
- **enter_idle_warm(warm) noexcept** — warm_slot_ = move(warm); active = true; set_slot_state(0, IdleWarm). **take_idle_warm() noexcept** — out = move(warm_slot_); warm_slot_ = {}; set_slot_state(0, Admitting); return out. **clear_idle_warm_metadata() noexcept** — warm_slot_ = {}.

## src/engine/kv_state.h (289 строк)

`#pragma once`. Неймспейс seppia (+ seppia::engine). Зависит от models/common/model.h, seppia/tier.h, tier/state.h. Forward: KvPool, KvCowResult, KvPreemptedSlot, KvEvictMode.

### enum-ы и константы
- using tier::BlockState, k_block_state_count.
- **PageState : uint8** — {Unmapped = 0, Free = 1, Staging = 2, ActivePrivate = 3, SealedShared = 4, Evicting = 5, Invalidating = 6, Shrinking = 7, Poisoned = 8}; k_page_state_count = 9 (static_assert на границы).
- **SlotState : uint8** — {Free = 0, Admitting = 1, Prefilling = 2, Decoding = 3, IdleWarm = 4, Preempting = 5, Releasing = 6}; k_slot_state_count = 7.
- **TierLevel : uint8** — {none = 0, l1_vram = 1, l2_ram = 2, l3_disk = 3}.
- **ReuseMissReason : uint8** — {none_cold = 0, hit_l1_extend = 1, hit_l1_checkpoint = 2, hit_l2_ram = 3, hit_l3_disk = 4, isolation_off = 5, unaligned_prefix = 6, cache_disabled_req = 7, vmm_shrunk_evicted = 8, tier_evicted_before_restore = 9, tier_eio_quarantined = 10, tier_enospc_unparked = 11, tier_checksum_corrupt = 12, tier_metadata_mismatch = 13, restore_cancelled = 14, restore_host_pin_oom = 15, bundle_unsupported = 16}; k_reuse_miss_reason_count = 17.
- **TierHandle** — {generation, store_id (u64), level}; valid() = generation != 0 && store_id != 0 && level != none; operator== default; trivially_copyable.
- **tier_level_of(tier::Location) constexpr** — host_ram → l2_ram; disk → l3_disk; иначе none.
- void note_reuse_miss(ReuseMissReason, const char* detail = nullptr).

### class TierIndex
- ctor; next_generation() noexcept. attach(prefix_tokens, images, eff_tenant, store_id, level, page_tokens, min_prefix_align_tokens, generation = 0) → bool. match_prefix(prompt, images, eff_tenant, max_match_pages, page_tokens, min_prefix_align) → pair<int32, TierHandle> noexcept. find_exact_id(prefix, images, eff_tenant, page_tokens, min_prefix_align) → u64 noexcept. detach(store_id); clear(); node_count() noexcept; verify_invariants() const.
- Приватно: k_invalid_node = −1; k_max_detached_ids = 4096. **Node** — {parent, tenant_ns, chain_hash, handle, is_alive, has_image, image_digest (array<u64,4>), tokens, children (unordered_map<u64, vector<i32>>)}. alloc_node(); prune_node(node_id); compact_trailing_nodes(). Поля: next_generation_ = 1; clear_watermark_; alive_nodes_; nodes_; free_nodes_; store_index_ (unordered_map<u64, i32>); detached_ids_ (unordered_set<u64>); detached_ring_ (deque<u64>).

### WarmSlot и обёртки
- **WarmSlot** — {active, tenant_ns, prompt_tokens, saved_split, tokens, image_digests, drafter_synced}.
- void invalidate_restored_host_pages(models::Model& runtime, page_ids).

### class KvState
- **AdmitScope** — ctor(state, slot_id, on_discard = {}); dtor → discard(); move-ctor; copy deleted. commit(next_state = Prefilling); discard(); slot_id(). Поля: spec_bound (bool), restore_order (u64). Приватно: state_, slot_id_, on_discard_.
- **CheckpointScope** — ctor(state, ckpt_slot); dtor → rollback(); move-ctor; copy deleted. commit(); rollback(); slot(). Приватно: state_, ckpt_slot_.
- ctor(KvPool&, models::Model&, fence_park_reads_fn = {}); copy deleted.
- quiesce_reclaim(); fence_park_reads() noexcept; force_fence_park_reads(); fence_park_slot(models::SlotRef) noexcept; record_park_read(optional<SlotRef>) noexcept.
- kv_admit(slot_id, on_discard = {}) → AdmitScope; kv_checkpoint(ckpt_slot) → CheckpointScope; kv_shrink(desired_pages, release_to_driver = false) → int; restore_expert_cache(mapped_pages).
- release_slot(slot_id); release_admission(slot_id, admit_order) → bool; preempt_slot(slot_id) → optional<KvPreemptedSlot>; trim_tail_pages(slot_id, keep_pages); evict_cached_above(page_limit) → int; evict_unpinned_excluding(protected_pages) → int; cow_page(slot_id, logical_page_idx, evict_policy) → KvCowResult.
- slot_state(slot_id) noexcept; set_slot_state(slot_id, state) noexcept.
- has_idle_warm() noexcept; idle_warm() noexcept; enter_idle_warm(WarmSlot) noexcept; take_idle_warm() noexcept; clear_idle_warm_metadata() noexcept.
- Приватно: pool_, runtime_, fence_park_reads_fn_, slot_states_ (vector<SlotState>), warm_slot_, park_read_active_mask_, park_read_ckpt_mask_ (u64), park_read_pending_, park_read_overflow_ (bool).

## src/engine/live.cpp (1595 строк)

Живой движок seppia: планирование памяти, создание runtime/drafter/store, bind_pool, host_ops (KV park/restore через DMA), generate/warm_prefix, live_stats, open_engine. Неймспейс seppia. Зависит от engine/live.h, cuda/{probe,check,dma,graph,heap,buffer,stream}.h, core/{checked,check,log,math,os,parse,perf}.h, weights/edit.h, engine/{kv_state,loop,memory_map,options,plan}.h, image/image.h, kernels/blas/blas.h, models/common/{dflash2_config,elastic,hybrid,model,registry,sampler,spec/policy}.h, nn/embedding.h, seppia/{engine,vram}.h, mem/layout.h, runtime_headers.inc, cuda_runtime.h.

### Свободные функции
- **register_builtin_models()** — std::call_once; внутри `#include "runtime_entries.inc"` (регистрация семейств).
- **make_runtime_config(selection, allow_pruned_unembed, enable_multi_shape = false) → RuntimeConfig** — selection.resolved.options.kv_grow && !selection.vmm_supported → call_once log::info "cuda: VMM unavailable on device (e.g. Windows TCC); disabling --kv-grow and using contiguous cudaMalloc fallback" + perf note "vmm_fallback". Возврат build_runtime_config(selection, allow_pruned_unembed, enable_multi_shape).
- **probe_live_hardware(opt) → PlanHardware** — hw.devices.reserve(1 + peer_gpu_ids.size()); blas::prewarm(device_index, nullptr); hw.devices.push_back(gpu::snapshot_device(device_index, device_index, true)); vmm_supported = primary.vmm_granularity_bytes != 0; supports_nvfp4_gemm = facts.has_block_scaled_mma && blas::supports_nvfp4_gemm. По peer_gpu_ids: snapshot_device(pid, device_index, false). cpu_feat = probe_cpu_features(); cpu_topo = probe_cpu_topology(). hw.host = HostSnapshot{mem = host_mem_info(), pinned_bytes = PinnedHost::total_pinned_bytes(), pin_limit_bytes, pin_headroom_bytes, page_bytes, has_pin_limit_override, is_windows, is_wddm_host, supports_avx2 = has_avx2 && has_fma && has_f16c, usable_physical_cores, platform_pin_budget_bytes = primary.has_luid ? windows_dxgi_non_local_budget_bytes(luid, luid_node_mask) : nullopt}. hw.measure_drafter = &dflash2::measure_placements.
- **plan_engine_memory(options, enable_spec, pressures = {}) → MemoryPlanResult** — validate_options; register_builtin_models; hardware = probe_live_hardware; hardware.pressures = pressures; plan_model_memory(options, detect_model(model_path), hardware, enable_spec).
- **find_dflash2(model_path)** — dflash2::discover_checkpoint(model_path).
- **open_engine(options) → unique_ptr<Engine>** — validate_options; DeviceGuard(options.device_index); optional<Sources> sources. gpu::retry_on_pressure(plan-lambda, adjust-lambda, cleanup-lambda):
  - plan: selected = plan_engine_memory(options, true, history); Candidate{result, is_feasible, reject_reason, observed, selected}.
  - adjust(candidate, adjustment, phase): !sources → sources = candidate.result.sources; sources->revalidate(); sources->id() != candidate.result.sources.id() → runtime_error "engine sources changed during preparation"; adjustment не пуст → log::info "engine: <adjustment>"; candidate.result.plan.adjustment = adjustment; return make_unique<LiveEngine>(options, candidate.result, phase).
  - cleanup: ledger.refresh(observe_memory); !snapshot().healthy → runtime_error "memory backing lost during cleanup"; sources → revalidate.

### Анонимный неймспейс
- **seconds_since(t0)** — duration<double>(now − t0).
- **derive_model_id(base_id, edit_kind)** — ablation || combined → base + "-abliterated"; иначе base.

### class LiveEngine (final, Engine)
- **ctor(options, selection, phase)** — engine_perf_.strict_fastpath.store(options.strict_fastpath, release); RequestScope init_scope(&engine_perf_); device_index_ = options.device_index; live_engine_count().fetch_add(1, acq_rel); t_start = now. try: cfg = admit_base(options, selection); LoopConfig loop_cfg{}; LoopHostOps host_ops{}; bind_pool_and_tiers(selection, cfg, phase, loop_cfg, host_ops); prepare_and_publish(selection, loop_cfg, move(host_ops), t_start). catch (...) → cleanup(); throw.
- **live_engine_count()** — static atomic<int>.
- **cleanup() noexcept** — loop_ → stop() + reset. NothrowDeviceGuard(device_index_): aux_park_stream_ → drain_teardown; runtime_ → drain_teardown(stream) + try bind_drafter(nullptr) catch; drafter_.reset(). live_engine_count().fetch_sub == 1 → nn::release_host_embed_staging().
- **admit_base(options, selection) → RuntimeConfig**:
  - plan.kv_resident_disable_reason == sealed_unsupported → note_engine "kv_resident_sealed_unsupported" (info).
  - !plan.adjustment.empty() → perf note_engine "startup_pressure".
  - ledger = cuda::memory_ledger(); ceilings по plan.cards: {device, card.device_id}, card.vram_floor_bytes, cap (vram_budget_bytes). budget_ = Budget(ledger, ceilings). ledger.refresh(observe_memory); ledger.verify().
  - drafter_dropped_for_vram → note "auto_drafter_vram_off". is_embed_host && !override → note "auto_embed_host" (info). spill_mode_fallback_reason → log::info "spill: ..." + note "spill_mode_gpu_fallback" (info).
  - NDEBUG → cudaDeviceSetLimit(cudaLimitStackSize, 0).
  - cfg = make_runtime_config(selection, use_pruned_unembed); edit_plan = weights::edit::upload(selection.edit, nullptr, cfg.model); runtime_ = models::open_model(cfg, move(edit_plan)).
  - shared_weights = runtime_->shared_drafter_weights(); drafter_res = validate_runtime_drafter(selection, has_native_mtp, embed != null). draft_settings = resolved.options.drafter; draft_ctx = plan.fitted_ctx_tokens. kind != none && !placement → reserve = cfg.vram_floor_bytes; !kv_grow → reserve = sat_add(reserve, kv_bytes_for(draft_ctx)).
  - reduced_draft_format && kind != none → note "dflash2_auto_quant" + log::info "dflash2: ...". kind != none → log::progress "load" "<kind> drafter".
  - uses_native_loader(has_dflash2_path) → drafter_ = runtime_->make_native_drafter(kind, settings, draft_ctx); иначе kind != none → drafter_ = draft::make(kind, settings, facts, use_cuda_graphs, model_path, &shared_weights, draft_ctx, stream).
  - drafter_off_reason_ = drafter_res.off_reason. drafter_ && kind != drafter_kind → runtime_error "loaded drafter differs from the planned kind". kind != none && !drafter_ → drafter_required → runtime_error "requested drafter unavailable"; иначе off_reason = "runtime does not support planned drafter". off_reason не пуст → note "auto_drafter_unavailable". runtime_->bind_drafter(drafter_.get()). return cfg.
- **bind_pool_and_tiers(selection, cfg, phase, loop_cfg, host_ops)**:
  - vram_floor = cfg.vram_floor_bytes; steady_vram_floor = cfg.inference_vram_floor_bytes(). log::progress "load" "done=0 total=0 label=warmup". ledger.refresh + verify. phase = gpu::Phase::prepare. plan::bind_pool(*runtime_, drafter_.get(), pool). log::info "engine: batch pool slots=... ckpt=... verify_rows=... neural=... suffix=... kv_pages=.../... prefill_chunk_tokens=...". checkpoint_slots.value_or(0) > pool.checkpoint_slots → note "checkpoint_slots_clamped" (isolation off ? "checkpoint slots disabled by cache isolation" : "checkpoint slots limited by runtime capacity or available VRAM"). bspec = runtime_->batch_spec(); resolved_policy = runtime_->resolved_policy(); kv_format_ = runtime_->kv_format().
  - tier::Fingerprint fp: model_hash = runtime_->model_hash(); policy_hash = weights::hash(resolved_policy); edit_hash = runtime_->edit_plan().hash; drafter_hash = drafter_ ? fingerprint_hash() : 0; kv_format; kv_page_tokens = bspec.page_tokens > 0 ?: 16; recurrent_state_dtype. fingerprint_ = fp.
  - fam = find_family(detected.family); supports_tier_parking = !fam || fam->caps.supports_tier_parking. full_snapshot_bytes = checked::add(mul(max_kv_pages, kv_page_bytes), checkpoint_bytes). tier_settings = resolved.options.tier. Windows && !platform_pin_budget → cudaGetDeviceProperties; luidDeviceNodeMask != 0 → platform_pin_budget_bytes = windows_dxgi_non_local_budget_bytes(luid, mask). host_mode == auto_size → uses_kv_resident() ? disabled : planned_host_budget_bytes = plan.host_kv_budget_bytes. supports_tier_parking && isolation != off → os::trim_heap(); store_ = tier::make(tier_settings, fp, full_snapshot_bytes).
  - loop_cfg: prefill_chunk_tokens, min_park_tokens, itl_target_ms, idle_vmm_reclaim_ms = resolve_idle_vmm_reclaim_ms(kv_idle_reclaim_ms), vram_floor_bytes = steady_vram_floor, use_multi_slot_spec, cache_isolation, kv_layout, uses_kv_resident.
  - committed_plan_ = plan. is_auto_ctx = (!ctx override || auto_fit) && !kv_pool_tokens. vmm_granularity_bytes = cuda::vmm_granularity_bytes().
  - **host_ops.on_worker_start** = lambda(role) mutable: cuda::bind_thread_device(device_index_); role == parking → return. RequestScope(true) scope; static atomic next_generation{1}; generation = fetch_add(relaxed). cache = runtime_->expert_cache(). observe(stage, used_out): sync_setup(stream); plan::validate_bound_pool; charges.refresh + verify; device = inspect({device, device_index_}); !resolved → runtime_error "missing device budget"; used_out → max(owned_bytes, observed_used_bytes); cache->report(committed_plan_.expert_layers); arenas = runtime_->working_arenas() + park_bounce_; log::info "engine: layout_v1 " + gpu::format_layout(committed_plan_, stage, generation, arenas, account). observe("bound", &bound_used_bytes). prepare_worker(pool, vram_floor, use_graphs). base = observe("protected", &protected_used_bytes). cap = budget_cap ?: nullopt. !explicit_reserve_bytes → steady_ceilings по картам: card_is_wddm (device_index_ ? is_wddm : gpu::read(card).is_wddm); card_vram_bytes = telemetry_vram_info ?: primary_vram_bytes; steady_floor = compute_steady_vram_floor(card_is_wddm, card_vram_bytes, explicit_reserve); eff_floor = min(card.vram_floor_bytes, steady_floor); device_index_ → steady_primary_floor; ceilings.push. !empty → budget_ = Budget(charges, steady_ceilings).
    - cache → charges.refresh; dev_now = inspect; cur_free = free_bytes ?: 0; cur_owned = max(owned, observed) ?: 0; graph_pool_bytes = graph_pool_reserved_bytes(device_index_); spent_graph_bytes = max(graph_pool_bytes, sat_sub(protected_used, bound_used)). extra_resident_verify_pairs: use_graphs && drafter_ && max_slots > 1 → max_verify_rows = floor_verify_bucket_rows(max_spec_verify_rows); off_caps/res_caps = compute_warm_verify_caps(max_slots, max_verify_rows, true/false); по k_slot_buckets: slots = min(bucket, max_slots); slots > 1 → по k_verify_bucket_rows: rows ∈ (off_caps.batch_rows, res_caps.batch_rows] && ≤ slots·k_max_decode_m → ++pairs; slots == max_slots → break.
    - fill_plan = model::plan_startup_elastic_fill({use_cuda_graphs, can_become_direct, num_layers, has_drafter, pool, expected_warm_graph_count, graph_pool_bytes, spent_graph_bytes, extra_resident_verify_pairs, bytes_to_full_direct, steady_primary_floor_bytes, cur_free_bytes, cur_owned_bytes, budget_cap_bytes}). cache->runtime_headroom_bytes = vram::k_min_safety_bytes. fill_plan.should_fill → was_offloaded_before_fill = batch_spec().has_offloaded_experts; prepared_after_fill = false; fill_budget = Budget(charges, {device, fill_ceilings.floor_bytes, cap_bytes}); cache->fill(device_index_, stream, callback(direct, trim_inactive): direct → fill_budget.reset(); runtime_->bind_expert_dispatch(direct, trim_inactive); prepare_worker(pool, steady_primary_floor, use_graphs); direct → prepared_after_fill = true; !direct && !fill_budget → refresh + retry_ceilings = compute_elastic_fill_ceilings(steady_primary_floor, budget_cap, retry_free, retry_owned, k_min_safety_bytes); fill_budget = Budget(...); fill_plan.allow_direct). use_graphs && !prepared_after_fill && was_offloaded && !has_offloaded_experts → fill_budget.reset(); prepare_worker(...). Иначе cache->finalize_floor_slots().
    - cuda::trim_device_mem_pools(stream). is_auto_ctx → charges.refresh; free_vram = dev_after.free_bytes ?: 0; obs_used = max(owned, observed); ram_headroom = available_ram_above_floor(k_min_host_headroom_bytes); pin_headroom = pin_after.cap ? sat_sub(cap, owned) : ram_headroom. provable_max_pages = mem::reconcile_pages(ReconcileInput{planned_reserved_pages, initial_mapped_pages, free_vram_bytes, steady_floor_bytes, cap_bytes, observed_used_bytes, vmm_granularity_bytes, elastic_reclaimable_bytes, kv_layout, uses_kv_resident, host_pin_headroom_bytes, host_ram_headroom_bytes, host_page_bytes, is_auto_ctx = true}). provable < reserved_kv_pages → pt = max(1, page_tokens); new_ctx = provable·pt; runtime_->clamp_max_ctx_tokens(new_ctx); committed_plan_.pool.reserved_kv_pages = provable; pool.ctx_tokens = new_ctx; kv_reserved_pages = provable; fitted_ctx_tokens = new_ctx; note "ctx_reconciled_post_capture" (info).
    - observe("committed") != base → logic_error "expert fill displaced a protected arena". worker_perf_scope_ = move(scope).
  - **host_ops.on_worker_stop** — worker_perf_scope_.reset().
  - **host_ops.drain_stream** — aux_park_stream_ → drain_teardown; park_read_pending_ = false; runtime_ → drain_teardown(stream).
  - **host_ops.fence_park_reads** — !park_read_pending_ || !runtime_ → return; park_read_done_ev_.wait(stream); park_read_pending_ = false.
  - **host_ops.is_device_fatal** — NothrowDeviceGuard; cuda::is_fatal_error(cudaPeekAtLastError()).
  - **host_ops.query_vram_bytes** — free_avail = try_available_vram_above_floor(dev, 0); info = telemetry_vram_info; оба → {free_avail, info.total} : {0, 0}.
  - **host_ops.query_vram_headroom_bytes** — try available_vram_above_floor(dev, steady_vram_floor); catch → nullopt.
  - aux_park_stream_ = OwnedStream::create(true); park_src_ready_ev_ = Event::create(disableTiming); park_read_done_ev_ = Event::create(disableTiming).
  - vram_headroom_bytes = plan.observed.limits не пуст ? sat_sub(free_bytes, floor_bytes) : 0. park_chunk_bytes = (store_ && full_snapshot_bytes) ? choose_vram_park_bounce_bytes(full_snapshot_bytes, vram_headroom_bytes) : 0. park_chunk_bytes > 0 && host_mode != disabled → park_bounce_ = DeviceBuffer(park_chunk_bytes); try_pin(park_chunk_bytes) → park_pinned_stage_ : note "kv_park_pageable_stage".
  - **park_capacity(need)** лямбда — !park_bounce_ && store_ && park_chunk_bytes > 0 → lazy_chunk = min(park_chunk_bytes, 16 MiB); park_bounce_ = DeviceBuffer(lazy_chunk); !park_pinned_stage_ → try_pin ?: note. Exhausted → 0. return min(park_bounce_.bytes(), need).
  - **pinned_stage(need)** — park_pinned_stage_.bytes() ≥ need ? data() : nullptr.
  - **submit_park(pack_plan, submit)** — park_capacity(total) == 0 → false. aux = aux_park_stream_. park_src_ready_ev_.record(runtime_->stream()). try submit(aux): true → park_read_done_ev_.record(aux); park_read_pending_ = true; true. catch → sync_setup(aux); throw. sync_setup(aux); false.
  - **transfer_pages_d2h(pack_plan, offset, total, host_dst, host_is_pinned, stream)** лямбда — SEPPIA_CHECK(stream == aux && host_dst && offset ≤ total_bytes && total ≤ total_bytes − offset). chunk_cap = min(total, park_bounce_.bytes()). stage_ptr = !host_is_pinned ? pinned_stage(chunk_cap) : nullptr. park_src_ready_ev_.wait(stream). cursor = SegmentCursor(pack_plan.segments); seek(offset). dma_ops reserve min(segments, 256). Пока copied < total: take = min(chunk_cap, total − copied); wrote = cursor.next_pack_ops(park_bounce_.data(), take, dma_ops); SEPPIA_CHECK(wrote == take). park_dma_.copy_async(dma_ops, stream). host_is_pinned → cudaMemcpyAsync(host_dst + copied, bounce, wrote, D2H, stream). stage_ptr → memcpyAsync(stage, bounce) + sync_download + memcpy(host_dst + copied, stage). Иначе memcpyAsync(host_dst, bounce, D2H) + sync_download. copied += wrote. return true.
  - **host_ops.snapshot_pages_to_bytes(page_ids, state_slot, out_blob)** — !runtime_ → false. runtime_->prepare_transfer(stream, state_slot). bundle = StateBundle{}; !describe_state_bundle(page_ids, state_slot, bundle) → false. SEPPIA_CHECK(family_magic != 0 && schema_version ≥ 1). vram_bytes = bundle.vram_segments.total_bytes; host_bytes = bundle.host_mirror_bytes; total = bundle.total_bytes(); 0 → false. vram_bytes == 0 → out_blob.resize(host_bytes); pack_host_kv_pages(page_ids, 0, host_bytes, data); true. Иначе submit_park(bundle.vram_segments, submit: out_blob.resize(total); !transfer_pages_d2h(vram_segments, 0, vram_bytes, data, false, aux) → false; host_bytes > 0 → pack_host_kv_pages(page_ids, 0, host_bytes, data + vram_bytes); true).
  - **host_ops.park_pages(entry, page_ids, state_slot, protected_id, out_store_id)** — !store_ || !runtime_ → false. prepare_transfer; describe_state_bundle; SEPPIA_CHECK magic; vram_bytes; total; 0 → false. write_combined(offset, chunk, host_dst, host_is_pinned, stream): done = 0; offset < vram_bytes → take_vram = min(chunk, vram_bytes − offset); !transfer_pages_d2h(...) → false; done += take_vram. done < chunk → host_off = (offset + done) − vram_bytes; take_host = chunk − done; pack_host_kv_pages(page_ids, host_off, take_host, host_dst + done). true. vram_bytes == 0 → id = store_->park_chunked(entry, total, write_combined, aux_stream, protected_id); !id → false; out_store_id = *id; true. Иначе submit_park(vram_segments, submit: id = store_->park_chunked(entry, total, write_combined, aux, protected_id); !id → false; out_store_id = *id; true).
  - **host_ops.restore_pages(store_id, page_ids, state_slot, cancel)** — !store_ || !runtime_ || cancel.is_requested() → false. prepare_transfer; describe_state_bundle; SEPPIA_CHECK; vram_bytes/host_bytes/total; 0 → false. chunk_cap = vram_bytes > 0 ? park_capacity(vram_bytes) : 1; 0 → false. aux = aux_park_stream_. cursor = SegmentCursor(bundle.vram_segments.segments); dma_ops reserve. restored_pos = 0; host_pages_unpacked = false. read_chunk(offset, chunk, host_src, host_is_pinned, stream): cancel → false. SEPPIA_CHECK(stream == aux && host_src && offset == restored_pos && chunk > 0 && chunk ≤ total − restored_pos). consumed = 0. offset < vram_bytes → vram_chunk = min(chunk, vram_bytes − offset); stage = !host_is_pinned ? pinned_stage(chunk_cap) : nullptr. Пока copied < vram_chunk: cancel → false; take = min(chunk_cap, vram_chunk − copied); unpacked = cursor.next_unpack_ops(bounce, take, dma_ops); SEPPIA_CHECK(unpacked == take). src = host_src + copied; stage → memcpy(stage, src, take), src = stage. cudaMemcpyAsync(bounce, src, take, H2D, stream); !host_is_pinned → sync_setup(stream). park_dma_.copy_async(dma_ops, stream). copied += take. consumed += vram_chunk. consumed < chunk → host_off = (offset + consumed) − vram_bytes; take_host = chunk − consumed; host_pages_unpacked = true; unpack_host_kv_pages(page_ids, host_off, take_host, host_src + consumed). restored_pos += chunk. return !cancel.is_requested().
    - park_src_ready_ev_.record(runtime_->stream()); .wait(aux). RestoreInvalidateScope RAII {rt, pages, sync_stream, dirty}: деструктор → dirty && rt → drain_teardown(sync_stream); try invalidate_restored_host_pages(*rt, pages). restored = store_->restore_chunked(store_id, total, read_chunk, aux, cancel, bundle.requires_host_visible_sync) (catch → sync_setup(aux); throw). restored && !cancel → SEPPIA_CHECK(restored_pos == total && (vram_bytes == 0 || (cursor.done() && position == vram_bytes)), "incomplete KV restore"); host_bytes > 0 → invalidate_restored_host_pages(*runtime_, page_ids); host_pages_unpacked = false. runtime_->finalize_unpack(aux, state_slot). sync_setup(aux). park_read_pending_ = false. return restored && !cancel.is_requested().
- **prepare_and_publish(selection, loop_cfg, host_ops, t_start)**:
  - spec = plan.spec_plan.value(). loop_ = make_unique<engine::Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg, move(host_ops)).
  - vram_info = telemetry_vram_info(device_index_).value_or({0, facts.vram_bytes}). ledger.refresh + verify. observed = inspect({device, device_index_}); !observed || !is_resolved → runtime_error "missing device budget". process = process_usage_bytes(device_index_). selection.sources.revalidate(). cap = vram_budget_bytes. log::info "engine: device=... vram_budget_bytes=... process_vram_bytes=... observed_owned_bytes=... observed_pending_bytes=...".
  - model_id_ = derive_model_id(runtime_->default_model_id(), edit_plan.kind). bspec = batch_spec(). resolved_policy. precision = resolved.profile.precision; w13_expert/w2_expert/wproj[0] → precision; precision.kv = kv_format_.
  - LiveStats st: model_id, gpu_name = facts.name, gpu_pci_bus_id, gpu_cc = facts.cc(), gpu_has_sm120a = has_block_scaled_mma, gpu_sms, mem_bw_gbps, vram_used = total − free, vram_total, ready_s = seconds_since(t_start), precision_name = gpu::describe(precision) (+ " head=exl3" если policy.head == exl3), dense_summary = weights::summarize(resolved_policy). expert_layers не пуст → residency = gpu::summarize_residency(committed_plan_, moe_layers.size(), moe_layers.front().experts) → resident_layers/total_layers; иначе из plan. kv_page_bytes_ = bspec.kv_page_bytes. rt_chunk = effective_prefill_chunk_tokens(); effective_prefill_chunk_tokens_ = rt_chunk > 0 ? min(loop_cfg.prefill_chunk_tokens, rt_chunk) : loop_cfg.prefill_chunk_tokens. embed_on_host, kv_format, kv_bytes = kv_page_bytes > 0 ? max(0, mapped_kv_pages)·kv_page_bytes : kv_bytes_for(max_ctx). max_ctx_tokens = usable_max_ctx_tokens(). used_ctx = 0. prefill_chunk_tokens. active_slots = 0. max_slots = bspec.max_slots. preemptions = 0. drafter = drafter_ ? kind() : none; drafter_is_auto = spec.is_auto; drafter_label = spec.label; drafter_ → label.empty() ? display_name() : label; drafter_workspace_bytes. !drafter_ && !off_reason.empty() → label = "off (<reason>)". drafter_min_confidence. kv_mem = kv_memory_stats() → kv_vmm_committed/reserved. edit_kind. has_vision. pruned_unembed_active. batch_size_max = max(1, max_slots). active_loras по options.loras: {id = id.empty() ? path_utf8(stem) : id, path_utf8, strength, mode}. parking = store_ ? store_->stats() : {}. spill = runtime_->spill_stats(). Под stats_mu_: cached_stats_ = move(st).
- **dtor** — cleanup().
- **Публичный интерфейс Engine**: model_id() → model_id_; max_ctx_tokens() → usable_max_ctx_tokens(); has_vision(); supports_logprobs(); max_batch_slots() → runtime_ ? batch_spec().max_slots : 1; max_batch() = max_batch_slots(); set_max_batch_limit(max_batch) → loop_ ? loop_->set_max_active_slots(max_batch) : (max_batch == 1); is_healthy() → !fatal_device_error_ && (!loop_ || loop_->is_healthy()); vision_grid(); supports_sliced_vision(); vision_tile_px(); resident_vram_bytes() → parked_ ? 0 : cached vram_used (под mu_); is_parked(); can_sleep_to_ram() → runtime_ && can_sleep_to_ram() && (!drafter_ || drafter_->can_sleep_to_ram()); sleep_to_ram(ram_floor) — parked_ → true; !runtime_->can_sleep → note "ram_park_unsupported" + false; drafter_ && !can_sleep → note + false; DeviceGuard; loop_ && store_ → force_park_to_disk(); loop_->clear_caches(l1_vram); aux drain; park_read_pending_ = false; runtime drain; !runtime_->sleep_to_ram(ram_floor) → note + false; drafter_ && !sleep → wake_from_ram() + note + false; parked_ = true; refresh_vram_cache(); true. wake_from_ram() — !parked_ → true; DeviceGuard; !runtime_->wake → false; drafter_ && !wake → runtime sleep(0) + false; parked_ = false; refresh_vram_cache(); true. clear_caches(mask) — DeviceGuard; loop_ → loop_->clear_caches(mask); иначе aux drain + park_read_pending_ = false + runtime drain; l1_vram → runtime/drafter clear_caches; store_ && (l2_ram || l3_disk) → store_->clear(mask); refresh_vram_cache(). flush_kv_to_disk() — DeviceGuard; parked = loop_ ? force_park_to_disk() : (store_ ? flush_to_disk() : 0); refresh_vram_cache(); return.
- **live_stats() → LiveStats** — out = cached_stats_ (под mu_). loop_ → ls = loop_->stats(): active_slots, max_slots, batch_size_current = active_slots, batch_size_max = max(1, max_slots), used_ctx_tokens, preemptions, parked_requests, live_prefill_tok_s, live_decode_tok_s, moe_cache_live/max_slots, moe_cache_direct_experts → spill.direct_experts, kv.mapped_pages → kv_mapped_pages, kv.reserved_max_pages → kv_reserved_pages; kv_page_bytes_ > 0 → kv_bytes = max(0, mapped_pages)·kv_page_bytes; ls.kv_vmm_reserved_bytes > 0 → kv_vmm_committed/reserved. live_chunk = runtime_ ? effective_prefill_chunk_tokens() : 0; > 0 → prefill_chunk_tokens; иначе effective_prefill_chunk_tokens_ > 0 → он. store_ → parking = store_->stats(). perf_gates = snapshot_perf_gates().
- **memory_map() → MemoryMap** — stats = live_stats(); layers = loop_ ? loop_->layer_residency() : {}; hmem = host_mem_info(); pin_lim = ledger.inspect({pin, 0}); host_used = total > available ? total − available : 0. build_memory_map(MemoryMapInput{&stats, &committed_plan_, device_index_, host_total_bytes, host_used_bytes, host_pin_cap_bytes = pin_lim.cap ?: 0, host_pinned_bytes = pin_lim.owned ?: 0, layer_residency}).
- **generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel, on_prefill, on_token_logprobs, on_prefill_progress) → GenerateStats** — RequestScope perf_scope(&engine_perf_); replays_before по decode/spec/mega/wide_suffix/batch_tree graphs. try stats = loop_->generate(...). catch DeviceError → e.is_fatal() → fatal_device_error_.store(true, release); throw. !perf_scope.decode_seen && engine_perf_.decode_graph.seen → decode_seen = true; decode_replays = max(0, after − before); decode_off/warn_off; off → decode_off_reason = reason_str(). Аналогично spec_seen. sync_scoped(dst, src, before): !dst.seen && src.seen → replays_after; delta = max(0, after − before); is_off; delta == 0 && !is_off → return; dst.seen/replays/off/warn_off/off_reason. Для mega_graph/wide_suffix/batch_tree. engine_perf_.drain_worker_notes(perf_scope). finalize_request_metrics(perf_scope, stats). return stats.
- **warm_prefix(prefix) → WarmStats** — out = loop_->warm_prefix(prefix, 0); out.fingerprint = fingerprint_; store_ → out.parking = store_->stats(); refresh_vram_cache(); return.
- **Приватно**: usable_max_ctx_tokens() — !runtime_ → 0. reserved_pages = loop_ ? kv_pool().config().reserved_max_pages : max(1, bspec.max_kv_pages); page_tokens аналогично. max_prompt = plan::max_prompt_tokens(max_ctx, reserved_pages, page_tokens, kv_format, checkpoint_slots > 0). max_prompt > 0 ? max_prompt + 1 : max_ctx.
- **prepare_worker(pool, vram_floor, use_graphs)** — blas::prewarm(device_index_, stream). bspec. pages = ceil_div(prefill_chunk_tokens, page_tokens); pages > mapped_kv_pages → logic_error "selected prefill chunk exceeds initial mapping". warm_pages = iota[0, pages); warm_tokens(chunk). prepare(count): ids = warm_pages.first(ceil_div(count, page_tokens)); runtime_->set_slot_pages(0, ids); runtime_->prefill(PrefillRequest{tokens = warm_tokens.first(count), start_pos = 0, record_taps = drafter_ != null, slot_id = 0, page_ids = ids, total_seq_tokens = count, wants_logits = true}, drafter_.get()); sync_pending_draft_prompt(); reset_slot(0); drafter_ → reset(stream) + reset_slot(0, stream); set_slot_pages(0, {}); sync_setup(stream). prepare(chunk); chunk > 1 → prepare(1). warm_slot_buckets по k_slot_buckets: slots = min(bucket, max_slots); !use_graphs → prepare_batch(*runtime_, {slots, rows = slots, allow_graph = false}); slots == max_slots → break. use_graphs → max_verify_rows = floor_verify_bucket_rows(max_spec_verify_rows); drafter_ && neural_slots > 0 && max_verify_rows > 1 → по count ∈ {4, 3, 2, 1, 8}: count > neural_slots → skip; eff_cap = effective_verify_row_cap(count, max_verify_rows, has_offloaded_experts); neural_cap = count ≥ 5 ? min(eff_cap, 32) : eff_cap; neural_cap ≤ count → skip; drafter_->warm_slots({count}, neural_cap, stream, vram_floor). verify_caps = compute_warm_verify_caps(max_slots, max_verify_rows, has_offloaded_experts). build_verify_buckets(cap) = k_verify_bucket_rows ∈ (1, cap]. solo_verify_buckets = build(solo_rows). solo_rows != batch_rows && buckets > 1 → warm_batch_graphs({1}, solo_buckets, floor); batch_slot_buckets = buckets > 1; batch_verify_buckets = build(batch_rows); warm_batch_graphs(batch_slots, batch_verify, floor). Иначе warm_batch_graphs(warm_slot_buckets, solo_verify_buckets, floor).
- **snapshot_perf_gates() → PerfGates** — decode_graph/spec_graph/mega_graph/wide_suffix/batch_tree/l2_hints/l2_persist/prefill_gemm_pin/sliding_l2_split/moe_mma format(); live_graph_inst_count = load(relaxed); fallback_notes = snapshot_fallbacks().
- **refresh_vram_cache() noexcept** — vram_info = telemetry_vram_info; !info → return. kv_mem = runtime_ ? kv_memory_stats() : {}. draft_ws = drafter_ ? workspace_bytes() : 0. Под mu_: cached vram_used/total, kv_vmm_committed/reserved, drafter_workspace_bytes. loop_ → ls = loop_->stats(): used_ctx_tokens, active_slots, max_slots, batch_size_current/max, preemptions, parked_requests, moe_cache_live/max_slots, moe_cache_direct_experts. store_ → parking. runtime_ → spill, pruned_unembed_active, kv_res (is_active, resident_pages, hit_pct).
- **finalize_request_metrics(perf_scope, stats)** — refresh_vram_cache(). Под mu_: cached_stats_.last_request = stats; vram_used/total, spill, kv_res_*. perf::emit(perf_scope, Summary{kv_format = name_of(kv_format_), reuse_mode = name_of(stats.reuse), prompt_tokens, reused_tokens, generated_tokens, spec_rounds, spec_accepted_tokens, prefill_s, decode_s, ttft_s, vram_used_bytes, vram_total_bytes, has_spill, spill_mode = name_of(spill.mode), spill_hit_pct, spill_cpu_misses, spill_promotions, spill_crossover_tokens, has_kv_resident, kv_resident_pages, kv_resident_hit_pct}).
- Поля: model_id_, drafter_off_reason_, kv_page_bytes_, effective_prefill_chunk_tokens_, committed_plan_, kv_format_ = int8, fingerprint_, engine_perf_, worker_perf_scope_, budget_, runtime_, drafter_, store_, aux_park_stream_, park_src_ready_ev_, park_read_done_ev_, park_read_pending_, park_dma_, park_bounce_, park_pinned_stage_, stats_mu_, cached_stats_, parked_, fatal_device_error_, loop_.

## src/engine/live.h (18 строк)

`#pragma once`. Неймспейс seppia. Зависит от engine/options.h, models/common/{model,registry}.h, mem/layout.h.
- void register_builtin_models().
- models::RuntimeConfig make_runtime_config(selection (MemoryPlanResult), allow_pruned_unembed, enable_multi_shape = false).
- PlanHardware probe_live_hardware(options).
- MemoryPlanResult plan_engine_memory(options, enable_spec, pressures = {}).
