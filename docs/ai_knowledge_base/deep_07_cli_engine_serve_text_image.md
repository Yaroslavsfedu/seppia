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

