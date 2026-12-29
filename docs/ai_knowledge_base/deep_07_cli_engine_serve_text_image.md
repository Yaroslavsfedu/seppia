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

## src/engine/loop.cpp (2679 строк)

Ядро генерационного цикла: очередь запросов, admit/prefill/decode-шаги, checkpoint-сплиты, preempt, tier-park через host_ops, fault-инъекции. Неймспейс seppia::engine. Зависит от engine/loop.h, mem/admission.h, core/{check,checked,fault,math,os,perf}.h, models/common/spill_moe.h, seppia/vram.h, tier/prefix.h.

### Анонимный неймспейс
- k_mixed_decode_to_prefill_ratio = 1.0; k_max_decode_credit_ms = 250.0; k_min_credit_eps_ms = 1e-6; k_max_sync_park_branches = 8.
- **clone_exception(ep)** — rethrow и повторный catch по типам: DeviceError, admission::Exhausted, invalid_argument, out_of_range, logic_error, bad_alloc, runtime_error, exception → runtime_error(what), ... → runtime_error("engine::Loop: unknown worker exception").
- **take_recipient_exception(ep, remaining)** — remaining ≤ 1 → move(ep); иначе clone_exception(ep).
- **is_current_source(store, source)** — store.meta(source.id): тот же указатель → true; иначе id/resident/payload_bytes равны && tier::same_entry.
- **make_pool_config(spec, kv_fmt, isolation) → KvPoolConfig** — page_tokens = spec.page_tokens > 0 ?: 16; min_prefix_align_tokens = spec ≥ page ? spec : page; max_slots = clamp(spec.max_slots, 1, k_max_active_slots); reserved_max_pages = max(1, spec.max_kv_pages); mapped_pages = clamp(spec.mapped_kv_pages, 0, reserved); grow_step_pages = max(1, min(512, reserved)); checkpoint_slots = max(0, spec.checkpoint_slots); branch_mode; isolation; kv_format.

### Loop::Loop(runtime, drafter, store, config, ops, clock)
- Инициализация: runtime_, drafter_, store_, cfg_, ops_, clock_, batch_spec_ = runtime.batch_spec(), spec_gate_(config.spec_policy), kv_pool_(make_pool_config(...)), kv_state_(kv_pool_, runtime_, ops_.fence_park_reads), init_mapped_pages_ = kv_pool_.stats().mapped_pages, max_active_slots_ = kv_pool_.config().max_slots. reload_tier_index().
- start-лямбда(worker, role): promise startup; worker = thread{try { ops_.on_worker_start(role); role == serving → refreshed = runtime_.batch_spec(); refreshed.max_kv_pages ∈ (0, reserved) → kv_pool_.clamp_reserved_max_pages; batch_spec_ = refreshed; refresh_elastic_cache_gauges() } catch → startup.set_exception; return. startup.set_value(); role == parking → bg_park_main() иначе worker_main()}. ready.get().
- try: !sync_bg_park && store_ && ops_.snapshot_pages_to_bytes → start(bg_park_worker_, parking); start(worker_, serving). catch → stop(); throw.
- **~Loop()** — stop(). **stop() noexcept** — stop_mu_; под mu_: stopping_ → return; stopping_ = true; stop_cancel_flag_ = shutdown (release). cancel_bg_park(); cv_.notify_all(); worker_.join(); stop_bg_park(); grammar_worker_.reset().

### now()
- clock_ ? clock_() : steady_clock::now(); fault::should_fail(clock_jump, 0, &jump_s) → +seconds(jump_s ?: 3600).

### generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel, on_prefill, on_token_logprobs, on_prefill_progress) → GenerateStats
- vision_grid = runtime_.vision_grid(); max_prompt = plan::max_prompt_tokens(max_ctx, reserved_max_pages, page_tokens, kv_format, checkpoint_slots > 0). plan::validate(prompt, max_new_tokens, sampling, max_prompt + 1, effective_prefill_chunk_tokens(), has_vision, vision_grid, supports_logprobs, supports_sliced_vision).
- req = make_shared<Request>: prompt_ids, images; !images.empty() → image_digests = compute_image_digests; cache_prompt; checkpoint_splits; checkpoint_split_count = cache_prompt ? clamp(prompt.checkpoint_split_count, 0, 4) : 0; tenant_ns; cache_parkable; max_new_tokens; sampling; !sampling.forced.empty() → forced_owned = copy, sampling.forced = forced_owned; stop_ids; коллбэки; resolved_seed = models::resolve_seed(sampling.seed); stats.prompt_tokens = prompt_ids.size(); submitted_at = now().
- Под mu_: stopping_ → runtime_error "engine::Loop: loop stopped"; fatal_device_error_ → DeviceError(0, true, "engine::Loop: fatal device error"). req->id = next_req_id_++; waiting_.push_back; sync_waiting_gauges_locked(). cv_.notify_one().
- done_lock(req->done_mu); wait(done); err = move(req->error); rethrow. return req->stats.

### warm_prefix(prefix, tenant_ns, cancel) → WarmStats
- prefix пуст → invalid_argument "engine::Loop::warm_prefix: prefix is empty"; prefix.size() ≥ max_ctx_tokens → "prefix exceeds max_ctx_tokens".
- req: prompt_ids = prefix; tenant_ns; max_new_tokens = 0; cancel; resolved_seed = resolve_seed(nullopt); is_warm_only = true; stats.prompt_tokens; submitted_at. Те же проверки stopping_/fatal. waiting_.push_back; wait done; rethrow.
- out = req->warm_stats; out.prefix_tokens = stats.prompt_tokens; reused_tokens; reuse; prefill_s; store_ → out.parking = store_->stats(). return out.

### clear_caches(mask)
- ControlCmd{kind = clear_caches, mask}. Под mu_: stopping_ → return; fatal → DeviceError. control_cmds_.push_back. cv_.notify_one(). wait cmd->done; rethrow cmd->error.

### set_max_active_slots(max_slots) noexcept → bool
- cap = kv_pool_.config().max_slots; max_slots < 1 || > cap → false. Под mu_: max_active_slots_.store(release). cv_.notify_one(). true.

### stats() const → LoopStats
- ks = kv_pool_.stats(); active_slots = active_request_count_ (acquire); live_pf/live_dec = active_slots > 0 ? bit_cast<double>(bits) : 0.0. Под gauges_mu_: LoopStats{active_slots, max_active_slots_, used_ctx_tokens_ (relaxed), ks.preemptions, parked_request_count_, ks, cache_state_.live_slots/max_slots/direct_experts, live_pf, live_dec, kv_memory_.committed_bytes, kv_memory_.reserved_bytes}.

### layer_residency() const — Под gauges_mu_: cache_state_.layer_residency.
### publish_live_prefill(now_ns, tokens, dur_s) — rate = prefill_rate_window_.record(...); live_prefill_tok_s_bits_.store(bit_cast, release).
### publish_live_decode(...) — аналогично decode_rate_window_.
### clear_live_prefill()/clear_live_decode() — window.clear(); bits.store(0, release).
### refresh_elastic_cache_gauges() — ecs = runtime_.elastic_cache_state(); km = runtime_.kv_memory_stats(); Под gauges_mu_: cache_state_ = ecs; kv_memory_ = km.
### effective_prefill_chunk_tokens() — rt = runtime_.effective_prefill_chunk_tokens(); rt > 0 ? min(cfg_.prefill_chunk_tokens, rt) : cfg_.prefill_chunk_tokens.
### make_admit_scope(slot_id) → KvState::AdmitScope — kv_state_.kv_admit(slot_id, on_discard: invalidate_pending_batch_draft_slot(sid); spec_bound → spec_gate_.release_slot(sid); reset_slot_and_drafter(sid)).
### sync_shrink_kv_pages(desired_pages, park_before_evict, protected_id, force_evict_unparked, release_to_driver) → int
- floor_pages = max(desired_pages, init_mapped_pages_). park_before_evict && !force_evict_unparked → unparked = kv_pool_.recent_unparked_branches(min_park_tokens, k_max_sync_park_branches + 1, floor_pages); не пуст → !store_ || size > max || !park_cached_branches_above(floor_pages, protected_id) → return kv_pool_.stats().mapped_pages. Иначе park_before_evict && store_ → park_cached_branches_above(...).
- kv_state_.evict_cached_above(floor_pages); rt_after = kv_state_.kv_shrink(floor_pages, release_to_driver); refresh_elastic_cache_gauges(); return rt_after.
### reclaim_kv_for_vision_scratch(chunk_imgs)
- chunk_imgs пуст || (!query_vram_headroom_bytes && !query_vram_bytes) → return. ks = kv_pool_.stats(); ks.mapped_pages ≤ init_mapped_pages_ → return. vis_need = runtime_.vision_encode_scratch_bytes(chunk_imgs); 0 → return.
- deficit = 0; resolved = false. query_vram_headroom_bytes → headroom; resolved = true; *headroom ≥ vis_need → return; deficit = vis_need − *headroom. !resolved → !query_vram_bytes → return; (free_vram, total_vram); total == 0 || free > total → return; need_free = models::vision_host::sum(cfg_.vram_floor_bytes, vis_need); free ≥ need_free → return; deficit = need_free − free.
- target_pages = init_mapped_pages_. has_layout = cfg_.kv_layout.bytes_per_page() > 0 → gran = max(granularity_bytes, vmm_grow_chunk_bytes); vram_extent(pages) = uses_kv_resident ? index_plane_extent(pages, gran) : extent(pages, gran); cur_bytes = vram_extent(ks.mapped_pages); бинарный поиск lo = init, hi = mapped: mid; freed = sat_sub(cur_bytes, vram_extent(mid)); freed ≥ deficit → lo = mid : hi = mid − 1; target_pages = lo. Иначе batch_spec_.kv_page_bytes > 0 → elastic_pages = mapped − init; pages_needed = 1 + (deficit − 1)/kv_page_bytes; reclaim_pages = min(elastic, pages_needed); target_pages = max(init, mapped − reclaim).
- target_pages ≥ ks.mapped_pages → return. idle_store_id = 0; kv_state_.has_idle_warm() → park_idle_warm_to_tier(0, false, &idle_store_id, true); release_idle_warm(). after = sync_shrink_kv_pages(target_pages, store_ != null, idle_store_id, true, true). after < ks.mapped_pages → perf note "kv_shrink_for_vision_scratch" ("reclaimed idle elastic KV pages before vision encode").

### try_grow_kv_pages(min_needed_pages, preferred_pages) → bool
- ks = stats. min_target = min(reserved_max, max(mapped, min_needed)); want = min(reserved_max, max(min_target, preferred)).
- grow(target, min_req): try { fault::should_fail(vram_oom) → throw Exhausted; grown = runtime_.grow_kv_pages(target, min_req) } catch Exhausted → batch_spec().mapped_kv_pages != ks.mapped_pages → logic_error "KV pressure changed the committed mapping"; target == min_target && !ks.active_slots → throw; return. grown < mapped || > reserved || mapped != grown → logic_error "invalid KV growth result". grown == mapped → return. kv_pool_.grow_mapped(grown); refresh_elastic_cache_gauges(); ks = stats.
- want > mapped → grow(want, min_target). ks.mapped < min_target && want > min_target → grow(min_target, min_target). return ks.mapped ≥ min_target.

### restore_expert_cache(mapped_pages) — kv_state_.restore_expert_cache; refresh_elastic_cache_gauges.

### maybe_reclaim_idle_vmm(force_now)
- !active_.empty() → has_idle_since_ = false; return. !force_now && idle_vmm_reclaim_ms ≤ 0 → сброс; return. ks.mapped ≤ init_mapped → сброс; return.
- !force_now && idle_vmm_reclaim_ms > 0 → cur = now(); !has_idle_since_ → idle_since_ = cur, has_idle_since_ = true, return; elapsed_ms < idle_vmm_reclaim_ms → return.
- store_ == null → has_idle_warm → release_idle_warm(); evict_cached_above(init_mapped); live_pages = highest_live_page_id() + 1; target = max(init, live_pages); after = sync_shrink_kv_pages(target, false, 0, true, true); after ≥ ks.mapped && elastic degraded → idle_reclaim_blocked_ = true; has_idle_since_ = false; return.
- has_idle_warm → parked_tokens = park_idle_warm_to_tier(0, false, &idle_store_id, true); idle_tokens = idle_warm().tokens.size(); parked ≤ 0 || (idle − parked) > min_park_tokens || idle_store_id == 0 || !store_->meta(idle_store_id) → idle_reclaim_blocked_ = true; сброс; note_engine "idle_vmm_reclaim_skipped" ("warm session exceeds tier budget; preserving L1 VRAM"); return.
- recent_unparked_branches(min_park_tokens, max+1, init).size() > max || !park_cached_branches_above(init, idle_store_id) → idle_reclaim_blocked_ = true; сброс; return.
- has_idle_warm → idle_store_id == 0 || !meta → blocked + note ("warm session evicted from tier before reclaim; preserving L1 VRAM"); return. release_idle_warm().
- sync_shrink_kv_pages(init, true, idle_store_id, false, true); has_idle_since_ = false.

### reset_slot_and_drafter(slot_id) noexcept — slot_id < 0 → return. kv_state_.fence_park_slot(SlotRef{slot_id, active}); try runtime_.reset_slot(slot_id) catch; drafter_ → try drafter_->reset_slot(slot_id, stream) catch.
### sync_slot_pages(slot_id) — pages = kv_pool_.slot_pages(slot_id); runtime_.set_slot_pages(slot_id, pages).
### sync_slot_pages_trimmed(slot_id, prev_pages) — pages; cur = size; prev > cur → resize(prev, −1); set_slot_pages.
### is_identity_pages(pages) noexcept — pages[i] == i для всех.
### seal_and_sync(ar, force_seal_tail) — !cache_parkable || !cache_prompt || kv_synced_tokens ≤ 0 → return. raw_kv = (is_prefilling || committed_gen.empty()) ? seq_tokens : max(0, seq_tokens − 1); kv_tokens = clamp(min(raw_kv, kv_synced_tokens), 0, all_tokens.size()). sr = kv_pool_.seal_pages(slot_id, span(all_tokens, kv_tokens), image_digests, force_seal_tail). sr.deduplicated_pages > 0 → sync_slot_pages(slot_id).
### ensure_sealkv_private_page(ar, next_pos_tokens) → bool
- !kv::is_sealed(kv_format) → true. start_pos = is_prefilling ? prefill_pos : max(0, seq_tokens − 1). next_pos = next_pos_tokens > 0 ?: (start_pos + 1). next_pos ≤ k_seal_sink_tokens + k_seal_eff_tail_tokens → true. page_tokens; first_sealed_pos = seal_pack_block_begin(start_pos)·k_seal_block_tokens; logical_page = first_sealed_pos/page_tokens. pages = slot_pages; logical_page вне [0, size) → true. cow = kv_state_.cow_page(slot_id, logical_page, none). !cow.is_ok → need_pages = size − logical_page; pol = ensure_kv_capacity(need_pages); cow = cow_page(..., pol); !ok && pol != all → cow_page(..., all). !ok → false. cow.is_copied → copies → src/dst pids → runtime_.copy_kv_pages(dst, src); sync_slot_pages. true.
### build_slot_sampling(ar, has_gumbel) noexcept → SlotSampling
- params: temperature, top_k = value_or(0), top_p, min_p. penalties: presence/frequency/repeat. rng_seed = resolved_seed; rng_counter. forced_token_id = committed_gen.size() < forced_owned.size() ? forced_owned[gen_n] : −1. logprobs_top_k = wants_logprobs ? s.logprobs_top_k : 0. has_bitmask = constraint && is_active. has_modifiers = s.has_logit_modifiers(). has_gumbel_coupling = has_gumbel && temperature > 0 && forced_token_id < 0. want_logprobs = wants_logprobs(s).
### preferred_pages(ks, step) noexcept — ks.mapped + min(reserved − mapped, max(1, step)).
### ensure_kv_capacity(need_pages, protected_id = 0) → KvEvictMode
- need ≤ 0 → none. ks = stats. ks.free_pages ≥ need → none. avail = free + evictable_unpinned; avail < need && mapped < reserved → required = mapped + min(reserved − mapped, need − avail); try_grow_kv_pages(required, preferred_pages(ks, grow_step_pages)); ks = stats; free ≥ need → none. free + evictable ≥ need → store_ && needs_eviction_park(need, false) → park_cached_branches_above(0, protected_id); return unpinned. store_ && needs_eviction_park(need, true) → park. return all.
### ensure_pages_for_step(reqs, out_allocs) → bool
- need = Σ max(0, extra_pages). pol = ensure_kv_capacity(need). try_reserve_step(reqs, out_allocs, pol) → quiesce_reclaim; true. pol != all → store_ && need > 0 && needs_eviction_park(need, true) → park_cached_branches_above(0); try_reserve_step(..., all) → quiesce; true. quiesce; false.
### check_device_fatal_noexcept() const noexcept — fault::should_fail(cuda_device_lost || cuda_watchdog_timeout) → true; !ops_.is_device_fatal → false; try ops_.is_device_fatal() catch → false.
### sync_waiting_gauges_locked() noexcept — waiting_count_ = waiting_.size() (release); parked = Σ is_resumed; parked_request_count_ (release).
### handle_worker_exception(ep, known_fatal) noexcept
- known_fatal || check_device_fatal_noexcept → fatal_device_error_ (release). try runtime_.recover() catch. ops_.drain_stream try/catch. has_batch_prev_step_end_ = false; discard_pending_batch_draft(); release_idle_warm().
- failed_waiting/failed_cmds; fatal → под mu_: swap(waiting_), swap(control_cmds_), sync_waiting_gauges_locked.
- remaining = active_.size() + failed_waiting + failed_cmds. Пока !active_.empty(): slot_err = take_recipient_exception(ep, remaining--); try fail_active(last, slot_err) catch → pop_back + active_request_count_ (release).
- По failed_waiting: error = take_recipient_exception; done = true; notify. По failed_cmds: то же.
### worker_main() noexcept
- Цикл: should_reclaim_now = false; reclaim_wait = nullopt. idle_vmm_reclaim_ms > 0 && !idle_reclaim_blocked_ && active_.empty() && mapped > init → cur = now(); !has_idle_since_ → idle_since_ = cur, has_idle_since_ = true; elapsed_ms ≥ idle_vmm_reclaim_ms → should_reclaim_now = true; иначе reclaim_wait = ms(idle − elapsed). Иначе has_idle_since_ = false.
- should_reclaim_now → has_pending = stopping_ || !waiting_.empty() || !control_cmds_.empty() (под mu_); !has_pending → try maybe_reclaim_idle_vmm(true) catch → idle_reclaim_blocked_ = true, сброс; continue.
- Под unique_lock(mu_): wake_pred = stopping_ || !waiting_.empty() || !control_cmds_.empty() || !active_.empty(); reclaim_wait → cv_.wait_for(lock, wait, pred) : cv_.wait(lock, pred); should_stop = stopping_.
- should_stop → discard_pending_batch_draft(); пока !active_.empty(): req = active_.back()->req; idx = size − 1; try finish_active(idx, cancelled, false) catch → fatal_device_error_; active_.back() == req → pop_back + счётчик; req → под done_mu: !done → finish = cancelled, done = true, notify. Затем cancelled_waiting/cancelled_cmds = swap(waiting_/control_cmds_); sync_waiting_gauges_locked; по req: finish = cancelled, done = true, notify; по cmd: done = true, notify. release_idle_warm(); try ops_.on_worker_stop() catch → fatal. return.
- caught = nullptr; known_fatal = false. try worker_tick() catch DeviceError → known_fatal = is_fatal, caught = make_exception_ptr; catch (...) → caught = current_exception. caught → handle_worker_exception(move(caught), known_fatal).

### handle_control_cmds()
- Под mu_: control_cmds_ пуст || !active_.empty() → return. cmd = move(front); pop_front.
- capture_cmd_err(ep, known_fatal): known_fatal || check_device_fatal → cmd_fatal = true, fatal_device_error_; !cmd_err → cmd_err = move(ep).
- ops_.drain_stream → try/catch capture_cmd_err.
- cmd->kind == force_park → !cmd_err → try cmd->parked_count = run_force_park_on_worker() catch capture. Иначе: mask l1_vram → try { discard_pending_batch_draft(); release_idle_warm(); spec_gate_.reset_all(); kv_state_.evict_cached_above(0); sync_shrink_kv_pages(init_mapped, false, 0, true, true); kv_state_.quiesce_reclaim(); kv_pool_.take_freed_pages(); runtime_.reset_state(); drafter_ → reset(stream); refresh_elastic_cache_gauges(); has_idle_since_ = false; idle_reclaim_blocked_ = false } catch capture.
- clear_l2/clear_l3 → drain_bg_park(); !is_stopping_requested() → clear_l2 && store_ → try store_->clear(l2_ram) catch; clear_l3 && store_ → try store_->clear(l3_disk) catch; try { kv_pool_.clear_tier_entries(); !(clear_l2 && clear_l3) → reload_tier_index(); os::trim_heap() } catch.
- fatal_drain_err = cmd_fatal ? clone_exception(cmd_err) : null. Под cmd->mu: cmd->error = move(cmd_err); cmd->done = true. cmd->cv.notify_all(). fatal_drain_err → handle_worker_exception(move, true).

### compact_cancelled_waiting()
- Под mu_: waiting_ пуст → return. Итерация: is_request_cancelled → cancelled.push_back, erase. !cancelled.empty() → sync_waiting_gauges_locked. По cancelled: finish = cancelled, done = true, notify; ++tick_progress_events_.

### force_release_orphan_slots_and_evict_l1() noexcept
- discard_pending_batch_draft(); release_idle_warm(). active_.empty() → по s ∈ [0, max_slots): kv_pool_.is_slot_active(s) → spec_gate_.release_slot(s); try kv_state_.release_slot(s) catch; reset_slot_and_drafter(s). try kv_state_.evict_cached_above(0) catch.

### compute_admit_headroom(req) noexcept → AdmitHeadroom
- remaining_gen_tokens = max(0, max_new_tokens − committed_gen.size()). spec_tokens = (remaining > 1 && drafter_ && use_multi_slot_spec) ? min(drafter_->max_tokens(), remaining − 1) : 0. seal_tail_tokens = (is_sealed && checkpoint_slots > 0 && cache_prompt && cache_parkable) ? k_seal_eff_tail_tokens : 0. AdmitHeadroom{remaining_gen_tokens, spec_tokens, seal_tail_tokens}.

### try_admit_waiting()
- Цикл: compact_cancelled_waiting(). Под mu_: waiting_ пуст || stopping_ || !control_cmds_.empty() → return. cand = waiting_.front(). is_request_cancelled(*cand) → continue. fatal_device_error_ → под mu_: front == cand → pop + sync; под done_mu: error = DeviceError(0, true, "engine::Loop: fatal device error"), done = true; notify; ++tick_progress_events_; continue.
- fail_admit_front(ep, known_fatal): fatal/check → fatal_device_error_; drain_stream try; front == cand → pop + sync; error/done/notify; ++tick_progress_events_.
- try_admit_front(out_admitted) → bool: try out_admitted = admit_one(cand); return true. catch DeviceError → admit_fatal = is_fatal, err. catch (...) → err. fail_admit_front(move(err), admit_fatal); false.
- admitted = false; !try_admit_front(admitted) → continue. !admitted → !active_.empty() || is_stopping_requested() → compact + return. force_release_orphan_slots_and_evict_l1(). !try_admit_front → continue. !admitted → !active_.empty() || stopping → return. Иначе fail_admit_front(runtime_error("engine::Loop: request exceeds available KV pool capacity (ctx_limit)"), false); continue.
- Успех: front == cand → pop + sync.
### admit_one(req) → bool
- active_.size() ≥ max_active_slots_ (acquire) → false. idle_reclaim_blocked_ = false. drain_store_evictions().
- full_tokens = req->prompt_ids; !committed_gen.empty() → append committed_gen. try_admit_idle_warm(req, full_tokens) → true.
- page_tokens = kv_pool_.config().page_tokens. allow_cache = cache_parkable && cache_prompt && isolation != off. match = allow_cache ? kv_pool_.match_prefix(full_tokens, image_digests, tenant_ns) : {}. is_tier_match = page_ids пуст && checkpoint_tail_pages пуст && tier_store_id != 0.
- allow_restore = allow_cache && store_ && ops_.restore_pages && !req->has_restore_miss. eff_tenant = tier::effective_tenant_ns(isolation, tenant_ns). allow_restore && bg_park_has_matching_prefix(full_tokens, image_digests, eff_tenant, is_tier_match ? 1 : match.reused_tokens + 1) → drain_bg_park(); is_stopping_requested() → false; match = match_prefix(...).
- source (shared_ptr<const tier::Meta>): allow_restore → min_tokens = max(min_prefix_align_tokens, is_tier_match ? 1 : reused + 1); hit = store_->find_prefix(full_tokens, min_tokens, eff_tenant, image_digests); hit && (matched ≥ full_tokens.size() || matched % page_tokens != 0) → hit.reset(). !hit && is_tier_match → hit = PrefixMatch{match.tier_store_id, match.reused_tokens}. hit → source = store_->meta(hit->id); !source || id не совпал || tenant != eff_tenant || !hit->id || matched ≤ 0 || tokens.size() ≥ full_tokens.size() || tokens.size() != matched || !ranges::equal(tokens, full_tokens.first) || !image_digests_match_prefix → req->has_restore_miss = true; kv_pool_.detach_tier_entry(hit->id); source.reset(). Иначе hit->id != match.tier_store_id → kv_pool_.attach_tier_entry(source->entry.tokens, image_digests, tenant_ns, source->id, tier_level_of(source->resident)).
- is_tier_match → match = {}. l1_reused = match.reused_tokens. reuse = l1_reused > 0 ? (checkpoint_slot ≥ 0 ? checkpoint : extend) : none. target_reused = source ? narrow(source->entry.tokens.size()) : l1_reused. initial_extra_pages = source ? ceil_div(target_reused, page_tokens) : 1. copy_pages = source ? initial_extra_pages : checkpoint_tail_pages.size(). unmatched = narrow(full_tokens.size()) − target_reused. admit_need_tokens = narrow(add(unmatched, mul(copy_pages, page_tokens))). newly_pinned_match_pages = (!source && !page_ids.empty()) ? count_unpinned_pages(match.page_ids) : 0.
- drop_reuse_match-лямбда: source.reset(); match = {}; l1_reused = 0; reuse = none; target_reused = 0; initial_extra_pages = 1; copy_pages = 0; unmatched = narrow(size); admit_need_tokens = unmatched; newly_pinned_match_pages = 0.
- is_sealed_kv = kv::is_sealed(kv_format). resumed_with_active = is_resumed && !active_.empty(). max_kv_ratio = resumed_with_active ? 0.75 : 0.92. headroom = compute_admit_headroom(*req). decode_headroom_tokens = headroom.remaining_gen_tokens > 0 ? (resumed_with_active ? 512 : 256) : 0. admit_headroom_tokens = decode_headroom + spec_tokens + seal_tail_tokens.
- mapped_on_entry = stats().mapped_pages. tried_restore = false. active_.empty() && mapped_on_entry > init_mapped_pages_ && elastic degraded → max_match_page = 0; !source → по match.page_ids и checkpoint_tail_pages: max(pid + 1). matched_pages = (!source && l1_reused > 0) ? match.page_ids.size() : 0. req_need_pages = narrow(ceil_div(add(admit_need_tokens, admit_headroom_tokens), page_tokens)). ratio_fit_pages = ceil((matched_pages + req_need_pages)/max_kv_ratio). desired = max({init_mapped, max_match_page, matched + req_need, ratio_fit}). desired < mapped_on_entry → sync_shrink_kv_pages(desired, store_ != null, source ? source->id : 0, true, desired ≤ init_mapped); tried_restore = true; post_shrink = stats(); l1_reused == 0 && post_shrink.mapped ≤ desired && free < req_need → store_ → park_cached_branches_above(0, source->id ?: 0); kv_state_.evict_cached_above(0).
- active_pending_pages = 0. !active_.empty() → snapshots = active_slot_snapshots(); seal_tail_pages = (is_sealed && checkpoint_slots > 0) ? ceil_div(k_seal_eff_tail_tokens, page_tokens) : 0. pending_sum = 0. По active_: current_pages из snapshots по slot_id; entry_remaining = max(0, max_new_tokens − committed_gen.size()). is_prefilling → target_tokens = target_prefill_tokens + (entry_remaining > 0 ? 1 : 0); target_pages = ceil_div(target_tokens, page_tokens); pending_sum += max(0, target_pages − current_pages); seal_tail_pages > 0 && cache_prompt && cache_parkable → += seal_tail_pages. Иначе entry_remaining > 0 → entry_spec_tokens = (drafter_ && use_multi_slot_spec) ? min(drafter_->max_tokens(), max(0, entry_remaining − 1)) : 0; step_growth = min(entry_remaining, max(page_tokens, 1 + entry_spec_tokens)); next_pages = ceil_div(seq_tokens + step_growth, page_tokens); pending_sum += max(0, next_pages − current_pages); is_sealed && seq_tokens ≥ k_seal_distance_tokens → logical_page = (seq_tokens − k_seal_distance_tokens)/page_tokens; slot_pids = slot_pages(slot_id); logical_page ∈ [0, size) && page_refcount(slot_pids[logical_page]) > 1 → pending_sum += size − logical_page. active_pending_pages = min(pending_sum, INT_MAX).
- ks = kv_pool_.stats(). min_admit_headroom(): ks.active_slots == 0 → headroom.remaining_gen_tokens > 1 ? 1 : 0. headroom.remaining_gen_tokens ≤ 0 → seal_tail_tokens. pool_eighth_tokens = max(page_tokens, (reserved_max_pages/8)·page_tokens); min_decode = min(decode_headroom_tokens, pool_eighth); return max(page_tokens, min_decode) + spec_tokens + seal_tail.
- fits(pages, lookahead): after = ks; after.free_pages += pages − after.mapped_pages; after.mapped_pages = pages; plan::can_admit(after, page_tokens, admit_need_tokens, lookahead, max_kv_ratio, active_pending_pages, newly_pinned_match_pages).
- make_capacity_error(suffix): runtime_error("engine::Loop::admit_one: prompt exceeds KV pool capacity" + suffix + " (prompt_tokens=... need_tokens=... mapped_pages=... reserved_pages=... free_pages=... active_pages=...)").
- !fits(ks.mapped_pages, admit_headroom_tokens) → has_idle_warm → store_ → park_idle_warm_to_tier(source ? source->id : 0, true); release_idle_warm(); ks = stats. min_headroom = min_admit_headroom(). !fits(reserved_max, min_headroom) && active_slots == 0 && (source || l1_reused > 0) → drop_reuse_match(). !fits(reserved_max, min_headroom) → ks.active_slots → return false; иначе throw make_capacity_error(""). !fits(mapped, admit_headroom) → min_pages_for(lookahead) — бинарный поиск [mapped, reserved]: fits(mid) → hi = mid : lo = mid + 1. lo_min = min_pages_for(min_headroom); lo_pref = fits(reserved, admit_headroom) ? min_pages_for(admit_headroom) : reserved. grow_pref = max(lo_pref, preferred_pages(ks, grow_step)). runtime_.sync_pending_draft_prompt(); discard_pending_batch_draft(). (lo_min > mapped || grow_pref > mapped) → try try_grow_kv_pages(lo_min, grow_pref) catch Exhausted → grow_err. ks = stats. !fits(mapped, min_headroom) && !source && !match.page_ids.empty() && cached_unpinned > 0 → evict_unpinned_excluding(match.page_ids); ks = stats; всё ещё !fits && cached_unpinned > 0 → store_ → park_cached_branches_above(0, 0); evict_cached_above(0); drop_reuse_match(); ks = stats; !fits(reserved, min_headroom) → active_slots → false; throw make_capacity_error(""). lo_min = min_pages_for(min_headroom). !fits(mapped, min_headroom) && lo_min > mapped → runtime_.clear_caches(); drafter_ → clear_caches(); grow_err = null; try try_grow_kv_pages(lo_min, lo_min) catch → grow_err. ks = stats. !fits(mapped, min_headroom) → active_slots → false; grow_err → rethrow; throw make_capacity_error(" after growth refusal").
- occupied[k_max_active_slots]; max_slots = config().max_slots; по i: occupied[i] = is_slot_active(i). pref_slot = plan::slot(max_slots, occupied); < 0 → false.
- admit_match = source ? {} : match. admit_extra_need = checkpoint_tail_pages.size() + initial_extra_pages. admit_pol = ensure_kv_capacity(admit_extra_need, source ? source->id : 0). slot_id = kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, tenant_ns, pref_slot, admit_pol). slot_id < 0 && admit_pol != all → повторный admit_slot с KvEvictMode::all. slot_id < 0 → !active_.empty() || stats().active_slots > 0 → false. (source || match.reused_tokens > 0) → source.reset(); match = {}; l1_reused = 0; reuse = none; slot_id = admit_slot(id, {}, 1, tenant_ns, pref_slot, all). slot_id < 0 → throw runtime_error("engine::Loop::admit_one: prompt exceeds KV pool capacity").
- kv_state_.quiesce_reclaim(). slot_guard = make_admit_scope(slot_id). invalidate_pending_batch_draft_slot(slot_id).
- start_pos = l1_reused. reuse_location = host_ram. source → SlotRef slot{slot_id, active}; has_slot_state = (branch_mode == checkpointed); restore_slot = has_slot_state ? slot : nullopt. target = kv_pool_.capture_restore(slot_id); slot_guard.restore_order = target.admit_order. kv_state_.fence_park_slot(slot). restored = false; restore_threw = false; metadata_corrupt = false. !is_request_cancelled && is_current_source(*store_, *source) → try restored = ops_.restore_pages(source->id, target.page_ids, restore_slot, effective_cancel_token(*req)) catch admission::Exhausted → note_reuse_miss(restore_host_pin_oom, what); catch os::IoError → restore_threw = true; note_reuse_miss(tier_eio_quarantined, what).
- drain_store_evictions(). current = is_current_source(...). !kv_pool_.owns_restore(target) → logic_error "KV restore destination changed during transfer". restored && current && !cancelled → meta_ok = has_slot_state ? runtime_.apply_slot_metadata(slot, source->entry.runtime_metadata) : source->entry.runtime_metadata.empty(); !meta_ok → restored = false; metadata_corrupt = true; note_reuse_miss(tier_metadata_mismatch); иначе current = is_current_source(...); !owns_restore → logic_error "KV restore destination changed during metadata unpack".
- is_request_cancelled → slot_guard.discard(); под done_mu: finish = cancelled, done = true; notify; ++tick_progress_events_; return true.
- slot_guard.restore_order = 0. restored && current → start_pos = target_reused; reuse = parked; reuse_location = source->resident; source->resident == disk && store_->kind() == host_and_disk → promoted = store_->find_prefix(prefix, start_pos, eff_tenant, image_digests); promoted && matched == start_pos && resident == host_ram → kv_pool_.attach_tier_entry(prefix, image_digests, tenant_ns, promoted->id, l2_ram). Иначе → req->has_restore_miss = true; metadata_corrupt → kv_pool_.detach_tier_entry(source->id); store_->remove(source->id); drain_store_evictions(); !current || restore_threw → detach_tier_entry(source->id). kv_state_.trim_tail_pages(slot_id, 1); start_pos = 0; reuse = none; runtime_.reset_slot(slot_id).
- Иначе match.checkpoint_slot ≥ 0 → kv_state_.fence_park_slot(SlotRef{slot_id, active}); runtime_.copy_slot(SlotRef{slot_id, active}, SlotRef{checkpoint_slot, checkpoint}); !checkpoint_tail_pages.empty() → slot_pids = slot_pages(slot_id); runtime_.copy_kv_pages(slot_pids.data() + page_ids.size() (span по checkpoint_tail_pages.size()), checkpoint_tail_pages). Иначе start_pos == 0 → fence_park_slot; runtime_.reset_slot(slot_id).
- !tried_restore && !is_request_cancelled → restore_expert_cache(mapped_on_entry). sync_slot_pages(slot_id). spec_gate_.bind_slot(slot_id, req->id). slot_guard.spec_bound = true. drafter_ → reset_slot(slot_id, stream).
- pen_hist = plan::resume_penalties(prompt_ids, committed_gen, sampling.repeat_last_n). runtime_.set_slot_modifiers(slot_id, sampling, pen_hist).
- ar = make_unique<ActiveReq>: req; slot_id; all_tokens = move(full_tokens); target_prefill_tokens = all_tokens.size(); prefill_pos = seq_tokens = kv_synced_tokens = start_pos; is_prefilling = true.
- drafter_ && start_pos > 0 → drafter_->observe_slot(slot_id, 0, span(all_tokens, start_pos), null, stream); ar->suffix_synced_pos = start_pos.
- active_.reserve(size + 1). !req->billing_frozen → stats.reused_tokens = clamp(start_pos, 0, max(0, prompt_tokens)); stats.reuse = reuse; stats.reuse_location = reuse_location; billing_frozen = true.
- active_.push_back(move(ar)). slot_guard.commit(SlotState::Prefilling). active_request_count_ (release). return true.
### plan_prefill_split(active_req, max_chunk_tokens) noexcept → SplitPlan
- remaining_tokens = max(0, target_prefill_tokens − prefill_pos). chunk = max(0, max_chunk_tokens). split_to_save = 0. split_is_intermediate = false. next_split_idx = active_req.next_checkpoint_split_idx. page_tokens. vision_grid. allow_sliced_vision. snap_split(pos, align_tokens) = plan::snap_split_before_images(pos, align_tokens, req->images, vision_grid, allow_sliced_vision).
- k_min_implicit_checkpoint_tokens = 64; k_min_prompt_end_pin_tokens = 1024; k_mid_prefill_min_stride = 4096; k_hybrid_stride_pivot = 16384; k_hybrid_high_stride = 16384; k_hybrid_high_scale_threshold = 131072.
- min_ckpt_tokens = (max_new_tokens == 0) ? page_tokens : max(page_tokens, 64). full_aligned = (target/page_tokens)·page_tokens. replay_aligned = (max(0, target − 1)/page_tokens)·page_tokens. aligned_end = (max_new_tokens > 0 && replay_aligned ≥ min_ckpt_tokens) ? replay_aligned : full_aligned.
- split_is_prompt_end = false. req->cache_prompt → по next_split_idx < checkpoint_split_count: raw_split = checkpoint_splits[idx]; aligned_split = snap_split(raw_split, page_tokens); aligned_split < min_ckpt || ≤ prefill_pos || ≤ highest_saved_split || ≥ target → ++idx, continue. aligned_split < prefill_pos + chunk → chunk = aligned_split − prefill_pos; split_to_save = aligned_split; ++idx. Иначе == prefill_pos + chunk → split_to_save = aligned_split; ++idx. break.
- split_to_save == 0 && !prefill_notified && max_new_tokens > 0 && branch_mode == checkpointed && checkpoint_slots ≥ 2 → spill = runtime_.spill_stats(); align = max(page_tokens, min_prefix_align_tokens). low_stride = align_up(4096, align). aligned_end ≥ low_stride·2 → pivot = align_up(16384, low_stride); high_stride = align_up(16384, align). checkpoint_slots ≤ 2 → пока low_stride < 2^20 && low_stride·2 < aligned_end → low_stride <<= 1; high_stride = low_stride. Иначе aligned_end ∈ (pivot, pivot·2] → low_stride = align_up(8192, align); high_stride = low_stride. Иначе aligned_end > 131072 → max_mid = clamp(checkpoint_slots − 1, 1, 4); пока high_stride < 2^20 && high_stride·(max_mid + 1) < aligned_end → high_stride <<= 1.
- spill.is_active → spill_stride = off_gpu_expert_bytes > 0 ? models::compute_spilled_prefill_split_tokens(off_gpu_expert_bytes, measured_pcie_gbps) : 32768; high_stride = max(high_stride, align_up(spill_stride, align)); low_stride = high_stride.
- use_low = (low_stride == high_stride) || (prefill_pos < pivot). local_stride = use_low ? low : high. raw_ladder = use_low ? ((prefill_pos/low) + 1)·low : pivot + (((prefill_pos − pivot)/high) + 1)·high. next_ladder = snap_split(raw_ladder, align). tail_margin = max(page_tokens·2, spill ? (local/4)·3 : local/4). end_next = prefill_pos + min(chunk, remaining_tokens). near_saved = highest_saved_split > 0 && (next_ladder − highest_saved_split) ≤ local/4. near_upcoming_explicit: следующий явный split ∈ [next_ladder, next_ladder + local/4]. next_ladder ≥ min_ckpt && > prefill_pos && ≤ aligned_end − tail_margin && ≤ end_next && !near_saved && !near_upcoming → next_ladder < end_next → chunk = next_ladder − prefill_pos; split_to_save = next_ladder; split_is_intermediate = true.
- split_to_save == 0 && !prefill_notified && checkpointed && checkpoint_slots > 0 → snapped_end = snap_split(aligned_end, page_tokens); worth_implicit_split = snapped_end ≥ min_ckpt; not_near_saved = highest_saved_split == 0 || (snapped_end − highest_saved_split) > page_tokens. worth && snapped_end > prefill_pos && not_near_saved → end_next = prefill_pos + min(chunk, remaining); snapped_end ≤ end_next → snapped_end < end_next → chunk = snapped_end − prefill_pos; split_to_save = snapped_end; split_is_prompt_end = (max_new_tokens > 0 && snapped_end ≥ 1024).
- eff_chunk = min(chunk, remaining_tokens). next_pos = prefill_pos + eff_chunk. SplitPlan{chunk = eff_chunk, next_pos, split_to_save, next_split_idx, split_is_intermediate, split_is_prompt_end, is_final = (next_pos ≥ target_prefill_tokens)}.

### finish_prefill_slot(active_req, split, result, allow_solo_spec)
- result.processed_tokens > 0 → ++tick_progress_events_. result.cancelled || is_request_cancelled → найти в active_ → finish_active(i, cancelled, false); return.
- drafter_ && split.chunk > 0 → dcaps = drafter_->slot_caps(); slot_id < max_suffix_slots → suffix_synced_pos = split.next_pos; slot_id < max_neural_slots → neural_synced_pos = split.next_pos.
- prefill_pos = seq_tokens = kv_synced_tokens = split.next_pos. used_ctx_tokens_ (relaxed). seal_and_sync(active_req). on_prefill_progress → total_to_prefill = max(0, target − reused); done = clamp(next_pos − reused, 0, total); callback(done, total).
- cache_prompt && cache_parkable && split.split_to_save > 0 && checkpoint_slots > 0 → ckpt_pol = unpinned; is_sealed → total_pages = split_to_save/page_tokens; sealed_pages = max(0, split_to_save − k_seal_eff_tail_tokens)/page_tokens; tail_pages = max(0, total − sealed); ckpt_pol = ensure_kv_capacity(tail_pages). split_prefix = span(all_tokens, split_to_save). ck = kv_pool_.attach_checkpoint(slot_id, split_prefix, image_digests, split_is_intermediate, split_is_prompt_end, ckpt_pol, true). ckpt_scope = kv_state_.kv_checkpoint(ck.is_newly_attached ? ck.checkpoint_slot : −1). eff_tenant = effective_tenant_ns(isolation, tenant_ns). maybe_park_evicted(ev): superseded_by_new = ev.tenant == eff_tenant && ev.tokens.size() ≤ split_prefix.size() && equal && ev.image_digests.size() ≤ req digest size && equal; !(ev.is_intermediate && superseded) → park_evicted_checkpoint(ev). По ck.extra_evicted: maybe_park_evicted. ck.is_newly_attached → ck.evicted → maybe_park_evicted; !tail_dst_pages.empty() || !extra_evicted.empty() → kv_state_.fence_park_reads() : fence_park_slot(SlotRef{ckpt_slot, checkpoint}); runtime_.copy_slot(SlotRef{ckpt, checkpoint}, SlotRef{slot_id, active}); !tail_dst_pages.empty() → runtime_.copy_kv_pages(tail_dst_pages, tail_src_pages); ckpt_scope.commit(). ck.checkpoint_slot ≥ 0 → highest_saved_split = max(highest_saved_split, split_to_save).
- !split.is_final → return.
- first_logits_dev = result.last_logits_dev. is_prefilling = false. !prefill_notified → created = highest_saved_split > reused ? highest − reused : 0; stats.cache_created_tokens = created; prefill_notified = true; on_prefill(reused, created).
- remaining_gen = max_new_tokens − committed_gen.size(). !forced_owned.empty() → remaining_gen = min(remaining_gen, forced_owned.size() − committed_gen.size()). remaining_ctx = max_ctx_tokens() − seq_tokens. remaining_gen > remaining_ctx → hit_ctx_cap = true; remaining_gen = max(0, remaining_ctx).
- remaining_gen ≤ 0 → найти в active_ → finish_active(i, hit_ctx_cap ? ctx_limit : length, true); return.
- allow_solo_spec && active_.size() == 1 && slot_id == 0 && drafter_ && !sampling.logprobs && !kv_resident_stats().is_active && (supports_paged_solo_spec() || is_identity_pages(slot_pages(0))) → has_waiting (под mu_); !has_waiting && remaining_gen > 1 && first_logits_dev != null && step_solo_spec(active_req) → return.
- words = kernels::head::bitmask_words(vocab_size); stride = bitmask_stride_words(vocab_size). bm_host; bm_ptr = null. constraint active && words > 0 → bm_host.assign(stride, 0xFFFFFFFF); fill_bitmask(bm_host, words) → bm_ptr.
- sampling = build_slot_sampling(active_req, false). sample = runtime_.sample_slot_logits(slot_id, sampling, bm_ptr, bm_ptr ? stride : 0). sample.error == invalid_logits → fail_active(i, runtime_error("invalid_logits during prefill sample")); return.
- ++rng_counter. reason = stop. tok_arr{sample.token_id}; lp_arr/lp_span из sample.logprob. pre_sample_seq = seq_tokens. keep_going = commit_tokens(active_req, tok_arr, lp_span, reason). keep_going && drafter_ && seq_tokens > pre_sample_seq → neural_synced_pos == pre_sample_seq → neural_synced_pos = seq_tokens; dcaps; slot_id < max_suffix_slots → observe_slot(slot_id, pre_sample_seq, tok_arr, null, stream); suffix_synced_pos = seq_tokens.
- !keep_going → найти в active_ → finish_active(i, reason, reason != cancelled); return.

### step_prefill(ar)
- is_request_cancelled → finish_active(cancelled, false); return.
- decode_slots = Σ !is_prefilling. vision_grid. allow_sliced_vision. chunk_cap = effective_prefill_chunk_tokens(). spill = runtime_.spill_stats(). prefill_budget = (decode_slots == 0 && spill.is_active && spill.mode == hybrid) ? max(chunk_cap, target − prefill_pos) : chunk_cap.
- max_chunk = plan::chunk_tokens(ChunkInput{start_pos = prefill_pos, prompt_tokens = target_prefill_tokens, prefill_chunk_tokens = prefill_budget, active_decode_slots = decode_slots, itl_target_ms, measured_prefill_tok_s, vision_grid, images, allow_sliced_vision}). split = plan_prefill_split(ar, max_chunk).
- need_pages = ceil_div(split.next_pos, page_tokens); cur_pages = slot_pages.size(). need > cur → rreq{slot_id, need − cur}; !ensure_pages_for_step → active_.size() == 1 → finish_active(0, ctx_limit, false) : preempt_one_victim(); return. sync_slot_pages(slot_id).
- ar.next_checkpoint_split_idx = split.next_split_idx. prefill_pos > 0 && !ensure_sealkv_private_page(ar, split.next_pos) → (solo → ctx_limit : preempt); return.
- pages = slot_pages(slot_id). tok_span = span(all_tokens + prefill_pos, split.chunk).
- chunk_imgs: по req->images: end_i = token_pos + vision_grid.tokens(h, w); include = allow_sliced_vision ? (token_pos < next_pos && end_i > prefill_pos) : (token_pos ≥ prefill_pos && end_i ≤ next_pos). !chunk_imgs.empty() → reclaim_kv_for_vision_scratch(chunk_imgs).
- t0 = now(). pre = PrefillResult{}; prefill_err. try runtime_.prefill(PrefillRequest{tokens = tok_span, images = chunk_imgs, start_pos, record_taps = (drafter_ && has_taps()), cancel = effective_cancel_token(*req), slot_id, page_ids = pages, total_seq_tokens = split.next_pos, wants_logits = split.is_final}, drafter_) catch DeviceError → (fatal || check_device_fatal) throw : prefill_err = make_exception_ptr; catch (...) → (check_device_fatal) throw : prefill_err = current_exception.
- prefill_err → try runtime_.recover() catch; drain_stream try; fail_active(i, move(prefill_err)); return.
- t1 = now(); dt_s. dt_s > 0 && pre.processed_tokens > 0 → measured_prefill_tok_s_ = processed/dt_s; publish_live_prefill(now_ns, processed, dt_s).
- finish_prefill_slot(ar, split, pre, true).
### step_prefill_batch(leader_idx, decode_count)
- leader = active_[leader_idx].get(). Обратный обход active_: is_prefilling && is_request_cancelled → (== leader → leader = null); finish_active(i, cancelled, false). leader == null → первый is_prefilling; null → return.
- !leader->req->images.empty() → step_prefill(*leader); return.
- candidates = {leader}; others = is_prefilling && !images && != leader; stable_sort по (target − prefill_pos) возр.; candidates += others. candidates.size() < 2 → step_prefill(*candidates[0]); return.
- total_remaining_tokens = Σ max(0, target − prefill_pos). budget_tokens = min(plan::chunk_tokens(ChunkInput{start_pos = 0, prompt_tokens = total_remaining_tokens, prefill_chunk_tokens = effective_prefill_chunk_tokens(), active_decode_slots = decode_count, itl_target_ms, measured_prefill_tok_s, vision_grid, allow_sliced_vision}), batch_spec_.packed_prefill_cap_tokens).
- PackedItem{active_req, split, extra_pages, pages}. packed: budget > 0 → по candidates: remaining = target − prefill_pos; ≤ 0 → skip; split = plan_prefill_split(*req, min(remaining, budget)); split.chunk ≤ 0 → skip; need_pages = ceil_div(split.next_pos, page_tokens); cur_pages = slot_pages.size(); extra = max(0, need − cur); packed.push; budget −= split.chunk. packed.size() < 2 → step_prefill(*candidates[0]); return.
- reserve_reqs по extra_pages > 0. !empty → !ensure_pages_for_step → step_prefill(*candidates[0]); return.
- По packed: next_checkpoint_split_idx = split.next_split_idx; extra_pages > 0 → sync_slot_pages; prefill_pos > 0 && !ensure_sealkv_private_page(*req, split.next_pos) → step_prefill(*candidates[0]); return. pages = slot_pages(slot_id).
- record_taps = (drafter_ && has_taps()). reqs по packed: PrefillRequest{tokens = span(all_tokens + prefill_pos, split.chunk), images = {}, start_pos, record_taps, cancel = effective_cancel_token, slot_id, page_ids = pages, total_seq_tokens = split.next_pos, wants_logits = split.is_final}.
- t0 = now(). results. isolate_packed_failure(ep): try runtime_.recover() catch; drain_stream try; matched = индексы active_ по packed-узлам (sort greater); rem = size; по idx: fail_active(idx, take_recipient_exception(ep, rem--)).
- try results = runtime_.prefill_batch(reqs, drafter_) catch DeviceError → (fatal || check) throw : packed_err; catch (...) → (check) throw : packed_err. packed_err → isolate_packed_failure(move); return.
- t1; dt_s. SEPPIA_CHECK(results.size() == packed.size(), "result count mismatch"). total_processed = Σ processed_tokens. dt_s > 0 && > 0 → measured_prefill_tok_s_; publish_live_prefill.
- По i: finish_prefill_slot(*packed[i].active_req, packed[i].split, results[i], false).

### preempt_one_victim()
- discard_pending_batch_draft(). vid = plan::victim(kv_pool_.active_slot_snapshots()); < 0 → return. vidx = индекс active_ по slot_id == vid; не найден → return. preempted = kv_state_.preempt_slot(vid); !has_value → return.
- victim_ar = move(active_[vidx]); erase; active_request_count_ (release). spec_gate_.release_slot(vid). reset_slot_and_drafter(vid). defer_admit_after_preempt_ = true. victim_ar->req->is_resumed = true. Под mu_: waiting_.push_front(move(req)); sync_waiting_gauges_locked().

### finish_active(idx, reason, allow_seal)
- idx ≥ active_.size() → return. ar = move(active_[idx]); erase; active_request_count_; ++tick_progress_events_.
- slot_released = false; notify_success = false; fatal_park_ep; abort_ep.
- try: invalidate_pending_batch_draft_slot(ar->slot_id). allow_seal = allow_seal && req->cache_prompt. allow_seal → seal_and_sync(*ar); req->is_warm_only → ar->req->warm_stats.parked = park_active_to_tier(*ar, true).
- t_end = now(). stats.generated_tokens = committed_gen.size(). saw_first_token → decode_s = generated > 1 ? duration(t_end − decode_t0) : 0; иначе prefill_s = duration(t_end − submitted_at); ttft_s = prefill_s.
- reason == cancelled && cancel.is_stop_sequence() && !is_stopping_requested() → reason = stop. stats.finish = reason. notify_success = true.
- allow_seal && !is_warm_only && store_ && store_->kind() == disk → try park_active_to_tier(*ar, false) catch DeviceError → park_failed = true; (fatal || check) → fatal_park_ep = current_exception; иначе try perf note "disk_park_failed" catch. catch std::exception → то же. catch (...) → park_failed = true; (check) → fatal_park_ep.
- spec_gate_.release_slot(ar->slot_id). active_.empty() → has_batch_prev_step_end_ = false; idle_reclaim_blocked_ = false.
- kv_tokens = min(kv_synced_tokens, all_tokens.size()). keep_idle_warm = !park_failed && allow_seal && cache_parkable && cache_prompt && slot_id == 0 && active_.empty() && isolation != off && max_new_tokens > 0 && kv_tokens > 0.
- keep_idle_warm → WarmSlot warm: tenant_ns = effective_tenant_ns(isolation, tenant); prompt_tokens = prompt_ids.size(); saved_split = highest_saved_split; tokens = all_tokens[0, kv_tokens); image_digests; drafter_synced = (drafter_ && neural_synced_pos == seq_tokens). kv_state_.enter_idle_warm(move(warm)). Иначе kv_state_.release_slot(slot_id); reset_slot_and_drafter(slot_id). slot_released = true.
- catch (...) → abort_ep = current_exception.
- !slot_released && slot_id ≥ 0 → spec_gate_.release_slot; try kv_state_.release_slot catch; try reset_slot_and_drafter catch.
- active_.empty() → has_batch_prev_step_end_ = false; idle_reclaim_blocked_ = false.
- Под done_mu: !done → (!notify_success && abort_ep) → error = clone_exception(abort_ep); done = true. ar->req->done_cv.notify_all().
- abort_ep → rethrow_exception(abort_ep). fatal_park_ep → rethrow_exception(fatal_park_ep).

### fail_active(idx, ep)
- idx ≥ size → return. ar = move(active_[idx]); erase; active_request_count_; ++tick_progress_events_.
- slot_id ≥ 0 → invalidate_pending_batch_draft_slot; spec_gate_.release_slot; try kv_state_.release_slot catch; reset_slot_and_drafter.
- active_.empty() → has_batch_prev_step_end_ = false; idle_reclaim_blocked_ = false.
- Под done_mu: error = move(ep); done = true. notify_all.

### worker_tick()
- tick_id = ++tick_counter_. progress_before = tick_progress_events_. ProgressScope RAII: деструктор — has_work = !active_.empty() || waiting_requests() > 0; !has_work || tick_progress_events_ != before → zero_progress_streak_ = 0; иначе ++streak; streak == 3 → try perf note_engine "loop_zero_progress_spin" ("worker_tick observed consecutive zero-progress ticks") catch; max_zero_progress_streak_ CAS-update. ops_.on_tick_end → try on_tick_end(tick) catch.
- fault::should_fail(cuda_device_lost, 0, &code) → throw DeviceError(code ?: 719, kind == Fatal, "fault: cuda_device_lost"). Аналогично cuda_watchdog_timeout (702).
- handle_control_cmds(). (!defer_admit_after_preempt_ || active_.empty()) → try_admit_waiting(). defer_admit_after_preempt_ = false.
- decode_count = 0; prefill_count = 0; prefill_idx = active_.size(); min_prefill_rem = INT_MAX. По active_: !is_prefilling → ++decode_count; continue. ++prefill_count; rem = target − prefill_pos; prefill_idx == size → prefill_idx = i, min_prefill_rem = rem; else plan::should_yield(min_prefill_rem, rem, active_[prefill_idx]->yields_so_far) → ++yields_so_far; prefill_idx = i; min_prefill_rem = rem.
- prefill_count == 0 → clear_live_prefill(). decode_count == 0 → clear_live_decode(); burst_idle_ = true. decode_count == 0 || prefill_count == 0 → decode_credit_ms_ = 0.
- drain_prefill_burst = burst_idle_ && prefill_count > 0 && (decode_count == 0 || min_prefill_rem ≤ effective_prefill_chunk_tokens()).
- prefill_idx < size && (decode_count == 0 || drain_prefill_burst || decode_credit_ms_ ≤ 0) → t0 = now(); prefill_count ≥ 2 && batch_spec_.supports_packed_prefill() → step_prefill_batch(prefill_idx, decode_count) : step_prefill(*active_[prefill_idx]). decode_count > 0 → dt_ms = duration<milli>(now() − t0); decode_credit_ms_ = min(k_max_decode_credit_ms, decode_credit_ms_ + max(dt_ms, k_min_credit_eps_ms)·k_mixed_decode_to_prefill_ratio). return.
- burst_idle_ = false. decode_count > 0 → t0 = now(); kv_state_.quiesce_reclaim(); step_batched_decode(). prefill_count > 0 → dec_ms; decode_credit_ms_ = max(0, decode_credit_ms_ − max(dec_ms, k_min_credit_eps_ms)).

## src/engine/loop_decode.cpp (2274 строки)

Decode-путь Loop: solo-spec, batched decode (step_batched_decode), draft-пропозалы (suffix/neural/device/tree), коммит батч-результатов, grammar-интеграция. Неймспейс seppia::engine. Зависит от engine/loop.h, core/{checked,math,perf}.h, engine/grammar_async.h, models/common/spec/round.h.

### Анонимный неймспейс
- **is_stop_id(token_id, stop_ids)** — линейный поиск.
- **is_abort(reason)** — reason != none && reason != stop_sequence.
- **expected_accept_sum(probs, token_count)** — joint_prob = Π clamp(probs[i], 0, 1); expected = Σ joint_prob.
- **is_strong_suffix_cover(suffix_count, max_allowed_drafts, suffix_confs)** — count ≤ 0 || drafts ≤ 0 || confs null → false. count ≥ min(drafts, 3) && confs[0] ≥ 0.88 → true. strong_min = min(drafts, 4); count ≥ strong_min && confs[0] ≥ 0.85.
- **bitmask_allows_single_token(view, word_count, vocab_size)** — !has_mask || words null || count ≤ 0 || vocab ≤ 0 → false. rem_bits = vocab % 32; tail_mask = rem ? (1 << rem) − 1 : 0xFFFFFFFF. bits = Σ popcount(word) (последнее слово & tail_mask); bits > 1 → false. return bits == 1.

### BatchDraftProposals::assign_slot(decode_index, src_tokens, src_confs, token_count, from_neural, from_suffix) noexcept
- counts[idx] = token_count; has_neural[idx] = from_neural && count > 0; has_suffix[idx] = from_suffix && count > 0. count > 0 → copy_n tokens/confidences в tokens.data() + decode_index·stride_tokens.

### Loop::ensure_grammar_worker() → GrammarAsyncWorker&
- bounded_slots = clamp(batch_spec_.max_slots, 1, k_grammar_async_max_slots). grammar_worker_ == null || max_slots() < bounded → make_unique<GrammarAsyncWorker>(bounded). return *.

### Loop::discard_pending_batch_draft() noexcept
- pending_batch_draft_ = {}; grammar_worker_ → cancel_all().

### Loop::invalidate_pending_batch_draft_slot(slot_id) noexcept
- grammar_worker_ → cancel_slot(slot_id). slot_id < 0 → return. pending.handle.pending → по slot_ids[idx] == slot_id → −1. По suffix_slot_ids[idx] == slot_id → −1.

### Loop::release_idle_warm() noexcept
- grammar_worker_ → cancel_slot(0). !kv_state_.has_idle_warm() → return. clear_idle_warm_metadata(); spec_gate_.release_slot(0); try kv_state_.release_slot(0) catch; reset_slot_and_drafter(0).

### Loop::try_admit_idle_warm(req, full_tokens) → bool
- !has_idle_warm → false. !req->cache_prompt → store_ && isolation != off → park_idle_warm_to_tier(); release_idle_warm(); false.
- !active_.empty() || isolation == off → release_idle_warm(); false. !req->cache_parkable → store_ → park; release; false.
- warm_ref = kv_state_.idle_warm(); effective_tenant_ns = tier::effective_tenant_ns(isolation, req->tenant_ns); cached_tokens = warm_ref.tokens.size(). matches = (tenant == warm_ref.tenant_ns) && (full_tokens.size() > cached_tokens) && equal(warm.tokens, full_tokens.begin()). matches && (!warm.image_digests.empty() || !req->image_digests.empty()) → по req->image_digests: start_token ≥ cached_tokens → break; start_token + token_count > cached || prefix_image_count ≥ warm digests || !(warm[prefix++] == image) → matches = false, break. В конце prefix_image_count != warm.size() → matches = false.
- !matches → store_ → protected_id = 0; incoming_hit = store_->find_prefix(full_tokens, min_prefix_align, tenant, digests) → protected_id = hit->id; park_idle_warm_to_tier(protected_id, true). release_idle_warm(); false.
- page_tokens; slot0_pages = slot_pages(0).size(); headroom = compute_admit_headroom(*req). min_gen_tokens = remaining > 1 ? 1 : 0. pref_gen_tokens = remaining > 0 ? min(256, max(page_tokens, remaining)) : 0. min_total_pages = narrow(ceil_div(full.size() + min_gen, page_tokens)); pref_total_pages = narrow(ceil_div(full.size() + pref_gen + spec + seal_tail, page_tokens)). min_delta_pages = max(0, min_total − slot0); pref_delta_pages = max(0, pref_total − slot0).
- ks = stats(); avail_pages = free + evictable_unpinned. avail < pref_delta → max_possible_avail = avail + (reserved − mapped). max_possible < min_delta → store_ → park(0, true); release; max_possible + active_pinned_checkpoint_pages ≥ min_delta → false; иначе throw runtime_error "engine::Loop::try_admit_idle_warm: prompt exceeds KV pool capacity". Иначе min_needed_mapped = mapped + max(0, min_delta − avail); pref_needed_mapped = min(reserved, mapped + max(0, pref_delta − avail)); grow_step = mapped + min(reserved − mapped, max(1, grow_step_pages)); try_grow_kv_pages(min_needed, max(pref_needed, grow_step)); ks = stats(); post_avail = free + evictable; post_avail < min_delta → store_ → park(0, true); release; post_avail + active_pinned ≥ min_delta → false; иначе throw "...after growth refusal".
- warm = kv_state_.take_idle_warm(). start_pos_tokens = cached_tokens; saved_split = warm.saved_split; drafter_synced = warm.drafter_synced. slot_guard = make_admit_scope(0). grammar_worker_ → cancel_slot(0). kv_pool_.rebind_slot_request(0, req->id). mapped = stats().mapped_pages. !cancelled && pref_total_pages ≤ mapped → restore_expert_cache(mapped). sync_slot_pages(0). spec_gate_.bind_slot(0, req->id). slot_guard.spec_bound = true. drafter_ → drafter_synced ? retain_slot_prefix(0, start_pos, stream) : reset_slot(0, stream).
- penalty_history = plan::resume_penalties(prompt_ids, committed_gen, repeat_last_n). runtime_.set_slot_modifiers(0, sampling, penalty_history).
- active_req: req, slot_id = 0, all_tokens = move(full_tokens), target_prefill_tokens = size, prefill_pos = seq_tokens = kv_synced_tokens = start_pos_tokens, highest_saved_split = saved_split, neural_synced_pos = drafter_synced ? start_pos : −1, suffix_synced_pos = start_pos, is_prefilling = true.
- drafter_ && !drafter_synced && start_pos > 0 → drafter_->observe_slot(0, 0, span(all_tokens, start_pos), null, stream).
- active_.reserve(+1). !billing_frozen → stats.reused_tokens = start_pos; reuse = extend; billing_frozen = true. active_.push_back. slot_guard.commit(Prefilling). active_request_count_ (release). return true.
### Loop::step_solo_spec(active_req) → bool
- discard_pending_batch_draft(). active_req.solo_spec_tried = true. solo_gate = spec_gate_.lone(slot_id, req->id). page_tokens.
- budget_tokens = max_new_tokens − committed_gen.size(). !forced_owned.empty() → budget = min(budget, forced.size() − committed.size()). limit = max_ctx_tokens(). remaining_ctx = limit − seq_tokens. budget > remaining → hit_ctx_cap = true; budget = max(0, remaining). budget ≤ 0 → false.
- k_solo_page_chunk = 16. current_pages = slot_pages(slot_id).size(). last_sealed_pages = seq_tokens/page_tokens. is_sealed_kv = kv::is_sealed(kv_format).
- handoff_to_batch = false; callback_cancelled = false; hit_oom_ctx = false. spec_round_t0 = now(). SpecRoundHook hook: spec_policy = &solo_gate; clock = now; before_round(pos_tokens, max_verify_tokens) → is_stopping_requested() → false. pos < 0 || pos ≥ limit || max_verify < 1 → logic_error "invalid solo verification range". rows = min(max_verify, limit − pos). needed_pages = ceil_div(pos + rows, page_tokens). needed > current_pages → exact_extra = needed − current; chunk_extra = min(ceil_div(limit, page_tokens) − current, max(exact, 16)); reserve_req{slot_id, chunk_extra}; !ensure_pages_for_step → reserve_req.extra = exact; allocs.clear(); (chunk == exact || !ensure_pages) → hit_oom_ctx = true; false. current_pages += allocs.size(); sync_slot_pages. !supports_paged_solo_spec() && !is_identity_pages(slot_pages) → handoff_to_batch = true; false. is_sealed_kv && !ensure_sealkv_private_page(active_req, pos + rows) → hit_oom_ctx = true; false. return true.
- hook.after_round(new_pos_tokens, committed) → !committed.empty() → round_t1 = now(); dt_s; spec_round_t0 = round_t1; dt > 0 → publish_live_decode(now_ns, committed.size(), dt_s). seq_tokens = all_tokens.size(); kv_synced_tokens = max(0, seq − 1); used_ctx_tokens_ (relaxed). full_pages = max(0, seq − 1)/page_tokens; full_pages ≥ last_sealed + 16 → seal_and_sync; last_sealed = full_pages. ++tick_progress_events_. is_stopping_requested() → false. waiting_requests() > 0 → handoff_to_batch = true; false. return true.
- on_tokens_chunk(chunk) → !chunk.empty() && !saw_first_token → first_token_at = now(); stats.ttft_s = duration(first − submitted); prefill_s = ttft_s; decode_t0 = first; saw_first_token = true. committed_gen += chunk; all_tokens += chunk; seq_tokens = all_tokens.size(); rng_counter += chunk.size(). keep = !is_stopping_requested() && (on_tokens ? on_tokens(chunk) : true). !keep → callback_cancelled = true. return keep.
- spec_stats = runtime_.run_spec_decode(first_logits_dev, seq_tokens, budget_tokens, sampling, stop_ids, *drafter_, on_tokens_chunk, effective_cancel_token(*req), prompt_ids, &hook).
- stats.spec_rounds += spec_stats.rounds; spec_draft_tokens += draft_tokens; spec_accepted_tokens += accepted_tokens; generated_tokens = committed_gen.size(). kv_synced_tokens = max(0, seq − 1). neural_synced_pos = drafter_synced ? seq : −1.
- final_pages = slot_pages.size(); keep_pages = ceil_div(max(1, seq), page_tokens); keep < final → kv_state_.trim_tail_pages(slot_id, keep_pages); sync_slot_pages_trimmed(slot_id, final_pages).
- forced_exhausted = !forced_owned.empty() && committed.size() ≥ forced.size(). hit_stop_tail = !committed.empty() && is_stop_id(committed.back(), stop_ids). cancel = req->cancel.cancel_reason(). reason = spec_stats.finish. is_stopping_requested() || is_abort(cancel) → cancelled.hit_oom_ctx || seq ≥ max_ctx → ctx_limit.hit_stop_tail → stop. forced_exhausted || generated ≥ max_new_tokens → length. callback_cancelled || cancel != none → cancelled. handoff_to_batch && reason ∉ {stop, ctx_limit} → penalty_history; set_slot_modifiers; seal_and_sync; return true.
- hit_ctx_cap && reason == length → ctx_limit. finish_active(0, reason, reason != cancelled). return true.

### Loop::commit_tokens_state_only(active_req, tokens, logprobs, out_tokens, out_logprobs, out_reason) → bool
- out_tokens/out_logprobs.clear(); tokens.empty() → true. out_tokens.reserve. keep_going = true; out_reason = length.
- По i: is_request_cancelled → out_reason = cancelled; keep_going = false; break. token_id = tokens[i]. constraint != null → was_active = is_active(); mark = checkpoint(); try_accept(token_id) → commit(); activated_mid_round = !was_active && is_active(). Иначе rollback_to(mark); i == 0 → throw runtime_error("constrained_decode: rejected sampled token"); break.
- out_tokens.push_back; i < logprobs.size() → out_logprobs.push_back. committed_gen.push_back; all_tokens.push_back; ++seq_tokens.
- is_stop_id → out_reason = stop; keep_going = false; break. committed.size() ≥ max_new_tokens || (!forced.empty() && committed.size() ≥ forced.size()) → out_reason = hit_ctx_cap ? ctx_limit : length; break. seq_tokens ≥ max_ctx_tokens() → ctx_limit; break. activated_mid_round && i + 1 < tokens.size() → break.
- !out_tokens.empty() → ++tick_progress_events_; !saw_first_token → ttft_s/prefill_s/decode_t0/saw_first_token.
- return keep_going.

### Loop::commit_tokens(active_req, tokens, logprobs, out_reason) → bool
- tokens.empty() → true. valid_tokens/valid_logprobs. keep_going = commit_tokens_state_only(...). !valid_tokens.empty() → !valid_logprobs.empty() && on_token_logprobs → callback(valid_logprobs). stopped = on_tokens && !on_tokens(valid_tokens). (stopped && keep_going) || is_abort(cancel_reason) → out_reason = cancelled; keep_going = false.
- keep_going → bitmask_words/stride = kernels::head::bitmask_*(vocab_size). constraint && is_active && words > 0 → ensure_grammar_worker().prefetch(slot_id, req->id, seq_tokens, constraint, words, stride). Иначе grammar_worker_ → cancel_slot(slot_id). return keep_going.

### Loop::try_inject_forced_close(active_req, out_reason, out_keep_going) → bool
- out_keep_going = true. constraint null || wants_logprobs || !forced_owned.empty() || seq_tokens ≤ 0 → false. forced_view = constraint->pending_forced_tokens(); empty → false.
- invalidate_pending_batch_draft_slot(slot_id). old_seq = seq_tokens. forced_tokens = vector(forced_view). out_keep_going = commit_tokens(active_req, forced_tokens, {}, out_reason). !out_keep_going → true.
- invalidate_pending_batch_draft_slot(slot_id). sampling.has_penalties() → pen_hist = resume_penalties; set_slot_modifiers.
- prefill_pos = old_seq − 1; target_prefill_tokens = seq_tokens; seq_tokens = old_seq − 1; kv_synced_tokens = old_seq − 1; is_prefilling = true; first_logits_dev = null. return true.

### Loop::make_propose_slot(active_req, max_draft_tokens) noexcept → ProposeSlot
- {slot_id, anchor_token_id = all_tokens.empty() ? 0 : back(), token_pos = seq_tokens − 1, max_draft_tokens, temperature, top_k = value_or(0), top_p, min_p, softcap = 0, rng_seed = resolved_seed, rng_counter, has_gumbel_coupling = temperature > 0}.

### Loop::max_slot_draft_tokens(active_req, active_decode_count, max_verify_rows, drafter_max_tokens) noexcept → int
- max_verify_rows ≤ active_decode_count || wants_logprobs || !forced_owned.empty() → 0.
- remaining_gen = max_new_tokens − committed.size(). constraint → rem_force = remaining_before_forced_close(); ≥ 0 → remaining = min(remaining, rem_force).
- remaining_ctx = max_ctx − seq_tokens. cap_tokens = min({drafter_max_tokens, remaining − 1, remaining_ctx − 1, max_verify_rows − active_decode_count}). return max(0, cap).

### Loop::batch_tree_nodes_for_slots(active_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens, max_allowed_drafts, suffix_strong) noexcept → int
- !use_multi_slot_spec || !supports_batch_trees || !drafter_ || !supports_tree_mode() || batch_draft_policy_.is_batch_spec_paused() → 0.
- n = active_indices.size(). max_nodes = draft::batch_tree_nodes(n, eff_verify_cap, drafter_max_tokens, has_offloaded_experts). max_nodes < 4 || n·max_nodes > eff_verify_cap → 0.
- min_slot_cap = max_nodes − 1. По i: suffix_strong[ui] → 0. ar = active_[active_indices[ui]]. slot_id вне [0, max_neural_slots) || neural_synced_pos != seq_tokens → 0. slot_gate = spec_gate_.slot_policy(slot_id); !should_speculate() || has_confidence_early_stop() → 0. wants_logprobs || !forced.empty() || has_penalties() || !logit_bias.empty() → 0. constraint && (is_active || !pending_forced.empty() || may_activate_within(max_nodes − 1)) → 0. cap_tokens = max_allowed_drafts ? max_allowed_drafts[ui] : max_slot_draft_tokens(ar, n, eff_verify_cap, drafter_max_tokens). cap < 3 → 0. min_slot_cap = min(min_slot_cap, cap).
- eff_max_nodes = min(max_nodes, min_slot_cap + 1). nodes = batch_draft_policy_.choose_batch_tree_nodes(n, eff_max_nodes, false). nodes < 4 || n·nodes > eff_verify_cap → 0. return nodes.
### Loop::reap_pending_batch_draft(decode_indices, neural_eligible, max_allowed_drafts, allow_spec, proposals) → int
- !pending.handle.pending && suffix_slot_count ≤ 0 → 0. pending = move(pending_batch_draft_); pending_batch_draft_ = {}. drafter_ null || slot_stride_tokens ≤ 0 → 0.
- matched_slots = 0; active_decode_count = decode_indices.size().
- pending.handle.pending && slot_count > 0 → handle.has_slot_trees → drafter_->consume_pending_device_draft(handle, stream). Иначе pending_tokens/confidences (slot_count·stride), pending_counts; drafter_->propose_slots_end(handle, tokens, confs, counts, stride, stream). allow_spec → по pending_index: slot_id = pending.slot_ids[pidx]; < 0 → skip. По decode_index: !neural_eligible → skip; active_req; anchor_token = all_tokens.back() ?: 0; slot_id != active.slot_id || anchor != pending.anchor_tokens[pidx] || seq_tokens != pending.seq_tokens[pidx] → skip. draft_count = clamp(pending_counts[pidx], 0, min({max_allowed_drafts[didx], slot_stride_tokens, proposals.stride_tokens})). proposals.assign_slot(decode_index, tokens + src_offset, confs + src_offset, draft_count, true, false). ++matched_slots; break.
- allow_spec && suffix_slot_count > 0 → по sidx: slot_id < 0 → skip. По decode_index: slot/anchor/seq не совпали → skip. draft_count = clamp(suffix_counts[sidx], 0, min({max_allowed_drafts, stride, proposals.stride})); src_offset = sidx·stride; suffix_conf_ptr. draft_count ≤ 0 → break. proposals.has_neural[didx] → adopt_suffix = expected_accept_sum(suffix_conf, draft_count) > expected_accept_sum(proposals.conf + decode_index·stride, counts[didx]) + 0.5; adopt → assign_slot(..., false, true). Иначе (suffix_strong[sidx] || !neural_eligible[didx]) → assign_slot(..., false, true). break.
- return matched_slots.

### Loop::collect_batch_proposals(decode_indices, neural_eligible, suffix_eligible, max_allowed_drafts, fetch_neural, fetch_suffix, verify_row_cap, proposals)
- stride_tokens = proposals.stride_tokens. suffix_strong_cover[k_max_active_slots]; suffix_tokens/confs/counts/decode_indices.
- fetch_suffix → по decode_index: !suffix_eligible || has_suffix → skip. suffix_slots.push(make_propose_slot(*active_, max_allowed_drafts[didx])); suffix_decode_indices.push. !empty → suffix_tokens/confs (size·stride, 0), suffix_counts(0). drafter_->propose_slots(Source::suffix, slots, tokens, confs, counts, stride, stream). По i: suffix_draft_count = clamp(counts[i], 0, slots[i].max_draft_tokens). constraint → suffix_draft_count = models::clip_constrained_draft(constraint, span(tokens + src, count)). counts[i] = clipped. ≤ 0 → skip. is_strong_suffix_cover(count, max_allowed, conf) → suffix_strong_cover[didx] = true. has_neural[didx] → adopt_suffix = expected_accept_sum(suffix) > expected_accept_sum(neural) + 0.5; adopt → assign_slot(..., false, true). Иначе (strong_cover || !fetch_neural || !neural_eligible) → assign_slot(..., false, true).
- fetch_neural → по decode_index: !neural_eligible || has_neural || has_suffix || suffix_strong_cover → skip. neural_slots.push(make_propose_slot(...)); neural_decode_indices.push. !empty → neural_tokens/confs/counts. neural_row_cap = (active_decode_count ≥ 5) ? min(verify_row_cap, 32) : verify_row_cap. handle = drafter_->propose_slots_begin(Source::neural, slots, neural_row_cap, stream). handle.pending → propose_slots_end(handle, ...) : propose_slots(Source::neural, ...). По i: draft_count = clamp(counts[i], 0, slots[i].max_draft_tokens); constraint → clip_constrained_draft. proposals.assign_slot(decode_index, tokens, confs, draft_count, true, false). slack = min(max_allowed_drafts[didx], stride) − draft_count. draft_count > 0 && slack ≥ 2 && suffix_eligible && temperature ≤ 0 → extra_toks/extra_confs[4]; max_ext = min(slack, 4); ext_count = drafter_->extend_slot_suffix(slot_id, span(proposals.tokens + dst_offset, draft_count), span(extra_toks, max_ext), span(extra_confs, max_ext)). ext_count > 0 && constraint → combined[k_suffix_max_tokens]; draft_count ≥ cap → ext_count = 0; иначе ext_count = min(ext_count, cap − draft_count); total = draft + ext; copy proposals + extra в combined; clipped = clip_constrained_draft(constraint, combined[0..total)); ext_count = max(0, clipped − draft_count). ext_count > 0 → copy extra в proposals.tokens/confs + draft_count; counts[didx] = draft + ext.
- !suffix_decode_indices.empty() → по i: suffix_draft_count ≤ 0 || has_suffix → skip. adopt_suffix = !has_neural || (expected_accept_sum(suffix) > expected_accept_sum(neural) + 0.5). adopt → assign_slot(decode_index, suffix_tokens + src, suffix_conf, count, false, true).

### Loop::commit_batch_results(decode_indices, slot_inputs, batch_result, used_spec, batch_tree_nodes, record_taps, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens, step_round_ms)
- PendingSlotEmit — {active_index, slot_id, tokens, logprobs, reason = length, keep_going = true, grammar_rejected = false, inject_forced_close = false, error}.
- page_tokens; bitmask_words/stride; active_decode_count. emits(size). observed_slots; surviving_active_indices. tree_accept_sum = 0; tree_accept_slots = 0; total_committed_tokens = 0.
- sampled_tokens_override; slot_accepted_snapshot; slot_errors_snapshot; slot_tree_commits_snapshot; logprobs_snapshot; views из batch_result. snapshot_batch_views() — !override.empty() → return; иначе copy views в snapshots и обратно.
- bonus_bitmask_words.
- По decode_index: active_index; active_req; emit. slot_error = slot_errors_view[didx] ?: none. invalid_logits → keep_going = false; error = runtime_error("invalid_logits"); reason = stop; continue. row_offset = slot_inputs[didx].offset_rows. raw_accepted = slot_accepted_view[didx] ?: 1; accepted_tokens = clamp(raw, 0, 1 + draft_tokens). start_pos_tokens = seq_tokens. token_slice = accepted > 0 && row_offset + accepted ≤ sampled.size() ? subspan(row_offset, accepted) : {}. logprob_slice = wants_logprobs && didx < logprobs.size() ? subspan(didx, 1) : {}.
- try emit.keep_going = commit_tokens_state_only(active_req, token_slice, logprob_slice, emit.tokens, emit.logprobs, emit.reason) catch → keep_going = false; error; reason = stop; continue.
- committed_tokens = seq_tokens − start_pos. keep_going && committed > 0 && committed + 1 == token_slice.size() && logits_dev != null && stride > 0 && constraint && is_active && words > 0 → snapshot_batch_views(); bonus_bitmask_words.assign(stride, 0xFFFFFFFF); masked = constraint->fill_bitmask(bonus.data(), words); bonus_sampling = build_slot_sampling(active_req, false); rng_counter += committed; has_bitmask = masked; has_modifiers = false. resampled = runtime_.sample_logits_row(slot_id, logits_dev, stride_elems, row_offset + committed, bonus_sampling, masked ? bonus.data() : null, masked ? stride : 0). resampled.error == none && token_id ≥ 0 → bonus_arr{token_id}; try commit_tokens_state_only(bonus) → !bonus_out.empty() → emit.tokens.push_back(bonus_out[0]); committed = seq − start; sampled_tokens_override[row_offset + committed − 1] = bonus_out[0]; has_penalties → pen_hist; set_slot_modifiers. catch → keep_going = false; error; reason = stop; continue.
- emit.grammar_rejected = keep_going && (committed < token_slice.size()). slot_gate = (count == 1) ? lone(slot_id, req->id) : slot(slot_id, req->id). used_spec && draft_tokens > 0 → ++spec_rounds; spec_draft_tokens += draft_tokens; effective_accepted = grammar_rejected ? committed : accepted; accepted_drafts = max(0, effective − 1); spec_accepted_tokens += accepted_drafts. batch_tree_nodes ≥ k_min_batch_tree_nodes → tree_accept_sum += accepted_drafts; ++tree_accept_slots. proposed = draft_tokens; tested = min(proposed, accepted + 1). k_slot_accept_decay = 0.85. slot_accept_ok = 0.85·ok + accepted_drafts; slot_accept_trials = 0.85·trials + tested. slot_gate.observe_spec_round(proposed, accepted_drafts, step_round_ms). Иначе drafter_ && !grammar_rejected && committed > 0 → slot_gate.observe_plain_round(committed, step_round_ms).
- total_committed_tokens += committed. rng_counter += committed. kv_synced_tokens = (!grammar_rejected && committed == accepted) ? max(0, seq − 1) : −1.
- after_pages = slot_pages.size(); keep_pages = ceil_div(max(1, seq), page_tokens); keep < after → trim_tail_pages(slot_id, keep); sync_slot_pages_trimmed(slot_id, after).
- grammar_rejected → neural_synced_pos = −1; continue.
- drafter_ && committed > 0 && (keep_going || committed == accepted) → ObserveSlot obs{slot_id, start_pos, row_offset, committed}; slot_tree_commits_view[didx].count > 0 → obs.has_tree_path = true; tree_path[j] = path[j] (k_max_tree_nodes). observed_slots.push_back(obs). suffix_synced_pos = seq. record_taps → neural_synced_pos = seq.
- keep_going → seal_and_sync(active_req). has_forced_close = !wants_logprobs && forced.empty() && constraint && !pending_forced.empty(). has_forced_close → emit.inject_forced_close = true; иначе surviving_active_indices.push_back(active_index).
- batch_tree_nodes ≥ k_min && tree_accept_slots > 0 → batch_draft_policy_.observe_batch_tree_accept(nodes, tree_accept_sum/tree_accept_slots).
- total_committed > 0 && step_round_ms > 0 → publish_live_decode(now_ns, total, step_round_ms/1000).
- has_offloaded_experts → miss_ema = spill_stats().miss_frac_ema; batch_draft_policy_.observe_spill_miss_rate(miss_ema); spec_gate_.observe_spill_miss_rate(miss_ema).
- active_decode_count ≥ 2 && step_round_ms > 0 → used_spec ? observe_batch_spec_round(count, total, ms) : observe_batch_plain_round(count, ms).
- drafter_ && !observed_slots.empty() → drafter_->observe_slots(observed_slots, sampled_tokens_view, batch_result.verified_taps_bf16_dev, tap_row_stride_elems, stream).
- launch_next_batch_draft(surviving_active_indices, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens).
- bitmask_words > 0 → по surviving: constraint && is_active → ensure_grammar_worker().prefetch(slot_id, req->id, seq_tokens, constraint, words, stride).
- removals (tuple<active_index, exception_ptr, FinishReason>); resync_targets. По emits: !error && !tokens.empty() → try { !logprobs.empty() && on_token_logprobs → callback; stopped = on_tokens && !on_tokens(emit.tokens); (stopped && keep_going) || is_abort → reason = cancelled; keep_going = false } catch → error; reason = stop; keep_going = false.
- !keep_going → invalidate_pending_batch_draft_slot(slot_id); removals.push. Иначе inject_forced_close → try try_inject_forced_close(active_req, forced_reason, forced_keep) && !forced_keep → invalidate; removals.push(index, null, forced_reason). catch → invalidate; removals.push(index, current_exception, stop). Иначе grammar_rejected → resync_targets.push(&active_req).
- sort removals по active_index убыв.; по removals: active_index ≥ size → skip; err → fail_active(index, err) : finish_active(index, reason, reason != cancelled).
- По resync_targets: old_slot_id; slot_id = −1; invalidate_pending_batch_draft_slot(old); spec_gate_.release_slot(old); kv_state_.release_slot(old); reset_slot_and_drafter(old). req = target->req. match = req->cache_prompt ? kv_pool_.match_prefix(all_tokens, image_digests, tenant_ns) : {}. use_l1_match = cache_prompt && (!page_ids.empty() || !checkpoint_tail_pages.empty()) && reused > 0 && reused < all_tokens.size(). admit_match = use_l1_match ? match : {}. new_slot_id = kv_pool_.admit_slot(req->id, admit_match, 1, tenant_ns, old_slot_id). new < 0 → req->is_resumed = true; под mu_: waiting_.push_front(req); sync_waiting_gauges_locked; найти target в active_ → erase; счётчик; continue.
- slot_guard = make_admit_scope(new_slot_id). new != old → invalidate_pending_batch_draft_slot(new). start_pos = use_l1_match ? match.reused : 0. use_l1_match && checkpoint_slot ≥ 0 → runtime_.copy_slot(SlotRef{new, active}, SlotRef{ckpt, checkpoint}); !tail_pages.empty() → copy_kv_pages(slot_pids.data() + page_ids.size() (span tail.size()), tail_pages). Иначе start_pos == 0 → runtime_.reset_slot(new). sync_slot_pages(new). spec_gate_.bind_slot(new, req->id). slot_guard.spec_bound = true. drafter_ → reset_slot(new, stream); start_pos > 0 → observe_slot(new, 0, span(all_tokens, start_pos), null, stream). pen_hist; set_slot_modifiers(new, sampling, pen_hist).
- target->slot_id = new. slot_guard.commit(Prefilling). target->target_prefill_tokens = all_tokens.size(); prefill_pos = seq_tokens = kv_synced_tokens = start_pos; neural_synced_pos = −1; suffix_synced_pos = start_pos; is_prefilling = true; first_logits_dev = null.
### Loop::launch_next_batch_draft(surviving_active_indices, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens)
- !use_multi_slot_spec || !drafter_ || drafter_max_tokens ≤ 0 || max_neural_slots ≤ 0 || surviving пуст → return.
- surviving_decode_count = size. eff_verify_cap = draft::effective_verify_row_cap(count, max_verify_rows, has_offloaded_experts). eff_verify_cap ≤ count → return.
- suffix_strong_cover[k_max_active_slots]; next_pending{}; next_pending.slot_stride_tokens = stride_tokens.
- max_suffix_slots > 0 → suffix_max_tokens = max(drafter_max_tokens, stride_tokens). По pos: active_req; slot_id вне [0, max_suffix_slots) → skip. slot_gate = spec_gate_.slot_policy(slot_id); !should_speculate() → skip. raw_cap = max_slot_draft_tokens(active_req, count, eff_verify_cap, suffix_max_tokens); cap = slot_gate.choose_draft_depth(raw_cap); cap ≤ 0 → skip. suffix_slots.push(make_propose_slot(active_req, cap)); suffix_positions.push(pos).
- !suffix_slots.empty() → next_pending.suffix_tokens/confs (size·stride, 0); suffix_counts(size, 0). drafter_->propose_slots(Source::suffix, slots, tokens, confs, counts, stride, stream). По i: count = clamp(counts[i], 0, slots[i].max_draft_tokens); constraint → count = clip_constrained_draft(constraint, span(tokens + src, count)). strong = is_strong_suffix_cover(count, slots[i].max_draft_tokens, conf_ptr). strong → suffix_strong_cover[suffix_positions[i]] = true. next_pending.suffix_slot_ids[i] = slot_id; suffix_anchor_tokens[i] = all_tokens.back() ?: 0; suffix_seq_tokens[i] = seq_tokens; suffix_counts[i] = count; suffix_strong[i] = strong. next_pending.suffix_slot_count = size.
- tree_nodes = batch_tree_nodes_for_slots(surviving, max_neural_slots, eff_verify_cap, drafter_max_tokens, null, suffix_strong_cover.data()).
- По pos: suffix_strong_cover[pos] → skip. active_req; slot_id вне [0, max_neural_slots) || neural_synced_pos != seq_tokens → skip. slot_gate; !should_speculate() → skip. raw_cap = tree_nodes ≥ 4 ? (tree_nodes − 1) : max_slot_draft_tokens(...). cap = tree_nodes ≥ 4 ? raw : slot_gate.choose_draft_depth(raw). cap ≤ 0 → skip. ps = make_propose_slot(active_req, cap); tree_nodes ≥ 4 → ps.want_tree = true. next_slots.push(ps). pending_index = next_pending.slot_count++; slot_ids[pending_index] = slot_id; anchor_tokens = back() ?: 0; seq_tokens = seq_tokens.
- !next_slots.empty() → neural_row_cap = (tree_nodes ≥ 4 || count ≥ 5) ? min(eff_verify_cap, 32) : eff_verify_cap. next_pending.handle = drafter_->propose_slots_begin(Source::neural, next_slots, neural_row_cap, stream).
- handle.pending || suffix_slot_count > 0 → pending_batch_draft_ = move(next_pending).

### Loop::step_batched_decode()
- runtime_.sync_pending_draft_prompt(). Обратный обход active_: !is_prefilling && is_request_cancelled → finish_active(i, cancelled, false).
- decode_indices = индексы !is_prefilling. Пусто → discard_pending_batch_draft(); has_batch_prev_step_end_ = false; return.
- any_forced_injected = false; forced_removals. По decode_indices: try try_inject_forced_close(active_req, reason, keep_going) → injected → any_forced_injected = true; !keep_going → invalidate_pending_batch_draft_slot(slot_id); forced_removals.push(index, null, reason). catch → any_forced_injected = true; invalidate; forced_removals.push(index, current_exception, stop).
- !forced_removals.empty() → sort по индексу убыв.; по removals: err → fail_active : finish_active(index, reason, reason != cancelled).
- any_forced_injected → decode_indices пересобрать; пусто → discard_pending_batch_draft(); return.
- !batch_draft_policy_.is_configured() → configure(has_offloaded_experts).
- active_decode_count = size. bucket_slots = models::pick_slot_bucket(count, batch_spec_.max_slots). page_tokens. slot_caps = drafter_ ? slot_caps() : {}. drafter_max_tokens = drafter_ ? max_tokens() : 0. max_verify_rows = floor_verify_bucket_rows(min(max_spec_verify_rows, k_max_spec_verify_rows)). eff_verify_cap = effective_verify_row_cap(count, max_verify_rows, has_offloaded). max_neural_slots = min(batch_spec_.max_neural_spec_slots, slot_caps.max_neural_slots). max_suffix_slots = min(batch_spec_.max_suffix_spec_slots, slot_caps.max_suffix_slots).
- allow_spec = use_multi_slot_spec && drafter_ && drafter_max_tokens > 0 && eff_verify_cap > count && !(count ≥ 2 && is_batch_spec_paused()).
- k_batch_suffix_burst_tokens = 12. suffix_max_tokens = (max_suffix_slots > 0 && eff_verify_cap > count) ? max(drafter_max_tokens, min(12, eff_verify_cap − count)) : drafter_max_tokens.
- max_allowed_drafts/neural_eligible/suffix_eligible[k_max_active_slots]; any_neural_eligible/any_suffix_eligible/wants_reanchor = false.
- По decode_index: slot_gate = (count == 1) ? lone : slot. cap_limit = slot_id ∈ [0, max_suffix_slots) ? suffix_max_tokens : drafter_max_tokens. slot_allow_spec = allow_spec && slot_gate.should_speculate(). raw_cap = slot_allow_spec ? max_slot_draft_tokens(active_req, count, max_verify_rows, cap_limit) : 0. cap = raw > 0 ? slot_gate.choose_draft_depth(raw) : 0. max_allowed_drafts[didx] = cap. slot_id ∈ [0, max_neural_slots) → cap > 0 → neural_synced_pos == seq_tokens ? neural_eligible = true, any_neural = true : wants_reanchor = true. Иначе (cap == 0) allow_spec && slot_gate.is_probing_plain() && synced → wants_reanchor = true. cap > 0 && slot_id ∈ [0, max_suffix_slots) → suffix_eligible = true, any_suffix = true.
- stride_tokens = max(1, suffix_max_tokens). proposals.stride_tokens = stride. allow_spec → tokens/confidences (count·stride, 0/0.0f).
- bitmask_words/stride. acquired_bitmasks[k_max_active_slots]; acquire_errors. По decode_index: constraint null → skip. constraint->is_active() && words > 0 → try acquired_bitmasks[didx] = ensure_grammar_worker().acquire(slot_id, req->id, seq_tokens, constraint, words, stride) catch → acquire_errors.push(index, slot_id, current_exception). Иначе grammar_worker_ → cancel_slot(slot_id).
- !acquire_errors.empty() → sort убыв. по active_index; по error: invalidate_pending_batch_draft_slot(slot_id); active_index < size → fail_active(index, err). return.
- any_neural_eligible = any_suffix_eligible = false. По decode_index: bitmask_allows_single_token(acquired[didx], words, vocab_size) → max_allowed_drafts = 0; neural_eligible = false; suffix_eligible = false. Пересчёт any_*.
- DeviceDraftSource dev_drafts{}; dev_drafts.slot_src_idx.fill(−1). used_device_draft = false; used_batch_tree = false; batch_tree_nodes = 0.
- **Device tree path**: allow_spec && supports_batch_trees && drafter_ && pending.handle.pending && handle.has_slot_trees && slot_trees_dev != null && tree_nodes ≥ 4 && slot_count > 0 → pending_tree_nodes = handle.tree_nodes. matched_batch_idx.fill(−1). can_tree_reap = (count ≥ 2 && count ≤ k_max_batch_tree_slots && count·pending_tree_nodes ≤ eff_verify_cap). По decode_index: !neural_eligible || max_allowed_drafts < pending_tree_nodes − 1 || wants_logprobs || !forced.empty() || has_penalties || !logit_bias.empty() → can_tree_reap = false, break. constraint && (is_active || !pending_forced.empty() || may_activate_within(pending_tree_nodes − 1)) → false, break. anchor = back() ?: 0. По suffix: slot/anchor/seq совпал && suffix_strong && count > 0 → false, break. found_pidx = pending.slot_ids[pi] == slot && anchors == && seq == → pi; < 0 || ≥ k_max_handle_slots → false. bidx = handle.request_to_batch_idx[found_pidx]; < 0 → false. matched_batch_idx[didx] = bidx.
- can_tree_reap → pending = move(pending_batch_draft_); pending_batch_draft_ = {}. drafter_->consume_pending_device_draft(pending.handle, stream). dev_drafts.slot_trees_dev = (const kernels::TreeSpec*)pending.handle.slot_trees_dev; use_trees = true. По decode_index: dev_drafts.slot_src_idx[didx] = matched_batch_idx[didx]. used_device_draft = true; used_batch_tree = true; batch_tree_nodes = pending_tree_nodes.
- **Device flat path**: !used_device_draft && allow_spec && supports_device_drafts && drafter_ && handle.pending && !has_slot_trees && draft_tokens_dev != null && max_draft_tokens > 0 && slot_count > 0 && slot_stride_tokens > 0 → matched_batch_idx/matched_suffix_idx.fill(−1). can_device_reap = true; device_neural_count = 0. По decode_index: slot_gate = slot_policy(slot_id); neural_eligible && has_confidence_early_stop() → false, break. constraint && (is_active || !pending_forced.empty() || may_activate_within(max_draft_tokens)) → false, break. anchor. sfx_idx = поиск suffix-совпадения (slot/anchor/seq). sfx_idx ≥ 0 → suffix_strong && count > 0 → matched_suffix_idx[didx] = sfx_idx; continue. Иначе count > 0 && neural_eligible → expected_accept_sum(suffix_confs + sfx_off, count) ≥ 2.0 → false, break. !neural_eligible → continue. found_pidx; < 0 || ≥ k_max_handle_slots → false. bidx; < 0 → false. matched_batch_idx[didx] = bidx; ++device_neural_count.
- can_device_reap && device_neural_count > 0 → pending = move(...); pending_batch_draft_ = {}. consume_pending_device_draft. dev_drafts.tokens_dev = handle.draft_tokens_dev; stride_tokens = handle.draft_stride_tokens. zero_toks[16]{}; slot_confs[16]. По decode_index: matched_suffix_idx ≥ 0 → draft_count = clamp(suffix_counts[su], 0, min({max_allowed_drafts, pending.slot_stride_tokens, proposals.stride_tokens})); proposals.assign_slot(decode_index, suffix_tokens + src, suffix_confs + src, draft_count, false, true). Иначе matched_batch_idx ≥ 0 → handle_slot_drafts = (has_slot_draft_counts && bidx < k_max_handle_slots) ? handle.draft_counts[bidx] : handle.max_draft_tokens; draft_count = clamp(min(handle_slot_drafts, drafter_max_tokens), 0, min({max_allowed_drafts, proposals.stride_tokens, 16})); slot_confs.fill(active_req.slot_accept_rate()); proposals.assign_slot(decode_index, zero_toks, slot_confs, draft_count, true, false); dev_drafts.slot_src_idx[didx] = matched_batch_idx[didx]. used_device_draft = true.
- !used_device_draft → matched_pending = reap_pending_batch_draft(decode_indices, neural_eligible, max_allowed_drafts, allow_spec, proposals). allow_spec → fresh_tree_nodes = batch_tree_nodes_for_slots(decode_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens, max_allowed_drafts.data(), null). try_fresh_tree = fresh_tree_nodes ≥ 4; по decode_index: has_suffix || has_neural → false. try_fresh_tree → tree_slots по decode_index: ps = make_propose_slot(active_req, fresh_tree_nodes − 1); ps.want_tree = true. th = drafter_->propose_slots_begin(Source::neural, tree_slots, min(eff_verify_cap, 32), stream). th.pending && has_slot_trees && slot_trees_dev && tree_nodes ≥ 4 → all_mapped = по decode_index: didx ≥ k_max_handle_slots || th.request_to_batch_idx[didx] < 0 → false. consume_pending_device_draft(th). all_mapped → dev_drafts.slot_trees_dev = ...; use_trees = true; slot_src_idx[didx] = request_to_batch_idx[didx]; used_device_draft = true; used_batch_tree = true; batch_tree_nodes = th.tree_nodes. Иначе th.pending → consume_pending_device_draft(th).
- !used_batch_tree → по decode_index: counts[didx] ≤ 0 → skip; constraint null → skip; clipped = clip_constrained_draft(constraint, span(proposals.tokens + slot_offset, counts[didx])); counts[didx] = clipped; clipped == 0 → has_neural = has_suffix = false. collect_batch_proposals(decode_indices, neural_eligible, suffix_eligible, max_allowed_drafts, any_neural_eligible, any_suffix_eligible, eff_verify_cap, proposals).
- BatchWindowPlan window_plan{}; chosen_draft_counts[k_max]; draft_tokens_flat.
- used_batch_tree → window_plan.use_spec = true; total_rows = count·batch_tree_nodes; verify_bucket_rows = pick_verify_bucket_rows(max(total_rows, bucket_slots)). По decode_index: chosen_draft_counts[didx] = batch_tree_nodes − 1; window_plan.chosen_drafts[didx] = то же.
- Иначе: count ≥ 2 && allow_spec → !supports_batch_trees → perf::state().record_batch_tree(false, "unsupported", false); drafter_ null || !supports_tree_mode() → ("no_tree_drafter"); count > k_max_batch_tree_slots → ("slot_cap"). any_warming_candidate = false; candidates[k_max]. По decode_index: slot_gate; draft_count = proposals.counts[didx]; slot_conf_ptr = (allow_spec && draft > 0 && !confidences.empty() && offset + draft ≤ size) ? conf + offset : null. slot_conf_ptr && has_confidence_early_stop() → draft_count = slot_gate.trim_draft_by_confidence(span(conf, draft), max_allowed_drafts[didx]); proposals.counts[didx] = draft_count; draft == 0 → has_neural = has_suffix = false. allow_spec && draft > 0 && (is_warming() || is_confirming()) → any_warming_candidate = true. candidates[didx] = SlotDraftCandidate{slot_id, max_allowed_drafts, proposed_count = draft_count, has_neural, has_suffix, step_probs = draft > 0 ? conf : null}.
- cand_span = span(candidates, count). window_plan = allow_spec ? draft::plan_batch_window(cand_span, max_verify_rows, has_offloaded, 0.15f, max_slots, &batch_draft_policy_) : BatchWindowPlan{total_rows = count}. allow_spec && !use_spec && any_warming_candidate → plan_batch_window(..., nullptr).
- window_plan.use_spec → draft_tokens_flat.reserve(max(0, total_rows − count)). По decode_index: draft_count = clamp(chosen_drafts[didx], 0, proposals.counts[didx]); chosen_draft_counts[didx] = draft_count; draft > 0 → slot_tokens = proposals.tokens + didx·stride; draft_tokens_flat.insert(slot_tokens, slot_tokens + draft).
- По decode_index: start_pos = max(0, seq − 1); !ensure_sealkv_private_page(active_req, start_pos + 1 + chosen_draft_counts[didx]) → active_.size() == 1 → finish_active(0, ctx_limit, true) : preempt_one_victim(); return.
- reserve_reqs; build_reserve_reqs-лямбда: clear; по decode_index: current_pages = slot_pages.size(); start_pos; needed_pages = ceil_div(start_pos + 1 + chosen_draft_counts[didx], page_tokens); reserve_reqs.push({slot_id, max(0, needed − current)}). build_reserve_reqs(). allocs. !ensure_pages_for_step(reserve_reqs, allocs) → window_plan.use_spec → use_spec = false; batch_tree_nodes = 0; draft_tokens_flat.clear(); chosen_draft_counts.fill(0); build_reserve_reqs(); allocs.clear(); recovered = ensure_pages_for_step(...); recovered → perf note "spec_kv_page_fallback" ("dropped to 1-token decode under KV page pressure"). !recovered → active_.size() == 1 → finish_active(0, ctx_limit, true) : preempt_one_victim(); return.
- new_pages_per_slot/single_new_page_id/single_new_logical_page[k_max]; fill(−1). По allocs: найти decode_index по slot_id → ++new_pages_per_slot[didx]; single_new_page_id[didx] = alloc.page_id; single_new_logical_page[didx] = alloc.logical_page_idx; break.
- slot_inputs/slot_sampling[k_max]; bitmasks_host_ptr = null; any_bitmask = false. row_cursor = 0. По decode_index: new_pages_per_slot ≥ 2 → sync_slot_pages(slot_id); single_new_* = −1. draft_tokens = chosen_draft_counts[didx]. slot_inputs[didx] = SlotInput{slot_id, token_id = back() ?: 0, seq_tokens = max(0, seq − 1), new_page_id, new_logical_page, draft_tokens, offset_rows = row_cursor}. row_cursor += 1 + draft_tokens. sampling_cfg = build_slot_sampling(active_req, window_plan.use_spec). mask_view = acquired_bitmasks[didx]. sampling_cfg.has_bitmask && mask_view.has_mask && words && bitmask_words > 0 → count == 1 && stride == bitmask_stride → bitmasks_host_ptr = mask_view.words; any_bitmask = true. Иначе !any_bitmask → required = count·bitmask_stride; packed_grammar_bitmasks_.resize(required, 0xFFFFFFFF); fill_n(required, 0xFFFFFFFF); bitmasks_host_ptr = packed.data(); any_bitmask = true. copy_n(mask_view.words, bitmask_words, packed.data() + didx·stride). Иначе sampling_cfg.has_bitmask = false. slot_sampling[didx] = sampling_cfg.
- verify_bucket_rows = use_spec ? min(pick_verify_bucket_rows(max(row_cursor, bucket_slots)), max_verify_rows) : 0. record_taps = drafter_ && has_taps() && (any_neural_eligible || wants_reanchor).
- step_t0 = now(). batch_result = runtime_.step_batch(BatchRequest{bucket_slots, verify_bucket_rows, active_slots = count, total_rows = row_cursor, slots = span(slot_inputs, bucket_slots), sampling = span(slot_sampling, bucket_slots), draft_token_ids = draft_tokens_flat, dev_drafts, bitmasks_host = any_bitmask ? ptr : null, bitmask_stride_words = any_bitmask ? stride : 0, record_taps, allow_graph = true}). step_t1 = now().
- !was_graph_capture → exec_ms = duration<milli>(t1 − t0). k_min_gate_timing_ms = 0.05. exec_ms ≥ 0.05 → gate_step_ms = exec_ms. round_ms = (verify_bucket_rows > 0 && exec_ms ≥ 0.5) ? exec + 2.5 : exec. has_batch_prev_step_end_ → full_ms = duration(t1 − batch_prev_step_end_); full_ms ∈ [exec, exec + 20] → round_ms = full_ms. round_ms ≥ 0.05 → observed_rows = verify_bucket_rows > 0 ? verify_bucket_rows : bucket_slots; batch_draft_policy_.observe_cost(observed_rows, round_ms).
- batch_prev_step_end_ = step_t1; has_batch_prev_step_end_ = true.
- commit_batch_results(decode_indices, slot_inputs, batch_result, window_plan.use_spec, used_batch_tree ? batch_tree_nodes : 0, record_taps, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens, gate_step_ms).

## src/engine/loop.h (502 строки)

`#pragma once`. Неймспейс seppia::engine. Зависит от engine/{grammar_async,kv_pool,plan}.h, models/common/{model,spec/policy}.h, seppia/{draft,engine,tier}.h.

### Типы и конфигурация
- using ClockFn = std::function<steady_clock::time_point()>.
- **WorkerRole** — {parking, serving}.
- **LoopHostOps** — {on_worker_start(WorkerRole), on_worker_stop(), drain_stream(), fence_park_reads(), is_device_fatal() → bool, query_vram_bytes() → pair<size,size>, query_vram_headroom_bytes() → optional<size>, park_pages(entry, page_ids, state_slot, protected_id, out_store_id) → bool, snapshot_pages_to_bytes(page_ids, state_slot, out_blob) → bool, restore_pages(store_id, page_ids, state_slot, cancel) → bool, on_tick_end(tick_id)}.
- k_idle_vmm_reclaim_disabled = −1. **resolve_idle_vmm_reclaim_ms(option_ms)** — option_ms ≤ 0 → disabled; иначе option_ms.
- **LoopConfig** — {prefill_chunk_tokens = 2048, min_park_tokens = 256, itl_target_ms = 0, idle_vmm_reclaim_ms = 60000, vram_floor_bytes = 0, use_multi_slot_spec = true, sync_bg_park = false, cache_isolation = global, spec_policy (draft::SpecGateConfig), kv_layout (gpu::KvFormatFootprint), uses_kv_resident = false}.
- **LoopStats** — {active_slots, max_slots = 1, used_ctx_tokens, preemptions (u64), parked_requests, kv (KvPoolStats), moe_cache_live_slots, moe_cache_max_slots, moe_cache_direct_experts, live_prefill_tok_s, live_decode_tok_s (double), kv_vmm_committed_bytes, kv_vmm_reserved_bytes}.

### class Loop
- ctor(runtime, drafter, store, config, ops = {}, clock = {}); dtor noexcept; copy deleted.
- Публичные: stop() noexcept; generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel = {}, on_prefill = {}, on_token_logprobs = {}, on_prefill_progress = {}) → GenerateStats; warm_prefix(prefix, tenant_ns = 0, cancel = {}) → WarmStats; clear_caches(mask = all); force_park_to_disk() → size_t; set_max_active_slots(int) noexcept → bool; max_active_slots() noexcept (test-hook); max_zero_progress_streak() noexcept (test-hook); is_healthy() noexcept; waiting_requests() noexcept → int; stats() → LoopStats; layer_residency() → vector<LayerResidency>; kv_pool() noexcept → const KvPool&.

### Приватные структуры
- **Request** — {id (u64), prompt_ids, images (vector<PromptImage>), image_digests, checkpoint_splits (array<int,4>), checkpoint_split_count, tenant_ns, cache_parkable = true, max_new_tokens, sampling, forced_owned, stop_ids, on_tokens, cancel, on_prefill, on_token_logprobs, on_prefill_progress, resolved_seed, rng_counter, committed_gen, billing_frozen, has_restore_miss, prefill_notified, is_warm_only, is_resumed, stats (GenerateStats), submitted_at, decode_t0, saw_first_token, done_mu, done_cv, done, error, warm_stats, cache_prompt = true}.
- **ActiveReq** — {req (shared_ptr<Request>), slot_id = −1, all_tokens, target_prefill_tokens, prefill_pos, seq_tokens, kv_synced_tokens, yields_so_far, neural_synced_pos = −1, suffix_synced_pos = −1, is_prefilling = true, solo_spec_tried, hit_ctx_cap, first_logits_dev (const float*), next_checkpoint_split_idx, highest_saved_split, slot_accept_ok = 2.4f, slot_accept_trials = 4.0f}. slot_accept_rate() = trials > 0 ? ok/trials : 0.60; clamp(0.10, 0.96).
- **SplitPlan** — {chunk, next_pos, split_to_save, next_split_idx, split_is_intermediate, split_is_prompt_end, is_final}.
- **ControlCmd** — {Kind : uint8 {clear_caches, force_park}, kind, mask, parked_count, mu, cv, done, error}.
- **BgParkJob** — {entry (tier::Entry), blob (vector<byte>), key_hash, protected_id, submit_generation}.
- **PendingBatchDraft** — {handle (draft::BatchProposeHandle), slot_count, slot_stride_tokens, slot_ids/anchor_tokens/seq_tokens (array<int32, k_max_active_slots>), suffix_slot_count, suffix_slot_ids/suffix_anchor_tokens/suffix_seq_tokens/suffix_counts (array<int32>), suffix_strong (array<bool>), suffix_tokens (vector<int32>), suffix_confs (vector<float>)}.
- **BatchDraftProposals** — {stride_tokens = 1, tokens, confidences, counts/has_neural/has_suffix (arrays)}. assign_slot(decode_index, src_tokens, src_confs, token_count, from_neural, from_suffix) noexcept.
- **LiveRateWindow** — k_cap = 16; k_window_ns = 1e9; Sample{end_ns, tokens, dur_s}; ring[k_cap]; head; count. clear(); record(now_ns, tokens, dur_s) → double: tokens ≤ 0 || dur ≤ 0 → 0. idx = (head + count) % k_cap; count == k_cap → head = (head + 1) % k_cap; else ++count. ring[idx] = sample. Пока count > 1 && (now − ring[head].end_ns) > k_window_ns → head++, count--. sum_tok/sum_s по кольцу; return sum_s > 0 ? sum_tok/sum_s : 0.
- **AdmitHeadroom** — {remaining_gen_tokens, spec_tokens, seal_tail_tokens}.

### Приватные методы (объявления)
- make_admit_scope(slot_id); discard_pending_batch_draft(); invalidate_pending_batch_draft_slot(slot_id); ensure_grammar_worker(); release_idle_warm(); park_idle_warm_to_tier(protected_id = 0, skip_live_checkpoint = false, out_store_id = null, force_sync = false) → int; park_cached_branches_above(page_limit, protected_id = 0) → bool; try_admit_idle_warm(req, full_tokens) → bool; sync_shrink_kv_pages(desired_pages, park_before_evict = false, protected_id = 0, force_evict_unparked = false, release_to_driver = false) → int; reclaim_kv_for_vision_scratch(chunk_imgs); ensure_kv_capacity(need_pages, protected_id = 0) → KvEvictMode; effective_prefill_chunk_tokens() noexcept; try_grow_kv_pages(min_needed, preferred) → bool; restore_expert_cache(mapped_pages); maybe_reclaim_idle_vmm(force_now); publish_live_prefill/publish_live_decode/clear_live_prefill/clear_live_decode; refresh_elastic_cache_gauges(); worker_main(); handle_worker_exception(ep, known_fatal); check_device_fatal_noexcept() noexcept; worker_tick(); handle_control_cmds(); sync_waiting_gauges_locked(); is_stopping_requested() noexcept (stop_cancel_flag_ != 0); is_request_cancelled(req) noexcept (req.cancel.is_requested() || stopping); effective_cancel_token(req) noexcept (req.cancel.reason != null ? req.cancel : CancelToken{&stop_cancel_flag_}); compute_admit_headroom(req); compact_cancelled_waiting(); force_release_orphan_slots_and_evict_l1(); try_admit_waiting(); admit_one(req) → bool; plan_prefill_split(active_req, max_chunk_tokens); finish_prefill_slot(active_req, split, result, allow_solo_spec); step_prefill(ar); step_prefill_batch(leader_idx, decode_count); step_solo_spec(active_req) → bool; step_batched_decode(); make_propose_slot(active_req, max_draft_tokens) static; max_slot_draft_tokens(active_req, active_decode_count, max_verify_rows, drafter_max_tokens); batch_tree_nodes_for_slots(active_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens, max_allowed_drafts = null, suffix_strong = null); reap_pending_batch_draft(decode_indices, neural_eligible, max_allowed_drafts, allow_spec, proposals) → int; collect_batch_proposals(decode_indices, neural_eligible, suffix_eligible, max_allowed_drafts, fetch_neural, fetch_suffix, verify_row_cap, proposals); commit_batch_results(decode_indices, slot_inputs, batch_result, used_spec, batch_tree_nodes, record_taps, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens, step_round_ms); launch_next_batch_draft(surviving_active_indices, max_neural_slots, max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens); finish_active(idx, reason, allow_seal); fail_active(idx, ep); preempt_one_victim(); ensure_pages_for_step(reqs, out_allocs) → bool; ensure_sealkv_private_page(ar, next_pos_tokens = 0) → bool; sync_slot_pages(slot_id); sync_slot_pages_trimmed(slot_id, prev_pages); seal_and_sync(ar, force_seal_tail = false); is_identity_pages(pages) static; reset_slot_and_drafter(slot_id); build_slot_sampling(ar, has_gumbel); commit_tokens_state_only(active_req, tokens, logprobs, out_tokens, out_logprobs, out_reason) → bool; try_inject_forced_close(active_req, out_reason, out_keep_going) → bool; commit_tokens(ar, tokens, logprobs, out_reason) → bool; reload_tier_index(); drain_store_evictions(); park_snapshot_to_tier(entry, page_ids, state_slot, sync_disk, protected_id = 0, out_store_id = null) → bool; park_prefix_for_slot(slot_id, tokens, image_digests, eff_tenant, highest_saved_split, prompt_tokens, warmed_prefix, protected_id = 0, skip_live_checkpoint = false, allow_active_state = true, out_store_id = null, force_sync = false) → int; park_evicted_checkpoint(evicted); park_active_to_tier(ar, warmed_prefix) → bool; run_force_park_on_worker() → size_t; enqueue_bg_park(entry, blob, protected_id = 0, submit_generation = 0); bg_park_has_matching_prefix(tokens, image_digests, eff_tenant, min_tokens = 1, allow_equal = false) noexcept → bool; cancel_bg_park(); drain_bg_park(); stop_bg_park(); bg_park_main(); now().

### Приватные поля
- runtime_ (models::Model&), drafter_, store_, cfg_, ops_, clock_.
- batch_spec_, batch_draft_policy_ (draft::DraftCostModel), spec_gate_ (draft::BatchSpecGate), batch_prev_step_end_, has_batch_prev_step_end_, kv_pool_ (KvPool), kv_state_ (KvState), init_mapped_pages_, pending_batch_draft_, grammar_worker_ (unique_ptr<GrammarAsyncWorker>), packed_grammar_bitmasks_ (vector<uint32>).
- stop_mu_, mu_ (mutable), cv_, stopping_, stop_cancel_flag_ (atomic<uint8>), next_req_id_ = 1, waiting_ (deque<shared_ptr<Request>>), control_cmds_ (deque<shared_ptr<ControlCmd>>), active_ (vector<unique_ptr<ActiveReq>>).
- idle_since_, has_idle_since_, idle_reclaim_blocked_, defer_admit_after_preempt_, tick_progress_events_, tick_counter_, zero_progress_streak_, measured_prefill_tok_s_, decode_credit_ms_, burst_idle_ = true, prefill_rate_window_, decode_rate_window_.
- waiting_count_, parked_request_count_, active_request_count_, max_active_slots_ (atomic<int>), fatal_device_error_ (atomic<bool>), used_ctx_tokens_ (atomic<int>), gauges_mu_ (mutable), cache_state_ (ElasticCacheState), kv_memory_ (KvMemoryStats), live_prefill_tok_s_bits_, live_decode_tok_s_bits_, max_zero_progress_streak_ (atomic<uint64>), worker_ (thread).
- bg_park_mu_ (mutable), bg_park_cv_, bg_park_idle_cv_, bg_park_queue_ (deque<BgParkJob>), bg_park_active_entry_, bg_park_queued_bytes_, bg_park_inflight_bytes_, bg_park_busy_, bg_park_stopping_, bg_park_worker_ (thread).

## src/engine/loop_tier.cpp (647 строк)

Tier-операции Loop: парковка KV-веток в tier-сторедж (sync/bg), force-park, bg-park worker. Неймспейс seppia::engine. Зависит от engine/loop.h, mem/admission.h, core/{fault,math,os,perf}.h, tier/budget.h.

### Анонимный неймспейс
- k_force_park_max_branches = 8.
- **park_entry_key_hash(entry)** — h = fnv1a64(tokens.data(), tokens.size()·4); hash_combine tenant_ns; hash_combine warmed_prefix ? 1 : 0; по image_digests: hash_combine start_token, token_count, по 4 словам sha256.
- **prefix_images_match(prefix_tokens, prefix_images, full_images)** — idx = 0; по full_images: start_token ≥ prefix_tokens → break; start_token + token_count > prefix_tokens || idx ≥ prefix_images.size() || !(prefix_images[idx++] == img) → false. return idx == prefix_images.size().
- **tier_level_for_store(store, id)** — meta(id) → tier_level_of(resident); иначе store.kind() == disk ? l3_disk : l2_ram.

### Методы Loop
- **reload_tier_index()** — store_ null || isolation off → return. entries = store_->list_entries(); в обратном порядке: !m || id == 0 || tokens пусты → skip; kv_pool_.attach_tier_entry(tokens, image_digests, tenant_ns, id, tier_level_of(resident)).
- **drain_store_evictions()** — store_ null → return. evicted_ids; store_->drain_evicted_ids(evicted_ids); по id: kv_pool_.detach_tier_entry(id).
- **force_park_to_disk() → size_t** — store_ null → 0. cmd = ControlCmd{force_park}. Под mu_: stopping_ → 0; fatal → DeviceError; control_cmds_.push_back. cv_.notify_one(). wait cmd->done. rethrow cmd->error. return cmd->parked_count.
- **park_snapshot_to_tier(entry, page_ids, state_slot, sync_disk, protected_id, out_store_id) → bool** — store_ null || isolation off → false. page_ids/tokens пусты → false. sync_disk && kind == disk → drain_bg_park(); is_stopping_requested() → false.
  - !entry.warmed_prefix → existing_id = kv_pool_.find_tier_entry_id(tokens, image_digests, tenant_ns); != 0 → meta != null → *out_store_id = existing_id, true; иначе detach_tier_entry(existing_id). exact_len = tokens.size(); exact_hit = store_->find_prefix(tokens, exact_len, tenant_ns, image_digests); hit && matched == exact_len → attach_tier_entry(..., tier_level_for_store) ; *out_store_id = hit->id; true. !sync_disk && !out_store_id && bg_park_has_matching_prefix(tokens, digests, tenant, exact_len, allow_equal = true) → true.
  - state_slot → bundle = StateBundle{}; describe_state_bundle(page_ids, state_slot, bundle); entry.runtime_metadata = move(bundle.slot_metadata).
  - transfer-лямбда(submit): try { fault::should_fail(dma_stream_throw) → throw runtime_error("fault: dma_stream_throw"); ok = submit() } catch Exhausted → perf note "tier_park_pressure"; catch bad_alloc → note "tier_bg_park_oversize" ("KV park host snapshot allocation exceeded available RAM"); force_fence_park_reads(); drain_store_evictions(); false. catch (...) → force_fence_park_reads(); drain_store_evictions(); throw. ok → kv_state_.record_park_read(state_slot) : force_fence_park_reads(). drain_store_evictions(). return ok.
  - use_bg_disk = !sync_disk && !out_store_id && kind == disk && ops_.snapshot_pages_to_bytes && bg_park_worker_.joinable(). use_bg_disk → bg_park_has_matching_prefix(tokens, digests, tenant, tokens.size(), true) → true. est_bytes = page_ids.size()·kv_page_bytes + (state_slot ? checkpoint_bytes : 0). max_bg_park_bytes = tier::detail::pick_bg_park_budget_bytes(host_mem_info().effective_available_bytes()). est > max → note "tier_bg_park_oversize" ("background KV disk park entry exceeds single-entry RAM cap"); false. Под bg_park_mu_: est > 0 && inflight + est > max → note "tier_bg_park_inflight_cap" ("skipped background KV disk park under in-flight RAM cap"); false. submit_gen = kv_pool_.next_tier_generation(). blob; !transfer(snapshot_pages_to_bytes(page_ids, state_slot, blob)) → false. enqueue_bg_park(move(entry), move(blob), protected_id, submit_gen); true.
  - !ops_.park_pages → false. submit_gen = next_tier_generation(). store_id = 0. ok = transfer(park_pages(entry, page_ids, state_slot, protected_id, store_id)). !ok || store_id == 0 → false. attach_tier_entry(tokens, digests, tenant, store_id, tier_level_for_store, submit_gen). *out_store_id = store_id. true.
- **park_evicted_checkpoint(evicted)** — store_ null || isolation off → return. checkpoint_slot < 0 || matched_tokens < min_park_tokens → return. page_ids/tokens пусты → return. entry: tokens = evicted.tokens; tenant_ns = effective_tenant_ns(isolation, evicted.tenant_ns); image_digests. park_snapshot_to_tier(move(entry), page_ids, SlotRef{checkpoint_slot, checkpoint}, false).
- **park_prefix_for_slot(slot_id, tokens, image_digests, eff_tenant, highest_saved_split, prompt_tokens, warmed_prefix, protected_id, skip_live_checkpoint, allow_active_state, out_store_id, force_sync) → int** — store_ null || isolation off → 0. page_tokens; align = max(page_tokens, min_prefix_align_tokens); min_tokens = warmed_prefix ? align : max(align, min_park_tokens). kv_tokens = tokens.size(); < min_tokens → 0.
  - parks_slot_state = (branch_mode == checkpointed). slot_pids = kv_pool_.slot_pages(slot_id).
  - try_park_at(prefix_tokens, use_active_state, id_out) → int: prefix < min_tokens || > kv_tokens || % align != 0 → 0. need_pages = prefix/page_tokens. entry: tokens = tokens[0..prefix); warmed_prefix; tenant = eff_tenant. По image_digests: start_token ≥ prefix → break; start_token + token_count > prefix → 0; push. state_slot/ckpt_pids/park_pids: parks_slot_state && use_active_state && prefix == kv_tokens → slot_pids.size() < need_pages → 0; state_slot = SlotRef{slot_id, active}; park_pids = slot_pids[0..need_pages). Иначе parks_slot_state → ckpt_slot = kv_pool_.find_checkpoint_slot(entry.tokens, entry.image_digests, eff_tenant); < 0 → 0; ckpt_pids = checkpoint_pages(ckpt_slot); size != need_pages → 0; state_slot = SlotRef{ckpt_slot, checkpoint}; park_pids = ckpt_pids. Иначе slot_pids.size() < need_pages → 0; park_pids = slot_pids[0..need_pages). sid = 0; ok = park_snapshot_to_tier(move(entry), park_pids, state_slot, warmed_prefix || force_sync, protected_id, id_out ? &sid : null). ok && warmed_prefix → drain_bg_park(); !stopping → store_->flush_to_disk(); drain_store_evictions(). ok && id_out → *id_out = sid. return ok ? prefix_tokens : 0.
  - aligned_tokens = (kv_tokens/align)·align. parks_slot_state → (kv_tokens % align == 0) → (skip_live_checkpoint && find_checkpoint_slot(tokens, digests, eff_tenant) ≥ 0 → return kv_tokens); parked = try_park_at(kv_tokens, allow_active_state, out_store_id); parked > 0 → return. skip_live_checkpoint → 0. highest_saved_split > 0 → parked = try_park_at((highest/align)·align, false, out_store_id); > 0 → return. aligned_tokens != (highest/align)·align → try_park_at(aligned_tokens, false, out_store_id). Иначе 0.
  - prompt_tokens > 0 → aligned_prompt = (min(prompt_tokens, kv_tokens)/align)·align; aligned_prompt ≥ min_tokens && < aligned_tokens → prompt_id = 0; parked_prompt = try_park_at(aligned_prompt, false, out_store_id ? &prompt_id : null); aligned_tokens − aligned_prompt ≥ min_tokens → full_id = 0; parked_full = try_park_at(aligned_tokens, false, out_store_id ? &full_id : null); parked_full > 0 → *out_store_id = full_id; return parked_full. parked_prompt > 0 && out_store_id → *out_store_id = prompt_id. return parked_prompt.
  - return try_park_at(aligned_tokens, false, out_store_id).
- **park_active_to_tier(ar, warmed_prefix) → bool** — !cache_parkable || !cache_prompt → false. raw_kv = (is_prefilling || committed_gen.empty()) ? seq_tokens : max(0, seq − 1). active_kv_valid = kv_synced_tokens ≥ 0. parks_slot_state = (branch_mode == checkpointed). !active_kv_valid && (!parks_slot_state || highest_saved_split ≤ 0) → false. kv_tokens = active_kv_valid ? clamp(min(raw_kv, kv_synced_tokens), 0, all_tokens.size()) : clamp(highest_saved_split, 0, all_tokens.size()). allow_active_state = active_kv_valid && kv_tokens == kv_synced_tokens. eff_tenant = effective_tenant_ns(isolation, tenant). return park_prefix_for_slot(slot_id, span(all_tokens, kv_tokens), image_digests, eff_tenant, highest_saved_split, 0, warmed_prefix, 0, false, allow_active_state) > 0.
- **park_idle_warm_to_tier(protected_id, skip_live_checkpoint, out_store_id, force_sync) → int** — !has_idle_warm → 0. warm = idle_warm(). park_prefix_for_slot(0, warm.tokens, warm.image_digests, warm.tenant_ns, warm.saved_split, warm.prompt_tokens, false, protected_id, skip_live_checkpoint, true, out_store_id, force_sync).
- **park_cached_branches_above(page_limit, protected_id) → bool** — isolation off → true. branches = recent_unparked_branches(min_park_tokens, k_force_park_max_branches, page_limit); пусты → true. store_ null → false. stable_sort: (is_intermediate != b) → !a.is_intermediate; (tokens.size() != b) → a > b; иначе a.last_used_tick > b. parked_branches; protected_meta = protected_id ? store_->meta(protected_id) : null. all_parked = true. По branch: eff_tenant. protected_meta → (eff_tenant == pe.tenant && tokens.size() ≤ pe.tokens.size() && equal && prefix_images_match) → parked; continue. covered = false; is_intermediate → по kept: tenant == && kept.tokens ≥ br.tokens && equal && prefix_images_match → covered; continue. !covered → checkpoint_slot < 0 → near_floor = max(1, tokens.size() − min_park_tokens + 1); (bg_park_has_matching_prefix(tokens, digests, eff_tenant, near_floor, true) || store_->find_prefix(tokens, near_floor, eff_tenant, digests).has_value()) → parked; continue. Иначе exact_len = tokens.size(); bg_park_has_matching_prefix(..., exact_len, true) → parked; continue; hit = find_prefix(tokens, exact_len, eff_tenant, digests); hit → attach_tier_entry(..., hit->id, tier_level_for_store); parked; continue. entry = {tokens, eff_tenant, image_digests}; state_slot = checkpoint_slot ≥ 0 ? SlotRef{ckpt, checkpoint} : nullopt. park_snapshot_to_tier(move(entry), page_ids, state_slot, false, protected_id) → parked : all_parked = false. return all_parked.
- **run_force_park_on_worker() → size_t** — store_ null || isolation off → 0. drain_bg_park(). is_stopping_requested() → 0. parked = 0. branches = recent_unparked_branches(min_park_tokens, k_force_park_max_branches). По branch: is_stopping_requested() → return parked. entry = {tokens, effective_tenant_ns(isolation, tenant), image_digests}; state_slot = checkpoint_slot ≥ 0 ? SlotRef : nullopt. park_snapshot_to_tier(move(entry), page_ids, state_slot, true) → ++parked. drain_bg_park(). is_stopping_requested() → return parked. flushed = store_->flush_to_disk(). drain_store_evictions(). return max(parked, flushed).
- **enqueue_bg_park(entry, blob, protected_id, submit_generation)** — key = park_entry_key_hash(entry). Под bg_park_mu_: bg_park_stopping_ → return. max_bg_park_bytes = pick_bg_park_budget_bytes(effective_available_bytes). blob.size() > max → note "tier_bg_park_oversize" ("dropped background KV disk park entry exceeding single-entry cap"); return. Дедуп: по очереди key_hash == key && tenant/tokens/image_digests равны → bg_park_queued_bytes_ −= blob.size(); erase; break. Пока очередь не пуста && queued + inflight + blob.size() > max → pop_front; queued −= blob.size(); note "tier_bg_park_coalesce" ("background KV disk park queue dropped stale entry under budget cap"). inflight + blob.size() > max → note "tier_bg_park_inflight_cap" ("dropped background KV disk park entry under in-flight RAM cap"); return. blob_bytes = blob.size(). try push_back(BgParkJob{move(entry), move(blob), key, protected_id, submit_generation}) catch bad_alloc → note "tier_bg_park_oversize" ("dropped background KV disk park job on host allocation failure"); return. queued += blob_bytes. unlock; bg_park_cv_.notify_one().
- **bg_park_has_matching_prefix(tokens, image_digests, eff_tenant, min_tokens, allow_equal) noexcept → bool** — !joinable || (!allow_equal && tokens.size() ≤ 1) || tokens.empty() → false. floor_toks = max(1, min_tokens). entry_matches(entry): len_ok = allow_equal ? entry.tokens.size() ≤ tokens.size() : entry.tokens.size() < tokens.size(); return tenant == && size ≥ floor_toks && len_ok && equal(entry.tokens, tokens) && prefix_images_match(entry.tokens.size(), entry.image_digests, image_digests). Под lock: bg_park_busy_ && entry_matches(bg_park_active_entry_) → true. По очереди: entry_matches(job.entry) → true. Иначе false.
- **cancel_bg_park() noexcept** — Под lock: bg_park_stopping_ = true; queue.clear(); queued_bytes = 0. notify_all обоих cv.
- **drain_bg_park() noexcept** — !joinable → return. unique_lock; bg_park_idle_cv_.wait(stopping || (queue.empty() && !busy)).
- **stop_bg_park() noexcept** — cancel_bg_park(); joinable → join.
- **bg_park_main() noexcept** — Цикл: Под unique_lock: bg_park_cv_.wait(stopping || !queue.empty()). stopping → queue.clear(); queued = 0; idle_cv.notify_all; return. queue.empty() → idle_cv.notify_all; continue. job = move(front); pop_front; job_bytes = blob.size(); queued −= job_bytes; inflight += job_bytes; bg_park_active_entry_ = job.entry; busy = true. try { store_ → id = store_->park_bytes(job.entry, job.blob, job.protected_id); drain_store_evictions(); id && *id != 0 → attach_tier_entry(tokens, digests, tenant, *id, tier_level_for_store, submit_generation) } catch std::exception → note "tier_bg_park_failed" (what); catch (...) → note "tier_bg_park_failed" ("background KV tier park threw an unknown exception"). job.blob = {}. Под lock: inflight −= inflight_bytes; busy = false; active_entry = {}; stopping → queue.clear(); queued = 0; idle notify; return. queue.empty() → idle notify.

## src/engine/memory_map.cpp (142 строки)

Сборка карты памяти (tier-бюджеты + сегменты + резидентность слоёв) для live-статистики/serve. Неймспейс seppia::engine. Зависит от engine/memory_map.h, algorithm, string.

### Анонимный неймспейс
- **non_neg(v)** — uint64(max(0, v)) (защита отрицательных счётчиков слоёв/слотов).
- **append_tiers(map, in, stats, card)** — vram_cap = in.plan ? plan->vram_budget_bytes.value_or(0) : 0; vram_floor = card ? card->vram_floor_bytes : 0. Push три MemoryTierBudget:
  1. {tier = vram, label = "GPU <device_index>" + (gpu_name.empty() ? "" : " · " + gpu_name), total = stats.vram_total_bytes, used = stats.vram_used_bytes, budget_cap = vram_cap, floor = vram_floor, pinned = 0}.
  2. {tier = pinned_ram, label = "Host RAM", total = in.host_total_bytes, used = in.host_used_bytes, budget_cap = in.host_pin_cap_bytes, floor = 0, pinned = in.host_pinned_bytes}.
  3. Если stats.parking.disk && (budget_bytes > 0 || used_bytes > 0): {tier = disk, label = "NVMe L3", total = disk->budget_bytes, used = disk->used_bytes, budget_cap = disk->budget_bytes, floor = 0, pinned = 0}.
- **append_segments(map, in, stats, card)** — лямбда add_seg(tier, kind, owner, label, used, reserved, slots_used, slots_max) → map.segments.push_back(MemorySegment{...}).
  - card != null: static_weights_bytes > 0 → сегмент {vram, "weights", "core.weights", "Dense + Attention Weights", used = reserved = static_weights_bytes, slots_used = non_neg(resident_layers), slots_max = non_neg(total_layers)}. expert_vram_bytes > 0 || moe_cache_max_slots > 0 → {vram, "moe_cache", "moe.cache", "MoE Hot Expert Cache", used = reserved = expert_vram_bytes, slots = non_neg(moe_cache_live_slots)/non_neg(moe_cache_max_slots)}. scratch_and_graph_bytes > 0 → {vram, "scratch", "cuda.arena", "Scratch Arenas & Graphs", used = reserved = scratch_and_graph_bytes, slots_used = non_neg(batch_size_current), slots_max = max(1, batch_size_max)}.
  - kv_committed = kv_vmm_committed_bytes > 0 ? kv_vmm_committed_bytes : kv_bytes; kv_reserved = max(kv_committed, kv_vmm_reserved_bytes). kv_committed > 0 || kv_reserved > 0 → {vram, "kv", "kv.vmm", "KV Cache L1 (" + kv::name_of(kv_format) + ")", used = kv_committed, reserved = kv_reserved, slots = non_neg(kv_mapped_pages)/non_neg(kv_reserved_pages)}.
  - drafter_workspace_bytes > 0 → {vram, "drafter", "draft." + draft::name_of(drafter), label = drafter_label.empty() ? "Speculative Drafter" : drafter_label, used = reserved = workspace, slots 0/0}.
  - plan_ram_experts = in.plan ? plan->expert_ram_bytes : 0. host_moe_bytes = plan_ram_experts > 0 ? max(plan_ram_experts, spill.off_gpu_expert_bytes) : spill.off_gpu_expert_bytes. > 0 → {pinned_ram, "moe_spill", "moe.spill", "Spilled MoE Experts", used = reserved = host_moe_bytes, slots = non_neg(spilled_layers)/non_neg(total_layers)}.
  - parking.host && (used > 0 || budget > 0) → {pinned_ram, "kv", "tier.l2", "Parked KV L2 (Host)", used = used_bytes, reserved = max(used_bytes, budget_bytes), slots_used = non_neg(host->slots_used), slots_max = 0}.
  - in.plan && plan->ple_host_ram_bytes > 0 → {pinned_ram, "ple", "io.stage", "PLE + Pinned Staging", used = reserved = ple_host_ram_bytes, 0/0}.
  - parking.disk && (used > 0 || budget > 0) → {disk, "kv", "tier.l3", "Parked KV L3 (NVMe)", used = used_bytes, reserved = max(used_bytes, budget_bytes), slots_used = non_neg(disk->slots_used), 0}.

### MemoryMap build_memory_map(const MemoryMapInput& in)
- map{}; in.stats == null → return пустую карту.
- card = (in.plan && !plan->cards.empty()) ? &plan->cards.front() : null.
- append_tiers(map, in, *stats, card); append_segments(map, in, *stats, card).
- map.layers.assign(in.layer_residency.begin(), in.layer_residency.end()). return map.

## src/engine/memory_map.h (24 строки)

`#pragma once`. Зависит от mem/layout.h, seppia/engine.h, cstdint, span. Неймспейс seppia::engine.

### struct MemoryMapInput
- {const LiveStats* stats = null; const gpu::MemoryPlan* plan = null; int device_index = 0; uint64_t host_total_bytes = 0; host_used_bytes = 0; host_pin_cap_bytes = 0; host_pinned_bytes = 0; std::span<const LayerResidency> layer_residency{}}.

### Функция
- **MemoryMap build_memory_map(const MemoryMapInput& in)** — строит MemoryMap (tiers/segments/layers, определения в seppia/engine.h) из живого LiveStats + опционального MemoryPlan.

## src/engine/options.h (136 строк)

`#pragma once`. Неймспейс seppia. Зависит от weights/edit.h, engine/sources.h, models/common/{dflash2_config,registry}.h, models/common/spec/auto_budget.h, seppia/engine.h, mem/layout.h.

### Константы
- k_max_vram_budget_bytes = 1024 GiB (size_t{1024} << 30).
- k_max_ram_budget_bytes = 16384 GiB.
- k_max_disk_budget_bytes = 65536 GiB.

### Структуры
- **ResolvedOptions** — {Options options{}; gpu::Profile profile{}; weights::Policy weight_policy{}}.
- **PathWithScale** — {filesystem::path path; float scale = 1.0f; bool has_scale = false}.
- **DrafterResolution** — {draft::Kind kind = none; std::string off_reason}. uses_native_loader(has_dflash2_path) → kind == mtp || dspark || (hybrid && !has_dflash2_path).
- **PlanHardware** — {vector<gpu::DeviceSnapshot> devices; gpu::HostSnapshot host{}; bool vmm_supported = true; dflash2::MeasurePlacementsFn measure_drafter = null; span<const gpu::Pressure> pressures{}}. uint64_t snapshot_id() const noexcept.
- **MemoryPlanResult** — {Sources sources{}; gpu::MemoryPlan plan{}; gpu::ModelFootprint footprint{}; weights::edit::ParsedPlan edit{}; ResolvedOptions resolved{}; models::DetectedModel detected{}; gpu::Facts facts{}; bool vmm_supported = false; drafter_dropped_for_vram = false; has_dflash2_path = false; drafter_required = false; drafter_measurement_deferred = false; reduced_draft_format = false}. has_drafter() → resolved.profile.drafter != none.

### Функции (объявления)
- bool is_off_token(string_view spec); path default_kv_disk_dir(); PathWithScale parse_scale_suffix(key, raw, require_scale = false).
- gpu::CtxLimit parse_ctx_limit(spec); void parse_host_budget(spec, tier::Settings&); void parse_kv_resident(key, spec, mode_out, tokens_out); size_t parse_disk_budget(key, spec); optional<int> parse_checkpoint_slots(key, spec); size_t parse_vram_budget(key, spec); size_t parse_vram_reserve(key, spec); optional<size_t> parse_moe_host(key, spec); vector<int> parse_peer_gpus(key, spec); pair<int, size_t> parse_plan_reclaim(key, spec); void parse_vision_spec(key, spec, pref_out, path_out); PleIoPreference parse_ple_io(key, spec); optional<size_t> parse_ple_cache(key, spec).
- weights::edit::ControlVector parse_control_vector_item(key, raw, require_scale = false); void append_control_vectors(key, spec, out, require_scale = false); pair<int,int> parse_control_layer_range(key, spec).
- Options options_from_env(Options base = {}); void validate_options(const Options&); ResolvedOptions resolve_options(options, facts, model = {}); weights::Policy resolve_weight_policy(options, base_dense, is_embed_host, model = {}).
- optional<path> discover_drafter_path(resolved, detected, has_drafter, has_native_mtp = false); models::FootprintProbeInput build_footprint_probe_input(resolved, detected, has_drafter).
- DrafterResolution resolve_drafter(resolved, detected, draft_settings, has_dflash2_path, has_native_mtp = true, has_shared_embed = true, dropped_for_vram = false).
- gpu::PlanRequest build_plan_request(resolved, has_drafter).
- MemoryPlanResult plan_model_memory(options, detected, hardware, enable_spec = true); models::RuntimeConfig build_runtime_config(selection, allow_pruned_unembed, enable_multi_shape = false); DrafterResolution validate_runtime_drafter(selection, has_native_mtp, has_shared_embed).
- draft::AutoSpecPlan plan_auto_spec(resolved, detected, choice, dflash2_block_size = 0).

## src/engine/options.cpp (1672 строки)

Парсинг/валидация Options, resolve_options, планирование памяти модели (plan_model_memory), разрешение drafter, build_runtime_config, plan_auto_spec. Неймспейс seppia. Зависит от core/{checked,math,os,json}.h, engine/{plan,sources}.h, models/common/{dflash2_config,spec/policy,spec/window,spill/host}.h, nlohmann/json.

### Анонимный неймспейс (часть 1)
- k_min_ctx_tokens = 16; k_max_draft_tokens = 16.
- k_l2_hint_names = {{"off", false}, {"evict_first", true}}; k_pdl_names = {{"off", false}, {"on", true}}; k_moe_mma_names = {{"bf16_dequant", MoeMmaPath::bf16_dequant}, {"block_scaled_120a", block_scaled_120a}}; k_drafter_quant_names = {int4, int8, bf16}.
- **parse_unit_bytes(key, spec, allow_off, max_bytes)** — lower = ascii_lower(trim(spec)); пусто → fail "empty size"; allow_off && is_off_token → 0; последний символ не alpha → fail "explicit unit suffix required..."; bytes = parse::bytes; > max → fail "exceeds maximum allowed size"; return bytes.
- **parse_unit_auto_off_bytes(key, spec, max_bytes)** → optional<size_t> — пусто → fail; "auto" → nullopt; off-токен → 0; не-alpha-конец → fail; bytes = parse::bytes; > max → fail; return bytes.
- **apply_quant_spec(key, raw, overrides)** — по split(raw, ','): trim; пусто → fail; нет '=' → fail "expected component=format (dense, exl3-dense, drafter, kv, vision)"; comp = lower(trim(before '=')) с '_'→'-'; fmt = lower(trim(after '=')):
  - dense: "native" → dense.reset() + dense_repack = native; "auto" → reset() + auto_pick; иначе parse_dense(fmt) → unknown → fail; dense = df; dense_repack = (df == fp8) ? fp8 : native.
  - exl3-dense → overrides.exl3_dense = parse::named(k_exl3_dense_names).
  - drafter/draft → overrides.draft = parse::named(k_drafter_quant_names).
  - kv → kv::parse(fmt) или parse::named(kv::k_format_names).
  - vision → gpu::parse_vision(fmt); unknown → fail (auto, bf16, fp8, mxfp8, nvfp4, int8, int4).
  - иначе → fail "unknown component".
- **parse_env_bool(name)** — env::flag; nullopt → fail "expected boolean (0/1, true/false, on/off, yes/no)".
- **apply_env_enum(name, dst, parse_fn, err)** / **apply_env_named(name, dst, table)** — если env::str не пуст: parse_fn(ascii_lower(trim(v))) → fail если nullopt; dst = результат. named-вариант использует parse::named.
- **first_non_empty_env(a, b)** — env::str(a) не пуст → оно, иначе env::str(b).
- **parse_auto_off_mib_bytes(key, spec, empty_label, max_bytes)** — пусто → fail(empty_label); "auto" → nullopt; off → 0; is_mib = последний символ не digit; try_bytes(is_mib ? lower+"mb" : lower); нет или > max → fail "wanted auto, off, MiB, or a bounded size with a unit (e.g. 512, 1gb)".
- **looks_like_vision_path(trimmed)** — содержит '/' или '\\' → true; lower ends_with .gguf/.safetensors/.seppia/.basalt → true; иначе filesystem::exists(path, ec).

### Публичные парсеры
- **is_off_token(spec)** — lower == "off" || "none" || "0" || "false".
- **default_kv_disk_dir()** — SEPPIA_KV_DISK_DIR не пуст, не off, не "auto" → path_from_utf8. Иначе XDG_CACHE_HOME абсолютный → xdg/seppia/kv. Иначе home/.cache/seppia/kv; home пуст/неабсолютный → invalid_argument "cannot resolve default KV disk cache directory...".
- **parse_scale_suffix(key, raw, require_scale)** — trim; пусто → fail. colon = rfind(':'); is_drive = (colon == 1 && alpha(part[0])); tail = после colon; has_sep = tail содержит '/' или '\\'; has_scale = !is_drive && !has_sep. has_scale → path_sv/scale_sv trim; пустой path → fail; scale = number<float>; !isfinite → fail; return {path, scale, true}. !require_scale → {path(part), 1.0f, false}. require_scale → fail "expected PATH:SCALE".
- **parse_ctx_limit(spec)** — пусто → fail; "auto" → CtxLimit::auto_uncapped(); starts_with("auto:") → cap = number<int>(substr(5)); cap < 16 → fail "auto cap must be >= 16"; return {auto_fit, cap}. Иначе tokens = number<int>; < 16 → fail "must be >= 16 or 'auto'"; {fixed, tokens}.
- **parse_kv_resident(key, spec, mode_out, tokens_out)** — пусто → fail; "auto" → auto_pick, 0; "off"/"false"/"none" → off, 0; иначе tokens = number<int>; ≤ 0 → fail; fixed, tokens.
- **parse_host_budget(spec, tier)** — пусто → fail "--kv-host-budget empty budget"; "auto" → host_mode = auto_size, budget 0; off-токен → disabled; не-alpha-конец → fail "explicit unit suffix required..."; bytes = parse::bytes; > k_max_ram_budget → fail; == 0 → disabled; иначе fixed_bytes, bytes.
- **parse_disk_budget(key, spec)** — parse_unit_bytes(allow_off = false, max = k_max_disk_budget); == 0 → fail "must be positive".
- **parse_checkpoint_slots(key, spec)** — "auto" → nullopt; иначе number<int>.
- **parse_vram_budget(key, spec)** — пусто → fail; "auto"/off → 0; не-alpha-конец → fail "wanted auto or a size with a unit..."; try_bytes; нет/==0/> k_max_vram → fail "wanted auto or a size in (0, 1024gb]...".
- **parse_vram_reserve(key, spec)** — пусто → fail; off → 0; is_mib = последний не digit; try_bytes(is_mib ? lower+"mb" : lower); нет/> k_max_vram → fail "wanted MiB integer or size in [0, 1024gb]".
- **parse_moe_host / parse_ple_cache** — parse_auto_off_mib_bytes с соответствующим empty_label и max = k_max_ram_budget.
- **parse_peer_gpus(key, spec)** — пусто → fail; "none"/"off" → {}; по split(','): пусто → fail; id = number<int>; < 0 → fail; дубликат → fail; push.
- **parse_plan_reclaim(key, spec)** — ровно один ':' иначе fail "expected CARD:MIB (e.g. 0:2048)"; card = number<int>; < 0 → fail; bytes = parse_vram_reserve(после ':'); return {card, bytes}.
- **parse_vision_spec(key, spec, pref_out, path_out)** — пусто → fail; "auto" → auto_pick; "off"/"0"/"false"/"no" → off; "on"/"1"/"true"/"yes" → enabled; "resident" → resident; "dynamic" → dynamic; !looks_like_vision_path → fail "expected auto, on, off, resident, dynamic, or a vision weights path"; path_out = path; pref был auto_pick/off → enabled.
- **parse_ple_io(key, spec)** — пусто → fail; parse::named(k_ple_io_names).
- **parse_control_vector_item(key, raw, require_scale)** — PathWithScale → ControlVector{path, scale}.
- **append_control_vectors(key, spec, out, require_scale)** — по split(','): push parse_control_vector_item.
- **parse_control_layer_range(key, spec)** — ровно один ':' иначе fail "expected START:END (e.g. 1:39 or 10:25)"; start/end = number<int>; start > 0 && end > 0 && start > end → fail; return {start, end}.

### Options options_from_env(Options base)
Все env-переменные применяются только если base-поле ещё не задано (кроме явных перезаписей ниже). Порядок:
- SEPPIA_MODEL / SEPPIA_MODEL_PATH (first_non_empty_env) → model_path (если пуст).
- SEPPIA_VISION_PATH → vision_path; SEPPIA_PLE_PATH → ple_path; SEPPIA_PLE_IO → ple_io = parse_ple_io; SEPPIA_PLE_CACHE → ple_cache_bytes = parse_ple_cache.
- SEPPIA_DEVICE → device_index.
- SEPPIA_PROFILE → preset = gpu::parse (auto/3090/4090/5090/none).
- SEPPIA_QUANT → apply_quant_spec. SEPPIA_DENSE → native/auto/parse_dense (fp8 → repack fp8, иначе native). SEPPIA_EXL3_DENSE / SEPPIA_DRAFT_QUANT / SEPPIA_DRAFTER_QUANT → named-парсеры. SEPPIA_KV → kv::parse. SEPPIA_VISION_QUANT → gpu::parse_vision.
- SEPPIA_CTX → overrides.ctx = parse_ctx_limit. SEPPIA_PREFILL_CHUNK → overrides.prefill_chunk_tokens.
- SEPPIA_DRAFTER → "auto" → reset(), иначе draft::parse (auto/none/dspark/dflash2/mtp/suffix/hybrid). SEPPIA_DRAFTER_PATH → drafter.weights_path. SEPPIA_DRAFT_SHORTLIST → shortlist_path. SEPPIA_SUFFIX_CORPUS → suffix_corpus_path. SEPPIA_MIN_CONFIDENCE → min_confidence + min_confidence_explicit = true. SEPPIA_DRAFT_TOKENS → max_tokens + max_tokens_explicit = true. SEPPIA_DRAFT_EXPERTS → max_active_experts. SEPPIA_DRAFT_PROFILE → expert_profile_path.
- SEPPIA_PROMPT_SKIP → allow_prompt_skip (parse_env_bool).
- SEPPIA_DFLASH2_VOCAB → vocab_override = max(0, number). SEPPIA_DFLASH2_HOST_CODEBOOKS → "auto" → reset(), иначе bool. SEPPIA_DFLASH2_SUFFIX → has_dflash2_suffix.
- SEPPIA_EMBED_HOST → "auto" → is_embed_host.reset(), иначе bool.
- SEPPIA_VISION → auto/resident/dynamic/bool → vision_preference. SEPPIA_VISION_RESIDENT → prefer_vision_resident.
- SEPPIA_VRAM_BUDGET → vram_budget_bytes = parse_vram_budget. SEPPIA_VRAM_RESERVE_MIB → vram_reserve_bytes = parse_vram_reserve. SEPPIA_VRAM_RESERVE → parse_unit_bytes(allow_off = true, max = k_max_vram).
- SEPPIA_MOE_HOST_MB → moe_host_bytes = parse_moe_host. SEPPIA_MOE_HOST_BUDGET → parse_unit_auto_off_bytes.
- SEPPIA_SPILL_MODE → named k_spill_mode_names. SEPPIA_LM_HEAD_Q6 → lm_head_q6. SEPPIA_PEER_GPUS → parse_peer_gpus. SEPPIA_VERIFY_PACK → verify_pack.
- SEPPIA_LAYER_POLICY → validate_overrides_syntax + layer_policy_spec. SEPPIA_QUANT_OVERRIDE_DIR → weight_overrides.quant_override_dir.
- SEPPIA_ABLATE → edit.ablation_path; SEPPIA_STEER → edit.steer_path; SEPPIA_STEER_SCALE → edit.steer_scale; SEPPIA_CONTROL_VECTOR → append_control_vectors; SEPPIA_CONTROL_VECTOR_LAYER_RANGE → control_layer_start/end.
- SEPPIA_KV_HOST_BUDGET → parse_host_budget(tier). SEPPIA_KV_DISK_DIR → пусто/off → disk_dir.reset() + disk_budget_bytes.reset(); "auto" → default_kv_disk_dir(); иначе path. SEPPIA_KV_DISK_BUDGET → parse_disk_budget. SEPPIA_MIN_PARK_TOKENS → tier.min_park_tokens.
- SEPPIA_CUDA_GRAPHS → use_cuda_graphs; SEPPIA_STRICT_FASTPATH → strict_fastpath; SEPPIA_MULTI_SLOT_SPEC → use_multi_slot_spec; SEPPIA_KV_GROW → kv_grow.
- SEPPIA_KV_POOL_TOKENS → off → reset(), иначе number. SEPPIA_KV_POOL_FLOOR_TOKENS → number. SEPPIA_KV_RESIDENT → parse_kv_resident(kv_resident_mode, kv_resident_tokens).
- SEPPIA_PRUNED_UNEMBED → use_pruned_unembed. SEPPIA_MAX_BATCH → "auto" → 0, иначе number (max_batch_slots). SEPPIA_CHECKPOINT_SLOTS → parse_checkpoint_slots.
- SEPPIA_CACHE_ISOLATION → tier::parse_cache_isolation; иначе invalid_argument "SEPPIA_CACHE_ISOLATION must be global, tenant, or off".
- SEPPIA_ITL_TARGET_MS → itl_target_ms. SEPPIA_KV_IDLE_RECLAIM_MS → kv_idle_reclaim_ms.
- SEPPIA_L2_HINTS → overrides.paths.l2_evict_first; SEPPIA_PDL → paths.pdl; SEPPIA_MOE_MMA → paths.moe_mma.

### void validate_options(const Options& options)
- device_index < 0 → invalid "--device must be non-negative".
- max_batch_slots < 0 || > 64 → "--max-batch must be in [0, 64] (0 = auto)".
- checkpoint_slots задан && (< 0 || > 32) → "--checkpoint-slots must be auto or 0..32".
- itl_target_ms < 0; kv_idle_reclaim_ms < 0 → соответствующие ошибки.
- cache_isolation не global/tenant/off → ошибка.
- vram_budget_bytes > k_max_vram_budget_bytes; vram_reserve_bytes задан && > max; moe_host_bytes задан && > k_max_ram; ple_cache_bytes задан && > k_max_ram.
- vision_path задан && vision_preference == off → "--vision-path cannot be combined with --vision off".
- layer_policy_spec → weights::validate_overrides_syntax.
- peer_gpu_ids: pid < 0 → ошибка; pid == device_index → "must not include primary --device"; дубликат → ошибка.
- plan_reclaim_bytes: card < 0; bytes > k_max_vram; дубликат card.
- kv_resident_mode == fixed: tokens ≤ 0 → ошибка; overrides.kv задан && kv::is_sealed → "cannot be combined with sealed KV format".
- kv_pool_tokens задан && < k_min_ctx_tokens (16) → ошибка. kv_pool_floor_tokens < 0 → ошибка. floor > *kv_pool_tokens → ошибка.
- overrides.ctx задан && !is_uncapped_auto() && tokens < 16 → ошибка. prefill_chunk_tokens задан && ≤ 0 → ошибка.
- overrides.draft || drafter.weight_format_explicit → df = overrides.draft.value_or(weight_format); не int4/int8/bf16 → ошибка.
- drafter.weights_path задан: overrides.drafter == none → "--drafter-path cannot be used with --drafter none"; путь пуст/не существует → ошибка.
- min_confidence не finite || < 0 || > 1 → ошибка. max_tokens < 1 || > 16 → ошибка. max_active_experts != 0 && (< 3 || > 128) → ошибка.
- expert_profile_path задан: не regular file / не открывается / пусто → ошибки; если первый символ '[' или '{' → JSON (nlohmann, parse::json_checked): массив или объект с полем "experts"-массивом; иначе список чисел; иначе текст: пробелы/табы/переводы строки/запятые-разделители, каждый токен = number<int>. ids пусты → ошибка. Каждый id ∈ [0, 128), без дубликатов. ids.size() < max_active_experts > 0 → ошибка.
- tier.min_park_tokens < 0 → ошибка. host_mode == fixed_bytes && (budget == 0 || > k_max_ram) → ошибка. disk_budget_bytes задан && (== 0 || > k_max_disk) → ошибка.
- edit.steer_scale не finite → ошибка. control_vectors: путь пуст / scale не finite → ошибки. control_layer_start/end > 0 && start > end → ошибка.
- loras: путь пуст / strength не finite → ошибки. extra_weights: путь пуст / не существует → ошибки.

### weights::Policy resolve_weight_policy(options, base_dense, is_embed_host, model)
- eff_model = model.num_layers > 0 ? model : ModelConfig::inkling2_mini().
- eff_overrides = options.weight_overrides; layer_policy_spec задан → eff_overrides = weights::parse_overrides(spec, eff_model); quant_override_dir не восстановился → вернуть сохранённый.
- lm_head_q6 && head не задан → head = q6_k.
- return weights::resolve(base_dense, is_embed_host, eff_overrides, eff_model).

### ResolvedOptions resolve_options(options, facts, model)
- validate_options. profile = gpu::pick(facts, options.preset, overrides, model).
- suffix_corpus_path задан && profile.drafter == none → invalid_argument "--suffix-corpus needs a drafter...".
- policy = resolve_weight_policy(options, profile.precision.dense, profile.is_embed_host, model). return {options, profile, policy}.

### optional<path> discover_drafter_path(resolved, detected, has_drafter, has_native_mtp)
- weights_path задан и не пуст → вернуть его. !has_drafter || profile.drafter == none → nullopt.
- fam = find_family(detected.family). requested = overrides.drafter. allow_dflash2 = !requested || requested == dflash2 || hybrid.
- allow_dflash2 → dflash2::discover_checkpoint(model_path, &detected.config, fam ? fam->matches_arch : null) → если есть путь → вернуть.
- allow_sidecar = !has_native_mtp && (!requested || requested ∈ {mtp, dspark, hybrid}) → models::discover_sidecar_drafter(family, model_path) → вернуть если есть.
- Иначе nullopt.

### models::FootprintProbeInput build_footprint_probe_input(resolved, detected, has_drafter)
- has_embedded_mtp = config.has_mtp || num_nextn_predict_layers > 0. drafter_path = discover_drafter_path(...).
- probe_loras = {lora.path, lora.strength} из options.loras.
- return FootprintProbeInput{model_path, vision_path, ple_path, drafter_path, extra_weights, loras, config = detected.config, profile = resolved.profile, has_drafter, use_pruned_unembed, drafter_vocab_override, dense_repack, weight_policy}.

### DrafterResolution resolve_drafter(resolved, detected, draft_settings, has_dflash2_path, has_native_mtp, has_shared_embed, dropped_for_vram)
- requested = overrides.drafter. requested == none → {none, ""}. !requested && profile.drafter == none → {none, "profile none"}. !requested && dropped_for_vram → {none, "insufficient VRAM"}.
- is_neural_drafter(k) = k ∈ {dspark, dflash2, mtp, hybrid}.
- kind = requested.value_or(profile.drafter).
- !requested && kind != none: has_dflash2_path → kind = dflash2. Иначе: fam = find_family; has_path = weights_path задан и не пуст; fam && fam->drafter_for_path && has_path → try path_kind = drafter_for_path(*weights_path) catch runtime_error → none. family_default: path_kind != none → path_kind; иначе fam->caps.default_drafter != none && (!default_drafter_requires_mtp || has_native_mtp) → default_drafter. family_default != none → kind = family_default. Иначе is_neural_drafter(kind) → kind = none; off_reason = has_path ? "unsupported drafter" : "no drafter found".
- kind == dflash2 && has_dflash2_path && draft_settings.has_dflash2_suffix → kind = hybrid.
- suffix_corpus_path задан && kind ∈ {dflash2, dspark, mtp} → kind = hybrid.
- !has_shared_embed && is_neural_drafter(kind) → kind = none; off_reason = "no shared embeddings".
- return {kind, off_reason}.

### gpu::PlanRequest build_plan_request(resolved, has_drafter)
- req.ctx = profile.ctx. is_max_batch_explicit = max_batch_slots > 0; max_batch_slots = explicit ? значение : 64. max_decode_m = has_drafter ? 8 : 1.
- kv_format = profile.precision.kv; is_kv_format_explicit = overrides.kv.has_value(). kv_grow, kv_resident_mode/tokens, kv_pool_tokens/floor_tokens, kv_host_mode, kv_host_budget_bytes из options.
- vram_budget_bytes > 0 → req.vram_budget_bytes. vram_reserve_bytes, moe_host_bytes, spill_mode.
- lm_head_q6 = weight_policy.head == q6_k && (options.lm_head_q6 || profile.precision.dense != q6_k).
- has_dynamic_moe_lora = any_of loras mode == dynamic. is_embed_host = overrides.is_embed_host.
- vision_preference: profile.vision_mode == off → off; иначе overrides.vision_preference != auto_pick → оно; иначе vision_path задан и не пуст → enabled; иначе auto_pick.
- has_drafter; dense_repack; ple_io; ple_cache_bytes; peer_gpu_ids; reclaim_bytes = plan_reclaim_bytes; use_cuda_graphs.
- charge_park_bounce = cache_isolation != off && host_mode != disabled. charge_blas_workspace = true.

### models::RuntimeConfig build_runtime_config(selection, allow_pruned_unembed, enable_multi_shape)
- selection.drafter_measurement_deferred → runtime_error "DFlash2 placement requires a runtime measurement provider".
- selection.sources.revalidate(). cfg.model_path/vision_path/ple_path/drafter_path из resolved.options.
- ple_io = memory_plan.resolved_ple_io != auto_pick ? оно : options.ple_io. ple_cache_bytes.
- loras → cfg.loras {path, strength}. vision_mode = memory_plan.vision_mode.
- vision_mode != off && footprint.vision_bytes → vision_layout = {vision_bytes, vision_dynamic_peak_bytes, precision.vision}.
- is_vision_explicit = (vision_preference ∉ {auto_pick, off}) || vision_path задан и не пуст.
- allow_prompt_skip; model = detected.config; facts; profile; memory_plan.pool.prefill_chunk_tokens > 0 → profile.prefill_chunk_tokens; policy; memory_plan.
- has_user_vram_limit = vram_budget > 0 || vram_reserve.has_value(); has_explicit_vram_reserve. has_user_vram_limit && plan.cards.empty() → invalid_argument "runtime: missing planned VRAM floor".
- vram_floor_bytes = cards.empty() ? 0 : cards[0].vram_floor_bytes.
- is_wddm = plan.is_wddm || facts.is_wddm. raw_steady_floor = vram::steady_floor_bytes(is_wddm, facts.vram_bytes, vram_reserve). steady_vram_floor_bytes = vram_floor > 0 ? min(vram_floor, raw) : raw.
- ctx_tokens = plan.fitted_ctx_tokens > 0 ? оно : (profile.ctx.is_uncapped_auto() ? (model.max_position_embeddings > 0 ? оно : 65536) : profile.ctx.tokens). max_ctx_tokens = cap_ctx_tokens = ctx_tokens.
- use_cuda_graphs; use_pruned_unembed = allow_pruned_unembed; kv_grow = options.kv_grow && vmm_supported && footprint.supports_kv_grow(); enable_spec = has_drafter() || enable_multi_shape; extra_weights; verify_pack.

### Анонимный неймспейс (часть 2)
- **requires_drafter(options)** — overrides.drafter задан и != none || overrides.draft || drafter.weights_path || weight_format_explicit || host_codebooks || max_tokens_explicit || suffix_corpus_path || shortlist_path || max_active_experts > 0 || expert_profile_path || vocab_override > 0 || min_confidence_explicit || tree_mode != auto_pick || tree_nodes > 0.
- **place_dflash2(hw, fp, req, settings, target_vocab, config) → MemoryPlan** — limit = req.context_limit(fp, devices.front().total_vram_bytes). PlacementInput{drafter_path = *settings.weights_path, facts, unembed = fp.drafter.unembed, target_vocab, max_ctx_tokens = limit.tokens, host_codebooks, max_tokens = max_tokens_explicit ? max_tokens : 0, vocab_override}. req.lm_head_q6 && fp.lm_head_q6_bytes > 0 && < fp.lm_head_bytes → input.unembed.format = q6_k (те же rows/cols). fp.drafter.storage = {}. cap = min(limit.tokens, input.full_ring_cap). rejected{}.
  - По format ∈ draft::dflash2_formats(weight_format, weight_format_explicit): input.format = format; choices = hw.measure_drafter(input); пусто → continue; fp.drafter.choices = choices; plan = mem::plan(devices, host, fp, req).
  - limit.mode == auto_fit && config.has_full_attention_layer() && (!plan.is_feasible || fitted < cap) → trial = req; largest_fitting({Interval{16, cap, true}}, [&](tokens) { trial.ctx = {auto_fit, tokens}; по choices: resize_placement(config, choice, tokens); resized = mem::plan(...); resized.is_feasible && resized.fitted == tokens → resized_best = resized, true; иначе false }); best_tokens → plan = resized_best; иначе plan.is_feasible → logic_error "DFlash2: no feasible ring for the fitted context".
  - !plan.is_feasible → rejected.reject_reason пуст → rejected = plan; continue.
  - choice = plan.drafter_placement; !choice || choice->format != format || (host_codebooks && choice->host_codebooks != *input.host_codebooks) → logic_error "DFlash2: selected placement differs from request". return plan.
  - Конец: fp.drafter.choices пуст → rejected.reject_reason = "DFlash2: unsupported <name> layout". return rejected.

### uint64_t PlanHardware::snapshot_id()
- id = k_fnv1a64_offset; mix = hash_combine(id, (uint64)value. По devices: device_id, total_vram_bytes, cuda_free_bytes, has_nvml_free, (has_nvml_free && nvml_free_bytes), vmm_granularity_bytes, supports_p2p_to_primary, supports_nvfp4_gemm, is_unified_memory, is_wddm. mix vmm_supported; host.mem.{total,available,commit_available,reclaimable_ws}_bytes; host.pinned_bytes; pin_limit_bytes; pin_headroom_bytes; page_bytes; has_pin_limit_override; is_windows; is_wddm_host; supports_avx2; usable_physical_cores; platform_pin_budget_bytes.has_value(); (* если задан). return id.

### MemoryPlanResult plan_model_memory(options, detected, hardware, enable_spec)
- hardware.devices.empty() → invalid_argument "plan_model_memory: no devices". primary = devices.front().
- out.detected = move(detected); out.facts = primary.facts; primary.total_vram_bytes > 0 → facts.vram_bytes = оно. out.vmm_supported = hardware.vmm_supported.
- resolved = resolve_options(options, out.facts, model). settings = resolved.options.drafter. settings.max_tokens_explicit ||= (max_tokens != Settings{}.max_tokens).
- out.drafter_required = enable_spec && requires_drafter(resolved.options). wants_drafter = enable_spec && profile.drafter != none.
- probe = build_footprint_probe_input(resolved, out.detected, wants_drafter); probe.facts = out.facts; probe.supports_nvfp4_gemm = primary.supports_nvfp4_gemm; probe.host = hardware.host.
- options.vram_budget_bytes > 0 → cap_safety = vram_reserve ? min_size(reserve, k_min_safety_bytes) : k_min_safety_bytes; probe.vram_budget_bytes = vram::effective_vram_budget(budget, primary.process_used_bytes, cap_safety).
- vision = models::resolve_vision(family, probe). !vision.path: preferences ≠ {auto_pick, off} → invalid_argument "requested vision unavailable: no compatible checkpoint"; иначе profile.vision_mode = off + overrides.vision_preference = off. Иначе: auto_pick && prefer_vision_resident && fam->caps.supports_vision_resident → preference = resident, vision_mode = resident. profile.precision.vision = vision.layout.format.
- !wants_drafter → probe.drafter_path.reset(). settings.weights_path = probe.drafter_path.
- out.sources = Sources::capture(resolved, probe, vision). out.edit = weights::edit::parse(options.edit, model).
- out.has_dflash2_path = weights_path && dflash2::is_dflash2_checkpoint(*path). has_dflash2_path → dflash2_cfg = load_config; probe.drafter_tap_count = cfg->num_taps().
- has_dflash2_path && hardware.measure_drafter → probe.profile.drafter = dflash2; probe.drafter_path.reset().
- measure(with_drafter) лямбда: !with_drafter → probe.has_drafter = false, profile.drafter = none, drafter_path.reset(), drafter_tap_count = 0. fp = models::probe_footprint(detected, probe, vision); fp.static_dense_bytes = add(fp.static_dense_bytes, out.edit.blob.size()); return fp.
- declared = model.has_mtp || num_nextn_predict_layers > 0. may_have_weights = declared || weights_path || !probe.model_path.empty() || !extra_weights.empty() || overrides.drafter.
- out.footprint = measure(wants_drafter && may_have_weights).
- known_source = !model_path.empty() || weights_path.has_value(). native = footprint.drafter.native.
- enable_spec: available = known_source ? native != none : declared. choice = resolve_drafter(resolved, detected, settings, has_dflash2_path, available).
  - safetensors_reason: weights_path && settings.weights_path && !has_dflash2_path && native == none && extension == ".safetensors" → meta = try_read_meta(path); reason = meta ? "directory config.json is not a DFlash2 config (...)" : "safetensors drafter requires sibling config.json (...)".
  - known_source && !has_dflash2_path && choice.uses_native_loader(false): native == none || (requested != hybrid && requested != native) || (choice.kind == hybrid && !family->caps.supports_native_hybrid) → choice = {none, safetensors_reason.value_or("incompatible native weights")}.
  - Иначе safetensors_reason && (choice.kind == none || dflash2) → choice = {none, *safetensors_reason}.
- resolved.profile.drafter = choice.kind. drafter_required && !has_drafter() → off_reason пуст → "drafter disabled"; throw invalid_argument "requested drafter unavailable: <reason>".
- probe.has_drafter && !has_drafter() → footprint = measure(false); settings.weights_path.reset().
- choice.kind == dflash2 && !has_dflash2_path → throw "requested DFlash2 checkpoint unavailable".
- dflash = has_dflash2_path && (choice.kind ∈ {dflash2, hybrid}). has_dflash2_path && !dflash → throw "DFlash2 checkpoint incompatible with requested drafter".
- mtp = choice.kind == mtp || (hybrid && !dflash && family && family->caps.supports_drafter(mtp)). preferred = mtp ? int4 : (profile.precision.dense == bf16 ? bf16 : int8).
- overrides.draft → settings.weight_format = *override, weight_format_explicit = true. Иначе !weight_format_explicit → weight_format = preferred.
- request(with_drafter) лямбда: req = build_plan_request(resolved, with_drafter); req.vram_budget_bytes = gpu::effective_vram_budget(primary, req); req.kv_grow &&= hardware.vmm_supported; req.pressures = hardware.pressures; req.preferred_prefill_tokens = profile.prefill_chunk_tokens; !family → throw "missing runtime geometry". lim_in = PoolLimitsInput{max_slots = batch.max_slots, recommended_max_slots, checkpoint_slots, max_spec_verify_rows = min(batch.max_spec_verify_rows, draft::k_batch_max_verify_rows), requested_max_batch_slots = options.max_batch_slots, requested_checkpoint_slots = options.checkpoint_slots, cache_isolation_enabled = isolation != off, use_multi_slot_spec, hybrid_max_decode_rows = models::k_spill_max_decode_rows, auto_expand_slots = max_batch_slots == 0}.
  - enable_spec && with_drafter && batch.max_spec_verify_rows > 0: choice.kind != suffix → lim_in.max_neural_slots = mtp ? k_mtp_max_neural_slots : footprint.drafter.max_neural_slots; use_drafter_placement_neural_cap = true. choice.kind ∈ {suffix, hybrid} || (dflash2 && has_dflash2_suffix) → lim_in.max_suffix_slots = batch.max_slots.
  - req.pool_limits = gpu::build_pool_limits(lim_in). return req.
- plan& = out.plan. req = request(out.has_drafter()). block_size = 0.
- dflash: config = dflash2_cfg ? *dflash2_cfg : load_config(*weights_path). !dflash2::is_compatible(config, model, family ? matches_arch : null) → invalid_argument "DFlash2 checkpoint incompatible with target model". block_size = config.block_size. out.drafter_measurement_deferred = !hardware.measure_drafter. measure_drafter → plan = place_dflash2(hardware, out.footprint, req, settings, model.vocab_size, config).
- !dflash || !measure_drafter → plan = mem::plan(hardware.devices, hardware.host, out.footprint, req).
- !plan.is_feasible && has_drafter() && !drafter_required → footprint = measure(false); retry = mem::plan(..., request(false)); retry.is_feasible → plan = retry; drafter_dropped_for_vram = !dflash || !measure_drafter || !footprint.drafter.choices.empty(); footprint = move; profile.drafter = none; has_dflash2_path = false; drafter_measurement_deferred = false; weights_path.reset(); choice = {none, dropped ? "insufficient VRAM" : "unsupported drafter layout"}.
- resolved.profile.is_embed_host = plan.is_embed_host; vision_mode = plan.vision_mode; vision_mode != off → options.vision_path = vision.path; profile.precision.kv = plan.resolved_kv_format.
- resolved.weight_policy = resolve_weight_policy(options, profile.precision.dense, plan.is_embed_host, model); weight_policy.dense_fp8_repack = plan.dense_fp8_repack.
- models::validate_family_plan(family, plan, weight_policy, precision.dense).
- out.sources.revalidate(); plan.source_id = sources.id(); plan.snapshot_id = hardware.snapshot_id(); options.vram_budget_bytes → plan.vram_budget_bytes; plan.has_unresolved_costs = drafter_measurement_deferred; plan.mem_bw_gbps = facts.mem_bw_gbps.
- !plan.is_feasible → plan.resident_ratio = 0.0; return out.
- residency = gpu::summarize_residency(plan, num_layers, experts); plan.resident_layers/total_layers/resident_ratio. !enable_spec → return out.
- settings.placement = plan.drafter_placement. placement → reduced_draft_format = weight_format != placement->format; weight_format = placement->format. has_drafter() → profile.precision.draft = weight_format.
- spec = plan_auto_spec(resolved, detected, choice, block_size). settings.max_verify_nodes/initial_mtp_depth = spec.*. plan.spec_plan = SpecPlanSummary{spec.is_auto, choice.kind, max_verify_nodes, initial_mtp_depth, drafter_format, summary_label}. return out.

### DrafterResolution validate_runtime_drafter(selection, has_native_mtp, has_shared_embed)
- choice = {selection.plan.spec_plan->kind, {}}. kind == none || suffix → return choice.
- needs_native = choice.uses_native_loader(selection.has_dflash2_path).
- has_shared_embed && (!needs_native || has_native_mtp || options.drafter.weights_path) → return choice.
- reason = has_shared_embed ? "no native MTP weights" : "no shared embeddings".
- selection.drafter_required → runtime_error "requested drafter: <reason>". return {none, reason}.

### draft::AutoSpecPlan plan_auto_spec(resolved, detected, choice, dflash2_block_size)
- family = find_family(detected.family). settings = resolved.options.drafter.
- in = AutoSpecInput{drafter_kind = choice.kind, has_dflash2_checkpoint = dflash2_block_size > 0, checkpoint_block_size = dflash2_block_size}.
- family → in.max_dflash2_cascade_passes = family->caps.max_dflash2_cascade_passes; in.model_max_verify_nodes = family->caps.max_verify_nodes.
- in.model_max_mtp_depth = detected.config.max_mtp_depth; in.drafter_format = settings.weight_format; in.drafter_kind_explicit = overrides.drafter.has_value(); in.weight_format_explicit; in.max_tokens_explicit; in.explicit_max_tokens = settings.max_tokens; in.off_reason = choice.off_reason.
- return draft::solve_auto_spec_budget(in).

## src/engine/plan.h (98 строк)

`#pragma once`. Неймспейсы seppia::plan и seppia::engine. Зависит от engine/kv_pool.h, models/common/batch.h, seppia/{draft,engine}.h, mem/layout.h. Forward-decl seppia::models::Model.

### Функции (seppia::plan)
- **target_pool(limits: BatchSpec, draft: SlotCaps, layout: gpu::MemoryPlan, options: Options, prefill_chunk_tokens, accepts = function<bool(const PoolConfig&)>{}, prepare_only = false) → models::PoolConfig**.
- **bind_pool(runtime: Model&, drafter: Drafter*, pool: PoolConfig)**; **validate_bound_pool(runtime, drafter, pool)**.
- **sealkv_checkpoint_tail_pages(kv_fmt, has_checkpoints, page_tokens) constexpr → int noexcept** — !is_sealed || !has_checkpoints || page_tokens ≤ 0 → 0; иначе ceil_div(k_seal_eff_tail_tokens, page_tokens) = (k_seal_eff_tail_tokens + page_tokens − 1) / page_tokens.
- **max_prompt_tokens(admissible_ctx_tokens, reserved_kv_pages, page_tokens, kv_fmt, has_checkpoints) constexpr → int noexcept** — ctx ≤ 1 || pages ≤ 0 || page_tokens ≤ 0 → 0. tail_pages = sealkv_checkpoint_tail_pages; usable_pages = pages > tail ? pages − tail : 0. pool_ctx = usable_pages·page_tokens (int64). usable_ctx = min(ctx, pool_ctx). return usable_ctx > 1 ? usable_ctx − 1 : 0.
- **validate(prompt, max_new_tokens, sampling, max_ctx_tokens, prefill_chunk_tokens, has_vision, vision_grid, supports_logprobs, allow_sliced_vision = false)** — бросает invalid_argument.
- **can_admit(stats: KvPoolStats, page_tokens, unmatched_tokens, headroom_tokens = 256, max_active_kv_ratio = 0.92, active_pending_pages = 0, newly_pinned_pages = 0) → bool noexcept**.
- **slot(max_slots, slot_occupied: span<const bool>) → int32 noexcept**.
- **ChunkInput** — {start_pos = 0, prompt_tokens = 0, prefill_chunk_tokens = 2048, active_decode_slots = 0, itl_target_ms = 0, measured_prefill_tok_s = 0.0, vision_grid, images: span<const PromptImage>, allow_sliced_vision = false}.
- **chunk_tokens(ChunkInput) → int noexcept**; **snap_split_before_images(split_pos, align_tokens, images, vision_grid, allow_sliced_vision = false) → int noexcept**; **should_yield(active_remaining_tokens, waiting_min_tokens, yields_so_far, max_yields = 2) → bool noexcept**; **victim(active_slots: span<const KvSlotSnapshot>) → int32 noexcept**; **resume_penalties(prompt_ids, committed_gen, repeat_last_n) → vector<int32>**.

### Функция (seppia::engine)
- **compute_steady_vram_floor(is_wddm, vram_bytes, explicit_reserve_bytes = nullopt) → size_t noexcept** — обёртка vram::steady_floor_bytes.

## src/engine/plan.cpp (328 строк)

Планирование пула KV, валидация промпта, чанкинг префилла, выбор жертвы preempt. Неймспейс seppia::plan. Зависит от core/math.h, models/common/{model,spec/policy}.h, mem/{solver,layout}.h.

### Анонимный неймспейс
k_default_mixed_itl_ms = 100; k_min_explicit_itl_chunk_tokens = 128; k_min_auto_itl_chunk_tokens = 256; k_cold_start_mixed_chunk_tokens = 512; k_itl_chunk_align_tokens = 128.

### PoolConfig target_pool(limits, caps, layout, options, prefill_chunk_tokens, accepts, prepare_only)
- options.max_batch_slots < 0 → invalid_argument "invalid target pool dimensions".
- pool_limits = gpu::build_pool_limits(PoolLimitsInput{max_slots, recommended_max_slots, checkpoint_slots, max_spec_verify_rows = min(limits.max_spec_verify_rows, draft::k_batch_max_verify_rows), requested_max_batch_slots, requested_checkpoint_slots, cache_isolation_enabled = isolation != off, use_multi_slot_spec, max_neural_slots = caps.max_neural_slots, max_suffix_slots = caps.max_suffix_slots, auto_expand_slots = (bool)accepts && max_batch_slots == 0}).
- return gpu::select_pool(pool_limits, layout, prefill_chunk_tokens, accepts, prepare_only).

### void validate_bound_pool(runtime, drafter, pool)
- bound = runtime.batch_spec(); draft = drafter ? drafter->slot_caps() : SlotCaps{}; chunk = runtime.effective_prefill_chunk_tokens().
- Любое из: bound.max_slots != pool.max_slots; bound.max_kv_pages != pool.reserved_kv_pages; bound.mapped_kv_pages != pool.initial_kv_pages; bound.checkpoint_slots != pool.checkpoint_slots; bound.max_spec_verify_rows < pool.max_spec_verify_rows; draft.max_neural_slots < pool.neural_slots; draft.max_suffix_slots < pool.suffix_slots; (chunk && chunk < pool.prefill_chunk_tokens) → logic_error "bound capacity differs from selected pool: slots=.../... reserved_kv=.../... mapped_kv=.../... ckpt=.../... verify_rows=.../... neural=.../... suffix=.../... chunk=.../...".

### void bind_pool(runtime, drafter, pool)
- limits = runtime.batch_spec(); reason = models::validate_batch_spec(limits) → invalid_argument(reason).
- draft = drafter ? slot_caps() : {}.
- Любое из: pool.max_slots < 1 || > limits.max_slots; checkpoint_slots < 0 || > limits.checkpoint_slots; max_spec_verify_rows < 0 || > limits.max_spec_verify_rows; neural_slots < 0 || > min(pool.max_slots, draft.max_neural_slots); suffix_slots < 0 || > min(pool.max_slots, draft.max_suffix_slots); ctx_tokens < 1; prefill_chunk_tokens < 1; initial_kv_pages < 1 || > reserved_kv_pages; math::ceil_div(ctx_tokens, limits.page_tokens) != reserved_kv_pages → logic_error "selected pool exceeds owner capacity".
- runtime.init_batch_pool(pool); drafter → drafter->init_slots(pool.neural_slots, pool.suffix_slots, runtime.stream()); validate_bound_pool(runtime, drafter, pool).

### void validate(prompt, max_new_tokens, sampling, max_ctx_tokens, prefill_chunk_tokens, has_vision, vision_grid, supports_logprobs, allow_sliced_vision)
- prompt.ids пуст → "prompt is empty". max_new_tokens < 0 → ошибка. prompt_tokens ≥ max_ctx_tokens → "prompt of N tokens does not fit max_ctx M".
- !isfinite(temperature) || < 0 → "temperature must be finite and >= 0". !isfinite(top_p) || ≤ 0 || > 1 → "top_p must be in (0, 1]". !isfinite(min_p) || < 0 || > 1 → "min_p must be in [0, 1]".
- sampling.logprobs && !supports_logprobs → "logprobs is not supported by this model".
- !images.empty() && !has_vision → "prompt has images but vision is disabled".
- По images: !rgb || height ≤ 0 || width ≤ 0 || rgb->size() != height·width·3 → "invalid prompt image dimensions". img_toks = vision_grid.tokens(h, w); ≤ 0 → "invalid prompt image token count". !allow_sliced_vision && prefill_chunk > 0 && img_toks > prefill_chunk → "single prompt image exceeds prefill_chunk_tokens". img.token_pos < prev_end || token_pos + img_toks > prompt_tokens → "prompt images overlap or out of bounds". prev_end = token_pos + img_toks; total_img_tokens += img_toks.
- negative_count = количество id < 0 в prompt.ids. covered = (negative_count == total_img_tokens). По images:covered && k < img_toks → covered = ids[token_pos + k] < 0. !covered → "negative token ids do not match prompt image spans".

### bool can_admit(stats, page_tokens, unmatched_tokens, headroom_tokens = 256, max_active_kv_ratio = 0.92, active_pending_pages = 0, newly_pinned_pages = 0) noexcept
- stats.active_slots ≥ stats.max_slots || page_tokens ≤ 0 → false.
- pending_pages = max(0, active_pending_pages); pin_pages = max(0, newly_pinned_pages); unmatched_clamped = max(0, unmatched_tokens); headroom_clamped = max(0, headroom_tokens) (int64).
- incoming_pages = ceil_div(unmatched_clamped, page_tokens). need_pages = pending + pin + ceil_div(unmatched + headroom, page_tokens). avail_pages = free_pages + evictable_unpinned_pages() (int64). avail < need → false.
- active_slots > 0 && mapped_pages > 0: projected_active_pages = active_pages + pending + pin + incoming; ratio = projected / mapped; ratio ≥ max_active_kv_ratio → false. return true.

### int32 slot(max_slots, slot_occupied) noexcept
- n = min(max_slots, occupied.size()). Первый !occupied[i] → i. Иначе −1.

### int chunk_tokens(ChunkInput in) noexcept
- rem = prompt_tokens − start_pos; ≤ 0 → 0. base_cap = max(1, prefill_chunk_tokens). cap = base_cap.
- active_decode_slots ≥ 1: eff_itl = itl_target > 0 ? itl_target : 100. min_chunk = itl_target > 0 ? 128 : 256. isfinite(measured_prefill_tok_s) && > 0 → raw_d = eff_itl·measured/1000; raw = isfinite(raw_d) ? clamp(raw_d, 0, base_cap) : base_cap; aligned = (raw/128)·128; cap = clamp(aligned, min(min_chunk, base_cap), base_cap). Иначе cap = min(base_cap, 512).
- end = min(prompt_tokens, start_pos + cap). По images: img_toks = grid.tokens(h, w); ≤ 0 → continue. img_start = token_pos; img_end = img_start + img_toks. img_start < end < img_end → (allow_sliced_vision && img_toks ≤ cap) → (img_start > start_pos ? end = img_start : end = min(prompt_tokens, img_end)); иначе (без slicing) img_start > start_pos → end = img_start; иначе end = min(prompt_tokens, img_end). break.
- return max(1, end − start_pos).

### int snap_split_before_images(split_pos, align_tokens, images, vision_grid, allow_sliced_vision) noexcept
- align ≤ 0 || split_pos ≤ 0 → 0. snapped = (split_pos/align)·align. allow_sliced_vision || images пусты || snapped ≤ 0 → snapped.
- Цикл: adjusted = false; по images: img_toks ≤ 0 → continue; img_start/img_end; img_start < snapped < img_end → snapped = img_start > 0 ? (img_start/align)·align : 0; adjusted = true; break. !adjusted || snapped ≤ 0 → break. return snapped.

### bool should_yield(active_remaining_tokens, waiting_min_tokens, yields_so_far, max_yields = 2) noexcept
- yields_so_far ≥ max_yields → false. active_remaining ≤ 0 || waiting_min ≤ 0 → false. return waiting_min·2 < active_remaining.

### int32 victim(active_slots: span<const KvSlotSnapshot>) noexcept
- size ≤ 1 → −1. newest_slot = −1, newest_order = 0; по s: newest_slot < 0 || s.admit_order > newest_order → newest = s. return newest_slot (самый свежий admit_order).

### vector<int32> resume_penalties(prompt_ids, committed_gen, repeat_last_n)
- repeat_last_n == −1 → out = prompt_ids + committed_gen (полная история).
- == 0 → out = committed_gen.
- > 0 → keep = min(committed.size(), repeat_last_n); out = последние keep токенов committed_gen.
- < −1 → пустой out (не обрабатывается ни одной ветровкой).

### std::size_t seppia::engine::compute_steady_vram_floor(is_wddm, vram_bytes, explicit_reserve_bytes) noexcept
- return vram::steady_floor_bytes(is_wddm, vram_bytes, explicit_reserve_bytes).

## src/engine/scheduler.h (222 строки)

`#pragma once`. Неймспейс seppia. Зависит от seppia/engine.h, STL (array/atomic/chrono/condition_variable/cstdint/deque/functional/memory/mutex/optional/span/string/string_view/thread/unordered_set/vector).

### Типы
- using Clock = std::chrono::steady_clock.
- **JobBatch** — {vector<int32> tokens; vector<TokenLogprob> logprobs; optional<string> failure; int failure_status = 500; bool end = false}. empty() → tokens.empty() && logprobs.empty() && !failure && !end.
- **JobSpec** — {prompt_ids; images; array<int,4> checkpoint_splits{0,0,0,0}; checkpoint_split_count = 0; tenant_ns = 0; cache_parkable = true; max_new_tokens = 0; sampling{}; request_id; prefix_hash_hex; trace_id; span_id; model_id; cache_prompt = true}.
- **JobSnapshot** — {job_id; request_id; trace_id; model_id; phase; prompt_tokens = 0; reused_tokens = 0; prefill_done = 0; prefill_total = 0; generated_tokens = 0; elapsed_s = 0.0; queue_wait_s = 0.0; tok_s = 0.0; cancel_requested = false}.
- **SchedulerStats** — {waiting = 0; running = 0; max_queue = 0}.

### class Job
- k_max_buffered_tokens = 512 (constexpr size_t).
- ctor Job(JobSpec); ctor Job(vector<int32>&&, int max_new_tokens, Sampling); copy deleted.
- Публичные константные поля: id, request_id, prefix_hash_hex, trace_id, span_id, model_id, prompt_ids, images, checkpoint_splits, checkpoint_split_count, tenant_ns, cache_parkable, max_new_tokens, sampling, submitted_at, cache_prompt.
- cancel(reason = client_disconnect) noexcept — reason == none → return; CAS cancel_reason_ 0 → reason (acq_rel/acquire).
- is_cancelled() → cancel_reason_ != 0 (acquire). cancel_reason() → static_cast<CancelReason>. cancel_token() → CancelToken{&cancel_reason_}.
- set_wake_callback(cb); set_completion_sentinel(shared_ptr<void>); release_completion_sentinel() noexcept.
- started_at() → optional<time_point>. reused_tokens()/cache_created_tokens()/prefill_done()/prefill_done_tokens()/prefill_total_tokens()/generated_tokens() — атомарные геттеры (acquire).
- wait_stats() → GenerateStats (блокируется до finished_); try_stats() → optional<GenerateStats>; take(timeout) → JobBatch; try_take() → JobBatch.
- Приватно (friend Scheduler): mark_started(); record_prefill_progress(done, total) noexcept; record_prefill(reused, created); record_generated(count) noexcept; record_stats(stats); push(tokens, logprobs); push_bounded(tokens, logprobs) → bool; fail(message, status = 500); finish(); drain_locked(); snapshot(is_active, now).
- Поля: atomic<uint8> cancel_reason_{0}; atomic<int> reused_tokens_, cache_created_tokens_, prefill_done_tokens_, prefill_total_tokens_, generated_tokens_; atomic<bool> prefill_done_; mutable mutex mu_; mutable cv; wake_cb_; completion_sentinel_; deque<int32> tokens_; deque<TokenLogprob> logprobs_; optional<string> failure_; int failure_status_ = 500; optional<time_point> started_at_, first_token_at_; optional<GenerateStats> stats_; bool end_, finished_.

### class Scheduler
- ctor(Engine& engine, vector<int32> stop_ids, int max_queue); dtor; copy deleted.
- submit(shared_ptr<Job>) → bool; withdraw(job, reason = client_disconnect); cancel_by_id(string_view id, reason = admin_cancel) → bool; in_flight() → vector<JobSnapshot>; set_max_queue(int) noexcept; max_queue() noexcept; stats() → SchedulerStats; close().
- Приватно: worker_loop(); run_job(Job&).
- Поля: Engine& engine_; const vector<int32> stop_list_; const unordered_set<int32> stop_set_; const int max_slots_; atomic<int> max_queue_{0}; mutex close_mu_; mutable mutex mu_; cv; deque<shared_ptr<Job>> waiting_; vector<shared_ptr<Job>> active_; bool closed_; vector<thread> workers_.

## src/engine/scheduler.cpp (641 строка)

Многопоточный scheduler задач генерации поверх Engine. Неймспейс seppia. Зависит от core/log.h, algorithm/chrono/cstdio/exception/functional/iterator/random/span/string/utility.

### Анонимный неймспейс
- **random_hex32()** — thread_local mt19937_64 (random_device ^ random_device<<32); buf[33]; snprintf "%016llx%016llx" двух вызовов rng; return string(buf, 32) — 32 hex-символа.
- **make_simple_spec(prompt_ids&&, max_new_tokens, sampling)** — JobSpec{prompt_ids, max_new_tokens, sampling}.
- **invoke_wake_noexcept(cb)** — !cb → return; try cb() catch exception → log::warn "scheduler wake callback threw: <what>" (если !log::is_zdr(), сам warn обёрнут в try/catch(...)); catch (...) → warn "unknown exception".

### Job
- **Job(JobSpec spec)** — id = "chatcmpl-" + random_hex32(); request_id/prefix_hash_hex/trace_id/span_id/model_id move; prompt_ids/images move; checkpoint_splits copy; checkpoint_split_count = clamp(spec, 0, 4); tenant_ns; cache_parkable; max_new_tokens; sampling move; submitted_at = Clock::now(); cache_prompt.
- **Job(prompt_ids&&, max_new_tokens, sampling)** — делегирует Job(make_simple_spec(...)).
- **set_wake_callback(cb)** — под mu_: finished_ → should_fire = (bool)cb, fire_cb = cb, wake_cb_ = {}; иначе wake_cb_ = cb; should_fire = wake_cb_ && (!tokens_.empty() || !logprobs_.empty() || failure_ || end_ || prefill_done_). Outside lock: invoke_wake_noexcept(fire_cb).
- **set_completion_sentinel(sentinel)** — под mu_: finished_ → drop = sentinel; иначе drop = exchange(completion_sentinel_, sentinel). drop.reset() вне lock.
- **release_completion_sentinel() noexcept** — под mu_: local = move(completion_sentinel_); local.reset().
- **started_at()** — под mu_: return started_at_.
- **wait_stats()** — unique_lock; cv_.wait(finished_). stats_ → *stats_. Иначе fallback GenerateStats{prompt_tokens = prompt_ids.size(), reused_tokens, cache_created_tokens}; is_cancelled() → finish = cancelled. return fallback.
- **try_stats()** — под mu_: !finished_ → nullopt. stats_ → оно. Иначе тот же fallback.
- **drain_locked()** — batch.tokens = tokens_ (assign + clear); batch.logprobs = move(logprobs_) (make_move_iterator + clear); batch.failure = exchange(failure_, nullopt); batch.failure_status = exchange(failure_status_, 500); batch.end = exchange(end_, false).
- **take(timeout)** — unique_lock; cv_.wait_for(timeout, tokens не пуст || logprobs не пуст || failure || end_); return drain_locked().
- **try_take()** — lock_guard; return drain_locked().
- **mark_started()** — под mu_: started_at_ = Clock::now().
- **record_prefill_progress(done, total) noexcept** — prefill_done_tokens_ = max(0, done); prefill_total_tokens_ = max(0, total) (release).
- **record_prefill(reused, created)** — reused_tokens_ = max(0, reused); cache_created_tokens_ = max(0, created); to_prefill = max(0, prompt_ids.size() − max(0, reused)); prefill_total/prefill_done = to_prefill; prefill_done_ = true; cb = wake_cb_ под mu_; cv_.notify_all(); invoke_wake_noexcept(cb).
- **record_generated(count) noexcept** — generated_tokens_ = max(0, count).
- **record_stats(stats)** — под mu_: stats_ = stats; reused_tokens_ = max(0, stats.reused_tokens); cache_created_tokens_ = max(0, stats.cache_created_tokens).
- **push(tokens, logprobs)** — (void)push_bounded(...).
- **push_bounded(tokens, logprobs) → bool** — оба пусты → true. Под mu_: tokens_.size() + tokens.size() > 512 || logprobs_.size() + logprobs.size() > 512 → overflow = true; cancel(client_disconnect); !failure_ → failure_ = "slow_loris_cancel". Иначе: !first_token_at_ && !tokens.empty() → first_token_at_ = now; tokens_.insert; logprobs_.insert(move). cb = wake_cb_. cv_.notify_all(); invoke_wake_noexcept(cb). return !overflow.
- **fail(message, status)** — под mu_: failure_ = message; failure_status_ = status; cb = wake_cb_. notify_all; invoke_wake_noexcept.
- **finish()** — под mu_: end_ = true; finished_ = true; cb = move(wake_cb_). notify_all; invoke_wake_noexcept(cb).
- **snapshot(is_active, now) → JobSnapshot** — job_id/request_id/trace_id/model_id; prompt_tokens; reused/prefill_done/prefill_total/generated — атомы; cancel_requested; elapsed_s = max(0, now − submitted_at). Под mu_: started, first_tok. !is_active → phase = "queued", queue_wait_s = elapsed_s. Иначе queue_wait_s = started ? max(0, started − submitted_at) : 0; phase = prefill_done_ ? "decode" : "prefill"; first_tok && generated > 1 → dec_s = max(1e-6, now − first_tok); tok_s = (generated − 1)/dec_s.

### Scheduler
- **Scheduler(engine, stop_ids, max_queue)** — stop_list_ = move; stop_set_ из stop_list_; max_slots_ = clamp(engine.max_batch_slots(), 1, 64); max_queue_ = max(0, max_queue). workers_.reserve(max_slots_). По max_slots_ потоков worker_loop; исключение → close(); throw.
- **~Scheduler()** — close().
- **submit(job) → bool** — !job → false. Под mu_: cap = max_queue_; in_flight = waiting_.size() + active_.size(); closed_ || in_flight ≥ max_slots_ + cap → false. waiting_.push_back(job). cv_.notify_one(); true.
- **withdraw(job, reason)** — !job → return. job->cancel(reason). Под mu_: find в waiting_ → erase, removed = true. removed → job->finish(); job->release_completion_sentinel().
- **cancel_by_id(id, reason) → bool** — id пуст → false. Под mu_: по active_: j->id == id || (request_id не пуст && == id) → matched_active. Иначе по waiting_: first по id → removed_queued, erase; не найден → второй проход по request_id.
  - matched_active → cancel(reason); true.
  - removed_queued → cancel(reason); try fail("request cancelled by admin") catch(...); finish(); release_completion_sentinel(); true.
  - Иначе false.
- **in_flight() → vector<JobSnapshot>** — под mu_: active_copy, waiting_copy. now = Clock::now(). По active_: snapshot(true, now); по waiting_: snapshot(false, now).
- **set_max_queue(n) noexcept** — max_queue_ = max(0, n) (release).
- **stats()** — под mu_: {waiting_.size(), active_.size(), max_queue_}.
- **close()** — под close_mu_: drained deque; под mu_: closed_ = true; drained.swap(waiting_); по active_: cancel(shutdown). По drained: cancel(shutdown); try fail("server shutting down") catch; finish(); release_completion_sentinel(). cv_.notify_all(). По workers_: join. workers_.clear().
- **worker_loop()** — try: цикл: unique_lock(mu_); cv_.wait(!waiting_.empty() || closed_); closed_ → return. job = waiting_.front(); pop_front; active_.push_back(job). Unlock. try run_job(*job) catch exception → log::error "scheduler worker exception: <what>" (если !is_zdr); job->fail("generation failed: <what>"). catch (...) → fail("generation failed: unknown exception"). Под mu_: find job в active_ → erase. job->finish(); release_completion_sentinel(). Внешний catch exception → log::error "scheduler fatal worker error: <what>"; catch (...) → "unknown".
- **run_job(job)** — log::ScopedContext{request_id, trace_id, span_id, model = model_id}. job.is_cancelled() → return. job.mark_started(). queue_wait_s = duration(started_at().value_or(now) − submitted_at). log::emit("start", "id=<id> prompt=<N>").
  - emitted = 0; batch vector<int32> (reserve 16); lp_batch vector<TokenLogprob>; pending_lp; lp_idx = 0; last_report = now. want_lp = job.sampling.logprobs; want_lp → lp_batch.reserve(16).
  - on_token_logprobs лямбда (want_lp): pending_lp += rows.
  - **on_tokens лямбда(tokens) → bool**: batch.clear(); lp_batch.clear(); reserve при росте. keep_going = true. По tok: job.is_cancelled() → keep_going = false, break. batch.push_back; ++emitted. is_stop = stop_set_.contains(tok). have_lp = want_lp && lp_idx < pending_lp.size() && pending_lp[lp_idx].token_id == tok. is_stop → (have_lp → ++lp_idx); keep_going = false; break. have_lp → lp_batch.push_back(move(pending_lp[lp_idx])); ++lp_idx. emitted ≥ max_new_tokens || is_cancelled → keep_going = false; break.
  - job.record_generated(emitted). !batch.empty() && keep_going && now − last_report ≥ 200ms → last_report = now; log::progress("decode", "id=<id> generated=<N>").
  - want_lp: keep_going → pending_lp.erase(begin, begin + lp_idx); иначе pending_lp.clear(); lp_idx = 0.
  - !batch.empty() && sampling.constraint != null → constraint->commit().
  - !job.push_bounded(batch, lp_batch) → keep_going = false. return keep_going.
  - try: Prompt prompt{prompt_ids, images, checkpoint_splits, checkpoint_split_count, tenant_ns, cache_parkable, cache_prompt}. on_prefill лямбда(reused, created) → job.record_prefill + log::progress("prefilled", "id=<id> reused=<r> created=<c>"). on_prefill_progress(done, total) → job.record_prefill_progress.
  - st = engine_.generate(prompt, max_new_tokens, sampling, stop_list_, on_tokens, cancel_token(), on_prefill, on_token_logprobs, on_prefill_progress). st.queue_wait_s = queue_wait_s. job.record_stats(st). safe_prompt = max(0, st.prompt_tokens); safe_reused = clamp(st.reused_tokens, 0, safe_prompt). log::emit("request", "id=<id> reuse=<name> reused=<r> prefilled=<p−r> generated=<g> prefill_s=<..> decode_s=<..>").
  - catch invalid_argument → log::warn "invalid generation request: <what>"; job.fail(what, 400). catch exception → log::error "generation failed: <what>"; job.fail("generation failed: <what>", 500). catch (...) → job.fail("generation failed: unknown exception", 500).

## src/engine/sources.h (29 строк)

`#pragma once`. Неймспейс seppia. Forward-decl: models::FootprintProbeInput, models::VisionSource, ResolvedOptions.

### class Sources (pimpl)
- **static Sources capture(resolved, probe, vision)** — снимок инвентаря файлов-источников модели.
- **uint64_t id() const noexcept** — хеш инвентаря (0 если пусто).
- **void revalidate() const** — повторный обход источников; расхождение → runtime_error.
- Приватно: struct Inventory (неопределён здесь); shared_ptr<const Inventory> files_.

## src/engine/sources.cpp (123 строки)

Инвентаризация файлов-источников (checkpoint, vision, LoRA, edit-артефакты, drafter) с версионированием и детектом изменений во время старта. Неймспейс seppia. Зависит от weights/io/checkpoint.h, core/{math,os}.h, engine/options.h, algorithm/filesystem/stdexcept/utility/vector.

### Анонимный неймспейс
- namespace fs = std::filesystem.
- **enum class Origin** — {weights, overridden, adapter, file}.
- **struct Input** — {fs::path path; Origin origin}.
- **struct Artifact** — {fs::path path; os::FileVersion version}; operator== default.
- **observe(input, files)** — add(path) лямбда: version = os::file_version(path); !version → runtime_error("<path>: cannot identify source"); files.push_back({path, *version}).
  - Origin::file → add(path); return.
  - Origin::adapter → path = is_directory(input.path) ? input.path/"adapter_model.safetensors" : input.path; add(path); config = path.parent_path()/"adapter_config.json"; is_regular_file → add(config); return.
  - Иначе (weights/overridden): resolved = weights::checkpoint::resolve_model_path(input.path); sources = collect_fingerprint_sources(resolved, origin == overridden). sources.files пуст → runtime_error("<resolved>: no checkpoint files"). По sources.files: add. Затем по именам {"config.json", "params.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "tiktoken.model", "tekken.json", "chat_template.jinja"}: path = find_meta_file(resolved, name); найден && не в sources.files → add.

### struct Sources::Inventory
- {vector<Input> inputs; vector<Artifact> files; uint64_t id = 0}.

### Sources Sources::capture(resolved, probe, vision)
- inventory = make_shared<Inventory>(). add(path, origin) лямбда: !path.empty() → inputs.push_back({path, origin}).
- add(probe.model_path, probe.ple_path ? overridden : weights). По probe.extra_weights: add(path, weights). probe.ple_path → add(*ple_path, weights). vision.path && *vision.path != probe.model_path → add(*vision.path, weights). По probe.loras: add(adapter.path, adapter).
- edit = resolved.options.edit: ablation_path → add(file); steer_path → add(file); control_vectors: add(control.path, file).
- probe.has_drafter: draft.weights_path → add(weights); shortlist_path → add(file); suffix_corpus_path → add(file); expert_profile_path → add(file).
- По inputs: observe(input, files). По files: id = fnv1a64(path_utf8, id); id = hash_combine(id, file.version.fingerprint()).
- Sources{files_ = move(inventory)}.

### uint64_t Sources::id() const noexcept
- files_ ? files_->id : 0.

### void Sources::revalidate() const
- !files_ → return. current; reserve(files_->files.size()). По inputs: observe(input, current).
- [planned, observed] = mismatch(files_->files.begin/end, current.begin/end). planned == end && observed == end → return (инвентарь совпал).
- file = planned == end ? *observed : *planned. throw runtime_error("<path>: source changed during model startup").

## src/engine/validate.h (58 строк)

`#pragma once`. Неймспейс seppia::validate. Forward-decl seppia::models::Model. Зависит от seppia/engine.h, cstdint, memory, span, vector.

### struct BatchVerifyRow
- {int slot = 0; int round = 0; int step_index = 0; vector<float> logits}.

### class LogitsSession
- explicit LogitsSession(const Options& options, bool enable_multi_shape = false); ~LogitsSession() noexcept; copy deleted.
- int max_ctx_tokens() const noexcept; int vocab_size() const noexcept.
- bool supports_verify_width(int width) const noexcept.
- bool supports_batch_verify(int min_slots = 4, int min_verify_rows = 20) const noexcept.
- vector<float> prefill_logits(span<const int32> ids).
- vector<float> decode_logits(int32 token, int pos).
- vector<vector<float>> verify_width_logits(span<const int32> prompt, span<const int32> decode_tokens, int width).
- vector<BatchVerifyRow> verify_batch_rounds_logits(span<const int32> prompt, span<const int32> decode_tokens, int slots = 4, int rows_per_slot = 5, int rounds = 2).
- Приватные поля: device_index_ = 0; unique_ptr<models::Model> runtime_; batch_verify_enabled_ = false; batch_max_slots_ = 1; batch_max_verify_rows_ = 0; page_tokens_ = 16; reserved_kv_pages_ = 0; kv_resident_active_ = false; vector<int32> slot0_pages_.

## src/engine/validate.cpp (404 строки)

Сессия валидации логитов: prefill/decode/verify-width/verify-batch поверх реального runtime. Неймспейс seppia::validate. Зависит от cuda/{check,stream}.h, weights/edit.h, engine/{live,options}.h, models/common/{model,registry}.h, cuda_runtime.h.

### Анонимный неймспейс
k_validate_batch_slots = 4; k_validate_batch_verify_rows = 20.

### LogitsSession::LogitsSession(options, enable_multi_shape)
- device_index_ = options.device_index. cuda::DeviceGuard dev_guard(device_index_).
- plan_opts = options; plan_opts.use_pruned_unembed = false. enable_multi_shape && plan_opts.max_batch_slots < 4 → plan_opts.max_batch_slots = 4.
- selection = plan_engine_memory(plan_opts, false). !is_feasible && enable_multi_shape && max_batch_slots изменён → восстановить options.max_batch_slots; перепланировать.
- !selection.plan.is_feasible → runtime_error "validate::LogitsSession: <reject_reason>".
- #ifdef NDEBUG: cudaDeviceSetLimit(cudaLimitStackSize, 0).
- cfg = make_runtime_config(selection, false, enable_multi_shape). edit_plan = weights::edit::upload(selection.edit, null, cfg.model). runtime_ = models::open_model(cfg, move(edit_plan)).
- spec = runtime_->batch_spec(). pt = spec.page_tokens > 0 ? оно : 16. pages = max(16, ceil_div(fitted_ctx_tokens, pt)). init_pages = (cfg.kv_grow && plan.kv_initial_mapped_pages > 0) ? clamp(kv_initial_mapped_pages, 1, pages) : pages. planned_slots = plan.pool.max_slots > 0 ? оно : 1.
- enable_multi_shape && planned_slots ≥ 4 && spec.max_slots ≥ 4 && spec.max_spec_verify_rows ≥ 20 → PoolConfig{max_slots = 4, reserved_kv_pages = pages, initial_kv_pages = init_pages, checkpoint_slots = 0, max_spec_verify_rows = 20}; runtime_->init_batch_pool; batch_verify_enabled_ = true; batch_max_slots_ = 4; batch_max_verify_rows_ = 20; page_tokens_ = pt; reserved_kv_pages_ = pages.
- Иначе PoolConfig{max_slots = 1, reserved_kv_pages = pages, initial_kv_pages = init_pages}; init_batch_pool; page_tokens_ = pt; reserved_kv_pages_ = pages.
- kv_resident_active_ = plan.uses_kv_resident(). selection.sources.revalidate().

### ~LogitsSession() noexcept
- cuda::NothrowDeviceGuard(dev_guard). runtime_ → cuda::drain_teardown(runtime_->stream()); runtime_.reset().

### int max_ctx_tokens() / vocab_size()
- runtime_->max_ctx_tokens() / runtime_->vocab_size().

### bool supports_verify_width(width) noexcept
- !kv_resident_active_ && runtime_ && runtime_->has_width(width).

### bool supports_batch_verify(min_slots = 4, min_verify_rows = 20) noexcept
- runtime_ && batch_verify_enabled_ && batch_max_slots_ ≥ min_slots && batch_max_verify_rows_ ≥ min_verify_rows.

### vector<float> prefill_logits(ids)
- ids пуст → invalid_argument "empty prompt". ids.size() > max_ctx_tokens → invalid_argument "prompt exceeds max_ctx_tokens".
- DeviceGuard. slot0_pages_.clear(). runtime_->reset_state().
- PrefillRequest req{tokens = ids, images = {}, start_pos = 0, record_taps = false, cancel = {}}.
- kv_resident_active_: num_pages = max(1, ceil(ids.size()/page_tokens_)). runtime_->grow_kv_pages(num_pages) < num_pages → runtime_error "insufficient KV pages". pages[p] = p (0..num_pages−1). set_slot_pages(0, pages). slot0_pages_ = move(pages). req.slot_id = 0; req.page_ids = slot0_pages_; req.total_seq_tokens = ids.size(); req.wants_logits = true.
- res = runtime_->prefill(req, null). out(vocab_size). copy_logits_to_host(res.last_logits_dev, out). return out.

### vector<float> decode_logits(token, pos)
- pos < 0 || pos ≥ max_ctx_tokens → invalid_argument "pos out of range". DeviceGuard.
- kv_resident_active_: need_pages = max(1, ceil((pos+1)/page_tokens_)). need_pages > slot0_pages_.size() → grow_kv_pages(need_pages) < need_pages → runtime_error "insufficient KV pages"; pages[p] = p; set_slot_pages(0, pages); slot0_pages_ = move.
  - SlotInput{slot_id = 0, seq_tokens = pos, token_id = token, offset_rows = 0, draft_tokens = 0, new_page_id = −1, new_logical_page = −1}. SlotSampling{params.temperature = 0, logprobs_top_k = 1}. BatchRequest{bucket_slots = 1, active_slots = 1, total_rows = 1, slots, sampling, allow_graph = true}. res = step_batch(req). res.logits_dev == null → runtime_error "missing batch logits". out(vocab); copy_logits_to_host(res.logits_dev, out). return out.
- Иначе: logits_dev = runtime_->decode_logits(token, pos). out(vocab); copy_logits_to_host(logits_dev, out). return out.

### vector<vector<float>> verify_width_logits(prompt, decode_tokens, width)
- prompt пуст || decode_tokens пуст || width ≤ 0 → invalid_argument "invalid input". !supports_verify_width(width) → runtime_error "unsupported width". prompt.size() + width > max_ctx_tokens → invalid_argument "sequence exceeds max_ctx_tokens".
- DeviceGuard. slot0_pages_.clear(). reset_state().
- PrefillRequest{tokens = prompt, images = {}, start_pos = 0, record_taps = false, cancel = {}, slot_id = 0, page_ids = {}, total_seq_tokens = prompt.size(), wants_logits = false}. (void)prefill(pre_req, null).
- step_tokens(width): step_tokens[i] = decode_tokens[min(i, decode_tokens.size()−1)].
- set_inputs(step_tokens, prompt.size()). logits_dev = run_step(width). null → runtime_error "null logits".
- n_compare = min(width, decode_tokens.size()). stride = logits_row_stride(). vocab. rows.reserve(n_compare). По r: host_row(vocab); copy_logits_to_host(logits_dev + r·stride, host_row); rows.push_back(move). return rows.

### vector<BatchVerifyRow> verify_batch_rounds_logits(prompt, decode_tokens, slots = 4, rows_per_slot = 5, rounds = 2)
- prompt пуст || decode_tokens пуст || slots ≤ 0 || rows_per_slot < 2 || rounds ≤ 0 → invalid_argument "invalid input".
- total_rows = slots·rows_per_slot. !supports_batch_verify(slots, total_rows) → runtime_error "batch verify pool unavailable".
- max_seq_i64 = prompt_len + rounds·rows_per_slot (int64). > max_ctx_tokens → invalid_argument "sequence exceeds max_ctx_tokens".
- pages_per_slot = ceil(max_seq/page_tokens_) + 1. total_pages = slots·pages_per_slot. > reserved_kv_pages_ → runtime_error "insufficient KV pages for batch".
- DeviceGuard. slot0_pages_.clear(). grow_kv_pages(total_pages) < total_pages → runtime_error "insufficient KV pages for batch".
- slot_pages(slots). По b: pages.resize(pages_per_slot); pages[p] = b·pages_per_slot + p. reset_slot(b). set_slot_pages(b, pages). PrefillRequest{tokens = prompt, slot_id = b, page_ids = pages, total_seq_tokens = prompt_len, wants_logits = false, ...}. (void)prefill.
- drafts_per_slot = rows_per_slot − 1. vocab. slot_step(slots, 0). slots_in/sampling_in(slots). draft_ids(slots·drafts_per_slot, 0). out.reserve(slots·decode_len).
- По round ∈ [0, rounds): по b: cur = slot_step[b]; anchor_idx = min(cur, decode_len−1). SlotInput si{slot_id = b, seq_tokens = prompt_len + cur, token_id = decode_tokens[anchor_idx], offset_rows = b·rows_per_slot, draft_tokens = drafts_per_slot, new_page_id = −1, new_logical_page = −1}. SlotSampling ss{temperature = 0, logprobs_top_k = 1}. draft_base = b·drafts_per_slot. По j: tok_idx = min(cur+1+j, decode_len−1); tok = decode_tokens[tok_idx]; round == 0 && rounds > 1 && decode_len ≥ 2 && decode_len ≤ rows_per_slot && j == decode_len−2 → tok = (tok+1) % vocab. draft_ids[draft_base+j] = tok.
  - BatchRequest req{bucket_slots = slots, verify_bucket_rows = total_rows, active_slots = slots, total_rows, slots = slots_in, sampling = sampling_in, draft_token_ids = draft_ids, allow_graph = true}. res = step_batch(req).
  - res.logits_dev == null || logits_row_stride_elems < vocab → runtime_error "missing batch logits".
  - По b: b < slot_errors.size() && slot_errors[b] != none → runtime_error "slot error during batch verify". cur = slot_step[b]. max_valid_row = (round == 0 && rounds > 1 && decode_len ≥ 2 && decode_len ≤ rows_per_slot) ? decode_len−1 : rows_per_slot. По r < max_valid_row: step_idx = cur + r; step_idx ≥ decode_len → break. host_row(vocab); row_off = (b·rows_per_slot + r)·logits_row_stride_elems; copy_logits_to_host(logits_dev + row_off, host_row). out.push_back(BatchVerifyRow{b, round, step_idx, move(host_row)}).
    - accepted = (b < slot_accepted_tokens.size() && slot_accepted_tokens[b] > 0) ? slot_accepted_tokens[b] : 1. slot_step[b] += accepted.
- return out.

## src/image/image.h (98 строк)

`#pragma once`. Неймспейс seppia::image. Зависит от seppia/engine.h, STL.

### Константы
- k_tile_px = 40; k_max_tokens = 10609.

### Структуры
- **Limits** — {max_tokens = 4096; max_side_px = 16384; max_pixels = int64(1) << 25; max_decoded_bytes = 192 MiB; tile_px = k_tile_px; grid: GridSpec{}}.
- **Error : std::runtime_error** — конструкторы наследуются.
- **Image** — {width_px = 0; height_px = 0; source_width_px = 0; source_height_px = 0; tile_px = k_tile_px; grid: GridSpec{}; vector<uint8> rgb; uint64 hash = 0}.
  - dims() [[nodiscard]] noexcept → GridDims: g = grid; g.tile_px = tile_px; g.dims(height_px, width_px).
  - rows()/cols()/tokens() → dims().rows/cols/tokens.

### Функции
- **tokens(height_px, width_px, tile_px = k_tile_px) → int** [[nodiscard]] inline noexcept — GridSpec{.tile_px}.tokens(h, w).
- **tokens(height_px, width_px, const GridSpec&) → int** [[nodiscard]] inline noexcept — grid.tokens(h, w).
- **fit(height_px, width_px, max_tokens, tile_px = k_tile_px) → pair<int,int>** [[nodiscard]]; **fit(h, w, const GridSpec&)**.
- **decode_base64(string_view text) → string** [[nodiscard]].
- **decode(bytes, limits = {}) → Image** [[nodiscard]].
- **decode_data_uri(uri, limits = {}) → Image** [[nodiscard]].
- **reduce(rgb, height_px, width_px, out_height_px, out_width_px) → vector<uint8>** [[nodiscard]].
- **resize_bicubic_opencv(rgb, h, w, out_h, out_w) → vector<float>** [[nodiscard]].
- **hash_pixels(width_px, height_px, rgb) → uint64** [[nodiscard]] noexcept.
- **token_id(hash, index) → int32** [[nodiscard]] noexcept.
- **exif_orientation(bytes) → int** [[nodiscard]] noexcept.

### class DecodeScope
- explicit DecodeScope(size_t limit_bytes) noexcept; ~DecodeScope() noexcept; copy deleted.
- exceeded() const noexcept → bool.
- Приватно: prev_limit_bytes_ = 0; prev_live_bytes_ = 0; prev_exceeded_ = false.

## src/image/image.cpp (532 строки)

Декодирование изображений (WebP/PNG/JPEG/GIF/BMP), EXIF-ориентация, fit/reduce, base64, хеш пикселей. Неймспейс seppia::image. Зависит от core/{math,parse}.h, stb/stb_image.h, webp/{decode,demux}.h.

### Анонимный неймспейс
- k_hash_version = 1; k_hash_gamma = 0x9E3779B97F4A7C15.
- **checked_tokens(grid, h, w)** — count = grid.tokens(h, w); ≤ 0 → Error "image has invalid token grid"; return count.
- **check_dimensions(w, h, raw_channels, limits, is_16bit = false)** — w < 1 || h < 1 → Error "image has no pixels". pixels = w·h (int64). w > max_side_px || h > max_side_px || pixels > max_pixels → Error "...too large...". raw_bpp = clamp(channels, 1, 4)·(is_16bit ? 2 : 1); bytes_per_pixel = raw_bpp + 3. max_decoded_bytes > 0 && pixels > max_decoded_bytes / bytes_per_pixel → Error "...exceeds decoded memory limit...".
- **is_webp(bytes)** — size ≥ 12 && memcmp(data, "RIFF", 4) == 0 && memcmp(data+8, "WEBP", 4) == 0.
- **is_png(bytes)** — size ≥ 8 && сигнатура 89 50 4E 47 0D 0A 1A 0A.
- **read_be32(p)** / **read_le32(p)** — сборка uint32 из 4 байт (big/little endian).
- **parse_tiff_exif_orientation(tiff)** — size < 8 → 1. le = (t[0] == 'I' && t[1] == 'I'); не le && не (M M) → 1. r16/r32 лямбды (le-зависимый порядок байт). ifd = r16(2) == 0x002A ? r32(4) : 0. ifd < 8 || ifd + 2 > tlen → 1. По записям IFD (n = r16(ifd), шаг 12 байт): r16(e) == 0x0112 (Orientation) && r16(e+2) == 3 (SHORT) && r32(e+4) == 1 (count) → r16(e+8) ∈ [1, 8] ? оно : 1. Иначе 1.
- **parse_jpeg_exif_orientation(bytes)** — size < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 → 1. pos = 2: bytes[pos] != 0xFF → 1; пропуск 0xFF; m = bytes[pos++]. m == 0xD9 || 0xDA → 1. (m ∈ [0xD0, 0xD8]) || m == 0x01 → continue (без длины). pos + 2 > size → 1. len = BE16. len < 2 || pos + len > size → 1. m == 0xE1 && len ≥ 16 && memcmp(pos+2, "Exif\0\0", 6) == 0 → parse_tiff_exif_orientation(subspan(pos+8, len−8)). Иначе pos += len. Конец → 1.
- **prescan_png_is_16bit(bytes, limits)** — !is_png → false. pos = 8; total_idat_bytes = 0; max_idat_bytes = max_decoded_bytes > 0 ? max(max_decoded_bytes, 16 MiB) : 192 MiB. Пока pos + 12 ≤ size: len = read_be32; len > 0x7FFFFFFF || len > size − pos − 12 → Error "PNG image has malformed or truncated chunk". type = pos+4. "IHDR" && len ≥ 13 → is_16bit = payload[8] == 16. "IDAT" → len > max_idat || total > max_idat − len → Error "PNG image compressed data exceeds decoded memory limit"; total += len. "IEND" → break. pos += 12 + len. return is_16bit.
- **parse_webp_exif_orientation(bytes)** — !is_webp → 1. pos = 12: fourcc = pos; len = read_le32(pos+4); len > size − pos − 8 → 1. "EXIF" → payload = subspan(pos+8, len); payload.size() ≥ 6 && "Exif\0\0" → payload = subspan(6); return parse_tiff_exif_orientation(payload). advance = 8 + len + (len & 1); advance > size − pos → 1; pos += advance. Конец → 1.
- **parse_png_exif_orientation(bytes)** — !is_png → 1. pos = 8: len = read_be32; len > 0x7FFFFFFF || len > size − pos − 12 → 1. "eXIf" → parse_tiff_exif_orientation(subspan(pos+8, len)). "IEND" → break. pos += 12 + len. Конец → 1.
- **apply_exif_orientation(rgb, width, height, orient)** — orient ≤ 1 || > 8 → return. k_map[9] = {{0,2},{0,2},{1,2},{1,3},{0,3},{2,0},{3,0},{3,1},{2,1}} (индексы [ix, iy] для ориентации 0..8; индекс orient). dw = orient ≥ 5 ? h : w; dh = orient ≥ 5 ? w : h. out(rgb.size()). По (y, x): c[4] = {x, w−1−x, y, h−1−y}; memcpy(out + (c[iy]·dw + c[ix])·3, rgb + (y·w + x)·3, 3). rgb = move(out); width = dw; height = dh.
- **composite_to_rgb(src, w, h, channels, rgb, alpha_bg)** — white_bg = (alpha_bg == white). channels == 3 → memcpy(dst, src, rgb.size()). channels == 1 → по пикселю: dst = {g, g, g}. channels == 2 (YG) → по (y, x): a = src[1]; bg = white ? 255 : (((y>>3) + (x>>3)) & 1) == 0 ? 204 : 153; v = (src[0]·a + bg·(255−a) + 127) / 255; dst = {v, v, v}. Иначе (4 = RGBA) → a = src[3]; bg так же; bg_term = bg·(255−a) + 127; dst[k] = (src[k]·a + bg_term) / 255 для k = 0..2.
- **decode_webp_to_rgb(bytes, limits, width_out, height_out, rgb)** — WebPGetFeatures != VP8_STATUS_OK → Error "image is not a valid WebP file". raw_channels = (has_animation || has_alpha) ? 4 : 3. check_dimensions. rgb.resize(w·h·3).
  - has_animation: WebPAnimDecoderOptionsInit (fail → Error "WebP image could not be decoded"); color_mode = MODE_RGBA; use_threads = 0. WebPAnimDecoderNew + unique_ptr deleter. WebPAnimDecoderGetNext → !decoder || fail → Error. has_alpha → composite_to_rgb(canvas, w, h, 4, ...); иначе по пикселю dst = {canvas[i·4], [+1], [+2]}. return.
  - Иначе: pixels = has_alpha ? WebPDecodeRGBA : WebPDecodeRGB. !pixels → Error. unique_ptr guard WebPFree. decoded_w != width_out || decoded_h != height_out → Error. composite_to_rgb(pixels, w, h, has_alpha ? 4 : 3, ...).
- **decode_stb_to_rgb(bytes, limits, is_16bit, width_out, height_out, rgb)** — BMP top-down fix: size ≥ 26 && "BM": rd32(22) = bi_h (int32); rd32(14) ≥ 40 && bi_h < 0: bi_h == INT32_MIN → Error "image has invalid BMP height"; pos_h = −bi_h (через int64); bmp_copy = bytes; bytes[22..25] = pos_h LE; bytes = bmp_copy; flip_top_down_bmp = true.
  - length = int(bytes.size()). base_budget = max_decoded_bytes > 0 ? оно : 192 MiB. stbi_budget = base_budget + 512 KiB (с защитой от overflow). DecodeScope decode_scope(stbi_budget).
  - !stbi_info_from_memory → decode_scope.exceeded() ? Error "image exceeds decoded memory limit of N bytes" : Error "image is not a supported PNG, JPEG, WebP, GIF or BMP file".
  - check_dimensions(w, h, channels, limits, is_16bit). pixels = stbi_load_from_memory(..., 0). !pixels → exceeded ? budget-Error : Error "image could not be decoded" + stbi_failure_reason(). unique_ptr guard stbi_image_free.
  - channels < 1 || > 4 → Error "image has an unsupported number of channels". check_dimensions ещё раз.
  - flip_top_down_bmp && height > 1 → swap_ranges строк y ↔ height−1−y (row_bytes = width·channels).
  - width_out/height_out; rgb.resize(w·h·3); composite_to_rgb(pixels, w, h, channels, rgb, limits.grid.alpha_bg).

### pair<int,int> fit(height_px, width_px, max_tokens, tile_px)
- GridSpec g{}; g.tile_px = tile_px > 0 ? tile_px : k_tile_px; g.max_tokens = max_tokens; return fit(h, w, g).

### pair<int,int> fit(height_px, width_px, const GridSpec& grid)
- step = grid.tile_px > 0 ? оно : k_tile_px. max_tokens = max(1, grid.max_tokens). eff = grid; eff.tile_px = step.
- checked_tokens(eff, h, w) ≤ max_tokens → return {h, w}.
- usable = max(1, max_tokens − eff.image_extra_tokens). scale = sqrt(usable·step² / (h·w)) (double).
- wide = w ≥ h. orig_longer = wide ? w : h. max_longer = eff.max_side_px > 0 ? min(orig_longer, eff.max_side_px) : orig_longer.
- longer = clamp(orig_longer·scale, 1.0, max_longer) (int). ratio = (wide ? h : w) / orig_longer (double).
- Цикл (--longer): shorter = max(1, lround(longer·ratio)); h = wide ? shorter : longer; w = wide ? longer : shorter; checked_tokens(eff, h, w) ≤ max_tokens || longer == 1 → return {h, w}.

### string decode_base64(text)
- k_table[256] (static constexpr lambda): fill −1; алфавит A–Za–z0–9+/ → индекс 0..63.
- out.reserve(text.size()/4·3 + 3). buffer = 0; bits = 0; symbols = 0; pad_count = 0.
- По символам: пробел/newline/CR/tab → skip. '=' → ++pad_count; > 2 → Error "image data is not valid base64"; continue. v = k_table[c]; v < 0 || pad_count > 0 → Error. buffer = (buffer << 6) | v; bits += 6; ++symbols; bits ≥ 8 → bits −= 8; out.push_back((buffer >> bits) & 0xFF).
- symbols % 4 == 1 → Error. pad_count > 0 && ((symbols + pad_count) % 4 != 0 || symbols == 0) → Error. return out.

### uint64 hash_pixels(width, height, rgb) noexcept
- h = fmix64((uint64(uint32(width)) << 32) | uint32(height)) ^ k_hash_version.
- По 8 байтам: word = memcpy 8 байт; h = fmix64(h + k_hash_gamma + word). Остаток n < 8 → аналогично.
- return fmix64(h ^ uint64(rgb.size())).

### int32 token_id(hash, index) noexcept
- v = fmix64(hash ^ (uint64(uint32(index)) + 1)·k_hash_gamma) >> 33. return int32(−1 − int64(v)) (отрицательные id токенов-изображений).

### int exif_orientation(bytes) noexcept
- is_png → parse_png_exif_orientation. is_webp → parse_webp_exif_orientation. Иначе parse_jpeg_exif_orientation.

### Image decode(bytes, limits)
- bytes пуст → Error "image is empty". size > 0x7FFFFFFF → Error "image is too large".
- is_webp → decode_webp_to_rgb. Иначе is_16bit = prescan_png_is_16bit; decode_stb_to_rgb.
- Image image; apply_exif_orientation(rgb, width, height, exif_orientation(bytes)). source_width/height = width/height.
- eff = limits.grid; eff.tile_px = limits.tile_px > 0 ? оно : (eff.tile_px > 0 ? оно : k_tile_px). cap = clamp(limits.max_tokens, 1, k_max_tokens). eff.max_tokens = eff.max_tokens > 0 ? min(eff.max_tokens, cap) : cap.
- out_height/out_width = height/width. checked_tokens(eff, h, w) > eff.max_tokens → (out_h, out_w) = fit(h, w, eff); снова > max_tokens → Error "image exceeds maximum token limit"; out ≠ orig → rgb = reduce(rgb, h, w, out_h, out_w).
- image.width/height = out; tile_px = eff.tile_px; grid = eff; rgb = move; hash = hash_pixels(w, h, rgb). return image.

### Image decode_data_uri(uri, limits)
- !starts_with_icase(uri, "data:") → Error "only data: URIs are supported for images".
- comma = uri.find(','); npos → Error "image data: URI has no data".
- header = uri[5..comma). Конец header не ";base64" (case-insensitive, marker 7 байт) → Error "image data: URI must be base64-encoded (data:image/png;base64,...)".
- bytes = decode_base64(uri[comma+1..]); return decode(bytes, limits).

## src/image/resize.cpp (172 строки)

Бокс-фильтр reduce (area-averaging) и bicubic-ресайз (катенуарли-Ke a = −0.75, как OpenCV INTER_AREA-эквивалент по весам). Неймспейс seppia::image. Зависит от image/image.h, algorithm/cmath/stdexcept.

### Анонимный неймспейс
- **TapSpan** — {first = 0; offset = 0; count = 0} (диапазон входных пикселей для одного выходного).
- **TapTable** — {vector<TapSpan> spans; vector<float> weights}.
- **build_taps(in_px, out_px) → TapTable** — step = in_px/out_px (double). По o ∈ [0, out_px): lo = o·step; hi = (o+1)·step. first = min(in_px−1, floor(lo)); last = min(in_px−1, max(first, ceil(hi)−1)); offset = weights.size(); count = last − first + 1; spans[o] = {first, offset, count}. По i ∈ [first, last]: w = max(0, min(hi, i+1) − max(lo, i)); weights.push_back(w); sum += w. Нормализация: weights[offset+i] /= sum.

### vector<uint8> reduce(rgb, height_px, width_px, out_height_px, out_width_px)
- Любой из: h < 1 || w < 1 || out_h < 1 || out_w < 1 || out_h > h || out_w > w || rgb.size() != h·w·3 → invalid_argument "image::reduce: bad sizes".
- tx = build_taps(width, out_width); ty = build_taps(height, out_height).
- Промежуточные строки rows(height·out_width·3 float): по y: src = rgb + y·w·3; dst = rows + y·out_w·3; по x: span = x_spans[x]; w = x_weights + span.offset; p = src + span.first·3; r/g/b = Σ w[i]·p[k] (float); dst = {r, g, b}.
- row_elems = out_w·3. out(out_h·row_elems uint8); acc(row_elems float). По y: span = y_spans[y]; w = y_weights + span.offset; fill acc 0; по i < span.count: wi = w[i]; src = rows + (span.first + i)·row_elems; acc[j] += wi·src[j]. По j: dst[j] = uint8(clamp(lround(acc[j]), 0, 255)). return out.

### vector<float> resize_bicubic_opencv(rgb, height_px, width_px, out_height_px, out_width_px)
- bad sizes (h < 1 || w < 1 || out_h < 1 || out_w < 1 || rgb.size() != h·w·3) → invalid_argument "image::resize_bicubic_opencv: bad sizes".
- out_elems = out_h·out_w·3; out(out_elems). h == out_h && w == out_w → out[i] = rgb[i]·(1/255); return.
- **CubicFilter** — {int idx[4]; float w[4]}. build_filters(in_px, out_px): scale = in_px/out_px (double); k_a = −0.75. По i: pos = (i + 0.5)·scale − 0.5 (float); base = floor(pos); x = pos − base; y = 1 − x. idx[j] = clamp(base + j − 1, 0, in_px−1). w[0] = k_a·x·y·y; w[1] = ((k_a+2)·x − (k_a+3))·x·x + 1; w[2] = ((k_a+2)·y − (k_a+3))·y·y + 1; w[3] = 1 − w[0] − w[1] − w[2].
- cols = build_filters(width, out_width); rows = build_filters(height, out_height).
- По row ∈ rows, col ∈ cols: acc[3] = 0; по j ∈ [0,4): row_off = row.idx[j]·width·3; по i ∈ [0,4): p = rgb + row_off + col.idx[i]·3; w = col.w[i]·row.w[j]; acc[k] += p[k]·w. out[dst++] = clamp(acc[k], 0, 255)·(1/255) для k = 0..2. return out.

## src/image/stb_image_impl.cpp (138 строк)

Бюджетный аллокатор для stb_image + единственная реализация stb (PNG/JPEG/GIF/BMP, без stdio/HDR/linear). Неймспейсы seppia::image::detail и seppia::image.

### seppia::image::detail (анонимный неймспейс)
- **StbiAllocHeader** — alignas(max_align_t) {size_t size = 0}; k_stbi_header_bytes = sizeof(StbiAllocHeader).
- **StbiBudgetState** — {limit_bytes = 0; live_bytes = 0; exceeded = false}; thread_local t_stbi_budget.
- **stbi_budget_malloc(sz)** — sz == 0 → 1. sz > max − header → exceeded = true; nullptr. limit > 0 && (sz > limit || live > limit − sz) → exceeded = true; nullptr. hdr = malloc(header + sz); !hdr → nullptr. hdr->size = sz; live += sz; return hdr + 1.
- **stbi_budget_free(ptr)** — nullptr → return. hdr = ptr − 1; sz = hdr->size; live = live ≥ sz ? live − sz : 0; free(hdr).
- **stbi_budget_realloc_sized(ptr, oldsz, newsz)** — !ptr → malloc(newsz). newsz == 0 → free; nullptr. newsz > max − header → exceeded; nullptr. old_sz = hdr->size. limit > 0 && newsz > old_sz: delta = newsz − old_sz; delta > limit || live > limit − delta → exceeded; nullptr. new_hdr = realloc(old_hdr, header + newsz); !new_hdr → nullptr. new_hdr->size = newsz. newsz ≥ old_sz → live += newsz − old_sz; иначе live −= (old_sz − newsz) (с защитой от отрицательного). return new_hdr + 1.

### DecodeScope (seppia::image)
- **DecodeScope(limit_bytes)** — сохраняет prev_limit_bytes_/prev_live_bytes_/prev_exceeded_ из t_stbi_budget; limit = limit_bytes; live = 0; exceeded = false.
- **~DecodeScope()** — восстанавливает три поля.
- **exceeded()** — return t_stbi_budget.exceeded.

### Реализация stb_image (макросы + include)
- STBI_MALLOC → stbi_budget_malloc; STBI_REALLOC_SIZED(p, oldsz, newsz) → stbi_budget_realloc_sized; STBI_FREE → stbi_budget_free.
- STB_IMAGE_IMPLEMENTATION; STBI_ONLY_PNG/JPEG/GIF/BMP; STBI_NO_STDIO; STBI_NO_HDR; STBI_NO_LINEAR; STBI_FAILURE_USERMSG; STBI_MAX_DIMENSIONS = 16384.
- #include <stb/stb_image.h> под подавлением предупреждений: MSVC pragma warning(push, 0); GCC: ignored −Wunused-function, −Wsign-compare, −Wunused-but-set-variable (push/pop diagnostic).

## src/serve/admin.h (214 строк)

`#pragma once`. Неймспейс seppia::serve. Forward-decl: Chat, ServerGate. Зависит от serve/{metrics,openai,reactor,router,routes}.h, STL (atomic/condition_variable/cstddef/cstdint/filesystem/functional/mutex/string/string_view/utility/vector).

### Enum ServerPhase : uint8
- {loading, ready, draining, stopped}. name_of(phase) → "loading"/"ready"/"draining"/"stopped"/"unknown".

### Enum LimitStatus : uint8
- {ok = 0, rate_limited, exceeds_tpm_limit}.

### class RateLimit (token bucket RPM/TPM)
- using ClockFn = std::function<int64_t()>.
- **Check** — {LimitStatus status = ok; bool allowed = true; int retry_after_s = 0}.
- explicit RateLimit(int rpm_limit = 0, int tpm_limit = 0, ClockFn clock_fn = {}).
- set_limits(rpm, tpm) noexcept; set_clock(ClockFn).
- Check try_admit_rpm(); Check try_admit_tpm(int prompt_tokens); Check try_admit(int prompt_tokens); void charge_completion(int completion_tokens) noexcept.
- int rpm_limit() const noexcept; int tpm_limit() const noexcept.
- Приватно: int64_t now_ms_locked() const; void refill_locked(int64_t now_ms) noexcept. Поля: mutable mutex rate_mu_; ClockFn clock_fn_; int rpm_limit_ = 0, tpm_limit_ = 0; double rpm_tokens_ = 0.0, tpm_tokens_ = 0.0; int64_t last_ms_ = 0; bool initialized_ = false.

### bool resolve_lora_path(canonical_lora_dir, request_path, resolved_out, http_status_out, error_out)
Jail-проверка пути LoRA (см. admin.cpp).

### class RequestPin (RAII in-flight pin)
- RequestPin() noexcept = default; explicit RequestPin(ServerGate*) noexcept; ~RequestPin() noexcept { release(); }. Move-only (copy deleted).
- explicit operator bool() → gate_ != null. void release() noexcept.
- Поле: ServerGate* gate_ = null.

### class ServerGate
- explicit ServerGate(ServerPhase initial = ready) noexcept; copy deleted.
- ServerPhase phase() const noexcept (acquire); int in_flight() const noexcept (acquire).
- RequestPin try_admit(ServerPhase* observed_phase = null) noexcept; void release_in_flight() noexcept; void set_ready(bool) noexcept; uint64_t start_drain(Metrics* = null) noexcept; bool resume(Metrics* = null) noexcept; void start_stop(Metrics* = null) noexcept; void set_cancelling() noexcept; void set_stopped() noexcept; void notify_waiters() noexcept; bool wait_drain(uint64_t expected_epoch, double timeout_s, CancelToken cancel = {}) noexcept; void wait_stopped() noexcept.
- Поля: atomic<ServerPhase> phase_{ready}; atomic<int> in_flight_{0}; mutable mutex mu_; condition_variable cv_; uint64_t epoch_ = 0; bool stopping_ = false; bool cancelling_ = false.

### struct AdminConfig
- {filesystem::path canonical_lora_dir; RuntimeLimits initial_limits{}; bool zdr = false}.

### class Admin
- ctor(Admin&, ServerGate& gate, ModelRouter& router, Chat* chat = null, Caches* caches = null, AsyncServer* public_server = null, Metrics* metrics = null, RateLimit* rate_limit = null, AdminConfig config = {}); copy deleted.
- HttpResponse on_request(const HttpRequest&, vector<pair<string,string>> headers, CancelToken cancel = {}).
- RuntimeLimits limits() const.
- Приватные обработчики: on_drain, on_resume, on_cache_flush, on_cache_park, on_model_op(RouteId, ...), on_lora_load, on_lora_unload, on_requests_list, on_request_cancel(string_view id, ...), on_get_limits, on_patch_limits.
- fail(int status, string_view message, headers, RejectReason reason = bad_request, optional<string> param = nullopt); fail_router(const RouterStatus&, string_view fallback_message, headers, int code_override = 0, optional<RejectReason> reason_override = nullopt).
- Поля: ServerGate& gate_; ModelRouter& router_; Chat* chat_ = null; Caches* caches_ = null; AsyncServer* public_server_ = null; Metrics* metrics_ = null; RateLimit* rate_limit_ = null; AdminConfig config_; mutable mutex limits_mu_; RuntimeLimits limits_{}.

## src/serve/admin.cpp (1079 строк)

Admin-эндпоинты (drain/resume/cache flush+park/model ops/LoRA load+unload/requests/limits) + RateLimit token bucket + ServerGate. Неймспейс seppia::serve. Зависит от core/{log,os,json}.h, serve/chat.h.

### Анонимный неймспейс
- k_max_safetensors_header_bytes = 64 MiB; k_max_adapter_config_bytes = 1 MiB; k_max_stacked_adapters = 4.
- **steady_now_ms()** — duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count().
- **is_path_within(base, target)** — покомпонентное сравнение: все компоненты base должны совпадать с префиксом target; target короче → false.
- **retry_after_seconds(deficit, limit_per_min)** — !isfinite || deficit ≤ 0 || limit ≤ 0 → 1. rate_s = limit/60. raw = ceil(deficit / max(rate_s, 1e-9)). !isfinite(raw) || raw ≥ INT_MAX → INT_MAX. return max(1, int(raw)).
- **validate_adapter_config_in_jail(canonical_lora_dir, parent_dir, http_status_out, error_out) → bool** — config_path = parent_dir/"adapter_config.json". symlink_status: ec || not_found → true (конфиг опционален). symlink → 403 "adapter_config.json symlink escapes --lora-dir jail". canonical ec || !is_path_within || !is_regular_file → 403 "escapes --lora-dir jail". file_size ec || > 1 MiB → 400 "exceeds 1 MiB limit". read_text catch → 400 "cannot read". size > 1 MiB || !check_json_depth(raw, 32) → 400 "exceeds size or nesting limit". json_checked<Json>(raw, 32, 1 MiB); !is_object → 400 "must be a JSON object"; catch → 400 "invalid adapter_config.json". Иначе true.
- **parse_optional_timeout_s(body, out, err) → bool** — t = find_non_null(body, "timeout_s"); нет → true. !is_number || is_boolean → "'timeout_s' must be a number". v = get<double>; !isfinite || < 0 || > 300 → "'timeout_s' must be in [0, 300]". out = v; true.
- **sanitize_admin_router_detail(r, zdr, fallback_msg)** — !zdr → r.detail. r.error == load_failed → fallback_msg. Иначе log::sanitize_error_for_log(r.detail).
- **has_safetensors_ext(p) / has_gguf_ext(p)** — iequals_ascii(extension, ".safetensors"/".gguf").
- **validate_gguf_header(path, error_out) → bool** — file_size ec || < 24 → "invalid gguf file: file too small". ifstream binary; не открыт → "cannot open gguf file". header[8]; gcount != 8 || memcmp(header, "GGUF", 4) → "missing GGUF magic". ver = LE32(header[4..7]); < 2 || > 3 → "unsupported GGUF version". true.
- **validate_safetensors_header(path, error_out) → bool** — size < 10 → "file too small".ifstream; не открыт → "cannot open". len_raw[8]; gcount != 8 → "truncated length prefix". header_len = LE64. == 0 || > 64 MiB || 8 + header_len > fsize → "invalid header length". header(header_len, '\0'); read; gcount != header_len → "truncated header". !check_json_depth → "JSON header nesting depth exceeded". json_checked; !is_object → "header is not a JSON object"; catch → "malformed JSON header". true.
- **parse_strict_int(obj, key, lo, hi, dst, err)** — нет ключа → true. !is_number_integer || is_boolean → "'<key>' must be an integer". v = get<int64>; < lo || > hi → "'<key>' out of range [lo, hi]". dst = int(v); true.
- **limits_to_json(RuntimeLimits l)** — {max_queue, max_batch, max_connections, rpm_limit, tpm_limit}.
- **reject_reason_for_status(code)** — 400 → bad_request; 403 → forbidden; 404 → unknown_model; 409 → conflict; 503 → draining; иначе internal_error.
- **parse_admin_body_common(request, allow_empty, zdr, body, model, timeout_s, error)** — !parse_json_object(body, allow_empty, zdr, ...) → false. "model" не строка → "'model' must be a string". model = string. parse_optional_timeout_s.
- **map_router_status(RouterError)** — none → 200; unknown_model → 404; unsupported → 400; busy → 409; queue_full/queue_timeout/server_draining → 503; load_failed → 500; default 500.

### RateLimit (token bucket)
- **ctor(rpm_limit, tpm_limit, clock_fn)** — clock_fn_ = move; rpm_limit_ = max(0, rpm); tpm_limit_ = max(0, tpm); rpm_tokens_ = rpm_limit_; tpm_tokens_ = tpm_limit_.
- **now_ms_locked()** — clock_fn_ ? clock_fn_() : steady_now_ms().
- **refill_locked(now_ms)** — !initialized_ → last_ms_ = now_ms; initialized_ = true; return. now_ms ≤ last_ms_ → return. diff_ms = now − last (uint64); dt_ms = double. last_ms_ = now. rpm_limit_ > 0 → cap = rpm_limit_; rpm_tokens_ = min(cap, rpm_tokens_ + dt_ms·cap/60000). Аналогично tpm.
- **set_limits(rpm, tpm)** — под rate_mu_: лимиты = max(0, ·); токены = лимиты; initialized_ = false.
- **set_clock(clock_fn)** — под mu_: clock_fn_ = move; initialized_ = false.
- **try_admit_rpm() → Check** — под mu_: rpm_limit_ == 0 → {ok, true, 0}. refill(now). rpm_tokens_ < 1.0 → {rate_limited, false, retry_after_seconds(1.0 − tokens, rpm_limit)}. tokens = max(0, tokens − 1); {ok, true, 0}.
- **try_admit_tpm(prompt_tokens) → Check** — tpm_limit_ == 0 || prompt ≤ 0 → {ok, true, 0}. prompt > tpm_limit_ → {exceeds_tpm_limit, false, 0}. refill. need = prompt. tpm_tokens_ < need → {rate_limited, false, retry_after_seconds(need − tokens, tpm_limit)}. tokens = max(0, tokens − need); {ok, true, 0}.
- **try_admit(prompt_tokens) → Check** — оба лимита 0 → {ok, true, 0}. tpm > 0 && prompt > tpm → {exceeds_tpm_limit, false, 0}. refill. need = max(0, prompt). retry_s = 0: rpm > 0 && tokens < 1 → retry_s = max(retry_s, retry_after(1 − tokens, rpm)); tpm > 0 && tokens < need → retry_s = max(retry_s, retry_after(need − tokens, tpm)). retry_s > 0 → {rate_limited, false, retry_s}. Списать: rpm → −1; tpm → −need. {ok, true, 0}.
- **charge_completion(completion_tokens)** — ≤ 0 → return. tpm_limit_ ≤ 0 → return. refill. tpm_tokens_ = max(0, tokens − completion_tokens).
- **rpm_limit()/tpm_limit()** — под mu_: return лимит.

### bool resolve_lora_path(canonical_lora_dir, request_path, resolved_out, http_status_out, error_out)
- canonical_lora_dir пуст → 403 "LoRA admin loading is disabled (configure --lora-dir)"; false.
- request_path пуст || содержит '\0' → 400 "'path' must be a non-empty relative path".
- front == '/' || '\\' || (size ≥ 2 && [1] == ':') → 403 "absolute or drive-prefixed LoRA paths are forbidden".
- rel = path_from_utf8(request_path); is_absolute || has_root_directory || has_root_name → 403 "absolute or rooted LoRA paths are forbidden".
- candidate = canonical_lora_dir / rel. weakly_canonical(candidate, ec): ec || !is_path_within → 403 "LoRA path escapes --lora-dir jail".
- canonical(candidate, ec): ec → 404 "LoRA path not found". !is_path_within → 403 jail.
- is_regular_file(canon):
  - .safetensors → validate_adapter_config_in_jail(dir, canon.parent_path()) (fail → false); validate_safetensors_header (fail → 400); resolved_out = canon; true.
  - .gguf → validate_gguf_header (fail → 400); resolved_out = canon; true.
  - иначе 400 "LoRA file must have .safetensors or .gguf extension".
- is_directory(canon): adapter_file = canon/"adapter_model.safetensors"; canonical → ec → 400 "PEFT directory missing adapter_model.safetensors". !is_path_within || !is_regular_file → 403 "PEFT adapter_model.safetensors escapes jail". validate_adapter_config_in_jail(dir, canon); adapter_canon.parent_path() != canon → validate_adapter_config_in_jail(dir, adapter_canon.parent_path()). validate_safetensors_header (fail → 400). resolved_out = adapter_canon; true.
- Иначе 400 "LoRA path must be a .safetensors/.gguf file or PEFT directory".

### RequestPin / ServerGate
- **RequestPin::release()** — gate_ → gate_->release_in_flight(); gate_ = null.
- **ServerGate::try_admit(observed_phase)** — cur = phase (acquire); != ready → *observed = cur; return {}. in_flight_.fetch_add(1, seq_cst). post = phase (seq_cst); != ready → *observed = post; release_in_flight(); return {}. *observed = ready. return RequestPin(this).
- **release_in_flight()** — rem = fetch_sub(1, acq_rel) − 1; rem ≤ 0 → notify_waiters().
- **set_ready(ready)** — под mu_: cur = phase; draining/stopped → return. next = ready ? ready : loading. cur != next → phase = next (seq_cst); cv_.notify_all().
- **start_drain(metrics)** — под mu_: phase == ready → phase = draining (seq_cst); metrics->set_draining(true); ++epoch_; notify_all. return epoch_.
- **resume(metrics)** — под mu_: stopping_ || phase != draining → false. phase = ready; metrics->set_draining(false); ++epoch_; notify_all. return true.
- **start_stop(metrics)** — под mu_: stopping_ = true; phase = draining; metrics->set_draining(true); ++epoch_; notify_all.
- **set_cancelling()** — под mu_: cancelling_ = true; ++epoch_; notify_all.
- **set_stopped()** — под mu_: phase = stopped; ++epoch_; notify_all.
- **notify_waiters()** — под mu_: cv_.notify_all().
- **wait_drain(expected_epoch, timeout_s, cancel)** — unique_lock. still_draining = in_flight > 0 && epoch_ == expected && !cancelling_ && !cancel.is_requested() && phase == draining. !isfinite(timeout) || ≤ 0 → return still_draining(). deadline = Clock::now() + clamp_timeout_duration(timeout). cv_.wait_until(deadline, !still_draining). return still_draining().
- **wait_stopped()** — unique_lock; cv_.wait(phase == stopped).

### Admin
- **ctor(gate, router, chat, caches, public_server, metrics, rate_limit, config)** — сохраняет ссылки/указатели; limits_ = config.initial_limits; metrics_ → metrics_->set_runtime_limits(limits_).
- **limits()** — под limits_mu_: return limits_.
- **fail(status, message, headers, reason, param)** — metrics_ → record_rejection(reason). return make_json_response(status, error_body(status, message, param), headers).
- **fail_router(status, fallback_message, headers, code_override, reason_override)** — code = code_override > 0 ? оно : map_router_status(status.error). return fail(code, sanitize_admin_router_detail(status, config_.zdr, fallback_message), headers, reason_override.value_or(reject_reason_for_status(code))).
- **on_request(request, headers, cancel)** — error_headers = копия headers. try:
  - matched = match_route(request.path, true, true); !matched.route → fail(404, "no admin route for <method> <path>", headers, not_found).
  - route = *matched.route. max_body = route.max_body_bytes > 0 ? оно : k_admin_route_max_body_bytes. body.size() > max_body → fail(413, "admin request body exceeds 64 KiB limit", payload_too_large).
  - !route_allows_method(route, method, true) → headers += Allow: allow_header_for(route, true, false); fail(405, "method not allowed", bad_request).
  - switch route.id: admin_requests → on_requests_list. admin_limits → PATCH ? on_patch_limits : on_get_limits. admin_drain → on_drain. admin_resume → on_resume. admin_cache_flush → on_cache_flush. admin_cache_park → on_cache_park. admin_models_{load,unload,sleep,wake} → on_model_op(route.id, ...). admin_lora_load → on_lora_load. admin_lora_unload → on_lora_unload. admin_request_cancel → on_request_cancel(matched.param). Прочие RouteId (livez, ready, chat_completions, и т.д.) → fail(404, not_found). По умолчанию — тот же 404.
  - catch exception → fail(500, zdr ? "internal error" : e.what(), error_headers, internal_error). catch (...) → fail(500, "internal error", ...).
- **on_drain(request, headers, cancel)** — parse_admin_body_common(allow_empty = true) → fail(400, error). "wait" не boolean → 400 "'wait' must be a boolean"; wait = bool. timeout_s = opt_timeout.value_or(30.0). epoch = gate_.start_drain(metrics_). timed_out = wait ? gate_.wait_drain(epoch, timeout_s, cancel) : false. current = gate_.phase(); inflight = gate_.in_flight(). return 200 {status: ok, phase: name_of(current), in_flight, timed_out}.
- **on_resume(headers)** — !gate_.resume(metrics_) → fail(409, "cannot resume server in current phase", conflict). return 200 {status: ok, phase}.
- **on_cache_flush(request, headers, cancel)** — parse_admin_body_common(allow_empty = true). "tier" не строка → 400 "'tier' must be a string"; tier_str = lower(trim). mask = tier::parse_tier_mask(tier_str); !mask → fail(400, "invalid tier (expected all, l1, l2, or l3)", bad_request, param "tier"). status = caches_ ? caches_->clear_all(model, *mask, cancel, timeout_s) : router_.clear_caches(...). !status.ok() → fail_router(status, "cache flush failed"). return 200 {status: ok, model: model.empty() ? "all" : model, tier: tier_str}.
- **on_cache_park(request, headers, cancel)** — parse_admin_body_common(allow_empty = true). parked = 0. status = router_.force_park_caches(model, &parked, cancel, timeout_s). !ok → fail_router(status, "cache park failed"). return 200 {status: ok, model, parked}.
- **on_model_op(route_id, request, headers, cancel)** — parse_admin_body_common(allow_empty = true). target пуст → router_.default_model_id(). status = {unsupported, "unsupported model operation"}; route_id == admin_models_load → router_.load(target, cancel); unload → router_.unload(target, cancel, timeout_s); sleep → router_.sleep(target, cancel, timeout_s); wake → router_.wake(target, cancel). !ok → fail_router(status, "model operation failed"). snapshot = router_.find(target); phase_name = snapshot ? name_of(snapshot->phase) : "unknown". return 200 {status: ok, model: target, state: phase_name}.
- **on_lora_load(request, headers, cancel)** — config_.canonical_lora_dir пуст → 403 forbidden. parse_admin_body_common(allow_empty = false). model пуст → default_model_id(). !router_.has_model(model) → 404 unknown_model.
  - id_field = find_non_null("adapter_id"); !is_string || пуст → 400 "'adapter_id' must be a non-empty string". path_field = "path"; !is_string → 400 "'path' must be a string".
  - strength: find_non_null("strength"); задан: !is_number || is_boolean → 400 "'strength' must be a finite number"; strength = get<double>. !isfinite || < −10 || > 10 → 400 "'strength' must be finite and in [-10, 10]".
  - resolve_lora_path(config_.canonical_lora_dir, request_path, resolved, path_status, error) → fail: reject = path_status == 404 ? not_found : reject_reason_for_status(path_status); fail(path_status, error, reject).
  - router_.mutate_loras(model, лямбда, cancel, timeout_s): по loras: existing.id == adapter_id → duplicate = true; {busy, "duplicate adapter_id '<id>'"}. loras.size() ≥ 4 → {unsupported, "maximum of 4 stacked LoRA adapters exceeded"}. Повторный resolve_lora_path (re-verify под локом роутера): fail → revalidate_status = recheck_status; {unsupported, recheck_error}. loras.push_back(LoraAdapterSpec{id, path = rechecked, strength = float, mode = folded}); {none, {}}.
  - !status.ok() → fail_router(status, "LoRA load failed", headers, revalidate_status > 0 ? revalidate_status : (duplicate ? 409 : 0)).
  - return 200 {status: ok, model, adapter_id}.
- **on_lora_unload(request, headers, cancel)** — canonical_lora_dir пуст → 403 forbidden. parse_admin_body_common(allow_empty = false). model пуст → default. !has_model → 404. adapter_id не строка/пуст → 400.
  - mutate_loras: before = loras.size(); erase-remove id == adapter_id; size == before → missing = true; {unknown_model, "unknown adapter_id '<id>'"}; иначе {none, {}}.
  - !ok → fail_router(status, "LoRA unload failed", headers, missing ? 404 : 0, missing ? not_found : nullopt).
  - return 200 {status: ok, model, adapter_id}.
- **on_requests_list(headers)** — requests = array. append_snapshot(s): protocol = chat_ ? chat_->protocol_for_job(s.job_id) : "". push {job_id, request_id, trace_id, model, protocol, phase, prompt_tokens, reused_tokens, prefill_done, prefill_total, generated_tokens, elapsed_s, queue_wait_s, tok_s, cancel_requested}. По router_.in_flight_requests(): append. chat_ → по chat_->pending_requests(): append. return 200 {requests}.
- **on_request_cancel(id, headers)** — cancelled = router_.cancel_request(id, admin_cancel). !cancelled && chat_ → chat_->cancel_pending(id, admin_cancel). !cancelled → 404 "request not found: <id>" not_found. return 200 {status: cancelled, id}.
- **on_get_limits(headers)** — под limits_mu_: return 200 limits_to_json(limits_).
- **on_patch_limits(request, headers)** — parse_json_object(body, allow_empty = false, zdr) → fail(400, error). k_allowed = {max_queue, max_batch, max_connections, rpm_limit, tpm_limit}; неизвестный ключ → fail(400, "unknown limit field: <k>", bad_request, param k).
  - Под limits_mu_: candidate = limits_. max_supported_batch = router_.active_max_batch(). parse_strict_int: max_queue ∈ [0, 4096]; max_connections ∈ [1, 65536]; rpm_limit ∈ [0, 10000000]; tpm_limit ∈ [0, 1000000000] — ошибка → fail(400, error).
  - body.contains("max_batch") → parse_strict_int ∈ [1, max_supported_batch] (ошибка → fail 400 bad_request param max_batch); !router_.set_max_batch_limit(candidate.max_batch) → fail(400, "engine rejected requested max_batch", bad_request, max_batch).
  - candidate.max_queue != limits_.max_queue → router_.set_max_queue. max_connections изменился && public_server_ → set_max_connections. rpm/tpm изменились && rate_limit_ → rate_limit_->set_limits.
  - limits_ = candidate; metrics_ → set_runtime_limits. return 200 limits_to_json(limits_).

## src/serve/anthropic.cpp (587 строк)

Конвертация Anthropic Messages API → внутренний chat-body и обратно (SSE-стрим + non-stride JSON). Неймспейс seppia::serve. Зависит от serve/protocol.h, core/json.h.

### Анонимный неймспейс
- **ensure_anthropic_tool_id(raw, index)** — starts_with "toolu_" → как есть. starts_with "call_" && size > 5 → "toolu_" + substr(5). !empty → "toolu_" + raw. Иначе "toolu_" + to_string(index).
- **check_cache_control(obj, total_breakpoints) → bool** — !is_object → false. "cache_control" нет/null → false. !is_object → BadRequest "'cache_control' must be an object". type != "ephemeral" → BadRequest "unsupported 'cache_control.type': expected 'ephemeral'". ++total_breakpoints; > 4 → BadRequest "at most 4 'cache_control' breakpoints are supported". return true.
- **push_breakpoint(CacheBreakpointPlan* plan, int msg_index)** — plan null || msg_index < 0 → return. Последний индекс == msg_index → return. plan->count < 4 → message_indices[count++] = msg_index.
- **convert_anthropic_user_blocks(blocks, out_messages, total_breakpoints) → bool (has_bp)** — flush_user лямбда: !user_parts.empty() → push {role: user, content: user_parts}; reset.
  - По block: is_string → user_parts.push({type: text, text: block}). !is_object → BadRequest "user content block must be a string or an object". check_cache_control → has_bp.
  - type == "tool_result" → flush_user(); call_id = "tool_use_id"; нет/пуст → BadRequest "tool_result block requires 'tool_use_id'". is_error: есть && не null: !is_boolean → BadRequest "tool_result 'is_error' must be a boolean"; иначе get<bool>. content_it: array → по sub: object && check_cache_control → has_bp. normalized = normalize_tool_content(content ?? null, "messages", false, is_error ? "[Tool Error]\n" : ""). push {role: tool, tool_call_id: *call_id, content: normalized}.
  - type == "image" → user_parts.push(block). type == "text" → text = "text"; нет → BadRequest "text block requires string 'text'"; push {type: text, text}. Иначе → BadRequest "unsupported content block type: <type|<missing>>".
  - flush_user(); return has_bp.
- **convert_anthropic_assistant_blocks(blocks, out_messages, total_breakpoints) → bool** — text/thinkingaccumulate; tool_calls array.
  - is_string → text += string. !is_object → BadRequest "assistant content block must be a string or an object". check_cache_control → has_bp.
  - type == "text" → text += "text" (нет → BadRequest). type == "thinking" → thinking += "thinking" (нет → BadRequest "thinking block requires string 'thinking'"). type == "redacted_thinking" → data обязателен (нет → BadRequest "redacted_thinking block requires string 'data'"); данные не сохраняются.
  - type == "tool_use" → id/name обязательны (нет → BadRequest "tool_use block requires 'id' and 'name'"). input: есть && !null && !is_object → BadRequest "tool_use 'input' must be an object". args = input нет/null ? "{}" : input.dump(). tool_calls.push({id, type: function, function: {name, arguments: args}}).
  - Иначе → BadRequest "unsupported assistant content block type: <type|<missing>>".
  - msg = {role: assistant, content: text}; !thinking.empty() → msg["reasoning_content"] = thinking; !tool_calls.empty() → msg["tool_calls"] = tool_calls. out_messages.push_back(msg). return has_bp.
- **AnthropicInputUsage** — {input_tokens = 0; cache_read_input_tokens = 0; cache_creation_input_tokens = 0}.
- **split_anthropic_input(prompt_tokens, cached_tokens, cache_created_tokens)** — total = max(0, prompt). cache_read = clamp(cached, 0, total). cache_creation = clamp(cache_created, 0, total − cache_read). return {total − cache_read − cache_creation, cache_read, cache_creation}.

### class AnthropicSse (реализация; объявление в protocol.h)
- **AnthropicSse(job_id, model_id, input_tokens)** — сохраняет поля.
- **on_prefill_ready(out, cached_tokens, cache_created_tokens)** — set_cache_usage(...); ensure_started(out, cached, created).
- **set_cache_usage(cached, created) noexcept** — сохраняет.
- **write_delta(out, delta, int)** — ensure_started. delta.reasoning_content не пуст: block != thinking → open_block(thinking, {type: thinking, thinking: "", signature: ""}); emit_delta({type: thinking_delta, thinking}). delta.content не пуст: block != text → open_block(text, {type: text, text: ""}); emit_delta({type: text_delta, text}). delta.tool_call: block != tool || tc.index != active_tool_index_ → active_tool_index_ = tc.index; open_block(tool, {type: tool_use, id: ensure_anthropic_tool_id(tc.id ?? "", tc.index), name: tc.name.value_or(""), input: {}}). !tc.arguments.empty() → emit_delta({type: input_json_delta, partial_json: tc.arguments}).
- **finish(out, finish_reason, stop_sequence, output_tokens, cached_tokens, int, cache_created_tokens)** — ensure_started. !emitted_any_block_ → open_block(text, {type: text, text: ""}). close_block. usage = split_anthropic_input(prompt_tokens_, cached, created). stop_reason = anthropic_stop_reason(finish_reason, stop_sequence.has_value()). emit("message_delta", {delta: {stop_reason, stop_sequence: (stop_reason == "stop_sequence" && stop_sequence) ? *stop_sequence : null}, usage: {input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens}}). emit("message_stop", {}).
- **fail(out, message, int, status)** — close_block; out.append(sse_event_frame("error", anthropic_error_body(status, message))).
- **emit(out, event, payload)** — payload["type"] = event; out.append(sse_event_frame(event, payload)).
- **emit_delta(out, delta)** — emit(out, "content_block_delta", {index: block_index_, delta}).
- **open_block(out, next, content_block)** — close_block; ++block_index_; block_ = next; emitted_any_block_ = true; emit(out, "content_block_start", {index, content_block}).
- **ensure_started(out, cached, created)** — started_ → return. started_ = true. usage = split_anthropic_input(prompt_tokens_, cached, created). emit("message_start", {message: {id: "msg_" + job_id_, type: message, role: assistant, model: model_id_, content: [], stop_reason: null, stop_sequence: null, usage: {input_tokens, output_tokens: 0, cache_read_input_tokens, cache_creation_input_tokens}}}).
- **close_block(out)** — block_ == none → return. emit(out, "content_block_stop", {index: block_index_}); block_ = none.

### Json anthropic_to_chat_body(body, require_max_tokens, cache_plan_out)
- !is_object → BadRequest "request body must be a JSON object". cache_plan_out → CacheBreakpointPlan{}. total_breakpoints = 0.
- out = object. "model" есть && не null → out["model"]. "max_tokens" есть && не null → out["max_tokens"]; иначе require_max_tokens → BadRequest "'max_tokens' is required".
- "metadata" есть && не null: !is_object → BadRequest "'metadata' must be an object". "service_tier" задан → validate_service_tier(*tier).
- "system" задан && не null: array → по block: object && type ∈ {image, image_url, input_image} → BadRequest "image content blocks are not supported in 'system'"; check_cache_control → sys_bp. sys_text = flatten_text_blocks(*sys, "system"); не пуст → messages.push({role: system, content: sys_text}); sys_bp → push_breakpoint(cache_plan_out, messages.size()−1).
- "tools" задан && не null: !is_array → BadRequest "'tools' must be an array". По t: !is_object → BadRequest "each tool entry must be an object". "type" задан && не null: !is_string → BadRequest; != custom/function → BadRequest "unsupported tool type: <t>". check_cache_control → tool_bp. t.contains("function") → mapped.push(t); иначе mapped.push(make_function_tool(t, "input_schema", "tools")). tool_bp → !messages.empty() ? push_breakpoint(последний индекс) : cache_plan_out->has_tools_breakpoint = true. out["tools"] = mapped.
- "messages" нет || !is_array || пуст → BadRequest "'messages' must be a non-empty array". По m: !is_object → BadRequest "each message must be an object". role = string_at(m, "role"); нет → BadRequest "each message must have a string 'role'". msg_bp = check_cache_control(m). content:
  - нет/null → push {role, content: ""}.
  - is_string → push {role, content}.
  - !is_array → BadRequest "'content' must be a string or an array".
  - role == user → convert_anthropic_user_blocks → msg_bp |= has_bp.
  - role == assistant → convert_anthropic_assistant_blocks → msg_bp |= has_bp.
  - иначе: по block check_cache_control → msg_bp |=; push {role, content: flatten_text_blocks(content, "messages")}.
  - msg_bp && !messages.empty() → push_breakpoint(cache_plan_out, messages.size()−1).
- out["messages"] = messages.
- "tool_choice" задан && не null: is_string → out["tool_choice"] = оно. is_object → "disable_parallel_tool_use" задан: !is_boolean → BadRequest; true → out["parallel_tool_calls"] = false. type: "auto" → "auto"; "any" → "required"; "none" → "none"; "tool" → name обязателен (нет/пуст → BadRequest "'tool_choice.name' is required when type is 'tool'"), out["tool_choice"] = make_named_tool_choice(*name); иначе BadRequest "unsupported 'tool_choice.type'". Иначе BadRequest "'tool_choice' must be an object or string".
- "thinking" задан && не null: !is_object → BadRequest. type обязателен (нет → BadRequest "'thinking.type' must be a string"). "disabled": budget_tokens задан → BadRequest "'thinking.budget_tokens' cannot be set when thinking is disabled"; out["enable_thinking"] = false. "enabled"/"adaptive": out["enable_thinking"] = true; budget_tokens задан → out["thinking_budget_tokens"] = оно. Иначе BadRequest "unsupported 'thinking.type': <t>".
- "output_config" задан && не null: !is_object → BadRequest. "effort" задан: !is_string → BadRequest; out["reasoning_effort"] = оно. "format" задан: !is_object → BadRequest "'output_config.format' must be an object"; type обязателен; "json_schema" → schema object обязателен ('output_config.format.schema' must be an object); out["response_format"] = {type: json_schema, json_schema: {name: "output", schema}}. "json_object" → {type: json_object}. Иначе != "text" → BadRequest "unsupported 'output_config.format.type': <t>".
- "stop_sequences" задан: !is_array || не все строки → BadRequest "'stop_sequences' must be an array of strings"; out["stop"] = оно.
- Прямой перенос (если есть && не null): temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repeat_penalty, repetition_penalty, repeat_last_n, seed, stream, cache_prompt.
- return out.

### std::string anthropic_stop_reason(finish_reason, has_stop_sequence)
- finish_reason == "tool_calls" → "tool_use". has_stop_sequence → "stop_sequence". !finish_reason → "end_turn". "length" → "max_tokens". Иначе "end_turn".

### Json anthropic_message_json(id, model_id, result: text::Completion, input_tokens, output_tokens, cached_tokens, cache_created_tokens)
- content = array. !result.reasoning_content.empty() → push {type: thinking, thinking, signature: ""}.
- !content.empty() || (reasoning.empty() && tool_calls.empty()) → push {type: text, text: result.content}.
- tool_idx = 0. По tc ∈ result.tool_calls: parsed_input = object; !tc.arguments.empty() → try json_checked; !is_object → {raw: move(parsed)}; catch → {raw: tc.arguments}. push {type: tool_use, id: ensure_anthropic_tool_id(tc.id, tool_idx++), name: tc.name, input: parsed}.
- u = split_anthropic_input(input_tokens, cached, created). sr = anthropic_stop_reason(result.finish_reason, result.stop_sequence.has_value()).
- return {id: "msg_" + id, type: message, role: assistant, model: model_id, content, stop_reason: sr, stop_sequence: (sr == "stop_sequence" && stop_sequence) ? *stop_sequence : null, usage: {input_tokens: u.input_tokens, output_tokens, cache_read_input_tokens: u.cache_read_input_tokens, cache_creation_input_tokens: u.cache_creation_input_tokens}}.

### Json anthropic_error_body(status, message)
- kind: 400 → invalid_request_error; 401 → authentication_error; 404 → not_found_error; 405 → invalid_request_error; 413 → request_too_large; 429 → rate_limit_error; 503 → overloaded_error; иначе api_error.
- return {type: error, error: {type: kind, message}}.

## src/serve/auth.h (193 строки)

`#pragma once`. Header-only auth-хелперы. Неймспейс seppia::serve. Зависит от core/parse.h, charconv/cstddef/cstdint/string/string_view.

### inline bool keys_match(presented, expected) noexcept
- Constant-time сравнение: volatile diff = (size ==) ? 0 : 1; по i < expected.size(): e = expected[i]; p = i < presented.size() ? presented[i] : e; diff |= (p ^ e). return diff == 0.

### inline std::string_view presented_key(x_api_key, authorization) noexcept
- direct = trim_ascii(x_api_key); не пуст → direct.
- auth = trim_ascii(authorization); !starts_with_icase(auth, "bearer") → {}. rest = auth.substr(7); rest пуст || rest.front() не ' '/'\t' → {}. return trim_ascii(rest).

### inline std::string_view presented_admin_key(x_admin_key, x_api_key, authorization) noexcept
- admin = trim_ascii(x_admin_key); не пуст → admin. Иначе presented_key(x_api_key, authorization).

### inline bool is_loopback_host(host) noexcept
- trimmed = trim_ascii(host); пуст → false. "[...]" → снять скобки. iequals "localhost" || == "::1" || == "0:0:0:0:0:0:0:1" → true.
- starts_with_icase "::ffff:" → substr(7).
- Разбор IPv4: octets = 0, pos = 0; цикл while pos ≤ size: octets ≥ 4 → false. part = до '.' или хвост. part пуст || size > 3 → false. Все символы цифры. from_chars → ec/ptr/val ∈ [0, 255] иначе false. octets == 0 && val != 127 → false (только 127.x.x.x). ++octets. Нет точки → break; pos = dot + 1.
- return octets == 4.

### namespace detail: parse_authority(raw, default_port, host_out, port_out) noexcept
- raw пуст → false. содержит "/?#\\@ \t\r\n" → false.
- '[' → close = find(']'); npos || close ≤ 1 → false. host_part = substr(1, close−1). close+1 < size: raw[close+1] != ':' → false; port_part = substr(close+2); пуст → false.
- Иначе colon = find(':'): найден → второй ':' → false; host_part = до colon; port_part = после; пуст → false. Не найден → host_part = raw.
- host_part пуст → false. port = default_port; port_part не пуст: все цифры; from_chars; ec/ptr/val; port ∈ [1, 65535] иначе false.
- host_out = ascii_lower(host_part) (catch → false). port_out = port. true.

### inline bool is_loopback_host_header(host_hdr) noexcept
- parse_authority(trim(host), 80, host, port) && is_loopback_host(host).

### inline bool is_same_origin_or_absent(origin_hdr, host_hdr) noexcept
- origin = trim(origin_hdr); пуст → true. host = trim(host_hdr); пуст || iequals(origin, "null") → false.
- default_port/origin_auth: "http://" → 80 + substr(7); "https://" → 443 + substr(8); иначе false.
- parse_authority(origin_auth, default_port, origin_host, origin_port) → false. parse_authority(host, default_port, req_host, req_port) → false.
- return origin_host == req_host && origin_port == req_port.

### inline bool has_forbidden_query_key(query) noexcept
- По pair (до '&'): name = до '='. iequals(name, "api_key"/"admin_api_key"/"admin_key"/"key"/"token") → true. Конец → false.

## src/serve/chat.h (195 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от core/string_map.h, engine/scheduler.h, seppia/engine.h, serve/{admin,history,media,metrics,openai,pipeline,protocol,reactor,router,trace}.h, text/chat.h, STL.

### struct ServerOptions
- {max_queue = 4; max_model_len = 0; model_id; sampling{}; images: ImageOptions{}; structured_outputs = true; default_effort; thinking_max_tokens = 0; thinking_answer_reserve_tokens = 0; thinking_loop_ngram_tokens = 0; thinking_close_note = text::k_default_thinking_close_note; thinking_loop_note = text::k_default_thinking_loop_note; api_key; admin_api_key; cache_isolation = global; cors_origin = "*"; zdr = false; initially_ready = true; lazy_models = false; admin_host = "127.0.0.1"; admin_port = 0; separate_admin_listener = false; stats_history_capacity = StatsHistory::k_default_capacity; stats_history_interval_ms = 1000; lora_dir; default_lang = "en"; rpm_limit = 0; tpm_limit = 0; http: AsyncServerOptions{}}.

### struct MultiModelVisionInput
- {initial_has_vision = false; explicit_vision_off = false; use_preset = false}.

### Функции
- **ImageOptions effective_image_options(base, engine)** — см. chat.cpp.
- **bool is_multi_model_vision_enabled(span<const ModelSpec> specs, MultiModelVisionInput) noexcept**.

### class Chat
- ctor(ModelRouter& router, Metrics& metrics, ServerOptions options = {}, StatsHistory* stats_history = null, RateLimit* rate_limit = null); ~Chat(); copy deleted.
- Публичные: const string& model_id() noexcept; int max_model_len() noexcept; bool is_zdr() noexcept; const Zdr& zdr() noexcept; Caches& caches() noexcept (+ const); Json model_card(const ModelSnapshot&); Json models_list_json(); optional<Json> model_card_by_id(string_view id); Json health_json(bool is_ready, bool is_draining); Json live_stats_json();
- string protocol_for_job(string_view job_id); vector<JobSnapshot> pending_requests(); bool cancel_pending(string_view id, CancelReason = admin_cancel); void cancel_all_pending(CancelReason = shutdown) noexcept.
- void submit(HttpRequest, AsyncResponseHandle, ApiProtocol, string request_id, Trace, vector<pair<string,string>> base_headers, string_view presented_api_key, RequestPin pin = {}); void submit_count_tokens(HttpRequest, AsyncResponseHandle, headers, presented_api_key = {}, RequestPin = {}).
- void wait_drained(double timeout_s, const atomic<bool>* abort_wait = null) noexcept; void wake_drain_waiters() noexcept; int active_requests() noexcept (acquire); void stop_pools() noexcept; void close() noexcept.
- Приватные структуры (определены в .cpp): ActivePin, JobKeepalive, PendingCall, PendingSwapEntry, JobSession.
- Приватные методы: reject(handle, protocol, status, reason, message, headers, param = nullopt, retry_after = {}); send_cancelled_if_open(handle, protocol, reason, headers); send_caught_request_error(protocol, handle, base_headers, grammar_param = nullopt); dispatch(request, handle, protocol, request_id, trace, base_headers, presented_api_key, count_tokens_only, pin); enqueue_work(TaskPool&, busy_message, prefetch_media, PendingCall); try_cancel_queued_swap(entry, reason) noexcept; register_job_protocol(job_id, protocol); unregister_job_protocol(job_id); register_pending_swap(entry); unregister_pending_swap(entry) noexcept; record_completed(job, model_id, protocol, stats, output_tokens, first_token_at, finish_str); parse_protocol_request(pin, call, cancel, tenant_ns, out) → bool; run_request(call, pre_acquired_pin = {}, existing_cancel = {}); start_session(pin, request, protocol, handle, request_id, trace, prefix_hash, tenant, base_headers, active_pin).
- Поля: ModelRouter& router_; Metrics& metrics_; StatsHistory* stats_history_ = null; RateLimit* rate_limit_ = null; const string default_model_id_; const int max_model_len_override_; const Sampling sampling_defaults_; const ImageOptions image_options_; const bool structured_outputs_; const string default_effort_; const int thinking_max_tokens_; const int thinking_answer_reserve_tokens_; const int thinking_loop_ngram_tokens_; const string thinking_close_note_; const string thinking_loop_note_; const tier::CacheIsolation cache_isolation_;
- atomic<int> active_requests_{0}; mutable mutex drain_mu_; condition_variable drain_cv_; mutable mutex job_proto_mu_; StringMap<string> job_protocols_; mutable mutex pending_mu_; vector<shared_ptr<PendingSwapEntry>> pending_swaps_; Caches caches_; unique_ptr<TaskPool> swap_pool_/sync_drain_pool_/media_pool_.

## src/serve/chat.cpp (1820 строк)

Оркестрация chat-запросов: диспетчизация, rate limit, media prefetch, SSE/sync-сессии стриминга. Неймспейс seppia::serve. Зависит от core/{log,os,parse}.h.

### Анонимный неймспейс (часть 1)
- k_max_sse_tokens_per_pump = 16; k_max_swap_queue = 256; k_max_media_queue = 64.
- **elapsed_s(d)** — duration<double>(d).count().
- **is_abort_cancel(reason)** — reason != none && reason != stop_sequence.
- **encode_base64(data)** — стандартный base64 (таблица A–Za–z0–9+/), padding '=' по остатку 1/2.
- **visit_remote_https_image_urls(node, fn, depth = 0) → bool** — depth > 32 → true. array → рекурсия по элементам (false прерывает). !object → true. node["type"] строка: "image_url"/"input_image" → node["image_url"]: строка starts_with_icase "https://" → fn(*iu); object с "url"-строкой https → fn(*u); return true. "image" → node["source"] object с type == "url" && url https → fn(*u); return true. "tool_use"/"function_call" → return true (не спускаться). Иначе рекурсия по object-значениям.
- **collect_remote_https_urls(node, out, limit)** — fn: out.size() < limit → push_back(&slot); return out.size() < limit.
- **has_remote_https_image_url(body)** — body["messages"] → visit с fn {found = true; return false}.
- **prefetch_remote_images_before_pin(body, opts, cancel, error_out) → bool** — max_imgs = max(1, opts.max_images). targets: collect из body["messages"] с limit max_imgs+1. targets пусты || > max_imgs → true (лимит изображений проверится позже). deadline = now + max(1, fetch_total_timeout_ms) ms. По target: fetch_remote_image_bytes(url, deadline, cancel, body_bytes, error_out) → false. *slot = "data:application/octet-stream;base64," + encode_base64(body_bytes). return true.

### ImageOptions effective_image_options(base, engine)
- opts = base; opts.enabled &&= engine.has_vision(); !enabled → return opts.
- grid = engine.vision_grid(); opts.limits.grid = grid; opts.limits.tile_px = grid.tile_px.
- !engine.supports_sliced_vision() → chunk_cap = engine.live_stats().prefill_chunk_tokens; > 0 → opts.limits.max_tokens = min(max_tokens, chunk_cap).
- return opts.

### Анонимный неймспейс (часть 2)
- **feed_job_batch(batch, tok_idx, lp_idx, max_tokens, job, parser, metrics, first_token_at, last_token_at, lp_rows, deltas, failure, failure_status, batch_ended)** — deltas.clear(). batch.failure задан → failure/failure_status. aborted = failure || is_abort_cancel(job.cancel_reason()). aborted → (batch.end → batch_ended = true); batch = {}; idx = 0; return.
  - fed = 0; while tok_idx < batch.tokens.size() && fed < max_tokens: tok = tokens[tok_idx++]; ++fed. have_lp = lp_idx < logprobs.size() && logprobs[lp_idx].token_id == tok. parser.finished() → (have_lp → ++lp_idx); continue.
  - now = Clock::now(). !first_token_at → first_token_at = now; metrics.observe_ttft(elapsed(now − job.submitted_at)). Иначе last_token_at → metrics.observe_itl(elapsed(now − *last_token_at)). last_token_at = now.
  - before = parser.num_tokens(). parser.feed(tok, deltas). have_lp && parser.num_tokens() > before → lp_rows.push_back(move(logprobs[lp_idx])). have_lp → ++lp_idx. parser.finished() → job.cancel(stop_sequence).
  - tok_idx ≥ tokens.size(): end = batch.end; batch = {}; idx = 0; end → batch_ended = true. abort_now = failure || is_abort_cancel. !abort_now && (parser.finished() || end) → parser.finish(deltas).
- **protocol_name(ApiProtocol)** — chat_completions/legacy_completions→"completions"/anthropic_messages→"anthropic_messages"/openai_responses→"openai_responses"; default "chat_completions".
- **send_protocol_error(handle, protocol, status, message, headers, param = nullopt, close_conn = false)** — response = make_json_response(status, protocol_error_body(...), headers); close_connection = close_conn; handle.send.
- **parse_model_field(body, err) → optional<string>** — "model" нет → nullopt. !is_string → err = "'model' must be a string", nullopt. Иначе string.
- **log_completion(job, output_tokens, finish, first_token_at, zdr)** — zdr → return. queued_s = elapsed(started_at.value_or(now) − submitted_at). ttft_s = first_token ? elapsed(*first − submitted) : 0. tok_s = (first && output > 1) ? (output−1)/max(elapsed(now−first), 1e−9) : 0. log::emit("chat", "id=... prompt=... completion=... finish=... queued_s=... ttft_s=... tok_s=...").
- **RouterErrMap {int status; RejectReason reason}**; **map_router_err(RouterError)** — none → {200, internal_error}; unknown_model → {404, unknown_model}; server_draining → {503, draining}; queue_full/queue_timeout/busy → {503, server_busy}; unsupported → {400, bad_request}; load_failed → {500, internal_error}; default {500, internal_error}.
- **pick_target_model(router, body, allow_fallback_single, target_out, status_out, reason_out, err_out) → bool** — requested = parse_model_field; err → {400, bad_request, err}. requested задан и не пуст → target = оно. Иначе catalog_size == 1 → default_model_id(). Иначе {400, bad_request, "'model' is required when serving multiple models"}. !router.has_model(target) → allow_fallback_single && catalog_size == 1 → default; иначе {404, unknown_model, "model not found: <t>"}. true.
- **trigger_cancel_reason(shared_ptr<atomic<uint8>>, reason)** — null || none → return. CAS 0 → reason (acq_rel/acquire).
- **attach_disconnect_cancel(handle, on_disconnect_extra = {}) → shared_ptr<atomic<uint8>>** — cancel_reason = make_shared(0). handle.set_disconnect_callback: trigger_cancel_reason(client_disconnect); extra() (catch ...). return cancel_reason.

### is_multi_model_vision_enabled(specs, input) noexcept
- input.explicit_vision_off → false. input.use_preset || input.initial_has_vision → true.
- По spec: overrides.vision_preference == off → continue. has_vision_path = vision_path задан и не пуст. specs.size() > 1 || has_vision_path || preference != auto_pick → true.
- Иначе false.

### struct Chat::ActivePin
- {Chat* chat = null; RequestPin drain_pin}. ctor(chat, pin) → active_requests_.fetch_add(1, acq_rel). dtor → remaining = fetch_sub(1, acq_rel) − 1; remaining ≤ 0 → chat->wake_drain_waiters(); drain_pin.release(). Move-only.

### struct Chat::JobKeepalive
- {ModelPin pin; shared_ptr<ActivePin> active_pin; Chat* chat = null; string job_id}. ctor(pin, active_pin, chat, job_id, protocol) → chat && !job_id.empty() → register_job_protocol(job_id, protocol). dtor → unregister_job_protocol(job_id). Move-only.

### struct Chat::PendingCall
- {HttpRequest request; AsyncResponseHandle handle; ApiProtocol protocol = chat_completions; string request_id; Trace trace{}; vector<pair<string,string>> base_headers; string presented_api_key; Json body; CacheBreakpointPlan cache_plan{}; string target_model; bool count_tokens_only = false; shared_ptr<ActivePin> active_pin}.

### struct Chat::PendingSwapEntry
- {string request_id, trace_id, model_id, protocol; time_point submitted_at = now; shared_ptr<atomic<uint8>> cancel_reason; TaskPool* pool = null; uint64 task_id = 0; AsyncResponseHandle handle; ApiProtocol api_protocol = chat_completions; vector<pair<string,string>> headers; bool tracked = false}.

### Chat::Chat(router, metrics, options, stats_history, rate_limit)
- default_model_id_ = options.model_id.empty() ? router.default_model_id() : move. max_model_len_override_ = options.max_model_len. sampling_defaults_/image_options_/structured_outputs_ из options. default_effort_ = normalize_default_effort(options.default_effort). thinking_* из options. cache_isolation_ = options.cache_isolation.
- caches_(Zdr::make(options.zdr), ImageCacheConfig{.enabled = !options.zdr}, &router, stats_history).
- swap_pool_ = TaskPool(4, "swap", max(k_max_swap_queue, max(1, options.max_queue)·4)). sync_drain_pool_ = TaskPool(2, "sync drain"). media_pool_ = TaskPool(4, "media fetch", k_max_media_queue).
- thinking_max_tokens_ < 0 → invalid_argument "thinking_max_tokens must be >= 0". thinking_answer_reserve_tokens_ < 0 → аналогично. thinking_loop_ngram_tokens_ != 0 && (< k_min || > k_max) → invalid_argument "thinking_loop_ngram_tokens must be 0 or in [8, 128]".
- По router_.list(): metrics_.register_model(snap.id).

### ~Chat() — close().

### Методы Chat
- **try_cancel_queued_swap(entry, reason) → bool noexcept** — !entry || pool == null || task_id == 0 → false. !pool->cancel_queued(task_id) → false. entry->tracked → unregister_pending_swap. try send_cancelled_if_open(handle, api_protocol, reason, headers) catch(...). true.
- **cancel_all_pending(reason)** — под pending_mu_: entries = pending_swaps_. По: trigger_cancel_reason; try_cancel_queued_swap. wake_drain_waiters().
- **stop_pools()** — media_pool_->stop(); swap_pool_->stop(); sync_drain_pool_->stop().
- **close()** — caches_.disable(); cancel_all_pending(shutdown); stop_pools(); под pending_mu_: dropped_entries.swap(pending_swaps_); clear.
- **wake_drain_waiters()** — под drain_mu_: drain_cv_.notify_all().
- **wait_drained(timeout_s, abort_wait)** — timeout ≤ 0 || !isfinite → return. unique_lock(drain_mu_). deadline = now + clamp_timeout_duration(timeout). drain_cv_.wait_until(deadline, active_requests_ ≤ 0 || (abort_wait && abort_wait->load())).
- **max_model_len()** — snap = router_.find(default_model_id_); snap && snap->max_model_len > 0 → оно. Иначе max_model_len_override_.
- **register_job_protocol(job_id, protocol)** — под job_proto_mu_: job_protocols_[job_id] = protocol_name(protocol). **unregister_job_protocol** — erase.
- **register_pending_swap(entry)** — под pending_mu_: push_back. **unregister_pending_swap** — erase-remove.
- **pending_requests() → vector<JobSnapshot>** — под pending_mu_: snap = pending_swaps_. now. По e: JobSnapshot{job_id = request_id, request_id, trace_id, model_id, phase = "queued", elapsed_s = max(0, now − submitted_at), queue_wait_s = elapsed_s, cancel_requested = cancel_reason && load() != 0}.
- **cancel_pending(id, reason) → bool** — id пуст → false. Под pending_mu_: поиск entry->request_id == id → match. !match → false. trigger_cancel_reason; try_cancel_queued_swap. true.
- **protocol_for_job(job_id) → string** — под job_proto_mu_: find → оно. Иначе под pending_mu_: по pending_swaps_: request_id == job_id → entry->protocol. Иначе "".
- **record_completed(job, model_id, protocol, stats, output_tokens, first_token_at, finish_str)** — e2e_s = max(0, now − submitted_at). metrics_.observe_queue_wait(stats.queue_wait_s); observe_e2e(e2e_s). output_tokens > 1 && decode_s > 0 → observe_tpot(decode_s/(output−1)). record_tokens(model_id, prompt_size, reused, output, reuse, reuse_location). record_request(model_id, protocol, stats.finish). finish == cancelled → record_cancellation(model_id, job.cancel_reason()). spec_rate = spec_rounds > 0 ? accepted/rounds : 0. spec_rounds > 0 || draft > 0 → record_spec(model_id, draft, accepted, spec_rate). rate_limit_ && output > 0 → charge_completion(output). stats_history_ → ttft_s = first_token ? max(0, elapsed) : stats.ttft_s; caches_.record_request(make_request_record(job, model_id, protocol_name, stats, output, e2e_s, ttft_s, spec_rate, finish_str)).
- **reject(handle, protocol, status, reason, message, headers, param, retry_after)** — metrics_.record_rejection(reason). !retry_after.empty() → headers += Retry-After. send_protocol_error.
- **send_cancelled_if_open(handle, protocol, reason, headers)** — handle.is_closed() || reason == none || client_disconnect → return. admin_cancel → body = anthropic ? anthropic_error_body(503, "request cancelled by admin") : {error: {message, type: server_error, param: null, code: request_cancelled}}; send 503. Иначе is_timeout = (reason == timeout) → reject(504/503, server_busy/draining, "request timed out"/"server is shutting down").
- **send_caught_request_error(protocol, handle, base_headers, grammar_param)** — throw; catch: RequestCancelled → return. BadRequest → reject(e.status, bad_request, zdr().redact_error(e.what()), headers, e.param). text::ChatError → reject(400, bad_request, redact, headers, e.param). text::GrammarError → reject(400, bad_request, redact, headers, grammar_param). invalid_argument → reject(400, ...). exception → zdr().allows_telemetry_payload() → log::error "completions error: ..."; reject(500, internal_error, redact_internal("internal error: ", e.what()), headers). (...) → reject(500, internal_error, "internal error", headers).
- **sampling_defaults_json(Sampling s)** (анонимный неймспейс) — {temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k: значение или null}.
- **model_card(snapshot)** — {id, object: "model", created, owned_by: "seppia", state: name_of(phase), max_model_len, input_modalities: (image_options_.enabled && snapshot.has_vision) ? ["text", "image"] : ["text"], sampling_defaults}.
- **models_list_json()** — {object: "list", data: [model_card по router_.list()]}.
- **model_card_by_id(id)** — router_.find; nullopt или model_card.
- **health_json(is_ready, is_draining)** — по router_.list(): phase == ready → waiting += queue.waiting; running += queue.running; max_queue = max(max_queue, queue.max_queue). return {status: draining ? "draining" : (ready ? "ok" : "loading"), ok: true, ready: is_ready && !is_draining, model: default_model_id_, waiting, running, max_queue}.
- **live_stats_json()** — found = false; fallback_device = −1. По router_.list(): fallback_device < 0 && !device_indices.empty() → fallback_device = [0]. phase == ready && live.has_value() → live = *snapshot.live; !id.empty() → live.model_id = id; max_ctx ≤ 0 → snapshot.max_model_len; memory_map.tiers пуст → router_.memory_map(id). device_index = device_indices.empty() ? 0 : [0]. out = stats_json(live, snapshot.queue, null, device_index); out["sampling_defaults"] = sampling_defaults_json; found = true; break.
  - !found → out = stats_json(LiveStats{.model_id = default_model_id_}, SchedulerStats{}, null, fallback_device < 0 ? 0 : fallback_device); out["sampling_defaults"] = sampling_defaults_json(sampling_defaults_).
  - zdr().allows_telemetry_payload() → out["image_cache"] = {enabled, entries, bytes, hits, misses, evictions, bypasses}.
  - return out.
- **submit_count_tokens(request, handle, base_headers, presented_api_key, drain_pin)** — dispatch(..., ApiProtocol::anthropic_messages, {}, Trace{}, ..., count_tokens_only = true, ...).
- **submit(...)** — dispatch(..., count_tokens_only = false, ...).

### void Chat::enqueue_work(pool, busy_message, prefetch_media, call)
- task_id = pool.alloc_id(). entry = make_shared<PendingSwapEntry>: request_id, trace_id = trace_id_hex(trace), model_id = target_model, protocol = protocol_name, pool = &pool, task_id, handle, api_protocol, headers = base_headers, tracked = !count_tokens_only.
- weak_entry = weak_ptr(entry). entry->cancel_reason = attach_disconnect_cancel(handle, [this, weak_entry] { locked → try_cancel_queued_swap(locked, client_disconnect) }).
- !count_tokens_only → register_pending_swap(entry).
- submitted = pool.submit(task_id, лямбда [this, prefetch_media, call = move, entry] mutable:
  - PendingScope unreg{this, entry, !count_tokens_only} — dtor: active → unregister_pending_swap.
  - cancel = CancelToken{entry->cancel_reason.get()}. call.handle.is_closed() → return. cancel.is_requested() → send_cancelled_if_open; return.
  - prefetch_media: snapshot = router_.find(target_model). skip_fetch = snapshot && phase == ready && !has_vision. !skip_fetch → fetch_error; !prefetch_remote_images_before_pin(call.body, image_options_, cancel, fetch_error) → handle.is_closed() → return; cancel.is_requested() → send_cancelled_if_open, return; reject(400, bad_request, fetch_error, headers, "messages"), return.
  - run_request(move(call), ModelPin{}, entry->cancel_reason).
- !submitted → fail_untrack → unregister_pending_swap; reject(fail_handle, fail_protocol, 503, server_busy, busy_message, fail_headers, nullopt, "1").

### void Chat::dispatch(request, handle, protocol, request_id, trace, base_headers, presented_api_key, count_tokens_only, drain_pin)
- parse_json_object(request.body, false, caches_.is_zdr(), raw_body, parse_error) → fail: !count_tokens_only && allows_telemetry_payload → log::warn "chat bad JSON: ..."; reject(400, bad_request, parse_error); return. request.body.clear(); shrink_to_fit().
- pick_target_model(router_, raw_body, true, target_model, status, reject_reason, model_error) → fail: reject(status, reason, model_error, headers, "model"); return.
- cache_plan{}; work_body. try:
  - legacy_completions → validate_completions_body_cheap(raw_body); work_body = move(raw_body).
  - anthropic_messages → work_body = anthropic_to_chat_body(raw_body, !count_tokens_only, count_tokens_only ? null : &cache_plan); validate_chat_body_cheap(work_body, structured_outputs_).
  - openai_responses → work_body = responses_to_chat_body(raw_body); validate_chat_body_cheap.
  - иначе → validate_chat_body_cheap(raw_body, structured_outputs_); work_body = move(raw_body).
  - catch (...) → send_caught_request_error(protocol, handle, base_headers); return.
- rate_limit_ → adm = try_admit_rpm(); status != ok → reject(429, rate_limit, "rate limit exceeded", headers, nullopt, to_string(max(1, retry_after_s))); return.
- handle.is_closed() → return.
- needs_remote_fetch = image_options_.enabled && allow_remote_urls && zdr().allows_remote_fetch() && protocol != legacy_completions && has_remote_https_image_url(work_body).
- PendingCall call{request = move, handle = move, protocol, request_id = move, trace, base_headers = move, presented_api_key, body = move(work_body), cache_plan, target_model = move, count_tokens_only, active_pin = make_shared<ActivePin>(this, move(drain_pin))}.
- needs_remote_fetch → enqueue_work(*media_pool_, "server busy: media fetch queue is full", true, move(call)); return.
- ready_acq = router_.try_acquire_ready(target_model). ready_acq.status.ok() → run_request(move(call), move(ready_acq.pin)); return.
- ready_acq.status.error != busy → mapped = map_router_err(error); reject(handle, protocol, mapped.status, mapped.reason, detail, headers, nullopt, mapped.status == 503 ? "1" : ""); return.
- busy_message = count_tokens_only ? "server busy: swap queue is full" : "server busy: model swap queue is full". enqueue_work(*swap_pool_, busy_message, false, move(call)).

### bool Chat::parse_protocol_request(pin, call, cancel, tenant_ns, parsed)
- try: legacy_completions → parsed = parse_completions_request(call.body, pin->fmt, pin->max_model_len, pin->sampling_defaults, pin->engine->supports_prompt_logprobs()); true.
- Иначе: img_opts = effective_image_options(image_options_, *pin->engine); img_opts.allow_remote_urls &&= zdr().allows_remote_fetch(). ParseOptions opts{structured_outputs, check_room = !count_tokens_only, cache_plan = (!count_tokens_only && (cache_plan.count > 0 || has_tools_breakpoint)) ? &call.cache_plan : null, default_effort, cancel, image_cache = caches_.image_cache_for_request(), tenant_ns, cache_prompt_allowed = zdr().allows_cache()}.
- parsed = parse_request(call.body, pin->fmt, pin->max_model_len, pin->sampling_defaults, img_opts, opts).
- cancel.is_requested() → send_cancelled_if_open; false. count_tokens_only → true.
- inner: parsed.response_format.is_constrained() → inner = pin->grammar.create_constraint(parsed.response_format, parsed.prefill_ids); caches_.suppress_grammar_if_zdr(pin->grammar). Иначе parsed.tool_choice.is_constrained() → inner = pin->grammar.create_tool_constraint(parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls, parsed.enable_thinking, parsed.prefill_ids); suppress_grammar_if_zdr.
- has_tools = parsed.tools.is_array() && !empty && tool_choice.kind != none. budget = effective_thinking_budget(parsed.max_new_tokens, parsed.thinking_budget_tokens, thinking_answer_reserve_tokens_, has_tools, thinking_max_tokens_).
- parsed.enable_thinking && (budget > 0 || thinking_loop_ngram_tokens_ > 0) → ThinkingGuardOptions{budget_tokens, loop_ngram_tokens, max_new_tokens, close_note, loop_note}; parsed.sampling.constraint = pin->grammar.wrap_thinking_guard(guard, parsed.prefill_ids, move(inner)). Иначе parsed.sampling.constraint = move(inner).
- return true. catch (...) → grammar_param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format"; send_caught_request_error(protocol, handle, base_headers, grammar_param); false.

### void Chat::run_request(call, pre_acquired_pin, existing_cancel)
- trace_id/span_id = count_tokens_only ? "" : trace_id_hex/span_id_hex(call.trace). log::ScopedContext{request_id, trace_id, span_id, target_model}.
- error_headers = base_headers. try:
  - handle.is_closed() → return. cancel_reason = existing_cancel ? move : attach_disconnect_cancel(handle). cancel = CancelToken{cancel_reason.get()}. check_cancelled лямбда: handle.is_closed() → true; !cancel.is_requested() → false; send_cancelled_if_open; true. check_cancelled() → return.
  - pin = move(pre_acquired_pin). !pin → acq = router_.acquire(target_model, cancel). !ok → check_cancelled → return; mapped = map_router_err; reject(mapped..., detail, headers, nullopt, 503 ? "1" : ""); return. pin = move(acq.pin). check_cancelled → return.
  - tenant = caches_.derive_tenant(header("X-Seppia-Cache-Namespace"), presented_api_key, cache_isolation_).
  - parsed. !parse_protocol_request(pin, call, cancel, tenant.ns, parsed) → return. check_cancelled → return.
  - count_tokens_only → handle.send(make_json_response(200, {input_tokens: parsed.prompt_ids.size()}, headers)); return.
  - parsed.want_logprobs && !pin->engine->supports_logprobs() → reject(400, bad_request, "'logprobs' is not supported by this model", headers, "logprobs"); return.
  - rate_limit_ → adm = try_admit_tpm(parsed.prompt_ids.size()). exceeds_tpm_limit → reject(400, bad_request, "prompt token count exceeds configured tpm_limit"); rate_limited → reject(429, rate_limit, "rate limit exceeded", headers, nullopt, retry_after). check_cancelled → return.
  - prefix_hash = compute_prefix_hash_hex(pin->model_id, tenant.ns, parsed.prompt_ids, pin->model_hash, pin->edit_hash). base_headers += X-Seppia-Prefix-Hash.
  - start_session(move(pin), move(parsed), protocol, handle, move(request_id), trace, prefix_hash, tenant, move(base_headers), move(active_pin)).
- catch exception → !handle.is_closed() → allows_telemetry_payload → log::error "run_request error: ..."; reject(500, internal_error, redact_internal("internal error: ", what), error_headers). catch (...) → reject(500, "internal error").

### struct Chat::JobSession final : SseStream
- DeliveryMode : uint8 {sync = 0, sse = 1}.
- Поля: mode; shared_ptr<JobKeepalive> keepalive; Chat* chat; const string model_id; ApiProtocol protocol; shared_ptr<Job> job; text::StreamParser parser; AsyncResponseHandle handle; base_headers; echo_prefix; suffix; optional<SseWriter> writer; JobBatch pending_batch; size_t pending_tok_idx/pending_lp_idx = 0; bool batch_ended = false; vector<TokenLogprob> lp_rows; vector<text::Delta> deltas; optional<time_point> first_token_at/last_token_at; optional<string> failure; int failure_status = 500; bool want_logprobs/has_explicit_cache_control/prefill_notified/finished/recorded = false; string initial_frames;
- atomic<bool> wake_pending{false}, terminal_wake_sent{false}. mutex sync_mu, session_mu; bool sync_running/sync_pending = false.
- ctor(mode, keepalive, chat, protocol, job, parser, handle, headers) — model_id = keepalive && keepalive->pin ? pin->model_id : "".
- **is_slow_loris_cancel()** — failure && *failure == "slow_loris_cancel".
- **effective_output_tokens()** — max(parser.num_tokens(), job->generated_tokens()).
- **clear_resources_locked()** — pending_batch = {}; idx = 0; writer.reset(); return move(keepalive).
- **is_terminal_locked()** — parser.finish_reason().has_value() || batch_ended || failure.has_value() || is_abort_cancel(job->cancel_reason()).
- **drain_batch_locked(sse_out)** — emit_sse = sse_out != null. emit_sse && !prefill_notified && job->prefill_done() && writer → prefill_notified = true; created = has_explicit_cache_control ? job->cache_created_tokens() : 0; writer->on_prefill_ready(*sse_out, job->reused_tokens(), created). max_tokens = emit_sse ? 16 : SIZE_MAX. Цикл: pending_batch пуст → pending_batch = job->try_take(); idx = 0. пуст → break. feed_job_batch(...). emit_sse && writer && !deltas.empty() → writer->set_cache_usage(reused, created); !lp_rows.empty() → push_logprobs + clear; n = parser.num_tokens(); по merge_deltas(deltas): writer->write_delta(*sse_out, delta, n). is_terminal_locked() → break. emit_sse && !sse_out->empty() → break.
- **TerminalOutcome** — {ok = true; abort_close = false; is_admin_cancel = false; status = 200; out_tokens = 0; message}.
- **fallback_cancel_stats()** — job->try_stats().value_or(GenerateStats{prompt_tokens, reused, cache_created, finish = cancelled}).
- **record_once_locked(stats, output_tokens, finish_str)** — recorded → return. chat->record_completed(...); recorded = true.
- **classify_terminal_locked(stats) → TerminalOutcome** — cancel_reason = job->cancel_reason(). is_abort = is_slow_loris_cancel() || is_abort_cancel || failure. output_tokens = is_abort ? effective : parser.num_tokens(). log_completion(...). record_cancel = {stats.finish = cancelled; record_once(..., "cancelled")}.
  - slow_loris || client_disconnect → record_cancel; {false, true, false, 503, out, "client disconnected"}.
  - shutdown → record_cancel; metrics.record_rejection(draining); {false, false, false, 503, out, "server is shutting down"}.
  - timeout → record_cancel; record_rejection(server_busy); {false, false, false, 504, out, "request timed out"}.
  - admin_cancel → record_cancel; {false, false, true, 503, out, "request cancelled by admin"}.
  - failure → status_code = (failure_status == 400) ? 400 : 500; record_rejection(bad_request/internal_error); record_once(stats, out, "error"); {false, false, false, status_code, out, redact_error(*failure)}.
  - Иначе record_once(stats, out, parser.finish_reason()); {true, false, false, 200, out, ""}.
- **abort_on_exception_locked(sse_out, raw_message, record_500, scheduler_out, keepalive_out)** — finished = true; job->cancel(client_disconnect). keepalive->pin → scheduler_out = pin->scheduler. record_500 → metrics.record_rejection(internal_error). record_once(fallback_cancel_stats(), effective_output_tokens(), "error"). sse_out && writer → try writer->fail(*sse_out, redact_internal("", raw_message), effective, 500) catch(...). keepalive_out = clear_resources_locked().
- **finish_sse_locked(out, stats, released_keepalive) → PumpStatus** — finished = true. outcome = classify_terminal_locked(stats). status_out = eof_clean. !outcome.ok → abort_close → abort_close; writer → writer->fail(out, message, out_tokens, status). Иначе: !lp_rows.empty() && writer → push_logprobs + clear; created = has_explicit_cache_control ? stats.cache_created_tokens : 0; writer → writer->finish(out, parser.finish_reason(), parser.stop_sequence(), out_tokens, stats.reused_tokens, parser.reasoning_tokens(), created). released_keepalive = clear_resources_locked(). return status_out.
- **check_stall() override → bool** — !job->try_stats().has_value() → false. return is_abort_cancel(job->cancel_reason()).
- **pump(out) override → PumpStatus** — wake_pending = false (seq_cst). released_keepalive; scheduler_to_withdraw. result = more. Под session_mu: finished → eof_clean. try: !initial_frames.empty() → out.append + clear + shrink_to_fit. drain_batch_locked(&out). is_terminal_locked() && (stats = job->try_stats()).has_value() → result = finish_sse_locked(out, *stats, released_keepalive). catch exception → log (если allows_telemetry_payload) "pump_sse error"; abort_on_exception_locked(&out, what, false, ...); result = abort_close. catch (...) → аналогично "internal error".
  - scheduler_to_withdraw → withdraw(job, client_disconnect); reset. released_keepalive.reset(). return result.
- **drain_sync_once()** — response_to_send; released_keepalive; scheduler_to_withdraw. Под session_mu: finished → return. try:
  - handle.is_closed() → finished = true; keepalive->pin → scheduler_to_withdraw; cancel_stats = fallback_cancel_stats(); finish = cancelled; record_once(cancel_stats, effective, "cancelled"); released_keepalive = clear_resources_locked().
  - Иначе drain_batch_locked(nullptr). is_terminal_locked() && try_stats().has_value() → finished = true; out = classify_terminal_locked(*stats). !out.ok → error_json = (is_admin_cancel && protocol != anthropic) ? {error: {message, type: server_error, param: null, code: request_cancelled}} : protocol_error_body(protocol, status, message); response_to_send = make_json_response(status, error_json, base_headers). Иначе result = parser.result(); input_tokens = prompt_ids.size(); created_tokens = has_explicit_cache_control ? stats->cache_created_tokens : 0; tokenizer = keepalive->pin ? &pin->fmt.tokenizer() : null; body_json = protocol_completion_json(protocol, job->id, time(null), model_id, result, input_tokens, out_tokens, stats->reused_tokens, want_logprobs ? &lp_rows : null, tokenizer, created_tokens, echo_prefix, suffix); response_to_send = make_json_response(200, body_json, base_headers). released_keepalive = clear_resources_locked().
  - catch exception → abort_on_exception_locked(null, what, true, ...); !handle.is_closed() → response_to_send = 500 protocol_error_body(redact_internal("", what)). catch (...) → аналогично "internal error".
  - scheduler_to_withdraw → withdraw(job, client_disconnect). response_to_send → handle.send. released_keepalive.reset().
- **run_sync_drain()** — RunningReset reset_scope{*this} (dtor: !cleared → под sync_mu: sync_running = false; sync_pending = false). Цикл: drain_sync_once(). Под sync_mu: session_mu → done = finished. done || !sync_pending → sync_running = sync_pending = false; reset_scope.cleared = true; return. sync_pending = false.
- **schedule_sync_drain(self) static** — Под sync_mu: sync_running → sync_pending = true; return. sync_running = true. try: !chat->sync_drain_pool_ || !submit([self]{ run_sync_drain(); }) → под sync_mu: sync_running = false. catch (...) → sync_running = false.
- **on_disconnect() override** — job->cancel(client_disconnect). released_keepalive; scheduler_to_withdraw. Под session_mu: keepalive->pin → scheduler_to_withdraw. was_finished = finished; finished = true. output_tokens = effective. !recorded → recorded = true; cancel_stats = try_stats() или fallback; finish = cancelled; chat->record_completed(job, model_id, protocol, cancel_stats, output_tokens, first_token_at, "cancelled"). !was_finished && !is_zdr() → log::emit("cancel", "id=... tokens=... reason=client_disconnected"). released_keepalive = clear_resources_locked().
  - scheduler_to_withdraw → withdraw(job, client_disconnect). released_keepalive.reset().

### void Chat::start_session(pin, request, protocol, handle, request_id, trace, prefix_hash, tenant, base_headers, active_pin)
- StreamOptions stream_opts: stop = move(request.stop); accumulate = !request.stream; parallel_tool_calls; raw_passthrough = is_legacy_completions; parse_tool_calls = !legacy && tools.is_array() && !empty && tool_choice.kind != none; tools = move(request.tools).
- parser = is_legacy_completions ? pin->fmt.parser({}, move(stream_opts)) : pin->fmt.parser(request.prefill_ids, move(stream_opts)).
- JobSpec spec{prompt_ids = move, images = move, checkpoint_splits, checkpoint_split_count, tenant_ns = tenant.ns, cache_parkable = tenant.parkable && !caches_.is_zdr(), max_new_tokens, sampling, request_id = move, prefix_hash_hex = move, trace_id = trace_id_hex(trace), span_id = span_id_hex(trace), model_id = pin->model_id, cache_prompt = caches_.allow_prompt_cache(request.cache_prompt)}.
- job = make_shared<Job>(move(spec)). error_headers = base_headers.
- keepalive = make_shared<JobKeepalive>(move(pin), move(active_pin), this, job->id, protocol). job->set_completion_sentinel(keepalive).
- mode = request.stream ? sse : sync. session = make_shared<JobSession>(mode, keepalive, this, protocol, job, move(parser), handle, request.stream ? vector{} : move(base_headers)).
- session->want_logprobs = request.want_logprobs; has_explicit_cache_control; echo_prefix = move; suffix = move.
- handle.is_closed() → job->release_completion_sentinel(); return.
- mode == sse → session->writer.emplace(protocol, initial_frames, job->id, (int64)time(null), keepalive->pin->model_id, prompt_ids.size(), request.include_usage, want_logprobs ? &keepalive->pin->fmt.tokenizer() : null, echo_prefix, suffix).
- mode == sync → weak_session; job->set_wake_callback([weak_session]{ lock → schedule_sync_drain(s) }).
- scheduler = keepalive->pin->scheduler. !scheduler || !scheduler->submit(session->job) → job->set_wake_callback(null); job->release_completion_sentinel(); metrics_.record_rejection(server_busy); mode == sync → session->base_headers += Retry-After: 1, send_protocol_error(handle, protocol, 503, "server busy: request queue is full", session->base_headers). Иначе base_headers += Retry-After: 1; send_protocol_error(handle, protocol, 503, ..., base_headers). return.
- queue_stats = scheduler->stats(). metrics_.set_running(model_id, running); set_waiting(model_id, waiting).
- try:
  - mode == sse → handle.start_sse(session, move(base_headers)); weak_session; job->set_wake_callback([weak_session, handle]{ lock → job->try_stats().has_value() ? (!terminal_wake_sent.exchange(true) → handle.wake_sse()) : (!wake_pending.exchange(true) → handle.wake_sse()) }). handle.is_closed() → session->on_disconnect().
  - Иначе handle.set_disconnect_callback([session]{ session->on_disconnect(); }); handle.is_closed() → session->on_disconnect().
- catch (...) → scheduler->withdraw(job, client_disconnect); job->release_completion_sentinel(); released; под session->session_mu: finished = true; released = clear_resources_locked(); released.reset(); !handle.is_closed() → metrics_.record_rejection(internal_error); send_protocol_error(handle, protocol, 500, "internal error", error_headers).

## src/serve/completions.cpp (240 строк)

Legacy Completions API (не-чат): парсинг запроса и JSON-ответы. Неймспейс seppia::serve. Зависит от serve/openai.h, text/unicode.h.

### Анонимный неймспейс
- **legacy_logprobs_json(rows, tok, text_offset_base) → Json** — rows == null → nullptr. tokens/token_logprobs/top_logprobs/text_offset arrays. offset = text_offset_base. По row: tok_str = tok ? utf8_lossy(tok->token_bytes_view(row.token_id)) : "". tokens.push(tok_str). token_logprobs.push(isfinite(logprob) ? logprob : −9999.0f). text_offset.push(offset); offset += tok_str.size(). top_map: по alt: alt_str = tok ? utf8_lossy(bytes_view(alt.token_id)) : to_string(alt.token_id); top_map[alt_str] = isfinite ? alt.logprob : −9999.0f. top_logprobs.push(top_map). return {tokens, token_logprobs, top_logprobs, text_offset}.
- **legacy_usage_json(prompt_tokens, completion_tokens, cached_tokens)** — clamped_cached = clamp(cached, 0, max(0, prompt)). return {prompt_tokens, completion_tokens, total_tokens = prompt + completion, prompt_tokens_details: {cached_tokens}}.

### ChatRequest parse_completions_request(body, fmt: ChatFormat, max_model_len, defaults: Sampling, supports_prompt_logprobs)
- "model" задан: !is_string → BadRequest("'model' must be a string", "model").
- parse_int_field(body, "n", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1 → BadRequest("only n=1 is supported", "n"). best_of аналогично.
- "prompt" нет → BadRequest("'prompt' is required", "prompt").
- tok = fmt.tokenizer(); vocab_size = tok.vocab_size().
- encode_str(s) лямбда: пуст → BadRequest("'prompt' must not be empty"); prompt_text = s; prompt_ids = tok.encode(s, true); пусто → BadRequest("'prompt' encoded to zero tokens").
- append_token_array(arr) лямбда: пусто → BadRequest("'prompt' token array must not be empty"); по e: is_boolean || (!integer && !unsigned) → BadRequest("must contain integers"); tid = unsigned ? get<uint64> : get<int64>; < 0 || ≥ vocab → BadRequest("token id in 'prompt' is out of range [0, vocab)"); push int32.
- prompt_val->is_string() → encode_str. is_array(): пусто → BadRequest("array must not be empty"). all_ints → append_token_array. size == 1 && [0].is_string() → encode_str([0]). size == 1 && [0].is_array() → append_token_array([0]). Иначе BadRequest("only a single prompt string or token array is supported"). Иначе BadRequest("'prompt' must be a string, 1-element string array, or token-id array").
- image_ph = fmt.image_placeholder_id(); ≥ 0 && найден в prompt_ids → BadRequest("prompt must not contain unbacked image placeholder tokens").
- room = max_model_len − prompt_ids.size() (int64); ≤ 0 → BadRequest("prompt has N tokens, which exceeds the model's maximum context length of M tokens (context_length_exceeded)").
- req{}: is_legacy_completions = true; enable_thinking = false; prompt_ids = move.
- max_tokens = parse_int_field(body, "max_tokens", Bound{1, "1"}). max_new_tokens = min(max_tokens.value_or(min(16, room)), room).
- parse_sampling_fields(body, defaults, vocab_size, req.sampling). req.stop = parse_stop_field(body). parse_stream_options(body, req.stream, req.include_usage). req.cache_prompt = parse_bool_field("cache_prompt").value_or(true).
- echo: find_non_null("echo"): !is_boolean → BadRequest("'echo' must be a boolean"); echo = get<bool>.
- suffix: find_non_null("suffix"): !is_string → BadRequest("'suffix' must be a string"); req.suffix = string.
- logprobs: parse_int_field(body, "logprobs", Bound{0, "0"}, Bound{5, "5"}) → req.want_logprobs = true; req.logprobs_top_k = *lp; req.sampling.logprobs = true; req.sampling.logprobs_top_k = logprobs_top_k.
- echo && want_logprobs && !supports_prompt_logprobs → BadRequest("'echo=true' with 'logprobs' is not supported by this engine", "echo").
- echo → req.echo_prefix = prompt_text.empty() ? tok.decode_lossy(req.prompt_ids) : move(prompt_text).
- return req.

### Json legacy_completion_json(id, created, model_id, text, finish_reason, prompt_tokens, completion_tokens, cached_tokens, logprobs, tok, text_offset_base)
- {id, object: "text_completion", created, model, choices: [{text, index: 0, logprobs: legacy_logprobs_json(...), finish_reason: has_value ? *finish_reason : Json()}], usage: legacy_usage_json(...)}.

### Json legacy_chunk_json(id, created, model_id, text, finish_reason, include_usage, logprobs, tok, text_offset_base)
- Тот же выбор, что completion_json; include_usage → out["usage"] = nullptr.

### Json legacy_usage_chunk_json(id, created, model_id, prompt_tokens, completion_tokens, cached_tokens)
- {id, object: "text_completion", created, model, choices: [], usage: legacy_usage_json(...)}.

## src/serve/history.h (188 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от core/log.h, engine/scheduler.h, seppia/engine.h, serve/{reactor,metrics,openai,telemetry}.h, STL.

### Структуры
- **GpuHistorySample** — {device_index = 0; optional<uint64> vram_used_bytes/vram_total_bytes; optional<int> util_pct/mem_util_pct/temp_c; optional<double> power_w; uint64 throttle_mask = 0}.
- **HistorySample** — {int64 ts_ms = 0; string ts_utc; vector<GpuHistorySample> gpus; optional vram_used/vram_total/gpu_util_pct/gpu_mem_util_pct/gpu_temp_c/gpu_power_w; uint64 ram_used_bytes/ram_total_bytes = 0; optional<double> cpu_pct; double decode_tok_s/prefill_tok_s/spec_accept_rate = 0.0; int kv_used_tokens/kv_max_tokens = 0; double kv_l1_ratio/kv_l2_ratio/kv_l3_ratio = 0.0; int running/waiting/batch_size = 0}.
- **RequestRecord** — {ts_utc; job_id; request_id; trace_id; model; protocol; int prompt_tokens/reused_tokens/generated_tokens = 0; double queue_wait_s/ttft_s/prefill_s/decode_s/e2e_s/decode_tok_s/prefill_tok_s/spec_accept_rate = 0.0; string reuse; finish}.
- **MinMaxBucket** — {uint64 count = 0; double ttft_min_s/ttft_max_s/decode_tok_s_min/decode_tok_s_max/prefill_tok_s_min/prefill_tok_s_max = 0.0}. void observe(const RequestRecord&) noexcept.

### Функции
- **Json stats_json(stats: LiveStats, queue: SchedulerStats, tel_opt: telemetry::Snapshot* = null, device_index = 0)**.
- **RequestRecord make_request_record(job, model_id, protocol, stats, output_tokens, e2e_s, ttft_s, spec_rate, finish_str)**.

### class StatsHistory
- k_default_capacity = 240; k_max_capacity = 4096; k_recent_requests_cap = 100; k_max_sse_subscribers = 16; k_sse_subscriber_queue_cap = 64.
- explicit StatsHistory(size_t capacity = k_default_capacity, int interval_ms = 1000, bool zdr = false); ~StatsHistory() noexcept; copy deleted.
- size_t capacity() noexcept; double interval_s() noexcept (interval_ms_.load(acquire)/1000).
- void start_sampler(function<HistorySample()>, int interval_ms = 1000); void stop_sampler() noexcept.
- void record_sample(HistorySample); void record_request(RequestRecord); void record_log(const log::Entry&).
- bool attach_sse(AsyncResponseHandle, headers, int max_events = 0); size_t sse_subscriber_count() const; size_t recent_request_count() noexcept; void close_all_sse() noexcept.
- Json history_json(const Metrics* = null) const.
- Приватно: struct SseHub; struct SseClient final : SseStream {mutex mu; deque<string> frames; AsyncResponseHandle handle; weak_ptr<SseHub> hub; int max_events = 0, emitted = 0; bool closed = false; PumpStatus pump(string&) override; void on_disconnect() override}; struct SseHub {mutable mutex mu; bool closed = false; vector<shared_ptr<SseClient>> subscribers; void remove(const SseClient*) noexcept}.
- stop_sampler_locked(); broadcast_sse(string_view event_name, string_view json_payload).
- Поля: const size_t capacity_; atomic<int> interval_ms_{1000}; const bool zdr_ = false; mutable mutex history_mu_; deque<HistorySample> samples_; deque<RequestRecord> recent_requests_; MinMaxBucket cold_minmax_/hot_minmax_; string last_error_; shared_ptr<SseHub> hub_; mutex sampler_lifecycle_mu_; mutex sampler_mu_; condition_variable sampler_cv_; bool stop_sampler_ = false; thread sampler_thread_.

## src/serve/history.cpp (667 строк)

История метрик (сэмплы GPU/RAM/KV + recent requests) и SSE-трансляция. Неймспейс seppia::serve. Зависит от core/os.h.

### Анонимный неймспейс
- **opt_json(optional<T> v)** — has_value ? Json(*v) : Json().
- **tier_usage_json(optional<tier::Usage> u)** — нет → nullptr; иначе {slots_used, used_bytes, budget_bytes, allocated_bytes}.
- **gpu_sample_json(g)** — {device_index, vram_used_bytes, vram_total_bytes, util_pct, mem_util_pct, temp_c, power_w, throttle_mask} (опциональные через opt_json).
- **sample_to_json(s)** — {ts_ms, ts_utc, gpus: [...], vram_used_bytes, vram_total_bytes, gpu_util_pct, gpu_mem_util_pct, gpu_temp_c, gpu_power_w, ram_used_bytes, ram_total_bytes, cpu_pct, decode_tok_s, prefill_tok_s, spec_accept_rate, kv_used_tokens, kv_max_tokens, kv_l1_ratio, kv_l2_ratio, kv_l3_ratio, running, waiting, batch_size}.
- **request_to_json(r)** — все поля RequestRecord.
- **minmax_to_json(b)** — {count, ttft_min_s, ttft_max_s, decode_tok_s_min/max, prefill_tok_s_min/max}.
- **log_entry_to_json(e)** — {seq, time, ts_utc, level, msg: e.message, request_id, trace_id, span_id, model}.
- **percentiles_for(h: Histogram)** — {p50: h.quantile(0.50), p95: 0.95, p99: 0.99}.
- **perf_gates_json(g: PerfGates)** — {decode_graph, spec_graph, mega_graph, wide_suffix, batch_tree, l2_hints, l2_persist, prefill_gemm_pin, sliding_l2_split, moe_mma, live_graph_inst_count, fallback_notes: [{tag, count}]}.
- **memory_map_json(map)** — {tiers: [{tier: name_of, label, total_bytes, used_bytes, budget_cap_bytes, floor_bytes, pinned_bytes}], segments: [{tier, kind, owner, label, used_bytes, reserved_bytes, slots_used, slots_max}], layers: [{l: layer_idx, gpu: gpu_slots, total: total_slots}]}.

### void MinMaxBucket::observe(r) noexcept
- count == 0 → min = max = значения r. Иначе min/max-обновление ttft_s/decode_tok_s/prefill_tok_s. ++count.

### Json stats_json(s: LiveStats, q: SchedulerStats, tel_opt, device_index)
- lr = s.last_request; tel = tel_opt ? *tel_opt : telemetry::sample(device_index). safe_prompt = max(0, lr.prompt_tokens); safe_reused = clamp(lr.reused_tokens, 0, safe_prompt); prefilled = safe_prompt − safe_reused.
- prefill_tok_s = lr.prefill_s > 0 ? prefilled/lr.prefill_s : 0. decode_tok_s = (decode_s > 0 && generated > 1) ? (generated−1)/decode_s : 0. spec_tpr = spec_rounds > 0 ? (accepted + rounds)/rounds : 0.
- loras array по s.active_loras: {id, path: path_utf8, strength, mode: name_of}.
- return {model, gpu: {name, cc, sms, vram_used_bytes, vram_total_bytes, util_pct, mem_util_pct, power_w, power_limit_w, temp_c, ecc_corrected, ecc_uncorrected, throttle: {mask, thermal, sw_thermal, power, hw_slowdown}}, system: {cpu_name, cpu_pct, ram_used_bytes, ram_total_bytes, swap_used_bytes, swap_total_bytes}, ready_s, precision, dense, kv: {format, bytes, vmm_committed_bytes, vmm_reserved_bytes, mapped_pages, reserved_pages, used_tokens, max_tokens, resident_active, resident_pages, resident_hit_pct}, live: {prefill_tok_s, decode_tok_s}, moe_cache: {live_slots, max_slots, direct_experts}, prefill_chunk_tokens, drafter: {kind, label, min_confidence, workspace_bytes}, edit: name_of(edit_kind), has_vision, pruned_unembed_active, batch: {current, max: max(1, batch_size_max)}, preemptions, parked_requests, perf_gates, spill: {active, mode, hit_pct, cpu_misses, promotions, crossover_tokens, miss_frac_ema, measured_pcie_gbps, off_gpu_expert_bytes, elastic_layers, spilled_layers, min_layer_live_slots, max_layer_slots, direct_experts}, memory_map, active_loras, parking: {host, disk}, queue: {running, waiting, max_queue}, last_request: {prompt_tokens, reused_tokens, generated_tokens, queue_wait_s, prefill_s, decode_s, ttft_s, prefill_tok_s, decode_tok_s, spec_rounds, spec_accepted_tokens, spec_tokens_per_round, reuse, finish}}.

### RequestRecord make_request_record(job, model_id, protocol, stats, output_tokens, e2e_s, ttft_s, spec_rate, finish_str)
- prompt_tokens = max(0, prompt_ids.size()). safe_reused = clamp(stats.reused_tokens, 0, prompt_tokens). prefilled = prompt_tokens − safe_reused. prefill_tok_s/decode_tok_s аналогично stats_json.
- return RequestRecord{ts_utc = os::utc_time_iso8601_ms(), job_id = job.id, request_id, trace_id, model, protocol, prompt_tokens, reused_tokens = safe_reused, generated_tokens = output_tokens, queue_wait_s, ttft_s, prefill_s, decode_s, e2e_s, decode_tok_s, prefill_tok_s, spec_accept_rate, reuse = name_of(stats.reuse), finish = finish_str.value_or(name_of(stats.finish))}.

### StatsHistory
- **ctor(capacity, interval_ms, zdr)** — capacity_ = min(capacity, 4096); interval_ms_ = max(10, interval_ms); zdr_; hub_ = make_shared<SseHub>().
- **SseHub::remove(sub)** — под mu: erase-remove по s.get() == sub.
- **SseClient::pump(out) → PumpStatus** — под mu: while !frames.empty(): max_events > 0 && emitted ≥ max_events → closed = true, break; out += front; pop; ++emitted. max_events > 0 && emitted ≥ max_events → closed = true. done = closed. done → hub.lock() → remove(this); return eof_clean. Иначе more.
- **SseClient::on_disconnect()** — под mu: closed = true; frames.clear(). hub.lock() → remove(this).
- **~StatsHistory()** — stop_sampler(); close_all_sse().
- **start_sampler(sample_fn, interval_ms)** — capacity_ == 0 || !sample_fn → return. Под sampler_lifecycle_mu_: stop_sampler_locked(). clamped_ms = max(10, interval_ms); interval_ms_ = clamped_ms (release). Под sampler_mu_: stop_sampler_ = false. sampler_thread_ = thread [this, fn = move, ms = clamped_ms]: unique_lock(sampler_mu_); while !stop_sampler_: unlock; try { s = fn(); под history_mu_: last_error_.clear(); record_sample(move(s)) } catch exception → last_error_ = what; catch (...) → "unknown sampler error". lock; stop_sampler_ → break; sampler_cv_.wait_for(ms, stop_sampler_).
- **stop_sampler() noexcept** — lifecycle_lk; stop_sampler_locked().
- **stop_sampler_locked() noexcept** — под sampler_mu_: stop_sampler_ = true. sampler_cv_.notify_all(). joinable → join.
- **record_sample(sample)** — ts_utc пуст → utc_time_iso8601_ms(). ts_ms == 0 → system_clock ms. !gpus.empty() && !vram_used_bytes.has_value() → из gpus[0]: vram_used/total, gpu_util_pct, gpu_mem_util_pct, gpu_temp_c, gpu_power_w. payload = dump(sample_to_json(sample)). capacity_ > 0 → под history_mu_: while samples_.size() ≥ capacity_: pop_front; push_back(move(sample)). broadcast_sse("sample", payload).
- **record_request(record)** — ts_utc пуст → utc. suppress = zdr_ || log::is_zdr(). payload = suppress ? "" : dump(request_to_json(record)). Под history_mu_: record.reused_tokens > 0 → hot_minmax_.observe; иначе cold_minmax_.observe. !suppress → while recent_requests_.size() ≥ 100: pop_front; push_back(move(record)). !suppress → broadcast_sse("request", payload).
- **record_log(entry)** — zdr_ || log::is_zdr() → return. payload = dump(log_entry_to_json(entry)). broadcast_sse("log", payload).
- **broadcast_sse(event_name, json_payload)** — под hub_->mu: closed || subscribers.empty() → return. targets: erase null/is_closed; иначе push. targets.empty() → return. frame = "event: <name>\ndata: <payload>\n\n" (reserve + sizes + 18). По sub: под sub->mu: !closed → while frames.size() ≥ 64: pop_front; push_back(frame); wake = true. wake → sub->handle.wake_sse().
- **attach_sse(handle, headers, max_events) → bool** — sub = make_shared<SseClient>; handle; hub = hub_; max_events = max(0, max_events). Под hub_->mu: closed → false. erase null/closed. subscribers.size() ≥ 16 → false. push_back(sub). handle.start_sse(move(sub), move(headers)). true.
- **sse_subscriber_count()** — под hub_->mu: subscribers.size().
- **recent_request_count()** — под history_mu_: recent_requests_.size().
- **close_all_sse()** — под hub_->mu: closed = true; targets.swap(subscribers). По sub: под sub->mu: closed = true; frames.clear(). handle.wake_sse().
- **history_json(metrics) → Json** — под history_mu_: samples_copy, requests_copy, cold/hot MinMaxBucket, error = last_error_. samples_array/request_array через sample_to_json/request_to_json. percentiles: metrics → {ttft_s: percentiles_for(ttft_histogram), itl_s, tpot_s}; иначе нули {p50: 0, p95: 0, p99: 0}. return {capacity, interval_s, count: samples_array.size(), samples, recent_requests, percentiles, minmax: {cold, hot}, error: error.empty() ? null : error}.

## src/serve/http.h (47 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от serve/{admin,chat,metrics,router,history}.h, cstdint/memory/string.

### class Server (pimpl)
- ctor(ModelRouter& router, ServerOptions options = {}); ~Server() noexcept; copy deleted.
- bool bind(const string& host, int port); int port() const noexcept; int admin_port() const noexcept.
- bool listen(); void start(); void set_ready(bool) noexcept; void start_drain(double timeout_s = 30.0) noexcept; void stop() noexcept.
- ServerPhase phase() const noexcept; ServerStats stats() const noexcept; Metrics& metrics() noexcept; StatsHistory& stats_history() noexcept; RateLimit& rate_limit() noexcept; const Zdr& zdr() const noexcept; const Caches& caches() const noexcept; const string& model_id() const noexcept; int max_model_len() const noexcept.
- Приватно: struct Impl; unique_ptr<Impl> impl_.

## src/serve/http.cpp (900 строк)

HTTP-сервер: маршрутизация fast/async, auth (API key/admin key), CORS, health-роуты, HTML UI, SSE events, lifecycle drain/stop. Неймспейс seppia::serve. Зависит от core/{log,os,parse}.h, serve/{admin_ui,auth,i18n,protocol,reactor,routes,telemetry,trace,web_ui}.h.

### Анонимный неймспейс
- **reject_reason_for_reactor_status(status)** — 411 → length_required; 413 → payload_too_large; 431 → header_too_large; 503 → server_busy; иначе bad_request.
- **valid_header_token(s)** — пусто || size > 64 → false. Символы [a-zA-Z0-9-_] иначе false.
- **format_cors_allow_headers(requested_headers)** — базовая строка: "Authorization, Content-Type, X-API-Key, X-Request-Id, X-Seppia-Cache-Namespace, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, openai-beta, openai-organization, openai-project, traceparent, x-stainless-arch, x-stainless-async, x-stainless-helper-method, x-stainless-lang, x-stainless-os, x-stainless-package-version, x-stainless-retry-count, x-stainless-runtime, x-stainless-runtime-version, x-stainless-timeout". requested пуст → вернуть. Иначе: seen = lower(trim) базовых токенов. По запрошенным токенам (split ','), added < 16: trim; !valid_header_token → skip; lower; не starts_with "x-stainless-" → skip; дубликат → skip; out += ", " + low; ++added.
- **hosts_collide(a, b)** — norm: trim; снять [..]; ascii_lower. return la == lb || la == "0.0.0.0" || lb == "0.0.0.0" || la == "::" || lb == "::".
- **parse_sse_limit(query)** — raw = parse_query_param(query, "n"); пуст → 0. from_chars; ec/ptr/val ≤ 0 → 0. return min(val, 10000).
- **canonicalize_lora_dir(p)** — пуст → {}. canonical(p, ec); ec || !is_directory → invalid_argument "--lora-dir does not exist or is not a directory". return canon.
- **collect_history_sample(router) → HistorySample** — ts_utc = utc_time_iso8601_ms(); ts_ms = system_clock ms. snapshots = router.list(). devices: по snapshot.device_indices (уникальные). По ready-снапшотам: running/waiting += queue. По ready && live.has_value(): kv_used_tokens = live.used_ctx_tokens; kv_max_tokens = live.max_ctx_tokens; batch_size = max(batch_size, batch_size_current); max_ctx > 0 → kv_l1_ratio = clamp(used/max, 0, 1); parking.host.budget > 0 → kv_l2_ratio = clamp(used/budget, 0, 1); parking.disk аналогично l3; last.decode_s > 0 && generated > 1 → decode_tok_s = (generated−1)/decode_s; prefilled = max(0, prompt − reused); prefill_s > 0 && prefilled > 0 → prefill_tok_s; spec_rounds > 0 → spec_accept_rate = accepted/rounds.
  - sort devices. system_snapshot = telemetry::sample(devices.empty() ? 0 : devices[0]). ram_used/total, cpu_pct.
  - devices пуст → push 0. По d: gpu_metrics = (d == devices[0]) ? system_snapshot.gpu : telemetry::sample_gpu(d). gpus.push_back(GpuHistorySample{device_index, vram_used/total, util_pct, mem_util_pct, temp_c, power_w, throttle_mask}).

### struct Server::Impl
- **ListenerRoutes final : HttpRoutes** — {Impl* owner; bool is_admin}. is_fast → owner->is_fast_route(request, is_admin). on_fast → owner->on_fast. on_async → owner->on_async(move(request), move(handle), is_admin). on_reject(status) → owner->metrics.record_rejection(reject_reason_for_reactor_status(status)).
- Поля: ModelRouter& router; Metrics metrics; shared_ptr<StatsHistory> stats_history; RateLimit rate_limit; const string api_key/admin_api_key/cors_origin/admin_host/default_lang; const int configured_admin_port; const bool has_admin_listener/zdr/lazy_models; const int stats_interval_ms; const AsyncServerOptions http_opts; ServerGate gate; Chat chat; ListenerRoutes public_routes/admin_routes; unique_ptr<AsyncServer> public_server/admin_server; unique_ptr<Admin> admin; string bound_public_host; mutex stop_mu; condition_variable stop_cv; atomic<bool> cancel_grace_wait{false}; bool stop_in_progress/stopped/started; atomic<log::EntrySinkId> log_sink_id{0}; mutex admin_cancel_mu; vector<weak_ptr<atomic<uint8>>> admin_cancels.
- **Impl(router, options)** — stats_history = StatsHistory(capacity, interval, zdr). rate_limit(rpm, tpm). api_key/admin_api_key/cors_origin из options. admin_host = options.admin_host.empty() ? "127.0.0.1" : оно. default_lang = empty ? "en" : оно. configured_admin_port. has_admin_listener = admin_port > 0 || separate_admin_listener. zdr/lazy_models/stats_interval_ms/http_opts. gate(initially_ready ? ready : loading). chat(router, metrics, options, stats_history.get(), &rate_limit). public_routes{this, false}; admin_routes{this, true}.
  - cors_origin содержит \r \n \0 → invalid_argument "cors_origin must not contain CR, LF, or NUL".
  - configured_admin_port < 0 || > 65535 → invalid_argument "admin_port must be in [0, 65535]".
  - canonical_lora_dir = canonicalize_lora_dir(options.lora_dir).
  - public_server = AsyncServer(http_opts, public_routes). has_admin_listener → admin_server = AsyncServer(http_opts, admin_routes).
  - AdminConfig{canonical_lora_dir, initial_limits = RuntimeLimits{max_queue = router.max_queue(), max_batch = max(1, router.active_max_batch()), max_connections = max(1, http_opts.max_connections), rpm_limit = max(0, options.rpm_limit), tpm_limit = max(0, options.tpm_limit)}, zdr}. admin = Admin(gate, router, &chat, &chat.caches(), public_server.get(), &metrics, &rate_limit, move(admin_config)).
- **~Impl()** — stop_and_drain(0.0).
- **register_admin_cancel(token)** — под admin_cancel_mu: erase expired weak; push_back(token).
- **cancel_all_admin_ops(reason)** — под mu: live = lock() по weak; admin_cancels.clear(). По live: CAS 0 → reason.
- **is_fast_route(request, is_admin_listener)** — OPTIONS → true. matched = match_route(path, has_admin_listener, is_admin_listener). !matched.route → method == GET || (!is_admin && method == HEAD). Иначе route_is_fast(*route, method, is_admin_listener).
- **append_listener_headers(headers, is_admin)** — admin → X-Frame-Options: DENY + Content-Security-Policy: frame-ancestors 'none'. Иначе !cors_origin.empty() → Access-Control-Allow-Origin: cors_origin.
- **base_headers(request_id, trace, is_admin)** — {X-Request-Id, traceparent: format_traceparent(trace)} + append_listener_headers.
- **make_not_found(request, is_admin, headers = {})** — metrics.record_rejection(not_found). headers.empty() && is_admin → append_listener_headers. return make_json_response(404, error_body(404, "no route for <method> <path>"), headers).
- **prepare_request(request, matched_route, is_admin_listener, request_id, trace, headers, reject_out, presented_key_out) → bool** — protocol = matched_route ? route->protocol : route_protocol_for_path(path). trace = parse_traceparent(header "traceparent"). request_id = resolve_request_id(header "X-Request-Id", invalid_crlf). invalid_crlf → record_rejection(bad_request); headers = listener-заголовки; reject_out = 400 protocol_error_body("invalid X-Request-Id header", "X-Request-Id"); false.
  - headers = base_headers(request_id, trace, is_admin). reject_with(code, reason, message, send_auth_header = false) лямбда: record_rejection(reason); send_auth_header → headers += WWW-Authenticate: Bearer; error_json = is_admin ? error_body(code, message) : protocol_error_body(protocol, code, message); reject_out = make_json_response(code, error_json, headers); false.
  - is_admin_listener: OPTIONS → reject_with(403, forbidden, "admin CORS disabled"). is_loopback_host(admin_host) && !is_loopback_host_header(header "Host") → reject_with(403, forbidden, "invalid Host header for loopback admin"). !is_same_origin_or_absent(header "Origin", header "Host") → reject_with(403, forbidden, "cross-origin request blocked"). has_forbidden_query_key(query) → reject_with(401, unauthorized, "API keys in query string are forbidden", true). presented_key_out = presented_admin_key(X-Admin-Key, X-API-Key, Authorization). needs_key = matched_route && route_needs_key(*route). !admin_api_key.empty() && needs_key && !keys_match(presented, admin_api_key) → reject_with(401, unauthorized, "missing or invalid admin API key", true). return true.
  - Публичный: presented_key_out = presented_key(x-api-key, Authorization). OPTIONS → true. needs_key && has_forbidden_query_key → reject_with(401, ..., true). !api_key.empty() && needs_key && !keys_match → reject_with(401, unauthorized, "missing or invalid API key", true). return true.
- **on_options(request, matched_route, headers) → HttpResponse (const)** — response.headers = headers. cors_origin.empty() → status 405; matched_route → Allow: allow_header_for(*route, false, false); body = dump(protocol_error_body(protocol, 405, "CORS preflight disabled")); return. Иначе status 204; Access-Control-Allow-Origin: cors_origin; Allow-Methods: "GET, HEAD, POST, OPTIONS"; Allow-Headers: format_cors_allow_headers(header "Access-Control-Request-Headers"); Max-Age: 86400.
- **serve_html(request, template_html, read_only, headers) → HttpResponse (const)** — query_lang = parse_query_param(query, "lang"). matched_query = match_locale(query_lang). locale = pick_locale(query_lang, header "Cookie", header "Accept-Language", default_lang). status 200; content_type "text/html; charset=utf-8"; headers; Cache-Control: no-cache. !matched_query.empty() → Set-Cookie: "seppia_lang=<matched>; Path=/; SameSite=Lax". body = format_localized_html(template_html, locale, read_only).
- **on_fast(request, is_admin_listener) → HttpResponse** — is_head = !is_admin && method == HEAD. finalize_fast лямбда: is_head && status != 204 → Content-Length: body.size(); body.clear(); return.
  - matched = match_route(path, has_admin_listener, is_admin_listener). method != OPTIONS && !matched.route → finalize_fast(make_not_found).
  - prepare_request(...) → false → finalize_fast(reject). OPTIONS → on_options(request, matched.route, headers).
  - current_phase = gate.phase(). is_draining = draining || stopped. any_unhealthy = router.has_unhealthy_model(). all_failed = router.all_models_failed(). ready_models = router.ready_count(). is_ready = phase == ready && !any_unhealthy && (ready_models > 0 || (lazy_models && !all_failed)).
  - switch matched.route->id:
    - livez → 200 {status: ok, alive: true}.
    - ready/readyz → !is_ready → Retry-After: 2. status_text = ready ? "ok" : draining ? "draining" : any_unhealthy ? "unhealthy" : all_failed ? "load_failed" : "loading". 200/503 {status, ready, models_ready}.
    - health → 200 chat.health_json(is_ready, is_draining).
    - openapi → 200 application/json; charset=utf-8; body = openapi_spec_json().
    - metrics → 200 text/plain; version=0.0.4; charset=utf-8; body = metrics.format_prometheus(&router).
    - web_ui_root/web_ui_index → serve_html(request, k_web_ui_html, false, headers).
    - hud → serve_html(request, k_admin_ui_html, !is_admin_listener, headers).
    - admin_ui → serve_html(request, k_admin_ui_html, false, headers).
    - models_list_v1/legacy → 200 chat.models_list_json().
    - model_card_v1/legacy → card = chat.model_card_by_id(matched.param) → 200 *card; иначе record_rejection(unknown_model); 404 error_body(404, "model not found: <param>", "model").
    - stats → 200 chat.live_stats_json().
    - stats_history → 200 stats_history->history_json(&metrics).
    - logs → logs array; !(chat.is_zdr() && route->zdr_redacts_body) → по log::recent(200): {seq, time, ts_utc, level, msg, request_id, trace_id, span_id, model}. 200 {logs}.
    - admin_requests/admin_limits/admin_request_cancel → admin->on_request(request, headers).
    - chat_completions/completions/responses/messages/messages_count_tokens/admin_events/admin_drain/admin_resume/admin_cache_flush/admin_cache_park/admin_models_*/admin_lora_* → break (не fast).
  - По умолчанию → finalize_fast(make_not_found(request, is_admin, headers)).
- **on_async(request, handle, is_admin_listener)** — matched = match_route(path, has_admin_listener, is_admin_listener). !matched.route → handle.send(make_not_found); return.
  - prepare_request(request, &route, ...) → false → handle.send(reject); return.
  - is_admin_listener:
    - admin_events && GET → max_events = parse_sse_limit(query). !stats_history->attach_sse(handle, headers, max_events) → record_rejection(server_busy); handle.send(503 error_body "max admin SSE subscribers reached"). return.
    - cancel_reason = make_shared<atomic<uint8>>(0). register_admin_cancel(cancel_reason). handle.set_disconnect_callback: CAS cancel_reason 0 → client_disconnect; gate.notify_waiters(). handle.send(admin->on_request(request, headers, CancelToken{cancel_reason.get()})). return.
  - !route_allows_method(route, method, false) → record_rejection(bad_request); headers += Allow: allow_header_for(route, false, !cors_origin.empty()); handle.send(405 protocol_error_body(route.protocol, 405, "method not allowed for <path>")); return.
  - !route.allow_during_drain → pin = gate.try_admit(&current_phase). !pin → draining = current_phase ∈ {draining, stopped}; record_rejection(draining ? draining : server_busy); Retry-After: 2; handle.send(503 protocol_error_body(route.protocol, 503, draining ? "server is draining" : "server is loading models")); return.
  - switch route.id: messages_count_tokens → chat.submit_count_tokens(request, handle, headers, presented, pin). chat_completions/completions/responses/messages → chat.submit(request, handle, route.protocol, request_id, trace, headers, presented, pin). Прочие (fast-роуты) → break. По умолчанию handle.send(make_not_found(...)).
- **start_background_telemetry_locked()** — !chat.is_zdr() && log_sink_id == 0 → weak = stats_history; log_sink_id = log::add_entry_sink([weak](entry){ lock → sh->record_log(e) }). stats_history->capacity() > 0 → start_sampler([this]{ return collect_history_sample(router); }, stats_interval_ms).
- **start_servers() → bool** — под stop_mu: stop_in_progress || stopped || gate.phase() == stopped → false. started → true. start_background_telemetry_locked(). try: admin_server → start(); public_server->start(). catch → public_server->stop(); admin_server->stop(); stats_history->stop_sampler(); log::remove_entry_sink(log_sink_id.exchange(0)); stats_history->close_all_sse(); throw. started = true. true.
- **bind(host, port) → bool** — configured_admin_port > 0 && port > 0 && == port && hosts_collide(host, admin_host) → invalid_argument "--admin-port must not collide with --port on the same host". bound_public_host = host. !public_server->bind(host, port) → false. admin_server → !admin_server->bind(admin_host, configured_admin_port) → public_server->stop(); false. true.
- **stop_and_drain(timeout_s)** — под unique_lock(stop_mu): stopped → return. stop_in_progress → (timeout ≤ 0 || !isfinite) → cancel_grace_wait = true; chat.wake_drain_waiters(); stop_cv.wait(!stop_in_progress); return. stop_in_progress = true.
  - gate.start_stop(&metrics). router.start_drain(). public_server->stop_accept(); admin_server->stop_accept().
  - timeout > 0 && isfinite → chat.wait_drained(timeout_s, &cancel_grace_wait).
  - cancel_all_admin_ops(shutdown). gate.set_cancelling(). chat.cancel_all_pending(shutdown). router.cancel_all_requests(shutdown).
  - stats_history->stop_sampler(). log::remove_entry_sink(log_sink_id.exchange(0)). stats_history->close_all_sse().
  - public_server->stop_parse_pool(); admin_server->stop_parse_pool(). chat.stop_pools().
  - public_server->stop_reactors(); admin_server->stop_reactors().
  - chat.close(). router.close().
  - gate.set_stopped(). Под stop_mu: stop_in_progress = false; stopped = true. stop_cv.notify_all().

### Методы Server
- **Server(router, options)** — impl_ = make_unique<Impl>(router, move(options)).
- **~Server()** — default.
- **bind(host, port)** → impl_->bind.
- **port()** → public_server ? public_server->port() : 0. **admin_port()** → admin_server ? admin_server->port() : 0.
- **listen()** — !start_servers() → false. impl_->gate.wait_stopped(). true.
- **start()** — (void)start_servers().
- **set_ready(ready)** → gate.set_ready. **start_drain(timeout_s)** → stop_and_drain(timeout_s). **stop()** → stop_and_drain(0.0).
- **phase()** → gate.phase(). **stats()** → public_server ? public_server->stats() : ServerStats{}.
- **metrics()** → impl_->metrics. **stats_history()** → *impl_->stats_history. **rate_limit()** → impl_->rate_limit.
- **zdr()** → chat.zdr(). **caches()** → chat.caches(). **model_id()** → chat.model_id(). **max_model_len()** → chat.max_model_len().

## src/serve/i18n.h (50 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от span/string/string_view/type_traits.

### Структуры
- **LocaleInfo** — {string_view code; string_view native_name}.
- **HudLabels** — {idle, waiting, prefill, decode, cache, requests, median, truncated, cancelled, time, prompt, out, accept, ttft, finish} (все string_view).
- static_assert is_trivially_copyable для обоих.

### Функции
- span<const LocaleInfo> supported_locales() noexcept.
- string_view match_locale(string_view raw) noexcept.
- const HudLabels& hud_labels(string_view locale) noexcept.
- string_view locale_json_pack(string_view locale) noexcept.
- string_view pick_locale(query_lang, cookie_header, accept_language, default_lang = "en") noexcept.
- string_view parse_query_param(query, key) noexcept.
- string format_localized_html(html_template, locale, read_only = false).

## src/serve/i18n.cpp (248 строк)

Локализация HUD/web-UI: выбор локали, Accept-Language, инъекция i18n-патча в HTML. Неймспейс seppia::serve. Зависит от core/parse.h, serve/web_i18n.h (detail::k_compiled_locales).

### Анонимный неймспейс
- k_locale_count = detail::k_compiled_locales.size().
- **locale_table()** — static array<LocaleInfo, k_locale_count>: из k_compiled_locales {code, native_name}.
- **find_compiled(code)** — линейный поиск по k_compiled_locales с iequals_ascii(entry.code, code); не найден → null.
- **normalize_lang_tag(raw) → string_view** — t = trim(raw); пусто → {}. Точное совпадение (find_compiled) → code. Иначе norm: '_' → '-'; точное совпадение → code. low = ascii_lower(norm):
  - "zh-hant" || starts_with "zh-hant-" || "zh-tw" || "zh-hk" || "zh-mo" → find_compiled("zh-TW") → code.
  - "zh" || "zh-hans" || starts_with "zh-hans-" || "zh-cn" || "zh-sg" → find_compiled("zh-CN") → code.
  - base = до первого '-' (или всё). find_compiled(base) → code. Иначе {}.
- **parse_cookie_lang(cookie_header) → string_view** — по ';'-частям (trim): name = до '='; name == "seppia_lang" → trim(value). Иначе {}.
- **negotiate_accept_language(header) → string_view** — пусто → {}. best_code = ""; best_q = −1. По ','-элементам (trim): item пуст → skip. tag = до ';' (trim). q = 1.0; параметры после ';': kv = "q=" (регистронезависимая первая буква 'q'/'Q') → strtod; валидно [0, 1] → q = parsed; иначе q = 0.0. q > 0 → matched = normalize_lang_tag(tag); !empty && q > best_q → best_q = q, best_code = matched. return best_code.
- **escape_for_script_tag(raw) → string** — "< /" → "<\/"; "<!-" → "<\!--"; иначе посимвольно.

### Публичные функции
- **supported_locales()** — locale_table().
- **match_locale(raw)** — normalize_lang_tag(raw).
- **hud_labels(locale)** — code = normalize(locale); find_compiled(code) → entry->hud; иначе k_compiled_locales[0].hud.
- **locale_json_pack(locale)** — аналогично → entry->json_pack.
- **parse_query_param(query, key)** — по '&'-частям: eq = find('='); eq != npos && pair[0..eq) == key → return pair.substr(eq+1). Иначе {}.
- **pick_locale(query_lang, cookie_header, accept_language, default_lang)** — normalize(query_lang) не пуст → оно. Иначе normalize(parse_cookie_lang(cookie_header)) не пуст → оно. Иначе negotiate_accept_language(accept_language) не пуст → оно. Иначе !iequals(trim(default_lang), "auto") → normalize(default_lang) не пуст → оно. Иначе k_compiled_locales[0].code.
- **format_localized_html(html_template, locale, read_only) → string** — resolved = normalize(locale) не пуст ? оно : k_compiled_locales[0].code. pack = locale_json_pack(resolved).
  - locales_json = "[{\"code\":\"...\",\"name\":\"...\"},...]".
  - boot = "<script>window.__SEPPIA_I18N__={\"locale\":\"<resolved>\",\"readOnly\":<true|false>,\"locales\":<escape(locales_json)>,\"pack\":<escape(pack)>};</script>".
  - out = html_template. Slot "<!--SEPPIA_I18N-->": найден → replace; иначе "</head>" → insert перед; иначе insert в 0.
  - "<html lang=\"en\"" найден → replace на "<html lang=\"<resolved>\"".
  - return out.

## src/serve/media.h (129 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от image/image.h, seppia/engine.h, STL.

### Функция
- **bool fetch_remote_image_bytes(uri: string_view, deadline: steady_clock::time_point, cancel: CancelToken, out: vector<uint8>&, error_out: string&)**.

### enum class ImageSourceKind : uint8
- {data_uri = 0, base64 = 1, raw_bytes = 2}.

### Структуры
- **ImageCacheConfig** — {enabled = true; max_entries = 64; max_bytes = 64 MiB}.
- **ImageCacheStats** — {entries = 0; bytes = 0; hits/misses/evictions/bypasses: uint64 = 0}.
- **CachedImage** — {width_px = 0; height_px = 0; token_count = 0; pixel_hash: uint64 = 0; digest: PromptImageDigest{}; rgb: shared_ptr<const vector<uint8>>}.

### class ImageCache
- explicit ImageCache(ImageCacheConfig config = {}) noexcept; copy deleted.
- CachedImage decode_data_uri(uri, limits, tenant_ns = 0); decode_base64(b64, limits, tenant_ns = 0); decode_bytes(bytes, limits, tenant_ns = 0).
- void set_enabled(bool) noexcept; bool is_enabled() const noexcept; void clear() noexcept; ImageCacheStats stats() const noexcept.
- Приватно:
  - **Key** — {tenant_ns: uint64 = 0; kind: ImageSourceKind = data_uri; payload_sha256: array<uint64, 4>{}; payload_bytes: size_t = 0; max_tokens/max_side_px: int = 0; max_pixels: int64 = 0; max_decoded_bytes: size_t = 0; tile_px/grid_tile_px/grid_row_extra_tokens/grid_image_extra_tokens/grid_min_pixels/grid_max_tokens/grid_max_side_px: int = 0; resize_policy: image::ResizePolicy = area_u8; alpha_bg: image::AlphaBg = checkerboard}. operator== default.
  - **KeyHash** — size_t operator()(const Key&) const noexcept.
  - **Node** — {Key key; CachedImage value; size_t bytes = 0}.
  - static Key make_key(kind, payload, limits, tenant_ns) noexcept; static CachedImage wrap_decoded(image::Image) noexcept... (без noexcept в исходнике).
  - template <class DecodeFn> CachedImage get_or_decode(kind, payload, limits, tenant_ns, DecodeFn&&) noexcept... (без noexcept).
  - clear_locked() noexcept; evict_to_fit_locked(incoming_bytes) noexcept; active_locked() const noexcept.
  - Поля: mutable mutex mu_; ImageCacheConfig config_{}; list<Node> lru_; unordered_map<Key, list<Node>::iterator, KeyHash> index_; size_t cached_bytes_ = 0; uint64 hits_/misses_/evictions_/bypasses_ = 0.

## src/serve/media.cpp (246 строк)

Удалённая загрузка изображений по URL + LRU-кеш декодированных изображений. Неймспейс seppia::serve. Зависит от core/{log,math,url}.h, engine/kv_pool.h.

### bool fetch_remote_image_bytes(uri, deadline, cancel, out, error_out)
- cancel.is_requested() → false. now = steady_clock::now(); now ≥ deadline → error_out = "image URL fetch deadline exceeded"; false.
- remaining_ms = duration_cast<milliseconds>(deadline − now). fetch_options.timeout_ms = clamp<int64>(remaining_ms, 1, INT_MAX); fetch_options.cancel = cancel.
- try: fetched = url::fetch(uri, fetch_options). cancel.is_requested() → false. out = move(fetched.body); true.
- catch exception: cancel.is_requested() → false. !log::is_zdr() → log::warn "serve: image URL fetch rejected: <what>". error_out = "failed to fetch image URL". false.

### Анонимный неймспейс
- **as_bytes(text)** — span<const uint8>{reinterpret_cast(data), size}.

### ImageCache
- **ctor(config)** — config_ = config.
- **KeyHash::operator()(k)** — h = splitmix64(uint64(kind) ^ (uint64(payload_bytes) << 8) ^ splitmix64(tenant_ns)). По 4 словам payload_sha256: h = splitmix64(h ^ word). Затем splitmix64(h ^ uint64(uint32(max_tokens))); аналогично max_side_px, max_pixels, max_decoded_bytes, tile_px, grid_tile_px, grid_row_extra_tokens, grid_image_extra_tokens, grid_min_pixels, grid_max_tokens, grid_max_side_px; и (uint64(resize_policy) | (uint64(alpha_bg) << 8)). return size_t(h).
- **make_key(kind, payload, limits, tenant_ns)** — Key{tenant_ns, kind, payload_sha256 = sha256_bytes(payload), payload_bytes = payload.size(), max_tokens/max_side_px/max_pixels/max_decoded_bytes/tile_px из limits, grid_* из limits.grid, resize_policy = limits.grid.resize_policy, alpha_bg = limits.grid.alpha_bg}.
- **wrap_decoded(img)** — out.width/height_px; token_count = img.tokens(); pixel_hash = img.hash; rgb = make_shared<const vector<uint8>>(move(img.rgb)). img.grid.tile_px > 0 && width > 0 && height > 0 → out.digest = PromptImageDigest{grid = img.grid, sha256 = compute_image_rgb_digest(width, height, *rgb, img.grid), valid = true}. return out.
- **active_locked()** — config_.enabled && !log::is_zdr() && max_entries > 0 && max_bytes > 0.
- **clear_locked()** — index_.clear(); lru_.clear(); cached_bytes_ = 0.
- **evict_to_fit_locked(incoming_bytes)** — while !lru_.empty() && (lru_.size() ≥ max_entries || cached_bytes_ > max_bytes − incoming_bytes): back = lru_.back(); index_.erase(back.key); cached_bytes_ −= back.bytes; pop_back; ++evictions_.
- **get_or_decode(kind, payload, limits, tenant_ns, decode_fn)**:
  1. Под mu_: !active_locked() → (!lru_.empty() → clear_locked()); ++bypasses_; bypass = true. bypass → return wrap_decoded(decode_fn()).
  2. key = make_key(...). Под mu_: !active_locked() → clear + ++bypasses_ + bypass = true; иначе index_.find(key): найдено → lru_.splice(begin, it->second); ++hits_; return value. Иначе ++misses_.
  3. bypass → return wrap_decoded(decode_fn()).
  4. decoded = wrap_decoded(decode_fn()). entry_bytes = decoded.rgb ? rgb->size() : 0.
  5. Под mu_: !active_locked() → clear; return decoded. entry_bytes > max_bytes → return decoded. Повторный find(key) → splice + return value.
  6. evict_to_fit_locked(entry_bytes). lru_.push_front(Node{key, decoded, entry_bytes}). try index_.emplace(lru_.front().key, lru_.begin()) catch → pop_front; throw. cached_bytes_ += entry_bytes. return decoded.
- **decode_data_uri(uri, limits, tenant_ns)** — get_or_decode(data_uri, as_bytes(uri), ..., [&]{ image::decode_data_uri(uri, limits) }).
- **decode_base64(b64, limits, tenant_ns)** — get_or_decode(base64, as_bytes(b64), ..., [&]{ raw = image::decode_base64(b64); view = raw; image::decode(view, limits) }).
- **decode_bytes(bytes, limits, tenant_ns)** — get_or_decode(raw_bytes, bytes, ..., [&]{ image::decode(bytes, limits) }).
- **set_enabled(enabled)** — под mu_: config_.enabled = enabled; !enabled → clear_locked().
- **is_enabled()** — под mu_: active_locked().
- **clear()** — под mu_: clear_locked().
- **stats()** — под mu_: {entries = lru_.size(), bytes = cached_bytes_, hits, misses, evictions, bypasses}.

## src/serve/metrics.h (153 строки)

`#pragma once`. Неймспейс seppia::serve. Зависит от core/string_map.h, seppia/engine.h, serve/{protocol,router}.h, STL.

### enum class RejectReason : uint8
- {bad_request = 0, unauthorized, forbidden, unknown_model, not_found, conflict, length_required, payload_too_large, header_too_large, rate_limit, server_busy, draining, internal_error, count}.

### struct Histogram
- k_max_buckets = 16. explicit Histogram(span<const double> bounds_in) noexcept.
- void observe(double value_s) noexcept; double quantile(double q) const noexcept; uint64_t count() const noexcept; double sum_s() const noexcept; span<const double> bounds() const noexcept; uint64_t bucket_at(size_t idx) const noexcept.
- Приватно: span<const double> bounds_; array<atomic<uint64>, k_max_buckets + 1> buckets_{}; atomic<uint64> sum_us_{0}.

### struct RuntimeLimits
- {max_queue = 64; max_batch = 1; max_connections = 1024; rpm_limit = 0; tpm_limit = 0}.

### class Metrics
- Metrics(); copy deleted.
- void register_model(string_view model_id).
- observe_ttft/observe_tpot/observe_itl/observe_queue_wait/observe_e2e(double seconds) noexcept → ttft_/tpot_/itl_/queue_wait_/e2e_.observe.
- ttft_histogram()/tpot_histogram()/itl_histogram()/queue_wait_histogram()/e2e_histogram() → const Histogram&.
- set_draining(bool) noexcept (release); is_draining() const noexcept (acquire).
- set_runtime_limits(const RuntimeLimits&) noexcept; set_running(model_id, int); set_waiting(model_id, int); running_peak(model_id) → int; waiting_peak(model_id) → int.
- record_rejection(RejectReason) noexcept; record_request(model_id, ApiProtocol, FinishReason); record_cancellation(model_id, CancelReason); record_tokens(model_id, prompt_tokens, reused_tokens, generated_tokens, reuse = extend, reuse_location = host_ram); record_spec(model_id, draft_tokens, accepted_tokens, accept_rate); record_preemptions(model_id, uint64 delta).
- string format_prometheus(const ModelRouter* router = null, span<const int> gpu_devices = {}) const.
- static string escape_label(string_view raw).
- Приватно: k_proto_count = 4; k_finish_count = 4; k_cancel_src_count = 4.
- **ModelCounters** — атомарные: prefix_hits_l1/l2/l3, prefix_queries_tokens, prompt_tokens, generated_tokens, spec_draft_tokens, spec_accepted_tokens, spec_accept_rate_milli, preemptions (uint64); running_peak, waiting_peak (int); requests[4·4]; cancellations[4].
- find_or_fallback(model_id) → ModelCounters*; static atomic_fetch_max(atomic<int>&, int) noexcept; static atomic_fetch_max_u64(atomic<uint64>&, uint64) noexcept.
- Поля: Histogram ttft_/tpot_/itl_/queue_wait_/e2e_; atomic<bool> draining_{false}; atomic<int> lim_max_queue_{64}/lim_max_batch_{1}/lim_max_connections_{1024}/lim_rpm_{0}/lim_tpm_{0}; array<atomic<uint64>, RejectReason::count> rejections_{}; mutable mutex models_mu_; StringMap<unique_ptr<ModelCounters>> model_counters_; mutable ModelCounters fallback_counters_.

## src/serve/metrics.cpp (903 строки)

Prometheus-экспорт метрик + гистограммы латентностей. Неймспейс seppia::serve. Зависит от core/perf.h, serve/telemetry.h.

### Анонимный неймспейс
- k_ttft_bounds (12) = {0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0}.
- k_token_bounds (10) = {0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0}.
- k_queue_bounds (13) = {0.01..60.0, 120.0}. k_e2e_bounds (11) = {0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0}.
- **RejectMeta** {code, reason}; k_reject_meta (13): {400, bad_request}, {401, unauthorized}, {403, forbidden}, {404, unknown_model}, {404, not_found}, {409, conflict}, {411, length_required}, {413, payload_too_large}, {431, header_too_large}, {429, rate_limit}, {503, server_busy}, {503, draining}, {500, internal_error}.
- k_proto_labels = {chat_completions, completions, anthropic_messages, openai_responses}. k_finish_labels = {stop, length, ctx_limit, cancelled}. k_cancel_source_labels = {client_disconnect, admin, timeout, shutdown}.
- **protocol_index(ApiProtocol)** — 0/1/2/3; default 0.
- **cancel_source_index(CancelReason)** — client_disconnect → 0; admin_cancel → 1; timeout → 2; shutdown → 3; none/stop_sequence → −1.
- **append_fixed(out, v, precision)** — safe = isfinite ? v : 0; to_chars fixed precision; ec OK → append; иначе "0".
- **append_general(out, v, precision)** — то же с chars_format::general.
- **append_header(out, name, help, type)** — "# HELP <name> <help>\n# TYPE <name> <type>\n".
- **format_histogram(out, name, help, h)** — header histogram. cumulative = 0; по bound i: cumulative += h.bucket_at(i); "<name>_bucket{le=\"<bound:6>\"} <cumulative>\n". cumulative += bucket_at(size). "<name>_bucket{le=\"+Inf\"} <cumulative>\n". "<name>_sum <sum_s:6>\n". "<name>_count <cumulative>\n".
- **KvTierRow** — {model; tier: const char*; ratio: double; used: size_t; cap: size_t}.
- **format_kv_metrics(out, snapshots)** — по snapshot: model_label = escape_label(id). l1_ratio = live && max_ctx > 0 ? clamp(used_ctx/max_ctx, 0, 1) : 0. l1_cap = max(kv_bytes, kv_vmm_reserved_bytes); l1_used = kv_vmm_committed_bytes > 0 ? оно : size_t(l1_ratio·l1_cap); l1_cap > 0 && l1_used > l1_cap → l1_cap = l1_used. row {model, "l1_vram", ratio, used, cap}. parking.host → row {"l2_ram", clamp(used/budget, 0, 1), used, budget}. parking.disk → row {"l3_disk", ...}.
  - seppia_kv_cache_usage_ratio (gauge): "{model, tier} <ratio:6>". seppia_kv_cache_bytes (gauge): used. seppia_kv_cache_capacity_bytes (gauge): cap.
- **append_header(out, name, help, type, items, emit)** — шаблон: header + по item emit(item, name).
- **append_model_int/u64/fixed(out, name, model_id, val[, precision])** — "<name>{model=\"<escaped>\"} <val>\n".
- **format_gpu_section(out, devices)** — devices пуст → return. samples = [(to_string(d), telemetry::sample_gpu(d))]. gpu_u64/gpu_fixed лямбды (optional-гейты).
  - seppia_gpu_vram_used_bytes / vram_total_bytes (gauge, u64). seppia_gpu_sm_utilization_ratio / mem_utilization_ratio (gauge, util_pct/100 с precision 4). seppia_gpu_temp_celsius (gauge u64). seppia_gpu_power_watts / power_limit_watts (gauge fixed 3).
  - seppia_gpu_throttle_active (gauge): по 4 reasons {thermal, sw_thermal, power, hw_slowdown} → 1/0.
  - seppia_gpu_ecc_errors_total (counter): corrected/uncorrected (если has_value).
- **format_perf_gates(out, snapshots)** — seppia_perf_gate_active (gauge): по snapshot.live: 10 гейтов {decode_graph, spec_graph, mega_graph, wide_suffix, batch_tree, l2_hints, l2_persist, prefill_gemm_pin, sliding_l2_split, moe_mma}; active = val->starts_with("ON") → 1/0.
  - any_spill = any(live->spill.is_active). !any_spill → return.
  - seppia_spill_hit_ratio (gauge): {model, mode: name_of(spill.mode)} hit_pct/100 (fixed 4). seppia_spill_cpu_misses_total / seppia_spill_promotions_total / seppia_spill_crossover_tokens (counter/gauge/counter) по активным spill-моделям.
- **format_perf_notes(out, snapshots)** — format_perf_gates(...). merged map<string, uint64>. add_note(tag, count): count == 0 → skip; найден → +=; merged.size() ≥ perf::k_max_perf_note_tags → merged["other"] += count; иначе emplace. По perf::state().snapshot_notes() и по snapshot.live->perf_gates.fallback_notes. seppia_perf_fallback_notes_total (counter): {tag} count.
- **ModelCounterSnapshot** — {id; hits_l1/l2/l3; queries; prompt; generated; spec_draft; spec_accepted; spec_accept_rate: double; preemptions; requests[16]; cancels[4]}.
- **format_model_counter_snaps(out, counter_snapshots)** — seppia_requests_total (counter): по proto × finish (value == 0 → skip): {model, protocol, finish} value. seppia_requests_cancelled_total (counter): по 4 source. seppia_preemptions_total. seppia_prefix_cache_hits_tokens_total: {tier=l1_vram/l2_ram/l3_disk}. seppia_prefix_cache_queries_tokens_total. seppia_tokens_prompt_total. seppia_tokens_generated_total. seppia_spec_draft_tokens_total. seppia_spec_accepted_tokens_total. seppia_spec_accept_rate (gauge, fixed 4).

### Histogram
- **ctor(bounds_in)** — bounds_ = bounds_in.
- **observe(value_s)** — !isfinite || < 0 → return. idx = bounds_.size(); по i: value_s ≤ bounds_[i] → idx = i; break. buckets_[idx].fetch_add(1, relaxed). us = min(value_s·1e6, UINT64_MAX/2). CAS-цикл: sum_us_ += add_us; переполнение → store(UINT64_MAX).
- **bucket_at(idx)** — idx > bounds_.size() → 0; buckets_[idx] (relaxed).
- **count()** — сумма buckets_[0..size] (relaxed).
- **sum_s()** — sum_us_·1e−6.
- **quantile(q)** — !isfinite(q) || bounds пуст → 0. q ≤ 0 → 0. cq = clamp(q, 0, 1). snap[0..n] = buckets; total. total == 0 → 0. rank = cq·total. cum_prev = 0; по i < n: cum = cum_prev + snap[i]; cum ≥ rank → lo = i == 0 ? 0 : bounds[i−1]; hi = bounds[i]; frac = snap[i] > 0 ? (rank − cum_prev)/snap[i] : 0; return lo + (hi − lo)·clamp(frac, 0, 1). cum_prev = cum. Конец → bounds[n−1].

### Metrics
- **Metrics()** — ttft_(k_ttft_bounds), tpot_(k_token_bounds), itl_(k_token_bounds), queue_wait_(k_queue_bounds), e2e_(k_e2e_bounds).
- **escape_label(raw)** — '\\' → "\\\\"; '"' → "\\\""; '\n' → "\\n"; '\r'/'\0' → пропуск; иначе символ.
- **atomic_fetch_max(dst, val)** — CAS-цикл: val > cur → store val. **atomic_fetch_max_u64** — аналогично.
- **register_model(model_id)** — пусто → return. Под models_mu_: !contains → emplace(id, make_unique<ModelCounters>()).
- **find_or_fallback(model_id)** — Под models_mu_: find → .get(); иначе &fallback_counters_.
- **set_runtime_limits(limits)** — store (relaxed) lim_max_queue_/lim_max_batch_/lim_max_connections_/lim_rpm_/lim_tpm_.
- **set_running(model_id, running)** — atomic_fetch_max(running_peak, running). **set_waiting** — аналогично waiting_peak.
- **running_peak/waiting_peak(model_id)** — load (relaxed) соответствующего пика.
- **record_rejection(reason)** — index < rejections_.size() → fetch_add(1, relaxed).
- **record_request(model_id, protocol, finish)** — proto_index = protocol_index; finish_index = min(finish, k_finish_count−1); requests[proto·4 + finish].fetch_add(1).
- **record_cancellation(model_id, reason)** — source_index < 0 → return; cancellations[source_index].fetch_add(1).
- **record_tokens(model_id, prompt_tokens, reused_tokens, generated_tokens, reuse, reuse_location)** — safe_prompt = max(0, prompt); safe_reused = clamp(reused, 0, safe_prompt). safe_prompt > 0 → prompt_tokens += safe_prompt; prefix_queries_tokens += safe_prompt. safe_reused > 0 → reuse == parked ? (location == disk ? prefix_hits_l3 : prefix_hits_l2) : prefix_hits_l1 += safe_reused. generated_tokens > 0 → generated_tokens += generated.
- **record_spec(model_id, draft_tokens, accepted_tokens, accept_rate)** — draft > 0 → spec_draft_tokens += draft. accepted > 0 → spec_accepted_tokens += accepted. isfinite(accept_rate) && ≥ 0 → spec_accept_rate_milli = uint64(accept_rate·1000) (store, relaxed).
- **record_preemptions(model_id, delta)** — delta > 0 → preemptions += delta.
- **format_prometheus(router, gpu_devices) → string** — out.reserve(8192). snaps = router ? router->list() : {}.
  - По snaps: find_or_fallback; atomic_fetch_max(running_peak, queue.running); (waiting_peak, queue.waiting); live → atomic_fetch_max_u64(preemptions, live->preemptions).
  - snap_int/snap_fixed лямбды (append_model_int / append_model_fixed precision 3).
  - gauges: seppia_requests_running (queue.running), seppia_requests_waiting (queue.waiting), seppia_requests_parked (live ? max(0, parked_requests) : 0), seppia_requests_running_peak / seppia_requests_waiting_peak (пики из счётчиков), seppia_batch_size_current (live ? batch_size_current : queue.running), seppia_batch_size_max (live ? max(1, batch_size_max) : 1), seppia_live_prefill_tok_s / seppia_live_decode_tok_s (fixed 3), seppia_moe_cache_slots_live / slots_max, seppia_kv_mapped_pages / seppia_kv_reserved_pages.
  - format_kv_metrics(out, snaps).
  - seppia_model_loaded (gauge): по snaps {model, state: name_of(phase)} 1.
  - seppia_server_draining (gauge): draining_ ? 1 : 0.
  - seppia_runtime_limit (gauge): {name=max_queue/max_batch/max_connections/rpm_limit/tpm_limit} значения.
  - seppia_requests_rejected_total (counter): по 13 meta {code, reason} значения.
  - counter_snapshots: под models_mu_ — по model_counters_: ModelCounterSnapshot (все атомы relaxed; spec_accept_rate = milli/1000). sort по id.
  - format_model_counter_snaps(out, counter_snapshots).
  - devices = gpu_devices; пусто → по snaps.device_indices (уникальные). sort + unique.
  - format_gpu_section(out, devices). format_perf_notes(out, snaps).
  - format_histogram: seppia_ttft_seconds (ttft_), seppia_tpot_seconds (tpot_), seppia_itl_seconds (itl_), seppia_request_queue_time_seconds (queue_wait_), seppia_e2e_request_latency_seconds (e2e_).
  - return out.

## src/serve/openai.h (156 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от engine/scheduler.h, image/image.h, seppia/engine.h, text/{chat,grammar,tokenizer}.h, nlohmann/json.

### Типы и структуры
- using Json = nlohmann::ordered_json.
- **BadRequest : runtime_error** — ctor(message, param = nullopt, status = 400); поля param (optional<string>), status (int).
- **RequestCancelled : runtime_error** — конструкторы наследуются.
- **Bound** — {double value; const char* text}.
- **ImageOptions** — {enabled = true; allow_remote_urls = true; limits: image::Limits{}; max_images = 16; max_total_tokens = 32768; fetch_total_timeout_ms = 15000}.
- **CacheBreakpointPlan** — {array<int, 4> message_indices{−1,−1,−1,−1}; count = 0; has_tools_breakpoint = false}.
- **ChatRequest** — {prompt_ids; prefill_ids; images: vector<PromptImage>; checkpoint_splits: array<int,4>{0,0,0,0}; checkpoint_split_count = 0; has_explicit_cache_control = false; max_new_tokens = 0; sampling{}; stop: vector<string>; tools: Json; tool_choice: text::ToolChoice{}; parallel_tool_calls = true; enable_thinking = true; thinking_budget_tokens: optional<int>; response_format: text::ResponseFormat{}; stream = false; include_usage = false; want_logprobs = false; logprobs_top_k = 0; is_legacy_completions = false; echo_prefix; suffix; cache_prompt = true}.
- **ParseOptions** — {structured_outputs = true; check_room = true; cache_plan: const CacheBreakpointPlan* = null; default_effort: string_view{}; cancel{}; image_cache: ImageCache* = null; tenant_ns = 0; cache_prompt_allowed = true}.

### Функции (объявления)
- void validate_chat_body_cheap(body, structured_outputs); void validate_completions_body_cheap(body); void validate_service_tier(value); void validate_prompt_cache_key(value).
- const Json* find_non_null(body, key); optional<bool> parse_bool_field(body, key); optional<int64> parse_int_field(body, key, lo = nullopt, hi = nullopt); optional<double> parse_float_field(body, key, lo, hi); vector<pair<int32, float>> parse_logit_bias(body, vocab_size); void parse_sampling_fields(body, defaults, vocab_size, out); vector<string> parse_stop_field(body); void parse_stream_options(body, stream, include_usage).
- ChatRequest parse_request(body, fmt, max_model_len, defaults = {}, image_options = {}, options = {}); ChatRequest parse_completions_request(body, fmt, max_model_len, defaults = {}, supports_prompt_logprobs = false).
- Json error_body(status, message, param = nullopt); Json delta_json(delta); Json timings_json(stats); Json chunk_json(id, created, model_id, delta, finish_reason, include_usage, logprobs = null, tok = null); Json usage_chunk_json(id, created, model_id, prompt_tokens, completion_tokens, cached_tokens = 0, reasoning_tokens = 0); Json completion_json(id, created, model_id, result, prompt_tokens, completion_tokens, cached_tokens = 0, logprobs = null, tok = null); Json legacy_completion_json(...); Json legacy_chunk_json(...); Json legacy_usage_chunk_json(...).
- string dump(const Json& value).

## src/serve/openai.cpp (1283 строки)

Парсинг OpenAI chat/completions-запросов + форматирование ответов. Неймспейс seppia::serve. Зависит от core/{log,parse}.h, serve/{media,protocol}.h, seppia/{draft,edit,kv}.h, text/{pyjson,unicode}.h.

### Анонимный неймспейс (часть 1)
- **range_message(key, lo, hi)** — "'<key>' must be in [<lo.text|None>, <hi.text|None>]".
- **saturate_i64(v)** — ≥ 2^63 → INT64_MAX; ≤ −2^63 → INT64_MIN; иначе int64(v).
- **clamp_int(v)** — clamp<int64>(v, INT_MIN, INT_MAX) → int.
- **ImagePart** — {where: string; uri: const string*; base64: const string*}.
- **is_image_part(part)** — object && type ∈ {image_url, input_image, image}.
- **trim_excess_images(messages, max_images, total) → Json** — keep = max_images; dropped = total − keep. По messages: content array → image parts: seen < keep → kept; иначе last_dropped_msg = i, found_dropped = true; ++seen. Не-image → kept всегда. note = "[Note: the user attached <total> images, but only up to <keep> are supported; the first <keep> images were provided and <dropped> extra were omitted.]". found_dropped → trimmed[last_dropped_msg].content.push_back({type: text, text: note}). log::warn "serve: request attached ...". return trimmed.
- **collect_images(messages) → vector<ImagePart>** — !array → пусто. По messages (object, content array): image parts. role не user/tool → BadRequest "image content parts are only supported in user and tool messages (got role '<r>')". where = "messages[i].content[j]". uri: part["image_url"].object ? string_at(*url, "url") : string_at(part, "image_url"); затем string_at(part, "image"); string_at(part, "url"); source.object: type == "base64" → base64 = string_at(*source, "data"); type == "url" → uri = string_at(*source, "url"). !uri && !base64 → BadRequest "<where>: an image part needs a data: URI or https:// URL (image_url.url)". push.
- **ExpandedImageSpan** — {start_pos = 0; token_count = 0}.
- **decode_uncached_image(img) → CachedImage** — width/height/token_count = img.tokens()/pixel_hash = img.hash; rgb = make_shared(move(img.rgb)). (digest не заполняется.)
- k_max_request_image_rgb_bytes = 512 MiB.
- **expand_images(parts, options, placeholder_id, image_start_id, image_end_id, cancel, image_cache, tenant_ns, ids, images, spans_out)** — placeholders = count(ids, placeholder_id); != parts.size() → BadRequest "message text must not contain the image placeholder token in a request with images". fetch_deadline = now + max(1, fetch_total_timeout_ms) ms. По part: cancel.is_requested() → RequestCancelled "request cancelled during image expansion".
  - part.uri: "data:" (icase) → image_cache ? decode_data_uri(uri, limits, tenant) : decode_uncached_image(decode_data_uri(uri, limits)). "https://" → zdr → BadRequest "remote image URLs are disabled in ZDR mode"; !allow_remote_urls → BadRequest "remote image URLs are disabled on this server"; fetch_remote_image_bytes → cancel → RequestCancelled "request cancelled during image URL fetch"; fail → BadRequest "<where>: <fetch_error>". decode_bytes/decode. Иначе → BadRequest "<where>: image URL must be a data: URI or https:// URL".
  - part.base64 → decode_base64 (через кеш или инлайн: decode_base64 → decode).
  - catch image::Error → BadRequest "<where>: <what>".
  - total_image_tokens += token_count. img_rgb_bytes = rgb ? size : 0. img_rgb_bytes > 512 MiB || total > 512 MiB − img → BadRequest "decoded images in request exceed maximum memory limit of 512 MiB". total_image_tokens > max_total_tokens → BadRequest "the images of the request take <n> tokens; at most <max> are accepted".
  - expanded: extra_wrap = ((start ≥ 0) + (end ≥ 0))·decoded.size(). reserve(ids.size() + total_image_tokens + extra_wrap). spans_out.clear/reserve. next = 0. По id: != placeholder → push. Иначе img = decoded[next++]; wrap_start = expanded.size(); start ≥ 0 → push(start); entry{token_pos = expanded.size(), height_px, width_px}; по k < token_count: push(image::token_id(img.pixel_hash, k)); end ≥ 0 → push(end); spans_out.push({wrap_start, expanded.size() − wrap_start}); entry.rgb = move(img.rgb); entry.cached_digest = img.digest; images.push(move(entry)). ids = move(expanded).
- **expand_prefix_images(unexpanded_prefix, placeholder_id, full_expanded_ids, spans, expanded_out) → bool** — spans пусты || placeholder < 0 → assign(prefix); true. img_count = 0; total_len = prefix.size(). По id == placeholder: img_count ≥ spans.size() → false; span = spans[img_count++]; start < 0 || count < 0 || start + count > full.size() → false; total_len += count − 1. reserve(total_len). image_index = 0. По id: != placeholder → push. Иначе span = spans[image_index++]; insert full[start..start+count). true.
- **usage_json(prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens)** — clamped_cached = clamp(cached, 0, max(0, prompt)); clamped_reasoning = clamp(reasoning, 0, max(0, completion)). {prompt_tokens, completion_tokens, total_tokens = сумма, prompt_tokens_details: {cached_tokens}, completion_tokens_details: {reasoning_tokens}}.
- **parse_response_format(body, structured_outputs) → text::ResponseFormat** — rf = find_non_null("response_format"); нет → out{}. !is_object → BadRequest "response_format must be an object". kind = string_at(*rf, "type"); нет → "response_format.type must be a string". "text" → out. Не json_object/json_schema → "unsupported response_format.type: <k>". !structured_outputs → "response_format structured outputs are disabled (--structured-outputs off)". json_object → out.kind = json_object. json_schema → js = rf["json_schema"]; нет/не object → BadRequest. name (find_non_null): не строка/пуст → BadRequest "json_schema.name must be a non-empty string". schema: нет/не object → BadRequest "json_schema.schema must be an object". strict (find_non_null): !boolean → BadRequest; is_strict = bool. out.kind = json_schema; out.schema_json = schema->dump(); out.is_strict.
- **reject_unsupported_fields(body)** — "model" задан: !string → BadRequest. "prompt_cache_key" → validate_prompt_cache_key. "service_tier" → validate_service_tier. "audio"/"prediction"/"web_search_options" заданы → BadRequest "'<k>' is not supported". "modalities" задан: !array → BadRequest; по entry: не строка или != "text" → BadRequest "only 'text' output modality is supported". "functions"/"function_call" заданы → BadRequest "deprecated '<k>' is not supported; use 'tools' and 'tool_choice'". "store" задан: !boolean → BadRequest; true → BadRequest "'store=true' is not supported on this stateless server".
- **parse_tool_choice(body, tools_ptr, structured_outputs) → text::ToolChoice** — tc = find_non_null("tool_choice"); нет → choice{}. is_string: "auto" → auto_mode; "none" → none; "required" → required; иначе BadRequest "unsupported 'tool_choice': <s>". !is_object → BadRequest "'tool_choice' must be a string or an object".
  - available: tools_ptr array → по t (object): fn = t["function"] (object → &*fn, иначе &t); name = string_at(*obj, "name"); не пуст → available.push.
  - tc object: type == "allowed_tools" → mode = string_at("mode"); нет или не auto/required → BadRequest "'tool_choice.mode' must be 'auto' or 'required'". tools = tc["tools"]; нет/не array → BadRequest "'tool_choice.tools' must be an array". По entry: !object → BadRequest; type != "function" → BadRequest "must have type 'function'"; name = fn["name"] или entry["name"]; нет/пуст → BadRequest "requires a function name"; не в available → BadRequest "allowed tool '<name>' is not in 'tools'"; дубликат → skip. subset пуст: mode == required → BadRequest "allowed_tools with mode='required' requires at least one tool"; иначе choice.kind = none; return. Иначе choice.kind = allowed_tools; require_tool = (mode == required); allowed_names = subset.
    - Иначе (object, не allowed_tools): fn = tc["function"]; name = fn["name"]; type != "function" || name нет/пуст → BadRequest "'tool_choice' object must be {\"type\": \"function\", \"function\": {\"name\": \"...\"}}". choice.kind = named; function_name = name.
  - !tools_ptr || !array || пуст → BadRequest "'tool_choice' requires a non-empty 'tools' list". available пуст → BadRequest "'tool_choice' requires at least one valid function in 'tools'". named && function_name не в available → BadRequest "tool_choice function '<name>' is not in 'tools'". !structured_outputs → BadRequest "constrained 'tool_choice' requires structured outputs (--structured-outputs on)".

### Публичные парсеры/валидаторы
- **validate_service_tier(value)** — !string → BadRequest "'service_tier' must be a string". Не ∈ {auto, default, flex, scale, priority} → BadRequest "unsupported 'service_tier': <sv>".
- **validate_prompt_cache_key(value)** — !string → BadRequest. size > 256 → BadRequest "must be at most 256 characters".
- **find_non_null(body, key)** — find; end || is_null → null; иначе &*it.
- **parse_bool_field(body, key)** — нет → nullopt. !boolean → BadRequest "'<key>' must be a boolean". Иначе bool.
- **parse_int_field(body, key, lo, hi)** — нет → nullopt. is_boolean || !is_number || (float && trunc != value) → BadRequest "'<key>' must be an integer". unsigned → min(uint64, INT64_MAX); integer → get<int64>; float → saturate_i64. (lo && value < lo) || (hi && value > hi) → BadRequest range_message. Иначе value.
- **parse_float_field(body, key, lo, hi)** — нет → nullopt. boolean/!number → BadRequest "'<key>' must be a number". !isfinite || вне [lo, hi] → BadRequest range_message. Иначе value.
- **parse_logit_bias(body, vocab_size)** — lb = find_non_null("logit_bias"); нет → пусто. !object → BadRequest "'logit_bias' must be an object mapping token IDs to biases". size > k_max_logit_bias → BadRequest "exceeds maximum of <N> entries". По парам (key, val): key пуст || key[0] не цифра || (size > 1 && key[0] == '0') → BadRequest "invalid token id". from_chars; invalid_argument || ptr != last → BadRequest. ec != {} || token < 0 || ≥ vocab → BadRequest "out of range [0, vocab)". val boolean/!number → BadRequest "bias value ... must be a number". !isfinite || < −100 || > 100 → BadRequest "values must be in [-100.0, 100.0]". push (int32(token), float(bias)).
- **parse_sampling_fields(body, defaults, vocab_size, out)** — temperature = parse_float_field("temperature", [0, 2]).value_or(defaults.temperature). top_p = parse_float_field("top_p", [0, 1]).value_or(defaults.top_p); ≤ 0 → BadRequest "'top_p' must be in (0, 1]". top_k = parse_int_field("top_k", lo = −1): задан && > 0 → clamp_int; задан && ≤ 0 → nullopt; не задан → defaults.top_k. min_p = [0, 1]. presence_penalty/frequency_penalty = [−2, 2]. repeat_penalty = parse_float_field("repeat_penalty", [0, ∞)); repetition_penalty = аналог; ≤ 0 → BadRequest "must be > 0"; оба заданы && |diff| > 1e−6 → BadRequest "must match when both are set". out.repeat_penalty = rp ?? rep_p ?? defaults.repeat_penalty. repeat_last_n = parse_int_field("repeat_last_n", lo = −1) → clamp_int; иначе defaults. out.logit_bias = parse_logit_bias(body, vocab_size). seed = parse_int_field("seed") → uint64.
- **parse_stop_field(body)** — "stop": строка → [string]; массив всех строк → все; иначе BadRequest "'stop' must be a string or a list of strings".
- **parse_stream_options(body, stream, include_usage)** — "stream": !boolean → BadRequest; stream = bool. "stream_options": !object → BadRequest; !stream → BadRequest "'stream_options' may only be set when 'stream' is true"; "include_usage": !boolean → BadRequest; include_usage = bool.

### Анонимный неймспейс (часть 2)
- **validate_common_sampling_cheap(body, full_penalties)** — n != 1 → BadRequest "only n=1 is supported". best_of != 1 → аналогично. max_tokens (lo = 1). temperature [0, 2]. top_p [0, 1]; ≤ 0 → BadRequest. full_penalties: max_completion_tokens (1), top_k (−1), min_p [0, 1], presence_penalty [−2, 2], frequency_penalty [−2, 2], repeat_penalty ≥ 0 (> 0 иначе BadRequest), repetition_penalty аналогично. parse_stop_field. parse_stream_options.

### void validate_chat_body_cheap(body, structured_outputs)
- reject_unsupported_fields(body). messages: нет/!array/пуст → BadRequest "'messages' must be a non-empty list". tools: задан && !array → BadRequest "'tools' must be a list". tc = parse_tool_choice(body, tools_ptr, structured_outputs). rf = parse_response_format(body, structured_outputs). tc.is_constrained() && rf.is_constrained() → BadRequest "'tool_choice' cannot be combined with constrained 'response_format'". validate_common_sampling_cheap(body, true).

### void validate_completions_body_cheap(body)
- prompt: нет → BadRequest "'prompt' is required". !string && !array → BadRequest "'prompt' must be a string or an array". validate_common_sampling_cheap(body, false).

### ChatRequest parse_request(body, fmt, max_model_len, defaults, image_options, options)
- reject_unsupported_fields(body). n != 1 → BadRequest. best_of != 1 → BadRequest.
- kwargs = {}; "chat_template_kwargs" задан && text::py::truthy → !object → BadRequest "'chat_template_kwargs' must be an object"; kwargs = *it.
- effort = kwargs.contains("reasoning_effort") ? kwargs["reasoning_effort"] : Json(); kwargs.erase("reasoning_effort"). find_non_null(body, "reasoning_effort") → effort = *re.
- et = find_non_null(kwargs, "enable_thinking") ?? find_non_null(body, "enable_thinking"). enable_thinking = true; et задан: !boolean → BadRequest; иначе bool.
- effort.is_null() && !options.default_effort.empty() → def = trim(default_effort); disables = iequals(def, "none"/"off"); !def.empty() && (et == null || (enable_thinking && !disables)) → effort = string(def).
- !et && effort.is_string() → lowered = lower(trim); "none"/"off" → enable_thinking = false. kwargs.erase("enable_thinking").
- messages = body.find("messages"). tools_ptr = find_non_null("tools"); задан && !array → BadRequest "'tools' must be a list".
- tool_choice = parse_tool_choice(body, tools_ptr, options.structured_outputs). response_format = parse_response_format(body, options.structured_outputs). Оба constrained → BadRequest "'tool_choice' cannot be combined with constrained 'response_format'".
- chat_opts: reasoning_effort = move(effort); enable_thinking; template_kwargs = move(kwargs); force_tool_call = tool_choice.forces_tool_call(); constrain_json = response_format.is_constrained(); json_schema → response_json_schema = schema_json.
- msg_ref = messages == end ? k_absent : *messages; tools_ref аналогично.
- image_parts = collect_images(msg_ref). !empty && !image_options.enabled → BadRequest "this server does not take images (vision is disabled)". !empty && max_images ≤ 0 → BadRequest "the request has <n> images; at most 0 are accepted".
- max_images > 0 && image_parts.size() > max_images → trimmed_messages = trim_excess_images(msg_ref, max_images, size); image_parts.resize(max_images); render_messages = &trimmed_messages. Иначе render_messages = &msg_ref.
- cache_prompt_requested = options.cache_prompt_allowed && !log::is_zdr() && parse_bool_field("cache_prompt").value_or(true). chat_opts.tenant_ns = options.tenant_ns; chat_opts.cache_prompt = cache_prompt_requested.
- rendered = fmt.render(*render_messages, tools_ref, chat_opts). request.cache_prompt = cache_prompt_requested. image_spans. placeholder_id = fmt.image_placeholder_id().
- !image_parts.empty() → expand_images(image_parts, image_options, placeholder_id, fmt.image_start_id(), fmt.image_end_id(), options.cancel, request.cache_prompt ? options.image_cache : null, options.tenant_ns, rendered.ids, request.images, image_spans).
- room = max_model_len − rendered.ids.size(). options.check_room && room ≤ 0 → BadRequest "prompt has <n> tokens, which exceeds the model's maximum context length of <m> tokens (context_length_exceeded)".
- max_tokens = parse_int_field("max_completion_tokens", lo = 1) ?? parse_int_field("max_tokens", lo = 1).
- parse_sampling_fields(body, defaults, vocab_size, request.sampling).
- "parallel_tool_calls": задан → !boolean → BadRequest; request.parallel_tool_calls = bool.
- "thinking_budget_tokens" (lo = 1) → request.thinking_budget_tokens = clamp_int.
- request.stop = parse_stop_field(body). parse_stream_options(body, request.stream, request.include_usage).
- request.tool_choice = tool_choice. !parallel_tool_calls && kind == auto_mode && !response_format.is_constrained() && options.structured_outputs && tools_ref.is_array() && !empty → tool_choice.enforce_single_call = true.
- request.enable_thinking; request.response_format; request.max_new_tokens = min(max_tokens.value_or(room), room). tools_ref.is_array() → request.tools = tools_ref.
- request.cache_prompt → checkpoint splits:
  - last_user_index = последний индекс message с role == "user".
  - try_render_split(slice, prev_split, max_split_exclusive) → bool: prefix_rendered = fmt.render(slice, tools_ref, chat_opts) (catch ChatError → false). unexpanded_split = ids.size() − gen_prompt_tokens. gen_prompt_tokens > 0 && placeholder ≥ 0 && найден placeholder в [max(0, unexpanded_split), end) → unexpanded_split = ids.size(). ≤ 0 → false. unexpanded_span = ids[0..unexpanded_split). !expand_prefix_images(span, placeholder, rendered.ids, image_spans, expanded_prefix) → false. split_pos = expanded_prefix.size(); ≤ prev_split || ≥ max_split_exclusive || > rendered.ids.size() → false. equal(expanded_prefix, rendered.ids.begin()) → checkpoint_splits[count++] = split_pos; prev_split = split_pos; true. Иначе false.
  - append_prefix_split(message_index, prev_split, max_split_exclusive): count ≥ 4 || !array || index < 0 || ≥ size → return. slice = messages[0..index]. try_render_split → return. index < last_user_index → strip из assistant-сообщений ключи "reasoning_content"/"reasoning"/"thinking"; stripped → try_render_split ещё раз.
  - has_plan_bp = options.cache_plan && (count > 0 || has_tools_breakpoint). has_plan_bp && array → request.has_explicit_cache_control = true; prev_split = 0; max_split_exclusive = rendered.ids.size() + 1.
    - has_tools_breakpoint && tools array && !empty && count < 4 → probe = [{"role": "user", "content": "\x01__seppia_tool_bp__\x02"}]; probe_rendered = fmt.render(probe, ...); lcp = общий префикс probe_rendered.ids и rendered.ids; split_pos = lcp; > prev_split && < max_split_exclusive → checkpoint_splits[count++] = split_pos; prev_split = split_pos. (catch ChatError → ignore.)
    - По i < min(count, 4): append_prefix_split(cache_plan->message_indices[i], prev_split, max_split_exclusive).
  - count == 0 → tail_tokens = rendered.trailing_turn_tokens > gen_prompt_tokens ? trailing + 1 : gen_prompt_tokens. end_split = (tail > 0 && tail < ids.size()) ? ids.size() − tail : 0. prev_split = 0. array && size ≥ 2 → prior_bound = end_split > 0 ? end_split : ids.size(); append_prefix_split(size − 2, prev_split, prior_bound). end_split > prev_split && count < 4 → checkpoint_splits[count++] = end_split.
- "logprobs": задан → !boolean → BadRequest; want_logprobs = bool. top_logprobs = parse_int_field("top_logprobs", [0, 20]); задан && !want_logprobs → BadRequest "'top_logprobs' may only be set when 'logprobs' is true". want_logprobs → logprobs_top_k = top_logprobs ?? 0; sampling.logprobs = true; sampling.logprobs_top_k = logprobs_top_k.
- request.prompt_ids = move(rendered.ids); request.prefill_ids = move(rendered.prefill_ids). return request.

### Json error_body(status, message, param)
- kind: 400 → invalid_request_error; 401 → authentication_error; 404 → not_found_error; 405 → invalid_request_error; 413 → invalid_request_error; 429 → rate_limit_error; 503 → server_busy; иначе server_error.
- return {error: {message, type: kind, param: has_value ? *param : Json(), code: status}}.

### Json delta_json(text::Delta d)
- !reasoning_content.empty() → {reasoning_content}. !content.empty() → {content}. tc = *d.tool_call: tc.id.has_value() → {tool_calls: [{index, id, type: function, function: {name: name ?? Json(), arguments}}]}. Иначе {tool_calls: [{index, function: {arguments}}]}.

### Json timings_json(GenerateStats stats)
- cache_n = clamp(reused, 0, max(0, prompt)). prompt_n = max(0, prompt − cache_n). predicted_n = max(0, generated). prefill_s = isfinite && > 0 ? оно : 0. decode_s аналогично. prompt_ms = prefill_s·1000; predicted_ms = decode_s·1000. prompt_per_second = prefill_s > 0 ? prompt_n/prefill_s : 0. prompt_per_token_ms = prompt_n > 0 ? prompt_ms/prompt_n : 0. predicted_denom = predicted_n > 1 ? predicted_n − 1 : predicted_n. predicted_per_second = decode_s > 0 ? predicted_denom/decode_s : 0. predicted_per_token_ms = denom > 0 ? predicted_ms/denom : 0.
- out = {cache_n, prompt_n, prompt_ms, prompt_per_token_ms, prompt_per_second, predicted_n, predicted_ms, predicted_per_token_ms, predicted_per_second}. spec_rounds > 0 → out["spec_rounds"] = spec_rounds; out["draft_n_accepted"] = max(0, spec_accepted_tokens).

### Анонимный неймспейс (часть 3)
- **token_entry(token_id, logprob, tok)** — entry = {token: "", logprob: isfinite ? logprob : −9999.0f, bytes: []}. tok → raw = token_bytes_view(token_id); entry["token"] = utf8_lossy(raw); по байтам: bytes.push(int(unsigned char(c))).
- **logprobs_json(rows, tok)** — rows null → Json(). content = array. По row: entry = token_entry(row.token_id, row.logprob, tok); tops = по alt: token_entry(alt.token_id, alt.logprob, tok); entry["top_logprobs"] = tops; content.push(entry). return {content}.

### Json chunk_json(id, created, model_id, delta, finish_reason, include_usage, logprobs, tok)
- {id, object: "chat.completion.chunk", created, model, system_fingerprint: null, choices: [{index: 0, delta, logprobs: logprobs_json(...), finish_reason: has_value ? *finish_reason : Json()}]}. include_usage → c["usage"] = null.

### Json usage_chunk_json(id, created, model_id, prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens)
- {id, object: "chat.completion.chunk", created, model, system_fingerprint: null, choices: [], usage: usage_json(...)}.

### Json completion_json(id, created, model_id, result: text::Completion, prompt_tokens, completion_tokens, cached_tokens, logprobs, tok)
- message = {role: "assistant", content: (!content.empty() || tool_calls.empty()) ? Json(content) : Json(), refusal: null}. !reasoning_content.empty() → message["reasoning_content"]. !tool_calls.empty() → calls = по tc: {id, type: function, function: {name, arguments: arguments.empty() ? "{}" : arguments}}; message["tool_calls"] = calls.
- return {id, object: "chat.completion", created, model, system_fingerprint: null, choices: [{index: 0, message, logprobs: logprobs_json(...), finish_reason: result.finish_reason ?? Json()}], usage: usage_json(prompt, completion, cached, result.reasoning_tokens)}.

### string dump(const Json& value)
- value.dump(-1, ' ', false, error_handler_t::replace).

## src/serve/openapi.cpp (752 строки)

Генерация OpenAPI 3.1.0 спецификации (schemas + paths + securitySchemes), кеш в static string. Неймспейс seppia::serve. Зависит от serve/{routes,i18n,openai}.h, seppia/types.h.

### Анонимный неймспейс — JSON-schema хелперы
- **prim(type)** — {type}. **nullable(type)** — {type: [type, "null"]}. **str_const(value)** — {type: string, const}. **str_enum(values)** — {type: string, enum}. **array_of(items)** — {type: array, items}. **int_range(lo, hi)** / **int_min(lo)** — {type: integer, minimum[, maximum]}. **num_range(lo, hi)** — {type: number, minimum, maximum}.
- **obj_schema(props, required = {})** — {type: object[, required], properties}.
- **schema_ref(name)** — {$ref: "#/components/schemas/<name>"}. **json_content(schema_name)** — {"application/json": {schema: ref}}. **json_or_sse_content(name)** — application/json + text/event-stream (string). **text_content(media_type)** — {<media_type>: {schema: prim(string)}}.
- **public_auth_security()** — [{bearerAuth: []}, {apiKeyHeader: []}]. **admin_auth_security()** — [{adminApiKey: []}, {bearerAuth: []}, {apiKeyHeader: []}].
- **error_response(description, anthropic = false)** — {description, content: json_content(anthropic ? AnthropicErrorResponse : ErrorResponse)}.
- **lang_query_param()** — {name: lang, in: query, required: false, schema: {type: string, enum: коды supported_locales()}}.
- **json_request_body(schema_name, required = true)** — {required, content: json_content}.
- **make_get_op(op_id, summary, tag, ok_desc, ok_content)** — {operationId, summary, tags: [tag], responses: {200: {description, content}}}.
- **make_authed_get_op(..., auth, unauth_desc = "Missing or invalid API key")** — get_op + security + responses.401 = error_response(unauth_desc).
- **make_inference_post_op(op_id, summary, tag, req_schema, resp_schema, ok_desc, auth, sse, anthropic)** — {operationId, summary, tags, security, requestBody: json_request_body(req_schema), responses: {200 (sse ? json_or_sse : json), 400 "Invalid request", 401 "Missing or invalid API key", 404 "Model not found", 405 "Method not allowed", 413 "Payload too large", 429 "Rate limit exceeded", 503 "Server busy or draining"}}.
- **make_admin_post_op(op_id, summary, req_schema, req_required, resp_schema, auth)** — {operationId, summary, tags: [Admin], security, responses: {200 "Operation succeeded", 400 "Invalid request", 401 "Missing or invalid admin API key", 403 "Forbidden"}}; !req_schema.empty() → requestBody.

### Схемы (add_*_schemas)
- **add_core_schemas**: ErrorDetail {message, type, param: nullable(string), code: [integer, string, null]} (required все); ErrorResponse {error: ref(ErrorDetail)}; AnthropicErrorResponse {type: const "error", error: {type, message}}; LivezResponse {status, alive}; ReadyResponse {status: enum(ok/loading/draining), ready, models_ready}; HealthResponse {status, ok, ready, model, waiting, running, max_queue}; SamplingDefaults {temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k: nullable(integer)}; ModelCard {id, object: const "model", created, owned_by, state, max_model_len, input_modalities: array(string), sampling_defaults: ref}; ModelListResponse {object: const "list", data: array(ref(ModelCard))}.
- **add_openai_schemas**: Usage {prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details: {cached_tokens}, completion_tokens_details: {reasoning_tokens}}; ChatMessage {role: enum(developer/system/user/assistant/tool), content: [string/array/null], name, reasoning_content/reasoning/thinking: nullable(string), tool_calls: array(object), tool_call_id} (required role); ChatCompletionRequest = inference_props({messages: array(ref(ChatMessage)), n: [1,1], best_of: [1,1], max_tokens: min 1, max_completion_tokens, stop: [string/array/null], stream_options: {include_usage}, tools: array(object), tool_choice: [string/object], parallel_tool_calls, response_format: object, modalities: array(enum(text)), store, logprobs, top_logprobs: [0,20], enable_thinking, thinking_budget_tokens: min 1, reasoning_effort: [string/number], chat_template_kwargs: object, user, metadata: object, service_tier, prompt_cache_key, safety_identifier}) (required messages); ChatCompletionResponse {id, object: const "chat.completion", created, model, choices: array(object), usage: ref(Usage)}; CompletionRequest = inference_props({prompt: [string/array], n, best_of, max_tokens, stop, stream_options, echo, suffix: nullable, logprobs: [integer/null] min 0 max 5}) (required prompt); CompletionResponse {id, object: const "text_completion", created, model, choices, usage}; ResponsesRequest = inference_props({input: [string/array], instructions, max_output_tokens: min 1, stop, parallel_tool_calls, store, tools, tool_choice, reasoning: object, text: object, include: array(string), metadata, service_tier, truncation: enum(disabled), user}) (required input); ResponsesObject {id, object: const "response", created_at, status, model, output: array(object), usage: object}.
  - **inference_props(extra, with_logit_bias = true)** — model: string; temperature: [0, 2]; top_p: (0, 1]; top_k: min −1; min_p: [0, 1]; presence_penalty/frequency_penalty: [−2, 2]; repeat_penalty/repetition_penalty: > 0 (exclusiveMinimum 0); repeat_last_n: min −1; seed: integer; stream: boolean; cache_prompt: boolean default true; with_logit_bias → logit_bias: object; + extra.
- **add_anthropic_and_telemetry_schemas**: AnthropicMessageRequest = inference_props({messages: array(object), system: string/array, max_tokens: min 1, stop_sequences: array(string), tools, tool_choice, thinking: object, output_config: {format: object, effort: string}, metadata, service_tier}, with_logit_bias = false) (required messages + max_tokens); AnthropicMessageResponse {id, type: const "message", role: const "assistant", model, content: array(object), stop_reason/stop_sequence: nullable(string), usage: object}; AnthropicCountTokensRequest {model, messages, system, tools, tool_choice, thinking, output_config} (required messages); AnthropicCountTokensResponse {input_tokens}; LiveStatsResponse {model, gpu: object, system: object, kv: object, queue: object, last_request: object, sampling_defaults: ref}; StatsHistoryResponse {capacity, interval_s, count, samples: array(object), recent_requests, percentiles: object, minmax: object, error: nullable(string)}; LogEntry {seq, time, ts_utc, level, msg, request_id, trace_id, span_id, model}; LogsResponse {logs: array(ref(LogEntry))}.
- **add_admin_schemas**: RuntimeLimits {max_queue: [0, 4096], max_batch: min 1, max_connections: [1, 65536], rpm_limit: [0, 10^7], tpm_limit: [0, 10^9]} (required все); RuntimeLimitsPatch (те же props, без required); InFlightRequest {job_id, request_id, trace_id, model, protocol, phase, prompt_tokens, reused_tokens, prefill_done, prefill_total, generated_tokens, elapsed_s, queue_wait_s, tok_s, cancel_requested}; InFlightRequestsResponse {requests}; AdminCancelResponse {status, id}; AdminDrainRequest {wait: boolean, timeout_s: [0, 300]}; AdminDrainResponse {status, phase, in_flight, timed_out}; AdminResumeResponse {status, phase}; AdminCacheFlushRequest {model, tier: enum(all/l1/l2/l3)}; AdminCacheFlushResponse {status, model, tier}; AdminCacheParkRequest {model}; AdminCacheParkResponse {status, model, parked}; AdminModelOpRequest {model}; AdminModelOpResponse {status, model, state}; AdminLoraLoadRequest {model, adapter_id, path, strength: [−10, 10]} (required adapter_id + path); AdminLoraUnloadRequest {model, adapter_id} (required adapter_id); AdminLoraOpResponse {status, model, adapter_id}.

### Json format_openapi_path_item(route, pub_auth, admin_auth, lang_params)
- make_ready(op_id) лямбда — get_op("Readiness probe", Health, "Server is ready", ReadyResponse) + 503 {description: "Server is loading or draining"}; return {get: op}.
- make_html(op_id, summary, tag, desc) — get_op с text/html; parameters = lang_params; {get}.
- make_admin_post(op_id, summary, req_schema, req_required, resp_schema) — {post: make_admin_post_op(..., admin_auth)}.
- По route.id:
  - livez → get getLivez "Liveness probe" Health LivezResponse.
  - ready/readyz → make_ready getReady/getReadyz.
  - health → getHealth "Server health and queue status" HealthResponse.
  - openapi → getOpenApiSpec "OpenAPI 3.1.0 specification document" UI & Discovery, application/json → prim(object).
  - web_ui_root/web_ui_index → getWebUi/getWebUiIndex (HTML, UI & Discovery).
  - hud → getHud "Live telemetry HUD web UI" (HTML, UI & Discovery).
  - admin_ui → getAdminUi (HTML, Admin).
  - models_list_v1 → listModels (authed GET, OpenAI, ModelListResponse, pub_auth).
  - model_card_v1 → getModel + parameters [{name: model_id, in: path, required, schema: string}] + 404 "Model not found".
  - chat_completions → post createChatCompletion (OpenAI, ChatCompletionRequest/Response, sse = true, anthropic = false).
  - completions → post createCompletion (CompletionRequest/Response, sse).
  - responses → post createResponse (ResponsesRequest/ResponsesObject, sse).
  - messages → post createAnthropicMessage (Anthropic, sse, anthropic = true).
  - messages_count_tokens → post countAnthropicTokens (sse = false, anthropic = true).
  - stats → getLiveStats (Telemetry, LiveStatsResponse).
  - stats_history → getStatsHistory (StatsHistoryResponse).
  - logs → getRecentLogs (LogsResponse; "empty under --zdr").
  - metrics → getPrometheusMetrics (text/plain; version=0.0.4).
  - admin_events → streamAdminEvents (Admin, text/event-stream, admin_auth) + parameters [{name: n, in: query, schema: [1, 10000]}] + 503 "Max admin SSE subscribers reached".
  - admin_requests → listInFlightRequests (InFlightRequestsResponse).
  - admin_request_cancel → post cancelRequest + parameters [{name: request_id, in: path}] + 200 "Request cancelled" + 404 "Request not found".
  - admin_drain → adminDrain (AdminDrainRequest не обязателен, AdminDrainResponse).
  - admin_resume → adminResume + 409 "Server is not in draining phase".
  - admin_cache_flush → adminCacheFlush; admin_cache_park → adminCachePark; admin_models_load/unload/sleep/wake → adminModelLoad/Unload/Sleep/Wake ("Park model weights from VRAM to RAM" / "Restore parked model weights to VRAM").
  - admin_lora_load → adminLoraLoad (req required); admin_lora_unload → adminLoraUnload (req required).
  - admin_limits → {get: getAdminLimits (RuntimeLimits), patch: patchAdminLimits (RuntimeLimitsPatch, required, RuntimeLimits)}.
  - models_list_legacy/model_card_legacy → Json::object() (пустой).
- По умолчанию → Json::object().

### Json format_openapi_spec()
- schemas: add_core_schemas + add_openai_schemas + add_anthropic_and_telemetry_schemas + add_admin_schemas.
- paths: по k_http_routes (route.in_openapi): paths[pattern] = format_openapi_path_item(...).
- return {openapi: "3.1.0", info: {title: "seppia", version: k_version, description: "OpenAI-compatible, Anthropic-compatible, telemetry, and admin HTTP/SSE inference API served by seppia."}, tags: [OpenAI, Anthropic, Health, Telemetry, "UI & Discovery", Admin], paths, components: {securitySchemes: {bearerAuth (http bearer), apiKeyHeader (header x-api-key), adminApiKey (header X-Admin-Key)}, schemas}}.

### const string& openapi_spec_json()
- static const string k_cached = dump(format_openapi_spec()); return k_cached.

## src/serve/pipeline.h (186 строк)

`#pragma once`. Неймспейс seppia::serve. Forward-decl: text::GrammarCache, ModelRouter, StatsHistory, RequestRecord, RouterStatus. Зависит от core/os.h, seppia/engine.h, serve/media.h.

Комментарий lock-order: stop_mu → drain_mu → router_mu_ → slot_mu → loop_mu_ → kv_pool_mu_ → tier_mu_.

### enum class PumpStatus : uint8
- {more = 0, eof_clean = 1, abort_close = 2}.

### struct WriteBuf
- {string data; size_t head = 0}. pending() → head < size ? size − head : 0. empty() → head ≥ size. readable() → span<const byte>(data.data() + head, pending()). capacity() → data.capacity().
- void advance(size_t n) noexcept; void compact() noexcept; void append(string_view); void append_owned(string); void append_chunked(string_view); void clear_and_trim(size_t max_keep_capacity) noexcept.

### class TaskPool
- ctor(int num_threads, string_view label, size_t max_pending = SIZE_MAX); ~TaskPool() noexcept; copy deleted.
- uint64_t alloc_id() noexcept; bool submit(uint64_t id, function<void()>); bool submit(function<void()>); bool cancel_queued(uint64_t id) noexcept; void stop() noexcept.
- int thread_count() const noexcept (acquire); uint64_t caught_exceptions() const noexcept (acquire, test-hook).
- Приватно: void worker() noexcept. Поля: const string label_; const size_t max_pending_; atomic<uint64> next_id_{1}, caught_exceptions_{0}; atomic<int> thread_count_{0}; mutex stop_mu_; condition_variable stop_cv_; bool stop_in_progress_ = false, stopped_ = false; mutex mu_; condition_variable cv_; deque<pair<uint64, function<void()>>> tasks_; bool stopping_ = false; vector<thread> threads_.

### Функция
- **uint64_t siphash24(uint64_t k0, uint64_t k1, span<const uint8> data) noexcept**.

### struct Zdr (trivially copyable)
- {bool enabled = false; array<uint64, 2> salt{0, 0}}.
- static array<uint64, 2> csprng_salt(); static const array<uint64, 2>& process_salt() noexcept; static Zdr make(bool enabled = false).
- bool active() const noexcept; allows_cache()/allows_remote_fetch()/allows_telemetry_payload() → !active(); should_cache_prompt(requested) → !active() && requested.
- string redact_error(string_view msg) const; string redact_internal(string_view prefix, string_view msg) const.
- tier::TenantKey derive_tenant(cache_ns_header, presented_api_key, isolation = tenant) const noexcept.

### Функции
- **tier::TenantKey derive_tenant_key(cache_ns_header, presented_api_key, isolation = tenant) noexcept** (public-api hook).
- **string compute_prefix_hash_hex(model_id, tenant_ns, prompt_ids, model_hash = 0, edit_hash = 0)**.
- **string resolve_request_id(incoming, bool& invalid_crlf)**.

### struct CacheCounts
- {image_entries = 0; image_bytes = 0; history_requests = 0; log_entries = 0}.

### class Caches
- ctor(Zdr zdr, ImageCacheConfig image_cfg = {}, ModelRouter* router = null, StatsHistory* history = null) noexcept; copy deleted.
- const Zdr& zdr() noexcept; bool is_zdr() noexcept; ImageCache& image_cache() (+ const); ImageCache* image_cache_for_request() → zdr_.allows_cache() ? &image_cache_ : null.
- bool allow_prompt_cache(bool requested) noexcept → zdr_.should_cache_prompt. tier::TenantKey derive_tenant(...) noexcept → zdr_.derive_tenant.
- void suppress_grammar_if_zdr(text::GrammarCache&) const noexcept; void record_request(RequestRecord); void clear_transient() noexcept.
- RouterStatus clear_all(model_id = {}, mask = all, cancel = {}, timeout_s = nullopt); void disable() noexcept; CacheCounts counts() const.
- Поля: Zdr zdr_; ImageCache image_cache_; ModelRouter* router_ = null; StatsHistory* history_ = null.

## src/serve/pipeline.cpp (424 строки)

WriteBuf/TaskPool/siphash24/Zdr/Caches реализация. Неймспейс seppia::serve. Зависит от core/{log,math,parse}.h, serve/{history,reactor,router}.h, text/grammar.h.

### Анонимный неймспейс
- k_sip_k0 = 0x7365707069613234 ("seppia24"); k_sip_k1 = 0x7072656669786873 ("prefixhs"); k_prefix_hash_max_tokens = 256; k_write_buf_compact_min_bytes = 4096.
- **rotl64(x, b)** — (x << b) | (x >> (64 − b)).
- **sip_round(v0, v1, v2, v3)** — v0 += v1; v1 = rotl(v1, 13); v1 ^= v0; v0 = rotl(v0, 32). v2 += v3; v3 = rotl(v3, 16); v3 ^= v2. v0 += v3; v3 = rotl(v3, 21); v3 ^= v0. v2 += v1; v1 = rotl(v1, 17); v1 ^= v2; v2 = rotl(v2, 32).
- **siphash_sv(k0, k1, sv)** — siphash24 на байтах string_view.
- **load_le64(p)** — LE-сборка 8 байт.
- **random_nonzero_u64(fallback_seed)** — os::try_random_bytes(8 байт) → v != 0 → v. Иначе static atomic counter{1}; c = fetch_add(relaxed); mixed = splitmix64(fallback_seed ^ (c·0x9E3779B97F4A7C15)); return mixed != 0 ? mixed : 1.

### WriteBuf
- **advance(n)** — n ≥ pending → data.clear(); head = 0. Иначе head += n.
- **compact()** — head == 0 → return. head ≥ size → clear. head ≥ 4096 && head·2 ≥ size → memmove(data, data + head, rem); resize(rem); head = 0.
- **append(src)** — пусто → return. empty() → data.assign; head = 0; return. head > 0 && size + src > capacity → memmove-compact. Иначе compact(). data.append(src).
- **append_owned(src)** — пусто → return. empty() → data = move(src); head = 0. Иначе append(src).
- **append_chunked(payload)** — пусто → return. hdr = snprintf("%zx\r\n", payload.size()); n > 0 → append(hdr). append(payload). append("\r\n").
- **clear_and_trim(max_keep_capacity)** — data.clear(); head = 0; capacity > max → shrink_to_fit().

### TaskPool
- **ctor(num_threads, label, max_pending)** — max_pending_ = max(1, max_pending). n = max(1, num_threads). threads_.emplace_back(worker) × n; catch → stop(); throw. thread_count_ = threads_.size() (release).
- **~TaskPool()** — stop().
- **alloc_id()** — next_id_.fetch_add(1, relaxed).
- **submit(id, fn)** — под mu_: stopping_ || tasks_.size() ≥ max_pending_ → false. tasks_.emplace_back(id, move(fn)). cv_.notify_one(). true.
- **submit(fn)** — submit(0, move(fn)).
- **cancel_queued(id)** — под mu_: поиск по id → dropped = move(fn); erase. removed = (bool)dropped; dropped = nullptr. return removed.
- **stop()** — под unique_lock(stop_mu_): stopped_ → return. stop_in_progress_ → wait(!stop_in_progress_); return. stop_in_progress_ = true; local_threads.swap(threads_). Под mu_: stopping_ = true; dropped.swap(tasks_). dropped.clear(). cv_.notify_all(). По local_threads: join. thread_count_ = 0. Под stop_mu_: stop_in_progress_ = false; stopped_ = true. stop_cv_.notify_all().
- **worker()** — цикл: unique_lock(mu_); cv_.wait(stopping_ || !tasks_.empty()); stopping_ → return. fn = move(front.second); pop_front. try fn() catch exception → caught_exceptions_++ (acq_rel); !is_zdr → log::error(label + " worker error: " + what) (внутри try/catch). catch (...) → аналогично "unknown exception".

### uint64_t siphash24(k0, k1, data)
- v0 = 0x736f6d6570736575 ^ k0; v1 = 0x646f72616e646f6d ^ k1; v2 = 0x6c7967656e657261 ^ k0; v3 = 0x7465646279746573 ^ k1.
- nblocks = size/8. По блоку: m = load_le64; v3 ^= m; sip_round ×2; v0 ^= m.
- b = uint64(size) << 56; tail = данные после блоков; rem = size & 7; по i < rem: b |= tail[i] << (i·8). v3 ^= b; sip_round ×2; v0 ^= b.
- v2 ^= 0xff; sip_round ×4. return v0 ^ v1 ^ v2 ^ v3.

### Zdr
- **csprng_salt()** — 8 попыток: os::random_bytes(16 байт) → out; out != {0,0} → return. Иначе out = {k_sip_k0, k_sip_k1}.
- **process_salt()** — static: try_random_bytes → ненулевой → return. Иначе now = steady_clock count; pid = os::process_id(); out[0] = splitmix64(k0 ^ now ^ pid); out[1] = splitmix64(k1 ^ (now·golden) ^ pid); оба нулевые → {k0, k1}.
- **make(enabled)** — Zdr{enabled, csprng_salt()}.
- **active()** — enabled || log::is_zdr().
- **redact_error(msg)** — active → log::sanitize_error_for_log(msg); иначе string(msg).
- **redact_internal(prefix, msg)** — active → "internal error"; иначе prefix + msg.
- **derive_tenant(cache_ns_header, presented_api_key, isolation)** — pk = (salt != 0) ? salt : process_salt(). active → TenantKey{random_nonzero_u64(pk[0] ^ pk[1]), false}. isolation == off → {0, false}. key = trim(presented_api_key); raw = trim(cache_ns_header).
  - raw не пуст: k0 = pk[0]; k1 = pk[1]; key не пуст → key_tag = siphash_sv(pk[1], pk[0], key); k0 ^= key_tag; k1 ^= key_tag·golden. h = siphash_sv(k0, k1, raw). return {h != 0 ? h : 1, true}.
  - isolation == tenant: key пуст → {0, false}. h = siphash_sv(pk[1], pk[0], key). return {h != 0 ? h : 1, true}.
  - Иначе (global): {0, true}.

### derive_tenant_key(...) — Zdr{false, process_salt()}.derive_tenant(...).

### compute_prefix_hash_hex(model_id, tenant_ns, prompt_ids, model_hash, edit_hash)
- n = min(prompt_ids.size(), 256). buf: model_id bytes + 0 + push_le(tenant_ns, 8) + push_le(model_hash, 8) + push_le(edit_hash, 8) + по i < n: push_le(uint32(prompt_ids[i]), 4).
- return os::hex_u64(siphash24(k_sip_k0, k_sip_k1, buf)).

### resolve_request_id(incoming, invalid_crlf)
- invalid_crlf = false. incoming пуст → random_request_id().
- По символам: '\r'/'\n' → invalid_crlf = true; return {}.
- size > 128 → random_request_id(). По символам: < 0x21 || > 0x7E → random_request_id().
- return string(incoming).

### Caches
- **ctor(zdr, image_cfg, router, history)** — image_cache_(ImageCacheConfig{enabled = image_cfg.enabled && !zdr.active(), max_entries, max_bytes}), router_, history_.
- **suppress_grammar_if_zdr(grammar)** — zdr_.active() → grammar.clear_cache().
- **record_request(record)** — history_ → history_->record_request(move(record)).
- **clear_transient()** — image_cache_.clear().
- **clear_all(model_id, mask, cancel, timeout_s)** — clear_transient(). !router_ → {RouterError::none, {}}. return router_->clear_caches(...).
- **disable()** — image_cache_.set_enabled(false).
- **counts()** — img = image_cache_.stats(). return {image_entries = img.entries, image_bytes = img.bytes, history_requests = history_ ? recent_request_count() : 0, log_entries = zdr_.active() ? 0 : log::recent(200).size()}.

## src/serve/protocol.h (205 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от serve/{openai,reactor}.h, text/{chat,tokenizer}.h.

### enum class ApiProtocol
- {chat_completions, legacy_completions, anthropic_messages, openai_responses}.

### struct OpenAiSse
- ctor(string& out, job_id, created, model_id, input_tokens, include_usage, tokenizer = null).
- write_delta(out, delta, output_tokens); push_logprobs(rows); finish(out, finish_reason, stop_sequence, output_tokens, cached_tokens, reasoning_tokens, cache_created_tokens); fail(out, message, output_tokens, status).
- Поля: job_id_; created_ = 0; model_id_; input_tokens_ = 0; include_usage_ = false; tokenizer_ = null; logprobs_pending_.

### struct LegacySse
- ctor(..., tokenizer, echo_prefix, suffix). Те же методы.
- Поля: + suffix_; text_offset_ = 0.

### struct AnthropicSse
- ctor(job_id, model_id, input_tokens). on_prefill_ready(out, cached_tokens, cache_created_tokens); set_cache_usage(...) noexcept; write_delta; finish; fail.
- Приватно: enum class Block : uint8 {none, thinking, text, tool}; emit(out, event, payload); emit_delta(out, delta); open_block(out, next, content_block); ensure_started(out, cached, created); close_block(out).
- Поля: job_id_; model_id_; prompt_tokens_ = 0; cached_tokens_ = 0; cache_created_tokens_ = 0; started_ = false; block_ = none; emitted_any_block_ = false; block_index_ = −1; active_tool_index_ = −1.

### struct ResponsesSse
- ctor(out, job_id, created, model_id, input_tokens). write_delta; finish; fail.
- Приватно: enum class Item : uint8 {none, reasoning, message, function_call}; send_typed(out, event, payload); open_message_item(out); close_item(out, item_status = "completed").
- Поля: job_id_; created_ = 0; model_id_; input_tokens_ = 0; item_ = none; output_index_ = −1; active_tool_index_ = −1; sequence_ = 0; active_item_id_; item_reasoning_; item_text_; item_tool_: text::ToolCall; closed_tool_indices_: unordered_set<int>; completed_output_: Json array.

### class SseWriter
- ctor(ApiProtocol protocol, out, job_id, created, model_id, input_tokens, include_usage, tokenizer = null, echo_prefix = {}, suffix = {}).
- on_prefill_ready(out, cached, created); set_cache_usage(cached, created) noexcept; write_delta(out, delta, output_tokens); push_logprobs(rows); finish(out, finish_reason, stop_sequence, output_tokens, cached = 0, reasoning = 0, cache_created = 0); fail(out, message, output_tokens, status = 500).
- Приватно: using Impl = variant<OpenAiSse, LegacySse, AnthropicSse, ResponsesSse>; Impl impl_.

### Функции
- const string* string_at(object, key); bool parse_json_object(raw, allow_empty, zdr, out, error_out, max_depth = 64); string flatten_text_blocks(content, param); Json normalize_tool_content(content, param, allow_responses_types, error_prefix = {}); Json make_function_tool(tool, schema_key, param); Json make_named_tool_choice(name); void flush_pending_assistant(pending_calls, out_messages).
- string sse_frame(payload); string sse_event_frame(event, payload).
- Json anthropic_to_chat_body(body, require_max_tokens = true, cache_plan_out = null); Json responses_to_chat_body(body).
- string anthropic_stop_reason(finish_reason, has_stop_sequence = false); Json anthropic_message_json(id, model_id, result, input_tokens, output_tokens, cached = 0, cache_created = 0); Json anthropic_error_body(status, message).
- Json responses_object_json(id, created, model_id, result, input_tokens, output_tokens, status = "completed", cached = 0).
- string normalize_default_effort(raw); int effective_thinking_budget(max_new_tokens, explicit_budget, reserve_tokens, has_tools = false, thinking_max_tokens = 0) noexcept.
- HttpResponse make_json_response(status, body, headers = {}).
- Json protocol_error_body(protocol, status, message, param = nullopt); Json protocol_completion_json(protocol, id, created, model_id, result, input_tokens, output_tokens, cached = 0, logprobs = null, tokenizer = null, cache_created = 0, echo_prefix = {}, suffix = {}).

## src/serve/protocol.cpp (456 строк)

Реализация SSE-писателей и протокольных хелперов. Неймспейс seppia::serve. Зависит от core/{json,os}.h.

### OpenAiSse
- **ctor** — сохраняет поля; out.append(sse_frame(dump(chunk_json(job_id, created, model, {role: assistant, content: ""}, nullopt, include_usage)))).
- **write_delta(out, delta, int)** — payload = delta_json(delta). !payload.empty() → lp = logprobs_pending_ пуст ? null : &pending; out.append(sse_frame(dump(chunk_json(..., payload, nullopt, include_usage, lp, tokenizer)))); logprobs_pending_.clear().
- **push_logprobs(rows)** — insert в конец logprobs_pending_.
- **finish(out, finish_reason, stop_sequence, output_tokens, cached_tokens, reasoning_tokens, int)** — chunk с finish_reason (delta = {}); logprobs_pending_.clear(). include_usage_ → usage_chunk_json(...). out.append(sse_frame("[DONE]")).
- **fail(out, message, int, status)** — sse_frame(dump(error_body(status, message))); sse_frame("[DONE]").

### LegacySse
- **ctor** — поля; !echo_prefix.empty() → out.append(sse_frame(dump(legacy_chunk_json(..., echo_prefix, nullopt, include_usage, null, tokenizer, 0)))); text_offset_ = echo_prefix.size().
- **write_delta** — piece = reasoning_content + content. piece пуст && logprobs_pending_ пуст → return. Иначе legacy_chunk_json(..., piece, nullopt, include_usage, lp, tokenizer, text_offset_); text_offset_ += piece.size(); clear pending.
- **push_logprobs** — insert.
- **finish** — legacy_chunk_json(..., suffix_, finish_reason, ...); clear. include_usage_ → legacy_usage_chunk_json(...). "[DONE]".
- **fail** — error_body + "[DONE]".

### Хелперы
- **string_at(object, key)** — find; is_string → &get_ref<const string&>; иначе null.
- **parse_json_object(raw, allow_empty, zdr, out, error_out, max_depth = 64) → bool** — trim(raw) пуст: !allow_empty → error_out = "request body must be a JSON object", false; out = object(), true. try out = parse::json_checked<Json>(raw, max_depth) catch Json::parse_error → error_out = zdr ? "invalid JSON body" : "invalid JSON body: <what>", false; catch exception → zdr ? "invalid JSON body" : what, false. !out.is_object() → "request body must be a JSON object", false. true.
- **flatten_text_blocks(content, param) → string** — is_string → get. is_null → "". !is_array → BadRequest "content must be a string or an array of blocks". По block: is_string → +=. !is_object → BadRequest "content block must be a string or an object". type ∈ {text, input_text, output_text} → text обязателен (нет → BadRequest "text block requires string 'text'"); += text. type ∈ {image, input_image, image_url} → skip. Иначе → BadRequest "unsupported content block type: <type|<missing>>".
- **normalize_tool_content(content, param, allow_responses_types, error_prefix) → Json** — has_images = false. content array: по sub: is_string → skip; !is_object → BadRequest "tool content block must be a string or an object". sub_type: is_image = (type == "image") || (allow_responses_types && (input_image || image_url)); is_text = (type == "text") || (allow_responses_types && (input_text || output_text)). is_image → has_images = true; !is_text → BadRequest "unsupported tool content block type: <type|<missing>>".
  - !has_images → text = is_null ? "" : flatten_text_blocks(content, param); !error_prefix.empty() → text.insert(0, error_prefix); return Json(text).
  - Иначе parts = array; !error_prefix.empty() → parts.push({type: text, text: error_prefix}). По sub: is_string → {type: text, text: sub}. text/input_text/output_text → text обязателен; {type: text, text}. input_image → normalized = sub; normalized["type"] = "image"; push. Иначе push sub. return parts.
- **make_function_tool(tool, schema_key, param)** — name обязателен (нет/пуст → BadRequest "tool entry requires 'name'"). fn = {name}. "description" задан → fn["description"]. tool[schema_key] не null → fn["parameters"] = оно; иначе {type: object, properties: {}}. return {type: function, function: fn}.
- **make_named_tool_choice(name)** — {type: function, function: {name}}.
- **flush_pending_assistant(pending_calls, out_messages)** — пусто → return. Последний out_message — object с role == "assistant" → prev["tool_calls"] (создать array если нет) += pending_calls. Иначе push {role: assistant, content: "", tool_calls: pending_calls}. pending_calls = [].
- **sse_frame(payload)** — "data: " + payload + "\n\n".
- **sse_event_frame(event, payload)** — "event: " + event + "\ndata: " + dump(payload) + "\n\n".
- **protocol_error_body(protocol, status, message, param)** — anthropic_messages → anthropic_error_body(status, message); иначе error_body(status, message, param).
- **protocol_completion_json(protocol, id, created, model_id, result, input_tokens, output_tokens, cached_tokens, logprobs, tokenizer, cache_created_tokens, echo_prefix, suffix)**:
  - legacy_completions → full_text = echo_prefix + reasoning_content + content + suffix; legacy_completion_json(id, created, model_id, full_text, finish_reason, input, output, cached, logprobs, tokenizer, echo_prefix.size()).
  - anthropic_messages → anthropic_message_json(id, model_id, result, input, output, cached, cache_created).
  - openai_responses → responses_object_json(id, created, model_id, result, input, output, "completed", cached).
  - Иначе → completion_json(id, created, model_id, result, input, output, cached, logprobs, tokenizer).
- **SseWriter::ctor** — impl_ = variant по protocol: legacy → LegacySse(...); anthropic → AnthropicSse(job_id, model_id, input_tokens); openai_responses → ResponsesSse(...); chat_completions/default → OpenAiSse(...).
- **SseWriter::on_prefill_ready / set_cache_usage** — visit; if constexpr AnthropicSse → метод.
- **SseWriter::write_delta / finish / fail** — visit → метод состояния.
- **SseWriter::push_logprobs** — visit; if constexpr OpenAiSse || LegacySse → push_logprobs(rows).
- **normalize_default_effort(raw)** — trim пуст → "". lower == "off" → "none". ∈ text::k_effort_levels → lower. Иначе invalid_argument "invalid --default-effort '<raw>': expected none, off, minimal, low, medium, high, xhigh, or max".
- **plan_answer_reserve(max_new_tokens, reserve_tokens, has_tools) noexcept (анонимный неймспейс)** — max_new_tokens ≤ 1 → 0. reserve_tokens > 0: max_new_tokens ≥ 8 → k_tool_min_reserve_tokens = 1024; target_reserve = has_tools ? max(reserve_tokens, min(max_new/3, 1024)) : reserve_tokens; min_reserve = min(64, max_new/2); return min({target_reserve, max_new − 1, max(min_reserve, max_new/3)}). Иначе min(reserve_tokens, max_new − 1). reserve_tokens ≤ 0 → 1.
- **effective_thinking_budget(max_new_tokens, explicit_budget, reserve_tokens, has_tools, thinking_max_tokens)** — max_new ≤ 0 → 0. explicit_budget задан: ≤ 0 → 0; < max_new → оно; иначе answer_reserve = plan_answer_reserve(...); return max(1, max_new − answer_reserve). Иначе budget = 0; reserve > 0 && max_new ≥ 8 → budget = max_new − plan_answer_reserve(...). thinking_max_tokens > 0 && < max_new → budget = budget > 0 ? min(budget, thinking_max) : thinking_max. return budget.
- **make_json_response(status, body, headers)** — response{status, content_type = "application/json", headers = move, body = dump(body)}.

### AsyncServer::Impl
- **struct SseStream** — on_disconnect = [] (void()). virtual ~SseStream() = default; virtual void send_chunk(string_view) = 0.
- **struct SseEventPayload** — {event; std::map<string,string> data}.
- **struct Conn**: id = 0; int fd = −1; enum Phase {reading_request, reading_body, responding, waiting_dispatch, closing}; phase = closing; phase_started_at = now; closed_flag (weak); inbox (weak); parse_state = 0; request = {}; body_buf; deadline = now + 24 ч; write_buf; write_in_flight = false; sse_stream; sse_queue (deque<pair<SseEventPayload, promise<void>>>>; sse_active = false; sse_ended = false; sse_ended_ok = false; sse_done = promise<void>; sse_chunk_size = 0; sse_last_write = now; sse_last_heartbeat = now; bytes_received = bytes_written = 0.
- **struct Shard**: net (unique_ptr<os::NetPoller>); conns (unordered_map<fd, unique_ptr<Conn>>); inbox (shared_ptr<Inbox>); worker (unique_ptr<AsyncHttpWorker>); thread_count = 0.
- **struct AsyncServerState**: shutdown = false; next_conn_id = 1; stop_requested; listener_fd = −1; parse_pool; shards (vector<unique_ptr<Shard>>); next_shard = 0 (RR); mutex mu_.
- **Inbox**: Kind {wake, close_conn, start_sse, post_work, wake_conn}; Item {kind, conn_id = 0, payload (StartSse = pair<shared_ptr<SseStream>, vector<pair>>; Work = function<void()>), wake_promise, wake_done}; push(item) — wake_promise → notify; wake_conn(id) — wake_promise[id] → notify; wake() — все; wait_ready(out) — while !shutdown && wake_promise.empty() → wake_cv.wait; shutdown → false; out = wake_promise.back(); pop_back; return true.
- **parse_request(raw, body_bytes_read) → shared_ptr<ParsedRequest>** — из raw: end = find_first_of CRLF; start_line; sp1 = find(' '); sp2 = find(' ', sp1+1); !valid → null. method/target/version. qm = find('?'); path/target/query. try parse_target(path, target) catch → null. header_bytes = target + 4 + 2; remaining < 0 → null. offset = header_bytes; парсинг заголовков до \n\n: colon; name = trim; value = trim; name пуст/contains \r\n → skip. lower(name): content-length → parse → < 0 → null; max_body → null. transfer-encoding → lower contains \"chunked\" → chunked = true. connection → close = (lower == \"close\"). offset += line + 2. header_end = offset − 2. total_min = header_bytes + body_bytes_read; body_start < 0 → null; remaining < body_start → null. max_body > 0 && body_start > max_body → null. body_start < body_bytes_read → null. body = substr(body_start, body_bytes_read − body_start). body_len = to_u64; body_len > max_body → null. body_len > remaining → null. (!chunked && content_length != null && content_length != body_len) → null. req = ParsedRequest{...}; set target.query = target.query.empty() ? query : target.query + \"&\" + query; set header \"connection\"; close → \"close\"; req->connection_close = close; return.
- **start_write_response(shard_idx, conn, response)** — c->write_buf = make_shared<WriteBuf>(); data = response_to_wire(response); data += k_heartbeat_comment; pending → append_chunked; write_buf->head = 0; write_buf->pending() == 0 → complete_write; else phase = responding; phase_started_at = now; try_write_locked.
- **try_write_locked(shard, c)** — while !stop_requested && c.phase == responding && write_buf && !write_in_flight && pending > 0: n = ::send(fd, data.data() + head, min(pending, 64 KB), MSG_NOSIGNAL). n > 0 → advance; write_buf->compact(); bytes_written += n. n < 0: EAGAIN/EWOULDBLOCK → pollin_register; if !is_open_errno(errno) → close_conn; return. Иначе → close_conn; return. pending == 0 → complete_write; else return.
- **complete_write_locked(shard, c)** — pollin_unregister; c.phase = closing. sse_active → sse_ended = true; sse_done.set_value(); return. connection_close || !keep_alive → close_conn; else phase = waiting_dispatch; parse_state = 0; body_buf.clear(); deadline = now + keep_alive_timeout_ms.
- **close_conn(shard, fd)** — pollin_unregister; erase conns; closed_flag.store(true); write_buf.reset(); sse_stream.reset(); sse_queue.clear().
- **finish_sse_locked(shard, c)** — pollin_unregister; pollout_unregister; if !is_open_errno(errno) → close_conn. else: c.phase = closing; sse_stream.reset(); if (!sse_done future valid && !settled) set_value; c.sse_done = promise<void>().
- **pump_sse_locked(shard, c)** — while !sse_active && !sse_queue.empty(): item = front; pop; stream = get<SseStream> item.first; if stream → send_chunk(dump(item.second)); else if event == \"complete\" && status == 200 → append_chunked(\"data: [DONE]\\n\\n\"); else → append_chunked(sse_event_frame(event, dump(data))). write_buf->compact(); c.write_buf = write_buf. Иначе return. !write_buf || pending == 0 → finish_sse_locked. Иначе try_write_locked.
- **start_sse_locked(shard, c, stream, headers)** — stream; c.phase = responding; sse_active = true; sse_ended = false; sse_ended_ok = false; sse_chunk_size = max(0, write_ring_bytes − 256); sse_last_write/last_heartbeat = now. data = \"event: complete\\ndata: \" + dump({{\"status\",\"200\"}}) + \"\\n\\n\"; append_chunked(data). headers: skip (lower) content-length; иначе append_key_value. append_chunked(data). pollin_unregister; write_buf = make_shared<WriteBuf>; write_buf->append_chunked(data). try_write_locked.
- **process_conn_locked(shard, c, mask)** — stop_requested → close. error/hangup → close. mask readable:
  - reading_request: available = fd − k_max_pending_conn_bytes; read_chunked ≤ available; 0 → eof → close. > 0: append parse_state; available == parse_state → 431 close; parse_state > available → 431 close. parse_state == 0 → parse_state = find CRLF + 1; 0 → available (overflow guard). header_bytes = parse_state + (parse_state > 0 ? 4 : 0); parse_state == 0 → header_bytes = available. read_chunked ≤ available − header_bytes; 0 → eof close; > 0 → append; parse_state += n. parse_state < header_bytes → return. try parse_request; !req → 400 close; else: body_bytes = req->body.size(); bytes_received = n; body_buf = move(req->body); content_length header → parse → body_bytes = min(max, body_bytes); chunked → transfer-encoding chunked → body_bytes = 0. body_bytes > 0 → phase = reading_body. else: write_in_flight = true; worker->enqueue(move(req), handle).
  - reading_body: available = k_max_body_bytes − bytes_received; ≤ 0 → 431 close. read_chunked = min(available, 64 KB). n = ::recv; 0 → eof → close. < 0 → EAGAIN return; иначе close. > 0 → bytes_received += n; body_buf.append. bytes_received < content_length → return. write_in_flight = true; worker->enqueue(move(req), handle).
  - responding/waiting_dispatch/closing → return. mask writable → responding: try_write_locked. mask error → close.
- **shard_loop(shard_idx)** — shard; events array 128; last_sweep = now. while !stop_requested: n = inbox->reactor.wait(events, 25); stop → break. accept_ready = false. for event: tag == k_listen_tag && shard_idx == 0 → accept_ready. conns.find(ev.tag) → not found → continue. Conn& c. error mask → close. readable mask → process_conn(readable). writable mask → process_conn(writable).
  - accept_ready: while true: accepted = os::accept_one(listener_fd); < 0: EAGAIN/EWOULDBLOCK/ECONNABORTED/EINTR → break; else → log + break. accepted < 0 → break. os::set_nonblocking(accepted). available = k_max_pending_conn_bytes − shard_bytes; < 0 → 0 → drain_accept_one (close, log throttled \"server busy\") + busy_until = now + 5 s + log; < available → set read timeout ms, continue. else drain + close + log throttled once per 30 s \"pending connection buffer full\"; continue. pollin_register(accepted, k_read_tag); conn_id = state.next_conn_id++; conn = make_unique<Conn>; id/fd/inbox/weak closed_flag; conns.emplace(accepted, move). conn->deadline = now + read_timeout_ms.
  - conn_bytes: sum of max(1, parse_state + body_buf.size()) по conns. conn_bytes > k_max_pending_conn_bytes → close_conn(fd).
  - now = now(); stop → break. for each shard: if !shutdown && now − started_at ≥ keep_alive_timeout_ms → shutdown = true; log throttle once. for each conn: phase == waiting_dispatch && now − phase_started_at ≥ keep_alive_timeout_ms → close_conn. responding → phase_started_at ≥ write_stall_timeout_ms → close; sse_active && now − sse_last_write ≥ heartbeat → write heartbeat; sse_active && now − sse_last_heartbeat ≥ heartbeat_interval → send heartbeat (if !write_in_flight && pending == 0 → send_chunk(\"\\n\\n\"), advance, compact; last_heartbeat = now). waiting_dispatch && now − deadline ≥ read_timeout → close.
- **AsyncServer()** — impl_ = make_unique<Impl>.
- **~AsyncServer()** — stop(); impl_.reset().
- **start(port, options)** — stop_requested = false; if options.max_connections < 1 → invalid_argument \"max_connections must be positive\". options.parser_threads < 0 → invalid \"parse_threads cannot be negative\"; == 0 → hardware_concurrency; < 1 → 1. parse_pool = make_unique<TaskPool>(threads, \"http-parser\", 4096). impl_->listener_fd = os::make_tcp_listener(port); if < 0 → runtime_error \"failed to listen\". poller = make_unique<NetPoller>; add(listener_fd, k_read_tag). impl_->shards.clear(); shard_count = max(1, options.reactor_shards); for i < shard_count: shard = make_unique<Shard>; shard->net = make_unique<NetPoller>(poller->fd()); shard->worker = make_unique<AsyncHttpWorker>(options); shard->worker->start(); shard->inbox->reactor = shard->net (move). thread = thread(&Impl::shard_loop, this, i); shard->thread_count = 1; push. inbox->shutdown.store(true). stop() для всех shards. throw runtime_error \"failed to start reactor shards\".
  - impl_->next_shard = 0; impl_->shutdown = false; for each shard: shard->inbox->wake_cv.notify_all(). return true.
- **stop()** — lock; if !impl_ || impl_->shards.empty() → return. impl_->shutdown = true; impl_->stop_requested = true. for each shard: inbox->shutdown = true; wake(); wake_cv.notify_all(). for each shard: thread.join(); thread_count = 0. inbox->reactor.close(). shards.clear(). listener_fd ≥ 0 → close; −1. parse_pool.reset().

## src/serve/responses.cpp (624 строки)

Реализация Responses API: ResponsesSse (стриминг), responses_to_chat_body (конвертация OpenAI Responses-запроса в chat-тело), responses_object_json (финальный объект). Неймспейс seppia::serve. Зависит от serve/protocol.h, core/parse.h.

### Анонимный неймспейс
- **Json convert_responses_content(content)** — is_string → как есть. !is_array → flatten_text_blocks(content, \"input\"). По parts: is_string → {type: text, text}. !is_object → BadRequest(\"content part must be a string or an object\", \"input\"). type ∈ {input_text, output_text, text} → text обязателен (нет → BadRequest \"text part requires string 'text'\"); {type: text, text}. type == \"refusal\" → refusal обязателен (нет → BadRequest \"refusal part requires string 'refusal'\"); {type: text, text: refusal}. type ∈ {input_image, image_url, image} → input_image: normalized = p; normalized[\"type\"] = \"image\"; push normalized; иначе push p. Иначе → BadRequest \"unsupported content part type: <type|<missing>>\". Если parts.size() == 1 && parts[0].contains(\"text\") → parts[0][\"text\"] (чистая строка). Иначе parts.
- **string parse_reasoning_blocks(field)** — is_string → get. !is_array → \"\". По part: is_string → +=. !is_object → skip. type не ∈ {reasoning_text, summary_text, text, output_text, input_text} → skip. string_at(part, \"text\") → +=.
- **string parse_responses_reasoning(item)** — content != null → parse_reasoning_blocks(content); не пусто → return. summary != null → parse_reasoning_blocks(summary); не пусто → return. string_at(item, \"text\") → оно. Иначе \"\".

### ResponsesSse
- **ctor(out, job_id, created, model_id, input_tokens)** — initial = responses_object_json(job_id, created, model_id, {}, input_tokens, 0, \"in_progress\"). send_typed(out, \"response.created\", {response: initial}); send_typed(out, \"response.in_progress\", {response: move(initial)}).
- **write_delta(out, delta, int)**:
  - delta.reasoning_content не пуст: item_ != reasoning → close_item(out); ++output_index_; item_ = reasoning; item_reasoning_.clear(); active_item_id_ = \"rs_\" + job_id + \"_\" + output_index_; send_typed \"response.output_item.added\" {output_index, item: {id, type: reasoning, status: in_progress, summary: []}}; send_typed \"response.reasoning_summary_part.added\" {item_id, output_index, summary_index: 0, part: {type: summary_text, text: \"\"}}. item_reasoning_ += delta.reasoning_content; send_typed \"response.reasoning_summary_text.delta\" {item_id, output_index, summary_index: 0, delta: reasoning_content}.
  - delta.content не пуст: item_ != message → close_item(out); open_message_item(out). item_text_ += content; send_typed \"response.output_text.delta\" {item_id, output_index, content_index: 0, delta}.
  - delta.tool_call: tc = *delta.tool_call. item_ != function_call || tc.index != active_tool_index_: (!tc.id && !tc.name && closed_tool_indices_.contains(tc.index)) → return; close_item(out); ++output_index_; item_ = function_call; active_tool_index_ = tc.index; item_tool_ = ToolCall{tc.id.value_or(\"call_\" + index), tc.name.value_or(\"\"), \"\"}; active_item_id_ = \"fc_\" + job_id + \"_\" + output_index_; send_typed \"response.output_item.added\" {output_index, item: {id, type: function_call, status: in_progress, call_id, name, arguments: \"\"}}. !tc.arguments.empty() → item_tool_.arguments += tc.arguments; send_typed \"response.function_call_arguments.delta\" {item_id, output_index, delta}.
- **finish(out, finish_reason, optional<string>, output_tokens, cached_tokens, reasoning_tokens, int)** — is_incomplete = finish_reason == \"length\". item_ == none && completed_output_.empty() → open_message_item(out). close_item(out, is_incomplete ? \"incomplete\" : \"completed\"). status = is_incomplete ? \"incomplete\" : \"completed\". terminal = {id: \"resp_\" + job_id, object: response, created_at, status, model, output: completed_output_, usage: {input_tokens, input_tokens_details: {cached_tokens: clamp(cached, 0, max(0, input))}, output_tokens, output_tokens_details: {reasoning_tokens: clamp(reasoning, 0, max(0, output))}, total_tokens}}. is_incomplete → terminal[\"incomplete_details\"] = {reason: max_output_tokens}. send_typed(is_incomplete ? \"response.incomplete\" : \"response.completed\", {response: terminal}).
- **fail(out, message, output_tokens, status)** — close_item(out, \"incomplete\"). failed = responses_object_json(..., \"failed\"); failed[\"output\"] = completed_output_; failed[\"usage\"] = {input_tokens, output_tokens, total_tokens}. code = status == 400 ? \"invalid_request_error\" : status == 503 ? \"server_busy\" : \"server_error\". failed[\"error\"] = {code, message}. send_typed(\"response.failed\", {response: failed}).
- **send_typed(out, event, payload)** — payload[\"type\"] = event; payload[\"sequence_number\"] = sequence_++; out.append(sse_event_frame(event, payload)).
- **open_message_item(out)** — ++output_index_; item_ = message; item_text_.clear(); active_item_id_ = \"msg_\" + job_id + \"_\" + output_index_; send_typed \"response.output_item.added\" {output_index, item: {id, type: message, status: in_progress, role: assistant, content: []}}; send_typed \"response.content_part.added\" {item_id, output_index, content_index: 0, part: {type: output_text, text: \"\", annotations: []}}.
- **close_item(out, item_status)** — item_ == none → return. reasoning → send_typed \"response.reasoning_summary_text.done\" {item_id, output_index, summary_index: 0, text: item_reasoning_}; part = {type: summary_text, text}; send_typed \"response.reasoning_summary_part.done\" {..., part}; done_item = {id, type: reasoning, status: item_status, summary: [part]}. message → send_typed \"response.output_text.done\" {item_id, output_index, content_index: 0, text: item_text_}; part = {type: output_text, text: item_text_, annotations: []}; send_typed \"response.content_part.done\" {..., part}; done_item = {id, type: message, status, role: assistant, content: [part]}. function_call → final_args = arguments.empty() ? \"{}\" : arguments; send_typed \"response.function_call_arguments.done\" {item_id, output_index, name, arguments: final_args}; done_item = {id, type: function_call, status, call_id, name, arguments: final_args}; closed_tool_indices_.insert(active_tool_index_). send_typed \"response.output_item.done\" {output_index, item: done_item}. completed_output_.push_back(done_item). item_ = none.

### Json responses_to_chat_body(const Json& body)
- !is_object → BadRequest(\"request body must be a JSON object\").
- previous_response_id != null → BadRequest(\"'previous_response_id' is not supported; pass full conversation in 'input'\", param). conversation != null → BadRequest(\"'conversation' is not supported; ...\"). background != null: !is_boolean → BadRequest; true → BadRequest(\"'background' mode is not supported\"). metadata != null && !is_object → BadRequest. service_tier != null → validate_service_tier. prompt_cache_key != null → validate_prompt_cache_key. user != null && !is_string → BadRequest. include != null: !is_array || не все строки → BadRequest(\"'include' must be an array of strings\"). truncation != null: !is_string → BadRequest; != \"disabled\" → BadRequest(\"unsupported 'truncation': only 'disabled' is supported\").
- out = object(). model != null → out[\"model\"] = model.
- instructions != null: !is_string → BadRequest; не пусто → messages.push({role: system, content}).
- input отсутствует/null → BadRequest(\"'input' is required\", \"input\"). is_string → messages.push({role: user, content}). is_array: pending_calls = []; pending_reasoning = \"\"; лямбда flush_pending_turn(): пусто → return; !pending_calls.empty() → flush_pending_assistant(pending_calls, messages); pending_reasoning не пуст → prev = messages.back(); existing reasoning_content → append; иначе set; clear. Иначе → messages.push({role: assistant, content: \"\", reasoning_content: pending_reasoning}); clear. По item: is_string → flush_pending_turn(); push {role: user, content}. !is_object → BadRequest(\"each input item must be an object\"). type/role = string_at.
  - (!type || type == \"message\") && role: mapped_role = role == \"developer\" ? \"system\" : role. mapped_role != \"assistant\" → flush_pending_turn(). content = content_it == end || null ? \"\" : convert_responses_content. msg = {role: mapped_role, content}. mapped_role == \"assistant\" && pending_reasoning не пуст → msg[\"reasoning_content\"] = pending_reasoning; clear. push.
  - type == \"function_call\": call_id = string_at(call_id) ?? string_at(id); name = string_at(name). Нет call_id или name → BadRequest(\"function_call item requires 'call_id' and 'name'\"). args = arguments null/отсутствует → \"{}\"; is_string → get; иначе dump(). pending_calls.push({id: call_id, type: function, function: {name, arguments: args}}).
  - type == \"function_call_output\": flush_pending_turn(). call_id = string_at(call_id). Нет: name = string_at(name); tool_namespace = string_at(namespace). Если contains(\"call_id\") || !name || name != \"goal_objective\" || !tool_namespace || tool_namespace != \"agent\" → BadRequest(\"function_call_output requires 'call_id'\"). objective = string_at(output); нет → BadRequest(\"goal_objective requires a string 'output'\"). messages.push({role: tool, name, content: name + \":\\n\" + objective}); continue. Иначе: normalized = normalize_tool_content(output ?? null, \"input\", true). messages.push({role: tool, tool_call_id: call_id, content: normalized}).
  - type == \"reasoning\": text = parse_responses_reasoning(item); не пусто → pending_reasoning += text.
  - Иначе → BadRequest(\"unsupported input item type: <type|<missing>>\").
  - После цикла: flush_pending_turn(). Иначе (input не string/array) → BadRequest(\"'input' must be a string or an array\", \"input\").
- messages пуст → BadRequest(\"'input' must produce at least one message\"). out[\"messages\"] = messages.
- tools != null: !is_array → BadRequest. По t: !is_object → BadRequest. type != null && != \"function\": type ∈ {namespace, web_search, web_search_preview} → skip; иначе BadRequest(\"unsupported tool type: \"). contains(\"function\") → push t. Иначе push make_function_tool(t, \"parameters\", \"tools\"). !mapped.empty() → out[\"tools\"] = mapped.
- tool_choice != null: type = is_object ? string_at(type) : null; name = (type == \"function\") ? string_at(name) : null. out[\"tool_choice\"] = name ? make_named_tool_choice(name) : *tool_choice.
- reasoning != null: !is_object → BadRequest. effort != null: !is_string → BadRequest; lower_effort = ascii_lower(trim_ascii(effort)); out[\"reasoning_effort\"] = effort; lower ∈ {none, off} → out[\"enable_thinking\"] = false. summary != null && !is_string → BadRequest.
- text != null: !is_object → BadRequest. format != null: !is_object → BadRequest. type = string_at; нет → BadRequest(\"'text.format.type' must be a string\"). type == \"json_schema\": schema = find(\"schema\"); нет или !is_object → BadRequest(\"text.format requires an object 'schema' when type is 'json_schema'\"). json_schema = {schema}; name → json_schema[\"name\"]; contains(\"strict\") → json_schema[\"strict\"] = strict. out[\"response_format\"] = {type: json_schema, json_schema}. type ∈ {json_object, text} → out[\"response_format\"] = {type}. Иначе → BadRequest(\"unsupported 'text.format.type': \").
- max_output_tokens != null → out[\"max_tokens\"] = оно.
- Копирование ключей (если != null): temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repeat_penalty, repetition_penalty, repeat_last_n, logit_bias, seed, stop, parallel_tool_calls, stream, store, cache_prompt, prompt_cache_key, service_tier.
- return out.

### Json responses_object_json(id, created, model_id, result, input_tokens, output_tokens, status, cached_tokens)
- resolved_status = (status == \"completed\" && finish_reason == \"length\") ? \"incomplete\" : status.
- output = []. resolved_status ∈ {completed, incomplete}: !result.reasoning_content.empty() → push {id: \"rs_\" + id + \"_\" + idx, type: reasoning, status, summary: [{type: summary_text, text}]}. (!result.content.empty() || (reasoning пуст && tool_calls пуст)) → push {id: \"msg_\" + id + \"_\" + idx, type: message, status, role: assistant, content: [{type: output_text, text: content, annotations: []}]}. По tc ∈ result.tool_calls: push {id: \"fc_\" + id + \"_\" + idx, type: function_call, status, call_id: tc.id, name: tc.name, arguments: tc.arguments.empty() ? \"{}\" : tc.arguments}.
- resp = {id: \"resp_\" + id, object: response, created_at, status: resolved_status, model, output}. resolved_status == \"incomplete\" → resp[\"incomplete_details\"] = {reason: max_output_tokens}. resolved_status ∈ {completed, incomplete} → resp[\"usage\"] = {input_tokens, input_tokens_details: {cached_tokens: clamp(cached, 0, max(0, input))}, output_tokens, output_tokens_details: {reasoning_tokens: clamp(result.reasoning_tokens, 0, max(0, output))}, total_tokens}.
- return resp.

## src/serve/router.cpp (1878 строк)

Реализация ModelRouter: каталог моделей (ModelSlot), LRU-вытеснение, VMM RAM-parking, загрузка/выгрузка, drain/close, watchdog. Неймспейс seppia::serve. Зависит от core/{log,math,perf}.h.

### struct ModelSlot (file-local)
- {string id; ModelSpec spec; ModelPhase state = unloaded; uint64_t last_used_tick = 0; size_t parked_bytes = 0; int64_t created = 0; string last_error; uint64_t error_epoch = 0; shared_ptr<ModelHandle> handle; weak_ptr<condition_variable> router_cv; mutable mutex lora_mu; mutable mutex mu; condition_variable drain_cv; int busy = 0; int read_refs = 0}.

### Анонимный неймспейс
- **hash_bytes(h, s)** — h = hash_combine(h, size(s)); по байтам: h = (h ^ c) * 1099511628211 (FNV-1a); return splitmix64(h).
- **hash_model_spec(spec, engine, model_hash_out, edit_hash_out)** — mh = 0x5E991A004D4F444C; hash_bytes(mh, spec.id); try: hash_bytes(mh, path_utf8(model_path)); по lora: hash id, path, bit_cast strength, mode. catch(...). eh = 0; has_edit = false; es = spec.engine_options.edit; try: ablation_path не пуст → has_edit, eh = hash_bytes(eh ^ 0xA81A710B, path). steer_path не пуст → eh = hash_bytes(eh ^ 0x57EE4001, path); hash_combine(eh, bit_cast steer_scale). control_vectors не пусты → по cv: eh = hash_bytes(eh ^ 0xC7EC7002, cv.path); hash_combine(eh, bit_cast cv.scale); hash_combine(eh, control_layer_start); hash_combine(eh, control_layer_end). catch(...). try: st = engine.live_stats(); по active_loras: mh = hash_bytes(mh ^ 0x104A104A, l.id); hash path_utf8; hash strength/mode. st.edit_kind != none → has_edit; eh = hash_combine(eh ^ 0xED17ED17, edit_kind). catch(...). model_hash_out = mh ? mh : 1; edit_hash_out = has_edit ? (eh ? eh : 1) : 0.
- **erase_card_owners_locked(card_owner, slot)** — по dev ∈ slot.spec.device_indices: если card_owner[dev] == slot.id → erase.
- **close_handle_outside_lock(handle)** — !handle → return. sc = handle->scheduler; sc → try sc->close() catch(...); sc.reset(); handle.reset().

### SlotPin
- **ctor/dtor/move** — стандартные.
- **static SlotPin pin_locked(slot, ready_only, router_closing)** — router_closing || !slot || !slot->handle → {}. ready_only && state != ready → {}. !ready_only && state ∉ {ready, draining} → {}. h = slot->handle; sc = h ? h->scheduler : null. lock_guard(slot->mu): ++read_refs. return SlotPin(slot, h, sc).
- **release()** — !slot_ → return. scheduler_.reset(); handle_.reset(). lock_guard(slot_->mu): --read_refs (если > 0); notify_drain = (read_refs == 0); notify_router = (busy == 0 && read_refs == 0). notify_drain → drain_cv.notify_all(). notify_router → router_cv.lock() → notify_all. slot_.reset(). (Комментарий: только slot->mu, никогда router_mu_, для иерархии захватов в ~SlotPin.)

### ModelHandle
- **ctor(model_id, devices, max_len, created, sampling, engine, fmt, max_queue, model_hash, edit_hash)** — max_model_len = max_len > 0 ? min(max_len, engine->max_ctx_tokens()) : engine->max_ctx_tokens(). grammar(fmt). scheduler = make_shared<Scheduler>(*engine, fmt.stop_ids(), max_queue).
- **~ModelHandle()** — scheduler → scheduler->close().

### ModelPin
- **ctor/dtor/move** — стандартные. **release()** — !slot_ → return. handle_.reset(). lock_guard(slot_->mu): --busy (если > 0); notify = (busy == 0 && read_refs == 0). notify → drain_cv.notify_all(); router_cv.lock() → notify_all. slot_.reset(). (Комментарий: только level-2 lock, никогда router_mu_ в ~ModelPin.)

### void validate_router_options(specs, opts, supports_vmm_park)
- max_loaded_models < 1 → invalid_argument(\"--max-loaded-models must be >= 1\"). max_queue_per_model < 0 → invalid_argument. !(queue_timeout_s > 0) || !isfinite || > k_max_router_timeout_s → invalid_argument(\"--queue-timeout-s must be in (0, 86400]\"). ram_park_budget_bytes > 0 && !supports_vmm_park → invalid_argument(\"--model-cache VMM RAM parking is only supported on Linux (unsupported on Windows WDDM)\"). По spec: id пуст → invalid_argument; дубликат id → invalid_argument; device_indices пуст → invalid_argument; size > 1 → invalid_argument(\"multi-GPU tensor parallelism is not supported yet\"); device_indices[0] < 0 → invalid_argument. spec.engine_options.device_index = device_indices[0].

### ModelRouter::PendingSwapScope
- {ModelRouter& router; string id; bool active = false}. ctor(r, model_id). **register_locked()** — !active → ++router.pending_swaps_[id]; active = true. **~PendingSwapScope()** — !active → return. lock_guard(router.router_mu_): pending_swaps_[id] --; ≤ 0 → erase. router.router_cv_->notify_all().

### ModelRouter::OpScope
- {ModelRouter& router; bool active = false}. **ctor(r, allow_during_drain = false)** — lock_guard(router.router_mu_): router.closing_ || router.closed_ || (!allow_during_drain && router.draining_) → return. ++router.in_flight_ops_; active = true. **~OpScope()** — active → lock_guard: --in_flight_ops_; == 0 → ops_cv_.notify_all(). copy deleted. **operator bool()** → active.

### ModelRouter::ModelRouter(specs, options, factory)
- opts_ = options; factory_ = factory; supports_vmm_park_ = os::supports_vmm_ram_parking(); router_cv_ = make_shared<condition_variable>(); max_queue_ = max(0, opts_.max_queue_per_model). validate_router_options(specs, opts_, supports_vmm_park_). now = time(nullptr). catalog_.reserve. По spec: slot = make_shared<ModelSlot>; slot->id/spec/created = now; slot->router_cv = router_cv_; by_id_.emplace(id, slot); catalog_.push_back. ram_park_budget_bytes > 0 && park_monitor_interval_ms > 0 → watchdog_thread_ = thread(watchdog_loop).

### ~ModelRouter() → close().

### void apply_max_batch_override(Engine&) const noexcept
- override_limit = max_batch_override_.load(acquire). ≤ 0 → return. clamped = min(override_limit, max(1, engine.max_batch())). engine.set_max_batch_limit(clamped).

### void free_parked_bytes_locked(size_t bytes) noexcept
- bytes == 0 → return. ram_park_reserved_bytes_ = ≥ bytes ? − bytes : 0. cur = parked_total_bytes_.load(acquire). fetch_sub(min(cur, bytes), acq_rel).

### void complete_unload(slot, handle&, reserved_bytes) noexcept
- close_handle_outside_lock(handle). lock_guard(router_mu_): reserved_bytes > 0 → ram_park_reserved_bytes_ -= (saturating). erase_card_owners_locked(card_owner_, *slot). slot->handle.reset(); slot->parked_bytes = 0; slot->state = unloaded. router_cv_->notify_all().

### RouterStatus detach_drained_handle(slot, cancel, timeout_s, abort_on_drain, next_state, handle_out)
- restore_ready_locked лямбда: !closing_ && !closed_ && slot->state == draining && slot->handle → state = ready.
- Цикл: dr = wait_slot_drained(slot, cancel, timeout_s). !dr.ok() → lock_guard(router_mu_): restore; router_cv_->notify_all(); return dr. lock_guard(router_mu_): abort_on_drain && (draining_ || closing_ || closed_) → restore; notify; return {server_draining, \"server is draining\"}. lock_guard(slot->mu): busy == 0 && read_refs == 0 → handle_out = move(slot->handle); next_state.has_value() → slot->state = *next_state; return {none, {}}.

### shared_ptr<ModelHandle> make_handle(spec, created, engine, fmt) const
- apply_max_batch_override(*engine). mh = eh = 0. hash_model_spec(spec, *engine, mh, eh). return make_shared<ModelHandle>(spec.id, spec.device_indices, spec.max_model_len, created, spec.sampling_defaults, move(engine), move(fmt), max_queue_.load(acquire), mh, eh).

### void adopt_loaded(id, engine, fmt)
- !engine → invalid_argument(\"ModelRouter::adopt_loaded: engine is null\"). OpScope op_scope(*this); !op_scope → engine.reset(); return.
- lock_guard(router_mu_): draining_/closing_/closed_ → aborted = true. Иначе: slot = find_slot_locked(id); !slot → invalid_argument(\"unknown model\"); state == loading || draining → runtime_error(\"model '<id>' is busy\"); spec_copy = slot->spec; created_copy = slot->created. state == parked → old_parked = exchange(slot->parked_bytes, 0); free_parked_bytes_locked(old_parked); old_handle = move(slot->handle); slot->state = loading. Иначе если slot->handle → slot->state = draining; drain_ready = true. Иначе slot->state = loading.
- aborted → return. drain_ready → dr = detach_drained_handle(slot, {}, nullopt, true, loading, old_handle); !dr.ok() → engine.reset(); return. close_handle_outside_lock(old_handle).
- try handle = make_handle(spec_copy, created_copy, move(engine), move(fmt)) catch → lock_guard(router_mu_): erase_card_owners_locked; slot->handle.reset(); slot->state = unloaded; router_cv_->notify_all(); throw.
- lock_guard(router_mu_): draining_/closing_/closed_ → rejected = move(handle). Иначе: по dev card_owner_[dev] = slot->id; slot->handle = move(handle); slot->state = ready; slot->last_used_tick = ++lru_clock_; slot->last_error.clear().
- rejected → complete_unload(slot, rejected); return. router_cv_->notify_all().

### shared_ptr<ModelSlot> find_slot_locked(id) const noexcept
- id пуст && catalog_.size() == 1 → catalog_[0]. by_id_.find(id); не найден → null.

### bool has_conflicting_pending_swap_locked(slot) const
- pending_swaps_ пуст → false. at_capacity = active_resident_count_locked() ≥ opts_.max_loaded_models. По [other_id, count] ∈ pending_swaps_: count ≤ 0 || other_id == slot.id → continue. other = by_id_[other_id]; other.state ∈ {ready, loading} → continue. По dev ∈ other.spec.device_indices: dev ∈ slot.spec.device_indices → true. at_capacity: replaces_same_card = есть dev ∈ other.spec.device_indices с card_owner_[dev] != other.id; !replaces_same_card → true. Иначе false.

### int active_resident_count_locked() const noexcept
- По catalog_: state ∈ {ready, loading, draining} → ++n. return n.

### bool cards_busy_locked(devices, self_id) const
- По dev: card_owner.find(dev); не найден || owner == self_id → continue. sit = by_id_[owner]; sit->second.state ∈ {loading, draining} → true. Иначе false.

### bool plan_victims_locked(target, victims_out)
- victims_out.clear(). cards_busy_locked(target->spec.device_indices, target->id) → false. is_idle лямбда: lock_guard(s.mu); return s.busy == 0. picked = unordered_set<string>. По dev ∈ target->spec.device_indices: owner = card_owner[dev]; не найден || == target->id → continue. sit = by_id_[owner]; state != ready || !is_idle → false. picked.insert(id).second → victims_out.push_back(sit->second).
- projected = active_resident_count_locked() − victims_out.size(). Цикл while projected ≥ max_loaded_models: oldest = слот с state == ready, не picked, is_idle, минимальным last_used_tick (исключая target->id). !oldest → false. picked.insert; victims_out.push_back; --projected. return true.

### void wake_all_slot_drains_locked() noexcept
- По catalog_: lock_guard(s->mu) (пустой блок); s->drain_cv.notify_all().

### RouterStatus wait_slot_drained(slot, cancel, timeout_s)
- has_deadline = timeout_s.has_value(); deadline = has_deadline ? now + clamp_timeout_duration(*timeout_s) : time_point{}. unique_lock(slot->mu). Цикл: busy == 0 && read_refs == 0 → {none, {}}. drain_abort_.load(acquire) → {server_draining, \"server is draining\"}. cancel.is_requested() → {queue_timeout, \"operation cancelled while draining slot\"}. has_deadline && now ≥ deadline → {busy, \"timed out waiting for active requests to drain\"}. pred = (busy == 0 && read_refs == 0) || drain_abort_ || cancel. has_deadline → slice = cancel.reason ? min(deadline, now + 15ms) : deadline; drain_cv.wait_until(lk, slice, pred). Иначе cancel.reason → drain_cv.wait_for(lk, 15ms, pred). Иначе drain_cv.wait(lk, pred).

### bool try_reserve_ram_park_locked(vram_bytes, avail_bytes) noexcept
- fits_budget = vram_bytes ≤ ram_park_budget_bytes && ram_park_reserved_bytes_ ≤ ram_park_budget_bytes − vram_bytes. fits_floor = avail_bytes ≥ ram_floor_bytes && avail_bytes − ram_floor_bytes ≥ vram_bytes. !fits_budget || !fits_floor → false. ram_park_reserved_bytes_ += vram_bytes; return true.

### void unreserve_ram_park_locked(bytes) noexcept
- ram_park_reserved_bytes_ = ≥ bytes ? − bytes : 0.

### bool commit_parked_slot(slot, handle&, vram_bytes, reserved) noexcept
- lock_guard(router_mu_): draining_/closing_/closed_ → aborted = true. Иначе erase_card_owners_locked; slot->handle = move(handle); slot->parked_bytes = vram_bytes; parked_total_bytes_.fetch_add(vram_bytes, acq_rel); slot->state = parked.
- aborted → complete_unload(slot, handle, reserved); return false. router_cv_->notify_all(); return true.

### RouterStatus evict_or_park_victim(victim, force_unload, cancel, timeout_s)
- dr = detach_drained_handle(victim, cancel, timeout_s, false, nullopt, handle). !dr.ok() → return dr. !handle → complete_unload(victim, handle); return {none, {}}.
- parked = false; vram_bytes = reserved = 0. !force_unload && ram_park_budget_bytes > 0 && supports_vmm_park_ → try: vram_bytes = handle->engine ? engine->resident_vram_bytes() : 0. vram_bytes > 0 → avail = mem_avail_bytes(); lock_guard(router_mu_): !draining_ && !closing_ && !closed_ && try_reserve_ram_park_locked(vram_bytes, avail) → reserved = vram_bytes; can_reserve = true. can_reserve → handle->scheduler → scheduler->close(). engine->sleep_to_ram(opts_.ram_floor_bytes()) → parked = true. Иначе lock_guard(router_mu_): unreserve_ram_park_locked(exchange(reserved, 0)). catch(...) → reserved > 0 → unreserve; parked = false.
- parked → return commit_parked_slot(victim, handle, vram_bytes, reserved) ? {none, {}} : {server_draining, \"server is draining\"}.
- complete_unload(victim, handle); return {none, {}}.

### ModelAcquire try_acquire_ready(id)
- lock_guard(router_mu_). draining_/closing_/closed_ → {{}, {server_draining}}. target = find_slot_locked(id); !target → {unknown_model, \"unknown model '<id>'\"}. target.state == ready && handle && !has_conflicting_pending_swap_locked(*target) → last_used_tick = ++lru_clock_; lock_guard(target->mu); ++busy; return {ModelPin(target, handle), {none, {}}}. Иначе {{}, {busy, \"model is not immediately ready\"}}.

### SlotPin pin_slot(id, ready_only) const noexcept
- lock_guard(router_mu_); return SlotPin::pin_locked(find_slot_locked(id), ready_only, closing_ || closed_).

### ModelAcquire acquire(id, cancel)
- OpScope op_scope(*this); !op_scope → {{}, {server_draining}}. deadline = now + clamp_timeout_duration(opts_.queue_timeout_s).
- lock_guard(router_mu_): draining_/closing_/closed_ → {server_draining}. target = find_slot_locked(id); !target → {unknown_model}. entry_error_epoch = target->error_epoch. state == ready && handle && !has_conflicting_pending_swap → last_used_tick = ++lru_clock_; ++busy; return {ModelPin, {none, {}}}.
- PendingSwapScope swap_scope(*this, target->id). Бесконечный цикл:
  - victims; need_load = false; was_parked = false; parked_handle; parked_reserved_bytes = 0.
  - unique_lock(router_mu_): draining/closing/closed → {server_draining}. cancel.is_requested() → {queue_timeout, \"request cancelled while waiting for model\"}. target.state == ready && handle: !has_conflicting → ++busy; return {ModelPin, {none, {}}}. Иначе state ∈ {unloaded, parked} → swap_scope.register_locked(); plan_victims_locked(target, victims) → was_parked = (state == parked); was_parked → parked_handle = move(target->handle); parked_reserved_bytes = exchange(target->parked_bytes, 0). По victims: v->state = draining. target->state = loading; target->last_error.clear(); card_owner_[dev] = target->id; need_load = true. Иначе → swap_scope.register_locked().
  - !need_load: now ≥ deadline → {queue_timeout, \"timed out waiting for model '<id>'\"}. wait_until = min(deadline, now + 5ms); router_cv_->wait_until(lk, wait_until). draining/closing/closed → {server_draining}. target.state == unloaded && !last_error.empty() && error_epoch > entry_error_epoch → {load_failed, last_error}. continue.
  - need_load: AcquireRollback (локальная структура) — деструктор: !done → close_handle_outside_lock(parked_handle); lock_guard(self.router_mu_): free_parked_bytes_locked(exchange(parked_reserved_bytes, 0)); erase_card_owners_locked(self.card_owner_, *target); по victims: state == draining → (handle && !closing_ && !closed_) → state = ready + card_owner restore; иначе erase_card_owners + state = unloaded. target->handle.reset(); parked_bytes = 0; state = unloaded. poison_error && !draining_ && !closing_ && !closed_ → target->last_error = \"failed evicting victim model\"; ++error_epoch. self.router_cv_->notify_all(). rollback{...committed_or_cleaned, poison_error}.
  - evict_status = {none, {}}. По victim: rem_s = now < deadline ? duration(deadline − now) : 0.0; evict_status = evict_or_park_victim(victim, false, cancel, rem_s). !ok → break. !evict_status.ok(): error ∈ {queue_timeout, busy, server_draining} → poison_error = false. return {{}, evict_status}.
  - committed; woken_sched; load_err. try: was_parked && parked_handle && parked_handle->engine → engine->wake_from_ram() → apply_max_batch_override; woken_sched = make_shared<Scheduler>(*engine, fmt.stop_ids(), max_queue_); committed = move(parked_handle). Иначе close_handle_outside_lock(parked_handle). parked_reserved_bytes > 0 → lock_guard(router_mu_): free_parked_bytes_locked(exchange(parked_reserved_bytes, 0)). !committed → !factory_ → throw runtime_error(\"no model factory configured for '<id>'\"); loaded = factory_(target->spec); !loaded.engine → throw runtime_error(\"model factory returned null engine for '<id>'\"); committed = make_handle(target->spec, target->created, move(loaded.engine), move(loaded.fmt)). catch exception → load_err = what; catch(...) → load_err = \"unknown error loading model\".
  - committed: unique_lock(router_mu_): !draining_ && !closing_ && !closed_ → apply_max_batch_override(*committed->engine); woken_sched → old_sched = exchange(committed->scheduler, move(woken_sched)). target->handle = committed; parked_bytes = 0; state = ready; last_used_tick = ++lru_clock_; last_error.clear(); lock_guard slot_lk(target->mu); ++busy; committed_or_cleaned = true; router_cv_->notify_all(); lk.unlock(); old_sched.reset(); return {ModelPin(target, move(committed)), {none, {}}}. Иначе drain_rejected = true. drain_rejected → woken_sched → close + reset; close_handle_outside_lock(committed).
  - woken_sched → close + reset. close_handle_outside_lock(parked_handle); close_handle_outside_lock(committed).
  - lock_guard(router_mu_): free_parked_bytes_locked(exchange(parked_reserved_bytes, 0)); erase_card_owners_locked(card_owner_, *target); target->handle.reset(); parked_bytes = 0; state = unloaded; was_draining = draining_ || closing_ || closed_; !load_err.empty() → target->last_error = load_err; ++error_epoch. committed_or_cleaned = true. router_cv_->notify_all(). !load_err.empty() → return {{}, {load_failed, load_err}}. Иначе return {{}, {was_draining ? server_draining : load_failed, \"server is draining\"}}.

### Остальные методы ModelRouter
- **bool is_ready(id) const noexcept** — lock_guard(router_mu_); slot = find_slot_locked(id); return slot && slot->state == ready.
- **bool has_model(id) const noexcept** — lock_guard; find_slot_locked(id) != null.
- **size_t catalog_size() const noexcept** — lock_guard; catalog_.size().
- **string default_model_id() const** — lock_guard; catalog_.empty() ? \"\" : catalog_[0]->id.
- **vector<ModelSnapshot> list() const** — struct RawSlot {slot, phase, parked_bytes, slot_pin}. lock_guard(router_mu_): по catalog_: raw.push_back({s, s->state, s->parked_bytes, SlotPin::pin_locked(s, true, closing_ || closed_)}). По RawSlot: handle = slot_pin.handle(); scheduler = slot_pin.scheduler(). snapshot.id = slot->id; phase; device_indices; max_model_len = handle ? handle->max_model_len : spec.max_model_len; created; sampling_defaults; has_vision = handle && engine ? engine->has_vision() : false; is_healthy = handle && engine ? engine->is_healthy() : true; vision_grid = engine ? engine->vision_grid() : image::GridSpec{}; parked_bytes. lock_guard(slot->mu): active_pins = busy. handle && phase == ready → scheduler → snapshot.queue = scheduler->stats(); engine → snapshot.live = engine->live_stats(). return out.
- **optional<ModelSnapshot> find(id) const** — по list(): id совпал → move. Иначе nullopt.
- **optional<MemoryMap> memory_map(id) const** — slot_pin = pin_slot(id, true); !slot_pin || !handle()->engine → nullopt. return engine->memory_map().
- **RouterStatus load(id, cancel)** — return acquire(id, cancel).status.
- **RouterStatus unload(id, cancel, timeout_s)** — OpScope(*this, true); !op_scope → {server_draining}. lock_guard(router_mu_): target = find_slot_locked(id); !target → {unknown_model}. state == unloaded → {none, {}}. state ∈ {loading, draining} → {busy, \"model is currently transitioning\"}. state == parked → pb = parked_bytes; old_parked = move(handle); state = draining. Иначе state = draining. old_parked → close_handle_outside_lock(old_parked); lock_guard: free_parked_bytes_locked(pb); parked_bytes = 0; state = unloaded; router_cv_->notify_all(); return {none, {}}. Иначе return evict_or_park_victim(target, true, cancel, timeout_s).
- **RouterStatus sleep(id, cancel, timeout_s)** — !supports_vmm_park_ → {unsupported, \"VMM RAM parking is unsupported on this platform\"}. ram_park_budget_bytes == 0 → {unsupported, \"RAM parking is disabled (configure --model-cache to enable)\"}. OpScope; !op_scope → {server_draining}. lock_guard(router_mu_): draining/closing/closed → {server_draining}. target = find_slot_locked(id); !target → {unknown_model}. state == parked → {none, {}}. state != ready → {busy, \"model is not ready\"}. state = draining. handle = detach_drained_handle(target, cancel, timeout_s, true, nullopt, handle). !dr.ok() → return dr. !handle || !handle->engine → lock_guard: !closed_ → state = unloaded; notify; return {unsupported, \"engine missing\"}. !handle->engine->can_sleep_to_ram() → lock_guard: draining/closing/closed → aborted_for_drain; иначе target->handle = move(handle); state = ready. aborted_for_drain → complete_unload; return {server_draining}. notify; return {unsupported, \"model runtime does not support RAM parking\"}. vram_bytes = engine->resident_vram_bytes(); avail = mem_avail_bytes(); reserved = 0. lock_guard(router_mu_): draining/closing/closed → aborted_for_drain. Иначе vram_bytes > 0: !try_reserve_ram_park_locked(vram_bytes, avail) → target->handle = move(handle); state = ready; notify; return {busy, \"RAM park budget or host RAM floor exceeded\"}. reserved = vram_bytes. aborted_for_drain → complete_unload; return {server_draining}. handle->scheduler → close(). slept = try engine->sleep_to_ram(opts_.ram_floor_bytes) catch → false. !slept → new_sched = try make_shared<Scheduler>(*engine, fmt.stop_ids(), max_queue_) catch → null. lock_guard(router_mu_): unreserve_ram_park_locked(reserved). draining/closing/closed || !new_sched → was_draining. Иначе old_sched = exchange(handle->scheduler, move(new_sched)); target->handle = move(handle); state = ready; notify. old_sched.reset(). handle → new_sched → close + reset; complete_unload(target, handle). was_draining → {server_draining}. Иначе {unsupported, \"model runtime does not support RAM parking\"}. slept → return commit_parked_slot(target, handle, vram_bytes, reserved) ? {none, {}} : {server_draining, \"server is draining\"}.
- **RouterStatus wake(id, cancel)** — return load(id, cancel).
- **RouterStatus for_each_ready_handle(id, fn, cancel, timeout_s)** — OpScope(*this); !op_scope → {server_draining}. explicit_target = !id.empty(). targets: !explicit_target → catalog_; иначе find_slot_locked(id); !s → {unknown_model}; targets.push_back. По s: lock_guard(router_mu_): draining/closing/closed → {server_draining}. s->state != ready || !s->handle → explicit_target → {busy, \"model '<id>' is not ready (state=<name>)\"}; иначе continue. s->state = draining. Restore struct ( RAII): деструктор — lock_guard(router_mu_): handle → (!closing_ && !closed_) → slot->handle = move(handle); иначе to_drop = move(handle). slot->state == draining && !closing_ && !closed_ && slot->handle → state = ready. close_handle_outside_lock(to_drop); router_cv_->notify_all(). dr = detach_drained_handle(s, cancel, timeout_s, true, nullopt, handle); !dr.ok() → return dr. handle → fn(*handle). return {none, {}}.
- **RouterStatus clear_caches(id, mask, cancel, timeout_s)** — for_each_ready_handle(id, [mask](handle) { handle.engine → engine->clear_caches(mask); handle.grammar.clear_cache(); }, cancel, timeout_s).
- **RouterStatus force_park_caches(id, parked_out, cancel, timeout_s)** — total = 0; r = for_each_ready_handle(id, [&](handle) { handle.engine → total += engine->flush_kv_to_disk(); }, ...). parked_out → *parked_out = total. return r.
- **vector<LoraAdapterSpec> configured_loras(id) const** — lock_guard(router_mu_); s = find_slot_locked(id); !s → {}. return s->spec.engine_options.loras.
- **RouterStatus mutate_loras(id, mutator, cancel, timeout_s)** — OpScope(*this); !op_scope → {server_draining}. lock_guard(router_mu_): draining/closing/closed → {server_draining}; slot = find_slot_locked(id). !slot → {unknown_model}. lock_guard(slot->lora_mu). lock_guard(router_mu_): draining/closing/closed → {server_draining}; loras = slot->spec.engine_options.loras. mut_res = mutator(loras); !ok → return mut_res. return reload_with_loras_serialized(slot, move(loras), cancel, timeout_s).
- **RouterStatus reload_with_loras(id, loras, cancel, timeout_s)** — OpScope; !op_scope → {server_draining}. lock_guard(router_mu_): draining/closing/closed → {server_draining}; slot = find_slot_locked(id). !slot → {unknown_model}. lock_guard(slot->lora_mu); return reload_with_loras_serialized(slot, move(loras), cancel, timeout_s).
- **RouterStatus reload_with_loras_serialized(slot, loras, cancel, timeout_s)** — old_handle; prev_spec; next_spec; was_ready = false; parked_pb = 0. unique_lock(router_mu_): draining/closing/closed → {server_draining}. slot->state ∈ {loading, draining} → {busy, \"model is currently transitioning\"}. state != ready: state == parked → parked_pb = parked_bytes; old_handle = move(handle); state = draining. slot->spec.engine_options.loras = move(loras); lk.unlock(). old_handle → close_handle_outside_lock; lock_guard(router_mu_): free_parked_bytes_locked(parked_pb); parked_bytes = 0; state = unloaded; notify; return {none, {}}. Иначе return {none, {}}. !factory_ → {unsupported, \"model factory not configured for LoRA reload\"}. was_ready = true; prev_spec = slot->spec; next_spec = slot->spec; next_spec.engine_options.loras = loras; slot->state = draining. !was_ready → {none, {}}. dr = detach_drained_handle(slot, cancel, timeout_s, true, loading, old_handle); !dr.ok() → return dr. close_handle_outside_lock(old_handle). open_for лямбда(sp) → loaded = factory_(sp); !loaded.engine → throw runtime_error(\"model factory returned null engine\"); return make_handle(sp, slot->created, move(loaded.engine), move(loaded.fmt)). err; committed. try committed = open_for(next_spec) catch → err. committed: lock_guard(router_mu_): draining/closing/closed → rejected = move(committed). Иначе apply_max_batch_override; slot->spec.engine_options.loras = move(loras); slot->handle = move(committed); state = ready; last_error.clear(). rejected → complete_unload(slot, rejected); return {server_draining}. notify; return {none, {}}. Иначе: lock_guard(router_mu_): draining/closing/closed → erase_card_owners; handle.reset(); state = unloaded; notify; return {server_draining}. restored = try open_for(prev_spec) catch → null. lock_guard(router_mu_): restored && !draining/closing/closed → apply_max_batch_override; slot->handle = move(restored); state = ready; notify; return {load_failed, err}. restored → rejected_restored = move(restored); drain_rejected = true. rejected_restored → close_handle_outside_lock. lock_guard(router_mu_): erase_card_owners; handle.reset(); state = unloaded; !drain_rejected → last_error = err; ++error_epoch. notify. drain_rejected → {server_draining}. Иначе {load_failed, err}.
- **bool cancel_request(id, reason)** — id пуст → false. По pin_all_slots(false): pin.scheduler() && cancel_by_id(id, reason) → true. Иначе false.
- **void cancel_all_requests(reason) noexcept** — try: по pin_all_slots(false): pin.scheduler() → по in_flight(): cancel_by_id(snapshot.job_id, reason). catch(...).
- **vector<JobSnapshot> in_flight_requests() const** — по pin_all_slots(false): pin.scheduler() → по in_flight(): snapshot.model_id пуст → pin.handle()->model_id; out.push_back(move). return out.
- **vector<SlotPin> pin_all_slots(bool ready_only) const** — lock_guard(router_mu_); pins.reserve(catalog_.size()); по catalog_: pin = SlotPin::pin_locked(slot, ready_only, closing_ || closed_) → pins.push_back(move). return pins.
- **void set_max_queue(int max_queue) noexcept** — clamped = max(0, max_queue); max_queue_.store(clamped, release). count = catalog_.size(). По i: pin = {lock_guard(router_mu_): SlotPin::pin_locked(catalog_[i], false, closing_ || closed_)}; pin && pin.scheduler() → set_max_queue(clamped).
- **int active_max_batch() const noexcept** — lock_guard(router_mu_); limit = 1; any_ready = false. По catalog_: state == ready && handle && engine → cap = max(1, engine->max_batch()); limit = any_ready ? min(limit, cap) : cap; any_ready = true. return limit.
- **int effective_max_batch() const noexcept** (test-hook) — cap = active_max_batch(); ov = max_batch_override_.load(acquire); return ov > 0 ? min(cap, ov) : cap.
- **bool set_max_batch_limit(int max_batch) noexcept** — max_batch < 1 → false. lock_guard(router_mu_). prev_override = max_batch_override_.load(acquire). ready_n = 0. По catalog_: state == ready && handle && engine → max_batch > max(1, engine->max_batch()) → false; ++ready_n. ready_n == 0 && max_batch != 1 → false. По i: s = catalog_[i]; не ready/handle/engine → continue. clamped = min(max_batch, max(1, engine->max_batch())). !engine->set_max_batch_limit(clamped) → по j < i: restore = prev_override > 0 ? min(prev_override, cap) : cap; engine->set_max_batch_limit(restore); return false. max_batch_override_.store(max_batch, release); return true.
- **int ready_count() const noexcept** — lock_guard; count = 0. По catalog_: state == ready && (!handle || !engine || engine->is_healthy()) → ++count. return count.
- **bool has_unhealthy_model() const noexcept** — lock_guard. По catalog_: state == ready && handle && engine && !engine->is_healthy() → true. Иначе false.
- **bool all_models_failed() const noexcept** — lock_guard. catalog_.empty() → false. По catalog_: state != unloaded || error_epoch == 0 || last_error.empty() → false. return true.
- **void start_drain() noexcept** — lock_guard(router_mu_): draining_ = true; drain_abort_.store(true, release); wake_all_slot_drains_locked(). router_cv_->notify_all().
- **void close() noexcept** — thread to_join; bool is_closer = false. lock_guard(watchdog_mu_): !stop_watchdog_ → stop_watchdog_ = true; is_closer = true; to_join = move(watchdog_thread_). !is_closer → unique_lock(router_mu_); router_cv_->wait(lk, closed_); return. watchdog_cv_.notify_all(); to_join.joinable() → join. unique_lock(router_mu_): draining_ = true; closing_ = true; drain_abort_.store(true, release); wake_all_slot_drains_locked(); router_cv_->notify_all(); ops_cv_.wait(lk, in_flight_ops_ == 0). По i < catalog_.size(): slot = catalog_[i]; h = move(slot->handle); slot->parked_bytes = 0; slot->state = unloaded. slot → unique_lock(slot->mu); slot->drain_cv.wait(slk, read_refs == 0). h → sc = h->scheduler; sc → try sc->close() catch(...). h->engine && !h->engine->is_parked() → try flush_kv_to_disk() catch(...). sc.reset(); h.reset(). lock_guard(router_mu_): card_owner_.clear(); ram_park_reserved_bytes_ = 0; parked_total_bytes_.store(0, release); closed_ = true; wake_all_slot_drains_locked(). router_cv_->notify_all().
- **size_t mem_avail_bytes() const noexcept** — opts_.mem_avail_fn → try return mem_avail_fn() catch → 0. Иначе os::host_mem_info().effective_available_bytes().
- **void watchdog_loop()** — try: unique_lock(watchdog_mu_); interval = milliseconds(max(5, park_monitor_interval_ms)). Цикл while !stop_watchdog_: watchdog_cv_.wait_for(wlk, interval, stop_watchdog_); stop → break. wlk.unlock(). Цикл while parked_total_bytes_.load(acquire) > 0 && mem_avail_bytes() < ram_floor_bytes: lock_guard(watchdog_mu_): stop_watchdog_ → break. OpScope op_scope(*this, true); !op_scope → break. oldest; evicted_handle; pb = 0. lock_guard(router_mu_): по catalog_: state == parked → oldest = min last_used_tick. oldest → pb = parked_bytes; evicted_handle = move(handle); state = draining. !oldest → break. close_handle_outside_lock(evicted_handle). lock_guard(router_mu_): free_parked_bytes_locked(pb); parked_bytes = 0; state = unloaded. router_cv_->notify_all(). wlk.lock(). catch exception → log::error(\"ModelRouter watchdog error: \" + what). catch(...) → log::error(\"ModelRouter watchdog error: unknown exception\").

## src/serve/router.h (336 строк)

`#pragma once`. Неймспейс seppia::serve. Зависит от core/os.h, core/string_map.h, engine/scheduler.h, seppia/engine.h, text/{chat,grammar}.h.

### Константы и хелперы
- **constexpr double k_max_router_timeout_s = 86400.0**.
- **inline Clock::duration clamp_timeout_duration(double seconds)** — !isfinite || ≤ 0 → duration::zero(). clamped = min(seconds, k_max_router_timeout_s). us = int64(clamped * 1e6). return duration_cast<Clock::duration>(microseconds(us)).

### enum class ModelPhase : uint8
- {unloaded, loading, ready, draining, parked}.
- **constexpr string_view name_of(ModelPhase)** — \"unloaded\"/\"loading\"/\"ready\"/\"draining\"/\"parked\"; default \"unknown\".

### enum class RouterError : uint8
- {none, unknown_model, queue_full, queue_timeout, server_draining, load_failed, busy, unsupported}.

### struct RouterStatus
- {RouterError error = none; string detail}. bool ok() → error == none.

### struct ModelSpec
- {string id; Options engine_options{}; vector<int> device_indices{0}; int max_model_len = 0; Sampling sampling_defaults{}; string chat_template_override}.

### struct RouterOptions
- {int max_loaded_models = 1; int max_queue_per_model = 64; double queue_timeout_s = 60.0; size_t ram_park_budget_bytes = 0; size_t ram_floor_bytes = 8 GiB; int park_monitor_interval_ms = 2000; function<size_t()> mem_avail_fn}.

### struct LoadedModel / using ModelLoaderFn
- LoadedModel {unique_ptr<Engine> engine; text::ChatFormat fmt}. ModelLoaderFn = function<LoadedModel(const ModelSpec&)>.

### struct ModelHandle
- ctor(model_id, devices, max_len, created, sampling, engine, fmt, max_queue, model_hash = 0, edit_hash = 0); ~ModelHandle(); copy deleted.
- Поля: model_id; device_indices; max_model_len; created; sampling_defaults; model_hash; edit_hash; unique_ptr<Engine> engine; text::ChatFormat fmt; text::GrammarCache grammar; shared_ptr<Scheduler> scheduler.

### class ModelPin
- default ctor; ctor(shared_ptr<ModelSlot>, shared_ptr<ModelHandle>); ~ModelPin(); copy deleted; move ctor/assign.
- operator bool → handle_ != null. get() → handle_.get(). operator*/-> . release().
- Приватно: slot_; handle_.

### class SlotPin
- default ctor; ctor(slot, handle, scheduler); ~SlotPin(); copy deleted; move.
- operator bool → handle_ != null. handle() → const ref shared_ptr<ModelHandle>. scheduler() → const ref shared_ptr<Scheduler>. release().
- Приватно: friend class ModelRouter; static SlotPin pin_locked(slot, ready_only, router_closing) noexcept. Поля: slot_; handle_; scheduler_.

### struct ModelAcquire
- {ModelPin pin; RouterStatus status}.

### struct ModelSnapshot
- {string id; ModelPhase phase = unloaded; vector<int> device_indices; int max_model_len = 0; int64_t created = 0; Sampling sampling_defaults{}; bool has_vision = false; bool is_healthy = true; image::GridSpec vision_grid{}; int active_pins = 0; size_t parked_bytes = 0; SchedulerStats queue{}; optional<LiveStats> live}.

### void validate_router_options(specs, opts, supports_vmm_park = os::supports_vmm_ram_parking())

### class ModelRouter
- **public**: ctor(vector<ModelSpec>, RouterOptions = {}, ModelLoaderFn = {}); ~ModelRouter() noexcept; copy deleted.
  - adopt_loaded(id, unique_ptr<Engine>, ChatFormat).
  - ModelAcquire acquire(id, CancelToken = {}); ModelAcquire try_acquire_ready(id); SlotPin pin_slot(id, ready_only = true) const noexcept.
  - bool is_ready(id) const noexcept; bool has_model(id) const noexcept; size_t catalog_size() const noexcept; string default_model_id() const; vector<ModelSnapshot> list() const; optional<ModelSnapshot> find(id) const; optional<MemoryMap> memory_map(id) const.
  - RouterStatus load(id, cancel = {}); unload(id, cancel = {}, timeout_s = nullopt); sleep(id, cancel = {}, timeout_s = nullopt); wake(id, cancel = {}); clear_caches(id = {}, mask = TierMask::all, cancel = {}, timeout_s = nullopt); force_park_caches(id = {}, parked_out = null, cancel = {}, timeout_s = nullopt); reload_with_loras(id, loras, cancel = {}, timeout_s = nullopt); mutate_loras(id, mutator, cancel = {}, timeout_s = nullopt); vector<LoraAdapterSpec> configured_loras(id) const.
  - bool cancel_request(id, reason = CancelReason::admin_cancel); void cancel_all_requests(reason = CancelReason::shutdown) noexcept; vector<JobSnapshot> in_flight_requests() const.
  - void set_max_queue(int) noexcept; int max_queue() const noexcept (acquire load); int active_max_batch() const noexcept; int effective_max_batch() const noexcept; bool set_max_batch_limit(int) noexcept.
  - int ready_count() const noexcept; bool has_unhealthy_model() const noexcept; bool all_models_failed() const noexcept; size_t parked_bytes() const noexcept (acquire load parked_total_bytes_).
  - void start_drain() noexcept; void close() noexcept.
- **private**: struct PendingSwapScope; struct OpScope. find_slot_locked(id); pin_all_slots(ready_only); try_reserve_ram_park_locked(vram_bytes, avail_bytes); unreserve_ram_park_locked(bytes); commit_parked_slot(slot, handle&, vram_bytes, reserved); free_parked_bytes_locked(bytes); complete_unload(slot, handle&, reserved_bytes = 0); detach_drained_handle(slot, cancel, timeout_s, abort_on_drain, next_state, handle_out); make_handle(spec, created, engine, fmt) const; has_conflicting_pending_swap_locked(slot) const; active_resident_count_locked() const; cards_busy_locked(devices, self_id) const; plan_victims_locked(target, victims_out); wait_slot_drained(slot, cancel = {}, timeout_s = nullopt); evict_or_park_victim(victim, force_unload, cancel = {}, timeout_s = nullopt); wake_all_slot_drains_locked(); watchdog_loop(); mem_avail_bytes() const; for_each_ready_handle(id, fn, cancel = {}, timeout_s = nullopt); reload_with_loras_serialized(slot, loras, cancel = {}, timeout_s = nullopt); apply_max_batch_override(Engine&) const.
- Поля: opts_; factory_; bool supports_vmm_park_ = false; mutable mutex router_mu_; shared_ptr<condition_variable> router_cv_; condition_variable ops_cv_; vector<shared_ptr<ModelSlot>> catalog_; StringMap<shared_ptr<ModelSlot>> by_id_; unordered_map<int, string> card_owner_; unordered_map<string, int> pending_swaps_; uint64 lru_clock_ = 0; size_t ram_park_reserved_bytes_ = 0; atomic<int> max_queue_{64}; atomic<int> max_batch_override_{0}; atomic<size_t> parked_total_bytes_{0}; atomic<bool> drain_abort_{false}; int in_flight_ops_ = 0; bool draining_/closing_/closed_ = false; mutex watchdog_mu_; condition_variable watchdog_cv_; bool stop_watchdog_ = false; thread watchdog_thread_.

## src/serve/routes.h (345 строк)

`#pragma once`. Неймспейс seppia::serve. Таблица HTTP-маршрутов. Зависит от serve/protocol.h.

### Константы
- **k_admin_route_max_body_bytes = 65536**; **k_inference_route_max_body_bytes = 32 MiB**.

### enum class RouteId : uint8
- livez = 0, ready, readyz, health, openapi, web_ui_root, web_ui_index, hud, admin_ui, models_list_v1, models_list_legacy, model_card_v1, model_card_legacy, chat_completions, completions, responses, messages, messages_count_tokens, stats, stats_history, logs, metrics, admin_events, admin_requests, admin_request_cancel, admin_drain, admin_resume, admin_cache_flush, admin_cache_park, admin_models_load, admin_models_unload, admin_models_sleep, admin_models_wake, admin_lora_load, admin_lora_unload, admin_limits.
- **k_route_count = RouteId::admin_limits + 1** (36).

### enum class PathMatch : uint8
- {exact = 0, model_card_id, admin_request_cancel}.

### Маски
- **MethodMask = uint8**: k_method_get = 1<<0, k_method_head = 1<<1, k_method_post = 1<<2, k_method_patch = 1<<3, k_method_options = 1<<4.
- **ListenerMask = uint8**: k_public_mode_a = 1<<0, k_public_mode_b = 1<<1, k_admin_mode_b = 1<<2.
- **k_public_only = a | b**; **k_public_and_admin = a | b | admin_b**; **k_mode_a_and_admin = a | admin_b**.

### enum class AuthMode : uint8 — {none = 0, public_key, admin_key}.
### enum class ExecLane : uint8 — {fast = 0, fast_get_async_mut, async_chat, async_admin, async_sse}.

### struct RouteSpec
- {RouteId id = livez; string_view pattern; PathMatch match = exact; MethodMask methods = 0; ListenerMask listeners = 0; AuthMode auth = none; ExecLane lane = fast; ApiProtocol protocol = chat_completions; size_t max_body_bytes = 0; bool allow_during_drain = true; bool zdr_redacts_body = false; bool in_openapi = true}. static_assert(is_trivially_copyable_v<RouteSpec>).

### k_http_routes (array<RouteSpec, 36>)
- livez /livez GET public_only none fast; ready /ready; readyz /readyz; health /health; openapi /openapi.json; web_ui_root /; web_ui_index /index.html — все GET, public_only, none, fast, in_openapi = true.
- hud /hud GET mode_a_and_admin none fast. admin_ui /admin GET admin_mode_b none fast.
- models_list_v1 /v1/models GET public_and_admin public_key fast in_openapi = true; models_list_legacy /models GET public_and_admin public_key fast in_openapi = false.
- model_card_v1 /v1/models/{model_id} GET model_card_id public_only public_key fast; model_card_legacy /models/{model_id} — same, in_openapi = false.
- chat_completions /v1/chat/completions POST public_only public_key async_chat chat_completions 32MiB allow_during_drain = false zdr_redacts_body = true.
- completions /v1/completions POST — async_chat, legacy_completions. responses /v1/responses POST — async_chat, openai_responses. messages /v1/messages POST — async_chat, anthropic_messages. messages_count_tokens /v1/messages/count_tokens POST — async_chat, anthropic_messages.
- stats /v1/stats GET public_and_admin public_key fast. stats_history /v1/stats/history GET mode_a_and_admin public_key fast zdr_redacts_body = true. logs /v1/logs GET mode_a_and_admin public_key fast zdr_redacts_body = true. metrics /metrics GET mode_a_and_admin public_key fast.
- admin_events /admin/events GET admin_mode_b admin_key async_sse zdr_redacts_body = true. admin_requests /admin/requests GET admin_key fast 64KiB allow_during_drain = true zdr_redacts_body = false. admin_request_cancel /admin/requests/{request_id}/cancel POST admin_request_cancel admin_key fast 64KiB allow_during_drain = true.
- admin_drain /admin/drain POST admin_key async_admin 64KiB allow_during_drain = true zdr = true. admin_resume /admin/resume POST async_admin zdr = false. admin_cache_flush /admin/cache/flush, admin_cache_park /admin/cache/park, admin_models_load/unload/sleep/wake /admin/models/{load,unload,sleep,wake}, admin_lora_load /admin/lora/load, admin_lora_unload /admin/lora/unload — все POST admin_key async_admin 64KiB allow_during_drain = true zdr = true.
- admin_limits /admin/limits GET|PATCH admin_key fast_get_async_mut 64KiB allow_during_drain = true zdr = true.

### detail::validate_http_routes() constexpr
- По i: r.id != i → false. pattern пуст || front() != '/' → false. methods == 0 || listeners == 0 → false. true. static_assert(detail::validate_http_routes()).

### constexpr хелперы
- **ListenerMask listener_mask_for(has_admin_listener, is_admin_listener)** — !has_admin_listener → k_public_mode_a. is_admin_listener → k_admin_mode_b; иначе k_public_mode_b.
- **MethodMask method_mask_of(method)** — GET/HEAD/POST/PATCH/OPTIONS → бит; иначе 0.
- **optional<string_view> match_route_path(spec, path)** — exact: path == pattern → optional({}); иначе nullopt. model_card_id: brace = find('{'); prefix = substr(0, brace); !path.starts_with(prefix) → nullopt. id = path.substr(prefix.size()); id пуст || id ∈ {\"load\", \"unload\"} → nullopt; return id. admin_request_cancel: open/close = find('{')/find('}'); prefix/suffix; !starts_with(prefix) || !ends_with(suffix) → nullopt; path.size() ≤ prefix+suffix → nullopt; return substr(prefix.size(), size − prefix − suffix).
- **struct RouteMatch** — {const RouteSpec* route = null; string_view param}.
- **RouteMatch match_route(path, has_admin_listener, is_admin_listener)** — mask = listener_mask_for(...). По k_http_routes: (spec.listeners & mask) == 0 → continue. match_route_path → RouteMatch{&spec, *param}. Иначе {}.
- **RouteMatch match_route_any(path)** — то же без проверки listeners.
- **bool route_needs_key(route)** — route.auth != none.
- **bool route_allows_method(route, method, is_admin_listener)** — bit = method_mask_of(method); bit == 0 → false. bit == HEAD → !is_admin_listener && (methods & GET). bit == OPTIONS → !is_admin_listener. Иначе (methods & bit) != 0.
- **bool route_is_fast(route, method, is_admin_listener)** — !route_allows_method → false. lane fast → true; fast_get_async_mut → method == \"GET\"; async_* → false.
- **string_view allow_header_for(route, is_admin_listener, cors_enabled)** — admin: methods == GET|PATCH → \"GET, PATCH\"; methods == POST → \"POST\"; иначе \"GET\". Публичный: (methods & POST) → cors ? \"POST, OPTIONS\" : \"POST\"; иначе cors ? \"GET, HEAD, OPTIONS\" : \"GET, HEAD\".
- **ApiProtocol route_protocol_for_path(path)** — m = match_route_any(path); return m.route ? m.route->protocol : chat_completions.
- **const string& openapi_spec_json();** (объявление, реализация в openapi.cpp).

## src/serve/telemetry.h (58 строк)

`#pragma once`. Неймспейс seppia::serve::telemetry. NVML-телеметрия GPU/системы.

### Константы и структуры
- **inline constexpr int k_max_gpus = 16**.
- **struct VisibleDevice** — {bool is_uuid = false; unsigned int index = 0; string uuid}.
- **struct GpuMetrics** — {optional<int> util_pct; optional<int> mem_util_pct; optional<double> power_w; optional<double> power_limit_w; optional<int> temp_c; optional<uint64> vram_used_bytes; optional<uint64> vram_total_bytes; optional<uint64> ecc_corrected; optional<uint64> ecc_uncorrected; uint64 throttle_reasons_mask = 0; bool throttle_thermal/power/sw_thermal/hw_slowdown = false}.
- **struct SystemMetrics** — {string cpu_name; optional<double> cpu_pct; uint64 ram_used_bytes = 0; uint64 ram_total_bytes = 0; uint64 swap_used_bytes = 0; uint64 swap_total_bytes = 0}.
- **struct Snapshot** — {GpuMetrics gpu; SystemMetrics system}.

### Объявления
- void set_device_pci_bus_ids(span<const string>).
- optional<string> device_pci_bus_id(int).
- void decode_throttle_mask(uint64, GpuMetrics&) noexcept.
- vector<VisibleDevice> parse_visible_devices(string_view).
- GpuMetrics sample_gpu(int device_index = 0) noexcept.
- Snapshot sample(int device_index = 0).

## src/serve/telemetry.cpp (308 строк)

Реализация NVML-телеметрии. Неймспейс seppia::serve::telemetry. Зависит от core/{log,os,parse}.h, cuda/nvml.h.

### Анонимный неймспейс
- **optional<double> sample_cpu_pct()** — static mutex/prev CpuTicks/last_pct. cur = os::cpu_ticks(); !cur.valid → nullopt. lock_guard. !prev.valid → prev = cur; nullopt. cur.total > prev.total && cur.idle ≥ prev.idle → dt = total − total; di = idle − idle; busy = dt > di ? dt − di : 0; last_pct = clamp(100·busy/dt, 0, 100); prev = cur. return last_pct.
- **struct TelemetryDevices** — {array<NvmlDevice, 16> devices; int device_count = 0; mutable array<atomic<bool>, 16> ecc_unsupported, throttle_unsupported; bool has_source = false}.
- **struct PciBusMap** — {mutex mu; array<string, 16> ids; array<NvmlDevice, 16> handles; array<bool, 16> resolved; int count = 0}. **PciBusMap& pci_bus_map()** — static.
- **warn_nvml_unavailable()** — call_once: log::warn(\"telemetry: NVML unavailable; GPU telemetry metrics disabled\") в try/catch.
- **const TelemetryDevices& telemetry_devices()** — static unique_ptr, лямбда-инициализация: nvml = cuda::nvml_client(). !nvml.is_ready() || !has_device_by_index() → warn_nvml_unavailable(). visible = os::cuda_visible_devices(); parsed = parse_visible_devices(visible). !parsed.empty() → по dev: device_count ≥ 16 || !is_ready → break; is_uuid && has_device_by_uuid → device_by_uuid(uuid) == success && handle != null; иначе !is_uuid → device_by_index(index). ok → devices[device_count++] = handle. Иначе visible пуст: has_device_count() && device_count(&count) == success → capped = min(count, 16); по i: device_by_index(i) → devices[device_count++] = handle. Иначе is_ready → device_by_index(0) → devices[0], device_count = 1. has_source = device_count > 0 || has_device_by_pci().
- **SystemMetrics sample_system()** — static cpu = os::cpu_name(). out.cpu_name = cpu; out.cpu_pct = sample_cpu_pct(); ram_total_bytes = os::ram_total_bytes(); avail = os::ram_available_bytes(); ram_used_bytes = total > avail ? total − avail : 0. swap = os::swap_info(); swap_total/used_bytes.
- **NvmlDevice resolve_nvml_device(nvml, devs, device_index)** — index < 0 || ≥ 16 || !is_ready → null. has_device_by_pci() → map = pci_bus_map(); lock_guard(map.mu): device_index < map.count && !map.ids[idx].empty() → !map.resolved[idx] → handle = null; rc = device_by_pci(ids[idx]); !is_ready → null; map.handles[idx] = rc == success ? handle : null; map.resolved[idx] = true. handles[idx] != null → return. Иначе device_index < devs.device_count → devs.devices[idx]; иначе null.

### Публичные функции
- **void set_device_pci_bus_ids(pci_bus_ids)** — lock_guard(map.mu). n = min(size, 16). map.count = n. По i < 16: ids[i] = i < n ? trim_ascii(pci_bus_ids[i]) : \"\"; handles[i] = null; resolved[i] = false.
- **optional<string> device_pci_bus_id(device_index)** (test-hook) — index < 0 || ≥ 16 → nullopt. lock_guard. index ≥ map.count || ids[idx].empty() → nullopt. return ids[idx].
- **void decode_throttle_mask(mask, out)** — out.throttle_reasons_mask = mask. throttle_power = mask & 0x04; throttle_hw_slowdown = mask & 0x08; throttle_sw_thermal = mask & 0x20; throttle_thermal = mask & 0x40.
- **vector<VisibleDevice> parse_visible_devices(env_value)** — trimmed = trim_ascii; пусто → {}. pos = 0; цикл while pos ≤ size && out.size() < 16: comma = find(',', pos); tok = trim_ascii(substr(pos, comma − pos | всё)). !tok.empty(): starts_with(\"GPU-\") || starts_with(\"MIG-\") → {true, 0, tok}. Иначе from_chars(tok, parsed_idx); ec == {} && ptr == end && parsed_idx ≥ 0 → {false, parsed_idx, {}}. comma == npos → break; pos = comma + 1. return out.
- **GpuMetrics sample_gpu(device_index)** — index < 0 || ≥ 16 → {}. nvml = nvml_client(); devs = telemetry_devices(); !is_ready || !has_source → {}. dev = resolve_nvml_device(...); !dev || !is_ready → {}. has_utilization_rates() → utilization_rates(dev, &u) == success → util_pct = min(u.gpu, 100); mem_util_pct = min(u.memory, 100). Иначе !is_ready → {}. has_power_usage() → power_usage → power_w = mw / 1000.0. has_power_limit() → power_limit → power_limit_w. has_temperature() → temperature(k_nvml_temperature_gpu) → temp_c. has_memory_info() → memory_info → vram_used_bytes/vram_total_bytes. has_total_ecc_errors() && !ecc_unsupported[idx] → total_ecc_errors(corrected, volatile) + (uncorrected, volatile); оба not_supported → ecc_unsupported[idx] = true; иначе success → ecc_corrected/ecc_uncorrected. has_clocks_throttle_reasons() && !throttle_unsupported[idx] → clocks_throttle_reasons(&mask); success → decode_throttle_mask; not_supported → throttle_unsupported[idx] = true. return out.
- **Snapshot sample(device_index)** — {sample_gpu(device_index), sample_system()}.

## src/serve/trace.h (26 строк)

`#pragma once`. Неймспейс seppia::serve. W3C Trace Context.

### struct Trace
- {array<uint8, 16> trace_id{}; array<uint8, 8> span_id{}; array<uint8, 8> parent_span_id{}; uint8 trace_flags = 0x01; bool from_header = false}. static_assert(is_trivially_copyable_v<Trace>).
- Trace parse_traceparent(string_view header); string format_traceparent(const Trace&); string trace_id_hex(const Trace&); string span_id_hex(const Trace&).

## src/serve/trace.cpp (101 строка)

Реализация traceparent. Неймспейс seppia::serve. Зависит от core/{os,parse}.h.

### Анонимный неймспейс
- **int hex_nibble(c)** — '0'–'9' → c − '0'; 'a'–'f' → 10 + c − 'a'; иначе −1.
- **bool parse_hex_bytes(sv, out)** — sv.size() != out.size()·2 → false. По i: hi = hex_nibble(sv[2i]); lo = hex_nibble(sv[2i+1]); hi < 0 || lo < 0 → false; out[i] = (hi << 4) | lo. true.
- **bool all_zero(bytes)** — all_of b == 0.
- **void fill_nonzero_random(out)** — do os::random_bytes до тех пор, пока все байты не нулевые.
- **string to_hex(bytes)** — k_hex = \"0123456789abcdef\"; reserve(size·2); по b: push k_hex[(b >> 4) & 0x0F], k_hex[b & 0x0F].

### Trace parse_traceparent(header)
- trimmed = trim_ascii(header). ok = false. trimmed.size() ≥ 55 && [2] == '-' && [35] == '-' && [52] == '-' → len_ok = size == 55 || (size > 55 && [55] == '-'). len_ok && parse_hex_bytes([0, 2), &version) && version != 0xFF && (version != 0x00 || size == 55) && parse_hex_bytes([3, 35), trace_id) && parse_hex_bytes([36, 52), parent_span_id) && parse_hex_bytes([53, 55), &flags) && !all_zero(trace_id) && !all_zero(parent_span_id) → trace_flags = flags; from_header = true; ok = true.
- !ok → trace = {}; fill_nonzero_random(trace_id); trace_flags = 0x01; from_header = false. fill_nonzero_random(span_id). return trace.

### trace_id_hex / span_id_hex → to_hex(trace.trace_id / trace.span_id).

### string format_traceparent(trace)
- flags_arr = {trace.trace_flags}. out.reserve(55). out += \"00-\"; += to_hex(trace_id); += '-'; += to_hex(span_id); += '-'; += to_hex(flags_arr). return out.

## src/text/channels.cpp (1327 строк)

Реализация Channels (маршрутизация потока токенов по каналам thinking/content/tool) и ThinkState (защита размышлений: бюджет, цикл-детект, принудительное закрытие). Неймспейс seppia::text. Зависит от core/check.h, text/{limits,unicode}.h, utf8proc.

### Анонимный неймспейс
- **bool is_header_ident_byte(ch)** — [A-Za-z0-9] || '_' || '.' || ':' || '/' || '-'.
- **bool is_unicode_word_codepoint(cp)** — cp == '_' → true; категория utf8proc ∈ {LU, LL, LT, LM, LO, ND, NL, NO}.
- **int32 decode_utf8_at(input, pos, out_len)** — pos ≥ size → out_len = 0, return 0. utf8proc_iterate; n ≤ 0 || cp < 0 → out_len = 1, return 0xFFFD. Иначе out_len = n, return cp.
- **bool is_ascii_whitespace(ch)** — ' ' || '\\t' || '\\r' || '\\n'.
- **size count_leading_ticks(sv)** — счётчик '`' в начале.
- **uint64 hash_ngram(tokens, count)** — FNV-1a: h = 0xcbf29ce484222325; по i: h ^= uint32(tokens[i]) + 0x9e3779b97f4a7c15; h *= 0x100000001b3.
- **enum class InvokeHeaderMatch : uint8** — {incomplete, matched, rejected}.
- **InvokeHeaderMatch match_invoke_header(after_open, tag_spec)** — after_open.size() < invoke_open.size() → invoke_open.starts_with(after_open) ? incomplete : rejected. !after_open.starts_with(invoke_open) → rejected. name_tail = after_open.substr(invoke_open.size()); close_pos = name_tail.find(invoke_name_close); scan_span = close_pos == npos ? name_tail : name_tail.substr(0, close_pos). По ch ∈ scan_span: '\\r'/'\\n'/'<' → rejected. close_pos == npos → incomplete. py_strip(scan_span).empty() ? rejected : matched.
- **string_view strip_leading_spaces(s)** — remove_prefix пока front == ' '.

### BacktickState::advance(text)
По ch: '`' → prev_backslash && pending_run == 0 && inline_ticks == 0 && !in_fence → prev_backslash = false; at_line_start = false. Иначе prev_backslash = false; pending_run < 3 → ++pending_run. continue. pending_run > 0 → pending_run ≥ 3 && at_line_start → in_fence = !in_fence; inline_ticks = 0. Иначе !in_fence && (pending_run ∈ {1, 2}) → inline_ticks == 0 → inline_ticks = pending_run; иначе inline_ticks == pending_run → inline_ticks = 0. pending_run = 0; at_line_start = false. '\\\\' → prev_backslash = !prev_backslash; at_line_start = false. Иначе prev_backslash = false; '\\n' → inline_ticks = 0; at_line_start = true. Иначе ch ∉ { ' ', '\\t', '\\r' } → at_line_start = false.

### Хелперы получателя
- **extract_recipient(header, recipient_prefix)** — s = strip_leading_spaces(header). s.starts_with(\"assistant\") && (size == 9 || s[9] == ' ' || (!prefix.empty() && s.substr(9).starts_with(prefix))) → remove_prefix(9). s = strip(s). bare = strip(recipient_prefix); !bare.empty() && s.starts_with(bare) → remove_prefix(bare.size()). return s.
- **is_thinking_recipient(header, recipient_prefix, thinking_channel)** — thinking_channel пуст → false. bare_pfx = strip(prefix); пуст → false. pos = header.rfind(bare_pfx); npos → false. target = header.substr(pos + bare_pfx.size()); до первого \" \\t\\r\\n\". return target == thinking_channel.
- **ChannelKind classify_recipient(recipient, dialect, parse_tool_calls)** — recipient == text_channel || tool_text_channel → content. == thinking_channel → thinking. Иначе parse_tool_calls ? tool : content.

### ThinkState
- **ctor(ThinkConfig)** — cfg_; phase_ = start_in_thinking ? thinking : waiting. SEPPIA_CHECK(!budget_force_seq.empty() && !loop_force_seq.empty(), \"thinking_guard: invalid force sequence\"). mode == tag → SEPPIA_CHECK(budget_force_seq.back() == close_token && loop_force_seq.back() == close_token, \"thinking_guard: invalid tag force sequence\").
- **may_activate_within(margin)** — budget_tokens ≤ 0 → false. phase == thinking → (budget − think_tokens) ≤ margin. Иначе phase == waiting && budget ≤ margin.
- **remaining_before_forced_close()** — budget ≤ 0 → −1. phase == thinking → max(0, budget − think_tokens). Иначе (tag && waiting) ? budget + 1 : −1.
- **active_force_seq()** — use_nl_close_ → nl_close_seq. is_loop_cut_ ? loop_force_seq : budget_force_seq.
- **pending_forced_tokens()** — phase != forcing_close → {}. force_pos_ < seq.size() → span(seq.data() + force_pos_, size − force_pos_); иначе {}.
- **next_forced_token()** — active_force_seq()[force_pos_].
- **can_accept(token)** — forcing_close → token == active_force_seq()[force_pos_]. post_close_ban → token != open_token. Иначе true.
- **record_and_detect_loop(token)** — think_tokens_buf_.push_back(token). n = loop_ngram_tokens; total = size. total < n → ngram_hashes_.push_back(0); false. cur_start = total − n; cur_hash = hash_ngram(buf + cur_start, n); ngram_hashes_.push_back(cur_hash). min_start = max(0, cur_start − k_thinking_loop_window_tokens). По p ∈ [min_start, cur_start): ngram_hashes_[p + n − 1] != cur_hash → continue. equal(buf + cur_start, total; buf + p) → (cur_start − p ≤ n || ++prior_matches ≥ 2) → true. Иначе false.
- **advance(token, tokenizer, inner_mark)** — history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_, use_nl_close_, header_buf_.size(), false, {}, think_tokens_buf_.size()}). cur_step = history_.back().
  - forcing_close → ++force_pos_ ≥ active_force_seq().size() → phase_ = (tag && open_token ≥ 0 && vocab_size > 0) ? post_close_ban : done. return.
  - post_close_ban/done → return.
  - waiting: tag-режим → token == open_token → phase_ = thinking; think_tokens_ = 0. return. recipient-режим: reset_header лямбда (header_buf_ не пуст → has_prev_header_snapshot = true; prev_header_snapshot = move(header_buf_); clear). token == message_sep_token → is_thinking_recipient(header_buf_, recipient_prefix, thinking_channel) → phase_ = thinking; think_tokens_ = 0; reset_header. Иначе (open_token ≥ 0 && token == open_token) || token == close_token → reset_header. Иначе !tokenizer.is_special(token) → tok_bytes = token_bytes_view(token); header_buf_.size() + tok_bytes.size() > k_max_recipient_header_bytes → snapshot; header_buf_.append; size > limit → erase(0, size − limit). return.
  - Иначе (thinking/forcing и т.п.): token == close_token → phase_ = done; return. ++think_tokens_. hit_budget = budget > 0 && think_tokens_ ≥ budget. hit_loop = loop_ngram_tokens > 0 && record_and_detect_loop(token). hit_loop → is_loop_cut_ = true. !hit_budget && !hit_loop → return.
  - phase_ = forcing_close. base_seq = is_loop_cut_ ? loop_force_seq : budget_force_seq. short_pos = is_loop_cut_ ? loop_short_pos : budget_short_pos. remaining_tokens = max_new_tokens − history_.size(). fits_note = max_new_tokens ≤ 0 || remaining ≥ base_seq.size(). base_pos = fits_note ? 0 : short_pos. use_nl_close_ = tag && (base_seq.size() − base_pos) == 1 && (max_new_tokens ≤ 0 || remaining ≥ 2) && nl_token ≥ 0 && token_bytes_view(token).ends_with('`'). force_pos_ = use_nl_close_ ? 0 : base_pos.
- **rollback_to(mark)** — cur = history_.size(). SEPPIA_CHECK(mark ∈ [0, cur]). loop_ngram_tokens > 0 → SEPPIA_CHECK(ngram_hashes_.size() == think_tokens_buf_.size()). mark == cur → −1. recipient-режим → первый i ∈ [mark, cur) с has_prev_header_snapshot → header_buf_ = move(prev_header_snapshot); break. s = history_[mark]. phase_/think_tokens_/force_pos_/is_loop_cut_/use_nl_close_ из s. prev_inner_mark = s.inner_mark. recipient → SEPPIA_CHECK(s.prev_header_len ≤ header_buf_.size()); header_buf_.resize(s.prev_header_len). s.prev_think_buf_len ≤ think_tokens_buf_.size() → resize обоих буферов. history_.resize(mark). return prev_inner_mark.

### Channels
- **Channels(fmt, parse_think_tags)** — fmt_ = &fmt; framing_ = fmt.framing(); inline_think_enabled_ = parse_think_tags; inline_think_open_/close_ = fmt.think_open_tag()/think_close_tag(); channel_ = framing == inline_tags ? content : none; prefix_full_ = dialect.recipient_prefix; prefix_bare_ = lstrip_ascii_spaces(recipient_prefix); message_sep_ = dialect.message_sep; modifier_prefix_ = dialect.header_modifier_prefix; allow_bare_switch_ = dialect.allow_bare_recipient_switch.
- **bool drain_utf8(sink)** — tail = sink.detok_flush(); !tail.empty() → feed(tail, sink); sink.drain_pending_text(). return !sink.is_stopped().
- **finish_body(sink)** — flush_inline_think(sink); reset_inline_think(); !sink.is_stopped() → sink.on_body_end().
- **open_channel_token(kind, fallback_name, sink)** — begin_tool лямбда(tf): !sink.parse_tool_calls() → channel_ = content; return. channel_ = tool; sink.on_tool_begin(tf, fallback_name). По kind: thinking → channel_ = thinking; think_bt_.reset(). content → channel_ = content. tool_json → begin_tool(structured_channel). tool_tag → begin_tool(inline_xml). tool_token → begin_tool(control_token_json).
- **emit_decoded_token(token, count_reasoning, sink)** — count_reasoning → sink.adjust_reasoning_tokens(1). decoded = sink.detok_push(token); !decoded.empty() → feed(decoded, sink).
- **reset_inline_think()** — inline_think_active_ = false; inline_think_bt_.reset(); inline_think_buf_.clear().
- **emit_content(chunk, sink)** — пусто → return. !inline_think_enabled_ → sink.on_content(chunk); return. inline_think_buf_.append(chunk). emit_part лямбда: inline_think_active_ → inline_think_bt_.advance(part); sink.on_reasoning(part); иначе sink.on_content(part). Цикл while pos < size && !stopped: rem = остаток; target = active ? close : open; hit = rem.find(target). npos → safe = size − partial_tag_suffix(rem, target); safe > 0 → emit_part(substr(0, safe)); pos += safe; break. hit > 0 → emit_part(substr(0, hit)); pos += hit. stopped → break. !active → sink.on_enter_inline_think(); inline_think_active_ = true; inline_think_bt_.reset(); pos += target.size(); continue. Иначе (active): open_ticks = inline_think_bt_.open_inline_ticks_at_end(); open_ticks > 0 → after = buf[pos + target.size() ..]; lead = count_leading_ticks(after); lead ≤ open_ticks && lead == after.size() → break. lead == open_ticks → lit = buf[pos .. pos + target.size() + open_ticks]; emit_part(lit); pos += lit.size(); continue. inline_think_active_ = false; inline_think_bt_.reset(); sink.on_post_think_close(); pos += target.size(). inline_think_buf_.erase(0, pos).
- **flush_inline_think(sink)** — inline_think_buf_ пуст → return. leftover = move(buf); clear. !inline_think_active_ → sink.on_content(leftover); return. open_ticks = open_inline_ticks_at_end(); open_ticks > 0 && leftover.starts_with(close) → after = leftover.substr(close.size()); lead = count_leading_ticks(after); lead != open_ticks || lead != after.size() → inline_think_active_ = false; reset; sink.on_post_think_close(); !after.empty() → sink.on_content(after); return. inline_think_bt_.advance(leftover); sink.on_reasoning(leftover).
- **pending_bytes()** — total = inline_think_buf_.size(). inline_tags → + tool_tag_buf_.size(); probe_ → + probe_->held.size() + seen_ticks. recipient_header → + candidate_buf_.size() + inter_turn_whitespace_.size(). return total.
- **on_tool_closed()** — structured_header: header_state_ == body && channel_ == tool → channel_ = content. inline_tags → channel_ = content; think_bt_.reset(); content_bt_.reset(); tool_tag_buf_.clear(); probe_.reset(). Иначе → recip_state_ = after_tool; is_after_word_char_ = false; clear_candidate(); inter_turn_whitespace_.clear(); think_bt_.reset().
- **bool probe_token(token, sink)** — framing != inline_tags || !probe_ → false. probe_->origin == think_close → probe_think_close(token, sink). fmt = *fmt_; tag_spec = fmt.dialect.tag_tools. !tag_spec.active() || tokenizer.is_special(token) || stop_ids.contains(token) || content_kind.contains(token) → closes_tool_body = !tag_spec.active() || stop_ids.contains(token) || (turn_close_id ≥ 0 && token == turn_close_id). origin == tool_close && closes_tool_body → probe_.reset(); close_tag_body(sink); return sink.is_stopped(). release_probe(sink); return sink.is_stopped(). origin == thinking → sink.adjust_reasoning_tokens(1). ++probe_->probed_tokens. probe_->held += sink.detok_push(token). after = lstrip_unicode(held.substr(trigger_tag_bytes)). hit_cap = probed_tokens ≥ k_max_tag_probe_tokens || held.size() > k_max_tag_probe_bytes. origin == tool_close → (!after.empty() || hit_cap) → release_probe; return true. origin == thinking → after.size() < invoke_open.size() → (!invoke_open.starts_with(after) || hit_cap) → release_probe; иначе after.starts_with(invoke_open) → commit_probe_as_tool; иначе release_probe. return true. Иначе (tool_open): match = match_invoke_header(after, tag_spec); matched → commit_probe_as_tool; rejected || hit_cap → release_probe. return true.
- **flush_probe(sink)** — !probe_ → return. origin == think_close → probe = move(*probe_); probe_.reset(); commit_think_close(probe, seen_ticks == expected_ticks, 0, sink). origin == tool_close → probe_.reset(); close_tag_body(sink, false). Иначе release_probe(sink).
- **feed_token(token, sink)** — structured_header → feed_header_token. inline_tags → feed_tag_token. recipient_header → feed_recip_token.
- **feed(chunk, sink)** — пусто → return. structured_header → header_state_ != body → return. channel_ == thinking → sink.on_reasoning(chunk); content → emit_content; tool → sink.on_tool_chunk. inline_tags → thinking → think_bt_.advance(chunk); sink.on_reasoning(chunk). content → route_tag_content. tool → sink.on_tool_chunk. recipient_header → recip_state_ == body_tool → sink.on_tool_chunk(chunk); иначе scan_recip_bytes(chunk, sink).
- **flush(sink, is_truncated)** — structured_header → close_header_body(sink, is_truncated). inline_tags → probe_ → flush_probe; close_tag_body(sink, is_truncated). Иначе close_recip_turn(sink, is_truncated).
- **close_header_body(sink, is_truncated)** — header_state_ != body → header_state_ == header → header_state_ = outside; header_ids_.clear(); return. !drain_utf8 → return. channel_ == tool → sink.on_tool_end(is_truncated). finish_body(sink). header_state_ = outside; channel_ = none.
- **feed_header_token(token, sink)** — fmt.content_kind.find(token) != end → header_state_ == body → close_header_body; stopped → return. header_state_ == header → header_ = tokenizer.decode_lossy(header_ids_). Иначе header_.clear(). header_ids_.clear(); header_state_ = body; open_channel_token(it->second, py_strip(header_), sink). return. tokenizer.is_special(token) → turn_open_id ≥ 0 && token == turn_open_id → close_header_body; header_state_ = header; header_ids_.clear(). turn_close_id ≥ 0 && token == turn_close_id → close_header_body; header_state_ = outside. return. header_state_ == header → header_ids_.size() < k_max_header_tokens → push_back(token). header_state_ == body → emit_decoded_token(token, channel_ == thinking || inline_think_active_, sink).
- **commit_think_close(probe, is_hit, extra_tokens, sink)** — is_hit → sink.adjust_reasoning_tokens(1 + probe.probed_tokens + extra_tokens). committed = move(probe.held); committed.append(seen_ticks, '`'); feed(committed, sink); sink.drain_pending_text(). Иначе close_tag_body(sink); stopped → return. channel_ = content; sink.on_post_think_close(). probe.seen_ticks > 0 → ticks(seen_ticks, '`'); feed(ticks, sink); drain_pending_text.
- **bool probe_think_close(token, sink)** — fmt; is_ctrl = is_special || stop_ids.contains || content_kind.contains. raw = is_ctrl ? \"\" : token_bytes_view(token). lead_ticks = count_leading_ticks(raw). !is_ctrl && lead_ticks > 0 → total_ticks = seen_ticks + lead_ticks. total > expected_ticks → probe = move(*probe_); probe_.reset(); commit_think_close(probe, false, 0, sink); return stopped. total == expected && lead_ticks < raw.size() → probe = move; reset; commit_think_close(probe, true, 1, sink); stopped → return true. emit_decoded_token(token, false, sink); drain_pending_text; return true. seen_ticks = total_ticks (uint8); ++probed_tokens; return true. Иначе probe = move(*probe_); probe_.reset(); commit_think_close(probe, seen_ticks == expected_ticks, 0, sink); return stopped.
- **release_probe(sink)** — !probe_ → return. held = move(probe_->held); probe_.reset(). !held.empty() → feed(held, sink); drain_pending_text.
- **commit_probe_as_tool(sink)** — body = probe_->held.substr(trigger_tag_bytes). rollback_tokens = origin == thinking ? probed_tokens + 1 : 0. probe_.reset(). rollback > 0 → adjust_reasoning_tokens(−rollback). close_tag_body(sink, false, false); stopped → return. channel_ = tool; sink.on_tool_begin(inline_xml); !body.empty() → sink.on_tool_chunk(body).
- **close_tag_body(sink, is_truncated = false, flush_utf8 = true)** — flush_utf8 && !drain_utf8 → return. channel_ == content && !tool_tag_buf_.empty() → held = move(tool_tag_buf_); clear; content_bt_.advance(held); emit_content(held, sink); stopped → return. Иначе channel_ == tool → sink.on_tool_end(is_truncated). finish_body(sink). channel_ = content; think_bt_.reset(); content_bt_.reset().
- **route_tag_content(chunk, sink)** — fmt; tool_framing = fmt.effective_tool_framing(). !sink.parse_tool_calls() || tool_framing == control_token_json || dialect.tool_open.empty() → content_bt_.advance(chunk); emit_content(chunk, sink); return. tool_open = fmt.tool_open_tag(). tool_tag_buf_.append(chunk). Цикл while !tool_tag_buf_.empty() && !stopped: hit = find(tool_open). npos → safe = size − partial_tag_suffix(buf, tool_open); safe == 0 → return. head = substr(0, safe); erase(0, safe); content_bt_.advance(head); emit_content(head, sink); return. hit > 0 → head = substr(0, hit); content_bt_.advance(head); emit_content(head, sink); stopped → tool_tag_buf_.clear(); return. content_bt_.in_code_span_before_non_tick() → content_bt_.advance(tool_open); emit_content(tool_open, sink); tool_tag_buf_.erase(0, hit + tool_open.size()); continue. rest = substr(hit + tool_open.size()); tool_tag_buf_.clear(); finish_body(sink); stopped → return. channel_ = tool; content_bt_.reset(); sink.on_tool_begin(tool_framing); !rest.empty() → sink.on_tool_chunk(rest); return.

### channels.cpp (продолжение) — feed_tag_token и recipient-фрейминг
- **feed_tag_token(token, sink)** — fmt; in_think_now = channel_ == thinking || inline_think_active_. content_kind.find(token) != end → is_tool_marker = (tool_open_id ≥ 0 && token == tool_open_id) || (tool_close_id ≥ 0 && token == tool_close_id) || it->second ∈ {tool_json, tool_tag, tool_token}. is_tool_marker && !parse_tool_calls → emit_decoded_token(token, in_think_now, sink); return. is_tool_marker && channel_ == content → !drain_utf8 → return. !tool_tag_buf_.empty() → held = move(tool_tag_buf_); clear; content_bt_.advance(held); emit_content(held, sink); stopped → return. content_bt_.in_code_span_before_non_tick() → decoded = detok_push(token); !decoded.empty() → advance + emit_content; return. is_inline_xml = effective_tool_framing() == inline_xml. has_tag_tools = is_inline_xml && tag_tools.active(). probe_from_thinking = channel_ == thinking && token == tool_open_id && parse_tool_calls && sink.has_tools() && has_tag_tools && !think_bt_.in_code_span_before_non_tick(). probe_from_tool_open = channel_ == tool && token == tool_open_id && has_tag_tools. probe_from_tool_close = channel_ == tool && token == tool_close_id && has_tag_tools && sink.is_in_xml_param_value(). Любой из трёх → !drain_utf8 → return. probe_from_thinking → adjust_reasoning_tokens(1). decoded = detok_push(token). decoded.size() ≤ k_max_tag_probe_bytes → origin = thinking/tool_open/tool_close; tag_bytes = decoded.size(); probe_.emplace(TagProbe{origin, decoded, tag_bytes, 0, 0, 0}); return. probe_from_tool_close → close_tag_body(sink); иначе !decoded.empty() → feed(decoded, sink); return. channel_ == thinking && think_close_id ≥ 0 && token == think_close_id → !drain_utf8 → return. open_ticks = think_bt_.open_inline_ticks_at_end(). open_ticks > 0 → decoded = detok_push(token) + detok_flush(); decoded.size() ≤ k_max_tag_probe_bytes → probe_.emplace(TagProbe{think_close, decoded, tag_bytes, 0, open_ticks, 0}); return. stay_literal = (channel_ == thinking && token != think_close_id) || (channel_ == tool && is_inline_xml && token != tool_close_id && token != tool_open_id). stay_literal → emit_decoded_token(token, channel_ == thinking, sink); return. channel_ == content && (token == tool_close_id || (think_close_id ≥ 0 && token == think_close_id && !inline_think_active_)) → return. close_tag_body(sink); stopped → return. open_channel_token(it->second, {}, sink). think_close_id ≥ 0 && token == think_close_id → sink.on_post_think_close(). Иначе: is_tool_sep = (tool_args_id ≥ 0 && token == tool_args_id) || (tool_call_id_id ≥ 0 && token == tool_call_id_id). is_tool_sep && (!parse_tool_calls || (channel_ == content && content_bt_.in_code_span_before_non_tick())) → emit_decoded_token; return. tokenizer.is_special(token) → turn_close_id ≥ 0 && token == turn_close_id → close_tag_body(sink); return. Иначе emit_decoded_token(token, in_think_now, sink).

### Recipient-фрейминг (recipient_header)
- **clear_candidate()** — recip_phase_ = idle; is_matching_full_prefix_ = false; candidate_reasoning_tokens_ = 0; match_offset_bytes_ = recipient_offset_bytes_ = recipient_bytes_ = modifier_bytes_ = 0; candidate_buf_.clear().
- **enter_recip_content(sink)** — recip_state_ == after_tool → !inter_turn_whitespace_.empty() → ws = move; emit_recip_literal(ws, sink); recip_state_ = body_content. recip_state_ == turn_start → recip_state_ = body_content.
- **emit_recip_literal(chunk, sink)** — пусто → return. По codepoint: is_after_word_char_ = is_unicode_word_codepoint(decode_utf8_at(chunk, pos, len)). think_bt_.advance(chunk). recip_state_ == body_reasoning → token_emitted_reasoning_ = true; sink.on_reasoning(chunk). Иначе emit_content(chunk, sink).
- **commit_recip_header(sink)** — recipient = candidate_buf_.substr(recipient_offset_bytes_, recipient_bytes_). rollback_tokens = recip_state_ == body_reasoning ? candidate_reasoning_tokens_ : 0. clear_candidate(). token_committed_header_ = true. rollback > 0 → adjust_reasoning_tokens(−rollback). inter_turn_whitespace_.clear(). recip_state_ ∈ {body_reasoning, body_content} → finish_body(sink); stopped → return. is_after_word_char_ = false; think_bt_.reset(). next = classify_recipient(recipient, fmt_->dialect, sink.parse_tool_calls()). content → recip_state_ = body_content. thinking → recip_state_ = body_reasoning. Иначе → recip_state_ = body_tool; sink.on_tool_begin(effective_tool_framing(), recipient).
- **bool try_start_candidate(piece, sink)** — recip_state_ == after_tool && piece.size() == 1 && is_ascii_whitespace(piece[0]) → inter_turn_whitespace_.size() < k_max_recipient_header_bytes → push_back; is_after_word_char_ = false; return true. Иначе enter_recip_content(sink); stopped → return true. can_full = !prefix_full_.empty() && prefix_full_.starts_with(piece). can_bare = !prefix_bare_.empty() && prefix_bare_.starts_with(piece) && (recip_state_ ∈ {turn_start, after_tool} || (allow_bare_switch_ && !is_after_word_char_)). !can_full && !can_bare → false. recip_phase_ = prefix; is_matching_full_prefix_ = can_full; candidate_buf_.assign(piece); match_offset_bytes_ = piece.size(). target = can_full ? prefix_full_ : prefix_bare_. match_offset_bytes_ == target.size() → recip_phase_ = recipient; recipient_offset_bytes_ = candidate_buf_.size(); recipient_bytes_ = 0. return true.
- **CandidateStep advance_candidate(piece)** — candidate_buf_.size() + piece.size() > k_max_recipient_header_bytes → rejected. enter_prefix(full, off) лямбда: is_matching_full_prefix_ = full; match_offset_bytes_ = off; target = full ? prefix_full_ : prefix_bare_; off == target.size() → recip_phase_ = recipient; recipient_offset_bytes_ = candidate_buf_.size(); recipient_bytes_ = 0; иначе recip_phase_ = prefix. return accepted. advance_literal(target, next_phase, commit_at_end) лямбда: match_offset_bytes_ + piece.size() > target.size() || target.compare(off, piece.size(), piece) != 0 → rejected. candidate_buf_.append(piece); match_offset_bytes_ += piece.size(). == target.size() → commit_at_end → committed; иначе recip_phase_ = next_phase; recipient → recipient_offset_bytes_ = size, recipient_bytes_ = 0; modifier_value → modifier_bytes_ = 0. return accepted. start_sep() лямбда: candidate_buf_.append(piece); match_offset_bytes_ = piece.size(); == message_sep_.size() → committed; иначе recip_phase_ = message_sep; accepted.
  - recip_phase_ == role: piece.size() == 1 && is_header_ident_byte → append; accepted. !prefix_full_.empty() && prefix_full_.starts_with(piece) → append; enter_prefix(true, piece.size()). !prefix_bare_.empty() && candidate_buf_.size() + piece.size() ≤ prefix_bare_.size() && prefix_bare_.compare(0, candidate_buf_.size(), candidate_buf_) == 0 && prefix_bare_.compare(candidate_buf_.size(), piece.size(), piece) == 0 → append; enter_prefix(false, candidate_buf_.size()). Иначе rejected.
  - recip_phase_ == prefix → advance_literal(is_matching_full_prefix_ ? prefix_full_ : prefix_bare_, recipient, false).
  - recip_phase_ == recipient: piece.size() == 1 && ident → append; ++recipient_bytes_; accepted. recipient_bytes_ > 0 && !modifier_prefix_.empty() && modifier_prefix_.starts_with(piece) → append; match_offset_bytes_ = piece.size(); recip_phase_ = match_offset_bytes_ == modifier_prefix_.size() ? modifier_value : modifier_key; modifier_bytes_ = 0; accepted. recipient_bytes_ > 0 && !message_sep_.empty() && message_sep_.starts_with(piece) → start_sep(). Иначе rejected.
  - recip_phase_ == modifier_key → advance_literal(modifier_prefix_, modifier_value, false).
  - recip_phase_ == modifier_value: piece.size() == 1 && ident → append; ++modifier_bytes_; accepted. modifier_bytes_ > 0 && !message_sep_.empty() && message_sep_.starts_with(piece) → start_sep(). Иначе rejected.
  - Иначе (message_sep) → advance_literal(message_sep_, idle, true).
- **emit_candidate_head_and_queue_replay(replay_buf, replay_pos, failed_piece, sink)** — failed = move(candidate_buf_); clear_candidate(); enter_recip_content(sink); stopped → return. failed.empty() → !failed_piece.empty() → emit_recip_literal(failed_piece, sink); return. first_len = decode_utf8_at(failed, 0). emit_recip_literal(failed.substr(0, first_len), sink); stopped → return. next_replay.reserve((failed.size() − first_len) + failed_piece.size() + existing_rem). append failed[first_len..], failed_piece, replay_buf[replay_pos..]. replay_buf = move(next_replay); replay_pos = 0.
- **scan_recip_bytes(input, sink)** — replay_buf; replay_pos = input_pos = 0. Цикл while (replay_pos < replay_buf.size() || input_pos < input.size()) && !stopped:
  - recip_state_ == body_tool → replay остаток → on_tool_chunk; input остаток → on_tool_chunk; return.
  - piece_buf[4]; cp_len: из replay_buf (decode_utf8_at; replay_pos == size → replay_buf.clear(); replay_pos = 0) иначе из input. piece = string_view(piece_buf, cp_len).
  - recip_phase_ == idle → in_code_span = (recip_state_ ∈ {body_content, body_reasoning}) && think_bt_.in_code_span_before_non_tick(). !in_code_span && try_start_candidate(piece, sink) → continue. enter_recip_content(sink); stopped → return. emit_recip_literal(piece, sink); continue.
  - step = advance_candidate(piece). committed → commit_recip_header(sink). rejected → emit_candidate_head_and_queue_replay(replay_buf, replay_pos, piece, sink).
- **close_recip_turn(sink, is_truncated)** — !drain_utf8 → return. recip_state_ == body_tool → sink.on_tool_end(is_truncated); stopped → return. Иначе !candidate_buf_.empty() → leftover = move; clear_candidate(); enter_recip_content(sink); !stopped → emit_recip_literal(leftover, sink). clear_candidate(); inter_turn_whitespace_.clear(); think_bt_.reset(); recip_state_ = turn_start; is_after_word_char_ = false; finish_body(sink).
- **feed_recip_token(token, sink)** — fmt. turn_close_id ≥ 0 && token == turn_close_id → close_recip_turn(sink); return. turn_open_id ≥ 0 && token == turn_open_id → close_recip_turn(sink); !stopped && (!prefix_full_.empty() || !prefix_bare_.empty()) → recip_phase_ = role; return. message_sep_id ≥ 0 && token == message_sep_id → recip_state_ == body_tool → emit_decoded_token(token, false, sink); return. !drain_utf8 → return. (recip_phase_ == recipient && recipient_bytes_ > 0) || (recip_phase_ == modifier_value && modifier_bytes_ > 0) → commit_recip_header(sink); return. recip_phase_ != idle → emit_candidate_head_and_queue_replay(replay_buf, replay_pos, {}, sink); !replay_buf.empty() && !stopped → scan_recip_bytes(replay_buf, sink); return. (recip_state_ ∈ {body_reasoning, body_content}) && think_bt_.in_code_span_before_non_tick() → body_reasoning → adjust_reasoning_tokens(1); decoded = detok_push(token); !decoded.empty() → emit_recip_literal(decoded, sink); return. tokenizer.is_special(token) → recip_state_ == body_tool → (tool_open_id ≥ 0 && token == tool_open_id && effective_tool_framing() == control_token_json) → !drain_utf8 → return; sink.on_tool_end(); !stopped → sink.on_tool_begin(control_token_json); return. (tool_open_id ≥ 0 && token == tool_open_id) || (tool_close_id ≥ 0 && token == tool_close_id) → emit_decoded_token(token, false, sink). return. Иначе: was_body_reasoning = recip_state_ == body_reasoning. was_body_reasoning || inline_think_active_ → adjust_reasoning_tokens(1). token_emitted_reasoning_ = false; token_committed_header_ = false. decoded = detok_push(token); !decoded.empty() → feed(decoded, sink). was_body_reasoning && !token_emitted_reasoning_ → token_committed_header_ → adjust_reasoning_tokens(−1); иначе recip_phase_ != idle && !decoded.empty() → ++candidate_reasoning_tokens_.

## src/text/channels.h (260 строк)

`#pragma once`. Неймспейс seppia::text. Зависит от text/chat_internal.h.

### enum class ChannelKind : uint8
- {none = 0, thinking, content, tool}.

### struct BacktickState
- {uint8 inline_ticks = 0; bool in_fence = false; bool at_line_start = true; bool prev_backslash = false; uint8 pending_run = 0}.
- reset() → *this = {}. advance(string_view). static_assert(trivially_copyable).
- **open_inline_ticks_at_end()** — (!in_fence && inline_ticks == 0 && pending_run ∈ {1, 2}) ? pending_run : 0.
- **in_code_span_before_non_tick()** — pending_run > 0 → pending_run ≥ 3 && at_line_start → !in_fence. !in_fence && pending_run ∈ {1, 2} → inline_ticks == 0 || inline_ticks != pending_run. Иначе return in_fence || inline_ticks > 0.

### Функции
- [[nodiscard]] string_view extract_recipient(header, recipient_prefix) noexcept.
- [[nodiscard]] bool is_thinking_recipient(header, recipient_prefix, thinking_channel) noexcept.
- [[nodiscard]] ChannelKind classify_recipient(recipient, const ChatDialect&, bool parse_tool_calls) noexcept.

### enum class ThinkMode : uint8 — {tag = 0, recipient}.

### struct ThinkConfig
- {ThinkMode mode = tag; int budget_tokens = 0; int loop_ngram_tokens = 0; int max_new_tokens = 0; int32 open_token = −1; int32 close_token = −1; int32 message_sep_token = −1; int32 nl_token = −1; int vocab_size = 0; string_view recipient_prefix; string_view thinking_channel; vector<int32> budget_force_seq; size_t budget_short_pos = 0; vector<int32> loop_force_seq; size_t loop_short_pos = 0; vector<int32> nl_close_seq; bool start_in_thinking = false}.

### class ThinkState
- explicit ThinkState(ThinkConfig). Публично: is_forcing_close(); is_post_close_ban(); is_loop_cut(); banned_token() → cfg_.open_token; vocab_size(); may_activate_within(margin); remaining_before_forced_close(); pending_forced_tokens() → span<const int32>; next_forced_token(); can_accept(token); advance(token, const Tokenizer&, inner_mark = 0); checkpoint() → history_.size(); rollback_to(mark).
- Приватно: enum Phase {waiting = 0, thinking, forcing_close, post_close_ban, done}. struct Step {prev_phase; prev_think_tokens; prev_force_pos; inner_mark; prev_is_loop_cut; prev_use_nl_close; prev_header_len; has_prev_header_snapshot; prev_header_snapshot; prev_think_buf_len}. record_and_detect_loop(token); active_force_seq(). Поля: cfg_; phase_ = waiting; think_tokens_ = 0; force_pos_ = 0; is_loop_cut_ = false; use_nl_close_ = false; header_buf_; think_tokens_buf_; ngram_hashes_; history_.

### namespace detail { struct StreamDriver; }

### struct ChannelSink
- {detail::StreamDriver* driver = null; vector<Delta>* out = null}.
- on_reasoning(chunk); on_content(chunk); on_enter_inline_think(); on_tool_begin(ToolFraming, fallback_name = {}); on_tool_chunk(chunk); on_tool_end(is_truncated = false); on_body_end(); on_post_think_close(); adjust_reasoning_tokens(delta); drain_pending_text(); detok_push(token) → string; detok_flush() → string; has_tools(); parse_tool_calls(); is_stopped(); is_in_xml_param_value().

### class Channels
- ctor(const detail::FormatData&, bool parse_think_tags) noexcept.
- Публично: has_active_probe(); probe_token(token, sink); flush_probe(sink); feed_token(token, sink); feed(chunk, sink); flush(sink, is_truncated = false); on_tool_closed(); emit_content(chunk, sink); flush_inline_think(sink); reset_inline_think(); pending_bytes().
- Приватно enum: HeaderState {outside, header, body}; ProbeOrigin {thinking, tool_open, tool_close, think_close}; RecipState {turn_start, body_reasoning, body_content, body_tool, after_tool}; RecipPhase {idle, role, prefix, recipient, modifier_key, modifier_value, message_sep}; CandidateStep {accepted, committed, rejected}.
- struct TagProbe {ProbeOrigin origin = thinking; string held; size_t trigger_tag_bytes = 0; int probed_tokens = 0; uint8 expected_ticks = 0; uint8 seen_ticks = 0}.
- Приватные методы: drain_utf8; finish_body; open_channel_token; emit_decoded_token; feed_header_token; close_header_body; feed_tag_token; probe_think_close; commit_think_close; release_probe; commit_probe_as_tool; close_tag_body; route_tag_content; feed_recip_token; scan_recip_bytes; try_start_candidate; advance_candidate; enter_recip_content; emit_candidate_head_and_queue_replay; emit_recip_literal; commit_recip_header; close_recip_turn; clear_candidate.
- Поля: const FormatData* fmt_; ChatFraming framing_ = structured_header; bool inline_think_enabled_ = false; bool inline_think_active_ = false; string_view inline_think_open_/close_; BacktickState inline_think_bt_; string inline_think_buf_; HeaderState header_state_ = outside; ChannelKind channel_ = none; vector<int32> header_ids_; string header_; BacktickState think_bt_, content_bt_; string tool_tag_buf_; optional<TagProbe> probe_; string_view prefix_full_, prefix_bare_, message_sep_, modifier_prefix_; bool allow_bare_switch_ = false; RecipState recip_state_ = turn_start; RecipPhase recip_phase_ = idle; bool is_matching_full_prefix_ = false; bool is_after_word_char_ = false; bool token_emitted_reasoning_ = false; bool token_committed_header_ = false; int candidate_reasoning_tokens_ = 0; size_t match_offset_bytes_ = recipient_offset_bytes_ = recipient_bytes_ = modifier_bytes_ = 0; string candidate_buf_; string inter_turn_whitespace_.

## src/text/chat.cpp (1590 строк)

Реализация ChatFormat: нормализация сообщений, effort-политики, рендеринг промпта (jinja), загрузка из GGUF/пути, StreamParser-обёртки. Неймспейс seppia::text. using Json = nlohmann::ordered_json; namespace uni = unicode. Зависит от text/chat_internal.h, weights/io/{checkpoint,gguf}.h, core/{log,os,json}.h, text/{limits,pyjson,unicode}.h.

### detail::RenderCache / detail::AddedTokenIndex
- **RenderCache::Entry** — {uint64 tenant_ns = 0; string text; vector<int32> ids; vector<TokenBoundary> boundaries; approx_bytes() = text.size() + ids.size()·4 + boundaries.size()·sizeof(TokenBoundary)}. RenderCache: k_entries = 4; k_max_bytes = limits::k_render_cache_max_bytes; mutex mu; deque<shared_ptr<const Entry>> entries; size_t total_bytes.
- **AddedTokenIndex** — {array<bool, 256> first_byte; array<vector<string_view>, 256> by_first; size_t min_len = SIZE_MAX; size_t max_len = 0}. ctor(Tokenizer): по added_tokens(): content пуст → skip; first_byte[front] = true; by_first[b].push_back(content); min/max_len.
  - **contains_overlapping(text, span_begin, span_end)** — span_begin ≥ span_end || max_len == 0 || text.size() < min_len → false. pad = max_len − 1; lo = span_begin > pad ? span_begin − pad : 0; hi = min(text.size(), span_end + pad). По i ∈ [lo, span_end): b = text[i]; !first_byte[b] → continue. rem = hi − i. По tok ∈ by_first[b]: tok.size() ≤ rem && i + tok.size() > span_begin && text.compare(i, tok.size(), tok) == 0 → true. Иначе false.

### detail::FormatData
- **FormatData(Tokenizer, JinjaTemplate, ChatDialect)** — tokenizer/chat_template/dialect; cache = make_unique<RenderCache>(); added_index = make_unique<AddedTokenIndex>(tokenizer). ~FormatData() = default.

### Анонимный неймспейс
- k_generation_tags = {\"{%- generation -%}\", \"{%- endgeneration -%}\", \"{% generation %}\", \"{% endgeneration %}\"}; k_prefix_block_bytes = 4096.
- **int32 require_id(tok, name)** — id = tok.token_id(name); !id → invalid_argument(\"tokenizer lacks \" + name); return *id.
- **void resolve_optional_id(tok, name, out)** — name пуст → return. id = tok.token_id(name); есть → out = *id.
- **Json normalize_tool_call(tc)** — function = get_field(tc, \"function\"); !tc.is_object() || function == null || !function->is_object() → ChatError(\"tool_calls entries must be objects with a 'function' object\"). name = get_field(*function, \"name\"); null || !is_string → ChatError(\"tool call function name must be a string\"). arguments = get_field(*function, \"arguments\"). args: is_none || (is_string && empty) → Json::object(). Иначе is_string → raw; try py::json_loads(raw) → parsed.is_object() ? move(parsed) : Json(raw); catch JsonDecodeError → args = raw. Иначе is_object → args = *arguments. Иначе args = py::json_dumps(*arguments). fn = object(); по items function: k == \"arguments\" → fn[k] = move(args), wrote_args = true; иначе fn[k] = v. !wrote_args → fn[\"arguments\"] = move(args). out = object(); по items tc: k == \"function\" → out[k] = move(fn); иначе out[k] = v. return out.
- **void validate_content(content, role)** — is_none → return. is_array → по part: is_object → type = get_field(part, \"type\"); !is_none → is_image_part = type ∈ {image_url, input_image, image}; is_thinking_part = role == assistant && type == thinking; is_refusal_part = role == assistant && refusal; is_output_text_part = role == assistant && output_text. is_image_part && role ∉ {user, tool} → ChatError(\"image content parts are only supported in user and tool messages (got role '<role>')\"). type ∉ {text, input_text, image-part, thinking, refusal, output_text} → ChatError(\"unsupported content part type <repr> (text and images only)\"). thinking → thinking-поле обязательно string (\"thinking content part must have a string 'thinking' field\"). refusal → refusal string (\"refusal content part must have a string 'refusal' field\"). output_text → text string (\"output_text content part must have a string 'text' field\"). text/input_text → text не null и не string → ChatError(\"text content part must have a string 'text' field\"). !is_object && !is_string → ChatError(\"content parts must be strings or objects\"). Иначе !is_string → ChatError(\"message content must be a string, a list of parts, or null\").
- **struct NormalizedAssistantContent** — {bool modified = false; Json content; string extracted_thinking}.
- **normalize_assistant_content(content)** — !is_array → res. all_text = true; flat_text; kept = []. По part: is_string → flat_text += ; kept.push_back; continue. type = get_field(part, \"type\"); type string: \"thinking\" → closed = get_field(part, \"closed\"); closed boolean && !closed → all_text = false; kept.push_back(part); иначе extracted_thinking += thinking-поле; modified = true. continue. \"refusal\" → flat_text += refusal; kept.push({type: text, text: r}); modified = true. \"output_text\" → flat_text += text; kept.push({type: text, text}); modified = true. \"text\"/\"input_text\" → tx string → flat_text += tx; kept.push({type: text, text: tx}); input_text → modified = true. Иначе all_text = false; kept.push_back(part). modified || all_text → modified = true; content = all_text ? flat_text : kept.
- **Json normalize_tools(tools)** — по tool: !is_object → ChatError(\"chat template error: Tools should either be a JSON schema, or a callable function with type hints and a docstring suitable for auto-conversion to a schema.\"). fn = get_field(tool, \"function\"); fn object → push tool; continue. type = get_field(tool, \"type\"); is_function_or_untyped = type == null || type null || (string && == \"function\"). name = get_field(tool, \"name\"). is_function_or_untyped && name string → fn_obj = tool без ключа \"type\"; push {type: function, function: fn_obj}; continue. Иначе push tool.
- **string flatten_reasoning_field(field)** — is_string → get. is_array → по item: is_string → +=; !is_object → skip; text string → +=; иначе thinking string → +=; иначе summary string → +=. is_object → text string → get; иначе summary string → get. Иначе \"\".
- **Json normalize_messages(messages)** — !is_array || empty → ChatError(\"'messages' must be a non-empty list\"). call_id_to_name = unordered_map<string, string>. По message: role_field = get_field(message, \"role\"); !is_object || role null || !is_string → ChatError(\"each message must be an object with a string 'role'\"). raw_role; role = raw_role == \"developer\" ? \"system\" : raw_role. role ∉ {system, user, assistant, tool} → ChatError(\"unsupported message role <repr>\"). validate_content(get_field(message, \"content\"), role). is_assistant = role == assistant. raw_content = get_field. norm_assistant = is_assistant && raw_content array → normalize_assistant_content(*raw_content).
  - rc/reasoning/reasoning_details/thinking = get_field(...). has_rc = rc != null && py::truthy(*rc). is_assistant && !has_rc → reasoning != null && !is_null: is_string → promoted = *reasoning; иначе flat = flatten_reasoning_field; не пусто → promoted = Json(flat). promoted.is_null() && reasoning_details != null && !is_null → flat; не пусто → promoted. promote_reasoning = !promoted.is_null(). effective_rc = promote ? &promoted : (rc != null && !is_null ? rc : null). alias_reasoning = null. has_extracted_thinking = !norm_assistant.extracted_thinking.empty(). effective_rc != null && (!has_extracted || truthy(*effective_rc)) → alias = effective_rc. Иначе thinking != null && !is_null && (!has_extracted || truthy(*thinking)) → alias = thinking. Иначе !is_assistant && reasoning != null && !is_null → alias = reasoning. Иначе has_extracted → extracted_thinking_json = Json(extracted); alias = &json. prepend_thinking = alias != null && (thinking == null || thinking->is_null()).
  - calls = is_assistant ? get_field(message, \"tool_calls\") : null. keep_calls = calls != null && truthy. keep_calls → !is_array → ChatError(\"'tool_calls' must be a list\"). normalized_calls = []. По tc: norm = normalize_tool_call(tc); call_id = get_field(norm, \"id\"); func = get_field(norm, \"function\"); fn_name = func ? get_field(*func, \"name\") : null. call_id string non-empty && fn_name string non-empty → call_id_to_name[call_id] = fn_name. normalized_calls.push_back(norm).
  - m = object(). prepend_thinking → m[\"thinking\"] = *alias. По items message: k == \"role\" → m[k] = role. k == \"content\" → norm_assistant.modified → m[k] = move(content); иначе !v.is_null() → m[k] = v. is_assistant && k == \"reasoning\" → continue. is_assistant && k == \"tool_calls\" → keep_calls → m[k] = move(normalized_calls). k == \"reasoning_content\" → alias != null → m[k] = *alias; wrote_rc = true. Иначе v.is_null() → continue. role == \"tool\" && k == \"name\" && v.is_string() && non-empty → has_tool_name = true. m[k] = v.
  - role == \"tool\" && !has_tool_name → call_id = get_field(message, \"tool_call_id\"); resolved = \"unknown\"; call_id string && найден в call_id_to_name → resolved = имя. m[\"name\"] = resolved.
  - !wrote_rc && alias != null → m[\"reasoning_content\"] = *alias. out.push_back(m).
- **size common_prefix(a, b)** — n = min(sizes). memcmp-блоками по 4096 пока равны; затем побайтно. return i.
- **string strip_generation(source)** — по k_generation_tags: все вхождения erase(at, tag.size()).
- **Json content_parts(content)** — !is_array → content. По part: is_string → {type: text, text}. type = get_field(part, \"type\"); !is_object || (type string && type ∉ {input_text, input_image}) → push part. Иначе p = part; image = type ? *type == input_image : part.contains(image_url) || contains(image); p[\"type\"] = image ? \"image\" : \"text\"; push.
- **bool is_role_alternation_error(msg)** — lower = msg в нижний регистр. has(needle). has(\"alternate\") || has(\"system message\") || has(\"system role\") || has(\"user and assistant\") || has(\"user/assistant\") → true. Иначе (has(\"role\") || has(\"user\")) && (has(\"must be\") || has(\"must start\") || has(\"first message\") || has(\"last message\") || has(\"not supported\")).
- **bool has_nonempty_content(content)** — null/nullptr → false. is_string → !empty. is_array → !empty. Иначе true.
- **void merge_message_content(dst, src, parts_mode)** — !has_nonempty_content(src) → return. !has_nonempty_content(dst) → dst = src; return. оба string → dst = dst + \"\\n\\n\" + src. to_parts лямбда: array → как есть; string → [{type: text, text}]; иначе [{v}]. merged = to_parts(dst); extra = to_parts(src). joined_text = false. merged.back() object && extra.front() object && оба type == \"text\" && оба text string → merged.back()[\"text\"] = ltxt + \"\\n\\n\" + ftxt; joined_text = true. По extra[i] (i начиная с joined ? 1 : 0): merged.push_back. dst = parts_mode ? content_parts(merged) : merged.
- **void merge_assistant_fields(dst, src, parts_mode)** — content → merge_message_content(dst[\"content\"], *c, parts_mode). merge_text_field лямбда(key): s = get_field(src, key); null || !string || empty → return. d = get_field(dst, key); null || !string || empty → dst[key] = *s; иначе dst[key] = d + \"\\n\\n\" + s. Вызовы: \"reasoning_content\", \"thinking\". calls = get_field(src, \"tool_calls\"); array && !empty → dst_calls = dst[\"tool_calls\"] (не array → array); по tc push. prefix = get_field(src, \"prefix\"); != null → dst[\"prefix\"] = *pfx.
- **Json coalesce_alternating_messages(messages, fold_leading_system, parts_mode)** — !is_array || empty → messages. system_msg; has_system = false; conv = []. role_of лямбда; has_tool_calls лямбда. По raw: role = role_of(raw). role == \"system\" && conv.empty() → !has_system → system_msg = raw; has_system = true. Иначе content → merge_message_content(system_msg[\"content\"], *c, parts_mode). continue. m = raw; eff_role = role. eff_role == \"system\" → m[\"role\"] = \"user\"; eff_role = \"user\". eff_role == \"user\" && !conv.empty() && role_of(conv.back()) == \"user\" → content → merge_message_content(conv.back()[\"content\"], *c, parts_mode); continue. eff_role == \"assistant\" && !conv.empty() && role_of(conv.back()) == \"assistant\" && !has_tool_calls(conv.back()) → merge_assistant_fields(conv.back(), m, parts_mode); continue. conv.push_back(m).
  - make_empty_msg лямбда(role) → {role, content: \"\"}. fold_leading_system && has_system → !conv.empty() && role_of(conv.front()) == \"user\" → combined = system_msg.contains(content) ? content : \"\"; content conv.front() → merge; conv.front()[\"content\"] = combined. Иначе system_msg[\"role\"] = \"user\"; next = [system_msg] + conv; conv = next. has_system = false.
  - out = []. has_system → out.push(system_msg). conv.empty() → out.push(empty user); return out. expected_idx = 0. По m ∈ conv: role == \"tool\" → expected_idx == 0 → out.push(empty user); ++expected_idx. out.push(m); continue. role == \"assistant\" && has_tool_calls(m) → (expected_idx & 1) == 0 → out.push(empty user); ++expected_idx. out.push(m); continue. want_user = (expected_idx & 1) == 0. role == \"user\" && !want_user → out.push(empty assistant); ++expected_idx. role == \"assistant\" && want_user → out.push(empty user); ++expected_idx. out.push(m); ++expected_idx. return out.
- **string_view quantized_effort(effort, thinking)** — !thinking → \"off\". is_number → v ≤ 0 → \"off\"; v < 0.4 → \"low\"; v < 0.8 → \"high\"; иначе \"xhigh\". !is_string → \"high\". level == \"none\" → \"off\"; \"minimal\"/\"low\" → \"low\"; \"xhigh\"/\"max\" → \"xhigh\"; иначе \"high\".
- **string_view three_tier_lhm_effort(effort, thinking)** — !thinking → \"low\". number → v < 0.4 → \"low\"; v < 0.8 → \"high\"; иначе \"max\". !string → \"high\". none/minimal/low → \"low\"; xhigh/max → \"max\"; иначе \"high\".
- **string_view four_tier_lmhx_effort(effort, thinking)** — !thinking → \"low\". number → v < 0.25 → \"low\"; v < 0.5 → \"medium\"; v < 0.8 → \"high\"; иначе \"xhigh\". !string → \"xhigh\". none/minimal/low → \"low\"; medium → \"medium\"; high → \"high\"; иначе \"xhigh\".
- **void append_structural(RenderedParts& out, suffix)** — пусто → return. out.text.append(suffix). !out.parts.empty() && !out.parts.back().is_literal → back().text.append(suffix); иначе parts.push_back(RenderedPart{suffix, false}).
- **bool needs_part_isolation(rendered, idx)** — off = 0. По part: next = off + part.text.size(); part.is_literal && idx.contains_overlapping(rendered.text, off, next) → true. off = next. Иначе false.
- **vector<int32> encode_prompt(fmt, text, tenant_ns, cache_prompt)** — cache = *fmt.cache. log::is_zdr() || !cache_prompt → is_zdr → lock; entries.clear(); total_bytes = 0. ids.reserve(text.size()/3 + 1). fmt.tokenizer.encode_special(text, ids, null, 0); return ids.
  - entries = копия cache.entries под lock. base; common = 0. По e: e->tenant_ns != tenant_ns → continue. p = common_prefix(e->text, text). p > common || !base → base = e; common = p.
  - entry = make_shared<Entry>; tenant_ns; text. base && common == text.size() && base->text.size() == text.size() → entry->ids = base->ids; boundaries = base->boundaries. Иначе: byte = tokens = kept = 0. base → reach = tokenizer.max_added_token_bytes(); по b ∈ base->boundaries: b.byte + reach > common + 1 → break; byte = b.byte; tokens = b.tokens; ++kept. ids.reserve(tokens + (text.size() − byte)/3 + 1). base → ids.assign(base->ids.begin(), begin() + tokens); boundaries.assign(begin(), begin() + kept). encode_special(text.substr(byte), ids, &boundaries, byte).
  - ids = entry->ids. entry_bytes = approx_bytes(). entry_bytes ≤ k_max_bytes → lock; !is_zdr → base && common ≥ base->text.size() − base->text.size()/10 → найти base в entries → total_bytes -= b; erase. entries.push_front(entry); total_bytes += entry_bytes. Цикл while entries.size() > k_entries || (total_bytes > k_max_bytes && size > 1): back_bytes; total_bytes -= back; pop_back.
  - return ids.
- **template load_from_gguf(file, dialect_arg)** — tok = Tokenizer::from_gguf(file). tmpl = file.kv_string(\"tokenizer.chat_template\"). tmpl_str. constexpr is_same_v<decay_t<DialectArg>, ChatDialect> → tmpl_str.empty() && fallback_template.empty() → invalid_argument(\"gguf: missing tokenizer.chat_template\"). return ChatFormat::from_parts(move(tok), tmpl_str, dialect_arg). Иначе matched = ChatFormat::match_dialect(tok, dialect_arg); null → invalid_argument(\"tokenizer does not match any registered chat dialect\"). tmpl_str.empty() && matched->fallback_template.empty() → invalid_argument. return from_parts(move(tok), tmpl_str, *matched).
- **string read_sidecar_chat_template(resolved)** — jinja = checkpoint::read_optional_meta_text(resolved, \"chat_template.jinja\"); has_value && !empty → move. tok_cfg = read_optional_meta_text(resolved, \"tokenizer_config.json\") → j = parse::json_checked<json>(*tok_cfg); is_object && contains(\"chat_template\") && is_string → get<string>. Иначе \"\".
- **template load_from_path(model_path, dialect_arg)** — resolved = checkpoint::resolve_model_path(model_path). pg = checkpoint::open_gguf_meta(resolved) → gguf_tmpl = pg->gguf->kv_string(\"tokenizer.chat_template\"); has_value && !empty → return ChatFormat::from_gguf(**pg, forward). sidecar_tmpl = read_sidecar_chat_template(resolved); !empty → return from_parts(Tokenizer::load(resolved), sidecar_tmpl, forward). Иначе return from_gguf(**pg, forward). Без GGUF: tmpl = read_sidecar_chat_template(resolved); return from_parts(Tokenizer::load(resolved), tmpl, forward).

### Json normalize_effort(const Json& effort)
- is_null → effort. is_boolean → ChatError(\"invalid reasoning_effort: \" + repr, \"reasoning_effort\"). value = effort. is_string → key = py_lower(py_strip(string)). key == \"off\" → return Json(\"none\"). key ∈ k_effort_levels → return Json(key). parsed = py::parse_float(key); !parsed → ChatError(\"invalid reasoning_effort <repr>: expected one of none, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]\", \"reasoning_effort\"). value = Json(*parsed). !value.is_number() || !(0.0 ≤ v ≤ 0.99) → ChatError(\"reasoning_effort must be in [0.0, 0.99], got \" + repr, \"reasoning_effort\"). return Json(v).

### const ChatDialect* ChatFormat::match_dialect(tokenizer, dialects) noexcept
- По d: d.probe_token.empty() → continue. !tokenizer.token_id(probe_token).has_value() → continue. !probe_token_alt.empty() && !token_id(probe_token_alt).has_value() → continue. return &d. Иначе nullptr.

### ChatFormat ChatFormat::from_parts(tokenizer, chat_template, const ChatDialect& dialect)
- template_missing_required = false. !fallback_template.empty() && !chat_template.empty() → по required_template_tokens: не пуст && chat_template.find(req_tok) == npos → template_missing_required = true; break.
- effective = (chat_template.empty() || template_missing_required) ? fallback_template : chat_template.
- require_template && effective.empty() → invalid_argument(\"tokenizer lacks a chat template\").
- data = make_shared<FormatData>(move(tokenizer), JinjaTemplate(strip_generation_tags ? strip_generation(effective) : effective), dialect). tok = data->tokenizer.
- По required_stops: не пуст → stop_ids.insert(require_id(tok, stop)). По optional_stops: не пуст && token_id есть → insert.
- resolve_optional_id(tool_args_sep → tool_args_id); (tool_call_id_sep → tool_call_id_id).
- tool_kind_for лямбда: control_token_json → tool_token; inline_xml → tool_tag; иначе tool_json.
- switch framing:
  - **inline_tags**: inherit_probe_turn = effort_policy != three_tier_lhm. turn_open = (turn_open.empty() && inherit_probe_turn) ? probe_token : turn_open. turn_close аналогично probe_token_alt. resolve_optional_id(turn_open → turn_open_id), (turn_close → turn_close_id), (think_open → think_open_id), (think_close → think_close_id), (tool_open → tool_open_id), (tool_close → tool_close_id). think_open_id ≥ 0 → content_kind[think_open_id] = thinking. think_close_id ≥ 0 → content_kind = content. tool_open_id ≥ 0 → content_kind = tool_kind_for(effective_tool_framing()). tool_close_id ≥ 0 → content_kind = content.
  - **structured_header**: !turn_open.empty() → turn_open_id = require_id. !turn_close.empty() → turn_close_id = require_id. !text_channel.empty() → text_channel_id = require_id; content_kind = content. !thinking_channel.empty() → thinking_channel_id = require_id; content_kind = thinking. !tool_error_channel.empty() → content_kind[require_id] = content. !tool_text_channel.empty() → content_kind = content. !tool_json_channel.empty() → tool_json_channel_id = require_id; content_kind = tool_kind_for(effective_tool_framing()).
  - **recipient_header**: resolve_optional_id(turn_open/turn_close/message_sep/tool_open/tool_close → соответствующие id). !text_channel.empty() && !message_sep.empty() → trigger = recipient_prefix + text_channel + message_sep; trigger_sequence = tok.encode(trigger, true). !structured_output_header.empty() → structured_trigger_sequence = tok.encode(header, true).
- explicit_hard_stops = false. По grammar_hard_stops: не пуст → explicit_hard_stops = true; token_id есть && нет в grammar_hard_stop_ids → push_back. !explicit_hard_stops → grammar_hard_stop_ids = stop_ids. sort(grammar_hard_stop_ids).
- !image_placeholder.empty() → token_id → image_placeholder_id. image_placeholder_id < 0 → fallback_image_placeholder_id. !image_start.empty() → token_id → image_start_id. !image_end.empty() → token_id → image_end_id.
- return ChatFormat(move(data)).

### ChatFormat ChatFormat::from_parts(tokenizer, chat_template, span<const ChatDialect>)
- matched = match_dialect(tokenizer, dialects); null → invalid_argument(\"tokenizer does not match any registered chat dialect\"). return from_parts(move(tokenizer), chat_template, *matched).

### from_gguf(file, dialect) / from_gguf(file, span) / load(path, dialect) / load(path, span)
- → load_from_gguf / load_from_path с forward.

### Геттеры
- tokenizer() → data_->tokenizer. dialect() noexcept → data_->dialect. image_placeholder_id/image_start_id/image_end_id noexcept.
- **vector<int32> stop_ids() const** — ids из data_->stop_ids (unordered_set); sort; return.
- **vector<int32> no_thinking_prefill() const** — inline_tags: think_open_id ≥ 0 && think_close_id ≥ 0 → {open, close}; иначе {}. structured_header: turn_open_id ≥ 0 → push; text_channel_id ≥ 0 → push; return. recipient_header → trigger_sequence.
- **GrammarSpec grammar_spec() const** — spec.framing = framing(); hard_stop_ids = grammar_hard_stop_ids; tool_open/tool_close = tool_open_tag()/tool_close_tag(); tag_tools = dialect.tag_tools; tool_framing = effective_tool_framing(); call_id_style = dialect.call_id_style. tool_args_id ≥ 0 → tool_args_sep_token; tool_call_id_id ≥ 0 → tool_call_id_sep_token. По framing: inline_tags → think_open_id ≥ 0 → think_open_token; think_close_id ≥ 0 → trigger_token = think_close_token = close; tool_open_id ≥ 0 → tool_open_token; tool_close_id ≥ 0 → tool_close_token. structured_header → turn_open_id ≥ 0 → turn_open_token; text_channel_id ≥ 0 → trigger_token; thinking_channel_id ≥ 0 → think_open_token; turn_close_id ≥ 0 → soft_stop_token = think_close_token; tool_json_channel_id ≥ 0 → tool_json_channel_token. recipient_header → trigger_sequence; structured_trigger_sequence; turn_open_id ≥ 0 → turn_open_token; turn_close_id ≥ 0 → soft_stop_token; message_sep_id ≥ 0 → message_sep_token; tool_open_id/tool_close_id ≥ 0 → tool_open_token/tool_close_token; recipient_prefix; thinking_channel; text_channel; allow_bare_recipient_switch.
- **void clear_render_cache() const noexcept** — !data_ || !cache → return. lock; entries.clear(); total_bytes = 0.
- **string decode(span<const int32>) const** — tokenizer.decode_lossy(ids).

### RenderedPrompt ChatFormat::render(messages, tools, options) const
- msgs = normalize_messages(messages). !tools.is_null() && !is_array → ChatError(\"'tools' must be a list\", \"tools\"). d = data_->dialect. effort = normalize_effort(options.reasoning_effort).
- context = object(). !template_kwargs.is_null() && !is_object → ChatError(\"chat template error: template kwargs must be an object\"). is_object → по [key, value]: key ∈ {messages, conversation, tools, tokenize, reasoning_effort, enable_thinking, bos_token, eos_token} → ChatError(\"chat template error: got multiple values for keyword argument '<key>'\"). key ∈ {chat_template, continue_final_message, sanitize_control_tokens, return_assistant_tokens_mask} → ChatError(\"chat template error: chat_template_kwargs key '<key>' is not supported\"). key ∈ {documents, add_generation_prompt, padding, truncation, max_length, return_tensors, return_dict, tokenizer_kwargs} → continue (пропуск). Иначе context[key] = value.
- tool_schemas = nullptr. tools.is_array() && !empty → tool_schemas = normalize_tools(tools). has_tools = tools.is_array() && !empty.
- context[\"messages\"] = msgs; context[\"tools\"] = tool_schemas; context[\"documents\"] = nullptr; context[\"add_generation_prompt\"] = d.add_generation_prompt.
- effort_is_none = effort.is_string() && == \"none\". passthrough_thinking_on = py::truthy(options.enable_thinking) && !effort_is_none.
- bos_token_id → context[\"bos_token\"] = token_bytes_view(*bos); иначе \"\". eos_token_id → context[\"eos_token\"] аналогично.
- !options.response_json_schema.empty() → parsed_schema = parse::json_checked<Json>(schema) catch → ChatError(\"invalid response_json_schema: \" + what, \"response_format\"). !is_object → ChatError(\"response_json_schema must be a JSON object\", \"response_format\"). context[\"json_schema\"] = parsed. d.inject_json_schema_in_system → schema_note = \"Respond with a valid JSON object matching this JSON Schema:\\n\" + schema. По rendered_msgs: первый message с role == \"system\" → content null/отсутствует → m[\"content\"] = schema_note; string → s += \"\\n\\n\" (если не пуст) + schema_note; array → push {type: text, text: \"\\n\\n\" + schema_note}. injected = true; break. !injected → updated = [{role: system, content: schema_note}] + rendered_msgs; rendered_msgs = updated.
- d.normalize_content_parts → по context[\"messages\"]: content → content_parts(*it).
- RenderedParts rendered; string_view tier_level. switch d.effort_policy:
  - passthrough → context[\"reasoning_effort\"] = (!truthy(enable_thinking) && effort.is_null()) ? Json(\"none\") : effort. context[\"enable_thinking\"] = passthrough_thinking_on.
  - quantized_four_tier → tier_level = quantized_effort(effort, truthy(enable_thinking)). context[\"enable_thinking\"] = tier_level != \"off\". context[\"reasoning_effort\"] = tier_level.
  - three_tier_lhm → tier_level = three_tier_lhm_effort(...). context[\"reasoning_effort\"] = tier_level.
  - four_tier_lmhx → tier_level = four_tier_lmhx_effort(...). context[\"reasoning_effort\"] = tier_level.
- try rendered = data_->chat_template.render_parts(context) catch TemplateError e → first_err = e.what(). !is_role_alternation_error(first_err) → throw ChatError(\"chat template error: \" + first_err). Иначе retry: по fold_sys ∈ {false, true}: retry_msgs = coalesce_alternating_messages(context[\"messages\"], fold_sys, d.normalize_content_parts). retry_msgs == context[\"messages\"] → continue. retry_ctx = context; retry_ctx[\"messages\"] = retry_msgs. try render_parts(retry_ctx) → context[\"messages\"] = retry_ctx[\"messages\"]; recovered = true; break. catch TemplateError → continue. !recovered → throw ChatError(\"chat template error: \" + first_err).
- appended_gen_prompt = false. switch framing:
  - **inline_tags**: think_open_id ≥ 0 && think_close_id ≥ 0 → effort_policy == three_tier_lhm: !passthrough_thinking_on → has_assistant_prefix = rendered_msgs.back() object && role == \"assistant\" && prefix truthy. !has_assistant_prefix → append_structural(rendered, think_open_tag()); append_structural(rendered, think_close_tag()); prompt.prefill_ids = no_thinking_prefill(); appended_gen_prompt = true. Иначе (не three_tier): thinking_off = quantized_four_tier ? tier_level == \"off\" : !passthrough_thinking_on. prompt.prefill_ids = thinking_off ? no_thinking_prefill() : {think_open_id}.
  - **structured_header**: !passthrough_thinking_on && !force_tool_call && !has_tools → append_structural(rendered, d.turn_open); append_structural(rendered, d.text_channel); prompt.prefill_ids = no_thinking_prefill(); appended_gen_prompt = true.
  - **recipient_header**: has_trailing_ascii_space лямбда. strip_leading_space = rendered.text.empty() || has_trailing_ascii_space(rendered.text). options.constrain_json && !d.structured_output_header.empty() && !passthrough_thinking_on → !strip_leading_space && recipient_prefix.front() == ' ' && structured_output_header.front() != ' ' → append_structural(rendered, \" \"). append_structural(rendered, strip_leading_space ? lstrip_ascii_spaces(structured_output_header) : structured_output_header). prompt.prefill_ids = data_->structured_trigger_sequence; appended_gen_prompt = true. Иначе !passthrough_thinking_on && !force_tool_call && !has_tools && !trigger_sequence.empty() → append_structural(rendered, strip_leading_space ? lstrip_ascii_spaces(recipient_prefix) : recipient_prefix); append_structural(rendered, d.text_channel); append_structural(rendered, d.message_sep); prompt.prefill_ids = no_thinking_prefill(); appended_gen_prompt = true.
- log::is_zdr() → clear_render_cache().
- needs_part_isolation(rendered, *data_->added_index) → spans = по rendered.parts: TextPart{part.text, part.is_literal}. prompt.ids.reserve(text.size()/3 + 1). data_->tokenizer.encode_parts(spans, prompt.ids). prompt.text = move(rendered.text). Иначе prompt.text = move(rendered.text); prompt.ids = encode_prompt(*data_, prompt.text, options.tenant_ns, options.cache_prompt).
- inline_tags && think_open_id ≥ 0 && think_close_id ≥ 0 → !prompt.ids.empty() && back == think_open_id → prompt.prefill_ids = {think_open_id}. Иначе size ≥ 2 && ids[size−2] == think_open_id && back == think_close_id → prompt.prefill_ids = no_thinking_prefill().
- (d.add_generation_prompt || appended_gen_prompt) && turn_open_id ≥ 0 && prompt.ids.size() > 1 → k_max_gen_prompt_scan = 32; lo = size > 32 ? size − 32 : 1. Цикл i от size вниз до lo: ids[i] == turn_open_id → prompt.gen_prompt_tokens = size − i. turn_close_id ≥ 0 && i > 0 → close_lo = i > 4 ? i − 4 : 0; цикл j от i вниз до close_lo: ids[j] == turn_close_id → prompt.trailing_turn_tokens = size − j; break. Внешний break. Иначе если appended_gen_prompt && !prefill_ids.empty() && ids.size() > prefill_ids.size() && equal(prefill_ids.rbegin, prefill_ids.rend, ids.rbegin) → prompt.gen_prompt_tokens = prefill_ids.size().
- return prompt.

### StreamParser ChatFormat::parser(prefill_ids, StreamOptions) const
- p = StreamParser(data_, move(options)). discard = []. По t ∈ prefill_ids: p.feed(t, discard). p.reset_counters_after_prefill(). return p.

### StreamParser ChatFormat::parser(prefill_ids, vector<string> stop, function<string()> id_factory) const
- options.stop = move(stop); options.id_factory = move(id_factory). return parser(prefill_ids, move(options)).

### Completion ChatFormat::parse(ids, prefill_ids, stop, id_factory) const
- p = parser(prefill_ids, move(stop), move(id_factory)). discard = []. По t ∈ ids: p.finished() → break; discard.clear(); p.feed(t, discard). discard.clear(); p.finish(discard). return p.result().

## src/text/chat.h (299 строк)

`#pragma once`. Неймспейс seppia::text. Forward: weights::gguf::File. Зависит от text/tokenizer.h, nlohmann/json.

### Константы и enum
- **inline constexpr string_view k_effort_levels[] = {\"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"max\"}**.
- **enum class ChatFraming : uint8** — {structured_header = 0, inline_tags, recipient_header}.
- **enum class EffortMode : uint8** — {passthrough = 0, quantized_four_tier, three_tier_lhm, four_tier_lmhx}.
- **enum class ToolFraming : uint8** — {structured_channel = 0, inline_xml = 1, control_token_json = 2}.
- **enum class CallIdStyle : uint8** — {call_hex24 = 0, alnum9 = 1}.

### struct TagToolSpec (trivially copyable)
- {string_view invoke_open, invoke_name_close, invoke_close, param_open, param_name_close, param_close, param_string_true_attr, param_string_false_attr; bool unwrap_param_newlines = true; bool collapse_repeated_invoke_name = false}.
- **constexpr bool active()** — все шесть invoke/param полей непусты.

### struct ChatDialect (trivially copyable, aggregate)
- {string_view name; ChatFraming framing = structured_header; EffortMode effort_policy = passthrough; bool strip_generation_tags = false; bool require_template = false; bool add_generation_prompt = false; bool normalize_content_parts = false; bool trim_stream_text = false; bool strip_leading_newline_after_think = false; string_view probe_token, probe_token_alt; string_view turn_open, turn_close, text_channel, thinking_channel, tool_json_channel, tool_text_channel, tool_error_channel; string_view think_open, think_close, tool_open, tool_close; array<string_view, 5> required_stops{}; array<string_view, 2> optional_stops{}; array<string_view, 2> grammar_hard_stops{}; string_view image_placeholder; int32 fallback_image_placeholder_id = −1; string_view fallback_template{}; array<string_view, 2> required_template_tokens{}; TagToolSpec tag_tools{}; ToolFraming tool_framing = structured_channel; string_view tool_args_sep{}; string_view tool_call_id_sep{}; string_view recipient_prefix{}; string_view message_sep{}; string_view header_modifier_prefix{}; string_view structured_output_header{}; bool allow_bare_recipient_switch = false; bool inject_json_schema_in_system = false; string_view image_start{}; string_view image_end{}; CallIdStyle call_id_style = call_hex24}.

### struct ChatError : std::runtime_error
- {string param}. ctor(message, param_name = \"messages\").

### struct ChatOptions
- {ordered_json reasoning_effort; ordered_json enable_thinking = true; ordered_json template_kwargs = object(); bool force_tool_call = false; bool constrain_json = false; string response_json_schema; uint64 tenant_ns = 0; bool cache_prompt = true}.

### struct StreamOptions
- {vector<string> stop; function<string()> id_factory; bool accumulate = true; bool parse_think_tags = false; bool parallel_tool_calls = true; bool parse_tool_calls = true; bool raw_passthrough = false; ordered_json tools}.

### struct RenderedPrompt
- {vector<int32> ids; string text; vector<int32> prefill_ids; int gen_prompt_tokens = 0; int trailing_turn_tokens = 0}.

### struct ToolCallDelta / Delta / ToolCall / Completion
- ToolCallDelta {int index = 0; optional<string> id, name; string arguments; operator== default}.
- Delta {string reasoning_content, content; optional<ToolCallDelta> tool_call; operator== default}.
- ToolCall {string id, name, arguments; operator== default}.
- Completion {string reasoning_content, content; vector<ToolCall> tool_calls; optional<string> finish_reason, stop_sequence; int reasoning_tokens = 0}.

### Функции
- vector<Delta> merge_deltas(const vector<Delta>&).
- ordered_json normalize_effort(const ordered_json&).

### namespace detail { struct FormatData; struct StreamDriver; }

### class StreamParser
- ~StreamParser() noexcept; move ctor/assign; copy deleted.
- void feed(int32, vector<Delta>&); vector<Delta> feed(int32); void finish(vector<Delta>&); vector<Delta> finish().
- bool finished() const noexcept; Completion result() const; int num_tokens() const noexcept; int reasoning_tokens() const noexcept; const optional<string>& finish_reason() const noexcept; const optional<string>& stop_sequence() const noexcept; size_t pending_utf8_bytes() const noexcept; size_t held_stop_bytes() const noexcept; size_t pending_tag_bytes() const noexcept.
- Приватно: friend class ChatFormat; ctor(shared_ptr<const FormatData>, StreamOptions); reset_counters_after_prefill() noexcept. Поле: unique_ptr<detail::StreamDriver> driver_.

### class ChatFormat
- **static**: const ChatDialect* match_dialect(tokenizer, span<const ChatDialect>) noexcept; ChatFormat load(path, const ChatDialect&); load(path, span<const ChatDialect>); from_gguf(file, const ChatDialect&); from_gguf(file, span); from_parts(Tokenizer, string chat_template, const ChatDialect&); from_parts(Tokenizer, string, span).
- RenderedPrompt render(messages, tools, ChatOptions) const. StreamParser parser(prefill_ids, StreamOptions) const; parser(prefill_ids, vector<string> stop = {}, function<string()> id_factory = {}) const. Completion parse(ids, prefill_ids = {}, stop = {}, id_factory = {}) const.
- **struct GrammarSpec** — {ChatFraming framing = structured_header; optional<int32> trigger_token; vector<int32> trigger_sequence, structured_trigger_sequence; optional<int32> soft_stop_token; vector<int32> hard_stop_ids; optional<int32> think_open_token, think_close_token, tool_open_token, tool_close_token, turn_open_token, tool_json_channel_token; string_view tool_open, tool_close; TagToolSpec tag_tools{}; ToolFraming tool_framing = structured_channel; optional<int32> tool_args_sep_token, tool_call_id_sep_token, message_sep_token; string_view recipient_prefix, thinking_channel, text_channel; bool allow_bare_recipient_switch = false; CallIdStyle call_id_style = call_hex24}.
- vector<int32> stop_ids() const; no_thinking_prefill() const; GrammarSpec grammar_spec() const; void clear_render_cache() const noexcept; string decode(span<const int32>) const; const Tokenizer& tokenizer() const; const ChatDialect& dialect() const noexcept; int32 image_placeholder_id/image_start_id/image_end_id() const noexcept.
- Приватно: explicit ChatFormat(shared_ptr<const FormatData>) : data_(move(data)). Поле data_.

## src/text/chat_internal.h (118 строк)

`#pragma once`. Неймспейс seppia::text::detail. Внутренние структуры чат-слоя. Зависит от text/{chat,jinja,unicode}.h. Forward: RenderCache, AddedTokenIndex.

### enum class ContentTokenKind : uint8
- {thinking = 0, content, tool_json, tool_tag, tool_token}.

### struct FormatData
- Поля: Tokenizer tokenizer; JinjaTemplate chat_template; ChatDialect dialect; int32 turn_open_id/turn_close_id/text_channel_id/thinking_channel_id/tool_json_channel_id/think_open_id/think_close_id/tool_open_id/tool_close_id/tool_args_id/tool_call_id_id/message_sep_id/image_placeholder_id/image_start_id/image_end_id = −1; unordered_set<int32> stop_ids; vector<int32> grammar_hard_stop_ids; vector<int32> trigger_sequence, structured_trigger_sequence; unordered_map<int32, ContentTokenKind> content_kind; unique_ptr<RenderCache> cache; unique_ptr<AddedTokenIndex> added_index.
- ctor(Tokenizer, JinjaTemplate, ChatDialect); ~FormatData() noexcept; copy deleted.
- **ChatFraming framing() const noexcept** → dialect.framing.
- **ToolFraming effective_tool_framing() const noexcept** — dialect.tool_framing != structured_channel → оно. framing == inline_tags && tag_tools.active() → inline_xml. Иначе structured_channel.
- **think_open_tag()** — dialect.think_open.empty() ? \"<think>\" : оно. **think_close_tag()** — \"</think>\". **tool_open_tag()** — \"<tool_call>\". **tool_close_tag()** — \"</tool_call>\".

### Inline-хелперы
- **const ordered_json* get_field(object, key)** — !is_object → null. find(key); end → null; иначе &*it.
- **bool is_none(v)** — v == null || v->is_null().
- **size partial_tag_suffix(input, tag)** — tag.size() ≤ 1 || input.empty() → 0. max_len = min(input.size(), tag.size() − 1). По len от max_len вниз: input.compare(input.size() − len, len, tag.data(), len) == 0 → return len. Иначе 0.
- **string_view lstrip_unicode(input)** → unicode::py_lstrip(input).
- **string_view lstrip_ascii_spaces(input)** — remove_prefix пока front ∈ {' ', '\\t', '\\r', '\\n'}.

## src/text/chat_stream.cpp (793 строки)

Реализация StreamDriver (стриминг-движок: UTF-8-декодинг, stop-строки, trim, каналы, tool-парсеры), ChannelSink, merge_deltas, StreamParser. Неймспейс seppia::text. Зависит от text/{channels,chat_internal,chat_tool,limits,unicode}.h.

### Анонимный неймспейс
- **bool ends_with_valid_utf8_codepoint(bytes)** — n == 0 → false. b0 = last byte. b0 ≤ 0x7F → true. b0 > 0xBF → false. n ≥ 2: p1 ∈ [0xC2, 0xDF] → true. n ≥ 3: p2 ∈ [0xE0, 0xEF] → lo = p2 == 0xE0 ? 0xA0 : 0x80; hi = p2 == 0xED ? 0x9F : 0xBF; p1 ∈ [lo, hi] → true. n ≥ 4: p3 ∈ [0xF0, 0xF4] → lo = p3 == 0xF0 ? 0x90 : 0x80; hi = p3 == 0xF4 ? 0x8F : 0xBF; p1 ∈ [lo, hi] && p2 ∈ [0x80, 0xBF] → true. Иначе false.
- **size incomplete_utf8_tail(bytes)** — max_check = min(n, 3). По len от max_check вниз до 1: lead = bytes[n − len]. lead ∈ [0xC2, 0xDF] → len == 1 → 1; иначе continue. lead ∈ [0xE0, 0xEF] → len > 2 → continue; len == 2 → c1 = bytes[n−1]; lo/hi как выше; c1 ∉ [lo, hi] → continue; return len. lead ∈ [0xF0, 0xF4] → len ≥ 2 → c1 = bytes[n−len+1]; lo/hi; c1 ∉ [lo, hi] → continue; len == 3 → c2 = bytes[n−1]; c2 ∉ [0x80, 0xBF] → continue; return len. Иначе 0.
- **string random_call_id(CallIdStyle)** — thread_local mt19937_64 rng{random_device ^ (random_device << 32)}. alnum9 → 9 символов из [A-Za-z0-9] (rng() % 62). Иначе \"call_\" + 24 hex-символа (rng() & 15).
- **class Utf8Decoder** — push(bytes): пусто → \"\". pending_ пуст && is_valid_utf8(bytes) → string(bytes). pending_.append(bytes). incomplete_utf8_tail(pending_) == 0 && ends_with_valid_utf8_codepoint → decoded = utf8_lossy(pending_); clear; return decoded. pending_.size() > k_max_pending_utf8_bytes → hold = incomplete_utf8_tail; cut = size − hold; flushed = utf8_lossy(pending_[0..cut)); erase(0, cut); return flushed. Иначе \"\". flush(): пусто → \"\"; out = utf8_lossy(pending_); clear; return. clear(). pending_bytes().
- **class TextTrimFilter** — push(chunk): !has_started_ → chunk = lstrip_unicode(chunk); пусто → \"\"; has_started_ = true. body = py_rstrip(chunk).size(). body == 0 → hold_.append(chunk); return \"\". out = move(hold_); out.append(chunk.substr(0, body)); hold_.assign(chunk.substr(body)); return out. reset(): has_started_ = false; hold_.clear().
- **class StopMatcher** — ctor(stops): longest = 1; has_any = false. По s: пусто → skip. n = utf8_length(s). longest = has_any ? max(longest, n) : n; has_any = true; stops_.push_back. hold_codepoints_ = longest − 1.
  - push(chunk, emit): stops_ пуст → emit(chunk); false. hold_.append(chunk). first = npos; matched = null. По s ∈ stops_: pos = hold_.find(s); pos < first → first = pos; matched = &s. first != npos → emit(hold_[0..first)); hold_.clear(); is_stopped_ = true; matched_stop_ = *matched; return true. len = utf8_length(hold_); keep = min(hold_codepoints_, len); cut = utf8_offset(hold_, len − keep); emit(hold_[0..cut)); hold_.erase(0, cut); false.
  - flush(emit): !is_stopped_ && !hold_.empty() → leftover = move(hold_); clear; emit(leftover).
  - is_stopped(); matched_stop(); held_bytes() → hold_.size().

### detail::StreamDriver
- **enum OutputChannel : uint8** — {none, reasoning, content, tool}.
- Поля: shared_ptr<const FormatData> fmt; function<string()> new_id; ordered_json tools; bool should_accumulate = true, allow_parallel_tool_calls = true, parse_tool_calls = true, is_raw_passthrough = false; Utf8Decoder utf8; StopMatcher stop_matcher; optional<TextTrimFilter> trim_reasoning, trim_content; OutputChannel active_channel = none; bool strip_next_leading_newline = false; optional<Channels> channels; ToolParser tool_parser{monostate}; deque<string> pending_text; string reasoning, content; vector<ToolCall> tool_calls; int tool_call_count = 0, num_tokens = 0, reasoning_tokens = 0; bool has_stop_token = false, is_stopped_by_tool_limit = false; optional<string> finish_reason.
- **ctor(format_data, options)** — fmt; new_id = options.id_factory ? move : лямбда [style] { random_call_id(style) }; tools; should_accumulate = options.accumulate; allow_parallel_tool_calls; parse_tool_calls; is_raw_passthrough; stop_matcher(move(options.stop)). !is_raw_passthrough → channels.emplace(*fmt, options.parse_think_tags); dialect.trim_stream_text → trim_reasoning.emplace(); trim_content.emplace().
- **is_stopped()** — has_stop_token || stop_matcher.is_stopped() || is_stopped_by_tool_limit || finish_reason.has_value().
- **tool_in_json_string()** — visit tool_parser: monostate → false; иначе p.in_json_string().
- **should_bypass_framing_for_json_string(token)** — !tool_in_json_string() → false. (!turn_open.empty() && turn_open_id ≥ 0 && token == turn_open_id) || (!turn_close.empty() && turn_close_id ≥ 0 && token == turn_close_id) → false. Иначе true.
- **channels_pending_bytes()** — channels ? pending_bytes() : 0.
- **emit_passthrough_content(chunk, out)** — пусто → return. should_accumulate → content += chunk. out.push_back(Delta{.content = chunk}).
- **emit_raw_reasoning(chunk, out)** — пусто → return. trim_reasoning → trimmed = push(chunk); chunk = trimmed; пусто → return. should_accumulate → reasoning += chunk. out.push_back(Delta{.reasoning_content = chunk}).
- **emit_raw_content(chunk, out)** — пусто → return. strip_next_leading_newline → remove_prefix пока front == '\\n'; пусто → return; strip_next_leading_newline = false. trim_content → trimmed = push; chunk = trimmed; пусто → return. should_accumulate → content += chunk. out.push_back(Delta{.content = chunk}).
- **emit_stop_checked_content(chunk, out)** — stop_matcher.push(chunk, emit_raw_content).
- **flush_stops(out)** — stop_matcher.flush(emit_raw_content).
- **set_channel(next, out)** — active_channel == next → return. active_channel == content → flush_stops(out). trim_reasoning/trim_content → reset(). next != content → strip_next_leading_newline = false. active_channel = next.
- **on_reasoning(chunk, out)** — set_channel(reasoning, out); emit_raw_reasoning.
- **on_content(chunk, out)** — set_channel(content, out); emit_stop_checked_content.
- **on_body_end(out)** — channels → sink = {this, &out}; flush_inline_think(sink); reset_inline_think(). flush_stops(out). trim reset. strip_next_leading_newline = false. active_channel = none.
- **on_tool_begin(framing, fallback_name, out)** — channels → flush_inline_think + reset_inline_think. set_channel(tool, out). is_recipient = framing() == recipient_header. close_tag = dialect.tool_close; open_tag = dialect.tool_open. По framing: structured_channel → close_on_obj = is_recipient && close_tag.empty(); tool_parser.emplace<JsonToolParser>(fallback_name, close_tag, close_on_obj). inline_xml → close_on_non_tag = is_recipient && close_tag.empty(); eff_open = framing == inline_tags ? tool_open_tag() : open_tag; eff_close аналогично tool_close_tag(); emplace<TagToolParser>(tag_tools, eff_open, eff_close, close_on_non_tag). control_token_json → emplace<TokenToolParser>().
- **notify_channels_tool_closed()** — channels → channels->on_tool_closed().
- **close_tool_parser(out, is_truncated = false)** — sink = ToolSink{this, &out}. hit_limit = visit: monostate → false; иначе p.flush(sink, is_truncated). tool_parser.emplace<monostate>(). hit_limit && !is_truncated → is_stopped_by_tool_limit = true; pending_text.clear(); return. !pending_text.empty() → on_body_end(out); notify_channels_tool_closed(); drain_pending_text(out).
- **feed_tool_chunk(chunk, out)** — sink = ToolSink. res = visit: monostate → {}; иначе p.feed(chunk, sink). res.status == need_more → return. tool_parser.emplace<monostate>(). res.status == limit_reached → is_stopped_by_tool_limit = true; return. on_body_end(out); notify_channels_tool_closed(); !res.remainder.empty() → pending_text.push_back(move(remainder)).
- **drain_pending_text(out)** — !channels → return. sink = ChannelSink. Цикл while !pending_text.empty() && !is_stopped(): chunk = move(front); pop_front; channels->feed(chunk, sink). is_stopped() → pending_text.clear().
- **feed_token(token, out)** — is_stopped() → return. ++num_tokens. is_raw_passthrough → stop_ids.contains(token) → flush_pipeline(out, false); has_stop_token = true; return. decoded = utf8.push(token_bytes_view(token)); !decoded.empty() → stop_matcher.push(decoded, emit_passthrough_content); return.
  - chan_sink = {this, &out}. channels->has_active_probe() && probe_token(token, chan_sink) → drain_pending_text(out); return.
  - stop_ids.contains(token) → flush_pipeline(out, false); has_stop_token = true; return.
  - should_bypass_framing_for_json_string(token) → decoded = utf8.push(...); !decoded.empty() → feed_tool_chunk(decoded, out); drain_pending_text(out); return.
  - holds_alternative<TokenToolParser>(tool_parser) → is_call_id = tool_call_id_id ≥ 0 && token == tool_call_id_id; is_args = tool_args_id ≥ 0 && token == tool_args_id. Любой → tail = utf8.flush(); !tail.empty() → feed_tool_chunk(tail, out); drain_pending_text(out). is_stopped() → return. token_parser->feed_control(is_call_id ? call_id_sep : args_sep). return.
  - channels->feed_token(token, chan_sink); drain_pending_text(out).
- **flush_pipeline(out, is_eof_truncation)** — is_raw_passthrough → tail = utf8.flush(); !tail.empty() && !is_stopped() → stop_matcher.push(tail, emit_passthrough_content). stop_matcher.flush(emit_passthrough_content). return.
  - chan_sink. channels->has_active_probe() → flush_probe(chan_sink); drain_pending_text(out). tail = utf8.flush(); !tail.empty() && !is_stopped() → tool_parser не monostate → feed_tool_chunk(tail, out); иначе channels->feed(tail, chan_sink); drain_pending_text(out).
  - Цикл while !is_stopped(): had_tool = tool_parser не monostate; had_pending = channels_pending_bytes() > 0 || !pending_text.empty(). channels->flush(chan_sink, is_eof_truncation); drain_pending_text(out). tool_parser не monostate → close_tool_parser(out, is_eof_truncation). !had_tool && !had_pending && pending == 0 && pending_text.empty() → break. channels_pending_bytes() == 0 && pending_text.empty() && monostate → break.
  - on_body_end(out).
- **finish(out)** — finish_reason.has_value() → return. was_stopped = has_stop_token || stop_matcher.is_stopped() || is_stopped_by_tool_limit. !was_stopped → flush_pipeline(out, true). Иначе utf8.clear(). stop_matcher.is_stopped() → finish_reason = \"stop\". Иначе is_stopped_by_tool_limit → \"tool_calls\". Иначе has_stop_token → tool_call_count == 0 ? \"stop\" : \"tool_calls\". Иначе \"length\".

### ToolSink (detail)
- **int open_call(name, explicit_id) const** — idx = driver->tool_call_count++. id = explicit_id.empty() ? new_id() : explicit_id. fn_name = name. should_accumulate → tool_calls.push_back(ToolCall{id, fn_name, \"\"}). out->push_back(Delta{.tool_call = ToolCallDelta{idx, id, fn_name, \"\"}}). return idx.
- **void append_args(call_index, args) const** — пусто → return. should_accumulate → tool_calls[call_index].arguments += args. out->push_back(Delta{.tool_call = ToolCallDelta{call_index, nullopt, nullopt, args}}).
- **bool finish_call() const** — !allow_parallel_tool_calls && tool_call_count ≥ 1.
- **void emit_fallback_content(fallback) const** — channels → channels->emit_content(fallback, sink); иначе driver->on_content(fallback, *out).
- **void emit_remainder(remainder) const** — !empty → pending_text.push_back(move).
- **const ordered_json& tools() const** → driver->tools.

### ChannelSink (реализация)
- on_reasoning → driver->on_reasoning(chunk, *out). on_content → driver->on_content. on_enter_inline_think → driver->flush_stops(*out). on_tool_begin(framing, name) → driver->on_tool_begin(framing, name, *out). on_tool_chunk → driver->feed_tool_chunk. on_tool_end(truncated) → driver->close_tool_parser(*out, truncated). on_body_end → driver->on_body_end(*out). on_post_think_close → dialect.strip_leading_newline_after_think → strip_next_leading_newline = true. adjust_reasoning_tokens(delta) → reasoning_tokens += delta. drain_pending_text → driver->drain_pending_text(*out). detok_push(token) → utf8.push(token_bytes_view(token)). detok_flush → utf8.flush(). has_tools → !tools.empty(). parse_tool_calls → driver->parse_tool_calls. is_stopped → driver->is_stopped(). is_in_xml_param_value → get_if<TagToolParser> → is_in_param_value().

### vector<Delta> merge_deltas(const vector<Delta>& deltas)
- По d: !out.empty() → last = out.back(). d.reasoning_content не пуст && last.reasoning_content не пуст → last.reasoning_content += d; continue. d.content не пуст && last.content не пуст → last.content += d; continue. d.tool_call && last.tool_call && !d.tool_call->id && index равны → last.tool_call->arguments += d.tool_call->arguments; continue. out.push_back(d). return out.

### StreamParser
- **ctor(fmt, options)** — driver_ = make_unique<StreamDriver>(move(fmt), move(options)). ~StreamParser() = default; move = default.
- **reset_counters_after_prefill()** — !driver_ → return. num_tokens = 0; reasoning_tokens = 0.
- **feed(token, out)** — !driver_ → return. driver_->feed_token(token, out). **feed(token)** → vector<Delta> out; feed; return out.
- **finish(out)** — driver_->finish(out). **finish()** → out; finish(out); return out.
- **finished()** — !driver_ || driver_->is_stopped().
- **result()** — !driver_ → {}. Completion{reasoning, content, tool_calls, finish_reason, stop_matcher.matched_stop(), reasoning_tokens}.
- **num_tokens()/reasoning_tokens()** — driver_ ? поле : 0.
- **finish_reason()/stop_sequence()** — driver_ ? поле : static k_empty.
- **pending_utf8_bytes()** — utf8.pending_bytes(). **held_stop_bytes()** — stop_matcher.held_bytes(). **pending_tag_bytes()** — channels_pending_bytes().

## src/text/chat_tool.cpp (1395 строк)

Реализация ToolParser-variants: JsonToolParser, TagToolParser, TokenToolParser. Неймспейс seppia::text::detail. Зависит от core/parse.h, text/{limits,pyjson,tool_args,unicode}.h.

### Анонимный неймспейс
- **struct PrefixMatch** — {string name_literal; size_t end = 0}.
- **struct ParsedJsonToolCall** — {string name, arguments}.
- **optional<PrefixMatch> match_tool_prefix(input)** — pos = 0; skip_ws лямбда: пока pos < size: cp = utf8_codepoint_at(input, pos, \"tool call\"); !is_py_space(cp.value) → break; pos += cp.length. literal лямбда: pos + lit.size() > size || compare != 0 → false; pos += lit.size(); true. skip_ws; literal(\"{\") иначе nullopt. skip_ws; literal(\"\\\"name\\\"\") иначе nullopt. skip_ws; literal(\":\") иначе nullopt. skip_ws. start = pos. literal(\"\\\"\") иначе nullopt. Цикл: pos ≥ size → nullopt. input[pos] == '\"' → break. input[pos] == '\\\\' → pos + 1 ≥ size → nullopt; pos += 1 + utf8_codepoint_at(pos + 1).length. Иначе pos += utf8_codepoint_at(pos).length. ++pos. match.name_literal = input.substr(start, pos − start). skip_ws; literal(\",\") иначе nullopt. skip_ws; literal(\"\\\"args\\\"\") || literal(\"\\\"arguments\\\"\") || literal(\"\\\"parameters\\\"\") иначе nullopt. skip_ws; literal(\":\") иначе nullopt. skip_ws. match.end = pos. return match.
- **string decode_name_literal(literal)** — try py::json_loads(literal); is_string → get. catch JsonDecodeError → \"\".
- **optional<ParsedJsonToolCall> parse_json_tool_call(body, fallback_name, allow_prefix_recovery)** — stripped = py_strip(body). stripped.empty() && fallback_name.empty() → nullopt. obj: try py::json_loads(stripped, true) catch → reset. obj && is_object → name = fallback_name; n = get_field(obj, \"name\"); n string non-empty → name = n. name.empty() → nullopt. serialized_args = \"{}\". По key ∈ {\"arguments\", \"parameters\", \"args\"}: a = get_field(obj, key); is_none(a) → continue. a->is_string() → raw; raw.empty() → \"{}\"; иначе try json_loads(raw, true) → parsed.is_object() ? json_dumps(parsed, true) : raw; catch → raw. Иначе try json_dumps(*a, true) catch → nullopt. break. return {name, serialized_args}.
  - allow_prefix_recovery → m = match_tool_prefix(stripped) → parsed_name = decode_name_literal(m->name_literal); пусто → fallback_name; не пусто → return {parsed_name, py_strip(stripped.substr(m->end))}.
  - !fallback_name.empty() → return {fallback_name, stripped}. Иначе nullopt.
- **bool is_partial_prefix(input, tag)** — !tag.empty() && input.size() < tag.size() && tag.starts_with(input).
- **string_view unwrap_newlines(value)** — starts_with('\\n') → remove_prefix(1). ends_with('\\n') → remove_suffix(1).
- **void erase_leading_ws(buf)** — buf.erase(0, size − lstrip_unicode(buf).size()).
- **void erase_to_next_tag(buf)** — lt = buf.find('<', 1); buf.erase(0, lt == npos ? size : lt).
- **enum class HeaderStatus : uint8** — {incomplete, matched, rejected}.
- **struct ParsedHeader** — {HeaderStatus status = rejected; string_view inner; size_t end = 0}.
- **ParsedHeader parse_tag_header(input, open, close)** — open.empty() || close.empty() → {}. input.size() < open.size() → open.starts_with(input) ? {incomplete, {}, 0} : {}. !input.starts_with(open) → {}. tail = input.substr(open.size()). bounded = tail.substr(0, min(tail.size(), k_max_value_probe_bytes)). close_pos = bounded.find(close). scan = close_pos == npos ? bounded : bounded.substr(0, close_pos). По ch ∈ scan: '\\r'/'\\n'/'<' → {}. close_pos == npos → tail.size() ≥ k_max_value_probe_bytes ? {} : {incomplete, {}, 0}. return {matched, scan, open.size() + close_pos + close.size()}.
- **pair<string_view, optional<bool>> strip_param_string_attr(raw, spec)** — is_string_attr = nullopt. !param_string_true_attr.empty() && raw.ends_with(true_attr) → remove_suffix; is_string_attr = true. Иначе false_attr аналогично → false. return {parse::trim_ascii(raw), is_string_attr}.
- **size trim_trailing_utf8_split(buf, cut)** — steps = 0; while cut > 0 && cut < buf.size() && steps < 3 && (buf[cut] & 0xC0) == 0x80 → --cut; ++steps. return cut.
- **size find_tag_respecting_json_strings(body, tag)** — tag.empty() → npos. trimmed = lstrip_unicode(body). trimmed.empty() || (trimmed[0] != '{' && trimmed[0] != '[') → body.find(tag). JsonStringState str. По i от 0 пока i + tag.size() ≤ body.size(): !str.is_in_string && body.compare(i, tag.size(), tag) == 0 → return i. str.feed(body[i]). Иначе npos.

### JsonToolParser
- **ctor(fallback_name, close_tag, close_on_complete_object)** — поля.
- **reset()** — call_index_ = −1; prefix_buf_/close_hold_.clear(); json_str_/close_scan_str_/args_str_.reset(); is_prefix_matched_ = defer_to_full_parse_ = args_object_closed_ = has_open_brace_ = false; brace_depth_ = args_brace_depth_ = 0.
- **stream_args_object(chunk, sink)** — пусто || args_object_closed_ || call_index_ < 0 → return. emit_end = chunk.size(). По i: ch = chunk[i]; was_in_str = args_str_.is_in_string; args_str_.feed(ch). !was_in_str → ch == '{' → ++args_brace_depth_. ch == '}' && depth > 0 → --depth; depth == 0 → emit_end = i + 1; args_object_closed_ = true; break. emit_end > 0 → sink.append_args(call_index_, chunk.substr(0, emit_end)).
- **consume_payload(payload, sink)** — пусто → return. json_str_.feed(payload). is_prefix_matched_ → stream_args_object(payload, sink); return. prefix_buf_.append(payload). defer_to_full_parse_ → return. match = match_tool_prefix(prefix_buf_); !match → return. match->end ≥ prefix_buf_.size() → return. prefix_buf_[match->end] != '{' → defer_to_full_parse_ = true; return. name = decode_name_literal(match->name_literal); пусто → fallback_name_; пусто → return. is_prefix_matched_ = true. tail = prefix_buf_.substr(match->end); prefix_buf_.clear(); shrink_to_fit(). call_index_ = sink.open_call(name). stream_args_object(tail, sink).
- **feed(chunk, sink)** — пусто → {}.
  - !close_tag_.empty() → close_hold_.append(chunk). scan = close_scan_str_. safe_end = close_hold_.size(). По i: !scan.is_in_string && close_hold_[i] == close_tag_[0] → avail = size − i. avail ≥ close_tag_.size() → compare(i, size, close_tag_) == 0 → payload = close_hold_.substr(0, i); rem = close_hold_.substr(i + close_tag_.size()); close_hold_.clear(); consume_payload(payload, sink); hit_limit = flush(sink); return {hit_limit ? limit_reached : closed, hit_limit ? \"\" : rem}. Иначе close_tag_.starts_with(close_hold_.substr(i)) → safe_end = i; break. scan.feed(close_hold_[i]). safe_end > 0 → safe_view = close_hold_[0..safe_end); close_scan_str_.feed(safe_view); consume_payload(safe_view, sink); close_hold_.erase(0, safe_end). return {}.
  - close_on_complete_object_ → по i: was_in_str = close_scan_str_.is_in_string; feed(ch). !was_in_str → '{' → has_open_brace_ = true; ++brace_depth_. '}' && has_open_brace_ → --brace_depth_; == 0 → consume_payload(chunk.substr(0, i + 1), sink); rem = chunk.substr(i + 1); hit_limit = flush(sink); return {limit_reached|closed, \"\"|rem}. После цикла consume_payload(chunk, sink); return {}.
  - Иначе consume_payload(chunk, sink); return {}.
- **bool flush(sink, is_truncated)** — !close_hold_.empty() → tail = move(close_hold_); clear; consume_payload(tail, sink). is_prefix_matched_ → hit_limit = !is_truncated && sink.finish_call(); reset(); return hit_limit. parsed = parse_json_tool_call(prefix_buf_, fallback_name_, false). !parsed → raw = py_strip(prefix_buf_); !raw.empty() → sink.emit_fallback_content(raw); reset(); return false. idx = sink.open_call(parsed->name); sink.append_args(idx, parsed->arguments); hit_limit = !is_truncated && sink.finish_call(); reset(); return hit_limit.

### TagToolParser
- **ctor(tag_spec, open_tag, close_tag, close_on_non_tag_after_invoke)** — поля.
- **max_tag_bytes()** — max({open_tag_.size(), close_tag_.size(), invoke_open, invoke_close, param_open, param_close}).
- **reset()** — phase_ = open; buf_/param_key_.clear(); scan_.reset(); raw_json_str_.reset(); is_raw_json_ = has_any_invoke_ = has_any_param_ = is_streaming_string_ = is_probing_nullable_string_ = has_checked_leading_nl_ = false; param_is_string_.reset(); active_call_index_.reset(); active_fn_name_.clear(); seen_params_.clear(); pending_remainder_.clear().
- **feed(chunk, sink)** — buf_.append(chunk). Цикл: outcome = need_more; switch phase_: raw → step_raw; value → step_value(sink, false); open → step_open; invoke → step_invoke. continue_loop → continue. need_more → return {}. limit_reached → reset(); return {limit_reached, {}}. Иначе rem = move(pending_remainder_); reset(); return {closed, move(rem)}.
- **StepOutcome step_raw(sink)** — close_tag_.empty() → need_more. is_raw_json_ → pos = scan_.scanned_bytes; цикл while pos < buf_.size(): raw_json_str_.is_in_string → feed; ++pos; continue. buf_[pos] == close_tag_[0] → avail = size − pos; avail ≥ close_tag_.size() → compare(pos, size, close_tag_) == 0 → pending_remainder_ = buf_.substr(pos + close_tag_.size()); hit_limit = close_raw(buf_[0..pos), sink); return limit_reached|closed. Иначе avail < size && close_tag_.starts_with(buf_[pos..]) → scan_.scanned_bytes = pos; return need_more. raw_json_str_.feed(buf_[pos]); ++pos. scan_.scanned_bytes = pos; return need_more.
  - !is_raw_json_ → end = buf_.find(close_tag_, scan_.scanned_bytes). npos → scan_.scanned_bytes = size − min(size, close_tag_.size()); return need_more. pending_remainder_ = buf_.substr(end + close_tag_.size()); hit_limit = close_raw(buf_[0..end), sink); return limit_reached|closed.
- **void update_nesting_depth(scan_limit)** — limit = min(scan_limit, buf_.size()). cursor = scan_.depth_scanned_bytes; cursor ≥ limit → return. slice = buf_[0..min(size, limit + max_tag_bytes())). markers[7] = {open_tag_, close_tag_, invoke_open, invoke_close, param_open, param_close, \"\\n\"}. next_at[7] = 0; has_cached[7] = false. Цикл while cursor < limit: best_pos = npos; kind = −1. По k: tag = markers[k]; tag.empty() → skip. !has_cached[k] || (next_at[k] != npos && next_at[k] < cursor) → next_at[k] = slice.find(tag, cursor); has_cached = true. next_at[k] < limit && < best_pos → best_pos; kind = k. best_pos == npos → scan_.depth_scanned_bytes = limit; return. kind == 0 → ++inner_tool_depth. kind == 1 && inner_tool_depth > 0 → --. kind == 2 → ++inner_invoke_depth. kind == 3 && > 0 → --. kind == 4 → ++inner_param_depth; ++same_line_param_depth. kind == 5 → inner_param_depth > 0 → --; same_line_param_depth > 0 → --. kind == 6 → same_line_param_depth = 0. cursor = best_pos + markers[kind].size(). scan_.depth_scanned_bytes = cursor.
- **void flush_streaming_prefix(limit, sink)** — !is_streaming_string_ || limit == 0 || buf_.empty() → return. safe_end = trim_trailing_utf8_split(buf_, min(limit, size)); == 0 → return. update_nesting_depth(safe_end). scan_.last_flushed_char = buf_[safe_end − 1]. escaped.reserve(safe_end + 8); py::append_json_escaped(escaped, buf_[0..safe_end)). sink.append_args(*active_call_index_, escaped). buf_.erase(0, safe_end). depth_scanned_bytes/scanned_bytes: > safe_end ? − safe_end : 0.
- **CloseVerdict validate_close_tail(after_close, nested_active, is_eof)** — ws = lstrip_unicode(after_close). inner_tool_depth == 0 && !open_tag_.empty() && ws.starts_with(open_tag_) → confirm_close. ws.empty() → (is_eof || after_close.size() ≥ k_max_value_probe_bytes) ? confirm_close : need_more. nested_active → inner_tool_depth == 0 && is_partial_prefix(ws, open_tag_) → is_eof ? confirm_close : need_more; иначе reject_literal. max_tag = max_tag_bytes(). probe = after_close.substr(0, min(size, k_max_value_probe_bytes + max_tag)). next_block = npos; next_block_incomplete = false. block_tag = open_tag_.empty() ? invoke_open : open_tag. !block_tag.empty() → pos = 0; цикл while (pos = probe.find(block_tag, pos)) != npos: after_tag = open_tag_.empty() ? probe.substr(pos) : lstrip_unicode(probe.substr(pos + open_tag_.size())). after_tag.empty() → next_block = pos; next_block_incomplete = true; break. im = parse_tag_header(after_tag, invoke_open, invoke_name_close). im matched && !trim_ascii(im.inner).empty() → next_block = pos; break. im incomplete → next_block = pos; incomplete = true; break. pos += block_tag.size().
  - before_next = next_block == npos ? probe : probe.substr(0, next_block). (!param_close.empty() && before_next.find(param_close) != npos) || (!invoke_close.empty() && before_next.find(invoke_close) != npos) → reject_literal.
  - next_block != npos && !next_block_incomplete → confirm_close.
  - (is_eof || after_close.size() ≥ k_max_value_probe_bytes) ? confirm_close : need_more.

### chat_tool.cpp (продолжение) — TagToolParser
- **CloseVerdict validate_invoke_tail(after_invoke, nested_active, is_eof)** — incomplete лямбда(n): is_eof → confirm_close; n ≥ k_max_value_probe_bytes ? reject_literal : need_more. ws = lstrip_unicode(after_invoke). ws.empty() → incomplete(after_invoke.size()). !close_tag_.empty() && ws.starts_with(close_tag_) → validate_close_tail(ws.substr(close_tag_.size()), nested_active, is_eof). is_partial_prefix(ws, close_tag_) → incomplete.
  - !nested_active → check_next_invoke лямбда(invoke_start): im = parse_tag_header(invoke_start, invoke_open, invoke_name_close). incomplete → incomplete(after_invoke.size()). im != matched || trim_ascii(im.inner).empty() → reject_literal. after_hdr = invoke_start.substr(im.end). next = lstrip_unicode(after_hdr). next.empty() → incomplete. !invoke_close.empty() && !next.starts_with(invoke_close) → is_partial_prefix(next, invoke_close) → incomplete; pm = parse_tag_header(next, param_open, param_name_close); pm incomplete → incomplete; pm != matched || strip_param_string_attr(pm.inner).first.empty() → reject_literal. probe_hdr = after_hdr.substr(0, min(size, k_max_value_probe_bytes + max_tag_bytes())). i2 = invoke_close.empty() ? npos : probe_hdr.find(invoke_close). i2 == npos → (is_eof || after_invoke.size() ≥ k_max) ? confirm_close : need_more. after_i2 = lstrip_unicode(after_hdr.substr(i2 + invoke_close.size())). after_i2.empty() → incomplete. !close_tag_.empty() && after_i2.starts_with(close_tag_) → validate_close_tail(after_i2.substr(close_tag_.size()), false, is_eof). is_partial_prefix(after_i2, close_tag_) → incomplete. (!invoke_open.empty() && after_i2.starts_with(invoke_open)) || (!open_tag_.empty() && after_i2.starts_with(open_tag_)) → confirm_close. is_partial_prefix(after_i2, invoke_open) || is_partial_prefix(after_i2, open_tag_) → incomplete. close_tag_.empty() && close_on_non_tag_after_invoke_ → (!param_close.empty() && after_i2.starts_with(param_close)) || (!invoke_close.empty() && after_i2.starts_with(invoke_close)) → reject_literal; иначе confirm_close. Иначе reject_literal.
    - ws.starts_with(invoke_open) || is_partial_prefix(ws, invoke_open) → check_next_invoke(ws). !open_tag_.empty() && ws.starts_with(open_tag_) → next = lstrip_unicode(ws.substr(open_tag_.size())); next.empty() → incomplete; check_next_invoke(next). is_partial_prefix(ws, open_tag_) → incomplete.
  - close_tag_.empty() && close_on_non_tag_after_invoke_ → (!param_close.empty() && ws.starts_with(param_close)) || (!invoke_close.empty() && ws.starts_with(invoke_close)) → reject_literal. is_partial_prefix(ws, param_close) || is_partial_prefix(ws, invoke_close) → incomplete. !nested_active → confirm_close.
  - Иначе reject_literal.
- **CloseVerdict validate_next_param(after_param_open, param_name, has_string_attr, probe_bytes, nested_active, has_explicit_close, is_eof, tools)** — is_seen = param_name ∈ seen_params_. cur_view = find_tool_param_schema(tools, active_fn_name_, param_key_). cur_is_string_like = is_streaming_string_ || is_probing_nullable_string_ || (!param_is_string_.has_value() && (cur_view.schema == null || classify_tool_param(tools, active_fn_name_, param_key_).is_string)). is_seen && cur_is_string_like → reject_literal.
  - has_schema = tool_has_schema_properties(tools, active_fn_name_). declared = has_schema && find_tool_param_schema(tools, active_fn_name_, param_name).schema != null. has_schema && !declared && !has_string_attr → reject_literal. has_explicit_close && declared → after_param_open.empty() → is_eof ? confirm_close : need_more. after_param_open[0] == '\\n' → confirm_close.
  - probe_body = after_param_open.substr(0, min(size, k_max_value_probe_bytes + max_tag)). p2 = find_tag_respecting_json_strings(probe_body, param_close). i2 = find_tag_respecting_json_strings(probe_body, invoke_close).
  - p2 < i2 → after_p2 = lstrip_unicode(after_param_open.substr(p2 + param_close.size())). after_p2.empty() → (is_eof || probe_bytes ≥ k_max) ? confirm_close : need_more. !invoke_close.empty() && after_p2.starts_with(invoke_close) → validate_invoke_tail(after_p2.substr(invoke_close.size()), nested_active, is_eof). is_partial_prefix(after_p2, invoke_close) → is_eof ? confirm_close : need_more. !close_tag_.empty() && after_p2.starts_with(close_tag_) → validate_close_tail(after_p2.substr(close_tag_.size()), nested_active, is_eof). is_partial_prefix(after_p2, close_tag_) → is_eof ? confirm_close : need_more. pm2 = parse_tag_header(after_p2, param_open, param_name_close). pm2 matched && !strip_param_string_attr(pm2.inner).first.empty() → confirm_close. pm2 incomplete → is_eof ? confirm_close : need_more. im2 = parse_tag_header(after_p2, invoke_open, invoke_name_close). im2 matched && !trim_ascii(im2.inner).empty() → validate_invoke_tail(after_p2, nested_active, is_eof). im2 incomplete → is_eof ? confirm_close : need_more; иначе reject_literal.
  - i2 != npos → validate_invoke_tail(after_param_open.substr(i2 + invoke_close.size()), nested_active, is_eof).
  - Иначе (is_eof || probe_bytes ≥ k_max) ? confirm_close : need_more.
- **CloseVerdict classify_value_close(pos, matched_tag, is_eof, tools)** — nested_active = scan_.is_nested(). tail = buf_.substr(pos + matched_tag.size()). matched_tag == invoke_close → validate_invoke_tail(tail, nested_active, is_eof). matched_tag == param_close → !is_eof && same_line_param_depth > 0 → reject_literal. incomplete лямбда: is_eof → confirm_close; tail.size() ≥ k_max ? reject_literal : need_more. ws = lstrip_unicode(tail). ws.empty() → incomplete. !invoke_close.empty() && ws.starts_with(invoke_close) → validate_invoke_tail(ws.substr(invoke_close.size()), nested_active, is_eof). is_partial_prefix(ws, invoke_close) → incomplete. pm = parse_tag_header(ws, param_open, param_name_close). pm incomplete → incomplete. pm matched → (name, attr) = strip_param_string_attr(pm.inner); name.empty() → reject_literal; validate_next_param(ws.substr(pm.end), name, attr.has_value(), tail.size(), nested_active, true, is_eof, tools). im = parse_tag_header(ws, invoke_open, invoke_name_close). im incomplete → incomplete. im matched && !trim_ascii(im.inner).empty() → validate_invoke_tail(ws, nested_active, is_eof). !close_tag_.empty() && ws.starts_with(close_tag_) → validate_close_tail(ws.substr(close_tag_.size()), nested_active, is_eof). is_partial_prefix(ws, close_tag_) → incomplete. Иначе reject_literal.
  - Иначе (другой тег): nested_active || inner_param_depth > 0 → reject_literal. value_start = (!is_streaming_string_ && unwrap_param_newlines && !buf_.empty() && buf_[0] == '\\n') ? 1 : 0. pos ≤ value_start && last_flushed_char == '\\0' → reject_literal. prev_ch = pos > 0 ? buf_[pos − 1] : last_flushed_char. prev_ch != '\\n' → reject_literal. from_tag = buf_.substr(pos). pm = parse_tag_header(from_tag, param_open, param_name_close). pm rejected → reject_literal. pm incomplete → (is_eof || from_tag.size() ≥ k_max) ? reject_literal : need_more. (name, attr) = strip_param_string_attr(pm.inner). name.empty() || name ∈ seen_params_ → reject_literal. tool_has_schema_properties && find_tool_param_schema(...).schema == null → reject_literal. body = from_tag.substr(pm.end). probe_body = body.substr(0, min(size, k_max + max_tag)). p2/i2 = find_tag_respecting_json_strings(probe_body, param_close/invoke_close). p2 < i2 → lstrip_unicode(body.substr(0, p2)).empty() → reject_literal; validate_next_param(body, name, attr.has_value(), from_tag.size(), false, false, is_eof, tools). i2 != npos → validate_invoke_tail(body.substr(i2 + invoke_close.size()), false, is_eof). Иначе (is_eof || from_tag.size() ≥ k_max) ? reject_literal : need_more.
- **StepOutcome step_value(sink, is_eof)** — is_probing_nullable_string_ && !buf_.empty() && !may_be_nullable_literal(buf_, tag_spec_) → is_probing_nullable_string_ = false; active_call_index_ → begin_streaming_string(sink). is_streaming_string_ && unwrap_param_newlines && !has_checked_leading_nl_ && !buf_.empty() → has_checked_leading_nl_ = true; buf_[0] == '\\n' → erase(0, 1). max_tag = max_tag_bytes(). cand_tags[3] = {param_close, invoke_close, param_open}. next_at[3] = 0; has_cached[3] = false. Цикл while true: end = npos; matched_tag. По k: cand_tags[k].empty() → skip. !has_cached[k] || (next_at[k] != npos && next_at[k] < scan_.scanned_bytes) → next_at[k] = buf_.find(cand_tags[k], scan_.scanned_bytes); has_cached = true. next_at[k] < end → end; matched_tag = cand_tags[k]. verdict = no_candidate. end != npos → update_nesting_depth(end); verdict = classify_value_close(end, matched_tag, is_eof, sink.tools()). По verdict: no_candidate → is_streaming_string_ && buf_.size() > max_tag + 1 → flush_streaming_prefix(buf_.size() − (max_tag + 1), sink). scan_.scanned_bytes = max(scanned_bytes, size − min(size, max_tag)); return need_more. reject_literal → scan_.scanned_bytes = end + matched_tag.size(); continue. need_more → is_streaming_string_ && end > 1 → before_size = buf_.size(); flush_streaming_prefix(end − 1, sink); scan_.scanned_bytes = end − (before_size − buf_.size()); иначе scan_.scanned_bytes = end; return need_more. confirm_close → is_streaming_string_ → finish_streaming_string(buf_[0..end), sink); иначе raw_val = buf_[0..end); emit_param(unwrap_param_newlines ? unwrap_newlines(raw_val) : raw_val, sink). buf_.erase(0, end + (matched_tag == param_close ? matched_tag.size() : 0)). phase_ = invoke; scan_.reset(); return continue_loop.
- **StepOutcome step_open(sink)** — erase_leading_ws(buf_). buf_.empty() → need_more. !close_tag_.empty() && starts_with(close_tag_) → pending_remainder_ = buf_.substr(close_tag_.size()); return closed. !open_tag_.empty() && starts_with(open_tag_) → erase(0, open_tag_.size()); scan_.scanned_bytes = 0; return continue_loop. tag_spec_.active() && starts_with(invoke_open) → search_from = max(invoke_open.size(), scan_.scanned_bytes). close_pos = buf_.find(invoke_name_close, search_from). npos → scan_.scanned_bytes = size − min(size, invoke_name_close.size()); return need_more. open_invoke(trim_ascii(buf_[invoke_open.size()..close_pos)), sink). erase(0, close_pos + invoke_name_close.size()). phase_ = invoke; scan_.scanned_bytes = 0; return continue_loop. (active && is_partial_prefix(buf_, invoke_open)) || is_partial_prefix(buf_, close_tag_) || is_partial_prefix(buf_, open_tag_) → need_more. !has_any_invoke_ → phase_ = raw; scan_.scanned_bytes = 0; raw_json_str_.reset(); is_raw_json_ = !buf_.empty() && buf_[0] == '{'; return continue_loop. close_on_non_tag_after_invoke_ → pending_remainder_ = move(buf_); buf_.clear(); return closed. erase_to_next_tag(buf_); scan_.scanned_bytes = 0; return buf_.empty() ? need_more : continue_loop.
- **StepOutcome step_invoke(sink)** — erase_leading_ws(buf_). buf_.empty() → need_more. !close_tag_.empty() && starts_with(close_tag_) → hit_limit = close_invoke(sink); phase_ = open; hit_limit → limit_reached; pending_remainder_ = buf_.substr(close_tag_.size()); return closed. active && starts_with(param_open) → search_from = max(param_open.size(), scanned_bytes). close_pos = buf_.find(param_name_close, search_from). npos → scanned_bytes = size − min(size, param_name_close.size()); return need_more. (key, attr) = strip_param_string_attr(buf_[param_open.size()..close_pos), tag_spec_). param_is_string_ = attr. param_key_ = key. seen_params_.push_back(param_key_). erase(0, close_pos + param_name_close.size()). phase_ = value; scan_.reset(); is_streaming_string_ = is_probing_nullable_string_ = has_checked_leading_nl_ = false. active_call_index_ → pk = classify_tool_param(sink.tools(), active_fn_name_, param_key_, param_is_string_). pk.is_string && !pk.is_nullable → begin_streaming_string(sink). pk.is_string && pk.is_nullable → is_probing_nullable_string_ = true. return continue_loop. active && (starts_with(invoke_close) || starts_with(invoke_open)) → starts_with(invoke_close) → erase(0, invoke_close.size()). hit_limit = close_invoke(sink); phase_ = open; scan_.scanned_bytes = 0; return limit_reached|continue_loop. (active && (is_partial_prefix(param_open) || is_partial_prefix(invoke_close) || is_partial_prefix(invoke_open))) || is_partial_prefix(close_tag_) → need_more. erase_to_next_tag(buf_); scan_.scanned_bytes = 0; return buf_.empty() ? need_more : continue_loop.
- **bool flush(sink, is_truncated)** — Цикл: outcome = need_more; switch phase_: value → step_value(sink, true); invoke → step_invoke; open → step_open; raw → need_more. continue_loop → continue. limit_reached → reset(); return !is_truncated. closed → rem = move(pending_remainder_); reset(); !rem.empty() → sink.emit_remainder(move(rem)); return false. Иначе break.
  - hit_limit = false. phase_ == value → value = buf_; had_explicit_close_tag = false. !close_tag_.empty() → trimmed = py_rstrip(value); trimmed.ends_with(close_tag_) → value = trimmed.substr(0, size − close_tag_.size()); had_explicit_close_tag = true. !param_close.empty() → value.remove_suffix(partial_tag_suffix(value, param_close)). is_truncated && !had_explicit_close_tag → is_streaming_string_ → unwrap && !has_checked_leading_nl_ && value.starts_with('\\n') → remove_prefix(1); !value.empty() && active_call_index_ → out.reserve(value.size() + 8); append_json_escaped(out, value); sink.append_args(*active_call_index_, out). Иначе active_call_index_ → unwrap → value.starts_with('\\n') → remove_prefix(1); args = has_any_param_ ? \",\" : \"{\"; args += json_dumps(Json(param_key_)); args += \":\\\"\"; append_json_escaped(args, value); sink.append_args. Иначе (не truncated) → is_streaming_string_ → unwrap → finish_streaming_string(value, sink); иначе emit_param(unwrap ? unwrap_newlines(value) : value, sink). hit_limit = close_invoke(sink).
  - phase_ == invoke → !is_truncated → hit_limit = close_invoke(sink); иначе active_call_index_ && !has_any_param_ && py_strip(buf_).empty() → sink.append_args(*active_call_index_, \"{}\"); active_call_index_.reset().
  - phase_ == raw → hit_limit = close_raw(buf_, sink) && !is_truncated.
  - phase_ == open → leftover = py_strip(buf_); !leftover.empty() → sink.emit_fallback_content(leftover).
  - reset(); return is_truncated ? false : hit_limit.
- **void open_invoke(name, sink)** — has_any_invoke_ = true; has_any_param_ = false; seen_params_.clear(); active_call_index_.reset(); active_fn_name_.clear(). name.empty() → return. active_fn_name_ = collapse_repeated_invoke_name ? collapse_repeated_tool_name(sink.tools(), name) : name. active_call_index_ = sink.open_call(active_fn_name_).
- **void begin_streaming_string(sink)** — prefix = has_any_param_ ? \",\" : \"{\"; prefix += json_dumps(Json(param_key_)); prefix += \":\\\"\". sink.append_args(*active_call_index_, prefix). has_any_param_ = true; is_streaming_string_ = true; has_checked_leading_nl_ = false.
- **void finish_streaming_string(tail, sink)** — unwrap && tail.ends_with('\\n') → remove_suffix(1). out.reserve(tail.size() + 9); append_json_escaped(out, tail); out.push_back('\"'). sink.append_args(*active_call_index_, out). is_streaming_string_ = is_probing_nullable_string_ = has_checked_leading_nl_ = false; param_is_string_.reset().
- **void emit_param(value, sink)** — is_probing_nullable_string_ = false. !active_call_index_ → return. args = has_any_param_ ? \",\" : \"{\"; args += json_dumps(Json(param_key_)); args += \":\". param_is_string_ && *param_is_string_ → args += json_dumps(Json(string(value))). Иначе force_non_string = param_is_string_ && !*param_is_string_; args += coerce_tool_args(sink.tools(), active_fn_name_, param_key_, value, force_non_string). sink.append_args(*active_call_index_, args). has_any_param_ = true; param_is_string_.reset().
- **bool close_invoke(sink)** — hit_limit = false. active_call_index_ → sink.append_args(*active_call_index_, has_any_param_ ? \"}\" : \"{}\"); hit_limit = sink.finish_call(). active_call_index_.reset(); active_fn_name_.clear(); seen_params_.clear(); has_any_param_ = false. return hit_limit.
- **bool close_raw(body, sink)** — trimmed = py_strip(body). empty → false. parsed = parse_json_tool_call(trimmed, {}, true). !parsed → sink.emit_fallback_content(trimmed); return false. idx = sink.open_call(parsed->name); sink.append_args(idx, parsed->arguments); return sink.finish_call().

### TokenToolParser (chat_tool.cpp)
- **reset()** — phase_ = name; call_id_/fn_name_/args_buf_.clear(); brace_depth_ = 0; json_str_.reset(); is_args_started_ = has_open_brace_ = false.
- **void feed_control(token)** — token == call_id_sep && phase_ == name → fn_name_ = py_strip(fn_name_); call_id_.clear(); phase_ = call_id. Иначе token == args_sep && phase_ ∈ {name, call_id} → fn_name_ = py_strip(fn_name_); call_id_ = py_strip(call_id_); phase_ = args.
- **bool commit_call(sink, hit_limit, is_truncated)** — phase_ != args || fn_name_.empty() → false. trimmed = py_strip(args_buf_). idx = sink.open_call(fn_name_, call_id_). !trimmed.empty() → sink.append_args(idx, trimmed); иначе append_args(idx, \"{}\"). hit_limit = !is_truncated && sink.finish_call(). reset(); phase_ = between_calls. return true.
- **void emit_fallback(sink)** — fallback = fn_name_ + args_buf_. reset(); phase_ = between_calls. !fallback.empty() → sink.emit_fallback_content(fallback).
- **ToolParseResult feed(chunk, sink)** — пусто → {}. phase_ == name → fn_name_.append(chunk); return {}. phase_ == call_id → call_id_.append(chunk); return {}. phase_ == between_calls → rem = lstrip_unicode(chunk); пусто → {}; reset(); return {closed, rem}. Иначе (args): по i: ch = chunk[i]; args_buf_.push_back(ch). json_str_.is_in_string → json_str_.feed(ch); continue. !is_args_started_ → ch ∈ {' ', '\\t', '\\r', '\\n'} → continue; is_args_started_ = true; ch == '{' → has_open_brace_ = true; brace_depth_ = 1; ch == '\"' → json_str_.feed(ch); continue. ch == '\"' → json_str_.feed(ch). Иначе has_open_brace_ && ch == '{' → ++brace_depth_. Иначе has_open_brace_ && ch == '}' → --brace_depth_; == 0 → rest = chunk.substr(i + 1); hit_limit = false; commit_call(sink, hit_limit) → hit_limit → return {limit_reached, {}}; rem = lstrip_unicode(rest); пусто → {}; reset(); return {closed, rem}. Иначе emit_fallback(sink); reset(); return {closed, rest}. return {}.
- **bool flush(sink, is_truncated)** — hit_limit = false. phase_ != between_calls → !commit_call(sink, hit_limit, is_truncated) → emit_fallback(sink). reset(); return is_truncated ? false : hit_limit.

## src/text/chat_tool.h (213 строк)

`#pragma once`. Неймспейс seppia::text::detail. Зависит от text/chat_internal.h.

### struct JsonStringState
- {bool is_in_string = false; bool is_escaped = false}.
- **feed(char)** — is_in_string → is_escaped → сброс; иначе '\\\\' → is_escaped = true; иначе '\"' → is_in_string = false. Иначе '\"' → is_in_string = true.
- **feed(string_view)** — по символам. **reset()** — оба false.

### enum class ToolControlToken : uint8 — {call_id_sep = 0, args_sep}.
### enum class ToolParseStatus : uint8 — {need_more = 0, closed, limit_reached}.
### struct ToolParseResult — {ToolParseStatus status = need_more; string remainder}.

### struct ToolSink
- {StreamDriver* driver = null; vector<Delta>* out = null}.
- int open_call(string_view name, string_view explicit_id = {}) const.
- void append_args(int call_index, string_view args) const.
- bool finish_call() const.
- void emit_fallback_content(string_view fallback) const.
- void emit_remainder(string remainder) const.
- const ordered_json& tools() const noexcept.

### class JsonToolParser
- ctor(string fallback_name, string_view close_tag, bool close_on_complete_object).
- ToolParseResult feed(string_view chunk, const ToolSink&); bool flush(const ToolSink&, bool is_truncated = false); void reset(); bool in_json_string() noexcept → json_str_.is_in_string.
- Приватно: consume_payload; stream_args_object. Поля: fallback_name_; close_tag_; close_on_complete_object_ = false; call_index_ = −1; prefix_buf_; close_hold_; JsonStringState json_str_, close_scan_str_, args_str_; is_prefix_matched_ = defer_to_full_parse_ = args_object_closed_ = has_open_brace_ = false; brace_depth_ = 0; args_brace_depth_ = 0.

### class TagToolParser
- ctor(TagToolSpec, string_view open_tag, string_view close_tag, bool close_on_non_tag_after_invoke).
- feed; flush; reset; in_json_string() → phase_ == raw && is_raw_json_ && raw_json_str_.is_in_string; is_in_param_value() → phase_ == value.
- Приватно enum: Phase {open, invoke, value, raw}; StepOutcome {continue_loop, need_more, closed, limit_reached}; CloseVerdict {no_candidate, need_more, confirm_close, reject_literal}.
- struct ValueScanState — {size_t scanned_bytes = 0, depth_scanned_bytes = 0; int inner_tool_depth = 0, inner_invoke_depth = 0, inner_param_depth = 0, same_line_param_depth = 0; char last_flushed_char = '\\0'; reset(); is_nested() → inner_tool_depth > 0 || inner_invoke_depth > 0}.
- Приватные методы: max_tag_bytes(); step_raw; step_value(sink, is_eof); step_open; step_invoke; update_nesting_depth(scan_limit); flush_streaming_prefix(limit, sink); validate_close_tail(after_close, nested_active, is_eof); validate_invoke_tail(after_invoke, nested_active, is_eof); validate_next_param(after_param_open, param_name, has_string_attr, probe_bytes, nested_active, has_explicit_close, is_eof, tools); classify_value_close(pos, matched_tag, is_eof, tools); open_invoke(name, sink); begin_streaming_string(sink); finish_streaming_string(tail, sink); emit_param(value, sink); close_invoke(sink); close_raw(body, sink).
- Поля: TagToolSpec tag_spec_{}; string_view open_tag_, close_tag_; bool close_on_non_tag_after_invoke_ = false; Phase phase_ = open; string buf_; string param_key_; ValueScanState scan_{}; JsonStringState raw_json_str_{}; bool is_raw_json_ = has_any_invoke_ = has_any_param_ = is_streaming_string_ = is_probing_nullable_string_ = has_checked_leading_nl_ = false; optional<bool> param_is_string_; optional<int> active_call_index_; string active_fn_name_; vector<string> seen_params_; string pending_remainder_.

### class TokenToolParser
- TokenToolParser() = default.
- feed; feed_control(ToolControlToken); flush; reset; in_json_string() → phase_ == args && json_str_.is_in_string.
- Приватно enum Phase {name, call_id, args, between_calls}. commit_call(sink, hit_limit&, is_truncated = false); emit_fallback(sink).
- Поля: Phase phase_ = name; string call_id_, fn_name_, args_buf_; int brace_depth_ = 0; JsonStringState json_str_{}; bool is_args_started_ = has_open_brace_ = false.

### using ToolParser = variant<monostate, JsonToolParser, TagToolParser, TokenToolParser>.

## src/text/grammar.cpp (2735 строк)

Реализация grammar-слоя: xgrammar-компиляция схем, TokenConstraint-реализации (GrammarConstraint, ControlTokenToolConstraint, RecipientToolConstraint, ThinkingGuardConstraint), GrammarCache. Неймспейс seppia::text (+ detail). Зависит от core/{check,log,math,json,perf}.h, text/{limits,channels,unicode}.h, dlpack, xgrammar.

### detail::BacktickToken
- {int32 id = 0; uint8 leading_ticks = 0; bool all_ticks = false}.

### Анонимный неймспейс — константы и хелперы
- k_grammar_cache_max_bytes = limits::k_grammar_cache_max_bytes; k_compiler_shards = 4; k_grammar_compiler_threads = 2; k_max_schema_depth = limits::k_max_grammar_schema_depth; k_max_additional_property_name_chars = limits::k_max_additional_property_name_chars; k_json_object_schema = R"({\"type\":\"object\"})"; k_leading_ws_regex = R"([ \n\r\t]{0,4})".
- **build_kmp_lps(pattern)** — классический KMP lps-массив.
- **advance_kmp(pattern, lps, pos, tok)** — while pos > 0 && tok != pattern[pos] → pos = lps[pos−1]. tok == pattern[pos] → ++pos. return pos.
- **struct PrefillTriggerMatch** — {bool is_matched = false; size_t tail_pos = 0}.
- **scan_prefill_trigger(prefill, pattern, lps)** — pattern.empty() → {true, 0}. pos = 0; по tok: pos = advance_kmp; pos == pattern.size() → {true, 0}. return {false, pos}.
- **contains_subsequence(haystack, needle)** — needle.empty() || > haystack → false. std::search != end.
- **ends_inside_think(prefill_ids, open_tok, close_tok)** — с конца: close_tok → false; open_tok → true. Иначе false.
- **is_object_schema(node)** — type string → == \"object\". type array → любой elem == \"object\". Иначе contains properties || additionalProperties || unevaluatedProperties.
- **allows_unbounded_additional_properties(node, strict)** — additionalProperties: boolean → оно; иначе is_object. Иначе unevaluatedProperties аналогично. Иначе !strict.
- **normalize_schema_node(node, strict, depth)** — depth > k_max_schema_depth → GrammarError(\"invalid response_format json_schema: maximum nesting depth exceeded\"). !is_object → return. strict → properties object empty && !additionalProperties && !unevaluatedProperties → node[\"additionalProperties\"] = true. is_object_schema && !propertyNames && !patternProperties && allows_unbounded → max_key_chars = k_max_additional_property_name_chars; по props keys → max(len); по required array strings → max(len); node[\"propertyNames\"] = {maxLength: max_key_chars}. Рекурсия: map-ключи {properties, $defs, definitions, patternProperties} → по значениям normalize(depth+1). obj-ключи {additionalProperties, unevaluatedProperties, items, not, if, then, else} → normalize. arr-ключи {anyOf, oneOf, allOf, prefixItems} → по элементам normalize.
- **prepare_schema_json(raw_schema, strict)** — parsed = parse::json_checked<ordered_json>(raw_schema) catch → GrammarError(\"invalid response_format json_schema: \" + what). !is_object → strict ? GrammarError(\"root schema must be an object\") : raw_schema. normalize_schema_node(parsed, strict, 0). return parsed.dump().
- **contains_token(ids, target)** — std::find != end.
- **set_allowed_tokens(dst_words, word_count, allowed)** — memset 0; по id: id ≥ 0 && (id >> 5) < word_count → dst_words[id >> 5] |= 1 << (id & 31).
- **add_allowed_token(dst_words, word_count, id)** — то же для одного id.
- **clear_allowed_tokens(dst_words, word_count, disallowed)** — &= ~(1 << (id & 31)).
- **set_all_valid_tokens(dst_words, word_count, vocab_size)** — memset 0; vocab_size ≤ 0 → return. full_words = min(word_count, vocab_size >> 5); memset 0xFF. rem_bits = vocab_size & 31; rem_bits > 0 && full_words < word_count → dst_words[full_words] = (1 << rem_bits) − 1.
- **fill_matcher_bitmask(matcher, vocab_size, bitmask_words, dst_words, word_count, materialize_all)** — DLTensor{data = dst_words, device = kDLCPU, ndim = 1, dtype = GetBitmaskDLType(), shape = {bitmask_words}}. has_mask = matcher.FillNextTokenBitmask(&tensor). materialize_all || word_count > bitmask_words → !has_mask → memset 0xFF (bitmask_words слов) + rem = vocab_size & 31 → dst_words[bitmask_words − 1] = (1 << rem) − 1. word_count > bitmask_words → memset нули остальных слов. return true. Иначе return has_mask.
- **escape_ebnf_literal(s)** — '\"' + по символам: '\\\\' или '\"' → префикс '\\\\'; + '\"'.
- **struct ToolEntry** — {string name; ordered_json parameters}.
- **select_allowed_tools(choice, tools)** — !tools.is_array() → {}. По t: !is_object → skip. fn = t.find(\"function\"); obj = fn object ? &*fn : &t. name_it = obj->find(\"name\"); не string → skip. name пуст → skip. choice.kind == named && name != choice.function_name → skip. choice.kind == allowed_tools && name ∉ allowed_names → skip. params = obj->find(\"parameters\") object ? оно : object(). out.push_back(ToolEntry{name, params}).
- **escape_ebnf_char_class_cp(cp)** — size == 1: ch ∈ {\\\\, ], ^, −, $, ., *, +, ?, (, ), [, {, }, |, /} → '\\\\' + ch. '\\n' → \"\\\\n\"; '\\r' → \"\\\\r\"; '\\t' → \"\\\\t\"; '\\0' → \"\\\\x00\". Иначе сам символ. Иначе string(cp).
- **build_not_containing_rule(stop, rule_name)** — cps = codepoints stop. пусто → rule_name + \" ::= [^\\\\x00]*\\n\". n == 1 → \" ::= [^\" + escape(cps[0]) + \"]*\\n\". Иначе KMP lps по cps; kmp_next(state, ch). rules = pfx + \" ::= \" + pfx + \"_0\\n\"; pfx_0 ::= [^cps[0]]* (\"\" | escape(cps[0]) + \" \" + pfx_1). По q ∈ [1, n): transitions/excluded; excluded = {cps[q]}; q+1 < n → (cps[q], q+1). f = lps[q−1]; цикл: cand = cps[f]; cand ∉ excluded → ns = kmp_next(q, cand); ns > 0 → excluded.push(cand); ns < n → transitions (cand, ns). f == 0 → break; f = lps[f−1]. cls = concat escape(excluded). pfx_q ::= \"\" | [^cls] pfx_0 | transitions. return rules.
- **enum class TagWrapMode : uint8** — {none, both, close_only}.
- **build_tag_tool_ebnf(tools, spec, wrap_mode, parallel_tool_calls)** — !ts.active() → GrammarError(\"inline tag tool_choice requires active TagToolSpec on ChatDialect\"). ebnf: both → parallel: \"root ::= block (ws block)* ws\\nblock ::= ws <tool_open> ws invoke (ws invoke)* ws <tool_close>\\n\"; иначе \"root ::= ws <tool_open> ws invoke ws <tool_close> ws\\n\". close_only → parallel: \"root ::= ws invoke (ws invoke)* ws <tool_close>\\n\"; иначе \"root ::= ws invoke ws <tool_close>\\n\". Иначе (none) → parallel: \"root ::= ws invoke (ws invoke)* ws\\n\"; иначе \"root ::= ws invoke ws\\n\". invoke ::= <invoke_open> fn_name <invoke_name_close> \"\\n\" param* <invoke_close>. fn_name ::= имена через \" | \". has_typed_attrs = !param_string_true_attr.empty() || !param_string_false_attr.empty(). wrap_param_nl = unwrap_param_newlines && !has_typed_attrs. val_body = wrap_param_nl ? \" \\\"\\\\n\\\" param_val \\\"\\\\n\\\" \" : \" param_val \". typed → param ::= <param_open> param_name param_attr <param_name_close> val_body <param_close> \"\\n\"; param_attr ::= \"\" | true_attr | false_attr. Иначе param ::= <param_open> param_name <param_name_close> val_body <param_close> \"\\n\". param_name ::= [A-Za-z0-9_.-]+. param_val = build_not_containing_rule(param_close, \"param_val\"). ws ::= [ \\n\\r\\t]{0,4}.
- **normalize_tool_args_schema(tool)** — args_schema = tool.parameters; !is_object || empty → {\"type\": \"object\"}. Иначе !contains(\"type\") → [\"type\"] = \"object\". normalize_schema_node(args_schema, false, 0). return.
- **build_json_tool_schema(tool)** — {\"type\": \"object\", \"properties\": {\"name\": {\"const\": tool.name}, \"args\": normalize_tool_args_schema(tool)}, \"required\": [\"name\", \"args\"], \"additionalProperties\": false}.dump().
- **build_args_only_schema(tool)** — normalize_tool_args_schema(tool).dump().
- **build_fn_name_ebnf(tools)** — \"root ::= \" + имена через \" | \" + \"\\n\".
- k_call_id_ebnf = \"root ::= [A-Za-z0-9_-]{1,64}\\n\"; k_alnum9_call_id_ebnf = \"root ::= [A-Za-z0-9]{9}\\n\".
- **lstrip_ascii_spaces_view(s)** — remove_prefix пока front == ' '.
- **build_recipient_header_ebnf(tools, spec, tool_text_channel, include_thinking, include_tool_text, allow_role_prefix)** — full_pfx = spec.recipient_prefix; bare_pfx = lstrip(full_pfx). prefixes: allow_role_prefix → full_pfx.empty() ? \"assistant\" : \"assistant\" + full_pfx. !full_pfx.empty() → full_pfx. !bare_pfx.empty() && bare_pfx != full_pfx → bare_pfx. prefixes пуст → \"\". is_reserved(name) — пусто || == spec.text_channel || == tool_text_channel || == spec.thinking_channel. recipients: add_unique. include_thinking && !spec.thinking_channel.empty() → thinking_channel. include_tool_text && !tool_text_channel.empty() → tool_text_channel. По tool: !is_reserved(name) → name; name без '.' → \"functions.\" + name. !is_reserved(\"tool\") → \"tool\". !is_reserved(\"tools\") → \"tools\". ebnf = \"root ::= pfx recipient\\npfx ::= \" + prefixes + \"\\nrecipient ::= \" + recipients + \"\\n\".
- **is_ascii_whitespace_only(sv)** — пусто → false. По ch: не ∈ {' ', '\\t', '\\r', '\\n'} → false. true.

### struct ConstraintConfig
- {int vocab_size = 0; vector<int32> trigger_sequence; size_t initial_trigger_pos = 0; vector<int32> alt_trigger_sequence; size_t initial_alt_trigger_pos = 0; bool start_active = true; vector<int32> prefix_tokens; optional<int32> soft_stop_token; vector<int32> hard_stop_ids; vector<int32> ws_token_ids; vector<detail::BacktickToken> bt_tokens; optional<vector<int>> override_stop_tokens; bool force_hard_stop_after_soft = true; bool loop_after_soft_stop = false; bool reset_to_dormant_after_soft = false; bool gate_trigger_on_think = false; bool initial_in_think = false; bool allow_think_turn = false; bool allow_optional_think = false; bool mask_hard_stops_while_dormant = false; bool allow_ws_before_prefix = false; const Tokenizer* tokenizer = null; int32 turn_open_token = −1; int32 think_open_token = −1; int32 think_close_token = −1; int32 tool_channel_token = −1}.

### class GrammarConstraint : public TokenConstraint
- **ctor(CompiledGrammar, ConstraintConfig)** — matcher_(compiled, cfg.override_stop_tokens); vocab_size_; bitmask_words_ = GetBitmaskSize(vocab_size); trigger_sequence_; trigger_lps_ = build_kmp_lps; trigger_pos_ = cfg.initial_trigger_pos; alt_trigger_* аналогично; prefix_tokens_; soft_stop_token_; hard_stop_ids_; ws_token_ids_; bt_tokens_; force_hard_stop_after_soft_; loop_after_soft_stop_; reset_to_dormant_after_soft_; gate_trigger_on_think_; in_think_ = cfg.initial_in_think; mask_hard_stops_while_dormant_; allow_ws_before_prefix_; tokenizer_; turn_open_token_; think_open_token_; think_close_token_; tool_channel_token_. phase_: allow_think_turn → choose_turn_open; allow_optional_think && think_open_token_ ≥ 0 → optional_think; !start_active → dormant; !prefix_tokens_.empty() → forcing_prefix; иначе active.
- **is_active()** — dormant && mask_hard_stops_while_dormant_ && !hard_stop_ids_.empty() → true. Иначе phase_ ∈ {choose_turn_open, choose_turn_channel, optional_think, probing_think_close, forcing_prefix, active, between_calls, forcing_stop}.
- **may_activate_mid_round()** — phase_ ∈ {dormant, optional_think, probing_think_close}.
- **fill_bitmask(dst_words, word_count)** — SEPPIA_CHECK(dst_words && word_count ≥ bitmask_words_). phase_ == done → false. dormant → !mask_hard_stops || hard_stop_ids_.empty() → false; set_all_valid_tokens; clear_allowed_tokens(hard_stop_ids_); true. choose_turn_open → allowed = {turn_open_token_}; true. choose_turn_channel → allowed = {think_open_token_, tool_channel_token_}; true. optional_think → !prefix_tokens_.empty() → allowed = {think_open_token_, prefix_tokens_[0]}; true. matcher_.IsTerminated() → false. fill_matcher_bitmask(materialize_all = true); add_allowed_token(think_open_token_); true. probing_think_close → probe_consumed_tick_ → memset 0; иначе !prefix_tokens_.empty() → memset 0 + add prefix_tokens_[0] + allow_ws_before_prefix_ → add ws_token_ids_; иначе !matcher_.IsTerminated() → fill_matcher_bitmask(true); иначе memset 0. По bt_tokens_: bt.leading_ticks == probe_ticks_remaining_ || (bt.all_ticks && bt.leading_ticks < probe_ticks_remaining_) → add_allowed_token(bt.id). true. forcing_prefix → prefix_pos_ == 0 && allow_ws_before_prefix_ && ws_before_prefix_count_ < 4 && !ws_token_ids_.empty() → memset 0 + prefix_tokens_[0] + ws_token_ids_; true. Иначе allowed = {prefix_tokens_[prefix_pos_]}; true. between_calls → memset 0 + hard_stop_ids_ + prefix_tokens_[0] + ws_token_ids_; true. forcing_stop → allowed = hard_stop_ids_; true. matcher_.IsTerminated() → false. fill_matcher_bitmask(false).
- **try_accept(token)** — choose_turn_open: token != turn_open_token_ → false. history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false, in_think_, −1}); phase_ = choose_turn_channel; true. choose_turn_channel: token == tool_channel_token_ → push Step; phase_ = active; true. token == think_open_token_ → push Step; trigger_pos_ = alt_trigger_pos_ = 0; phase_ = dormant; true. Иначе false. optional_think: token == think_open_token_ → push; trigger_pos_ = alt = 0; phase_ = dormant; true. !prefix_tokens_.empty(): token != prefix_tokens_[0] → false; push; prefix_pos_ = 1; phase_ = prefix_pos_ ≥ size ? active : forcing_prefix; true. matcher_.IsTerminated() || !AcceptToken(token) → false. push Step{..., matcher_advanced = true, ...}; IsTerminated → on_matcher_terminated(token); иначе phase_ = active; true. probing_think_close: prev_bt/prev_probe/prev_consumed = текущие. tokenizer_ && !is_special(token) && !is_added(token) → bytes = token_bytes_view(token); ticks =leading '`' count; ticks == prev_probe → push Step(с prev_bt и т.д.); think_bt_.advance(bytes); probe_ticks_remaining_ = 0; probe_consumed_tick_ = false; phase_ = dormant; true. ticks > 0 && bytes.size() == ticks && ticks < prev_probe → push; think_bt_.advance; probe_ticks_remaining_ = prev_probe − ticks; probe_consumed_tick_ = true; true. probe_consumed_tick_ → false. !prefix_tokens_.empty() → allow_ws_before_prefix_ && binary_search(ws_token_ids_, token) → push(с prev_bt); think_bt_.reset(); probe = 0; prefix_pos_ = 0; ws_before_prefix_count_ = 1; phase_ = forcing_prefix; true. token != prefix_tokens_[0] → false. push; think_bt_.reset(); probe = 0; ws_before_prefix_count_ = 0; prefix_pos_ = 1; phase_ = active/forcing_prefix; true. Иначе: snap_idx = −1; matcher_.IsTerminated() → snap_idx = snapshots_.size(); snapshots_.push_back(Fork()); matcher_.Reset(). !AcceptToken(token) → snap_idx ≥ 0 → matcher_ = move(snapshots_.back()); pop_back; false. push Step{..., snap_idx, prev_bt, ws_before_prefix_count_, prev_probe, prev_consumed}; think_bt_.reset(); probe = 0; ws_before_prefix_count_ = 0. IsTerminated → on_matcher_terminated; иначе phase_ = active; true.
  - dormant: mask_hard_stops_while_dormant_ && contains_token(hard_stop_ids_, token) → false. prev_bt = think_bt_. is_waiting_think_close = think_close_token_ ≥ 0 && (in_think_ || (trigger_sequence_.size() == 1 && trigger_sequence_[0] == think_close_token_)). gate_trigger_on_think_ → think_open_token_ ≥ 0 && token == think_open_token_ → push Step; in_think_ = true; think_bt_.reset(); trigger_pos_ = alt = 0; true. think_close_token_ ≥ 0 && token == think_close_token_ → push; !think_bt_.in_code_span_before_non_tick() → in_think_ = false; think_bt_.reset(); иначе tokenizer_ → think_bt_.advance(token_bytes_view(token)); trigger_pos_ = alt = 0; true. in_think_ → tokenizer_ && !is_special → think_bt_.advance; push Step; true.
  - (reset_to_dormant_after_soft_ || gate_trigger_on_think_) && contains_token(hard_stop_ids_, token) → push; phase_ = done; true.
  - is_waiting_think_close && !gate_trigger_on_think_ → token == think_close_token_ && tokenizer_ → open_ticks = think_bt_.open_inline_ticks_at_end(); open_ticks > 0 → push Step(Phase::dormant, ..., probe-полями); think_bt_.advance(token_bytes_view(think_close_token_)); phase_ = probing_think_close; probe_ticks_remaining_ = open_ticks; probe_consumed_tick_ = false; true. token != think_close_token_ && tokenizer_ && !is_special → think_bt_.advance(token_bytes_view(token)).
  - prev_trig/prev_alt = trigger_pos_/alt_trigger_pos_. triggered = false. !trigger_sequence_.empty() → trigger_pos_ = advance_kmp(...); == size → triggered. !alt_trigger_sequence_.empty() → alt_trigger_pos_ = advance_kmp(...); == size → triggered. snap_idx = −1; prev_ws = ws_before_prefix_count_. triggered → matcher_.IsTerminated() → snap_idx = snapshots_.size(); push Fork(); Reset(). trigger_pos_ = alt = prefix_pos_ = ws_before_prefix_count_ = 0; think_bt_.reset(); phase_ = prefix_tokens_.empty() ? active : forcing_prefix. push Step{Phase::dormant, prefix_pos_, prev_trig, prev_alt, false, in_think_, snap_idx, prev_bt, prev_ws}. return true.
  - forcing_prefix: prefix_pos_ == 0 && allow_ws_before_prefix_ && ws_before_prefix_count_ < 4 && binary_search(ws_token_ids_, token) → push Step; ++ws_before_prefix_count_; true. token != prefix_tokens_[prefix_pos_] → false. push; ++prefix_pos_; prefix_pos_ ≥ size → phase_ = active; true.
  - active: matcher_.IsTerminated() || !AcceptToken(token) → false. push Step{..., matcher_advanced = true, ...}. IsTerminated → on_matcher_terminated(token). true.
  - between_calls: contains_token(hard_stop_ids_, token) → push; phase_ = done; true. !prefix_tokens_.empty() && token == prefix_tokens_[0] → snap_idx = snapshots_.size(); push Fork(); Reset(); push Step{..., snap_idx}; prefix_pos_ = 1; phase_ = active/forcing_prefix; true. binary_search(ws_token_ids_, token) → push; true. Иначе false.
  - forcing_stop: !contains_token(hard_stop_ids_, token) → false. push; phase_ = done; true.
  - Иначе false.
- **accept(token)** — ok = try_accept; SEPPIA_CHECK(ok, \"grammar: accepted token violates active constraint\").
- **checkpoint()** → history_.size(). **rollback_to(mark)** — SEPPIA_CHECK(mark ∈ [0, cur]). Цикл i от cur−1 вниз до mark: s = history_[i]. s.snapshot_idx ≥ 0 → SEPPIA_CHECK < snapshots_.size(); matcher_ = move(snapshots_[snapshot_idx]); snapshots_.erase(begin + idx, end). Иначе s.matcher_advanced → matcher_.Rollback(1). phase_/prefix_pos_/trigger_pos_/alt_trigger_pos_/in_think_/think_bt_/ws_before_prefix_count_/probe_ticks_remaining_/probe_consumed_tick_ из s. history_.resize(mark).
- Приватно enum Phase {choose_turn_open, choose_turn_channel, optional_think, dormant, probing_think_close, forcing_prefix, active, between_calls, forcing_stop, done}. struct Step {prev_phase = dormant; prev_prefix_pos = 0; prev_trigger_pos = 0; prev_alt_trigger_pos = 0; matcher_advanced = false; prev_in_think = false; snapshot_idx = −1; prev_think_bt{}; prev_ws_before_prefix_count = 0; prev_probe_ticks_remaining = 0; prev_probe_consumed_tick = false}.
- **on_matcher_terminated(token)** — hit_soft = (!soft_stop_token_.has_value() && !contains_token(hard_stop_ids_, token)) || (soft_stop_token_.has_value() && token == *soft_stop_token_). reset_to_dormant_after_soft_ && hit_soft → phase_ = dormant. Иначе loop_after_soft_stop_ && soft_stop_token_.has_value() && token == *soft_stop_token_ && !prefix_tokens_.empty() → between_calls. Иначе force_hard_stop_after_soft_ && hit_soft && !hard_stop_ids_.empty() → forcing_stop. Иначе done.
- Поля: matcher_; vocab_size_; bitmask_words_; trigger_sequence_; trigger_lps_; trigger_pos_; alt_trigger_sequence_; alt_trigger_lps_; alt_trigger_pos_; prefix_tokens_; prefix_pos_; soft_stop_token_; hard_stop_ids_; ws_token_ids_; bt_tokens_; force_hard_stop_after_soft_ = true; loop_after_soft_stop_ = false; reset_to_dormant_after_soft_ = false; gate_trigger_on_think_ = false; in_think_ = false; mask_hard_stops_while_dormant_ = false; allow_ws_before_prefix_ = false; tokenizer_; turn_open_token_/think_open_token_/think_close_token_/tool_channel_token_ = −1; phase_ = dormant; think_bt_{}; ws_before_prefix_count_ = 0; probe_ticks_remaining_ = 0; probe_consumed_tick_ = false; history_; snapshots_.

### class ControlTokenToolConstraint : public TokenConstraint
- **struct Config** — {int vocab_size = 0; const Tokenizer* tokenizer = null; vector<string> tool_names; int32 tool_open_token = −1; int32 tool_args_token = −1; optional<int32> tool_call_id_token; vector<int32> hard_stop_ids; vector<int32> ws_token_ids; bool parallel_tool_calls = true; bool allow_optional_think = false; bool start_dormant = false; bool auto_mode = false; bool initial_in_think = false; int32 think_open_token = −1; int32 think_close_token = −1}.
- **ctor(fn_name_compiled, call_id_compiled, args_compiled, cfg)** — fn_name_matcher_; call_id_matcher_; vocab_size_; bitmask_words_; tokenizer_; tool_names_; tool_open_token_; tool_args_token_; tool_call_id_token_; hard_stop_ids_; ws_token_ids_; parallel_tool_calls_; auto_mode_; in_think_ = cfg.initial_in_think; think_open_token_; think_close_token_. args_matchers_.reserve; по cg → emplace_back. auto_mode_ → phase_ = dormant. Иначе allow_optional_think && think_open ≥ 0 && think_close ≥ 0 → optional_think. Иначе start_dormant && think_close ≥ 0 → dormant. Иначе tool_open.
- **is_active()** — dormant && !auto_mode_ && !hard_stop_ids_.empty() → true. Иначе phase_ != dormant && phase_ != done.
- **may_activate_mid_round()** — phase_ ∈ {dormant, optional_think}.
- **pending_forced_tokens()** — phase_ == tool_open && tool_open_token_ ≥ 0 → span(&tool_open_token_, 1). Иначе {}.
- **fill_bitmask** — done → false. dormant → auto_mode_ || hard_stop_ids_.empty() → false; set_all_valid_tokens; clear_allowed_tokens(hard_stop_ids_); true. optional_think → allowed = {think_open_token_, tool_open_token_}; true. tool_open → allowed = {tool_open_token_}; true. fn_name → fn_name_matcher_.IsTerminated() → memset 0; иначе fill_matcher_bitmask(true). clear_allowed_tokens(hard_stop_ids_). IsCompleted() && find_tool_index(fn_name_buf_) ≥ 0 → add tool_args_token_ + tool_call_id_token_ (если есть). true. call_id → аналогично (IsCompleted → add tool_args_token_). args → SEPPIA_CHECK(active_tool_idx_ валиден); am = args_matchers_[active_tool_idx_]; IsTerminated → memset 0; иначе fill(true). IsCompleted → add_post_call_tokens; иначе clear_allowed_tokens(hard_stop_ids_). true. Иначе memset 0 + add_post_call_tokens; true.
- **try_accept(token)** — optional_think: think_open → push Step; dormant; true. tool_open → push; fn_name; true. Иначе false. dormant: !auto_mode_ && contains_token(hard_stop_ids_, token) → false. push Step. auto_mode_ → think_open ≥ 0 && token == think_open → in_think_ = true; think_close ≥ 0 && token == think_close → in_think_ = false; contains_token(hard_stop) → done; !in_think_ && token == tool_open → fn_name. Иначе token == think_close → tool_open. true. tool_open: token != tool_open_token_ → false. push; fn_name; true. fn_name: contains_token(hard_stop) → false. fn_name_matcher_.IsCompleted() → idx = find_tool_index(fn_name_buf_); idx ≥ 0 && tool_call_id_token_ && token == *tool_call_id_token_ → push; active_tool_idx_ = idx; call_id; true. idx ≥ 0 && token == tool_args_token_ → push; active_tool_idx_ = idx; args; true. fn_name_matcher_.IsTerminated() || !AcceptToken(token) → false. fn_name_buf_.append(token_bytes_view(token)); push Step{prev_len, MatcherKind::fn_name}; true. call_id: contains_token(hard_stop) → false. call_id_matcher_.IsCompleted() && token == tool_args_token_ → push; args; true. IsTerminated || !AcceptToken → false. push Step{MatcherKind::call_id}; true. args: am = args_matchers_[active_tool_idx_]. am.IsCompleted() → contains_token(hard_stop) → push; done; true. parallel_tool_calls_ && token == tool_open_token_ → snap_idx = save_call_snapshot(); push Step{snap_idx}; reset_for_next_call(); true. parallel_tool_calls_ && is_ws_token(token) → push; between_calls; true. contains_token(hard_stop) || am.IsTerminated() || !am.AcceptToken(token) → false. push Step{MatcherKind::args}; true. between_calls: contains_token(hard_stop) → push; done; true. parallel && tool_open → save_call_snapshot(); push; reset_for_next_call(); true. parallel && is_ws_token → push; true. Иначе false.
- **accept** — SEPPIA_CHECK(ok, \"grammar: accepted token violates active tool constraint\"). **checkpoint** → history_.size(). **rollback_to(mark)** — цикл: s.snapshot_idx ≥ 0 → restore_call_snapshot; MatcherKind::fn_name → fn_name_matcher_.Rollback(1) + fn_name_buf_.resize(prev_fn_name_len); call_id → call_id_matcher_.Rollback(1); args → args_matchers_[prev_tool_idx].Rollback(1). phase_/active_tool_idx_/in_think_ из s. history_.resize(mark).
- Приватно enum Phase {optional_think, dormant, tool_open, fn_name, call_id, args, between_calls, done}; MatcherKind {none, fn_name, call_id, args}; Step {prev_phase = tool_open; prev_tool_idx = −1; prev_fn_name_len = 0; matcher_kind = none; prev_in_think = false; snapshot_idx = −1}; CallSnapshot {fn_name_buf; tool_idx = −1; fn_name_matcher{NullObj}; call_id_matcher{NullObj}; optional<GrammarMatcher> args_matcher}.
- **find_tool_index(name)** — линейный поиск по tool_names_; −1.
- **is_ws_token(token)** — binary_search(ws_token_ids_).
- **add_post_call_tokens** — hard_stop_ids_; parallel_tool_calls_ → tool_open_token_ + ws_token_ids_.
- **save_call_snapshot()** — am = active_tool_idx_ валиден ? emplace(args_matchers_[idx].Fork()) : nullopt. snapshots_.push_back(CallSnapshot{fn_name_buf_, active_tool_idx_, fn_name_matcher_.Fork(), call_id_matcher_.Fork(), move(am)}). return size − 1.
- **reset_for_next_call()** — fn_name_matcher_.Reset(); call_id_matcher_.Reset(); args_matchers_[active_tool_idx_].Reset() (валиден); fn_name_buf_.clear(); active_tool_idx_ = −1; phase_ = fn_name.
- **restore_call_snapshot(idx)** — SEPPIA_CHECK валиден. snap = snapshots_[idx]. fn_name_buf_ = move; fn_name_matcher_ = move; call_id_matcher_ = move; snap.args_matcher.has_value() && tool_idx валиден → args_matchers_[tool_idx] = move(*args_matcher). snapshots_.resize(idx).
- Поля: fn_name_matcher_; call_id_matcher_; args_matchers_; vocab_size_; bitmask_words_; tokenizer_; tool_names_; tool_open_token_/tool_args_token_ = −1; tool_call_id_token_; hard_stop_ids_; ws_token_ids_; parallel_tool_calls_ = true; auto_mode_ = false; in_think_ = false; think_open_token_/think_close_token_ = −1; phase_ = tool_open; active_tool_idx_ = −1; fn_name_buf_; history_; snapshots_.

### class RecipientToolConstraint : public TokenConstraint
- **struct Config** — {int vocab_size = 0; const Tokenizer* tokenizer = null; int32 message_sep_token = −1; optional<int32> turn_open_token; optional<int32> soft_stop_token; vector<int32> hard_stop_ids; string_view recipient_prefix; string_view thinking_channel; string_view tool_text_channel; vector<string> tool_names; bool enable_thinking = false; bool parallel_tool_calls = true; bool allow_bare_recipient_switch = false}.
- **ctor(initial_header, post_think_start_header, post_think_bare_header, post_start_header, bare_tool_header, any_body, per_tool_body, cfg, prefill_ids)** — header_matchers_ = {5 matchers из 5 скомпилированных}; any_body_matcher_; поля cfg. per_tool_body_matchers_ из per_tool_body. !prefill_ids.empty() && prefill_ids.back() == message_sep_token_ → prefill_text = decode_lossy(prefill[0..size−1)). enable_thinking_ && is_thinking_header(prefill_text) → thinking_body. Иначе is_tool_text_header → commentary_body. Иначе active_tool_idx_ = resolve_tool_index(extract_header_recipient(prefill_text)); tool_body. Иначе initial_header.
- **is_active()** → phase_ != done. **may_activate_mid_round()** → false.
- **fill_bitmask** — done → false. hdr_idx = header_phase_index(phase_) ≥ 0 → fill_header_bitmask(header_matchers_[hdr_idx]). thinking_body/commentary_body → set_all_valid_tokens; clear hard_stop_ids_; message_sep_token_ ≥ 0 → clear {message_sep_token_}; true. after_think_eom/after_commentary_eom/after_tool_eom → bare_matcher = header_matchers_[phase_ == after_think_eom ? k_hdr_post_think_bare : k_hdr_bare_tool]. allow_bare_recipient_switch_ && !IsTerminated → fill_matcher_bitmask(true) + clear_control_tokens; иначе memset 0. after_tool_eom → add hard_stop_ids_. turn_open_token_ → add. true. tool_body → body = active_body_matcher(); IsTerminated → memset 0; иначе fill(true). clear_control_tokens. IsCompleted → add hard_stop_ids_ + soft_stop_token_; true. Иначе set_allowed_tokens(hard_stop_ids_); true.
- **try_accept(token)** — hdr_idx ≥ 0 → allow_think = hdr_idx == k_hdr_initial && enable_thinking_; allow_tool_text = (hdr_idx ∈ {k_hdr_initial, k_hdr_post_think_start, k_hdr_post_think_bare}) && !tool_text_channel_.empty(); return accept_header_token(hdr_idx, token, allow_think, allow_tool_text).
  - thinking_body/commentary_body → contains_token(hard_stop) || token == message_sep_token_ → false. is_thinking = phase_ == thinking_body. soft_stop_token_ && token == *soft_stop → push Step{k_rollback_none, save_snapshot()}; header_buf_.clear(); phase_ = is_thinking ? after_think_eom : after_commentary_eom; true. turn_open_token_ && token == *turn_open → push; header_buf_.clear(); phase_ = is_thinking ? post_think_start_header : post_start_header; true. push Step{prev_phase, header_buf_.size(), k_rollback_none, −1, active_tool_idx_}; true.
  - after_think_eom/after_commentary_eom/after_tool_eom → after_tool_eom && contains_token(hard_stop) → push; done; true. from_think = phase_ == after_think_eom. turn_open_token_ && token == *turn_open → push; phase_ = from_think ? post_think_start_header : post_start_header; true. bare_idx = from_think ? k_hdr_post_think_bare : k_hdr_bare_tool. allow_bare_recipient_switch_ && !is_blocked_special(token) && !bare_matcher.IsTerminated() && bare_matcher.AcceptToken(token) → prev_len = header_buf_.size(); header_buf_.append(token_bytes_view(token)); push Step{prev_len, bare_idx}; phase_ = from_think ? post_think_bare_header : bare_tool_header; true. Иначе false.
  - tool_body → body = active_body_matcher(). body.IsCompleted() → contains_token(hard_stop) → push; done; true. soft_stop_token_ && token == *soft_stop → parallel_tool_calls_ → push Step{save_snapshot()}; header_matchers_[k_hdr_post_start].Reset(); header_matchers_[k_hdr_bare_tool].Reset(); body.Reset(); active_tool_idx_ = −1; header_buf_.clear(); phase_ = after_tool_eom. Иначе push; forcing_stop. true. is_blocked_special(token) || body.IsTerminated() || !body.AcceptToken(token) → false. push Step{k_rollback_body}; true.
  - forcing_stop → !contains_token(hard_stop) → false. push; done; true. Иначе false.
- **accept/accept** SEPPIA_CHECK \"grammar: accepted token violates active recipient tool constraint\". **checkpoint/rollback_to** — цикл: s.snapshot_idx ≥ 0 → restore_snapshot; s.rollback_kind ≥ 0 → header_matchers_[rollback_kind].Rollback(1) + header_buf_.resize(prev_header_len); rollback_kind == k_rollback_body → per_tool_body_matchers_[prev_active_tool_idx].Rollback(1) (валиден) иначе any_body_matcher_.Rollback(1). phase_/active_tool_idx_ из s. history_.resize(mark).
- Приватно: k_hdr_initial = 0, k_hdr_post_think_start = 1, k_hdr_post_think_bare = 2, k_hdr_post_start = 3, k_hdr_bare_tool = 4; k_rollback_none = −1; k_rollback_body = −2. Phase {initial_header = 0, post_think_start_header = 1, post_think_bare_header = 2, post_start_header = 3, bare_tool_header = 4, thinking_body, after_think_eom, commentary_body, after_commentary_eom, tool_body, forcing_stop, done}. **header_phase_index(p)** — idx ≤ k_hdr_bare_tool ? idx : −1. Step {prev_phase = initial_header; prev_header_len = 0; rollback_kind = k_rollback_none; snapshot_idx = −1; prev_active_tool_idx = −1}. Snapshot {header_buf; array<GrammarMatcher, 4> post_headers{NullObj ×4}; saved_tool_idx = −1; saved_body_matcher{NullObj}}.
- **active_body_matcher()** — active_tool_idx_ в [0, per_tool_body_matchers_.size()) → per_tool_body_matchers_[idx]; иначе any_body_matcher_.
- **is_blocked_special(token)** — is_special || token == message_sep_token_ || (turn_open_token_ && token == *turn_open_token_) || (soft_stop_token_ && token == *soft_stop_token_) || contains_token(hard_stop_ids_, token).
- **clear_control_tokens** — clear hard_stop_ids_; soft_stop_token_ → clear {soft}; turn_open_token_ → clear {turn_open}; message_sep_token_ ≥ 0 → clear {message_sep}.
- **fill_header_bitmask(matcher, dst, word_count)** — IsTerminated → memset 0; иначе fill_matcher_bitmask(true). clear_control_tokens. IsCompleted → add_allowed_token(message_sep_token_). return true.
- **accept_header_token(hdr_idx, token, allow_thinking_target, allow_tool_text_target)** — matcher = header_matchers_[hdr_idx]. token == message_sep_token_ → !matcher.IsCompleted() → false. push Step{phase_, header_buf_.size(), k_rollback_none, −1, active_tool_idx_}. allow_thinking_target && is_thinking_header(header_buf_) → thinking_body. Иначе allow_tool_text_target && is_tool_text_header → commentary_body. Иначе active_tool_idx_ = resolve_tool_index(extract_header_recipient(header_buf_)); tool_body. return true. is_blocked_special(token) || matcher.IsTerminated() || !matcher.AcceptToken(token) → false. prev_len = header_buf_.size(); header_buf_.append(token_bytes_view(token)); push Step{phase_, prev_len, hdr_idx, −1, active_tool_idx_}; return true.
- **extract_header_recipient(buf)** → text::extract_recipient(buf, recipient_prefix_).
- **resolve_tool_index(rec)** — линейно по tool_names_. Иначе rec.starts_with(\"functions.\") → stripped = rec.substr(10); линейно. Иначе −1.
- **is_thinking_header(buf)** — !thinking_channel_.empty() && extract == thinking_channel_. **is_tool_text_header** — аналогично tool_text_channel_.
- **save_snapshot()** — idx = snapshots_.size(). push Snapshot{header_buf_, {header_matchers_[1..4].Fork() ×4}, active_tool_idx_, active_body_matcher().Fork()}. return idx.
- **restore_snapshot(idx)** — SEPPIA_CHECK. header_buf_ = move. header_matchers_[i+1] = move(snap.post_headers[i]) ×4. saved_tool_idx валиден → per_tool_body_matchers_[saved_tool_idx] = move(saved_body_matcher); иначе any_body_matcher_ = move. snapshots_.resize(idx).
- Поля: array<GrammarMatcher, 5> header_matchers_; any_body_matcher_; vector<GrammarMatcher> per_tool_body_matchers_; vocab_size_; bitmask_words_; tokenizer_; message_sep_token_ = −1; turn_open_token_; soft_stop_token_; hard_stop_ids_; recipient_prefix_; thinking_channel_; tool_text_channel_; tool_names_; enable_thinking_ = false; parallel_tool_calls_ = true; allow_bare_recipient_switch_ = false; phase_ = initial_header; active_tool_idx_ = −1; header_buf_; history_; snapshots_.

### class ThinkingGuardConstraint : public TokenConstraint
- **ctor(ThinkConfig, Tokenizer, shared_ptr<TokenConstraint> inner, const char* loop_cut_detail)** — bitmask_words_ = cfg.vocab_size > 0 ? GetBitmaskSize : 0; think_(move(cfg)); tokenizer_(move); inner_(move); loop_cut_detail_.
- **is_active()** — think_.is_forcing_close() || is_post_close_ban() → true. Иначе inner_ && inner_->is_active().
- **may_activate_within(tokens)** — margin = max(1, tokens). think_.may_activate_within(margin) → true. Иначе inner_ && inner_->may_activate_within(margin).
- **may_activate_mid_round()** → may_activate_within(64).
- **remaining_before_forced_close()** — rem = think_.remaining_before_forced_close(). inner_ → inner_rem = inner_->remaining_before_forced_close(); inner_rem ≥ 0 → rem = rem ≥ 0 ? min(rem, inner_rem) : inner_rem. return rem.
- **pending_forced_tokens()** — forced = think_.pending_forced_tokens(); !forced.empty() → forced. Иначе inner_ ? inner_->pending_forced_tokens() : {}.
- **fill_bitmask** — SEPPIA_CHECK(dst_words && word_count > 0, \"thinking_guard: invalid bitmask buffer\"). is_forcing_close → allowed = {next_forced_token()}; true. is_post_close_ban → SEPPIA_CHECK(word_count ≥ bitmask_words_); inner_filled = inner_ && inner_->is_active() && inner_->fill_bitmask; !inner_filled → set_all_valid_tokens(vocab_size); banned = {banned_token()}; clear_allowed_tokens(banned); true. inner_ && inner_->is_active() → inner_->fill_bitmask. Иначе false.
- **try_accept(token)** — !think_.can_accept(token) → false. inner_mark = inner_ ? inner_->checkpoint() : 0. inner_ && !inner_->try_accept(token) → false. think_.advance(token, tokenizer_, inner_mark); true.
- **accept** — SEPPIA_CHECK \"thinking_guard: accepted token violates active constraint\".
- **checkpoint()** → think_.checkpoint(). **rollback_to(mark)** — inner_mark = think_.rollback_to(mark); inner_mark ≥ 0 && inner_ → inner_->rollback_to(inner_mark).
- **commit()** — think_.is_loop_cut() && !is_loop_cut_noted_ → is_loop_cut_noted_ = true; perf::state().note(\"thinking_loop_cut\", loop_cut_detail_). inner_ → inner_->commit().
- Поля: bitmask_words_ = 0; ThinkState think_; Tokenizer tokenizer_; shared_ptr<TokenConstraint> inner_; const char* loop_cut_detail_ = \"repeated thinking n-gram forced close\"; bool is_loop_cut_noted_ = false.

### struct GrammarCache::Impl
- **struct CompilerShard** — {mutex mu; optional<GrammarCompiler> compiler}.
- Поля: once_flag init_once; int vocab_size = 0; ChatFormat::GrammarSpec spec{}; optional<TokenizerInfo> tokenizer_info; optional<Grammar> leading_ws; vector<int32> ws_token_ids; vector<BacktickToken> bt_tokens; array<CompilerShard, 4> shards.
- **compile_grammar(key_hash, g)** — shard = shards[key_hash % 4]; lock_guard(shard.mu); return shard.compiler->CompileGrammar(g).
- **compile_ebnf(ebnf)** — compile_grammar(fnv1a64(ebnf), Grammar::FromEBNF(string(ebnf))).

### GrammarCache
- **ctor(ChatFormat fmt)** — fmt_(move(fmt)); impl_ = make_unique<Impl>(). ~GrammarCache() = default. move ctor/assign = default. copy deleted.
- **ensure_initialized()** — call_once(init_once): tok = fmt_.tokenizer(); vocab_size = tok.vocab_size(); SEPPIA_CHECK(vocab_size > 0, \"grammar: empty tokenizer vocabulary\"). spec = fmt_.grammar_spec(). xgrammar_stops = spec.hard_stop_ids; soft_stop_token.has_value() && !contains → push. tool_close_token.has_value() && !contains → push. sort. encoded_vocab.reserve(vocab_size). По id ∈ [0, vocab_size): (is_special || is_added) && !contains(xgrammar_stops, id) → encoded_vocab.emplace_back() (пустая строка). Иначе bytes = token_bytes_view(id); emplace_back(bytes). !is_special && !is_added → is_ascii_whitespace_only(bytes) → ws_tokens.push_back(id); bytes.front() == '`' → ticks = leading '`'; ticks ≤ 2 → bt_tokens.push_back(BacktickToken{id, ticks, ticks == bytes.size()}).
  - tokenizer_info = TokenizerInfo(encoded_vocab, VocabType::RAW, vocab_size, xgrammar_stops, false). leading_ws = Grammar::FromRegex(k_leading_ws_regex). k_shard_cache_bytes = k_grammar_cache_max_bytes / 4. cache_enabled = !log::is_zdr(). По s ∈ [0, 4): local_compilers[s].emplace(local_tok, k_grammar_compiler_threads, cache_enabled, k_shard_cache_bytes, true).
  - impl_->vocab_size = vocab_size; impl_->spec = move(spec); tokenizer_info.emplace(move); leading_ws.emplace(move); ws_token_ids = move; bt_tokens = move; по s: impl_->shards[s].compiler = move(local_compilers[s]).
- **create_constraint(format, prefill_ids)** — !format.is_constrained() → null. ensure_initialized(). vocab_size = impl_->vocab_size; spec = impl_->spec. raw_schema = format.kind == json_object ? k_json_object_schema : format.schema_json. strict = format.kind == json_object ? false : format.is_strict. schema_str = prepare_schema_json(raw_schema, strict). shard_idx = fnv1a64(schema_str) % 4.
  - compiled = NullObj. try: schema_grammar = Grammar::FromJSONSchema(schema_str, true, nullopt, nullopt, strict). full = Grammar::Concat({*leading_ws, schema_grammar}). shard.mu lock; compiled = shard.compiler->CompileGrammar(full). log::is_zdr() → shard.compiler->ClearCache(). catch → GrammarError(\"invalid response_format json_schema: \" + what).
  - stops = spec.hard_stop_ids; soft_stop_token.has_value() && !contains → push.
  - cfg.vocab_size = vocab_size. !spec.trigger_sequence.empty() → cfg.trigger_sequence = оно. Иначе spec.trigger_token.has_value() → cfg.trigger_sequence = {*trigger_token}. !spec.structured_trigger_sequence.empty() && != cfg.trigger_sequence → cfg.alt_trigger_sequence = оно. Оба пусты → cfg.start_active = true. Иначе lps = build_kmp_lps(cfg.trigger_sequence); primary = cfg.trigger_sequence.empty() ? {false, 0} : scan_prefill_trigger(prefill_ids, cfg.trigger_sequence, lps). alt_lps; alt аналогично. cfg.start_active = primary.is_matched || alt.is_matched. cfg.initial_trigger_pos = start_active ? 0 : primary.tail_pos. cfg.initial_alt_trigger_pos = аналогично.
  - spec.framing == inline_tags && think_open_token.has_value() && think_close_token.has_value() && !contains_token(prefill_ids, think_open) && !contains_token(prefill_ids, think_close) → cfg.allow_optional_think = true; cfg.think_open_token = *think_open.
  - cfg.soft_stop_token = spec.soft_stop_token; cfg.hard_stop_ids = spec.hard_stop_ids; cfg.override_stop_tokens = move(stops); cfg.force_hard_stop_after_soft = true.
  - return make_shared<GrammarConstraint>(compiled, move(cfg)).

### create_tool_constraint(choice, tools, parallel_tool_calls, enable_thinking, prefill_ids)
- single_call_auto = choice.kind == auto_mode && !parallel_tool_calls. !choice.is_constrained() && !single_call_auto → null.
- allowed = select_allowed_tools(choice, tools). allowed.empty() → GrammarError(\"tool_choice requires at least one matching function in tools\").
- ensure_initialized(). vocab_size; spec = impl_->spec. allow_prose = (choice.kind == allowed_tools && !choice.require_tool) || single_call_auto.
- **spec.tool_framing == control_token_json**: !spec.tool_open_token.has_value() || !spec.tool_args_sep_token.has_value() → GrammarError(\"control-token tool_choice enforcement requires tool_open and tool_args tokens\"). try: fn_compiled = compile_ebnf(build_fn_name_ebnf(allowed)). cid_compiled = compile_ebnf(call_id_style == alnum9 ? k_alnum9_call_id_ebnf : k_call_id_ebnf). По entry ∈ allowed: schema = build_args_only_schema(entry); args_compiled.push_back(compile_grammar(fnv1a64(schema), FromJSONSchema(schema, true, nullopt, nullopt, false))); tool_names.push_back(entry.name). catch → GrammarError(\"failed to compile tool_choice grammar: \" + what).
  - cfg: vocab_size; tokenizer = &fmt_.tokenizer(); tool_names; tool_open_token = *spec.tool_open_token; tool_args_token = *spec.tool_args_sep_token; tool_call_id_token = spec.tool_call_id_sep_token; hard_stop_ids = spec.hard_stop_ids; ws_token_ids = impl_->ws_token_ids; parallel_tool_calls; auto_mode = allow_prose.
  - spec.think_open_token.has_value() && think_close_token.has_value() → cfg.think_open/close_token; in_open_think = ends_inside_think(prefill_ids, open, close); has_any_think = contains_token(prefill_ids, open) || contains_token(prefill_ids, close). cfg.initial_in_think = in_open_think. !allow_prose → in_open_think → cfg.start_dormant = true; иначе enable_thinking && !has_any_think → cfg.allow_optional_think = true.
  - log::is_zdr() → clear_cache(). return make_shared<ControlTokenToolConstraint>(fn_compiled, cid_compiled, args_compiled, move(cfg)).
- **Иначе** compiled = NullObj. has_special_tags = spec.tool_open_token.has_value() && spec.tool_close_token.has_value().
  - **spec.framing == recipient_header && tool_framing == inline_xml && !allow_prose && spec.message_sep_token.has_value()**: tool_text_channel = fmt_.dialect().tool_text_channel; has_tool_text = !empty; can_think = enable_thinking && !spec.thinking_channel.empty(). bare_tool_hdr = compile_ebnf(build_recipient_header_ebnf(allowed, spec, tool_text_channel, false, false, false)). post_start_hdr = compile_ebnf(..., false, false, true). post_think_bare_hdr = has_tool_text ? compile_ebnf(..., false, true, false) : bare_tool_hdr. post_think_start_hdr = has_tool_text ? compile_ebnf(..., false, true, true) : post_start_hdr. initial_hdr = can_think ? compile_ebnf(..., true, has_tool_text, false) : post_think_bare_hdr. any_body_compiled = compile_ebnf(build_tag_tool_ebnf(allowed, spec, TagWrapMode::both, parallel_tool_calls)). allowed.size() == 1 → tool_names.push(allowed[0].name); per_tool_body_compiled.push(any_body_compiled). Иначе по entry: tool_names.push(entry.name); single = {entry}; per_tool_body_compiled.push(compile_ebnf(build_tag_tool_ebnf(single, spec, both, parallel_tool_calls))). catch GrammarError → throw; catch exception → GrammarError(\"failed to compile tool_choice grammar: \" + what).
    - cfg: vocab_size; tokenizer; message_sep_token = *spec.message_sep_token; turn_open_token = spec.turn_open_token; soft_stop_token = spec.soft_stop_token; hard_stop_ids; recipient_prefix = spec.recipient_prefix; thinking_channel; tool_text_channel; tool_names; enable_thinking = can_think; parallel_tool_calls; allow_bare_recipient_switch = spec.allow_bare_recipient_switch. is_zdr → clear_cache(). return make_shared<RecipientToolConstraint>(initial_hdr, post_think_start_hdr, post_think_bare_hdr, post_start_hdr, bare_tool_hdr, any_body_compiled, per_tool_body_compiled, move(cfg), prefill_ids).
  - try: tool_framing == inline_xml → wrap_mode = has_special_tags ? none : (allow_prose ? close_only : both); compiled = compile_ebnf(build_tag_tool_ebnf(allowed, spec, wrap_mode, parallel_tool_calls)). Иначе (structured_channel): !spec.turn_open_token.has_value() || !spec.tool_json_channel_token.has_value() || !spec.soft_stop_token.has_value() → GrammarError(\"tool_choice enforcement is not supported by this chat dialect\"). key_hash = 0; branches.reserve. По entry: schema = build_json_tool_schema(entry); key_hash = hash_combine(key_hash, fnv1a64(schema)); branches.push(FromJSONSchema(schema, true, nullopt, nullopt, false)). combined = branches.size() == 1 ? move(branches[0]) : Grammar::Union(branches). compiled = compile_grammar(key_hash, combined). catch GrammarError → throw; catch → GrammarError(\"failed to compile tool_choice grammar: \" + what).
  - cfg.vocab_size; cfg.hard_stop_ids = spec.hard_stop_ids; cfg.bt_tokens = impl_->bt_tokens; cfg.tokenizer = &fmt_.tokenizer().
  - tool_framing == inline_xml → allow_prose: cfg.start_active = false; think_open/close.has_value() → cfg.gate_trigger_on_think = true; cfg.think_open/close_token; cfg.initial_in_think = ends_inside_think(prefill_ids, open, close). has_special_tags → cfg.trigger_sequence = {*tool_open_token}; cfg.soft_stop_token = tool_close_token; cfg.override_stop_tokens = {tool_close_token}. Иначе cfg.trigger_sequence = tokenizer.encode(spec.tool_open, true). cfg.reset_to_dormant_after_soft = parallel_tool_calls; cfg.force_hard_stop_after_soft = !parallel_tool_calls; cfg.loop_after_soft_stop = false.
    - Иначе (!allow_prose): spec.think_close_token.has_value() → cfg.trigger_sequence = {*think_close_token}; cfg.think_close_token. cfg.start_active = trigger_sequence.empty() || contains_token(prefill_ids, trigger_sequence[0]). cfg.mask_hard_stops_while_dormant = !start_active. has_special_tags → cfg.prefix_tokens = {tool_open_token}; cfg.allow_ws_before_prefix = true; cfg.soft_stop_token = tool_close_token; cfg.override_stop_tokens = {tool_close_token}; cfg.force_hard_stop_after_soft = !parallel_tool_calls; cfg.loop_after_soft_stop = parallel_tool_calls; cfg.ws_token_ids = impl_->ws_token_ids. Иначе stops = hard_stop_ids + soft_stop (если нет); cfg.soft_stop_token = spec.soft_stop_token; cfg.override_stop_tokens = move(stops); cfg.force_hard_stop_after_soft = true; cfg.loop_after_soft_stop = false.
  - Иначе allow_prose → cfg.start_active = false; think-токены → gate_trigger_on_think + initial_in_think. cfg.trigger_sequence = {tool_json_channel_token}; cfg.soft_stop_token = spec.soft_stop_token; cfg.override_stop_tokens = {soft_stop}; cfg.reset_to_dormant_after_soft = parallel_tool_calls; cfg.force_hard_stop_after_soft = !parallel_tool_calls; cfg.loop_after_soft_stop = false.
  - Иначе (structured, !allow_prose) → cfg.prefix_tokens = {turn_open_token, tool_json_channel_token}; cfg.soft_stop_token = spec.soft_stop_token; cfg.override_stop_tokens = {soft_stop}; cfg.force_hard_stop_after_soft = !parallel_tool_calls; cfg.loop_after_soft_stop = parallel_tool_calls. enable_thinking && think_open/close.has_value() → cfg.allow_think_turn = true; cfg.mask_hard_stops_while_dormant = true; cfg.turn_open_token = *spec.turn_open_token; cfg.think_open/close_token; cfg.tool_channel_token = *spec.tool_json_channel_token; cfg.trigger_sequence = {*think_close_token}. Иначе cfg.start_active = true.
  - log::is_zdr() → clear_cache(). return make_shared<GrammarConstraint>(compiled, move(cfg)).

### clear_cache() noexcept
- !impl_ → return. По shard: lock_guard(shard.mu); shard.compiler.has_value() → ClearCache().

### wrap_thinking_guard(options, prefill_ids, inner)
- budget_tokens = options.budget_tokens > 0 ? оно : 0. loop_ngram_tokens = options.loop_ngram_tokens > 0 ? оно : 0. SEPPIA_CHECK(loop_ngram_tokens == 0 || (≥ k_min && ≤ k_max), \"thinking_guard: loop_ngram_tokens must be <= 0 or in [8, 128]\"). budget == 0 && loop == 0 → return inner.
- spec = fmt_.grammar_spec(). max_new_tokens = options.max_new_tokens > 0 ? оно : 0.
- **spec.framing == recipient_header && !spec.thinking_channel.empty() && spec.message_sep_token.has_value() && spec.soft_stop_token.has_value()**: start_in_thinking = false. !prefill_ids.empty() && prefill_ids.back() == *message_sep_token → prefill_text = decode_lossy(prefill[0..size−1)); start_in_thinking = is_thinking_recipient(prefill_text, spec.recipient_prefix, spec.thinking_channel).
  - build_recipient_force_seq лямбда(note): seq = {}. !note.empty() → note_ids = encode(\"\\n\\n\" + note, false); !contains_token(note_ids, *soft_stop_token) → seq = move(note_ids). soft_stop_idx = seq.size(). seq.push_back(*soft_stop_token). inner == null && !spec.trigger_sequence.empty() → seq += trigger_sequence. return {seq, soft_stop_idx}.
  - (budget_force_seq, budget_soft_stop_idx) = build_recipient_force_seq(options.close_note). (loop_force_seq, loop_soft_stop_idx) = options.loop_note == options.close_note ? {budget_force_seq, budget_soft_stop_idx} : build_recipient_force_seq(options.loop_note).
  - cfg: mode = recipient; budget_tokens; loop_ngram_tokens; max_new_tokens; open_token = spec.turn_open_token.value_or(−1); close_token = *spec.soft_stop_token; message_sep_token = *spec.message_sep_token; recipient_prefix; thinking_channel; budget_force_seq; budget_short_pos = budget_soft_stop_idx; loop_force_seq; loop_short_pos = loop_soft_stop_idx; start_in_thinking.
  - return make_shared<ThinkingGuardConstraint>(move(cfg), fmt_.tokenizer(), move(inner), \"repeated recipient thinking n-gram forced close\").
- !spec.think_open_token.has_value() || !spec.think_close_token.has_value() → return inner.
- spec.trigger_token.has_value() && contains_token(prefill_ids, *trigger_token) → return inner.
- !spec.trigger_sequence.empty() && contains_subsequence(prefill_ids, trigger_sequence) → return inner.
- !spec.structured_trigger_sequence.empty() && contains_subsequence(prefill_ids, structured_trigger_sequence) → return inner.
- build_force_sequence(note): seq = {}; !note.empty() → note_ids = encode(\"\\n\\n\" + note, false); !contains_token(note_ids, *think_close_token) → seq = move(note_ids). seq.push_back(*think_close_token). return seq.
- budget_force_seq = build_force_sequence(options.close_note). loop_force_seq = options.loop_note == options.close_note ? budget_force_seq : build_force_sequence(options.loop_note).
- cfg: mode = tag; budget_tokens; loop_ngram_tokens; max_new_tokens; open_token = *think_open_token; close_token = *think_close_token; vocab_size = tokenizer.vocab_size(). nl_ids = encode(\"\\n\", false); nl_ids.size() == 1 && nl_ids[0] != *think_close_token → cfg.nl_token = nl_ids[0]; cfg.nl_close_seq = {nl_ids[0], *think_close_token}. cfg.budget_short_pos = budget_force_seq.size() − 1; cfg.budget_force_seq = move(budget_force_seq). cfg.loop_short_pos = loop_force_seq.size() − 1; cfg.loop_force_seq = move(loop_force_seq). cfg.start_in_thinking = ends_inside_think(prefill_ids, open, close).
- return make_shared<ThinkingGuardConstraint>(move(cfg), fmt_.tokenizer(), move(inner), \"repeated thinking n-gram forced close\").

## src/text/grammar.h (110 строк)

`#pragma once`. Неймспейс seppia::text. Зависит от seppia/engine.h, text/{chat,limits}.h, nlohmann/json.

### enum class ResponseFormatKind : uint8 — {text, json_object, json_schema}.

### struct ResponseFormat
- {ResponseFormatKind kind = text; string schema_json; bool is_strict = false}.
- bool is_constrained() noexcept → kind != text.

### enum class ToolChoiceKind : uint8 — {auto_mode, none, required, named, allowed_tools}.

### struct ToolChoice
- {ToolChoiceKind kind = auto_mode; string function_name; vector<string> allowed_names; bool require_tool = false; bool enforce_single_call = false}.
- bool forces_tool_call() noexcept → kind == required || kind == named || (kind == allowed_tools && require_tool).
- bool is_constrained() noexcept → forces_tool_call() || kind == allowed_tools || (kind == auto_mode && enforce_single_call).

### struct GrammarError : std::runtime_error — explicit GrammarError(message).

### Константы
- k_min_thinking_loop_ngram_tokens = limits::k_min_thinking_loop_ngram_tokens; k_max_thinking_loop_ngram_tokens = limits::k_max_...; k_default_thinking_loop_ngram_tokens = limits::k_default_....
- k_default_thinking_close_note = \"\"; k_default_thinking_loop_note = \"I am repeating myself; let me stop thinking and give a direct answer now.\".

### struct ThinkingGuardOptions
- {int budget_tokens = 0; int loop_ngram_tokens = 0; int max_new_tokens = 0; string close_note{k_default_thinking_close_note}; string loop_note{k_default_thinking_loop_note}}.

### class GrammarCache
- explicit GrammarCache(ChatFormat); ~GrammarCache(); copy deleted; move ctor/assign.
- shared_ptr<TokenConstraint> create_constraint(const ResponseFormat&, span<const int32> prefill_ids).
- shared_ptr<TokenConstraint> create_tool_constraint(const ToolChoice&, const ordered_json& tools, bool parallel_tool_calls, bool enable_thinking, span<const int32> prefill_ids).
- shared_ptr<TokenConstraint> wrap_thinking_guard(const ThinkingGuardOptions&, span<const int32> prefill_ids, shared_ptr<TokenConstraint> inner).
- void clear_cache() noexcept.
- Приватно: struct Impl; void ensure_initialized(). Поля: ChatFormat fmt_; unique_ptr<Impl> impl_.

## src/text/jinja.h (37 строк)

`#pragma once`. Неймспейс seppia::text. Зависит от nlohmann/json.

### struct TemplateError : std::runtime_error — using runtime_error::runtime_error.
### struct RenderedPart — {string text; bool is_literal = false}.
### struct RenderedParts — {string text; vector<RenderedPart> parts}.
### class JinjaTemplate
- explicit JinjaTemplate(const string& source).
- RenderedParts render_parts(const ordered_json& context) const.
- string render(const ordered_json& context) const.
- Приватно: struct Impl; shared_ptr<const Impl> impl_.

## src/text/jinja.cpp (121 строка)

Реализация JinjaTemplate через библиотеку jinja (lexer/parser/runtime). Неймспейс seppia::text. Зависит от text/limits.h, jinja/{lexer,parser,runtime}.h.

### Анонимный неймспейс
- **struct Raised** — {string message}.
- **jinja::value convert_json(input, is_literal, depth = 0)** — depth > limits::k_max_template_json_depth → invalid_argument(\"template context JSON nesting depth limit exceeded\"). is_null → mk_val<value_none>. is_boolean → value_bool. is_number_float → value_float. is_number_unsigned → number > int64_max → value_float(double); иначе value_int. is_number_integer → value_int. is_string → value_string(jinja::string(str, 0, is_literal)). is_array → value_array; рекурсивно push_back. is_object → value_object; insert(string(key, 0, is_literal), convert_json(value)). Иначе invalid_argument(\"unsupported template JSON value\").

### struct JinjaTemplate::Impl
- {string source; jinja::program program}.

### JinjaTemplate
- **ctor(source)** — impl = make_shared<Impl>. tokens = jinja::lexer().tokenize(source). impl->source = move(tokens.source); tokens.source = impl->source. impl->program = jinja::parse_from_tokens(tokens). impl_ = move(impl). catch TemplateError → throw. catch exception → throw TemplateError(error.what()).
- **RenderedParts render_parts(input)** — !input.is_object() → invalid_argument(\"template context must be an object\"). try: context = jinja::context(impl_->source). step_count = 0; context.checkpoint = [&step_count] { ++step_count > limits::k_max_template_steps → throw Raised{\"template execution step limit exceeded\"} }. По item ∈ input.items(): is_literal = key != \"bos_token\" && key != \"eos_token\"; context.set_val(key, convert_json(value, is_literal)). context.set_val(\"raise_exception\", value_func с лямбдой: args.ensure_count(1, 1); throw Raised{args.get_pos(0)->as_string().str()}). runtime = jinja::runtime(context). rendered = runtime::gather_string_parts(runtime.execute(impl_->program)). out.text.reserve(rendered->val_str.byte_size()). По part ∈ rendered->val_str.parts: part.val.empty() → continue. out.text.append(part.val). !out.parts.empty() && back().is_literal == part.literal → back().text.append(part.val). Иначе out.parts.push_back(RenderedPart{part.val, part.literal}). return out. catch Raised → throw TemplateError(raised.message). catch exception → throw TemplateError(error.what()).
- **string render(input)** → render_parts(input).text.

## src/text/limits.h (39 строк)

`#pragma once`. Неймспейс seppia::text::limits. Все константы — inline constexpr.

- k_max_json_depth = 64; k_max_json_bytes = 64 MiB.
- k_max_pyjson_depth = 900; k_max_pyjson_dump_depth = 64; k_max_pyjson_dump_bytes = 16 MiB.
- k_max_template_steps = 1000000; k_max_template_json_depth = 64; k_render_cache_max_bytes = 8 MiB.
- k_max_tool_schema_depth = 16; k_max_value_probe_bytes = 192.
- k_max_header_tokens = 1024; k_max_recipient_header_bytes = 256; k_max_tag_probe_tokens = 16; k_max_tag_probe_bytes = 256; k_max_pending_utf8_bytes = 64.
- k_max_grammar_schema_depth = 64; k_max_additional_property_name_chars = 48; k_grammar_cache_max_bytes = 256 MiB (int64).
- k_min_thinking_loop_ngram_tokens = 8; k_max_thinking_loop_ngram_tokens = 128; k_default_thinking_loop_ngram_tokens = 32; k_thinking_loop_window_tokens = 2048.
- k_max_vocab_id = 2·1024·1024 (int32).

## src/text/pretokenize.h (32 строки)

`#pragma once`. Неймспейс seppia::text. Зависит от text/tokenizer.h.

### Константы и типы
- **inline constexpr size_t k_parallel_min_bytes = 64 Ki; k_stable_chunk_bytes = 16 Ki**.
- **struct WorkChunk** — {size_t byte_begin = 0; size_t byte_end = 0; size_t seg_index = 0}.
- **using PieceCallback = void (*)(void* ctx, span<const string_view> pieces)**.
- const array<uint16, 128>& ascii_class_table() noexcept.
- uint16 classify_codepoint(int32 cp) noexcept.
- void scan_pieces(string_view text, Tokenizer::SplitRule rule, PieceCallback emit, void* ctx).
- void split_ordinary_chunks(string_view seg, size_t base_offset, size_t seg_index, Tokenizer::SplitRule rule, vector<WorkChunk>& out).

## src/text/pretokenize.cpp (755 строк)

Реализация пре-токенизации (GPT-style regex-правила split): классы кодовых точек, правила contractions / case-aware / CJK-numeric, чанкинг для параллельного encode. Неймспейс seppia::text. Зависит от utf8proc.

### Анонимный неймспейс #1 — классы и декодирование
- enum : uint16 — k_cls_lu = 1<<0, k_cls_ll = 1<<1, k_cls_lt = 1<<2, k_cls_lm = 1<<3, k_cls_lo = 1<<4, k_cls_m = 1<<5, k_cls_n = 1<<6, k_cls_space = 1<<7, k_cls_crlf = 1<<8, k_cls_blank = 1<<9, k_cls_slash = 1<<10, k_cls_punct_sym = 1<<11, k_cls_ascii_punct = 1<<12, k_cls_ascii_alpha = 1<<13, k_cls_cjk_kana = 1<<14.
- k_cls_letter = lu|ll|lt|lm|lo; k_cls_upper = lu|lt|lm|lo|m; k_cls_lower = ll|lm|lo|m; k_cls_letter_mark = letter|m.
- **is_ascii_punct_cp(cp)** — [0x21, 0x2F] || [0x3A, 0x40] || [0x5B, 0x60] || [0x7B, 0x7E].
- **is_cjk_or_kana(cp)** — [0x4E00, 0x9FA5] || [0x3040, 0x309F] || [0x30A0, 0x30FF].
- **make_ascii_class_table()** — по cp ∈ [0, 128): A-Z → lu|ascii_alpha; a-z → ll|ascii_alpha; 0-9 → n; [0x09, 0x0D] || 0x20 → space; '\r'/'\n' → crlf; ' ' → blank; '/' → slash; is_ascii_punct_cp → punct_sym|ascii_punct. constexpr k_ascii_class = make_ascii_class_table().
- **classify_utf8proc_category(cp)** — LU/LL/LT/LM/LO → соответствующий бит; MN/MC/ME → m; ND/NL/NO → n; PC/PD/PS/PE/PI/PF/PO/SM/SC/SK/SO → punct_sym; ZS/ZL/ZP → space; default 0.
- **classify_non_ascii(cp)** — m = classify_utf8proc_category(cp); cp == 0x85 → |= space; is_cjk_or_kana → |= cjk_kana.
- **struct DecodedCp** — {int32 value = 0; size_t len = 1; uint16 cls = 0}.
- **throw_invalid_utf8()** — [[noreturn]] throw invalid_argument(\"invalid UTF-8 in Tokenizer::encode input\").
- **decode_non_ascii(data, len, off)** — b0 ∈ [0xC2, 0xDF] → 2 байта (off + 2 > len → invalid; (b1 & 0xC0) != 0x80 → invalid; cp = (b0 & 0x1F) << 6 | (b1 & 0x3F)). b0 ∈ [0xE0, 0xEF] → 3 байта (lo = b0 == 0xE0 ? 0xA0 : 0x80; hi = b0 == 0xED ? 0x9F : 0xBF; b1 ∉ [lo, hi] || (b2 & 0xC0) != 0x80 → invalid; cp = 12/6/6-битово). b0 ∈ [0xF0, 0xF4] → 4 байта (аналогично; cp = 18/12/6/6). Иначе invalid.
- **next_cp(data, len, off)** — b0 < 0x80 → DecodedCp{b0, 1, k_ascii_class[b0]}. Иначе decode_non_ascii.
- **is_prefix(m)** — (m & (crlf|letter|n)) == 0. **is_symbol(m)** — (m & (space|letter|n)) == 0. **is_symbol_no_mark(m)** — (m & (space|letter|m|n)) == 0. **is_non_crlf_l_p_s(m)** — (m & (crlf|letter|punct_sym)) == 0.
- **class PieceBatch** — ctor(emit, ctx). push(data, begin, end) → buf_[count_++] = string_view; count_ == 64 → flush(). flush() → count_ > 0 → emit_(ctx_, span(buf_, count_)); count_ = 0. Поля: emit_; ctx_; array<string_view, 64> buf_; count_ = 0.
- **match_contraction(data, len, pos)** — pos + 1 ≥ len || data[pos] != '\'' → pos. b1 < 0x80: b1 ∈ {s, S, t, T, m, M, d, D} → pos + 2. pos + 2 < len: b2; (b1 ∈ {r, R, v, V}) && b2 ∈ {e, E} → pos + 3; (b1 ∈ {l, L}) && b2 ∈ {l, L} → pos + 3. Иначе pos. b1 == 0xC5 && pos + 2 < len && data[pos+2] == 0xBF → pos + 3. Иначе pos.
- **scan_letter_mark_run(data, len, cur)** — while cur < len: b < 0x80 → (k_ascii_class[b] & ascii_alpha) == 0 → break; ++cur. Иначе cp = decode_non_ascii; (cp.cls & letter_mark) == 0 → break; cur += cp.len. return cur.
- **scan_whitespace_end(data, len, pos, first_len, first_cls)** — cur = pos + first_len; last_crlf_end = first_cls & crlf ? cur : pos; prev_start = pos. while cur < len: b < 0x80 → (m & space) == 0 → break; prev_start = cur; ++cur; m & crlf → last_crlf_end = cur. Иначе cp; (cp.cls & space) == 0 → break; prev_start = cur; cur += cp.len. last_crlf_end > pos → return last_crlf_end. cur < len && prev_start > pos → return prev_start. return cur.
- **scan_contraction_rule(text, out)** — pos = 0; while pos < len: data[pos] == '\'' → c_end = match_contraction; c_end > pos → push(data, pos, c_end); pos = c_end; continue. cp0 = next_cp. (cp0.cls & letter_mark) → end = scan_letter_mark_run(data, len, pos + cp0.len); push; pos = end; continue. has_cp1 = false; cp1. is_prefix(cp0.cls) && pos + cp0.len < len → cp1 = next_cp(pos + cp0.len); has_cp1 = true; (cp1.cls & letter_mark) → end = scan_letter_mark_run(pos + cp0.len + cp1.len); push; pos = end; continue. (cp0.cls & n) → end = pos + cp0.len; push; pos = end; continue. is_symbol_no_mark(cp0.cls) || (cp0.value == ' ' && has_cp1 && is_symbol_no_mark(cp1.cls)) → cur = is_symbol_no_mark(cp0.cls) ? pos + cp0.len : pos + 1 + cp1.len; while cur < len: cp; !is_symbol_no_mark → break; cur += cp.len. while cur < len && (data[cur] == '\r' || '\n') → ++cur. push(data, pos, cur); pos = cur; continue. (cp0.cls & space) → end = scan_whitespace_end(...); push; pos = end; continue. push(data, pos, pos + cp0.len); pos += cp0.len.
- **struct CaseWordMatch** — {size_t arm1_end = 0; size_t arm2_end = 0}.
- **match_case_word_from(data, len, start)** — u = start; last_both_end = start. while u < len && data[u] ∈ [A, Z] → ++u. u < len && data[u] ≥ 0x80 → while u < len: cp = next_cp; !(cp.cls & upper) → break; u += cp.len; (cp.cls & lower) → last_both_end = u. e = u; while e < len && data[e] ∈ [a, z] → ++e. e < len && data[e] ≥ 0x80 → while e < len: cp; !(cp.cls & lower) → break; e += cp.len. arm1 = e > u ? e : (last_both_end > start ? last_both_end : start). arm2 = u > start ? e : start. return {arm1, arm2}.
- **emit_rtl_digits(data, len, pos, first_len, out)** — cur = pos + first_len; count = 1; all_ascii = first_len == 1. while cur < len: b < 0x80 → b ∉ [0, 9] → break; ++cur; ++count. Иначе cp; !(cp.cls & n) → break; cur += cp.len; ++count; all_ascii = false. rem = count % 3; chunk_cps = rem == 0 ? 3 : rem. all_ascii → p = pos; while p < cur: push(data, p, p + chunk_cps); p += chunk_cps; chunk_cps = 3. return cur. Иначе p = pos; while p < cur: end = p; по k < chunk_cps && end < cur: end += next_cp(data, cur, end).len; push(data, p, end); p = end; chunk_cps = 3. return cur.
- **template <bool k_contractions, bool k_rtl_digits> scan_case_aware_rule(text, out)** — pos = 0; while pos < len: cp0 = next_cp; after0 = pos + cp0.len. word_end = pos. !is_prefix(cp0.cls) → (cp0.cls & letter) → m = match_case_word_from(data, len, pos); word_end = m.arm1_end > pos ? m.arm1_end : m.arm2_end. Иначе (cp0.cls & m) == 0 → after0 < len → m = match_case_word_from(after0); m.arm1_end > after0 → word_end = arm1; иначе m.arm2_end > after0 → word_end = arm2. Иначе (cp0.cls & m != 0) → p1 = after0 < len ? match_case_word_from(after0) : {after0, after0}; p1.arm1_end > after0 → word_end = p1.arm1_end; иначе p0 = match_case_word_from(pos); word_end = p0.arm1_end > pos ? p0.arm1_end : p0.arm2_end.
  - word_end > pos → k_contractions → word_end = match_contraction(data, len, word_end); push(data, pos, word_end); pos = word_end; continue.
  - (cp0.cls & n) → k_rtl_digits → pos = emit_rtl_digits(data, len, pos, cp0.len, out). Иначе end = after0; по k ∈ [1, 3) && end < len: cp; !(cp.cls & n) → break; end += cp.len; push(data, pos, end); pos = end. continue.
  - sym0 = is_symbol(cp0.cls). sym_after_blank = false; sym_cur = after0. !sym0 && cp0.value == ' ' && after0 < len → cp1 = next_cp(after0); is_symbol(cp1.cls) → sym_after_blank = true; sym_cur = after0 + cp1.len. sym0 || sym_after_blank → while sym_cur < len: cp; !is_symbol → break; sym_cur += cp.len. while sym_cur < len && (data[sym_cur] ∈ {\r, \n, /}) → ++sym_cur. push(data, pos, sym_cur); pos = sym_cur; continue.
  - (cp0.cls & space) → end = scan_whitespace_end(...); push; pos = end; continue.
  - push(data, pos, after0); pos = after0.
- **scan_cjk_stage3(data, begin, limit, out)** — pos = begin; while pos < limit: cp0 = next_cp(limit); after0 = pos + cp0.len. (cp0.cls & ascii_punct) && after0 < limit → b1 = data[after0]; b1 < 0x80 && (k_ascii_class[b1] & ascii_alpha) → cur = after0 + 1; while cur < limit: bc ≥ 0x80 || !(ascii_class & ascii_alpha) → break; ++cur; push(data, pos, cur); pos = cur; continue.
  - (cp0.cls & letter_mark) → end = scan_letter_mark_run(data, limit, after0); push; pos = end; continue.
  - has_cp1 = false; cp1. is_non_crlf_l_p_s(cp0.cls) && after0 < limit → cp1 = next_cp(after0); has_cp1 = true; (cp1.cls & letter_mark) → end = scan_letter_mark_run(after0 + cp1.len); push; pos = end; continue.
  - ps0 = (cp0.cls & punct_sym). ps_after_blank = false; ps_cur = after0. !ps0 && cp0.value == ' ' && after0 < limit → !has_cp1 → cp1 = next_cp(after0); has_cp1 = true. (cp1.cls & punct_sym) → ps_after_blank = true; ps_cur = after0 + cp1.len. ps0 || ps_after_blank → while ps_cur < limit: cp; !(punct_sym) → break; ps_cur += cp.len. while ps_cur < limit && (data[ps_cur] ∈ {\r, \n}) → ++ps_cur. push(data, pos, ps_cur); pos = ps_cur; continue.
  - (cp0.cls & space) → end = scan_whitespace_end; push; pos = end; continue.
  - push(data, pos, after0); pos = after0.
- **scan_cjk_stage2_3(data, seg_begin, seg_end, out)** — cur = seg_begin; while cur < seg_end: cp0 = next_cp(seg_end); (cp0.cls & cjk_kana) → end = cur + cp0.len; while end < seg_end: b < 0x80 → break; cp = decode_non_ascii; !(cjk_kana) → break; end += cp.len; push(data, cur, end); cur = end; continue. gap_end = cur + cp0.len; while gap_end < seg_end: b < 0x80 → ++gap_end; continue; cp; (cjk_kana) → break; gap_end += cp.len. scan_cjk_stage3(data, cur, gap_end, out); cur = gap_end.
- **scan_cjk_numeric_rule(text, out)** — pos = 0; while pos < len: cp0 = next_cp; (cp0.cls & n) → end = pos + cp0.len; по k ∈ [1, 3) && end < len: cp; !(n) → break; end += cp.len; push(data, pos, end); pos = end; continue. gap_end = pos + cp0.len; while gap_end < len: b < 0x80 → b ∈ [0, 9] → break; ++gap_end; continue; cp; (n) → break; gap_end += cp.len. scan_cjk_stage2_3(data, pos, gap_end, out); pos = gap_end.

### Публичные функции
- **ascii_class_table()** → k_ascii_class.
- **classify_codepoint(cp)** — 0 ≤ cp < 128 → m = classify_utf8proc_category(cp); [0x09, 0x0D] || 0x20 → |= space; '\r'/'\n' → |= crlf; ' ' → |= blank; '/' → |= slash; is_ascii_punct_cp → |= ascii_punct; A-Z/a-z → |= ascii_alpha; return m. Иначе classify_non_ascii(cp).
- **scan_pieces(text, rule, emit, ctx)** — пусто → return. PieceBatch batch(emit, ctx). rule: qwen2 → scan_contraction_rule. gpt4_o200k → scan_case_aware_rule<true, false>. tekken_v15 → scan_case_aware_rule<false, true>. cjk_numeric_v1 → scan_cjk_numeric_rule. batch.flush().

### Анонимный неймспейс #2 — чанкинг
- **is_ascii_alnum_byte(c)** — [0-9A-Za-z]. **is_ascii_graphic_byte(c)** — [0x21, 0x7E].
- **find_chunk_split(data, len, cur)** — start = cur + k_stable_chunk_bytes; lim1 = min(len, cur + 32 Ki). scan = start − 1; while scan + 1 < lim1: hit = memchr(data + scan, '\\n', lim1 − 1 − scan); null → break. nl = hit − data. p = nl + 1. p < lim1 && is_ascii_alnum_byte(data[p]) → return p. scan = p.
  - lim2 = len > 1 ? min(len − 1, cur + 48 Ki) : 0. scan = start; while scan < lim2: hit = memchr(data + scan, ' ', lim2 − scan); null → break. p = hit − data. is_ascii_alnum_byte(data[p−1]) && is_ascii_graphic_byte(data[p+1]) → return p. scan = p + 1.
  - lim3 = min(len, cur + 64 Ki). По p ∈ [start, lim3): (data[p] ∈ {',', '}', ']'}) && is_ascii_alnum_byte(data[p−1]) → return p. return 0.

### void split_ordinary_chunks(seg, base_offset, seg_index, rule, out)
- seg.empty() → return. rule ∉ {gpt4_o200k, qwen2, cjk_numeric_v1, tekken_v15} → out.push_back(WorkChunk{base_offset, base_offset + seg.size(), seg_index}); return.
- cur = 0; while cur < len: len − cur ≤ k_stable_chunk_bytes → push {base_offset + cur, base_offset + len}; break. split = find_chunk_split(data, len, cur). split == 0 → push {cur, len}; break. push {cur, split}; cur = split.

## src/text/pyjson.h (27 строк)

`#pragma once`. Неймспейс seppia::text::py. Зависит от nlohmann/json.

- **using Json = nlohmann::ordered_json**.
- **struct JsonDecodeError : std::runtime_error** — using runtime_error::runtime_error.
- Json json_loads(string_view text, bool strict_json = false).
- string json_dumps(const Json& value, bool strict_json = false).
- void append_json_escaped(string& out, string_view text).
- string float_repr(double value).
- string str_repr(string_view text).
- string repr(const Json& value).
- optional<double> parse_float(string_view text).
- bool truthy(const Json& value).

## src/text/pyjson.cpp (691 строка)

Реализация Python-совместимого JSON (json_loads/json_dumps/repr/parse_float/truthy). Неймспейс seppia::text::py. Зависит от core/check.h, text/{limits,unicode}.h.

### Анонимный неймспейс
- k_hex = \"0123456789abcdef\"; k_max_json_depth = limits::k_max_pyjson_depth (900); k_max_dump_depth = 64; k_max_dump_bytes = 16 MiB.
- **double out_of_range_decimal(num, negative)** — i = 0; знак → ++i. dot/first_nz/exp_pos = npos. По символам: 'e'/'E' → exp_pos; break. '.' → dot. '1'–'9' && first_nz == npos → first_nz. first_nz == npos → ±0.0. mant_end = exp_pos == npos ? size : exp_pos. ref_dot = dot == npos ? mant_end : dot. mant_exp = first_nz < ref_dot ? (ref_dot − first_nz) − 1 : −(first_nz − ref_dot). exp_val: exp_pos != npos → j = exp_pos + 1; exp_neg; по цифрам exp_val = exp_val·10 + d (cap 1e6); exp_neg → −exp_val. mant_exp + exp_val < 0 → ±0.0. Иначе ±infinity.
- **class Scanner** — ctor(vector<char32> s, bool strict_json).
  - **decode()** — s_[0] == 0xFEFF → fail(\"Unexpected UTF-8 BOM (decode using utf-8-sig)\", 0). idx = skip_ws(0). obj = scan_once(idx, end, 0). end = skip_ws(end). end != len_ → fail(\"Extra data\", end). return obj.
  - **fail(msg, pos)** — [[noreturn]] line = 1; last_nl = −1; по i < pos && i < len_: s_[i] == '\\n' → ++line; last_nl = i. col = pos − last_nl. throw JsonDecodeError(msg + \": line \" + line + \" column \" + col + \" (char \" + pos + \")\").
  - is_ws(c) — ' ' || '\\t' || '\\n' || '\\r'. skip_ws(i).
  - hex_val(c) — '0'–'9'/'a'–'f'/'A'–'F'; иначе −1.
  - append_cp(out, c) — c ∈ [0xD800, 0xDFFF] → 0xFFFD; uni::append_utf8.
  - **scan_string(end, next_end)** — begin = end − 1. Цикл: c = 0; по next от end: c = at(next); c == '\"' || c == '\\\\' → break; c ≤ 0x1F → fail(\"Invalid control character at\", next). c != '\"' && c != '\\\\' → fail(\"Unterminated string starting at\", begin). По i ∈ [end, next): append_cp(out, at(i)). ++next. c == '\"' → end = next; break. next == len_ → fail(\"Unterminated...\"). c = at(next). c != 'u' → end = next + 1; switch c: '\"'/'\\\\'/'/' → break; 'b' → \\b; 'f' → \\f; 'n' → \\n; 'r' → \\r; 't' → \\t; default → c = 0. c == 0 → fail(\"Invalid \\\\escape\", end − 2). Иначе (\\u): c = 0; ++next; end = next + 4; end ≥ len_ → fail(\"Invalid \\\\uXXXX escape\"). По next < end: h = hex_val; h < 0 → fail; c = (c << 4) | h. c ∈ [0xD800, 0xDBFF] && end + 6 < len_ && at(next++) == '\\\\' && at(next++) == 'u' → c2 = 0; end += 6; по next < end: hex → c2. c2 ∈ [0xDC00, 0xDFFF] → c = 0x10000 + ((c − 0xD800) << 10 | (c2 − 0xDC00)). Иначе end −= 6. append_cp(out, c). next_end = end. return out.
  - **parse_object(idx, next_idx, depth)** — end_idx = len_ − 1. while idx ≤ end_idx && ws → ++idx. idx > end_idx || at(idx) != '}' → цикл: idx > end_idx || at(idx) != '\"' → fail(\"Expecting property name enclosed in double quotes\"). key = scan_string(idx + 1, n); idx = n. ws. at(idx) != ':' → fail(\"Expecting ':' delimiter\"). ++idx. ws. val = scan_once(idx, n, depth + 1). obj[key] = move(val). idx = n. ws. at(idx) == '}' → break. idx > end_idx || at(idx) != ',' → fail(\"Expecting ',' delimiter\"). ++idx. ws. next_idx = idx + 1. return obj.
  - **parse_array(idx, next_idx, depth)** — аналогично: at(idx) != ']' → цикл: arr.push_back(scan_once(idx, n, depth + 1)); ws; ']' → break; ',' иначе fail. next_idx = idx + 1.
  - **matches(idx, word)** — посимвольное сравнение at(idx + i) == word[i].
  - **scan_once(idx, next_idx, depth)** — depth > k_max_json_depth → JsonDecodeError(\"maximum recursion depth exceeded while decoding a JSON document\"). idx ≥ len_ → expecting_value. at(idx): '\"' → Json(scan_string(idx + 1, next_idx)). '{' → parse_object(idx + 1, ...). '[' → parse_array(idx + 1, ...). 'n' → idx + 3 < len_ && matches(idx + 1, \"ull\") → next_idx = idx + 4, Json(nullptr). 't' → \"rue\" → Json(true). 'f' → \"alse\" → Json(false). 'N' → !strict_json_ && idx + 2 < len_ && matches(\"aN\") → Json(quiet_NaN). 'I' → !strict_json_ && idx + 7 < len_ && matches(\"nfinity\") → Json(infinity). '-' → !strict_json_ && idx + 8 < len_ && matches(\"Infinity\") → Json(−infinity). Иначе → match_number(idx, next_idx).
  - **match_number(start, next_idx)** — is_float = false. '-' → ++idx; idx > end_idx → expecting_value(start). at(idx) ∈ ['1', '9'] → ++idx; по цифрам ++idx. Иначе '0' → ++idx. Иначе expecting_value(start). at(idx) == '.' && is_digit(at(idx+1)) → is_float = true; idx += 2; по цифрам ++idx. at(idx) ∈ {'e', 'E'} → e_start = idx; ++idx; '-'/'+' → ++idx; по цифрам ++idx; is_digit(at(idx−1)) → is_float = true; иначе idx = e_start. num = символы [start, idx). next_idx = idx. !is_float → from_chars int64 → ec ok → Json(v). from_chars uint64 → ok → Json(u). from_chars double → result_out_of_range → dv = out_of_range_decimal(num, num[0] == '-'); ec != {} || p != end → fail(\"Invalid number\", start). strict_json_ && !isfinite(dv) → fail(\"Out of range float value in strict JSON\", start). return Json(dv).
  - Поля: vector<char32_t> s_; ptrdiff_t len_; bool strict_json_ = false.
- **dump_string(out, s)** — '\"' + append_json_escaped + '\"'.
- **dump_value(out, v, strict_json, depth)** — depth > k_max_dump_depth → JsonDecodeError(\"maximum recursion depth exceeded while encoding JSON\"). out.size() > k_max_dump_bytes → JsonDecodeError(\"JSON output size limit exceeded\"). По type: null → \"null\". boolean → \"true\"/\"false\". number_integer → to_string(int64). number_unsigned → to_string(uint64). number_float → isnan → strict ? throw \"NaN is not valid in strict JSON\" : \"NaN\"; isinf → strict ? throw \"Infinity is not valid in strict JSON\" : \"-Infinity\"/\"Infinity\"; иначе float_repr(d). string → dump_string. array → '[' + элементы через ',' + ']'. object → '{' + dump_string(key) + ':' + dump_value + ',' + '}'. default → invalid_argument(\"json_dumps: unsupported value\"). В конце: out.size() > k_max_dump_bytes → throw.
- **repr_value(out, v, depth)** — depth > k_max_json_depth → out += \"...\"; return. out.size() > k_max_dump_bytes → JsonDecodeError(\"repr output size limit exceeded\"). По type: null → \"None\". boolean → \"True\"/\"False\". integer/unsigned → to_string. float → float_repr. string → str_repr. array → '[' + элементы через \", \" + ']'. object → '{' + str_repr(key) + \": \" + repr + \", \" + '}'. default → \"None\".

### Публичные функции
- **Json json_loads(text, strict_json)** — cps.reserve(text.size()). По cp ∈ uni::utf8_codepoints(text, \"JSON text\"): cps.push_back(char32(cp.value)). catch invalid_argument → throw JsonDecodeError(e.what()). return Scanner(move(cps), strict_json).decode().
- **void append_json_escaped(out, text)** — по ch: '\"' → \\\\\". '\\\\' → \\\\\\\\. '\\n' → \\\\n. '\\r' → \\\\r. '\\t' → \\\\t. '\\b' → \\\\b. '\\f' → \\\\f. c < 0x20 → \\\\u00 + hex. Иначе → сам символ.
- **string json_dumps(value, strict_json)** — out; dump_value(out, value, strict_json, 0); return out.
- **string float_repr(value)** — isnan → \"nan\". isinf → \"-inf\"/\"inf\". == 0.0 → signbit ? \"-0.0\" : \"0.0\". buf[64]; to_chars scientific. sci = buf[0..res.ptr). out: sci[0] == '-' → '-'; i = 1. e = sci.find('e'). digits = sci[i..e) без '.'. exp10 = from_chars(sci[e + (sci[e+1] == '+' ? 2 : 1)..end)). exp10 ∈ [−4, 16) → exp10 ≥ 0: int_len = exp10 + 1; digits.size() ≤ int_len → out += digits + (int_len − size) '0' + \".0\"; иначе digits.substr(0, int_len) + '.' + digits.substr(int_len). exp10 < 0 → \"0.\" + (−exp10 − 1) '0' + digits. return. Иначе out += digits[0]; digits.size() > 1 → '.' + digits.substr(1). out += 'e' + (exp10 < 0 ? '-' : '+'); a = |exp10|; a < 10 → '0'; out += to_string(a). return.
- **string str_repr(text)** — !is_valid_utf8 → cleaned = utf8_lossy(text); text = cleaned. has_single = find('\\'') != npos; has_double = find('\"') != npos. quote = has_single && !has_double ? '\"' : '\\''. out(1, quote). По off: cp = utf8_codepoint_at(text, off, \"string\"); c = cp.value. c == quote || c == '\\\\' → '\\\\' + c. '\\t' → \\\\t. '\\n' → \\\\n. '\\r' → \\\\r. c < 0x20 || c == 0x7F → \\\\x + hex. c < 0x7F → сам символ. is_py_printable(c) → append text.substr(off, cp.length). Иначе width = c ≤ 0xFF ? 2 : c ≤ 0xFFFF ? 4 : 8; префикс \\\\x/\\\\u/\\\\U; по k от width−1 до 0: hex[(c >> 4k) & 15]. off += cp.length. out.push_back(quote). return.
- **string repr(value)** — out; repr_value(out, value, 0); return out.
- **optional<double> parse_float(text)** — ascii = \"\"; reserve. По cp ∈ utf8_codepoints(text, \"float\"): cp.value < 0x80 → push char. is_py_space → push ' '. decimal_value(cp.value) ≥ 0 → push '0' + d. Иначе nullopt. catch invalid_argument → nullopt. is_ws лямбда: ' ' || [\\t, \\r] || [0x1C, 0x1F]. b/e = trim. s = ascii[b..e). t = \"\"; по i: s[i] == '_' → (i == 0 || i + 1 ≥ size || !is_digit(s[i−1]) || !is_digit(s[i+1])) → nullopt; continue. t.push_back. i = 0; negative = false; t[i] ∈ {'+', '-'} → negative = t[i++] == '-'. rest = t.substr(i); tolower по символам. rest == \"inf\"/\"infinity\" → ±inf. rest == \"nan\" → ±NaN. k = mant = 0; по цифрам ++k ++mant. rest[k] == '.' → ++k; по цифрам ++k ++mant. mant == 0 → nullopt. rest[k] == 'e' → ++k; '+'/'-' → ++k; по цифрам ++k ++exp_digits; exp_digits == 0 → nullopt. k != rest.size() → nullopt. num_start = t[0] == '+' ? t.data() + 1 : t.data(). from_chars(num_start, t.data() + size, parsed). result_out_of_range → out_of_range_decimal(t, negative). ec != {} || ptr != end → nullopt. return parsed.
- **bool truthy(value)** — null/discarded → false. boolean → get<bool>. integer → != 0. unsigned → != 0. float → != 0.0. string → !empty. array/object → !empty. binary → !get_binary().empty(). SEPPIA_UNREACHABLE().

## src/text/tokenizer.h (80 строк)

`#pragma once`. Неймспейс seppia::text. Forward: weights::gguf::File.

### struct AddedToken — {int32 id = −1; string content; bool special = false}.
### struct TokenBoundary — {size_t byte = 0; size_t tokens = 0}.
### struct TextPart — {string_view text; bool is_literal = false}.

### class Tokenizer
- **enum class SplitRule : uint8** — {gpt4_o200k, qwen2, cjk_numeric_v1, tekken_v15}.
- static Tokenizer load(const filesystem::path& model_path).
- static Tokenizer from_json(string_view tokenizer_json).
- static Tokenizer from_tekken(string_view tekken_json).
- static Tokenizer from_tiktoken(string_view tiktoken_model, string_view tokenizer_config_json = {}).
- static Tokenizer from_gguf(const weights::gguf::File& file).
- copy/move default; ~Tokenizer().
- vector<int32> encode(string_view text, bool special) const.
- void encode_special(string_view text, vector<int32>& ids, vector<TokenBoundary>* boundaries, size_t byte_base) const.
- void encode_parts(span<const TextPart> parts, vector<int32>& ids) const.
- size_t max_added_token_bytes() const noexcept.
- string decode(span<const int32> ids) const; string decode_lossy(span<const int32>) const.
- string token_bytes(int32) const; string_view token_bytes_view(int32) const noexcept.
- optional<int32> token_id(string_view added_token) const.
- optional<int32> bos_token_id() const noexcept; optional<int32> eos_token_id() const noexcept; span<const int32> eos_token_ids() const noexcept; string_view pre_tokenizer() const noexcept; SplitRule split_rule() const noexcept.
- bool is_special(int32) const noexcept; bool is_added(int32) const noexcept; const vector<AddedToken>& added_tokens() const noexcept; size_t vocab_size() const noexcept.
- Приватно: struct Impl; explicit Tokenizer(shared_ptr<const Impl>) noexcept; поле impl_.

## src/text/tokenizer.cpp (2473 строки)

Реализация Tokenizer: загрузка tokenizer.json / tekken.json / tiktoken.model / GGUF; BPE-merge (hot/cold grid), rank-BPE, added-token buckets, параллельный encode. Неймспейс seppia::text. Зависит от core/{check,math,os,json,string_map}.h, weights/io/{checkpoint,gguf}.h, text/{limits,pretokenize,unicode}.h, nlohmann/json, utf8proc.

### Анонимный неймспейс #1 — константы и таблицы
- using Json = nlohmann::json; StringIdMap = seppia::StringMap<int32>; uni = unicode.
- k_o200k_split_pattern / k_contraction_split_pattern / k_cjk_num_stage0_pattern = \"\\p{N}{1,3}\" (regex-строки GPT-4 o200k / Qwen2 / CJK-numeric).
- k_gguf_token_control = 3; k_gguf_token_user_defined = 4; k_gguf_token_unused = 5; k_max_vocab_id = limits::k_max_vocab_id; k_vacant_key = 1; k_empty_bucket = 0xFFFF; k_safe_mask = 1 << 30; k_id_mask = (1 << 30) − 1; k_no_merge = ~0; k_grid_overflow = 0xFFFE; k_grid_miss = 0xFFFF; k_no_rank = 0xFFFFFFFF; k_word_cache_sets = 4096; k_grid_dim = 512.
- atomic<uint64> g_next_tokenizer_epoch{1}.
- **fast_hash_bytes(data, len)** — h = 0x9E3779B97F4A7C15 ^ (len · 0xBF58476D1CE4E5B9). По 8-байтовым словам: h = rotl(h ^ (w · 0x94D049BB133111EB), 27) · 0xBF58476D1CE4E5B9. Хвост: h ^= tail · 0x94D049BB133111EB. return fmix64(h).
- **pack_key_and_hash(sv, hash_out)** — len ≤ 7 → key = (len << 56) | memcpy-w; hash_out = fmix64(key); return key. Иначе h = fast_hash_bytes; hash_out = h; tag = min(len, 255); return (tag << 56) | (h & 0x00FFFFFFFFFFFFFF).
- **struct FlatByteTable** — Slot{uint64 key = k_vacant_key; int32 id = −1; uint32 reserved} alignas(16), sizeof == 16. vector<Slot> slots(1); uint64 mask.
  - reset(entry_count) — cap = 1; while cap < entry_count·2 → cap <<= 1. slots.assign(cap, Slot{}); mask = cap − 1.
  - insert(sv, id, arena_data, offsets) — key = pack_key_and_hash; idx = h & mask; цикл: s.key == k_vacant_key → s.key = key; s.id = id; true. s.key == key → len ≤ 7 → false; иначе memcmp arena[offsets[id]..offsets[id+1]] == sv → false. idx = (idx + 1) & mask.
  - find(sv, arena_data, offsets) — цикл: k_vacant_key → −1. key match → len ≤ 7 → s.id; иначе memcmp → s.id. idx++.
- **struct AddedTokenBuckets** — Bucket{uchar first_byte; size_t min_token_len; size_t plen; string lcp; uint64 prefix_word, prefix_mask; array<uint32, 256> len_offset, len_count; vector<uint32> lengths_pool}. Поля: arena; offsets; FlatByteTable table; array<uint16, 256> first_byte_to_bucket; vector<Bucket> buckets.
  - **build(added_tokens)** — first_byte_to_bucket.fill(k_empty_bucket); buckets.clear(); arena.clear(); offsets.assign(size + 1, 0). пусто → table.reset(0); return. total_bytes = сумма content.size(); SEPPIA_CHECK ≤ 4 GiB. offsets[i] = arena.size(); arena.append(content). table.reset(size). groups[256]: по i → table.insert(content, i, arena.data(), offsets.data()); groups[first_byte].push_back(i). По b0: grp пуст → continue. first_byte_to_bucket[b0] = buckets.size(). Bucket: first_byte; min_token_len = content[grp.front()].size(); lcp = content[grp.front()]; по idx ∈ grp: min_token_len = min(...); common = LCP(lcp, cur); lcp = lcp.substr(0, common). plen = min(lcp.size(), min_token_len − 1). lcp.assign(lcp.substr(0, plen)). wlen = min(plen, 8); wlen > 0 → memcpy prefix_word; prefix_mask = wlen == 8 ? ~0 : (1 << (wlen·8)) − 1. by_next[256]: nb = content[plen]; by_next[nb].push_back(content.size()). По nb: sort(lens, greater); unique; len_offset[nb] = lengths_pool.size(); len_count[nb] = lens.size(); pool += lens. buckets.push_back.
  - **lookup_added_index(content)** — buckets пуст → −1. table.find(content, arena.data(), offsets.data()).
  - **match_after_lcp(text, pos, b)** — rem = text.size() − pos; rem < min_token_len → −1. nb = text[pos + plen]; count = len_count[nb]; == 0 → −1. По k < count: cand_len = lens[k]; cand_len > rem → continue; idx = table.find(text.substr(pos, cand_len)); idx ≥ 0 → return idx. Иначе −1.
  - **match_at(text, pos, bidx)** — b = buckets[bidx]; rem < min_token_len → −1. plen > 0 → rem ≥ 8 && plen ≤ 8 → chunk = memcpy 8 байт; ((chunk ^ prefix_word) & prefix_mask) != 0 → −1; иначе memcmp(text + pos, lcp.data(), plen) != 0 → −1. return match_after_lcp.
  - **find_next(text, pos, match_pos, added_idx)** — buckets пуст || pos ≥ size → false. buckets.size() == 1 → plen ≥ 2 → цикл: hit = text.find(lcp, pos); npos → false; idx = match_after_lcp(text, hit, b); idx ≥ 0 → match_pos = hit; added_idx = idx; true; pos = hit + 1. Иначе memchr(first_byte) цикл; match_at(text, hit, 0). buckets.size() == 2 → SIMD-поиск двух первых байт (splat0/splat1, has_zero_byte = (v − ones) & ~v & highs); hit → match_at(text, hit, first_byte_to_bucket[text[hit]]). Иначе общий цикл по pos: bidx = first_byte_to_bucket[text[pos]]; k_empty_bucket → continue; match_at.
- **WordCacheSlot** — alignas(32) {uint64 key_lo; uint64 key_hi; int32 ids[4]}; sizeof == 32. **WordCacheSet** — alignas(64) {WordCacheSlot ways[2]}; sizeof == 64.
- **struct WordCache** — {uint64 epoch; vector<WordCacheSet> sets}.
  - ensure_epoch(target) — epoch == target && !sets.empty() → return. sets.empty() → resize(k_word_cache_sets); иначе fill(WordCacheSet{}). epoch = target.
  - pack_piece(piece, key_lo, key_hi_tag) — memcpy min(len, 8) в key_lo; len > 8 → memcpy (len − 8) в key_hi_tag; key_hi_tag |= len << 60.
  - lookup(piece, out) — k_key_mask = ~0x0F00000000000000. pack. idx = fmix64(k_lo ^ fmix64(k_hi_tag)) & (4096 − 1). ways[0] match → count = (key_hi >> 56) & 0xF; out += ids[0..count); true. ways[1] match → swap(ways[0], ways[1]); то же; true. Иначе false.
  - insert(piece, ids, count) — pack; idx. ways[1] = ways[0]. slot.key_lo = k_lo; slot.key_hi = k_hi_tag | (count << 56); slot.ids = ids[0..count); ways[0] = slot.
- **struct MergeEntry** — {uint32 rank = k_no_rank; uint32 left_sym, merged_sym; int32 left_idx = −1, right_idx = −1}.
- **struct RankEntry** — {uint32 start, end; uint32 rank = k_no_rank; int32 left_idx = −1, right_idx = −1}.
- **struct ThreadScratch** — {WordCache word_cache; vector<uint32> symbols; vector<MergeEntry> merge_entries; vector<RankEntry> rank_entries; vector<uint64> cold_keys, hot_heap; string nfc_buf}. thread_local tl_scratch.
- **struct RawMerge** — {int32 left = −1, right = −1, result = −1}.

### class ColdMergeTable
- **struct Slot** — {uint64 key = 0; uint64 val = k_no_merge}.
- **reset(entry_count)** — capacity = 1; while capacity < entry_count·2 → <<= 1. slots_.assign(capacity, Slot{}); mask_ = capacity − 1.
- **bool insert(key, val)** — index = splitmix64(key) & mask_; цикл while slots_[index].val != k_no_merge: key match → false; index = (index + 1) & mask_. slots_[index] = {key, val}; true.
- **uint64 find(key)** — index = splitmix64(key) & mask_; цикл: val == k_no_merge → k_no_merge; key match → slot.val; index++.
- Поля: vector<Slot> slots_(1); uint64 mask_ = 0.

### struct BpeTables
- Поля: bool has_merges = false; bool any_unsafe = false; array<uint32, 256> byte_internal{}; vector<int32> unmap; vector<uint16> top_index; vector<uint64> top_values; ColdMergeTable cold_table.
- **static pack_pair(left, right)** → (left << 32) | right.
- **build(raw_merges, byte_ids_ext, vocab_count, err_prefix)** — has_merges = !raw_merges.empty(). !has_merges → return. SEPPIA_CHECK(raw_merges.size() < 0xFFFFFFFF, \"BPE merge count exceeds 32-bit limit\"). k_unmapped = 0xFFFFFFFF. ext_to_int(vocab_count, k_unmapped); min_prod_rank(vocab_count, k_no_rank). По r: prod = raw_merges[r].result; min_prod_rank[prod] = min(..., r).
  - assign_ext лямбда(ext_id) — ext_to_int[idx] != k_unmapped → оно. Иначе iid = unmap.size(); ext_to_int[idx] = iid; unmap.push_back(ext_id); return iid.
  - По b ∈ [0, 256): byte_internal[b] = assign_ext(byte_ids_ext[b]).
  - products: по ext: min_prod_rank[ext] != k_no_rank && ext_to_int[ext] == k_unmapped → (min_prod_rank[ext], ext). sort. По [rank, ext_id]: assign_ext(ext_id). По rm ∈ raw_merges: assign_ext(left/right/result). SEPPIA_CHECK(unmap.size() < 1 << 30, \"BPE internal vocabulary exceeds 30-bit limit\").
  - num_int = unmap.size(). min_rank_left/min_rank_right(num_int, k_no_rank). По r: ia = ext_to_int[left]; ib = ext_to_int[right]; min_rank_left[ia] = min(..., r32); min_rank_right[ib] = min(..., r32).
  - grid_used = cold_count = 0. По rm: ia/ib; (ia | ib) < k_grid_dim && grid_used < k_grid_overflow → ++grid_used; иначе ++cold_count.
  - top_index.assign(k_grid_dim², k_grid_miss). top_values.reserve(grid_used). cold_table.reset(cold_count).
  - По r: ia/ib/ip = ext_to_int[result]. is_safe = r32 < min_rank_left[ip] && r32 < min_rank_right[ip]. !is_safe → any_unsafe = true. val = (r32 << 32) | (is_safe ? k_safe_mask : 0) | ip. (ia | ib) < k_grid_dim → cell = (ia << 9) | ib. top_index[cell] < k_grid_overflow → throw invalid_argument(err_prefix + \"duplicate merge\"). top_index[cell] == k_grid_miss && top_values.size() < k_grid_overflow → top_index[cell] = top_values.size(); top_values.push_back(val); continue. top_index[cell] = k_grid_overflow. !cold_table.insert(pack_pair(ia, ib), val) → throw duplicate merge.
- **get_value(a, b)** — (a | b) < k_grid_dim → idx = top_index[(a << 9) | b]. idx < k_grid_overflow → top_values[idx]. idx == k_grid_miss → fallthrough. cold_table.find(pack_pair(a, b)).
- **merge_multipass(piece, scratch, ids)** — n = piece.size(). syms.resize(n). prev = byte_internal[piece[0]]. syms[0] = prev. target = k_no_merge. По i ∈ [1, n): cur = byte_internal[piece[i]]; syms[i] = cur; v = get_value(prev, cur); v < target → target = v; prev = cur. len = n. Цикл while target != k_no_merge: target_safe = !any_unsafe || (target & k_safe_mask). prod = target & k_id_mask. write = read = 0. next_target = k_no_merge. prev_pair_val = k_no_merge. prev_was_merge = merged_once = false. Цикл while read < len: read + 1 < len → merged_once && !target_safe → пока read < len: s = syms[read++]; write > 0 → pv = get_value(syms[write−1], s); pv < next_target → next_target = pv; syms[write++] = s. break. Иначе v = get_value(syms[read], syms[read+1]). v == target → write > 0 → pv = get_value(syms[write−1], prod); pv < next_target → next_target = pv. syms[write++] = prod; read += 2; merged_once = prev_was_merge = true; continue. Иначе write > 0 → pv = prev_was_merge ? get_value(syms[write−1], syms[read]) : prev_pair_val; pv < next_target → next_target = pv. syms[write++] = syms[read++]; prev_pair_val = v; prev_was_merge = false. Иначе (read + 1 ≥ len) → write > 0 → pv = prev_was_merge ? get_value(syms[write−1], syms[read]) : prev_pair_val; pv < next_target → next_target = pv. syms[write++] = syms[read++]. len = write; target = next_target. По i < len: ids.push_back(unmap[syms[i]]).
- **merge_hot_cold(piece, scratch, ids)** — n = piece.size(). SEPPIA_CHECK(n ≤ 0x7FFFFFFF, \"BPE piece length exceeds 31-bit limit\"). entries = scratch.merge_entries; cold_keys; hot_heap. entries.resize(n). cold_keys/hot_heap.clear(). По i: entries[i] = MergeEntry{rank = k_no_rank, left_sym = byte_internal[piece[i]], merged_sym = 0, left_idx = i − 1, right_idx = i + 1 < n ? i + 1 : −1}. По i + 1 < n: v = get_value(entries[i].left_sym, entries[i+1].left_sym); v != k_no_merge → rank = v >> 32; entries[i].rank = rank; merged_sym = v & k_id_mask; cold_keys.push_back((rank << 32) | i). sort(cold_keys). cold_pos = 0. heap_cmp = greater<uint64>. Цикл: has_cold = cold_pos < size; has_hot = !hot_heap.empty(); оба false → break. key = has_cold && (!has_hot || cold_keys[cold_pos] ≤ hot_heap.front()) ? cold_keys[cold_pos++] : pop_heap(hot_heap). back. key_rank = key >> 32; idx = key. left = entries[idx]. left.rank != key_rank → continue. ridx = left.right_idx; right = entries[ridx]. left.left_sym = left.merged_sym; left.rank = k_no_rank; right.rank = k_no_rank. next_idx = right.right_idx; left.right_idx = next_idx. next_idx ≥ 0 → entries[next_idx].left_idx = idx. left.left_idx ≥ 0 → prev = entries[left_idx]. pv = get_value(prev.left_sym, left.left_sym). pv != k_no_merge → prev.rank = pv >> 32; prev.merged_sym = pv & k_id_mask; hot_heap.push_back((pr << 32) | left_idx); push_heap. Иначе prev.rank = k_no_rank. next_idx ≥ 0 → nv = get_value(left.left_sym, entries[next_idx].left_sym). nv != k_no_merge → left.rank = nr; left.merged_sym = nv & k_id_mask; hot_heap.push_back((nr << 32) | idx); push_heap. Финал: cur = 0; cur ≥ 0; cur = entries[cur].right_idx → ids.push_back(unmap[entries[cur].left_sym]).

### Хелперы (анонимный неймспейс)
- **require(ok, what)** — !ok → invalid_argument(\"tokenizer.json: unsupported \" + what).
- **has_type(v, name)** — v.is_object() && contains(\"type\") && v[\"type\"] == name.
- **struct PipelineSpec** — {SplitRule split_rule = gpt4_o200k; bool nfc_normalize = false; bool ignore_merges = true}.
- **validate_pipeline(root, model)** — root.contains(\"normalizer\") && !is_null → require(has_type(root[\"normalizer\"], \"NFC\"), \"normalizer (expected none or NFC)\"); nfc_normalize = true. pre = root.at(\"pre_tokenizer\"). require(has_type(pre, \"Sequence\") && contains(\"pretokenizers\") && is_array, \"pre_tokenizer\"). pts = pre[\"pretokenizers\"]. rule = gpt4_o200k; bytes_idx = 1. pts.size() == 2 → split = pts[0]; require(has_type(split, \"Split\") && contains(\"pattern\") && pattern.is_object() && behavior == \"Isolated\" && invert == false, \"pre_tokenizer.Split\"). regex = split[\"pattern\"].value(\"Regex\", \"\"). regex == contraction → qwen2; иначе require(regex == o200k, \"pre_tokenizer.Split\"). pts.size() == 4 → по i < 3: require Split-форма; regex0 == cjk_num_stage0 → require; rule = cjk_numeric_v1; bytes_idx = 3. Иначе require(false, \"pre_tokenizer\"). bytes = pts[bytes_idx]; require(has_type(bytes, \"ByteLevel\") && add_prefix_space == false && use_regex == false, \"pre_tokenizer.ByteLevel\"). require(has_type(root.at(\"decoder\"), \"ByteLevel\"), \"decoder\"). require(has_type(model, \"BPE\"), \"model.type\"). model.contains(\"ignore_merges\") && !is_null → require is_boolean; spec.ignore_merges = get<bool>. Иначе false. require(model.value(\"byte_fallback\", false) == false, \"model.byte_fallback\"). require(!contains(\"dropout\") || is_null, \"model.dropout\"). По {continuing_subword_prefix, end_of_word_suffix}: require(!contains || is_null || == \"\"). spec.split_rule = rule. return spec.
- **byte_to_codepoint()** — map[256]; next = 256. По b: visible = (b ∈ [33, 126]) || (b ∈ [161, 172]) || (b ∈ [174, 255]) → map[b] = visible ? b : next++.
- **build_byte_decoder(b2c)** — unordered_map<int32, char>; reserve(256); по b: emplace(b2c[b], char(b)).
- **try_byte_level_to_bytes(token, decoder, out)** — out.clear(); reserve. По off: cp = utf8_codepoint_at(token, off, \"tokenizer vocabulary\"). decoder.find(cp.value) == end → false. out.push_back(it->second). off += cp.length. return true.
- **byte_level_to_bytes(token, decoder)** — !try → invalid_argument(\"tokenizer vocabulary token outside the byte-level alphabet\"). return bytes.
- **read_gguf_token_id(file, key, vocab_size)** — kv_u64(key) → *u ≥ vocab_size → invalid_argument(\"gguf: out-of-range \" + key); return int32(*u). kv_i64(key) → *i < 0 || ≥ vocab_size → invalid_argument; return int32(*i). Иначе nullopt.
- **read_gguf_token_types(file, expected_count)** — kv_i32_array(\"tokenizer.ggml.token_type\") → size != expected → invalid_argument(\"gguf: tokenizer.ggml.token_type length mismatch\"); return *i32. kv_array → get_if<vector<uint32>> → size mismatch → invalid_argument; out[i] = int32((*u32)[i]). Иначе invalid_argument(\"gguf: tokenizer.ggml.token_type must be an integer array\"). Иначе {}.
- **append_raw_merge(out, by_symbol, left, right, merged, prefix)** — merged = left + right. l/r/m = by_symbol.find(...). Любой end → invalid_argument(prefix + \"merge references a symbol outside the vocabulary\"). out.push_back(RawMerge{l, r, m}).
- **populate_byte_ids(byte_ids, by_symbol, b2c, prefix)** — по b: sym = codepoint_to_utf8(b2c[b]). by_symbol.find(sym) == end → invalid_argument(prefix + \"byte token missing\"). byte_ids[b] = it->second.
- **parse_nonneg_id(src, err)** — пусто → invalid_argument(err). По ch: не цифра → invalid_argument. v = v·10 + digit; v > k_max_vocab_id → invalid_argument. return int32(v).
- **decode_base64_bytes(src)** — пусто || (size & 3) == 1 → invalid_argument(\"tiktoken.model: invalid base64 token\"). val лямбда: A-Z → c − 'A'; a-z → +26; 0-9 → +52; '+' → 62; '/' → 63; иначе −1. buf = 0; bits = 0; pad_count = 0. По ch: '=' → ++pad_count > 2 → invalid_argument; continue. v = val(ch); v < 0 || pad_count > 0 → invalid_argument. buf = (buf << 6) | v; bits += 6. bits ≥ 8 → bits −= 8; out.push_back((buf >> bits) & 0xFF). out.empty() → invalid_argument(\"tiktoken.model: empty base64 token\"). return out.
- **extract_config_token(cfg, key)** — !is_object || !contains(key) → \"\". v string → get. v object && contains(\"content\") && string → get. Иначе \"\".
- **is_all_ascii(s)** — по 8-байтовым словам: (w & 0x8080808080808080) != 0 → false. Хвост побайтно ≥ 0x80 → false. true.

### struct Tokenizer::Impl
- Поля: uint64 epoch = g_next_tokenizer_epoch.fetch_add(1, relaxed); string vocab_arena; vector<uint32> token_offsets; size_t vocab_count = 0; vector<bool> special, added; FlatByteTable vocab_table; BpeTables bpe; mutable unique_ptr<atomic<uint8>[]> foldable; array<int32, 256> byte_ids{}; size_t max_added_bytes = 0; vector<AddedToken> added_tokens; AddedTokenBuckets added_buckets; optional<int32> bos_id, eos_id; vector<int32> eos_ids; SplitRule split_rule = gpt4_o200k; string pre_tokenizer; bool rank_bpe = false, nfc_normalize = false, ignore_merges = false.
- **string_view token_view(id)** — id < 0 || ≥ vocab_count → {}. idx = id. start = token_offsets[idx]; end = token_offsets[idx + 1]. return string_view(arena.data() + start, end − start).
- **int32 find_vocab(sv)** — vocab_table.find(sv, arena.data(), token_offsets.data()).
- **build_vocab_storage(raw_tokens, in_vocab, reject_dup, dup_err)** — vocab_count = raw_tokens.size(). total_bytes = сумма; vocab_entries = count(in_vocab). SEPPIA_CHECK(total_bytes ≤ 4 GiB, \"tokenizer vocab arena exceeds 4 GiB\"). vocab_arena.clear(); reserve(total_bytes + 8). token_offsets.resize(size + 1). По i: offsets[i] = arena.size(); append(raw_tokens[i]). offsets[size] = arena.size(). arena.append(8, '\\0'). vocab_table.reset(vocab_entries). По i: !in_vocab[i] → continue. sv = arena[start..end). !insert(sv, i, ...) && reject_dup → invalid_argument(dup_err). !ignore_merges && !rank_bpe → foldable = make_unique<atomic<uint8>[]>(vocab_count).
- **run_merge_bpe(piece, scratch, ids)** — !bpe.has_merges → по ch: ids.push_back(byte_ids[uch]). Иначе n = piece.size(). use_multipass = n ≤ 8 || (n ≤ 24 && is_all_ascii(piece)). use_multipass → bpe.merge_multipass; иначе bpe.merge_hot_cold.
- **encode_rank_short(piece, ids)** — k_max_rank = INT32_MAX. n = piece.size(). starts[66]; ranks[66]. По i ≤ n: starts[i] = i. rank_pair лямбда(i) — id = find_vocab(data[starts[i]..starts[i+2]); id ≥ 0 ? id : k_max_rank. count = n. По i + 1 < count: ranks[i] = rank_pair(i). ranks[count−1] = k_max_rank. Цикл while count > 1: best_rank = k_max_rank; best_i = 0. По i + 1 < count: ranks[i] < best_rank → best_rank/best_i. best_rank == k_max_rank → break. По i ∈ [best_i+1, count): starts[i] = starts[i+1]; ranks[i] = ranks[i+1]. --count. ranks[best_i] = best_i + 1 < count ? rank_pair(best_i) : k_max_rank. best_i > 0 → ranks[best_i−1] = rank_pair(best_i−1). По i < count: seg_len = starts[i+1] − starts[i]. seg_len == 1 → ids.push_back(byte_ids[data[starts[i]]]). Иначе ids.push_back(find_vocab(data[starts[i]..seg_len])).
- **encode_rank_long(piece, scratch, ids)** — SEPPIA_CHECK(n ≤ 0x7FFFFFFF, \"rank BPE piece length exceeds 31-bit limit\"). entries = rank_entries; cold_keys; hot_heap. entries.resize(n). По i: RankEntry{start = i, end = i + 1, rank = k_no_rank, left_idx = i − 1, right_idx = i + 1 < n ? i + 1 : −1}. По i + 1 < n: id = find_vocab(data + i, 2). id ≥ 0 → entries[i].rank = id; cold_keys.push_back((rank << 32) | i). sort(cold_keys). cold_pos = 0; heap_cmp = greater. Цикл (аналогичен merge_hot_cold, но rank = vocab id): key = cold или pop_heap. left.rank != key_rank → continue. right = entries[left.right_idx]. left.end = right.end; left.rank = k_no_rank; right.rank = k_no_rank; next_idx = right.right_idx; left.right_idx = next_idx; next_idx ≥ 0 → entries[next_idx].left_idx = idx. left.left_idx ≥ 0 → prev; pid = find_vocab(data + prev.start, left.end − prev.start). pid ≥ 0 → prev.rank = pid; hot_heap.push((pid << 32) | left_idx); push_heap. Иначе prev.rank = k_no_rank. next_idx ≥ 0 → nid = find_vocab(data + left.start, entries[next_idx].end − left.start). nid ≥ 0 → left.rank = nid; hot_heap.push((nid << 32) | idx); push_heap. Финал: cur = 0; cur ≥ 0; cur = entries[cur].right_idx → seg_len = end − start; seg_len == 1 → byte_ids; иначе find_vocab.
- **encode_piece(piece, scratch, ids)** — piece.size() == 1 → ids.push_back(byte_ids[piece[0]]); return. found = find_vocab(piece). found ≥ 0 → ignore_merges || rank_bpe → ids.push_back(found); return. st = foldable[found].load(relaxed). st == 1 → ids.push_back(found); return. st == 0 → start_size = ids.size(); run_merge_bpe(piece, scratch, ids); emitted = ids.size() − start_size; is_foldable = emitted == 1 && ids[start_size] == found; foldable[found].store(is_foldable ? 1 : 2, relaxed); !is_foldable && piece.size() ≤ 15 && emitted ∈ [1, 4] → scratch.word_cache.insert(piece, ids.data() + start_size, emitted); return.
  - piece.size() ≤ 15 && scratch.word_cache.lookup(piece, ids) → return. start_size = ids.size(). rank_bpe → piece.size() ≤ 64 ? encode_rank_short : encode_rank_long. Иначе run_merge_bpe. emitted = ids.size() − start_size. piece.size() ≤ 15 && emitted ∈ [1, 4] → word_cache.insert.
- **encode_ordinary_with_scratch(text, scratch, ids)** — пусто → return. scratch.word_cache.ensure_epoch(epoch). ascii = is_all_ascii(text). split_rule == tekken_v15 && !ascii && !is_valid_utf8(text) → цикл: valid_end = off; пока utf8proc_iterate > 0 → valid_end += len. valid_end > off → рекурсивно encode_ordinary_with_scratch(text.substr(off, valid_end − off)); off = valid_end. Иначе ids.push_back(byte_ids[text[off]]); ++off. return.
  - nfc_normalize && !ascii → scratch.nfc_buf = normalize_nfc(text); text = nfc_buf.
  - EmitCtx{self, scratch, out}. scan_pieces(text, split_rule, лямбда: по piece → self->encode_piece(piece, scratch, out), &ctx).
- **encode_ordinary(text, ids)** → encode_ordinary_with_scratch(text, tl_scratch, ids).
- **struct SegmentSpan** — {size_t ord_begin = 0, ord_end = 0; int32 added_id = −1; size_t added_end = 0; bool has_added = false}.
- **struct ChunkSpan** — {uint32 worker_slot = 0; size_t offset = 0, count = 0}.
- **struct alignas(64) WorkerSlab** — {vector<int32> ids}.
- **struct ParallelJob** — {shared_ptr<const Impl> impl; string_view text; span<const WorkChunk> chunks; vector<WorkerSlab> worker_bufs; vector<ChunkSpan> spans; alignas(64) atomic<size_t> next_chunk{0}; alignas(64) atomic<bool> failed{false}; mutex err_mu; exception_ptr first_err; mutex done_mu; condition_variable done_cv; size_t active_workers = 0}.
  - init(owner, src, work_chunks, max_threads) — impl/text/chunks; worker_bufs.resize(max_threads); spans.resize(work_chunks.size()).
- **static int default_pool_threads()** — env::integer(\"SEPPIA_TOKENIZER_THREADS\") → clamp(1, 16). topo = probe_cpu_topology(). effective = usable_physical_cores > 0 ? оно : logical_cpus. cgroup_cpu_quota > 0 → effective = min(effective, quota). return clamp(max(1, effective / 2), 1, 16).
- **static run_job_chunk(job, chunk_idx, worker_slot, scratch)** — try: c = job.chunks[chunk_idx]; buf = worker_bufs[worker_slot].ids. buf.empty() → est_chunks = max(1, chunks.size()/worker_bufs.size() + 1); buf.reserve(est_chunks · (16 Ki / 3) + 64). start = buf.size(). encode_ordinary_with_scratch(text.substr(c.byte_begin, c.byte_end − c.byte_begin), scratch, buf). spans[chunk_idx] = ChunkSpan{worker_slot, start, buf.size() − start}. catch → lock err_mu; !first_err → first_err = current_exception(); failed.store(true, release).
- **class EncodePool** — ctor: max_threads_ = default_pool_threads(). ~EncodePool: lock mu_; stop_ = true; cv_.notify_all(); join workers.
  - max_threads() → max_threads_.
  - dispatch(job): lock mu_; ensure_started_locked(); queue_.push_back(&job). cv_.notify_all(). Цикл while !job.failed(acquire): idx = next_chunk.fetch_add(1, relaxed); idx ≥ chunks.size() → break; run_job_chunk(job, idx, 0, tl_scratch). lock mu_: find queue_; erase. lock job.done_mu; done_cv.wait(active_workers == 0). job.failed(acquire) → err = first_err; err → rethrow_exception.
  - ensure_started_locked(): started_ || max_threads_ ≤ 1 → return. started_ = true. bg_count = max_threads_ − 1. workers_.emplace_back(worker_loop(slot)) × bg_count.
  - worker_loop(worker_slot): ThreadScratch scratch. Цикл: unique_lock mu_; cv_.wait(stop_ || !queue_.empty()); stop_ && queue_.empty() → return. cand = queue_.front(). cand->failed(acquire) → pop_front; continue. idx = cand->next_chunk.fetch_add(1). idx ≥ chunks.size() → pop_front; continue. idx + 1 ≥ chunks.size() → pop_front. lock cand->done_mu; ++active_workers. job = cand; first_idx = idx; break. run_job_chunk(*job, first_idx, worker_slot, scratch). Цикл while !job->failed(acquire): idx = fetch_add; ≥ size → break; run_job_chunk. lock done_mu; --active_workers == 0 → done_cv.notify_one().
  - Поля: max_threads_ = 1; started_ = false; stop_ = false; mu_; cv_; deque<ParallelJob*> queue_; vector<thread> workers_.
- **static EncodePool& encode_pool()** — static pool.
- **static append_span(job, chunk_idx, ids)** — sp = job.spans[chunk_idx]. sp.count == 0 → return. src = worker_bufs[sp.worker_slot].ids.data() + sp.offset. ids.insert(end, src, src + count).
- **static encode_ordinary_dispatch(self, text, ids)** — пусто → return. pool = encode_pool(). text.size() ≥ k_parallel_min_bytes && pool.max_threads() > 1 → chunks.reserve(text.size()/16 Ki + 2); split_ordinary_chunks(text, 0, 0, self->split_rule, chunks). chunks.size() > 1 → job.init(self, text, chunks, max_threads); pool.dispatch(job). total = сумма sp.count. ids.reserve(ids.size() + total). По i: append_span(job, i, ids). return. Иначе self->encode_ordinary(text, ids).

### Анонимный неймспейс #2 — JSON-helpers
- **append_unique_eos(dst, id, vocab_count)** — id < 0 || ≥ vocab_count → return. find == end → push_back.
- **parse_json_token_id_list(j, key, dst, vocab_count)** — !is_object → return. it = j.find(key); end → return. is_number_integer → v ≥ 0 && < vocab_count → append_unique_eos. is_array → по elem: number_integer && валиден → append_unique_eos.
- **parse_json_single_id(j, key, vocab_count)** — !is_object → nullopt. it == end || !number_integer → nullopt. v < 0 || ≥ vocab_count → nullopt. return int32(v).
- **parse_json_token_str(j, key)** — !is_object → nullopt. it == end → nullopt. is_string → get. is_object → contains(\"content\") && string → get. Иначе nullopt.
- **parse_checked_json_token_id(val, context)** — !number_integer → invalid_argument(context + \": token id must be an integer\"). raw < 0 || ≥ k_max_vocab_id → invalid_argument(context + \": token id out of range [0, \" + (k_max_vocab_id − 1) + \"]\"). return int32(raw).

### Tokenizer
- **ctor/dtor** — Tokenizer(shared_ptr<const Impl>) noexcept; ~Tokenizer() = default.
- **load(model_path)** — resolved = checkpoint::resolve_model_path(model_path). try_load_sidecar лямбда: tokenizer.json → from_json. tekken.json → from_tekken. tiktoken.model → from_tiktoken(model, tokenizer_config.json.value_or(\"\")). Иначе nullopt.
  - pg = checkpoint::open_gguf_meta(resolved) → pg->gguf->kv_string_array(\"tokenizer.ggml.tokens\") != null → return from_gguf(**pg). Иначе loaded = try_load_sidecar(); !loaded → return from_gguf(**pg). Иначе loaded = try_load_sidecar().
  - tok = loaded.has_value() ? move(*loaded) : from_json(os::read_text((is_directory(resolved) ? resolved : resolved.parent_path()) / \"tokenizer.json\")).
  - mut = const_cast<Impl*>(tok.impl_.get()); null → return tok.
  - resolve_token_str_id лямбда: пусто → nullopt. idx = added_buckets.lookup_added_index(token_str); idx ≥ 0 → added_tokens[idx].id. Иначе по id < vocab_count: token_view(id) == token_str → id. Иначе nullopt.
  - apply_meta_ids лямбда(filename): text = read_optional_meta_text(resolved, filename); !has_value → return. try: root = parse::json_checked<Json>(*text). text_obj = root.is_object() && contains(\"text_config\") && is_object ? root[\"text_config\"] : root. !bos_id.has_value() → bos_id = parse_json_single_id(root, \"bos_token_id\", vocab_count); !has_value → text_obj аналогично; !has_value → bos_s = parse_json_token_str(root, \"bos_token\"); !has_value → text_obj аналогично; has_value → bos_id = resolve_token_str_id(*bos_s). parse_json_token_id_list(root/text_obj, \"eos_token_id\", eos_ids, vocab_count). По {&root, &text_obj}: eos_s = parse_json_token_str → resolve_token_str_id → append_unique_eos. catch exception → пусто.
  - apply_meta_ids(\"generation_config.json\"); (\"config.json\"); (\"tokenizer_config.json\"). !eos_id.has_value() && !eos_ids.empty() → eos_id = eos_ids.front(). Иначе eos_id.has_value() → append_unique_eos(eos_ids, *eos_id, vocab_count). return tok.
- **from_tekken(tekken_json)** — root = parse::json_checked. !is_object || !contains(\"config\") || !is_object || !contains(\"vocab\") || !is_array → invalid_argument(\"tekken.json: missing config or vocab\"). cfg = root[\"config\"]. num_special = cfg.value(\"default_num_special_tokens\", 1000). < 0 || > k_max_vocab_id → invalid_argument. vocab пуст → invalid_argument(\"tekken.json: empty vocab\").
  - max_id = num_special − 1. cfg.contains(\"num_vocab_tokens\") && number_integer → nvt ≤ 0 || > k_max_vocab_id → invalid_argument; max_id = max(max_id, nvt − 1).
  - По item ∈ vocab: !object || !contains(\"rank\") || !number || !contains(\"token_bytes\") || !string → invalid_argument(\"tekken.json: malformed vocab entry\"). rank < 0 || > k_max_vocab_id − num_special → invalid_argument. id = rank + num_special. bytes = decode_base64_bytes(token_bytes). max_id = max(max_id, id). vocab_entries.emplace_back(id, bytes).
  - root.contains(\"special_tokens\") → !is_array → invalid_argument. По item: malformed → invalid_argument(\"tekken.json: malformed special_tokens entry\"). rank < 0 || ≥ num_special → invalid_argument(\"tekken.json: special token rank out of range\"). t.id = rank; t.content = token_str; t.special = value(\"is_control\", true). content пуст → continue. parsed_specials.push_back.
  - size = max_id + 1. impl = make_shared<Impl>. rank_bpe = true; split_rule = tekken_v15; pre_tokenizer = \"tekken\". special/added.assign(size, false). По id < num_special && < size → special[id] = true.
  - По [id, bytes] ∈ vocab_entries: idx = id. present[idx] → invalid_argument(\"tekken.json: duplicate vocab rank\"). present/in_vocab = true. bytes.size() == 1 → byte_ids[b] = id; seen_byte[b] = true. raw_tokens[idx] = bytes. По b: !seen_byte → invalid_argument(\"tekken.json: byte token missing\").
  - По t ∈ parsed_specials: idx = t.id. present[idx] → invalid_argument(\"tekken.json: duplicate special token rank\"). present = true; raw_tokens[idx] = t.content; special[idx] = t.special; added[idx] = true; max_added_bytes = max(...); added_tokens.push_back.
  - build_vocab_storage(raw_tokens, in_vocab, true, \"tekken.json: duplicate vocab bytes\"). added_buckets.build(added_tokens). lookup_added_index(\"<s>\") ≥ 0 → bos_id. lookup(\"</s>\") ≥ 0 → eos_id; eos_ids.push_back. return Tokenizer(move(impl)).
- **from_tiktoken(tiktoken_model, tokenizer_config_json)** — impl->rank_bpe = true; split_rule = qwen2.
  - base_entries.reserve(min(model.size()/6 + 1, 262144)). max_id = −1. По строкам (split '\\n', remove '\\r'): пусто → continue. sp = line.find(' '); sp == npos || sp == 0 || sp + 1 ≥ size → invalid_argument(\"tiktoken.model: malformed line\"). rank = parse_nonneg_id(line.substr(sp + 1), \"tiktoken.model: invalid rank\"). base_entries.emplace_back(rank, decode_base64_bytes(line.substr(0, sp))). max_id = max. пусто → invalid_argument(\"tiktoken.model: empty vocabulary\").
  - !config.empty() → cfg = parse::json_checked. cfg.is_object() → contains(\"pretokenize_regex\") && is_string → regex == o200k → gpt4_o200k; == contraction → qwen2. contains(\"added_tokens_decoder\") && is_object → по item: t.id = parse_nonneg_id(item.key(), ...); t.content = a.at(\"content\"); t.special = contains(\"special\") && is_boolean && get<bool>. content пуст → continue. max_id = max; parsed_added.push_back.
  - size = max_id + 1. special/added.assign(size, false). По [rank, bytes]: bytes.empty() → invalid_argument(\"tiktoken.model: empty vocab token\"). present[idx] → invalid_argument(\"tiktoken.model: duplicate rank\"). present/in_vocab = true. bytes.size() == 1 → byte_ids[b] = rank; seen_byte. raw_tokens[idx] = bytes. По b: !seen_byte → invalid_argument(\"tiktoken.model: byte token missing\").
  - По t ∈ parsed_added: present[idx] → raw_tokens[idx] != t.content → invalid_argument(\"tokenizer_config.json: added token overlaps vocabulary\"); in_vocab[idx] = false. present = true; raw_tokens[idx] = t.content; special/added = ...; max_added_bytes; added_tokens.push_back.
  - build_vocab_storage(raw_tokens, in_vocab, true, \"tiktoken.model: duplicate token bytes\"). added_buckets.build.
  - cfg.is_object() → bos = extract_config_token(cfg, \"bos_token\"); !empty → idx = lookup; idx ≥ 0 → bos_id. eos аналогично → eos_id + append_unique_eos.
  - return Tokenizer(move(impl)).
- **from_json(tokenizer_json)** — root = parse::json_checked. model = root.at(\"model\"). spec = validate_pipeline(root, model). b2c = byte_to_codepoint(). byte_decoder = build_byte_decoder(b2c). impl: split_rule/nfc_normalize/ignore_merges = spec. vocab = model.at(\"vocab\"); !is_object → invalid_argument(\"tokenizer.json: model.vocab must be an object\"). added_arr = root.at(\"added_tokens\"); !is_array → invalid_argument. by_symbol.reserve(vocab.size()). max_id = −1. По item ∈ vocab.items(): id = parse_checked_json_token_id(item.value(), \"tokenizer.json: vocab\"). !emplace(key, id).second → invalid_argument(\"tokenizer.json: duplicate token\"). max_id = max. По a ∈ added_arr: id = parse_checked_json_token_id(a.at(\"id\"), \"tokenizer.json: added_tokens\"); max_id = max.
  - size = max_id + 1. special/added.assign(size, false). По [symbol, id] ∈ by_symbol: symbol.empty() → invalid_argument(\"tokenizer.json: empty vocabulary token\"). present[idx] → invalid_argument(\"tokenizer.json: duplicate vocabulary id\"). present/in_vocab = true. raw_tokens[idx] = byte_level_to_bytes(symbol, byte_decoder).
  - По a ∈ added_arr: t.id = parse_checked; t.content = a.at(\"content\"); t.special = a.at(\"special\"). content.empty() || single_word || lstrip || rstrip || normalized → invalid_argument(\"tokenizer.json: unsupported added token \" + content). present[index] → raw_tokens[index] != t.content → invalid_argument(\"tokenizer.json: added token overlaps the vocabulary\"); in_vocab[index] = false. present = true; raw_tokens[index] = t.content; special/added; max_added_bytes; added_tokens.push_back.
  - build_vocab_storage(raw_tokens, in_vocab, false, \"\"). added_buckets.build.
  - merges = model.at(\"merges\"). По item: is_array && size == 2 → left/right = item[0]/item[1]. Иначе pair = get<string>(); space = find(' '); npos → invalid_argument(\"tokenizer.json: malformed merge\"); left/right = substr(0, space)/substr(space + 1). append_raw_merge(raw_merges, by_symbol, left, right, merged, \"tokenizer.json: \"). populate_byte_ids(impl->byte_ids, by_symbol, b2c, \"tokenizer.json: \"). impl->bpe.build(raw_merges, impl->byte_ids, impl->vocab_count, \"tokenizer.json: \"). return Tokenizer(move(impl)).
- **from_gguf(file)** — model_kind = file.kv_string(\"tokenizer.ggml.model\") → low = ascii_lower; low != \"gpt2\" && != \"bpe\" → invalid_argument(\"gguf: unsupported tokenizer.ggml.model '<x>' (SentencePiece/non-BPE GGUF tokenizers are not supported; expected 'gpt2')\"). tokens = kv_string_array(\"tokenizer.ggml.tokens\"); null || empty → invalid_argument(\"gguf: missing tokenizer.ggml.tokens\"). vocab_size = tokens->size(); > k_max_vocab_id → invalid_argument(\"gguf: tokenizer.ggml.tokens exceeds maximum vocab size\"). token_types = read_gguf_token_types(file, vocab_size). b2c/byte_decoder.
  - impl: special/added.assign(vocab_size, false). bos_id = read_gguf_token_id(file, \"tokenizer.ggml.bos_token_id\", vocab_size). eos_id аналогично; has_value → append_unique_eos. eot = read_gguf_token_id(file, \"tokenizer.ggml.eot_token_id\", vocab_size) → append_unique_eos; !eos_id.has_value() → eos_id = *eot.
  - pre = kv_string(\"tokenizer.ggml.pre\") → pre_tokenizer = *pre. starts_with(\"qwen\") → qwen2. == \"joyai-llm\" → cjk_numeric_v1. == \"tekken\" || starts_with(\"tekken-\") → tekken_v15.
  - По i: symbol = (*tokens)[i]; ttype = token_types.empty() ? 0 : token_types[i]. ttype ∈ {control, unused} → is_added = is_special = true. ttype == user_defined → is_added = true; is_special = false. token_types.empty() → looks_special = (size ≥ 5 && starts_with(\"<|\") && ends_with(\"|>\")) || == \"<s>\" || == \"</s>\" || == \"[INST]\" || == \"[/INST]\" || (size ≥ 8 && starts_with(\"<\\xef\\xbd\\x9c\") && ends_with(\"\\xef\\xbd\\x9c>\")); looks_special || !try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes) → is_added = is_special = true.
  - is_added_token → symbol.empty() → invalid_argument(\"gguf: empty added token\"). raw_tokens[i] = symbol; special[i] = is_special; added[i] = true; max_added_bytes; added_tokens.push_back({id, symbol, is_special}). Иначе !try_byte_level_to_bytes → invalid_argument(\"gguf: vocabulary token outside the byte-level alphabet\"). by_symbol.emplace(symbol, id); in_vocab[i] = true; raw_tokens[i] = move(decoded_bytes).
  - build_vocab_storage(raw_tokens, in_vocab, false, \"\"). added_buckets.build.
  - merges = kv_string_array(\"tokenizer.ggml.merges\") → по pair: space = find(' '); npos → invalid_argument(\"gguf: malformed merge\"). append_raw_merge(..., \"gguf: \"). populate_byte_ids(..., \"gguf: \"). bpe.build(raw_merges, byte_ids, vocab_count, \"gguf: \"). return Tokenizer(move(impl)).
- **encode(text, special)** — ids; !impl_ || пусто → return ids. text.size() < k_parallel_min_bytes → ids.reserve(size/3 + 1). !special → Impl::encode_ordinary_dispatch(impl_, text, ids); return ids. encode_special(text, ids, null, 0); return ids.
- **encode_special(text, ids, boundaries, byte_base)** — !impl_ || пусто → return. added_buckets.buckets.empty() → encode_ordinary_dispatch; return. pool = encode_pool(). text.size() < k_parallel_min_bytes || pool.max_threads() ≤ 1 → одиночный проход: ordinary_begin = pos = 0. Цикл find_next(text, pos, match_pos, added_idx): match_pos > ordinary_begin → encode_ordinary(text.substr(ordinary_begin, match_pos − ordinary_begin), ids). token = added_tokens[added_idx]; ids.push_back(token.id); pos = match_pos + content.size(); ordinary_begin = pos; boundaries → push_back(TokenBoundary{byte_base + pos, ids.size()}). ordinary_begin < size → encode_ordinary(substr(ordinary_begin), ids). return.
  - Иначе параллельно: segments; total_ordinary_bytes = 0; ordinary_begin = pos = 0. Цикл find_next: next_pos = match_pos + content.size(); total_ordinary_bytes += match_pos − ordinary_begin; segments.push_back(SegmentSpan{ordinary_begin, match_pos, token.id, next_pos, true}); pos = next_pos; ordinary_begin = next_pos. ordinary_begin < size → total_ordinary_bytes += size − ordinary_begin; segments.push_back(SegmentSpan{ordinary_begin, size, −1, size, false}).
  - chunks; total_ordinary_bytes ≥ k_parallel_min_bytes → chunks.reserve(...); по s: seg.ord_end > seg.ord_begin → split_ordinary_chunks(text.substr(ord_begin, ord_end − ord_begin), ord_begin, s, split_rule, chunks).
  - chunks.size() ≤ 1 → по seg: ord_end > ord_begin → encode_ordinary(substr); seg.has_added → ids.push_back(added_id); boundaries → push_back({byte_base + added_end, ids.size()}). return.
  - Иначе job.init(impl_, text, chunks, pool.max_threads()); pool.dispatch(job). total_tokens = сумма sp.count + has_added. ids.reserve(ids.size() + total_tokens). cidx = 0. По s: while cidx < chunks.size() && chunks[cidx].seg_index == s → append_span(job, cidx++, ids). segments[s].has_added → ids.push_back(added_id); boundaries → push_back.
- **encode_parts(parts, ids)** — !impl_ || пусто → return. total_bytes = сумма; == 0 → return. ordinary_buf.reserve(total_bytes). has_added = !added_buckets.buckets.empty(). По part: пусто → continue. part.is_literal || !has_added → ordinary_buf.append(part.text); continue. ordinary_begin = pos = 0. Цикл find_next(part.text, pos, match_pos, added_idx): match_pos > ordinary_begin → append substr(ordinary_begin, match_pos − ordinary_begin). !ordinary_buf.empty() → encode_ordinary_dispatch(impl_, ordinary_buf, ids); ordinary_buf.clear(). token = added_tokens[added_idx]; ids.push_back(token.id); pos = match_pos + content.size(); ordinary_begin = pos. ordinary_begin < part.text.size() → append substr(ordinary_begin). В конце: !ordinary_buf.empty() → encode_ordinary_dispatch.
- **max_added_token_bytes()** → impl_ ? max_added_bytes : 0.
- **decode(ids)** — !impl_ || пусто → \"\". total_bytes = сумма (offsets[idx+1] − offsets[idx]) по валидным id. out(total_bytes + 8, '\\0'). По id: валиден → start/len; len ≤ 8 → memcpy 8 байт word в dst; иначе memcpy len. dst += len. out.resize(total_bytes); return out.
- **decode_lossy(ids)** — out = decode(ids). is_all_ascii(out) || is_valid_utf8(out) → out. Иначе utf8_lossy(out).
- **token_bytes(id)** → string(token_bytes_view(id)). **token_bytes_view(id)** → impl_ ? impl_->token_view(id) : {}.
- **token_id(added_token)** — !impl_ → nullopt. idx = added_buckets.lookup_added_index(added_token); idx < 0 → nullopt. return added_tokens[idx].id.
- **bos_token_id()/eos_token_id()/eos_token_ids()/pre_tokenizer()/split_rule()** → impl_ ? поле : default.
- **is_special(id)/is_added(id)** — impl_ && id ≥ 0 && < size && special/added[id].
- **added_tokens()** → impl_ ? поле : static k_empty. **vocab_size()** → impl_ ? vocab_count : 0.

## src/text/tool_args.h (44 строки)

`#pragma once`. Неймспейс seppia::text. Зависит от text/chat.h, nlohmann/json.

### struct ParamKind — {bool is_string = false; bool is_nullable = false}.
### struct ToolSchemaView — {const ordered_json* schema = null; const ordered_json* root = null}.

### Объявления
- [[nodiscard]] ToolSchemaView find_tool_param_schema(tools, function, param).
- [[nodiscard]] bool tool_has_schema_properties(tools, function).
- [[nodiscard]] ParamKind classify_tool_param(tools, function, param, optional<bool> attr = nullopt).
- [[nodiscard]] bool may_be_nullable_literal(raw, const TagToolSpec&) noexcept.
- [[nodiscard]] string collapse_repeated_tool_name(tools, name).
- [[nodiscard]] string coerce_tool_args(tools, function, param, raw, bool force_non_string = false).

## src/text/tool_args.cpp (363 строки)

Реализация классификации параметров инструментов по JSON-схемам. Неймспейс seppia::text. Зависит от core/parse.h, text/{chat_internal,limits,pyjson}.h.

### Анонимный неймспейс
- **const Json& function_object(tool)** — func = get_field(tool, \"function\"); func object → *func; иначе tool.
- **string_view declared_name(func)** — name = get_field(func, \"name\"); string → string_view; иначе {}.
- **bool is_namespace(tool)** — type = get_field(tool, \"type\"); != null && *type == \"namespace\".
- **bool is_dotted_repeat(name, unit)** — unit.empty() || !name.starts_with(unit) → false. name.remove_prefix(unit.size()). Цикл while name.starts_with('.') && name.substr(1).starts_with(unit) → name.remove_prefix(unit.size() + 1). return name.empty().
- **const Json* resolve_json_pointer(root, ref)** — ref == \"#\" → &root. !ref.starts_with(\"#/\") → null. cur = &root; pos = 2. Цикл while pos ≤ ref.size(): slash = ref.find('/', pos); raw_seg = slash == npos ? ref.substr(pos) : ref.substr(pos, slash − pos). seg: '~' + '1' → '/'; '~' + '0' → '~'; иначе сам символ. !cur->is_object() → null. it = cur->find(seg); end → null. cur = &*it. slash == npos → break. pos = slash + 1. return cur.
- **const Json* function_params_root(tools, function)** — !tools.is_array() → null. По tool: is_namespace → skip. func = function_object(tool). declared_name(func) != function → skip. params = get_field(func, \"parameters\") ?? get_field(func, \"input_schema\"). params object → params; иначе null.
- **template walk_object_schema(node, root, depth, visited, on_props)** — !node.is_object() || depth > k_max_tool_schema_depth → null. node ∈ visited → null. visited.push_back(&node). finish лямбда — pop_back + return. $ref string → resolve_json_pointer(root, ref) → walk_object_schema(target, root, depth + 1, visited, on_props) → found → finish(found). properties object → hit = on_props(*props) → finish(hit). По comb ∈ {allOf, anyOf, oneOf}: branches array → по branch: walk_object_schema(branch, ...) → found → finish(found). finish(null).
- **bool is_null_only_schema(schema, root, depth, visited)** — !is_object || depth > limit → false. visited → false. push. $ref string && root → resolve → is_null_only_schema(target, ...). type string → == \"null\". type array → !empty && all_of == \"null\". const → c->is_null(). enum array non-empty → all_of is_null. Иначе false.
- **ParamKind classify_schema_impl(schema, root, depth, visited)** — !is_object || depth > limit → {}. visited → {}. push. nullable_field = get_field(\"nullable\"); nullable_flag = boolean && true.
  - $ref string && root → resolve → sub = classify_schema_impl(target, ...); sub.is_string → sub.is_nullable ||= nullable_flag; return sub. Иначе return {}.
  - type string → {*type == \"string\", *type == \"string\" && nullable_flag}.
  - type array → has_str = has_null = nullable_flag; по t: \"null\" → has_null; \"string\" → has_str; иначе return {}. return {has_str, has_str && has_null}.
  - allOf array non-empty → found_str = all_nullable = true; по branch: !is_object → skip; sub = classify_schema_impl(branch); sub.is_string → found_str = true; all_nullable &&= sub.is_nullable. Иначе type string != \"string\" → return {}. found_str → return {true, nullable_flag || all_nullable}.
  - anyOf/oneOf array non-empty → has_str = false; has_null = nullable_flag; по branch: !is_object → return {}; is_null_only_schema → has_null = true; continue; sub = classify_schema_impl; !sub.is_string → return {}; has_str = true; has_null ||= sub.is_nullable. return {has_str, has_str && has_null}.
  - const string → {true, nullable_flag}.
  - type == null && enum array non-empty → по v: null → has_null; string → has_str; иначе return {}. return {has_str, has_str && has_null}.
  - Иначе {}.
- **bool starts_with_or_is_prefix_of_tag(tail, spec)** — по tag ∈ {param_close, invoke_close, param_open}: tag.empty() → skip; tail.starts_with(tag) || tag.starts_with(tail) → true. Иначе false.

### Публичные функции
- **ToolSchemaView find_tool_param_schema(tools, function, param)** — root = function_params_root; null → {}. visited; key = param. found = walk_object_schema(*root, *root, 0, visited, лямбда(props): props.find(key) != end ? &*it : null). return {found, root}.
- **bool tool_has_schema_properties(tools, function)** — root; null → false. visited. return walk_object_schema(..., лямбда: props.empty() ? null : &props) != null.
- **ParamKind classify_tool_param(tools, function, param, attr)** — attr.has_value() → {*attr, false}. view = find_tool_param_schema; schema == null → {}. visited. return classify_schema_impl(*view.schema, view.root, 0, visited).
- **bool may_be_nullable_literal(raw, spec)** — spec.unwrap_param_newlines && raw.starts_with('\\n') → remove_prefix(1). raw = lstrip_ascii_spaces(raw). пусто → true. k_null = \"null\"; k_none = \"None\". raw.size() ≤ 4 → k_null.starts_with(raw) || k_none.starts_with(raw). raw.starts_with(k_null) || starts_with(k_none) → tail = lstrip_ascii_spaces(raw.substr(4)); return tail.empty() || starts_with_or_is_prefix_of_tag(tail, spec). Иначе false.
- **string collapse_repeated_tool_name(tools, name)** — !tools.is_array() → string(name). collapsed = \"\". consider лямбда(declared): declared.size() > collapsed.size() && is_dotted_repeat(name, declared) → collapsed.assign(declared). По tool: !is_namespace → consider(declared_name(function_object(tool))); continue. ns = declared_name(tool); ns.empty() || !name.starts_with(ns) → continue. members = get_field(tool, \"tools\"); null || !array → continue. prefix = ns + \".\". По member: fn = declared_name(function_object(member)); !fn.empty() → consider(prefix + fn).
  - collapsed.empty() || collapsed == name → string(name). is_ambiguous = any_of(tools): is_namespace && ns.size() ≥ collapsed.size() && name.size() > ns.size() && name.starts_with(ns) && name[ns.size()] == '.'. return is_ambiguous ? string(name) : collapsed.
- **string coerce_tool_args(tools, function, param, raw, force_non_string)** — pk = force_non_string ? ParamKind{} : classify_tool_param(tools, function, param). pk.is_string → pk.is_nullable → lit = trim_ascii(raw); lit == \"null\" || \"None\" → return \"null\". return py::json_dumps(Json(string(raw))).
  - lit = trim_ascii(raw). \"True\" → \"true\". \"False\" → \"false\". \"None\" → \"null\". try: value = py::json_loads(raw, true); !is_number_float() || isfinite(get<double>) → return py::json_dumps(value, true). catch JsonDecodeError → пусто. return py::json_dumps(Json(string(raw))).

## src/text/unicode.h (40 строк)

`#pragma once`. Неймспейс seppia::text::unicode. UTF-8 утилиты.

### struct CodepointSpan — {int32 value = 0; size_t offset = 0; size_t length = 0}.

### Объявления
- CodepointSpan utf8_codepoint_at(text, offset, context).
- vector<CodepointSpan> utf8_codepoints(text, context).
- string codepoint_to_utf8(int32 codepoint).
- void append_utf8(string& out, int32 codepoint).
- string utf8_lossy(bytes).
- bool is_valid_utf8(bytes) noexcept.
- size_t utf8_length(text) noexcept; size_t utf8_offset(text, index) noexcept.
- bool is_decimal(int32) noexcept; bool is_regex_space(int32) noexcept; bool is_py_space(int32) noexcept; bool is_py_printable(int32) noexcept; int decimal_value(int32) noexcept.
- string_view py_strip(text); string_view py_lstrip(text) noexcept; string_view py_rstrip(text); string py_lower(text); string normalize_nfc(raw_utf8); string normalize_ngram_key(raw_utf8).

## src/text/unicode.cpp (341 строка)

Реализация UTF-8 утилит через utf8proc. Неймспейс seppia::text::unicode.

### Анонимный неймспейс
- k_replacement = \"\\xEF\\xBF\\xBD\" (U+FFFD).
- **bool decode_utf8_step(s, n, i, next_out)** — b = s[i]. b < 0x80 → next_out = i + 1; true. width = 0; lo = 0x80; hi = 0xBF. b ∈ [0xC2, 0xDF] → width = 2. b == 0xE0 → width = 3; lo = 0xA0. b ∈ [0xE1, 0xEC] || 0xEE || 0xEF → width = 3. b == 0xED → width = 3; hi = 0x9F. b == 0xF0 → width = 4; lo = 0x90. b ∈ [0xF1, 0xF3] → width = 4. b == 0xF4 → width = 4; hi = 0x8F. width == 0 → next_out = i + 1; false. j = i + 1; по k ∈ [1, width): lower = k == 1 ? lo : 0x80; upper = k == 1 ? hi : 0xBF; j ≥ n || s[j] < lower || s[j] > upper → next_out = j; false. next_out = j; true.

### Функции
- **utf8_codepoint_at(text, offset, context)** — offset ≥ size → out_of_range(\"UTF-8 codepoint offset exceeds \" + context). length = utf8proc_iterate(text.data() + offset, size − offset, &codepoint). length < 0 → invalid_argument(\"invalid UTF-8 in \" + context + \": \" + utf8proc_errmsg(length)). length == 0 → invalid_argument(\"truncated UTF-8 sequence in \" + context). return CodepointSpan{codepoint, offset, length}.
- **utf8_codepoints(text, context)** — reserve(text.size()); по offset: cp = utf8_codepoint_at; push_back; offset += length.
- **append_utf8(out, cp)** — u = uint32(cp). u < 0x80 → 1 байт. u < 0x800 → 0xC0 | (u >> 6), 0x80 | (u & 0x3F). u < 0x10000 → 3 байта (0xE0 | u >> 12 и т.д.). u < 0x110000 → 4 байта. Иначе invalid_argument(\"invalid Unicode codepoint\").
- **codepoint_to_utf8(codepoint)** — out; append_utf8; return out.
- **is_valid_utf8(bytes)** — цикл decode_utf8_step; false → false. true.
- **utf8_lossy(bytes)** — reserve(size). По i: decode_utf8_step → true → append bytes[i..next); false → += k_replacement. i = next. return out.
- **utf8_length(text)** — count += (uch & 0xC0) != 0x80.
- **utf8_offset(text, index)** — seen = 0; по i: (text[i] & 0xC0) != 0x80 → seen == index → return i; ++seen. return text.size().
- **is_decimal(cp)** — utf8proc_category(cp) == ND.
- **is_regex_space(cp)** — [0x09, 0x0D] || 0x20 || 0x85 → true. cp < 0x80 → false. Category ZS/ZL/ZP → true. Иначе false.
- **is_py_space(cp)** — [0x1C, 0x1F] || is_regex_space(cp).
- **is_py_printable(cp)** — cp == ' ' → true. Category CC/CF/CS/CO/CN/ZL/ZP/ZS → false. Иначе true.
- **decimal_value(cp)** — '0'–'9' → cp − '0'. !is_decimal → −1. start = cp; while start > 0 && is_decimal(start − 1) → --start. return (cp − start) % 10.
- **py_lstrip(text)** — begin = 0; while begin < size: byte < 0x80 → !is_py_space(byte) → break; ++begin; continue. Иначе utf8proc_iterate; len ≤ 0 || !is_py_space(cp) → break; begin += len. return text.substr(begin).
- **py_strip(text)** — text = py_rstrip(text). begin = 0; while begin < size: cp = utf8_codepoint_at(text, begin, \"string\"); !is_py_space(cp.value) → break; begin += cp.length. return text.substr(begin).
- **py_rstrip(text)** — end = size; while end > 0: begin = end − 1; while begin > 0 && (text[begin] & 0xC0) == 0x80 → --begin. cp = utf8_codepoint_at(text, begin, \"string\"); !is_py_space(cp.value) → break; end = begin. return text.substr(0, end).
- **py_lower(text)** — out.reserve(size). По offset: cp = utf8_codepoint_at(text, offset, \"string\"); offset += cp.length. cp.value == 0x130 → out += \"i\\xCC\\x87\"; continue. Иначе append_utf8(out, utf8proc_tolower(cp.value)). return out.
- **normalize_nfc(raw_utf8)** — пусто → \"\". ascii = все байты < 0x80. ascii || !is_valid_utf8 → string(raw_utf8). len = utf8proc_map(raw_utf8.data(), size, &raw, STABLE | COMPOSE). guard = unique_ptr(raw, free). len < 0 || raw == null → string(raw_utf8). return string(raw, len).
- **normalize_ngram_key(raw_utf8)** — пусто → \"\". !is_valid_utf8 || find(k_replacement) != npos → string(raw_utf8). map_utf8 лямбда(src, opts) → utf8proc_map + guard; len < 0 || null → string(src); иначе string. nfkc = map_utf8(raw_utf8, STABLE | COMPAT | COMPOSE). nfd = map_utf8(nfkc, STABLE | DECOMPOSE). stripped_lower: по cp ∈ nfd: cat = utf8proc_category(cp.value); MN/MC/ME → skip; append_utf8(stripped_lower, utf8proc_tolower(cp.value)). collapsed: по ch ∈ stripped_lower: ' '/'\\t'/'\\r'/'\\n' → !in_ws → push ' '; in_ws = true. Иначе push ch; in_ws = false. k_sentinel = \"\\xEE\\x80\\x80\". collapsed == \" \" → collapsed = k_sentinel. trimmed = py_strip(collapsed). trimmed == k_sentinel → return \" \". return string(trimmed).
