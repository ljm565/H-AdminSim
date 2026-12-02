# Severity of a harness `Issue`: an error means the policy cannot run as is, a warning that it runs but likely not as intended
HARNESS_ISSUE_LEVELS = ('error', 'warning')

# Directory generated policies are saved to by default (relative to the cwd)
HARNESS_DEFAULT_POLICY_DIR = 'policies'

# Subdirectory of the policy directory that keeps the previous version of every replaced file
HARNESS_BACKUP_DIR = '.backup'

# Text files a chat may save next to its policies (prompts and other assets declared under a config's `assets:`)
HARNESS_ASSET_EXTS = ('.txt', '.md')

# Per-chat policy folders: request headers carrying the chat id (in order), the folder of requests without one, and the
# marker file inside each folder that records its full chat id
HARNESS_CHAT_ID_HEADERS = ('X-Chat-Id', 'X-OpenWebUI-Chat-Id')
HARNESS_DEFAULT_CHAT_DIR = 'default'
HARNESS_CHAT_MARKER = '.chat_id'

# What user policy code (`file:` sources a chat writes) may use. Simulations run it next to the API keys of the agents'
# models, so it gets no way to the environment, files, the network or other processes: names imported from these
# modules only (`from <module> import <name>`, never a module object), none of these built-in names (or `getattr` /
# `hasattr` with a computed or dunder name), and none of these attributes (escape routes to globals, frames, `sys` /
# `os`, and `str.format`, which can walk attributes). A best-effort guard against casual or accidental access, not a
# sandbox
HARNESS_CODE_MODULES = (
    'abc', 'bisect', 'collections', 'copy', 'dataclasses', 'datetime', 'decimal', 'enum', 'fractions', 'functools',
    'heapq', 'itertools', 'json', 'math', 'numbers', 'operator', 're', 'statistics', 'types', 'typing',
    'h_adminsim.policy', 'h_adminsim.registry', 'h_adminsim.utils',
)
# Names policy code may import from H-AdminSim (`HARNESS_CODE_MODULES` under `h_adminsim`), besides upper-case
# constants: the policy API, not its loaders or file helpers
HARNESS_CODE_H_ADMINSIM_NAMES = (
    'AsapAdvancePolicy', 'CapacityProtectionPolicy', 'Decision', 'Evaluation', 'FirstVisitReviewContext', 'Metric',
    'MetricView', 'PatientView', 'Policy', 'PolicyCompositionError', 'PolicyError', 'PolicyRequirementError',
    'RestrictContext', 'ResultGainPolicy', 'ReviewContext', 'RunData', 'bundled_prompt', 'colorstr', 'log',
)
HARNESS_CODE_FORBIDDEN_NAMES = (
    '__build_class__', '__builtins__', '__import__', '__loader__', '__spec__', 'attrgetter', 'breakpoint', 'compile',
    'copyright', 'credits', 'delattr', 'eval', 'exec', 'exit', 'globals', 'help', 'input', 'license', 'locals',
    'methodcaller', 'open', 'quit', 'setattr', 'vars',
)
HARNESS_CODE_FORBIDDEN_ATTRS = (
    '__base__', '__bases__', '__builtins__', '__closure__', '__code__', '__dict__', '__getattribute__', '__globals__',
    '__import__', '__loader__', '__mro__', '__reduce__', '__reduce_ex__', '__spec__', '__subclasses__',
    '_os', '_sys', 'ag_frame', 'builtins', 'codecs', 'cr_frame', 'environ', 'environb', 'f_back', 'f_builtins',
    'f_globals', 'f_locals', 'format', 'format_map', 'getenv', 'gi_frame', 'import_module', 'modules', 'open', 'os',
    'popen', 'putenv', 'subprocess', 'sys', 'system', 'tb_frame',
)

# Smoke-test inputs, built from the agent data with the simulator's scheduler: cache file (in the policy directory),
# review samples per (preference, urgency, gain kind), most review samples, time budget for building them, how far
# ahead the first open date lies in the shifted restrict snapshot, and the search cap of each sample schedule
HARNESS_SAMPLES_FILE = 'samples.json'
HARNESS_SAMPLES_VERSION = 2    # bump when the way samples are built changes, so caches are rebuilt
HARNESS_SAMPLE_REVIEW_PER_KIND = 1
HARNESS_SAMPLE_REVIEW_MAX = 24
HARNESS_SAMPLE_TIME_BUDGET_S = 60.0
HARNESS_SAMPLE_SHIFT_LEAD_HOURS = 6.0
HARNESS_SAMPLE_SCHEDULE_BUDGET_S = 2.0    # search cap per schedule (stay_min can blow up)
HARNESS_SAMPLE_BUSY_LOADS = (0.5, 0.75, 0.9, 1.0)    # booked share of capacity per date in the busy snapshot
# First-visit smoke-test inputs (`first_visit_review` contexts at the simulation start): cache file, samples per
# (preference, urgency, advance kind), most samples, and the bounds (days) of the advance kinds: the earliest
# appointment is the proposal itself, or less than the first bound earlier, less than the second, or more
HARNESS_FIRST_VISIT_SAMPLES_FILE = 'first_visit_samples.json'
HARNESS_SAMPLE_FIRST_VISIT_PER_KIND = 1
HARNESS_SAMPLE_FIRST_VISIT_MAX = 24
HARNESS_SAMPLE_ADVANCE_BOUNDS = (1.0, 7.0)

# Smoke test: patients per sample context, one per distinct combination of the patient fields the policies read
HARNESS_MAX_PATIENT_VARIANTS = 6

# `describe_data`: most distinct values listed one by one per patient field
HARNESS_DESCRIBE_MAX_VALUES = 10

# Negotiation prompts (the file of `Decision.negotiate(prompt_path)`, the staff agent's system prompt): the `str.format`
# keys the simulator fills (with the negotiation metrics, the deciding policy's record keys and the user metric ids; keep
# in sync with `OutpatientFollowUpScheduling._init_negotiation_agent`), the keys showing the two schedules, and the
# control tags that end a negotiation (accepted / given up, booking the preference / forced, booking the suggestion)
HARNESS_PROMPT_KEYS = (
    'dialogue_history', 'patient_preference', 'patient_preference_explanation', 'time_unit', '_P_summary', '_T_summary',
    'preference', 'gpc', 'tcl', 'G', 'R', 'U', 'U_pref', 'U_thr', '_P', '_T',
    'ti', 'negotiation_action', 'do_negotiate', 'decided_by',
)
HARNESS_PROMPT_SCHEDULE_KEYS = {'suggested': ('_T', '_T_summary'), 'preferred': ('_P', '_P_summary')}
# The same for first-visit negotiation prompts (keep in sync with `OPFVSchedulingSimulation._init_negotiation_agent`;
# the first-visit user metric ids and the deciding policy's record keys are filled too)
HARNESS_FIRST_VISIT_PROMPT_KEYS = (
    'dialogue_history', 'patient_preference', 'patient_preference_explanation', '_P_summary', '_T_summary',
    'preference', 'advance_hours', 'advance_days', 'same_slot', 'doctor_change', 'before_valid_from',
    'negotiation_action', 'do_negotiate', 'decided_by', 'negotiation_outcome', 'negotiation_rounds',
)
HARNESS_FIRST_VISIT_PROMPT_SCHEDULE_KEYS = {'suggested': ('_T_summary',), 'preferred': ('_P_summary',)}
HARNESS_PROMPT_ACCEPT_TAG = '#ACCEPT'
HARNESS_PROMPT_CLOSE_TAGS = ('#KEEP_PREFERENCE', '#FORCE_ACCEPT')

# Bundled staff negotiation prompts (under `h_adminsim/assets/prompts`) a chat can read as references
HARNESS_REFERENCE_PROMPTS = ('staff_fu_negotiation_policy_common_system.txt', 'staff_fu_negotiation_policy_hospital_system.txt',
                             'staff_fv_negotiation_policy_common_system.txt', 'staff_fv_negotiation_policy_hospital_system.txt')

# System prompt for an LLM writing policies with the harness tools (under `h_adminsim/assets/harness`)
HARNESS_SYSTEM_PROMPT = 'system_prompt.md'

# Tool server text the LLM reads (OpenAPI): the server description (the workflow) and the description of each tool
HARNESS_SERVER_DESCRIPTION = """Tools to write scheduling policies (first-visit appointments and follow-up tests) for the H-AdminSim hospital simulator.

Workflow: (1) read `get_policy_api` once before writing any policy; (2) check with `describe_data` that the data holds
what the policy needs, and look at `list_policies` / `read_policy` for existing policies; (3) start from
`make_policy_template` (and `make_metric_template` for a new metric, `make_evaluation_template` for an evaluation of the
runs); (4) write the code and `save_policy` it, which also validates it; (5) fix every error the report lists and save
again with overwrite=true until `ok` is true; (6) check the combined policies with `validate_policy_config`. Never resolve a conflict between policies on your own: describe it and let the
user choose."""
HARNESS_TOOL_DESCRIPTIONS = {
    'get_policy_api': 'The policy API reference (rules, hooks, contexts, Decision, requires, config format, examples). Read it before writing a policy.',
    'describe_data': "What the server's agent data holds for the first-visit and the follow-up patients (each patient field: how many patients have it and which values occur), what the simulator always provides whatever the data (built-in metrics, schedules, hospital state) for each, and the built-in metric ranges in the smoke-test samples. Check it before planning: a rule that needs information neither listed here nor computable from it cannot run on this data.",
    'list_policies': "Policy files (.py), policy configs (.yaml) and text files available now, with whether each can be edited and its path (use the config paths in `schedule_task.opfu_policy_config` / `opfv_policy_config`). Only this chat's own files are editable; the reference configs and the bundled negotiation prompts (`staff_fu_negotiation_policy_*.txt` for follow-ups, `staff_fv_negotiation_policy_*.txt` for first visits, to start your own prompt from) are read only. Other chats' policies are not shown: each chat works on its own. Call it again for every new request: files may have changed.",
    'read_policy': 'The content of a policy file, policy config or text file (e.g. a bundled negotiation prompt).',
    'make_policy_template': 'A runnable policy skeleton (Python code with TODOs) and the policy config that loads it.',
    'make_metric_template': "A user-defined metric skeleton (a `Metric` computing one value per review from the review context of its visit type: `follow_up_visit` for follow-up negotiations, `first_visit` for first-visit reviews; in its own `<name>_metric.py`) and the config listing it under `metrics:`. Use it when no built-in metric measures what a rule needs; save it with the policy that reads it in one `save_policy` call and one config (a metric serves the policies of its own visit type).",
    'make_evaluation_template': "A user-defined evaluation skeleton (an `Evaluation` turning one finished run into results, in its own `<name>_evaluation.py`) and the config listing it under `evaluations:`. Use it to check whether a policy reached its goal or what it cost, after the simulation; save it with the policy (same config) so every run of the policy is evaluated, or alone in a config of its own to evaluate runs already made. Its result is shown on the results dashboard: return numbers, {label: number}, lists of numbers or lists of records (see `Evaluation` in `get_policy_api`).",
    'save_policy': "Save files to this chat's folder in one go and validate them together: the policy's and metrics' Python files (one class kind per file) and text assets such as a negotiation prompt (.txt, declared under the config's `assets:` and passed as `asset:<id>`), with the one config that loads them all. Fix every error in the report and save again with overwrite=true until `ok` is true. Replace a file you did not save in this conversation only after the user agreed; the previous version is kept in `.backup/`.",
    'validate_policy': 'Validate one policy file: syntax, class contract, parameters, purity, and a smoke test of its hooks on sample patients (follow-up and first-visit samples, by the hooks it implements).',
    'validate_policy_config': 'Validate policy configs loaded together in priority order (as a simulation run would) and smoke-test the combined policies.',
}

# Scaffold templates (under `h_adminsim/assets/harness/templates`, `string.Template` placeholders): the policy file,
# the method of each hook, and the user-defined metric file
HARNESS_TEMPLATE_DIR = 'templates'
HARNESS_POLICY_TEMPLATE = 'policy.txt'
HARNESS_HOOK_TEMPLATES = {
    'follow_up_restrict': 'follow_up_restrict_hook.txt',
    'follow_up_review': 'follow_up_review_hook.txt',
    'first_visit_review': 'first_visit_review_hook.txt',
}
HARNESS_METRIC_TEMPLATES = {'follow_up_visit': 'metric.txt', 'first_visit': 'first_visit_metric.txt'}
HARNESS_EVALUATION_TEMPLATE = 'evaluation.txt'
