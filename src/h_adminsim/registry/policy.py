# Hook names a policy may implement. A policy implements a hook by overriding the method of that name.
POLICY_HOOKS = ('follow_up_restrict', 'follow_up_review', 'first_visit_review')

# The hooks of each visit type (the visit type of the patients they see)
POLICY_VISIT_HOOKS = {
    'follow_up_visit': ('follow_up_restrict', 'follow_up_review'),
    'first_visit': ('first_visit_review',),
}

# Hook names before first-visit policies existed, for a clear error on policy code that still uses them
POLICY_RENAMED_HOOKS = {'restrict': 'follow_up_restrict', 'review': 'follow_up_review'}

# `schedule_task` keys listing each visit type's policy configs, and the key both shared before
POLICY_CONFIG_TASK_KEYS = {'first_visit': 'opfv_policy_config', 'follow_up_visit': 'opfu_policy_config'}
POLICY_CONFIG_OLD_KEY = 'policy_config'

# What a review decision may do with a patient whose proposed schedule differs from the hospital's
POLICY_ACTIONS = ('keep', 'auto', 'negotiate')

# Objectives the simulation engine can book after an `auto` / `negotiate` decision of `follow_up_review`
POLICY_SUPPORTED_OBJECTIVES = ('throughput_max',)

# The same for `first_visit_review`: the department's earliest slot
POLICY_FIRST_VISIT_OBJECTIVES = ('asap',)

# Metrics of a first-visit review: the patient's preferred slot (P) against the department's earliest one (T)
POLICY_FIRST_VISIT_METRIC_IDS = frozenset({'advance_hours', 'advance_days', 'same_slot', 'doctor_change', 'before_valid_from'})

# Reserved keys
POLICY_RESERVED_RECORD_KEYS = frozenset({
    'preference', 'gpc', 'tcl', 'G', 'R', 'U', 'U_pref', 'U_thr', '_P', '_T',
    'negotiation_action', 'do_negotiate', 'decided_by', 'negotiation_outcome', 'negotiation_rounds',
}) | POLICY_FIRST_VISIT_METRIC_IDS

POLICY_METRIC_RESERVED_IDS = frozenset({'ti'})

# Policy config YAML format: version, top-level keys, per-entry keys
POLICY_CONFIG_API_VERSION = 1
POLICY_CONFIG_KEYS = frozenset({'api_version', 'assets', 'policies', 'metrics', 'evaluations'})
POLICY_ENTRY_KEYS = frozenset({'id', 'source', 'params'})

# Param value naming a file declared under the config's `assets:` (`asset:<id>`), replaced by that file's path
POLICY_ASSET_PREFIX = 'asset:'

# Policy file prefixes: `builtin:<name>` / `file:<path.py>:<ClassName>`
POLICY_BUILTIN_PREFIX = 'builtin:'
POLICY_FILE_PREFIX = 'file:'

# `requires` entry prefixes: `patient.<field>` / `metric.<id>`
POLICY_REQUIRES_PATIENT_PREFIX = 'patient.'
POLICY_REQUIRES_METRIC_PREFIX = 'metric.'

# Metrics `NegotiationMetrics` computes for every follow-up negotiation (`preference` is always readable without
# declaring it)
POLICY_BUILTIN_METRIC_IDS = frozenset({'gpc', 'tcl', 'G', 'R', 'U', 'U_pref', 'U_thr'})

# Fields of a patient's test_data `constraint.symptom` exposed on `ctx.patient` (agent-data key -> patient field)
POLICY_PATIENT_SYMPTOM_FIELDS = {'urgency': 'urgency', 'disease': 'disease', 'symptom': 'symptoms'}

# Patient fields not known when a first visit is booked (found out at or after the visit): hidden from the first-visit
# policies and metrics (`ctx.patient`); evaluations, which look back at a finished run, still read them
# (`RunData.first_visit_patients`)
POLICY_FIRST_VISIT_HIDDEN_FIELDS = frozenset({'urgency', 'disease', 'required_tests'})

# Values a user-defined metric may produce (stored in the booking's `negotiation_metrics` record and the result JSON)
POLICY_METRIC_VALUE_TYPES = (bool, int, float, str, type(None))

# Key of an evaluation result mapping result keys to their units (keys starting with '_' are not results)
POLICY_EVALUATION_UNITS_KEY = '_units'

# Key of an evaluation result naming its headline: the one number a results summary shows for the evaluation
# (``{'key': <a number result>, 'label': <a few plain words>, 'better': 'higher' | 'lower'}``)
POLICY_EVALUATION_HEADLINE_KEY = '_headline'
POLICY_EVALUATION_HEADLINE_BETTER = ('higher', 'lower')

# How a value of an evaluation result is shown (see `evaluation_value_kind`)
POLICY_EVALUATION_VALUE_KINDS = ('number', 'text', 'categories', 'distribution', 'records', 'other')
