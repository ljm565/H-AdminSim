import os
import ast
import json
import inspect
import math
import traceback
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from typing import Callable, Iterable, Optional, Union

import h_adminsim
from h_adminsim.registry.errors import PolicyError, PolicyCompositionError, PolicyRequirementError
from h_adminsim.registry.harness import HARNESS_MAX_PATIENT_VARIANTS
from h_adminsim.registry.policy import (
    POLICY_HOOKS,
    POLICY_VISIT_HOOKS,
    POLICY_FILE_PREFIX,
    POLICY_REQUIRES_METRIC_PREFIX,
    POLICY_ASSET_PREFIX,
    POLICY_EVALUATION_UNITS_KEY,
    POLICY_EVALUATION_HEADLINE_KEY,
    POLICY_EVALUATION_HEADLINE_BETTER,
    POLICY_RESERVED_RECORD_KEYS,
)
from h_adminsim.policy.base import Policy, Decision
from h_adminsim.policy.builder import build_policy, load_policy_config
from h_adminsim.policy.context import ReviewContext, FirstVisitReviewContext
from h_adminsim.policy.stack import PolicyStack
from h_adminsim.policy.evaluation import RunData, capacity_table, evaluation_value_kind
from h_adminsim.harness.report import Report, plain_text, summarize_values
from h_adminsim.harness.prompts import check_negotiation_prompt
from h_adminsim.harness.code_check import check_code, config_code_issues
from h_adminsim.harness.samples import sample_contexts, first_visit_sample_contexts, agent_data_digest
from h_adminsim.utils.common_utils import str_to_datetime
from h_adminsim.utils.filesys_utils import get_files, json_load
from h_adminsim.utils.policy_utils import first_visit_patient_records, followup_patient_records, available_patient_fields, thaw

_PACKAGE_DIR = os.path.dirname(os.path.abspath(h_adminsim.__file__))

# Modules whose use in a hook makes it non-deterministic
_NONDETERMINISTIC_MODULES = ('random', 'secrets', 'uuid')



def load_patient_records(agent_data_path: str, visit_type: str = 'follow_up_visit', include_hidden: bool = False) -> list[dict]:
    """
    Patient records (as `ctx.patient` holds them) of every patient of one visit type in the agent data.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        visit_type (str, optional): ``'follow_up_visit'`` or ``'first_visit'``. Defaults to 'follow_up_visit'.
        include_hidden (bool, optional): For first visits, keep the fields hidden from the first-visit policies
                                         (`POLICY_FIRST_VISIT_HIDDEN_FIELDS`), as evaluations see them. Defaults to False.

    Returns:
        list[dict]: The records, one per patient.
    """
    files = [agent_data_path] if agent_data_path.endswith('.json') else get_files(agent_data_path, ext='json')
    records = {}
    for path in files:
        data = json_load(path)
        records.update(first_visit_patient_records(data, include_hidden) if visit_type == 'first_visit'
                       else followup_patient_records(data))
    return list(records.values())



def _user_frame(exc: BaseException, files: Optional[Iterable[str]] = None) -> Optional[str]:
    """
    Location of the innermost traceback frame in user code, as ``file.py:line `code```.

    Args:
        exc (BaseException): The exception.
        files (Optional[Iterable[str]], optional): Absolute paths counted as user code; None counts every file outside
                                                   the h_adminsim package and the import machinery. Defaults to None.

    Returns:
        Optional[str]: The location, or None if no frame is in user code.
    """
    files = {os.path.abspath(f) for f in files} if files is not None else None
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        path = os.path.abspath(frame.filename)
        if files is not None and path not in files:
            continue
        if files is None and (path.startswith(_PACKAGE_DIR) or frame.filename.startswith('<')):
            continue
        code = f" `{frame.line.strip()}`" if frame.line else ''
        return f"{os.path.basename(frame.filename)}:{frame.lineno}{code}"
    return None



def _parse(path: str, report: Report) -> Optional[ast.Module]:
    """
    Parse a policy file, reporting a missing file or a syntax error.

    Args:
        path (str): The Python file.
        report (Report): Report the issues are added to.

    Returns:
        Optional[ast.Module]: The syntax tree, or None on failure.
    """
    if not os.path.isfile(path):
        report.error('file_not_found', f"Policy file not found: {path}")
        return None
    with open(path) as f:
        source = f.read()
    try:
        return ast.parse(source, filename=path)
    except SyntaxError as e:
        report.error('syntax_error', f"{e.msg}: {(e.text or '').strip()}", f"{os.path.basename(path)}:{e.lineno}")
        return None



def _class_names(tree: ast.Module, base: str) -> list[str]:
    """
    Top-level classes of a file that subclass `base` directly.

    Args:
        tree (ast.Module): The file's syntax tree.
        base (str): The base class name (``'Policy'`` or ``'Metric'``).

    Returns:
        list[str]: The class names, in file order.
    """
    names = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [b.id if isinstance(b, ast.Name) else getattr(b, 'attr', None) for b in node.bases]
            if base in bases:
                names.append(node.name)
    return names



def _static_checks(tree: ast.Module, path: str, report: Report) -> None:
    """
    Warn about code that breaks the purity contract: hooks assigning to ``self`` or using ``global``, and imports of
    non-deterministic modules.

    Args:
        tree (ast.Module): The file's syntax tree.
        path (str): The file, for locations.
        report (Report): Report the warnings are added to.
    """
    name = os.path.basename(path)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            used = sorted({m.split('.')[0] for m in modules} & set(_NONDETERMINISTIC_MODULES))
            if used:
                report.warning('nondeterministic', f"Imports {used}; hooks must be pure functions of `ctx` (the same "
                                                   f"input must give the same output).", f"{name}:{node.lineno}")
        if not isinstance(node, ast.ClassDef):
            continue
        for fn in node.body:
            if not (isinstance(fn, ast.FunctionDef) and fn.name in POLICY_HOOKS + ('compute',)):
                continue
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Global):
                    report.warning('stateful_hook', f"`{node.name}.{fn.name}` uses `global`; hooks must not keep state "
                                                    f"across patients.", f"{name}:{sub.lineno}")
                targets = sub.targets if isinstance(sub, ast.Assign) else \
                    [sub.target] if isinstance(sub, (ast.AugAssign, ast.AnnAssign)) else []
                for t in targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self':
                        report.warning('stateful_hook',
                                       f"`{node.name}.{fn.name}` assigns `self.{t.attr}`; hooks must not keep state across "
                                       f"patients (patients run in separate worker processes and runs resume). Compute it "
                                       f"from `ctx` instead.", f"{name}:{sub.lineno}")



def _source_files(stack: PolicyStack) -> dict:
    """
    Source file of every policy, metric and evaluation of a stack.

    Args:
        stack (PolicyStack): The policies.

    Returns:
        dict: ``{absolute path: id}``.
    """
    files = {}
    for obj in stack.policies + stack.metrics + stack.evaluations:
        if obj.source and obj.source.startswith(POLICY_FILE_PREFIX):
            path = obj.source[len(POLICY_FILE_PREFIX):].rpartition(':')[0]
        else:
            path = inspect.getsourcefile(type(obj))
        if path:
            files.setdefault(os.path.abspath(path), obj.id)
    return files



def _check_patient_fields(stack: PolicyStack, report: Report, records: list, label: str,
                          visit_type: str = 'follow_up_visit') -> bool:
    """
    Check that the patient records hold every patient field the stack's policies of one visit type require.

    Args:
        stack (PolicyStack): The policies.
        report (Report): Report a missing field is added to.
        records (list): Patient records of that visit type.
        label (str): Name of the records' origin, for the message.
        visit_type (str, optional): ``'follow_up_visit'`` or ``'first_visit'``. Defaults to 'follow_up_visit'.

    Returns:
        bool: True if every required field is present.
    """
    try:
        stack.check_patient_fields(available_patient_fields(records), where=label, visit_type=visit_type)
        return True
    except PolicyRequirementError as e:
        report.error('missing_patient_fields', e)
        return False



def _with_patient_variants(contexts: list, pool: list, fields: Iterable[str],
                           cap: int = HARNESS_MAX_PATIENT_VARIANTS) -> list[tuple]:
    """
    Every context once per distinct combination of the patient fields the policies read (one patient per combination,
    at most `cap`), so each patient condition is tested against every metric scenario instead of only the patient a
    sample happened to have. Without such fields the contexts are kept as they are.

    Args:
        contexts (list): Review or restrict contexts.
        pool (list): Patient records to pick from.
        fields (Iterable[str]): The patient fields the policies read (``requires``).
        cap (int, optional): Maximum number of patients per context. Defaults to `HARNESS_MAX_PATIENT_VARIANTS`.

    Returns:
        list[tuple]: ``(context, tag)`` pairs; the tag shows the patient's field values (empty without fields).
    """
    fields = sorted(fields)
    if not fields:
        return [(ctx, '') for ctx in contexts]
    variants = {}
    for record in pool:
        key = tuple(json.dumps(record.get(f), sort_keys=True, default=str) for f in fields)
        if key not in variants:
            variants[key] = record
            if len(variants) >= cap:
                break
    tags = {key: ', '.join(f"{f}={v if len(v) <= 30 else v[:27] + '...'}" for f, v in zip(fields, key)) for key in variants}
    return [(replace(ctx, patient=record), tags[key]) for ctx in contexts for key, record in variants.items()]



def _range_text(metric_id: str, summary: dict) -> str:
    """
    One metric's values in the samples, e.g. ```tcl` 0.01-0.59 (median 0.05)``.
    """
    if 'min' not in summary:
        return f"`{metric_id}` {summary.get('values') or 'no number'}"
    text = f"`{metric_id}` {summary['min']:g}-{summary['max']:g} (median {summary['median']:g}"
    return text + (f"; {summary['inf']} infinite)" if summary.get('inf') else ')')


def _never_active_message(policy_id: str, hook: str, samples: int, ranges: Optional[dict] = None,
                          others: Optional[list] = None) -> str:
    """
    Warning text for a policy whose hook did nothing on any sample.

    Args:
        policy_id (str): The policy id.
        hook (str): ``'follow_up_restrict'``, ``'follow_up_review'`` or ``'first_visit_review'``.
        samples (int): Number of samples.
        ranges (Optional[dict], optional): ``{metric id: summarize_values(...)}`` of the metrics the policy reads, over
                                           the samples. Defaults to None.
        others (Optional[list], optional): Ids of the other policies on the same hook, whose overlap with this one the
                                           samples therefore cannot show. Defaults to None.

    Returns:
        str: The message.
    """
    what = (f"`{policy_id}`.follow_up_restrict blocked no (test_code, date) pair in any of the {samples} samples" if hook == 'follow_up_restrict'
            else f"`{policy_id}`.{hook} abstained (returned None) in all {samples} samples")
    text = what + '.'
    if ranges:
        text += f" In the samples, {', '.join(_range_text(m, v) for m, v in ranges.items())}."
    text += (" Check its conditions (comparisons, field values, units, date handling) against these values. Tell the user "
             "it acted on no sample rather than that it will act in a real run, and offer a looser condition or a test "
             "simulation.")
    if others:
        text += (f" Its overlap with {', '.join(f'`{o}`' for o in others)} is unchecked, since no sample shows patients "
                 f"both would decide: work it out from their conditions and tell the user, instead of calling the "
                 f"combination conflict-free.")
    return text



def _decision(policy: Policy, ctx: Union[ReviewContext, FirstVisitReviewContext], hook: str = 'follow_up_review') -> Optional[Decision]:
    """
    What a review policy decides when asked alone. Errors count as abstaining, since the stack run reports them.

    Args:
        policy (Policy): The review policy.
        ctx (Union[ReviewContext, FirstVisitReviewContext]): The context, with every metric the stack computed.
        hook (str, optional): The review hook. Defaults to 'follow_up_review'.

    Returns:
        Optional[Decision]: Its decision, or None if it abstains (or fails).
    """
    try:
        decision = getattr(policy, hook)(ctx.for_policy(policy))
    except Exception:
        return None
    return decision if isinstance(decision, Decision) else None



def _check_prompts(stack: PolicyStack, negotiated: dict, report: Report) -> None:
    """
    Check the negotiation prompts the policies use against what the simulator of their visit type fills: those of the
    `negotiate` decisions in the smoke test, and the prompt files named by parameters (so a policy that negotiated on
    no sample is checked too; one of a `first_visit_review` policy as a first-visit prompt).

    Args:
        stack (PolicyStack): The policies.
        negotiated (dict): ``{(prompt path, visit type): record keys of the decisions using it}`` from the smoke test.
        report (Report): Report the findings are added to.
    """
    prompts = {(os.path.abspath(path), vt): (set(keys), True) for (path, vt), keys in negotiated.items()}
    for policy, described in zip(stack.policies, stack.describe()):
        visit_types = ['first_visit'] if policy.implements('first_visit_review') else []
        if policy.implements('follow_up_review') or not visit_types:
            visit_types.append('follow_up_visit')
        for param, file in (described.get('files') or {}).items():
            for vt in visit_types:
                key = (os.path.abspath(file['path']), vt)
                if 'prompt' in param.lower() and key not in prompts:
                    prompts[key] = (set(), False)
    for (path, vt), (keys, strict) in prompts.items():
        metric_ids = {m.id for m in stack.metrics_of(vt)}
        for level, code, message in check_negotiation_prompt(path, metric_ids | keys, strict=strict, visit_type=vt):
            (report.error if level == 'error' else report.warning)(code, message, path)



def _report_review_conflicts(ids: list, would: Counter, decided: Counter, both: Counter, samples: int, report: Report) -> None:
    """
    Warn about `follow_up_review` policies competing for the same patients: a lower-priority policy hidden by higher ones
    (``review_shadowed``), or two policies that both decide some patients (``review_overlap``). Each warning lists the
    options the user can pick from.

    Args:
        ids (list): The `follow_up_review` policy ids in priority order.
        would (Counter): Samples each policy decides when asked alone.
        decided (Counter): Samples each policy actually decided in the stack.
        both (Counter): ``{(higher id, lower id): samples both would decide}``.
        samples (int): Number of review samples.
        report (Report): Report the warnings are added to.
    """
    shadowed = set()
    for b in ids[1:]:
        if would[b] and not decided[b]:
            shadowed.add(b)
            higher = [a for a in ids[:ids.index(b)] if both[(a, b)]]
            report.warning('review_shadowed',
                           f"`{b}` never decides: on all {would[b]} of {samples} samples where it would decide, the "
                           f"higher-priority {', '.join(f'`{a}`' for a in higher)} {'decides' if len(higher) == 1 else 'decide'} "
                           f"first. Options: (1) put `{b}` "
                           f"before them, (2) make the higher-priority policy return None for those patients, "
                           f"(3) drop `{b}`.")
    for (a, b), n in both.items():
        if b in shadowed:
            continue
        report.warning('review_overlap',
                       f"`{a}` and `{b}` would both decide {n} of {samples} samples; `{a}` decides them (higher "
                       f"priority) and `{b}` only the rest. Options: (1) keep this order, (2) put `{b}` first, "
                       f"(3) narrow one of them so it returns None for those patients.")



def _smoke(stack: PolicyStack, report: Report, review_ctxs: list, restrict_ctxs: list, records: list,
           first_visit_ctxs: list = (), first_visit_records: list = ()) -> None:
    """
    Run the stack's hooks on the sample contexts (twice, to catch non-determinism) and report exceptions, invalid
    outputs, conflicts between policies and policies that never act; the outcomes go to ``report.info['smoke']``.

    Args:
        stack (PolicyStack): The policies.
        report (Report): Report the findings are added to.
        review_ctxs (list): Follow-up review sample contexts.
        restrict_ctxs (list): Restrict sample contexts.
        records (list): Agent-data follow-up patient records; each follow-up context is run with patients covering the
                        values of the patient fields the policies read (see `_with_patient_variants`).
        first_visit_ctxs (list, optional): First-visit review sample contexts. Defaults to ().
        first_visit_records (list, optional): Agent-data first-visit patient records, for the first-visit contexts'
                                              patient variants. Defaults to ().
    """
    review_ctxs, restrict_ctxs = (_with_patient_variants(review_ctxs, records, stack.patient_fields('follow_up_visit')),
                                  _with_patient_variants(restrict_ctxs, records, stack.patient_fields('follow_up_visit')))
    first_visit_ctxs = _with_patient_variants(first_visit_ctxs, first_visit_records, stack.patient_fields('first_visit'))
    files = _source_files(stack)
    problems = {}   # (level, code, message, where) -> sample labels

    def note(level: str, code: str, message: str, sample: str, where: Optional[str] = None) -> None:
        problems.setdefault((level, code, plain_text(message), where), []).append(sample)

    def run(call: Callable, sample: str) -> tuple:
        try:
            return True, call()
        except PolicyRequirementError as e:
            note('error', 'requirement', e, sample, _user_frame(e, files))
        except PolicyError as e:
            note('error', 'bad_output', e, sample, _user_frame(e, files))
        except Exception as e:
            note('error', 'hook_raised', f"{type(e).__name__}: {e}", sample, _user_frame(e, files))
        return False, None

    smoke = report.info.setdefault('smoke', {})
    if stack.follow_up_restrictors:
        blocked = {p.id: [] for p in stack.follow_up_restrictors}
        shared = Counter()      # (a, b) -> samples where both block some same pair
        shared_pairs = Counter()
        for i, (ctx, tag) in enumerate(restrict_ctxs):
            label = f"restrict sample {i}" + (f" ({tag})" if tag else '')
            ok, first = run(lambda: stack.follow_up_restrict_by_policy(ctx), label)
            if not ok:
                continue
            ok, second = run(lambda: stack.follow_up_restrict_by_policy(ctx), label)
            if ok and first != second:
                note('warning', 'nondeterministic', "`follow_up_restrict` returned different pairs for the same input; hooks must be "
                                                    "pure functions of `ctx` (no randomness, no state).", label)
            for pid, pairs in first.items():
                blocked[pid].append(len(pairs))
                unknown = sorted(pairs - set(ctx.test_capacity))
                if unknown:
                    note('warning', 'unknown_pairs', f"`{pid}`.restrict blocked pairs that are not (test_code, date) keys "
                                                     f"of `ctx.test_capacity`, e.g. {unknown[:3]}; check the test code and "
                                                     f"the date format ('YYYY-MM-DD').", label)
            ids = list(first)
            for x, a in enumerate(ids):
                for b in ids[x + 1:]:
                    common = first[a] & first[b]
                    if common:
                        shared[(a, b)] += 1
                        shared_pairs[(a, b)] += len(common)
        smoke['restrict'] = {'samples': len(restrict_ctxs), 'blocked_pairs_per_sample': blocked}
        if not any(level == 'error' for level, *_ in problems):     # a failing hook says nothing about its conditions
            for pid, counts in blocked.items():
                if counts and not any(counts):
                    report.warning('never_active', _never_active_message(pid, 'follow_up_restrict', len(restrict_ctxs)))
        for (a, b), n in shared.items():
            report.warning('restrict_overlap',
                           f"`{a}` and `{b}` block the same (test_code, date) pairs on {n} of {len(restrict_ctxs)} samples "
                           f"({shared_pairs[(a, b)]} pairs). Blocks are combined, so both apply; check that neither was "
                           f"meant to allow what the other blocks.")

    negotiated = {}   # (prompt path, visit type) -> record keys of the decisions negotiating with it

    def review(visit_type: str, hook: str, ctxs: list, compute: Callable, decide: Callable, keys: tuple, label_prefix: str) -> None:
        """
        Smoke-test one review hook and the user metrics of its visit type on that hook's samples.

        Args:
            visit_type (str): The visit type.
            hook (str): Its review hook.
            ctxs (list): ``(context, tag)`` samples.
            compute (Callable): The stack's user-metric computation for the hook.
            decide (Callable): The stack's review for the hook.
            keys (tuple): ``(outcomes key, metric values key)`` in ``report.info['smoke']``.
            label_prefix (str): Sample label prefix.
        """
        reviewers, metrics = stack._by_hook[hook], stack.metrics_of(visit_type)
        if not (reviewers or metrics) or not ctxs:
            return
        outcomes, values = Counter(), {m.id: [] for m in metrics}
        would, decided, both = Counter(), Counter(), Counter()   # per policy / per (higher, lower) pair
        read = {p.id: [r[len(POLICY_REQUIRES_METRIC_PREFIX):] for r in p.requires if r.startswith(POLICY_REQUIRES_METRIC_PREFIX)]
                for p in reviewers}
        seen = {m: [] for ids in read.values() for m in ids}     # values of the metrics the policies read
        errors_before = sum(level == 'error' for level, *_ in problems)
        for i, (ctx, tag) in enumerate(ctxs):
            label = f"{label_prefix} {i}" + (f" ({tag})" if tag else '')
            ok, custom = run(lambda: compute(ctx), label)
            if not ok:
                continue
            for key, value in custom.items():
                values[key].append(value)
            full = replace(ctx, metrics={**ctx.metrics.to_dict(), **custom}) if custom else ctx
            ok, first = run(lambda: decide(full), label)
            if not ok:
                continue
            ok, second = run(lambda: decide(full), label)
            if ok and first != second:
                note('warning', 'nondeterministic', f"`{hook}` returned different decisions for the same input; hooks "
                                                    f"must be pure functions of `ctx` (no randomness, no state).", label)
            outcomes[f"{first.decided_by}: {first.action}" if first.decided_by else 'keep (every policy abstained)'] += 1
            decided[first.decided_by] += 1
            current = full.metrics.to_dict()
            for m in seen:
                seen[m].append(current.get(m))
            alone = {p.id: _decision(p, full, hook) for p in reviewers}   # what each would decide if asked alone
            for d in alone.values():
                if d is not None and d.action == 'negotiate' and d.prompt_path:
                    negotiated.setdefault((d.prompt_path, visit_type), set()).update(d.record)
            wants = [pid for pid, d in alone.items() if d is not None]
            would.update(wants)
            both.update((a, b) for x, a in enumerate(wants) for b in wants[x + 1:])
        outcome_key, values_key = keys
        smoke[outcome_key] = {'samples': len(ctxs), 'outcomes': dict(outcomes)}
        failed = sum(level == 'error' for level, *_ in problems) > errors_before   # a failing hook says nothing about its conditions
        if values:
            smoke[values_key] = {key: summarize_values(v) for key, v in values.items()}
            if not failed:
                for key, summary in smoke[values_key].items():
                    if summary['samples'] > 1 and summary['distinct'] == 1:
                        report.warning('constant_metric',
                                       f"Metric `{key}` has the same value ({values[key][0]!r}) on all {summary['samples']} "
                                       f"samples, so it cannot tell patients apart. Check what it reads and how it "
                                       f"computes the value.")
        if len(reviewers) > 1:
            smoke[outcome_key]['would_decide_alone'] = {p.id: would[p.id] for p in reviewers}
            _report_review_conflicts([p.id for p in reviewers], would, decided, both, len(ctxs), report)
        if not failed:
            for p in reviewers:
                if not would[p.id]:
                    ranges = {m: summarize_values(seen[m]) for m in read[p.id]}
                    others = [o.id for o in reviewers if o.id != p.id]
                    report.warning('never_active', _never_active_message(p.id, hook, len(ctxs), ranges, others))

    review('follow_up_visit', 'follow_up_review', review_ctxs, stack.compute_metrics, stack.follow_up_review,
           ('review', 'metric_values'), 'review sample')
    review('first_visit', 'first_visit_review', first_visit_ctxs, stack.compute_first_visit_metrics,
           stack.first_visit_review, ('first_visit_review', 'first_visit_metric_values'), 'first-visit sample')
    if stack.follow_up_reviewers or stack.first_visit_reviewers:
        _check_prompts(stack, negotiated, report)

    for (level, code, message, where), samples in problems.items():
        more = f", ... ({len(samples)} in total)" if len(samples) > 3 else ''
        text = f"{message} [{', '.join(samples[:3])}{more}]"
        (report.error if level == 'error' else report.warning)(code, text, where or samples[0])



def _sample_booking(ctx: ReviewContext, custom: dict, decision: Decision, outcome: str, restrictions: dict,
                    protected: bool, time: dict) -> dict:
    """
    A follow-up booking as the simulator records it, made from one review sample and the stack's decision on it.

    Args:
        ctx (ReviewContext): The review sample.
        custom (dict): The user metrics computed on it.
        decision (Decision): The stack's decision.
        outcome (str): The negotiation outcome to record (``'none'``, ``'auto'``, ``'accepted'`` or ``'kept'``); the
                       hospital schedule is booked on ``'auto'`` / ``'accepted'``, the preferred one otherwise.
        restrictions (dict): ``{restrict policy id: [[test_code, date], ...]}`` for the booking's tests.
        protected (bool): Whether the run has `follow_up_restrict` policies (a ``capacity_protection`` record is written).
        time (dict): The operating window (``start_hour``, ``time_unit``).

    Returns:
        dict: The booking.
    """
    patient = ctx.patient.to_dict()
    schedules = thaw(ctx.schedules)
    booked = (schedules.get('hospital') if outcome in ('auto', 'accepted') else schedules.get('preferred')) or {}
    tests = [{**{k: v for k, v in t.items() if k not in ('start', 'end')}, 'schedule': [t.get('start'), t.get('end')],
              'status': 'scheduled'} for t in booked.get('test_schedule') or []]
    ready = booked.get('all_results_ready_at')
    visit = (str_to_datetime(ready) + timedelta(days=1)).date().isoformat() if ready else None
    department = patient.get('department')
    metrics = {**ctx.metrics.to_dict(), '_P': schedules.get('preferred'), '_T': schedules.get('hospital'), **custom,
               'ti': None, **decision.record, 'negotiation_action': decision.action,
               'do_negotiate': decision.do_negotiate, 'decided_by': decision.decided_by,
               'negotiation_outcome': outcome, 'negotiation_rounds': 1 if outcome in ('accepted', 'kept') else 0}
    return {
        'visit_type': 'follow_up_visit',
        'patient': patient.get('patient'),
        'attending_physician': patient.get('attending_physician'),
        'department': department[0] if isinstance(department, list) and department else department,
        'date': visit,
        'schedule': [time['start_hour'], time['start_hour'] + time['time_unit']] if visit else None,
        'preference': ctx.preference,
        'urgency': patient.get('urgency'),
        'unavailable': patient.get('unavailable'),
        'test': tests,
        'idle_waiting_time': booked.get('idle_waiting_time'),
        'negotiation_metrics': metrics,
        'capacity_protection': {'blocked': sorted({tuple(p) for pairs in restrictions.values() for p in pairs}),
                                'unprotected': None} if protected else None,
        'restrictions': restrictions,
        'status': 'scheduled',
    }



def _sample_first_visit_booking(ctx: FirstVisitReviewContext, custom: dict, decision: Decision, outcome: str) -> dict:
    """
    A first-visit booking as the simulator records it, for a sample context decided by the stack.

    Args:
        ctx (FirstVisitReviewContext): The sample.
        custom (dict): The first-visit user metric values.
        decision (Decision): The stack's decision.
        outcome (str): The negotiation outcome (``'auto'`` / ``'accepted'`` book the earliest appointment).

    Returns:
        dict: The booking.
    """
    patient = ctx.patient.to_dict()
    schedules = thaw(ctx.schedules)
    moved = outcome in ('auto', 'accepted') and not ctx.metrics.to_dict().get('same_slot')
    booked = schedules['hospital'] if outcome in ('auto', 'accepted') else schedules['preferred']
    department = patient.get('department')
    metrics = {**ctx.metrics.to_dict(), '_P': schedules['preferred'], '_T': schedules['hospital'], **custom,
               **decision.record, 'negotiation_action': decision.action, 'do_negotiate': decision.do_negotiate,
               'decided_by': decision.decided_by, 'negotiation_outcome': outcome,
               'negotiation_rounds': 1 if outcome in ('accepted', 'kept') else 0}
    return {
        'visit_type': 'first_visit',
        'patient': patient.get('patient'),
        'attending_physician': booked['doctor'],
        'department': department[0] if isinstance(department, list) and department else department,
        'date': booked['date'],
        'schedule': [booked['start'], booked['end']],
        'preference': 'asap' if moved else ctx.preference,
        'preferred_doctor': patient.get('attending_physician') if ctx.preference == 'doctor' else "Doesn't matter",
        'valid_from': patient.get('valid_from') if ctx.preference == 'date' else None,
        'test': None,
        'negotiation_metrics': metrics,
        'status': 'scheduled',
    }



def _sample_run(stack: PolicyStack, review_ctxs: list, restrict_ctxs: list, records: list, time: dict,
                capacity: dict, first_visit_ctxs: list = (), first_visit_records: list = ()) -> RunData:
    """
    A synthetic finished run for smoke-testing evaluations: one follow-up booking per review sample, booked as the
    stack decides (`keep` books the preferred schedule, `auto` the hospital one, `negotiate` alternates an accepted
    and a kept negotiation), with the restrictions the `follow_up_restrict` policies place on its tests; and one
    first-visit booking per first-visit sample, booked the same way. Samples whose hooks fail are left out (the hook
    smoke test reports them).

    Args:
        stack (PolicyStack): The policies, metrics and evaluations.
        review_ctxs (list): Review sample contexts.
        restrict_ctxs (list): Restrict sample contexts (cycled over the bookings).
        records (list): Agent-data follow-up patient records (`RunData.patients`).
        time (dict): The operating window (``start_hour``, ``end_hour``, ``time_unit``).
        capacity (dict): The test capacity (`RunData.capacity`).
        first_visit_ctxs (list, optional): First-visit review sample contexts. Defaults to ().
        first_visit_records (list, optional): Agent-data first-visit patient records (`RunData.first_visit_patients`).
                                              Defaults to ().

    Returns:
        RunData: The run.
    """
    run_records, negotiations = [], 0
    for i, ctx in enumerate(review_ctxs):
        try:
            custom = stack.compute_metrics(ctx)
            decision = stack.follow_up_review(replace(ctx, metrics={**ctx.metrics.to_dict(), **custom}) if custom else ctx)
        except Exception:
            continue
        if decision.action == 'negotiate':
            outcome = 'accepted' if negotiations % 2 == 0 else 'kept'
            negotiations += 1
        else:
            outcome = 'auto' if decision.action == 'auto' else 'none'
        restrictions = {}
        if stack.follow_up_restrictors and restrict_ctxs:
            codes = {t['code'] for t in (ctx.schedules.get('preferred') or {}).get('test_schedule') or []}
            try:
                blocked = stack.follow_up_restrict_by_policy(replace(restrict_ctxs[i % len(restrict_ctxs)], patient=ctx.patient.to_dict()))
            except Exception:
                blocked = {}
            restrictions = {pid: sorted([c, d] for c, d in pairs if c in codes) for pid, pairs in blocked.items()}
        booking = _sample_booking(ctx, custom, decision, outcome, restrictions, bool(stack.follow_up_restrictors), time)
        run_records.append({'gt': ctx.patient.to_dict(), 'pred': booking, 'status': True, 'status_code': 'pass'})

    first_visit_records_out, negotiations = [], 0
    for ctx in first_visit_ctxs:
        try:
            custom = stack.compute_first_visit_metrics(ctx)
            decision = stack.first_visit_review(replace(ctx, metrics={**ctx.metrics.to_dict(), **custom}) if custom else ctx)
        except Exception:
            continue
        if decision.action == 'negotiate':
            outcome = 'accepted' if negotiations % 2 == 0 else 'kept'
            negotiations += 1
        else:
            outcome = 'auto' if decision.action == 'auto' else 'none'
        booking = _sample_first_visit_booking(ctx, custom, decision, outcome)
        first_visit_records_out.append({'gt': ctx.patient.to_dict(), 'pred': booking, 'status': True, 'status_code': 'pass'})

    described, metrics = stack.describe(), stack.describe_metrics()
    of_visit = lambda visit_type: [p for p in described if set(p['hooks']) & set(POLICY_VISIT_HOOKS[visit_type])]
    metadata = {**time, 'policies': of_visit('follow_up_visit'),
                'metrics': [m for m in metrics if m['visit_type'] == 'follow_up_visit'],
                'first_visit_policies': of_visit('first_visit'),
                'first_visit_metrics': [m for m in metrics if m['visit_type'] == 'first_visit'],
                'evaluations': stack.describe_evaluations()}
    return RunData(path='<smoke-test run>', result_file='<smoke-test run>', metadata=metadata, records=run_records,
                   patients={r.get('patient'): r for r in records}, capacity=capacity,
                   first_visit_records=first_visit_records_out,
                   first_visit_patients={r.get('patient'): r for r in first_visit_records})



def _baseline_run(run: RunData, stack: PolicyStack) -> RunData:
    """
    The synthetic run as a run of other policies would record it: the same bookings without the stack's user metrics,
    decision records, decisions and restrictions, and metadata without its policies, metrics and evaluations.

    Args:
        run (RunData): The synthetic run (`_sample_run`).
        stack (PolicyStack): Its policies and metrics.

    Returns:
        RunData: The run.
    """
    own = {m.id for m in stack.metrics}

    def without_policies(r: dict, **extra) -> dict:
        metrics = r['pred']['negotiation_metrics']
        kept = {k: v for k, v in metrics.items() if k in POLICY_RESERVED_RECORD_KEYS and k not in own}
        kept.update({'negotiation_action': 'keep', 'do_negotiate': False, 'decided_by': None,
                     'negotiation_outcome': 'none', 'negotiation_rounds': 0, **extra})
        return {**r, 'pred': {**r['pred'], 'negotiation_metrics': kept}}

    records = [without_policies(r, ti=None) for r in run.records]
    records = [{**r, 'pred': {**r['pred'], 'restrictions': {}, 'capacity_protection': None}} for r in records]
    first_visit = [without_policies(r) for r in run.first_visit_records]
    metadata = {**run.metadata, 'policies': [], 'metrics': [], 'first_visit_policies': [], 'first_visit_metrics': [],
                'evaluations': []}
    return replace(run, records=records, first_visit_records=first_visit, metadata=metadata)



def _headline_ok(headline, kinds: dict) -> bool:
    """Whether a result's headline names one of its number results (`kinds`: result key -> kind) with a label and a direction."""
    return isinstance(headline, dict) and isinstance(headline.get('key'), str) and kinds.get(headline['key']) == 'number' \
        and isinstance(headline.get('label'), str) and bool(headline['label'].strip()) \
        and headline.get('better') in POLICY_EVALUATION_HEADLINE_BETTER



def _non_finite(value) -> bool:
    """Whether a result value holds a NaN or infinite number anywhere."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_non_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_non_finite(v) for v in value)
    return False



def _preview(value, items: int = 5):
    """A result value cut short for the report (lists to `items` entries, dicts to twice that)."""
    if isinstance(value, dict):
        keys = list(value)
        out = {k: _preview(value[k], items) for k in keys[:items * 2]}
        if len(keys) > items * 2:
            out['...'] = f"{len(keys) - items * 2} more"
        return out
    if isinstance(value, (list, tuple)):
        return [_preview(v, items) for v in value[:items]] + ([f"... {len(value) - items} more"] if len(value) > items else [])
    return value



def _smoke_evaluations(stack: PolicyStack, report: Report, run: RunData) -> None:
    """
    Run every evaluation on a synthetic run (`_sample_run`), on the same run as other policies would record it
    (`_baseline_run`) and without bookings, and report exceptions, results that are not JSON-serializable dicts, and values the results dashboard cannot show; previews go
    to ``report.info['smoke']['evaluations']``.

    Args:
        stack (PolicyStack): The policies, metrics and evaluations.
        report (Report): Report the findings are added to.
        run (RunData): The synthetic run.
    """
    files = _source_files(stack)
    smoke = report.info.setdefault('smoke', {})
    decided = lambda bookings: dict(Counter(f"{b['negotiation_metrics']['decided_by'] or 'nobody'}: "
                                            f"{b['negotiation_metrics']['negotiation_outcome']}" for b in bookings))
    out = {'run': {'bookings': len(run.bookings), 'patients': len(run.patients), 'outcomes': decided(run.bookings),
                   'first_visit_bookings': len(run.first_visit_bookings),
                   'first_visit_patients': len(run.first_visit_patients),
                   'first_visit_outcomes': decided(run.first_visit_bookings),
                   'note': "A synthetic run: one booking per review sample (follow-up and first-visit), booked as the "
                           "policies decide (a negotiation alternates accepted and kept), all successful."},
           'results': {}}
    smoke['evaluations'] = out
    if not run.bookings and not run.first_visit_bookings:
        report.warning('smoke_skipped', "No sample booking could be made (the hooks failed on every sample), so the "
                                        "evaluations were not run; fix the hook errors first.")
        return
    empty = replace(run, records=[], first_visit_records=[])
    baseline = _baseline_run(run, stack)
    for evaluation in stack.evaluations:
        try:
            result = evaluation.evaluate(run)
        except Exception as e:
            report.error('evaluation_raised', f"`{evaluation.id}`.evaluate raised {type(e).__name__}: {e}", _user_frame(e, files))
            continue
        if not isinstance(result, dict):
            report.error('bad_output', f"`{evaluation.id}`.evaluate must return a dict, got {type(result).__name__}.")
            continue
        try:
            json.dumps(result, allow_nan=True)
        except (TypeError, ValueError) as e:
            report.error('bad_output', f"`{evaluation.id}` returned a result that is not JSON-serializable: {e}. Return "
                                       f"numbers, strings, lists and dicts only (e.g. lists instead of sets or tuples "
                                       f"of tuples, str for dates).")
            continue
        out['results'][evaluation.id] = _preview(result)
        shown = {k: v for k, v in result.items() if not str(k).startswith('_')}
        kinds = {k: evaluation_value_kind(v) for k, v in shown.items()}
        other = sorted(k for k, kind in kinds.items() if kind == 'other')
        if not shown:
            report.warning('evaluation_format', f"`{evaluation.id}` returned no result keys (keys starting with '_' are "
                                                f"not shown).")
        if other:
            report.warning('evaluation_format',
                           f"`{evaluation.id}`: {other} are neither a number, {{label: number}}, a list of numbers nor a "
                           f"list of flat records, so the results dashboard shows them as raw JSON. Split nested values "
                           f"into one key per measure (e.g. `wait_by_band` and `visits_by_band` instead of "
                           f"{{band: {{measure: value}}}}), or return a list of records for a table.")
        units = result.get(POLICY_EVALUATION_UNITS_KEY)
        if units is not None and not (isinstance(units, dict) and all(isinstance(v, str) for v in units.values())):
            report.warning('evaluation_format', f"`{evaluation.id}`: `{POLICY_EVALUATION_UNITS_KEY}` must map result keys "
                                                f"to unit strings, got {units!r}.")
        headline = result.get(POLICY_EVALUATION_HEADLINE_KEY)
        if headline is not None and not _headline_ok(headline, kinds):
            report.warning('evaluation_format',
                           f"`{evaluation.id}`: `{POLICY_EVALUATION_HEADLINE_KEY}` must be {{'key': <a number result "
                           f"key>, 'label': <a few plain words>, 'better': one of "
                           f"{list(POLICY_EVALUATION_HEADLINE_BETTER)}}}, got {headline!r}; the results summary leaves "
                           f"it out.")
        if _non_finite(shown):
            report.warning('evaluation_format', f"`{evaluation.id}` returned NaN or infinite numbers, which the results "
                                                f"dashboard shows as missing; return None for values that cannot be "
                                                f"computed.")
        try:
            evaluation.evaluate(baseline)
        except Exception as e:
            report.warning('evaluation_baseline_run',
                           f"`{evaluation.id}`.evaluate raised {type(e).__name__}: {e} on the same run without this "
                           f"config's policies and metrics. Runs are compared with runs of other policies (e.g. a "
                           f"baseline) on the same evaluation: read user metrics and record fields with `.get()` and "
                           f"return None (or skip the bookings) where they are missing.", _user_frame(e, files))
        try:
            evaluation.evaluate(empty)
        except Exception as e:
            report.warning('evaluation_empty_run',
                           f"`{evaluation.id}`.evaluate raised {type(e).__name__}: {e} on a run without bookings. A real "
                           f"run (or a group no booking falls in) can be empty: guard divisions, min / max and indexing, "
                           f"and return None for what cannot be computed.", _user_frame(e, files))



def _first_hospital(agent_data_path: str) -> dict:
    """The agent data of the first hospital (empty without any)."""
    files = [agent_data_path] if agent_data_path.endswith('.json') else sorted(get_files(agent_data_path, ext='json'))
    return json_load(files[0]) if files else {}



def _operating_window(agent_data_path: str) -> dict:
    """
    The operating window of the agent data's first hospital, as run metadata records it.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.

    Returns:
        dict: ``{'start_hour', 'end_hour', 'time_unit'}``.
    """
    window = (_first_hospital(agent_data_path).get('metadata') or {}).get('time') or {}
    return {'start_hour': window.get('start_hour', 9.0), 'end_hour': window.get('end_hour', 18.0),
            'time_unit': window.get('interval_hour', 0.05)}



def _smoke_with_data(stack: PolicyStack, report: Report, agent_data_path: str, sample_dir: Optional[str] = None) -> None:
    """
    Check the required patient fields against the agent data, build (or reuse) the smoke-test samples from it, and run
    the smoke test: on the follow-up samples for the follow-up hooks and metrics, on the first-visit samples for the
    first-visit ones, and on a synthetic run of both for the evaluations.

    Args:
        stack (PolicyStack): The policies.
        report (Report): Report the findings are added to.
        agent_data_path (str): An agent data JSON file or directory.
        sample_dir (Optional[str], optional): Directory caching the samples built from the data (see `sample_contexts`).
                                              Defaults to None.
    """
    follow_up = bool(stack.follow_up_reviewers or stack.follow_up_restrictors or stack.follow_up_metrics)
    first_visit = bool(stack.first_visit_reviewers or stack.first_visit_metrics)
    try:
        records = load_patient_records(agent_data_path)
        first_visit_records = load_patient_records(agent_data_path, 'first_visit')
    except Exception as e:
        report.error('agent_data_unreadable', f"Could not read agent data {agent_data_path}: {type(e).__name__}: {e}")
        return
    if follow_up and not records:
        report.error('no_followup_patients', f"{agent_data_path} has no follow-up patients to test the follow-up policies on.")
        return
    if first_visit and not first_visit_records:
        report.error('no_first_visit_patients', f"{agent_data_path} has no first-visit patients to test the first-visit "
                                                f"policies on.")
        return
    if not records and not first_visit_records:
        report.error('no_patients', f"{agent_data_path} has no patients to test the evaluations on.")
        return
    report.info['agent_data_patients'] = len(records)
    report.info['first_visit_patients'] = len(first_visit_records)
    if follow_up and not _check_patient_fields(stack, report, records, agent_data_path):
        return
    if first_visit and not _check_patient_fields(stack, report, first_visit_records, agent_data_path, 'first_visit'):
        return

    review_ctxs, restrict_ctxs, first_visit_ctxs = [], [], []
    try:
        if records and (follow_up or stack.evaluations):
            review_ctxs, restrict_ctxs = sample_contexts(agent_data_path, sample_dir)
        if first_visit_records and (first_visit or stack.evaluations):
            first_visit_ctxs = first_visit_sample_contexts(agent_data_path, sample_dir)
    except Exception as e:
        report.error('samples_failed', f"Could not build smoke-test samples from {agent_data_path}: {type(e).__name__}: {e}")
        return
    report.info['samples'] = {'review': len(review_ctxs), 'restrict': len(restrict_ctxs),
                              'first_visit_review': len(first_visit_ctxs), 'digest': agent_data_digest(agent_data_path)[:12]}
    if first_visit and not first_visit_ctxs:
        report.warning('first_visit_untested', f"No first-visit patient in {agent_data_path} asks for a doctor or a date "
                                               f"that can be booked at the start, so the first-visit hooks and metrics "
                                               f"were checked for their definition only; run a test simulation of first "
                                               f"visits before relying on them.")
    _smoke(stack, report, review_ctxs, restrict_ctxs, records, first_visit_ctxs, first_visit_records)
    if stack.evaluations:
        window = _operating_window(agent_data_path)
        capacity = capacity_table(_first_hospital(agent_data_path), window['start_hour'], window['end_hour']) if records else {}
        looked_back = load_patient_records(agent_data_path, 'first_visit', include_hidden=True) if first_visit_records else []
        run = _sample_run(stack, review_ctxs, restrict_ctxs, records, window, capacity, first_visit_ctxs, looked_back)
        _smoke_evaluations(stack, report, run)



def validate_policy(path: str,
                    class_name: Optional[str] = None,
                    params: Optional[dict] = None,
                    *,
                    agent_data_path: str,
                    sample_dir: Optional[str] = None) -> Report:
    """
    Check one policy file: syntax, the policy class contract, the parameters, purity warnings, and a smoke test of its
    hooks on sample contexts. Never raises on a broken policy.

    Args:
        path (str): The policy's Python file.
        class_name (Optional[str], optional): The policy class; None picks the file's only `Policy` subclass.
                                              Defaults to None.
        params (Optional[dict], optional): Parameters to build the policy with (its config ``params``). Defaults to None.
        agent_data_path (str): Agent data the smoke-test samples are built from (it must hold the required patient
                               fields).
        sample_dir (Optional[str], optional): Directory caching the samples (see `sample_contexts`). Defaults to None.

    Returns:
        Report: The findings; ``info`` holds the policy's id, hooks, requires, params and smoke-test outcomes.
    """
    report = Report(info={'path': os.path.abspath(path)})
    tree = _parse(path, report)
    if tree is None:
        return report
    with open(path) as f:
        unsafe = check_code(f.read(), path)
    for line, message in unsafe:    # checked before the file is imported (loading runs it)
        report.error('unsafe_code', message, f"{os.path.basename(path)}:{line}")
    if unsafe:
        return report

    if class_name is None:
        candidates = _class_names(tree, 'Policy')
        metrics = _class_names(tree, 'Metric')
        evaluations = _class_names(tree, 'Evaluation')
        if not candidates and evaluations:
            report.error('evaluation_needs_config', f"{os.path.basename(path)} defines the evaluation(s) {evaluations} "
                                                    f"and no policy. An evaluation runs only from a policy config that "
                                                    f"lists it under `evaluations:`; save or validate it with that config "
                                                    f"(with the policy it evaluates, or in a config of its own).")
            return report
        if not candidates and metrics:
            report.error('metric_needs_config', f"{os.path.basename(path)} defines the metric(s) {metrics} and no policy. "
                                                f"A metric runs only from a policy config that lists it under `metrics:`; "
                                                f"save or validate it with that config (usually together with the policy "
                                                f"that reads it).")
            return report
        if len(candidates) != 1:
            found = f"found {candidates}" if candidates else 'found none'
            report.error('class_not_found', f"Expected exactly one class subclassing `Policy` in {os.path.basename(path)} "
                                            f"({found}); pass `class_name`.")
            return report
        class_name = candidates[0]
    _static_checks(tree, path, report)

    try:
        policy = build_policy(f"{POLICY_FILE_PREFIX}{os.path.abspath(path)}:{class_name}", params)
    except Exception as e:
        cause = e.__cause__ if isinstance(e, PolicyError) and e.__cause__ else e
        message = plain_text(e) if isinstance(e, PolicyError) else f"{type(e).__name__}: {e}"
        code = 'import_failed' if 'Failed to import' in message else \
            'bad_params' if 'Invalid parameters' in message else 'build_failed'
        report.error(code, message, _user_frame(cause, [path]))
        return report

    report.info.update({'class': class_name, 'id': policy.id, 'name': policy.name, 'hooks': list(policy.hooks()),
                        'requires': list(policy.requires), 'params': policy.params()})
    assets = sorted(k for k, v in policy.params().items() if isinstance(v, str) and v.startswith(POLICY_ASSET_PREFIX))
    if assets:
        report.warning('smoke_skipped', f"Parameters {assets} name config assets (`{POLICY_ASSET_PREFIX}<id>`), which only "
                                        f"resolve when the policy is loaded from its config. Validate the config "
                                        f"(`validate_config`) instead.")
        return report
    try:
        stack = PolicyStack([policy])
    except PolicyError as e:
        report.warning('smoke_skipped', f"{plain_text(e)} Smoke-test it with `validate_config` on a config that lists "
                                        f"those metrics.")
        return report
    _smoke_with_data(stack, report, agent_data_path, sample_dir)
    return report



def validate_config(paths: Union[str, os.PathLike, list],
                    *,
                    agent_data_path: str,
                    sample_dir: Optional[str] = None,
                    visit_type: Optional[str] = None) -> Report:
    """
    Check policy config files as a run would load them (in priority order), then smoke-test the combined policies and
    metrics on sample contexts. Never raises on a broken config or policy.

    Args:
        paths (Union[str, os.PathLike, list]): A policy config file, or a list of them in priority order.
        agent_data_path (str): Agent data the smoke-test samples are built from (it must hold the required patient
                               fields).
        sample_dir (Optional[str], optional): Directory caching the samples (see `sample_contexts`). Defaults to None.
        visit_type (Optional[str], optional): The scheduling task the configs are listed for (``'first_visit'`` or
            ``'follow_up_visit'``), loaded as that task's list (`load_policy_config`). None loads the configs as they
            are. Defaults to None.

    Returns:
        Report: The findings; ``info`` holds the loaded policies, metrics and evaluations and the smoke-test outcomes
                (with the evaluations' results on a synthetic run).
    """
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths or [])
    report = Report(info={'configs': [os.path.abspath(os.fspath(p)) for p in paths]})
    if not paths:
        report.error('no_config', "No policy config given.")
        return report

    # The user code is checked before it is imported (loading runs it)
    try:
        unsafe = config_code_issues(paths)
    except PolicyError:
        unsafe = []    # a missing file or bad YAML: loading reports it
    for issue in unsafe:
        report.error('unsafe_code', issue['message'], f"{os.path.basename(issue['file'])}:{issue['line']}")
    if unsafe:
        return report

    try:
        stack = load_policy_config(paths, visit_type)
    except PolicyError as e:
        code = 'composition' if isinstance(e, PolicyCompositionError) else \
            'requirement' if isinstance(e, PolicyRequirementError) else 'config_invalid'
        report.error(code, e, _user_frame(e.__cause__ or e))
        return report
    except Exception as e:   # e.g. a policy's __post_init__ raising something other than PolicyError
        report.error('build_failed', f"{type(e).__name__}: {e}", _user_frame(e))
        return report

    report.info.update({'policies': stack.describe(), 'metrics': stack.describe_metrics(),
                        'evaluations': stack.describe_evaluations()})
    for path in {p for p in _source_files(stack) if not p.startswith(_PACKAGE_DIR)}:
        tree = _parse(path, report)
        if tree is not None:
            _static_checks(tree, path, report)
    _smoke_with_data(stack, report, agent_data_path, sample_dir)
    return report
