"""converts task exports into arrays for the model, refusing anything off-design

usage: python bayes/import_jspsych.py DATA_FILE_OR_DIR OUT.npz [--skip-bad]
"""
import argparse, collections, csv, glob, json, os, sys
import numpy as np

# task design, copied so this file only needs numpy (test_import checks it against model.py)
N_CELLS, N_TAPES, N_CLICKS, N_PAIRS = 20, 10, 8, 3
SCHEMA = '4.'
VERSION = '0.7.'  # ten tapes, no stop button
MISSING = -1  # keyboard or adjustments not recorded
STOP_FIELDS = ('stop_reason', 'ready_to_infer', 'at_example_cap', 'cap_censored', 'sample_count_censored')
# csv columns that stay text, the rest is json
TEXT = {'session_id', 'participant_id', 'trial_id', 'trial_seed', 'condition', 'stop_reason', 'test_type', 'started_at',
        'completed_at', 'trial_type', 'plugin_version', 'experiment_version'}


class Refused(ValueError):
    pass


# reading

# tape-core csv() puts ' before formula-like text
def unescape(text):
    return text[1:] if text[:1] == "'" and text[1:2] in ('=', '+', '-', '@', '\t', '\r') else text


def csv_value(key, text):
    if key in TEXT:
        return unescape(text)
    if text == '':
        return None
    try:
        return json.loads(text)
    except ValueError:
        return unescape(text)


def session(trials, session_id, participant_id=None, complete=None, schema_version=None, experiment_version=None):
    return dict(session_id=session_id, participant_id=participant_id or '', trials=trials, complete=complete,
                schema_version=schema_version, experiment_version=experiment_version)


# flat trial rows -> one session per session_id
def group_trials(trials, source):
    by_id = {}
    for t in trials:
        if not isinstance(t, dict) or 'session_id' not in t:
            raise Refused(f'{source}: trial rows have no session_id')
        by_id.setdefault(t['session_id'], []).append(t)
    return [session(v, k, v[0].get('participant_id'), experiment_version=v[0].get('experiment_version')) for k, v in by_id.items()]


def read_file(path):
    name = os.path.basename(path)
    if path.lower().endswith('.csv'):
        with open(path, newline='', encoding='utf-8-sig') as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise Refused(f'{name}: empty CSV')
        # event csvs hold no trials
        if 'event_index' in rows[0]:
            return []
        if 'reveal_order' not in rows[0]:
            raise Refused(f'{name}: not a trial CSV from this task')
        return group_trials([{k: csv_value(k, v) for k, v in r.items()} for r in rows], name)
    try:
        with open(path, encoding='utf-8-sig') as fh:
            data = json.load(fh)
    except ValueError as e:
        raise Refused(f'{name}: not valid JSON ({e})')
    items = data if isinstance(data, list) else [data]
    if items and all(isinstance(d, dict) and 'trials' in d for d in items):
        return [session(d['trials'], d.get('session_id'), d.get('participant_id'), d.get('complete'), d.get('schema_version'),
                        d.get('experiment_version')) for d in items]
    if items and all(isinstance(d, dict) and 'trial_type' in d for d in items):
        return group_trials(items, name)
    raise Refused(f'{name}: neither a session export nor a jsPsych data array')


# checking one session

def need(ok, msg):
    if not ok:
        raise Refused(msg)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check_trial(t):
    tag = f"trial {t.get('trial_number')}"
    need(t.get('tape_length') == N_CELLS, f"{tag}: tape length {t.get('tape_length')}, the model assumes {N_CELLS}")
    tape = t.get('true_values')
    need(isinstance(tape, list) and len(tape) == N_CELLS and all(is_int(v) and 0 <= v <= 10 for v in tape),
         f'{tag}: true_values must be {N_CELLS} integers 0-10')
    need(not any(k in t for k in STOP_FIELDS), f'{tag}: has stop-button fields; this is the stop-button version of the task, which the model does not cover')
    need(t.get('max_examples') == N_CLICKS, f"{tag}: reveal cap {t.get('max_examples')}, the model assumes exactly {N_CLICKS} reveals")
    clicks = t.get('reveal_order')
    need(isinstance(clicks, list) and all(is_int(c) and 0 <= c < N_CELLS for c in clicks), f'{tag}: reveal_order must be cell indices 0-{N_CELLS - 1}')
    need(len(set(clicks)) == len(clicks), f'{tag}: a cell was revealed twice')
    need(len(clicks) == N_CLICKS, f'{tag}: {len(clicks)} reveals, expected exactly {N_CLICKS}')
    need(t.get('examples_seen') == len(clicks), f'{tag}: examples_seen does not match reveal_order')
    need(t.get('revealed_values') == [tape[c] for c in clicks], f'{tag}: revealed_values do not match true_values at reveal_order')
    events = t.get('events')
    keyboard = MISSING
    if isinstance(events, list) and events:
        reveals = [e for e in events if isinstance(e, dict) and e.get('type') == 'reveal']
        need([e.get('position') for e in reveals] == clicks, f'{tag}: reveal events disagree with reveal_order')
        # focus moves right after a keyboard reveal
        keyboard = sum(e.get('input_mode') == 'keyboard' for e in reveals)

    comps = t.get('comparisons')
    need(isinstance(comps, list) and len(comps) == N_PAIRS, f'{tag}: {len(comps) if isinstance(comps, list) else "no"} comparisons, expected {N_PAIRS}')
    need(all(isinstance(c, dict) for c in comps), f'{tag}: comparisons must be objects')
    pairs, adjustments, used = [], [], set()
    for c in sorted(comps, key=lambda c: c.get('pair_index', 0)):
        pos, y = c.get('positions'), c.get('likelihood_a_higher')
        need(isinstance(pos, list) and len(pos) == 2 and all(is_int(p) and 0 <= p < N_CELLS for p in pos) and pos[0] != pos[1],
             f'{tag}: comparison positions must be two different cells')
        need(not set(pos) & set(clicks), f'{tag}: a comparison cell was revealed')
        need(not set(pos) & used, f'{tag}: comparison cells repeat')
        used |= set(pos)
        need(is_int(y) and 0 <= y <= 100, f'{tag}: slider answer {y!r} is not an integer 0-100')
        need(c.get('slider_start', 50) == 50, f'{tag}: slider did not start at 50')
        pairs.append((pos[0], pos[1], y))  # A, B, how likely A > B
        adjustments.append(c['adjustments'] if is_int(c.get('adjustments')) else MISSING)
    return clicks, [tape[c] for c in clicks], pairs, tape, adjustments, keyboard


def person(s):
    sid = s.get('session_id') or '?'
    if s.get('schema_version') is not None:
        need(str(s['schema_version']).startswith(SCHEMA), f"session {sid}: export schema {s['schema_version']} is an earlier protocol")
    if s.get('experiment_version') is not None:
        need(str(s['experiment_version']).startswith(VERSION), f"session {sid}: task version {s['experiment_version']} is not the no-stop task ({VERSION}x)")
    need(isinstance(s.get('trials'), list), f'session {sid}: no trial list')
    trials = [t for t in s['trials'] if isinstance(t, dict) and t.get('trial_type', 'tape-learning') == 'tape-learning']
    regular = [t for t in trials if t.get('is_practice') is False and t.get('trial_id') != 'practice']
    need(s.get('complete') is not False, f'session {sid}: unfinished (complete=false), {len(regular)} of {N_TAPES} regular trials done')
    need(len({t.get('trial_id') for t in trials}) == len(trials), f'session {sid}: a trial appears twice')
    need(len(regular) == N_TAPES, f'session {sid}: {len(regular)} regular trials, the model expects {N_TAPES}')
    need(all(is_int(t.get('trial_number')) for t in regular), f'session {sid}: a regular trial has no trial_number')
    need(sorted(t.get('trial_number') for t in regular) == list(range(1, N_TAPES + 1)), f'session {sid}: regular trial numbers are not 1-{N_TAPES}')
    cells = np.full((N_TAPES, N_CLICKS), -1, np.int8)
    vals = np.full((N_TAPES, N_CLICKS), -1, np.int8)
    pairs = np.zeros((N_TAPES, N_PAIRS, 3), np.int16)
    tapes = np.zeros((N_TAPES, N_CELLS), np.int8)
    adjust = np.zeros((N_TAPES, N_PAIRS), np.int16)
    keyboard = np.zeros(N_TAPES, np.int16)
    for n, t in enumerate(sorted(regular, key=lambda t: t['trial_number'])):
        try:
            c, v, p, tape, a, k = check_trial(t)
        except Refused as e:
            raise Refused(f'session {sid}, {e}')
        cells[n], vals[n], pairs[n], tapes[n], adjust[n], keyboard[n] = c, v, p, tape, a, k
    return dict(session=sid, participant=s.get('participant_id') or '', cells=cells, vals=vals, pairs=pairs,
                tapes=tapes, adjustments=adjust, keyboard=keyboard)


# many files

def files_in(path):
    if os.path.isdir(path):
        found = glob.glob(os.path.join(path, '**', '*.json'), recursive=True) + glob.glob(os.path.join(path, '**', '*.csv'), recursive=True)
        return sorted(found, key=lambda f: (not f.lower().endswith('.json'), f))  # json first, it is the full export
    return [path]


# a session found twice (json and csv) is kept once if they agree
def load(path):
    people, problems, seen = [], [], {}
    for f in files_in(path):
        try:
            sessions = read_file(f)
        except Refused as e:
            problems.append(str(e))
            continue
        for s in sessions:
            try:
                p = person(s)
            except Refused as e:
                problems.append(f'{os.path.basename(f)}: {e}')
                continue
            except (KeyError, TypeError, AttributeError, ValueError) as e:
                problems.append(f'{os.path.basename(f)}: malformed session ({type(e).__name__}: {e})')
                continue
            p['source'] = os.path.basename(f)
            if p['session'] in seen:
                q = seen[p['session']]
                if not all(np.array_equal(p[k], q[k]) for k in ('cells', 'vals', 'pairs', 'tapes', 'adjustments', 'keyboard')):
                    problems.append(f"{p['source']}: session {p['session']} differs from the copy in {q['source']}")
                continue
            seen[p['session']] = p
            people.append(p)
    return people, problems


def save(out, people):
    stack = lambda k: np.array([p[k] for p in people])
    np.savez_compressed(out, session=stack('session'), participant=stack('participant'), source=stack('source'),
                        cells=stack('cells'), vals=stack('vals'), pairs=stack('pairs'),
                        tapes=stack('tapes'), adjustments=stack('adjustments'), keyboard=stack('keyboard'))


def summary(p):
    y = p['pairs'][..., 2]
    untouched = int((p['adjustments'] == 0).sum())
    return (f"{p['participant'] or '-':14} {p['session'][:8]}  slider mean {y.mean():5.1f}, at 50 {int((y == 50).sum())}/{y.size}, "
            f"untouched {untouched}/{y.size}, keyboard reveals {int(p['keyboard'][p['keyboard'] != MISSING].sum())}")


def main():
    ap = argparse.ArgumentParser(description='Convert task exports to arrays for the learner model (bayes/gp).')
    ap.add_argument('data', help='session JSON, trial CSV, jsPsych JSON array, or a folder of them')
    ap.add_argument('out', help='output .npz')
    ap.add_argument('--skip-bad', action='store_true', help='write the sessions that pass and list the rest')
    args = ap.parse_args()
    people, problems = load(args.data)
    for p in people:
        print(summary(p))
    for msg in problems:
        print('REFUSED ' + msg, file=sys.stderr)
    if problems and not args.skip_bad:
        sys.exit(f'{len(problems)} problem(s); nothing written. Fix them or pass --skip-bad.')
    if not people:
        sys.exit('no usable sessions; nothing written')
    counts = collections.Counter(p['participant'] for p in people if p['participant'])
    for d, n in sorted(counts.items()):
        if n > 1:
            print(f'note: participant {d} has {n} sessions', file=sys.stderr)
    save(args.out, people)
    print(f'{len(people)} people written to {args.out}' + (f', {len(problems)} skipped' if problems else ''))


if __name__ == '__main__':
    main()
