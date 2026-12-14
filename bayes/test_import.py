"""tests for import_jspsych on the fixtures in bayes/fixtures

usage: python bayes/test_import.py
"""
import copy, os, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'gp'))
import import_jspsych as I
import model as M

GOOD, BAD = os.path.join(HERE, 'fixtures', 'good'), os.path.join(HERE, 'fixtures', 'bad')
MIXED = 'a1b2c3d4-0000-4000-8000-000000000001'


def session(path):
    return I.read_file(os.path.join(GOOD, path))[0]


def by_participant():
    people, problems = I.load(GOOD)
    assert not problems, problems
    return {p['participant']: p for p in people}


def test_design_constants_match_model():
    assert (I.N_CELLS, I.N_TAPES, I.N_CLICKS, I.N_PAIRS) == (M.N_CELLS, M.N_TAPES, M.N_CLICKS, M.N_PAIRS)


def test_model_accepts_output():
    for p in by_participant().values():
        data = {k: p[k].astype(np.int64) for k in ('cells', 'vals', 'pairs')}
        assert np.isfinite(M.loglik(M.THETA_PRIOR_MEAN, data)), p['participant']


def test_practice_dropped():
    p = by_participant()['P-MIXED']
    s = session(f'tape-learning-{MIXED}.json')
    assert len(s['trials']) == 11
    assert not (p['tapes'] == 5).all(1).any(), 'the all-5 practice tape is not among the tapes'
    assert list(p['cells'][0]) == [0, 5, 10, 15, 2, 7, 12, 17], 'first row is trial 1, not the practice clicks'


def test_eight_reveals_no_stop():
    for p in by_participant().values():
        assert (p['cells'] >= 0).all() and (p['vals'] >= 0).all(), 'every tape has all 8 reveals'
    p = by_participant()['P-MIXED']
    assert list(p['cells'][2]) == [19, 0, 9, 10, 1, 18, 5, 14], 'click order kept'
    assert np.array_equal(p['vals'][2], p['tapes'][2][p['cells'][2]])
    left = p['pairs'][..., 0] < p['pairs'][..., 1]
    assert left.any() and not left.all(), 'A is on either side'
    assert list(p['pairs'][0, :, 2]) == [72, 40, 50]
    assert (p['keyboard'] == 0).all()


def test_ab_order_matches_export():
    s = session(f'tape-learning-{MIXED}.json')
    p = I.person(s)
    regular = sorted((t for t in s['trials'] if not t['is_practice']), key=lambda t: t['trial_number'])
    for n, t in enumerate(regular):
        for k, c in enumerate(sorted(t['comparisons'], key=lambda c: c['pair_index'])):
            assert list(p['pairs'][n, k]) == [*c['positions'], c['likelihood_a_higher']], (n, k)


def test_untouched_sliders_from_jspsych_array():
    p = by_participant()['']
    assert p['source'] == 'jspsych_data_still.json'
    assert (p['pairs'][..., 2] == 50).all() and (p['adjustments'] == 0).all()


def test_csv_matches_json_and_dedupes():
    a = I.person(session(f'tape-learning-{MIXED}.csv'))
    b = I.person(session(f'tape-learning-{MIXED}.json'))
    for k in ('cells', 'vals', 'pairs', 'tapes', 'adjustments', 'keyboard'):
        assert np.array_equal(a[k], b[k]), k
    people, _ = I.load(GOOD)
    assert len(people) == 4 and [p['source'] for p in people if p['session'] == MIXED] == [f'tape-learning-{MIXED}.json']
    assert I.read_file(os.path.join(GOOD, f'tape-learning-events-{MIXED}.csv')) == [], 'event CSV is ignored'


def test_csv_unescape():
    assert I.csv_value('participant_id', "'=X1") == '=X1' and I.csv_value('participant_id', "'-7") == '-7'
    assert I.csv_value('participant_id', "O'Neil") == "O'Neil" and I.csv_value('participant_id', '12345') == '12345'
    assert I.csv_value('examples_seen', '3') == 3 and I.csv_value('rule', '') is None


def refused(path, text):
    for s in I.read_file(os.path.join(BAD, path)):
        try:
            I.person(s)
        except I.Refused as e:
            assert text in str(e), (text, str(e))
            return
    raise AssertionError(f'{path} was accepted')


def test_bad_sessions_refused():
    refused('tape-learning-a1b2c3d4-0000-4000-8000-000000000005.json', 'task version 0.5.0')
    refused('tape-learning-a1b2c3d4-0000-4000-8000-000000000006.json', 'unfinished')
    refused('tape-learning-a1b2c3d4-0000-4000-8000-000000000006.csv', '2 regular trials')
    refused('tape-learning-a1b2c3d4-0000-4000-8000-000000000007.json', 'reveal cap 4')
    refused('tape-learning-a1b2c3d4-0000-4000-8000-000000000008.json', 'revealed_values do not match')
    try:
        I.read_file(os.path.join(BAD, 'truncated.json'))
        raise AssertionError('truncated file accepted')
    except I.Refused as e:
        assert 'not valid JSON' in str(e)


def test_edited_sessions_refused():
    base = session(f'tape-learning-{MIXED}.json')

    def drop_reveal(s):
        t = s['trials'][1]
        t['reveal_order'].pop(); t['revealed_values'].pop(); t['examples_seen'] -= 1
        t['events'] = [e for e in t['events'] if not (e['type'] == 'reveal' and e['examples_before'] == 7)]
    cases = [
        (lambda s: s.update(schema_version='3.0.0'), 'earlier protocol'),
        (lambda s: s['trials'][1].update(stop_reason='ready'), 'stop-button fields'),
        (drop_reveal, '7 reveals, expected exactly 8'),
        (lambda s: s['trials'].pop(), '9 regular trials'),
        (lambda s: s['trials'].append(copy.deepcopy(s['trials'][1])), 'appears twice'),
        (lambda s: s['trials'][1].update(tape_length=30), 'tape length 30'),
        (lambda s: s['trials'][1]['comparisons'].pop(), '2 comparisons'),
        (lambda s: s['trials'][1]['comparisons'][0].update(positions=s['trials'][1]['reveal_order'][:2]), 'comparison cell was revealed'),
        (lambda s: s['trials'][1]['comparisons'][0].update(likelihood_a_higher=50.5), 'not an integer'),
        (lambda s: s['trials'][2]['events'].reverse(), 'reveal events disagree'),
        (lambda s: s.update(trials=None), 'no trial list'),
        (lambda s: s['trials'][3].pop('trial_number'), 'has no trial_number'),
        (lambda s: s['trials'][1]['comparisons'].__setitem__(0, 'x'), 'must be objects'),
    ]
    for edit, text in cases:
        s = copy.deepcopy(base)
        edit(s)
        try:
            I.person(s)
            raise AssertionError(f'accepted: {text}')
        except I.Refused as e:
            assert text in str(e), (text, str(e))


def test_keyboard_reveals_counted():
    s = session(f'tape-learning-{MIXED}.json')
    for e in s['trials'][1]['events'][:4]:
        if e['type'] == 'reveal':
            e['input_mode'] = 'keyboard'
    assert I.person(s)['keyboard'][0] == 3


def test_cli():
    script = os.path.join(HERE, 'import_jspsych.py')
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'real.npz')
        r = subprocess.run([sys.executable, script, GOOD, out], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert '4 people written' in r.stdout and 'P-MIXED' in r.stdout
        with np.load(out) as d:
            assert d['cells'].shape == (4, 10, 8) and d['cells'].dtype == np.int8 and d['pairs'].dtype == np.int16
            assert 'ready' not in d.files and d['session'].dtype.kind == 'U'
        bad = os.path.join(tmp, 'bad.npz')
        r = subprocess.run([sys.executable, script, BAD, bad], capture_output=True, text=True)
        assert r.returncode == 1 and not os.path.exists(bad) and 'REFUSED' in r.stderr
        r = subprocess.run([sys.executable, script, BAD, bad, '--skip-bad'], capture_output=True, text=True)
        assert r.returncode == 1 and 'no usable sessions' in r.stderr, 'every bad fixture is refused'


if __name__ == '__main__':
    tests = [v for name, v in list(globals().items()) if name.startswith('test_')]
    for test in tests:
        t0 = time.time()
        test()
        print(f'ok {test.__name__} ({time.time() - t0:.1f}s)', flush=True)
    print(f'{len(tests)} import tests passed')
