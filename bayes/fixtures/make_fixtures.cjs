// fake sessions for bayes/test_import.py, built with the real tape-core.js and config.js
// node bayes/fixtures/make_fixtures.cjs
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const C = require('../../src/tape-core.js')
const jspsychVersion = require('../../package.json').dependencies.jspsych

const root = path.resolve(__dirname, '..', '..')
const sandbox = { window: {} }
vm.runInNewContext(fs.readFileSync(path.join(root, 'config.js'), 'utf8'), sandbox)
const CONFIG = sandbox.window.TAPE_CONFIG
const T0 = Date.parse('2026-12-01T15:00:00.000Z')
const iso = ms => new Date(T0 + ms).toISOString()

// one trial as the plugin saves it, plan = { clicks, sliders: [value or null x3] }
const runTrial = (spec, plan, clock) => {
  const start = clock.t
  const state = { revealed: [], events: [], comparisons: [], started_at: iso(start) }
  const event = (type, data = {}) => {
    clock.t += 700
    state.events.push({ type, elapsed_ms: clock.t - start, timestamp: iso(clock.t), ...data })
  }

  event('trial_start', { phase: 'learn' })
  if (plan.clicks.length !== spec.maxExamples) {
    throw new Error(`plan has ${plan.clicks.length} clicks, the task requires ${spec.maxExamples}`)
  }
  for (const index of plan.clicks) {
    const before = state.revealed.slice()
    state.revealed.push(index)
    event('reveal', C.revealData(spec.values, index, before, 'pointer'))
  }

  state.learning_rt_ms = clock.t - start
  state.test_pairs = C.chooseTestPairs(spec.tapeLength, state.revealed, spec.testPairs, spec.seed)
  event('reveals_complete', { examples_seen: state.revealed.length })

  let compStart = clock.t - start
  state.test_pairs.forEach((pair, pairIndex) => {
    const value = plan.sliders[pairIndex]
    let adjustments = 0
    if (value !== null) {
      adjustments = 1
      event('likelihood_adjust', { pair_index: pairIndex, value })
    }
    clock.t += 1500
    const likelihood = value === null ? C.sliderStart : value
    const comparison = C.comparisonResult(spec.values, pair, pairIndex, likelihood, adjustments, clock.t - start - compStart)
    state.comparisons.push(comparison)
    event('comparison_response', comparison)
    compStart = clock.t - start
  })
  event('trial_complete')

  return C.trialResult(spec, state, clock.t - start, iso(clock.t))
}

// plans[0] is practice, five regular plans get repeated reversed for trials 6-10
const reversed = p => ({ ...p, clicks: [...p.clicks].reverse() })

// a session export as app.js writes it, stopAfter leaves it unfinished
const makeSession = (id, participant, plans, { config = CONFIG, stopAfter = null } = {}) => {
  const c = C.validateConfig(config)
  const seed = `fixture-${id}`
  const s = {
    schema_version: '4.0.0',
    experiment_version: c.version,
    session_id: id,
    participant_id: participant,
    seed,
    config: c,
    schedule: C.makeSchedule(c, seed),
    trials: [],
    checkpoints: {},
    complete: false,
    started_at: iso(0),
    environment: { user_agent: 'fixture', viewport: { width: 1280, height: 960 } },
    jspsych_version: jspsychVersion
  }
  const clock = { t: 1000 }
  if (plans.length < s.schedule.length) {
    plans = [...plans, ...plans.slice(1).map(reversed)].slice(0, s.schedule.length)
  }

  const n = stopAfter === null ? s.schedule.length : stopAfter
  for (let i = 0; i < n; i++) {
    s.trials.push({
      ...runTrial(s.schedule[i], plans[i], clock),
      trial_type: 'tape-learning',
      trial_index: i,
      plugin_version: '0.7.1',
      session_id: id,
      participant_id: participant,
      experiment_version: c.version
    })
  }

  if (stopAfter === null) {
    s.complete = true
    s.completed_at = iso(clock.t)
  } else {
    s.checkpoints[s.schedule[n].id] = {
      phase: 'learn',
      revealed: [3],
      events: [],
      comparisons: [],
      started_at: iso(clock.t),
      elapsed_ms: 900
    }
  }
  s.updated_at = iso(clock.t)
  return C.exportSession(s, iso(clock.t + 5000))
}

const trialCSV = s => C.csv(C.trialRows(s))
const eventCSV = s => C.csv(C.eventRows(s))

const write = (dir, name, text) => {
  fs.mkdirSync(path.join(__dirname, dir), { recursive: true })
  fs.writeFileSync(path.join(__dirname, dir, name), text)
}

const json = s => JSON.stringify(s, null, 2)

const practice = { clicks: [0, 19, 3, 16, 7, 12, 1, 10], sliders: [null, 70, 30] }

/* good sessions */

const mixed = makeSession('a1b2c3d4-0000-4000-8000-000000000001', 'P-MIXED', [practice,
  { clicks: [0, 5, 10, 15, 2, 7, 12, 17], sliders: [72, 40, null] },
  { clicks: [2, 4, 6, 8, 10, 12, 14, 16], sliders: [10, 90, 55] },
  { clicks: [19, 0, 9, 10, 1, 18, 5, 14], sliders: [50, 51, 49] },
  { clicks: [7, 8, 9, 6, 11, 5, 12, 4], sliders: [100, 0, null] },
  { clicks: [3, 11, 17, 0, 19, 8, 14, 6], sliders: [66, 33, 80] }
])
write('good', `tape-learning-${mixed.session_id}.json`, json(mixed))
write('good', `tape-learning-${mixed.session_id}.csv`, trialCSV(mixed))
write('good', `tape-learning-events-${mixed.session_id}.csv`, eventCSV(mixed))

const edges = makeSession('a1b2c3d4-0000-4000-8000-000000000002', 'P-EDGES', [practice,
  { clicks: [0, 19, 1, 18, 2, 17, 3, 16], sliders: [60, 40, 50] },
  { clicks: [19, 0, 18, 1, 17, 2, 16, 3], sliders: [20, 80, 65] },
  { clicks: [0, 1, 2, 3, 4, 5, 6, 7], sliders: [35, 70, 90] },
  { clicks: [19, 18, 17, 16, 15, 14, 13, 12], sliders: [45, 55, 5] },
  { clicks: [10, 9, 11, 8, 12, 7, 13, 6], sliders: [95, 15, 25] }
])
write('good', `tape-learning-${edges.session_id}.json`, json(edges))

const spread = makeSession('a1b2c3d4-0000-4000-8000-000000000003', 'P-SPREAD', [practice,
  { clicks: [0, 3, 6, 9, 12, 15, 18, 1], sliders: [30, 60, 75] },
  { clicks: [19, 16, 13, 10, 7, 4, 1, 18], sliders: [50, 45, 85] },
  { clicks: [10, 0, 19, 5, 15, 2, 8, 12], sliders: [40, 40, 40] },
  { clicks: [1, 3, 5, 7, 9, 11, 13, 15], sliders: [12, 88, 64] },
  { clicks: [18, 16, 14, 12, 10, 8, 6, 4], sliders: [77, 23, 51] }
])
write('good', `tape-learning-${spread.session_id}.json`, json(spread))

// never moves a slider, saved as a raw jsPsych.data.get().json() array
const still = makeSession('a1b2c3d4-0000-4000-8000-000000000004', '', [practice,
  { clicks: [0, 10, 5, 15, 2, 12, 7, 17], sliders: [null, null, null] },
  { clicks: [5, 6, 7, 8, 9, 10, 11, 12], sliders: [null, null, null] },
  { clicks: [12, 2, 18, 8, 0, 4, 6, 14], sliders: [null, null, null] },
  { clicks: [19, 0, 9, 1, 18, 10, 2, 17], sliders: [null, null, null] },
  { clicks: [9, 10, 11, 3, 4, 13, 14, 15], sliders: [null, null, null] }
])
write('good', 'jspsych_data_still.json', JSON.stringify(still.trials))

/* bad sessions, each one must be refused */

// stop button version (0.5.0)
const stopEra = structuredClone(mixed)
stopEra.session_id = 'a1b2c3d4-0000-4000-8000-000000000005'
stopEra.experiment_version = '0.5.0'
stopEra.trials.forEach(t => {
  Object.assign(t, {
    session_id: stopEra.session_id,
    experiment_version: '0.5.0',
    plugin_version: '0.5.0',
    stop_reason: 'ready',
    ready_to_infer: true,
    at_example_cap: false
  })
})
write('bad', `tape-learning-${stopEra.session_id}.json`, json(stopEra))

const partial = makeSession('a1b2c3d4-0000-4000-8000-000000000006', 'P-QUIT', [practice,
  { clicks: [0, 5, 10, 15, 2, 7, 12, 17], sliders: [60, 40, 50] },
  { clicks: [3, 9, 15, 1, 4, 8, 11, 19], sliders: [30, 60, 70] }
], { stopAfter: 3 })
write('bad', `tape-learning-${partial.session_id}.json`, json(partial))
write('bad', `tape-learning-${partial.session_id}.csv`, trialCSV(partial))

// 4 reveals (revealFraction 0.2)
const four = makeSession('a1b2c3d4-0000-4000-8000-000000000007', 'P-CAP4', [
  { clicks: [0, 5, 10, 15], sliders: [60, 40, 50] },
  { clicks: [3, 9, 1, 2], sliders: [30, 60, 70] },
  { clicks: [2, 9, 4, 5], sliders: [30, 60, 70] },
  { clicks: [11, 12, 13, 0], sliders: [30, 60, 70] },
  { clicks: [19, 0, 7, 8], sliders: [30, 60, 70] },
  { clicks: [6, 16, 7, 8], sliders: [30, 60, 70] }
], { config: { ...CONFIG, revealFraction: 0.2 } })
write('bad', `tape-learning-${four.session_id}.json`, json(four))

const tampered = structuredClone(edges)
tampered.session_id = 'a1b2c3d4-0000-4000-8000-000000000008'
tampered.trials.forEach(t => {
  t.session_id = tampered.session_id
})
tampered.trials[2].revealed_values[0] = (tampered.trials[2].revealed_values[0] + 1) % 11
write('bad', `tape-learning-${tampered.session_id}.json`, json(tampered))

const text = json(edges)
write('bad', 'truncated.json', text.slice(0, Math.floor(text.length / 2)))
console.log('fixtures written')
