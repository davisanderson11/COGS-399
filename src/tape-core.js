(function (root, factory) {
  const api = factory()
  if (typeof module === 'object' && module.exports) module.exports = api
  else root.TapeCore = api
})(typeof globalThis !== 'undefined' ? globalThis : this, () => {
  'use strict'

  // mulberry32 seeded with an fnv-1a hash of the seed string
  const rng = seed => {
    let state = 2166136261
    for (const ch of String(seed)) state = Math.imul(state ^ ch.charCodeAt(0), 16777619)
    return () => {
      state += 0x6D2B79F5
      let t = Math.imul(state ^ state >>> 15, 1 | state)
      t ^= t + Math.imul(t ^ t >>> 7, 61 | t)
      return ((t ^ t >>> 14) >>> 0) / 4294967296
    }
  }

  const shuffle = (items, random) => {
    const out = items.slice()
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1))
      ;[out[i], out[j]] = [out[j], out[i]]
    }
    return out
  }

  const validateConfig = config => {
    if (!Number.isInteger(config.tapeLength) || config.tapeLength < 8 || config.tapeLength > 60) {
      throw new Error('tapeLength must be an integer from 8 to 60')
    }
    if (config.regularTrials !== 10) throw new Error('the pilot needs exactly ten regular trials')
    if (config.testPairs !== 3) throw new Error('the pilot needs exactly three comparisons per trial')
    if (!Number.isFinite(config.revealFraction) || config.revealFraction <= 0 || config.revealFraction >= 1) {
      throw new Error('revealFraction must be between 0 and 1')
    }
    if (config.valueMin !== 0 || config.valueMax !== 10) throw new Error('values must run from 0 to 10')

    // keep enough closed cells for the comparisons
    const reveals = Math.max(1, Math.floor(config.revealFraction * config.tapeLength))
    const maxExamples = Math.min(reveals, config.tapeLength - 2 * config.testPairs)
    return { ...config, maxExamples }
  }

  const sliderStart = 50
  const practiceValue = 5

  const randomTape = (n, seed, min = 0, max = 10) => {
    const random = rng(seed)
    return Array.from({ length: n }, () => min + Math.floor(random() * (max - min + 1)))
  }

  const makeSchedule = (config, seed) => {
    const c = validateConfig(config)
    const practice = { condition: 'practice', rule: null, values: Array(c.tapeLength).fill(practiceValue) }
    const regular = Array.from({ length: c.regularTrials }, (_, i) => ({
      condition: 'random',
      rule: null,
      values: randomTape(c.tapeLength, `${seed}:values:${i + 1}`, c.valueMin, c.valueMax)
    }))

    return [practice, ...regular].map((entry, i) => ({
      ...entry,
      id: i === 0 ? 'practice' : `trial-${i}`,
      isPractice: i === 0,
      trialNumber: i,
      trialCount: c.regularTrials,
      tapeLength: c.tapeLength,
      maxExamples: c.maxExamples,
      testPairs: c.testPairs,
      seed: `${seed}:${i}`
    }))
  }

  const chooseTestPairs = (n, revealed, count, seed) => {
    const seen = new Set(revealed)
    const available = Array.from({ length: n }, (_, i) => i).filter(i => !seen.has(i))
    if (available.length < count * 2) throw new Error('Not enough unrevealed cells for the comparisons')

    const selected = shuffle(available, rng(`${seed}:pairs`)).slice(0, count * 2)
    const side = rng(`${seed}:sides`)

    // random which cell is A
    return Array.from({ length: count }, (_, i) => {
      const pair = selected.slice(i * 2, i * 2 + 2).sort((a, b) => a - b)
      return side() < 0.5 ? pair : pair.reverse()
    })
  }

  // records shared by the plugin, app and fixtures

  const revealData = (values, index, before, inputMode) => ({
    position: index,
    displayed_position: index + 1,
    value: values[index],
    examples_before: before.length,
    input_mode: inputMode,
    available_positions: values.map((_, i) => i).filter(i => !before.includes(i))
  })

  const comparisonResult = (values, pair, pairIndex, likelihood, adjustments, rt) => {
    const [a, b] = pair.map(i => values[i])
    return {
      pair_index: pairIndex,
      positions: pair.slice(),
      displayed_positions: pair.map(i => i + 1),
      likelihood_a_higher: likelihood,
      slider_start: sliderStart,
      adjustments,
      actual_values: [a, b],
      a_higher: a > b,
      tie: a === b,
      rt_ms: rt
    }
  }

  const trialResult = (spec, state, rt, completedAt) => {
    const lastResponse = state.events.findLast(e => e.type === 'comparison_response')
    return {
      trial_id: spec.id,
      is_practice: spec.isPractice,
      trial_number: spec.trialNumber,
      condition: spec.condition,
      tape_length: spec.tapeLength,
      rule: spec.rule,
      true_values: spec.values.slice(),
      trial_seed: spec.seed,
      max_examples: spec.maxExamples,
      reveal_budget_fraction: spec.maxExamples / spec.tapeLength,
      examples_seen: state.revealed.length,
      reveal_order: state.revealed.slice(),
      revealed_values: state.revealed.map(i => spec.values[i]),
      test_type: 'likelihood_comparison',
      comparisons: structuredClone(state.comparisons),
      learning_rt_ms: state.learning_rt_ms,
      comparison_rt_ms: lastResponse.elapsed_ms - state.learning_rt_ms,
      rt,
      started_at: state.started_at,
      completed_at: completedAt,
      events: structuredClone(state.events)
    }
  }

  // older sessions lack the version fields
  const exportSession = (s, now) => ({
    schema_version: s.schema_version || '1.0.0',
    experiment_version: s.experiment_version || s.config?.version || '0.1.0',
    jspsych_version: '8.3.0',
    ...s,
    export_at: now
  })

  const trialRows = s => s.trials.map(t => ({ session_id: s.session_id, participant_id: s.participant_id, ...t }))

  const eventRows = s => s.trials.flatMap(t => t.events.map((e, i) => ({
    session_id: s.session_id,
    participant_id: s.participant_id,
    trial_id: t.trial_id,
    is_practice: t.is_practice,
    event_index: i,
    ...e
  })))

  const csv = rows => {
    if (!rows.length) return ''
    const keys = [...new Set(rows.flatMap(row => Object.keys(row)))]
    const cell = v => {
      let text = v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v)

      // no spreadsheet formulas from free text
      if (/^[=+@\-\t\r]/.test(text) && typeof v !== 'number') text = `'${text}`
      return `"${text.replace(/"/g, '""')}"`
    }
    return [keys.map(cell).join(','), ...rows.map(row => keys.map(k => cell(row[k])).join(','))].join('\r\n')
  }

  return {
    rng,
    shuffle,
    validateConfig,
    randomTape,
    makeSchedule,
    chooseTestPairs,
    sliderStart,
    practiceValue,
    revealData,
    comparisonResult,
    trialResult,
    exportSession,
    trialRows,
    eventRows,
    csv
  }
})
