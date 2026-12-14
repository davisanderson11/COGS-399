const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const C = require('../src/tape-core.js')

const config = { tapeLength: 20, regularTrials: 10, revealFraction: 0.2, testPairs: 3, valueMin: 0, valueMax: 10 }

test('one practice and ten random trials, same for the same seed', () => {
  const a = C.makeSchedule(config, 'seed-1')
  assert.deepEqual(a, C.makeSchedule(config, 'seed-1'))
  assert.notDeepEqual(a[1].values, C.makeSchedule(config, 'seed-2')[1].values)
  assert.equal(a.length, 11)
  assert.equal(a.filter(t => t.isPractice).length, 1)
  assert.equal(a[0].id, 'practice')
  assert.ok(a.slice(1).every(t => t.condition === 'random' && t.rule === null))
  assert.deepEqual(a[0].values, Array(20).fill(C.practiceValue))
})

test('regular tapes are uniform 0-10 with no neighbour correlation', () => {
  const values = []
  const pairs = []
  for (let s = 0; s < 4000; s++) {
    const v = C.randomTape(20, `uniform-${s}`)
    values.push(...v)
    for (let i = 1; i < 20; i++) pairs.push([v[i - 1], v[i]])
  }
  for (let k = 0; k <= 10; k++) {
    const share = values.filter(v => v === k).length / values.length
    assert.ok(Math.abs(share - 1 / 11) < 0.004, `value ${k}`)
  }
  const mean = values.reduce((a, b) => a + b) / values.length
  const cov = pairs.reduce((a, [x, y]) => a + (x - mean) * (y - mean), 0) / pairs.length
  // variance of a uniform 0-10 integer
  const variance = (11 ** 2 - 1) / 12
  assert.ok(Math.abs(cov / variance) < 0.02, `neighbour correlation ${cov / variance}`)
})

test('tapes are valid and distinct for every supported length', () => {
  for (const n of [8, 12, 20, 40, 60]) {
    for (const seed of ['a', 'b', 'c']) {
      const s = C.makeSchedule({ ...config, tapeLength: n }, seed)
      assert.equal(new Set(s.map(t => t.values.join(','))).size, 11)
      for (const t of s) {
        assert.equal(t.values.length, n)
        assert.ok(t.values.every(v => Number.isInteger(v) && v >= 0 && v <= 10))
        assert.ok(t.maxExamples <= n - 6)
      }
    }
  }
})

test('reveal count scales with the reveal fraction', () => {
  for (const [tapeLength, budget] of [[8, 1], [10, 2], [20, 4], [40, 8], [60, 12]]) {
    assert.equal(C.validateConfig({ ...config, tapeLength }).maxExamples, budget)
    assert.ok(C.makeSchedule({ ...config, tapeLength }, 'budget').every(t => t.maxExamples === budget))
  }
})

test('reveals leave six closed cells for the comparisons', () => {
  assert.equal(C.validateConfig({ ...config, tapeLength: 8, revealFraction: 0.4 }).maxExamples, 2)
  assert.equal(C.validateConfig({ ...config, tapeLength: 10, revealFraction: 0.9 }).maxExamples, 4)
})

test('shipped config gives eight reveals', () => {
  const sandbox = { window: {} }
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'config.js'), 'utf8'), sandbox)
  assert.equal(C.validateConfig(sandbox.window.TAPE_CONFIG).maxExamples, 8)
})

test('comparison pairs are six distinct closed cells', () => {
  for (const n of [8, 20, 60]) {
    const revealed = Array.from({ length: n - 6 }, (_, i) => i)
    const pairs = C.chooseTestPairs(n, revealed, 3, 's')
    assert.equal(pairs.length, 3)
    assert.equal(new Set(pairs.flat()).size, 6)
    assert.ok(pairs.flat().every(i => !revealed.includes(i)))
    assert.deepEqual(pairs, C.chooseTestPairs(n, revealed, 3, 's'))
  }
  assert.throws(() => C.chooseTestPairs(8, [0, 1, 2], 3, 's'), /Not enough/)

  const pairs = Array.from({ length: 400 }, (_, s) => C.chooseTestPairs(20, [], 3, `side-${s}`)).flat()
  const left = pairs.filter(([a, b]) => a < b).length / pairs.length
  assert.ok(Math.abs(left - 0.5) < 0.05, 'A is the left cell about half the time')
})

test('bad settings throw', () => {
  assert.throws(() => C.validateConfig({ ...config, regularTrials: 5 }), /ten/)
  assert.throws(() => C.validateConfig({ ...config, tapeLength: 3 }), /8 to 60/)
  assert.throws(() => C.validateConfig({ ...config, testPairs: 4 }), /three/)
  for (const revealFraction of [0, 1, -1, NaN]) {
    assert.throws(() => C.validateConfig({ ...config, revealFraction }), /revealFraction/)
  }
})

test('csv keeps nested fields and escapes formulas', () => {
  const csv = C.csv([{ description: '=1+1', events: [{ value: 5 }], rt: 123 }, { description: 'a,"b"\nnext', rt: 0 }])
  assert.ok(csv.includes("'=1+1"))
  assert.ok(csv.includes('""value"":5'))
  assert.ok(csv.includes('a,""b""\nnext'))
})
