// needs a running server (npm start) and playwright, or PLAYWRIGHT_MODULE pointing at it
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

const url = process.env.TEST_URL || 'http://127.0.0.1:8080'
const dir = path.resolve(__dirname, '..', 'tmp', 'screenshots')
const oldFields = [
  'predictions', 'rule_description', 'confidence', 'subjective_difficulty', 'reported_examples_needed',
  'reported_rule_clear', 'comparison_accuracy', 'correct_comparisons', 'stop_reason', 'ready_to_infer',
  'at_example_cap', 'sample_count_censored', 'cap_censored'
]

const shot = (page, name) => page.screenshot({ path: path.join(dir, `${name}.png`), fullPage: true })
const fitsWidth = page => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)

const revealAll = async page => {
  while ((await page.locator('.tape-cell.revealed').count()) < 8) {
    await page.locator('[data-cell]:not(:disabled)').first().click()
  }
}

const readDownload = async (page, selector) => {
  const pending = page.waitForEvent('download')
  await page.locator(selector).click()
  return (await pending).path()
}

const checkTrial = t => {
  assert.equal(t.max_examples, 8)
  assert.equal(t.reveal_budget_fraction, 0.4)
  assert.equal(t.comparisons.length, 3)
  assert.equal(new Set(t.comparisons.flatMap(p => p.positions)).size, 6)
  for (const p of t.comparisons) {
    assert.ok(p.positions.every(i => !t.reveal_order.includes(i)))
    const [a, b] = p.positions.map(i => t.true_values[i])
    assert.deepEqual(p.actual_values, [a, b])
    assert.equal(p.a_higher, a > b)
    assert.equal(p.tie, a === b)
    assert.equal(p.slider_start, 50)
    assert.ok(p.rt_ms >= 0)
  }
  assert.deepEqual(t.comparisons.map(p => p.likelihood_a_higher), [50, 80, 15])
  assert.equal(t.comparisons[0].adjustments, 0, 'untouched slider is recorded')
  assert.equal(t.test_type, 'likelihood_comparison')
  assert.equal(t.events.filter(e => e.type === 'reveal').length, t.examples_seen)
  assert.equal(t.events.filter(e => e.type === 'comparison_response').length, 3)
  assert.ok(t.learning_rt_ms >= 0)
  assert.ok(t.comparison_rt_ms >= 0)
  for (const field of oldFields) assert.ok(!(field in t), field)
}

const main = async () => {
  const channel = process.env.TEST_BROWSER_CHANNEL
  const browser = await chromium.launch({ headless: true, ...(channel ? { channel } : {}) })
  const context = await browser.newContext({ viewport: { width: 1280, height: 960 }, acceptDownloads: true })
  const page = await context.newPage()
  const errors = []
  context.on('page', p => p.on('pageerror', e => errors.push(e.message)))
  page.on('pageerror', e => errors.push(e.message))
  fs.mkdirSync(dir, { recursive: true })

  await page.goto(`${url}/?seed=browser-smoke`)
  await shot(page, 'welcome')
  await page.locator('#participant').fill('AUTOMATED-TEST')
  await page.locator('#start-form button').click()
  assert.ok(await page.locator('#continue-learn').isDisabled())

  // reveals survive a reload
  await page.locator('[data-cell="0"]').click()
  await page.locator('[data-cell="19"]').click()
  await shot(page, 'learning')
  assert.equal(await page.locator('.tape-cell.revealed').count(), 2)
  await page.reload()
  await page.locator('#resume').click()
  assert.equal(await page.locator('.tape-cell.revealed').count(), 2)

  for (let trial = 0; trial < 11; trial++) {
    if (trial === 1) {
      for (let i = 0; i < 7; i++) await page.locator(`[data-cell="${i}"]`).click()
      assert.ok(await page.locator('#continue-learn').isDisabled(), 'no continue before eight reveals')
      await page.locator('[data-cell="7"]').click()
      assert.equal(await page.locator('[data-cell]:not(:disabled)').count(), 0, 'eight reveal cap')
      assert.equal(await page.locator('.tape-cell.revealed').count(), 8)
      await shot(page, 'regular-trial')
    } else {
      await revealAll(page)
    }
    assert.equal(await page.locator('#ready,#unsure').count(), 0, 'no stop buttons')
    await page.locator('#continue-learn').click()

    for (let comparison = 0; comparison < 3; comparison++) {
      assert.equal(await page.locator('.tape-cell.probe').count(), 2)
      // A can be either side, check it against the instructions
      const probes = await page.locator('.tape-cell.probe').evaluateAll(els => els.map(c => [Number(c.dataset.cell), c.textContent]))
      assert.deepEqual(probes.map(([, label]) => label).sort(), ['A', 'B'])
      const [a, b] = ['A', 'B'].map(label => probes.find(p => p[1] === label)[0] + 1)
      assert.ok((await page.locator('.task-instructions').innerText()).includes(`A is position ${a}. B is position ${b}.`))
      assert.equal(await page.locator('textarea,select,input:not([type="range"])').count(), 0, 'no typed answers')
      assert.equal(await page.locator('[data-cell]:not(:disabled)').count(), 0, 'no reveals during comparisons')
      assert.equal(await page.locator('#likelihood').inputValue(), '50', 'slider starts at 50')
      assert.ok(await page.locator('#submit-likelihood').isEnabled(), 'staying at 50 is allowed')

      // resume keeps the current comparison, the slider starts over
      if (trial === 0 && comparison === 1) {
        const cells = () => page.locator('.tape-cell.probe').evaluateAll(els => els.map(c => c.dataset.cell))
        const before = await cells()
        await page.locator('#likelihood').fill('30')
        await page.reload()
        await page.locator('#resume').click()
        assert.deepEqual(await cells(), before)
        await shot(page, 'comparison')
      }

      if (comparison > 0) await page.locator('#likelihood').fill(comparison === 1 ? '80' : '15')
      await page.locator('#submit-likelihood').click()
    }

    if (trial === 0) assert.equal(await page.locator('.result-table tbody tr').count(), 3)
    else assert.equal(await page.locator('.result-table').count(), 0, 'no feedback on regular trials')
    await page.locator('#continue').click()
  }

  await page.locator('#download-json').waitFor()
  const data = JSON.parse(fs.readFileSync(await readDownload(page, '#download-json'), 'utf8'))
  assert.equal(data.trials.length, 11)
  assert.equal(data.trials.filter(t => !t.is_practice).length, 10)
  assert.ok(data.complete)
  assert.equal(data.schema_version, '4.0.0')
  assert.equal(data.experiment_version, '0.7.1')
  assert.ok(data.trials.every(t => t.examples_seen === 8))
  assert.ok(data.trials.slice(1).every(t => t.condition === 'random' && t.rule === null))
  assert.equal(new Set(data.trials.slice(1).map(t => t.true_values.join(','))).size, 10)
  data.trials.forEach(checkTrial)
  assert.equal(data.trials[0].comparisons[1].adjustments, 1, 'moves before a reload are not counted')
  assert.ok(data.trials[0].events.filter(e => e.type === 'resume').length >= 2)

  for (const id of ['#download-csv', '#download-events']) {
    assert.ok(fs.statSync(await readDownload(page, id)).size > 100)
  }
  await shot(page, 'complete')

  // narrow screen
  const mobile = await context.newPage()
  await mobile.setViewportSize({ width: 390, height: 844 })
  await mobile.goto(url)
  await mobile.locator('#start-form button').click()
  await mobile.locator('[data-cell="0"]').click()
  assert.ok(await fitsWidth(mobile))
  await shot(mobile, 'mobile')
  await revealAll(mobile)
  await mobile.locator('#continue-learn').click()
  assert.ok(await fitsWidth(mobile))
  await shot(mobile, 'mobile-comparison')
  assert.ok(await mobile.locator('#likelihood').evaluate(e => e.getBoundingClientRect().right <= innerWidth))
  for (let i = 0; i < 3; i++) {
    await mobile.locator('#likelihood').fill('60')
    await mobile.locator('#submit-likelihood').click()
  }
  await mobile.locator('#continue').waitFor()

  // sessions from older versions stay downloadable for admins
  await page.evaluate(() => {
    for (const version of [1, 2, 3]) {
      const id = `legacy-${version}`
      localStorage.setItem(`tape-pilot-v${version}:latest`, id)
      localStorage.setItem(`tape-pilot-v${version}:${id}`, JSON.stringify({
        session_id: id,
        schema_version: `${version}.0.0`,
        config: { version: `0.${version}.0` },
        trials: [],
        checkpoints: {},
        complete: false
      }))
    }
  })
  await page.reload()
  assert.equal(await page.locator('[data-legacy-index]').count(), 0, 'hidden from participants')
  await page.goto(`${url}/?seed=browser-smoke&admin=1`)
  assert.equal(await page.locator('[data-legacy-index]').count(), 3)
  for (const [index, version] of [[0, 3], [1, 2], [2, 1]]) {
    const legacy = JSON.parse(fs.readFileSync(await readDownload(page, `[data-legacy-index="${index}"]`), 'utf8'))
    assert.equal(legacy.session_id, `legacy-${version}`)
    assert.equal(legacy.experiment_version, `0.${version}.0`)
    assert.equal(legacy.schema_version, `${version}.0.0`)
  }

  assert.deepEqual(errors, [])
  console.log('Browser checks passed')
  await context.close()
  await browser.close()
}

main().catch(error => {
  console.error(error)
  process.exit(1)
})
