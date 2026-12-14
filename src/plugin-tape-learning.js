(function () {
  'use strict'

  const C = window.TapeCore
  const { INT, FLOAT, BOOL, STRING, COMPLEX } = jsPsychModule.ParameterType

  class TapeLearningPlugin {
    static info = {
      name: 'tape-learning',
      version: '0.7.1',
      parameters: {
        specification: { type: jsPsychModule.ParameterType.OBJECT, default: undefined }
      },
      data: {
        trial_id: { type: STRING },
        is_practice: { type: BOOL },
        trial_number: { type: INT },
        condition: { type: STRING },
        tape_length: { type: INT },
        rule: { type: STRING },
        true_values: { type: INT, array: true },
        trial_seed: { type: STRING },
        max_examples: { type: INT },
        reveal_budget_fraction: { type: FLOAT },
        examples_seen: { type: INT },
        reveal_order: { type: INT, array: true },
        revealed_values: { type: INT, array: true },
        test_type: { type: STRING },
        comparisons: { type: COMPLEX, array: true },
        learning_rt_ms: { type: INT },
        comparison_rt_ms: { type: INT },
        rt: { type: INT },
        started_at: { type: STRING },
        completed_at: { type: STRING },
        events: { type: COMPLEX, array: true }
      }
    }

    constructor (jsPsych) {
      this.jsPsych = jsPsych
    }

    trial (display, trial) {
      const spec = trial.specification
      const saved = window.TapeSession.getCheckpoint(spec.id)
      const state = saved || {
        phase: 'learn',
        revealed: [],
        events: [],
        comparisons: [],
        started_at: new Date().toISOString(),
        elapsed_ms: 0
      }
      const previousElapsed = state.elapsed_ms || 0
      const start = performance.now()
      const total = spec.trialCount
      let finished = false

      const elapsed = () => Math.round(previousElapsed + performance.now() - start)

      const checkpoint = () => {
        state.elapsed_ms = elapsed()
        window.TapeSession.checkpoint(spec.id, structuredClone(state))
      }

      const event = (type, data = {}) => {
        state.events.push({ type, elapsed_ms: elapsed(), timestamp: new Date().toISOString(), ...data })
        checkpoint()
      }

      const scrollTop = () => window.scrollTo({ top: 0, behavior: 'instant' })

      // second click of a double click lands on the next screen
      const repeat = e => e.detail > 1

      const header = () => {
        const label = spec.isPractice ? 'Practice trial' : `Trial ${spec.trialNumber} of ${total}`
        return `<p class="trial-label">${label}</p>`
      }

      const cellHTML = (value, i, pair, showAll) => {
        const seen = showAll || state.revealed.includes(i)
        const pairIndex = pair.indexOf(i)
        const marked = pairIndex >= 0
        const label = pairIndex === 0 ? 'A' : 'B'
        const canReveal = state.phase === 'learn' && !seen && state.revealed.length < spec.maxExamples
        const color = value === 0 ? 'zero' : value <= 5 ? 'medium' : 'high'
        const classes = seen ? `revealed ${color}` : marked ? 'probe' : ''
        const aria = seen ? `value ${value}` : marked ? `cell ${label}, hidden` : 'hidden'
        const text = seen ? value : marked ? label : ''
        return `<div class="cell-wrap">
          <span class="cell-index" aria-hidden="true">${i + 1}</span>
          <button type="button" class="tape-cell ${classes}" data-cell="${i}" ${canReveal ? '' : 'disabled'}
            aria-label="Position ${i + 1}, ${aria}">${text}</button>
        </div>`
      }

      const tapeHTML = (pair = [], showAll = false) => `<div class="tape-scroll">
        <div class="tape" role="group" aria-label="Row of cells">
          ${spec.values.map((value, i) => cellHTML(value, i, pair, showAll)).join('')}
        </div>
      </div>`

      const showLearn = () => {
        const count = state.revealed.length
        const atCap = count >= spec.maxExamples
        const last = state.revealed[count - 1]
        const status = count ? `Position ${last + 1} revealed: ${spec.values[last]}.` : 'Click a cell to begin.'

        display.innerHTML = `${header()}
          <p class="example-limit">Cells opened: ${count} of ${spec.maxExamples}</p>
          <p class="task-instructions">Click cells to see their values.</p>
          ${spec.isPractice ? '<p class="muted">At the end of the practice trial you will see all the values.</p>' : ''}
          ${tapeHTML()}
          <div class="actions">
            <button class="jspsych-btn" id="continue-learn" ${atCap ? '' : 'disabled'}>Continue</button>
          </div>
          <div class="status" aria-live="polite">${status}</div>`

        display.querySelectorAll('[data-cell]:not(:disabled)').forEach(button => button.addEventListener('click', click => {
          const index = Number(button.dataset.cell)
          if (repeat(click) || state.phase !== 'learn' || state.revealed.includes(index) || state.revealed.length >= spec.maxExamples) return

          const before = state.revealed.slice()
          state.revealed.push(index)
          event('reveal', C.revealData(spec.values, index, before, click.detail === 0 ? 'keyboard' : 'pointer'))

          // keep the scroll position on narrow screens
          const scroll = display.querySelector('.tape-scroll').scrollLeft
          showLearn()
          display.querySelector('.tape-scroll').scrollLeft = scroll

          // keyboard users move on to the next closed cell
          if (click.detail === 0) {
            const available = [...display.querySelectorAll('[data-cell]:not(:disabled)')]
            const next = available.find(b => Number(b.dataset.cell) > index) || available[0] || display.querySelector('#continue-learn')
            next.focus({ preventScroll: true })
          }
        }))

        display.querySelector('#continue-learn').addEventListener('click', e => {
          if (repeat(e) || state.phase !== 'learn' || state.revealed.length < spec.maxExamples) return
          state.learning_rt_ms = elapsed()
          state.test_pairs = C.chooseTestPairs(spec.tapeLength, state.revealed, spec.testPairs, spec.seed)
          state.comparison_started_ms = elapsed()
          state.phase = 'compare'
          event('reveals_complete', { examples_seen: count })
          showCompare()
          scrollTop()
        })
      }

      const showCompare = () => {
        const pairIndex = state.comparisons.length
        const pair = state.test_pairs[pairIndex]

        display.innerHTML = `${header()}
          <h2>How likely is it that A is higher than B?</h2>
          <p>Comparison ${pairIndex + 1} of ${spec.testPairs}</p>
          ${tapeHTML(pair)}
          <p class="task-instructions">
            A is position ${pair[0] + 1}. B is position ${pair[1] + 1}.<br>
            If you think they have the same value, leave it at ${C.sliderStart}%. Give your best guess if you are unsure.
          </p>
          <div class="likelihood">
            <input type="range" id="likelihood" min="0" max="100" step="1" value="${C.sliderStart}"
              aria-label="How likely it is that A is higher than B, in percent">
            <div class="likelihood-scale">
              <span>0%<br>Definitely not</span>
              <output id="likelihood-value" for="likelihood">${C.sliderStart}%</output>
              <span>100%<br>Definitely</span>
            </div>
          </div>
          <div class="actions"><button class="jspsych-btn" id="submit-likelihood">Continue</button></div>`

        const slider = display.querySelector('#likelihood')
        const submit = display.querySelector('#submit-likelihood')
        // the slider restarts at 50 after a resume, so the count does too
        let adjustments = 0

        slider.addEventListener('input', () => {
          display.querySelector('#likelihood-value').textContent = `${slider.value}%`
        })

        slider.addEventListener('change', () => {
          adjustments++
          event('likelihood_adjust', { pair_index: pairIndex, value: Number(slider.value) })
        })

        submit.addEventListener('click', e => {
          if (repeat(e) || state.phase !== 'compare' || state.comparisons.length !== pairIndex) return
          const rt = elapsed() - state.comparison_started_ms
          const comparison = C.comparisonResult(spec.values, pair, pairIndex, Number(slider.value), adjustments, rt)
          state.comparisons.push(comparison)
          state.phase = state.comparisons.length === spec.testPairs ? 'feedback' : 'compare'
          state.comparison_started_ms = elapsed()
          event('comparison_response', comparison)
          if (state.phase === 'feedback') showFeedback()
          else showCompare()
          scrollTop()
        })
      }

      const finish = () => {
        if (finished) return
        finished = true
        event('trial_complete')
        document.removeEventListener('visibilitychange', visibility)
        window.removeEventListener('pagehide', pageHide)
        this.jsPsych.finishTrial(C.trialResult(spec, state, elapsed(), new Date().toISOString()))
      }

      const practiceRows = () => state.comparisons.map((p, i) => `<tr>
        <td>${i + 1}</td><td>${p.likelihood_a_higher}%</td><td>${p.actual_values[0]}</td><td>${p.actual_values[1]}</td>
      </tr>`).join('')

      const showFeedback = () => {
        if (spec.isPractice) {
          display.innerHTML = `${header()}
            <h2>Practice complete</h2>
            <p class="task-instructions">Every cell in this practice trial had a value of ${C.practiceValue}, so A and B were the same in all three comparisons. When you think A and B have the same value, ${C.sliderStart}% is the answer that fits.</p>
            ${tapeHTML([], true)}
            <table class="result-table">
              <thead><tr><th>Comparison</th><th>Your answer</th><th>Value of A</th><th>Value of B</th></tr></thead>
              <tbody>${practiceRows()}</tbody>
            </table>
            <p class="task-instructions">Now the ${total} main trials start. You will not see the values after these trials.</p>
            <button class="jspsych-btn" id="continue">Start main trials</button>`
        } else {
          const more = spec.trialNumber < total
          display.innerHTML = `${header()}
            <div class="completion">
              <h2>Trial complete</h2>
              <p>${more ? 'Click to start the next trial.' : 'You have finished all the trials.'}</p>
              <button class="jspsych-btn" id="continue">${more ? 'Next trial' : 'Finish'}</button>
            </div>`
        }
        display.querySelector('#continue').addEventListener('click', e => {
          if (!repeat(e)) finish()
        })
      }

      const visibility = () => event('visibility_change', { hidden: document.hidden, phase: state.phase })
      const pageHide = () => {
        if (!finished) event('page_hide', { phase: state.phase })
      }

      document.addEventListener('visibilitychange', visibility)
      window.addEventListener('pagehide', pageHide)
      event(saved ? 'resume' : 'trial_start', { phase: state.phase })

      if (state.phase === 'learn') showLearn()
      else if (state.phase === 'compare') showCompare()
      else showFeedback()
      scrollTop()
    }
  }

  window.TapeLearningPlugin = TapeLearningPlugin
})()
