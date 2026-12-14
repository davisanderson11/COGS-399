(function () {
  'use strict'

  const C = window.TapeCore
  const root = document.querySelector('#experiment')
  const prefix = 'tape-pilot-v4:'
  const oldPrefixes = ['tape-pilot-v3:', 'tape-pilot-v2:', 'tape-pilot-v1:']

  // researcher tools only with ?admin=1
  const admin = new URLSearchParams(location.search).get('admin') === '1'

  let session
  let storageOK = true
  let config

  try {
    config = C.validateConfig(window.TAPE_CONFIG)
  } catch (error) {
    root.textContent = `Configuration error: ${error.message}`
    return
  }

  if (typeof initJsPsych !== 'function') {
    root.textContent = 'jsPsych could not load. Run npm install in this folder to restore the bundled library.'
    return
  }

  const load = (id, namespace = prefix) => {
    try {
      return JSON.parse(localStorage.getItem(namespace + id))
    } catch {
      return null
    }
  }

  let last
  let legacy = []
  try {
    last = load(localStorage.getItem(prefix + 'latest'))
    legacy = oldPrefixes.map(namespace => load(localStorage.getItem(namespace + 'latest'), namespace)).filter(Boolean)
  } catch {
    storageOK = false
  }

  const persist = () => {
    if (!session) return
    session.updated_at = new Date().toISOString()
    try {
      localStorage.setItem(prefix + session.session_id, JSON.stringify(session))
      localStorage.setItem(prefix + 'latest', session.session_id)
    } catch {
      storageOK = false
    }
    const warning = document.querySelector('#storage-warning')
    if (warning) warning.hidden = storageOK
    if (!storageOK) showStorageBanner()
  }

  // stays up during trials, outside the jspsych display
  const showStorageBanner = () => {
    if (document.querySelector('#storage-banner')) return
    const banner = document.createElement('p')
    banner.id = 'storage-banner'
    banner.className = 'error'
    banner.textContent = 'Your progress is no longer being saved in this browser. Do not close or reload this tab.'
    document.body.prepend(banner)
  }

  // every session in this browser, newest first
  const allSessions = () => {
    const sessions = []
    try {
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i)
        if (!key.startsWith(prefix) || key === prefix + 'latest') continue
        const s = load(key.slice(prefix.length))
        if (s && s.session_id) sessions.push(s)
      }
    } catch {
      return []
    }
    return sessions.sort((a, b) => String(b.started_at).localeCompare(String(a.started_at)))
  }

  window.TapeSession = {
    getCheckpoint: id => session.checkpoints[id] || null,
    checkpoint: (id, state) => {
      session.checkpoints[id] = state
      persist()
    }
  }

  const makeId = () => globalThis.crypto?.randomUUID
    ? crypto.randomUUID()
    : `s${Date.now()}-${Math.random().toString(36).slice(2, 10)}`

  const download = (name, content, mime) => {
    const link = document.createElement('a')
    const url = URL.createObjectURL(new Blob([content], { type: mime }))
    link.href = url
    link.download = name
    document.body.append(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 10000)
  }

  const exportJSON = (s = session) => {
    const data = C.exportSession(s, new Date().toISOString())
    download(`tape-learning-${s.session_id}.json`, JSON.stringify(data, null, 2), 'application/json')
  }

  const exportCSV = () => {
    download(`tape-learning-${session.session_id}.csv`, C.csv(C.trialRows(session)), 'text/csv')
  }

  const exportEvents = () => {
    download(`tape-learning-events-${session.session_id}.csv`, C.csv(C.eventRows(session)), 'text/csv')
  }

  const endScreen = () => {
    root.innerHTML = `<div class="completion">
      <h2>Thank you!</h2>
      <p>You have finished the experiment.</p>
      <p>Please download your data before you close this page.</p>
      <div class="actions">
        <button class="jspsych-btn" id="download-json">Download JSON</button>
        <button class="jspsych-btn" id="download-csv">Download trial CSV</button>
        <button class="jspsych-btn" id="download-events">Download event CSV</button>
      </div>
      <p id="storage-warning" class="error" ${storageOK ? 'hidden' : ''}>This browser could not save your data. Download it now.</p>
      ${admin ? '<p class="session-ref" id="session-ref"></p><button class="jspsych-btn" id="restart">Start another session</button>' : ''}
    </div>`

    document.querySelector('#download-json').onclick = () => exportJSON()
    document.querySelector('#download-csv').onclick = exportCSV
    document.querySelector('#download-events').onclick = exportEvents

    if (admin) {
      document.querySelector('#session-ref').textContent = `Session ${session.session_id}`
      document.querySelector('#restart').onclick = () => {
        last = session
        welcome()
      }
    }
  }

  const run = async s => {
    session = s
    persist()
    const done = new Set(session.trials.map(t => t.trial_id))
    const remaining = session.schedule.filter(t => !done.has(t.id))
    if (!remaining.length) {
      endScreen()
      return
    }

    // jspsych adds its own wrapper
    root.replaceChildren()

    const jsPsych = initJsPsych({
      display_element: 'experiment',
      show_progress_bar: false,
      on_data_update: data => {
        if (data.trial_type !== 'tape-learning') return
        // jspsych counters restart on every resume
        const trial = structuredClone(data)
        trial.trial_index = session.schedule.findIndex(t => t.id === data.trial_id)
        delete trial.time_elapsed
        session.trials = session.trials.filter(t => t.trial_id !== data.trial_id)
        session.trials.push(trial)
        delete session.checkpoints[data.trial_id]
        persist()
      },
      on_finish: () => {
        session.complete = true
        session.completed_at = new Date().toISOString()
        persist()
        endScreen()
      }
    })

    session.jspsych_version ??= jsPsych.version()
    jsPsych.data.addProperties({
      session_id: session.session_id,
      participant_id: session.participant_id,
      experiment_version: session.experiment_version
    })
    await jsPsych.run(remaining.map(specification => ({ type: TapeLearningPlugin, specification })))
  }

  const savedHTML = () => `<div class="saved-session">
    <p>${last.complete ? 'A completed session is saved in this browser.' : 'An unfinished session is saved in this browser.'}</p>
    <div class="actions">
      <button class="jspsych-btn" id="resume">${last.complete ? 'Open saved results' : 'Resume saved session'}</button>
      ${admin ? '<button class="jspsych-btn" id="saved-json">Download saved JSON</button>' : ''}
    </div>
  </div>`

  const legacyHTML = () => `<p class="muted">Data from earlier versions are saved in this browser.</p>
    <div class="actions">
      ${legacy.map((_, i) => `<button class="jspsych-btn" data-legacy-index="${i}">Download earlier session ${i + 1}</button>`).join('')}
    </div>`

  const sessionsHTML = sessions => `<p class="muted">All sessions saved in this browser.</p>
    <div class="actions">
      ${sessions.map((s, i) => `<button class="jspsych-btn" data-session-index="${i}">${s.complete ? 'Complete' : 'Unfinished'} session ${i + 1}</button>`).join('')}
    </div>`

  const welcome = () => {
    // non-admins only get resume for the latest unfinished session
    const showSaved = last && (admin || !last.complete)
    const sessions = admin ? allSessions() : []

    root.innerHTML = `<div class="instructions">
      ${showSaved ? savedHTML() : ''}
      <h1>Welcome!</h1>
      <p>Thank you for participating in this study.</p>
      <div class="instruction-text">
        <p>In each trial you will see a row of ${config.tapeLength} cells. Each cell has a hidden value from 0 to 10.</p>
        <p>Click a cell to see its value. Opened cells stay open. <strong class="high-value">Green</strong> means 6 to 10, <strong class="medium-value">yellow</strong> means 1 to 5, and <strong class="zero-value">red</strong> means 0.</p>
        <p>You will open ${config.maxExamples} cells in each trial. High values do not earn points.</p>
        <p>Then you will see three pairs of closed cells, marked A and B. For each pair, use the slider to say how likely it is that A has a higher value than B. If you think they have the same value, leave it at ${C.sliderStart}%.</p>
        <p>There is one practice trial and then ${config.regularTrials} main trials. There is no time limit.</p>
      </div>
      <form id="start-form">
        <label for="participant">Participant code (optional)</label>
        <input id="participant" type="text" maxlength="80" autocomplete="off">
        <div class="actions"><button class="jspsych-btn" type="submit">Begin practice</button></div>
      </form>
      <p id="storage-warning" class="error" ${storageOK ? 'hidden' : ''}>Your progress cannot be saved in this browser. Do not close or reload this tab.</p>
      ${sessions.length ? sessionsHTML(sessions) : ''}
      ${admin && legacy.length ? legacyHTML() : ''}
    </div>`

    if (showSaved) document.querySelector('#resume').onclick = () => run(last).catch(showError)
    if (showSaved && admin) document.querySelector('#saved-json').onclick = () => exportJSON(last)
    document.querySelectorAll('[data-session-index]').forEach(button => {
      button.onclick = () => exportJSON(sessions[Number(button.dataset.sessionIndex)])
    })
    document.querySelectorAll('[data-legacy-index]').forEach(button => {
      button.onclick = () => exportJSON(legacy[Number(button.dataset.legacyIndex)])
    })

    document.querySelector('#start-form').addEventListener('submit', e => {
      e.preventDefault()
      const query = new URLSearchParams(location.search)
      const id = makeId()
      const seed = query.get('seed') || id
      const participant = document.querySelector('#participant').value.trim() || query.get('PROLIFIC_PID') || ''
      run({
        schema_version: '4.0.0',
        experiment_version: config.version,
        session_id: id,
        participant_id: participant,
        seed,
        config,
        schedule: C.makeSchedule(config, seed),
        trials: [],
        checkpoints: {},
        complete: false,
        started_at: new Date().toISOString(),
        environment: { user_agent: navigator.userAgent, viewport: { width: innerWidth, height: innerHeight } }
      }).catch(showError)
    })

    window.scrollTo(0, 0)
  }

  const showError = error => {
    console.error(error)
    const notice = document.createElement('div')
    notice.className = 'error error-notice'
    notice.textContent = storageOK
      ? `Something went wrong (${error.message}). Reload the page and click "Resume saved session".`
      : `Something went wrong (${error.message}). Download your data below before closing this tab.`
    document.body.prepend(notice)
    if (!session) return

    const button = document.createElement('button')
    button.className = 'jspsych-btn'
    button.textContent = 'Download partial session'
    button.onclick = () => exportJSON()
    notice.append(document.createElement('br'), button)
  }

  welcome()
})()
