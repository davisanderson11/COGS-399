# Tape learning

A one-dimensional tape learning task in jsPsych 8.3.0, plus the Bayesian analysis that infers
each participant's learner prior from their clicks and slider answers. Follow-up to the
COGS-399 thesis, aimed at CogSci 2027.

| Path | What |
|---|---|
| `index.html`, `config.js`, `src/`, `styles.css` | the task |
| `vendor/` | bundled jsPsych, so the task runs offline |
| `tests/` | task tests |
| `bayes/` | learner model and fitting, see `bayes/README.md` |
| `devtools/` | fit your own session on the cluster |

## Run the task

```sh
npm install
npm start
```

Open http://127.0.0.1:8080. `?seed=abc` makes the tapes reproducible, `?admin=1` shows
researcher tools (saved sessions, old-version downloads, start another session). A
participant code can be typed on the welcome screen, or passed as `PROLIFIC_PID`. There is no
server upload, consent page or completion redirect yet.

On Windows, `try_task.bat` starts the server and opens the task with researcher tools on.

## What participants do

One practice trial, then 10 regular trials. Each trial is a row of 20 cells with hidden
values 0 to 10.

1. Open exactly 8 cells. There is no stop button and no time limit.
2. After the eighth, Continue leads to three pairs of closed cells marked A and B (which one
   is A is random). For each pair: "How likely is it that A is higher than B?" on a 0 to 100%
   slider that starts at 50. Leaving it at 50 is allowed and recorded (`adjustments` = 0).
3. Regular trials give no feedback. The practice tape is all 5s and shows the values after.

Regular tapes are independent uniform integers per cell, seeded per session and trial, so
there is nothing to learn and responses reflect what people expect. The instructions don't
mention patterns or rules. Version 0.7.1 is the first with this wording.

Settings are in `config.js`: `tapeLength` (8 to 60, default 20) and `revealFraction`
(default 0.4, 8 reveals on 20 cells). Ten regular trials and three pairs are fixed. The
analysis only accepts 20 cells and 8 reveals, so change these for testing only.

Keyboard users can open cells with Enter or Space, and focus then moves to the next closed
cell on the right. Reveal events record `input_mode`, and the importer counts keyboard
reveals per tape.

## Data

At the end participants download:

- **JSON**: the whole session (settings, tapes, responses, events). This is the full record.
- **Trial CSV**: one row per trial, nested fields as JSON strings
- **Event CSV**: one row per event

Sessions also autosave to `localStorage` after every reveal, phase change and slider move,
so a reload can resume (an unfinished comparison restarts at 50). Only the latest unfinished
session is offered for resume; with `?admin=1` every session saved in the browser can be
downloaded. If saving fails mid-session, a banner tells the participant not to reload. Local
storage is not a backup; the downloads are.

Positions are zero-based in the data, `displayed_position` is one-based. Version 0.7.1 uses
export schema 4.0.0 and its own storage namespace.

| Field | Meaning |
| --- | --- |
| `condition`, `rule` | `random` and `null` on regular trials |
| `true_values` | the tape shown |
| `examples_seen` | cells opened, always 8 |
| `reveal_order`, `revealed_values` | opened cells in order and their values |
| `comparisons` | per pair: `positions`, `likelihood_a_higher` (0 to 100), `slider_start`, `adjustments`, `actual_values`, `a_higher`, `tie`, `rt_ms` |
| `events` | reveals, end of reveals, slider moves, answers, tab visibility, resumes |
| `learning_rt_ms`, `comparison_rt_ms` | time per stage, including time in a hidden tab but not time while the page was closed or reloading (see the `page_hide` and `resume` events) |
| `trial_index` | position in the schedule, 0 is practice |

## Tests

```sh
npm test
python bayes/test_import.py
```

The browser test plays a full session with Playwright against a running server. Playwright
is not a dependency, so install it first:

```sh
npm install --no-save playwright
npx playwright install chromium
npm run test:browser
```

Set `TEST_URL` if the server is not on http://127.0.0.1:8080, `PLAYWRIGHT_MODULE` to use a
shared Playwright install and `TEST_BROWSER_CHANNEL=msedge` for Edge.

## Fitting your own session

`fit_my_session.bat` takes the newest `tape-learning-*.json` in Downloads, converts it and
fits it on the cluster, then puts a report and figures in `Downloads/cogs399 session fits/`.
It needs your ssh login (user@host) in `devtools/cluster_host.txt` (not committed) or in
`COGS_CLUSTER`.

## References

de Leeuw, J. R., Gilbert, R. A., & Luchterhandt, B. (2023). jsPsych: Enabling an open-source
collaborative ecosystem of behavioral experiments. Journal of Open Source Software, 8(85),
5351.

jsPsych is MIT licensed, see `vendor/jspsych-LICENSE.txt`.
