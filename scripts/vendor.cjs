const fs = require('node:fs')
const path = require('node:path')

const root = path.resolve(__dirname, '..')
const pkg = path.join(root, 'node_modules', 'jspsych')
const { version } = require(path.join(pkg, 'package.json'))
const build = `jspsych-${version}.min.js`

// index.html names the build by version
if (!fs.readFileSync(path.join(root, 'index.html'), 'utf8').includes(`vendor/${build}`)) {
  throw new Error(`index.html does not load vendor/${build}`)
}

// npm ships no license file, ours is tracked
const files = [
  ['dist/index.browser.min.js', build],
  ['css/jspsych.css', 'jspsych.css']
]

fs.mkdirSync(path.join(root, 'vendor'), { recursive: true })

for (const [from, to] of files) {
  const source = path.join(pkg, from)
  if (!fs.existsSync(source)) throw new Error(`Missing jsPsych file: ${from}`)
  fs.copyFileSync(source, path.join(root, 'vendor', to))
}

console.log(`Vendored jsPsych ${version}`)
