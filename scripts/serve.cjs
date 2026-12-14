const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')

const root = path.resolve(__dirname, '..')
const port = Number(process.env.PORT || 8080)
const types = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.txt': 'text/plain',
  '.svg': 'image/svg+xml'
}
// only the task itself is served
const allowed = ['index.html', 'config.js', 'styles.css', 'src', 'vendor']

http.createServer((req, res) => {
  let relative
  try {
    relative = decodeURIComponent(new URL(req.url, 'http://localhost').pathname)
  } catch {
    res.writeHead(400).end()
    return
  }

  const target = path.resolve(root, '.' + (relative === '/' ? '/index.html' : relative))
  const parts = path.relative(root, target).split(path.sep)
  if (relative.includes('\0') || !allowed.includes(parts[0]) || parts.some(p => p.startsWith('.'))) {
    res.writeHead(403).end('Forbidden')
    return
  }

  fs.readFile(target, (error, content) => {
    if (error) {
      res.writeHead(404).end('Not found')
      return
    }
    const type = types[path.extname(target)] || 'application/octet-stream'
    res.writeHead(200, { 'Content-Type': `${type}; charset=utf-8`, 'Cache-Control': 'no-store' })
    res.end(content)
  })
}).listen(port, '127.0.0.1', () => console.log(`Tape-learning pilot: http://127.0.0.1:${port}`))
