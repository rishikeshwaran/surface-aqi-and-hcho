import { spawn } from 'node:child_process';

const isWin = process.platform === 'win32';

const procs = [
  spawn(process.execPath, ['server/index.mjs'], { stdio: 'inherit' }),
  isWin
    ? spawn('cmd.exe', ['/c', 'npm', 'run', 'dev:vite'], { stdio: 'inherit' })
    : spawn('npm', ['run', 'dev:vite'], { stdio: 'inherit' }),
];

function shutdown() {
  for (const p of procs) {
    try { p.kill(); } catch {}
  }
  process.exit(0);
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
