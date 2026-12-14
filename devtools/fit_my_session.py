"""fits your own task session on the cluster

usage: python devtools/fit_my_session.py [SESSION.json] [OUT_DIR]
ssh login comes from devtools/cluster_host.txt or COGS_CLUSTER
"""
import datetime, glob, os, pathlib, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOADS = os.path.join(os.path.expanduser('~'), 'Downloads')
NODE, CORES = 'node8', 24


def host():
    if os.environ.get('COGS_CLUSTER'):
        return os.environ['COGS_CLUSTER']
    path = os.path.join(ROOT, 'devtools', 'cluster_host.txt')
    if not os.path.exists(path):
        sys.exit(f'Put your ssh login (user@host) in {path} or set COGS_CLUSTER.')
    return pathlib.Path(path).read_text().strip()


def run(step, cmd):
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        sys.exit(f'{step} failed (exit {e.returncode})')


# ssh aliases don't say the user
def remote_user(h):
    try:
        return subprocess.check_output(['ssh', h, 'whoami'], text=True).strip()
    except subprocess.CalledProcessError as e:
        sys.exit(f'ssh login failed (exit {e.returncode})')


def main():
    if len(sys.argv) > 1:
        session = sys.argv[1]
    else:
        found = glob.glob(os.path.join(DOWNLOADS, 'tape-learning-*.json'))
        if not found:
            sys.exit('No tape-learning-*.json in Downloads. Finish the task and click Download JSON first.')
        session = max(found, key=os.path.getmtime)
    h = host()
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DOWNLOADS, 'cogs399 session fits', stamp)
    print(f'Session file: {session}')
    with tempfile.TemporaryDirectory() as tmp:
        npz = os.path.join(tmp, 'session.npz')
        run('import', [sys.executable, os.path.join(ROOT, 'bayes', 'import_jspsych.py'), session, npz])
        print(f'Uploading and fitting on {NODE} (about 3-5 minutes once cores are free; it waits in the queue if the node is full)...')
        user = h.split('@')[0] if '@' in h else remote_user(h)
        remote = f'/work/{user}/cogs/sessions/{stamp}'
        run('upload', ['ssh', h, f'mkdir -p {remote}'])
        run('upload', ['scp', '-q', npz, f'{h}:{remote}/session.npz'])
    run('fit', ['ssh', h, f'cd ~/cogs && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 srun -p emc -w {NODE} -N 1 -c {CORES} -J fit-session '
                          f'~/cogs-venv/bin/python bayes/gp/fit_session.py {remote}/session.npz {remote}/out {CORES}'])
    os.makedirs(out, exist_ok=True)
    run('download', ['scp', '-q', f'{h}:{remote}/out/*', out])
    print(f'Results in {out}')
    if len(sys.argv) <= 2 and hasattr(os, 'startfile'):
        os.startfile(out)


if __name__ == '__main__':
    main()
