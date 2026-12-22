"""Manage this project's native worker and Docker gateway together (macOS)."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '.run'
PIDFILE = STATE / 'worker.json'
LOG = STATE / 'worker.log'


def capture(*args):
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True)


def identity(pid):
    result = capture('ps', '-p', str(pid), '-o', 'command=')
    try:
        args = shlex.split(result.stdout.strip())
    except ValueError:
        return None
    if not args or 'uvicorn' not in args or 'custom_asr.app:app' not in args:
        return None
    if '--port' not in args or args[args.index('--port') + 1:args.index('--port') + 2] != ['8768']:
        return None
    cwd = capture('lsof', '-a', '-p', str(pid), '-d', 'cwd', '-Fn').stdout.splitlines()
    if 'n' + str(ROOT) not in cwd:
        return None
    started = capture('ps', '-p', str(pid), '-o', 'lstart=').stdout.strip()
    return {'pid': pid, 'started': started} if started else None


def find_worker():
    if PIDFILE.exists():
        try:
            saved = json.loads(PIDFILE.read_text())
            if identity(saved['pid']) == saved:
                return saved
        except (ValueError, KeyError, TypeError):
            pass
        PIDFILE.unlink(missing_ok=True)
    # Adopt a worker previously launched manually, but only for this project.
    listeners = capture('lsof', '-nP', '-iTCP:8768', '-sTCP:LISTEN', '-t').stdout.split()
    for value in set(listeners):
        item = identity(int(value))
        if item:
            PIDFILE.write_text(json.dumps(item))
            return item
    if listeners:
        raise RuntimeError('Port 8768 belongs to another process; it will not be stopped.')
    return None


def worker_status():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:8768/health', timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return {}


def stop_worker(item):
    if item and identity(item['pid']) == item:
        os.kill(item['pid'], signal.SIGTERM)
        for _ in range(120):
            if identity(item['pid']) != item:
                break
            time.sleep(.25)
        else:
            raise RuntimeError('Worker is still shutting down; run stop again. No forced kill was sent.')
        print('Native worker stopped.', flush=True)
    PIDFILE.unlink(missing_ok=True)


def start():
    model = os.getenv('ASR_MODEL', 'cohere-greek')
    if model not in ('sophea-canary', 'parakeet-ultra', 'nemotron-unified', 'cohere', 'cohere-greek'):
        raise RuntimeError('Choose cohere-greek, cohere, sophea-canary, parakeet-ultra or nemotron-unified.')
    if os.getenv('ASR_HOST', '127.0.0.1') != '127.0.0.1' or os.getenv('ASR_PORT', '8768') != '8768':
        raise RuntimeError('The Docker start script expects the worker at 127.0.0.1:8768.')
    if os.getenv('ASR_TOKEN') or os.getenv('ASR_TOKEN_FILE'):
        raise RuntimeError('The Docker start script uses the local .secrets/asr-token file.')
    if capture('docker', 'info', '--format', '{{.ServerVersion}}').returncode:
        raise RuntimeError('Start Docker Desktop first, then run this script again.')
    if not (ROOT / '.venv/bin/python').exists():
        raise RuntimeError('Missing virtual environment. Run uv sync --locked first.')
    subprocess.run([sys.executable, 'scripts/create-token.py'], cwd=ROOT, check=True)
    item = find_worker()
    created = not item
    if created:
        with LOG.open('ab') as output:
            process = subprocess.Popen([str(ROOT/'scripts/start-worker.sh')], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True)
        for _ in range(40):
            item = identity(process.pid)
            if item: break
            if process.poll() is not None: break
            time.sleep(.1)
        if not item:
            if process.poll() is None:
                process.terminate()
            raise RuntimeError(f'Worker failed to start. Check {LOG}')
        PIDFILE.write_text(json.dumps(item))
        print(f'Worker started (PID {item["pid"]}); waiting for {model}…', flush=True)
    else:
        print(f'Using existing worker (PID {item["pid"]}).', flush=True)
    try:
        deadline = time.monotonic() + 600
        while True:
            status = worker_status()
            if status.get('ready'):
                if status.get('available_models') != [model]:
                    raise RuntimeError('A different model is running. Run ./stop-asr.sh before switching models.')
                break
            if identity(item['pid']) != item:
                raise RuntimeError(f'Worker exited. Check {LOG}')
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Model readiness timed out. Check {LOG}')
            time.sleep(1)
        env = {**os.environ, 'ASR_DOCKER_UID': str(os.getuid()), 'ASR_DOCKER_GID': str(os.getgid())}
        subprocess.run(['docker', 'compose', 'up', '-d', '--build', '--wait', '--wait-timeout', '90'],
                       cwd=ROOT, env=env, check=True)
    except Exception:
        if created: stop_worker(item)
        raise
    binding = subprocess.check_output(["docker", "compose", "port", "asr-api", "8080"], cwd=ROOT, text=True).strip().splitlines()[0]
    print(f"ASR ready: http://{binding}/", flush=True)
    print(f'Worker log: {LOG}', flush=True)


def stop():
    failure = None
    try:
        subprocess.run(['docker', 'compose', 'stop'], cwd=ROOT, check=True)
    except (OSError, subprocess.CalledProcessError):
        failure = 'Could not stop Docker gateway. Check Docker Desktop; the worker will still be stopped.'
    item = find_worker()
    if item: stop_worker(item)
    else: print('Native worker is already stopped.', flush=True)
    if failure: raise RuntimeError(failure)
    print('ASR worker and Docker API stopped. Models and token kept.', flush=True)


if __name__ == '__main__':
    STATE.mkdir(mode=0o700, exist_ok=True)
    try:
        with (STATE/'service.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if sys.argv[1:] == ['start']: start()
            elif sys.argv[1:] == ['stop']: stop()
            else: raise RuntimeError('Usage: service.py start|stop')
    except BlockingIOError:
        sys.exit('Another ASR start/stop operation is running.')
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
