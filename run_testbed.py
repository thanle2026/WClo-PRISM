"""Orchestrates one testbed run: backends + HAProxy replica(s) + control agent
+ load generator.  Usage: run_testbed.py <json-config>"""
import json, os, socket, subprocess, sys, time, signal, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import urllib.request
from lbsim.controllers import Static, PID, AGD, PRISM, DRLW
from lbsim.ppo import load_policy

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.loads(open(sys.argv[1]).read())
base = cfg['port_base']; N = len(cfg['speeds']); R = cfg['replicas']; dt = cfg.get('dt', 5.0)
algo = cfg['algo']; out = cfg['out']; os.makedirs(out, exist_ok=True)
models = os.path.join(HERE, '..', 'models')

def make_ctrl():
    if algo == 'RR': return Static('rr', 'RR')
    if algo == 'LC': return Static('lc', 'LC')
    if algo == 'P2C': return Static('p2c', 'P2C')
    if algo == 'PID': return PID()
    if algo == 'AGD': return AGD()
    if algo == 'PRISM': return PRISM(policy=load_policy('prism', models), kp0=0.3, ki_ratio=0.1)
    if algo == 'PRISM-fixed': return PRISM(kp0=0.3, ki_ratio=0.1)
    if algo == 'DRL-W': return DRLW(policy=load_policy('drlw', models))
    raise ValueError(algo)
ctrl = make_ctrl()
balance = {'rr': 'roundrobin', 'wrr': 'roundrobin', 'lc': 'leastconn', 'wlc': 'leastconn', 'p2c': 'random(2)'}[ctrl.routing]

class SC:  # minimal scenario stub for controller.reset
    pass
sc = SC(); sc.N = N; sc.slo = cfg['slo']; sc.workers = np.full(N, cfg['workers']); sc.speeds = np.array(cfg['speeds'])
w0 = ctrl.reset(sc)

procs = []
bports = [base + 10 + i for i in range(N)]
for i, p in enumerate(bports):
    procs.append(subprocess.Popen([sys.executable, '-I', os.path.join(HERE, 'backend.py'), str(p), str(cfg['workers']),
                                   str(cfg['speeds'][i]), str(cfg['svc_mean']), str(cfg['svc_cv'])]))
socks = []
for r in range(R):
    sock = f'/tmp/hap_{base}_{r}.sock'; socks.append(sock)
    servers = '\n'.join(f'    server s{i+1} 127.0.0.1:{p} weight {int(round(w0[i]))}' for i, p in enumerate(bports))
    conf = f"""global
    maxconn 4000
    stats socket {sock} mode 600 level admin
defaults
    mode http
    timeout connect 5s
    timeout client 30s
    timeout server 30s
    timeout queue 2s
frontend fe
    bind 127.0.0.1:{base + r}
    default_backend be
backend be
    balance {balance}
{servers}
"""
    cf = f'/tmp/hap_{base}_{r}.cfg'; open(cf, 'w').write(conf)
    procs.append(subprocess.Popen(['haproxy', '-f', cf, '-db'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
time.sleep(1.5)

def hap(sock, cmd):
    s = socket.socket(socket.AF_UNIX); s.connect(sock); s.sendall((cmd + '\n').encode())
    data = b''
    while True:
        d = s.recv(65536)
        if not d: break
        data += d
    s.close(); return data.decode()

def get(port, path):
    return urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=3).read()

for p in bports: get(p, '/stats')       # reset counters
lg = subprocess.Popen([sys.executable, '-I', os.path.join(HERE, 'loadgen.py'), json.dumps(dict(
    rate=cfg['rate'], ports=[base + r for r in range(R)], duration=cfg['duration'], out=f'{out}/requests.csv', seed=cfg['seed']))])
T0 = time.monotonic(); log = []; k = 0; events = cfg.get('speed_events', []); applied = set()
weights = np.array(w0, float)
while time.monotonic() - T0 < cfg['duration']:
    k += 1
    tgt = T0 + k * dt
    while time.monotonic() < tgt:
        t = time.monotonic() - T0
        for j, (t0, t1, b, f) in enumerate(events):
            if t >= t0 and (j, 0) not in applied:
                get(bports[b], f'/speed?s={cfg["speeds"][b]*f}'); applied.add((j, 0))
            if t >= t1 and (j, 1) not in applied:
                get(bports[b], f'/speed?s={cfg["speeds"][b]}'); applied.add((j, 1))
        time.sleep(min(0.2, max(0, tgt - time.monotonic())))
    st = [json.loads(get(p, '/stats')) for p in bports]
    lat = [np.array(s['lat']) for s in st]
    alll = np.concatenate(lat) if any(len(l) for l in lat) else np.zeros(0)
    ok = alll[alll >= 0]
    obs = dict(t=k * dt, k=k, util=np.array([min(s['util'], 100.0) for s in st]),
               arrivals=np.array([s['arr'] for s in st], float), rate=sum(s['arr'] for s in st) / dt,
               inflight=np.array([s['active'] for s in st]), rejected=np.array([s['rej'] for s in st], float),
               lat_mean_b=np.array([l[l >= 0].mean() if (l >= 0).any() else 0.0 for l in lat]),
               p95=float(np.percentile(ok, 95)) if len(ok) else 0.0,
               viol=float(np.mean((alll < 0) | (alll > cfg['slo']))) if len(alll) else 0.0,
               weights=weights.copy(), n=len(alll))
    t0 = time.perf_counter(); w = ctrl.act(obs); tc = time.perf_counter() - t0
    if w is not None:
        weights = np.clip(np.round(w), 1, 256)
        for sock in socks:
            for i in range(N): hap(sock, f'set weight be/s{i+1} {int(weights[i])}')
    log.append({kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in obs.items()} | dict(ctrl_ms=tc * 1e3))
lg.wait()
json.dump(dict(cfg=cfg, log=log), open(f'{out}/windows.json', 'w'))
for p in procs: p.send_signal(signal.SIGTERM)
for p in procs:
    try: p.wait(5)
    except Exception: p.kill()
print('done', out)
