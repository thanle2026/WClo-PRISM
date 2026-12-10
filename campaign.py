"""Runs the full testbed campaign (2 scenarios x algorithms x repetitions),
two runs in parallel on disjoint ports."""
import json, os, subprocess, sys, itertools, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
ALGOS = ['RR', 'LC', 'P2C', 'PID', 'AGD', 'DRL-W', 'PRISM']
DUR = 480; CAP = 195.0
def mmpp(seed):
    rng = np.random.default_rng(seed); t, s, out = 0.0, 0, []
    while t < DUR:
        d = rng.exponential(60 if s == 0 else 20); out.append((round(t, 2), round(t + d, 2), s)); t += d; s ^= 1
    return out
def scen(name, seed):
    if name == 'TB1-flash':
        return dict(replicas=1, svc_cv=1.0, rate=f"lambda t: {CAP}*(0.6+0.4*__import__('math').sin(__import__('math').pi*(t-160)/48)) if 160<=t<208 else {CAP}*0.6",
                    speed_events=[[240, 345, 0, 0.4]])
    if name == 'TB2-bursty-2LB':
        sch = mmpp(seed)
        return dict(replicas=2, svc_cv=1.5, rate=f"lambda t, S={sch}: {CAP}*next((0.95 if s else 0.5) for a,b,s in S if a<=t<b) if t<{sch[-1][1]} else {CAP}*0.5",
                    speed_events=[])
jobs = []
for rep, sname, algo in itertools.product(range(2), ['TB1-flash', 'TB2-bursty-2LB'], ALGOS):
    out = f'{OUT}/{sname}/{algo}/rep{rep}'
    if os.path.exists(f'{out}/windows.json'): continue
    c = dict(speeds=[1.0, 0.6, 0.35], workers=4, svc_mean=0.04, slo=0.5, algo=algo, out=out, duration=DUR, seed=1000 + rep) | scen(sname, 1000 + rep)
    jobs.append(c)
def run(args):
    j, c = args
    c['port_base'] = 20000 + 100 * (j % 2)
    p = f'/tmp/tbcfg_{j}.json'; json.dump(c, open(p, 'w'))
    subprocess.run([sys.executable, os.path.join(HERE, 'run_testbed.py'), p], check=False)
slots = {}
# two lanes with disjoint ports: lane = job index parity
lanes = [[(j, c) for j, c in enumerate(jobs) if j % 2 == l] for l in range(2)]
with ThreadPoolExecutor(2) as ex:
    list(ex.map(lambda lane: [run(x) for x in lane], lanes))
print('campaign done')
