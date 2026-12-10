"""Emulated backend service.  c worker slots (asyncio.Semaphore); each request
occupies a slot for a log-normal service time scaled by 1/speed (speed may be
changed at run time to emulate noisy-neighbour interference).  Busy
worker-time, arrivals and sojourn times are exported on GET /stats, which the
control agent polls (the analogue of `docker stats`)."""
import asyncio, json, math, random, sys, time

port, workers, speed = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
svc_mean, svc_cv, qtimeout = float(sys.argv[4]), float(sys.argv[5]), 2.0
sig = math.sqrt(math.log(1 + svc_cv ** 2)); mu = math.log(svc_mean) - sig ** 2 / 2
sem = asyncio.Semaphore(workers)
st = dict(busy=0.0, arr=0, lat=[], rej=0, t0=time.monotonic(), active=0, act_since=time.monotonic())
S = dict(speed=speed)

def acc_busy():
    now = time.monotonic(); st['busy'] += st['active'] * (now - st['act_since']); st['act_since'] = now

async def handle(reader, writer):
    try:
        while True:
            line = await reader.readline()
            if not line: break
            path = line.split()[1].decode() if len(line.split()) > 1 else '/'
            while True:
                h = await reader.readline()
                if h in (b'\r\n', b'\n', b''): break
            if path.startswith('/stats'):
                acc_busy(); now = time.monotonic()
                body = json.dumps(dict(util=100 * st['busy'] / (workers * max(now - st['t0'], 1e-6)), arr=st['arr'],
                                       lat=st['lat'], rej=st['rej'], dt=now - st['t0'], active=st['active'])).encode()
                st.update(busy=0.0, arr=0, lat=[], rej=0, t0=now); code = b'200 OK'
            elif path.startswith('/speed'):
                S['speed'] = float(path.split('=')[1]); body = b'ok'; code = b'200 OK'
            else:
                a = time.monotonic(); st['arr'] += 1
                try:
                    await asyncio.wait_for(sem.acquire(), qtimeout)
                except asyncio.TimeoutError:
                    st['rej'] += 1; st['lat'].append(-1.0)
                    body = b'timeout'; code = b'503 Service Unavailable'
                else:
                    acc_busy(); st['active'] += 1
                    try:
                        await asyncio.sleep(math.exp(mu + sig * random.gauss(0, 1)) / S['speed'])
                    finally:
                        acc_busy(); st['active'] -= 1; sem.release()
                    st['lat'].append(time.monotonic() - a); body = b'ok'; code = b'200 OK'
            writer.write(b'HTTP/1.1 ' + code + b'\r\nContent-Length: ' + str(len(body)).encode() +
                         b'\r\nContent-Type: text/plain\r\n\r\n' + body)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError):
        pass
    finally:
        writer.close()

async def main():
    srv = await asyncio.start_server(handle, '127.0.0.1', port, backlog=4096)
    async with srv: await srv.serve_forever()
asyncio.run(main())
