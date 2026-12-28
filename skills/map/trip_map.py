#!/usr/bin/env python3
"""Trip maps of openpilot overrides and disengagements, from local rlogs and camera files.

  trip_map.py list                         every local route: when, from where to where, how much of it was engaged
  trip_map.py build --out DIR --leg "Northbound: Portland to Seattle=012,014" --leg "Southbound: ...=01a,01b"

build writes DIR/trip_overrides.html (interactive), DIR/<leg>_map.jpg (one per leg) and DIR/summary.json, and prints the
numbers. Per-segment extracts, map tiles and OpenStreetMap answers are cached in ~/.cache/trip-map.

What counts:
  highway       on the main lanes of an OSM motorway/trunk, heading along it; ramps, streets and stops are grey and left
                out of every number (--all-roads counts everything)
  steering      a hand on the wheel (driver torque over 0.15 Nm on a half-second average) while engaged, except while
                choosing a lane: any
                signal or signalled lane change, an unsignalled press that ends in another lane, or the run-up to an exit
  throttle      any accelerator pedal while engaged
  disengaging   each one is triaged (see triage): a takeover, or only to change or choose a lane or take an exit
  Nm-seconds    integral of |torque|: the EPS's delivered LKA torque against the driver's, the driver's with the sensor's
                bias removed and only while a hand is on the wheel. Neither side's counts while a lane is being chosen or changed,
                engaged or not,
                and driving by hand to do it is in no time total
Torque in Nm and the pedal byte are the GM Volt's (PSCMStatus, 0x1C4): check both before trusting another car.
"""
import argparse, base64, glob, io, json, math, os, re, shutil, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import Pool
from zoneinfo import ZoneInfo
import numpy as np

OPENPILOT = os.environ.get('OPENPILOT_ROOT', os.path.expanduser('~/openpilot'))
sys.path.insert(0, OPENPILOT)
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.expanduser('~/.cache/trip-map')
DATA = os.path.expanduser('~/op-data/data'); MI = 1609.344
STRIP = ((-3, 0), (0, 0), (0, 1), (2, 0), (5, 0), (9, 0))  # (seconds, camera) shown for each disengagement
HAND = 0.15           # Nm, driver torque averaged over half a second: a hand on the wheel. openpilot's own Volt limit is 1.0.
                      # Measured on five highway routes: 0.1 trips on 0.1 s noise blips, from 0.15 up what is left lasts ~0.7 s
GAP = 5.0             # s, presses closer than this are one event
POSTER = (2518, 1838)  # px of the still map
UA = {'User-Agent': 'python-requests map plot'}  # generic on purpose: nothing about the user or the drive
CAMS = ('fcamera', 'ecamera', 'dcamera')  # forward, wide, driver
ENC = dict(narrowRoadEncodeIdx=0, roadEncodeIdx=0, wideRoadEncodeIdx=1, cabinEncodeIdx=2, driverEncodeIdx=2)
CS = ('v', 'tq_d', 'tq_eps', 'pressed', 'gas', 'brake', 'regen', 'lbl', 'rbl', 'a', 'vset')


def runs(m):
  e = np.flatnonzero(np.diff(np.r_[0, np.asarray(m).astype(int), 0])); return list(zip(e[::2], e[1::2]))


def zoh(T, t, y): return y[np.clip(np.searchsorted(t, T, 'right') - 1, 0, len(t) - 1)]


# ---- logs ------------------------------------------------------------------------------------------------------------

def segments(rlogs, route): return sorted(int(os.path.basename(d).rsplit('--', 1)[1]) for d in glob.glob(f'{rlogs}/{route}--*') if glob.glob(d + '/rlog*'))


def all_routes(rlogs): return sorted({d.rsplit('--', 1)[0] for d in os.listdir(rlogs) if re.search(r'--\d+$', d)})


def find_route(rlogs, name):
  r = [x for x in all_routes(rlogs) if x == name or x.split('--')[0].lstrip('0').lower() == name.lstrip('0').lower()]
  if len(r) != 1: sys.exit(f'route {name!r}: {len(r)} matches in {rlogs}')
  return r[0]


def extract(a):
  """one segment -> npz of 100 Hz car state and control, 20 Hz lane lines, GPS, camera frame times, events"""
  rlogs, route, seg = a; out = f'{CACHE}/seg/{route}--{seg}.v3.npz'; src = sorted(glob.glob(f'{rlogs}/{route}--{seg}/rlog*'))[0]
  if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(src): return
  from openpilot.tools.lib.logreader import LogReader
  cs, sd, ped, gps, enc, mdl, ev, btn, lead, alert, car = [], [], [], [], [], [], [], [], [], [], ''
  for m in LogReader(src):
    w = m.which(); t = m.logMonoTime * 1e-9
    if w == 'carState':
      c = m.carState; cs.append((t, c.vEgo, c.steeringTorque, c.steeringTorqueEps, c.steeringPressed, c.gasPressed, c.brakePressed, c.regenBraking, c.leftBlinker, c.rightBlinker, c.aEgo, c.vCruise))
      btn += [(t, str(b.type)) for b in c.buttonEvents]
    elif w == 'selfdriveState':
      s = m.selfdriveState; sd.append((t, s.enabled)); x = ' '.join(filter(None, (s.alertText1, s.alertText2)))
      if not alert or alert[-1][1] != x: alert.append((t, x))
    elif w == 'radarState': l = m.radarState.leadOne; lead.append((t, l.present, l.dRel, l.vRel))
    elif w == 'can': ped += [(t, f.dat[5]) for f in m.can if f.src == 0 and f.address == 0x1C4 and len(f.dat) > 5]
    elif w in ('gpsLocationExternal', 'gpsLocation'):
      g = getattr(m, w)
      if g.hasFix: gps.append((t, g.latitude, g.longitude, g.speed, g.bearingDeg, g.unixTimestampMillis * 1e-3))
    elif w in ENC: e = getattr(m, w); enc.append((e.timestampSof * 1e-9, e.segmentNum, e.segmentId, ENC[w]))
    elif w == 'modelV2': v = m.modelV2; mdl.append((t, v.laneLines[1].y[0], v.laneLines[2].y[0], v.meta.laneChangeState.raw) if len(v.laneLines) == 4 else (t, 0, 0, 0))
    elif w == 'onroadEvents': ev.append((t, [str(e.name) for e in m.onroadEvents if e.userDisable or e.immediateDisable or e.softDisable]))
    elif w == 'carParams': car = m.carParams.carFingerprint
  A = lambda x, n: np.array(x, float).reshape(-1, n)
  np.savez_compressed(out + '.tmp.npz', cs=A(cs, 12), sd=A(sd, 2), ped=A(ped, 2), gps=A(gps, 6), enc=A(enc, 4), mdl=A(mdl, 4), lead=A(lead, 4), alert=json.dumps(alert), ev=json.dumps(ev), btn=json.dumps(btn), car=car); os.replace(out + '.tmp.npz', out)


def controls(a):
  """one segment's carControl.latActive (openpilot is steering), brake pedal position (byte 1 of 0xBE on bus 0, the one openpilot reads) the lead
  car as openpilot tracks it (radar, or the camera without a radar return), and for feel.py the wheel's angle and buttons and the accelerometer; the acceleration
  openpilot plans (all the time, also under a throttle override) and the one it commands while it has the speed, in a file of its own next to extract()'s"""
  rlogs, route, seg = a; out = f'{CACHE}/ctl/{route}--{seg}.v4.npz'; src = sorted(glob.glob(f'{rlogs}/{route}--{seg}/rlog*'))[0]
  if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(src): return
  from openpilot.tools.lib.logreader import LogReader
  L, B, C, G, X, W, P, own = [], [], [], [], [], [], [], -1
  for m in LogReader(src):
    w = m.which()
    if w == 'carControl': L.append((m.logMonoTime * 1e-9, m.carControl.latActive, m.carControl.actuators.accel if m.carControl.longActive else 0.))
    elif w == 'longitudinalPlan': P.append((m.logMonoTime * 1e-9, m.longitudinalPlan.aTarget))
    elif w == 'carParams': own = int(m.carParams.openpilotLongitudinalControl)
    elif w == 'can': B += [(m.logMonoTime * 1e-9, f.dat[1]) for f in m.can if f.src == 0 and f.address == 0xBE and len(f.dat) > 1]
    elif w == 'carState': G.append((m.logMonoTime * 1e-9, m.carState.steeringAngleDeg))
    elif w == 'accelerometer' and len(m.accelerometer.acceleration.v) == 3: X.append((m.logMonoTime * 1e-9, m.accelerometer.timestamp * 1e-9, *m.accelerometer.acceleration.v))
    if w == 'can': W += [(m.logMonoTime * 1e-9, f.dat[2], f.dat[5]) for f in m.can if f.src == 0 and f.address == 0x1E1 and len(f.dat) > 6]
    elif w == 'radarState': l = m.radarState.leadOne; C.append((m.logMonoTime * 1e-9, l.present, l.dRel, l.vLeadK, l.aLeadK))
  A = lambda x, n=2: np.array(x, float).reshape(-1, n); np.savez_compressed(out + '.tmp.npz', lat=A(L, 3), plan=A(P), own=own, brake=A(B), lead=A(C, 5), ang=A(G), acc=A(X, 5), btn=A(W, 3)); os.replace(out + '.tmp.npz', out)


def load(route, segs):
  D, ev, btn, alert, car = defaultdict(list), [], [], [], ''
  for s in segs:
    z = np.load(f'{CACHE}/seg/{route}--{s}.v3.npz'); ev += json.loads(str(z['ev'])); btn += json.loads(str(z['btn'])); alert += json.loads(str(z['alert'])); car = str(z['car']) or car
    for k in ('cs', 'sd', 'ped', 'gps', 'enc', 'mdl', 'lead'): D[k].append(z[k])
  D = {k: np.concatenate(v) for k, v in D.items()}; D = {k: v[np.argsort(v[:, 0], kind='stable')] for k, v in D.items()}
  if len(D['gps']) < 20 or len(D['cs']) < 1000: return None
  c, g = D['cs'], D['gps']; t = c[:, 0]; o = dict(route=route, t=t, ev=ev, btn=btn, alert=alert, car=car, **{k: D[k] for k in ('gps', 'enc', 'mdl', 'lead')})
  for i, n in enumerate(CS): o[n] = c[:, i + 1]
  o['en'] = zoh(t, D['sd'][:, 0], D['sd'][:, 1]) > 0; o['pedal'] = zoh(t, D['ped'][:, 0], D['ped'][:, 1]) if len(D['ped']) else o['gas'] * 254
  Z = [np.load(f'{CACHE}/ctl/{route}--{s}.v4.npz') for s in segs]; o['leads'] = np.concatenate([z['lead'] for z in Z]); o['leads'] = o['leads'][np.argsort(o['leads'][:, 0], kind='stable')]; L = np.concatenate([z['lat'] for z in Z]); L = L[np.argsort(L[:, 0], kind='stable')]; o['steers'] = o['en'] & (zoh(t, L[:, 0], L[:, 1]) > 0) if len(L) else o['en'].copy()
  P = np.concatenate([z['plan'] for z in Z]); P = P[np.argsort(P[:, 0], kind='stable')]; o['plan'], o['cmd'] = (np.interp(t, P[:, 0], P[:, 1]), zoh(t, L[:, 0], L[:, 2])) if len(L) and len(P) and max(int(z['own']) for z in Z) == 1 else (None, None)  # only when openpilot has the speed, not the car's own cruise control
  for s, f in runs(o['en'] & ~o['steers']):  # the two messages are a few ms apart, so a blip where one changes first is nothing
    if t[f - 1] - t[s] < .2: o['steers'][s:f] = True
  dt = np.diff(t, append=t[-1]); o['dt'] = np.where((dt > 0) & (dt < 0.1), dt, 0)
  o['lat'], o['lon'] = np.interp(t, g[:, 0], g[:, 1]), np.interp(t, g[:, 0], g[:, 2]); o['wall'] = t + np.median(g[:, 5] - g[:, 0])
  k = np.diff(g[:, 0]) < 5; ve = np.interp(g[:, 0], t, o['v']); f = lambda y: np.sum((0.5 * (y[1:] + y[:-1]) * np.diff(g[:, 0]))[k])
  q = o['tq_d'][o['en'] & (o['v'] > 20)]; o['bias'] = float(np.median(q)) if len(q) > 1000 else 0.0; n = max(1, round(.5 / max(float(np.median(dt)), 1e-3)))
  o['tq'] = o['tq_d'] - o['bias']; o['hand'] = np.abs(np.convolve(o['tq'], np.ones(n) / n, 'same')) > HAND
  if 'VOLT' in car: import feel; q = lambda k: (lambda a: a[np.argsort(a[:, 0], kind='stable')])(np.concatenate([z[k] for z in Z])); o['feel'] = feel.prepare(o, q('ang'), q('acc'), q('btn'))
  o['scale'] = f(g[:, 3]) / max(f(ve), 1); o['mi'] = o['v'] * o['dt'] * o['scale'] / MI  # wheel speed scaled to GPS distance
  return o


# ---- map data: only ever asked for by coarse rectangle, never by the driven path ---------------------------------------

def overpass(name, query, box, need=True):
  """asks for the box widened to the next quarter degree; any earlier answer that covers the box is reused"""
  for f in glob.glob(f'{CACHE}/osm/{name}_*.json'):
    if len(p := os.path.basename(f)[len(name) + 1:-5].split('_')) != 4 or not all(re.fullmatch(r'-?[\d.]+', x) for x in p): continue
    S, W, N, E = map(float, p)
    if S <= box[0] and W <= box[1] and N >= box[2] and E >= box[3]: return json.load(open(f))
  import requests
  S, W, N, E = math.floor(box[0] * 4) / 4, math.floor(box[1] * 4) / 4, math.ceil(box[2] * 4) / 4, math.ceil(box[3] * 4) / 4; q = f'[out:json][timeout:25];{query.replace("BOX", f"({S},{W},{N},{E})")}out tags geom;'; err = []
  def ask(u): r = requests.post(u, data={'data': q}, headers=UA, timeout=(6, 28)); r.raise_for_status(); return r.json()['elements']
  for k in range(2):
    ex = ThreadPoolExecutor(3); F = [ex.submit(ask, u) for u in ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter', 'https://maps.mail.ru/osm/tools/overpass/api/interpreter')]; ex.shutdown(wait=False)
    for x in as_completed(F):
      try: d = x.result()
      except Exception as e: err.append(str(e)[:120]); continue
      if d: json.dump(d, open(f'{CACHE}/osm/{name}_{S}_{W}_{N}_{E}.json', 'w')); return d
    time.sleep(3)
  if need: sys.exit(f'OpenStreetMap did not answer for {name}: {err}. Try again in a few minutes.')
  print(f'WARNING: OpenStreetMap did not answer for {name}, so they are missing: {err[-1]}', flush=True); return []


def towns(box, kinds='city|town'):
  q = [e for e in overpass('places', 'node["place"~"^(city|town|village|hamlet|suburb|locality)$"]BOX;', box, need=False) if e['tags']['place'] in kinds.split('|') and box[0] - .3 < e['lat'] < box[2] + .3 and box[1] - .3 < e['lon'] < box[3] + .3]
  return [dict(n=e['tags'].get('name', '?'), k=e['tags']['place'], lat=e['lat'], lon=e['lon'], pop=int(re.sub(r'\D', '', e['tags'].get('population', '')) or 0)) for e in q]


def tiles(z, xs, ys):
  """USGS National Map (public domain) tiles, muted, stitched"""
  import requests; from PIL import Image, ImageEnhance
  s = requests.Session(); s.headers.update(UA); sea = (222, 229, 234)
  def get(p):
    x, y = p; f = f'{CACHE}/tiles/{z}_{x}_{y}.jpg'
    for _ in range(0 if os.path.exists(f) or os.path.exists(f + '.none') else 3):
      try:
        r = s.get(f'https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}', timeout=20)
        if r.status_code == 404: open(f + '.none', 'w').close(); break
        r.raise_for_status(); open(f, 'wb').write(r.content); break
      except Exception: time.sleep(0.5)
    return p, f if os.path.exists(f) else None
  with ThreadPoolExecutor(8) as p: got = list(p.map(get, [(x, y) for x in xs for y in ys]))
  im = Image.new('RGB', (len(xs) * 256, len(ys) * 256), sea)
  for (x, y), f in got:
    if f: im.paste(Image.open(f).convert('RGB'), ((x - xs[0]) * 256, (y - ys[0]) * 256))
  return Image.blend(ImageEnhance.Color(im).enhance(0.18), Image.new('RGB', im.size, (255, 255, 255)), 0.42), sum(f is None for _, f in got)


# ---- highway and lane choice -------------------------------------------------------------------------------------------

ROADS = 'way["highway"~"^(motorway|trunk|motorway_link|trunk_link)$"]BOX;'


class Roads:
  def __init__(self, box, gps=None):  # with gps, only the roads near the drive: a big area holds far more than one drive passes
    self.kx, self.ky = 111320 * math.cos(math.radians((box[0] + box[2]) / 2)), 110950; w = overpass('roads', ROADS, box)
    if gps is not None:
      c = lambda x: math.floor(x / .02); C = {(c(a) + i, c(b) + j) for a, b in set(map(tuple, np.round(gps[:, 1:3], 3))) for i in (-1, 0, 1) for j in (-1, 0, 1)}; keep = lambda e: any((i, j) in C for q in [[(c(g['lat']), c(g['lon'])) for g in e['geometry']]] for i in range(min(x for x, _ in q), max(x for x, _ in q) + 1) for j in range(min(y for _, y in q), max(y for _, y in q) + 1)); w = [e for e in w if keep(e)]
    ramp = lambda e: e['tags']['highway'].endswith('_link') and 'HOV' not in e['tags'].get('ref', '')  # carpool lanes from one freeway to the next are mapped as links
    self.main, self.link = [self.grid([e for e in w if ramp(e) == k]) for k in (False, True)]; self.ref = [{q.strip() for q in e['tags'].get('ref', '').split(';')} - {''} for e in w if not ramp(e)]

  def grid(self, ways):
    P = []
    for j, w in enumerate(ways):
      x = np.array([(g['lon'] * self.kx, g['lat'] * self.ky) for g in w['geometry']])
      for a, b in zip(x[:-1], x[1:]):
        n = max(int(np.hypot(*(b - a)) / 5), 1); s = (np.arange(n) + .5)[:, None] / n; P.append(np.c_[a + (b - a) * s, np.full(n, np.degrees(np.arctan2(b[0] - a[0], b[1] - a[1]))), np.full(n, j)])
    P = np.concatenate(P) if P else np.zeros((0, 4)); G = defaultdict(list)
    for i, c in enumerate(np.floor(P[:, :2] / 60).astype(int)): G[tuple(c)].append(i)
    return P, {k: np.array(v) for k, v in G.items()}

  def near(self, PG, x, h):
    P, G = PG; c = np.floor(x / 60).astype(int); I = [G[k] for k in ((c[0] + i, c[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if k in G]
    if not I: return 999.
    q = P[np.concatenate(I)]; q = q[np.abs((q[:, 2] - h + 180) % 360 - 180) < 25]
    return float(np.hypot(q[:, 0] - x[0], q[:, 1] - x[1]).min()) if len(q) else 999.

  def numbers(self, G):
    """the road numbers of the main lanes under these GPS points, such as {'US 101'}"""
    P, C = self.main; n = defaultdict(int)
    for g in G:
      x = np.array([g[2] * self.kx, g[1] * self.ky]); c = np.floor(x / 60).astype(int); I = [C[k] for k in ((c[0] + i, c[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if k in C]
      if I: q = P[np.concatenate(I)]; q = q[(np.abs((q[:, 2] - g[4] + 180) % 360 - 180) < 25) & (np.hypot(q[:, 0] - x[0], q[:, 1] - x[1]) < 15)]; [n.__setitem__(k, n[k] + 1) for k in set().union(*[self.ref[int(j)] for j in set(q[:, 3])])]
    return {k for k, v in n.items() if v > len(G) / 2}

  def joins(self, g, near, a, b):
    """from one freeway to another by the ramp between them: never off freeway and ramp from time a to b, and another road number after than before"""
    k = (g[:, 0] >= a) & (g[:, 0] <= b); A, B = [self.numbers(g[(g[:, 0] >= p) & (g[:, 0] <= q)]) for p, q in ((a - 12, a - 3), (b + 3, b + 12))]; return bool(k.any() and near[k].all() and A and B and not A & B)

  def mask(self, o):
    g, t = o['gps'], o['t']; on = np.zeros(len(g), bool); lk, near = on.copy(), on.copy(); h = g[0, 4]
    for i in range(len(g)):
      if g[i, 3] > 1.5: h = g[i, 4]  # hold the heading when nearly stopped
      x = np.array([g[i, 2] * self.kx, g[i, 1] * self.ky]); a, b = self.near(self.main, x, h), self.near(self.link, x, h); on[i] = a < 20 and not b < a - 3; lk[i] = b < 20; near[i] = min(a, b) < 20
    hw = zoh(t, g[:, 0], on.astype(float)) > 0; hw[t < g[0, 0]] = on[0]
    for s, f in runs(~hw):  # lane widenings, map-direction quirks: short, or never below 45 mph
      if s > 0 and f < len(t) and (t[f - 1] - t[s] < 8 or (t[f - 1] - t[s] < 25 and o['v'][s:f].min() > 20) or self.joins(g, near, t[s], t[f - 1])): hw[s:f] = True
    for s, f in runs(hw):
      if t[f - 1] - t[s] < 15: hw[s:f] = False
    self.ramp = np.zeros(len(t), bool); lk = zoh(t, g[:, 0], lk.astype(float)) > 0  # exit ramps: from the main lanes to where the ramp ends
    for _, f in runs(hw):
      e = f
      for a, b in runs(lk[f:]):
        if t[f + a] - t[max(e - 1, 0)] > 5: break
        e = f + b
      self.ramp[f:e] = True
    self.ramp &= ~hw
    return hw


def crossings(m):
  """[(time, +1 right / -1 left)] when the car's centre passes a lane line: both ego lines jump about a lane the same way.
  Found 62 of 62 signalled highway lane changes on one trip, none the wrong way."""
  t, l, r = m[:, 0], m[:, 1], m[:, 2]; k = 6; dl, dr, out = np.zeros(len(t)), np.zeros(len(t)), []
  dl[k:-k], dr[k:-k] = l[2 * k:] - l[:-2 * k], r[2 * k:] - r[:-2 * k]; s = np.where((dl > 1.7) & (dr > 1.7), 1, np.where((dl < -1.7) & (dr < -1.7), -1, 0))
  for a, b in runs(s != 0):
    i = a + int(np.argmax(np.abs(dl[a:b] + dr[a:b])))
    if not (out and t[i] - out[-1][0] < 1 and out[-1][1] == s[i]): out.append((float(t[i]), int(s[i])))
  return out


def moves(m):
  """line crossings that are lane changes: over the line and straight back is a swerve"""
  C = crossings(m) if len(m) > 20 else []; back = set()
  for i, (a, b) in enumerate(zip(C[:-1], C[1:])):
    if b[0] - a[0] < 8 and a[1] == -b[1]: back |= {i, i + 1}
  return [c for i, c in enumerate(C) if i not in back]


def signalled(o):
  t, m = o['t'], o['mdl']; lc = zoh(t, m[:, 0], m[:, 3]) if len(m) else np.zeros(len(t)); return runs(((o['lbl'] > 0) != (o['rbl'] > 0)) | (lc > 0))


def lane_speed(o, pedal):
  """throttle that belongs to a lane change: the whole input (presses under GAP s apart) if any of it is within LANE_SPEED s of the
  signal or the crossing, since passing is one maneuver from pulling out to back at speed"""
  t = o['t']; z = np.zeros(len(t), bool); out = z.copy(); G = []
  for a, b in [(t[s], t[f - 1]) for s, f in signalled(o)] + [(c[0] - 1, c[0] + 1) for c in moves(o['mdl'])]: z |= (t >= a - LANE_SPEED) & (t <= b + LANE_SPEED)
  for s, f in runs(pedal):
    if G and t[s] - t[G[-1][1] - 1] < GAP: G[-1][1] = f
    else: G.append([s, f])
  for s, f in G:
    if (z[s:f] & pedal[s:f]).any(): out[s:f] = pedal[s:f]
  return out, sum(bool(out[s:f].any()) for s, f in G)


def at_engage(t, en, on):
  """where a hand or foot was on to engage: on already, or within ENGAGE s, until let go, however long. Flickers under 1 s are one hold"""
  out = np.zeros(len(t), bool)
  for i in np.flatnonzero(~en[:-1] & en[1:]) + 1:
    e = i
    for a, b in runs(on[i:i + int(np.argmax(np.r_[~en[i:], True]))]):
      if t[i + a] - t[i] > ENGAGE and (e == i or t[i + a] - t[e - 1] > 1): break
      e = i + b; out[i + a:e] = True
  return out


def lane_choice(o, hw, exits=True):
  """0 = steering counts; otherwise why it does not: 1 signal on / signalled change, 2 ends in another lane, 3 picks a side
  where the lane splits, 4 the run-up to an exit"""
  t, m = o['t'], o['mdl']; why = np.zeros(len(t), int); at = lambda x: int(np.searchsorted(t, x))
  def mark(a, b, k): s = slice(at(a), at(b)); why[s] = np.where(why[s] == 0, k, why[s])
  for s, f in signalled(o): mark(t[s] - 1, t[f - 1] + 4, 1)
  C = crossings(m) if len(m) > 20 else []
  for c in moves(m): mark(c[0] - 5, c[0] + 4, 2)  # a swerve counts
  for s, f in runs(o['hand'] & o['en']):
    end = min([c[0] for c in C if c[0] > t[s]] + [t[s] + 4]); q = m[(m[:, 0] >= t[s]) & (m[:, 0] < end)]; p = m[(m[:, 0] >= t[s] - 1) & (m[:, 0] <= t[s])]
    if len(q) and len(p) and (q[:, 2] - q[:, 1]).max() > 4.2:
      moved = np.median(p[:, 1]) - q[:, 1].min() if o['tq_d'][s] < 0 else q[:, 2].max() - np.median(p[:, 2])
      if moved > 1.0: mark(t[s] - 1, t[f - 1] + 3, 3)
  if exits:
    for s, f in runs(hw):
      if f < len(t): mark(t[f - 1] - 12, t[f - 1] + 1, 4)
  return why


def lane_choice_off(o, hw, why, ramp):
  """steering off the highway that is not counted: choosing a lane, and exit ramps. A signalled corner is a turn, not a lane, so it counts"""
  t, g = o['t'], o['gps']; g = g[g[:, 3] > 1.5]; out = (why > 0) & ~hw
  for s, f in runs(out):
    a, b = np.searchsorted(g[:, 0], [t[s], t[f - 1]]); a, b = max(a - 1, 0), min(b, len(g) - 1)
    if abs((g[b, 4] - g[a, 4] + 180) % 360 - 180) > 35: out[s:f] = False
  return out | ramp


# ---- why each disengagement happened -----------------------------------------------------------------------------------

LABELS = {'takeover': 'takeover', 'lane': 'lane change', 'exit': 'highway exit', 'speed': 'set speed change', 'fault': 'vehicle or system fault', 'other': 'other'}
CHOOSING = ('lane', 'exit')  # not a takeover, and no Nm-seconds from it


def evidence(o, hw, i, f):
  """facts around a disengagement at sample i, back on at f, and a first guess that a person or Claude must review"""
  t, v = o['t'], o['v'] * 2.23694; T = t[i]; back = t[f] if f < len(t) else None; end = min(back or t[-1], T + 60); w = (t > T - 5) & (t < end + 1); post = (t >= T) & (t <= end); near = (t > T - 3) & (t < T + 3)
  C = [('right' if s > 0 else 'left', round(float(c - T), 1)) for c, s in crossings(o['mdl']) if T - 4 < c < end + 4]; off = np.flatnonzero(~hw[i:]); off = float(t[i + off[0]] - T) if len(off) else None
  q = o['tq_d'][near]; L = o['lead'][(o['lead'][:, 0] > T - 1) & (o['lead'][:, 0] < T + .5) & (o['lead'][:, 1] > 0)]; al = [x for a, x in o['alert'] if T - 6 < a < T + 1 and x]; vs = lambda x: o['vset'][min(int(np.searchsorted(t, x)), len(t) - 1)] * .621371
  before, after = vs(T - .5), vs(back + 1) if back else None
  e = dict(mph=round(v[i]), slowest_mph=round(v[post].min()), manual_s=round(float((back or t[-1]) - T), 1), back_on=bool(back), leaves_highway_after_s=round(off, 1) if off is not None and off < 90 else None, signal=[n for n, k in (('left', 'lbl'), ('right', 'rbl')) if (o[k][w] > 0).any()], lane_crossings=C, driver_torque_peak=round(float(q[np.argmax(np.abs(q))]), 1), hardest_braking=round(float(o['a'][(t > T - 1) & (t < min(end, T + 8))].min()), 1), gas_while_manual=bool((o['gas'][post] > 0).any()), lead=dict(m=round(float(np.median(L[:, 2]))), closing_mph=round(float(-np.median(L[:, 3]) * 2.237))) if len(L) else None, set_mph=[round(float(before)), round(float(after)) if after is not None else None], alerts=al)
  guess = 'exit' if off is not None and off < 25 else 'lane' if C or e['signal'] else 'speed' if back and back - T < 10 and after and abs(after - before) >= 2 and e['hardest_braking'] > -1.5 else 'takeover'
  return e, guess


# ---- one route ---------------------------------------------------------------------------------------------------------

LANE_SPEED = 10  # s; on a 7 h trip throttle inputs lay within 6 s of a lane change or over 14 s from one
ENGAGE = 3  # s; a hand or foot on from engaging, or on this soon after, is no override until let go. Measured: on within 2.1 s of engaging, or over 3.7 s after
LAT_MIN = 7 * .44704  # m/s: at 7 mph or slower openpilot cannot steer (the Volt's minSteerSpeed). While engaged, carControl.latActive itself says when it steers
STILL = .447  # m/s, 1 mph: slower is stopped (or carried through a car wash in neutral) and in no time, share or effort


def credit(e, d):
  """Nm credited to openpilot and to the driver, and Nm lost to each other, from their signed torques (same sign and scale on the Volt: at equal
  angle and speed openpilot's falls 0.95 Nm per Nm the driver adds). The driver is right by definition: with openpilot at -2 and the driver at
  +3, the driver gets the 1 Nm difference and openpilot nothing. Pushing the same way, each keeps its own. The two add up to the net torque."""
  c = np.minimum(np.abs(e), np.abs(d)) * (e * d < 0); return np.abs(e) - c, np.abs(d) - c, c


def driver_inputs(o, hw, why, merged, masks, saved):
  """every steering and throttle input on the highway with openpilot engaged, the ones the rules leave out too: what the rules
  say (`auto`), a suggested category, and the confirmed one from DIR/overrides.json. Only a confirmed label changes any total"""
  import label, feel
  t, x, U = o['t'], np.abs(o['tq']), []; on = np.flatnonzero(~hw[:-1] & hw[1:]) + 1; saved = saved or {}; rows = saved.get('rows', {}); rule, nav = label.rules(saved), label.navs(saved); half = int(.25 / np.median(o['dt'])) + 1
  G = [(kind, auto, m, *q) for kind, C in masks.items() for auto, m in C.items() for q in merged(m)]; name = lambda kind, auto, s: f"{o['route'].split('--')[0]}@{t[s] - t[0]:.1f}{kind[0]}{auto[0]}"
  rows, was = label.follow(rows, [(name(k, x, s), round(float(t[s] - t[0]), 1), round(float(t[f - 1] - t[0]), 1)) for k, x, _, s, f, _ in G])
  for kind, G in masks.items():
    for auto, m in G.items():
      for s, f, n in merged(m):
        z = m[s:f]; i = s + int(np.argmax(o['pedal'][s:f] * z))
        if kind == 'steer': w = slice(max(0, s - half), f + half); near = np.convolve(np.r_[np.zeros(s - w.start), z, np.zeros(len(t[w]) - len(z) - s + w.start)], np.ones(2 * half + 1), 'same') > 0; i = w.start + int(np.argmax(x[w] * near))  # as for the events
        key = name(kind, auto, s); dur = float(np.sum(o['dt'][s:f] * z)); joined = len(on) and any(0 <= t[s] - t[k] < 30 for k in on)
        u = dict(key=key, kind=kind, auto=auto, s=int(s), f=int(f), i=i, n=n, mask=z.copy(), at=round(float(t[s] - t[0]), 1), peak=float(x[i] if kind == 'steer' else o['pedal'][i] / 2.54), side='left' if o['tq'][i] > 0 else 'right', dur=dur, mph=float(o['v'][i] * 2.23694))
        if kind == 'steer' and 'feel' in o: u['feel'] = feel.evidence(o, s, f); u['why'] = feel.say(u['feel'], float(t[i]))
        u['guess'] = label.guess(u, int(np.bincount(why[s:f][z]).argmax()), bool(joined)); r = rows.get(key, {}); ok = bool(r.get('reviewed')); u.update(slow=bool(np.mean(~o['steers'][s:f][z]) > .5), end=round(float(t[f - 1] - t[0]), 1), was=was.get(key, []), reviewed=ok, label=r['label'] if ok else u['guess'], note=r.get('note', ''), cause=r.get('cause', '')); u['counted'] = rule[kind].get(u['label'], auto == 'counted') if ok else auto == 'counted'; u['nav'] = u['label'] in nav[kind] if ok else auto == 'lane' and bool((o['v'][s:f][z] > STILL).any()); U.append(u)
  return U


def analyse(a):
  rlogs, route, box, all_roads, triage = a; segs = segments(rlogs, route); o = load(route, segs)
  if o is None: return dict(route=route, skip='too little GPS or car data')
  if not o['en'].any(): return dict(route=route, skip='entirely manual')
  t, dt, en, v = o['t'], o['dt'], o['en'], o['v']; R = None if all_roads else Roads(box, o['gps']); hw = np.ones(len(t), bool) if all_roads else R.mask(o); why = lane_choice(o, hw, not all_roads); skip = np.zeros(len(t), bool) if all_roads else lane_choice_off(o, hw, why, R.ramp)
  lat = o['steers']; slow = np.where(en, ~lat, v <= LAT_MIN); low = en & hw & o['hand'] & slow; press, ign, gas = lat & hw & o['hand'] & (why == 0), lat & hw & o['hand'] & (why > 0), en & hw & (o['gas'] > 0); pedal = gas; lanegas, n_lanegas = lane_speed(o, pedal); gas = pedal & ~lanegas; hold, foot = at_engage(t, lat, o['hand']), at_engage(t, en, o['gas'] > 0); starting = (press & hold, gas & foot); press, gas = press & ~hold, gas & ~foot  # adjusting speed for a lane change is not an override
  ok, stopped, idle = en & hw, {}, {}
  def merged(m):
    out = []
    for s, f in runs(m):
      if out and t[s] - t[out[-1][1] - 1] < GAP and ok[out[-1][1]:s].all(): out[-1][1:] = [f, out[-1][2] + 1]
      else: out.append([s, f, 1])
    return out
  for k, m in (('steer', press), ('gas', gas)):  # an input that begins and ends while stopped is no override: stopped time counts for nothing
    z = [(s, f) for s, f, _ in merged(m) if not (m[s:f] & (v[s:f] > STILL)).any()]; stopped[k] = len(z); idle[k] = np.zeros(len(t), bool)
    for s, f in z: idle[k][s:f] = m[s:f]; m[s:f] = False
  x, hand = np.abs(o['tq']), o['hand']
  import label
  dis = [(i, i + int(j[0]) if len(j := np.flatnonzero(en[i:])) else len(t)) for i in np.flatnonzero(en[:-1] & ~en[1:]) + 1 if hw[i]]; notes, choose = {}, why > 0; left_out, nav_dis = CHOOSING, label.navs(triage.get('overrides'))['dis']; by_nav = np.zeros(len(t), bool)
  if triage.get('overrides'): left_out = [c for c, y in label.rules(triage['overrides'])['dis'].items() if not y]
  for i, f in dis:
    fact, guess = evidence(o, hw, i, f); k = f"{route.split('--')[0]}@{t[i] - t[0]:.0f}"; r = triage.get(k, {}); notes[i] = dict(key=k, facts=fact, guess=guess, label=r.get('label', guess), note=r.get('note', ''), reviewed=bool(r.get('reviewed')), cause=r.get('cause', ''))
    if notes[i]['label'] in left_out: choose[i:f] = True
    if notes[i]['label'] in nav_dis: notes[i]['nav'] = True; by_nav[i:f] = hw[i:f]
  U = driver_inputs(o, hw, why, merged, dict(steer=dict(counted=press, lane=ign, handover=starting[0] | low, stopped=idle['steer']), gas=dict(counted=gas, lane=lanegas, handover=starting[1], stopped=idle['gas'])), triage.get('overrides'))
  mdt = np.where(v > STILL, dt, 0.)  # moving time: what every duration, share and effort is made of
  op, hu, lost = (q * mdt for q in credit(o['tq_eps'], np.where(hand, o['tq'], 0.))); op_all, hu_all, _ = (q * mdt for q in credit(o['tq_eps'], o['tq_d'])); cum = np.cumsum(o['mi'])
  def gain(z):  # mph the driver added to what openpilot planned: actual minus planned acceleration over the input z. The throttle's Nm-seconds, per unit of mass
    return max(0., float(((o['a'] - o['plan'])[z] * mdt[z]).sum())) * 2.23694 if o['plan'] is not None else None
  first = lambda m, e: sum(bool(m[i:i + int(np.argmax(np.r_[~e[i:], True]))].any()) for i in np.flatnonzero(~e[:-1] & e[1:]) + 1)
  def measure(nav, press, gas, lanegas, choose, hold, slow, skip):
    """every total, and the unbroken stretches. Without `nav`, choosing a lane, merging and exiting are in none of them and end no stretch; with it, they
    are driver input like any other: inputs count, manual time and both sides' effort are in"""
    left = np.zeros(len(t), bool); takes = lambda u: u['counted'] or nav and u['nav']
    if nav:
      skip, choose = np.zeros(len(t), bool), np.zeros(len(t), bool)
      for i, f in dis:
        if notes[i]['label'] in left_out and not notes[i].get('nav'): choose[i:f] = True
    for u in U:  # a confirmed label decides, in place of the rules above
      z = np.flatnonzero(u['mask']) + u['s']; y = takes(u)
      if y != (u['auto'] == 'counted'):
        (press if u['kind'] == 'steer' else gas)[z] = y
        if u['kind'] == 'gas': lanegas[z] = False
        elif y: choose[z] = hold[z] = slow[z] = False
        else: left[z] = True
      elif nav and not y and u['kind'] == 'steer': left[z] = True  # the lane choosing around it no longer keeps it out
    eff = lambda m: dict(op=float(op[m].sum()), hu=float(hu[m].sum()), lost=float(lost[m].sum()), op_all=float(op_all[m].sum()), raw=float(hu_all[m].sum()))  # choosing a lane adds none, yours or openpilot's, engaged or not
    byhand = hw & ~en & choose; cnt = hw & ~byhand  # driving by hand to change lanes or exit is in no total, for or against
    M = dict(total=cnt, engaged=hw & en, clean=hw & en & ~press & ~gas, steer=press, gas=gas, manual=cnt & ~en, byhand=byhand, offhwy=~hw, lanegas=lanegas)
    st = {k: dict(s=float(mdt[m].sum()), **eff(m & ~choose & ~hold & ~left & ~slow)) for k, m in M.items()}  # a hand on to engage adds no effort, from either side
    for k, z in (('off_engaged', ~hw & en), ('off_manual', ~hw & ~en), ('off_choosing', skip)): c = z if k == 'off_choosing' else z & ~skip; st[k] = dict(s=float(mdt[z].sum()), **eff(c if k == 'off_choosing' else c & ~hold & ~slow))  # time counts in full; steering to choose a lane or exit does not
    st['dv'] = st['off_dv'] = dict(op=0., over=0., man=0., none=1)  # who changed the speed, in mph: openpilot as commanded, the driver by throttle override and all of it while manual
    if o['plan'] is not None:
      ab = lambda y, m: float((np.abs(y) * mdt)[m].sum()) * 2.23694; street = en & ~hw & (o['gas'] > 0); street &= (nav | ~lane_speed(o, street)[0]) & ~foot
      st['dv'] = dict(op=ab(o['cmd'], hw & en), over=sum(gain(np.flatnonzero(u['mask']) + u['s']) for u in U if u['kind'] == 'gas' and takes(u)), man=ab(o['a'], M['manual']), none=0)
      st['off_dv'] = dict(op=ab(o['cmd'], ~hw & en), over=sum(gain(np.arange(s, f)) for s, f in runs(street)), man=ab(o['a'], ~hw & ~en), none=0)
    st['starting'] = dict(s=float(mdt[starting[0] | starting[1]].sum()), steer=first(starting[0], lat), gas=first(starting[1], en), **eff(hold & en & ~choose & ~skip)); st['lanegas']['n'] = n_lanegas; gone = slow & np.where(hw, ~choose, ~skip); st['slow'] = dict(s=float(mdt[low].sum()), n=len(merged(low)), **eff(gone & en)); st['slowman'] = eff(gone & ~en); st['stopped'] = dict(s=0., op=0., hu=0., lost=0., op_all=0., raw=0., **stopped); st['choosing'] = dict(s=float(mdt[hw & choose].sum()), **eff(hw & choose))
    clean = []  # unbroken stretches
    for s, f in runs(M['clean'] if nav else M['clean'] | by_nav):  # driving by hand to follow the route ends none and adds no time to it
      q = np.flatnonzero(M['clean'][s:f]) + s
      if len(q): s, f = q[0], q[-1] + 1; clean.append(dict(min=float(mdt[q].sum()) / 60, start=float(o['wall'][s]), end=float(o['wall'][f - 1]), a=(float(o['lat'][s]), float(o['lon'][s])), b=(float(o['lat'][f - 1]), float(o['lon'][f - 1]))))
    return st, clean, max(clean, key=lambda c: c['min'], default=None)
  masks = (press, gas, lanegas, choose, hold, slow, skip); with_nav = measure(True, *(m.copy() for m in masks)); st, clean, best = measure(False, *masks)
  ig = []
  for s, f in runs(ign):
    if not ig or t[s] - ig[-1]['end'] > GAP: ig.append(dict(t=float(t[s] - t[0]), why=int(why[s]), clock=float(o['wall'][s]), peak=0.0))
    ig[-1]['end'] = float(t[f - 1]); ig[-1]['peak'] = max(ig[-1]['peak'], float(np.abs(o['tq_d'][s:f]).max()))
  E = []
  def at(i): return dict(route=route, t=float(t[i]), wall=float(o['wall'][i]), lat=float(o['lat'][i]), lon=float(o['lon'][i]), mph=float(v[i] * 2.23694), i=int(i))
  half = int(.25 / np.median(dt)) + 1; near = np.convolve(press, np.ones(2 * half + 1), 'same') > 0  # the average reaches this far either side, so the push behind a brief touch may lie just outside it
  events = lambda kind, m: [(u['s'], u['f'], u['n'], u) for u in U if u['kind'] == kind and u['counted']] if triage.get('overrides') else [(*q, None) for q in merged(m)]  # labelled one by one, so never joined to a neighbour
  tag = lambda u: dict(ukey=u['key'], cause=u['cause'], **(dict(cat=u['label'], cnote=u['note']) if u['reviewed'] else {})) if u else {}
  for s, f, n, u in events('steer', press):
    lo = max(0, s - half); i = lo + int(np.argmax(x[lo:f + half] * near[lo:f + half])); E.append(dict(kind='steer', peak=float(x[i]), side='left' if o['tq'][i] > 0 else 'right', dur=float(np.sum(dt[s:f] * press[s:f])), n=n, both=bool(pedal[s:f].any()), s=int(s), f=int(f), on=min(0., float(t[max([s + q for q, _ in runs(press[s:f]) if s + q <= i + half], default=s)] - t[i])), **tag(u), **at(i)))  # `on`: when the input at the peak began
  for s, f, n, u in events('gas', gas):
    i = s + int(np.argmax(o['pedal'][s:f] * gas[s:f])); E.append(dict(kind='gas', peak=float(o['pedal'][i] / 2.54), dur=float(np.sum(dt[s:f] * gas[s:f])), n=n, both=bool(press[s:f].any()), s=int(s), f=int(f), dv=gain(np.flatnonzero(u['mask']) + s if u else np.flatnonzero(gas[s:f]) + s), sp=label.speeds(o, s, f, i), **tag(u), **at(i)))
  for i, f in dis:
    w = slice(max(i - 30, 0), i + 5); cause = [n for n in ('brake', 'regen') if (o[n][w] > 0).any()] + (['cancel'] if any(b[1] == 'cancel' and -.5 < b[0] - t[i] < .2 for b in o['btn']) else [])
    E.append(dict(kind='dis', peak=0.0, why=cause, evs=sorted({n for te, es in o['ev'] if -.3 < te - t[i] < .3 for n in es}), dur=float(t[min(f, len(t) - 1)] - t[i]), reeng=bool(f < len(t)), triage=notes[i], nav=bool(notes[i].get('nav')), **at(i)))
  for e in E:  # engaged (1) and manual (0) around the event, for the background of its charts
    if e['kind'] != 'dis': w = slice(*np.searchsorted(t, [t[e['i']] - 30, t[e['i']] + 30])); q = t[w] - t[e['i']]; x = en[w]; e['eng'] = [[round(float(q[a]), 2), round(float(q[min(b, len(q) - 1)]), 2), k] for k in (0, 1) for a, b in runs(x == bool(k))]
  def frame(x, q): c = o['enc'][o['enc'][:, 3] == q]; k = int(np.argmin(np.abs(c[:, 0] - x))) if len(c) else -1; return (int(c[k, 1]), int(c[k, 2])) if k >= 0 and abs(c[k, 0] - x) < .2 else None
  for e in E:  # nearest camera frames
    if e['kind'] == 'dis': e['strip'] = [frame(e['t'] + s, q) for s, q in STRIP]
    e['cam'] = []  # (segment, frame in the file) per camera
    for q in range(3):
      c = o['enc'][o['enc'][:, 3] == q]; k = int(np.argmin(np.abs(c[:, 0] - e['t']))) if len(c) else -1; e['cam'].append((int(c[k, 1]), int(c[k, 2])) if k >= 0 and abs(c[k, 0] - e['t']) < .2 else None)
  for u in U:
    z = np.flatnonzero(u.pop('mask')) + u['s']; u.update(dv=gain(z) if u['kind'] == 'gas' else None, seconds=float(mdt[z].sum()), openpilot_nms=float(op[z].sum()), driver_nms=float(hu[z].sum()), wall=float(o['wall'][u['i']]))
  if triage.get('look'):
    looks = [label.look(o, u, route) for u in U] + [label.look(o, dict(e, i=e['i'], s=e['i'], f=e['i'] + int(min(e['dur'], 8) / np.median(dt)), key=e['triage']['key']), route) for e in E if e['kind'] == 'dis']
  else: looks = []
  k = np.where(~hw | by_nav & ~en, 2, en.astype(int)); c = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
  return dict(route=route, car=o['car'], stats=st, best=best, spans=clean, nav=dict(zip(('stats', 'spans', 'best'), with_nav)), bias=o['bias'], ignored=ig, inputs=U, looks=looks, events=E, clock=float(o['wall'][0] - t[0]), start=float(o['wall'][0]), end=float(o['wall'][-1]), lat=o['lat'][::20], lon=o['lon'][::20], cum=cum,
              paths=[(('dis', 'en', 'off')[k[a]], o['lat'][a:b + 1:20], o['lon'][a:b + 1:20], o['lat'][min(b, len(k) - 1)], o['lon'][min(b, len(k) - 1)]) for a, b in zip(c[:-1], c[1:])],
              epaths={id_: (o['lat'][e['s']:max(e['f'], e['s'] + 2):20], o['lon'][e['s']:max(e['f'], e['s'] + 2):20], o['lat'][min(e['f'], len(k) - 1)], o['lon'][min(e['f'], len(k) - 1)]) for id_, e in enumerate(E) if e['kind'] != 'dis'})


# ---- camera frames -----------------------------------------------------------------------------------------------------

def ffmpeg():
  f = shutil.which('ffmpeg') or next(iter(glob.glob(os.path.expanduser('~/op-data/.venv/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg*'))), None)
  return f or sys.exit('no ffmpeg found (PATH or ~/op-data/.venv imageio_ffmpeg)')


def cut(src, want):
  """HEVC bytes from the last keyframe at or before frame `want`, parameter sets first, and how many frames in it is"""
  d = open(src, 'rb').read(); n, head, key = -1, [], None; N = [(m.start(), (m.group(1)[0] >> 1) & 63, m.group(2)[0] & 128) for m in re.finditer(rb'\x00\x00\x01(.).(.)', d, re.S)]
  for i, (at, kind, first) in enumerate(N):
    if kind in (32, 33, 34) and n < 0: head.append(d[at:N[i + 1][0]])
    if kind < 32 and first:
      n += 1
      if n > want: return b''.join(head) + d[key[0]:at], want - key[1]
      if 16 <= kind <= 21: key = (at, n)
  return (b''.join(head) + d[key[0]:], want - key[1]) if key and n >= want else (None, 0)


def frames(a):
  """one full-resolution frame -> webp, and for the forward camera a small jpg for the maps"""
  from PIL import Image
  videos, ff, route, seg, cam, f = a; out = f'{CACHE}/frames/{route}--{seg}--{f}.{CAMS[cam]}.webp'; src = f'{videos}/{route}--{seg}/{CAMS[cam]}.hevc'
  if os.path.exists(out) or not os.path.exists(src): return
  d, k = cut(src, f)
  if d is None: return
  p = subprocess.run([ff, '-v', 'error', '-threads', '1', '-f', 'hevc', '-i', '-', '-vf', f'select=eq(n\\,{k})', '-fps_mode', 'passthrough', '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png', '-'], input=d, capture_output=True)
  if not p.stdout: return
  im = Image.open(io.BytesIO(p.stdout)).convert('RGB')
  if cam == 0: im.resize((480, round(480 * im.height / im.width)), Image.LANCZOS).save(out[:-5] + '.small.jpg', quality=84)
  im.save(out + '.tmp', 'WEBP', quality=86, method=4); os.replace(out + '.tmp', out)


def shot(route, c, q):
  """the camera's frame, or else the one rebuilt from a time-lapse; '' when there is neither"""
  b = f'{CACHE}/frames/{route}--{c[0]}--{c[1]}.{CAMS[q]}' if c else ''; return next((b + x for x in ('.webp', '.lapse.webp') if b and os.path.exists(b + x)), '')


def timelapse(out):
  """DIR/timelapse.json: a stitched 360 time-lapse to rebuild frames from when a drive's video is gone.
  video, plan (lines of ROUTE FIRST-LAST), calibration (~/op-data/rig), step (camera frames per video frame), fps, short {"ROUTE--SEG": frames, when not 1200}"""
  f = f'{out}/timelapse.json'
  if not os.path.exists(f): return None
  L = json.load(open(f)); S = []
  for l in (l.split('#')[0].split() for l in open(os.path.expanduser(L['plan']))):
    if l: a, _, b = l[1].partition('-'); S += [f'{l[0]}--{k}' for k in range(int(a), int(b or a) + 1)]
  n = [L.get('short', {}).get(k, 1200) for k in S]; return dict(video=os.path.expanduser(L['video']), cal=json.load(open(os.path.expanduser(L['calibration']))), step=sum(n) / round(sum(n) / L['step']), fps=L['fps'], start=dict(zip(S, np.cumsum([0] + n[:-1]).tolist())))


def rebuild(a):
  """one time-lapse frame -> forward, wide and driver frames in their own geometry: half the detail, and an average over `step` frames"""
  from PIL import Image
  L, ff, route, seg, f, qs = a; n = math.ceil((L['start'][f'{route}--{seg}'] + f + 1) / L['step']) - 1; o = f'{CACHE}/frames/{route}--{seg}--{f}.'
  p = subprocess.run([ff, '-v', 'error', '-threads', '2', '-ss', f"{max(n - .5, 0) / L['fps']:.6f}", '-i', L['video'], '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'ppm', '-'], capture_output=True)
  if not p.stdout: return
  E = np.asarray(Image.open(io.BytesIO(p.stdout)).convert('RGB')).astype(np.float32); H, W = E.shape[:2]
  for q in qs:
    c = L['cal']['fed'[q]]; w, h = c['size']; u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float)); x, y = (u - c['center'][0]) / c['focal'], (v - c['center'][1]) / c['focal']; ok = np.ones_like(x, bool)
    if c['model'] == 'equidistant':
      r = np.hypot(x, y); k1, k2 = c.get('radial', (0, 0)); th = r * (1 + k1 * r**2 + k2 * r**4); g = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), 1.); R = np.stack((x * g, y * g, np.cos(th)), -1); ok = th <= np.deg2rad(c['max_angle'])
    else: R = np.stack((x, y, np.ones_like(x)), -1)
    R = R @ np.asarray(c['basis']); R /= np.linalg.norm(R, axis=-1, keepdims=True); X, Y = (np.arctan2(R[..., 0], R[..., 2]) / 2 / np.pi + .5) * W - .5, (np.arcsin(np.clip(R[..., 1], -1, 1)) / np.pi + .5) * H - .5
    i, j = np.floor(X).astype(int), np.floor(Y).astype(int); fx, fy = (X - i)[..., None], (Y - j)[..., None]; g = lambda i, j: E[np.clip(j, 0, H - 1), i % W]
    I = (g(i, j) * (1 - fx) + g(i + 1, j) * fx) * (1 - fy) + (g(i, j + 1) * (1 - fx) + g(i + 1, j + 1) * fx) * fy; I[~ok] = 0; im = Image.fromarray(np.uint8(np.clip(I + .5, 0, 255))); out = f'{o}{CAMS[q]}.lapse.webp'
    if q == 0: im.resize((480, round(480 * h / w)), Image.LANCZOS).save(out[:-5] + '.small.jpg', quality=84)
    im.save(out + '.tmp', 'WEBP', quality=86, method=4); os.replace(out + '.tmp', out)


def fill(L, ff, want):
  """rebuilds every wanted (route, segment, camera, frame) that has no frame of its own"""
  G = defaultdict(list)
  for r, s, q, f in want:
    if L and f'{r}--{s}' in L['start'] and not shot(r, (s, f), q): G[r, s, f].append(q)
  if G:
    with Pool(min(7, os.cpu_count())) as p: p.map(rebuild, [(L, ff, *k, sorted(q)) for k, q in sorted(G.items())], chunksize=1)
  return len(G)


VIEW = (-8., 4.)  # s around the event shown in the path and lane charts
AHEAD = np.r_[np.arange(4, 20, 1.), np.arange(20, 71, 3.)]  # m


def view(a):
  """what the model saw and planned at one forward frame, in pixels of that frame, with path offset and torques around it"""
  rlogs, route, segs, seg, f, T, on = a; out = f'{CACHE}/view/{route}--{seg}--{f}.{on:.2f}.v1.json'
  if os.path.exists(out): return json.load(open(out))
  from openpilot.tools.lib.logreader import LogReader
  from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
  from openpilot.common.transformations.orientation import rot_from_euler
  lo, hi = min(VIEW[0], on - 1), VIEW[1]; mdl, cs, cal, dev, sen, fid = [], [], [], None, None, None
  for k in (seg - 1, seg, seg + 1):
    if k not in segs or (k < seg and f / 20 + lo - 1 > 0) or (k > seg and f / 20 + hi + 1 < 60): continue
    for m in LogReader(sorted(glob.glob(f'{rlogs}/{route}--{k}/rlog*'))[0]):
      w = m.which(); x = m.logMonoTime * 1e-9 - T
      if w == 'deviceState': dev = dev or str(m.deviceState.deviceType)
      elif w in ('narrowRoadCameraState', 'roadCameraState'): sen = sen or str(getattr(m, w).sensor)
      elif w in ('extrinsicsCalibration', 'liveCalibration'): q = getattr(m, w); cal.append((abs(x), list(q.rpyCalib), float(q.height[0]) if len(q.height) else 1.22))
      elif not lo - .5 < x < hi + .5: continue
      elif w in ('narrowRoadEncodeIdx', 'roadEncodeIdx'): q = getattr(m, w); fid = q.frameId if (q.segmentNum, q.segmentId) == (seg, f) else fid
      elif w == 'carState': cs.append((x, m.carState.steeringTorque, m.carState.steeringTorqueEps))
      elif w == 'modelV2' and len(m.modelV2.laneLines) == 4 and len(m.modelV2.position.x):
        v = m.modelV2; g = lambda l: tuple(np.array(q) for q in (l.x, l.y, l.z)); mdl.append((x, v.frameId, g(v.position), [g(l) for l in v.laneLines], list(v.laneLineProbs), [g(l) for l in v.roadEdges], list(v.roadEdgeStds)))
  R = None; now = next((v for v in mdl if v[1] == fid), None)
  if now and cs and cal and (dev, sen) in DEVICE_CAMERAS:
    cam = DEVICE_CAMERAS[dev, sen].narrow_road; _, rpy, h = min(cal); K = cam.intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy)
    def px(l, off=0., dz=0.):
      X = AHEAD[AHEAD <= l[0].max()]; p = K @ np.array([X, np.interp(X, l[0], l[1]) + off, np.interp(X, l[0], l[2]) + dz]); return [[round(float(u), 1), round(float(w), 1)] for u, w in (p[:2] / p[2]).T]
    def offset(v):  # planned path from the lane centre 20 m ahead, right positive; none unless both lines are seen and a lane apart
      L, G = (float(np.interp(20, l[0], l[1])) for l in v[3][1:3]); return float(np.interp(20, v[2][0], v[2][1])) - (L + G) / 2 if min(v[4][1:3]) > .5 and 2.8 < G - L < 4.8 else np.nan
    _, _, p, L, pr, E, es = now; mt = np.array([v[0] for v in mdl]); gap = np.array([offset(v) for v in mdl]); c = np.array(cs); G = np.round(np.arange(VIEW[0], VIEW[1] + .01, .1), 1); q = (mt > on - 1) & (mt <= on); mean = lambda z: float(np.mean(z[np.isfinite(z)])) if np.isfinite(z).sum() > len(z) / 2 else None
    near = lambda x: [None if (z := mean(gap[abs(mt - x) < .13])) is None else round(100 * z) for x in x]; tq = lambda k: [round(100 * float(c[int(np.argmin(abs(c[:, 0] - x))), k])) for x in G]
    R = dict(w=cam.width, h=cam.height, p=px(p, 0, h), b=px(p, -.9, h) + px(p, .9, h)[::-1], l=[px(l) for l in L], pr=[round(float(x), 2) for x in pr], e=[px(l) for l in E], es=[round(float(x), 1) for x in es], gap=near(G), dr=tq(1), op=tq(2), on=round(on, 2), pre=None if (z := mean(gap[q])) is None else round(z, 2),
             c=px((L[1][0], (L[1][1] + L[2][1]) / 2, (L[1][2] + L[2][2]) / 2)) if np.isfinite(offset(now)) else None)
  os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(R, open(out + f'.{os.getpid()}', 'w'), separators=(',', ':')); os.replace(out + f'.{os.getpid()}', out); return R


# ---- layout ------------------------------------------------------------------------------------------------------------

def rdp(p, eps):
  keep = np.zeros(len(p), bool); keep[[0, -1]] = True; st = [(0, len(p) - 1)]
  while st:
    a, b = st.pop()
    if b - a < 2: continue
    d, q = p[b] - p[a], p[a + 1:b] - p[a]; L = np.hypot(*d); e = np.hypot(q[:, 0], q[:, 1]) if L < 1e-9 else np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / L; k = int(np.argmax(e))
    if e[k] > eps: keep[a + 1 + k] = True; st += [(a, a + 1 + k), (a + 1 + k, b)]
  return p[keep]


def insets(ev, s):
  """crowded stretches of a leg: groups of events under 45 poster px apart, split while one box would magnify under 6x"""
  G = []
  for e in ev:
    if G and math.hypot(e['x'] - G[-1][-1]['x'], e['y'] - G[-1][-1]['y']) * s < 45: G[-1].append(e)
    else: G.append([e])
  box = lambda g: (min(e['x'] for e in g), min(e['y'] for e in g), max(e['x'] for e in g), max(e['y'] for e in g)); diag = lambda g: math.hypot(box(g)[2] - box(g)[0], box(g)[3] - box(g)[1])
  todo, out = G, []
  while todo:
    g = todo.pop()
    if len(g) < 5: continue
    if diag(g) * s * 6 > 1300 and len(g) > 9: k = min(range(3, len(g) - 2), key=lambda k: max(diag(g[:k]), diag(g[k:]))); todo += [g[:k], g[k:]]
    else: out.append(g)
  return [(g, box(g)) for g in sorted(out, key=len, reverse=True)[:3]]


def place(ev, pts, cities, s, cx, cy):
  """inset panes and town names in the still map's free space"""
  W, H = POSTER; X, Y = (pts[:, 0] - cx) * s + W / 2, (pts[:, 1] - cy) * s + H / 2; panes, out = [], []
  def free(b, m): return b[0] > 20 and b[1] > 20 and b[2] < W - 20 and b[3] < H - 20 and not ((X > b[0] - m) & (X < b[2] + m) & (Y > b[1] - m) & (Y < b[3] + m)).any() and all(b[2] + 24 < p[0] or b[0] - 24 > p[2] or b[3] + 24 < p[1] or b[1] - 24 > p[3] for p in panes)
  for g, (x0, y0, x1, y1) in insets(ev, s):
    mx = my = max((x1 - x0) * .07, (y1 - y0) * .16, 28); x0, y0, x1, y1 = x0 - mx, y0 - my, x1 + mx, y1 + my
    for w in ([1480, 1250, 1050, 880, 740, 620] if len(g) > 9 else [800, 700, 600, 500]):
      h = min(max(w * (y1 - y0) / (x1 - x0), w * .28, 330), 620); C = [(a, b) for a in range(26, int(W - w) - 24, 24) for b in range(26, int(H - h) - 24, 24) if free((a, b, a + w, b + h), 74)]
      if C:
        px, py = ((x0 + x1) / 2 - cx) * s + W / 2, ((y0 + y1) / 2 - cy) * s + H / 2; a, b = min(C, key=lambda p: math.hypot(p[0] + w / 2 - px, p[1] + h / 2 - py)); panes.append((a, b, a + w, b + h))
        k = min(w / (x1 - x0), h / (y1 - y0)); mxx, myy = (x0 + x1) / 2, (y0 + y1) / 2; out.append(dict(box=[mxx - w / k / 2, myy - h / k / 2, mxx + w / k / 2, myy + h / k / 2], pos=[a, b, w, round(h)], n=len(g), k=k)); break
  marks = [((o['box'][0] - cx) * s + W / 2, (o['box'][1] - cy) * s + H / 2, (o['box'][2] - cx) * s + W / 2, (o['box'][3] - cy) * s + H / 2) for o in out]
  names, taken = [], panes + marks + [(a - 4, b - 36, a + 34, b) for a, b, _, _ in marks]; evx = [((e['x'] - cx) * s + W / 2, (e['y'] - cy) * s + H / 2) for e in ev]
  for c in sorted(cities, key=lambda c: -c['pop']):
    if len(names) >= 14: break
    x, y, w, h = (c['x'] - cx) * s + W / 2, (c['y'] - cy) * s + H / 2, len(c['n']) * 14.5, 30; best = None
    for r in (30, 45, 62, 80, 100):
      for a in range(16):
        u, v = x + math.cos(a * math.pi / 8) * (r + w / 2 * abs(math.cos(a * math.pi / 8))), y + math.sin(a * math.pi / 8) * r; b = (u - w / 2, v - h / 2, u + w / 2, v + h / 2)
        if b[0] < 24 or b[1] < 34 or b[2] > W - 24 or b[3] > H - 20 or ((X > b[0] - 12) & (X < b[2] + 12) & (Y > b[1] - 8) & (Y < b[3] + 8)).any(): continue
        if any(b[2] + 8 > p[0] and b[0] - 8 < p[2] and b[3] + 8 > p[1] and b[1] - 8 < p[3] for p in taken): continue
        cost = r + 40 * sum(b[0] - 40 < q[0] < b[2] + 40 and b[1] - 26 < q[1] < b[3] + 26 for q in evx)
        if best is None or cost < best[0]: best = (cost, b, u - x, v - y)
    if best: taken.append(best[1]); names.append(dict(n=c['n'], x=c['x'], y=c['y'], dx=round(best[2] / 24, 2), dy=round(best[3] / 24 + .35, 2)))
  return out, names


# ---- commands ----------------------------------------------------------------------------------------------------------

def ends(a):
  """first and last fix of a route, and how many sampled segments had openpilot engaged"""
  rlogs, r = a; S = segments(rlogs, r); memo = f'{CACHE}/ends/{r}--{len(S)}.json'
  if os.path.exists(memo): return json.load(open(memo))
  from openpilot.tools.lib.logreader import LogReader; fix = [None, None]; pick = sorted({S[round(k)] for k in np.linspace(0, len(S) - 1, min(len(S), 6))}); eng = 0
  for k in sorted({*pick, *S[:2], *S[-2:]}):
    e = False
    try:
      for m in LogReader(sorted(glob.glob(f'{rlogs}/{r}--{k}/rlog*'))[0]):
        w = m.which()
        if w == 'selfdriveState': e |= m.selfdriveState.enabled
        elif w == 'gpsLocationExternal' and m.gpsLocationExternal.hasFix: g = m.gpsLocationExternal; p = (g.unixTimestampMillis / 1000, g.latitude, g.longitude); fix[0] = fix[0] or p; fix[1] = p
    except Exception: continue
    eng += e and k in pick
  out = (r, len(S), fix, eng, len(pick)); json.dump(out, open(memo, 'w')); return out


def cmd_list(a):
  R = all_routes(a.rlogs)[-a.last:]
  os.makedirs(f'{CACHE}/ends', exist_ok=True)
  with Pool(min(16, os.cpu_count())) as p: X = p.map(ends, [(a.rlogs, r) for r in R], chunksize=1)
  P = [f for x in X for f in x[2] if f]; T = towns((min(p[1] for p in P), min(p[2] for p in P), max(p[1] for p in P), max(p[2] for p in P)), 'city|town|village') if P else []; tz = ZoneInfo(a.tz)
  def name(f): d, n = min(((math.hypot((c['lat'] - f[1]) * 69, (c['lon'] - f[2]) * 57), c['n']) for c in T), default=(0, '?')); return f'{n} ({f[1]:.4f},{f[2]:.4f})'
  for r, n, f, e, k in X:
    if not f[0]: print(f'{r}  {n:3d} segs  no GPS fix'); continue
    print(f"{r}  {datetime.fromtimestamp(f[0][0], tz):%a %b %d %-I:%M %p} - {datetime.fromtimestamp(f[1][0], tz):%-I:%M %p}  {n:3d} segs  {name(f[0])} -> {name(f[1])}  engaged in {e} of {k} sampled segments{'  (ENTIRELY MANUAL?)' if not e else ''}")


def read_trip(a, say):
  for d in ('seg', 'ctl', 'osm', 'tiles', 'frames'): os.makedirs(f'{CACHE}/{d}', exist_ok=True)
  legs = [(l.rsplit('=', 1)[0], [find_route(a.rlogs, r.strip()) for r in l.rsplit('=', 1)[1].split(',')]) for l in a.leg]; R = [r for _, rs in legs for r in rs]
  f = f'{a.out}/triage.json'; tri = {d['key']: d for d in json.load(open(f))} if os.path.exists(f) else {}; f = f'{a.out}/overrides.json'
  if os.path.exists(f): q = json.load(open(f)); tri['overrides'] = dict(counts=q.get('counts'), cats=q.get('cats'), rows={d['key']: d for d in q['rows']})
  if a.cmd == 'label': tri['look'] = True
  with Pool(min(16, os.cpu_count())) as p:
    list(p.imap_unordered(extract, [(a.rlogs, r, s) for r in R for s in segments(a.rlogs, r)], chunksize=1)); list(p.imap_unordered(controls, [(a.rlogs, r, s) for r in R for s in segments(a.rlogs, r)], chunksize=1)); say(f'read {len(R)} routes')
    G = np.concatenate([np.load(f'{CACHE}/seg/{r}--{s}.v3.npz')['gps'] for r in R for s in segments(a.rlogs, r)]); box = (G[:, 1].min(), G[:, 2].min(), G[:, 1].max(), G[:, 2].max())
    with ThreadPoolExecutor(2) as q: x = q.submit(towns, box); y = None if a.all_roads else q.submit(overpass, 'roads', ROADS, box); x.result(); y and y.result()
    A = {x['route']: x for x in p.map(analyse, [(a.rlogs, r, box, a.all_roads, tri) for r in R], chunksize=1)}
  for r in R:
    if 'skip' in A[r]: say(f"left out {r}: {A[r]['skip']}")
  legs = [(n, [r for r in rs if 'skip' not in A[r]]) for n, rs in legs]; legs = [(n, rs) for n, rs in legs if rs]
  if not legs: sys.exit('nothing left to map')
  if not sum(A[r]['stats']['total']['s'] for _, rs in legs for r in rs): sys.exit('no highway driving in these routes: use --all-roads')
  if any('VOLT' not in A[r]['car'].upper() for _, rs in legs for r in rs): say('WARNING: not a Volt, so check that torque is in Nm and the pedal byte is right')
  return legs, A, box


def cmd_triage(a):
  """DIR/triage.json with the facts and a first guess for each disengagement, and DIR/triage_N.jpg to look at"""
  from PIL import Image, ImageDraw, ImageFont
  T0 = time.time(); say = lambda *x: print(f'[{time.time() - T0:4.0f}s]', *x, flush=True); os.makedirs(a.out, exist_ok=True); legs, A, _ = read_trip(a, say); ff = ffmpeg()
  E = [(n, r, e) for n, rs in legs for r in rs for e in A[r]['events'] if e['kind'] == 'dis']; E = sorted(E, key=lambda q: q[2]['wall'])
  with Pool(min(12, os.cpu_count())) as p: p.map(frames, sorted({(a.videos, ff, r, c[0], q, c[1]) for _, r, e in E for (s, q), c in zip(STRIP, e['strip']) if c}), chunksize=1)
  fill(timelapse(a.out), ff, {(r, c[0], q, c[1]) for _, r, e in E for (s, q), c in zip(STRIP, e['strip']) if c})
  out = []; font = ImageFont.load_default(17); W, H = 330, 187; per = 7
  for g in range(0, len(E), per):
    S = Image.new('RGB', (W * len(STRIP), (H + 50) * len(E[g:g + per])), 'white'); d = ImageDraw.Draw(S)
    for k, (n, r, e) in enumerate(E[g:g + per]):
      y = k * (H + 50); q = e['triage']; F = q['facts']; d.text((4, y + 2), f"#{g + k + 1}  {q['key']}  {n.split(':')[0]} {datetime.fromtimestamp(e['wall'], ZoneInfo(a.tz)):%-I:%M:%S %p}  {'+'.join(e['why']) or e['evs']}  guess: {q['guess']}  {F['mph']} mph, slowest {F['slowest_mph']}, manual {F['manual_s']} s", fill='black', font=font)
      d.text((4, y + 23), f"exit in {F['leaves_highway_after_s']} s  signal {F['signal'] or '-'}  crossings {F['lane_crossings'] or '-'}  torque {F['driver_torque_peak']}  brake {F['hardest_braking']}  lead {F['lead']}  set {F['set_mph']}  {F['alerts']}"[:210], fill=(80, 80, 80), font=font)
      for j, ((s, c), fr) in enumerate(zip(STRIP, e['strip'])):
        f = shot(r, fr, c)
        if f: S.paste(Image.open(f).resize((W - 4, H - 2)), (j * W, y + 46)); d.text((j * W + 6, y + 48), f"{s:+d} s{' wide' if c == 1 else ''}", fill='yellow', font=font)
    S.save(f'{a.out}/triage_{g // per + 1}.jpg', quality=88)
  import talk
  W = {r: talk.words(r) for r in {r for _, r, _ in E}}; heard = lambda r, t: ' '.join(x for b, _, x in W[r] if t - 10 < b < t + 8)
  for i, (n, r, e) in enumerate(E): q = e['triage']; out.append(dict(key=q['key'], heard=heard(r, e['t']), n=i + 1, leg=n, clock=datetime.fromtimestamp(e['wall'], ZoneInfo(a.tz)).strftime('%-I:%M:%S %p'), how=e['why'] or e['evs'], facts=q['facts'], guess=q['guess'], label=q['label'], note=q['note'], reviewed=q['reviewed'], **(dict(cause=q['cause']) if q['cause'] else {})))
  json.dump(out, open(f'{a.out}/triage.json', 'w'), indent=1); say(f"{len(out)} disengagements, {sum(not q['reviewed'] for q in out)} to review: look at {a.out}/triage_*.jpg, then set label ({', '.join(LABELS)}), note and reviewed in {a.out}/triage.json")
  for q in out: print(json.dumps({k: q[k] for k in ('n', 'key', 'clock', 'how', 'guess', 'heard', 'facts')}))


def audio(a):
  """one segment's cabin audio -> npz of 16 kHz mono int16 and the log time it starts"""
  rlogs, r, s = a; f = f'{CACHE}/audio/{r}--{s}.npz'
  if os.path.exists(f): return
  from openpilot.tools.lib.logreader import LogReader
  T, X, rate = [], [], 16000
  for m in LogReader(sorted(glob.glob(f'{rlogs}/{r}--{s}/rlog*'))[0]):
    if m.which() == 'rawAudioData': T.append(m.logMonoTime * 1e-9); X.append(np.frombuffer(m.rawAudioData.data, np.int16)); rate = m.rawAudioData.sampleRate
  np.savez(f + '.tmp.npz', t0=T[0] - len(X[0]) / rate if X else 0., x=np.concatenate(X) if X else np.zeros(0, np.int16), rate=rate); os.replace(f + '.tmp.npz', f)


def cmd_talk(a):
  """cabin audio to words, speakers and sound types, all on this computer; then DIR/voices.json, one row per voice, to review"""
  import talk
  T0 = time.time(); say = lambda *x: print(f'[{time.time() - T0:4.0f}s]', *x, flush=True); os.makedirs(a.out, exist_ok=True); os.makedirs(f'{CACHE}/audio', exist_ok=True); legs, A, _ = every_drive(a, say) if a.drives else read_trip(a, say); R = [r for _, rs in legs for r in rs]
  with Pool(min(12, os.cpu_count())) as p: list(p.imap_unordered(audio, [(a.rlogs, r, s) for r in R for s in segments(a.rlogs, r)], chunksize=2))
  R = [r for r in R if any(len(np.load(f)['x']) for f in glob.glob(f'{CACHE}/audio/{r}--*.npz'))]
  if not R: sys.exit('no cabin audio in these routes (the RecordAudio setting was off)')
  py = f'{CACHE}/asr/venv/bin/python'
  if not os.path.exists(py):
    say('installing the transcriber (once)'); uv = shutil.which('uv') or os.path.expanduser('~/.local/bin/uv'); subprocess.run([uv, 'venv', '-q', '--python', '3.12', f'{CACHE}/asr/venv'], check=True)
    subprocess.run([uv, 'pip', 'install', '-q', '--python', py, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.16.0', 'torchaudio==2.11.1'], check=True); subprocess.run([uv, 'pip', 'install', '-q', '--python', py, 'transcribe-cpp==0.6.0', 'onnxruntime==1.32.0', 'huggingface_hub==2.8.0', 'numpy==2.5.5'], check=True)
  for step in ('transcribe', 'voices'): say(step); subprocess.run(['nice', '-n', '10', py, '-u', '-W', 'ignore', f'{HERE}/{step}.py', *R], check=True, stderr=subprocess.DEVNULL)
  f = f'{a.out}/voices.json'; old = json.load(open(f)) if os.path.exists(f) else []; clock = lambda r, t: datetime.fromtimestamp(t + A[r]['clock'], ZoneInfo(a.tz)).strftime('%-m/%-d %-I:%M:%S %p')
  Q = [q for q in map(talk.read, R) if q]; V = talk.survey(Q, clock, old); json.dump(V, open(f, 'w'), indent=1); todo = sum(not v['reviewed'] for v in V)
  if todo:
    say(f'{len(V)} voices, {todo} to review: set kind (person, music, spoken), name and reviewed in {f}, then run talk again')
    for v in V: print(json.dumps({k: x for k, x in v.items() if k != 'sample'})); [print('    ', x) for x in v['sample']]
    return
  g = f'{a.out}/doubtful.json'; done = {d['at']: d for d in json.load(open(g)) if d['reviewed']} if os.path.exists(g) else {}; at = {id(p): (q, n) for q in Q for n, p in enumerate(q)}; out = []
  for p in talk.settle(Q, V):
    q, n = at[id(p)]; k = talk.key(p); x = 'playing' if isinstance(p['k'], int) else 'talk'; out.append(dict(at=k, clock=clock(p['r'], p['a']), who=p['who'], likeness=round(p['m'], 2), before=q[n - 1]['x'][-60:] if n else '', words=p['x'], after=q[n + 1]['x'][:60] if n + 1 < len(q) else '', guess=x, say=done.get(k, {}).get('say', x), reviewed=k in done))
  have = {d['at'] for d in out}; out += [d for k, d in done.items() if k not in have]  # what was read once stays settled
  json.dump(out, open(g, 'w'), indent=1); say(f"{sum(not d['reviewed'] for d in out)} of {len(out)} doubtful phrases to review: talk or playing? Set say and reviewed in {g}")
  for i, d in enumerate(out): d['reviewed'] or print(f"{i} {d['guess']} {d['who']} {d['likeness']} | {d['before']} >> {d['words']} << {d['after']}")
  if a.drives:  # a transcript on its own: no report to go with it
    fmt = lambda w, f: datetime.fromtimestamp(w, ZoneInfo(a.tz)).strftime(f); C = conversation(a, legs, A, say); L = []
    for (n, (r,)), q in zip(legs, C): L.append(dict(name=n, slug=f'drive-{r.split("--")[0].lstrip("0")}', talk=q, events=[], audio=r in R, day=fmt(A[r]['start'], '%A, %B %-d'), date=fmt(A[r]['start'], '%B %-d, %Y'), when=f"{fmt(A[r]['start'], '%-I:%M %p')} to {fmt(A[r]['end'], '%-I:%M %p')}", start=A[r]['start'], end=A[r]['end']))
    wave_page(a, dict(trip=a.title, allroads=True, drives=1, legs=L), say)


def conversation(a, legs, A, say):
  """what was said on each leg, from the reviewed voices.json and doubtful.json"""
  import talk
  f = f'{a.out}/voices.json'; V = json.load(open(f)); g = f'{a.out}/doubtful.json'; B = json.load(open(g)) if os.path.exists(g) else []; names, C = talk.conversation([q for q in (talk.read(r) for _, rs in legs for r in rs) if q], V, {d['at']: d['say'] for d in B if d['reviewed']})
  if any(not d['reviewed'] for d in B): say(f"WARNING: {sum(not d['reviewed'] for d in B)} doubtful phrases not reviewed, so some lyrics may show as talk, or the reverse")
  if any(not v['reviewed'] for v in V): say(f'WARNING: voices not reviewed, so who is a person in the car is a guess: {f}')
  fmt = lambda w, f: datetime.fromtimestamp(w, ZoneInfo(a.tz)).strftime(f); hmsw = lambda rs: '%-I:%M:%S %p' if len({fmt(A[r]['start'], '%j') for r in rs}) < 2 else '%b %-d, %-I:%M:%S %p'
  out = [dict(v=names, l=[[round(b + A[r]['clock'], 1), round(e + A[r]['clock'], 1), k, x, fmt(b + A[r]['clock'], hmsw(rs))] for r in rs for b, e, k, x in C.get(r, [])]) for _, rs in legs]
  say(f"conversation: {sum(q[2] >= 0 for l in out for q in l['l'])} lines by {', '.join(names) or 'nobody'}; {sum(q[2] < 0 for l in out for q in l['l'])} stretches of music, audiobook or radio collapsed"); return out


def wave_page(a, W, say):
  html = open(f'{HERE}/template.html').read(); line = lambda p: next(x for x in html.split('\n') if x.startswith(p)); w = open(f'{HERE}/wave.html').read(); wave = f'{a.out}/wave.html'
  for k, v in (('/*STYLE*/', '\n'.join(map(line, (':root', '*{box', 'main{')))), ('/*SHARED*/', '\n'.join(map(line, ('const NS=', 'const el=', 'const level=', 'const color=', 'const dur=', 'const title=')))), ('/*DATA*/', json.dumps(W, separators=(',', ':')).replace('</', '<\\/'))): assert w.count(k) == 1, k; w = w.replace(k, v)
  open(wave, 'w').write(w); say(f'wrote {wave} ({len(w) / 1e3:.0f} kB)')


def every_drive(a, say):
  """for talk --drives: each drive is a leg of its own, manual and city drives included, with only its clock and the towns it joins"""
  R = [find_route(a.rlogs, r.strip()) for r in a.drives.split(',')]; os.makedirs(f'{CACHE}/ends', exist_ok=True); os.makedirs(f'{CACHE}/seg', exist_ok=True); S = {r: segments(a.rlogs, r) for r in R}; few = {r: sorted({*s[:3], *s[-2:]}) for r, s in S.items()}
  with Pool(min(12, os.cpu_count())) as p: list(p.imap_unordered(extract, [(a.rlogs, r, s) for r in R for s in few[r]], chunksize=1)); X = dict(zip(R, p.map(ends, [(a.rlogs, r) for r in R], chunksize=1)))
  P = [f for x in X.values() for f in x[2] if f]; T = towns((min(p[1] for p in P), min(p[2] for p in P), max(p[1] for p in P), max(p[2] for p in P)), 'city|town|village') if P else []; fmt = lambda w, f: datetime.fromtimestamp(w, ZoneInfo(a.tz)).strftime(f); legs, A = [], {}
  town = lambda f: min(((math.hypot((c['lat'] - f[1]) * 69, (c['lon'] - f[2]) * 57), c['n']) for c in T), default=(0, '?'))[1]
  for r in R:
    G = [g for g in (np.load(f'{CACHE}/seg/{r}--{s}.v3.npz')['gps'] for s in few[r]) if len(g)]
    if not G: say(f'left out {r}: no GPS time, so no clock'); continue
    G = np.concatenate(G); A[r] = dict(clock=float(np.median(G[:, 5] - G[:, 0])), start=float(G[0, 5]), end=float(G[-1, 5]), drive=1); f, g = X[r][2]; u, v = (town(f), town(g)) if f else ('?', '?'); legs.append((f"{fmt(A[r]['start'], '%A, %B %-d')}: {u if u == v else f'{u} to {v}'}", [r]))
  say(f'{len(legs)} drives'); return legs, A, None


def cmd_build(a):
  from PIL import Image
  T0 = time.time(); say = lambda *x: print(f'[{time.time() - T0:4.0f}s]', *x, flush=True); legs, A, box = read_trip(a, say); nproc = min(16, os.cpu_count())
  # base zoom: the route 3500-7000 px across
  P = {n: np.concatenate([np.c_[A[r]['lat'], A[r]['lon']] for r in rs]) for n, rs in legs}; allp = np.concatenate(list(P.values())); lon2 = lambda z, x: (x + 180) / 360 * 2 ** z; lat2 = lambda z, y: (1 - np.arcsinh(np.tan(np.radians(y))) / np.pi) / 2 * 2 ** z
  span = max(np.ptp(lon2(0, allp[:, 1])), np.ptp(lat2(0, allp[:, 0])) * 1.37) * 256; z = int(np.clip(math.floor(math.log2(7000 / span)), 9, 14))
  wide = lambda lo, hi, n: list(range(int(lo) // n * n, (int(hi) // n + 1) * n))
  xy = lambda la, lo: np.stack([lon2(z, np.asarray(lo)) * 256 - ox, lat2(z, np.asarray(la)) * 256 - oy], -1); ox = oy = 0.0
  Q = xy(allp[:, 0], allp[:, 1]); lo, hi = Q.min(0), Q.max(0); fit = lambda lo, hi: min((POSTER[0] - 230) / (hi[0] - lo[0]), (POSTER[1] - 230) / (hi[1] - lo[1])); c, s = (lo + hi) / 2, fit(lo, hi)
  xs, ys = wide((c[0] - POSTER[0] / s * .56) / 256, (c[0] + POSTER[0] / s * .56) / 256, 2), wide((c[1] - POSTER[1] / s * .56) / 256, (c[1] + POSTER[1] / s * .56) / 256, 2); ox, oy = xs[0] * 256., ys[0] * 256.
  path = lambda la, lo, la1, lo1: [[round(float(u), 2), round(float(v), 2)] for u, v in rdp(xy(np.r_[la, la1], np.r_[lo, lo1]), .08)]
  near = lambda T: [c for c in T if np.hypot((allp[:, 0] - c['lat']) * 69, (allp[:, 1] - c['lon']) * 57).min() < 4]; T = near(towns(box)); small = near(towns(box, 'village|hamlet')); T = T if len(T) >= 5 else T + [c for c in small if c['pop'] > 500][:8]
  for c in T + [c for c in small if c not in T]: c['x'], c['y'] = [round(float(q), 1) for q in xy(c['lat'], c['lon'])]
  tz = ZoneInfo(a.tz); fmt = lambda w, f: datetime.fromtimestamp(w, tz).strftime(f); D = dict(z=z, size=[len(xs) * 256, len(ys) * 256], allroads=a.all_roads, title=a.title, missing=a.missing, legs=[]); fine, want, gid, looks = set(), set(), 0, []
  import label; saved = json.load(open(f'{a.out}/overrides.json')) if os.path.exists(f'{a.out}/overrides.json') else {}; NAME = {k: {q['id']: q['name'] for q in C} for k, C in label.cats(saved).items()}
  for n, rs in legs:
    ev, na, lines, mile = [], [], [], 0.0; days = defaultdict(list); [days[fmt(A[r]['start'], '%B %-d, %Y')].append(A[r]) for r in rs]; hms = '%-I:%M:%S %p' if len(days) < 2 else '%b %-d, %-I:%M:%S %p'
    for r in rs:
      x = A[r]; lines += [dict(k=k, p=path(*q)) for k, *q in x['paths']]
      for u in [u for u in x['inputs'] if u['nav']]: na.append(dict(wall=u['wall'], clock=fmt(u['wall'], hms), kind=u['kind'], name=NAME[u['kind']].get(u['label'], u['label']), dur=round(u['dur'], 2), nms=round(u['driver_nms'], 2) if u['kind'] == 'steer' else None, dv=u['dv'], note='. '.join(q for q in (u['cause'], u['note']) if q)))
      for i, e in enumerate(x['events']):
        if e.get('nav'): na.append(dict(wall=e['wall'], clock=fmt(e['wall'], hms), kind='dis', name=NAME['dis'].get(e['triage']['label'], e['triage']['label']), dur=round(e['dur'], 1), nms=None, dv=None, note='. '.join(q for q in (e['triage']['cause'], e['triage']['note']) if q))); continue  # listed, but on no map and with no picture
        e['mile'] = round(mile + float(x['cum'][e['i']]), 1); e['x'], e['y'] = [round(float(q), 2) for q in xy(e['lat'], e['lon'])]; e['clock'] = fmt(e['wall'], hms)
        if e['kind'] == 'dis': e['label'], e['note'], e['tkey'], e['ok'] = e['triage']['label'], e['triage']['note'], e['triage']['key'], e['triage']['reviewed']; e.update(dict(ukey=e['tkey'], cause=e['triage']['cause']) if os.path.exists(f'{a.out}/overrides.json') else {})
        if i in x['epaths']: e['path'] = path(*x['epaths'][i])
        ev.append(e); want |= {(r, c[0], q, c[1]) for q, c in enumerate(e['cam']) if c}
        if e['kind'] == 'steer' and e['cam'][0]: looks.append((e, (a.rlogs, r, segments(a.rlogs, r), *e['cam'][0], e['t'], e['on'])))
      mile += float(x['cum'][-1])
    ev.sort(key=lambda e: e['wall'])
    for i, e in enumerate(ev): e['num'], e['id'] = i + 1, gid; gid += 1
    q = xy(P[n][:, 0], P[n][:, 1]); lo, hi = q.min(0), q.max(0); c, s = (lo + hi) / 2, fit(lo, hi); ins, names = place(ev, q, T, s, *c)
    def where(p):  # the nearest town, else village, else anything named
      d = lambda c: math.hypot((c['lat'] - p[0]) * 69, (c['lon'] - p[1]) * 57)
      for C, r in ((T, 4), ([c for c in small if c['k'] == 'village'], 5), (T + small, 1e9)):
        if (c := min(C, key=d, default=None)) and d(c) < r: return c['n']
      return f'{p[0]:.2f}, {p[1]:.2f}'
    for i in ins:
      inside = [t for t in T if i['box'][0] <= t['x'] <= i['box'][2] and i['box'][1] <= t['y'] <= i['box'][3]]; mid = ((i['box'][0] + i['box'][2]) / 2, (i['box'][1] + i['box'][3]) / 2); cand = sorted(inside, key=lambda t: -t['pop'])[:2]
      i['name'] = ' and '.join(t['n'] for t in sorted(cand, key=lambda t: t['x'])) if inside else 'Near ' + where((math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (mid[1] + oy) / 256 / 2 ** z)))), (mid[0] + ox) / 256 / 2 ** z * 360 - 180))
      if i['k'] > 4.2: fine |= {(u, v) for u in range(int((i['box'][0] + ox) / 32) // 8, int((i['box'][2] + ox) / 32) // 8 + 1) for v in range(int((i['box'][1] + oy) / 32) // 8, int((i['box'][3] + oy) / 32) // 8 + 1)}
    X = [A[r] for r in rs]; add = lambda Q: {k: {f: sum(q[k][f] for q in Q) for f in Q[0][k]} for k in Q[0]}; st = add([x['stats'] for x in X]); st['choosing']['n'] = sum(len(x['ignored']) for x in X); na.sort(key=lambda e: e['wall'])
    apart = lambda S: dict(spans=[round(c['min'] * 60, 2) for c in S if c['min'] * 60 >= GAP], brief=[len(q := [c for c in S if c['min'] * 60 < GAP]), round(sum(c['min'] for c in q) * 60, 1)]); nv = dict(stats=add([x['nav']['stats'] for x in X]), **apart([c for x in X for c in x['nav']['spans']]), events=na)
    best = max((x['best'] for x in X if x['best']), key=lambda b: b['min'], default=None); best = best and dict(min=best['min'], start=fmt(best['start'], hms), end=fmt(best['end'], '%-I:%M:%S %p'), a=where(best['a']), b=where(best['b']))
    order = np.argsort([np.hypot(q[:, 0] - t['x'], q[:, 1] - t['y']).argmin() for t in names]) if names else []
    D['legs'].append(dict(name=n, slug=re.sub(r'\W+', '_', n.split(':')[0].lower()).strip('_'), routes=[r.split('--')[0].lstrip('0') for r in rs], **apart([c for x in X for c in x['spans']]), nav=nv, date=(lambda q: q[0] if len(q) < 2 else f"{', '.join(x[:-6] for x in q[:-1])} and {q[-1]}")([fmt(v[0]['start'], '%A, %B %-d, %Y') for v in days.values()]), when='; '.join(f"{fmt(v[0]['start'], '%A, %B %-d, %Y' if len(days) < 2 else '%B %-d')}, {fmt(v[0]['start'], '%-I:%M %p')} to {fmt(v[-1]['end'], '%-I:%M %p')}" for v in days.values()), start=fmt(X[0]['start'], '%-I:%M %p'), end=fmt(X[-1]['end'], '%-I:%M %p'), stats=st, best=best, lines=lines, box=[float(v) for v in (*lo, *hi)], view=[float(c[0]), float(c[1]), float(s)],
      insets=[dict(name=f"{'ABC'[i]}  {v['name']}", box=v['box'], pos=v['pos']) for i, v in enumerate(ins)], cities=names, areas=[names[i]['n'] for i in order][:: max(1, math.ceil(len(names) / 7))],
      events=[{k: v for k, v in e.items() if k in ('id', 'num', 'kind', 'peak', 'side', 'dur', 'n', 'both', 'why', 'evs', 'reeng', 'label', 'note', 'cat', 'cnote', 'cause', 'ukey', 'mph', 'mile', 'clock', 'x', 'y', 'path', 'route', 'cam', 'wall', 'sp', 'eng', 'dv')} for e in ev]))
  f = f'{a.out}/voices.json'
  if os.path.exists(f):
    for l, q in zip(D['legs'], conversation(a, legs, A, say)): l['talk'] = q
  say(f'{gid} events; map zoom {z}'); todo = [e['triage']['key'] for r in A.values() for e in r.get('events', []) if e['kind'] == 'dis' and not e['triage']['reviewed']]
  D['reviewed'] = not todo
  if os.path.exists(f'{a.out}/overrides.json'):
    q = saved; D['inputs'] = label.table([u for _, rs in legs for r in rs for u in A[r]['inputs']], [{k: e['triage'][k] for k in ('label', 'reviewed', 'cause')} for _, rs in legs for r in rs for e in A[r]['events'] if e['kind'] == 'dis'], q); n = D['inputs']['unreviewed']
    if n: say(f"WARNING: {n} of {D['inputs']['total']} driver inputs have no confirmed label, so those follow the automatic rules")
  if todo: say(f'WARNING: {len(todo)} disengagements not reviewed, so the totals rest on first guesses. Run triage first: {todo}')
  b64 = lambda b: 'data:image/jpeg;base64,' + base64.b64encode(b).decode()
  def jpg(im, q): b = io.BytesIO(); im.save(b, 'JPEG', quality=q, optimize=True); return b64(b.getvalue())
  ff = ffmpeg(); J = [(a.videos, ff, *w) for w in sorted(want)]
  def block(zz, u, v): n = 2 ** (zz - z); im, miss = tiles(zz, list(range(u * 8, u * 8 + 8)), list(range(v * 8, v * 8 + 8))); return dict(fine=int(zz > z + 2), x=u * 2048 / n - ox, y=v * 2048 / n - oy, w=2048 / n, h=2048 / n, src=jpg(im, 55))
  z2 = min(z + 2, 16); z3 = min(z + 3, 16); n2 = 2 ** (z2 - z); near2 = {(int((px + dx + ox) * n2 / 2048), int((py + dy + oy) * n2 / 2048)) for q in [xy(allp[:, 0], allp[:, 1])[::10]] for px, py in q for dx in (-60, 60) for dy in (-60, 60)}
  with ThreadPoolExecutor(6) as tp, Pool(min(12, nproc)) as p:  # frames decode in processes while the map tiles download
    fr = p.map_async(frames, J, chunksize=1); mv = p.map_async(view, [q for _, q in looks], chunksize=1); base = tp.submit(tiles, z, xs, ys); det = [tp.submit(block, z2, *k) for k in sorted(near2)] + ([tp.submit(block, z3, *k) for k in sorted(fine)] if z3 > z2 else []); fr.get(); V = {e['id']: v for (e, _), v in zip(looks, mv.get()) if v}; im, miss = base.result(); DET = [f.result() for f in det]
  fill(timelapse(a.out), ff, want)
  from PIL import ImageDraw, ImageFont; blank = io.BytesIO(); im0 = Image.new('RGB', (480, 272), (60, 64, 70)); ImageDraw.Draw(im0).text((240, 136), 'Video not available', fill=(190, 196, 204), font=ImageFont.load_default(24), anchor='mm'); im0.save(blank, 'JPEG'); D['lapse'] = D['novideo'] = 0; TH, FULL, nov = {}, [], 0; b64r = lambda f: base64.b64encode(open(f, 'rb').read()).decode()
  for l in D['legs']:
    for e in l['events']:
      got = [shot(e['route'], c, q) for q, c in enumerate(e.pop('cam'))]; nov += sum(not f for f in got); D['lapse'] += got[0].endswith('.lapse.webp'); D['novideo'] += not got[0]
      TH[e['id']] = b64(open(got[0][:-5] + '.small.jpg', 'rb').read() if got[0] else blank.getvalue()); FULL.append(f'<script type="application/json" id="full-{e["id"]}">{json.dumps([b64r(f) if f else "" for f in got])}</script>')
      if e['id'] in V: e['m'] = V[e['id']]
  say(f'path and lanes for {len(V)} of {len(looks)} steering overrides'); say(f'{3 * len(TH) - nov} full-resolution camera frames ({nov} missing), {len(DET)} detail map blocks')
  os.makedirs(a.out, exist_ok=True); html = open(f'{HERE}/template.html').read()
  if any('talk' in l for l in D['legs']):  # what was said goes to its own page; the main page neither holds nor mentions it
    wave_page(a, dict(trip=a.title.split(': ', 1)[-1], allroads=a.all_roads, legs=[dict(talk=l.pop('talk'), events=[{k: e.get(k) for k in ('num', 'kind', 'peak', 'side', 'why', 'evs', 'wall', 'clock')} for e in l['events']], **{k: l[k] for k in ('name', 'slug', 'date', 'when', 'start', 'end')}) for l in D['legs']]), say)
  for k, v in (('/*DET*/', json.dumps(DET)), ('/*DATA*/', json.dumps(D, separators=(',', ':'))), ('/*THUMBS*/', json.dumps(TH)), ('/*BASE*/', jpg(im, 52)), ('<!--FULL-->', '\n'.join(FULL))): assert html.count(k) == 1, k; html = html.replace(k, v)
  os.makedirs(a.out, exist_ok=True); page = os.path.abspath(f'{a.out}/trip_overrides.html'); open(page, 'w').write(html); say(f'wrote {page} ({len(html) / 1e6:.0f} MB)')
  shots(page, D, a.out, say); report(D, A, legs, a, say)


def shots(page, D, out, say):
  """the still maps, and the page's own check of its labels and pictures"""
  from PIL import Image, ImageChops
  sh = next(iter(sorted(glob.glob(os.path.expanduser('~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell'))) + [shutil.which(x) for x in ('chromium', 'google-chrome') if shutil.which(x)]), None)
  if not sh: say('WARNING: no headless Chromium, so no still maps: open the HTML instead'); return
  def one(i):
    l = D['legs'][i]; H = 2250 + 250 * math.ceil(len(l['events']) / 10); f = f"{out}/{l['slug']}_map"; base = [sh, '--no-sandbox', '--hide-scrollbars', '--virtual-time-budget=6000', f'--window-size=2600,{H}']
    subprocess.run([*base, f'--screenshot={f}.png', f'file://{page}?poster={i}'], capture_output=True, timeout=90); dom = subprocess.run([*base, '--dump-dom', f'file://{page}?poster={i}'], capture_output=True, text=True, timeout=90).stdout
    im = Image.open(f + '.png').convert('RGB'); b = ImageChops.difference(im, Image.new('RGB', im.size, 'white')).getbbox(); im.crop((0, 0, 2600, min(H, b[3] + 36))).save(f + '.jpg', quality=88); os.remove(f + '.png'); m = re.search(r'data-check="([^"]*)"', dom)
    return f"{f}.jpg: {m.group(1).replace('&quot;', chr(34)) if m else 'PAGE CHECK FAILED (script error?)'}"
  with ThreadPoolExecutor(3) as p: [say(x) for x in p.map(one, range(len(D['legs'])))]


def speed_control(L, *ks):
  """who changed the speed, in mph (delta-v): see st['dv'] in analyse(). Nothing for a car that keeps its own cruise control"""
  f = lambda q: sum(l['stats'][k][q] for l in L for k in ks); op, hu = f('op'), f('over') + f('man'); pc = lambda x: float(f'{100 * x / (op + hu):.3g}') if op + hu else None
  return {} if f('none') else dict(speed_control=dict(openpilot_mph=round(op), openpilot_pct=pc(op), driver_mph=round(hu), driver_pct=pc(hu), driver_throttle_overrides_mph=round(f('over'), 1), driver_manual_mph=round(f('man'), 1)))


def whole(L):
  """highway plus ramps and streets, moving: engaged and manual time, and who steered"""
  f = lambda k, *ks: sum(l['stats'][x][k] for l in L for x in ks); T = f('s', 'total', 'off_engaged', 'off_manual'); op, hu = (f(k, 'total', 'off_engaged', 'off_manual') for k in ('op', 'hu')); pc = lambda x, y: float(f'{100 * x / y:.3g}') if y else None
  part = lambda *ks: dict(seconds=round(f('s', *ks), 1), time_pct=pc(f('s', *ks), T))
  return dict(seconds=round(T, 1), engaged=part('engaged', 'off_engaged'), manual=part('manual', 'off_manual'), openpilot_nms=round(op), openpilot_nms_pct=pc(op, op + hu), driver_nms=round(hu), driver_nms_pct=pc(hu, op + hu), opposed_nms_in_neither=round(f('lost', 'total', 'off_engaged', 'off_manual')), **speed_control(L, 'dv', 'off_dv'))


def spread(L):
  """the intervals of 5 s or more behind the page's histograms: how many, and min, mean, median and max"""
  V = np.array([v for l in L for v in l['spans']]); f = lambda x, d: {k: round(float(g(x)), d) for k, g in (('min', np.min), ('mean', np.mean), ('median', np.median), ('max', np.max))} if len(x) else {}
  return dict(count=len(V), seconds=f(V, 1), shorter_than_5_s=sum(l['brief'][0] for l in L))


def with_navigation(L):
  """the same totals with navigation (lane changes, merges, exits) counted as driver input like any other"""
  N = [dict(l, **{k: l['nav'][k] for k in ('stats', 'spans', 'brief')}) for l in L]; f = lambda k, q: sum(l['stats'][k][q] for l in N); T, op, hu = f('total', 's'), f('total', 'op'), f('total', 'hu'); pc = lambda x, y: float(f'{100 * x / y:.3g}') if y else None
  n = lambda q: sum(e['kind'] == q for l in L for e in l['nav']['events']); own = lambda q: sum(e['kind'] == q for l in L for e in l['events'])
  return dict(navigation=dict(steering_inputs=n('steer'), throttle_inputs=n('gas'), disengagements=n('dis')), including_navigation=dict(minutes=round(T / 60, 1), manual=dict(seconds=round(f('manual', 's'), 1), time_pct=pc(f('manual', 's'), T)), no_override_min=round(f('clean', 's') / 60, 1), no_override_time_pct=pc(f('clean', 's'), T), openpilot_nms=round(op), openpilot_nms_pct=pc(op, op + hu), driver_nms=round(hu), driver_nms_pct=pc(hu, op + hu), **speed_control(N, 'dv'), steering_overrides=own('steer') + n('steer'), throttle_overrides=own('gas') + n('gas'), disengagements=own('dis') + n('dis'), entire_trip=whole(N), intervals_without_override=spread(N)))


def report(D, A, legs, a, say):
  def reason(c): n = D.get('inputs', {}).get('cats', {}).get('dis', {}).get(c, {}).get('name', ''); return n if n and n.lower() != LABELS.get(c) else LABELS.get(c, c)  # as renamed on the labeling page
  tot = lambda L, k, f: sum(l['stats'][k][f] for l in L); rows = [(l['name'], [l]) for l in D['legs']] + ([('Total', D['legs'])] if len(D['legs']) > 1 else []); S = []
  for n, L in rows:
    T, op, hu, raw = tot(L, 'total', 's'), tot(L, 'total', 'op'), tot(L, 'total', 'hu'), tot(L, 'total', 'raw'); k = lambda q: sum(e['kind'] == q for l in L for e in l['events']); pc = lambda x, y: round(100 * x / y, 1) if y else None; w, lab = defaultdict(int), defaultdict(int)
    for l in L:
      for e in l['events']:
        if e['kind'] == 'dis': w['+'.join(e['why']) or '+'.join(e['evs']) or 'system'] += 1; lab[reason(e['label'])] += 1
    S.append(dict(leg=n, minutes=round(T / 60, 1), no_override_min=round(tot(L, 'clean', 's') / 60, 1), no_override_time_pct=pc(tot(L, 'clean', 's'), T), longest_without_override=(lambda b: b and dict(minutes=round(b['min'], 1), when=f"{b['leg']} {b['start']} to {b['end']}", where=f"{b['a']} to {b['b']}"))(max((dict(l['best'], leg=l['name'].split(':')[0]) for l in L if l['best']), key=lambda b: b['min'], default=None)), manual=dict(seconds=round(tot(L, 'manual', 's'), 1), time_pct=float(f"{100 * tot(L, 'manual', 's') / T:.3g}") if T else None, lane_changes_and_exits_in_no_total=dict(seconds=round(tot(L, 'byhand', 's'), 1))), entire_trip=whole(L), intervals_without_override=spread(L), engaged_time_pct=pc(tot(L, 'engaged', 's'), T),
      openpilot_nms=round(op), openpilot_nms_pct=pc(op, op + hu), driver_nms=round(hu), driver_nms_pct=pc(hu, op + hu), opposed_nms_in_neither=round(tot(L, 'total', 'lost')), openpilot_pct_if_all_driver_torque_counted=pc(tot(L, 'total', 'op_all'), tot(L, 'total', 'op_all') + raw), **speed_control(L, 'dv'), steering_overrides=k('steer'), throttle_overrides=k('gas'), disengagements=k('dis'), disengagement_reasons=dict(lab), disengagement_controls=dict(w), **with_navigation(L), at_engagement_left_out=dict(steering_inputs=tot(L, 'starting', 'steer'), throttle_inputs=tot(L, 'starting', 'gas'), seconds=round(tot(L, 'starting', 's'), 1), openpilot_nms=round(tot(L, 'starting', 'op'), 1), driver_nms=round(tot(L, 'starting', 'hu'), 1)), openpilot_not_steering_left_out=dict(steering_inputs=tot(L, 'slow', 'n'), seconds=round(tot(L, 'slow', 's'), 1), driver_nms=round(tot(L, 'slow', 'hu')), openpilot_nms=round(tot(L, 'slow', 'op')), manual_at_7_mph_or_slower_driver_nms=round(tot(L, 'slowman', 'hu'))), **(dict(while_stopped_left_out=dict(steering_inputs=tot(L, 'stopped', 'steer'), throttle_inputs=tot(L, 'stopped', 'gas'))) if tot(L, 'stopped', 'steer') + tot(L, 'stopped', 'gas') else {}), lane_choosing_left_out=dict(presses=tot(L, 'choosing', 'n'), throttle_inputs=tot(L, 'lanegas', 'n'), throttle_seconds=round(tot(L, 'lanegas', 's'), 1), minutes=round(tot(L, 'choosing', 's') / 60, 1), by_hand_minutes_in_no_total=round(tot(L, 'byhand', 's') / 60, 1), openpilot_nms=round(tot(L, 'choosing', 'op')), driver_nms=round(tot(L, 'choosing', 'hu'))), off_highway_min=round(tot(L, 'offhwy', 's') / 60, 1)))
  WHY = {1: 'signal on or signalled lane change', 2: 'ended in another lane, no signal', 3: 'picked a side at a lane split', 4: 'run-up to an exit'}; ig = [dict(route=r, at_s=round(i['t']), clock=datetime.fromtimestamp(i['clock'], ZoneInfo(a.tz)).strftime('%-I:%M:%S %p'), peak_nm=round(i['peak'], 1), why=WHY[i['why']]) for _, rs in legs for r in rs for i in A[r]['ignored']]
  json.dump(dict(legs=S, routes={n: rs for n, rs in legs}, ignored_steering=ig, **(dict(driver_inputs=D['inputs']) if 'inputs' in D else {})), open(f'{a.out}/summary.json', 'w'), indent=1); print(json.dumps(S, indent=1)); print('ignored steering not covered by a signal:', json.dumps([i for i in ig if not i['why'].startswith('signal')]))


def cmd_label(a):
  """a page on this computer to label every driver input and disengagement, with clips; saves DIR/overrides.json and DIR/triage.json"""
  import label; label.serve(a, read_trip, ffmpeg(), CACHE)


if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
  for n, f in (('list', cmd_list), ('triage', cmd_triage), ('talk', cmd_talk), ('label', cmd_label), ('build', cmd_build)):
    p = sub.add_parser(n); p.set_defaults(f=f); p.add_argument('--rlogs', default=f'{DATA}/rlogs'); p.add_argument('--tz', default='America/Los_Angeles')
    if n == 'list': p.add_argument('--last', type=int, default=40, help='newest N routes')
    else: p.add_argument('--videos', default=f'{DATA}/videos'); p.add_argument('--leg', action='append', required=n != 'talk', help='"Name: from to=route,route"'); p.add_argument('--out', required=True); p.add_argument('--title', default='openpilot Autonomy Audit'); p.add_argument('--missing', action='append', default=[], help='a part of the trip with no logs, named on the page'); p.add_argument('--all-roads', action='store_true')
    if n == 'label': p.add_argument('--port', type=int, default=8765)
    if n == 'talk': p.add_argument('--drives', help='instead of --leg: route,route,... for a transcript page alone, one section per drive, manual ones included')
  a = ap.parse_args(); os.makedirs(f'{CACHE}/osm', exist_ok=True)
  if a.cmd == 'talk' and not (a.leg or a.drives): ap.error('talk needs --leg or --drives')
  a.f(a)
