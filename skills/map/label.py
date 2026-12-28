"""Labels for every driver input: the categories, a first guess, and a page on this computer to confirm them with short clips.

A label is confirmed by a person (`reviewed`). Until then an input follows the automatic rules in trip_map.py, so a guess never changes
a total. DIR/overrides.json holds the labels and which categories count as an override; disengagements stay in DIR/triage.json.
"""
import json, os, re, subprocess, sys, threading
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote
from zoneinfo import ZoneInfo
import numpy as np

import feel

# category -> (name, counts as an override)
STEER = dict(override=('Steering correction', True), avoid=('Avoiding traffic or an obstacle', True), bump=('Handwheel bump', False), buttons=('Buttons', False), road=('Road bump', False), inertia=('Inertia', False), lane=('Lane change', False), select=('Lane selection', False),
             exit=('Highway exit', False), handover=('Engagement handover', False), stopped=('While stopped', False), other=('Other', True))
GAS = dict(override=('Speed increase', True), merge=('Merge acceleration', False), lane=('Lane change or pass', False), bump=('Accidental pedal press', False), handover=('Engagement handover', False),
           stopped=('While stopped', False), other=('Other', True))
DIS = dict(takeover=('Takeover', True), lane=('Lane change', False), exit=('Highway exit', False), speed=('Set speed change', True), fault=('Vehicle or system fault', True), other=('Other', True))
CATS = dict(steer=STEER, gas=GAS, dis=DIS)  # to start from: the page can rename, add and remove them, kept in DIR/overrides.json
CAMS = ('fcamera', 'ecamera', 'dcamera'); BEFORE, AFTER, LONG = 4., 3., 12.


NAV = re.compile(r'lane (change|selection)|merg|highway exit|on-?ramp', re.I)  # following the route: a group of its own, until openpilot navigates


def cats(saved=None):
  """kind -> [{id, name, counts, nav}], as edited on the page. For a disengagement, `counts` off leaves its manual time out, like a lane change.
  `nav` puts a category in Navigation: it does not count, and the report also gives every total with it included. A list from before there was
  such a group gets it by name"""
  saved = saved or {}; old = saved.get('counts') or {}
  K = {k: [dict(q) for q in saved['cats'][k]] if k in (saved.get('cats') or {}) else [dict(id=c, name=n, counts=bool(old.get(k, {}).get(c, y))) for c, (n, y) in C.items()] for k, C in CATS.items()}
  for q in (q for C in K.values() for q in C): q.setdefault('nav', bool(NAV.match(q['name']))); q['counts'] = q['counts'] and not q['nav']
  return K


def rules(saved=None): return {k: {q['id']: q['counts'] for q in C} for k, C in cats(saved).items()}
def navs(saved=None): return {k: {q['id'] for q in C if q['nav']} for k, C in cats(saved).items()}


def guess(u, why, joined):
  """why: lane_choice()'s reason. feel.py knows a button, a road bump and the wheel's own inertia; other brief light touches may be accidental, but the
  log cannot tell, so the clip has to"""
  if u.get('feel') and (k := feel.kind(u['feel'], u['auto'])): return k
  if u['auto'] in ('handover', 'stopped'): return u['auto']
  if u['kind'] == 'gas': return 'merge' if joined else 'lane' if u['auto'] == 'lane' else 'override'
  if u['auto'] == 'lane': return {3: 'select', 4: 'exit'}.get(why, 'lane')
  return 'bump' if u['dur'] < .35 and u['n'] == 1 and u['peak'] < .6 else 'override'


def follow(rows, K):
  """rows by key, for the inputs K = [(key, start, end)] of one route. When a rule changes, an input can start elsewhere or change group and so get
  a new key: what a person entered moves to the input it overlaps most, first of all one in the same group. Also returns new key -> keys it had"""
  rows, was, have = dict(rows), defaultdict(list), {k for k, *_ in K}; route = K[0][0].split('@')[0] if K else None; mine = lambda r: r.get('reviewed') or r.get('cause') or r.get('note')
  for k, r in list(rows.items()):
    if k in have or k.split('@')[0] != route or not mine(r) or k[-1:].isdigit(): continue
    a = float(k.split('@')[1][:-2]); b = r.get('end', a); C = [(n[-1] == k[-1], min(b, y) - max(a, x), -abs(x - a), n) for n, x, y in K if n[-2] == k[-2] and x <= b + .3 and y >= a - .3 and not mine(rows.get(n, {}))]
    if C: n = max(C)[-1]; rows[n] = dict(r, key=n); was[n].append(k)
  return rows, was


def table(U, dis, saved):
  """a row per confirmed category, then what nobody has reviewed yet, which must not pass for a category; and a row per cause.
  U: driver inputs; dis: disengagements as dict(label, reviewed, cause)"""
  C, R, why = cats(saved), [], defaultdict(list); rule = rules(saved); nav = navs(saved)['dis']; dis = [dict(d, kind='dis', counted=rule['dis'].get(d['label'], True), nav=d['label'] in nav, seconds=0., driver_nms=0., openpilot_nms=0.) for d in dis]
  for k in C:
    for c, name in [(q['id'], q['name']) for q in C[k]] + [(None, 'Not yet reviewed')]:
      q = [u for u in U + dis if u['kind'] == k and (u['label'] if u['reviewed'] else None) == c]
      if q: R.append(dict(kind=k, category=c or 'unreviewed', name=name, inputs=len(q), counted=sum(u['counted'] for u in q), navigation=sum(u['nav'] for u in q), seconds=round(sum(u['seconds'] for u in q), 1), driver_nms=round(sum(u['driver_nms'] for u in q), 1), openpilot_nms=round(sum(u['openpilot_nms'] for u in q), 1), **(dict(delta_v_mph=round(sum(u['dv'] for u in q), 1)) if k == 'gas' and all(u.get('dv') is not None for u in q) else {})))
  for u in U + dis: why[' '.join((u.get('cause') or '').split()).casefold()].append(u)
  row = lambda n, q: dict(cause=n, **{k: sum(u['counted'] and u['kind'] == k for u in q) for k in C}, navigation=sum(u['nav'] for u in q), not_counted=sum(not u['counted'] and not u['nav'] for u in q), driver_nms=round(sum(u['driver_nms'] for u in q if u['counted']), 1))
  spelled = lambda q: max((n := [' '.join(u['cause'].split()) for u in q]), key=n.count); cause = sorted((row(spelled(q), q) for w, q in why.items() if w), key=lambda r: (-(r['steer'] + r['gas'] + r['dis']), -r['navigation'] - r['not_counted'], r['cause'].casefold()))
  if cause and (q := [u for u in why[''] if u['counted']]): cause.append(row('No cause entered', q))
  return dict(total=len(U), unreviewed=sum(not u['reviewed'] for u in U), rows=R, causes=cause, cats={k: {q['id']: dict(name=q['name'], counts=q['counts'], nav=q['nav']) for q in C[k]} for k in C})


def lead_at(X, x):
  """speed (mph) and acceleration (m/s2) of the lead car at times x, NaN without one. X = [t, present, distance, speed, acceleration]. The sample
  where another car becomes the lead is NaN as well, so that a line breaks there instead of showing one car's speed jump"""
  if not len(X): return np.full((2, len(x)), np.nan)
  p = X[:, 1] > 0; new = np.r_[False, p[1:] & p[:-1] & ((abs(np.diff(X[:, 2])) > 5) | (abs(np.diff(X[:, 3])) > 1.5))]; g = np.cumsum(new); i = np.searchsorted(X[:, 0], x, 'right') - 1; j = np.maximum(i, 0)
  ok = (i >= 0) & p[j] & (x - X[j, 0] < .2); ok[1:] &= g[j[1:]] == g[j[:-1]]; return np.where(ok, np.array([X[j, 3] * 2.23694, X[j, 4]]), np.nan)


hundredths = lambda x: [None if np.isnan(v) else round(100 * float(v)) for v in x]


def speeds(o, s, f, i):
  """speed and acceleration of this car and the lead, and the pedal, ten times a second around the throttle input s:f; 0 s is sample i"""
  t = o['t']; T = t[i]; on, off = float(t[s] - T), float(t[min(f, len(t) - 1)] - T); a, b = np.floor(max(on, -20) - 4), np.ceil(min(off, 20) + 4); x = T + a + np.arange(round((b - a) * 10) + 1) / 10
  k = np.clip(np.searchsorted(t, x), 0, len(t) - 1); out = (x < t[0]) | (x > t[-1]); h = lambda y: hundredths(np.where(out, np.nan, y[k])); lv, la = lead_at(o['leads'], x)
  return dict(a=int(a), b=int(b), on=round(on, 2), off=round(off, 2), v=h(np.maximum(o['v'], 0) * 2.23694), acc=h(o['a']), lv=hundredths(lv), la=hundredths(la), pd=h(o['pedal'] / 2.54))


def look(o, u, route):
  """what the page shows for one input: which camera frames, and the torques, pedal and signals around it"""
  t = o['t']; T = t[u['i']]; a, b = t[u['s']] - BEFORE, min(t[min(u['f'], len(t) - 1)], t[u['s']] + LONG) + AFTER; clip = []
  for q in range(3):
    c = o['enc'][o['enc'][:, 3] == q]; c = c[(c[:, 0] >= a) & (c[:, 0] <= b)]; P = [(int(s), int(c[c[:, 1] == s, 2].min()), int(c[c[:, 1] == s, 2].max())) for s in np.unique(c[:, 1])]
    clip.append(dict(parts=P, t0=round(float(c[0, 0] - T), 2) if len(c) else 0))
  i = np.arange(*np.searchsorted(t, [a, b]), max(1, round(.05 / np.median(np.diff(t[:2000]))))); r = lambda x, d=2: np.round(x[i].astype(float), d).tolist(); lv, la = lead_at(o['leads'], t[i]); q = lambda x, d: [None if np.isnan(v) else round(float(v), d) for v in x]
  return dict(key=u['key'], route=route, clip=clip, a=round(float(a - T), 2), b=round(float(b - T), 2), s=round(float(t[u['s']] - T), 2), f=round(float(t[min(u['f'], len(t) - 1)] - T), 2), t=np.round(t[i] - T, 2).tolist(), driver=r(o['tq']), op=r(o['tq_eps']),
              pedal=r(o['pedal'] / 2.54, 0), regen=r(np.where(o['regen'] > 0, np.interp(np.maximum(o['v'], 0) * 2.23694, *REGEN) / FULL * 100, 0), 0), T=float(T), mph=r(np.maximum(o['v'], 0) * 2.23694, 1), acc=r(o['a']), lv=q(lv, 1), la=q(la, 2), press=[[round(max(p, a) - T, 2), round(min(e, b) - T, 2), n] for p, e, n in o.get('feel', {}).get('press', []) if e > a and p < b], en=o['en'][i].astype(int).tolist(), lat=o['steers'][i].astype(int).tolist(), left=(o['lbl'][i] > 0).astype(int).tolist(), right=(o['rbl'][i] > 0).astype(int).tolist())


# the regen paddle is only on or off in the log, so its force is what it does on its own: median deceleration by speed over 47 pulls, 135 s, without
# brake or accelerator, over four long drives. FULL is a dry-road full stop, about 0.9 g: an assumption, since these logs never brake harder than 4.2 m/s2
REGEN = (2, 6.5, 11, 16.5, 23.5, 37, 43.5, 50.5, 57, 63.5, 71.5), (.58, .61, .87, 1.40, 1.48, 1.48, 1.48, 1.35, 1.28, 1.24, 1.12); FULL = 9.  # mph, m/s2


def add_brake(cache, L):
  """puts `brake`, percent of the sensor's range, on every look, from trip_map.controls(); None where the log has none. A firm hold is about 40"""
  for k, l in L.items():
    X = np.concatenate([np.load(f"{cache}/ctl/{l['route']}--{s}.v4.npz")['brake'] for s in sorted({s for c in l['clip'] for s, _, _ in c['parts']})] or [np.zeros((0, 2))]); t = np.array(l['t']) + l.pop('T'); i = np.searchsorted(X[:, 0], t, 'right') - 1
    l['brake'] = [round(float(X[j, 1]) / 2.55) if j >= 0 and x - X[j, 0] < .5 else None for j, x in zip(i, t)]


def piece(src, a, b):
  """HEVC bytes covering frames a to b, from the keyframe at or before a; and how many frames come before a"""
  d = open(src, 'rb').read(); n, head, key, end = -1, [], None, len(d); N = [(m.start(), (m.group(1)[0] >> 1) & 63, m.group(2)[0] & 128) for m in re.finditer(rb'\x00\x00\x01(.).(.)', d, re.S)]
  for i, (at, kind, first) in enumerate(N):
    if kind in (32, 33, 34) and n < 0: head.append(d[at:N[i + 1][0]])
    if kind < 32 and first:
      n += 1
      if n > b: end = at; break
      if 16 <= kind <= 21 and n <= a: key = (at, n)
  return (b''.join(head) + d[key[0]:end], a - key[1]) if key else (b'', 0)


def make_clip(ff, videos, cache, L, q):
  """path of the clip, or None when the camera file is not on this computer (yet)"""
  P = L['clip'][q]['parts']; out = f"{cache}/clips/{L['route']}--{L['key']}.{CAMS[q]}.{P[0][0]}-{P[0][1]}-{P[-1][2]}.webm" if P else ''
  if not P or os.path.exists(out): return out or None
  F = [f"{videos}/{L['route']}--{s}/{CAMS[q]}.hevc" for s, _, _ in P]
  if not all(os.path.exists(f) for f in F): return None
  D = [piece(f, x, y) for f, (_, x, y) in zip(F, P)]; tmp = f'{out}.{threading.get_ident()}.webm'
  p = subprocess.run(['nice', '-n', '5', ff, '-v', 'error', '-y', '-threads', '2', '-f', 'hevc', '-i', '-', '-vf', f"select='gte(n,{D[0][1]})',setpts=N/20/TB,scale=960:-2", '-r', '20', '-an', '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-row-mt', '1', '-b:v', '0', '-crf', '36', '-g', '10', '-pix_fmt', 'yuv420p', tmp], input=b''.join(x for x, _ in D), capture_output=True)
  if p.returncode or not os.path.exists(tmp): return None
  os.replace(tmp, out); return out


def write(f, x): json.dump(x, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f)


def serve(a, read_trip, ff, cache):
  say = lambda *x: print(*x, flush=True); os.makedirs(a.out, exist_ok=True); os.makedirs(f'{cache}/clips', exist_ok=True); fo, ft = f'{a.out}/overrides.json', f'{a.out}/triage.json'
  if not os.path.exists(ft): sys.exit(f'run triage first: {ft} is missing')
  old = json.load(open(fo)) if os.path.exists(fo) else {}; legs, A, _ = read_trip(a, say); X = [A[r] for _, rs in legs for r in rs]; U = [u for x in X for u in x['inputs']]; L = {l['key']: l for x in X for l in x['looks']}; add_brake(cache, L)
  clock = lambda w: datetime.fromtimestamp(w, ZoneInfo(a.tz)).strftime('%-I:%M:%S %p'); have = {k for u in U for k in (u['key'], *u['was'])}
  rows = [dict(key=u['key'], end=u['end'], kind=u['kind'], clock=clock(u['wall']), auto=u['auto'], guess=u['guess'], label=u['label'], cause=u['cause'], note=u['note'], reviewed=u['reviewed']) for u in sorted(U, key=lambda u: u['wall'])]
  rows += [r for r in old.get('rows', []) if r['key'] not in have and (r.get('reviewed') or r.get('cause') or r.get('note'))]  # never drop a label a person made
  O = dict(cats=cats(old), rows=rows); write(fo, O); tri = json.load(open(ft)); lock = threading.Lock(); state = dict(build='idle', log='')
  items = [dict(key=u['key'], kind=u['kind'], clock=clock(u['wall']), wall=u['wall'], auto=u['auto'], guess=u['guess'], peak=round(u['peak'], 2), side=u['side'], dur=round(u['dur'], 2), n=u['n'], mph=round(u['mph']), slow=u['slow'], why=u.get('why', ''), dv=u['dv']) for u in U]
  for x in X:
    for e in x['events']:
      if e['kind'] == 'dis': q = e['triage']; items.append(dict(key=q['key'], kind='dis', clock=clock(e['wall']), wall=e['wall'], auto='counted', guess=q['guess'], peak=0, side='', dur=round(e['dur'], 1), n=1, mph=round(e['mph']), how=e['why'] or e['evs'], facts=q['facts']))
  items.sort(key=lambda i: i['wall']); byk = {r['key']: r for r in rows}; byd = {d['key']: d for d in tri}
  for i in items:  # a disengagement that triage has not seen, as when a rule widens what counts as highway
    if i['kind'] == 'dis' and i['key'] not in byd: byd[i['key']] = d = dict(key=i['key'], clock=i['clock'], how=i['how'], guess=i['guess'], facts=i['facts'], label=i['guess'], note='', cause='', reviewed=False); tri.append(d)
  def current(): return dict(cats=O['cats'], counts=rules(O), labels={i['key']: {k: (byd if i['kind'] == 'dis' else byk)[i['key']].get(k) for k in ('label', 'cause', 'note', 'reviewed')} for i in items})
  def edit(q):
    """rename, add, remove or group one category: 'counts', 'nav' or neither; returns what is wrong, if anything. A category in use is removed only by moving what it holds"""
    C = O['cats'].get(q.get('kind')); op = q.get('op'); c = next((x for x in C or [] if x['id'] == q.get('id')), None); name = ' '.join(str(q.get('name') or '').split())[:60]; dis = q.get('kind') == 'dis'
    if C is None or op not in ('add', 'rename', 'group', 'remove') or (op != 'add' and c is None): return 'unknown category'
    if op in ('add', 'rename'):
      if not name: return 'A category needs a name'
      if any(x['name'].casefold() == name.casefold() and x is not c for x in C): return f'There is already a category named {name}'
      if op == 'rename': c['name'] = name
      else: n = max([int(x['id'][1:]) for x in C if re.fullmatch(r'c\d+', x['id'])] + [0]); C.append(dict(id=f'c{n + 1}', name=name, counts=q.get('group') == 'counts', nav=q.get('group') == 'nav'))
    elif op == 'group': c.update(counts=q.get('group') == 'counts', nav=q.get('group') == 'nav')
    else:
      use = [r for r in (tri if dis else [r for r in O['rows'] if r['kind'] == q['kind']]) if r['label'] == c['id']]; held = [r for r in use if dis or r.get('reviewed')]; to = q.get('to')
      if len(C) < 2: return 'At least one category has to stay'
      if held and (to == c['id'] or to not in {x['id'] for x in C}): return f'{len(held)} items are in this category: choose where they go'
      C.remove(c); ids = [x['id'] for x in C]
      for r in use: r['label'] = to if to in ids else 'other' if 'other' in ids else ids[0]
  def prefetch():
    import time
    todo = [(i['key'], q) for i in sorted(items, key=lambda i: i['auto'] != 'counted') for q in (2, 0)]
    while todo:
      todo = [(k, q) for k, q in todo if L[k]['clip'][q]['parts'] and not make_clip(ff, a.videos, cache, L[k], q)]; time.sleep(30)
  def build():
    state.update(build='running', log=''); cmd = [sys.executable, '-B', '-W', 'ignore', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trip_map.py'), 'build', '--rlogs', a.rlogs, '--tz', a.tz, '--videos', a.videos, '--out', a.out, '--title', a.title, *[x for l in a.leg for x in ('--leg', l)], *[x for m in a.missing for x in ('--missing', m)], *(['--all-roads'] if a.all_roads else [])]
    p = subprocess.run(cmd, capture_output=True, text=True); state.update(build='done' if not p.returncode else 'failed', log=(p.stdout if not p.returncode else p.stderr)[-1500:])
  page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'label.html')).read()
  boot = json.dumps(dict(title=a.title, items=items, looks=L, names={k: {c: n for c, (n, _) in C.items()} for k, C in CATS.items()})).replace('<', '\\u003c')
  hosts = {f'{h}:{a.port}' for h in ('localhost', '127.0.0.1')}

  class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def out(self, code, body, kind='application/json', **h):
      body = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode(); self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); [self.send_header(k.replace('_', '-'), v) for k, v in h.items()]; self.end_headers(); self.wfile.write(body)
    def do_HEAD(self): self.send_response(200 if self.headers.get('Host') in hosts and self.path == '/report' and os.path.exists(f'{a.out}/trip_overrides.html') else 404); self.send_header('Content-Length', '0'); self.end_headers()
    def do_GET(self):
      if self.headers.get('Host') not in hosts: return self.out(403, {})
      p = unquote(self.path.split('?')[0])
      if p == '/': return self.out(200, page.replace('/*BOOT*/', boot), 'text/html; charset=utf-8')
      if p == '/state': return self.out(200, dict(current(), build=state))
      if p == '/report': f = f'{a.out}/trip_overrides.html'; return self.out(200, open(f, 'rb').read(), 'text/html; charset=utf-8') if os.path.exists(f) else self.out(404, {})
      m = re.fullmatch(r'/clip/([^/]+)/([012])', p); l = L.get(m.group(1)) if m else None; f = l and make_clip(ff, a.videos, cache, l, int(m.group(2)))
      if not f: return self.out(404, {})
      d = open(f, 'rb').read(); r = re.match(r'bytes=(\d+)-(\d*)', self.headers.get('Range', ''))
      if not r: return self.out(200, d, 'video/webm', Accept_Ranges='bytes')
      x, y = int(r.group(1)), min(int(r.group(2) or len(d) - 1), len(d) - 1); self.out(206, d[x:y + 1], 'video/webm', Accept_Ranges='bytes', Content_Range=f'bytes {x}-{y}/{len(d)}')
    def do_POST(self):
      if self.headers.get('Host') not in hosts or self.headers.get('Content-Type') != 'application/json': return self.out(403, {})
      q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
      if self.path == '/build':
        with lock:
          if state['build'] != 'running': state['build'] = 'running'; threading.Thread(target=build, daemon=True).start()
        return self.out(200, state)
      if self.path == '/cats':
        with lock:
          bad = edit(q)
          if not bad: write(fo, O); write(ft, tri)
          return self.out(400 if bad else 200, dict(error=bad) if bad else current())
      if self.path != '/save': return self.out(404, {})
      with lock:
        for r in q.get('rows', []):
          kind = 'dis' if r['key'] in byd else byk[r['key']]['kind']
          if 'label' in r and r['label'] not in {x['id'] for x in O['cats'][kind]}: return self.out(400, dict(error='That category was removed: reload the page'))
        for r in q.get('rows', []):  # only what was sent changes
          x = byd.get(r['key']) or byk[r['key']]; x.update({k: r[k] for k in ('label',) if k in r}, **{k: ' '.join(str(r[k] or '').split()) for k in ('note', 'cause') if k in r}, **({'reviewed': bool(r['reviewed'])} if 'reviewed' in r else {}))
        write(fo, O); write(ft, tri)
      self.out(200, current())
  srv = ThreadingHTTPServer(('127.0.0.1', a.port), H); threading.Thread(target=prefetch, daemon=True).start(); say(f"{len(items)} to label ({sum(i['auto'] == 'counted' for i in items)} counted by the rules): http://localhost:{a.port}"); srv.serve_forever()
