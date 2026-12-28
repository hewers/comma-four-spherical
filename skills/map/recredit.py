"""Moves phrases between two similar voices that the speaker model mixed: recredit.py NAMED_DIR DIR NAME NAME [--write]
NAMED_DIR is a folder where the two are told apart well. Each phrase of either person in DIR goes to the one whose average voice print there it is
closer to; close calls stay, and phrases too short for a print follow a clear neighbor. --write adds the moves to DIR/doubtful.json, where `talk` and `build` read them."""
import json, os, sys
if 'sme' in (open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''): os.environ.setdefault('OPENBLAS_CORETYPE', 'NEOVERSEN1')  # OpenBLAS's SME code gets float32 products wrong here
sys.path.insert(0, os.path.expanduser('~/.claude/skills/map')); import talk, numpy as np

def load(d):
  V = json.load(open(f'{d}/voices.json')); f = f'{d}/doubtful.json'; B = json.load(open(f)) if os.path.exists(f) else []; full = {f[:8]: f[:-6] for f in os.listdir(talk.CACHE + '/words')}
  R = [q for q in (talk.read(full[r]) for r in sorted({w.split('/')[0] for v in V for w in v['who']})) if q]; talk.conversation(R, V, {b['at']: b['say'] for b in B if b['reviewed']}); return R, B

a = [x for x in sys.argv[1:] if x != '--write']; pair = a[2:4]; Q, _ = load(a[0]); R, B = load(a[1]); u = lambda p: p['e'] / np.linalg.norm(p['e']); cen = []
for n in pair:
  P = [u(p) for q in Q for p in q if p.get('k') == n and p['e'] is not None and p['b'] - p['a'] >= 1 and max(p['song'], p['book']) <= .15]; len(P) >= 50 or sys.exit(f'{n}: only {len(P)} clear phrases in {a[0]}'); m = np.mean(P, 0); cen.append(m / np.linalg.norm(m))
have = {b['at'] for b in B}; new = []; total = 0
for q in R:
  kid = sorted((p for p in q if p.get('k') in pair), key=lambda p: p['a']); total += len(kid); sure = {}
  for p in kid:
    if p['e'] is None: continue
    d, w = float(u(p) @ cen[1] - u(p) @ cen[0]), p['b'] - p['a']
    if w >= 1 and abs(d) > .05 or w >= .6 and abs(d) > .1: sure[id(p)] = pair[d > 0]
  for p in kid:
    who = sure.get(id(p))
    if who is None and (p['e'] is None or p['b'] - p['a'] < .6):
      gap, near = min(((max(y['a'] - p['b'], p['a'] - y['b']), sure[id(y)]) for y in kid if id(y) in sure and y['v'] == p['v']), default=(9, None)); who = near if gap < 1.5 else None
    if who and who != p['k'] and talk.key(p) not in have: new.append((p, who))
for x, y in (pair, pair[::-1]): print(f'{x} to {y}: {sum(p["k"] == x for p, _ in new)}')
print(f'{len(new)} of {total} phrases by {pair[0]} or {pair[1]}' + ('' if '--write' in sys.argv else '; nothing written without --write'))
if '--write' in sys.argv:
  B += [dict(at=talk.key(p), clock='', who=p['k'], likeness=None, before='', words=p['x'], after='', guess='talk', say=w, reviewed=True) for p, w in new]; json.dump(B, open(f'{a[1]}/doubtful.json', 'w'), indent=1)
