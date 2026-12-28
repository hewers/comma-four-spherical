"""Joins words, speaker turns, voice prints and sound types into lines of conversation; what is only playing in the car is set apart.

A voice belongs to a person in the car or to something playing (music, an audiobook, the radio). That is guessed here and settled by a
person or Claude in DIR/voices.json, like the triage of disengagements. Where there is singing, each phrase must also be
more like a person than like the singers; the close calls are listed in DIR/doubtful.json to settle by reading.
"""
import json, os
from collections import defaultdict
import numpy as np
CACHE = os.path.expanduser('~/.cache/trip-map'); MUSIC, SPOKEN = -1, -2; LOUD = .3  # music score from which lyrics are possible
SONG = ('Music', 'Musical instrument', 'Singing', 'Male singing', 'Female singing', 'Child singing', 'Song', 'Pop music', 'Rock music', 'Hip hop music', 'Rapping', 'Christmas music', 'Background music', 'Theme music')
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)

def words(r):
  f = f'{CACHE}/words/{r}.jsonl'; return sorted(w for l in open(f) for w in json.loads(l)['w']) if os.path.exists(f) else []

def phrases(W):
  """up to the end of a sentence or a pause: the unit that belongs to one voice, so stray words stay with their sentence"""
  P = []
  for w in W:
    if P and w[0] - P[-1][-1][1] < .6 and P[-1][-1][2][-1:] not in '.?!' and w[1] - P[-1][0][0] < 12: P[-1].append(w)
    else: P.append([w])
  return P

def read(r):
  """a route's phrases: a, b, x (words), s (speaker in this route, 0 none), e (voice print or None), song, book"""
  b = f'{CACHE}/voices/{r}'
  if not os.path.exists(b + '.emb.npz'): return None
  z = np.load(b + '.tags.npz'); k = list(z['kinds']); tt = z['t']; song = z['p'][:, [k.index(s) for s in SONG]].max(1); book = z['p'][:, k.index('Narration, monologue')]; m = np.load(b + '.emb.npz'); E = {round(float(t), 2): e.astype(np.float64) for t, e in zip(m['t0'], m['e'])}
  T = sorted(json.load(open(b + '.diar.json'))); A = np.array([t[0] for t in T]); far = max((t[1] - t[0] for t in T), default=0); out = []
  for p in phrases(words(r)):
    o = defaultdict(float)
    for a, b_, _ in p:
      c = defaultdict(lambda: -9.)
      for t0, t1, s, *_ in T[np.searchsorted(A, a - far - 1):np.searchsorted(A, b_ + 1)]: c[s] = max(c[s], min(b_, t1) - max(a, t0))
      for s, v in c.items(): o[s] += v if v > 0 else 1e-3 * (1 + v) if v > -.8 else 0  # inside a turn counts; close to one only breaks a tie
    a, e = p[0][0], p[-1][1]; i = np.searchsorted(tt, [a - 5, e + 5]); w = slice(i[0], max(i[1], i[0] + 1)); best = max(o, key=o.get) if o else 0
    out.append(dict(r=r, a=a, b=e, x=' '.join(q[2] for q in p), s=best if o and o[best] > 0 else 0, e=E.get(round(a, 2)), song=float(song[w].mean()) if len(song[w]) else 0., book=float(book[w].mean()) if len(book[w]) else 0.))
  return out

def join(E, w, th):
  """average-linkage merging of the per-route speakers by voice print; E rows are unit vectors, w seconds"""
  G = [[i] for i in range(len(E))]; C = np.asarray(E, np.float64) @ np.asarray(E, np.float64).T
  while len(G) > 1:
    b = max((np.average([[C[i, j] for j in h] for i in g]), x, y) for x, g in enumerate(G) for y, h in enumerate(G) if x < y)
    if b[0] < th: break
    G[b[1]] += G.pop(b[2])
  return sorted(G, key=lambda g: -sum(w[i] for i in g))

def halves(E):
  """two-way split of voice prints: which half each is in, and the two centres, larger half first"""
  rng, best = np.random.default_rng(0), None
  for _ in range(20):
    C = E[rng.choice(len(E), 2, replace=False)]
    for _ in range(40): g = np.argmax(E @ C.T, 1); C = np.array([unit(E[g == j].mean(0)) if (g == j).any() else C[j] for j in (0, 1)])
    fit = float((E * C[g]).sum())
    if best is None or fit > best[0]: best = fit, g, C
  _, g, C = best; return (g, C) if (g == 0).sum() * 2 >= len(g) else (1 - g, C[::-1])

def voices(R, th=.5):
  """one numbering of voices for the whole trip, longest talker first, and each voice's print from its music-free speech"""
  S = defaultdict(list); [S[(p['r'], p['s'])].append(p) for q in R for p in q if p['s'] and p['e'] is not None]; K, V, T = sorted(S), [], []
  for k in K:
    c = [p for p in S[k] if p['song'] < LOUD and p['b'] - p['a'] > 1.2]; c = c if len(c) >= 5 else S[k]; E = np.array([p['e'] for p in c]); m = unit(E.mean(0))
    for _ in range(3): keep = E @ m >= np.percentile(E @ m, 25); m = unit(E[keep].mean(0))  # leave out overlapped and mislabelled ones
    V.append(m); T.append(sum(p['b'] - p['a'] for p in S[k]))
  G = []  # a speaker heard almost only over music is a singer, and never merges with people
  only = [len(S[k]) >= 20 and sum(p['song'] < LOUD for p in S[k]) < .1 * len(S[k]) for k in K]
  for pool in (False, True): ix = [i for i, o in enumerate(only) if o == pool]; G += [[ix[i] for i in g] for g in join(np.array([V[i] for i in ix]), [T[i] for i in ix], th)] if ix else []
  G.sort(key=lambda g: -sum(T[i] for i in g)); mid = [unit(sum(V[i] * T[i] for i in g)) for g in G]; vox, cen = {}, {}
  for n, g in enumerate(G):
    # The speaker model can take two similar voices for one. Halves of one person's voice are alike (0.91);
    # those of two people were not (0.67).
    E = [p['e'] for i in g if not only[i] for p in S[K[i]] if p['song'] < LOUD and p['b'] - p['a'] > 1.5]; E = np.array([e for e in E if all(e @ mid[n] > e @ m for k, m in enumerate(mid) if k != n)]); new = [mid[n]]
    if len(E) >= 40: h, C = halves(E); new = list(C) if C[0] @ C[1] < .8 and min(np.bincount(h, minlength=2)) >= 20 else new
    ids = tuple(range(len(cen) + 1, len(cen) + 1 + len(new))); cen.update(zip(ids, new)); vox.update({K[i]: ids for i in g})
  return vox, cen  # vox: speaker turn -> its voice, or the two it was split into

def local(R, vox, least=120, only=()):
  """route -> the voices that may be heard there. One with under `least` s of talk in all is only heard in the drives it was found in: its
  print is too poor to claim lines elsewhere (a 40 s voice once took 330 words from other people on other drives)"""
  sec, home = defaultdict(float), defaultdict(set)
  for q in R:
    for p in q:
      for i in vox.get((p['r'], p['s']), ()): sec[i] += p['b'] - p['a']; home[i].add(p['r'])
  return lambda r, ids: np.array([(sec[i] >= least and i not in only) or r in home[i] for i in ids], bool)

def assign(R, vox, cen, only=()):
  """sets v (voice, 0 none) and fit (likeness to it) on every phrase: its speaker turn and its own voice print decide together"""
  ids = sorted(cen); M = np.array([cen[i] for i in ids]); num = np.array(ids); near = local(R, vox, only=only)
  for q in R:
    last = None; far = 0 if not q or not ids else np.where(near(q[0]['r'], ids), 0, -9)
    for p in q:
      own = vox.get((p['r'], p['s']), ()); gap = p['a'] - last['b'] if last else 99; stay = last['v'] if last and last['v'] in own else 0
      if p['e'] is None or not ids: p['v'], p['fit'] = (stay if stay and gap < 10 else own[0] if own else 0), (last['fit'] if stay and gap < 1.5 else None)
      else: c = M @ p['e']; k = int(np.argmax(c + far + .2 * np.isin(num, own) + .1 * (len(own) > 1 and gap < 2) * (num == stay))); p['v'], p['fit'] = ids[k], float(c[k])
      last = p

def lines(q, by, gap=1.2, most=25):
  L = []
  for p in q:
    l = L[-1] if L else None
    if l and l['k'] == by(p) and p['a'] - l['b'] < gap and not (p['b'] - l['a'] > most and l['x'][-1:] in '.?!'): l['b'] = max(p['b'], l['b']); l['x'] += ' ' + p['x']
    else: L.append(dict(a=p['a'], b=p['b'], x=p['x'], k=by(p)))
  return L

def survey(R, clock, old=()):
  """a row per voice for DIR/voices.json: how it talks, a first guess, and a few lines to judge by"""
  vox, cen = voices(R); assign(R, vox, cen); keep = {tuple(v['who']): v for v in old if v.get('reviewed')}; S = defaultdict(list); [S[p['v']].append(p) for q in R for p in q]; out = []
  for v in sorted(k for k in S if k):
    L = S[v]; d = np.array([p['b'] - p['a'] for p in L]); w = d / max(d.sum(), 1e-9); song, book = (float(sum(p[k] * x for p, x in zip(L, w))) for k in ('song', 'book')); quiet = [p for p in L if p['song'] < LOUD]; who = sorted(f'{r[:8]}/{s}' + ('' if len(n) == 1 else 'ab'[n.index(v)]) for (r, s), n in vox.items() if v in n)
    fit = [p['fit'] for p in L if p['fit'] is not None]; kind = 'spoken' if book > .15 else 'music' if song > .45 and len(quiet) < .1 * len(L) else 'person'; pick = sorted(quiet or L, key=lambda p: p['a'] - p['b'])[:4] + [L[i] for i in np.linspace(0, len(L) - 1, 4).astype(int)]
    row = dict(voice=v, who=who, minutes=round(float(d.sum()) / 60, 1), phrases=len(L), without_music=len(quiet), likeness=round(float(np.median(fit)), 2) if fit else None, music=round(song, 2), narration=round(book, 2), guess=kind, kind=kind, name='', reviewed=False, sample=[f"{clock(p['r'], p['a'])} {p['x'][:140]}" for p in pick]); k = keep.get(tuple(who)); row.update({f: k[f] for f in ('kind', 'name', 'reviewed', 'only') if f in k} if k else {}); out.append(row)
  return out

key = lambda p: f"{p['r'][:8]}@{p['a']:.2f}"

def settle(R, V):
  """sets k on every phrase: a person's name, MUSIC or SPOKEN; returns the ones in doubt.
  Over music a phrase is talk if no singing is near, or if it is more like a person than like the singers. Tuned on 334 phrases read by hand
  on one trip, where it agrees with 92%; a new trip may do worse, so read the close calls."""
  only = {v['voice'] for v in V if v.get('only')}; vox, cen = voices(R); assign(R, vox, cen, only); name = {v['voice']: v['name'] or f"Voice {v['voice']}" for v in V if v['kind'] == 'person' and v['voice'] in cen}; spoken = {v['voice'] for v in V if v['kind'] == 'spoken'}; ids = sorted(name); doubt = []
  M = np.array([cen[i] for i in ids]); N = np.array([cen[v['voice']] for v in V if v['kind'] == 'music' and v['voice'] in cen])
  near = local(R, vox, only=only)
  for q in R:
    far = 0 if not q or not ids else np.where(near(q[0]['r'], ids), 0, -9)
    for p in q: c = M @ p['e'] + far if p['e'] is not None and ids else None; p['i'] = None if c is None else ids[int(np.argmax(c))]; p['m'] = None if c is None or not len(N) else float(c.max() - (N @ p['e']).max()); p['sung'] = p['song'] >= LOUD and p['m'] is not None and p['m'] < -.1 and float((N @ p['e']).max()) > .6
    T = np.array([p['a'] for p in q if p['sung']])
    for p in q:
      loud, v, own = p['song'] >= LOUD, p['v'], p['e'] is not None; singing = loud and int(np.sum(np.abs(T - p['a']) < 60)) >= 3; p['who'] = name.get(v) or next((name[x] for x in vox.get((p['r'], p['s']), ()) if x in name), None) or name.get(p['i'])
      if v in spoken: p['k'] = SPOKEN
      elif not own: p['k'] = None if singing else p['who'] or SPOKEN  # too short for a voice print: as its neighbours
      elif not singing: p['k'] = name.get(v) or name.get(p['i']) or SPOKEN
      else: p['k'] = (name.get(v) or name.get(p['i'])) if p['m'] > .1 else MUSIC; -.15 < p['m'] < .3 and doubt.append(p)
    for n, p in enumerate(q):
      if p['k'] is None:
        c = [x for x in q[max(0, n - 3):n + 4] if x['k'] is not None and x['e'] is not None and x['a'] < p['b'] + 4 and x['b'] > p['a'] - 4]; same = [x for x in c if x['s'] == p['s']] or c
        p['nb'] = p['who'] if p['who'] and same and sum(not isinstance(x['k'], int) for x in same) * 2 >= len(same) else MUSIC
    for p in q: p['k'] = p.pop('nb', p['k'])
  return doubt

def conversation(R, V, said=None):
  """{route: [[start, end, person number or MUSIC / SPOKEN, words], ...]} and the names; said: reviewed {route@start: 'talk', 'playing' or the name of who said it}"""
  settle(R, V); names, out = [], {}; [names.append(n) for v in V if v['kind'] == 'person' and (n := v['name'] or f"Voice {v['voice']}") not in names]
  for q in R:
    for p in q:
      s = (said or {}).get(key(p))
      if s == 'playing' and not isinstance(p['k'], int): p['k'] = MUSIC if p['song'] >= LOUD else SPOKEN
      elif s == 'talk':
        p['k'] = p['who'] or 'Unidentified'; p['k'] in names or names.append(p['k'])
      elif s and s != 'playing': p['k'] = s; s in names or names.append(s)  # a person's name: they said it
    if not q: continue
    P = [[l['a'], l['b'], names.index(l['k']), l['x']] for l in lines(q, lambda p: p['k']) if not isinstance(l['k'], int)]; J = []
    for l in lines([p for p in q if isinstance(p['k'], int)], lambda p: p['k'], 60, 1e9): J.append([l['a'], l['b'], l['k'], l['x']])  # one collapsed stretch, even when people talk over it
    out[q[0]['r']] = sorted(P + J, key=lambda x: x[0])
  return names, out
