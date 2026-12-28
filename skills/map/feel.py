"""What else puts torque on the handwheel sensor: a button, a jolt from the road, or the wheel's own inertia. For suggestions only.

The sensor sits between the motor and the wheel. With no hand on it, it reads just what it takes to turn the wheel itself:
  torque = -(J * angular acceleration) + damping + friction + imbalance,
so the work through it equals the change in the wheel's energy plus friction. This shows when the motor reverses, in corners, and when steering
comes back on at 7 mph. A hand adds torque this does not explain, and holding still does no work, so torque is compared first and work second.

Fitted on hands-off driving (J = 0.048 kg m2), it explains 45% of hands-off torque on another trip. Tested where the
truth is known: with a button pressed (a hand for certain) it explains 5% of a light touch (median), within 3 s of steering coming back on 55%.
With the button signal hidden, 13 of 52 certain touches were still called inertia (10) or a bump (3). So never let this decide a total by itself.
The buttons on the right of the wheel (up, down, left, right, select) are not on any bus the comma logs: a touch there has no button evidence. The
way the wheel turns does not give them away either: presses on the left turned it left 16 of 29 times."""
import numpy as np

WHEEL = (-.0484248, .0388178, -.0609940, -.1329332, -.0007749); SLIP, LAG, WIN = .01, -6, 25  # J, damping, friction, imbalance, offset; rad/s; 10 ms samples
JOLT = 0.29, .34, .38, .42, .47, .53, .60, .72, .80, .95, 1.23, 1.64, 2.0; RANK = 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 99  # m/s2 at random highway moments
BUMP, OWN, LIGHT, BRIEF = .85, .3, .35, 1.5  # m/s2, share of the torque explained, Nm, s
CRUISE = {2: '+ / resume', 3: '\u2212 / set', 5: 'cruise on/off', 6: 'cancel'}


def smooth(x, d=0):
  """least-squares quadratic over a quarter second, or its derivative"""
  z = np.arange(WIN) - WIN // 2; h = np.linalg.pinv(np.vander(z, 3, increasing=True))[d] * (1, 1, 2)[d] / .01 ** d; return np.convolve(np.pad(x, WIN // 2, 'edge'), h[::-1], 'valid')


def presses(B):
  """[start, end, name] of each press of a cruise, follow distance or LKA button. B = [t, byte 2, byte 5] of 0x1E1"""
  out = []
  if len(B) < 2: return out
  b2, b5 = B[:, 1].astype(int), B[:, 2].astype(int); c = (b5 >> 4) & 7
  for x, name in [(c == k, n) for k, n in CRUISE.items()] + [((b2 & 0x40) > 0, 'follow distance'), ((b2 & 0x80) > 0, 'LKA')]:
    d = np.diff(np.r_[0, x.astype(int), 0]); out += [(float(B[a, 0]), float(B[min(b, len(B) - 1), 0]), name) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
  return sorted(out)


def prepare(o, ang, acc, btn):
  """the free-wheel torque, the work and the road's jolts, every 10 ms from t[0]. ang = [t, degrees], acc = [log time, sensor time, x, y, z]"""
  t = o['t']; g = np.arange(t[0], t[-1], .01); n = len(g); R = dict(press=presses(btn), pred=None, jolt=None); box = np.ones(50) / 50
  if len(ang) > 1000 and n > 1000:
    a = np.radians(np.interp(g, ang[:, 0], ang[:, 1])); k = np.clip(np.arange(n) + LAG, 0, n - 1); w, al = smooth(a, 1)[k], smooth(a, 2)[k]; tq = np.interp(g, t, o['tq'])
    R.update(avg=np.convolve(tq, box, 'same'), pred=np.convolve(np.array([al, w, np.tanh(w / SLIP), np.sin(a[k]), np.ones(n)]).T @ np.array(WHEEL), box, 'same'), work=-10 * smooth(tq) * w)  # mJ per sample, positive when the column drives the wheel
  if len(acc) > 1000 and n > 1000:
    up = np.median(acc[:, 2:], 0); up /= np.linalg.norm(up); z = np.interp(g, acc[:, 1] + np.median(acc[:, 0] - acc[:, 1]), acc[:, 2:] @ up); z -= np.convolve(z, np.ones(100) / 100, 'same'); R['jolt'] = np.sqrt(np.convolve(z ** 2, np.ones(20) / 20, 'same'))
  return R


def evidence(o, s, f):
  """what speaks for each cause of the steering input s:f; times are in the log's own time"""
  R = o['feel']; t = o['t']; a, b = float(t[s] - t[0]), float(t[f - 1] - t[0]); e = dict(dur=b - a, press=[p for p in R['press'] if p[0] < t[f - 1] + .3 and p[1] > t[s] - .5], own=None, work=None, peak=None, jolt=None)
  if R['pred'] is not None:
    lo, hi = max(0, int((a - .25) * 100)), int((b + .25) * 100); x = R['avg'][lo:hi]
    if len(x): j = lo + int(np.argmax(abs(x))); e.update(peak=float(abs(R['avg'][j])), own=float(R['pred'][j] / R['avg'][j]), work=float(R['work'][max(0, lo - 15):hi + 15].sum()))
  if R['jolt'] is not None and len(x := R['jolt'][max(0, int((a - .5) * 100)):int((a + .2) * 100)]): e['jolt'] = float(x.max())
  return e


def kind(e, auto):
  """buttons, road or inertia, or None: then a hand, or no way to tell. Pressing a button is how one engages, so at an engagement only inertia counts"""
  if e['peak'] is None: return 'buttons' if e['press'] and auto == 'counted' else None
  small = e['peak'] < LIGHT and e['dur'] < BRIEF
  if auto == 'counted' and e['press'] and e['peak'] < .5: return 'buttons'
  if auto == 'counted' and small and (e['jolt'] or 0) >= BUMP: return 'road'
  if auto in ('counted', 'handover') and small and (e['own'] >= OWN or (e['own'] >= .2 and e['work'] >= 3)): return 'inertia'


def say(e, T):
  """the evidence in words, for the labeling page; T is the log time shown as 0 s"""
  sec = lambda x: f"{'\u2212' if round(x - T, 1) < 0 else ''}{abs(x - T):.1f}"; out = [f'{n} button {sec(a)} to {sec(b)} s' for a, b, n in e['press']] or ['no button in the log (right-side buttons are not logged)']
  if e['jolt'] is not None: r = float(np.interp(e['jolt'], JOLT, RANK)); out.append(f"road jolt {e['jolt']:.1f} m/s\u00b2, " + ('ordinary' if r < 70 else f"stronger than {'over 99' if e['jolt'] > JOLT[-1] else f'{r:.0f}'}% of highway moments"))
  if e['own'] is not None: out.append(f"the wheel's own inertia explains {max(0, min(100, round(100 * e['own'])))}% of the torque")
  return '; '.join(out)
