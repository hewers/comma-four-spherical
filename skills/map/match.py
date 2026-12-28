"""Likeness of each voice in DIR/voices.json to the voices already named in another folder: match.py NAMED_DIR DIR"""
import json, os, sys; os.environ.setdefault('OPENBLAS_CORETYPE', 'NEOVERSEN1'); sys.path.insert(0, os.path.expanduser('~/.claude/skills/map')); import talk, numpy as np

def prints(d):
  V = json.load(open(f'{d}/voices.json')); rs = sorted({w.split('/')[0] for v in V for w in v['who']}); full = {f[:8]: f[:-6] for f in os.listdir(talk.CACHE + '/words')}; Q = [q for q in (talk.read(full[r]) for r in rs) if q]; vox, cen = talk.voices(Q); talk.assign(Q, vox, cen); return V, cen, Q
V0, C0, _ = prints(sys.argv[1]); V1, C1, Q1 = prints(sys.argv[2]); N0 = [(v['voice'], v['name']) for v in V0 if v['voice'] in C0]
print(' ' * 34 + ' '.join(f'{n[:11]:>11}' for _, n in N0))
for v in V1:
  if v['voice'] in C1: s = [float(C1[v['voice']] @ C0[i]) for i, _ in N0]; print(f"{v['voice']:2d} {v['minutes']:5.1f} min {v['phrases']:5d} phr music {v['music']:.2f}  " + ' '.join(f'{x:11.2f}' for x in s), ' best', N0[int(np.argmax(s))][1])
