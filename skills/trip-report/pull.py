#!/usr/bin/env python3
"""Copies recordings off a comma device, proves every copy, and only when told to, clears them from the device.

  pull.py list ADDRESS                      what is on the device, by drive, and how much of it is already here
  pull.py pull ADDRESS [--routes 012,014]   copies rlog, then dcamera, fcamera, ecamera; after each kind compares sha256 on both sides
  pull.py clean ADDRESS [--routes ...]      what could be deleted; with --delete, deletes it

Logs go to DATA/rlogs/<route>--<segment>/, camera files to DATA/videos/<route>--<segment>/ (DATA: ~/op-data/data, or --data).
Nothing here is ever overwritten. `clean` hashes both sides again and offers only files whose copy here is identical; --drop
qlog,qcamera also offers kinds that were never copied. A segment being recorded (it has a .lock file) is left alone throughout.
"""
import argparse, os, re, shlex, shutil, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = '/data/media/0/realdata'; KINDS = ('rlog', 'dcamera', 'fcamera', 'ecamera'); LOGS = ('rlog', 'qlog')
SEG = re.compile(r'([0-9a-f]{8}--[0-9a-f]{10})--(\d+)'); NAME = re.compile(r'(rlog|qlog)(\.zst|\.bz2)?|[defq]camera\.(hevc|ts)')  # nothing else is touched
SSH = os.environ.get('PULL_SSH', 'ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new')
kind = lambda name: name.split('.')[0]; order = lambda p: (SEG.match(p).group(1), int(SEG.match(p).group(2)), p); gb = lambda n: f'{n / 1e9:.1f} GB' if n > 1e8 else f'{n / 1e6:.1f} MB'


def device(a, cmd, data=None):
  p = subprocess.run([*shlex.split(SSH), a.host, f'cd {shlex.quote(a.root)} && {cmd}'], input=data, capture_output=True, text=True)
  if p.returncode: sys.exit(f'{a.host}: {p.stderr.strip() or "no answer"}')
  return p.stdout


def inventory(a):
  """path -> (size, time) of each recording on the device, for the drives asked for; and the segments still being recorded"""
  D, busy = {}, set()
  for l in device(a, r"find . -mindepth 2 -maxdepth 2 -type f -printf '%P\t%s\t%T@\n'").splitlines():
    p, size, t = l.split('\t'); seg, name = p.split('/')
    if not SEG.fullmatch(seg) or (a.routes and SEG.fullmatch(seg).group(1).split('--')[0].lstrip('0') not in a.routes): continue
    if name.endswith('.lock'): busy.add(seg)
    elif NAME.fullmatch(name): D[p] = (int(size), float(t))
  return {p: v for p, v in D.items() if p.split('/')[0] not in busy}, busy


def here(a, p): return os.path.join(a.data, 'rlogs' if kind(p.split('/')[1]) in LOGS else 'videos', p)


def hashes(a, paths):
  """sha256 of the same files on the device and here, both read from disk now"""
  if not paths: return {}, {}
  def there():
    out = device(a, 'xargs -d "\\n" -P4 -n8 sha256sum --', '\n'.join(paths) + '\n'); return {p: h for h, p in (l.split(None, 1) for l in out.splitlines())}
  def mine():
    have = [p for p in paths if os.path.isfile(here(a, p))]; q = [have[i:i + 8] for i in range(0, len(have), 8)]
    one = lambda P: subprocess.run(['sha256sum', '--', *[here(a, p) for p in P]], capture_output=True, text=True, check=True).stdout.splitlines()
    with ThreadPoolExecutor(4) as t: return {p: l.split()[0].lstrip('\\') for P, L in zip(q, t.map(one, q)) for p, l in zip(P, L)}
  with ThreadPoolExecutor(2) as t: x, y = t.submit(there), t.submit(mine); return x.result(), y.result()


def cmd_list(a):
  D, busy = inventory(a); R = defaultdict(list)
  for p in D: R[SEG.match(p).group(1)].append(p)
  for r in sorted(R):
    P = R[r]; t = [D[p][1] for p in P]; k = defaultdict(lambda: [0, 0, 0])
    for p in P: q = k[kind(p.split('/')[1])]; q[0] += 1; q[1] += D[p][0]; q[2] += os.path.isfile(here(a, p)) and os.path.getsize(here(a, p)) == D[p][0]
    print(f"{r.split('--')[0].lstrip('0') or '0':>4}  {time.strftime('%a %b %d %H:%M', time.localtime(min(t)))} to {time.strftime('%H:%M', time.localtime(max(t)))}  {len({p.split('/')[0] for p in P})} segments  " + ', '.join(f'{n} {c} ({gb(s)}{", all here" if h == c else f", {h} here" if h else ""})' for n, (c, s, h) in sorted(k.items())))
  print(f'{gb(sum(v[0] for v in D.values()))} in {len(R)} drives' + (f'; still recording, left out: {", ".join(sorted(busy))}' if busy else ''))


def cmd_pull(a):
  D, busy = inventory(a); bad = 0
  if busy: print(f'still recording, left out: {", ".join(sorted(busy))}')
  todo = [p for p in D if kind(p.split('/')[1]) in a.kinds]; need = sum(D[p][0] for p in todo if not os.path.exists(here(a, p))); os.makedirs(a.data, exist_ok=True); free = shutil.disk_usage(a.data).free
  if need > free - 5e9: sys.exit(f'{gb(need)} to copy, but only {gb(free)} free here')
  for k in a.kinds:
    P = sorted((p for p in todo if kind(p.split('/')[1]) == k), key=order); new = [p for p in P if not os.path.exists(here(a, p))]
    if not P: print(f'{k}: none on the device'); continue
    dest = os.path.join(a.data, 'rlogs' if k in LOGS else 'videos'); os.makedirs(dest, exist_ok=True); t0 = time.time()
    def copy(P): return subprocess.run(['rsync', '-t', '--ignore-existing', '--partial-dir=.rsync-partial', '--timeout=60', '--files-from=-', '-e', SSH, f'{a.host}:{a.root}/', dest + '/'], input='\n'.join(P) + '\n', text=True, stderr=subprocess.PIPE).stderr.strip()
    for n in range(5):  # four at a time; what an attempt leaves out, the next one resumes
      left = [p for p in new if not os.path.exists(here(a, p))]
      if not left: break
      if n: print(f'{k}: {len(left)} files left, trying again', flush=True); time.sleep(a.wait)
      with ThreadPoolExecutor(4) as t: said = [e.splitlines()[0] for e in t.map(copy, [left[i::4] for i in range(min(4, len(left)))]) if e]
      if said: print(f'{k}: {said[0]}', flush=True)
    x, y = hashes(a, P); wrong = [p for p in P if x.get(p) != y.get(p) or p not in x]; bad += len(wrong)
    print(f'{k}: {len(new)} copied in {time.time() - t0:.0f} s, {len(P) - len(new)} were here; {len(P) - len(wrong)} of {len(P)} identical by sha256' + (', NOT: ' + ', '.join(wrong[:8]) + (' ...' if len(wrong) > 8 else '') if wrong else ''), flush=True)
  sys.exit(f'{bad} files are missing or differ: do not clean the device' if bad else 0)


def cmd_clean(a):
  D, busy = inventory(a); drop = {p for p in D if kind(p.split('/')[1]) in a.drop}; rest = sorted(set(D) - drop, key=order); x, y = hashes(a, [p for p in rest if os.path.isfile(here(a, p))]); same = [p for p in rest if p in x and x[p] == y.get(p)]; keep = [p for p in rest if p not in set(same)]
  gone = sorted([*same, *drop], key=order); size = sum(D[p][0] for p in gone)
  print(f'{len(same)} files are identical here' + (f', {len(drop)} ({", ".join(a.drop)}) are not copied but were named in --drop' if drop else '') + f': {gb(size)}')
  if keep: print(f'{len(keep)} stay on the device, with no identical copy here: ' + ', '.join(keep[:8]) + (' ...' if len(keep) > 8 else ''))
  if busy: print(f'still recording, left alone: {", ".join(sorted(busy))}')
  if not a.delete: print('nothing deleted; add --delete to delete these from the device'); return
  if gone: device(a, 'xargs -d "\\n" rm -f --', '\n'.join(gone) + '\n'); device(a, 'xargs -d "\\n" rmdir --ignore-fail-on-non-empty --', '\n'.join(sorted({p.split('/')[0] for p in gone})) + '\n')
  left = set(inventory(a)[0]) & set(gone); print(f'deleted {len(gone) - len(left)} of {len(gone)} files from the device'); sys.exit(1 if left else 0)


if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(required=True); names = lambda s: [q for q in s.replace(' ', '').split(',') if q]
  for n, f in (('list', cmd_list), ('pull', cmd_pull), ('clean', cmd_clean)):
    p = sub.add_parser(n); p.set_defaults(f=f); p.add_argument('address', help='the device, such as 192.168.1.20'); p.add_argument('--routes', type=lambda s: [q.lstrip('0') for q in names(s)], default=[], help='drive numbers, such as 012,014 (default: all)'); p.add_argument('--data', default=os.path.expanduser('~/op-data/data')); p.add_argument('--root', default=ROOT, help=argparse.SUPPRESS)
    if n == 'pull': p.add_argument('--kinds', type=names, default=list(KINDS), help='in this order (default: rlog,dcamera,fcamera,ecamera)'); p.add_argument('--wait', type=float, default=15, help=argparse.SUPPRESS)
    if n == 'clean': p.add_argument('--drop', type=names, default=[], help='kinds to delete although they were never copied, such as qlog,qcamera'); p.add_argument('--delete', action='store_true')
  a = ap.parse_args(); a.host = a.address if '@' in a.address else f'comma@{a.address}'
  for k in getattr(a, 'kinds', []) + getattr(a, 'drop', []):
    if k not in (*KINDS, 'qlog', 'qcamera'): ap.error(f'unknown kind: {k}')
  if set(getattr(a, 'drop', [])) & set(KINDS): ap.error('--drop is for qlog and qcamera only: the others have to be copied first')
  a.f(a)
