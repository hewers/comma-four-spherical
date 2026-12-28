"""Cabin audio to timed words, on this computer only. Run with ~/.cache/trip-map/asr/venv/bin/python.

usage: transcribe.py [--threads=N] ROUTE [ROUTE ...]   reads ~/.cache/trip-map/audio/<route>--<seg>.npz (t0, x, rate)
writes ~/.cache/trip-map/words/<route>.jsonl, one line per stretch: {"a": s, "b": s, "w": [[start, end, word], ...]}
in log time (logMonoTime seconds). Stretches already there are skipped, so it can be stopped and run again.
"""
import glob, json, multiprocessing as mp, os, queue, sys, time
if 'sme' in (open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''): os.environ.setdefault('OPENBLAS_CORETYPE', 'NEOVERSEN1')  # OpenBLAS's SME code gets float32 products wrong here
import numpy as np
CACHE = os.path.expanduser('~/.cache/trip-map'); R = 16000
ASR = ('handy-computer/cohere-transcribe-2.0-gguf', 'cohere-transcribe-2.0-Q8_0.gguf')  # Cohere Transcribe 2.0, 8 bit

# the exact versions used so far, so a new computer gives the same words and voices
REV = {'handy-computer/cohere-transcribe-2.0-gguf': 'c5ee570b152bafdede71a08da15a10526d889209', 'handy-computer/Nemotron-3-Diarization-gguf': 'dfb4385f5adcd8a108821404b787dbf3835b4590',
       'onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX': '2fe67046c486b8b8bc90a7b469239b2dec822f72', 'Wespeaker/wespeaker-voxceleb-resnet293-LM': '6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83'}

def model(repo, name):
  """the model file, downloaded the first time; nothing but that request leaves the computer"""
  from huggingface_hub import hf_hub_download
  rev = REV.get(repo)
  try: return hf_hub_download(repo, name, revision=rev, local_files_only=True)
  except Exception: return hf_hub_download(repo, name, revision=rev)


def route_audio(route):
  F = sorted(glob.glob(f'{CACHE}/audio/{route}--*.npz'), key=lambda f: int(f[:-4].split('--')[-1]))
  D = [np.load(f) for f in F]; D = [(float(d['t0']), d['x']) for d in D if len(d['x']) and int(d['rate']) == R]
  if not D: return 0., np.zeros(0, np.int16)
  t0 = D[0][0]; out = np.zeros(max(round((t - t0) * R) + len(x) for t, x in D), np.int16)
  for t, x in D: i = max(round((t - t0) * R), 0); out[i:i + len(x)] = x
  return t0, out

def stretches(x, lo=22, hi=32, w=0.3):
  """Cut at the quietest moment between lo and hi seconds, so no word is split."""
  h = R // 20; e = np.array([np.sqrt(np.mean(x[i:i + h].astype(np.float32) ** 2)) for i in range(0, len(x) - h + 1, h)]); n = int(w * 20); e = np.convolve(e, np.ones(n) / n, 'same'); s = 0; out = []
  while len(x) - s > hi * R: k = s // h; q = k + lo * 20 + int(np.argmin(e[k + lo * 20:k + hi * 20])); out.append((s, q * h)); s = q * h
  if len(x) - s > R // 2: out.append((s, len(x)))
  return out

def worker(jobs, out, threads):
  null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 2)  # the engine logs a line per run; its log callback deadlocks
  import transcribe_cpp as tc
  audio = {}
  with tc.Model(model(*ASR), backend='cpu') as M, M.session(n_threads=threads) as s:
    for r, a, b in iter(jobs.get, None):
      if r not in audio: audio = {r: route_audio(r)}
      t0, x = audio[r]; A = t0 + a / R
      try: W = s.run(x[a:b].astype(np.float32) / 32768, language='en', timestamps='word').words; bad = 0
      except tc.OutputTruncated as e: W = e.partial_result.words; bad = 1
      out.put((r, dict(a=round(A, 3), b=round(t0 + b / R, 3), w=[[round(A + w.t0_ms / 1e3, 2), round(A + w.t1_ms / 1e3, 2), w.text.strip()] for w in W], **({'cut': 1} if bad else {}))))
  out.put(None)


def main(routes, threads=0, workers=2):
  threads = max(1, (threads or (os.cpu_count() or 4) - 2) // workers); os.makedirs(f'{CACHE}/words', exist_ok=True); J, F = [], {}; model(*ASR)
  for r in routes:
    t0, x = route_audio(r); f = f'{CACHE}/words/{r}.jsonl'; have = {(round(d['a'], 1), round(d['b'], 1)) for d in map(json.loads, open(f))} if os.path.exists(f) else set()
    S = [(r, a, b) for a, b in stretches(x) if (round(t0 + a / R, 1), round(t0 + b / R, 1)) not in have]; J += S; F[r] = open(f, 'a'); print(f'{r}: {len(x) / R / 60:.1f} min, {len(S)} stretches to do', flush=True)
  jobs, out = mp.Queue(), mp.Queue(); [jobs.put(j) for j in J + [None] * workers]; P = [mp.Process(target=worker, args=(jobs, out, threads), daemon=True) for _ in range(workers)]; [p.start() for p in P]; began = time.time(); sec = n = words = 0; left = workers
  while left:
    try: q = out.get(timeout=120)
    except queue.Empty: sys.exit('no progress for two minutes: stopped')
    if q is None: left -= 1; continue
    r, d = q; F[r].write(json.dumps(d) + '\n'); F[r].flush(); n += 1; sec += d['b'] - d['a']; words += len(d['w'])
    if n % 25 == 0: print(f'  {n}/{len(J)}, {words} words, {sec / (time.time() - began):.1f}x real time', flush=True)
  print(f'done: {words} words in {time.time() - began:.0f} s', flush=True)


if __name__ == '__main__':
  n = int(sys.argv.pop(1)[10:]) if sys.argv[1:2] and sys.argv[1].startswith('--threads=') else 0
  main(sys.argv[1:], n)
