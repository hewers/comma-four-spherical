"""Who is talking, and what is only music, an audiobook or the radio. On this computer only; run with ~/.cache/trip-map/asr/venv/bin/python.

usage: voices.py ROUTE [ROUTE ...]   reads ~/.cache/trip-map/audio and words, writes ~/.cache/trip-map/voices/<route>.*
  .diar.json   [[start, end, speaker in this route, confidence], ...]              Nemotron 3 Diarization
  .tags.npz    t (middle of each 10 s window, every 5 s), p (window x sound type)  AST, AudioSet labels
  .emb.npz     t0, t1, e (one voice print per phrase over 0.8 s)                   WeSpeaker ResNet293
Times are log time (logMonoTime seconds). What exists already is not redone.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
if 'sme' in (open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''): os.environ.setdefault('OPENBLAS_CORETYPE', 'NEOVERSEN1')  # OpenBLAS's SME code gets float32 products wrong here
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from talk import phrases, words
from transcribe import CACHE, R, model, route_audio
DIAR = ('handy-computer/Nemotron-3-Diarization-gguf', 'Nemotron-3-Diarization-Q8_0.gguf'); AST = 'onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX'; VOICE = ('Wespeaker/wespeaker-voxceleb-resnet293-LM', 'voxceleb_resnet293_LM.onnx')
KINDS = ('Speech', 'Conversation', 'Narration, monologue', 'Male speech, man speaking', 'Female speech, woman speaking', 'Child speech, kid speaking', 'Laughter', 'Music', 'Musical instrument', 'Singing', 'Male singing', 'Female singing', 'Child singing', 'Song', 'Pop music', 'Rock music', 'Hip hop music', 'Rapping', 'Christmas music', 'Background music', 'Theme music', 'Radio', 'Television')

def fbank(x, n, **k):
  import torch, torchaudio
  return torchaudio.compliance.kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None], sample_frequency=R, num_mel_bins=n, dither=0.0, use_energy=False, frame_shift=10, **k).numpy()

def session(f, threads=1):
  import onnxruntime as ort
  o = ort.SessionOptions(); o.intra_op_num_threads = threads; return ort.InferenceSession(f, o, providers=['CPUExecutionProvider'])

def diarize(r, t0, x, threads):
  import transcribe_cpp as tc
  with tc.Model(model(*DIAR), backend='cpu') as M, M.diarize_session(n_threads=threads) as s: S = s.run(x.astype(np.float32) / 32768)
  return sorted([round(t0 + q.t0_ms / 1e3, 2), round(t0 + q.t1_ms / 1e3, 2), q.speaker_id, round(q.p, 3)] for q in S)

def tags(t0, x, threads):
  m = session(model(AST, 'onnx/model_quantized.onnx')); L = json.load(open(model(AST, 'config.json')))['id2label']; ix = {v: int(k) for k, v in L.items()}; keep = [ix[k] for k in KINDS]; W, H = 10 * R, 5 * R; starts = range(0, max(len(x) - W, 0) + 1, H)
  def one(i): f = fbank(x[i:i + W] / 32768, 128, window_type='hanning', htk_compat=True); f = np.pad(f, ((0, max(0, 1024 - len(f))), (0, 0)))[:1024]; return (1 / (1 + np.exp(-m.run(None, {'input_values': ((f + 4.2677393) / (2 * 4.5689974)).astype(np.float32)[None]})[0][0])))[keep]
  with ThreadPoolExecutor(threads) as p: P = np.array(list(p.map(one, starts)), np.float32)
  return dict(t=t0 + np.array(starts) / R + 5, p=P, kinds=np.array(KINDS))

def prints(t0, x, P, threads):
  """a voice print for each phrase of at least 0.8 s"""
  m = session(model(*VOICE)); name = m.get_inputs()[0].name; P = [p for p in P if p[-1][1] - p[0][0] >= .8]
  def one(p): a, b = max(0, round((p[0][0] - t0) * R)), round((p[-1][1] - t0) * R); f = fbank(x[a:b].astype(np.float32), 80, window_type='hamming', frame_length=25); e = m.run(None, {name: (f - f.mean(0)).astype(np.float32)[None]})[0].ravel(); return e / np.linalg.norm(e)
  with ThreadPoolExecutor(threads) as p: E = np.array(list(p.map(one, P)), np.float32)
  return dict(t0=np.array([p[0][0] for p in P]), t1=np.array([p[-1][1] for p in P]), e=E)

def main(routes, threads=0):
  threads = threads or max(1, (os.cpu_count() or 4) - 4); os.makedirs(f'{CACHE}/voices', exist_ok=True)
  for r in routes:
    b = f'{CACHE}/voices/{r}'; t0, x = route_audio(r); t = time.time()
    if len(x) < R: continue
    if not os.path.exists(b + '.diar.json'): d = diarize(r, t0, x, threads); json.dump(d, open(b + '.diar.json', 'w'))
    if not os.path.exists(b + '.tags.npz'): np.savez(b + '.tags.npz', **tags(t0, x, threads))
    if not os.path.exists(b + '.emb.npz'): np.savez(b + '.emb.npz', **prints(t0, x, phrases(words(r)), threads))
    print(f'{r}: {len(x) / R / 60:.0f} min in {time.time() - t:.0f} s', flush=True)

if __name__ == '__main__':
  n = int(sys.argv.pop(1)[10:]) if sys.argv[1:2] and sys.argv[1].startswith('--threads=') else 0
  main(sys.argv[1:], n)
