"""Render one spherical hyperlapse from ranges of segments, blending frames like a long exposure.

The plan file has one `ROUTE FIRST-LAST` range per line, in playback order; `#` starts a comment.
Each output frame averages `--blend` consecutive input frames per camera (0: the whole interval
between output frames) and is stitched once, since averaging before the fixed warp is equivalent.
Cameras are paired by frame number, so rlogs are not needed; there is no timestamp or audio.

Each worker decodes one segment's three cameras in lockstep, holds only the windows in progress,
and encodes its own part; the parts are joined without re-encoding, like stitch.py."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

import cv2
import numpy as np

from stitch import ff, maps

W, H = 1344, 760


def read_plan(path):
    segments = []
    for line in path.read_text().splitlines():
        line = line.split('#')[0].split()
        if line:
            first, _, last = line[1].partition('-')
            segments += [Path(f'{line[0]}--{n}') for n in range(int(first), int(last or first)+1)]
    return segments


def count(seg):
    """Frames available in all three cameras."""
    counts = []
    for k in 'def':
        p = sp.run(ff('-i', seg/f'{k}camera.hevc', '-map', '0:v', '-c', 'copy', '-f', 'framecrc', '-'),
                   capture_output=True, text=True)
        counts.append(sum(not line.startswith('#') for line in p.stdout.splitlines()))
    return min(counts)


def setup(calibration, width):
    cv2.setNumThreads(1)
    h = width//2
    lon, lat = np.meshgrid(((np.arange(width, dtype=np.float32)+.5)/width-.5)*2*np.pi,
                           ((np.arange(h, dtype=np.float32)+.5)/h-.5)*np.pi)
    sphere = np.stack((np.sin(lon)*np.cos(lat), np.sin(lat), np.cos(lon)*np.cos(lat)), axis=-1)
    warps = {k: maps(calibration[k], sphere) for k in 'edf'}
    global REGIONS, OVERLAP, SHAPE
    SHAPE, REGIONS = (h, width, 3), {}
    # Same compositing as stitch.render(): bounding rectangle of each camera, cabin split at the seam.
    for k, (xy, mask) in warps.items():
        REGIONS[k] = []
        for left, right in ((0, width//2), (width//2, width)) if k == 'd' else ((0, width),):
            sub = mask[:, left:right]
            xs, ys = (np.flatnonzero(sub.any(axis=a)) for a in (0, 1))
            if len(xs):
                roi = np.s_[ys[0]:ys[-1]+1, left+xs[0]:left+xs[-1]+1]
                REGIONS[k].append((roi, cv2.convertMaps(*(p[roi] for p in xy), cv2.CV_16SC2)))
    OVERLAP = np.flatnonzero(warps['e'][1] & warps['d'][1])


def stitch(images):
    out = np.zeros(SHAPE, np.uint8)
    flat = out.reshape(-1, 3)
    # Cabin first, then wide (50/50 with cabin where both see), then narrow on top.
    for k in 'def':
        for roi, xy in REGIONS[k]:
            cv2.remap(images[k], *xy, cv2.INTER_LINEAR, dst=out[roi], borderMode=cv2.BORDER_TRANSPARENT)
        if k == 'd':
            cabin = flat[OVERLAP]
        elif k == 'e':
            flat[OVERLAP] = (cabin.astype(np.uint16) + flat[OVERLAP]) >> 1
    return cv2.cvtColor(out, cv2.COLOR_RGB2YUV_I420)


def work(seg, windows, part, fps, crf):
    """Encode one segment's windows, each (start, length) sorted by start, to `part`."""
    last = max(a+n for a, n in windows)
    decoders = {k: sp.Popen(ff('-threads', '1', '-i', seg/f'{k}camera.hevc', '-frames:v', last, '-fps_mode', 'passthrough',
                               '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'), stdout=sp.PIPE, bufsize=W*H*3)
                for k in 'def'}
    enc = sp.Popen(ff('-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{SHAPE[1]}x{SHAPE[0]}', '-r', fps,
                      '-i', 'pipe:0', '-c:v', 'libx265', '-preset', 'medium', '-crf', crf, '-tag:v', 'hvc1',
                      '-x265-params', 'log-level=error:pools=4', part.with_suffix('.tmp.mp4')), stdin=sp.PIPE)
    buf = {k: np.empty((H, W, 3), np.uint8) for k in 'def'}
    active, done, written = {}, 0, 0
    try:
        for i in range(last):
            for k, p in decoders.items():
                if p.stdout.readinto(memoryview(buf[k]).cast('B')) != buf[k].nbytes:
                    raise ValueError(f'{seg}/{k}camera.hevc ended at frame {i}')
            for j in range(done, len(windows)):
                a, n = windows[j]
                if a > i:
                    break
                if i < a+n:
                    sums = active.setdefault(j, {k: np.zeros((H, W, 3), np.float32) for k in 'def'})
                    for k in 'def':
                        cv2.accumulate(buf[k], sums[k])
            # Windows have equal length, so they finish in order.
            while done < len(windows) and windows[done][0]+windows[done][1]-1 <= i:
                n = windows[done][1]
                sums = active.pop(done)
                frame = stitch({k: np.rint(s/n).astype(np.uint8) for k, s in sums.items()})
                enc.stdin.write(memoryview(frame).cast('B'))
                done += 1
                written += 1
        enc.stdin.close()
        if enc.wait() or written != len(windows):
            raise RuntimeError(f'{seg}: encoding failed')
        part.with_suffix('.tmp.mp4').replace(part)  # only finished parts carry the final name
    finally:
        for p in decoders.values():
            p.stdout.close()
            p.kill()
            p.wait()
        if enc.poll() is None:
            enc.kill()
            enc.wait()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('calibration', type=Path)
    ap.add_argument('plan', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--speed', type=float, help='speed-up over real time; overrides --seconds')
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--blend', type=int, default=0, help='input frames averaged per output frame; 0 for all')
    ap.add_argument('--width', type=int, default=4096)
    ap.add_argument('--crf', type=int, default=20)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    segments = read_plan(a.plan)
    missing = [s for s in segments if not all((s/f'{k}camera.hevc').is_file() for k in 'def')]
    if missing:
        ap.error('missing cameras: ' + ' '.join(map(str, missing)))
    cfg = json.loads(a.calibration.read_text())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # Finished parts survive an interruption; rerunning the same command resumes from them.
    tmp = a.output.parent/f'.{a.output.stem}.parts'
    tmp.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.jobs, initializer=setup, initargs=(cfg, a.width)) as pool:
        counts = list(pool.map(count, segments, chunksize=4))
        starts = np.concatenate(([0], np.cumsum(counts)))
        total_out = round(starts[-1]/20/a.speed*a.fps if a.speed else a.seconds*a.fps)
        step = starts[-1]/total_out
        blend = min(a.blend or math.ceil(step), min(counts))
        print(f'{len(segments)} segments, {starts[-1]} frames, {total_out} output frames, step {step:.1f}, '
              f'blend {blend}, {step*a.fps/20:.0f}x; shortest segment {min(counts)} frames', flush=True)
        windows = [[] for _ in segments]
        for n in range(total_out):
            g = int(n*step)
            s = int(np.searchsorted(starts, g, side='right'))-1
            windows[s].append((min(g-int(starts[s]), counts[s]-blend), blend))
        params = dict(segments=list(map(str, segments)), counts=counts, frames=total_out, blend=blend,
                      fps=a.fps, crf=a.crf, width=a.width, calibration=cfg)
        saved = tmp/'params.json'
        if saved.exists() and json.loads(saved.read_text()) != params:
            sys.exit(f'{tmp} holds parts from different settings; delete it to start over')
        saved.write_text(json.dumps(params))
        parts = [(tmp/f'{i:05d}.mp4', seg, w) for i, (seg, w) in enumerate(zip(segments, windows)) if w]
        todo = [(part, seg, w) for part, seg, w in parts if not part.exists()]
        done = sum(len(w) for part, _, w in parts if part.exists())
        if done:
            print(f'Resuming: {len(parts)-len(todo)} of {len(parts)} parts already encoded', flush=True)
        t0, start = time.time(), done
        futures = [pool.submit(work, seg, w, part, a.fps, a.crf) for part, seg, w in todo]
        for f in as_completed(futures):
            done += f.result()
            el = time.time()-t0
            print(f'{time.strftime("%T")} {done}/{total_out} frames ({done/total_out:.0%}), '
                  f'ETA {el/(done-start)*(total_out-done)/60:.0f} min', flush=True)
        manifest = tmp/'concat.txt'
        manifest.write_text(''.join(f"file '{p.name}'\n" for p, _, _ in parts))
        joined = tmp/'joined.mp4'
        sp.run(ff('-f', 'concat', '-safe', '0', '-i', manifest, '-c', 'copy', '-tag:v', 'hvc1',
                  '-movflags', '+faststart', joined), check=True)
        for p, _, _ in parts:
            p.unlink()
        tagged = tmp/'spherical.mp4'
        sp.run([sys.executable, '-m', 'spatialmedia', '-i', str(joined), str(tagged)], check=True, stdout=sp.DEVNULL)
        tagged.replace(a.output)
    shutil.rmtree(tmp)
    print(f'Published {a.output}', flush=True)


if __name__ == '__main__':
    main()
