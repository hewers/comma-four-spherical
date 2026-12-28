# Openpilot drive stitching

![Anonymized equirectangular frame from a forest drive](assets/preview.jpg)

A 4K frame from a forest drive, reduced to 1600×800 for this page. Three comma four cameras are
projected into one equirectangular view with the calibration in `rig/calibration.json`: the cabin
camera contributes only scenery seen through the door windows, so the occupants and the rest of the
interior are never drawn. Black is space no camera sees. Timestamps are omitted here but present in
the rendered videos. Regenerate with
`uv run rig_samples.py rig/calibration.json --anonymize --width 1600 --output previews/anon SEGMENT:FRAME`.

From the repository root:

```sh
uv sync
uv run stitch.py rig/calibration.json --output videos-4k --jobs 3 --resume
```

Use `--drive ROUTE` to render a single route or `--segment SEGMENT --frames 40 --output previews` for a short check. The batch sorts each route numerically by segment, skips unreadable or incomplete segments, and publishes `ROUTE.mp4` in the output directory after the route finishes. Check the render log for gaps. No frames are fabricated for missing segments.

Rendering is serial within each drive (`--jobs` caps concurrent drives): rlogs are decompressed one message at a time, camera frames are piped from FFmpeg and composited one output frame at a time, and each encoded segment goes directly to disk. Decoders and frame buffers are released after each segment. Temporary segment MP4s are deleted after concatenation. Allow disk space for two copies of each active drive during concatenation or metadata injection. `--resume` skips already published drives; use a fresh output directory when changing calibration.

The camera calibration is `rig/calibration.json`; see `RIG_CALIBRATION.md` for how it was fitted and validated. The approaches that did not work, and why, are listed in `FAILED_ATTEMPTS.md`.

The default output is 4096×2048 (2:1 equirectangular), with a UTC ISO 8601 timestamp in an uncovered region. The final MP4 is tagged as monoscopic spherical equirectangular using Google's Spatial Media tool. If the headset player ignores the tag, select monoscopic 360° mode manually. Cameras fade into each other where they overlap, and the narrow road image, drawn on top of the wide image, follows its color and contrast. The match uses only the scenery near the narrow image's border, where a mismatch would show, and changes slowly to avoid flicker. The narrow image also fades out above the dash reflection at its bottom, which doesn't line up with the wide camera's. `--hard-edges` and `--no-color-match` turn these off; with both, wide and cabin are averaged 50/50 where they overlap. The same options work in `hyperlapse.py`. Areas outside every camera are black; camera translation/parallax and occlusions are not corrected.

The raw camera files are not kept in this working copy: they were removed after rendering, and `rlogs/` now holds each segment's `rlog.zst` plus its `qlog.zst` and `qcamera.ts`. Re-rendering needs the original `{d,e,f}camera.hevc` files restored to their segment folders.

Frame timestamps come from the rlog encoder indices and are placed on the UTC clock using rlog clock events (or init data when needed). Sampled `dcamera.hevc` is video only. Audio is AAC in `qcamera.ts`; the qRoad encode timestamp anchors it to the camera timeline. Segments without usable audio get silence. The rlog `Microphone` event in the upstream schema contains sound levels, not waveform samples.

Schemas are adapted from commaai/openpilot revision `ff300ecf785152db7a518ffd959871dab6b6e6d1`; unused vehicle type references are stubbed for standalone log reading.

## Hyperlapse

`hyperlapse.py` renders one spherical hyperlapse from a plan file that lists `ROUTE FIRST-LAST` segment ranges in playback order, one per line, with `#` for comments:

```sh
uv run hyperlapse.py rig/calibration.json trip.plan --speed 30 --blend 10 --output videos-4k/trip.mp4
```

`--speed` is the speed-up over real time; without it the video lasts `--seconds` (default 60). Each output frame averages `--blend` consecutive frames per camera to look like a long exposure; the default of 0 averages the whole interval between output frames. The averaged images are stitched with the same compositing as `stitch.py` (`compositor.py`). Cameras are paired by frame number, so rlogs are not needed, and there is no timestamp or audio.

Each worker decodes one segment's three cameras together and encodes its own HEVC part. Finished parts are kept in `.NAME.parts` beside the output, so rerunning the same command resumes after an interruption; at the end they are joined without re-encoding, tagged as spherical, and the folder is removed. With the default 8 jobs, expect about 15 GB of memory use.

## Trip reports

`skills/` holds two [Claude Code](https://claude.com/claude-code) skills that turn a drive into an audit of who was driving:

- `trip-report` downloads a drive from the comma device, compares every file by checksum, and hands over to `map`. It deletes from the device only when told to, and only files with an identical copy here.
- `map` finds every steering override, throttle override and disengagement in the rlogs, serves a local page to review and label them (with clips, torque and speed graphs, and suggested categories), and builds a report: engaged and manual time, steering effort in Nm·s, speed control as delta-v, continuous autonomy, and a map with camera frames. Lane changes, merges and exits form their own Navigation group, and statistics are given with and without them.

Install them with `cp -r skills/* ~/.claude/skills/`, then ask for `/trip-report` or `/map`. They need a built [openpilot](https://github.com/commaai/openpilot) checkout in `~/openpilot` (or `OPENPILOT_ROOT`) for reading logs, headless Chromium from Playwright for still maps and tests, and FFmpeg. Torque and pedal units are the Chevrolet Volt's; the build warns about other cars.

Everything runs locally and reports are private: they show faces, home areas and, if transcribed, conversations. `trip-reports/` and `skills/map/runs.md` are ignored by git for that reason.

## License

Everything here is released into the public domain under the [Unlicense](UNLICENSE); no attribution is required.

The Cap'n Proto schemas in `schemas/` are vendored from [commaai/openpilot](https://github.com/commaai/openpilot) and remain under its MIT license, reproduced in `schemas/LICENSE`.
