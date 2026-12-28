---
name: trip-report
description: Downloads a drive from the comma device over Wi-Fi (rlogs, then driver, forward and wide camera files), proves every copy by checksum, builds the openpilot Autonomy Audit report with the map skill, and clears the device when the owner agrees. Use when asked to pull, download or import device data, to empty the device, or to make a trip report from a drive that is still on the device.
---

# /trip-report: from the device to a finished report

`$ARGUMENTS` may name the device's address and the trip ("192.168.1.20, Portland to Seattle"). Only the report, from logs that are already here? Use the `map` skill alone.

```bash
D="python3 $HOME/.claude/skills/trip-report/pull.py"
```

## 1. Find the device and the drives

`$D list ADDRESS` shows each drive on the device: number (hexadecimal), when, segments, size per kind, and what is already here. The address changes, so with no answer ask for it (on the device: Settings, Network). It has to be on the same network with SSH turned on and this computer's key.

Pick the trip's drives by time. When unsure, copy a few too many: the `map` skill leaves out errands later.

## 2. Copy

The report needs the rlogs first, so they go first, by themselves:

```bash
$D pull ADDRESS --routes 012,014 --kinds rlog
$D pull ADDRESS --routes 012,014 --kinds dcamera,fcamera,ecamera     # in the background, while step 3 begins
```

- Without `--routes` it takes every drive. qlogs and qcamera are not copied: the rlog holds the same data, and the cameras are the originals.
- Cameras are about 118 MB per minute of driving. On 5 GHz Wi-Fi 60 to 115 MB/s, on 2.4 GHz only 1 to 2 MB/s: if it is slow, say so and suggest the other network before going on.
- Ask whether the camera files are wanted if the request does not say; the report works without them, with maps and graphs but no pictures.
- After each kind it compares sha256 on both sides. "N of N identical" is the only result to call done. It can be stopped and started again, and never overwrites a file here. If it names files that differ, look at them before anything else.

Everything goes to `~/op-data/data`: `rlogs/<route>--<segment>/` and `videos/<route>--<segment>/`. These may become the only copies: never write in there otherwise.

## 3. Report

Follow the `map` skill (`~/.claude/skills/map/SKILL.md`), with its folder under `~/op-data/trip-reports`:

1. `list`, then say in a line which drives make up the trip.
2. `triage` as soon as the forward camera files are here, and look at every sheet. Cabin audio (`talk`) only if asked for.
3. `label`, in the background: give the owner http://localhost:8765 to confirm the category of each input, and wait for them. Never confirm labels for them.
4. `build` (or "Compute statistics" on that page), then `tests/check.sh`.
5. Add the trip to `~/.claude/skills/map/runs.md`.

## 4. Clear the device, only when the owner says so

Copying is not a reason to delete, and one trip's yes does not carry over to the next. Show what would go and ask, naming the drives, the size and the device:

```bash
$D clean ADDRESS --routes 012,014                               # deletes nothing
$D clean ADDRESS --routes 012,014 --drop qlog,qcamera --delete  # after a yes
```

It hashes both sides again and deletes only files with an identical copy here. `--drop` adds qlogs and qcamera, which have no copy, so ask about them by name. A segment still being recorded is left alone, and so is everything that is not a recording.

Say where the only copy is now, and offer to copy it to the owner's storage server.

## Report to the owner

Drives and segments copied, "N of N identical" per kind, what was deleted or is still on the device, then the report's headline numbers as the `map` skill gives them, with a link.

## Privacy

Recordings show faces, home and the cabin's sound. Keep them on this computer: no upload, and nothing of them, the report, the labels or `runs.md` in git.

After changing `pull.py`, run `tests/pull_test.sh`: it uses a pretend device and touches nothing else.
