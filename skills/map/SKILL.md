---
name: map
description: openpilot autonomy audit of a drive from local openpilot rlogs - who was driving (openpilot or the person), with steering overrides, throttle overrides and disengagements on a map, full-size camera frames, histograms of continuous autonomy, what was said in the car by speaker, and time and Nm-seconds totals. Use for /map, or when asked to map or summarize overrides, interventions or disengagements on a trip.
---

# /map: openpilot autonomy audit

`$ARGUMENTS` names the trip ("Portland to Seattle", "yesterday", "012,014 / 01a-01b"). With none, use the most recent complete trip.

Run everything with the main checkout's Python, from anywhere:

```bash
P="$HOME/openpilot/.venv/bin/python -B -W ignore $HOME/.claude/skills/map/trip_map.py"
```

## 1. Pick the routes

`$P list` shows each local route: when, where from and to, and how much was engaged (`--last N`, default 40). Then choose:

- Keep only the drives that make up the trip, one leg per direction or day. Leave out local errands before, between and after.
- A stop on the way counts by its departure: skip the drive *to* a restaurant in the destination town, keep the drive that leaves it for home.
- Leave out drives that were entirely manual (the build also drops these and says so).

Only recent drives are on this computer; older ones may be on a storage server (`runs.md` says where). Copy the trip's segments to `~/.cache/trip-map/<trip>/rlogs` and pass `--rlogs`. Name exact folders: listing `rlogs` takes half a minute, and route numbers repeat across devices, so go by file dates. Read there only.

The device drops its oldest segments when full, so a trip may lack a part. Pass each one as `--missing "Portland to Kelso, May 3"`; the page then says so under its title. Say it in the report too.

A leg may span days: times then carry the date.

Say in one line which routes you picked and which you left out. Ask only if two different trips fit the request equally well.

## 2. Transcribe the cabin audio

```bash
$P talk --leg "..." --leg "..." --out DIR      # same legs and DIR as below; run it in the background
```

Needs the `RecordAudio` setting on during the drive. Everything runs on this computer: words from Cohere Transcribe 2.0, turns from Nemotron 3 Diarization, music and narration from an AudioSet classifier. It takes 10 to 15 minutes per hour of driving on this 18-core machine, keeps finished stretches, and picks up where it stopped. Do not run other heavy work beside it: fighting over cores makes both several times slower.

It writes `DIR/voices.json`, one row per voice with a guess and a few lines to judge by. Set `kind` (`person` in the car, `music`, or `spoken` for an audiobook, podcast, radio, navigation or a phone's speaker), `name`, and `"reviewed": true`. Two rows with the same name become one person. Add `"only": true` to a visitor's row, so the name is not used on drives where that voice was not found. Rows ending in `a` and `b` are one voice the speaker model merged and the script split again (two similar voices); check the samples, tell the owner that lines between those two are the least certain, and give both the same name if it was one person. Voice numbers change from trip to trip, so carry names over by voice print, never by number: `match.py NAMED_DIR DIR` (same Python as `$P`) compares with a folder already named, and the same person scores about 0.95 or more. Two similar voices can swap numbers between trips. `runs.md` says which folder to compare with; the owner's memory notes say who the people are. Name the driver only from evidence in the drive or from the owner; otherwise use Voice 1, Voice 2 and ask. Then run `talk` again (seconds): it writes `DIR/doubtful.json`, the phrases heard over music that could be a lyric or someone talking. Read them with the words before and after, set `say` to `talk` or `playing`, and `"reviewed": true`. Someone singing along is `playing`. `say` can also be a person's name, to credit a phrase to someone else. Read no more of the conversation than this takes: it is private. If music played but almost nothing is in doubt, the singers' voice print is too poor (28 phrases on one 7 h trip) and lyrics are credited to people: compare phrases with `song` of 0.3 or more to the singers' print of an earlier folder, read those within 0.2 of it, and add the lyrics to `doubtful.json` as `playing`.

**Two similar voices.** Tell them apart by what they say and by sentence length, and have the owner confirm. Two things that look useful are not: pitch, which road noise swamps, and who answers when a name is called, since people answer for each other. The speaker model can also mix the two on one trip and not on another. `recredit.py NAMED_DIR DIR NAME NAME` (same Python as `$P`) moves each phrase to the closer voice, judged by a folder where they are well separated; add `--write` to keep the moves, then run `talk` or `build` again.

**Transcripts alone.** When the request is only for transcripts ("every drive this week"), use `--drives` in place of `--leg`, with no triage or build:

```bash
$P talk --drives 012,013,... --title "May 1 to 7: 33 drives" --out transcripts-may
```

Each drive is its own section, with a table of contents; manual and city drives are included, which a trip report leaves out. Review `voices.json` and `doubtful.json` as above, running `talk` again after each; the last run writes `DIR/wave.html`. Route numbers are hexadecimal (01f, 020). Copy `doubtful.json` from an earlier folder that shares drives, so settled phrases stay settled. Look for the week's drives on the storage server too, since older ones leave this computer.

## 3. Triage every disengagement, before quoting any total

```bash
$P triage --leg "Northbound: Portland to Seattle=012,014" --leg "Southbound: Seattle to Portland=01a,01b" --out DIR
```

DIR is a new folder in the working directory, such as `trip-may-overrides`. With step 2 done, `heard` holds the words from 10 s before to 8 s after: people often say why they took over. Use it to understand the event, but keep it out of the `note`, which shows on the event's panel. This writes `DIR/triage_N.jpg` (frames from 3 s before to 9 s after, with the log facts) and `DIR/triage.json` (facts and a first guess). **Look at every sheet.** The guess is only a guess: it once called a swerve around debris in the lane a lane change. For each entry in `triage.json` set `label`, a short plain `note` of what happened, and `"reviewed": true`:

| label | when |
|---|---|
| `takeover` | the person stepped in: traffic, an obstacle, lane position, speed. Braking for a queue is this even if a lane change follows |
| `lane` | only to change lanes or choose one |
| `exit` | only to leave the highway |
| `speed`, `fault`, `other` | set speed; a car or openpilot fault; none of these (for example cancelled and re-engaged at once) |

When the sheet does not settle one, look at closer frames and the lane-line positions; if it stays unclear, say so in the note. Do not write a cause you cannot see. Reviews are kept when triage runs again.

## Label every driver input (when the owner wants to decide what counts)

`$P label` with the same `--leg`, `--title` and `--out` as the build, run in the background after `triage`, serves a page at `http://localhost:8765` (this computer only). It lists every highway steering and throttle input made while engaged, the ones the rules leave out too, and every disengagement, each with driver and forward clips, a suggested category, and two graphs on one timeline. Lateral: driver and openpilot torque fixed at plus or minus 3 Nm, turn signals, and when openpilot was not steering. Longitudinal: speed and acceleration of ego and the lead, accelerator, brake pedal position (percent of the sensor's range; about 40 is a firm hold) and the regen paddle as its share of full braking force: the log only says on or off, so this is what the paddle does on its own by speed (1.1 to 1.5 m/s² above 13 mph, measured) over an assumed full stop of 9 m/s², 6 to 16%. The numbers above each graph follow the video or the pointer. Behind every graph, here and in the report's fourth views, green is engaged and blue is manual (the owner's choice; hatched = engaged but not steering), and a dark bar on top marks the input. 0 s is the peak torque of a half-second window, so it can lie up to 0.25 s outside the input. Every change is saved at once to `DIR/overrides.json` (disengagements: `DIR/triage.json`). "Compute statistics" runs `build`.

- The owner enters a cause per item (free text, offered again on later items) and edits the categories: rename, add, remove, and its group: counts, Navigation, or does not count. Removing one in use asks where its items go. Causes get their own table on the report. Never write a cause for the owner unless asked.
- Only a confirmed label changes a total; until then an input follows the automatic rules. A category that does not count adds no override, no Nm-seconds from either side and no manual time, and does not end an interval, like lane choosing.
- The report's "Driver inputs by category" table is sorted by Counts (yes first), then events, duration and driver steering, each largest first (the owner's choice). `summary.json` keeps the page's category order.
- Without `overrides.json` the totals follow the automatic rules alone. Inputs off the highway are not listed.
- The suggestions are guesses: "Handwheel bump" only means short and light. Do not confirm labels for the owner unless asked. The status filter "Label differs from suggestion" lists the disagreements.
- `feel.py` suggests three causes that are not steering, and the page shows its evidence for every steering input:
  - **Buttons**: a press of + / resume, − / set, cancel, cruise on/off, follow distance or LKA during the input, from CAN 0x1E1 on bus 0 (byte 5 bits 4 to 6; byte 2 bit 6 is follow distance, bit 7 LKA). The buttons on the right of the wheel (up, down, left, right, select) are on no bus the comma logs, so a touch there shows no button.
  - **Road bump**: a light input with a vertical jolt of 0.85 m/s² or more on the accelerometer, about the top 13% of highway moments.
  - **Inertia**: with no hand on the wheel, the sensor reads what it takes to turn the wheel itself (J = 0.048 kg m², damping, friction), so the work through it matches the wheel's change in energy plus friction. A light input at least 30% explained by this is called inertia; common in corners and when steering comes back on at 7 mph.
  - Limits: of 52 light touches known to be a hand (a button was down), 13 were called inertia or a bump with the button hidden. A suggestion must not decide a total.
- `overrides.json` is reviewed by hand and cannot be rebuilt: keep it with the other reviewed files. When a rule changes where an input starts, `label.follow()` moves what was entered to the input it overlaps; compare the count of labels before and after.
- To change the scripts while the owner has the page open, work on a copy of this folder and test on a copy of the report folder: "Compute statistics" runs whatever is installed.
- Both pages have an Auto / Light / Dark switch. Still maps are always light, and photos are never changed.

## 4. Build

`$P build` with the same `--leg` and `--out`, plus `--title "openpilot Autonomy Audit: Portland to Seattle, Round Trip"`. Spell place names out in the title and leg names. It writes `DIR/trip_overrides.html`, `DIR/wave.html` when there is a transcript, one `DIR/<leg>_map.jpg` per leg and `DIR/summary.json`, prints the totals, and checks its own page: `unplaced` must be empty and `broken_pictures` 0. Open each still map and look for overlapping names or boxes before handing over. Per-segment extracts, tiles and frames are cached in `~/.cache/trip-map`, so reruns take seconds.

When a drive's video is gone but it is in a stitched 360 time-lapse (`~/op-data/videos-4k/*.mp4` with its `.plan`), write `DIR/timelapse.json` (fields in `timelapse()`; `short` lists segments under 1200 frames). Triage and build then rebuild the forward, wide and driver frames from it, each a half-second average at half detail, and the page says so. Before trusting it, compare some rebuilt frames with the `thumbnail` in the same segment's rlog. Events with neither show "Video not available"; steering overrides keep their path and lane view, which comes from the log.

Options: `--all-roads` counts streets too; `--rlogs`, `--videos` for logs somewhere else.

## 5. Check the page

```bash
~/.claude/skills/map/tests/check.sh DIR      # NOVID, GASN, CLOCK for a trip, DRIVES for transcripts alone: see the top of the file
```

It opens the page in headless Chrome and tries the viewer, captions, histogram, totals, transcript search and filters, and phone width. Every line should be `PASS`. Also look at a screenshot, and when a script changed, build an earlier trip into a copy of its folder and compare `summary.json`: it must be identical unless the change was meant to move it. When two reports share drives, compare words per speaker between them; that is how a small voice taking other people's lines was found.

## Making a report again

`runs.md`, next to this file, has the exact command, logs, test settings and headline numbers of every report so far. It says where the owner drives and who was heard, so git leaves it out; start one if it is missing. **Add an entry for each new one**, and offer to copy the finished folder to `~/op-data/trip-reports`. Everything can be rebuilt from the logs except what was reviewed by hand: `triage.json`, `voices.json`, `doubtful.json` and `timelapse.json` in the report's folder. Keep those four with the logs' folder names (`routes` in `summary.json`). The model versions are fixed in `transcribe.py` and `trip_map.py`.

## Rules already in the script (the owner's preferences; keep them)

- Wording is professional, simple and analytical, everywhere on the page and still maps: "openpilot Autonomy Audit", "Engaged without override", "interval", "driver". No "you", "who was driving", "took over", "held", "presses" or "by hand". Triage notes are short noun phrases, such as "Braking for slowing traffic ahead". Definitions go under Methodology, not in captions.
- The summary table has columns for each leg and the total, and two groups of rows, read as "of the entire trip, this long was engaged, and these were the relative steering efforts", then the same for the highway. Each group: its duration, engaged, manual, steering effort and speed control by openpilot and by the driver. Times in minutes and seconds, percentages to 3 significant figures: the owner cares about the small manual share. No longest-interval rows: the histogram covers that. Under the table is text to copy, with a Copy button, in the owner's wording: "Of N total minutes, M were manual, for P% in autonomy. openpilot contributed Q% of steering effort." and the same for highway minutes.
- Steering to change or choose a lane or to exit is in neither group. Off the highway that means lane changes, lane splits and exit ramps to their end; a signalled corner is a turn, so it counts.
- Each event's peak torque is taken over the same half-second window as the threshold, so no caption shows less than 0.15 Nm.
- Everything is measured in time. No metric by distance anywhere: not in the table, histogram, still maps or `summary.json`. The mile in a caption only says where an event happened.
- Time stopped (below 1 mph) is in no duration, percentage or steering effort. The limit is 1 mph, not 0, so being carried along in neutral, as in a car wash, does not count as driving. A tap on the wheel or pedal that begins and ends while stopped, as in a traffic jam, is not an override.
- Steering while openpilot is engaged but not steering (`carControl.latActive` off: 7 mph or slower on the Volt) is an engagement handover: no override and no Nm-seconds, and a hand still on when it starts steering stays one until let go. Manual steering at 7 mph or slower is in no steering effort either. Time still counts. Reports made before this rule show a larger driver share (`runs.md`).
- Steering effort is Nm-seconds from the signed torques. The driver is right by definition: when the two oppose, only the difference counts, for the stronger one (openpilot -2 Nm and driver +3 Nm is 1 for the driver, 0 for openpilot). The canceled torque is in neither share and is given under Methodology. It uses the torque openpilot delivered, not requested: that is what the driver pushes against, and on one trip the choice moved the driver's share by 0.3 points at most.
- "Continuous Autonomy" is one histogram, by time, with minimum, median, mean and maximum marked, the sentence "Half of engaged time was in continuous segments longer than N min" above it, and the longest interval of each leg beside it. Log axis, each bin twice the last, since most intervals are short and a few are very long. Gaps under 5 s lie inside one override event and are left out; the page says how many.
- An interval ends at an override, a disengagement, leaving the highway or the end of a route. Navigation ends none, a disengagement for it included: the interval goes on after it, without the manual time.
- **Navigation** is the third group of categories, next to those that count and those that do not: lane change, lane change or pass, lane selection, merge, highway exit, on-ramp (`NAV` in `label.py` puts them there by name in an older `overrides.json`; the labeling page changes it). openpilot does not navigate yet, so for now it is in no override, effort, manual time or interval of the main statistics, and is not on the maps, still maps or images (manual stretches for it are grey). The report's Navigation section gives the statistics with and without it side by side and lists every event; `summary.json` has `navigation` and `including_navigation`.
- **Speed control** is the throttle's version of steering effort: change in speed (delta-v, mph), force times time per unit of mass. A throttle override is the actual acceleration minus the one openpilot planned at that moment (`longitudinalPlan.aTarget`), added up while the pedal is pressed and never below 0; manual driving is all of its speeding up and slowing down; openpilot is what it commanded. openpilot plans from the current speed, so this is how much harder the driver pushed, not the gap to a drive without the press. Left out when the car keeps its own cruise control.
- Events, maps and the histogram cover highway main lanes only. Ramps and streets are grey on the map and count only in the "Entire trip" rows. Carpool lanes that join two freeways are main lanes, though OpenStreetMap calls them links. So is the ramp from one freeway to another, such as I 5 to I 405 (the owner's call): `Roads.joins()` takes a stretch that never leaves freeway and ramp and has another road number after than before. On a new area, list the off-highway stretches faster than 50 mph and check that each is really a ramp or street. On-ramps and off-ramps stay out: the owner tried them as highway and took them out again.
- Any hand on the wheel is a steering override: driver torque over 0.15 Nm on a half-second average, the lowest level clear of the sensor's noise. openpilot's own limit is 1.0 Nm.
- Steering to change or choose a lane is not an override: signal on, into another lane without a signal, at a lane split, or into an exit. Out over the line and straight back is a swerve, and counts.
- Changing or choosing a lane, exits included, is counted but adds nothing else: no Nm-seconds from either side, engaged or not, and no override time. Driving by hand on the highway to do it is left out of the time totals altogether.
- A hand or foot that is on in order to engage is not an override: already on when openpilot engages, or on within 3 s, until let go, however long that takes (the owner's call: 8 s of steering held on from engaging does not count). It adds no Nm-seconds from either side, on or off the highway. Measured on one trip, inputs began within 2.1 s of engaging or over 3.7 s after, so the exact limit does not matter there.
- Throttle for a lane change is not an override: the whole input (presses under 5 s apart) if any of it is within 10 s of the signal or the crossing, merging from an on-ramp included. A pass is one maneuver, from pulling out to back at speed. Measured on one trip, inputs were within 6 s of a lane change or over 14 s from one, so the exact limit does not matter there. Braking disengages, so it is triaged like any disengagement: `lane` only if a lane change was the only reason.
- Blue = steering, green = throttle, more saturated = stronger; red = disengaged, hollow = in a category that does not count. Engaged is a light green line, manual on the highway red.
- What people in the car said goes to its own page, `DIR/wave.html`, by speaker, with search. The main page must not hold, link to or mention it, and neither may cards, tooltips, still maps or triage notes: the owner wants it low-key, and the main page may be shared. Music, audiobooks and radio are collapsed to one line each; the owner does not care about lyrics or narration.
- Every event has its forward frame; clicking opens full-size forward, wide and driver frames. Captions stay selectable text. The owner likes these photos: do not draw on them or restyle them.
- Each throttle override also has a fourth view, "Speed and acceleration" (key 4): ego and the lead, with the pedal. The lead is `radarState.leadOne` (`vLeadK`, `aLeadK`: filtered by openpilot; radar in 97% of samples around the inputs of one trip, else the camera). A line breaks where there is no lead or another car becomes the lead, so one car's speed never seems to jump. To check these graphs against a log, line them up by the event's clock time, never by the shape of the curve: that hid a shift of several seconds once.
- Each steering override also has a fourth view, "Path and lanes" (key 4): the model's planned path, lane lines, lane center and road edges on the forward frame, with the path's offset from lane center and both torques from 8 s before to 4 s after. It answers whether openpilot's plan was off, as when the path followed an old pavement seam instead of the lane lines. The offset is a measurement, not a cause: name a cause only when the picture or the owner supports it, since most large offsets are toward the inside of a curve.

## Report

Quote the page's two copyable sentences first. Then lead with engaged and manual time (duration and %) for the entire trip and for the highway, each with openpilot's and the driver's share of steering effort, then engaged without override (time, %) and the longest interval, then counts of overrides and of disengagements by reason. Say how many minutes and Nm-seconds lane choosing took out, and list any triage call that was close. Link the page and still maps.

## Privacy

The main page shows home areas and the inside of the car; `wave.html` holds what everyone in it said, passengers included. `triage.json`, `voices.json` and `doubtful.json` also quote it, so never share the whole folder. Never send cabin audio or transcripts to an online service unless the owner says so for that trip; the free tiers of Gemini and AssemblyAI may use what is sent. Do not quote conversations in chat beyond what a question needs, or save them to memory. Keep it local: do not publish or upload it, and say so when handing it over. Map requests cover whole coarse rectangles with a generic client name; never send the driven path, a home location or the owner's name anywhere. Never write to the rlog or video folders: they may be the only copy.

Torque in Nm and the pedal byte are the GM Volt's. The build warns about any other car; check `STEER_THRESHOLD` and the units first.
