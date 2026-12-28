#!/bin/bash
# tests a finished page in headless Chrome: check.sh DIR
# a trip report: NOVID = events whose video is gone (default 0), GASN = every accelerator input, counted or not (default: their sum in summary.json), CLOCK = the time of one steering override, as its caption shows it
# transcripts alone: DRIVES = the same list as --drives
D=$(realpath "$1"); T=$(dirname "$(realpath "$0")"); C=$(ls ~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell | tail -1); O=~/.cache/trip-map/tests/$(basename "$D"); mkdir -p "$O"; cd "$O"; rm -f ./*.log ./*.png; port=$((9300 + RANDOM % 500))
if [ -f "$D/trip_overrides.html" ]; then K="report transcript totals path"; P="$D/trip_overrides.html"; [ -f "$D/wave.html" ] || K="report totals path"
  GASN=${GASN:-$(python3 -c "import json; t = json.load(open('$D/summary.json'))['legs'][-1]; print(t['throttle_overrides'] + sum(t.get(k, {}).get('throttle_inputs', 0) for k in ('lane_choosing_left_out', 'at_engagement_left_out', 'while_stopped_left_out')))")}
else K=drives; P="$D/wave.html"; export WANT="[\"${DRIVES//,/\",\"}\"]"; fi
export NOVID GASN CLOCK; for k in $K; do port=$((port + 1)); (timeout 55 node "$T/$k.mjs" "$C" $port "$P" "$k" > $k.log 2>&1) & done; wait
bad=0; for k in $K; do n=$(grep -c ^PASS $k.log); f=$(grep -vc ^PASS $k.log); [ $n -gt 0 ] && [ $f = 0 ] || bad=1; echo "$k: $n pass, $f other"; grep -v ^PASS $k.log | cut -c1-400; done; echo "screenshots and logs: $O"; exit $bad
