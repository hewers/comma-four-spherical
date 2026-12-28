#!/bin/bash
# pull.py against a pretend device: a folder here, reached through a stand-in for ssh. Needs rsync; touches nothing outside its own temporary folder
P=$(dirname "$(realpath "$0")")/../pull.py; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; D=$T/device; L=$T/data; A=0123456789; bad=0
ok() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; bad=1; fi; }
printf '#!/bin/bash\n[ "$1" = -l ] && shift 2; shift; exec bash -c "$*"\n' > $T/ssh; chmod +x $T/ssh; export PULL_SSH=$T/ssh
for s in 00000012--$A--0 00000012--$A--1 00000012--$A--10 00000014--$A--0; do mkdir -p $D/$s; for f in rlog.zst qlog.zst qcamera.ts dcamera.hevc fcamera.hevc ecamera.hevc; do head -c 20000 /dev/urandom > $D/$s/$f; done; done
mkdir -p $D/00000015--$A--0 $D/boot; echo x > $D/00000015--$A--0/rlog.zst; touch $D/00000015--$A--0/rlog.lock; echo b > $D/boot/log.zst; echo n > $D/00000012--$A--0/notes.txt
run() { local c=$1; shift; python3 -B $P $c pretend --root $D --data $L "$@"; }
out=$(run list); ok "list: drives, sizes, and the one being recorded" '[[ $out == *"2 drives"* && $out == *"still recording"*00000015* ]]'
out=$(run pull --routes 12 --wait 0); ok "pull: one drive, four kinds, proven" '[ $? = 0 ] && [ $(grep -c "3 of 3 identical" <<< "$out") = 4 ] && [ $(find $L -type f | wc -l) = 12 ]'
ok "pull: order is rlog, dcamera, fcamera, ecamera" '[ "$(cut -d: -f1 <<< "$out" | tr "\n" " ")" = "rlog dcamera fcamera ecamera " ]'
ok "pull: logs and camera files in their folders" '[ -f $L/rlogs/00000012--$A--10/rlog.zst ] && [ -f $L/videos/00000012--$A--10/dcamera.hevc ]'
echo changed > $L/videos/00000012--$A--1/fcamera.hevc; out=$(run pull --routes 12 --wait 0 2>&1); c=$?; ok "pull: a different file here is reported, not overwritten" '[ $c != 0 ] && [[ $out == *"NOT: 00000012--$A--1/fcamera.hevc"* ]] && [ "$(cat $L/videos/00000012--$A--1/fcamera.hevc)" = changed ]'
n=$(find $D -type f | wc -l); out=$(run clean); ok "clean: deletes nothing without --delete" '[ $(find $D -type f | wc -l) = $n ] && [[ $out == *"nothing deleted"* && $out == 11\ files* ]]'
out=$(run clean --delete); ok "clean: only files with an identical copy here" '[ $(find $D -type f | wc -l) = $((n - 11)) ] && [ -f $D/00000012--$A--1/fcamera.hevc ] && [ $(ls $D/00000014--$A--0 | wc -l) = 6 ]'
n=$(find $D -type f | wc -l); ok "clean: other files, folders and the recording stay" '[ -f $D/boot/log.zst ] && [ -f $D/00000012--$A--0/notes.txt ] && [ -f $D/00000015--$A--0/rlog.zst ]'
out=$(run clean --routes 12 --drop qlog,qcamera --delete); ok "clean --drop: qlog and qcamera of that drive, empty folders gone" '[ ! -e $D/00000012--$A--10 ] && [ -f $D/00000014--$A--0/qlog.zst ]'
out=$(run clean --drop rlog --delete 2>&1); ok "clean --drop refuses rlog and camera files" '[[ $out == *"copied first"* ]]'; ok "and nothing went" '[ $(ls $D/00000014--$A--0 | wc -l) = 6 ]'
exit $bad
