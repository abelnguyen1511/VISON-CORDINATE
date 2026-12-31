#!/bin/bash
# Tắt những gì chay.sh đã mở, và chỉ những thứ đó.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
for t in he_thong canh; do
  p=$(cat tam/$t.pid 2>/dev/null) || continue
  if tr '\0' ' ' < /proc/"$p"/cmdline 2>/dev/null | grep -Eq 'he_thong/chay.py|kiem_tra/hop.py|release/canh-mo-phong'; then
    kill "$p"; for _ in $(seq 50); do kill -0 "$p" 2>/dev/null || break; sleep .2; done
    kill -0 "$p" 2>/dev/null && echo "$t chưa chịu tắt (số $p)" || echo "đã tắt $t"
  fi
  rm -f tam/$t.pid
done
