#!/bin/bash
# MỞ HỆ THỐNG ĐỊNH VỊ VẬT BẰNG HAI CAMERA. Mở xong thì in ra địa chỉ trang xem. Tắt bằng ./dung.sh
#   ./chay.sh                       đọc thẳng hai camera thật (nền và tường lưới in từ luoi_in/)
#   ./chay.sh --mo-phong            hai camera mô phỏng, hệ thống chạy trong hộp kín
#   ./chay.sh --ke-tay <thư mục>    camera thật, hai tờ lưới kẻ tay đã đo sẵn (thư mục có du_lieu/hai_cam.json)
# Thêm:  --ngang csi:1   camera ngang ở cổng CSI khác (mặc định csi:0)        --tren usb:/dev/video2   camera USB khác (mặc định cái đầu tiên)
#        --cong 8091     cổng trang xem                                      --moi                    bỏ số cân chỉnh cũ, làm lại từ đầu
# Mạng AI: chép mini_khoanh.engine vào du_lieu/mang, hoặc MANG=<thư mục có tệp đó> ./chay.sh
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=${PYTHON:-/usr/bin/python3}; KIEU=that; CONG=8091; NGANG=csi:0; TREN=usb; MOI=; TU=
while [ $# -gt 0 ]; do
  case "$1" in
    --mo-phong) KIEU=mo_phong;;
    --ke-tay) KIEU=ke_tay; TU=$(readlink -f "$2"); shift;;
    --ngang) NGANG=$2; shift;;
    --tren) TREN=$2; shift;;
    --cong) CONG=$2; shift;;
    --moi) MOI=1;;
    *) sed -n '2,9s/^# \{0,1\}//p' "$0"; exit 2;;
  esac
  shift
done
loi() { echo "$*" >&2; exit 1; }
mkdir -p tam chay
export MANG="${MANG:-$PWD/du_lieu/mang}"
[ -f "$MANG/mini_khoanh.engine" ] || loi "Thiếu mạng AI: chép mini_khoanh.engine vào du_lieu/mang, hoặc chỉ chỗ bằng MANG=<thư mục>."
MAY=dinh-vi; [ $KIEU = ke_tay ] && MAY=vien       # lưới chuẩn: một chương trình làm trọn; giấy kẻ tay: chương trình khoanh viền cùng phần Python
[ -x rust/target/release/$MAY ] || loi "Chưa dựng chương trình $MAY: (cd rust && cargo build --release --bin $MAY), chừng 5 phút."
"$PY" -c 'import cv2, numpy, scipy, tensorrt' 2>/dev/null || loi "Python $PY thiếu thư viện: cần cv2, numpy, scipy, tensorrt (JetPack có sẵn)."
[ -f tam/he_thong.pid ] && kill -0 "$(cat tam/he_thong.pid)" 2>/dev/null && loi "Hệ thống đang chạy rồi. Tắt bằng ./dung.sh trước."
ss -ltn "sport = :$CONG" | grep -q LISTEN && loi "Cổng $CONG đang có chương trình khác dùng. Chọn cổng khác bằng --cong."

if [ $KIEU = mo_phong ]; then
  [ -f mo_phong/san/canh.bin ] || { echo "Dựng cảnh lần đầu, chừng 40 giây"; "$PY" -B mo_phong/nuong.py || exit 1; }
  if ! curl -s -m 3 localhost:8090/that 2>/dev/null | grep -q '"y0"'; then       # cảnh chưa mở
    ss -ltn "sport = :8090" | grep -q LISTEN && loi "Cổng 8090 (cảnh mô phỏng) đang có chương trình khác dùng. Tắt nó trước."
    # nguồn mới hơn chương trình thì dựng lại (cargo tự biết), chừng nửa phút cho lần đầu
    (cd mo_phong && cargo build --release -q) 2> tam/dich_canh.log || { tail -n 5 tam/dich_canh.log; loi "Không dựng được cảnh mô phỏng, xem tam/dich_canh.log"; }
    setsid nohup mo_phong/target/release/canh-mo-phong > tam/canh.log 2>&1 < /dev/null & echo $! > tam/canh.pid
    for _ in $(seq 60); do curl -s -m 2 localhost:8090/that 2>/dev/null | grep -q '"y0"' && break; sleep .3; done
    curl -s -m 3 localhost:8090/that | grep -q '"y0"' || { tail -n 3 tam/canh.log; loi "Cảnh mô phỏng không mở được, xem tam/canh.log"; }
  fi
  BO=$PWD/chay/mo_phong
  setsid nohup "$PY" -B kiem_tra/hop.py --bo "$BO" --cong "$CONG" ${MOI:+--moi} > tam/he_thong.log 2>&1 < /dev/null & echo $! > tam/he_thong.pid
else
  # camera chỉ một chương trình dùng được mỗi lúc: ai đang giữ thì báo tên, không tự tắt của người khác
  if [ "${TREN%%:*}" = usb ]; then
    d=${TREN#usb}; d=${d#:}; d=${d:-$(ls /dev/v4l/by-id/usb-*-video-index0 2>/dev/null | head -1)}
    [ -e "$d" ] || loi "Chưa thấy camera USB."
    p=$(fuser "$(readlink -f "$d")" 2>/dev/null); [ -z "$p" ] || loi "Camera trên đang bị chương trình khác giữ: $(ps -o pid=,args= -p $p | cut -c1-120). Tắt nó trước."
  fi
  [ $KIEU = ke_tay ] && BO=$PWD/chay/ke_tay || BO=$PWD/chay/chuan
  [ -n "$MOI" ] && rm -rf "$BO"
  if [ $KIEU = ke_tay ]; then [ -f "$TU/du_lieu/hai_cam.json" ] || loi "Không thấy $TU/du_lieu/hai_cam.json"; export LUOI=ke_tay TU; fi
  export NGUON_NGANG=$NGANG NGUON_TREN=$TREN CONG BO
  setsid nohup "$PY" -B he_thong/chay.py > tam/he_thong.log 2>&1 < /dev/null & echo $! > tam/he_thong.pid
fi

echo "Đang mở, lần đầu phải tự cân chỉnh hai camera nên mất chừng nửa phút"
for i in $(seq 60); do
  sleep 1.5
  kill -0 "$(cat tam/he_thong.pid)" 2>/dev/null || { tail -n 5 tam/he_thong.log; loi "Hệ thống đã dừng, xem tam/he_thong.log"; }
  t=$(curl -s -m 3 "localhost:$CONG/trang_thai.json" | "$PY" -c '
import json, sys
try: j = json.load(sys.stdin)
except ValueError: sys.exit()
n, t = j.get("ngang") or {}, j.get("tren") or {}
print("xong" if j.get("da_can_chinh") and n.get("giay") and not t.get("loi") else "camera ngang: %s; camera trên: %s; %s" % (n.get("loi") or "%s hình/giây" % n.get("fps"), t.get("loi") or "%s hình/giây" % t.get("fps"), "đang cân chỉnh" if j.get("dang_can_chinh") else j.get("can_chinh") or "chờ cân chỉnh"))')
  [ "$t" = xong ] && break
  [ -n "$t" ] && [ "$t" != "$c" ] && { echo "  $t"; c=$t; }
done
ip=$(hostname -I | awk '{print $1}')
[ "$t" = xong ] && echo "Đã chạy: http://$ip:$CONG/" || echo "Chưa chạy được trọn vẹn ($t). Vẫn đang tự thử lại, xem tại http://$ip:$CONG/"
[ $KIEU = mo_phong ] && echo "Dời vật trong cảnh mô phỏng: http://$ip:8090/"
exit 0
