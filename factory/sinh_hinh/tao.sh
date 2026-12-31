#!/usr/bin/env bash
# Sinh (hoặc làm tiếp) bộ factory/du_lieu/gia_lap rồi gộp nhãn và kiểm. Một lệnh, chạy lại lúc nào cũng được.
#   ./tao.sh                                chạy ngay trong cửa sổ này
#   setsid nohup ./tao.sh > tam/chay.log 2>&1 &     chạy nền, tắt cửa sổ vẫn chạy tiếp; số tiến trình ở tam/chay.pid
# Thêm --tien_trinh N để đổi số tiến trình (mặc định 4, nhanh nhất trên Orin 8 GB), --so TRAIN VAL TEST để đổi số hình, --ra THU_MUC để đổi chỗ ghi. PY=... để dùng Python khác.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=${PY:-python3}; RA=()
for ((i = 1; i <= $#; i++)); do [ "${!i}" = --ra ] && { j=$((i + 1)); RA=(--ra "${!j}"); }; done      # kiem.py phải xem đúng thư mục vừa ghi
mkdir -p tam; xong=1
echo $$ > tam/chay.pid
for lan in 1 2 3; do                    # tiến trình con chết giữa chừng thì làm tiếp phần còn thiếu
    "$PY" tao.py "$@" && { xong=0; break; }
    echo "lượt $lan dừng sớm, làm tiếp"
done
rm -f tam/chay.pid
[ $xong = 0 ] || { echo "sinh hình chưa xong, xem lỗi ở trên"; exit 1; }
"$PY" kiem.py "${RA[@]}" > tam/kiem.log 2>&1; k=$?
echo "kiem.py kết thúc, mã $k (xem tam/kiem.log)"
exit $k
