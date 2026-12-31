/* Nén JPEG 4:2:2 theo từng hàng khối (nen_anh.c). */
#pragma once
#include <stdint.h>

/* Một hàng khối đã nén: ba đoạn bit, mỗi đoạn đứng sau một số DC để trống; ba số DC ở đầu hàng (sáng, Cb, Cr) và ba số DC cuối hàng. */
typedef struct { uint64_t *w; int co, n[3], tu[3]; int16_t dau[3], cuoi[3]; } Hang;

void na_san(void);                                                  /* dựng các bảng, gọi một lần */
/* Y: tám hàng sáng; C: tám hàng màu Cb Cr xen kẽ, mỗi cặp cho hai điểm ảnh ngang; w: bội của 16, nhiều nhất 1280 */
void na_hang(Hang *h, const uint8_t *const *Y, const uint8_t *const *C, int w);
/* n hàng khối thành một tệp JPEG w x cao. Trả về số byte, 0 là ra không đủ chỗ */
int na_ghep(const Hang *h, int n, int w, int cao, uint8_t *ra, int cap);
