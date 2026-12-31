/* Giải nén JPEG của camera trên ra thẳng ba lớp Y Cb Cr, khỏi đổi sang RGB rồi lại đổi về ảnh xám. Dùng chung bản libjpeg nối tĩnh với nen.c. */
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <jpeglib.h>

struct loi {
    struct jpeg_error_mgr m;
    jmp_buf ve;
};
static void thoat(j_common_ptr c) { longjmp(((struct loi *)c->err)->ve, 1); }
static void im_lang(j_common_ptr c) { (void)c; }
/* dữ liệu hỏng giữa chừng: libjpeg chỉ cảnh báo rồi tự lấp bừa. Hình đó không dùng để đo được, coi như hỏng */
static void canh_bao(j_common_ptr c, int muc) { if (muc < 0) longjmp(((struct loi *)c->err)->ve, 1); }

/* y: w x h; u, v: cw x ch (ghi ra), chỗ chứa mỗi lớp ít nhất w x h byte. w, h phải là bội của 16. 1: được, 0: hình hỏng hoặc khác cỡ. */
int jpg_ba_lop(const uint8_t *b, unsigned long n, int w, int h, uint8_t *y, uint8_t *u, uint8_t *v, int *cw, int *ch) {
    struct jpeg_decompress_struct c;
    struct loi l;
    c.err = jpeg_std_error(&l.m);
    l.m.error_exit = thoat; l.m.output_message = im_lang; l.m.emit_message = canh_bao;
    if (setjmp(l.ve)) { jpeg_destroy_decompress(&c); return 0; }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, (uint8_t *)b, n);
    jpeg_read_header(&c, TRUE);
    int hy = c.comp_info[0].h_samp_factor, vy = c.comp_info[0].v_samp_factor;
    if ((int)c.image_width != w || (int)c.image_height != h || w % 16 || h % 16 || c.num_components != 3 || c.jpeg_color_space != JCS_YCbCr || hy > 2 || vy > 2 || c.max_h_samp_factor != hy || c.max_v_samp_factor != vy ||
        c.comp_info[1].h_samp_factor != 1 || c.comp_info[1].v_samp_factor != 1 || c.comp_info[2].h_samp_factor != 1 || c.comp_info[2].v_samp_factor != 1) { jpeg_destroy_decompress(&c); return 0; }
    c.raw_data_out = TRUE;
    jpeg_start_decompress(&c);
    *cw = w / hy; *ch = h / vy;
    JSAMPROW a[16], p[8], q[8];
    JSAMPARRAY r[3] = {a, p, q};
    for (int j = 0; j < h; j += 8 * vy) {
        for (int i = 0; i < 8 * vy; i++) a[i] = y + (size_t)(j + i) * w;
        for (int i = 0; i < 8; i++) p[i] = u + (size_t)(j / vy + i) * *cw, q[i] = v + (size_t)(j / vy + i) * *cw;
        jpeg_read_raw_data(&c, r, 8 * vy);
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    return 1;
}

/* Ảnh xám nhỏ đi tám lần (mỗi điểm là trung bình một ô 8 x 8): chỉ để biết hình có đổi không, rẻ hơn giải nén cả hình nhiều. */
int jpg_xam8(const uint8_t *b, unsigned long n, uint8_t *ra, int w8, int h8) {
    struct jpeg_decompress_struct c;
    struct loi l;
    c.err = jpeg_std_error(&l.m);
    l.m.error_exit = thoat; l.m.output_message = im_lang; l.m.emit_message = canh_bao;
    if (setjmp(l.ve)) { jpeg_destroy_decompress(&c); return 0; }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, (uint8_t *)b, n);
    jpeg_read_header(&c, TRUE);
    c.out_color_space = JCS_GRAYSCALE; c.scale_num = 1; c.scale_denom = 8;
    jpeg_start_decompress(&c);
    if ((int)c.output_width != w8 || (int)c.output_height != h8) { jpeg_destroy_decompress(&c); return 0; }
    while (c.output_scanline < c.output_height) { JSAMPROW r = ra + (size_t)c.output_scanline * w8; jpeg_read_scanlines(&c, &r, 1); }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    return 1;
}
