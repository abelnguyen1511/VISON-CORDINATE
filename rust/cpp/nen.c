/* Nén ảnh NV12 (Y, UV dải hẹp) thành JPEG bằng libjpeg-turbo, đưa thẳng ba lớp Y U V vào nên khỏi đổi sang RGB rồi đổi lại. */
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <jpeglib.h>

struct loi {
    struct jpeg_error_mgr m;
    jmp_buf ve;
};

static void thoat(j_common_ptr c) {
    longjmp(((struct loi *)c->err)->ve, 1);
}

static void im_lang(j_common_ptr c) {
    (void)c;
}

/* ra: vùng nhớ do malloc cấp, người gọi tự free. Trả về số byte, 0 nếu hỏng. */
unsigned long nen_jpeg(const uint8_t *y, const uint8_t *uv, int w, int h, int buoc, int chat_luong, uint8_t **ra) {
    struct jpeg_compress_struct c;
    struct loi l;
    unsigned long n = 0;
    uint8_t *volatile dem = NULL;
    *ra = NULL;
    c.err = jpeg_std_error(&l.m);
    l.m.error_exit = thoat;
    l.m.output_message = im_lang;
    jpeg_create_compress(&c);
    if (setjmp(l.ve)) {
        jpeg_destroy_compress(&c);
        free(dem);
        free(*ra);
        *ra = NULL;
        return 0;
    }
    /* JPEG dùng dải đủ 0..255, camera cho dải hẹp */
    static uint8_t ry[256], rc[256];
    static int co;
    if (!co) {
        for (int i = 0; i < 256; i++) {
            int a = ((i - 16) * 255 + 109) / 219, b = ((i - 128) * 255 + (i < 128 ? -112 : 112)) / 224 + 128;
            ry[i] = a < 0 ? 0 : a > 255 ? 255 : a;
            rc[i] = b < 0 ? 0 : b > 255 ? 255 : b;
        }
        co = 1;
    }
    jpeg_mem_dest(&c, ra, &n);
    c.image_width = w;
    c.image_height = h;
    c.input_components = 3;
    c.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, chat_luong, TRUE);
    c.raw_data_in = TRUE;
    c.dct_method = JDCT_IFAST;
    c.comp_info[0].h_samp_factor = c.comp_info[0].v_samp_factor = 2;
    c.comp_info[1].h_samp_factor = c.comp_info[1].v_samp_factor = 1;
    c.comp_info[2].h_samp_factor = c.comp_info[2].v_samp_factor = 1;
    jpeg_start_compress(&c, TRUE);
    /* mỗi lần đưa vào 16 dòng Y, 8 dòng U, 8 dòng V, bề ngang làm tròn lên bội của 16 */
    int W = (w + 15) & ~15;
    dem = malloc((size_t)W * 24);
    JSAMPROW a[16], b[8], d[8];
    JSAMPARRAY p[3] = {a, b, d};
    for (int i = 0; i < 16; i++) a[i] = dem + (size_t)i * W;
    for (int i = 0; i < 8; i++) b[i] = dem + (size_t)W * 16 + (size_t)i * W, d[i] = b[i] + W / 2;
    for (int j = 0; j < h; j += 16) {
        for (int i = 0; i < 16; i++) {
            const uint8_t *s = y + (size_t)(j + i < h ? j + i : h - 1) * buoc;
            for (int x = 0; x < w; x++) a[i][x] = ry[s[x]];
            for (int x = w; x < W; x++) a[i][x] = a[i][w - 1];
        }
        for (int i = 0; i < 8; i++) {
            const uint8_t *s = uv + (size_t)((j / 2 + i) < h / 2 ? j / 2 + i : h / 2 - 1) * buoc;
            for (int x = 0; x < w / 2; x++) b[i][x] = rc[s[2 * x]], d[i][x] = rc[s[2 * x + 1]];
            for (int x = w / 2; x < W / 2; x++) b[i][x] = b[i][w / 2 - 1], d[i][x] = d[i][w / 2 - 1];
        }
        jpeg_write_raw_data(&c, p, 16);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    free(dem);
    return n;
}
