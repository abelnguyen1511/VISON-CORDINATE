/* Nén ba lớp Y U V (dải đủ, 4:2:0) thành JPEG bằng libjpeg-turbo, đưa thẳng vào nên khỏi đổi sang RGB rồi đổi lại. */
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

/* y: mỗi hàng `buoc` byte, buoc là bội của 16 và >= w, số hàng là h làm tròn lên bội của 16; u, v: một nửa mỗi chiều.
   ra: vùng nhớ do malloc cấp, người gọi tự free. Trả về số byte, 0 nếu hỏng. */
unsigned long nen_jpeg(const uint8_t *y, const uint8_t *u, const uint8_t *v, int w, int h, int buoc, int chat_luong, uint8_t **ra) {
    struct jpeg_compress_struct c;
    struct loi l;
    unsigned long n = 0;
    *ra = NULL;
    c.err = jpeg_std_error(&l.m);
    l.m.error_exit = thoat;
    l.m.output_message = im_lang;
    jpeg_create_compress(&c);
    if (setjmp(l.ve)) {
        jpeg_destroy_compress(&c);
        free(*ra);
        *ra = NULL;
        return 0;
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
    /* mỗi lần đưa vào 16 dòng Y, 8 dòng U, 8 dòng V; libjpeg chỉ đọc chứ không sửa */
    JSAMPROW a[16], b[8], d[8];
    JSAMPARRAY p[3] = {a, b, d};
    for (int j = 0; j < h; j += 16) {
        for (int i = 0; i < 16; i++) a[i] = (JSAMPROW)y + (size_t)(j + i) * buoc;
        for (int i = 0; i < 8; i++) b[i] = (JSAMPROW)u + (size_t)(j / 2 + i) * (buoc / 2), d[i] = (JSAMPROW)v + (size_t)(j / 2 + i) * (buoc / 2);
        jpeg_write_raw_data(&c, p, 16);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    return n;
}
