/* Đọc camera USB kiểu MJPG qua V4L2: hình JPEG lấy nguyên như camera gửi, không giải nén. */
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define SO 4
typedef struct { int fd, dang; struct { void *p; size_t n; } b[SO]; int so; } Usb;

static int goi(int fd, unsigned long k, void *a) { int r; do r = ioctl(fd, k, a); while (r < 0 && errno == EINTR); return r; }

void usb_dong(Usb *u) {
    if (!u) return;
    int k = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (u->dang) goi(u->fd, VIDIOC_STREAMOFF, &k);
    for (int i = 0; i < u->so; i++) munmap(u->b[i].p, u->b[i].n);
    close(u->fd);
    free(u);
}

Usb *usb_mo(const char *ten, int w, int h, int fps, char *loi, int nl) {
    Usb *u = calloc(1, sizeof *u);
    u->fd = open(ten, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (u->fd < 0) { snprintf(loi, nl, "không mở được %s: %s", ten, strerror(errno)); free(u); return 0; }
#define HONG(...) do { snprintf(loi, nl, __VA_ARGS__); usb_dong(u); return 0; } while (0)
    struct v4l2_format f = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
    f.fmt.pix.width = w; f.fmt.pix.height = h; f.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG; f.fmt.pix.field = V4L2_FIELD_ANY;
    if (goi(u->fd, VIDIOC_S_FMT, &f) < 0) HONG("%s: %s", ten, errno == EBUSY ? "chương trình khác đang dùng camera" : strerror(errno));
    if ((int)f.fmt.pix.width != w || (int)f.fmt.pix.height != h || f.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG) HONG("camera USB không đưa được hình MJPG %dx%d (đưa %dx%d)", w, h, f.fmt.pix.width, f.fmt.pix.height);
    struct v4l2_streamparm s = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
    s.parm.capture.timeperframe.numerator = 1; s.parm.capture.timeperframe.denominator = fps;
    goi(u->fd, VIDIOC_S_PARM, &s);                      /* camera không cho đặt nhịp thì dùng nhịp sẵn có của nó */
    struct v4l2_requestbuffers r = {.count = SO, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP};
    if (goi(u->fd, VIDIOC_REQBUFS, &r) < 0 || r.count < 2) HONG("%s: không xin được bộ nhớ hình: %s", ten, errno == EBUSY ? "chương trình khác đang dùng camera" : strerror(errno));
    for (unsigned i = 0; i < r.count && i < SO; i++) {
        struct v4l2_buffer b = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP, .index = i};
        if (goi(u->fd, VIDIOC_QUERYBUF, &b) < 0) HONG("%s: %s", ten, strerror(errno));
        void *p = mmap(0, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, u->fd, b.m.offset);
        if (p == MAP_FAILED) HONG("%s: %s", ten, strerror(errno));
        u->b[i].p = p; u->b[i].n = b.length; u->so = i + 1;
        if (goi(u->fd, VIDIOC_QBUF, &b) < 0) HONG("%s: %s", ten, strerror(errno));
    }
    int k = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (goi(u->fd, VIDIOC_STREAMON, &k) < 0) HONG("%s: %s", ten, errno == EBUSY ? "chương trình khác đang dùng camera" : strerror(errno));
    u->dang = 1;
    return u;
}

/* Chờ khung kế tiếp rồi chép vào ra (chứa được co byte). Trả về số byte, 0 nếu khung này hỏng, -1 nếu mất camera. */
long usb_doc(Usb *u, uint8_t *ra, size_t co, int ms) {
    struct pollfd p = {u->fd, POLLIN, 0};
    int k = poll(&p, 1, ms);
    if (k <= 0 || !(p.revents & POLLIN)) return k < 0 && errno == EINTR ? 0 : -1;
    struct v4l2_buffer b = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP};
    if (goi(u->fd, VIDIOC_DQBUF, &b) < 0) return errno == EAGAIN || errno == EIO ? 0 : -1;
    long n = (b.flags & V4L2_BUF_FLAG_ERROR) || b.index >= (unsigned)u->so || b.bytesused > co ? 0 : (long)b.bytesused;
    if (n) memcpy(ra, u->b[b.index].p, n);
    return goi(u->fd, VIDIOC_QBUF, &b) < 0 ? -1 : n;
}
