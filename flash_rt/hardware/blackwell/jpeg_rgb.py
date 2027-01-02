"""JPEG frames decoded to RGB on the device with libjpeg's pixels.

``JpegRgb.decode`` returns, per image, a uint8 ``[H, W, 3]`` device tensor equal bit for bit to
``numpy.array(PIL.Image.open(...))`` -- libjpeg(-turbo)'s default decode -- or ``None`` for a stream outside the plain
case (not baseline, another sampling or color space, corrupt), which the caller decodes with the reference decoder.

The whole decode runs on the device (``csrc/hybrid_sm100/jpeg_rgb.cu``): the entropy decode a thread per 1024 bits of
the scan, in passes until the threads agree on where each piece starts (a textured picture at quality 85 needs up to
about 7; a large flat area makes the code stream periodic and takes more), then the inverse DCT, chroma upsampling
and color conversion. The host removes the stuffed bytes and builds the code tables. A scan with restart markers, a
small one (SMALL_BITS), or one whose pieces still disagree after ``rounds`` rounds of ``passes`` is entropy-decoded
on the host (same result).

``JpegRgb.begin`` launches the first round of a decode and returns; ``Batch.finish`` waits for it, runs the rounds that
are still needed and returns the frames, possibly on another thread. ``decode`` is the two in one.
"""
from __future__ import annotations

import ctypes
import sys
import threading

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

TAB_BYTES = 1424          # a code table of frt_hy_jpeg_stream
PIECE_BITS = 1024         # bits of the scan per thread
PASSES = 8                # entropy passes of a round after the first pass (each lets the agreement reach further)
ROUNDS = 4                # rounds before an image whose pieces still disagree goes to the host's entropy decode
SMALL_BITS = 8 * 24576    # a scan below this is entropy-decoded on the host: it costs little there, and the scans of
                          # near-uniform pictures (the ones this small) are the periodic ones that agree slowly


class JpegInfo(ctypes.Structure):
    """frt_hy_jpeg_info (csrc/hybrid_sm100/jpeg_rgb.h)."""
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("hs", ctypes.c_int), ("vs", ctypes.c_int),
                ("bw", ctypes.c_int * 3), ("bh", ctypes.c_int * 3), ("off", ctypes.c_int * 3), ("ncoef", ctypes.c_int),
                ("q", (ctypes.c_uint16 * 64) * 3)]


class JpegJob(ctypes.Structure):
    """frt_hy_jpeg_job."""
    _fields_ = [("info", ctypes.POINTER(JpegInfo)), ("coef", ctypes.c_void_p), ("word0", ctypes.c_int),
                ("nbits", ctypes.c_int), ("dc0", ctypes.c_int * 3)]


_LIB = None


def use_library(lib):
    """Decoders built from here on call `lib` (a ctypes library with the frt_hy_jpeg_* entries: a build of
    csrc/hybrid_sm100/jpeg_rgb.cu on its own, for a card whose hybrid library does not carry it); None: the bound
    hybrid library again."""
    global _LIB
    _LIB = lib


def available(lib=None) -> bool:
    """The library has the decoder."""
    return hasattr(lib or _LIB or hy.lib(), "frt_hy_jpeg_stream")


def _bind(lib):
    if getattr(lib, "_jpeg_bound", False):
        return
    P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    lib.frt_hy_jpeg_coefficients.argtypes = [P, Z, P, P, Z]
    lib.frt_hy_jpeg_stream.argtypes = [P, Z, P, P, Z, P, P]
    lib.frt_hy_jpeg_pieces.argtypes = [P, I]
    lib.frt_hy_jpeg_scan.argtypes = [P, I, P, P, P, P, P, I, P, P]
    lib.frt_hy_jpeg_write.argtypes = [P, I, P, P, P, P, P, P, P, P]
    lib.frt_hy_jpeg_rgb.argtypes = [P, P, P, P, P, P, P, P]
    for f in ("coefficients", "stream", "pieces", "scan", "write", "rgb"):
        getattr(lib, "frt_hy_jpeg_" + f).restype = I
    if hasattr(lib, "frt_hy_cumsum_i32"):               # csrc/hybrid_sm100/cumsum_i32.cu
        lib.frt_hy_cumsum_i32.argtypes = [P, P, I, P]
        lib.frt_hy_cumsum_i32.restype = I
    lib._jpeg_bound = True


class Batch:
    """A decode JpegRgb.begin() launched: finish() -> what decode() returns for its payloads (the same list every time)."""

    def __init__(self, dec, payloads):
        self.dec, self.payloads = dec, payloads
        self.out = [None] * len(payloads)
        self.open = True                     # the decoder's buffers are this batch's

    def finish(self) -> list:
        with self.dec.lock:
            if self.open:
                self.dec._finish(self)
        return self.out


class JpegRgb:
    """Decoder for up to `images` (<= 4) JPEGs at a time of at most max_pixels (height x width) each.

    ``counts`` tallies how the images were decoded: "device" (entropy decode on the device), "host" (entropy decode on
    the host: restart markers, or the pieces did not agree) and "reference" (not taken)."""

    def __init__(self, images: int = 3, max_pixels: int = 1 << 20, device="cuda", lib=None, passes: int = PASSES,
                 rounds: int = ROUNDS):
        if not 1 <= images <= 4:
            raise ValueError("JpegRgb decodes 1..4 images at a time")
        self.lib = lib or _LIB or hy.lib()
        _bind(self.lib)
        self.device = dev = torch.device(device)
        self.passes, self.rounds = passes, rounds
        self.n = images
        # whole MCUs of 16 x 16 at 4:4:4 bound every sampling this decoder takes
        blocks = 3 * ((max_pixels // 64) + 4 * int(max_pixels ** 0.5) + 64)
        self.cap = 64 * blocks
        self.wcap = max_pixels // 2 + 4096          # words of a scan: 2 bytes a pixel is far above any quality
        pieces = images * (self.wcap * 32 // PIECE_BITS + 1)
        i16, i32, i64, u8 = torch.int16, torch.int32, torch.int64, torch.uint8
        self.h_words = torch.empty(images * self.wcap, dtype=i32).pin_memory()
        self.h_tabs = torch.empty(images * 6 * TAB_BYTES, dtype=u8).pin_memory()
        self.h_coef = torch.empty(self.cap, dtype=i16).pin_memory()
        self.d_words = torch.empty(images * self.wcap, dtype=i32, device=dev)
        self.d_tabs = torch.empty(images * 6 * TAB_BYTES, dtype=u8, device=dev)
        self.state = [torch.zeros(pieces, dtype=i64, device=dev) for _ in range(2)]
        self.nblk = torch.zeros(pieces, dtype=i32, device=dev)
        self.first = torch.zeros(pieces, dtype=i32, device=dev)
        self.dcdiff = torch.zeros(images * blocks, dtype=i32, device=dev)
        self.dcs = torch.zeros(images * blocks, dtype=i32, device=dev)
        self.flags = torch.zeros(8, dtype=i32, device=dev)    # per image: pieces disagree | outside the exact bounds
        self.h_flags = torch.zeros(8, dtype=i32).pin_memory()
        self.changed = torch.zeros(1, dtype=i32, device=dev)
        self.coef = [torch.empty(self.cap, dtype=i16, device=dev) for _ in range(images)]
        self.planes = [torch.empty(self.cap, dtype=u8, device=dev) for _ in range(images)]
        self.info = [JpegInfo() for _ in range(images)]
        self.stream = torch.cuda.Stream(dev)
        self.counts = {"device": 0, "host": 0, "reference": 0}
        self.lock = threading.RLock()        # one batch at a time in the buffers; begin() and finish() on any thread
        self._frames, self._frames_lock = {}, threading.Lock()   # frame buffers by (height, width), see _frame
        self._open = None                    # ... this one

    # ---------------------------------------------------------------------------------------------- pieces of a decode
    def _frame(self, height: int, width: int):
        """The buffer of a frame [height, width, 3]: one made for an earlier frame that no one holds any more, else a new
        one. Whoever was given a frame holds the tensor itself (a server: the frames of its last observations), so a
        buffer is taken again when the tensor would have been freed -- and a request makes no device allocation. A
        torch.empty here, on this decoder's stream, goes to the device's allocator whenever the stream's pool has no
        free block of the size, and in a serving process that call was seen to take 3.5 to 4 s, with every client
        waiting behind it."""
        with self._frames_lock:
            pool = self._frames.setdefault((height, width), [])
            for t in pool:
                if sys.getrefcount(t) == 3:          # the pool, this name, the call's argument: no holder
                    return t
            t = torch.empty(height, width, 3, dtype=torch.uint8, device=self.device)
            pool.append(t)
            return t

    def reserve(self, shapes, frames: int = 3):
        """Before serving: `frames` buffers for every (height, width) of shapes -- a camera's frames that are held at
        one time: for a server the observation in its turn, the last one it compares the next with, and
        one more under way. A decode of frames of these sizes then makes no device allocation however many are held, up
        to that number."""
        with self._frames_lock:
            for h, w in shapes:
                pool = self._frames.setdefault((h, w), [])
                pool += [torch.empty(h, w, 3, dtype=torch.uint8, device=self.device) for _ in range(frames)]

    def _rgb(self, i: int, dcs=None, dc0=None, flag: int = 0):
        info = self.info[i]
        frame = self._frame(info.height, info.width)
        rc = self.lib.frt_hy_jpeg_rgb(ctypes.byref(info), self.coef[i].data_ptr(), self.planes[i].data_ptr(),
                                      frame.data_ptr(), dcs, dc0, flag, self.stream.cuda_stream)
        if rc:
            raise RuntimeError(f"frt_hy_jpeg_rgb failed ({rc})")
        return frame

    def _host(self, i: int, data):
        """Entropy decode on the host, the rest on the device; None: not this decoder's stream."""
        if self.lib.frt_hy_jpeg_coefficients(data, len(data), ctypes.byref(self.info[i]), self.h_coef.data_ptr(), self.cap):
            return None
        k = self.info[i].ncoef
        with torch.cuda.stream(self.stream):
            self.coef[i][:k].copy_(self.h_coef[:k], non_blocking=True)
            frame = self._rgb(i)
        self.stream.synchronize()          # h_coef is reused by the next image
        return frame

    def _entropy(self, jobs, k: int, ndc: int, passes: int, fresh: bool, count_changes: bool = False):
        """Entropy passes over the batch on the device (inside self.stream), then the pass that writes the
        coefficients and the DC prefix sums. fresh: the first round (else the passes go on from the last round's
        state). Returns the pieces whose end moved in each pass when count_changes (a readback per pass: for
        measuring how many passes images need)."""
        lib, s = self.lib, self.stream.cuda_stream
        pieces = lib.frt_hy_jpeg_pieces(jobs, k)
        w, t = self.d_words.data_ptr(), self.d_tabs.data_ptr()
        a, b = self.state
        moved = []
        if fresh:
            lib.frt_hy_jpeg_scan(jobs, k, w, t, b.data_ptr(), a.data_ptr(), self.nblk.data_ptr(), 1, None, s)
        for _ in range(passes):
            if count_changes:
                self.changed.zero_()
            lib.frt_hy_jpeg_scan(jobs, k, w, t, a.data_ptr(), b.data_ptr(), self.nblk.data_ptr(), 0,
                                 self.changed.data_ptr() if count_changes else None, s)
            a, b = b, a
            if count_changes:
                moved.append(int(self.changed.item()))
        self.state = [a, b]
        self.flags.zero_()
        self._cumsum(self.nblk, self.first, pieces, s)
        lib.frt_hy_jpeg_write(jobs, k, w, t, a.data_ptr(), self.nblk.data_ptr(), self.first.data_ptr(),
                              self.dcdiff.data_ptr(), self.flags.data_ptr(), s)
        self._cumsum(self.dcdiff, self.dcs, ndc, s)
        return moved

    def _cumsum(self, src, dst, n: int, stream: int):
        """dst[:n] = the prefix sums of src[:n], on the library's kernel: torch.cumsum takes its scratch from the
        device's allocator at every call, and a frame's decode would then ask the driver for memory."""
        if n < 1:
            return
        f = getattr(self.lib, "frt_hy_cumsum_i32", None)
        if f is None:                                  # (a library built before that kernel)
            torch.cumsum(src[:n], 0, dtype=torch.int32, out=dst[:n])
        elif f(src.data_ptr(), dst.data_ptr(), n, stream):
            raise RuntimeError("frt_hy_cumsum_i32 failed")

    # ---------------------------------------------------------------------------------------------------------- decode
    def decode(self, payloads, passes: int | None = None, count_changes: bool = False) -> list:
        """One entry per payload: the frame [H, W, 3] uint8 on the device, or None (not taken). Returns after the
        frames are written."""
        with self.lock:
            return self.begin(payloads, passes, count_changes).finish()

    def begin(self, payloads, passes: int | None = None, count_changes: bool = False) -> Batch:
        """decode() up to the launch of its first round on the device. A batch that is still open is finished first."""
        n = len(payloads)
        if n > self.n:
            raise ValueError(f"JpegRgb was built for {self.n} images at a time")
        with self.lock:
            if self._open is not None:
                self._open.finish()
            b = self._open = Batch(self, payloads)
            try:
                self._begin(b, self.passes if passes is None else passes, count_changes)
            except BaseException:
                b.open, self._open = False, None
                raise
            return b

    def _begin(self, b: Batch, passes: int, count_changes: bool):
        lib = self.lib
        b.passes, b.count_changes = passes, count_changes
        b.jobs = jobs = (JpegJob * 4)()
        b.dev_imgs, b.host_imgs = dev_imgs, host_imgs = [], []
        nwords = ndc = 0
        nbits = ctypes.c_int()
        hw, ht = self.h_words.data_ptr(), self.h_tabs.data_ptr()
        for i, data in enumerate(b.payloads):
            k = len(dev_imgs)
            rc = lib.frt_hy_jpeg_stream(data, len(data), ctypes.byref(self.info[i]), hw + 4 * nwords, self.wcap,
                                        ctypes.byref(nbits), ht + k * 6 * TAB_BYTES)
            if rc == 0 and self.info[i].ncoef > self.cap:
                continue                                # larger than this decoder was built for
            if rc in (2, 4) or (rc == 0 and nbits.value < SMALL_BITS):
                host_imgs.append(i)
            elif rc == 0:
                info, j = self.info[i], jobs[k]
                j.info, j.coef, j.word0, j.nbits = ctypes.pointer(info), self.coef[i].data_ptr(), nwords, nbits.value
                mcus = info.bw[1] * info.bh[1]
                for c, cnt in enumerate((mcus * info.hs * info.vs, mcus, mcus)):
                    j.dc0[c] = ndc
                    ndc += cnt
                nwords += (nbits.value + 31) // 32 + 2
                dev_imgs.append(i)
        b.ndc, b.rnd = ndc, 0
        b.todo = list(range(len(dev_imgs)))             # batch positions whose frame is not there yet
        self.moved = []
        if dev_imgs:
            k = len(dev_imgs)
            with torch.cuda.stream(self.stream):
                self.d_words[:nwords].copy_(self.h_words[:nwords], non_blocking=True)
                self.d_tabs[: k * 6 * TAB_BYTES].copy_(self.h_tabs[: k * 6 * TAB_BYTES], non_blocking=True)
            if self.rounds > 0:
                self._round(b)

    def _round(self, b: Batch):
        """A round of entropy passes, and the frames of the images that had none yet; launched."""
        with torch.cuda.stream(self.stream):
            for q in b.todo:
                i = b.dev_imgs[q]
                self.coef[i][: self.info[i].ncoef].zero_()
            self.moved += self._entropy(b.jobs, len(b.dev_imgs), b.ndc, b.passes, b.rnd == 0, b.count_changes)
            dcs, flags = self.dcs.data_ptr(), self.flags.data_ptr()
            for q in b.todo:
                b.out[b.dev_imgs[q]] = self._rgb(b.dev_imgs[q], dcs, b.jobs[q].dc0, flags + 4 * (4 + q))
            # read back on this decoder's stream: on the caller's (the default stream, where a model's graphs
            # may be running) the copy would wait for whatever is in flight there
            self.h_flags.copy_(self.flags, non_blocking=True)
        b.rnd += 1

    def _finish(self, b: Batch):
        try:
            while b.todo and b.rnd:
                self.stream.synchronize()
                f = self.h_flags.tolist()
                again = []
                for q in b.todo:
                    i = b.dev_imgs[q]
                    if f[q]:                            # its pieces do not agree yet (its coefficients mean nothing)
                        b.out[i] = None
                        again.append(q)
                    elif f[4 + q]:                      # outside the bounds within which the pixels are libjpeg's
                        b.out[i] = None
                    else:
                        self.counts["device"] += 1
                self.rounds_used = b.rnd
                b.todo = again
                if b.rnd >= self.rounds:
                    break
                if again:
                    self._round(b)
            for i in b.host_imgs + [b.dev_imgs[q] for q in b.todo]:
                b.out[i] = self._host(i, b.payloads[i])
                self.counts["host"] += b.out[i] is not None
            self.counts["reference"] += sum(o is None for o in b.out)
        finally:
            b.open, self._open = False, None
