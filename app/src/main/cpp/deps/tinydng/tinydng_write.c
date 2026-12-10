/*
 * tinydng_write.c - uncompressed TIFF/DNG writer (single image) + the
 * streaming/tiled writer (tinydng_writer_*).
 * SPDX-License-Identifier: MIT
 */
/* Feature-test macros must precede all system includes so that POSIX
   fseeko/ftello are visible even under a strict -std=c11 compile. */
#if !defined(_WIN32)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif

#include "td_internal.h"
#include "tiny_dng_ljpeg92_v2.h"

#ifdef TINYDNG_HAVE_JXL
#include <jxl/encode.h>
#include <jxl/resizable_parallel_runner.h>
#endif

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

/* TIFF photometric */
#define TD_PHOTO_MINISBLACK 1u
#define TD_PHOTO_RGB 2u
#define TD_PHOTO_CFA 32803u

#define TD_WMAX_ENTRIES 64
#define TD_WMAX_EXTRAS (256u * 1024u)

static void* tdw_lj92_ctx_alloc(void* user, size_t size) {
  return td_ctx_alloc((tinydng_context*)user, size, NULL);
}

static void tdw_lj92_ctx_free(void* user, void* ptr) {
  td_ctx_free((tinydng_context*)user, ptr);
}

typedef struct td_wentry {
  uint16_t tag;
  uint16_t type;
  uint64_t count;
  uint8_t value[8];   /* inline value (LE-agnostic; see below)        */
  size_t ext_len;     /* >0 => value is out-of-line, serialized in `ext`  */
  const uint8_t *ext; /* points into the extras buffer                    */
} td_wentry;

typedef struct td_writer {
  int big_endian;
  int bigtiff;
  td_wentry entries[TD_WMAX_ENTRIES];
  size_t entry_count;
  uint8_t *extras; /* serialized out-of-line values */
  size_t extras_len;
  size_t extras_cap;
  tinydng_context *ctx;
  int failed;
} td_writer;

static void td_put16(uint8_t *p, uint16_t v, int be) {
  if (be) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
  } else {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
  }
}

static void td_put32(uint8_t *p, uint32_t v, int be) {
  if (be) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
  } else {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
  }
}

static void td_put64(uint8_t *p, uint64_t v, int be) {
  if (be) {
    p[0] = (uint8_t)(v >> 56);
    p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40);
    p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24);
    p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >> 8);
    p[7] = (uint8_t)v;
  } else {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
  }
}

/* Append serialized bytes to the extras buffer; returns pointer or NULL. */
static const uint8_t *td_extras_put(td_writer *w, const uint8_t *bytes,
                                    size_t len) {
  size_t padded;
  if (!td_safe_add_size(len, 1u, &padded)) {
    w->failed = 1;
    return NULL;
  }
  padded &= ~(size_t)1u; /* word-align */
  const uint8_t *ret;
  if (padded > w->extras_cap || w->extras_len > w->extras_cap - padded) {
    w->failed = 1;
    return NULL;
  }
  ret = w->extras + w->extras_len;
  memcpy(w->extras + w->extras_len, bytes, len);
  if (padded > len) {
    w->extras[w->extras_len + len] = 0;
  }
  w->extras_len += padded;
  return ret;
}

/* Add a tag whose value bytes are already serialized in target endianness. */
static void td_add(td_writer *w, uint16_t tag, uint16_t type, uint64_t count,
                   const uint8_t *vbytes, size_t vlen) {
  td_wentry *e;
  size_t inline_cap = w->bigtiff ? 8u : 4u;
  if (w->failed || w->entry_count >= TD_WMAX_ENTRIES) {
    w->failed = 1;
    return;
  }
  e = &w->entries[w->entry_count++];
  e->tag = tag;
  e->type = type;
  e->count = count;
  e->ext_len = 0;
  e->ext = NULL;
  memset(e->value, 0, 8);
  if (vlen <= inline_cap) {
    memcpy(e->value, vbytes, vlen);
  } else {
    e->ext = td_extras_put(w, vbytes, vlen);
    e->ext_len = vlen;
  }
}

static void td_add_short(td_writer *w, uint16_t tag, uint16_t v) {
  uint8_t b[2];
  td_put16(b, v, w->big_endian);
  td_add(w, tag, TD_TYPE_SHORT, 1, b, 2);
}

static void td_add_long(td_writer *w, uint16_t tag, uint32_t v) {
  uint8_t b[4];
  td_put32(b, v, w->big_endian);
  td_add(w, tag, TD_TYPE_LONG, 1, b, 4);
}

static void td_add_long8(td_writer *w, uint16_t tag, uint64_t v) {
  uint8_t b[8];
  td_put64(b, v, w->big_endian);
  td_add(w, tag, TD_TYPE_LONG8, 1, b, 8);
}

static void td_add_shorts(td_writer *w, uint16_t tag, const uint16_t *v,
                          uint32_t n) {
  uint8_t tmp[64];
  uint32_t i;
  /* Compare in size_t: a uint32 multiply could wrap and skip the bound. */
  if ((size_t)n * 2u > sizeof(tmp)) {
    w->failed = 1;
    return;
  }
  for (i = 0; i < n; i++) {
    td_put16(tmp + i * 2u, v[i], w->big_endian);
  }
  td_add(w, tag, TD_TYPE_SHORT, n, tmp, (size_t)n * 2u);
}

static void td_add_longs(td_writer *w, uint16_t tag, const uint32_t *v,
                         uint32_t n) {
  uint8_t tmp[128];
  uint32_t i;
  if ((size_t)n * 4u > sizeof(tmp)) {
    w->failed = 1;
    return;
  }
  for (i = 0; i < n; i++) {
    td_put32(tmp + i * 4u, v[i], w->big_endian);
  }
  td_add(w, tag, TD_TYPE_LONG, n, tmp, (size_t)n * 4u);
}

static void td_add_bytes(td_writer *w, uint16_t tag, const uint8_t *v,
                         uint32_t n) {
  td_add(w, tag, TD_TYPE_BYTE, n, v, n);
}

/* Doubles -> SRATIONAL (num/den) with fixed denominator. The double->int32
 * conversion is saturated: a NaN/Inf or out-of-range caller value would be
 * undefined behavior (C11 6.3.1.4) as a plain cast. */
static void td_add_srationals(td_writer *w, uint16_t tag, const double *v,
                              uint32_t n) {
  uint8_t tmp[128];
  uint32_t i;
  const int32_t den = 1000000;
  if ((size_t)n * 8u > sizeof(tmp)) {
    w->failed = 1;
    return;
  }
  for (i = 0; i < n; i++) {
    int32_t num;
    double d = v[i] * (double)den;
    if (!(d == d)) { /* NaN */
      num = 0;
    } else if (d >= 2147483647.0) {
      num = INT32_MAX;
    } else if (d <= -2147483648.0) {
      num = (-2147483647 - 1);
    } else {
      num = (int32_t)d;
    }
    td_put32(tmp + i * 8u, (uint32_t)num, w->big_endian);
    td_put32(tmp + i * 8u + 4u, (uint32_t)den, w->big_endian);
  }
  td_add(w, tag, TD_TYPE_SRATIONAL, n, tmp, (size_t)n * 8u);
}

/* Doubles -> RATIONAL; negative / NaN values clamp to 0 (RATIONAL is
 * unsigned), huge values saturate at UINT32_MAX. */
static void td_add_rationals(td_writer *w, uint16_t tag, const double *v,
                             uint32_t n) {
  uint8_t tmp[128];
  uint32_t i;
  const uint32_t den = 1000000u;
  if ((size_t)n * 8u > sizeof(tmp)) {
    w->failed = 1;
    return;
  }
  for (i = 0; i < n; i++) {
    uint32_t num;
    double d = v[i] * (double)den;
    if (!(d == d) || d <= 0.0) { /* NaN or negative */
      num = 0;
    } else if (d >= 4294967295.0) {
      num = UINT32_MAX;
    } else {
      num = (uint32_t)d;
    }
    td_put32(tmp + i * 8u, num, w->big_endian);
    td_put32(tmp + i * 8u + 4u, den, w->big_endian);
  }
  td_add(w, tag, TD_TYPE_RATIONAL, n, tmp, (size_t)n * 8u);
}

static int td_entry_cmp(const void *a, const void *b) {
  const td_wentry *ea = (const td_wentry *)a;
  const td_wentry *eb = (const td_wentry *)b;
  return (int)ea->tag - (int)eb->tag;
}

/* ------------------------------------------------------------------ */
/* Compression: endian helpers + TIFF LZW encoder                     */
/* ------------------------------------------------------------------ */

static int tdw_host_big(void) {
  uint16_t x = 1u;
  uint8_t b[2];
  memcpy(b, &x, 2);
  return b[0] == 0u;
}

static void tdw_swap_copy(uint8_t *dst, const uint8_t *src, size_t n_samples,
                          size_t sb) {
  size_t i;
  if (sb == 2u) {
    for (i = 0; i < n_samples; i++) {
      dst[i * 2u] = src[i * 2u + 1u];
      dst[i * 2u + 1u] = src[i * 2u];
    }
  } else { /* sb == 4 */
    for (i = 0; i < n_samples; i++) {
      dst[i * 4u] = src[i * 4u + 3u];
      dst[i * 4u + 1u] = src[i * 4u + 2u];
      dst[i * 4u + 2u] = src[i * 4u + 1u];
      dst[i * 4u + 3u] = src[i * 4u];
    }
  }
}

static int tdw_emit(uint8_t *out, size_t out_cap, size_t *op, uint32_t *bitbuf,
                    int *bitcnt, int width, int code) {
  *bitbuf = (*bitbuf << width) | (uint32_t)code;
  *bitcnt += width;
  while (*bitcnt >= 8) {
    if (*op >= out_cap) {
      return -1;
    }
    out[(*op)++] = (uint8_t)(*bitbuf >> (*bitcnt - 8));
    *bitcnt -= 8;
  }
  *bitbuf &= (*bitcnt > 0) ? ((1u << *bitcnt) - 1u) : 0u;
  return 0;
}

/* TIFF LZW encode (MSB-first, early change). The dictionary has at most 3836
   entries between CLEAR codes. Keep it in a sparse hash table instead of the
   4096*256 direct-address table; this is both much smaller and friendlier to
   the cache for tiled writes. */
#define TD_LZW_HASH_BITS 13u
#define TD_LZW_HASH_SIZE (1u << TD_LZW_HASH_BITS)
#define TD_LZW_HASH_MASK (TD_LZW_HASH_SIZE - 1u)
#define TD_LZW_EMPTY_KEY UINT32_MAX

typedef struct td_lzw_table {
  uint32_t *keys;
  uint16_t *codes;
} td_lzw_table;

static inline size_t td_lzw_hash(uint32_t key) {
  return (size_t)((key * 2654435761u) >> (32u - TD_LZW_HASH_BITS));
}

static void td_lzw_clear(td_lzw_table *tbl) {
  size_t i;
  for (i = 0; i < TD_LZW_HASH_SIZE; i++) {
    tbl->keys[i] = TD_LZW_EMPTY_KEY;
  }
}

static inline size_t td_lzw_find_slot(const td_lzw_table *tbl, uint32_t key) {
  size_t slot = td_lzw_hash(key);
  while (tbl->keys[slot] != TD_LZW_EMPTY_KEY && tbl->keys[slot] != key) {
    slot = (slot + 1u) & TD_LZW_HASH_MASK;
  }
  return slot;
}

static long td_lzw_encode(const uint8_t *in, size_t in_len, uint8_t *out,
                          size_t out_cap, td_lzw_table *tbl) {
  const int CLEAR = 256, EOI = 257;
  size_t op = 0;
  uint32_t bitbuf = 0;
  int bitcnt = 0;
  int width = 9, next = 258;
  size_t i;
  int prev;

  if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, CLEAR)) {
    return -1;
  }
  if (in_len == 0u) {
    if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, EOI)) {
      return -1;
    }
    if (bitcnt > 0) {
      if (op >= out_cap) {
        return -1;
      }
      out[op++] = (uint8_t)(bitbuf << (8 - bitcnt));
    }
    return (long)op;
  }

  td_lzw_clear(tbl);
  prev = in[0];
  for (i = 1; i < in_len; i++) {
    int c = in[i];
    uint32_t key = ((uint32_t)prev << 8) | (uint32_t)c;
    size_t slot = td_lzw_find_slot(tbl, key);
    if (tbl->keys[slot] == key) {
      prev = tbl->codes[slot];
      continue;
    }
    if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, prev)) {
      return -1;
    }
    tbl->keys[slot] = key;
    tbl->codes[slot] = (uint16_t)next;
    next++;
    /* Mirror libtiff exactly: reset at free_ent==CODE_MAX-1 (4094), else widen
       when free_ent > maxcode, i.e. next == (1<<width). The encoder widens one
       entry later than the decoder (TIFF early change). */
    if (next == 4094) {
      if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, CLEAR)) {
        return -1;
      }
      td_lzw_clear(tbl);
      width = 9;
      next = 258;
    } else if (width < 12 && next == (1 << width)) {
      width++;
    }
    prev = c;
  }
  if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, prev)) {
    return -1;
  }
  if (tdw_emit(out, out_cap, &op, &bitbuf, &bitcnt, width, EOI)) {
    return -1;
  }
  if (bitcnt > 0) {
    if (op >= out_cap) {
      return -1;
    }
    out[op++] = (uint8_t)(bitbuf << (8 - bitcnt));
  }
  return (long)op;
}

/* ------------------------------------------------------------------ */
/* Write-io backends (file / memory)                                  */
/* ------------------------------------------------------------------ */

static int td_wseek(FILE *fp, uint64_t off) {
#if defined(_WIN32)
  return _fseeki64(fp, (__int64)off, SEEK_SET);
#elif defined(__unix__) || defined(__APPLE__) || defined(__linux__)
  return fseeko(fp, (off_t)off, SEEK_SET);
#else
  if (off > (uint64_t)LONG_MAX) {
    return -1;
  }
  return fseek(fp, (long)off, SEEK_SET);
#endif
}

typedef struct td_wio_file {
  tinydng_context *ctx;
  FILE *fp;
} td_wio_file;

static size_t td_wio_file_write(tinydng_write_io *io, uint64_t off,
                                const void *data, size_t len) {
  td_wio_file *f = (td_wio_file *)io->backend;
  if (td_wseek(f->fp, off) != 0) {
    return 0;
  }
  return fwrite(data, 1, len, f->fp);
}

/* Push stdio's buffer to the OS so a full-disk/ENOSPC failure surfaces
 * through tinydng_writer_finish instead of silently truncating the file at
 * fclose time (whose result no one can check through the void close()). */
static int td_wio_file_flush(tinydng_write_io *io) {
  td_wio_file *f = (td_wio_file *)io->backend;
  if (!f || !f->fp) {
    return -1;
  }
  return (fflush(f->fp) == 0 && ferror(f->fp) == 0) ? 0 : -1;
}

/* File size via a 64-bit ftell + SEEK_END (the old probe relied on a seek
 * past EOF failing, which POSIX does not guarantee). */
static uint64_t td_wio_file_size(tinydng_write_io *io) {
  td_wio_file *f = (td_wio_file *)io->backend;
#if defined(_WIN32)
  __int64 cur, end;
#else
  int64_t cur, end;
#endif
#if defined(_WIN32)
  cur = _ftelli64(f->fp);
#else
  cur = (int64_t)ftello(f->fp);
#endif
  if (cur < 0) {
    return 0;
  }
  if (fseek(f->fp, 0, SEEK_END) != 0) {
    td_wseek(f->fp, (uint64_t)cur);
    return 0;
  }
#if defined(_WIN32)
  end = _ftelli64(f->fp);
#else
  end = (int64_t)ftello(f->fp);
#endif
  td_wseek(f->fp, (uint64_t)cur);
  return (end < 0) ? 0u : (uint64_t)end;
}

static void td_wio_file_close(tinydng_write_io *io) {
  td_wio_file *f = (td_wio_file *)io->backend;
  if (f) {
    if (f->fp) {
      fclose(f->fp);
    }
    td_ctx_free(f->ctx, f);
  }
  io->backend = NULL;
}

tinydng_status tinydng_write_io_open_file(tinydng_context *ctx,
                                          const char *path,
                                          tinydng_write_io *out,
                                          tinydng_error *err) {
  td_wio_file *f;
  if (!ctx || !path || !out) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_write_io_open_file");
    return TINYDNG_E_INVALID_ARG;
  }
  f = (td_wio_file *)td_ctx_calloc(ctx, sizeof(*f), err);
  if (!f) {
    return TINYDNG_E_OOM;
  }
  f->ctx = ctx;
  f->fp = fopen(path, "w+b");
  if (!f->fp) {
    td_ctx_free(ctx, f);
    td_set_error(err, TINYDNG_E_IO, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "fopen('%s') for write failed", path);
    return TINYDNG_E_IO;
  }
  memset(out, 0, sizeof(*out));
  out->write = td_wio_file_write;
  out->size = td_wio_file_size;
  out->close = td_wio_file_close;
  out->backend = f;
  return TINYDNG_OK;
}

typedef struct td_wio_mem {
  tinydng_context *ctx;
  uint8_t *data;
  size_t cap;
  size_t size; /* high-water mark */
  int detached;
} td_wio_mem;

static size_t td_wio_mem_write(tinydng_write_io *io, uint64_t off,
                               const void *data, size_t len) {
  td_wio_mem *m = (td_wio_mem *)io->backend;
  uint64_t end = off + len;
  if (end < off) {
    return 0; /* u64 wrap */
  }
  if (end > (uint64_t)m->cap) {
    size_t cap = m->cap ? m->cap : 4096u;
    while (cap < end) {
      if (cap > (size_t)-1 / 2u) {
        cap = (size_t)end;
        break;
      }
      cap *= 2u;
    }
    if (cap < end) {
      return 0; /* offset does not fit size_t */
    }
    {
      tinydng_error rerr;
      uint8_t *nb = (uint8_t *)td_ctx_realloc(m->ctx, m->data, m->cap, cap,
                                              &rerr);
      if (!nb) {
        return 0;
      }
      m->data = nb;
      m->cap = cap;
    }
  }
  if (off > (uint64_t)m->size) {
    memset(m->data + m->size, 0, (size_t)(off - (uint64_t)m->size));
  }
  memcpy(m->data + (size_t)off, data, len);
  if (end > (uint64_t)m->size) {
    m->size = (size_t)end;
  }
  return len;
}

static uint64_t td_wio_mem_size(tinydng_write_io *io) {
  return (uint64_t)((td_wio_mem *)io->backend)->size;
}

static void td_wio_mem_close(tinydng_write_io *io) {
  td_wio_mem *m = (td_wio_mem *)io->backend;
  if (m) {
    if (!m->detached) {
      td_ctx_free(m->ctx, m->data);
    }
    td_ctx_free(m->ctx, m);
  }
  io->backend = NULL;
}

tinydng_status tinydng_write_io_open_memory(tinydng_context *ctx,
                                            tinydng_write_io *out,
                                            tinydng_error *err) {
  td_wio_mem *m;
  if (!ctx || !out) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_write_io_open_memory");
    return TINYDNG_E_INVALID_ARG;
  }
  m = (td_wio_mem *)td_ctx_calloc(ctx, sizeof(*m), err);
  if (!m) {
    return TINYDNG_E_OOM;
  }
  m->ctx = ctx;
  memset(out, 0, sizeof(*out));
  out->write = td_wio_mem_write;
  out->size = td_wio_mem_size;
  out->close = td_wio_mem_close;
  out->backend = m;
  return TINYDNG_OK;
}

tinydng_status tinydng_write_io_memory_take(tinydng_context *ctx,
                                            tinydng_write_io *io,
                                            uint8_t **out_data,
                                            size_t *out_size,
                                            tinydng_error *err) {
  td_wio_mem *m;
  if (!ctx || !io || !out_data || !out_size) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_write_io_memory_take");
    return TINYDNG_E_INVALID_ARG;
  }
  m = (td_wio_mem *)io->backend;
  if (!m || io->write != td_wio_mem_write || m->detached) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "io is not a memory backend (or already taken)");
    return TINYDNG_E_INVALID_ARG;
  }
  *out_data = m->data;
  *out_size = m->size;
  m->data = NULL;
  m->cap = 0;
  m->size = 0;
  m->detached = 1;
  return TINYDNG_OK;
}

/* ------------------------------------------------------------------ */
/* Streaming / tiled writer                                           */
/* ------------------------------------------------------------------ */

/* Reserve `len` zeroed bytes in the extras buffer (even-aligned like
   td_extras_put); returns a writable pointer or NULL (w->failed set). */
static uint8_t *td_reserve(td_writer *w, size_t len) {
  size_t padded;
  if (!td_safe_add_size(len, 1u, &padded)) {
    w->failed = 1;
    return NULL;
  }
  padded &= ~(size_t)1u;
  uint8_t *ret;
  if (w->failed || padded > w->extras_cap ||
      w->extras_len > w->extras_cap - padded) {
    w->failed = 1;
    return NULL;
  }
  ret = w->extras + w->extras_len;
  memset(ret, 0, padded);
  w->extras_len += padded;
  return ret;
}

/* Add a tag whose value already lives in a reserved extras region. */
static void td_add_reserved(td_writer *w, uint16_t tag, uint16_t type,
                            uint64_t count, uint8_t *ext, size_t ext_len) {
  td_wentry *e;
  if (w->failed || w->entry_count >= TD_WMAX_ENTRIES) {
    w->failed = 1;
    return;
  }
  e = &w->entries[w->entry_count++];
  e->tag = tag;
  e->type = type;
  e->count = count;
  e->ext_len = ext_len;
  e->ext = ext;
  memset(e->value, 0, 8);
}

typedef struct td_writer_seg {
  uint64_t offset;   /* absolute payload offset in the stream */
  uint64_t byte_count;
} td_writer_seg;

struct tinydng_writer {
  tinydng_context *ctx;
  tinydng_write_io sink;
  int big_endian;
  int bigtiff;
  uint32_t width, height;
  uint16_t spp, bps, sfmt, photo;
  uint16_t compression; /* effective: NONE / LZW / NEW_JPEG / JPEG_XL(52546) */
  uint8_t precompressed; /* image data arrives compressed, store verbatim */
  uint8_t jxl_effort;
  uint32_t jxl_num_threads;
  uint8_t ljpeg_arithmetic;
  uint8_t ljpeg_predictor;
  uint16_t ljpeg_restart_interval;
  int tiled;
  uint32_t tile_width, tile_length;
  uint32_t rows_per_strip;
  uint32_t seg_count;
  td_writer_seg *segs;
  td_writer w;
  uint64_t data_pos;
  int finished;
  /* header-first streaming + sub-IFDs (all context-owned). */
  int header_first;
  uint64_t head_reserve; /* free bytes after the header (reserve_head) */
  uint32_t next_seg;
  tinydng_field *sub_exif;
  size_t sub_exif_count;
  tinydng_field *sub_gps;
  size_t sub_gps_count;
  td_wentry *sub_exif_entry;
  td_wentry *sub_gps_entry;
  /* Cached LZW encoder hash table (reused across tiles). */
  td_lzw_table lzw_tbl;
  /* Scratch buffers reused across tiles (grown on demand):
     swap: byte-swapped payload copy; enc: compressed output staging. */
  uint8_t* scratch_swap;
  size_t scratch_swap_cap;
  uint8_t* scratch_enc;
  size_t scratch_enc_cap;
};

static tinydng_status td_wio_err(tinydng_write_io *sink, uint64_t at,
                                 tinydng_error *err) {
  (void)sink;
  td_set_error(err, TINYDNG_E_IO, TINYDNG_STAGE_WRITE, 0, 0, at,
               "sink short write");
  return TINYDNG_E_IO;
}

/* Grow-on-demand access to the writer's reusable scratch buffers so tiles
   don't pay an alloc/free pair per segment. */
static uint8_t* td_writer_scratch(tinydng_writer* w, uint8_t** buf, size_t* cap,
                                  size_t need, tinydng_error* err) {
  if (*cap < need) {
    td_ctx_free(w->ctx, *buf);
    *buf = NULL;
    *cap = 0;
    *buf = (uint8_t*)td_ctx_alloc(w->ctx, need, err);
    if (!*buf) {
      return NULL;
    }
    *cap = need;
  }
  return *buf;
}

/* Adapter: route the LJPEG92 streaming encoder's output directly into the
   write-io sink at a fixed absolute position. */
typedef struct td_lj92_sink_ctx {
  tinydng_write_io *sink;
  uint64_t pos;     /* absolute write position */
  uint64_t written; /* bytes written for this stream */
  int failed;
} td_lj92_sink_ctx;

static size_t td_lj92_sink_write(void *user, const void *data, size_t len) {
  td_lj92_sink_ctx *s = (td_lj92_sink_ctx *)user;
  if (s->failed) {
    return 0;
  }
  if (UINT64_MAX - s->pos < s->written ||
      UINT64_MAX - (s->pos + s->written) < (uint64_t)len ||
      s->sink->write(s->sink, s->pos + s->written, data, len) != len) {
    s->failed = 1;
    return 0;
  }
  s->written += len;
  return len;
}

/* TIFF PackBits encode. Emits literal runs (n in [0,127] => n+1 literal
   bytes) and repeat runs (n in [-127,-1] => 1-n copies of one byte); the
   loader's td_packbits_decode handles both. Returns encoded length or -1
   on overflow. */
static long td_packbits_encode(const uint8_t *in, size_t in_len, uint8_t *out,
                               size_t out_cap) {
  size_t ip = 0, op = 0;
  while (ip < in_len) {
    size_t run = 1;
    while (ip + run < in_len && in[ip + run] == in[ip] && run < 128u) {
      run++;
    }
    if (run >= 3u) {
      if (op + 2u > out_cap) {
        return -1;
      }
      out[op++] = (uint8_t)(1 - (int)run);
      out[op++] = in[ip];
      ip += run;
    } else {
      size_t lit = 0;
      while (ip < in_len && lit < 128u) {
        size_t r = 1;
        while (ip + r < in_len && in[ip + r] == in[ip] && r < 128u) {
          r++;
        }
        if (r >= 3u) {
          break;
        }
        ip++;
        lit++;
      }
      if (op + 1u + lit > out_cap) {
        return -1;
      }
      out[op++] = (uint8_t)(lit - 1u);
      memcpy(out + op, in + ip - lit, lit);
      op += lit;
    }
  }
  return (long)op;
}

int tinydng_has_jxl_encoder(void) {
#ifdef TINYDNG_HAVE_JXL
  return 1;
#else
  return 0;
#endif
}

#ifdef TINYDNG_HAVE_JXL
/* Encode from host-order pixels, draining directly to the TIFF sink through
   the writer's reusable staging buffer. libjxl owns its frame/runner memory. */
static tinydng_status td_writer_jxl(tinydng_writer *w, const uint8_t *pixels,
                                    uint32_t pw, uint32_t ph, size_t bytes,
                                    uint64_t at, size_t *out_len,
                                    tinydng_error *err) {
  JxlEncoder *enc = NULL;
  void *runner = NULL;
  JxlEncoderFrameSettings *frame;
  JxlBasicInfo info;
  JxlColorEncoding color;
  JxlPixelFormat format = {1, JXL_TYPE_UINT16, JXL_NATIVE_ENDIAN, 0};
  JxlEncoderStatus result;
  tinydng_status st = TINYDNG_E_INTERNAL;
  uint8_t *buffer = td_writer_scratch(w, &w->scratch_enc,
                                    &w->scratch_enc_cap, 65536u, err);
  if (!buffer) return TINYDNG_E_OOM;
  enc = JxlEncoderCreate(NULL);
  if (!enc) { st = TINYDNG_E_OOM; goto done; }
  if (w->jxl_num_threads != 1u) {
    runner = JxlResizableParallelRunnerCreate(NULL);
    if (!runner) { st = TINYDNG_E_OOM; goto done; }
    JxlResizableParallelRunnerSetThreads(runner, w->jxl_num_threads
        ? w->jxl_num_threads : JxlResizableParallelRunnerSuggestThreads(pw, ph));
    if (JxlEncoderSetParallelRunner(enc, JxlResizableParallelRunner, runner)
        != JXL_ENC_SUCCESS) goto done;
  }
  JxlEncoderInitBasicInfo(&info);
  info.xsize = pw;
  info.ysize = ph;
  info.num_color_channels = 1;
  info.bits_per_sample = 16;
  info.uses_original_profile = JXL_TRUE;
  memset(&color, 0, sizeof(color));
  color.color_space = JXL_COLOR_SPACE_GRAY;
  color.white_point = JXL_WHITE_POINT_D65;
  color.primaries = JXL_PRIMARIES_SRGB;
  color.transfer_function = JXL_TRANSFER_FUNCTION_LINEAR;
  color.rendering_intent = JXL_RENDERING_INTENT_PERCEPTUAL;
  if (JxlEncoderSetBasicInfo(enc, &info) != JXL_ENC_SUCCESS ||
      JxlEncoderSetColorEncoding(enc, &color) != JXL_ENC_SUCCESS) goto done;
  frame = JxlEncoderFrameSettingsCreate(enc, NULL);
  if (!frame || JxlEncoderSetFrameDistance(frame, 0.0f) != JXL_ENC_SUCCESS ||
      JxlEncoderSetFrameLossless(frame, JXL_TRUE) != JXL_ENC_SUCCESS ||
      JxlEncoderFrameSettingsSetOption(frame, JXL_ENC_FRAME_SETTING_EFFORT,
                                      w->jxl_effort) != JXL_ENC_SUCCESS ||
      JxlEncoderAddImageFrame(frame, &format, pixels, bytes) != JXL_ENC_SUCCESS)
    goto done;
  JxlEncoderCloseInput(enc);
  do {
    uint8_t *cursor = buffer;
    size_t available = 65536u, produced;
    uint64_t pos;
    result = JxlEncoderProcessOutput(enc, &cursor, &available);
    if (result != JXL_ENC_SUCCESS && result != JXL_ENC_NEED_MORE_OUTPUT)
      goto done;
    produced = 65536u - available;
    if (!td_safe_add_u64(at, (uint64_t)*out_len, &pos) ||
        produced > SIZE_MAX - *out_len ||
        (!w->bigtiff && (pos > UINT32_MAX || produced > UINT32_MAX - pos))) {
      st = TINYDNG_E_BOUNDS;
      goto done;
    }
    if (produced && w->sink.write(&w->sink, pos, buffer, produced) != produced) {
      st = td_wio_err(&w->sink, pos, err);
      goto done;
    }
    *out_len += produced;
  } while (result == JXL_ENC_NEED_MORE_OUTPUT);
  st = TINYDNG_OK;
done:
  /* Encoder destruction may still use its parallel runner. */
  if (enc) JxlEncoderDestroy(enc);
  if (runner) JxlResizableParallelRunnerDestroy(runner);
  if (st != TINYDNG_OK && st != TINYDNG_E_IO)
    td_set_error(err, st, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "JPEG XL encoding failed");
  return st;
}
#endif

/* Encode one tile/strip payload and write it at absolute `at`. Returns the
   encoded length via *out_len. `pw`/`ph` are the (edge-cropped) payload
   dims. */
static tinydng_status td_writer_put_payload(tinydng_writer *w,
                                            const uint8_t *pixels, uint32_t pw,
                                            uint32_t ph, uint64_t at,
                                            size_t *out_len,
                                            tinydng_error *err) {
  size_t sb = (size_t)w->bps / 8u;
  size_t data_size;
  size_t n_samples;
  int need_swap = (sb > 1u) && (w->big_endian != tdw_host_big());

  if (!td_safe_mul_size((size_t)pw, (size_t)ph, &data_size) ||
      !td_safe_mul_size(data_size, (size_t)w->spp, &data_size) ||
      !td_safe_mul_size(data_size, sb, &data_size)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload size overflow");
    return TINYDNG_E_BOUNDS;
  }
  n_samples = (sb > 0u) ? (data_size / sb) : data_size;

  *out_len = 0;
  switch (w->compression) {
#ifdef TINYDNG_HAVE_JXL
    case TINYDNG_COMPRESSION_JPEG_XL:
      return td_writer_jxl(w, pixels, pw, ph, data_size, at, out_len, err);
#endif
    case TINYDNG_COMPRESSION_NONE:
      if (need_swap) {
        uint8_t* tmp = td_writer_scratch(w, &w->scratch_swap,
                                         &w->scratch_swap_cap, data_size, err);
        if (!tmp) {
          return TINYDNG_E_OOM;
        }
        tdw_swap_copy(tmp, pixels, n_samples, sb);
        if (w->sink.write(&w->sink, at, tmp, data_size) != data_size) {
          return td_wio_err(&w->sink, at, err);
        }
      } else if (w->sink.write(&w->sink, at, pixels, data_size) != data_size) {
        return td_wio_err(&w->sink, at, err);
      }
      *out_len = data_size;
      return TINYDNG_OK;

    case TINYDNG_COMPRESSION_LZW: {
      const uint8_t *src = pixels;
      uint8_t *tmp = NULL;
      uint8_t *enc;
      size_t cap;
      long n;
      if (need_swap) {
        tmp = td_writer_scratch(w, &w->scratch_swap, &w->scratch_swap_cap,
                                data_size, err);
        if (!tmp) {
          return TINYDNG_E_OOM;
        }
        tdw_swap_copy(tmp, pixels, n_samples, sb);
        src = tmp;
      }
      if (!td_safe_add_size(data_size, data_size / 2u, &cap) ||
          !td_safe_add_size(cap, 1024u, &cap)) {
        td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                     "LZW buffer size overflow");
        return TINYDNG_E_BOUNDS;
      }
      enc =
          td_writer_scratch(w, &w->scratch_enc, &w->scratch_enc_cap, cap, err);
      if (!enc) {
        return TINYDNG_E_OOM;
      }
      /* Use the pre-allocated hash table cached in the writer, falling back
         to per-call allocation for writers that don't cache it. */
      if (!w->lzw_tbl.keys) {
        w->lzw_tbl.keys = (uint32_t *)td_ctx_alloc(
            w->ctx, (size_t)TD_LZW_HASH_SIZE * sizeof(*w->lzw_tbl.keys), err);
        w->lzw_tbl.codes = (uint16_t *)td_ctx_alloc(
            w->ctx, (size_t)TD_LZW_HASH_SIZE * sizeof(*w->lzw_tbl.codes), err);
        if (!w->lzw_tbl.keys || !w->lzw_tbl.codes) {
          td_ctx_free(w->ctx, w->lzw_tbl.keys);
          td_ctx_free(w->ctx, w->lzw_tbl.codes);
          w->lzw_tbl.keys = NULL;
          w->lzw_tbl.codes = NULL;
          return TINYDNG_E_OOM;
        }
      }
      n = td_lzw_encode(src, data_size, enc, cap, &w->lzw_tbl);
      if (n < 0) {
        td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, at,
                     "LZW encode overflow");
        return TINYDNG_E_INTERNAL;
      }
      if (w->sink.write(&w->sink, at, enc, (size_t)n) != (size_t)n) {
        return td_wio_err(&w->sink, at, err);
      }
      *out_len = (size_t)n;
      return TINYDNG_OK;
    }

    case TINYDNG_COMPRESSION_PACKBITS: {
      const uint8_t *src = pixels;
      uint8_t *tmp = NULL;
      uint8_t *enc;
      size_t cap;
      long n;
      if (need_swap) {
        tmp = td_writer_scratch(w, &w->scratch_swap, &w->scratch_swap_cap,
                                data_size, err);
        if (!tmp) {
          return TINYDNG_E_OOM;
        }
        tdw_swap_copy(tmp, pixels, n_samples, sb);
        src = tmp;
      }
      if (!td_safe_add_size(data_size, data_size / 2u, &cap) ||
          !td_safe_add_size(cap, 1024u, &cap)) {
        td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                     "PackBits buffer size overflow");
        return TINYDNG_E_BOUNDS;
      }
      enc =
          td_writer_scratch(w, &w->scratch_enc, &w->scratch_enc_cap, cap, err);
      if (!enc) {
        return TINYDNG_E_OOM;
      }
      n = td_packbits_encode(src, data_size, enc, cap);
      if (n < 0) {
        td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, at,
                     "PackBits encode overflow");
        return TINYDNG_E_INTERNAL;
      }
      if (w->sink.write(&w->sink, at, enc, (size_t)n) != (size_t)n) {
        return td_wio_err(&w->sink, at, err);
      }
      *out_len = (size_t)n;
      return TINYDNG_OK;
    }

    case TINYDNG_COMPRESSION_NEW_JPEG: {
      /* Lossless JPEG (predictor 1, 16-bit, host-order samples) streamed
         straight to the sink — no intermediate encode buffer. */
      td_lj92_sink_ctx sc;
      tdng_lj92_enc lj = NULL;
      const uint16_t *img16 = (const uint16_t *)(const void *)pixels;
      tdng_lj92_allocator ljalloc;
      int ret;
      sc.sink = &w->sink;
      sc.pos = at;
      sc.written = 0;
      sc.failed = 0;
      ljalloc.alloc = tdw_lj92_ctx_alloc;
      ljalloc.free = tdw_lj92_ctx_free;
      ljalloc.user = w->ctx;
      if (w->ljpeg_arithmetic) {
        tdng_lj92_frame_info frame;
        tdng_lj92_const_plane planes[4];
        tdng_lj92_scan_plan scan;
        memset(&frame, 0, sizeof(frame));
        memset(planes, 0, sizeof(planes));
        memset(&scan, 0, sizeof(scan));
        frame.width = pw;
        frame.height = ph;
        frame.precision = (uint8_t)w->bps;
        frame.component_count = (uint8_t)w->spp;
        frame.sof_marker = 0xCB;
        scan.component_count = (uint8_t)w->spp;
        scan.predictor = w->ljpeg_predictor;
        scan.restart_interval_mcus = w->ljpeg_restart_interval;
        for (uint16_t c = 0; c < w->spp; c++) {
          frame.components[c].id = (uint8_t)(c + 1u);
          frame.components[c].h_sampling = 1;
          frame.components[c].v_sampling = 1;
          frame.components[c].width = pw;
          frame.components[c].height = ph;
          planes[c].data = img16 + c;
          planes[c].capacity_samples = (size_t)pw * (size_t)ph * w->spp - c;
          planes[c].row_stride_samples = (size_t)pw * w->spp;
          planes[c].pixel_stride_samples = w->spp;
          planes[c].width = pw;
          planes[c].height = ph;
          scan.component_index[c] = (uint8_t)c;
        }
        ret = tdng_lj92_encode_frame(&frame, planes, w->spp, &scan, 1u, &sc,
                                     td_lj92_sink_write, &ljalloc);
      } else {
        ret = tdng_lj92_encode_open_ex(
            &lj, (int)pw, (int)ph, (int)w->bps, (int)w->spp, w->ljpeg_predictor,
            (int)((size_t)pw * w->spp), 0, &sc, td_lj92_sink_write, &ljalloc);
        if (ret == TDNG_LJ92_ERROR_NONE) {
          ret = tdng_lj92_encode_scan(lj, img16, NULL, 0);
        }
        if (ret == TDNG_LJ92_ERROR_NONE) ret = tdng_lj92_encode_begin(lj);
        if (ret == TDNG_LJ92_ERROR_NONE) {
          ret = tdng_lj92_encode_rows(lj, img16, 0, (int)ph);
        }
        if (ret == TDNG_LJ92_ERROR_NONE)
          ret = tdng_lj92_encode_finish(lj);
        else
          tdng_lj92_encode_finish(lj);
      }
      if (ret != TDNG_LJ92_ERROR_NONE || sc.failed) {
        td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, at,
                     "lossless JPEG payload encode failed rc=%d", ret);
        return TINYDNG_E_INTERNAL;
      }
      *out_len = (size_t)sc.written;
      return TINYDNG_OK;
    }

    default:
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "unsupported writer compression %u",
                   (unsigned)w->compression);
      return TINYDNG_E_UNSUPPORTED;
  }
}

/* Patch the tile/strip offset+count arrays (or inline values) with the
   real positions once every segment has been written. */
static void td_writer_patch_segs(tinydng_writer *w) {
  uint16_t off_tag = w->tiled ? TD_TAG_TILE_OFFSETS : TD_TAG_STRIP_OFFSETS;
  uint16_t cnt_tag = w->tiled ? TD_TAG_TILE_BYTE_COUNTS : TD_TAG_STRIP_BYTE_COUNTS;
  size_t i;
  int bigtiff = w->bigtiff;
  size_t elem_sz = bigtiff ? 8u : 4u;
  for (i = 0; i < w->w.entry_count; i++) {
    td_wentry *e = &w->w.entries[i];
    if (e->tag == off_tag || e->tag == cnt_tag) {
      uint32_t k;
      for (k = 0; k < w->seg_count; k++) {
        uint8_t b[8];
        uint64_t v = (e->tag == off_tag) ? w->segs[k].offset
                                         : w->segs[k].byte_count;
        if (bigtiff) {
          td_put64(b, v, w->big_endian);
        } else {
          td_put32(b, (uint32_t)v, w->big_endian);
        }
        if (e->ext_len > 0u) {
          memcpy((uint8_t *)e->ext + (size_t)k * elem_sz, b, elem_sz);
        } else if (k == 0u) {
          memcpy(e->value, b, elem_sz);
        }
      }
    }
  }
}

/* Serialize the IFD (entries sorted by tag) at `ifd_off`, with out-of-line
   values re-based to `extras_base`. */
static tinydng_status td_writer_emit_ifd(const td_writer *w,
                                         tinydng_write_io *sink,
                                         uint64_t ifd_off,
                                         uint64_t extras_base,
                                         tinydng_error *err) {
  size_t ext_running = 0;
  size_t i;

  if (w->bigtiff) {
    /* BigTIFF: 20-byte entries, 8-byte count, 8-byte inline value, 8-byte
       next-IFD pointer, 8-byte entry-count field. */
    uint8_t hdr[8u + TD_WMAX_ENTRIES * 20u + 8u];
    size_t n = 8u + w->entry_count * 20u + 8u;
    td_put64(hdr, w->entry_count, w->big_endian);
    for (i = 0; i < w->entry_count; i++) {
      const td_wentry *e = &w->entries[i];
      uint8_t *ep = hdr + 8u + i * 20u;
      td_put16(ep, e->tag, w->big_endian);
      td_put16(ep + 2, e->type, w->big_endian);
      td_put64(ep + 4, e->count, w->big_endian);
      if (e->ext_len > 0u) {
        size_t padded;
        uint64_t ext_off;
        if (!td_safe_add_size(e->ext_len, 1u, &padded) ||
            !td_safe_add_u64(extras_base, (uint64_t)ext_running, &ext_off)) {
          td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                       extras_base, "IFD extra offset overflow");
          return TINYDNG_E_BOUNDS;
        }
        padded &= ~(size_t)1u;
        td_put64(ep + 12, ext_off, w->big_endian);
        if (padded > SIZE_MAX - ext_running) {
          td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                       extras_base, "IFD extra size overflow");
          return TINYDNG_E_BOUNDS;
        }
        ext_running += padded;
      } else {
        memcpy(ep + 12, e->value, 8);
      }
    }
    td_put64(hdr + 8u + w->entry_count * 20u, 0u, w->big_endian);
    if (sink->write(sink, ifd_off, hdr, n) != n) {
      return td_wio_err(sink, ifd_off, err);
    }
  } else {
    /* Classic: 12-byte entries, 4-byte count, 4-byte inline value, 4-byte
       next-IFD pointer, 2-byte entry-count field. */
    uint8_t hdr[2u + TD_WMAX_ENTRIES * 12u + 4u];
    size_t n = 2u + w->entry_count * 12u + 4u;
    td_put16(hdr, (uint16_t)w->entry_count, w->big_endian);
    for (i = 0; i < w->entry_count; i++) {
      const td_wentry *e = &w->entries[i];
      uint8_t *ep = hdr + 2u + i * 12u;
      td_put16(ep, e->tag, w->big_endian);
      td_put16(ep + 2, e->type, w->big_endian);
      if (e->count > (uint64_t)UINT32_MAX) {
        /* Unreachable with current tag builders; guard so a future caller
         * cannot silently truncate the count field. */
        td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                     ifd_off, "classic TIFF entry count overflow");
        return TINYDNG_E_BOUNDS;
      }
      td_put32(ep + 4, (uint32_t)e->count, w->big_endian);
      if (e->ext_len > 0u) {
        size_t padded;
        uint64_t ext_off;
        if (!td_safe_add_size(e->ext_len, 1u, &padded) ||
            !td_safe_add_u64(extras_base, (uint64_t)ext_running, &ext_off) ||
            ext_off > UINT32_MAX) {
          td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                       extras_base, "classic TIFF extra offset overflow");
          return TINYDNG_E_BOUNDS;
        }
        padded &= ~(size_t)1u;
        td_put32(ep + 8, (uint32_t)ext_off, w->big_endian);
        if (padded > SIZE_MAX - ext_running) {
          td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                       extras_base, "IFD extra size overflow");
          return TINYDNG_E_BOUNDS;
        }
        ext_running += padded;
      } else {
        memcpy(ep + 8, e->value, 4);
      }
    }
    td_put32(hdr + 2u + w->entry_count * 12u, 0u, w->big_endian);
    if (sink->write(sink, ifd_off, hdr, n) != n) {
      return td_wio_err(sink, ifd_off, err);
    }
  }
  return TINYDNG_OK;
}

static tinydng_status td_writer_put_header(tinydng_write_io *sink, int be,
                                           int bigtiff, uint64_t ifd_off,
                                           tinydng_error *err) {
  if (bigtiff) {
    uint8_t hdr[16];
    hdr[0] = be ? 'M' : 'I';
    hdr[1] = be ? 'M' : 'I';
    td_put16(hdr + 2, 43u, be);          /* version 43              */
    td_put16(hdr + 4, 8u, be);           /* offset byte size = 8   */
    td_put16(hdr + 6, 0u, be);           /* reserved = 0            */
    td_put64(hdr + 8, ifd_off, be);
    if (sink->write(sink, 0, hdr, 16) != 16u) {
      return td_wio_err(sink, 0, err);
    }
  } else {
    uint8_t hdr[8];
    hdr[0] = be ? 'M' : 'I';
    hdr[1] = be ? 'M' : 'I';
    td_put16(hdr + 2, 42u, be);
    td_put32(hdr + 4, (uint32_t)ifd_off, be);
    if (sink->write(sink, 0, hdr, 8) != 8u) {
      return td_wio_err(sink, 0, err);
    }
  }
  return TINYDNG_OK;
}

static uint32_t td_wceil(uint32_t a, uint32_t b) {
  return (b == 0u) ? 0u : (a / b) + ((a % b) != 0u);
}

/* ------------------------------------------------------------------ */
/* Sub-IFD assembly + header-first streaming                           */
/* ------------------------------------------------------------------ */
static void td_writer_destroy(tinydng_writer *w) {
  tinydng_context *ctx = w->ctx;
  td_ctx_free(ctx, w->sub_exif);
  td_ctx_free(ctx, w->sub_gps);
  td_ctx_free(ctx, w->w.extras);
  td_ctx_free(ctx, w->segs);
  td_ctx_free(ctx, w->lzw_tbl.keys);
  td_ctx_free(ctx, w->lzw_tbl.codes);
  td_ctx_free(ctx, w->scratch_swap);
  td_ctx_free(ctx, w->scratch_enc);
  td_ctx_free(ctx, w);
}

#define TD_W_TAG_EXIF_IFD 34665u
#define TD_W_TAG_GPS_IFD 34853u
#define TD_W_SUB_MAX_FIELDS 128u

/* Unit size for a TIFF field type, or 0 when the writer cannot carry it. */
static size_t tdw_field_unit(uint16_t type) {
  switch (type) {
    case 1: case 2: case 6: case 7: return 1;
    case 3: case 8: return 2;
    case 4: case 9: case 11: case 13: return 4;
    case 5: case 10: case 12: return 8;
    default: return 0;
  }
}

/* One caller field is well-formed: known type, sane count, payload matches. */
static int tdw_field_ok(const tinydng_field *f) {
  size_t unit;
  if (!f || !f->data || !f->count) return 0;
  unit = tdw_field_unit(f->type);
  if (!unit || f->count > SIZE_MAX / unit) return 0;
  return f->size == (size_t)f->count * unit;
}

/* Deep-copy + tag-sort a sub-IFD field list into context-owned storage.
   Rejects duplicate tags and nested sub-IFD pointers (regress for readers). */
static tinydng_status tdw_copy_sub(tinydng_context *ctx,
                                     const tinydng_field *src, size_t count,
                                     tinydng_field **out, tinydng_error *err) {
  tinydng_field *dst;
  size_t i, j;
  if (count > TD_W_SUB_MAX_FIELDS) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "sub-IFD field count %zu exceeds %u", count,
                 TD_W_SUB_MAX_FIELDS);
    return TINYDNG_E_BOUNDS;
  }
  /* One allocation owns descriptors and payloads; validate before allocating. */
  size_t total = count * sizeof(*dst), cursor = total;
  for (i = 0; i < count; i++) {
    if (!tdw_field_ok(&src[i]) ||
        src[i].tag == TD_W_TAG_EXIF_IFD || src[i].tag == TD_W_TAG_GPS_IFD ||
        !td_safe_add_size(total, src[i].size, &total) ||
        total > TD_WMAX_EXTRAS) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0,
                   src[i].tag, 0, "invalid or oversized sub-IFD field");
      return TINYDNG_E_INVALID_ARG;
    }
    for (j = 0; j < i; j++) {
      if (src[j].tag == src[i].tag) {
        td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0,
                     src[i].tag, 0, "duplicate sub-IFD tag");
        return TINYDNG_E_INVALID_ARG;
      }
    }
  }
  dst = (tinydng_field *)td_ctx_alloc(ctx, total, err);
  if (!dst) return TINYDNG_E_OOM;
  for (i = 0; i < count; i++) {
    dst[i] = src[i];
    dst[i].data = (uint8_t *)dst + cursor;
    memcpy(dst[i].data, src[i].data, src[i].size);
    cursor += src[i].size;
  }
  /* Insertion sort by tag (TIFF requires ascending); tiny n. */
  for (i = 1; i < count; i++) {
    tinydng_field tmp = dst[i];
    j = i;
    while (j > 0 && dst[j - 1].tag > tmp.tag) {
      dst[j] = dst[j - 1];
      j--;
    }
    dst[j] = tmp;
  }
  *out = dst;
  return TINYDNG_OK;
}

/* Checked serialized size of a sorted sub-IFD blob (classic entries). */
static int tdw_sub_blob_size(const tinydng_field *fields, size_t count,
                               size_t *out) {
  size_t total = 2 + 4; /* entry count + next-IFD */
  size_t i;
  if (!td_safe_mul_size(count, 12u, &i) ||
      !td_safe_add_size(total, i, &total)) {
    return 0;
  }
  for (i = 0; i < count; i++) {
    size_t padded;
    if (fields[i].size <= 4u) continue;
    if (!td_safe_add_size(fields[i].size, 1u, &padded)) return 0;
    padded &= ~(size_t)1u;
    if (!td_safe_add_size(total, padded, &total)) return 0;
  }
  *out = total;
  return 1;
}

/* Serialize one sorted sub-IFD into `blob` (exactly the size computed by
   tdw_sub_blob_size); value offsets are absolute from the TIFF header. */
static void tdw_serialize_sub(uint8_t *blob, const tinydng_field *fields,
                                size_t count, uint64_t blob_off, int be) {
  size_t head = 2 + count * 12u + 4u;
  size_t running = head;
  size_t i;
  td_put16(blob, (uint16_t)count, be);
  for (i = 0; i < count; i++) {
    const tinydng_field *f = &fields[i];
    uint8_t *ep = blob + 2 + i * 12u;
    td_put16(ep, f->tag, be);
    td_put16(ep + 2, f->type, be);
    td_put32(ep + 4, f->count, be);
    if (f->size <= 4u) {
      memcpy(ep + 8, f->data, f->size);
      memset(ep + 8 + f->size, 0, 4u - f->size);
    } else {
      size_t padded = (f->size + 1u) & ~(size_t)1u;
      td_put32(ep + 8, (uint32_t)(blob_off + running), be);
      memcpy(blob + running, f->data, f->size);
      if (padded > f->size) blob[running + f->size] = 0;
      running += padded;
    }
  }
  td_put32(blob + 2 + count * 12u, 0u, be);
}

/* Serialize every reserved sub-IFD blob now that extras_base is known.
   Must run after td_writer_relayout_extras (final region positions). */
static tinydng_status tdw_serialize_subs(tinydng_writer *w,
                                           uint64_t extras_base,
                                           tinydng_error *err) {
  size_t k;
  for (k = 0; k < 2u; k++) {
    td_wentry *e = k == 0 ? w->sub_exif_entry : w->sub_gps_entry;
    const tinydng_field *fields = k == 0 ? w->sub_exif : w->sub_gps;
    size_t count = k == 0 ? w->sub_exif_count : w->sub_gps_count;
    uint64_t blob_off;
    if (!e) continue;
    if (!td_safe_add_u64(extras_base,
                         (uint64_t)(e->ext - w->w.extras), &blob_off) ||
        blob_off > (uint64_t)UINT32_MAX ||
        e->ext_len > (uint64_t)UINT32_MAX - blob_off) {
      td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag,
                   extras_base, "sub-IFD offset overflow");
      return TINYDNG_E_BOUNDS;
    }
    tdw_serialize_sub((uint8_t *)e->ext, fields, count, blob_off,
                        w->big_endian);
  }
  return TINYDNG_OK;
}

/* Forward: defined below with the streaming writer. */
static tinydng_status td_writer_relayout_extras(tinydng_writer *w,
                                                tinydng_error *err);

/* Header-first layout + emit (classic uncompressed strips only): fix the
   extras layout now, precompute every strip offset, serialize sub-IFDs,
   then emit header, IFD and extras in increasing-offset order so a
   non-seekable sink stays sequential. Strips append after at data_pos. */
static tinydng_status tdw_emit_head(tinydng_writer *w, tinydng_error *err) {
  uint64_t ifd_size, extras_base, pos;
  uint32_t k;
  tinydng_status st;
  st = td_writer_relayout_extras(w, err);
  if (st != TINYDNG_OK) return st;
  ifd_size = 2u + (uint64_t)w->w.entry_count * 12u + 4u; /* n <= 64 */
  extras_base = 8u + ifd_size;
  st = tdw_serialize_subs(w, extras_base, err);
  if (st != TINYDNG_OK) return st;
  /* Precompute strip offsets exactly as td_writer_put_segment advances.
     reserve_head: zero gap after the extras, before the first strip. */
  pos = extras_base + (uint64_t)w->w.extras_len;
  if (w->head_reserve > 0u) {   /* without a reserve: the original layout */
    if (pos & 1u) pos++;
    pos += w->head_reserve;
  }
  for (k = 0; k < w->seg_count; k++) {
    uint64_t y = (uint64_t)k * (uint64_t)w->rows_per_strip;
    uint32_t rows = w->rows_per_strip;
    size_t len;
    if (y + (uint64_t)rows > (uint64_t)w->height) {
      rows = w->height - (uint32_t)y;
    }
    if (!td_safe_mul_size((size_t)w->width, (size_t)rows, &len) ||
        !td_safe_mul_size(len, (size_t)w->spp, &len) ||
        !td_safe_mul_size(len, (size_t)w->bps / 8u, &len) ||
        pos > (uint64_t)UINT32_MAX) {
      td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, pos,
                   "header-first strip layout overflow");
      return TINYDNG_E_BOUNDS;
    }
    w->segs[k].offset = pos;
    w->segs[k].byte_count = (uint64_t)len;
    pos += (uint64_t)len;
    if (pos & 1u) pos++; /* put_segment's alignment pad byte */
  }
  td_writer_patch_segs(w);
  if (w->w.failed) {
    td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "header-first segment patch overflow");
    return TINYDNG_E_INTERNAL;
  }
  st = td_writer_put_header(&w->sink, w->big_endian, 0, 8u, err);
  if (st != TINYDNG_OK) return st;
  st = td_writer_emit_ifd(&w->w, &w->sink, 8u, extras_base, err);
  if (st != TINYDNG_OK) return st;
  if (w->w.extras_len > 0u) {
    if (w->sink.write(&w->sink, extras_base, w->w.extras, w->w.extras_len) !=
        w->w.extras_len) {
      return td_wio_err(&w->sink, extras_base, err);
    }
  }
  {
    /* Zero fill up to the first strip (alignment byte + reserve_head):
       the sink is sequential. */
    static const uint8_t zeros[4096] = {0};
    uint64_t at = extras_base + (uint64_t)w->w.extras_len;
    while (at < w->segs[0].offset) {
      uint64_t n = w->segs[0].offset - at;
      if (n > sizeof zeros) n = sizeof zeros;
      if (w->sink.write(&w->sink, at, zeros, (size_t)n) != (size_t)n) {
        return td_wio_err(&w->sink, at, err);
      }
      at += n;
    }
  }
  w->data_pos = w->segs[0].offset;
  return TINYDNG_OK;
}

tinydng_status tinydng_writer_create(tinydng_context *ctx,
                                     tinydng_write_io sink,
                                     const tinydng_write_image *meta,
                                     const tinydng_write_options *opts,
                                     const tinydng_tiling *tiling,
                                     tinydng_writer **out,
                                     tinydng_error *err) {
  tinydng_writer *w;
  uint16_t spp, bps, sfmt, photo, comp;
  uint32_t across = 1u, down = 1u;
  uint32_t seg_count;
  size_t seg_bytes;
  int be;
  tinydng_status st;

  tinydng_error_clear(err);
  if (!ctx || !meta || !out || !sink.write) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_writer_create");
    return TINYDNG_E_INVALID_ARG;
  }
  *out = NULL;
  spp = meta->samples_per_pixel ? meta->samples_per_pixel : 1u;
  bps = meta->bits_per_sample ? meta->bits_per_sample : 8u;
  sfmt = meta->sample_format ? meta->sample_format : TINYDNG_SAMPLEFORMAT_UINT;
  if (bps != 8u && bps != 16u && bps != 32u) {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer supports 8/16/32-bit only (got %u)", (unsigned)bps);
    return TINYDNG_E_UNSUPPORTED;
  }
  if (meta->width == 0u || meta->height == 0u || spp == 0u) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "invalid image dimensions");
    return TINYDNG_E_INVALID_ARG;
  }
  if (spp > 16u) {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer supports at most 16 samples per pixel (got %u)",
                 (unsigned)spp);
    return TINYDNG_E_UNSUPPORTED;
  }
  comp = opts ? opts->compression : 0u;
  if (comp == 0u || comp == TINYDNG_COMPRESSION_NONE) {
    comp = TINYDNG_COMPRESSION_NONE;
  } else if (comp == TINYDNG_COMPRESSION_LZW) {
    comp = TINYDNG_COMPRESSION_LZW;
  } else if (comp == TINYDNG_COMPRESSION_PACKBITS) {
    comp = TINYDNG_COMPRESSION_PACKBITS;
  } else if (comp == TINYDNG_COMPRESSION_NEW_JPEG ||
             comp == TINYDNG_COMPRESSION_OLD_JPEG) {
    if (bps != 16u) {
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "lossless JPEG writer requires 16-bit samples");
      return TINYDNG_E_UNSUPPORTED;
    }
    comp = TINYDNG_COMPRESSION_NEW_JPEG;
  } else if (comp == TINYDNG_COMPRESSION_JPEG_XL) {
    /* Lossless unsigned 16-bit single-channel strips. */
    if (bps != 16u || spp != 1u || sfmt != TINYDNG_SAMPLEFORMAT_UINT) {
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "JPEG XL writer requires 16-bit single-channel input");
      return TINYDNG_E_UNSUPPORTED;
    }
    comp = TINYDNG_COMPRESSION_JPEG_XL;
  } else {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "unsupported writer compression %u", (unsigned)comp);
    return TINYDNG_E_UNSUPPORTED;
  }

  photo = meta->photometric;
  if (photo == 0u) {
    if (opts && opts->as_dng && meta->cfa && meta->cfa->present) {
      photo = TD_PHOTO_CFA;
    } else if (spp >= 3u) {
      photo = TD_PHOTO_RGB;
    } else {
      photo = TD_PHOTO_MINISBLACK;
    }
  }

  if (comp == TINYDNG_COMPRESSION_JPEG_XL && tiling &&
      tiling->tile_width && tiling->tile_length) {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "JPEG XL copy-through requires strips");
    return TINYDNG_E_UNSUPPORTED;
  }
  w = (tinydng_writer *)td_ctx_calloc(ctx, sizeof(*w), err);
  if (!w) {
    return TINYDNG_E_OOM;
  }
  w->ctx = ctx;
  w->sink = sink;
  be = opts ? (opts->big_endian != 0) : 0;
  w->big_endian = be;
  w->bigtiff = opts ? (opts->bigtiff != 0) : 0;
  w->width = meta->width;
  w->height = meta->height;
  w->spp = spp;
  w->bps = bps;
  w->sfmt = sfmt;
  w->photo = photo;
  w->compression = comp;
  w->header_first = opts && opts->header_first;
  w->head_reserve = opts ? ((uint64_t)opts->reserve_head + 1u) & ~(uint64_t)1u : 0u;
  w->precompressed = opts && opts->precompressed;
  if (w->precompressed && comp != TINYDNG_COMPRESSION_JPEG_XL) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "precompressed input requires JPEG XL compression (52546)");
    td_writer_destroy(w);
    return TINYDNG_E_INVALID_ARG;
  }
  if (comp == TINYDNG_COMPRESSION_JPEG_XL && !w->precompressed &&
      !tinydng_has_jxl_encoder()) {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "JPEG XL encoding requires a libjxl-enabled build (TINYDNG_ENABLE_JXL=ON)");
    td_writer_destroy(w);
    return TINYDNG_E_UNSUPPORTED;
  }
  w->jxl_effort = opts && opts->jxl_effort ? opts->jxl_effort : 3u;
  w->jxl_num_threads = opts ? opts->jxl_num_threads : 0u;
  if (w->jxl_effort > 9u) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "JPEG XL effort must be 0 (default) or 1..9");
    td_writer_destroy(w);
    return TINYDNG_E_INVALID_ARG;
  }
  w->ljpeg_arithmetic = opts ? (opts->ljpeg_arithmetic != 0) : 0;
  w->ljpeg_predictor =
      (opts && opts->ljpeg_predictor) ? opts->ljpeg_predictor : 1u;
  w->ljpeg_restart_interval = opts ? opts->ljpeg_restart_interval_mcus : 0u;
  if (w->ljpeg_predictor < 1u || w->ljpeg_predictor > 7u ||
      (w->ljpeg_arithmetic && comp != TINYDNG_COMPRESSION_NEW_JPEG) ||
      (w->ljpeg_restart_interval && comp != TINYDNG_COMPRESSION_NEW_JPEG)) {
    td_set_error(
        err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
        "lossless JPEG options require compression=7 and predictor 1..7");
    td_writer_destroy(w);
    return TINYDNG_E_INVALID_ARG;
  }

  if (tiling && tiling->tile_width > 0u && tiling->tile_length > 0u) {
    if (tiling->tile_width > 0xFFFFu || tiling->tile_length > 0xFFFFu) {
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "tile dims must be <= 65535");
      td_writer_destroy(w);
      return TINYDNG_E_UNSUPPORTED;
    }
    w->tiled = 1;
    w->tile_width = tiling->tile_width;
    w->tile_length = tiling->tile_length;
    across = td_wceil(meta->width, tiling->tile_width);
    down = td_wceil(meta->height, tiling->tile_length);
  } else {
    uint32_t rps = (tiling && tiling->rows_per_strip > 0u)
                       ? tiling->rows_per_strip
                       : meta->height;
    w->rows_per_strip = rps;
    down = td_wceil(meta->height, rps);
  }
  if (comp == TINYDNG_COMPRESSION_NEW_JPEG) {
    /* The LJPEG encoder's hard limits: SOF3 dims are 16-bit and components
     * 1..4. Validate here so create() fails with E_UNSUPPORTED instead of
     * every write_strip/write_tile failing later with E_INTERNAL. */
    if ((uint64_t)meta->width > 0xFFFFu || (uint64_t)meta->height > 0xFFFFu ||
        spp < 1u || spp > 4u) {
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "lossless JPEG requires dims <= 65535 and spp in 1..4 "
                   "(got %ux%u spp=%u)",
                   meta->width, meta->height, (unsigned)spp);
      td_writer_destroy(w);
      return TINYDNG_E_UNSUPPORTED;
    }
    if (w->ljpeg_restart_interval != 0u) {
      uint32_t segment_width = w->tiled ? w->tile_width : w->width;
      if (segment_width == 0u ||
          w->ljpeg_restart_interval % segment_width != 0u) {
        td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                     "lossless JPEG restart interval must be a multiple "
                     "of the segment width (%u)",
                     segment_width);
        td_writer_destroy(w);
        return TINYDNG_E_INVALID_ARG;
      }
    }
  }
  if ((uint64_t)across * (uint64_t)down > 0xFFFFFFu) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "segment count too large (%u x %u)", across, down);
    td_writer_destroy(w);
    return TINYDNG_E_BOUNDS;
  }
  seg_count = across * down;
  w->seg_count = seg_count;
  if (!td_safe_mul_size((size_t)seg_count, sizeof(td_writer_seg), &seg_bytes)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "segment table size overflow");
    td_writer_destroy(w);
    return TINYDNG_E_BOUNDS;
  }
  w->segs = (td_writer_seg *)td_ctx_calloc(ctx, seg_bytes, err);
  if (!w->segs) {
    td_writer_destroy(w);
    return TINYDNG_E_OOM;
  }

  w->w.ctx = ctx;
  w->w.big_endian = be;
  w->w.bigtiff = w->bigtiff;
  w->w.extras_cap = w->bigtiff ? (4u * 1024u * 1024u) : TD_WMAX_EXTRAS;
  w->w.extras = (uint8_t *)td_ctx_alloc(ctx, w->w.extras_cap, err);
  if (!w->w.extras) {
    td_writer_destroy(w);
    return TINYDNG_E_OOM;
  }

  /* --- core TIFF tags --- */
  td_add_long(&w->w, TD_TAG_IMAGE_WIDTH, meta->width);
  td_add_long(&w->w, TD_TAG_IMAGE_LENGTH, meta->height);
  {
    uint16_t bpsv[16];
    uint16_t k;
    for (k = 0; k < spp && k < 16u; k++) {
      bpsv[k] = bps;
    }
    if (spp == 1u) {
      td_add_short(&w->w, TD_TAG_BITS_PER_SAMPLE, bps);
    } else {
      td_add_shorts(&w->w, TD_TAG_BITS_PER_SAMPLE, bpsv, spp);
    }
  }
  td_add_short(&w->w, TD_TAG_COMPRESSION, comp);
  if (comp == TINYDNG_COMPRESSION_NEW_JPEG) {
    td_add_short(&w->w, TD_TAG_PREDICTOR, w->ljpeg_predictor);
  }
  td_add_short(&w->w, TD_TAG_PHOTOMETRIC, photo);
  td_add_short(&w->w, TD_TAG_SAMPLES_PER_PIXEL, spp);
  {
    uint16_t sfv[16];
    uint16_t k;
    for (k = 0; k < spp && k < 16u; k++) {
      sfv[k] = sfmt;
    }
    if (spp == 1u) {
      td_add_short(&w->w, TD_TAG_SAMPLE_FORMAT, sfmt);
    } else {
      td_add_shorts(&w->w, TD_TAG_SAMPLE_FORMAT, sfv, spp);
    }
  }

  /* --- segment layout tags --- */
  if (w->tiled) {
    uint16_t off_type = w->bigtiff ? TD_TYPE_LONG8 : TD_TYPE_LONG;
    size_t elem_sz = w->bigtiff ? 8u : 4u;
    td_add_short(&w->w, TD_TAG_TILE_WIDTH, (uint16_t)tiling->tile_width);
    td_add_short(&w->w, TD_TAG_TILE_LENGTH, (uint16_t)tiling->tile_length);
    if (seg_count == 1u) {
      if (w->bigtiff) {
        td_add_long8(&w->w, TD_TAG_TILE_OFFSETS, 0);
        td_add_long8(&w->w, TD_TAG_TILE_BYTE_COUNTS, 0);
      } else {
        td_add_long(&w->w, TD_TAG_TILE_OFFSETS, 0);
        td_add_long(&w->w, TD_TAG_TILE_BYTE_COUNTS, 0);
      }
    } else {
      uint8_t *offs = td_reserve(&w->w, (size_t)seg_count * elem_sz);
      uint8_t *cnts = td_reserve(&w->w, (size_t)seg_count * elem_sz);
      td_add_reserved(&w->w, TD_TAG_TILE_OFFSETS, off_type, seg_count,
                      offs, (size_t)seg_count * elem_sz);
      td_add_reserved(&w->w, TD_TAG_TILE_BYTE_COUNTS, off_type, seg_count,
                      cnts, (size_t)seg_count * elem_sz);
    }
  } else {
    uint16_t off_type = w->bigtiff ? TD_TYPE_LONG8 : TD_TYPE_LONG;
    size_t elem_sz = w->bigtiff ? 8u : 4u;
    if (seg_count == 1u) {
      if (w->bigtiff) {
        td_add_long8(&w->w, TD_TAG_STRIP_OFFSETS, 0);
        td_add_long8(&w->w, TD_TAG_STRIP_BYTE_COUNTS, 0);
      } else {
        td_add_long(&w->w, TD_TAG_STRIP_OFFSETS, 0);
        td_add_long(&w->w, TD_TAG_STRIP_BYTE_COUNTS, 0);
      }
      td_add_long(&w->w, TD_TAG_ROWS_PER_STRIP, meta->height);
    } else {
      uint8_t *offs = td_reserve(&w->w, (size_t)seg_count * elem_sz);
      uint8_t *cnts = td_reserve(&w->w, (size_t)seg_count * elem_sz);
      td_add_reserved(&w->w, TD_TAG_STRIP_OFFSETS, off_type, seg_count,
                      offs, (size_t)seg_count * elem_sz);
      td_add_long(&w->w, TD_TAG_ROWS_PER_STRIP, w->rows_per_strip);
      td_add_reserved(&w->w, TD_TAG_STRIP_BYTE_COUNTS, off_type, seg_count,
                      cnts, (size_t)seg_count * elem_sz);
    }
  }

  /* --- optional DNG metadata --- */
  if (opts && opts->as_dng) {
    const tinydng_raw_info *raw = meta->raw;
    const tinydng_cfa *cfa = meta->cfa;
    /* TIFF 6.0 specifies LONG for NewSubfileType. */
    td_add_long(&w->w, TD_TAG_NEW_SUBFILE_TYPE, 0);
    if (cfa && cfa->present) {
      uint16_t dim[2];
      dim[0] = cfa->pattern_dim[0] ? cfa->pattern_dim[0] : 2u;
      dim[1] = cfa->pattern_dim[1] ? cfa->pattern_dim[1] : 2u;
      td_add_shorts(&w->w, TD_TAG_CFA_REPEAT_PATTERN_DIM, dim, 2);
      /* Clamp counts to the fixed-size arrays in tinydng_cfa; a
       * inconsistently-initialized caller struct must not make the writer
       * read past the end of pattern[16] / plane_color[4]. */
      if (cfa->pattern_size) {
        uint32_t pn = cfa->pattern_size;
        if (pn > (uint32_t)sizeof(cfa->pattern)) {
          pn = (uint32_t)sizeof(cfa->pattern);
        }
        td_add_bytes(&w->w, TD_TAG_CFA_PATTERN, cfa->pattern, pn);
      }
      if (cfa->plane_color_count) {
        uint32_t cn = cfa->plane_color_count;
        if (cn > (uint32_t)sizeof(cfa->plane_color)) {
          cn = (uint32_t)sizeof(cfa->plane_color);
        }
        td_add_bytes(&w->w, TD_TAG_CFA_PLANE_COLOR, cfa->plane_color, cn);
      }
    }
    if (raw) {
      if (raw->has_dng_version) {
        td_add_bytes(&w->w, TD_TAG_DNG_VERSION, raw->dng_version, 4);
      } else {
        uint8_t ver[4] = {1u, (comp == TINYDNG_COMPRESSION_JPEG_XL ? 7u : 4u), 0u, 0u};
        td_add_bytes(&w->w, TD_TAG_DNG_VERSION, ver, 4);
      }
      if (raw->black_level_present) {
        uint32_t bl[4];
        uint32_t k, n = (cfa && cfa->pattern_size) ? 1u : spp;
        if (n > 4u) {
          n = 4u;
        }
        for (k = 0; k < n; k++) {
          bl[k] = (uint32_t)(raw->black_level[k] < 0 ? 0 : raw->black_level[k]);
        }
        td_add_longs(&w->w, TD_TAG_BLACK_LEVEL, bl, n);
      }
      if (raw->white_level_present) {
        uint32_t wl = (uint32_t)(raw->white_level[0] < 0 ? 0
                                                         : raw->white_level[0]);
        td_add_long(&w->w, TD_TAG_WHITE_LEVEL, wl);
      }
      if (raw->color_matrix_present) {
        td_add_srationals(&w->w, TD_TAG_COLOR_MATRIX1, raw->color_matrix1, 9);
      }
      if (raw->has_as_shot_neutral) {
        td_add_rationals(&w->w, TD_TAG_AS_SHOT_NEUTRAL, raw->as_shot_neutral, 3);
      }
      if (raw->calibration_illuminant1) {
        td_add_short(&w->w, TD_TAG_CALIBRATION_ILLUMINANT1,
                     raw->calibration_illuminant1);
      }
    }
  }

  /* Caller-provided TIFF fields, including DOUBLE and opaque payloads. */
  if (meta->field_count && !meta->fields) w->w.failed = 1;
  for (size_t i = 0; !w->w.failed && i < meta->field_count; ++i) {
    const tinydng_field *f = &meta->fields[i];
    if (!tdw_field_ok(f)) { w->w.failed = 1; break; }
    for (size_t j = 0; j < w->w.entry_count; ++j) {
      if (w->w.entries[j].tag == f->tag) w->w.failed = 1;
    }
    if (!w->w.failed) td_add(&w->w, f->tag, f->type, f->count, f->data, f->size);
  }

  /* JPEG XL needs DNG 1.7 version tags even without as_dng/raw. */
  if (!w->w.failed && comp == TINYDNG_COMPRESSION_JPEG_XL) {
    const uint16_t tags[2] = {TD_TAG_DNG_VERSION, TD_TAG_DNG_BACKWARD_VERSION};
    const uint8_t ver[4] = {1, 7, 0, 0};
    for (size_t k = 0; k < 2; k++) {
      size_t j;
      for (j = 0; j < w->w.entry_count; j++) {
        td_wentry *e = &w->w.entries[j];
        if (e->tag != tags[k]) continue;
        if (e->type != TD_TYPE_BYTE || e->count != 4 ||
            memcmp(e->value, ver, 4) < 0) w->w.failed = 1;
        break;
      }
      if (j == w->w.entry_count) td_add_bytes(&w->w, tags[k], ver, 4);
    }
  }

  /* nested EXIF/GPS sub-IFDs: validate + copy now, reserve the blob
     regions (sizes are layout-independent); contents serialize once absolute
     offsets exist (header-first: at create; streaming: at finish). */
  if (!w->w.failed &&
      (meta->exif_field_count || meta->gps_field_count)) {
    const tinydng_field *lists[2] = {meta->exif_fields, meta->gps_fields};
    const size_t counts[2] = {meta->exif_field_count, meta->gps_field_count};
    const uint16_t ptrs[2] = {TD_W_TAG_EXIF_IFD, TD_W_TAG_GPS_IFD};
    size_t k;
    if (w->bigtiff) {
      td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "sub-IFDs require classic TIFF");
      td_writer_destroy(w);
      return TINYDNG_E_UNSUPPORTED;
    }
    for (k = 0; k < 2u; ++k) {
      tinydng_field *copy = NULL;
      size_t blob_size = 0;
      uint8_t *region;
      size_t j;
      if (!counts[k]) continue;
      if (!lists[k]) { w->w.failed = 1; break; }
      for (j = 0; j < w->w.entry_count; ++j) {
        if (w->w.entries[j].tag == ptrs[k]) w->w.failed = 1;
      }
      if (w->w.failed) break;
      st = tdw_copy_sub(ctx, lists[k], counts[k], &copy, err);
      if (st != TINYDNG_OK) {
        td_writer_destroy(w);
        return st;
      }
      if (k == 0) w->sub_exif = copy;
      else w->sub_gps = copy;
      if (!tdw_sub_blob_size(copy, counts[k], &blob_size)) {
        td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, ptrs[k],
                     0, "sub-IFD size overflow");
        td_writer_destroy(w);
        return TINYDNG_E_BOUNDS;
      }
      region = td_reserve(&w->w, blob_size);
      if (!region) break; /* w->failed set; handled below */
      td_add_reserved(&w->w, ptrs[k], TD_TYPE_LONG, 1u, region, blob_size);
      if (k == 0) {
        w->sub_exif = copy;
        w->sub_exif_count = counts[k];
      } else {
        w->sub_gps = copy;
        w->sub_gps_count = counts[k];
      }
    }
  }

  if (w->w.failed) {
    td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer ran out of tag/extras capacity");
    td_writer_destroy(w);
    return TINYDNG_E_INTERNAL;
  }

  /* Sort entries by tag (TIFF requires ascending). */
  qsort(w->w.entries, w->w.entry_count, sizeof(td_wentry), td_entry_cmp);

  /* locate the sub-IFD pointer entries at their sorted slots. */
  if (w->sub_exif_count || w->sub_gps_count) {
    size_t i;
    for (i = 0; i < w->w.entry_count; i++) {
      if (w->w.entries[i].tag == TD_W_TAG_EXIF_IFD) {
        w->sub_exif_entry = &w->w.entries[i];
      } else if (w->w.entries[i].tag == TD_W_TAG_GPS_IFD) {
        w->sub_gps_entry = &w->w.entries[i];
      }
    }
    if (!!w->sub_exif_count != !!w->sub_exif_entry ||
        !!w->sub_gps_count != !!w->sub_gps_entry) {
      td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "sub-IFD pointer entry lost in sort");
      td_writer_destroy(w);
      return TINYDNG_E_INTERNAL;
    }
  }

  if (w->header_first) {
    /* Uncompressed sizes are known upfront, so the whole header (IFD +
       extras + sub-IFDs) goes out now and strips append after it — a
       non-seekable sink never needs a backward patch. */
    if (w->tiled || w->compression != TINYDNG_COMPRESSION_NONE ||
        w->bigtiff) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "header-first needs uncompressed classic strips");
      td_writer_destroy(w);
      return TINYDNG_E_INVALID_ARG;
    }
    st = tdw_emit_head(w, err);
    if (st != TINYDNG_OK) {
      td_writer_destroy(w);
      return st;
    }
    *out = w;
    return TINYDNG_OK;
  }

  /* Header placeholder; the IFD offset is patched at finish. */
  st = td_writer_put_header(&w->sink, be, w->bigtiff, 0, err);
  if (st != TINYDNG_OK) {
    td_writer_destroy(w);
    return st;
  }
  /* Pre-allocate the LZW hash table if LZW compression is selected so it can
     be reused across strips/tiles without repeated alloc/free. */
  if (comp == TINYDNG_COMPRESSION_LZW) {
    w->lzw_tbl.keys = (uint32_t *)td_ctx_alloc(
        ctx, (size_t)TD_LZW_HASH_SIZE * sizeof(uint32_t), err);
    w->lzw_tbl.codes = (uint16_t *)td_ctx_alloc(
        ctx, (size_t)TD_LZW_HASH_SIZE * sizeof(uint16_t), err);
    if (!w->lzw_tbl.keys || !w->lzw_tbl.codes) {
      td_writer_destroy(w);
      return TINYDNG_E_OOM;
    }
  }
  w->data_pos = w->bigtiff ? 16u : 8u;
  if (!w->bigtiff) w->data_pos += w->head_reserve;
  *out = w;
  return TINYDNG_OK;
}

static tinydng_status td_writer_put_segment(tinydng_writer *w, uint32_t index,
                                            const void *pixels, uint32_t pw,
                                            uint32_t ph, tinydng_error *err) {
  size_t len = 0;
  tinydng_status st;
  uint64_t at;
  if (!w || !pixels) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to writer segment write");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->finished) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer already finished");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->precompressed) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "use tinydng_writer_write_compressed_strip for precompressed input");
    return TINYDNG_E_INVALID_ARG;
  }
  at = w->data_pos;
  if (index >= w->seg_count) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "segment index %u out of range (count %u)", index,
                 w->seg_count);
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->header_first) {
    /* Header-first offsets are precomputed: a non-seekable sink needs
       strict index order, and the running position must hit the plan. */
    if (index != w->next_seg) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "header-first strips must arrive in index order");
      return TINYDNG_E_INVALID_ARG;
    }
    if (at != w->segs[index].offset) {
      td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, at,
                   "header-first strip position missed its plan");
      return TINYDNG_E_INTERNAL;
    }
  } else if (w->segs[index].offset != 0u) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "segment %u written twice", index);
    return TINYDNG_E_INVALID_ARG;
  }
  /* Fail fast: a classic-TIFF offset/length overflow must be reported before
     the payload is encoded + written (the old order orphaned the bytes). The
     worst-case stored size is bounded by pw*ph*spp*bps/8. */
  if (!w->bigtiff && at > (uint64_t)UINT32_MAX) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload exceeds classic TIFF offset limits");
    return TINYDNG_E_BOUNDS;
  }
  st = td_writer_put_payload(w, (const uint8_t *)pixels, pw, ph, at, &len, err);
  if (st != TINYDNG_OK) {
    return st;
  }
  if (!w->bigtiff && len > (size_t)UINT32_MAX) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload exceeds classic TIFF offset limits");
    return TINYDNG_E_BOUNDS;
  }
  w->segs[index].offset = at;
  w->segs[index].byte_count = (uint64_t)len;
  if (!td_safe_add_u64(at, (uint64_t)len, &w->data_pos)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload position overflow");
    return TINYDNG_E_BOUNDS;
  }
  if (w->data_pos & 1u) {
    uint8_t zero = 0;
    if (w->sink.write(&w->sink, w->data_pos, &zero, 1) != 1u) {
      return td_wio_err(&w->sink, w->data_pos, err);
    }
    w->data_pos++;
  }
  if (w->header_first) w->next_seg++;
  return TINYDNG_OK;
}

tinydng_status tinydng_writer_write_tile(tinydng_writer *w, uint32_t tile_index,
                                         const void *pixels,
                                         tinydng_error *err) {
  uint32_t across, pw, ph;
  uint64_t x, y;
  uint8_t *padded = NULL;
  const uint8_t *src = (const uint8_t *)pixels;
  tinydng_status st;
  if (!w) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null writer");
    return TINYDNG_E_INVALID_ARG;
  }
  if (!w->tiled) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer is not tiled (use tinydng_writer_write_strip)");
    return TINYDNG_E_INVALID_ARG;
  }
  if (!pixels) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null tile pixels");
    return TINYDNG_E_INVALID_ARG;
  }
  if (tile_index >= w->seg_count) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "tile index %u out of range", tile_index);
    return TINYDNG_E_INVALID_ARG;
  }
  across = td_wceil(w->width, w->tile_width);
  x = (uint64_t)(tile_index % across) * w->tile_width;
  y = (uint64_t)(tile_index / across) * w->tile_length;
  pw = w->tile_width;
  ph = w->tile_length;
  if (x + pw > (uint64_t)w->width) {
    pw = (uint32_t)((uint64_t)w->width - x);
  }
  if (y + ph > (uint64_t)w->height) {
    ph = (uint32_t)((uint64_t)w->height - y);
  }
  /* DNG requires every tile stream to carry the FULL tile dims (the loader
     decodes tile_width x tile_length and blits only the valid region), so
     edge tiles are padded to the full tile size before encoding. */
  if (pw != w->tile_width || ph != w->tile_length) {
    size_t sb = (size_t)w->bps / 8u;
    size_t full_row;
    size_t src_row;
    size_t pad_bytes;
    uint32_t r;
    if (!td_safe_mul_size((size_t)w->tile_width, (size_t)w->spp,
                          &full_row) ||
        !td_safe_mul_size(full_row, sb, &full_row) ||
        !td_safe_mul_size((size_t)pw, (size_t)w->spp, &src_row) ||
        !td_safe_mul_size(src_row, sb, &src_row) ||
        !td_safe_mul_size((size_t)w->tile_width, (size_t)w->tile_length,
                          &pad_bytes) ||
        !td_safe_mul_size(pad_bytes, (size_t)w->spp, &pad_bytes) ||
        !td_safe_mul_size(pad_bytes, sb, &pad_bytes)) {
      td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "padded tile size overflow");
      return TINYDNG_E_BOUNDS;
    }
    padded = (uint8_t *)td_ctx_calloc(w->ctx, pad_bytes, err);
    if (!padded) {
      return TINYDNG_E_OOM;
    }
    for (r = 0; r < ph; r++) {
      memcpy(padded + (size_t)r * full_row, src + (size_t)r * src_row,
             src_row);
    }
    src = padded;
  }
  st = td_writer_put_segment(w, tile_index, src, w->tile_width,
                             w->tile_length, err);
  if (padded) {
    td_ctx_free(w->ctx, padded);
  }
  return st;
}

tinydng_status tinydng_writer_write_strip(tinydng_writer *w,
                                          uint32_t strip_index,
                                          const void *pixels,
                                          tinydng_error *err) {
  uint64_t y;
  uint32_t ph;
  if (!w) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null writer");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->tiled) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer is tiled (use tinydng_writer_write_tile)");
    return TINYDNG_E_INVALID_ARG;
  }
  if (strip_index >= w->seg_count) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "strip index %u out of range", strip_index);
    return TINYDNG_E_INVALID_ARG;
  }
  y = (uint64_t)strip_index * w->rows_per_strip;
  ph = w->rows_per_strip;
  if (y + ph > (uint64_t)w->height) {
    ph = (uint32_t)((uint64_t)w->height - y);
  }
  return td_writer_put_segment(w, strip_index, pixels, w->width, ph, err);
}

/* store one already-compressed strip verbatim (JPEG XL
   codestream). Mirrors the non-header-first tail of td_writer_put_segment,
   minus geometry-derived sizing: the caller owns the byte count. */
tinydng_status tinydng_writer_write_compressed_strip(tinydng_writer *w,
                                                     uint32_t strip_index,
                                                     const void *data,
                                                     size_t len,
                                                     tinydng_error *err) {
  uint64_t at;
  if (!w || !data) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to compressed strip write");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->tiled) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer is tiled (compressed strips need striped layout)");
    return TINYDNG_E_INVALID_ARG;
  }
  if (!w->precompressed || w->compression != TINYDNG_COMPRESSION_JPEG_XL) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "compressed strips need a precompressed JPEG XL writer");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->finished) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer already finished");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->header_first) {
    td_set_error(err, TINYDNG_E_UNSUPPORTED, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "header-first offsets are precomputed from raster geometry");
    return TINYDNG_E_UNSUPPORTED;
  }
  if (strip_index >= w->seg_count) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "segment index %u out of range (count %u)", strip_index,
                 w->seg_count);
    return TINYDNG_E_INVALID_ARG;
  }
  if (len == 0u || len > (size_t)UINT32_MAX) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "compressed strip size out of classic TIFF range");
    return TINYDNG_E_BOUNDS;
  }
  at = w->data_pos;
  if (w->segs[strip_index].offset != 0u) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "segment %u written twice", strip_index);
    return TINYDNG_E_INVALID_ARG;
  }
  if (!w->bigtiff && at > (uint64_t)UINT32_MAX) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload exceeds classic TIFF offset limits");
    return TINYDNG_E_BOUNDS;
  }
  if (w->sink.write(&w->sink, at, data, len) != len) {
    return td_wio_err(&w->sink, at, err);
  }
  w->segs[strip_index].offset = at;
  w->segs[strip_index].byte_count = (uint64_t)len;
  if (!td_safe_add_u64(at, (uint64_t)len, &w->data_pos)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, at,
                 "payload position overflow");
    return TINYDNG_E_BOUNDS;
  }
  if (w->data_pos & 1u) {
    uint8_t zero = 0;
    if (w->sink.write(&w->sink, w->data_pos, &zero, 1) != 1u) {
      return td_wio_err(&w->sink, w->data_pos, err);
    }
    w->data_pos++;
  }
  return TINYDNG_OK;
}

/* The extras buffer is laid out in entry-ADD order, but the IFD's running
   offsets walk the SORTED entries. After patching, rebuild the buffer in
   sorted-entry order (and fix the entry pointers) so the two agree. */
static tinydng_status td_writer_relayout_extras(tinydng_writer *w,
                                                tinydng_error *err) {
  size_t running = 0;
  size_t i;
  uint8_t *nb = (uint8_t *)td_ctx_alloc(w->ctx, w->w.extras_cap, err);
  if (!nb) {
    return TINYDNG_E_OOM;
  }
  for (i = 0; i < w->w.entry_count; i++) {
    td_wentry *e = &w->w.entries[i];
    if (e->ext_len > 0u) {
      size_t padded;
      if (!td_safe_add_size(e->ext_len, 1u, &padded) ||
          padded > w->w.extras_cap || running > w->w.extras_cap - padded) {
        td_ctx_free(w->ctx, nb);
        td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, e->tag, 0,
                     "IFD extras layout overflow");
        return TINYDNG_E_BOUNDS;
      }
      padded &= ~(size_t)1u;
      memcpy(nb + running, e->ext, e->ext_len);
      if (padded > e->ext_len) {
        nb[running + e->ext_len] = 0;
      }
      e->ext = nb + running;
      running += padded;
    }
  }
  td_ctx_free(w->ctx, w->w.extras);
  w->w.extras = nb;
  w->w.extras_len = running;
  return TINYDNG_OK;
}

tinydng_status tinydng_writer_finish(tinydng_writer *w, tinydng_error *err) {
  uint64_t extras_base, ifd_off;
  tinydng_status st = TINYDNG_OK;
  uint32_t i;

  tinydng_error_clear(err);
  if (!w) {
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->finished) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer already finished");
    return TINYDNG_E_INVALID_ARG;
  }
  if (w->header_first) {
    /* Header, IFD and extras went out at create; only completeness left. */
    if (w->next_seg != w->seg_count) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "segment %u was never written", w->next_seg);
      st = TINYDNG_E_INVALID_ARG;
      goto cleanup;
    }
    goto flush;
  }
  for (i = 0; i < w->seg_count; i++) {
    if (w->segs[i].offset == 0u) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "segment %u was never written", i);
      st = TINYDNG_E_INVALID_ARG;
      goto cleanup;
    }
  }
  td_writer_patch_segs(w);
  if (w->w.failed) {
    td_set_error(err, TINYDNG_E_INTERNAL, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "writer ran out of extras capacity");
    st = TINYDNG_E_INTERNAL;
    goto cleanup;
  }
  st = td_writer_relayout_extras(w, err);
  if (st != TINYDNG_OK) {
    goto cleanup;
  }

  extras_base = w->data_pos; /* already even-aligned */
  /* reserve_head: extras + IFD0 in the gap after the header when they fit. */
  if (!w->bigtiff && w->head_reserve > 0u &&
      (uint64_t)w->w.extras_len + 2u + 12u * (uint64_t)w->w.entry_count + 4u <= w->head_reserve) {
    extras_base = 8u;
  }
  st = tdw_serialize_subs(w, extras_base, err);
  if (st != TINYDNG_OK) {
    goto cleanup;
  }
  if (w->w.extras_len > 0u) {
    if (w->sink.write(&w->sink, extras_base, w->w.extras, w->w.extras_len) !=
        w->w.extras_len) {
      st = td_wio_err(&w->sink, extras_base, err);
      goto cleanup;
    }
  }
  if (!td_safe_add_u64(extras_base, (uint64_t)w->w.extras_len, &ifd_off)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0,
                 extras_base, "writer IFD offset overflow");
    st = TINYDNG_E_BOUNDS;
    goto cleanup;
  }
  if (!w->bigtiff && ifd_off > (uint64_t)UINT32_MAX) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, ifd_off,
                 "classic TIFF offset limit exceeded");
    st = TINYDNG_E_BOUNDS;
    goto cleanup;
  }
  st = td_writer_emit_ifd(&w->w, &w->sink, ifd_off, extras_base, err);
  if (st == TINYDNG_OK) {
    st = td_writer_put_header(&w->sink, w->big_endian, w->bigtiff, ifd_off, err);
  }
flush:
  /* Keep flushing internal so the public sink layout stays compatible. */
  if (st == TINYDNG_OK && w->sink.write == td_wio_file_write &&
      w->sink.size == td_wio_file_size &&
      w->sink.close == td_wio_file_close &&
      td_wio_file_flush(&w->sink) != 0) {
    td_set_error(err, TINYDNG_E_IO, TINYDNG_STAGE_WRITE, 0, 0,
                 w->sink.size(&w->sink),
                 "final sink flush failed (output may be truncated)");
    st = TINYDNG_E_IO;
  }

cleanup:
  td_writer_destroy(w);
  return st;
}

/* Validate img->data_size against the geometry (parity with the
   pre-writer behavior). */
static tinydng_status td_write_check_data(const tinydng_write_image *img,
                                          tinydng_error *err) {
  uint16_t spp = img->samples_per_pixel ? img->samples_per_pixel : 1u;
  uint16_t bps = img->bits_per_sample ? img->bits_per_sample : 8u;
  size_t expected;
  if (!td_safe_mul_size((size_t)img->width, (size_t)img->height, &expected) ||
      !td_safe_mul_size(expected, (size_t)spp, &expected) ||
      !td_safe_mul_size(expected, (size_t)bps / 8u, &expected)) {
    td_set_error(err, TINYDNG_E_BOUNDS, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "image size overflow");
    return TINYDNG_E_BOUNDS;
  }
  if (img->data_size < expected) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "data_size %zu < required %zu", img->data_size, expected);
    return TINYDNG_E_INVALID_ARG;
  }
  return TINYDNG_OK;
}

tinydng_status tinydng_write_memory(tinydng_context *ctx,
                                    const tinydng_write_image *img,
                                    const tinydng_write_options *opts,
                                    uint8_t **out_data, size_t *out_size,
                                    tinydng_error *err) {
  tinydng_writer *w = NULL;
  tinydng_write_io io;
  tinydng_status st;

  tinydng_error_clear(err);
  if (!ctx || !img || !out_data || !out_size || !img->data) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_write_memory");
    return TINYDNG_E_INVALID_ARG;
  }
  *out_data = NULL;
  *out_size = 0;
  /* precompressed input is a codestream, not a raster — the
     geometry-size check cannot apply; non-empty is the only invariant. */
  if (opts && opts->precompressed) {
    if (img->data_size == 0u) {
      td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                   "precompressed input is empty");
      return TINYDNG_E_INVALID_ARG;
    }
  } else {
    st = td_write_check_data(img, err);
    if (st != TINYDNG_OK) {
      return st;
    }
  }
  st = tinydng_write_io_open_memory(ctx, &io, err);
  if (st != TINYDNG_OK) {
    return st;
  }
  st = tinydng_writer_create(ctx, io, img, opts, NULL, &w, err);
  if (st != TINYDNG_OK) {
    io.close(&io);
    return st;
  }
  if (opts && opts->precompressed) {
    st = tinydng_writer_write_compressed_strip(w, 0, img->data, img->data_size, err);
  } else {
    st = tinydng_writer_write_strip(w, 0, img->data, err);
  }
  if (st != TINYDNG_OK) {
    /* Cleanup finish() clears `err`; use a scratch error so the original
       failure message survives. */
    tinydng_error cerr;
    tinydng_writer_finish(w, &cerr); /* releases writer state */
    io.close(&io);
    return st;
  }
  st = tinydng_writer_finish(w, err);
  if (st != TINYDNG_OK) {
    io.close(&io);
    return st;
  }
  st = tinydng_write_io_memory_take(ctx, &io, out_data, out_size, err);
  io.close(&io);
  return st;
}

void tinydng_buffer_free(tinydng_context *ctx, uint8_t *buf) {
  td_ctx_free(ctx, buf);
}

tinydng_status tinydng_write_file(tinydng_context *ctx, const char *path,
                                  const tinydng_write_image *img,
                                  const tinydng_write_options *opts,
                                  tinydng_error *err) {
  tinydng_writer *w = NULL;
  tinydng_write_io io;
  tinydng_status st;

  tinydng_error_clear(err);
  if (!ctx || !path || !img || !img->data) {
    td_set_error(err, TINYDNG_E_INVALID_ARG, TINYDNG_STAGE_WRITE, 0, 0, 0,
                 "null argument to tinydng_write_file");
    return TINYDNG_E_INVALID_ARG;
  }
  st = td_write_check_data(img, err);
  if (st != TINYDNG_OK) {
    return st;
  }
  st = tinydng_write_io_open_file(ctx, path, &io, err);
  if (st != TINYDNG_OK) {
    return st;
  }
  st = tinydng_writer_create(ctx, io, img, opts, NULL, &w, err);
  if (st != TINYDNG_OK) {
    io.close(&io);
    return st;
  }
  st = tinydng_writer_write_strip(w, 0, img->data, err);
  if (st != TINYDNG_OK) {
    /* Cleanup finish() clears `err`; use a scratch error so the original
       failure message survives. */
    tinydng_error cerr;
    tinydng_writer_finish(w, &cerr); /* releases writer state */
    io.close(&io);
    return st;
  }
  st = tinydng_writer_finish(w, err);
  io.close(&io);
  return st;
}
