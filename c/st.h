/* Indicizzazione e lettura on-demand di tensori da piu' file safetensors.
 * Equivale a Shards in engine.py, ma:
 *   - legge con pread (niente mmap) + posix_fadvise(DONTNEED) -> le pagine NON
 *     restano residenti nel processo. E' la correzione del bug di RSS: cosi' la
 *     RAM di picco resta densa+cache, non l'intero modello. (vedi memoria mmap-rss-bug)
 *   - converte sempre in float32 in uscita (BF16/F16/F32 supportati). */
#ifndef ST_H
#define ST_H
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include "json.h"
#include "compat.h"

/* json.h returns a malloc-backed tree: string values and object keys own
 * separate allocations. Free it after metadata has been copied out. */
static void st_json_free(jval *v) {
    if (!v) return;
    if (v->t == J_STR) {
        free(v->str);
    } else if (v->t == J_ARR || v->t == J_OBJ) {
        for (int i = 0; i < v->len; ++i) {
            st_json_free(v->kids[i]);
            if (v->t == J_OBJ) free(v->keys[i]);
        }
        free(v->kids);
        if (v->t == J_OBJ) free(v->keys);
    }
    free(v);
}

typedef struct {
    char   *name;
    int     fd;
    int64_t off;       /* offset assoluto del dato dentro al file */
    int64_t nbytes;
    int     dtype;     /* 0=BF16 1=F16 2=F32 3=U8/I8 */
    int     ndim;
    int64_t shape[3]; /* first dimensions; enough for model-specific leading-axis slices */
    int64_t numel;
} st_tensor;

typedef struct {
    st_tensor *t;
    int        n, cap;
    int        fds[512];
    int        dfds[512];  /* gemelli O_DIRECT (aperti pigramente): -2 = non ancora provato */
    char      *paths[512];
    int        nfd;
    int       *hidx;      /* hash map nome->indice (open addressing): con ~120k tensori
                           * (GLM: 256 expert x 78 layer x 3 x 2) la scansione lineare
                           * costava decine di secondi/token (misurato sul primo run reale) */
    int        hcap;
} shards;
#define ST_MAX_SHARDS 512

static uint64_t st_hash(const char *s){
    uint64_t h=1469598103934665603ULL;
    while(*s){ h^=(unsigned char)*s++; h*=1099511628211ULL; }
    return h;
}

static int st_dtype_code(const char *s) {
    if (!strcmp(s, "BF16")) return 0;
    if (!strcmp(s, "F16"))  return 1;
    if (!strcmp(s, "F32"))  return 2;
    if (!strcmp(s, "U8"))   return 3;   /* dati quantizzati (int4 packed / int8) */
    if (!strcmp(s, "I8"))   return 3;
    fprintf(stderr, "unsupported dtype: %s\n", s); exit(1);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    uint32_t u;
    if (exp == 0) {            /* subnormale o zero */
        if (man == 0) u = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3FF; u = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1F) {  /* inf/nan */
        u = sign | 0x7F800000 | (man << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f; memcpy(&f, &u, 4); return f;
}

static int st_open_fd(shards *S, const char *path) {
    for (int i = 0; i < S->nfd; i++) if (!strcmp(S->paths[i], path)) return S->fds[i];
    int fd = open(path, COMPAT_O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    S->paths[S->nfd] = strdup(path); S->fds[S->nfd] = fd;
#ifdef O_DIRECT
    S->dfds[S->nfd] = open(path, COMPAT_O_RDONLY | O_DIRECT);   /* eager: lookup poi thread-safe */
#elif defined(__APPLE__) || defined(_WIN32)
    S->dfds[S->nfd] = compat_open_direct(path);          /* macOS F_NOCACHE / Windows FILE_FLAG_NO_BUFFERING */
#else
    S->dfds[S->nfd] = -1;                                /* niente equivalente: solo buffered */
#endif
    S->nfd++;
    return fd;
}

static char *st_join_path(const char *dir, const char *name) {
    if (!name || !*name) return NULL;
    if (name[0] == '/') {
        return strdup(name);
    }
    size_t n = strlen(dir) + 1 + strlen(name) + 1;
    char *out = (char *)malloc(n);
    if (!out) { fprintf(stderr, "out of memory\n"); exit(1); }
    snprintf(out, n, "%s/%s", dir, name);
    return out;
}

static int st_collect_index_paths(const char *snap_dir, char files[ST_MAX_SHARDS][1024], int *nf) {
    char index_path[4096];
    snprintf(index_path, sizeof(index_path), "%s/model.safetensors.index.json", snap_dir);
    FILE *fp = fopen(index_path, "rb");
    if (!fp) return 0;
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    rewind(fp);
    char *buf = (char *)malloc((size_t)size + 1);
    if (!buf) { fclose(fp); fprintf(stderr, "out of memory\n"); exit(1); }
    if (fread(buf, 1, (size_t)size, fp) != (size_t)size) { fclose(fp); free(buf); fprintf(stderr, "cannot read index %s\n", index_path); exit(1); }
    fclose(fp);
    buf[size] = '\0';
    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    free(buf);
    if (!root || root->t != J_OBJ) {
        st_json_free(root);
        free(arena);
        return 0;
    }
    jval *weight_map = json_get(root, "weight_map");
    if (!weight_map || weight_map->t != J_OBJ || weight_map->len <= 0) {
        st_json_free(root);
        free(arena);
        return 0;
    }
    for (int i = 0; i < weight_map->len; i++) {
        if (!weight_map->kids[i] || weight_map->kids[i]->t != J_STR || !weight_map->kids[i]->str) {
            continue;
        }
        char *path = st_join_path(snap_dir, weight_map->kids[i]->str);
        if (!path) continue;
        int already_present = 0;
        for (int j = 0; j < *nf; j++) {
            if (!strcmp(files[j], path)) {
                already_present = 1;
                break;
            }
        }
        if (!already_present) {
            if (*nf >= ST_MAX_SHARDS) { free(path); fprintf(stderr, "too many shards (>%d): raise ST_MAX_SHARDS\n", ST_MAX_SHARDS); exit(1); }
            snprintf(files[*nf], 1024, "%s", path);
            (*nf)++;
        }
        free(path);
    }
    st_json_free(root);
    free(arena);
    return *nf > 0;
}

static void st_sort_paths(char files[ST_MAX_SHARDS][1024], int nf) {
    for (int a = 0; a < nf; a++) {
        for (int b = a + 1; b < nf; b++) {
            if (strcmp(files[a], files[b]) > 0) {
                char tmp[1024];
                memcpy(tmp, files[a], sizeof(tmp));
                memcpy(files[a], files[b], sizeof(files[a]));
                memcpy(files[b], tmp, sizeof(files[b]));
            }
        }
    }
}

/* fd gemello O_DIRECT dello stesso file (bypassa la page cache: il buffered read su
 * ext4-in-VHDX si strozza a ~0.8 GB/s, O_DIRECT arriva a 2.3+; misurato). -1 se non disponibile. */
static int st_direct_fd(shards *S, int fd) {
    for (int i = 0; i < S->nfd; i++) if (S->fds[i] == fd) return S->dfds[i];
    return -1;
}

/* indicizza tutti i model-*.safetensors in snap_dir */
static void st_init(shards *S, const char *snap_dir) {
    memset(S, 0, sizeof(*S));
    S->cap = 4096; S->t = calloc(S->cap, sizeof(st_tensor));
    /* raccoglie ordinatamente i nomi dei file shard */
    static char files[ST_MAX_SHARDS][1024]; int nf = 0;
    if (!st_collect_index_paths(snap_dir, files, &nf)) {
        DIR *d = opendir(snap_dir); struct dirent *e;
        if (!d) { perror(snap_dir); exit(1); }
        while ((e = readdir(d))) {
            const char *dot = strrchr(e->d_name, '.');
            if (dot && !strcmp(dot, ".safetensors")) {  /* model.safetensors o model-0000N-of-... */
                if (nf >= ST_MAX_SHARDS) { fprintf(stderr, "too many shards (>%d): raise ST_MAX_SHARDS\n", ST_MAX_SHARDS); exit(1); }
                size_t dir_len = strlen(snap_dir), name_len = strlen(e->d_name);
                if (dir_len + 1 + name_len >= sizeof(files[nf])) {
                    closedir(d);
                    fprintf(stderr, "safetensors path is too long\n");
                    exit(1);
                }
                memcpy(files[nf], snap_dir, dir_len);
                files[nf][dir_len] = '/';
                memcpy(files[nf] + dir_len + 1, e->d_name, name_len + 1);
                nf++;
            }
        }
        closedir(d);
    }
    st_sort_paths(files, nf);

    for (int fi = 0; fi < nf; fi++) {
        int fd = st_open_fd(S, files[fi]);
        uint64_t hlen;
        if (pread(fd, &hlen, 8, 0) != 8) { perror("pread hlen"); exit(1); }
        char *hdr = malloc(hlen + 1);
        if (pread(fd, hdr, hlen, 8) != (ssize_t)hlen) { perror("pread hdr"); exit(1); }
        hdr[hlen] = 0;
        int64_t data_start = 8 + (int64_t)hlen;
        char *arena = NULL;
        jval *root = json_parse(hdr, &arena);
        if (!root || root->t != J_OBJ) {
            st_json_free(root);
            free(arena);
            free(hdr);
            fprintf(stderr, "invalid safetensors JSON header in %s\n", files[fi]);
            exit(1);
        }
        for (int i = 0; i < root->len; i++) {
            const char *name = root->keys[i];
            if (!strcmp(name, "__metadata__")) continue;
            jval *m = root->kids[i];
            jval *dt = json_get(m, "dtype");
            jval *off = json_get(m, "data_offsets");
            jval *shp = json_get(m, "shape");
            int64_t a0 = (int64_t)off->kids[0]->num, b0 = (int64_t)off->kids[1]->num;
            int64_t numel = 1; for (int k = 0; k < shp->len; k++) numel *= (int64_t)shp->kids[k]->num;
            if (S->n == S->cap) { S->cap *= 2; S->t = realloc(S->t, S->cap*sizeof(st_tensor)); }
            st_tensor *t = &S->t[S->n++];
            t->name = strdup(name); t->fd = fd; t->off = data_start + a0;
            t->nbytes = b0 - a0; t->dtype = st_dtype_code(dt->str); t->ndim = shp->len;
            for (int k = 0; k < t->ndim && k < 3; k++) t->shape[k] = (int64_t)shp->kids[k]->num;
            t->numel = numel;
        }
        st_json_free(root);
        free(arena);
        free(hdr);
    }
    /* indice hash costruito a fine indicizzazione (gli indici restano validi dopo i realloc) */
    S->hcap = 1; while (S->hcap < S->n * 2) S->hcap <<= 1;
    S->hidx = malloc(S->hcap * sizeof(int));
    for (int i = 0; i < S->hcap; i++) S->hidx[i] = -1;
    for (int i = 0; i < S->n; i++) {
        uint64_t h = st_hash(S->t[i].name) & (S->hcap - 1);
        while (S->hidx[h] >= 0) h = (h + 1) & (S->hcap - 1);
        S->hidx[h] = i;
    }
}

/* Open and index one Safetensors file without scanning sibling shards. Unlike
 * st_init(), this helper is fail-closed and never exits the host process. */
static inline void st_destroy_file(shards *S) {
    if (!S) return;
    for (int i = 0; i < S->nfd; ++i) {
        if (S->fds[i] >= 0) close(S->fds[i]);
        if (S->dfds[i] >= 0) close(S->dfds[i]);
        free(S->paths[i]);
    }
    for (int i = 0; i < S->n; ++i) free(S->t[i].name);
    free(S->t);
    free(S->hidx);
    memset(S, 0, sizeof(*S));
}

static inline int st_file_read_exact(int fd, void *buf, size_t size,
                                     off_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < size) {
        ssize_t n = pread(fd, p + done, size - done,
                          offset + (off_t)done);
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static inline int st_init_file(shards *S, const char *path) {
    if (!S || !path || !*path) return -1;
    memset(S, 0, sizeof(*S));
    S->cap = 8;
    S->t = (st_tensor *)calloc((size_t)S->cap, sizeof(*S->t));
    if (!S->t) return -1;
    int fd = open(path, COMPAT_O_RDONLY);
    if (fd < 0) goto fail;
    S->fds[0] = fd;
    S->dfds[0] = -1;
    S->nfd = 1;
    S->paths[0] = strdup(path);
    if (!S->paths[0]) goto fail;

    struct stat file_stat;
    uint64_t header_bytes = 0;
    if (fstat(fd, &file_stat) != 0 || file_stat.st_size < 8 ||
        !st_file_read_exact(fd, &header_bytes, sizeof(header_bytes), 0) ||
        header_bytes > (uint64_t)file_stat.st_size - 8 ||
        header_bytes > (uint64_t)SIZE_MAX - 1 || header_bytes > INT64_MAX - 8)
        goto fail;
    char *header = (char *)malloc((size_t)header_bytes + 1);
    if (!header) goto fail;
    if (!st_file_read_exact(fd, header, (size_t)header_bytes, 8)) {
        free(header);
        goto fail;
    }
    header[header_bytes] = '\0';
    char *arena = NULL;
    jval *root = json_parse(header, &arena);
    int ok = root && root->t == J_OBJ;
    int64_t data_start = (int64_t)(8 + header_bytes);
    for (int i = 0; ok && i < root->len; ++i) {
        const char *name = root->keys[i];
        if (!strcmp(name, "__metadata__")) continue;
        jval *meta = root->kids[i];
        jval *dtype_value = json_get(meta, "dtype");
        jval *offsets = json_get(meta, "data_offsets");
        jval *shape = json_get(meta, "shape");
        if (!dtype_value || dtype_value->t != J_STR || !dtype_value->str ||
            !offsets || offsets->t != J_ARR || offsets->len != 2 ||
            !shape || shape->t != J_ARR || shape->len < 1 || shape->len > 3) {
            ok = 0;
            break;
        }
        int dtype;
        if (!strcmp(dtype_value->str, "BF16")) dtype = 0;
        else if (!strcmp(dtype_value->str, "F16")) dtype = 1;
        else if (!strcmp(dtype_value->str, "F32")) dtype = 2;
        else if (!strcmp(dtype_value->str, "U8") ||
                 !strcmp(dtype_value->str, "I8")) dtype = 3;
        else { ok = 0; break; }
        jval *begin_value = offsets->kids[0];
        jval *end_value = offsets->kids[1];
        if (!begin_value || begin_value->t != J_NUM ||
            !end_value || end_value->t != J_NUM ||
            begin_value->num < 0 || end_value->num < begin_value->num ||
            end_value->num > (double)INT64_MAX) { ok = 0; break; }
        int64_t begin = (int64_t)begin_value->num;
        int64_t end = (int64_t)end_value->num;
        if ((double)begin != begin_value->num ||
            (double)end != end_value->num ||
            begin > INT64_MAX - data_start || end > INT64_MAX - data_start ||
            data_start + end > file_stat.st_size) { ok = 0; break; }
        int64_t numel = 1;
        int64_t shape_values[3] = {0, 0, 0};
        for (int axis = 0; axis < shape->len; ++axis) {
            jval *dim_value = shape->kids[axis];
            if (!dim_value || dim_value->t != J_NUM || dim_value->num <= 0 ||
                dim_value->num > (double)INT64_MAX) { ok = 0; break; }
            int64_t dim = (int64_t)dim_value->num;
            if ((double)dim != dim_value->num || numel > INT64_MAX / dim) {
                ok = 0;
                break;
            }
            shape_values[axis] = dim;
            numel *= dim;
        }
        if (!ok) break;
        int64_t element_bytes = dtype == 2 ? 4 : (dtype == 3 ? 1 : 2);
        if (numel > INT64_MAX / element_bytes ||
            end - begin != numel * element_bytes) { ok = 0; break; }
        if (S->n == S->cap) {
            int new_cap = S->cap * 2;
            st_tensor *new_t = (st_tensor *)realloc(
                S->t, (size_t)new_cap * sizeof(*S->t));
            if (!new_t) { ok = 0; break; }
            memset(new_t + S->cap, 0,
                   (size_t)(new_cap - S->cap) * sizeof(*new_t));
            S->t = new_t;
            S->cap = new_cap;
        }
        st_tensor *tensor = &S->t[S->n];
        tensor->name = strdup(name);
        if (!tensor->name) { ok = 0; break; }
        tensor->fd = fd;
        tensor->off = data_start + begin;
        tensor->nbytes = end - begin;
        tensor->dtype = dtype;
        tensor->ndim = shape->len;
        memcpy(tensor->shape, shape_values, sizeof(shape_values));
        tensor->numel = numel;
        S->n++;
    }
    st_json_free(root);
    free(arena);
    free(header);
    if (!ok || S->n == 0) goto fail;

    S->hcap = 1;
    while (S->hcap < S->n * 2) S->hcap <<= 1;
    S->hidx = (int *)malloc((size_t)S->hcap * sizeof(*S->hidx));
    if (!S->hidx) goto fail;
    for (int i = 0; i < S->hcap; ++i) S->hidx[i] = -1;
    for (int i = 0; i < S->n; ++i) {
        uint64_t bucket = st_hash(S->t[i].name) & (uint64_t)(S->hcap - 1);
        while (S->hidx[bucket] >= 0)
            bucket = (bucket + 1) & (uint64_t)(S->hcap - 1);
        S->hidx[bucket] = i;
    }
    return 0;

fail:
    st_destroy_file(S);
    return -1;
}

static st_tensor *st_find(shards *S, const char *name) {
    if (S->hidx) {
        uint64_t h = st_hash(name) & (S->hcap - 1);
        while (S->hidx[h] >= 0) {
            st_tensor *t = &S->t[S->hidx[h]];
            if (!strcmp(t->name, name)) return t;
            h = (h + 1) & (S->hcap - 1);
        }
        return NULL;
    }
    for (int i = 0; i < S->n; i++) if (!strcmp(S->t[i].name, name)) return &S->t[i];
    return NULL;
}
static int st_has(shards *S, const char *name) { return st_find(S, name) != NULL; }

/* prefetch ASINCRONO: dice al kernel di iniziare a leggere le pagine del tensore in
 * background (readahead). Serve a sovrapporre l'I/O degli expert col calcolo: si
 * prefetcha tutto il set di expert di un layer, poi le pread sincrone trovano la cache
 * gia' calda. No-op se il tensore non esiste (es. il primo .qs prima della lettura). */
static void st_prefetch(shards *S, const char *name) {
    st_tensor *t = st_find(S, name);
    if (t) posix_fadvise(t->fd, t->off, t->nbytes, POSIX_FADV_WILLNEED);
}

/* legge un tensore in un buffer float32 fornito dal chiamante (numel float).
 * drop=1 -> consiglia al kernel di scartare le pagine (per gli expert in streaming). */
static int64_t st_read_f32(shards *S, const char *name, float *out, int drop) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    void *raw = malloc(t->nbytes);
    if (pread(t->fd, raw, t->nbytes, t->off) != t->nbytes) { perror("pread data"); exit(1); }
    if (t->dtype == 2) {
        memcpy(out, raw, t->nbytes);
    } else if (t->dtype == 0) {
        uint16_t *p = (uint16_t *)raw; for (int64_t i = 0; i < t->numel; i++) out[i] = bf16_to_f32(p[i]);
    } else {
        uint16_t *p = (uint16_t *)raw; for (int64_t i = 0; i < t->numel; i++) out[i] = f16_to_f32(p[i]);
    }
    free(raw);
    if (drop) posix_fadvise(t->fd, t->off, t->nbytes, POSIX_FADV_DONTNEED);
    return t->numel;
}

static int64_t st_numel(shards *S, const char *name) {
    st_tensor *t = st_find(S, name); return t ? t->numel : -1;
}
static int64_t st_nbytes(shards *S, const char *name) {
    st_tensor *t = st_find(S, name); return t ? t->nbytes : -1;
}

/* legge i byte GREZZI di un tensore (nessuna conversione di dtype): per i pesi gia'
 * quantizzati int4/int8 del nostro container (dtype U8). drop=1 -> fadvise DONTNEED. */
static void st_read_raw(shards *S, const char *name, void *out, int drop) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    if (pread(t->fd, out, t->nbytes, t->off) != t->nbytes) { perror("pread raw"); exit(1); }
    if (drop) posix_fadvise(t->fd, t->off, t->nbytes, POSIX_FADV_DONTNEED);
}

/* Reads one leading-axis slice from a raw U8/I8 tensor without loading its peers. */
static int st_read_axis0_slice_raw(shards *S, const char *name, int64_t index,
                                   int64_t expected_axis0, void *out, size_t cap,
                                   size_t *bytes_out, int drop) {
    st_tensor *t = st_find(S, name);
    if (!t || !out || !bytes_out || t->dtype != 3 || t->ndim < 1 ||
        expected_axis0 <= 0 || t->shape[0] != expected_axis0 ||
        index < 0 || index >= expected_axis0 || t->numel <= 0 ||
        t->numel % expected_axis0 != 0 || t->nbytes != t->numel) return -1;
    int64_t slice_bytes = t->numel / expected_axis0;
    if (slice_bytes <= 0 || (uint64_t)slice_bytes > SIZE_MAX || cap < (size_t)slice_bytes ||
        index > (INT64_MAX - t->off) / slice_bytes) return -1;
    int64_t off = t->off + index * slice_bytes;
    int64_t done = 0;
    while (done < slice_bytes) {
        ssize_t n = pread(t->fd, (char *)out + done, (size_t)(slice_bytes - done), off + done);
        if (n <= 0) return -1;
        done += n;
    }
    if (drop) posix_fadvise(t->fd, off, slice_bytes, POSIX_FADV_DONTNEED);
    *bytes_out = (size_t)slice_bytes;
    return 0;
}

/* legge una FETTA di un tensore: n_elems a partire dall'elemento elem_off.
 * Serve per gli expert fusi di GLM (un tensore = blocco [E, ...]): si legge il
 * solo expert richiesto via pread del sotto-range, niente lettura dell'intero blocco. */
static void st_read_slice_f32(shards *S, const char *name, int64_t elem_off, int64_t n_elems, float *out, int drop) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    int esz = (t->dtype == 2) ? 4 : 2;
    int64_t boff = t->off + elem_off * esz, nb = n_elems * esz;
    void *raw = malloc(nb);
    if (pread(t->fd, raw, nb, boff) != nb) { perror("pread slice"); exit(1); }
    if (t->dtype == 2) memcpy(out, raw, nb);
    else if (t->dtype == 0) { uint16_t *p = raw; for (int64_t i = 0; i < n_elems; i++) out[i] = bf16_to_f32(p[i]); }
    else { uint16_t *p = raw; for (int64_t i = 0; i < n_elems; i++) out[i] = f16_to_f32(p[i]); }
    free(raw);
    if (drop) posix_fadvise(t->fd, boff, nb, POSIX_FADV_DONTNEED);
}

#endif
