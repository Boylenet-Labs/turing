/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Phase-0 native 25GbE RoCEv2 libibverbs transport shim for Magnitude KV
 * snapshot transfers.
 *
 * Build modes:
 *   - Default: dlopen("libibverbs.so.1") using verified x86-64 Linux
 *     rdma-core IBVERBS_1.1 ABI structs so builds and CI tests succeed even
 *     without libibverbs-dev headers installed.
 *   - Opt-in (-DMAG_ROCE_USE_SYSTEM_VERBS): includes <infiniband/verbs.h>
 *     and links directly against -libverbs.
 */

#define _GNU_SOURCE

#include "roce_rdma_xfer.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define MAG_ROCE_PAGE_SIZE 4096U
#define MAG_ROCE_MIN_SLOT_BYTES 4096U
#define MAG_ROCE_MAX_SLOT_BYTES (64U * 1024U * 1024U)
#define MAG_ROCE_MIN_NUM_SLOTS 1U
#define MAG_ROCE_MAX_NUM_SLOTS 64U
#define MAG_ROCE_MAX_DEV 32U

#ifdef MAG_ROCE_USE_SYSTEM_VERBS
#include <infiniband/verbs.h>

typedef struct ibv_device mag_ibv_device;
typedef struct ibv_context mag_ibv_context;
typedef struct ibv_pd mag_ibv_pd;
typedef struct ibv_cq mag_ibv_cq;
typedef struct ibv_qp mag_ibv_qp;
typedef struct ibv_mr mag_ibv_mr;
typedef struct ibv_port_attr mag_ibv_port_attr;
typedef union ibv_gid mag_ibv_gid;
typedef struct ibv_qp_init_attr mag_ibv_qp_init_attr;
typedef struct ibv_qp_attr mag_ibv_qp_attr;
typedef struct ibv_sge mag_ibv_sge;
typedef struct ibv_send_wr mag_ibv_send_wr;
typedef struct ibv_recv_wr mag_ibv_recv_wr;
typedef struct ibv_wc mag_ibv_wc;

static int load_verbs_api(char *err_out, size_t err_cap) {
    (void)err_out;
    (void)err_cap;
    return 0;
}

#define v_get_device_list ibv_get_device_list
#define v_free_device_list ibv_free_device_list
#define v_get_device_name ibv_get_device_name
#define v_open_device ibv_open_device
#define v_close_device ibv_close_device
#define v_query_port ibv_query_port
#define v_query_gid ibv_query_gid
#define v_alloc_pd ibv_alloc_pd
#define v_dealloc_pd ibv_dealloc_pd
#define v_create_cq ibv_create_cq
#define v_destroy_cq ibv_destroy_cq
#define v_create_qp ibv_create_qp
#define v_destroy_qp ibv_destroy_qp
#define v_modify_qp ibv_modify_qp
#define v_reg_mr ibv_reg_mr
#define v_dereg_mr ibv_dereg_mr
#define v_poll_cq ibv_poll_cq
#define v_post_send ibv_post_send
#define v_post_recv ibv_post_recv

const char *mag_roce_backend_mode(void) {
    return "linked";
}

#else /* dlopen("libibverbs.so.1") ABI path */

#if !defined(__x86_64__) || !defined(__linux__)
#error "dlopen libibverbs ABI shim requires x86-64 Linux; compile with -DMAG_ROCE_USE_SYSTEM_VERBS elsewhere"
#endif

enum {
    IBV_PORT_ACTIVE = 4,
    IBV_LINK_LAYER_ETHERNET = 2,
    IBV_MTU_256 = 1,
    IBV_MTU_512 = 2,
    IBV_MTU_1024 = 3,
    IBV_MTU_2048 = 4,
    IBV_MTU_4096 = 5,
    IBV_QPT_RC = 2,
    IBV_QPS_INIT = 1,
    IBV_QPS_RTR = 2,
    IBV_QPS_RTS = 3,
    IBV_ACCESS_LOCAL_WRITE = 1,
    IBV_ACCESS_REMOTE_WRITE = 2,
    IBV_QP_STATE = 1 << 0,
    IBV_QP_CUR_STATE = 1 << 1,
    IBV_QP_EN_SQD_ASYNC_NOTIFY = 1 << 2,
    IBV_QP_ACCESS_FLAGS = 1 << 3,
    IBV_QP_PKEY_INDEX = 1 << 4,
    IBV_QP_PORT = 1 << 5,
    IBV_QP_QKEY = 1 << 6,
    IBV_QP_AV = 1 << 7,
    IBV_QP_PATH_MTU = 1 << 8,
    IBV_QP_TIMEOUT = 1 << 9,
    IBV_QP_RETRY_CNT = 1 << 10,
    IBV_QP_RNR_RETRY = 1 << 11,
    IBV_QP_RQ_PSN = 1 << 12,
    IBV_QP_MAX_QP_RD_ATOMIC = 1 << 13,
    IBV_QP_ALT_PATH = 1 << 14,
    IBV_QP_MIN_RNR_TIMER = 1 << 15,
    IBV_QP_SQ_PSN = 1 << 16,
    IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 17,
    IBV_QP_PATH_MIG_STATE = 1 << 18,
    IBV_QP_CAP = 1 << 19,
    IBV_QP_DEST_QPN = 1 << 20,
    IBV_WR_RDMA_WRITE_WITH_IMM = 1,
    IBV_WR_SEND_WITH_IMM = 3,
    IBV_SEND_SIGNALED = 1 << 1,
    IBV_WC_SUCCESS = 0,
    IBV_WC_RECV = 1 << 7,
    IBV_WC_RECV_RDMA_WITH_IMM = (1 << 7) | 1,
    IBV_WC_WITH_IMM = 1 << 1
};

typedef struct mag_ibv_device mag_ibv_device;
typedef struct mag_ibv_context mag_ibv_context;
typedef struct mag_ibv_pd mag_ibv_pd;
typedef struct mag_ibv_cq mag_ibv_cq;
typedef struct mag_ibv_qp mag_ibv_qp;
typedef struct mag_ibv_mr mag_ibv_mr;

typedef union {
    uint8_t raw[16];
} mag_ibv_gid;

typedef struct {
    int state;
    int max_mtu;
    int active_mtu;
    int gid_tbl_len;
    uint32_t port_cap_flags;
    uint32_t max_msg_sz;
    uint32_t bad_pkey_cntr;
    uint32_t qkey_viol_cntr;
    uint16_t pkey_tbl_len;
    uint16_t lid;
    uint16_t sm_lid;
    uint8_t lmc;
    uint8_t max_vl_num;
    uint8_t sm_sl;
    uint8_t subnet_timeout;
    uint8_t init_type_reply;
    uint8_t active_width;
    uint8_t active_speed;
    uint8_t phys_state;
    uint8_t link_layer;
    uint8_t flags;
    uint16_t port_cap_flags2;
    uint32_t active_speed_ex;
} mag_ibv_port_attr;

typedef struct {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
} mag_ibv_qp_cap;

typedef struct {
    mag_ibv_gid dgid;
    uint32_t flow_label;
    uint8_t sgid_index;
    uint8_t hop_limit;
    uint8_t traffic_class;
    uint8_t _pad0;
} mag_ibv_global_route;

typedef struct {
    mag_ibv_global_route grh;
    uint16_t dlid;
    uint8_t sl;
    uint8_t src_path_bits;
    uint8_t static_rate;
    uint8_t is_global;
    uint8_t port_num;
    uint8_t _pad0;
} mag_ibv_ah_attr;

typedef struct {
    void *qp_context;
    mag_ibv_cq *send_cq;
    mag_ibv_cq *recv_cq;
    void *srq;
    mag_ibv_qp_cap cap;
    int qp_type;
    int sq_sig_all;
} mag_ibv_qp_init_attr;

typedef struct {
    int qp_state;
    int cur_qp_state;
    int path_mtu;
    int path_mig_state;
    uint32_t qkey;
    uint32_t rq_psn;
    uint32_t sq_psn;
    uint32_t dest_qp_num;
    unsigned int qp_access_flags;
    mag_ibv_qp_cap cap;
    mag_ibv_ah_attr ah_attr;
    mag_ibv_ah_attr alt_ah_attr;
    uint16_t pkey_index;
    uint16_t alt_pkey_index;
    uint8_t en_sqd_async_notify;
    uint8_t sq_draining;
    uint8_t max_rd_atomic;
    uint8_t max_dest_rd_atomic;
    uint8_t min_rnr_timer;
    uint8_t port_num;
    uint8_t timeout;
    uint8_t retry_cnt;
    uint8_t rnr_retry;
    uint8_t alt_port_num;
    uint8_t alt_timeout;
    uint8_t _pad0;
    uint32_t rate_limit;
    uint32_t _pad1;
} mag_ibv_qp_attr;

typedef struct {
    uint64_t addr;
    uint32_t length;
    uint32_t lkey;
} mag_ibv_sge;

typedef struct mag_ibv_send_wr {
    uint64_t wr_id;
    struct mag_ibv_send_wr *next;
    mag_ibv_sge *sg_list;
    int num_sge;
    int opcode;
    unsigned int send_flags;
    uint32_t imm_data;
    union {
        struct {
            uint64_t remote_addr;
            uint32_t rkey;
        } rdma;
        uint8_t _raw[32];
    } wr;
    uint8_t _tail_pad[56];
} mag_ibv_send_wr;

typedef struct mag_ibv_recv_wr {
    uint64_t wr_id;
    struct mag_ibv_recv_wr *next;
    mag_ibv_sge *sg_list;
    int num_sge;
    int _pad0;
} mag_ibv_recv_wr;

typedef struct {
    uint64_t wr_id;
    int status;
    int opcode;
    uint32_t vendor_err;
    uint32_t byte_len;
    uint32_t imm_data;
    uint32_t qp_num;
    uint32_t src_qp;
    unsigned int wc_flags;
    uint16_t pkey_index;
    uint16_t slid;
    uint8_t sl;
    uint8_t dlid_path_bits;
    uint16_t _pad0;
} mag_ibv_wc;

struct mag_ibv_context_ops {
    void *_pad0[11];
    int (*poll_cq)(mag_ibv_cq *cq, int num_entries, mag_ibv_wc *wc);
    void *_pad1[13];
    int (*post_send)(mag_ibv_qp *qp, mag_ibv_send_wr *wr, mag_ibv_send_wr **bad_wr);
    int (*post_recv)(mag_ibv_qp *qp, mag_ibv_recv_wr *wr, mag_ibv_recv_wr **bad_wr);
    void *_pad2[5];
};

struct mag_ibv_context {
    mag_ibv_device *device;
    struct mag_ibv_context_ops ops;
};

struct mag_ibv_cq {
    mag_ibv_context *context;
};

struct mag_ibv_mr {
    mag_ibv_context *context;
    mag_ibv_pd *pd;
    void *addr;
    size_t length;
    uint32_t handle;
    uint32_t lkey;
    uint32_t rkey;
};

struct mag_ibv_qp {
    mag_ibv_context *context;
    void *qp_context;
    mag_ibv_pd *pd;
    mag_ibv_cq *send_cq;
    mag_ibv_cq *recv_cq;
    void *srq;
    uint32_t handle;
    uint32_t qp_num;
    int state;
};

/* Compile-time ABI checks verified against rdma-core libibverbs.so.1 (x86-64). */
_Static_assert(offsetof(mag_ibv_port_attr, link_layer) == 0x2e, "port_attr.link_layer offset");
_Static_assert(offsetof(mag_ibv_context, ops.poll_cq) == 0x60, "ctx.ops.poll_cq offset");
_Static_assert(offsetof(mag_ibv_context, ops.post_send) == 0xd0, "ctx.ops.post_send offset");
_Static_assert(offsetof(mag_ibv_context, ops.post_recv) == 0xd8, "ctx.ops.post_recv offset");
_Static_assert(offsetof(mag_ibv_mr, length) == 0x18, "mr.length offset");
_Static_assert(offsetof(mag_ibv_mr, lkey) == 0x24, "mr.lkey offset");
_Static_assert(offsetof(mag_ibv_mr, rkey) == 0x28, "mr.rkey offset");
_Static_assert(offsetof(mag_ibv_qp, qp_num) == 0x34, "qp.qp_num offset");
_Static_assert(offsetof(mag_ibv_qp, state) == 0x38, "qp.state offset");
_Static_assert(offsetof(mag_ibv_qp_attr, ah_attr) == 0x38, "qp_attr.ah_attr offset");
_Static_assert(offsetof(mag_ibv_qp_attr, pkey_index) == 0x78, "qp_attr.pkey_index offset");
_Static_assert(offsetof(mag_ibv_qp_attr, port_num) == 0x81, "qp_attr.port_num offset");
_Static_assert(offsetof(mag_ibv_qp_attr, timeout) == 0x82, "qp_attr.timeout offset");
_Static_assert(offsetof(mag_ibv_qp_attr, retry_cnt) == 0x83, "qp_attr.retry_cnt offset");
_Static_assert(offsetof(mag_ibv_send_wr, wr.rdma.remote_addr) == 0x28, "send_wr.rdma.remote_addr offset");
_Static_assert(offsetof(mag_ibv_send_wr, wr.rdma.rkey) == 0x30, "send_wr.rdma.rkey offset");
_Static_assert(offsetof(mag_ibv_wc, wc_flags) == 0x24, "wc.wc_flags offset");
_Static_assert(sizeof(mag_ibv_wc) == 0x30, "ibv_wc size");
_Static_assert(sizeof(mag_ibv_send_wr) == 0x80, "ibv_send_wr size");

typedef struct {
    mag_ibv_device **(*get_device_list)(int *num_devices);
    void (*free_device_list)(mag_ibv_device **list);
    const char *(*get_device_name)(mag_ibv_device *device);
    mag_ibv_context *(*open_device)(mag_ibv_device *device);
    int (*close_device)(mag_ibv_context *context);
    int (*query_port)(mag_ibv_context *context, uint8_t port_num, mag_ibv_port_attr *port_attr);
    int (*query_gid)(mag_ibv_context *context, uint8_t port_num, int index, mag_ibv_gid *gid);
    mag_ibv_pd *(*alloc_pd)(mag_ibv_context *context);
    int (*dealloc_pd)(mag_ibv_pd *pd);
    mag_ibv_cq *(*create_cq)(mag_ibv_context *context, int cqe, void *cq_context, void *channel, int comp_vector);
    int (*destroy_cq)(mag_ibv_cq *cq);
    mag_ibv_qp *(*create_qp)(mag_ibv_pd *pd, mag_ibv_qp_init_attr *qp_init_attr);
    int (*destroy_qp)(mag_ibv_qp *qp);
    int (*modify_qp)(mag_ibv_qp *qp, mag_ibv_qp_attr *attr, int attr_mask);
    mag_ibv_mr *(*reg_mr)(mag_ibv_pd *pd, void *addr, size_t length, int access);
    int (*dereg_mr)(mag_ibv_mr *mr);
} mag_verbs_api;

static pthread_mutex_t g_verbs_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_verbs_loaded = 0;
static void *g_verbs_handle = NULL;
static mag_verbs_api g_verbs;

static void *resolve_sym(void *handle, const char *name, const char *version) {
    void *sym = NULL;
    if (version != NULL) {
        sym = dlvsym(handle, name, version);
    }
    if (sym == NULL) {
        sym = dlsym(handle, name);
    }
    return sym;
}

#define LOAD_SYM(field, name, ver)                                                 \
    do {                                                                           \
        void *sym_ptr = resolve_sym(h, (name), (ver));                             \
        if (sym_ptr == NULL) {                                                     \
            snprintf(err_out, err_cap, "libibverbs missing symbol %s", (name));    \
            dlclose(h);                                                            \
            pthread_mutex_unlock(&g_verbs_mu);                                     \
            return -1;                                                             \
        }                                                                          \
        memcpy(&api.field, &sym_ptr, sizeof(api.field));                           \
    } while (0)

static int load_verbs_api(char *err_out, size_t err_cap) {
    pthread_mutex_lock(&g_verbs_mu);
    if (g_verbs_loaded) {
        pthread_mutex_unlock(&g_verbs_mu);
        return 0;
    }
    void *h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) {
        const char *derr = dlerror();
        snprintf(err_out, err_cap, "dlopen(libibverbs.so.1) failed: %s", derr ? derr : "unknown");
        pthread_mutex_unlock(&g_verbs_mu);
        return -1;
    }
    mag_verbs_api api;
    memset(&api, 0, sizeof(api));
    LOAD_SYM(get_device_list, "ibv_get_device_list", "IBVERBS_1.1");
    LOAD_SYM(free_device_list, "ibv_free_device_list", "IBVERBS_1.1");
    LOAD_SYM(get_device_name, "ibv_get_device_name", "IBVERBS_1.1");
    LOAD_SYM(open_device, "ibv_open_device", "IBVERBS_1.1");
    LOAD_SYM(close_device, "ibv_close_device", "IBVERBS_1.1");
    LOAD_SYM(query_port, "ibv_query_port", "IBVERBS_1.1");
    LOAD_SYM(query_gid, "ibv_query_gid", "IBVERBS_1.1");
    LOAD_SYM(alloc_pd, "ibv_alloc_pd", "IBVERBS_1.1");
    LOAD_SYM(dealloc_pd, "ibv_dealloc_pd", "IBVERBS_1.1");
    LOAD_SYM(create_cq, "ibv_create_cq", "IBVERBS_1.1");
    LOAD_SYM(destroy_cq, "ibv_destroy_cq", "IBVERBS_1.1");
    LOAD_SYM(create_qp, "ibv_create_qp", "IBVERBS_1.1");
    LOAD_SYM(destroy_qp, "ibv_destroy_qp", "IBVERBS_1.1");
    LOAD_SYM(modify_qp, "ibv_modify_qp", "IBVERBS_1.1");
    LOAD_SYM(reg_mr, "ibv_reg_mr", "IBVERBS_1.1");
    LOAD_SYM(dereg_mr, "ibv_dereg_mr", "IBVERBS_1.1");
    g_verbs_handle = h;
    g_verbs = api;
    g_verbs_loaded = 1;
    pthread_mutex_unlock(&g_verbs_mu);
    return 0;
}

#define v_get_device_list g_verbs.get_device_list
#define v_free_device_list g_verbs.free_device_list
#define v_get_device_name g_verbs.get_device_name
#define v_open_device g_verbs.open_device
#define v_close_device g_verbs.close_device
#define v_query_port g_verbs.query_port
#define v_query_gid g_verbs.query_gid
#define v_alloc_pd g_verbs.alloc_pd
#define v_dealloc_pd g_verbs.dealloc_pd
#define v_create_cq g_verbs.create_cq
#define v_destroy_cq g_verbs.destroy_cq
#define v_create_qp g_verbs.create_qp
#define v_destroy_qp g_verbs.destroy_qp
#define v_modify_qp g_verbs.modify_qp
#define v_reg_mr g_verbs.reg_mr
#define v_dereg_mr g_verbs.dereg_mr

static inline int v_poll_cq(mag_ibv_cq *cq, int num_entries, mag_ibv_wc *wc) {
    return cq->context->ops.poll_cq(cq, num_entries, wc);
}

static inline int v_post_send(mag_ibv_qp *qp, mag_ibv_send_wr *wr, mag_ibv_send_wr **bad_wr) {
    return qp->context->ops.post_send(qp, wr, bad_wr);
}

static inline int v_post_recv(mag_ibv_qp *qp, mag_ibv_recv_wr *wr, mag_ibv_recv_wr **bad_wr) {
    return qp->context->ops.post_recv(qp, wr, bad_wr);
}

const char *mag_roce_backend_mode(void) {
    return "dlopen";
}

#endif /* MAG_ROCE_USE_SYSTEM_VERBS */

struct mag_roce_ctx {
    mag_ibv_context *ctx;
    mag_ibv_pd *pd;
    mag_ibv_mr *mr;
    mag_ibv_cq *send_cq;
    mag_ibv_cq *recv_cq;
    mag_ibv_qp *qp;
    uint8_t *buf;
    uint64_t mr_len;
    uint32_t slot_bytes;
    uint32_t num_slots;
    uint32_t psn;
    uint32_t gid_index;
    uint32_t active_mtu;
    uint32_t negotiated_mtu;
    uint16_t lid;
    int is_receiver;
    int mr_reused;
    mag_ibv_gid local_gid;
    char dev_name[MAG_ROCE_MAX_DEV];
};

static double elapsed_ms(const struct timespec *t0, const struct timespec *t1) {
    double s = (double)(t1->tv_sec - t0->tv_sec);
    double ns = (double)(t1->tv_nsec - t0->tv_nsec);
    double ms = s * 1000.0 + ns / 1e6;
    return ms < 0.0 ? 0.0 : ms;
}

static double compute_gbps(uint64_t bytes, double ms) {
    if (ms <= 0.0) {
        return 0.0;
    }
    return ((double)bytes * 8.0) / (ms * 1e6);
}

static int valid_token(const char *s, size_t max_len) {
    if (s == NULL || s[0] == '\0' || s[0] == '.') {
        return 0;
    }
    size_t len = strlen(s);
    if (len == 0 || len >= max_len) {
        return 0;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) {
            return 0;
        }
        if (c == '.' && i + 1 < len && s[i + 1] == '.') {
            return 0;
        }
    }
    return 1;
}

static int gid_is_zero(const uint8_t raw[16]) {
    uint8_t acc = 0;
    for (size_t i = 0; i < 16; i++) {
        acc |= raw[i];
    }
    return acc == 0;
}

static int gid_is_ipv4_mapped(const uint8_t raw[16]) {
    for (size_t i = 0; i < 10; i++) {
        if (raw[i] != 0) {
            return 0;
        }
    }
    return raw[10] == 0xff && raw[11] == 0xff;
}

static int gid_matches_ipv4(const uint8_t raw[16], const char *ip_str) {
    struct in_addr addr;
    if (ip_str == NULL || ip_str[0] == '\0') {
        return 0;
    }
    if (inet_pton(AF_INET, ip_str, &addr) != 1) {
        return 0;
    }
    if (!gid_is_ipv4_mapped(raw)) {
        return 0;
    }
    return memcmp(raw + 12, &addr.s_addr, 4) == 0;
}

static int read_sysfs_line(const char *path, char *out, size_t out_cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    ssize_t n = read(fd, out, out_cap - 1);
    close(fd);
    if (n <= 0) {
        return 0;
    }
    out[n] = '\0';
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r' || out[n - 1] == ' ' || out[n - 1] == '\t')) {
        out[--n] = '\0';
    }
    return n > 0;
}

static uint32_t mtu_enum_to_bytes(int mtu) {
    switch (mtu) {
        case IBV_MTU_256: return 256U;
        case IBV_MTU_512: return 512U;
        case IBV_MTU_1024: return 1024U;
        case IBV_MTU_2048: return 2048U;
        case IBV_MTU_4096: return 4096U;
        default: return 0U;
    }
}

static int bytes_to_mtu_enum(uint32_t bytes) {
    switch (bytes) {
        case 256U: return IBV_MTU_256;
        case 512U: return IBV_MTU_512;
        case 1024U: return IBV_MTU_1024;
        case 2048U: return IBV_MTU_2048;
        case 4096U: return IBV_MTU_4096;
        default: return 0;
    }
}

static int check_mr_geometry(uint32_t slot_bytes, uint32_t num_slots, uint64_t *mr_len_out) {
    if (slot_bytes < MAG_ROCE_MIN_SLOT_BYTES || slot_bytes > MAG_ROCE_MAX_SLOT_BYTES) {
        return 0;
    }
    if ((slot_bytes % MAG_ROCE_PAGE_SIZE) != 0U) {
        return 0;
    }
    if (num_slots < MAG_ROCE_MIN_NUM_SLOTS || num_slots > MAG_ROCE_MAX_NUM_SLOTS) {
        return 0;
    }
    uint64_t total = (uint64_t)slot_bytes * (uint64_t)num_slots;
    if (total == 0ULL) {
        return 0;
    }
    *mr_len_out = total;
    return 1;
}

static int validate_write_bounds(
    uint64_t raddr,
    uint64_t mr_len,
    uint32_t slot_bytes,
    uint64_t slot_off,
    uint64_t chunk_len
) {
    if (raddr == 0ULL || (raddr % MAG_ROCE_PAGE_SIZE) != 0ULL) {
        return 0;
    }
    if (UINT64_MAX - raddr < mr_len) {
        return 0;
    }
    if (chunk_len > (uint64_t)slot_bytes) {
        return 0;
    }
    if (slot_off > mr_len || mr_len - slot_off < chunk_len) {
        return 0;
    }
    return 1;
}

static int pick_rocev2_gid(
    mag_ibv_context *ctx,
    const char *dev_name,
    const mag_ibv_port_attr *pattr,
    int requested_gid_idx,
    const char *preferred_ip,
    uint32_t *idx_out,
    mag_ibv_gid *gid_out,
    char *err_out,
    size_t err_cap
) {
    if (pattr->state != IBV_PORT_ACTIVE) {
        snprintf(err_out, err_cap, "device %s port 1 is not ACTIVE (state=%d)", dev_name, pattr->state);
        return -1;
    }
    if (pattr->link_layer != IBV_LINK_LAYER_ETHERNET) {
        snprintf(err_out, err_cap, "device %s port 1 is not Ethernet/RoCEv2", dev_name);
        return -1;
    }

    if (requested_gid_idx >= 0) {
        if (requested_gid_idx >= pattr->gid_tbl_len || requested_gid_idx > 255) {
            snprintf(err_out, err_cap, "gid_index %d out of range for %s (tbl_len=%d)",
                     requested_gid_idx, dev_name, pattr->gid_tbl_len);
            return -1;
        }
        mag_ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (v_query_gid(ctx, 1, requested_gid_idx, &g) != 0 || gid_is_zero(g.raw)) {
            snprintf(err_out, err_cap, "gid_index %d on %s is zero or unreadable", requested_gid_idx, dev_name);
            return -1;
        }
        char tpath[PATH_MAX];
        char tbuf[64];
        snprintf(tpath, sizeof(tpath), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d",
                 dev_name, requested_gid_idx);
        if (!read_sysfs_line(tpath, tbuf, sizeof(tbuf)) || strcmp(tbuf, "RoCE v2") != 0) {
            snprintf(err_out, err_cap, "gid_index %d on %s is not exact 'RoCE v2'",
                     requested_gid_idx, dev_name);
            return -1;
        }
        *idx_out = (uint32_t)requested_gid_idx;
        *gid_out = g;
        return 0;
    }

    int ip_match = -1;
    int ip_matches = 0;
    int v4_match = -1;
    int v4_matches = 0;
    mag_ibv_gid ip_gid;
    mag_ibv_gid v4_gid;
    memset(&ip_gid, 0, sizeof(ip_gid));
    memset(&v4_gid, 0, sizeof(v4_gid));

    int limit = pattr->gid_tbl_len < 256 ? pattr->gid_tbl_len : 256;
    for (int i = 0; i < limit; i++) {
        char tpath[PATH_MAX];
        char tbuf[64];
        snprintf(tpath, sizeof(tpath), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dev_name, i);
        if (!read_sysfs_line(tpath, tbuf, sizeof(tbuf)) || strcmp(tbuf, "RoCE v2") != 0) {
            continue;
        }
        mag_ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (v_query_gid(ctx, 1, i, &g) != 0 || gid_is_zero(g.raw)) {
            continue;
        }
        if (preferred_ip != NULL && preferred_ip[0] != '\0' && gid_matches_ipv4(g.raw, preferred_ip)) {
            ip_match = i;
            ip_gid = g;
            ip_matches++;
        } else if (gid_is_ipv4_mapped(g.raw)) {
            v4_match = i;
            v4_gid = g;
            v4_matches++;
        }
    }
    if (ip_matches == 1) {
        *idx_out = (uint32_t)ip_match;
        *gid_out = ip_gid;
        return 0;
    }
    if (preferred_ip != NULL && preferred_ip[0] != '\0' && ip_matches == 0) {
        snprintf(err_out, err_cap, "no RoCE v2 GID on %s matches IP %s", dev_name, preferred_ip);
        return -1;
    }
    if (v4_matches == 1) {
        *idx_out = (uint32_t)v4_match;
        *gid_out = v4_gid;
        return 0;
    }
    snprintf(err_out, err_cap, "ambiguous or missing IPv4 RoCE v2 GID on %s (ip_matches=%d v4_matches=%d)",
             dev_name, ip_matches, v4_matches);
    return -1;
}

static int open_and_resolve(
    const char *req_dev,
    int req_gid_idx,
    const char *preferred_ip,
    mag_ibv_context **ctx_out,
    char dev_out[MAG_ROCE_MAX_DEV],
    uint32_t *gid_idx_out,
    mag_ibv_gid *gid_out,
    uint16_t *lid_out,
    uint32_t *mtu_out,
    char *err_out,
    size_t err_cap
) {
    if (load_verbs_api(err_out, err_cap) != 0) {
        return -1;
    }
    int auto_dev = (req_dev == NULL || req_dev[0] == '\0' || strcmp(req_dev, "auto") == 0);
    if (!auto_dev && !valid_token(req_dev, MAG_ROCE_MAX_DEV)) {
        snprintf(err_out, err_cap, "invalid ib_dev name");
        return -1;
    }
    int num_devs = 0;
    mag_ibv_device **list = v_get_device_list(&num_devs);
    if (list == NULL || num_devs <= 0) {
        if (list != NULL) {
            v_free_device_list(list);
        }
        snprintf(err_out, err_cap, "ibv_get_device_list found 0 RDMA devices");
        return -1;
    }

    int matches = 0;
    mag_ibv_context *chosen_ctx = NULL;
    char chosen_name[MAG_ROCE_MAX_DEV] = "";
    uint32_t chosen_gidx = 0;
    mag_ibv_gid chosen_gid;
    memset(&chosen_gid, 0, sizeof(chosen_gid));
    uint16_t chosen_lid = 0;
    uint32_t chosen_mtu = 0;
    char last_err[256] = "no matching active RoCEv2 device";

    for (int i = 0; i < num_devs; i++) {
        const char *dname = v_get_device_name(list[i]);
        if (dname == NULL || !valid_token(dname, MAG_ROCE_MAX_DEV)) {
            continue;
        }
        if (!auto_dev && strcmp(dname, req_dev) != 0) {
            continue;
        }
        mag_ibv_context *ctx = v_open_device(list[i]);
        if (ctx == NULL) {
            snprintf(last_err, sizeof(last_err), "ibv_open_device(%s) failed: %s", dname, strerror(errno));
            continue;
        }
        mag_ibv_port_attr pattr;
        memset(&pattr, 0, sizeof(pattr));
        if (v_query_port(ctx, 1, &pattr) != 0) {
            snprintf(last_err, sizeof(last_err), "ibv_query_port(%s, 1) failed: %s", dname, strerror(errno));
            v_close_device(ctx);
            continue;
        }
        uint32_t gidx = 0;
        mag_ibv_gid g;
        char perr[256];
        if (pick_rocev2_gid(ctx, dname, &pattr, req_gid_idx, preferred_ip, &gidx, &g, perr, sizeof(perr)) != 0) {
            snprintf(last_err, sizeof(last_err), "%s", perr);
            v_close_device(ctx);
            continue;
        }
        uint32_t mtu = mtu_enum_to_bytes(pattr.active_mtu);
        if (mtu == 0U) {
            snprintf(last_err, sizeof(last_err), "unsupported active_mtu on %s", dname);
            v_close_device(ctx);
            continue;
        }
        if (chosen_ctx != NULL) {
            v_close_device(chosen_ctx);
        }
        chosen_ctx = ctx;
        snprintf(chosen_name, sizeof(chosen_name), "%s", dname);
        chosen_gidx = gidx;
        chosen_gid = g;
        chosen_lid = pattr.lid;
        chosen_mtu = mtu;
        matches++;
        if (!auto_dev) {
            break;
        }
    }
    v_free_device_list(list);

    if (matches != 1 || chosen_ctx == NULL) {
        if (chosen_ctx != NULL) {
            v_close_device(chosen_ctx);
        }
        if (matches > 1) {
            snprintf(err_out, err_cap, "ambiguous RoCEv2 devices (%d matched); specify --ib-dev", matches);
        } else {
            snprintf(err_out, err_cap, "%s", last_err);
        }
        return -1;
    }

    *ctx_out = chosen_ctx;
    snprintf(dev_out, MAG_ROCE_MAX_DEV, "%s", chosen_name);
    *gid_idx_out = chosen_gidx;
    *gid_out = chosen_gid;
    *lid_out = chosen_lid;
    *mtu_out = chosen_mtu;
    return 0;
}

static int create_cqs_and_qp(mag_roce_ctx *r, char *err_out, size_t err_cap) {
    uint32_t max_wr = r->num_slots + 8U;
    int cqe = (int)(max_wr * 2U);
    r->send_cq = v_create_cq(r->ctx, cqe, NULL, NULL, 0);
    r->recv_cq = v_create_cq(r->ctx, cqe, NULL, NULL, 0);
    if (r->send_cq == NULL || r->recv_cq == NULL) {
        snprintf(err_out, err_cap, "ibv_create_cq failed: %s", strerror(errno));
        return -1;
    }

    mag_ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.qp_type = IBV_QPT_RC;
    qia.send_cq = r->send_cq;
    qia.recv_cq = r->recv_cq;
    qia.cap.max_send_wr = max_wr;
    qia.cap.max_recv_wr = max_wr;
    qia.cap.max_send_sge = 1U;
    qia.cap.max_recv_sge = 1U;
    r->qp = v_create_qp(r->pd, &qia);
    if (r->qp == NULL) {
        snprintf(err_out, err_cap, "ibv_create_qp failed: %s", strerror(errno));
        return -1;
    }

    mag_ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = r->is_receiver ? IBV_ACCESS_REMOTE_WRITE : 0;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (v_modify_qp(r->qp, &attr, mask) != 0) {
        snprintf(err_out, err_cap, "ibv_modify_qp(INIT) failed: %s", strerror(errno));
        return -1;
    }

    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    r->psn = (uint32_t)(((uint64_t)ts.tv_nsec ^ ((uint64_t)getpid() << 12)) & 0x00FFFFFFU);
    return 0;
}

static void destroy_qp_and_cqs(mag_roce_ctx *r) {
    if (r->qp != NULL) {
        v_destroy_qp(r->qp);
        r->qp = NULL;
    }
    if (r->send_cq != NULL) {
        v_destroy_cq(r->send_cq);
        r->send_cq = NULL;
    }
    if (r->recv_cq != NULL) {
        v_destroy_cq(r->recv_cq);
        r->recv_cq = NULL;
    }
}

int mag_roce_probe(
    const char *req_dev,
    int req_gid_idx,
    const char *preferred_ip,
    char *dev_out,
    size_t dev_cap,
    uint32_t *gid_idx_out,
    uint32_t *mtu_out,
    char *err_out,
    size_t err_cap
) {
    mag_ibv_context *ctx = NULL;
    char dev[MAG_ROCE_MAX_DEV] = "";
    uint32_t gidx = 0;
    mag_ibv_gid gid;
    uint16_t lid = 0;
    uint32_t mtu = 0;
    if (open_and_resolve(req_dev, req_gid_idx, preferred_ip, &ctx, dev, &gidx, &gid, &lid, &mtu, err_out, err_cap) != 0) {
        return -1;
    }
    v_close_device(ctx);
    if (dev_out != NULL && dev_cap > 0) {
        snprintf(dev_out, dev_cap, "%s", dev);
    }
    if (gid_idx_out != NULL) {
        *gid_idx_out = gidx;
    }
    if (mtu_out != NULL) {
        *mtu_out = mtu;
    }
    return 0;
}

mag_roce_ctx *mag_roce_open(
    const char *req_dev,
    int req_gid_idx,
    const char *preferred_ip,
    uint32_t slot_bytes,
    uint32_t num_slots,
    int is_receiver,
    char *err_out,
    size_t err_cap
) {
    uint64_t mr_len = 0;
    if (!check_mr_geometry(slot_bytes, num_slots, &mr_len)) {
        snprintf(err_out, err_cap, "invalid MR geometry slot_bytes=%u num_slots=%u", slot_bytes, num_slots);
        return NULL;
    }
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && mr_len > rl.rlim_cur) {
        snprintf(err_out, err_cap,
                 "MR %" PRIu64 " B exceeds RLIMIT_MEMLOCK %" PRIu64 " B (raise ulimit -l or reduce --slot-bytes/--num-slots)",
                 mr_len, (uint64_t)rl.rlim_cur);
        return NULL;
    }

    mag_roce_ctx *r = (mag_roce_ctx *)calloc(1, sizeof(*r));
    if (r == NULL) {
        snprintf(err_out, err_cap, "calloc(mag_roce_ctx) failed");
        return NULL;
    }
    r->slot_bytes = slot_bytes;
    r->num_slots = num_slots;
    r->mr_len = mr_len;
    r->is_receiver = is_receiver ? 1 : 0;

    if (open_and_resolve(req_dev, req_gid_idx, preferred_ip, &r->ctx, r->dev_name,
                         &r->gid_index, &r->local_gid, &r->lid, &r->active_mtu,
                         err_out, err_cap) != 0) {
        free(r);
        return NULL;
    }
    r->pd = v_alloc_pd(r->ctx);
    if (r->pd == NULL) {
        snprintf(err_out, err_cap, "ibv_alloc_pd failed: %s", strerror(errno));
        mag_roce_close(r);
        return NULL;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, MAG_ROCE_PAGE_SIZE, (size_t)mr_len) != 0 || ptr == NULL) {
        snprintf(err_out, err_cap, "posix_memalign(%" PRIu64 ") failed", mr_len);
        mag_roce_close(r);
        return NULL;
    }
    r->buf = (uint8_t *)ptr;
    memset(r->buf, 0, (size_t)mr_len);

    int access = IBV_ACCESS_LOCAL_WRITE | (r->is_receiver ? IBV_ACCESS_REMOTE_WRITE : 0);
    r->mr = v_reg_mr(r->pd, r->buf, (size_t)mr_len, access);
    if (r->mr == NULL) {
        if (errno == ENOMEM) {
            snprintf(err_out, err_cap, "ibv_reg_mr(%" PRIu64 " B) failed: ENOMEM (check RLIMIT_MEMLOCK)", mr_len);
        } else {
            snprintf(err_out, err_cap, "ibv_reg_mr failed: %s", strerror(errno));
        }
        mag_roce_close(r);
        return NULL;
    }
    if (create_cqs_and_qp(r, err_out, err_cap) != 0) {
        mag_roce_close(r);
        return NULL;
    }
    return r;
}

int mag_roce_reset_qp(mag_roce_ctx *r, char *err_out, size_t err_cap) {
    if (r == NULL || r->ctx == NULL || r->pd == NULL || r->mr == NULL) {
        snprintf(err_out, err_cap, "cannot reset QP on closed context");
        return -1;
    }
    destroy_qp_and_cqs(r);
    r->mr_reused = 1;
    r->negotiated_mtu = 0;
    return create_cqs_and_qp(r, err_out, err_cap);
}

int mag_roce_get_local_info(const mag_roce_ctx *r, mag_roce_endpoint_info *out) {
    if (r == NULL || r->qp == NULL || r->mr == NULL || out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->qpn = r->qp->qp_num;
    out->psn = r->psn;
    out->lid = r->lid;
    out->gid_index = r->gid_index;
    out->mtu = r->active_mtu;
    if (r->is_receiver) {
        out->rkey = r->mr->rkey;
        out->raddr = (uint64_t)(uintptr_t)r->buf;
        out->mr_len = r->mr_len;
    }
    memcpy(out->gid, r->local_gid.raw, 16);
    snprintf(out->dev_name, sizeof(out->dev_name), "%s", r->dev_name);
    return 0;
}

int mag_roce_connect_qp(
    mag_roce_ctx *r,
    const mag_roce_endpoint_info *peer,
    uint32_t *neg_mtu_out,
    char *err_out,
    size_t err_cap
) {
    if (r == NULL || r->qp == NULL || peer == NULL) {
        snprintf(err_out, err_cap, "invalid arguments to mag_roce_connect_qp");
        return -1;
    }
    if (gid_is_zero(peer->gid)) {
        snprintf(err_out, err_cap, "peer GID is all zeroes");
        return -1;
    }
    uint32_t neg_mtu = r->active_mtu < peer->mtu ? r->active_mtu : peer->mtu;
    int mtu_enum = bytes_to_mtu_enum(neg_mtu);
    if (mtu_enum == 0) {
        snprintf(err_out, err_cap, "invalid negotiated MTU %u", neg_mtu);
        return -1;
    }

    mag_ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = mtu_enum;
    attr.dest_qp_num = peer->qpn;
    attr.rq_psn = peer->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.dlid = peer->lid;
    memcpy(attr.ah_attr.grh.dgid.raw, peer->gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)r->gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.traffic_class = 0;
    attr.ah_attr.grh.flow_label = 0;
    int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                   IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (v_modify_qp(r->qp, &attr, rtr_mask) != 0) {
        snprintf(err_out, err_cap, "ibv_modify_qp(RTR) failed: %s", strerror(errno));
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = r->psn;
    attr.max_rd_atomic = 1;
    int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                   IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (v_modify_qp(r->qp, &attr, rts_mask) != 0) {
        snprintf(err_out, err_cap, "ibv_modify_qp(RTS) failed: %s", strerror(errno));
        return -1;
    }
    r->negotiated_mtu = neg_mtu;
    if (neg_mtu_out != NULL) {
        *neg_mtu_out = neg_mtu;
    }
    return 0;
}

static int post_empty_recv(mag_roce_ctx *r, uint64_t wr_id, char *err_out, size_t err_cap) {
    mag_ibv_recv_wr wr;
    mag_ibv_recv_wr *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = NULL;
    wr.num_sge = 0;
    if (v_post_recv(r->qp, &wr, &bad) != 0) {
        snprintf(err_out, err_cap, "ibv_post_recv failed: %s", strerror(errno));
        return -1;
    }
    return 0;
}

int mag_roce_post_initial_recvs(mag_roce_ctx *r, uint64_t total_bytes, char *err_out, size_t err_cap) {
    if (r == NULL || r->qp == NULL) {
        snprintf(err_out, err_cap, "invalid context in mag_roce_post_initial_recvs");
        return -1;
    }
    uint64_t n_chunks = (total_bytes == 0ULL) ? 1ULL : (1ULL + (total_bytes - 1ULL) / (uint64_t)r->slot_bytes);
    uint64_t prepost = n_chunks < (uint64_t)r->num_slots ? n_chunks : (uint64_t)r->num_slots;
    for (uint64_t i = 0; i < prepost; i++) {
        if (post_empty_recv(r, i, err_out, err_cap) != 0) {
            return -1;
        }
    }
    return 0;
}

static int poll_one_cq(mag_ibv_cq *cq, int timeout_s, mag_ibv_wc *wc_out, char *err_out, size_t err_cap) {
    int eff_timeout = timeout_s > 0 ? timeout_s : 30;
    struct timespec start;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        int n = v_poll_cq(cq, 1, wc_out);
        if (n < 0) {
            snprintf(err_out, err_cap, "ibv_poll_cq failed");
            return -1;
        }
        if (n == 1) {
            if (wc_out->status != IBV_WC_SUCCESS) {
                snprintf(err_out, err_cap, "RDMA WC error status=%d vendor_err=0x%x wr_id=%" PRIu64,
                         wc_out->status, wc_out->vendor_err, wc_out->wr_id);
                return -1;
            }
            return 0;
        }
        clock_gettime(CLOCK_MONOTONIC, &now);
        if ((now.tv_sec - start.tv_sec) >= eff_timeout) {
            snprintf(err_out, err_cap, "RDMA CQ poll timed out after %d s", eff_timeout);
            return -1;
        }
    }
}

int mag_roce_send_buf(
    mag_roce_ctx *r,
    const uint8_t *src,
    uint64_t total_bytes,
    const mag_roce_endpoint_info *peer,
    int timeout_s,
    mag_roce_stats *stats_out,
    char *err_out,
    size_t err_cap
) {
    if (r == NULL || r->qp == NULL || r->mr == NULL || peer == NULL) {
        snprintf(err_out, err_cap, "invalid args to mag_roce_send_buf");
        return -1;
    }
    if (total_bytes > 0ULL && src == NULL) {
        snprintf(err_out, err_cap, "null source buffer for non-empty transfer");
        return -1;
    }
    if (peer->rkey == 0U || peer->mr_len != r->mr_len) {
        snprintf(err_out, err_cap, "invalid peer MR descriptor (rkey=0x%x mr_len=%" PRIu64 " expected=%" PRIu64 ")",
                 peer->rkey, peer->mr_len, r->mr_len);
        return -1;
    }
    uint64_t n_chunks = (total_bytes == 0ULL) ? 1ULL : (1ULL + (total_bytes - 1ULL) / (uint64_t)r->slot_bytes);
    if (n_chunks > (uint64_t)UINT32_MAX) {
        snprintf(err_out, err_cap, "transfer exceeds uint32 imm_data chunk limit");
        return -1;
    }

    uint64_t send_in_flight = 0;
    uint64_t acked = 0;
    uint64_t offset = 0;
    int first_post = 0;
    struct timespec t0 = {0, 0};
    struct timespec t_first_post = {0, 0};
    struct timespec t_last_cqe = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (uint64_t k = 0; k < n_chunks; k++) {
        if (k >= (uint64_t)r->num_slots) {
            mag_ibv_wc wc;
            if (poll_one_cq(r->recv_cq, timeout_s, &wc, err_out, err_cap) != 0) {
                return -1;
            }
            if (wc.opcode != IBV_WC_RECV || (wc.wc_flags & IBV_WC_WITH_IMM) == 0 ||
                ntohl(wc.imm_data) != (uint32_t)acked) {
                snprintf(err_out, err_cap, "unexpected credit ACK opcode=%d imm=%u expected=%" PRIu64,
                         wc.opcode, ntohl(wc.imm_data), acked);
                return -1;
            }
            if (acked + (uint64_t)r->num_slots < n_chunks) {
                if (post_empty_recv(r, wc.wr_id, err_out, err_cap) != 0) {
                    return -1;
                }
            }
            acked++;
        }
        while (send_in_flight >= (uint64_t)r->num_slots) {
            mag_ibv_wc swc;
            if (poll_one_cq(r->send_cq, timeout_s, &swc, err_out, err_cap) != 0) {
                return -1;
            }
            send_in_flight--;
        }

        uint32_t slot = (uint32_t)(k % (uint64_t)r->num_slots);
        uint64_t slot_off = (uint64_t)slot * (uint64_t)r->slot_bytes;
        uint64_t rem = total_bytes - offset;
        uint64_t chunk_len = (total_bytes == 0ULL) ? 0ULL :
                             (rem < (uint64_t)r->slot_bytes ? rem : (uint64_t)r->slot_bytes);
        if (!validate_write_bounds(peer->raddr, peer->mr_len, r->slot_bytes, slot_off, chunk_len)) {
            snprintf(err_out, err_cap, "remote RDMA write bounds check failed");
            return -1;
        }
        if (chunk_len > 0ULL) {
            memcpy(r->buf + slot_off, src + offset, (size_t)chunk_len);
        }

        mag_ibv_sge sge;
        mag_ibv_send_wr wr;
        mag_ibv_send_wr *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = k;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.imm_data = htonl((uint32_t)k);
        wr.wr.rdma.remote_addr = peer->raddr + slot_off;
        wr.wr.rdma.rkey = peer->rkey;
        if (chunk_len > 0ULL) {
            sge.addr = (uintptr_t)(r->buf + slot_off);
            sge.length = (uint32_t)chunk_len;
            sge.lkey = r->mr->lkey;
            wr.sg_list = &sge;
            wr.num_sge = 1;
        }
        if (!first_post) {
            clock_gettime(CLOCK_MONOTONIC, &t_first_post);
            first_post = 1;
        }
        if (v_post_send(r->qp, &wr, &bad) != 0) {
            snprintf(err_out, err_cap, "ibv_post_send(RDMA_WRITE_WITH_IMM) failed: %s", strerror(errno));
            return -1;
        }
        send_in_flight++;
        offset += chunk_len;
    }

    while (send_in_flight > 0) {
        mag_ibv_wc swc;
        if (poll_one_cq(r->send_cq, timeout_s, &swc, err_out, err_cap) != 0) {
            return -1;
        }
        send_in_flight--;
    }
    while (acked < n_chunks) {
        mag_ibv_wc wc;
        if (poll_one_cq(r->recv_cq, timeout_s, &wc, err_out, err_cap) != 0) {
            return -1;
        }
        if (wc.opcode != IBV_WC_RECV || (wc.wc_flags & IBV_WC_WITH_IMM) == 0 ||
            ntohl(wc.imm_data) != (uint32_t)acked) {
            snprintf(err_out, err_cap, "unexpected final ACK imm=%u expected=%" PRIu64,
                     ntohl(wc.imm_data), acked);
            return -1;
        }
        acked++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t_last_cqe);
    if (!first_post) {
        t_first_post = t0;
    }
    if (stats_out != NULL) {
        double wall = elapsed_ms(&t0, &t_last_cqe);
        double rdma = elapsed_ms(&t_first_post, &t_last_cqe);
        stats_out->bytes = total_bytes;
        stats_out->wall_ms = wall;
        stats_out->rdma_only_ms = rdma;
        stats_out->throughput_gbps = compute_gbps(total_bytes, wall);
        stats_out->rdma_only_gbps = compute_gbps(total_bytes, rdma);
        stats_out->negotiated_mtu = r->negotiated_mtu;
        stats_out->mr_reused = (uint32_t)r->mr_reused;
    }
    return 0;
}

int mag_roce_recv_buf(
    mag_roce_ctx *r,
    uint8_t *dst,
    uint64_t total_bytes,
    int timeout_s,
    mag_roce_stats *stats_out,
    char *err_out,
    size_t err_cap
) {
    if (r == NULL || r->qp == NULL || r->mr == NULL) {
        snprintf(err_out, err_cap, "invalid args to mag_roce_recv_buf");
        return -1;
    }
    if (total_bytes > 0ULL && dst == NULL) {
        snprintf(err_out, err_cap, "null destination buffer for non-empty receive");
        return -1;
    }
    uint64_t n_chunks = (total_bytes == 0ULL) ? 1ULL : (1ULL + (total_bytes - 1ULL) / (uint64_t)r->slot_bytes);
    if (n_chunks > (uint64_t)UINT32_MAX) {
        snprintf(err_out, err_cap, "receive exceeds uint32 imm_data chunk limit");
        return -1;
    }

    uint64_t got = 0;
    uint64_t ack_in_flight = 0;
    struct timespec t0 = {0, 0};
    struct timespec t_last_cqe = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (uint64_t k = 0; k < n_chunks; k++) {
        uint32_t slot = (uint32_t)(k % (uint64_t)r->num_slots);
        uint64_t slot_off = (uint64_t)slot * (uint64_t)r->slot_bytes;
        uint64_t rem = total_bytes - got;
        uint64_t expected_len = (total_bytes == 0ULL) ? 0ULL :
                                (rem < (uint64_t)r->slot_bytes ? rem : (uint64_t)r->slot_bytes);

        mag_ibv_wc wc;
        if (poll_one_cq(r->recv_cq, timeout_s, &wc, err_out, err_cap) != 0) {
            return -1;
        }
        if (wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM || (wc.wc_flags & IBV_WC_WITH_IMM) == 0) {
            snprintf(err_out, err_cap, "unexpected recv opcode=%d flags=0x%x", wc.opcode, wc.wc_flags);
            return -1;
        }
        if (ntohl(wc.imm_data) != (uint32_t)k) {
            snprintf(err_out, err_cap, "chunk seq mismatch got=%u expected=%" PRIu64,
                     ntohl(wc.imm_data), k);
            return -1;
        }
        if ((uint64_t)wc.byte_len != expected_len) {
            snprintf(err_out, err_cap, "chunk length mismatch got=%u expected=%" PRIu64,
                     wc.byte_len, expected_len);
            return -1;
        }
        if (expected_len > 0ULL) {
            memcpy(dst + got, r->buf + slot_off, (size_t)expected_len);
        }
        got += expected_len;

        /* Re-post RECV WR before returning credit ACK to prevent RNR. */
        if (k + (uint64_t)r->num_slots < n_chunks) {
            if (post_empty_recv(r, (uint64_t)slot, err_out, err_cap) != 0) {
                return -1;
            }
        }
        while (ack_in_flight >= (uint64_t)r->num_slots) {
            mag_ibv_wc swc;
            if (poll_one_cq(r->send_cq, timeout_s, &swc, err_out, err_cap) != 0) {
                return -1;
            }
            ack_in_flight--;
        }
        mag_ibv_send_wr awr;
        mag_ibv_send_wr *bad = NULL;
        memset(&awr, 0, sizeof(awr));
        awr.wr_id = k;
        awr.opcode = IBV_WR_SEND_WITH_IMM;
        awr.send_flags = IBV_SEND_SIGNALED;
        awr.imm_data = htonl((uint32_t)k);
        if (v_post_send(r->qp, &awr, &bad) != 0) {
            snprintf(err_out, err_cap, "ibv_post_send(credit ACK) failed: %s", strerror(errno));
            return -1;
        }
        ack_in_flight++;
    }

    while (ack_in_flight > 0) {
        mag_ibv_wc swc;
        if (poll_one_cq(r->send_cq, timeout_s, &swc, err_out, err_cap) != 0) {
            return -1;
        }
        ack_in_flight--;
    }
    clock_gettime(CLOCK_MONOTONIC, &t_last_cqe);
    if (stats_out != NULL) {
        double wall = elapsed_ms(&t0, &t_last_cqe);
        stats_out->bytes = got;
        stats_out->wall_ms = wall;
        stats_out->rdma_only_ms = wall;
        stats_out->throughput_gbps = compute_gbps(got, wall);
        stats_out->rdma_only_gbps = compute_gbps(got, wall);
        stats_out->negotiated_mtu = r->negotiated_mtu;
        stats_out->mr_reused = (uint32_t)r->mr_reused;
    }
    return 0;
}

void mag_roce_close(mag_roce_ctx *r) {
    if (r == NULL) {
        return;
    }
    destroy_qp_and_cqs(r);
    if (r->mr != NULL) {
        v_dereg_mr(r->mr);
        r->mr = NULL;
    }
    if (r->buf != NULL) {
        free(r->buf);
        r->buf = NULL;
    }
    if (r->pd != NULL) {
        v_dealloc_pd(r->pd);
        r->pd = NULL;
    }
    if (r->ctx != NULL) {
        v_close_device(r->ctx);
        r->ctx = NULL;
    }
    free(r);
}
