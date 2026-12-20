/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MAG_ROCE_RDMA_XFER_H
#define MAG_ROCE_RDMA_XFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mag_roce_ctx mag_roce_ctx;

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t reserved0;
    uint32_t gid_index;
    uint32_t mtu;
    uint32_t rkey;
    uint32_t reserved1;
    uint64_t raddr;
    uint64_t mr_len;
    uint8_t gid[16];
    char dev_name[32];
} mag_roce_endpoint_info;

typedef struct {
    uint64_t bytes;
    double wall_ms;
    double rdma_only_ms;
    double throughput_gbps;
    double rdma_only_gbps;
    uint32_t negotiated_mtu;
    uint32_t mr_reused;
} mag_roce_stats;

/*
 * Probe whether libibverbs (linked or dlopen'd) can open an active Ethernet
 * RoCEv2 device and resolve a RoCE v2 GID. Returns 0 on success, -1 on error.
 */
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
);

/*
 * Open device, resolve RoCEv2 GID, allocate PD, register a page-aligned
 * MR of size (slot_bytes * num_slots), create CQs and an INIT-state RC QP.
 * Sender registers LOCAL_WRITE only; receiver registers LOCAL_WRITE | REMOTE_WRITE.
 */
mag_roce_ctx *mag_roce_open(
    const char *req_dev,
    int req_gid_idx,
    const char *preferred_ip,
    uint32_t slot_bytes,
    uint32_t num_slots,
    int is_receiver,
    char *err_out,
    size_t err_cap
);

/* Reuse existing PD/MR while recreating CQs and an INIT-state RC QP for a new transfer. */
int mag_roce_reset_qp(
    mag_roce_ctx *ctx,
    char *err_out,
    size_t err_cap
);

int mag_roce_get_local_info(
    const mag_roce_ctx *ctx,
    mag_roce_endpoint_info *out
);

/* Transition RC QP from INIT -> RTR -> RTS using peer endpoint metadata. */
int mag_roce_connect_qp(
    mag_roce_ctx *ctx,
    const mag_roce_endpoint_info *peer,
    uint32_t *neg_mtu_out,
    char *err_out,
    size_t err_cap
);

/* Pre-post empty RECV WRs before the peer sends RDMA_WRITE_WITH_IMM or ACKs. */
int mag_roce_post_initial_recvs(
    mag_roce_ctx *ctx,
    uint64_t total_bytes,
    char *err_out,
    size_t err_cap
);

/*
 * Send `total_bytes` from caller memory `src` via pipelined RDMA_WRITE_WITH_IMM
 * with credit-based empty SEND_WITH_IMM ACKs from receiver.
 */
int mag_roce_send_buf(
    mag_roce_ctx *ctx,
    const uint8_t *src,
    uint64_t total_bytes,
    const mag_roce_endpoint_info *peer,
    int timeout_s,
    mag_roce_stats *stats_out,
    char *err_out,
    size_t err_cap
);

/*
 * Receive `total_bytes` into caller memory `dst` from pipelined RDMA_WRITE_WITH_IMM,
 * re-posting RECV WRs before returning each credit ACK to avoid RNR.
 */
int mag_roce_recv_buf(
    mag_roce_ctx *ctx,
    uint8_t *dst,
    uint64_t total_bytes,
    int timeout_s,
    mag_roce_stats *stats_out,
    char *err_out,
    size_t err_cap
);

void mag_roce_close(mag_roce_ctx *ctx);

/*
 * Returns the verbs backend mode compiled into this shim:
 * "dlopen" (default) or "linked" (when MAG_ROCE_USE_SYSTEM_VERBS is set).
 */
const char *mag_roce_backend_mode(void);

#ifdef __cplusplus
}
#endif

#endif /* MAG_ROCE_RDMA_XFER_H */
