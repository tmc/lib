// Compile-only controls. The unfenced and restricted-read variants intentionally
// omit ordering that the corresponding safe variants supply. Never launch them.
#define PROXY_FENCE "fence.proxy.async.shared::cta;\n\t"
#define UNRESTRICTED "cp.async.bulk.wait_group 0;\n\t"
#define RESTRICTED "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n\t"
#define STORE_COPY "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;\n\t" \
                   "cp.async.bulk.commit_group;\n\t"
#define GENERIC_READ "ld.volatile.shared.u32 %0, [%1];"

#define READ_CONTROL(NAME, WAIT, FENCE)                                         \
extern "C" __global__ void NAME(unsigned *copy, unsigned *result, unsigned val) {  \
    __shared__ __align__(16) unsigned buf[4];                                    \
    if (threadIdx.x != 0) return;                                               \
    buf[0] = val; buf[1] = val; buf[2] = val; buf[3] = val;                      \
    unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(buf));     \
    asm volatile(PROXY_FENCE STORE_COPY WAIT FENCE ::                            \
                 "l"(copy), "r"(shared) : "memory");                            \
    unsigned read;                                                             \
    asm volatile(GENERIC_READ : "=r"(read) : "r"(shared) : "memory");             \
    *result = read;                                                            \
}

#define WRITE_CONTROL(NAME, FENCE)                                             \
extern "C" __global__ void NAME(unsigned *copy, unsigned val) {                  \
    __shared__ __align__(16) unsigned buf[4];                                    \
    if (threadIdx.x != 0) return;                                               \
    buf[0] = val; buf[1] = val; buf[2] = val; buf[3] = val;                      \
    unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(buf));     \
    asm volatile(FENCE STORE_COPY UNRESTRICTED ::                               \
                 "l"(copy), "r"(shared) : "memory");                            \
}

READ_CONTROL(proxywait_restricted, RESTRICTED, "")
READ_CONTROL(proxywait_unrestricted, UNRESTRICTED, "")
READ_CONTROL(proxywait_fenced_read, RESTRICTED, PROXY_FENCE)
WRITE_CONTROL(proxywait_unfenced_write, "")
WRITE_CONTROL(proxywait_fenced_write, PROXY_FENCE)
