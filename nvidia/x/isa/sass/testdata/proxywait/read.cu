// Compile-only controls. The unfenced and restricted-read variants intentionally
// omit ordering that the corresponding safe variants supply. Never launch them.
#define PROXY_FENCE "fence.proxy.async.shared::cta;\n\t"
#define UNRESTRICTED "cp.async.bulk.wait_group 0;\n\t"
#define RESTRICTED "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n\t"
#define STORE_COPY "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;\n\t" \
                   "cp.async.bulk.commit_group;\n\t"
#define GENERIC_READ "ld.volatile.global.u32 %0, [%1];"

#define READ_CONTROL(NAME, WAIT, FENCE)                                         \
extern "C" __global__ void NAME(unsigned *copy, unsigned *result, unsigned val) {  \
    __shared__ __align__(16) unsigned buf[4];                                    \
    if (threadIdx.x != 0) return;                                               \
    buf[0] = val; buf[1] = val; buf[2] = val; buf[3] = val;                      \
    unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(buf));     \
    asm volatile(PROXY_FENCE STORE_COPY WAIT FENCE ::                            \
                 "l"(copy), "r"(shared) : "memory");                            \
    unsigned read;                                                             \
    asm volatile(GENERIC_READ : "=r"(read) : "l"(copy) : "memory");             \
    *result = read;                                                            \
}


READ_CONTROL(proxywait_destination_restricted, RESTRICTED, "")
READ_CONTROL(proxywait_destination_unrestricted, UNRESTRICTED, "")
READ_CONTROL(proxywait_destination_fenced, RESTRICTED, "fence.proxy.async.global;\n\t")
READ_CONTROL(proxywait_destination_wrong_space, RESTRICTED, PROXY_FENCE)
