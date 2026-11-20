package hostemu

import (
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// cpAsyncSrc copies two 16-byte stages per thread with cp.async, one
// commit group each, then reads one stage. MUT selects the protocol.
const cpAsyncSrc = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    uint32_t* s = (uint32_t*)eg_emu_dynamic_smem();
    const int t = threadIdx.x, n = blockDim.x;
    eg_emu_cp_async(s + 4 * t, in + 4 * t, 16);
    eg_emu_cp_async_commit();
    eg_emu_cp_async(s + 4 * (n + t), in + 4 * (n + t), 16);
    eg_emu_cp_async_commit();
#if MUT == 0  // wait for both groups, read own stage 1
    eg_emu_cp_async_wait(0);
    out[t] = s[4 * (n + t)];
#elif MUT == 1  // read own stage 0 with no wait
    out[t] = s[4 * t];
#elif MUT == 2  // wait_group 1 retires stage 0 only, then reads stage 1
    eg_emu_cp_async_wait(1);
    out[t] = s[4 * (n + t)];
#elif MUT == 3  // wait_group 1, read stage 0: ordered
    eg_emu_cp_async_wait(1);
    out[t] = s[4 * t];
#elif MUT == 4  // read a neighbour's stage after only its own wait
    eg_emu_cp_async_wait(0);
    out[t] = s[4 * ((t + 32) % n)];
#elif MUT == 5  // the same, with a barrier after the wait
    eg_emu_cp_async_wait(0);
    __syncthreads();
    out[t] = s[4 * ((t + 32) % n)];
#endif
}`

// bulkSrc has thread 0 copy one 128-byte stage with cp.async.bulk and
// thread 32 read it. MUT selects the consumer's wait. Thread 0 starts only
// after thread 32 arrives on go, so a wait with the wrong parity always
// names the phase before the first, which is complete: it returns at once
// instead of waiting for a phase that never completes.
const bulkSrc = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    uint32_t* s = (uint32_t*)eg_emu_dynamic_smem();
    __shared__ uint64_t bars[2];
    uint64_t* full = &bars[0];
    uint64_t* go = &bars[1];
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(full, 1);
        eg_emu_mbar_init(go, 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_wait(go, 0);
        eg_emu_mbar_arrive_expect_tx(full, 128);
        eg_emu_cp_async_bulk(s, in, 128, full);
    }
    if (t == 32) {
        eg_emu_mbar_arrive(go);
#if MUT == 0
        eg_emu_mbar_wait(full, 0);
#elif MUT == 2  // wrong parity
        eg_emu_mbar_wait(full, 1);
#endif
        for (int i = 0; i < 32; ++i) out[i] = s[i];
    }
}`

// bulkTxSrc has thread 0 issue two 128-byte bulk copies on one mbarrier
// and thread 32 wait for the phase and read the second copy's bytes. With
// MUT 0 the expected tx count covers both copies; with MUT 1 it covers one,
// so the phase may complete when the first lands, with the second still in
// flight.
const bulkTxSrc = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    uint32_t* s = (uint32_t*)eg_emu_dynamic_smem();
    __shared__ uint64_t bars[2];
    uint64_t* full = &bars[0];
    uint64_t* go = &bars[1];
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(full, 1);
        eg_emu_mbar_init(go, 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_wait(go, 0);
#if MUT == 0
        eg_emu_mbar_arrive_expect_tx(full, 256);
#else
        eg_emu_mbar_arrive_expect_tx(full, 128);
#endif
        eg_emu_cp_async_bulk(s, in, 128, full);
        eg_emu_cp_async_bulk(s + 32, in + 32, 128, full);
    }
    if (t == 32) {
        eg_emu_mbar_arrive(go);
        eg_emu_mbar_wait(full, 0);
        for (int i = 32; i < 64; ++i) out[i - 32] = s[i];
    }
}`

// TestHazardAsyncCopies checks that cp.async and bulk-copy writes belong to
// a copy agent ordered only by cp.async.wait_group (for its issuer) or by
// the mbarrier phase the copy completes, and that each broken protocol is
// reported as a shared-memory race.
func TestHazardAsyncCopies(t *testing.T) {
	tests := []struct {
		name     string
		src      string
		kernel   string
		block    int
		smem     int
		mut      int
		args     []Arg
		wantRace bool
	}{
		{"cp.async waited, own stage", cpAsyncSrc, "k", 64, 2048, 0, nil, false},
		{"cp.async read before wait_group", cpAsyncSrc, "k", 64, 2048, 1, nil, true},
		{"cp.async wait_group 1 reads the newest group", cpAsyncSrc, "k", 64, 2048, 2, nil, true},
		{"cp.async wait_group 1 reads the older group", cpAsyncSrc, "k", 64, 2048, 3, nil, false},
		{"cp.async neighbour stage without barrier", cpAsyncSrc, "k", 64, 2048, 4, nil, true},
		{"cp.async neighbour stage after barrier", cpAsyncSrc, "k", 64, 2048, 5, nil, false},
		{"bulk copy waited", bulkSrc, "k", 64, 1024, 0, nil, false},
		{"bulk copy not waited", bulkSrc, "k", 64, 1024, 1, nil, true},
		{"bulk copy waited with wrong parity", bulkSrc, "k", 64, 1024, 2, nil, true},
		{"bulk copies within the expected tx count", bulkTxSrc, "k", 64, 1024, 0, nil, false},
		{"bulk copies beyond the expected tx count", bulkTxSrc, "k", 64, 1024, 1, nil, true},
		{"bulk ring", ringSrc, "ring", 96, 2 * 128 * 4, 0, ringArgs(), false},
		{"bulk ring without full wait", ringSrc, "ring", 96, 2 * 128 * 4, 1, ringArgs(), true},
		{"bulk ring refill without empty wait", ringSrc, "ring", 96, 2 * 128 * 4, 4, ringArgs(), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			args := tt.args
			if args == nil {
				args = []Arg{BufferArg("in", "uint32_t", make([]byte, 4*4*2*tt.block)), ZeroBufferArg("out", "uint32_t", 4*tt.block)}
			}
			rep, err := CheckHazards(testdeadline.Context(t), tt.src, Launch{
				Kernel:      tt.kernel,
				Grid:        Dim3{X: 1},
				Block:       Dim3{X: tt.block},
				SharedBytes: tt.smem,
				Flags:       []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
			}, args...)
			if errors.Is(err, ErrNoCompiler) {
				t.Skip(err)
			}
			// A broken protocol may also fail the emulated run; the races
			// recorded before the failure must still be reported.
			if err != nil && (rep == nil || !tt.wantRace) {
				t.Fatalf("CheckHazards: %v", err)
			}
			if err != nil {
				t.Logf("run failed after reporting hazards: %v", err)
			}
			if got := rep.Has(HazardSharedRace); got != tt.wantRace {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, tt.wantRace, rep.Hazards)
			}
			if !tt.wantRace && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
			if tt.wantRace {
				t.Logf("race: %s", rep.Hazards[0].Detail)
			}
		})
	}
}

func ringArgs() []Arg {
	return []Arg{BufferArg("in", "float", ringInput()), ZeroBufferArg("out", "float", 2*6*128*4)}
}
