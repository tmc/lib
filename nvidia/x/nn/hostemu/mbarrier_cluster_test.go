package hostemu

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// remoteSrc is a cluster of two CTAs in which CTA 1 writes 16 floats into
// CTA 0's shared memory and signals CTA 0's mbarriers through their
// shared::cluster addresses, after CTA 0's threads have all started
// waiting. MUT selects a mutation.
const remoteSrc = `
#ifndef MUT
#define MUT 0
#endif
// rank0_ready waits until every thread of CTA 0 waits on an mbarrier or,
// with exited, has exited. It reads the emulator's state, so the order it
// forces holds on every run.
static void rank0_ready(bool exited) {
    eg_emu_block* b0 = eg_emu_cur_cluster->blocks[0];
    for (;;) {
        {
            std::lock_guard<std::mutex> l(b0->bar_mu);
            if (exited ? b0->live_threads == 0 : b0->live_threads > 0 && b0->waiting_mbar == b0->live_threads) return;
        }
        __nanosleep(1000);
    }
}

__global__ void k(float* out) {
    unsigned char* sm = eg_emu_dynamic_smem();
    uint64_t* bar = (uint64_t*)sm;        // 2 arrivals, and tx bytes
    uint64_t* bar2 = (uint64_t*)(sm + 8); // 1 arrival
    float* data = (float*)(sm + 64);
    auto cl = cooperative_groups::this_cluster();
    const int r = cl.block_rank(), t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(bar, 2);
        eg_emu_mbar_init(bar2, 1);
    }
    cl.sync();
    if (r == 0) {
#if MUT == 4  // 4: exit without waiting while the peer still signals
        return;
#endif
        eg_emu_mbar_wait(bar, 0);
        eg_emu_mbar_wait(bar2, 0);
        if (t < 16) out[t] = data[t];
        return;
    }
    uint64_t* peer = cl.map_shared_rank(bar, 0);
    uint64_t* peer2 = cl.map_shared_rank(bar2, 0);
    if (t == 0) {
        rank0_ready(MUT == 4);
        float* d = cl.map_shared_rank(data, 0);
        for (int i = 0; i < 16; ++i) d[i] = 100 + i;
        eg_emu_mbar_expect_tx(peer, 64);
#if MUT == 1  // 1: the shared::cta form on a peer's mbarrier
        eg_emu_mbar_arrive(peer);
#elif MUT != 2  // 2: no arrival
        eg_emu_mbar_arrive_cluster(peer);
#endif
#if MUT == 3  // 3: wait on a peer's mbarrier
        eg_emu_mbar_wait(peer, 0);
#elif MUT == 5  // 5: a copy into this CTA that signals the peer's mbarrier
        eg_emu_cp_async_bulk(sm + 64, out, 64, peer);
#endif
    }
    if (t == 1) {
        rank0_ready(MUT == 4);
        eg_emu_mbar_complete_tx(peer, 64);
        eg_emu_mbar_arrive_drop_cluster(peer);
    }
    if (t == 2) {
        rank0_ready(MUT == 4);
        eg_emu_mbar_arrive_expect_tx_cluster(peer2, 16);
        eg_emu_mbar_complete_tx(peer2, 16);
    }
}
`

// TestMBarrierRemoteArrive checks arrivals and transaction counts on an
// mbarrier of another CTA of the cluster, which the shared::cluster forms
// may reach and the others may not ("threads can perform only arrive
// operations but not *_wait on an mbarrier located in shared::cluster
// space").
func TestMBarrierRemoteArrive(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	tests := []struct {
		mut  int
		want string // error, or "" for success
	}{
		{0, ""},
		{1, "only arrive, arrive_drop, expect_tx and complete_tx reach another CTA's mbarrier"},
		{2, "deadlock in mbarrier wait: no thread of the cluster can run"},
		{3, "only arrive, arrive_drop, expect_tx and complete_tx reach another CTA's mbarrier"},
		{4, "belongs to a CTA of the cluster that has exited"},
		{5, "in CTA rank 1 but mbarrier"},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint("mut", tt.mut), func(t *testing.T) {
			t.Parallel()
			res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
				Source:  remoteSrc,
				Flags:   []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
				Launch:  "eg_emu_launch_cluster(dim3(2), dim3(32), 128, 2, k, out)",
				Buffers: []Buffer{{"out", "float", Poison(16 * 4)}},
			})
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("err = %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range f32s(res["out"]) {
				if v != float32(100+i) {
					t.Fatalf("out[%d] = %v, want %v", i, v, 100+i)
				}
			}
		})
	}
}

// multicastSrc is a cluster of four CTAs. CTA 0 arrives on the mbarrier
// bar of CTAs 1-3 with one multicast arrive, and loads 16 floats with
// cp.async.bulk and an 8 x 16 float box with 2D TMA into every CTA with
// multicast copies that complete on each CTA's mbarrier full. MUT selects
// a mutation.
const multicastSrc = `
#ifndef MUT
#define MUT 0
#endif
#ifndef ARRIVE_MASK
#define ARRIVE_MASK 0xe
#endif
#ifndef COPY_MASK
#define COPY_MASK 0xf
#endif
__global__ void k(const float* in, const float* box, float* out) {
    unsigned char* sm = eg_emu_dynamic_smem();
    uint64_t* bar = (uint64_t*)sm;
    uint64_t* full = (uint64_t*)(sm + 8);
    float* data = (float*)(sm + 1024);
    auto cl = cooperative_groups::this_cluster();
    const int r = cl.block_rank(), t = threadIdx.x;
    const eg_emu_tensor_map m = eg_emu_make_tensor_map_2d(box, 4, 16, 8, 16 * 4, 16, 8, false);
    if (t == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_mbar_init(full, 1);
        eg_emu_mbar_arrive_expect_tx(full, 16 * 4 + 8 * 16 * 4);
    }
    cl.sync();
    if (r == 0 && t == 0) {
#if MUT == 2  // 2: multicast to a static __shared__ barrier, one object for the cluster
        __shared__ uint64_t sbar;
        eg_emu_mbar_arrive_multicast(&sbar, 1, ARRIVE_MASK);
#endif
        eg_emu_mbar_arrive_multicast(bar, 1, ARRIVE_MASK);
        eg_emu_cp_async_bulk_multicast(data, in, 16 * 4, full, COPY_MASK);
        eg_emu_cp_async_bulk_tensor_2d_multicast(data + 32, &m, 0, 0, full, COPY_MASK);
    }
    if (r != 0) eg_emu_mbar_wait(bar, 0);
#if MUT != 1  // 1: read the copies without waiting
    eg_emu_mbar_wait(full, 0);
#endif
    for (int i = t; i < 16 + 128; i += blockDim.x) out[r * 144 + i] = data[i < 16 ? i : i + 16];
}
`

// TestMBarrierMulticast checks mbarrier.arrive.multicast::cluster and the
// multicast bulk and tensor copies, which signal "the same CTA-relative
// offset as mbar" in each destination CTA.
func TestMBarrierMulticast(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	in := make([]byte, 16*4)
	for i := range 16 {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(float32(i+1)))
	}
	box := make([]byte, 128*4)
	for i := range 128 {
		binary.LittleEndian.PutUint32(box[4*i:], math.Float32bits(float32(1000+i)))
	}
	tests := []struct {
		name  string
		flags []string
		want  string // error, "wrong" for wrong output or any error, or "" for success
	}{
		{"correct", nil, ""},
		{"no wait for the copies", []string{"-DMUT=1"}, "wrong"},
		{"arrive misses a CTA", []string{"-DARRIVE_MASK=0x6"}, "deadlock in mbarrier wait"},
		{"copies miss a CTA", []string{"-DCOPY_MASK=0x7"}, "deadlock in mbarrier wait"},
		{"mask outside the cluster", []string{"-DARRIVE_MASK=0x1e"}, "outside the cluster of 4"},
		{"empty mask", []string{"-DARRIVE_MASK=0"}, "names no CTA"},
		{"static barrier", []string{"-DMUT=2"}, "is not per-block shared memory"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
				Source:  multicastSrc,
				Flags:   tt.flags,
				Launch:  "eg_emu_launch_cluster(dim3(4), dim3(32), 2048, 4, k, in, box, out)",
				Buffers: []Buffer{{"in", "float", in}, {"box", "float", box}, {"out", "float", Poison(4 * 144 * 4)}},
			})
			if tt.want != "" && tt.want != "wrong" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("err = %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil && tt.want == "wrong" {
				// The CTAs that do not wait may exit before CTA 0's copies
				// reach them, which fails the run.
				t.Logf("%s", outcome(false, err))
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			ok := true
			got := f32s(res["out"])
			for r := range 4 {
				for i := range 144 {
					want := float32(i + 1)
					if i >= 16 {
						want = float32(1000 + i - 16)
					}
					ok = ok && got[r*144+i] == want
				}
			}
			if ok != (tt.want == "") {
				t.Errorf("output correct = %v, want %v", ok, tt.want == "")
			}
		})
	}
}
