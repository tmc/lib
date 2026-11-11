package nccldev

import (
	"errors"
	"fmt"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
)

// Workload dimensions shared by lsaWorkloadSource and its host checks.
const (
	lsaThreads = 128 // threads per CTA
	lsaElems   = 64  // float32 elements reduced by lsa_allreduce_f32
	lsaSlots   = 8   // uint32 slots each rank sends to each LSA peer
)

// lsaWorkloadSource holds kernels that move data between LSA peers in
// device code. team_abi echoes a by-value ncclTeam kernel parameter.
// lsa_allreduce_f32 sums window srcWin of every LSA peer into the local
// window dstWin between two LSA barriers. lsa_slot_exchange_u32 writes
// lsaSlots words into each peer's window winIdx at the sender's slice
// [lsaRank*lsaSlots, (lsaRank+1)*lsaSlots), then copies the local window
// to out after a barrier. lla2a_exchange_u32 is the same exchange with
// ncclLLA2ASession send and recv in place of peer pointers and barriers.
// Each word is slotWord(src, dst, slot, seed).
//
// nccl_device_wrapper.h declares ncclLLA2ASession but does not define it;
// impl/ll_a2a__funcs.h holds the template definitions.
var lsaWorkloadSource = fmt.Sprintf(`#include %q
#include "nccl_device/impl/ll_a2a__funcs.h"

#define THREADS %d
#define SLOTS %d

__device__ __forceinline__ unsigned int slotWord(int src, int dst, int s, unsigned int seed) {
	return seed ^ ((unsigned int)src << 16) ^ ((unsigned int)dst << 8) ^ (unsigned int)s;
}

extern "C" __global__ void team_abi(ncclTeam team, unsigned long long* out) {
	if (threadIdx.x != 0) return;
	out[0] = sizeof(ncclTeam);
	out[1] = (unsigned int)team.nRanks;
	out[2] = (unsigned int)team.rank;
	out[3] = (unsigned int)team.stride;
}

extern "C" __global__ void lsa_allreduce_f32(const ncclDevComm* comm, ncclLsaBarrierHandle bar,
		const nccldevTable* t, int barIdx, int srcWin, int dstWin, int n) {
	ncclCoopAny coop;
	ncclCoopAnyInitCta(&coop);
	alignas(ncclLsaBarrierSession_C) char buf[sizeof(ncclLsaBarrierSession_C)];
	ncclLsaBarrierSession_C* bs = reinterpret_cast<ncclLsaBarrierSession_C*>(buf);
	ncclLsaBarrierSessionInit(bs, coop, *comm, ncclTeamLsa(*comm), bar, (uint32_t)barIdx);
	ncclLsaBarrierSessionSync(bs, coop, cuda::memory_order_acq_rel);
	float* dst = (float*)nccldevLocal(t, dstWin);
	for (int i = threadIdx.x; i < n; i += THREADS) {
		float acc = 0.0f;
		for (int peer = 0; peer < t->lsaSize; peer++) {
			acc += ((const float*)nccldevLsaPeer(t, srcWin, peer))[i];
		}
		dst[i] = acc;
	}
	// Peers must not reuse srcWin while others still read it.
	ncclLsaBarrierSessionSync(bs, coop, cuda::memory_order_acq_rel);
}

extern "C" __global__ void lsa_slot_exchange_u32(const ncclDevComm* comm, ncclLsaBarrierHandle bar,
		const nccldevTable* t, int barIdx, int winIdx, unsigned int seed, unsigned int* out) {
	ncclCoopAny coop;
	ncclCoopAnyInitCta(&coop);
	alignas(ncclLsaBarrierSession_C) char buf[sizeof(ncclLsaBarrierSession_C)];
	ncclLsaBarrierSession_C* bs = reinterpret_cast<ncclLsaBarrierSession_C*>(buf);
	ncclLsaBarrierSessionInit(bs, coop, *comm, ncclTeamLsa(*comm), bar, (uint32_t)barIdx);
	int me = t->lsaRank;
	for (int dst = 0; dst < t->lsaSize; dst++) {
		unsigned int* p = (unsigned int*)nccldevLsaPeer(t, winIdx, dst);
		for (int s = threadIdx.x; s < SLOTS; s += THREADS) {
			p[me * SLOTS + s] = slotWord(me, dst, s, seed);
		}
	}
	ncclLsaBarrierSessionSync(bs, coop, cuda::memory_order_acq_rel);
	const unsigned int* local = (const unsigned int*)nccldevLocal(t, winIdx);
	for (int i = threadIdx.x; i < t->lsaSize * SLOTS; i += THREADS) {
		out[i] = local[i];
	}
	ncclLsaBarrierSessionSync(bs, coop, cuda::memory_order_acq_rel);
}

extern "C" __global__ void lla2a_exchange_u32(const ncclDevComm* comm, ncclLLA2AHandle h,
		const nccldevTable* t, int maxElts, unsigned int seed, unsigned int* out) {
	ncclCoopCta cta;
	ncclLLA2ASession<ncclCoopCta> sess(cta, *comm, ncclTeamLsa(*comm), h, blockIdx.x, maxElts);
	int me = t->lsaRank;
	for (int dst = 0; dst < t->lsaSize; dst++) {
		for (int s = threadIdx.x; s < SLOTS; s += THREADS) {
			sess.send(dst, me * SLOTS + s, slotWord(me, dst, s, seed));
		}
	}
	for (int i = threadIdx.x; i < t->lsaSize * SLOTS; i += THREADS) {
		out[i] = sess.template recv<unsigned int>(i);
	}
	sess.endEpoch(cta);
}
`, HeaderName, lsaThreads, lsaSlots)

// slotWord is the word lsa_slot_exchange_u32 sends from LSA rank src to
// LSA rank dst in slot s.
func slotWord(src, dst, s int, seed uint32) uint32 {
	return seed ^ uint32(src)<<16 ^ uint32(dst)<<8 ^ uint32(s)
}

// checkSlots reports the first word of got, the receive buffer of LSA
// rank dst in a team of size, that is not the word its sender sent.
func checkSlots(got []uint32, size, dst int, seed uint32) error {
	if len(got) != size*lsaSlots {
		return fmt.Errorf("received %d words, want %d", len(got), size*lsaSlots)
	}
	for src := range size {
		for s := range lsaSlots {
			if w, want := got[src*lsaSlots+s], slotWord(src, dst, s, seed); w != want {
				return fmt.Errorf("slot %d from LSA rank %d = %#x, want %#x", s, src, w, want)
			}
		}
	}
	return nil
}

// allReduceInput is LSA rank r's lsa_allreduce_f32 input. Every element
// is an integer below 2^24, so float32 sums of a few ranks are exact.
func allReduceInput(r int) []float32 {
	in := make([]float32, lsaElems)
	for i := range in {
		in[i] = float32((r+1)*1000 + i)
	}
	return in
}

// allReduceWant is the sum of allReduceInput over an LSA team of size.
func allReduceWant(size int) []float32 {
	want := make([]float32, lsaElems)
	for r := range size {
		for i, v := range allReduceInput(r) {
			want[i] += v
		}
	}
	return want
}

// lsaRank is one rank's resources for lsaWorkloadSource.
type lsaRank struct {
	*testRank
	tab         *WindowTable
	sess        *DevCommSession
	maxElts     int32 // words one LLA2A epoch may carry to a rank
	mod         driver.Module
	s           driver.Stream
	dComm, dTab driver.DevicePtr
}

// TestNativeLSAWorkload runs lsaWorkloadSource on one rank and, given two
// GPUs (or nccllaunch), on two LSA peers. One rank checks the plumbing:
// a single peer's all-reduce is a copy and its exchange sends only to
// itself. Two ranks check the cross-GPU data movement: the sums need
// both peers' windows, and each receive slice must come from its own
// sender. Every output buffer is zeroed before its kernel, so a kernel
// that writes nothing fails.
func TestNativeLSAWorkload(t *testing.T) {
	for _, n := range []int{1, 2} {
		t.Run(fmt.Sprintf("ranks=%d", n), func(t *testing.T) {
			if n == 1 {
				skipUnderLauncher(t)
			}
			testLSAWorkload(t, openRanks(t, n))
		})
	}
}

func testLSAWorkload(t *testing.T, ranks []*testRank) {
	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := tc.CompileAndLink(lsaWorkloadSource, ranks[0].arch)
	if err != nil {
		t.Fatalf("CompileAndLink(lsaWorkloadSource, %s): %v", ranks[0].arch, err)
	}
	ps := make([]*lsaRank, len(ranks))
	for i, rk := range ranks {
		ps[i] = &lsaRank{testRank: rk}
	}
	byRank := func(f func(*lsaRank) error) error {
		return forRanks(ranks, func(rk *testRank) error {
			for _, p := range ps {
				if p.testRank == rk {
					return f(p)
				}
			}
			return fmt.Errorf("no resources for rank %d", rk.rank)
		})
	}
	setupErr := byRank(func(p *lsaRank) error { return p.setup(cubin) })
	t.Cleanup(func() {
		if err := byRank((*lsaRank).close); err != nil {
			t.Errorf("close: %v", err)
		}
	})
	if setupErr != nil {
		t.Fatal(setupErr)
	}
	for _, p := range ps {
		t.Logf("rank %d of %d: LSA rank %d of %d, %s", p.rank, p.nranks, p.sess.Lsa.Rank, p.sess.Lsa.NRanks, p.arch)
		if p.nranks >= 2 && p.rank < 2 && p.sess.Lsa.NRanks < 2 {
			t.Fatalf("rank %d LSA team = %+v: ranks 0 and 1 must be LSA peers", p.rank, p.sess.Lsa)
		}
	}

	t.Run("TeamABI", func(t *testing.T) {
		if err := byRank((*lsaRank).teamABI); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("AllReduce", func(t *testing.T) {
		if err := byRank((*lsaRank).allReduce); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("SlotExchange", func(t *testing.T) {
		if err := byRank((*lsaRank).slotExchange); err != nil {
			t.Fatal(err)
		}
	})
	// The second epoch must not return words left by the first.
	t.Run("LLA2A", func(t *testing.T) {
		for _, seed := range []uint32{0x5A5A0000, 0x3C3C0000} {
			if err := byRank(func(p *lsaRank) error { return p.lla2aExchange(seed) }); err != nil {
				t.Fatalf("seed %#x: %v", seed, err)
			}
		}
	})
}

func (p *lsaRank) setup(cubin []byte) error {
	var err error
	if p.tab, err = NewWindowTable(p.comm, 64<<10, 64<<10); err != nil {
		return fmt.Errorf("NewWindowTable: %w", err)
	}
	// Every rank may be an LSA peer, so size the LLA2A buffer for all.
	p.maxElts = int32(p.nranks * lsaSlots)
	slots, err := nccl.LLA2ACalcSlots(p.maxElts, 4)
	if err != nil {
		return fmt.Errorf("LLA2ACalcSlots: %w", err)
	}
	r := Requirements{LsaBarriers: 4, LLA2ABlocks: 1, LLA2ASlots: int(slots)}
	if p.sess, err = NewDevCommSession(p.comm, r); err != nil {
		return fmt.Errorf("NewDevCommSession: %w", err)
	}
	if p.mod, err = driver.ModuleLoadData(cubin); err != nil {
		return fmt.Errorf("ModuleLoadData: %w", err)
	}
	if p.s, err = driver.NewStream(driver.StreamNonBlocking); err != nil {
		return err
	}
	if p.dComm, err = devCopy(p.sess.Bytes()); err != nil {
		return err
	}
	p.dTab, err = devCopy(p.tab.Descriptor())
	return err
}

func (p *lsaRank) close() error {
	var errs []error
	for _, d := range []driver.DevicePtr{p.dComm, p.dTab} {
		if d != 0 {
			errs = append(errs, d.Free())
		}
	}
	if p.s != 0 {
		errs = append(errs, p.s.Close())
	}
	if p.mod != 0 {
		errs = append(errs, p.mod.Close())
	}
	if p.sess != nil {
		errs = append(errs, p.sess.Close())
	}
	if p.tab != nil {
		errs = append(errs, p.tab.Close())
	}
	return errors.Join(errs...)
}

// run launches the named kernel with one CTA and waits up to 10s. A
// kernel with an LSA barrier waits for every peer, so callers first
// pass a host barrier: a peer that failed earlier then fails the
// barrier instead of leaving this rank spinning on device.
func (p *lsaRank) run(name string, args ...unsafe.Pointer) error {
	fn, err := p.mod.Function(name)
	if err != nil {
		return err
	}
	if err := fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: lsaThreads, Y: 1, Z: 1}, 0, p.s, args); err != nil {
		return fmt.Errorf("launch %s: %w", name, err)
	}
	runtime.KeepAlive(args)
	if err := waitStream(p.s, 10*time.Second); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// teamABI checks that libnccl applies Team.Stride to a team passed by
// value from Go, and that a kernel reads all 12 bytes of a by-value
// ncclTeam parameter. Stride 7 on a nonzero rank makes a dropped or
// misplaced third word change both results.
func (p *lsaRank) teamABI() error {
	team := nccl.Team{NRanks: 4, Rank: 1, Stride: 7}
	got, err := p.comm.TeamRankToWorld(team, 3)
	if err != nil {
		return fmt.Errorf("TeamRankToWorld: %w", err)
	}
	if want := p.tab.Props.Rank + (3-team.Rank)*team.Stride; got != want {
		return fmt.Errorf("TeamRankToWorld(%+v, 3) = %d, want %d", team, got, want)
	}
	dOut, err := devCopy(make([]byte, 4*8))
	if err != nil {
		return err
	}
	defer dOut.Free()
	team = nccl.Team{NRanks: 3, Rank: 2, Stride: 7}
	if err := p.run("team_abi", unsafe.Pointer(&team), unsafe.Pointer(&dOut)); err != nil {
		return err
	}
	var out [4]uint64
	if err := dOut.CopyToHostPtr(unsafe.Pointer(&out[0]), uint(len(out)*8)); err != nil {
		return err
	}
	if want := [4]uint64{12, 3, 2, 7}; out != want {
		return fmt.Errorf("team_abi read sizeof, nRanks, rank, stride = %v, want %v", out, want)
	}
	return nil
}

func (p *lsaRank) allReduce() error {
	size, me := int(p.sess.Lsa.NRanks), int(p.sess.Lsa.Rank)
	in := allReduceInput(me)
	src, dst := p.tab.Windows[0], p.tab.Windows[1]
	if err := src.Base.CopyFromHostPtr(unsafe.Pointer(&in[0]), uint(4*len(in))); err != nil {
		return err
	}
	if err := dst.Base.MemsetD8(0, dst.Size); err != nil {
		return err
	}
	if err := driver.CtxSynchronize(); err != nil {
		return err
	}
	if err := hostBarrier(p.testRank, 30*time.Second); err != nil {
		return err
	}
	bar, barIdx, srcWin, dstWin, n := p.sess.LsaBarrier, int32(0), int32(0), int32(1), int32(lsaElems)
	err := p.run("lsa_allreduce_f32", unsafe.Pointer(&p.dComm), unsafe.Pointer(&bar), unsafe.Pointer(&p.dTab),
		unsafe.Pointer(&barIdx), unsafe.Pointer(&srcWin), unsafe.Pointer(&dstWin), unsafe.Pointer(&n))
	if err != nil {
		return err
	}
	out := make([]float32, lsaElems)
	if err := dst.Base.CopyToHostPtr(unsafe.Pointer(&out[0]), uint(4*len(out))); err != nil {
		return err
	}
	want := allReduceWant(size)
	for i := range want {
		if out[i] != want[i] {
			return fmt.Errorf("LSA rank %d of %d: sum[%d] = %v, want %v", me, size, i, out[i], want[i])
		}
	}
	return nil
}

func (p *lsaRank) slotExchange() error {
	size, me := int(p.sess.Lsa.NRanks), int(p.sess.Lsa.Rank)
	w := p.tab.Windows[0]
	if err := w.Base.MemsetD8(0, w.Size); err != nil {
		return err
	}
	dOut, err := devCopy(make([]byte, 4*size*lsaSlots))
	if err != nil {
		return err
	}
	defer dOut.Free()
	if err := driver.CtxSynchronize(); err != nil {
		return err
	}
	// Without this, a peer can write into our window before we zero it.
	if err := hostBarrier(p.testRank, 30*time.Second); err != nil {
		return err
	}
	bar, barIdx, winIdx, seed := p.sess.LsaBarrier, int32(1), int32(0), uint32(0xA5A50000)
	err = p.run("lsa_slot_exchange_u32", unsafe.Pointer(&p.dComm), unsafe.Pointer(&bar), unsafe.Pointer(&p.dTab),
		unsafe.Pointer(&barIdx), unsafe.Pointer(&winIdx), unsafe.Pointer(&seed), unsafe.Pointer(&dOut))
	if err != nil {
		return err
	}
	got := make([]uint32, size*lsaSlots)
	if err := dOut.CopyToHostPtr(unsafe.Pointer(&got[0]), uint(4*len(got))); err != nil {
		return err
	}
	if err := checkSlots(got, size, me, seed); err != nil {
		return fmt.Errorf("LSA rank %d of %d: %w", me, size, err)
	}
	return nil
}

// lla2aExchange runs slotExchange's exchange through an ncclLLA2ASession.
// A recv of a slot no peer sent to does not return, so a routing error
// shows as a timeout.
func (p *lsaRank) lla2aExchange(seed uint32) error {
	size, me := int(p.sess.Lsa.NRanks), int(p.sess.Lsa.Rank)
	dOut, err := devCopy(make([]byte, 4*size*lsaSlots))
	if err != nil {
		return err
	}
	defer dOut.Free()
	if err := hostBarrier(p.testRank, 30*time.Second); err != nil {
		return err
	}
	h, maxElts := p.sess.LLA2A, p.maxElts
	err = p.run("lla2a_exchange_u32", unsafe.Pointer(&p.dComm), unsafe.Pointer(&h), unsafe.Pointer(&p.dTab),
		unsafe.Pointer(&maxElts), unsafe.Pointer(&seed), unsafe.Pointer(&dOut))
	if err != nil {
		return err
	}
	got := make([]uint32, size*lsaSlots)
	if err := dOut.CopyToHostPtr(unsafe.Pointer(&got[0]), uint(4*len(got))); err != nil {
		return err
	}
	if err := checkSlots(got, size, me, seed); err != nil {
		return fmt.Errorf("LSA rank %d of %d: %w", me, size, err)
	}
	return nil
}
