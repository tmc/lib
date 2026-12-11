package ncclx

import (
	"os"
	"strings"
	"testing"
)

// probeSource calls the device API through nccldev.h. Its kernels are the
// subject of the native tests.
const probeSource = `#include "nccldev.h"

// probe writes the device communicator's rank and size, the LSA barrier
// session size, sizeof(ncclDevComm) and, through ncclGetPeerPointerTeam,
// the address of LSA rank 0's window to out. If sync is nonzero, the
// block first initializes and syncs LSA barrier blockIdx.x.
extern "C" __global__ void probe(const ncclDevComm* comm, ncclTeam team, ncclLsaBarrierHandle bar,
		ncclWindow_t win, int sync, unsigned long long* out) {
	if (sync) {
		ncclCoopAny coop;
		ncclCoopAnyInitCta(&coop);
		alignas(ncclLsaBarrierSession_C) char buf[sizeof(ncclLsaBarrierSession_C)];
		ncclLsaBarrierSession_C* s = reinterpret_cast<ncclLsaBarrierSession_C*>(buf);
		ncclLsaBarrierSessionInit(s, coop, *comm, team, bar, blockIdx.x);
		ncclLsaBarrierSessionSync(s, coop, cuda::memory_order_relaxed);
	}
	if (threadIdx.x == 0) {
#ifdef PROBE_NO_NCCL
		out[0] = 0;
		out[1] = 1;
#else
		out[0] = (unsigned long long)ncclDevComm_Rank(comm);
		out[1] = (unsigned long long)ncclDevComm_NRanks(comm);
#endif
		out[2] = ncclLsaBarrierSession_C_size();
		out[3] = sizeof(ncclDevComm);
		out[4] = (unsigned long long)ncclGetPeerPointerTeam(win, 0, team, 0);
	}
}
`

// ginProbeSource exercises the GIN device session API (ncclGin_C_init,
// ncclGinPut, ncclGinSignal, ncclGinWaitSignal, ncclGinFlush), the GIN and
// hybrid barrier session APIs (ncclGinBarrierSession_C_size,
// ncclBarrierSession_C_size, ncclGinBarrierSessionInitAllContexts,
// ncclGinBarrierSessionSync), and the device team/pointer helpers in core.h
// (ncclTeamWorld, ncclTeamLsa, ncclTeamRail, ncclGetLocalPointer).
const ginProbeSource = `#include "nccldev.h"

extern "C" __global__ void gin_probe(const ncclDevComm* comm, ncclWindow_t win,
		const nccldevTable* tab, const nccldevGinDesc* gdesc,
		int callGin, unsigned long long* out) {
	ncclCoopAny coop;
	ncclCoopAnyInitCta(&coop);
	if (callGin) {
		alignas(ncclGin_C) char gbuf[sizeof(ncclGin_C)];
		ncclGin_C* gin = reinterpret_cast<ncclGin_C*>(gbuf);
		ncclGin_C_init(gin, 0x3c, *comm, 0);
		ncclTeam world = ncclTeamWorld(*comm);
		ncclGinPut(gin, world, 0, win, 0, win, 0, 8, false, 0, ncclGinSignalOp_t(0), 0,
			false, 0, coop, false, nullptr,
			cuda::thread_scope_device, cuda::thread_scope_device);
		ncclGinSignal(gin, world, 0, true, 0, ncclGinSignalOp_t(0), 1, coop, false, nullptr,
			cuda::thread_scope_device, cuda::thread_scope_device);
		ncclGinWaitSignal(gin, coop, 0, 1, 64, cuda::memory_order_acquire);
		ncclGinFlush(gin, coop, cuda::memory_order_acq_rel);

		alignas(ncclGinBarrierSession_C) char bbuf[sizeof(ncclGinBarrierSession_C)];
		ncclGinBarrierSession_C* gbar = reinterpret_cast<ncclGinBarrierSession_C*>(bbuf);
		ncclGinBarrierSessionInitAllContexts(gbar, coop, *comm, world,
			ncclDevComm_WorldGinBarrier(comm), blockIdx.x);
		ncclGinBarrierSessionSync(gbar, coop, cuda::memory_order_acq_rel);
	}
	if (threadIdx.x == 0) {
		ncclTeam world = ncclTeamWorld(*comm);
		ncclTeam lsa = ncclTeamLsa(*comm);
		ncclTeam rail = ncclTeamRail(*comm);
#ifdef PROBE_NO_NCCL
		out[0] = 0;
		out[1] = 0;
#else
		out[0] = ncclGinBarrierSession_C_size();
		out[1] = ncclBarrierSession_C_size();
#endif
		out[2] = (unsigned long long)world.nRanks;
		out[3] = (unsigned long long)lsa.nRanks;
		out[4] = (unsigned long long)rail.nRanks;
		out[5] = (unsigned long long)ncclGetLocalPointer(win, 0);
		out[6] = (unsigned long long)ncclDevComm_WorldGinBarrier(comm).signal0;
		out[7] = (unsigned long long)ncclDevComm_RailGinBarrier(comm).signal0;
		out[8] = tab ? nccldevWindowSize(tab, gdesc ? (int)gdesc->windowIndex : 0) : 0;
		out[9] = gdesc ? (unsigned long long)gdesc->magic : 0;
	}
}
`

// TestLinkDeviceLibrary compiles probeSource and ginProbeSource with NVRTC
// and links them with libnccl_device.ltoir, and checks that the same sources
// without the library are refused. It needs no GPU; set NCCLDEV_LINK_TEST=1
// or NCCLDEV_NATIVE_TEST=1.
func TestLinkDeviceLibrary(t *testing.T) {
	if os.Getenv("NCCLDEV_LINK_TEST") != "1" && os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_LINK_TEST=1 to compile and link against the NCCL device library")
	}
	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	arch := os.Getenv("NCCLDEV_LINK_ARCH")
	if arch == "" {
		arch = "sm_90a"
	}
	for _, tcCase := range []struct {
		name string
		src  string
	}{
		{"lsa_probe", probeSource},
		{"gin_probe", ginProbeSource},
	} {
		cubin, err := tc.CompileAndLink(tcCase.src, arch)
		if err != nil {
			t.Fatalf("%s: %v", tcCase.name, err)
		}
		t.Logf("%s: linked %d-byte cubin (%s)", tcCase.name, len(cubin), arch)
		alone := tc
		alone.LTOIR = ""
		_, err = alone.CompileAndLink(tcCase.src, arch)
		if err == nil || !strings.Contains(err.Error(), "Unresolved extern function") {
			t.Fatalf("%s without the device library: %v, want unresolved extern function", tcCase.name, err)
		}
		t.Logf("%s without the device library: %v", tcCase.name, firstLine(err.Error()))
	}
}
