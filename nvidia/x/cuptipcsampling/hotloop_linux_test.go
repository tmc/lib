//go:build linux

package cuptipcsampling_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cupticallback"
	"github.com/tmc/lib/nvidia/x/cuptipcsampling"
	"github.com/tmc/lib/nvidia/x/elfinspect"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// hotLoopEnv gates the hot-loop positive control.
const hotLoopEnv = "CUPTI_PC_HOTLOOP_TEST"

const (
	hotLoopKernel = "pc_hot_loop"
	hotLoopGrid   = 48
	hotLoopBlock  = 128
	hotLoopIters  = 1 << 23
	hotLoopPeriod = 20
)

// hotLoopSource is one kernel that spends its whole run in one loop of
// dependent FMAs, so every warp is in that loop whenever it is sampled.
const hotLoopSource = `
extern "C" __global__ void pc_hot_loop(const float *__restrict__ in,
                                       float *__restrict__ out, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = in[i];
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      x = __fmaf_rn(x, 1.0000001f, 1e-7f);
    }
  }
  out[i] = x;
}
`

// A hotLoopArm is one sampled launch of the hot loop.
type hotLoopArm struct {
	Iters  int32   `json:"iters"`
	Period uint32  `json:"period"`
	Secs   float64 `json:"seconds"`

	Total   uint64 `json:"total_samples"`
	Dropped uint64 `json:"dropped_samples"`
	NonUser uint64 `json:"non_user_samples"`
	Full    uint64 `json:"hardware_buffer_full"`

	PCRecords   int    `json:"pc_records"`
	DistinctPCs int    `json:"distinct_pcs"`
	Named       uint64 `json:"samples_in_hot_loop"` // samples on PCs named hotLoopKernel
	Other       uint64 `json:"samples_elsewhere"`   // samples on PCs with any other name
	BadOffset   int    `json:"pcs_outside_function"`
	MaxOffset   uint64 `json:"max_pc_offset"`

	// ImpliedHz is the clock rate at which every warp sampled once per
	// period would give Named samples in Secs.
	ImpliedHz float64 `json:"implied_hz"`

	Err string `json:"error,omitempty"`
	err error
}

// hotLoopReport is the run state and results of one hot-loop control.
type hotLoopReport struct {
	CUPTIVersion  uint32            `json:"cupti_version"`
	DriverVersion int               `json:"driver_version"`
	NVRTCVersion  string            `json:"nvrtc_version"`
	Libraries     map[string]string `json:"libraries"`
	Arch          string            `json:"arch"`
	Load          string            `json:"load"`
	FunctionBytes uint64            `json:"function_bytes"` // 0 when unknown
	Warps         int               `json:"warps"`
	Arms          []hotLoopArm      `json:"arms"`
}

// TestNativeHotLoopUserPCs is the positive control for a CUPTI and driver
// pairing: a kernel that does nothing but one loop must come back as user
// samples on PCs inside that kernel, in an amount that follows the sampling
// period and the run time.
//
// It samples three launches: the base, twice the iterations, and twice the
// period. Samples are taken per warp once per period, so the second must
// hold about twice the base's samples and the third about half. A capture
// that reports samples but no user PCs fails here, whatever its totals.
func TestNativeHotLoopUserPCs(t *testing.T) { testHotLoopUserPCs(t, nvrtcx.OutputCUBIN) }

// TestNativeHotLoopUserPCsPTX is [TestNativeHotLoopUserPCs] with the module
// loaded as PTX, so the code CUPTI must attribute samples to is the code the
// driver's JIT produced, not an image the test handed over. Run it in its
// own process: it loads a module, and the package documentation says why
// that must precede the first sampling configuration.
func TestNativeHotLoopUserPCsPTX(t *testing.T) { testHotLoopUserPCs(t, nvrtcx.OutputPTX) }

func testHotLoopUserPCs(t *testing.T, load nvrtcx.OutputKind) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	report, err := runHotLoop(load, []hotLoopArm{
		{Iters: hotLoopIters, Period: hotLoopPeriod},
		{Iters: 2 * hotLoopIters, Period: hotLoopPeriod},
		{Iters: hotLoopIters, Period: hotLoopPeriod + 1},
	}, hotLoopHooks{})
	if data, jerr := json.Marshal(report); jerr == nil {
		t.Logf("hot loop report: %s", data)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Arms) != 3 {
		t.Fatalf("%d arms ran, want 3", len(report.Arms))
	}
	for i, a := range report.Arms {
		if a.Dropped != 0 || a.Full != 0 {
			t.Errorf("arm %d: dropped %d samples, hardware buffer full %d; the counts below are not a rate", i, a.Dropped, a.Full)
		}
		if a.Named == 0 || a.PCRecords == 0 {
			t.Errorf("arm %d: no user PCs in %s: total=%d non-user=%d dropped=%d pc records=%d", i, hotLoopKernel, a.Total, a.NonUser, a.Dropped, a.PCRecords)
			continue
		}
		if user := a.Named + a.Other; a.Other*100 > user {
			t.Errorf("arm %d: %d of %d user samples are outside %s", i, a.Other, user, hotLoopKernel)
		}
		if a.BadOffset != 0 {
			t.Errorf("arm %d: %d PCs lie outside the %d-byte function (max offset %#x)", i, a.BadOffset, report.FunctionBytes, a.MaxOffset)
		}
		if a.NonUser*10 > a.Total {
			t.Errorf("arm %d: %d of %d samples are non-user, with nothing but %s running", i, a.NonUser, a.Total, hotLoopKernel)
		}
		// A GPU core clock is of order 1 GHz. This bound is two decades
		// wide: it catches a count that is not a per-warp, per-period
		// sample, not a few percent of error.
		if a.ImpliedHz < 1e8 || a.ImpliedHz > 1e10 {
			t.Errorf("arm %d: %d samples in %.3fs over %d warps at 2^%d cycles implies a %.3g Hz clock", i, a.Named, a.Secs, report.Warps, a.Period, a.ImpliedHz)
		}
	}
	if t.Failed() {
		return
	}
	base, long, sparse := report.Arms[0], report.Arms[1], report.Arms[2]
	if r := float64(long.Named) / float64(base.Named); r < 1.7 || r > 2.3 {
		t.Errorf("doubling iterations scaled samples by %.3f (%d to %d), want about 2", r, base.Named, long.Named)
	}
	if r := float64(sparse.Named) / float64(base.Named); r < 0.42 || r > 0.58 {
		t.Errorf("doubling the period scaled samples by %.3f (%d to %d), want about 0.5", r, base.Named, sparse.Named)
	}
}

// TestNativeHotLoopShortPeriod samples the hot loop at 2^10 cycles, the
// period at which a peer lane's capture came back with no samples and 41
// dropped. A short period may lose samples; it must not lose them quietly.
// An arm passes if it reports loss as an error from Read or Close, or if it
// reports none and its samples add up: every sample is a user sample on a
// PC record or is counted non-user.
func TestNativeHotLoopShortPeriod(t *testing.T) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	report, _ := runHotLoop(nvrtcx.OutputCUBIN, []hotLoopArm{
		{Iters: 1 << 13, Period: 10},
		{Iters: 1 << 20, Period: 10},
	}, hotLoopHooks{})
	if data, jerr := json.Marshal(report); jerr == nil {
		t.Logf("hot loop report: %s", data)
	}
	if len(report.Arms) != 2 {
		t.Fatalf("%d arms ran, want 2", len(report.Arms))
	}
	for i, a := range report.Arms {
		lost := a.Dropped != 0 || a.Full != 0
		switch {
		case a.err != nil && lost:
			t.Logf("arm %d: loss reported: %v", i, a.err)
		case a.err != nil:
			t.Errorf("arm %d: %v", i, a.err)
		case lost:
			t.Errorf("arm %d: dropped %d samples, hardware buffer full %d, and no error", i, a.Dropped, a.Full)
		case a.Named == 0:
			t.Errorf("arm %d: no user PCs in %s: total=%d non-user=%d pc records=%d", i, hotLoopKernel, a.Total, a.NonUser, a.PCRecords)
		case a.Named+a.Other+a.NonUser != a.Total:
			t.Errorf("arm %d: %d user samples and %d non-user do not add up to %d", i, a.Named+a.Other, a.NonUser, a.Total)
		}
	}
}

// TestNativeHotLoopWithSubscriber samples the hot loop while a CUPTI
// callback subscription with the resource domain enabled is open, from
// before the module loads until after the session closes. A peer lane's
// test held such a subscription, to keep the module the driver loaded,
// when its capture came back with every sample non-user. Of the domain's
// callbacks, the module-profiled one alone has that effect.
//
// The subscriber tests record what CUPTI 13.4 and 13.5 do on a GB10, so a
// release that changes it is noticed: a module loaded with that callback
// enabled, or launched with it enabled before PC sampling is first enabled
// on the context, must come back with samples, no PC record and
// [cuptipcsampling.ErrNoUserPCs], and any other arrangement must be
// attributed. They subscribe to CUPTI directly, which the package does not
// see; [TestNativeHotLoopRefusesProfiledModule] and the tests after it hold
// the subscription through cupticallback. Run each in its own process.
func TestNativeHotLoopWithSubscriber(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, unattributed: true})
}

// TestNativeHotLoopWithIdleSubscriber is [TestNativeHotLoopWithSubscriber]
// with no callback domain enabled on the subscription.
func TestNativeHotLoopWithIdleSubscriber(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{})
}

// TestNativeHotLoopAfterSubscriber is [TestNativeHotLoopWithSubscriber]
// with the subscription closed once the module has loaded, before sampling
// is configured.
func TestNativeHotLoopAfterSubscriber(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, closeAfterLoad: true, unattributed: true})
}

// TestNativeHotLoopBeforeSubscriber is [TestNativeHotLoopWithSubscriber]
// with the subscription opened only once the module has loaded.
func TestNativeHotLoopBeforeSubscriber(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, openAfterLoad: true})
}

// TestNativeHotLoopSubscriberAfterContext is
// [TestNativeHotLoopWithSubscriber] with the subscription opened after the
// context is retained and before the module loads.
func TestNativeHotLoopSubscriberAfterContext(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, openAfterContext: true, unattributed: true})
}

// TestNativeHotLoopWithModuleCallback is [TestNativeHotLoopWithSubscriber]
// with the module-loaded callback enabled alone, not the whole resource
// domain.
func TestNativeHotLoopWithModuleCallback(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{callbacks: []uint32{uint32(cupti.CbidResourceModuleLoaded)}})
}

// TestNativeHotLoopWithModuleProfiledCallback is
// [TestNativeHotLoopWithSubscriber] with the module-profiled callback
// enabled alone.
func TestNativeHotLoopWithModuleProfiledCallback(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{callbacks: []uint32{uint32(cupti.CbidResourceModuleProfiled)}, unattributed: true})
}

// TestNativeHotLoopSubscriberClosedBeforeLaunch is
// [TestNativeHotLoopWithSubscriber] with the subscription closed once the
// module has loaded and before its first launch: the load alone is enough,
// and CUPTI need never deliver the module-profiled callback.
func TestNativeHotLoopSubscriberClosedBeforeLaunch(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, closeBeforeRun: true, unattributed: true})
}

// TestNativeHotLoopLaunchUnderSubscriber is
// [TestNativeHotLoopBeforeSubscriber] with one launch between opening the
// subscription and the first CUPTI sampling call. The module loaded with no
// subscription and is unattributed all the same.
func TestNativeHotLoopLaunchUnderSubscriber(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, openAfterLoad: true, launchAfterOpen: true, unattributed: true})
}

// TestNativeHotLoopSubscriberBetweenSessions is
// [TestNativeHotLoopBeforeSubscriber] with a second sampling session and an
// unsampled launch between the two. A launch under the subscription does no
// harm once the module has first been launched with sampling enabled.
func TestNativeHotLoopSubscriberBetweenSessions(t *testing.T) {
	testHotLoopSubscriber(t, subscriber{resource: true, openAfterLoad: true, sessions: 2, launchBetween: true})
}

// hotLoopCallbacksEnv names the resource callback ids, separated by
// commas, that [TestNativeHotLoopWithResourceCallbacks] enables.
const hotLoopCallbacksEnv = "CUPTI_PC_HOTLOOP_CBIDS"

// TestNativeHotLoopWithResourceCallbacks is
// [TestNativeHotLoopWithSubscriber] with only the resource callbacks named
// in CUPTI_PC_HOTLOOP_CBIDS enabled, to find which of them it takes. It
// expects the samples unattributed exactly when the module-profiled
// callback is among them.
func TestNativeHotLoopWithResourceCallbacks(t *testing.T) {
	var ids []uint32
	for _, f := range strings.Split(os.Getenv(hotLoopCallbacksEnv), ",") {
		if f == "" {
			continue
		}
		id, err := strconv.ParseUint(f, 10, 32)
		if err != nil {
			t.Fatalf("%s: %v", hotLoopCallbacksEnv, err)
		}
		ids = append(ids, uint32(id))
	}
	if len(ids) == 0 {
		t.Skipf("%s names no resource callback ids", hotLoopCallbacksEnv)
	}
	testHotLoopSubscriber(t, subscriber{callbacks: ids, unattributed: slices.Contains(ids, uint32(cupti.CbidResourceModuleProfiled))})
}

// A subscriber says how a test holds its CUPTI callback subscription, and
// what the test expects of the samples.
type subscriber struct {
	resource         bool     // enable the resource callback domain
	callbacks        []uint32 // enable these resource callbacks alone
	openAfterContext bool     // subscribe after the context is retained, not before
	openAfterLoad    bool     // subscribe after the module loads, not before
	closeAfterLoad   bool     // unsubscribe after the module loads, before sampling
	closeBeforeRun   bool     // unsubscribe after the module loads, before its first launch
	launchAfterOpen  bool     // with openAfterLoad, launch once more before sampling
	launchBetween    bool     // launch once, unsampled, between sessions
	sessions         int      // sampled sessions in a row, 1 if zero
	unattributed     bool     // expect samples, no PC record and ErrNoUserPCs
}

// The callback of the subscriber tests counts the module loads it is told
// of. purego never frees a callback, so the tests share one.
var (
	subscriberModules  atomic.Int64
	subscriberCallback = sync.OnceValue(func() uintptr {
		return purego.NewCallback(func(_ uintptr, domain cupti.CallbackDomain, cbid uint32, _ unsafe.Pointer) {
			if domain == cupti.CbDomainResource && cbid == uint32(cupti.CbidResourceModuleLoaded) {
				subscriberModules.Add(1)
			}
		})
	})
)

func testHotLoopSubscriber(t *testing.T, mode subscriber) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	subscriberModules.Store(0)
	var sub cupti.Subscriber
	subscribe := func() error {
		var err error
		if sub, err = cupti.Subscribe(subscriberCallback(), 0); err != nil {
			return fmt.Errorf("subscribe: %w", err)
		}
		if mode.resource {
			if err := sub.EnableDomain(1, cupti.CbDomainResource); err != nil {
				return fmt.Errorf("enable resource domain: %w", err)
			}
		}
		for _, id := range mode.callbacks {
			if err := sub.EnableCallback(1, cupti.CbDomainResource, id); err != nil {
				return fmt.Errorf("enable resource callback %d: %w", id, err)
			}
		}
		return nil
	}
	unsubscribe := func() error {
		if sub == 0 {
			return nil
		}
		s := sub
		sub = 0
		return s.Unsubscribe()
	}
	defer func() {
		if err := unsubscribe(); err != nil {
			t.Error(err)
		}
	}()
	if !mode.openAfterContext && !mode.openAfterLoad {
		if err := subscribe(); err != nil {
			t.Fatal(err)
		}
	}
	arms := make([]hotLoopArm, max(mode.sessions, 1))
	for i := range arms {
		arms[i] = hotLoopArm{Iters: hotLoopIters, Period: hotLoopPeriod}
	}
	report, err := runHotLoop(nvrtcx.OutputCUBIN, arms, hotLoopHooks{
		between: mode.launchBetween,
		context: func() error {
			if mode.openAfterContext {
				return subscribe()
			}
			return nil
		},
		module: func(driver.Context) error {
			if mode.closeBeforeRun {
				return unsubscribe()
			}
			return nil
		},
		loaded: func(launch func() error) error {
			if mode.openAfterLoad {
				if err := subscribe(); err != nil || !mode.launchAfterOpen {
					return err
				}
				return launch()
			}
			if mode.closeAfterLoad {
				return unsubscribe()
			}
			return nil
		},
	})
	if data, jerr := json.Marshal(report); jerr == nil {
		t.Logf("hot loop report with subscriber %+v, open while sampling %v, that saw %d module loads: %s", mode, sub != 0, subscriberModules.Load(), data)
	}
	if len(report.Arms) != len(arms) {
		t.Fatalf("%d of %d arms ran: %v", len(report.Arms), len(arms), err)
	}
	if (mode.resource || slices.Contains(mode.callbacks, uint32(cupti.CbidResourceModuleLoaded))) && !mode.openAfterLoad && subscriberModules.Load() == 0 {
		t.Error("the subscriber saw no module load")
	}
	for i, a := range report.Arms {
		if a.Total == 0 || a.Dropped != 0 || a.Full != 0 {
			t.Fatalf("session %d: total=%d dropped=%d hardware buffer full=%d: %v", i, a.Total, a.Dropped, a.Full, a.err)
		}
		if mode.unattributed {
			if !errors.Is(a.err, cuptipcsampling.ErrNoUserPCs) || a.PCRecords != 0 || a.NonUser != a.Total {
				t.Fatalf("session %d: total=%d non-user=%d pc records=%d err=%v; want every sample non-user, no PC record and ErrNoUserPCs: CUPTI now attributes a module loaded or first launched with the module-profiled callback enabled, or stopped saying so",
					i, a.Total, a.NonUser, a.PCRecords, a.err)
			}
			continue
		}
		if a.err != nil {
			t.Fatalf("session %d: %v", i, a.err)
		}
		if a.Named == 0 || a.NonUser*10 > a.Total {
			t.Fatalf("session %d: total=%d non-user=%d samples in %s=%d pc records=%d; want the samples attributed", i, a.Total, a.NonUser, hotLoopKernel, a.Named, a.PCRecords)
		}
	}
}

// TestNativeHotLoopRefusesProfiledModule holds the subscription the way a
// caller of this module would, through cupticallback with the resource
// domain enabled, and loads the module under it. Start must then refuse the
// context with [cuptipcsampling.ErrModuleProfiled] instead of sampling it.
func TestNativeHotLoopRefusesProfiledModule(t *testing.T) {
	testHotLoopCallback(t, callbackSubscriber{resource: true, refused: true})
}

// TestNativeHotLoopAcceptsLateSubscriber subscribes through cupticallback
// only once the module has loaded and run, enables the resource domain and
// samples twice. CUPTI delivers a module-profiled callback for each sampled
// launch, and the samples are attributed all the same: Close must not
// report the first session, and Start must accept the second.
func TestNativeHotLoopAcceptsLateSubscriber(t *testing.T) {
	testHotLoopCallback(t, callbackSubscriber{resource: true, afterLoad: true, sessions: 2})
}

// TestNativeHotLoopReportsProfiledLaunch is
// [TestNativeHotLoopAcceptsLateSubscriber] with one launch between enabling
// the domain and Start. No module loaded under the subscription, so Start
// cannot refuse the context, and Close reports the capture with
// [cuptipcsampling.ErrNoUserPCs].
func TestNativeHotLoopReportsProfiledLaunch(t *testing.T) {
	testHotLoopCallback(t, callbackSubscriber{resource: true, afterLoad: true, launch: true, unattributed: true})
}

// TestNativeHotLoopReportsProfiledCallbackAlone enables the module-profiled
// callback alone before the module loads. The subscription is then told of
// no module load, so Start cannot refuse the context, and Close reports the
// capture with [cuptipcsampling.ErrNoUserPCs].
func TestNativeHotLoopReportsProfiledCallbackAlone(t *testing.T) {
	testHotLoopCallback(t, callbackSubscriber{callbacks: []uint32{uint32(cupti.CbidResourceModuleProfiled)}, unattributed: true})
}

// TestNativeHotLoopForgetsUnloadedModule runs
// [TestNativeHotLoopRefusesProfiledModule] and then
// [TestNativeHotLoopAcceptsLateSubscriber] in one process. The primary
// context comes back with the handle it had, and the module refused under
// it has unloaded, so Start must accept the second. Its samples are
// unattributed all the same, as any module's are that loads after PC
// sampling was first configured in the process; see the package
// documentation.
func TestNativeHotLoopForgetsUnloadedModule(t *testing.T) {
	testHotLoopCallback(t, callbackSubscriber{resource: true, refused: true})
	testHotLoopCallback(t, callbackSubscriber{resource: true, afterLoad: true, sessions: 2, unattributed: true})
}

// A callbackSubscriber says how a test holds a subscription through
// cupticallback, and what the test expects of the capture.
type callbackSubscriber struct {
	resource     bool     // enable the resource callback domain
	callbacks    []uint32 // enable these resource callbacks alone
	afterLoad    bool     // subscribe after the module loads and runs
	launch       bool     // with afterLoad, launch once more before sampling
	sessions     int      // sampled sessions in a row, 1 if zero
	refused      bool     // expect Start to refuse with ErrModuleProfiled
	unattributed bool     // expect samples, no PC record and ErrNoUserPCs from Close
}

func testHotLoopCallback(t *testing.T, mode callbackSubscriber) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	var profiled, loads atomic.Int64
	var sub *cupticallback.Subscription
	subscribe := func() error {
		var err error
		sub, err = cupticallback.SubscribeFunc(func(evt *cupticallback.Event) {
			if evt.Domain != cupti.CbDomainResource {
				return
			}
			switch evt.ID {
			case uint32(cupti.CbidResourceModuleProfiled):
				profiled.Add(1)
			case uint32(cupti.CbidResourceModuleLoaded):
				loads.Add(1)
			}
		})
		if err != nil {
			return fmt.Errorf("subscribe: %w", err)
		}
		if mode.resource {
			if err := sub.EnableDomain(cupti.CbDomainResource, true); err != nil {
				return err
			}
		}
		for _, id := range mode.callbacks {
			if err := sub.EnableCallback(cupti.CbDomainResource, id, true); err != nil {
				return err
			}
		}
		return nil
	}
	defer func() {
		if err := sub.Unsubscribe(); err != nil {
			t.Error(err)
		}
	}()
	if !mode.afterLoad {
		if err := subscribe(); err != nil {
			t.Fatal(err)
		}
	}
	// What the handler had seen at each hook: a refusal must rest on the
	// module load, which precedes every launch.
	var profiledAtLoad, profiledAtStart int64
	arms := make([]hotLoopArm, max(mode.sessions, 1))
	for i := range arms {
		arms[i] = hotLoopArm{Iters: hotLoopIters, Period: hotLoopPeriod}
	}
	report, err := runHotLoop(nvrtcx.OutputCUBIN, arms, hotLoopHooks{
		module: func(driver.Context) error {
			profiledAtLoad = profiled.Load()
			return nil
		},
		loaded: func(launch func() error) error {
			if mode.afterLoad {
				if err := subscribe(); err != nil {
					return err
				}
				if mode.launch {
					if err := launch(); err != nil {
						return err
					}
				}
			}
			profiledAtStart = profiled.Load()
			return nil
		},
	})
	if data, jerr := json.Marshal(report); jerr == nil {
		t.Logf("hot loop report with cupticallback subscriber %+v, whose handler saw %d module loads and %d module-profiled callbacks, %d of them before the first launch and %d before Start: %s",
			mode, loads.Load(), profiled.Load(), profiledAtLoad, profiledAtStart, data)
	}
	if len(report.Arms) != len(arms) {
		t.Fatalf("%d of %d arms ran: %v", len(report.Arms), len(arms), err)
	}
	if profiledAtLoad != 0 {
		t.Errorf("the handler saw %d module-profiled callbacks before the first launch, want 0: CUPTI now delivers it as a module loads", profiledAtLoad)
	}
	if launched := !mode.afterLoad || mode.launch; launched != (profiledAtStart != 0) {
		t.Errorf("the handler saw %d module-profiled callbacks before Start, with a launch under the subscription %v: CUPTI no longer delivers one per launch", profiledAtStart, launched)
	}
	if profiled.Load() == profiledAtStart && !mode.refused {
		t.Errorf("the handler saw no module-profiled callback for the sampled launches")
	}
	for i, a := range report.Arms {
		switch {
		case mode.refused:
			if !errors.Is(a.err, cuptipcsampling.ErrModuleProfiled) || a.Total != 0 {
				t.Fatalf("session %d: total=%d err=%v; want Start to refuse with ErrModuleProfiled", i, a.Total, a.err)
			}
		case mode.unattributed:
			if errors.Is(a.err, cuptipcsampling.ErrModuleProfiled) || !errors.Is(a.err, cuptipcsampling.ErrNoUserPCs) || a.Total == 0 || a.PCRecords != 0 || a.NonUser != a.Total {
				t.Fatalf("session %d: total=%d non-user=%d pc records=%d err=%v; want Start to accept, every sample non-user, no PC record and ErrNoUserPCs alone", i, a.Total, a.NonUser, a.PCRecords, a.err)
			}
		default:
			if a.err != nil {
				t.Errorf("session %d: %v", i, a.err)
			}
			if a.Total == 0 || a.Dropped != 0 || a.Full != 0 || a.Named == 0 || a.NonUser*10 > a.Total {
				t.Errorf("session %d: total=%d dropped=%d hardware buffer full=%d non-user=%d samples in %s=%d pc records=%d; want the samples attributed",
					i, a.Total, a.Dropped, a.Full, a.NonUser, hotLoopKernel, a.Named, a.PCRecords)
			}
		}
	}
}

// hotLoopHooks are optional calls runHotLoop makes: context once the
// primary context is retained, before the module is compiled and loaded;
// module once the module has loaded, before any launch; and loaded once the
// module has run, before the first CUPTI sampling call. The function given
// to loaded launches the kernel once more, unsampled.
type hotLoopHooks struct {
	context func() error
	module  func(driver.Context) error
	loaded  func(launch func() error) error
	between bool // launch once, unsampled, between arms
}

// runHotLoop samples one launch of the hot loop per arm. An arm's sampling
// error is recorded in the arm and does not stop the arms after it.
func runHotLoop(load nvrtcx.OutputKind, arms []hotLoopArm, hooks hotLoopHooks) (*hotLoopReport, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	report := &hotLoopReport{Load: map[nvrtcx.OutputKind]string{nvrtcx.OutputCUBIN: "cubin", nvrtcx.OutputPTX: "ptx"}[load], Warps: hotLoopGrid * hotLoopBlock / 32}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return report, fmt.Errorf("open device: %w", err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return report, err
	}
	report.Arch = fmt.Sprintf("sm_%d%d", major, minor)
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		return report, fmt.Errorf("retain primary context: %w", err)
	}
	defer cuCtx.Release()
	ctxHandle := driver.Context(cuCtx.Raw())
	if hooks.context != nil {
		if err := hooks.context(); err != nil {
			return report, err
		}
	}

	if report.DriverVersion, err = driver.DriverGetVersion(); err != nil {
		return report, err
	}
	if report.CUPTIVersion, err = cupti.GetVersion(); err != nil {
		return report, err
	}
	compiled, err := nvrtcx.Compile(hotLoopSource,
		nvrtcx.WithName("hotloop.cu"),
		nvrtcx.WithFlag("--gpu-architecture="+report.Arch),
		nvrtcx.WithNoCache())
	if err != nil {
		return report, fmt.Errorf("compile: %w", err)
	}
	if nmajor, nminor, err := nvrtc.Version(); err == nil {
		report.NVRTCVersion = fmt.Sprintf("%d.%d", nmajor, nminor)
	}
	// Only a CUBIN load runs the image whose symbol table is in hand; the
	// driver's JIT may lay PTX out differently, so its size stays unknown.
	if load == nvrtcx.OutputCUBIN {
		if report.FunctionBytes, err = cubinFunctionSize(compiled.CUBIN(), hotLoopKernel); err != nil {
			return report, err
		}
	}
	// Every module is loaded before sampling is first configured on the
	// context; see the package documentation.
	mod, _, err := compiled.LoadOwnedOutput(dev, load)
	if err != nil {
		return report, fmt.Errorf("load module: %w", err)
	}
	defer mod.Close()
	if hooks.module != nil {
		if err := hooks.module(ctxHandle); err != nil {
			return report, err
		}
	}
	fn, err := mod.Function(hotLoopKernel)
	if err != nil {
		return report, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return report, err
	}
	threads := hotLoopGrid * hotLoopBlock
	in, err := cudamem.Alloc[float32](dev, threads)
	if err != nil {
		return report, err
	}
	defer in.Free()
	out, err := cudamem.Alloc[float32](dev, threads)
	if err != nil {
		return report, err
	}
	defer out.Free()
	launch := func(iters int32) error {
		if err := cudalaunch.OwnedKernel(fn).Grid(hotLoopGrid, 1, 1).Block(hotLoopBlock, 1, 1).On(stream).Launch(in, out, iters); err != nil {
			return err
		}
		return stream.Synchronize(context.Background())
	}
	// One unsampled launch, so no sampled arm pays for first-launch setup.
	if err := launch(1); err != nil {
		return report, fmt.Errorf("warm launch: %w", err)
	}

	if hooks.loaded != nil {
		if err := hooks.loaded(func() error { return launch(1) }); err != nil {
			return report, err
		}
	}
	inv, err := readInventory(ctxHandle)
	// CUPTI opens libnvperf_host on first use, so the mapped files are read
	// only after a CUPTI call that needs it.
	report.Libraries = mappedLibraries("libcuda.so", "libcupti.so", "libnvperf_host.so", "libnvrtc.so")
	if err != nil {
		return report, fmt.Errorf("query stall reasons: %w", err)
	}
	var errs []error
	for i, arm := range arms {
		if i > 0 && hooks.between {
			if err := launch(1); err != nil {
				return report, fmt.Errorf("launch between arms: %w", err)
			}
		}
		arm.err = sampleHotLoop(ctxHandle, inv, &arm, report, launch)
		if arm.err != nil {
			arm.Err = arm.err.Error()
			errs = append(errs, fmt.Errorf("arm iters=%d period=%d: %w", arm.Iters, arm.Period, arm.err))
		}
		report.Arms = append(report.Arms, arm)
	}
	return report, errors.Join(errs...)
}

func sampleHotLoop(ctx driver.Context, inv cuptipcsampling.ReasonInventory, arm *hotLoopArm, report *hotLoopReport, launch func(int32) error) error {
	config := cuptipcsampling.Config{
		Period: arm.Period, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 1 << 12,
		MaxNames: 4096, MaxNameBytes: 256, MaxTotalNameBytes: 4096 * 256,
	}
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}
	session, err := cuptipcsampling.Start(ctx, config)
	if err != nil {
		if session != nil {
			err = errors.Join(err, session.Close())
		}
		return fmt.Errorf("start pc sampling: %w", err)
	}
	distinct := map[uint64]bool{}
	collect := func(b cuptipcsampling.Batch) {
		arm.Total += b.TotalSamples
		arm.Dropped += b.DroppedSamples
		arm.NonUser += b.NonUserSamples
		arm.Full += uint64(b.HardwareBufferFull)
		for _, pc := range b.PCs {
			arm.PCRecords++
			var n uint64
			for _, r := range pc.Reasons {
				// Each reason is reported twice, once as the warps stalled
				// for it and once as the subset that also did not issue.
				if name := inv.Lookup(r.Index); name != "" && !strings.HasSuffix(name, "_not_issued") {
					n += uint64(r.Samples)
				}
			}
			if pc.Name != hotLoopKernel {
				arm.Other += n
				continue
			}
			arm.Named += n
			distinct[pc.Offset] = true
			arm.MaxOffset = max(arm.MaxOffset, pc.Offset)
			if (report.FunctionBytes != 0 && pc.Offset >= report.FunctionBytes) || pc.Offset%4 != 0 {
				arm.BadOffset++
			}
		}
	}
	start := time.Now()
	workErr := launch(arm.Iters)
	arm.Secs = time.Since(start).Seconds()
	for workErr == nil {
		var b cuptipcsampling.Batch
		if b, workErr = session.Read(); workErr != nil {
			break
		}
		if b.Valid {
			collect(b)
		}
		if b.RemainingPCs == 0 {
			break
		}
	}
	closeErr := session.Close()
	if final, ok := session.Final(); ok && final.Valid {
		collect(final)
	}
	arm.DistinctPCs = len(distinct)
	if arm.Secs > 0 {
		arm.ImpliedHz = float64(arm.Named) * float64(uint64(1)<<arm.Period) / (float64(report.Warps) * arm.Secs)
	}
	return errors.Join(workErr, closeErr)
}

// cubinFunctionSize returns the size in bytes of a function symbol in a cubin.
func cubinFunctionSize(cubin []byte, name string) (uint64, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("parse cubin: %w", err)
	}
	syms, err := f.Symbols()
	if err != nil {
		return 0, fmt.Errorf("read cubin symbols: %w", err)
	}
	for _, s := range syms {
		if s.Name == name && elf.ST_TYPE(s.Info) == elf.STT_FUNC && s.Size > 0 {
			return s.Size, nil
		}
	}
	return 0, fmt.Errorf("cubin has no function symbol %s", name)
}

// mappedLibraries returns, for each library name prefix, the files this
// process has mapped whose base name starts with it.
func mappedLibraries(prefixes ...string) map[string]string {
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return nil
	}
	found := map[string]map[string]bool{}
	for _, line := range strings.Split(string(maps), "\n") {
		i := strings.IndexByte(line, '/')
		if i < 0 {
			continue
		}
		path := line[i:]
		base := path[strings.LastIndexByte(path, '/')+1:]
		for _, p := range prefixes {
			if strings.HasPrefix(base, p) {
				if found[p] == nil {
					found[p] = map[string]bool{}
				}
				found[p][path] = true
			}
		}
	}
	out := map[string]string{}
	for p, set := range found {
		paths := make([]string, 0, len(set))
		for path := range set {
			paths = append(paths, path)
		}
		sort.Strings(paths)
		out[p] = strings.Join(paths, " ")
	}
	return out
}

// TestNativeOtherContextIsUnsampled records what sampling one context says
// about work in another: nothing. It samples the primary context while the
// hot loop runs in a second context of the same process. On a GB10 with
// CUPTI 13.4 and 13.5 the phase counts no samples at all, user or non-user,
// and reports no error, so an empty capture is what sampling the wrong
// context looks like.
func TestNativeOtherContextIsUnsampled(t *testing.T) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer cuCtx.Release()
	ctxHandle := driver.Context(cuCtx.Raw())
	compiled, err := nvrtcx.Compile(hotLoopSource,
		nvrtcx.WithName("hotloop.cu"),
		nvrtcx.WithFlag(fmt.Sprintf("--gpu-architecture=sm_%d%d", major, minor)),
		nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	inv, err := readInventory(ctxHandle)
	if err != nil {
		t.Fatal(err)
	}
	config := cuptipcsampling.Config{
		Period: hotLoopPeriod, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 1 << 12,
		MaxNames: 4096, MaxNameBytes: 256, MaxTotalNameBytes: 4096 * 256,
	}
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}
	var secs float64
	report, err := cuptipcsampling.CapturePhase(context.Background(), ctxHandle,
		cuptipcsampling.PhaseConfig{Config: config, Limits: cuptipcsampling.PhaseLimits{MaxBatches: 64, DrainTimeout: 10 * time.Second}},
		func() error { return nil },
		func(context.Context) (err error) {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			// The new context is pushed onto this thread; Close destroys it
			// with its module and memory, and pops it.
			second, err := driver.CtxCreateV4(nil, 0, dev.Raw())
			if err != nil {
				return fmt.Errorf("create second context: %w", err)
			}
			defer func() { err = errors.Join(err, second.Close()) }()
			mod, err := driver.ModuleLoadData(compiled.CUBIN())
			if err != nil {
				return fmt.Errorf("load module in second context: %w", err)
			}
			fn, err := mod.Function(hotLoopKernel)
			if err != nil {
				return err
			}
			threads := hotLoopGrid * hotLoopBlock
			in, err := driver.MemAlloc[float32](threads)
			if err != nil {
				return err
			}
			out, err := driver.MemAlloc[float32](threads)
			if err != nil {
				return err
			}
			start := time.Now()
			if err := cudalaunch.Kernel(fn).Grid(hotLoopGrid, 1, 1).Block(hotLoopBlock, 1, 1).Launch(in, out, int32(2*hotLoopIters)); err != nil {
				return err
			}
			err = driver.CtxSynchronize()
			secs = time.Since(start).Seconds()
			return err
		})
	t.Logf("phase: hot loop ran %.3fs in a second context; total=%d non-user=%d dropped=%d pc records=%d batches=%d cupti=%d libraries=%v err=%v",
		secs, report.TotalSamples, report.NonUserSamples, report.DroppedSamples, report.PCRecords, report.BatchesDrained,
		report.Info.CUPTIVersion, mappedLibraries("libcuda.so", "libcupti.so", "libnvperf_host.so"), err)
	if secs == 0 {
		t.Fatalf("the hot loop did not run: %v", err)
	}
	if report.PCRecords != 0 {
		t.Fatalf("%d PC records attributed to a context that ran nothing", report.PCRecords)
	}
	if err != nil {
		// Samples with no PC records must not come back as a capture.
		if report.TotalSamples != 0 && errors.Is(err, cuptipcsampling.ErrNoUserPCs) {
			return
		}
		t.Fatal(err)
	}
	if report.TotalSamples != 0 {
		t.Fatalf("CapturePhase returned %d samples with no PC records and no error", report.TotalSamples)
	}
}

// tileLoopSource is a Tile IR kernel that spends its run in one loop of
// matrix multiply-accumulates. Every block computes the same product.
const tileLoopSource = `#include "cuda_tile.h"
using namespace cuda::tiles;
extern "C" __tile_global__ void pc_tile_loop(float* A, float* B, float* C) {
 constexpr int M = 16, N = 16, K = 4096, TM = 16, TN = 16, TK = 16;
 auto a = partition_view{tensor_span{assume_aligned<16>(A), extents{M, K}}, shape<TM, TK>{}};
 auto b = partition_view{tensor_span{assume_aligned<16>(B), extents{K, N}}, shape<TK, TN>{}};
 auto c = partition_view{tensor_span{assume_aligned<16>(C), extents{M, N}}, shape<TM, TN>{}};
 auto sum = full<tile<float, shape<TM, TN>>>(0.0f);
 for (auto k : irange(0, K / TK)) {
  sum = mma(a.load(0, k), b.load(k, 0), sum);
 }
 c.store(sum, 0, 0);
}`

// TestNativeTileIRKernel samples a kernel the driver compiled from Tile IR,
// on the context that runs it, and logs what CUPTI attributes to it. It
// fails if samples with no PC record come back as a capture, and if any
// error other than [cuptipcsampling.ErrNoUserPCs] does.
func TestNativeTileIRKernel(t *testing.T) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling, NVRTC 13.3 and a driver that loads Tile IR", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	const (
		kernel = "pc_tile_loop"
		grid   = 4096
		m, k   = 16, 4096
	)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer cuCtx.Release()
	ctxHandle := driver.Context(cuCtx.Raw())
	compiled, err := nvrtcx.Compile(tileLoopSource,
		nvrtcx.WithArch(int(major), int(minor)), nvrtcx.WithFlag("--std=c++20"),
		nvrtcx.WithOutput(nvrtcx.OutputTileIR), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatalf("compile Tile IR: %v", err)
	}
	mod, _, err := compiled.LoadOwnedOutput(dev, nvrtcx.OutputTileIR)
	if err != nil {
		t.Fatalf("load Tile IR: %v", err)
	}
	defer mod.Close()
	fn, err := mod.Function(kernel)
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	var bufs [3]cudamem.Slice[float32]
	for i, n := range []int{m * k, k * m, m * m} {
		if bufs[i], err = cudamem.Alloc[float32](dev, n); err != nil {
			t.Fatal(err)
		}
		defer bufs[i].Free()
	}
	launch := func(n int) (time.Duration, error) {
		start := time.Now()
		for i := 0; i < n; i++ {
			if err := cudalaunch.OwnedKernel(fn).Grid(grid, 1, 1).Block(1, 1, 1).On(stream).Launch(bufs[0], bufs[1], bufs[2]); err != nil {
				return 0, err
			}
		}
		err := stream.Synchronize(context.Background())
		return time.Since(start), err
	}
	if _, err := launch(1); err != nil {
		t.Fatalf("warm launch: %v", err)
	}
	one, err := launch(1)
	if err != nil {
		t.Fatal(err)
	}
	// About half a second of the kernel, in at most 2000 launches.
	launches := int(min(max(500*time.Millisecond/max(one, time.Microsecond), 1), 2000))

	inv, err := readInventory(ctxHandle)
	if err != nil {
		t.Fatal(err)
	}
	config := cuptipcsampling.Config{
		Period: 16, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 1 << 12,
		MaxNames: 4096, MaxNameBytes: 256, MaxTotalNameBytes: 4096 * 256,
	}
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}
	var ran time.Duration
	report, err := cuptipcsampling.CapturePhase(context.Background(), ctxHandle,
		cuptipcsampling.PhaseConfig{Config: config, Limits: cuptipcsampling.PhaseLimits{MaxBatches: 64, DrainTimeout: 10 * time.Second}},
		func() error { return nil },
		func(context.Context) (err error) {
			ran, err = launch(launches)
			return err
		})
	names := map[string]int{}
	for _, b := range report.Batches {
		for _, pc := range b.PCs {
			names[pc.Name]++
		}
	}
	t.Logf("phase: %d launches of %s (one takes %v) ran %v; total=%d non-user=%d dropped=%d pc records=%d by name=%v batches=%d cupti=%d driver=%d libcupti=%s libnvperf_host=%s libcuda=%v err=%v",
		launches, kernel, one, ran, report.TotalSamples, report.NonUserSamples, report.DroppedSamples, report.PCRecords, names, report.BatchesDrained,
		report.Info.CUPTIVersion, report.Info.DriverVersion, report.Info.CUPTILibrary, report.Info.NVPerfHostLibrary, mappedLibraries("libcuda.so"), err)
	if ran == 0 {
		t.Fatalf("the kernel did not run: %v", err)
	}
	if err != nil && !errors.Is(err, cuptipcsampling.ErrNoUserPCs) {
		t.Fatal(err)
	}
	if report.TotalSamples != 0 && report.PCRecords == 0 && err == nil {
		t.Fatalf("CapturePhase returned %d samples with no PC records and no error", report.TotalSamples)
	}
	if err != nil && report.PCRecords != 0 {
		t.Fatalf("%v, with %d PC records", err, report.PCRecords)
	}
}
