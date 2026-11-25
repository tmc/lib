package nativecontrol_test

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// apiCallbackRecord is one kind-16 record: a runtime or driver call as the
// callback API saw it under CUDAPROF_API_CALLBACKS=all.
type apiCallbackRecord struct {
	Kind        string `json:"kind"`
	Domain      string `json:"domain"`
	CBID        uint32 `json:"cbid"`
	Name        string `json:"name"`
	Correlation uint32 `json:"correlation"`
	TID         uint64 `json:"tid"`
	Start       uint64 `json:"start"`
	End         uint64 `json:"end"`
	Result      *int   `json:"result"`
	Agent       bool   `json:"agent"`
}

// apiActivity is one kept API activity record's cbid and correlation id.
type apiActivity struct {
	apiCBID
	Correlation uint32
}

type domainPair struct {
	Runtime uint64 `json:"runtime"`
	Driver  uint64 `json:"driver"`
}

// apiCallbacksTotals is the finalized record's api_callbacks.
type apiCallbacksTotals struct {
	Mode    string     `json:"mode"`
	App     domainPair `json:"app"`
	Agent   domainPair `json:"agent"`
	NoEnter uint64     `json:"no_enter"`
}

// enabledSet is what the stub says the agent enabled: domains whole, and
// [domain, cbid] pairs one by one.
type enabledSet struct {
	Domains []uint32    `json:"domains"`
	CBIDs   [][2]uint32 `json:"cbids"`
}

const (
	domainDriver   = 1
	domainRuntime  = 2
	domainResource = 3
)

// names is the set's cbids by the cupti package's names, sorted, so a
// difference reads as calls and not numbers.
func (s *enabledSet) names() []string {
	var out []string
	for _, p := range s.CBIDs {
		switch p[0] {
		case domainDriver:
			out = append(out, cbidName("driver", p[1]))
		case domainRuntime:
			out = append(out, cbidName("runtime", p[1]))
		default:
			out = append(out, fmt.Sprintf("domain %d cbid %d", p[0], p[1]))
		}
	}
	slices.Sort(out)
	return out
}

// argsCallbacks is what CUDAPROF_ARGS=1 alone enables, by the cupti
// package's names: the launches whose arguments it copies, the graph calls
// whose nodes it reads, GRAPHNODE_CLONED, and the four profiler triggers
// every subscription arms. It is the cupti package's reading of the CUPTI
// headers, not the agent's tables.
var argsCallbacks = func() []string {
	s := []string{
		"DriverCBIDCuLaunchKernel", "DriverCBIDCuLaunchKernelPtsz", "DriverCBIDCuLaunchKernelEx", "DriverCBIDCuLaunchKernelExPtsz",
		"DriverCBIDCuLaunchCooperativeKernel", "DriverCBIDCuLaunchCooperativeKernelPtsz",
		"RuntimeCBIDCudaLaunchKernelV7000", "RuntimeCBIDCudaLaunchKernelPtszV7000",
		"RuntimeCBIDCudaLaunchCooperativeKernelV9000", "RuntimeCBIDCudaLaunchCooperativeKernelPtszV9000",
		"RuntimeCBIDCudaLaunchKernelExCV11060", "RuntimeCBIDCudaLaunchKernelExCPtszV11060",
		"domain 3 cbid 20",
		"DriverCBIDCuGraphInstantiate", "DriverCBIDCuGraphInstantiateV2", "DriverCBIDCuGraphInstantiateWithFlags",
		"DriverCBIDCuGraphInstantiateWithParams", "DriverCBIDCuGraphInstantiateWithParamsPtsz", "DriverCBIDCuGraphExecDestroy",
		"DriverCBIDCuGraphExecKernelNodeSetParams", "DriverCBIDCuGraphExecKernelNodeSetParamsV2", "DriverCBIDCuGraphExecNodeSetParams",
		"DriverCBIDCuGraphExecUpdate", "DriverCBIDCuGraphExecUpdateV2",
		"RuntimeCBIDCudaGraphInstantiateV10000", "RuntimeCBIDCudaGraphInstantiateV12000", "RuntimeCBIDCudaGraphInstantiateWithFlagsV11040",
		"RuntimeCBIDCudaGraphInstantiateWithParamsV12000", "RuntimeCBIDCudaGraphInstantiateWithParamsPtszV12000",
		"RuntimeCBIDCudaGraphExecDestroyV10000", "RuntimeCBIDCudaGraphExecKernelNodeSetParamsV10010",
		"RuntimeCBIDCudaGraphExecNodeSetParamsV12020", "RuntimeCBIDCudaGraphExecUpdateV10020",
		"RuntimeCBIDCudaProfilerStartV4000", "RuntimeCBIDCudaProfilerStopV4000", "DriverCBIDCuProfilerStart", "DriverCBIDCuProfilerStop",
	}
	slices.Sort(s)
	return s
}()

// apiCallbacksEnv is the api-callbacks scenario's configuration: argument
// capture, so a launch makes the agent call cuStreamIsCapturing, and every
// API record kept, so cudaGetDevice's activity record is in the journal.
var apiCallbacksEnv = []string{"CUDAPROF_ARGS=1", "CUDAPROF_API_RECORDS=all"}

// TestAPICallbacks: with CUDAPROF_API_CALLBACKS=all the agent enables both
// API domains whole, and a call none of its switches traces -- cudaGetDevice,
// cuCtxGetCurrent -- is recorded once, at its exit, with its correlation id,
// cbid, CUPTI's name, thread, times and return value. The agent's own
// cuStreamIsCapturing, which the launch's argument capture makes from
// inside the launch's callback, is recorded inside the launch and marked
// the agent's. The finalized totals and by_kind agree with the journal.
func TestAPICallbacks(t *testing.T) {
	result, status, captures := runEnv(t, append([]string{"CUDAPROF_API_CALLBACKS=all"}, apiCallbacksEnv...), "api-callbacks")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	if mode := capabilityString(t, c, "api_callback_mode"); mode != "all" {
		t.Errorf("capability api_callback_mode = %q, want all", mode)
	}
	if e := result.Enabled; e == nil || !slices.Contains(e.Domains, domainDriver) || !slices.Contains(e.Domains, domainRuntime) {
		t.Errorf("enabled %+v, want the driver and runtime domains whole", result.Enabled)
	}
	if result.Fired != 6 || result.CaptureQueries != 1 {
		t.Errorf("stub delivered %d callbacks and %d capture queries, want 6 and 1", result.Fired, result.CaptureQueries)
	}

	type want struct {
		domain, cbid string // cbid by the cupti package's name, a substring
		name         string
		result       *int
		agent        bool
	}
	zero, refused := 0, 201
	wants := map[uint32]want{
		601:  {"runtime", "GetDevice", "cudaGetDevice_v3020", &zero, false},
		602:  {"driver", "CtxGetCurrent", "cuCtxGetCurrent", &refused, false},
		603:  {"driver", "LaunchKernel", "cudaprof_control_api", nil, false},
		9001: {"driver", "StreamIsCapturing", "cuStreamIsCapturing", &zero, true},
	}
	got := map[uint32]apiCallbackRecord{}
	for _, r := range c.apiCallbacks {
		if _, dup := got[r.Correlation]; dup {
			t.Errorf("correlation %d recorded twice", r.Correlation)
		}
		got[r.Correlation] = r
	}
	if len(c.apiCallbacks) != len(wants) {
		t.Errorf("%d api_callback records, want %d: %+v", len(c.apiCallbacks), len(wants), c.apiCallbacks)
	}
	for corr, w := range wants {
		r, ok := got[corr]
		if !ok {
			t.Errorf("no api_callback record for correlation %d", corr)
			continue
		}
		if r.Kind != "api_callback" || r.Domain != w.domain || !strings.Contains(cbidName(r.Domain, r.CBID), w.cbid) || r.Name != w.name || r.Agent != w.agent {
			t.Errorf("correlation %d: %+v (cbid %s), want %s %s named %s, agent %v", corr, r, cbidName(r.Domain, r.CBID), w.domain, w.cbid, w.name, w.agent)
		}
		if (r.Result == nil) != (w.result == nil) || (r.Result != nil && *r.Result != *w.result) {
			t.Errorf("correlation %d: result %v, want %v", corr, r.Result, w.result)
		}
		if r.TID == 0 || r.Start == 0 || r.Start > r.End {
			t.Errorf("correlation %d: tid %d, [%d, %d]; want a thread and a start no later than the end", corr, r.TID, r.Start, r.End)
		}
	}
	if q, l := got[9001], got[603]; q.Start < l.Start || q.End > l.End || q.TID != l.TID {
		t.Errorf("the agent's query [%d, %d] on %d is not inside the launch [%d, %d] on %d", q.Start, q.End, q.TID, l.Start, l.End, l.TID)
	}
	// The record joins its activity record by domain and correlation id.
	if !slices.Contains(c.apis, apiActivity{apiCBID{"runtime", got[601].CBID}, 601}) {
		t.Errorf("no runtime API activity record of cbid %d for correlation 601: %+v", got[601].CBID, c.apis)
	}

	fin := c.finalized
	if fin == nil {
		t.Fatal("no finalized record")
	}
	wantTotals := apiCallbacksTotals{Mode: "all", App: domainPair{Runtime: 1, Driver: 2}, Agent: domainPair{Driver: 1}}
	if fin.APICallbacks == nil || *fin.APICallbacks != wantTotals {
		t.Errorf("finalized api_callbacks %+v, want %+v", fin.APICallbacks, wantTotals)
	}
	if k := fin.ByKind["api_callback"]; k.Offered != 4 || k.Retained != 4 || k.Dropped != 0 || c.counts[kindAPICallback] != 4 {
		t.Errorf("by_kind api_callback %+v, journal %d; want 4 offered, retained and written", k, c.counts[kindAPICallback])
	}
	if len(c.failures) != 0 {
		t.Errorf("failures %q", c.failures)
	}
}

// TestAPICallbacksOff: unset, off, 0 or empty, the agent enables no API
// domain and exactly the callbacks its other switches need, delivers none
// of the calls outside them and writes no callback record.
func TestAPICallbacksOff(t *testing.T) {
	for _, env := range [][]string{nil, {"CUDAPROF_API_CALLBACKS=off"}, {"CUDAPROF_API_CALLBACKS=0"}, {"CUDAPROF_API_CALLBACKS="}} {
		t.Run(fmt.Sprint(env), func(t *testing.T) {
			result, status, captures := runEnv(t, append(env, apiCallbacksEnv...), "api-callbacks")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			c := only(t, captures)
			checkAPICallbacksOff(t, c, "off")
			e := result.Enabled
			if e == nil {
				t.Fatal("harness printed no enabled set")
			}
			if len(e.Domains) != 0 {
				t.Errorf("domains %v enabled whole, want none", e.Domains)
			}
			if got := e.names(); !slices.Equal(got, argsCallbacks) {
				t.Errorf("enabled cbids\n%q\nwant\n%q", got, argsCallbacks)
			}
			// The launch's two callbacks; not cudaGetDevice's, not
			// cuCtxGetCurrent's, not cuStreamIsCapturing's.
			if result.Fired != 2 || result.CaptureQueries != 1 {
				t.Errorf("stub delivered %d callbacks and %d capture queries, want 2 and 1", result.Fired, result.CaptureQueries)
			}
			if len(c.failures) != 0 {
				t.Errorf("failures %q", c.failures)
			}
		})
	}
}

// TestAPICallbacksRefusals: a value other than all or off is refused in a
// failure record, and a domain CUPTI will not enable is reported
// requested_unavailable; neither enables a domain or writes a record.
func TestAPICallbacksRefusals(t *testing.T) {
	tests := []struct {
		name, mode, failure string
		env                 []string
	}{
		{"unknown value", "off", "CUDAPROF_API_CALLBACKS is not all or off", []string{"CUDAPROF_API_CALLBACKS=yes"}},
		{"domain refused", "requested_unavailable", "cuptiEnableDomain(api callbacks)", []string{"CUDAPROF_API_CALLBACKS=all", "CUDAPROF_TEST_REFUSE_DOMAINS=1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, _, captures := runEnv(t, append(tt.env, apiCallbacksEnv...), "api-callbacks")
			c := only(t, captures)
			checkAPICallbacksOff(t, c, tt.mode)
			if e := result.Enabled; e == nil || len(e.Domains) != 0 {
				t.Errorf("enabled %+v, want no domain", result.Enabled)
			}
			if !slices.ContainsFunc(c.failures, func(f string) bool { return strings.Contains(f, tt.failure) }) {
				t.Errorf("failures %q, want one naming %q", c.failures, tt.failure)
			}
		})
	}
}

func checkAPICallbacksOff(t *testing.T, c capture, mode string) {
	t.Helper()
	if got := capabilityString(t, c, "api_callback_mode"); got != mode {
		t.Errorf("capability api_callback_mode = %q, want %q", got, mode)
	}
	if n := c.counts[kindAPICallback]; n != 0 {
		t.Errorf("%d api_callback records, want none", n)
	}
	if c.finalized == nil {
		t.Fatal("no finalized record")
	}
	if c.finalized.APICallbacks != nil || c.finalized.ByKind["api_callback"].Offered != 0 {
		t.Errorf("finalized api_callbacks %+v, by_kind %+v; want null and none", c.finalized.APICallbacks, c.finalized.ByKind["api_callback"])
	}
}

// TestAPICallbacksOverflow: with the drain held and admission not waiting,
// more calls than the ring holds are all counted as recorded, and the ones
// the ring refused as dropped, so offered = retained + dropped = calls and
// the journal holds exactly the retained ones.
func TestAPICallbacksOverflow(t *testing.T) {
	const calls = 24576
	bin := controlBinary(t, "-DADMIT_WAIT_NANOS=0")
	result, status, captures := runBuilt(t, bin, []string{"CUDAPROF_API_CALLBACKS=all"}, "api-callbacks-flood", fmt.Sprint(calls))
	if status.ExitStatus() != 0 || result.Fired != 2*calls {
		t.Fatalf("harness exited %v having delivered %d callbacks, want 0 and %d", status, result.Fired, 2*calls)
	}
	c := only(t, captures)
	fin := c.finalized
	if fin == nil {
		t.Fatal("no finalized record")
	}
	if fin.APICallbacks == nil || fin.APICallbacks.App.Runtime != calls {
		t.Errorf("finalized api_callbacks %+v, want %d runtime calls", fin.APICallbacks, calls)
	}
	k := fin.ByKind["api_callback"]
	// The ring holds 16384; the drain may take one batch before the hold.
	if k.Offered != calls || k.Retained+k.Dropped != k.Offered || k.Dropped < calls/4 {
		t.Errorf("by_kind api_callback %+v, want %d offered, at least %d dropped, the rest retained", k, calls, calls/4)
	}
	if c.counts[kindAPICallback] != k.Retained {
		t.Errorf("journal holds %d api_callback records, by_kind retained %d", c.counts[kindAPICallback], k.Retained)
	}
	if fin.State != "producer_failure" || fin.QueueCapacityDropped < k.Dropped {
		t.Errorf("finalized state %q with %d capacity drops; want producer_failure and at least %d", fin.State, fin.QueueCapacityDropped, k.Dropped)
	}
}
