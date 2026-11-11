package nativecontrol_test

import (
	"bytes"
	"reflect"
	"testing"
)

// TestArgsNested launches as cuBLASLt does: a statically linked runtime's
// cudaLaunchKernelExC of a stub the agent cannot resolve, inside which the
// runtime launches its own CUfunction with cuLaunchKernelEx. The launch must
// be recorded exactly once, by the driver launch's layout, under the runtime
// launch's correlation id, the id its kernel activity carries, whether or
// not the nested callback has an id of its own. A driver that cannot
// describe the CUfunction leaves the launch absent as unresolved, with the
// driver's error, and no size. A stub the agent can resolve is still
// recorded at the runtime launch and its nested launch is not recorded
// again.
func TestArgsNested(t *testing.T) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1"}, "args-nested")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Fired != 24 || result.Offered != 6 {
		t.Fatalf("stub delivered %d callbacks and %d kernels, want 24 and 6", result.Fired, result.Offered)
	}
	// Seven for the nested CUfunction, seven for the resolved stub's, one
	// for the refusal: the resolved stub's nested launch asks nothing.
	if result.ParamInfoCalls != 15 {
		t.Errorf("param info calls = %d, want 15", result.ParamInfoCalls)
	}
	c := only(t, captures)
	launches := assembleArgs(t, c.args)
	if len(launches) != 6 {
		t.Errorf("args records for %d correlations, want 6", len(launches))
	}
	if launches[9402] != nil {
		t.Error("a record under the nested callback's own id, which no kernel carries")
	}
	want := knownImage(result.Pointer)
	const exC, launchEx = 430, 652
	for _, corr := range []uint32{401, 402, 406} {
		l := launches[corr]
		if l == nil {
			t.Errorf("correlation %d: no args record", corr)
			continue
		}
		h := l.head
		if h.Domain != "driver" || h.CBID != launchEx || h.Path != "params" || h.RuntimeCBID != exC || h.RuntimeAbsent != "unresolved" || h.Absent != "" || h.NestedAbsent != "" {
			t.Errorf("correlation %d: %+v, want the driver launch's params recorded for runtime cbid %d, unresolved", corr, h, exC)
		}
		if !bytes.Equal(l.image, want) {
			t.Errorf("correlation %d: image %x, want %x", corr, l.image, want)
		}
		wantNested := corr == 402
		if got := h.NestedCorrelation != nil; got != wantNested || wantNested && *h.NestedCorrelation != 9402 {
			t.Errorf("correlation %d: nested_correlation %v, want it only when the ids differ", corr, h.NestedCorrelation)
		}
	}
	if l := launches[403]; l == nil {
		t.Error("correlation 403: no args record")
	} else if h := l.head; h.Domain != "runtime" || h.CBID != exC || h.Absent != "unresolved" || h.NestedAbsent != "param_info_error" || h.NestedResult == nil || *h.NestedResult != 400 || h.Params != nil || h.Size != 0 || h.FullSize != 0 || len(l.image) != 0 {
		t.Errorf("correlation 403: %+v, want absent unresolved, the driver's 400, no layout and no bytes", h)
	}
	if l := launches[404]; l == nil {
		t.Error("correlation 404: no args record")
	} else if h := l.head; h.Domain != "runtime" || h.CBID != exC || h.RuntimeCBID != 0 || h.Absent != "" || !bytes.Equal(l.image, want) {
		t.Errorf("correlation 404: %+v image %x, want the runtime launch's own record", h, l.image)
	}
	if l := launches[405]; l == nil {
		t.Error("correlation 405: no args record")
	} else if h := l.head; h.Domain != "runtime" || h.Absent != "unresolved" || h.RuntimeCBID != 0 || h.NestedAbsent != "" || len(l.image) != 0 {
		t.Errorf("correlation 405: %+v, want absent unresolved and nothing nested", h)
	}

	fin := c.finalized
	if fin == nil || fin.Args == nil {
		t.Fatal("finalized record carries no args")
	}
	wantTotals := argsTotals{
		Launches: 6, Recorded: 6, Params: 6, Nested: 6, NestedCaptured: 3, NestedAbsent: 1,
		Bytes: 4 * 32, Records: uint64(len(c.args)),
		Absent: map[string]uint64{
			"no_param_info": 0, "unresolved": 2, "param_info_error": 0, "null_param": 0,
			"launch_bound": 0, "param_limit": 0, "no_args": 0, "extra_malformed": 0,
			"unclassified": 0, "queue_full": 0,
		},
		Queue: 2048,
		Graph: idleGraphs(),
	}
	// How full the queue got depends on when the drain ran; it holds at
	// least one record and never more than were written.
	if hw := fin.Args.QueueHighWater; hw < 1 || hw > uint64(len(c.args)) {
		t.Errorf("queue_high_water %d, want 1 to %d", hw, len(c.args))
	}
	wantTotals.QueueHighWater = fin.Args.QueueHighWater
	if !reflect.DeepEqual(*fin.Args, wantTotals) {
		t.Errorf("finalized args = %+v, want %+v", *fin.Args, wantTotals)
	}
}
