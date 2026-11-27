package cuptix

import (
	"errors"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func launchEvent(symbol string) *Event {
	return &Event{Domain: cupti.CbDomainDriverApi, ID: uint32(cupti.DriverCBIDCuLaunchKernel), Api: &ApiData{Context: 7, CallbackSite: cupti.ApiEnter, FunctionName: "cuLaunchKernel", SymbolName: symbol}}
}

func TestKernelNamesWindowContextAndNativeOrdinal(t *testing.T) {
	k := &kernelNames{context: 7, limit: 4}
	k.callback(launchEvent("prepare"))
	for range 2 {
		if err := k.begin(); err != nil {
			t.Fatal(err)
		}
		wrongContext := launchEvent("other-context")
		wrongContext.Api.Context = 8
		k.callback(wrongContext)
		runtimeDuplicate := launchEvent("runtime")
		runtimeDuplicate.Domain = cupti.CbDomainRuntimeApi
		k.callback(runtimeDuplicate)
		exit := launchEvent("exit")
		exit.Api.CallbackSite = cupti.ApiExit
		k.callback(exit)
		k.callback(launchEvent("project"))
		k.callback(launchEvent("decode"))
		if err := k.end(); err != nil {
			t.Fatal(err)
		}
		k.callback(launchEvent("outside"))
	}
	// Evaluation index order is not used as launch order: native ordinals are.
	ranges := []RangeInfo{{Name: "1"}, {Name: "0"}}
	if err := k.resolve(ranges); err != nil {
		t.Fatal(err)
	}
	if ranges[0].Name != "decode" || ranges[0].NativeName != "1" || ranges[1].Name != "project" {
		t.Fatalf("ranges=%+v", ranges)
	}
}

func TestKernelNamesRejectsIncompleteAndChangedTrace(t *testing.T) {
	for _, tc := range []struct {
		name   string
		native []string
	}{
		{"missing", []string{"0"}}, {"extra", []string{"0", "1", "2"}},
		{"duplicate", []string{"0", "0"}}, {"not-ordinal", []string{"project", "decode"}},
		{"out-of-range", []string{"0", "2"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			k := &kernelNames{context: 7, limit: 4}
			_ = k.begin()
			k.callback(launchEvent("project"))
			k.callback(launchEvent("decode"))
			if err := k.end(); err != nil {
				t.Fatal(err)
			}
			var ranges []RangeInfo
			for _, n := range tc.native {
				ranges = append(ranges, RangeInfo{Name: n})
			}
			if err := k.resolve(ranges); err == nil {
				t.Fatal("accepted incomplete or ambiguous mapping")
			}
		})
	}
	k := &kernelNames{context: 7, limit: 4}
	_ = k.begin()
	k.callback(launchEvent("project"))
	if err := k.end(); err != nil {
		t.Fatal(err)
	}
	_ = k.begin()
	k.callback(launchEvent("decode"))
	if err := k.end(); err == nil {
		t.Fatal("accepted changed replay launch trace")
	}
}

func TestKernelNamesRejectsUnknownGraphAndCapacity(t *testing.T) {
	for _, name := range []string{"missing-symbol", "capacity", "graph"} {
		t.Run(name, func(t *testing.T) {
			k := &kernelNames{context: 7, limit: 1}
			_ = k.begin()
			switch name {
			case "missing-symbol":
				k.callback(launchEvent(""))
			case "capacity":
				k.callback(launchEvent("a"))
				k.callback(launchEvent("b"))
			case "graph":
				e := launchEvent("")
				e.Api.FunctionName = "cuGraphLaunch"
				e.ID = uint32(cupti.DriverCBIDCuGraphLaunch)
				k.callback(e)
			}
			if err := k.end(); err == nil {
				t.Fatal("accepted unproved identity trace")
			}
		})
	}
}

type retrySubscription struct {
	calls int
	fail  bool
}

func (s *retrySubscription) Unsubscribe() error {
	s.calls++
	if s.fail {
		return errors.New("unsubscribe")
	}
	return nil
}
func TestKernelNamesRetainsFailedSubscription(t *testing.T) {
	sub := &retrySubscription{fail: true}
	k := &kernelNames{subscription: sub}
	if err := k.Close(); err == nil || !strings.Contains(err.Error(), "unsubscribe") {
		t.Fatal(err)
	}
	if k.subscription != sub {
		t.Fatal("lost callback subscription")
	}
	sub.fail = false
	if err := k.Close(); err != nil {
		t.Fatal(err)
	}
	if err := k.Close(); err != nil || sub.calls != 2 {
		t.Fatalf("close err=%v calls=%d", err, sub.calls)
	}
}

func TestLegacyCaptureChecksIndependentLaunchCount(t *testing.T) {
	for _, count := range []uint{1, 2, 3} {
		t.Run(strconv.Itoa(int(count)), func(t *testing.T) {
			k := &kernelNames{context: 7, limit: 8}
			c := &counterStore{host: 1, image: make([]byte, 32), kernelNames: k}
			defer c.pin.Unpin()
			api := collectionAPI{
				config: func(*cupti.RangeProfilerSetConfigParams) error { return nil },
				start:  func(*cupti.RangeProfilerStartParams) error { return nil },
				stop:   func(p *cupti.RangeProfilerStopParams) error { p.IsAllPassSubmitted = 1; return nil },
				decode: func(*cupti.RangeProfilerDecodeDataParams) error { return nil },
				info:   func(p *cupti.RangeProfilerGetCounterDataInfoParams) error { p.NumTotalRanges = count; return nil },
			}
			replay := Replay{Synchronize: func() error { return nil }, Run: func(uint, *RangeScope) error {
				k.callback(launchEvent("a"))
				k.callback(launchEvent("b"))
				return nil
			}}
			_, records, err := c.captureReplayWithAPI([]byte{1}, Limits{MaxRanges: 8, MaxPasses: 2}, CaptureOptions{Mode: RangeKernels, MaxDepth: 1}, replay, false, api, nil, nil, nil)
			if (err == nil) != (count == 2) {
				t.Fatalf("count=%d err=%v", count, err)
			}
			if len(records) != 0 {
				t.Fatal("legacy capture unexpectedly queried identities")
			}
		})
	}
}

func TestKernelNamesSingleLaunchActivityIdentity(t *testing.T) {
	for _, tc := range []struct {
		name         string
		passes       int
		launches     int
		kernelReplay bool
		correlation  uint32
		wantIdentity bool
	}{
		{"single user pass", 1, 1, false, 31, true},
		{"multiple user passes", 2, 1, false, 31, false},
		{"multiple launches", 1, 2, false, 31, false},
		{"native kernel replay", 1, 1, true, 31, false},
		{"missing correlation", 1, 1, false, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			k := &kernelNames{context: 7, limit: 4, nativeKernelReplay: tc.kernelReplay}
			for pass := range tc.passes {
				if err := k.begin(); err != nil {
					t.Fatal(err)
				}
				for launch := range tc.launches {
					e := launchEvent("project")
					e.Api.ContextUid = 12
					e.Api.CorrelationId = tc.correlation + uint32(pass+launch)
					k.callback(e)
				}
				if err := k.end(); err != nil {
					t.Fatal(err)
				}
			}
			records := make([]RangeInfo, tc.launches)
			for i := range records {
				records[i].Name = strconv.Itoa(i)
			}
			if err := k.resolve(records); err != nil {
				t.Fatal(err)
			}
			for _, record := range records {
				id := record.LaunchIdentity
				if tc.wantIdentity {
					if id == nil || *id != (RangeLaunchIdentity{ContextID: 12, CorrelationID: 31}) {
						t.Fatalf("launch identity = %+v", id)
					}
				} else if id != nil {
					t.Fatalf("unexpected launch identity %+v", id)
				}
			}
		})
	}
}
