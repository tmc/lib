package cuptix

import (
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
)

func drain(r *CallbackReader) []uint32 {
	var ids []uint32
	for {
		select {
		case e, ok := <-r.Events():
			if !ok {
				return ids
			}
			ids = append(ids, e.ID)
		default:
			return ids
		}
	}
}

func TestMuxLifecycle(t *testing.T) {
	// Each step closes some readers, fires event id 1..n, and checks what
	// every reader received and how many CUPTI subscriptions are live.
	tests := []struct {
		name      string
		readers   int
		close     []int // indexes closed before firing
		wantLive  int   // CUPTI subscribers after the closes
		wantUnsub int
	}{
		{name: "one reader", readers: 1, wantLive: 1},
		{name: "closing A keeps B", readers: 2, close: []int{0}, wantLive: 1},
		{name: "closing B keeps A", readers: 2, close: []int{1}, wantLive: 1},
		{name: "closing two of three", readers: 3, close: []int{0, 2}, wantLive: 1},
		{name: "last close unsubscribes", readers: 2, close: []int{0, 1}, wantLive: 0, wantUnsub: 1},
		{name: "double close is one close", readers: 2, close: []int{0, 0}, wantLive: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFake(t, 130400, true)
			m := NewMux(CallbackOptions{})
			var rs []*CallbackReader
			for range tt.readers {
				r, err := m.Subscribe(4)
				if err != nil {
					t.Fatal(err)
				}
				rs = append(rs, r)
			}
			if f.v1Calls+f.v2Calls != 1 {
				t.Fatalf("%d readers made %d CUPTI subscriptions, want 1", tt.readers, f.v1Calls+f.v2Calls)
			}
			closed := map[int]bool{}
			for _, i := range tt.close {
				if err := rs[i].Close(); err != nil {
					t.Fatal(err)
				}
				closed[i] = true
			}
			if f.live() != tt.wantLive || f.unsubscribes != tt.wantUnsub {
				t.Fatalf("live = %d, unsubscribes = %d, want %d, %d", f.live(), f.unsubscribes, tt.wantLive, tt.wantUnsub)
			}
			f.fire(cupti.CbDomainDriverApi, 1)
			f.fire(cupti.CbDomainDriverApi, 2)
			for i, r := range rs {
				got := drain(r)
				if closed[i] {
					if len(got) != 0 {
						t.Errorf("closed reader %d received %v", i, got)
					}
					continue
				}
				if len(got) != 2 || got[0] != 1 || got[1] != 2 {
					t.Errorf("reader %d received %v, want [1 2]", i, got)
				}
			}
			for _, r := range rs {
				r.Close()
			}
			if f.live() != 0 {
				t.Errorf("after closing all readers, %d CUPTI subscribers remain", f.live())
			}
		})
	}
}

func TestMuxDropsWhenFull(t *testing.T) {
	f := newFake(t, 130400, true)
	m := NewMux(CallbackOptions{})
	slow, err := m.Subscribe(2)
	if err != nil {
		t.Fatal(err)
	}
	fast, err := m.Subscribe(8)
	if err != nil {
		t.Fatal(err)
	}
	defer slow.Close()
	defer fast.Close()
	for i := range 5 {
		f.fire(cupti.CbDomainDriverApi, uint32(i))
	}
	if got := len(drain(slow)); got != 2 || slow.Dropped() != 3 {
		t.Errorf("slow reader: %d delivered, %d dropped, want 2, 3", got, slow.Dropped())
	}
	if got := len(drain(fast)); got != 5 || fast.Dropped() != 0 {
		t.Errorf("fast reader: %d delivered, %d dropped, want 5, 0", got, fast.Dropped())
	}
}

func TestMuxResubscribes(t *testing.T) {
	f := newFake(t, 130400, true)
	m := NewMux(CallbackOptions{})
	for range 2 {
		r, err := m.Subscribe(1)
		if err != nil {
			t.Fatal(err)
		}
		if err := r.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if f.v1Calls != 2 || f.unsubscribes != 2 || f.live() != 0 {
		t.Errorf("subscribes = %d, unsubscribes = %d, live = %d, want 2, 2, 0", f.v1Calls, f.unsubscribes, f.live())
	}
}

func TestMuxRetainsSubscriptionOnUnsubscribeFailure(t *testing.T) {
	f := newFake(t, 130400, true)
	m := NewMux(CallbackOptions{})
	r, err := m.Subscribe(1)
	if err != nil {
		t.Fatal(err)
	}
	f.unsubErr = errFakeUnsubscribe
	if err := r.Close(); err == nil {
		t.Fatal("Close succeeded despite unsubscribe failure")
	}
	f.unsubErr = nil
	r2, err := m.Subscribe(1)
	if err != nil {
		t.Fatal(err)
	}
	if f.v1Calls != 1 {
		t.Errorf("Subscribe after failed unsubscribe made %d CUPTI subscriptions, want reuse", f.v1Calls)
	}
	if err := r2.Close(); err != nil || f.live() != 0 {
		t.Errorf("Close = %v, live = %d", err, f.live())
	}
}

func TestMuxStripsCallbackPointers(t *testing.T) {
	newFake(t, 130400, true)
	m := NewMux(CallbackOptions{})
	r, err := m.Subscribe(1)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	var x int
	api := &ApiData{FunctionName: "cuLaunchKernel", FunctionParams: unsafe.Pointer(&x)}
	m.handle(&Event{Api: api, Raw: unsafe.Pointer(&x)})
	e := <-r.Events()
	if e.Raw != nil || e.Api.FunctionParams != nil || e.Api.FunctionName != "cuLaunchKernel" {
		t.Errorf("delivered %+v %+v, want callback pointers cleared and name kept", e, e.Api)
	}
	if api.FunctionParams == nil {
		t.Error("handle modified the caller's ApiData")
	}
}
