package cudaprof

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func isolationFixture() (*IsolationReceipt, Binding) {
	b := Binding{Session: "session", Process: Process{Host: "host", PID: 12, Start: "boot:123"}, GPUs: []string{"GPU-a"}, Window: IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 100, End: 200}, CompletionKnown: true}
	r := &IsolationReceipt{Version: 1, Observer: "observer", ObserverVersion: "1", Method: "nvml-process-residency", Binding: b, Window: b.Window, OwnershipMethod: "live-process-generation-ancestry", OwnershipResolved: true, RequestedInterval: 50, ObservedInterval: 50, Samples: 3, BoundarySamples: true, Devices: []DeviceCoverage{{GPU: "GPU-a", Samples: 3, First: 100, Last: 200, MaxGap: 50}}}
	return r, b
}
func TestEvaluate(t *testing.T) {
	for _, tt := range []struct {
		name, want string
		change     func(*IsolationReceipt, *Binding)
	}{
		{"clear", "clear", func(*IsolationReceipt, *Binding) {}},
		{"outside", "contaminated", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 150, Last: 150, ResidentBytes: 1}}
		}},
		{"error and outside", "contaminated", func(r *IsolationReceipt, b *Binding) {
			r.Errors = []string{"query failed"}
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 150, Last: 150}}
		}},
		{"before admission", "clear", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 90, Last: 90, QueryWindow: &IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 80, End: 90}}}
		}},
		{"query straddles admission", "unchecked", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 110, Last: 110, QueryWindow: &IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 90, End: 110}}}
		}},
		{"outside campaign only", "clear", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 300, Last: 300}}
		}},
		{"outside unrelated physical GPU", "clear", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-unrelated", First: 150, Last: 150}}
		}},
		{"unknown target GPU mapping", "unchecked", func(r *IsolationReceipt, b *Binding) {
			b.GPUs = nil
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 150, Last: 150}}
		}},
		{"unsupported observation method", "unchecked", func(r *IsolationReceipt, b *Binding) {
			r.Method = "unrecognized"
			r.Outside = []IsolationObservation{{Process: Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 150, Last: 150}}
		}},
		{"negative capture timestamp", "unchecked", func(r *IsolationReceipt, b *Binding) { b.Window.Start = -1 }},
		{"PID reused", "unchecked", func(r *IsolationReceipt, b *Binding) { b.Process.Start = "boot:999" }},
		{"clock mismatch", "unchecked", func(r *IsolationReceipt, b *Binding) { b.Window.Domain = "wall" }},
		{"unknown completion", "unchecked", func(r *IsolationReceipt, b *Binding) { b.CompletionKnown = false }},
		{"ancestry unresolved", "unchecked", func(r *IsolationReceipt, b *Binding) { r.OwnershipResolved = false }},
		{"preflight", "unchecked", func(r *IsolationReceipt, b *Binding) { r.Samples = 1 }},
		{"observer errors", "unchecked", func(r *IsolationReceipt, b *Binding) { r.Errors = []string{"permission denied"} }},
		{"missing device", "unchecked", func(r *IsolationReceipt, b *Binding) { b.GPUs = append(b.GPUs, "GPU-b") }},
		{"partial device coverage", "unchecked", func(r *IsolationReceipt, b *Binding) { r.Devices = nil }},
		{"boundary gap", "unchecked", func(r *IsolationReceipt, b *Binding) { r.Window.Start = 101 }},
		{"uncertain clock", "unchecked", func(r *IsolationReceipt, b *Binding) { r.Window.Uncertainty = 1 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, b := isolationFixture()
			tt.change(r, &b)
			got := Evaluate(r, "hash", b)
			if got.State != tt.want {
				t.Fatalf("state=%s reasons=%v", got.State, got.Reasons)
			}
		})
	}
	if got := Evaluate(nil, "", Binding{}); got.State != "unchecked" {
		t.Fatal(got)
	}
}
func TestRead(t *testing.T) {
	r, _ := isolationFixture()
	raw, _ := json.Marshal(r)
	got, hash, err := ReadIsolation(strings.NewReader(string(raw)))
	if err != nil || hash == "" || got.Version != 1 {
		t.Fatal(got, hash, err)
	}
	for _, raw := range []string{string(raw) + " {}", `{"version":1,"version":1}`, `{"version":2}`, `{"version":1,"unexpected":true}`, strings.Repeat("x", MaxBytes+1)} {
		if _, _, err := ReadIsolation(strings.NewReader(raw)); err == nil {
			t.Fatal("accepted invalid receipt")
		}
	}
}
func TestRequire(t *testing.T) {
	for _, state := range []string{"clear", "unchecked", "contaminated"} {
		for _, required := range []bool{false, true} {
			err := Require(Result{State: state}, required)
			want := state == "contaminated" || required && state != "clear"
			if (err != nil) != want {
				t.Fatal(state, required, err)
			}
		}
	}
}

func TestEvaluateCotenants(t *testing.T) {
	neighbour := Process{Host: "host", PID: 99, Start: "boot:456"}
	for _, tt := range []struct {
		name   string
		change func(*IsolationReceipt, *Binding)
		want   string
		procs  []Cotenant
	}{
		{"none", func(*IsolationReceipt, *Binding) {}, CotenantsNone, nil},
		{"none with completion unknown", func(r *IsolationReceipt, b *Binding) { b.CompletionKnown = false }, CotenantsNone, nil},
		{"present", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{
				{Process: neighbour, GPU: "GPU-a", First: 150, Last: 150, ResidentBytes: 1 << 20},
				{Process: neighbour, GPU: "GPU-a", First: 120, Last: 120, ResidentBytes: 2 << 20, Executable: "/bin/x"},
				{Process: neighbour, GPU: "GPU-a", First: 180, Last: 180, ActiveKernel: true},
			}
		}, CotenantsPresent, []Cotenant{{Process: neighbour, GPU: "GPU-a", First: 120, Last: 180, Samples: 3, ResidentBytes: 2 << 20, Executable: "/bin/x", ActiveKernel: true}}},
		{"present despite unresolved ownership", func(r *IsolationReceipt, b *Binding) {
			r.OwnershipResolved = false
			r.Outside = []IsolationObservation{{Process: neighbour, GPU: "GPU-a", First: 150, Last: 150}}
		}, CotenantsPresent, []Cotenant{{Process: neighbour, GPU: "GPU-a", First: 150, Last: 150, Samples: 1}}},
		{"other GPU only", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: neighbour, GPU: "GPU-other", First: 150, Last: 150}}
		}, CotenantsNone, nil},
		{"after the window only", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: neighbour, GPU: "GPU-a", First: 300, Last: 300}}
		}, CotenantsNone, nil},
		{"unresolved ownership", func(r *IsolationReceipt, b *Binding) { r.OwnershipResolved = false }, CotenantsUnknown, nil},
		{"one sample", func(r *IsolationReceipt, b *Binding) { r.Samples = 1 }, CotenantsUnknown, nil},
		{"no device samples", func(r *IsolationReceipt, b *Binding) { r.Devices = nil }, CotenantsUnknown, nil},
		{"observer error", func(r *IsolationReceipt, b *Binding) { r.Errors = []string{"process query: exit status 9"} }, CotenantsUnknown, nil},
		{"unbound process", func(r *IsolationReceipt, b *Binding) {
			b.Process.Start = "boot:999"
			r.Outside = []IsolationObservation{{Process: neighbour, GPU: "GPU-a", First: 150, Last: 150}}
		}, CotenantsUnknown, nil},
		{"query straddles admission", func(r *IsolationReceipt, b *Binding) {
			r.Outside = []IsolationObservation{{Process: neighbour, GPU: "GPU-a", First: 110, Last: 110, QueryWindow: &IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 90, End: 110}}}
		}, CotenantsUnknown, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, b := isolationFixture()
			tt.change(r, &b)
			got := Evaluate(r, "hash", b).Cotenants
			if got.State != tt.want {
				t.Fatalf("state = %s, want %s; reasons %v", got.State, tt.want, got.Reasons)
			}
			if got.State == CotenantsUnknown && len(got.Reasons) == 0 {
				t.Fatal("unknown co-tenancy states no reason")
			}
			if got.State == CotenantsNone && len(got.Reasons) != 0 {
				t.Fatalf("none with reasons %v", got.Reasons)
			}
			if !reflect.DeepEqual(got.Processes, tt.procs) {
				t.Fatalf("processes = %+v, want %+v", got.Processes, tt.procs)
			}
			if got.Window != b.Window {
				t.Fatalf("window = %+v, want %+v", got.Window, b.Window)
			}
		})
	}
	if got := Evaluate(nil, "", Binding{}).Cotenants; got.State != CotenantsUnknown || len(got.Reasons) == 0 {
		t.Fatalf("no receipt: %+v", got)
	}
}

func TestCotenantsOverlapping(t *testing.T) {
	c := Cotenants{State: CotenantsPresent, Processes: []Cotenant{
		{Process: Process{PID: 1}, First: 100, Last: 200},
		{Process: Process{PID: 2}, First: 300, Last: 300},
	}}
	for _, tt := range []struct {
		name       string
		start, end int64
		want       []int
	}{
		{"before", 0, 99, nil},
		{"touches first", 0, 100, []int{1}},
		{"inside first", 150, 160, []int{1}},
		{"between", 201, 299, nil},
		{"single sample", 250, 350, []int{2}},
		{"both", 0, 1000, []int{1, 2}},
		{"after", 301, 400, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var got []int
			for _, p := range c.Overlapping(tt.start, tt.end) {
				got = append(got, p.Process.PID)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("Overlapping(%d, %d) = %v, want %v", tt.start, tt.end, got, tt.want)
			}
		})
	}
}
