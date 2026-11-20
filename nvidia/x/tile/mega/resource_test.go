package mega_test

import (
	"os"
	"os/exec"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func registerResources() mega.Resources {
	return mega.Resources{
		ImageDigest: strings.Repeat("a", 64), Entry: "kernel", Target: "sm_90a", DecodedTarget: "sm_90",
		Allocated: mega.Fact{Count: 64, Status: mega.FactAvailable},
		PeakLive:  mega.Fact{Status: mega.FactUnavailable, Reason: "no matched life ranges"},
		Cap:       mega.Fact{Count: 64, Status: mega.FactAvailable},
		Modeled:   mega.Fact{Count: 12, Status: mega.FactAvailable},
	}
}

func TestResourcesValidate(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*mega.Resources)
	}{
		{"digest", func(r *mega.Resources) { r.ImageDigest = "abc" }},
		{"entry", func(r *mega.Resources) { r.Entry = "" }},
		{"entry_space", func(r *mega.Resources) { r.Entry = " kernel" }},
		{"entry_nul", func(r *mega.Resources) { r.Entry = "ker\x00nel" }},
		{"target", func(r *mega.Resources) { r.Target = "hopper" }},
		{"decoded_major", func(r *mega.Resources) { r.DecodedTarget = "sm_100" }},
		{"decoded_minor", func(r *mega.Resources) { r.DecodedTarget = "sm_91" }},
		{"decoded_suffix", func(r *mega.Resources) { r.DecodedTarget = "sm_90a" }},
		{"decoded_small", func(r *mega.Resources) { r.DecodedTarget = "sm_9" }},
		{"decoded_prefix", func(r *mega.Resources) { r.DecodedTarget = "compute_90" }},
		{"status", func(r *mega.Resources) { r.Allocated.Status = "invented" }},
		{"unavailable_count", func(r *mega.Resources) { r.PeakLive.Count = 1 }},
		{"unavailable_reason", func(r *mega.Resources) { r.PeakLive.Reason = "" }},
		{"unverified_reason", func(r *mega.Resources) { r.Modeled.Status = mega.FactUnverified }},
		{"zero_allocated", func(r *mega.Resources) { r.Allocated.Count = 0 }},
		{"zero_cap", func(r *mega.Resources) { r.Cap.Count = 0 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := registerResources()
			tt.edit(&r)
			if err := r.Validate(); err == nil {
				t.Fatal("invalid resources accepted")
			}
		})
	}
	r := registerResources()
	r.PeakLive = mega.Fact{Status: mega.FactAvailable}
	if err := r.Validate(); err != nil {
		t.Fatal("known zero peak:", err)
	}
	r.DecodedTarget = ""
	if err := r.Validate(); err != nil {
		t.Fatal("unavailable decoded target:", err)
	}
}

func TestPublishedResourceAvailability(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*mega.Resources)
		want mega.PublicationStatus
	}{
		{"available", func(*mega.Resources) {}, mega.ProtocolFeasible},
		{"unavailable", func(r *mega.Resources) {
			r.Allocated = mega.Fact{Status: mega.FactUnavailable, Reason: "absent"}
		}, mega.PublicationUnverified},
		{"unverified", func(r *mega.Resources) { r.Allocated.Status = mega.FactUnverified; r.Allocated.Reason = "caveat" }, mega.PublicationUnverified},
		{"decoded_unknown", func(r *mega.Resources) { r.DecodedTarget = "" }, mega.PublicationUnverified},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := registerResources()
			tt.edit(&r)
			s, _, _ := mega.GenerateFixture()
			c, err := mega.PublishCandidate(&r, s)
			if err != nil {
				t.Fatal(err)
			}
			if c.Status != tt.want || (c.Reason == "") != (tt.want == mega.ProtocolFeasible) {
				t.Fatalf("status=%s reason=%q", c.Status, c.Reason)
			}
			if !strings.Contains(c.TargetReason, "does not establish") {
				t.Fatal("suffix limitation lost")
			}
			if c.Schedule.Groups["producer"].PeakLive != 32 || c.Schedule.Groups["consumer"].Cap != 96 || c.Schedule.Groups["consumer"].Dynamic != 64 || c.Resources.Cap.Count != 64 {
				t.Fatal("global facts replaced role budgets")
			}
		})
	}
	s, _, _ := mega.GenerateFixture()
	c, err := mega.PublishCandidate(nil, s)
	if err != nil || c.Status != mega.PublicationUnverified || c.Resources != nil {
		t.Fatalf("nil publication: %+v %v", c, err)
	}
}

func TestPublishedRefusals(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*mega.Resources)
	}{
		{"target", func(r *mega.Resources) { r.Target = "sm_100a"; r.DecodedTarget = "sm_100" }},
		{"allocation", func(r *mega.Resources) { r.Allocated.Count = 72 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := registerResources()
			tt.edit(&r)
			before := r
			s, _, _ := mega.GenerateFixture()
			c, err := mega.PublishCandidate(&r, s)
			if err == nil || !reflect.DeepEqual(c, mega.Candidate{}) || r != before {
				t.Fatalf("nontransactional refusal: %+v %v", c, err)
			}
		})
	}
}

func TestPublishedScheduleAdmission(t *testing.T) {
	for _, name := range []string{"pool", "participants", "direction", "progress", "initial"} {
		t.Run(name, func(t *testing.T) {
			s, _, _ := mega.GenerateFixture()
			switch name {
			case "pool":
				s.CTARegisterPool++
			case "participants":
				s.Steps[0].Participants = 32
			case "direction":
				s.Steps[0].Action = mega.Increase
			case "progress":
				s.Steps[0], s.Steps[1] = s.Steps[1], s.Steps[0]
			case "initial":
				b := s.Groups["consumer"]
				b.Dynamic = 32
				s.Groups["consumer"] = b
			}
			r := registerResources()
			c, err := mega.PublishCandidate(&r, s)
			if err == nil || !reflect.DeepEqual(c, mega.Candidate{}) {
				t.Fatalf("bad schedule accepted: %+v %v", c, err)
			}
		})
	}
}

func TestPublishedTargetProvisional(t *testing.T) {
	s, _, _ := mega.GenerateFixture()
	s.Target, _ = mega.TargetFor("sm_999a")
	r := registerResources()
	r.Target = "sm_999a"
	r.DecodedTarget = "sm_999"
	c, err := mega.PublishCandidate(&r, s)
	if err != nil || c.Status != mega.ProtocolFeasible || c.TargetEvidence.Measured {
		t.Fatalf("lost provisional target: %+v %v", c, err)
	}
	s.Target.Name = "sm_90"
	r.Target = "sm_90"
	r.DecodedTarget = "sm_90"
	if _, err := mega.PublishCandidate(&r, s); err == nil {
		t.Fatal("recorded target rejection accepted")
	}
}

func TestPublishedDetached(t *testing.T) {
	s, _, _ := mega.GenerateFixture()
	r := registerResources()
	c, err := mega.PublishCandidate(&r, s)
	if err != nil {
		t.Fatal(err)
	}
	c.Schedule.Target.LegalCounts[0] = 1
	delete(c.Schedule.Groups, "producer")
	c.Schedule.Steps[0].Count = 24
	c.Resources.Allocated.Count = 8
	if s.Target.LegalCounts[0] != 24 || len(s.Groups) != 2 || s.Steps[0].Count != 32 || r.Allocated.Count != 64 {
		t.Fatal("publication aliases inputs")
	}
	d, err := mega.PublishCandidate(&r, s)
	if err != nil || d.Resources.Allocated.Count != 64 || len(d.Schedule.Groups) != 2 {
		t.Fatal("publication aliases another candidate")
	}
}

// requireUnloadedCUDA checks that the test does not load the CUDA driver or
// NVRTC. Loading is process-wide, so when an earlier test in the same binary
// has already loaded either library, it runs the test alone in a fresh process
// and reports true; the caller then returns.
func requireUnloadedCUDA(t *testing.T) (ranInChild bool) {
	t.Helper()
	loaded := func() bool {
		return driver.Loaded() || nvrtc.Loaded()
	}
	if loaded() {
		if os.Getenv("MEGA_UNLOADED_CUDA_CHILD") != "" {
			t.Fatalf("CUDA library already loaded in fresh child: driver=%v nvrtc=%v", driver.Loaded(), nvrtc.Loaded())
		}
		cmd := exec.Command(os.Args[0], "-test.run=^"+regexp.QuoteMeta(t.Name())+"$", "-test.count=1", "-test.v")
		cmd.Env = append(os.Environ(), "MEGA_UNLOADED_CUDA_CHILD=1")
		out, err := cmd.CombinedOutput()
		if err != nil || !strings.Contains(string(out), "--- PASS: "+t.Name()+" ") {
			t.Fatalf("%s in a fresh process: %v\n%s", t.Name(), err, out)
		}
		return true
	}
	t.Cleanup(func() {
		if loaded() {
			t.Errorf("host publication loaded CUDA libraries: driver=%v nvrtc=%v", driver.Loaded(), nvrtc.Loaded())
		}
	})
	return false
}

func TestPublishedConcurrent(t *testing.T) {
	if requireUnloadedCUDA(t) {
		return
	}
	s, _, _ := mega.GenerateFixture()
	r := registerResources()
	var wg sync.WaitGroup
	for i := 0; i < 24; i++ {
		wg.Go(func() {
			c, err := mega.PublishCandidate(&r, s)
			if err != nil || c.Status != mega.ProtocolFeasible {
				t.Errorf("publication: %v", err)
			}
			if c.Resources != nil {
				c.Resources.Allocated.Count = 1
			}
			delete(c.Schedule.Groups, "producer")
		})
	}
	wg.Wait()
}
