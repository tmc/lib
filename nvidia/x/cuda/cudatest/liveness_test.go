package cudatest_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func TestControlCheck(t *testing.T) {
	tests := []struct {
		name    string
		control cudatest.Control
		want    error // nil, cuda.ErrHardwarePending, ErrNotLive, or ErrUnexplainedCount
	}{
		{"planted found", cudatest.Planted{Site: "k", Reported: 1, Ran: true}, nil},
		{"planted missed", cudatest.Planted{Site: "k", Reported: 0, Ran: true}, cudatest.ErrNotLive},
		{"planted unrun", cudatest.Planted{Site: "k", Reported: 1}, cuda.ErrHardwarePending},

		{"counted exact", cudatest.Counted{Site: "k", Want: 2, Got: 2, Why: "one read, one write", Ran: true}, nil},
		{"counted low", cudatest.Counted{Site: "k", Want: 2, Got: 0, Why: "one read, one write", Ran: true}, cudatest.ErrNotLive},
		{"counted high", cudatest.Counted{Site: "k", Want: 2, Got: 9, Why: "one read, one write", Ran: true}, cudatest.ErrNotLive},
		{"counted unexplained", cudatest.Counted{Site: "k", Want: 2, Got: 2, Ran: true}, cudatest.ErrUnexplainedCount},
		{"counted unrun", cudatest.Counted{Site: "k", Want: 2, Got: 2, Why: "d"}, cuda.ErrHardwarePending},

		{"refused", cudatest.Refused{Site: "sm_90 object", Rejected: true, Ran: true}, nil},
		{"accepted", cudatest.Refused{Site: "sm_90 object", Rejected: false, Ran: true}, cudatest.ErrNotLive},
		{"refusal unrun", cudatest.Refused{Site: "sm_90 object", Rejected: true}, cuda.ErrHardwarePending},

		{"adjacent silent", cudatest.Adjacent{Site: "k+1", Reported: 0, Ran: true}, nil},
		{"adjacent reported", cudatest.Adjacent{Site: "k+1", Reported: 1, Ran: true}, cudatest.ErrNotLive},
		{"adjacent unrun", cudatest.Adjacent{Site: "k+1", Reported: 0}, cuda.ErrHardwarePending},

		{"undisturbed", cudatest.Undisturbed{Site: "logits", ObserverOff: "ab", ObserverOn: "ab", Ran: true}, nil},
		{"disturbed", cudatest.Undisturbed{Site: "logits", ObserverOff: "ab", ObserverOn: "cd", Ran: true}, cudatest.ErrNotLive},
		{"undisturbed unrun", cudatest.Undisturbed{Site: "logits", ObserverOff: "ab", ObserverOn: "ab"}, cuda.ErrHardwarePending},
		{"undisturbed empty digest", cudatest.Undisturbed{Site: "logits", ObserverOff: "ab", Ran: true}, cuda.ErrHardwarePending},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.control.Check()
			if tt.want == nil {
				if err != nil {
					t.Fatalf("Check() = %v, want nil", err)
				}
				return
			}
			if !errors.Is(err, tt.want) {
				t.Fatalf("Check() = %v, want match for %v", err, tt.want)
			}
			if !strings.Contains(err.Error(), tt.control.Name()) {
				t.Errorf("Check() = %q, want it to name the control %q", err, tt.control.Name())
			}
		})
	}
}

// A clean report with no control is the failure this package exists to catch,
// so Assert must refuse it rather than agreeing that nothing went wrong.
func TestAssertRefusesNoControls(t *testing.T) {
	if err := Assert(); !errors.Is(err, cudatest.ErrNoControls) {
		t.Fatalf("Assert() = %v, want ErrNoControls", err)
	}
}

func Assert(c ...cudatest.Control) error { return cudatest.Assert(c...) }

func TestAssertHolds(t *testing.T) {
	err := cudatest.Assert(
		cudatest.Planted{Site: "gemm", Reported: 1, Ran: true},
		cudatest.Adjacent{Site: "gemm+1", Reported: 0, Ran: true},
		cudatest.Counted{Site: "gemm", Want: 2, Got: 2, Why: "warm-up read and write", Ran: true},
		cudatest.Refused{Site: "sm_90 patch", Rejected: true, Ran: true},
		cudatest.Undisturbed{Site: "logits", ObserverOff: "d0", ObserverOn: "d0", Ran: true},
	)
	if err != nil {
		t.Fatalf("Assert() = %v, want nil", err)
	}
}

// Assert must report every failure, because an unrun control and a failed one
// call for different work: one is a run nobody made, the other a probe that
// did not observe its target.
func TestAssertJoinsEveryFailure(t *testing.T) {
	err := cudatest.Assert(
		cudatest.Planted{Site: "gemm", Reported: 0, Ran: true}, // failed
		cudatest.Refused{Site: "sm_90 patch", Rejected: true},  // unrun
		cudatest.Adjacent{Site: "gemm+1", Reported: 0, Ran: true},
	)
	if !errors.Is(err, cudatest.ErrNotLive) {
		t.Errorf("Assert() = %v, want it to match ErrNotLive", err)
	}
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("Assert() = %v, want it to match ErrHardwarePending", err)
	}
	if got := strings.Count(err.Error(), "\n") + 1; got != 2 {
		t.Errorf("Assert() reported %d failures, want 2:\n%v", got, err)
	}
}

// The distinction ErrHardwarePending exists to protect: a probe nobody ran is
// not a probe that found nothing.
func TestUnrunIsNotAFailure(t *testing.T) {
	unrun := cudatest.Assert(cudatest.Planted{Site: "k"})
	if errors.Is(unrun, cudatest.ErrNotLive) {
		t.Fatal("an unrun control reported ErrNotLive; absence was encoded as a negative")
	}
	if !errors.Is(unrun, cuda.ErrHardwarePending) {
		t.Fatalf("Assert() = %v, want ErrHardwarePending", unrun)
	}
}

// Planted alone passes for a probe watching everything. This is why the
// package documents the two as only meaningful together.
func TestPlantedAloneDoesNotLocalize(t *testing.T) {
	wideOpen := cudatest.Planted{Site: "gemm", Reported: 1, Ran: true}
	if err := cudatest.Assert(wideOpen); err != nil {
		t.Fatalf("Assert() = %v, want nil", err)
	}
	withNegative := cudatest.Assert(
		wideOpen,
		cudatest.Adjacent{Site: "gemm+1", Reported: 1, Ran: true},
	)
	if !errors.Is(withNegative, cudatest.ErrNotLive) {
		t.Fatalf("Assert() = %v, want ErrNotLive: the probe reported a site outside its window", withNegative)
	}
}
