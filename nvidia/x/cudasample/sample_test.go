package cudasample_test

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudasample"
)

func TestArgmaxTemplate(t *testing.T) {
	tmpl := cudasample.ArgmaxKernelTemplate
	if !strings.Contains(tmpl, "ArgmaxLogits") {
		t.Error("expected ArgmaxLogits in template")
	}
}

// argmaxTemplateSHA256 is the digest of ArgmaxKernelTemplate before
// ArgmaxConfig existed. The zero config must keep generating that source.
const argmaxTemplateSHA256 = "654e2d680e74752675be27dcb6d59eb3be5d277c9492c3d50212814052a30cdd"

// argmaxSource returns ArgmaxSource(cfg), failing t on an error.
func argmaxSource(t testing.TB, cfg cudasample.ArgmaxConfig) string {
	t.Helper()
	src, err := cudasample.ArgmaxSource(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestArgmaxSourceOff(t *testing.T) {
	src := argmaxSource(t, cudasample.ArgmaxConfig{})
	sum := sha256.Sum256([]byte(src))
	if got := hex.EncodeToString(sum[:]); got != argmaxTemplateSHA256 {
		t.Errorf("ArgmaxSource(ArgmaxConfig{}) sha256 = %s, want %s", got, argmaxTemplateSHA256)
	}
	if src != cudasample.ArgmaxKernelTemplate {
		t.Error("ArgmaxSource(ArgmaxConfig{}) differs from ArgmaxKernelTemplate")
	}
}

func TestArgmaxSourceFault(t *testing.T) {
	src := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true})
	for _, want := range []string{
		cudakernel.FaultSource,
		"int vocab_size,\n    int* __restrict__ fault\n) {",
		"cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);",
		"*bad |= !isfinite(v);",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("Fault source lacks %q", want)
		}
	}
	if n := strings.Count(src, "&best, &idx, &bad);"); n != 5 {
		t.Errorf("Fault source passes bad to %d argmax_take calls, want 5", n)
	}
}

func TestArgmaxSourceRows(t *testing.T) {
	for _, fault := range []bool{false, true} {
		src := argmaxSource(t, cudasample.ArgmaxConfig{Rows: 5, Fault: fault})
		for _, want := range []string{
			"#define ARGMAX_ROWS 5\n",
			"ArgmaxLogitsRows(",
			"atomicMax(&argmax_best[row], key)",
			"atomicInc(&argmax_done[row], gridDim.x - 1)",
			"atomicExch(&argmax_best[row], 0ull)",
			"logits += (size_t)row * vocab_size;",
			"out_token += row;",
		} {
			if !strings.Contains(src, want) {
				t.Errorf("Rows source (fault %v) lacks %q", fault, want)
			}
		}
		if got := strings.Contains(src, "CUDAKERNEL_FAULT_INVALID_ARGUMENT"); got != fault {
			t.Errorf("Rows source (fault %v) sets an invalid-argument fault: %v", fault, got)
		}
	}
	for _, rows := range []int{-1, cudasample.ArgmaxMaxRows + 1} {
		if _, err := cudasample.ArgmaxSource(cudasample.ArgmaxConfig{Rows: rows}); err == nil {
			t.Errorf("ArgmaxSource(Rows: %d) succeeded", rows)
		}
	}
}

func TestArgmaxSourceSite(t *testing.T) {
	if _, err := cudasample.ArgmaxSource(cudasample.ArgmaxConfig{FaultSite: 3}); err == nil {
		t.Error("ArgmaxSource(FaultSite without Fault) succeeded")
	}
	for _, rows := range []int{0, 4} {
		plain := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, Rows: rows})
		if strings.Contains(plain, "cudakernel_fault_at(fault, ") || strings.Contains(plain, "ARGMAX_FAULT_SITE") {
			t.Errorf("rows %d: Fault source without FaultSite records a site", rows)
		}
		src := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, Rows: rows, FaultSite: 513})
		calls := 1
		if rows > 0 {
			calls = 2
		}
		if n := strings.Count(src, ", ARGMAX_FAULT_SITE);"); n != calls {
			t.Errorf("rows %d: %d calls record the site, want %d", rows, n, calls)
		}
		if strings.Contains(src, "cudakernel_fault(fault, ") {
			t.Errorf("rows %d: FaultSite source sets a fault without its site", rows)
		}
		if !strings.Contains(src, "#define ARGMAX_FAULT_SITE 513\n") {
			t.Errorf("rows %d: FaultSite source lacks its site id", rows)
		}
	}
}

func TestSampleArgmaxCPU(t *testing.T) {
	tests := []struct {
		name   string
		logits []float32
		want   int32
	}{
		{"finite", []float32{-1, .5, 3.2, 1.1}, 2},
		{"leading_nan", []float32{float32(math.NaN()), 4, 3}, 1},
		{"below_old_sentinel", []float32{-2e20, -3e20}, 0},
		{"all_nan", []float32{float32(math.NaN())}, -1},
		{"all_negative_infinity", []float32{float32(math.Inf(-1))}, -1},
		{"empty", nil, -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := cudasample.SampleArgmaxCPU(tt.logits); got != tt.want {
				t.Fatalf("got %d want %d", got, tt.want)
			}
		})
	}
}
