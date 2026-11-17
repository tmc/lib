package kernel_test

import (
	"fmt"
	"regexp"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestFaultString(t *testing.T) {
	tests := []struct {
		f    kernel.Fault
		want string
	}{
		{0, "no fault"},
		{kernel.FaultNonFinite, "non-finite value"},
		{kernel.FaultInvalidArgument, "invalid argument"},
		{kernel.FaultOutOfRange, "index out of range"},
		{kernel.FaultNonFinite | kernel.FaultOutOfRange, "non-finite value|index out of range"},
		{kernel.FaultInvalidArgument | 8, "invalid argument|0x8"},
		{1 << 31, "0x80000000"},
	}
	for _, tt := range tests {
		if got := tt.f.String(); got != tt.want {
			t.Errorf("Fault(%#x).String() = %q, want %q", uint32(tt.f), got, tt.want)
		}
	}
}

func TestFaultErr(t *testing.T) {
	if err := kernel.Fault(0).Err(); err != nil {
		t.Errorf("Fault(0).Err() = %v, want nil", err)
	}
	err := kernel.FaultNonFinite.Err()
	if err == nil || err.Error() != "device fault: non-finite value" {
		t.Errorf("FaultNonFinite.Err() = %v", err)
	}
}

func TestFirstFault(t *testing.T) {
	tests := []struct {
		word int32
		site uint16
		f    kernel.Fault
	}{
		{0, 0, 0},
		{3<<8 | 1, 3, kernel.FaultNonFinite},
		{65535<<8 | 4, 65535, kernel.FaultOutOfRange},
		{1<<8 | 2, 1, kernel.FaultInvalidArgument},
	}
	for _, tt := range tests {
		site, f := kernel.FirstFault(tt.word)
		if site != tt.site || f != tt.f {
			t.Errorf("FirstFault(%#x) = %d, %v; want %d, %v", tt.word, site, f, tt.site, tt.f)
		}
	}
}

// TestFaultSourceBits checks that the bit values FaultSource defines for
// device code are the Go constants.
func TestFaultSourceBits(t *testing.T) {
	want := map[string]kernel.Fault{
		"CUDAKERNEL_FAULT_NON_FINITE":       kernel.FaultNonFinite,
		"CUDAKERNEL_FAULT_INVALID_ARGUMENT": kernel.FaultInvalidArgument,
		"CUDAKERNEL_FAULT_OUT_OF_RANGE":     kernel.FaultOutOfRange,
	}
	defs := regexp.MustCompile(`(?m)^#define (CUDAKERNEL_FAULT_\w+) (\d+)$`).FindAllStringSubmatch(kernel.FaultSource, -1)
	if len(defs) != len(want) {
		t.Fatalf("FaultSource defines %d bits, want %d", len(defs), len(want))
	}
	for _, d := range defs {
		v, err := strconv.ParseUint(d[2], 10, 32)
		if err != nil {
			t.Fatal(err)
		}
		w, ok := want[d[1]]
		if !ok {
			t.Errorf("FaultSource defines unknown %s", d[1])
			continue
		}
		if kernel.Fault(v) != w {
			t.Errorf("%s = %d, want %d", d[1], v, w)
		}
	}
}

// TestFaultSourceCompiles compiles a kernel that uses both helpers, with
// FaultSource prepended twice as two generated kernels in one source would
// prepend it.
func TestFaultSourceCompiles(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	src := kernel.FaultSource + kernel.FaultSource + `
extern "C" __global__ void probe(float* out, int* fault) {
    if (cudakernel_faulted(fault)) return;
    if (!isfinite(out[0])) cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);
    if (out[0] < 0.0f) cudakernel_fault_at(fault, CUDAKERNEL_FAULT_OUT_OF_RANGE, 7);
}
`
	if _, err := cudatest.CompileSource(src, major, minor); err != nil {
		t.Fatalf("FaultSource does not compile: %v", err)
	}
}

func ExampleFault() {
	// word is the int32 a kernel built with its fault option wrote.
	var word int32 = 1
	if err := kernel.Fault(word).Err(); err != nil {
		fmt.Println(err)
	}
	// Output: device fault: non-finite value
}
