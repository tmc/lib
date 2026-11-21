package diag

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

// quarantineKernels share the signature (in, out, n). Each candidate but
// scale misbehaves in one way a quarantine must catch.
const quarantineKernels = `
extern "C" __global__ void scale(const float *in, float *out, unsigned n) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = in[i] * 2.0f;
}

extern "C" __global__ void skip_half(const float *in, float *out, unsigned n) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n / 2) out[i] = in[i] * 2.0f;
}

// oob_near stores one element past out, into the same allocation.
extern "C" __global__ void oob_near(const float *in, float *out, unsigned n) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = in[i] * 2.0f;
	if (i == 0) out[n] = 1.0f;
}

// oob_far stores 64 GiB past out, outside any allocation.
extern "C" __global__ void oob_far(const float *in, float *out, unsigned n) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = in[i] * 2.0f;
	if (i == 0) out[(unsigned long long)1 << 34] = 1.0f;
}

// spin never returns: in[0] is a number, so it always equals itself.
extern "C" __global__ void spin(const float *in, float *out, unsigned n) {
	volatile const float *p = in;
	while (p[0] == p[0]) {
	}
	out[0] = 0.0f;
}
`

const quarantineN = 1024

// quarantineLaunch builds a launch of entry from cm over an input of
// quarantineN floats and an output that fills its allocation exactly, so
// a store past it lands only in the child's guard band.
func quarantineLaunch(t *testing.T, cm *nvrtc.CompiledModule, entry, target string) QuarantineSpec {
	t.Helper()
	schema, err := kernel.NewSchema(
		kernel.Param{Name: "in", IsPointer: true},
		kernel.Param{Name: "out", IsPointer: true},
		kernel.Param{Name: "n", Type: "u32"},
	)
	if err != nil {
		t.Fatal(err)
	}
	a, err := cm.ToArtifact(entry, schema, target)
	if err != nil {
		t.Fatal(err)
	}
	in := make([]byte, 4*quarantineN)
	ref := make([]byte, 4*quarantineN)
	for i := range quarantineN {
		x := float32(i) + 0.25
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(x))
		binary.LittleEndian.PutUint32(ref[4*i:], math.Float32bits(2*x))
	}
	var id [8]byte
	rand.Read(id[:])
	n := make([]byte, 4)
	binary.LittleEndian.PutUint32(n, quarantineN)
	return QuarantineSpec{
		Launch: &ReproLaunch{
			Version: 1, ID: hex.EncodeToString(id[:]), Artifact: a,
			Grid: [3]uint32{quarantineN / 256, 1, 1}, Block: [3]uint32{256, 1, 1},
			Arguments: []Argument{
				{Name: "in", Buffer: true, Address: 0x10000, Size: uint64(len(in))},
				{Name: "out", Buffer: true, Address: 0x20000, Size: uint64(len(ref))},
				{Name: "n", Value: n},
			},
			Allocations: []ReproAllocation{
				{Address: 0x10000, Data: in},
				{Address: 0x20000, Data: make([]byte, len(ref))},
			},
		},
		Outputs:   []string{"out"},
		Reference: map[string][]byte{"out": ref},
		Deadline:  2 * time.Second,
	}
}

// TestQuarantineNative runs four misbehaving candidates and a correct one
// in quarantine on a real GPU. After each, the parent launches scale on its
// own context and checks the output: a candidate must never disturb it.
func TestQuarantineNative(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("set LIB_CUDA_HARDWARE_TEST=1 under gpu-lock")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	dev, err := openQuarantineDevice()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)
	for _, a := range []struct {
		name string
		attr driver.DeviceAttribute
	}{
		{"pageable memory access", driver.DevAttrPageableMemoryAccess},
		{"pageable memory access uses host page tables", driver.DevAttrPageableMemoryAccessUsesHostPageTables},
	} {
		n, err := dev.Attribute(a.attr)
		t.Logf("device attribute %s = %d (err %v)", a.name, n, err)
	}
	cm, err := nvrtc.Compile(quarantineKernels, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	known := quarantineLaunch(t, cm, "scale", target)
	checkParent := func(t *testing.T, when string) {
		t.Helper()
		got, err := known.Launch.Replay(dev, nil)
		if err != nil {
			t.Fatalf("parent launch %s: %v", when, err)
		}
		if string(got["out"]) != string(known.Reference["out"]) {
			t.Fatalf("parent launch %s: wrong output", when)
		}
	}
	checkParent(t, "before any candidate")

	for _, tt := range []struct {
		entry, want string
		check       func(*testing.T, *QuarantineVerdict)
	}{
		{"scale", QuarantinePass, nil},
		{"skip_half", QuarantineUnwritten, func(t *testing.T, v *QuarantineVerdict) {
			if v.UnwrittenElements != quarantineN/2 || v.Unwritten[0] != (QuarantineRange{"out", quarantineN / 2, quarantineN}) {
				t.Errorf("unwritten = %d %+v, want the upper half", v.UnwrittenElements, v.Unwritten)
			}
		}},
		{"oob_near", QuarantineOutOfBounds, func(t *testing.T, v *QuarantineVerdict) {
			// out[n] = 1.0f lands in the guard band after out. Only the
			// bytes that differ from the random guard count: some of
			// [4n, 4n+4).
			s := v.OutOfBounds
			if v.OutOfBoundsBytes == 0 || len(s) != 1 || s[0].Allocation != 1 ||
				s[0].Offset < 4*quarantineN || s[0].Offset+s[0].Length > 4*quarantineN+4 {
				t.Errorf("out of bounds = %d %+v, want bytes right after out", v.OutOfBoundsBytes, v.OutOfBounds)
			}
		}},
		{"oob_far", QuarantineFault, nil},
		{"spin", QuarantineDeadline, func(t *testing.T, v *QuarantineVerdict) {
			// The child's own timer must fire; the parent's kill at
			// Deadline+Startup would also give a deadline verdict.
			if v.Killed {
				t.Error("the parent killed the child: its deadline timer did not fire")
			}
		}},
	} {
		t.Run(tt.entry, func(t *testing.T) {
			spec := quarantineLaunch(t, cm, tt.entry, target)
			start := time.Now()
			v, err := Quarantine(context.Background(), spec, QuarantineConfig{Dir: t.TempDir()})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("verdict %s in %v: %s (pid %d, killed %v)", v.Verdict, time.Since(start).Round(time.Millisecond), v.Reason, v.PID, v.Killed)
			if v.Verdict != tt.want {
				t.Errorf("verdict = %q, want %q; stderr:\n%s", v.Verdict, tt.want, v.Stderr)
			}
			if v.PID == os.Getpid() {
				t.Error("the candidate ran in the parent")
			}
			if tt.check != nil {
				tt.check(t, v)
			}
			checkParent(t, "after "+tt.entry)
		})
	}

	t.Run("sanitizers", func(t *testing.T) {
		path, err := LookTool("")
		if err != nil {
			t.Skipf("compute-sanitizer: %v", err)
		}
		spec := quarantineLaunch(t, cm, "scale", target)
		v, err := Quarantine(context.Background(), spec, QuarantineConfig{
			Dir:           t.TempDir(),
			Sanitizers:    []Tool{Memcheck, Racecheck, Synccheck},
			SanitizerPath: path,
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("verdict %s: %+v", v.Verdict, v.Sanitizers)
		if v.Verdict != QuarantinePass || len(v.Sanitizers) != 3 {
			t.Fatalf("verdict = %q with %d sanitizer runs, want pass with 3", v.Verdict, len(v.Sanitizers))
		}
		for _, s := range v.Sanitizers {
			if !s.Ran || s.Defect {
				t.Errorf("%s: ran=%v defect=%v %s", s.Tool, s.Ran, s.Defect, s.Reason)
			}
		}
		checkParent(t, "after sanitizers")
	})
}
