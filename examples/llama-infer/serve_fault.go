//go:build faultbench && !llamaaot && !tpu

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"unsafe"

	"github.com/tmc/lib/examples/internal/faultbench"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A faultbench build plants the faults of examples/internal/faultbench,
// as the run's faultbench.Hook says. Each hook changes behaviour only:
// none logs, and none writes to a span, step log or manifest. The hold is
// compiled into serve.cu in every faultbench build, so the module is the
// same whether or not a run delays it.
type serveFaults struct {
	hook  faultbench.Hook
	steps int64
}

var serveFaultsOnce = sync.OnceValues(func() (*serveFaults, error) {
	path := os.Getenv(faultbench.HookEnv)
	if path == "" {
		return nil, fmt.Errorf("a faultbench build needs %s", faultbench.HookEnv)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read faultbench hook: %w", err)
	}
	return parseServeFaults(data)
})

// loadServeFaults returns the run's faults, read once per process.
func loadServeFaults() (*serveFaults, error) { return serveFaultsOnce() }

func parseServeFaults(data []byte) (*serveFaults, error) {
	var h faultbench.Hook
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&h); err != nil {
		return nil, fmt.Errorf("decode faultbench hook: %w", err)
	}
	if h.SpinNanos < 0 || h.DropBucket < 0 || h.SyncEvery < 0 || h.NeighbourMiB < 0 || h.ChunkRows < 0 {
		return nil, fmt.Errorf("faultbench hook %+v has a negative value", h)
	}
	return &serveFaults{hook: h}, nil
}

// serveHoldCUDA defines the hold: every thread of a launch waits
// serve_hold_ns nanoseconds on the device clock before its work. It is
// one line, so the kernels after it keep their line numbers.
const serveHoldCUDA = `__device__ unsigned long long serve_hold_ns; ` +
	`__device__ __forceinline__ void serve_hold() { unsigned long long ns = serve_hold_ns, b, n; if (ns == 0) return; ` +
	`asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); ` +
	`do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n)); } while (n - b < ns); } `

// serveHoldKernels are the kernels that hold: the SwiGLU of each layer,
// in its bf16 and fp8 forms.
var serveHoldKernels = []string{"ServeSwiGLU", "ServeSwiGLUFP8"}

// serveFaultSource returns src with the hold compiled in at the start of
// each of serveHoldKernels. No kernel is added or renamed, and no line
// is added.
func serveFaultSource(src string) (string, error) {
	for n, name := range serveHoldKernels {
		sig := `extern "C" __global__ void ` + name + "("
		if c := strings.Count(src, sig); c != 1 {
			return "", fmt.Errorf("serve.cu has %d definitions of %s", c, name)
		}
		i := strings.Index(src, sig)
		j := strings.Index(src[i:], "{")
		if j < 0 {
			return "", fmt.Errorf("serve.cu: %s has no body", name)
		}
		body := i + j + 1
		src = src[:body] + " serve_hold();" + src[body:]
		if n == 0 {
			src = src[:i] + serveHoldCUDA + src[i:]
		}
	}
	return src, nil
}

// setHold sets the module's hold. A module compiled without the hold,
// such as the PDL build of serve.cu, fails.
func (f *serveFaults) setHold(mod *cuda.Module) error {
	if f == nil {
		return nil
	}
	ns := uint64(f.hook.SpinNanos)
	return mod.WithGlobal("serve_hold_ns", func(d driver.DevicePtr, n uint) error {
		if n != 8 {
			return fmt.Errorf("serve_hold_ns is %d bytes, want 8", n)
		}
		return d.CopyFromHostPtr(unsafe.Pointer(&ns), n)
	})
}

// recapture reports whether the graph of a step of rows rows must be
// captured again rather than replayed.
func (f *serveFaults) recapture(rows int) bool {
	return f != nil && f.hook.DropBucket != 0 && int64(rows) == f.hook.DropBucket
}

// syncDue reports whether this step takes the extra synchronize. It
// counts the steps it is asked about.
func (f *serveFaults) syncDue() bool {
	if f == nil || f.hook.SyncEvery == 0 {
		return false
	}
	f.steps++
	return f.steps%f.hook.SyncEvery == 0
}

// promptRows returns the prompt row limit of a step whose tuned limit is
// limit.
func (f *serveFaults) promptRows(limit int) int {
	if f == nil || f.hook.ChunkRows == 0 {
		return limit
	}
	return min(limit, int(f.hook.ChunkRows))
}
