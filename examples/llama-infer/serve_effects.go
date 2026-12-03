//go:build !tpu

package main

import (
	"errors"
	"slices"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// A serveParamEffect is how a serve.cu kernel accesses what one of its
// parameters points to.
type serveParamEffect struct {
	access      mega.AccessMode // cudapdl.AccessNone for a scalar
	afterWait   bool            // only after griddepcontrol.wait
	nonCoherent bool            // a const __restrict__ pointer or __ldg load
}

const (
	sR  = mega.AccessRead
	sRW = mega.AccessReadWrite
)

// serveKernelEffects lists, for each serve.cu kernel in the serve.pdl
// build, the effects of its parameters in order. A const pointer is read
// and any other pointer is read and written. TestServeKernelEffects derives
// the table from serve.cu.
var serveKernelEffects = map[string][]serveParamEffect{
	"ServeArgmax":              {{sR, true, false}, {sR, true, false}, {sRW, true, false}, {}},
	"ServeAttention4":          {{sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, false, false}, {sR, true, false}, {sR, true, false}, {sRW, true, false}, {sRW, true, false}, {}, {}, {}, {}, {}, {}, {}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}},
	"ServeAttention8":          {{sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, false, false}, {sR, true, false}, {sR, true, false}, {sRW, true, false}, {sRW, true, false}, {}, {}, {}, {}, {}, {}, {}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}},
	"ServeAttentionCombine":    {{sR, true, false}, {sR, false, false}, {sRW, true, false}, {}, {}, {}, {}},
	"ServeEmbed":               {{sR, false, false}, {sR, false, false}, {sRW, false, false}, {}},
	"ServePrefillAttention":    {{sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, false, false}, {sRW, true, false}, {}, {}, {}, {}, {}, {}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}},
	"ServePrefillAttention128": {{sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, false, false}, {sRW, true, false}, {}, {}, {}, {}, {}, {}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}},
	"ServeQuantRowsBF16ToFP8":  {{sR, true, false}, {sR, true, false}, {sR, true, false}, {}, {sRW, true, false}, {sRW, true, false}, {}, {}},
	"ServeRMSNorm":             {{sR, true, false}, {sR, false, false}, {sR, true, false}, {sRW, true, false}, {}, {}},
	"ServeRMSNormFP8":          {{sRW, true, false}, {sR, false, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}, {sRW, true, false}, {sRW, true, false}, {}, {}},
	"ServeRoPEStore":           {{sRW, true, false}, {sR, true, false}, {sR, false, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {}, {sRW, true, false}, {sRW, true, false}, {}, {}, {}, {}, {}, {}},
	"ServeScaleLogitsFP8":      {{sRW, true, false}, {sR, true, false}, {sR, true, false}, {}},
	"ServeSwiGLU":              {{sR, true, false}, {sRW, true, false}, {}},
	"ServeSwiGLUFP8":           {{sR, true, false}, {sR, true, false}, {sR, true, false}, {sR, true, false}, {sRW, true, false}, {sRW, true, false}, {}},
}

// errServeTraced stops a launch that a serveTrace has recorded.
var errServeTraced = errors.New("launch recorded, not run")

// A serveTrace records the launches of a step without running them, so
// that cudapdl.CheckStream can check the step before it runs.
type serveTrace struct {
	launches []serveTraced
}

type serveTraced struct {
	name         string
	programmatic bool
	gemm         bool // a cuBLASLt matmul, D = X W (+ D if accumulate)
	accumulate   bool
	args         []any
}

// kernel records a launch of the serve.cu kernel name, or of another
// kernel if name is not one, with args.
func (t *serveTrace) kernel(name string, programmatic bool, args []any) {
	t.launches = append(t.launches, serveTraced{name: name, programmatic: programmatic, args: slices.Clone(args)})
}

// gemm records a cuBLASLt matmul that reads x and w and writes d.
func (t *serveTrace) gemm(x, w, d driver.DevicePtr, accumulate bool) {
	t.launches = append(t.launches, serveTraced{name: "cublaslt_gemm", gemm: true, accumulate: accumulate, args: []any{x, w, d}})
}

// stream returns the recorded launches as cudapdl stream launches. A
// raw device pointer argument is given the allocation of any recorded
// argument whose allocation holds it. A kernel serveKernelEffects does
// not list, or lists with another parameter count, reads and writes
// every pointer argument from its start.
func (t *serveTrace) stream() []mega.StreamLaunch {
	var allocs cuda.Allocations
	for _, l := range t.launches {
		for _, arg := range l.args {
			if a, ok := arg.(interface {
				Allocation() (driver.DevicePtr, uint64)
			}); ok {
				if base, bytes := a.Allocation(); base != 0 {
					allocs.Add(base, bytes)
				}
			}
		}
	}
	launches := make([]mega.StreamLaunch, len(t.launches))
	for i, tl := range t.launches {
		effects, known := serveKernelEffects[tl.name]
		known = known && len(effects) == len(tl.args)
		l := mega.StreamLaunch{
			Name:         tl.name,
			Programmatic: tl.programmatic,
			Waits:        known && slices.Contains(servePDLKernels, tl.name),
		}
		for j, arg := range tl.args {
			r, ok := allocs.ArgRange(arg)
			if !ok {
				continue
			}
			a := mega.StreamAccess{Range: r, Access: sRW}
			switch {
			case tl.gemm && j < 2:
				a.Access = sR
			case tl.gemm && !tl.accumulate:
				a.Access = mega.AccessWrite
			case known:
				e := effects[j]
				a.Access, a.AfterWait, a.NonCoherent = e.access, e.afterWait, e.nonCoherent
			}
			l.Accesses = append(l.Accesses, a)
		}
		launches[i] = l
	}
	return launches
}

// check returns an error describing each hazard in the recorded launches.
func (t *serveTrace) check() error {
	var errs []error
	for _, h := range mega.CheckStream(t.stream()) {
		errs = append(errs, errors.New(h.String()))
	}
	return errors.Join(errs...)
}
