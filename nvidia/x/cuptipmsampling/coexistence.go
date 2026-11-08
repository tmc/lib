package cuptipmsampling

import (
	"os"

	"github.com/tmc/lib/nvidia/x/internal/cuptiowner"
)

// ErrCountersOwnedByNsightPerf reports that the NVIDIA Nsight Perf SDK daemon
// (nvidia-nsight-perf) has bound its router.observer socket and exclusively
// owns the GPU hardware performance counters.
var ErrCountersOwnedByNsightPerf = cuptiowner.ErrCountersOwnedByNsightPerf

var (
	nsightPerfGetenv            = os.Getenv
	nsightPerfGlobalRuntimeDirs = cuptiowner.DefaultNsightPerfGlobalRuntimeDirs
)

// CheckNsightPerfCoexistence verifies that nvidia-nsight-perf is not holding
// GPU PM counters via /run/nvidia/nsight-perf/router.observer or
// $XDG_RUNTIME_DIR/nvidia/nsight-perf/router.observer.
func CheckNsightPerfCoexistence() error {
	return cuptiowner.CheckNsightPerfCoexistence("cuptipmsampling", nsightPerfGetenv, nsightPerfGlobalRuntimeDirs)
}
