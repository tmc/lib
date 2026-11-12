package cuptiowner

import "sync"

var profiled struct {
	sync.Mutex
	modules map[uintptr]uint64
}

// NoteModuleProfiled records that CUPTI delivered a module-profiled
// resource callback for a module of the CUDA context ctx. CUPTI delivers
// one as a module loads while a subscriber has that callback enabled, and
// PC sampling cannot attribute samples to a module loaded that way.
func NoteModuleProfiled(ctx uintptr) {
	profiled.Lock()
	defer profiled.Unlock()
	if profiled.modules == nil {
		profiled.modules = make(map[uintptr]uint64)
	}
	profiled.modules[ctx]++
}

// ModulesProfiled returns the number of module-profiled callbacks noted for
// ctx. It counts only callbacks delivered through a cooperating package: a
// subscriber that calls CUPTI directly, in this process or injected into
// it, is not seen.
func ModulesProfiled(ctx uintptr) uint64 {
	profiled.Lock()
	defer profiled.Unlock()
	return profiled.modules[ctx]
}
