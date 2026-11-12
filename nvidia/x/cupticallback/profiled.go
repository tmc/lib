package cupticallback

import (
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

var profiled struct {
	sync.Mutex
	modules map[driver.Context]uint64
}

// noteModuleProfiled records a module-profiled resource callback for a
// module of ctx.
func noteModuleProfiled(ctx driver.Context) {
	profiled.Lock()
	defer profiled.Unlock()
	if profiled.modules == nil {
		profiled.modules = make(map[driver.Context]uint64)
	}
	profiled.modules[ctx]++
}

// ModulesProfiled returns the number of module-profiled resource callbacks
// this package has delivered for modules of the CUDA context ctx, over the
// life of the process. CUPTI delivers one as a module loads while a
// subscriber has [cupti.CbidResourceModuleProfiled] enabled, and PC sampling
// cannot attribute samples to a module loaded that way; see the package
// documentation.
//
// It counts only callbacks delivered through this package. A subscriber
// that calls CUPTI directly, in this process or injected into it, is not
// seen.
func ModulesProfiled(ctx driver.Context) uint64 {
	profiled.Lock()
	defer profiled.Unlock()
	return profiled.modules[ctx]
}
