package cupticallback

import (
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

// profiled records the modules this package was told had loaded while one
// of its subscriptions had the module-profiled callback enabled, by CUPTI
// module id, until it is told they unload.
var profiled struct {
	sync.Mutex
	enabled int // subscriptions with the module-profiled callback enabled
	modules map[driver.Context]map[uint32]bool
}

// setProfiled records that a subscription's module-profiled callback went
// from enabled was to enabled now, and returns now.
func setProfiled(was, now bool) bool {
	if was == now {
		return now
	}
	profiled.Lock()
	defer profiled.Unlock()
	if now {
		profiled.enabled++
	} else {
		profiled.enabled--
	}
	return now
}

// noteResource keeps the record for one resource callback: a module that
// loads while a subscription has the module-profiled callback enabled is
// added, a module about to unload is dropped, and so is every module of a
// context about to be destroyed.
func noteResource(cbid uint32, data *cupti.ResourceData) {
	switch cupti.CallbackIdResource(cbid) {
	case cupti.CbidResourceModuleLoaded:
		profiled.Lock()
		defer profiled.Unlock()
		if profiled.enabled == 0 {
			return
		}
		if profiled.modules == nil {
			profiled.modules = make(map[driver.Context]map[uint32]bool)
		}
		if profiled.modules[data.Context] == nil {
			profiled.modules[data.Context] = make(map[uint32]bool)
		}
		profiled.modules[data.Context][moduleID(data)] = true
	case cupti.CbidResourceModuleUnloadStarting:
		profiled.Lock()
		defer profiled.Unlock()
		delete(profiled.modules[data.Context], moduleID(data))
	case cupti.CbidResourceContextDestroyStarting:
		profiled.Lock()
		defer profiled.Unlock()
		delete(profiled.modules, data.Context)
	}
}

// moduleID returns the CUPTI module id of a module resource callback, and 0
// if the callback carries no descriptor.
func moduleID(data *cupti.ResourceData) uint32 {
	m := *(**cupti.ModuleResourceData)(unsafe.Pointer(&data.ResourceDescriptor))
	if m == nil {
		return 0
	}
	return m.ModuleId
}

// enablesProfiled reports whether a change to cbid of domain, or to every
// callback of domain if all is set, changes the module-profiled callback.
func enablesProfiled(domain cupti.CallbackDomain, cbid uint32, all bool) bool {
	return domain == cupti.CbDomainResource && (all || cbid == uint32(cupti.CbidResourceModuleProfiled))
}

// ProfiledModules returns the number of modules of the CUDA context ctx
// that this package was told had loaded while one of its subscriptions had
// [cupti.CbidResourceModuleProfiled] enabled, and has not been told have
// unloaded. PC sampling cannot attribute samples to a module loaded that
// way; see the package documentation.
//
// It needs both callbacks: a subscription with the module-profiled callback
// enabled and [cupti.CbidResourceModuleLoaded] disabled is told of no load,
// and counts none. Enabling [cupti.CbDomainResource] enables both. A
// subscriber that calls CUPTI directly, in this process or injected into
// it, is not seen either.
//
// A module stops counting when a subscription is told it is about to
// unload, or that its context is about to be destroyed. One that unloads
// with no subscription to tell stays counted, and a context created later
// with the same handle inherits it.
func ProfiledModules(ctx driver.Context) int {
	profiled.Lock()
	defer profiled.Unlock()
	return len(profiled.modules[ctx])
}
