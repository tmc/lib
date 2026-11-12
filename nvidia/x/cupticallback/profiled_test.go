package cupticallback

import (
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
)

// TestDispatchNotesModuleProfiled checks that a module-profiled callback is
// recorded for its context, whether or not a handler takes the event, and
// that no other callback is.
func TestDispatchNotesModuleProfiled(t *testing.T) {
	const ctx = 0x7201
	data := cupti.ResourceData{Context: ctx}
	p := unsafe.Pointer(&data)
	const noHandler = ^uintptr(0)
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleLoaded), p)
	dispatch(noHandler, cupti.CbDomainDriverApi, uint32(cupti.CbidResourceModuleProfiled), p)
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleProfiled), nil)
	if n := ModulesProfiled(ctx); n != 0 {
		t.Fatalf("ModulesProfiled = %d after callbacks that are not module-profiled", n)
	}
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleProfiled), p)
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleProfiled), p)
	other := cupti.ResourceData{Context: ctx + 1}
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleProfiled), unsafe.Pointer(&other))
	if n, o := ModulesProfiled(ctx), ModulesProfiled(ctx+1); n != 2 || o != 1 {
		t.Fatalf("ModulesProfiled = %d and %d after two callbacks for one context and one for another, want 2 and 1", n, o)
	}
	if n := ModulesProfiled(ctx + 2); n != 0 {
		t.Fatalf("ModulesProfiled of an unnoted context = %d", n)
	}
}
