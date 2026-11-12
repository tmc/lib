package cupticallback

import (
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/internal/cuptiowner"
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
	if n := cuptiowner.ModulesProfiled(ctx); n != 0 {
		t.Fatalf("ModulesProfiled = %d after callbacks that are not module-profiled", n)
	}
	dispatch(noHandler, cupti.CbDomainResource, uint32(cupti.CbidResourceModuleProfiled), p)
	if n := cuptiowner.ModulesProfiled(ctx); n != 1 {
		t.Fatalf("ModulesProfiled = %d after one module-profiled callback, want 1", n)
	}
}
