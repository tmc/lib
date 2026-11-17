package cuptix

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

// deliver hands dispatch one resource callback for module id of ctx,
// addressed to no handler: the record must not depend on one taking the
// event.
func deliver(ctx driver.Context, cbid cupti.CallbackIdResource, id uint32) {
	module := cupti.ModuleResourceData{ModuleId: id}
	data := cupti.ResourceData{Context: ctx}
	*(**cupti.ModuleResourceData)(unsafe.Pointer(&data.ResourceDescriptor)) = &module
	dispatch(^uintptr(0), cupti.CbDomainResource, uint32(cbid), unsafe.Pointer(&data))
}

// TestProfiledModules checks which module loads are recorded: those
// delivered while a subscription has the module-profiled callback enabled,
// by any of the three enable calls, and no others.
func TestProfiledModules(t *testing.T) {
	const (
		resource = cupti.CbDomainResource
		profiled = uint32(cupti.CbidResourceModuleProfiled)
		loaded   = uint32(cupti.CbidResourceModuleLoaded)
	)
	errEnable := errors.New("fake enable")
	tests := []struct {
		name  string
		setup func(t *testing.T, f *fakeLayer, s *Subscription)
		want  int // of two loads delivered after setup
	}{
		{"nothing enabled", func(t *testing.T, f *fakeLayer, s *Subscription) {}, 0},
		{"resource domain", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
		}, 2},
		{"all domains", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableAllDomains(true))
		}, 2},
		{"module-profiled callback", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableCallback(resource, profiled, true))
		}, 2},
		{"module-loaded callback alone", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableCallback(resource, loaded, true))
		}, 0},
		{"another domain", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(cupti.CbDomainDriverApi, true))
		}, 0},
		{"the same id in another domain", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableCallback(cupti.CbDomainDriverApi, profiled, true))
		}, 0},
		{"domain enabled then disabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableDomain(resource, false))
		}, 0},
		{"all domains enabled then disabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableAllDomains(true))
			must(t, s.EnableAllDomains(false))
		}, 0},
		{"domain enabled, callback disabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableCallback(resource, profiled, false))
		}, 0},
		{"domain enabled, another callback disabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableCallback(resource, loaded, false))
		}, 2},
		{"domain enabled, another domain disabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableDomain(cupti.CbDomainDriverApi, false))
		}, 2},
		{"enabled twice, disabled once", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableCallback(resource, profiled, true))
			must(t, s.EnableCallback(resource, profiled, false))
		}, 0},
		{"enable refused", func(t *testing.T, f *fakeLayer, s *Subscription) {
			f.enableErr = errEnable
			for _, err := range []error{s.EnableDomain(resource, true), s.EnableCallback(resource, profiled, true), s.EnableAllDomains(true)} {
				if !errors.Is(err, errEnable) {
					t.Fatalf("enable = %v, want the fake's error", err)
				}
			}
		}, 0},
		{"disable refused", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			f.enableErr = errEnable
			for _, err := range []error{s.EnableDomain(resource, false), s.EnableCallback(resource, profiled, false), s.EnableAllDomains(false)} {
				if !errors.Is(err, errEnable) {
					t.Fatalf("disable = %v, want the fake's error", err)
				}
			}
		}, 2},
		{"unsubscribed", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			must(t, s.Unsubscribe())
		}, 0},
		{"unsubscribe refused", func(t *testing.T, f *fakeLayer, s *Subscription) {
			must(t, s.EnableDomain(resource, true))
			f.unsubErr = errFakeUnsubscribe
			if err := s.Unsubscribe(); !errors.Is(err, errFakeUnsubscribe) {
				t.Fatalf("Unsubscribe = %v, want the fake's error", err)
			}
			f.unsubErr = nil
		}, 2},
		{"another subscription still enabled", func(t *testing.T, f *fakeLayer, s *Subscription) {
			other, err := Subscribe(CallbackOptions{AllowMultiple: true, Name: "other"}, HandlerFunc(func(*Event) {}))
			must(t, err)
			t.Cleanup(func() { must(t, other.Unsubscribe()) })
			must(t, other.EnableDomain(resource, true))
			must(t, s.EnableDomain(resource, true))
			must(t, s.EnableDomain(resource, false))
		}, 2},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFake(t, 130500, true)
			s, err := Subscribe(CallbackOptions{AllowMultiple: true, Name: "test"}, HandlerFunc(func(*Event) {}))
			must(t, err)
			ctx := driver.Context(0x7200 + 2*i)
			tt.setup(t, f, s)
			// Not loads: the callback CUPTI delivers per launch, a load
			// in another domain, and a load with no data.
			deliver(ctx, cupti.CbidResourceModuleProfiled, 1)
			data := cupti.ResourceData{Context: ctx}
			dispatch(^uintptr(0), cupti.CbDomainDriverApi, loaded, unsafe.Pointer(&data))
			dispatch(^uintptr(0), resource, loaded, nil)
			if n := ProfiledModules(ctx); n != 0 {
				t.Fatalf("ProfiledModules = %d before any load", n)
			}
			deliver(ctx, cupti.CbidResourceModuleLoaded, 1)
			deliver(ctx, cupti.CbidResourceModuleLoaded, 2)
			if n := ProfiledModules(ctx); n != tt.want {
				t.Errorf("ProfiledModules = %d after two loads, want %d", n, tt.want)
			}
			if n := ProfiledModules(ctx + 1); n != 0 {
				t.Errorf("ProfiledModules of a context with no load = %d", n)
			}
			must(t, s.Unsubscribe())
		})
	}
	// With every subscription gone, a load is not recorded.
	if n := enabledProfiled(); n != 0 {
		t.Fatalf("%d subscriptions still counted as enabling the module-profiled callback", n)
	}
	const after = 0x72f0
	deliver(after, cupti.CbidResourceModuleLoaded, 1)
	if n := ProfiledModules(after); n != 0 {
		t.Fatalf("ProfiledModules = %d for a load with no subscription", n)
	}
}

func enabledProfiled() int {
	profiled.Lock()
	defer profiled.Unlock()
	return profiled.enabled
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// TestProfiledModulesForgets checks that a recorded module stops counting
// when it is about to unload or its context is about to be destroyed,
// whatever is enabled by then, and that nothing else is forgotten with it.
func TestProfiledModulesForgets(t *testing.T) {
	newFake(t, 130500, true)
	s, err := Subscribe(CallbackOptions{Name: "test"}, HandlerFunc(func(*Event) {}))
	must(t, err)
	must(t, s.EnableDomain(cupti.CbDomainResource, true))
	const a, b = driver.Context(0x7300), driver.Context(0x7301)
	for _, id := range []uint32{1, 2, 3} {
		deliver(a, cupti.CbidResourceModuleLoaded, id)
		deliver(b, cupti.CbidResourceModuleLoaded, id)
	}
	// A module with no descriptor is one module, whatever its id.
	data := cupti.ResourceData{Context: a}
	dispatch(^uintptr(0), cupti.CbDomainResource, uint32(cupti.CbidResourceModuleLoaded), unsafe.Pointer(&data))
	must(t, s.Unsubscribe())
	check := func(when string, wantA, wantB int) {
		t.Helper()
		if na, nb := ProfiledModules(a), ProfiledModules(b); na != wantA || nb != wantB {
			t.Fatalf("%s: ProfiledModules = %d and %d, want %d and %d", when, na, nb, wantA, wantB)
		}
	}
	check("after the loads", 4, 3)
	deliver(a, cupti.CbidResourceModuleUnloadStarting, 2)
	check("after one unload", 3, 3)
	deliver(a, cupti.CbidResourceModuleUnloadStarting, 2)
	deliver(a, cupti.CbidResourceModuleUnloadStarting, 9)
	check("after unloads of modules not recorded", 3, 3)
	dispatch(^uintptr(0), cupti.CbDomainDriverApi, uint32(cupti.CbidResourceModuleUnloadStarting), unsafe.Pointer(&data))
	dispatch(^uintptr(0), cupti.CbDomainDriverApi, uint32(cupti.CbidResourceContextDestroyStarting), unsafe.Pointer(&data))
	check("after the same ids in another domain", 3, 3)
	dispatch(^uintptr(0), cupti.CbDomainResource, uint32(cupti.CbidResourceModuleUnloadStarting), unsafe.Pointer(&data))
	check("after the unload of the module with no descriptor", 2, 3)
	deliver(a, cupti.CbidResourceContextCreated, 1)
	check("after a context was created", 2, 3)
	deliver(b, cupti.CbidResourceContextDestroyStarting, 0)
	check("after one context was destroyed", 2, 0)
	deliver(a, cupti.CbidResourceModuleUnloadStarting, 1)
	deliver(a, cupti.CbidResourceModuleUnloadStarting, 3)
	check("after every unload", 0, 0)
}
