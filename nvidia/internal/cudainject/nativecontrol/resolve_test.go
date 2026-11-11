package nativecontrol_test

import (
	"runtime"
	"testing"
)

// moduleResolution is the producer's account of the code handles it
// resolved through the driver. The outcomes partition the attempts.
type moduleResolution struct {
	Attempts      uint64 `json:"attempts"`
	Resolved      uint64 `json:"resolved"`
	NoDriver      uint64 `json:"no_driver"`
	NoRuntime     uint64 `json:"no_runtime"`
	RuntimeError  uint64 `json:"runtime_error"`
	DriverError   uint64 `json:"driver_error"`
	UnknownModule uint64 `json:"unknown_module"`
	TableFull     uint64 `json:"table_full"`
	Unclassified  uint64 `json:"unclassified"`
	Seeded        uint64 `json:"seeded"`
	SeedFailed    uint64 `json:"seed_failed"`
}

// TestModuleResolution drives the launches the load chain cannot place: the
// kernels of a lazily loaded module other than the one whose launch loaded
// it, which is every runtime kernel but the first of its module, and driver
// handles found by calls the producer does not follow. Each must carry the
// module the driver says holds it. A handle the driver cannot place carries
// none, and is counted rather than silent. Each handle costs one resolution,
// not one per launch.
//
// A runtime launch may name a CUkernel rather than a host stub, as nvcc 13
// compiles <<<>>>, and it must be placed through the kernel's library. A
// handle one domain failed to place must still be asked about by the other.
//
// The symtab arm finds the runtime in the harness's static symbol table, as
// it must for a runtime linked statically into an executable, which exports
// nothing to dlsym.
func TestModuleResolution(t *testing.T) {
	for _, lookup := range []string{"dlsym", "symtab"} {
		t.Run(lookup, func(t *testing.T) {
			if lookup == "symtab" && runtime.GOOS != "linux" {
				t.Skip("the symbol-table lookup reads ELF files")
			}
			result, status, captures := runEnv(t, []string{"CUDAPROF_MODULES=1", "CUDAPROF_TEST_RUNTIME_LOOKUP=" + lookup}, "module-resolve")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			if result.Fired != 38 || result.Offered != 15 {
				t.Fatalf("stub delivered %d callbacks and %d kernels, want 38 and 15", result.Fired, result.Offered)
			}
			// Seven handles, two calls into the fakes each: the seed of the
			// first stub and six resolutions. A relaunch must find its answer
			// in the table. Then two each for the runtime's CUkernel, the
			// driver's stub and the runtime's stub, and one for the handle
			// that is neither; the driver's CUkernel finds the runtime's answer.
			if result.ResolverCalls != 21 {
				t.Errorf("resolver calls = %d, want 21: one resolution per handle and domain", result.ResolverCalls)
			}
			c := only(t, captures)
			got := map[uint32]uint32{}
			for _, k := range c.moduleKernels {
				got[k.Correlation] = k.ModuleID
			}
			tests := []struct {
				name        string
				correlation uint32
				want        uint32
			}{
				{"stub whose launch loaded the module", 201, 22},
				{"second stub of a lazily loaded module", 202, 22},
				{"third stub, launched through cudaLaunchKernelExC", 203, 22},
				{"second stub relaunched", 204, 22},
				{"first stub relaunched", 205, 22},
				{"stub of an eagerly loaded module", 206, 0},
				{"that stub relaunched", 207, 0},
				{"function of a tracked module", 208, 24},
				{"kernel of a tracked library", 209, 25},
				{"handle the driver does not know", 210, 0},
				{"CUkernel named by a runtime launch", 211, 25},
				{"that CUkernel named by a driver launch", 212, 25},
				{"stub named by a driver launch", 213, 0},
				{"that stub named by a runtime launch", 214, 22},
				{"runtime handle that is neither a stub nor a CUkernel", 215, 0},
			}
			for _, tt := range tests {
				m, ok := got[tt.correlation]
				if !ok {
					t.Errorf("%s: no kernel record with correlation %d", tt.name, tt.correlation)
					continue
				}
				if m != tt.want {
					t.Errorf("%s: module_id = %d, want %d", tt.name, m, tt.want)
				}
			}
			if c.finalized == nil || c.finalized.ModuleResolution == nil {
				t.Fatal("finalized record carries no module_resolution")
			}
			r := *c.finalized.ModuleResolution
			want := moduleResolution{Attempts: 10, Resolved: 6, DriverError: 2, UnknownModule: 1, Unclassified: 1, Seeded: 1}
			if r != want {
				t.Errorf("module_resolution = %+v, want %+v", r, want)
			}
			if sum := r.Resolved + r.NoDriver + r.NoRuntime + r.RuntimeError + r.DriverError + r.UnknownModule + r.TableFull + r.Unclassified; sum != r.Attempts {
				t.Errorf("outcomes sum to %d, attempts %d", sum, r.Attempts)
			}
		})
	}
}
