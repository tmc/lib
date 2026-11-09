package cudatracehost

import (
	"slices"
	"testing"
)

func TestDefaultSymbolsIncludeGraphLaunch(t *testing.T) {
	for _, tt := range []struct{ layer, graph string }{
		{"driver", "cuGraphLaunch"},
		{"runtime", "cudaGraphLaunch"},
	} {
		syms := DefaultSymbols(tt.layer)
		if !slices.Contains(syms, tt.graph) {
			t.Errorf("DefaultSymbols(%q) = %v, missing %s: graph-replayed steps would show no launch", tt.layer, syms, tt.graph)
		}
		seen := map[string]bool{}
		for _, s := range syms {
			if seen[s] {
				t.Errorf("DefaultSymbols(%q): duplicate %s", tt.layer, s)
			}
			seen[s] = true
			if _, layer, ok := Arguments(s); !ok || layer != tt.layer {
				t.Errorf("DefaultSymbols(%q): %s has layer %q, ok %v", tt.layer, s, layer, ok)
			}
		}
		if ThreadBudget(len(syms)) < 8 {
			t.Errorf("DefaultSymbols(%q): %d symbols leave a thread budget of %d", tt.layer, len(syms), ThreadBudget(len(syms)))
		}
	}
	if DefaultSymbols("both") != nil {
		t.Error("DefaultSymbols accepted an unknown layer")
	}
}

func TestArguments(t *testing.T) {
	for _, tt := range []struct {
		symbol, layer string
		slots         int
	}{
		{"cuGraphLaunch", "driver", 2},
		{"cuLaunchKernel", "driver", 11},
		{"cuLaunchKernelEx", "driver", 4},
		{"cuEventRecord", "driver", 2},
		{"cuStreamQuery", "driver", 1},
		{"cuCtxSynchronize", "driver", 0},
		{"cudaGraphLaunch", "runtime", 2},
		{"cudaLaunchKernel", "runtime", 8},
	} {
		n, layer, ok := Arguments(tt.symbol)
		if !ok || n != tt.slots || layer != tt.layer {
			t.Errorf("Arguments(%s) = %d, %q, %v; want %d, %q", tt.symbol, n, layer, ok, tt.slots, tt.layer)
		}
	}
	for _, s := range []string{"cuGraphLaunch_ptsz", "cuLaunchKernel_ptsz", "cuMemcpyHtoD"} {
		if _, _, ok := Arguments(s); ok {
			t.Errorf("Arguments(%s) accepted an unsupported symbol", s)
		}
	}
}

// TestFetchArgs checks slot placement against the SysV and AAPCS64 contracts
// documented by cudaprobe.Decode: six registers then stack slots from entry
// rsp+8 on amd64, eight registers then stack slots from entry sp on arm64.
func TestFetchArgs(t *testing.T) {
	for _, tt := range []struct {
		arch string
		n    int
		want string
	}{
		{"amd64", 2, "a0=%di:u64 a1=%si:u64"},
		{"arm64", 2, "a0=%x0:u64 a1=%x1:u64"},
		{"amd64", 4, "a0=%di:u64 a1=%si:u64 a2=%dx:u64 a3=%cx:u64"},
		{"arm64", 4, "a0=%x0:u64 a1=%x1:u64 a2=%x2:u64 a3=%x3:u64"},
		{"amd64", 11, "a0=%di:u64 a1=%si:u64 a2=%dx:u64 a3=%cx:u64 a4=%r8:u64 a5=%r9:u64 a6=+8(%sp):u64 a7=+16(%sp):u64 a8=+24(%sp):u64 a9=+32(%sp):u64 a10=+40(%sp):u64"},
		{"arm64", 11, "a0=%x0:u64 a1=%x1:u64 a2=%x2:u64 a3=%x3:u64 a4=%x4:u64 a5=%x5:u64 a6=%x6:u64 a7=%x7:u64 a8=+0(%sp):u64 a9=+8(%sp):u64 a10=+16(%sp):u64"},
		{"amd64", 0, ""},
	} {
		if got := fetchArgs(tt.n, tt.arch); got != tt.want {
			t.Errorf("fetchArgs(%d, %s) =\n%s\nwant\n%s", tt.n, tt.arch, got, tt.want)
		}
	}
}
