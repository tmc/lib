package cudacompilecheck

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

func TestSharedLimits(t *testing.T) {
	for _, tt := range []struct {
		arch          string
		static, optin int
	}{
		{"sm_121a", 48 << 10, 99 << 10},
		{"sm_121", 48 << 10, 99 << 10},
		{"sm_120a", 48 << 10, 99 << 10},
		{"sm_90a", 48 << 10, 227 << 10},
		{"sm_90", 48 << 10, 227 << 10},
		{"sm_89", 48 << 10, 99 << 10},
		{"sm_80", 48 << 10, 163 << 10},
	} {
		static, optin, err := SharedLimits(tt.arch)
		if err != nil || static != tt.static || optin != tt.optin {
			t.Errorf("SharedLimits(%s) = %d, %d, %v; want %d, %d", tt.arch, static, optin, err, tt.static, tt.optin)
		}
	}
	for _, arch := range []string{"", "sm_", "compute_90", "sm_1"} {
		if _, _, err := SharedLimits(arch); err == nil {
			t.Errorf("SharedLimits(%q) succeeded", arch)
		}
	}
}

// TestSharedMemoryControls checks the limits against real ptxas output for
// testdata/smem.cu. Every budget is the golden one, which admits whatever
// static shared memory ptxas reported, so only the device limits refuse.
func TestSharedMemoryControls(t *testing.T) {
	const static49216 = "static_49216: 49216 bytes static smem, above the 49152-byte static limit of "
	for _, arch := range archs {
		t.Run(arch, func(t *testing.T) {
			tu := smemTU(t, arch)
			res, err := replay(t).Compile(context.Background(), tu)
			if err != nil {
				t.Fatal(err)
			}
			g := golden(t, tu, res)
			if got := g["static_49216"].SharedMem; got != 49216 {
				t.Fatalf("ptxas reported %d bytes smem for static_49216, want 49216", got)
			}
			if got := g["static_32k_dynamic"].SharedMem; got != 32768 {
				t.Fatalf("ptxas reported %d bytes smem for static_32k_dynamic, want 32768", got)
			}
			_, optin, err := SharedLimits(arch)
			if err != nil {
				t.Fatal(err)
			}
			for _, tt := range []struct {
				name    string
				dynamic int
				over    bool
			}{
				{"no dynamic", 0, false},
				{"within opt-in", 64 << 10, false},
				{"at opt-in", optin - 32768, false},
				{"over opt-in", optin - 32768 + 1, true},
			} {
				t.Run(tt.name, func(t *testing.T) {
					dyn := g["static_32k_dynamic"]
					dyn.DynamicSharedMem = tt.dynamic
					tu.Budgets = map[string]Budget{"static_49216": g["static_49216"], "static_32k_dynamic": dyn}
					_, err := Check(tu, res)
					// nvcc 13.5 compiled static_49216 without complaint;
					// the check must refuse it in every case.
					wantErrs(t, err, static49216+arch)
					overMsg := fmt.Sprintf("static_32k_dynamic: %d bytes smem (32768 static + %d dynamic), above the %d-byte opt-in limit per block of %s",
						32768+tt.dynamic, tt.dynamic, optin, arch)
					if got := strings.Contains(errString(err), overMsg); got != tt.over {
						t.Fatalf("Check = %v; want opt-in refusal %v (%q)", err, tt.over, overMsg)
					}
					if !tt.over && strings.Contains(errString(err), "static_32k_dynamic") {
						t.Fatalf("Check = %v; want static_32k_dynamic admitted", err)
					}
				})
			}
		})
	}
}

// TestDynamicSharedDeviceFunction checks that dynamic shared memory, a
// property of a launch, cannot be budgeted on a device function.
func TestDynamicSharedDeviceFunction(t *testing.T) {
	res := &Result{Arch: "sm_121a", PTXAS: []byte(`ptxas info    : Compiling entry function 'k' for 'sm_121a'
ptxas info    : Function properties for k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers
ptxas info    : Function properties for _Z1hv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
`)}
	tu := &TU{Arch: "sm_121a", Budgets: map[string]Budget{"k": {Registers: 8}, "_Z1hv": {DynamicSharedMem: 1024}}}
	_, err := Check(tu, res)
	wantErrs(t, err, "_Z1hv: dynamic shared memory budgeted for a device function")
}

// TestSharedLimitsUnknownArch checks that an entry compiled for a target
// with no shared memory limits is refused, not passed unchecked.
func TestSharedLimitsUnknownArch(t *testing.T) {
	res := &Result{Arch: "sm_99", PTXAS: []byte(`ptxas info    : Compiling entry function 'k' for 'sm_99'
ptxas info    : Function properties for k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers
`)}
	tu := &TU{Arch: "sm_99", Budgets: map[string]Budget{"k": {Registers: 8}}}
	_, err := Check(tu, res)
	wantErrs(t, err, "k: shared memory limits for sm_99")
}
