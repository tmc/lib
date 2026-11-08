package cudaptx_test

import (
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func TestRegBudgetConfigValidate(t *testing.T) {
	tests := []struct {
		name    string
		cfg     cudaptx.RegBudgetConfig
		wantErr bool
	}{
		{
			name: "ValidConfig",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs:      map[string]int{"go_partitioned_vm": 64, "ref_ofa_vm": 128},
				ColdNoInlineFuncs: []string{"gpu_doom_worker_always"},
				DynamicSetMaxNReg: true,
			},
			wantErr: false,
		},
		{
			name: "BoundaryMin16Max255",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"k_min": 16, "k_max": 255},
			},
			wantErr: false,
		},
		{
			name: "EmptyEntryName",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"": 64},
			},
			wantErr: true,
		},
		{
			name: "WhitespaceEntryName",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"   ": 64},
			},
			wantErr: true,
		},
		{
			name: "BelowMinRegs",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"go_partitioned_vm": 15},
			},
			wantErr: true,
		},
		{
			name: "AboveMaxRegs",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"go_partitioned_vm": 256},
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}
}

func TestSpecializeRegBudget(t *testing.T) {
	tests := []struct {
		name              string
		ptx               string
		cfg               cudaptx.RegBudgetConfig
		wantModified      []string
		wantIsolated      []string
		wantEntryMaxRegs  map[string]int
		wantSubstrings    []string
		wantNotSubstrings []string
		wantErr           bool
	}{
		{
			name: "InjectMaxNRegAndIsolateColdFunc",
			ptx: `.version 8.5
.target sm_90a
.address_size 64

.extern .func gpu_doom_worker_always(.param .u32 tid);

.visible .func gpu_doom_worker_always(
	.param .u32 tid
) {
	.reg .b32 %r<4>;
	ld.param.u32 %r1, [tid];
	ret;
}

.visible .entry ref_ofa_vm(
	.param .u64 params_ptr
)
.maxntid 256, 1, 1
.minnctapersm 2
{
	.reg .b32 %r<4>;
	ret;
}

.entry go_partitioned_vm(.param .u64 params_ptr) {
	.reg .b32 %r<4>;
	ret;
}
`,
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{
					"go_partitioned_vm": 64,
					"ref_ofa_vm":        64,
				},
				ColdNoInlineFuncs: []string{"gpu_doom_worker_always"},
				DynamicSetMaxNReg: true,
			},
			wantModified:     []string{"ref_ofa_vm", "go_partitioned_vm"},
			wantIsolated:     []string{"gpu_doom_worker_always"},
			wantEntryMaxRegs: map[string]int{"go_partitioned_vm": 64, "ref_ofa_vm": 64},
			wantSubstrings: []string{
				".maxnreg 64",
				`.pragma "nounroll";`,
				".maxntid 256, 1, 1",
				".minnctapersm 2",
			},
		},
		{
			name: "ReplaceExistingMaxNRegAndIdempotentPragma",
			ptx: `.version 8.5
.target sm_90a
.address_size 64

.visible .func (.param .b32 r) gpu_doom_worker_always(.param .u32 tid) {
	.pragma "nounroll";
	.reg .b32 %r<2>;
	mov.b32 %r1, 0;
	st.param.b32 [r+0], %r1;
	ret;
}

.visible .entry go_partitioned_vm(.param .u64 p)
.maxnreg 128
{
	ret;
}
`,
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs:      map[string]int{"go_partitioned_vm": 64},
				ColdNoInlineFuncs: []string{"gpu_doom_worker_always"},
			},
			wantModified:      []string{"go_partitioned_vm"},
			wantIsolated:      []string{"gpu_doom_worker_always"},
			wantEntryMaxRegs:  map[string]int{"go_partitioned_vm": 64},
			wantSubstrings:    []string{".maxnreg 64", `.pragma "nounroll";`},
			wantNotSubstrings: []string{".maxnreg 128"},
		},
		{
			name: "ExternDeclOnlyNotIsolated",
			ptx: `.version 8.5
.target sm_90a
.address_size 64

.extern .func gpu_doom_worker_always(.param .u32 tid);

.visible .entry other_kernel() {
	ret;
}
`,
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs:      map[string]int{"go_partitioned_vm": 64},
				ColdNoInlineFuncs: []string{"gpu_doom_worker_always"},
			},
			wantModified:      nil,
			wantIsolated:      nil,
			wantEntryMaxRegs:  map[string]int{},
			wantNotSubstrings: []string{".maxnreg", `.pragma "nounroll";`},
		},
		{
			name: "InvalidConfigRejected",
			ptx:  ".version 8.5\n.target sm_90a\n.address_size 64\n",
			cfg: cudaptx.RegBudgetConfig{
				EntryMaxRegs: map[string]int{"bad": 8},
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotPTX, rep, err := cudaptx.SpecializeRegBudget(tc.ptx, tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("SpecializeRegBudget() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if !reflect.DeepEqual(rep.ModifiedEntries, tc.wantModified) {
				t.Errorf("ModifiedEntries = %v, want %v", rep.ModifiedEntries, tc.wantModified)
			}
			if !reflect.DeepEqual(rep.IsolatedColdFuncs, tc.wantIsolated) {
				t.Errorf("IsolatedColdFuncs = %v, want %v", rep.IsolatedColdFuncs, tc.wantIsolated)
			}
			if !reflect.DeepEqual(rep.EntryMaxRegs, tc.wantEntryMaxRegs) {
				t.Errorf("EntryMaxRegs = %v, want %v", rep.EntryMaxRegs, tc.wantEntryMaxRegs)
			}
			for _, sub := range tc.wantSubstrings {
				if !strings.Contains(gotPTX, sub) {
					t.Errorf("specialized PTX missing %q:\n%s", sub, gotPTX)
				}
			}
			for _, bad := range tc.wantNotSubstrings {
				if strings.Contains(gotPTX, bad) {
					t.Errorf("specialized PTX unexpectedly contains %q:\n%s", bad, gotPTX)
				}
			}
			if count := strings.Count(gotPTX, `.pragma "nounroll";`); len(tc.wantIsolated) > 0 && count != len(tc.wantIsolated) {
				t.Errorf("pragma count = %d, want %d", count, len(tc.wantIsolated))
			}

			mod, err := cudaptx.ParseString(gotPTX)
			if err != nil {
				t.Fatalf("ParseString(specializedPTX): %v\n%s", err, gotPTX)
			}
			for entry, wantRegs := range rep.EntryMaxRegs {
				k := mod.Kernel(entry)
				if k == nil {
					t.Fatalf("parsed module missing entry %q", entry)
				}
				if k.Tuning.MaxNReg != wantRegs {
					t.Errorf("entry %q Tuning.MaxNReg = %d, want %d", entry, k.Tuning.MaxNReg, wantRegs)
				}
			}
		})
	}
}

func TestEmitSetMaxNRegPTX(t *testing.T) {
	tests := []struct {
		name    string
		action  string
		regs    int
		want    string
		wantErr bool
	}{
		{
			name:   "Inc64",
			action: "inc",
			regs:   64,
			want:   "setmaxnreg.inc.sync.aligned.u32 64;",
		},
		{
			name:   "Dec40",
			action: "dec",
			regs:   40,
			want:   "setmaxnreg.dec.sync.aligned.u32 40;",
		},
		{
			name:   "Min24",
			action: "dec",
			regs:   24,
			want:   "setmaxnreg.dec.sync.aligned.u32 24;",
		},
		{
			name:   "Max256",
			action: "inc",
			regs:   256,
			want:   "setmaxnreg.inc.sync.aligned.u32 256;",
		},
		{
			name:    "InvalidAction",
			action:  "set",
			regs:    64,
			wantErr: true,
		},
		{
			name:    "BelowMin24",
			action:  "dec",
			regs:    16,
			wantErr: true,
		},
		{
			name:    "AboveMax256",
			action:  "inc",
			regs:    264,
			wantErr: true,
		},
		{
			name:    "NotMultipleOf8",
			action:  "inc",
			regs:    60,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cudaptx.EmitSetMaxNRegPTX(tc.action, tc.regs)
			if (err != nil) != tc.wantErr {
				t.Fatalf("EmitSetMaxNRegPTX(%q, %d) error = %v, wantErr %v", tc.action, tc.regs, err, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("EmitSetMaxNRegPTX(%q, %d) = %q, want %q", tc.action, tc.regs, got, tc.want)
			}
		})
	}
}
