package ptx_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func TestMergeIntermediateSources(t *testing.T) {
	const section = `.nv_intermediate_source_section {
  .code_block {
    .ir_name: "TileIR"
    .sourceFileName: 2
    .source_begin
    .version 7.0
    .extern .func helper();
    primary text /* {
    .source_end
  }
}`
	const header = `.version 9.4
.target sm_121
.file 1 "scale.go"
.file 2 "scale.tileir"
`
	primary := header + section + `
.extern .func helper();
.visible .entry scale() {
  .loc 1 31 4
  .loc_intermediate 2 3 5
  ret;
}
`
	library := header + strings.Replace(section, "primary text", "library text", 1) + `
.visible .func helper() {
  .loc 1 10 2
  .loc_intermediate 2 1 1
  ret;
}
`
	merged, err := ptx.MergeModules(primary, library, ptx.MergeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(merged, section) || strings.Count(merged, ".nv_intermediate_source_section") != 1 ||
		strings.Count(merged, ".extern .func helper();") != 1 || strings.Contains(merged, "library text") {
		t.Fatalf("merge changed primary source or kept library debug information:\n%s", merged)
	}
	m, err := ptx.ParseString(merged)
	if err != nil {
		t.Fatal(err)
	}
	inst := m.Kernel("helper").Instructions[0]
	if inst.Loc != (ptx.Location{}) || inst.IntermediateLoc != (ptx.Location{}) {
		t.Fatalf("library instruction inherited primary file indices: %+v", inst)
	}
	primaryLoc := m.Kernel("scale").Instructions[0].IntermediateLoc
	if line, ok := m.IntermediateLine(primaryLoc); !ok || line != "    primary text /* {" {
		t.Fatalf("merged primary line = (%q, %v)", line, ok)
	}
}

func TestMergeModules(t *testing.T) {
	primaryMegakernel := `.version 8.0
.target sm_90
.address_size 64

.extern .global .align 4 .b8 I_VideoBuffer[];
.global .align 4 .u32 colors[256];
.global .align 8 .u64 keep_state;

.extern .func (.param .b32 retval) gpu_doom_tick(
	.param .u32 frame
);
.extern .func extra_helper(
	.param .u64 ptr
);

.visible .entry megakernel(
	.param .u32 megakernel_param_0
)
{
	.reg .b32 %r<4>;
	ld.param.u32 %r1, [megakernel_param_0];
	{
		.param .b32 param0;
		st.param.u32 [param0+0], %r1;
		.param .b32 retval0;
		call.uni (retval0), gpu_doom_tick, (param0);
		ld.param.b32 %r2, [retval0+0];
	}
	ret;
}
`

	libraryDoom := `.version 8.5
.target sm_90
.address_size 64

.visible .global .align 4 .b8 I_VideoBuffer[64000];
.visible .global .align 4 .u32 colors[256] = {1, 2, 3, 4};

.visible .func (.param .b32 retval) gpu_doom_tick(
	.param .u32 frame
)
{
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [frame];
	add.s32 %r2, %r1, 1;
	st.param.b32 [retval+0], %r2;
	ret;
}
`

	tests := []struct {
		name           string
		primary        string
		library        string
		opts           ptx.MergeOptions
		wantVersion    string
		wantKernels    []string
		wantSubstrings []string
		forbidSubstrs  []string
		wantErr        string
	}{
		{
			name:        "doom_megakernel_splice_and_version_promotion",
			primary:     primaryMegakernel,
			library:     libraryDoom,
			opts:        ptx.MergeOptions{DropExternFuncs: []string{"extra_helper"}, DropExternGlobals: []string{"I_VideoBuffer", "colors"}},
			wantVersion: "8.5",
			wantKernels: []string{"gpu_doom_tick", "megakernel"},
			wantSubstrings: []string{
				".version 8.5",
				".visible .global .align 4 .b8 I_VideoBuffer[64000];",
				".visible .global .align 4 .u32 colors[256] = {1, 2, 3, 4};",
				".global .align 8 .u64 keep_state;",
			},
			forbidSubstrs: []string{
				".extern .func",
				".extern .global .align 4 .b8 I_VideoBuffer[];",
				"\n.global .align 4 .u32 colors[256];",
				"extra_helper",
			},
		},
		{
			name: "preserve_higher_primary_version",
			primary: `.version 9.0
.target sm_90a
.address_size 64
.extern .func (.param .b32 retval) gpu_doom_tick(.param .u32 frame);
.visible .entry megakernel() {
	ret;
}
`,
			library:     libraryDoom,
			wantVersion: "9.0",
			wantKernels: []string{"gpu_doom_tick", "megakernel"},
			wantSubstrings: []string{
				".version 9.0",
				".target sm_90a",
			},
			forbidSubstrs: []string{
				".extern .func",
			},
		},
		{
			name:    "empty_primary",
			primary: "",
			library: libraryDoom,
			wantErr: "empty PTX input",
		},
		{
			name:    "empty_library",
			primary: primaryMegakernel,
			library: "   \n\t ",
			wantErr: "empty PTX input",
		},
		{
			name:    "missing_version_in_primary",
			primary: ".target sm_90\n.visible .entry k() { ret; }\n",
			library: libraryDoom,
			wantErr: "no .version directive",
		},
		{
			name:    "missing_target_in_library",
			primary: primaryMegakernel,
			library: ".version 8.0\n.visible .func f() { ret; }\n",
			wantErr: "no .target directive",
		},
		{
			name:    "malformed_version",
			primary: ".version 8\n.target sm_90\n.visible .entry k() { ret; }\n",
			library: libraryDoom,
			wantErr: "malformed PTX ISA version",
		},
		{
			name:    "malformed_target",
			primary: ".version 8.0\n.target compute_90\n.visible .entry k() { ret; }\n",
			library: libraryDoom,
			wantErr: "malformed architecture",
		},
		{
			name:    "incompatible_newer_library_target",
			primary: ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n",
			library: ".version 8.0\n.target sm_90\n.address_size 64\n.visible .func f() { ret; }\n",
			wantErr: "incompatible with primary .target",
		},
		{
			name:    "unclosed_brace_in_library",
			primary: primaryMegakernel,
			library: ".version 8.0\n.target sm_90\n.visible .func broken() {\n\tret;\n",
			wantErr: "unclosed brace block",
		},
		{
			name:    "unresolved_branch_in_library",
			primary: primaryMegakernel,
			library: ".version 8.0\n.target sm_90\n.visible .func broken() {\n\tbra $L__missing;\n\tret;\n}\n",
			wantErr: "unresolved branch target",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			merged, err := ptx.MergeModules(tt.primary, tt.library, tt.opts)
			if tt.wantErr != "" {
				if err == nil {
					t.Fatalf("MergeModules() = nil error, want error containing %q", tt.wantErr)
				}
				if !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("MergeModules() error = %v, want substring %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("MergeModules() unexpected error: %v", err)
			}

			mod, err := ptx.ParseString(merged)
			if err != nil {
				t.Fatalf("ParseString(merged) unexpected error: %v", err)
			}
			if mod.Version != tt.wantVersion {
				t.Errorf("merged Version = %q, want %q", mod.Version, tt.wantVersion)
			}
			for _, name := range tt.wantKernels {
				k := mod.Kernel(name)
				if k == nil {
					t.Errorf("merged module missing kernel/func %q", name)
					continue
				}
				if !k.Body {
					t.Errorf("merged module %q has Body=false, want definition with Body=true", name)
				}
			}
			for _, s := range tt.wantSubstrings {
				if !strings.Contains(merged, s) {
					t.Errorf("merged PTX missing expected substring %q\nmerged:\n%s", s, merged)
				}
			}
			for _, s := range tt.forbidSubstrs {
				if strings.Contains(merged, s) {
					t.Errorf("merged PTX still contains forbidden substring %q\nmerged:\n%s", s, merged)
				}
			}

			// Verify library .func precedes primary .entry in the merged output.
			funcIdx := strings.Index(merged, ".visible .func")
			entryIdx := strings.Index(merged, ".visible .entry")
			if funcIdx < 0 || entryIdx < 0 || funcIdx > entryIdx {
				t.Errorf("expected library .func (idx %d) before primary .entry (idx %d) in merged PTX", funcIdx, entryIdx)
			}
		})
	}
}
