package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/libclang"
	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func testLibclangPath(t *testing.T) string {
	t.Helper()
	if p := os.Getenv("CUDABIND_LIBCLANG"); p != "" {
		if lib, err := libclang.Open(p); err == nil {
			if _, err := os.Stat(filepath.Join(lib.ResourceDir(), "include", "__clang_cuda_runtime_wrapper.h")); err == nil {
				return p
			}
		}
	}
	if lib, err := libclang.Open(""); err == nil {
		if _, err := os.Stat(filepath.Join(lib.ResourceDir(), "include", "__clang_cuda_runtime_wrapper.h")); err == nil {
			return lib.Path()
		}
	}
	if runtime.GOOS == "darwin" {
		for _, candidate := range []string{
			"/Library/Developer/CommandLineTools/usr/lib/libclang.dylib",
			"/Applications/Xcode.app/Contents/Frameworks/libclang.dylib",
		} {
			if lib, err := libclang.Open(candidate); err == nil {
				if _, err := os.Stat(filepath.Join(lib.ResourceDir(), "include", "__clang_cuda_runtime_wrapper.h")); err == nil {
					return candidate
				}
			}
		}
	}
	t.Skip("no libclang with CUDA wrapper headers available")
	return ""
}

// compileAndTestGenerated runs `go test -count=1 .` on a temporary module
// directory containing generated cudabind files against the local repository
// nvidia modules. baseWorkFile must be obtained via cmdwork.WorkspaceFile(t)
// before calling t.Chdir to a temporary directory.
func compileAndTestGenerated(t *testing.T, baseWorkFile, pkgDir string) {
	t.Helper()
	realPkgDir := pkgDir
	if r, err := filepath.EvalSymlinks(pkgDir); err == nil {
		realPkgDir = r
	}
	goMod := "module tileirgen\n\ngo 1.27.0\n\nrequire github.com/tmc/lib/nvidia v0.1.0\n"
	if err := os.WriteFile(filepath.Join(realPkgDir, "go.mod"), []byte(goMod), 0o600); err != nil {
		t.Fatal(err)
	}
	baseWork, err := os.ReadFile(baseWorkFile)
	if err != nil {
		t.Fatal(err)
	}
	workContents := string(baseWork) + fmt.Sprintf("\nuse %q\n", realPkgDir)
	workFile := filepath.Join(t.TempDir(), "go.work")
	if err := os.WriteFile(workFile, []byte(workContents), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "test", "-count=1", ".")
	cmd.Dir = realPkgDir
	env := make([]string, 0, len(os.Environ())+1)
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "PWD=") {
			continue
		}
		env = append(env, kv)
	}
	cmd.Env = append(env, "GOWORK="+workFile)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go test on generated package failed: %v\n%s", err, out)
	}
}

func findFuncDecl(t *testing.T, src []byte, name string) *ast.FuncDecl {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), "gen.go", src, 0)
	if err != nil {
		t.Fatalf("parse generated Go: %v\n%s", err, src)
	}
	for _, d := range f.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == name {
			return fn
		}
	}
	return nil
}

func paramNames(fn *ast.FuncDecl) []string {
	var out []string
	for _, field := range fn.Type.Params.List {
		for _, id := range field.Names {
			out = append(out, id.Name)
		}
	}
	return out
}

func TestTileCLIFlagsAndResolution(t *testing.T) {
	t.Run("valid_flags", func(t *testing.T) {
		for _, args := range [][]string{
			{"-type", "mod", "a.cu"},
			{"-type", "mod", "-output", "auto", "a.cu"},
			{"-type", "mod", "-output", "ptx", "a.cu"},
			{"-type", "mod", "-output", "cubin", "a.cu"},
			{"-type", "mod", "-output", "tileir", "a.cu"},
			{"-type", "mod", "-output", "ptx-tileir", "a.cu"},
			{"-type", "mod", "-tile", "a.cu"},
			{"-type", "mod", "-tile", "-output", "auto", "a.cu"},
			{"-type", "mod", "-tile", "-output", "tileir", "a.cu"},
			{"-type", "mod", "-tile", "-output", "ptx-tileir", "a.cu"},
		} {
			if _, err := newConfig(args); err != nil {
				t.Errorf("newConfig(%v) error = %v", args, err)
			}
		}
	})

	t.Run("invalid_flags", func(t *testing.T) {
		for _, tt := range []struct {
			args []string
			want string
		}{
			{[]string{"-type", "mod", "-output", "bogus", "a.cu"}, "invalid -output"},
			{[]string{"-type", "mod", "-output", "", "a.cu"}, "invalid -output"},
			{[]string{"-type", "mod", "-output", "ltoir", "a.cu"}, "invalid -output"},
			{[]string{"-type", "mod", "-tile", "-output", "ptx", "a.cu"}, "-tile cannot combine"},
			{[]string{"-type", "mod", "-tile", "-output", "cubin", "a.cu"}, "-tile cannot combine"},
		} {
			_, err := newConfig(tt.args)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("newConfig(%v) error = %v, want substring %q", tt.args, err, tt.want)
			}
		}
	})

	t.Run("resolveOutputKind", func(t *testing.T) {
		simtOnly := &module{kernels: []*kernel{{name: "s", tile: false}}}
		tileOnly := &module{kernels: []*kernel{{name: "t", tile: true}}}
		mixed := &module{kernels: []*kernel{{name: "s", tile: false}, {name: "t", tile: true}}}
		empty := &module{}

		for _, tt := range []struct {
			name string
			cfg  config
			mod  *module
			want string
			err  string
		}{
			{"default_simt", config{outputKind: "auto"}, simtOnly, "auto", ""},
			{"auto_tile_only", config{outputKind: "auto"}, tileOnly, "tileir", ""},
			{"auto_mixed", config{outputKind: "auto"}, mixed, "ptx-tileir", ""},
			{"tile_flag_tile_only", config{outputKind: "auto", tile: true}, tileOnly, "tileir", ""},
			{"tile_flag_mixed", config{outputKind: "auto", tile: true}, mixed, "ptx-tileir", ""},
			{"tile_flag_simt_only", config{outputKind: "auto", tile: true}, simtOnly, "ptx-tileir", ""},
			{"tile_flag_empty", config{outputKind: "auto", tile: true}, empty, "tileir", ""},
			{"explicit_tileir", config{outputKind: "tileir"}, tileOnly, "tileir", ""},
			{"explicit_ptx_tileir", config{outputKind: "ptx-tileir"}, mixed, "ptx-tileir", ""},
			{"explicit_ptx_simt", config{outputKind: "ptx"}, simtOnly, "ptx", ""},
			{"explicit_cubin_simt", config{outputKind: "cubin"}, simtOnly, "cubin", ""},
			{"ptx_rejects_tile_kernel", config{outputKind: "ptx"}, tileOnly, "", "__tile_global__"},
			{"cubin_rejects_tile_kernel", config{outputKind: "cubin"}, mixed, "", "__tile_global__"},
			{"tileir_rejects_simt_only", config{outputKind: "tileir"}, simtOnly, "", "__global__"},
			{"tileir_rejects_mixed", config{outputKind: "tileir"}, mixed, "", "ptx-tileir"},
			{"tile_flag_explicit_tileir_rejects_simt", config{outputKind: "tileir", tile: true}, simtOnly, "", "__global__"},
			{"tile_flag_explicit_tileir_rejects_mixed", config{outputKind: "tileir", tile: true}, mixed, "", "ptx-tileir"},
		} {
			t.Run(tt.name, func(t *testing.T) {
				got, err := resolveOutputKind(&tt.cfg, tt.mod)
				if tt.err != "" {
					if err == nil || !strings.Contains(err.Error(), tt.err) {
						t.Fatalf("resolveOutputKind = (%q, %v), want error containing %q", got, err, tt.err)
					}
					return
				}
				if err != nil || got != tt.want {
					t.Fatalf("resolveOutputKind = (%q, %v), want (%q, nil)", got, err, tt.want)
				}
			})
		}
	})
}

func TestTileLaunchContracts(t *testing.T) {
	params := []param{
		{cName: "out", name: "out", typ: "cuda.Slice[float32]", slice: true},
		{cName: "n", name: "n", typ: "int32"},
	}
	for _, tt := range []struct {
		name  string
		text  string
		valid bool
	}{
		{"grid_x", "grid.x >= n", true},
		{"grid_xy", "grid.x * grid.y >= n", true},
		{"len_out", "len(out) >= n", true},
		{"grid_eq", "grid.z == 1", true},
		{"reject_block_x", "block.x == 128", false},
		{"reject_block_y", "grid.x * block.y >= n", false},
		{"reject_block_z", "block.z >= 1", false},
		{"reject_nested_block", "(grid.x * block.x) >= n", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseKernelLaunchContracts("// cudabind: "+tt.text, params, true)
			if (err == nil) != tt.valid {
				t.Fatalf("parseKernelLaunchContracts(%q, tile=true) = %v, want valid=%v", tt.text, err, tt.valid)
			}
			if !tt.valid && !strings.Contains(err.Error(), "block.") {
				t.Fatalf("expected block.* diagnostic, got %v", err)
			}
			if tt.valid && (len(got) != 1 || got[0].text != tt.text) {
				t.Fatalf("contracts = %#v", got)
			}
		})
	}
}

func TestGeneratePureTileIR_OfflineAndCompile(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)
	for _, flagSet := range [][]string{
		{"-type", "TileMod", "-output", "tileir", "-std", "c++20"},
		{"-type", "TileMod", "-tile", "-std", "c++20"},
	} {
		name := strings.Join(flagSet[2:], "_")
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			cu := `#include <cuda/tile>
#include <stdint.h>

#define TILE_M 128

struct TileConfig {
    int rows;
    int cols;
};

// tile_fill writes n elements across grid tiles.
// cudabind: grid.x >= n
// cudabind: len(out) >= n
extern "C" __tile_global__ void tile_fill(float* out, TileConfig cfg, int n) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<TILE_M>);
}
`
			if err := os.WriteFile(filepath.Join(dir, "tile.cu"), []byte(cu), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "tileirgen")
			args := append([]string{"-libclang", libPath}, flagSet...)
			args = append(args, "tile.cu")
			cfg, err := newConfig(args)
			if err != nil {
				t.Fatal(err)
			}
			if err := run(cfg); err != nil {
				t.Fatal(err)
			}
			genSrc, err := os.ReadFile(filepath.Join(dir, "tile.cu.gen.go"))
			if err != nil {
				t.Fatal(err)
			}
			testSrc, err := os.ReadFile(filepath.Join(dir, "tile.cu.gen_test.go"))
			if err != nil {
				t.Fatal(err)
			}

			// Verify grid-only signature (no block parameter).
			fn := findFuncDecl(t, genSrc, "TileFill")
			if fn == nil {
				t.Fatalf("missing TileFill method in:\n%s", genSrc)
			}
			gotParams := paramNames(fn)
			wantParams := []string{"stream", "grid", "out", "cfg", "n"}
			if strings.Join(gotParams, ",") != strings.Join(wantParams, ",") {
				t.Fatalf("TileFill params = %v, want %v (grid-only without block)", gotParams, wantParams)
			}

			s := string(genSrc)
			for _, want := range []string{
				"nvrtc.WithArch(major, minor)",
				"nvrtc.WithOutput(nvrtc.OutputTileIR)",
				"--tile-only",
				"cm.LoadOutput(dev, nvrtc.OutputTileIR)",
				"TileModTileGeometry(grid)",
				"[3]uint32{1, 1, 1}",
				"kernel.CheckPointerAlignment",
				"__tile_global__ void tile_fill(",
			} {
				if !strings.Contains(s, want) {
					t.Errorf("generated source missing %q", want)
				}
			}
			for _, forbid := range []string{
				"nvrtc.WithDeviceArch(",
				"DevAttrMaxBlockDimX",
				"FuncAttributeMaxThreadsPerBlock",
			} {
				if strings.Contains(s, forbid) {
					t.Errorf("pure TileIR source should not contain SIMT construct %q", forbid)
				}
			}

			// Verify pure TileIR test has NO SIMT __global__ witness kernels and uses static_assert.
			ts := string(testSrc)
			for _, forbid := range []string{
				"__global__",
				"cudabind_layout",
				"cudabind_parameter_",
			} {
				if strings.Contains(ts, forbid) {
					t.Errorf("pure TileIR test must not emit SIMT witness %q", forbid)
				}
			}
			for _, want := range []string{
				"TileModStaticAssertSource",
				"static_assert(sizeof(TileConfig) == 8",
				"static_assert(alignof(TileConfig) == 4",
				"static_assert((long long)(TILE_M) == 128LL",
				"TestTileModLayout",
			} {
				if !strings.Contains(ts, want) {
					t.Errorf("pure TileIR test missing %q", want)
				}
			}

			// Add a runtime unit test verifying TileIR launch preconditions (grid-only,
			// nonzero grid, contract check, alignment check) and run `go test`.
			probe := `package tileirgen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestTileLaunchPreconditions(t *testing.T) {
	var m TileMod
	if err := m.TileFill(nil, [3]uint32{4, 1, 1}, cuda.Slice[float32]{}, TileConfig{}, 8); err == nil || !strings.Contains(err.Error(), "grid.x >= n") {
		t.Fatalf("grid contract error = %v", err)
	}
	if err := m.TileFill(nil, [3]uint32{16, 1, 1}, cuda.Slice[float32]{}, TileConfig{}, 16); err == nil || !strings.Contains(err.Error(), "len(out) >= n") {
		t.Fatalf("len contract error = %v", err)
	}
	if err := m.TileFill(nil, [3]uint32{1, 1, 1}, cuda.Slice[float32]{}, TileConfig{}, 0); err == nil || !strings.Contains(err.Error(), "requires at least 1") {
		t.Fatalf("empty slice error = %v", err)
	}
	if err := TileModExtent("out", 8, driver.DevicePtr(0x102), 4); err == nil || !strings.Contains(err.Error(), "4") {
		t.Fatalf("alignment error = %v", err)
	}
	if err := TileModExtent("out", 8, driver.DevicePtr(0x100), 4); err != nil {
		t.Fatalf("valid extent error = %v", err)
	}
	if err := TileModTileGeometry([3]uint32{0, 1, 1}); err == nil || !strings.Contains(err.Error(), "grid dimension 0") {
		t.Fatalf("zero grid error = %v", err)
	}
	if err := TileModTileGeometry([3]uint32{128, 64, 1}); err != nil {
		t.Fatalf("valid tile geometry error = %v", err)
	}
}
`
			if err := os.WriteFile(filepath.Join(dir, "tile_preconditions_test.go"), []byte(probe), 0o600); err != nil {
				t.Fatal(err)
			}
			compileAndTestGenerated(t, baseWork, dir)
		})
	}
}

func TestGenerateMixedPTXTileIR_OfflineAndCompile(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)
	for _, flagSet := range [][]string{
		{"-type", "MixedMod", "-output", "ptx-tileir", "-std", "c++20"},
		{"-type", "MixedMod", "-tile", "-std", "c++20"},
	} {
		name := strings.Join(flagSet[2:], "_")
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			cu := `#include "cuda_tile.h"

// simt_add runs on SIMT threads.
// cudabind: grid.x * block.x >= n
// cudabind: len(out) >= n
extern "C" __global__ void simt_add(float* out, int n) {}

// tile_add runs on TileIR blocks.
// cudabind: grid.x >= n
// cudabind: len(out) >= n
extern "C" __tile_global__ void tile_add(float* out, int n) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<64, 128>);
}
`
			if err := os.WriteFile(filepath.Join(dir, "mixed.cu"), []byte(cu), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "tileirgen")
			args := append([]string{"-libclang", libPath}, flagSet...)
			args = append(args, "mixed.cu")
			cfg, err := newConfig(args)
			if err != nil {
				t.Fatal(err)
			}
			if err := run(cfg); err != nil {
				t.Fatal(err)
			}
			genSrc, err := os.ReadFile(filepath.Join(dir, "mixed.cu.gen.go"))
			if err != nil {
				t.Fatal(err)
			}
			testSrc, err := os.ReadFile(filepath.Join(dir, "mixed.cu.gen_test.go"))
			if err != nil {
				t.Fatal(err)
			}

			simtFn := findFuncDecl(t, genSrc, "SimtAdd")
			if simtFn == nil {
				t.Fatalf("missing SimtAdd in:\n%s", genSrc)
			}
			if got := strings.Join(paramNames(simtFn), ","); got != "stream,grid,block,out,n" {
				t.Fatalf("SimtAdd params = %s, want stream,grid,block,out,n", got)
			}
			tileFn := findFuncDecl(t, genSrc, "TileAdd")
			if tileFn == nil {
				t.Fatalf("missing TileAdd in:\n%s", genSrc)
			}
			if got := strings.Join(paramNames(tileFn), ","); got != "stream,grid,out,n" {
				t.Fatalf("TileAdd params = %s, want stream,grid,out,n", got)
			}

			s := string(genSrc)
			for _, want := range []string{
				"nvrtc.WithArch(major, minor)",
				"nvrtc.WithOutput(nvrtc.OutputPTXTileIR)",
				"--enable-tile",
				"cm.LoadOutput(dev, nvrtc.OutputPTX)",
				"cm.LoadOutput(dev, nvrtc.OutputTileIR)",
				"tileMod",
				"m.tileMod.Close()",
				"MixedModGeometry(",
				"MixedModTileGeometry(grid)",
				`{"simt_add", false, false}`,
				`{"tile_add", false, true}`,
			} {
				if !strings.Contains(s, want) {
					t.Errorf("mixed generated source missing %q", want)
				}
			}

			// Verify SIMT ABI witnesses are retained and pass nvrtc.OutputPTXTileIR.
			ts := string(testSrc)
			for _, want := range []string{
				"nvrtc.OutputPTXTileIR",
				`extern "C" __global__ void cudabind_layout(long long* out)`,
				`extern "C" __global__ void cudabind_parameter_0(`,
				`extern "C" __global__ void cudabind_parameter_1(`,
				"TestMixedModLayout",
				"TestMixedModParameterABI0",
				"TestMixedModParameterABI1",
			} {
				if !strings.Contains(ts, want) {
					t.Errorf("mixed test source missing %q", want)
				}
			}

			compileAndTestGenerated(t, baseWork, dir)
		})
	}
}

func TestGenerate_TileKernelRejectsBlockContract(t *testing.T) {
	libPath := testLibclangPath(t)
	for _, contract := range []string{
		"grid.x * block.x >= n",
		"block.x == 128",
		"block.y >= 1",
		"block.z == 1",
	} {
		t.Run(contract, func(t *testing.T) {
			dir := t.TempDir()
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "badtile")
			src := "#include <cuda/tile>\n// cudabind: " + contract + "\nextern \"C\" __tile_global__ void bad_tile(float* out, int n) {}\n"
			if err := os.WriteFile("bad_tile.cu", []byte(src), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := newConfig([]string{"-libclang", libPath, "-type", "BadTileMod", "-tile", "-std", "c++20", "bad_tile.cu"})
			if err != nil {
				t.Fatal(err)
			}
			err = run(cfg)
			if err == nil || !strings.Contains(err.Error(), "block.") || !strings.Contains(err.Error(), "__tile_global__") {
				t.Fatalf("run(bad tile contract %q) error = %v", contract, err)
			}
			if _, err := os.Stat("bad_tile.cu.gen.go"); !os.IsNotExist(err) {
				t.Fatalf("failed generation wrote output: %v", err)
			}
		})
	}
}

func TestGenerate_PL20TileIRSmoke(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	t.Run("PL20TilePagedAttn_Mixed", func(t *testing.T) {
		dir := t.TempDir()
		cu := `#include "cuda_tile.h"
#include <stdint.h>

// PL20TilePagedAttn is the SIMT paged attention entry point.
// cudabind: grid.x >= num_tokens
// cudabind: grid.y >= q_heads
extern "C" __global__ void PL20TilePagedAttn(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    const int* block_table,
    const int* seq_lens,
    const int* query_seq_ids,
    const int* query_positions,
    const float* cos_sin,
    const float* gate_base,
    int num_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int page_block_size,
    int max_blocks_per_seq,
    int block_table_seq_stride,
    int block_table_visit_offset,
    int sliding_window,
    float ml4_bias,
    float ml4_scale,
    int gate_tok_stride,
    int gate_head_stride,
    int gate_offset,
    int out_tok_stride,
    int out_head_stride,
    unsigned int flags) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<64, 128>);
}

// PL20TilePagedAttnTile is the CUDA 13.5 TileIR paged attention entry point.
// cudabind: grid.x >= num_tokens
// cudabind: grid.y >= q_heads
extern "C" __tile_global__ void PL20TilePagedAttnTile(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    const int* block_table,
    const int* seq_lens,
    const int* query_positions,
    const float* cos_sin,
    const float* gate_base,
    int num_tokens,
    int q_heads,
    int kv_heads,
    int page_block_size,
    int max_blocks_per_seq,
    int block_table_seq_stride,
    int block_table_visit_offset,
    int sliding_window,
    float ml4_bias,
    float ml4_scale,
    int gate_tok_stride,
    int gate_head_stride,
    int gate_offset,
    int out_tok_stride,
    int out_head_stride,
    unsigned int flags) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::tile<float, ct::shape<128>>);
}
`
		if err := os.WriteFile(filepath.Join(dir, "pl20_tile_attn.cu"), []byte(cu), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Chdir(dir)
		t.Setenv("GOPACKAGE", "tileirgen")
		cfg, err := newConfig([]string{"-libclang", libPath, "-type", "PL20AttnMod", "-tile", "-std", "c++20", "pl20_tile_attn.cu"})
		if err != nil {
			t.Fatal(err)
		}
		if err := run(cfg); err != nil {
			t.Fatal(err)
		}
		genSrc, err := os.ReadFile(filepath.Join(dir, "pl20_tile_attn.cu.gen.go"))
		if err != nil {
			t.Fatal(err)
		}
		simtFn := findFuncDecl(t, genSrc, "PL20TilePagedAttn")
		if simtFn == nil {
			t.Fatal("missing PL20TilePagedAttn")
		}
		if p := paramNames(simtFn); len(p) < 3 || p[1] != "grid" || p[2] != "block" {
			t.Fatalf("PL20TilePagedAttn should have grid, block; got %v", p[:min(len(p), 5)])
		}
		tileFn := findFuncDecl(t, genSrc, "PL20TilePagedAttnTile")
		if tileFn == nil {
			t.Fatal("missing PL20TilePagedAttnTile")
		}
		if p := paramNames(tileFn); len(p) < 3 || p[1] != "grid" || p[2] != "q" {
			t.Fatalf("PL20TilePagedAttnTile should be grid-only (stream, grid, q, ...); got %v", p[:min(len(p), 5)])
		}
		compileAndTestGenerated(t, baseWork, dir)
	})

	t.Run("PL20TileScaledGEMM_PureTileIR", func(t *testing.T) {
		dir := t.TempDir()
		cu := `#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda/tile>
#include <stdint.h>

// PL20TileScaledGEMM computes MXFP8 block-scaled GEMM in CUDA 13.5 TileIR.
// cudabind: grid.x >= 1
// cudabind: grid.y >= 1
extern "C" __tile_global__ void PL20TileScaledGEMM(
    const __nv_fp8_e4m3* __restrict__ A,
    const __nv_fp8_e4m3* __restrict__ B,
    float* __restrict__ C,
    const __nv_fp8_e8m0* __restrict__ A_sf,
    const __nv_fp8_e8m0* __restrict__ B_sf,
    const __nv_fp4_e2m1* __restrict__ W_fp4,
    int M,
    int N,
    int K,
    int padded_M,
    int padded_N,
    int padded_K,
    int scale_group_size,
    unsigned int flags) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<128, 128>);
}

// PL20TileBF16GEMM computes BF16 GEMM in CUDA 13.5 TileIR.
extern "C" __tile_global__ void PL20TileBF16GEMM(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    unsigned int flags) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<128, 64>);
}
`
		if err := os.WriteFile(filepath.Join(dir, "pl20_tile_gemm.cu"), []byte(cu), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Chdir(dir)
		t.Setenv("GOPACKAGE", "tileirgen")
		cfg, err := newConfig([]string{"-libclang", libPath, "-type", "PL20GemmMod", "-tile", "-std", "c++20", "pl20_tile_gemm.cu"})
		if err != nil {
			t.Fatal(err)
		}
		if err := run(cfg); err != nil {
			t.Fatal(err)
		}
		genSrc, err := os.ReadFile(filepath.Join(dir, "pl20_tile_gemm.cu.gen.go"))
		if err != nil {
			t.Fatal(err)
		}
		s := string(genSrc)
		for _, want := range []string{
			"func (m *PL20GemmMod) PL20TileScaledGEMM(stream *cuda.Stream, grid [3]uint32, a cuda.Slice[uint8], b cuda.Slice[uint8], c cuda.Slice[float32], aSf cuda.Slice[uint8], bSf cuda.Slice[uint8], wFp4 cuda.Slice[uint8]",
			"func (m *PL20GemmMod) PL20TileBF16GEMM(stream *cuda.Stream, grid [3]uint32, a cuda.Slice[uint16], b cuda.Slice[uint16], c cuda.Slice[float32]",
			"nvrtc.WithOutput(nvrtc.OutputTileIR)",
		} {
			if !strings.Contains(s, want) {
				t.Errorf("PL20 GEMM generated source missing %q\n%s", want, s)
			}
		}
		compileAndTestGenerated(t, baseWork, dir)
	})
}

func TestGenerate_TileIRRejectsSIMTKernels(t *testing.T) {
	libPath := testLibclangPath(t)
	cases := []struct {
		name    string
		cu      string
		wantErr string
	}{
		{
			name:    "simt_only",
			cu:      `extern "C" __global__ void simt_k(float* out, int n) {}` + "\n",
			wantErr: "__global__",
		},
		{
			name: "mixed_simt_and_tile",
			cu: `#include <cuda/tile>
extern "C" __global__ void simt_k(float* out, int n) {}
extern "C" __tile_global__ void tile_k(float* out, int n) {}
`,
			wantErr: "ptx-tileir",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "badsimt")
			if err := os.WriteFile("k.cu", []byte(tc.cu), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := newConfig([]string{"-libclang", libPath, "-type", "BadMod", "-output", "tileir", "-std", "c++20", "k.cu"})
			if err != nil {
				t.Fatal(err)
			}
			err = run(cfg)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("run(-output=tileir) error = %v, want substring %q", err, tc.wantErr)
			}
			if _, err := os.Stat("k.cu.gen.go"); !os.IsNotExist(err) {
				t.Fatalf("failed generation wrote output: %v", err)
			}
		})
	}
}

func TestGenerateTileIRTest_Uint64StaticAssert(t *testing.T) {
	t.Run("unit_static_assert_suffix", func(t *testing.T) {
		cfg := &config{
			file:       "u64.cu",
			output:     "u64.cu.gen.go",
			outputKind: "tileir",
			pkg:        "tileirgen",
			typeName:   "U64Mod",
			args:       []string{"-type", "U64Mod", "-output", "tileir", "u64.cu"},
		}
		m := &module{
			kernels: []*kernel{{name: "tile_k", tile: true}},
			consts: []*constant{
				{cName: "HIGH_BIT", goName: "HighBit", value: "9223372036854775808", check: true},
				{cName: "MAX_U64", goName: "MaxU64", value: "18446744073709551615", check: true},
				{cName: "SIGNED_NEG", goName: "SignedNeg", value: "-42", check: true},
				{cName: "SMALL_POS", goName: "SmallPos", value: "128", check: true},
			},
		}
		src, err := generateTileIRTest(cfg, m, "compileU64Mod")
		if err != nil {
			t.Fatalf("generateTileIRTest: %v", err)
		}
		s := string(src)
		for _, want := range []string{
			`static_assert((unsigned long long)(HIGH_BIT) == 9223372036854775808ULL, "HIGH_BIT");`,
			`static_assert((unsigned long long)(MAX_U64) == 18446744073709551615ULL, "MAX_U64");`,
			`static_assert((long long)(SIGNED_NEG) == -42LL, "SIGNED_NEG");`,
			`static_assert((long long)(SMALL_POS) == 128LL, "SMALL_POS");`,
		} {
			if !strings.Contains(s, want) {
				t.Errorf("generated TileIR test missing %q\n%s", want, s)
			}
		}
		for _, forbid := range []string{
			"9223372036854775808LL",
			"18446744073709551615LL",
		} {
			if strings.Contains(s, forbid) {
				t.Errorf("generated TileIR test must not emit overflowing signed literal %q", forbid)
			}
		}
	})

	t.Run("end_to_end_libclang", func(t *testing.T) {
		libPath := testLibclangPath(t)
		baseWork := cmdwork.WorkspaceFile(t)
		dir := t.TempDir()
		cu := `#include <cuda/tile>
#define HIGH_BIT (1ULL << 63)
#define MAX_U64 0xFFFFFFFFFFFFFFFFULL
#define TILE_K 64

extern "C" __tile_global__ void tile_u64(float* out, int n) {}
`
		if err := os.WriteFile(filepath.Join(dir, "u64.cu"), []byte(cu), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Chdir(dir)
		t.Setenv("GOPACKAGE", "tileirgen")
		cfg, err := newConfig([]string{"-libclang", libPath, "-type", "U64Mod", "-output", "tileir", "-std", "c++20", "u64.cu"})
		if err != nil {
			t.Fatal(err)
		}
		if err := run(cfg); err != nil {
			t.Fatal(err)
		}
		testSrc, err := os.ReadFile(filepath.Join(dir, "u64.cu.gen_test.go"))
		if err != nil {
			t.Fatal(err)
		}
		s := string(testSrc)
		for _, want := range []string{
			`static_assert((unsigned long long)(HIGH_BIT) == 9223372036854775808ULL, "HIGH_BIT");`,
			`static_assert((unsigned long long)(MAX_U64) == 18446744073709551615ULL, "MAX_U64");`,
			`static_assert((long long)(TILE_K) == 64LL, "TILE_K");`,
		} {
			if !strings.Contains(s, want) {
				t.Errorf("end-to-end TileIR test missing %q\n%s", want, s)
			}
		}
		compileAndTestGenerated(t, baseWork, dir)
	})
}
