package tmemaddr

import (
	"go/ast"
	"go/parser"
	gotoken "go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// generators lists each Go file of the nvidia module that emits a
// tcgen05.ld or tcgen05.st, or a call to a helper that issues one, and the
// test that checks the addresses in what it emits.
var generators = map[string]string{
	"x/fabric/nvl72/context_parallel.go":                         "nvl72.TestTMEMAddressUniform",
	"x/fabric/nvl72/switch_moe_bwd.go":                           "nvl72.TestTMEMAddressUniform",
	"x/ir/rank/qualify_sdc.go":                                   "rank.TestTMEMAddressUniform",
	"x/isa/devicetable/instrument/peaks.go":                      "tmemaddr.TestGeneratorLiteralsUniform",
	"x/isa/ptx/ptxast/litmus.go":                                 "tmemaddr.TestGeneratorLiteralsUniform",
	"x/nn/train/blackwell_bwd.go":                                "train.TestTMEMAddressUniform",
	"x/tile/layout/tmem_fixture.go":                              "layout.TestTMEMAddressUniform",
	"x/tile/tcgen05/attention.go":                                "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/blockfp8.go":                                 "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/cudalower_umma.go":                           "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/dynsparse.go":                                "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/flash_logits.go":                             "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/kv_subspace.go":                              "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/ld_red_spcompress.go":                        "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/lora.go":                                     "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/megakernel_tmem.go":                          "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/mmaarith/internal/probe/chain_probe.go":      "probe.TestTMEMAddressUniform",
	"x/tile/tcgen05/mmaarith/internal/probe/hw_probe_kernels.go": "probe.TestTMEMAddressUniform",
	"x/tile/tcgen05/multimodal.go":                               "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/mxfp8_fp6.go":                                "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/rubin.go":                                    "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/sparse.go":                                   "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/ssm.go":                                      "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/tcgen05.go":                                  "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/tcgen05_advanced.go":                         "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/tma_multicast.go":                            "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/tmem_mma.go":                                 "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/ttt.go":                                      "tcgen05.TestTMEMAddressUniform",
	"x/tile/tcgen05/ws_exclusive.go":                             "tcgen05.TestTMEMAddressUniform",

	// These name the instructions without emitting an address.
	"x/cmd/eg/internal/egservecmd/quant_pareto.go": "none: report snippets with symbolic registers",
	"x/ir/lower/megakernel_multiarch.go":           "none: mnemonic strings",
	"x/ir/plan/lower_all.go":                       "none: mnemonic strings",
}

// laneDependent lists the PTX files that keep a lane-dependent address on
// purpose. Each must still be reported, which shows CheckPTX finds the
// pattern in nvcc's output.
var laneDependent = map[string]string{
	// TCGen05GEMM's output before s_tmem_mbar was initialized, which
	// TestTCGen05GEMMWellSynchronized rejects; its epilogue loads pass
	// the thread's row, ((tid & 0x7f) << 16), as the address.
	"x/tile/tcgen05/testdata/wellsync/tcgen05_gemm_nvfp4.ptx": "TestTCGen05GEMMWellSynchronized",
}

var (
	emitsLdSt   = regexp.MustCompile(`(?m)^[^/\n]*tcgen05\.(ld|st)\.(sync|red)`)
	callsHelper = regexp.MustCompile(`\b(eg_tcgen05_ld_row|eg_tcgen05_st_row|eg_tmem_ld_cell|eg_tmem_st_cell|eg_tm_ld|eg_tm_st|eg_tcgen05_ld_f32|eg_bwd_tcgen05_ld_f32|eg_umma_ld16|mxg_ld16|tmem_ld16|tmem_st16)\(`)
)

// TestSources checks the tcgen05.ld and tcgen05.st addresses of every
// CUDA C++ and PTX file of the nvidia module, and that every Go file
// emitting one is listed in generators.
func TestSources(t *testing.T) {
	root := filepath.Join("..", "..")
	seen := map[string]bool{}
	files := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		ext := filepath.Ext(path)
		switch ext {
		case ".go", ".cu", ".cuh", ".h", ".ptx":
		default:
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		src := string(data)
		switch ext {
		case ".go":
			if strings.HasSuffix(path, "_test.go") || !emitsLdSt.MatchString(src) && !callsHelper.MatchString(src) {
				return nil
			}
			seen[rel] = true
			if generators[rel] == "" {
				t.Errorf("%s emits tcgen05.ld or tcgen05.st; add a TestTMEMAddressUniform case for it and list it in generators", rel)
			}
		case ".ptx":
			n, bad := CheckPTX(src)
			files += min(n, 1)
			if laneDependent[rel] != "" {
				seen[rel] = true
				if len(bad) == 0 {
					t.Errorf("%s: no lane-dependent tensor memory address, want those of the generator's old epilogue", rel)
				}
				return nil
			}
			for _, s := range bad {
				t.Errorf("%s: lane-dependent tensor memory address: %v", rel, s)
			}
		default:
			n, bad, err := CheckCUDA(src)
			if err != nil {
				t.Errorf("%s: %v", rel, err)
			}
			files += min(n, 1)
			for _, s := range bad {
				t.Errorf("%s: lane-dependent tensor memory address: %v", rel, s)
			}
			_, div, err := CheckCUDAConvergence(src)
			if err != nil {
				t.Errorf("%s: %v", rel, err)
			}
			for _, s := range div {
				t.Errorf("%s: lane-dependent condition: %v", rel, s)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for rel := range laneDependent {
		if !seen[rel] {
			t.Errorf("laneDependent lists %s, which is missing", rel)
		}
	}
	for rel := range generators {
		if !seen[rel] {
			t.Errorf("generators lists %s, which emits no tcgen05.ld or tcgen05.st", rel)
		}
	}
	if files == 0 {
		t.Error("no CUDA or PTX file has a tcgen05.ld or tcgen05.st")
	}
	t.Logf("checked %d CUDA and PTX files with tcgen05.ld or tcgen05.st; %d Go generator files listed", files, len(seen))
}

// TestGeneratorLiteralsUniform checks the CUDA C++ and PTX literals embedded
// in generators that do not have a package-local TestTMEMAddressUniform.
func TestGeneratorLiteralsUniform(t *testing.T) {
	root := filepath.Join("..", "..")
	t.Run("peaks", func(t *testing.T) {
		src := extractFuncStringLiteral(t, filepath.Join(root, "x/isa/devicetable/instrument/peaks.go"), "peakMMA")
		n, bad, err := CheckCUDA(src)
		if err != nil {
			t.Fatal(err)
		}
		if n == 0 {
			t.Fatal("peakMMA has no tcgen05.ld or tcgen05.st")
		}
		for _, s := range bad {
			t.Errorf("lane-dependent tensor memory address: %v", s)
		}
	})
	t.Run("litmus", func(t *testing.T) {
		src := extractConstStringLiteral(t, filepath.Join(root, "x/isa/ptx/ptxast/litmus.go"), "litmusTCGen05")
		src = strings.ReplaceAll(src, "SENTINEL", "1")
		n, bad := CheckPTX(src)
		if n == 0 {
			t.Fatal("litmusTCGen05 has no tcgen05.ld or tcgen05.st")
		}
		for _, s := range bad {
			t.Errorf("lane-dependent tensor memory address: %v", s)
		}
	})
}

func extractFuncStringLiteral(t *testing.T, path, funcName string) string {
	t.Helper()
	f, err := parser.ParseFile(gotoken.NewFileSet(), path, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != funcName || fn.Body == nil {
			continue
		}
		for _, stmt := range fn.Body.List {
			ret, ok := stmt.(*ast.ReturnStmt)
			if !ok || len(ret.Results) != 1 {
				continue
			}
			lit, ok := ret.Results[0].(*ast.BasicLit)
			if !ok || lit.Kind != gotoken.STRING {
				continue
			}
			s, err := strconv.Unquote(lit.Value)
			if err != nil {
				t.Fatal(err)
			}
			return s
		}
	}
	t.Fatalf("%s: string literal return in %s not found", path, funcName)
	return ""
}

func extractConstStringLiteral(t *testing.T, path, constName string) string {
	t.Helper()
	f, err := parser.ParseFile(gotoken.NewFileSet(), path, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != gotoken.CONST {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for i, name := range vs.Names {
				if name.Name != constName || i >= len(vs.Values) {
					continue
				}
				lit, ok := vs.Values[i].(*ast.BasicLit)
				if !ok || lit.Kind != gotoken.STRING {
					continue
				}
				s, err := strconv.Unquote(lit.Value)
				if err != nil {
					t.Fatal(err)
				}
				return s
			}
		}
	}
	t.Fatalf("%s: string literal const %s not found", path, constName)
	return ""
}
