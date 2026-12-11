package devicetable_test

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

var smTargetLiteralRE = regexp.MustCompile(`^sm_(75|80|86|87|89|90|100|103|107|110|120|121)[af]?$`)

type oneTableFinding struct {
	File   string
	Line   int
	Kind   string
	Detail string
}

type oneTableReport struct {
	FilesScanned int
	SMLiterals   int
	Findings     []oneTableFinding
	Allowlisted  int
	Violations   []oneTableFinding
}

// oneTableAllowlist tracks known non-devicetable SM switches/maps that are
// either ISA/encoder tables or tracked for migration. Top-level x/cuda is never
// allowlisted: offline GPU facts must live exclusively in x/isa/devicetable.
var oneTableAllowlist = map[string]string{
	"internal/nvdisasmoracle/elf.go":                       "ELF e_flags encoding map",
	"x/cmd/cudaprof/advise_window.go":                      "CLI target normalization switch",
	"x/cmd/nvtelemetry/internal/nvl72doctorcmd/check.go":   "doctor diagnostic target map",
	"x/cmd/nvtelemetry/internal/nvl72doctorcmd/compile.go": "doctor compile target switch",
	"x/cuda/graph/group_fixture.go":                        "PTX fixture target switch",
	"x/fabric/nvl72/context_parallel.go":                   "NVL72 codegen target switch",
	"x/fabric/nvl72/dist_egraph.go":                        "NVL72 e-graph target switch",
	"x/fabric/nvl72/fabric_emit.go":                        "NVL72 PTX emit target switch",
	"x/fabric/nvl72/multimem.go":                           "multimem PTX emit target switch",
	"x/ir/lower/online_lora.go":                            "lowering target dispatch",
	"x/ir/lower/sm120.go":                                  "sm120 lowering target dispatch",
	"x/ir/lower/ssm_hybrid.go":                             "lowering target dispatch",
	"x/ir/plan/arch_sm100.go":                              "plan arch dispatch",
	"x/ir/plan/fatbin.go":                                  "fatbin target dispatch",
	"x/ir/plan/lower_all.go":                               "lower_all target dispatch",
	"x/ir/plan/pd_engine.go":                               "prefill/decode engine target dispatch",
	"x/ir/rank/autotune_discover_hw.go":                    "tracked for devicetable migration",
	"x/ir/rank/autotune_fleet_surrogate.go":                "fleet surrogate target dispatch",
	"x/ir/rank/discover_discover.go":                       "tracked for devicetable migration",
	"x/ir/rank/numopt_pareto.go":                           "pareto target dispatch",
	"x/ir/rank/qualify_equiv.go":                           "equivalence qualification target dispatch",
	"x/isa/sass/arch.go":                                   "SASS ISA arch registry",
	"x/isa/sass/gridwait.go":                               "SASS gridwait opcode map",
	"x/isa/sass/lowering_sm100.go":                         "SASS sm100 lowering dispatch",
	"x/isa/sass/patch_arch.go":                             "SASS patch arch table",
	"x/nn/hostemu/timeline.go":                             "hostemu timeline target dispatch",
	"x/nn/quant/block_scale_mma.go":                        "block-scale MMA target dispatch",
	"x/obs/iket/ikettrace/globaltimer_arch.go":             "globaltimer clock-rate calibration map",
	"x/tile/tcgen05/attention.go":                          "tcgen05 attention target dispatch",
	"x/tile/tcgen05/clc.go":                                "tcgen05 CLC target dispatch",
	"x/tile/tcgen05/desc.go":                               "tcgen05 descriptor target dispatch",
	"x/tile/tcgen05/dynsparse.go":                          "tcgen05 dynsparse target dispatch",
	"x/tile/tcgen05/flash_logits.go":                       "tcgen05 flash_logits target dispatch",
	"x/tile/tcgen05/kv_subspace.go":                        "tcgen05 kv_subspace target dispatch",
	"x/tile/tcgen05/ld_red_spcompress.go":                  "tcgen05 ld_red_spcompress target dispatch",
	"x/tile/tcgen05/megakernel_tmem.go":                    "tcgen05 megakernel_tmem target dispatch",
	"x/tile/tcgen05/sparse.go":                             "tcgen05 sparse target dispatch",
	"x/tile/tcgen05/tma_multicast.go":                      "tcgen05 tma_multicast target dispatch",
	"x/tile/tcgen05/tmem_mma.go":                           "tcgen05 tmem_mma target dispatch",
	"x/tile/tcgen05/warpsynth_emit.go":                     "tcgen05 warpsynth emit dispatch",
	"x/tile/tcgen05/warpsynth_synth.go":                    "tcgen05 warpsynth synth dispatch",
	"x/tile/tcgen05/ws_exclusive.go":                       "tcgen05 ws_exclusive target dispatch",
}

func scanOneTable(root string, allowlist map[string]string) (oneTableReport, error) {
	var rep oneTableReport
	fset := token.NewFileSet()

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if d.IsDir() {
			base := d.Name()
			if base == "testdata" || base == ".git" || base == "vendor" {
				return filepath.SkipDir
			}
			if rel == "x/isa/devicetable" || strings.HasPrefix(rel, "x/isa/devicetable/") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(rel, ".go") || strings.HasSuffix(rel, "_test.go") || strings.HasSuffix(rel, ".gen.go") {
			return nil
		}

		rep.FilesScanned++
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if !bytes.Contains(src, []byte("sm_")) && !bytes.Contains(src, []byte("devicetable")) {
			return nil
		}
		f, err := parser.ParseFile(fset, path, src, 0)
		if err != nil {
			return err
		}

		// Rule 1: x/cuda (top-level package cuda) must not import x/isa/devicetable.
		if filepath.Dir(rel) == "x/cuda" {
			for _, imp := range f.Imports {
				unq, err := strconv.Unquote(imp.Path.Value)
				if err == nil && unq == "github.com/tmc/lib/nvidia/x/isa/devicetable" {
					pos := fset.Position(imp.Pos())
					rep.Findings = append(rep.Findings, oneTableFinding{
						File:   rel,
						Line:   pos.Line,
						Kind:   "cuda-imports-devicetable",
						Detail: "x/cuda must not import x/isa/devicetable (cycle / layering violation)",
					})
				}
			}
		}

		ast.Inspect(f, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.BasicLit:
				if node.Kind == token.STRING {
					if s, err := strconv.Unquote(node.Value); err == nil && smTargetLiteralRE.MatchString(s) {
						rep.SMLiterals++
					}
				}
			case *ast.CompositeLit:
				// Detect map literals keyed by 3+ distinct SM target strings.
				keys := map[string]struct{}{}
				for _, elt := range node.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					lit, ok := kv.Key.(*ast.BasicLit)
					if !ok || lit.Kind != token.STRING {
						continue
					}
					if s, err := strconv.Unquote(lit.Value); err == nil && smTargetLiteralRE.MatchString(s) {
						keys[s] = struct{}{}
					}
				}
				if len(keys) >= 3 {
					pos := fset.Position(node.Pos())
					rep.Findings = append(rep.Findings, oneTableFinding{
						File:   rel,
						Line:   pos.Line,
						Kind:   "sm-fact-map",
						Detail: "map keyed by " + strconv.Itoa(len(keys)) + " SM target literals (" + joinSortedKeys(keys) + ")",
					})
				}
			case *ast.SwitchStmt:
				// Detect switch statements matching 3+ distinct SM target strings.
				keys := map[string]struct{}{}
				if node.Body != nil {
					for _, stmt := range node.Body.List {
						cc, ok := stmt.(*ast.CaseClause)
						if !ok {
							continue
						}
						for _, expr := range cc.List {
							lit, ok := expr.(*ast.BasicLit)
							if !ok || lit.Kind != token.STRING {
								continue
							}
							if s, err := strconv.Unquote(lit.Value); err == nil && smTargetLiteralRE.MatchString(s) {
								keys[s] = struct{}{}
							}
						}
					}
				}
				if len(keys) >= 3 {
					pos := fset.Position(node.Pos())
					rep.Findings = append(rep.Findings, oneTableFinding{
						File:   rel,
						Line:   pos.Line,
						Kind:   "sm-fact-switch",
						Detail: "switch matching " + strconv.Itoa(len(keys)) + " SM target literals (" + joinSortedKeys(keys) + ")",
					})
				}
			}
			return true
		})
		return nil
	})
	if err != nil {
		return rep, err
	}

	for _, finding := range rep.Findings {
		if _, ok := allowlist[finding.File]; ok && finding.Kind != "cuda-imports-devicetable" {
			rep.Allowlisted++
			continue
		}
		rep.Violations = append(rep.Violations, finding)
	}
	return rep, nil
}

func joinSortedKeys(m map[string]struct{}) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

func TestOneTableRule(t *testing.T) {
	nvidiaRoot, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	rep, err := scanOneTable(nvidiaRoot, oneTableAllowlist)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("one-table lint denominator: files_scanned=%d sm_literals=%d findings=%d allowlisted=%d violations=%d",
		rep.FilesScanned, rep.SMLiterals, len(rep.Findings), rep.Allowlisted, len(rep.Violations))
	if rep.FilesScanned == 0 {
		t.Fatal("one-table lint scanned 0 files")
	}
	for _, v := range rep.Violations {
		t.Errorf("%s:%d: [%s] %s — read offline GPU facts from x/isa/devicetable instead", v.File, v.Line, v.Kind, v.Detail)
	}
}

func TestOneTableLintCatchesViolation(t *testing.T) {
	dir := t.TempDir()
	cudaDir := filepath.Join(dir, "x", "cuda")
	otherDir := filepath.Join(dir, "x", "other")
	if err := os.MkdirAll(cudaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(otherDir, 0o755); err != nil {
		t.Fatal(err)
	}

	badCuda := `package cuda
import _ "github.com/tmc/lib/nvidia/x/isa/devicetable"
var dupMap = map[string]bool{
	"sm_90a":  true,
	"sm_100a": true,
	"sm_121a": false,
}
`
	if err := os.WriteFile(filepath.Join(cudaDir, "bad.go"), []byte(badCuda), 0o644); err != nil {
		t.Fatal(err)
	}

	badSwitch := `package other
func maxSmem(target string) int {
	switch target {
	case "sm_90a":
		return 227 << 10
	case "sm_100a":
		return 227 << 10
	case "sm_121a":
		return 99 << 10
	default:
		return 48 << 10
	}
}
`
	if err := os.WriteFile(filepath.Join(otherDir, "bad_switch.go"), []byte(badSwitch), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := scanOneTable(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	if rep.FilesScanned != 2 {
		t.Fatalf("FilesScanned = %d, want 2", rep.FilesScanned)
	}
	wantKinds := map[string]bool{
		"cuda-imports-devicetable": false,
		"sm-fact-map":              false,
		"sm-fact-switch":           false,
	}
	for _, v := range rep.Violations {
		if _, ok := wantKinds[v.Kind]; ok {
			wantKinds[v.Kind] = true
		}
	}
	for kind, seen := range wantKinds {
		if !seen {
			t.Errorf("self-test failed: expected violation kind %q was not caught (violations=%+v)", kind, rep.Violations)
		}
	}
}
