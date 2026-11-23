package nvl72

import (
	"encoding/json"
	"errors"
	"go/ast"
	"go/doc"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

var expectedPDRunbooks = []string{
	"runbooks/pd-gb300-nvl72.md",
	"runbooks/pd-multirack-rdma.md",
	"runbooks/pd-failover.md",
}

func TestPDRunbooksExistAndHaveEvidenceBoundary(t *testing.T) {
	for _, rel := range expectedPDRunbooks {
		t.Run(rel, func(t *testing.T) {
			data, err := os.ReadFile(rel)
			if err != nil {
				t.Fatalf("read %s: %v", rel, err)
			}
			text := string(data)
			if len(strings.TrimSpace(text)) == 0 {
				t.Fatalf("%s is empty", rel)
			}
			for _, token := range []string{"Evidence Status:", "MODELLED", "UNMEASURED"} {
				if !strings.Contains(text, token) {
					t.Errorf("%s missing required evidence-boundary marker %q", rel, token)
				}
			}
		})
	}
}

var nvl72SymbolRefRe = regexp.MustCompile(`\bnvl72\.([A-Z][A-Za-z0-9_]*(?:\.[A-Z][A-Za-z0-9_]*)?)`)

func collectExportedNVL72Symbols(t *testing.T) map[string]bool {
	t.Helper()
	fset := token.NewFileSet()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("ReadDir(.): %v", err)
	}
	var files []*ast.File
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, parser.ParseComments)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		files = append(files, f)
	}
	pkg, err := doc.NewFromFiles(fset, files, "nvl72", doc.AllDecls|doc.PreserveAST)
	if err != nil {
		t.Fatalf("doc.NewFromFiles: %v", err)
	}

	syms := make(map[string]bool)
	addValues := func(vs []*doc.Value) {
		for _, v := range vs {
			for _, n := range v.Names {
				if ast.IsExported(n) {
					syms[n] = true
				}
			}
		}
	}
	addValues(pkg.Consts)
	addValues(pkg.Vars)
	for _, f := range pkg.Funcs {
		if ast.IsExported(f.Name) {
			syms[f.Name] = true
		}
	}
	for _, typ := range pkg.Types {
		if ast.IsExported(typ.Name) {
			syms[typ.Name] = true
		}
		addValues(typ.Consts)
		addValues(typ.Vars)
		for _, f := range typ.Funcs {
			if ast.IsExported(f.Name) {
				syms[f.Name] = true
			}
		}
		for _, m := range typ.Methods {
			if ast.IsExported(m.Name) {
				syms[typ.Name+"."+m.Name] = true
			}
		}
		ast.Inspect(typ.Decl, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.StructType:
				for _, field := range n.Fields.List {
					for _, id := range field.Names {
						if ast.IsExported(id.Name) {
							syms[typ.Name+"."+id.Name] = true
						}
					}
				}
				return false
			case *ast.InterfaceType:
				for _, m := range n.Methods.List {
					for _, id := range m.Names {
						if ast.IsExported(id.Name) {
							syms[typ.Name+"."+id.Name] = true
						}
					}
				}
				return false
			}
			return true
		})
	}
	return syms
}

func findUndefinedNVL72Refs(text string, exported map[string]bool) (checked int, undefined []string) {
	seen := make(map[string]bool)
	for _, m := range nvl72SymbolRefRe.FindAllStringSubmatch(text, -1) {
		ref := m[1]
		if seen[ref] {
			continue
		}
		seen[ref] = true
		checked++
		if !exported[ref] {
			undefined = append(undefined, "nvl72."+ref)
		}
	}
	slices.Sort(undefined)
	return checked, undefined
}

func TestPDRunbooksSymbolsExist(t *testing.T) {
	exported := collectExportedNVL72Symbols(t)

	// Negative control: ensure an invented symbol is actually rejected.
	if _, bad := findUndefinedNVL72Refs("call nvl72.DoesNotExist and nvl72.Coordinator.FakeMethod", exported); !slices.Equal(bad, []string{"nvl72.Coordinator.FakeMethod", "nvl72.DoesNotExist"}) {
		t.Fatalf("symbol checker negative control = %v, want both fake symbols rejected", bad)
	}

	totalChecked := 0
	for _, rel := range expectedPDRunbooks {
		data, err := os.ReadFile(rel)
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		n, bad := findUndefinedNVL72Refs(string(data), exported)
		if n == 0 {
			t.Errorf("%s referenced 0 nvl72 symbols, want >= 1", rel)
		}
		totalChecked += n
		for _, sym := range bad {
			t.Errorf("%s cites undefined exported symbol %s", rel, sym)
		}
	}
	if totalChecked < 10 {
		t.Fatalf("checked only %d nvl72 symbol references across runbooks, want >= 10", totalChecked)
	}
}

type runbookPlanExample struct {
	Name                string      `json:"name"`
	Generation          string      `json:"generation"`
	TotalRacks          int         `json:"total_racks"`
	SLA                 PDSLA       `json:"sla"`
	Model               PDModelSpec `json:"model"`
	Rates               PDRates     `json:"rates"`
	WantTransport       string      `json:"want_transport"`
	WantKVBytesPerToken int64       `json:"want_kv_bytes_per_token"`
	WantTotalGPUs       int         `json:"want_total_gpus"`
	WantMeetsSLA        bool        `json:"want_meets_sla"`
	WantHasConflicts    bool        `json:"want_has_conflicts"`
}

var planBlockRe = regexp.MustCompile("(?s)```json pd-plan-example\\n(.*?)\\n```")

func TestPDRunbooksPlanExamples(t *testing.T) {
	found := 0
	for _, rel := range expectedPDRunbooks {
		data, err := os.ReadFile(rel)
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		matches := planBlockRe.FindAllStringSubmatch(string(data), -1)
		for _, m := range matches {
			found++
			var ex runbookPlanExample
			if err := json.Unmarshal([]byte(m[1]), &ex); err != nil {
				t.Fatalf("%s: unmarshal pd-plan-example: %v", rel, err)
			}
			t.Run(filepath.Base(rel)+"/"+ex.Name, func(t *testing.T) {
				plan, err := PlanPDDisaggregationRates(ex.Generation, ex.TotalRacks, ex.SLA, ex.Model, ex.Rates)
				if err != nil {
					t.Fatalf("PlanPDDisaggregationRates(%s, %d racks): %v", ex.Generation, ex.TotalRacks, err)
				}
				if plan.TransferTransport != ex.WantTransport {
					t.Errorf("TransferTransport = %q, want %q", plan.TransferTransport, ex.WantTransport)
				}
				if plan.KVBytesPerToken != ex.WantKVBytesPerToken {
					t.Errorf("KVBytesPerToken = %d, want %d", plan.KVBytesPerToken, ex.WantKVBytesPerToken)
				}
				if gotGPUs := plan.PrefillGPUs + plan.DecodeGPUs; gotGPUs != ex.WantTotalGPUs {
					t.Errorf("PrefillGPUs+DecodeGPUs = %d, want %d", gotGPUs, ex.WantTotalGPUs)
				}
				if plan.MeetsSLA != ex.WantMeetsSLA {
					t.Errorf("MeetsSLA = %v, want %v (TTFT=%.2fms TPOT=%.2fms)",
						plan.MeetsSLA, ex.WantMeetsSLA, plan.EstimatedTTFTMs, plan.EstimatedTPOTMs)
				}
				if ex.WantHasConflicts && len(plan.Conflicts) == 0 {
					t.Errorf("expected non-empty Conflicts for %s, got none", ex.Generation)
				}
				if !ex.WantHasConflicts && len(plan.Conflicts) != 0 {
					t.Errorf("unexpected Conflicts for %s: %v", ex.Generation, plan.Conflicts)
				}
			})
		}
	}
	if found < 3 {
		t.Fatalf("validated %d pd-plan-example blocks across runbooks, want >= 3", found)
	}
}

func TestPDRunbooksFailoverDrill(t *testing.T) {
	rack := Topology{Trays: 18, GPUsPerTray: 4, SpareTrays: 1}
	if err := rack.Validate(); err != nil {
		t.Fatalf("rack.Validate: %v", err)
	}
	var events []CoordinatorEvent
	coord := &Coordinator{
		Topology:    rack,
		ActiveRanks: rack.Active(),
		SpareRanks:  rack.Spares(),
		RadixTrees:  map[int]*RadixPageAllocator{},
		Trace: func(ev CoordinatorEvent) {
			events = append(events, ev)
		},
	}

	// Non-fatal XID leaves membership untouched.
	if _, _, err := coord.FailoverRank(0, 31); !errors.Is(err, ErrXIDNotFatal) {
		t.Fatalf("FailoverRank(non-fatal XID 31) err = %v, want ErrXIDNotFatal", err)
	}

	// Fatal XID 149 (NVLink fault) replaces rank 0 with first spare (rank 68).
	newActive, repl, err := coord.FailoverRank(0, 149)
	if err != nil {
		t.Fatalf("FailoverRank(0, 149): %v", err)
	}
	if repl != 68 || newActive[0] != 68 {
		t.Fatalf("FailoverRank(0, 149) = (repl=%d, active[0]=%d), want (68, 68)", repl, newActive[0])
	}

	// Tray failover on tray 1 (ranks 4..7) uses remaining 3 spares (69, 70, 71)
	// and drops 1 rank cleanly.
	tf, err := coord.FailoverTray(1)
	if err != nil {
		t.Fatalf("FailoverTray(1): %v", err)
	}
	if len(tf.Replaced) != 3 || len(tf.Dropped) != 1 || len(tf.Active) != 67 {
		t.Fatalf("FailoverTray(1) = (replaced=%d dropped=%d active=%d), want (3, 1, 67)",
			len(tf.Replaced), len(tf.Dropped), len(tf.Active))
	}
	if len(events) != 3 || events[0].Version != CoordinatorTraceVersion {
		t.Fatalf("expected 3 traced CoordinatorEvents at version %d, got %d", CoordinatorTraceVersion, len(events))
	}
}
