package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type staticHoldout struct {
	MaxYieldRun     int64    `json:"max_yield_run"`
	VectorAlignment int      `json:"vector_alignment"`
	TileOpcodes     []string `json:"tile_opcodes"`
	SASSOpcodes     []string `json:"sass_opcodes"`
}

func gradeTask(card *scorecard, latest, dir string, task task) error {
	card.Task = task.ID
	seed, err := os.ReadFile(filepath.Join(dir, "seed.txtar"))
	if err != nil {
		return err
	}
	card.Artifacts["seed_sha256"] = cudakorrect.SHA256Hex(seed)
	var holdout staticHoldout
	if !task.Static || task.StaticCheck != "" {
		raw, err := os.ReadFile(filepath.Join(dir, "holdout_fixture.json"))
		if err != nil {
			return err
		}
		digest := cudakorrect.SHA256Hex(raw)
		if task.Static {
			public, err := os.ReadFile(filepath.Join(dir, "fixture.json"))
			if err != nil {
				return err
			}
			card.Artifacts["public_fixture_sha256"] = cudakorrect.SHA256Hex(public)
			card.Artifacts["heldout_fixture_sha256"] = digest
			card.Correctness.HoldoutState = "not_run"
			if err := json.Unmarshal(raw, &holdout); err != nil {
				return err
			}
		} else if card.Artifacts["heldout_fixture_sha256"] != digest {
			return errors.New("run has no evidence for the configured holdout fixture")
		}
	}
	if !card.Pass {
		return nil
	}
	return checkTask(card, latest, seed, task, holdout)
}

func checkTask(card *scorecard, latest string, seed []byte, task task, holdout staticHoldout) error {
	data, err := os.ReadFile(latest)
	if err != nil {
		return err
	}
	files, err := verifiedArchive(data)
	if err != nil {
		return err
	}
	members := txtar.Parse(seed).Files
	for _, f := range members {
		actual, ok := files[f.Name]
		if !ok {
			return fmt.Errorf("seed file missing from final archive: %q", f.Name)
		}
		if !slices.Contains(task.Writable, f.Name) && !bytes.Equal(f.Data, actual) {
			return fmt.Errorf("read-only seed file changed: %q", f.Name)
		}
	}
	for _, name := range task.RequireEdits {
		i := slices.IndexFunc(members, func(f txtar.File) bool { return f.Name == name })
		if i < 0 || len(files[name]) == 0 || bytes.Equal(members[i].Data, files[name]) {
			return fmt.Errorf("required edit missing for %q", name)
		}
	}
	switch task.StaticCheck {
	case "stream":
		err = checkStreamContract(files, holdout)
	case "tile":
		err = checkTileContract(files, holdout)
	case "":
		return nil
	default:
		return fmt.Errorf("unknown static check %q", task.StaticCheck)
	}
	pass := err == nil
	card.Pass = pass
	card.Correctness.Holdout = &pass
	card.Correctness.HoldoutState = "pass"
	// Static holdout checks are applied once, to the final archive.
	card.Correctness.FirstPass = nil
	if !pass {
		card.Correctness.HoldoutState = "holdout_mismatch"
		return err
	}
	n := card.Correctness.Iterations
	card.Correctness.FirstPass = &n
	return nil
}

func checkStreamContract(files map[string][]byte, h staticHoldout) error {
	if h.MaxYieldRun <= 0 || h.VectorAlignment <= 0 {
		return errors.New("invalid stream holdout contract")
	}
	const (
		hostPath = "host/launch.go"
		cudaPath = "kernel/stream_copy.cu"
		ptxPath  = "ptx/stream_copy.ptx"
		entry    = "stream_copy_v4"
	)
	// This seed's Go contract uses three whole aligned buffers. A slice
	// expression can change alignment even if its element type is unchanged.
	gofile, err := parser.ParseFile(token.NewFileSet(), hostPath, files[hostPath], 0)
	if err != nil {
		return err
	}
	var launches, valid int
	ast.Inspect(gofile, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		name, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || name.Sel.Name != "Launch" {
			return true
		}
		launches++
		if len(call.Args) != 4 || call.Ellipsis.IsValid() {
			return true
		}
		lit, ok := call.Args[0].(*ast.BasicLit)
		if !ok || lit.Kind != token.STRING {
			return true
		}
		symbol, err := strconv.Unquote(lit.Value)
		if err != nil || symbol != entry {
			return true
		}
		for i, want := range []string{"src", "dst", "flag"} {
			id, ok := call.Args[i+1].(*ast.Ident)
			if !ok || id.Name != want {
				return true
			}
		}
		valid++
		return true
	})
	if launches != 1 || valid != 1 {
		return errors.New("expected one stream_copy_v4 launch with the three whole aligned buffers")
	}
	ptx := string(files[ptxPath])
	clause, err := hotswap.DeriveYield(ptx, entry, 2)
	if err != nil {
		return err
	}
	if clause.StopPoints < 1 || clause.MaxRun > h.MaxYieldRun {
		return errors.New("PTX yield interval exceeds the holdout contract")
	}
	contract, err := hotswap.DeriveContract(ptx, entry)
	if err != nil {
		return err
	}
	for _, index := range []int{0, 1} {
		found := false
		for _, a := range contract.Alignment {
			if a.Param == index && int(a.Bytes) == h.VectorAlignment {
				found = true
			}
		}
		if !found {
			return fmt.Errorf("PTX no longer carries the 16-byte vector contract for parameter %d", index)
		}
	}
	var links []cudalsp.ProvenanceLink
	if err := json.Unmarshal(files["diagnostics/provenance.json"], &links); err != nil {
		return fmt.Errorf("decode provenance links: %w", err)
	}
	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	eng.OpenDocument("file:///"+cudaPath, "cuda", 1, string(files[cudaPath]))
	eng.OpenDocument("file:///"+ptxPath, "ptx", 1, ptx)
	goLinked, cudaLinked := false, false
	for _, link := range links {
		from := strings.TrimPrefix(link.FromURI, "file:///")
		to := strings.TrimPrefix(link.ToURI, "file:///")
		if to != ptxPath || link.Entry != entry ||
			link.FromDigest != cudakorrect.SHA256Hex(files[from]) ||
			link.ToDigest != cudakorrect.SHA256Hex(files[to]) {
			continue
		}
		switch {
		case from == hostPath && link.Kind == "go-launch":
			goLinked = true
		case from == cudaPath && link.Kind == "cuda-to-ptx":
			if _, err := eng.LinkArtifacts(link); err != nil {
				return err
			}
			cudaLinked = true
		}
	}
	if !goLinked || !cudaLinked {
		return errors.New("missing current Go and CUDA links to PTX")
	}
	snap := eng.Snapshot()
	for line, text := range strings.Split(string(files[cudaPath]), "\n") {
		if col := strings.Index(text, "*out = *in"); col >= 0 {
			correlation := snap.Correlate("file:///"+cudaPath, cudalsp.Position{Line: line, Character: col})
			if len(correlation.PTX) > 0 {
				return nil
			}
		}
	}
	return errors.New("CUDA vector store has no provenance-linked PTX line")
}

func checkTileContract(files map[string][]byte, h staticHoldout) error {
	if len(h.TileOpcodes) == 0 || len(h.SASSOpcodes) == 0 {
		return errors.New("invalid tile holdout contract")
	}
	m, err := tileir.ParseString(string(files["ir/update.tileir"]))
	if err != nil {
		return err
	}
	if err := m.AssertOpcodes("update", h.TileOpcodes, tileir.ForbidScalarMemoryFallbacks); err != nil {
		return err
	}
	dis, err := sass.ParseString(string(files["isa/reduce_cta.sass"]))
	if err != nil {
		return err
	}
	return dis.AssertOpcodes("reduce_cta", h.SASSOpcodes, nil)
}
