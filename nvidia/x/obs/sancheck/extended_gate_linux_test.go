//go:build linux && sanitizer

package sancheck_test

import (
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudafuse "github.com/tmc/lib/nvidia/x/ir/lower"
	cudaquant "github.com/tmc/lib/nvidia/x/nn/quant"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	"github.com/tmc/lib/nvidia/x/obs/cudatimer"
	obs_iket "github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
	tile_layout "github.com/tmc/lib/nvidia/x/tile/layout"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

type rawRange struct {
	ptr  driver.DevicePtr
	size uint64
}

func (r rawRange) Allocation() (driver.DevicePtr, uint64) { return r.ptr, r.size }

func compilePTX(t *testing.T, nvcc, arch, dir, name, ptxSrc string) []byte {
	t.Helper()
	ptxPath := filepath.Join(dir, name+".ptx")
	outPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(ptxPath, []byte(ptxSrc), 0o644); err != nil {
		t.Fatalf("write %s: %v", ptxPath, err)
	}
	ptxas := filepath.Join(filepath.Dir(nvcc), "ptxas")
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, ptxas, "-arch="+arch, "-o", outPath, ptxPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ptxas %s (%s): %v\n%s", name, arch, err, out)
	}
	b, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read %s: %v", outPath, err)
	}
	return b
}

func compileCUFlags(t *testing.T, nvcc, arch, dir, name, src string, extraFlags ...string) []byte {
	t.Helper()
	srcPath := filepath.Join(dir, name+".cu")
	outPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", srcPath, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	args := append([]string{"-arch=" + arch, "--cubin"}, extraFlags...)
	args = append(args, "-o", outPath, srcPath)
	cmd := exec.CommandContext(ctx, nvcc, args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc %s (%s): %v\n%s", name, arch, err, out)
	}
	b, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read %s: %v", outPath, err)
	}
	return b
}

// loadGoStringConsts parses top-level string constants from a Go source file.
func loadGoStringConsts(t *testing.T, path string) map[string]string {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	out := make(map[string]string)
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.CONST {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for i, name := range vs.Names {
				if i >= len(vs.Values) {
					continue
				}
				lit, ok := vs.Values[i].(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					continue
				}
				if s, err := strconv.Unquote(lit.Value); err == nil {
					out[name.Name] = s
				}
			}
		}
	}
	return out
}

// TestLibNvidiaExtendedKernelsSanpatch runs in-process sanpatch or external
// compute-sanitizer across 70 additional runnable non-DS4 kernels spanning
// nvidia/x/nn, nvidia/x/tile, nvidia/x/ir/lower, nvidia/x/obs, nvidia/x/fabric,
// nvidia/x/cmd/internal/kernelfuzz (K1-K8), and examples/llama-infer/forward.cu.
func TestLibNvidiaExtendedKernelsSanpatch(t *testing.T) {
	h := cudatest.EnsureLock(t)
	t.Logf("gpu-lock: %s", h.Owner().String())

	nvcc, _ := cudatest.NVCC(t)
	arch := detectTargetArch(t, nvcc)
	ctx := context.Background()
	drvVer := sancheck.DriverVersion(ctx)
	dir := t.TempDir()

	externalMode := os.Getenv("SANCHECK_MODE") == "external"
	var oracle *sanpatch.Oracle
	if !externalMode {
		patchCubin, info, err := sanpatch.CompilePatchCubin(ctx, nvcc, arch, dir)
		if err != nil {
			t.Fatalf("CompilePatchCubin(%s): %v", arch, err)
		}
		t.Logf("sanpatch Control 0 PASS: sm_%d sym=%s", info.Arch, info.SymbolName)

		oracle, err = sanpatch.Install(sancheck.DefaultSanpatchConfig(patchCubin))
		if err != nil {
			t.Fatalf("sanpatch.Install: %v", err)
		}
		defer func() { _ = oracle.Close() }()
	} else {
		t.Logf("SANCHECK_MODE=external: skipping in-process sanpatch for external compute-sanitizer run")
	}

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()
	pctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatalf("PrimaryContext: %v", err)
	}
	rawCtx := pctx.Raw()
	stream := dev.DefaultStream()

	setRanges := func(bufs ...allocRange) {
		if oracle != nil {
			_ = oracle.SetRanges(toRanges(bufs...)...)
		}
	}
	runLaunch := func(launch func() error) (sanpatch.Tracker, error) {
		if oracle == nil {
			if err := launch(); err != nil {
				return sanpatch.Tracker{}, err
			}
			return sanpatch.Tracker{}, stream.Synchronize(ctx)
		}
		var snap sanpatch.Tracker
		err := sancheck.RunSanpatchLaunch(ctx, sancheck.DefaultSanpatchTimeout, oracle, func(_ context.Context) error {
			if err := launch(); err != nil {
				return err
			}
			var sErr error
			snap, sErr = oracle.Snapshot(rawCtx, stream.Raw())
			return sErr
		})
		return snap, err
	}

	rec := &sancheck.Receipt{
		Format:        sancheck.FormatVersion,
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
		Verdict:       receipt.Pass,
		DriverVersion: drvVer,
		TargetSM:      arch,
		KernelsTotal:  70,
	}
	checked := make(map[string]bool)

	recordResult := func(kernel string, cubin []byte, dynSmem int64, block [3]int, entries []sancheck.Entry) {
		checked[kernel] = true
		rec.Entries = append(rec.Entries, entries...)
		if len(cubin) > 0 {
			proof, pErr := sancheck.AnalyzeStaticCubin(cubin, kernel, dynSmem, block)
			if pErr != nil {
				t.Logf("static analysis note (%s): %v", kernel, pErr)
			} else if bugs := sancheck.CrossCheckStatic(proof, entries); len(bugs) > 0 {
				rec.SoundnessBugs = append(rec.SoundnessBugs, bugs...)
				rec.Verdict = receipt.Fail
				for _, b := range bugs {
					t.Errorf("%s: %s (%s)", b.Code, b.Kernel, b.Message)
				}
			}
		}
		for _, e := range entries {
			if e.Verdict == receipt.Fail {
				rec.Verdict = receipt.Fail
				t.Errorf("%s failed at %s shape %v: %+v", kernel, e.ShapeSource, e.Shape, e.Findings)
			}
		}
	}

	makeEntry := func(kernel string, sh sancheck.LegalShape, snap sanpatch.Tracker) sancheck.Entry {
		v := receipt.Pass
		var findings []sancheck.Finding
		if snap.Violations > 0 {
			v = receipt.Fail
			fv, _ := snap.Violation()
			kind := "global_oob"
			switch fv.Flags & sanpatch.KindMask {
			case sanpatch.KindSharedOOB:
				kind = "shared_oob"
			case sanpatch.KindBarrierDiverge:
				kind = "barrier_diverge"
			}
			findings = append(findings, sancheck.Finding{
				Severity: "error",
				Headline: fmt.Sprintf("sanpatch %s flags=%#x addr=%#x size=%d", kind, fv.Flags, fv.Addr, fv.Size),
				PC:       fmt.Sprintf("%#x", fv.PC),
			})
		}
		return sancheck.Entry{
			Kernel:        kernel,
			Tool:          sancheck.ToolSanpatch,
			ToolVersion:   "sanpatch-multi",
			DriverVersion: drvVer,
			TargetSM:      arch,
			ShapeSource:   sh.Source,
			Shape:         sh.Params,
			Verdict:       v,
			ErrorCount:    int(snap.Violations),
			Findings:      findings,
		}
	}

	// 1. nvidia/x/nn/kv/fp4_paged.cu (7 decode/merge/gated kernels)
	fp4DecodeKernels := []string{
		"DecodePagedNVFP4", "DecodePagedMXFP4",
		"DecodePartialPagedNVFP4", "DecodePartialPagedMXFP4",
		"MergePagedFP4",
		"DecodeGatedNVFP4", "DecodeGatedMXFP4",
	}
	if wantFamily("fp4_paged_decode", fp4DecodeKernels...) {
		t.Run("fp4_paged_decode", func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("..", "..", "nn", "kv", "fp4_paged.cu"))
			if err != nil {
				t.Fatalf("read fp4_paged.cu: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "fp4_paged_ext", string(src))
			dumpCubin(t, "fp4_paged_ext", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()

			for _, tc := range []struct {
				name    string
				group   int
				partial bool
			}{
				{"DecodePagedNVFP4", 16, false},
				{"DecodePagedMXFP4", 32, false},
				{"DecodePartialPagedNVFP4", 16, true},
				{"DecodePartialPagedMXFP4", 32, true},
			} {
				if !wantKernel(tc.name, "fp4_paged_decode") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"tokens": 16, "queries": 2}},
					Params: []sancheck.ParamBound{
						{Name: "tokens", Min: 1, Max: 24, Align: 1, Tile: 8, AllowOdd: true},
						{Name: "queries", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
					},
				}, 8)
				const pageSize = 8
				var entries []sancheck.Entry
				for _, sh := range shapes {
					tokens, queries := sh.Params["tokens"], sh.Params["queries"]
					pagesPerQ := (tokens + pageSize - 1) / pageSize
					pageCount := max(pagesPerQ, 4)
					totalRows := pageCount * pageSize
					qB := allocZero[float32](t, dev, queries*128)
					packedB := allocZero[uint8](t, dev, totalRows*128)
					scalesB := allocZero[uint8](t, dev, totalRows*(256/tc.group))
					pagesB := allocZero[int32](t, dev, queries*pagesPerQ)
					pHost := make([]int32, queries*pagesPerQ)
					for i := range pHost {
						pHost[i] = int32(i % pageCount)
					}
					_ = pagesB.CopyFromHost(pHost)
					parts := 1
					outElems := queries * 128
					if tc.partial {
						parts = 2
						outElems = queries * parts * 130
					}
					outB, _ := cuda.Alloc[float32](dev, outElems)
					setRanges(qB, packedB, scalesB, pagesB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(queries), uint32(parts), 1).Block(128, 1, 1).On(stream).Launch(
							qB, packedB, scalesB, pagesB, outB, int32(tokens), int32(pageSize), int32(pagesPerQ), int32(pageCount))
					})
					_ = qB.Close()
					_ = packedB.Close()
					_ = scalesB.Close()
					_ = pagesB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, err)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}

			if wantKernel("MergePagedFP4", "fp4_paged_decode") {
				fn, err := mod.Function("MergePagedFP4")
				if err != nil {
					t.Fatalf("Function(MergePagedFP4): %v", err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "MergePagedFP4",
					Tested: []map[string]int{{"queries": 2, "parts": 2}},
					Params: []sancheck.ParamBound{
						{Name: "queries", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "parts", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					q, parts := sh.Params["queries"], sh.Params["parts"]
					stB := allocZero[float32](t, dev, q*parts*130)
					outB, _ := cuda.Alloc[float32](dev, q*128)
					setRanges(stB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(q), 1, 1).Block(128, 1, 1).On(stream).Launch(stB, outB, int32(parts))
					})
					_ = stB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("MergePagedFP4 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("MergePagedFP4", sh, snap))
				}
				recordResult("MergePagedFP4", cubin, 0, [3]int{128, 1, 1}, entries)
			}

			for _, tc := range []struct {
				name  string
				group int
			}{
				{"DecodeGatedNVFP4", 16},
				{"DecodeGatedMXFP4", 32},
			} {
				if !wantKernel(tc.name, "fp4_paged_decode") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"batch": 1, "pos": 7}},
					Params: []sancheck.ParamBound{
						{Name: "batch", Min: 1, Max: 2, Align: 1, Tile: 1},
						{Name: "pos", Min: 0, Max: 15, Align: 1, Tile: 8, AllowOdd: true},
					},
				}, 8)
				const qHeads, kvHeads, layers, layer, maxSeq, slotCount = 2, 1, 1, 0, 16, 2
				totalRows := slotCount * layers * kvHeads * maxSeq * 2
				var entries []sancheck.Entry
				for _, sh := range shapes {
					batch, pos := sh.Params["batch"], sh.Params["pos"]
					qB := allocZero[float32](t, dev, batch*qHeads*256)
					gB := allocZero[float32](t, dev, batch*qHeads*256)
					packedB := allocZero[uint8](t, dev, totalRows*128)
					scalesB := allocZero[uint8](t, dev, totalRows*(256/tc.group))
					slotsB := allocZero[int32](t, dev, batch)
					posB := allocZero[int32](t, dev, batch)
					pHost := make([]int32, batch)
					for i := range pHost {
						pHost[i] = int32(pos)
					}
					_ = posB.CopyFromHost(pHost)
					outB, _ := cuda.Alloc[float32](dev, batch*qHeads*256)
					setRanges(qB, gB, packedB, scalesB, slotsB, posB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(qHeads, uint32(batch), 1).Block(128, 1, 1).On(stream).Launch(
							qB, gB, packedB, scalesB, slotsB, posB, outB,
							int32(qHeads), int32(kvHeads), int32(layers), int32(layer), int32(maxSeq), int32(slotCount))
					})
					_ = qB.Close()
					_ = gB.Close()
					_ = packedB.Close()
					_ = scalesB.Close()
					_ = slotsB.Close()
					_ = posB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, err)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}
		})
	}

	// 2. nvidia/x/nn/spec/paralleldraft/kernels.cu (11 additional kernels)
	pdExtraKernels := []string{
		"pd_rmsnorm", "pd_rmsnorm_rows", "pd_argmax", "pd_confidence_prefix",
		"pd_accept_greedy", "pd_gemm_bf16", "pd_head_norm_rope",
		"pd_swiglu", "pd_add", "pd_embed_bf16", "pd_mofa_bf16",
	}
	if wantFamily("paralleldraft_extra", pdExtraKernels...) {
		t.Run("paralleldraft_extra", func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("..", "..", "nn", "spec", "paralleldraft", "kernels.cu"))
			if err != nil {
				t.Fatalf("read paralleldraft: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "paralleldraft_ext", string(src))
			dumpCubin(t, "paralleldraft_ext", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()

			if wantKernel("pd_rmsnorm", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_rmsnorm")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_rmsnorm",
					Tested: []map[string]int{{"n": 256}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					xB := allocZero[float32](t, dev, n)
					wB := allocZero[float32](t, dev, n)
					oB, _ := cuda.Alloc[float32](dev, n)
					setRanges(xB, wB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, oB, uint32(n), float32(1e-5))
					})
					_ = xB.Close()
					_ = wB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_rmsnorm %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_rmsnorm", sh, snap))
				}
				recordResult("pd_rmsnorm", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_rmsnorm_rows", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_rmsnorm_rows")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_rmsnorm_rows",
					Tested: []map[string]int{{"rows": 2, "n": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "n", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, n := sh.Params["rows"], sh.Params["n"]
					xB := allocZero[float32](t, dev, rows*n)
					wB := allocZero[float32](t, dev, n)
					oB, _ := cuda.Alloc[float32](dev, rows*n)
					setRanges(xB, wB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, oB, uint32(n), float32(1e-5))
					})
					_ = xB.Close()
					_ = wB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_rmsnorm_rows %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_rmsnorm_rows", sh, snap))
				}
				recordResult("pd_rmsnorm_rows", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_argmax", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_argmax")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_argmax",
					Tested: []map[string]int{{"n": 256}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 1025, Align: 1, Tile: 256, AllowOdd: true}},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					vB := allocZero[float32](t, dev, n)
					oB, _ := cuda.Alloc[int32](dev, 2)
					setRanges(vB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(vB, oB, uint32(n), uint32(0))
					})
					_ = vB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_argmax %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_argmax", sh, snap))
				}
				recordResult("pd_argmax", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_confidence_prefix", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_confidence_prefix")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_confidence_prefix",
					Tested: []map[string]int{{"rows": 4}},
					Params: []sancheck.ParamBound{{Name: "rows", Min: 1, Max: 17, Align: 1, Tile: 8, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows := sh.Params["rows"]
					pB := allocZero[float32](t, dev, rows)
					lB, _ := cuda.Alloc[uint32](dev, 1)
					setRanges(pB, lB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(pB, lB, uint32(rows), float32(0.5))
					})
					_ = pB.Close()
					_ = lB.Close()
					if err != nil {
						t.Fatalf("pd_confidence_prefix %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_confidence_prefix", sh, snap))
				}
				recordResult("pd_confidence_prefix", cubin, 0, [3]int{1, 1, 1}, entries)
			}

			if wantKernel("pd_accept_greedy", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_accept_greedy")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_accept_greedy",
					Tested: []map[string]int{{"gamma": 4}},
					Params: []sancheck.ParamBound{{Name: "gamma", Min: 1, Max: 9, Align: 1, Tile: 4, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					g := sh.Params["gamma"]
					tB := allocZero[int32](t, dev, g+1)
					dB := allocZero[int32](t, dev, g)
					rB, _ := cuda.Alloc[int32](dev, 2)
					setRanges(tB, dB, rB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(tB, dB, uint32(g), rB)
					})
					_ = tB.Close()
					_ = dB.Close()
					_ = rB.Close()
					if err != nil {
						t.Fatalf("pd_accept_greedy %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_accept_greedy", sh, snap))
				}
				recordResult("pd_accept_greedy", cubin, 0, [3]int{1, 1, 1}, entries)
			}

			if wantKernel("pd_gemm_bf16", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_gemm_bf16")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_gemm_bf16",
					Tested: []map[string]int{{"rows": 2, "in": 64, "out": 16}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "in", Min: 8, Max: 64, Align: 8, Tile: 32},
						{Name: "out", Min: 1, Max: 17, Align: 1, Tile: 8, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, inD, outD := sh.Params["rows"], sh.Params["in"], sh.Params["out"]
					wB := allocZero[uint16](t, dev, outD*inD)
					xB := allocZero[float32](t, dev, rows*inD)
					yB, _ := cuda.Alloc[float32](dev, rows*outD)
					setRanges(wB, xB, yB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((outD+7)/8), 1, 1).Block(256, 1, 1).On(stream).Launch(
							wB, xB, yB, uint32(rows), uint32(inD), uint32(outD))
					})
					_ = wB.Close()
					_ = xB.Close()
					_ = yB.Close()
					if err != nil {
						t.Fatalf("pd_gemm_bf16 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_gemm_bf16", sh, snap))
				}
				recordResult("pd_gemm_bf16", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_head_norm_rope", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_head_norm_rope")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_head_norm_rope",
					Tested: []map[string]int{{"rows": 2, "heads": 4, "dim": 64}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "heads", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "dim", Min: 32, Max: 128, Align: 32, Tile: 64},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, heads, d := sh.Params["rows"], sh.Params["heads"], sh.Params["dim"]
					xB := allocZero[float32](t, dev, rows*heads*d)
					wB := allocZero[float32](t, dev, d)
					pB := allocZero[int32](t, dev, rows)
					fB := allocZero[float32](t, dev, d/2)
					setRanges(xB, wB, pB, fB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(heads), uint32(rows), 1).Block(uint32(d), 1, 1).On(stream).Launch(
							xB, wB, pB, fB, uint32(heads), uint32(d), float32(1e-5))
					})
					_ = xB.Close()
					_ = wB.Close()
					_ = pB.Close()
					_ = fB.Close()
					if err != nil {
						t.Fatalf("pd_head_norm_rope %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_head_norm_rope", sh, snap))
				}
				recordResult("pd_head_norm_rope", cubin, 0, [3]int{64, 1, 1}, entries)
			}

			if wantKernel("pd_swiglu", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_swiglu")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_swiglu",
					Tested: []map[string]int{{"rows": 2, "ffn": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "ffn", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, ffn := sh.Params["rows"], sh.Params["ffn"]
					guB := allocZero[float32](t, dev, rows*2*ffn)
					oB, _ := cuda.Alloc[float32](dev, rows*ffn)
					setRanges(guB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((ffn+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(guB, oB, uint32(ffn))
					})
					_ = guB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_swiglu %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_swiglu", sh, snap))
				}
				recordResult("pd_swiglu", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_add", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_add")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_add",
					Tested: []map[string]int{{"n": 256}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					aB := allocZero[float32](t, dev, n)
					bB := allocZero[float32](t, dev, n)
					oB, _ := cuda.Alloc[float32](dev, n)
					setRanges(aB, bB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(aB, bB, oB, uint32(n))
					})
					_ = aB.Close()
					_ = bB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_add %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_add", sh, snap))
				}
				recordResult("pd_add", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_embed_bf16", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_embed_bf16")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_embed_bf16",
					Tested: []map[string]int{{"rows": 2, "width": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "width", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w := sh.Params["rows"], sh.Params["width"]
					tblB := allocZero[uint16](t, dev, 8*w)
					tokB := allocZero[int32](t, dev, rows)
					oB, _ := cuda.Alloc[float32](dev, rows*w)
					setRanges(tblB, tokB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(tblB, tokB, oB, uint32(w))
					})
					_ = tblB.Close()
					_ = tokB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_embed_bf16 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_embed_bf16", sh, snap))
				}
				recordResult("pd_embed_bf16", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pd_mofa_bf16", "paralleldraft_extra") {
				fn, _ := mod.Function("pd_mofa_bf16")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_mofa_bf16",
					Tested: []map[string]int{{"rows": 2, "width": 256, "layers": 3}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "width", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
						{Name: "layers", Min: 1, Max: 4, Align: 1, Tile: 2},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w, l := sh.Params["rows"], sh.Params["width"], sh.Params["layers"]
					inB := allocZero[uint16](t, dev, l*rows*w)
					wB := allocZero[float32](t, dev, l)
					oB, _ := cuda.Alloc[float32](dev, rows*w)
					setRanges(inB, wB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(
							inB, wB, oB, uint32(l), uint32(rows), uint32(w))
					})
					_ = inB.Close()
					_ = wB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_mofa_bf16 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_mofa_bf16", sh, snap))
				}
				recordResult("pd_mofa_bf16", cubin, 0, [3]int{256, 1, 1}, entries)
			}
		})
	}

	// 3. nvidia/x/nn/quant & nvidia/x/nn/sample (2 kernels: rms_quant_q8_1, ArgmaxLogits)
	if wantFamily("nn_quant_sample", "rms_quant_q8_1", "ArgmaxLogits") {
		t.Run("nn_quant_sample", func(t *testing.T) {
			if wantKernel("rms_quant_q8_1", "nn_quant_sample") {
				cubin := compileCU(t, nvcc, arch, dir, "rms_quant_q8_1", cudaquant.RMSNormQ8_1Source())
				dumpCubin(t, "rms_quant_q8_1", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule(rms_quant_q8_1): %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, err := mod.Function("rms_quant_q8_1")
				if err != nil {
					t.Fatalf("Function(rms_quant_q8_1): %v", err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "rms_quant_q8_1",
					Tested: []map[string]int{{"rows": 2, "cols": 64}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "cols", Min: 32, Max: 128, Align: 32, Tile: 64},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, cols := sh.Params["rows"], sh.Params["cols"]
					inB := allocZero[float32](t, dev, rows*cols)
					wB := allocZero[float32](t, dev, cols)
					// Q8_1 block is 36 bytes per 32 elements (2x fp16 + 32x int8).
					outB, _ := cuda.Alloc[uint8](dev, rows*(cols/32)*36)
					setRanges(inB, wB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(
							inB, wB, outB, uint32(rows), uint32(cols), float32(1e-5), uint32(1))
					})
					_ = inB.Close()
					_ = wB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("rms_quant_q8_1 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("rms_quant_q8_1", sh, snap))
				}
				recordResult("rms_quant_q8_1", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("ArgmaxLogits", "nn_quant_sample") {
				cubin := compileCU(t, nvcc, arch, dir, "argmax_logits", cudasample.ArgmaxKernelTemplate)
				dumpCubin(t, "argmax_logits", cubin)
				var rawMod driver.Module
				var bestPtr, donePtr driver.DevicePtr
				var bestSz, doneSz uint
				if err := pctx.Run(func() error {
					var mErr error
					rawMod, mErr = driver.ModuleLoadData(cubin)
					if mErr != nil {
						return mErr
					}
					bestPtr, bestSz, mErr = rawMod.Global("argmax_best")
					if mErr != nil {
						_ = rawMod.Close()
						return mErr
					}
					donePtr, doneSz, mErr = rawMod.Global("argmax_done")
					if mErr != nil {
						_ = rawMod.Close()
						return mErr
					}
					return nil
				}); err != nil {
					t.Fatalf("LoadModule/Global(ArgmaxLogits): %v", err)
				}
				mod, err := cuda.OwnModule(dev, rawMod)
				if err != nil {
					_ = pctx.Run(func() error { return rawMod.Close() })
					t.Fatalf("OwnModule(ArgmaxLogits): %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, err := mod.Function("ArgmaxLogits")
				if err != nil {
					t.Fatalf("Function(ArgmaxLogits): %v", err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "ArgmaxLogits",
					Tested: []map[string]int{{"vocab": 1024}},
					Params: []sancheck.ParamBound{{Name: "vocab", Min: 1, Max: 4097, Align: 1, Tile: 256, AllowOdd: true}},
				}, 8)
				bestRange := rawRange{ptr: bestPtr, size: uint64(bestSz)}
				doneRange := rawRange{ptr: donePtr, size: uint64(doneSz)}
				var entries []sancheck.Entry
				for _, sh := range shapes {
					vocab := sh.Params["vocab"]
					logB := allocZero[float32](t, dev, vocab)
					outB, _ := cuda.Alloc[int32](dev, 1)
					setRanges(logB, outB, bestRange, doneRange)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(logB, outB, int32(vocab))
					})
					_ = logB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("ArgmaxLogits %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("ArgmaxLogits", sh, snap))
				}
				recordResult("ArgmaxLogits", cubin, 0, [3]int{256, 1, 1}, entries)
			}
		})
	}

	// 4. nvidia/x/tile/layout (2 kernels: topk_fp32, topk_bf16)
	if wantFamily("tile_layout", "topk_fp32", "topk_bf16") {
		t.Run("tile_layout", func(t *testing.T) {
			for _, tc := range []struct {
				name string
				src  string
				bf16 bool
			}{
				{"topk_fp32", tile_layout.TopKSource, false},
				{"topk_bf16", tile_layout.TopKBF16Source, true},
			} {
				if !wantKernel(tc.name, "tile_layout") {
					continue
				}
				cubin := compileCUFlags(t, nvcc, arch, dir, tc.name, tc.src, "-std=c++17")
				dumpCubin(t, tc.name, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule(%s): %v", tc.name, err)
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					_ = mod.Close()
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"rows": 2, "width": 32, "k": 4}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "width", Min: 4, Max: 65, Align: 1, Tile: 32, AllowOdd: true},
						{Name: "k", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
					},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w, k := sh.Params["rows"], sh.Params["width"], sh.Params["k"]
					lenB := allocZero[int32](t, dev, rows)
					lHost := make([]int32, rows)
					for i := range lHost {
						lHost[i] = int32(w)
					}
					_ = lenB.CopyFromHost(lHost)
					offB := allocZero[int32](t, dev, rows)
					idxB, _ := cuda.Alloc[int32](dev, rows*k)
					valB, _ := cuda.Alloc[float32](dev, rows*k)
					cntB, _ := cuda.Alloc[int32](dev, rows)
					stB, _ := cuda.Alloc[int32](dev, rows)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						inB := allocZero[uint16](t, dev, rows*w)
						setRanges(inB, lenB, offB, idxB, valB, cntB, stB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(rows), 1, 1).Block(1, 1, 1).On(stream).Launch(
								inB, lenB, offB, idxB, valB, cntB, stB, uint64(w), int32(w), int32(k), int32(rows), int32(1))
						})
						_ = inB.Close()
					} else {
						inB := allocZero[float32](t, dev, rows*w)
						setRanges(inB, lenB, offB, idxB, valB, cntB, stB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(rows), 1, 1).Block(1, 1, 1).On(stream).Launch(
								inB, lenB, offB, idxB, valB, cntB, stB, uint64(w), int32(w), int32(k), int32(rows), int32(1))
						})
						_ = inB.Close()
					}
					_ = lenB.Close()
					_ = offB.Close()
					_ = idxB.Close()
					_ = valB.Close()
					_ = cntB.Close()
					_ = stB.Close()
					if launchErr != nil {
						_ = mod.Close()
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				_ = mod.Close()
				recordResult(tc.name, cubin, 0, [3]int{1, 1, 1}, entries)
			}
		})
	}

	// 5. nvidia/x/tile/mega (1 kernel: cudamega_background_tile)
	if wantFamily("tile_mega", mega.BackgroundKernelEntry) {
		t.Run("tile_mega", func(t *testing.T) {
			cubin := compileCUFlags(t, nvcc, arch, dir, "mega_bg", mega.BackgroundKernelSource(), "-std=c++17")
			dumpCubin(t, "mega_bg", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule(mega_bg): %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function(mega.BackgroundKernelEntry)
			if err != nil {
				t.Fatalf("Function(%s): %v", mega.BackgroundKernelEntry, err)
			}
			sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"ctas": 1, "iters": 2}}
			wordsB := allocZero[uint32](t, dev, mega.BackgroundPadWords)
			acksB := allocZero[uint32](t, dev, 1)
			setRanges(wordsB, acksB)
			snap, err := runLaunch(func() error {
				return fn.Grid(1, 1, 1).Block(128, 1, 1).On(stream).Launch(
					wordsB, acksB, uint64(0), uint32(2), uint64(0))
			})
			_ = wordsB.Close()
			_ = acksB.Close()
			if err != nil {
				t.Fatalf("cudamega_background_tile: %v", err)
			}
			recordResult(mega.BackgroundKernelEntry, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{
				makeEntry(mega.BackgroundKernelEntry, sh, snap),
			})
		})
	}

	// 6. nvidia/x/ir/lower + nvidia/x/compile/nvrtc (6 kernels: mhc_* + fused_gate/fused_residual)
	irLowerKernels := []string{
		"mhc_sinkhorn_fp32", "mhc_post_fp32", "mhc_post_bf16", "mhc_fused_fp32",
		"fused_gate", "fused_residual",
	}
	if wantFamily("ir_lower", irLowerKernels...) {
		t.Run("ir_lower", func(t *testing.T) {
			mhcCfg := cudafuse.MHCConfig{Batch: 1, Width: 32, Repeat: 4, Epsilon: 1e-6}
			mhcSrcs, err := cudafuse.MHCSource(mhcCfg)
			if err != nil {
				t.Fatalf("MHCSource: %v", err)
			}
			if wantKernel("mhc_sinkhorn_fp32", "ir_lower") {
				cubin := compileCU(t, nvcc, arch, dir, "mhc_sinkhorn", mhcSrcs[0].Source)
				dumpCubin(t, "mhc_sinkhorn", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule: %v", err)
				}
				fn, _ := mod.Function("mhc_sinkhorn_fp32")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "mhc_sinkhorn_fp32",
					Tested: []map[string]int{{"batch": 2}},
					Params: []sancheck.ParamBound{{Name: "batch", Min: 1, Max: 9, Align: 1, Tile: 4, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					b := sh.Params["batch"]
					lB := allocZero[float32](t, dev, b*16)
					mB, _ := cuda.Alloc[float32](dev, b*16)
					setRanges(lB, mB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((b+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(lB, mB, int32(b))
					})
					_ = lB.Close()
					_ = mB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("mhc_sinkhorn_fp32 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("mhc_sinkhorn_fp32", sh, snap))
				}
				_ = mod.Close()
				recordResult("mhc_sinkhorn_fp32", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("mhc_post_fp32", "ir_lower") {
				cubin := compileCU(t, nvcc, arch, dir, "mhc_post", mhcSrcs[1].Source)
				dumpCubin(t, "mhc_post", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule: %v", err)
				}
				fn, _ := mod.Function("mhc_post_fp32")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"batch": 2, "width": 32}}
				b, w := 2, 32
				cnt := b * 4 * w
				xB := allocZero[float32](t, dev, b*w)
				pB := allocZero[float32](t, dev, b*4)
				rB := allocZero[float32](t, dev, cnt)
				mB := allocZero[float32](t, dev, b*16)
				oB, _ := cuda.Alloc[float32](dev, cnt)
				setRanges(xB, pB, rB, mB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((cnt+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(xB, pB, rB, mB, oB, int32(cnt))
				})
				_ = xB.Close()
				_ = pB.Close()
				_ = rB.Close()
				_ = mB.Close()
				_ = oB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("mhc_post_fp32: %v", err)
				}
				recordResult("mhc_post_fp32", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("mhc_post_fp32", sh, snap)})
			}

			if wantKernel("mhc_post_bf16", "ir_lower") {
				bfSrcs, err := cudafuse.MHCBF16Source(mhcCfg)
				if err != nil {
					t.Fatalf("MHCBF16Source: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "mhc_post_bf16", bfSrcs[1].Source)
				dumpCubin(t, "mhc_post_bf16", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule: %v", err)
				}
				fn, _ := mod.Function("mhc_post_bf16")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"batch": 2, "width": 32}}
				b, w := 2, 32
				cnt := b * 4 * w
				xB := allocZero[uint16](t, dev, b*w)
				pB := allocZero[float32](t, dev, b*4)
				rB := allocZero[uint16](t, dev, cnt)
				mB := allocZero[float32](t, dev, b*16)
				oB, _ := cuda.Alloc[uint16](dev, cnt)
				setRanges(xB, pB, rB, mB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((cnt+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(xB, pB, rB, mB, oB, int32(cnt))
				})
				_ = xB.Close()
				_ = pB.Close()
				_ = rB.Close()
				_ = mB.Close()
				_ = oB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("mhc_post_bf16: %v", err)
				}
				recordResult("mhc_post_bf16", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("mhc_post_bf16", sh, snap)})
			}

			if wantKernel("mhc_fused_fp32", "ir_lower") {
				fusedSrc, err := cudafuse.MHCFusedSource(mhcCfg)
				if err != nil {
					t.Fatalf("MHCFusedSource: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "mhc_fused_fp32", fusedSrc.Source)
				dumpCubin(t, "mhc_fused_fp32", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule: %v", err)
				}
				fn, _ := mod.Function("mhc_fused_fp32")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"batch": 2, "width": 32}}
				b, w := 2, 32
				cnt := b * 4 * w
				lB := allocZero[float32](t, dev, b*16)
				xB := allocZero[float32](t, dev, b*w)
				pB := allocZero[float32](t, dev, b*4)
				rB := allocZero[float32](t, dev, cnt)
				oB, _ := cuda.Alloc[float32](dev, cnt)
				setRanges(lB, xB, pB, rB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((cnt+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(lB, xB, pB, rB, oB, int32(cnt))
				})
				_ = lB.Close()
				_ = xB.Close()
				_ = pB.Close()
				_ = rB.Close()
				_ = oB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("mhc_fused_fp32: %v", err)
				}
				recordResult("mhc_fused_fp32", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("mhc_fused_fp32", sh, snap)})
			}

			for _, name := range []string{"fused_gate", "fused_residual"} {
				if !wantKernel(name, "ir_lower") {
					continue
				}
				g := cudair.NewGraph()
				a := cudair.NewInput(g, "a", []int{256}, cudair.Float32)
				b := cudair.NewInput(g, "b", []int{256}, cudair.Float32)
				if name == "fused_gate" {
					a.Silu().Mul(b)
				} else {
					a.Add(b).Relu()
				}
				fk, err := cudafuse.FuseWithSourceMap(g, name)
				if err != nil {
					t.Fatalf("FuseWithSourceMap(%s): %v", name, err)
				}
				cubin := compileCU(t, nvcc, arch, dir, name, fk.Source)
				dumpCubin(t, name, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule(%s): %v", name, err)
				}
				fn, err := mod.Function(name)
				if err != nil {
					_ = mod.Close()
					t.Fatalf("Function(%s): %v", name, err)
				}
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: name,
					Tested: []map[string]int{{"n": 256}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					aB := allocZero[float32](t, dev, n)
					bB := allocZero[float32](t, dev, n)
					oB, _ := cuda.Alloc[float32](dev, n)
					setRanges(aB, bB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(aB, bB, oB, int32(n))
					})
					_ = aB.Close()
					_ = bB.Close()
					_ = oB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("%s %v: %v", name, sh.Params, err)
					}
					entries = append(entries, makeEntry(name, sh, snap))
				}
				_ = mod.Close()
				recordResult(name, cubin, 0, [3]int{256, 1, 1}, entries)
			}
		})
	}

	// 7. nvidia/x/obs/diag (3 kernels: bw_owned_fill, bw_nonzero, pf_fill)
	if wantFamily("obs_diag", "bw_owned_fill", "bw_nonzero", "pf_fill") {
		t.Run("obs_diag", func(t *testing.T) {
			if wantKernel("bw_owned_fill", "obs_diag") {
				src, err := os.ReadFile(filepath.Join("..", "diag", "bwprobe", "owned.cu"))
				if err != nil {
					t.Fatalf("read owned.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "bw_owned", string(src))
				dumpCubin(t, "bw_owned", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("bw_owned_fill")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "bw_owned_fill",
					Tested: []map[string]int{{"words": 256}},
					Params: []sancheck.ParamBound{{Name: "words", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					w := sh.Params["words"]
					pB, _ := cuda.Alloc[uint32](dev, w)
					setRanges(pB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(pB, uint64(w), uint32(42))
					})
					_ = pB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("bw_owned_fill %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("bw_owned_fill", sh, snap))
				}
				_ = mod.Close()
				recordResult("bw_owned_fill", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("bw_nonzero", "obs_diag") {
				src, err := os.ReadFile(filepath.Join("..", "diag", "bwprobe", "wmix.cu"))
				if err != nil {
					t.Fatalf("read wmix.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "bw_wmix", string(src))
				dumpCubin(t, "bw_wmix", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("bw_nonzero")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "bw_nonzero",
					Tested: []map[string]int{{"words": 256}},
					Params: []sancheck.ParamBound{{Name: "words", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					w := sh.Params["words"]
					pB := allocZero[uint32](t, dev, w)
					cB := allocZero[uint64](t, dev, 1)
					setRanges(pB, cB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(pB, uint64(w), cB)
					})
					_ = pB.Close()
					_ = cB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("bw_nonzero %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("bw_nonzero", sh, snap))
				}
				_ = mod.Close()
				recordResult("bw_nonzero", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			if wantKernel("pf_fill", "obs_diag") {
				src, err := os.ReadFile(filepath.Join("..", "diag", "prefetchprobe", "kernel.cu"))
				if err != nil {
					t.Fatalf("read prefetchprobe/kernel.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "prefetchprobe", string(src))
				dumpCubin(t, "prefetchprobe", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("pf_fill")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pf_fill",
					Tested: []map[string]int{{"words": 256}},
					Params: []sancheck.ParamBound{{Name: "words", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					w := sh.Params["words"]
					pB, _ := cuda.Alloc[uint32](dev, w)
					setRanges(pB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(pB, uint64(w), uint32(7))
					})
					_ = pB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("pf_fill %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pf_fill", sh, snap))
				}
				_ = mod.Close()
				recordResult("pf_fill", cubin, 0, [3]int{256, 1, 1}, entries)
			}
		})
	}

	// 8. nvidia/x/obs/cudatimer/cudatimer.cu (7 kernels: timer_steps + 6 tear kernels)
	timerKernels := append([]string{"timer_steps"}, cudatimer.TearKernels...)
	if wantFamily("obs_cudatimer", timerKernels...) {
		t.Run("obs_cudatimer", func(t *testing.T) {
			if err := os.WriteFile(filepath.Join(dir, "cudaphase.h"), []byte(obs_iket.PhaseHeader), 0o644); err != nil {
				t.Fatalf("write cudaphase.h: %v", err)
			}
			cubin := compileCUFlags(t, nvcc, arch, dir, "cudatimer", cudatimer.Source, "-I"+dir)
			dumpCubin(t, "cudatimer", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule(cudatimer): %v", err)
			}
			defer func() { _ = mod.Close() }()

			if wantKernel("timer_steps", "obs_cudatimer") {
				fn, _ := mod.Function("timer_steps")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"n": 16, "readers": 2}}
				outB, _ := cuda.Alloc[uint64](dev, 2*16)
				setRanges(outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(outB, uint32(16), uint32(0), uint32(0))
				})
				_ = outB.Close()
				if err != nil {
					t.Fatalf("timer_steps: %v", err)
				}
				recordResult("timer_steps", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("timer_steps", sh, snap)})
			}

			for _, tk := range cudatimer.TearKernels {
				if !wantKernel(tk, "obs_cudatimer") {
					continue
				}
				fn, err := mod.Function(tk)
				if err != nil {
					t.Fatalf("Function(%s): %v", tk, err)
				}
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"count": 32, "readers": 1}}
				outB := allocZero[uint64](t, dev, cudatimer.TearRow)
				setRanges(outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(32, 1, 1).On(stream).Launch(outB, uint64(32), uint32(1))
				})
				_ = outB.Close()
				if err != nil {
					t.Fatalf("%s: %v", tk, err)
				}
				recordResult(tk, cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry(tk, sh, snap)})
			}
		})
	}

	// 9. nvidia/x/fabric/nvl72/fabric_transport.go (1 kernel: add_u32 PTX)
	if wantFamily("fabric_nvl72", "add_u32") {
		t.Run("fabric_nvl72", func(t *testing.T) {
			consts := loadGoStringConsts(t, filepath.Join("..", "..", "fabric", "nvl72", "fabric_transport.go"))
			ptxSrc := consts["peerReducePTX"]
			if ptxSrc == "" {
				t.Fatalf("peerReducePTX not found in fabric_transport.go")
			}
			cubin := compilePTX(t, nvcc, arch, dir, "fabric_add_u32", ptxSrc)
			dumpCubin(t, "fabric_add_u32", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule(add_u32): %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("add_u32")
			if err != nil {
				t.Fatalf("Function(add_u32): %v", err)
			}
			shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
				Kernel: "add_u32",
				Tested: []map[string]int{{"n": 128}},
				Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 300, Align: 1, Tile: 128, AllowOdd: true}},
			}, 6)
			var entries []sancheck.Entry
			for _, sh := range shapes {
				n := sh.Params["n"]
				dstB := allocZero[uint32](t, dev, n)
				srcB := allocZero[uint32](t, dev, n)
				setRanges(dstB, srcB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(128, 1, 1).On(stream).Launch(dstB, srcB, uint32(n))
				})
				_ = dstB.Close()
				_ = srcB.Close()
				if err != nil {
					t.Fatalf("add_u32 %v: %v", sh.Params, err)
				}
				entries = append(entries, makeEntry("add_u32", sh, snap))
			}
			recordResult("add_u32", cubin, 0, [3]int{128, 1, 1}, entries)
		})
	}

	// 10. nvidia/x/cmd/internal/kernelfuzz K1-K8 (8 fixed calibration kernels)
	kfKernels := []string{
		"k1_grid_reset", "k2_grid_reset_partial", "k3_ragged_tile", "k4_sm_map",
		"k5_outlier_quant", "k6_long_but_live", "k7_counter_bounded_retry", "k8_fp8_e4m3_reduce",
	}
	if wantFamily("kernelfuzz_k1_k8", kfKernels...) {
		t.Run("kernelfuzz_k1_k8", func(t *testing.T) {
			consts := loadGoStringConsts(t, filepath.Join("..", "..", "cmd", "internal", "kernelfuzz", "kernels.go"))
			const kfPreamble = `#include <cuda/atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#define KERNEL_FIXED 1
#define KERNEL_SPIN_UNTIL 0
#define SM_SPIN_HANG 0
#define SM_SPIN_UNTIL 0
#define CUDAHOSTEMU_SHARED(T, name, dims) __shared__ T name dims
namespace cooperative_groups {
struct grid_group { __device__ void sync() { __syncthreads(); } };
__device__ __forceinline__ grid_group this_grid() { return grid_group{}; }
}
template <typename T> __device__ __forceinline__ void eg_det_store(T* p, T v) { *p = v; }
`
			wrapExternC := func(src string) string {
				return kfPreamble + strings.Replace(src, "__global__", `extern "C" __global__`, 1)
			}

			if wantKernel("k1_grid_reset", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k1_grid_reset", wrapExternC(consts["K1GridResetSrc"]), "-std=c++17")
				dumpCubin(t, "k1_grid_reset", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k1_grid_reset")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"per_block": 64}}
				xB := allocZero[float32](t, dev, 64)
				yB, _ := cuda.Alloc[float32](dev, 64)
				accB := allocZero[float32](t, dev, 1)
				setRanges(xB, yB, accB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(xB, yB, accB, int32(64), float32(1e-5))
				})
				_ = xB.Close()
				_ = yB.Close()
				_ = accB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("k1_grid_reset: %v", err)
				}
				recordResult("k1_grid_reset", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("k1_grid_reset", sh, snap)})
			}

			if wantKernel("k2_grid_reset_partial", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k2_grid_reset_partial", wrapExternC(consts["K2GridResetPartialSrc"]), "-std=c++17")
				dumpCubin(t, "k2_grid_reset_partial", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k2_grid_reset_partial")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"per_block": 64}}
				xB := allocZero[float32](t, dev, 64)
				yB, _ := cuda.Alloc[float32](dev, 64)
				accB := allocZero[float32](t, dev, 1)
				readsB := allocZero[uint32](t, dev, 1)
				setRanges(xB, yB, accB, readsB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(xB, yB, accB, readsB, int32(64), int32(1), float32(1e-5))
				})
				_ = xB.Close()
				_ = yB.Close()
				_ = accB.Close()
				_ = readsB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("k2_grid_reset_partial: %v", err)
				}
				recordResult("k2_grid_reset_partial", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("k2_grid_reset_partial", sh, snap)})
			}

			if wantKernel("k3_ragged_tile", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k3_ragged_tile", wrapExternC(consts["K3RaggedTileSrc"]), "-std=c++17")
				dumpCubin(t, "k3_ragged_tile", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k3_ragged_tile")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "k3_ragged_tile",
					Tested: []map[string]int{{"n": 64}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 129, Align: 1, Tile: 32, AllowOdd: true}},
				}, 8)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					xB := allocZero[float32](t, dev, n)
					yB, _ := cuda.Alloc[float32](dev, n)
					setRanges(xB, yB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((n+31)/32), 1, 1).Block(32, 1, 1).On(stream).Launch(xB, yB, int32(n), float32(2.0))
					})
					_ = xB.Close()
					_ = yB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("k3_ragged_tile %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("k3_ragged_tile", sh, snap))
				}
				_ = mod.Close()
				recordResult("k3_ragged_tile", cubin, 0, [3]int{32, 1, 1}, entries)
			}

			if wantKernel("k4_sm_map", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k4_sm_map", wrapExternC(consts["K4SMMapSrc"]), "-std=c++17")
				dumpCubin(t, "k4_sm_map", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k4_sm_map")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "k4_sm_map",
					Tested: []map[string]int{{"partitions": 64}},
					Params: []sancheck.ParamBound{{Name: "partitions", Min: 1, Max: 129, Align: 1, Tile: 32, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					p := sh.Params["partitions"]
					xB := allocZero[float32](t, dev, p)
					yB, _ := cuda.Alloc[float32](dev, p)
					aB := allocZero[uint32](t, dev, 1)
					setRanges(xB, yB, aB)
					snap, err := runLaunch(func() error {
						return fn.Grid(8, 1, 1).Block(32, 1, 1).On(stream).Launch(xB, yB, aB, int32(p))
					})
					_ = xB.Close()
					_ = yB.Close()
					_ = aB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("k4_sm_map %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("k4_sm_map", sh, snap))
				}
				_ = mod.Close()
				recordResult("k4_sm_map", cubin, 0, [3]int{32, 1, 1}, entries)
			}

			if wantKernel("k5_outlier_quant", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k5_outlier_quant", wrapExternC(consts["K5OutlierQuantSrc"]), "-std=c++17")
				dumpCubin(t, "k5_outlier_quant", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k5_outlier_quant")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "k5_outlier_quant",
					Tested: []map[string]int{{"rows": 2, "cols": 32}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "cols", Min: 1, Max: 65, Align: 1, Tile: 32, AllowOdd: true},
					},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, cols := sh.Params["rows"], sh.Params["cols"]
					xB := allocZero[float32](t, dev, rows*cols)
					yB, _ := cuda.Alloc[float32](dev, rows*cols)
					setRanges(xB, yB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(32, 1, 1).On(stream).Launch(xB, yB, int32(rows), int32(cols))
					})
					_ = xB.Close()
					_ = yB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("k5_outlier_quant %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("k5_outlier_quant", sh, snap))
				}
				_ = mod.Close()
				recordResult("k5_outlier_quant", cubin, 0, [3]int{32, 1, 1}, entries)
			}

			if wantKernel("k6_long_but_live", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k6_long_but_live", wrapExternC(consts["K6LongButLiveSrc"]), "-std=c++17")
				dumpCubin(t, "k6_long_but_live", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k6_long_but_live")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"target_iters": 4}}
				flagB := allocZero[uint32](t, dev, 1)
				outB, _ := cuda.Alloc[uint32](dev, 1)
				setRanges(flagB, outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(1, 1, 1).On(stream).Launch(flagB, outB, uint32(4))
				})
				_ = flagB.Close()
				_ = outB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("k6_long_but_live: %v", err)
				}
				recordResult("k6_long_but_live", cubin, 0, [3]int{1, 1, 1}, []sancheck.Entry{makeEntry("k6_long_but_live", sh, snap)})
			}

			if wantKernel("k7_counter_bounded_retry", "kernelfuzz_k1_k8") {
				cubin := compileCUFlags(t, nvcc, arch, dir, "k7_counter_bounded_retry", wrapExternC(consts["K7CounterBoundedRetrySrc"]), "-std=c++17")
				dumpCubin(t, "k7_counter_bounded_retry", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k7_counter_bounded_retry")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"n": 32, "max_retries": 4}}
				xB := allocZero[float32](t, dev, 32)
				outB, _ := cuda.Alloc[float32](dev, 1)
				readyB := allocZero[uint32](t, dev, 1)
				setRanges(xB, outB, readyB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(xB, outB, readyB, int32(32), int32(4))
				})
				_ = xB.Close()
				_ = outB.Close()
				_ = readyB.Close()
				_ = mod.Close()
				if err != nil {
					t.Fatalf("k7_counter_bounded_retry: %v", err)
				}
				recordResult("k7_counter_bounded_retry", cubin, 0, [3]int{1, 1, 1}, []sancheck.Entry{makeEntry("k7_counter_bounded_retry", sh, snap)})
			}

			if wantKernel("k8_fp8_e4m3_reduce", "kernelfuzz_k1_k8") {
				k8Src := consts["K8FP8E4M3ReduceSrc"]
				k8Src = strings.ReplaceAll(k8Src, "std::numeric_limits<float>::quiet_NaN()", `nanf("")`)
				k8Src = strings.ReplaceAll(k8Src, "std::ldexp(", "ldexpf(")
				cubin := compileCUFlags(t, nvcc, arch, dir, "k8_fp8_e4m3_reduce", wrapExternC(k8Src), "-std=c++17")
				dumpCubin(t, "k8_fp8_e4m3_reduce", cubin)
				mod, _ := cuda.LoadModule(dev, cubin)
				fn, _ := mod.Function("k8_fp8_e4m3_reduce")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "k8_fp8_e4m3_reduce",
					Tested: []map[string]int{{"n": 32}},
					Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 65, Align: 1, Tile: 32, AllowOdd: true}},
				}, 6)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					n := sh.Params["n"]
					xB := allocZero[uint8](t, dev, n)
					outB, _ := cuda.Alloc[float32](dev, 1)
					setRanges(xB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(xB, outB, int32(n))
					})
					_ = xB.Close()
					_ = outB.Close()
					if err != nil {
						_ = mod.Close()
						t.Fatalf("k8_fp8_e4m3_reduce %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("k8_fp8_e4m3_reduce", sh, snap))
				}
				_ = mod.Close()
				recordResult("k8_fp8_e4m3_reduce", cubin, 0, [3]int{1, 1, 1}, entries)
			}
		})
	}

	// 11. examples/llama-infer/forward.cu (22 kernels)
	llamaKernels := []string{
		"WeightConvertProbe", "WeightConvertProbeF16", "WeightConvertProbeBF16",
		"EmbeddingLookup", "EmbeddingLookupF16", "EmbeddingLookupBF16",
		"RMSNorm", "RMSNormF16", "RMSNormBF16",
		"LinearGEMV", "LinearGEMVF16", "LinearGEMVBF16",
		"ApplyRoPE", "StoreKVCache", "SwiGLU", "AddResidual",
		"BatchSwiGLU", "BatchAddResidual", "BatchArgmax",
		"BatchAddBias", "BatchAddBiasF16", "BatchAddBiasBF16",
	}
	if wantFamily("llama_infer_forward", llamaKernels...) {
		t.Run("llama_infer_forward", func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "examples", "llama-infer", "forward.cu"))
			if err != nil {
				t.Fatalf("read examples/llama-infer/forward.cu: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "llama_infer_forward", string(src))
			dumpCubin(t, "llama_infer_forward", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule(llama_infer_forward): %v", err)
			}
			defer func() { _ = mod.Close() }()

			for _, tc := range []struct {
				name   string
				isHalf bool
			}{
				{"WeightConvertProbe", false},
				{"WeightConvertProbeF16", true},
				{"WeightConvertProbeBF16", true},
			} {
				if !wantKernel(tc.name, "llama_infer_forward") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"n": 257}}
				outB, _ := cuda.Alloc[float32](dev, 257)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.isHalf {
					wB := allocZero[uint16](t, dev, 257)
					setRanges(wB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(wB, outB, int32(257))
					})
					_ = wB.Close()
				} else {
					wB := allocZero[float32](t, dev, 257)
					setRanges(wB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(wB, outB, int32(257))
					})
					_ = wB.Close()
				}
				_ = outB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name   string
				isHalf bool
			}{
				{"EmbeddingLookup", false},
				{"EmbeddingLookupF16", true},
				{"EmbeddingLookupBF16", true},
			} {
				if !wantKernel(tc.name, "llama_infer_forward") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"hidden_dim": 130}}
				tokB := allocZero[int32](t, dev, 1)
				outB, _ := cuda.Alloc[float32](dev, 130)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.isHalf {
					tblB := allocZero[uint16](t, dev, 4*130)
					setRanges(tblB, tokB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(tblB, tokB, outB, int32(130))
					})
					_ = tblB.Close()
				} else {
					tblB := allocZero[float32](t, dev, 4*130)
					setRanges(tblB, tokB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(tblB, tokB, outB, int32(130))
					})
					_ = tblB.Close()
				}
				_ = tokB.Close()
				_ = outB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name   string
				isHalf bool
			}{
				{"RMSNorm", false},
				{"RMSNormF16", true},
				{"RMSNormBF16", true},
			} {
				if !wantKernel(tc.name, "llama_infer_forward") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"hidden_dim": 132}}
				xB := allocZero[float32](t, dev, 132)
				outB, _ := cuda.Alloc[float32](dev, 132)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.isHalf {
					wB := allocZero[uint16](t, dev, 132)
					setRanges(xB, wB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, outB, int32(132), float32(1e-5))
					})
					_ = wB.Close()
				} else {
					wB := allocZero[float32](t, dev, 132)
					setRanges(xB, wB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, outB, int32(132), float32(1e-5))
					})
					_ = wB.Close()
				}
				_ = xB.Close()
				_ = outB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name   string
				isHalf bool
			}{
				{"LinearGEMV", false},
				{"LinearGEMVF16", true},
				{"LinearGEMVBF16", true},
			} {
				if !wantKernel(tc.name, "llama_infer_forward") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"in_dim": 64, "out_dim": 17}}
				xB := allocZero[float32](t, dev, 64)
				outB, _ := cuda.Alloc[float32](dev, 17)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.isHalf {
					wB := allocZero[uint16](t, dev, 17*64)
					bB := allocZero[uint16](t, dev, 17)
					setRanges(xB, wB, bB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(17, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, bB, outB, int32(64), int32(17))
					})
					_ = wB.Close()
					_ = bB.Close()
				} else {
					wB := allocZero[float32](t, dev, 17*64)
					bB := allocZero[float32](t, dev, 17)
					setRanges(xB, wB, bB, outB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(17, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, wB, bB, outB, int32(64), int32(17))
					})
					_ = wB.Close()
					_ = bB.Close()
				}
				_ = xB.Close()
				_ = outB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			if wantKernel("ApplyRoPE", "llama_infer_forward") {
				fn, _ := mod.Function("ApplyRoPE")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"q_heads": 4, "kv_heads": 2, "head_dim": 64}}
				qB := allocZero[float32](t, dev, 4*64)
				kB := allocZero[float32](t, dev, 2*64)
				fB := allocZero[float32](t, dev, 32)
				setRanges(qB, kB, fB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(qB, kB, int32(3), int32(4), int32(2), int32(64), fB)
				})
				_ = qB.Close()
				_ = kB.Close()
				_ = fB.Close()
				if err != nil {
					t.Fatalf("ApplyRoPE: %v", err)
				}
				recordResult("ApplyRoPE", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("ApplyRoPE", sh, snap)})
			}

			if wantKernel("StoreKVCache", "llama_infer_forward") {
				fn, _ := mod.Function("StoreKVCache")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"kv_heads": 2, "head_dim": 64}}
				kB := allocZero[float32](t, dev, 2*64)
				vB := allocZero[float32](t, dev, 2*64)
				kcB, _ := cuda.Alloc[float32](dev, 8*2*64)
				vcB, _ := cuda.Alloc[float32](dev, 8*2*64)
				setRanges(kB, vB, kcB, vcB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(kB, vB, kcB, vcB, int32(3), int32(2), int32(64))
				})
				_ = kB.Close()
				_ = vB.Close()
				_ = kcB.Close()
				_ = vcB.Close()
				if err != nil {
					t.Fatalf("StoreKVCache: %v", err)
				}
				recordResult("StoreKVCache", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("StoreKVCache", sh, snap)})
			}

			if wantKernel("SwiGLU", "llama_infer_forward") {
				fn, _ := mod.Function("SwiGLU")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"dim": 257}}
				gB := allocZero[float32](t, dev, 257)
				uB := allocZero[float32](t, dev, 257)
				oB, _ := cuda.Alloc[float32](dev, 257)
				setRanges(gB, uB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(gB, uB, oB, int32(257))
				})
				_ = gB.Close()
				_ = uB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("SwiGLU: %v", err)
				}
				recordResult("SwiGLU", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("SwiGLU", sh, snap)})
			}

			if wantKernel("AddResidual", "llama_infer_forward") {
				fn, _ := mod.Function("AddResidual")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"dim": 257}}
				xB := allocZero[float32](t, dev, 257)
				rB := allocZero[float32](t, dev, 257)
				setRanges(xB, rB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(xB, rB, int32(257))
				})
				_ = xB.Close()
				_ = rB.Close()
				if err != nil {
					t.Fatalf("AddResidual: %v", err)
				}
				recordResult("AddResidual", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("AddResidual", sh, snap)})
			}

			if wantKernel("BatchSwiGLU", "llama_infer_forward") {
				fn, _ := mod.Function("BatchSwiGLU")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"dim": 130, "batch": 2}}
				gB := allocZero[float32](t, dev, 2*130)
				uB := allocZero[float32](t, dev, 2*130)
				oB, _ := cuda.Alloc[float32](dev, 2*130)
				setRanges(gB, uB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 2, 1).Block(256, 1, 1).On(stream).Launch(gB, uB, oB, int32(130), int32(2))
				})
				_ = gB.Close()
				_ = uB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("BatchSwiGLU: %v", err)
				}
				recordResult("BatchSwiGLU", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("BatchSwiGLU", sh, snap)})
			}

			if wantKernel("BatchAddResidual", "llama_infer_forward") {
				fn, _ := mod.Function("BatchAddResidual")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"dim": 130, "batch": 2}}
				xB := allocZero[float32](t, dev, 2*130)
				rB := allocZero[float32](t, dev, 2*130)
				setRanges(xB, rB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 2, 1).Block(256, 1, 1).On(stream).Launch(xB, rB, int32(130), int32(2))
				})
				_ = xB.Close()
				_ = rB.Close()
				if err != nil {
					t.Fatalf("BatchAddResidual: %v", err)
				}
				recordResult("BatchAddResidual", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("BatchAddResidual", sh, snap)})
			}

			if wantKernel("BatchArgmax", "llama_infer_forward") {
				fn, _ := mod.Function("BatchArgmax")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"vocab": 257, "batch": 2}}
				lB := allocZero[float32](t, dev, 2*257)
				tB, _ := cuda.Alloc[int32](dev, 2)
				setRanges(lB, tB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(lB, tB, int32(257), int32(2))
				})
				_ = lB.Close()
				_ = tB.Close()
				if err != nil {
					t.Fatalf("BatchArgmax: %v", err)
				}
				recordResult("BatchArgmax", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("BatchArgmax", sh, snap)})
			}

			for _, tc := range []struct {
				name   string
				isHalf bool
			}{
				{"BatchAddBias", false},
				{"BatchAddBiasF16", true},
				{"BatchAddBiasBF16", true},
			} {
				if !wantKernel(tc.name, "llama_infer_forward") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"dim": 130, "rows": 2}}
				outB := allocZero[float32](t, dev, 2*130)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.isHalf {
					bB := allocZero[uint16](t, dev, 130)
					setRanges(outB, bB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 2, 1).Block(256, 1, 1).On(stream).Launch(outB, bB, int32(130), int32(2))
					})
					_ = bB.Close()
				} else {
					bB := allocZero[float32](t, dev, 130)
					setRanges(outB, bB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(1, 2, 1).Block(256, 1, 1).On(stream).Launch(outB, bB, int32(130), int32(2))
					})
					_ = bB.Close()
				}
				_ = outB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}
		})
	}

	rec.KernelsChecked = len(checked)
	outPath := receiptOutPath(t, "lib_extended_sanpatch_gate.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote lib/extended sanpatch gate receipt (%d/%d kernels checked, %d excluded): %s",
		rec.KernelsChecked, rec.KernelsTotal, rec.KernelsExcluded, outPath)
}
