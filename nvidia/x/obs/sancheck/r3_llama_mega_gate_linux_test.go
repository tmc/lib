//go:build linux && sanitizer

package sancheck_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "nvidia", "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return filepath.Clean(filepath.Join(wd, "..", "..", "..", ".."))
}

func bytesToInt32s(b []byte) []int32 {
	n := len(b) / 4
	out := make([]int32, n)
	for i := 0; i < n; i++ {
		out[i] = int32(binary.LittleEndian.Uint32(b[i*4 : (i+1)*4]))
	}
	return out
}

// TestLibNvidiaR3LlamaAndMegaSanpatch wires Round 3 Priority 1a (llama-infer
// fused/BF16, examples/mk serve_step & serve_step_f32, examples/nvidia/cuptibench,
// examples/hotreloaddemo) and Priority 1b (nvidia/x/tile/mega unit + cooperative
// taskgraph kernels) under in-process sanpatch or external compute-sanitizer.
func TestLibNvidiaR3LlamaAndMegaSanpatch(t *testing.T) {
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
		KernelsTotal:  38,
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
			ErrorCount:    len(findings),
			Findings:      findings,
		}
	}

	root := repoRoot(t)

	// -------------------------------------------------------------------------
	// Priority 1a-1: examples/nvidia/llama-infer (13 remaining kernels across
	// forward.cu + forward_bf16.cu + fused_decode.cu)
	// -------------------------------------------------------------------------
	llamaKernels := []string{
		"FusedRMSNormQKV", "FusedSwiGLUDown",
		"FusedRMSNormQKVBF16", "FusedSwiGLUDownBF16", "LinearGEMVBF16Wide",
		"FusedRMSNormQKVRoPEStore", "FusedRMSNormQKVRoPEStoreBF16",
		"FusedOutProjResidual", "FusedOutProjResidualBF16",
		"FusedRMSNormGateUpSwiGLU", "FusedRMSNormGateUpSwiGLUBF16",
		"FusedDownProjResidual", "FusedDownProjResidualBF16",
	}
	if wantFamily("r3_llama_infer", llamaKernels...) {
		t.Run("r3_llama_infer", func(t *testing.T) {
			fwdBytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "forward.cu"))
			if err != nil {
				t.Fatalf("read forward.cu: %v", err)
			}
			bf16Bytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "forward_bf16.cu"))
			if err != nil {
				t.Fatalf("read forward_bf16.cu: %v", err)
			}
			fusedBytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "fused_decode.cu"))
			if err != nil {
				t.Fatalf("read fused_decode.cu: %v", err)
			}
			combined := string(fwdBytes) + "\n" + string(bf16Bytes) + "\n" + string(fusedBytes)
			cubin := compileCU(t, nvcc, arch, dir, "r3_llama_infer_fused", combined)
			dumpCubin(t, "r3_llama_infer_fused", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule r3_llama_infer_fused: %v", err)
			}
			defer func() { _ = mod.Close() }()

			// FusedRMSNormQKV & FusedRMSNormQKVBF16
			for _, tc := range []struct {
				name string
				bf16 bool
			}{
				{"FusedRMSNormQKV", false},
				{"FusedRMSNormQKVBF16", true},
			} {
				if !wantKernel(tc.name, "r3_llama_infer") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"in_dim": 64, "q_dim": 32, "kv_dim": 16}},
					Params: []sancheck.ParamBound{
						{Name: "in_dim", Min: 16, Max: 130, Tile: 64, AllowOdd: true},
						{Name: "q_dim", Min: 16, Max: 32},
						{Name: "kv_dim", Min: 8, Max: 16},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet %s: %v", tc.name, err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					inDim, qDim, kvDim := sh.Params["in_dim"], sh.Params["q_dim"], sh.Params["kv_dim"]
					xB := allocZero[float32](t, dev, inDim)
					wB := allocZero[float32](t, dev, inDim)
					bqB := allocZero[float32](t, dev, qDim)
					bkB := allocZero[float32](t, dev, kvDim)
					bvB := allocZero[float32](t, dev, kvDim)
					oqB := allocZero[float32](t, dev, qDim)
					okB := allocZero[float32](t, dev, kvDim)
					ovB := allocZero[float32](t, dev, kvDim)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						wq := allocZero[uint16](t, dev, qDim*inDim)
						wk := allocZero[uint16](t, dev, kvDim*inDim)
						wv := allocZero[uint16](t, dev, kvDim*inDim)
						setRanges(xB, wB, wq, wk, wv, bqB, bkB, bvB, oqB, okB, ovB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(qDim+2*kvDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, wB, wq, wk, wv, bqB, bkB, bvB, oqB, okB, ovB,
								int32(inDim), int32(qDim), int32(kvDim), float32(1e-5))
						})
						_ = wq.Close()
						_ = wk.Close()
						_ = wv.Close()
					} else {
						wq := allocZero[float32](t, dev, qDim*inDim)
						wk := allocZero[float32](t, dev, kvDim*inDim)
						wv := allocZero[float32](t, dev, kvDim*inDim)
						setRanges(xB, wB, wq, wk, wv, bqB, bkB, bvB, oqB, okB, ovB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(qDim+2*kvDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, wB, wq, wk, wv, bqB, bkB, bvB, oqB, okB, ovB,
								int32(inDim), int32(qDim), int32(kvDim), float32(1e-5))
						})
						_ = wq.Close()
						_ = wk.Close()
						_ = wv.Close()
					}
					_ = xB.Close()
					_ = wB.Close()
					_ = bqB.Close()
					_ = bkB.Close()
					_ = bvB.Close()
					_ = oqB.Close()
					_ = okB.Close()
					_ = ovB.Close()
					if launchErr != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}

			// FusedSwiGLUDown & FusedSwiGLUDownBF16
			for _, tc := range []struct {
				name string
				bf16 bool
			}{
				{"FusedSwiGLUDown", false},
				{"FusedSwiGLUDownBF16", true},
			} {
				if !wantKernel(tc.name, "r3_llama_infer") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"hidden": 32, "inter": 64}},
					Params: []sancheck.ParamBound{
						{Name: "hidden", Min: 1, Max: 33, AllowOdd: true},
						{Name: "inter", Min: 16, Max: 130, Tile: 64, AllowOdd: true},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet %s: %v", tc.name, err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					hidden, inter := sh.Params["hidden"], sh.Params["inter"]
					gB := allocZero[float32](t, dev, inter)
					uB := allocZero[float32](t, dev, inter)
					oB := allocZero[float32](t, dev, hidden)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						wB := allocZero[uint16](t, dev, hidden*inter)
						setRanges(gB, uB, wB, oB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(hidden), 1, 1).Block(128, 1, 1).On(stream).Launch(
								gB, uB, wB, oB, int32(hidden), int32(inter))
						})
						_ = wB.Close()
					} else {
						wB := allocZero[float32](t, dev, hidden*inter)
						setRanges(gB, uB, wB, oB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(hidden), 1, 1).Block(128, 1, 1).On(stream).Launch(
								gB, uB, wB, oB, int32(hidden), int32(inter))
						})
						_ = wB.Close()
					}
					_ = gB.Close()
					_ = uB.Close()
					_ = oB.Close()
					if launchErr != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}

			// LinearGEMVBF16Wide
			if wantKernel("LinearGEMVBF16Wide", "r3_llama_infer") {
				fn, err := mod.Function("LinearGEMVBF16Wide")
				if err != nil {
					t.Fatalf("Function(LinearGEMVBF16Wide): %v", err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "LinearGEMVBF16Wide",
					Tested: []map[string]int{{"in_dim": 64, "out_dim": 32}},
					Params: []sancheck.ParamBound{
						{Name: "in_dim", Min: 8, Max: 131, Tile: 64, AllowOdd: true},
						{Name: "out_dim", Min: 1, Max: 33, AllowOdd: true},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet LinearGEMVBF16Wide: %v", err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					inDim, outDim := sh.Params["in_dim"], sh.Params["out_dim"]
					xB := allocZero[float32](t, dev, inDim)
					wB := allocZero[uint16](t, dev, outDim*inDim)
					bB := allocZero[float32](t, dev, outDim)
					oB := allocZero[float32](t, dev, outDim)
					setRanges(xB, wB, bB, oB)
					snap, launchErr := runLaunch(func() error {
						return fn.Grid(uint32((outDim+1)/2), 1, 1).Block(128, 1, 1).On(stream).Launch(
							xB, wB, bB, oB, int32(inDim), int32(outDim))
					})
					_ = xB.Close()
					_ = wB.Close()
					_ = bB.Close()
					_ = oB.Close()
					if launchErr != nil {
						t.Fatalf("LinearGEMVBF16Wide %v: %v", sh.Params, launchErr)
					}
					entries = append(entries, makeEntry("LinearGEMVBF16Wide", sh, snap))
				}
				recordResult("LinearGEMVBF16Wide", cubin, 0, [3]int{128, 1, 1}, entries)
			}

			// FusedRMSNormQKVRoPEStore & FusedRMSNormQKVRoPEStoreBF16
			for _, tc := range []struct {
				name string
				bf16 bool
			}{
				{"FusedRMSNormQKVRoPEStore", false},
				{"FusedRMSNormQKVRoPEStoreBF16", true},
			} {
				if !wantKernel(tc.name, "r3_llama_infer") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"in_dim": 64, "q_heads": 4, "kv_heads": 2, "head_dim": 16, "pos": 2}},
					Params: []sancheck.ParamBound{
						{Name: "in_dim", Min: 16, Max: 67, AllowOdd: true},
						{Name: "q_heads", Min: 2, Max: 4},
						{Name: "kv_heads", Min: 1, Max: 2},
						{Name: "head_dim", Min: 8, Max: 16, Align: 2},
						{Name: "pos", Min: 0, Max: 3},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet %s: %v", tc.name, err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					inDim := sh.Params["in_dim"]
					qHeads, kvHeads, headDim, pos := sh.Params["q_heads"], sh.Params["kv_heads"], sh.Params["head_dim"], sh.Params["pos"]
					qDim := qHeads * headDim
					kvDim := kvHeads * headDim
					grid := uint32((qHeads + kvHeads) * (headDim / 2))
					xB := allocZero[float32](t, dev, inDim)
					rmsW := allocZero[float32](t, dev, inDim)
					bq := allocZero[float32](t, dev, qDim)
					bk := allocZero[float32](t, dev, kvDim)
					bv := allocZero[float32](t, dev, kvDim)
					qOut := allocZero[float32](t, dev, qDim)
					kCache := allocZero[float32](t, dev, (pos+1)*kvDim)
					vCache := allocZero[float32](t, dev, (pos+1)*kvDim)
					invFreq := allocZero[float32](t, dev, headDim/2)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						wq := allocZero[uint16](t, dev, qDim*inDim)
						wk := allocZero[uint16](t, dev, kvDim*inDim)
						wv := allocZero[uint16](t, dev, kvDim*inDim)
						setRanges(xB, rmsW, wq, wk, wv, bq, bk, bv, qOut, kCache, vCache, invFreq)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, rmsW, wq, wk, wv, bq, bk, bv, qOut, kCache, vCache,
								int32(inDim), int32(qHeads), int32(kvHeads), int32(headDim), int32(pos), float32(1e-5), invFreq)
						})
						_ = wq.Close()
						_ = wk.Close()
						_ = wv.Close()
					} else {
						wq := allocZero[float32](t, dev, qDim*inDim)
						wk := allocZero[float32](t, dev, kvDim*inDim)
						wv := allocZero[float32](t, dev, kvDim*inDim)
						setRanges(xB, rmsW, wq, wk, wv, bq, bk, bv, qOut, kCache, vCache, invFreq)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, rmsW, wq, wk, wv, bq, bk, bv, qOut, kCache, vCache,
								int32(inDim), int32(qHeads), int32(kvHeads), int32(headDim), int32(pos), float32(1e-5), invFreq)
						})
						_ = wq.Close()
						_ = wk.Close()
						_ = wv.Close()
					}
					_ = xB.Close()
					_ = rmsW.Close()
					_ = bq.Close()
					_ = bk.Close()
					_ = bv.Close()
					_ = qOut.Close()
					_ = kCache.Close()
					_ = vCache.Close()
					_ = invFreq.Close()
					if launchErr != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}

			// FusedOutProjResidual, FusedOutProjResidualBF16, FusedDownProjResidual, FusedDownProjResidualBF16
			for _, tc := range []struct {
				name string
				bf16 bool
			}{
				{"FusedOutProjResidual", false},
				{"FusedOutProjResidualBF16", true},
				{"FusedDownProjResidual", false},
				{"FusedDownProjResidualBF16", true},
			} {
				if !wantKernel(tc.name, "r3_llama_infer") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"in_dim": 64, "out_dim": 32}},
					Params: []sancheck.ParamBound{
						{Name: "in_dim", Min: 16, Max: 67, AllowOdd: true},
						{Name: "out_dim", Min: 1, Max: 33, AllowOdd: true},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet %s: %v", tc.name, err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					inDim, outDim := sh.Params["in_dim"], sh.Params["out_dim"]
					inB := allocZero[float32](t, dev, inDim)
					resB := allocZero[float32](t, dev, outDim)
					outB := allocZero[float32](t, dev, outDim)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						wB := allocZero[uint16](t, dev, outDim*inDim)
						setRanges(inB, resB, wB, outB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(outDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
								inB, resB, wB, outB, int32(inDim), int32(outDim))
						})
						_ = wB.Close()
					} else {
						wB := allocZero[float32](t, dev, outDim*inDim)
						setRanges(inB, resB, wB, outB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(outDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
								inB, resB, wB, outB, int32(inDim), int32(outDim))
						})
						_ = wB.Close()
					}
					_ = inB.Close()
					_ = resB.Close()
					_ = outB.Close()
					if launchErr != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}

			// FusedRMSNormGateUpSwiGLU & FusedRMSNormGateUpSwiGLUBF16
			for _, tc := range []struct {
				name string
				bf16 bool
			}{
				{"FusedRMSNormGateUpSwiGLU", false},
				{"FusedRMSNormGateUpSwiGLUBF16", true},
			} {
				if !wantKernel(tc.name, "r3_llama_infer") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"hidden": 64, "inter": 32}},
					Params: []sancheck.ParamBound{
						{Name: "hidden", Min: 16, Max: 67, AllowOdd: true},
						{Name: "inter", Min: 1, Max: 33, AllowOdd: true},
					},
				}, 0)
				if err != nil {
					t.Fatalf("LegalShapeSet %s: %v", tc.name, err)
				}
				var entries []sancheck.Entry
				for _, sh := range shapes[:min(4, len(shapes))] {
					hidden, inter := sh.Params["hidden"], sh.Params["inter"]
					xB := allocZero[float32](t, dev, hidden)
					rmsW := allocZero[float32](t, dev, hidden)
					outB := allocZero[float32](t, dev, inter)
					var snap sanpatch.Tracker
					var launchErr error
					if tc.bf16 {
						wg := allocZero[uint16](t, dev, inter*hidden)
						wu := allocZero[uint16](t, dev, inter*hidden)
						setRanges(xB, rmsW, wg, wu, outB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(inter), 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, rmsW, wg, wu, outB, int32(hidden), int32(inter), float32(1e-5))
						})
						_ = wg.Close()
						_ = wu.Close()
					} else {
						wg := allocZero[float32](t, dev, inter*hidden)
						wu := allocZero[float32](t, dev, inter*hidden)
						setRanges(xB, rmsW, wg, wu, outB)
						snap, launchErr = runLaunch(func() error {
							return fn.Grid(uint32(inter), 1, 1).Block(128, 1, 1).On(stream).Launch(
								xB, rmsW, wg, wu, outB, int32(hidden), int32(inter), float32(1e-5))
						})
						_ = wg.Close()
						_ = wu.Close()
					}
					_ = xB.Close()
					_ = rmsW.Close()
					_ = outB.Close()
					if launchErr != nil {
						t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 1a-2: examples/mk/serve_step.cu + serve_step_f32.cu (15 kernels)
	// -------------------------------------------------------------------------
	mkServeKernels := []string{
		"ServeEmbed", "ServeRMSNorm", "ServeRoPEStore", "ServeAttention",
		"ServeSwiGLU", "ServeL2Prefetch", "ServeArgmax",
		"ServeRMSNormF32", "ServeRoPEStoreF32", "ServeAttentionF32",
		"ServeSwiGLUF32", "ServeMatmulW16", "ServeGemmW16",
		"ServeQuantRowsFP8", "ServeGemvFP8",
	}
	if wantFamily("r3_mk_serve", mkServeKernels...) {
		t.Run("r3_mk_serve", func(t *testing.T) {
			s1, err := os.ReadFile(filepath.Join(root, "examples", "mk", "serve_step.cu"))
			if err != nil {
				t.Fatalf("read serve_step.cu: %v", err)
			}
			s2, err := os.ReadFile(filepath.Join(root, "examples", "mk", "serve_step_f32.cu"))
			if err != nil {
				t.Fatalf("read serve_step_f32.cu: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "r3_mk_serve", string(s1)+"\n"+string(s2))
			dumpCubin(t, "r3_mk_serve", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule r3_mk_serve: %v", err)
			}
			defer func() { _ = mod.Close() }()

			if wantKernel("ServeEmbed", "r3_mk_serve") {
				fn, _ := mod.Function("ServeEmbed")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": 3, "hidden": 131}}
				tbl := allocZero[uint16](t, dev, 16*131)
				toks := allocZero[int32](t, dev, 3)
				xB := allocZero[float32](t, dev, 3*131)
				setRanges(tbl, toks, xB)
				snap, err := runLaunch(func() error {
					return fn.Grid(3, 1, 1).Block(128, 1, 1).On(stream).Launch(tbl, toks, xB, int32(131))
				})
				_ = tbl.Close()
				_ = toks.Close()
				_ = xB.Close()
				if err != nil {
					t.Fatalf("ServeEmbed: %v", err)
				}
				recordResult("ServeEmbed", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("ServeEmbed", sh, snap)})
			}

			for _, tc := range []struct {
				name string
				f32  bool
			}{
				{"ServeRMSNorm", false},
				{"ServeRMSNormF32", true},
			} {
				if !wantKernel(tc.name, "r3_mk_serve") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": 3, "hidden": 131}}
				xB := allocZero[float32](t, dev, 3*131)
				rowsB := allocZero[int32](t, dev, 3)
				wB := allocZero[uint16](t, dev, 131)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.f32 {
					oB := allocZero[float32](t, dev, 3*131)
					setRanges(xB, rowsB, wB, oB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(3, 1, 1).Block(128, 1, 1).On(stream).Launch(xB, rowsB, wB, oB, int32(131), float32(1e-5))
					})
					_ = oB.Close()
				} else {
					oB := allocZero[uint16](t, dev, 3*131)
					setRanges(xB, rowsB, wB, oB)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(3, 1, 1).Block(128, 1, 1).On(stream).Launch(xB, rowsB, wB, oB, int32(131), float32(1e-5))
					})
					_ = oB.Close()
				}
				_ = xB.Close()
				_ = rowsB.Close()
				_ = wB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name string
				f32  bool
			}{
				{"ServeRoPEStore", false},
				{"ServeRoPEStoreF32", true},
			} {
				if !wantKernel(tc.name, "r3_mk_serve") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				rows, qH, kvH, hd, maxSeq := 2, 4, 2, 32, 8
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"rows": rows, "q_heads": qH, "kv_heads": kvH, "head_dim": hd}}
				qkv := allocZero[float32](t, dev, rows*(qH+2*kvH)*hd)
				inv := allocZero[float32](t, dev, hd/2)
				slots := allocZero[int32](t, dev, rows)
				pos := allocZero[int32](t, dev, rows)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.f32 {
					kc := allocZero[float32](t, dev, maxSeq*kvH*hd)
					vc := allocZero[float32](t, dev, maxSeq*kvH*hd)
					setRanges(qkv, inv, slots, pos, kc, vc)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(128, 1, 1).On(stream).Launch(
							qkv, inv, slots, pos, kc, vc, int32(qH), int32(kvH), int32(hd), int32(maxSeq), int32(0), int32(1))
					})
					_ = kc.Close()
					_ = vc.Close()
				} else {
					kc := allocZero[uint16](t, dev, maxSeq*kvH*hd)
					vc := allocZero[uint16](t, dev, maxSeq*kvH*hd)
					setRanges(qkv, inv, slots, pos, kc, vc)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(128, 1, 1).On(stream).Launch(
							qkv, inv, slots, pos, kc, vc, int32(qH), int32(kvH), int32(hd), int32(maxSeq), int32(0), int32(1))
					})
					_ = kc.Close()
					_ = vc.Close()
				}
				_ = qkv.Close()
				_ = inv.Close()
				_ = slots.Close()
				_ = pos.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name string
				f32  bool
			}{
				{"ServeAttention", false},
				{"ServeAttentionF32", true},
			} {
				if !wantKernel(tc.name, "r3_mk_serve") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				rows, qH, kvH, hd, maxSeq, tile := 2, 4, 2, 32, 16, 8
				group := qH / kvH
				smem := uint32(group * (tile + hd*4) * 4)
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"rows": rows, "q_heads": qH, "kv_heads": kvH, "head_dim": hd, "tile": tile}}
				qkv := allocZero[float32](t, dev, rows*(qH+2*kvH)*hd)
				slots := allocZero[int32](t, dev, rows)
				pos := allocZero[int32](t, dev, rows)
				_ = pos.CopyFromHost([]int32{3, 7})
				var snap sanpatch.Tracker
				var launchErr error
				if tc.f32 {
					kc := allocZero[float32](t, dev, maxSeq*kvH*hd)
					vc := allocZero[float32](t, dev, maxSeq*kvH*hd)
					out := allocZero[float32](t, dev, rows*qH*hd)
					setRanges(qkv, kc, vc, slots, pos, out)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32(kvH), uint32(rows), 1).Block(128, 1, 1).SharedMem(smem).On(stream).Launch(
							qkv, kc, vc, slots, pos, out, int32(qH), int32(kvH), int32(hd), int32(maxSeq), int32(tile), int32(0), int32(1), float32(0.1767767))
					})
					_ = kc.Close()
					_ = vc.Close()
					_ = out.Close()
				} else {
					kc := allocZero[uint16](t, dev, maxSeq*kvH*hd)
					vc := allocZero[uint16](t, dev, maxSeq*kvH*hd)
					out := allocZero[uint16](t, dev, rows*qH*hd)
					setRanges(qkv, kc, vc, slots, pos, out)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32(kvH), uint32(rows), 1).Block(128, 1, 1).SharedMem(smem).On(stream).Launch(
							qkv, kc, vc, slots, pos, out, int32(qH), int32(kvH), int32(hd), int32(maxSeq), int32(tile), int32(0), int32(1), float32(0.1767767))
					})
					_ = kc.Close()
					_ = vc.Close()
					_ = out.Close()
				}
				_ = qkv.Close()
				_ = slots.Close()
				_ = pos.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, int64(smem), [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			for _, tc := range []struct {
				name string
				f32  bool
			}{
				{"ServeSwiGLU", false},
				{"ServeSwiGLUF32", true},
			} {
				if !wantKernel(tc.name, "r3_mk_serve") {
					continue
				}
				fn, _ := mod.Function(tc.name)
				rows, inter := 3, 131
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "inter": inter}}
				gu := allocZero[float32](t, dev, rows*2*inter)
				var snap sanpatch.Tracker
				var launchErr error
				if tc.f32 {
					out := allocZero[float32](t, dev, rows*inter)
					setRanges(gu, out)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32((inter+127)/128), uint32(rows), 1).Block(128, 1, 1).On(stream).Launch(gu, out, int32(inter))
					})
					_ = out.Close()
				} else {
					out := allocZero[uint16](t, dev, rows*inter)
					setRanges(gu, out)
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32((inter+127)/128), uint32(rows), 1).Block(128, 1, 1).On(stream).Launch(gu, out, int32(inter))
					})
					_ = out.Close()
				}
				_ = gu.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", tc.name, launchErr)
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(tc.name, sh, snap)})
			}

			if wantKernel("ServeL2Prefetch", "r3_mk_serve") {
				fn, _ := mod.Function("ServeL2Prefetch")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"vec4_count": 64}}
				wB := allocZero[uint32](t, dev, 64*4)
				sink := allocZero[uint32](t, dev, 1)
				setRanges(wB, sink)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(wB, int32(64), sink)
				})
				_ = wB.Close()
				_ = sink.Close()
				if err != nil {
					t.Fatalf("ServeL2Prefetch: %v", err)
				}
				recordResult("ServeL2Prefetch", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("ServeL2Prefetch", sh, snap)})
			}

			if wantKernel("ServeArgmax", "r3_mk_serve") {
				fn, _ := mod.Function("ServeArgmax")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": 2, "vocab": 257}}
				lB := allocZero[float32](t, dev, 2*257)
				tB := allocZero[int32](t, dev, 2)
				setRanges(lB, tB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(256, 1, 1).On(stream).Launch(lB, tB, int32(257))
				})
				_ = lB.Close()
				_ = tB.Close()
				if err != nil {
					t.Fatalf("ServeArgmax: %v", err)
				}
				recordResult("ServeArgmax", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("ServeArgmax", sh, snap)})
			}

			for _, name := range []string{"ServeMatmulW16", "ServeGemmW16"} {
				if !wantKernel(name, "r3_mk_serve") {
					continue
				}
				fn, _ := mod.Function(name)
				rows, n, k := 5, 33, 64
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "n": n, "k": k}}
				xB := allocZero[float32](t, dev, rows*k)
				wB := allocZero[uint16](t, dev, n*k)
				yB := allocZero[float32](t, dev, rows*n)
				setRanges(xB, wB, yB)
				var snap sanpatch.Tracker
				var launchErr error
				if name == "ServeMatmulW16" {
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32((n+3)/4), uint32((rows+7)/8), 1).Block(128, 1, 1).On(stream).Launch(
							xB, wB, yB, int32(rows), int32(n), int32(k), int32(0))
					})
					recordResult(name, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(name, sh, snap)})
				} else {
					snap, launchErr = runLaunch(func() error {
						return fn.Grid(uint32((n+63)/64), uint32((rows+63)/64), 1).Block(256, 1, 1).On(stream).Launch(
							xB, wB, yB, int32(rows), int32(n), int32(k), int32(0))
					})
					recordResult(name, cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry(name, sh, snap)})
				}
				_ = xB.Close()
				_ = wB.Close()
				_ = yB.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", name, launchErr)
				}
			}

			if wantKernel("ServeQuantRowsFP8", "r3_mk_serve") {
				fn, _ := mod.Function("ServeQuantRowsFP8")
				rows, k := 3, 64
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "k": k}}
				xB := allocZero[float32](t, dev, rows*k)
				qB := allocZero[byte](t, dev, rows*k)
				sB := allocZero[float32](t, dev, rows)
				setRanges(xB, qB, sB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32(rows), 1, 1).Block(128, 1, 1).On(stream).Launch(xB, qB, sB, int32(k))
				})
				_ = xB.Close()
				_ = qB.Close()
				_ = sB.Close()
				if err != nil {
					t.Fatalf("ServeQuantRowsFP8: %v", err)
				}
				recordResult("ServeQuantRowsFP8", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("ServeQuantRowsFP8", sh, snap)})
			}

			if wantKernel("ServeGemvFP8", "r3_mk_serve") {
				fn, _ := mod.Function("ServeGemvFP8")
				rows, n, k := 3, 17, 64
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "n": n, "k": k}}
				xq := allocZero[byte](t, dev, rows*k)
				xs := allocZero[float32](t, dev, rows)
				w := allocZero[byte](t, dev, n*k)
				ws := allocZero[float32](t, dev, n)
				y := allocZero[float32](t, dev, rows*n)
				setRanges(xq, xs, w, ws, y)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((n+3)/4), uint32((rows+7)/8), 1).Block(128, 1, 1).On(stream).Launch(
						xq, xs, w, ws, y, int32(rows), int32(n), int32(k), int32(0))
				})
				_ = xq.Close()
				_ = xs.Close()
				_ = w.Close()
				_ = ws.Close()
				_ = y.Close()
				if err != nil {
					t.Fatalf("ServeGemvFP8: %v", err)
				}
				recordResult("ServeGemvFP8", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("ServeGemvFP8", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 1a-3: examples/nvidia/cuptibench/kernels.cu (3) + hotreloaddemo (1)
	// -------------------------------------------------------------------------
	if wantFamily("r3_examples_misc", "rmsnorm", "project", "silu", "saxpy") {
		t.Run("r3_examples_misc", func(t *testing.T) {
			if wantFamily("r3_examples_misc", "rmsnorm", "project", "silu") {
				src, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "cuptibench", "kernels.cu"))
				if err != nil {
					t.Fatalf("read cuptibench/kernels.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_cuptibench", string(src))
				dumpCubin(t, "r3_cuptibench", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_cuptibench: %v", err)
				}
				defer func() { _ = mod.Close() }()

				if wantKernel("rmsnorm", "r3_examples_misc") {
					fn, _ := mod.Function("rmsnorm")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
					inB := allocZero[float32](t, dev, 131)
					outB := allocZero[float32](t, dev, 131)
					setRanges(inB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(128, 1, 1).On(stream).Launch(inB, outB, int32(131))
					})
					_ = inB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("cuptibench rmsnorm: %v", err)
					}
					recordResult("rmsnorm", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("rmsnorm", sh, snap)})
				}
				if wantKernel("project", "r3_examples_misc") {
					fn, _ := mod.Function("project")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": 5, "n": 131}}
					wB := allocZero[float32](t, dev, 5*131)
					nB := allocZero[float32](t, dev, 131)
					pB := allocZero[float32](t, dev, 5)
					setRanges(wB, nB, pB)
					snap, err := runLaunch(func() error {
						return fn.Grid(5, 1, 1).Block(128, 1, 1).On(stream).Launch(wB, nB, pB, int32(131))
					})
					_ = wB.Close()
					_ = nB.Close()
					_ = pB.Close()
					if err != nil {
						t.Fatalf("cuptibench project: %v", err)
					}
					recordResult("project", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("project", sh, snap)})
				}
				if wantKernel("silu", "r3_examples_misc") {
					fn, _ := mod.Function("silu")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"n": 256}}
					pB := allocZero[float32](t, dev, 256)
					oB := allocZero[float32](t, dev, 256)
					setRanges(pB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(pB, oB)
					})
					_ = pB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("cuptibench silu: %v", err)
					}
					recordResult("silu", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("silu", sh, snap)})
				}
			}

			if wantKernel("saxpy", "r3_examples_misc") {
				src, err := os.ReadFile(filepath.Join(root, "examples", "hotreloaddemo", "kernels", "saxpy.cu"))
				if err != nil {
					t.Fatalf("read saxpy.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_hotreload_saxpy", string(src))
				dumpCubin(t, "r3_hotreload_saxpy", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_hotreload_saxpy: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("saxpy")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
				xB := allocZero[float32](t, dev, 131)
				yB := allocZero[float32](t, dev, 131)
				oB := allocZero[float32](t, dev, 131)
				setRanges(xB, yB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(xB, yB, oB, float32(2.0), int32(131))
				})
				_ = xB.Close()
				_ = yB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("saxpy: %v", err)
				}
				recordResult("saxpy", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("saxpy", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 1b: nvidia/x/tile/mega (6 kernels including cooperative taskgraph)
	// -------------------------------------------------------------------------
	megaKernels := []string{
		"finite_worker", "ordinary_task", "dag_worker",
		"schedule_worker", "cudareg_fixed", "cudamega_background_traffic_tile",
	}
	if wantFamily("r3_tile_mega", megaKernels...) {
		t.Run("r3_tile_mega", func(t *testing.T) {
			if wantKernel("finite_worker", "r3_tile_mega") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_mega_finite", mega.FiniteWorkerSource())
				dumpCubin(t, "r3_mega_finite", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule finite_worker: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("finite_worker")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
				inB := allocZero[uint32](t, dev, 131)
				outB := allocZero[uint32](t, dev, 131)
				abortB := allocZero[uint32](t, dev, 1)
				setRanges(inB, outB, abortB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(inB, outB, abortB, uint32(131), uint64(1))
				})
				_ = inB.Close()
				_ = outB.Close()
				_ = abortB.Close()
				if err != nil {
					t.Fatalf("finite_worker: %v", err)
				}
				recordResult("finite_worker", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("finite_worker", sh, snap)})
			}

			if wantFamily("r3_tile_mega", "ordinary_task", "dag_worker", "schedule_worker") {
				g, err := taskgraph.New([]taskgraph.Task{
					{ID: "add3", Rank: 0, Bytes: 16, Scope: taskgraph.ScopeDevice},
					{ID: "mul2", Deps: []string{"add3"}, Rank: 1, Bytes: 16, Scope: taskgraph.ScopeDevice},
				})
				if err != nil {
					t.Fatalf("taskgraph.New: %v", err)
				}
				ops := map[string]mega.Operation{
					"add3": {Kind: mega.Add, Scalar: 3},
					"mul2": {Kind: mega.Multiply, Scalar: 2},
				}
				grid := mega.Grid{CTAs: 2, ThreadsPerCTA: 128, MaxElements: 1024}
				p, err := mega.NewProgram(g, ops, grid, mega.Target(arch))
				if err != nil {
					// Fallback to SM121a target constant if arch string differs.
					p, err = mega.NewProgram(g, ops, grid, mega.SM121a)
					if err != nil {
						t.Fatalf("mega.NewProgram: %v", err)
					}
				}

				if wantFamily("r3_tile_mega", "ordinary_task", "dag_worker") {
					progSrc, err := p.Source()
					if err != nil {
						t.Fatalf("p.Source: %v", err)
					}
					cubin := compileCU(t, nvcc, arch, dir, "r3_mega_dag", progSrc)
					dumpCubin(t, "r3_mega_dag", cubin)
					mod, err := cuda.LoadModule(dev, cubin)
					if err != nil {
						t.Fatalf("LoadModule r3_mega_dag: %v", err)
					}
					defer func() { _ = mod.Close() }()

					if wantKernel("ordinary_task", "r3_tile_mega") {
						fn, _ := mod.Function("ordinary_task")
						sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
						inB := allocZero[uint32](t, dev, 131)
						scB := allocZero[uint32](t, dev, 2*131)
						setRanges(inB, scB)
						snap, err := runLaunch(func() error {
							return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(inB, scB, uint32(131), uint32(0))
						})
						_ = inB.Close()
						_ = scB.Close()
						if err != nil {
							t.Fatalf("ordinary_task: %v", err)
						}
						recordResult("ordinary_task", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("ordinary_task", sh, snap)})
					}

					if wantKernel("dag_worker", "r3_tile_mega") {
						fn, _ := mod.Function("dag_worker")
						var entries []sancheck.Entry
						for _, tc := range []struct {
							src string
							n   int
						}{
							{"tested", 512},
							{"edge", 131},
						} {
							sh := sancheck.LegalShape{Source: tc.src, Params: map[string]int{"n": tc.n, "ctas": 2}}
							inB := allocZero[uint32](t, dev, tc.n)
							scB := allocZero[uint32](t, dev, 2*tc.n)
							compB := allocZero[uint32](t, dev, 2)
							orderB := allocZero[uint64](t, dev, 3+2*2)
							abortB := allocZero[uint32](t, dev, 1)
							setRanges(inB, scB, compB, orderB, abortB)
							snap, err := runLaunch(func() error {
								return fn.Grid(2, 1, 1).Block(128, 1, 1).WithCooperative(true).On(stream).Launch(
									inB, scB, compB, orderB, abortB, uint32(tc.n), uint64(1))
							})
							_ = inB.Close()
							_ = scB.Close()
							_ = compB.Close()
							_ = orderB.Close()
							_ = abortB.Close()
							if err != nil {
								t.Fatalf("dag_worker n=%d: %v", tc.n, err)
							}
							entries = append(entries, makeEntry("dag_worker", sh, snap))
						}
						recordResult("dag_worker", cubin, 0, [3]int{128, 1, 1}, entries)
					}
				}

				if wantKernel("schedule_worker", "r3_tile_mega") {
					schedSrc, err := p.ScheduleSource()
					if err != nil {
						t.Fatalf("p.ScheduleSource: %v", err)
					}
					sched, err := mega.Waves.Place(p)
					if err != nil {
						t.Fatalf("Waves.Place: %v", err)
					}
					schedWords := bytesToInt32s(sched.Bytes())
					cubin := compileCU(t, nvcc, arch, dir, "r3_mega_schedule", schedSrc)
					dumpCubin(t, "r3_mega_schedule", cubin)
					mod, err := cuda.LoadModule(dev, cubin)
					if err != nil {
						t.Fatalf("LoadModule r3_mega_schedule: %v", err)
					}
					defer func() { _ = mod.Close() }()
					fn, _ := mod.Function("schedule_worker")
					var entries []sancheck.Entry
					for _, tc := range []struct {
						src string
						n   int
					}{
						{"tested", 512},
						{"edge", 131},
					} {
						sh := sancheck.LegalShape{Source: tc.src, Params: map[string]int{"n": tc.n, "ctas": 2}}
						inB := allocZero[uint32](t, dev, tc.n)
						scB := allocZero[uint32](t, dev, 2*tc.n)
						compB := allocZero[uint32](t, dev, 2)
						qhB := allocZero[uint32](t, dev, 4)
						orderB := allocZero[uint64](t, dev, 3+len(schedWords))
						abortB := allocZero[uint32](t, dev, 1)
						schedB := allocZero[int32](t, dev, len(schedWords))
						_ = schedB.CopyFromHost(schedWords)
						setRanges(inB, scB, compB, qhB, orderB, abortB, schedB)
						snap, err := runLaunch(func() error {
							return fn.Grid(2, 1, 1).Block(128, 1, 1).WithCooperative(true).On(stream).Launch(
								inB, scB, compB, qhB, orderB, abortB, schedB, uint32(tc.n), uint64(1))
						})
						_ = inB.Close()
						_ = scB.Close()
						_ = compB.Close()
						_ = qhB.Close()
						_ = orderB.Close()
						_ = abortB.Close()
						_ = schedB.Close()
						if err != nil {
							t.Fatalf("schedule_worker n=%d: %v", tc.n, err)
						}
						entries = append(entries, makeEntry("schedule_worker", sh, snap))
					}
					recordResult("schedule_worker", cubin, 0, [3]int{128, 1, 1}, entries)
				}
			}

			if wantKernel("cudareg_fixed", "r3_tile_mega") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_mega_reg_fixed", mega.FixedBudgetSource())
				dumpCubin(t, "r3_mega_reg_fixed", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule cudareg_fixed: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("cudareg_fixed")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"threads": 128}}
				inB := allocZero[uint32](t, dev, 128)
				outB := allocZero[uint32](t, dev, 128)
				setRanges(inB, outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(128, 1, 1).On(stream).Launch(inB, outB)
				})
				_ = inB.Close()
				_ = outB.Close()
				if err != nil {
					t.Fatalf("cudareg_fixed: %v", err)
				}
				recordResult("cudareg_fixed", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("cudareg_fixed", sh, snap)})
			}

			if wantKernel("cudamega_background_traffic_tile", "r3_tile_mega") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_mega_bg_traffic", mega.BackgroundTrafficKernelSource())
				dumpCubin(t, "r3_mega_bg_traffic", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule cudamega_background_traffic_tile: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("cudamega_background_traffic_tile")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"budget": 1, "iters": 1}}
				words := allocZero[uint32](t, dev, 4)
				acks := allocZero[uint32](t, dev, 1)
				buf := allocZero[uint32](t, dev, 64)
				ranges := []allocRange{words, acks, buf}
				if err := mod.WithGlobal("cudamega_bg_pad", func(ptr driver.DevicePtr, sz uint) error {
					ranges = append(ranges, rawRange{ptr: ptr, size: uint64(sz)})
					return nil
				}); err != nil {
					t.Fatalf("WithGlobal(cudamega_bg_pad): %v", err)
				}
				setRanges(ranges...)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(32, 1, 1).On(stream).Launch(
						words, acks, uint64(1), uint32(1), uint64(1000000), uint32(0), buf, uint64(256), uint32(64), uint32(0))
				})
				_ = words.Close()
				_ = acks.Close()
				_ = buf.Close()
				if err != nil {
					t.Fatalf("cudamega_background_traffic_tile: %v", err)
				}
				recordResult("cudamega_background_traffic_tile", cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry("cudamega_background_traffic_tile", sh, snap)})
			}
		})
	}

	rec.KernelsChecked = len(checked)
	outPath := receiptOutPath(t, "lib_r3_llama_mega_gate.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote lib/r3 llama+mega gate receipt (%d/%d kernels checked): %s",
		rec.KernelsChecked, rec.KernelsTotal, outPath)
}

// TestLibNvidiaR3LlamaInferAndMegaRuntime exercises end-to-end runtime paths
// (a full synthetic 1-layer fused Llama decode pipeline + a 2-CTA cooperative
// mega taskgraph runtime) at nominal and ragged edge shapes so compute-sanitizer
// (memcheck --leak-check=full, racecheck, synccheck, initcheck) validates full
// multi-kernel sequences on GB10 without requiring external model weights.
func TestLibNvidiaR3LlamaInferAndMegaRuntime(t *testing.T) {
	h := cudatest.EnsureLock(t)
	t.Logf("gpu-lock: %s", h.Owner().String())

	nvcc, _ := cudatest.NVCC(t)
	arch := detectTargetArch(t, nvcc)
	ctx := context.Background()
	dir := t.TempDir()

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
	stream := dev.DefaultStream()
	root := repoRoot(t)

	t.Run("llama_infer_synthetic_decode_step", func(t *testing.T) {
		fwdBytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "forward.cu"))
		if err != nil {
			t.Fatalf("read forward.cu: %v", err)
		}
		bf16Bytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "forward_bf16.cu"))
		if err != nil {
			t.Fatalf("read forward_bf16.cu: %v", err)
		}
		fusedBytes, err := os.ReadFile(filepath.Join(root, "examples", "nvidia", "llama-infer", "fused_decode.cu"))
		if err != nil {
			t.Fatalf("read fused_decode.cu: %v", err)
		}
		cubin := compileCU(t, nvcc, arch, dir, "r3_rt_llama", string(fwdBytes)+"\n"+string(bf16Bytes)+"\n"+string(fusedBytes))
		mod, err := cuda.LoadModule(dev, cubin)
		if err != nil {
			t.Fatalf("LoadModule r3_rt_llama: %v", err)
		}
		defer func() { _ = mod.Close() }()

		fnEmbed, _ := mod.Function("EmbeddingLookup")
		fnQKV, _ := mod.Function("FusedRMSNormQKVRoPEStore")
		fnOutProj, _ := mod.Function("FusedOutProjResidual")
		fnFFN, _ := mod.Function("FusedRMSNormGateUpSwiGLU")
		fnDown, _ := mod.Function("FusedDownProjResidual")

		for _, cfg := range []struct {
			name                          string
			hidden, inter, qH, kvH, hd, p int
		}{
			{"nominal", 128, 256, 4, 2, 32, 3},
			{"ragged_edge", 70, 130, 2, 1, 32, 1},
		} {
			t.Run(cfg.name, func(t *testing.T) {
				qDim := cfg.qH * cfg.hd
				kvDim := cfg.kvH * cfg.hd
				embedTbl := allocZero[float32](t, dev, 16*cfg.hidden)
				tokID := allocZero[int32](t, dev, 1)
				x := allocZero[float32](t, dev, cfg.hidden)
				rmsW := allocZero[float32](t, dev, cfg.hidden)
				wq := allocZero[float32](t, dev, qDim*cfg.hidden)
				wk := allocZero[float32](t, dev, kvDim*cfg.hidden)
				wv := allocZero[float32](t, dev, kvDim*cfg.hidden)
				bq := allocZero[float32](t, dev, qDim)
				bk := allocZero[float32](t, dev, kvDim)
				bv := allocZero[float32](t, dev, kvDim)
				qOut := allocZero[float32](t, dev, qDim)
				kCache := allocZero[float32](t, dev, (cfg.p+1)*kvDim)
				vCache := allocZero[float32](t, dev, (cfg.p+1)*kvDim)
				invFreq := allocZero[float32](t, dev, cfg.hd/2)
				wo := allocZero[float32](t, dev, cfg.hidden*qDim)
				x2 := allocZero[float32](t, dev, cfg.hidden)
				wg := allocZero[float32](t, dev, cfg.inter*cfg.hidden)
				wu := allocZero[float32](t, dev, cfg.inter*cfg.hidden)
				hb := allocZero[float32](t, dev, cfg.inter)
				wd := allocZero[float32](t, dev, cfg.hidden*cfg.inter)
				out := allocZero[float32](t, dev, cfg.hidden)
				defer func() {
					_ = embedTbl.Close()
					_ = tokID.Close()
					_ = x.Close()
					_ = rmsW.Close()
					_ = wq.Close()
					_ = wk.Close()
					_ = wv.Close()
					_ = bq.Close()
					_ = bk.Close()
					_ = bv.Close()
					_ = qOut.Close()
					_ = kCache.Close()
					_ = vCache.Close()
					_ = invFreq.Close()
					_ = wo.Close()
					_ = x2.Close()
					_ = wg.Close()
					_ = wu.Close()
					_ = hb.Close()
					_ = wd.Close()
					_ = out.Close()
				}()

				if err := fnEmbed.Grid(uint32((cfg.hidden+127)/128), 1, 1).Block(128, 1, 1).On(stream).Launch(
					embedTbl, tokID, x, int32(cfg.hidden)); err != nil {
					t.Fatalf("EmbeddingLookup: %v", err)
				}
				if err := fnQKV.Grid(uint32((cfg.qH+cfg.kvH)*(cfg.hd/2)), 1, 1).Block(128, 1, 1).On(stream).Launch(
					x, rmsW, wq, wk, wv, bq, bk, bv, qOut, kCache, vCache,
					int32(cfg.hidden), int32(cfg.qH), int32(cfg.kvH), int32(cfg.hd), int32(cfg.p), float32(1e-5), invFreq); err != nil {
					t.Fatalf("FusedRMSNormQKVRoPEStore: %v", err)
				}
				if err := fnOutProj.Grid(uint32(cfg.hidden), 1, 1).Block(128, 1, 1).On(stream).Launch(
					qOut, x, wo, x2, int32(qDim), int32(cfg.hidden)); err != nil {
					t.Fatalf("FusedOutProjResidual: %v", err)
				}
				if err := fnFFN.Grid(uint32(cfg.inter), 1, 1).Block(128, 1, 1).On(stream).Launch(
					x2, rmsW, wg, wu, hb, int32(cfg.hidden), int32(cfg.inter), float32(1e-5)); err != nil {
					t.Fatalf("FusedRMSNormGateUpSwiGLU: %v", err)
				}
				if err := fnDown.Grid(uint32(cfg.hidden), 1, 1).Block(128, 1, 1).On(stream).Launch(
					hb, x2, wd, out, int32(cfg.inter), int32(cfg.hidden)); err != nil {
					t.Fatalf("FusedDownProjResidual: %v", err)
				}
				if err := stream.Synchronize(ctx); err != nil {
					t.Fatalf("Synchronize: %v", err)
				}
			})
		}
	})

	t.Run("mega_cooperative_taskgraph_runtime", func(t *testing.T) {
		g, err := taskgraph.New([]taskgraph.Task{
			{ID: "add3", Rank: 0, Bytes: 16, Scope: taskgraph.ScopeDevice},
			{ID: "mul2", Deps: []string{"add3"}, Rank: 1, Bytes: 16, Scope: taskgraph.ScopeDevice},
		})
		if err != nil {
			t.Fatalf("taskgraph.New: %v", err)
		}
		ops := map[string]mega.Operation{
			"add3": {Kind: mega.Add, Scalar: 3},
			"mul2": {Kind: mega.Multiply, Scalar: 2},
		}
		grid := mega.Grid{CTAs: 2, ThreadsPerCTA: 128, MaxElements: 1024}
		p, err := mega.NewProgram(g, ops, grid, mega.SM121a)
		if err != nil {
			t.Fatalf("mega.NewProgram: %v", err)
		}
		progSrc, err := p.Source()
		if err != nil {
			t.Fatalf("p.Source: %v", err)
		}
		cubin := compileCU(t, nvcc, arch, dir, "r3_rt_mega_dag", progSrc)
		mod, err := cuda.LoadModule(dev, cubin)
		if err != nil {
			t.Fatalf("LoadModule r3_rt_mega_dag: %v", err)
		}
		defer func() { _ = mod.Close() }()
		fnDag, _ := mod.Function("dag_worker")

		for _, tc := range []struct {
			name string
			n    int
		}{
			{"nominal", 512},
			{"ragged_edge", 131},
		} {
			t.Run(tc.name, func(t *testing.T) {
				inB := allocZero[uint32](t, dev, tc.n)
				scB := allocZero[uint32](t, dev, 2*tc.n)
				compB := allocZero[uint32](t, dev, 2)
				orderB := allocZero[uint64](t, dev, 7)
				abortB := allocZero[uint32](t, dev, 1)
				defer func() {
					_ = inB.Close()
					_ = scB.Close()
					_ = compB.Close()
					_ = orderB.Close()
					_ = abortB.Close()
				}()
				if err := fnDag.Grid(2, 1, 1).Block(128, 1, 1).WithCooperative(true).On(stream).Launch(
					inB, scB, compB, orderB, abortB, uint32(tc.n), uint64(1)); err != nil {
					t.Fatalf("dag_worker %s: %v", tc.name, err)
				}
				if err := stream.Synchronize(ctx); err != nil {
					t.Fatalf("Synchronize %s: %v", tc.name, err)
				}
			})
		}
	})
}
