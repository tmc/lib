//go:build linux && sanitizer

package sancheck_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/nn/moe"
	"github.com/tmc/lib/nvidia/x/nn/quant"
	"github.com/tmc/lib/nvidia/x/nn/train"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// TestLibNvidiaR3NNAndCLISanpatch wires Round 3 Priority 2 (nvidia/x/nn/attn,
// moe, quant, spec/paralleldraft, train) and Priority 3 (kernelrankdevice,
// cudabind/testvec, cudahotswap, cudabin/devicetablecmd, kernelfuzz/gate7)
// under in-process sanpatch or external compute-sanitizer.
func TestLibNvidiaR3NNAndCLISanpatch(t *testing.T) {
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
		KernelsTotal:  41,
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
	// Priority 2-1: nvidia/x/nn/attn (6 kernels: residual_rmsnorm + kda_fp32)
	// -------------------------------------------------------------------------
	attnKernels := []string{
		"residual_add_f32", "rmsnorm_unfused_f32", "rmsnorm_unfused_f32_to_bf16",
		"fused_residual_rmsnorm_f32", "fused_residual_rmsnorm_bf16", "kda_fp32",
	}
	if wantFamily("r3_nn_attn", attnKernels...) {
		t.Run("r3_nn_attn", func(t *testing.T) {
			if wantFamily("r3_nn_attn", attnKernels[:5]...) {
				src := attn.UnfusedResidualAddSource + "\n" + attn.UnfusedRMSNormSource + "\n" + attn.FusedResidualRMSNormSource
				cubin := compileCU(t, nvcc, arch, dir, "r3_nn_attn_resnorm", src)
				dumpCubin(t, "r3_nn_attn_resnorm", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_nn_attn_resnorm: %v", err)
				}
				defer func() { _ = mod.Close() }()

				if wantKernel("residual_add_f32", "r3_nn_attn") {
					fn, _ := mod.Function("residual_add_f32")
					shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
						Kernel: "residual_add_f32",
						Tested: []map[string]int{{"n": 256}},
						Params: []sancheck.ParamBound{{Name: "n", Min: 1, Max: 259, Tile: 128, AllowOdd: true}},
					}, 0)
					var entries []sancheck.Entry
					for _, sh := range shapes[:min(4, len(shapes))] {
						n := sh.Params["n"]
						xB := allocZero[float32](t, dev, n)
						rB := allocZero[float32](t, dev, n)
						setRanges(xB, rB)
						snap, err := runLaunch(func() error {
							return fn.Grid(uint32((n+127)/128), 1, 1).Block(128, 1, 1).On(stream).Launch(xB, rB, int32(n))
						})
						_ = xB.Close()
						_ = rB.Close()
						if err != nil {
							t.Fatalf("residual_add_f32 n=%d: %v", n, err)
						}
						entries = append(entries, makeEntry("residual_add_f32", sh, snap))
					}
					recordResult("residual_add_f32", cubin, 0, [3]int{128, 1, 1}, entries)
				}

				for _, tc := range []struct {
					name  string
					fused bool
					bf16  bool
				}{
					{"rmsnorm_unfused_f32", false, false},
					{"rmsnorm_unfused_f32_to_bf16", false, true},
					{"fused_residual_rmsnorm_f32", true, false},
					{"fused_residual_rmsnorm_bf16", true, true},
				} {
					if !wantKernel(tc.name, "r3_nn_attn") {
						continue
					}
					fn, _ := mod.Function(tc.name)
					shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
						Kernel: tc.name,
						Tested: []map[string]int{{"rows": 2, "hidden": 128}},
						Params: []sancheck.ParamBound{
							{Name: "rows", Min: 1, Max: 3},
							{Name: "hidden", Min: 1, Max: 131, Tile: 64, AllowOdd: true},
						},
					}, 0)
					var entries []sancheck.Entry
					var lastSmem int64
					for _, sh := range shapes[:min(4, len(shapes))] {
						rows, hidden := sh.Params["rows"], sh.Params["hidden"]
						rB := allocZero[float32](t, dev, rows*hidden)
						wB := allocZero[float32](t, dev, hidden)
						smemBytes, smemFloats := attn.ResidualRMSNormSharedBytes(hidden)
						if !tc.fused {
							smemBytes = 0
						}
						lastSmem = int64(smemBytes)
						var snap sanpatch.Tracker
						var launchErr error
						if tc.fused {
							xB := allocZero[float32](t, dev, rows*hidden)
							if tc.bf16 {
								oB := allocZero[uint16](t, dev, rows*hidden)
								setRanges(xB, rB, wB, oB)
								snap, launchErr = runLaunch(func() error {
									return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).SharedMem(uint32(smemBytes)).On(stream).Launch(
										xB, rB, wB, oB, int32(rows), int32(hidden), float32(1e-5), int32(smemFloats))
								})
								_ = oB.Close()
							} else {
								oB := allocZero[float32](t, dev, rows*hidden)
								setRanges(xB, rB, wB, oB)
								snap, launchErr = runLaunch(func() error {
									return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).SharedMem(uint32(smemBytes)).On(stream).Launch(
										xB, rB, wB, oB, int32(rows), int32(hidden), float32(1e-5), int32(smemFloats))
								})
								_ = oB.Close()
							}
							_ = xB.Close()
						} else {
							if tc.bf16 {
								oB := allocZero[uint16](t, dev, rows*hidden)
								setRanges(rB, wB, oB)
								snap, launchErr = runLaunch(func() error {
									return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(
										rB, wB, oB, int32(rows), int32(hidden), float32(1e-5))
								})
								_ = oB.Close()
							} else {
								oB := allocZero[float32](t, dev, rows*hidden)
								setRanges(rB, wB, oB)
								snap, launchErr = runLaunch(func() error {
									return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(
										rB, wB, oB, int32(rows), int32(hidden), float32(1e-5))
								})
								_ = oB.Close()
							}
						}
						_ = rB.Close()
						_ = wB.Close()
						if launchErr != nil {
							t.Fatalf("%s %v: %v", tc.name, sh.Params, launchErr)
						}
						entries = append(entries, makeEntry(tc.name, sh, snap))
					}
					recordResult(tc.name, cubin, lastSmem, [3]int{256, 1, 1}, entries)
				}
			}

			if wantKernel("kda_fp32", "r3_nn_attn") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_nn_attn_kda", attn.KDASource)
				dumpCubin(t, "r3_nn_attn_kda", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule kda_fp32: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("kda_fp32")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"sequences": 1, "heads": 1, "tokens": 1}}
				qB := allocZero[float32](t, dev, 128)
				kB := allocZero[float32](t, dev, 128)
				vB := allocZero[float32](t, dev, 128)
				dB := allocZero[float32](t, dev, 128)
				betaB := allocZero[float32](t, dev, 1)
				initB := allocZero[float32](t, dev, 128*128)
				offB := allocZero[int32](t, dev, 2)
				_ = offB.CopyFromHost([]int32{0, 1})
				stB := allocZero[float32](t, dev, 128*128)
				outB := allocZero[float32](t, dev, 128)
				statB := allocZero[int32](t, dev, 1)
				setRanges(qB, kB, vB, dB, betaB, initB, offB, stB, outB, statB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(
						qB, kB, vB, dB, betaB, initB, offB, stB, outB, statB, int32(1), int32(1), float32(0.1))
				})
				_ = qB.Close()
				_ = kB.Close()
				_ = vB.Close()
				_ = dB.Close()
				_ = betaB.Close()
				_ = initB.Close()
				_ = offB.Close()
				_ = stB.Close()
				_ = outB.Close()
				_ = statB.Close()
				if err != nil {
					t.Fatalf("kda_fp32: %v", err)
				}
				recordResult("kda_fp32", cubin, 0, [3]int{1, 1, 1}, []sancheck.Entry{makeEntry("kda_fp32", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 2-2: nvidia/x/nn/moe (7 kernels: gather + matrix epilogues)
	// -------------------------------------------------------------------------
	moeKernels := []string{
		"moe_gather_scalar", "moe_gather",
		"cudamoe_shared_input_multiproj_bf16", "cudamoe_small_m_matmul_bf16",
		"cudamoe_proj_argmax_epilogue_bf16", "cudamoe_proj_topk_epilogue_bf16",
		"cudamoe_proj_spec_verify_epilogue_bf16",
	}
	if wantFamily("r3_nn_moe", moeKernels...) {
		t.Run("r3_nn_moe", func(t *testing.T) {
			if wantKernel("moe_gather_scalar", "r3_nn_moe") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_moe_gather_scalar", moe.GatherScalarSource())
				dumpCubin(t, "r3_moe_gather_scalar", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule moe_gather_scalar: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("moe_gather_scalar")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"tokens": 5, "width": 65, "experts": 4}}
				expB := allocZero[float32](t, dev, 4*65)
				outB := allocZero[float32](t, dev, 5*65)
				rtB := allocZero[int32](t, dev, 5)
				setRanges(expB, outB, rtB)
				snap, err := runLaunch(func() error {
					return fn.Grid(3, 1, 1).Block(128, 1, 1).On(stream).Launch(expB, outB, rtB, int32(5), int32(65), int32(4))
				})
				_ = expB.Close()
				_ = outB.Close()
				_ = rtB.Close()
				if err != nil {
					t.Fatalf("moe_gather_scalar: %v", err)
				}
				recordResult("moe_gather_scalar", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("moe_gather_scalar", sh, snap)})
			}

			if wantKernel("moe_gather", "r3_nn_moe") {
				src, err := moe.GatherSource(16)
				if err != nil {
					t.Fatalf("moe.GatherSource(16): %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_moe_gather", src)
				dumpCubin(t, "r3_moe_gather", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule moe_gather: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("moe_gather")
				grid, block, err := moe.GatherGeometry(5, 65, 16)
				if err != nil {
					t.Fatalf("GatherGeometry: %v", err)
				}
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"tokens": 5, "width": 65, "experts": 4}}
				expB := allocZero[float32](t, dev, 4*65)
				outB := allocZero[float32](t, dev, 5*65)
				rtB := allocZero[int32](t, dev, 5)
				setRanges(expB, outB, rtB)
				snap, err := runLaunch(func() error {
					return fn.Grid(grid[0], grid[1], grid[2]).Block(block[0], block[1], block[2]).On(stream).Launch(
						expB, outB, rtB, int32(5), int32(65), int32(4))
				})
				_ = expB.Close()
				_ = outB.Close()
				_ = rtB.Close()
				if err != nil {
					t.Fatalf("moe_gather: %v", err)
				}
				recordResult("moe_gather", cubin, 0, [3]int{int(block[0]), 1, 1}, []sancheck.Entry{makeEntry("moe_gather", sh, snap)})
			}

			if wantKernel("cudamoe_shared_input_multiproj_bf16", "r3_nn_moe") {
				src, entry := moe.SharedInputMultiProjBF16Source()
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function(entry)
				m, n0, n1, k := 3, 17, 19, 33
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"m": m, "n0": n0, "n1": n1, "k": k}}
				xB := allocZero[uint16](t, dev, m*k)
				w0 := allocZero[uint16](t, dev, n0*k)
				w1 := allocZero[uint16](t, dev, n1*k)
				y0 := allocZero[float32](t, dev, m*n0)
				y1 := allocZero[float32](t, dev, m*n1)
				setRanges(xB, w0, w1, y0, y1)
				snap, err := runLaunch(func() error {
					return fn.Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(
						xB, w0, w1, y0, y1, uint32(m), uint32(n0), uint32(n1), uint32(k))
				})
				_ = xB.Close()
				_ = w0.Close()
				_ = w1.Close()
				_ = y0.Close()
				_ = y1.Close()
				if err != nil {
					t.Fatalf("%s: %v", entry, err)
				}
				recordResult(entry, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}

			if wantKernel("cudamoe_small_m_matmul_bf16", "r3_nn_moe") {
				src, entry := moe.SmallMMatMulBF16Source()
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function(entry)
				m, n, k := 3, 17, 33
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"m": m, "n": n, "k": k}}
				aB := allocZero[uint16](t, dev, m*k)
				bB := allocZero[uint16](t, dev, n*k)
				yB := allocZero[float32](t, dev, m*n)
				setRanges(aB, bB, yB)
				snap, err := runLaunch(func() error {
					return fn.Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(aB, bB, yB, uint32(m), uint32(n), uint32(k))
				})
				_ = aB.Close()
				_ = bB.Close()
				_ = yB.Close()
				if err != nil {
					t.Fatalf("%s: %v", entry, err)
				}
				recordResult(entry, cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}

			if wantKernel("cudamoe_proj_argmax_epilogue_bf16", "r3_nn_moe") {
				src, entry := moe.ProjArgmaxEpilogueBF16Source()
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function(entry)
				m, vocab, k := 2, 33, 32
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"m": m, "vocab": vocab, "k": k}}
				xB := allocZero[uint16](t, dev, m*k)
				wB := allocZero[uint16](t, dev, vocab*k)
				idB := allocZero[int32](t, dev, m)
				valB := allocZero[float32](t, dev, m)
				setRanges(xB, wB, idB, valB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(xB, wB, idB, valB, uint32(m), uint32(vocab), uint32(k))
				})
				_ = xB.Close()
				_ = wB.Close()
				_ = idB.Close()
				_ = valB.Close()
				if err != nil {
					t.Fatalf("%s: %v", entry, err)
				}
				recordResult(entry, cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}

			if wantKernel("cudamoe_proj_topk_epilogue_bf16", "r3_nn_moe") {
				src, entry := moe.ProjTopKEpilogueBF16Source()
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function(entry)
				m, vocab, k, topK := 2, 33, 32, 4
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"m": m, "vocab": vocab, "k": k, "top_k": topK}}
				xB := allocZero[uint16](t, dev, m*k)
				wB := allocZero[uint16](t, dev, vocab*k)
				idB := allocZero[int32](t, dev, m*topK)
				valB := allocZero[float32](t, dev, m*topK)
				setRanges(xB, wB, idB, valB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(
						xB, wB, idB, valB, uint32(m), uint32(vocab), uint32(k), uint32(topK))
				})
				_ = xB.Close()
				_ = wB.Close()
				_ = idB.Close()
				_ = valB.Close()
				if err != nil {
					t.Fatalf("%s: %v", entry, err)
				}
				recordResult(entry, cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}

			if wantKernel("cudamoe_proj_spec_verify_epilogue_bf16", "r3_nn_moe") {
				src, entry := moe.ProjSpecVerifyEpilogueBF16Source()
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function(entry)
				draftK, vocab, k := 3, 33, 32
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"draft_k": draftK, "vocab": vocab, "k": k}}
				xB := allocZero[uint16](t, dev, (draftK+1)*k)
				wB := allocZero[uint16](t, dev, vocab*k)
				draftB := allocZero[int32](t, dev, draftK)
				targB := allocZero[int32](t, dev, draftK+1)
				sumB := allocZero[int32](t, dev, 2)
				setRanges(xB, wB, draftB, targB, sumB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(
						xB, wB, draftB, targB, sumB, uint32(draftK), uint32(vocab), uint32(k))
				})
				_ = xB.Close()
				_ = wB.Close()
				_ = draftB.Close()
				_ = targB.Close()
				_ = sumB.Close()
				if err != nil {
					t.Fatalf("%s: %v", entry, err)
				}
				recordResult(entry, cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 2-3: nvidia/x/nn/quant (9 kernels)
	// -------------------------------------------------------------------------
	quantKernels := []string{
		"cudaquant_act_bf16", "cudaquant_act_fp8_per_token", "cudaquant_act_mxfp8_block32",
		"rms_f32", "quant_q8_1", "ScaledFP8GEMV",
		"MXFP4Dequantize", "MXFP4LinearGEMV", "fused_swiglu_per_token_fp8_quant",
	}
	if wantFamily("r3_nn_quant", quantKernels...) {
		t.Run("r3_nn_quant", func(t *testing.T) {
			for _, tc := range []struct {
				fmt  quant.ActivationFormat
				cols int
				rowB int
				scS  int
			}{
				{quant.ActFormatBF16, 65, 132, 1},
				{quant.ActFormatFP8PerToken, 65, 68, 1},
				{quant.ActFormatMXFP8Block32, 64, 64, 2},
			} {
				src, entry, err := quant.OwnedActivationKernelSource(tc.fmt)
				if err != nil {
					t.Fatalf("OwnedActivationKernelSource(%v): %v", tc.fmt, err)
				}
				if !wantKernel(entry, "r3_nn_quant") {
					continue
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_"+entry, src)
				dumpCubin(t, "r3_"+entry, cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule %s: %v", entry, err)
				}
				fn, _ := mod.Function(entry)
				rows := 3
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "cols": tc.cols}}
				inB := allocZero[float32](t, dev, rows*tc.cols)
				valB := allocZero[byte](t, dev, rows*tc.rowB)
				scB := allocZero[float32](t, dev, rows*tc.scS)
				setRanges(inB, valB, scB)
				snap, launchErr := runLaunch(func() error {
					return fn.Grid(uint32(rows), 1, 1).Block(64, 1, 1).On(stream).Launch(
						inB, valB, scB, uint32(rows), uint32(tc.cols), uint32(tc.rowB), uint32(tc.scS))
				})
				_ = inB.Close()
				_ = valB.Close()
				_ = scB.Close()
				_ = mod.Close()
				if launchErr != nil {
					t.Fatalf("%s: %v", entry, launchErr)
				}
				recordResult(entry, cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry(entry, sh, snap)})
			}

			if wantFamily("r3_nn_quant", "rms_f32", "quant_q8_1") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_quant_norm_unfused", quant.RMSNormQ8_1UnfusedSource())
				dumpCubin(t, "r3_quant_norm_unfused", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_quant_norm_unfused: %v", err)
				}
				defer func() { _ = mod.Close() }()
				rows, cols := 3, 64
				if wantKernel("rms_f32", "r3_nn_quant") {
					fn, _ := mod.Function("rms_f32")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"rows": rows, "cols": cols}}
					inB := allocZero[float32](t, dev, rows*cols)
					wB := allocZero[float32](t, dev, cols)
					outB := allocZero[float32](t, dev, rows*cols)
					setRanges(inB, wB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(32, 1, 1).On(stream).Launch(
							inB, wB, outB, uint32(rows), uint32(cols), float32(1e-5), uint32(1))
					})
					_ = inB.Close()
					_ = wB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("rms_f32: %v", err)
					}
					recordResult("rms_f32", cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry("rms_f32", sh, snap)})
				}
				if wantKernel("quant_q8_1", "r3_nn_quant") {
					fn, _ := mod.Function("quant_q8_1")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"rows": rows, "cols": cols}}
					inB := allocZero[float32](t, dev, rows*cols)
					wB := allocZero[float32](t, dev, cols)
					outB := allocZero[byte](t, dev, rows*(cols/32)*36)
					setRanges(inB, wB, outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(32, 1, 1).On(stream).Launch(
							inB, wB, outB, uint32(rows), uint32(cols), float32(1e-5), uint32(1))
					})
					_ = inB.Close()
					_ = wB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("quant_q8_1: %v", err)
					}
					recordResult("quant_q8_1", cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry("quant_q8_1", sh, snap)})
				}
			}

			if wantKernel("ScaledFP8GEMV", "r3_nn_quant") {
				cubin := compileCU(t, nvcc, arch, dir, "r3_quant_fp8_gemv", quant.ScaledFP8GEMVTemplate)
				dumpCubin(t, "r3_quant_fp8_gemv", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule ScaledFP8GEMV: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("ScaledFP8GEMV")
				inDim, outDim := 65, 17
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"in_dim": inDim, "out_dim": outDim}}
				xB := allocZero[float32](t, dev, inDim)
				wB := allocZero[byte](t, dev, outDim*inDim)
				sB := allocZero[float32](t, dev, outDim)
				oB := allocZero[float32](t, dev, outDim)
				setRanges(xB, wB, sB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32(outDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
						xB, wB, sB, oB, int32(inDim), int32(outDim))
				})
				_ = xB.Close()
				_ = wB.Close()
				_ = sB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("ScaledFP8GEMV: %v", err)
				}
				recordResult("ScaledFP8GEMV", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("ScaledFP8GEMV", sh, snap)})
			}

			if wantFamily("r3_nn_quant", "MXFP4Dequantize", "MXFP4LinearGEMV") {
				consts := loadGoStringConsts(t, filepath.Join(root, "nvidia", "x", "nn", "quant", "cuda.go"))
				cubin := compileCU(t, nvcc, arch, dir, "r3_quant_mxfp4", consts["mxfp4KernelsCU"])
				dumpCubin(t, "r3_quant_mxfp4", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_quant_mxfp4: %v", err)
				}
				defer func() { _ = mod.Close() }()

				if wantKernel("MXFP4Dequantize", "r3_nn_quant") {
					fn, _ := mod.Function("MXFP4Dequantize")
					n, gs := 128, 32
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"total": n, "group": gs}}
					pB := allocZero[byte](t, dev, n/2)
					sB := allocZero[float32](t, dev, n/gs)
					oB := allocZero[float32](t, dev, n)
					setRanges(pB, sB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(pB, sB, oB, int32(n), int32(gs))
					})
					_ = pB.Close()
					_ = sB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("MXFP4Dequantize: %v", err)
					}
					recordResult("MXFP4Dequantize", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("MXFP4Dequantize", sh, snap)})
				}

				if wantKernel("MXFP4LinearGEMV", "r3_nn_quant") {
					fn, _ := mod.Function("MXFP4LinearGEMV")
					inDim, outDim, gs := 64, 17, 32
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"in_dim": inDim, "out_dim": outDim, "group": gs}}
					xB := allocZero[float32](t, dev, inDim)
					pB := allocZero[byte](t, dev, outDim*(inDim/2))
					sB := allocZero[float32](t, dev, outDim*(inDim/gs))
					oB := allocZero[float32](t, dev, outDim)
					setRanges(xB, pB, sB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(outDim), 1, 1).Block(128, 1, 1).On(stream).Launch(
							xB, pB, sB, oB, int32(inDim), int32(outDim), int32(gs))
					})
					_ = xB.Close()
					_ = pB.Close()
					_ = sB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("MXFP4LinearGEMV: %v", err)
					}
					recordResult("MXFP4LinearGEMV", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("MXFP4LinearGEMV", sh, snap)})
				}
			}

			if wantKernel("fused_swiglu_per_token_fp8_quant", "r3_nn_quant") {
				src, err := quant.FusedSwiGLUPerTokenCastSource(quant.SwiGLUQuantConfig{
					Tokens:          3,
					IntermediateDim: 128,
					BlockSize:       128,
					Recipe:          quant.ScaleRecipeUE8M0,
				})
				if err != nil {
					t.Fatalf("FusedSwiGLUPerTokenCastSource: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_quant_swiglu_fp8", src)
				dumpCubin(t, "r3_quant_swiglu_fp8", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule fused_swiglu_per_token_fp8_quant: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("fused_swiglu_per_token_fp8_quant")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"tokens": 3, "inter": 128}}
				gu := allocZero[float32](t, dev, 3*2*128)
				fp8 := allocZero[byte](t, dev, 3*128)
				sc := allocZero[float32](t, dev, 3)
				packed := allocZero[uint32](t, dev, 16)
				setRanges(gu, fp8, sc, packed)
				snap, err := runLaunch(func() error {
					return fn.Grid(3, 1, 1).Block(32, 1, 1).On(stream).Launch(gu, fp8, sc, packed, int32(3))
				})
				_ = gu.Close()
				_ = fp8.Close()
				_ = sc.Close()
				_ = packed.Close()
				if err != nil {
					t.Fatalf("fused_swiglu_per_token_fp8_quant: %v", err)
				}
				recordResult("fused_swiglu_per_token_fp8_quant", cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry("fused_swiglu_per_token_fp8_quant", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 2-4: nvidia/x/nn/spec/paralleldraft/kernels.cu (4 kernels)
	// -------------------------------------------------------------------------
	pdKernels := []string{"pd_markov_bias", "pd_markov_confidence", "pd_folded_latent", "pd_folded_logits"}
	if wantFamily("r3_nn_spec_pd", pdKernels...) {
		t.Run("r3_nn_spec_pd", func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join(root, "nvidia", "x", "nn", "spec", "paralleldraft", "kernels.cu"))
			if err != nil {
				t.Fatalf("read paralleldraft/kernels.cu: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "r3_nn_spec_pd", string(src))
			dumpCubin(t, "r3_nn_spec_pd", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule r3_nn_spec_pd: %v", err)
			}
			defer func() { _ = mod.Close() }()

			if wantKernel("pd_markov_bias", "r3_nn_spec_pd") {
				fn, _ := mod.Function("pd_markov_bias")
				vocab, rank := 33, 16
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"vocab": vocab, "rank": rank}}
				w1 := allocZero[float32](t, dev, vocab*rank)
				w2 := allocZero[float32](t, dev, vocab*rank)
				lg := allocZero[float32](t, dev, vocab)
				prop := allocZero[int32](t, dev, 4)
				vals := allocZero[float32](t, dev, vocab)
				setRanges(w1, w2, lg, prop, vals)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((vocab+7)/8), 1, 1).Block(256, 1, 1).On(stream).Launch(
						w1, w2, lg, prop, vals, uint32(vocab), uint32(rank), uint32(1), uint32(0))
				})
				_ = w1.Close()
				_ = w2.Close()
				_ = lg.Close()
				_ = prop.Close()
				_ = vals.Close()
				if err != nil {
					t.Fatalf("pd_markov_bias: %v", err)
				}
				recordResult("pd_markov_bias", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("pd_markov_bias", sh, snap)})
			}

			if wantKernel("pd_markov_confidence", "r3_nn_spec_pd") {
				fn, _ := mod.Function("pd_markov_confidence")
				vocab, width, rank := 16, 33, 16
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"width": width, "rank": rank}}
				w1 := allocZero[float32](t, dev, vocab*rank)
				conf := allocZero[float32](t, dev, width+rank)
				hid := allocZero[float32](t, dev, width)
				prop := allocZero[int32](t, dev, 4)
				prob := allocZero[float32](t, dev, 4)
				setRanges(w1, conf, hid, prop, prob)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(
						w1, conf, hid, prop, prob, uint32(width), uint32(rank), uint32(1), uint32(0))
				})
				_ = w1.Close()
				_ = conf.Close()
				_ = hid.Close()
				_ = prop.Close()
				_ = prob.Close()
				if err != nil {
					t.Fatalf("pd_markov_confidence: %v", err)
				}
				recordResult("pd_markov_confidence", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("pd_markov_confidence", sh, snap)})
			}

			if wantKernel("pd_folded_latent", "r3_nn_spec_pd") {
				fn, _ := mod.Function("pd_folded_latent")
				vocab, rank, folded := 16, 33, 17
				smem := uint32(((4*rank + 15) / 16) * 16)
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rank": rank, "folded": folded}}
				proj := allocZero[float32](t, dev, rank)
				cb := allocZero[float32](t, dev, vocab*rank)
				emb := allocZero[float32](t, dev, vocab*folded)
				lp := allocZero[float32](t, dev, folded*rank)
				ds := allocZero[float32](t, dev, 4)
				df := allocZero[float32](t, dev, 4)
				prop := allocZero[int32](t, dev, 4)
				lat := allocZero[float32](t, dev, folded)
				setRanges(proj, cb, emb, lp, ds, df, prop, lat)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(256, 1, 1).SharedMem(smem).On(stream).Launch(
						proj, cb, emb, lp, ds, df, prop, lat, uint32(rank), uint32(folded), uint32(1), uint32(0))
				})
				_ = proj.Close()
				_ = cb.Close()
				_ = emb.Close()
				_ = lp.Close()
				_ = ds.Close()
				_ = df.Close()
				_ = prop.Close()
				_ = lat.Close()
				if err != nil {
					t.Fatalf("pd_folded_latent: %v", err)
				}
				recordResult("pd_folded_latent", cubin, int64(smem), [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("pd_folded_latent", sh, snap)})
			}

			if wantKernel("pd_folded_logits", "r3_nn_spec_pd") {
				fn, _ := mod.Function("pd_folded_logits")
				vocab, folded := 33, 17
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"vocab": vocab, "folded": folded}}
				base := allocZero[float32](t, dev, vocab)
				lat := allocZero[float32](t, dev, folded)
				op := allocZero[float32](t, dev, vocab*folded)
				ds := allocZero[float32](t, dev, 4)
				df := allocZero[float32](t, dev, 4)
				lg := allocZero[float32](t, dev, vocab)
				setRanges(base, lat, op, ds, df, lg)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((vocab+7)/8), 1, 1).Block(256, 1, 1).On(stream).Launch(
						base, lat, op, ds, df, lg, uint32(vocab), uint32(folded), uint32(1))
				})
				_ = base.Close()
				_ = lat.Close()
				_ = op.Close()
				_ = ds.Close()
				_ = df.Close()
				_ = lg.Close()
				if err != nil {
					t.Fatalf("pd_folded_logits: %v", err)
				}
				recordResult("pd_folded_logits", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("pd_folded_logits", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 2-5: nvidia/x/nn/train/header.go (4 kernels)
	// -------------------------------------------------------------------------
	trainKernels := []string{
		"cudareduce_colsum", "cudareduce_segment_colsum",
		"cudareduce_layernorm_partials", "cudareduce_finish_kernel",
	}
	if wantFamily("r3_nn_train", trainKernels...) {
		t.Run("r3_nn_train", func(t *testing.T) {
			hdrPath := filepath.Join(dir, "cudareduce.cuh")
			if err := os.WriteFile(hdrPath, []byte(train.Header), 0o644); err != nil {
				t.Fatalf("write cudareduce.cuh: %v", err)
			}
			consts := loadGoStringConsts(t, filepath.Join(root, "nvidia", "x", "nn", "train", "header.go"))
			cubin := compileCUFlags(t, nvcc, arch, dir, "r3_nn_train_reduce", consts["reduceKernelHeader"], "-I"+dir, "--extended-lambda")
			dumpCubin(t, "r3_nn_train_reduce", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule r3_nn_train_reduce: %v", err)
			}
			defer func() { _ = mod.Close() }()

			rows, cols, splits, rps := int64(5), int64(257), int64(2), int64(3)
			gridX := uint32((cols + 255) / 256)

			if wantKernel("cudareduce_colsum", "r3_nn_train") {
				fn, _ := mod.Function("cudareduce_colsum")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": int(rows), "n": int(cols)}}
				xB := allocZero[float32](t, dev, int(rows*cols))
				pB := allocZero[float64](t, dev, int(splits*cols))
				setRanges(xB, pB)
				snap, err := runLaunch(func() error {
					return fn.Grid(gridX, uint32(splits), 1).Block(256, 1, 1).On(stream).Launch(xB, rows, cols, rps, pB)
				})
				_ = xB.Close()
				_ = pB.Close()
				if err != nil {
					t.Fatalf("cudareduce_colsum: %v", err)
				}
				recordResult("cudareduce_colsum", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("cudareduce_colsum", sh, snap)})
			}

			if wantKernel("cudareduce_segment_colsum", "r3_nn_train") {
				fn, _ := mod.Function("cudareduce_segment_colsum")
				groups := 3
				smem := uint32(groups * 256 * 8)
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": int(rows), "n": int(cols), "groups": groups}}
				xB := allocZero[float32](t, dev, int(rows*cols))
				segB := allocZero[int32](t, dev, int(rows))
				pB := allocZero[float64](t, dev, groups*int(splits*cols))
				setRanges(xB, segB, pB)
				snap, err := runLaunch(func() error {
					return fn.Grid(gridX, uint32(splits), 1).Block(256, 1, 1).SharedMem(smem).On(stream).Launch(
						xB, segB, int32(groups), rows, cols, rps, pB)
				})
				_ = xB.Close()
				_ = segB.Close()
				_ = pB.Close()
				if err != nil {
					t.Fatalf("cudareduce_segment_colsum: %v", err)
				}
				recordResult("cudareduce_segment_colsum", cubin, int64(smem), [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("cudareduce_segment_colsum", sh, snap)})
			}

			if wantKernel("cudareduce_layernorm_partials", "r3_nn_train") {
				fn, _ := mod.Function("cudareduce_layernorm_partials")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": int(rows), "n": int(cols)}}
				dyB := allocZero[float32](t, dev, int(rows*cols))
				xB := allocZero[float32](t, dev, int(rows*cols))
				mB := allocZero[float32](t, dev, int(rows))
				rsB := allocZero[float32](t, dev, int(rows))
				pB := allocZero[float64](t, dev, 2*int(splits*cols))
				setRanges(dyB, xB, mB, rsB, pB)
				snap, err := runLaunch(func() error {
					return fn.Grid(gridX, uint32(splits), 1).Block(256, 1, 1).On(stream).Launch(
						dyB, xB, mB, rsB, rows, cols, rps, pB)
				})
				_ = dyB.Close()
				_ = xB.Close()
				_ = mB.Close()
				_ = rsB.Close()
				_ = pB.Close()
				if err != nil {
					t.Fatalf("cudareduce_layernorm_partials: %v", err)
				}
				recordResult("cudareduce_layernorm_partials", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("cudareduce_layernorm_partials", sh, snap)})
			}

			if wantKernel("cudareduce_finish_kernel", "r3_nn_train") {
				fn, _ := mod.Function("cudareduce_finish_kernel")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"splits": int(splits), "n": int(cols)}}
				pB := allocZero[float64](t, dev, int(splits*cols))
				oB := allocZero[float32](t, dev, int(cols))
				setRanges(pB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(gridX, 1, 1).Block(256, 1, 1).On(stream).Launch(pB, splits, cols, oB, int32(0))
				})
				_ = pB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("cudareduce_finish_kernel: %v", err)
				}
				recordResult("cudareduce_finish_kernel", cubin, 0, [3]int{256, 1, 1}, []sancheck.Entry{makeEntry("cudareduce_finish_kernel", sh, snap)})
			}
		})
	}

	// -------------------------------------------------------------------------
	// Priority 3: CLI/codegen kernels (11 kernels)
	// -------------------------------------------------------------------------
	cliKernels := []string{
		"stream", "spread", "gather", "gemv",
		"scale_all", "sum", "bounded_copy", "contract_counts",
		"facts_sum_u32", "gate7_scored_arithmetic", "saxpy_hotswap",
	}
	if wantFamily("r3_cli", cliKernels...) {
		t.Run("r3_cli", func(t *testing.T) {
			if wantFamily("r3_cli", "stream", "spread", "gather", "gemv") {
				src, err := os.ReadFile(filepath.Join(root, "nvidia", "internal", "cmd", "kernelrankdevice", "kernels.cu"))
				if err != nil {
					t.Fatalf("read kernelrankdevice/kernels.cu: %v", err)
				}
				patched := strings.ReplaceAll(string(src), "UNROLL", "4")
				cubin := compileCU(t, nvcc, arch, dir, "r3_cli_kernelrank", patched)
				dumpCubin(t, "r3_cli_kernelrank", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_cli_kernelrank: %v", err)
				}
				defer func() { _ = mod.Close() }()

				if wantKernel("stream", "r3_cli") {
					fn, _ := mod.Function("stream")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
					aB := allocZero[float32](t, dev, 131)
					bB := allocZero[float32](t, dev, 131)
					cB := allocZero[float32](t, dev, 131)
					stB := allocZero[uint64](t, dev, 2)
					setRanges(aB, bB, cB, stB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(
							aB, bB, cB, uint64(131), int32(1), int32(1), float32(2.0), float32(1.0), float32(0.0), stB)
					})
					_ = aB.Close()
					_ = bB.Close()
					_ = cB.Close()
					_ = stB.Close()
					if err != nil {
						t.Fatalf("kernelrank stream: %v", err)
					}
					recordResult("stream", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("stream", sh, snap)})
				}

				if wantKernel("spread", "r3_cli") {
					fn, _ := mod.Function("spread")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"chunks": 4, "block": 64}}
					srcB := allocZero[float32](t, dev, 4*64)
					outB := allocZero[float32](t, dev, 2*64)
					stB := allocZero[uint64](t, dev, 2)
					setRanges(srcB, outB, stB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(64, 1, 1).On(stream).Launch(
							srcB, outB, int32(4), int32(1), float32(1.0), float32(0.0), stB)
					})
					_ = srcB.Close()
					_ = outB.Close()
					_ = stB.Close()
					if err != nil {
						t.Fatalf("kernelrank spread: %v", err)
					}
					recordResult("spread", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("spread", sh, snap)})
				}

				if wantKernel("gather", "r3_cli") {
					fn, _ := mod.Function("gather")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"lines": 8, "iters": 2}}
					srcB := allocZero[float32](t, dev, 8*32)
					outB := allocZero[float32](t, dev, 64)
					stB := allocZero[uint64](t, dev, 2)
					setRanges(srcB, outB, stB)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(
							srcB, outB, uint32(8), int32(2), float32(1.0), stB)
					})
					_ = srcB.Close()
					_ = outB.Close()
					_ = stB.Close()
					if err != nil {
						t.Fatalf("kernelrank gather: %v", err)
					}
					recordResult("gather", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("gather", sh, snap)})
				}

				if wantKernel("gemv", "r3_cli") {
					fn, _ := mod.Function("gemv")
					rows, k := 65, 16
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"rows": rows, "k": k}}
					wB := allocZero[float32](t, dev, rows*k)
					xB := allocZero[float32](t, dev, k)
					yB := allocZero[float32](t, dev, rows)
					stB := allocZero[uint64](t, dev, 2)
					setRanges(wB, xB, yB, stB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(64, 1, 1).On(stream).Launch(
							wB, xB, yB, int32(rows), int32(k), stB)
					})
					_ = wB.Close()
					_ = xB.Close()
					_ = yB.Close()
					_ = stB.Close()
					if err != nil {
						t.Fatalf("kernelrank gemv: %v", err)
					}
					recordResult("gemv", cubin, 0, [3]int{64, 1, 1}, []sancheck.Entry{makeEntry("gemv", sh, snap)})
				}
			}

			if wantFamily("r3_cli", "scale_all", "sum", "bounded_copy", "contract_counts") {
				src, err := os.ReadFile(filepath.Join(root, "nvidia", "x", "cmd", "cudabind", "internal", "testvec", "vec.cu"))
				if err != nil {
					t.Fatalf("read testvec/vec.cu: %v", err)
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_cli_testvec", string(src))
				dumpCubin(t, "r3_cli_testvec", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule r3_cli_testvec: %v", err)
				}
				defer func() { _ = mod.Close() }()

				if wantKernel("scale_all", "r3_cli") {
					fn, _ := mod.Function("scale_all")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
					xB := allocZero[float32](t, dev, 131)
					setRanges(xB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(xB, int32(131))
					})
					_ = xB.Close()
					if err != nil {
						t.Fatalf("testvec scale_all: %v", err)
					}
					recordResult("scale_all", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("scale_all", sh, snap)})
				}

				if wantKernel("sum", "r3_cli") {
					fn, _ := mod.Function("sum")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 65}}
					inB := allocZero[int32](t, dev, 65)
					outB := allocZero[int32](t, dev, 1)
					setRanges(inB, outB)
					smem := uint32(128 * 4)
					snap, err := runLaunch(func() error {
						return fn.Grid(1, 1, 1).Block(128, 1, 1).SharedMem(smem).On(stream).Launch(inB, int32(65), outB)
					})
					_ = inB.Close()
					_ = outB.Close()
					if err != nil {
						t.Fatalf("testvec sum: %v", err)
					}
					recordResult("sum", cubin, int64(smem), [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("sum", sh, snap)})
				}

				if wantKernel("bounded_copy", "r3_cli") {
					fn, _ := mod.Function("bounded_copy")
					sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
					outB := allocZero[float32](t, dev, 131)
					setRanges(outB)
					snap, err := runLaunch(func() error {
						return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(outB, int32(131))
					})
					_ = outB.Close()
					if err != nil {
						t.Fatalf("testvec bounded_copy: %v", err)
					}
					recordResult("bounded_copy", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("bounded_copy", sh, snap)})
				}

				if wantKernel("contract_counts", "r3_cli") {
					fn, _ := mod.Function("contract_counts")
					sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"n": 128}}
					setRanges()
					// contract_counts(int n) { (void)n; } is a scalar-only no-op
					// control with zero memory/barrier instructions, so bypass
					// sanpatch's nonzero-access liveness assertion while still
					// snapshotting for zero violations.
					var snap sanpatch.Tracker
					var launchErr error
					if err := fn.Grid(1, 1, 1).Block(128, 1, 1).On(stream).Launch(int32(128)); err != nil {
						launchErr = err
					} else if oracle != nil {
						snap, launchErr = oracle.Snapshot(rawCtx, stream.Raw())
					} else {
						launchErr = stream.Synchronize(ctx)
					}
					if launchErr != nil {
						t.Fatalf("testvec contract_counts: %v", launchErr)
					}
					recordResult("contract_counts", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("contract_counts", sh, snap)})
				}
			}

			if wantKernel("facts_sum_u32", "r3_cli") {
				consts := loadGoStringConsts(t, filepath.Join(root, "nvidia", "x", "cmd", "cudabin", "internal", "devicetablecmd", "measure_cuda.go"))
				cubin := compileCU(t, nvcc, arch, dir, "r3_cli_facts_sum", consts["sumSource"])
				dumpCubin(t, "r3_cli_facts_sum", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule facts_sum_u32: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("facts_sum_u32")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
				srcB := allocZero[uint32](t, dev, 131)
				outB := allocZero[uint64](t, dev, 1)
				setRanges(srcB, outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(srcB, uint64(131), outB)
				})
				_ = srcB.Close()
				_ = outB.Close()
				if err != nil {
					t.Fatalf("facts_sum_u32: %v", err)
				}
				recordResult("facts_sum_u32", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("facts_sum_u32", sh, snap)})
			}

			if wantKernel("gate7_scored_arithmetic", "r3_cli") {
				consts := loadGoStringConsts(t, filepath.Join(root, "nvidia", "x", "cmd", "internal", "kernelfuzz", "gate7", "internal", "scoredwire", "fixture.go"))
				cubin := compileCU(t, nvcc, arch, dir, "r3_cli_gate7", consts["FixtureSource"])
				dumpCubin(t, "r3_cli_gate7", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule gate7_scored_arithmetic: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("gate7_scored_arithmetic")
				sh := sancheck.LegalShape{Source: "tested", Params: map[string]int{"variant": 1, "x": -29}}
				outB := allocZero[int32](t, dev, 32)
				setRanges(outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(1, 1, 1).Block(32, 1, 1).On(stream).Launch(outB, int32(1), int32(-29))
				})
				_ = outB.Close()
				if err != nil {
					t.Fatalf("gate7_scored_arithmetic: %v", err)
				}
				recordResult("gate7_scored_arithmetic", cubin, 0, [3]int{32, 1, 1}, []sancheck.Entry{makeEntry("gate7_scored_arithmetic", sh, snap)})
			}

			if wantKernel("saxpy_hotswap", "r3_cli") {
				consts := loadGoStringConsts(t, filepath.Join(root, "nvidia", "x", "cmd", "cudahotswap", "demo.go"))
				src := consts["saxpySource"]
				if src == "" {
					t.Fatalf("cudahotswap/demo.go saxpySource const not found")
				}
				cubin := compileCU(t, nvcc, arch, dir, "r3_cli_hotswap_saxpy", src)
				dumpCubin(t, "r3_cli_hotswap_saxpy", cubin)
				mod, err := cuda.LoadModule(dev, cubin)
				if err != nil {
					t.Fatalf("LoadModule cudahotswap saxpy: %v", err)
				}
				defer func() { _ = mod.Close() }()
				fn, _ := mod.Function("saxpy")
				sh := sancheck.LegalShape{Source: "edge", Params: map[string]int{"n": 131}}
				xB := allocZero[float32](t, dev, 131)
				yB := allocZero[float32](t, dev, 131)
				oB := allocZero[float32](t, dev, 131)
				setRanges(xB, yB, oB)
				snap, err := runLaunch(func() error {
					return fn.Grid(2, 1, 1).Block(128, 1, 1).On(stream).Launch(xB, yB, oB, float32(2.0), uint32(131))
				})
				_ = xB.Close()
				_ = yB.Close()
				_ = oB.Close()
				if err != nil {
					t.Fatalf("cudahotswap saxpy: %v", err)
				}
				recordResult("saxpy", cubin, 0, [3]int{128, 1, 1}, []sancheck.Entry{makeEntry("saxpy", sh, snap)})
			}
		})
	}

	rec.KernelsChecked = len(checked)
	outPath := receiptOutPath(t, "lib_r3_nn_cli_gate.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote lib/r3 nn+cli gate receipt (%d/%d kernels checked): %s",
		rec.KernelsChecked, rec.KernelsTotal, outPath)
}
