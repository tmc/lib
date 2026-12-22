//go:build linux && sanitizer

package sancheck_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

type allocRange interface {
	Allocation() (driver.DevicePtr, uint64)
}

// allocZero allocates n elements of T on dev and zero-initializes them so
// compute-sanitizer --tool initcheck does not fire false positives on input
// buffers while still catching uninitialized reads of output/scratch buffers.
func allocZero[T any](t *testing.T, dev *cuda.Device, n int) cuda.Slice[T] {
	t.Helper()
	s, err := cuda.Alloc[T](dev, n)
	if err != nil {
		t.Fatalf("cuda.Alloc(%d): %v", n, err)
	}
	if err := s.CopyFromHost(make([]T, n)); err != nil {
		_ = s.Close()
		t.Fatalf("CopyFromHost(zero, %d): %v", n, err)
	}
	return s
}

func wantFamily(name string, kernels ...string) bool {
	return sancheck.WantFamily(name, kernels...)
}

func wantKernel(kernel, family string) bool {
	return sancheck.WantKernel(kernel, family)
}

func toRanges(bufs ...allocRange) []sanpatch.Range {
	out := make([]sanpatch.Range, 0, len(bufs))
	for _, b := range bufs {
		lo, sz := b.Allocation()
		out = append(out, sanpatch.Range{Lo: uint64(lo), Hi: uint64(lo) + sz})
	}
	return out
}

func dumpCubin(t *testing.T, name string, cubin []byte) {
	t.Helper()
	dir := os.Getenv("SANCHECK_DUMP_CUBIN_DIR")
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir SANCHECK_DUMP_CUBIN_DIR: %v", err)
	}
	p := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(p, cubin, 0o644); err != nil {
		t.Fatalf("dump cubin %s: %v", p, err)
	}
}

// sampleRowParams mirrors struct SampleRowParams in nvidia/x/nn/sample/sampler.cu.
type sampleRowParams struct {
	Seed        uint64
	Step        uint64
	Temperature float32
	TopP        float32
	MinP        float32
	TopK        int32
}

// TestLibNvidiaNNProductionKernelsSanpatch runs in-process sanpatch (global +
// shared + barrier hooks) across the production .cu kernels in nvidia/x/nn/ at
// tested + fuzzed legal shapes (sancheck.LegalShapeSet), dumps CUBINs when
// SANCHECK_DUMP_CUBIN_DIR is set, cross-checks static SASS proofs to surface
// any PROVER_SOUNDNESS_BUG first, and emits a receipt reporting exact
// kernels_checked / kernels_total.
func TestLibNvidiaNNProductionKernelsSanpatch(t *testing.T) {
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
		// 12 runnable kernels across 6 .cu files + 1 excluded (mxfp8gemm.cu is sm_100a/sm_103a tcgen05-only).
		KernelsExcluded: 1,
		KernelsTotal:    13,
	}
	checked := make(map[string]bool)

	recordResult := func(kernel string, cubin []byte, dynSmem int64, block [3]int, entries []sancheck.Entry) {
		checked[kernel] = true
		rec.Entries = append(rec.Entries, entries...)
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

	nnPath := func(parts ...string) string {
		all := append([]string{"..", "..", "nn"}, parts...)
		return filepath.Join(all...)
	}

	// 1. nvidia/x/nn/shortconv/device.cu: shortconv_bf16
	if wantFamily("shortconv_bf16") {
		t.Run("shortconv_bf16", func(t *testing.T) {
			src, err := os.ReadFile(nnPath("shortconv", "device.cu"))
			if err != nil {
				t.Fatalf("read shortconv: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "shortconv", string(src))
			dumpCubin(t, "shortconv", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("shortconv_bf16")
			if err != nil {
				t.Fatalf("Function: %v", err)
			}
			shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
				Kernel: "shortconv_bf16",
				Tested: []map[string]int{{"channels": 256, "taps": 4}},
				Params: []sancheck.ParamBound{
					{Name: "channels", Min: 1, Max: 512, Align: 1, Tile: 128, AllowOdd: true},
					{Name: "taps", Min: 1, Max: 8, Align: 1, Tile: 4, AllowOdd: true},
				},
			}, 16)
			if err != nil {
				t.Fatalf("LegalShapeSet: %v", err)
			}
			var entries []sancheck.Entry
			for _, sh := range shapes {
				ch, taps := sh.Params["channels"], sh.Params["taps"]
				histElems := max(1, (taps-1)*ch)
				inB := allocZero[uint16](t, dev, ch)
				wB := allocZero[uint16](t, dev, ch*taps)
				hB := allocZero[uint16](t, dev, histElems)
				oB, _ := cuda.Alloc[uint16](dev, ch)
				uB, _ := cuda.Alloc[uint16](dev, histElems)
				setRanges(inB, wB, hB, oB, uB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32((ch+127)/128), 1, 1).Block(128, 1, 1).On(stream).Launch(
						inB, wB, hB, oB, uB, uint32(ch), uint32(taps), uint32(1), float32(1.0))
				})
				_ = inB.Close()
				_ = wB.Close()
				_ = hB.Close()
				_ = oB.Close()
				_ = uB.Close()
				if err != nil {
					t.Fatalf("launch %v: %v", sh.Params, err)
				}
				entries = append(entries, makeEntry("shortconv_bf16", sh, snap))
			}
			recordResult("shortconv_bf16", cubin, 0, [3]int{128, 1, 1}, entries)
		})
	}

	// 2. nvidia/x/nn/attnres/ordered.cu: attnres_ordered_2304
	if wantFamily("attnres_ordered_2304") {
		t.Run("attnres_ordered_2304", func(t *testing.T) {
			src, err := os.ReadFile(nnPath("attnres", "ordered.cu"))
			if err != nil {
				t.Fatalf("read attnres: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "attnres_ordered", string(src))
			dumpCubin(t, "attnres_ordered", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("attnres_ordered_2304")
			if err != nil {
				t.Fatalf("Function: %v", err)
			}
			shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
				Kernel: "attnres_ordered_2304",
				Tested: []map[string]int{{"rows": 2, "num_stack": 2}},
				Params: []sancheck.ParamBound{
					{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
					{Name: "num_stack", Min: 0, Max: 4, Align: 1, Tile: 2},
				},
			}, 12)
			if err != nil {
				t.Fatalf("LegalShapeSet: %v", err)
			}
			const width = 2304
			var entries []sancheck.Entry
			for _, sh := range shapes {
				rows, ns := sh.Params["rows"], sh.Params["num_stack"]
				stackB := allocZero[uint16](t, dev, max(1, ns)*width)
				lastB := allocZero[uint16](t, dev, width)
				qB := allocZero[float32](t, dev, rows*width)
				outB, _ := cuda.Alloc[float32](dev, rows*width)
				setRanges(stackB, lastB, qB, outB)
				snap, err := runLaunch(func() error {
					return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(
						stackB, lastB, driver.DevicePtr(0), qB, driver.DevicePtr(0), outB, driver.DevicePtr(0),
						uint32(ns), float32(1e-6), float32(1e-6))
				})
				_ = stackB.Close()
				_ = lastB.Close()
				_ = qB.Close()
				_ = outB.Close()
				if err != nil {
					t.Fatalf("launch %v: %v", sh.Params, err)
				}
				entries = append(entries, makeEntry("attnres_ordered_2304", sh, snap))
			}
			recordResult("attnres_ordered_2304", cubin, 0, [3]int{256, 1, 1}, entries)
		})
	}

	// 3-4. nvidia/x/nn/kv/fp4_paged.cu: AppendPagedNVFP4, AppendPagedMXFP4
	if wantFamily("fp4_paged", "AppendPagedNVFP4", "AppendPagedMXFP4") {
		t.Run("fp4_paged", func(t *testing.T) {
			src, err := os.ReadFile(nnPath("kv", "fp4_paged.cu"))
			if err != nil {
				t.Fatalf("read fp4_paged: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "fp4_paged", string(src))
			dumpCubin(t, "fp4_paged", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()

			for _, tc := range []struct {
				name  string
				group int
			}{
				{"AppendPagedNVFP4", 16},
				{"AppendPagedMXFP4", 32},
			} {
				if !wantKernel(tc.name, "fp4_paged") {
					continue
				}
				fn, err := mod.Function(tc.name)
				if err != nil {
					t.Fatalf("Function(%s): %v", tc.name, err)
				}
				shapes, err := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: tc.name,
					Tested: []map[string]int{{"count": 8, "capacity": 16}},
					Params: []sancheck.ParamBound{
						{Name: "count", Min: 1, Max: 16, Align: 1, Tile: 8, AllowOdd: true},
						{Name: "capacity", Min: 1, Max: 32, Align: 1, Tile: 16},
					},
				}, 12)
				if err != nil {
					t.Fatalf("LegalShapeSet: %v", err)
				}
				groupsPerRow := 256 / tc.group
				var entries []sancheck.Entry
				for _, sh := range shapes {
					count, capRows := sh.Params["count"], sh.Params["capacity"]
					srcB := allocZero[float32](t, dev, count*256)
					rowsB, _ := cuda.Alloc[int32](dev, count)
					rowIdx := make([]int32, count)
					for i := range rowIdx {
						rowIdx[i] = int32(i % capRows)
					}
					_ = rowsB.CopyFromHost(rowIdx)
					packedB, _ := cuda.Alloc[uint8](dev, capRows*128)
					scalesB, _ := cuda.Alloc[uint8](dev, capRows*groupsPerRow)
					setRanges(srcB, rowsB, packedB, scalesB)
					totalGroups := count * groupsPerRow
					groupsPerBlock := 128 / tc.group
					grid := uint32((totalGroups + groupsPerBlock - 1) / groupsPerBlock)
					snap, err := runLaunch(func() error {
						return fn.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
							srcB, rowsB, packedB, scalesB, int32(count), int32(capRows))
					})
					_ = srcB.Close()
					_ = rowsB.Close()
					_ = packedB.Close()
					_ = scalesB.Close()
					if err != nil {
						t.Fatalf("%s launch %v: %v", tc.name, sh.Params, err)
					}
					entries = append(entries, makeEntry(tc.name, sh, snap))
				}
				recordResult(tc.name, cubin, 0, [3]int{128, 1, 1}, entries)
			}
		})
	}

	// 5-9. nvidia/x/nn/spec/paralleldraft/kernels.cu: pd_capture, pd_mofa, pd_conv2, pd_attend, pd_matvec
	if wantFamily("paralleldraft", "pd_capture", "pd_mofa", "pd_conv2", "pd_attend", "pd_matvec") {
		t.Run("paralleldraft", func(t *testing.T) {
			src, err := os.ReadFile(nnPath("spec", "paralleldraft", "kernels.cu"))
			if err != nil {
				t.Fatalf("read paralleldraft: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "paralleldraft", string(src))
			dumpCubin(t, "paralleldraft", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()

			// pd_capture
			if wantKernel("pd_capture", "paralleldraft") {
				fn, _ := mod.Function("pd_capture")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_capture",
					Tested: []map[string]int{{"rows": 2, "width": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 4, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "width", Min: 1, Max: 512, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 10)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w := sh.Params["rows"], sh.Params["width"]
					srcB := allocZero[float32](t, dev, rows*w)
					jB, _ := cuda.Alloc[float32](dev, (rows+2)*3*w)
					setRanges(srcB, jB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(
							srcB, jB, uint32(rows), uint32(w), uint32(3), uint32(1), uint32(1))
					})
					_ = srcB.Close()
					_ = jB.Close()
					if err != nil {
						t.Fatalf("pd_capture %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_capture", sh, snap))
				}
				recordResult("pd_capture", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			// pd_mofa
			if wantKernel("pd_mofa", "paralleldraft") {
				fn, _ := mod.Function("pd_mofa")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_mofa",
					Tested: []map[string]int{{"rows": 2, "width": 256, "layers": 4}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
						{Name: "width", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
						{Name: "layers", Min: 1, Max: 4, Align: 1, Tile: 2},
					},
				}, 10)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w, l := sh.Params["rows"], sh.Params["width"], sh.Params["layers"]
					fB := allocZero[float32](t, dev, rows*l*w)
					wB := allocZero[float32](t, dev, l)
					oB, _ := cuda.Alloc[float32](dev, rows*w)
					setRanges(fB, wB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(
							fB, wB, oB, uint32(rows), uint32(l), uint32(w))
					})
					_ = fB.Close()
					_ = wB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_mofa %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_mofa", sh, snap))
				}
				recordResult("pd_mofa", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			// pd_conv2
			if wantKernel("pd_conv2", "paralleldraft") {
				fn, _ := mod.Function("pd_conv2")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_conv2",
					Tested: []map[string]int{{"rows": 4, "width": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 5, Align: 1, Tile: 4, AllowOdd: true},
						{Name: "width", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 10)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, w := sh.Params["rows"], sh.Params["width"]
					xB := allocZero[float32](t, dev, rows*w)
					baseB := allocZero[float32](t, dev, 2*w)
					oB, _ := cuda.Alloc[float32](dev, rows*w)
					setRanges(xB, baseB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32((w+255)/256), uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(
							xB, baseB, driver.DevicePtr(0), oB, uint32(rows), uint32(w), uint32(4), uint32(1), uint32(0))
					})
					_ = xB.Close()
					_ = baseB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_conv2 %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_conv2", sh, snap))
				}
				recordResult("pd_conv2", cubin, 0, [3]int{256, 1, 1}, entries)
			}

			// pd_attend (uses dynamic shared memory 4*(ctx+block+32))
			if wantKernel("pd_attend", "paralleldraft") {
				fn, _ := mod.Function("pd_attend")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_attend",
					Tested: []map[string]int{{"ctx": 8, "block": 4, "dim": 64}},
					Params: []sancheck.ParamBound{
						{Name: "ctx", Min: 1, Max: 17, Align: 1, Tile: 8, AllowOdd: true},
						{Name: "block", Min: 1, Max: 5, Align: 1, Tile: 4, AllowOdd: true},
						{Name: "dim", Min: 32, Max: 128, Align: 32, Tile: 64},
					},
				}, 10)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					cLen, bLen, d := sh.Params["ctx"], sh.Params["block"], sh.Params["dim"]
					const heads, kv = 4, 2
					qB := allocZero[float32](t, dev, bLen*heads*d)
					ckB := allocZero[float32](t, dev, cLen*kv*d)
					cvB := allocZero[float32](t, dev, cLen*kv*d)
					bkB := allocZero[float32](t, dev, bLen*kv*d)
					bvB := allocZero[float32](t, dev, bLen*kv*d)
					oB, _ := cuda.Alloc[float32](dev, bLen*heads*d)
					setRanges(qB, ckB, cvB, bkB, bvB, oB)
					smem := uint32(4 * (cLen + bLen + 32))
					snap, err := runLaunch(func() error {
						return fn.Grid(heads, uint32(bLen), 1).Block(uint32(d), 1, 1).SharedMem(smem).On(stream).Launch(
							qB, ckB, cvB, bkB, bvB, oB, uint32(cLen), uint32(bLen), uint32(heads), uint32(kv), uint32(d), uint32(1))
					})
					_ = qB.Close()
					_ = ckB.Close()
					_ = cvB.Close()
					_ = bkB.Close()
					_ = bvB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_attend %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_attend", sh, snap))
				}
				recordResult("pd_attend", cubin, 4*(17+5+32), [3]int{64, 1, 1}, entries)
			}

			// pd_matvec
			if wantKernel("pd_matvec", "paralleldraft") {
				fn, _ := mod.Function("pd_matvec")
				shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
					Kernel: "pd_matvec",
					Tested: []map[string]int{{"rows": 4, "cols": 256}},
					Params: []sancheck.ParamBound{
						{Name: "rows", Min: 1, Max: 5, Align: 1, Tile: 4, AllowOdd: true},
						{Name: "cols", Min: 1, Max: 300, Align: 1, Tile: 256, AllowOdd: true},
					},
				}, 10)
				var entries []sancheck.Entry
				for _, sh := range shapes {
					rows, cols := sh.Params["rows"], sh.Params["cols"]
					mB := allocZero[float32](t, dev, rows*cols)
					xB := allocZero[float32](t, dev, cols)
					oB, _ := cuda.Alloc[float32](dev, rows)
					setRanges(mB, xB, oB)
					snap, err := runLaunch(func() error {
						return fn.Grid(uint32(rows), 1, 1).Block(256, 1, 1).On(stream).Launch(mB, xB, oB, uint32(cols))
					})
					_ = mB.Close()
					_ = xB.Close()
					_ = oB.Close()
					if err != nil {
						t.Fatalf("pd_matvec %v: %v", sh.Params, err)
					}
					entries = append(entries, makeEntry("pd_matvec", sh, snap))
				}
				recordResult("pd_matvec", cubin, 0, [3]int{256, 1, 1}, entries)
			}
		})
	}

	// 10-11. nvidia/x/nn/attn/relative_gated_decode.cu: relative_gated_partial_bf16, relative_gated_merge_bf16
	if wantFamily("relative_gated_decode", "relative_gated_partial_bf16", "relative_gated_merge_bf16") {
		t.Run("relative_gated_decode", func(t *testing.T) {
			rawSrc, err := os.ReadFile(nnPath("attn", "relative_gated_decode.cu"))
			if err != nil {
				t.Fatalf("read relative_gated_decode: %v", err)
			}
			const cfgHdr = `namespace relative_gated_config {
constexpr int heads = 4;
constexpr int kv_heads = 2;
constexpr int dim = 128;
constexpr int window = 256;
constexpr int splits = 2;
constexpr float scale = 0.08838835f;
}
`
			cubin := compileCU(t, nvcc, arch, dir, "relative_gated_decode", cfgHdr+string(rawSrc))
			dumpCubin(t, "relative_gated_decode", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()

			const heads, kvHeads, dim, window, splits = 4, 2, 128, 256, 2
			partFn, _ := mod.Function("relative_gated_partial_bf16")
			mergeFn, _ := mod.Function("relative_gated_merge_bf16")

			shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
				Kernel: "relative_gated_partial_bf16",
				Tested: []map[string]int{{"pos": 127}},
				Params: []sancheck.ParamBound{
					{Name: "pos", Min: 0, Max: 300, Align: 1, Tile: 128, AllowOdd: true},
				},
			}, 10)

			var partEntries, mergeEntries []sancheck.Entry
			for _, sh := range shapes {
				pos := sh.Params["pos"]
				visible := min(pos+1, window)
				qB := allocZero[uint16](t, dev, heads*dim)
				kB := allocZero[uint16](t, dev, window*kvHeads*dim)
				vB := allocZero[uint16](t, dev, window*kvHeads*dim)
				relB := allocZero[uint16](t, dev, heads*visible)
				partB, _ := cuda.Alloc[float32](dev, splits*heads*dim)
				lseB, _ := cuda.Alloc[float32](dev, splits*heads)
				gateB := allocZero[uint16](t, dev, heads*dim)
				sinkB := allocZero[uint16](t, dev, heads)
				outB, _ := cuda.Alloc[uint16](dev, heads*dim)

				setRanges(qB, kB, vB, relB, partB, lseB)
				pSnap, err := runLaunch(func() error {
					return partFn.Grid(heads, splits, 1).Block(dim, 1, 1).On(stream).Launch(
						qB, kB, vB, relB, partB, lseB, int32(pos))
				})
				if err != nil {
					t.Fatalf("relative_gated_partial_bf16 pos=%d: %v", pos, err)
				}
				partEntries = append(partEntries, makeEntry("relative_gated_partial_bf16", sh, pSnap))

				setRanges(partB, lseB, gateB, sinkB, outB)
				mSnap, err := runLaunch(func() error {
					return mergeFn.Grid(heads, 1, 1).Block(dim, 1, 1).On(stream).Launch(
						partB, lseB, gateB, sinkB, outB)
				})
				_ = qB.Close()
				_ = kB.Close()
				_ = vB.Close()
				_ = relB.Close()
				_ = partB.Close()
				_ = lseB.Close()
				_ = gateB.Close()
				_ = sinkB.Close()
				_ = outB.Close()
				if err != nil {
					t.Fatalf("relative_gated_merge_bf16 pos=%d: %v", pos, err)
				}
				mergeEntries = append(mergeEntries, makeEntry("relative_gated_merge_bf16", sh, mSnap))
			}
			recordResult("relative_gated_partial_bf16", cubin, 0, [3]int{dim, 1, 1}, partEntries)
			recordResult("relative_gated_merge_bf16", cubin, 0, [3]int{dim, 1, 1}, mergeEntries)
		})
	}

	// 12. nvidia/x/nn/sample/sampler.cu: SampleRows
	if wantFamily("SampleRows") {
		t.Run("SampleRows", func(t *testing.T) {
			src, err := os.ReadFile(nnPath("sample", "sampler.cu"))
			if err != nil {
				t.Fatalf("read sampler: %v", err)
			}
			cubin := compileCU(t, nvcc, arch, dir, "sampler", string(src))
			dumpCubin(t, "sampler", cubin)
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("SampleRows")
			if err != nil {
				t.Fatalf("Function(SampleRows): %v", err)
			}
			shapes, _ := sancheck.LegalShapeSet(sancheck.LegalShapeSpec{
				Kernel: "SampleRows",
				Tested: []map[string]int{{"rows": 1, "vocab": 4096}},
				Params: []sancheck.ParamBound{
					{Name: "rows", Min: 1, Max: 3, Align: 1, Tile: 2, AllowOdd: true},
					{Name: "vocab", Min: 1, Max: 4097, Align: 1, Tile: 256, AllowOdd: true},
				},
			}, 10)
			var entries []sancheck.Entry
			for _, sh := range shapes {
				rows, vocab := sh.Params["rows"], sh.Params["vocab"]
				logitsB := allocZero[float32](t, dev, rows*vocab)
				paramsB, _ := cuda.Alloc[byte](dev, rows*int(unsafe.Sizeof(sampleRowParams{})))
				pHost := make([]sampleRowParams, rows)
				for i := range pHost {
					pHost[i] = sampleRowParams{Seed: 42, Step: 1, Temperature: 1.0, TopP: 0.9, MinP: 0.0, TopK: 16}
				}
				_ = paramsB.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&pHost[0])), len(pHost)*int(unsafe.Sizeof(sampleRowParams{}))))
				scratchB, _ := cuda.Alloc[uint32](dev, rows*1088)
				_ = scratchB.CopyFromHost(make([]uint32, rows*1088))
				tokB, _ := cuda.Alloc[int32](dev, rows)
				statB, _ := cuda.Alloc[uint32](dev, rows*4)
				setRanges(logitsB, paramsB, scratchB, tokB, statB)
				gridX := uint32((vocab + 4095) / 4096)
				var lastSnap sanpatch.Tracker
				for pass := int32(0); pass < 6; pass++ {
					var err error
					lastSnap, err = runLaunch(func() error {
						return fn.Grid(gridX, uint32(rows), 1).Block(256, 1, 1).On(stream).Launch(
							logitsB, driver.DevicePtr(0), driver.DevicePtr(0), paramsB, scratchB, tokB, int32(vocab), pass, statB)
					})
					if err != nil {
						t.Fatalf("SampleRows %v pass=%d: %v", sh.Params, pass, err)
					}
					if lastSnap.Violations > 0 {
						break
					}
				}
				_ = logitsB.Close()
				_ = paramsB.Close()
				_ = scratchB.Close()
				_ = tokB.Close()
				_ = statB.Close()
				entries = append(entries, makeEntry("SampleRows", sh, lastSnap))
			}
			recordResult("SampleRows", cubin, 0, [3]int{256, 1, 1}, entries)
		})
	}

	rec.KernelsChecked = len(checked)
	outPath := receiptOutPath(t, "lib_nn_sanpatch_gate.json")
	if err := rec.WriteJSON(outPath); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	t.Logf("wrote lib/nn sanpatch gate receipt (%d/%d kernels checked; mxfp8gemm.cu excluded on non-tcgen05 %s): %s",
		rec.KernelsChecked, rec.KernelsTotal, arch, outPath)
}
