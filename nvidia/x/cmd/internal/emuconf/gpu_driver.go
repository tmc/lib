package emuconf

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// CompileCubin invokes nvcc to compile src directly to a native SASS cubin for
// the attached CUDA device (or CUDA_ARCH if set), avoiding PTX ISA JIT
// mismatches between newer nvcc toolkits and the host CUDA driver.
func CompileCubin(ctx context.Context, nvccPath, dir, name, src string, extraFlags []string) ([]byte, error) {
	sm, err := resolveCompileSM()
	if err != nil {
		return nil, err
	}
	return CompileCubinForSM(ctx, nvccPath, dir, name, src, sm, extraFlags)
}

// CompileCubinForSM invokes nvcc to compile src directly to a native SASS cubin
// targeting sm.
func CompileCubinForSM(ctx context.Context, nvccPath, dir, name, src string, sm cuda.SM, extraFlags []string) ([]byte, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	cuPath := filepath.Join(dir, name+".cu")
	cubinPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(cuPath, []byte(src), 0o644); err != nil {
		return nil, err
	}
	target := sm.ArchAccelerated()
	if sm.Suffix != "" {
		target = sm
	}
	args := []string{
		"-cubin",
		"-std=c++17",
		"-gencode", fmt.Sprintf("arch=%s,code=%s", target.Compute(), target.Target()),
	}
	args = append(args, extraFlags...)
	args = append(args, "-o", cubinPath, cuPath)

	cmd := exec.CommandContext(ctx, nvccPath, args...)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("nvcc %s (%v): %v\n%s", name, extraFlags, err, out)
	}
	return os.ReadFile(cubinPath)
}

func resolveCompileSM() (cuda.SM, error) {
	if raw := strings.TrimSpace(os.Getenv("CUDA_ARCH")); raw != "" {
		sm, err := cuda.ParseSM(raw)
		if err != nil {
			return cuda.SM{}, fmt.Errorf("CUDA_ARCH: %w", err)
		}
		return sm, nil
	}
	var sm cuda.SM
	err := withDeviceContext(func(dev driver.Device) error {
		maj, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
		if err != nil {
			return fmt.Errorf("query compute capability major: %w", err)
		}
		min, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
		if err != nil {
			return fmt.Errorf("query compute capability minor: %w", err)
		}
		sm = (cuda.SM{Major: int(maj), Minor: int(min)}).ArchAccelerated()
		return nil
	})
	if err != nil {
		return cuda.SM{}, fmt.Errorf("resolve compile target SM: %w", err)
	}
	return sm, nil
}

func withDeviceContext(fn func(dev driver.Device) error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := driver.Load(""); err != nil {
		return fmt.Errorf("driver.Load: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return fmt.Errorf("driver.Init: %w", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		return fmt.Errorf("driver.DeviceGet(0): %w", err)
	}
	ctx, err := driver.NewContext(dev, 0)
	if err != nil {
		return fmt.Errorf("driver.NewContext: %w", err)
	}
	defer ctx.Close()
	return fn(dev)
}

type devAllocList struct {
	ptrs []driver.DevicePtr
}

func (a *devAllocList) freeAll() {
	for i := len(a.ptrs) - 1; i >= 0; i-- {
		_ = a.ptrs[i].Free()
	}
	a.ptrs = nil
}

func (a *devAllocList) allocBytes(n uint) (driver.DevicePtr, error) {
	if n == 0 {
		n = 4
	}
	p, err := driver.MemAllocBytes(n)
	if err != nil {
		return 0, err
	}
	a.ptrs = append(a.ptrs, p)
	return p, nil
}

func (a *devAllocList) allocZero(n uint) (driver.DevicePtr, error) {
	p, err := a.allocBytes(n)
	if err != nil {
		return 0, err
	}
	if n > 0 {
		if err := p.MemsetD8(0, n); err != nil {
			return 0, err
		}
	}
	return p, nil
}

func allocUploadSlice[T any](a *devAllocList, s []T) (driver.DevicePtr, error) {
	var zero T
	nbytes := uint(len(s)) * uint(unsafe.Sizeof(zero))
	p, err := a.allocBytes(nbytes)
	if err != nil {
		return 0, err
	}
	if nbytes > 0 {
		if err := p.CopyFromHostPtr(unsafe.Pointer(unsafe.SliceData(s)), nbytes); err != nil {
			return 0, err
		}
	}
	return p, nil
}

func downloadSlice[T any](p driver.DevicePtr, n int) ([]T, error) {
	out := make([]T, n)
	if n == 0 {
		return out, nil
	}
	var zero T
	nbytes := uint(n) * uint(unsafe.Sizeof(zero))
	if err := p.CopyToHostPtr(unsafe.Pointer(unsafe.SliceData(out)), nbytes); err != nil {
		return nil, err
	}
	return out, nil
}

func divUp(n, d int) uint32 {
	if n <= 0 {
		return 1
	}
	return uint32((n + d - 1) / d)
}

// RunFamily1GB10 compiles Family1CUDASource for the attached device (or
// CUDA_ARCH) with extraFlags and runs all Family 1 instruction kernels over
// corpus via libcuda.
func RunFamily1GB10(ctx context.Context, nvccPath, dir string, extraFlags []string, corpus *Family1Corpus) (*Family1Output, error) {
	sm, err := resolveCompileSM()
	if err != nil {
		return nil, err
	}
	target := sm.ArchAccelerated()
	if sm.Suffix != "" {
		target = sm
	}
	hasCVTFP4 := devicetable.Ask(target.Target(), "cvt_f16x2_e2m1x2").Or(devicetable.AssumeAbsent)
	compileFlags := append([]string(nil), extraFlags...)
	if hasCVTFP4 {
		compileFlags = append(compileFlags, "-DEMUCONF_HAS_CVT_F16X2_E2M1X2=1")
	}
	cubin, err := CompileCubinForSM(ctx, nvccPath, dir, "family1", Family1CUDASource(), sm, compileFlags)
	if err != nil {
		return nil, err
	}
	out := &Family1Output{
		HasNarrowFloat: true,
		HasWarp:        true,
		HasBytePerm:    true,
		HasSincos:      true,
	}
	err = withDeviceContext(func(dev driver.Device) error {
		mod, err := driver.ModuleLoadData(cubin)
		if err != nil {
			return fmt.Errorf("ModuleLoadData: %w", err)
		}
		defer mod.Close()

		var al devAllocList
		defer al.freeAll()

		// 1. Ternary f32 ops
		{
			fn, err := mod.Function("f1_tri_ops")
			if err != nil {
				return err
			}
			n := len(corpus.F32TriA)
			dA, err := allocUploadSlice(&al, corpus.F32TriA)
			if err != nil {
				return err
			}
			dB, err := allocUploadSlice(&al, corpus.F32TriB)
			if err != nil {
				return err
			}
			dC, err := allocUploadSlice(&al, corpus.F32TriC)
			if err != nil {
				return err
			}
			dFma, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dPlain, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dAF, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			ni := int32(n)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dA), unsafe.Pointer(&dB), unsafe.Pointer(&dC), unsafe.Pointer(&ni),
				unsafe.Pointer(&dFma), unsafe.Pointer(&dPlain), unsafe.Pointer(&dAF),
			}
			if err := fn.LaunchKernel(driver.Dims(divUp(n, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_tri_ops: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.FmaF, err = downloadSlice[uint32](dFma, n); err != nil {
				return err
			}
			if out.PlainMad, err = downloadSlice[uint32](dPlain, n); err != nil {
				return err
			}
			if out.FaddFmulRN, err = downloadSlice[uint32](dAF, n); err != nil {
				return err
			}
		}

		// 2. Binary f32 ops
		{
			fn, err := mod.Function("f1_bin_ops")
			if err != nil {
				return err
			}
			n := len(corpus.F32BinA)
			dA, err := allocUploadSlice(&al, corpus.F32BinA)
			if err != nil {
				return err
			}
			dB, err := allocUploadSlice(&al, corpus.F32BinB)
			if err != nil {
				return err
			}
			dOuts := make([]driver.DevicePtr, 10)
			for i := range dOuts {
				if dOuts[i], err = al.allocZero(uint(n * 4)); err != nil {
					return err
				}
			}
			ni := int32(n)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dA), unsafe.Pointer(&dB), unsafe.Pointer(&ni),
				unsafe.Pointer(&dOuts[0]), unsafe.Pointer(&dOuts[1]), unsafe.Pointer(&dOuts[2]),
				unsafe.Pointer(&dOuts[3]), unsafe.Pointer(&dOuts[4]), unsafe.Pointer(&dOuts[5]),
				unsafe.Pointer(&dOuts[6]), unsafe.Pointer(&dOuts[7]), unsafe.Pointer(&dOuts[8]),
				unsafe.Pointer(&dOuts[9]),
			}
			if err := fn.LaunchKernel(driver.Dims(divUp(n, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_bin_ops: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			dsts := []*[]uint32{
				&out.FaddRN, &out.FmulRN, &out.FsubRN, &out.FdivRN, &out.FdivideF,
				&out.FminF, &out.FmaxF, &out.MinUnqual, &out.MaxUnqual, &out.Powf,
			}
			for i, dst := range dsts {
				if *dst, err = downloadSlice[uint32](dOuts[i], n); err != nil {
					return err
				}
			}
		}

		// 3. Unary f32 ops & conversions & transcendentals
		{
			fn, err := mod.Function("f1_unary_ops")
			if err != nil {
				return err
			}
			n := len(corpus.F32Unary)
			dX, err := allocUploadSlice(&al, corpus.F32Unary)
			if err != nil {
				return err
			}
			dRcp, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dSqrt, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dBF16, err := al.allocZero(uint(n * 2))
			if err != nil {
				return err
			}
			dF16, err := al.allocZero(uint(n * 2))
			if err != nil {
				return err
			}
			dE4M3, err := al.allocZero(uint(n))
			if err != nil {
				return err
			}
			dInt, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dTrans := make([]driver.DevicePtr, 8)
			for i := range dTrans {
				if dTrans[i], err = al.allocZero(uint(n * 4)); err != nil {
					return err
				}
			}
			ni := int32(n)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dX), unsafe.Pointer(&ni),
				unsafe.Pointer(&dRcp), unsafe.Pointer(&dSqrt),
				unsafe.Pointer(&dBF16), unsafe.Pointer(&dF16), unsafe.Pointer(&dE4M3), unsafe.Pointer(&dInt),
				unsafe.Pointer(&dTrans[0]), unsafe.Pointer(&dTrans[1]), unsafe.Pointer(&dTrans[2]),
				unsafe.Pointer(&dTrans[3]), unsafe.Pointer(&dTrans[4]), unsafe.Pointer(&dTrans[5]),
				unsafe.Pointer(&dTrans[6]), unsafe.Pointer(&dTrans[7]),
			}
			if err := fn.LaunchKernel(driver.Dims(divUp(n, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_unary_ops: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.FrcpRN, err = downloadSlice[uint32](dRcp, n); err != nil {
				return err
			}
			if out.FsqrtRN, err = downloadSlice[uint32](dSqrt, n); err != nil {
				return err
			}
			if out.CvtBF16RN, err = downloadSlice[uint16](dBF16, n); err != nil {
				return err
			}
			out.CvtBF16F2BF = append([]uint16(nil), out.CvtBF16RN...)
			if out.CvtF16ToF16, err = downloadSlice[uint16](dF16, n); err != nil {
				return err
			}
			if out.CvtE4M3ToE4M3, err = downloadSlice[uint8](dE4M3, n); err != nil {
				return err
			}
			if out.CvtIntRN, err = downloadSlice[int32](dInt, n); err != nil {
				return err
			}
			tDsts := []*[]uint32{&out.ExpF, &out.ExpfStd, &out.RsqrtF, &out.Sinf, &out.Cosf, &out.SincosS, &out.SincosC, &out.Logf}
			for i, dst := range tDsts {
				if *dst, err = downloadSlice[uint32](dTrans[i], n); err != nil {
					return err
				}
			}
		}

		// 4. Exhaustive narrow-float decode tables (65536 bf16, 65536 f16, 256 e4m3, 16 fp4)
		{
			fn, err := mod.Function("f1_narrow_tables")
			if err != nil {
				return err
			}
			dBF, err := al.allocZero(65536 * 4)
			if err != nil {
				return err
			}
			dF16, err := al.allocZero(65536 * 4)
			if err != nil {
				return err
			}
			dE4, err := al.allocZero(256 * 4)
			if err != nil {
				return err
			}
			dFP4, err := al.allocZero(16 * 4)
			if err != nil {
				return err
			}
			params := []unsafe.Pointer{
				unsafe.Pointer(&dBF), unsafe.Pointer(&dF16), unsafe.Pointer(&dE4), unsafe.Pointer(&dFP4),
			}
			if err := fn.LaunchKernel(driver.Dims(divUp(65536, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_narrow_tables: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.CvtBF16AllToF32, err = downloadSlice[uint32](dBF, 65536); err != nil {
				return err
			}
			if out.CvtF16AllToF32, err = downloadSlice[uint32](dF16, 65536); err != nil {
				return err
			}
			if out.CvtE4M3AllToF32, err = downloadSlice[uint32](dE4, 256); err != nil {
				return err
			}
			if hasCVTFP4 {
				if out.CvtFP4AllToF32, err = downloadSlice[uint32](dFP4, 16); err != nil {
					return err
				}
			}
		}

		// 5. Integer ops
		{
			fn, err := mod.Function("f1_int_ops")
			if err != nil {
				return err
			}
			n := len(corpus.IntA)
			dA, err := allocUploadSlice(&al, corpus.IntA)
			if err != nil {
				return err
			}
			dB, err := allocUploadSlice(&al, corpus.IntB)
			if err != nil {
				return err
			}
			dS, err := allocUploadSlice(&al, corpus.IntSel)
			if err != nil {
				return err
			}
			dP, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dBP, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			dAr, err := al.allocZero(uint(n * 4))
			if err != nil {
				return err
			}
			ni := int32(n)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dA), unsafe.Pointer(&dB), unsafe.Pointer(&dS), unsafe.Pointer(&ni),
				unsafe.Pointer(&dP), unsafe.Pointer(&dBP), unsafe.Pointer(&dAr),
			}
			if err := fn.LaunchKernel(driver.Dims(divUp(n, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_int_ops: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.Popc, err = downloadSlice[uint32](dP, n); err != nil {
				return err
			}
			if out.BytePerm, err = downloadSlice[uint32](dBP, n); err != nil {
				return err
			}
			if out.IntArith, err = downloadSlice[uint32](dAr, n); err != nil {
				return err
			}
		}

		// 6. Warp shfl + vote
		{
			fn, err := mod.Function("f1_shfl_vote")
			if err != nil {
				return err
			}
			nc := len(corpus.ShflCases)
			ntot := nc * 32
			dVals, err := allocUploadSlice(&al, corpus.ShflVals)
			if err != nil {
				return err
			}
			dCases, err := allocUploadSlice(&al, corpus.ShflCases)
			if err != nil {
				return err
			}
			dO := make([]driver.DevicePtr, 7)
			for i := range dO {
				if dO[i], err = al.allocZero(uint(ntot * 4)); err != nil {
					return err
				}
			}
			nci := int32(nc)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dVals), unsafe.Pointer(&dCases), unsafe.Pointer(&nci),
				unsafe.Pointer(&dO[0]), unsafe.Pointer(&dO[1]), unsafe.Pointer(&dO[2]),
				unsafe.Pointer(&dO[3]), unsafe.Pointer(&dO[4]), unsafe.Pointer(&dO[5]),
				unsafe.Pointer(&dO[6]),
			}
			if err := fn.LaunchKernel(driver.Dims(uint32(nc), 1, 1), driver.Dims(32, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_shfl_vote: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			sDsts := []*[]uint32{&out.ShflIdx, &out.ShflDown, &out.ShflUp, &out.ShflXor, &out.VoteBallot, &out.VoteAny, &out.VoteAll}
			for i, dst := range sDsts {
				if *dst, err = downloadSlice[uint32](dO[i], ntot); err != nil {
					return err
				}
			}
		}

		// 7. Single-op atomics + contended atomicAdd
		{
			fnS, err := mod.Function("f1_atomics_single")
			if err != nil {
				return err
			}
			nu, nf := len(corpus.AtomU32A), len(corpus.AtomF32A)
			dUA, err := allocUploadSlice(&al, corpus.AtomU32A)
			if err != nil {
				return err
			}
			dUB, err := allocUploadSlice(&al, corpus.AtomU32B)
			if err != nil {
				return err
			}
			dFA, err := allocUploadSlice(&al, corpus.AtomF32A)
			if err != nil {
				return err
			}
			dFB, err := allocUploadSlice(&al, corpus.AtomF32B)
			if err != nil {
				return err
			}
			dSU, err := al.allocZero(uint(nu * 4))
			if err != nil {
				return err
			}
			dSF, err := al.allocZero(uint(nf * 4))
			if err != nil {
				return err
			}
			dAO := make([]driver.DevicePtr, 8)
			for i := range 7 {
				if dAO[i], err = al.allocZero(uint(nu * 4)); err != nil {
					return err
				}
			}
			if dAO[7], err = al.allocZero(uint(nf * 4)); err != nil {
				return err
			}
			nui, nfi := int32(nu), int32(nf)
			params := []unsafe.Pointer{
				unsafe.Pointer(&dUA), unsafe.Pointer(&dUB), unsafe.Pointer(&nui),
				unsafe.Pointer(&dFA), unsafe.Pointer(&dFB), unsafe.Pointer(&nfi),
				unsafe.Pointer(&dSU), unsafe.Pointer(&dSF),
				unsafe.Pointer(&dAO[0]), unsafe.Pointer(&dAO[1]), unsafe.Pointer(&dAO[2]),
				unsafe.Pointer(&dAO[3]), unsafe.Pointer(&dAO[4]), unsafe.Pointer(&dAO[5]),
				unsafe.Pointer(&dAO[6]), unsafe.Pointer(&dAO[7]),
			}
			nMax := max(nu, nf)
			if err := fnS.LaunchKernel(driver.Dims(divUp(nMax, 256), 1, 1), driver.Dims(256, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f1_atomics_single: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			aDsts := []*[]uint32{
				&out.AtomAddU32, &out.AtomExchU32, &out.AtomCasU32,
				&out.AtomMinU32, &out.AtomMaxU32, &out.AtomOrU32, &out.AtomAndU32,
			}
			for i, dst := range aDsts {
				if *dst, err = downloadSlice[uint32](dAO[i], nu); err != nil {
					return err
				}
			}
			if out.AtomAddF32, err = downloadSlice[uint32](dAO[7], nf); err != nil {
				return err
			}

			fnC, err := mod.Function("f1_atomics_contend")
			if err != nil {
				return err
			}
			dCnt, err := al.allocZero(4)
			if err != nil {
				return err
			}
			iters := int32(64)
			cParams := []unsafe.Pointer{unsafe.Pointer(&dCnt), unsafe.Pointer(&iters)}
			if err := fnC.LaunchKernel(driver.Dims(4, 1, 1), driver.Dims(128, 1, 1), 0, 0, cParams); err != nil {
				return fmt.Errorf("f1_atomics_contend: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			got, err := downloadSlice[uint32](dCnt, 1)
			if err != nil {
				return err
			}
			out.AtomContendFinal = got[0]
			out.AtomContendExpected = 4 * 128 * 64
		}
		return nil
	})
	return out, err
}

// RunFamily2GB10 compiles and executes all 25 Family 2 litmus tests on GB10
// using cooperative multi-SM launches and inline PTX scope instructions.
func RunFamily2GB10(ctx context.Context, nvccPath, dir string, itersPerPair int) (map[string]LitmusRunResult, error) {
	cubin, err := CompileCubin(ctx, nvccPath, dir, "family2", Family2CUDASource(), nil)
	if err != nil {
		return nil, err
	}
	results := make(map[string]LitmusRunResult, len(LitmusCatalog))
	err = withDeviceContext(func(dev driver.Device) error {
		mod, err := driver.ModuleLoadData(cubin)
		if err != nil {
			return fmt.Errorf("ModuleLoadData: %w", err)
		}
		defer mod.Close()

		smCount, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
		if err != nil || smCount < 4 {
			smCount = 8
		}
		pairs := max(2, smCount/2)
		quads := max(1, smCount/4)

		fn2, err := mod.Function("f2_litmus_2cta")
		if err != nil {
			return err
		}
		fn4, err := mod.Function("f2_litmus_4cta")
		if err != nil {
			return err
		}
		fnSmem, err := mod.Function("f2_litmus_smem")
		if err != nil {
			return err
		}

		var al devAllocList
		defer al.freeAll()

		dMem2, err := al.allocZero(uint(pairs * 128 * 4))
		if err != nil {
			return err
		}
		dMem4, err := al.allocZero(uint(quads * 256 * 4))
		if err != nil {
			return err
		}
		dHist, err := al.allocZero(16 * 4)
		if err != nil {
			return err
		}

		run2 := func(id string, testNum int, decode func([]uint32) map[string]int64) error {
			if err := dHist.MemsetD8(0, 16*4); err != nil {
				return err
			}
			tid := int32(testNum)
			it := int32(itersPerPair)
			params := []unsafe.Pointer{
				unsafe.Pointer(&tid), unsafe.Pointer(&it), unsafe.Pointer(&dMem2), unsafe.Pointer(&dHist),
			}
			if err := fn2.LaunchCooperativeKernel(driver.Dims(uint32(pairs*2), 1, 1), driver.Dims(32, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("%s launch: %w", id, err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return fmt.Errorf("%s sync: %w", id, err)
			}
			h, err := downloadSlice[uint32](dHist, 16)
			if err != nil {
				return err
			}
			hist := decode(h)
			var tot int64
			for _, v := range hist {
				tot += v
			}
			results[id] = LitmusRunResult{ID: id, Trials: tot, Histogram: hist}
			return nil
		}

		dec2bit := func(h []uint32) map[string]int64 {
			m := map[string]int64{}
			names := [4]string{"00", "01", "10", "11"}
			for i, nm := range names {
				if h[i] > 0 {
					m[nm] = int64(h[i])
				}
			}
			return m
		}
		decCoPair := func(sep string) func([]uint32) map[string]int64 {
			return func(h []uint32) map[string]int64 {
				m := map[string]int64{}
				for i := range 16 {
					if h[i] > 0 {
						a, b := i/4, i%4
						m[fmt.Sprintf("%d%s%d", a, sep, b)] = int64(h[i])
					}
				}
				return m
			}
		}
		dec1Val := func(h []uint32) map[string]int64 {
			m := map[string]int64{}
			for i := range 4 {
				if h[i] > 0 {
					m[fmt.Sprintf("%d", i)] = int64(h[i])
				}
			}
			return m
		}
		decOkLost := func(h []uint32) map[string]int64 {
			m := map[string]int64{}
			if h[0] > 0 {
				m["ok"] = int64(h[0])
			}
			if h[1] > 0 {
				m["lost"] = int64(h[1])
			}
			return m
		}

		for num := 1; num <= 13; num++ {
			id := fmt.Sprintf("L%02d", num)
			if err := run2(id, num, dec2bit); err != nil {
				return err
			}
		}
		if err := run2("L16", 16, decCoPair("")); err != nil {
			return err
		}
		if err := run2("L17", 17, decCoPair("-")); err != nil {
			return err
		}
		if err := run2("L18", 18, decCoPair("-")); err != nil {
			return err
		}
		if err := run2("L19", 19, dec1Val); err != nil {
			return err
		}
		if err := run2("L20", 20, decOkLost); err != nil {
			return err
		}

		// 4-CTA tests: L14, L15 (IRIW), L21, L22, L23 (NormReset)
		run4 := func(id string, testNum int, decode func([]uint32) map[string]int64) error {
			if err := dHist.MemsetD8(0, 16*4); err != nil {
				return err
			}
			tid := int32(testNum)
			it := int32(itersPerPair)
			params := []unsafe.Pointer{
				unsafe.Pointer(&tid), unsafe.Pointer(&it), unsafe.Pointer(&dMem4), unsafe.Pointer(&dHist),
			}
			if err := fn4.LaunchCooperativeKernel(driver.Dims(uint32(quads*4), 1, 1), driver.Dims(32, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("%s launch: %w", id, err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return fmt.Errorf("%s sync: %w", id, err)
			}
			h, err := downloadSlice[uint32](dHist, 16)
			if err != nil {
				return err
			}
			hist := decode(h)
			var tot int64
			for _, v := range hist {
				tot += v
			}
			results[id] = LitmusRunResult{ID: id, Trials: tot, Histogram: hist}
			return nil
		}
		dec4bit := func(h []uint32) map[string]int64 {
			m := map[string]int64{}
			for i := range 16 {
				if h[i] > 0 {
					m[fmt.Sprintf("%04b", i)] = int64(h[i])
				}
			}
			return m
		}
		decCleanRaced := func(h []uint32) map[string]int64 {
			m := map[string]int64{}
			if h[0] > 0 {
				m["clean"] = int64(h[0])
			}
			if h[1] > 0 {
				m["raced"] = int64(h[1])
			}
			return m
		}
		if err := run4("L14", 14, dec4bit); err != nil {
			return err
		}
		if err := run4("L15", 15, dec4bit); err != nil {
			return err
		}
		if err := run4("L21", 21, decCleanRaced); err != nil {
			return err
		}
		if err := run4("L22", 22, decCleanRaced); err != nil {
			return err
		}
		if err := run4("L23", 23, decCleanRaced); err != nil {
			return err
		}

		// Intra-CTA shared-memory tests: L24 (sync), L25 (missing sync)
		for _, tc := range []struct {
			id   string
			sync int32
		}{{"L24", 1}, {"L25", 0}} {
			if err := dHist.MemsetD8(0, 16*4); err != nil {
				return err
			}
			ds := tc.sync
			it := int32(itersPerPair)
			params := []unsafe.Pointer{unsafe.Pointer(&ds), unsafe.Pointer(&it), unsafe.Pointer(&dHist)}
			if err := fnSmem.LaunchKernel(driver.Dims(uint32(smCount), 1, 1), driver.Dims(64, 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("%s launch: %w", tc.id, err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return fmt.Errorf("%s sync: %w", tc.id, err)
			}
			h, err := downloadSlice[uint32](dHist, 2)
			if err != nil {
				return err
			}
			hist := map[string]int64{}
			if h[0] > 0 {
				hist["fresh"] = int64(h[0])
			}
			if h[1] > 0 {
				hist["stale"] = int64(h[1])
			}
			results[tc.id] = LitmusRunResult{ID: tc.id, Trials: int64(h[0] + h[1]), Histogram: hist}
		}
		return nil
	})
	return results, err
}

// RunFamily3GB10 compiles and executes all 8 Family 3 whole-kernel fixtures on
// GB10 sm_121a with extraFlags.
func RunFamily3GB10(ctx context.Context, nvccPath, dir string, extraFlags []string, s *Family3Suite) (*Family3Output, error) {
	cubin, err := CompileCubin(ctx, nvccPath, dir, "family3", Family3CUDASource(), extraFlags)
	if err != nil {
		return nil, err
	}
	out := &Family3Output{HasWarpColl: true, HasNormInt: true, HasCvtPack: true}
	err = withDeviceContext(func(dev driver.Device) error {
		mod, err := driver.ModuleLoadData(cubin)
		if err != nil {
			return fmt.Errorf("ModuleLoadData: %w", err)
		}
		defer mod.Close()

		var al devAllocList
		defer al.freeAll()

		// 1. f3_dynrev
		{
			fn, err := mod.Function("f3_dynrev")
			if err != nil {
				return err
			}
			dIn, err := allocUploadSlice(&al, s.DynRevIn)
			if err != nil {
				return err
			}
			dOut, err := al.allocZero(uint(len(s.DynRevIn) * 4))
			if err != nil {
				return err
			}
			n := s.DynRevN
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dOut), unsafe.Pointer(&n)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.DynRevGrid), 1, 1), driver.Dims(uint32(s.DynRevBlock), 1, 1), uint32(s.DynRevBlock*4), 0, params); err != nil {
				return fmt.Errorf("f3_dynrev: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.DynRevOut, err = downloadSlice[uint32](dOut, int(s.DynRevN)); err != nil {
				return err
			}
		}
		// 2. f3_warpcoll
		{
			fn, err := mod.Function("f3_warpcoll")
			if err != nil {
				return err
			}
			nw := int((s.WarpGrid * s.WarpBlock) / 32)
			dIn, err := allocUploadSlice(&al, s.WarpIn)
			if err != nil {
				return err
			}
			dSum, err := al.allocZero(uint(nw * 4))
			if err != nil {
				return err
			}
			dBal, err := al.allocZero(uint(nw * 4))
			if err != nil {
				return err
			}
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dSum), unsafe.Pointer(&dBal)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.WarpGrid), 1, 1), driver.Dims(uint32(s.WarpBlock), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_warpcoll: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.WarpSumOut, err = downloadSlice[uint32](dSum, nw); err != nil {
				return err
			}
			if out.WarpBallotOut, err = downloadSlice[uint32](dBal, nw); err != nil {
				return err
			}
		}
		// 3. f3_atomic
		{
			fn, err := mod.Function("f3_atomic")
			if err != nil {
				return err
			}
			dK, err := allocUploadSlice(&al, s.AtomKeys)
			if err != nil {
				return err
			}
			dV, err := allocUploadSlice(&al, s.AtomVals)
			if err != nil {
				return err
			}
			dH, err := al.allocZero(uint(s.AtomBins * 4))
			if err != nil {
				return err
			}
			dM, err := al.allocZero(uint(s.AtomBins * 4))
			if err != nil {
				return err
			}
			n := int32(len(s.AtomKeys))
			params := []unsafe.Pointer{unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dH), unsafe.Pointer(&dM), unsafe.Pointer(&n)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.AtomGrid), 1, 1), driver.Dims(uint32(s.AtomBlock), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_atomic: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.AtomHistOut, err = downloadSlice[uint32](dH, int(s.AtomBins)); err != nil {
				return err
			}
			if out.AtomMaxOut, err = downloadSlice[uint32](dM, int(s.AtomBins)); err != nil {
				return err
			}
		}
		// 4. f3_norm_int (cooperative)
		{
			fn, err := mod.Function("f3_norm_int")
			if err != nil {
				return err
			}
			dIn, err := allocUploadSlice(&al, s.NormIntIn)
			if err != nil {
				return err
			}
			dOut, err := al.allocZero(uint(len(s.NormIntIn) * 4))
			if err != nil {
				return err
			}
			dSum, err := al.allocZero(4)
			if err != nil {
				return err
			}
			n := int32(len(s.NormIntIn))
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dOut), unsafe.Pointer(&dSum), unsafe.Pointer(&n)}
			if err := fn.LaunchCooperativeKernel(driver.Dims(uint32(s.NormIntGrid), 1, 1), driver.Dims(uint32(s.NormIntBlock), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_norm_int: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.NormIntOut, err = downloadSlice[int32](dOut, len(s.NormIntIn)); err != nil {
				return err
			}
		}
		// 5. f3_norm_fp32
		{
			fn, err := mod.Function("f3_norm_fp32")
			if err != nil {
				return err
			}
			dIn, err := allocUploadSlice(&al, s.NormFPIn)
			if err != nil {
				return err
			}
			dOut, err := al.allocZero(uint(len(s.NormFPIn) * 4))
			if err != nil {
				return err
			}
			eps := s.NormFPEps
			cols := s.NormFPCols
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dOut), unsafe.Pointer(&eps), unsafe.Pointer(&cols)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.NormFPRows), 1, 1), driver.Dims(uint32(s.NormFPCols), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_norm_fp32: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.NormFPOut, err = downloadSlice[uint32](dOut, len(s.NormFPIn)); err != nil {
				return err
			}
		}
		// 6. f3_cvt_pack
		{
			fn, err := mod.Function("f3_cvt_pack")
			if err != nil {
				return err
			}
			dIn, err := allocUploadSlice(&al, s.CvtIn)
			if err != nil {
				return err
			}
			dB, err := al.allocZero(uint(s.CvtN * 4))
			if err != nil {
				return err
			}
			dE, err := al.allocZero(uint(s.CvtN * 4))
			if err != nil {
				return err
			}
			n := s.CvtN
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dB), unsafe.Pointer(&dE), unsafe.Pointer(&n)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.CvtGrid), 1, 1), driver.Dims(uint32(s.CvtBlock), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_cvt_pack: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.CvtBF16Out, err = downloadSlice[uint32](dB, int(s.CvtN)); err != nil {
				return err
			}
			if out.CvtE4M3Out, err = downloadSlice[uint32](dE, int(s.CvtN)); err != nil {
				return err
			}
		}
		// 7. f3_rope
		{
			fn, err := mod.Function("f3_rope")
			if err != nil {
				return err
			}
			dIn, err := allocUploadSlice(&al, s.RopeIn)
			if err != nil {
				return err
			}
			dPos, err := allocUploadSlice(&al, s.RopePos)
			if err != nil {
				return err
			}
			dOut, err := al.allocZero(uint(len(s.RopeIn) * 4))
			if err != nil {
				return err
			}
			dim := s.RopeDim
			params := []unsafe.Pointer{unsafe.Pointer(&dIn), unsafe.Pointer(&dPos), unsafe.Pointer(&dOut), unsafe.Pointer(&dim)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.RopeRows), 1, 1), driver.Dims(uint32(s.RopeDim/2), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_rope: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.RopeOut, err = downloadSlice[uint32](dOut, len(s.RopeIn)); err != nil {
				return err
			}
		}
		// 8. f3_stencil
		{
			fn, err := mod.Function("f3_stencil")
			if err != nil {
				return err
			}
			dII, err := allocUploadSlice(&al, s.StencilIntIn)
			if err != nil {
				return err
			}
			dIF, err := allocUploadSlice(&al, s.StencilFPIn)
			if err != nil {
				return err
			}
			dOI, err := al.allocZero(uint(s.StencilN * 4))
			if err != nil {
				return err
			}
			dOF, err := al.allocZero(uint(s.StencilN * 4))
			if err != nil {
				return err
			}
			n := s.StencilN
			params := []unsafe.Pointer{unsafe.Pointer(&dII), unsafe.Pointer(&dIF), unsafe.Pointer(&dOI), unsafe.Pointer(&dOF), unsafe.Pointer(&n)}
			if err := fn.LaunchKernel(driver.Dims(uint32(s.StencilGrid), 1, 1), driver.Dims(uint32(s.StencilBlock), 1, 1), 0, 0, params); err != nil {
				return fmt.Errorf("f3_stencil: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if out.StencilIntOut, err = downloadSlice[int32](dOI, int(s.StencilN)); err != nil {
				return err
			}
			if out.StencilFPOut, err = downloadSlice[uint32](dOF, int(s.StencilN)); err != nil {
				return err
			}
		}
		return nil
	})
	return out, err
}

// QueryNvidiaSMIApps returns the trimmed output of nvidia-smi compute-apps query.
func QueryNvidiaSMIApps(ctx context.Context) string {
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "error: " + strings.TrimSpace(string(out))
	}
	s := strings.TrimSpace(string(out))
	if s == "" {
		return "none"
	}
	return s
}

// CaptureHostProvenance records the host OS/arch and C++ compiler banner.
func CaptureHostProvenance(ctx context.Context) HostProvenance {
	cxx, err := hostemu.Compiler()
	comp := cxx
	if err == nil {
		if out, err := exec.CommandContext(ctx, cxx, "--version").Output(); err == nil {
			lines := strings.Split(strings.TrimSpace(string(out)), "\n")
			if len(lines) > 0 {
				comp = strings.TrimSpace(lines[0])
			}
		}
	}
	return HostProvenance{
		OS:       runtime.GOOS,
		Arch:     runtime.GOARCH,
		Compiler: comp,
		Flags:    "-std=c++20 -O1 -w",
	}
}

// CaptureGPUProvenance queries live device/driver identity via nvidia-smi + driver.
func CaptureGPUProvenance(ctx context.Context, nvccPath, nvccVer, foreignApps, lockHolder string) *GPUProvenance {
	gp := &GPUProvenance{
		NVCCVersion: nvccVer,
		NVCCPath:    nvccPath,
		ForeignApps: foreignApps,
		LockHeldBy:  lockHolder,
	}
	if out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").Output(); err == nil {
		parts := strings.Split(strings.TrimSpace(string(out)), ",")
		if len(parts) >= 1 {
			gp.GPUName = strings.TrimSpace(parts[0])
		}
		if len(parts) >= 2 {
			gp.Driver = strings.TrimSpace(parts[1])
		}
	}
	_ = withDeviceContext(func(dev driver.Device) error {
		maj, err1 := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
		min, err2 := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
		if err1 == nil && err2 == nil {
			gp.SM = fmt.Sprintf("sm_%d%d", maj, min)
		}
		return nil
	})
	return gp
}

// CaptureHeaderHashes hashes cudahostemu.h, hazard.h (if present), and detsched.h (if present).
func CaptureHeaderHashes(detschedPath string) map[string]string {
	m := make(map[string]string)
	if h, err := HeaderSHA256(hostemu.Header); err == nil {
		m[hostemu.Header] = h
	}
	if h, err := HeaderSHA256(hostemu.UMMA); err == nil {
		m[hostemu.UMMA] = h
	}
	if p, err := filepath.Abs("../../../nn/hostemu/hazard.h"); err == nil {
		if h, err := FileSHA256(p); err == nil {
			m["hazard.h"] = h
		}
	}
	if detschedPath != "" {
		if h, err := FileSHA256(detschedPath); err == nil {
			m["detsched.h"] = h
		}
	}
	return m
}

// StampHeaderHashes records the exact runtime header SHA-256 on every row.
func StampHeaderHashes(rows []Row, headers map[string]string) {
	for i := range rows {
		switch rows[i].Runtime {
		case RuntimeHostemuThreads, RuntimeHostemuFibers:
			rows[i].HeaderSHA256 = headers[hostemu.Header]
		case RuntimeHostemuHazard:
			if h := headers["hazard.h"]; h != "" {
				rows[i].HeaderSHA256 = h
			} else {
				rows[i].HeaderSHA256 = headers[hostemu.Header]
			}
		case RuntimeDetsched:
			rows[i].HeaderSHA256 = headers["detsched.h"]
		}
	}
}

// ReferenceRows returns the cross-lane reference and known-gap rows mandated
// by the integrator (tcgen05-truth MMA deferral + clc.h grid-queue unsoundness).
func ReferenceRows(libCommit string) []Row {
	return []Row{
		{
			RowID:          "F1-MMA-REF",
			Family:         "1-inst",
			Operation:      "mma / wgmma / umma / tcgen05 (deferred to tcgen05-truth)",
			Runtime:        RuntimeHostemuThreads,
			Label:          LabelUntested,
			Verdict:        VerdictDeferredTCGen05,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "delegated to tcgen05-truth lane"},
			Notes:          fmt.Sprintf("not duplicated per brief; cite commit %s and DECISIONS.md:174 (GB300 predictions from mirror programs on umma.h)", libCommit),
		},
		{
			RowID:          "F2-CLC-GRID-GAP",
			Family:         "2-litmus",
			Operation:      "cluster launch control (clc.h queue vs grid CTA stealing)",
			Runtime:        RuntimeHostemuThreads,
			Label:          LabelTested,
			Verdict:        VerdictKnownGapUnsound,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "cited from kernel-equiv finding"},
			Notes:          fmt.Sprintf("DECISIONS.md:191 (commit %s): hostemu clc.h models a grid-independent queue while real CLC only steals not-yet-launched CTAs of the same grid; emulation passed tcgen05.CLCPersistentTileGEMM launching grid=ActiveCTAs, skipping 4092/4096 tiles on GB10", libCommit),
		},
	}
}

// CaptureGitHead returns the short/full commit SHA of the enclosing git repo.
func CaptureGitHead(ctx context.Context) string {
	out, err := exec.CommandContext(ctx, "git", "rev-parse", "HEAD").Output()
	if err != nil {
		return "unknown"
	}
	return strings.TrimSpace(string(out))
}

// AttachDetectionPower merges plant kill maps into rows by "rowID|runtime",
// marking any non-N/A row without a caught plant as Status="NONE" (not yet counted).
func AttachDetectionPower(rows []Row, kills map[string]DetectionPower) {
	for i := range rows {
		if rows[i].DetectionPower.Status == DetectionPowerNA || rows[i].Verdict == VerdictKnownGapUndeclared || rows[i].Verdict == VerdictDeferredTCGen05 {
			if rows[i].DetectionPower.Status == "" {
				rows[i].DetectionPower.Status = DetectionPowerNA
			}
			continue
		}
		if dp, ok := kills[rows[i].RowID+"|"+rows[i].Runtime]; ok {
			rows[i].DetectionPower = dp
			continue
		}
		if rows[i].DetectionPower.Status == "" {
			rows[i].DetectionPower = DetectionPower{Status: DetectionPowerNone, KillDetail: "no plant executed for row"}
		}
	}
}
