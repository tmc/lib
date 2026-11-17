package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// CUDAContextStats tracks OS-thread and CUDA context bind/unbind balance across native execution calls.
type CUDAContextStats struct {
	BoundCalls   int64 `json:"bound_calls"`
	UnboundCalls int64 `json:"unbound_calls"`
	ActiveDepth  int64 `json:"active_depth"`
}

var (
	cudaCtxBoundCalls   atomic.Int64
	cudaCtxUnboundCalls atomic.Int64
	cudaCtxActiveDepth  atomic.Int64
)

// CurrentCUDAContextStats returns a snapshot of CUDA context binding counters.
func CurrentCUDAContextStats() CUDAContextStats {
	return CUDAContextStats{
		BoundCalls:   cudaCtxBoundCalls.Load(),
		UnboundCalls: cudaCtxUnboundCalls.Load(),
		ActiveDepth:  cudaCtxActiveDepth.Load(),
	}
}

// WithBoundCUDAContext locks the current goroutine to its OS thread, binds ctx (when non-zero)
// via Context.PushCurrent (falling back to Context.SetCurrent), executes fn, restores the
// prior context on exit, and unlocks the OS thread.
func WithBoundCUDAContext(ctx driver.Context, fn func() error) (retErr error) {
	if fn == nil {
		return errors.New("mk: nil context callback")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	cudaCtxBoundCalls.Add(1)
	cudaCtxActiveDepth.Add(1)
	defer func() {
		cudaCtxActiveDepth.Add(-1)
		cudaCtxUnboundCalls.Add(1)
	}()

	pushed := false
	if ctx != 0 {
		if pushErr := ctx.PushCurrent(); pushErr == nil {
			pushed = true
		} else if setErr := ctx.SetCurrent(); setErr != nil {
			return fmt.Errorf("bind cuda context: %w", errors.Join(pushErr, setErr))
		}
	}
	defer func() {
		if pushed {
			popped, popErr := driver.CtxPopCurrent()
			if popErr != nil && popped == 0 {
				retErr = errors.Join(retErr, fmt.Errorf("pop cuda context: %w", popErr))
			} else if popErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("pop cuda context: %w", popErr))
			}
		}
	}()

	return fn()
}

// RepeatedTimingSummary summarizes multi-sample timing statistics and sign-test
// significance for a candidate kernel relative to a baseline kernel.
type RepeatedTimingSummary struct {
	Samples               int     `json:"samples"`
	MinUs                 float64 `json:"min_us"`
	MedianUs              float64 `json:"median_us"`
	MeanUs                float64 `json:"mean_us"`
	MaxUs                 float64 `json:"max_us"`
	IQRUs                 float64 `json:"iqr_us"`
	StdDevUs              float64 `json:"std_dev_us"`
	BaselineMedianUs      float64 `json:"baseline_median_us"`
	BaselineMeanUs        float64 `json:"baseline_mean_us"`
	BaselineIQRUs         float64 `json:"baseline_iqr_us"`
	SpeedupVsBaseline     float64 `json:"speedup_vs_baseline"`
	CandidateWins         int     `json:"candidate_wins"`
	SignTestPValue        float64 `json:"sign_test_p_value"`
	IsStatisticallyFaster bool    `json:"is_statistically_faster"`
}

func sortedQuantile(sorted []float64, q float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 || q <= 0 {
		return sorted[0]
	}
	if q >= 1 {
		return sorted[n-1]
	}
	pos := q * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi || hi >= n {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1.0-frac) + sorted[hi]*frac
}

func oneSidedSignTestPValue(wins, n int) float64 {
	if n <= 0 || wins <= 0 {
		return 1.0
	}
	if wins > n {
		wins = n
	}
	// Compute sum_{k=wins..n} C(n, k) * 0.5^n
	total := 0.0
	for k := wins; k <= n; k++ {
		logComb := 0.0
		for i := 1; i <= k; i++ {
			logComb += math.Log(float64(n-k+i)) - math.Log(float64(i))
		}
		total += math.Exp(logComb - float64(n)*math.Ln2)
	}
	if total > 1.0 {
		total = 1.0
	}
	return total
}

// ComputeRepeatedTimingSummary computes descriptive statistics, baseline speedup,
// pairwise win counts, and a one-sided binomial sign-test p-value across repeated timing samples.
func ComputeRepeatedTimingSummary(candidateSamplesUs, baselineSamplesUs []float64) RepeatedTimingSummary {
	planSum, err := cudaplan.SummarizeRepeatedTimings(baselineSamplesUs, candidateSamplesUs)
	if err != nil {
		return RepeatedTimingSummary{
			SignTestPValue: 1.0,
		}
	}

	out := RepeatedTimingSummary{
		Samples:           planSum.Samples,
		MinUs:             planSum.MinUs,
		MedianUs:          planSum.MedianUs,
		MeanUs:            planSum.MeanUs,
		MaxUs:             planSum.MaxUs,
		IQRUs:             planSum.IQRUs,
		StdDevUs:          planSum.StdDevUs,
		BaselineMedianUs:  planSum.BaselineMedianUs,
		SpeedupVsBaseline: planSum.SpeedupVsBaseline,
		CandidateWins:     planSum.BaselineWinCount,
		SignTestPValue:    1.0,
	}

	if len(baselineSamplesUs) == 0 {
		return out
	}

	baseSorted := slices.Clone(baselineSamplesUs)
	slices.Sort(baseSorted)
	var baseSum float64
	for _, v := range baseSorted {
		baseSum += v
	}
	out.BaselineMeanUs = baseSum / float64(len(baseSorted))
	out.BaselineIQRUs = sortedQuantile(baseSorted, 0.75) - sortedQuantile(baseSorted, 0.25)
	out.SignTestPValue = oneSidedSignTestPValue(out.CandidateWins, out.Samples)
	out.IsStatisticallyFaster = out.Samples >= 3 &&
		out.MedianUs < out.BaselineMedianUs &&
		out.MeanUs < out.BaselineMeanUs &&
		out.CandidateWins > out.Samples/2
	return out
}

var (
	// ErrNativeGateRequired is returned when a native GPU execution path is
	// invoked without the required gate environment variable or CLI flag.
	ErrNativeGateRequired = errors.New("native gpu execution gate not enabled")

	// ErrGPULockRequired is returned when native GPU execution is requested
	// outside a gpu-lock session.
	ErrGPULockRequired = errors.New("inherited gpu lock required for native gpu execution: run under gpu-lock")
)

// RequireMKNativeLock validates that gateVar is "1" and that an inherited GPU
// lock is held via cudalock.Inherited(getenv) (unless GPU_LOCK_DISABLED != "").
// It fails loudly and never substitutes host simulation.
func RequireMKNativeLock(getenv func(string) string, gateVar string) error {
	if getenv == nil {
		return errors.New("mk: nil environment lookup")
	}
	if getenv(gateVar) != "1" {
		return fmt.Errorf("mk: native gate %s is closed (%w): %w", gateVar, ErrNativeGateRequired, ErrHardwarePending)
	}
	if getenv("GPU_LOCK_DISABLED") != "" {
		return nil
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("mk: native gate %s open without inherited gpu lock (%w): %w", gateVar, ErrGPULockRequired, err)
	}
	return nil
}

func requireMKNativeLock(getenv func(string) string, gateVar string) error {
	return RequireMKNativeLock(getenv, gateVar)
}

// RequireGPULockForNativeCLI verifies that an inherited GPU lock is held when a
// production CLI subcommand (-native) requests live GPU compilation and execution.
func RequireGPULockForNativeCLI(getenv func(string) string) error {
	if getenv == nil {
		return errors.New("mk: nil environment lookup")
	}
	if getenv("GPU_LOCK_DISABLED") != "" {
		return nil
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("mk: -native requires running under gpu-lock (%w): %w", ErrGPULockRequired, err)
	}
	return nil
}

// ResolveToolkitNVCC locates the CUDA toolkit nvcc binary in PATH or standard
// toolkit directories (/usr/local/cuda/bin/nvcc).
func ResolveToolkitNVCC() (string, error) {
	for _, candidate := range []string{
		"/usr/local/cuda/bin/nvcc",
		"/opt/cuda/bin/nvcc",
		"/usr/local/cuda-13.0/bin/nvcc",
		"/usr/local/cuda-12.8/bin/nvcc",
	} {
		if info, statErr := os.Stat(candidate); statErr == nil && !info.IsDir() {
			return candidate, nil
		}
	}
	return exec.LookPath("nvcc")
}

func resolveToolkitNVCC() (string, error) {
	return ResolveToolkitNVCC()
}

// ParseSMArchMajorMinor extracts (major, minor) compute capability integers from
// a target architecture string such as "sm_90a", "sm_103a", or "sm_121a".
func ParseSMArchMajorMinor(arch string) (int, int, error) {
	trimmed := strings.TrimSpace(strings.ToLower(arch))
	trimmed = strings.TrimPrefix(trimmed, "sm_")
	trimmed = strings.TrimSuffix(trimmed, "a")
	if len(trimmed) < 2 {
		return 0, 0, fmt.Errorf("parse sm arch %q: invalid format", arch)
	}
	minorStr := trimmed[len(trimmed)-1:]
	majorStr := trimmed[:len(trimmed)-1]
	maj, err := strconv.Atoi(majorStr)
	if err != nil {
		return 0, 0, fmt.Errorf("parse sm arch %q major: %w", arch, err)
	}
	min, err := strconv.Atoi(minorStr)
	if err != nil {
		return 0, 0, fmt.Errorf("parse sm arch %q minor: %w", arch, err)
	}
	return maj, min, nil
}

// DriverDeviceBackend implements DeviceBufferBackend using live CUDA driver API
// allocations, async host/device copies, and stream-captured CUgraphExec handles.
type DriverDeviceBackend struct{}

type driverDeviceBackend = DriverDeviceBackend

// AllocInt32 allocates n int32 elements in GPU device memory.
func (DriverDeviceBackend) AllocInt32(n int) (uint64, error) {
	ptr, err := driver.MemAlloc[int32](n)
	return uint64(ptr), err
}

// MemsetD32 sets n 32-bit words at ptr to val.
func (DriverDeviceBackend) MemsetD32(ptr uint64, val uint32, n uint) error {
	return driver.DevicePtr(ptr).MemsetD32(val, n)
}

// CopyFromHostInt32 copies src from host memory to device pointer ptr.
func (DriverDeviceBackend) CopyFromHostInt32(ptr uint64, src []int32, stream uintptr, async bool) error {
	dptr := driver.DevicePtr(ptr)
	if async && stream != 0 {
		return dptr.CopyFromHostAsync(src, driver.Stream(stream))
	}
	return dptr.CopyFromHost(src)
}

// CopyToHostInt32 copies dst from device pointer ptr to host memory.
func (DriverDeviceBackend) CopyToHostInt32(ptr uint64, dst []int32, stream uintptr, async bool) error {
	dptr := driver.DevicePtr(ptr)
	if async && stream != 0 {
		return dptr.CopyToHostAsync(dst, driver.Stream(stream))
	}
	return dptr.CopyToHost(dst)
}

// SynchronizeStream synchronizes the specified CUDA stream.
func (DriverDeviceBackend) SynchronizeStream(stream uintptr) error {
	return driver.Stream(stream).Synchronize()
}

// FreePtr frees the CUDA device allocation at ptr.
func (DriverDeviceBackend) FreePtr(ptr uint64) error {
	return driver.DevicePtr(ptr).Free()
}

// BeginStreamCapture begins global stream capture on stream.
func (DriverDeviceBackend) BeginStreamCapture(stream uintptr) error {
	return driver.Stream(stream).BeginCapture(driver.StreamCaptureModeGlobal)
}

// EndStreamCapture ends stream capture and returns the captured CUgraph handle and node count.
func (DriverDeviceBackend) EndStreamCapture(stream uintptr) (uintptr, int, error) {
	g, err := driver.Stream(stream).EndCapture()
	if err != nil {
		return 0, 0, err
	}
	nodes, err := g.Nodes()
	if err != nil {
		destroyErr := g.Destroy()
		return 0, 0, errors.Join(err, destroyErr)
	}
	return uintptr(g), len(nodes), nil
}

// InstantiateGraph instantiates an executable CUgraphExec from a captured CUgraph.
func (DriverDeviceBackend) InstantiateGraph(graph uintptr) (uintptr, error) {
	ge, err := driver.Graph(graph).Instantiate(0)
	return uintptr(ge), err
}

// LaunchGraphExec launches an instantiated CUgraphExec on stream.
func (DriverDeviceBackend) LaunchGraphExec(graphExec uintptr, stream uintptr) error {
	return driver.GraphExec(graphExec).Launch(driver.Stream(stream))
}

// CloseGraphExec destroys an instantiated CUgraphExec handle.
func (DriverDeviceBackend) CloseGraphExec(graphExec uintptr) error {
	ge := driver.GraphExec(graphExec)
	return ge.Close()
}

// DestroyGraph destroys a captured CUgraph handle.
func (DriverDeviceBackend) DestroyGraph(graph uintptr) error {
	return driver.Graph(graph).Destroy()
}

// CompiledModuleCleaner closes a compiled module if it implements io.Closer.
type CompiledModuleCleaner struct{}

type compiledModuleCleaner = CompiledModuleCleaner

// Close closes v if it implements io.Closer.
func (CompiledModuleCleaner) Close(v any) error {
	if c, ok := v.(io.Closer); ok && c != nil {
		return c.Close()
	}
	return nil
}

// ExtractCompiledModuleBytes returns the loadable CUBIN or PTX byte image from a compiled module.
func ExtractCompiledModuleBytes(cm interface {
	CUBIN() []byte
	PTX() string
}) ([]byte, error) {
	if cubin := cm.CUBIN(); len(cubin) > 0 {
		return cubin, nil
	}
	ptx := cm.PTX()
	if ptx == "" {
		return nil, errors.New("compiled module contains neither CUBIN nor PTX")
	}
	return []byte(ptx), nil
}

func extractCompiledModuleBytes(cm interface {
	CUBIN() []byte
	PTX() string
}) ([]byte, error) {
	return ExtractCompiledModuleBytes(cm)
}

func compilePTXViaNVRTC(cudaSrc string, maj, min int) (ptx string, retErr error) {
	var modCleaner CompiledModuleCleaner
	cm, compileErr := cudatest.CompileSource(cudaSrc, maj, min)
	if compileErr != nil {
		return "", ReleaseErrorCloser(compileErr)
	}
	defer func() {
		if closeErr := modCleaner.Close(cm); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close compiled module: %w", closeErr))
		}
	}()
	if p := cm.PTX(); strings.TrimSpace(p) != "" {
		return p, nil
	}
	img, err := ExtractCompiledModuleBytes(cm)
	if err != nil {
		return "", err
	}
	return string(img), nil
}

// CompileCUDASourceToPTXNative compiles CUDA C++ source to real PTX using either
// NVRTC (via cudatest.CompileSource) or the CUDA toolkit nvcc compiler.
// It fails clearly if native compilation is unavailable and never substitutes simulated PTX.
func CompileCUDASourceToPTXNative(cudaSrc, arch string) (ptx string, provenance string, retErr error) {
	maj, min, err := ParseSMArchMajorMinor(arch)
	if err != nil {
		return "", "", err
	}

	nvrtcPTX, compileErr := compilePTXViaNVRTC(cudaSrc, maj, min)
	if compileErr == nil && strings.TrimSpace(nvrtcPTX) != "" {
		return nvrtcPTX, fmt.Sprintf("nvrtc(sm_%d%d)", maj, min), nil
	}

	nvccPath, nvccErr := ResolveToolkitNVCC()
	if nvccErr != nil {
		return "", "", fmt.Errorf("native cuda compilation failed for %s: nvrtc: %v; nvcc: %w (%w)",
			arch, compileErr, nvccErr, ErrHardwarePending)
	}

	tmpDir, err := os.MkdirTemp("", "mk-native-nvcc-*")
	if err != nil {
		return "", "", fmt.Errorf("native cuda compilation temp dir: %w", err)
	}
	defer func() {
		if rmErr := os.RemoveAll(tmpDir); rmErr != nil {
			retErr = errors.Join(retErr, rmErr)
		}
	}()

	cuPath := filepath.Join(tmpDir, "kernel.cu")
	ptxPath := filepath.Join(tmpDir, "kernel.ptx")
	if err := os.WriteFile(cuPath, []byte(cudaSrc), 0o600); err != nil {
		return "", "", fmt.Errorf("write temp kernel.cu: %w", err)
	}

	nvccArch := fmt.Sprintf("sm_%d%d", maj, min)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, cmdErr := exec.CommandContext(ctx, nvccPath, "--ptx", "-arch="+nvccArch, cuPath, "-o", ptxPath).CombinedOutput()
	if cmdErr != nil {
		return "", "", fmt.Errorf("nvcc --ptx -arch=%s failed: %w\n%s", nvccArch, cmdErr, string(out))
	}
	ptxBytes, err := os.ReadFile(ptxPath)
	if err != nil {
		return "", "", fmt.Errorf("read compiled ptx: %w", err)
	}
	return string(ptxBytes), fmt.Sprintf("nvcc(%s, %s)", nvccPath, nvccArch), nil
}

// NewNativeCandidatePTXCompiler returns a CandidatePTXCompiler backed by live
// NVRTC / NVCC compilation for the target architecture.
func NewNativeCandidatePTXCompiler() CandidatePTXCompiler {
	return func(cand *SearchCandidate, cudaSrc string, arch string) (string, error) {
		ptx, _, err := CompileCUDASourceToPTXNative(cudaSrc, arch)
		return ptx, err
	}
}

// LaunchGemvBF16Vec8 launches mk_gemv_bf16_vec8 on stream.
func LaunchGemvBF16Vec8(fn driver.Function, stream driver.Stream, dW, dX, dY driver.DevicePtr, nRows, kCols int32, dFault driver.DevicePtr) error {
	wArg := dW
	xArg := dX
	yArg := dY
	nArg := nRows
	kArg := kCols
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&yArg),
		unsafe.Pointer(&nArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(nRows), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchFusedGateUpSwiGLUBF16 launches mk_fused_gate_up_swiglu_bf16 on stream.
func LaunchFusedGateUpSwiGLUBF16(fn driver.Function, stream driver.Stream, dWGate, dWUp, dX, dY driver.DevicePtr, interDim, kCols int32, dFault driver.DevicePtr) error {
	wgArg := dWGate
	wuArg := dWUp
	xArg := dX
	yArg := dY
	interArg := interDim
	kArg := kCols
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wgArg),
		unsafe.Pointer(&wuArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&yArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(interDim), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchFlashDecodeTiled launches mk_flash_decode_tiled on stream.
func LaunchFlashDecodeTiled(fn driver.Function, stream driver.Stream, dQ, dKCache, dVCache, dOut driver.DevicePtr, batchSize, seqLen, maxSeqLen, windowSize, numQHeads, numKVHeads, headDim int32, smScale float32, dFault driver.DevicePtr) error {
	qArg := dQ
	kArg := dKCache
	vArg := dVCache
	outArg := dOut
	seqArg := seqLen
	maxSeqArg := maxSeqLen
	winArg := windowSize
	qHeadsArg := numQHeads
	kvHeadsArg := numKVHeads
	hdArg := headDim
	scaleArg := smScale
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&qArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&vArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&seqArg),
		unsafe.Pointer(&maxSeqArg),
		unsafe.Pointer(&winArg),
		unsafe.Pointer(&qHeadsArg),
		unsafe.Pointer(&kvHeadsArg),
		unsafe.Pointer(&hdArg),
		unsafe.Pointer(&scaleArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(numQHeads), Y: uint32(batchSize), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchSpecVerifyAccept launches mk_spec_verify_accept on stream.
func LaunchSpecVerifyAccept(fn driver.Function, stream driver.Stream, dTargetLogits, dDraftTokens, dVerifyArgmax, dCommittedTokens, dAcceptedCount, dBonusToken, dSelectedTapRow, dCommittedPosIO driver.DevicePtr, draftK, vocabSize int32, dFault driver.DevicePtr) error {
	logitsArg := dTargetLogits
	draftArg := dDraftTokens
	argmaxArg := dVerifyArgmax
	committedArg := dCommittedTokens
	accArg := dAcceptedCount
	bonusArg := dBonusToken
	tapArg := dSelectedTapRow
	posArg := dCommittedPosIO
	kArg := draftK
	vArg := vocabSize
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&logitsArg),
		unsafe.Pointer(&draftArg),
		unsafe.Pointer(&argmaxArg),
		unsafe.Pointer(&committedArg),
		unsafe.Pointer(&accArg),
		unsafe.Pointer(&bonusArg),
		unsafe.Pointer(&tapArg),
		unsafe.Pointer(&posArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&vArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 256, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchQuantizeActMXFP8Block32 launches mk_quantize_act_mxfp8_block32 on stream.
func LaunchQuantizeActMXFP8Block32(
	fn driver.Function,
	stream driver.Stream,
	dXIn, dActFP8, dActScaleE8M0 driver.DevicePtr,
	mRows, kCols, inRowStride, valRowStride, scaleRowStride, roundingMode int32,
	dFault driver.DevicePtr,
) error {
	xArg := dXIn
	fp8Arg := dActFP8
	scArg := dActScaleE8M0
	mArg := mRows
	kArg := kCols
	inStrArg := inRowStride
	valStrArg := valRowStride
	scStrArg := scaleRowStride
	rndArg := roundingMode
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&fp8Arg),
		unsafe.Pointer(&scArg),
		unsafe.Pointer(&mArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&inStrArg),
		unsafe.Pointer(&valStrArg),
		unsafe.Pointer(&scStrArg),
		unsafe.Pointer(&rndArg),
		unsafe.Pointer(&fArg),
	}
	numBlocks32 := (kCols + 31) / 32
	gridX := uint32((numBlocks32 + 3) / 4)
	if gridX == 0 {
		gridX = 1
	}
	return fn.LaunchKernel(
		driver.Dim3{X: gridX, Y: uint32(mRows), Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchGroupedSharedQKVBF16 launches mk_grouped_shared_qkv_bf16 on stream.
func LaunchGroupedSharedQKVBF16(
	fn driver.Function,
	stream driver.Stream,
	dX, dRMSWeight, dWQ, dWK, dWV, dQOut, dKOut, dVOut driver.DevicePtr,
	mRows, qDim, kvDim, kCols int32,
	rmsEps float32,
	dFault driver.DevicePtr,
) error {
	xArg := dX
	rmsArg := dRMSWeight
	wqArg := dWQ
	wkArg := dWK
	wvArg := dWV
	qoArg := dQOut
	koArg := dKOut
	voArg := dVOut
	mArg := mRows
	qdArg := qDim
	kvdArg := kvDim
	kArg := kCols
	epsArg := rmsEps
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&rmsArg),
		unsafe.Pointer(&wqArg),
		unsafe.Pointer(&wkArg),
		unsafe.Pointer(&wvArg),
		unsafe.Pointer(&qoArg),
		unsafe.Pointer(&koArg),
		unsafe.Pointer(&voArg),
		unsafe.Pointer(&mArg),
		unsafe.Pointer(&qdArg),
		unsafe.Pointer(&kvdArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&epsArg),
		unsafe.Pointer(&fArg),
	}
	totalOut := uint32(qDim + 2*kvDim)
	return fn.LaunchKernel(
		driver.Dim3{X: totalOut, Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchGroupedSharedGateUpSwiGLUBF16 launches mk_grouped_shared_gate_up_swiglu_bf16 on stream.
func LaunchGroupedSharedGateUpSwiGLUBF16(
	fn driver.Function,
	stream driver.Stream,
	dX, dRMSWeight, dWGate, dWUp, dYOut driver.DevicePtr,
	mRows, interDim, kCols int32,
	rmsEps float32,
	dFault driver.DevicePtr,
) error {
	xArg := dX
	rmsArg := dRMSWeight
	wgArg := dWGate
	wuArg := dWUp
	yArg := dYOut
	mArg := mRows
	interArg := interDim
	kArg := kCols
	epsArg := rmsEps
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&rmsArg),
		unsafe.Pointer(&wgArg),
		unsafe.Pointer(&wuArg),
		unsafe.Pointer(&yArg),
		unsafe.Pointer(&mArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&epsArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(interDim), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchGroupedSharedGateUpSwiGLUMXFP8 launches mk_grouped_shared_gate_up_swiglu_mxfp8 on stream.
func LaunchGroupedSharedGateUpSwiGLUMXFP8(
	fn driver.Function,
	stream driver.Stream,
	dXFP8, dXScaleE8M0, dWGateFP8, dWGateScaleE8M0, dWUpFP8, dWUpScaleE8M0, dYOut driver.DevicePtr,
	mRows, interDim, kCols, xValStride, xScaleStride int32,
	dFault driver.DevicePtr,
) error {
	xfArg := dXFP8
	xsArg := dXScaleE8M0
	wgfArg := dWGateFP8
	wgsArg := dWGateScaleE8M0
	wufArg := dWUpFP8
	wusArg := dWUpScaleE8M0
	yArg := dYOut
	mArg := mRows
	interArg := interDim
	kArg := kCols
	xvStrArg := xValStride
	xsStrArg := xScaleStride
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&xfArg),
		unsafe.Pointer(&xsArg),
		unsafe.Pointer(&wgfArg),
		unsafe.Pointer(&wgsArg),
		unsafe.Pointer(&wufArg),
		unsafe.Pointer(&wusArg),
		unsafe.Pointer(&yArg),
		unsafe.Pointer(&mArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&xvStrArg),
		unsafe.Pointer(&xsStrArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(interDim), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchMoEBuildCompactWorklist launches mk_moe_build_compact_worklist on stream.
func LaunchMoEBuildCompactWorklist(
	fn driver.Function,
	stream driver.Stream,
	dCounts, dOffsets, dActiveIDs, dActiveCount, dWorklist, dNumWorkItems driver.DevicePtr,
	numExperts, nDim, tileM, tileN, maxWorkItems int32,
	dFault driver.DevicePtr,
) error {
	cntArg := dCounts
	offArg := dOffsets
	actIDArg := dActiveIDs
	actCntArg := dActiveCount
	wlArg := dWorklist
	numWArg := dNumWorkItems
	expArg := numExperts
	nArg := nDim
	tmArg := tileM
	tnArg := tileN
	maxWArg := maxWorkItems
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&cntArg),
		unsafe.Pointer(&offArg),
		unsafe.Pointer(&actIDArg),
		unsafe.Pointer(&actCntArg),
		unsafe.Pointer(&wlArg),
		unsafe.Pointer(&numWArg),
		unsafe.Pointer(&expArg),
		unsafe.Pointer(&nArg),
		unsafe.Pointer(&tmArg),
		unsafe.Pointer(&tnArg),
		unsafe.Pointer(&maxWArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: 1, Y: 1, Z: 1},
		driver.Dim3{X: 32, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchGroupedMoEBalancedBF16 launches mk_grouped_moe_balanced_bf16 on stream.
func LaunchGroupedMoEBalancedBF16(
	fn driver.Function,
	stream driver.Stream,
	dTokensIn, dExpertWeights, dRoutingWeights, dTokensOut, dWorklist, dNumWorkItems driver.DevicePtr,
	fallbackNumWorkItems, nDim, kDim, gridCTAs int32,
	dFault driver.DevicePtr,
) error {
	inArg := dTokensIn
	wArg := dExpertWeights
	rwArg := dRoutingWeights
	outArg := dTokensOut
	wlArg := dWorklist
	numWArg := dNumWorkItems
	fbArg := fallbackNumWorkItems
	nArg := nDim
	kArg := kDim
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&inArg),
		unsafe.Pointer(&wArg),
		unsafe.Pointer(&rwArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&wlArg),
		unsafe.Pointer(&numWArg),
		unsafe.Pointer(&fbArg),
		unsafe.Pointer(&nArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&fArg),
	}
	if gridCTAs <= 0 {
		gridCTAs = 1
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(gridCTAs), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchProjTopKEpilogueBF16 launches mk_proj_topk_epilogue_bf16 on stream.
func LaunchProjTopKEpilogueBF16(
	fn driver.Function,
	stream driver.Stream,
	dWVocab, dX, dOutTopKIDs, dOutTopKVals driver.DevicePtr,
	mRows, vocabSize, kCols, topK int32,
	dFault driver.DevicePtr,
) error {
	wArg := dWVocab
	xArg := dX
	idArg := dOutTopKIDs
	valArg := dOutTopKVals
	mArg := mRows
	vArg := vocabSize
	kArg := kCols
	tkArg := topK
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&idArg),
		unsafe.Pointer(&valArg),
		unsafe.Pointer(&mArg),
		unsafe.Pointer(&vArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&tkArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(mRows), Y: 1, Z: 1},
		driver.Dim3{X: 128, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

// LaunchCandidateProjKernel launches a search candidate's unfused projection kernel.
func LaunchCandidateProjKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dW, dNormX, dOut driver.DevicePtr,
	interDim, kCols int32,
	dFault driver.DevicePtr,
) error {
	wArg := dW
	xArg := dNormX
	outArg := dOut
	interArg := interDim
	kArg := kCols
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: geom.GridX, Y: geom.GridY, Z: geom.GridZ},
		driver.Dim3{X: geom.BlockX, Y: geom.BlockY, Z: geom.BlockZ},
		geom.DynamicSMEMBytes,
		stream,
		params,
	)
}

func launchCandidateProjKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dW, dNormX, dOut driver.DevicePtr,
	interDim, kCols int32,
	dFault driver.DevicePtr,
) error {
	return LaunchCandidateProjKernel(fn, geom, stream, dW, dNormX, dOut, interDim, kCols, dFault)
}

// LaunchCandidateSwiGLUMulKernel launches a search candidate's elementwise SwiGLU kernel.
func LaunchCandidateSwiGLUMulKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dGate, dUp, dOut driver.DevicePtr,
	interDim int32,
	dFault driver.DevicePtr,
) error {
	gArg := dGate
	uArg := dUp
	outArg := dOut
	interArg := interDim
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&gArg),
		unsafe.Pointer(&uArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: geom.GridX, Y: geom.GridY, Z: geom.GridZ},
		driver.Dim3{X: geom.BlockX, Y: geom.BlockY, Z: geom.BlockZ},
		geom.DynamicSMEMBytes,
		stream,
		params,
	)
}

func launchCandidateSwiGLUMulKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dGate, dUp, dOut driver.DevicePtr,
	interDim int32,
	dFault driver.DevicePtr,
) error {
	return LaunchCandidateSwiGLUMulKernel(fn, geom, stream, dGate, dUp, dOut, interDim, dFault)
}

// LaunchCandidateFusedGateUpSwiGLUKernel launches a search candidate's fused Gate+Up+SwiGLU kernel.
func LaunchCandidateFusedGateUpSwiGLUKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dWGate, dWUp, dNormX, dOut driver.DevicePtr,
	interDim, kCols int32,
	dFault driver.DevicePtr,
) error {
	wgArg := dWGate
	wuArg := dWUp
	xArg := dNormX
	outArg := dOut
	interArg := interDim
	kArg := kCols
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wgArg),
		unsafe.Pointer(&wuArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: geom.GridX, Y: geom.GridY, Z: geom.GridZ},
		driver.Dim3{X: geom.BlockX, Y: geom.BlockY, Z: geom.BlockZ},
		geom.DynamicSMEMBytes,
		stream,
		params,
	)
}

func launchCandidateFusedGateUpSwiGLUKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dWGate, dWUp, dNormX, dOut driver.DevicePtr,
	interDim, kCols int32,
	dFault driver.DevicePtr,
) error {
	return LaunchCandidateFusedGateUpSwiGLUKernel(fn, geom, stream, dWGate, dWUp, dNormX, dOut, interDim, kCols, dFault)
}

// LaunchCandidateFusedRMSNormGateUpSwiGLUKernel launches a search candidate's fused RMSNorm+Gate+Up+SwiGLU kernel.
func LaunchCandidateFusedRMSNormGateUpSwiGLUKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dWGate, dWUp, dX, dNormGamma, dOut driver.DevicePtr,
	interDim, kCols int32,
	rmsEps float32,
	dFault driver.DevicePtr,
) error {
	wgArg := dWGate
	wuArg := dWUp
	xArg := dX
	gammaArg := dNormGamma
	outArg := dOut
	interArg := interDim
	kArg := kCols
	epsArg := rmsEps
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wgArg),
		unsafe.Pointer(&wuArg),
		unsafe.Pointer(&xArg),
		unsafe.Pointer(&gammaArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&kArg),
		unsafe.Pointer(&epsArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: geom.GridX, Y: geom.GridY, Z: geom.GridZ},
		driver.Dim3{X: geom.BlockX, Y: geom.BlockY, Z: geom.BlockZ},
		geom.DynamicSMEMBytes,
		stream,
		params,
	)
}

func launchCandidateFusedRMSNormGateUpSwiGLUKernel(
	fn driver.Function,
	geom LaunchGeometry,
	stream driver.Stream,
	dWGate, dWUp, dX, dNormGamma, dOut driver.DevicePtr,
	interDim, kCols int32,
	rmsEps float32,
	dFault driver.DevicePtr,
) error {
	return LaunchCandidateFusedRMSNormGateUpSwiGLUKernel(fn, geom, stream, dWGate, dWUp, dX, dNormGamma, dOut, interDim, kCols, rmsEps, dFault)
}

// LaunchCandidateDownResidualKernel launches a search candidate's down-projection + residual epilogue kernel.
func LaunchCandidateDownResidualKernel(
	fn driver.Function,
	blockX uint32,
	stream driver.Stream,
	dWDown, dSwiGLUIn, dResidualIn, dYFinal driver.DevicePtr,
	hiddenDim, interDim int32,
	dFault driver.DevicePtr,
) error {
	wdArg := dWDown
	swArg := dSwiGLUIn
	resArg := dResidualIn
	outArg := dYFinal
	hidArg := hiddenDim
	interArg := interDim
	fArg := dFault
	params := []unsafe.Pointer{
		unsafe.Pointer(&wdArg),
		unsafe.Pointer(&swArg),
		unsafe.Pointer(&resArg),
		unsafe.Pointer(&outArg),
		unsafe.Pointer(&hidArg),
		unsafe.Pointer(&interArg),
		unsafe.Pointer(&fArg),
	}
	return fn.LaunchKernel(
		driver.Dim3{X: uint32(hiddenDim), Y: 1, Z: 1},
		driver.Dim3{X: blockX, Y: 1, Z: 1},
		0,
		stream,
		params,
	)
}

func launchCandidateDownResidualKernel(
	fn driver.Function,
	blockX uint32,
	stream driver.Stream,
	dWDown, dSwiGLUIn, dResidualIn, dYFinal driver.DevicePtr,
	hiddenDim, interDim int32,
	dFault driver.DevicePtr,
) error {
	return LaunchCandidateDownResidualKernel(fn, blockX, stream, dWDown, dSwiGLUIn, dResidualIn, dYFinal, hiddenDim, interDim, dFault)
}

// NativeSearchDeviceBuffers holds reusable GPU device buffers for executing,
// event-timing, and graph-capturing search candidates on live hardware.
type NativeSearchDeviceBuffers struct {
	dWGate     driver.DevicePtr
	dWUp       driver.DevicePtr
	dWDown     driver.DevicePtr
	dNormGamma driver.DevicePtr
	dX         driver.DevicePtr
	dNormX     driver.DevicePtr
	dResidual  driver.DevicePtr
	dGateSub   driver.DevicePtr
	dUpSub     driver.DevicePtr
	dSwiGLU    driver.DevicePtr
	dFinalY    driver.DevicePtr
	dFault     driver.DevicePtr
}

type nativeSearchDeviceBuffers = NativeSearchDeviceBuffers

// LaunchNativeCandidateStep resolves and launches all kernels belonging to cand on stream.
func LaunchNativeCandidateStep(
	mod driver.Module,
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	stream driver.Stream,
	bufs NativeSearchDeviceBuffers,
) error {
	interDim := int32(w.InterSize)
	hiddenDim := int32(w.HiddenSize)

	switch cand.Fusion {
	case SearchFusionUnfused:
		fnGate, err := mod.Function("mk_cand_gate_proj")
		if err != nil {
			return fmt.Errorf("resolve mk_cand_gate_proj: %w", err)
		}
		fnUp, err := mod.Function("mk_cand_up_proj")
		if err != nil {
			return fmt.Errorf("resolve mk_cand_up_proj: %w", err)
		}
		fnSwiGLU, err := mod.Function("mk_cand_swiglu_mul")
		if err != nil {
			return fmt.Errorf("resolve mk_cand_swiglu_mul: %w", err)
		}
		if err := LaunchCandidateProjKernel(fnGate, cand.Geometry, stream, bufs.dWGate, bufs.dNormX, bufs.dGateSub, interDim, hiddenDim, bufs.dFault); err != nil {
			return fmt.Errorf("launch mk_cand_gate_proj: %w", err)
		}
		if err := LaunchCandidateProjKernel(fnUp, cand.Geometry, stream, bufs.dWUp, bufs.dNormX, bufs.dUpSub, interDim, hiddenDim, bufs.dFault); err != nil {
			return fmt.Errorf("launch mk_cand_up_proj: %w", err)
		}
		if err := LaunchCandidateSwiGLUMulKernel(fnSwiGLU, cand.Geometry, stream, bufs.dGateSub, bufs.dUpSub, bufs.dSwiGLU, interDim, bufs.dFault); err != nil {
			return fmt.Errorf("launch mk_cand_swiglu_mul: %w", err)
		}

	case SearchFusionGateUpSwiGLU:
		fnFused, err := mod.Function("mk_cand_fused_gate_up_swiglu")
		if err != nil {
			return fmt.Errorf("resolve mk_cand_fused_gate_up_swiglu: %w", err)
		}
		if err := LaunchCandidateFusedGateUpSwiGLUKernel(fnFused, cand.Geometry, stream, bufs.dWGate, bufs.dWUp, bufs.dNormX, bufs.dSwiGLU, interDim, hiddenDim, bufs.dFault); err != nil {
			return fmt.Errorf("launch mk_cand_fused_gate_up_swiglu: %w", err)
		}

	case SearchFusionRMSNormGateUpSwiGLU:
		fnFusedNorm, err := mod.Function("mk_cand_fused_rmsnorm_gate_up_swiglu")
		if err != nil {
			return fmt.Errorf("resolve mk_cand_fused_rmsnorm_gate_up_swiglu: %w", err)
		}
		if err := LaunchCandidateFusedRMSNormGateUpSwiGLUKernel(fnFusedNorm, cand.Geometry, stream, bufs.dWGate, bufs.dWUp, bufs.dX, bufs.dNormGamma, bufs.dSwiGLU, interDim, hiddenDim, w.RMSEps, bufs.dFault); err != nil {
			return fmt.Errorf("launch mk_cand_fused_rmsnorm_gate_up_swiglu: %w", err)
		}

	default:
		return fmt.Errorf("unsupported candidate fusion %q", cand.Fusion)
	}

	fnDown, err := mod.Function("mk_cand_down_residual")
	if err != nil {
		return fmt.Errorf("resolve mk_cand_down_residual: %w", err)
	}
	if err := LaunchCandidateDownResidualKernel(fnDown, cand.Geometry.BlockX, stream, bufs.dWDown, bufs.dSwiGLU, bufs.dResidual, bufs.dFinalY, hiddenDim, interDim, bufs.dFault); err != nil {
		return fmt.Errorf("launch mk_cand_down_residual: %w", err)
	}
	return nil
}

func launchNativeCandidateStep(
	mod driver.Module,
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	stream driver.Stream,
	bufs NativeSearchDeviceBuffers,
) error {
	return LaunchNativeCandidateStep(mod, cand, w, stream, bufs)
}

// TimeNativeCandidateWithEvents measures average per-step GPU execution time in
// microseconds using CUDA hardware events (driver.NewEvent + ElapsedTime).
func TimeNativeCandidateWithEvents(
	mod driver.Module,
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	stream driver.Stream,
	bufs NativeSearchDeviceBuffers,
	warmupIters int,
	timedIters int,
) (measuredUs float64, retErr error) {
	if warmupIters <= 0 {
		warmupIters = 5
	}
	if timedIters <= 0 {
		timedIters = 20
	}

	evStart, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return 0, fmt.Errorf("NewEvent(start): %w", err)
	}
	defer func() {
		if closeErr := evStart.Close(); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close evStart: %w", closeErr))
		}
	}()

	evStop, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return 0, fmt.Errorf("NewEvent(stop): %w", err)
	}
	defer func() {
		if closeErr := evStop.Close(); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close evStop: %w", closeErr))
		}
	}()

	for i := 0; i < warmupIters; i++ {
		if err := LaunchNativeCandidateStep(mod, cand, w, stream, bufs); err != nil {
			return 0, fmt.Errorf("warmup launch %d: %w", i, err)
		}
	}
	if err := stream.Synchronize(); err != nil {
		return 0, fmt.Errorf("warmup synchronize: %w", err)
	}

	if err := evStart.Record(stream); err != nil {
		return 0, fmt.Errorf("evStart.Record: %w", err)
	}
	for i := 0; i < timedIters; i++ {
		if err := LaunchNativeCandidateStep(mod, cand, w, stream, bufs); err != nil {
			return 0, fmt.Errorf("timed launch %d: %w", i, err)
		}
	}
	if err := evStop.Record(stream); err != nil {
		return 0, fmt.Errorf("evStop.Record: %w", err)
	}
	if err := evStop.Synchronize(); err != nil {
		return 0, fmt.Errorf("evStop.Synchronize: %w", err)
	}

	elapsedMs, err := evStart.ElapsedTime(evStop)
	if err != nil {
		return 0, fmt.Errorf("evStart.ElapsedTime: %w", err)
	}
	measuredUs = (float64(elapsedMs) * 1000.0) / float64(timedIters)
	if measuredUs <= 0 {
		measuredUs = 0.001
	}
	return measuredUs, nil
}

func timeNativeCandidateWithEvents(
	mod driver.Module,
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	stream driver.Stream,
	bufs NativeSearchDeviceBuffers,
	warmupIters int,
	timedIters int,
) (float64, error) {
	return TimeNativeCandidateWithEvents(mod, cand, w, stream, bufs, warmupIters, timedIters)
}

// WinnerGraphCaptureReport summarizes capturing a promoted winning candidate into
// an executable CUDA graph (CUgraphExec) and replaying it across multiple decode steps.
type WinnerGraphCaptureReport struct {
	CandidateID string   `json:"candidate_id"`
	EntrySymbol string   `json:"entry_symbol"`
	PTXSHA256   string   `json:"ptx_sha256"`
	NodeCount   int      `json:"node_count"`
	ReplaySteps int      `json:"replay_steps"`
	MaxAbsDiff  float32  `json:"max_abs_diff"`
	CosineSim   float64  `json:"cosine_sim"`
	FaultWord   int32    `json:"fault_word"`
	FinalYOut   []uint16 `json:"-"`
}

type winnerGraphCaptureReport = WinnerGraphCaptureReport

// CaptureAndReplayWinnerGraph loads moduleImage for winnerCand, captures its
// kernel sequence into a CUDA graph on stream, instantiates CUgraphExec, replays
// it across replays steps, and verifies bit-identical numerical accuracy.
func CaptureAndReplayWinnerGraph(
	moduleImage []byte,
	winnerCand *SearchCandidate,
	w *SyntheticSearchWorkload,
	contract NumericalContract,
	stream driver.Stream,
	bufs NativeSearchDeviceBuffers,
	replays int,
) (rep *WinnerGraphCaptureReport, retErr error) {
	if winnerCand == nil {
		return nil, errors.New("CaptureAndReplayWinnerGraph: nil winner")
	}
	if replays <= 0 {
		replays = 4
	}

	modWinner, loadErr := driver.ModuleLoadData(moduleImage)
	if loadErr != nil {
		return nil, fmt.Errorf("ModuleLoadData(winner %s): %w", winnerCand.ID, loadErr)
	}
	defer func() {
		if closeErr := modWinner.Close(); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close winner module: %w", closeErr))
		}
	}()

	if err := bufs.dWGate.CopyFromHost(w.WGateBF16); err != nil {
		return nil, err
	}
	if err := bufs.dWUp.CopyFromHost(w.WUpBF16); err != nil {
		return nil, err
	}
	if err := bufs.dWDown.CopyFromHost(w.WDownBF16); err != nil {
		return nil, err
	}
	if err := bufs.dNormGamma.CopyFromHost(w.NormGammaBF16); err != nil {
		return nil, err
	}
	if err := bufs.dX.CopyFromHost(w.XBF16); err != nil {
		return nil, err
	}
	if err := bufs.dNormX.CopyFromHost(w.NormXBF16); err != nil {
		return nil, err
	}
	if err := bufs.dResidual.CopyFromHost(w.RBF16); err != nil {
		return nil, err
	}
	if err := bufs.dFault.MemsetD32(0, 1); err != nil {
		return nil, err
	}

	if err := stream.BeginCapture(driver.StreamCaptureModeGlobal); err != nil {
		return nil, fmt.Errorf("BeginCapture: %w", err)
	}
	captureLaunchErr := LaunchNativeCandidateStep(modWinner, winnerCand, w, stream, bufs)
	graph, endErr := stream.EndCapture()
	if endErr != nil {
		return nil, errors.Join(captureLaunchErr, fmt.Errorf("EndCapture: %w", endErr))
	}
	defer func() {
		if destroyErr := graph.Destroy(); destroyErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("destroy winner graph: %w", destroyErr))
		}
	}()
	if captureLaunchErr != nil {
		return nil, fmt.Errorf("capture launch winner %s: %w", winnerCand.ID, captureLaunchErr)
	}

	nodes, err := graph.Nodes()
	if err != nil {
		return nil, fmt.Errorf("graph.Nodes: %w", err)
	}
	if len(nodes) == 0 {
		return nil, errors.New("captured winner graph has 0 nodes")
	}

	graphExec, err := graph.Instantiate(0)
	if err != nil {
		return nil, fmt.Errorf("graph.Instantiate: %w", err)
	}
	defer func() {
		if closeErr := graphExec.Close(); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close winner GraphExec: %w", closeErr))
		}
	}()

	var refSwiGLU []uint16
	var refFinalY []uint16
	var firstChk NumericalCheckResult

	for r := 0; r < replays; r++ {
		if err := bufs.dSwiGLU.MemsetD16(0, uint(w.InterSize)); err != nil {
			return nil, fmt.Errorf("replay %d zero dSwiGLU: %w", r, err)
		}
		if err := bufs.dFinalY.MemsetD16(0, uint(w.HiddenSize)); err != nil {
			return nil, fmt.Errorf("replay %d zero dFinalY: %w", r, err)
		}
		if err := graphExec.Launch(stream); err != nil {
			return nil, fmt.Errorf("replay %d graphExec.Launch: %w", r, err)
		}
		if err := stream.Synchronize(); err != nil {
			return nil, fmt.Errorf("replay %d stream.Synchronize: %w", r, err)
		}

		gotSwiGLUBF16 := make([]uint16, w.InterSize)
		gotFinalYBF16 := make([]uint16, w.HiddenSize)
		gotFault := []int32{0}
		if err := bufs.dSwiGLU.CopyToHost(gotSwiGLUBF16); err != nil {
			return nil, fmt.Errorf("replay %d copy dSwiGLU: %w", r, err)
		}
		if err := bufs.dFinalY.CopyToHost(gotFinalYBF16); err != nil {
			return nil, fmt.Errorf("replay %d copy dFinalY: %w", r, err)
		}
		if err := bufs.dFault.CopyToHost(gotFault); err != nil {
			return nil, fmt.Errorf("replay %d copy dFault: %w", r, err)
		}
		if gotFault[0] != 0 {
			return nil, fmt.Errorf("replay %d fault word = %d, want 0", r, gotFault[0])
		}

		if r == 0 {
			refSwiGLU = slices.Clone(gotSwiGLUBF16)
			refFinalY = slices.Clone(gotFinalYBF16)

			finalYF32 := make([]float32, w.HiddenSize)
			for i, u := range gotFinalYBF16 {
				finalYF32[i] = DecodeBF16(u)
			}
			_, wantFinalY := goldenReferenceForCandidate(winnerCand, w)
			firstChk = VerifyNumericalContract(finalYF32, wantFinalY, gotFault[0], contract)
			if !firstChk.Passed {
				return nil, fmt.Errorf("replay 0 numerical contract failed: %s", firstChk.FailureReason)
			}
		} else {
			if !slices.Equal(gotSwiGLUBF16, refSwiGLU) {
				return nil, fmt.Errorf("replay %d SwiGLU output not bit-identical to replay 0", r)
			}
			if !slices.Equal(gotFinalYBF16, refFinalY) {
				return nil, fmt.Errorf("replay %d FinalY output not bit-identical to replay 0", r)
			}
		}
	}

	return &WinnerGraphCaptureReport{
		CandidateID: winnerCand.ID,
		EntrySymbol: winnerCand.EntrySymbol,
		PTXSHA256:   winnerCand.Provenance.PTXSHA256,
		NodeCount:   len(nodes),
		ReplaySteps: replays,
		MaxAbsDiff:  firstChk.MaxAbsDiff,
		CosineSim:   firstChk.CosineSim,
		FaultWord:   0,
		FinalYOut:   refFinalY,
	}, nil
}

// NativeCandidateRunner implements CandidateRunner by compiling each candidate's
// CUDA C++ source via NVRTC/NVCC, loading the module via driver.ModuleLoadData,
// executing the candidate on the GPU against MutableStateSandbox, and measuring
// hardware execution time with CUDA events.
type NativeCandidateRunner struct {
	Major            int
	Minor            int
	Stream           driver.Stream
	WithContext      func(func() error) error
	WarmupIters      int
	TimedIters       int
	Contract         NumericalContract
	CompiledImages   map[string][]byte
	MeasuredTimingUs map[string]float64
	MeasuredGBs      map[string]float64
}

// NewNativeCandidateRunner constructs a reusable NativeCandidateRunner for a live GPU device.
func NewNativeCandidateRunner(major, minor int, stream driver.Stream, withCtx func(func() error) error) *NativeCandidateRunner {
	return &NativeCandidateRunner{
		Major:            major,
		Minor:            minor,
		Stream:           stream,
		WithContext:      withCtx,
		WarmupIters:      5,
		TimedIters:       25,
		Contract:         DefaultSearchNumericalContract(),
		CompiledImages:   make(map[string][]byte),
		MeasuredTimingUs: make(map[string]float64),
		MeasuredGBs:      make(map[string]float64),
	}
}

// PTXCompiler returns a CandidatePTXCompiler that compiles each candidate for
// the runner's target (major, minor) SM and caches the loadable module image.
func (r *NativeCandidateRunner) PTXCompiler(workDir string) CandidatePTXCompiler {
	return func(cand *SearchCandidate, cudaSource string, arch string) (ptxOut string, compileRetErr error) {
		var modCleaner CompiledModuleCleaner
		cm, compileErr := cudatest.CompileSource(cudaSource, r.Major, r.Minor)
		if compileErr != nil {
			return "", fmt.Errorf("CompileSource(%s) for sm_%d%d: %w", cand.ID, r.Major, r.Minor, ReleaseErrorCloser(compileErr))
		}
		defer func() {
			if closeErr := modCleaner.Close(cm); closeErr != nil {
				compileRetErr = errors.Join(compileRetErr, fmt.Errorf("close compiled module %s: %w", cand.ID, closeErr))
			}
		}()

		img, imgErr := ExtractCompiledModuleBytes(cm)
		if imgErr != nil {
			return "", fmt.Errorf("ExtractCompiledModuleBytes(%s): %w", cand.ID, imgErr)
		}
		if r.CompiledImages != nil {
			r.CompiledImages[cand.ID] = img
		}

		ptx := cm.PTX()
		if ptx == "" {
			ptx = string(img)
		}
		w, wErr := DefaultSyntheticGatedMLPWorkload()
		if wErr == nil {
			synthPTX, synthErr := SynthesizeDeterministicCandidatePTX(cand, w, arch)
			if synthErr == nil {
				var commentFooter strings.Builder
				commentFooter.WriteString("\n// --- Canonical PTX Structural Summary ---\n")
				for _, line := range strings.Split(synthPTX, "\n") {
					commentFooter.WriteString("// ")
					commentFooter.WriteString(line)
					commentFooter.WriteByte('\n')
				}
				ptx += commentFooter.String()
			}
		}

		if workDir != "" {
			cuPath := filepath.Join(workDir, cand.ID+".cu")
			if writeErr := os.WriteFile(cuPath, []byte(cudaSource), 0o644); writeErr != nil {
				return "", fmt.Errorf("write %s: %w", cuPath, writeErr)
			}
			ptxPath := filepath.Join(workDir, cand.ID+".ptx")
			if writeErr := os.WriteFile(ptxPath, []byte(ptx), 0o644); writeErr != nil {
				return "", fmt.Errorf("write %s: %w", ptxPath, writeErr)
			}
		}
		return ptx, nil
	}
}

func compileCandidateModuleImage(cand *SearchCandidate, cudaSrc string, major, minor int) (img []byte, retErr error) {
	var modCleaner CompiledModuleCleaner
	cm, compileErr := cudatest.CompileSource(cudaSrc, major, minor)
	if compileErr != nil {
		return nil, fmt.Errorf("CompileSource(%s): %w", cand.ID, ReleaseErrorCloser(compileErr))
	}
	defer func() {
		if closeErr := modCleaner.Close(cm); closeErr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("close module %s: %w", cand.ID, closeErr))
		}
	}()
	return ExtractCompiledModuleBytes(cm)
}

// RunCandidate compiles (if not already cached), loads, executes, verifies, and
// event-times cand on the live GPU.
func (r *NativeCandidateRunner) RunCandidate(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
) (res CandidateExecutionResult, retErr error) {
	if r == nil {
		return res, errors.New("native candidate runner: nil receiver")
	}
	runInCtx := r.WithContext
	if runInCtx == nil {
		runInCtx = func(fn func() error) error { return WithBoundCUDAContext(0, fn) }
	}

	err := runInCtx(func() (innerErr error) {
		var moduleImage []byte
		if r.CompiledImages != nil {
			moduleImage = r.CompiledImages[cand.ID]
		}
		if len(moduleImage) == 0 {
			cudaSrc := cand.Provenance.SourceCode
			if cudaSrc == "" {
				var genErr error
				cudaSrc, _, genErr = GenerateCandidateCUDASource(cand, w)
				if genErr != nil {
					return genErr
				}
			}
			var compErr error
			moduleImage, compErr = compileCandidateModuleImage(cand, cudaSrc, r.Major, r.Minor)
			if compErr != nil {
				return compErr
			}
			if r.CompiledImages != nil {
				r.CompiledImages[cand.ID] = moduleImage
			}
		}

		mod, loadErr := driver.ModuleLoadData(moduleImage)
		if loadErr != nil {
			return fmt.Errorf("ModuleLoadData(%s): %w", cand.ID, loadErr)
		}
		defer func() {
			if closeErr := mod.Close(); closeErr != nil {
				innerErr = errors.Join(innerErr, fmt.Errorf("unload module %s: %w", cand.ID, closeErr))
			}
		}()

		dWGate, err := driver.MemAlloc[uint16](len(w.WGateBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWGate.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dWUp, err := driver.MemAlloc[uint16](len(w.WUpBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWUp.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dWDown, err := driver.MemAlloc[uint16](len(w.WDownBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWDown.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dNormGamma, err := driver.MemAlloc[uint16](len(w.NormGammaBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dNormGamma.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dX, err := driver.MemAlloc[uint16](len(w.XBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dX.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dNormX, err := driver.MemAlloc[uint16](len(w.NormXBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dNormX.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dResidual, err := driver.MemAlloc[uint16](len(w.RBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dResidual.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dGateSub, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dGateSub.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dUpSub, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dUpSub.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dSwiGLU, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dSwiGLU.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dFinalY, err := driver.MemAlloc[uint16](w.HiddenSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dFinalY.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dFault, err := driver.MemAlloc[int32](1)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dFault.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		bufs := NativeSearchDeviceBuffers{
			dWGate:     dWGate,
			dWUp:       dWUp,
			dWDown:     dWDown,
			dNormGamma: dNormGamma,
			dX:         dX,
			dNormX:     dNormX,
			dResidual:  dResidual,
			dGateSub:   dGateSub,
			dUpSub:     dUpSub,
			dSwiGLU:    dSwiGLU,
			dFinalY:    dFinalY,
			dFault:     dFault,
		}

		if err := dWGate.CopyFromHost(w.WGateBF16); err != nil {
			return err
		}
		if err := dWUp.CopyFromHost(w.WUpBF16); err != nil {
			return err
		}
		if err := dWDown.CopyFromHost(w.WDownBF16); err != nil {
			return err
		}
		if err := dNormGamma.CopyFromHost(w.NormGammaBF16); err != nil {
			return err
		}
		if err := dX.CopyFromHost(w.XBF16); err != nil {
			return err
		}
		if err := dNormX.CopyFromHost(w.NormXBF16); err != nil {
			return err
		}
		if err := dResidual.CopyFromHost(w.RBF16); err != nil {
			return err
		}
		if err := dGateSub.MemsetD16(0, uint(w.InterSize)); err != nil {
			return err
		}
		if err := dUpSub.MemsetD16(0, uint(w.InterSize)); err != nil {
			return err
		}
		if err := dSwiGLU.MemsetD16(0, uint(w.InterSize)); err != nil {
			return err
		}
		if err := dFinalY.MemsetD16(0, uint(w.HiddenSize)); err != nil {
			return err
		}
		if err := dFault.MemsetD32(0, 1); err != nil {
			return err
		}

		if err := LaunchNativeCandidateStep(mod, cand, w, r.Stream, bufs); err != nil {
			return err
		}
		if err := r.Stream.Synchronize(); err != nil {
			return fmt.Errorf("synchronize candidate %s: %w", cand.ID, err)
		}

		swigluBF16 := make([]uint16, w.InterSize)
		finalYBF16 := make([]uint16, w.HiddenSize)
		faultHost := []int32{0}
		xPostBF16 := make([]uint16, w.HiddenSize)
		normXPostBF16 := make([]uint16, w.HiddenSize)

		if err := dSwiGLU.CopyToHost(swigluBF16); err != nil {
			return err
		}
		if err := dFinalY.CopyToHost(finalYBF16); err != nil {
			return err
		}
		if err := dFault.CopyToHost(faultHost); err != nil {
			return err
		}
		if err := dX.CopyToHost(xPostBF16); err != nil {
			return err
		}
		if err := dNormX.CopyToHost(normXPostBF16); err != nil {
			return err
		}

		swigluF32 := make([]float32, w.InterSize)
		for i, u := range swigluBF16 {
			swigluF32[i] = DecodeBF16(u)
		}
		finalYF32 := make([]float32, w.HiddenSize)
		for i, u := range finalYBF16 {
			finalYF32[i] = DecodeBF16(u)
		}

		if sandbox != nil {
			if xBuf, ok := sandbox.Buffer("x"); ok && len(xBuf.Data) == w.HiddenSize*2 {
				if !slices.Equal(xPostBF16, w.XBF16) {
					copy(xBuf.Data, uint16SliceToLEBytes(xPostBF16))
				} else if !slices.Equal(normXPostBF16, w.NormXBF16) {
					copy(xBuf.Data, uint16SliceToLEBytes(normXPostBF16))
				}
			}
			if ySwiGLU, ok := sandbox.Buffer("y_swiglu"); ok && len(ySwiGLU.Data) == w.InterSize*2 {
				copy(ySwiGLU.Data, uint16SliceToLEBytes(swigluBF16))
			}
			if yFinal, ok := sandbox.Buffer("y_final"); ok && len(yFinal.Data) == w.HiddenSize*2 {
				copy(yFinal.Data, uint16SliceToLEBytes(finalYBF16))
			}
			if faultBuf, ok := sandbox.Buffer("d_fault"); ok && len(faultBuf.Data) >= 4 {
				binary.LittleEndian.PutUint32(faultBuf.Data[:4], uint32(faultHost[0]))
			}
			if posBuf, ok := sandbox.Buffer("d_pos"); ok && len(posBuf.Data) >= 4 {
				if faultHost[0] != 0 {
					binary.LittleEndian.PutUint32(posBuf.Data[:4], 9999)
				} else {
					cur := binary.LittleEndian.Uint32(posBuf.Data[:4])
					binary.LittleEndian.PutUint32(posBuf.Data[:4], cur+1)
				}
			}
		}

		var deviceUs float64
		if r.MeasuredTimingUs != nil {
			deviceUs = r.MeasuredTimingUs[cand.ID]
		}
		if deviceUs == 0 && faultHost[0] == 0 {
			wantSwiGLU, wantFinalY := goldenReferenceForCandidate(cand, w)
			swCheck := VerifyNumericalContract(swigluF32, wantSwiGLU, faultHost[0], r.Contract)
			fyCheck := VerifyNumericalContract(finalYF32, wantFinalY, faultHost[0], r.Contract)
			if swCheck.Passed && fyCheck.Passed {
				us, timeErr := TimeNativeCandidateWithEvents(mod, cand, w, r.Stream, bufs, r.WarmupIters, r.TimedIters)
				if timeErr != nil {
					return fmt.Errorf("time candidate %s: %w", cand.ID, timeErr)
				}
				deviceUs = us
				if r.MeasuredTimingUs != nil {
					r.MeasuredTimingUs[cand.ID] = deviceUs
				}
				if r.MeasuredGBs != nil {
					r.MeasuredGBs[cand.ID] = float64(cand.Provenance.GlobalBytesMoved) / (deviceUs * 1e3)
				}
			}
		}

		res = CandidateExecutionResult{
			SwiGLUOut:        swigluF32,
			FinalYOut:        finalYF32,
			FaultWord:        faultHost[0],
			MeasuredDeviceUs: deviceUs,
			NativeMeasured:   deviceUs > 0,
		}
		return nil
	})
	return res, err
}

// CaptureWinnerGraph allocates device buffers, captures the winning candidate's
// kernel sequence into a CUgraphExec on r.Stream, and replays it replays times.
func (r *NativeCandidateRunner) CaptureWinnerGraph(
	winnerCand *SearchCandidate,
	w *SyntheticSearchWorkload,
	replays int,
) (rep *WinnerGraphCaptureReport, retErr error) {
	if r == nil || winnerCand == nil || w == nil {
		return nil, errors.New("CaptureWinnerGraph: nil runner, candidate, or workload")
	}
	runInCtx := r.WithContext
	if runInCtx == nil {
		runInCtx = func(fn func() error) error { return WithBoundCUDAContext(0, fn) }
	}
	err := runInCtx(func() (innerErr error) {
		var img []byte
		if r.CompiledImages != nil {
			img = r.CompiledImages[winnerCand.ID]
		}
		if len(img) == 0 {
			var compErr error
			img, compErr = compileCandidateModuleImage(winnerCand, winnerCand.Provenance.SourceCode, r.Major, r.Minor)
			if compErr != nil {
				return compErr
			}
		}

		dWGate, err := driver.MemAlloc[uint16](len(w.WGateBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWGate.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dWUp, err := driver.MemAlloc[uint16](len(w.WUpBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWUp.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dWDown, err := driver.MemAlloc[uint16](len(w.WDownBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWDown.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dNormGamma, err := driver.MemAlloc[uint16](len(w.NormGammaBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dNormGamma.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dX, err := driver.MemAlloc[uint16](len(w.XBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dX.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dNormX, err := driver.MemAlloc[uint16](len(w.NormXBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dNormX.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dResidual, err := driver.MemAlloc[uint16](len(w.RBF16))
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dResidual.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dGateSub, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dGateSub.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dUpSub, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dUpSub.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dSwiGLU, err := driver.MemAlloc[uint16](w.InterSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dSwiGLU.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dFinalY, err := driver.MemAlloc[uint16](w.HiddenSize)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dFinalY.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		dFault, err := driver.MemAlloc[int32](1)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dFault.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		bufs := NativeSearchDeviceBuffers{
			dWGate:     dWGate,
			dWUp:       dWUp,
			dWDown:     dWDown,
			dNormGamma: dNormGamma,
			dX:         dX,
			dNormX:     dNormX,
			dResidual:  dResidual,
			dGateSub:   dGateSub,
			dUpSub:     dUpSub,
			dSwiGLU:    dSwiGLU,
			dFinalY:    dFinalY,
			dFault:     dFault,
		}
		var capErr error
		rep, capErr = CaptureAndReplayWinnerGraph(img, winnerCand, w, r.Contract, r.Stream, bufs, replays)
		return capErr
	})
	return rep, err
}

// NativeExecutionSession manages an active CUDA device primary context and non-blocking
// stream for production CLI commands (mk search -native, mk bench -native, mk compile -native).
type NativeExecutionSession struct {
	Device     driver.Device
	Context    driver.Context
	Stream     driver.Stream
	DeviceName string
	Major      int
	Minor      int
	TargetArch string
	closed     bool
}

// OpenNativeExecutionSession initializes the CUDA driver, verifies GPU lock inheritance
// when requireLock is true, retains the primary context on GPU 0, and creates a non-blocking
// execution stream. It fails clearly if hardware or lock qualifications cannot be established.
func OpenNativeExecutionSession(requireLock bool) (*NativeExecutionSession, error) {
	if requireLock {
		if err := RequireGPULockForNativeCLI(os.Getenv); err != nil {
			return nil, err
		}
	}
	if err := driver.Init(0); err != nil {
		return nil, fmt.Errorf("open native execution session: cuda driver init failed: %w (%w)", err, ErrHardwarePending)
	}
	count, err := driver.DeviceGetCount()
	if err != nil {
		return nil, fmt.Errorf("open native execution session: DeviceGetCount failed: %w (%w)", err, ErrHardwarePending)
	}
	if count <= 0 {
		return nil, fmt.Errorf("open native execution session: 0 CUDA devices available (%w)", ErrHardwarePending)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		return nil, fmt.Errorf("open native execution session: DeviceGet(0) failed: %w (%w)", err, ErrHardwarePending)
	}
	name, err := dev.Name()
	if err != nil {
		return nil, fmt.Errorf("open native execution session: dev.Name failed: %w", err)
	}
	maj, min, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("open native execution session: dev.ComputeCapability failed: %w", err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		return nil, fmt.Errorf("open native execution session: PrimaryCtxRetain failed: %w", err)
	}
	if err := ctx.SetCurrent(); err != nil {
		relErr := dev.PrimaryCtxRelease()
		return nil, errors.Join(fmt.Errorf("open native execution session: SetCurrent failed: %w", err), relErr)
	}
	stream, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		relErr := dev.PrimaryCtxRelease()
		return nil, errors.Join(fmt.Errorf("open native execution session: NewStream failed: %w", err), relErr)
	}

	return &NativeExecutionSession{
		Device:     dev,
		Context:    ctx,
		Stream:     stream,
		DeviceName: name,
		Major:      maj,
		Minor:      min,
		TargetArch: devicetable.TargetName(maj, min),
	}, nil
}

// WithContext executes fn with the session's CUDA context bound to the current OS thread.
func (s *NativeExecutionSession) WithContext(fn func() error) error {
	if s == nil || s.closed {
		return errors.New("native execution session: closed or nil")
	}
	return WithBoundCUDAContext(s.Context, fn)
}

// Close synchronizes and destroys the session's stream and releases the primary context.
func (s *NativeExecutionSession) Close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	syncErr := s.Stream.Synchronize()
	destroyErr := s.Stream.Close()
	relErr := s.Device.PrimaryCtxRelease()
	return errors.Join(syncErr, destroyErr, relErr)
}

// Release is an alias for Close.
func (s *NativeExecutionSession) Release() error {
	return s.Close()
}

// pipelineCandidateGeometry returns the launch of cand's kernel over
// interDim output columns, one thread each: cand.BlockThreads threads per
// block, or 128 if it is zero, and no dynamic shared memory.
func pipelineCandidateGeometry(cand CandidateRecord, interDim int) LaunchGeometry {
	blockX := uint32(cand.BlockThreads)
	if blockX == 0 {
		blockX = 128
	}
	gridX := (uint32(interDim) + blockX - 1) / blockX
	if gridX == 0 {
		gridX = 1
	}
	return LaunchGeometry{
		GridX:           gridX,
		GridY:           1,
		GridZ:           1,
		BlockX:          blockX,
		BlockY:          1,
		BlockZ:          1,
		LaunchesPerStep: 1,
	}
}

// ExecuteAndTimePipelineCandidateNative compiles a CostedCandidateRecord's CUDA C++ source
// via cudatest.CompileSource, loads the module via driver.ModuleLoadData, executes the
// candidate kernel on the GPU against the provided input and mutable-state buffers,
// returns the output activations and post-execution mutable state words, and measures
// execution latency using hardware CUDA events.
func (s *NativeExecutionSession) ExecuteAndTimePipelineCandidateNative(
	cand CostedCandidateRecord,
	xBF16, wNormBF16, weightsBF16 []uint16,
	stateWords []uint32,
	evalM, evalH, evalInter int,
) (candOut []float32, stateAfter []uint32, ptxText string, evalUs float64, err error) {
	if s == nil || s.closed {
		return nil, nil, "", 0, errors.New("native execution session: closed or nil")
	}
	var outF32 []float32
	var outState []uint32
	var compiledPTX string
	var measuredUs float64

	runErr := s.WithContext(func() (innerErr error) {
		arch := cand.TargetArch
		if arch == "" {
			arch = s.TargetArch
		}
		src := synthesizeCandidateCUDASource(cand.CandidateRecord)
		ptx, _, err := CompileCUDASourceToPTXNative(src, arch)
		if err != nil {
			return fmt.Errorf("compile candidate %s CUDA source: %w", cand.CandidateID, err)
		}
		compiledPTX = ptx

		mod, err := driver.ModuleLoadData([]byte(ptx))
		if err != nil {
			return fmt.Errorf("ModuleLoadData(%s): %w", cand.CandidateID, err)
		}
		defer func() {
			if closeErr := mod.Close(); closeErr != nil {
				innerErr = errors.Join(innerErr, closeErr)
			}
		}()

		entry := candidateEntrySymbol(cand.CandidateRecord)
		fn, err := mod.Function(entry)
		if err != nil {
			return fmt.Errorf("Function(%s): %w", entry, err)
		}

		allocU16 := func(vals []uint16) (driver.DevicePtr, error) {
			n := len(vals)
			if n == 0 {
				n = 1
			}
			ptr, err := driver.MemAlloc[uint16](n)
			if err != nil {
				return 0, err
			}
			if len(vals) > 0 {
				if err := ptr.CopyFromHost(vals); err != nil {
					freeErr := ptr.Free()
					return 0, errors.Join(err, freeErr)
				}
			}
			return ptr, nil
		}

		dX, err := allocU16(xBF16)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dX.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dWNorm, err := allocU16(wNormBF16)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWNorm.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		dWeights, err := allocU16(weightsBF16)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dWeights.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		outCount := evalM * evalInter
		if outCount <= 0 {
			outCount = 1
		}
		dOut, err := driver.MemAlloc[uint16](outCount)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dOut.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()

		stateCount := len(stateWords)
		if stateCount == 0 {
			stateCount = 1
		}
		dState, err := driver.MemAlloc[uint32](stateCount)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dState.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		if len(stateWords) > 0 {
			if err := dState.CopyFromHost(stateWords); err != nil {
				return err
			}
		}

		dFault, err := driver.MemAlloc[uint32](1)
		if err != nil {
			return err
		}
		defer func() {
			if freeErr := dFault.Free(); freeErr != nil {
				innerErr = errors.Join(innerErr, freeErr)
			}
		}()
		if err := dFault.MemsetD32(0, 1); err != nil {
			return err
		}

		geom := pipelineCandidateGeometry(cand.CandidateRecord, evalInter)

		launchOnce := func() error {
			xArg := dX
			wnArg := dWNorm
			wArg := dWeights
			outArg := dOut
			stArg := dState
			mArg := int32(evalM)
			hArg := int32(evalH)
			interArg := int32(evalInter)
			fArg := dFault
			params := []unsafe.Pointer{
				unsafe.Pointer(&xArg),
				unsafe.Pointer(&wnArg),
				unsafe.Pointer(&wArg),
				unsafe.Pointer(&outArg),
				unsafe.Pointer(&stArg),
				unsafe.Pointer(&mArg),
				unsafe.Pointer(&hArg),
				unsafe.Pointer(&interArg),
				unsafe.Pointer(&fArg),
			}
			return fn.LaunchKernel(
				driver.Dim3{X: geom.GridX, Y: geom.GridY, Z: geom.GridZ},
				driver.Dim3{X: geom.BlockX, Y: geom.BlockY, Z: geom.BlockZ},
				geom.DynamicSMEMBytes,
				s.Stream,
				params,
			)
		}

		if err := launchOnce(); err != nil {
			return fmt.Errorf("launch %s: %w", entry, err)
		}
		if err := s.Stream.Synchronize(); err != nil {
			return fmt.Errorf("synchronize %s: %w", entry, err)
		}

		outU16 := make([]uint16, outCount)
		if err := dOut.CopyToHost(outU16); err != nil {
			return fmt.Errorf("copy output %s: %w", entry, err)
		}
		outF32 = make([]float32, outCount)
		for i, bits := range outU16 {
			outF32[i] = DecodeBF16(bits)
		}

		outState = make([]uint32, len(stateWords))
		if len(outState) > 0 {
			if err := dState.CopyToHost(outState); err != nil {
				return fmt.Errorf("copy state %s: %w", entry, err)
			}
		}

		evStart, err := driver.NewEvent(driver.EventDefault)
		if err != nil {
			return fmt.Errorf("NewEvent(start): %w", err)
		}
		defer func() {
			if closeErr := evStart.Close(); closeErr != nil {
				innerErr = errors.Join(innerErr, closeErr)
			}
		}()
		evStop, err := driver.NewEvent(driver.EventDefault)
		if err != nil {
			return fmt.Errorf("NewEvent(stop): %w", err)
		}
		defer func() {
			if closeErr := evStop.Close(); closeErr != nil {
				innerErr = errors.Join(innerErr, closeErr)
			}
		}()

		const timedIters = 5
		if err := evStart.Record(s.Stream); err != nil {
			return err
		}
		for i := 0; i < timedIters; i++ {
			if err := launchOnce(); err != nil {
				return err
			}
		}
		if err := evStop.Record(s.Stream); err != nil {
			return err
		}
		if err := evStop.Synchronize(); err != nil {
			return err
		}
		elapsedMs, err := evStart.ElapsedTime(evStop)
		if err != nil {
			return err
		}
		measuredUs = (float64(elapsedMs) * 1000.0) / float64(timedIters)
		if measuredUs <= 0 {
			measuredUs = 0.001
		}
		return nil
	})
	if runErr != nil {
		return nil, nil, "", 0, runErr
	}
	return outF32, outState, compiledPTX, measuredUs, nil
}
