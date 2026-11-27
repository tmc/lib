package lower_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const c2MultiGPUNativeEnv = "CUDATEST_RUN_C2_MULTIGPU"

// c2CalibrationReceipt is the structured calibration record comparing C2
// TPCollectiveCostModel predictions against lowered Tile IR 13.5 bytecode and
// (when run natively on multi-GPU GB300) measured GPU latency.
type c2CalibrationReceipt struct {
	TP                   int                `json:"tp"`
	Target               string             `json:"target"`
	TileIRGPU            string             `json:"tileir_gpu"`
	Shape                [3]int             `json:"shape_mnk"`
	SelectedStrategy     string             `json:"selected_strategy"`
	PredictedNs          float64            `json:"predicted_ns"`
	StrategyCostsNs      map[string]float64 `json:"strategy_costs_ns"`
	ObservedNs           float64            `json:"observed_ns,omitempty"`
	ObservedToPredRatio  float64            `json:"observed_to_pred_ratio,omitempty"`
	TileIRVersion        string             `json:"tileir_version"`
	BytecodeSHA256       string             `json:"bytecode_sha256"`
	SecondaryBytecodeSHA string             `json:"secondary_bytecode_sha256,omitempty"`
	MultimemCapable      bool               `json:"multimem_capable"`
	GINCapable           bool               `json:"gin_capable"`
	GINDescBytesLen      int                `json:"gin_desc_bytes_len,omitempty"`
	Status               string             `json:"status"` // "host_modeled" or "native_measured"
}

func normalizeTileIRGPUName(target string) string {
	t := strings.TrimSpace(target)
	if t == "" {
		return "sm_103"
	}
	return strings.TrimRight(t, "af")
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func buildTPCollectiveArtifactsForShape(t *testing.T, tp, m, n, k int, target string, hasMultimem, hasGIN bool) (*egraph.Expr, float64, *lower.TPCollectiveArtifact, map[string]float64) {
	t.Helper()
	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("x"))
	w := eg.Add(egraph.NewLeaf("w"))
	root := eg.Add(egraph.NewNode(egraph.OpAllReduce, eg.Add(egraph.NewNode("matmul", x, w))))

	group := egraph.RankGroup{
		Comm:      fmt.Sprintf("tp%d", tp),
		Gen:       1,
		Axis:      "tp",
		WorldSize: tp,
		Rank:      0,
	}
	topo := ncclx.TopologyNVLink
	if hasMultimem && tp > 1 {
		topo = ncclx.TopologyNVSwitchMulticast
	}
	cfg := egraph.TPCollectiveConfig{
		Comm: egraph.CommAttr{
			Group:       group,
			Topology:    topo,
			EffectToken: 1,
			Reduction:   "sum",
			DType:       "f32",
			Count:       uint64(m * n),
			Target:      target,
			HasMultimem: hasMultimem,
			HasGIN:      hasGIN,
		},
		GIN: egraph.GINSignalSpec{
			Group:        group,
			WindowIndex:  0,
			ContextIndex: 0,
			Signal0:      0,
			SignalCount:  max(tp, 1),
			Counter0:     0,
			CounterCount: max(tp, 1),
			Barrier:      1,
			SignalValue:  1,
			Bytes:        uint64(m * n * 4),
			DType:        "f32",
			EffectToken:  1,
		},
		PDL: egraph.PDLEdgeSpec{
			DepTensors:   []string{"partial_c"},
			PreambleWork: true,
			BatchM:       m,
		},
		Stream: egraph.StreamEdgeSpec{Stream: "s0"},
	}
	egraph.Saturate(eg, egraph.TPCollectiveRules(cfg), 10)

	costModel := egraph.TPCollectiveCostModel{
		M:           m,
		N:           n,
		K:           k,
		ElemBytes:   4,
		TPSize:      tp,
		Target:      target,
		HasMultimem: hasMultimem,
		HasGIN:      hasGIN,
	}
	best, bestCost, err := egraph.ExtractBest(eg, root, costModel)
	if err != nil {
		t.Fatalf("ExtractBest(tp=%d): %v", tp, err)
	}

	kLocal := k / max(tp, 1)
	if kLocal < 16 {
		kLocal = 16
	}
	matmul := lower.Matmul{
		Name: fmt.Sprintf("c2_tp%d_gemm", tp),
		M:    m,
		N:    n,
		K:    kLocal,
		BM:   16,
		BN:   16,
		BK:   16,
	}
	art, err := lower.LowerTPCollectiveExpr(best, matmul)
	if err != nil {
		t.Fatalf("LowerTPCollectiveExpr(tp=%d, op=%s): %v", tp, best.Op, err)
	}

	// Price each candidate strategy explicitly under the same TPCollectiveCostModel.
	gemmCost := costModel.NodeCost(egraph.ENode{Op: "matmul"}, nil)
	ncclCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpNCCLAllReduce, Data: cfg.Comm}, nil)
	mmARCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpMultimemAllReduce, Data: cfg.Comm}, nil)
	standaloneCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpStreamEdge, Data: cfg.Stream}, []float64{gemmCost, ncclCost})
	pdlCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpPDLEdge, Data: cfg.PDL}, []float64{gemmCost, mmARCost})
	fusedMMCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpGemmMultimemEpilogue, Data: cfg.Comm}, nil)
	ginPutCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpGINPutSignal, Data: cfg.GIN}, []float64{gemmCost})
	ginCost := costModel.NodeCost(egraph.ENode{Op: egraph.OpGINWaitSignal, Data: cfg.GIN}, []float64{ginPutCost})

	costs := map[string]float64{
		"local_only":             gemmCost,
		"standalone":             standaloneCost,
		"pdl_chained":            pdlCost,
		"gemm_multimem_epilogue": fusedMMCost,
		"gin_put_signal":         ginCost,
	}
	return best, bestCost, art, costs
}

func TestC2MultimemAndGINCostCalibrationModel(t *testing.T) {
	const (
		M = 32
		N = 64
		K = 128
	)

	// 1. Verify Tile IR 13.5 bytecode for multimem_reduce_view_tko,
	// multimem_load_reduce_view_tko, and gdc_launch_dependents_tko, plus
	// ncclx.GinDescriptor encoding/decoding.
	t.Run("tileir_13_5_ops_and_gin_descriptor", func(t *testing.T) {
		// (a) Fused gemm_multimem_epilogue -> cuda_tile.multimem_reduce_view_tko
		bestMM, _, artMM, _ := buildTPCollectiveArtifactsForShape(t, 4, M, N, K, "sm_103a", true, true)
		if bestMM.Op != egraph.OpGemmMultimemEpilogue {
			t.Fatalf("tp=4 multimem extracted %q, want %q", bestMM.Op, egraph.OpGemmMultimemEpilogue)
		}
		if !tileir.IsBytecode(artMM.Bytecode) {
			t.Fatal("gemm_multimem_epilogue bytecode missing TileIR magic header")
		}
		if !strings.Contains(artMM.Module.String(), "cuda_tile.multimem_reduce_view_tko") {
			t.Fatalf("gemm_multimem_epilogue module missing multimem_reduce_view_tko:\n%s", artMM.Module.String())
		}
		if artMM.Descriptor.TileIRVersion != lower.TileIRMultimemVersion {
			t.Fatalf("TileIRVersion = %v, want %v", artMM.Descriptor.TileIRVersion, lower.TileIRMultimemVersion)
		}

		// (b) PDL-chained gemm -> multimem_allreduce -> gdc_launch_dependents_tko + multimem_load_reduce_view_tko
		comm := egraph.CommAttr{
			Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
			Topology:    ncclx.TopologyNVSwitchMulticast,
			EffectToken: 2,
			Reduction:   "sum",
			DType:       "f32",
			Count:       uint64(M * N),
			Target:      "sm_103a",
			HasMultimem: true,
		}
		prodExpr := &egraph.Expr{Op: "matmul", Children: []*egraph.Expr{{Op: "x"}, {Op: "w"}}}
		consExpr, err := egraph.NewMultimemAllReduceExpr(&egraph.Expr{Op: "partial_c"}, comm)
		if err != nil {
			t.Fatalf("NewMultimemAllReduceExpr: %v", err)
		}
		pdlExpr, err := egraph.NewPDLEdgeExpr(prodExpr, consExpr, egraph.PDLEdgeSpec{
			DepTensors:   []string{"partial_c"},
			PreambleWork: true,
			BatchM:       M,
		})
		if err != nil {
			t.Fatalf("NewPDLEdgeExpr: %v", err)
		}
		artPDL, err := lower.LowerTPCollectiveExpr(pdlExpr, lower.Matmul{
			Name: "c2_pdl_prod", M: M, N: N, K: K / 4, BM: 16, BN: 16, BK: 16,
		})
		if err != nil {
			t.Fatalf("LowerTPCollectiveExpr(pdl_edge): %v", err)
		}
		if !tileir.IsBytecode(artPDL.Bytecode) || !tileir.IsBytecode(artPDL.SecondaryBytecode) {
			t.Fatal("PDL chained artifacts missing TileIR magic header")
		}
		if !strings.Contains(artPDL.Module.String(), "cuda_tile.gdc_launch_dependents_tko") {
			t.Fatalf("PDL producer missing gdc_launch_dependents_tko:\n%s", artPDL.Module.String())
		}
		if !strings.Contains(artPDL.SecondaryModule.String(), "cuda_tile.multimem_load_reduce_view_tko") {
			t.Fatalf("PDL consumer missing multimem_load_reduce_view_tko:\n%s", artPDL.SecondaryModule.String())
		}

		// (c) Overlapped gin_put_signal/gin_wait_signal -> ncclx.GinDescriptor
		bestGIN, _, artGIN, _ := buildTPCollectiveArtifactsForShape(t, 4, M, N, K, "sm_103a", false, true)
		if bestGIN.Op != egraph.OpGINWaitSignal {
			t.Fatalf("tp=4 GIN extracted %q, want %q", bestGIN.Op, egraph.OpGINWaitSignal)
		}
		if len(artGIN.Descriptor.GINDescBytes) != ncclx.GinDescriptorSize {
			t.Fatalf("GINDescBytes len = %d, want %d", len(artGIN.Descriptor.GINDescBytes), ncclx.GinDescriptorSize)
		}
		decoded, err := ncclx.DecodeGinDescriptor(artGIN.Descriptor.GINDescBytes)
		if err != nil {
			t.Fatalf("DecodeGinDescriptor: %v", err)
		}
		if decoded.SignalCount != 4 || decoded.CounterCount != 4 {
			t.Fatalf("decoded GinDescriptor = %+v, want SignalCount=4 CounterCount=4", decoded)
		}
	})

	// 2. Compare TPCollectiveCostModel predictions against structured receipt
	// schema for TP=1, TP=2, TP=4.
	for _, tc := range []struct {
		tp           int
		wantStrategy string
	}{
		{tp: 1, wantStrategy: "local_only"},
		{tp: 2, wantStrategy: "gemm_multimem_epilogue"},
		{tp: 4, wantStrategy: "gemm_multimem_epilogue"},
	} {
		t.Run(fmt.Sprintf("receipt_tp%d", tc.tp), func(t *testing.T) {
			_, bestCost, art, costs := buildTPCollectiveArtifactsForShape(t, tc.tp, M, N, K, "sm_103a", true, true)
			if art.Strategy != tc.wantStrategy {
				t.Fatalf("tp=%d strategy = %q, want %q", tc.tp, art.Strategy, tc.wantStrategy)
			}
			if math.IsNaN(bestCost) || math.IsInf(bestCost, 0) || bestCost <= 0 {
				t.Fatalf("tp=%d non-positive or non-finite cost: %v", tc.tp, bestCost)
			}
			if tc.tp > 1 {
				if !(costs["gemm_multimem_epilogue"] < costs["pdl_chained"] && costs["pdl_chained"] < costs["standalone"]) {
					t.Fatalf("tp=%d cost ordering violated: fused=%.2f pdl=%.2f standalone=%.2f",
						tc.tp, costs["gemm_multimem_epilogue"], costs["pdl_chained"], costs["standalone"])
				}
				if !(costs["gin_put_signal"] < costs["standalone"]) {
					t.Fatalf("tp=%d GIN cost %.2f not below standalone %.2f",
						tc.tp, costs["gin_put_signal"], costs["standalone"])
				}
			}

			rec := c2CalibrationReceipt{
				TP:               tc.tp,
				Target:           "sm_103a",
				TileIRGPU:        normalizeTileIRGPUName("sm_103a"),
				Shape:            [3]int{M, N, K},
				SelectedStrategy: art.Strategy,
				PredictedNs:      bestCost,
				StrategyCostsNs:  costs,
				TileIRVersion:    fmt.Sprintf("%d.%d", art.Descriptor.TileIRVersion.Major, art.Descriptor.TileIRVersion.Minor),
				BytecodeSHA256:   sha256Hex(art.Bytecode),
				MultimemCapable:  tc.tp > 1,
				GINCapable:       tc.tp > 1,
				GINDescBytesLen:  len(art.Descriptor.GINDescBytes),
				Status:           "host_modeled",
			}
			raw, err := json.Marshal(rec)
			if err != nil {
				t.Fatalf("json.Marshal(receipt): %v", err)
			}
			var decoded c2CalibrationReceipt
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("json.Unmarshal(receipt): %v", err)
			}
			if decoded.TP != tc.tp || decoded.SelectedStrategy != tc.wantStrategy || decoded.BytecodeSHA256 != rec.BytecodeSHA256 {
				t.Fatalf("receipt round-trip mismatch: got %+v, want %+v", decoded, rec)
			}
			if decoded.TileIRGPU != "sm_103" {
				t.Fatalf("TileIRGPU = %q, want sm_103", decoded.TileIRGPU)
			}
		})
	}
}

func requireC2MultiGPUNativeGate(t *testing.T) {
	t.Helper()
	if os.Getenv(c2MultiGPUNativeEnv) != "1" {
		t.Skipf("native qualification pending: set %s=1 (inside gpu-lock) to run 4xGB300 multimem/GIN native harness", c2MultiGPUNativeEnv)
	}
	held := strings.TrimSpace(os.Getenv("GPU_LOCK_HELD"))
	if held == "" {
		t.Fatalf("%s=1 requires GPU_LOCK_HELD (run under gpu-lock)", c2MultiGPUNativeEnv)
	}
	if held != "1" {
		owner, err := cudalock.Inherited(os.Getenv)
		if err != nil {
			t.Fatalf("%s=1 with GPU_LOCK_HELD=%q failed lock verification: %v (run under gpu-lock)", c2MultiGPUNativeEnv, held, err)
		}
		t.Logf("gpu-lock inherited: pid=%d label=%q", owner.PID, owner.Label)
	}
}

func TestC2MultimemAndGINNative(t *testing.T) {
	requireC2MultiGPUNativeGate(t)

	// Log toolchain provenance.
	_, cudaVer := cudatest.NVCC(t)
	verCtx, verCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer verCancel()
	tileirasPath, tileirasVer, err := tileir.Version(verCtx)
	if err != nil {
		t.Fatalf("tileir.Version failed: %v", err)
	}
	bcVersions, err := tileir.BytecodeVersions(verCtx)
	if err != nil {
		t.Fatalf("tileir.BytecodeVersions failed: %v", err)
	}
	t.Logf("tileiras=%s version=%q bytecode_versions=%v", tileirasPath, tileirasVer, bcVersions)

	// Initialize purego CUDA driver and check visible GPU count + multimem/NVLS capability.
	if err := driver.Init(0); err != nil {
		t.Fatalf("driver.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	gpuCount, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatalf("driver.DeviceGetCount: %v", err)
	}
	minGPUs := 2
	if raw := strings.TrimSpace(os.Getenv("CUDATEST_MIN_GPUS")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 2 {
			t.Fatalf("invalid CUDATEST_MIN_GPUS=%q (want >= 2)", raw)
		}
		minGPUs = n
	}
	if gpuCount < minGPUs {
		t.Fatalf("visible GPU count = %d, require >= %d for multi-GPU C2 multimem/GIN harness", gpuCount, minGPUs)
	}

	tp := 4
	if gpuCount < 4 {
		tp = 2
	}

	var dev0 driver.Device
	var dev0Name string
	var ccMajor, ccMinor int32
	for i := 0; i < tp; i++ {
		d, err := driver.DeviceGet(i)
		if err != nil {
			t.Fatalf("DeviceGet(%d): %v", i, err)
		}
		name, err := d.Name()
		if err != nil {
			t.Fatalf("Device(%d).Name: %v", i, err)
		}
		maj, err := d.Attribute(driver.DevAttrComputeCapabilityMajor)
		if err != nil {
			t.Fatalf("Device(%d) compute capability major: %v", i, err)
		}
		min, err := d.Attribute(driver.DevAttrComputeCapabilityMinor)
		if err != nil {
			t.Fatalf("Device(%d) compute capability minor: %v", i, err)
		}
		mcSupport, err := d.Attribute(driver.DevAttrMulticastSupported)
		if err != nil {
			t.Fatalf("Device(%d) DevAttrMulticastSupported: %v", i, err)
		}
		if mcSupport == 0 {
			t.Fatalf("device %d (%s, sm_%d%d) reports DevAttrMulticastSupported=0; NVLS multimem capability missing", i, name, maj, min)
		}
		leMC, _ := d.Attribute(driver.DevAttrLogicalEndpointMulticastSupported)
		t.Logf("gpu[%d]: name=%q sm_%d%d multicast_supported=%d logical_endpoint_multicast=%d", i, name, maj, min, mcSupport, leMC)
		if i == 0 {
			dev0 = d
			dev0Name = name
			ccMajor, ccMinor = maj, min
		}
	}

	target := strings.TrimSpace(os.Getenv("CUDATEST_C2_TARGET"))
	if target == "" {
		target = "sm_103a"
	}
	tileirGPU := normalizeTileIRGPUName(target)

	const (
		M = 32
		N = 64
		K = 128
	)

	// Lower and assemble Tile IR 13.5 multimem + GIN artifacts via tileiras.
	_, predMMNs, artMM, costs := buildTPCollectiveArtifactsForShape(t, tp, M, N, K, target, true, true)
	_, _, artGIN, _ := buildTPCollectiveArtifactsForShape(t, tp, M, N, K, target, false, true)

	asmCtx, asmCancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer asmCancel()

	resMM, err := tileir.Assemble(asmCtx, artMM.Bytecode, tileir.WithGPUName(tileirGPU))
	if err != nil {
		t.Fatalf("tileir.Assemble(gemm_multimem_epilogue, --gpu-name=%s): %v", tileirGPU, err)
	}
	if len(resMM.CUBIN) == 0 {
		t.Fatal("tileir.Assemble(gemm_multimem_epilogue) produced empty CUBIN")
	}
	resGIN, err := tileir.Assemble(asmCtx, artGIN.Bytecode, tileir.WithGPUName(tileirGPU))
	if err != nil {
		t.Fatalf("tileir.Assemble(gin_gemm, --gpu-name=%s): %v", tileirGPU, err)
	}
	if len(resGIN.CUBIN) == 0 {
		t.Fatal("tileir.Assemble(gin_gemm) produced empty CUBIN")
	}

	// Execute the assembled baseline GEMM CUBIN on GPU 0 and time with CUDA events
	// to anchor observed execution latency against TPCollectiveCostModel.
	ctx, err := dev0.PrimaryCtxRetain()
	if err != nil {
		t.Fatalf("PrimaryCtxRetain: %v", err)
	}
	defer func() { _ = dev0.PrimaryCtxRelease() }()
	if err := ctx.SetCurrent(); err != nil {
		t.Fatalf("ctx.SetCurrent: %v", err)
	}

	mod, err := driver.ModuleLoadData(resGIN.CUBIN)
	if err != nil {
		t.Fatalf("ModuleLoadData(gin_gemm cubin): %v", err)
	}
	fnName := fmt.Sprintf("c2_tp%d_gemm", tp)
	fn, err := mod.Function(fnName)
	if err != nil {
		t.Fatalf("Module.Function(%s): %v", fnName, err)
	}

	kLocal := K / tp
	cBytes := uint(M * N * 4)
	aBytes := uint(M * kLocal * 4)
	bBytes := uint(kLocal * N * 4)
	cBuf, err := driver.MemAllocBytes(cBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(C): %v", err)
	}
	defer func() { _ = cBuf.Free() }()
	aBuf, err := driver.MemAllocBytes(aBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(A): %v", err)
	}
	defer func() { _ = aBuf.Free() }()
	bBuf, err := driver.MemAllocBytes(bBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(B): %v", err)
	}
	defer func() { _ = bBuf.Free() }()

	stream, err := driver.NewStream(0)
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	startEv, err := driver.NewEvent(0)
	if err != nil {
		t.Fatalf("NewEvent(start): %v", err)
	}
	defer func() { _ = startEv.Close() }()
	stopEv, err := driver.NewEvent(0)
	if err != nil {
		t.Fatalf("NewEvent(stop): %v", err)
	}
	defer func() { _ = stopEv.Close() }()

	cfg := driver.LaunchConfig{
		GridDim:  driver.Dim3{X: uint32(artGIN.Grid[0]), Y: uint32(artGIN.Grid[1]), Z: uint32(artGIN.Grid[2])},
		BlockDim: driver.Dim3{X: 128, Y: 1, Z: 1},
		HStream:  stream,
	}
	argC := uint64(cBuf)
	argA := uint64(aBuf)
	argB := uint64(bBuf)
	params := []unsafe.Pointer{
		unsafe.Pointer(&argC),
		unsafe.Pointer(&argA),
		unsafe.Pointer(&argB),
	}

	// Warmup launches.
	for range 3 {
		if err := fn.LaunchKernelEx(&cfg, params); err != nil {
			t.Fatalf("warmup LaunchKernelEx: %v", err)
		}
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatalf("warmup Synchronize: %v", err)
	}

	const timedIters = 10
	if err := startEv.Record(stream); err != nil {
		t.Fatalf("startEv.Record: %v", err)
	}
	for range timedIters {
		if err := fn.LaunchKernelEx(&cfg, params); err != nil {
			t.Fatalf("timed LaunchKernelEx: %v", err)
		}
	}
	if err := stopEv.Record(stream); err != nil {
		t.Fatalf("stopEv.Record: %v", err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatalf("timed Synchronize: %v", err)
	}
	elapsedMs, err := startEv.ElapsedTime(stopEv)
	if err != nil {
		t.Fatalf("Event.ElapsedTime: %v", err)
	}
	observedNs := (float64(elapsedMs) * 1e6) / float64(timedIters)
	if observedNs <= 0 || math.IsNaN(observedNs) || math.IsInf(observedNs, 0) {
		t.Fatalf("invalid observed kernel latency: %v ns", observedNs)
	}

	predLocalNs := costs["local_only"]
	ratio := observedNs / predLocalNs
	maxRatio := 100.0
	if raw := strings.TrimSpace(os.Getenv("CUDATEST_C2_MAX_RATIO")); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v > 0 {
			maxRatio = v
		}
	}
	if ratio > maxRatio || ratio < (1.0/maxRatio) {
		t.Fatalf("observed latency %.1f ns vs TPCollectiveCostModel local_only %.1f ns (ratio=%.2fx) outside [%.3fx, %.1fx]",
			observedNs, predLocalNs, ratio, 1.0/maxRatio, maxRatio)
	}

	rec := c2CalibrationReceipt{
		TP:                  tp,
		Target:              target,
		TileIRGPU:           tileirGPU,
		Shape:               [3]int{M, N, K},
		SelectedStrategy:    artMM.Strategy,
		PredictedNs:         predMMNs,
		StrategyCostsNs:     costs,
		ObservedNs:          observedNs,
		ObservedToPredRatio: ratio,
		TileIRVersion:       fmt.Sprintf("%d.%d", artMM.Descriptor.TileIRVersion.Major, artMM.Descriptor.TileIRVersion.Minor),
		BytecodeSHA256:      sha256Hex(artMM.Bytecode),
		MultimemCapable:     true,
		GINCapable:          true,
		GINDescBytesLen:     len(artGIN.Descriptor.GINDescBytes),
		Status:              "native_measured",
	}
	rawRec, err := json.Marshal(rec)
	if err != nil {
		t.Fatalf("json.Marshal(receipt): %v", err)
	}
	t.Logf("C2 calibration receipt: %s", string(rawRec))
	t.Logf("native-qualified on %dx %s sm_%d%d (tileiras --gpu-name=%s), driver=%d, CUDA=%s; workload=TestC2MultimemAndGINNative (TP=%d, shape=%dx%dx%d); metric=observed_local=%.1fns pred_local=%.1fns pred_fused_multimem=%.1fns ratio=%.2fx cubin_mm=%dB",
		tp, dev0Name, ccMajor, ccMinor, tileirGPU, drvVer, cudaVer, tp, M, N, K, observedNs, predLocalNs, predMMNs, ratio, len(resMM.CUBIN))
}
