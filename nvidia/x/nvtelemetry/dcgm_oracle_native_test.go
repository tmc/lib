package nvtelemetry

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func TestNativeTelemetryDCGMOracle(t *testing.T) {
	if os.Getenv("NVTELEMETRY_NATIVE_TEST") != "1" && os.Getenv("CUDATEST_NATIVE") != "1" {
		t.Skip("skipping native telemetry oracle test; set NVTELEMETRY_NATIVE_TEST=1 to run")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" && os.Getenv("NVTELEMETRY_ALLOW_UNLOCKED") != "1" {
		t.Fatal("NVTELEMETRY_NATIVE_TEST=1 requires running under gpu-lock (GPU_LOCK_HELD must be set)")
	}
	_, _ = cudatest.NVCC(t)

	if err := nvml.Load(""); err != nil {
		t.Fatalf("nvml.Load: %v", err)
	}
	if err := nvml.Init(); err != nil {
		_ = nvml.Close()
		t.Fatalf("nvml.Init: %v", err)
	}
	t.Cleanup(func() {
		_ = nvml.Shutdown()
		_ = nvml.Close()
	})

	gpuIndex := 0
	if raw := strings.TrimSpace(os.Getenv("NVTELEMETRY_ORACLE_GPU_INDEX")); raw != "" {
		if idx, err := strconv.Atoi(raw); err == nil && idx >= 0 {
			gpuIndex = idx
		}
	} else if cvd := strings.TrimSpace(os.Getenv("CUDA_VISIBLE_DEVICES")); cvd != "" {
		first := strings.Split(cvd, ",")[0]
		if idx, err := strconv.Atoi(strings.TrimSpace(first)); err == nil && idx >= 0 {
			gpuIndex = idx
		}
	}

	dev, err := nvml.NewDeviceByIndex(uint32(gpuIndex))
	if err != nil {
		t.Fatalf("nvml.NewDeviceByIndex(%d): %v", gpuIndex, err)
	}
	sampler, err := NewNVMLSampler(RealClock{}, dev)
	if err != nil {
		t.Fatalf("NewNVMLSampler: %v", err)
	}
	metas := sampler.Devices()
	if len(metas) != 1 {
		t.Fatalf("expected 1 device metadata, got %d", len(metas))
	}
	meta := metas[0]

	ctx := testdeadline.Context(t)

	// Sample nvtelemetry immediately before and after the oracle polling window.
	beforeReadings, err := sampler.Sample(ctx)
	if err != nil {
		t.Fatalf("sampler.Sample(before): %v", testdeadline.Err(ctx, err))
	}

	smiSample, err := QueryNvidiaSMIOracle(ctx, gpuIndex)
	if err != nil {
		t.Fatalf("QueryNvidiaSMIOracle(%d): %v", gpuIndex, testdeadline.Err(ctx, err))
	}
	dcgmSample, err := QueryDCGMDmonOracle(ctx, gpuIndex)
	if err != nil {
		t.Fatalf("QueryDCGMDmonOracle(%d): %v", gpuIndex, testdeadline.Err(ctx, err))
	}

	afterReadings, err := sampler.Sample(ctx)
	if err != nil {
		t.Fatalf("sampler.Sample(after): %v", testdeadline.Err(ctx, err))
	}

	hostLabel := fmt.Sprintf("gpu[%d] %s (%s) drv=%s", gpuIndex, meta.Model, meta.UUID, meta.DriverVersion)
	comps, cmpErr := CompareOracleSamples(beforeReadings, afterReadings, smiSample, dcgmSample)
	table := FormatOracleComparisonTable(hostLabel, comps)
	t.Log("\n" + table)
	if cmpErr != nil {
		t.Fatalf("CompareOracleSamples failed: %v", cmpErr)
	}

	// Negative control on live readings: unit conversion error (W vs mW, factor 1000x) must fail.
	corrupted := append([]Reading(nil), afterReadings...)
	for i := range corrupted {
		if corrupted[i].Name == MetricPowerUsageMW && corrupted[i].IsAvailable() {
			corrupted[i].IntValue /= 1000
			corrupted[i].Value /= 1000.0
		}
	}
	if _, err := CompareOracleSamples(corrupted, corrupted, smiSample, dcgmSample); !errors.Is(err, ErrOracleDivergence) {
		t.Fatalf("expected ErrOracleDivergence when power_milliwatts is corrupted by 1000x (W vs mW), got %v", err)
	}
}
