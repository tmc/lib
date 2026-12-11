// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func TestOwnedActivationKernelSourceHost(t *testing.T) {
	schema, err := OwnedActivationSchema()
	if err != nil {
		t.Fatalf("OwnedActivationSchema: %v", err)
	}
	wantNames := []string{"input", "values_out", "scales_out", "rows", "cols", "row_stride_bytes", "scale_row_stride"}
	wantTypes := []string{"ptr", "ptr", "ptr", "u32", "u32", "u32", "u32"}
	if len(schema.Params) != len(wantNames) || schema.TotalParamBytes != 40 {
		t.Fatalf("unexpected schema: %+v", schema)
	}
	for i, p := range schema.Params {
		if p.Name != wantNames[i] || p.Type != wantTypes[i] || p.IsPointer != (i < 3) {
			t.Fatalf("param[%d] = %+v, want name=%q type=%q isPtr=%v", i, p, wantNames[i], wantTypes[i], i < 3)
		}
	}

	formats := []struct {
		format    ActivationFormat
		wantEntry string
	}{
		{format: ActFormatBF16, wantEntry: "cudaquant_act_bf16"},
		{format: ActFormatFP8PerToken, wantEntry: "cudaquant_act_fp8_per_token"},
		{format: ActFormatMXFP8Block32, wantEntry: "cudaquant_act_mxfp8_block32"},
	}

	for _, tc := range formats {
		t.Run(string(tc.format), func(t *testing.T) {
			src, entry, err := OwnedActivationKernelSource(tc.format)
			if err != nil {
				t.Fatalf("OwnedActivationKernelSource(%q): %v", tc.format, err)
			}
			if entry != tc.wantEntry {
				t.Fatalf("entry = %q, want %q", entry, tc.wantEntry)
			}
			if !strings.Contains(src, "extern \"C\" __global__ void "+tc.wantEntry) {
				t.Fatalf("source missing entry declaration for %q", tc.wantEntry)
			}
			if !strings.Contains(src, "if (row >= rows) return;") {
				t.Fatalf("source for %q missing row bounds check", tc.format)
			}
			for _, param := range wantNames {
				if !strings.Contains(src, param) {
					t.Fatalf("source for %q missing parameter %q", tc.format, param)
				}
			}

			for _, target := range []string{"sm_90", "sm_90a", "sm_100a", "sm_121a"} {
				var compiledFlags []string
				art, err := ownedActivationArtifact(target, tc.format, func(gotSrc string, opts ...nvrtc.Option) (normQuantModule, error) {
					if gotSrc != src {
						t.Fatalf("compiler received mismatched source for %s", tc.format)
					}
					var err error
					compiledFlags, err = nvrtc.CompileFlags(opts...)
					if err != nil {
						t.Fatal(err)
					}
					for _, flag := range []string{"--gpu-architecture=" + target, "-std=c++17"} {
						if !slices.Contains(compiledFlags, flag) {
							t.Fatalf("missing flag %q in %v", flag, compiledFlags)
						}
					}
					return normArtifactFunc(func(gotEntry string, gotSchema cudakernel.Schema, gotTarget string) (*cudakernel.Artifact, error) {
						if gotEntry != tc.wantEntry || gotTarget != target || !reflect.DeepEqual(gotSchema, schema) {
							t.Fatalf("unexpected artifact contract: entry=%q target=%q schema=%+v", gotEntry, gotTarget, gotSchema)
						}
						return cudakernel.NewArtifact(
							cudakernel.KindCUBIN,
							artifactELFFixture(),
							gotEntry,
							gotSchema,
							gotTarget,
							cudakernel.WithResources(cudakernel.ResourceRequirements{AllocatedRegisters: 16}),
							cudakernel.WithToolchain("host-fixture"),
						)
					}), nil
				})
				if err != nil {
					t.Fatalf("ownedActivationArtifact(%q, %q): %v", target, tc.format, err)
				}
				if art.EntryPoint() != tc.wantEntry || art.Target() != target || art.Kind() != cudakernel.KindCUBIN || !reflect.DeepEqual(art.CompilerOptions(), compiledFlags) {
					t.Fatalf("unexpected sealed artifact: %+v", art)
				}
			}
		})
	}

	for _, badFormat := range []ActivationFormat{"", "fp16", "q4_0"} {
		if _, _, err := OwnedActivationKernelSource(badFormat); err == nil {
			t.Fatalf("OwnedActivationKernelSource(%q) succeeded, want error", badFormat)
		}
		if _, err := OwnedActivationArtifact("sm_90a", badFormat); err == nil {
			t.Fatalf("OwnedActivationArtifact(sm_90a, %q) succeeded, want error", badFormat)
		}
	}

	for _, badTarget := range []string{"", "compute_90", "sm_80", "sm_89", "12.1", "sm_121a\x00"} {
		if _, err := OwnedActivationArtifact(badTarget, ActFormatBF16); err == nil {
			t.Fatalf("OwnedActivationArtifact(%q, ActFormatBF16) succeeded, want error", badTarget)
		}
	}
	for _, goodTarget := range []string{"sm_90", "sm_90a", "sm_100a", "sm_103a", "sm_120a", "sm_120f", "sm_121a"} {
		if !validOwnedActivationTarget(goodTarget) {
			t.Fatalf("validOwnedActivationTarget(%q) = false, want true", goodTarget)
		}
	}

	compileErr := errors.New("synthetic compile failure")
	if _, err := ownedActivationArtifact("sm_121a", ActFormatBF16, func(string, ...nvrtc.Option) (normQuantModule, error) {
		return nil, compileErr
	}); !errors.Is(err, compileErr) {
		t.Fatalf("ownedActivationArtifact error = %v, want %v", err, compileErr)
	}

	validLayout, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout: %v", err)
	}
	validInput := make([]float32, validLayout.Rows*validLayout.Cols)
	if _, err := LaunchOwnedActivationQuant(context.Background(), nil, nil, "sm_90a", validInput, validLayout); err == nil || !strings.Contains(err.Error(), "nil cuda device") {
		t.Fatalf("LaunchOwnedActivationQuant(ctx, nil, nil, ...) err = %v, want nil cuda device error", err)
	}
	if _, err := LaunchOwnedActivationQuant(nil, nil, nil, "sm_90a", validInput, validLayout); err == nil {
		t.Fatal("LaunchOwnedActivationQuant(nil, ...) succeeded, want error")
	}
	if _, err := LaunchOwnedActivationQuant(context.Background(), nil, nil, "sm_80", validInput, validLayout); err == nil {
		t.Fatal("LaunchOwnedActivationQuant with invalid target succeeded, want error")
	}
	if _, err := LaunchOwnedActivationQuant(context.Background(), nil, nil, "sm_90a", validInput[:1], validLayout); err == nil {
		t.Fatal("LaunchOwnedActivationQuant with mismatched input length succeeded, want error")
	}
	if _, err := LaunchDeviceActivationQuant(context.Background(), nil, nil, "sm_90a", cuda.Slice[float32]{}, validLayout); err == nil || !strings.Contains(err.Error(), "nil cuda device") {
		t.Fatalf("LaunchDeviceActivationQuant(ctx, nil, nil, ...) err = %v, want nil cuda device error", err)
	}
	if _, err := LaunchDeviceActivationQuant(nil, nil, nil, "sm_90a", cuda.Slice[float32]{}, validLayout); err == nil {
		t.Fatal("LaunchDeviceActivationQuant(nil, ...) succeeded, want error")
	}
	if _, err := LaunchDeviceActivationQuant(context.Background(), nil, nil, "sm_80", cuda.Slice[float32]{}, validLayout); err == nil {
		t.Fatal("LaunchDeviceActivationQuant with invalid target succeeded, want error")
	}
	if _, err := LaunchDeviceActivationQuant(context.Background(), nil, nil, "sm_90a", cuda.Slice[float32]{}, ActivationLayout{}); err == nil {
		t.Fatal("LaunchDeviceActivationQuant with invalid layout succeeded, want error")
	}
}

func TestNativeOwnedActivationQuantReference(t *testing.T) {
	if os.Getenv("CUDAQUANT_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDAQUANT_NATIVE=1 required")
	}
	target := os.Getenv("CUDAQUANT_TARGET")
	if _, _, ok := normNativeCapability(target); !ok {
		t.Fatal("CUDAQUANT_TARGET must name sm_90, sm_90a, sm_100a or sm_121a")
	}
	ordinal, err := strconv.Atoi(os.Getenv("CUDAQUANT_DEVICE"))
	if err != nil || ordinal < 0 {
		t.Fatal("CUDAQUANT_DEVICE must name an explicit ordinal")
	}
	lockCtx, cancelLock := context.WithTimeout(context.Background(), time.Minute)
	defer cancelLock()
	lease, err := lock.Acquire(lockCtx, lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatal(err)
	}
	var dev *cuda.Device
	var stream *cuda.Stream
	var rawModules []driver.Module
	var modules []*cuda.Module
	var inputs []cuda.Slice[float32]
	var outputs []cuda.Slice[byte]
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		if stream != nil {
			if err := stream.Synchronize(ctx); err != nil {
				t.Errorf("retain native resources after wait failure: %v", err)
				return
			}
		}
		for _, m := range modules {
			if m != nil {
				if err := m.Close(); err != nil {
					t.Error(err)
					return
				}
			}
		}
		for _, raw := range rawModules {
			if raw != 0 {
				rawMod := raw
				if err := dev.WithContext(func() error {
					return rawMod.Close()
				}); err != nil {
					t.Error(err)
					return
				}
			}
		}
		if stream != nil {
			if err := stream.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		for _, b := range inputs {
			if err := b.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		for _, b := range outputs {
			if err := b.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		if dev != nil {
			if err := dev.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		if err := lease.Release(); err != nil {
			t.Error(err)
		}
	})

	dev, err = cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if !normNativeDeviceMatches(target, major, minor) {
		t.Fatalf("device SM%d%d differs from %s", major, minor, target)
	}
	stream, err = dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	rtcMajor, rtcMinor, err := rawnvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	uuid, err := dev.Raw().Uuid()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device=%d uuid=%v target=%s driver=%d nvrtc=%d.%d lease=%+v", ordinal, uuid, target, version, rtcMajor, rtcMinor, lease.Owner())

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	// The second shape gives LaunchDeviceActivationQuant four warps per row.
	for _, shape := range []struct{ rows, cols int }{{4, 64}, {3, 2080}} {
		rows, cols := shape.rows, shape.cols
		hostInput := make([]float32, rows*cols)
		for i := range hostInput {
			sign := 1.0
			if i%3 == 1 {
				sign = -1.0
			}
			hostInput[i] = float32(sign * (math.Sin(float64(i+1)*0.19)*24.0 + 0.75))
		}

		formats := []ActivationFormat{
			ActFormatBF16,
			ActFormatFP8PerToken,
			ActFormatMXFP8Block32,
		}

		for _, format := range formats {
			layout, err := NewActivationLayout(format, rows, cols, RoundNearestEven)
			if err != nil {
				t.Fatal(err)
			}
			// Add 32 bytes of row padding to exercise non-trivial RowStrideBytes zeroing.
			layout.RowStrideBytes += 32
			if err := layout.Validate(); err != nil {
				t.Fatal(err)
			}

			ref, err := QuantizeActivation(hostInput, layout)
			if err != nil {
				t.Fatal(err)
			}

			wantScales := ownedActivationScaleBytes(ref)

			artifact, err := OwnedActivationArtifact(target, format)
			if err != nil {
				t.Fatal(err)
			}
			raw, err := artifact.Load(dev)
			if err != nil {
				t.Fatal(err)
			}
			rawModules = append(rawModules, raw)
			module, err := cuda.OwnModule(dev, raw)
			if err != nil {
				t.Fatal(err)
			}
			rawModules[len(rawModules)-1] = 0
			modules = append(modules, module)

			kernel, err := module.Function(artifact.EntryPoint())
			if err != nil {
				t.Fatal(err)
			}

			inDev, err := cuda.Alloc[float32](dev, len(hostInput))
			inputs = append(inputs, inDev)
			if err != nil {
				t.Fatal(err)
			}
			if err := inDev.CopyFromHost(hostInput); err != nil {
				t.Fatal(err)
			}

			valuesStorage, err := cuda.Alloc[byte](dev, len(ref.Values)+64)
			outputs = append(outputs, valuesStorage)
			if err != nil {
				t.Fatal(err)
			}
			valuesGuard := bytes.Repeat([]byte{0xa5}, valuesStorage.Len())
			if err := valuesStorage.CopyFromHost(valuesGuard); err != nil {
				t.Fatal(err)
			}
			valuesOut := valuesStorage.Slice(32, 32+len(ref.Values))

			scalesStorage, err := cuda.Alloc[byte](dev, len(wantScales)+64)
			outputs = append(outputs, scalesStorage)
			if err != nil {
				t.Fatal(err)
			}
			scalesGuard := bytes.Repeat([]byte{0xa5}, scalesStorage.Len())
			if err := scalesStorage.CopyFromHost(scalesGuard); err != nil {
				t.Fatal(err)
			}
			scalesOut := scalesStorage.Slice(32, 32+len(wantScales))

			args := []any{
				inDev,
				valuesOut,
				scalesOut,
				uint32(layout.Rows),
				uint32(layout.Cols),
				uint32(layout.RowStrideBytes),
				uint32(layout.ScaleStride),
			}
			if _, err := artifact.Schema().Pack(args...); err != nil {
				t.Fatal(err)
			}
			// Launch rows+1 CTAs to exercise the generated row < rows bounds check.
			if err := cuda.OwnedKernel(kernel).Grid(uint32(layout.Rows+1), 1, 1).Block(32, 1, 1).On(stream).Launch(args...); err != nil {
				t.Fatal(err)
			}
			if err := stream.Synchronize(ctx); err != nil {
				t.Fatal(err)
			}

			valuesReadback := make([]byte, valuesStorage.Len())
			if err := valuesStorage.CopyToHost(valuesReadback); err != nil {
				t.Fatal(err)
			}
			for i := range 32 {
				if valuesReadback[i] != 0xa5 || valuesReadback[len(valuesReadback)-1-i] != 0xa5 {
					t.Fatalf("%s: values guard byte overwritten at offset %d", format, i)
				}
			}
			gotValues := valuesReadback[32 : 32+len(ref.Values)]
			if !bytes.Equal(gotValues, ref.Values) {
				t.Fatalf("%s: values mismatch:\ngot:  %x\nwant: %x", format, gotValues, ref.Values)
			}

			scalesReadback := make([]byte, scalesStorage.Len())
			if err := scalesStorage.CopyToHost(scalesReadback); err != nil {
				t.Fatal(err)
			}
			for i := range 32 {
				if scalesReadback[i] != 0xa5 || scalesReadback[len(scalesReadback)-1-i] != 0xa5 {
					t.Fatalf("%s: scales guard byte overwritten at offset %d", format, i)
				}
			}
			gotScales := scalesReadback[32 : 32+len(wantScales)]
			if !bytes.Equal(gotScales, wantScales) {
				t.Fatalf("%s: scales mismatch:\ngot:  %x\nwant: %x", format, gotScales, wantScales)
			}

			// Mutated-byte negative control must fail comparison.
			gotValues[len(gotValues)-1] ^= 0x01
			if bytes.Equal(gotValues, ref.Values) {
				t.Fatalf("%s: accepted mutated values output", format)
			}

			launchedDevAct, err := LaunchDeviceActivationQuant(ctx, dev, stream, target, inDev, layout)
			if err != nil {
				t.Fatalf("%s: LaunchDeviceActivationQuant: %v", format, err)
			}
			if launchedDevAct.Released() || launchedDevAct.Values.Ptr() == 0 {
				t.Fatalf("%s: unexpected DeviceActivation state: %+v", format, launchedDevAct)
			}
			copiedAct, err := launchedDevAct.CopyToHost()
			if err != nil {
				_ = launchedDevAct.Release()
				t.Fatalf("%s: launchedDevAct.CopyToHost: %v", format, err)
			}
			if !bytes.Equal(copiedAct.Values, ref.Values) || !bytes.Equal(ownedActivationScaleBytes(copiedAct), wantScales) {
				_ = launchedDevAct.Release()
				t.Fatalf("%s: DeviceActivation.CopyToHost mismatch against host reference", format)
			}
			if err := copiedAct.Release(); err != nil {
				t.Fatalf("%s: copiedAct.Release: %v", format, err)
			}
			if err := launchedDevAct.Release(); err != nil {
				t.Fatalf("%s: launchedDevAct.Release: %v", format, err)
			}
			if !launchedDevAct.Released() {
				t.Fatalf("%s: launchedDevAct.Released() == false after Release", format)
			}

			launchedAct, err := LaunchOwnedActivationQuant(ctx, dev, stream, target, hostInput, layout)
			if err != nil {
				t.Fatalf("%s: LaunchOwnedActivationQuant: %v", format, err)
			}
			if !bytes.Equal(launchedAct.Values, ref.Values) || !bytes.Equal(ownedActivationScaleBytes(launchedAct), wantScales) {
				t.Fatalf("%s: LaunchOwnedActivationQuant output mismatch against host reference", format)
			}
			if err := launchedAct.Release(); err != nil {
				t.Fatalf("%s: launchedAct.Release: %v", format, err)
			}

			t.Logf("format=%s entry=%s artifact=%s rows=%d cols=%d stride=%d scale_stride=%d values_bytes=%d scales_bytes=%d exact=true guards=preserved",
				format, artifact.EntryPoint(), artifact.Digest(), layout.Rows, layout.Cols, layout.RowStrideBytes, layout.ScaleStride, len(ref.Values), len(wantScales))
		}
	}
}

func ownedActivationScaleBytes(act *OwnedActivation) []byte {
	switch act.Layout.Format {
	case ActFormatFP8PerToken:
		buf := make([]byte, len(act.FP32Scales)*4)
		for i, s := range act.FP32Scales {
			binary.LittleEndian.PutUint32(buf[i*4:i*4+4], math.Float32bits(s))
		}
		return buf
	case ActFormatMXFP8Block32:
		return append([]byte(nil), act.UE8M0Scales...)
	default:
		return nil
	}
}
