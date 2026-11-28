//go:build linux

package ptxast_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/replayartifact"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// One oversubscribed launch on a GB10 at ordinal zero. The directory must not exist.
//
//	CUDA_VISIBLE_DEVICES=GPU-ASSIGNED_UUID PTX_CLC_STRESS=1 PTX_CLC_STRESS_RECEIPTS=/absolute/new-directory gpu-lock go test ./x/isa/ptx/ptxast -run '^TestCLCStressNative$' -count=1 -v
func TestCLCStressNative(t *testing.T) {
	if os.Getenv("PTX_CLC_STRESS") != "1" {
		t.Skip("set PTX_CLC_STRESS=1 under gpu-lock to run")
	}
	dir := os.Getenv("PTX_CLC_STRESS_RECEIPTS")
	if !filepath.IsAbs(dir) {
		t.Fatal("set PTX_CLC_STRESS_RECEIPTS to an absolute fresh directory")
	}
	expectedUUID := os.Getenv("CUDA_VISIBLE_DEVICES")
	if !clcStressUUID.MatchString(expectedUUID) {
		t.Fatal("set CUDA_VISIBLE_DEVICES to the assigned GPU UUID")
	}
	lease := cudatest.RequireInheritedLock(t)
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(testdeadline.Context(t), 45*time.Second)
	defer cancel()
	r := clcStressReceipt{
		Target: clcStressTarget, Lease: lease.String(), ExpectedUUID: expectedUUID,
		Artifacts: make(map[string]replayartifact.Ref), Status: "failed",
	}
	err := collectCLCStress(ctx, dir, t.TempDir(), &r)
	if err != nil {
		r.Detail = err.Error()
		if ctx.Err() != nil {
			r.Status = "timeout"
		}
	} else {
		r.Status = "passed"
	}
	if writeErr := writeCLCStressJSON(filepath.Join(dir, "clc-stress.json"), r); writeErr != nil {
		t.Fatal(writeErr)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("GB10 CLC grid %d, occupancy bound %d, exact-once %d, cancellation %s (%d)",
		r.Launch.Grid, r.SMs*r.BlocksPerSM, r.CLC.Completed, r.CLC.Coverage, r.CLC.Cancellations)
}

func collectCLCStress(ctx context.Context, dir, scratch string, r *clcStressReceipt) error {
	source, err := replayartifact.Write(dir, "clc-stress.ptx", []byte(clcStressPTX))
	if err != nil {
		return err
	}
	r.Artifacts["ptx"] = source
	version, err := testdeadline.Command(ctx, "ptxas", "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("ptxas version: %w: %s", err, version)
	}
	r.Assembler = strings.TrimSpace(string(version))
	imagePath := filepath.Join(scratch, "clc-stress.cubin")
	output, err := testdeadline.Command(ctx, "ptxas", "-arch="+clcStressTarget, "-o", imagePath, filepath.Join(dir, source.File)).CombinedOutput()
	if err != nil {
		return fmt.Errorf("assemble CLC stress: %w: %s", err, output)
	}
	image, err := os.ReadFile(imagePath)
	if err != nil {
		return err
	}
	if err := checkLitmusCUBIN(image, clcStressTarget); err != nil {
		return err
	}
	cubin, err := replayartifact.Write(dir, "clc-stress.cubin", image)
	if err != nil {
		return err
	}
	r.Artifacts["cubin"] = cubin
	cmd := testdeadline.Command(ctx, os.Args[0], "-test.run=^TestCLCStressNativeChild$")
	cmd.Env = append(os.Environ(), "PTX_CLC_STRESS_CHILD="+dir, "PTX_CLC_STRESS_CUBIN="+cubin.SHA256)
	output, err = cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("CLC stress device child: %w: %s", err, output)
	}
	if err := readLitmusJSON(filepath.Join(dir, "device.json"), &r.clcStressRun); err != nil {
		return err
	}
	obs, err := verifyCLCStressRun(dir, r)
	if err != nil {
		return err
	}
	r.CLC = &obs
	return nil
}

func TestCLCStressNativeChild(t *testing.T) {
	dir := os.Getenv("PTX_CLC_STRESS_CHILD")
	if os.Getenv("PTX_CLC_STRESS") != "1" || dir == "" {
		t.Skip("native CLC stress subprocess")
	}
	cudatest.RequireInheritedLock(t)
	image, err := replayartifact.Read(dir, replayartifact.Ref{File: "clc-stress.cubin", SHA256: os.Getenv("PTX_CLC_STRESS_CUBIN")})
	if err != nil {
		t.Fatal(err)
	}
	if err := driver.Load(""); err != nil {
		t.Fatal(err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatal(err)
	}
	raw, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatal(err)
	}
	uuid, err := raw.Uuid()
	if err != nil {
		t.Fatal(err)
	}
	deviceUUID := replayartifact.DeviceUUID(uuid.Bytes)
	if expected := os.Getenv("CUDA_VISIBLE_DEVICES"); !clcStressUUID.MatchString(expected) || deviceUUID != expected {
		t.Fatal("ordinal zero does not match the assigned CLC stress device UUID")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 || minor != 1 || name != "NVIDIA GB10" {
		t.Fatalf("GPU at ordinal zero is %q (compute %d.%d), want NVIDIA GB10 (12.1)", name, major, minor)
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	r := clcStressRun{SMs: sms, litmusObservation: litmusObservation{
		Device: name, DeviceUUID: deviceUUID, Driver: version,
	}}
	if err := dev.WithContext(func() error {
		return launchCLCStress(image, &r)
	}); err != nil {
		t.Fatal(err)
	}
	if err := writeCLCStressJSON(filepath.Join(dir, "device.json"), r); err != nil {
		t.Fatal(err)
	}
}

func launchCLCStress(image []byte, r *clcStressRun) error {
	mod, err := driver.ModuleLoadData(image)
	if err != nil {
		return err
	}
	defer mod.Close()
	fn, err := mod.Function("litmus")
	if err != nil {
		return err
	}
	blocks, err := fn.MaxActiveBlocksPerMultiprocessor(1, 0)
	if err != nil {
		return err
	}
	r.BlocksPerSM = int(blocks)
	grid, err := clcStressGrid(r.SMs, r.BlocksPerSM)
	if err != nil {
		return err
	}
	r.Launch = ptxast.LitmusShape{Grid: grid, Block: 1, Cluster: 1}
	r.Observed, err = launchLitmusFunction(fn, ptxast.LitmusReplay{
		LaunchShape: r.Launch, InitialState: map[string][]uint32{"out": make([]uint32, 2*grid+1)},
	})
	return err
}

func writeCLCStressJSON(path string, value any) error {
	body, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(body, '\n'), 0600)
}
