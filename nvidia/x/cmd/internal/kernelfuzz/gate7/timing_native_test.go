package gate7_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/gate7timing"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredartifact"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/scored"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"golang.org/x/sys/unix"
)

func TestGate7TimingSupervisor(t *testing.T) {
	stage := os.Getenv("GATE7_TIMING_SUPERVISOR")
	if stage == "" {
		t.Skip("requires the signed Gate 7 timing supervisor")
	}
	dir := os.Getenv("GATE7_TIMING_OUTPUT")
	if !filepath.IsAbs(dir) {
		t.Fatal("missing absolute supervisor receipt directory")
	}
	data, err := os.ReadFile(filepath.Join(dir, "protocol.json"))
	if err != nil {
		t.Fatal(err)
	}
	protocol, err := gate7timing.CheckProtocol(data)
	if err != nil || fmt.Sprintf("%x", protocol.Digest()) != os.Getenv("GATE7_TIMING_PROTOCOL_SHA256") {
		t.Fatalf("signed protocol pin refused: %v", err)
	}
	switch stage {
	case "holder":
		runTimingHolder(t, dir, protocol)
	case "verify":
		verifyTimingRelease(t, dir, protocol)
	default:
		t.Fatalf("unknown timing supervisor stage %q", stage)
	}
}

func runTimingHolder(t *testing.T, dir string, protocol gate7timing.Protocol) {
	now := time.Now()
	if runtime.GOOS != "linux" || runtime.GOARCH != "arm64" {
		t.Fatal("Gate 7 timing requires linux/arm64 GB10")
	}
	owner, err := lock.Inherited(os.Getenv)
	if err != nil {
		t.Fatal(err)
	}
	leaseID := fmt.Sprintf("%s:%d:%d", owner.Label, owner.PID, owner.Epoch)
	pgid, err := unix.Getpgid(0)
	if err != nil || owner.PGID <= 1 || owner.PGID != pgid || leaseID != os.Getenv("GATE7_TIMING_LEASE_ID") {
		t.Fatal("timing holder identity or process group differs from supervisor")
	}
	// On Linux Python and Go both sample CLOCK_MONOTONIC. Bridge
	// the holder's conservative acquisition point into Go's local time.
	startNS, err := strconv.ParseInt(os.Getenv("GATE7_TIMING_LEASE_START_NS"), 10, 64)
	var raw unix.Timespec
	if err != nil || unix.ClockGettime(unix.CLOCK_MONOTONIC, &raw) != nil {
		t.Fatal("missing supervisor monotonic acquisition point")
	}
	ageNS := raw.Nano() - startNS
	if startNS <= 0 || ageNS < 0 || ageNS >= int64(1000*time.Second) {
		t.Fatal("invalid supervisor lease age")
	}
	leaseStart := now.Add(-time.Duration(ageNS))
	ctx, cancel := context.WithDeadline(t.Context(), leaseStart.Add(1000*time.Second))
	defer cancel()
	start := time.Now()
	artifacts, err := scoredartifact.Build(ctx, scoredartifact.Config{
		Go: os.Getenv("GATE7_TIMING_GO"), CC: os.Getenv("GATE7_TIMING_CC"),
		CXX: os.Getenv("GATE7_TIMING_CXX"), NVCC: os.Getenv("GATE7_TIMING_NVCC"),
		GoCache: os.Getenv("GOCACHE"), GoModCache: os.Getenv("GOMODCACHE"), NVBit: os.Getenv("NVBIT_PATH"),
	})
	build := struct {
		ElapsedNS int64                `json:"elapsed_ns"`
		Pins      *scoredartifact.Pins `json:"pins,omitempty"`
		Error     string               `json:"error,omitempty"`
	}{ElapsedNS: time.Since(start).Nanoseconds()}
	if err != nil {
		build.Error = err.Error()
		writeTimingEvidence(t, dir, "build-artifacts.json", build)
		t.Fatal(err)
	}
	defer func() {
		if err := artifacts.Close(); err != nil {
			t.Error(err)
		}
	}()
	sealed := artifacts.Pins()
	build.Pins = &sealed
	writeTimingEvidence(t, dir, "build-artifacts.json", build)
	pins := gate7timing.Pins{
		Protocol: protocol.Digest(), Runner: timingDigest(t, sealed.HarnessSHA256),
		RouteA: timingDigest(t, sealed.PatchSHA256), NVBit: timingDigest(t, sealed.NVBitSHA256),
		Fixture: timingDigest(t, sealed.FixtureSHA256), Tools: timingDigest(t, sealed.ToolsSHA256),
	}
	cfg, err := protocol.Config(pins, leaseID, leaseStart, filepath.Join(dir, "arms"))
	if err != nil {
		t.Fatal(err)
	}
	writeTimingEvidence(t, dir, "timing-config.json", cfg)
	result, err := gate7timing.Run(t.Context(), cfg, scored.TimingRunner(artifacts))
	writeTimingEvidence(t, dir, "timing-manifest.json", result)
	if err != nil {
		t.Fatal(err)
	}
}

func verifyTimingRelease(t *testing.T, dir string, protocol gate7timing.Protocol) {
	var saved gate7timing.Config
	readTimingEvidence(t, dir, "timing-config.json", &saved)
	arms := filepath.Join(dir, "arms")
	cfg, err := protocol.Config(saved.Pins, saved.LeaseID, saved.LeaseStart, arms)
	if err != nil {
		t.Fatal(err)
	}

	manifest, err := os.ReadFile(filepath.Join(dir, "timing-manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	closurePath := filepath.Join(dir, "closure.json")
	var evidence struct {
		LeaseID           string            `json:"lease_id"`
		LauncherExit      int               `json:"launcher_exit"`
		Released          bool              `json:"released"`
		InventoryVerified bool              `json:"inventory_verified"`
		Files             map[string]string `json:"files"`
		Arms              map[string]string `json:"arms"`
	}
	readTimingEvidence(t, dir, "closure.json", &evidence)
	raw, err := os.ReadFile(closurePath)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"prelease.json", "protocol.json", "holder.json", "launcher.log",
		"launcher.json", "owner-initial.txt", "owner.txt", "before-device.csv", "before-apps.csv", "after-device.csv",
		"after-apps.csv", "build-artifacts.json", "timing-config.json", "timing-manifest.json", "holder.log"} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || fmt.Sprintf("%x", sha256.Sum256(data)) != evidence.Files[name] {
			t.Fatalf("closure digest mismatch for %s: %v", name, err)
		}
	}
	closure := gate7timing.Closure{
		LeaseID: evidence.LeaseID, Evidence: sha256.Sum256(raw), ArmManifest: sha256.Sum256(manifest),
		Released: evidence.Released, ExitCode: evidence.LauncherExit, InventoryVerified: evidence.InventoryVerified,
	}
	if err := gate7timing.VerifyClosure(cfg, manifest, closure); err != nil {
		t.Fatal(err)
	}
	var result gate7timing.Result
	if err := json.Unmarshal(manifest, &result); err != nil {
		t.Fatal(err)
	}
	if len(evidence.Arms) != len(result.Attempts) {
		t.Fatal("closure arm inventory count differs from manifest")
	}
	for _, a := range result.Attempts {
		if evidence.Arms[a.Spec.Instance] != fmt.Sprintf("%x", a.Receipt.Artifacts) {
			t.Fatalf("closure arm digest differs from manifest for %s", a.Spec.Instance)
		}
		if err := scored.VerifyTimingEvidence(t.Context(), filepath.Join(arms, a.Spec.Instance), a.Receipt); err != nil {
			t.Fatalf("verify retained timing arm %s: %v", a.Spec.Instance, err)
		}
	}
}

func timingDigest(t *testing.T, s string) gate7timing.Digest {
	t.Helper()
	var out gate7timing.Digest
	n, err := hex.Decode(out[:], []byte(s))
	if err != nil || n != len(out) || len(s) != hex.EncodedLen(len(out)) {
		t.Fatalf("invalid sealed artifact digest %q", s)
	}
	return out
}

func writeTimingEvidence(t *testing.T, dir, name string, v any) {
	t.Helper()
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	file, err := os.OpenFile(filepath.Join(dir, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	_, err = file.Write(append(raw, '\n'))
	if err := errors.Join(err, file.Sync(), file.Close()); err != nil {
		t.Fatal(err)
	}
}

func readTimingEvidence(t *testing.T, dir, name string, v any) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatal(err)
	}
}
