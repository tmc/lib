package gate7_test

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/calibrationplan"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// TestNativeCalibration observes the same fixed fixture in two fresh
// processes, one per tool, on GB10 under an allocated gpu-lock lease.
func TestNativeCalibration(t *testing.T) {
	refuseCoattach(t)
	if os.Getenv("GATE7_NATIVE") != "1" {
		t.Skip("set GATE7_NATIVE=1 inside a GB10 calibration lease")
	}
	testNativeCalibration(t)
}

func refuseCoattach(t *testing.T) {
	t.Helper()
	if err := coattachEnv(os.Getenv); err != nil {
		t.Fatal(err)
	}
}

func coattachEnv(getenv func(string) string) error {
	for _, key := range []string{"GATE7_ATTACH_DIAGNOSTIC", "GATE7_ORDER_DIAGNOSTIC"} {
		if getenv(key) == "1" {
			return fmt.Errorf("%s requests co-attachment; refused before CUDA initialization; see %s", key, calibrationplan.HistoricalReport)
		}
	}
	return nil
}

// Retain the old test names so a targeted legacy invocation refuses explicitly.
func TestNativeAttachDiagnostic(t *testing.T) {
	refuseCoattach(t)
	t.Skip("legacy diagnostic disabled")
}

func TestNativeAttachOrder(t *testing.T) {
	refuseCoattach(t)
	t.Skip("legacy diagnostic disabled")
}

func testNativeCalibration(t *testing.T) {
	t.Helper()
	lease, err := lock.Inherited(os.Getenv)
	if err != nil {
		t.Fatalf("check inherited gpu-lock: %v", err)
	}
	if runtime.GOOS != "linux" || runtime.GOARCH != "arm64" {
		t.Fatal("Gate 7 native calibration requires linux/arm64 GB10")
	}
	receiptDir := os.Getenv("GATE7_RECEIPTS")
	if !filepath.IsAbs(receiptDir) {
		t.Fatal("GATE7_RECEIPTS must name an unused absolute path")
	}
	if err := os.Mkdir(receiptDir, 0o700); err != nil {
		t.Fatalf("create calibration receipt directory: %v", err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	launchCommand := func(name string, cmd *exec.Cmd) []byte {
		t.Helper()
		log := filepath.Join(receiptDir, name+".log")
		out, err := cmd.CombinedOutput()
		if saveErr := os.WriteFile(log, out, 0o600); saveErr != nil {
			t.Fatalf("%s: retain output: %v (command error: %v)", name, saveErr, err)
		}
		if err != nil {
			t.Fatalf("%s: %v; output in %s\n%s", name, err, log, out)
		}
		return out
	}

	dir := t.TempDir()
	nvcc, _ := cudatest.NVCC(t)
	const arch = "sm_121a"
	launchCommand("nvcc-version", exec.CommandContext(ctx, nvcc, "--version"))
	inventory := launchCommand("gpu-inventory", exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"))
	head := launchCommand("head", exec.CommandContext(ctx, "git", "rev-parse", "HEAD"))
	status := launchCommand("status", exec.CommandContext(ctx, "git", "status", "--porcelain"))
	if len(status) != 0 {
		t.Fatalf("calibration requires a clean checkout, got:\n%s", status)
	}
	t.Logf("Gate 7 calibration %s on %s under %s", strings.TrimSpace(string(head)), strings.TrimSpace(string(inventory)), lease)

	tool, err := nvbitcov.BuildTool(ctx, nvbitcov.BuildConfig{OutDir: dir, Arch: arch, NVCC: nvcc})
	if err != nil {
		t.Fatalf("build NVBit coverage tool: %v", err)
	}
	patch, info, err := sanpatch.CompilePatchCubin(ctx, nvcc, arch, dir)
	if err != nil {
		t.Fatalf("build Route A patch: %v", err)
	}
	patchPath := filepath.Join(dir, "route-a.cubin")
	if err := os.WriteFile(patchPath, patch, 0o600); err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(dir, "fixture.cu")
	if err := os.WriteFile(source, []byte(calibrationFixture), 0o600); err != nil {
		t.Fatal(err)
	}
	fixture := filepath.Join(dir, "fixture.cubin")
	launchCommand("fixture-build", exec.CommandContext(ctx, nvcc, "-arch="+arch, "--cubin", "-o", fixture, source))
	archive := filepath.Join(dir, "harness.a")
	launchCommand("archive-build", exec.CommandContext(ctx, "go", "build", "-buildmode=c-archive", "-o", archive, "./calibrate"))
	pkgDir, err := nvbitcov.PackageDir()
	if err != nil {
		t.Fatal(err)
	}
	harness := filepath.Join(dir, "calibrate")
	launchCommand("harness-link", exec.CommandContext(ctx, "c++", "-O2", filepath.Join(pkgDir, "tool", "carchive_main.cpp"), archive, "-lpthread", "-ldl", "-o", harness))

	manifest := struct {
		Head      string            `json:"head"`
		Arch      string            `json:"arch"`
		Inventory string            `json:"physical_gpu_inventory"`
		Lease     string            `json:"lease"`
		Patch     string            `json:"patch_symbol"`
		SHA256    map[string]string `json:"sha256"`
		Completed map[string]int    `json:"completed,omitempty"`
		Status    map[string]string `json:"status,omitempty"`
	}{
		Head: strings.TrimSpace(string(head)), Arch: arch, Inventory: strings.TrimSpace(string(inventory)),
		Lease: lease.String(), Patch: info.SymbolName, SHA256: make(map[string]string),
		Completed: make(map[string]int), Status: make(map[string]string),
	}
	for _, path := range []string{tool, patchPath, fixture, harness} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		manifest.SHA256[filepath.Base(path)] = fmt.Sprintf("%x", sha256.Sum256(data))
	}
	writeManifest := func() {
		t.Helper()
		data, err := json.MarshalIndent(manifest, "", "  ")
		if err != nil {
			t.Error(err)
			return
		}
		if err := os.WriteFile(filepath.Join(receiptDir, "manifest.json"), append(data, '\n'), 0o600); err != nil {
			t.Error(err)
		}
	}
	writeManifest()
	defer writeManifest()

	plan := pinnedPlan(manifest.SHA256[filepath.Base(fixture)])
	writeCalibrationJSON(t, receiptDir, "plan.json", plan)
	for _, role := range []launchjoin.Role{launchjoin.RouteA, launchjoin.NVBit} {
		name := string(role)
		t.Run(name, func(t *testing.T) {
			manifest.Status[name] = "receipt unverified"
			runDir := filepath.Join(receiptDir, name)
			cmd := exec.CommandContext(ctx, harness, fixture, patchPath, name, runDir)
			cmd.Env = calibrationChildEnv(os.Environ(), tool, filepath.Join(runDir, "live.cov"), name, true)
			out, runErr := cmd.CombinedOutput()
			log := fmt.Appendf(nil, "%s\n%s\n%s",
				attachenv.Describe("parent", os.Getenv), attachenv.Describe("exec", envLookup(cmd.Env)), out)
			if err := os.WriteFile(filepath.Join(receiptDir, name+".log"), log, 0o600); err != nil {
				t.Fatal(err)
			}
			if runErr != nil {
				manifest.Status[name] = runErr.Error()
				t.Fatalf("sequence %s: %v\n%s", name, runErr, out)
			}
			if err := checkAttachTelemetry(name, string(out)); err != nil {
				t.Fatal(err)
			}
			receipt, err := readPassSamples(filepath.Join(runDir, "samples.jsonl"), role, plan.FixtureSHA256)
			if err != nil {
				t.Fatal(err)
			}
			writeCalibrationJSON(t, receiptDir, name+".json", receipt)
			manifest.Completed[name] = len(receipt.Launches)
			manifest.Status[name] = "pass"
		})
	}
	joined, err := joinCalibrationReceipts(receiptDir)
	if err != nil {
		manifest.Status["join"] = err.Error()
		t.Fatal(err)
	}
	writeCalibrationJSON(t, receiptDir, "joined.json", joined)
	manifest.Status["join"] = "pass"
}

func pinnedPlan(fixtureSHA256 string) launchjoin.Plan {
	plan := launchjoin.Plan{FixtureSHA256: fixtureSHA256}
	const schedule = calibrationplan.Schedule
	initial := make([]float32, calibrationplan.ElementCount)
	for i := range initial {
		initial[i] = math.Float32frombits(calibrationplan.PoisonBits)
	}
	for i := range len(schedule) {
		plan.Keys = append(plan.Keys, calibrationplan.Key([3]uint32{2, 1, 1}, [3]uint32{32, 1, 1},
			uint64(i+1), calibrationplan.ElementCount, int32(schedule[i]-'A'), initial))
	}
	return plan
}

func writeCalibrationJSON(t *testing.T, dir, name string, value any) {
	t.Helper()
	raw, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), append(raw, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
}

func joinCalibrationReceipts(dir string) ([]launchjoin.Key, error) {
	var plan launchjoin.Plan
	var routeA, nvbit launchjoin.Receipt
	for _, item := range []struct {
		name   string
		target any
	}{{"plan.json", &plan}, {"route-a.json", &routeA}, {"nvbit.json", &nvbit}} {
		raw, err := os.ReadFile(filepath.Join(dir, item.name))
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, item.target); err != nil {
			return nil, fmt.Errorf("read %s: %w", item.name, err)
		}
	}
	return launchjoin.Join(plan, routeA, nvbit)
}

func readPassSamples(path string, role launchjoin.Role, fixtureSHA256 string) (launchjoin.Receipt, error) {
	f, err := os.Open(path)
	if err != nil {
		return launchjoin.Receipt{}, err
	}
	defer f.Close()
	receipt := launchjoin.Receipt{Role: role, FixtureSHA256: fixtureSHA256, ExpectedLaunches: uint64(len(calibrationplan.Schedule))}
	sc := bufio.NewScanner(f)
	var previous *nvbitcov.CoverageMap
	var first gate7.Feedback
	for sc.Scan() {
		var row struct {
			Key             launchjoin.Key `json:"key"`
			FixtureSHA256   string         `json:"fixture_sha256"`
			Launch          uint64         `json:"launch"`
			Mode            string         `json:"mode"`
			WithoutSanpatch bool           `json:"without_sanpatch"`
			Snapshot        string         `json:"snapshot"`
			SHA256          string         `json:"snapshot_sha256"`
			Accesses        uint64         `json:"sanpatch_accesses"`
			Violations      uint64         `json:"sanpatch_violations"`
			FP64Match       bool           `json:"fp64_match"`
			ReferenceMatch  *bool          `json:"reference_match"`
		}
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			return receipt, fmt.Errorf("decode %s: %w", path, err)
		}
		i := len(receipt.Launches)
		if i >= len(calibrationplan.Schedule) || row.FixtureSHA256 != fixtureSHA256 ||
			row.Launch != uint64(i+1) || row.Key.Ordinal != row.Launch ||
			row.Mode != string(calibrationplan.Schedule[i]) || !row.FP64Match ||
			row.Violations != 0 || row.WithoutSanpatch != (role == launchjoin.NVBit) {
			return receipt, fmt.Errorf("invalid record %d in %s", i+1, path)
		}
		if role == launchjoin.RouteA {
			if row.Accesses == 0 || row.Snapshot != "" || row.SHA256 != "" {
				return receipt, fmt.Errorf("invalid Route A witness for launch %d", i+1)
			}
		} else {
			if row.Accesses != 0 || row.Snapshot != fmt.Sprintf("launch-%03d.cov", i+1) ||
				(i == 2 && (row.ReferenceMatch == nil || !*row.ReferenceMatch)) {
				return receipt, fmt.Errorf("invalid NVBit witness for launch %d", i+1)
			}
			raw, err := os.ReadFile(filepath.Join(filepath.Dir(path), row.Snapshot))
			if err != nil {
				return receipt, err
			}
			if fmt.Sprintf("%x", sha256.Sum256(raw)) != row.SHA256 {
				return receipt, fmt.Errorf("launch %d snapshot hash mismatch", i+1)
			}
			current, err := nvbitcov.Parse(bytes.NewReader(raw))
			if err != nil {
				return receipt, err
			}
			delta, err := gate7.LaunchFeedback(calibrationplan.Kernel, previous, current)
			if err != nil {
				return receipt, err
			}
			switch i {
			case 0:
				first = delta
			case 1:
				if slices.EqualFunc(first.Blocks, delta.Blocks, func(a, b uint64) bool {
					return (a != 0) == (b != 0)
				}) {
					return receipt, fmt.Errorf("A and B cover identical basic blocks")
				}
			case 2:
				if !slices.Equal(first.Blocks, delta.Blocks) || !maps.Equal(first.Edges, delta.Edges) {
					return receipt, fmt.Errorf("stored NVBit A replay differs from first A")
				}
			}
			previous = current
		}
		receipt.Launches = append(receipt.Launches, launchjoin.Launch{Key: row.Key, Validated: true})
	}
	if err := sc.Err(); err != nil {
		return receipt, err
	}
	if uint64(len(receipt.Launches)) != receipt.ExpectedLaunches {
		return receipt, fmt.Errorf("%s completed %d launches, want %d", path, len(receipt.Launches), receipt.ExpectedLaunches)
	}
	receipt.Complete = true
	return receipt, nil
}

func calibrationEnv(base []string) []string {
	env := slices.Clone(base)
	env = slices.DeleteFunc(env, func(kv string) bool {
		key, _, _ := strings.Cut(kv, "=")
		switch key {
		case "LD_PRELOAD", "CUDA_INJECTION64_PATH", attachenv.StagedInjection, nvbitcov.EnvOutPath, "NVBITCOV_FLUSH_PER_LAUNCH", "NVBITCOV_KERNEL_FILTER", "NVBITCOV_TRACE_CONTEXT", "NOBANNER":
			return true
		}
		return false
	})
	return append(env, "NOBANNER=1")
}

func envLookup(env []string) func(string) string {
	return func(name string) string {
		for i := len(env) - 1; i >= 0; i-- {
			if key, value, ok := strings.Cut(env[i], "="); ok && key == name {
				return value
			}
		}
		return ""
	}
}

func calibrationChildEnv(base []string, tool, outPath, name string, diagnostic bool) []string {
	env := calibrationEnv(base)
	if name == "attach-route-a" || name == "route-a" {
		return env
	}
	if name != "nvbit" && name != "attach-nvbit" {
		return env
	}
	env = nvbitcov.HarnessEnv(env, tool, outPath, false)
	env = append(env, "NVBITCOV_FLUSH_PER_LAUNCH=1", "NVBITCOV_KERNEL_FILTER=gate7_calibration_probe")
	if diagnostic {
		env = append(env, "NVBITCOV_TRACE_CONTEXT=1")
	}
	return env
}

func checkAttachTelemetry(name, output string) error {
	launches := 1
	if name == "route-a" || name == "nvbit" {
		launches = len(calibrationplan.Schedule)
	}
	type witness struct {
		prefix string
		want   int
	}
	checks := []witness{{"cuda stage=primary context=", 1}, {"nvbit callback=fixture-launch-enter context=", 0}, {"sanpatch callback=launch-begin context=", 0}}
	switch name {
	case "nvbit", "attach-nvbit":
		checks[1].want = launches
	case "route-a", "attach-route-a":
		checks[2].want = launches
	default:
		return fmt.Errorf("unknown telemetry pass %q", name)
	}
	var primary uint64
	for i, check := range checks {
		var observed int
		for line := range strings.SplitSeq(output, "\n") {
			if value, ok := strings.CutPrefix(line, check.prefix); ok {
				handle, err := strconv.ParseUint(value, 0, 64)
				if err != nil || handle == 0 || (i != 0 && handle != primary) {
					return fmt.Errorf("sequence %s: invalid context telemetry %q", name, line)
				}
				if i == 0 {
					primary = handle
				}
				observed++
			}
		}
		if observed != check.want {
			return fmt.Errorf("sequence %s: context telemetry %q count=%d, want %d", name, check.prefix, observed, check.want)
		}
	}
	return nil
}

func TestSerializedCalibrationJoin(t *testing.T) {
	dir := t.TempDir()
	fixtureSHA256 := strings.Repeat("e", 64)
	plan := pinnedPlan(fixtureSHA256)
	writeCalibrationJSON(t, dir, "plan.json", plan)
	routeA := launchjoin.Receipt{Role: launchjoin.RouteA, FixtureSHA256: fixtureSHA256, ExpectedLaunches: uint64(len(plan.Keys)), Complete: true}
	nvbit := routeA
	nvbit.Role = launchjoin.NVBit
	for _, key := range plan.Keys {
		routeA.Launches = append(routeA.Launches, launchjoin.Launch{Key: key, Validated: true})
		nvbit.Launches = append(nvbit.Launches, launchjoin.Launch{Key: key, Validated: true})
	}
	writeCalibrationJSON(t, dir, "route-a.json", routeA)
	writeCalibrationJSON(t, dir, "nvbit.json", nvbit)
	joined, err := joinCalibrationReceipts(dir)
	if err != nil || !slices.Equal(joined, plan.Keys) {
		t.Fatalf("joined = %v, %v; want pinned plan", joined, err)
	}
	nvbit.Launches[1].Key.InputSHA256 = plan.Keys[0].InputSHA256
	writeCalibrationJSON(t, dir, "nvbit.json", nvbit)
	if joined, err := joinCalibrationReceipts(dir); err == nil || len(joined) != 0 {
		t.Fatalf("join with changed B input = %v, %v; want rejection", joined, err)
	}
}

func TestLegacyCoattachEnv(t *testing.T) {
	for _, key := range []string{"GATE7_ATTACH_DIAGNOSTIC", "GATE7_ORDER_DIAGNOSTIC"} {
		t.Run(key, func(t *testing.T) {
			err := coattachEnv(envLookup([]string{key + "=1", "GATE7_NATIVE=1"}))
			if err == nil || !strings.Contains(err.Error(), "refused before CUDA initialization") ||
				!strings.Contains(err.Error(), calibrationplan.HistoricalReport) {
				t.Fatalf("coattachEnv = %v; want legacy refusal with report", err)
			}
		})
	}
}

const calibrationFixture = `// Project-owned numerical fixture. Modes choose different SASS paths.
extern "C" __global__ void gate7_calibration_probe(float* out, int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = static_cast<float>(i + 1);
    if (mode == 0) {
        out[i] = v * 2.0f + 1.0f;
    } else if (mode == 1) {
        float t = v * v;
        out[i] = t - 3.0f;
    } else {
        float acc = v;
        for (int k = 0; k < 4; ++k) {
            acc = acc * 0.5f + 1.0f;
        }
        out[i] = acc;
    }
}
`
