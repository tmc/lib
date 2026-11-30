package gate7_test

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// TestNativeCalibration runs a bounded numerical fixture under both NVBit and
// Route A. Enable only on GB10 under an allocated gpu-lock lease.
func TestNativeCalibration(t *testing.T) {
	if os.Getenv("GATE7_NATIVE") != "1" {
		t.Skip("set GATE7_NATIVE=1 inside a GB10 calibration lease")
	}
	testNativeCalibration(t, false, false)
}

// TestNativeAttachDiagnostic compares one launch of the same fixture in fresh
// sanpatch-only, NVBit-only, and co-attached processes.
func TestNativeAttachDiagnostic(t *testing.T) {
	if os.Getenv("GATE7_ATTACH_DIAGNOSTIC") != "1" {
		t.Skip("set GATE7_ATTACH_DIAGNOSTIC=1 inside an allocated GB10 lease")
	}
	testNativeCalibration(t, true, false)
}

// TestNativeAttachOrder attempts the reverse order with delayed driver injection.
func TestNativeAttachOrder(t *testing.T) {
	if os.Getenv("GATE7_ORDER_DIAGNOSTIC") != "1" {
		t.Skip("set GATE7_ORDER_DIAGNOSTIC=1 inside an allocated GB10 lease")
	}
	testNativeCalibration(t, true, true)
}

func testNativeCalibration(t *testing.T, diagnostic, orderDiagnostic bool) {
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
		Diagnostic bool              `json:"attach_diagnostic,omitempty"`
		Head       string            `json:"head"`
		Arch       string            `json:"arch"`
		Inventory  string            `json:"physical_gpu_inventory"`
		Lease      string            `json:"lease"`
		Patch      string            `json:"patch_symbol"`
		SHA256     map[string]string `json:"sha256"`
		Completed  map[string]int    `json:"completed,omitempty"`
		Status     map[string]string `json:"status,omitempty"`
		Order      map[string]string `json:"observed_order,omitempty"`
	}{
		Diagnostic: diagnostic,
		Head:       strings.TrimSpace(string(head)), Arch: arch, Inventory: strings.TrimSpace(string(inventory)),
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
	if orderDiagnostic {
		manifest.Order = make(map[string]string)
	}
	writeManifest()
	defer writeManifest()
	run := func(t *testing.T, name string, want int) {
		t.Helper()
		runDir := filepath.Join(receiptDir, name)
		cmd := exec.CommandContext(ctx, harness, fixture, patchPath, name, runDir)
		cmd.Env = calibrationChildEnv(os.Environ(), tool, filepath.Join(runDir, "live.cov"), name, diagnostic)
		out, runErr := cmd.CombinedOutput()
		manifest.Status[name] = "receipt unverified"
		if runErr != nil {
			manifest.Status[name] = runErr.Error()
		}
		log := out
		if diagnostic {
			log = fmt.Appendf(nil, "%s\n%s\n%s", attachenv.Describe("parent", os.Getenv), attachenv.Describe("exec", envLookup(cmd.Env)), out)
		}
		if err := os.WriteFile(filepath.Join(receiptDir, name+".log"), log, 0o600); err != nil {
			t.Fatal(err)
		}
		var orderErr error
		if orderDiagnostic {
			orderErr = checkObservedAttachOrder(name, string(out))
			manifest.Order[name] = "observed"
			if orderErr != nil {
				manifest.Order[name] = orderErr.Error()
				t.Error(orderErr)
			}
		}
		n, receiptErr := receiptSamples(filepath.Join(runDir, "samples.jsonl"), name == "ABA", name == "attach-nvbit")
		if orderDiagnostic {
			manifest.Completed[name] = 0
		} else {
			manifest.Completed[name] = n
		}
		if runErr != nil {
			t.Fatalf("sequence %s: %v after %d valid samples (receipt: %v)\n%s", name, runErr, n, receiptErr, out)
		}
		if receiptErr != nil {
			t.Fatalf("sequence %s: %v", name, receiptErr)
		}
		if n != want {
			t.Fatalf("sequence %s completed %d launches, want %d", name, n, want)
		}
		if diagnostic {
			if err := checkAttachTelemetry(name, string(out)); err != nil {
				t.Fatal(err)
			}
		}
		if orderErr == nil {
			manifest.Completed[name] = n
			manifest.Status[name] = "pass"
		}
	}
	if orderDiagnostic {
		for _, name := range []string{"attach-order-preload", "attach-order-injection"} {
			t.Run(name, func(t *testing.T) { run(t, name, 1) })
		}
		return
	}
	if diagnostic {
		for _, name := range []string{"attach-route-a", "attach-nvbit", "attach-both"} {
			t.Run(name, func(t *testing.T) { run(t, name, 1) })
		}
		return
	}
	run(t, "A", 1)
	run(t, "B", 1)
	run(t, "ABA", 67)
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
	if name == "attach-route-a" {
		return env
	}
	if name == "attach-order-injection" {
		env = append(env, attachenv.StagedInjection+"="+tool, nvbitcov.EnvOutPath+"="+outPath)
	} else {
		env = nvbitcov.HarnessEnv(env, tool, outPath, false)
	}
	env = append(env, "NVBITCOV_FLUSH_PER_LAUNCH=1", "NVBITCOV_KERNEL_FILTER=gate7_calibration_probe")
	if diagnostic {
		env = append(env, "NVBITCOV_TRACE_CONTEXT=1")
	}
	return env
}

func checkAttachTelemetry(name, output string) error {
	for _, check := range []struct {
		prefix string
		want   bool
	}{
		{"nvbit callback=fixture-launch-enter context=", name != "attach-route-a"},
		{"cuda stage=primary context=", true},
		{"sanpatch callback=launch-begin context=", name != "attach-nvbit"},
	} {
		var observed bool
		for line := range strings.SplitSeq(output, "\n") {
			if value, ok := strings.CutPrefix(line, check.prefix); ok {
				handle, err := strconv.ParseUint(value, 0, 64)
				if err != nil || handle == 0 {
					return fmt.Errorf("sequence %s: invalid context telemetry %q", name, line)
				}
				observed = true
			}
		}
		if observed != check.want {
			return fmt.Errorf("sequence %s: context telemetry %q present=%t, want %t", name, check.prefix, observed, check.want)
		}
	}
	return nil
}

func receiptSamples(path string, replay, withoutSanpatch bool) (int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	var n int
	for sc.Scan() {
		var record struct {
			Launch          int    `json:"launch"`
			WithoutSanpatch bool   `json:"without_sanpatch"`
			Snapshot        string `json:"snapshot"`
			Accesses        uint64 `json:"sanpatch_accesses"`
			Violations      uint64 `json:"sanpatch_violations"`
			FP64Match       bool   `json:"fp64_match"`
			ReferenceMatch  *bool  `json:"reference_match"`
		}
		if err := json.Unmarshal(sc.Bytes(), &record); err != nil {
			return n, fmt.Errorf("decode receipt %s: %w", path, err)
		}
		if record.Launch != n+1 || record.WithoutSanpatch != withoutSanpatch ||
			record.Violations != 0 || !record.FP64Match ||
			(!withoutSanpatch && record.Accesses == 0) ||
			(withoutSanpatch && (record.Accesses != 0 || record.Snapshot == "")) ||
			(replay && (record.ReferenceMatch == nil || !*record.ReferenceMatch)) {
			return n, fmt.Errorf("invalid record %d in %s", n+1, path)
		}
		n++
	}
	return n, sc.Err()
}

func TestReceiptSamplesRejectsUnverifiedReplay(t *testing.T) {
	path := filepath.Join(t.TempDir(), "samples.jsonl")
	valid := `{"launch":1,"sanpatch_accesses":64,"fp64_match":true,"reference_match":true}`
	unverified := `{"launch":2,"sanpatch_accesses":64,"fp64_match":true}`
	if err := os.WriteFile(path, []byte(valid+"\n"+unverified+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	n, err := receiptSamples(path, true, false)
	if n != 1 || err == nil || !strings.Contains(err.Error(), "invalid record 2") {
		t.Fatalf("receipt samples = %d, %v; want one validated record and a rejection", n, err)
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

func checkObservedAttachOrder(arm, output string) error {
	const (
		nvbit        = "nvbit stage=initialized"
		subscribe    = "sanpatch operation=subscribe "
		enableLaunch = "sanpatch operation=enable-CbDomainLaunch result=0"
		armed        = "cuda stage=injection-armed"
		primary      = "cuda stage=primary context="
	)
	if strings.Count(output, nvbit+"\n") != 1 {
		return fmt.Errorf("%s: expected exactly one NVBit initialization marker", arm)
	}
	markers := []string{nvbit, subscribe, primary}
	if arm == "attach-order-injection" {
		markers = []string{enableLaunch, armed, nvbit, primary}
	}
	for _, marker := range markers {
		i := strings.Index(output, marker)
		if i < 0 {
			return fmt.Errorf("%s: initialization order not observed at %q", arm, marker)
		}
		output = output[i+len(marker):]
	}
	return nil
}

func TestAttachOrderEvidence(t *testing.T) {
	const (
		nvbit     = "nvbit stage=initialized\n"
		subscribe = "sanpatch operation=subscribe result=10\n"
		domain    = "sanpatch operation=enable-CbDomainLaunch result=0\n"
		armed     = "cuda stage=injection-armed\n"
		primary   = "cuda stage=primary context=0x7\n"
	)
	for _, tt := range []struct {
		name, arm, output string
		ok                bool
	}{
		{"forward", "attach-order-preload", nvbit + subscribe + primary, true},
		{"reversed", "attach-order-injection", domain + armed + nvbit + primary, true},
		{"preloaded-by-mistake", "attach-order-injection", nvbit + domain + armed + primary, false},
		{"duplicate-init", "attach-order-injection", nvbit + domain + armed + nvbit + primary, false},
		{"injection-not-observed", "attach-order-injection", domain + armed + primary, false},
		{"initialized-after-primary", "attach-order-injection", domain + armed + primary + nvbit, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := checkObservedAttachOrder(tt.arm, tt.output); (err == nil) != tt.ok {
				t.Fatalf("checkObservedAttachOrder: %v, want success=%v", err, tt.ok)
			}
		})
	}
}

func TestAttachOrderEnv(t *testing.T) {
	env := envLookup(calibrationChildEnv([]string{"LD_PRELOAD=/stale", "CUDA_INJECTION64_PATH=/stale", attachenv.StagedInjection + "=/stale"}, "/fixture/tool.so", "/fixture/live.cov", "attach-order-injection", true))
	if err := attachenv.CheckInjection(env); err != nil {
		t.Fatal(err)
	}
	if got := env(attachenv.StagedInjection); got != "/fixture/tool.so" {
		t.Fatalf("staged tool = %q", got)
	}
	for _, key := range []string{"LD_PRELOAD", "CUDA_INJECTION64_PATH"} {
		if got := env(key); got != "" {
			t.Errorf("%s = %q, want empty", key, got)
		}
	}
}
