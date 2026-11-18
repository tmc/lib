package advisecheck_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

const nativeGateEnv = "CUDA_ADVISECHECK_NATIVE"

func checkNativeGate(getenv func(string) string) error {
	if getenv(nativeGateEnv) != "1" {
		return fmt.Errorf("advisecheck native gate (%s=1): %w", nativeGateEnv, cuda.ErrHardwarePending)
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("native gate enabled but %v: run under gpu-lock", err)
	}
	return nil
}

func TestNativeGateClosed(t *testing.T) {
	if os.Getenv(nativeGateEnv) == "1" {
		t.Skip("closed-gate control skipped when native gate is open")
	}
	err := checkNativeGate(os.Getenv)
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("checkNativeGate() = %v, want error wrapping cudaerrors.ErrHardwarePending", err)
	}
}

func TestAdvisePlantedNativeRequiresLock(t *testing.T) {
	fake := func(k string) string {
		if k == nativeGateEnv {
			return "1"
		}
		return ""
	}
	err := checkNativeGate(fake)
	if err == nil {
		t.Fatal("checkNativeGate succeeded without GPU_LOCK_HELD")
	}
	if errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("open gate without lock returned ErrHardwarePending (%v); must fail loudly", err)
	}
}

func TestAdvisePlantedNative(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" {
		t.Skipf("native qualification pending: %s=1 required", nativeGateEnv)
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatal(err)
	}
	nvcc, _ := cudatest.NVCC(t)
	cudaBin := filepath.Dir(nvcc)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	smiOut, err := telemetry.RunSMI(ctx, []string{"--query-gpu=index,name,driver_version,compute_cap", "--format=csv,noheader"})
	if err != nil {
		t.Fatalf("nvidia-smi failed: %v", err)
	}
	t.Logf("nvidia-smi:\n%s", strings.TrimSpace(string(smiOut)))

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	baseTmp := filepath.Join(home, "tmp", "lib-wt-llama-megakernel")
	if err := os.MkdirAll(baseTmp, 0o755); err != nil {
		t.Fatal(err)
	}
	workDir, err := os.MkdirTemp(baseTmp, "advisecheck-native-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(workDir)

	prebuilt := os.Getenv("CUDA_ADVISECHECK_BIN_DIR")
	cudaprofBin := filepath.Join(workDir, "cudaprof")
	apBin := filepath.Join(workDir, "ap")
	if prebuilt != "" {
		cudaprofBin = filepath.Join(prebuilt, "cudaprof")
		apBin = filepath.Join(prebuilt, "ap")
	} else {
		nvidiaRoot, err := filepath.Abs(filepath.Join("..", "..", "..", "..", ".."))
		if err != nil {
			t.Fatal(err)
		}
		buildAgent := filepath.Join(nvidiaRoot, "internal", "cudainject", "native", "build_agent.sh")
		cmdAgent := exec.CommandContext(ctx, "sh", buildAgent, workDir)
		cmdAgent.Env = append(os.Environ(), "CUDA_HOME="+filepath.Dir(cudaBin))
		if out, err := cmdAgent.CombinedOutput(); err != nil {
			t.Fatalf("build cupti_agent.so: %v\n%s", err, out)
		}
		gowork := "off"
		repoRoot := filepath.Dir(nvidiaRoot)
		if _, err := os.Stat(filepath.Join(repoRoot, "ebpfhost", "go.mod")); err == nil {
			workFile := filepath.Join(workDir, "go.work")
			workBody := fmt.Sprintf("go 1.27.0\n\nuse (\n\t%s\n\t%s\n\t%s\n\t%s\n\t%s\n)\n\n"+
				"replace github.com/tmc/lib/ebpfhost v0.1.0 => %s\n"+
				"replace github.com/tmc/lib/egraphcore v0.1.0 => %s\n"+
				"replace github.com/tmc/lib/gguf v0.1.0 => %s\n"+
				"replace github.com/tmc/lib/nvidia v0.1.0 => %s\n",
				filepath.Join(repoRoot, "ebpfhost"),
				filepath.Join(repoRoot, "egraphcore"),
				filepath.Join(repoRoot, "gguf"),
				nvidiaRoot,
				filepath.Join(nvidiaRoot, "x", "cmd"),
				filepath.Join(repoRoot, "ebpfhost"),
				filepath.Join(repoRoot, "egraphcore"),
				filepath.Join(repoRoot, "gguf"),
				nvidiaRoot,
			)
			if err := os.WriteFile(workFile, []byte(workBody), 0o644); err != nil {
				t.Fatal(err)
			}
			gowork = workFile
		}
		for _, b := range []struct{ out, dir, pkg string }{
			{cudaprofBin, filepath.Join(nvidiaRoot, "x", "cmd"), "./cudaprof"},
			{apBin, nvidiaRoot, "./internal/cmd/adviseplanted"},
		} {
			cmd := exec.CommandContext(ctx, "go", "build", "-o", b.out, b.pkg)
			cmd.Dir = b.dir
			cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOWORK="+gowork)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("build %s: %v\n%s", b.pkg, err, out)
			}
		}
	}

	srcDir, err := filepath.Abs(filepath.Join("testdata", "planted"))
	if err != nil {
		t.Fatal(err)
	}
	planDir := filepath.Join(workDir, "plan")
	if out, err := exec.CommandContext(ctx, apBin, "-gen-plan", "-srcdir", srcDir, "-out", planDir).CombinedOutput(); err != nil {
		t.Fatalf("gen-plan: %v\n%s", err, out)
	}
	ctrlCfg := filepath.Join(planDir, "controls.json")

	// Also add a clean n03 spec to controls.json for paired null vs spill-mutant check.
	cleanCfg := filepath.Join(planDir, "native_pair.json")
	pairJSON := fmt.Sprintf(`{"src_dir":%q,"specs":[{"id":"null_clean","kind":15,"file":"n03.cu","kernel":"n03","grid":[4096,1,1],"block":[256,1,1],"p1":1024,"p2":6},{"id":"null_mutant","kind":15,"file":"n03.cu","kernel":"n03","defines":["INJECT_LOCAL=1"],"grid":[4096,1,1],"block":[256,1,1],"p1":1024,"p2":6}]}`, srcDir)
	if err := os.WriteFile(cleanCfg, []byte(pairJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = ctrlCfg

	captureAndAdvise := func(id string) *advise.Report {
		pprofPath := filepath.Join(workDir, id+".pprof")
		capCmd := exec.CommandContext(ctx, cudaprofBin,
			"capture", "--inject-mode=cuda-injection",
			"--finalize=profiler-stop",
			"-o", pprofPath, "--", apBin, "-cfg", cleanCfg, "-id", id)
		capCmd.Env = append(os.Environ(), "PATH="+cudaBin+":"+os.Getenv("PATH"))
		if out, err := capCmd.CombinedOutput(); err != nil {
			t.Fatalf("capture %s: %v\n%s", id, err, out)
		}
		advCmd := exec.CommandContext(ctx, cudaprofBin, "advise", "--format=json", pprofPath)
		advCmd.Env = append(os.Environ(), "PATH="+cudaBin+":"+os.Getenv("PATH"))
		advOut, err := advCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("advise %s: %v\n%s", id, err, advOut)
		}
		var rep advise.Report
		if err := json.Unmarshal(advOut, &rep); err != nil {
			t.Fatalf("decode advise %s: %v\n%s", id, err, advOut)
		}
		return &rep
	}

	cleanRep := captureAndAdvise("null_clean")
	mutRep := captureAndAdvise("null_mutant")

	hasRule := func(r *advise.Report, rule string) bool {
		found := false
		var walk func([]advise.Item)
		walk = func(items []advise.Item) {
			for _, it := range items {
				if it.Rule == rule {
					found = true
				}
				walk(it.Patterns)
			}
		}
		walk(r.Items)
		return found
	}

	if hasRule(cleanRep, "spill") || hasRule(cleanRep, "maxreg") {
		t.Fatalf("tuned null kernel n03 emitted spill/maxreg false positive: %+v", cleanRep.Items)
	}
	if !hasRule(mutRep, "spill") {
		t.Fatalf("spill-injected mutant failed to flip spill on n03: %+v", mutRep.Items)
	}
}
