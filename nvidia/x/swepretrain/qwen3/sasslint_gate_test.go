package qwen3

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
	"github.com/tmc/lib/nvidia/x/swepretrain/ptxlib"
)

// trackedSASSFindings lists known, pre-existing sm_121a findings on qwen3
// kernels that are tracked for future kernel optimization rather than failing
// the offline compile-time gate. Clean kernels not listed here must have zero
// spills and zero CALL.REL.NOINC slowpaths.
var trackedSASSFindings = map[string]map[sasslint.RuleID]string{
	"qwen3_bf16_swiglu_fwd": {
		sasslint.RuleHotCallSlowpath: "known NVRTC default --prec-div=true slowpath in SwiGLU sigmoid",
	},
	"qwen3_bf16_swiglu_bwd": {
		sasslint.RuleHotCallSlowpath: "known NVRTC default --prec-div=true slowpath in SwiGLU bwd",
	},
	"qwen3_fa2_bf16_hd64_fwd": {
		sasslint.RuleOccupancyRegCliff: "known 129-vs-128 register cliff at block=256",
		sasslint.RuleHotCallSlowpath:   "known epilogue 1.0f/l_i IEEE div slowpath",
	},
	"qwen3_fa2_bf16_hd64_bwd_fused_v2": {
		sasslint.RuleScalarSmemStoreNearMMA: "known 64x STS.U16 shared stores pending stmatrix.sync.aligned",
		sasslint.RuleScalarGlobalReduction:  "known 16x scalar REDG.E.ADD.F32 pending red.global.v2/v4",
		sasslint.RuleHotCallSlowpath:        "known scalar div slowpath in fused bwd",
	},
	"qwen3_bf16_cce_fwd_lse_dh": {
		sasslint.RuleExcessiveBarriers: "known BAR.SYNC + DEPBAR.LE 0 drains pending wait_group 1",
	},
	"qwen3_bf16_cce_bwd_dw": {
		sasslint.RuleExcessiveBarriers: "known BAR.SYNC + DEPBAR.LE 0 drains pending wait_group 1",
	},
	// Pre-existing IEEE div/rsqrt slowpaths under default --prec-div=true.
	"qwen3_bf16_rmsnorm_fwd": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true rsqrt/div slowpath",
	},
	"qwen3_bf16_res_rmsnorm_fwd": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true rsqrt/div slowpath",
	},
	"qwen3_bf16_rmsnorm_bwd": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true rsqrt/div slowpath",
	},
	"qwen3_bf16_qk_norm_rope_fwd": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true rsqrt/div slowpath",
	},
	"qwen3_bf16_qk_norm_rope_bwd": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true rsqrt/div slowpath",
	},
	"qwen3_bf16_attn_varlen_fwd_fallback": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in fallback attn",
	},
	"qwen3_bf16_adam_step_f32": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in Adam step",
	},
	"qwen3_bf16_adamh_dir_f32": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in AdamH dir",
	},
	"qwen3_bf16_norm_preserving_step_dev_f32": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in norm-preserving step",
	},
	"qwen3_bf16_renorm_dev_f32": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in renorm",
	},
	"qwen3_bf16_scale_inv_norm_f32": {
		sasslint.RuleHotCallSlowpath: "known default --prec-div=true slowpath in scale_inv_norm",
	},
}

// cleanGateKernels lists clean qwen3 kernels that must stay free of spills and
// CALL.REL.NOINC slowpaths.
var cleanGateKernels = []string{
	"qwen3_bf16_res_rmsnorm_dual_fwd",
	"qwen3_bf16_rmsnorm_bwd_dual",
	"qwen3_bf16_cce_fwd_lse_dh",
	"qwen3_bf16_cce_bwd_dw",
	"qwen3_bf16_embed_fwd",
	"qwen3_bf16_embed_bwd",
	"qwen3_fa2_bf16_hd64_bwd_dq",
	"qwen3_fa2_bf16_hd64_bwd_dkv",
	"qwen3_bf16_muon_nesterov_f32",
}

type gateOutcome struct {
	UntrackedSpills []string
	UntrackedCalls  []string
	Tracked         []string
	CleanVerified   []string
}

func evaluateSASSLintGate(reports []sasslint.Report) gateOutcome {
	var out gateOutcome
	byKernel := make(map[string]sasslint.Report, len(reports))
	for _, r := range reports {
		byKernel[r.Kernel] = r
		if r.PTXAS != nil && r.PTXAS.HasSpills() {
			out.UntrackedSpills = append(out.UntrackedSpills, fmt.Sprintf("%s: spills store=%dB load=%dB (%d regs)", r.Kernel, r.PTXAS.SpillStores, r.PTXAS.SpillLoads, r.PTXAS.Registers))
		}
		trackedForKernel := trackedSASSFindings[r.Kernel]
		for _, f := range r.Findings {
			if reason, ok := trackedForKernel[f.Rule]; ok {
				out.Tracked = append(out.Tracked, fmt.Sprintf("%s [%s] %s (%s): %s", r.Kernel, f.Severity, f.Rule, reason, f.Message))
				continue
			}
			if f.Rule == sasslint.RuleHotCallSlowpath {
				out.UntrackedCalls = append(out.UntrackedCalls, fmt.Sprintf("%s: %s — %s", r.Kernel, f.Message, f.Hint))
			}
		}
	}

	for _, name := range cleanGateKernels {
		r, ok := byKernel[name]
		if !ok {
			continue
		}
		hasSpill := r.PTXAS != nil && r.PTXAS.HasSpills()
		hasCall := r.SASS != nil && r.SASS.CallRelNoinc > 0
		if !hasSpill && !hasCall {
			regs := 0
			if r.PTXAS != nil {
				regs = r.PTXAS.Registers
			}
			out.CleanVerified = append(out.CleanVerified, fmt.Sprintf("%s (regs=%d, spills=0, calls=0)", name, regs))
		}
	}

	sort.Strings(out.UntrackedSpills)
	sort.Strings(out.UntrackedCalls)
	sort.Strings(out.Tracked)
	sort.Strings(out.CleanVerified)
	return out
}

func TestSASSLintGatePolicy(t *testing.T) {
	reports := []sasslint.Report{
		sasslint.Lint(sasslint.Input{
			Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd",
			Arch:   "sm_121a",
			PTXAS:  &sasslint.PTXASInfo{Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd", Registers: 48},
			SASS:   &sasslint.SASSStats{Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd", Instructions: 120},
		}),
		sasslint.Lint(sasslint.Input{
			Kernel:       "qwen3_fa2_bf16_hd64_fwd",
			Arch:         "sm_121a",
			BlockThreads: 256,
			PTXAS:        &sasslint.PTXASInfo{Kernel: "qwen3_fa2_bf16_hd64_fwd", Registers: 129},
			SASS:         &sasslint.SASSStats{Kernel: "qwen3_fa2_bf16_hd64_fwd", Instructions: 400, HMMA: 64},
		}),
	}
	res := evaluateSASSLintGate(reports)
	if len(res.UntrackedSpills) != 0 || len(res.UntrackedCalls) != 0 {
		t.Fatalf("expected clean policy pass, got spills=%v calls=%v", res.UntrackedSpills, res.UntrackedCalls)
	}
	if len(res.Tracked) != 1 || !strings.Contains(res.Tracked[0], "occupancy_reg_cliff") {
		t.Fatalf("expected 1 tracked reg cliff finding, got %v", res.Tracked)
	}
	if len(res.CleanVerified) != 1 {
		t.Fatalf("expected 1 clean kernel verified, got %v", res.CleanVerified)
	}

	// RED mutation: inject spill + CALL.REL.NOINC on a clean kernel -> must fail gate.
	mutated := []sasslint.Report{
		sasslint.Lint(sasslint.Input{
			Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd",
			Arch:   "sm_121a",
			PTXAS:  &sasslint.PTXASInfo{Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd", Registers: 64, SpillStores: 16, SpillLoads: 16},
			SASS:   &sasslint.SASSStats{Kernel: "qwen3_bf16_res_rmsnorm_dual_fwd", Instructions: 120, CallRelNoinc: 2},
		}),
	}
	bad := evaluateSASSLintGate(mutated)
	if len(bad.UntrackedSpills) != 1 {
		t.Errorf("RED spill mutation not caught: %+v", bad)
	}
	if len(bad.UntrackedCalls) != 1 {
		t.Errorf("RED CALL.REL.NOINC mutation not caught: %+v", bad)
	}
}

// TestOfflineQwen3SASSLintGate compiles qwen3's BF16 CUDA sources offline for
// target SM (nvcc -ptx -> ptxas -arch=<target> -v -> nvdisasm, CPU-only under
// MemoryMax=48G, no gpu-lock) and runs sasslint.LintText across every kernel.
//
// Enable locally on a CUDA 13.4 host:
//
//	QWEN3_SASSLINT_OFFLINE=1 go test -v -run TestOfflineQwen3SASSLintGate ./x/swepretrain/qwen3
//
// Or from a non-CUDA host targeting dgx:
//
//	QWEN3_SASSLINT_OFFLINE=1 QWEN3_SASSLINT_SSH=dgx go test -v -run TestOfflineQwen3SASSLintGate ./x/swepretrain/qwen3
func TestOfflineQwen3SASSLintGate(t *testing.T) {
	if os.Getenv("QWEN3_SASSLINT_OFFLINE") != "1" {
		t.Skip("set QWEN3_SASSLINT_OFFLINE=1 to run offline sm_121a ptxas+nvdisasm+sasslint gate")
	}

	src := bf16KernelSource + "\n" + bf16FlashAttnKernelSource + "\n" + bf16CCEKernelSource + "\n" + bf16EvalKernelSource

	var ptxasOut, sassOut string
	var err error
	if sshHost := os.Getenv("QWEN3_SASSLINT_SSH"); sshHost != "" {
		ptxasOut, sassOut, err = compileQwen3SM121SSH(t, sshHost, src)
	} else {
		ptxasOut, sassOut, err = compileQwen3SM121Local(t, src)
	}
	if err != nil {
		t.Fatalf("offline sm_121a compile/disasm failed: %v", err)
	}

	reports := sasslint.LintText("sm_121a", ptxasOut, sassOut, sasslint.WithBlockThreads(256))
	if len(reports) == 0 {
		t.Fatalf("sasslint.LintText returned 0 kernel reports")
	}
	t.Logf("sasslint analyzed %d qwen3 sm_121a kernels", len(reports))

	res := evaluateSASSLintGate(reports)
	for _, s := range res.CleanVerified {
		t.Logf("CLEAN: %s", s)
	}
	for _, s := range res.Tracked {
		t.Logf("TRACKED: %s", s)
	}
	for _, s := range res.UntrackedSpills {
		t.Errorf("UNTRACKED SPILL: %s", s)
	}
	for _, s := range res.UntrackedCalls {
		t.Errorf("UNTRACKED CALL.REL.NOINC: %s", s)
	}
}

func compileQwen3SM121Local(t *testing.T, src string) (ptxasOut, sassOut string, err error) {
	t.Helper()
	nvcc := findQwen3CUDATool("nvcc")
	ptxas := findQwen3CUDATool("ptxas")
	nvdisasm := findQwen3CUDATool("nvdisasm")

	dir := t.TempDir()
	cuPath := filepath.Join(dir, "qwen3_bf16.cu")
	ptxPath := filepath.Join(dir, "qwen3_bf16.ptx")
	cubinPath := filepath.Join(dir, "qwen3_bf16.cubin")
	if err := os.WriteFile(cuPath, []byte(src), 0o600); err != nil {
		return "", "", err
	}

	arch := os.Getenv("QWEN3_SASSLINT_ARCH")
	if arch == "" {
		arch = ptxlib.DefaultArch
	}
	if out, err := exec.Command(nvcc, "-ptx", "-arch="+arch, "-o", ptxPath, cuPath).CombinedOutput(); err != nil {
		return "", "", fmt.Errorf("nvcc: %w\n%s", err, string(out))
	}
	pOut, err := exec.Command(ptxas, "-arch="+arch, "-v", "-o", cubinPath, ptxPath).CombinedOutput()
	if err != nil {
		return "", "", fmt.Errorf("ptxas: %w\n%s", err, string(pOut))
	}
	sOut, err := exec.Command(nvdisasm, cubinPath).CombinedOutput()
	if err != nil {
		return "", "", fmt.Errorf("nvdisasm: %w\n%s", err, string(sOut))
	}
	return string(pOut), string(sOut), nil
}

func compileQwen3SM121SSH(t *testing.T, host, src string) (ptxasOut, sassOut string, err error) {
	t.Helper()
	arch := os.Getenv("QWEN3_SASSLINT_ARCH")
	if arch == "" {
		arch = ptxlib.DefaultArch
	}
	remoteScript := `set -euo pipefail
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cat > "$d/qwen3_bf16.cu"
run_scoped() {
  if command -v systemd-run >/dev/null 2>&1; then
    systemd-run --user --scope -p MemoryMax=48G -- "$@"
  else
    "$@"
  fi
}
run_scoped /usr/local/cuda/bin/nvcc -ptx -arch="$1" -o "$d/qwen3_bf16.ptx" "$d/qwen3_bf16.cu"
run_scoped /usr/local/cuda/bin/ptxas -arch="$1" -v -o "$d/qwen3_bf16.cubin" "$d/qwen3_bf16.ptx" >&2
run_scoped /usr/local/cuda/bin/nvdisasm "$d/qwen3_bf16.cubin"
`
	cmd := exec.Command("ssh", host, "bash", "-c", remoteScript, "_", arch)
	cmd.Stdin = strings.NewReader(src)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", "", fmt.Errorf("ssh %s: %w\n%s", host, err, stderr.String())
	}
	return stderr.String(), stdout.String(), nil
}

func findQwen3CUDATool(name string) string {
	p := filepath.Join("/usr/local/cuda/bin", name)
	if _, err := os.Stat(p); err == nil {
		return p
	}
	return name
}
