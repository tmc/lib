package sass

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// golden15Bases are the 15 canonical non-setmaxnreg cudalower golden .cu
// translation units (32 entry kernels -> 96 register-limit pairs, 62 with
// changed SASS under nvcc 13.4 sm_90a).
var golden15Bases = []string{
	"k_norm_rope_store",
	"moe8_align",
	"moe8_attn_sliding",
	"moe8_expert_down_nvfp4",
	"moe8_expert_sum",
	"moe8_moe_w13",
	"moe8_prefill_qkv",
	"moe8_prefill_qkv_wgmma",
	"moe8_qkv_gate",
	"moe8_route",
	"moe8_router_hilo",
	"q_norm_rope",
	"residual_prenorm",
	"rms_norm_gate",
	"v_store",
}

func findCUDATool(name string) string {
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	for _, dir := range []string{"/usr/local/cuda-13.4/bin", "/usr/local/cuda/bin"} {
		cand := filepath.Join(dir, name)
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			return cand
		}
	}
	return ""
}

func instBodyEqual(a, b *Function) bool {
	if len(a.Instructions) != len(b.Instructions) {
		return false
	}
	for i := range a.Instructions {
		ia, ib := a.Instructions[i], b.Instructions[i]
		if ia.Predicate != ib.Predicate || ia.Opcode != ib.Opcode || ia.Operands != ib.Operands {
			return false
		}
	}
	return true
}

// TestGoldenMaxRegCountCorpus verifies that across the 15 canonical cudalower
// golden translation units compiled at -maxrregcount=255 vs {128, 96, 64} for
// sm_90a:
//   - Unknown rate on changed functions is at most 10%;
//   - Different is 0 (zero false Different on true equivalents);
//   - Native DecodeCUBIN matches text Parse verdicts; and
//   - Single-operand mutations across the Equal corpus pairs never return Equal.
func TestGoldenMaxRegCountCorpus(t *testing.T) {
	if _, err := tableForSM("sm_121a"); err != nil {
		t.Skipf("skipping native Decode golden corpus check: %v", err)
	}
	if testing.Short() && os.Getenv("SASSEQUIV_GOLDEN_DIR") == "" {
		t.Skip("skipping live nvcc corpus build under -short without SASSEQUIV_GOLDEN_DIR")
	}

	dir := os.Getenv("SASSEQUIV_GOLDEN_DIR")
	if dir == "" {
		nvcc := findCUDATool("nvcc")
		if nvcc == "" {
			t.Skip("toolchain qualification pending: nvcc and SASSEQUIV_GOLDEN_DIR absent")
		}
		cuobjdump := findCUDATool("cuobjdump")
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()

		verOut, err := exec.CommandContext(ctx, nvcc, "--version").CombinedOutput()
		if err != nil {
			t.Fatalf("nvcc --version: %v\n%s", err, verOut)
		}
		t.Logf("nvcc provenance:\n%s", strings.TrimSpace(string(verOut)))

		srcDir := filepath.Join("..", "..", "tile", "mega", "testdata", "cudalower_golden")
		dir = t.TempDir()
		compileGoldenCorpus(ctx, t, nvcc, cuobjdump, srcDir, dir)
	}

	var total, ident, changed, nativeMismatches int
	counts := map[EquivVerdict]int{}
	var equalCorpusPairs []equivFuncPair

	for _, base := range golden15Bases {
		c255Path := filepath.Join(dir, base+".r255.cubin")
		c255, err := os.ReadFile(c255Path)
		if err != nil {
			t.Fatalf("ReadFile(%s): %v", c255Path, err)
		}
		nd255, err := DecodeCUBIN(c255)
		if err != nil {
			t.Fatalf("DecodeCUBIN(%s): %v", c255Path, err)
		}

		var d255 *Disassembly
		if s255, err := os.ReadFile(filepath.Join(dir, base+".r255.sass")); err == nil {
			d255, err = Parse(bytes.NewReader(s255))
			if err != nil {
				t.Fatalf("Parse(%s.r255.sass): %v", base, err)
			}
		}

		for _, r := range []int{128, 96, 64} {
			crPath := filepath.Join(dir, fmt.Sprintf("%s.r%d.cubin", base, r))
			cr, err := os.ReadFile(crPath)
			if err != nil {
				t.Fatalf("ReadFile(%s): %v", crPath, err)
			}
			ndr, err := DecodeCUBIN(cr)
			if err != nil {
				t.Fatalf("DecodeCUBIN(%s): %v", crPath, err)
			}

			var dr *Disassembly
			if sr, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("%s.r%d.sass", base, r))); err == nil {
				dr, err = Parse(bytes.NewReader(sr))
				if err != nil {
					t.Fatalf("Parse(%s.r%d.sass): %v", base, r, err)
				}
			}

			nRes := CompareAll(nd255, ndr)
			var pMap map[string]Result
			if d255 != nil && dr != nil {
				pMap = make(map[string]Result, len(nRes))
				for _, pr := range CompareAll(d255, dr) {
					pMap[pr.Function] = pr
				}
			}

			for _, nr := range nRes {
				total++
				nfBefore := nd255.Function(nr.Function)
				nfAfter := ndr.Function(nr.Function)
				sameSASS := instBodyEqual(nfBefore, nfAfter)
				if d255 != nil && dr != nil {
					sameSASS = instBodyEqual(d255.Function(nr.Function), dr.Function(nr.Function))
				}
				if sameSASS {
					ident++
					continue
				}
				changed++
				counts[nr.Verdict]++

				if pMap != nil {
					if pr, ok := pMap[nr.Function]; ok && pr.Verdict != nr.Verdict {
						nativeMismatches++
						t.Errorf("%s.r%d %s: Parse=%v (%s) != DecodeCUBIN=%v (%s)",
							base, r, nr.Function, pr.Verdict, pr.Reason, nr.Verdict, nr.Reason)
					}
				}
				switch nr.Verdict {
				case Different:
					t.Errorf("false Different on %s.r%d %s: %v", base, r, nr.Function, nr)
				case Unknown:
					t.Logf("unknown %s.r%d %s: %s", base, r, nr.Function, nr.Reason)
				case Equal:
					equalCorpusPairs = append(equalCorpusPairs, equivFuncPair{
						name:   fmt.Sprintf("%s.r%d:%s", base, r, nr.Function),
						before: nfBefore,
						after:  nfAfter,
					})
				}
			}
		}
	}

	if changed < 60 {
		t.Fatalf("changed functions = %d, want >= 60", changed)
	}
	unkPct := 100 * float64(counts[Unknown]) / float64(changed)
	t.Logf("golden corpus summary: bases=%d total=%d identical=%d changed=%d | Equal=%d Unknown=%d (%.2f%%) Different=%d | nativeMismatches=%d",
		len(golden15Bases), total, ident, changed, counts[Equal], counts[Unknown], unkPct, counts[Different], nativeMismatches)

	if counts[Different] != 0 {
		t.Fatalf("Different = %d, want 0", counts[Different])
	}
	if counts[Unknown]*10 > changed {
		t.Fatalf("Unknown = %d/%d (%.2f%%), want <= 10%%", counts[Unknown], changed, unkPct)
	}

	mutTotal, mutDiff, mutUnk := runSingleOperandMutationSweep(t, equalCorpusPairs, 600)
	t.Logf("golden corpus mutation sweep: total=%d different=%d unknown=%d equal=0", mutTotal, mutDiff, mutUnk)
	if mutTotal < 200 {
		t.Fatalf("golden corpus mutation sweep ran %d comparisons, want >= 200", mutTotal)
	}
}

func compileGoldenCorpus(ctx context.Context, t *testing.T, nvcc, cuobjdump, srcDir, outDir string) {
	t.Helper()
	type job struct {
		base string
		regs int
	}
	var jobs []job
	bases := slices.Clone(golden15Bases)
	for _, b := range bases {
		for _, r := range []int{255, 128, 96, 64} {
			jobs = append(jobs, job{base: b, regs: r})
		}
	}

	workers := min(12, max(2, runtime.GOMAXPROCS(0)))
	ch := make(chan job, len(jobs))
	for _, j := range jobs {
		ch <- j
	}
	close(ch)

	env := append(os.Environ(), "CUDA_VISIBLE_DEVICES=")
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	recordErr := func(err error) {
		mu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		mu.Unlock()
	}

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range ch {
				mu.Lock()
				failed := firstErr != nil
				mu.Unlock()
				if failed {
					return
				}
				cuPath := filepath.Join(srcDir, j.base+".cu")
				cubinPath := filepath.Join(outDir, fmt.Sprintf("%s.r%d.cubin", j.base, j.regs))
				cmd := exec.CommandContext(ctx, nvcc,
					"-std=c++20", "-arch=sm_90a", "-O3",
					fmt.Sprintf("-maxrregcount=%d", j.regs),
					"-cubin", "-o", cubinPath, cuPath,
				)
				cmd.Env = env
				if out, err := cmd.CombinedOutput(); err != nil {
					recordErr(fmt.Errorf("nvcc %s (r=%d): %w\n%s", j.base, j.regs, err, out))
					return
				}
				if cuobjdump != "" {
					disCmd := exec.CommandContext(ctx, cuobjdump, "-sass", cubinPath)
					disCmd.Env = env
					out, err := disCmd.CombinedOutput()
					if err != nil {
						recordErr(fmt.Errorf("cuobjdump %s (r=%d): %w\n%s", j.base, j.regs, err, out))
						return
					}
					sassPath := filepath.Join(outDir, fmt.Sprintf("%s.r%d.sass", j.base, j.regs))
					if err := os.WriteFile(sassPath, out, 0o644); err != nil {
						recordErr(err)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		t.Fatal(firstErr)
	}
}
