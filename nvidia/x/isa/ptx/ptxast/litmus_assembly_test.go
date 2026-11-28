package ptxast_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestLitmusAssembly exercises the exact native replay sources and, when
// PTX_LITMUS_TEST_PTXAS names an absolute tool path, the physical assembler.
// It never loads CUDA or uses a GPU lease.
func TestLitmusAssembly(t *testing.T) {
	ptxas := os.Getenv("PTX_LITMUS_TEST_PTXAS")
	if ptxas != "" && !filepath.IsAbs(ptxas) {
		t.Fatal("PTX_LITMUS_TEST_PTXAS must be absolute")
	}
	for _, target := range []string{"sm_121a", "sm_103a"} {
		for _, seed := range nativeLitmusSeeds {
			t.Run(fmt.Sprintf("%s/%d", target, seed), func(t *testing.T) {
				replay, err := nativeLitmusReplay(seed, target)
				if target == "sm_121a" && seed == 3 {
					if err == nil {
						t.Fatal("paired tcgen05 unexpectedly supported on GB10")
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if replay.Family == "relaxed_flag_poll" {
					if strings.Contains(replay.PTX, "mov.u32 %tid,") ||
						!strings.Contains(replay.PTX, "mov.u32 %thread, %tid.x;") {
						t.Fatal("poll must copy the thread ID special register into a distinct ordinary register")
					}
				}
				if ptxas == "" {
					return
				}
				dir := t.TempDir()
				source := filepath.Join(dir, "case.ptx")
				cubin := filepath.Join(dir, "case.cubin")
				if err := os.WriteFile(source, []byte(replay.PTX), 0600); err != nil {
					t.Fatal(err)
				}
				ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
				defer cancel()
				if out, err := exec.CommandContext(ctx, ptxas, "-arch="+target, "-o", cubin, source).CombinedOutput(); err != nil {
					t.Fatalf("assemble %s: %v\n%s", replay.Family, err, out)
				}
				image, err := os.ReadFile(cubin)
				if err != nil {
					t.Fatal(err)
				}
				if err := checkLitmusCUBIN(image, target); err != nil {
					t.Fatal(err)
				}
			})
		}
	}
}
