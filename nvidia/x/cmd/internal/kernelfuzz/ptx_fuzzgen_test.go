package kernelfuzz

import (
	"context"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func TestPTXFuzzGenCorpus(t *testing.T) {
	seeds := DefaultPTXSeeds(64)
	for _, arch := range PTXFuzzTargets {
		t.Run(arch, func(t *testing.T) {
			for i, seed := range seeds {
				m := GeneratePTX(seed, ptxast.GenConfig{Target: arch})
				if _, err := CheckPTXRoundTrip(m); err != nil {
					t.Fatalf("arch=%s seed=%d: %v", arch, i, err)
				}
			}
		})
	}
}

func TestPTXFuzzGenPTXASOracle(t *testing.T) {
	if os.Getenv("CUDATEST_RUN_PTX_FUZZ") != "1" {
		t.Skip("set CUDATEST_RUN_PTX_FUZZ=1 to run ptxas compile oracle")
	}
	ptxasPath := strings.TrimSpace(os.Getenv("CUDATEST_PTXAS"))
	if ptxasPath == "" {
		var err error
		ptxasPath, err = exec.LookPath("ptxas")
		if err != nil {
			t.Fatalf("CUDATEST_RUN_PTX_FUZZ=1 set but ptxas not found in PATH: %v", err)
		}
	}
	arch := strings.TrimSpace(os.Getenv("CUDATEST_PTX_ARCH"))
	if arch == "" {
		arch = "sm_90"
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	seeds := DefaultPTXSeeds(32)
	for i, seed := range seeds {
		m := GeneratePTX(seed, ptxast.GenConfig{Target: arch})
		src, err := CheckPTXRoundTrip(m)
		if err != nil {
			t.Fatalf("seed=%d: round-trip: %v", i, err)
		}
		cubin, err := CompilePTXWithPTXAS(ctx, ptxasPath, arch, src)
		if err != nil {
			t.Fatalf("seed=%d: %v\n%s", i, err, src)
		}
		if len(cubin) == 0 {
			t.Fatalf("seed=%d: empty cubin output", i)
		}
	}
}

func FuzzPTXProgram(f *testing.F) {
	for _, seed := range DefaultPTXSeeds(16) {
		f.Add(seed)
	}

	runPTXAS := os.Getenv("CUDATEST_RUN_PTX_FUZZ") == "1"
	var ptxasPath, oracleArch string
	if runPTXAS {
		ptxasPath = strings.TrimSpace(os.Getenv("CUDATEST_PTXAS"))
		if ptxasPath == "" {
			var err error
			ptxasPath, err = exec.LookPath("ptxas")
			if err != nil {
				f.Fatalf("CUDATEST_RUN_PTX_FUZZ=1 set but ptxas not found in PATH: %v", err)
			}
		}
		oracleArch = strings.TrimSpace(os.Getenv("CUDATEST_PTX_ARCH"))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		tape := fuzztape.New(data)
		arch := oracleArch
		if arch == "" {
			arch = PTXFuzzTargets[tape.IntN(len(PTXFuzzTargets))]
		}
		m := GeneratePTXFromTape(tape, ptxast.GenConfig{Target: arch})
		src, err := CheckPTXRoundTrip(m)
		if err != nil {
			t.Fatalf("arch=%s: %v\n%s", arch, err, src)
		}
		if runPTXAS {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			if _, err := CompilePTXWithPTXAS(ctx, ptxasPath, arch, src); err != nil {
				t.Fatalf("arch=%s: %v\n%s", arch, err, src)
			}
		}
	})
}
