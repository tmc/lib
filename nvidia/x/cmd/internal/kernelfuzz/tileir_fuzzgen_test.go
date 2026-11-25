package kernelfuzz

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestTileIRFuzzGenCorpus(t *testing.T) {
	const numSeeds = 64

	opsSeen := map[string]bool{
		"cuda_tile.addf":           false,
		"cuda_tile.subf":           false,
		"cuda_tile.mulf":           false,
		"cuda_tile.fma":            false,
		"cuda_tile.maxf":           false,
		"cuda_tile.minf":           false,
		"cuda_tile.negf":           false,
		"cuda_tile.addi":           false,
		"cuda_tile.subi":           false,
		"cuda_tile.muli":           false,
		"cuda_tile.andi":           false,
		"cuda_tile.ori":            false,
		"cuda_tile.xori":           false,
		"cuda_tile.cmpf":           false,
		"cuda_tile.cmpi":           false,
		"cuda_tile.select":         false,
		"cuda_tile.itof":           false,
		"cuda_tile.ftoi":           false,
		"cuda_tile.bitcast":        false,
		"cuda_tile.for":            false,
		"cuda_tile.load_view_tko":  false,
		"cuda_tile.store_view_tko": false,
		"cuda_tile.join_tokens":    false,
	}
	var saw1D, saw2D bool

	for seed := range numSeeds {
		var raw []byte
		switch seed {
		case 0:
			raw = nil
		case 1:
			raw = []byte{0xff}
		default:
			raw = deterministicSeedBytes(uint64(seed), 160)
		}

		c := DecodeTileIRProgram(fuzztape.New(raw), tilebuild.FuzzConfig{})
		res, err := CheckTileIRProgram(c)
		if err != nil {
			t.Fatalf("seed %d: %v\n%s", seed, err, c.Program.Module)
		}

		if len(c.Program.TileShape) == 1 {
			saw1D = true
		} else {
			saw2D = true
		}
		for op := range opsSeen {
			if strings.Contains(res.Text, op) {
				opsSeen[op] = true
			}
		}
	}

	if !saw1D || !saw2D {
		t.Errorf("corpus lacked shape diversity: saw1D=%v saw2D=%v", saw1D, saw2D)
	}
	for op, seen := range opsSeen {
		if !seen {
			t.Errorf("corpus of %d seeds never emitted %s", numSeeds, op)
		}
	}
}

func FuzzTileIRProgram(f *testing.F) {
	f.Add([]byte(nil))
	f.Add([]byte{0})
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8})
	for seed := uint64(1); seed <= 8; seed++ {
		f.Add(deterministicSeedBytes(seed, 128))
	}

	runCompileOracle := os.Getenv("CUDATEST_RUN_TILEIR_FUZZ") == "1"
	gpuName := TileIRFuzzGPUName()

	f.Fuzz(func(t *testing.T, data []byte) {
		c := DecodeTileIRProgram(fuzztape.New(data), tilebuild.FuzzConfig{
			MinOps:     4,
			MaxOps:     20,
			MaxLoops:   2,
			MaxLoopOps: 6,
		})
		res, err := CheckTileIRProgram(c)
		if err != nil {
			t.Fatalf("CheckTileIRProgram failed: %v\n%s", err, c.Program.Module)
		}

		if runCompileOracle {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			if _, err := TileIRCompileOracle(ctx, res.Bytecode, gpuName); err != nil {
				if errors.Is(err, tileir.ErrNotFound) {
					t.Skip("tileiras not found in PATH or CUDA directories")
				}
				t.Fatalf("tileiras (%s) failed: %v\n%s", gpuName, err, res.Text)
			}
		}
	})
}

func TestTileIRFuzzGenCompileOracle(t *testing.T) {
	if os.Getenv("CUDATEST_RUN_TILEIR_FUZZ") != "1" {
		t.Skip("set CUDATEST_RUN_TILEIR_FUZZ=1 to run tileiras compile oracle")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	path, ver, err := tileir.Version(ctx)
	if err != nil {
		t.Fatalf("tileir.Version: %v", err)
	}
	gpuName := TileIRFuzzGPUName()
	t.Logf("tileiras=%s version=%q gpu=%s", path, ver, gpuName)

	for seed := range 16 {
		raw := deterministicSeedBytes(uint64(seed+1), 160)
		c := DecodeTileIRProgram(fuzztape.New(raw), tilebuild.FuzzConfig{})
		res, err := CheckTileIRProgram(c)
		if err != nil {
			t.Fatalf("seed %d: CheckTileIRProgram: %v\n%s", seed, err, c.Program.Module)
		}
		asmRes, err := TileIRCompileOracle(ctx, res.Bytecode, gpuName)
		if err != nil {
			t.Fatalf("seed %d: tileiras (%s): %v\n%s", seed, gpuName, err, res.Text)
		}
		if len(asmRes.CUBIN) == 0 {
			t.Fatalf("seed %d: tileiras returned empty CUBIN", seed)
		}
	}
}
