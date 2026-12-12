package kernelfuzz

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestSASSFuzztapeHostProperties(t *testing.T) {
	t.Run("SeededCorpus", func(t *testing.T) {
		seeds := DefaultSASSSeeds(256)
		for i, seed := range seeds {
			tc := GenerateSASS(seed)
			if tc2 := GenerateSASS(seed); tc2 != tc {
				t.Fatalf("seed=%d: non-deterministic generation: %+v != %+v", i, tc2, tc)
			}
			if err := CheckSASSFuzzCase(tc); err != nil {
				t.Fatalf("seed=%d arch=%s kind=%s word=%s: %v", i, tc.Arch, tc.Kind, tc.Encoding, err)
			}
		}
	})

	t.Run("EdgeWordsAllTargets", func(t *testing.T) {
		edgeWords := EdgeSASSWords()
		validCtrl := sass.ControlCode{
			Stall:        3,
			Yield:        true,
			WriteBarrier: sass.NoBarrier,
			ReadBarrier:  sass.NoBarrier,
			WaitMask:     0x03,
		}
		for _, arch := range SASSFuzzTargets {
			for i, w := range edgeWords {
				tc := SASSFuzzCase{
					Arch:      arch,
					Encoding:  w,
					Control:   validCtrl,
					ValidCtrl: true,
					Kind:      "edge",
				}
				if err := CheckSASSFuzzCase(tc); err != nil {
					t.Fatalf("arch=%s edge[%d]=%s: %v", arch, i, w, err)
				}
			}
		}
	})

	t.Run("FailClosedUncalibratedAndEmptyArches", func(t *testing.T) {
		for i, w := range EdgeSASSWords() {
			if err := CheckSASSFailClosed(w.Bytes()); err != nil {
				t.Fatalf("edge[%d]=%s: %v", i, w, err)
			}
		}
	})
}

func TestSASSFuzztapeNvdisasmOracle(t *testing.T) {
	if os.Getenv("SASS_NVDISASM_ORACLE") != "1" {
		t.Skip("native qualification pending: SASS_NVDISASM_ORACLE=1 required")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	nvdisasmPath := strings.TrimSpace(os.Getenv("SASS_NVDISASM_PATH"))
	seeds := DefaultSASSSeeds(32)
	words := make([]sass.Encoding, 0, len(seeds))
	for _, seed := range seeds {
		tape := fuzztape.New(seed)
		ctrl := GenerateSASSControlFromTape(tape, true)
		enc, _ := synthesizeSASSFromTape(tape, ctrl)
		words = append(words, enc)
	}

	res, err := RunNvdisasmControlOracle(ctx, nvdisasmPath, sass.SM121a, words)
	if err != nil {
		t.Fatalf("RunNvdisasmControlOracle(%s): %v", sass.SM121a, err)
	}
	if res.Disassembly == nil || res.Disassembly.Function("fuzz") == nil {
		t.Fatalf("RunNvdisasmControlOracle(%s): empty disassembly", sass.SM121a)
	}
}
