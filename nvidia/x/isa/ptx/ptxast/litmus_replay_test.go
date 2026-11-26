package ptxast

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"testing"

	"github.com/tmc/lib/nvidia/internal/replayartifact"
)

func TestLitmusReplayOracle(t *testing.T) {
	for _, seed := range []uint64{0, 1 << 16, 1, 2, 3} {
		r, err := BuildLitmusReplay(seed, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Run(r.Family, func(t *testing.T) {
			b, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			var replay LitmusReplay
			if err := json.Unmarshal(b, &replay); err != nil {
				t.Fatal(err)
			}
			for _, want := range r.AllowedOutputs {
				if err := replay.CheckOutput(want); err != nil {
					t.Fatal(err)
				}
			}
			mutant := slices.Clone(r.AllowedOutputs[0])
			mutant[0] = 1234567
			replay.AllowedOutputs = [][]uint32{mutant}
			if err := replay.CheckOutput(mutant); err == nil {
				t.Fatal("accepted forged outcome")
			}
			replay.PTX += "\n"
			if err := replay.CheckOutput(r.AllowedOutputs[0]); err == nil {
				t.Fatal("accepted forged PTX")
			}
		})
	}
	r, err := BuildLitmusReplay(1|(1<<16), "")
	if err != nil || r.ProtocolValid || r.CheckOutput([]uint32{0x1234}) == nil {
		t.Fatalf("invalid parity control qualified: %+v err=%v", r, err)
	}
}

func TestLitmusReplayTargets(t *testing.T) {
	for _, tc := range []struct {
		target string
		seeds  []uint64
	}{
		{"sm_103a", []uint64{0, 1, 2, 3}},
		{"sm_121a", []uint64{0, 1, 2}},
	} {
		for _, seed := range tc.seeds {
			r, err := BuildLitmusReplay(seed, tc.target)
			if err != nil {
				t.Errorf("%s seed %d: %v", tc.target, seed, err)
				continue
			}
			if r.Target != tc.target {
				t.Errorf("target = %s, want %s", r.Target, tc.target)
			}
		}
	}
	if _, err := BuildLitmusReplay(3, "sm_121a"); err == nil {
		t.Error("GB10 accepted the paired-CTA tensor-memory template")
	}
}

func TestLitmusRetainedReplay(t *testing.T) {
	replay, err := BuildLitmusReplay(1, "sm_103a")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	ref, err := replayartifact.Write(dir, "case.ptx", []byte(replay.PTX))
	if err != nil {
		t.Fatal(err)
	}
	if ref.SHA256 != replay.PTXDigest {
		t.Fatal("archived source differs from replay")
	}
	ptx, err := replayartifact.Read(dir, ref)
	if err != nil {
		t.Fatal(err)
	}
	replay.PTX = string(ptx)
	if err := replay.CheckOutput([]uint32{0x1234}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ref.File), append(ptx, '\n'), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := replayartifact.Read(dir, ref); err == nil {
		t.Fatal("tampered PTX accepted")
	}
}

func TestCLCWitnessReplay(t *testing.T) {
	for _, target := range []string{"sm_103a", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			const seed = 2
			base, err := BuildLitmusReplay(seed, target)
			if err != nil {
				t.Fatal(err)
			}
			witness, err := BuildCLCWitnessReplay(seed, target)
			if err != nil {
				t.Fatal(err)
			}
			if witness.LaunchShape != base.LaunchShape || len(witness.InitialState["out"]) != len(base.InitialState["out"])+1 ||
				witness.PTXDigest == base.PTXDigest {
				t.Fatal("success witness did not preserve launch shape and extend the output")
			}
			q := strings.Index(witness.PTX, "query_cancel.get_first_ctaid")
			marker := strings.LastIndex(witness.PTX, "red.relaxed.gpu.global.add.u32")
			done := strings.LastIndex(witness.PTX, "DONE:")
			if q < 0 || marker <= q || done <= marker || strings.Count(witness.PTX, "red.relaxed.gpu.global.add.u32") != 3 {
				t.Fatalf("success witness not placed inside cancellation branch:\n%s", witness.PTX)
			}
			raw, err := json.Marshal(witness)
			if err != nil {
				t.Fatal(err)
			}
			var replay LitmusReplay
			if err := json.Unmarshal(raw, &replay); err != nil {
				t.Fatal(err)
			}
			for _, tc := range []struct {
				out  []uint32
				want string
			}{
				{[]uint32{1, 1, 0}, "unmeasured"},
				{[]uint32{1, 1, 1}, "witnessed"},
				{[]uint32{1, 1, 2}, ""},
				{[]uint32{0, 2, 1}, ""},
				{[]uint32{1, 1}, ""},
			} {
				got, err := replay.ObserveCLC(tc.out)
				if tc.want == "" {
					if err == nil {
						t.Errorf("accepted invalid observation %v", tc.out)
					}
				} else if err != nil || got.Coverage != tc.want || got.Completed != 2 || got.Cancellations != tc.out[2] {
					t.Errorf("observe %v: %+v, %v", tc.out, got, err)
				}
			}
			replay.CLCWitness = false
			if err := replay.CheckOutput([]uint32{1, 1}); err == nil {
				t.Fatal("accepted replay with stripped witness metadata")
			}
			if _, err := base.ObserveCLC([]uint32{1, 1}); err == nil {
				t.Fatal("legacy exact-once replay counted as witnessed cancellation")
			}
		})
	}
	if _, err := BuildCLCWitnessReplay(1, "sm_103a"); err == nil {
		t.Fatal("accepted non-CLC seed")
	}
}

func ExampleBuildCLCWitnessReplay() {
	replay, err := BuildCLCWitnessReplay(2, "sm_103a")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(replay.LaunchShape.Grid, len(replay.InitialState["out"]))
	// Output: 2 3
}

func ExampleLitmusReplay_ObserveCLC() {
	replay, err := BuildCLCWitnessReplay(2, "sm_103a")
	if err != nil {
		fmt.Println(err)
		return
	}
	observation, err := replay.ObserveCLC([]uint32{1, 1, 0})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(observation.Completed, observation.Coverage)
	// Output: 2 unmeasured
}
