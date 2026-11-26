package ptxast

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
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
