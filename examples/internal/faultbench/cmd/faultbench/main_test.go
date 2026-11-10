package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/faultbench"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

// rule names each class alone, as a perfect advise would.
var rule = map[faultbench.Class]string{
	faultbench.DelayedKernel: "op-base",
	faultbench.LazyCapture:   "iteration-graph-rebuild",
	faultbench.ExtraSync:     "iteration-host-sync",
	faultbench.L2Neighbour:   "stall-mem",
	faultbench.WrongChunk:    "op-prefill-base",
}

func write(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestPlantCheckScore(t *testing.T) {
	const seed = 7_777_777_777_777
	dir := t.TempDir()
	var out bytes.Buffer
	if err := run([]string{"plant", "-dir", dir, "-seed", fmt.Sprint(seed)}, &out); err != nil {
		t.Fatal(err)
	}
	k, err := faultbench.ReadKey(filepath.Join(dir, "sealed", "key.json"))
	if err != nil {
		t.Fatal(err)
	}
	leaky := k.Blinded[0].ID
	for _, r := range k.Blinded {
		step := `{"step_id":1,"wall_ms":11}`
		if r.ID == leaky {
			step = fmt.Sprintf(`{"step_id":1,"seed":%d}`, uint64(seed))
		}
		write(t, filepath.Join(dir, "blinded", r.ID, "steps.jsonl"), []byte(step))
		var rep advise.Report
		if c := k.Instances[r.Instance].Class; c != faultbench.NoFault {
			rep.Items = []advise.Item{{Rule: rule[c], Severity: advise.SeverityCost}}
		}
		data, err := json.Marshal(rep)
		if err != nil {
			t.Fatal(err)
		}
		write(t, filepath.Join(dir, "analysis", "advise", r.ID+".json"), data)
	}
	for i, r := range k.HeldOut {
		if i == 0 {
			continue // left unmeasured
		}
		p99 := 0.011
		if r.Arm == faultbench.ArmFault {
			p99 = 0.022
		}
		write(t, filepath.Join(dir, "heldout", r.ID, "servebench.json"),
			[]byte(fmt.Sprintf(`{"points":[{"concurrency":16,"valid":true,"summary":{"itl":{"n":100,"p99":%v}}}]}`, p99)))
	}

	if err := run([]string{"check", "-dir", dir}, &out); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"score", "-dir", dir}, &out); err != nil {
		t.Fatal(err)
	}
	got := out.String()
	for _, s := range []string{
		leaky + " files=1 VOID (1 leaks)",
		"1 of 24 runs void",
		"void (leak search): 1 run(s) " + leaky,
		"fault instances named: 10 of 10",
		"no-fault runs given a cause: 0 of 4",
		"held-out runs measured: 39 of 40",
		"NOT_RUN  " + k.HeldOut[0].ID + " (no servebench.json)",
		"+1.000",
	} {
		if !strings.Contains(got, s) {
			t.Errorf("output lacks %q:\n%s", s, got)
		}
	}
	for _, tok := range []string{fmt.Sprint(uint64(seed)), fmt.Sprintf("%x", uint64(seed))} {
		if strings.Contains(got, tok) {
			t.Errorf("output prints the seed %s", tok)
		}
	}
	log, err := os.ReadFile(filepath.Join(dir, "sealed", "leaks.log"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(log), leaky+" files=1 void=true") {
		t.Errorf("leaks.log:\n%s", log)
	}

	// A held-out run's analysis must stop the scoring.
	write(t, filepath.Join(dir, "analysis", "advise", k.HeldOut[1].ID+".json"), []byte(`{"items":[]}`))
	if err := run([]string{"score", "-dir", dir}, &out); err == nil || !strings.Contains(err.Error(), "held-out") {
		t.Errorf("score with an analysed held-out run: %v", err)
	}
}
