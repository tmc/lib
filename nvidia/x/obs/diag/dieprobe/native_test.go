package dieprobe

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestNative(t *testing.T) {
	if os.Getenv("DIEPROBE_NATIVE") != "1" {
		t.Skip("set DIEPROBE_NATIVE=1 under gpu-lock")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("DIEPROBE_NATIVE requires gpu-lock")
	}
	commit := os.Getenv("DIEPROBE_COMMIT")
	if len(commit) != 40 || strings.Trim(commit, "0123456789abcdef") != "" {
		t.Fatal("set DIEPROBE_COMMIT to the full source revision")
	}
	if file := os.Getenv("DIEPROBE_CHILD"); file != "" {
		index, err := strconv.Atoi(filepath.Base(file))
		if err != nil {
			t.Fatal(err)
		}
		r, err := runNative(commit, index)
		if err != nil {
			t.Fatal(err)
		}
		if err := writeJSON(file, r); err != nil {
			t.Fatal(err)
		}
		return
	}
	out := os.Getenv("DIEPROBE_OUT")
	if !filepath.IsAbs(out) {
		t.Fatal("set DIEPROBE_OUT to an absolute receipt prefix")
	}
	for _, file := range []string{out + ".json", out + ".md"} {
		if _, err := os.Lstat(file); !os.IsNotExist(err) {
			t.Fatalf("receipt path must be unused: %s (%v)", file, err)
		}
	}
	scratch := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 19*time.Minute)
	defer cancel()
	var runs []receipt
	for i := range 3 {
		file := filepath.Join(scratch, strconv.Itoa(i))
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestNative$", "-test.timeout=6m")
		cmd.Env = append(os.Environ(), "DIEPROBE_CHILD="+file)
		if log, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("process %d: %v\n%s", i, err, log)
		}
		var run receipt
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &run); err != nil {
			t.Fatal(err)
		}
		runs = append(runs, run)
	}
	r, err := addProcesses(runs)
	if err != nil {
		t.Fatal(err)
	}
	if !r.DomainCountReported || r.DomainCount < 2 {
		if r.SmokeSMCount <= 0 || len(r.SMs) != 0 || len(r.GreenSMs) != 0 || len(r.Measurements) != 0 || len(r.Fabric) != 0 {
			t.Fatal("invalid topology smoke receipt")
		}
		t.Logf("%s: topology smoke observed %d SMs (domain count reported: %t)", r.Device.Name, r.SmokeSMCount, r.DomainCountReported)
	} else if err := nullDrift(r, 0.05); err != nil {
		if writeErr := os.WriteFile(out+".md", []byte(markdown(r)+"\nRecord withheld: "+err.Error()+".\n"), 0o600); writeErr != nil {
			t.Fatal(writeErr)
		}
		t.Fatalf("per-domain record withheld: %v", err)
	}
	if err := writeJSON(out+".json", r); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out+".md", []byte(markdown(r)), 0o600); err != nil {
		t.Fatal(err)
	}
	if r.SmokeSMCount == 0 {
		t.Logf("%s, %d domains, SMs %v, %d timed rows", r.Device.Name, r.DomainCount, r.SMs, len(r.Measurements))
	}
}

func writeJSON(file string, r receipt) error {
	raw, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(file, append(raw, '\n'), 0o600)
}

func markdown(r receipt) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Die locality measurements\n\n%s (%s), CUDA driver %d, %s.\n\nSource revision `%s`.\n\n",
		r.Device.Name, r.Device.Architecture, r.Conditions.CUDADriver, r.Conditions.Compiler, r.Conditions.Commit)
	if r.DomainCountReported {
		fmt.Fprintf(&b, "Reported locality domain count: %d.\n\n", r.DomainCount)
	} else {
		b.WriteString("CUDA locality domain count unreported.\n\n")
	}
	if r.SmokeSMCount > 0 {
		fmt.Fprintf(&b, "Topology smoke observed %d SMs.\n\n", r.SmokeSMCount)
	}
	for d, ids := range r.SMs {
		fmt.Fprintf(&b, "- Domain %d, %d SMs: %v\n", d, len(ids), ids)
	}
	fmt.Fprintf(&b, "\nFabric counters: %s.\n\n", r.FabricStatus)
	if len(r.Measurements) > 0 {
		b.WriteString("| Workload | Layout | Bytes | Median | Unit | Process medians |\n|---|---|---:|---:|---|---|\n")
		for _, m := range r.Measurements {
			fmt.Fprintf(&b, "| %s | %s | %d | %.6g | %s | %v |\n", m.Workload, m.Layout, m.Bytes, m.Median, m.Unit, m.ProcessMedians)
		}
	}
	return b.String()
}
