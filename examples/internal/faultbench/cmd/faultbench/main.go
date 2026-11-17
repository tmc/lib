// Command faultbench plants, checks and scores a blinded fault benchmark.
//
// Usage:
//
//	faultbench plant -dir dir [-seed n] [-spec spec.json]
//	faultbench check -dir dir -key-sha256 hex
//	faultbench commit -dir dir
//	faultbench score -dir dir -key-sha256 hex -predictions-sha256 hex [-c 16]
//
// plant draws a benchmark and seals it under dir (see faultbench.Key.Seal),
// printing only the run order and the key's digest, which is recorded
// before any run; check and score refuse a key with another digest. With
// no -seed it draws one from crypto/rand. Each run then serves with its hook file,
// dir/sealed/hooks/ID.json, and writes its artifacts to dir/blinded/ID or
// dir/heldout/ID.
//
// check searches dir/blinded for leak tokens and prints, per run, the
// number of files searched and whether the run is void. The tokens found
// go to dir/sealed/leaks.log, since they include the seed.
//
// commit prints the digest of the tools' predictions (see
// faultbench.Predictions), which is recorded once the analysis is done.
//
// score refuses predictions with any digest but the committed one before
// it opens the key, then repeats the check, reads the tools' outputs, and
// prints the scorecard, with each tool's null gate. It reads dir/analysis/advise/ID.json (advise --format=json),
// dir/analysis/itl/ID.json (itltail output) and
// dir/heldout/ID/servebench.json, whose point at concurrency -c gives the
// ITL p99.
package main

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/examples/internal/faultbench"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "faultbench:", err)
		os.Exit(1)
	}
}

func run(args []string, w io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: faultbench plant|check|commit|score")
	}
	switch args[0] {
	case "plant":
		return plant(args[1:], w)
	case "check":
		return check(args[1:], w)
	case "commit":
		return commit(args[1:], w)
	case "score":
		return score(args[1:], w)
	}
	return fmt.Errorf("unknown command %q", args[0])
}

func plant(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("plant", flag.ContinueOnError)
	dir := fs.String("dir", "", "benchmark directory")
	seed := fs.Uint64("seed", 0, "planter seed (default: random)")
	specFile := fs.String("spec", "", "spec JSON (default: faultbench.DefaultSpec)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dir == "" {
		return fmt.Errorf("plant: -dir is required")
	}
	spec := faultbench.DefaultSpec()
	if *specFile != "" {
		data, err := os.ReadFile(*specFile)
		if err != nil {
			return fmt.Errorf("plant: %w", err)
		}
		spec = faultbench.Spec{}
		if err := json.Unmarshal(data, &spec); err != nil {
			return fmt.Errorf("plant: decode spec: %w", err)
		}
	}
	for *seed < faultbench.MinSeed {
		var b [8]byte
		if _, err := rand.Read(b[:]); err != nil {
			return fmt.Errorf("plant: %w", err)
		}
		*seed = binary.LittleEndian.Uint64(b[:])
	}
	k, err := faultbench.Plant(*seed, spec, faultbench.DefaultCauseMap())
	if err != nil {
		return err
	}
	digest, err := k.Seal(*dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(w, "sealed %d blinded and %d held-out runs under %s; run order in %s\n",
		len(k.Blinded), len(k.HeldOut), *dir, filepath.Join(*dir, "order.txt"))
	fmt.Fprintf(w, "key sha256 %s\n", digest)
	return nil
}

func readKey(dir, digest string) (*faultbench.Key, error) {
	return faultbench.ReadKey(filepath.Join(dir, "sealed", "key.json"), digest)
}

// predictions reads the tools' outputs under dir/analysis and returns
// them with their predictions' digest.
func predictions(dir string) ([]faultbench.Attribution, string, error) {
	attrs, err := readAttributions(filepath.Join(dir, "analysis"))
	if err != nil {
		return nil, "", err
	}
	p, err := faultbench.Predictions(faultbench.DefaultCauseMap(), attrs)
	if err != nil {
		return nil, "", err
	}
	return attrs, p.Digest(), nil
}

func commit(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("commit", flag.ContinueOnError)
	dir := fs.String("dir", "", "benchmark directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	_, digest, err := predictions(*dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(w, "predictions sha256 %s\n", digest)
	return nil
}

// checkRuns runs the leak search and logs the tokens found under sealed.
func checkRuns(k *faultbench.Key, dir string) ([]faultbench.RunLeaks, error) {
	leaks, err := faultbench.CheckRuns(k, filepath.Join(dir, "blinded"))
	if err != nil {
		return nil, err
	}
	var log strings.Builder
	fmt.Fprintf(&log, "tokens: %q\n", k.Tokens())
	for _, r := range leaks {
		fmt.Fprintf(&log, "%s files=%d void=%v\n", r.Run, r.Files, r.Void())
		for _, l := range r.Leaks {
			fmt.Fprintf(&log, "\t%s: %q\n", l.File, l.Token)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "sealed", "leaks.log"), []byte(log.String()), 0o600); err != nil {
		return nil, err
	}
	return leaks, nil
}

func check(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	dir := fs.String("dir", "", "benchmark directory")
	keySHA := fs.String("key-sha256", "", "digest plant printed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	k, err := readKey(*dir, *keySHA)
	if err != nil {
		return err
	}
	leaks, err := checkRuns(k, *dir)
	if err != nil {
		return err
	}
	void := 0
	for _, r := range leaks {
		status := "ok"
		switch {
		case r.Files == 0:
			status, void = "VOID (no artifacts)", void+1
		case r.Void():
			status, void = fmt.Sprintf("VOID (%d leaks)", len(r.Leaks)), void+1
		}
		fmt.Fprintf(w, "%s files=%d %s\n", r.Run, r.Files, status)
	}
	fmt.Fprintf(w, "%d of %d runs void\n", void, len(leaks))
	return nil
}

func score(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("score", flag.ContinueOnError)
	dir := fs.String("dir", "", "benchmark directory")
	keySHA := fs.String("key-sha256", "", "digest plant printed")
	predSHA := fs.String("predictions-sha256", "", "digest commit printed")
	c := fs.Int("c", 16, "servebench concurrency of the measured point")
	if err := fs.Parse(args); err != nil {
		return err
	}
	attrs, digest, err := predictions(*dir)
	if err != nil {
		return err
	}
	if *predSHA == "" || digest != *predSHA {
		return fmt.Errorf("score: predictions have sha256 %s, committed %q; the analysis changed or was not committed", digest, *predSHA)
	}
	k, err := readKey(*dir, *keySHA)
	if err != nil {
		return err
	}
	leaks, err := checkRuns(k, *dir)
	if err != nil {
		return err
	}
	measured := make(map[string]float64)
	var notMeasured []string
	for _, r := range k.HeldOut {
		data, err := os.ReadFile(filepath.Join(*dir, "heldout", r.ID, "servebench.json"))
		if errors.Is(err, os.ErrNotExist) {
			notMeasured = append(notMeasured, r.ID+" (no servebench.json)")
			continue
		}
		if err != nil {
			return err
		}
		p99, err := faultbench.ServebenchP99(data, *c)
		if err != nil {
			notMeasured = append(notMeasured, fmt.Sprintf("%s (%v)", r.ID, err))
			continue
		}
		measured[r.ID] = p99
	}
	sc, err := faultbench.Score(k, faultbench.DefaultCauseMap(), attrs, measured, faultbench.Voided(leaks))
	if err != nil {
		return err
	}
	if err := sc.WriteText(w); err != nil {
		return err
	}
	fmt.Fprintf(w, "\nheld-out runs measured: %d of %d\n", len(measured), len(k.HeldOut))
	for _, s := range notMeasured {
		fmt.Fprintf(w, "NOT_RUN  %s\n", s)
	}
	return nil
}

// readAttributions reads dir/TOOL/ID.json for each tool.
func readAttributions(dir string) ([]faultbench.Attribution, error) {
	var attrs []faultbench.Attribution
	for _, tool := range []string{faultbench.ToolAdvise, faultbench.ToolITL} {
		files, err := filepath.Glob(filepath.Join(dir, tool, "*.json"))
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			run := strings.TrimSuffix(filepath.Base(f), ".json")
			data, err := os.ReadFile(f)
			if err != nil {
				return nil, err
			}
			switch tool {
			case faultbench.ToolAdvise:
				var r advise.Report
				if err := json.Unmarshal(data, &r); err != nil {
					return nil, fmt.Errorf("decode %s: %w", f, err)
				}
				attrs = append(attrs, faultbench.FromAdvise(run, &r))
			case faultbench.ToolITL:
				a, err := faultbench.FromITL(run, data)
				if err != nil {
					return nil, err
				}
				attrs = append(attrs, a)
			}
		}
	}
	return attrs, nil
}
