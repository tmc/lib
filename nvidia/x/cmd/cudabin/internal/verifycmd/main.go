package verifycmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// Run executes "cudabin verify". When kernelcheck started this process as
// a child, Run serves that request and exits instead.
func Run(args []string) int {
	kernelcheck.RunChild()
	return run(args, os.Stdout, os.Stderr)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(stderr)

	baseFlag := fs.String("base", "", "baseline `cubin` (.cubin or .cubin.hex); default resolves in receipt directory")
	candFlag := fs.String("cand", "", "candidate `cubin` (.cubin or .cubin.hex); default resolves in receipt directory")
	baseSASS := fs.String("base-sass", "", "optional nvdisasm -hex .sass listing for baseline")
	candSASS := fs.String("cand-sass", "", "optional nvdisasm -hex .sass listing for candidate")
	staticOnly := fs.Bool("static", false, "verify static ELF/SASS contracts, digests, and schema without a GPU")
	asJSON := fs.Bool("json", false, "emit verification report as JSON")
	baseScores := fs.String("base-scores", "", "baseline per-item score `file` (JSONL) named by the receipt's quality section")
	candScores := fs.String("cand-scores", "", "candidate per-item score `file` (JSONL) named by the receipt's quality section")
	toolOutputBytes := fs.Int64("tool-output-bytes", 0, "most `bytes` nvdisasm may write in one static check (0: 256 MiB)")
	toolTimeout := fs.Duration("tool-timeout", 0, "longest one nvdisasm run may take (0: 1m)")
	blobsDir := fs.String("blobs", "", "parity bundle blobs `dir` (default: blobs next to the receipt)")
	var envDirs dirList
	fs.Var(&envDirs, "env", "`dir` of environment-supplied files (authors' originals and oracles), found by digest; repeatable")
	timingRuns := fs.Int("timing-runs", 0, "independent re-timing runs (>= 3); default the receipt's recorded number")

	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: cudabin verify [-base path] [-cand path] [-static] [-timing-runs n] [-json] [-base-scores file -cand-scores file] [-blobs dir] [-env dir] <receipt.json>")
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return 2
	}
	if *timingRuns != 0 && *timingRuns < receipt.MinTimingRuns {
		fmt.Fprintf(stderr, "cudabin verify: -timing-runs %d, want >= %d\n", *timingRuns, receipt.MinTimingRuns)
		return 2
	}

	if *toolOutputBytes < 0 || *toolTimeout < 0 {
		fmt.Fprintln(stderr, "cudabin verify: -tool-output-bytes and -tool-timeout must not be negative")
		return 2
	}
	receiptPath := fs.Arg(0)
	rawReceipt, err := os.ReadFile(receiptPath)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
		return 2
	}
	r, err := receipt.Parse(rawReceipt)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
		return 2
	}

	receiptDir := filepath.Dir(receiptPath)
	// A receipt may have no baseline, and a program candidate is not a
	// cubin: its digest is checked against its port or the bundle.
	var basePath, candPath string
	var baseCubin, candCubin []byte
	if r.Baseline.SHA256 != "" || *baseFlag != "" {
		basePath, baseCubin, err = resolveCubin(*baseFlag, receiptDir, r.Baseline, "baseline")
		if err != nil {
			fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
			return 2
		}
	}
	if r.Candidate.Kind == "" {
		candPath, candCubin, err = resolveCubin(*candFlag, receiptDir, r.Candidate, "candidate")
		if err != nil {
			fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
			return 2
		}
	}

	var runner receipt.Runner = kernelcheck.VerifierRunner{
		StaticOnly: *staticOnly,
		BaseSASS:   kernelcheck.ResolveSASSSidecar(basePath, *baseSASS),
		CandSASS:   kernelcheck.ResolveSASSSidecar(candPath, *candSASS),
		Static: kernelcheck.Checker{Disassembler: sass.Disassembler{
			MaxOutputBytes: *toolOutputBytes,
			Timeout:        *toolTimeout,
		}},
		TimingRuns: *timingRuns,
	}
	if (*baseScores == "") != (*candScores == "") {
		fmt.Fprintln(stderr, "cudabin verify: -base-scores and -cand-scores go together")
		return 2
	}
	if *baseScores != "" {
		var sf receipt.ScoreFiles
		if sf.Base, err = os.ReadFile(*baseScores); err == nil {
			sf.Cand, err = os.ReadFile(*candScores)
		}
		if err != nil {
			fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
			return 2
		}
		runner = qualityRunner{runner, sf}
	}

	if r.Parity != nil {
		if !*staticOnly {
			// The re-run needs the parity runner and its embedded driver.
			fmt.Fprintln(stderr, "cudabin verify: plain verify of a parity receipt needs the parity runner, which this cudabin does not have; use -static")
			return 2
		}
		dir := *blobsDir
		if dir == "" {
			dir = receipt.DefaultBlobsDir(receiptPath)
		}
		env, err := indexDirs(envDirs)
		if err != nil {
			fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
			return 2
		}
		runner = parityStore{Runner: runner, b: &receipt.Bundle{Dir: dir}, env: env, driver: driverDigest}
	}

	rep, err := receipt.Verify(context.Background(), r, baseCubin, candCubin, runner)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
		return 2
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "cudabin verify: %v\n", err)
			return 2
		}
	} else {
		printText(stdout, rep)
		if *toolOutputBytes != 0 || *toolTimeout != 0 {
			// Zero means the default (256 MiB, 1m), as in cudatool.Limits.
			fmt.Fprintf(stdout, "tool limits: output_bytes=%d timeout=%v (0 = default)\n", *toolOutputBytes, *toolTimeout)
		}
	}

	if !rep.Agree {
		return 1
	}
	return 0
}

// qualityRunner adds a score-file [receipt.QualityRunner] to a runner.
type qualityRunner struct {
	receipt.Runner
	receipt.ScoreFiles
}

// driverDigest is the digest of the parity driver this cudabin embeds, or
// "" while it embeds none. With none, verify cannot check a run subject's
// driver_sha256, so a parity claim stays unverified.
var driverDigest = ""

// parityStore adds a [receipt.ParityStore] to a runner: the bundle, the
// environment files by digest, and the embedded driver's digest.
type parityStore struct {
	receipt.Runner
	b      *receipt.Bundle
	env    map[string]string // digest -> path
	driver string
}

func (s parityStore) ParityBundle() *receipt.Bundle { return s.b }
func (s parityStore) DriverSHA256() string          { return s.driver }

func (s parityStore) EnvironmentFile(digest string) ([]byte, error) {
	p, ok := s.env[digest]
	if !ok {
		return nil, &receipt.MissingBlobError{Digest: digest}
	}
	return os.ReadFile(p)
}

// dirList is a repeatable directory flag.
type dirList []string

func (d *dirList) String() string     { return strings.Join(*d, ",") }
func (d *dirList) Set(s string) error { *d = append(*d, s); return nil }

// indexDirs returns the regular files directly inside dirs by digest.
func indexDirs(dirs []string) (map[string]string, error) {
	idx := make(map[string]string)
	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, fmt.Errorf("environment: %w", err)
		}
		for _, e := range entries {
			if !e.Type().IsRegular() {
				continue
			}
			p := filepath.Join(dir, e.Name())
			data, err := os.ReadFile(p)
			if err != nil {
				return nil, fmt.Errorf("environment: %w", err)
			}
			idx[receipt.DigestBytes(data)] = p
		}
	}
	return idx, nil
}

func resolveCubin(explicitPath, dir string, ka receipt.KernelArtifact, role string) (string, []byte, error) {
	if explicitPath != "" {
		b, err := kernelcheck.ReadCubin(explicitPath)
		if err != nil {
			return "", nil, fmt.Errorf("read %s cubin: %w", role, err)
		}
		return explicitPath, b, nil
	}
	if ka.SourceHint != "" && !strings.ContainsAny(ka.SourceHint, `/\`) && ka.SourceHint != "." && ka.SourceHint != ".." {
		cand := filepath.Join(dir, ka.SourceHint)
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			b, err := kernelcheck.ReadCubin(cand)
			if err != nil {
				return "", nil, fmt.Errorf("read %s cubin %s: %w", role, ka.SourceHint, err)
			}
			return cand, b, nil
		}
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", nil, fmt.Errorf("locate %s cubin: %w", role, err)
	}
	var scanned []string
	var firstBytes []byte
	var firstPath string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		low := strings.ToLower(e.Name())
		if !strings.HasSuffix(low, ".cubin") && !strings.HasSuffix(low, ".cubin.hex") {
			continue
		}
		p := filepath.Join(dir, e.Name())
		b, err := kernelcheck.ReadCubin(p)
		if err != nil {
			continue
		}
		scanned = append(scanned, p)
		if firstPath == "" {
			firstPath, firstBytes = p, b
		}
		if receipt.DigestBytes(b) == ka.SHA256 {
			return p, b, nil
		}
	}
	if len(scanned) == 1 {
		// Pass the single candidate cubin to receipt.Verify so a tampered SHA256
		// produces a field-level DISAGREE (exit 1) rather than a missing-file error.
		return firstPath, firstBytes, nil
	}
	return "", nil, fmt.Errorf("cannot locate %s cubin in %s (pass -%s)", role, dir, role[:4])
}

func printText(w io.Writer, rep *receipt.VerifyReport) {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	for _, f := range rep.Fields {
		status := "AGREE"
		if !f.Agree {
			status = "DISAGREE"
		}
		extra := ""
		if !f.Agree {
			extra = fmt.Sprintf("recorded=%s observed=%s", f.Recorded, f.Observed)
			if f.Detail != "" {
				extra += " (" + f.Detail + ")"
			}
		} else if f.Field == "timing.verdict" && f.Observed != "" {
			extra = f.Observed
		}
		if extra != "" {
			fmt.Fprintf(tw, "%s\t%s\t%s\n", status, f.Field, extra)
		} else {
			fmt.Fprintf(tw, "%s\t%s\n", status, f.Field)
		}
	}
	tw.Flush()
	if len(rep.Skipped) > 0 {
		fmt.Fprintf(w, "skipped: %s (mode=%s)\n", strings.Join(rep.Skipped, ", "), rep.Mode)
	}
	if rep.Agree {
		note := rep.StatusNote
		if len(rep.Assumptions) > 0 {
			note += ", valid for " + strings.Join(rep.Assumptions, " and ")
		}
		fmt.Fprintf(w, "verify: AGREE (receipt=%s, %s)", rep.Verdict, note)
		if rep.ClaimScope != "" {
			fmt.Fprintf(w, " scope: %s", rep.ClaimScope)
		}
		fmt.Fprintln(w)
		claims := fmt.Sprintf("claims: timing=%s correctness=%s", rep.Timing, rep.Correctness)
		if rep.Quality != "" {
			claims += " quality=" + string(rep.Quality)
		}
		if rep.AssumptionsCheck != receipt.ClaimNotClaimed {
			claims += " assumptions=" + string(rep.AssumptionsCheck)
		}
		fmt.Fprintln(w, claims)
		for _, s := range rep.Info {
			fmt.Fprintf(w, "info: %s\n", s)
		}
		if rep.ClaimAssessment != "" {
			fmt.Fprintf(w, "claim: %s\n", rep.ClaimAssessment)
		}
	} else {
		fmt.Fprintf(w, "verify: DISAGREE\n")
	}
	for _, d := range rep.Detection {
		fmt.Fprintf(w, "detection: %s\n", d)
	}
	if len(rep.Missing) > 0 {
		fmt.Fprintf(w, "missing: %d blobs: %s\n", len(rep.Missing), strings.Join(rep.Missing, ", "))
	}
	for _, id := range slices.Sorted(maps.Keys(rep.EnvObserved)) {
		if o := rep.EnvObserved[id]; o != nil {
			fmt.Fprintf(w, "env_observed %s (verifier, informational): values=%v hashed=%v\n", id, o.Values, slices.Sorted(maps.Keys(o.Hashed)))
		}
	}
	if len(rep.NotRerun) > 0 {
		fmt.Fprintf(w, "not re-run (outside parity.refutes): %s\n", strings.Join(rep.NotRerun, ", "))
	}
}
