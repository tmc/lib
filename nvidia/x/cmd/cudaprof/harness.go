package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"debug/macho"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaevidence"
)

// The harness rules campaign and ab enforce, so that a run's receipt says
// what was run, all of it, and whether it is a result:
//
//   - Preflight, before any GPU work: every binary the run executes (the
//     agent, this cudaprof and each arm's command) must match the sha256 a
//     manifest gives it; the agent's embedded revision must be the
//     manifest's source revision; on Linux, ldd -r must resolve every
//     symbol of each; and no agent switch may be inherited (see
//     refuseInheritedSwitches). Any failure refuses the run.
//   - Postflight: every binary is hashed again, and a change is a failed
//     check on evidence, as is a capture whose capability record names an
//     agent revision other than the manifest's.
//   - The run ends in a cudaevidence verdict: COMPLETE, INCOMPLETE or FAIL,
//     with expected and got run counts per arm.
//   - A summary of a metric over runs is UNMEASURED, with no number, from
//     fewer than cudaevidence.MinRuns values.

// A runManifest binds the binaries of a run to the source revision they
// were built from. SHA256 maps each file's path, absolute or relative to
// the manifest's directory, to its hex sha256.
type runManifest struct {
	Revision string            `json:"source_revision"`
	SHA256   map[string]string `json:"sha256"`
}

var revisionPattern = regexp.MustCompile(`^[0-9a-f]{7,64}$`)

// readRunManifest reads a manifest, keyed by each file's resolved path.
func readRunManifest(path string) (runManifest, string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return runManifest{}, "", fmt.Errorf("read manifest: %w", err)
	}
	var m runManifest
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&m); err != nil {
		return runManifest{}, "", fmt.Errorf("decode manifest %s: %w", path, err)
	}
	if !revisionPattern.MatchString(m.Revision) {
		return runManifest{}, "", fmt.Errorf("manifest %s: source_revision %q is not a commit hash", path, m.Revision)
	}
	resolved := make(map[string]string, len(m.SHA256))
	for p, sum := range m.SHA256 {
		if b, err := hex.DecodeString(sum); err != nil || len(b) != 32 {
			return runManifest{}, "", fmt.Errorf("manifest %s: %s: invalid sha256 %q", path, p, sum)
		}
		if !filepath.IsAbs(p) {
			p = filepath.Join(filepath.Dir(path), p)
		}
		if r, err := filepath.EvalSymlinks(p); err == nil {
			p = r
		}
		resolved[p] = sum
	}
	m.SHA256 = resolved
	return m, hashBytes(data), nil
}

func hashBytes(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// A harnessFile is one binary a run executes.
type harnessFile struct {
	Role   string `json:"role"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	// Linkage is "resolved" when ldd -r found every symbol, "static" for a
	// file with no dynamic section, or "unchecked: ..." where ldd -r does
	// not run.
	Linkage   string   `json:"linkage"`
	Undefined []string `json:"undefined,omitempty"`
}

// A harnessPreflight is the receipt of a run's preflight.
type harnessPreflight struct {
	Manifest       string        `json:"manifest"`
	ManifestSHA256 string        `json:"manifest_sha256"`
	Revision       string        `json:"source_revision"`
	AgentRevision  string        `json:"agent_revision"`
	Files          []harnessFile `json:"files"`
}

// A harnessPostflight is the receipt of a run's postflight. Changed names
// each file whose hash differs from its preflight hash.
type harnessPostflight struct {
	Files   []harnessFile `json:"files"`
	Changed []string      `json:"changed,omitempty"`
}

// harness holds what preflight runs, so tests can replace the linker check
// and the agent's revision reader.
type harness struct {
	manifest      string
	ldd           func(path string, env []string) (undefined []string, static bool, err error)
	agentRevision func(path string) (string, error)
}

func defaultHarness(manifest string) harness {
	return harness{manifest: manifest, ldd: lddUndefined, agentRevision: readAgentRevision}
}

// harnessRole is a binary and the role it plays in a run.
type harnessRole struct{ role, path string }

// preflight checks files, which must include one with role "agent",
// against the manifest. env is the environment ldd runs under. It returns
// every problem it finds, not only the first.
func (h harness) preflight(files []harnessRole, env []string) (harnessPreflight, error) {
	var p harnessPreflight
	if h.manifest == "" {
		return p, errors.New("preflight: no manifest")
	}
	m, sum, err := readRunManifest(h.manifest)
	if err != nil {
		return p, fmt.Errorf("preflight: %w", err)
	}
	p.Manifest, p.ManifestSHA256, p.Revision = h.manifest, sum, m.Revision
	var bad []string
	agent := ""
	for _, f := range files {
		hf := harnessFile{Role: f.role, Path: f.path}
		if r, err := filepath.Abs(f.path); err == nil {
			hf.Path = r
		}
		if r, err := filepath.EvalSymlinks(hf.Path); err == nil {
			hf.Path = r
		}
		hf.SHA256, err = campaignHash(hf.Path)
		if err != nil {
			bad = append(bad, fmt.Sprintf("%s: %v", f.role, err))
			p.Files = append(p.Files, hf)
			continue
		}
		switch want, ok := m.SHA256[hf.Path]; {
		case !ok:
			bad = append(bad, fmt.Sprintf("%s: manifest has no sha256 for %s", f.role, hf.Path))
		case want != hf.SHA256:
			bad = append(bad, fmt.Sprintf("%s: %s has sha256 %s, manifest says %s", f.role, hf.Path, hf.SHA256, want))
		}
		undefined, static, err := h.ldd(hf.Path, env)
		switch {
		case errors.Is(err, errLddUnavailable):
			hf.Linkage = "unchecked: ldd -r runs on Linux only"
		case err != nil:
			bad = append(bad, fmt.Sprintf("%s: %v", f.role, err))
		case static:
			hf.Linkage = "static"
		case len(undefined) > 0:
			hf.Linkage, hf.Undefined = "unresolved", undefined
			bad = append(bad, fmt.Sprintf("%s: ldd -r %s: %s", f.role, hf.Path, strings.Join(undefined, "; ")))
		default:
			hf.Linkage = "resolved"
		}
		if f.role == "agent" {
			agent = hf.Path
		}
		p.Files = append(p.Files, hf)
	}
	if agent == "" {
		bad = append(bad, "no agent to check")
	} else if rev, err := h.agentRevision(agent); err != nil {
		bad = append(bad, fmt.Sprintf("agent revision: %v", err))
	} else {
		p.AgentRevision = rev
		if !revisionMatches(rev, m.Revision) {
			bad = append(bad, fmt.Sprintf("agent revision %q is not the manifest's source revision %s", rev, m.Revision))
		}
	}
	if len(bad) > 0 {
		return p, fmt.Errorf("preflight refused: %s", strings.Join(bad, "; "))
	}
	return p, nil
}

// postflight hashes every preflight file again.
func (p harnessPreflight) postflight() harnessPostflight {
	var post harnessPostflight
	for _, f := range p.Files {
		now := harnessFile{Role: f.Role, Path: f.Path}
		sum, err := campaignHash(f.Path)
		now.SHA256 = sum
		switch {
		case err != nil:
			post.Changed = append(post.Changed, fmt.Sprintf("%s: %s: %v", f.Role, f.Path, err))
		case sum != f.SHA256:
			post.Changed = append(post.Changed, fmt.Sprintf("%s: %s: sha256 %s at preflight, %s at postflight", f.Role, f.Path, f.SHA256, sum))
		}
		post.Files = append(post.Files, now)
	}
	return post
}

// revisionMatches reports whether an agent's embedded revision names the
// manifest's: the same hash, or an abbreviation of at least 7 digits. A
// "-dirty" build matches nothing.
func revisionMatches(agent, manifest string) bool {
	return revisionPattern.MatchString(agent) && strings.HasPrefix(manifest, agent)
}

// captureRevisionFailure returns why a capture's capability record does not
// bind it to the manifest's revision, or "" when it does.
func captureRevisionFailure(capability []byte, manifest string) string {
	rev := agentRevision(capability)
	if !revisionMatches(rev, manifest) {
		return fmt.Sprintf("capability agent_revision %q is not the manifest's source revision %s", rev, manifest)
	}
	return ""
}

// agentRevisionSymbol is the agent's exported revision string.
const agentRevisionSymbol = "cudaprof_agent_revision"

// readAgentRevision reads the revision an agent was built from out of its
// exported cudaprof_agent_revision symbol, without loading it.
func readAgentRevision(path string) (string, error) {
	if f, err := elf.Open(path); err == nil {
		defer f.Close()
		syms, _ := f.DynamicSymbols()
		if all, err := f.Symbols(); err == nil {
			syms = append(syms, all...)
		}
		for _, s := range syms {
			if s.Name != agentRevisionSymbol || s.Section == elf.SHN_UNDEF || int(s.Section) >= len(f.Sections) {
				continue
			}
			sect := f.Sections[s.Section]
			return symbolString(sect.Open(), s.Value-sect.Addr, s.Size)
		}
		return "", fmt.Errorf("%s: no %s symbol", path, agentRevisionSymbol)
	}
	if f, err := macho.Open(path); err == nil {
		defer f.Close()
		if f.Symtab != nil {
			for _, s := range f.Symtab.Syms {
				if s.Name != "_"+agentRevisionSymbol || s.Sect == 0 || int(s.Sect) > len(f.Sections) {
					continue
				}
				sect := f.Sections[s.Sect-1]
				return symbolString(sect.Open(), s.Value-sect.Addr, 256)
			}
		}
		return "", fmt.Errorf("%s: no %s symbol", path, agentRevisionSymbol)
	}
	return "", fmt.Errorf("%s: not an ELF or Mach-O file", path)
}

// symbolString reads the NUL-terminated string of at most size bytes at
// off in r.
func symbolString(r io.ReadSeeker, off, size uint64) (string, error) {
	if size == 0 || size > 256 {
		size = 256
	}
	if _, err := r.Seek(int64(off), io.SeekStart); err != nil {
		return "", err
	}
	b := make([]byte, size)
	n, err := io.ReadFull(r, b)
	if err != nil && n == 0 {
		return "", err
	}
	b = b[:n]
	i := bytes.IndexByte(b, 0)
	if i < 0 {
		return "", errors.New("agent revision is not NUL-terminated")
	}
	return string(b[:i]), nil
}

var errLddUnavailable = errors.New("ldd -r runs on Linux only")

// lddUndefined runs ldd -r on path, which relocates it as the dynamic
// loader would with LD_BIND_NOW and runs none of it, and returns each
// undefined symbol and missing library it reports. static is true for a
// file with no dynamic section.
func lddUndefined(path string, env []string) (undefined []string, static bool, err error) {
	if runtime.GOOS != "linux" {
		return nil, false, errLddUnavailable
	}
	cmd := exec.Command("ldd", "-r", path)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if bytes.Contains(out, []byte("not a dynamic executable")) {
		return nil, true, nil
	}
	undefined = lddProblems(out)
	if err != nil && len(undefined) == 0 {
		return nil, false, fmt.Errorf("ldd -r %s: %v: %s", path, err, bytes.TrimSpace(out))
	}
	return undefined, false, nil
}

// lddProblems returns ldd's undefined symbol and missing library lines.
func lddProblems(out []byte) []string {
	var bad []string
	for line := range strings.SplitSeq(string(out), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "undefined symbol:") || strings.HasSuffix(line, "=> not found") {
			bad = append(bad, line)
		}
	}
	return slices.Compact(bad)
}

// The rules of a verdict, stated in each receipt.
const verdictRules = "COMPLETE: every planned run happened and passed every check. " +
	"INCOMPLETE: a planned run is missing or did not finish (exit status, timeout, unreadable or unsuccessful capture, contaminated isolation), and no check failed. " +
	"FAIL: a check failed on evidence: wrong output, iteration or shape gate, an artifact or binary that changed, an agent revision other than the manifest's, a budget the agent ran with or a switch it took other than the one exported, or a record of runs that contradicts the plan. " +
	"UNQUALIFIED: every run happened and passed every check that could be evaluated, and a check the result needs could not be: a shape gate with no NVTX application metadata to match on, one whose unmatched kernels lack evidence identically in both arms, or one declared off; it is not a pass. " +
	"An arm run in a diagnostic configuration (CUDAPROF_API_CALLBACKS=all), whether its knobs export it or its captures' agent reports it, makes the result UNQUALIFIED at best: its numbers are reported, never qualified as a normal arm's. " +
	"FAIL outranks INCOMPLETE, INCOMPLETE outranks UNQUALIFIED. " +
	"A summary over runs is UNMEASURED, with no number, from fewer than 6 values."

// diagnosticArms names, for each arm, the diagnostic switches it ran with
// (see nativeKnob.Diagnostic): the ones its exported knobs turn on and the
// ones its captures' agent reports. A diagnostic arm's overhead is the
// diagnostic's, so a result with one is reported and UNQUALIFIED at best;
// it can never pass as a normal arm, however its runs went.
type diagnosticArms map[string][]string

// add records why for arm, once each.
func (d diagnosticArms) add(arm string, why []string) {
	for _, w := range why {
		if !slices.Contains(d[arm], w) {
			d[arm] = append(d[arm], w)
		}
	}
}

// unqualify returns j unqualified by every diagnostic arm, or j itself
// when there is none.
func (d diagnosticArms) unqualify(j cudaevidence.Judgment) cudaevidence.Judgment {
	if len(d) == 0 {
		return j
	}
	var parts []string
	for _, arm := range slices.Sorted(maps.Keys(d)) {
		parts = append(parts, arm+": "+strings.Join(d[arm], ", "))
	}
	return j.Unqualify("diagnostic configuration (" + strings.Join(parts, "; ") + "); its numbers are reported, not qualified")
}

// captureDiagnostic names the diagnostic switches cap's agent reports.
func captureDiagnostic(cap *cudacapture.Capture) []string {
	var status struct {
		Status struct {
			Capability json.RawMessage `json:"capability"`
		} `json:"status"`
	}
	if json.Unmarshal(cap.Files["capture-status.json"], &status) != nil {
		return nil
	}
	return diagnosticKnobs(status.Status.Capability)
}

// A harnessVerdict is a judgment and the rules it was made under.
type harnessVerdict struct {
	cudaevidence.Judgment
	Rules string `json:"rules"`
}

func judge(plan []cudaevidence.Planned, runs []cudaevidence.Run, failures []string) harnessVerdict {
	return harnessVerdict{Judgment: cudaevidence.Judge(plan, runs, failures), Rules: verdictRules}
}

// write prints the per-arm counts and ends with the verdict line.
func (v harnessVerdict) write(w io.Writer) {
	for _, a := range v.Arms {
		fmt.Fprintf(w, "arm %s: expected %d got %d (failed %d, errored %d, missing %d)\n", a.Arm, a.Expected, a.Got, a.Failed, a.Errored, a.Missing)
	}
	for _, r := range v.Reasons {
		fmt.Fprintf(w, "reason: %s\n", r)
	}
	fmt.Fprintf(w, "VERDICT %s\n", v.Verdict)
}

// A checkFailure is a run's check that failed on evidence, as opposed to a
// run that did not finish.
type checkFailure struct {
	check string
	err   error
}

func (e *checkFailure) Error() string { return e.check + ": " + e.err.Error() }
func (e *checkFailure) Unwrap() error { return e.err }

func failedCheck(check string, err error) error { return &checkFailure{check, err} }

// runOutcome classifies a run's error.
func runOutcome(err error) cudaevidence.Outcome {
	var c *checkFailure
	switch {
	case err == nil:
		return cudaevidence.Passed
	case errors.As(err, &c):
		return cudaevidence.Failed
	}
	return cudaevidence.Errored
}

// captureHarnessCheck checks a capture against the preflight: its
// capability record must name the manifest's revision, and the agent must
// have run with every budget the launcher exported and taken every switch
// as the launcher exported it. The knobs are checked again here, from the
// receipt and the capability record the status holds, as well as through
// the status's own native_knob_mismatch. A capture without a readable
// status is a run that produced nothing to check.
func captureHarnessCheck(cap *cudacapture.Capture, revision string) error {
	var status struct {
		Status struct {
			Capability json.RawMessage            `json:"capability"`
			Knobs      map[string]nativeKnobValue `json:"native_knobs"`
			Mismatch   []string                   `json:"native_knob_mismatch"`
		} `json:"status"`
	}
	if err := json.Unmarshal(cap.Files["capture-status.json"], &status); err != nil {
		return fmt.Errorf("capture status: %w", err)
	}
	if f := captureRevisionFailure(status.Status.Capability, revision); f != "" {
		return failedCheck("agent revision", errors.New(f))
	}
	m := slices.Concat(status.Status.Mismatch, checkNativeKnobs(status.Status.Knobs, status.Status.Capability))
	slices.Sort(m)
	if m = slices.Compact(m); len(m) > 0 {
		return failedCheck("native knobs", errors.New(strings.Join(m, "; ")))
	}
	return nil
}

const manifestUsage = "usage: cudaprof manifest -revision REV file..."

// runManifestCommand implements "cudaprof manifest": it writes the manifest
// campaign and ab read, naming rev and the sha256 of each file at its
// resolved absolute path.
func runManifestCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("manifest", flag.ContinueOnError)
	fs.SetOutput(stdout)
	rev := fs.String("revision", "", "source `revision` the files were built from (a commit hash)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if !revisionPattern.MatchString(*rev) || fs.NArg() == 0 {
		return errors.New(manifestUsage)
	}
	m := runManifest{Revision: *rev, SHA256: map[string]string{}}
	for _, f := range fs.Args() {
		p, err := filepath.Abs(f)
		if err == nil {
			p, err = filepath.EvalSymlinks(p)
		}
		if err != nil {
			return fmt.Errorf("manifest: %w", err)
		}
		if m.SHA256[p], err = campaignHash(p); err != nil {
			return fmt.Errorf("manifest: %w", err)
		}
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	_, err = stdout.Write(append(data, '\n'))
	return err
}
