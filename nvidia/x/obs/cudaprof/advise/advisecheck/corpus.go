package advisecheck

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Schema names.
const (
	ManifestSchema = "advisecheck-manifest/v1"
	LabelsSchema   = "advisecheck-labels/v1"
)

// A Manifest lists the cases of a corpus. It holds no ground truth.
type Manifest struct {
	Schema string `json:"schema"`
	Cases  []Case `json:"cases"`
}

// A Case is one capture and the advise report produced from it. Paths are
// relative to the manifest's directory.
type Case struct {
	ID            string `json:"id"`
	Capture       string `json:"capture"`
	CaptureSHA256 string `json:"capture_sha256"`
	Report        string `json:"report"`
	ReportSHA256  string `json:"report_sha256"`
}

// Labels hold the ground truth of a corpus, kept apart from the manifest
// and from every capture.
type Labels struct {
	Schema string  `json:"schema"`
	Cases  []Label `json:"cases"`
}

// A Label is the ground truth of one case. It comes from the planted knob,
// never from advise.
type Label struct {
	Case    string  `json:"case"`
	Cause   string  `json:"cause"`
	Knob    string  `json:"knob"`
	Setting float64 `json:"setting"` // 0 means the cause is absent
	// Kernel is the planted kernel, or "" for a cause of the whole capture
	// such as host idle.
	Kernel string `json:"kernel,omitempty"`
	// Expect lists the rule ids the cause should fire when Setting != 0,
	// and that must stay silent when Setting == 0.
	Expect []string `json:"expect"`
	// Confirm names the independent counter that showed the cause moved,
	// read on a separate pass and not an input of the rules in Expect. A
	// case without one is CIRCULAR for every rule; see Circular.
	Confirm string `json:"confirm,omitempty"`
}

// Circular reports whether l's ground truth is circular for r: no counter
// confirms the cause, or the confirming counter is one of r's inputs, so
// that agreement with r would be r agreeing with itself. A circular case
// is excluded from r's score.
//
// The counter is matched against r.Inputs by name, ignoring case: it is
// circular when its words appear in order in r.Inputs (Confirm "SASS" for
// a rule reading "SASS (LDL/STL/.LOCAL)"), or when one of its words is a
// metric that r.Inputs names, a word holding "_" such as stall_barrier, or
// matches one ending in "*" such as launch__occupancy_limit_*. A counter
// that names one of r's inputs in other words is not caught.
func (l Label) Circular(r Rule) bool {
	if strings.TrimSpace(l.Confirm) == "" {
		return true
	}
	confirm, inputs := inputTerms(l.Confirm), inputTerms(r.Inputs)
	if strings.Contains(" "+strings.Join(inputs, " ")+" ", " "+strings.Join(confirm, " ")+" ") {
		return true
	}
	for _, in := range inputs {
		if !strings.Contains(in, "_") {
			continue
		}
		for _, c := range confirm {
			if c == in || strings.HasSuffix(in, "*") && strings.HasPrefix(c, strings.TrimSuffix(in, "*")) {
				return true
			}
		}
	}
	return false
}

var inputTerm = regexp.MustCompile(`[a-z0-9_.*]+`)

// inputTerms returns the lower-case words of s, keeping the "_", "." and
// "*" of metric names and dropping a word's trailing dots.
func inputTerms(s string) []string {
	var terms []string
	for _, t := range inputTerm.FindAllString(strings.ToLower(s), -1) {
		if t = strings.TrimRight(t, "."); t != "" {
			terms = append(terms, t)
		}
	}
	return terms
}

// Positive reports whether the label says rule should fire.
func (l Label) Positive(rule string) bool {
	if l.Setting == 0 {
		return false
	}
	for _, r := range l.Expect {
		if r == rule {
			return true
		}
	}
	return false
}

// decodeStrict decodes one JSON value from data into v, refusing unknown
// fields and trailing data.
func decodeStrict(data []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return err
	}
	if _, err := d.Token(); err != io.EOF {
		return fmt.Errorf("trailing data")
	}
	return nil
}

var hexDigest = regexp.MustCompile(`^[0-9a-f]{64}$`)

// ReadManifest reads and checks a manifest.
func ReadManifest(path string) (*Manifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read manifest: %w", err)
	}
	var m Manifest
	if err := decodeStrict(data, &m); err != nil {
		return nil, fmt.Errorf("decode manifest %s: %w", path, err)
	}
	if m.Schema != ManifestSchema {
		return nil, fmt.Errorf("manifest %s: schema %q, want %q", path, m.Schema, ManifestSchema)
	}
	seen := make(map[string]bool)
	for _, c := range m.Cases {
		if c.ID == "" || seen[c.ID] {
			return nil, fmt.Errorf("manifest %s: empty or duplicate case id %q", path, c.ID)
		}
		seen[c.ID] = true
		if !hexDigest.MatchString(c.ReportSHA256) || (c.Capture != "" && !hexDigest.MatchString(c.CaptureSHA256)) {
			return nil, fmt.Errorf("manifest %s: case %s: malformed sha256", path, c.ID)
		}
	}
	return &m, nil
}

// ReadLabels reads and checks a labels file.
func ReadLabels(path string) (*Labels, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read labels: %w", err)
	}
	var l Labels
	if err := decodeStrict(data, &l); err != nil {
		return nil, fmt.Errorf("decode labels %s: %w", path, err)
	}
	if l.Schema != LabelsSchema {
		return nil, fmt.Errorf("labels %s: schema %q, want %q", path, l.Schema, LabelsSchema)
	}
	seen := make(map[string]bool)
	for _, c := range l.Cases {
		if c.Case == "" || seen[c.Case] {
			return nil, fmt.Errorf("labels %s: empty or duplicate case %q", path, c.Case)
		}
		if c.Cause == "" || c.Knob == "" {
			return nil, fmt.Errorf("labels %s: case %s: cause and knob are required", path, c.Case)
		}
		seen[c.Case] = true
	}
	return &l, nil
}

// LoadReports reads every case's report and checks the report and capture
// digests against the manifest. dir is the manifest's directory.
func LoadReports(m *Manifest, dir string) (map[string]*advise.Report, error) {
	reports := make(map[string]*advise.Report)
	for _, c := range m.Cases {
		data, err := readDigest(filepath.Join(dir, c.Report), c.ReportSHA256)
		if err != nil {
			return nil, fmt.Errorf("case %s: report: %w", c.ID, err)
		}
		if c.Capture != "" {
			if _, err := readDigest(filepath.Join(dir, c.Capture), c.CaptureSHA256); err != nil {
				return nil, fmt.Errorf("case %s: capture: %w", c.ID, err)
			}
		}
		var r advise.Report
		if err := json.Unmarshal(data, &r); err != nil {
			return nil, fmt.Errorf("case %s: decode report: %w", c.ID, err)
		}
		reports[c.ID] = &r
	}
	return reports, nil
}

func readDigest(path, want string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != want {
		return nil, fmt.Errorf("%s: sha256 %s, manifest says %s", path, got, want)
	}
	return data, nil
}

// Tokens returns the strings that would reveal names: each name in lower
// case, in its hyphen, underscore and space spellings, dropping spellings
// shorter than four bytes, which match by chance.
func Tokens(names ...string) []string {
	seen := make(map[string]bool)
	var toks []string
	for _, s := range names {
		s = strings.ToLower(s)
		for _, t := range []string{s, strings.ReplaceAll(s, "-", "_"), strings.ReplaceAll(s, "-", " ")} {
			if len(t) >= 4 && !seen[t] {
				seen[t] = true
				toks = append(toks, t)
			}
		}
	}
	return toks
}

// labelTokens returns the strings that would reveal a label: the Tokens of
// each cause and knob name.
func labelTokens(l *Labels) []string {
	var names []string
	for _, c := range l.Cases {
		names = append(names, c.Cause, c.Knob)
	}
	return Tokens(names...)
}

// A Leak is a label token found inside an analyzed artifact.
type Leak struct {
	File  string
	Token string
}

// CheckBlind reports every label token that occurs, ignoring case, in the
// named capture files. A corpus is blind only when it returns no leaks: a
// planted kernel named after its cause, or a knob recorded as a profile
// label, would let advise or an analyst read the answer. Reports are not
// checked; their prose is advise output, and rule ids are not label tokens.
func CheckBlind(l *Labels, artifacts map[string][]byte) []Leak {
	return CheckTokens(labelTokens(l), artifacts)
}

// CheckTokens reports every token that occurs, ignoring case, in the named
// artifacts after any gzip layers are removed. Tokens should be lower case,
// as Tokens returns them. An artifact that cannot be inflated is reported
// as a leak, since it could not be searched.
func CheckTokens(tokens []string, artifacts map[string][]byte) []Leak {
	var leaks []Leak
	for _, name := range sortedKeys(artifacts) {
		data, err := inflate(artifacts[name])
		if err != nil {
			leaks = append(leaks, Leak{name, "unreadable: " + err.Error()})
			continue
		}
		low := bytes.ToLower(data)
		for _, t := range tokens {
			if bytes.Contains(low, []byte(t)) {
				leaks = append(leaks, Leak{name, t})
			}
		}
	}
	return leaks
}

// inflate returns data with any gzip layers removed. A pprof profile and a
// capture journal are gzip streams, whose compressed bytes would hide every
// token from a plain search.
func inflate(data []byte) ([]byte, error) {
	for len(data) > 2 && data[0] == 0x1f && data[1] == 0x8b {
		z, err := gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("gunzip: %w", err)
		}
		out, err := io.ReadAll(z)
		if err != nil {
			return nil, fmt.Errorf("gunzip: %w", err)
		}
		data = out
	}
	return data, nil
}
