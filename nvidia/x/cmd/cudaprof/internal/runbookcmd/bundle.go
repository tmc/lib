package runbookcmd

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

// A Plan is the input to pack.
type Plan struct {
	Name         string            `json:"name"`
	Readme       string            `json:"readme"`
	Binaries     []string          `json:"binaries"` // Go package paths, built per platform
	Files        map[string]string `json:"files"`    // bundle path -> source path, relative to the plan
	MinFreeBytes int64             `json:"min_free_bytes"`
	GPUCheck     *Step             `json:"gpu_check"` // run after each GPU step
	Weights      string            `json:"weights"`   // weights manifest, relative to the plan
	Steps        []Step            `json:"steps"`
}

// A Step is one command the supervisor runs.
type Step struct {
	Name      string   `json:"name"`
	Command   string   `json:"command"`
	Args      []string `json:"args,omitempty"`
	Timeout   string   `json:"timeout"`
	Outputs   []Output `json:"outputs"`
	Pass      string   `json:"pass"`
	GPUs      int      `json:"gpus"`
	Preflight bool     `json:"preflight,omitempty"`
}

// An Output is a file a step must write.
type Output struct {
	Path   string `json:"path"`
	Schema string `json:"schema"`
}

var (
	stepName = regexp.MustCompile(`^[0-9]{2}-[a-z0-9][a-z0-9-]*$`)
	schemas  = []string{"text", "json", "jsonl", "otlp-jsonl"}
)

// check reports what makes s unusable. A gpu check needs no outputs.
func (s *Step) check(gpuCheck bool) error {
	if !gpuCheck && !stepName.MatchString(s.Name) {
		return fmt.Errorf("step %q: name must be NN-word", s.Name)
	}
	if s.Command == "" {
		return fmt.Errorf("step %s: no command", s.Name)
	}
	d, err := time.ParseDuration(s.Timeout)
	if err != nil || d <= 0 {
		return fmt.Errorf("step %s: no positive time limit", s.Name)
	}
	if gpuCheck {
		return nil
	}
	if len(s.Outputs) == 0 {
		return fmt.Errorf("step %s: no expected outputs", s.Name)
	}
	for _, o := range s.Outputs {
		if !slices.Contains(schemas, o.Schema) {
			return fmt.Errorf("step %s: output %s: unknown schema %q", s.Name, o.Path, o.Schema)
		}
		p := path.Clean(path.Join("steps", s.Name, o.Path))
		if o.Path == "" || path.IsAbs(o.Path) || p == ".." || strings.HasPrefix(p, "../") {
			return fmt.Errorf("step %s: output %q outside the results", s.Name, o.Path)
		}
	}
	if s.Pass != "exit0" {
		return fmt.Errorf("step %s: pass rule must be exit0", s.Name)
	}
	if s.GPUs < 0 {
		return fmt.Errorf("step %s: negative gpus", s.Name)
	}
	return nil
}

func (s *Step) timeout() time.Duration {
	d, _ := time.ParseDuration(s.Timeout)
	return d
}

func checkSteps(steps []Step) error {
	if len(steps) == 0 {
		return fmt.Errorf("no steps")
	}
	for i := range steps {
		if err := steps[i].check(false); err != nil {
			return err
		}
		if i > 0 && steps[i-1].Name >= steps[i].Name {
			return fmt.Errorf("step %s: names must increase", steps[i].Name)
		}
	}
	return nil
}

// BundleInfo is bundle.json at the bundle root.
type BundleInfo struct {
	Name      string   `json:"name"`
	Commit    string   `json:"commit"`
	Dirty     bool     `json:"dirty"`
	Created   string   `json:"created"`
	Platforms []string `json:"platforms"`
	Binaries  []Binary `json:"binaries"`
	Steps     []string `json:"steps"`
	GPUCheck  *Step    `json:"gpu_check,omitempty"`
	MinFree   int64    `json:"min_free_bytes"`
	Weights   bool     `json:"weights"`
}

// A Binary records what pack found in a built executable.
type Binary struct {
	Path   string   `json:"path"`
	Format string   `json:"format"` // elf, macho
	Arch   string   `json:"arch"`
	Interp string   `json:"interp,omitempty"`
	Needed []string `json:"needed,omitempty"`
}

// Results is bundle.json at the results root.
type Results struct {
	Commit         string   `json:"commit"`
	ManifestSHA256 string   `json:"manifest_sha256"`
	Label          string   `json:"label"`
	Started        string   `json:"started"`
	Finished       string   `json:"finished,omitempty"`
	Steps          []string `json:"steps"`
}

// Status is a step's status.json and its summary.json row.
type Status struct {
	Step           string  `json:"step"`
	Status         string  `json:"status"`
	Reason         string  `json:"reason,omitempty"`
	Commit         string  `json:"commit,omitempty"`
	ManifestSHA256 string  `json:"manifest_sha256,omitempty"`
	Started        string  `json:"started,omitempty"`
	Seconds        float64 `json:"seconds"`
	ExitCode       *int    `json:"exit_code,omitempty"`
}

const (
	pass    = "PASS"
	fail    = "FAIL"
	timeout = "TIMEOUT"
	skipped = "SKIPPED"
	notRun  = "NOT_RUN"
)

var statuses = []string{pass, fail, timeout, skipped, notRun}

func readJSON(file string, v any) error {
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	return nil
}

// writeJSON writes v to file through a rename, so a crash leaves the old
// file or the new one.
func writeJSON(file string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	tmp := file + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, file)
}

func loadSteps(bundle string) ([]Step, error) {
	files, err := filepath.Glob(filepath.Join(bundle, "steps", "*.json"))
	if err != nil {
		return nil, err
	}
	steps := make([]Step, len(files))
	for i, f := range files {
		if err := readJSON(f, &steps[i]); err != nil {
			return nil, err
		}
		if want := strings.TrimSuffix(filepath.Base(f), ".json"); steps[i].Name != want {
			return nil, fmt.Errorf("%s: step named %q", f, steps[i].Name)
		}
	}
	if err := checkSteps(steps); err != nil {
		return nil, err
	}
	return steps, nil
}

const manifestName = "MANIFEST.sha256"

func fileSHA256(name string) (string, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// listFiles returns the slash-separated paths of the regular files under
// dir, sorted, refusing anything else. Dir itself may be a symbolic link.
func listFiles(dir string) ([]string, error) {
	dir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return nil, err
	}
	var files []string
	err = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		if !d.Type().IsRegular() {
			return fmt.Errorf("%s: not a regular file", rel)
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	slices.Sort(files)
	return files, err
}

// writeManifest writes MANIFEST.sha256 for every other file in dir, in
// the format sha256sum -c reads.
func writeManifest(dir string) error {
	files, err := listFiles(dir)
	if err != nil {
		return err
	}
	var b bytes.Buffer
	for _, f := range files {
		if f == manifestName {
			continue
		}
		sum, err := fileSHA256(filepath.Join(dir, f))
		if err != nil {
			return err
		}
		fmt.Fprintf(&b, "%s  %s\n", sum, f)
	}
	return os.WriteFile(filepath.Join(dir, manifestName), b.Bytes(), 0o644)
}

// verifyManifest checks every file in dir against MANIFEST.sha256, and
// that no file is missing from it. It returns the manifest's own sha256.
func verifyManifest(dir string) (string, error) {
	data, err := os.ReadFile(filepath.Join(dir, manifestName))
	if err != nil {
		return "", fmt.Errorf("read manifest: %w", err)
	}
	want := make(map[string]string)
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		sum, name, ok := strings.Cut(sc.Text(), "  ")
		if !ok || len(sum) != 64 {
			return "", fmt.Errorf("manifest: malformed line %q", sc.Text())
		}
		want[name] = sum
	}
	files, err := listFiles(dir)
	if err != nil {
		return "", err
	}
	var bad []string
	for _, f := range files {
		if f == manifestName {
			continue
		}
		sum, ok := want[f]
		if !ok {
			bad = append(bad, f+": not in manifest")
			continue
		}
		delete(want, f)
		got, err := fileSHA256(filepath.Join(dir, f))
		if err != nil {
			return "", err
		}
		if got != sum {
			bad = append(bad, f+": checksum mismatch")
		}
	}
	for f := range want {
		bad = append(bad, f+": missing")
	}
	if len(bad) > 0 {
		slices.Sort(bad)
		return "", fmt.Errorf("manifest: %s", strings.Join(bad, "; "))
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}
