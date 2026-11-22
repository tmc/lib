package cudakorrect

import (
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/txtar"
)

// BundleSchema identifies the manifest schema embedded in correctness txtar bundles.
const BundleSchema = "cudakorrect-txtar/v1"

// BundleFile is one deterministic file entry ready for txtar serialization.
type BundleFile struct {
	Name string `json:"name"`
	Data []byte `json:"data"`
}

func archiveFiles(files []BundleFile) []txtar.File {
	out := make([]txtar.File, len(files))
	for i, f := range files {
		out[i] = txtar.File{Name: f.Name, Data: f.Data}
	}
	return out
}

// ManifestFile records one file's path, size, and SHA-256 digest inside manifest.json.
type ManifestFile struct {
	Name   string `json:"name"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// Manifest is the machine-readable manifest.json written into every correctness bundle.
type Manifest struct {
	Schema        string          `json:"schema"`
	RunID         string          `json:"run_id"`
	Kernel        string          `json:"kernel"`
	Iteration     int             `json:"iteration"`
	Pass          bool            `json:"pass"`
	Stage         Stage           `json:"stage"`
	Outcome       hotswap.Outcome `json:"outcome"`
	SourceSHA256  string          `json:"source_sha256,omitempty"`
	FixtureSHA256 string          `json:"fixture_sha256,omitempty"`
	Unmeasured    []string        `json:"unmeasured"`
	Files         []ManifestFile  `json:"files"`
}

// FormatTxtar formats header and files in standard txtar format
// (compatible with golang.org/x/tools/txtar and nvidia/x/host/txtar).
func FormatTxtar(header string, files []BundleFile) []byte {
	return txtar.Format(&txtar.Archive{Comment: []byte(header), Files: archiveFiles(files)})
}

func validateBundlePath(name string) error {
	if name == "" {
		return fmt.Errorf("cudakorrect: empty bundle file name")
	}
	if strings.HasPrefix(name, "/") || strings.Contains(name, "\\") {
		return fmt.Errorf("cudakorrect: invalid bundle file path %q", name)
	}
	cleaned := path.Clean(name)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") || cleaned != name {
		return fmt.Errorf("cudakorrect: non-canonical bundle file path %q", name)
	}
	return nil
}

func buildManifestFile(runID, kernel string, iter int, v Verdict, files []BundleFile) (BundleFile, error) {
	archive := &txtar.Archive{Files: archiveFiles(files)}
	index := archive.Manifest()
	entries := make([]ManifestFile, len(index.Files))
	for i, f := range index.Files {
		entries[i] = ManifestFile{Name: f.Path, Bytes: f.Bytes, SHA256: f.SHA256}
	}
	m := Manifest{
		Schema:        BundleSchema,
		RunID:         runID,
		Kernel:        kernel,
		Iteration:     iter,
		Pass:          v.Pass,
		Stage:         v.Stage,
		Outcome:       v.Outcome,
		SourceSHA256:  v.SourceSHA256,
		FixtureSHA256: v.FixtureSHA256,
		Unmeasured:    ensureUnmeasured(v.Unmeasured),
		Files:         entries,
	}
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return BundleFile{}, fmt.Errorf("cudakorrect: marshal manifest: %w", err)
	}
	b = append(b, '\n')
	return BundleFile{Name: "manifest.json", Data: b}, nil
}

// UnifiedDiff returns a standard unified diff between oldText and newText.
// When oldText and newText are equal, UnifiedDiff returns "".
func UnifiedDiff(oldName, newName, oldText, newText string) string {
	return txtar.UnifiedDiff(oldName, newName, []byte(oldText), []byte(newText))
}

func sortBundleFiles(files []BundleFile) {
	slices.SortFunc(files, func(a, b BundleFile) int {
		return strings.Compare(a.Name, b.Name)
	})
}
