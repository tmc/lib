package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

// These packages have an explicit v0.1.0 history deferral. This list does
// not waive typed API, frozen-name or source-provenance requirements.
var deferredHistory = map[string]bool{
	"cublas": true, "cublaslt": true, "cusolver": true,
	"cublasmp": true, "cudensitymat": true, "cudnn": true, "cudss": true,
	"cusolvermp": true, "custatevec": true, "cutensor": true, "cutensornet": true,
	"dcgm": true, "fabricmanager": true, "gdrcopy": true, "nccl": true,
	"ncclep": true, "ncclll": true, "ncclm2n": true, "nscq": true, "nvcomp": true,
	"nvdec": true, "nvenc": true, "nvjpeg2k": true, "nvshmem": true,
}

type coverageNote struct {
	Baseline string          `json:"baseline"`
	Note     string          `json:"note"`
	Inputs   []cudaapi.Input `json:"inputs"`
}

func loadCoverageNotes(root string) (map[string]coverageNote, error) {
	data, err := os.ReadFile(filepath.Join(root, "CUDA-API-coverage.json"))
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var notes map[string]coverageNote
	if err := json.Unmarshal(data, &notes); err != nil {
		return nil, err
	}
	manifest, err := os.ReadFile(filepath.Join(root, "upstream.json"))
	if err != nil {
		return nil, err
	}
	var source struct {
		Packages map[string]json.RawMessage `json:"packages"`
	}
	if err := json.Unmarshal(manifest, &source); err != nil {
		return nil, err
	}
	for name, note := range notes {
		if !deferredHistory[name] {
			return nil, fmt.Errorf("%s: history deferral is not approved", name)
		}
		if note.Baseline == "" || !strings.HasPrefix(note.Note, "Note: ") || len(note.Inputs) == 0 {
			return nil, fmt.Errorf("%s: deferred history needs a baseline, Note and source identity", name)
		}
		identities := make(map[string]string)
		var packageSource any
		if err := json.Unmarshal(source.Packages[name], &packageSource); err != nil {
			return nil, err
		}
		collectIdentities(packageSource, identities)
		for _, input := range note.Inputs {
			digest, err := hex.DecodeString(input.SHA256)
			if input.Path == "" || err != nil || len(digest) != 32 || identities[input.Path] != input.SHA256 {
				return nil, fmt.Errorf("%s: invalid baseline source identity", name)
			}
		}
	}
	return notes, nil
}

func checkCoverage(root string, files map[string]*cudaapi.File, notes map[string]coverageNote) error {
	for name, f := range files {
		if f.Metadata.Coverage == "complete" {
			continue
		}
		if name == "cupti" || name == "sanitizer" || name == "nvjitlink" {
			if err := checkFloorHistory(root, name, f); err != nil {
				return err
			}
			continue
		}
		if !deferredHistory[name] {
			return fmt.Errorf("%s: coverage %s: %s", name, f.Metadata.Coverage, f.Metadata.Reason)
		}
		if _, ok := notes[name]; !ok {
			return fmt.Errorf("%s: deferred history Note missing", name)
		}
		for _, file := range []string{"frozennames.txt", "provenance.json"} {
			data, err := os.ReadFile(filepath.Join(root, name, file))
			if err != nil || len(strings.TrimSpace(string(data))) == 0 {
				return fmt.Errorf("%s: deferred history requires %s", name, file)
			}
		}
	}
	for name := range notes {
		if _, ok := files[name]; !ok {
			return fmt.Errorf("%s: coverage Note has no typed API inventory", name)
		}
	}
	return nil
}

func renderCoverageNotes(notes map[string]coverageNote) []byte {
	if len(notes) == 0 {
		return nil
	}
	var b strings.Builder
	b.WriteString("\n## History coverage Notes\n\nThese source baselines identify the headers used by the recipes. They are not runtime admission floors, API introduction dates or device qualification. Historical chronology is deferred for the packages below.\n\n")
	var names []string
	for name := range notes {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		note := notes[name]
		fmt.Fprintf(&b, "### %s\n\nSource baseline: %s.\n\n%s\n\n", name, note.Baseline, note.Note)
		for _, input := range note.Inputs {
			fmt.Fprintf(&b, "- `%s`: SHA256 `%s`.\n", input.Path, input.SHA256)
		}
		b.WriteString("\n")
	}
	return []byte(b.String())
}

// Only identities recorded in the package recipe can establish its baseline.
func collectIdentities(value any, identities map[string]string) {
	switch value := value.(type) {
	case map[string]any:
		path, _ := value["path"].(string)
		digest, _ := value["sha256"].(string)
		if path != "" && digest != "" {
			identities[path] = digest
		}
		for _, item := range value {
			collectIdentities(item, identities)
		}
	case []any:
		for _, item := range value {
			collectIdentities(item, identities)
		}
	}
}

// Deferred inventories come from export-api's compiled Go exporter without a
// source join. Keep their declarations, but attach no NVIDIA release facts.
func readDeferredAPI(name string, data []byte) (*cudaapi.File, error) {
	f := &cudaapi.File{Metadata: cudaapi.Metadata{Package: name, Product: name, Coverage: "unavailable", Reason: "approved v0.1.0 historical chronology deferral"}}
	seen := make(map[string]bool)
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "pkg "+name+", ") || strings.Contains(line, " #") || seen[line] {
			return nil, fmt.Errorf("%s: invalid raw typed API declaration %q", name, line)
		}
		seen[line] = true
		f.Records = append(f.Records, cudaapi.Record{Declaration: line})
	}
	if len(f.Records) == 0 {
		return nil, fmt.Errorf("%s: empty typed API inventory", name)
	}
	return f, nil
}

// These three packages retain measured floor/history binding plans while their
// full release chronology remains unqualified. A raw Go inventory is not enough.
func checkFloorHistory(root, name string, f *cudaapi.File) error {
	if f.Metadata.Coverage != "incomplete" || f.Metadata.Scheme != "cuda" || f.Metadata.Floor != "12.2" || f.Metadata.Reason == "" || len(f.Releases) < 2 {
		return fmt.Errorf("%s: qualified floor/history metadata required", name)
	}
	data, err := os.ReadFile(filepath.Join(root, name, "provenance.json"))
	if err != nil {
		return err
	}
	var provenance struct {
		Argv   []string        `json:"argv"`
		Inputs []cudaapi.Input `json:"inputs"`
	}
	if err := json.Unmarshal(data, &provenance); err != nil {
		return err
	}
	hasFloor, hasHistory := false, false
	for _, arg := range provenance.Argv {
		hasFloor = hasFloor || arg == "-floor-header" || strings.HasPrefix(arg, "12.2=")
		hasHistory = hasHistory || arg == "-history-header" || strings.HasPrefix(arg, "12.3=")
	}
	if !hasFloor || !hasHistory {
		return fmt.Errorf("%s: floor/history recipe proof missing", name)
	}
	matched := false
	for _, release := range f.Releases {
		if release.Release != f.Metadata.Floor {
			continue
		}
		archive, err := hex.DecodeString(release.ArchiveSHA256)
		if err != nil || len(archive) != 32 || release.ComponentVersion == "" || release.Profile == "" || len(release.Inputs) == 0 {
			return fmt.Errorf("%s: floor source identity missing", name)
		}
		for _, input := range release.Inputs {
			if !strings.Contains(input.Path, "cuda-12.2/") {
				continue
			}
			for _, actual := range provenance.Inputs {
				if actual.Path == input.Path && actual.SHA256 == input.SHA256 {
					matched = true
				}
			}
		}
	}
	if !matched {
		return fmt.Errorf("%s: floor header hash not linked to binding provenance", name)
	}
	for _, record := range f.Records {
		if since := record.Fields["since"]; since != "" && since != "unknown" {
			return fmt.Errorf("%s: unqualified chronology has an introduction date", name)
		}
	}
	frozen, err := os.ReadFile(filepath.Join(root, name, "frozennames.txt"))
	if err != nil || len(strings.TrimSpace(string(frozen))) == 0 {
		return fmt.Errorf("%s: frozen names missing", name)
	}
	return nil
}
