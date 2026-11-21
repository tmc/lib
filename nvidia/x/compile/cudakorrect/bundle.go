package cudakorrect

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

// BundleSchema identifies the manifest schema embedded in correctness txtar bundles.
const BundleSchema = "cudakorrect-txtar/v1"

// BundleFile is one deterministic file entry ready for txtar serialization.
type BundleFile struct {
	Name string `json:"name"`
	Data []byte `json:"data"`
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
	var buf bytes.Buffer
	if header != "" {
		buf.WriteString(header)
		if !strings.HasSuffix(header, "\n") {
			buf.WriteByte('\n')
		}
	}
	for _, f := range files {
		buf.WriteString("-- ")
		buf.WriteString(f.Name)
		buf.WriteString(" --\n")
		buf.Write(f.Data)
		if len(f.Data) > 0 && f.Data[len(f.Data)-1] != '\n' {
			buf.WriteByte('\n')
		}
	}
	return buf.Bytes()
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
	entries := make([]ManifestFile, len(files))
	for i, f := range files {
		entries[i] = ManifestFile{
			Name:   f.Name,
			Bytes:  len(f.Data),
			SHA256: SHA256Hex(f.Data),
		}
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
	if oldText == newText {
		return ""
	}
	a := splitLines(oldText)
	b := splitLines(newText)

	type diffOp struct {
		kind byte // ' ', '-', '+'
		line string
	}

	var ops []diffOp
	// Bound DP memory for very large files while staying exact for typical kernels.
	if len(a)*len(b) > 4_000_000 {
		for _, l := range a {
			ops = append(ops, diffOp{'-', l})
		}
		for _, l := range b {
			ops = append(ops, diffOp{'+', l})
		}
	} else {
		n, m := len(a), len(b)
		dp := make([][]int, n+1)
		for i := range dp {
			dp[i] = make([]int, m+1)
		}
		for i := n - 1; i >= 0; i-- {
			for j := m - 1; j >= 0; j-- {
				if a[i] == b[j] {
					dp[i][j] = dp[i+1][j+1] + 1
				} else if dp[i+1][j] >= dp[i][j+1] {
					dp[i][j] = dp[i+1][j]
				} else {
					dp[i][j] = dp[i][j+1]
				}
			}
		}
		i, j := 0, 0
		for i < n && j < m {
			switch {
			case a[i] == b[j]:
				ops = append(ops, diffOp{' ', a[i]})
				i++
				j++
			case dp[i+1][j] >= dp[i][j+1]:
				ops = append(ops, diffOp{'-', a[i]})
				i++
			default:
				ops = append(ops, diffOp{'+', b[j]})
				j++
			}
		}
		for ; i < n; i++ {
			ops = append(ops, diffOp{'-', a[i]})
		}
		for ; j < m; j++ {
			ops = append(ops, diffOp{'+', b[j]})
		}
	}

	const contextLines = 3
	type hunk struct {
		start, end int // indices into ops
	}
	var hunks []hunk
	for idx, op := range ops {
		if op.kind == ' ' {
			continue
		}
		s := max(0, idx-contextLines)
		e := min(len(ops), idx+contextLines+1)
		if len(hunks) > 0 && s <= hunks[len(hunks)-1].end {
			hunks[len(hunks)-1].end = e
		} else {
			hunks = append(hunks, hunk{start: s, end: e})
		}
	}
	if len(hunks) == 0 {
		return ""
	}

	var out strings.Builder
	fmt.Fprintf(&out, "--- %s\n+++ %s\n", oldName, newName)

	// Precompute 1-based line numbers before each op.
	oldPos := make([]int, len(ops)+1)
	newPos := make([]int, len(ops)+1)
	oLine, nLine := 1, 1
	for idx, op := range ops {
		oldPos[idx] = oLine
		newPos[idx] = nLine
		switch op.kind {
		case ' ':
			oLine++
			nLine++
		case '-':
			oLine++
		case '+':
			nLine++
		}
	}
	oldPos[len(ops)] = oLine
	newPos[len(ops)] = nLine

	for _, h := range hunks {
		var oldCount, newCount int
		for idx := h.start; idx < h.end; idx++ {
			switch ops[idx].kind {
			case ' ':
				oldCount++
				newCount++
			case '-':
				oldCount++
			case '+':
				newCount++
			}
		}
		oldStart := oldPos[h.start]
		newStart := newPos[h.start]
		if oldCount == 0 {
			oldStart--
		}
		if newCount == 0 {
			newStart--
		}
		fmt.Fprintf(&out, "@@ -%d,%d +%d,%d @@\n", oldStart, oldCount, newStart, newCount)
		for idx := h.start; idx < h.end; idx++ {
			out.WriteByte(ops[idx].kind)
			out.WriteString(ops[idx].line)
			out.WriteByte('\n')
		}
	}
	return out.String()
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	s = strings.TrimSuffix(s, "\n")
	return strings.Split(s, "\n")
}

func sortBundleFiles(files []BundleFile) {
	slices.SortFunc(files, func(a, b BundleFile) int {
		return strings.Compare(a.Name, b.Name)
	})
}
