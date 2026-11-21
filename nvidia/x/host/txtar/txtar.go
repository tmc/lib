package txtar

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// ManifestSchema is the schema identifier emitted by [Archive.BuildManifest].
const ManifestSchema = "txtar-manifest/v1"

// An Archive is a collection of named files with an optional header comment.
type Archive struct {
	Comment []byte
	Files   []File
}

// A File is a single named file in an [Archive].
type File struct {
	Name string
	Data []byte
}

// Manifest is the structured JSON summary emitted by [Archive.BuildManifest].
type Manifest struct {
	Schema        string         `json:"schema"`
	ArchiveSHA256 string         `json:"archive_sha256"`
	Files         []ManifestFile `json:"files"`
}

// ManifestFile records the byte length and SHA-256 hex digest of one file.
type ManifestFile struct {
	Path   string `json:"path"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

var (
	newlineMarker = []byte("\n-- ")
	marker        = []byte("-- ")
	markerEnd     = []byte(" --")
)

// Parse decodes a txtar-formatted byte slice into an [*Archive].
// The returned archive does not alias data.
func Parse(data []byte) *Archive {
	a := new(Archive)
	var name string
	var chunk []byte
	chunk, name, data = findFileMarker(data)
	a.Comment = cloneBytes(chunk)
	for name != "" {
		f := File{Name: name}
		chunk, name, data = findFileMarker(data)
		f.Data = cloneBytes(chunk)
		a.Files = append(a.Files, f)
	}
	return a
}

// Format encodes an [*Archive] into the canonical txtar wire format.
// A nil archive formats to nil.
func Format(a *Archive) []byte {
	if a == nil {
		return nil
	}
	var buf bytes.Buffer
	buf.Write(fixNL(a.Comment))
	for _, f := range a.Files {
		fmt.Fprintf(&buf, "-- %s --\n", f.Name)
		buf.Write(fixNL(f.Data))
	}
	if buf.Len() == 0 {
		return nil
	}
	return buf.Bytes()
}

// Sort orders a.Files lexicographically by Name in place, preserving the
// relative order of any duplicate names. It is a no-op on a nil receiver.
func (a *Archive) Sort() {
	if a == nil {
		return
	}
	slices.SortStableFunc(a.Files, func(x, y File) int {
		return cmp.Compare(x.Name, y.Name)
	})
}

// Clone returns a deep copy of a, or nil if a is nil.
func (a *Archive) Clone() *Archive {
	if a == nil {
		return nil
	}
	out := &Archive{
		Comment: cloneBytes(a.Comment),
	}
	if len(a.Files) > 0 {
		out.Files = make([]File, len(a.Files))
		for i, f := range a.Files {
			out.Files[i] = File{
				Name: f.Name,
				Data: cloneBytes(f.Data),
			}
		}
	}
	return out
}

// Digest returns the lowercase SHA-256 hex digest of [Format](a).
func (a *Archive) Digest() string {
	return sha256Hex(Format(a))
}

// Manifest constructs a deterministic [Manifest] summarizing a.
// Files are ordered lexicographically by path regardless of the order in a.Files.
func (a *Archive) Manifest() Manifest {
	m := Manifest{
		Schema:        ManifestSchema,
		ArchiveSHA256: a.Digest(),
		Files:         []ManifestFile{},
	}
	if a == nil || len(a.Files) == 0 {
		return m
	}
	files := make([]File, len(a.Files))
	copy(files, a.Files)
	slices.SortStableFunc(files, func(x, y File) int {
		return cmp.Compare(x.Name, y.Name)
	})
	m.Files = make([]ManifestFile, len(files))
	for i, f := range files {
		m.Files[i] = ManifestFile{
			Path:   f.Name,
			Bytes:  len(f.Data),
			SHA256: sha256Hex(f.Data),
		}
	}
	return m
}

// BuildManifest encodes [Archive.Manifest] as indented UTF-8 JSON with a
// trailing newline.
func (a *Archive) BuildManifest() ([]byte, error) {
	m := a.Manifest()
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal txtar manifest: %w", err)
	}
	return append(b, '\n'), nil
}

// findFileMarker locates the next "-- name --\n" marker in data.
// It returns the bytes before the marker, the trimmed file name (or "" if none),
// and the bytes after the marker line.
func findFileMarker(data []byte) (before []byte, name string, after []byte) {
	var i int
	for {
		if name, after = isMarker(data[i:]); name != "" {
			return data[:i], name, after
		}
		j := bytes.Index(data[i:], newlineMarker)
		if j < 0 {
			return fixNL(data), "", nil
		}
		i += j + 1 // advance past '\n' to "-- "
	}
}

// isMarker reports whether data starts with a valid "-- name --" header line.
func isMarker(data []byte) (name string, after []byte) {
	if !bytes.HasPrefix(data, marker) {
		return "", nil
	}
	if i := bytes.IndexByte(data, '\n'); i >= 0 {
		data, after = data[:i], data[i+1:]
	}
	if bytes.HasSuffix(data, []byte("\r")) {
		data = data[:len(data)-1]
	}
	if !bytes.HasSuffix(data, markerEnd) || len(data) < len(marker)+len(markerEnd) {
		return "", nil
	}
	name = strings.TrimSpace(string(data[len(marker) : len(data)-len(markerEnd)]))
	if name == "" {
		return "", nil
	}
	return name, after
}

// fixNL returns data with a trailing newline appended if data is non-empty and
// does not already end in '\n'. It never mutates data's backing array.
func fixNL(data []byte) []byte {
	if len(data) == 0 || data[len(data)-1] == '\n' {
		return data
	}
	out := make([]byte, len(data)+1)
	copy(out, data)
	out[len(data)] = '\n'
	return out
}

func cloneBytes(b []byte) []byte {
	if len(b) == 0 {
		return nil
	}
	out := make([]byte, len(b))
	copy(out, b)
	return out
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
