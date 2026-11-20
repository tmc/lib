package parityrun

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

// Digest returns "sha256:" followed by the lowercase hex SHA-256 of data.
func Digest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// ApplyPort applies edits to src in order. Each edit names a 1-based line,
// which must equal the edit's Old text exactly (without its newline), and
// replaces it with New. Line endings are left as they are.
func ApplyPort(src []byte, edits []Edit) ([]byte, error) {
	lines := bytes.SplitAfter(src, []byte("\n"))
	for i, e := range edits {
		if e.Line < 1 || e.Line > len(lines) {
			return nil, fmt.Errorf("port edit %d: line %d out of range 1..%d", i, e.Line, len(lines))
		}
		l := lines[e.Line-1]
		body, eol := l, []byte(nil)
		if j := bytes.IndexByte(l, '\n'); j >= 0 {
			body, eol = l[:j], l[j:]
			if k := len(body) - 1; k >= 0 && body[k] == '\r' {
				body, eol = body[:k], l[k:]
			}
		}
		if string(body) != e.Old {
			return nil, fmt.Errorf("port edit %d: line %d is %q, want %q", i, e.Line, body, e.Old)
		}
		if bytes.ContainsAny([]byte(e.New), "\r\n") {
			return nil, fmt.Errorf("port edit %d: new text spans lines", i)
		}
		lines[e.Line-1] = append([]byte(e.New), eol...)
	}
	return bytes.Join(lines, nil), nil
}

// port fetches a subject's original, applies its edits, and checks the
// result against the subject's digest. With no Original it fetches the
// file that runs directly.
func port(files Files, s *Subject) ([]byte, error) {
	if s.Original == "" {
		if len(s.Edits) > 0 {
			return nil, fmt.Errorf("subject %s: port edits without an original", s.ID)
		}
		return fetch(files, s.SHA256)
	}
	orig, err := fetch(files, s.Original)
	if err != nil {
		return nil, fmt.Errorf("subject %s original: %w", s.ID, err)
	}
	ported, err := ApplyPort(orig, s.Edits)
	if err != nil {
		return nil, fmt.Errorf("subject %s: %w", s.ID, err)
	}
	if got := Digest(ported); got != s.SHA256 {
		return nil, fmt.Errorf("subject %s: ported file has digest %s, receipt records %s", s.ID, got, s.SHA256)
	}
	return ported, nil
}

// fetch returns the bytes with the given digest and checks them.
func fetch(files Files, digest string) ([]byte, error) {
	if files == nil {
		return nil, fmt.Errorf("no file source for %s", digest)
	}
	data, err := files.Open(digest)
	if err != nil {
		return nil, err
	}
	if got := Digest(data); got != digest {
		return nil, fmt.Errorf("file for %s has digest %s", digest, got)
	}
	return data, nil
}
