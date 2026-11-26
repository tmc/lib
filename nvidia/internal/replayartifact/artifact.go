// Package replayartifact retains native launch artifacts beside test receipts.
package replayartifact

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
)

// Ref identifies an artifact relative to its private case directory.
type Ref struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
}

// Write creates a private artifact, refusing to replace existing evidence.
func Write(dir, name string, data []byte) (Ref, error) {
	ref := Ref{File: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
	if !validName(name) || len(data) == 0 {
		return Ref{}, fmt.Errorf("invalid replay artifact %q", name)
	}
	path := filepath.Join(dir, name)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return Ref{}, err
	}
	_, err = f.Write(data)
	closeErr := f.Close()
	if err != nil {
		return Ref{}, err
	}
	if closeErr != nil {
		return Ref{}, closeErr
	}
	return ref, nil
}

// Read verifies and returns the retained bytes for an artifact.
func Read(dir string, ref Ref) ([]byte, error) {
	if !validName(ref.File) || len(ref.SHA256) != 64 {
		return nil, fmt.Errorf("invalid replay artifact reference %q", ref.File)
	}
	path := filepath.Join(dir, ref.File)
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 {
		return nil, fmt.Errorf("artifact %q is not a private regular file", ref.File)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) == 0 || fmt.Sprintf("%x", sha256.Sum256(data)) != ref.SHA256 {
		return nil, fmt.Errorf("artifact %q digest mismatch", ref.File)
	}
	return data, nil
}

func validName(name string) bool {
	return name != "" && name != "." && name != ".." && name == filepath.Base(name)
}
