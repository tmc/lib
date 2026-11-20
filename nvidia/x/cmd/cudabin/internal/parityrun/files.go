package parityrun

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Files supplies program bytes by digest: the bundle's blobs for
// "source": "bundle", the verifier's environment for "source":
// "environment".
type Files interface {
	Open(digest string) ([]byte, error)
}

// ErrNoFile is returned (wrapped) when no source holds a digest.
var ErrNoFile = errors.New("no file with digest")

// BlobDir is a bundle blob directory, holding blobs/sha256/<hex>.
type BlobDir string

// Open returns the blob named by digest.
func (d BlobDir) Open(digest string) ([]byte, error) {
	hex, ok := strings.CutPrefix(digest, "sha256:")
	if !ok || len(hex) != 64 || strings.Trim(hex, "0123456789abcdef") != "" {
		return nil, fmt.Errorf("malformed digest %q", digest)
	}
	data, err := os.ReadFile(filepath.Join(string(d), "sha256", hex))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("%w %s in blob dir %s", ErrNoFile, digest, d)
	}
	return data, err
}

// An Index holds the regular files under some directories, by digest.
type Index map[string]string

// IndexDirs hashes every regular file directly inside each directory.
// It does not descend into subdirectories.
func IndexDirs(dirs ...string) (Index, error) {
	ix := make(Index)
	for _, dir := range dirs {
		ents, err := os.ReadDir(dir)
		if err != nil {
			return nil, fmt.Errorf("index %s: %w", dir, err)
		}
		for _, e := range ents {
			if !e.Type().IsRegular() {
				continue
			}
			p := filepath.Join(dir, e.Name())
			data, err := os.ReadFile(p)
			if err != nil {
				return nil, fmt.Errorf("index %s: %w", dir, err)
			}
			d := Digest(data)
			if _, ok := ix[d]; !ok {
				ix[d] = p
			}
		}
	}
	return ix, nil
}

// Open returns the indexed file with the given digest.
func (ix Index) Open(digest string) ([]byte, error) {
	p, ok := ix[digest]
	if !ok {
		return nil, fmt.Errorf("%w %s in the environment", ErrNoFile, digest)
	}
	return os.ReadFile(p)
}

// MultiFiles tries each source in order.
type MultiFiles []Files

// Open returns the first source's bytes for digest.
func (m MultiFiles) Open(digest string) ([]byte, error) {
	var errs []error
	for _, f := range m {
		data, err := f.Open(digest)
		if err == nil {
			return data, nil
		}
		if !errors.Is(err, ErrNoFile) {
			return nil, err
		}
		errs = append(errs, err)
	}
	if len(errs) == 0 {
		return nil, fmt.Errorf("%w %s", ErrNoFile, digest)
	}
	return nil, errors.Join(errs...)
}
