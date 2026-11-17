package runbookcmd

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// A WeightsManifest lists a checkpoint's files. It carries no directory.
type WeightsManifest struct {
	Files []WeightsFile `json:"files"`
}

// A WeightsFile is one checkpoint file, by slash-separated relative name.
type WeightsFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

func (w *WeightsManifest) check() error {
	if len(w.Files) == 0 {
		return fmt.Errorf("weights manifest: no files")
	}
	for _, f := range w.Files {
		if f.Name == "" || path.IsAbs(f.Name) || path.Clean(f.Name) != f.Name || strings.HasPrefix(f.Name, "../") {
			return fmt.Errorf("weights manifest: bad name %q", f.Name)
		}
		if len(f.SHA256) != 64 || f.Size < 0 {
			return fmt.Errorf("weights manifest: %s: bad size or sha256", f.Name)
		}
	}
	return nil
}

// makeWeights hashes every regular file under dir.
func makeWeights(dir string) (WeightsManifest, error) {
	files, err := listFiles(dir)
	if err != nil {
		return WeightsManifest{}, err
	}
	var w WeightsManifest
	for _, name := range files {
		file := filepath.Join(dir, filepath.FromSlash(name))
		fi, err := os.Stat(file)
		if err != nil {
			return WeightsManifest{}, err
		}
		sum, err := fileSHA256(file)
		if err != nil {
			return WeightsManifest{}, err
		}
		w.Files = append(w.Files, WeightsFile{Name: name, Size: fi.Size(), SHA256: sum})
	}
	return w, w.check()
}

// verifyWeights checks the files w lists under dir. Extra files are
// allowed: a checkpoint directory often holds more than a run reads. The
// errors name files by their manifest name, never by dir.
func verifyWeights(w *WeightsManifest, dir string) []string {
	var bad []string
	for _, want := range w.Files {
		file := filepath.Join(dir, filepath.FromSlash(want.Name))
		fi, err := os.Stat(file)
		if err != nil || !fi.Mode().IsRegular() {
			bad = append(bad, want.Name+": missing")
			continue
		}
		if fi.Size() != want.Size {
			bad = append(bad, fmt.Sprintf("%s: size %d, want %d", want.Name, fi.Size(), want.Size))
			continue
		}
		if sum, err := fileSHA256(file); err != nil {
			bad = append(bad, want.Name+": unreadable")
		} else if sum != want.SHA256 {
			bad = append(bad, want.Name+": sha256 mismatch")
		}
	}
	return bad
}
