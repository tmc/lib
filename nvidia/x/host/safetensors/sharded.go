package safetensors

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
)

// IndexFile is the name of the weight map that Hugging Face writes beside the
// shards of a checkpoint split across several files.
const IndexFile = "model.safetensors.index.json"

// A Sharded is a checkpoint held in one or more safetensors files in a
// directory.
type Sharded struct {
	// Shard maps each tensor name to the name of the file in the
	// directory that holds it.
	Shard map[string]string

	files map[string]*File
}

// OpenSharded opens the checkpoint in dir. It reads the weight map in
// dir/model.safetensors.index.json and opens each file it names, which must
// be a file directly in dir, with [Open]. Every tensor in the weight map must
// be in the file the map names. If dir has no index, OpenSharded opens
// dir/model.safetensors as a checkpoint of one file.
func OpenSharded(dir string) (*Sharded, error) {
	index, err := os.ReadFile(filepath.Join(dir, IndexFile))
	if errors.Is(err, fs.ErrNotExist) {
		return openSingle(dir)
	}
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	return OpenShardedIndex(dir, index)
}

// OpenShardedIndex opens a sharded checkpoint using the supplied index
// bytes. Use it when the caller has already read and verified the index.
func OpenShardedIndex(dir string, index []byte) (*Sharded, error) {
	return openShardedIndex(dir, index, nil)
}

// OpenVerifiedShardedIndex opens a checkpoint from supplied index bytes and
// expected SHA-256 digests for every indexed shard. It hashes the entire
// file and validates its header using the same descriptor. Symlinks are
// allowed when the opened target matches its digest. Keep shard files
// immutable during verification and any subsequent tensor reads.
func OpenVerifiedShardedIndex(dir string, index []byte, digests map[string][sha256.Size]byte) (*Sharded, error) {
	if len(digests) == 0 {
		return nil, fmt.Errorf("safetensors: no expected shard digests")
	}
	return openShardedIndex(dir, index, digests)
}

func openShardedIndex(dir string, index []byte, digests map[string][sha256.Size]byte) (*Sharded, error) {
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(index, &idx); err != nil {
		return nil, fmt.Errorf("safetensors: decode %s: %w", IndexFile, err)
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("safetensors: %s has an empty weight map", IndexFile)
	}
	names := slices.Sorted(maps.Keys(idx.WeightMap))
	shards := make(map[string]bool)
	for _, name := range names {
		shard := idx.WeightMap[name]
		if name == "" || shard == "" || filepath.Base(shard) != shard || !filepath.IsLocal(shard) {
			return nil, fmt.Errorf("safetensors: %s maps %q to %q, not a file in %s", IndexFile, name, shard, dir)
		}
		shards[shard] = true
	}
	if digests != nil {
		for _, shard := range slices.Sorted(maps.Keys(shards)) {
			if _, ok := digests[shard]; !ok {
				return nil, fmt.Errorf("safetensors: missing digest for shard %q", shard)
			}
		}
		for _, shard := range slices.Sorted(maps.Keys(digests)) {
			if !shards[shard] {
				return nil, fmt.Errorf("safetensors: digest for unindexed shard %q", shard)
			}
		}
	}
	s := &Sharded{Shard: idx.WeightMap, files: make(map[string]*File)}
	for _, shard := range slices.Sorted(maps.Keys(shards)) {
		path := filepath.Join(dir, shard)
		var f *File
		var err error
		if digests == nil {
			f, err = Open(path)
		} else {
			f, err = openVerifiedShard(path, digests[shard])
		}
		if err != nil {
			s.Close()
			return nil, err
		}
		s.files[shard] = f
	}
	for _, name := range names {
		shard := idx.WeightMap[name]
		if _, ok := s.files[shard].Info(name); !ok {
			s.Close()
			return nil, fmt.Errorf("safetensors: tensor %q is not in shard %s", name, shard)
		}
	}
	return s, nil
}

func openVerifiedShard(path string, want [sha256.Size]byte) (*File, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("safetensors: shard %s is not a regular file", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	opened, err := readVerifiedShard(f, want)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("safetensors: shard %s: %w", path, err)
	}
	opened.c = f
	return opened, nil
}

func readVerifiedShard(f *os.File, want [sha256.Size]byte) (*File, error) {
	before, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, fmt.Errorf("expected a regular file")
	}
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return nil, err
	}
	got := [sha256.Size]byte(h.Sum(nil))
	if got != want {
		return nil, fmt.Errorf("SHA-256 mismatch: got %x, want %x", got, want)
	}
	p, err := NewFile(f, n)
	if err != nil {
		return nil, err
	}
	after, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if n != before.Size() || n != after.Size() || !before.ModTime().Equal(after.ModTime()) {
		return nil, fmt.Errorf("file changed during verification")
	}
	return p, nil
}

func openSingle(dir string) (*Sharded, error) {
	const single = "model.safetensors"
	f, err := Open(filepath.Join(dir, single))
	if err != nil {
		return nil, err
	}
	s := &Sharded{Shard: make(map[string]string, len(f.Tensors)), files: map[string]*File{single: f}}
	for _, t := range f.Tensors {
		s.Shard[t.Name] = single
	}
	return s, nil
}

// Info describes the named tensor. Its Offset is relative to the data section
// of the file that holds it.
func (s *Sharded) Info(name string) (TensorInfo, bool) {
	f := s.files[s.Shard[name]]
	if f == nil {
		return TensorInfo{}, false
	}
	return f.Info(name)
}

// Tensor reads the named tensor from the file that holds it.
func (s *Sharded) Tensor(name string) (Tensor, error) {
	f := s.files[s.Shard[name]]
	if f == nil {
		return Tensor{}, fmt.Errorf("safetensors: no tensor %q", name)
	}
	return f.Tensor(name)
}

// TensorReader returns a reader of the named tensor's bytes in the file
// that holds it, as [File.TensorReader] does.
func (s *Sharded) TensorReader(name string) (*io.SectionReader, error) {
	f := s.files[s.Shard[name]]
	if f == nil {
		return nil, fmt.Errorf("safetensors: no tensor %q", name)
	}
	return f.TensorReader(name)
}

// Close closes every file in the checkpoint.
func (s *Sharded) Close() error {
	var errs []error
	for _, f := range s.files {
		errs = append(errs, f.Close())
	}
	s.files = nil
	return errors.Join(errs...)
}
