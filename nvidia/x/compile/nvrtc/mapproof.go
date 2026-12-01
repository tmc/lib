package nvrtc

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
)

// A mapProof says how a path was tied to a file the process has mapped.
type mapProof int

const (
	// proofNone: the path cannot be tied to the mapping. Compilation may
	// proceed, but nothing keyed by the file may be cached or reused.
	proofNone mapProof = iota

	// proofInode: stat of the path reports the mapping's device and inode.
	proofInode

	// proofContent: the path is on overlayfs, where stat reports the
	// overlay's device rather than the layer's that /proc/self/maps shows.
	// /proc/self/map_files can open the mapped file itself, so the path is
	// tied to it by comparing their bytes.
	proofContent
)

// A fileNode is a device and inode in the form /proc/self/maps reports them.
type fileNode struct{ major, minor, inode uint64 }

// proveMapping decides how path, which stat reports as node, can be tied to
// the mapped file m. Overlay reports whether path is on overlayfs, and
// mapFiles whether /proc/self/map_files can open m.
//
// A deleted mapping, or a path that names another file on a filesystem
// whose stat agrees with /proc/self/maps, is an error wrapping
// ErrToolIdentityChanged: the file on disk is not the one the process runs.
// On overlayfs the two disagree for the same file, so a mismatch there proves
// nothing; without map_files the result is proofNone.
func proveMapping(m mapping, node fileNode, overlay, mapFiles bool) (mapProof, error) {
	switch {
	case m.deleted:
		return proofNone, fmt.Errorf("%s was deleted after it was mapped: %w", m.path, ErrToolIdentityChanged)
	case node == fileNode{m.major, m.minor, m.inode}:
		return proofInode, nil
	case !overlay:
		return proofNone, fmt.Errorf("%s is no longer the mapped file (device %d:%d inode %d, mapped %d:%d inode %d): %w",
			m.path, node.major, node.minor, node.inode, m.major, m.minor, m.inode, ErrToolIdentityChanged)
	case mapFiles:
		return proofContent, nil
	}
	return proofNone, nil
}

// A boundMapping is a mapped file and how its path was tied to it.
type boundMapping struct {
	mapping
	proof  mapProof
	mapped string // the /proc/self/map_files entry, for proofContent
	reason string // why proof is proofNone
}

// sameContents reports the SHA-256 digest of the mapped file, opened through
// its /proc/self/map_files entry, after checking that path holds the same
// bytes. Each file must be unchanged while it is read.
func sameContents(mapped, path string) ([sha256.Size]byte, error) {
	want, _, err := digestFile(mapped)
	if err != nil {
		return want, err
	}
	got, _, err := digestFile(path)
	if err != nil {
		return want, err
	}
	if got != want {
		return want, fmt.Errorf("%s differs from the mapped file: %w", path, ErrToolIdentityChanged)
	}
	return want, nil
}

// digestFile returns the SHA-256 digest of the file at path and what stat
// reported before reading it. It fails if the file changed while it was read.
func digestFile(path string) ([sha256.Size]byte, os.FileInfo, error) {
	var sum [sha256.Size]byte
	f, err := os.Open(path)
	if err != nil {
		return sum, nil, err
	}
	defer f.Close()
	before, err := f.Stat()
	if err != nil {
		return sum, nil, err
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return sum, nil, err
	}
	after, err := f.Stat()
	if err != nil {
		return sum, nil, err
	}
	if before.Size() != after.Size() || !before.ModTime().Equal(after.ModTime()) {
		return sum, nil, errors.New(path + " changed while it was read")
	}
	h.Sum(sum[:0])
	return sum, before, nil
}
