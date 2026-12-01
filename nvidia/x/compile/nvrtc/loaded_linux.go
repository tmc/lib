package nvrtc

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"

	"github.com/tmc/lib/nvidia/x/cuda"
	"golang.org/x/sys/unix"
)

// LoadedLibraryPath returns the file this process has mapped for the shared
// library opened as name, which is a path or a bare soname such as
// "libnvrtc.so.13".
//
// On Linux it reads /proc/self/maps. It reports ErrToolIdentityChanged when
// the mapped file was unlinked, or when its path now names a different file
// (device or inode) than the one mapped: the bytes on disk are then not the
// bytes the process runs. On overlayfs, where stat and /proc/self/maps report
// different devices for one file, the path is instead compared byte for byte
// with the mapped file opened through /proc/self/map_files; when that cannot
// be opened, the error wraps cudaerrors.ErrUnsupported. Elsewhere there is no
// mapping table to read: an absolute name that is a regular file is returned
// as it resolves, and a bare soname reports an error wrapping
// cudaerrors.ErrUnsupported.
func LoadedLibraryPath(name string) (string, error) {
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return "", fmt.Errorf("loaded library %s: %w", name, err)
	}
	b, err := bindMapping(maps, name)
	if err != nil {
		return "", fmt.Errorf("loaded library %s: %w", name, err)
	}
	switch b.proof {
	case proofNone:
		return "", fmt.Errorf("loaded library %s: %s: %w", name, b.reason, cuda.ErrUnsupported)
	case proofContent:
		if _, err := sameContents(b.mapped, b.path); err != nil {
			return "", fmt.Errorf("loaded library %s: %w", name, err)
		}
	}
	return b.path, nil
}

// bindMapping finds the file in the /proc/self/maps table maps that the
// library opened as name resolves to, and decides with proveMapping how its
// path is tied to the mapping.
func bindMapping(maps []byte, name string) (boundMapping, error) {
	var ms []mapping
	if filepath.IsAbs(name) {
		target, err := filepath.EvalSymlinks(name)
		if err != nil {
			return boundMapping{}, err
		}
		ms = mappedFiles(maps, func(path string) bool { return path == target })
	} else {
		ms = libraryMatches(maps, name)
	}
	m, err := uniqueMapping(name, ms)
	if err != nil {
		return boundMapping{}, err
	}
	b := boundMapping{mapping: m}
	if m.deleted {
		_, err := proveMapping(m, fileNode{}, false, false)
		return boundMapping{}, err
	}
	fi, err := os.Stat(m.path)
	if err != nil {
		return boundMapping{}, fmt.Errorf("%w: %w", ErrToolIdentityChanged, err)
	}
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok || !fi.Mode().IsRegular() {
		return boundMapping{}, fmt.Errorf("%s has no regular file identity", m.path)
	}
	node := fileNode{uint64(unix.Major(uint64(st.Dev))), uint64(unix.Minor(uint64(st.Dev))), st.Ino}
	var sfs unix.Statfs_t
	overlay := unix.Statfs(m.path, &sfs) == nil && sfs.Type == unix.OVERLAYFS_SUPER_MAGIC
	mapFiles := false
	if overlay && node != (fileNode{m.major, m.minor, m.inode}) {
		b.mapped = "/proc/self/map_files/" + mappingRange(maps, m)
		f, err := os.Open(b.mapped)
		if err == nil {
			f.Close()
			mapFiles = true
		} else {
			b.reason = fmt.Sprintf("%s is on overlayfs and %v", m.path, err)
		}
	}
	b.proof, err = proveMapping(m, node, overlay, mapFiles)
	return b, err
}
