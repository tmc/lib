package nvrtc

import (
	"crypto/sha256"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

var loadedCompilerIdentities sync.Map // opened name -> first identity seen

var unprovenNotice sync.Once

// loadedCompilerIdentity is used only after NVRTC has actually loaded. It
// returns a digest of the loaded compiler file, or, when the file cannot be
// tied to the process mapping, "" and the reason. Linux binds the file to the
// mapping by device and inode, or on overlayfs by comparing it with the file
// /proc/self/map_files opens. Without that proof compilation may proceed,
// but compiled-artifact caching must be disabled; the first such result
// in a process is logged.
//
// A deleted or replaced compiler, or one whose file changes after the first
// call in a process, is an error.
func loadedCompilerIdentity(name string) (id, reason string, err error) {
	return compilerIdentity(name, mappedCompiler)
}

// compilerIdentity implements loadedCompilerIdentity with bind in place of
// mappedCompiler.
func compilerIdentity(name string, bind func(string) (boundMapping, error)) (id, reason string, err error) {
	b, err := bind(name)
	if err != nil {
		return "", "", err
	}
	if b.proof == proofNone {
		if b.path == "" {
			return "", b.reason, nil
		}
		// The file cannot be tied to the mapping, but it can still be
		// held to what it was the first time it was seen.
		fi, err := os.Stat(b.path)
		if err != nil {
			return "", "", fmt.Errorf("nvrtcx: compiler identity: %w", err)
		}
		seen := fmt.Sprintf("unproven file=%q size=%d mtime=%d%s", b.path, fi.Size(), fi.ModTime().UnixNano(), fileSerial(fi))
		if old, _ := loadedCompilerIdentities.LoadOrStore(name, seen); old.(string) != seen {
			return "", "", fmt.Errorf("nvrtcx: loaded compiler file changed; restart process before compilation")
		}
		unprovenNotice.Do(func() {
			log.Printf("nvrtcx: compiled-artifact cache disabled for this process: %s", b.reason)
		})
		return "", b.reason, nil
	}
	var sum [sha256.Size]byte
	var before os.FileInfo
	switch b.proof {
	case proofInode:
		sum, before, err = digestFile(b.path)
	case proofContent:
		sum, err = sameContents(b.mapped, b.path)
		if err == nil {
			before, err = os.Stat(b.path)
		}
	}
	if err != nil {
		return "", "", fmt.Errorf("nvrtcx: compiler identity: %w", err)
	}
	current, err := os.Stat(b.path)
	if err != nil {
		return "", "", fmt.Errorf("nvrtcx: compiler identity: %w", err)
	}
	if !os.SameFile(before, current) || before.Size() != current.Size() || !before.ModTime().Equal(current.ModTime()) {
		return "", "", fmt.Errorf("nvrtcx: compiler file changed during identity check")
	}
	// Check the mapping again after hashing; a rename in the interval must not
	// attribute replacement bytes to the already-loaded compiler.
	if _, err := bind(name); err != nil {
		return "", "", err
	}
	id = fmt.Sprintf("file=%q sha256=%x size=%d%s", b.path, sum, before.Size(), fileSerial(before))
	if old, _ := loadedCompilerIdentities.LoadOrStore(name, id); old.(string) != id {
		return "", "", fmt.Errorf("nvrtcx: loaded compiler file changed; restart process before compilation")
	}
	return id, "", nil
}

func verifyLoadedCompilerIdentity(name, expected string) error {
	id, _, err := loadedCompilerIdentity(name)
	if err != nil {
		return err
	}
	if expected != "" && id != expected {
		return fmt.Errorf("nvrtcx: compiler identity changed during compilation")
	}
	return nil
}

// libraryIdentity describes the file behind the NVRTC library opened as
// name, for the compiler cache key: its resolved path, size, modification
// time and, where the system reports them, device and inode. Replacing the
// file or rewriting it in place changes the result. It returns "" when the
// file cannot be located.
func libraryIdentity(name string) string {
	path := resolvedLibrary(name)
	if path == "" {
		return ""
	}
	fi, err := os.Stat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return ""
	}
	return fmt.Sprintf("file=%q size=%d mtime=%d%s", path, fi.Size(), fi.ModTime().UnixNano(), fileSerial(fi))
}

var resolvedLibraries sync.Map // opened name -> resolved path

// resolvedLibrary returns the file the library opened as name resolves to.
// A loaded library cannot be replaced by another path within a process, so
// a successful resolution is remembered; the file's identity is not.
func resolvedLibrary(name string) string {
	if p, ok := resolvedLibraries.Load(name); ok {
		return p.(string)
	}
	var path string
	if filepath.IsAbs(name) {
		path, _ = filepath.EvalSymlinks(name)
	} else {
		path = mappedLibrary(name)
	}
	if path != "" {
		resolvedLibraries.Store(name, path)
	}
	return path
}

// mappedLibraryIn returns the one file in a /proc/self/maps table that can
// be the library dlopen found for soname, or "" if there is not exactly one.
// A file named soname, or soname with a longer version, is preferred; only
// if there is none does any version of the same library match, because
// "libcuda.so.1" links to "libcuda.so.580.95.05". libnvrtc-builtins never
// matches libnvrtc.
func mappedLibraryIn(maps, soname string) string {
	if path, n := mappedWithPrefix(maps, soname, soname); n > 0 {
		return path
	}
	stem := soname
	if i := strings.Index(soname, ".so."); i >= 0 {
		stem = soname[:i+len(".so")]
	}
	path, _ := mappedWithPrefix(maps, soname, stem)
	return path
}

// mappedWithPrefix returns the number of distinct mapped files whose base
// name is soname or starts with prefix and a dot, and the file if there is
// exactly one.
func mappedWithPrefix(maps, soname, prefix string) (string, int) {
	seen := map[string]bool{}
	found := ""
	for line := range strings.SplitSeq(maps, "\n") {
		// Only the pathname field can contain a slash.
		i := strings.Index(line, " /")
		if i < 0 {
			continue
		}
		path := strings.TrimSuffix(line[i+1:], " (deleted)")
		base := filepath.Base(path)
		if base != soname && !strings.HasPrefix(base, prefix+".") {
			continue
		}
		seen[path] = true
		found = path
	}
	if len(seen) != 1 {
		return "", len(seen)
	}
	return found, 1
}
