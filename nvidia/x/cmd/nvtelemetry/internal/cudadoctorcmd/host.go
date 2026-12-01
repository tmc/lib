package cudadoctorcmd

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// describeLibrary fills in how the library opened as opened was found, the
// file the process mapped for it, and that file's filesystem type.
func describeLibrary(c *check, env, opened string) {
	c.File = mappedPath(opened)
	if c.File == "" && filepath.IsAbs(opened) {
		c.File, _ = filepath.EvalSymlinks(opened)
	}
	c.Found = howFound(env, opened, c.File, os.Getenv(env), os.Getenv("LD_LIBRARY_PATH"))
	if c.File != "" {
		c.FS = fsType(c.File)
	}
}

// howFound says how a library opened as opened, and mapped from file, was
// located: from the environment variable env (whose value is envValue), as
// an absolute candidate path, or by the dynamic loader through
// LD_LIBRARY_PATH (ldPath) or its cache and default directories.
func howFound(env, opened, file, envValue, ldPath string) string {
	switch {
	case envValue != "":
		return "env " + env
	case filepath.IsAbs(opened):
		return "candidate " + opened
	case file != "":
		for _, dir := range filepath.SplitList(ldPath) {
			if dir != "" && filepath.Dir(file) == filepath.Clean(dir) {
				return "LD_LIBRARY_PATH " + dir
			}
		}
		return "ldconfig " + opened
	}
	return "dynamic loader " + opened
}

// mappedPath returns the file /proc/self/maps names for the library opened
// as name, or "" if there is not exactly one.
func mappedPath(name string) string {
	f, err := os.Open("/proc/self/maps")
	if err != nil {
		return ""
	}
	defer f.Close()
	var maps []string
	s := bufio.NewScanner(f)
	for s.Scan() {
		maps = append(maps, s.Text())
	}
	return mappedPathIn(maps, name)
}

// mappedPathIn implements mappedPath over the lines of a /proc/self/maps
// table. An absolute name matches only itself, after resolving symbolic
// links; a soname matches its own base name or any longer version of it.
func mappedPathIn(maps []string, name string) string {
	match := func(path string) bool {
		base := filepath.Base(path)
		stem := name
		if i := strings.Index(name, ".so"); i >= 0 {
			stem = name[:i+len(".so")]
		}
		return base == name || strings.HasPrefix(base, stem+".")
	}
	if filepath.IsAbs(name) {
		target, err := filepath.EvalSymlinks(name)
		if err != nil {
			return ""
		}
		match = func(path string) bool { return path == target }
	}
	found := ""
	for _, line := range maps {
		i := strings.Index(line, " /")
		if i < 0 {
			continue
		}
		path := strings.TrimSuffix(line[i+1:], " (deleted)")
		if !match(path) {
			continue
		}
		if found != "" && found != path {
			return ""
		}
		found = path
	}
	return found
}

// libraryDirs are directories that commonly hold libcuda or libnvrtc but
// may be missing from the loader's search path.
var libraryDirs = []string{
	"/usr/lib64-nvidia",          // Google Colab
	"/usr/local/nvidia/lib64",    // GKE and NVIDIA container runtimes
	"/usr/lib/x86_64-linux-gnu",  // Debian and Ubuntu, amd64
	"/usr/lib/aarch64-linux-gnu", // Debian and Ubuntu, arm64
	"/usr/lib64",                 // RHEL and SUSE
	"/usr/lib/wsl/lib",           // WSL 2
	"/usr/local/cuda/lib64",      // CUDA toolkit
	"/usr/local/cuda/targets/x86_64-linux/lib",
	"/usr/local/cuda/targets/sbsa-linux/lib",
}

// findLibrary returns the first file matching one of the glob patterns in
// one of dirs, or "".
func findLibrary(dirs []string, patterns ...string) string {
	for _, dir := range dirs {
		for _, pattern := range patterns {
			matches, _ := filepath.Glob(filepath.Join(dir, pattern))
			for _, m := range matches {
				if fi, err := os.Stat(m); err == nil && fi.Mode().IsRegular() {
					return m
				}
			}
		}
	}
	return ""
}

// driverRemedy returns the line that would let the driver load.
func driverRemedy() string {
	if p := findLibrary(libraryDirs, "libcuda.so.1"); p != "" {
		return "export CUDA_LIB_PATH=" + p
	}
	return "Install the NVIDIA driver, then export CUDA_LIB_PATH=/path/to/libcuda.so.1; a toolkit stub is not a usable execution driver."
}

// nvrtcRemedy returns the line that would let NVRTC load.
func nvrtcRemedy() string {
	dirs := append([]string(nil), libraryDirs...)
	roots, _ := filepath.Glob("/usr/local/cuda-*")
	for _, root := range roots {
		dirs = append(dirs, filepath.Join(root, "lib64"))
	}
	py, _ := filepath.Glob("/usr/local/lib/python3*/dist-packages/nvidia/cu*/lib")
	dirs = append(dirs, py...)
	if p := findLibrary(dirs, "libnvrtc.so.13", "libnvrtc.so.12"); p != "" {
		return "export NVRTC_LIB_PATH=" + p
	}
	return "Install NVRTC, then export NVRTC_LIB_PATH=/path/to/libnvrtc.so.13 before starting the process."
}

// identityRemedy returns the line that would let the compiled-artifact cache
// be used for the NVRTC library mapped from file, on a filesystem of type fs.
func identityRemedy(file, fs string) string {
	if file == "" {
		return "Compilation works; the compiled-artifact cache stays off on this system."
	}
	dir, base := filepath.Dir(file), filepath.Base(file)
	if fs == "overlay" {
		return fmt.Sprintf("mkdir -p /mnt/nvrtc && mount -t tmpfs -o exec tmpfs /mnt/nvrtc && cp %s/libnvrtc*.so* /mnt/nvrtc/ && export NVRTC_LIB_PATH=/mnt/nvrtc/%s", dir, base)
	}
	return fmt.Sprintf("Copy %s to a filesystem whose stat agrees with /proc/self/maps and set NVRTC_LIB_PATH to the copy.", file)
}
