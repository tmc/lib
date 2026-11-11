//go:build linux

package nvrtc_test

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvrtc"
)

// mappedVersionRE matches the file a libnvrtc soname resolves to, such as
// libnvrtc.so.13.5.37, and captures its major and minor version.
var mappedVersionRE = regexp.MustCompile(`^libnvrtc\.so\.(\d+)\.(\d+)(\.\d+)*$`)

// TestVersionMatchesMappedLibrary checks that Version reports the version
// of the library the process actually mapped, wherever the search found it:
// an explicit path, NVRTC_LIB_PATH, or a soname dlopen resolved through
// LD_LIBRARY_PATH. Run it under each to check the search order.
func TestVersionMatchesMappedLibrary(t *testing.T) {
	if err := nvrtc.Load(""); err != nil {
		t.Skipf("library unavailable: %v", err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		t.Fatal(err)
	}
	var files []string
	seen := make(map[string]bool)
	for _, line := range strings.Split(string(maps), "\n") {
		i := strings.IndexByte(line, '/')
		if i < 0 {
			continue
		}
		path := line[i:]
		if seen[path] || !mappedVersionRE.MatchString(filepath.Base(path)) {
			continue
		}
		seen[path] = true
		files = append(files, path)
	}
	if len(files) != 1 {
		t.Fatalf("mapped libnvrtc files %q, want exactly one", files)
	}
	m := mappedVersionRE.FindStringSubmatch(filepath.Base(files[0]))
	want := fmt.Sprintf("%s.%s", m[1], m[2])
	if got := fmt.Sprintf("%d.%d", major, minor); got != want {
		t.Fatalf("Version() = %s, but the process mapped %s", got, files[0])
	}
	t.Logf("Path() = %q, Version() = %d.%d, mapped %s", nvrtc.Path(), major, minor, files[0])
}
