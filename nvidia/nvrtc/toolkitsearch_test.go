package nvrtc

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestLibraryCandidates checks the order an implicit load tries libraries
// in: the copies under the toolkit roots that CUDA_HOME and CUDA_PATH
// name, then the system library names. It opens no library. Copies under
// the toolkits installed on the host follow and are not checked.
func TestLibraryCandidates(t *testing.T) {
	names := libraryNames()
	if len(names) == 0 {
		t.Skip("no library names for this platform")
	}
	base := t.TempDir()
	lib := func(root string) string {
		return filepath.Join(base, root, toolkitLibDirs()[0], names[0])
	}
	for _, root := range []string{"home", "path"} {
		if err := os.MkdirAll(filepath.Dir(lib(root)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(lib(root), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tests := []struct {
		name       string
		home, path string   // CUDA_HOME and CUDA_PATH, relative to base
		want       []string // roots whose copies precede the system names
	}{
		{name: "no environment"},
		{name: "CUDA_HOME", home: "home", want: []string{"home"}},
		{name: "CUDA_PATH", path: "path", want: []string{"path"}},
		{name: "CUDA_HOME then CUDA_PATH", home: "home", path: "path", want: []string{"home", "path"}},
		{name: "CUDA_HOME without the library", home: "absent"},
		{name: "CUDA_HOME and CUDA_PATH name one root", home: "home", path: "home", want: []string{"home"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for key, dir := range map[string]string{"CUDA_HOME": tt.home, "CUDA_PATH": tt.path} {
				if dir != "" {
					dir = filepath.Join(base, dir)
				}
				t.Setenv(key, dir)
			}
			var want []string
			for _, root := range tt.want {
				want = append(want, lib(root))
			}
			want = append(want, names...)
			got := libraryCandidates()
			if len(got) < len(want) || !slices.Equal(got[:len(want)], want) {
				t.Errorf("libraryCandidates = %v, want it to begin %v", got, want)
			}
			for _, root := range tt.want {
				if n := count(got, lib(root)); n != 1 {
					t.Errorf("libraryCandidates lists %s %d times, want once", lib(root), n)
				}
			}
		})
	}
}

func count(list []string, s string) int {
	n := 0
	for _, x := range list {
		if x == s {
			n++
		}
	}
	return n
}
