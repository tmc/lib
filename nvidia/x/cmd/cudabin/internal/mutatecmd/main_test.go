package mutatecmd

import (
	"slices"
	"testing"
)

func TestFailedTests(t *testing.T) {
	tests := []struct {
		name, out string
		want      []string
	}{
		{"none", "ok  \tpkg\t0.1s\n", nil},
		{"fail", "--- FAIL: TestA (0.00s)\n    a_test.go:3: bad\nFAIL\n", []string{"TestA"}},
		{"subtests", "--- FAIL: TestA (0.00s)\n    --- FAIL: TestA/sub (0.00s)\n--- FAIL: TestB (0.01s)\n", []string{"TestA", "TestA/sub", "TestB"}},
		{"repeat", "--- FAIL: TestA (0.00s)\n--- FAIL: TestA (0.00s)\n", []string{"TestA"}},
		{"timeout", "panic: test timed out after 1s\n\trunning tests:\n\t\tTestSlow (1s)\n\t\tTestSlow/sub (1s)\n\ngoroutine 17 [running]:\n\t/go/src/testing/testing.go:2959 +0x2c4\n", []string{"TestSlow", "TestSlow/sub"}},
		{"not a test line", "x --- FAIL: TestA\n", nil},
		{"nested output", "    --- FAIL: TestInner (0.00s)\n--- FAIL: TestA (0.00s)\n    --- FAIL: TestA/sub (0.00s)\n        --- FAIL: TestOther/x (0.00s)\n", []string{"TestA", "TestA/sub"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := failedTests(tt.out); !slices.Equal(got, tt.want) {
				t.Errorf("failedTests = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestBuildStep(t *testing.T) {
	tests := []struct {
		name, flag string
		argv       []string
		want       []string // with "-exec=" standing for -exec and the path to true
		err        bool
	}{
		{"auto go test", "auto", []string{"go", "test", "-count=1", "./x"}, []string{"go", "test", "-exec=", "-count=1", "./x"}, false},
		{"auto go vet", "auto", []string{"go", "vet", "./x"}, nil, false},
		{"auto other", "auto", []string{"sh", "check.sh"}, nil, false},
		{"off", "off", []string{"go", "test", "./x"}, nil, false},
		{"explicit", "go vet ./x", []string{"sh", "check.sh"}, []string{"go", "vet", "./x"}, false},
		{"empty", " ", []string{"go", "test"}, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := buildStep(tt.flag, tt.argv)
			if (err != nil) != tt.err {
				t.Fatalf("buildStep error %v, want error %v", err, tt.err)
			}
			for i, a := range got {
				if len(a) > 6 && a[:6] == "-exec=" {
					got[i] = "-exec="
				}
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("buildStep = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestWithOverlay(t *testing.T) {
	argv := []string{"go", "test", "-count=1", "./x"}
	if got := withOverlay(argv, ""); !slices.Equal(got, argv) {
		t.Errorf("no overlay: %q", got)
	}
	want := []string{"go", "test", "-overlay=/o.json", "-count=1", "./x"}
	if got := withOverlay(argv, "/o.json"); !slices.Equal(got, want) {
		t.Errorf("withOverlay = %q, want %q", got, want)
	}
	if !slices.Equal(argv, []string{"go", "test", "-count=1", "./x"}) {
		t.Errorf("withOverlay changed its argument: %q", argv)
	}
}
