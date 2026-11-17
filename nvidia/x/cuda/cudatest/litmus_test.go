package cudatest

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// TestSourceArms checks that the program runs exactly [LitmusTests], in order.
func TestLitmusSourceArms(t *testing.T) {
	var got []string
	for _, m := range regexp.MustCompile(`(?m)^\s+(?:MP|SB)ARM\("([^"]+)"`).FindAllStringSubmatch(LitmusSource, -1) {
		got = append(got, m[1])
	}
	var want []string
	for _, tt := range LitmusTests {
		want = append(want, tt.Name)
	}
	if !slices.Equal(got, want) {
		t.Errorf("arms in litmus.cu = %q\nwant %q", got, want)
	}
}

// TestTables checks each table's shape: outcomes are unique and the
// message-passing tests forbid stale exactly when the producer barriers
// before its fence and the consumer fences.
func TestLitmusTables(t *testing.T) {
	for _, tt := range LitmusTests {
		seen := map[string]bool{}
		for _, o := range tt.Outcomes {
			if seen[o.Name] {
				t.Errorf("%s: outcome %s twice", tt.Name, o.Name)
			}
			seen[o.Name] = true
		}
		if !strings.HasPrefix(tt.Name, "mp/") {
			continue
		}
		want := LitmusAllowed
		switch {
		case tt.Name == "mp/no-wait":
			want = LitmusRequired
		case strings.HasPrefix(tt.Name, "mp/bar-fence/") && tt.Name != "mp/bar-fence/none":
			want = LitmusForbidden
		}
		if got := tt.Outcomes[litmusOutcomeIndex(tt, "stale")].Rule; got != want {
			t.Errorf("%s: stale is %v, want %v", tt.Name, got, want)
		}
	}
}

func TestLitmusParse(t *testing.T) {
	tests := []struct {
		name string
		in   string
		err  string // "" for success
	}{
		{"ok", "# device X sm_89 pairs=2\nsb/sc trials=4 00=0 01=1 10=1 11=2\n", ""},
		{"unsupported", "mp/bar-fence/acquire unsupported\n", ""},
		{"timedout", "mp/bar-fence/sc timedout\n", "timed out"},
		{"unknown test", "mp/other trials=1 fresh=1 stale=0\n", "unknown litmus test"},
		{"unknown outcome", "mp/bar-fence/sc trials=1 fresh=1 stale=0 odd=0\n", "unknown outcome"},
		{"missing outcome", "mp/bar-fence/sc trials=1 fresh=1\n", "no count"},
		{"twice", "mp/bar-fence/sc trials=1 fresh=1 fresh=0 stale=0\n", "twice"},
		{"bad sum", "mp/bar-fence/sc trials=3 fresh=1 stale=0\n", "sum to 1"},
		{"no trials", "mp/bar-fence/sc fresh=0 stale=0\n", "want trials"},
		{"bad number", "mp/bar-fence/sc trials=1 fresh=x stale=0\n", "bad field"},
		{"negative", "mp/bar-fence/sc trials=0 fresh=-1 stale=1\n", "bad field"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParseLitmus(strings.NewReader(tt.in))
			if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
				t.Errorf("Parse = %v, want error containing %q", err, tt.err)
			}
		})
	}
}

// full returns output with a passing line for every test except where
// line overrides it.
func fullLitmus(line map[string]string) string {
	var b strings.Builder
	for _, tt := range LitmusTests {
		if l, ok := line[tt.Name]; ok {
			b.WriteString(l + "\n")
			continue
		}
		// All trials land on the required outcome if there is one, else
		// on the first allowed one.
		hit := slices.IndexFunc(tt.Outcomes, func(o LitmusOutcome) bool { return o.Rule == LitmusRequired })
		if hit < 0 {
			hit = slices.IndexFunc(tt.Outcomes, func(o LitmusOutcome) bool { return o.Rule == LitmusAllowed })
		}
		b.WriteString(tt.Name + " trials=5")
		for i, o := range tt.Outcomes {
			n := "0"
			if i == hit {
				n = "5"
			}
			b.WriteString(" " + o.Name + "=" + n)
		}
		b.WriteString("\n")
	}
	return b.String()
}

func TestLitmusCheck(t *testing.T) {
	tests := []struct {
		name string
		line map[string]string
		errs []string
	}{
		{"pass", nil, nil},
		{"allowed unobserved", map[string]string{"sb/none": "sb/none trials=5 00=0 01=5 10=0 11=0"}, nil},
		{"allowed observed", map[string]string{"mp/no-bar/sc": "mp/no-bar/sc trials=5 fresh=3 stale=2"}, nil},
		{"unsupported", map[string]string{"mp/bar-fence/acquire": "mp/bar-fence/acquire unsupported"}, nil},
		{"forbidden mp", map[string]string{"mp/bar-fence/acq_rel": "mp/bar-fence/acq_rel trials=5 fresh=4 stale=1"},
			[]string{"mp/bar-fence/acq_rel: forbidden outcome stale observed 1 of 5"}},
		{"forbidden sb", map[string]string{"sb/sc": "sb/sc trials=5 00=1 01=4 10=0 11=0"},
			[]string{"sb/sc: forbidden outcome 00 observed 1 of 5"}},
		{"forbidden lb", map[string]string{"lb/acq_rel": "lb/acq_rel trials=5 00=0 01=4 10=0 11=1"},
			[]string{"lb/acq_rel: forbidden outcome 11 observed 1 of 5"}},
		{"control unobserved", map[string]string{"mp/no-wait": "mp/no-wait trials=5 fresh=5 stale=0"},
			[]string{"mp/no-wait: control outcome stale not observed in 5"}},
		{"missing", map[string]string{"lb/sc": ""}, []string{"lb/sc: no result"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := ParseLitmus(strings.NewReader(fullLitmus(tt.line)))
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			if err := rep.Check(); err != nil {
				got = strings.Split(err.Error(), "\n")
			}
			if !slices.Equal(got, tt.errs) {
				t.Errorf("Check errors = %q, want %q", got, tt.errs)
			}
		})
	}
}

// nvcc returns CUDA_HOME's nvcc, or the one on PATH.
func litmusNVCC(t *testing.T) string {
	if h := os.Getenv("CUDA_HOME"); h != "" {
		if p := filepath.Join(h, "bin", "nvcc"); litmusFileExists(p) {
			return p
		}
	}
	p, err := exec.LookPath("nvcc")
	if err != nil {
		t.Skip("no nvcc")
	}
	return p
}

func litmusFileExists(name string) bool {
	_, err := os.Stat(name)
	return err == nil
}

func runLitmus(t *testing.T, ctx context.Context, flags ...string) *LitmusReport {
	rep, err := RunLitmus(ctx, litmusNVCC(t), flags...)
	if errors.Is(err, ErrLitmusNoDevice) {
		t.Skip("no CUDA device")
	}
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	var b strings.Builder
	rep.WriteTable(&b)
	t.Logf("%s\n%s", rep.Device, b.String())
	return rep
}

// TestDevice runs the suite on the first CUDA device. It skips without
// nvcc or a device.
func TestLitmusDevice(t *testing.T) {
	rep := runLitmus(t, testdeadline.Context(t))
	if err := rep.Check(); err != nil {
		t.Error(err)
	}
}

// TestDeviceNoFences runs the suite built with every fence dropped. The
// message-passing tests that forbid stale words must then fail: if they
// did not, TestDevice could not see a missing fence either.
func TestLitmusDeviceNoFences(t *testing.T) {
	rep := runLitmus(t, testdeadline.Context(t), "-DLITMUS_NO_FENCES")
	err := rep.Check()
	for _, name := range []string{"mp/bar-fence/sc", "mp/bar-fence/acq_rel"} {
		if err == nil || !strings.Contains(err.Error(), name+": forbidden outcome stale observed") {
			t.Errorf("without fences, %s saw no stale word; Check = %v", name, err)
		}
	}
}
