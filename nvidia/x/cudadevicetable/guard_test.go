package cudadevicetable

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

var recordGuards = flag.Bool("record-guards", false, "evaluate every Guard with nvcc for every target and rewrite testdata/guards.txt (see testdata/gen-guards.sh)")

const guardsFile = "testdata/guards.txt"

// guardSource is a translation unit that defines, for each feature, the
// entry guard_<feature>_yes when its Guard holds and guard_<feature>_no
// when it does not.
func guardSource(t *testing.T) string {
	t.Helper()
	var b strings.Builder
	for _, f := range FeatureNames() {
		g, err := Guard(f)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&b, "#if %s\nextern \"C\" __global__ void guard_%s_yes() {}\n#else\nextern \"C\" __global__ void guard_%s_no() {}\n#endif\n", g, f, f)
	}
	return b.String()
}

var guardEntry = regexp.MustCompile(`\.entry guard_(\w+)_(yes|no)\b`)

// TestRecordGuards compiles guardSource to PTX for every target with a real
// nvcc, so the preprocessor rather than this package evaluates each Guard.
func TestRecordGuards(t *testing.T) {
	if !*recordGuards {
		t.Skip("-record-guards not set")
	}
	dir := t.TempDir()
	cu := filepath.Join(dir, "guards.cu")
	if err := os.WriteFile(cu, []byte(guardSource(t)), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	version, err := testdeadline.Command(ctx, "nvcc", "--version").Output()
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	var out strings.Builder
	for line := range strings.SplitSeq(string(version), "\n") {
		if strings.Contains(line, "release") {
			fmt.Fprintf(&out, "# nvcc: %s\n", strings.TrimSpace(line))
		}
	}
	for _, f := range FeatureNames() {
		g, _ := Guard(f)
		fmt.Fprintf(&out, "guard %s %s\n", f, g)
	}
	for _, target := range Targets() {
		ptx := filepath.Join(dir, target+".ptx")
		if msg, err := testdeadline.Command(ctx, "nvcc", "-ptx", "-arch="+target, "-o", ptx, cu).CombinedOutput(); err != nil {
			t.Fatalf("nvcc -arch=%s: %v\n%s", target, testdeadline.Err(ctx, err), msg)
		}
		data, err := os.ReadFile(ptx)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range guardEntry.FindAllStringSubmatch(string(data), -1) {
			fmt.Fprintf(&out, "eval %s %s %s\n", target, m[1], m[2])
		}
	}
	if err := os.WriteFile(guardsFile, []byte(out.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestGuardMatchesProbes checks every recorded evaluation of every Guard
// against the probed answer: the condition nvcc evaluated must hold
// exactly where ptxas accepted the feature.
func TestGuardMatchesProbes(t *testing.T) {
	f, err := os.Open(guardsFile)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	guards := map[string]string{}
	evals := map[[2]string]bool{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		kind, rest, _ := strings.Cut(sc.Text(), " ")
		switch kind {
		case "#":
		case "guard":
			name, g, _ := strings.Cut(rest, " ")
			guards[name] = g
		case "eval":
			fs := strings.Fields(rest)
			if len(fs) != 3 {
				t.Fatalf("malformed line %q", sc.Text())
			}
			k := [2]string{fs[0], fs[1]}
			if _, dup := evals[k]; dup {
				t.Fatalf("%s %s evaluated twice", fs[0], fs[1])
			}
			evals[k] = fs[2] == "yes"
		default:
			t.Fatalf("malformed line %q", sc.Text())
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	for _, feature := range FeatureNames() {
		g, err := Guard(feature)
		if err != nil {
			t.Fatal(err)
		}
		if guards[feature] != g {
			t.Errorf("Guard(%q) = %s\nrecorded %s\nrerun testdata/gen-guards.sh", feature, g, guards[feature])
		}
	}
	n := 0
	for _, target := range Targets() {
		tgt, _ := LookupTarget(target)
		for _, feature := range FeatureNames() {
			got, ok := evals[[2]string{target, feature}]
			if !ok {
				t.Errorf("%s %s: not evaluated", target, feature)
				continue
			}
			want, err := tgt.Supports(feature)
			if err != nil {
				want = false // unprobed answers contribute nothing
			}
			if got != want {
				t.Errorf("%s: Guard(%q) evaluated %v, probe says %v", target, feature, got, want)
			}
			n++
		}
	}
	if n == 0 || len(evals) != n {
		t.Fatalf("checked %d evaluations of %d recorded", n, len(evals))
	}
}

func TestGuard(t *testing.T) {
	for _, tt := range []struct {
		feature string
		want    string
	}{
		{"wgmma", "defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM90_ALL))"},
		{"mbarrier", "defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || defined(__CUDA_ARCH_FEAT_SM103_ALL) || __CUDA_ARCH__ == 1070 || defined(__CUDA_ARCH_FEAT_SM110_ALL) || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)"},
		{"tcgen05", "defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM107_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL))"},
	} {
		got, err := Guard(tt.feature)
		if err != nil || got != tt.want {
			t.Errorf("Guard(%q) = %s, %v\nwant %s", tt.feature, got, err, tt.want)
		}
	}
	if g, err := Guard("nosuchfeature"); err == nil || !strings.Contains(err.Error(), `no feature "nosuchfeature"`) {
		t.Errorf("Guard(nosuchfeature) = %s, %v; want a no-feature error", g, err)
	}
}

func TestGuardCases(t *testing.T) {
	saved := table
	defer func() { table = saved }()
	probed := func(ok bool) Feature { return Feature{Supported: ok, Source: Probed} }
	table = Table{Targets: map[string]Target{
		"sm_90":   {Target: "sm_90", Features: map[string]Feature{"base": probed(true), "none": probed(false), "unverified": {Supported: true, Source: Unverified}}},
		"sm_90a":  {Target: "sm_90a", Features: map[string]Feature{"base": probed(false), "none": probed(false), "unverified": {Supported: true, Source: Unverified}}},
		"sm_100f": {Target: "sm_100f", Features: map[string]Feature{"base": probed(true), "none": probed(true)}},
	}}
	g, err := Guard("base")
	if want := "defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 900 && !defined(__CUDA_ARCH_FEAT_SM90_ALL)))"; err != nil || g != want {
		t.Errorf("Guard(base) = %s, %v\nwant %s", g, err, want)
	}
	for _, f := range []string{"none", "unverified", "absent"} {
		if g, err := Guard(f); err == nil {
			t.Errorf("Guard(%s) = %s, want error", f, g)
		}
	}
}
