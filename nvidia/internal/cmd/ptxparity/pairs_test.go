package main

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// In testdata/pairs, bug.ptx computes ctaid.x * n in 32 bits and stores
// through it, so ptxhazard reports index-overflow at the mul.lo.s32.
// fix.ptx computes the same product with mul.wide.s32 and has no finding.

// TestMain lets the test binary act as ptxparity, so that the pairs tests
// can run their per-file child processes.
func TestMain(m *testing.M) {
	if os.Getenv("PTXPARITY_TEST_MAIN") == "1" {
		main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// inProcess measures files in the test process.
func inProcess(ctx context.Context, path string, row pairRow) *fileResult {
	res, err := measureFile(path, row, false)
	if err != nil {
		return &fileResult{Path: path, Err: err.Error()}
	}
	return res
}

// faulty measures files in the test process, except that a file whose base
// name is a key of faults fails with that error.
func faulty(faults map[string]string) measurer {
	return func(ctx context.Context, path string, row pairRow) *fileResult {
		if msg, ok := faults[filepath.Base(path)]; ok {
			return &fileResult{Path: path, Err: msg}
		}
		return inProcess(ctx, path, row)
	}
}

func TestPairsOutcome(t *testing.T) {
	const (
		rule    = "ptxhazard/index-overflow"
		kernel  = "^rows$"
		site    = `use:^mul\.lo\.s32 <- ^mov\.u32\s+%r\d+, %ctaid\.x; <- ^ld\.param\.u32`
		fixSite = `re:^mul\.wide\.s32\s`
	)
	dir := t.TempDir()
	for _, name := range []string{"bug.ptx", "fix.ptx"} {
		src, err := os.ReadFile(filepath.Join("testdata/pairs", name))
		if err != nil {
			t.Fatal(err)
		}
		for _, sub := range []string{"one", "two"} {
			if err := os.MkdirAll(filepath.Join(dir, sub), 0o777); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, sub, name), src, 0o666); err != nil {
				t.Fatal(err)
			}
		}
	}
	// moved.ptx is bug.ptx indexed by ctaid.y: the rule still reports, but
	// the site locator, anchored on ctaid.x, no longer matches.
	src, err := os.ReadFile(filepath.Join("testdata/pairs", "bug.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	moved := strings.Replace(string(src), "%ctaid.x", "%ctaid.y", 1)
	if err := os.WriteFile(filepath.Join(dir, "one/moved.ptx"), []byte(moved), 0o666); err != nil {
		t.Fatal(err)
	}
	// Distinct base names, so that a fault can hit one copy of a side.
	if err := os.Rename(filepath.Join(dir, "two/fix.ptx"), filepath.Join(dir, "two/fix2.ptx")); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(filepath.Join(dir, "two/bug.ptx"), filepath.Join(dir, "two/bug2.ptx")); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name    string
		site    string
		fixSite string
		bug     string
		fix     string
		faults  map[string]string
		want    string
	}{
		{"quiet", site, fixSite, "one/bug.ptx", "one/fix.ptx", nil, firesQuiet},
		{"both", site, `re:^mul\.lo\.s32\s`, "one/bug.ptx", "one/bug.ptx", nil, firesBoth},
		{"no-fix", site, "-", "one/bug.ptx", "-", nil, firesNoFix},
		{"silent", fixSite, "-", "one/fix.ptx", "-", nil, silent},
		// The site locator finds the parameter load; the rule reports at the
		// product, which is in scope but not a located site.
		{"bug-off-site", `re:^ld\.param\.u32\s`, "-", "one/bug.ptx", "-", nil, offSite},

		// Unmeasured, never quiet or silent.
		{"missing-fix", site, fixSite, "one/bug.ptx", "one/absent.ptx", nil, unmeasured},
		{"fix-timeout", site, fixSite, "one/bug.ptx", "one/fix.ptx",
			map[string]string{"fix.ptx": "timeout after 5m0s"}, unmeasured},
		{"fix-crash", site, fixSite, "one/bug.ptx", "one/fix.ptx",
			map[string]string{"fix.ptx": "crash: signal: killed"}, unmeasured},
		{"one-fix-file-timeout", site, fixSite, "one/bug.ptx", "*/fix*.ptx",
			map[string]string{"fix2.ptx": "timeout after 5m0s"}, unmeasured},
		{"bug-timeout", fixSite, "-", "one/fix.ptx", "-",
			map[string]string{"fix.ptx": "timeout after 5m0s"}, unmeasured},
		{"bug-crash", fixSite, "-", "one/fix.ptx", "-",
			map[string]string{"fix.ptx": "crash: exit status 2"}, unmeasured},
		{"missing-bug", site, "-", "one/absent.ptx", "-", nil, unmeasured},
		{"bug-unlocated", `re:^div\.s32\s`, "-", "one/bug.ptx", "-", nil, unmeasured},
		{"fix-site-unlocated", site, `re:^div\.s32\s`, "one/bug.ptx", "one/fix.ptx", nil, unmeasured},
		{"fix-fires-off-site", site, `re:^mul\.lo\.s32\s`, "one/bug.ptx", "one/moved.ptx", nil, unmeasured},

		// A hit in one bug file stands even if another bug file timed out.
		{"bug-hit-and-timeout", site, "-", "*/bug*.ptx", "-",
			map[string]string{"bug2.ptx": "timeout after 5m0s"}, firesNoFix},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			row := pairRow{Row: tt.name, Rule: rule, Kernel: kernel, Site: tt.site, FixSite: tt.fixSite, Bug: tt.bug, Fix: tt.fix}
			r, err := measureRow(context.Background(), dir, row, faulty(tt.faults), 2)
			if err != nil {
				t.Fatal(err)
			}
			if r.Outcome != tt.want {
				t.Errorf("outcome %s (%s), want %s", r.Outcome, r.Reason, tt.want)
			}
		})
	}
}

func TestLocate(t *testing.T) {
	tests := []struct {
		file, loc string
		want      []int
	}{
		{"bug.ptx", `re:^mul\.lo\.s32\s`, []int{12}},
		{"bug.ptx", `use:^mul\.lo\.s32 <- ^mov\.u32\s+%r\d+, %ctaid\.x; <- ^ld\.param\.u32`, []int{12}},
		// Both anchors must be met by distinct operands.
		{"bug.ptx", `use:^mul\.lo\.s32 <- ^ld\.param\.u32 <- ^ld\.param\.u32`, nil},
		{"bug.ptx", `use:^mul\.lo\.s32 <- ^mov\.u32\s+%r\d+, %ctaid\.y;`, nil},
		{"bug.ptx", `self:^add\.s64\s`, nil},
		{"bug.ptx", `re:^div\.s32\s || re:^cvt\.s64\.s32\s`, []int{13}},
		{"fix.ptx", `re:^mul\.wide\.s32\s`, []int{12}},
		// Source-line qualifiers pick one of two identical products.
		{"loc.ptx", `re:^mul\.lo\.s32\s`, []int{14, 16}},
		{"loc.ptx", `re:^mul\.lo\.s32\s @ kernel.py:8-12`, []int{14}},
		{"loc.ptx", `re:^mul\.lo\.s32\s @ helper.py:40`, []int{16}},
		{"loc.ptx", `re:^mul\.lo\.s32\s @ kernel.py:11-30,helper.py:1-39`, nil},
		{"loc.ptx", `re:^mul\.lo\.s32\s @ a/kernel.py:10`, nil},
		{"bug.ptx", `re:^mul\.lo\.s32\s @ kernel.py:1-99`, nil},
	}
	for _, tt := range tests {
		row := pairRow{Rule: "ptxhazard/index-overflow", Kernel: "^rows$", Site: tt.loc, FixSite: "-"}
		res, err := measureFile(filepath.Join("testdata/pairs", tt.file), row, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(res.Sites, tt.want) {
			t.Errorf("%s %s: sites %v, want %v", tt.file, tt.loc, res.Sites, tt.want)
		}
	}
}

func TestSelfLocator(t *testing.T) {
	src := `.version 8.0
.target sm_90
.address_size 64

.visible .entry loop(.param .u32 n)
{
	.reg .u32 %r<4>;
	.reg .pred %p<2>;
	ld.param.u32 %r1, [n];
	mov.u32 %r2, 0;
$L_top:
	add.s32 %r3, %r2, 1;
	add.s32 %r2, %r2, 1024;
	setp.lt.s32 %p1, %r2, %r1;
	@%p1 bra $L_top;
	ret;
}
`
	path := filepath.Join(t.TempDir(), "loop.ptx")
	if err := os.WriteFile(path, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}
	row := pairRow{Rule: "ptxhazard/loop-counter-wrap", Kernel: "^loop$", Site: `self:^add\.s32\s`, FixSite: "-"}
	res, err := measureFile(path, row, true)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{13}; !slices.Equal(res.Sites, want) {
		t.Errorf("sites %v, want %v", res.Sites, want)
	}
}

// TestPairsChild runs the pairs subcommand end to end, with each file
// measured in a child process.
func TestPairsChild(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		timeout string
		want    []string
	}{
		{"normal", "60s", []string{
			"quiet\tfires-on-bug-quiet-on-fix\t",
			"both\tfires-on-both\t",
			"nofix\tfires-on-bug-only-no-fix\t",
			"silent\tsilent\t",
			"missing\tunmeasured\t",
			"unlocated\tunmeasured\t",
			"nofixsite\tunmeasured\t",
			"# ptxparity pairs: 7 rows; denominator 7\n",
		}},
		// Every child is killed at once: nothing may count as fired,
		// quiet or silent.
		{"timeout", "1ns", []string{
			"quiet\tunmeasured\t",
			"both\tunmeasured\t",
			"nofix\tunmeasured\t",
			"silent\tunmeasured\t",
			"# unmeasured: 7/7\n",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out.tsv")
			detail := filepath.Join(t.TempDir(), "detail")
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			cmd := exec.CommandContext(ctx, exe, "pairs", "-manifest", "testdata/pairs/manifest.tsv",
				"-o", out, "-detail", detail, "-timeout", tt.timeout)
			cmd.Env = append(os.Environ(), "PTXPARITY_TEST_MAIN=1")
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			if err := cmd.Run(); err != nil {
				t.Fatalf("pairs: %v\n%s", err, stderr.String())
			}
			data, err := os.ReadFile(out)
			if err != nil {
				t.Fatal(err)
			}
			got := string(data)
			for _, w := range tt.want {
				if !strings.Contains(got, w) {
					t.Errorf("output lacks %q:\n%s", w, got)
				}
			}
			rows := 0
			for _, line := range strings.Split(strings.TrimSpace(got), "\n") {
				if !strings.HasPrefix(line, "#") {
					rows++
				}
			}
			if rows != 7 {
				t.Errorf("%d result rows, want 7:\n%s", rows, got)
			}
			if _, err := os.Stat(filepath.Join(detail, "rowquiet.json")); err != nil {
				t.Errorf("no evidence file: %v", err)
			}
		})
	}
}

func TestReadManifest(t *testing.T) {
	tests := []struct {
		name, body, wantErr string
	}{
		{"ok", "1\tptxhazard/index-overflow\t^k$\tre:^mul\t-\tb.ptx\t-\n", ""},
		{"dup", "1\tr\tk\tre:x\t-\tb\t-\n1\tr\tk\tre:x\t-\tb\t-\n", "listed twice"},
		{"fix-without-fixsite", "1\tr\tk\tre:x\t-\tb\tf\n", "no fix-site locator"},
		{"bad-locator", "1\tr\tk\tline:3\t-\tb\t-\n", "bad locator kind"},
		{"use-without-anchor", "1\tr\tk\tuse:^mul\t-\tb\t-\n", "no anchor"},
	}
	for _, tt := range tests {
		path := filepath.Join(t.TempDir(), "m.tsv")
		if err := os.WriteFile(path, []byte(tt.body), 0o666); err != nil {
			t.Fatal(err)
		}
		_, err := readManifest(path)
		switch {
		case tt.wantErr == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.wantErr)
		}
	}
}

func TestNormalizePTX(t *testing.T) {
	const base = `.global .align 1 .b8 _ZN69_INTERNAL_d833fc13_30_flash_fwd_cu_03a64549_29547674cuda3std3__45__cpo5beginE[1];
.global .align 1 .b8 _ZN4cuda3std3__471_GLOBAL__N__d833fc13_30_flash_fwd_cu_03a64549_29547676ignoreE[1];
	mul.lo.s32 %r3, %r1, %r2;
	.file	2 "/build/tree-aaaa/hopper/utils.h"
	.section	.debug_str
	{
.b8 95,73,78,84,69,82,78,65,76,95,100,56,51,51,102,99,49,51
	}
`
	tests := []struct {
		name string
		b    string
		same bool
	}{
		{"identical", base, true},
		{"cu-id", strings.ReplaceAll(base, "_cu_03a64549_2954767", "_cu_7f00b2c1_1104223"), true},
		{"tu-hash", strings.ReplaceAll(base, "d833fc13", "0badf00d"), true},
		{"file-dir", strings.Replace(base, "/build/tree-aaaa/", "/other/tree-bbbb/", 1), true},
		{"file-base", strings.Replace(base, "utils.h", "mask.h", 1), false},
		{"instruction", strings.Replace(base, "mul.lo.s32", "mul.wide.s32", 1), false},
		{"symbol-name", strings.Replace(base, "5beginE", "3endE", 1), false},
		{"debug-bytes", strings.Replace(base, "100,56,51", "48,52,53", 1), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := bytes.Equal(normalizePTX([]byte(base)), normalizePTX([]byte(tt.b)))
			if got != tt.same {
				t.Errorf("same = %v, want %v\nA: %s\nB: %s", got, tt.same, normalizePTX([]byte(base)), normalizePTX([]byte(tt.b)))
			}
		})
	}
}

// TestSamePTX checks that a row whose two sides differ only in nvcc's
// per-build ids reads as the same PTX, and a real fix does not.
func TestSamePTX(t *testing.T) {
	dir := t.TempDir()
	src, err := os.ReadFile("testdata/pairs/bug.ptx")
	if err != nil {
		t.Fatal(err)
	}
	ids := func(id string) []byte {
		return append(slices.Clone(src), "\n.global .align 1 .b8 _ZN69_INTERNAL_d833fc13_4rows_cu_"+id+"_1x[1];\n"...)
	}
	for name, b := range map[string][]byte{"a.ptx": ids("03a64549"), "b.ptx": ids("7f00b2c1")} {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o666); err != nil {
			t.Fatal(err)
		}
	}
	fix, err := os.ReadFile("testdata/pairs/fix.ptx")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "fix.ptx"), fix, 0o666); err != nil {
		t.Fatal(err)
	}
	const site = `use:^mul\.lo\.s32 <- ^mov\.u32\s+%r\d+, %ctaid\.x; <- ^ld\.param\.u32`
	tests := []struct {
		fix     string
		fixSite string
		same    bool
		outcome string
	}{
		{"b.ptx", `re:^mul\.lo\.s32\s`, true, firesBoth},
		{"fix.ptx", `re:^mul\.wide\.s32\s`, false, firesQuiet},
	}
	for _, tt := range tests {
		row := pairRow{Row: tt.fix, Rule: "ptxhazard/index-overflow", Kernel: "^rows$", Site: site, FixSite: tt.fixSite, Bug: "a.ptx", Fix: tt.fix}
		r, err := measureRow(context.Background(), dir, row, inProcess, 1)
		if err != nil {
			t.Fatal(err)
		}
		if r.Same != tt.same || r.Outcome != tt.outcome {
			t.Errorf("fix %s: same %v, outcome %s (%s); want same %v, outcome %s", tt.fix, r.Same, r.Outcome, r.Reason, tt.same, tt.outcome)
		}
	}
}
