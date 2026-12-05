package ptxhazard

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestFA4Upstream checks two FlashAttention-4 barrier bugs on real
// compiler output: flash_attn/cute compiled to PTX for sm_100a with
// nvidia-cutlass-dsl 4.6.2, fake tensors and no GPU. Set PARITY_FA4 to the
// directory holding r4bug, r4fix, r6bug and r6fix.
//
// Issue 3197 (open): at 68bd095 some mbarriers are initialized by every
// lane of one warp. r4fix is 68bd095 with the issue's suggested
// elect_one patch, a local fix, not an upstream one. PR 3258 (open): at
// its base f9de835 the TMA-Q producer warp's tail drain leaves an
// arrive.expect_tx on pipeline_q's full barrier; r6fix is the PR head
// 4d8b5b8, which waits on the empty barrier instead.
func TestFA4Upstream(t *testing.T) {
	dir := os.Getenv("PARITY_FA4")
	if dir == "" {
		t.Skip("PARITY_FA4 not set")
	}
	for _, tt := range []struct {
		file, sha, rule string
		want            []string // source file:line of each finding of rule
	}{
		{"r4bug/FlashAttentionBackwardSm100.ptx", "172ef8e9b86f0b8b57e20b63c4cf37594811f5a94bcff1bcfc35d681b189233c", ruleInit,
			[]string{"flash_bwd_sm100.py:1630", "flash_bwd_sm100.py:1631", "flash_bwd_sm100.py:1632"}},
		{"r4fix/FlashAttentionBackwardSm100.ptx", "e2df6ea9d7b796d828ef1a520ac8dcbd1a3ced80902f61d1b73b2b95bb7b8e45", ruleInit, nil},
		{"r4bug/FlashAttentionMLAForward1CtaSm100.ptx", "86705b8132a8fd5a5eb34beab704586759bac7ea39974ca8e806de754bead2bf", ruleInit,
			[]string{"flash_fwd_mla_1cta_sm100.py:1238", "flash_fwd_mla_1cta_sm100.py:1240"}},
		{"r4fix/FlashAttentionMLAForward1CtaSm100.ptx", "a022edf0b286ea22ac708f6689ebd9e2484d9c3311bed154399cec6ac259807c", ruleInit, nil},
		{"r4bug/FlashAttentionMLAForwardSm100.ptx", "04e61962e971e171b8f3ef366fcc0d80095c86cb8a2064620e350782a967ec18", ruleInit,
			[]string{"flash_fwd_mla_sm100.py:982"}},
		{"r4fix/FlashAttentionMLAForwardSm100.ptx", "1af2551dd8d444516c8072fa0c68cb634449fca106788dacd741d75741dcd61d", ruleInit, nil},
	} {
		got := fa4Findings(t, dir, tt.file, tt.sha, tt.rule)
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: %s at %v, want %v", tt.file, tt.rule, got, tt.want)
		}
	}

	// The forward kernel has other dangling-expect-tx findings, the same
	// on both sides; only the drain at line 2120 must differ.
	const drain = "flash_fwd_sm100.py:2120"
	bug := fa4Findings(t, dir, "r6bug/FlashAttentionForwardSm100.ptx", "cb8d6973229003047b132678065a6b8ccb2030fb4a01f39b720e4a5e3532f75c", ruleExpect)
	fix := fa4Findings(t, dir, "r6fix/FlashAttentionForwardSm100.ptx", "7166ade9fd87c7620a07a06cabcfe49bc44e2fe97410165abd979d07164a1ab2", ruleExpect)
	if !slices.Contains(bug, drain) {
		t.Errorf("r6bug: %s at %v, want one at %s", ruleExpect, bug, drain)
	}
	if slices.Contains(fix, drain) {
		t.Errorf("r6fix: %s at %s, want none there", ruleExpect, drain)
	}
	if want := slices.DeleteFunc(slices.Clone(bug), func(s string) bool { return s == drain }); !slices.Equal(fix, want) {
		t.Errorf("r6fix: %s at %v, want %v", ruleExpect, fix, want)
	}
}

var (
	ptxFileDirective = regexp.MustCompile(`(?m)^\s*\.file\s+(\d+)\s+"([^"]+)"`)
	ptxLocDirective  = regexp.MustCompile(`^\s*\.loc\s+(\d+)\s+(\d+)`)
)

// fa4Findings checks the sha256 of dir/file and returns the sorted
// source locations, from the nearest preceding .loc, of its findings of
// rule.
func fa4Findings(t *testing.T, dir, file, sha, rule string) []string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join(dir, file))
	if err != nil {
		t.Fatal(err)
	}
	if sum := fmt.Sprintf("%x", sha256.Sum256(src)); sum != sha {
		t.Fatalf("%s: sha256 %s, want %s", file, sum, sha)
	}
	files := make(map[string]string)
	for _, m := range ptxFileDirective.FindAllStringSubmatch(string(src), -1) {
		files[m[1]] = path.Base(m[2])
	}
	lines := strings.Split(string(src), "\n")
	findings, err := CheckPTX(src)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, f := range findings {
		if f.Rule != rule {
			continue
		}
		loc := "?"
		for i := f.Line - 1; i >= 0; i-- {
			if m := ptxLocDirective.FindStringSubmatch(lines[i]); m != nil {
				loc = files[m[1]] + ":" + m[2]
				break
			}
		}
		got = append(got, loc)
	}
	slices.Sort(got)
	return got
}
