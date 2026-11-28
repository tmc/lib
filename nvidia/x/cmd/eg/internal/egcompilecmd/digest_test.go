package egcompilecmd

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/digests.txt from egcompile's output")

// digestRuns is how many times TestOutputDigests runs each case. Output
// that depends on map order differs between runs in one process.
const digestRuns = 3

// A digestCase is one line of testdata/digests.txt:
//
//	facts | flags | result
//
// where result is sha256:<hex> of egcompile's output, or refused: <text>
// for a facts record egcompile must reject with an error containing text.
// A flag value with spaces is double-quoted.
type digestCase struct {
	facts  string
	flags  []string
	result string
}

func (c digestCase) String() string {
	var flags []string
	for _, f := range c.flags {
		if strings.Contains(f, " ") {
			f = `"` + f + `"`
		}
		flags = append(flags, f)
	}
	return c.facts + " | " + strings.Join(flags, " ") + " | " + c.result
}

// splitFlags splits s at spaces outside double quotes and drops the quotes.
func splitFlags(s string) []string {
	var flags []string
	for i, f := range strings.Split(s, `"`) {
		if i%2 == 1 {
			flags = append(flags, f)
		} else {
			flags = append(flags, strings.Fields(f)...)
		}
	}
	return flags
}

func readDigestCases(t *testing.T, path string) (header []string, cases []digestCase) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for i, line := range strings.Split(strings.TrimSuffix(string(data), "\n"), "\n") {
		if line == "" || strings.HasPrefix(line, "#") {
			if len(cases) == 0 {
				header = append(header, line)
			}
			continue
		}
		f := strings.Split(line, " | ")
		if len(f) != 3 {
			t.Fatalf("%s:%d: want facts | flags | result, have %q", path, i+1, line)
		}
		cases = append(cases, digestCase{facts: f[0], flags: splitFlags(f[1]), result: f[2]})
	}
	if len(cases) == 0 {
		t.Fatalf("%s: no cases", path)
	}
	return header, cases
}

// TestOutputDigests checks that egcompile writes byte-identical output for
// identical input: each case in testdata/digests.txt runs digestRuns times,
// every run must write the same bytes, and their digest must be the one
// recorded. After an intended change to the output, run
//
//	go test -run TestOutputDigests -update
//
// and review the digests that changed.
func TestOutputDigests(t *testing.T) {
	path := filepath.Join("testdata", "digests.txt")
	header, cases := readDigestCases(t, path)
	var seen map[string]bool
	if !*update && os.Getenv("EGCOMPILE_CHECK_KNOWN_DRIFT") == "1" {
		seen = make(map[string]bool)
	}
	for i, c := range cases {
		got, err := digestOutput(c)
		if seen != nil {
			name := strings.Join(append([]string{c.facts}, c.flags...), " ")
			if seen[name] {
				t.Errorf("duplicate digest case %q", name)
				continue
			}
			seen[name] = true
			known, listed := knownLegacyDigestDrift[name]
			if err := checkLegacyDigest(got, c.result, err, known, listed); err != nil {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c, err)
			continue
		}
		if *update {
			// -update records new digests and refusal messages; it must
			// not turn an expected digest into a refusal or back.
			if !sameKind(c.result, got) {
				t.Errorf("%s: have %s", c, got)
				continue
			}
			cases[i].result = got
			continue
		}
		if !resultMatches(c.result, got) {
			t.Errorf("%s:\nhave %s\nwant %s", strings.Join(append([]string{c.facts}, c.flags...), " "), got, c.result)
		}
	}
	if seen != nil {
		for name := range knownLegacyDigestDrift {
			if !seen[name] {
				t.Errorf("missing known digest case %q", name)
			}
		}
	}
	if *update {
		var b strings.Builder
		for _, l := range header {
			b.WriteString(l + "\n")
		}
		for _, c := range cases {
			b.WriteString(c.String() + "\n")
		}
		if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}

}

// digestOutput runs c digestRuns times and returns sha256:<hex> of the
// output, or refused: <message> if egcompile failed, with a multi-line
// message joined by "; ". It returns an error
// if the runs disagree or a failure wrote output.
func digestOutput(c digestCase) (string, error) {
	args := append([]string{"-facts", filepath.Join("testdata", c.facts)}, c.flags...)
	var first string
	for i := range digestRuns {
		var out, errBuf bytes.Buffer
		var result string
		switch code := run(args, &out, &errBuf); {
		case code == 0:
			result = fmt.Sprintf("sha256:%x", sha256.Sum256(out.Bytes()))
		case out.Len() > 0:
			return "", fmt.Errorf("exit %d with %d bytes of output", code, out.Len())
		default:
			// A refusal can name several facts, one per line; record it
			// on one line so digests.txt keeps one case per line.
			msg := strings.TrimSpace(strings.TrimPrefix(errBuf.String(), "egcompile: "))
			result = "refused: " + strings.Join(strings.Fields(strings.ReplaceAll(msg, "\n", "; ")), " ")
		}
		if i == 0 {
			first = result
		} else if result != first {
			return "", fmt.Errorf("run %d wrote %s, run 1 wrote %s", i+1, result, first)
		}
	}
	return first, nil
}

// resultMatches reports whether got is the recorded result want: the same
// digest, or a refusal whose message contains the recorded text.
func resultMatches(want, got string) bool {
	if text, ok := strings.CutPrefix(want, "refused: "); ok {
		msg, ok := strings.CutPrefix(got, "refused: ")
		return ok && strings.Contains(msg, text)
	}
	return got == want
}

// sameKind reports whether results a and b are both digests or both
// refusals.
func sameKind(a, b string) bool {
	return strings.HasPrefix(a, "refused: ") == strings.HasPrefix(b, "refused: ")
}

func TestSameKind(t *testing.T) {
	tests := []struct {
		a, b string
		want bool
	}{
		{"sha256:", "sha256:ab", true},
		{"refused: x", "refused: y", true},
		{"sha256:", "refused: x", false},
		{"refused: x", "sha256:ab", false},
	}
	for _, tt := range tests {
		if got := sameKind(tt.a, tt.b); got != tt.want {
			t.Errorf("sameKind(%q, %q) = %v, want %v", tt.a, tt.b, got, tt.want)
		}
	}
}

func TestSplitFlags(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"-format cuda", []string{"-format", "cuda"}},
		{`-device "NVIDIA H200" -m 1,64`, []string{"-device", "NVIDIA H200", "-m", "1,64"}},
	}
	for _, tt := range tests {
		if got := splitFlags(tt.in); !slices.Equal(got, tt.want) {
			t.Errorf("splitFlags(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestResultMatches(t *testing.T) {
	tests := []struct {
		want, got string
		ok        bool
	}{
		{"sha256:ab", "sha256:ab", true},
		{"sha256:ab", "sha256:cd", false},
		{"sha256:ab", "refused: sha256:ab", false},
		{"refused: softmax", "refused: layer 0: softmax expert scores", true},
		{"refused: softmax", "refused: layer 0: unknown activation", false},
		{"refused: softmax", "sha256:softmax", false},
	}
	for _, tt := range tests {
		if ok := resultMatches(tt.want, tt.got); ok != tt.ok {
			t.Errorf("resultMatches(%q, %q) = %v, want %v", tt.want, tt.got, ok, tt.ok)
		}
	}
}
