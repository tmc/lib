package astedit

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/treesitter"
)

func TestUnifiedDiff(t *testing.T) {
	tests := []struct {
		name    string
		oldSrc  string
		newSrc  string
		wantSub []string
		empty   bool
	}{
		{
			name:   "identical",
			oldSrc: "a\nb\nc\n",
			newSrc: "a\nb\nc\n",
			empty:  true,
		},
		{
			name:    "single_line_replace",
			oldSrc:  "line1\nline2\nline3\n",
			newSrc:  "line1\nLINE2\nline3\n",
			wantSub: []string{"--- a/test.cu", "+++ b/test.cu", "@@ -1,3 +1,3 @@", "-line2", "+LINE2"},
		},
		{
			name:    "insert_at_end_no_newline",
			oldSrc:  "a\nb",
			newSrc:  "a\nb\nc",
			wantSub: []string{"+c", "No newline at end of file"},
		},
		{
			name:    "two_separate_hunks",
			oldSrc:  "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n",
			newSrc:  "ONE\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\nTWELVE\n",
			wantSub: []string{"-1\n", "+ONE\n", "-12\n", "+TWELVE\n"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := unifiedDiff("test.cu", []byte(tc.oldSrc), []byte(tc.newSrc))
			if tc.empty {
				if got != "" {
					t.Fatalf("got diff %q, want empty", got)
				}
				return
			}
			for _, sub := range tc.wantSub {
				if !strings.Contains(got, sub) {
					t.Errorf("diff missing %q:\n%s", sub, got)
				}
			}
		})
	}
}

func TestResolveLineRange(t *testing.T) {
	src := []byte("alpha\nbeta\ngamma\n")
	tests := []struct {
		name        string
		start, end  int
		expectedOld string
		wantSlice   string
		wantErr     error
	}{
		{
			name:        "without_trailing_newline",
			start:       2,
			end:         2,
			expectedOld: "beta",
			wantSlice:   "beta",
		},
		{
			name:        "with_trailing_newline",
			start:       2,
			end:         2,
			expectedOld: "beta\n",
			wantSlice:   "beta\n",
		},
		{
			name:        "multi_line",
			start:       1,
			end:         2,
			expectedOld: "alpha\nbeta",
			wantSlice:   "alpha\nbeta",
		},
		{
			name:        "anchor_mismatch",
			start:       2,
			end:         2,
			expectedOld: "wrong",
			wantErr:     ErrAnchorMismatch,
		},
		{
			name:        "out_of_bounds",
			start:       4,
			end:         4,
			expectedOld: "",
			wantErr:     errors.New("out of bounds"),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s, e, err := resolveLineRange(src, tc.start, tc.end, tc.expectedOld)
			if tc.wantErr != nil {
				if err == nil {
					t.Fatalf("expected error %v, got nil", tc.wantErr)
				}
				if errors.Is(tc.wantErr, ErrAnchorMismatch) && !errors.Is(err, ErrAnchorMismatch) {
					t.Errorf("err = %v, want ErrAnchorMismatch", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := string(src[s:e]); got != tc.wantSlice {
				t.Errorf("slice = %q, want %q", got, tc.wantSlice)
			}
		})
	}
}

func TestPointMath(t *testing.T) {
	src := []byte("abc\ndefg\nhi")
	if got := pointAt(src, 0); got != (treesitter.Point{Row: 0, Column: 0}) {
		t.Errorf("pointAt(0) = %v", got)
	}
	if got := pointAt(src, 4); got != (treesitter.Point{Row: 1, Column: 0}) {
		t.Errorf("pointAt(4) = %v", got)
	}
	if got := pointAt(src, 6); got != (treesitter.Point{Row: 1, Column: 2}) {
		t.Errorf("pointAt(6) = %v", got)
	}
	if got := advancePoint(treesitter.Point{Row: 1, Column: 2}, "xyz"); got != (treesitter.Point{Row: 1, Column: 5}) {
		t.Errorf("advancePoint single line = %v", got)
	}
	if got := advancePoint(treesitter.Point{Row: 1, Column: 2}, "x\nyz\nw"); got != (treesitter.Point{Row: 3, Column: 1}) {
		t.Errorf("advancePoint multi line = %v", got)
	}
}

func TestHasNewSyntaxErrors(t *testing.T) {
	e1 := SyntaxError{Kind: "ERROR", Snippet: "MACRO_A"}
	e2 := SyntaxError{Kind: "ERROR", Snippet: "broken("}

	if hasNewSyntaxErrors(nil, nil) {
		t.Error("no errors should not report new errors")
	}
	if !hasNewSyntaxErrors(nil, []SyntaxError{e2}) {
		t.Error("0 -> 1 error should report new errors")
	}
	if hasNewSyntaxErrors([]SyntaxError{e1}, []SyntaxError{e1}) {
		t.Error("unchanged pre-existing error should not report new errors")
	}
	if !hasNewSyntaxErrors([]SyntaxError{e1}, []SyntaxError{e2}) {
		t.Error("replaced error with different error should report new errors")
	}
	if hasNewSyntaxErrors([]SyntaxError{e1}, nil) {
		t.Error("fixing error should not report new errors")
	}
}
