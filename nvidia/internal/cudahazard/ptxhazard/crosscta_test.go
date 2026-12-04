package ptxhazard

import (
	"os"
	"strings"
	"testing"
)

// TestCrossCTALitmus checks cross-cta against nvcc's PTX for
// testdata/litmus/litmus.cu, compiled with
//
//	nvcc -ptx -arch=$arch -lineinfo -o litmus.$arch.ptx litmus.cu
//
// by CUDA 13.4, with the source path in .file trimmed. Each racy kernel
// has a fixed twin; the twin of shift_racy is fixed by a cooperative
// grid.sync(), and shift_sync_after has a grid.sync() that does not
// separate its race.
func TestCrossCTALitmus(t *testing.T) {
	want := map[string]string{
		"shift_racy":       "load at line %d by the CTA at %ctaid.x-1",
		"shift_gridsync":   "",
		"shift_sync_after": "load at line %d by the CTA at %ctaid.x-1",
		"tile_overlap":     "its own writes by the CTA at %ctaid.x+1",
		"tile_disjoint":    "",
		"tile_blockdim":    "",
		"splitk_racy":      "its own writes by the CTA at %ctaid.z+1",
		"splitk_fixed":     "",
		"cta0_only":        "",
		"all_ctas":         "its own writes by the CTA at %ctaid.x+1",
	}
	for _, arch := range []string{"sm_90a", "sm_121a"} {
		t.Run(arch, func(t *testing.T) {
			src, err := os.ReadFile("testdata/litmus/litmus." + arch + ".ptx")
			if err != nil {
				t.Fatal(err)
			}
			findings, err := CheckPTX(src)
			if err != nil {
				t.Fatal(err)
			}
			got := map[string][]PTXFinding{}
			for _, f := range findings {
				if f.Rule == ruleCrossCTA {
					got[f.Function] = append(got[f.Function], f)
				}
			}
			for fn, msg := range want {
				fs := got[fn]
				if msg == "" {
					if len(fs) != 0 {
						t.Errorf("%s: got %d findings, want none: %+v", fn, len(fs), fs)
					}
					continue
				}
				if len(fs) != 1 {
					t.Errorf("%s: got %d findings, want 1: %+v", fn, len(fs), fs)
					continue
				}
				if text, _, _ := strings.Cut(msg, "%d"); !strings.Contains(fs[0].Message, text) ||
					!strings.Contains(fs[0].Message, msg[strings.Index(msg, "by the CTA"):]) {
					t.Errorf("%s: message %q, want %q", fn, fs[0].Message, msg)
				}
			}
			for fn := range got {
				if _, ok := want[fn]; !ok {
					t.Errorf("unexpected function %s with findings %+v", fn, got[fn])
				}
			}
		})
	}
}

func TestPairStats(t *testing.T) {
	src, err := os.ReadFile("testdata/litmus/litmus.sm_90a.ptx")
	if err != nil {
		t.Fatal(err)
	}
	st, err := CheckPairs(src)
	if err != nil {
		t.Fatal(err)
	}
	if st.Overlap != 5 || st.Synced == 0 || st.Disjoint == 0 {
		t.Errorf("CheckPairs = %+v, want 5 overlaps and some synced and disjoint pairs", st)
	}
	if st.Pairs != st.Synced+st.Bases+st.Disjoint+st.Overlap+st.Undecided+st.Nonaffine+st.Benign {
		t.Errorf("CheckPairs = %+v: classes do not partition the pairs", st)
	}
}

func TestTidSet(t *testing.T) {
	type term struct{ c, n int64 }
	tests := []struct {
		name  string
		terms []term
		lo    int64
		hi    int64
		in    []int64
		out   []int64
	}{
		{"one", []term{{4, 128}}, 0, 508, []int64{0, 4, 508}, []int64{1, 512}},
		{"difference", []term{{4, 128}, {-4, 128}}, -508, 508, []int64{-508, 0, 4}, []int64{2, 512}},
		{"linearized", []term{{1, 32}, {32, 4}}, 0, 127, []int64{0, 31, 32, 127}, []int64{128, -1}},
		{"gaps", []term{{1, 4}, {1000, 3}}, 0, 2003, []int64{0, 3, 1000, 2003}, []int64{4, 999}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, ok := tidSet(func(yield func(c, n int64) bool) {
				for _, x := range tt.terms {
					if !yield(x.c, x.n) {
						return
					}
				}
			})
			if !ok {
				t.Fatal("tidSet failed")
			}
			if s.lo != tt.lo || s.hi != tt.hi {
				t.Errorf("range [%d, %d], want [%d, %d]", s.lo, s.hi, tt.lo, tt.hi)
			}
			for _, v := range tt.in {
				if !s.hits(v, v) {
					t.Errorf("%d not in set", v)
				}
			}
			for _, v := range tt.out {
				if s.hits(v, v) {
					t.Errorf("%d in set", v)
				}
			}
		})
	}
}
