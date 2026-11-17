package main

import (
	"strings"
	"testing"
)

func TestEdits(t *testing.T) {
	src, err := attn.Source()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		edit func(string) (string, error)
		want []string // in the edited source, not in src
	}{
		{"mutant", mutant, []string{"acc / sum * (kvh * G + h == 0 ? 1.01f", "acc.x / sum * (kvh * G + h == 0 ? 1.01f"}},
		{"spin", func(s string) (string, error) { return spinControl(s, 20000) }, []string{"%%globaltimer", "< 20000ull"}},
		{"tail", func(s string) (string, error) { return tailControl(s, 20000) }, []string{name + "_body(q, k_cache", name + "_ticket, 1u", "< 20000ull"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.edit(src)
			if err != nil {
				t.Fatal(err)
			}
			for _, w := range tt.want {
				if !strings.Contains(got, w) || strings.Contains(src, w) {
					t.Errorf("edited source lacks %q, or the original has it", w)
				}
			}
			if _, err := tt.edit("// no kernel"); err == nil {
				t.Error("edit of a source without its target succeeded")
			}
		})
	}
}

func TestPlanCells(t *testing.T) {
	cells, err := plan("NVIDIA L4")
	if err != nil {
		t.Fatal(err)
	}
	gates := 0
	for _, c := range cells {
		if c.Gate {
			gates++
		}
		if c.Splits < 1 || c.Chunk*c.Splits < int(maxLen(c.Seqlens)) || c.WSBytes <= 0 || c.HWSplits < 1 {
			t.Errorf("%s: bad plan %+v", c.Name, c)
		}
	}
	if gates != 6 {
		t.Errorf("%d gate cells, want 6 (B=16 and B=64 at three contexts)", gates)
	}
}

func maxLen(s []int32) int32 {
	var m int32
	for _, n := range s {
		m = max(m, n)
	}
	return m
}
