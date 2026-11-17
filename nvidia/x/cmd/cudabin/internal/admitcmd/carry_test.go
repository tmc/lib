package admitcmd

import (
	"slices"
	"testing"
)

func TestChangedLines(t *testing.T) {
	diff := `diff --git a/m.go b/m.go
index 1..2 100644
--- a/m.go
+++ b/m.go
@@ -1,3 +1,3 @@
 package m
-func A() int { return 1 }
+func A() int { return 2 }
diff --git a/n.go b/n.go
--- /dev/null
+++ b/n.go
@@ -0,0 +1 @@
+package m
`
	want := []string{"m.go: -func A() int { return 1 }", "m.go: +func A() int { return 2 }", "n.go: +package m"}
	if got := changedLines([]byte(diff)); !slices.Equal(got, want) {
		t.Errorf("changedLines = %q, want %q", got, want)
	}
}

func TestMissing(t *testing.T) {
	tests := []struct {
		a, b, want []string
	}{
		{[]string{"x", "y"}, []string{"y"}, []string{"x"}},
		{[]string{"x", "x"}, []string{"x"}, []string{"x"}},
		{[]string{"x"}, []string{"x", "x"}, nil},
		{nil, []string{"x"}, nil},
	}
	for _, tt := range tests {
		if got := missing(tt.a, tt.b); !slices.Equal(got, tt.want) {
			t.Errorf("missing(%q, %q) = %q, want %q", tt.a, tt.b, got, tt.want)
		}
	}
}

func TestMatchCarry(t *testing.T) {
	c := func(hash, subject, id string, lines ...string) *commit {
		return &commit{hash: hash, subject: subject, patchID: id, lines: lines}
	}
	measured := []*commit{
		c("m1", "a: one", "p1", "+1"),
		c("m2", "a: two", "p2", "+2", "-2"),
		c("m3", "a: three", "p3", "+3"),
		c("m4", "a: one", "p4", "+4"),
	}
	landed := []*commit{
		c("l2", "a: two, reworded", "p2", "+2", "-2"),
		c("l1", "a: one", "p9", "+1", "+extra"),
		c("l5", "a: five", "p5", "+5"),
	}
	got := matchCarry(measured, landed)
	type row struct {
		landed       string
		exact        bool
		onlyM, onlyL []string
	}
	want := []row{
		{"l1", false, nil, []string{"+extra"}},
		{"l2", true, nil, nil},
		{"", false, nil, nil},
		{"", false, nil, nil}, // l1 is already taken by m1
	}
	for i, p := range got {
		var r row
		if p.landed != nil {
			r.landed = p.landed.hash
		}
		r.exact, r.onlyM, r.onlyL = p.exact, p.onlyMeasured, p.onlyLanded
		w := want[i]
		if r.landed != w.landed || r.exact != w.exact || !slices.Equal(r.onlyM, w.onlyM) || !slices.Equal(r.onlyL, w.onlyL) {
			t.Errorf("%s: %+v, want %+v", p.measured.hash, r, w)
		}
	}
}
