package prefetchprobe

import (
	"strings"
	"testing"
)

const (
	testL2  = 24 << 20
	testSMs = 48
)

// TestPlan checks the plan against itself: every sample has one name, every
// control and null is a sample of the plan, every region fits its buffer,
// and an arm that makes persisting lines says what it needs and resets
// them before it ends.
func TestPlan(t *testing.T) {
	arms, err := Plan(testL2, testSMs)
	if err != nil {
		t.Fatal(err)
	}
	buf, err := Buffers(testL2, testSMs)
	if err != nil {
		t.Fatal(err)
	}
	emits := make(map[string]Emit)
	names := make(map[string]bool)
	for _, a := range arms {
		if names[a.Name] {
			t.Errorf("arm %s appears twice", a.Name)
		}
		names[a.Name] = true
		persists, hinted := false, false
		for _, st := range a.Steps {
			if st.Reset {
				persists = false
				continue
			}
			if st.Spell != "" {
				hinted = true
			}
			op := st.Op
			for _, r := range []Region{op.A, op.B, op.P} {
				if r.Off+r.Tiles > buf[r.Buf] {
					t.Errorf("arm %s: region %+v exceeds its buffer of %d tiles", a.Name, r, buf[r.Buf])
				}
			}
			if op.AHint == EvictLast || op.BHint == EvictLast || op.Mode == MarkEvictLast {
				persists = true
			}
			if op.AHint != NoHint || op.BHint != NoHint || op.Mode == BulkPrefetch || op.Mode == LinePrefetch || op.Mode == MarkEvictLast {
				hinted = true
			}
			for _, e := range st.Emit {
				if _, dup := emits[e.Arm]; dup {
					t.Errorf("sample %s appears twice", e.Arm)
				}
				emits[e.Arm] = e
			}
		}
		if persists {
			t.Errorf("arm %s leaves persisting lines behind", a.Name)
		}
		if hinted != (len(a.Needs) > 0) {
			t.Errorf("arm %s: uses optional instructions = %v, Needs = %v", a.Name, hinted, a.Needs)
		}
	}
	for _, e := range emits {
		if e.Control == "" {
			continue
		}
		for _, ref := range []string{e.Control, e.Null, e.NullOf} {
			if _, ok := emits[ref]; ref != "" && !ok {
				t.Errorf("sample %s refers to %s, which the plan does not produce", e.Arm, ref)
			}
		}
		if !emits[e.Null].IsNull {
			t.Errorf("sample %s: null %s is not marked as one", e.Arm, e.Null)
		}
		if len(emits[e.Null].Control) > 0 && e.NullOf == "" && !e.IsNull && emits[e.Null].Control != e.Control {
			t.Errorf("sample %s: null %s repeats %s, not the control %s", e.Arm, e.Null, emits[e.Null].Control, e.Control)
		}
	}
	for _, want := range []string{"a.cold/1.5MiB", "a.warm/96MiB", "b.bulk/cpu/24MiB", "e.wrong/mem/12MiB", "b.copy/cpu/6MiB", "t.none/cpu/3MiB",
		"c.ahead.warm/12MiB/work8", "d.stay.last-first/48MiB", "d.last-reset-disturbed",
		"d.spell-stay.ldcs", "d.code.first/4096", "d.code.second-pass/512"} {
		if _, ok := emits[want]; !ok {
			t.Errorf("plan has no sample %s", want)
		}
	}
	t.Logf("%d arms, %d samples per round", len(arms), len(emits))
}

func TestBuffers(t *testing.T) {
	for _, tt := range []struct {
		name    string
		l2, sms int
		wantErr string
	}{
		{"GB10", testL2, testSMs, ""},
		{"no blocks", testL2, 0, "0 blocks"},
		{"small L2", 4 << 20, 48, "under 16 tiles"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			buf, err := Buffers(tt.l2, tt.sms)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := buf["D"] * tt.sms * Tile; got != 8*tt.l2 {
				t.Errorf("D is %d bytes, want 8 L2 = %d", got, 8*tt.l2)
			}
			if got := buf["M"] * tt.sms * Tile; got != tt.l2/8 {
				t.Errorf("M is %d bytes, want L2/8 = %d", got, tt.l2/8)
			}
		})
	}
}

// TestSum checks Sum against the kernel's arithmetic written out thread
// by thread and block by block.
func TestSum(t *testing.T) {
	const sms = 3
	for _, tt := range []struct {
		r    Region
		work int
	}{
		{Region{Buf: "W", Tiles: 1}, 1},
		{Region{Buf: "W", Tiles: 2}, 8},
		{Region{Buf: "K", Tiles: 2, Off: 6}, 3},
		{Region{}, 1},
	} {
		seed := Seed(tt.r.Buf)
		var want uint32
		for blk := range sms {
			for tile := range tt.r.Tiles {
				first := ((tt.r.Off*sms + blk*tt.r.Tiles + tile) * Tile) / 4 // word index of the tile in the buffer
				for tid := range consumers {
					var v uint32
					for p := 1; p <= tt.work; p++ {
						for k := tid; k < Tile/4; k += 256 {
							v += (uint32(first+k)*2654435761 + seed) * uint32(p)
						}
					}
					want += v
				}
			}
		}
		if got := Sum(seed, tt.r, sms, tt.work); got != want {
			t.Errorf("Sum(%+v, work %d) = %#x, want %#x", tt.r, tt.work, got, want)
		}
	}
}

func TestDefines(t *testing.T) {
	all := make(map[string]bool)
	for _, f := range Features {
		all[f.Name] = true
	}
	if got := len(Defines(all)); got != 4 {
		t.Errorf("all features give %d defines, want 4", got)
	}
	if got := Defines(map[string]bool{"bulk-copy": true}); len(got) != 0 {
		t.Errorf("bulk copy alone gives defines %v, want none", got)
	}
	for i, f := range Features {
		if f.ID != i {
			t.Errorf("feature %s has ID %d at index %d", f.Name, f.ID, i)
		}
	}
}

// TestCodeSource checks that the code kernel's source has one statement
// per requested statement and that its model is deterministic.
func TestCodeSource(t *testing.T) {
	for _, n := range []int{1, 7, 512} {
		src := CodeSource(n)
		if got := strings.Count(src, ">> "); got != n {
			t.Errorf("CodeSource(%d) has %d statements", n, got)
		}
		if CodeState(n, 5, 3) != CodeState(n, 5, 3) || CodeState(n, 5, 3) == CodeState(n, 5, 4) {
			t.Errorf("CodeState(%d) does not depend on the block alone", n)
		}
	}
}

func TestSpellSource(t *testing.T) {
	seen := make(map[string]bool)
	for _, s := range Spellings {
		if seen[s.Name] {
			t.Errorf("spelling %s appears twice", s.Name)
		}
		seen[s.Name] = true
		src := SpellSource(s)
		if strings.Contains(src, "#if 1") != s.Wide {
			t.Errorf("spelling %s: wide loop = %v, want %v", s.Name, !s.Wide, s.Wide)
		}
		if !strings.Contains(src, s.Load) {
			t.Errorf("spelling %s: source lacks its load", s.Name)
		}
		if got, want := strings.Contains(src, "if (1) asm"), strings.HasPrefix(s.Name, "policy-"); got != want {
			t.Errorf("spelling %s: makes a policy = %v, want %v", s.Name, got, want)
		}
		if got := strings.Contains(src, "__restrict__"); got != s.Restrict {
			t.Errorf("spelling %s: restrict = %v, want %v", s.Name, got, s.Restrict)
		}
	}
	if got, want := SumAll(7, Region{Buf: "W", Tiles: 1}, 1), uint32(0); got == want {
		t.Errorf("SumAll of a tile is zero")
	}
}
