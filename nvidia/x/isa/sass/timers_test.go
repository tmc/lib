package sass_test

import (
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func hoistListing(t *testing.T) *sass.Disassembly {
	t.Helper()
	data, err := os.ReadFile("testdata/timers/hoist.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(data))
	if err != nil {
		t.Fatal(err)
	}
	if d.Target != string(sass.SM121a) {
		t.Fatalf("target = %q, want %s", d.Target, sass.SM121a)
	}
	return d
}

func TestCheckTimers(t *testing.T) {
	d := hoistListing(t)
	type v = sass.TimerViolation
	tests := []struct {
		name   string
		reads  []uint64
		clock  int
		global int
		want   []v
	}{
		{
			// The end read follows the LDG with no wait on its scoreboard
			// (SB3); the LDC of out (SB2) is pending too.
			name: "load_bare", reads: []uint64{0x20, 0x80}, clock: 2,
			want: []v{
				{Kind: sass.StartReadBeforeWait, Read: 0x20, Producer: 0x10, Wait: 0x70, End: 0x80},
				{Kind: sass.EndReadBeforeWait, Read: 0x80, Producer: 0x50},
				{Kind: sass.EndReadBeforeWait, Read: 0x80, Producer: 0x70},
			},
		},
		{
			// __threadfence() puts a MEMBAR.SC.GPU between the LDG and the
			// end read, but no wait on the LDG's scoreboard (SB2).
			name: "load_fenced", reads: []uint64{0x20, 0xb0}, clock: 2,
			want: []v{
				{Kind: sass.StartReadBeforeWait, Read: 0x20, Producer: 0x10, Wait: 0x60, End: 0xb0},
				{Kind: sass.EndReadBeforeWait, Read: 0xb0, Producer: 0x60},
			},
		},
		{
			// The STG waits on the LDG before the end read, but the STG
			// itself is unfenced.
			name: "load_used", reads: []uint64{0x20, 0xa0}, clock: 2,
			want: []v{
				{Kind: sass.StartReadBeforeWait, Read: 0x20, Producer: 0x10, Wait: 0x70, End: 0xa0},
				{Kind: sass.StoreUnfenced, Read: 0xa0, Producer: 0x90},
			},
		},
		{
			name: "store_bare", reads: []uint64{0x20, 0x30, 0x90, 0xa0}, clock: 2, global: 2,
			want: []v{
				{Kind: sass.StartReadBeforeWait, Read: 0x30, Producer: 0x10, Wait: 0x80, End: 0x90},
				{Kind: sass.StoreUnfenced, Read: 0x90, Producer: 0x80},
			},
		},
		{
			// MEMBAR.SC.GPU at 0x90 fences the store.
			name: "store_fenced", reads: []uint64{0x20, 0x30, 0xd0, 0xe0}, clock: 2, global: 2,
			want: []v{
				{Kind: sass.StartReadBeforeWait, Read: 0x30, Producer: 0x10, Wait: 0x80, End: 0xd0},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fn := d.Function(tt.name)
			if fn == nil {
				t.Fatalf("no function %s", tt.name)
			}
			r := sass.CheckTimers(fn, sass.SM121a)
			if !r.Checked() {
				t.Fatalf("unchecked: %s", r.Unchecked)
			}
			if !slices.Equal(r.Reads, tt.reads) || r.ClockReads != tt.clock || r.GlobalTimerReads != tt.global {
				t.Errorf("reads = %#x (clock %d, globaltimer %d), want %#x (%d, %d)", r.Reads, r.ClockReads, r.GlobalTimerReads, tt.reads, tt.clock, tt.global)
			}
			if !slices.Equal(r.Violations, tt.want) {
				t.Errorf("violations:\n got %+v\nwant %+v", r.Violations, tt.want)
			}
		})
	}
}

func kinds(r sass.TimerReport) []sass.TimerKind {
	var k []sass.TimerKind
	for _, v := range r.Violations {
		if !slices.Contains(k, v.Kind) {
			k = append(k, v.Kind)
		}
	}
	return k
}

// TestCheckTimersMutants changes the one fact each kind rests on and
// requires the verdict to flip.
func TestCheckTimersMutants(t *testing.T) {
	t.Run("membar-removed", func(t *testing.T) {
		fn := hoistListing(t).Function("store_fenced")
		if slices.Contains(kinds(sass.CheckTimers(fn, sass.SM121a)), sass.StoreUnfenced) {
			t.Fatal("store_fenced reports store_unfenced before the mutation")
		}
		i := slices.IndexFunc(fn.Instructions, func(in sass.Instruction) bool { return in.Opcode == "MEMBAR.SC.GPU" })
		if i < 0 {
			t.Fatal("no MEMBAR.SC.GPU in store_fenced")
		}
		fn.Instructions = slices.Delete(fn.Instructions, i, i+1)
		if !slices.Contains(kinds(sass.CheckTimers(fn, sass.SM121a)), sass.StoreUnfenced) {
			t.Error("store_fenced without its MEMBAR does not report store_unfenced")
		}
	})
	t.Run("end-read-waits", func(t *testing.T) {
		fn := hoistListing(t).Function("load_bare")
		i := slices.IndexFunc(fn.Instructions, func(in sass.Instruction) bool { return in.Address == 0x80 })
		c, err := sass.DecodeControl(fn.Instructions[i].Encoding, sass.SM121a)
		if err != nil {
			t.Fatal(err)
		}
		c.WaitMask |= 1 << 3 // the LDG's scoreboard
		e, err := sass.EncodeControl(fn.Instructions[i].Encoding, c, sass.SM121a)
		if err != nil {
			t.Fatal(err)
		}
		fn.Instructions[i].Encoding = e
		want := []sass.TimerViolation{
			{Kind: sass.StartReadBeforeWait, Read: 0x20, Producer: 0x10, Wait: 0x70, End: 0x80},
			{Kind: sass.EndReadBeforeWait, Read: 0x80, Producer: 0x50}, // the LDC on SB2, still unwaited
		}
		if got := sass.CheckTimers(fn, sass.SM121a).Violations; !slices.Equal(got, want) {
			t.Errorf("end read waiting on SB3:\n got %+v\nwant %+v", got, want)
		}
	})
	t.Run("no-encodings", func(t *testing.T) {
		fn := hoistListing(t).Function("load_bare")
		for i := range fn.Instructions {
			fn.Instructions[i].Encoding = sass.Encoding{}
		}
		r := sass.CheckTimers(fn, sass.SM121a)
		if r.Checked() || r.Unchecked == "" || r.Violations != nil {
			t.Errorf("listing without encodings: checked=%v unchecked=%q violations=%v", r.Checked(), r.Unchecked, r.Violations)
		}
	})
	t.Run("other-arch", func(t *testing.T) {
		r := sass.CheckTimers(hoistListing(t).Function("load_bare"), "sm_90a")
		if r.Checked() {
			t.Error("sm_90a control codes checked")
		}
	})
}

func TestCheckTimersNoReads(t *testing.T) {
	fn := &sass.Function{Name: "k", Instructions: []sass.Instruction{{Opcode: "EXIT"}}}
	r := sass.CheckTimers(fn, sass.SM121a)
	if r.Checked() || len(r.Reads) != 0 || r.Unchecked != "" {
		t.Errorf("function without timer reads: %+v", r)
	}
}
