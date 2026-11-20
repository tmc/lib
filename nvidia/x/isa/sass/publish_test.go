package sass

import "testing"

// Use the same instruction model as parsed listings. The opcodes occur in
// checked-in SASS, but these synthetic sequences test the ordering rule,
// not the compiler's lowering of the planted CUDA fixture.
func TestCheckPublish(t *testing.T) {
	inst := func(op, operands, predicate string) Instruction {
		return Instruction{Opcode: op, Operands: operands, Predicate: predicate}
	}
	tid := inst("S2R", "R0, SR_TID.X", "")
	lane := inst("ISETP.EQ.U32.AND", "P0, PT, R0, RZ, PT", "")
	store := inst("STG.E", "[R2.64], R4", "")
	bar := inst("BAR.SYNC.DEFER_BLOCKING", "0x0", "")
	fence := inst("MEMBAR.ALL.GPU", "", "@P0")
	allFence := inst("MEMBAR.ALL.GPU", "", "")
	atomic := inst("REDG.E.ADD", "[R6.64], R4", "@P0")
	exit := inst("EXIT", "", "")
	tests := []struct {
		name     string
		sequence []Instruction
		block    [3]int
		issues   int
	}{
		{"no barrier", []Instruction{tid, lane, store, fence, atomic, exit}, [3]int{256, 1, 1}, 1},
		{"barrier after fence", []Instruction{tid, lane, store, fence, bar, atomic, exit}, [3]int{256, 1, 1}, 1},
		{"all threads fence before barrier", []Instruction{tid, lane, store, allFence, bar, atomic, exit}, [3]int{256, 1, 1}, 0},
		{"barrier before fence", []Instruction{tid, lane, store, bar, fence, atomic, exit}, [3]int{256, 1, 1}, 0},
		{"store after barrier", []Instruction{tid, lane, store, bar, store, fence, atomic, exit}, [3]int{256, 1, 1}, 1},
		{"no fence", []Instruction{tid, lane, store, atomic, exit}, [3]int{256, 1, 1}, 0},
		{"one thread", []Instruction{tid, lane, store, fence, atomic, exit}, [3]int{1, 1, 1}, 0},
		{"unknown block", []Instruction{tid, lane, store, fence, atomic, exit}, [3]int{}, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for i := range tt.sequence {
				tt.sequence[i].Address = uint64(i) * 16
			}
			got, err := CheckPublish(&Function{Name: "publish", Instructions: tt.sequence}, tt.block)
			if err != nil || len(got) != tt.issues {
				t.Fatalf("issues = %v, err = %v, want %d issues", got, err, tt.issues)
			}
		})
	}
}

func TestCheckPublishLeaderBranch(t *testing.T) {
	fn := &Function{Name: "publish", Labels: map[string]uint64{".L_end": 96}, Instructions: []Instruction{
		{Address: 0, Opcode: "S2R", Operands: "R0, SR_TID.X"},
		{Address: 16, Opcode: "ISETP.EQ.U32.AND", Operands: "P0, PT, R0, RZ, PT"},
		{Address: 32, Opcode: "STG.E", Operands: "[R2.64], R4"},
		{Address: 48, Predicate: "@!P0", Opcode: "BRA", Operands: ".L_end"},
		{Address: 64, Opcode: "MEMBAR.ALL.GPU"},
		{Address: 80, Opcode: "REDG.E.ADD", Operands: "[R6.64], R4"},
		{Address: 96, Opcode: "EXIT"},
	}}
	got, err := CheckPublish(fn, [3]int{64, 1, 1})
	if err != nil || len(got) != 1 || got[0].Address != 80 {
		t.Fatalf("issues = %v, err = %v, want leader atomic at 0x50", got, err)
	}
}
