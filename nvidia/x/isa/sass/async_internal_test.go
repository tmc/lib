package sass

import (
	"fmt"
	"testing"
)

// share reports whether a read of wr bytes at r and a copy of wq bytes at
// q have a byte in common, by listing the bytes.
func share(r, q int64, wr, wq int) bool {
	for i := r; i < r+int64(wr); i++ {
		if q <= i && i < q+int64(wq) {
			return true
		}
	}
	return false
}

var widths = []int{1, 2, 4, 8, 16}

// TestCompareConstantOffsets checks compare against byte sets for every
// pair of widths and every offset between them, in both orders: a read
// narrower than the copy and wider than it. With one base, every atom
// cancels and the answer is exact.
func TestCompareConstantOffsets(t *testing.T) {
	base := symAtom("c[0x0][0x210]", true)
	for _, wr := range widths {
		for _, wq := range widths {
			for c := int64(-40); c <= 40; c++ {
				r := symAdd(base, symConst(c))
				want := apart
				if share(c, 0, wr, wq) {
					want = overlap
				}
				if got := compare(r, base, wr, wq, false, tidRange{0, 127}, tidRange{0, 127}, false); got != want {
					t.Errorf("read %d bytes at +%d, copy %d bytes at 0: %v, want %v", wr, c, wq, got, want)
				}
				// A guarded copy may not run in the reading thread, so
				// sharing bytes is not a proven race.
				if want == overlap {
					want = unproved
				}
				if got := compare(r, base, wr, wq, true, tidRange{0, 127}, tidRange{0, 127}, false); got != want {
					t.Errorf("guarded: read %d bytes at +%d, copy %d bytes at 0: %v, want %v", wr, c, wq, got, want)
				}
			}
		}
	}
}

// TestCompareThreads checks compare's verdicts against every pair of
// threads, for addresses with a multiple of threadIdx.x on each side and
// a tile chosen by one bit of a uniform value, with the reading and the
// copying threads drawn from ranges of tid that may differ. Apart must
// mean no pair of threads shares a byte (or no pair of different threads,
// with others); overlap must mean some thread shares a byte with its own
// copy.
func TestCompareThreads(t *testing.T) {
	ranges := []tidRange{{0, 3}, {0, 0}, {1, 1}, {2, 3}, {0, 1}, {3, 3}}
	for _, rt := range ranges {
		for _, qt := range ranges {
			compareThreads(t, rt, qt)
		}
	}
}

func compareThreads(t *testing.T, rt, qt tidRange) {
	base := symAtom("c[0x0][0x210]", true)
	tid := symAtom("tid", false)
	stage := symAtom("phi@1:UR4", true)
	const m = 0x40
	bit := symAnd(stage, m)         // stage & m: 0 or m
	other := symLUT(stage, m, 0x0c) // ^stage & m: m or 0
	coefs := []int64{0, 1, 4, 8, 16, -16}
	for _, wr := range widths {
		for _, wq := range widths {
			for _, a := range coefs {
				for _, b := range coefs {
					for c := int64(-48); c <= 48; c += 4 {
						for _, tile := range []bool{false, true} {
							r := symAdd(base, symAdd(symScale(tid, a), symConst(c)))
							q := symAdd(base, symScale(tid, b))
							if tile {
								r, q = symAdd(r, bit), symAdd(q, other)
							}
							var any, self, others bool
							for v := int64(0); v <= m; v += m {
								rv, qv := int64(0), int64(0)
								if tile {
									rv, qv = v, m-v
								}
								for ti := rt.lo; ti <= rt.hi; ti++ {
									for u := qt.lo; u <= qt.hi; u++ {
										if share(a*ti+c+rv, b*u+qv, wr, wq) {
											any = true
											self = self || ti == u
											others = others || ti != u
										}
									}
								}
							}
							name := func() string {
								return fmt.Sprintf("r=%v in %v q=%v in %v", r, rt, q, qt)
							}
							switch compare(r, q, wr, wq, false, rt, qt, false) {
							case apart:
								if any {
									t.Errorf("%s widths %d,%d: apart, but threads share a byte", name(), wr, wq)
								}
							case overlap:
								if !self {
									t.Errorf("%s widths %d,%d: overlap, but no thread shares a byte with itself", name(), wr, wq)
								}
							}
							switch compare(r, q, wr, wq, false, rt, qt, true) {
							case apart:
								if others {
									t.Errorf("%s widths %d,%d: apart from other threads, but two threads share a byte", name(), wr, wq)
								}
							case overlap:
								t.Errorf("%s widths %d,%d: overlap reported for other threads only", name(), wr, wq)
							}
						}
					}
				}
			}
		}
	}
}

// LOP3 with table 0xf8 computes a | (b & c). The masked fields
// need not come from the same expression.
func TestDisjointMaskedOr(t *testing.T) {
	for _, tt := range []struct {
		left, right uint32
	}{
		{1, 0x7c}, {0x60, 0x1f}, {0x55555555, 0xaaaaaaaa}, {0x80000000, 0x7fffffff},
	} {
		s := newAsyncState()
		s.step(Instruction{Opcode: "S2R", Operands: "R0, SR_TID.X"})
		s.step(Instruction{Opcode: "IADD", Operands: "R1, R0, -0x80"})
		s.step(Instruction{Opcode: "LOP3.LUT", Operands: fmt.Sprintf("R7, R1, %#x, RZ, 0xc0, !PT", tt.left)})
		inst := Instruction{Opcode: "LOP3.LUT", Operands: fmt.Sprintf("R8, R7.reuse, %#x, R0, 0xf8, !PT", tt.right)}
		s.step(inst)
		value := s.operand("R8")
		for tid := range int64(1024) {
			a := uint32(tid-128) & tt.left
			want := evalLOP3(a, tt.right, uint32(tid), 0xf8)
			if got, ok := evalTidMasked(value, tid); !ok || uint32(got) != want {
				t.Errorf("masks %#x, %#x, tid %d: got %s = %#x (known %t), want %#x", tt.left, tt.right, tid, value.String(), got, ok, want)
				break
			}
		}
	}
}

func TestMaskedOrUnknown(t *testing.T) {
	s := newAsyncState()
	s.step(Instruction{Opcode: "S2R", Operands: "R0, SR_TID.X"})
	s.step(Instruction{Opcode: "LOP3.LUT", Operands: "R7, R0, 0x1, RZ, 0xc0, !PT"})
	s.step(Instruction{Opcode: "IADD", Operands: "R2, R7, 0x2"})
	s.step(Instruction{Opcode: "IADD", Operands: "R3, R7, R7"})
	for _, args := range []string{
		"R7, 0x1, R0, 0xf8, !PT",
		"R7, 0x2, R0, 0xea, !PT",
		"R7, R4, R0, 0xf8, !PT",
		"R7, 0x2, R0, 0xf8, P1",
		"R7, 0x2, -R0, 0xf8, !PT",
		"R7, 0x2, R0.H0, 0xf8, !PT",
		"R7, 0x2, 0x2, 0xf8, !PT",
		"R0, 0x2, R0, 0xf8, !PT",
		"R2, 0x2, R0, 0xf8, !PT",
		"R3, 0x2, R0, 0xf8, !PT",
	} {
		s.step(Instruction{Opcode: "LOP3.LUT", Operands: "R8, " + args})
		if got := s.operand("R8"); !got.unknown {
			t.Errorf("LOP3.LUT R8, %s: got %s, want unknown", args, got.String())
		}
	}
}
