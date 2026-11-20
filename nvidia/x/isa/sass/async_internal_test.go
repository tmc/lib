package sass

import "testing"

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
				if got := compare(r, base, wr, wq, false, 128, false); got != want {
					t.Errorf("read %d bytes at +%d, copy %d bytes at 0: %v, want %v", wr, c, wq, got, want)
				}
				// A guarded copy may not run in the reading thread, so
				// sharing bytes is not a proven race.
				if want == overlap {
					want = unproved
				}
				if got := compare(r, base, wr, wq, true, 128, false); got != want {
					t.Errorf("guarded: read %d bytes at +%d, copy %d bytes at 0: %v, want %v", wr, c, wq, got, want)
				}
			}
		}
	}
}

// TestCompareThreads checks compare's verdicts against every pair of
// threads, for addresses with a multiple of threadIdx.x on each side and
// a tile chosen by one bit of a uniform value. Apart must mean no pair of
// threads shares a byte (or no pair of different threads, with others);
// overlap must mean some thread shares a byte with its own copy.
func TestCompareThreads(t *testing.T) {
	const threads = 4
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
								rt, qt := int64(0), int64(0)
								if tile {
									rt, qt = v, m-v
								}
								for ti := int64(0); ti < threads; ti++ {
									for u := int64(0); u < threads; u++ {
										if share(a*ti+c+rt, b*u+qt, wr, wq) {
											any = true
											self = self || ti == u
											others = others || ti != u
										}
									}
								}
							}
							name := func() string {
								return "r=" + r.String() + " q=" + q.String()
							}
							switch compare(r, q, wr, wq, false, threads, false) {
							case apart:
								if any {
									t.Errorf("%s widths %d,%d: apart, but threads share a byte", name(), wr, wq)
								}
							case overlap:
								if !self {
									t.Errorf("%s widths %d,%d: overlap, but no thread shares a byte with itself", name(), wr, wq)
								}
							}
							switch compare(r, q, wr, wq, false, threads, true) {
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
