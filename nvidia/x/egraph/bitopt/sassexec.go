package bitopt

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// checkLowering runs the SASS listing that p lowers to on the unit vectors
// and on pseudo-random inputs and reports the first input on which the
// listing's stores differ from p's outputs.
func checkLowering(p *Program) error {
	listing, err := p.SASS([2]string{}, nil)
	if err != nil {
		return fmt.Errorf("bitopt: lower program: %w", err)
	}
	words := max(p.Problem.Words, 1)
	for _, m := range p.Moves {
		words = max(words, m.A+1, m.B+1)
	}
	var inputs [][]uint32
	for x := range 32 * words {
		q := make([]uint32, words)
		q[x/32] = 1 << (x % 32)
		inputs = append(inputs, q)
	}
	r := rand.New(rand.NewPCG(1, 2))
	for range 256 {
		q := make([]uint32, words)
		for w := range q {
			q[w] = r.Uint32()
		}
		inputs = append(inputs, q)
	}
	for _, q := range inputs {
		got, err := execSASS(listing, q, len(p.Parts))
		if err != nil {
			return fmt.Errorf("bitopt: run lowered SASS: %w", err)
		}
		if want := p.Eval(q); !slices.Equal(got, want) {
			return fmt.Errorf("bitopt: lowered SASS on input %#08x stores %#08x, program computes %#08x", q, got, want)
		}
	}
	return nil
}

// execSASS runs, for one thread, a listing in the form [FormatSASSListing]
// writes: the address prologue, LDG.E of the input words, a body of LOP3.LUT,
// SHF, IADD3 and PRMT instructions, STG.E of nout output words, and EXIT.
// It implements those instructions from their definitions in the PTX ISA
// (prmt.b32, shf.l, shf.r, lop3.b32), not from [Move], and rejects any
// other instruction or form.
func execSASS(listing string, in []uint32, nout int) ([]uint32, error) {
	d, err := cudasass.Parse(strings.NewReader(listing))
	if err != nil {
		return nil, fmt.Errorf("parse listing: %w", err)
	}
	if len(d.Functions) == 0 {
		return nil, fmt.Errorf("listing has no function")
	}
	regs := map[string]uint32{}
	out := make([]uint32, nout)
	stored := make([]bool, nout)
	for _, ins := range d.Functions[0].Instructions {
		if ins.Predicate != "" {
			return nil, fmt.Errorf("%s: predicated instruction", ins.Raw)
		}
		ops := splitOperands(ins.Operands)
		val := func(i int) (uint32, error) {
			if i >= len(ops) {
				return 0, fmt.Errorf("%s: missing operand %d", ins.Raw, i)
			}
			o := ops[i]
			switch {
			case o == "RZ":
				return 0, nil
			case strings.HasPrefix(o, "0x"):
				v, err := strconv.ParseUint(o[2:], 16, 32)
				if err != nil {
					return 0, fmt.Errorf("%s: bad immediate %q", ins.Raw, o)
				}
				return uint32(v), nil
			}
			v, ok := regs[o]
			if !ok {
				return 0, fmt.Errorf("%s: read of unset register %s", ins.Raw, o)
			}
			return v, nil
		}
		args := func(n int) ([]uint32, error) {
			if len(ops) != n+1 {
				return nil, fmt.Errorf("%s: have %d operands, want %d", ins.Raw, len(ops), n+1)
			}
			v := make([]uint32, n)
			for i := range v {
				var err error
				if v[i], err = val(i + 1); err != nil {
					return nil, err
				}
			}
			return v, nil
		}
		var v []uint32
		var res uint32
		switch ins.Opcode {
		case "LDC", "LDC.64", "S2R", "ULDC.64", "IMAD.WIDE.U32":
			// Address setup; this executor models one thread at offset 0.
			continue
		case "EXIT":
			for k, ok := range stored {
				if !ok {
					return nil, fmt.Errorf("output %d not stored", k)
				}
			}
			return out, nil
		case "LDG.E":
			w, err := wordOffset(ins.Raw, ops, 1, "R2")
			if err != nil {
				return nil, err
			}
			if w >= len(in) {
				return nil, fmt.Errorf("%s: load of word %d, have %d", ins.Raw, w, len(in))
			}
			regs[ops[0]] = in[w]
			continue
		case "STG.E":
			w, err := wordOffset(ins.Raw, ops, 0, "R4")
			if err != nil {
				return nil, err
			}
			if w >= nout {
				return nil, fmt.Errorf("%s: store of word %d, want %d outputs", ins.Raw, w, nout)
			}
			if out[w], err = val(1); err != nil {
				return nil, err
			}
			stored[w] = true
			continue
		case "LOP3.LUT":
			if len(ops) != 6 || ops[5] != "!PT" {
				return nil, fmt.Errorf("%s: unsupported LOP3 form", ins.Raw)
			}
			ops = ops[:5]
			if v, err = args(4); err != nil {
				return nil, err
			}
			res = lop3(v[0], v[1], v[2], v[3])
		case "IADD3":
			if v, err = args(3); err != nil {
				return nil, err
			}
			res = v[0] + v[1] + v[2]
		case "PRMT":
			// PRMT d, a, sel, b: bytes of b:a.
			if v, err = args(3); err != nil {
				return nil, err
			}
			res = prmt(v[0], v[2], v[1])
		case "SHF.L.U32", "SHF.L.U32.HI", "SHF.R.U32", "SHF.R.U32.HI":
			// SHF.{L,R} d, lo, n, hi shifts the 64-bit hi:lo, the shift
			// clamped to 32, and keeps the low word or, with .HI, the high.
			if v, err = args(3); err != nil {
				return nil, err
			}
			x := uint64(v[2])<<32 | uint64(v[0])
			n := min(v[1], 32)
			if strings.HasPrefix(ins.Opcode, "SHF.L") {
				x <<= n
			} else {
				x >>= n
			}
			res = uint32(x)
			if strings.HasSuffix(ins.Opcode, ".HI") {
				res = uint32(x >> 32)
			}
		default:
			return nil, fmt.Errorf("%s: unsupported instruction", ins.Raw)
		}
		if ops[0] == "RZ" {
			return nil, fmt.Errorf("%s: write to RZ", ins.Raw)
		}
		regs[ops[0]] = res
	}
	return nil, fmt.Errorf("listing has no EXIT")
}

func splitOperands(s string) []string {
	var ops []string
	for o := range strings.SplitSeq(s, ",") {
		ops = append(ops, strings.TrimSuffix(strings.TrimSpace(o), ".reuse"))
	}
	return ops
}

// wordOffset returns the word index addressed by operand i of ops, of the
// form desc[UR4][base.64] or desc[UR4][base.64+0xN].
func wordOffset(raw string, ops []string, i int, base string) (int, error) {
	if i >= len(ops) {
		return 0, fmt.Errorf("%s: missing address operand", raw)
	}
	a, ok := strings.CutPrefix(ops[i], "desc[UR4]["+base+".64")
	if !ok {
		return 0, fmt.Errorf("%s: unsupported address %q", raw, ops[i])
	}
	a, ok = strings.CutSuffix(a, "]")
	if !ok {
		return 0, fmt.Errorf("%s: unsupported address %q", raw, ops[i])
	}
	if a == "" {
		return 0, nil
	}
	off, err := strconv.ParseUint(strings.TrimPrefix(a, "+0x"), 16, 32)
	if err != nil || !strings.HasPrefix(a, "+0x") || off%4 != 0 {
		return 0, fmt.Errorf("%s: unsupported address %q", raw, ops[i])
	}
	return int(off / 4), nil
}

// lop3 is lop3.b32 d, a, b, c, lut: bit i of d is bit (a_i<<2 | b_i<<1 | c_i)
// of lut, which is how the PTX ISA defines lut from 0xF0, 0xCC and 0xAA.
func lop3(a, b, c, lut uint32) uint32 {
	var d uint32
	for i := range 32 {
		k := a>>i&1<<2 | b>>i&1<<1 | c>>i&1
		d |= lut >> k & 1 << i
	}
	return d
}

// prmt is prmt.b32 d, a, b, sel in its default mode: nibble j of sel picks
// byte j of d from the bytes of b:a with its low 3 bits and, if its bit 3
// is set, fills the byte with the picked byte's sign bit instead.
func prmt(a, b, sel uint32) uint32 {
	bytes := [8]uint32{a & 0xff, a >> 8 & 0xff, a >> 16 & 0xff, a >> 24, b & 0xff, b >> 8 & 0xff, b >> 16 & 0xff, b >> 24}
	var d uint32
	for j := range 4 {
		s := sel >> (4 * j) & 0xf
		v := bytes[s&7]
		if s&8 != 0 {
			if v&0x80 != 0 {
				v = 0xff
			} else {
				v = 0
			}
		}
		d |= v << (8 * j)
	}
	return d
}
