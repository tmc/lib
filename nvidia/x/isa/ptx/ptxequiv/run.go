package ptxequiv

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

// Run executes one thread on concrete values. It implements equiv.Runner.
// It is written independently of the symbolic semantics so that replaying
// a counterexample also cross-checks the translator; it supports the same
// instructions, but only round-to-nearest-even floating point.
func (k *Kernel) Run(th *equiv.ConcreteThread, load func(addr uint64, n int) uint64, maxSteps int) ([]equiv.Event, error) {
	if len(th.Params) != len(k.params) {
		return nil, fmt.Errorf("%s has %d parameters, got %d", k.name, len(k.params), len(th.Params))
	}
	r := &runner{k: k, th: th, load: load, regs: make(map[string]uint64), preds: make(map[string]bool)}
	for pc, steps := 0, 0; pc < len(k.insts); steps++ {
		if steps >= maxSteps {
			return r.evs, fmt.Errorf("thread did not finish in %d steps", maxSteps)
		}
		in := &k.insts[pc]
		pc++
		if in.pred != "" {
			p, ok := r.preds[in.pred]
			if !ok {
				return r.evs, fmt.Errorf("line %d: predicate %s unset", in.line, in.pred)
			}
			if p == in.negp {
				continue
			}
		}
		switch in.mnem {
		case "bra":
			pc = in.target
			continue
		case "ret", "exit":
			return r.evs, nil
		}
		if err := r.step(in); err != nil {
			return r.evs, fmt.Errorf("line %d: %w", in.line, err)
		}
	}
	return r.evs, nil
}

type runner struct {
	k     *Kernel
	th    *equiv.ConcreteThread
	load  func(addr uint64, n int) uint64
	regs  map[string]uint64
	preds map[string]bool
	evs   []equiv.Event
}

func maskW(w int) uint64 {
	if w >= 64 {
		return ^uint64(0)
	}
	return 1<<w - 1
}

func sext(v uint64, w int) uint64 {
	if w >= 64 {
		return v
	}
	return uint64(int64(v<<(64-w)) >> (64 - w))
}

// val reads operand o as a w-bit value, extending (by sign if signed) or
// truncating a register of another width.
func (r *runner) val(o operand, w int, signed bool) (uint64, error) {
	switch o.kind {
	case opImm:
		return o.imm & maskW(w), nil
	case opReg:
		v, ok := r.regs[o.name]
		if !ok {
			return 0, fmt.Errorf("register %s unset", o.name)
		}
		rw, _ := widthOf(r.k.widths, o.name)
		if signed && w > rw {
			v = sext(v, rw)
		}
		return v & maskW(w), nil
	case opSpecial:
		var v uint32
		dim := o.name[len(o.name)-1]
		name := strings.TrimSuffix(strings.TrimPrefix(o.name, "%"), "."+string(dim))
		if dim != 'x' {
			if strings.HasPrefix(name, "n") {
				v = 1
			}
		} else {
			switch name {
			case "tid":
				v = r.th.TID
			case "ntid":
				v = r.th.NTID
			case "ctaid":
				v = r.th.CTAID
			case "nctaid":
				v = r.th.NCTAID
			}
		}
		return uint64(v) & maskW(w), nil
	}
	return 0, fmt.Errorf("bad operand")
}

// put writes v, a w-bit value, to register name, extending it (by sign if
// signed) to the register's width.
func (r *runner) put(name string, v uint64, w int, signed bool) error {
	if name == "_" {
		return nil
	}
	rw, ok := widthOf(r.k.widths, name)
	if !ok || rw == 1 {
		return fmt.Errorf("bad destination %s", name)
	}
	if signed {
		v = sext(v, w)
	}
	r.regs[name] = v & maskW(rw)
	return nil
}

var errReplay = errors.New("not supported by concrete replay")

func (r *runner) step(in *inst) error {
	t := in.typ()
	w := typeWidth[t]
	sg := isSigned(t)
	arg := func(i int) (uint64, error) {
		if i >= len(in.ops) {
			return 0, fmt.Errorf("missing operand")
		}
		return r.val(in.ops[i], w, sg)
	}
	dst := func(v uint64) error { return r.put(in.ops[0].name, v, w, sg) }
	switch in.mnem {
	case "ld":
		n := lanes(in)
		if in.has("param") {
			for i, p := range r.k.params {
				if p == in.ops[1].name {
					return dst(r.th.Params[i] & maskW(w))
				}
			}
			return fmt.Errorf("unknown parameter")
		}
		base, err := r.val(operand{kind: opReg, name: in.ops[1].name}, 64, false)
		if err != nil {
			return err
		}
		addr := base + in.ops[1].imm
		dsts := []operand{in.ops[0]}
		if in.ops[0].kind == opVec {
			dsts = in.ops[0].elems
		}
		ev := equiv.Event{Addr: addr, Bytes: n * w / 8, Lanes: n, Site: in.site()}
		for l, d := range dsts {
			v := r.load(addr+uint64(l*w/8), w/8)
			ev.Value = append(ev.Value, v)
			if err := r.put(d.name, v, w, sg); err != nil {
				return err
			}
		}
		r.evs = append(r.evs, ev)
		return nil
	case "st":
		n := lanes(in)
		base, err := r.val(operand{kind: opReg, name: in.ops[0].name}, 64, false)
		if err != nil {
			return err
		}
		srcs := []operand{in.ops[1]}
		if in.ops[1].kind == opVec {
			srcs = in.ops[1].elems
		}
		ev := equiv.Event{Store: true, Addr: base + in.ops[0].imm, Bytes: n * w / 8, Lanes: n, Site: in.site()}
		for _, s := range srcs {
			v, err := r.val(s, w, false)
			if err != nil {
				return err
			}
			ev.Value = append(ev.Value, v)
		}
		r.evs = append(r.evs, ev)
		return nil
	case "cvta":
		v, err := r.val(in.ops[1], 64, false)
		if err != nil {
			return err
		}
		return r.put(in.ops[0].name, v, 64, false)
	case "mov":
		if w == 1 {
			r.preds[in.ops[0].name] = r.preds[in.ops[1].name]
			return nil
		}
		v, err := arg(1)
		if err != nil {
			return err
		}
		return dst(v)
	case "selp":
		a, err := arg(1)
		if err != nil {
			return err
		}
		c, err := arg(2)
		if err != nil {
			return err
		}
		if r.preds[in.ops[3].name] {
			return dst(a)
		}
		return dst(c)
	case "setp":
		return r.setp(in)
	case "cvt":
		ts := in.types()
		dt, st := ts[0], ts[1]
		dw, sw := typeWidth[dt], typeWidth[st]
		v, err := r.val(in.ops[1], sw, isSigned(st))
		if err != nil {
			return err
		}
		if dt == "f32" {
			if rm, _ := rounding(in); rm != equiv.RNE {
				return errReplay
			}
			var f float32
			if isSigned(st) {
				f = float32(int64(sext(v, sw)))
			} else {
				f = float32(v)
			}
			return r.put(in.ops[0].name, uint64(math.Float32bits(f)), 32, false)
		}
		if isSigned(st) {
			v = sext(v, sw)
		}
		return r.put(in.ops[0].name, v&maskW(dw), dw, isSigned(dt))
	}
	if t == "pred" {
		a := r.preds[in.ops[1].name]
		if in.mnem == "not" {
			r.preds[in.ops[0].name] = !a
			return nil
		}
		c := r.preds[in.ops[2].name]
		switch in.mnem {
		case "and":
			r.preds[in.ops[0].name] = a && c
		case "or":
			r.preds[in.ops[0].name] = a || c
		case "xor":
			r.preds[in.ops[0].name] = a != c
		}
		return nil
	}
	if t == "f32" {
		return r.float(in)
	}
	a, err := arg(1)
	if err != nil {
		return err
	}
	switch in.mnem {
	case "not":
		return dst(^a & maskW(w))
	case "neg":
		return dst(-a & maskW(w))
	}
	if in.mnem == "shl" || in.mnem == "shr" {
		n, err := r.val(in.ops[2], 32, false)
		if err != nil {
			return err
		}
		switch {
		case in.mnem == "shl":
			if n >= uint64(w) {
				return dst(0)
			}
			return dst(a << n & maskW(w))
		case sg:
			n = min(n, uint64(w-1))
			return dst(uint64(int64(sext(a, w))>>n) & maskW(w))
		}
		if n >= uint64(w) {
			return dst(0)
		}
		return dst(a >> n)
	}
	c, err := arg(2)
	if err != nil {
		return err
	}
	less := func(x, y uint64) bool {
		if sg {
			return int64(sext(x, w)) < int64(sext(y, w))
		}
		return x < y
	}
	switch in.mnem {
	case "add":
		return dst((a + c) & maskW(w))
	case "sub":
		return dst((a - c) & maskW(w))
	case "and":
		return dst(a & c)
	case "or":
		return dst(a | c)
	case "xor":
		return dst(a ^ c)
	case "min":
		if less(a, c) {
			return dst(a)
		}
		return dst(c)
	case "max":
		if less(a, c) {
			return dst(c)
		}
		return dst(a)
	case "mul", "mad":
		var v uint64
		ww := w
		switch {
		case in.has("wide"):
			if w > 32 {
				return errReplay
			}
			ww = 2 * w
			if sg {
				v = sext(a, w) * sext(c, w) & maskW(ww)
			} else {
				v = a * c & maskW(ww)
			}
		case in.has("lo"):
			v = a * c & maskW(w)
		case in.has("hi"):
			if w > 32 {
				return errReplay
			}
			if sg {
				v = sext(a, w) * sext(c, w) >> w & maskW(w)
			} else {
				v = a * c >> w & maskW(w)
			}
		}
		if in.mnem == "mad" {
			d, err := r.val(in.ops[3], ww, sg)
			if err != nil {
				return err
			}
			v = (v + d) & maskW(ww)
		}
		return r.put(in.ops[0].name, v, ww, sg)
	}
	return fmt.Errorf("unsupported %s", in.text)
}

func (r *runner) setp(in *inst) error {
	cmp, t := in.mods[0], in.mods[1]
	w := typeWidth[t]
	if isFloat(t) {
		a, err := r.val(in.ops[1], 32, false)
		if err != nil {
			return err
		}
		c, err := r.val(in.ops[2], 32, false)
		if err != nil {
			return err
		}
		x, y := math.Float32frombits(uint32(a)), math.Float32frombits(uint32(c))
		nan := x != x || y != y
		var v bool
		base := strings.TrimSuffix(cmp, "u")
		if cmp == "num" || cmp == "nan" {
			base = cmp
		}
		switch base {
		case "eq":
			v = x == y
		case "ne":
			v = !nan && x != y
		case "lt":
			v = x < y
		case "le":
			v = x <= y
		case "gt":
			v = x > y
		case "ge":
			v = x >= y
		case "num":
			v = !nan
		case "nan":
			v = nan
		}
		if strings.HasSuffix(cmp, "u") && base != cmp {
			v = v || nan
		}
		r.preds[in.ops[0].name] = v
		return nil
	}
	sg := isSigned(t)
	a, err := r.val(in.ops[1], w, sg)
	if err != nil {
		return err
	}
	c, err := r.val(in.ops[2], w, sg)
	if err != nil {
		return err
	}
	signedCmp := sg && (cmp == "lt" || cmp == "le" || cmp == "gt" || cmp == "ge")
	lt := func(x, y uint64) bool {
		if signedCmp {
			return int64(sext(x, w)) < int64(sext(y, w))
		}
		return x < y
	}
	var v bool
	switch cmp {
	case "eq":
		v = a == c
	case "ne":
		v = a != c
	case "lt", "lo":
		v = lt(a, c)
	case "le", "ls":
		v = !lt(c, a)
	case "gt", "hi":
		v = lt(c, a)
	case "ge", "hs":
		v = !lt(a, c)
	}
	r.preds[in.ops[0].name] = v
	return nil
}

func ftz32(f float32) float32 {
	b := math.Float32bits(f)
	if b&0x7f800000 == 0 {
		return math.Float32frombits(b & 0x80000000)
	}
	return f
}

func (r *runner) float(in *inst) error {
	if rm, _ := rounding(in); rm != equiv.RNE {
		return errReplay
	}
	ftz := in.has("ftz")
	n := map[string]int{"add": 2, "sub": 2, "mul": 2, "div": 2, "fma": 3, "sqrt": 1, "neg": 1, "abs": 1, "rcp": 1}[in.mnem]
	var a []float32
	for i := 1; i <= n; i++ {
		v, err := r.val(in.ops[i], 32, false)
		if err != nil {
			return err
		}
		f := math.Float32frombits(uint32(v))
		if ftz {
			f = ftz32(f)
		}
		a = append(a, f)
	}
	var f float32
	switch in.mnem {
	case "add":
		f = a[0] + a[1]
	case "sub":
		f = a[0] - a[1]
	case "mul":
		f = a[0] * a[1]
	case "div":
		f = a[0] / a[1]
	case "rcp":
		f = 1 / a[0]
	case "sqrt":
		// Double rounding through float64 is exact for square root.
		f = float32(math.Sqrt(float64(a[0])))
	case "neg":
		f = -a[0]
	case "abs":
		f = float32(math.Abs(float64(a[0])))
	case "fma":
		var err error
		f, err = fma32(a[0], a[1], a[2])
		if err != nil {
			return err
		}
	default:
		return fmt.Errorf("unsupported %s", in.text)
	}
	if ftz {
		f = ftz32(f)
	}
	bits := uint64(math.Float32bits(f))
	if f != f {
		bits = equiv.CanonicalNaN32
	}
	return r.put(in.ops[0].name, bits, 32, false)
}

// fma32 returns a·b+c rounded once to binary32, to nearest even.
func fma32(a, b, c float32) (float32, error) {
	x, y, z := float64(a), float64(b), float64(c)
	if math.IsNaN(x) || math.IsNaN(y) || math.IsNaN(z) || math.IsInf(x, 0) || math.IsInf(y, 0) || math.IsInf(z, 0) {
		return float32(math.FMA(x, y, z)), nil
	}
	p := new(big.Float).SetPrec(0).SetMode(big.ToNearestEven)
	p.Mul(big.NewFloat(x).SetPrec(200), big.NewFloat(y).SetPrec(200))
	p.SetPrec(400).Add(p, big.NewFloat(z).SetPrec(200))
	if p.Sign() == 0 {
		// Exact zero: the sign follows IEEE rules for x·y + z.
		return float32(math.FMA(x, y, z)), nil
	}
	if e := p.MantExp(nil); e < -125 {
		return 0, errReplay // subnormal result; big.Float does not round them
	}
	p.SetPrec(24)
	f, _ := p.Float32()
	return f, nil
}
