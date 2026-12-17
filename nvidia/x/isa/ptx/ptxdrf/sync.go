package ptxdrf

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// sync records a synchronization instruction as an event. It reports
// whether in was one.
func (p *prog) sync(w *world, g *group, in *ptxast.Instr, run, maybe []int) (bool, error) {
	full := len(maybe) == 0 && len(run) == len(g.members)
	switch in.Mnemonic {
	case "bar", "barrier":
		if len(maybe) > 0 {
			return true, p.abort(g.pc, "barrier under a guard unknown per thread")
		}
		if in.HasMod("warp") {
			return true, p.warpSync(w, g, in, run)
		}
		if in.HasMod("cluster") {
			return true, p.abort(g.pc, "cluster barrier is not modeled")
		}
		if !full {
			return true, p.abort(g.pc, "barrier run by part of a group")
		}
		args := in.Args
		if in.HasMod("red") && len(args) > 0 {
			args = args[1:]
		}
		id := int64(0)
		if len(args) > 0 {
			v := p.operand(g, args[0])
			k, ok := v.uniformOver(run)
			if !ok || len(v.sym) > 0 {
				return true, p.abort(g.pc, "barrier id unknown")
			}
			id = k
		}
		count, counted := int64(p.n), false
		if len(args) > 1 && !in.HasMod("red") || len(args) > 2 {
			v := p.operand(g, args[1])
			k, ok := v.uniformOver(run)
			if !ok || len(v.sym) > 0 {
				return true, p.abort(g.pc, "barrier thread count unknown")
			}
			count, counted = k, true
		}
		key := "bar:" + strconv.FormatInt(id, 10)
		kind := evBar
		if in.HasMod("arrive") {
			kind = evBarArrive
		}
		w.emit(g, event{kind: kind, pc: g.pc, line: in.Line, key: key, occ: g.occ[key], count: count, counted: counted})
		g.occ[key]++
		p.clobber(g, in, run) // bar.red's result
		return true, nil
	case "mbarrier":
		if len(maybe) > 0 {
			return true, p.abort(g.pc, "mbarrier operation under a guard unknown per thread")
		}
		return true, p.mbarrier(w, g, in, run)
	case "cp":
		if len(maybe) > 0 {
			return true, p.abort(g.pc, "copy under a guard unknown per thread")
		}
		if !in.HasMod("async") {
			return false, nil
		}
		return true, p.bulk(w, g, in, run)
	case "fence":
		if in.HasMod("proxy") && (in.HasMod("async") || in.HasMod("async::shared::cta")) && !in.HasMod("global") {
			// fence.proxy.async.global orders only global memory
			// (PTX 9.7.15.4); the others cover shared memory.
			w.emit(g, event{kind: evFence, pc: g.pc, line: in.Line, members: run, maybe: len(maybe) > 0})
			return true, nil
		}
		if in.HasMod("proxy") || in.HasMod("mbarrier_init") {
			// Other proxy fences order proxies the checker does not
			// model; fence.mbarrier_init orders inits for other CTAs
			// of the cluster.
			return true, nil
		}
		acq, rel := fenceSem(in)
		w.emit(g, event{kind: evMemFence, pc: g.pc, line: in.Line, members: run, maybe: len(maybe) > 0, acquire: acq, release: rel})
		return true, nil
	case "membar":
		w.emit(g, event{kind: evMemFence, pc: g.pc, line: in.Line, members: run, maybe: len(maybe) > 0, acquire: true, release: true})
		return true, nil
	case "tcgen05", "wgmma", "ldmatrix", "stmatrix", "movmatrix":
		return true, p.abort(g.pc, "%s is not modeled", in.Mnemonic)
	}
	return false, nil
}

// clobber sets the registers in writes to unknown values for the
// threads in run.
func (p *prog) clobber(g *group, in *ptxast.Instr, run []int) {
	defs, _, _ := ptxpass.Access(in)
	for _, r := range defs {
		p.setReg(g, r, unknownVal, run, nil)
		if _, ok := g.preds[r]; ok {
			g.preds[r] = p.unknownPred()
		}
	}
}

func (p *prog) warpSync(w *world, g *group, in *ptxast.Instr, run []int) error {
	if len(in.Args) != 1 {
		return p.abort(g.pc, "bar.warp.sync operands")
	}
	m := p.operand(g, in.Args[0])
	mk, ok := m.uniformOver(run)
	if !ok || len(m.sym) > 0 {
		return p.abort(g.pc, "bar.warp.sync mask unknown")
	}
	warps := map[int][]int{}
	var order []int
	for _, t := range run {
		if uint32(mk)&(1<<(t%32)) == 0 {
			return p.abort(g.pc, "thread %d runs bar.warp.sync outside its mask", t)
		}
		if _, ok := warps[t/32]; !ok {
			order = append(order, t/32)
		}
		warps[t/32] = append(warps[t/32], t)
	}
	// A lane's kth bar.warp.sync meets the other lanes' kth, so count
	// per lane: lanes of one group may run guarded syncs in turn.
	for _, wp := range order {
		key := "warp:" + strconv.Itoa(wp)
		byOcc := map[int][]int{}
		var occs []int
		for _, t := range warps[wp] {
			tk := key + "@" + strconv.Itoa(t)
			k := g.occ[tk]
			if _, ok := byOcc[k]; !ok {
				occs = append(occs, k)
			}
			byOcc[k] = append(byOcc[k], t)
			g.occ[tk]++
		}
		for _, k := range occs {
			w.emit(g, event{kind: evWarpSync, pc: g.pc, line: in.Line, members: byOcc[k], key: key, occ: k,
				count: int64(popcount(uint32(mk))), mask: uint32(mk)})
		}
	}
	return nil
}

func popcount(x uint32) int {
	n := 0
	for ; x != 0; x &= x - 1 {
		n++
	}
	return n
}

// objKey returns the mbarrier object an address operand names, the same
// for every thread in run.
func (p *prog) objKey(g *group, x ptxast.Operand, run []int) (string, bool) {
	a, ok := x.(*ptxast.Addr)
	if !ok {
		return "", false
	}
	v := p.operand(g, a.Base)
	c, ok := v.uniformOver(run)
	if !ok {
		return "", false
	}
	return fmt.Sprintf("%s%+d", v.symKey(), c+a.Offset), true
}

func (p *prog) mbarrier(w *world, g *group, in *ptxast.Instr, run []int) error {
	if in.HasMod("shared::cluster") && !in.HasMod("shared::cta") && in.HasMod("arrive") {
		return p.abort(g.pc, "remote mbarrier arrive is not modeled")
	}
	op := ""
	for _, m := range in.Mods {
		switch m {
		case "init", "arrive", "arrive_drop", "expect_tx", "complete_tx", "try_wait", "test_wait", "inval", "pending_count":
			if op == "" || op == "arrive" && m == "expect_tx" {
				op = m
			}
			if m == "arrive" && op == "expect_tx" {
				op = "arrive"
			}
		}
	}
	arg := func(i int) *val {
		if i < len(in.Args) {
			return p.operand(g, in.Args[i])
		}
		return unknownVal
	}
	uniform := func(v *val) (int64, bool) {
		k, ok := v.uniformOver(run)
		return k, ok && len(v.sym) == 0
	}
	switch op {
	case "init":
		key, ok := p.objKey(g, in.Args[0], run)
		cnt, ok2 := uniform(arg(1))
		if !ok || !ok2 || len(run) != 1 {
			return p.abort(g.pc, "mbarrier.init: object or count unknown, or not one thread")
		}
		w.emit(g, event{kind: evInit, pc: g.pc, line: in.Line, members: run, key: key, count: cnt})
		return nil
	case "arrive", "expect_tx":
		// mbarrier.arrive[.expect_tx] state, [addr]{, tx}{, count}
		// mbarrier.expect_tx [addr], tx
		ai := 1
		if op == "expect_tx" && !in.HasMod("arrive") {
			ai = 0
		}
		if ai >= len(in.Args) {
			return p.abort(g.pc, "mbarrier operands")
		}
		key, ok := p.objKey(g, in.Args[ai], run)
		if !ok {
			return p.abort(g.pc, "mbarrier object unknown")
		}
		e := event{kind: evArrive, pc: g.pc, line: in.Line, members: run, key: key, count: 1,
			relaxed: in.HasMod("relaxed") || ai == 0}
		rest := in.Args[ai+1:]
		if in.HasMod("expect_tx") {
			if len(rest) == 0 {
				return p.abort(g.pc, "expect_tx without a count")
			}
			tx, ok := uniform(p.operand(g, rest[0]))
			if !ok {
				e.tx = -1
			} else {
				e.tx = tx
			}
			rest = rest[1:]
		}
		if op == "expect_tx" && ai == 0 {
			e.count = 0
		}
		if len(rest) > 0 {
			c, ok := uniform(p.operand(g, rest[0]))
			if !ok {
				return p.abort(g.pc, "arrival count unknown")
			}
			e.count = c
		}
		w.emit(g, e)
		p.clobber(g, in, run) // the arrival's state
		return nil
	case "try_wait", "test_wait":
		if !in.HasMod("parity") || len(in.Args) < 3 {
			return p.abort(g.pc, "%s without .parity is not modeled", op)
		}
		key, ok := p.objKey(g, in.Args[1], run)
		if !ok {
			return p.abort(g.pc, "mbarrier object unknown")
		}
		pv := p.operand(g, in.Args[2])
		if pv.unknown || len(pv.sym) > 0 {
			return p.abort(g.pc, "wait parity unknown")
		}
		dst, ok := in.Args[0].(*ptxast.Reg)
		if !ok {
			return p.abort(g.pc, "%s result is not a register", op)
		}
		par := make([]int64, p.n)
		for _, t := range run {
			par[t] = pv.c[t] & 1
		}
		ev := event{kind: evWait, pc: g.pc, line: in.Line, members: run, key: key, parity: par,
			relaxed: in.HasMod("relaxed")}
		if !p.retryLoop(g.pc, dst.Name) {
			// A one-shot test: the world forks on its result. True
			// observes the phase as a blocking wait does; false
			// observes nothing.
			if len(run) != 1 {
				return p.abort(g.pc, "%s result is not used as a retry loop, in more than one thread", op)
			}
			k := "oneshot:" + strconv.Itoa(g.pc)
			cond := k + "#" + strconv.Itoa(g.occ[k])
			b, ok := w.assume[cond]
			if !ok {
				return &errFork{cond}
			}
			g.occ[k]++
			if !b {
				p.setPred(g, dst.Name, p.constPred(false), run, nil)
				return nil
			}
			ev.oneshot = true
		}
		w.emit(g, ev)
		p.setPred(g, dst.Name, p.constPred(true), run, nil)
		return nil
	case "inval":
		key, ok := p.objKey(g, in.Args[0], run)
		if !ok {
			return p.abort(g.pc, "mbarrier object unknown")
		}
		w.emit(g, event{kind: evInval, pc: g.pc, line: in.Line, members: run, key: key})
		return nil
	}
	return p.abort(g.pc, "mbarrier.%s is not modeled", op)
}

// retryLoop reports whether the wait at pc retries until predicate r is
// true: the path on which r is false returns to pc without effects.
//
// The result may reach the branch through "selp x, 1, 0, r" and
// "setp.eq x, 0" or "setp.ne x, 0", as in CUTLASS's waits.
func (p *prog) retryLoop(pc int, r string) bool {
	falsePC := -1
	// same[v] says whether v holds r (true) or its negation (false).
	same := map[string]bool{r: true}
	for q := pc + 1; q < len(p.ins) && q <= pc+5; q++ {
		in := p.ins[q]
		if in.Mnemonic != "bra" {
			if effect(in, p) != "" {
				return false
			}
			if x, pol, ok := p.carries(in, same); ok {
				same[x] = pol
				continue
			}
			for v := range same {
				if writes(in, v) {
					return false
				}
			}
			continue
		}
		if in.Guard == nil {
			return false
		}
		pol, ok := same[in.Guard.Pred]
		if !ok {
			return false
		}
		if in.Guard.Neg == pol {
			// Taken when r is false.
			falsePC = p.target[q]
		} else {
			falsePC = q + 1
		}
		break
	}
	if falsePC < 0 {
		return false
	}
	// Follow the false path, through unconditional branches, back to
	// the wait or to the start of its block.
	start := p.first[p.block[pc]]
	for steps := 0; steps < 4 && falsePC < len(p.ins); steps++ {
		if falsePC == pc || falsePC >= start && falsePC < pc && pure(p, falsePC, pc) {
			return true
		}
		in := p.ins[falsePC]
		if in.Mnemonic == "bra" && in.Guard == nil {
			falsePC = p.target[falsePC]
			continue
		}
		return false
	}
	return false
}

func pure(p *prog, from, to int) bool {
	for q := from; q < to; q++ {
		if effect(p.ins[q], p) != "" {
			return false
		}
	}
	return true
}

func writes(in *ptxast.Instr, r string) bool {
	if len(in.Args) == 0 {
		return false
	}
	found := false
	ptxast.Regs(in.Args[0], func(x *ptxast.Reg) {
		if x.Name == r {
			found = true
		}
	})
	return found
}

// bulk records cp.async.bulk copies and their group operations.
func (p *prog) bulk(w *world, g *group, in *ptxast.Instr, run []int) error {
	if !in.HasMod("bulk") {
		return p.abort(g.pc, "cp.async is not modeled")
	}
	if in.HasMod("relaxed") || in.HasMod("release") {
		// A strong async write after a release fence is a release
		// pattern (PTX 8.8), which the checker does not model.
		return p.abort(g.pc, "bulk copy with a memory order is not modeled")
	}
	switch {
	case in.HasMod("commit_group"):
		w.emit(g, event{kind: evCommit, pc: g.pc, line: in.Line, members: run})
		return nil
	case in.HasMod("wait_group"):
		if len(in.Args) != 1 {
			return p.abort(g.pc, "wait_group operands")
		}
		n, ok := p.operand(g, in.Args[0]).uniformOver(run)
		if !ok {
			return p.abort(g.pc, "wait_group count unknown")
		}
		w.emit(g, event{kind: evWaitGroup, pc: g.pc, line: in.Line, members: run, group: int(n), read: in.HasMod("read")})
		return nil
	case in.HasMod("prefetch"):
		return nil
	}
	// The first state space names the destination.
	dstShared := false
	for _, m := range in.Mods {
		if m == "global" {
			break
		}
		if m == "shared::cluster" || m == "shared::cta" {
			dstShared = true
			break
		}
	}
	if in.HasMod("multicast::cluster") {
		return p.abort(g.pc, "multicast copy is not modeled")
	}
	if dstShared && in.HasMod("mbarrier::complete_tx::bytes") {
		// cp.async.bulk.shared.global... [dst], [src], size, [mbar]
		// cp.async.bulk.tensor...shared.global... [dst], [tmap, {c}], [mbar]
		var size *val
		mb := in.Args[len(in.Args)-1]
		if !in.HasMod("tensor") {
			if len(in.Args) < 4 {
				return p.abort(g.pc, "copy operands")
			}
			size = p.operand(g, in.Args[2])
			mb = in.Args[3]
		}
		key, ok := p.objKey(g, mb, run)
		if !ok {
			return p.abort(g.pc, "mbarrier object unknown")
		}
		e := event{kind: evCopy, pc: g.pc, line: in.Line, members: run, key: key, write: true, tx: -1}
		if err := p.address(g, in.Args[0], &e); err != nil {
			return err
		}
		if size != nil {
			if k, ok := size.uniformOver(run); ok && len(size.sym) == 0 {
				e.size, e.sizeKnown, e.tx = k, true, k
			}
		}
		w.emit(g, e)
		return nil
	}
	if in.HasMod("bulk_group") {
		// cp.async.bulk.global.shared::cta.bulk_group [dst], [src], size
		// cp.async.bulk.tensor...global.shared::cta...bulk_group [tmap, {c}], [src]
		e := event{kind: evBulkRead, pc: g.pc, line: in.Line, members: run}
		src := in.Args[1]
		if err := p.address(g, src, &e); err != nil {
			return err
		}
		if !in.HasMod("tensor") && len(in.Args) >= 3 {
			if k, ok := p.operand(g, in.Args[2]).uniformOver(run); ok {
				e.size, e.sizeKnown = k, true
			}
		}
		w.emit(g, e)
		return nil
	}
	return p.abort(g.pc, "%s is not modeled", in.Opcode())
}

// address sets e's address from a memory operand.
func (p *prog) address(g *group, x ptxast.Operand, e *event) error {
	a, ok := x.(*ptxast.Addr)
	if !ok {
		e.addr = unknownVal
		return nil
	}
	e.addr = p.operand(g, a.Base)
	e.off = a.Offset
	return nil
}

// access records a shared-memory load or store.
func (p *prog) access(w *world, g *group, in *ptxast.Instr, run, maybe []int) error {
	var write, atomic bool
	ai := 0
	switch in.Mnemonic {
	case "ld", "ldu":
		ai = 1
	case "st":
		write = true
	case "atom":
		ai, write, atomic = 1, true, true
	case "red":
		write, atomic = true, true
	default:
		return nil
	}
	if in.HasMod("global") || in.HasMod("param") || in.HasMod("const") || in.HasMod("local") {
		return nil
	}
	if in.HasMod("bulk") || ai >= len(in.Args) {
		return p.abort(g.pc, "%s is not modeled", in.Opcode())
	}
	e := event{kind: evAccess, pc: g.pc, line: in.Line, write: write, atomic: atomic}
	if err := p.address(g, in.Args[ai], &e); err != nil {
		return err
	}
	shared := in.HasMod("shared") || in.HasMod("shared::cta") || in.HasMod("shared::cluster")
	if !shared && !e.addr.unknown && !sharedBase(e.addr) {
		// A generic access through a pointer parameter is global; any
		// other generic address may be shared.
		if globalBase(e.addr) {
			if p.den != nil {
				p.den.global[in] = true
			}
			return nil
		}
		e.addr = unknownVal
	}
	e.size, e.sizeKnown = accessSize(in), true
	if e.size == 0 {
		e.sizeKnown = false
	}
	if len(run) > 0 {
		e.members = run
		w.emit(g, e)
	}
	if len(maybe) > 0 {
		e.members, e.maybe = maybe, true
		w.emit(g, e)
	}
	return nil
}

// sharedBase reports whether v is an address in a shared variable.
func sharedBase(v *val) bool {
	for _, t := range v.sym {
		if len(t.name) > 1 && t.name[0] == '&' && !hasPrefix(t.name, "&param:") {
			return true
		}
	}
	return false
}

// globalBase reports whether v is derived only from kernel parameters,
// which the checker assumes point to global memory.
func globalBase(v *val) bool {
	param := false
	for _, t := range v.sym {
		if strings.Contains(t.name, "&") && !strings.Contains(t.name, "&param:") {
			return false
		}
		if strings.Contains(t.name, "param:") {
			param = true
		}
	}
	return param
}

func hasPrefix(s, p string) bool { return len(s) >= len(p) && s[:len(p)] == p }

func accessSize(in *ptxast.Instr) int64 {
	bits, lanes := 0, 1
	for _, m := range in.Mods {
		switch m {
		case "v2":
			lanes = 2
		case "v4":
			lanes = 4
		case "v8":
			lanes = 8
		default:
			if n := ptx.TypeBitSize(m); n != 0 {
				bits = n
			}
		}
	}
	return int64(bits * lanes / 8)
}

// fenceSem returns the semantics of a memory fence: fence.sc, membar and
// fence.acq_rel (the default) both acquire and release (PTX 9.7.15.4).
// Every scope includes the CTA, which is all the checker models. A fence
// restricted to .shared::cluster objects is taken to order nothing, as
// the checker models .shared::cta.
func fenceSem(in *ptxast.Instr) (acquire, release bool) {
	for _, m := range in.Mods {
		if strings.HasPrefix(m, "sync_restrict::shared::cluster") {
			return false, false
		}
	}
	switch {
	case in.HasMod("acquire"):
		return true, false
	case in.HasMod("release"):
		return false, true
	}
	return true, true
}

// carries reports whether in copies a tracked predicate into a new
// register x: "selp.b32 x, 1, 0, v", or "setp.eq x, w, 0" and
// "setp.ne x, w, 0" of a selp result w. pol is whether x holds r.
func (p *prog) carries(in *ptxast.Instr, same map[string]bool) (x string, pol, ok bool) {
	reg := func(i int) string {
		if i < len(in.Args) {
			if r, ok := in.Args[i].(*ptxast.Reg); ok {
				return r.Name
			}
		}
		return ""
	}
	imm := func(i int, k int64) bool {
		if i < len(in.Args) {
			if m, ok := in.Args[i].(*ptxast.Imm); ok {
				v, ok := m.Int()
				return ok && v == k
			}
		}
		return false
	}
	switch {
	case in.Mnemonic == "selp" && in.Guard == nil && len(in.Args) == 4 && reg(0) != "" && imm(1, 1) && imm(2, 0):
		if v, ok := same[reg(3)]; ok {
			return reg(0), v, true
		}
	case in.Mnemonic == "setp" && in.Guard == nil && len(in.Args) == 3 && reg(0) != "" && imm(2, 0) &&
		(in.HasMod("eq") || in.HasMod("ne")):
		if v, ok := same[reg(1)]; ok {
			return reg(0), v == in.HasMod("ne"), true
		}
	}
	return "", false, false
}
