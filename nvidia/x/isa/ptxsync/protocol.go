package ptxsync

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// Protocol selects a finite synchronization idiom. Each idiom has a
// narrower assurance claim than checking arbitrary PTX.
type Protocol uint8

const (
	// CTAMBarrier checks one local object's initialization, single
	// synchronous arrival, and test of the returned phase token.
	CTAMBarrier Protocol = iota + 1
	// SharedAsyncCopy checks one local store, generic-to-async proxy
	// fence, bulk copy, commit, and completion wait.
	SharedAsyncCopy
	// GridPublication checks a release/acquire flag handoff between
	// two named single-thread entries on the same GPU. The supplied
	// entries model the publisher and subscriber, in that order.
	GridPublication
)

// ProtocolPremises contains caller attestations about a launch and its
// environment. The checker cannot infer these facts from PTX.
type ProtocolPremises struct {
	// SingleCTA attests that the async-copy entry is launched as one CTA.
	SingleCTA bool
	// ExclusiveDestination attests that no other thread, launch, or
	// host operation can write the global copy destination while the
	// async-copy entry is running.
	ExclusiveDestination bool
}

// ProtocolReport is the result of checking one recognized idiom. On a
// checked result Lines gives the protocol instruction lines in order;
// for GridPublication the publisher precedes the subscriber.
type ProtocolReport struct {
	Status  Status
	Lines   []int
	Finding Finding // populated for Unknown
}

// CheckProtocol checks the named entry or pair of entries. All entries
// must have .reqntid 1,1,1 and be straight-line. The caller supplies
// legal PTX for the target, normal progress, and exclusive access to
// named objects by the selected participants. SharedAsyncCopy requires
// both explicit launch premises. GridPublication further
// assumes the flag is initially zero, the two entries run once with one
// CTA each, and the CTAs run on the same GPU. Its guarantee is conditional on observing the release,
// regardless of whether or when the subscriber observes it.
//
// The result applies to protocol shape and ordering, not memory
// allocation, launch admission, or arbitrary kernel safety. A result
// of Unknown has no safety implication.
func CheckProtocol(source []byte, kind Protocol, premises ProtocolPremises, entries ...string) (ProtocolReport, error) {
	want := 1
	switch kind {
	case CTAMBarrier, SharedAsyncCopy:
	case GridPublication:
		want = 2
	default:
		return protocolUnknown(0, "unmodeled protocol"), nil
	}
	if len(entries) != want || (want == 2 && entries[0] == entries[1]) {
		return protocolUnknown(0, "wrong or repeated protocol entries"), nil
	}
	module, err := ptxast.Parse(source)
	if err != nil {
		return ProtocolReport{}, err
	}
	globals := make(map[string]*ptxast.Var)
	funcs := make(map[string]*ptxast.Func)
	for _, decl := range module.Decls {
		switch d := decl.(type) {
		case *ptxast.Raw, *ptxast.Directive:
			return protocolUnknown(0, "unmodeled module declaration"), nil
		case *ptxast.Var:
			if !recordObjects(globals, d) {
				return protocolUnknown(d.Line, "duplicate object name"), nil
			}
		case *ptxast.Func:
			if funcs[d.Name] != nil {
				return protocolUnknown(d.Line, "duplicate function name"), nil
			}
			funcs[d.Name] = d
		}
	}
	paths := make([]protocolPath, 0, want)
	for _, name := range entries {
		f := funcs[name]
		if f == nil || !f.Entry || f.Body == nil {
			return protocolUnknown(0, "no definition for entry "+name), nil
		}
		p, problem := readProtocolPath(f, globals)
		if problem.Reason != "" {
			return ProtocolReport{Finding: problem}, nil
		}
		paths = append(paths, p)
	}
	switch kind {
	case CTAMBarrier:
		return checkCTAMBarrier(paths[0]), nil
	case SharedAsyncCopy:
		p := paths[0]
		if !premises.SingleCTA {
			return protocolUnknown(p.line, "async copy requires a one-CTA launch premise"), nil
		}
		if !premises.ExclusiveDestination {
			return protocolUnknown(p.line, "async copy requires an exclusive global destination premise"), nil
		}
		return checkSharedAsyncCopy(p), nil
	default:
		return checkGridPublication(paths[0], paths[1], globals), nil
	}
}

type protocolPath struct {
	line    int
	instrs  []*ptxast.Instr // excludes local setup and terminal ret
	objects map[string]*ptxast.Var
}

func readProtocolPath(f *ptxast.Func, globals map[string]*ptxast.Var) (protocolPath, Finding) {
	var single bool
	for _, attr := range f.Attrs {
		if attr.Name == ".reqntid" {
			if single || strings.Join(strings.Fields(attr.Args), "") != "1,1,1" {
				return protocolPath{}, Finding{attr.Line, "protocol requires exactly one thread per CTA"}
			}
			single = true
		}
	}
	if !single {
		return protocolPath{}, Finding{f.Line, "protocol requires an explicit single-thread CTA"}
	}
	p := protocolPath{line: f.Line, objects: make(map[string]*ptxast.Var)}
	for name, v := range globals {
		p.objects[name] = v
	}
	var problem Finding
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if problem.Reason != "" {
			return false
		}
		switch s := s.(type) {
		case *ptxast.Var:
			if !recordObjects(p.objects, s) {
				problem = Finding{s.Line, "duplicate or shadowed object name"}
			}
		case *ptxast.Instr:
			p.instrs = append(p.instrs, s)
		case *ptxast.Block:
		case *ptxast.Directive:
			if s.Name == ".loc" {
				return true
			}
			problem = Finding{s.Line, "unmodeled directive in a protocol entry"}
		default:
			problem = Finding{f.Line, "protocol entry contains a label or opaque statement"}
		}
		return true
	})
	if problem.Reason != "" {
		return protocolPath{}, problem
	}
	for len(p.instrs) > 0 && localInstruction(p.instrs[0]) {
		p.instrs = p.instrs[1:]
	}
	if len(p.instrs) == 0 || !matches(p.instrs[len(p.instrs)-1], "ret", 0) {
		return protocolPath{}, Finding{f.Line, "protocol entry has no unconditional terminal ret"}
	}
	p.instrs = p.instrs[:len(p.instrs)-1]
	return p, Finding{}
}

func recordObjects(objects map[string]*ptxast.Var, v *ptxast.Var) bool {
	if v.Space == "reg" || v.Space == "param" {
		return true
	}
	for _, d := range v.Declared {
		if objects[d.Name] != nil {
			return false
		}
		objects[d.Name] = v
	}
	return true
}

func protocolUnknown(line int, reason string) ProtocolReport {
	return ProtocolReport{Finding: Finding{line, reason}}
}

func checkedProtocol(instrs []*ptxast.Instr) ProtocolReport {
	r := ProtocolReport{Status: Checked}
	for _, in := range instrs {
		r.Lines = append(r.Lines, in.Line)
	}
	return r
}

func matches(in *ptxast.Instr, op string, args int) bool {
	return in.Opcode() == op && in.Guard == nil && len(in.Args) == args
}

func reg(arg ptxast.Operand) string {
	if r, ok := arg.(*ptxast.Reg); ok {
		return r.Name
	}
	return ""
}

func literal(arg ptxast.Operand, want uint64) bool {
	if imm, ok := arg.(*ptxast.Imm); ok {
		n, valid := imm.Uint()
		return valid && n == want
	}
	return false
}

func address(arg ptxast.Operand) string {
	if addr, ok := arg.(*ptxast.Addr); ok && addr.Offset == 0 {
		if s, ok := addr.Base.(*ptxast.Sym); ok {
			return s.Name
		}
	}
	return ""
}

func object(objects map[string]*ptxast.Var, name, space, typ string, size, align int) bool {
	v := objects[name]
	if v == nil || v.Space != space || v.Type != typ || v.Vector != 0 || len(v.Linkage) != 0 {
		return false
	}
	if align != 0 && v.Align < align {
		return false
	}
	for _, d := range v.Declared {
		if d.Name == name && d.Count == 0 {
			if size == 1 {
				return len(d.Dims) == 0
			}
			return len(d.Dims) == 1 && d.Dims[0] == size
		}
	}
	return false
}

func checkCTAMBarrier(p protocolPath) ProtocolReport {
	if len(p.instrs) != 3 {
		return protocolUnknown(p.line, "expected one initialization, arrival, and phase test")
	}
	init, arrive, test := p.instrs[0], p.instrs[1], p.instrs[2]
	if !matches(init, "mbarrier.init.shared::cta.b64", 2) ||
		!literal(init.Args[1], 1) ||
		!object(p.objects, address(init.Args[0]), "shared", "b64", 1, 8) {
		return protocolUnknown(init.Line, "initialization needs a named CTA object and one arrival")
	}
	if !matches(arrive, "mbarrier.arrive.release.cta.shared::cta.b64", 2) ||
		reg(arrive.Args[0]) == "" || address(arrive.Args[1]) != address(init.Args[0]) {
		return protocolUnknown(arrive.Line, "arrival must produce the phase token for the initialized object")
	}
	if !matches(test, "mbarrier.test_wait.acquire.cta.shared::cta.b64", 3) ||
		reg(test.Args[0]) == "" || address(test.Args[1]) != address(init.Args[0]) ||
		reg(test.Args[2]) != reg(arrive.Args[0]) {
		return protocolUnknown(test.Line, "phase test must use the arrival token and the same object")
	}
	return checkedProtocol(p.instrs)
}

func checkSharedAsyncCopy(p protocolPath) ProtocolReport {
	if len(p.instrs) != 5 {
		return protocolUnknown(p.line, "expected one shared store, proxy fence, bulk copy, commit, and full wait")
	}
	store, fence, copy := p.instrs[0], p.instrs[1], p.instrs[2]
	commit, wait := p.instrs[3], p.instrs[4]
	if !matches(store, "st.shared.v4.b32", 2) ||
		!object(p.objects, address(store.Args[0]), "shared", "b8", 16, 16) {
		return protocolUnknown(store.Line, "store must cover the named aligned shared object")
	}
	if !matches(fence, "fence.proxy.async.shared::cta", 0) {
		return protocolUnknown(fence.Line, "shared proxy fence must follow the generic store")
	}
	if !matches(copy, "cp.async.bulk.global.shared::cta.bulk_group", 3) ||
		address(copy.Args[1]) != address(store.Args[0]) || !literal(copy.Args[2], 16) ||
		!object(p.objects, address(copy.Args[0]), "global", "b8", 16, 16) {
		return protocolUnknown(copy.Line, "copy must cover the fenced object and a named aligned global destination")
	}
	if !matches(commit, "cp.async.bulk.commit_group", 0) {
		return protocolUnknown(commit.Line, "bulk copy requires a following commit")
	}
	if !matches(wait, "cp.async.bulk.wait_group", 1) || !literal(wait.Args[0], 0) {
		return protocolUnknown(wait.Line, "published copy requires a full bulk-group wait")
	}
	return checkedProtocol(p.instrs)
}

func checkGridPublication(pub, sub protocolPath, globals map[string]*ptxast.Var) ProtocolReport {
	if len(pub.instrs) != 2 || len(sub.instrs) != 3 {
		return protocolUnknown(pub.line, "expected one payload store, release, acquire, comparison, and guarded read")
	}
	store, release := pub.instrs[0], pub.instrs[1]
	acquire, compare, read := sub.instrs[0], sub.instrs[1], sub.instrs[2]
	if !matches(store, "st.global.u32", 2) {
		return protocolUnknown(store.Line, "publisher must store a scalar payload")
	}
	flag := publishedFlag(release)
	if flag == "" {
		return protocolUnknown(release.Line, "publisher must release the one-shot flag at GPU scope")
	}
	data := address(store.Args[0])
	if data == flag || !object(globals, data, "global", "u32", 1, 0) ||
		!object(globals, flag, "global", "u32", 1, 0) ||
		pub.objects[data] != globals[data] || pub.objects[flag] != globals[flag] ||
		sub.objects[data] != globals[data] || sub.objects[flag] != globals[flag] {
		return protocolUnknown(release.Line, "payload and flag must be distinct scalar global objects")
	}
	if !matches(acquire, "ld.acquire.gpu.global.u32", 2) ||
		reg(acquire.Args[0]) == "" || address(acquire.Args[1]) != flag {
		return protocolUnknown(acquire.Line, "subscriber must acquire the same flag at GPU scope")
	}
	if !matches(compare, "setp.eq.u32", 3) || reg(compare.Args[0]) == "" ||
		reg(compare.Args[1]) != reg(acquire.Args[0]) || !literal(compare.Args[2], 1) {
		return protocolUnknown(compare.Line, "subscriber must test the acquired value against publication")
	}
	if read.Opcode() != "ld.global.u32" || len(read.Args) != 2 ||
		read.Guard == nil || read.Guard.Neg || read.Guard.Pred != reg(compare.Args[0]) ||
		address(read.Args[1]) != data {
		return protocolUnknown(read.Line, "payload read must be guarded by observation of the release")
	}
	return checkedProtocol([]*ptxast.Instr{store, release, acquire, compare, read})
}

func publishedFlag(in *ptxast.Instr) string {
	switch {
	case matches(in, "st.release.gpu.global.u32", 2):
		if literal(in.Args[1], 1) {
			return address(in.Args[0])
		}
	case matches(in, "atom.release.gpu.global.exch.b32", 3),
		matches(in, "atom.acq_rel.gpu.global.exch.b32", 3):
		if reg(in.Args[0]) != "" && literal(in.Args[2], 1) {
			return address(in.Args[1])
		}
	}
	return ""
}
