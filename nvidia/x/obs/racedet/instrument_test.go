package racedet

import (
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// census counts, with package ptx's parser rather than ptxast's, the
// shared memory loads and stores in src, and the other instructions that
// name the shared state space, apart from address arithmetic.
func census(src string) (accesses, other int, err error) {
	mod, err := ptx.ParseString(src)
	if err != nil {
		return 0, 0, err
	}
	for _, k := range mod.Kernels {
		for _, in := range k.Instructions {
			mods := strings.Split(in.Opcode, ".")[1:]
			shared := slices.ContainsFunc(mods, isSharedMod)
			switch in.Mnemonic {
			case "ld", "st":
				if slices.Contains(mods, "shared") || slices.Contains(mods, "shared::cta") {
					accesses++
				} else if shared {
					other++
				}
			case "cvta", "mapa", "isspacep", "getctarank":
			default:
				if shared {
					other++
				}
			}
		}
	}
	return accesses, other, nil
}

func isSharedMod(m string) bool { return m == "shared" || strings.HasPrefix(m, "shared::") }

// barrierSites counts, with ptx.Analyze, the bar.sync 0 and
// barrier.sync 0 sites in src.
func barrierSites(src string) (int, error) {
	sites, err := ptx.Analyze(src)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, s := range sites {
		if s.Kind != ptx.SiteBarrier {
			continue
		}
		mods := strings.Split(s.Head, ".")
		if (mods[0] != "bar" && mods[0] != "barrier") || !slices.Contains(mods, "sync") ||
			slices.Contains(mods, "warp") || slices.Contains(mods, "cluster") {
			continue
		}
		ops := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s.Text), s.Head)), ";"))
		if ops == "0" {
			n++
		}
	}
	return n, nil
}

// checkOrder reports a hook out of place in an instrumented module: each
// hooked load or store must follow the block that calls
// __racedet_access under its guard, and each hooked barrier must precede
// the block that calls __racedet_bar.
func checkOrder(m *ptxast.Module) error {
	hookCall := func(s ptxast.Stmt, fn string) *ptxast.Instr {
		b, ok := s.(*ptxast.Block)
		if !ok || len(b.Stmts) == 0 {
			return nil
		}
		in, ok := b.Stmts[len(b.Stmts)-1].(*ptxast.Instr)
		if !ok || in.Mnemonic != "call" {
			return nil
		}
		if sym, ok := in.Args[0].(*ptxast.Sym); ok && sym.Name == fn {
			return in
		}
		return nil
	}
	sameGuard := func(a, b *ptxast.Guard) bool {
		return (a == nil) == (b == nil) && (a == nil || *a == *b)
	}
	var err error
	var visit func(b *ptxast.Block)
	visit = func(b *ptxast.Block) {
		for i, s := range b.Stmts {
			if nb, ok := s.(*ptxast.Block); ok {
				visit(nb)
				continue
			}
			in, ok := s.(*ptxast.Instr)
			if !ok || err != nil {
				continue
			}
			c, cerr := classify(in)
			if cerr != nil {
				continue
			}
			switch c.kind {
			case opAccess:
				fn := hookAccess
				if c.bulk != nil {
					fn = hookBulk
				}
				if i == 0 || hookCall(b.Stmts[i-1], fn) == nil || !sameGuard(hookCall(b.Stmts[i-1], fn).Guard, in.Guard) {
					err = fmt.Errorf("line %d: %s has no access hook before it", in.Line, in.Opcode())
				}
			case opBar:
				if i+1 >= len(b.Stmts) || hookCall(b.Stmts[i+1], hookBar) == nil {
					err = fmt.Errorf("line %d: %s has no barrier hook after it", in.Line, in.Opcode())
				}
			}
		}
	}
	for _, f := range m.Funcs() {
		if f.Body != nil && !strings.HasPrefix(f.Name, racedetName) {
			visit(f.Body)
		}
	}
	return err
}

// corpus returns the litmus kernels and every .ptx file in the nvidia
// module, as ptxpass's corpus test does.
func corpus(t *testing.T) []string {
	t.Helper()
	files := []string{filepath.Join("testdata", "litmus.sm_121a.ptx")}
	err := filepath.WalkDir(filepath.Join("..", "..", ".."), func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() && (d.Name() == ".claude" || d.Name() == "fuzz") {
			return filepath.SkipDir
		}
		if !d.IsDir() && strings.HasSuffix(path, ".ptx") && !strings.Contains(path, "racedet") {
			files = append(files, path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

// ptxasPath returns the ptxas to assemble with: $RACEDET_PTXAS, or ptxas
// on $PATH, or "".
func ptxasPath() string {
	if p := os.Getenv("RACEDET_PTXAS"); p != "" {
		return p
	}
	p, _ := exec.LookPath("ptxas")
	return p
}

func assemble(t *testing.T, ptxas, arch, src string) error {
	t.Helper()
	dir := t.TempDir()
	in := filepath.Join(dir, "in.ptx")
	if err := os.WriteFile(in, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(ptxas, "-arch="+arch, "-o", filepath.Join(dir, "out.cubin"), in).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%v: %s", err, out)
	}
	return nil
}

// TestInstrumentCensus instruments every corpus module and requires the
// hooks Instrument inserts to equal the census another parser takes:
// ld/st.shared from ptx.ParseString and bar.sync 0 from ptx.Analyze.
// Every other instruction that names the shared state space must be
// counted in Uncovered. The instrumented module must print and parse
// back to itself and keep its hooks in place.
func TestInstrumentCensus(t *testing.T) {
	var files, checked, hooked, other, parseSkip int
	for _, path := range corpus(t) {
		files++
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		src := string(b)
		m, err := ptxast.Parse(b)
		if err != nil {
			parseSkip++
			continue
		}
		acc, oth, err := census(src)
		if err != nil {
			parseSkip++
			continue
		}
		bars, err := barrierSites(src)
		if err != nil {
			parseSkip++
			continue
		}
		p := &Instrument{Runtime: RuntimeTrace, Partial: true}
		if _, err := p.Run(m); err != nil {
			t.Errorf("%s: %v", path, err)
			continue
		}
		checked++
		hookedAcc, hookedBars := hookCalls(m)
		if hookedAcc != p.Accesses || hookedBars != p.Barriers {
			t.Errorf("%s: module has %d access and %d barrier hooks; Run counted %d and %d", path, hookedAcc, hookedBars, p.Accesses, p.Barriers)
		}
		hooked += hookedAcc + hookedBars
		other += oth
		ordered, uncovered := 0, 0
		for op, n := range p.Uncovered {
			mods := strings.Split(op, ".")
			if !slices.ContainsFunc(mods[1:], isSharedMod) {
				continue
			}
			if (mods[0] == "ld" || mods[0] == "st") && !slices.Contains(mods, "shared::cluster") {
				ordered += n // ordered shared accesses: in census, not hooked
				continue
			}
			uncovered += n
		}
		if hookedAcc+ordered != acc || hookedBars != bars {
			t.Errorf("%s: hooked %d accesses (+%d ordered, unhooked) and %d barriers; census %d and %d",
				path, hookedAcc, ordered, hookedBars, acc, bars)
		}
		if uncovered != oth {
			t.Errorf("%s: %d other shared instructions uncovered (%s); census %d", path, uncovered, formatCounts(p.Uncovered), oth)
		}
		if err := checkOrder(m); err != nil {
			t.Errorf("%s: %v", path, err)
		}
		out := m.String()
		m2, err := ptxast.ParseString(out)
		if err != nil {
			t.Errorf("%s: instrumented module does not parse: %v", path, err)
			continue
		}
		if m2.String() != out {
			t.Errorf("%s: instrumented module does not print back to itself", path)
		}
	}
	t.Logf("%d files: %d checked (%d hooks, %d other shared instructions), %d skipped by a parser",
		files, checked, hooked, other, parseSkip)
	if checked == 0 || hooked == 0 {
		t.Fatal("census checked nothing")
	}
}

// TestInstrumentAssembles requires every corpus module that ptxas
// assembles to assemble after instrumenting too. It needs ptxas on $PATH
// or in $RACEDET_PTXAS.
func TestInstrumentAssembles(t *testing.T) {
	ptxas := ptxasPath()
	if ptxas == "" {
		t.Skip("ptxas not found; set RACEDET_PTXAS")
	}
	var assembled, asmSkip int
	for _, path := range corpus(t) {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		m, err := ptxast.Parse(b)
		if err != nil {
			continue
		}
		p := &Instrument{Runtime: RuntimeTrace, Partial: true}
		if _, err := p.Run(m); err != nil || p.Accesses+p.Barriers == 0 {
			continue
		}
		arch := m.Target()
		if err := assemble(t, ptxas, arch, string(b)); err != nil {
			asmSkip++
			continue
		}
		if err := assemble(t, ptxas, arch, m.String()); err != nil {
			t.Errorf("%s: original assembles, instrumented does not: %v", path, err)
			continue
		}
		assembled++
	}
	t.Logf("ptxas %q: %d assembled, %d originals did not assemble", ptxas, assembled, asmSkip)
	if assembled == 0 {
		t.Fatal("no instrumented module assembled")
	}
}

// hookCalls counts the calls to __racedet_access and __racedet_bar in
// m's functions, apart from the runtime's own.
func hookCalls(m *ptxast.Module) (accesses, bars int) {
	for _, f := range m.Funcs() {
		if f.Body == nil || strings.HasPrefix(f.Name, racedetName) {
			continue
		}
		ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
			in, ok := s.(*ptxast.Instr)
			if !ok || in.Mnemonic != "call" {
				return true
			}
			switch sym, _ := in.Args[0].(*ptxast.Sym); {
			case sym == nil:
			case sym.Name == hookAccess, sym.Name == hookBulk:
				accesses++
			case sym.Name == hookBar:
				bars++
			}
			return true
		})
	}
	return accesses, bars
}

// editBlocks applies edit to the statements of every block in m's
// functions.
func editBlocks(m *ptxast.Module, edit func([]ptxast.Stmt) []ptxast.Stmt) {
	var visit func(b *ptxast.Block)
	visit = func(b *ptxast.Block) {
		for _, s := range b.Stmts {
			if nb, ok := s.(*ptxast.Block); ok {
				visit(nb)
			}
		}
		b.Stmts = edit(b.Stmts)
	}
	for _, f := range m.Funcs() {
		if f.Body != nil && !strings.HasPrefix(f.Name, racedetName) {
			visit(f.Body)
		}
	}
}

// TestInstrumentMutants edits Instrument's output on the litmus module
// and checks that the census and the ordering check catch each edit: a
// .v4 store left unhooked, and a barrier hooked before it completes.
func TestInstrumentMutants(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("testdata", "litmus.sm_121a.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	acc, _, err := census(string(b))
	if err != nil {
		t.Fatal(err)
	}
	isInstr := func(s ptxast.Stmt, pred func(*ptxast.Instr) bool) bool {
		in, ok := s.(*ptxast.Instr)
		return ok && pred(in)
	}
	mutants := []struct {
		name string
		edit func([]ptxast.Stmt) []ptxast.Stmt
	}{
		{"none", func(ss []ptxast.Stmt) []ptxast.Stmt { return ss }},
		{"skip v4 store", func(ss []ptxast.Stmt) []ptxast.Stmt {
			var out []ptxast.Stmt
			for i, s := range ss {
				if i+1 < len(ss) && isInstr(ss[i+1], func(in *ptxast.Instr) bool { return in.Mnemonic == "st" && in.HasMod("v4") }) {
					if _, ok := s.(*ptxast.Block); ok {
						continue // the store's hook
					}
				}
				out = append(out, s)
			}
			return out
		}},
		{"bar hook before barrier", func(ss []ptxast.Stmt) []ptxast.Stmt {
			for i := 0; i+1 < len(ss); i++ {
				if isInstr(ss[i], func(in *ptxast.Instr) bool { return in.Mnemonic == "bar" }) {
					if _, ok := ss[i+1].(*ptxast.Block); ok {
						ss[i], ss[i+1] = ss[i+1], ss[i]
						i++
					}
				}
			}
			return ss
		}},
	}
	for _, mut := range mutants {
		m, err := ptxast.Parse(b)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := (&Instrument{}).Run(m); err != nil {
			t.Fatal(err)
		}
		editBlocks(m, mut.edit)
		hooked, _ := hookCalls(m)
		caught := hooked != acc || checkOrder(m) != nil
		if caught != (mut.name != "none") {
			t.Errorf("%s: census %d accesses, %d hooked, ordering check %v", mut.name, acc, hooked, checkOrder(m))
		}
	}
}

const testModule = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry k(.param .u64 k_param_0)
{
	.reg .pred %%p<3>;
	.reg .b32 %%r<8>; .reg .f32 %%f<9>;
	.reg .b64 %%rd<4>;
	.shared .align 16 .b8 s[256];
	mov.u32 %%r1, %%tid.x;
	setp.eq.u32 %%p1, %%r1, 0;
	mov.u64 %%rd1, s;
	%s
	ret;
}
`

func TestInstrumentRefuses(t *testing.T) {
	tests := []struct {
		body string
		op   string
	}{
		{"atom.shared.add.u32 %r2, [s], 1;", "atom.shared.add.u32"},
		{"red.shared.add.u32 [s], 1;", "red.shared.add.u32"},
		{"cp.async.ca.shared.global [s], [%rd1], 4;", "cp.async.ca.shared.global"},
		{"cp.async.wait_all;", "cp.async.wait_all"},
		{"mbarrier.init.shared.b64 [s], 1;", "mbarrier.init.shared.b64"},
		{"bar.sync 1;", "bar.sync"},
		{"bar.sync 0, 64;", "bar.sync"},
		{"bar.arrive 1, 64;", "bar.arrive"},
		{"bar.warp.sync -1;", "bar.warp.sync"},
		{"barrier.cluster.arrive;", "barrier.cluster.arrive"},
		{"ld.shared::cluster.u32 %r2, [%r1];", "ld.shared::cluster.u32"},
		{"st.shared::cluster.u32 [%r1], %r2;", "st.shared::cluster.u32"},
		{"ld.u32 %r2, [%rd1];", "ld.u32"},
		{"st.u32 [%rd1], %r2;", "st.u32"},
		{"ld.acquire.cta.shared.u32 %r2, [s];", "ld.acquire.cta.shared.u32"},
		{"st.bulk.weak.shared::cta [s], 16, 0;", "st.bulk.weak.shared::cta"},
		{"wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%r1], {%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, 16;",
			"wmma.store.d.sync.aligned.row.m16n16k16.shared.f32"},
		{"wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%r2, %r3, %r4, %r5, %r6, %r7, %r1, %r1}, [%r1], 16;",
			"wmma.load.a.sync.aligned.row.m16n16k16.shared.f16"},
		{"wmma.store.d.sync.aligned.row.m16n16k16.f32 [%rd1], {%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, 16;",
			"wmma.store.d.sync.aligned.row.m16n16k16.f32"},
		{"tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%r1], %rd1;",
			"tensormap.replace.tile.global_address.shared::cta.b1024.b64"},
		{"tensormap.replace.tile.global_address.b1024.b64 [%rd1], %rd1;",
			"tensormap.replace.tile.global_address.b1024.b64"},
		{"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r2];",
			"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128"},
		{"fence.proxy.async.shared::cta;", "fence.proxy.async.shared::cta"},
	}
	for _, tt := range tests {
		t.Run(tt.op, func(t *testing.T) {
			src := fmt.Sprintf(testModule, tt.body)
			m, err := ptxast.ParseString(src)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := (&Instrument{}).Run(m); err == nil {
				t.Errorf("%s instrumented without error", tt.body)
			}
			m, _ = ptxast.ParseString(src)
			p := &Instrument{Partial: true}
			if _, err := p.Run(m); err != nil {
				t.Fatalf("Partial: %v", err)
			}
			if p.Uncovered[tt.op] != 1 || p.Accesses+p.Barriers != 0 {
				t.Errorf("Partial: uncovered %v, %d hooks; want %s once and no hooks", p.Uncovered, p.Accesses+p.Barriers, tt.op)
			}
		})
	}
}

// TestInstrumentHooks checks the hook Instrument writes for each address
// form, and that a guarded access's hook runs under its guard.
func TestInstrumentHooks(t *testing.T) {
	tests := []struct {
		body string
		want []string // the hook's statements, in order, without the .param declarations
	}{
		{"@%p1 st.shared.u32 [%r1+4], %r2;", []string{
			"add.u32 %racedet_addr, %r1, 4;",
			"st.param.b32 [racedet_p0], %racedet_addr;", "st.param.b32 [racedet_p1], 4;",
			"st.param.b32 [racedet_p2], 2;", "st.param.b32 [racedet_p3], 14;",
			"@%p1 call __racedet_access, (racedet_p0, racedet_p1, racedet_p2, racedet_p3);"}},
		{"@!%p1 ld.shared.v4.u32 {%r2, %r3, %r4, %r5}, [%rd1];", []string{
			"cvt.u32.u64 %racedet_addr, %rd1;", "add.u32 %racedet_addr, %racedet_addr, 0;",
			"st.param.b32 [racedet_p0], %racedet_addr;", "st.param.b32 [racedet_p1], 16;",
			"st.param.b32 [racedet_p2], 1;", "st.param.b32 [racedet_p3], 14;",
			"@!%p1 call __racedet_access, (racedet_p0, racedet_p1, racedet_p2, racedet_p3);"}},
		{"st.volatile.shared.b8 [s+9], %r2;", []string{
			"mov.u32 %racedet_addr, s;", "add.u32 %racedet_addr, %racedet_addr, 9;",
			"st.param.b32 [racedet_p0], %racedet_addr;", "st.param.b32 [racedet_p1], 1;",
			"st.param.b32 [racedet_p2], 2;", "st.param.b32 [racedet_p3], 14;",
			"call __racedet_access, (racedet_p0, racedet_p1, racedet_p2, racedet_p3);"}},
		{"st.bulk.weak.shared::cta [%r1], 1024, 0;", []string{
			"add.u32 %racedet_addr, %r1, 0;",
			"st.param.b32 [racedet_p0], %racedet_addr;", "st.param.b32 [racedet_p1], 1024;",
			"st.param.b32 [racedet_p2], 14;",
			"call __racedet_bulk, (racedet_p0, racedet_p1, racedet_p2);"}},
		{"@%p1 st.bulk.shared::cta [%rd1+16], %rd2, 0;", []string{
			"cvt.u32.u64 %racedet_addr, %rd1;", "add.u32 %racedet_addr, %racedet_addr, 16;",
			"cvt.u32.u64 %racedet_size, %rd2;",
			"st.param.b32 [racedet_p0], %racedet_addr;", "st.param.b32 [racedet_p1], %racedet_size;",
			"st.param.b32 [racedet_p2], 14;",
			"@%p1 call __racedet_bulk, (racedet_p0, racedet_p1, racedet_p2);"}},
	}
	for _, tt := range tests {
		m, err := ptxast.ParseString(fmt.Sprintf(testModule, tt.body))
		if err != nil {
			t.Fatal(err)
		}
		p := &Instrument{}
		if _, err := p.Run(m); err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, s := range m.Func("k").Body.Stmts {
			if b, ok := s.(*ptxast.Block); ok {
				for _, x := range b.Stmts {
					if in, ok := x.(*ptxast.Instr); ok {
						got = append(got, strings.Join(strings.Fields(in.String()), " "))
					}
				}
			}
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s:\n got %q\nwant %q", tt.body, got, tt.want)
		}
	}
}

// TestInstrumentIgnores checks that instructions that do not access
// shared memory pass through: no error, no hook, nothing uncovered.
func TestInstrumentIgnores(t *testing.T) {
	for _, body := range []string{
		"cvta.to.shared.u64 %rd2, %rd1;",
		"cvta.shared.u64 %rd2, %rd1;",
		"isspacep.shared.pred %p2, %rd1;",
		"mapa.shared::cluster.u32 %r2, %r1, 1;",
		"wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r2, %r3, %r4, %r5, %r6, %r7, %r1, %r1}, [%rd1], 16;",
		"ld.global.u32 %r2, [%rd1];",
	} {
		m, err := ptxast.ParseString(fmt.Sprintf(testModule, body))
		if err != nil {
			t.Fatalf("%s: %v", body, err)
		}
		p := &Instrument{}
		if _, err := p.Run(m); err != nil {
			t.Errorf("%s: %v", body, err)
			continue
		}
		if p.Accesses+p.Barriers != 0 || len(p.Uncovered) != 0 {
			t.Errorf("%s: %d hooks, uncovered %v; want none", body, p.Accesses+p.Barriers, p.Uncovered)
		}
	}
}

// TestInstrumentStBulk instruments the st.bulk fixtures of ptxhazard's
// shared-memory race rows 53 and 54: each st.bulk gets one bulk hook
// that logs its address and size, and nothing is left uncovered.
func TestInstrumentStBulk(t *testing.T) {
	const dir = "../../../internal/cudahazard/ptxhazard/testdata/smemrace"
	tests := []struct {
		file string
		size string // the size operand the hook passes
	}{
		{"row53_stbulk_alias.ptx", "1024"},
		{"row53_stbulk_alias_fixed.ptx", "1024"},
		{"row54_stbulk_fill.ptx", "2048"},
		{"row54_stbulk_fill_fixed.ptx", "2048"},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			b, err := os.ReadFile(filepath.Join(dir, tt.file))
			if err != nil {
				t.Fatal(err)
			}
			m, err := ptxast.Parse(b)
			if err != nil {
				t.Fatal(err)
			}
			p := &Instrument{Runtime: RuntimeTrace}
			if _, err := p.Run(m); err != nil {
				t.Fatal(err)
			}
			if err := checkOrder(m); err != nil {
				t.Error(err)
			}
			var sizes []string
			for _, f := range m.Funcs() {
				if f.Body == nil || strings.HasPrefix(f.Name, racedetName) {
					continue
				}
				ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
					blk, ok := s.(*ptxast.Block)
					if !ok || hookCallIn(blk, hookBulk) == nil {
						return true
					}
					for _, x := range blk.Stmts {
						if in, ok := x.(*ptxast.Instr); ok && in.Mnemonic == "st" && in.HasMod("param") {
							if a, ok := in.Args[0].(*ptxast.Addr); ok && a.Base.(*ptxast.Sym).Name == "racedet_p1" {
								sizes = append(sizes, ptxast.FormatOperand(in.Args[1]))
							}
						}
					}
					return true
				})
			}
			if !slices.Equal(sizes, []string{tt.size}) {
				t.Errorf("bulk hook sizes %q, want [%s]", sizes, tt.size)
			}
		})
	}
}

// hookCallIn returns the call to fn that ends b, or nil.
func hookCallIn(b *ptxast.Block, fn string) *ptxast.Instr {
	if len(b.Stmts) == 0 {
		return nil
	}
	in, ok := b.Stmts[len(b.Stmts)-1].(*ptxast.Instr)
	if !ok || in.Mnemonic != "call" {
		return nil
	}
	if sym, ok := in.Args[0].(*ptxast.Sym); ok && sym.Name == fn {
		return in
	}
	return nil
}
