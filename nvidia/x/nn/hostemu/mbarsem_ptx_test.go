package hostemu

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// An mbarOrder is the ordering an mbarrier arrive or wait has: whether it
// is .relaxed and whether its scope is .cluster, as EG_EMU_RELAXED and
// EG_EMU_SCOPE_CLUSTER bits.
type mbarOrder struct {
	op  string // "arrive" or "wait"
	sem uint
}

func (o mbarOrder) String() string {
	sem, scope := "release", "cta"
	if o.op == "wait" {
		sem = "acquire"
	}
	if o.sem&1 != 0 {
		sem = "relaxed"
	}
	if o.sem&2 != 0 {
		scope = "cluster"
	}
	return o.op + "." + sem + "." + scope
}

// ptxOrder returns the ordering of an mbarrier instruction as the PTX
// letter gives it: .release or .acquire and .cta scope unless the
// instruction names others.
func ptxOrder(in *ptxast.Instr) (mbarOrder, bool) {
	if in.Mnemonic != "mbarrier" || len(in.Mods) == 0 {
		return mbarOrder{}, false
	}
	var o mbarOrder
	switch in.Mods[0] {
	case "arrive", "arrive_drop":
		o.op = "arrive"
	case "try_wait", "test_wait":
		o.op = "wait"
	default:
		return mbarOrder{}, false
	}
	if in.HasMod("relaxed") {
		o.sem |= 1
	}
	if in.HasMod("cluster") {
		o.sem |= 2
	}
	return o, true
}

// emuSem maps the plain emulator calls to the ordering CheckHazards gives
// them; the _sem forms carry theirs in their last argument.
var emuSem = map[string]mbarOrder{
	"eg_emu_mbar_arrive":                   {"arrive", 0},
	"eg_emu_mbar_arrive_expect_tx":         {"arrive", 0},
	"eg_emu_mbar_arrive_no_complete":       {"arrive", 0},
	"eg_emu_mbar_arrive_drop":              {"arrive", 0},
	"eg_emu_mbar_arrive_drop_expect_tx":    {"arrive", 0},
	"eg_emu_mbar_arrive_drop_no_complete":  {"arrive", 0},
	"eg_emu_mbar_arrive_cluster":           {"arrive", 2},
	"eg_emu_mbar_arrive_expect_tx_cluster": {"arrive", 2},
	"eg_emu_mbar_arrive_drop_cluster":      {"arrive", 2},
	"eg_emu_mbar_arrive_multicast":         {"arrive", 0},
	"eg_emu_mbar_arrive_multicast_sem":     {"arrive", 0},
	"eg_emu_mbar_wait":                     {"wait", 0},
	"eg_emu_mbar_try_wait":                 {"wait", 0},
	"eg_emu_mbar_test_wait":                {"wait", 0},
	"eg_emu_mbar_wait_state":               {"wait", 0},
	"eg_emu_mbar_try_wait_state":           {"wait", 0},
	"eg_emu_mbar_test_wait_state":          {"wait", 0},
	"eg_emu_mbar_arrive_sem":               {"arrive", 0},
	"eg_emu_mbar_arrive_expect_tx_sem":     {"arrive", 0},
	"eg_emu_mbar_arrive_cluster_sem":       {"arrive", 0},
	"eg_emu_mbar_wait_sem":                 {"wait", 0},
	"eg_emu_mbar_try_wait_sem":             {"wait", 0},
	"eg_emu_mbar_test_wait_sem":            {"wait", 0},
}

var (
	rePositiveEmu = regexp.MustCompile(`(^|[^!])defined\s*\(?\s*EG_HOST_EMU\b|^#\s*ifdef\s+EG_HOST_EMU\b`)
	reEmuCall     = regexp.MustCompile(`\b(eg_emu_mbar_\w+)\s*\(([^;]*)\)\s*;`)
	rePTXMBar     = regexp.MustCompile(`mbarrier\.(?:arrive|arrive_drop|try_wait|test_wait)\b`)
	reCString     = regexp.MustCompile(`"((?:[^"\\]|\\.)*)"`)
)

// A conditional is a preprocessor #if on EG_HOST_EMU with its two
// branches.
type conditional struct{ cond, then, els string }

// emuConditionals returns the #if ... #else ... #endif blocks of text
// whose condition names EG_HOST_EMU, nested blocks included. A block with
// #elif is skipped.
func emuConditionals(text string) []conditional {
	type open struct {
		c      conditional
		inElse bool
		elif   bool
	}
	var stack []*open
	var out []conditional
	for _, line := range strings.Split(text, "\n") {
		dir := strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(dir, "#if"):
			stack = append(stack, &open{c: conditional{cond: dir}})
		case strings.HasPrefix(dir, "#elif") && len(stack) > 0:
			stack[len(stack)-1].elif = true
		case strings.HasPrefix(dir, "#else") && len(stack) > 0:
			stack[len(stack)-1].inElse = true
		case strings.HasPrefix(dir, "#endif") && len(stack) > 0:
			o := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if !o.elif && strings.Contains(o.c.cond, "EG_HOST_EMU") {
				out = append(out, o.c)
			}
		}
		for _, o := range stack {
			if o.inElse {
				o.c.els += line + "\n"
			} else if o != stack[len(stack)-1] || !strings.HasPrefix(dir, "#if") {
				o.c.then += line + "\n"
			}
		}
	}
	return out
}

// emuOrders returns the orderings of the mbarrier calls in emulator code.
func emuOrders(code string) []mbarOrder {
	var out []mbarOrder
	for _, m := range reEmuCall.FindAllStringSubmatch(code, -1) {
		o, ok := emuSem[m[1]]
		if !ok {
			continue
		}
		if strings.HasSuffix(m[1], "_sem") {
			args := m[2]
			last := args[strings.LastIndex(args, ",")+1:]
			if strings.Contains(last, "EG_EMU_RELAXED") {
				o.sem |= 1
			}
			if strings.Contains(last, "EG_EMU_SCOPE_CLUSTER") {
				o.sem |= 2
			}
		}
		out = append(out, o)
	}
	return out
}

// ptxOrders parses the inline assembly in code and returns the orderings
// of its mbarrier instructions.
func ptxOrders(code string) ([]mbarOrder, error) {
	// Each asm statement's template is the run of adjacent string
	// literals that starts it; the constraint strings after the first
	// colon are not PTX.
	var asm strings.Builder
	for _, stmt := range strings.Split(code, "asm")[1:] {
		end := -1
		for _, loc := range reCString.FindAllStringSubmatchIndex(stmt, -1) {
			gap := stmt[max(end, 0):loc[0]]
			if end < 0 {
				gap = strings.TrimLeft(gap, " \t\n")
				gap = strings.TrimPrefix(strings.TrimPrefix(gap, "volatile"), "__volatile__")
				gap = strings.TrimLeft(gap, " \t\n(")
			}
			if strings.TrimSpace(gap) != "" {
				break
			}
			s, err := strconv.Unquote(`"` + stmt[loc[2]:loc[3]] + `"`)
			if err != nil {
				return nil, fmt.Errorf("unquote %q: %w", stmt[loc[2]:loc[3]], err)
			}
			asm.WriteString(s)
			end = loc[1]
		}
		asm.WriteString("\n")
	}
	// A template a Go generator formats doubles its percent signs.
	body := strings.ReplaceAll(asm.String(), "%%", "%")
	body = strings.ReplaceAll(body, "%=", "0")
	if !strings.Contains(body, "mbarrier.") {
		return nil, nil
	}
	mod, err := ptxast.ParseString(".version 8.7\n.target sm_100a\n.address_size 64\n.entry k()\n{\n" + body + "\n}\n")
	if err != nil {
		return nil, err
	}
	var out []mbarOrder
	for _, f := range mod.Funcs() {
		for _, in := range ptxast.Instrs(f.Body) {
			if o, ok := ptxOrder(in); ok {
				out = append(out, o)
			}
		}
	}
	return out, nil
}

// TestMBarrierPTXMatchesEmulation ties the hazard model to the PTX it
// stands for. Kernels written for both the emulator and the GPU pair each
// emulator call with inline PTX under a conditional on EG_HOST_EMU; for
// every such pair with an mbarrier arrive or wait, the ordering
// CheckHazards gives the emulator calls must equal the orderings of the
// PTX instructions. A model stronger than the PTX hides races, so any
// difference fails, except an emulator side with no mbarrier call: the
// model then gives no edge at all, which can only report too much.
//
// The test lists the mbarrier instructions it could not pair, so the
// count of pairs is not mistaken for the tree's coverage.
func TestMBarrierPTXMatchesEmulation(t *testing.T) {
	root := filepath.Join("..", "..", "..") // the nvidia module
	pairs, files := 0, map[string]bool{}
	var unmodeled, unpaired []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if path != root && (d.Name() == "hostemu" || strings.HasPrefix(d.Name(), ".")) {
				return filepath.SkipDir
			}
			return nil
		}
		switch filepath.Ext(path) {
		case ".cu", ".cuh", ".h", ".go":
		default:
			return nil
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		text := string(b)
		total := len(rePTXMBar.FindAllString(text, -1))
		if total == 0 || !strings.Contains(text, "EG_HOST_EMU") {
			return nil
		}
		seen := 0
		for _, c := range emuConditionals(text) {
			emu, gpu := c.then, c.els
			if !rePositiveEmu.MatchString(c.cond) {
				emu, gpu = gpu, emu
			}
			got := emuOrders(emu)
			want, err := ptxOrders(gpu)
			if err != nil {
				t.Errorf("%s: parse PTX: %v\n%s", path, err, gpu)
				continue
			}
			seen += len(want)
			switch {
			case len(want) == 0 && len(got) == 0:
			case len(got) == 0:
				unmodeled = append(unmodeled, fmt.Sprintf("%s: %v", path, want))
			default:
				pairs++
				files[path] = true
				if fmt.Sprint(got) != fmt.Sprint(want) {
					t.Errorf("%s: emulator models %v, PTX is %v\nemulator: %s\nPTX: %s", path, got, want, strings.TrimSpace(emu), strings.TrimSpace(gpu))
				}
			}
		}
		if seen < total {
			unpaired = append(unpaired, fmt.Sprintf("%s: %d of %d", path, total-seen, total))
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("checked %d mbarrier pairs in %d files", pairs, len(files))
	for _, u := range unmodeled {
		t.Logf("not modeled (the emulator side has no mbarrier call): %s", u)
	}
	for _, u := range unpaired {
		t.Logf("not under an EG_HOST_EMU conditional: %s", u)
	}
	if pairs == 0 {
		t.Fatal("found no emulator and PTX mbarrier pairs")
	}
}

// TestMBarrierPTXOrder checks the tie itself: each PTX form gets the
// ordering the PTX letter gives it, so a pair whose emulator call models
// a different one is caught.
func TestMBarrierPTXOrder(t *testing.T) {
	tests := []struct {
		emu, ptx string
		match    bool
	}{
		{"eg_emu_mbar_arrive(bar);", `asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a));`, true},
		{"eg_emu_mbar_arrive(bar);", `asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(a));`, true},
		{"eg_emu_mbar_arrive(bar);", `asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(a));`, false},
		{"eg_emu_mbar_arrive_sem(bar, 1, EG_EMU_RELAXED);", `asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(a));`, true},
		{"eg_emu_mbar_arrive_cluster(bar);", `asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(a));`, true},
		// The state space is not the scope: a bare shared::cluster arrive
		// is .release.cta by the letter, which the plain cluster call does
		// not model.
		{"eg_emu_mbar_arrive_cluster(bar);", `asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(a));`, false},
		{"eg_emu_mbar_arrive_multicast(bar, 1, m);", `asm volatile("mbarrier.arrive.release.cta.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;" :: "r"(a), "r"(m));`, true},
		{"eg_emu_mbar_arrive_multicast(bar, 1, m);", `asm volatile("mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;" :: "r"(a), "r"(m));`, false},
		{"eg_emu_mbar_arrive_multicast_sem(bar, 1, m, EG_EMU_SCOPE_CLUSTER);", `asm volatile("mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;" :: "r"(a), "r"(m));`, true},
		{"eg_emu_mbar_wait(bar, p);", `asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" :: "r"(a), "r"(p) : "memory");`, true},
		{"eg_emu_mbar_wait(bar, p);", `asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" :: "r"(a), "r"(p) : "memory");`, false},
		{"eg_emu_mbar_wait_sem(bar, p, EG_EMU_RELAXED | EG_EMU_SCOPE_CLUSTER);", `asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" :: "r"(a), "r"(p) : "memory");`, true},
	}
	for _, tt := range tests {
		got := emuOrders(tt.emu)
		want, err := ptxOrders(tt.ptx)
		if err != nil {
			t.Errorf("%s: %v", tt.ptx, err)
			continue
		}
		if len(got) != 1 || len(want) != 1 {
			t.Errorf("%s / %s: emulator %v, PTX %v; want one each", tt.emu, tt.ptx, got, want)
			continue
		}
		if match := got[0] == want[0]; match != tt.match {
			t.Errorf("%s models %v, %s is %v: match = %v, want %v", tt.emu, got[0], tt.ptx, want[0], match, tt.match)
		}
	}
}

// TestMBarrierEmuSemTable checks emuSem, the table the tie tests use,
// against the model itself and against MBarrierForms. Every function in
// it must be one hazard.h intercepts; a plain function is .cluster scope
// in the table exactly when hazard.h's version of it passes
// EG_EMU_SCOPE_CLUSTER; and each MBarrierForms row that is not .relaxed
// must have the ordering emuSem gives its function. (The .relaxed rows
// record the plain functions ptxas compiles to the same SASS; the _sem
// forms model their ordering.)
func TestMBarrierEmuSemTable(t *testing.T) {
	src := string(hazardHeaderBytes)
	bodies := map[string]string{}
	for _, chunk := range strings.Split(src, "\ninline ")[1:] {
		if m := regexp.MustCompile(`^[^(]*\b(eg_emu_hazard_mbar_\w+)\(`).FindStringSubmatch(chunk); m != nil {
			bodies[m[1]] = chunk[:strings.Index(chunk, "\n}")]
		}
	}
	for name, o := range emuSem {
		hz := strings.Replace(name, "eg_emu_", "eg_emu_hazard_", 1)
		if !strings.Contains(src, "#define "+name+" "+hz+"\n") {
			t.Errorf("hazard.h does not intercept %s", name)
			continue
		}
		if strings.HasSuffix(name, "_sem") {
			continue
		}
		body, ok := bodies[hz]
		if !ok {
			t.Errorf("hazard.h has no body for %s", hz)
			continue
		}
		if cluster := strings.Contains(body, "EG_EMU_SCOPE_CLUSTER"); cluster != (o.sem&2 != 0) {
			t.Errorf("%s: hazard.h gives .cluster scope %v, emuSem %v", name, cluster, o)
		}
	}
	for _, f := range MBarrierForms {
		o, ok := emuSem[f.Func]
		if !ok || strings.Contains(f.PTX, "relaxed") {
			continue
		}
		want, err := ptxOrders(`asm("` + f.PTX + `;");`)
		if err != nil {
			t.Errorf("%s: %v", f.PTX, err)
			continue
		}
		if len(want) != 1 || want[0] != o {
			t.Errorf("MBarrierForms: %s is %v; %s models %v", f.PTX, want, f.Func, o)
		}
	}
}

// TestEmuConditionalPolarity checks which branch of a conditional on
// EG_HOST_EMU the tie tests take as the emulator's.
func TestEmuConditionalPolarity(t *testing.T) {
	for cond, emuFirst := range map[string]bool{
		"#if defined(EG_HOST_EMU)":                            true,
		"#if defined(EG_HOST_EMU) || defined(EG_EMU)":         true,
		"#ifdef EG_HOST_EMU":                                  true,
		"#ifndef EG_HOST_EMU":                                 false,
		"#if !defined(EG_HOST_EMU)":                           false,
		"#if defined(__CUDA_ARCH__) && !defined(EG_HOST_EMU)": false,
	} {
		if got := rePositiveEmu.MatchString(cond); got != emuFirst {
			t.Errorf("%s: emulator branch first = %v, want %v", cond, got, emuFirst)
		}
	}
}
