// The .litmus files under testdata/lachesis are copied unchanged from
// Lachesis (https://github.com/builtin-pb/lachesis, commit bff6b9f7),
// Copyright 2026 the Lachesis authors, licensed under the Apache License,
// Version 2.0 (testdata/lachesis/LICENSE). verdicts.tsv is ours.

package ptxdrf

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// A litmus is a Lachesis litmus test (see litmus_test.go for the
// licence): one CTA's threads, each with its own instruction list.
type litmus struct {
	name    string
	expect  string // the expect line, without "expect "
	program string // the program line, "bad" or "clean", or ""
	status  string
	block   int
	arch    int
	decls   []string // module-level declarations (decl lines)
	locals  []string // kernel-level declarations (local lines)
	params  []string // kernel parameters (decl .param lines)
	threads []litmusThread
	multi   bool // has grid or cluster lines
}

type litmusThread struct {
	cta, tid int
	body     []string
}

// parseLitmus parses the litmus format.
func parseLitmus(src string) (*litmus, error) {
	l := &litmus{}
	var cur *litmusThread
	sc := bufio.NewScanner(strings.NewReader(src))
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if line[0] == ' ' || line[0] == '\t' {
			if cur == nil {
				return nil, fmt.Errorf("instruction outside a thread: %q", line)
			}
			cur.body = append(cur.body, strings.TrimSpace(line))
			continue
		}
		cur = nil
		kw, rest, _ := strings.Cut(line, " ")
		switch kw {
		case "name":
			l.name = rest
		case "expect":
			l.expect = rest
		case "program":
			l.program, _, _ = strings.Cut(rest, " ")
		case "status":
			l.status = rest
		case "block":
			n, err := strconv.Atoi(strings.Fields(rest)[0])
			if err != nil {
				return nil, fmt.Errorf("block: %w", err)
			}
			l.block = n
		case "arch":
			n, err := strconv.Atoi(strings.Fields(rest)[0])
			if err != nil {
				return nil, fmt.Errorf("arch: %w", err)
			}
			l.arch = n
		case "decl":
			if strings.HasPrefix(rest, ".param") {
				l.params = append(l.params, rest)
			} else {
				l.decls = append(l.decls, rest)
			}
		case "local":
			l.locals = append(l.locals, rest)
		case "grid", "cluster":
			l.multi = true
		case "thread":
			f := strings.Fields(rest)
			if len(f) != 2 {
				return nil, fmt.Errorf("thread line %q", line)
			}
			c, err1 := strconv.Atoi(f[0])
			t, err2 := strconv.Atoi(f[1])
			if err1 != nil || err2 != nil {
				return nil, fmt.Errorf("thread line %q", line)
			}
			l.threads = append(l.threads, litmusThread{cta: c, tid: t})
			cur = &l.threads[len(l.threads)-1]
		case "directive", "tensormap":
			return nil, fmt.Errorf("%s lines are not supported", kw)
		}
	}
	return l, sc.Err()
}

// bad reports the program's label: true for a bad program, false for a
// clean one, and ok false when the test labels only an outcome.
func (l *litmus) bad() (bad, ok bool) {
	switch {
	case l.program == "bad":
		return true, true
	case l.program == "clean":
		return false, true
	case strings.HasPrefix(l.expect, "bad"):
		return true, true
	}
	return false, false
}

var (
	litmusReg   = regexp.MustCompile(`%[A-Za-z_][A-Za-z0-9_]*`)
	litmusLabel = regexp.MustCompile(`^([A-Za-z_$][A-Za-z0-9_$]*):$`)
	litmusRange = regexp.MustCompile(`(%[A-Za-z_][A-Za-z_]*)<(\d+)>`)
)

var litmusSpecial = []string{"%tid", "%ntid", "%laneid", "%warpid", "%nwarpid", "%ctaid", "%nctaid",
	"%smid", "%nsmid", "%gridid", "%clock", "%clock64", "%globaltimer", "%lanemask_eq", "%lanemask_le",
	"%lanemask_lt", "%lanemask_ge", "%lanemask_gt", "%dynamic_smem_size", "%total_smem_size",
	"%cluster_ctarank", "%cluster_nctarank", "%clusterid", "%nclusterid", "%cluster_ctaid", "%cluster_nctaid",
	"%is_explicit_cluster"}

// ptx returns l as one entry kernel: each listed thread becomes a branch
// on %tid.x to its instructions, with its labels renamed apart, and
// unlisted threads exit at once. Registers the test does not declare
// are declared by their prefix: %p .pred, %rd .b64, %rs .b16, %fd .f64,
// %f .f32, others .b32.
func (l *litmus) ptx() (string, error) {
	if l.multi {
		return "", fmt.Errorf("more than one CTA")
	}
	for _, t := range l.threads {
		if t.cta != 0 {
			return "", fmt.Errorf("thread in CTA %d", t.cta)
		}
	}
	n := l.block
	if n == 0 {
		for _, t := range l.threads {
			n = max(n, t.tid+1)
		}
	}
	target := "sm_90a"
	if l.arch >= 100 {
		target = fmt.Sprintf("sm_%da", l.arch)
	}
	declared := map[string]bool{}
	ranges := map[string]int{}
	for _, d := range l.locals {
		if !strings.HasPrefix(d, ".reg") {
			continue
		}
		for _, m := range litmusRange.FindAllStringSubmatch(d, -1) {
			k, _ := strconv.Atoi(m[2])
			ranges[m[1]] = k
		}
		for _, r := range litmusReg.FindAllString(litmusRange.ReplaceAllString(d, ""), -1) {
			declared[r] = true
		}
	}
	isDeclared := func(r string) bool {
		if declared[r] || slices.Contains(litmusSpecial, r) {
			return true
		}
		for p, k := range ranges {
			if i, err := strconv.Atoi(strings.TrimPrefix(r, p)); err == nil && strings.HasPrefix(r, p) && i < k {
				return true
			}
		}
		return false
	}
	var regs []string
	seen := map[string]bool{}
	var body strings.Builder
	for i, t := range l.threads {
		fmt.Fprintf(&body, "\tsetp.eq.u32 %%lp%d, %%ltid, %d;\n\t@%%lp%d bra $T%d_%d;\n", i, t.tid, i, t.tid, i)
	}
	body.WriteString("\tret;\n")
	for i, t := range l.threads {
		labels := map[string]string{}
		for _, in := range t.body {
			if m := litmusLabel.FindStringSubmatch(in); m != nil {
				labels[m[1]] = fmt.Sprintf("$L%d_%s", i, strings.TrimPrefix(m[1], "$"))
			}
		}
		fmt.Fprintf(&body, "$T%d_%d:\n", t.tid, i)
		for _, in := range t.body {
			if m := litmusLabel.FindStringSubmatch(in); m != nil {
				fmt.Fprintf(&body, "%s:\n", labels[m[1]])
				continue
			}
			if in == "{" || in == "}" || strings.HasPrefix(in, ".reg") {
				fmt.Fprintf(&body, "\t%s\n", in)
				continue
			}
			for _, r := range litmusReg.FindAllString(in, -1) {
				if base, _, _ := strings.Cut(r, "."); !isDeclared(base) && !seen[base] {
					seen[base] = true
					regs = append(regs, base)
				}
			}
			f := strings.Fields(strings.TrimSuffix(in, ";"))
			for j, x := range f {
				if lb, ok := labels[strings.TrimSuffix(x, ";")]; ok && j > 0 && strings.HasPrefix(f[j-1], "bra") {
					f[j] = lb
				}
			}
			fmt.Fprintf(&body, "\t%s;\n", strings.Join(f, " "))
		}
		body.WriteString("\tret;\n")
	}
	var b strings.Builder
	fmt.Fprintf(&b, ".version 8.8\n.target %s\n.address_size 64\n", target)
	for _, d := range l.decls {
		fmt.Fprintf(&b, "%s\n", d)
	}
	ps := make([]string, len(l.params))
	for i, p := range l.params {
		ps[i] = "\t" + strings.TrimSuffix(p, ";")
	}
	fmt.Fprintf(&b, ".visible .entry k(\n%s\n)\n.reqntid %d, 1, 1\n{\n", strings.Join(ps, ",\n"), n)
	fmt.Fprintf(&b, "\t.reg .pred %%lp<%d>;\n\t.reg .b32 %%ltid;\n", len(l.threads)+1)
	for _, d := range l.locals {
		fmt.Fprintf(&b, "\t%s\n", d)
	}
	for _, r := range regs {
		typ := ".b32"
		switch {
		case strings.HasPrefix(r, "%rd"):
			typ = ".b64"
		case strings.HasPrefix(r, "%rs"):
			typ = ".b16"
		case strings.HasPrefix(r, "%fd"):
			typ = ".f64"
		case strings.HasPrefix(r, "%f"):
			typ = ".f32"
		case strings.HasPrefix(r, "%p"):
			typ = ".pred"
		}
		fmt.Fprintf(&b, "\t.reg %s %s;\n", typ, r)
	}
	b.WriteString("\tmov.u32 %ltid, %tid.x;\n")
	b.WriteString(body.String())
	b.WriteString("}\n")
	return b.String(), nil
}

// TestLachesisPort checks the Lachesis one-CTA litmus tests in
// testdata/lachesis, copied unchanged with their licence, against the
// verdicts recorded in verdicts.tsv. Each is a test whose program the
// file labels bad or clean (by its program line, or "expect bad") and
// on which ptxdrf decides. A clean program must never be a race. A bad
// program that is not a race must say why: its fault is outside
// shared-memory races, or the reading is disputed.
func TestLachesisPort(t *testing.T) {
	b, err := os.ReadFile("testdata/lachesis/verdicts.tsv")
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Split(line, "\t")
		if len(f) != 3 {
			t.Fatalf("verdicts.tsv line %q", line)
		}
		file, want, why := f[0], f[1], f[2]
		t.Run(strings.TrimSuffix(file, ".litmus"), func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("testdata/lachesis", file))
			if err != nil {
				t.Fatal(err)
			}
			l, err := parseLitmus(string(src))
			if err != nil {
				t.Fatal(err)
			}
			bad, ok := l.bad()
			if !ok {
				t.Fatal("the test labels no program")
			}
			ptx, err := l.ptx()
			if err != nil {
				t.Fatal(err)
			}
			rs, err := Check([]byte(ptx), Options{Solver: solver(t), ElectLowest: true})
			if err != nil {
				t.Fatal(err)
			}
			r := rs[0]
			label := map[bool]string{true: "bad", false: "clean"}[bad]
			counts[label+" "+r.Verdict.String()]++
			if r.Verdict.String() != want {
				t.Errorf("verdict %v, want %s; races %+v; faults %v; unknown %v", r.Verdict, want, r.Races, r.Faults, r.Unknown)
			}
			if !bad && r.Verdict == Racy {
				t.Errorf("clean program reported as a race: %+v", r.Races)
			}
			if bad && want != "race" && why == "" {
				t.Errorf("bad program recorded as %s with no reason", want)
			}
		})
	}
	t.Logf("%v", counts)
}

// semSignal matches a global store or atomic that may signal another
// CTA.
var semSignal = regexp.MustCompile(`^(@\S+ )?(st\.(release|relaxed|volatile)|atom|red)\S*global`)

// ctaPTX returns the threads of one CTA of a two-CTA test as a
// one-CTA kernel, and whether they store or update global memory with
// an instruction that may signal the other CTA.
func ctaPTX(l *litmus, cta int) (src string, signals bool, err error) {
	m := *l
	m.multi = false
	m.threads = nil
	for _, t := range l.threads {
		if t.cta != cta {
			continue
		}
		t.cta = 0
		m.threads = append(m.threads, t)
		for _, in := range t.body {
			if semSignal.MatchString(in) {
				signals = true
			}
		}
	}
	m.block = 0
	src, err = m.ptx()
	return src, signals, err
}

// TestLachesisHandoff checks the two-CTA Lachesis tests with status
// HW+ (seen on hardware) against CheckTileHandoff. Each CTA is one
// side: the one that signals is the producer. handoff.tsv records the
// verdict and finding kinds. A clean program reported as a race, a bad
// program not reported as one, and a bad program whose findings are
// only semaphore-mismatch or no-tile-access must give a reason.
func TestLachesisHandoff(t *testing.T) {
	b, err := os.ReadFile("testdata/lachesis/handoff.tsv")
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, line := range strings.Split(strings.TrimRight(string(b), "\n"), "\n") {
		if strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Split(line, "\t")
		if len(f) != 4 {
			t.Fatalf("handoff.tsv line %q", line)
		}
		file, want, wantKinds, why := f[0], f[1], f[2], f[3]
		t.Run(strings.TrimSuffix(file, ".litmus"), func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("testdata/lachesis", file))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(src), "\nstatus HW+") {
				t.Fatal("status is not HW+")
			}
			l, err := parseLitmus(string(src))
			if err != nil {
				t.Fatal(err)
			}
			bad, ok := l.bad()
			if !ok {
				t.Fatal("the test labels no program")
			}
			s0, sig0, err := ctaPTX(l, 0)
			if err != nil {
				t.Fatal(err)
			}
			s1, sig1, err := ctaPTX(l, 1)
			if err != nil {
				t.Fatal(err)
			}
			prod, cons := s0, s1
			if sig1 && !sig0 {
				prod, cons = s1, s0
			}
			r, err := CheckTileHandoff([]byte(prod), []byte(cons), HandoffOptions{})
			if err != nil {
				t.Fatal(err)
			}
			var kinds []string
			shapeOnly := true
			for _, f := range r.Findings {
				kinds = append(kinds, string(f.Kind))
				if f.Kind != FindingSemaphoreMismatch && f.Kind != FindingNoTileAccess {
					shapeOnly = false
				}
			}
			label := map[bool]string{true: "bad", false: "clean"}[bad]
			counts[label+" "+r.Verdict.String()]++
			if r.Verdict.String() != want || strings.Join(kinds, ",") != wantKinds {
				t.Errorf("verdict %v, kinds %v; want %s, %s; findings %+v", r.Verdict, kinds, want, wantKinds, r.Findings)
			}
			switch {
			case !bad && r.Verdict == Racy && why == "":
				t.Errorf("clean program reported as a race with no reason: %+v", r.Findings)
			case bad && r.Verdict != Racy && why == "":
				t.Errorf("bad program recorded as %v with no reason", r.Verdict)
			case bad && r.Verdict == Racy && shapeOnly && why == "":
				t.Errorf("bad program's findings %v do not name its bug, and no reason is given", kinds)
			}
		})
	}
	t.Logf("%v", counts)
}
