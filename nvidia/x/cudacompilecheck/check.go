package cudacompilecheck

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// A TU is a CUDA translation unit to compile for one target.
type TU struct {
	Source []byte
	Arch   string   // exact target, such as "sm_121a"
	Flags  []string // extra nvcc flags, such as "-std=c++20"

	// Probes are entry functions appended to Source, each calling device
	// code that no kernel in Source instantiates or calls, so that ptxas
	// reports its resources and its SASS can be checked.
	Probes []Probe

	// Budgets bounds each function by mangled name, or by Probe name.
	// Every entry function the compiler reports must have a budget, and
	// every budget must name a function the compiler reported.
	Budgets map[string]Budget

	// CompileTime bounds the compiler's wall-clock time; zero is no bound.
	CompileTime time.Duration
}

// A Probe is a generated entry function:
//
//	extern "C" __global__ void Name(Params) { Body }
type Probe struct {
	Name   string
	Params string
	Body   string
}

// A Budget bounds one function's resources. Every field is a maximum, and
// a zero field is a maximum of zero: Budget{Registers: 64} admits no
// stack, no spills and no static shared memory. [BudgetOf] gives the
// budget a function exactly meets, for recording a golden.
type Budget struct {
	Registers   int // per thread; entry functions only
	StackFrame  int // bytes per thread
	SpillStores int // bytes
	SpillLoads  int // bytes
	SharedMem   int // static bytes per block; entry functions only

	// DynamicSharedMem is the dynamic shared memory, in bytes per block,
	// that the kernel's launches request; entry functions only. Check
	// refuses an entry whose static plus dynamic shared memory exceeds the
	// target's opt-in limit per block, and one whose static shared memory
	// alone exceeds the static limit, whatever SharedMem allows: nvcc and
	// ptxas accept both, and the launch is what fails.
	DynamicSharedMem int

	// Opcodes are SASS mnemonics an entry function's code section must
	// contain, matched as [cudasass.Disassembly.AssertOpcodes] matches
	// them. The section includes the device functions the entry calls, so
	// a device function's opcodes are checked through a Probe that calls
	// it; a device function's budget may not name any.
	Opcodes []string
}

// BudgetOf returns the budget f exactly meets, without opcodes.
func BudgetOf(f *ptxasinfo.Function) Budget {
	return Budget{
		Registers:   f.Registers,
		StackFrame:  f.StackFrame,
		SpillStores: f.SpillStores,
		SpillLoads:  f.SpillLoads,
		SharedMem:   f.SharedMem,
	}
}

// source returns the text compiled for tu: Source followed by its probes.
// Without probes it is Source exactly, so that a caller can reproduce
// Result.Source from the text it compiled.
func (tu *TU) source() ([]byte, error) {
	var b bytes.Buffer
	b.Write(tu.Source)
	if len(tu.Probes) > 0 && len(tu.Source) > 0 && !bytes.HasSuffix(tu.Source, []byte("\n")) {
		b.WriteByte('\n')
	}
	seen := map[string]bool{}
	for _, p := range tu.Probes {
		if !isIdent(p.Name) {
			return nil, fmt.Errorf("probe name %q is not a C identifier", p.Name)
		}
		if seen[p.Name] {
			return nil, fmt.Errorf("probe %s defined twice", p.Name)
		}
		seen[p.Name] = true
		fmt.Fprintf(&b, "extern \"C\" __global__ void %s(%s) { %s }\n", p.Name, p.Params, p.Body)
	}
	return b.Bytes(), nil
}

func isIdent(s string) bool {
	if s == "" || s[0] >= '0' && s[0] <= '9' {
		return false
	}
	for _, c := range s {
		if !(c == '_' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9') {
			return false
		}
	}
	return true
}

// A Report is a checked compilation.
type Report struct {
	Result *Result
	PTXAS  *ptxasinfo.Report
	SASS   *cudasass.Disassembly
}

// Check parses res and checks it against tu's budgets. It returns the
// parsed report with an error joining every violation.
func Check(tu *TU, res *Result) (*Report, error) {
	rep, err := ptxasinfo.Parse(bytes.NewReader(res.PTXAS))
	if err != nil {
		return nil, fmt.Errorf("check %s: %w", tu.Arch, err)
	}
	sass, err := cudasass.Parse(bytes.NewReader(res.SASS))
	if err != nil {
		return nil, fmt.Errorf("check %s: sass: %w", tu.Arch, err)
	}
	r := &Report{Result: res, PTXAS: rep, SASS: sass}
	var errs []error
	for _, e := range rep.Errors {
		errs = append(errs, fmt.Errorf("ptxas: %s", e))
	}
	found := map[string]bool{}
	for _, f := range rep.Functions() {
		if f.Arch != tu.Arch {
			errs = append(errs, fmt.Errorf("%s: compiled for %q, want %s", f.Name, f.Arch, tu.Arch))
			continue
		}
		found[f.Name] = true
		b, ok := tu.Budgets[f.Name]
		if !ok {
			if f.Entry {
				errs = append(errs, fmt.Errorf("%s: no budget (%s)", f.Name, describe(BudgetOf(f))))
			}
			continue
		}
		errs = append(errs, over(f, b)...)
		if f.Entry {
			errs = append(errs, sharedLimits(tu.Arch, f, b)...)
		} else if b.DynamicSharedMem != 0 {
			errs = append(errs, fmt.Errorf("%s: dynamic shared memory budgeted for a device function", f.Name))
		}
		switch {
		case len(b.Opcodes) > 0 && !f.Entry:
			errs = append(errs, fmt.Errorf("%s: opcodes budgeted for a device function; budget them on a probe that calls it", f.Name))
		case len(b.Opcodes) > 0:
			if err := sass.AssertOpcodes(f.Name, b.Opcodes, nil); err != nil {
				errs = append(errs, fmt.Errorf("%s: sass: %w", f.Name, err))
			}
		}
	}
	names := make([]string, 0, len(tu.Budgets))
	for name := range tu.Budgets {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		if !found[name] {
			errs = append(errs, fmt.Errorf("%s: budgeted but not compiled", name))
		}
	}
	if tu.CompileTime > 0 && res.Elapsed > tu.CompileTime {
		errs = append(errs, fmt.Errorf("compile time %v, budget %v", res.Elapsed.Round(time.Millisecond), tu.CompileTime))
	}
	return r, errors.Join(errs...)
}

// over returns an error for each resource of f above b.
func over(f *ptxasinfo.Function, b Budget) []error {
	var errs []error
	check := func(what string, got, max int) {
		if got > max {
			errs = append(errs, fmt.Errorf("%s: %d %s, budget %d", f.Name, got, what, max))
		}
	}
	check("registers", f.Registers, b.Registers)
	check("bytes stack frame", f.StackFrame, b.StackFrame)
	check("bytes spill stores", f.SpillStores, b.SpillStores)
	check("bytes spill loads", f.SpillLoads, b.SpillLoads)
	check("bytes smem", f.SharedMem, b.SharedMem)
	return errs
}

// sharedLimits returns an error for each shared memory limit of arch that
// entry function f, launched with b's dynamic shared memory, exceeds.
func sharedLimits(arch string, f *ptxasinfo.Function, b Budget) []error {
	static, optin, err := SharedLimits(arch)
	if err != nil {
		return []error{fmt.Errorf("%s: %w", f.Name, err)}
	}
	var errs []error
	if f.SharedMem > static {
		errs = append(errs, fmt.Errorf("%s: %d bytes static smem, above the %d-byte static limit of %s", f.Name, f.SharedMem, static, arch))
	}
	if total := f.SharedMem + b.DynamicSharedMem; total > optin {
		errs = append(errs, fmt.Errorf("%s: %d bytes smem (%d static + %d dynamic), above the %d-byte opt-in limit per block of %s",
			f.Name, total, f.SharedMem, b.DynamicSharedMem, optin, arch))
	}
	return errs
}

// SharedLimits returns the shared memory one block of a kernel compiled
// for arch may use: at most static bytes declared statically, and at most
// optin bytes in all, static plus dynamic, once the kernel opts in. The
// values come from the cudadevicetable profile of arch's architecture.
func SharedLimits(arch string) (static, optin int, err error) {
	n := strings.TrimPrefix(cudadevicetable.Normalize(arch), "sm_")
	if len(n) < 2 {
		return 0, 0, fmt.Errorf("no shared memory limits for %q", arch)
	}
	major, err1 := strconv.Atoi(n[:len(n)-1])
	minor, err2 := strconv.Atoi(n[len(n)-1:])
	if err1 != nil || err2 != nil {
		return 0, 0, fmt.Errorf("no shared memory limits for %q", arch)
	}
	p, err := cudadevicetable.LookupProfile(cudadevicetable.TargetName(major, minor))
	if err != nil {
		return 0, 0, fmt.Errorf("shared memory limits for %s: %w", arch, err)
	}
	return int(p.SharedPerBlock.Value), int(p.SharedPerBlockOptin.Value), nil
}

func describe(b Budget) string {
	var s []string
	add := func(n int, what string) {
		if n != 0 {
			s = append(s, fmt.Sprintf("%d %s", n, what))
		}
	}
	add(b.Registers, "registers")
	add(b.StackFrame, "bytes stack frame")
	add(b.SpillStores, "bytes spill stores")
	add(b.SpillLoads, "bytes spill loads")
	add(b.SharedMem, "bytes smem")
	add(b.DynamicSharedMem, "bytes dynamic smem")
	if len(s) == 0 {
		return "no resources"
	}
	return strings.Join(s, ", ")
}
