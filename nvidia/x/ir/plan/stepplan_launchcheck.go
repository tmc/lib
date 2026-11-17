package plan

import (
	"fmt"
	"strconv"
	"strings"
)

// A Launch is one kernel launch as a profiler recorded it, such as a CUPTI
// kernel activity stepplanRecord.
type Launch struct {
	Name        string // mangled, demangled or plain kernel name
	Grid, Block [3]uint32
}

// A Divergence is the first point at which recorded launches leave a plan.
type Divergence struct {
	Op     int // index of the plan op, or len(plan) for an unplanned launch
	Launch int // index of the launch, or len(launches) for a missing one

	// Field is what differs: "kernel", "grid" or "block" when both sides
	// have an entry, "missing" when the launches ended before the plan, and
	// "extra" when they continued past it.
	Field string

	Want *LaunchOp // nil for "extra"
	Got  *Launch   // nil for "missing"
}

func (d *Divergence) Error() string {
	switch d.Field {
	case "missing":
		return fmt.Sprintf("op %d (%s %s): no launch after %d launches", d.Op, d.Want.Stage, d.Want.Kernel, d.Launch)
	case "extra":
		return fmt.Sprintf("launch %d (%s): past the end of the %d-op plan", d.Launch, d.Got.Name, d.Op)
	case "grid":
		return fmt.Sprintf("op %d (%s %s), launch %d: grid %v, plan says %v", d.Op, d.Want.Stage, d.Want.Kernel, d.Launch, d.Got.Grid, d.Want.Grid)
	case "block":
		return fmt.Sprintf("op %d (%s %s), launch %d: block %v, plan says %v", d.Op, d.Want.Stage, d.Want.Kernel, d.Launch, d.Got.Block, d.Want.Block)
	}
	return fmt.Sprintf("op %d (%s), launch %d: kernel %s, plan says %s", d.Op, d.Want.Stage, d.Launch, d.Got.Name, d.Want.Kernel)
}

// LibraryOp reports whether op is carried out by a library rather than a
// kernel of its own: its Kernel names the library and the call, as in
// "cublaslt:qkv" or "allreduce:attn". A library op launches kernels whose
// names, count and geometry the plan does not know, possibly none.
func LibraryOp(op LaunchOp) bool { return strings.Contains(op.Kernel, ":") }

// CheckLaunches compares launches, in launch order, with the ops of a
// plan, such as one step's ops from [LowerStep], and returns the first
// divergence, or nil if the launches carry out the plan.
//
// Every op but a [LibraryOp] must match one launch of the same kernel with
// the same grid and block. A kernel name matches if it is equal to the
// op's Kernel or is a mangled or demangled C++ name whose function
// identifier is. A library op matches the run of launches, possibly empty,
// that follows the previous op and names no kernel of the plan.
func CheckLaunches(plan []LaunchOp, launches []Launch) *Divergence {
	planned := map[string]bool{}
	for _, op := range plan {
		if !LibraryOp(op) {
			planned[op.Kernel] = true
		}
	}
	isPlanned := func(l Launch) bool {
		return planned[l.Name] || planned[KernelIdentifier(l.Name)]
	}
	j := 0
	for i := range plan {
		op := &plan[i]
		if LibraryOp(*op) {
			for j < len(launches) && !isPlanned(launches[j]) {
				j++
			}
			continue
		}
		if j == len(launches) {
			return &Divergence{Op: i, Launch: j, Field: "missing", Want: op}
		}
		l := &launches[j]
		d := &Divergence{Op: i, Launch: j, Want: op, Got: l}
		switch {
		case l.Name != op.Kernel && KernelIdentifier(l.Name) != op.Kernel:
			d.Field = "kernel"
		case l.Grid != op.Grid:
			d.Field = "grid"
		case l.Block != op.Block:
			d.Field = "block"
		default:
			j++
			continue
		}
		return d
	}
	if j < len(launches) {
		return &Divergence{Op: len(plan), Launch: j, Field: "extra", Got: &launches[j]}
	}
	return nil
}

// KernelIdentifier returns the unqualified function identifier of a kernel
// name: the last component of an Itanium-mangled name such as
// _ZN4llama9ServeNormIfEEvPKT_, or of a demangled signature such as
// "void llama::ServeNorm<float>(float const*)". Any other name is returned
// unchanged.
func KernelIdentifier(name string) string {
	if strings.HasPrefix(name, "_Z") {
		if id, ok := mangledIdentifier(name[2:]); ok {
			return id
		}
		return name
	}
	// Cut the parameter list: the first ( outside template arguments.
	s, depth := name, 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			depth--
		case '(':
			if depth == 0 {
				s = s[:i]
			}
		}
		if len(s) == i {
			break
		}
	}
	// Drop template arguments, which may contain spaces and colons.
	for {
		i := strings.LastIndexByte(s, '>')
		if i < 0 || i != len(s)-1 {
			break
		}
		depth := 0
		k := i
		for ; k >= 0; k-- {
			switch s[k] {
			case '>':
				depth++
			case '<':
				depth--
			}
			if depth == 0 {
				break
			}
		}
		if k < 0 {
			return name
		}
		s = s[:k]
	}
	if i := strings.LastIndexByte(s, ' '); i >= 0 {
		s = s[i+1:]
	}
	if i := strings.LastIndex(s, "::"); i >= 0 {
		s = s[i+2:]
	}
	if s == "" {
		return name
	}
	return s
}

// mangledIdentifier returns the last source name of the encoding s, which
// follows the _Z prefix: either <length><id> or N...E holding a sequence
// of them, either possibly followed by template arguments.
func mangledIdentifier(s string) (string, bool) {
	nested := strings.HasPrefix(s, "N")
	if nested {
		s = s[1:]
		// CV-qualifiers of a member function.
		s = strings.TrimLeft(s, "rVK")
	}
	var last string
	for len(s) > 0 && '0' <= s[0] && s[0] <= '9' {
		k := 0
		for k < len(s) && '0' <= s[k] && s[k] <= '9' {
			k++
		}
		n, err := strconv.Atoi(s[:k])
		if err != nil || n == 0 || k+n > len(s) {
			return "", false
		}
		last, s = s[k:k+n], s[k+n:]
		if !nested {
			break
		}
		if strings.HasPrefix(s, "I") {
			// Template arguments of an inner component; the identifier
			// already read is the one to keep if E follows them.
			break
		}
	}
	return last, last != ""
}
