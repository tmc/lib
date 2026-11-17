package kernel

import (
	"bytes"
	"errors"
	"fmt"
)

// A Check is one layout value the device must agree with: a struct size or
// alignment, or a field offset or size.
type LayoutCheck struct {
	Name string // C expression, such as "offsetof(cudaoptim_state, lr)"
	Want int64
}

// Checks returns the values [LayoutSpec.VerifyDevice] measures, in order.
func (s *LayoutSpec) Checks() []LayoutCheck {
	var cs []LayoutCheck
	for _, r := range s.Structs {
		cs = append(cs,
			LayoutCheck{fmt.Sprintf("sizeof(%s)", r.CName), r.Size},
			LayoutCheck{fmt.Sprintf("alignof(%s)", r.CName), r.Align})
		for _, f := range r.Fields {
			cs = append(cs,
				LayoutCheck{fmt.Sprintf("offsetof(%s, %s)", r.CName, f.CName), f.Offset},
				LayoutCheck{fmt.Sprintf("sizeof(%s::%s)", r.CName, f.CName), f.Type.Size})
		}
	}
	return cs
}

// Compare compares got, the values measured for [LayoutSpec.Checks], with the
// spec and returns an error naming every value that differs.
func (s *LayoutSpec) Compare(got []int64) error {
	cs := s.Checks()
	if len(got) != len(cs) {
		return fmt.Errorf("%s: have %d layout values, want %d", s.Name, len(got), len(cs))
	}
	var errs []error
	for i, c := range cs {
		if got[i] != c.Want {
			errs = append(errs, fmt.Errorf("%s: %s = %d on device, spec says %d", s.Name, c.Name, got[i], c.Want))
		}
	}
	return errors.Join(errs...)
}

// CheckHeader is the name the check kernel includes the header under.
const CheckHeader = "devlayout_check.h"

// CheckKernel is the name of the kernel checkSource declares.
const CheckKernel = "devlayout_check"

// checkSource returns a CUDA source that includes CheckHeader and declares
// CheckKernel(long long* out), which stores the device's value of each of
// s.Checks in out. NVRTC has no offsetof, so offsets are measured as
// address differences within an object no code reads.
func (s *LayoutSpec) CheckSource() string {
	var b bytes.Buffer
	fmt.Fprintf(&b, "#include %q\n\n", CheckHeader)
	fmt.Fprintf(&b, "extern \"C\" __global__ void %s(long long* out)\n{\n", CheckKernel)
	i := 0
	put := func(expr string) {
		fmt.Fprintf(&b, "        out[%d] = (long long)(%s);\n", i, expr)
		i++
	}
	for _, r := range s.Structs {
		b.WriteString("    {\n")
		fmt.Fprintf(&b, "        %s x;\n", r.CName)
		put("sizeof(" + r.CName + ")")
		put("alignof(" + r.CName + ")")
		for _, f := range r.Fields {
			put(fmt.Sprintf("(const char*)&x.%s - (const char*)&x", f.CName))
			put(fmt.Sprintf("sizeof(x.%s)", f.CName))
		}
		b.WriteString("    }\n")
	}
	b.WriteString("}\n")
	return b.String()
}
