package servecert

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

// An Image is what a server is about to load.
type Image struct {
	Model    []byte // the model configuration, such as config.json
	Settings []byte // the serving settings, in the encoding the manifest bound
	Modules  []Module
}

// A Module is one cubin and the kernels the server launches from it.
type Module struct {
	Cubin   []byte
	Kernels []string
}

// Check refuses img unless m covers it: the model and settings hash to
// what m bound, every launched kernel has an entry for its cubin's hash,
// every such entry records the target read from the cubin, suffix
// included, and passes [Kernel.Check]. It recomputes every hash and
// target from img rather than trusting a recorded one. Each violation is a
// [*cudaadmit.Refusal] of kind "certificate"; Check joins them all.
func (m *Manifest) Check(img Image) error {
	var errs []error
	refuse := func(kernel, format string, args ...any) {
		errs = append(errs, &cudaadmit.Refusal{Kernel: kernel, Kind: "certificate", Param: -1, Reason: fmt.Sprintf(format, args...)})
	}
	if got := sum(img.Model); got != m.Model.Covers {
		refuse("model", "model configuration hashes to %.12s, the certificate covers %.12s", got, m.Model.Covers)
	}
	if got := sum(img.Settings); got != m.Settings.Covers {
		refuse("settings", "settings hash to %.12s, the certificate covers %.12s", got, m.Settings.Covers)
	}
	for _, mod := range img.Modules {
		h := sum(mod.Cubin)
		for _, name := range mod.Kernels {
			k, ok := m.kernel(h, name)
			if !ok {
				refuse(name, "cubin %.12s is not in the certificate with this kernel", h)
				continue
			}
			if err := k.checkNative(mod.Cubin); err != nil {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}

// checkNative refuses k unless cubin's target, read with
// [cudasass.ReadTarget], is the one k records, suffix included: code
// for sm_121a is not code for sm_121. It then applies [Kernel.Check].
func (k Kernel) checkNative(cubin []byte) error {
	t, err := cudasass.ReadTarget(bytes.NewReader(cubin))
	switch {
	case err != nil:
		return &cudaadmit.Refusal{Kernel: k.Name, Kind: "certificate", Param: -1, Reason: fmt.Sprintf("target: %v", err)}
	case t.String() != k.Target:
		return &cudaadmit.Refusal{Kernel: k.Name, Kind: "certificate", Param: -1, Reason: fmt.Sprintf("cubin targets %s, the certificate records %q", t, k.Target)}
	}
	return k.Check()
}

// kernel returns the entry for kernel name in the cubin with hash h.
func (m *Manifest) kernel(h, name string) (Kernel, bool) {
	i, ok := slices.BinarySearchFunc(m.Kernels, Kernel{Cubin: h, Name: name}, func(a, b Kernel) int {
		return cmp.Or(cmp.Compare(a.Cubin, b.Cubin), cmp.Compare(a.Name, b.Name))
	})
	if !ok {
		return Kernel{}, false
	}
	return m.Kernels[i], true
}

// Check refuses k if a clause of its contract was not derived from the
// SASS, or if it has a wait loop that is unbounded or that the analysis
// could not classify.
func (k Kernel) Check() error {
	refuse := func(format string, args ...any) error {
		return &cudaadmit.Refusal{Kernel: k.Name, Kind: "certificate", Param: -1, Reason: fmt.Sprintf(format, args...)}
	}
	for _, cl := range cudasass.Clauses {
		why, ok := k.Clauses[cl.String()]
		switch {
		case !ok:
			return refuse("no %s clause in the certificate", cl)
		case why != "":
			return refuse("%s clause not derived: %s", cl, why)
		}
	}
	for _, c := range []cudasass.WaitClass{cudasass.WaitUnbounded, cudasass.WaitUnclassified} {
		if n := k.Waits[c.String()]; n > 0 {
			return refuse("%d %s wait loops", n, c)
		}
	}
	return nil
}

// Clause returns m's check as an admission clause of kind "certificate".
// It refuses a subject whose native image (Subject.Native) is not in m. A
// subject that names a kernel is refused if that kernel has no entry for
// the image or its entry fails [Kernel.Check]; one that names none, a whole
// module, is refused if any entry for the image fails it, and admitted if
// the image is one of m's data modules. An entry passes only if it
// records the image's target, suffix included, as [Manifest.Check]
// requires. At the load point a subject with no native image cannot
// be decided. A subject at another point with no native image is admitted:
// cudahotswap's swap and bind subjects carry launch arguments, which the
// kernel's contract clauses check, and a swap candidate's module has
// already been admitted at load.
func (m *Manifest) Clause() cudaadmit.Clause {
	return cudaadmit.Func{Name: "certificate", Fn: func(s cudaadmit.Subject) error {
		if len(s.Native) == 0 {
			if s.Point == cudaadmit.Load {
				return fmt.Errorf("servecert: %s: no native image to check", cmp.Or(s.Kernel, "module"))
			}
			return nil
		}
		h := sum(s.Native)
		if s.Kernel == "" {
			if _, ok := slices.BinarySearch(m.Data, h); ok {
				return nil
			}
			var errs []error
			found := false
			for _, k := range m.Kernels {
				if k.Cubin == h {
					found = true
					if err := k.checkNative(s.Native); err != nil {
						errs = append(errs, err)
					}
				}
			}
			if !found {
				return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "certificate", Param: -1, Reason: fmt.Sprintf("cubin %.12s is not in the certificate", h)}
			}
			return errors.Join(errs...)
		}
		k, ok := m.kernel(h, s.Kernel)
		if !ok {
			return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "certificate", Param: -1, Reason: fmt.Sprintf("cubin %.12s is not in the certificate with this kernel", h)}
		}
		return k.checkNative(s.Native)
	}}
}
