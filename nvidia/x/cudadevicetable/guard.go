package cudadevicetable

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// Guard returns a C preprocessor condition that holds when device code is
// compiled for a target the table records as accepting feature, so that
// kernels can test the probed answer instead of a hand-written list of
// __CUDA_ARCH_FEAT_ macros.
//
// A target such as sm_90 contributes __CUDA_ARCH__ == 900, which holds for
// sm_90a too; an arch-specific target such as sm_100a contributes
// defined(__CUDA_ARCH_FEAT_SM100_ALL). Targets the table does not hold,
// such as family targets (sm_100f) or architectures nobody probed, and
// answers that were not [Probed], contribute nothing: the condition is
// false for them, and the kernel takes its fallback.
//
// Guard returns an error for a feature no target records, or one that no
// probed target accepts.
func Guard(feature string) (string, error) {
	type arch struct {
		n          int
		base, spec *bool // probed answers for sm_N and sm_Na
	}
	byNum := map[int]*arch{}
	recorded := false
	for key, t := range table.Targets {
		f, ok := t.Features[feature]
		if !ok {
			continue
		}
		recorded = true
		if f.Source != Probed {
			continue
		}
		digits := strings.TrimRight(strings.TrimPrefix(key, "sm_"), "abcdefghijklmnopqrstuvwxyz")
		n, err := strconv.Atoi(digits)
		if err != nil {
			return "", fmt.Errorf("cudadevicetable: guard %s: target %q", feature, key)
		}
		a := byNum[n]
		if a == nil {
			a = &arch{n: n}
			byNum[n] = a
		}
		supported := f.Supported
		switch suffix := key[len("sm_")+len(digits):]; suffix {
		case "":
			a.base = &supported
		case "a":
			a.spec = &supported
		default:
			// Family and other suffixed targets set no macro of their own
			// that this condition could test.
		}
	}
	if !recorded {
		return "", fmt.Errorf("cudadevicetable: guard: no feature %q", feature)
	}
	nums := make([]int, 0, len(byNum))
	for n := range byNum {
		nums = append(nums, n)
	}
	slices.Sort(nums)
	var terms []string
	for _, n := range nums {
		a := byNum[n]
		feat := fmt.Sprintf("defined(__CUDA_ARCH_FEAT_SM%d_ALL)", n)
		switch {
		case a.base != nil && *a.base && a.spec != nil && !*a.spec:
			terms = append(terms, fmt.Sprintf("(__CUDA_ARCH__ == %d0 && !%s)", n, feat))
		case a.base != nil && *a.base:
			terms = append(terms, fmt.Sprintf("__CUDA_ARCH__ == %d0", n))
		case a.spec != nil && *a.spec:
			terms = append(terms, feat)
		}
	}
	if len(terms) == 0 {
		return "", fmt.Errorf("cudadevicetable: guard: no probed target accepts %q", feature)
	}
	return "defined(__CUDA_ARCH__) && (" + strings.Join(terms, " || ") + ")", nil
}
