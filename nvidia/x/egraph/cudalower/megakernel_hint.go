package cudalower

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// A LoadHint asks that a stage's loads of Tensor carry the L2 eviction
// priority Policy, written as Spelling. Policy is [L2PolicyEvictFirst] for
// a stream, read once and best dropped first, or [L2PolicyEvictLast] for
// data that must stay in the cache.
//
// A megakernel with an evict-last hint leaves lines in the L2 cache that
// outlive its launch ([Megakernel.PersistsL2]).
type LoadHint struct {
	Tensor   string
	Policy   L2EvictionPolicy
	Spelling LoadSpelling
}

// String returns the name [ImplRefusal] gives h.
func (h LoadHint) String() string {
	return fmt.Sprintf("Hint %s %s %s", h.Tensor, h.Policy, h.Spelling)
}

// A LoadSpelling is one way to write a 16-byte global load that carries an
// eviction priority. The spellings differ in the path the load takes and
// in what the compiler makes of them, so a hint records which one it is.
type LoadSpelling int

const (
	_              LoadSpelling = iota
	SpellPolicyNC               // ld.global.nc.L2::cache_hint with a createpolicy descriptor
	SpellPolicy                 // ld.global.L2::cache_hint with a createpolicy descriptor
	SpellCSNC                   // ld.global.cs.nc
	SpellCS                     // ld.global.cs
	SpellBuiltinCS              // the __ldcs builtin
)

func (s LoadSpelling) String() string {
	if info, ok := s.info(); ok {
		return info.Name
	}
	return fmt.Sprintf("LoadSpelling(%d)", int(s))
}

// A SpellingInfo describes one [LoadSpelling].
type SpellingInfo struct {
	Spelling LoadSpelling
	Name     string
	Text     string // the instruction or builtin

	// NonCoherent reports whether the load takes the non-coherent path
	// (.nc), which the stream loads take without a hint. A spelling that
	// does not is a change of path on a stream load.
	NonCoherent bool

	Policies []L2EvictionPolicy // the priorities the spelling can ask for
	MinArch  int                // the least sm number that assembles it, or 0 for any
}

var loadSpellings = []SpellingInfo{
	{SpellPolicyNC, "policy_nc", "createpolicy.fractional.L2::<policy>.b64; ld.global.nc.L2::cache_hint.v4.u32", true,
		[]L2EvictionPolicy{L2PolicyEvictFirst, L2PolicyEvictLast}, 90},
	{SpellPolicy, "policy", "createpolicy.fractional.L2::<policy>.b64; ld.global.L2::cache_hint.v4.u32", false,
		[]L2EvictionPolicy{L2PolicyEvictFirst, L2PolicyEvictLast}, 90},
	{SpellCSNC, "cs_nc", "ld.global.cs.nc.v4.u32", true, []L2EvictionPolicy{L2PolicyEvictFirst}, 0},
	{SpellCS, "cs", "ld.global.cs.v4.u32", false, []L2EvictionPolicy{L2PolicyEvictFirst}, 0},
	{SpellBuiltinCS, "ldcs", "__ldcs", false, []L2EvictionPolicy{L2PolicyEvictFirst}, 0},
}

// LoadSpellings returns the spellings a [LoadHint] can name. The table
// says which keep the non-coherent path. It does not say what a spelling
// costs in registers: that is known only from the compiled kernel
// ([Megakernel.NeedsResourceCheck]).
//
// An eviction priority written on the load itself (ld.global.L2::evict_first)
// is not in the table: the assembler takes it only on 32-byte loads.
func LoadSpellings() []SpellingInfo {
	return slices.Clone(loadSpellings)
}

func (s LoadSpelling) info() (SpellingInfo, bool) {
	i := slices.IndexFunc(loadSpellings, func(info SpellingInfo) bool { return info.Spelling == s })
	if i < 0 {
		return SpellingInfo{}, false
	}
	return loadSpellings[i], true
}

// helper returns the device function that loads 16 bytes as s spells it
// and the argument it takes before the address, if any.
func (h LoadHint) helper() (name, arg string) {
	policy := "eg_l2_ef"
	if h.Policy == L2PolicyEvictLast {
		policy = "eg_l2_el"
	}
	switch h.Spelling {
	case SpellPolicyNC:
		return "eg_ldg_hint_nc", policy + ", "
	case SpellPolicy:
		return "eg_ldg_hint", policy + ", "
	case SpellCSNC:
		return "eg_ldg_cs_nc", ""
	case SpellCS:
		return "eg_ldg_cs", ""
	}
	return "eg_ldg_ldcs", ""
}

// usesPolicy reports whether h is written with a policy descriptor.
func (h LoadHint) usesPolicy() bool {
	return h.Spelling == SpellPolicyNC || h.Spelling == SpellPolicy
}

// hintPolicyHelpers defines the 16-byte loads hinted with a policy
// descriptor. The descriptors come from
// [L2PersistencePlan.CUDAPolicyPrelude], which builds them only on sm_90
// and later, so the loads refuse to compile before it.
const hintPolicyHelpers = `#ifndef EG_LOAD_HINT_POLICY_HELPERS
#define EG_LOAD_HINT_POLICY_HELPERS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900 && !defined(EG_EMU) && !defined(EG_HOST_EMU)
#error "an L2 cache hint policy needs sm_90 or later"
#endif

// eg_ldg_hint_nc loads 16 bytes that no one writes during the launch,
// with the L2 eviction priority of policy.
EG_DEV eg_u32x4 eg_ldg_hint_nc(uint64_t policy, const void* p) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)policy;
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(policy));
    return r;
#endif
}

// eg_ldg_hint is eg_ldg_hint_nc on the coherent path.
EG_DEV eg_u32x4 eg_ldg_hint(uint64_t policy, const void* p) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)policy;
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(policy));
    return r;
#endif
}

#endif // EG_LOAD_HINT_POLICY_HELPERS
`

// hintHelpers defines the 16-byte loads hinted on the instruction.
const hintHelpers = `#ifndef EG_LOAD_HINT_HELPERS
#define EG_LOAD_HINT_HELPERS
// eg_ldg_cs_nc loads 16 bytes that are read once and that no one writes
// during the launch.
EG_DEV eg_u32x4 eg_ldg_cs_nc(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

// eg_ldg_cs is eg_ldg_cs_nc on the coherent path.
EG_DEV eg_u32x4 eg_ldg_cs(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

// eg_ldg_ldcs is eg_ldg_cs as the compiler's builtin writes it.
EG_DEV eg_u32x4 eg_ldg_ldcs(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
    return eg_u32x4{v.x, v.y, v.z, v.w};
#endif
}
#endif // EG_LOAD_HINT_HELPERS
`

// Loads a stage's generated source makes through a helper that a hint can
// replace.
const (
	streamLoad = "eg_ldg_stream" // 16 bytes read once, on the non-coherent path
	wholeLoad  = "eg_ldg16"      // 16 bytes, on the path the compiler picks
)

// hintSites returns the parameters of st's kernel through which it loads
// the tensor named name with the helper load. Only the skinny gemms load
// through helpers.
func (st MegaStage) hintSites(name, load string) []string {
	var (
		params []string
		raw    string
		err    error
	)
	k := st.Kernel
	switch {
	case k.GEMM != nil:
		params = k.GEMM.params()
		raw, err = k.GEMM.CUDA()
	case k.MMA != nil:
		params = k.MMA.params()
		raw, err = k.MMA.CUDA()
	default:
		return nil
	}
	if err != nil {
		return nil
	}
	params = slices.DeleteFunc(params, func(p string) bool { return !strings.Contains(p, "*") })
	if len(params) != len(k.Args) {
		return nil
	}
	var sites []string
	for j, p := range params {
		if formal := paramName(p); k.Args[j] == name && strings.Contains(raw, load+"("+formal+" + ") {
			sites = append(sites, formal)
		}
	}
	return sites
}

// hintRefusal returns why stage i cannot load with h, or "".
func (m Megakernel) hintRefusal(i int, h LoadHint) string {
	st := m.Stages[i]
	info, ok := h.Spelling.info()
	if !ok {
		return fmt.Sprintf("unknown spelling %s", h.Spelling)
	}
	if h.Policy != L2PolicyEvictFirst && h.Policy != L2PolicyEvictLast {
		return fmt.Sprintf("%q is not an eviction hint", string(h.Policy))
	}
	if !slices.Contains(info.Policies, h.Policy) {
		return fmt.Sprintf("%s cannot ask for %s", info.Name, h.Policy)
	}
	if !slices.Contains(st.Reads, h.Tensor) {
		return fmt.Sprintf("the stage does not record that it reads %s", h.Tensor)
	}
	if j := m.writer(h.Tensor); j >= 0 {
		return fmt.Sprintf("stage %d may write %s during the launch", j, h.Tensor)
	}
	stream := len(st.hintSites(h.Tensor, streamLoad)) > 0
	switch {
	case h.Policy == L2PolicyEvictFirst && !stream:
		return fmt.Sprintf("the stage does not load %s as a stream", h.Tensor)
	case h.Policy == L2PolicyEvictLast && stream:
		return fmt.Sprintf("the stage reads %s once, as a stream", h.Tensor)
	case h.Policy == L2PolicyEvictLast && len(st.hintSites(h.Tensor, wholeLoad)) == 0:
		return fmt.Sprintf("the stage has no load of %s that takes a hint", h.Tensor)
	}
	if keepsPath := stream && info.NonCoherent; !keepsPath &&
		!slices.ContainsFunc(m.Inputs, func(t Tensor) bool { return t.Name == h.Tensor }) {
		return fmt.Sprintf("%s changes the load's coherence path and %s is not a read-only input of the megakernel", info.Name, h.Tensor)
	}
	return ""
}

// hintBody rewrites the device function body of stage i so that its loads
// carry the stage's hints.
func (m Megakernel) hintBody(i int, body string) (string, error) {
	st := m.Stages[i]
	var policies []string
	for _, h := range st.Impl.Hints {
		if reason := m.hintRefusal(i, h); reason != "" {
			return "", fmt.Errorf("megakernel %s: stage %d: %s: %s", m.Name, i, h, reason)
		}
		load := streamLoad
		if h.Policy == L2PolicyEvictLast {
			load = wholeLoad
		}
		name, arg := h.helper()
		for _, formal := range st.hintSites(h.Tensor, load) {
			body = strings.ReplaceAll(body, load+"("+formal+" + ", name+"("+arg+formal+" + ")
		}
		if h.usesPolicy() {
			decl := fmt.Sprintf("\n    const uint64_t %s = eg_l2_policy_%s();", strings.TrimSuffix(arg, ", "), h.Policy)
			if !slices.Contains(policies, decl) {
				policies = append(policies, decl)
			}
		}
	}
	if len(policies) > 0 {
		open := strings.Index(body, ") {")
		if open < 0 {
			return "", fmt.Errorf("megakernel %s: stage %d: missing parameter list close in generated CUDA", m.Name, i)
		}
		open += len(") {")
		body = body[:open] + strings.Join(policies, "") + body[open:]
	}
	return body, nil
}

// hintPrelude returns the definitions the hinted loads of m need, or "".
func (m Megakernel) hintPrelude() string {
	var plain, policy bool
	for _, st := range m.Stages {
		for _, h := range st.Impl.Hints {
			if h.usesPolicy() {
				policy = true
			} else {
				plain = true
			}
		}
	}
	var b strings.Builder
	if policy {
		b.WriteString("\n")
		b.WriteString((*L2PersistencePlan)(nil).CUDAPolicyPrelude())
		b.WriteString("\n")
		b.WriteString(hintPolicyHelpers)
	}
	if plain {
		b.WriteString("\n")
		b.WriteString(hintHelpers)
	}
	return b.String()
}

// NeedsResourceCheck reports whether m makes a choice whose cost in
// registers is not known until m is compiled: a load hint can raise a
// kernel's register count several times over, to where the launch fails.
// Such a megakernel is not legal until its compiled register count is
// read and found within the launch's limit.
func (m Megakernel) NeedsResourceCheck() bool {
	return slices.ContainsFunc(m.Stages, func(st MegaStage) bool { return len(st.Impl.Hints) > 0 })
}

// PersistsL2 reports whether m marks lines of the L2 cache evict-last.
// Those lines stay marked after the launch, across launches and kernels,
// until the context's persisting L2 cache is reset
// (cuCtxResetPersistingL2Cache): whoever launches m owes that reset before
// anything is measured or run that should not inherit them.
func (m Megakernel) PersistsL2() bool {
	return slices.ContainsFunc(m.Stages, func(st MegaStage) bool {
		return slices.ContainsFunc(st.Impl.Hints, func(h LoadHint) bool { return h.Policy == L2PolicyEvictLast })
	})
}

// ImplArchRefusals returns a refusal for each implementation choice of m
// that does not assemble for arch, such as "sm_90a". A choice that is not
// legal on any target is not its business: see [Megakernel.ImplRefusals].
func (m Megakernel) ImplArchRefusals(arch string) []ImplRefusal {
	var refused []ImplRefusal
	sm, err := strconv.Atoi(strings.TrimRight(strings.TrimPrefix(arch, "sm_"), "af"))
	for i, st := range m.Stages {
		for _, h := range st.Impl.Hints {
			info, ok := h.Spelling.info()
			switch {
			case !ok || info.MinArch == 0:
			case err != nil || !strings.HasPrefix(arch, "sm_"):
				refused = append(refused, ImplRefusal{i, h.String(), fmt.Sprintf("unknown target %q", arch)})
			case sm < info.MinArch:
				refused = append(refused, ImplRefusal{i, h.String(),
					fmt.Sprintf("%s needs sm_%d or later, not %s", info.Name, info.MinArch, arch)})
			}
		}
	}
	return refused
}
