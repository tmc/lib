package cudadevicetable

import (
	"fmt"
	"sort"
	"strings"
	"unicode"
)

// A Profile is what a code generator needs to know about the GPU it emits
// for: the PTX target, the resource limits that decide tile shapes and
// grid sizes, and the bandwidths a cost model divides by.
//
// Every number is a [Value] and keeps its provenance. A profile for a
// probed device carries the probed values (see [LookupProfile]); every
// other value is a datasheet figure, [Unverified], whose Note cites where
// it came from, or [Unknown] where no source states it. Check
// [Value.Known] before using a value of a profile no device has probed. A
// generator that must not act on a datasheet figure can check Source, and
// one that plans offline for hardware it cannot attach can still plan.
//
// A value someone outside this repository reported is [Reported]. The
// lookups give it as [Unknown]; only [LookupProfileReported] returns it.
type Profile struct {
	Target  string // PTX target the generator emits for, such as "sm_103a"
	Product string // product the per-product values describe, such as "GB300"

	SMs                 Value // streaming multiprocessors
	SharedPerBlock      Value // bytes of shared memory a block may use without opt-in, the static limit
	SharedPerBlockOptin Value // bytes of dynamic shared memory a block may opt in to
	SharedPerSM         Value // bytes of shared memory per SM
	ThreadsPerSM        Value // resident threads per SM
	BlocksPerSM         Value // resident blocks per SM
	TMEMPerSM           Value // bytes of Tensor Memory per SM; 0 without tcgen05
	ClusterSize         Value // largest portable thread block cluster
	ClusterSizeOptin    Value // largest cluster with cudaFuncAttributeNonPortableClusterSizeAllowed
	MemoryGBps          Value // device memory bandwidth, 10⁹ bytes per second
	NVLinkGBps          Value // GPU-to-GPU NVLink bandwidth per GPU, both directions; 0 without NVLink
	NVLinkGen           Value // NVLink generation; 0 without NVLink

	L2Bytes     Value // bytes of L2 cache
	MemoryBytes Value // bytes of device memory, as the driver reports its total

	// ColdCodeL2Ns and ColdCodeMemoryNs are what a launch adds, in
	// nanoseconds, when its code is not in the SM and must be fetched from
	// L2 or from device memory. The cost is per launch, not per byte of
	// code, and it is not an instruction-cache limit.
	ColdCodeL2Ns     Value
	ColdCodeMemoryNs Value

	HostToDeviceGBps       Value // host-to-device copy rate from the GPU's own NUMA node, 10⁹ bytes per second
	HostToDeviceRemoteGBps Value // host-to-device copy rate from another NUMA node, 10⁹ bytes per second
	PeerGBps               Value // GPU-to-GPU copy rate, 10⁹ bytes per second
}

// Supports reports whether ptxas accepts the named feature for p.Target, as
// recorded by the feature probe (see [Target.Supports]). It is an error
// for a target or feature that was never probed.
func (p Profile) Supports(feature string) (bool, error) {
	t, ok := LookupTarget(p.Target)
	if !ok {
		return false, fmt.Errorf("cudadevicetable: target %s was never probed", p.Target)
	}
	return t.Supports(feature)
}

// Validate reports whether every value in p obeys the provenance rules of
// [Table.Validate]: a probed value names its instrument, and any other
// value explains itself in a note. A [Reported] value's note says who
// reported it.
func (p Profile) Validate() error {
	for name, v := range p.values() {
		switch v.Source {
		case Unknown:
			if v.Instrument != "" || v.Note == "" || v.Value != 0 {
				return fmt.Errorf("%s/%s: %s is unknown and must have a note, no instrument and value 0", p.Target, p.Product, name)
			}
		case Probed:
			if !knownInstrument(v.Instrument) && !(name == "memoryBandwidthGBps" && v.Instrument == streamInstrument) {
				return fmt.Errorf("%s/%s: %s is probed but names instrument %q", p.Target, p.Product, name, v.Instrument)
			}
		case Derived, Unverified, Reported:
			if v.Instrument != "" || v.Note == "" {
				return fmt.Errorf("%s/%s: %s is %s and must have a note and no instrument", p.Target, p.Product, name, v.Source)
			}
		default:
			return fmt.Errorf("%s/%s: %s has source %q", p.Target, p.Product, name, v.Source)
		}
	}
	return nil
}

// Unknown returns the names of the values of p that are not known (see
// [Value.Known]), sorted, as devices.json spells them: the [Unknown] ones,
// and the [Reported] ones of a profile from [LookupProfileReported]. A
// caller about to act on one of these values must check, since an unknown
// value reads as zero.
func (p Profile) Unknown() []string {
	var names []string
	for name, v := range p.values() {
		if !v.Known() {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	return names
}

// values maps each value in p to the attribute name devices.json uses for
// it, or to a descriptive name where the driver has no attribute.
func (p *Profile) values() map[string]*Value {
	return map[string]*Value{
		"multiprocessorCount":              &p.SMs,
		"maxSharedMemoryPerBlock":          &p.SharedPerBlock,
		"maxSharedMemoryPerBlockOptin":     &p.SharedPerBlockOptin,
		"maxSharedMemoryPerMultiprocessor": &p.SharedPerSM,
		"maxThreadsPerMultiprocessor":      &p.ThreadsPerSM,
		"maxBlocksPerMultiprocessor":       &p.BlocksPerSM,
		"tensorMemoryPerMultiprocessor":    &p.TMEMPerSM,
		"clusterSize":                      &p.ClusterSize,
		"clusterSizeOptin":                 &p.ClusterSizeOptin,
		"memoryBandwidthGBps":              &p.MemoryGBps,
		"nvlinkBandwidthGBps":              &p.NVLinkGBps,
		"nvlinkGeneration":                 &p.NVLinkGen,
		"l2CacheSize":                      &p.L2Bytes,
		"totalGlobalMem":                   &p.MemoryBytes,
		"coldCodeFromL2Ns":                 &p.ColdCodeL2Ns,
		"coldCodeFromMemoryNs":             &p.ColdCodeMemoryNs,
		"hostToDeviceBandwidthGBps":        &p.HostToDeviceGBps,
		"hostToDeviceRemoteBandwidthGBps":  &p.HostToDeviceRemoteGBps,
		"peerBandwidthGBps":                &p.PeerGBps,
	}
}

// unrecord marks unknown, with note, the values no datasheet row or
// measuring tool here fills in for every product.
func (p *Profile) unrecord(note string) {
	for _, v := range []*Value{&p.L2Bytes, &p.MemoryBytes, &p.ColdCodeL2Ns, &p.ColdCodeMemoryNs, &p.HostToDeviceGBps, &p.HostToDeviceRemoteGBps, &p.PeerGBps} {
		*v = Value{Source: Unknown, Note: note}
	}
}

// withoutReported returns p with each [Reported] value replaced by an
// [Unknown] one whose note keeps the report.
func withoutReported(p Profile) Profile {
	for name, v := range p.values() {
		if v.Source == Reported {
			*v = Value{Source: Unknown, Note: name + " is reported, not measured here, and left out; LookupProfileReported returns it: " + v.Note}
		}
	}
	return p
}

// LookupProfile returns the profile named by name: a product such as
// "GB300" or "NVIDIA GB10", in any case, or a PTX target such as
// "sm_103a". Where the table holds a probe of that product (see [Lookup]),
// the probed values replace the datasheet ones.
//
// A target's profile is its products': a value on which they disagree,
// such as the SM count of sm_90a's H100 and H200, is [Unknown], and
// Product is empty unless the target has one product. Look a
// product up by name, or with [LookupDevice], for its own values.
//
// A supplied record (see [Register]) replaces the values it measured in
// the profile of the product it names, and a record of a product the table
// does not list adds that product, to its target as well. A name neither
// the table nor a record knows is an error wrapping [ErrUnknownDevice].
//
// A product name must be the product's whole name: "GB300" is not the
// GB300 Max-Q, and "GB300 Max-Q" is not the GB300. A [Reported] value is
// returned as [Unknown]; see [LookupProfileReported].
func LookupProfile(name string) (Profile, error) {
	return lookupProfile(name, false)
}

// LookupProfileReported is [LookupProfile] for a caller that accepts
// [Reported] values: each is returned as reported, where LookupProfile
// returns it as [Unknown]. A reported value is someone else's measurement
// that nothing here reproduces, so the caller that prices with it owns
// that choice; [Value.Known] stays false for it.
func LookupProfileReported(name string) (Profile, error) {
	return lookupProfile(name, true)
}

func lookupProfile(name string, reported bool) (Profile, error) {
	key := strings.ToLower(strings.TrimSpace(name))
	key = strings.TrimPrefix(key, "nvidia ")
	key = strings.TrimPrefix(key, "geforce ")
	all, refused, err := profiles(reported)
	if err != nil {
		return Profile{}, err
	}
	var ps []Profile
	for _, p := range all {
		if strings.EqualFold(p.Product, key) {
			return p, nil
		}
		if strings.EqualFold(p.Target, key) {
			ps = append(ps, p)
		}
	}
	if err, ok := refused[key]; ok {
		return Profile{}, err
	}
	if len(ps) > 0 {
		return commonProfile(ps), nil
	}
	return Profile{}, fmt.Errorf("cudadevicetable: no profile for %q (have %s): %w", name, strings.Join(ProfileNames(), ", "), ErrUnknownDevice)
}

// commonProfile returns the values the profiles ps of one target agree on,
// with an [Unknown] value for each on which they differ. Its Product is
// ps's product only when there is one.
func commonProfile(ps []Profile) Profile {
	p := ps[0]
	if len(ps) == 1 {
		return p
	}
	var products []string
	for _, q := range ps {
		products = append(products, q.Product)
	}
	p.Product = ""
	vs := p.values()
	for _, q := range ps[1:] {
		for name, v := range q.values() {
			if vs[name].Source != Unknown && vs[name].Value != v.Value {
				*vs[name] = Value{Source: Unknown, Note: fmt.Sprintf("%s products %s differ; look one up by name", p.Target, strings.Join(products, ", "))}
			}
		}
	}
	return p
}

// TargetName returns the PTX target [LookupProfile] lists a device of
// compute capability major.minor under: the arch-specific sm_XYa from
// sm_90 on, and the plain sm_XY before it, where no sm_XYa exists.
// For example, 8.9 is "sm_89" and 12.1 is "sm_121a".
//
// An sm_XYa target accepts every instruction its architecture has, such
// as wgmma at sm_90a, and its code runs on that architecture only.
//
// The name is ptxas's, nvdisasm's and NVRTC's. The Tile IR assembler
// names the same device without the suffix and refuses the suffixed
// spelling; x/tileiras.WithArch builds that name from the same compute
// capability. The two are different names for one device, not two targets
// to choose between, and neither tool's name should be passed to the other.
func TargetName(major, minor int) string {
	if major >= 9 {
		return fmt.Sprintf("sm_%d%da", major, minor)
	}
	return fmt.Sprintf("sm_%d%d", major, minor)
}

// LookupDevice returns the profile of a device of compute capability
// major.minor that reports its name as name, such as "NVIDIA L4": the
// profile of the product name names ([LookupProfile]), or else of the one
// product of the device's target ([TargetName]) every word of whose name
// is a word of name, as "A100 SXM4 40GB" is of "NVIDIA A100-SXM4-40GB".
// A few devices report a name that does not spell their product, such as
// the H100 SXM's "NVIDIA H100 80GB HBM3"; LookupDevice knows those.
//
// A device whose name names no one listed product, or an empty name, gets
// its target's first profile only when the target's products agree in
// memory and NVLink bandwidth, the values a device does not report and a
// cost model divides by; otherwise LookupDevice returns an error rather
// than another product's numbers. So "NVIDIA H100" is an error, since the
// SXM, PCIe and NVL parts differ, and an sm_89 device not named L4, L40S
// or RTX 4090, such as the L40, is an error.
//
// That fallback returns the first product's SM count along with the shared
// bandwidth, under the first product's name: an unnamed sm_100a device is
// answered as a B200. A caller that will divide by the SM count must check
// that Profile.Product names its device, or supply a record of the device
// (see [Register]), which LookupDevice then returns for its name. A
// supplied product takes part in the agreement test like a listed one. A
// compute capability with no profile at all is an error wrapping
// [ErrUnknownDevice].
//
// As in [LookupProfile], a [Reported] value is returned as [Unknown].
func LookupDevice(name string, major, minor int) (Profile, error) {
	target := TargetName(major, minor)
	all, refused, err := profiles(false)
	if err != nil {
		return Profile{}, err
	}
	if err, ok := refused[strings.ToLower(Facts{Device: Identity{Name: name}}.product())]; ok && name != "" {
		return Profile{}, err
	}
	var ps []Profile
	for _, p := range all {
		if strings.EqualFold(p.Target, target) {
			ps = append(ps, p)
		}
	}
	if len(ps) == 0 {
		return Profile{}, fmt.Errorf("cudadevicetable: no profile for compute capability %d.%d (%s): %w", major, minor, target, ErrUnknownDevice)
	}
	if name != "" {
		key := name
		if product, ok := deviceNames[strings.Join(nameWords(name), " ")]; ok {
			key = product
		}
		if p, err := LookupProfile(key); err == nil {
			if p.Target != target {
				return Profile{}, fmt.Errorf("cudadevicetable: %s is %s, not compute capability %d.%d", name, p.Target, major, minor)
			}
			return p, nil
		}
		if named := namedProducts(name, ps); len(named) == 1 {
			return named[0], nil
		}
	}
	for _, p := range ps[1:] {
		if p.MemoryGBps.Value != ps[0].MemoryGBps.Value || p.NVLinkGBps.Value != ps[0].NVLinkGBps.Value {
			var products []string
			for _, p := range ps {
				products = append(products, p.Product)
			}
			return Profile{}, fmt.Errorf("cudadevicetable: device %q is not one %s product: %s differ in bandwidth", name, target, strings.Join(products, ", "))
		}
	}
	return ps[0], nil
}

// LookupDeviceName returns the profile of the device that reports its
// name as name when the name alone says which listed product it is: the
// one product of any target every word of whose name is a word of name,
// matched as by [LookupDevice], or the product a name such as the H100
// SXM's "NVIDIA H100 80GB HBM3" stands for.
//
// A name that names no listed product or more than one is an error. So
// is "NVIDIA H100", which names none of the H100 SXM, PCIe and NVL parts,
// and so is a PTX target such as "sm_90a", which names an instruction set
// and not a product. Where the device's compute capability is known, use
// [LookupDevice]. As in [LookupProfile], a [Reported] value is
// returned as [Unknown].
func LookupDeviceName(name string) (Profile, error) {
	ps, refused, err := profiles(false)
	if err != nil {
		return Profile{}, err
	}
	if err, ok := refused[strings.ToLower(Facts{Device: Identity{Name: name}}.product())]; ok {
		return Profile{}, err
	}
	named := namedProducts(name, ps)
	switch len(named) {
	case 1:
		return named[0], nil
	case 0:
		return Profile{}, fmt.Errorf("cudadevicetable: device %q names no listed product: %w", name, ErrUnknownDevice)
	}
	var products []string
	for _, p := range named {
		products = append(products, p.Product)
	}
	return Profile{}, fmt.Errorf("cudadevicetable: device %q names more than one product: %s", name, strings.Join(products, ", "))
}

// namedProducts returns the profiles in ps whose product name names: the
// product [deviceNames] maps it to, if any, then the product name spells
// in full, with or without the vendor, and otherwise each product every
// word of whose name is a word of name. The full spelling comes first so
// that "NVIDIA GB300 Max-Q" names the GB300 Max-Q alone, although every
// word of "GB300" is a word of it too.
func namedProducts(name string, ps []Profile) []Profile {
	words := nameWords(name)
	full := strings.Join(words, " ")
	if product, ok := deviceNames[full]; ok {
		for _, p := range ps {
			if strings.EqualFold(p.Product, product) {
				return []Profile{p}
			}
		}
		return nil
	}
	for _, p := range ps {
		if w := strings.Join(nameWords(p.Product), " "); w == full || "nvidia "+w == full {
			return []Profile{p}
		}
	}
	set := map[string]bool{}
	for _, w := range words {
		set[w] = true
	}
	var named []Profile
	for _, p := range ps {
		if hasWords(set, p.Product) {
			named = append(named, p)
		}
	}
	return named
}

// nameWords returns the words of a device or product name, lower-cased
// and split at anything but a letter or digit: "NVIDIA A100-SXM4-40GB" is
// nvidia, a100, sxm4, 40gb.
func nameWords(name string) []string {
	return strings.FieldsFunc(strings.ToLower(name), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}

// hasWords reports whether every word of product is in words. A word
// matches only a whole word: "L4" is not a word of "NVIDIA L40".
func hasWords(words map[string]bool, product string) bool {
	for _, w := range nameWords(product) {
		if !words[w] {
			return false
		}
	}
	return true
}

// ProfileNames returns the targets and products [LookupProfile] accepts,
// sorted, including the products supplied records add.
func ProfileNames() []string {
	seen := map[string]bool{}
	ps, _, _ := profiles(false)
	for _, p := range ps {
		seen[p.Target] = true
		seen[p.Product] = true
	}
	names := make([]string, 0, len(seen))
	for n := range seen {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// TargetProfiles returns the profile of every listed product for target,
// in table order, then of each product a supplied record adds. The
// products of one target can differ in SM count and bandwidth but not in
// instruction set or per-SM limits. As in [LookupProfile], a [Reported]
// value is returned as [Unknown].
func TargetProfiles(target string) []Profile {
	var out []Profile
	ps, _, _ := profiles(false)
	for _, p := range ps {
		if strings.EqualFold(p.Target, target) {
			out = append(out, p)
		}
	}
	return out
}

// withProbe overlays the probed attributes of p's architecture, if the
// probed device is p's product. A probe of one product does not describe
// another product of the same architecture: GB10 and RTX PRO 6000 are both
// sm_12x and differ in SM count by a factor of four. It reads the embedded
// table only; supplied records are applied by profiles.
func withProbe(p Profile) Profile {
	a, ok := table.Architectures[Normalize(p.Target)]
	if !ok || a.Probe == nil || !strings.EqualFold(strings.TrimPrefix(a.Probe.Device, "NVIDIA "), p.Product) {
		return p
	}
	for name, v := range p.values() {
		if pv, ok := a.Attributes[name]; ok && pv.Source == Probed {
			*v = pv
		}
	}
	return p
}
