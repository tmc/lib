package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"os"
	"slices"
	"strconv"
	"strings"
)

// KernelResources is what one kernel occupies on an SM, each value with
// where it came from. A value the capture does not hold is unknown: nothing
// here falls back to a default.
type KernelResources struct {
	cudaprof.Resources

	// RegistersBasis is "launch records", or "census" when the records do
	// not carry the register count and a -census file does.
	RegistersBasis string `json:"registers_basis,omitempty"`

	// BlocksPerSM is the thread blocks of this kernel that fit on one SM
	// at once, by cudaoccupancy's model of the device, or nil when an
	// input is unknown; BlocksPerSMUnknown then says which.
	//
	// BlocksPerSMUpperBound is set on an architecture with Tensor Memory:
	// a kernel's tcgen05.alloc columns limit residency too, and neither the
	// launch record nor the module image records them.
	BlocksPerSM           *int   `json:"blocks_per_sm"`
	BlocksPerSMLimit      string `json:"blocks_per_sm_limit,omitempty"`
	BlocksPerSMBasis      string `json:"blocks_per_sm_basis,omitempty"`
	BlocksPerSMUpperBound bool   `json:"blocks_per_sm_upper_bound,omitempty"`
	BlocksPerSMUnknown    string `json:"blocks_per_sm_unknown,omitempty"`

	// ModuleSHA256 is the SHA-256 of the module image the kernel ran
	// from and SourceSHA256 that of its source, or empty when the capture
	// holds neither and no census names the kernel.
	ModuleSHA256 string `json:"module_sha256,omitempty"`
	SourceSHA256 string `json:"source_sha256,omitempty"`
	SourceBasis  string `json:"source_basis,omitempty"`

	// imageStaticShared is the raw .nv.shared size, which can include
	// a reservation not present in the launch record's declared size.
	imageStaticShared *int
}

// blocksCell renders BlocksPerSM for a table.
func (r KernelResources) blocksCell() string {
	switch {
	case r.BlocksPerSM == nil:
		return "unknown"
	case r.BlocksPerSMUpperBound:
		return fmt.Sprintf("<=%d", *r.BlocksPerSM)
	}
	return fmt.Sprint(*r.BlocksPerSM)
}

// sharedCell renders static+dynamic shared memory for a table.
func (r KernelResources) sharedCell() string {
	return r.StaticSharedBytes.String() + "+" + r.DynamicSharedBytes.String()
}

// kernelIdentity is the raw names and modules behind one match key.
type kernelIdentity struct {
	names   map[string]bool
	modules map[uint32]bool
}

func identify(acts []timeline.Activity, key func(string) string) map[string]*kernelIdentity {
	out := make(map[string]*kernelIdentity)
	for _, a := range acts {
		if a.Subtype != "kernel" {
			continue
		}
		k := key(a.Name)
		id := out[k]
		if id == nil {
			id = &kernelIdentity{names: make(map[string]bool), modules: make(map[uint32]bool)}
			out[k] = id
		}
		id.names[a.Name] = true
		id.modules[a.Module] = true
	}
	return out
}

func only[K comparable](m map[K]bool) (K, bool) {
	var zero K
	if len(m) != 1 {
		return zero, false
	}
	for k := range m {
		return k, true
	}
	return zero, false
}

// captureArch returns the architecture a capture ran on, such as "sm_121",
// or "" when its provenance does not say.
func captureArch(cap *cudaprof.Capture) string {
	var prov deviceProvenance
	if data, ok := cap.Files["capture-provenance.json"]; !ok || json.Unmarshal(data, &prov) != nil {
		return ""
	}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(prov.Arch)), "sm_") {
		if norm := devicetable.Normalize(prov.Arch); norm != "" {
			return norm
		}
	}
	major, minor, ok := strings.Cut(prov.ComputeCapability, ".")
	if !ok || major == "" || minor == "" {
		return ""
	}
	return "sm_" + major + minor
}

// edgeDeviceArch returns the architecture of the device the capture names
// in the GPU readings at its capture-range edges, such as "NVIDIA GB10".
// It is "" unless every reading names one product of the device table (see
// [devicetable.LookupDeviceName]) and the products share an architecture:
// the readings are in NVML's order, which does not say which device the
// kernels ran on.
func edgeDeviceArch(cap *cudaprof.Capture) string {
	arch := ""
	for _, name := range edgeDeviceNames(cap) {
		p, err := devicetable.LookupDeviceName(name)
		if err != nil {
			return ""
		}
		dev, err := sass.LookupDevice(p.Target)
		if err != nil || arch != "" && dev.Architecture != arch {
			return ""
		}
		arch = dev.Architecture
	}
	return arch
}

// edgeDeviceNames returns the distinct device names in the GPU readings at
// the capture's capture-range edges, in the order read. A device read
// without a name is "".
func edgeDeviceNames(cap *cudaprof.Capture) []string {
	if cap == nil {
		return nil
	}
	data := cap.Files["capture-status.json"]
	var wrapped struct {
		Status json.RawMessage `json:"status"`
	}
	if json.Unmarshal(data, &wrapped) == nil && len(wrapped.Status) > 0 {
		data = wrapped.Status
	}
	var status struct {
		PhaseReceipt struct {
			Edges []capturePhaseEdge `json:"edges"`
		} `json:"phase_receipt"`
	}
	if json.Unmarshal(data, &status) != nil {
		return nil
	}
	var names []string
	for _, e := range status.PhaseReceipt.Edges {
		if e.GPU == nil {
			continue
		}
		for _, d := range e.GPU.Devices {
			if !slices.Contains(names, d.Name) {
				names = append(names, d.Name)
			}
		}
	}
	return names
}

// imageArchs returns the architectures the capture's module images were
// built for, read from each image's ELF header, in ascending order. An image
// that records none is left out.
func imageArchs(cap *cudaprof.Capture) []string {
	if cap == nil {
		return nil
	}
	files := []string{cap.Code.CUBIN}
	for _, m := range cap.Modules {
		files = append(files, m.Code.CUBIN)
	}
	var sms []int
	for _, file := range files {
		data := cap.Files[file]
		if len(data) == 0 {
			continue
		}
		sm, err := elfinspect.Arch(bytes.NewReader(data))
		if err != nil || slices.Contains(sms, sm) {
			continue
		}
		sms = append(sms, sm)
	}
	slices.Sort(sms)
	archs := make([]string, len(sms))
	for i, sm := range sms {
		archs[i] = fmt.Sprintf("sm_%d", sm)
	}
	return archs
}

// imageArch returns the one architecture the capture's module images were
// built for, or "" when no image records one or its images disagree. That
// is the architecture the code was compiled for, which a later device of
// the same family also runs: it stands in for the device only when nothing
// records the device. Images that disagree stand in for none: a process
// also loads library images built for an earlier architecture of the
// family, and no image says which one the device is.
func imageArch(cap *cudaprof.Capture) string {
	if archs := imageArchs(cap); len(archs) == 1 {
		return archs[0]
	}
	return ""
}

// archUnknown says why nothing names the architecture to compute a
// capture's blocks per SM for. A capture whose range edges name a device
// has recorded its device, so the reason then says the names did not give
// an architecture, not that the device is unrecorded.
func archUnknown(cap *cudaprof.Capture) string {
	archs := imageArchs(cap)
	if len(archs) < 2 {
		return "the capture records no device architecture; name it with -arch"
	}
	built := strings.Join(archs[:len(archs)-1], ", ") + " and " + archs[len(archs)-1]
	names := edgeDeviceNames(cap)
	if len(names) == 0 {
		return fmt.Sprintf("the capture does not record its device's architecture and its module images were built for %s, so none stands in for it; name the device with -arch", built)
	}
	for i, name := range names {
		names[i] = strconv.Quote(name)
		if name == "" {
			names[i] = "an unnamed device"
		}
	}
	return fmt.Sprintf("the capture's range edges name %s, which the device table does not resolve to one architecture, and its module images were built for %s, so none stands in for it; name the device with -arch",
		strings.Join(names, ", "), built)
}

// resolveArch returns the architecture residency is computed for and where
// it came from: the -arch flag, the capture's provenance, the device it
// names at its capture-range edges, or its module images. A flag that
// contradicts what the capture records is an error.
func resolveArch(cap *cudaprof.Capture, flag string) (arch, basis string, err error) {
	recorded, recordedBasis := captureArch(cap), "capture provenance"
	if recorded == "" {
		recorded, recordedBasis = edgeDeviceArch(cap), "device names at range edges"
	}
	if recorded == "" {
		recorded, recordedBasis = imageArch(cap), "module images"
	}
	if flag == "" {
		if recorded == "" {
			return "", "", nil
		}
		return recorded, recordedBasis, nil
	}
	dev, err := sass.LookupDevice(flag)
	if err != nil {
		return "", "", fmt.Errorf("-arch: %w", err)
	}
	if recorded != "" && recorded != dev.Architecture {
		return "", "", fmt.Errorf("-arch %s: the %s say %s", flag, recordedBasis, recorded)
	}
	return dev.Architecture, "-arch", nil
}

// archNote returns what a report should say about the architecture its
// blocks per SM are computed for: that module images stand in for the
// device, or that they cannot because they disagree. It is "" when the
// capture or a flag names the architecture, or nothing suggests one.
func archNote(cap *cudaprof.Capture, arch, basis string) string {
	if basis == "module images" {
		return fmt.Sprintf("blk/SM is computed for %s, the architecture the module images were built for; the capture does not record its device, and a later device of the family runs the same images. Name the device with -arch.", arch)
	}
	if arch == "" && len(imageArchs(cap)) > 1 {
		return "blk/SM is unknown: " + archUnknown(cap) + "."
	}
	return ""
}

// A resourceResolver joins kernels to the module images and census a report
// was given.
type resourceResolver struct {
	cap    *cudaprof.Capture
	arch   string
	census kernelCensus

	// images caches the kernels each module image defines, by file name,
	// and sizes their section sizes.
	images map[string]map[string]*sass.KernelResource
	sizes  map[string]*sectionSizes
}

func newResourceResolver(cap *cudaprof.Capture, arch string, census kernelCensus) *resourceResolver {
	return &resourceResolver{cap: cap, arch: arch, census: census, images: make(map[string]map[string]*sass.KernelResource)}
}

// image returns the kernels the named capture file defines, or nil when it
// is absent or not a module image.
func (r *resourceResolver) image(file string) map[string]*sass.KernelResource {
	if file == "" {
		return nil
	}
	if m, ok := r.images[file]; ok {
		return m
	}
	var m map[string]*sass.KernelResource
	if data := r.cap.Files[file]; len(data) > 0 {
		if !strings.HasPrefix(string(data[:min(4, len(data))]), "\x7fELF") {
			if b, err := hex.DecodeString(strings.TrimSpace(string(data))); err == nil {
				data = b
			}
		}
		if ks, err := sass.InspectCubin(data); err == nil {
			m = make(map[string]*sass.KernelResource, len(ks))
			for i := range ks {
				m[ks[i].Name] = &ks[i]
			}
		}
	}
	r.images[file] = m
	return m
}

// module returns the module identified by the launch records. Legacy images
// without a driver ID can match a unique symbol when the launch records
// agree on the module ID.
func (r *resourceResolver) module(id *kernelIdentity) (cudaprof.CodeFiles, string, bool) {
	driver, ok := only(id.modules)
	if !ok {
		return cudaprof.CodeFiles{}, "", false
	}
	name, oneName := only(id.names)
	conflictingImages := make(map[string]bool)
	if driver != 0 {
		var found []cudaprof.Module
		for _, m := range r.cap.Modules {
			if m.DriverID == driver {
				found = append(found, m)
			} else if m.DriverID != 0 && m.Code.CUBIN != "" {
				conflictingImages[m.Code.CUBIN] = true
			}
		}
		if len(found) == 1 {
			return found[0].Code, found[0].ImageSHA256, true
		}
		if len(found) > 1 {
			return cudaprof.CodeFiles{}, "", false
		}
	}
	if !oneName {
		return cudaprof.CodeFiles{}, "", false
	}
	legacyImage := func(file string) bool {
		// The same capture file can also be named by a top-level or
		// unnumbered module role. Its numbered role still applies.
		return !conflictingImages[file] && r.image(file)[name] != nil
	}
	var found []cudaprof.Module
	for _, m := range r.cap.Modules {
		if driver != 0 && m.DriverID != 0 {
			continue
		}
		if legacyImage(m.Code.CUBIN) {
			found = append(found, m)
		}
	}
	switch {
	case len(found) == 1:
		return found[0].Code, found[0].ImageSHA256, true
	case len(found) == 0 && legacyImage(r.cap.Code.CUBIN):
		return r.cap.Code, "", true
	}
	return cudaprof.CodeFiles{}, "", false
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// resolve fills in what the capture's modules and the census add to a
// kernel's launch records, and computes its resident blocks per SM.
func (r *resourceResolver) resolve(res cudaprof.Resources, id *kernelIdentity) KernelResources {
	out := KernelResources{Resources: res}
	if res.RegistersPerThread.Known {
		out.RegistersBasis = "launch records"
	}
	name, oneName := only(id.names)
	var elf *sass.KernelResource
	if code, image, ok := r.module(id); ok {
		out.ModuleSHA256 = image
		if data := r.cap.Files[code.CUBIN]; out.ModuleSHA256 == "" && len(data) > 0 {
			out.ModuleSHA256 = sha256Hex(data)
		}
		if data := r.cap.Files[code.Source]; code.Source != "" && len(data) > 0 {
			out.SourceSHA256, out.SourceBasis = sha256Hex(data), "capture"
		}
		if oneName {
			elf = r.image(code.CUBIN)[name]
			if elf != nil {
				out.imageStaticShared = &elf.StaticSharedMem
			}
		}
	}
	if oneName && len(id.modules) == 1 {
		if e, ok := r.census.lookup(name, r.arch); ok {
			if !out.RegistersPerThread.Known {
				out.RegistersPerThread = cudaprof.Resource{Value: uint32(e.registers), Known: true}
				out.RegistersBasis = "census"
			}
			if out.SourceSHA256 == "" && e.source != "" {
				out.SourceSHA256, out.SourceBasis = e.source, "census "+e.unit
			}
		}
	}
	out.BlocksPerSMUnknown = r.blocks(&out, name, elf)
	return out
}

// blocks sets out's resident blocks per SM, or returns why it is unknown.
func (r *resourceResolver) blocks(out *KernelResources, name string, elf *sass.KernelResource) string {
	if r.arch == "" {
		return archUnknown(r.cap)
	}
	dev, err := sass.LookupProbedDevice(r.arch)
	if err != nil {
		return err.Error()
	}
	type input struct {
		what string
		r    cudaprof.Resource
	}
	inputs := []input{{"threads per block", out.ThreadsPerBlock}, {"dynamic shared memory", out.DynamicSharedBytes}}
	if elf == nil {
		inputs = append(inputs, input{"registers per thread", out.RegistersPerThread})
	}
	for _, in := range inputs {
		switch {
		case !in.r.Known:
			return in.what + " unknown"
		case in.r.Varies:
			return in.what + " varies across launches"
		}
	}
	k := sass.KernelResource{Name: name, Registers: int(out.RegistersPerThread.Value)}
	basis := "launch records"
	switch {
	case elf != nil:
		k, basis = *elf, "module image and launch records"
	case !out.StaticSharedBytes.Known:
		return "static shared memory unknown"
	case out.StaticSharedBytes.Value != 0 || out.DynamicSharedBytes.Value != 0:
		// An SM is charged the image's .nv.shared size, which includes a
		// reservation the launch record's declared size does not.
		return "the shared memory an SM is charged is in the module image, which the capture does not hold"
	}
	rep := k.CalculateDevice(dev, int(out.ThreadsPerBlock.Value), int(out.DynamicSharedBytes.Value))
	if !rep.Available {
		return rep.UnavailableReason
	}
	blocks := rep.ActiveBlocks
	out.BlocksPerSM, out.BlocksPerSMLimit, out.BlocksPerSMBasis = &blocks, rep.LimitingFactor, basis
	out.BlocksPerSMUpperBound = dev.HasTMEM() && blocks > 0
	return ""
}

// A censusEntry is one entry function of a kernelbudget census.
type censusEntry struct {
	unit, arch, source string
	registers          int
}

// kernelCensus indexes a census by mangled kernel name.
type kernelCensus map[string][]censusEntry

// readCensus reads a census in the format of
// nvidia/x/compile/budget/testdata/census.jsonl: one JSON object per line
// holding a unit, the architecture it was compiled for, the SHA-256 of its
// source and the lines ptxas -v printed.
func readCensus(path string) (kernelCensus, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	census := make(kernelCensus)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1<<20), 64<<20)
	for n := 1; sc.Scan(); n++ {
		var line struct {
			Unit   string   `json:"unit"`
			Arch   string   `json:"arch"`
			Source string   `json:"source_sha256"`
			PTXAS  []string `json:"ptxas"`
		}
		if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, n, err)
		}
		if line.Unit == "" {
			continue // the header line names the toolkit
		}
		rep, err := ptx.ParsePTXASInfo(strings.NewReader(strings.Join(line.PTXAS, "\n")))
		if err != nil {
			return nil, fmt.Errorf("%s:%d: unit %s: %w", path, n, line.Unit, err)
		}
		for _, fn := range rep.Functions() {
			if !fn.Entry || fn.Registers == 0 {
				continue
			}
			census[fn.Name] = append(census[fn.Name], censusEntry{unit: line.Unit, arch: line.Arch, source: line.Source, registers: fn.Registers})
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return census, nil
}

// lookup returns the census entry of a kernel on an architecture. The census
// names feature-qualified targets, so sm_121 matches sm_121 and sm_121a. It
// reports false when no entry matches or the matching entries disagree: two
// units that define one kernel name differently are no evidence of which ran.
func (c kernelCensus) lookup(name, arch string) (censusEntry, bool) {
	if arch == "" {
		return censusEntry{}, false
	}
	base := devicetable.Normalize(arch)
	var found censusEntry
	n := 0
	for _, e := range c[name] {
		if e.arch != arch && e.arch != arch+"a" && (base == "" || devicetable.Normalize(e.arch) != base) {
			continue
		}
		if n > 0 && (e.registers != found.registers || e.source != found.source) {
			return censusEntry{}, false
		}
		found = e
		n++
	}
	return found, n > 0
}
