package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaprof/kernelstat"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/elfinspect"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// KernelResources is what one kernel occupies on an SM, each value with
// where it came from. A value the capture does not hold is unknown: nothing
// here falls back to a default.
type KernelResources struct {
	kernelstat.Resources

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
func captureArch(cap *cudacapture.Capture) string {
	var prov deviceProvenance
	if data, ok := cap.Files["capture-provenance.json"]; !ok || json.Unmarshal(data, &prov) != nil {
		return ""
	}
	if strings.HasPrefix(prov.Arch, "sm_") {
		return prov.Arch
	}
	major, minor, ok := strings.Cut(prov.ComputeCapability, ".")
	if !ok || major == "" || minor == "" {
		return ""
	}
	return "sm_" + major + minor
}

// imageArch returns the architecture the capture's module images were built
// for, read from each image's ELF header, or "" when the capture holds no
// image that records one or its images disagree. That is the architecture
// the code was compiled for, which a later device of the same family also
// runs: it stands in for the device only when nothing records the device.
func imageArch(cap *cudacapture.Capture) string {
	arch := ""
	files := []string{cap.Code.CUBIN}
	for _, m := range cap.Modules {
		files = append(files, m.Code.CUBIN)
	}
	for _, file := range files {
		data := cap.Files[file]
		if len(data) == 0 {
			continue
		}
		sm, err := elfinspect.Arch(bytes.NewReader(data))
		if err != nil {
			continue
		}
		a := fmt.Sprintf("sm_%d", sm)
		if arch != "" && a != arch {
			return ""
		}
		arch = a
	}
	return arch
}

// resolveArch returns the architecture residency is computed for and where
// it came from: the -arch flag, the capture's provenance, or its module
// images. A flag that contradicts what the capture records is an error.
func resolveArch(cap *cudacapture.Capture, flag string) (arch, basis string, err error) {
	recorded, recordedBasis := captureArch(cap), "capture provenance"
	if recorded == "" {
		recorded, recordedBasis = imageArch(cap), "module images"
	}
	if flag == "" {
		if recorded == "" {
			return "", "", nil
		}
		return recorded, recordedBasis, nil
	}
	dev, err := cudaoccupancy.LookupDevice(flag)
	if err != nil {
		return "", "", fmt.Errorf("-arch: %w", err)
	}
	if recorded != "" && recorded != dev.Architecture {
		return "", "", fmt.Errorf("-arch %s: the %s say %s", flag, recordedBasis, recorded)
	}
	return dev.Architecture, "-arch", nil
}

// A resourceResolver joins kernels to the module images and census a report
// was given.
type resourceResolver struct {
	cap    *cudacapture.Capture
	arch   string
	census kernelCensus

	// images caches the kernels each module image defines, by file name,
	// and sizes their section sizes.
	images map[string]map[string]*cudaoccupancy.KernelResource
	sizes  map[string]*sectionSizes
}

func newResourceResolver(cap *cudacapture.Capture, arch string, census kernelCensus) *resourceResolver {
	return &resourceResolver{cap: cap, arch: arch, census: census, images: make(map[string]map[string]*cudaoccupancy.KernelResource)}
}

// image returns the kernels the named capture file defines, or nil when it
// is absent or not a module image.
func (r *resourceResolver) image(file string) map[string]*cudaoccupancy.KernelResource {
	if file == "" {
		return nil
	}
	if m, ok := r.images[file]; ok {
		return m
	}
	var m map[string]*cudaoccupancy.KernelResource
	if data := r.cap.Files[file]; len(data) > 0 {
		if !strings.HasPrefix(string(data[:min(4, len(data))]), "\x7fELF") {
			if b, err := hex.DecodeString(strings.TrimSpace(string(data))); err == nil {
				data = b
			}
		}
		if ks, err := cudaoccupancy.InspectCubin(data); err == nil {
			m = make(map[string]*cudaoccupancy.KernelResource, len(ks))
			for i := range ks {
				m[ks[i].Name] = &ks[i]
			}
		}
	}
	r.images[file] = m
	return m
}

// module returns the one module a kernel ran from: the module its launch
// records number, or failing that the one module whose image defines its
// symbol. It reports false when the records name several modules, the
// driver's number is shared by several stored modules, or no module or
// several define the symbol.
func (r *resourceResolver) module(id *kernelIdentity) (cudacapture.CodeFiles, string, bool) {
	name, oneName := only(id.names)
	if driver, ok := only(id.modules); ok && driver != 0 {
		var found []cudacapture.Module
		for _, m := range r.cap.Modules {
			if m.DriverID == driver {
				found = append(found, m)
			}
		}
		if len(found) == 1 {
			return found[0].Code, found[0].ImageSHA256, true
		}
		if len(found) > 1 {
			return cudacapture.CodeFiles{}, "", false
		}
	}
	if !oneName {
		return cudacapture.CodeFiles{}, "", false
	}
	var found []cudacapture.Module
	for _, m := range r.cap.Modules {
		if r.image(m.Code.CUBIN)[name] != nil {
			found = append(found, m)
		}
	}
	switch {
	case len(found) == 1:
		return found[0].Code, found[0].ImageSHA256, true
	case len(found) == 0 && r.image(r.cap.Code.CUBIN)[name] != nil:
		return r.cap.Code, "", true
	}
	return cudacapture.CodeFiles{}, "", false
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// resolve fills in what the capture's modules and the census add to a
// kernel's launch records, and computes its resident blocks per SM.
func (r *resourceResolver) resolve(res kernelstat.Resources, id *kernelIdentity) KernelResources {
	out := KernelResources{Resources: res}
	if res.RegistersPerThread.Known {
		out.RegistersBasis = "launch records"
	}
	name, oneName := only(id.names)
	var elf *cudaoccupancy.KernelResource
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
		}
	}
	if oneName {
		if e, ok := r.census.lookup(name, r.arch); ok {
			if !out.RegistersPerThread.Known {
				out.RegistersPerThread = kernelstat.Resource{Value: uint32(e.registers), Known: true}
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
func (r *resourceResolver) blocks(out *KernelResources, name string, elf *cudaoccupancy.KernelResource) string {
	if r.arch == "" {
		return "the capture records no device architecture; name it with -arch"
	}
	dev, err := cudaoccupancy.LookupProbedDevice(r.arch)
	if err != nil {
		return err.Error()
	}
	type input struct {
		what string
		r    kernelstat.Resource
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
	k := cudaoccupancy.KernelResource{Name: name, Registers: int(out.RegistersPerThread.Value)}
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
	out.BlocksPerSMUpperBound = dev.TMEMColumnsPerSM > 0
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
// nvidia/x/kernelbudget/testdata/census.jsonl: one JSON object per line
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
		rep, err := ptxasinfo.Parse(strings.NewReader(strings.Join(line.PTXAS, "\n")))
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
	var found censusEntry
	n := 0
	for _, e := range c[name] {
		if e.arch != arch && e.arch != arch+"a" {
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
