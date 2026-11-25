package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// KernelProvenance describes the code attributed to recorded kernel executions.
type KernelProvenance struct {
	Kernel      string               `json:"kernel"`
	Module      string               `json:"module,omitempty"`
	Library     string               `json:"library,omitempty"`
	LibVersion  string               `json:"lib_version,omitempty"`
	PTXVersion  string               `json:"ptx_version,omitempty"`
	PTXTarget   string               `json:"ptx_target,omitempty"`
	PTXSHA256   string               `json:"ptx_sha256,omitempty"`
	CUBINSHA256 string               `json:"cubin_sha256,omitempty"`
	Launches    uint64               `json:"launches"`
	Math        sass.MathFingerprint `json:"math"`
}

func librarySONAMEVersion(name string) string {
	_, version, _ := strings.Cut(name, ".so.")
	return version
}

type provenanceDrift struct {
	Kernel string `json:"kernel"`
	Kind   string `json:"kind"`
}

type provenanceDiff struct {
	Base   []KernelProvenance `json:"base"`
	Target []KernelProvenance `json:"target"`
	Drift  []provenanceDrift  `json:"drift"`
}

func readKernelProvenance(path, filter string, limits cudaprof.Limits) ([]KernelProvenance, error) {
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return nil, err
	}
	_, recs, err := decodeSliceInput(cap, 0, 0)
	if err != nil {
		return nil, err
	}
	if err := recs.CheckTimed(); err != nil {
		return nil, err
	}
	if len(recs.Graphs) != 0 {
		return nil, fmt.Errorf("capture contains graph replay envelopes; recapture with --graph-trace=node")
	}
	type proc struct {
		pid, generation uint64
	}
	type image struct {
		module cudaprof.Module
		owner  proc
	}
	modules := make(map[uint32][]image)
	for _, m := range cap.Modules {
		pid, gen, _ := parseWorkerPrefix(m.ID)
		if m.DriverID != 0 {
			modules[m.DriverID] = append(modules[m.DriverID], image{m, proc{pid, gen}})
		}
	}
	owners := make(map[string]proc)
	for _, j := range recs.Journals {
		owners[j.Name] = proc{j.Process, j.Generation}
	}
	type kernelKey struct {
		name, module string
	}
	counts := make(map[kernelKey]uint64)
	code := make(map[string]cudaprof.Module)
	for _, a := range recs.Activities {
		if a.Subtype != "kernel" || !matchesKernel(filter, a.Name) {
			continue
		}
		var selected cudaprof.Module
		for _, m := range modules[a.Module] {
			if m.owner != (proc{}) && m.owner != owners[a.Journal] {
				continue
			}
			if selected.ID != "" {
				selected = cudaprof.Module{}
				break
			}
			selected = m.module
		}
		if selected.ID != "" {
			code[selected.ID] = selected
		}
		counts[kernelKey{a.Name, selected.ID}]++
	}
	if len(counts) == 0 {
		return nil, fmt.Errorf("capture holds no matching kernel execution records")
	}
	type parsedImage struct {
		sass *sass.Disassembly
		ptx  *ptx.Module
		info KernelProvenance
	}
	images := make(map[string]parsedImage)
	out := make([]KernelProvenance, 0, len(counts))
	for key, count := range counts {
		m := code[key.module]
		p, ok := images[key.module]
		if !ok {
			p.info = KernelProvenance{Module: m.ID, Library: m.LoadingLibrary, LibVersion: m.LibraryVersion, PTXSHA256: m.PTXSHA256}
			if b := cap.Files[m.Code.CUBIN]; len(b) != 0 {
				p.info.CUBINSHA256 = sha256Hex(b)
				if m.ImageSHA256 != "" && m.ImageSHA256 != p.info.CUBINSHA256 {
					return nil, fmt.Errorf("module %s: retained cubin differs from recorded image digest", m.ID)
				}
			} else if m.Code.PTX == "" {
				p.info.CUBINSHA256 = m.ImageSHA256
			}
			if b := cap.Files[m.Code.PTX]; len(b) != 0 {
				digest := sha256Hex(b)
				if p.info.PTXSHA256 != "" && p.info.PTXSHA256 != digest {
					return nil, fmt.Errorf("module %s: retained PTX differs from recorded input digest", m.ID)
				}
				p.info.PTXSHA256 = digest
				if parsed, err := ptx.ParseBytes(b); err == nil {
					p.ptx = parsed
					p.info.PTXVersion, p.info.PTXTarget = parsed.Version, parsed.Target
				}
			}
			if b := cap.Files[m.Code.SASS]; len(b) != 0 {
				p.sass, _ = sass.ParseString(string(b))
			} else if b := cap.Files[m.Code.CUBIN]; len(b) != 0 {
				p.sass, _ = sass.DisassembleCUBIN(b)
			}
			images[key.module] = p
		}
		row := p.info
		row.Kernel, row.Launches = key.name, count
		var sf *sass.Function
		var pf *ptx.Kernel
		if p.sass != nil {
			sf = p.sass.Function(key.name)
		}
		if p.ptx != nil {
			pf = p.ptx.Kernel(key.name)
		}
		row.Math = sass.FingerprintMath(sf, pf)
		out = append(out, row)
	}
	slices.SortFunc(out, func(a, b KernelProvenance) int {
		return cmp.Or(cmp.Compare(a.Kernel, b.Kernel), cmp.Compare(a.Module, b.Module))
	})
	return out, nil
}

func compareKernelProvenance(base, target []KernelProvenance) provenanceDiff {
	rep := provenanceDiff{Base: base, Target: target, Drift: make([]provenanceDrift, 0)}
	group := func(rows []KernelProvenance) map[string][]KernelProvenance {
		groups := make(map[string][]KernelProvenance)
		for _, row := range rows {
			groups[row.Kernel] = append(groups[row.Kernel], row)
		}
		return groups
	}
	b, t := group(base), group(target)
	kernels := make(map[string]bool)
	for k := range b {
		kernels[k] = true
	}
	for k := range t {
		kernels[k] = true
	}
	for _, k := range slices.Sorted(maps.Keys(kernels)) {
		a, z := b[k], t[k]
		add := func(kind string) { rep.Drift = append(rep.Drift, provenanceDrift{k, kind}) }
		if len(a) == 0 {
			add("added")
			continue
		}
		if len(z) == 0 {
			add("removed")
			continue
		}
		for _, field := range []struct {
			kind  string
			value func(KernelProvenance) string
		}{
			{"lib", func(r KernelProvenance) string { return r.Library }},
			{"lib", func(r KernelProvenance) string { return r.LibVersion }},
			{"cubin", func(r KernelProvenance) string { return r.CUBINSHA256 }},
			{"ptx", func(r KernelProvenance) string { return r.PTXSHA256 }},
		} {
			set := func(rows []KernelProvenance) map[string]bool {
				m := make(map[string]bool)
				for _, r := range rows {
					value := field.value(r)
					if value == "" {
						return nil
					}
					m[value] = true
				}
				return m
			}
			x, y := set(a), set(z)
			if x != nil && y != nil && !maps.Equal(x, y) &&
				(len(rep.Drift) == 0 || rep.Drift[len(rep.Drift)-1] != (provenanceDrift{k, field.kind})) {
				add(field.kind)
			}
		}
		if len(a) == 1 && len(z) == 1 && a[0].Math.Source != "" && a[0].Math.Source == z[0].Math.Source {
			x, y := a[0].Math, z[0].Math
			if x.DivRNCount != y.DivRNCount || x.RecipFMACount != y.RecipFMACount ||
				x.RsqrtApprox != y.RsqrtApprox || !maps.Equal(x.SHFLModes, y.SHFLModes) ||
				math.Abs(x.ContractionPct-y.ContractionPct) > 1 {
				add("math")
			}
		}
	}
	return rep
}

func runProvenanceDiff(w io.Writer, paths []string, filter, fail string, asJSON bool, limits cudaprof.Limits) error {
	base, err := readKernelProvenance(paths[0], filter, limits)
	if err != nil {
		return fmt.Errorf("read base provenance: %w", err)
	}
	target, err := readKernelProvenance(paths[1], filter, limits)
	if err != nil {
		return fmt.Errorf("read target provenance: %w", err)
	}
	rep := compareKernelProvenance(base, target)
	if asJSON {
		if err := json.NewEncoder(w).Encode(rep); err != nil {
			return err
		}
	} else {
		fmt.Fprintf(w, "Kernel provenance: %d base rows, %d target rows, %d observed drifts\n", len(base), len(target), len(rep.Drift))
		for _, side := range [][]KernelProvenance{base, target} {
			for _, row := range side {
				if row.Module == "" || row.Math.Source == "" || row.Library == "" {
					fmt.Fprintf(w, "  unavailable provenance fields: %s (module=%t caller=%t math=%t)\n",
						row.Kernel, row.Module != "", row.Library != "", row.Math.Source != "")
				}
			}
		}
		for _, row := range rep.Drift {
			fmt.Fprintf(w, "  %s: %s\n", row.Kernel, row.Kind)
		}
	}
	for _, row := range rep.Drift {
		if fail == "any" || fail == row.Kind {
			return &exitCodeError{Code: 2, Err: fmt.Errorf("kernel provenance drift (%s): %s", row.Kind, row.Kernel)}
		}
	}
	return nil
}

func warnProvenanceUnavailable(err error) {
	fmt.Fprintf(os.Stderr, "cudaprof diff: provenance unavailable: %v\n", err)
}
