package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"reflect"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func runKernelStallmap(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("cudaprof kernel stallmap", flag.ContinueOnError)
	fs.SetOutput(stdout)
	kernel := fs.String("kernel", "", "exact symbol of an eager kernel in the PC capture")
	arch := fs.String("arch", "", "exact target of the retained CUBIN")
	module := fs.String("module-sha256", "", "expected loaded CUBIN SHA-256")
	expect := fs.String("expect", "", "compare the reconstructed map to this JSON file")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 1 || *kernel == "" || *arch == "" || !trialDigest(*module) {
		return errors.New("use cudaprof kernel stallmap -kernel NAME -arch ARCH -module-sha256 DIGEST [-expect MAP] PC_CAPTURE")
	}
	cap, _, err := readAlignmentCapture(fs.Arg(0), cudaprof.Limits{})
	if err != nil {
		return fmt.Errorf("read PC capture: %w", err)
	}
	m, err := rebuildKernelStallmap(cap, *kernel, *arch, *module, disassembleModule)
	if err != nil {
		return err
	}
	if *expect != "" {
		data, err := traceReadBounded(*expect, 64<<20)
		if err != nil {
			return fmt.Errorf("read expected stall map: %w", err)
		}
		var pinned stallmap.Map
		d := json.NewDecoder(bytes.NewReader(data))
		d.DisallowUnknownFields()
		if err := d.Decode(&pinned); err != nil {
			return fmt.Errorf("read expected stall map: %w", err)
		}
		if err := d.Decode(new(any)); err != io.EOF {
			return errors.New("expected stall map contains trailing data")
		}
		if !reflect.DeepEqual(m, &pinned) {
			return errors.New("expected stall map differs from the journal and CUBIN reconstruction")
		}
	}
	return json.NewEncoder(stdout).Encode(m)
}

func rebuildKernelStallmap(cap *cudaprof.Capture, kernel, arch, digest string, disassemble func([]byte) (*sass.Disassembly, error)) (*stallmap.Map, error) {
	if cap == nil || kernel == "" || arch == "" || !trialDigest(digest) {
		return nil, errors.New("stall map requires a retained PC capture, kernel, target and CUBIN digest")
	}
	status, timelineRecords, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return nil, err
	}
	if status.CaptureError != "" || len(status.UnfinalizedChildPIDs) != 0 {
		return nil, errors.New("stall map requires a finalized PC capture without producer errors")
	}
	sessionBytes, err := hex.DecodeString(status.Session)
	if err != nil || len(sessionBytes) != 16 {
		return nil, errors.New("PC capture has no valid injector session")
	}
	var session [16]byte
	copy(session[:], sessionBytes)
	var journal timeline.Journal
	for _, j := range timelineRecords.Journals {
		if j.NoCUDA {
			continue
		}
		if journal.Name != "" || j.Process == 0 || j.Generation == 0 {
			return nil, errors.New("stall map requires one CUDA journal process and generation")
		}
		journal = j
	}
	if journal.Name == "" {
		return nil, errors.New("PC capture has no CUDA journal")
	}
	var module uint32
	var device uint32
	var launches int
	var nanos float64
	for _, a := range timelineRecords.Activities {
		if a.Journal != journal.Name || a.Subtype != "kernel" || a.Name != kernel {
			continue
		}
		if a.Module == 0 || a.End <= a.Start || a.GraphID != 0 || a.GraphNodeID != 0 ||
			(module != 0 && (module != a.Module || device != a.Device)) {
			return nil, errors.New("PC capture lacks an unambiguous eager kernel and module")
		}
		module, device = a.Module, a.Device
		launches++
		nanos += float64(a.End - a.Start)
	}
	if module == 0 {
		return nil, fmt.Errorf("PC capture has no timed eager activity for %q", kernel)
	}
	if err := verifyTrialModule(cap, status.Modules, module, digest); err != nil {
		return nil, err
	}
	var cubin []byte
	for _, m := range cap.Modules {
		if m.DriverID == module {
			cubin = cap.Files[m.Code.CUBIN]
			break
		}
	}
	target, err := sass.ReadTarget(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("read retained CUDA ELF target: %w", err)
	}
	if target.String() != arch {
		return nil, fmt.Errorf("retained CUDA ELF target %q differs from %q", target.String(), arch)
	}
	journals, err := requireJournals(cap)
	if err != nil {
		return nil, err
	}
	maxRecords, maxBytes := decodeLimits(cap, 0, 0)
	samples, total, err := replayPCJournal(journals[journal.Name], maxRecords, maxBytes,
		wire.Identity{Session: session, Process: journal.Process, Generation: journal.Generation}, kernel, module, digest, len(cubin))
	if err != nil {
		return nil, fmt.Errorf("PC journal %s: %w", journal.Name, err)
	}

	dis, err := disassemble(cubin)
	if err != nil {
		return nil, fmt.Errorf("disassemble retained CUBIN with source lines: %w", err)
	}
	var fn *sass.Function
	for _, f := range dis.Functions {
		if f.Name == kernel {
			if fn != nil {
				return nil, fmt.Errorf("ambiguous SASS entry %q", kernel)
			}
			fn = f
		}
	}
	if fn == nil {
		return nil, fmt.Errorf("retained CUBIN disassembly has no exact entry %q", kernel)
	}
	if err := checkStallmapInstructionOffsets(cubin, fn); err != nil {
		return nil, err
	}
	m, err := stallmap.Build(kernel, samples, fn, cubin)
	if err != nil {
		return nil, err
	}
	if m.TotalSamples != total || m.UnknownSamples != 0 || m.UnlocatedSamples != 0 {
		return nil, fmt.Errorf("sampled PCs disagree with source-linked SASS: replayed %d of %d samples, %d unknown and %d without source lines",
			m.TotalSamples, total, m.UnknownSamples, m.UnlocatedSamples)
	}
	m.Arch = target.String()
	m.Device = captureDeviceOf(cap).Name
	m.Launches, m.GPUTimeNs = launches, nanos
	return m, nil
}

func checkStallmapInstructionOffsets(cubin []byte, fn *sass.Function) error {
	f, err := cudaelf.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return err
	}
	defer f.Close()
	sec := f.Section(".text." + fn.Name)
	if sec == nil || sec.Size == 0 {
		return fmt.Errorf("retained CUBIN has no code for %s", fn.Name)
	}
	var prev uint64
	for i, in := range fn.Instructions {
		if in.Opcode == "" || (i > 0 && in.Address <= prev) || in.Address < fn.BaseAddress ||
			in.Address-fn.BaseAddress >= sec.Size || (in.Address-fn.BaseAddress)%16 != 0 {
			return fmt.Errorf("invalid SASS instruction at %#x for %s", in.Address, fn.Name)
		}
		prev = in.Address
	}
	return nil
}

func pcReplaySummary(data []byte) error {
	var p struct {
		Dropped      *uint64 `json:"pc_dropped"`
		HardwareLost *uint64 `json:"pc_hw_dropped"`
		Unkeyed      *uint64 `json:"pc_unkeyed"`
		Overflows    *uint64 `json:"pc_overflows"`
	}
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	for _, v := range []*uint64{p.Dropped, p.HardwareLost, p.Unkeyed, p.Overflows} {
		if v == nil || *v != 0 {
			return errors.New("PC sampling summary has missing or nonzero loss counters")
		}
	}
	return nil
}

// replayPCJournal uses the retained wire records. The pprof projection uses
// broad stall groups and cannot recover the original per-PC reason counts.
func replayPCJournal(data []byte, maxRecords, maxBytes int64, id wire.Identity, kernel string, module uint32, digest string, cubinSize int) ([]limiter.PCSample, uint64, error) {
	return replayPCJournalWithSummary(data, maxRecords, maxBytes, id, kernel, module, digest, cubinSize, nil)
}

type pcReplayDetails struct {
	counts     capturePCSampling
	capability pcReplayCapability
}

type pcReplayCapability struct {
	PCSampling   string `json:"pc_sampling"`
	Period       uint32 `json:"pc_sampling_period"`
	RuntimeCUPTI uint32 `json:"runtime_cupti"`
}

func (c pcReplayCapability) valid() bool {
	return c.PCSampling == "requested" && c.Period >= 5 && c.Period <= 31 && c.RuntimeCUPTI != 0
}

func replayPCJournalWithSummary(data []byte, maxRecords, maxBytes int64, id wire.Identity, kernel string, module uint32, digest string, cubinSize int, details *pcReplayDetails) ([]limiter.PCSample, uint64, error) {
	r, err := timeline.OpenJournal(data, maxBytes)
	if err != nil {
		return nil, 0, err
	}
	defer r.Close()
	d := wire.NewDecoder(r, wire.Limits{MaxRecords: uint32(min(maxRecords, math.MaxUint32))})
	d.ExpectSession(id.Session)
	var points []limiter.PCSample
	var rows, folded, total uint64
	var summary *capturePCSampling
	var bootstrap, capability, moduleSeen, finalized bool
	for {
		record, err := d.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, 0, err
		}
		if record.Identity != id || finalized {
			return nil, 0, errors.New("inconsistent process identity or records after finalization")
		}
		if !bootstrap && (record.Sequence != 1 || record.Kind != wire.KindBootstrap) ||
			bootstrap && !capability && (record.Sequence != 2 || record.Kind != wire.KindCapability) {
			return nil, 0, errors.New("PC journal lacks an ordered bootstrap and capability")
		}
		switch record.Kind {
		case wire.KindBootstrap, wire.KindCapability:
			var p struct {
				Kind string `json:"kind"`
			}
			if err := json.Unmarshal(record.Payload, &p); err != nil {
				return nil, 0, err
			}
			switch {
			case !bootstrap && record.Kind == wire.KindBootstrap && p.Kind == "bootstrap":
				bootstrap = true
			case !capability && record.Kind == wire.KindCapability && p.Kind == "capability":
				if details != nil {
					if err := json.Unmarshal(record.Payload, &details.capability); err != nil || !details.capability.valid() {
						return nil, 0, errors.New("PC journal lacks a valid runtime and sampling period")
					}
				}
				capability = true
			default:
				return nil, 0, errors.New("invalid or repeated PC journal bootstrap or capability")
			}
		case wire.KindFailure:
			return nil, 0, errors.New("PC journal contains producer failure")
		case wire.KindFinalized:
			var end struct {
				State   string  `json:"state"`
				Dropped *uint64 `json:"dropped"`
			}
			if err := json.Unmarshal(record.Payload, &end); err != nil {
				return nil, 0, err
			}
			if end.State != "collected" || end.Dropped == nil || *end.Dropped != 0 {
				return nil, 0, errors.New("PC journal did not finalize without loss")
			}
			finalized = true
		case wire.KindPMSample:
			if details != nil {
				return nil, 0, errors.New("raw PC capture also contains PM sampling")
			}
		case wire.KindModule, wire.KindPCSample:
			var p captureRecordPayload
			if err := json.Unmarshal(record.Payload, &p); err != nil {
				return nil, 0, err
			}
			if record.Kind == wire.KindModule {
				if p.ModuleID == module {
					if moduleSeen || p.Kind != "module" || !p.ModuleStored || p.ModuleUnchecked ||
						p.ModuleFile == "" || p.ModuleSHA256 != digest || p.ModuleSize != uint64(cubinSize) {
						return nil, 0, errors.New("PC journal module receipt disagrees with the exact CUBIN")
					}
					moduleSeen = true
				}
				continue
			}
			if summary != nil {
				return nil, 0, errors.New("PC journal has more sampling records after its summary")
			}
			if p.Kind == "pcsampling" {
				if err := pcReplaySummary(record.Payload); err != nil {
					return nil, 0, err
				}
				counts := p.pcSamplingSummary()
				summary = &counts
				continue
			}
			if p.Kind != "pcsample" {
				return nil, 0, errors.New("unknown PC sample record")
			}
			pc, err := p.pcSample()
			if err != nil {
				return nil, 0, err
			}
			if pc.ModuleID == 0 || strings.TrimSpace(pc.Function) == "" || pc.Samples > math.MaxUint64-folded {
				return nil, 0, errors.New("PC sample has no module or function, or its count overflows")
			}
			rows++
			folded += pc.Samples
			if pc.Function != kernel {
				continue
			}
			if pc.ModuleID != module || !moduleSeen {
				return nil, 0, errors.New("requested kernel's PC sample names another or unobserved module")
			}
			for name := range pc.Reasons {
				short, ok := limiter.ReasonName(name)
				if !ok || short == "" {
					return nil, 0, fmt.Errorf("PC sample has unsupported independent reason %q", name)
				}
			}
			total += pc.Samples
			points = append(points, limiter.PCSample{Function: kernel, Offset: pc.Offset, Stalls: pc.Reasons})
		}
	}
	stats := d.Stats()
	if !finalized || !moduleSeen || stats.Gaps != 0 || stats.Dropped != 0 || summary == nil ||
		summary.Total != folded || summary.Folded != folded || uint64(summary.Distinct) != rows ||
		uint64(summary.Written) != rows || total == 0 {
		return nil, 0, errors.New("PC journal lacks a complete loss-free sampling summary or requested samples")
	}
	if details != nil {
		details.counts = *summary
	}
	return points, total, nil
}
