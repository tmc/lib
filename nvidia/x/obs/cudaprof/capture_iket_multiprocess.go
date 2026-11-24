package cudaprof

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"path"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

// IKETAttribution identifies the worker process, generation, and device that
// produced an IKET sidecar in a multi-process capture. DeviceID is -1 when no
// device index was recorded in the archive member name or trace metadata.
type IKETAttribution struct {
	PID        uint64 `json:"pid"`
	Generation uint64 `json:"generation"`
	DeviceID   int    `json:"device_id"`
}

// IKETWorkerTrace holds one ingested IKET stream from a [Capture], attributed
// to its producing (PID, Generation, DeviceID) so multi-process TP workers do
// not collide on one ring or trace file.
type IKETWorkerTrace struct {
	Name        string
	Attribution IKETAttribution
	Trace       *iket.Trace
	RingTrace   *ring.Trace // non-nil when decoded from a raw binary ring buffer
	Dropped     uint64      // events dropped by a full device ring buffer
}

// IKETWorkerSummary summarizes the IKET regions recorded by one worker stream.
type IKETWorkerSummary struct {
	Name        string
	Attribution IKETAttribution
	KernelName  string
	Regions     []iket.RegionSummary
	Dropped     uint64
}

func isIKETDAGMember(name string) bool {
	lower := strings.ToLower(path.Base(name))
	return lower == "iket.dag.json" ||
		lower == "iket_dag.json" ||
		strings.HasSuffix(lower, ".iket_dag.json") ||
		strings.HasSuffix(lower, ".iket.dag.json")
}

func isIKETJSONMember(name string) bool {
	if isIKETDAGMember(name) {
		return false
	}
	lower := strings.ToLower(path.Base(name))
	return lower == "iket.trace.json" ||
		lower == "iket_trace.json" ||
		strings.HasSuffix(lower, ".iket.json") ||
		strings.HasSuffix(lower, ".trace.json")
}

func isIKETRingMember(name string) bool {
	lower := strings.ToLower(path.Base(name))
	return lower == "iket.ring" ||
		lower == "iket.bin" ||
		strings.HasSuffix(lower, ".iket.ring") ||
		strings.HasSuffix(lower, ".iket.bin")
}

// ParseIKETAttribution extracts (pid, generation, device_id) attribution from
// a capture member name or path such as:
//   - "iket-pid-101-gen-1-dev-0-all_reduce.iket.json"
//   - "process-101-1/dev0.iket.ring"
//   - "iket_pid_101_gen_2_device_3.trace.json"
//
// DeviceID is -1 when no device token is present.
func ParseIKETAttribution(name string) IKETAttribution {
	attr := IKETAttribution{DeviceID: -1}
	cleaned := strings.ReplaceAll(name, "\\", "/")
	for _, seg := range strings.Split(cleaned, "/") {
		if rest, ok := strings.CutPrefix(seg, "process-"); ok {
			pidStr, genStr, ok := strings.Cut(rest, "-")
			if ok {
				if pid, err := strconv.ParseUint(pidStr, 10, 64); err == nil && pid > 0 {
					attr.PID = pid
				}
				if gen, err := strconv.ParseUint(genStr, 10, 64); err == nil && gen > 0 {
					attr.Generation = gen
				}
			}
		}
	}

	base := strings.ToLower(path.Base(cleaned))
	for _, suffix := range []string{".iket.json", ".trace.json", ".iket.ring", ".iket.bin", ".json", ".ring", ".bin"} {
		if strings.HasSuffix(base, suffix) {
			base = strings.TrimSuffix(base, suffix)
			break
		}
	}
	tokens := strings.FieldsFunc(base, func(r rune) bool {
		return r == '-' || r == '_' || r == '.'
	})
	for i := 0; i < len(tokens); i++ {
		tok := tokens[i]
		switch {
		case tok == "pid" && i+1 < len(tokens):
			if v, err := strconv.ParseUint(tokens[i+1], 10, 64); err == nil && v > 0 && attr.PID == 0 {
				attr.PID = v
				i++
			}
		case strings.HasPrefix(tok, "pid") && len(tok) > 3 && attr.PID == 0:
			if v, err := strconv.ParseUint(tok[3:], 10, 64); err == nil && v > 0 {
				attr.PID = v
			}
		case (tok == "gen" || tok == "generation") && i+1 < len(tokens):
			if v, err := strconv.ParseUint(tokens[i+1], 10, 64); err == nil && v > 0 && attr.Generation == 0 {
				attr.Generation = v
				i++
			}
		case strings.HasPrefix(tok, "gen") && len(tok) > 3 && attr.Generation == 0:
			if v, err := strconv.ParseUint(tok[3:], 10, 64); err == nil && v > 0 {
				attr.Generation = v
			}
		case (tok == "dev" || tok == "device" || tok == "gpu") && i+1 < len(tokens):
			if v, err := strconv.Atoi(tokens[i+1]); err == nil && v >= 0 && attr.DeviceID < 0 {
				attr.DeviceID = v
				i++
			}
		case strings.HasPrefix(tok, "dev") && len(tok) > 3 && attr.DeviceID < 0:
			if v, err := strconv.Atoi(tok[3:]); err == nil && v >= 0 {
				attr.DeviceID = v
			}
		case strings.HasPrefix(tok, "device") && len(tok) > 6 && attr.DeviceID < 0:
			if v, err := strconv.Atoi(tok[6:]); err == nil && v >= 0 {
				attr.DeviceID = v
			}
		case strings.HasPrefix(tok, "gpu") && len(tok) > 3 && attr.DeviceID < 0:
			if v, err := strconv.Atoi(tok[3:]); err == nil && v >= 0 {
				attr.DeviceID = v
			}
		}
	}
	return attr
}

// ReadCaptureIKETTraces reads every IKET trace sidecar (JSON traces and raw
// binary "CPRF" ring buffers) from cap.Files and attributes each stream with
// its (PID, Generation, DeviceID). Results are ordered deterministically by
// (PID, Generation, DeviceID, Name).
//
// When cap is nil or holds no IKET sidecars, ReadCaptureIKETTraces returns
// (nil, nil). A malformed IKET sidecar fails closed with an error naming the
// offending capture member.
func ReadCaptureIKETTraces(cap *Capture) ([]IKETWorkerTrace, error) {
	if cap == nil || len(cap.Files) == 0 {
		return nil, nil
	}
	var names []string
	for name := range cap.Files {
		if isIKETJSONMember(name) || isIKETRingMember(name) {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return nil, nil
	}
	slices.Sort(names)

	out := make([]IKETWorkerTrace, 0, len(names))
	for _, name := range names {
		raw := cap.Files[name]
		attr := ParseIKETAttribution(name)
		if isIKETRingMember(name) {
			rt, err := ring.Decode(raw)
			var dropped uint64
			if err != nil {
				var dropErr *ring.DropError
				if errors.As(err, &dropErr) {
					dropped = dropErr.Dropped
				} else {
					return nil, fmt.Errorf("cudaprof: decode IKET ring %s: %w", name, err)
				}
			}
			kernelName := ringMemberKernelName(name)
			it, err := iket.FromSpanTrace(rt, kernelName, [3]int{1, 1, 1}, [3]int{32, 1, 1}, nil)
			if err != nil {
				return nil, fmt.Errorf("cudaprof: convert IKET ring %s: %w", name, err)
			}
			applyAttributionToTrace(it, attr)
			out = append(out, IKETWorkerTrace{
				Name:        name,
				Attribution: attr,
				Trace:       it,
				RingTrace:   rt,
				Dropped:     dropped,
			})
			continue
		}

		tr, err := iket.ParseTrace(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("cudaprof: parse IKET trace %s: %w", name, err)
		}
		if tr.XLib != nil {
			if attr.PID == 0 && tr.XLib.PID != 0 {
				attr.PID = tr.XLib.PID
			}
			if attr.Generation == 0 && tr.XLib.Generation != 0 {
				attr.Generation = tr.XLib.Generation
			}
			if attr.DeviceID < 0 && tr.XLib.DeviceID != nil && *tr.XLib.DeviceID >= 0 {
				attr.DeviceID = *tr.XLib.DeviceID
			}
		}
		out = append(out, IKETWorkerTrace{
			Name:        name,
			Attribution: attr,
			Trace:       tr,
		})
	}

	slices.SortFunc(out, func(a, b IKETWorkerTrace) int {
		if c := cmp.Compare(a.Attribution.PID, b.Attribution.PID); c != 0 {
			return c
		}
		if c := cmp.Compare(a.Attribution.Generation, b.Attribution.Generation); c != 0 {
			return c
		}
		if c := cmp.Compare(a.Attribution.DeviceID, b.Attribution.DeviceID); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	return out, nil
}

// SummarizeMultiProcessIKET reads and summarizes all per-worker IKET streams in
// cap, preserving separate (PID, Generation, DeviceID) attribution for each
// worker's regions (for example, spin vs copy markers in custom all_reduce
// kernels across TP worker processes).
func SummarizeMultiProcessIKET(cap *Capture) ([]IKETWorkerSummary, error) {
	workers, err := ReadCaptureIKETTraces(cap)
	if err != nil {
		return nil, err
	}
	if len(workers) == 0 {
		return nil, nil
	}
	out := make([]IKETWorkerSummary, 0, len(workers))
	for _, w := range workers {
		regions, err := w.Trace.SummarizeRegions()
		if err != nil {
			return nil, fmt.Errorf("cudaprof: summarize IKET worker %s (pid=%d gen=%d dev=%d): %w",
				w.Name, w.Attribution.PID, w.Attribution.Generation, w.Attribution.DeviceID, err)
		}
		out = append(out, IKETWorkerSummary{
			Name:        w.Name,
			Attribution: w.Attribution,
			KernelName:  firstKernelName(w.Trace),
			Regions:     regions,
			Dropped:     w.Dropped,
		})
	}
	return out, nil
}

func firstKernelName(trace *iket.Trace) string {
	if trace == nil {
		return ""
	}
	if len(trace.Launches) > 0 {
		return trace.Launches[0].KernelName
	}
	for _, gls := range trace.GraphLaunches {
		if len(gls) > 0 {
			return gls[0].KernelName
		}
	}
	return ""
}

func ringMemberKernelName(name string) string {
	base := path.Base(strings.ReplaceAll(name, "\\", "/"))
	for _, suffix := range []string{".iket.ring", ".iket.bin", ".ring", ".bin"} {
		if strings.HasSuffix(strings.ToLower(base), suffix) {
			base = base[:len(base)-len(suffix)]
			break
		}
	}
	if base == "" {
		return "iket_ring"
	}
	return base
}

func applyAttributionToTrace(tr *iket.Trace, attr IKETAttribution) {
	if tr == nil || (attr.PID == 0 && attr.Generation == 0 && attr.DeviceID < 0) {
		return
	}
	if tr.XLib == nil {
		tr.XLib = &iket.LibExt{}
	}
	if attr.PID != 0 && tr.XLib.PID == 0 {
		tr.XLib.PID = attr.PID
	}
	if attr.Generation != 0 && tr.XLib.Generation == 0 {
		tr.XLib.Generation = attr.Generation
	}
	if attr.DeviceID >= 0 && tr.XLib.DeviceID == nil {
		dev := attr.DeviceID
		tr.XLib.DeviceID = &dev
	}
}
