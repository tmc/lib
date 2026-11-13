package nvtelemetry

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/nvml"
)

// FitnessWant is what [CheckFitness] requires of each GPU beyond health.
type FitnessWant struct {
	Free          bool   // the GPU has no process
	MaxMemoryUsed uint64 // if not zero, the GPU uses at most this many bytes
}

// Fitness is the verdict of [CheckFitness]. Unfit holds why a GPU is not
// fit to run work. Unknown holds what could not be judged because a GPU
// does not support the query or no snapshot observed it.
type Fitness struct {
	Unfit   []string `json:"unfit"`
	Unknown []string `json:"unknown"`
}

// Fit reports whether no GPU is unfit. It ignores f.Unknown; a caller that
// requires every reading treats a nonempty f.Unknown as unfit.
func (f Fitness) Fit() bool { return len(f.Unfit) == 0 }

// fitnessFields are the raw health readings CheckFitness judges, in order.
// A nil bad accepts every measured value.
var fitnessFields = []struct {
	name string
	bad  func(v uint64) string
}{
	{"ecc_uncorrected_errors", func(v uint64) string {
		return fmt.Sprintf("%d uncorrected ECC errors since the driver loaded", v)
	}},
	{"retired_pages_multiple_single_bit_ecc", nil},
	{"retired_pages_double_bit_ecc", nil},
	{"retired_pages_pending", func(v uint64) string {
		return "page retirement pending; reset the GPU"
	}},
	{"repair_pending", func(v uint64) string {
		return "row remap pending; reset the GPU"
	}},
	{"remap_failure", func(v uint64) string {
		return "row remap failed"
	}},
	{"fabric_state", nil}, // judged with fabric_status below
}

// CheckFitness reports whether each GPU in health is fit to run work.
// A GPU is every device in a snapshot's DeviceStates; a GPU may appear in
// several snapshots, such as those of [NVMLHealthReader] and
// [NVMLFabricReader].
//
// A GPU is unfit if it is lost or its state is unknown, if it has
// uncorrected volatile ECC errors, a pending page retirement or row remap,
// or a failed row remap, if its fabric probe has not completed or completed
// with an error, or if a health query failed. Retired pages are judged only
// for a failed query: retirement is the remedy, a pending one the fault.
// A health reading the GPU does not support, or that no snapshot holds, is
// unknown, not unfit; a GPU reporting no fabric is neither.
//
// If want.Free is set, procs must hold the process facts of each GPU by
// UUID, as [QueryNVMLProcesses] returns them, and a GPU with a fact or
// without an entry is unfit. If want.MaxMemoryUsed is set, a GPU whose
// memory_used_bytes observation is above it, or missing, is unfit. Neither
// [NVMLHealthReader] nor [NVMLFabricReader] reads memory: the caller must
// add a raw memory_used_bytes observation to a snapshot, for example from
// nvml.Device.MemoryInfo. An asked-for
// requirement that cannot be judged is unfit, so a busy GPU never reads as
// free. No GPUs is unfit.
func CheckFitness(health []HealthSnapshot, procs map[string][]NVMLProcessFact, want FitnessWant) Fitness {
	states := make(map[string]string)
	obs := make(map[string]map[string][]Reading)
	for _, s := range health {
		for uuid, state := range s.DeviceStates {
			if states[uuid] == "" || state == "lost" || (state == "unknown" && states[uuid] != "lost") {
				states[uuid] = state
			}
		}
		for _, o := range s.Observations {
			if o.Class != "raw" {
				continue
			}
			r := o.Reading
			if obs[r.DeviceUUID] == nil {
				obs[r.DeviceUUID] = make(map[string][]Reading)
			}
			obs[r.DeviceUUID][r.Name] = append(obs[r.DeviceUUID][r.Name], r)
		}
	}
	var f Fitness
	if len(states) == 0 {
		f.Unfit = append(f.Unfit, "no GPUs")
		return f
	}
	uuids := make([]string, 0, len(states))
	for uuid := range states {
		uuids = append(uuids, uuid)
	}
	slices.Sort(uuids)
	for _, uuid := range uuids {
		unfit := func(format string, args ...any) {
			f.Unfit = append(f.Unfit, "gpu "+uuid+": "+fmt.Sprintf(format, args...))
		}
		unknown := func(format string, args ...any) {
			f.Unknown = append(f.Unknown, "gpu "+uuid+": "+fmt.Sprintf(format, args...))
		}
		if state := states[uuid]; state != "present" {
			unfit("device %s", state)
			continue
		}
		// read returns the measured values of name, recording a failed
		// query as unfit and an unsupported or missing one as unknown.
		read := func(name string) []uint64 {
			vals := valuesOf(obs[uuid][name])
			unsupported := false
			for _, r := range obs[uuid][name] {
				switch {
				case r.Evidence == EvidenceMeasured:
				case r.UnavailableReason == ReasonUnsupported:
					unsupported = true
				default:
					unfit("%s query failed: %s", name, r.UnavailableReason)
				}
			}
			if len(vals) == 0 && unsupported {
				unknown("%s not supported", name)
			} else if len(obs[uuid][name]) == 0 {
				unknown("%s not observed", name)
			}
			return vals
		}
		for _, field := range fitnessFields {
			for _, v := range read(field.name) {
				if field.bad != nil && v != 0 {
					unfit("%s", field.bad(v))
				}
			}
		}
		for _, state := range valuesOf(obs[uuid]["fabric_state"]) {
			switch nvml.GpuFabricState(state) {
			case nvml.GpuFabricStateNotSupported:
			case nvml.GpuFabricStateCompleted:
				for _, status := range valuesOf(obs[uuid]["fabric_status"]) {
					if nvml.Result(status) != nvml.Success {
						unfit("fabric status %d", status)
					}
				}
			case nvml.GpuFabricStateNotStarted:
				unfit("fabric probe not started")
			case nvml.GpuFabricStateInProgress:
				unfit("fabric probe in progress")
			default:
				unfit("fabric state %d", state)
			}
		}
		if want.Free {
			facts, ok := procs[uuid]
			pids := make(map[uint32]bool)
			for _, p := range facts {
				pids[p.PID] = true
			}
			if !ok {
				unfit("processes not observed")
			} else if len(pids) > 0 {
				unfit("process count %d", len(pids))
			}
		}
		if want.MaxMemoryUsed > 0 {
			used := valuesOf(obs[uuid][MetricMemoryUsedBytes])
			if len(used) == 0 {
				unfit("memory used unknown")
			}
			for _, v := range used {
				if v > want.MaxMemoryUsed {
					unfit("%d bytes of memory used, more than %d", v, want.MaxMemoryUsed)
				}
			}
		}
	}
	return f
}

// valuesOf returns the measured values of rs.
func valuesOf(rs []Reading) []uint64 {
	var vals []uint64
	for _, r := range rs {
		switch {
		case r.Evidence != EvidenceMeasured:
		case r.IsInt:
			vals = append(vals, r.IntValue)
		default:
			vals = append(vals, uint64(r.Value))
		}
	}
	return vals
}
