package nvtelemetry

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaworkload"
)

// EntityProcess extends the existing workload process generation with its
// host namespace and an independently observed execution generation. A proc
// start time establishes process birth, not an exec generation.
type EntityProcess struct {
	Process           cudaworkload.ProcessGenID `json:"process"`
	BootID            string                    `json:"boot_id"`
	NodeID            string                    `json:"node_id"`
	PIDNamespace      string                    `json:"pid_namespace,omitempty"`
	NamespacePIDs     []uint32                  `json:"namespace_pids,omitempty"`
	ExecGeneration    uint64                    `json:"exec_generation,omitempty"`
	HasExecGeneration bool                      `json:"has_exec_generation"`
}

// EntityOwner identifies an allocation recipient by stable identifiers rather
// than display names. Empty identifiers remain unknown.
type EntityOwner struct {
	PodUID       string `json:"pod_uid,omitempty"`
	ContainerID  string `json:"container_id,omitempty"`
	JobID        string `json:"job_id,omitempty"`
	AllocationID string `json:"allocation_id,omitempty"`
	Attempt      string `json:"attempt,omitempty"`
}

// EntityProvenance identifies a supplying assignment observation and its original
// validity interval in the containing assignment's clock domain and epoch.
type EntityProvenance struct {
	Source     string `json:"source"`
	Revision   string `json:"revision"`
	StartNanos int64  `json:"start_nanos"`
	EndNanos   int64  `json:"end_nanos"`
}

// EntityAssignment records a relationship valid in [StartNanos, EndNanos).
// It does not assign device consumption, power, or a kernel to its owner.
// Authoritative means the supplying metadata authority asserted the relationship;
// reading JSON does not authenticate that authority.
type EntityAssignment struct {
	Process               EntityProcess      `json:"process"`
	Device                DeviceMetadata     `json:"device"`
	Owner                 EntityOwner        `json:"owner"`
	Source                string             `json:"source"`
	SourceRevision        string             `json:"source_revision"`
	Provenance            []EntityProvenance `json:"provenance,omitempty"`
	Authoritative         bool               `json:"authoritative"`
	State                 string             `json:"state"` // assigned, unknown, or contradictory
	ClockDomain           string             `json:"clock_domain"`
	ClockEpoch            string             `json:"clock_epoch"`
	StartNanos            int64              `json:"start_nanos"`
	EndNanos              int64              `json:"end_nanos"`
	Sharing               string             `json:"sharing"` // unknown, exclusive, time_slice, mig, or mps
	MIGConfigurationEpoch string             `json:"mig_configuration_epoch,omitempty"`
	MPSRole               string             `json:"mps_role,omitempty"` // unknown, server, or client
	MPSServer             *EntityProcess     `json:"mps_server,omitempty"`
}

// Validate checks structural consistency, without upgrading metadata trust.
func (a EntityAssignment) Validate() error {
	if a.Source == "" || a.SourceRevision == "" || a.ClockDomain == "" || a.ClockEpoch == "" || a.EndNanos <= a.StartNanos {
		return fmt.Errorf("entity assignment: missing provenance or invalid interval")
	}
	if a.State != "assigned" && a.State != "unknown" && a.State != "contradictory" {
		return fmt.Errorf("entity assignment: invalid state %q", a.State)
	}
	if len(a.Provenance) > 8 {
		return fmt.Errorf("entity assignment: too many provenance observations")
	}
	for _, p := range a.Provenance {
		if p.Source == "" || p.Revision == "" || p.StartNanos > a.StartNanos || p.EndNanos < a.EndNanos || p.EndNanos <= p.StartNanos {
			return fmt.Errorf("entity assignment: invalid provenance interval")
		}
	}
	if a.State == "assigned" && (a.Device.UUID == "" || a.Owner == (EntityOwner{})) {
		return fmt.Errorf("entity assignment: missing device or owner")
	}
	switch a.Sharing {
	case "unknown", "exclusive", "time_slice", "mig", "mps":
	default:
		return fmt.Errorf("entity assignment: invalid sharing %q", a.Sharing)
	}
	if a.Sharing == "mig" && (a.Device.MIGScope != MIGScopeMIGInstance || a.Device.MIGParentUUID == "" || a.MIGConfigurationEpoch == "") {
		return fmt.Errorf("entity assignment: missing mig scope or configuration epoch")
	}
	if a.MPSRole != "" && a.MPSRole != "unknown" && a.MPSRole != "server" && a.MPSRole != "client" {
		return fmt.Errorf("entity assignment: invalid mps role")
	}
	if a.Sharing != "mps" && (a.MPSRole == "server" || a.MPSRole == "client" || a.MPSServer != nil) {
		return fmt.Errorf("entity assignment: mps metadata without mps sharing")
	}
	if !a.Process.HasExecGeneration && a.Process.ExecGeneration != 0 {
		return fmt.Errorf("entity assignment: unknown exec generation has value")
	}
	return nil
}

// EntityRelationships returns all asserted, authoritative relationships at a
// timestamp in the supplied clock epoch. Multiple results mean shared or
// ambiguous allocation, never multiple copies of whole-device consumption.
func EntityRelationships(assignments []EntityAssignment, deviceUUID, clockDomain, clockEpoch string, at int64) ([]EntityAssignment, error) {
	var result []EntityAssignment
	for _, a := range assignments {
		if err := a.Validate(); err != nil {
			return nil, err
		}
		if a.Device.UUID == deviceUUID && a.ClockDomain == clockDomain && a.ClockEpoch == clockEpoch && a.StartNanos <= at && at < a.EndNanos && a.State == "assigned" && a.Authoritative {
			result = append(result, cloneAssignment(a))
		}
	}
	return result, nil
}

func cloneAssignment(a EntityAssignment) EntityAssignment {
	a.Provenance = append([]EntityProvenance(nil), a.Provenance...)
	a.Process.NamespacePIDs = append([]uint32(nil), a.Process.NamespacePIDs...)
	if a.MPSServer != nil {
		p := *a.MPSServer
		p.NamespacePIDs = append([]uint32(nil), p.NamespacePIDs...)
		a.MPSServer = &p
	}
	a.Device.FieldCapabilities = append([]string(nil), a.Device.FieldCapabilities...)
	a.Device.Warnings = append([]string(nil), a.Device.Warnings...)
	a.Device.MetadataFailures = append([]MetadataFailure(nil), a.Device.MetadataFailures...)
	if a.Device.FieldStatuses != nil {
		m := make(map[string]string, len(a.Device.FieldStatuses))
		for k, v := range a.Device.FieldStatuses {
			m[k] = v
		}
		a.Device.FieldStatuses = m
	}
	return a
}

// ComposeEntityAssignment intersects independently supplied allocation and
// execution proofs. Both proofs must assert an authoritative assigned relation
// with the same device and an explicit stable owner ID in common. Display names,
// bare scheduler job IDs and raw opaque plugin IDs cannot establish that bridge.
// Execution identity must include independently known birth, namespace and exec
// generation. The caller, not this function, authenticates supplying authorities.
// Neither allocation nor process presence assigns device consumption or kernels.
func ComposeEntityAssignment(allocation, execution EntityAssignment) (EntityAssignment, error) {
	for _, a := range []EntityAssignment{allocation, execution} {
		if err := a.Validate(); err != nil {
			return EntityAssignment{}, err
		}
		if !a.Authoritative || a.State != "assigned" {
			return EntityAssignment{}, fmt.Errorf("entity composition: unverified relationship")
		}
	}
	if allocation.Device.UUID != execution.Device.UUID || allocation.ClockDomain != execution.ClockDomain || allocation.ClockEpoch != execution.ClockEpoch {
		return EntityAssignment{}, fmt.Errorf("entity composition: device or clock mismatch")
	}
	left, right := allocation.Owner, execution.Owner
	bridge := left.PodUID != "" && left.PodUID == right.PodUID || left.ContainerID != "" && left.ContainerID == right.ContainerID || left.AllocationID != "" && left.AllocationID == right.AllocationID && left.Attempt != "" && left.Attempt == right.Attempt
	if !bridge {
		return EntityAssignment{}, fmt.Errorf("entity composition: missing stable owner bridge")
	}
	if !completeEntityProcess(execution.Process) {
		return EntityAssignment{}, fmt.Errorf("entity composition: incomplete execution identity")
	}
	if allocation.Process.NodeID != "" && allocation.Process.NodeID != execution.Process.NodeID || allocation.Process.BootID != "" && allocation.Process.BootID != execution.Process.BootID {
		return EntityAssignment{}, fmt.Errorf("entity composition: node or boot mismatch")
	}
	if allocation.Process.Process.PID != 0 && !sameEntityProcess(allocation.Process, execution.Process) {
		return EntityAssignment{}, fmt.Errorf("entity composition: process generation mismatch")
	}
	out := cloneAssignment(execution)
	for _, pair := range [][2]*string{{&out.Owner.PodUID, &left.PodUID}, {&out.Owner.ContainerID, &left.ContainerID}, {&out.Owner.JobID, &left.JobID}, {&out.Owner.AllocationID, &left.AllocationID}, {&out.Owner.Attempt, &left.Attempt}, {&out.Device.MIGParentUUID, &allocation.Device.MIGParentUUID}, {&out.MIGConfigurationEpoch, &allocation.MIGConfigurationEpoch}} {
		if *pair[0] != "" && *pair[1] != "" && *pair[0] != *pair[1] {
			return EntityAssignment{}, fmt.Errorf("entity composition: conflicting identity")
		}
		if *pair[0] == "" {
			*pair[0] = *pair[1]
		}
	}
	if allocation.Device.HasMIGInstanceID {
		if out.Device.HasMIGInstanceID && out.Device.MIGInstanceID != allocation.Device.MIGInstanceID {
			return EntityAssignment{}, fmt.Errorf("entity composition: conflicting mig instance")
		}
		out.Device.HasMIGInstanceID = true
		out.Device.MIGInstanceID = allocation.Device.MIGInstanceID
	}
	if allocation.Device.HasMIGComputeInstanceID {
		if out.Device.HasMIGComputeInstanceID && out.Device.MIGComputeInstanceID != allocation.Device.MIGComputeInstanceID {
			return EntityAssignment{}, fmt.Errorf("entity composition: conflicting mig compute instance")
		}
		out.Device.HasMIGComputeInstanceID = true
		out.Device.MIGComputeInstanceID = allocation.Device.MIGComputeInstanceID
	}
	for _, pair := range [][2]*string{{&out.Sharing, &allocation.Sharing}, {&out.MPSRole, &allocation.MPSRole}, {&out.Device.MIGScope, &allocation.Device.MIGScope}} {
		if *pair[0] != "" && *pair[0] != "unknown" && *pair[1] != "" && *pair[1] != "unknown" && *pair[0] != *pair[1] {
			return EntityAssignment{}, fmt.Errorf("entity composition: conflicting sharing scope")
		}
		if (*pair[0] == "" || *pair[0] == "unknown") && *pair[1] != "" {
			*pair[0] = *pair[1]
		}
	}
	if allocation.MPSServer != nil {
		if out.MPSServer != nil && !sameEntityProcess(*out.MPSServer, *allocation.MPSServer) {
			return EntityAssignment{}, fmt.Errorf("entity composition: conflicting mps server")
		}
		p := *allocation.MPSServer
		p.NamespacePIDs = append([]uint32(nil), p.NamespacePIDs...)
		out.MPSServer = &p
	}
	if out.MPSServer != nil && (!completeEntityProcess(*out.MPSServer) || out.MPSServer.BootID != out.Process.BootID || out.MPSServer.NodeID != out.Process.NodeID) {
		return EntityAssignment{}, fmt.Errorf("entity composition: incomplete or mismatched mps server identity")
	}
	out.StartNanos = max(allocation.StartNanos, execution.StartNanos)
	out.EndNanos = min(allocation.EndNanos, execution.EndNanos)
	out.Source = "nvtelemetry_entity_composition"
	out.SourceRevision = "1"
	out.Provenance = nil
	for _, a := range []EntityAssignment{allocation, execution} {
		if len(a.Provenance) == 0 {
			out.Provenance = append(out.Provenance, EntityProvenance{a.Source, a.SourceRevision, a.StartNanos, a.EndNanos})
		} else {
			out.Provenance = append(out.Provenance, a.Provenance...)
		}
	}
	if err := out.Validate(); err != nil {
		return EntityAssignment{}, err
	}
	return out, nil
}

func completeEntityProcess(p EntityProcess) bool {
	return p.Process.PID != 0 && p.Process.Generation != 0 && p.BootID != "" && p.NodeID != "" && p.PIDNamespace != "" && p.HasExecGeneration
}
func sameEntityProcess(a, b EntityProcess) bool {
	return a.Process == b.Process && a.BootID == b.BootID && a.NodeID == b.NodeID && a.PIDNamespace == b.PIDNamespace && a.HasExecGeneration == b.HasExecGeneration && a.ExecGeneration == b.ExecGeneration && slices.Equal(a.NamespacePIDs, b.NamespacePIDs)
}

// TransitionEntityAssignment splits a relationship at an explicitly observed
// reassignment, process restart/exec or sharing-configuration change. The caller
// supplies the observation; a new owner or PID alone does not invent its time.
// The device and clock must be unchanged. Observations at the prior start cannot
// produce a nonempty historical interval and are refused.
func TransitionEntityAssignment(previous, next EntityAssignment, at int64) (EntityAssignment, EntityAssignment, error) {
	for _, a := range []EntityAssignment{previous, next} {
		if err := a.Validate(); err != nil {
			return EntityAssignment{}, EntityAssignment{}, err
		}
		if !a.Authoritative {
			return EntityAssignment{}, EntityAssignment{}, fmt.Errorf("entity transition: unverified observation")
		}
	}
	if previous.Device.UUID != next.Device.UUID || previous.ClockDomain != next.ClockDomain || previous.ClockEpoch != next.ClockEpoch || at <= previous.StartNanos || at > previous.EndNanos || at < next.StartNanos || at >= next.EndNanos {
		return EntityAssignment{}, EntityAssignment{}, fmt.Errorf("entity transition: incompatible observation interval")
	}
	previous = cloneAssignment(previous)
	next = cloneAssignment(next)
	previous.EndNanos = at
	next.StartNanos = at
	return previous, next, nil
}
