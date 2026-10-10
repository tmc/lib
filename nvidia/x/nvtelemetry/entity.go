package nvtelemetry

import (
	"fmt"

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

// EntityAssignment records a relationship valid in [StartNanos, EndNanos).
// It does not assign device consumption, power, or a kernel to its owner.
// Authoritative means the supplying metadata authority asserted the relationship;
// reading JSON does not authenticate that authority.
type EntityAssignment struct {
	Process               EntityProcess  `json:"process"`
	Device                DeviceMetadata `json:"device"`
	Owner                 EntityOwner    `json:"owner"`
	Source                string         `json:"source"`
	SourceRevision        string         `json:"source_revision"`
	Authoritative         bool           `json:"authoritative"`
	State                 string         `json:"state"` // assigned, unknown, or contradictory
	ClockDomain           string         `json:"clock_domain"`
	ClockEpoch            string         `json:"clock_epoch"`
	StartNanos            int64          `json:"start_nanos"`
	EndNanos              int64          `json:"end_nanos"`
	Sharing               string         `json:"sharing"` // unknown, exclusive, time_slice, mig, or mps
	MIGConfigurationEpoch string         `json:"mig_configuration_epoch,omitempty"`
	MPSRole               string         `json:"mps_role,omitempty"` // unknown, server, or client
	MPSServer             *EntityProcess `json:"mps_server,omitempty"`
}

// Validate checks structural consistency, without upgrading metadata trust.
func (a EntityAssignment) Validate() error {
	if a.Source == "" || a.SourceRevision == "" || a.ClockDomain == "" || a.ClockEpoch == "" || a.EndNanos <= a.StartNanos {
		return fmt.Errorf("entity assignment: missing provenance or invalid interval")
	}
	if a.State != "assigned" && a.State != "unknown" && a.State != "contradictory" {
		return fmt.Errorf("entity assignment: invalid state %q", a.State)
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
