package dieprobe

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

type receipt struct {
	DeviceUUID string `json:"device_uuid"`

	Version             int                    `json:"version"`
	Device              devicetable.Identity   `json:"device"`
	Conditions          devicetable.Conditions `json:"conditions"`
	DomainCountReported bool                   `json:"domain_count_reported"`
	SmokeSMCount        int                    `json:"smoke_sm_count,omitempty"`
	DomainCount         int                    `json:"domain_count"`
	SMs                 [][]uint32             `json:"sm_ids,omitempty"`
	GreenSMs            [][]uint32             `json:"green_sm_ids,omitempty"`
	Measurements        []measurement          `json:"measurements,omitempty"`
	FabricStatus        string                 `json:"fabric_status,omitempty"`
	Fabric              [][]fabricArm          `json:"fabric_by_process,omitempty"`
}

type measurement struct {
	Workload       string    `json:"workload"`
	Layout         string    `json:"layout"`
	Bytes          int       `json:"bytes"`
	Unit           string    `json:"unit"`
	Samples        []float64 `json:"samples"`
	Median         float64   `json:"median"`
	ProcessMedians []float64 `json:"process_medians,omitempty"`
}

func median(values []float64) float64 {
	a := slices.Clone(values)
	sort.Float64s(a)
	m := len(a) / 2
	return a[(len(a)-1)/2]/2 + a[m]/2
}

func addProcesses(runs []receipt) (receipt, error) {
	if len(runs) < 3 {
		return receipt{}, fmt.Errorf("need at least three fresh processes")
	}
	r := runs[0]
	for _, run := range runs[1:] {
		if r.Device != run.Device || r.DeviceUUID != run.DeviceUUID || r.Conditions.Commit != run.Conditions.Commit ||
			r.Conditions.CUDADriver != run.Conditions.CUDADriver || r.Conditions.Compiler != run.Conditions.Compiler ||
			r.DomainCountReported != run.DomainCountReported || r.DomainCount != run.DomainCount || r.SmokeSMCount != run.SmokeSMCount || len(r.Measurements) != len(run.Measurements) ||
			!slices.EqualFunc(r.SMs, run.SMs, slices.Equal[[]uint32]) ||
			!slices.EqualFunc(r.GreenSMs, run.GreenSMs, slices.Equal[[]uint32]) {
			return receipt{}, fmt.Errorf("processes reported different probe identities")
		}
	}
	r.Fabric = nil
	for _, run := range runs {
		r.Fabric = append(r.Fabric, run.Fabric...)
	}
	r.FabricStatus = fabricStatus(r)
	for _, run := range runs {
		if len(run.Fabric) == 0 && run.FabricStatus != "" {
			r.FabricStatus = run.FabricStatus
			break
		}
	}
	r.Measurements = slices.Clone(r.Measurements)
	for i := range r.Measurements {
		m := &r.Measurements[i]
		m.Samples = nil
		m.ProcessMedians = nil
		for _, run := range runs {
			s := run.Measurements[i]
			if s.Workload != m.Workload || s.Layout != m.Layout || s.Bytes != m.Bytes || s.Unit != m.Unit || len(s.Samples) < 2 {
				return receipt{}, fmt.Errorf("incompatible measurement at row %d", i)
			}
			for _, v := range s.Samples {
				if v <= 0 || math.IsNaN(v) || math.IsInf(v, 0) {
					return receipt{}, fmt.Errorf("invalid measurement at row %d", i)
				}
			}
			m.Samples = append(m.Samples, s.Samples...)
			m.ProcessMedians = append(m.ProcessMedians, median(s.Samples))
		}
		m.Median = median(m.ProcessMedians)
	}
	return r, nil
}

func armOrder(process int) []int {
	if process%2 == 0 {
		return []int{0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 0}
	}
	return []int{1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0, 3}
}

// smokeReceipt drops the internal topology grouping used to verify SM coverage.
func smokeReceipt(r receipt) (receipt, error) {
	if r.DomainCount >= 2 || len(r.SMs) != 1 || len(r.SMs[0]) == 0 ||
		len(r.GreenSMs) != 0 || len(r.Measurements) != 0 || len(r.Fabric) != 0 {
		return receipt{}, fmt.Errorf("invalid single-domain smoke result")
	}
	r.SmokeSMCount = len(r.SMs[0])
	r.SMs = nil
	return r, nil
}

func fabricStatus(r receipt) string {
	if !r.DomainCountReported {
		return "unavailable: locality domain count unreported"
	}
	if r.DomainCount < 2 {
		return "unavailable: single locality domain"
	}
	if len(r.Fabric) < 3 {
		return "unavailable: one or more processes did not collect all fabric arms"
	}
	for _, arms := range r.Fabric {
		if len(arms) != 8 {
			return "unavailable: incomplete fabric arm inventory"
		}
		for i := 0; i < len(arms); i += 4 {
			if arms[i+2].Reads <= arms[i].Reads || arms[i+3].Writes <= arms[i+1].Writes {
				return "control failed: remote fabric sectors did not exceed local sectors in every process and direction"
			}
		}
	}
	return "passed: remote read and write sectors exceeded matched same-die sectors in every process"
}

// nullDrift verifies the unchanged allocation control per process before a
// two-domain record can be written. The band is a trial acceptance setting.
func nullDrift(r receipt, band float64) error {
	if !r.DomainCountReported || r.DomainCount < 2 {
		return fmt.Errorf("need two reported locality domains")
	}
	if band <= 0 || band >= 1 || math.IsNaN(band) {
		return fmt.Errorf("invalid relative null drift band")
	}
	found := 0
	for i, m := range r.Measurements {
		if !strings.HasSuffix(m.Layout, "/same-die") {
			continue
		}
		if i+1 >= len(r.Measurements) {
			return fmt.Errorf("no null arm for %s %s %d bytes", m.Workload, m.Layout, m.Bytes)
		}
		n := r.Measurements[i+1]
		if n.Layout != m.Layout+"-null" || n.Workload != m.Workload || n.Bytes != m.Bytes || len(m.ProcessMedians) < 3 || len(m.ProcessMedians) != len(n.ProcessMedians) {
			return fmt.Errorf("incomplete null control for %s %s %d bytes", m.Workload, m.Layout, m.Bytes)
		}
		found++
		for j, a := range m.ProcessMedians {
			b := n.ProcessMedians[j]
			if d := math.Abs(a-b) / ((a + b) / 2); d > band {
				return fmt.Errorf("%s %s %d bytes, process %d: null drift %.2f%% exceeds %.2f%%", m.Workload, m.Layout, m.Bytes, j, 100*d, 100*band)
			}
		}
	}
	if found == 0 {
		return fmt.Errorf("no same-die controls")
	}
	return nil
}
