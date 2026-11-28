package advise

import (
	"encoding/json"
	"fmt"
	"math"
)

// L2 sector counters used to calculate the locality fabric traffic share.
const (
	L2FabricRead   = "lts__t_sectors_srcunit_ltcfabric_op_read.sum"
	L2FabricWrite  = "lts__t_sectors_srcunit_ltcfabric_op_write.sum"
	L2TotalSectors = "lts__t_sectors.sum"
)

// L2FabricRatio returns the share of all L2 sectors that traversed the
// locality fabric, if the sample contains all three compatible counters.
func L2FabricRatio(names []string, values []float64) (float64, bool) {
	if len(names) != len(values) {
		return 0, false
	}
	var read, write, total float64
	var seen uint8
	for i, name := range names {
		v := values[i]
		switch name {
		case L2FabricRead:
			if seen&1 != 0 {
				return 0, false
			}
			seen |= 1
			read = v
		case L2FabricWrite:
			if seen&2 != 0 {
				return 0, false
			}
			seen |= 2
			write = v
		case L2TotalSectors:
			if seen&4 != 0 {
				return 0, false
			}
			seen |= 4
			total = v
		default:
			continue
		}
		if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, false
		}
	}
	if seen != 7 || total <= 0 || read+write > total {
		return 0, false
	}
	return (read + write) / total, true
}

// minFabricShare is an uncalibrated initial screening threshold pending GB300 dieprobe calibration.
const minFabricShare = 0.20

func auditFabric(status []byte, report *Report) {
	var capture struct {
		Status struct {
			Metrics struct {
				Names   []string
				Kernels []struct {
					Name string
					Sets []struct {
						Values []*float64
						Error  string
					}
				}
			}
		}
	}
	if json.Unmarshal(status, &capture) != nil {
		return
	}
	m := capture.Status.Metrics
	for _, kernel := range m.Kernels {
		var sum float64
		var count int
	samples:
		for _, set := range kernel.Sets {
			if set.Error != "" {
				continue
			}
			values := make([]float64, len(set.Values))
			for i, v := range set.Values {
				if v == nil {
					continue samples
				}
				values[i] = *v
			}
			if ratio, ok := L2FabricRatio(m.Names, values); ok {
				sum += ratio
				count++
			}
		}
		if count == 0 || sum/float64(count) < minFabricShare {
			continue
		}
		report.Items = append(report.Items, Item{
			Rule: "cross-die-fabric", Severity: SeverityCost, Category: CategoryMemory,
			EvidenceLevel: EvidenceObserved, Location: Location{Kernel: kernel.Name},
			Finding:                  fmt.Sprintf("Locality fabric reads and writes account for %.1f%% of L2 sectors on average across %d complete capture-wide counter sets.", 100*sum/float64(count), count),
			ActionableRecommendation: "Check for mismatched compute and allocation domains. Compare matched die-local placement for reused decode weights and KV cache, and single-die compute binding for SM-issued collectives.",
			NextMeasurement:          "Compare matched, mismatched and interleaved placements with the same workload and collect L2 fabric read and write sectors and kernel timing.",
		})
	}
}
