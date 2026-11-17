package ncclx_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"os"
	"path/filepath"
)

func Example_stallJoin() {
	m, err := readManifest()
	if err != nil {
		fmt.Println("manifest error")
		return
	}
	files := m.RankFiles["delayed"]
	captures := make([]ncclx.Capture, 0, 2)
	for rank, file := range files {
		data, err := os.ReadFile(filepath.Join(fixtureDir, file))
		if err != nil {
			fmt.Println("capture error")
			return
		}
		records, err := ncclx.Read(bytes.NewReader(data), ncclx.Limits{})
		if err != nil || len(records) != 1 || records[0].Header.Rank != rank {
			fmt.Println("rank binding error")
			return
		}
		captures = append(captures, ncclx.Capture{ID: fmt.Sprintf("delayed-rank%d", rank), Records: records})
	}
	joined, err := ncclx.Join(captures, ncclx.JoinOptions{
		Scope:    ncclx.Scope{Capture: m.Scope.Capture, Job: m.Scope.Job, Epoch: m.Scope.Epoch},
		Expected: map[string][]int{m.Hash: m.ExpectedRanks},
	})
	if err != nil || len(joined.Collectives) != 1 {
		fmt.Println("join error")
		return
	}
	group := joined.Collectives[0]
	attr := ncclx.NewTwoRankAttributor()
	for _, rankRecord := range group.Observations {
		record := ncclx.Record{Header: rankRecord.Header, Metadata: rankRecord.Metadata, Collective: &rankRecord.Collective, Raw: rankRecord.Raw}
		obs, err := ncclx.ObservationFromRecord(record, clockFor(m, record.Header.Rank))
		if err != nil || attr.AddObservation(obs) != nil {
			fmt.Println("observation error")
			return
		}
	}
	report, err := attr.Attribute(group.Communicator, group.Sequence)
	if err != nil {
		fmt.Println("attribution error")
		return
	}
	fmt.Printf("%s rank=%d admitted=%t constructed=%t\n", report.Diagnosis, report.DelayedRank, report.Admitted, !m.Authentic)
	// Output: host_enqueue_skew rank=1 admitted=true constructed=true
}
