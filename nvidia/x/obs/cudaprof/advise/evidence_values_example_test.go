package advise_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func ExampleItem_WithShareEvidence() {
	item, err := (advise.Item{}).WithShareEvidence(obsevidence.EvidenceSource{}, false, "")
	fmt.Println(item.ClassifiedShare.Record().Reason, err)
	// Output: profile share unavailable <nil>
}
