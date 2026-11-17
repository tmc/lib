package obsotlp_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
)

func ExampleTransferSpan() {
	span, err := obsotlp.TransferSpan(obsotlp.DeterministicTraceID("capture"), "", obsotlp.Transfer{
		ID: "copy1", Operation: "put", Backend: "peer", SourceDevice: 0, DestinationDevice: 1,
		Bytes: 4096, StartNs: 100, EndNs: 1100,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(span.Name, span.Attrs["transfer.clock"])
	// Output: transfer/put host_wall
}
