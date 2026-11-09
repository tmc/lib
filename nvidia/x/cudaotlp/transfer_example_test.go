package cudaotlp_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func ExampleTransferSpan() {
	span, err := cudaotlp.TransferSpan(cudaotlp.DeterministicTraceID("capture"), "", cudaotlp.Transfer{
		ID: "copy1", Operation: "put", Backend: "peer", SourceDevice: 0, DestinationDevice: 1,
		Bytes: 4096, StartNs: 100, EndNs: 1100,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(span.Name, span.Attrs["transfer.clock"])
	// Output: transfer/put host_wall
}
