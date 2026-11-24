package weightipc_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
)

func ExampleStateManifest_Validate() {
	m := &weightipc.StateManifest{
		Version:       weightipc.ProtocolVersion,
		ModelID:       "example-model",
		DeviceUUID:    "GPU-00000000-0000-0000-0000-000000000000",
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeVMM,
		Access:        weightipc.AccessReadOnly,
		SlabBytes:     4096,
		AlignBytes:    weightipc.DefaultAlign,
		Tensors: []weightipc.TensorDesc{
			{
				Name:      "model.embed_tokens.weight",
				Dtype:     "F32",
				Shape:     []int{4, 4},
				SlabIndex: 0,
				Offset:    0,
				NBytes:    64,
			},
		},
	}
	fmt.Println(m.Validate())
	// Output: <nil>
}
