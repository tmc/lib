package attn_test

import (
	"github.com/tmc/lib/nvidia/x/host/timing"
	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// cudalayer's decode runner is a timing.Decoder.
var _ timing.Decoder = nnattn.DecodeMegakernelRunner(nil)
