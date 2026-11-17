package lower

import "github.com/tmc/lib/nvidia/x/tile/mega"

// SysBarrierMode selects the system-scope ready-counter synchronization mechanism.
type SysBarrierMode = mega.SysBarrierMode

const (
	SysBarrierPeerAtomic = mega.SysBarrierPeerAtomic
	SysBarrierMultimem   = mega.SysBarrierMultimem
)

// ReadySysPreludePeer holds the peer-atomic system-scope ready-counter prelude.
var ReadySysPreludePeer = mega.ReadySysPreludePeer

// ReadySysPreludeMultimem holds the NVLS multimem system-scope ready-counter prelude.
var ReadySysPreludeMultimem = mega.ReadySysPreludeMultimem

// ReadySysPrelude returns the system-scope ready-counter prelude for mode.
func ReadySysPrelude(mode SysBarrierMode) string { return mega.ReadySysPrelude(mode) }

// SysEpochBarrierConfig configures an in-megakernel system-scope epoch barrier.
type SysEpochBarrierConfig = mega.SysEpochBarrierConfig

// EmitSysEpochBarrierSource emits a system-scope epoch barrier translation unit.
func EmitSysEpochBarrierSource(cfg SysEpochBarrierConfig) (string, error) {
	return mega.EmitSysEpochBarrierSource(cfg)
}
