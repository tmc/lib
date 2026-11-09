package cudakv

import "github.com/tmc/lib/nvidia/x/cudatma"

// LargeAllocationThresholdBytes is the derived 4 GiB (32-bit byte-offset)
// boundary above which a single contiguous underlying buffer allocation is
// promoted to cudatma.AllocLarge rather than Small (PTX ISA 9.5 Section
// 9.7.10.29).
const LargeAllocationThresholdBytes uint64 = 4 << 30

// AllocClassForPoolBytes returns the PTX 9.5 .alloc_class qualifier for a
// single contiguous underlying KV buffer allocation of size poolBytes. Single
// allocations larger than the derived 4 GiB threshold
// (LargeAllocationThresholdBytes) return cudatma.AllocLarge; allocations of
// <= 4 GiB or unknown size return cudatma.AllocSame so an existing Large or
// Small descriptor encoded on the host is preserved instead of silently
// resetting to Small.
func AllocClassForPoolBytes(poolBytes uint64) cudatma.AllocClass {
	if poolBytes > LargeAllocationThresholdBytes {
		return cudatma.AllocLarge
	}
	return cudatma.AllocSame
}

// EmitTMABlockRetarget emits a PTX 9.5 tensormap.replace.tile.global_address
// instruction (Section 9.7.10.29) for a paged KV block descriptor in
// .shared::cta state space using cudatma.AllocSame so >4 GiB KV buffer
// allocations do not silently reset their allocation class to Small.
func EmitTMABlockRetarget(desc, blockAddress string) (string, error) {
	return cudatma.EmitReplaceGlobalAddress(desc, blockAddress, cudatma.AllocSame)
}

// EmitTMABlockRetargetForPool emits a PTX 9.5 tensormap.replace.tile.global_address
// instruction for a paged KV block descriptor in .shared::cta state space,
// selecting cudatma.AllocLarge when the single underlying buffer allocation
// poolBytes exceeds the derived 4 GiB threshold and cudatma.AllocSame
// otherwise.
func EmitTMABlockRetargetForPool(desc, blockAddress string, poolBytes uint64) (string, error) {
	return cudatma.EmitReplaceGlobalAddress(desc, blockAddress, AllocClassForPoolBytes(poolBytes))
}

// LayerBufferBytes returns the byte capacity of a single per-layer K (or V)
// float32 block buffer allocation as recorded by NewPagedCache,
// NewPagedCacheTracked, or NewTestPagedCache. Because NewPagedCache allocates
// each layer's K and V buffers as separate device allocations, TMA descriptors
// retargeted across blocks in a layer span a single LayerBufferBytes()
// allocation. It returns 0 if pc is nil or uninitialized.
func (pc *PagedCache) LayerBufferBytes() uint64 {
	if pc == nil {
		return 0
	}
	pc.mu.Lock()
	defer pc.mu.Unlock()
	return pc.layerBufferBytes
}

// PoolBytes returns the aggregate byte capacity across all layers' separate K
// and V float32 block buffers (numLayers * 2 * LayerBufferBytes()). For TMA
// descriptor allocation-class sizing, use LayerBufferBytes() or
// TMABlockRetargetAllocClass(), since each layer's K and V buffers are
// allocated separately.
func (pc *PagedCache) PoolBytes() uint64 {
	if pc == nil {
		return 0
	}
	pc.mu.Lock()
	numLayers := pc.numLayers
	pc.mu.Unlock()
	if numLayers <= 0 {
		return 0
	}
	return uint64(numLayers) * 2 * pc.LayerBufferBytes()
}

// TMABlockRetargetAllocClass returns the PTX 9.5 .alloc_class qualifier for
// retargeting TMA descriptors over a per-layer K or V buffer in pc
// (cudatma.AllocLarge when LayerBufferBytes() > 4 GiB, cudatma.AllocSame
// otherwise).
func (pc *PagedCache) TMABlockRetargetAllocClass() cudatma.AllocClass {
	return AllocClassForPoolBytes(pc.LayerBufferBytes())
}

// EmitTMABlockRetarget emits a PTX 9.5 tensormap.replace.tile.global_address
// instruction for retargeting a .shared::cta TMA descriptor across a per-layer
// K or V block buffer in pc using pc.TMABlockRetargetAllocClass().
func (pc *PagedCache) EmitTMABlockRetarget(desc, blockAddress string) (string, error) {
	return EmitTMABlockRetargetForPool(desc, blockAddress, pc.LayerBufferBytes())
}
