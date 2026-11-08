package nccldev

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
)

// A Window is one symmetric buffer registered with a communicator and its
// device addresses as the host API resolves them.
type Window struct {
	Handle nccl.Window
	Base   driver.DevicePtr // the local buffer
	Size   uint
	// Lsa holds the load/store address of each LSA peer's buffer,
	// indexed by LSA rank.
	Lsa []driver.DevicePtr
	// Multimem is the multicast address of the LSA team, or 0 if the
	// system has no multicast.
	Multimem driver.DevicePtr
	// Peers holds the address of each world rank's buffer, indexed by
	// world rank; 0 for a peer outside the LSA team.
	Peers []driver.DevicePtr
}

// A WindowTable is a set of symmetric windows on one communicator.
type WindowTable struct {
	Props   nccl.CommProperties
	Lsa     nccl.Team
	Windows []Window
	// Signal0 and SignalCount define the reserved GIN signal range
	// [Signal0, Signal0+SignalCount) checked by PutSignal, Signal and
	// WaitSignal when positive. Use [WindowTable.BindSession] to populate
	// them from a [DevCommSession].
	Signal0     nccl.GinSignal
	SignalCount int
	// ContextCount is the reserved GIN context count checked by PutSignal,
	// Signal and WaitSignal when positive.
	ContextCount int
	comm         nccl.Comm
}

// BindSession binds the GIN signal range and context count reserved on s to t
// so host-side [WindowTable.PutSignal], [WindowTable.Signal] and
// [WindowTable.WaitSignal] enforce the session's bounds.
func (t *WindowTable) BindSession(s *DevCommSession) {
	if t == nil || s == nil {
		return
	}
	t.Signal0 = s.GinSignal0
	t.SignalCount = int(s.reqs.GinSignalCount)
	t.ContextCount = int(s.reqs.GinContextCount)
}

// NewWindowTable queries comm's properties and, for each size, allocates
// a buffer with [nccl.MemAlloc], registers it as a symmetric window and
// resolves its LSA, multicast and peer addresses. Registration is
// collective: every rank of comm must call NewWindowTable with the same
// sizes.
func NewWindowTable(comm nccl.Comm, sizes ...uint) (_ *WindowTable, err error) {
	t := &WindowTable{Props: nccl.NewCommProperties(), comm: comm}
	if err := comm.QueryProperties(&t.Props); err != nil {
		return nil, fmt.Errorf("nccldev: query properties: %w", err)
	}
	if t.Lsa, err = comm.TeamLsa(); err != nil {
		return nil, fmt.Errorf("nccldev: lsa team: %w", err)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, t.Close())
		}
	}()
	for _, size := range sizes {
		w := Window{Size: size}
		if size == 0 {
			return nil, errors.New("nccldev: zero window size")
		}
		if w.Base, err = nccl.MemAlloc(size); err != nil {
			return nil, fmt.Errorf("nccldev: allocate window: %w", err)
		}
		if err := comm.WindowRegister(w.Base, size, &w.Handle, nccl.WinCollSymmetric); err != nil {
			nccl.MemFree(w.Base)
			return nil, fmt.Errorf("nccldev: register window: %w", err)
		}
		t.Windows = append(t.Windows, w)
		wp := &t.Windows[len(t.Windows)-1]
		for r := range t.Lsa.NRanks {
			p, err := wp.Handle.LsaDevicePointer(0, r)
			if err != nil {
				return nil, fmt.Errorf("nccldev: lsa pointer of rank %d: %w", r, err)
			}
			wp.Lsa = append(wp.Lsa, p)
		}
		for r := range t.Props.NRanks {
			p, err := wp.Handle.PeerDevicePointer(0, r)
			if err != nil {
				return nil, fmt.Errorf("nccldev: peer pointer of rank %d: %w", r, err)
			}
			wp.Peers = append(wp.Peers, p)
		}
		if t.Props.MultimemSupport {
			if wp.Multimem, err = wp.Handle.LsaMultimemDevicePointer(0); err != nil {
				return nil, fmt.Errorf("nccldev: multimem pointer: %w", err)
			}
		}
	}
	return t, nil
}

// Descriptor returns the table in the layout [TableSource] reads, for
// copying to device memory.
func (t *WindowTable) Descriptor() []byte {
	return encodeTable(t.Props.Rank, t.Props.NRanks, t.Lsa.Rank, t.Lsa.NRanks, t.Windows)
}

// Close deregisters and frees the windows.
func (t *WindowTable) Close() error {
	var errs []error
	for _, w := range t.Windows {
		if err := t.comm.WindowDeregister(w.Handle); err != nil {
			errs = append(errs, fmt.Errorf("nccldev: deregister window: %w", err))
		}
		if err := nccl.MemFree(w.Base); err != nil {
			errs = append(errs, fmt.Errorf("nccldev: free window: %w", err))
		}
	}
	t.Windows = nil
	return errors.Join(errs...)
}

// TableMagic begins every descriptor: "NCDW" in little-endian order.
const TableMagic = 0x5744434e

// Byte offsets and word indices of an encoded [WindowTable] descriptor,
// matching struct nccldevTable in [TableSource].
const (
	TableOffsetMagic        = 0
	TableOffsetVersion      = 4
	TableOffsetRank         = 8
	TableOffsetNRanks       = 12
	TableOffsetLsaRank      = 16
	TableOffsetLsaSize      = 20
	TableOffsetNWindows     = 24
	TableOffsetPad          = 28
	TableOffsetWords        = 32
	TableHeaderSize         = 32
	TableWindowWordHandle   = 0
	TableWindowWordBase     = 1
	TableWindowWordSize     = 2
	TableWindowWordMultimem = 3
	TableWindowHeaderWords  = 4
)

// TableSource is CUDA source declaring the descriptor layout and its
// accessors. [HeaderName] includes it.
//
// The descriptor is a 32-byte header of eight 32-bit words (magic,
// version 1, world rank, world size, LSA rank, LSA size, window count,
// zero) followed, for each window, by 64-bit words: the window handle,
// local base, size, multicast address, the LSA size LSA addresses and the
// world size peer addresses. All values are little-endian.
const TableSource = `
struct nccldevTable {
	unsigned int magic, version;
	int rank, nranks, lsaRank, lsaSize;
	unsigned int nwindows, pad;
	unsigned long long words[1];
};
__device__ __forceinline__ const unsigned long long* nccldevWindowWords(const nccldevTable* t, int w) {
	return t->words + (unsigned long long)w * (4 + t->lsaSize + t->nranks);
}
__device__ __forceinline__ ncclWindow_t nccldevWindowHandle(const nccldevTable* t, int w) {
	return (ncclWindow_t)nccldevWindowWords(t, w)[0];
}
__device__ __forceinline__ void* nccldevLocal(const nccldevTable* t, int w) {
	return (void*)nccldevWindowWords(t, w)[1];
}
__device__ __forceinline__ unsigned long long nccldevWindowSize(const nccldevTable* t, int w) {
	return nccldevWindowWords(t, w)[2];
}
__device__ __forceinline__ void* nccldevMultimem(const nccldevTable* t, int w) {
	return (void*)nccldevWindowWords(t, w)[3];
}
__device__ __forceinline__ void* nccldevLsaPeer(const nccldevTable* t, int w, int lsaRank) {
	return (void*)nccldevWindowWords(t, w)[4 + lsaRank];
}
__device__ __forceinline__ void* nccldevPeer(const nccldevTable* t, int w, int rank) {
	return (void*)nccldevWindowWords(t, w)[4 + t->lsaSize + rank];
}
struct nccldevGinDesc {
	unsigned int magic, windowIndex, contextIndex;
	unsigned int signal0, signalCount;
	unsigned int counter0, counterCount;
	unsigned int ginBarrierHandle;
};
`

func encodeTable(rank, nranks, lsaRank, lsaSize int32, windows []Window) []byte {
	b := binary.LittleEndian.AppendUint32(nil, TableMagic)
	for _, v := range []uint32{1, uint32(rank), uint32(nranks), uint32(lsaRank), uint32(lsaSize), uint32(len(windows)), 0} {
		b = binary.LittleEndian.AppendUint32(b, v)
	}
	for _, w := range windows {
		for _, v := range []uint64{uint64(w.Handle), uint64(w.Base), uint64(w.Size), uint64(w.Multimem)} {
			b = binary.LittleEndian.AppendUint64(b, v)
		}
		for i := range lsaSize {
			var p driver.DevicePtr
			if int(i) < len(w.Lsa) {
				p = w.Lsa[i]
			}
			b = binary.LittleEndian.AppendUint64(b, uint64(p))
		}
		for i := range nranks {
			var p driver.DevicePtr
			if int(i) < len(w.Peers) {
				p = w.Peers[i]
			}
			b = binary.LittleEndian.AppendUint64(b, uint64(p))
		}
	}
	return b
}
