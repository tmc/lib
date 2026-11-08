package nccldev

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
)

// FormatComputeArch returns the physical SM architecture target string for a
// device with compute capability (major, minor): "sm_XYa" for Hopper and later
// architectures (major >= 9) and "sm_XY" for earlier architectures such as
// Ampere and Ada.
func FormatComputeArch(major, minor int) string {
	if major >= 9 {
		return fmt.Sprintf("sm_%d%da", major, minor)
	}
	return fmt.Sprintf("sm_%d%d", major, minor)
}

// DataTypeSize returns the element size in bytes of dt, or an error if dt is
// not a supported NCCL data type.
func DataTypeSize(dt nccl.DataType) (int, error) {
	switch dt {
	case nccl.Int8, nccl.Uint8, nccl.Float8e4m3, nccl.Float8e5m2:
		return 1, nil
	case nccl.Float16, nccl.Bfloat16:
		return 2, nil
	case nccl.Int32, nccl.Uint32, nccl.Float32:
		return 4, nil
	case nccl.Int64, nccl.Uint64, nccl.Float64:
		return 8, nil
	default:
		return 0, fmt.Errorf("nccldev: unsupported data type %v", dt)
	}
}

// GinDescriptorMagic begins every encoded [GinDescriptor]: "GIND" in
// little-endian order.
const GinDescriptorMagic = 0x47494e44

// GinDescriptorSize is the byte length of an encoded [GinDescriptor].
const GinDescriptorSize = 32

// Byte offsets and field size of an encoded [GinDescriptor], matching
// struct nccldevGinDesc in [TableSource].
const (
	GinDescOffsetMagic            = 0
	GinDescOffsetWindowIndex      = 4
	GinDescOffsetContextIndex     = 8
	GinDescOffsetSignal0          = 12
	GinDescOffsetSignalCount      = 16
	GinDescOffsetCounter0         = 20
	GinDescOffsetCounterCount     = 24
	GinDescOffsetGinBarrierHandle = 28
	GinDescFieldSize              = 4
)

// A GinDescriptor bundles the device-side GIN handles reserved by a
// [DevCommSession] with a window index so a persistent kernel can issue
// one-sided RMA puts, signals, waits and barriers from a single 32-byte
// little-endian descriptor in device memory (struct nccldevGinDesc in
// [TableSource]). LSA barriers are not part of the GIN descriptor and remain on
// [DevCommSession.LsaBarrier].
type GinDescriptor struct {
	WindowIndex  int
	Context      int
	Signal0      nccl.GinSignal
	SignalCount  int
	Counter0     nccl.GinCounter
	CounterCount int
	GinBarrier   nccl.GinBarrierHandle
}

// GinDescriptor returns a [GinDescriptor] binding windowIndex and contextIndex
// to the GIN signal, counter and barrier handles reserved on s.
func (s *DevCommSession) GinDescriptor(windowIndex, contextIndex int) (GinDescriptor, error) {
	if s == nil {
		return GinDescriptor{}, errors.New("nccldev: nil device communicator session")
	}
	if windowIndex < 0 {
		return GinDescriptor{}, fmt.Errorf("nccldev: negative window index %d", windowIndex)
	}
	if contextIndex < 0 {
		return GinDescriptor{}, fmt.Errorf("nccldev: negative context index %d", contextIndex)
	}
	if s.reqs.GinContextCount > 0 && contextIndex >= int(s.reqs.GinContextCount) {
		return GinDescriptor{}, fmt.Errorf("nccldev: context index %d out of range [0, %d)", contextIndex, s.reqs.GinContextCount)
	}
	return GinDescriptor{
		WindowIndex:  windowIndex,
		Context:      contextIndex,
		Signal0:      s.GinSignal0,
		SignalCount:  int(s.reqs.GinSignalCount),
		Counter0:     s.GinCounter0,
		CounterCount: int(s.reqs.GinCounterCount),
		GinBarrier:   s.GinBarrier,
	}, nil
}

// Bytes encodes d into the 32-byte little-endian layout matching
// nccldevGinDesc in [TableSource].
func (d GinDescriptor) Bytes() ([]byte, error) {
	if d.WindowIndex < 0 {
		return nil, fmt.Errorf("nccldev: negative window index %d", d.WindowIndex)
	}
	if d.Context < 0 {
		return nil, fmt.Errorf("nccldev: negative context index %d", d.Context)
	}
	if d.SignalCount < 0 {
		return nil, fmt.Errorf("nccldev: negative signal count %d", d.SignalCount)
	}
	if d.CounterCount < 0 {
		return nil, fmt.Errorf("nccldev: negative counter count %d", d.CounterCount)
	}
	b := make([]byte, GinDescriptorSize)
	binary.LittleEndian.PutUint32(b[GinDescOffsetMagic:GinDescOffsetMagic+GinDescFieldSize], GinDescriptorMagic)
	binary.LittleEndian.PutUint32(b[GinDescOffsetWindowIndex:GinDescOffsetWindowIndex+GinDescFieldSize], uint32(d.WindowIndex))
	binary.LittleEndian.PutUint32(b[GinDescOffsetContextIndex:GinDescOffsetContextIndex+GinDescFieldSize], uint32(d.Context))
	binary.LittleEndian.PutUint32(b[GinDescOffsetSignal0:GinDescOffsetSignal0+GinDescFieldSize], uint32(d.Signal0))
	binary.LittleEndian.PutUint32(b[GinDescOffsetSignalCount:GinDescOffsetSignalCount+GinDescFieldSize], uint32(d.SignalCount))
	binary.LittleEndian.PutUint32(b[GinDescOffsetCounter0:GinDescOffsetCounter0+GinDescFieldSize], uint32(d.Counter0))
	binary.LittleEndian.PutUint32(b[GinDescOffsetCounterCount:GinDescOffsetCounterCount+GinDescFieldSize], uint32(d.CounterCount))
	binary.LittleEndian.PutUint32(b[GinDescOffsetGinBarrierHandle:GinDescOffsetGinBarrierHandle+GinDescFieldSize], uint32(d.GinBarrier.Signal0))
	return b, nil
}

// DecodeGinDescriptor decodes a 32-byte little-endian descriptor produced by
// [GinDescriptor.Bytes].
func DecodeGinDescriptor(b []byte) (GinDescriptor, error) {
	if len(b) != GinDescriptorSize {
		return GinDescriptor{}, fmt.Errorf("nccldev: gin descriptor length %d, want %d", len(b), GinDescriptorSize)
	}
	if got := binary.LittleEndian.Uint32(b[GinDescOffsetMagic : GinDescOffsetMagic+GinDescFieldSize]); got != GinDescriptorMagic {
		return GinDescriptor{}, fmt.Errorf("nccldev: gin descriptor magic %#x, want %#x", got, GinDescriptorMagic)
	}
	return GinDescriptor{
		WindowIndex:  int(binary.LittleEndian.Uint32(b[GinDescOffsetWindowIndex : GinDescOffsetWindowIndex+GinDescFieldSize])),
		Context:      int(binary.LittleEndian.Uint32(b[GinDescOffsetContextIndex : GinDescOffsetContextIndex+GinDescFieldSize])),
		Signal0:      nccl.GinSignal(binary.LittleEndian.Uint32(b[GinDescOffsetSignal0 : GinDescOffsetSignal0+GinDescFieldSize])),
		SignalCount:  int(binary.LittleEndian.Uint32(b[GinDescOffsetSignalCount : GinDescOffsetSignalCount+GinDescFieldSize])),
		Counter0:     nccl.GinCounter(binary.LittleEndian.Uint32(b[GinDescOffsetCounter0 : GinDescOffsetCounter0+GinDescFieldSize])),
		CounterCount: int(binary.LittleEndian.Uint32(b[GinDescOffsetCounterCount : GinDescOffsetCounterCount+GinDescFieldSize])),
		GinBarrier:   nccl.GinBarrierHandle{Signal0: nccl.GinSignal(binary.LittleEndian.Uint32(b[GinDescOffsetGinBarrierHandle : GinDescOffsetGinBarrierHandle+GinDescFieldSize]))},
	}, nil
}

// GinCapability summarizes the GPU-Initiated Networking (GIN) and one-sided
// host RMA capabilities reported by [nccl.Comm.QueryProperties].
type GinCapability struct {
	// GinType is the primary GIN backend selected for the communicator, or
	// [nccl.GinTypeNone] when no GIN backend is active.
	GinType nccl.GinType
	// RailedGinType is the GIN backend selected for rail teams.
	RailedGinType nccl.GinType
	// ConnectionType is the active GIN peer connectivity mode.
	ConnectionType nccl.GinConnectionType
	// MinStride is the minimum rank stride supported by GIN connections.
	MinStride int
	// HostRMASupport reports whether host-initiated [WindowTable.PutSignal],
	// [WindowTable.Signal] and [WindowTable.WaitSignal] are supported.
	HostRMASupport bool
	// Backend availability flags indexed from CommProperties.GinSupport.
	ProxySupported  bool
	GDAKISupported  bool
	GPISupported    bool
	EFAGDASupported bool
}

// QueryGinCapability queries comm's properties and returns its [GinCapability].
func QueryGinCapability(comm nccl.Comm) (GinCapability, error) {
	props := nccl.NewCommProperties()
	if err := comm.QueryProperties(&props); err != nil {
		return GinCapability{}, fmt.Errorf("nccldev: query gin capability: %w", err)
	}
	return GinCapabilityFromProperties(props), nil
}

// GinCapabilityFromProperties extracts [GinCapability] from an already-queried
// [nccl.CommProperties].
func GinCapabilityFromProperties(props nccl.CommProperties) GinCapability {
	return GinCapability{
		GinType:         props.GinType,
		RailedGinType:   props.RailedGinType,
		ConnectionType:  props.GinConnectionType,
		MinStride:       int(props.GinMinStride),
		HostRMASupport:  props.HostRmaSupport,
		ProxySupported:  props.GinSupport[nccl.GinTypeProxy],
		GDAKISupported:  props.GinSupport[nccl.GinTypeGdaki],
		GPISupported:    props.GinSupport[nccl.GinTypeGpi],
		EFAGDASupported: props.GinSupport[nccl.GinTypeEfaGda],
	}
}

// Supported reports whether any device-side GIN backend is available on the
// communicator.
func (c GinCapability) Supported() bool {
	return c.GinType != nccl.GinTypeNone ||
		c.RailedGinType != nccl.GinTypeNone ||
		c.ProxySupported ||
		c.GDAKISupported ||
		c.GPISupported ||
		c.EFAGDASupported
}

// PutSignal writes count elements of dt from src into peer's symmetric window w
// at peerOffset and increments peer's signal sigIdx on context ctx upon
// delivery.
func (t *WindowTable) PutSignal(w int, src driver.DevicePtr, count uint, dt nccl.DataType, peer int32, peerOffset uint, sigIdx, ctx int32, stream driver.Stream) error {
	if t == nil {
		return errors.New("nccldev: nil window table")
	}
	if w < 0 || w >= len(t.Windows) {
		return fmt.Errorf("nccldev: window index %d out of range [0, %d)", w, len(t.Windows))
	}
	elemSize, err := DataTypeSize(dt)
	if err != nil {
		return err
	}
	if count > 0 && src == 0 {
		return errors.New("nccldev: nil source device pointer")
	}
	if peer < 0 || peer >= t.Props.NRanks {
		return fmt.Errorf("nccldev: peer rank %d out of range [0, %d)", peer, t.Props.NRanks)
	}
	if err := t.validateSignalAndContext(sigIdx, ctx); err != nil {
		return err
	}
	if peerOffset%uint(elemSize) != 0 {
		return fmt.Errorf("nccldev: peer offset %d not aligned to element size %d", peerOffset, elemSize)
	}
	win := t.Windows[w]
	if peerOffset > win.Size {
		return fmt.Errorf("nccldev: peer offset %d exceeds window size %d", peerOffset, win.Size)
	}
	hi, bytes := bits.Mul64(uint64(count), uint64(elemSize))
	if hi != 0 || bytes > uint64(win.Size)-uint64(peerOffset) {
		return fmt.Errorf("nccldev: peer range [%d, +%d*%d) exceeds window size %d", peerOffset, count, elemSize, win.Size)
	}
	if win.Handle == 0 || t.comm == 0 {
		return errors.New("nccldev: uninitialized window handle")
	}
	if err := win.Handle.PutSignal(src, count, dt, peer, peerOffset, sigIdx, ctx, 0, t.comm, stream); err != nil {
		return fmt.Errorf("nccldev: put signal: %w", err)
	}
	return nil
}

// Signal increments peer's signal sigIdx on context ctx without transferring
// data.
func (t *WindowTable) Signal(peer, sigIdx, ctx int32, stream driver.Stream) error {
	if t == nil {
		return errors.New("nccldev: nil window table")
	}
	if peer < 0 || peer >= t.Props.NRanks {
		return fmt.Errorf("nccldev: peer rank %d out of range [0, %d)", peer, t.Props.NRanks)
	}
	if err := t.validateSignalAndContext(sigIdx, ctx); err != nil {
		return err
	}
	if t.comm == 0 {
		return errors.New("nccldev: uninitialized window communicator")
	}
	if err := t.comm.Signal(peer, sigIdx, ctx, 0, stream); err != nil {
		return fmt.Errorf("nccldev: signal: %w", err)
	}
	return nil
}

// WaitSignal enqueues a stream wait for all signal descriptors in descs.
func (t *WindowTable) WaitSignal(descs []nccl.WaitSignalDesc, stream driver.Stream) error {
	if t == nil {
		return errors.New("nccldev: nil window table")
	}
	if len(descs) == 0 {
		return errors.New("nccldev: empty wait signal descriptor slice")
	}
	for i, d := range descs {
		if d.OpCnt <= 0 {
			return fmt.Errorf("nccldev: wait signal descriptor[%d] non-positive op count %d", i, d.OpCnt)
		}
		if d.Peer < 0 || d.Peer >= t.Props.NRanks {
			return fmt.Errorf("nccldev: wait signal descriptor[%d] peer %d out of range [0, %d)", i, d.Peer, t.Props.NRanks)
		}
		if err := t.validateSignalAndContext(d.SigIdx, d.Ctx); err != nil {
			return fmt.Errorf("wait signal descriptor[%d]: %w", i, err)
		}
	}
	if t.comm == 0 {
		return errors.New("nccldev: uninitialized window communicator")
	}
	if err := t.comm.WaitSignal(int32(len(descs)), &descs[0], stream); err != nil {
		return fmt.Errorf("nccldev: wait signal: %w", err)
	}
	return nil
}

func (t *WindowTable) validateSignalAndContext(sigIdx, ctx int32) error {
	if sigIdx < 0 {
		return fmt.Errorf("nccldev: negative signal index %d", sigIdx)
	}
	if t.SignalCount > 0 || t.Signal0 > 0 {
		sig0 := int32(t.Signal0)
		sigEnd := sig0 + int32(t.SignalCount)
		if sigIdx < sig0 || sigIdx >= sigEnd {
			return fmt.Errorf("nccldev: signal index %d out of range [%d, %d)", sigIdx, sig0, sigEnd)
		}
	}
	if ctx < 0 {
		return fmt.Errorf("nccldev: negative context index %d", ctx)
	}
	if t.ContextCount > 0 && int(ctx) >= t.ContextCount {
		return fmt.Errorf("nccldev: context index %d out of range [0, %d)", ctx, t.ContextCount)
	}
	return nil
}
