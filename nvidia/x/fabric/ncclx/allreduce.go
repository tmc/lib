package ncclx

import (
	"errors"
	"fmt"
	"math"
	"os"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// An AllReducer sums float32 buffers across a [Group]'s ranks.
type AllReducer interface {
	// AllReduce enqueues, on each rank r's stream, recv[r][i] = the sum
	// over ranks q of send[q][i] for i < n. Each recv[r] lies on rank r's
	// device and overlaps no send buffer. Work enqueued on a rank's stream
	// after AllReduce sees the sum. It must run inside [Group.Do].
	AllReduce(send, recv []driver.DevicePtr, n int) error
	Close() error
}

// Float32ToBF16 converts a float32 to IEEE 754 bfloat16 using round-to-nearest-even.
func Float32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7f800000) == 0x7f800000 {
		if (u & 0xffff) != 0 {
			return uint16((u >> 16) | 0x0040)
		}
		return uint16(u >> 16)
	}
	u += 0x7fff + ((u >> 16) & 1)
	return uint16(u >> 16)
}

// BF16ToFloat32 converts a bfloat16 bit pattern to float32.
func BF16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// AllReduceSumBF16 sums equal-length bfloat16 slices across ranks in float32
// in rank order and rounds the sum back to bfloat16.
func AllReduceSumBF16(slices [][]uint16) ([]uint16, error) {
	if len(slices) == 0 {
		return nil, errors.New("rankgroup: empty rank slice list")
	}
	n := len(slices[0])
	for r, s := range slices {
		if len(s) != n {
			return nil, fmt.Errorf("rankgroup: rank %d slice length %d != %d", r, len(s), n)
		}
	}
	out := make([]uint16, n)
	for i := range n {
		var sum float32
		for _, s := range slices {
			sum += BF16ToFloat32(s[i])
		}
		out[i] = Float32ToBF16(sum)
	}
	return out, nil
}

// AllReduceBF16ResidualHost adds the sum of per-rank bfloat16 partial outputs
// across ranks to residual once in float32 and rounds the result to bfloat16.
func AllReduceBF16ResidualHost(residual []uint16, partials [][]uint16) ([]uint16, error) {
	if len(partials) == 0 {
		return nil, errors.New("rankgroup: empty partial slice list")
	}
	n := len(residual)
	for r, p := range partials {
		if len(p) != n {
			return nil, fmt.Errorf("rankgroup: rank %d partial length %d != residual length %d", r, len(p), n)
		}
	}
	out := make([]uint16, n)
	for i := range n {
		sum := BF16ToFloat32(residual[i])
		for _, p := range partials {
			sum += BF16ToFloat32(p[i])
		}
		out[i] = Float32ToBF16(sum)
	}
	return out, nil
}

// AllReduceF32ResidualHost adds the sum of per-rank float32 partial outputs
// across ranks to residual once.
func AllReduceF32ResidualHost(residual []float32, partials [][]float32) ([]float32, error) {
	if len(partials) == 0 {
		return nil, errors.New("rankgroup: empty partial slice list")
	}
	n := len(residual)
	for r, p := range partials {
		if len(p) != n {
			return nil, fmt.Errorf("rankgroup: rank %d partial length %d != residual length %d", r, len(p), n)
		}
	}
	out := make([]float32, n)
	for i := range n {
		sum := residual[i]
		for _, p := range partials {
			sum += p[i]
		}
		out[i] = sum
	}
	return out, nil
}

// EnablePeerAccess probes and enables direct peer memory access between all
// distinct device pairs in g. If all ranks share one physical GPU, it returns
// (true, nil) immediately. If PCIe ACS or topology prevents P2P between any
// pair, it returns (false, nil) so callers can fall back to host staging.
// It must run inside [Group.Do].
func EnablePeerAccess(g *Group) (bool, error) {
	if g == nil || g.Size() == 0 {
		return false, errors.New("rankgroup: nil or empty group")
	}
	if g.Size() == 1 {
		return true, nil
	}
	allSame := true
	firstOrd := g.Device(0).Ordinal()
	for r := 1; r < g.Size(); r++ {
		if g.Device(r).Ordinal() != firstOrd {
			allSame = false
			break
		}
	}
	if allSame {
		return true, nil
	}
	if !driver.HasDeviceCanAccessPeer() || !driver.HasCtxEnablePeerAccess() {
		return false, nil
	}
	ctxs := make([]driver.Context, g.Size())
	for r := range g.Size() {
		if err := g.use(r); err != nil {
			return false, err
		}
		ctx, err := driver.CtxGetCurrent()
		if err != nil {
			return false, fmt.Errorf("rankgroup: rank %d current context: %w", r, err)
		}
		ctxs[r] = ctx
	}
	for r := range g.Size() {
		for q := range g.Size() {
			if g.Device(r).Ordinal() == g.Device(q).Ordinal() {
				continue
			}
			can, err := g.Device(r).Raw().CanAccessPeer(g.Device(q).Raw())
			if err != nil {
				return false, fmt.Errorf("rankgroup: can access peer rank %d -> %d: %w", r, q, err)
			}
			if can == 0 {
				return false, nil
			}
		}
	}
	for r := range g.Size() {
		if err := g.use(r); err != nil {
			return false, err
		}
		for q := range g.Size() {
			if g.Device(r).Ordinal() == g.Device(q).Ordinal() {
				continue
			}
			err := ctxs[q].EnablePeerAccess(0)
			if err == nil || errors.Is(err, driver.ErrPeerAccessAlreadyEnabled) {
				continue
			}
			if errors.Is(err, driver.ErrPeerAccessUnsupported) {
				return false, nil
			}
			return false, fmt.Errorf("rankgroup: enable peer access rank %d -> %d: %w", r, q, err)
		}
	}
	return true, nil
}

// deviceAllReduceSource is the one-shot all-reduce kernel. Every rank sums
// all ranks' inputs in rank order, so all ranks compute the same bits.
const deviceAllReduceSource = `
struct rankgroup_ptrs { const float* p[8]; };

typedef unsigned short rg_bf16;

__device__ __forceinline__ float rg_bf_to_f32(rg_bf16 b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ rg_bf16 rg_f32_to_bf(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (rg_bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (rg_bf16)(u >> 16);
}

extern "C" __global__ void rankgroup_allreduce_f32(rankgroup_ptrs in, float* __restrict__ out, int ranks, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = in.p[0][i];
        for (int r = 1; r < ranks; ++r) s += in.p[r][i];
        out[i] = s;
    }
}

extern "C" __global__ void rankgroup_allreduce_f32_residual(const float* residual, rankgroup_ptrs in, float* out, int ranks, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = residual[i];
        for (int r = 0; r < ranks; ++r) s += in.p[r][i];
        out[i] = s;
    }
}

extern "C" __global__ void rankgroup_allreduce_bf16(rankgroup_ptrs in, rg_bf16* __restrict__ out, int ranks, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < ranks; ++r) {
            const rg_bf16* p = reinterpret_cast<const rg_bf16*>(in.p[r]);
            s += rg_bf_to_f32(p[i]);
        }
        out[i] = rg_f32_to_bf(s);
    }
}

extern "C" __global__ void rankgroup_allreduce_bf16_residual(const rg_bf16* residual, rankgroup_ptrs in, rg_bf16* out, int ranks, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = rg_bf_to_f32(residual[i]);
        for (int r = 0; r < ranks; ++r) {
            const rg_bf16* p = reinterpret_cast<const rg_bf16*>(in.p[r]);
            s += rg_bf_to_f32(p[i]);
        }
        out[i] = rg_f32_to_bf(s);
    }
}
`

// DeviceAllReduce is an [AllReducer] whose kernel reads every rank's
// input directly when peer or same-device access is available, and falls back
// to host staging when PCIe P2P is unavailable.
type DeviceAllReduce struct {
	g                 *Group
	peerEnabled       bool
	transport         SubmissionTransport
	forceHostFallback bool
	mods              map[*cuda.Device]driver.Module
	fns               []driver.Function // rankgroup_allreduce_f32 by rank
	f32ResFns         []driver.Function // rankgroup_allreduce_f32_residual by rank
	bf16Fns           []driver.Function // rankgroup_allreduce_bf16 by rank
	bf16ResFns        []driver.Function // rankgroup_allreduce_bf16_residual by rank
}

func deviceCollectiveTransport(g *Group) SubmissionTransport {
	for rank, dev := range g.devs {
		if rank > 0 && dev.Ordinal() != g.Device(0).Ordinal() {
			return TransportCUDAPeer
		}
	}
	return TransportCUDAKernel
}

// NewDeviceAllReduce enables peer access when possible and compiles the
// all-reduce kernels for g's devices. When PCIe P2P is disabled between
// distinct GPUs, reductions fall back to host staging automatically.
// It must run inside [Group.Do].
func NewDeviceAllReduce(g *Group) (_ *DeviceAllReduce, err error) {
	peerOK, err := EnablePeerAccess(g)
	if err != nil {
		return nil, err
	}
	d := &DeviceAllReduce{
		g:                 g,
		transport:         deviceCollectiveTransport(g),
		peerEnabled:       peerOK,
		forceHostFallback: os.Getenv("RANKGROUP_P2P") == "0",
		mods:              make(map[*cuda.Device]driver.Module),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, d.Close())
		}
	}()
	for r := range g.Size() {
		dev := g.Device(r)
		if _, ok := d.mods[dev]; !ok {
			if err := g.use(r); err != nil {
				return nil, err
			}
			cm, err := nvrtc.Compile(deviceAllReduceSource, nvrtc.WithName("rankgroup_allreduce.cu"), nvrtc.WithDeviceArch(dev))
			if err != nil {
				return nil, fmt.Errorf("rankgroup: compile all-reduce: %w", err)
			}
			mod, err := cm.Load(dev)
			if err != nil {
				return nil, fmt.Errorf("rankgroup: load all-reduce: %w", err)
			}
			d.mods[dev] = mod
		}
		fn, err := d.mods[dev].Function("rankgroup_allreduce_f32")
		if err != nil {
			return nil, fmt.Errorf("rankgroup: all-reduce kernel: %w", err)
		}
		f32ResFn, err := d.mods[dev].Function("rankgroup_allreduce_f32_residual")
		if err != nil {
			return nil, fmt.Errorf("rankgroup: all-reduce f32 residual kernel: %w", err)
		}
		bf16Fn, err := d.mods[dev].Function("rankgroup_allreduce_bf16")
		if err != nil {
			return nil, fmt.Errorf("rankgroup: all-reduce bf16 kernel: %w", err)
		}
		bf16ResFn, err := d.mods[dev].Function("rankgroup_allreduce_bf16_residual")
		if err != nil {
			return nil, fmt.Errorf("rankgroup: all-reduce bf16 residual kernel: %w", err)
		}
		d.fns = append(d.fns, fn)
		d.f32ResFns = append(d.f32ResFns, f32ResFn)
		d.bf16Fns = append(d.bf16Fns, bf16Fn)
		d.bf16ResFns = append(d.bf16ResFns, bf16ResFn)
	}
	return d, nil
}

// PeerEnabled reports whether direct device-to-device peer access is active
// across all ranks in the group (false when host fallback is forced).
func (d *DeviceAllReduce) PeerEnabled() bool {
	return d.peerEnabled && !d.forceHostFallback
}

// SetForceHostFallback forces reductions through the host-staging path even
// when peer or same-device access is available.
func (d *DeviceAllReduce) SetForceHostFallback(force bool) {
	d.forceHostFallback = force
}

// AllReduce implements [AllReducer]. When peer access is enabled, it runs a
// barrier, one kernel per rank, and a barrier. Otherwise it stages via host
// memory.
func (d *DeviceAllReduce) AllReduce(send, recv []driver.DevicePtr, n int) error {
	g := d.g
	if len(send) != g.Size() || len(recv) != g.Size() || n < 0 {
		return fmt.Errorf("rankgroup: all-reduce of %d sends and %d receives over %d ranks", len(send), len(recv), g.Size())
	}
	if n == 0 {
		return nil
	}
	if !d.peerEnabled || d.forceHostFallback {
		return d.hostAllReduceF32(nil, send, recv, n)
	}
	var in Pointers
	copy(in[:], send)
	if err := g.Barrier(); err != nil {
		return err
	}
	const threads = 256
	blocks := uint32(min((n+threads-1)/threads, 4*g.SMs(0)))
	for r := range g.Size() {
		if err := g.launch(r, d.transport, AllReduce, d.fns[r], [3]uint32{blocks, 1, 1}, [3]uint32{threads, 1, 1}, 0, in, recv[r], int32(g.Size()), int32(n)); err != nil {
			return err
		}
	}
	return g.Barrier()
}

// AllReduceResidual computes recv[r][i] = residual[r][i] + sum_q send[q][i]
// for i < n in float32 across all ranks. residual[r] and recv[r] may alias.
func (d *DeviceAllReduce) AllReduceResidual(residual, send, recv []driver.DevicePtr, n int) error {
	g := d.g
	if len(residual) != g.Size() || len(send) != g.Size() || len(recv) != g.Size() || n < 0 {
		return fmt.Errorf("rankgroup: residual all-reduce of %d residuals, %d sends, %d receives over %d ranks", len(residual), len(send), len(recv), g.Size())
	}
	if n == 0 {
		return nil
	}
	if !d.peerEnabled || d.forceHostFallback {
		return d.hostAllReduceF32(residual, send, recv, n)
	}
	var in Pointers
	copy(in[:], send)
	if err := g.Barrier(); err != nil {
		return err
	}
	const threads = 256
	blocks := uint32(min((n+threads-1)/threads, 4*g.SMs(0)))
	for r := range g.Size() {
		if err := g.launch(r, d.transport, AllReduceResidual, d.f32ResFns[r], [3]uint32{blocks, 1, 1}, [3]uint32{threads, 1, 1}, 0, residual[r], in, recv[r], int32(g.Size()), int32(n)); err != nil {
			return err
		}
	}
	return g.Barrier()
}

// AllReduceBF16 sums bfloat16 buffers of length n across all ranks in float32
// and stores the rounded bfloat16 result into recv[r] on each rank.
func (d *DeviceAllReduce) AllReduceBF16(send, recv []driver.DevicePtr, n int) error {
	g := d.g
	if len(send) != g.Size() || len(recv) != g.Size() || n < 0 {
		return fmt.Errorf("rankgroup: bf16 all-reduce of %d sends and %d receives over %d ranks", len(send), len(recv), g.Size())
	}
	if n == 0 {
		return nil
	}
	if !d.peerEnabled || d.forceHostFallback {
		return d.hostAllReduceBF16(nil, send, recv, n)
	}
	var in Pointers
	copy(in[:], send)
	if err := g.Barrier(); err != nil {
		return err
	}
	const threads = 256
	blocks := uint32(min((n+threads-1)/threads, 4*g.SMs(0)))
	for r := range g.Size() {
		if err := g.launch(r, d.transport, AllReduce, d.bf16Fns[r], [3]uint32{blocks, 1, 1}, [3]uint32{threads, 1, 1}, 0, in, recv[r], int32(g.Size()), int32(n)); err != nil {
			return err
		}
	}
	return g.Barrier()
}

// AllReduceBF16Residual computes recv[r][i] = tobf(bf(residual[r][i]) + sum_q bf(send[q][i]))
// for i < n across all ranks, adding the residual once. residual[r] and recv[r] may alias.
func (d *DeviceAllReduce) AllReduceBF16Residual(residual, send, recv []driver.DevicePtr, n int) error {
	g := d.g
	if len(residual) != g.Size() || len(send) != g.Size() || len(recv) != g.Size() || n < 0 {
		return fmt.Errorf("rankgroup: bf16 residual all-reduce of %d residuals, %d sends, %d receives over %d ranks", len(residual), len(send), len(recv), g.Size())
	}
	if n == 0 {
		return nil
	}
	if !d.peerEnabled || d.forceHostFallback {
		return d.hostAllReduceBF16(residual, send, recv, n)
	}
	var in Pointers
	copy(in[:], send)
	if err := g.Barrier(); err != nil {
		return err
	}
	const threads = 256
	blocks := uint32(min((n+threads-1)/threads, 4*g.SMs(0)))
	for r := range g.Size() {
		if err := g.launch(r, d.transport, AllReduceResidual, d.bf16ResFns[r], [3]uint32{blocks, 1, 1}, [3]uint32{threads, 1, 1}, 0, residual[r], in, recv[r], int32(g.Size()), int32(n)); err != nil {
			return err
		}
	}
	return g.Barrier()
}

func reduceF32RanksHost(residuals, partials [][]float32, n int) ([][]float32, error) {
	ranks := len(partials)
	if ranks == 0 {
		return nil, errors.New("rankgroup: empty partial slice list")
	}
	if residuals != nil && len(residuals) != ranks {
		return nil, fmt.Errorf("rankgroup: %d residual ranks != %d partial ranks", len(residuals), ranks)
	}
	outs := make([][]float32, ranks)
	if residuals == nil {
		sharedOut, err := AllReduceF32ResidualHost(make([]float32, n), partials)
		if err != nil {
			return nil, err
		}
		for r := range ranks {
			outs[r] = sharedOut
		}
		return outs, nil
	}
	for r := range ranks {
		out, err := AllReduceF32ResidualHost(residuals[r], partials)
		if err != nil {
			return nil, err
		}
		outs[r] = out
	}
	return outs, nil
}

func reduceBF16RanksHost(residuals, partials [][]uint16, n int) ([][]uint16, error) {
	ranks := len(partials)
	if ranks == 0 {
		return nil, errors.New("rankgroup: empty partial slice list")
	}
	if residuals != nil && len(residuals) != ranks {
		return nil, fmt.Errorf("rankgroup: %d residual ranks != %d partial ranks", len(residuals), ranks)
	}
	outs := make([][]uint16, ranks)
	if residuals == nil {
		sharedOut, err := AllReduceSumBF16(partials)
		if err != nil {
			return nil, err
		}
		for r := range ranks {
			outs[r] = sharedOut
		}
		return outs, nil
	}
	for r := range ranks {
		out, err := AllReduceBF16ResidualHost(residuals[r], partials)
		if err != nil {
			return nil, err
		}
		outs[r] = out
	}
	return outs, nil
}

func (d *DeviceAllReduce) hostAllReduceF32(residual, send, recv []driver.DevicePtr, n int) error {
	g := d.g
	bytes := n * 4
	partials := make([][]float32, g.Size())
	var hostRes [][]float32
	if residual != nil {
		hostRes = make([][]float32, g.Size())
	}
	for r := range g.Size() {
		partials[r] = make([]float32, n)
		if err := g.use(r); err != nil {
			return err
		}
		dstBytes := unsafe.Slice((*byte)(unsafe.Pointer(&partials[r][0])), bytes)
		if err := send[r].CopyToHostAsync(dstBytes, g.Stream(r)); err != nil {
			return fmt.Errorf("rankgroup: rank %d copy send to host: %w", r, err)
		}
		if residual != nil {
			hostRes[r] = make([]float32, n)
			resBytes := unsafe.Slice((*byte)(unsafe.Pointer(&hostRes[r][0])), bytes)
			if err := residual[r].CopyToHostAsync(resBytes, g.Stream(r)); err != nil {
				return fmt.Errorf("rankgroup: rank %d copy residual to host: %w", r, err)
			}
		}
	}
	for r := range g.Size() {
		if err := g.use(r); err != nil {
			return err
		}
		if err := g.Stream(r).Synchronize(); err != nil {
			return fmt.Errorf("rankgroup: rank %d stream sync: %w", r, err)
		}
	}
	outs, err := reduceF32RanksHost(hostRes, partials, n)
	if err != nil {
		return err
	}
	for r := range g.Size() {
		outBytes := unsafe.Slice((*byte)(unsafe.Pointer(&outs[r][0])), bytes)
		if err := g.use(r); err != nil {
			return err
		}
		if err := recv[r].CopyFromHostAsync(outBytes, g.Stream(r)); err != nil {
			return fmt.Errorf("rankgroup: rank %d copy reduced from host: %w", r, err)
		}
		if err := g.Stream(r).Synchronize(); err != nil {
			return fmt.Errorf("rankgroup: rank %d stream sync after copy: %w", r, err)
		}
	}
	return nil
}

func (d *DeviceAllReduce) hostAllReduceBF16(residual, send, recv []driver.DevicePtr, n int) error {
	g := d.g
	bytes := n * 2
	partials := make([][]uint16, g.Size())
	var hostRes [][]uint16
	if residual != nil {
		hostRes = make([][]uint16, g.Size())
	}
	for r := range g.Size() {
		partials[r] = make([]uint16, n)
		if err := g.use(r); err != nil {
			return err
		}
		dstBytes := unsafe.Slice((*byte)(unsafe.Pointer(&partials[r][0])), bytes)
		if err := send[r].CopyToHostAsync(dstBytes, g.Stream(r)); err != nil {
			return fmt.Errorf("rankgroup: rank %d copy bf16 send to host: %w", r, err)
		}
		if residual != nil {
			hostRes[r] = make([]uint16, n)
			resBytes := unsafe.Slice((*byte)(unsafe.Pointer(&hostRes[r][0])), bytes)
			if err := residual[r].CopyToHostAsync(resBytes, g.Stream(r)); err != nil {
				return fmt.Errorf("rankgroup: rank %d copy bf16 residual to host: %w", r, err)
			}
		}
	}
	for r := range g.Size() {
		if err := g.use(r); err != nil {
			return err
		}
		if err := g.Stream(r).Synchronize(); err != nil {
			return fmt.Errorf("rankgroup: rank %d stream sync: %w", r, err)
		}
	}
	outs, err := reduceBF16RanksHost(hostRes, partials, n)
	if err != nil {
		return err
	}
	for r := range g.Size() {
		outBytes := unsafe.Slice((*byte)(unsafe.Pointer(&outs[r][0])), bytes)
		if err := g.use(r); err != nil {
			return err
		}
		if err := recv[r].CopyFromHostAsync(outBytes, g.Stream(r)); err != nil {
			return fmt.Errorf("rankgroup: rank %d copy bf16 reduced from host: %w", r, err)
		}
		if err := g.Stream(r).Synchronize(); err != nil {
			return fmt.Errorf("rankgroup: rank %d stream sync after copy: %w", r, err)
		}
	}
	return nil
}

// Close unloads the kernel modules.
func (d *DeviceAllReduce) Close() error {
	var errs []error
	for dev, m := range d.mods {
		errs = append(errs, dev.WithContext(m.Close))
		delete(d.mods, dev)
	}
	return errors.Join(errs...)
}

// NCCLAllReduce is an [AllReducer] backed by NCCL, one communicator per
// rank.
type NCCLAllReduce struct {
	g     *Group
	comms []nccl.Comm
}

// NewNCCLAllReduce creates NCCL communicators for g's ranks with
// ncclCommInitAll. NCCL needs one distinct GPU per rank: g must come from
// [OnDevices], or have one rank. It must run inside [Group.Do].
func NewNCCLAllReduce(g *Group) (*NCCLAllReduce, error) {
	seen := make(map[int]bool)
	var devs []int32
	for r := range g.Size() {
		o := g.Device(r).Ordinal()
		if seen[o] {
			return nil, fmt.Errorf("rankgroup: nccl needs one gpu per rank; ranks share device %d", o)
		}
		seen[o] = true
		devs = append(devs, int32(o))
	}
	comms := make([]nccl.Comm, g.Size())
	if err := nccl.CommInitAll(&comms[0], int32(len(comms)), &devs[0]); err != nil {
		return nil, fmt.Errorf("rankgroup: nccl init: %w", err)
	}
	return &NCCLAllReduce{g: g, comms: comms}, nil
}

// AllReduce implements [AllReducer] with one ncclAllReduce per rank in an
// NCCL group.
func (a *NCCLAllReduce) AllReduce(send, recv []driver.DevicePtr, n int) error {
	g := a.g
	if len(send) != g.Size() || len(recv) != g.Size() || n < 0 {
		return fmt.Errorf("rankgroup: all-reduce of %d sends and %d receives over %d ranks", len(send), len(recv), g.Size())
	}
	if err := nccl.GroupStart(); err != nil {
		return fmt.Errorf("rankgroup: nccl group: %w", err)
	}
	var errs []error
	for r, c := range a.comms {
		// Record the real rank-local NCCL API interval. GroupEnd may
		// submit deferred work; this interval does not describe it.
		finish := g.beginSubmission(r, TransportLibNCCL, AllReduce)
		err := c.AllReduce(send[r], recv[r], uint(n), nccl.Float32, nccl.Sum, g.Stream(r))
		if finish != nil {
			finish(err)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("rankgroup: rank %d nccl all-reduce: %w", r, err))
		}
	}
	if err := nccl.GroupEnd(); err != nil {
		errs = append(errs, fmt.Errorf("rankgroup: nccl group: %w", err))
	}
	return errors.Join(errs...)
}

// Close destroys the communicators.
func (a *NCCLAllReduce) Close() error {
	var errs []error
	for _, c := range a.comms {
		errs = append(errs, c.Destroy())
	}
	a.comms = nil
	return errors.Join(errs...)
}
