package lower

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// CostConfig describes the hardware ceiling and launch parameters used by
// [CompileWithCost], [Plan.SelectSchedules], and [Plan.EstimateNs].
//
// When Ceiling.PeakMemoryGBps is zero, Device is resolved via
// [cudaroofline.LookupDeviceCeiling] or [cudaroofline.LookupCeiling]; a
// config naming neither a device nor a ceiling is an error. No value is
// taken from another device: one the tables lack stays zero, and
// [Plan.EstimateNs] refuses to price a kernel that needs it.
type CostConfig struct {
	// Locality describes an explicitly selected placement. Nil preserves the
	// ordinary device-wide estimate.
	Locality *LocalityPlacement
	// LocalityDomains overrides the product's measured locality data.
	LocalityDomains []devicetable.LocalityProfile
	// LocalityWriteFraction is the fraction of traffic attributable to writes.
	LocalityWriteFraction float64

	// Device is the target GPU product or architecture name (e.g. "NVIDIA H200"
	// or "sm_90").
	Device string

	// Residency is the memory path for cudaroofline ceiling lookups; empty
	// defaults to cudaroofline.DeviceResident.
	Residency diag.Residency

	// Ceiling overrides the device lookup when PeakMemoryGBps > 0.
	Ceiling diag.Ceiling

	// TensorTFLOPS is the BF16/FP16 tensor-core compute ceiling in TFLOPS.
	// Zero uses the ceiling's BF16Tensor peak; without one it stays zero
	// and tensor kernels cannot be priced.
	TensorTFLOPS float64

	// SMs is the streaming multiprocessor count. Zero uses the device
	// profile, then the count the ceiling architecture's products agree
	// on; with neither it stays zero, and what needs it refuses.
	SMs int

	// LaunchNs is the per-kernel launch overhead in nanoseconds. Zero
	// uses an assumed 2000 ns, and every estimate that adds it lists it
	// in [KernelEstimate.Constants].
	LaunchNs float64
	// launchAssumed records that norm supplied LaunchNs.
	launchAssumed bool

	// MaxKeys overrides the sequence length used to price and schedule
	// PagedAttention when > 0.
	MaxKeys int

	// Replay prices the plan as one pass of many: the bytes a pass
	// touches are still in L2 from the pass before when all of them fit
	// there. It needs L2Bytes and L2GBps. Unset, every byte is priced at
	// the memory bandwidth, as a first pass is.
	Replay bool

	// L2Bytes is the capacity of the device's L2 cache and L2GBps the
	// rate at which bytes resident in it are served. Neither has a
	// default and neither is looked up: the caller supplies a capacity
	// and a rate measured on the device. They are used only with Replay.
	L2Bytes uint64
	L2GBps  float64
}

// maxPrefetchWeightBytes is the upper bound on weight bytes for SkinnyGEMM
// register prefetch at small batch sizes (M <= 8).
const maxPrefetchWeightBytes = 128 << 20

func (c CostConfig) isHopper() bool {
	return c.Ceiling.Architecture == "sm_90" ||
		strings.Contains(strings.ToLower(c.Device), "h200") ||
		strings.Contains(strings.ToLower(c.Ceiling.Device), "h200")
}

// profile returns the cudadevicetable profile of the device c describes:
// its product if Device or the ceiling names one, or else the values the
// products of the ceiling's architecture agree on. A value they differ on,
// such as sm_90a's SM count, is [cudadevicetable.Unknown] with Value 0.
func (c CostConfig) profile() (devicetable.Profile, bool) {
	for _, name := range []string{c.Device, c.Ceiling.Device} {
		if name == "" {
			continue
		}
		if p, err := devicetable.LookupProfile(name); err == nil {
			return p, true
		}
	}
	if c.Ceiling.Architecture == "" {
		return devicetable.Profile{}, false
	}
	p, err := devicetable.LookupProfile(devicetable.Normalize(c.Ceiling.Architecture) + "a")
	return p, err == nil
}

func (c CostConfig) target() (devicetable.Target, bool) {
	if dev := strings.ToLower(strings.TrimSpace(c.Device)); strings.HasPrefix(dev, "sm_") {
		return devicetable.LookupTarget(dev)
	}
	for _, name := range []string{c.Device, c.Ceiling.Device} {
		if name == "" {
			continue
		}
		if p, err := devicetable.LookupProfile(name); err == nil {
			return devicetable.LookupTarget(p.Target)
		}
	}
	if arch := strings.ToLower(strings.TrimSpace(c.Ceiling.Architecture)); strings.HasPrefix(arch, "sm_") {
		if t, ok := devicetable.LookupTarget(arch); ok {
			return t, true
		}
	}
	if p, ok := c.profile(); ok {
		return devicetable.LookupTarget(p.Target)
	}
	return devicetable.Target{}, false
}

// supports reports whether the target c describes has feature, as probed
// with ptxas and recorded in [cudadevicetable]. A target that was never
// probed for feature is an error, not a no.
func (c CostConfig) supports(feature string) (bool, error) {
	target := c.deviceName()
	if t, ok := c.target(); ok {
		target = t.Target
	}
	a := devicetable.Ask(target, feature)
	if !a.Measured {
		return false, fmt.Errorf("cudalower: target %s was never probed for %s", target, feature)
	}
	return a.Supported, nil
}

func (c CostConfig) norm() (CostConfig, error) {
	if c.Residency == "" {
		c.Residency = diag.DeviceResident
	}
	if c.Ceiling.PeakMemoryGBps <= 0 {
		dev := strings.TrimSpace(c.Device)
		if dev == "" {
			return c, errors.New("cudalower: cost config names no device or ceiling")
		}
		ceil, err := diag.LookupDeviceCeiling(dev, c.Residency)
		if err != nil {
			ceil, err = diag.LookupCeiling(dev, c.Residency)
			if err != nil {
				return c, err
			}
		}
		c.Ceiling = ceil
	}
	if c.TensorTFLOPS <= 0 {
		// Only the device's own tensor peak: the FP32 peak, or another
		// architecture's tensor peak, would misprice a tensor kernel by up
		// to an order of magnitude.
		if peak, _, err := diag.NewModelWithCeiling(c.Ceiling).PeakTFLOPSFor(diag.BF16Tensor); err == nil {
			c.TensorTFLOPS = peak
		}
	}
	if c.LocalityWriteFraction < 0 || c.LocalityWriteFraction > 1 || math.IsNaN(c.LocalityWriteFraction) {
		return c, errors.New("cudalower: locality write fraction is outside [0, 1]")
	}
	if c.SMs <= 0 || c.Locality != nil && c.LocalityDomains == nil {
		if p, ok := c.profile(); ok {
			if c.SMs <= 0 {
				c.SMs = int(p.SMs.Value)
			}
			if c.LocalityDomains == nil && p.LocalityDomains != nil {
				c.LocalityDomains = p.LocalityDomains.Domains
			}
		}
	}
	if c.LaunchNs <= 0 {
		c.LaunchNs = launchNsDefault.Value
		c.launchAssumed = true
	}
	if c.L2GBps < 0 {
		return c, fmt.Errorf("cudalower: negative L2 rate %g GB/s", c.L2GBps)
	}
	if c.Replay && (c.L2Bytes == 0 || c.L2GBps == 0) {
		return c, errors.New("cudalower: cost config prices a replayed plan without an L2 capacity and rate")
	}
	return c, nil
}

// CompileWithCost lowers e to a [Plan] and selects the hardware-optimal
// schedule for each kernel step under cfg.
func CompileWithCost(e *egraph.Expr, name string, out DType, cfg CostConfig) (*Plan, error) {
	cfg, err := cfg.norm()
	if err != nil {
		return nil, fmt.Errorf("compile with cost %s: %w", name, err)
	}
	plan, err := Compile(e, name, out)
	if err != nil {
		return nil, err
	}
	if err := plan.SelectSchedules(cfg); err != nil {
		return nil, fmt.Errorf("compile with cost %s: %w", name, err)
	}
	return plan, nil
}

func (c CostConfig) isBlackwell() bool {
	arch := strings.ToLower(strings.TrimSpace(c.Ceiling.Architecture))
	dev := strings.ToLower(strings.TrimSpace(c.Device + " " + c.Ceiling.Device))
	for _, s := range []string{arch, dev} {
		if strings.HasPrefix(s, "sm_100") ||
			strings.HasPrefix(s, "sm_103") ||
			strings.HasPrefix(s, "sm_110") ||
			strings.HasPrefix(s, "sm_120") ||
			strings.HasPrefix(s, "sm_121") {
			return true
		}
	}
	return strings.Contains(dev, "gb10") ||
		strings.Contains(dev, "b200") ||
		strings.Contains(dev, "b100") ||
		strings.Contains(dev, "b300") ||
		strings.Contains(dev, "thor")
}

// SelectSchedules updates each kernel in p to the optimal schedule under cfg:
//   - SkinnyGEMM takes cfg's SM count if it has none, and enables register
//     Prefetch when M <= 8 and weight bytes fit the register-prefetch window
//     (and BlackwellFP4 when targeting Blackwell with WeightNVFP4);
//   - TileGEMM enables BlackwellFP4 (with GroupM = 8 when M >= 64) when
//     targeting Blackwell with WeightNVFP4, or WGMMA, Swizzle128B, and
//     GroupM = 8 when the target supports wgmma, M >= 64, and K is a
//     multiple of 64;
//   - RowKernel enables Cluster when the target supports thread-block clusters
//     and CanCluster holds;
//   - PagedAttention enables Swizzle, TableAhead = Stages - 1, and
//     DeviceSplits (or ClusterCombine when splits are a multiple of 8).
//
// It is an error if a choice depends on a feature the target cfg describes
// was never probed for: an unprobed target is not an unsupported one.
func (p *Plan) SelectSchedules(cfg CostConfig) error {
	cfg, err := cfg.norm()
	if err != nil {
		return err
	}
	blackwell := cfg.isBlackwell()
	if p.SMs == 0 {
		p.SMs = cfg.SMs
	}
	for i := range p.Kernels {
		k := &p.Kernels[i]
		switch {
		case k.GEMM != nil:
			if k.GEMM.SMs == 0 {
				k.GEMM.SMs = cfg.SMs
			}
			g := *k.GEMM
			normed, err := g.norm()
			if err != nil {
				return err
			}
			if blackwell && normed.Weight == WeightNVFP4 {
				g.BlackwellFP4 = true
			}
			wBytes := weightFormatBytes(normed.Weight, normed.N, normed.K)
			if k.M <= 8 && wBytes <= maxPrefetchWeightBytes {
				steps := normed.K / (32 * normed.Weight.chunk())
				perWarp := (steps/normed.SplitK + normed.Warps - 1) / normed.Warps
				g.Prefetch = min(4, max(2, perWarp))
			}
			if _, err := g.norm(); err == nil {
				*k.GEMM = g
			}
		case k.Tile != nil:
			t := *k.Tile
			if blackwell && t.Weight == WeightNVFP4 {
				cand := t
				cand.WGMMA = false
				cand.Swizzle128B = false
				cand.BlackwellFP4 = true
				if k.M >= 64 {
					cand.GroupM = 8
				}
				if _, err := cand.norm(); err == nil {
					*k.Tile = cand
				}
			} else if k.M >= 64 && t.K >= 64 && t.K%64 == 0 && t.Weight != WeightBF16HiLo {
				wgmma, err := cfg.supports("wgmma")
				if err != nil {
					return fmt.Errorf("select schedule %s: %w", t.Name, err)
				}
				if wgmma {
					cand := t
					cand.BM = 128
					if cand.N%128 == 0 && (!cand.GLU || (cand.N/2)%64 == 0) {
						cand.BN = 128
					} else {
						cand.BN = 64
					}
					cand.WGMMA = true
					cand.Swizzle128B = true
					cand.GroupM = 8
					if _, err := cand.norm(); err == nil {
						*k.Tile = cand
					}
				}
			}
		case k.Row != nil:
			if k.Row.CanCluster() {
				cluster, err := cfg.supports("cluster")
				if err != nil {
					return fmt.Errorf("select schedule %s: %w", k.Row.Name, err)
				}
				if cluster {
					k.Row.Cluster = true
				}
			}
		case k.Attention != nil:
			a := *k.Attention
			a.Swizzle = true
			if cfg.isHopper() && a.Q == E4M3 && a.Hkv > 0 && (a.Hq/a.Hkv)*max(a.QLen, 1) >= 16 && a.KVHeadsPerBlock <= 1 {
				a.WGMMA = true
				a.QKFP8 = true
			}
			normed, _, err := a.norm()
			if err != nil {
				return err
			}
			a.Stages = normed.Stages
			a.TableAhead = max(1, a.Stages-1)
			maxKeys := k.MaxKeys
			if cfg.MaxKeys > 0 {
				maxKeys = cfg.MaxKeys
				k.MaxKeys = maxKeys
			}
			if maxKeys <= 0 {
				if a.Window > 0 {
					maxKeys = a.Window + max(a.QLen, 1) - 1
				} else {
					maxKeys = 1024
				}
			}
			chunk := a.Chunk
			if chunk == 0 {
				chunk = 256
			}
			splits := (maxKeys + chunk - 1) / chunk
			if splits >= ClusterSize && splits%ClusterSize == 0 {
				a.ClusterCombine = true
			} else {
				a.DeviceSplits = true
			}
			if normed, _, err := a.norm(); err == nil {
				*k.Attention = normed
				wsBytes := max(normed.WorkspaceBytes(max(k.Batch, 1), maxKeys), 64)
				if len(k.Args) > 0 {
					wsName := k.Args[len(k.Args)-1]
					for j := range p.Temps {
						if p.Temps[j].Name == wsName {
							p.Temps[j].Shape = []int{wsBytes}
						}
					}
				}
			}
		}
	}
	return nil
}

// EstimateNs returns the analytical roofline execution time estimate of p in
// nanoseconds:
//
//	Σ_step (max(bytes / BW, FLOPs / TFLOPS) + LaunchNs)
//
// BW is the device's memory bandwidth unless cfg prices a replayed plan
// whose bytes fit in L2; see [Plan.EstimateKernels], which says for each
// step which it was.
//
// It is an error if cfg does not resolve to a ceiling, or if a step does
// FLOPs at a precision cfg has no peak for.
func (p *Plan) EstimateNs(cfg CostConfig) (float64, error) {
	ks, err := p.EstimateKernels(cfg)
	if err != nil {
		return 0, err
	}
	var totalNs float64
	for _, k := range ks {
		totalNs += k.Ns
	}
	return totalNs, nil
}

// The memory levels a kernel's bytes are priced at.
const (
	LevelDRAM = "dram" // at the device's memory bandwidth
	LevelL2   = "l2"   // at CostConfig.L2GBps
)

// A KernelEstimate is the estimate of one kernel of a plan.
type KernelEstimate struct {
	Ns    float64 // estimated time, launch included
	Bytes uint64  // bytes the kernel touches
	FLOPs uint64

	// Level is the memory level the bytes were priced at, and Reason
	// says why.
	Level  string
	Reason string

	// Constants are the [CostConstant] values the estimate used, each
	// with its basis.
	Constants []CostConstant
}

// EstimateKernels returns the estimate of each kernel of p, in order. Their
// times sum to [Plan.EstimateNs].
//
// Bytes are priced at the L2 rate only when cfg sets Replay and the bytes
// of every kernel of the plan together fit in cfg.L2Bytes. The plan does
// not say which buffers its kernels share, so the sum of their bytes is
// the most one pass can put between two uses of a buffer; a plan over the
// capacity is priced at the memory bandwidth throughout, though part of
// it may stay resident.
func (p *Plan) EstimateKernels(cfg CostConfig) ([]KernelEstimate, error) {
	normed, err := cfg.norm()
	if err != nil {
		return nil, fmt.Errorf("estimate %s: %w", p.Name, err)
	}
	var pass uint64
	for _, k := range p.Kernels {
		bytes, _ := k.Workload(normed)
		pass += bytes
	}
	capacity := normed.L2Bytes
	if p := normed.Locality; p != nil && (p.Mode == DieLocal || p.Mode == CrossDie) && len(normed.LocalityDomains) >= 2 {
		for _, d := range normed.LocalityDomains {
			if d.Domain == p.MemoryDomain && d.L2Bytes > 0 {
				capacity = min(capacity, d.L2Bytes)
				break
			}
		}
	}
	level, reason := LevelDRAM, "not priced as a replayed plan"
	switch {
	case !normed.Replay && normed.L2Bytes == 0 && normed.L2GBps == 0:
		reason = "no L2 capacity and rate configured"
	case !normed.Replay:
	case pass > capacity:
		reason = fmt.Sprintf("a pass touches %d bytes, over the L2 capacity of %d", pass, capacity)
	default:
		level, reason = LevelL2, fmt.Sprintf("a pass touches %d bytes, within the L2 capacity of %d", pass, capacity)
	}
	out := make([]KernelEstimate, 0, len(p.Kernels))
	for _, k := range p.Kernels {
		e := KernelEstimate{Level: level, Reason: reason}
		e.Bytes, e.FLOPs = k.Workload(normed)
		if e.Ns, e.Constants, err = k.estimate(normed, level); err != nil {
			return nil, fmt.Errorf("estimate %s: %w", p.Name, err)
		}
		out = append(out, e)
	}
	return out, nil
}

func (k PlanKernel) estimateStepNs(cfg CostConfig, level string) (float64, error) {
	ns, _, err := k.estimate(cfg, level)
	return ns, err
}

// estimate returns k's time under cfg with its bytes priced at level, and
// the cost constants it used.
func (k PlanKernel) estimate(cfg CostConfig, level string) (float64, []CostConstant, error) {
	bytes, flops := k.Workload(cfg)
	bw := cfg.Ceiling.PeakMemoryGBps
	tflops := cfg.Ceiling.PeakTFLOPS
	peak := "FP32"
	// The constants scaling bw and tflops, kept apart: bytes served by
	// L2 drop the bandwidth factors.
	var bwUsed, used []CostConstant
	scale := func(v *float64, c CostConstant) {
		*v *= c.Value
		if v == &bw {
			bwUsed = append(bwUsed, c)
		} else {
			used = append(used, c)
		}
	}
	switch {
	case k.GEMM != nil:
		if k.GEMM.Prefetch > 0 {
			scale(&bw, gemmPrefetchBW)
		}
		if k.GEMM.BlackwellFP4 {
			scale(&bw, gemmFP4BW)
		}
	case k.Tile != nil:
		tflops, peak = cfg.TensorTFLOPS, "tensor"
		if !k.Tile.WGMMA && !k.Tile.BlackwellFP4 {
			scale(&tflops, tileNoWGMMATensor)
		}
		if k.Tile.Swizzle128B || k.Tile.BlackwellFP4 {
			scale(&bw, tileSwizzleBW)
		}
		if k.Tile.GroupM > 1 {
			scale(&bw, tileGroupMBW)
		}
	case k.Row != nil:
		if k.Row.Cluster {
			scale(&bw, rowClusterBW)
		}
	case k.Attention != nil:
		tflops, peak = cfg.TensorTFLOPS, "tensor"
		if k.Attention.WGMMA {
			scale(&tflops, attnWGMMATensor)
		}
		if k.Attention.Swizzle {
			scale(&bw, attnSwizzleBW)
		}
		if k.Attention.TableAhead >= 2 {
			scale(&bw, attnTableAheadBW)
		}
	}
	if level == LevelL2 {
		// The schedule factors above describe how well a kernel uses
		// the memory bandwidth; none was fitted to bytes served by L2.
		bw, bwUsed = cfg.L2GBps, nil
	}
	bw, tflops = localityRates(cfg, level, bw, tflops)
	used = append(bwUsed, used...)
	if cfg.launchAssumed {
		used = append(used, launchNsDefault)
	}
	if bw <= 0 {
		return 0, nil, fmt.Errorf("cudalower: no memory bandwidth for %s", cfg.deviceName())
	}
	memNs := float64(bytes) / bw
	if flops == 0 {
		return memNs + cfg.LaunchNs, used, nil
	}
	if tflops <= 0 {
		return 0, nil, fmt.Errorf("cudalower: no %s peak for %s; set CostConfig.TensorTFLOPS or a ceiling that has one", peak, cfg.deviceName())
	}
	compNs := float64(flops) / (tflops * 1000.0)
	return max(memNs, compNs) + cfg.LaunchNs, used, nil
}

// deviceName names the device c describes, for errors.
func (c CostConfig) deviceName() string {
	for _, s := range []string{c.Device, c.Ceiling.Device, c.Ceiling.Architecture} {
		if s != "" {
			return s
		}
	}
	return "the configured ceiling"
}

// Workload returns the estimated DRAM traffic in bytes and floating-point
// operations for a single [PlanKernel] launch.
func (k PlanKernel) Workload(cfg CostConfig) (bytes, flops uint64) {
	switch {
	case k.GEMM != nil:
		g := k.GEMM
		m := max(k.M, 1)
		wBytes := weightFormatBytes(g.Weight, g.N, g.K)
		xBytes := uint64(m * g.K * 2)
		var extraBytes uint64
		for _, e := range g.Extras {
			elems := g.N
			switch e.Broadcast {
			case PerRow:
				elems = m
			case Full:
				elems = m * g.N
			}
			extraBytes += uint64(elems * e.DType.Bits() / 8)
		}
		outBytes := uint64(m * g.N * g.Out.Bits() / 8)
		bytes = wBytes + xBytes + extraBytes + outBytes
		flops = uint64(2*m*g.N*g.K + m*g.N*max(len(g.Extras)*2, 1))
		return bytes, flops

	case k.MMA != nil:
		g := k.MMA
		m := max(k.M, 1)
		nout := g.N
		if g.GLU {
			nout = g.N / 2
		}
		bytes = weightFormatBytes(WeightBF16, g.N, g.K) + uint64(m*g.K*2+m*nout*g.Out.Bits()/8)
		for _, e := range g.Extras {
			elems := nout
			switch e.Broadcast {
			case PerRow:
				elems = m
			case Full:
				elems = m * nout
			}
			bytes += uint64(elems * e.DType.Bits() / 8)
		}
		flops = uint64(2*m*g.N*g.K + m*nout*max(len(g.Extras)*2, 1))
		return bytes, flops

	case k.Tile != nil:
		t := k.Tile
		m := max(k.M, 1)
		experts := max(k.Experts, 1)
		nout := t.N
		if t.GLU {
			nout = t.N / 2
		}
		wBytes := uint64(experts) * weightFormatBytes(t.Weight, t.N, t.K)
		xElemBytes := 2
		if t.Weight == WeightE4M3 {
			xElemBytes = 1
		}
		xBytes := uint64(m * t.K * xElemBytes)
		if t.Gather {
			xBytes += uint64(m * 4)
		}
		if t.Grouped {
			xBytes += uint64((experts + 1) * 4)
		}
		var extraBytes uint64
		for _, e := range t.Extras {
			elems := nout
			switch e.Broadcast {
			case PerRow:
				elems = m
			case Full:
				elems = m * nout
			}
			extraBytes += uint64(elems * e.DType.Bits() / 8)
		}
		outBytes := uint64(m * nout * t.Out.Bits() / 8)
		if t.SumSq {
			outBytes += uint64(m * (nout / 32) * 4)
		}
		bytes = wBytes + xBytes + extraBytes + outBytes
		epiFlops := 2
		if t.GLU {
			epiFlops += 4
		}
		if t.SumSq {
			epiFlops += 2
		}
		flops = uint64(2*m*t.N*t.K + m*nout*epiFlops)
		return bytes, flops

	case k.Row != nil:
		r := k.Row
		rows := max(k.Rows, 1)
		for _, in := range r.Inputs {
			elems := rows * r.D
			switch in.Kind {
			case ColVector:
				elems = r.D
			case RowScalar:
				elems = max(rows/in.group(), 1)
			case Scalar:
				elems = 1
			}
			bytes += uint64(elems * in.DType.Bits() / 8)
		}
		for _, o := range r.Outputs {
			bytes += uint64(rows * r.D * o.DType.Bits() / 8)
		}
		flops = uint64(rows * r.D * max(len(r.Values)*2, 2))
		return bytes, flops

	case k.Attention != nil:
		a := k.Attention
		batch := max(k.Batch, 1)
		qlen := max(a.QLen, 1)
		tokens := batch * qlen
		maxKeys := k.MaxKeys
		if cfg.MaxKeys > 0 {
			maxKeys = cfg.MaxKeys
		}
		if maxKeys <= 0 {
			if a.Window > 0 {
				maxKeys = a.Window + qlen - 1
			} else {
				maxKeys = 1024
			}
		}
		qBytes := uint64(tokens * a.Hq * HeadDim * a.Q.Bits() / 8)
		kvBytes := uint64(batch * maxKeys * a.Hkv * HeadDim * 2)
		var gateBytes uint64
		if a.Gate {
			gateBytes = uint64(tokens * a.Hq * HeadDim * 2)
		}
		outBytes := uint64(tokens * a.Hq * HeadDim * a.Out.Bits() / 8)
		var wsBytes uint64
		if a.Splits(maxKeys) > 1 {
			wsBytes = uint64(a.WorkspaceBytes(batch, maxKeys))
		}
		bytes = qBytes + kvBytes + gateBytes + outBytes + wsBytes
		flops = uint64(tokens * a.Hq * maxKeys * 4 * HeadDim)
		if a.Gate {
			flops += uint64(tokens * a.Hq * HeadDim * 6)
		}
		return bytes, flops

	case k.TopK != nil:
		tk := k.TopK
		rows := max(k.Rows, 1)
		bytes = uint64(rows*tk.D*tk.X.Bits()/8 + rows*tk.K*8)
		if tk.Bias != 0 {
			bytes += uint64(tk.D * tk.Bias.Bits() / 8)
		}
		flops = uint64(rows * tk.D * 4)
		return bytes, flops

	case k.Align != nil:
		al := k.Align
		tokens := max(k.Rows, 1)
		routes := tokens * al.K
		bytes = uint64(routes*12 + (al.Local+1)*4)
		flops = uint64(routes * max(al.Local, 1))
		return bytes, flops

	case k.ExpertSum != nil:
		es := k.ExpertSum
		tokens := max(k.Rows, 1)
		routes := tokens * es.K
		yBytes := uint64(routes * es.Width * es.Y.Bits() / 8)
		var ssBytes uint64
		if !es.PreNormed {
			ssBytes = uint64(routes * (es.Width / 32) * 4)
		}
		metaBytes := uint64(routes * 8)
		outBytes := uint64(tokens * es.Width * es.Out.Bits() / 8)
		bytes = yBytes + ssBytes + metaBytes + outBytes
		flops = uint64(routes * es.Width * 3)
		return bytes, flops
	}
	return 0, 0
}

func weightFormatBytes(f WeightFormat, n, k int) uint64 {
	switch f {
	case WeightBF16:
		return uint64(n * k * 2)
	case WeightBF16HiLo:
		return uint64(n * k * 4)
	case WeightNVFP4:
		return uint64(n*k/2 + n*k/16 + 4)
	case WeightE4M3:
		return uint64(n * k)
	}
	return uint64(n * k * 2)
}

// LocalityMode describes where computation and its working set reside.
type LocalityMode string

const (
	Interleaved      LocalityMode = ""
	DieLocal         LocalityMode = "die-local"
	CrossDie         LocalityMode = "cross-die"
	SingleDieCompute LocalityMode = "single-die-compute"
)

// LocalityPlacement names the execution and allocation domains when bound.
type LocalityPlacement struct {
	Mode          LocalityMode
	ComputeDomain int
	MemoryDomain  int
}

// LocalityWorkload describes the working set and whether it is reused.
// MaxLocalBytes can lower the measured per-domain L2 capacity to enforce
// a workload's independently measured crossover. Zero uses the domain's L2 capacity.
type LocalityWorkload struct {
	WorkingSetBytes uint64
	MaxLocalBytes   uint64
	Reused          bool
	SMCollective    bool
}

// PlanLocalityPlacement selects a placement using measured domain capacity.
// DieLocal means that callers bind compute and use a warmed allocation pool.
func PlanLocalityPlacement(domains []devicetable.LocalityProfile, work LocalityWorkload) LocalityPlacement {
	if len(domains) < 2 {
		return LocalityPlacement{}
	}
	var chosen *devicetable.LocalityProfile
	for i := range domains {
		d := &domains[i]
		limit := d.L2Bytes
		if work.MaxLocalBytes > 0 {
			limit = min(limit, work.MaxLocalBytes)
		}
		if d.SMs <= 0 || (!work.SMCollective && (!work.Reused || work.WorkingSetBytes == 0 || work.WorkingSetBytes > limit)) {
			continue
		}
		if chosen == nil || d.SMs > chosen.SMs || d.SMs == chosen.SMs && d.Domain < chosen.Domain {
			chosen = d
		}
	}
	if chosen == nil {
		return LocalityPlacement{}
	}
	if work.SMCollective {
		return LocalityPlacement{Mode: SingleDieCompute, ComputeDomain: chosen.Domain}
	}
	return LocalityPlacement{Mode: DieLocal, ComputeDomain: chosen.Domain, MemoryDomain: chosen.Domain}
}

func localityRates(cfg CostConfig, level string, bw, compute float64) (float64, float64) {
	p := cfg.Locality
	domains := cfg.LocalityDomains
	if len(domains) < 2 || p == nil {
		return bw, compute
	}
	var smTotal, smBound int
	var near, far float64
	var measured int
	w := cfg.LocalityWriteFraction
	interleaved := p.Mode == Interleaved || p.Mode == SingleDieCompute
	for _, d := range domains {
		smTotal += d.SMs
		if d.Domain == p.ComputeDomain {
			smBound = d.SMs
		}
		if !interleaved && d.Domain != p.MemoryDomain {
			continue
		}
		l := d.HBM
		if level == LevelL2 {
			l = d.L2
		}
		if (w == 1 || l.NearReadNs > 0 && l.FarReadNs > 0) && (w == 0 || l.NearWriteNs > 0 && l.FarWriteNs > 0) {
			near += (1-w)*l.NearReadNs + w*l.NearWriteNs
			far += (1-w)*l.FarReadNs + w*l.FarWriteNs
			measured++
		}
	}
	if level != LevelL2 {
		var domain *int
		if !interleaved {
			domain = &p.MemoryDomain
		}
		if rate := devicetable.LocalityHBMBandwidth(domains, domain, w); rate > 0 {
			bw = min(bw, rate)
		}
	}
	if near > 0 && far > near {
		if interleaved && level == LevelL2 && measured == len(domains) {
			// Evenly distributed data has one local share among the domains.
			bw *= near / (near + (far-near)*float64(len(domains)-1)/float64(len(domains)))
		} else if !interleaved && p.ComputeDomain != p.MemoryDomain {
			bw *= near / far
		}
	}
	if p.Mode != Interleaved && smBound > 0 && smTotal > smBound && (cfg.SMs == 0 || cfg.SMs == smTotal) {
		compute *= float64(smBound) / float64(smTotal)
	}
	return bw, compute
}
