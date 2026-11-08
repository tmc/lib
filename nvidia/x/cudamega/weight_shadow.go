package cudamega

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
)

// WeightShadowConfig configures double-buffered weight shadowing (ping-pong
// W_serve[2]) for zero-stall live serving alongside concurrent in-kernel
// training updates.
type WeightShadowConfig struct {
	FuncPrefix  string
	TotalParams int
	ElemBytes   int
	Banks       int
}

// Validate checks that c has a valid C identifier FuncPrefix, positive
// TotalParams, ElemBytes in {2, 4}, and Banks == 2.
func (c WeightShadowConfig) Validate() error {
	if !isValidShadowCIdent(c.FuncPrefix) {
		return fmt.Errorf("cudamega: invalid FuncPrefix %q: must be a valid C identifier", c.FuncPrefix)
	}
	if c.TotalParams <= 0 {
		return fmt.Errorf("cudamega: TotalParams %d must be > 0", c.TotalParams)
	}
	if c.ElemBytes != 2 && c.ElemBytes != 4 {
		return fmt.Errorf("cudamega: ElemBytes %d must be 2 (BF16) or 4 (FP32)", c.ElemBytes)
	}
	if c.Banks != 2 {
		return fmt.Errorf("cudamega: Banks %d must be 2 for ping-pong double buffering", c.Banks)
	}
	return nil
}

// BankBytes returns the byte footprint of a single weight shadow bank
// (c.TotalParams * c.ElemBytes).
func (c WeightShadowConfig) BankBytes() int {
	return c.TotalParams * c.ElemBytes
}

// TotalShadowBytes returns the total byte footprint across all shadow banks
// (c.BankBytes() * c.Banks).
func (c WeightShadowConfig) TotalShadowBytes() int {
	return c.BankBytes() * c.Banks
}

func isValidShadowCIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		ch := s[i]
		isAlpha := (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_'
		isDigit := ch >= '0' && ch <= '9'
		if i == 0 {
			if !isAlpha {
				return false
			}
		} else if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

// WeightShadowRing is a host-side model and verifier for lock-free
// double-buffered weight publication between training SMs and serving SMs.
//
// Training steps write updated weights into StagingWriteBank() ((epoch + 1) & 1)
// and then atomically advance the publication epoch. Serving steps latch
// ActiveReadBank() (epoch & 1) and read a snapshot-consistent bank without
// blocking concurrent training writes into StagingWriteBank().
type WeightShadowRing struct {
	cfg     WeightShadowConfig
	writeMu sync.Mutex
	epoch   atomic.Uint32
	bankSeq [2]atomic.Uint32
	banks   [2][]uint32
}

// NewWeightShadowRing validates cfg and allocates a zero-initialized
// two-bank [WeightShadowRing].
func NewWeightShadowRing(cfg WeightShadowConfig) (*WeightShadowRing, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	r := &WeightShadowRing{
		cfg: cfg,
	}
	r.banks[0] = make([]uint32, cfg.TotalParams)
	r.banks[1] = make([]uint32, cfg.TotalParams)
	return r, nil
}

// Config returns the ring's validated [WeightShadowConfig].
func (r *WeightShadowRing) Config() WeightShadowConfig {
	return r.cfg
}

// Epoch returns the current published weight epoch.
func (r *WeightShadowRing) Epoch() uint32 {
	return r.epoch.Load()
}

// ActiveReadBank returns the currently published read bank index
// (int(epoch & 1)) used by serving SMs.
func (r *WeightShadowRing) ActiveReadBank() int {
	return int(r.epoch.Load() & 1)
}

// StagingWriteBank returns the staging write bank index
// (int((epoch + 1) & 1)) targeted by the next training step publication.
func (r *WeightShadowRing) StagingWriteBank() int {
	return int((r.epoch.Load() + 1) & 1)
}

// PublishStep writes weights into StagingWriteBank(), atomically increments
// the publication epoch, and returns the new epoch and newly active bank index.
func (r *WeightShadowRing) PublishStep(weights []float32) (newEpoch uint32, bank int, err error) {
	if r == nil {
		return 0, 0, errors.New("cudamega: nil WeightShadowRing")
	}
	if len(weights) != r.cfg.TotalParams {
		return 0, 0, fmt.Errorf("cudamega: weights length %d != TotalParams %d", len(weights), r.cfg.TotalParams)
	}
	for i, w := range weights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return 0, 0, fmt.Errorf("cudamega: weights[%d] is non-finite", i)
		}
	}

	r.writeMu.Lock()
	defer r.writeMu.Unlock()

	curEpoch := r.epoch.Load()
	writeBank := int((curEpoch + 1) & 1)
	dst := r.banks[writeBank]

	r.bankSeq[writeBank].Add(1) // mark staging bank write in progress (odd)
	for i, w := range weights {
		atomic.StoreUint32(&dst[i], math.Float32bits(w))
	}
	r.bankSeq[writeBank].Add(1) // mark staging bank write complete (even)

	newEpoch = r.epoch.Add(1)
	bank = int(newEpoch & 1)
	return newEpoch, bank, nil
}

// AcquireSnapshot latches the current ActiveReadBank() and returns a consistent
// snapshot of the weights from that bank without blocking concurrent training
// writes into StagingWriteBank().
func (r *WeightShadowRing) AcquireSnapshot() (epoch uint32, bank int, snapshot []float32) {
	snapshot = make([]float32, r.cfg.TotalParams)
	for {
		e := r.epoch.Load()
		b := int(e & 1)
		s1 := r.bankSeq[b].Load()
		if s1&1 != 0 {
			continue
		}
		src := r.banks[b]
		for i := range src {
			snapshot[i] = math.Float32frombits(atomic.LoadUint32(&src[i]))
		}
		s2 := r.bankSeq[b].Load()
		if s1 == s2 {
			return e, b, snapshot
		}
	}
}

// EmitWeightShadowSource validates cfg and emits a self-contained CUDA C++
// snippet defining device helpers for double-buffered weight bank selection
// and atomic epoch publication.
func EmitWeightShadowSource(cfg WeightShadowConfig) (string, error) {
	if err := cfg.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by github.com/tmc/lib/nvidia/x/cudamega. DO NOT EDIT.\n")
	fmt.Fprintf(&b, "// Double-buffered weight shadow helpers (%s): %d params/bank, %d banks (%d bytes total).\n",
		cfg.FuncPrefix, cfg.TotalParams, cfg.Banks, cfg.TotalShadowBytes())
	fmt.Fprintf(&b, "__device__ __forceinline__ uint32_t %s_acquire_read_bank(uint32_t* epoch_ptr) {\n", cfg.FuncPrefix)
	fmt.Fprintf(&b, "    return atomicAdd(epoch_ptr, 0u) & 1u;\n")
	fmt.Fprintf(&b, "}\n\n")
	fmt.Fprintf(&b, "__device__ __forceinline__ uint32_t %s_staging_write_bank(const uint32_t* epoch_ptr) {\n", cfg.FuncPrefix)
	fmt.Fprintf(&b, "    return (*epoch_ptr + 1u) & 1u;\n")
	fmt.Fprintf(&b, "}\n\n")
	fmt.Fprintf(&b, "__device__ __forceinline__ uint32_t %s_publish_epoch(uint32_t* epoch_ptr) {\n", cfg.FuncPrefix)
	fmt.Fprintf(&b, "    __threadfence();\n")
	fmt.Fprintf(&b, "    return atomicAdd(epoch_ptr, 1u) + 1u;\n")
	fmt.Fprintf(&b, "}\n\n")
	fmt.Fprintf(&b, "__device__ __forceinline__ const float* %s_select_bank_f32(const float* base_two_banks, uint32_t bank) {\n", cfg.FuncPrefix)
	fmt.Fprintf(&b, "    return base_two_banks + (size_t)bank * %d;\n", cfg.TotalParams)
	fmt.Fprintf(&b, "}\n")
	return b.String(), nil
}
