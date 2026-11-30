package contract

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/launchcheck"
)

// Clause identifies a formal verification obligation for a kernel launch.
type Clause string

const (
	// ClauseNoOOB requires all global, shared, and tensor_view accesses to stay
	// within tensor bounds or use explicit hardware padding.
	ClauseNoOOB Clause = "no_oob"

	// ClauseTMA16BAligned requires TMA tensor base addresses, leading
	// dimensions, and outer strides to be 16-byte aligned.
	ClauseTMA16BAligned Clause = "tma_16b_aligned"

	// ClauseDisjointWrites requires distinct (block, thread) outputs not to
	// alias the same memory location.
	ClauseDisjointWrites Clause = "disjoint_writes"

	// ClauseWritesAllElems requires the launch grid and tile partitioning to
	// cover every element of each output tensor, enabling zero-memset erasure.
	ClauseWritesAllElems Clause = "writes_all_elems"

	// ClauseUniformBarriers requires block and cluster barriers to execute
	// uniformly without thread-divergent control flow.
	ClauseUniformBarriers Clause = "uniform_barriers"

	// ClauseTMEMLifecycle requires Blackwell tcgen05 TMEM column allocations
	// to stay within 32..512 columns (multiple of 32) and satisfy _cg2 cluster
	// pairing when enabled.
	ClauseTMEMLifecycle Clause = "tmem_lifecycle"

	// ClausePDLDepSafety requires programmatic dependent launch operations
	// (gdc_wait_tko / gdc_launch_dependents_tko) to enforce wait-before-use and
	// launch-after-write ordering.
	ClausePDLDepSafety Clause = "pdl_dep_safety"
)

var allClauses = []Clause{
	ClauseNoOOB,
	ClauseTMA16BAligned,
	ClauseDisjointWrites,
	ClauseWritesAllElems,
	ClauseUniformBarriers,
	ClauseTMEMLifecycle,
	ClausePDLDepSafety,
}

// AllClauses returns all defined verification clauses in canonical order.
func AllClauses() []Clause {
	return slices.Clone(allClauses)
}

// Valid reports whether c is a recognized verification clause.
func (c Clause) Valid() bool {
	return slices.Contains(allClauses, c)
}

// String returns the canonical string name of c.
func (c Clause) String() string {
	return string(c)
}

// TensorRole describes how a kernel accesses a tensor parameter.
type TensorRole string

const (
	RoleInput  TensorRole = "input"
	RoleOutput TensorRole = "output"
	RoleInOut  TensorRole = "inout"
	RoleScale  TensorRole = "scale"
)

// IsOutput reports whether r writes to the tensor.
func (r TensorRole) IsOutput() bool {
	return r == RoleOutput || r == RoleInOut
}

// Dim3 represents a 3D CUDA grid, block, or cluster dimension.
type Dim3 struct {
	X uint32 `json:"x"`
	Y uint32 `json:"y"`
	Z uint32 `json:"z"`
}

// IsZero reports whether all components are zero.
func (d Dim3) IsZero() bool {
	return d.X == 0 && d.Y == 0 && d.Z == 0
}

// IsPositive reports whether every component is strictly positive.
func (d Dim3) IsPositive() bool {
	return d.X > 0 && d.Y > 0 && d.Z > 0
}

// Total returns the product X * Y * Z.
func (d Dim3) Total() uint64 {
	return uint64(d.X) * uint64(d.Y) * uint64(d.Z)
}

// String formats d as "(X,Y,Z)".
func (d Dim3) String() string {
	return fmt.Sprintf("(%d,%d,%d)", d.X, d.Y, d.Z)
}

// DimBounds constrains a 3D launch dimension. A zero Max component means
// unbounded on that axis; a zero Min component defaults to 1.
type DimBounds struct {
	Min Dim3 `json:"min"`
	Max Dim3 `json:"max"`
}

// Validate checks that Min does not exceed Max on any bounded axis.
func (b DimBounds) Validate(name string) error {
	if b.Max.X > 0 && b.Min.X > b.Max.X {
		return fmt.Errorf("%s.x min %d exceeds max %d", name, b.Min.X, b.Max.X)
	}
	if b.Max.Y > 0 && b.Min.Y > b.Max.Y {
		return fmt.Errorf("%s.y min %d exceeds max %d", name, b.Min.Y, b.Max.Y)
	}
	if b.Max.Z > 0 && b.Min.Z > b.Max.Z {
		return fmt.Errorf("%s.z min %d exceeds max %d", name, b.Min.Z, b.Max.Z)
	}
	return nil
}

// Contains reports an error if d is not strictly positive or falls outside b.
func (b DimBounds) Contains(name string, d Dim3) error {
	if !d.IsPositive() {
		return fmt.Errorf("%s %s must have strictly positive dimensions", name, d)
	}
	checkAxis := func(axis string, v, minV, maxV uint32) error {
		if minV > 0 && v < minV {
			return fmt.Errorf("%s.%s=%d is below contract min %d", name, axis, v, minV)
		}
		if maxV > 0 && v > maxV {
			return fmt.Errorf("%s.%s=%d exceeds contract max %d", name, axis, v, maxV)
		}
		return nil
	}
	if err := checkAxis("x", d.X, b.Min.X, b.Max.X); err != nil {
		return err
	}
	if err := checkAxis("y", d.Y, b.Min.Y, b.Max.Y); err != nil {
		return err
	}
	if err := checkAxis("z", d.Z, b.Min.Z, b.Max.Z); err != nil {
		return err
	}
	return nil
}

// TensorDesc declares the layout and TMA properties of a kernel tensor.
type TensorDesc struct {
	Name      string     `json:"name"`
	Role      TensorRole `json:"role,omitempty"`
	Shape     []int64    `json:"shape"`
	Strides   []int64    `json:"strides"`
	TileShape []int64    `json:"tile_shape,omitempty"`
	ElemBytes int        `json:"elem_bytes"`
	TMA       bool       `json:"tma,omitempty"`
}

// Validate checks that t is well-formed.
func (t TensorDesc) Validate() error {
	if strings.TrimSpace(t.Name) == "" {
		return errors.New("tensor name is empty")
	}
	if t.ElemBytes <= 0 {
		return fmt.Errorf("tensor %q elem_bytes=%d must be positive", t.Name, t.ElemBytes)
	}
	if len(t.Shape) == 0 {
		return fmt.Errorf("tensor %q shape is empty", t.Name)
	}
	if len(t.Strides) != len(t.Shape) {
		return fmt.Errorf("tensor %q strides rank %d != shape rank %d", t.Name, len(t.Strides), len(t.Shape))
	}
	if len(t.TileShape) > 0 && len(t.TileShape) != len(t.Shape) {
		return fmt.Errorf("tensor %q tile_shape rank %d != shape rank %d", t.Name, len(t.TileShape), len(t.Shape))
	}
	for i, dim := range t.Shape {
		if dim <= 0 {
			return fmt.Errorf("tensor %q shape[%d]=%d must be positive", t.Name, i, dim)
		}
	}
	for i, st := range t.Strides {
		if st <= 0 {
			return fmt.Errorf("tensor %q strides[%d]=%d must be positive", t.Name, i, st)
		}
	}
	for i, td := range t.TileShape {
		if td <= 0 {
			return fmt.Errorf("tensor %q tile_shape[%d]=%d must be positive", t.Name, i, td)
		}
	}
	return nil
}

// LaunchContract declares the launch configuration, tensor layouts, and formal
// safety clauses for a single kernel entry point.
type LaunchContract struct {
	KernelName  string       `json:"kernel_name"`
	TargetArch  string       `json:"target_arch"`
	Grid        DimBounds    `json:"grid"`
	Block       DimBounds    `json:"block"`
	Cluster     DimBounds    `json:"cluster"`
	TMEMCols    int          `json:"tmem_cols,omitempty"`
	CTA2Group   bool         `json:"cta2_group,omitempty"`
	Tensors     []TensorDesc `json:"tensors"`
	Clauses     []Clause     `json:"clauses"`
	Assumptions []Assumption `json:"assumptions,omitempty"`
	Obligations []Obligation `json:"obligations,omitempty"`
}

// HasClause reports whether c requires cl.
func (c LaunchContract) HasClause(cl Clause) bool {
	return slices.Contains(c.Clauses, cl)
}

// Validate checks that c is structurally valid.
func (c LaunchContract) Validate() error {
	if strings.TrimSpace(c.KernelName) == "" {
		return errors.New("contract: kernel_name is required")
	}
	if strings.TrimSpace(c.TargetArch) == "" {
		return errors.New("contract: target_arch is required")
	}
	if err := c.Grid.Validate("grid"); err != nil {
		return fmt.Errorf("contract: %w", err)
	}
	for _, d := range [...]Dim3{c.Grid.Min, c.Grid.Max} {
		// A zero bound leaves this axis unconstrained, so it cannot
		// itself contradict the hardware limit.
		if err := launchcheck.Grid(uint64(max(d.X, 1)), uint64(max(d.Y, 1)), uint64(max(d.Z, 1))); err != nil {
			return fmt.Errorf("contract: %w", err)
		}
	}
	if err := c.Block.Validate("block"); err != nil {
		return fmt.Errorf("contract: %w", err)
	}
	if err := c.Cluster.Validate("cluster"); err != nil {
		return fmt.Errorf("contract: %w", err)
	}
	seenClauses := make(map[Clause]bool, len(c.Clauses))
	for _, cl := range c.Clauses {
		if !cl.Valid() {
			return fmt.Errorf("contract: unknown clause %q", cl)
		}
		if seenClauses[cl] {
			return fmt.Errorf("contract: duplicate clause %q", cl)
		}
		seenClauses[cl] = true
	}
	seenTensors := make(map[string]bool, len(c.Tensors))
	for _, td := range c.Tensors {
		if err := td.Validate(); err != nil {
			return fmt.Errorf("contract: %w", err)
		}
		if seenTensors[td.Name] {
			return fmt.Errorf("contract: duplicate tensor %q", td.Name)
		}
		seenTensors[td.Name] = true
	}
	return c.validateObligations()
}

// HostTensor describes a concrete runtime tensor argument passed at launch.
type HostTensor struct {
	Name      string
	BaseAddr  uintptr
	Shape     []int64
	Strides   []int64
	ElemBytes int
}

// HostLaunch describes a concrete host-side kernel launch to validate against
// a [LaunchContract].
type HostLaunch struct {
	KernelName string
	TargetArch string
	Grid       Dim3
	Block      Dim3
	Cluster    Dim3
	Tensors    []HostTensor
}

// CheckHostLaunch validates launch against c. It checks kernel identity, target
// architecture, positive grid/block/cluster bounds, 16-byte TMA alignment,
// Blackwell TMEM lifecycle constraints, and full-grid output coverage.
func CheckHostLaunch(c LaunchContract, launch HostLaunch) error {
	if err := c.Validate(); err != nil {
		return err
	}
	if launch.KernelName != "" && launch.KernelName != c.KernelName {
		return fmt.Errorf("host launch: kernel %q does not match contract %q", launch.KernelName, c.KernelName)
	}
	if launch.TargetArch != "" && launch.TargetArch != c.TargetArch {
		return fmt.Errorf("host launch: target arch %q does not match contract %q", launch.TargetArch, c.TargetArch)
	}
	if d := launch.Grid; d.IsPositive() {
		if err := launchcheck.Grid(uint64(d.X), uint64(d.Y), uint64(d.Z)); err != nil {
			return fmt.Errorf("contract: %w", err)
		}
	}
	if err := c.Grid.Contains("grid", launch.Grid); err != nil {
		return fmt.Errorf("host launch: %w", err)
	}
	for _, o := range c.Obligations {
		if o.CTAResidency != nil {
			xy := uint64(launch.Grid.X) * uint64(launch.Grid.Y)
			ctas := uint64(o.CTAResidency.CTAs)
			if ctas%xy != 0 || ctas/xy != uint64(launch.Grid.Z) {
				return fmt.Errorf("host launch: obligation %q requires a grid of %d CTAs, got %s", o.ID, ctas, launch.Grid)
			}
		}
	}

	if err := c.Block.Contains("block", launch.Block); err != nil {
		return fmt.Errorf("host launch: %w", err)
	}
	cluster := launch.Cluster
	if cluster.IsZero() {
		cluster = Dim3{X: 1, Y: 1, Z: 1}
	}
	if err := c.Cluster.Contains("cluster", cluster); err != nil {
		return fmt.Errorf("host launch: %w", err)
	}
	if c.HasClause(ClauseTMEMLifecycle) {
		if err := CheckTMEMConfig(c.TMEMCols, c.CTA2Group, cluster); err != nil {
			return fmt.Errorf("host launch: %w", err)
		}
	}

	byName := make(map[string]HostTensor, len(launch.Tensors))
	for _, ht := range launch.Tensors {
		if ht.Name == "" {
			return errors.New("host launch: tensor name is empty")
		}
		if _, dup := byName[ht.Name]; dup {
			return fmt.Errorf("host launch: duplicate tensor %q", ht.Name)
		}
		byName[ht.Name] = ht
	}

	for _, td := range c.Tensors {
		ht, ok := byName[td.Name]
		if !ok {
			return fmt.Errorf("host launch: missing tensor %q", td.Name)
		}
		if err := checkHostTensor(c, td, ht, launch.Grid); err != nil {
			return fmt.Errorf("host launch: %w", err)
		}
	}
	return nil
}

// CheckTMEMConfig validates Blackwell tcgen05 TMEM column allocation and _cg2
// cluster pairing requirements.
func CheckTMEMConfig(cols int, cta2Group bool, cluster Dim3) error {
	if cols < 32 || cols > 512 || cols%32 != 0 {
		return fmt.Errorf("%s: TMEM columns %d must be in 32..512 and a multiple of 32", ClauseTMEMLifecycle, cols)
	}
	if cta2Group {
		n := cluster.Total()
		if n < 2 || n%2 != 0 {
			return fmt.Errorf("%s: _cg2 requires an even cluster size >= 2, got %s (%d CTAs)", ClauseTMEMLifecycle, cluster, n)
		}
	}
	return nil
}

// CheckTMA16BAlignment validates 16-byte TMA alignment for a tensor's base
// address, leading dimension, tile leading dimension, and outer strides.
func CheckTMA16BAlignment(name string, baseAddr uintptr, shape, strides, tileShape []int64, elemBytes int) error {
	if elemBytes <= 0 {
		return fmt.Errorf("%s: tensor %q has non-positive elem_bytes %d", ClauseTMA16BAligned, name, elemBytes)
	}
	if baseAddr != 0 && baseAddr%16 != 0 {
		return fmt.Errorf("%s: tensor %q base address 0x%x is not 16-byte aligned", ClauseTMA16BAligned, name, baseAddr)
	}
	if len(shape) == 0 || len(strides) != len(shape) {
		return fmt.Errorf("%s: tensor %q has invalid shape/stride rank", ClauseTMA16BAligned, name)
	}

	// Identify the contiguous (unit-stride) dimension; fall back to innermost.
	leadDim := len(strides) - 1
	for i, s := range strides {
		if s == 1 {
			leadDim = i
			break
		}
	}

	leadBytes := shape[leadDim] * int64(elemBytes)
	if leadBytes < 16 || leadBytes%16 != 0 {
		return fmt.Errorf("%s: tensor %q leading dim[%d]=%d (%d bytes) is not 16-byte aligned",
			ClauseTMA16BAligned, name, leadDim, shape[leadDim], leadBytes)
	}

	if len(tileShape) == len(shape) {
		tileLeadBytes := tileShape[leadDim] * int64(elemBytes)
		if tileLeadBytes < 16 || tileLeadBytes%16 != 0 {
			return fmt.Errorf("%s: tensor %q tile leading dim[%d]=%d (%d bytes) is not 16-byte aligned",
				ClauseTMA16BAligned, name, leadDim, tileShape[leadDim], tileLeadBytes)
		}
	}

	for i, s := range strides {
		if i == leadDim {
			continue
		}
		strideBytes := s * int64(elemBytes)
		if strideBytes%16 != 0 {
			return fmt.Errorf("%s: tensor %q outer stride[%d]=%d (%d bytes) is not 16-byte aligned",
				ClauseTMA16BAligned, name, i, s, strideBytes)
		}
	}
	return nil
}

// CheckGridCoverage validates that grid covers every tile of an output tensor.
func CheckGridCoverage(name string, shape, tileShape []int64, grid Dim3) error {
	if len(tileShape) == 0 || len(tileShape) != len(shape) {
		return fmt.Errorf("%s: output tensor %q requires tile_shape matching shape rank %d", ClauseWritesAllElems, name, len(shape))
	}
	required := make([]uint64, len(shape))
	total := uint64(1)
	for i := range shape {
		if shape[i] <= 0 || tileShape[i] <= 0 {
			return fmt.Errorf("%s: output tensor %q has non-positive dim/tile at axis %d", ClauseWritesAllElems, name, i)
		}
		tiles := uint64((shape[i] + tileShape[i] - 1) / tileShape[i])
		required[i] = tiles
		total *= tiles
	}
	if grid.Total() < total {
		return fmt.Errorf("%s: output tensor %q requires %d tiles, but grid %s only launches %d blocks",
			ClauseWritesAllElems, name, total, grid, grid.Total())
	}
	if len(required) == 2 {
		r0, r1 := required[0], required[1]
		gx, gy := uint64(grid.X), uint64(grid.Y)
		xyOK := gx >= r0 && gy >= r1
		yxOK := gx >= r1 && gy >= r0
		linearOK := gx*gy >= r0*r1 && (gx == 1 || gy == 1)
		if !xyOK && !yxOK && !linearOK {
			return fmt.Errorf("%s: output tensor %q requires %dx%d tile grid, but launch grid is %s",
				ClauseWritesAllElems, name, r0, r1, grid)
		}
	}
	return nil
}

func checkHostTensor(c LaunchContract, td TensorDesc, ht HostTensor, grid Dim3) error {
	elemBytes := ht.ElemBytes
	if elemBytes == 0 {
		elemBytes = td.ElemBytes
	}
	if elemBytes != td.ElemBytes {
		return fmt.Errorf("tensor %q elem_bytes=%d does not match contract %d", td.Name, elemBytes, td.ElemBytes)
	}
	if len(ht.Shape) != len(td.Shape) {
		return fmt.Errorf("tensor %q shape rank %d does not match contract %d", td.Name, len(ht.Shape), len(td.Shape))
	}
	if len(ht.Strides) != len(td.Strides) {
		return fmt.Errorf("tensor %q strides rank %d does not match contract %d", td.Name, len(ht.Strides), len(td.Strides))
	}
	for i, d := range ht.Shape {
		if d <= 0 {
			return fmt.Errorf("tensor %q shape[%d]=%d must be positive", td.Name, i, d)
		}
	}
	for i, s := range ht.Strides {
		if s <= 0 {
			return fmt.Errorf("tensor %q strides[%d]=%d must be positive", td.Name, i, s)
		}
	}
	if td.TMA {
		if err := CheckTMA16BAlignment(td.Name, ht.BaseAddr, ht.Shape, ht.Strides, td.TileShape, elemBytes); err != nil {
			return err
		}
	}
	if c.HasClause(ClauseWritesAllElems) && td.Role.IsOutput() && len(td.TileShape) > 0 {
		if err := CheckGridCoverage(td.Name, ht.Shape, td.TileShape, grid); err != nil {
			return err
		}
	}
	return nil
}
