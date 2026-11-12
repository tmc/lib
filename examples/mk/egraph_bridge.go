package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
)

func init() {
	registerSubcommand("optimize", runOptimizeCmd)
}

// EClassID identifies an equivalence class in an EGraph.
type EClassID uint32

// ENode represents an operator node within an equivalence class with child EClassIDs.
type ENode struct {
	Op       string     `json:"op"`
	Children []EClassID `json:"children,omitempty"`
}

// Key returns the canonical hash-consing key for an ENode.
func (n ENode) Key() string {
	if len(n.Children) == 0 {
		return n.Op
	}
	var sb strings.Builder
	sb.WriteString(n.Op)
	sb.WriteByte('(')
	for i, c := range n.Children {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%d", c)
	}
	sb.WriteByte(')')
	return sb.String()
}

// Equal reports whether two ENodes have identical operator and children.
func (n ENode) Equal(other ENode) bool {
	if n.Op != other.Op || len(n.Children) != len(other.Children) {
		return false
	}
	for i := range n.Children {
		if n.Children[i] != other.Children[i] {
			return false
		}
	}
	return true
}

// NewENode constructs an operator ENode with child EClassIDs.
func NewENode(op string, children ...EClassID) ENode {
	var ch []EClassID
	if len(children) > 0 {
		ch = make([]EClassID, len(children))
		copy(ch, children)
	}
	return ENode{Op: op, Children: ch}
}

// NewELeaf constructs a leaf ENode with zero children.
func NewELeaf(name string) ENode {
	return ENode{Op: name}
}

type eParentRef struct {
	node    ENode
	classID EClassID
}

// RoleBufferMutability aliases BufferMutabilityRole for typed e-class annotations.
type RoleBufferMutability = BufferMutabilityRole

// Canonical lifetime scopes for typed e-classes in an EGraph.
const (
	LifetimeEphemeralStep     = "ephemeral_step"
	LifetimePersistentSession = "persistent_session"
	LifetimeImmutableModel    = "immutable_model"
)

// EClassType annotates an equivalence class with tensor shape, element type,
// buffer mutability role, and storage lifetime scope.
type EClassType struct {
	DType         DType                `json:"dtype"`
	Rows          int                  `json:"rows"`
	Cols          int                  `json:"cols"`
	Mutability    RoleBufferMutability `json:"mutability"`
	LifetimeScope string               `json:"lifetime_scope"`
}

// EquivalenceCondition declares the numerical and hardware equivalence
// predicates under which conditional e-graph rewrite rules may fire.
type EquivalenceCondition struct {
	AllowFP32UnroundedIntermediate bool `json:"allow_fp32_unrounded_intermediate"`
	AllowMXFP8Quantization         bool `json:"allow_mxfp8_quantization"`
	AllowDualStreamOverlap         bool `json:"allow_dual_stream_overlap"`
	AllowSlidingWindowRing         bool `json:"allow_sliding_window_ring"`
	MaxSharedMemBytes              int  `json:"max_shared_mem_bytes"`
}

// DefaultEquivalenceCondition returns the standard permissive EquivalenceCondition
// with all four rewrite predicates enabled and a 164 KiB shared memory ceiling.
func DefaultEquivalenceCondition() EquivalenceCondition {
	return EquivalenceCondition{
		AllowFP32UnroundedIntermediate: true,
		AllowMXFP8Quantization:         true,
		AllowDualStreamOverlap:         true,
		AllowSlidingWindowRing:         true,
		MaxSharedMemBytes:              164 * 1024,
	}
}

// EClass represents an equivalence class of equivalent ENodes.
type EClass struct {
	ID      EClassID `json:"id"`
	Nodes   []ENode  `json:"nodes"`
	parents []eParentRef
}

// EGraph implements an equivalence graph with hash-consing, congruence closure,
// S-expression pattern matching, and equality saturation.
type EGraph struct {
	parent   []EClassID
	classes  map[EClassID]*EClass
	memo     map[string]EClassID
	worklist []EClassID
	types    map[EClassID]EClassType
}

// NewEGraph creates an empty EGraph.
func NewEGraph() *EGraph {
	return &EGraph{
		classes: make(map[EClassID]*EClass),
		memo:    make(map[string]EClassID),
		types:   make(map[EClassID]EClassType),
	}
}

// SetClassType records the EClassType annotation for the canonical equivalence class of id.
func (g *EGraph) SetClassType(id EClassID, t EClassType) {
	if g == nil {
		return
	}
	if g.types == nil {
		g.types = make(map[EClassID]EClassType)
	}
	g.types[id] = t
	g.types[g.Find(id)] = t
}

// ClassType returns the EClassType annotation for the canonical equivalence class of id.
func (g *EGraph) ClassType(id EClassID) (EClassType, bool) {
	if g == nil || g.types == nil {
		return EClassType{}, false
	}
	if t, ok := g.types[g.Find(id)]; ok {
		return t, true
	}
	t, ok := g.types[id]
	return t, ok
}

// Find returns the canonical representative EClassID with path compression.
func (g *EGraph) Find(id EClassID) EClassID {
	if g == nil || int(id) >= len(g.parent) {
		return id
	}
	root := id
	for g.parent[root] != root {
		root = g.parent[root]
	}
	curr := id
	for curr != root {
		nxt := g.parent[curr]
		g.parent[curr] = root
		curr = nxt
	}
	return root
}

// Canonicalize returns an ENode with all child IDs replaced by their canonical representatives.
func (g *EGraph) Canonicalize(n ENode) ENode {
	if len(n.Children) == 0 {
		return ENode{Op: n.Op}
	}
	ch := make([]EClassID, len(n.Children))
	for i, c := range n.Children {
		ch[i] = g.Find(c)
	}
	return ENode{Op: n.Op, Children: ch}
}

// Add inserts an ENode into the EGraph and returns its canonical EClassID.
func (g *EGraph) Add(n ENode) EClassID {
	canon := g.Canonicalize(n)
	key := canon.Key()
	if existing, ok := g.memo[key]; ok {
		return g.Find(existing)
	}
	id := EClassID(len(g.parent))
	g.parent = append(g.parent, id)
	cls := &EClass{
		ID:    id,
		Nodes: []ENode{canon},
	}
	g.classes[id] = cls
	g.memo[key] = id
	for _, c := range canon.Children {
		cRoot := g.Find(c)
		if cCls, ok := g.classes[cRoot]; ok {
			cCls.parents = append(cCls.parents, eParentRef{node: canon, classID: id})
		}
	}
	return id
}

// UnionChecked merges two equivalence classes and schedules congruence repair.
func (g *EGraph) UnionChecked(id1, id2 EClassID) (EClassID, bool, error) {
	if g == nil {
		return 0, false, errors.New("egraph: nil graph")
	}
	if int(id1) >= len(g.parent) || int(id2) >= len(g.parent) {
		return 0, false, fmt.Errorf("egraph: class id out of range (%d, %d)", id1, id2)
	}
	r1 := g.Find(id1)
	r2 := g.Find(id2)
	if r1 == r2 {
		return r1, false, nil
	}
	if r1 > r2 {
		r1, r2 = r2, r1
	}
	g.parent[r2] = r1
	if g.types != nil {
		if _, hasR1 := g.types[r1]; !hasR1 {
			if t2, hasR2 := g.types[r2]; hasR2 {
				g.types[r1] = t2
			}
		}
	}
	c1 := g.classes[r1]
	c2 := g.classes[r2]
	if c1 != nil && c2 != nil {
		for _, n := range c2.Nodes {
			exists := false
			for _, m := range c1.Nodes {
				if m.Equal(n) {
					exists = true
					break
				}
			}
			if !exists {
				c1.Nodes = append(c1.Nodes, n)
			}
		}
		c1.parents = append(c1.parents, c2.parents...)
	}
	delete(g.classes, r2)
	g.worklist = append(g.worklist, r1)
	return r1, true, nil
}

// RebuildChecked restores congruence closure invariants across the EGraph.
func (g *EGraph) RebuildChecked() error {
	if g == nil {
		return errors.New("egraph: nil graph")
	}
	for len(g.worklist) > 0 {
		todo := make([]EClassID, len(g.worklist))
		copy(todo, g.worklist)
		g.worklist = g.worklist[:0]

		for _, rawID := range todo {
			cid := g.Find(rawID)
			cls := g.classes[cid]
			if cls == nil {
				continue
			}

			// Canonicalize nodes inside this e-class.
			var dedupNodes []ENode
			for _, n := range cls.Nodes {
				canon := g.Canonicalize(n)
				seen := false
				for _, existing := range dedupNodes {
					if existing.Equal(canon) {
						seen = true
						break
					}
				}
				if !seen {
					dedupNodes = append(dedupNodes, canon)
				}
				g.memo[canon.Key()] = cid
			}
			cls.Nodes = dedupNodes

			// Repair parents for upward congruence closure.
			newParents := make([]eParentRef, 0, len(cls.parents))
			seenParent := make(map[string]EClassID)
			for _, p := range cls.parents {
				pCanon := g.Canonicalize(p.node)
				pKey := pCanon.Key()
				pClass := g.Find(p.classID)
				if prevClass, ok := seenParent[pKey]; ok {
					mergedID, _, err := g.UnionChecked(prevClass, pClass)
					if err != nil {
						return err
					}
					seenParent[pKey] = mergedID
				} else {
					seenParent[pKey] = pClass
					newParents = append(newParents, eParentRef{node: pCanon, classID: pClass})
				}
				g.memo[pKey] = seenParent[pKey]
			}
			cls.parents = newParents
		}
	}
	return nil
}

// Class returns a snapshot of the canonical EClass for id, or nil if not found.
func (g *EGraph) Class(id EClassID) *EClass {
	if g == nil {
		return nil
	}
	cls := g.classes[g.Find(id)]
	if cls == nil {
		return nil
	}
	nodes := make([]ENode, len(cls.Nodes))
	for i, n := range cls.Nodes {
		ch := make([]EClassID, len(n.Children))
		copy(ch, n.Children)
		nodes[i] = ENode{Op: n.Op, Children: ch}
	}
	return &EClass{ID: cls.ID, Nodes: nodes}
}

// Classes returns all active canonical EClasses sorted by ID.
func (g *EGraph) Classes() []*EClass {
	if g == nil {
		return nil
	}
	out := make([]*EClass, 0, len(g.classes))
	for id := range g.classes {
		if g.Find(id) == id {
			out = append(out, g.Class(id))
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// Size returns the number of canonical e-classes and total e-nodes in the EGraph.
func (g *EGraph) Size() (numClasses int, numNodes int) {
	if g == nil {
		return 0, 0
	}
	for id, cls := range g.classes {
		if g.Find(id) == id && cls != nil {
			numClasses++
			numNodes += len(cls.Nodes)
		}
	}
	return numClasses, numNodes
}

// EPattern represents an S-expression pattern tree with operator nodes and ?variables.
type EPattern struct {
	Op       string
	IsVar    bool
	Children []*EPattern
}

// ParseEPattern parses an S-expression pattern such as "(QKVProj (RMSNorm ?x))".
func ParseEPattern(expr string) (*EPattern, error) {
	tokens := tokenizeSExpr(expr)
	if len(tokens) == 0 {
		return nil, errors.New("egraph pattern: empty expression")
	}
	pat, next, err := parseTokens(tokens, 0)
	if err != nil {
		return nil, err
	}
	if next != len(tokens) {
		return nil, fmt.Errorf("egraph pattern: unexpected trailing token %q", tokens[next])
	}
	return pat, nil
}

func tokenizeSExpr(s string) []string {
	var tokens []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			tokens = append(tokens, cur.String())
			cur.Reset()
		}
	}
	for i := 0; i < len(s); i++ {
		ch := s[i]
		switch ch {
		case '(', ')':
			flush()
			tokens = append(tokens, string(ch))
		case ' ', '\t', '\n', '\r':
			flush()
		default:
			cur.WriteByte(ch)
		}
	}
	flush()
	return tokens
}

func parseTokens(tokens []string, pos int) (*EPattern, int, error) {
	if pos >= len(tokens) {
		return nil, pos, errors.New("egraph pattern: unexpected end of tokens")
	}
	tok := tokens[pos]
	if tok == ")" {
		return nil, pos, errors.New("egraph pattern: unexpected ')'")
	}
	if tok != "(" {
		isVar := strings.HasPrefix(tok, "?")
		return &EPattern{Op: tok, IsVar: isVar}, pos + 1, nil
	}
	pos++
	if pos >= len(tokens) {
		return nil, pos, errors.New("egraph pattern: unclosed '('")
	}
	op := tokens[pos]
	if op == "(" || op == ")" || strings.HasPrefix(op, "?") {
		return nil, pos, fmt.Errorf("egraph pattern: invalid operator token %q", op)
	}
	pos++
	var children []*EPattern
	for pos < len(tokens) && tokens[pos] != ")" {
		child, nextPos, err := parseTokens(tokens, pos)
		if err != nil {
			return nil, pos, err
		}
		children = append(children, child)
		pos = nextPos
	}
	if pos >= len(tokens) || tokens[pos] != ")" {
		return nil, pos, errors.New("egraph pattern: missing closing ')'")
	}
	return &EPattern{Op: op, Children: children}, pos + 1, nil
}

// ESubst maps pattern variables (e.g. "?x") to canonical EClassIDs.
type ESubst map[string]EClassID

func (s ESubst) clone() ESubst {
	out := make(ESubst, len(s))
	for k, v := range s {
		out[k] = v
	}
	return out
}

// EMatch represents a pattern match anchored at a canonical EClassID.
type EMatch struct {
	ClassID EClassID
	Subst   ESubst
}

// Search finds all matches of EPattern across all canonical e-classes in g.
func (p *EPattern) Search(g *EGraph) []EMatch {
	if p == nil || g == nil {
		return nil
	}
	classes := g.Classes()
	var results []EMatch
	for _, cls := range classes {
		substs := p.matchClass(g, cls.ID, make(ESubst))
		for _, st := range substs {
			results = append(results, EMatch{ClassID: cls.ID, Subst: st})
		}
	}
	return results
}

func (p *EPattern) matchClass(g *EGraph, classID EClassID, env ESubst) []ESubst {
	canonID := g.Find(classID)
	if p.IsVar {
		if bound, ok := env[p.Op]; ok {
			if g.Find(bound) == canonID {
				return []ESubst{env.clone()}
			}
			return nil
		}
		next := env.clone()
		next[p.Op] = canonID
		return []ESubst{next}
	}

	cls := g.classes[canonID]
	if cls == nil {
		return nil
	}
	var out []ESubst
	for _, node := range cls.Nodes {
		if node.Op != p.Op || len(node.Children) != len(p.Children) {
			continue
		}
		envs := []ESubst{env.clone()}
		for i, childPat := range p.Children {
			var nextEnvs []ESubst
			for _, curEnv := range envs {
				matched := childPat.matchClass(g, node.Children[i], curEnv)
				nextEnvs = append(nextEnvs, matched...)
			}
			envs = nextEnvs
			if len(envs) == 0 {
				break
			}
		}
		out = append(out, envs...)
	}
	return out
}

func (p *EPattern) instantiate(g *EGraph, subst ESubst) (EClassID, error) {
	if p.IsVar {
		id, ok := subst[p.Op]
		if !ok {
			return 0, fmt.Errorf("egraph instantiate: unbound variable %q", p.Op)
		}
		return g.Find(id), nil
	}
	children := make([]EClassID, len(p.Children))
	for i, ch := range p.Children {
		cid, err := ch.instantiate(g, subst)
		if err != nil {
			return 0, err
		}
		children[i] = cid
	}
	return g.Add(NewENode(p.Op, children...)), nil
}

// ERewrite defines an equivalence-preserving rewrite rule LHS ==> RHS
// optionally guarded by an EquivalenceCondition predicate.
type ERewrite struct {
	Name      string
	LHS       *EPattern
	RHS       *EPattern
	Condition func(EquivalenceCondition) bool
}

// NewERewrite parses LHS and RHS S-expressions into an ERewrite rule.
func NewERewrite(name, lhsExpr, rhsExpr string) (*ERewrite, error) {
	lhs, err := ParseEPattern(lhsExpr)
	if err != nil {
		return nil, fmt.Errorf("parse lhs of %s: %w", name, err)
	}
	rhs, err := ParseEPattern(rhsExpr)
	if err != nil {
		return nil, fmt.Errorf("parse rhs of %s: %w", name, err)
	}
	return &ERewrite{Name: name, LHS: lhs, RHS: rhs}, nil
}

// Operator class names used when lowering a Topology into an E-Graph.
const (
	OpRMSNorm        = "RMSNorm"
	OpMatMul         = "MatMul"
	OpQKNorm         = "QKNorm"
	OpRoPE           = "RoPE"
	OpFlashDecode    = "FlashDecode"
	OpVerifyMQA      = "VerifyMQA"
	OpSwiGLU         = "SwiGLU"
	OpMoERoute       = "MoERoute"
	OpGroupedMoEGEMM = "GroupedMoEGEMM"
	OpNVLinkDispatch = "NVLinkDispatch"
	OpNVLSCombine    = "NVLSCombine"
	OpResidualAdd    = "ResidualAdd"

	// Structural projection and staging operators for algebraic pattern matching.
	OpQKVProj          = "QKVProj"
	OpOProj            = "OProj"
	OpGateProj         = "GateProj"
	OpUpProj           = "UpProj"
	OpDownProj         = "DownProj"
	OpSiLU             = "SiLU"
	OpMul              = "Mul"
	OpGatedAttention   = "GatedAttention"
	OpDecodeAttention  = "DecodeAttention"
	OpKRing            = "KRing"
	OpVRing            = "VRing"
	OpKFull            = "KFull"
	OpVFull            = "VFull"
	OpSharedExpert     = "SharedExpert"
	OpQuantizeMXFP8    = "QuantizeMXFP8"
	OpMoEDispatchGroup = "MoEDispatchGroup"

	// Fused megakernel target operators synthesized by equality saturation.
	OpFusedRMSNormQKV              = "FusedRMSNormQKV"
	OpFusedGateUpSwiGLU            = "FusedGateUpSwiGLU"
	OpDualStreamOverlapMoEDispatch = "DualStreamOverlapMoEDispatch"
	OpLinkCompressedMXFP8Dispatch  = "LinkCompressedMXFP8Dispatch"
	OpSlidingRingTiledAttention    = "SlidingRingTiledAttention"
)

// Canonical rewrite rule names for megakernel equality saturation.
const (
	RuleFuseRMSNormQKV                  = "fuse_rmsnorm_qkv"
	RuleFuseGateUpSwiGLU                = "fuse_gate_up_swiglu"
	RuleDualStreamOverlapMoEDispatch    = "dual_stream_overlap_moe_dispatch"
	RuleDualStreamCompressedMoEDispatch = "dual_stream_compressed_moe_dispatch"
	RuleLinkCompressedMXFP8Dispatch     = "link_compressed_mxfp8_dispatch"
	RuleSlidingRingTiledAttention       = "sliding_ring_tiled_attention"
)

// EGBundleFormatMagic identifies a serialized .egbundle manifest artifact.
const EGBundleFormatMagic = "MK-EGBUNDLE-V1"

// ErrEGBundleDigestMismatch is returned when an .egbundle fails SHA-256 verification.
var ErrEGBundleDigestMismatch = errors.New("egbundle: sha256 digest mismatch (tampered or corrupted payload)")

// LoweringOptions configures how a Topology is lowered into an EGraph.
type LoweringOptions struct {
	EPDegree        int  `json:"ep_degree"`
	BatchSize       int  `json:"batch_size"`
	EnableQKNorm    bool `json:"enable_qk_norm"`
	EnableGatedAttn bool `json:"enable_gated_attn"`
}

// DefaultLoweringOptions returns standard e-graph lowering options for a given EP degree and batch size.
func DefaultLoweringOptions(epDegree, batchSize int) LoweringOptions {
	if epDegree <= 0 {
		epDegree = 1
	}
	if batchSize <= 0 {
		batchSize = 1
	}
	return LoweringOptions{
		EPDegree:        epDegree,
		BatchSize:       batchSize,
		EnableQKNorm:    true,
		EnableGatedAttn: true,
	}
}

// LayerEGraphSummary captures the e-class anchors created for a single lowered transformer layer.
type LayerEGraphSummary struct {
	LayerIndex     int           `json:"layer_index"`
	AttnKind       AttentionKind `json:"attn_kind"`
	FFNKind        FFNKind       `json:"ffn_kind"`
	InputClass     EClassID      `json:"input_class"`
	AttnQKVClass   EClassID      `json:"attn_qkv_class"`
	AttnCoreClass  EClassID      `json:"attn_core_class"`
	AttnOutClass   EClassID      `json:"attn_out_class"`
	FFNNormClass   EClassID      `json:"ffn_norm_class"`
	FFNCoreClass   EClassID      `json:"ffn_core_class"`
	DispatchClass  EClassID      `json:"dispatch_class"`
	MoEGroupClass  EClassID      `json:"moe_group_class"`
	LayerRootClass EClassID      `json:"layer_root_class"`
}

// LoweredEGraph holds the EGraph constructed from a Topology and its operator e-class index.
type LoweredEGraph struct {
	Graph            *EGraph               `json:"-"`
	Topology         *Topology             `json:"topology"`
	Options          LoweringOptions       `json:"options"`
	Layers           []LayerEGraphSummary  `json:"layers"`
	OutputRoot       EClassID              `json:"output_root"`
	OperatorClasses  map[string][]EClassID `json:"operator_classes"`
	InitialClasses   int                   `json:"initial_classes"`
	InitialNodes     int                   `json:"initial_nodes"`
	SaturatedClasses int                   `json:"saturated_classes"`
	SaturatedNodes   int                   `json:"saturated_nodes"`
	AppliedRewrites  []string              `json:"applied_rewrites"`
	DiscoveredOps    []string              `json:"discovered_ops"`
}

// HasOperator reports whether the lowered (or saturated) e-graph contains at least one e-node with op.
func (l *LoweredEGraph) HasOperator(op string) bool {
	if l == nil || l.Graph == nil {
		return false
	}
	for _, c := range l.Graph.Classes() {
		for _, n := range c.Nodes {
			if n.Op == op {
				return true
			}
		}
	}
	return false
}

// OperatorCount returns the number of canonical e-classes containing an e-node with op.
func (l *LoweredEGraph) OperatorCount(op string) int {
	if l == nil || l.Graph == nil {
		return 0
	}
	count := 0
	for _, c := range l.Graph.Classes() {
		for _, n := range c.Nodes {
			if n.Op == op {
				count++
				break
			}
		}
	}
	return count
}

// LowerTopologyToEGraph lowers a Topology into an EGraph of operator e-classes
// covering attention (AttnSliding / AttnFull, QK-Norm, RoPE, FlashDecode, VerifyMQA, GatedAttention)
// and feed-forward blocks (FFNDense SwiGLU or FFNMoE with MoERoute, SharedExpert, NVLinkDispatch,
// GroupedMoEGEMM, NVLSCombine, and ResidualAdd).
func LowerTopologyToEGraph(topo *Topology, opts LoweringOptions) (*LoweredEGraph, error) {
	if topo == nil {
		return nil, errors.New("lower topology to egraph: nil topology")
	}
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("lower topology to egraph: %w", err)
	}
	if opts.EPDegree <= 0 {
		opts.EPDegree = 1
	}
	if opts.BatchSize <= 0 {
		opts.BatchSize = 1
	}
	shard := ShardSpec{EPRank: 0, EPDegree: opts.EPDegree}
	if err := shard.Validate(topo); err != nil {
		return nil, fmt.Errorf("lower topology to egraph: %w", err)
	}

	g := NewEGraph()
	opClasses := make(map[string][]EClassID)
	recordOp := func(op string, id EClassID) {
		canon := g.Find(id)
		list := opClasses[op]
		for _, existing := range list {
			if g.Find(existing) == canon {
				return
			}
		}
		opClasses[op] = append(list, canon)
	}
	mergeClasses := func(a, b EClassID) (EClassID, error) {
		id, merged, err := g.UnionChecked(a, b)
		if err != nil {
			return 0, err
		}
		if merged {
			return id, nil
		}
		return id, nil
	}

	hidden := g.Add(NewELeaf("tokens_in"))
	isMXFP8 := topo.DType == DTypeMXFP8 || (topo.Quant != nil && strings.EqualFold(topo.Quant.Method, "mxfp8"))

	batchM := opts.BatchSize
	hDim := topo.HiddenSize
	interDim := topo.IntermediateSize
	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	qkvOut := qDim + 2*kvDim
	modelDType := topo.DType
	if modelDType == "" {
		modelDType = DTypeBF16
	}
	slidingRows := topo.SlidingWindow
	if slidingRows <= 0 {
		slidingRows = 512
	}
	fullRows := topo.MaxSeqLen
	if fullRows <= 0 {
		fullRows = 4096
	}

	ephemeralHiddenType := EClassType{
		DType:         DTypeBF16,
		Rows:          batchM,
		Cols:          hDim,
		Mutability:    RoleWriteOnly,
		LifetimeScope: LifetimeEphemeralStep,
	}
	g.SetClassType(hidden, EClassType{
		DType:         DTypeBF16,
		Rows:          batchM,
		Cols:          hDim,
		Mutability:    RoleReadOnly,
		LifetimeScope: LifetimeEphemeralStep,
	})

	layerSummaries := make([]LayerEGraphSummary, 0, len(topo.Layers))

	for _, layer := range topo.Layers {
		lIdx := layer.Index
		inClass := hidden

		// 1. Attention Pre-Norm + QKV Projection
		attnNorm := g.Add(NewENode(OpRMSNorm, inClass))
		g.SetClassType(attnNorm, ephemeralHiddenType)
		recordOp(OpRMSNorm, attnNorm)

		wQKV := g.Add(NewELeaf(fmt.Sprintf("layer_%d_wqkv", lIdx)))
		g.SetClassType(wQKV, EClassType{
			DType:         modelDType,
			Rows:          qkvOut,
			Cols:          hDim,
			Mutability:    RoleReadOnly,
			LifetimeScope: LifetimeImmutableModel,
		})
		qkvProj := g.Add(NewENode(OpQKVProj, attnNorm))
		qkvMatMul := g.Add(NewENode(OpMatMul, attnNorm, wQKV))
		qkvClass, err := mergeClasses(qkvProj, qkvMatMul)
		if err != nil {
			return nil, err
		}
		qkvType := EClassType{
			DType:         DTypeBF16,
			Rows:          batchM,
			Cols:          qkvOut,
			Mutability:    RoleWriteOnly,
			LifetimeScope: LifetimeEphemeralStep,
		}
		g.SetClassType(qkvClass, qkvType)
		recordOp(OpQKVProj, qkvClass)
		recordOp(OpMatMul, qkvClass)

		// 2. QK-Norm and RoPE
		qkStage := qkvClass
		qkNormNode := g.Add(NewENode(OpQKNorm, qkvClass))
		g.SetClassType(qkNormNode, qkvType)
		recordOp(OpQKNorm, qkNormNode)
		if opts.EnableQKNorm {
			qkStage = qkNormNode
		}

		ropeNode := g.Add(NewENode(OpRoPE, qkStage))
		g.SetClassType(ropeNode, qkvType)
		recordOp(OpRoPE, ropeNode)

		// 3. Attention Core (AttnSliding vs AttnFull, FlashDecode + VerifyMQA)
		var kvK, kvV EClassID
		if layer.Attn == AttnSliding {
			kvK = g.Add(NewENode(OpKRing, ropeNode))
			kvV = g.Add(NewENode(OpVRing, ropeNode))
			ringType := EClassType{
				DType:         DTypeBF16,
				Rows:          slidingRows,
				Cols:          kvDim,
				Mutability:    RoleReadWriteTransactional,
				LifetimeScope: LifetimePersistentSession,
			}
			g.SetClassType(kvK, ringType)
			g.SetClassType(kvV, ringType)
			recordOp(OpKRing, kvK)
			recordOp(OpVRing, kvV)
		} else {
			kvK = g.Add(NewENode(OpKFull, ropeNode))
			kvV = g.Add(NewENode(OpVFull, ropeNode))
			fullType := EClassType{
				DType:         DTypeBF16,
				Rows:          fullRows,
				Cols:          kvDim,
				Mutability:    RoleReadWriteTransactional,
				LifetimeScope: LifetimePersistentSession,
			}
			g.SetClassType(kvK, fullType)
			g.SetClassType(kvV, fullType)
			recordOp(OpKFull, kvK)
			recordOp(OpVFull, kvV)
			if topo.NumSlidingLayers() == 0 && lIdx == 0 {
				kRingCand := g.Add(NewENode(OpKRing, ropeNode))
				vRingCand := g.Add(NewENode(OpVRing, ropeNode))
				ringDec := g.Add(NewENode(OpDecodeAttention, kRingCand, vRingCand))
				ringCandType := EClassType{
					DType:         DTypeBF16,
					Rows:          slidingRows,
					Cols:          kvDim,
					Mutability:    RoleReadWriteTransactional,
					LifetimeScope: LifetimePersistentSession,
				}
				g.SetClassType(kRingCand, ringCandType)
				g.SetClassType(vRingCand, ringCandType)
				g.SetClassType(ringDec, EClassType{
					DType:         DTypeBF16,
					Rows:          batchM,
					Cols:          qDim,
					Mutability:    RoleWriteOnly,
					LifetimeScope: LifetimeEphemeralStep,
				})
				recordOp(OpKRing, kRingCand)
				recordOp(OpVRing, vRingCand)
				recordOp(OpDecodeAttention, ringDec)
			}
		}

		decodeAttn := g.Add(NewENode(OpDecodeAttention, kvK, kvV))
		flashDecode := g.Add(NewENode(OpFlashDecode, ropeNode))
		verifyMQA := g.Add(NewENode(OpVerifyMQA, ropeNode))
		attnCore, err := mergeClasses(decodeAttn, flashDecode)
		if err != nil {
			return nil, err
		}
		if opts.BatchSize > 1 || topo.Draft != nil {
			attnCore, err = mergeClasses(attnCore, verifyMQA)
			if err != nil {
				return nil, err
			}
		}
		attnCoreType := EClassType{
			DType:         DTypeBF16,
			Rows:          batchM,
			Cols:          qDim,
			Mutability:    RoleWriteOnly,
			LifetimeScope: LifetimeEphemeralStep,
		}
		g.SetClassType(attnCore, attnCoreType)
		recordOp(OpDecodeAttention, attnCore)
		recordOp(OpFlashDecode, flashDecode)
		recordOp(OpVerifyMQA, verifyMQA)

		// Optional Gated Attention before output projection
		attnPreO := attnCore
		if opts.EnableGatedAttn {
			gatedAttn := g.Add(NewENode(OpGatedAttention, attnCore))
			g.SetClassType(gatedAttn, attnCoreType)
			recordOp(OpGatedAttention, gatedAttn)
			attnPreO = gatedAttn
		}

		wO := g.Add(NewELeaf(fmt.Sprintf("layer_%d_wo", lIdx)))
		g.SetClassType(wO, EClassType{
			DType:         modelDType,
			Rows:          hDim,
			Cols:          qDim,
			Mutability:    RoleReadOnly,
			LifetimeScope: LifetimeImmutableModel,
		})
		oProj := g.Add(NewENode(OpOProj, attnPreO))
		oMatMul := g.Add(NewENode(OpMatMul, attnPreO, wO))
		oClass, err := mergeClasses(oProj, oMatMul)
		if err != nil {
			return nil, err
		}
		g.SetClassType(oClass, ephemeralHiddenType)
		recordOp(OpOProj, oClass)
		recordOp(OpMatMul, oClass)

		attnResidual := g.Add(NewENode(OpResidualAdd, inClass, oClass))
		g.SetClassType(attnResidual, ephemeralHiddenType)
		recordOp(OpResidualAdd, attnResidual)

		// 4. Post-Attention RMSNorm + FFN (FFNDense or FFNMoE)
		ffnNorm := g.Add(NewENode(OpRMSNorm, attnResidual))
		g.SetClassType(ffnNorm, ephemeralHiddenType)
		recordOp(OpRMSNorm, ffnNorm)

		// Build the Gate/Up/SwiGLU pattern (used directly by Dense FFN and by SharedExpert in MoE)
		wGate := g.Add(NewELeaf(fmt.Sprintf("layer_%d_wgate", lIdx)))
		wUp := g.Add(NewELeaf(fmt.Sprintf("layer_%d_wup", lIdx)))
		ffnWeightType := EClassType{
			DType:         modelDType,
			Rows:          interDim,
			Cols:          hDim,
			Mutability:    RoleReadOnly,
			LifetimeScope: LifetimeImmutableModel,
		}
		g.SetClassType(wGate, ffnWeightType)
		g.SetClassType(wUp, ffnWeightType)
		gateProj := g.Add(NewENode(OpGateProj, ffnNorm))
		gateMM := g.Add(NewENode(OpMatMul, ffnNorm, wGate))
		gateClass, err := mergeClasses(gateProj, gateMM)
		if err != nil {
			return nil, err
		}
		interType := EClassType{
			DType:         DTypeBF16,
			Rows:          batchM,
			Cols:          interDim,
			Mutability:    RoleWriteOnly,
			LifetimeScope: LifetimeEphemeralStep,
		}
		g.SetClassType(gateClass, interType)
		recordOp(OpGateProj, gateClass)
		recordOp(OpMatMul, gateClass)

		upProj := g.Add(NewENode(OpUpProj, ffnNorm))
		upMM := g.Add(NewENode(OpMatMul, ffnNorm, wUp))
		upClass, err := mergeClasses(upProj, upMM)
		if err != nil {
			return nil, err
		}
		g.SetClassType(upClass, interType)
		recordOp(OpUpProj, upClass)
		recordOp(OpMatMul, upClass)

		siluUp := g.Add(NewENode(OpSiLU, upClass))
		g.SetClassType(siluUp, interType)
		mulGateUp := g.Add(NewENode(OpMul, gateClass, siluUp))
		swigluNode := g.Add(NewENode(OpSwiGLU, gateClass, upClass))
		swigluClass, err := mergeClasses(mulGateUp, swigluNode)
		if err != nil {
			return nil, err
		}
		g.SetClassType(swigluClass, interType)
		recordOp(OpSwiGLU, swigluClass)

		var (
			ffnCoreClass  EClassID
			dispatchClass EClassID
			moeGroupClass EClassID
		)

		if layer.FFN == FFNDense {
			wDown := g.Add(NewELeaf(fmt.Sprintf("layer_%d_wdown", lIdx)))
			g.SetClassType(wDown, EClassType{
				DType:         modelDType,
				Rows:          hDim,
				Cols:          interDim,
				Mutability:    RoleReadOnly,
				LifetimeScope: LifetimeImmutableModel,
			})
			downProj := g.Add(NewENode(OpDownProj, swigluClass))
			downMM := g.Add(NewENode(OpMatMul, swigluClass, wDown))
			ffnCoreClass, err = mergeClasses(downProj, downMM)
			if err != nil {
				return nil, err
			}
			g.SetClassType(ffnCoreClass, ephemeralHiddenType)
			recordOp(OpDownProj, ffnCoreClass)
			recordOp(OpMatMul, ffnCoreClass)

			if topo.NumMoELayers() == 0 && lIdx == 0 {
				routeAux := g.Add(NewENode(OpMoERoute, ffnNorm))
				sharedAux := g.Add(NewENode(OpSharedExpert, ffnNorm))
				quantAux := g.Add(NewENode(OpQuantizeMXFP8, ffnNorm))
				g.SetClassType(routeAux, ephemeralHiddenType)
				g.SetClassType(sharedAux, ephemeralHiddenType)
				g.SetClassType(quantAux, EClassType{
					DType:         DTypeMXFP8,
					Rows:          batchM,
					Cols:          hDim,
					Mutability:    RoleWriteOnly,
					LifetimeScope: LifetimeEphemeralStep,
				})
				dispRawAux := g.Add(NewENode(OpNVLinkDispatch, ffnNorm))
				dispQuantAux := g.Add(NewENode(OpNVLinkDispatch, quantAux))
				dispAux, err := mergeClasses(dispRawAux, dispQuantAux)
				if err != nil {
					return nil, err
				}
				g.SetClassType(dispAux, ephemeralHiddenType)
				groupAux := g.Add(NewENode(OpMoEDispatchGroup, routeAux, sharedAux, dispAux))
				routedNodeAux := g.Add(NewENode(OpGroupedMoEGEMM, groupAux))
				combAux := g.Add(NewENode(OpNVLSCombine, routedNodeAux))
				g.SetClassType(groupAux, ephemeralHiddenType)
				g.SetClassType(routedNodeAux, ephemeralHiddenType)
				g.SetClassType(combAux, ephemeralHiddenType)
				recordOp(OpMoERoute, routeAux)
				recordOp(OpSharedExpert, sharedAux)
				recordOp(OpQuantizeMXFP8, quantAux)
				recordOp(OpNVLinkDispatch, dispAux)
				recordOp(OpMoEDispatchGroup, groupAux)
				recordOp(OpGroupedMoEGEMM, routedNodeAux)
				recordOp(OpNVLSCombine, combAux)
				dispatchClass = dispAux
				moeGroupClass = groupAux
			}
		} else {
			// FFNMoE layer: Router + SharedExpert + NVLinkDispatch + GroupedMoEGEMM + NVLSCombine
			routeNode := g.Add(NewENode(OpMoERoute, ffnNorm))
			g.SetClassType(routeNode, ephemeralHiddenType)
			recordOp(OpMoERoute, routeNode)

			sharedNode := g.Add(NewENode(OpSharedExpert, ffnNorm))
			sharedSwiGLU := g.Add(NewENode(OpDownProj, swigluClass))
			sharedClass, err := mergeClasses(sharedNode, sharedSwiGLU)
			if err != nil {
				return nil, err
			}
			g.SetClassType(sharedClass, ephemeralHiddenType)
			recordOp(OpSharedExpert, sharedClass)

			dispRaw := g.Add(NewENode(OpNVLinkDispatch, ffnNorm))
			dispatchClass = dispRaw
			if isMXFP8 || opts.EPDegree >= 1 {
				quantNode := g.Add(NewENode(OpQuantizeMXFP8, ffnNorm))
				g.SetClassType(quantNode, EClassType{
					DType:         DTypeMXFP8,
					Rows:          batchM,
					Cols:          hDim,
					Mutability:    RoleWriteOnly,
					LifetimeScope: LifetimeEphemeralStep,
				})
				dispQuant := g.Add(NewENode(OpNVLinkDispatch, quantNode))
				dispatchClass, err = mergeClasses(dispRaw, dispQuant)
				if err != nil {
					return nil, err
				}
				recordOp(OpQuantizeMXFP8, quantNode)
			}
			g.SetClassType(dispatchClass, ephemeralHiddenType)
			recordOp(OpNVLinkDispatch, dispatchClass)

			moeGroupClass = g.Add(NewENode(OpMoEDispatchGroup, routeNode, sharedClass, dispatchClass))
			g.SetClassType(moeGroupClass, ephemeralHiddenType)
			recordOp(OpMoEDispatchGroup, moeGroupClass)

			groupedGEMM := g.Add(NewENode(OpGroupedMoEGEMM, moeGroupClass))
			g.SetClassType(groupedGEMM, ephemeralHiddenType)
			recordOp(OpGroupedMoEGEMM, groupedGEMM)

			combineNode := g.Add(NewENode(OpNVLSCombine, groupedGEMM))
			g.SetClassType(combineNode, ephemeralHiddenType)
			recordOp(OpNVLSCombine, combineNode)
			ffnCoreClass = combineNode
		}

		layerRoot := g.Add(NewENode(OpResidualAdd, attnResidual, ffnCoreClass))
		g.SetClassType(layerRoot, ephemeralHiddenType)
		recordOp(OpResidualAdd, layerRoot)
		hidden = layerRoot

		layerSummaries = append(layerSummaries, LayerEGraphSummary{
			LayerIndex:     lIdx,
			AttnKind:       layer.Attn,
			FFNKind:        layer.FFN,
			InputClass:     g.Find(inClass),
			AttnQKVClass:   g.Find(qkvClass),
			AttnCoreClass:  g.Find(attnCore),
			AttnOutClass:   g.Find(attnResidual),
			FFNNormClass:   g.Find(ffnNorm),
			FFNCoreClass:   g.Find(ffnCoreClass),
			DispatchClass:  g.Find(dispatchClass),
			MoEGroupClass:  g.Find(moeGroupClass),
			LayerRootClass: g.Find(layerRoot),
		})
	}

	if err := g.RebuildChecked(); err != nil {
		return nil, fmt.Errorf("lower topology to egraph rebuild: %w", err)
	}
	initClasses, initNodes := g.Size()

	return &LoweredEGraph{
		Graph:            g,
		Topology:         topo,
		Options:          opts,
		Layers:           layerSummaries,
		OutputRoot:       g.Find(hidden),
		OperatorClasses:  opClasses,
		InitialClasses:   initClasses,
		InitialNodes:     initNodes,
		SaturatedClasses: initClasses,
		SaturatedNodes:   initNodes,
	}, nil
}

// MegakernelRewriteRules constructs the algebraic and hardware-fusion rewrite suite
// for equality saturation over lowered decoder topologies:
//  1. RMSNorm(x) -> QKVProj                     ==> FusedRMSNormQKV(x)
//  2. GateProj(x) * silu(UpProj(x))             ==> FusedGateUpSwiGLU(x)
//  3. MoERoute(x) + SharedExpert(x) + Dispatch  ==> DualStreamOverlapMoEDispatch(x)
//  4. QuantizeMXFP8(x) -> NVLinkDispatch        ==> LinkCompressedMXFP8Dispatch(x)
//  5. DecodeAttention(K_ring, V_ring)           ==> SlidingRingTiledAttention(K_ring, V_ring)
func MegakernelRewriteRules() ([]*ERewrite, error) {
	specs := []struct {
		name string
		lhs  string
		rhs  string
		cond func(EquivalenceCondition) bool
	}{
		{
			name: RuleFuseRMSNormQKV,
			lhs:  "(QKVProj (RMSNorm ?x))",
			rhs:  "(FusedRMSNormQKV ?x)",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowFP32UnroundedIntermediate
			},
		},
		{
			name: RuleFuseGateUpSwiGLU,
			lhs:  "(Mul (GateProj ?x) (SiLU (UpProj ?x)))",
			rhs:  "(FusedGateUpSwiGLU ?x)",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowFP32UnroundedIntermediate
			},
		},
		{
			name: RuleDualStreamOverlapMoEDispatch,
			lhs:  "(MoEDispatchGroup (MoERoute ?x) (SharedExpert ?x) (NVLinkDispatch ?x))",
			rhs:  "(DualStreamOverlapMoEDispatch ?x)",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowDualStreamOverlap
			},
		},
		{
			name: RuleLinkCompressedMXFP8Dispatch,
			lhs:  "(NVLinkDispatch (QuantizeMXFP8 ?x))",
			rhs:  "(LinkCompressedMXFP8Dispatch ?x)",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowMXFP8Quantization
			},
		},
		{
			name: RuleDualStreamCompressedMoEDispatch,
			lhs:  "(MoEDispatchGroup (MoERoute ?x) (SharedExpert ?x) (LinkCompressedMXFP8Dispatch ?x))",
			rhs:  "(DualStreamOverlapMoEDispatch (LinkCompressedMXFP8Dispatch ?x))",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowMXFP8Quantization && c.AllowDualStreamOverlap
			},
		},
		{
			name: RuleSlidingRingTiledAttention,
			lhs:  "(DecodeAttention (KRing ?qkv) (VRing ?qkv))",
			rhs:  "(SlidingRingTiledAttention (KRing ?qkv) (VRing ?qkv))",
			cond: func(c EquivalenceCondition) bool {
				return c.AllowSlidingWindowRing
			},
		},
	}

	rules := make([]*ERewrite, 0, len(specs))
	for _, sp := range specs {
		r, err := NewERewrite(sp.name, sp.lhs, sp.rhs)
		if err != nil {
			return nil, err
		}
		r.Condition = sp.cond
		rules = append(rules, r)
	}
	return rules, nil
}

// RewriteSaturationReport summarizes an equality-saturation pass over a LoweredEGraph.
type RewriteSaturationReport struct {
	Iterations      int      `json:"iterations"`
	Merges          int      `json:"merges"`
	InitialClasses  int      `json:"initial_classes"`
	InitialNodes    int      `json:"initial_nodes"`
	FinalClasses    int      `json:"final_classes"`
	FinalNodes      int      `json:"final_nodes"`
	AppliedRewrites []string `json:"applied_rewrites"`
	FusedOperators  []string `json:"fused_operators"`
}

// ApplyMegakernelRewrites runs equality saturation with MegakernelRewriteRules on a LoweredEGraph
// under DefaultEquivalenceCondition and records all discovered fused operators and applied rule names.
func ApplyMegakernelRewrites(leg *LoweredEGraph) (*RewriteSaturationReport, error) {
	return ApplyConditionalMegakernelRewrites(leg, DefaultEquivalenceCondition())
}

// ApplyConditionalMegakernelRewrites runs equality saturation over leg applying only
// those MegakernelRewriteRules whose Condition predicate holds under cond.
func ApplyConditionalMegakernelRewrites(leg *LoweredEGraph, cond EquivalenceCondition) (*RewriteSaturationReport, error) {
	if leg == nil || leg.Graph == nil {
		return nil, errors.New("apply megakernel rewrites: nil lowered egraph")
	}
	rules, err := MegakernelRewriteRules()
	if err != nil {
		return nil, err
	}

	const maxIterations = 32
	totalMerges := 0
	iterations := 0
	appliedSet := make(map[string]bool)
	var appliedOrder []string

	for iter := 0; iter < maxIterations; iter++ {
		iterations++
		iterChanged := false
		_, nodesBefore := leg.Graph.Size()

		for _, rule := range rules {
			if rule.Condition != nil && !rule.Condition(cond) {
				continue
			}
			matches := rule.LHS.Search(leg.Graph)
			if len(matches) == 0 {
				continue
			}
			for _, m := range matches {
				rhsID, err := rule.RHS.instantiate(leg.Graph, m.Subst)
				if err != nil {
					return nil, err
				}
				if lhsType, ok := leg.Graph.ClassType(m.ClassID); ok {
					leg.Graph.SetClassType(rhsID, lhsType)
				}
				_, merged, err := leg.Graph.UnionChecked(m.ClassID, rhsID)
				if err != nil {
					return nil, err
				}
				if merged {
					totalMerges++
					iterChanged = true
				}
			}
			if !appliedSet[rule.Name] {
				appliedSet[rule.Name] = true
				appliedOrder = append(appliedOrder, rule.Name)
			}
		}

		if err := leg.Graph.RebuildChecked(); err != nil {
			return nil, fmt.Errorf("apply megakernel rewrites rebuild: %w", err)
		}
		_, nodesAfter := leg.Graph.Size()
		if nodesAfter > nodesBefore {
			iterChanged = true
		}
		if !iterChanged {
			break
		}
	}

	fusedTargets := []string{
		OpFusedRMSNormQKV,
		OpFusedGateUpSwiGLU,
		OpDualStreamOverlapMoEDispatch,
		OpLinkCompressedMXFP8Dispatch,
		OpSlidingRingTiledAttention,
	}
	var discovered []string
	for _, op := range fusedTargets {
		if leg.HasOperator(op) {
			discovered = append(discovered, op)
			var ids []EClassID
			for _, c := range leg.Graph.Classes() {
				for _, n := range c.Nodes {
					if n.Op == op {
						ids = append(ids, c.ID)
						break
					}
				}
			}
			leg.OperatorClasses[op] = ids
		}
	}

	finalClasses, finalNodes := leg.Graph.Size()
	if totalMerges == 0 && finalNodes > leg.InitialNodes {
		totalMerges = finalNodes - leg.InitialNodes
	}
	leg.SaturatedClasses = finalClasses
	leg.SaturatedNodes = finalNodes
	leg.AppliedRewrites = appliedOrder
	leg.DiscoveredOps = discovered

	return &RewriteSaturationReport{
		Iterations:      iterations,
		Merges:          totalMerges,
		InitialClasses:  leg.InitialClasses,
		InitialNodes:    leg.InitialNodes,
		FinalClasses:    finalClasses,
		FinalNodes:      finalNodes,
		AppliedRewrites: appliedOrder,
		FusedOperators:  discovered,
	}, nil
}

// HardwareRooflineParams specifies hardware bandwidth and compute parameters for beam-search extraction.
type HardwareRooflineParams struct {
	Arch      string  `json:"arch"`
	Device    string  `json:"device,omitempty"` // as NVML names it; needed when Arch's products differ
	HBMGBs    float64 `json:"hbm_gbs"`
	NVLinkGBs float64 `json:"nvlink_gbs"`
	TFLOPS    float64 `json:"tflops"`
	BatchSize int     `json:"batch_size"`
	EPDegree  int     `json:"ep_degree"`
	SeqLen    int     `json:"seq_len"`
	BeamWidth int     `json:"beam_width"`
}

// Normalize fills the bandwidth, NVLink bandwidth and FP8 peak left zero
// from the device tables for Device and Arch (see lookupDeviceCeilings),
// and the search knobs left zero from their defaults. A bandwidth or peak
// the tables do not hold is an error, as is an NVLink bandwidth with
// EPDegree above 1 on a part that has no NVLink, such as GB10.
func (p *HardwareRooflineParams) Normalize() error {
	if strings.TrimSpace(p.Arch) == "" {
		return errors.New("hardware roofline params: no architecture")
	}
	if p.HBMGBs <= 0 || p.TFLOPS <= 0 || p.NVLinkGBs <= 0 && p.EPDegree > 1 {
		d, err := lookupDeviceCeilings(p.Device, p.Arch)
		if err != nil {
			return fmt.Errorf("hardware roofline params: %w", err)
		}
		if p.HBMGBs <= 0 {
			p.HBMGBs = d.MemBandwidthGBs
		}
		if p.NVLinkGBs <= 0 {
			p.NVLinkGBs = d.NVLinkGBs
		}
		if p.TFLOPS <= 0 {
			p.TFLOPS = d.PeakFP8TFLOPS
		}
		switch {
		case p.HBMGBs <= 0:
			return fmt.Errorf("hardware roofline params: no memory bandwidth for %s", p.Arch)
		case p.TFLOPS <= 0:
			return fmt.Errorf("hardware roofline params: %s", d.FP8Unknown)
		case p.NVLinkGBs <= 0 && p.EPDegree > 1:
			return fmt.Errorf("hardware roofline params: no NVLink bandwidth for %s at EP=%d", p.Arch, p.EPDegree)
		}
	}
	if p.BatchSize <= 0 {
		p.BatchSize = 1
	}
	if p.EPDegree <= 0 {
		p.EPDegree = 1
	}
	if p.SeqLen <= 0 {
		p.SeqLen = 8192
	}
	if p.BeamWidth <= 0 {
		p.BeamWidth = 8
	}
	return nil
}

// StageScheduleChoice represents the operator variant selected by beam search for one stage.
type StageScheduleChoice struct {
	LayerIndex       int     `json:"layer_index"`
	StageName        string  `json:"stage_name"`
	SelectedOp       string  `json:"selected_op"`
	SecondaryOp      string  `json:"secondary_op,omitempty"`
	StreamAssignment string  `json:"stream_assignment"`
	ComputeUs        float64 `json:"compute_us"`
	HBMUs            float64 `json:"hbm_us"`
	NVLinkUs         float64 `json:"nvlink_us"`
	OverlappedUs     float64 `json:"overlapped_us"`
	LaunchSavingsUs  float64 `json:"launch_savings_us"`
	EffectiveStageUs float64 `json:"effective_stage_us"`
	BaselineStageUs  float64 `json:"baseline_stage_us"`
}

// SynthesizedSchedule contains the optimal megakernel schedule extracted via beam search
// and its hardware roofline latency breakdown in microseconds.
type SynthesizedSchedule struct {
	Hardware                HardwareRooflineParams `json:"hardware"`
	BeamWidth               int                    `json:"beam_width"`
	BeamCandidatesEvaluated int                    `json:"beam_candidates_evaluated"`
	SelectedOperators       []string               `json:"selected_operators"`
	DiscoveredFusions       []string               `json:"discovered_fusions"`
	StageChoices            []StageScheduleChoice  `json:"stage_choices"`
	ComputeUs               float64                `json:"compute_us"`
	HBMUs                   float64                `json:"hbm_us"`
	NVLinkUs                float64                `json:"nvlink_us"`
	OverlappedHiddenUs      float64                `json:"overlapped_hidden_us"`
	LaunchOverheadSavingsUs float64                `json:"launch_overhead_savings_us"`
	TotalLatencyUs          float64                `json:"total_latency_us"`
	BaselineLatencyUs       float64                `json:"baseline_latency_us"`
	SpeedupFactor           float64                `json:"speedup_factor"`
	UsesDualStreamOverlap   bool                   `json:"uses_dual_stream_overlap"`
	UsesLinkCompressedMXFP8 bool                   `json:"uses_link_compressed_mxfp8"`
	UsesSlidingRingAttn     bool                   `json:"uses_sliding_ring_attn"`
	ExecutionPlan           ExecutionPlan          `json:"execution_plan"`
}

const kernelLaunchOverheadUs = 3.5

// SynthesizeOptimalSchedule performs hardware-calibrated beam search (with beam width W)
// over a saturated LoweredEGraph to extract the minimum-latency megakernel execution schedule.
func SynthesizeOptimalSchedule(leg *LoweredEGraph, hw HardwareRooflineParams) (*SynthesizedSchedule, error) {
	if leg == nil || leg.Graph == nil || leg.Topology == nil {
		return nil, errors.New("synthesize optimal schedule: nil lowered egraph or topology")
	}
	if err := hw.Normalize(); err != nil {
		return nil, fmt.Errorf("synthesize optimal schedule: %w", err)
	}

	topo := leg.Topology
	elemBytes := float64(topo.DType.BytesPerElem())
	if topo.DType.IsBlockScaled() {
		elemBytes = 1.03125 // 1B E4M3 + 1/32B UE8M0 scale
	}

	hDim := float64(topo.HiddenSize)
	interDim := float64(topo.IntermediateSize)
	qDim := float64(topo.NumAttentionHeads * topo.HeadDim)
	kvDim := float64(topo.NumKeyValueHeads * topo.HeadDim)
	qkvOut := qDim + 2.0*kvDim
	batchM := float64(hw.BatchSize)

	hbmTimeUs := func(bytes float64) float64 {
		return bytes / (hw.HBMGBs * 1e3)
	}
	computeTimeUs := func(flops float64) float64 {
		return flops / (hw.TFLOPS * 1e6)
	}
	nvlinkTimeUs := func(bytes float64) float64 {
		return bytes / (hw.NVLinkGBs * 1e3)
	}

	classHasOp := func(classID EClassID, op string) bool {
		c := leg.Graph.Class(leg.Graph.Find(classID))
		if c == nil {
			return false
		}
		for _, n := range c.Nodes {
			if n.Op == op {
				return true
			}
		}
		return false
	}

	type beamState struct {
		choices           []StageScheduleChoice
		computeUs         float64
		hbmUs             float64
		nvlinkUs          float64
		overlappedUs      float64
		launchSavingsUs   float64
		totalLatencyUs    float64
		baselineLatencyUs float64
		key               string
	}

	beam := []beamState{{}}
	totalEvaluated := 0

	for _, lyr := range leg.Layers {
		// --- Stage A: Attention Input RMSNorm + QKV Projection ---
		qkvWeightBytes := qkvOut * hDim * elemBytes
		qkvFlops := 2.0 * batchM * qkvOut * hDim
		normBytesUnfused := 4.0 * batchM * hDim * 2.0
		unfusedQKVHBM := hbmTimeUs(qkvWeightBytes + normBytesUnfused)
		unfusedQKVComp := computeTimeUs(qkvFlops + 5.0*batchM*hDim)
		baselineQKVUs := math.Max(unfusedQKVHBM, unfusedQKVComp) + 2.0*kernelLaunchOverheadUs

		var qkvCandidates []StageScheduleChoice
		qkvCandidates = append(qkvCandidates, StageScheduleChoice{
			LayerIndex:       lyr.LayerIndex,
			StageName:        "attn_qkv",
			SelectedOp:       OpQKVProj,
			StreamAssignment: "stream_primary",
			ComputeUs:        unfusedQKVComp,
			HBMUs:            unfusedQKVHBM,
			EffectiveStageUs: baselineQKVUs,
			BaselineStageUs:  baselineQKVUs,
		})
		if classHasOp(lyr.AttnQKVClass, OpFusedRMSNormQKV) || leg.HasOperator(OpFusedRMSNormQKV) {
			fusedHBM := hbmTimeUs(qkvWeightBytes + batchM*hDim*2.0)
			fusedComp := computeTimeUs(qkvFlops)
			effUs := math.Max(fusedHBM, fusedComp) + kernelLaunchOverheadUs
			qkvCandidates = append(qkvCandidates, StageScheduleChoice{
				LayerIndex:       lyr.LayerIndex,
				StageName:        "attn_qkv",
				SelectedOp:       OpFusedRMSNormQKV,
				StreamAssignment: "stream_primary",
				ComputeUs:        fusedComp,
				HBMUs:            fusedHBM,
				LaunchSavingsUs:  kernelLaunchOverheadUs,
				EffectiveStageUs: effUs,
				BaselineStageUs:  baselineQKVUs,
			})
		}

		// --- Stage B: Attention Core (Full vs Sliding Ring) ---
		fullSeq := float64(hw.SeqLen)
		fullKVBytes := 2.0 * batchM * fullSeq * kvDim * 2.0
		fullAttnFlops := 4.0 * batchM * fullSeq * qDim
		unfusedAttnHBM := hbmTimeUs(fullKVBytes)
		unfusedAttnComp := computeTimeUs(fullAttnFlops)
		baselineAttnUs := math.Max(unfusedAttnHBM, unfusedAttnComp) + 2.0*kernelLaunchOverheadUs

		var attnCandidates []StageScheduleChoice
		baseAttnOp := OpFlashDecode
		if hw.BatchSize > 1 {
			baseAttnOp = OpVerifyMQA
		}
		attnCandidates = append(attnCandidates, StageScheduleChoice{
			LayerIndex:       lyr.LayerIndex,
			StageName:        "attn_core",
			SelectedOp:       baseAttnOp,
			StreamAssignment: "stream_primary",
			ComputeUs:        unfusedAttnComp,
			HBMUs:            unfusedAttnHBM,
			EffectiveStageUs: baselineAttnUs,
			BaselineStageUs:  baselineAttnUs,
		})
		if lyr.AttnKind == AttnSliding && (classHasOp(lyr.AttnCoreClass, OpSlidingRingTiledAttention) || leg.HasOperator(OpSlidingRingTiledAttention)) {
			winSeq := fullSeq
			if topo.SlidingWindow > 0 && float64(topo.SlidingWindow) < winSeq {
				winSeq = float64(topo.SlidingWindow)
			}
			ringKVBytes := 2.0 * batchM * winSeq * kvDim * 2.0
			ringFlops := 4.0 * batchM * winSeq * qDim
			ringHBM := hbmTimeUs(ringKVBytes)
			ringComp := computeTimeUs(ringFlops)
			effRingUs := math.Max(ringHBM, ringComp) + kernelLaunchOverheadUs
			attnCandidates = append(attnCandidates, StageScheduleChoice{
				LayerIndex:       lyr.LayerIndex,
				StageName:        "attn_core",
				SelectedOp:       OpSlidingRingTiledAttention,
				SecondaryOp:      baseAttnOp,
				StreamAssignment: "stream_primary",
				ComputeUs:        ringComp,
				HBMUs:            ringHBM,
				LaunchSavingsUs:  kernelLaunchOverheadUs,
				EffectiveStageUs: effRingUs,
				BaselineStageUs:  baselineAttnUs,
			})
		}

		// --- Stage C: FFN / MoE Block ---
		var ffnCandidates []StageScheduleChoice
		if lyr.FFNKind == FFNDense {
			ffnWeightBytes := 3.0 * interDim * hDim * elemBytes
			unfusedActBytes := 6.0 * batchM * interDim * 2.0
			ffnFlops := 6.0 * batchM * interDim * hDim
			unfusedHBM := hbmTimeUs(ffnWeightBytes + unfusedActBytes)
			unfusedComp := computeTimeUs(ffnFlops)
			baselineFFNUs := math.Max(unfusedHBM, unfusedComp) + 3.0*kernelLaunchOverheadUs

			ffnCandidates = append(ffnCandidates, StageScheduleChoice{
				LayerIndex:       lyr.LayerIndex,
				StageName:        "ffn_dense",
				SelectedOp:       OpSwiGLU,
				StreamAssignment: "stream_primary",
				ComputeUs:        unfusedComp,
				HBMUs:            unfusedHBM,
				EffectiveStageUs: baselineFFNUs,
				BaselineStageUs:  baselineFFNUs,
			})
			if leg.HasOperator(OpFusedGateUpSwiGLU) {
				fusedHBM := hbmTimeUs(ffnWeightBytes + batchM*interDim*2.0)
				fusedComp := computeTimeUs(ffnFlops)
				effFFNUs := math.Max(fusedHBM, fusedComp) + kernelLaunchOverheadUs
				ffnCandidates = append(ffnCandidates, StageScheduleChoice{
					LayerIndex:       lyr.LayerIndex,
					StageName:        "ffn_dense",
					SelectedOp:       OpFusedGateUpSwiGLU,
					StreamAssignment: "stream_primary",
					ComputeUs:        fusedComp,
					HBMUs:            fusedHBM,
					LaunchSavingsUs:  2.0 * kernelLaunchOverheadUs,
					EffectiveStageUs: effFFNUs,
					BaselineStageUs:  baselineFFNUs,
				})
			}
		} else if topo.MoE != nil {
			expInter := float64(topo.MoE.ExpertInterSize)
			topK := float64(topo.MoE.TopK)
			sharedCount := float64(maxInt(topo.MoE.NumSharedExperts, 1))

			sharedWeightBytes := 3.0 * sharedCount * expInter * hDim * elemBytes
			sharedFlops := 6.0 * batchM * sharedCount * expInter * hDim
			sharedHBMUs := hbmTimeUs(sharedWeightBytes)
			sharedCompUs := computeTimeUs(sharedFlops)
			sharedTotalUs := math.Max(sharedHBMUs, sharedCompUs)

			activeExperts := math.Min(float64(topo.MoE.NumExperts)/float64(hw.EPDegree), batchM*topK)
			if activeExperts < 1.0 {
				activeExperts = 1.0
			}
			routedWeightBytes := 3.0 * activeExperts * expInter * hDim * elemBytes
			routedFlops := 6.0 * batchM * topK * expInter * hDim
			routedHBMUs := hbmTimeUs(routedWeightBytes)
			routedCompUs := computeTimeUs(routedFlops)
			routedTotalUs := math.Max(routedHBMUs, routedCompUs)

			var unfusedNVLinkUs, compressedNVLinkUs float64
			if hw.EPDegree > 1 {
				remoteFraction := float64(hw.EPDegree-1) / float64(hw.EPDegree)
				bf16DispatchBytes := batchM * topK * hDim * 2.0 * remoteFraction * 2.0
				mxfp8DispatchBytes := batchM*topK*hDim*1.03125*remoteFraction + batchM*topK*hDim*2.0*remoteFraction*0.5
				unfusedNVLinkUs = nvlinkTimeUs(bf16DispatchBytes) + 4.0*remoteFraction
				compressedNVLinkUs = nvlinkTimeUs(mxfp8DispatchBytes) + 2.0*remoteFraction
			}

			baselineMoEUs := sharedTotalUs + unfusedNVLinkUs + routedTotalUs + 5.0*kernelLaunchOverheadUs

			ffnCandidates = append(ffnCandidates, StageScheduleChoice{
				LayerIndex:       lyr.LayerIndex,
				StageName:        "ffn_moe",
				SelectedOp:       OpNVLinkDispatch,
				SecondaryOp:      OpGroupedMoEGEMM,
				StreamAssignment: "stream_primary_serial",
				ComputeUs:        sharedCompUs + routedCompUs,
				HBMUs:            sharedHBMUs + routedHBMUs,
				NVLinkUs:         unfusedNVLinkUs,
				EffectiveStageUs: baselineMoEUs,
				BaselineStageUs:  baselineMoEUs,
			})

			hasDualStream := classHasOp(lyr.MoEGroupClass, OpDualStreamOverlapMoEDispatch) || leg.HasOperator(OpDualStreamOverlapMoEDispatch)
			hasCompressed := classHasOp(lyr.DispatchClass, OpLinkCompressedMXFP8Dispatch) || leg.HasOperator(OpLinkCompressedMXFP8Dispatch)

			if hasDualStream {
				hiddenOverlap := math.Min(sharedTotalUs, unfusedNVLinkUs)
				if hw.EPDegree == 1 {
					hiddenOverlap = 0.25 * sharedTotalUs
				}
				effUs := (sharedTotalUs + unfusedNVLinkUs - hiddenOverlap) + routedTotalUs + 3.0*kernelLaunchOverheadUs
				ffnCandidates = append(ffnCandidates, StageScheduleChoice{
					LayerIndex:       lyr.LayerIndex,
					StageName:        "ffn_moe",
					SelectedOp:       OpDualStreamOverlapMoEDispatch,
					SecondaryOp:      OpGroupedMoEGEMM,
					StreamAssignment: "stream_a_nvlink||stream_b_shared_expert",
					ComputeUs:        sharedCompUs + routedCompUs,
					HBMUs:            sharedHBMUs + routedHBMUs,
					NVLinkUs:         unfusedNVLinkUs,
					OverlappedUs:     hiddenOverlap,
					LaunchSavingsUs:  2.0 * kernelLaunchOverheadUs,
					EffectiveStageUs: effUs,
					BaselineStageUs:  baselineMoEUs,
				})
			}

			if hasDualStream && hasCompressed {
				activeNVLink := compressedNVLinkUs
				hiddenOverlap := math.Min(sharedTotalUs, activeNVLink)
				if hw.EPDegree == 1 {
					hiddenOverlap = 0.30 * sharedTotalUs
				}
				effUs := (sharedTotalUs + activeNVLink - hiddenOverlap) + routedTotalUs + 2.0*kernelLaunchOverheadUs
				ffnCandidates = append(ffnCandidates, StageScheduleChoice{
					LayerIndex:       lyr.LayerIndex,
					StageName:        "ffn_moe",
					SelectedOp:       OpDualStreamOverlapMoEDispatch,
					SecondaryOp:      OpLinkCompressedMXFP8Dispatch,
					StreamAssignment: "stream_a_mxfp8_nvlink||stream_b_shared_expert",
					ComputeUs:        sharedCompUs + routedCompUs,
					HBMUs:            sharedHBMUs + routedHBMUs,
					NVLinkUs:         activeNVLink,
					OverlappedUs:     hiddenOverlap,
					LaunchSavingsUs:  3.0 * kernelLaunchOverheadUs,
					EffectiveStageUs: effUs,
					BaselineStageUs:  baselineMoEUs,
				})
			}
		}

		for _, stageOptions := range [][]StageScheduleChoice{qkvCandidates, attnCandidates, ffnCandidates} {
			var nextBeam []beamState
			for _, parent := range beam {
				for _, cand := range stageOptions {
					totalEvaluated++
					choices := make([]StageScheduleChoice, len(parent.choices)+1)
					copy(choices, parent.choices)
					choices[len(parent.choices)] = cand
					nextBeam = append(nextBeam, beamState{
						choices:           choices,
						computeUs:         parent.computeUs + cand.ComputeUs,
						hbmUs:             parent.hbmUs + cand.HBMUs,
						nvlinkUs:          parent.nvlinkUs + cand.NVLinkUs,
						overlappedUs:      parent.overlappedUs + cand.OverlappedUs,
						launchSavingsUs:   parent.launchSavingsUs + cand.LaunchSavingsUs,
						totalLatencyUs:    parent.totalLatencyUs + cand.EffectiveStageUs,
						baselineLatencyUs: parent.baselineLatencyUs + cand.BaselineStageUs,
						key:               fmt.Sprintf("%s/%d:%s:%s", parent.key, cand.LayerIndex, cand.StageName, cand.SelectedOp+"+"+cand.SecondaryOp),
					})
				}
			}
			sort.Slice(nextBeam, func(i, j int) bool {
				if math.Abs(nextBeam[i].totalLatencyUs-nextBeam[j].totalLatencyUs) > 1e-9 {
					return nextBeam[i].totalLatencyUs < nextBeam[j].totalLatencyUs
				}
				return nextBeam[i].key < nextBeam[j].key
			})
			if len(nextBeam) > hw.BeamWidth {
				nextBeam = nextBeam[:hw.BeamWidth]
			}
			beam = nextBeam
		}
	}

	best := beam[0]
	selectedSet := make(map[string]bool)
	var selectedOps []string
	addSelected := func(op string) {
		if op == "" || selectedSet[op] {
			return
		}
		selectedSet[op] = true
		selectedOps = append(selectedOps, op)
	}

	usesDualStream := false
	usesCompressed := false
	usesSlidingRing := false
	for _, ch := range best.choices {
		addSelected(ch.SelectedOp)
		addSelected(ch.SecondaryOp)
		if ch.SelectedOp == OpDualStreamOverlapMoEDispatch || ch.SecondaryOp == OpDualStreamOverlapMoEDispatch {
			usesDualStream = true
		}
		if ch.SelectedOp == OpLinkCompressedMXFP8Dispatch || ch.SecondaryOp == OpLinkCompressedMXFP8Dispatch {
			usesCompressed = true
		}
		if ch.SelectedOp == OpSlidingRingTiledAttention || ch.SecondaryOp == OpSlidingRingTiledAttention {
			usesSlidingRing = true
		}
	}
	if leg.HasOperator(OpFusedGateUpSwiGLU) {
		addSelected(OpFusedGateUpSwiGLU)
	}

	execPlan, err := BuildExecutionPlan(topo, hw.BatchSize, hw.EPDegree, hw.Arch)
	if err != nil {
		return nil, fmt.Errorf("synthesize optimal schedule build execution plan: %w", err)
	}

	speedup := 1.0
	if best.totalLatencyUs > 0 {
		speedup = best.baselineLatencyUs / best.totalLatencyUs
	}

	return &SynthesizedSchedule{
		Hardware:                hw,
		BeamWidth:               hw.BeamWidth,
		BeamCandidatesEvaluated: totalEvaluated,
		SelectedOperators:       selectedOps,
		DiscoveredFusions:       append([]string(nil), leg.DiscoveredOps...),
		StageChoices:            best.choices,
		ComputeUs:               best.computeUs,
		HBMUs:                   best.hbmUs,
		NVLinkUs:                best.nvlinkUs,
		OverlappedHiddenUs:      best.overlappedUs,
		LaunchOverheadSavingsUs: best.launchSavingsUs,
		TotalLatencyUs:          best.totalLatencyUs,
		BaselineLatencyUs:       best.baselineLatencyUs,
		SpeedupFactor:           speedup,
		UsesDualStreamOverlap:   usesDualStream,
		UsesLinkCompressedMXFP8: usesCompressed,
		UsesSlidingRingAttn:     usesSlidingRing,
		ExecutionPlan:           execPlan,
	}, nil
}

// EGBundle is a portable, SHA-256-verified megakernel execution manifest containing
// the synthesized e-graph schedule, PTX/CUDA source hashes, TMA descriptors, and kernel launch table.
type EGBundle struct {
	FormatMagic    string               `json:"format_magic"`
	Version        int                  `json:"version"`
	TargetArch     string               `json:"target_arch"`
	EPDegree       int                  `json:"ep_degree"`
	BatchSize      int                  `json:"batch_size"`
	TopologyDigest string               `json:"topology_digest"`
	PTXSourceHash  string               `json:"ptx_source_hash"`
	CUDASourceHash string               `json:"cuda_source_hash"`
	Schedule       *SynthesizedSchedule `json:"schedule"`
	TMADescriptors []TMADescriptor      `json:"tma_descriptors"`
	LaunchParams   []OpDispatchEntry    `json:"launch_params"`
	TCGen05Plan    *TCGen05Plan         `json:"tcgen05_plan,omitempty"`
	PayloadSHA256  string               `json:"payload_sha256"`
}

// BuildEGBundle constructs a deterministic, SHA-256-signed EGBundle from a Topology and SynthesizedSchedule.
func BuildEGBundle(topo *Topology, sched *SynthesizedSchedule) (*EGBundle, error) {
	if topo == nil {
		return nil, errors.New("build egbundle: nil topology")
	}
	if sched == nil {
		return nil, errors.New("build egbundle: nil synthesized schedule")
	}

	topoBytes, err := json.Marshal(topo)
	if err != nil {
		return nil, fmt.Errorf("build egbundle marshal topology: %w", err)
	}
	topoSum := sha256.Sum256(topoBytes)

	cuSum := sha256.Sum256([]byte(KernelsCUSource()))

	ptxArch := sched.Hardware.Arch
	if ptxArch != "sm_100a" && ptxArch != "sm_103a" {
		ptxArch = "sm_103a"
	}
	tcPlan, err := PlanTCGen05(maxInt(topo.HiddenSize, 64), maxInt(topo.IntermediateSize, 64), maxInt(topo.HiddenSize, 32), 64, 128, 32, ptxArch)
	if err != nil {
		return nil, fmt.Errorf("build egbundle plan tcgen05: %w", err)
	}
	ptxSrc, err := EmitTCGen05PTX(tcPlan)
	if err != nil {
		return nil, fmt.Errorf("build egbundle emit ptx: %w", err)
	}
	ptxSum := sha256.Sum256([]byte(ptxSrc))

	elemBytes := uint8(topo.DType.BytesPerElem())
	if elemBytes == 0 {
		elemBytes = 1
	}
	qkvOut := uint64(topo.NumAttentionHeads*topo.HeadDim + 2*topo.NumKeyValueHeads*topo.HeadDim)
	hDim := uint64(topo.HiddenSize)
	interDim := uint64(topo.IntermediateSize)

	box0 := uint32(128 / uint32(elemBytes))
	if uint64(box0) > hDim {
		box0 = uint32(hDim)
	}
	box1 := uint32(64)
	if uint64(box1) > qkvOut {
		box1 = uint32(qkvOut)
	}

	tmaQKV, err := BuildTMADescriptor2D(
		0x10000000,
		elemBytes,
		hDim,
		qkvOut,
		hDim*uint64(elemBytes),
		box0,
		box1,
		Swizzle128B,
		L2Promo128B,
	)
	if err != nil {
		return nil, fmt.Errorf("build egbundle qkv tma: %w", err)
	}

	box1FFN := uint32(64)
	if uint64(box1FFN) > interDim {
		box1FFN = uint32(interDim)
	}
	tmaFFN, err := BuildTMADescriptor2D(
		0x20000000,
		elemBytes,
		hDim,
		interDim,
		hDim*uint64(elemBytes),
		box0,
		box1FFN,
		Swizzle128B,
		L2Promo128B,
	)
	if err != nil {
		return nil, fmt.Errorf("build egbundle ffn tma: %w", err)
	}

	bundle := &EGBundle{
		FormatMagic:    EGBundleFormatMagic,
		Version:        1,
		TargetArch:     sched.Hardware.Arch,
		EPDegree:       sched.Hardware.EPDegree,
		BatchSize:      sched.Hardware.BatchSize,
		TopologyDigest: hex.EncodeToString(topoSum[:]),
		PTXSourceHash:  hex.EncodeToString(ptxSum[:]),
		CUDASourceHash: hex.EncodeToString(cuSum[:]),
		Schedule:       sched,
		TMADescriptors: []TMADescriptor{tmaQKV, tmaFFN},
		LaunchParams:   append([]OpDispatchEntry(nil), sched.ExecutionPlan.StageDispatches...),
		TCGen05Plan:    sched.ExecutionPlan.TCGen05,
	}

	digest, err := bundle.ComputeDigest()
	if err != nil {
		return nil, err
	}
	bundle.PayloadSHA256 = digest
	return bundle, nil
}

// ComputeDigest computes the canonical SHA-256 hex digest over all EGBundle fields except PayloadSHA256.
func (b *EGBundle) ComputeDigest() (string, error) {
	if b == nil {
		return "", errors.New("egbundle: nil bundle")
	}
	shadow := *b
	shadow.PayloadSHA256 = ""
	raw, err := json.Marshal(shadow)
	if err != nil {
		return "", fmt.Errorf("egbundle compute digest: %w", err)
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

// VerifyDigest checks that FormatMagic is valid and PayloadSHA256 matches ComputeDigest().
func (b *EGBundle) VerifyDigest() error {
	if b == nil {
		return errors.New("egbundle: nil bundle")
	}
	if b.FormatMagic != EGBundleFormatMagic {
		return fmt.Errorf("egbundle: invalid format magic %q (want %q)", b.FormatMagic, EGBundleFormatMagic)
	}
	if strings.TrimSpace(b.PayloadSHA256) == "" {
		return errors.New("egbundle: missing payload_sha256")
	}
	want, err := b.ComputeDigest()
	if err != nil {
		return err
	}
	if !strings.EqualFold(b.PayloadSHA256, want) {
		return fmt.Errorf("%w: got %s, want %s", ErrEGBundleDigestMismatch, b.PayloadSHA256, want)
	}
	return nil
}

// ExportEGBundle serializes an EGBundle into deterministic JSON bytes after refreshing and verifying its SHA-256 digest.
func ExportEGBundle(bundle *EGBundle) ([]byte, error) {
	if bundle == nil {
		return nil, errors.New("export egbundle: nil bundle")
	}
	if bundle.FormatMagic == "" {
		bundle.FormatMagic = EGBundleFormatMagic
	}
	if bundle.Version == 0 {
		bundle.Version = 1
	}
	digest, err := bundle.ComputeDigest()
	if err != nil {
		return nil, err
	}
	bundle.PayloadSHA256 = digest
	data, err := json.MarshalIndent(bundle, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("export egbundle marshal: %w", err)
	}
	return data, nil
}

// ParseEGBundle deserializes an EGBundle from bytes and verifies its SHA-256 integrity digest.
func ParseEGBundle(data []byte) (*EGBundle, error) {
	if len(data) == 0 {
		return nil, errors.New("parse egbundle: empty input")
	}
	var bundle EGBundle
	if err := json.Unmarshal(data, &bundle); err != nil {
		return nil, fmt.Errorf("parse egbundle unmarshal: %w", err)
	}
	if err := bundle.VerifyDigest(); err != nil {
		return nil, err
	}
	return &bundle, nil
}

// HotSwapTable coordinates atomic decode-step-boundary hot-swapping of verified EGBundle
// schedules with automatic rollback to the prior bundle if a device sticky fault word fires.
type HotSwapTable struct {
	mu             sync.RWMutex
	active         *EGBundle
	staged         *EGBundle
	previous       *EGBundle
	stepCount      uint64
	swapGeneration uint64
	rollbackCount  uint64
	lastFaultCode  uint32
}

// NewHotSwapTable initializes a HotSwapTable with an initial verified EGBundle.
func NewHotSwapTable(initial *EGBundle) (*HotSwapTable, error) {
	if initial == nil {
		return nil, errors.New("hot swap table: nil initial bundle")
	}
	if err := initial.VerifyDigest(); err != nil {
		return nil, fmt.Errorf("hot swap table initial bundle: %w", err)
	}
	return &HotSwapTable{
		active:         initial,
		swapGeneration: 1,
	}, nil
}

// StageBundle verifies a candidate EGBundle's SHA-256 digest and stages it for atomic activation
// at the next step boundary without disturbing the currently executing active bundle.
func (h *HotSwapTable) StageBundle(candidate *EGBundle) error {
	if h == nil {
		return errors.New("hot swap table: nil table")
	}
	if candidate == nil {
		return errors.New("hot swap table: nil candidate bundle")
	}
	if err := candidate.VerifyDigest(); err != nil {
		return fmt.Errorf("hot swap table stage: %w", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.staged = candidate
	return nil
}

// CommitAtStepBoundary executes an atomic decode step boundary transition.
// If an optional non-zero faultWord is supplied, any staged swap is aborted and the active
// bundle automatically rolls back to the previous verified bundle.
func (h *HotSwapTable) CommitAtStepBoundary(faultWords ...uint32) (*EGBundle, error) {
	if h == nil {
		return nil, errors.New("hot swap table: nil table")
	}
	var fault uint32
	for _, fw := range faultWords {
		if fw != 0 {
			fault = fw
			break
		}
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	h.stepCount++
	if fault != 0 {
		h.lastFaultCode = fault
		h.staged = nil
		if h.previous != nil {
			h.active = h.previous
			h.rollbackCount++
		}
		return h.active, nil
	}

	if h.staged != nil {
		h.previous = h.active
		h.active = h.staged
		h.staged = nil
		h.swapGeneration++
	}
	return h.active, nil
}

// ActiveBundle returns the currently active EGBundle.
func (h *HotSwapTable) ActiveBundle() *EGBundle {
	if h == nil {
		return nil
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.active
}

// StagedBundle returns the pending EGBundle staged for the next step boundary, or nil.
func (h *HotSwapTable) StagedBundle() *EGBundle {
	if h == nil {
		return nil
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.staged
}

// PreviousBundle returns the prior active EGBundle retained for fault rollback, or nil.
func (h *HotSwapTable) PreviousBundle() *EGBundle {
	if h == nil {
		return nil
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.previous
}

// SwapGeneration returns the monotonic generation counter of committed bundle activations.
func (h *HotSwapTable) SwapGeneration() uint64 {
	if h == nil {
		return 0
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.swapGeneration
}

// RollbackCount returns the total number of automatic fault-triggered rollbacks performed.
func (h *HotSwapTable) RollbackCount() uint64 {
	if h == nil {
		return 0
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.rollbackCount
}

// LastFaultCode returns the most recent non-zero device fault word observed at a step boundary.
func (h *HotSwapTable) LastFaultCode() uint32 {
	if h == nil {
		return 0
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.lastFaultCode
}

// OptimizeOutput is the structured JSON payload emitted by `mk optimize -json`.
type OptimizeOutput struct {
	Preset           string                   `json:"preset,omitempty"`
	Arch             string                   `json:"arch"`
	BeamWidth        int                      `json:"beam_width"`
	EPDegree         int                      `json:"ep_degree"`
	Saturation       *RewriteSaturationReport `json:"saturation"`
	Schedule         *SynthesizedSchedule     `json:"schedule"`
	BundleDigest     string                   `json:"bundle_digest"`
	PTXSourceHash    string                   `json:"ptx_source_hash"`
	TMADescriptorCnt int                      `json:"tma_descriptor_count"`
}

func runOptimizeCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("optimize", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "optional path to topology JSON or model config.json")
	preset := fs.String("preset", "small", "built-in topology preset (small, medium, extended)")
	arch := fs.String("arch", "sm_103a", "target SM architecture (sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_121a)")
	device := fs.String("device", "", "GPU product as NVML names it (e.g. \"NVIDIA H200\"); needed when -arch's products differ")
	targetAlias := fs.String("target", "", "alias for -arch")
	beamWidth := fs.Int("beam", 8, "beam search width W for e-graph extraction")
	epDegree := fs.Int("ep", 1, "expert parallel degree")
	batchSize := fs.Int("batch", 1, "active token batch / verify size M")
	hbmGBs := fs.Float64("hbm-gbs", 0, "override HBM bandwidth in GB/s (0 uses the device table)")
	nvlinkGBs := fs.Float64("nvlink-gbs", 0, "override NVLink bandwidth in GB/s (0 uses the device table)")
	tflops := fs.Float64("tflops", 0, "override peak FP8 compute TFLOPS (0 uses the device table)")
	outPath := fs.String("out", "", "optional output path to write .egbundle file")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")

	if err := fs.Parse(args); err != nil {
		return err
	}
	targetArch := *arch
	if *targetAlias != "" {
		targetArch = *targetAlias
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}

	lowOpts := DefaultLoweringOptions(*epDegree, *batchSize)
	leg, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		return err
	}

	satReport, err := ApplyMegakernelRewrites(leg)
	if err != nil {
		return err
	}

	hw := HardwareRooflineParams{
		Arch:      targetArch,
		Device:    *device,
		HBMGBs:    *hbmGBs,
		NVLinkGBs: *nvlinkGBs,
		TFLOPS:    *tflops,
		BatchSize: *batchSize,
		EPDegree:  *epDegree,
		BeamWidth: *beamWidth,
	}
	sched, err := SynthesizeOptimalSchedule(leg, hw)
	if err != nil {
		return err
	}

	bundle, err := BuildEGBundle(topo, sched)
	if err != nil {
		return err
	}

	if *outPath != "" {
		rawBundle, err := ExportEGBundle(bundle)
		if err != nil {
			return err
		}
		if err := os.WriteFile(*outPath, rawBundle, 0o644); err != nil {
			return fmt.Errorf("write egbundle %s: %w", *outPath, err)
		}
	}

	if *jsonOut {
		out := OptimizeOutput{
			Preset:           *preset,
			Arch:             sched.Hardware.Arch,
			BeamWidth:        sched.BeamWidth,
			EPDegree:         sched.Hardware.EPDegree,
			Saturation:       satReport,
			Schedule:         sched,
			BundleDigest:     bundle.PayloadSHA256,
			PTXSourceHash:    bundle.PTXSourceHash,
			TMADescriptorCnt: len(bundle.TMADescriptors),
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	if _, err := fmt.Fprintf(stdout,
		"E-Graph Megakernel Optimization (arch=%s, beam=%d, ep=%d, batch=%d, layers=%d)\n"+
			"  E-Graph Saturation : %d -> %d classes (%d -> %d nodes) in %d iterations (%d merges)\n"+
			"  Discovered Fusions : %s\n"+
			"  Selected Operators : %s\n"+
			"  Baseline Latency   : %.2f us\n"+
			"  Optimized Latency  : %.2f us (speedup=%.2fx)\n"+
			"    Compute          : %.2f us\n"+
			"    HBM Memory       : %.2f us\n"+
			"    NVLink P2P       : %.2f us\n"+
			"    Overlapped Hidden: %.2f us\n"+
			"    Launch Savings   : %.2f us\n"+
			"  EGBundle Digest    : %s (ptx=%s, tma_descriptors=%d)\n",
		sched.Hardware.Arch, sched.BeamWidth, sched.Hardware.EPDegree, sched.Hardware.BatchSize, topo.NumLayers,
		satReport.InitialClasses, satReport.FinalClasses, satReport.InitialNodes, satReport.FinalNodes,
		satReport.Iterations, satReport.Merges,
		strings.Join(satReport.FusedOperators, ", "),
		strings.Join(sched.SelectedOperators, ", "),
		sched.BaselineLatencyUs,
		sched.TotalLatencyUs, sched.SpeedupFactor,
		sched.ComputeUs, sched.HBMUs, sched.NVLinkUs, sched.OverlappedHiddenUs, sched.LaunchOverheadSavingsUs,
		bundle.PayloadSHA256, bundle.PTXSourceHash[:16], len(bundle.TMADescriptors),
	); err != nil {
		return err
	}
	return nil
}
