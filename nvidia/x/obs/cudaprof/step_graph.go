package cudaprof

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

var (
	// ErrGraphNodesHidden reports that a CUDA graph launch emitted a
	// graph-envelope record (such as GRAPH_TRACE or GraphNodeID == 0) without
	// per-node kernel activity records.
	ErrGraphNodesHidden = errors.New("cudaprof: graph launch emitted envelope record with graph nodes hidden")

	// ErrGraphNodesCollapsed is an alias for [ErrGraphNodesHidden].
	ErrGraphNodesCollapsed = ErrGraphNodesHidden

	// ErrUnattributedGraphNode reports that a CUDA graph node activity record
	// could not be mapped back to its capture-time Do scope.
	ErrUnattributedGraphNode = errors.New("cudaprof: graph node record has no capture-scope attribution")
)

type graphRecordState int

const (
	graphRecordNone graphRecordState = iota
	graphRecordAttributedNode
	graphRecordUnattributedNode
	graphRecordCollapsed
)

func isGraphLaunchAPIName(name string) bool {
	return name == "cuGraphLaunch" ||
		name == "cuGraphLaunch_ptsz" ||
		name == "cudaGraphLaunch" ||
		name == "cudaGraphLaunch_ptsz"
}

func isGraphLaunchAPIRecord(r cuptix.ActivityRecord) bool {
	if isGraphLaunchAPIName(r.Name) {
		return true
	}
	switch r.Kind {
	case cupti.ActivityKindDriver:
		cbid := cupti.DriverTraceCBID(r.CallbackID)
		return cbid == cupti.DriverCBIDCuGraphLaunch ||
			cbid == cupti.DriverCBIDCuGraphLaunchPtsz ||
			cbid == cupti.DriverCBIDCuGraphLaunchWithArguments
	case cupti.ActivityKindRuntime:
		cbid := cupti.RuntimeTraceCBID(r.CallbackID)
		return cbid == cupti.RuntimeCBIDCudaGraphLaunchV10000 ||
			cbid == cupti.RuntimeCBIDCudaGraphLaunchPtszV10000
	default:
		return false
	}
}

func resolveGraphNodeFromConfig(r cuptix.ActivityRecord, cfg StepConfig) (uint64, bool) {
	if len(cfg.GraphNodeExternalIDs) > 0 {
		if r.GraphNodeID != 0 {
			if id := cfg.GraphNodeExternalIDs[r.GraphNodeID]; id != 0 {
				return id, true
			}
		}
		if r.SourceGraphNodeID != 0 {
			if id := cfg.GraphNodeExternalIDs[r.SourceGraphNodeID]; id != 0 {
				return id, true
			}
		}
	}
	return ResolveGraphNodeExternalID(r.GraphID, r.GraphNodeID, r.SourceGraphID, r.SourceGraphNodeID)
}

func resolveStepRecordAttribution(
	r cuptix.ActivityRecord, corrExtIDs []uint64,
	fromGraphLaunchAPI bool,
	labelsByExternalID map[uint64]map[string]string,
	stacksByExternalID map[uint64][]string,
	cfg StepConfig,
) (uint64, map[string]string, []string, graphRecordState) {
	isGraphRecord := fromGraphLaunchAPI || r.GraphID != 0 || r.GraphNodeID != 0 || r.SourceGraphID != 0 || r.SourceGraphNodeID != 0
	if isGraphRecord {
		if r.GraphNodeID == 0 && r.SourceGraphNodeID == 0 {
			return 0, nil, nil, graphRecordCollapsed
		}
		nodeExtID, ok := resolveGraphNodeFromConfig(r, cfg)
		if !ok || nodeExtID == 0 {
			return 0, nil, nil, graphRecordUnattributedNode
		}
		nodeLabels := labelsByExternalID[nodeExtID]
		if len(nodeLabels) == 0 || nodeLabels[cfg.OpLabel] == "" {
			return nodeExtID, nil, nil, graphRecordUnattributedNode
		}
		merged := make(map[string]string, len(nodeLabels)+2)
		for k, v := range nodeLabels {
			merged[k] = v
		}
		// Allow a replay-time Do scope around cuGraphLaunch to supply or override
		// the step label (and other non-op labels) while keeping the node's
		// capture-time op attribution.
		for _, id := range corrExtIDs {
			if lbls, ok := labelsByExternalID[id]; ok {
				for k, v := range lbls {
					if k == cfg.OpLabel {
						continue
					}
					merged[k] = v
				}
			}
		}
		var chosenStack []string
		if st, ok := stacksByExternalID[nodeExtID]; ok && len(st) > 0 {
			chosenStack = append([]string(nil), st...)
		} else {
			for _, id := range corrExtIDs {
				if st, ok := stacksByExternalID[id]; ok && len(st) > 0 {
					chosenStack = append([]string(nil), st...)
				}
			}
		}
		return nodeExtID, merged, chosenStack, graphRecordAttributedNode
	}

	var chosenID uint64
	var merged map[string]string
	var chosenStack []string

	for _, id := range corrExtIDs {
		if id == 0 {
			continue
		}
		chosenID = id
		if lbls, ok := labelsByExternalID[id]; ok && len(lbls) > 0 {
			if merged == nil {
				merged = make(map[string]string, len(lbls))
			}
			for k, v := range lbls {
				merged[k] = v
			}
		}
		if st, ok := stacksByExternalID[id]; ok && len(st) > 0 {
			chosenStack = append([]string(nil), st...)
		}
	}
	return chosenID, merged, chosenStack, graphRecordNone
}

type graphNodeKey struct {
	graphID uint32
	nodeID  uint64
}

// DefaultGraphNodeBudget is the default maximum number of graph node entries
// retained in the in-process correlation table. Override via
// [SetGraphNodeBudget] or the CUDAPROF_GRAPH_NODE_BUDGET environment variable.
const DefaultGraphNodeBudget = 16384

// GraphNodeTableStats reports the current capacity, occupancy, and drop count
// of the in-process CUDA graph node correlation table.
type GraphNodeTableStats struct {
	Budget  int
	Nodes   int
	Clones  int
	Dropped uint64
}

var (
	graphNodesMu       sync.RWMutex
	graphNodesByPair   = make(map[graphNodeKey]uint64)
	graphNodesByID     = make(map[uint64]uint64)
	graphNodeCloneFrom = make(map[uint64]uint64)
	graphNodeBudget    = DefaultGraphNodeBudget
	graphNodesDropped  uint64
)

func init() {
	if raw := strings.TrimSpace(os.Getenv("CUDAPROF_GRAPH_NODE_BUDGET")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			graphNodeBudget = n
		}
	}
}

// GraphNodeBudget returns the active maximum entry count for the in-process
// CUDA graph node correlation table.
func GraphNodeBudget() int {
	graphNodesMu.RLock()
	defer graphNodesMu.RUnlock()
	return graphNodeBudget
}

// SetGraphNodeBudget sets the maximum entry count for the in-process CUDA
// graph node correlation table. Non-positive values restore
// [DefaultGraphNodeBudget].
func SetGraphNodeBudget(n int) {
	if n <= 0 {
		n = DefaultGraphNodeBudget
	}
	graphNodesMu.Lock()
	graphNodeBudget = n
	graphNodesMu.Unlock()
}

// GraphNodeStats returns the current budget, occupancy, and dropped-entry count
// of the in-process CUDA graph node correlation table.
func GraphNodeStats() GraphNodeTableStats {
	graphNodesMu.RLock()
	defer graphNodesMu.RUnlock()
	return GraphNodeTableStats{
		Budget:  graphNodeBudget,
		Nodes:   len(graphNodesByID),
		Clones:  len(graphNodeCloneFrom),
		Dropped: graphNodesDropped,
	}
}

// RecordGraphNodeExternalID associates a CUDA graph node with the [Do] external
// correlation ID that was active when the node was captured or added.
func RecordGraphNodeExternalID(graphID uint32, nodeID uint64, externalID uint64) bool {
	if nodeID == 0 || externalID == 0 {
		return false
	}
	graphNodesMu.Lock()
	defer graphNodesMu.Unlock()
	if _, exists := graphNodesByID[nodeID]; !exists {
		if graphNodeBudget <= 0 || len(graphNodesByID) >= graphNodeBudget {
			graphNodesDropped++
			return false
		}
	}
	graphNodesByID[nodeID] = externalID
	if graphID != 0 {
		graphNodesByPair[graphNodeKey{graphID: graphID, nodeID: nodeID}] = externalID
	}
	return true
}

// RecordGraphNodeClone records that clonedNodeID (in clonedGraphID) was cloned
// from origNodeID (in origGraphID) during graph instantiation or cloning, and
// propagates any capture-time external correlation ID from origNodeID.
func RecordGraphNodeClone(clonedGraphID uint32, clonedNodeID uint64, origGraphID uint32, origNodeID uint64) bool {
	if clonedNodeID == 0 || origNodeID == 0 {
		return false
	}
	graphNodesMu.Lock()
	defer graphNodesMu.Unlock()
	if _, exists := graphNodeCloneFrom[clonedNodeID]; !exists {
		if graphNodeBudget <= 0 || len(graphNodeCloneFrom) >= graphNodeBudget {
			graphNodesDropped++
			return false
		}
	}
	graphNodeCloneFrom[clonedNodeID] = origNodeID
	extID := lookupGraphNodeLocked(origGraphID, origNodeID)
	if extID != 0 {
		graphNodesByID[clonedNodeID] = extID
		if clonedGraphID != 0 {
			graphNodesByPair[graphNodeKey{graphID: clonedGraphID, nodeID: clonedNodeID}] = extID
		}
	}
	return true
}

// GraphNodeExternalID returns the capture-time external correlation ID
// recorded for (graphID, nodeID) or its original capture node before cloning.
func GraphNodeExternalID(graphID uint32, nodeID uint64) (uint64, bool) {
	if nodeID == 0 {
		return 0, false
	}
	graphNodesMu.RLock()
	defer graphNodesMu.RUnlock()
	extID := lookupGraphNodeLocked(graphID, nodeID)
	return extID, extID != 0
}

// ResolveGraphNodeExternalID resolves the capture-time external correlation ID
// for a graph-launched activity record using its runtime (graphID, nodeID) or
// CUDA 13.4+ (sourceGraphID, sourceGraphNodeID).
func ResolveGraphNodeExternalID(graphID uint32, nodeID uint64, sourceGraphID uint32, sourceGraphNodeID uint64) (uint64, bool) {
	graphNodesMu.RLock()
	defer graphNodesMu.RUnlock()
	if nodeID != 0 {
		if extID := lookupGraphNodeLocked(graphID, nodeID); extID != 0 {
			return extID, true
		}
	}
	if sourceGraphNodeID != 0 {
		if extID := lookupGraphNodeLocked(sourceGraphID, sourceGraphNodeID); extID != 0 {
			return extID, true
		}
	}
	return 0, false
}

func lookupGraphNodeLocked(graphID uint32, nodeID uint64) uint64 {
	if nodeID == 0 {
		return 0
	}
	if graphID != 0 {
		if extID := graphNodesByPair[graphNodeKey{graphID: graphID, nodeID: nodeID}]; extID != 0 {
			return extID
		}
	}
	cur := nodeID
	for depth := 0; depth < 8 && cur != 0; depth++ {
		if extID := graphNodesByID[cur]; extID != 0 {
			return extID
		}
		cur = graphNodeCloneFrom[cur]
	}
	return 0
}

// BindGraphNode queries CUPTI for node's graph node ID (and graph's ID when
// graph is non-zero) and binds it to externalID. When externalID is zero, the
// active [Do] correlation ID for the current correlation kind is used.
func BindGraphNode(graph cupti.Graph, node cupti.GraphNode, externalID uint64) error {
	if node == 0 {
		return fmt.Errorf("cudaprof: nil graph node")
	}
	if externalID == 0 {
		kind := obsprofcore.CurrentCorrelationKind()
		if kind == cupti.ExternalCorrelationKindInvalid {
			kind = cupti.ExternalCorrelationKindCustom0
		}
		externalID, _ = ActiveExternalID(kind)
	}
	if externalID == 0 {
		return fmt.Errorf("cudaprof: no active external correlation ID for graph node")
	}
	nodeID, err := cupti.GetGraphNodeId(node)
	if err != nil {
		return fmt.Errorf("cudaprof: get graph node id: %w", err)
	}
	var graphID uint32
	if graph != 0 {
		graphID, _ = cupti.GetGraphId(graph)
	}
	if !RecordGraphNodeExternalID(graphID, nodeID, externalID) {
		return fmt.Errorf("cudaprof: graph node table full")
	}
	return nil
}

// ResetGraphNodes clears all recorded CUDA graph node correlation mappings.
func ResetGraphNodes() {
	graphNodesMu.Lock()
	defer graphNodesMu.Unlock()
	graphNodesByPair = make(map[graphNodeKey]uint64)
	graphNodesByID = make(map[uint64]uint64)
	graphNodeCloneFrom = make(map[uint64]uint64)
	graphNodesDropped = 0
}

// GraphNodeSnapshot returns a copy of all known nodeID -> externalID mappings,
// resolving cloned node chains.
func GraphNodeSnapshot() map[uint64]uint64 {
	graphNodesMu.RLock()
	defer graphNodesMu.RUnlock()
	out := make(map[uint64]uint64, len(graphNodesByID)+len(graphNodeCloneFrom))
	for nodeID, extID := range graphNodesByID {
		if extID != 0 {
			out[nodeID] = extID
		}
	}
	for clonedID := range graphNodeCloneFrom {
		if extID := lookupGraphNodeLocked(0, clonedID); extID != 0 {
			out[clonedID] = extID
		}
	}
	return out
}

// GraphNodeTracker subscribes to CUPTI resource callbacks for CUDA graph node
// creation and cloning so nodes created inside [Do] scopes (including stream
// capture) are automatically mapped to their capture-time external correlation IDs.
type GraphNodeTracker struct {
	sub *cuptix.Subscription
}

// StartGraphNodeTracker subscribes to CUPTI resource callbacks
// CbidResourceGraphnodeCreated and CbidResourceGraphnodeCloned and records
// capture-time external correlation IDs in the package graph node table.
func StartGraphNodeTracker(kind cupti.ExternalCorrelationKind) (*GraphNodeTracker, error) {
	if kind == cupti.ExternalCorrelationKindInvalid {
		kind = cupti.ExternalCorrelationKindCustom0
	}
	handler := cuptix.HandlerFunc(func(ev *cuptix.Event) {
		handleGraphResourceCallback(kind, ev)
	})
	sub, err := cuptix.Subscribe(
		cuptix.CallbackOptions{
			AllowReentrant: true,
			AllowMultiple:  false,
			Name:           "cudaprof-graph",
		},
		handler,
	)
	if err != nil {
		sub, err = cuptix.Subscribe(
			cuptix.CallbackOptions{
				AllowReentrant: true,
				AllowMultiple:  true,
				Name:           "cudaprof-graph",
			},
			handler,
		)
	}
	if err != nil {
		return nil, fmt.Errorf("cudaprof: start graph node tracker: %w", err)
	}
	if err := sub.EnableCallback(cupti.CbDomainResource, uint32(cupti.CbidResourceGraphnodeCreated), true); err != nil {
		_ = sub.Unsubscribe()
		return nil, fmt.Errorf("cudaprof: enable graph node created callback: %w", err)
	}
	if err := sub.EnableCallback(cupti.CbDomainResource, uint32(cupti.CbidResourceGraphnodeCloned), true); err != nil {
		_ = sub.Unsubscribe()
		return nil, fmt.Errorf("cudaprof: enable graph node cloned callback: %w", err)
	}
	return &GraphNodeTracker{sub: sub}, nil
}

// Close unsubscribes the CUPTI graph resource callback tracker.
func (t *GraphNodeTracker) Close() error {
	if t == nil || t.sub == nil {
		return nil
	}
	sub := t.sub
	t.sub = nil
	return sub.Unsubscribe()
}

func handleGraphResourceCallback(kind cupti.ExternalCorrelationKind, ev *cuptix.Event) {
	if ev == nil || ev.Res == nil || ev.Res.ResourceDescriptor == 0 {
		return
	}
	// Avoid Go's checkptr false positive when converting CUPTI's uintptr
	// ResourceDescriptor back to *cupti.GraphData.
	descPtr := *(*unsafe.Pointer)(unsafe.Pointer(&ev.Res.ResourceDescriptor))
	if descPtr == nil {
		return
	}
	gd := *(*cupti.GraphData)(descPtr)
	switch cupti.CallbackIdResource(ev.ID) {
	case cupti.CbidResourceGraphnodeCreated:
		if gd.Node == 0 {
			return
		}
		extID, ok := ActiveExternalID(kind)
		if !ok || extID == 0 {
			return
		}
		nodeID, err := cupti.GetGraphNodeId(gd.Node)
		if err != nil || nodeID == 0 {
			return
		}
		var graphID uint32
		if gd.Graph != 0 {
			graphID, _ = cupti.GetGraphId(gd.Graph)
		}
		RecordGraphNodeExternalID(graphID, nodeID, extID)

	case cupti.CbidResourceGraphnodeCloned:
		if gd.Node == 0 || gd.OriginalNode == 0 {
			return
		}
		clonedNodeID, err1 := cupti.GetGraphNodeId(gd.Node)
		origNodeID, err2 := cupti.GetGraphNodeId(gd.OriginalNode)
		if err1 != nil || err2 != nil || clonedNodeID == 0 || origNodeID == 0 {
			return
		}
		var clonedGraphID, origGraphID uint32
		if gd.Graph != 0 {
			clonedGraphID, _ = cupti.GetGraphId(gd.Graph)
		}
		if gd.OriginalGraph != 0 {
			origGraphID, _ = cupti.GetGraphId(gd.OriginalGraph)
		}
		RecordGraphNodeClone(clonedGraphID, clonedNodeID, origGraphID, origNodeID)
	}
}
