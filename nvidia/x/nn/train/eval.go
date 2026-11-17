package train

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync/atomic"

	irgraph "github.com/tmc/lib/nvidia/x/ir/graph"
	nnref "github.com/tmc/lib/nvidia/x/nn/ref"
)

// Activations records the forward values that one backward pass of a
// [BackwardResult] reads. [Forward] creates it and [Backward] consumes it.
//
// The saved buffers alias the values returned by [Forward] and the caller's
// input slices; they are not copied. Activations binds the result it was
// recorded for, the length of each buffer, and a SHA-256 digest of their
// contents, so [Backward] refuses buffers written after [Forward] instead of
// silently differentiating at the wrong point.
//
// Activations covers host buffers only. For native execution the saved
// device buffers must stay live and unwritten until the backward
// invocation completes, which this type does not observe.
type Activations struct {
	result   *BackwardResult
	saved    []savedActivation // ordered by forward node ID
	digest   [32]byte
	released atomic.Bool
}

type savedActivation struct {
	id    int    // forward node ID
	input string // backward graph input name
	data  []float32
}

// resultRecord freezes the executable backward graph and the roles assigned
// by Differentiate. Public descriptions may be detached snapshot copies, but
// cannot change those roles or the requested target set.
type resultRecord struct {
	backward         *irgraph.Snapshot
	digest           [32]byte
	seed             int
	loss             int // forward objective selected by Differentiate
	saved, gradients map[int]int
	names            map[int]string
}

// trainingLoss validates the objective against its private differentiation role.
func (res *BackwardResult) trainingLoss(node *irgraph.Node) (*irgraph.Node, error) {
	if res == nil || res.forward == nil || res.record == nil {
		return nil, fmt.Errorf("%w: backward result not created by Differentiate", ErrActivationsMismatch)
	}
	if !res.forward.Contains(node) || node.ID != res.record.loss {
		return nil, fmt.Errorf("%w: training loss is not the differentiated loss", ErrActivationsMismatch)
	}
	loss := res.forward.NodeByID(res.record.loss)
	if err := checkNodeMetadata("loss", node, loss); err != nil {
		return nil, err
	}
	if !sameNodeSemantics(node, loss, res.forward) {
		return nil, fmt.Errorf("%w: loss node semantics changed", ErrActivationsMismatch)
	}
	return loss, nil
}

func (res *BackwardResult) validateRecord() error {
	if res == nil || res.forward == nil || res.record == nil || res.BackwardGraph == nil {
		return fmt.Errorf("%w: incomplete backward result record", ErrActivationsMismatch)
	}
	r := res.record
	if len(res.ForwardNodes) != len(res.forward.Nodes()) || len(res.SavedActivations) != len(r.saved) || len(res.Gradients) != len(r.gradients) || len(res.TargetNames) != len(r.names) {
		return fmt.Errorf("%w: result record coverage changed", ErrActivationsMismatch)
	}
	for _, canonical := range res.forward.Nodes() {
		n := res.ForwardNodes[canonical.ID]
		if n == nil || !res.forward.Contains(n) || n.ID != canonical.ID || n.Name != canonical.Name || n.Kind != canonical.Kind || n.Type != canonical.Type || !slices.Equal(n.Shape, canonical.Shape) || !sameNodeSemantics(n, canonical, res.forward) {
			return fmt.Errorf("%w: forward metadata for node id %d changed", ErrActivationsMismatch, canonical.ID)
		}
	}
	check := func(role string, n *irgraph.Node, id int) error {
		if !r.backward.Contains(n) {
			return fmt.Errorf("%w: missing or foreign %s node", ErrActivationsMismatch, role)
		}
		canonical := r.backward.NodeByID(id)
		if err := checkNodeMetadata(role, n, canonical); err != nil {
			return err
		}
		if !sameNodeSemantics(n, canonical, r.backward) {
			return fmt.Errorf("%w: %s node semantics changed", ErrActivationsMismatch, role)
		}
		return nil
	}
	if err := check("seed", res.LossGradInput, r.seed); err != nil {
		return err
	}
	for id, input := range r.saved {
		if err := check("saved input", res.SavedActivations[id], input); err != nil {
			return err
		}
	}
	for id, gradient := range r.gradients {
		if res.TargetNames[id] != r.names[id] {
			return fmt.Errorf("%w: target name for node id %d changed", ErrActivationsMismatch, id)
		}
		if err := check("gradient", res.Gradients[id], gradient); err != nil {
			return err
		}
	}
	current, err := res.BackwardGraph.Snapshot()
	if err != nil {
		return fmt.Errorf("%w: backward graph is invalid: %w", ErrActivationsMismatch, err)
	}
	if digestSnapshot(current) != r.digest {
		return fmt.Errorf("%w: backward graph semantics changed", ErrActivationsMismatch)
	}
	for _, n := range current.Nodes() {
		if !r.backward.Contains(n) {
			return fmt.Errorf("%w: backward graph identity changed", ErrActivationsMismatch)
		}
	}
	return nil
}

// Source locations are attribution. All executable node metadata is part of
// the captured contract, using float bits as digestSnapshot does.
func sameNodeSemantics(a, b *irgraph.Node, snapshot *irgraph.Snapshot) bool {
	if a.Op != b.Op || a.Layout != b.Layout || a.Effect != b.Effect || a.Axis != b.Axis ||
		!slices.Equal(a.Strides, b.Strides) || !slices.Equal(a.Axes, b.Axes) || !slices.Equal(a.Perm, b.Perm) ||
		!slices.Equal(a.SliceStarts, b.SliceStarts) || !slices.Equal(a.SliceEnds, b.SliceEnds) || !slices.Equal(a.SliceSteps, b.SliceSteps) ||
		len(a.Inputs) != len(b.Inputs) || len(a.ConstValues) != len(b.ConstValues) {
		return false
	}
	if (a.StorageAlias == nil) != (b.StorageAlias == nil) || a.StorageAlias != nil && (a.StorageAlias.ID != b.StorageAlias.ID || !snapshot.Contains(a.StorageAlias)) {
		return false
	}
	for i, in := range a.Inputs {
		canonical := b.Inputs[i]
		if !snapshot.Contains(in) || in.ID != canonical.ID || in.Name != canonical.Name || in.Kind != canonical.Kind || in.Type != canonical.Type || !slices.Equal(in.Shape, canonical.Shape) {
			return false
		}
	}
	for i, value := range a.ConstValues {
		if math.Float32bits(value) != math.Float32bits(b.ConstValues[i]) {
			return false
		}
	}
	return true
}

func digestActivations(saved []savedActivation) [32]byte {
	h := sha256.New()
	var buf [8]byte
	for _, a := range saved {
		binary.LittleEndian.PutUint64(buf[:], uint64(a.id))
		h.Write(buf[:])
		binary.LittleEndian.PutUint64(buf[:], uint64(len(a.data)))
		h.Write(buf[:])
		for _, v := range a.data {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(v))
			h.Write(buf[:4])
		}
	}
	var sum [32]byte
	h.Sum(sum[:0])
	return sum
}

// digestSnapshot hashes the executable graph contract in stable node-ID order.
// Source locations are attribution only and do not change computation.
func digestSnapshot(snap *irgraph.Snapshot) [32]byte {
	h := sha256.New()
	var buf [8]byte
	writeInt := func(v int) {
		binary.LittleEndian.PutUint64(buf[:], uint64(int64(v)))
		h.Write(buf[:])
	}
	writeCount := func(n int) { writeInt(n) }
	writeString := func(s string) {
		writeCount(len(s))
		h.Write([]byte(s))
	}
	writeInts := func(values []int) {
		writeCount(len(values))
		for _, v := range values {
			writeInt(v)
		}
	}

	h.Write([]byte("cudaautograd/cudair-snapshot/v1"))
	nodes := snap.Nodes()
	writeCount(len(nodes))
	for _, n := range nodes {
		writeInt(n.ID)
		writeString(n.Name)
		writeInt(int(n.Kind))
		writeString(n.Op)
		writeCount(len(n.Inputs))
		for _, in := range n.Inputs {
			writeInt(in.ID)
		}
		writeInts(n.Shape)
		writeInt(int(n.Type))
		writeInt(int(n.Layout))
		writeInts(n.Strides)
		writeInt(int(n.Effect))
		if n.StorageAlias == nil {
			writeInt(0)
		} else {
			writeInt(1)
			writeInt(n.StorageAlias.ID)
		}
		writeCount(len(n.ConstValues))
		for _, v := range n.ConstValues {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(v))
			h.Write(buf[:4])
		}
		writeInts(n.Axes)
		writeInts(n.Perm)
		writeInts(n.SliceStarts)
		writeInts(n.SliceEnds)
		writeInts(n.SliceSteps)
		writeInt(n.Axis)
	}
	outputs := snap.Outputs()
	writeCount(len(outputs))
	for _, out := range outputs {
		writeInt(out.ID)
	}

	var digest [32]byte
	copy(digest[:], h.Sum(nil))
	return digest
}

// Forward evaluates g on the CPU and records the activations that the
// backward pass of res reads. It returns the value of every non-input node,
// keyed by node name, and the activations to pass to [Backward]. Distinct
// non-input nodes must have distinct names; an ambiguous name returns an
// error with no values or activation record.
//
// The graph g must retain the executable semantics res was derived from;
// Forward reports [ErrActivationsMismatch] if any node or output differs.
// Evaluation uses the retained immutable snapshot. A saved buffer whose
// length differs from its forward node at differentiation time is reported
// as [ErrSavedActivationStale].
// Public result metadata must retain its captured identities, types, shapes,
// roles and target coverage; drift reports [ErrActivationsMismatch].
func Forward(res *BackwardResult, g *irgraph.Graph, inputs map[string][]float32) (map[string][]float32, *Activations, error) {
	if res == nil || res.forward == nil {
		return nil, nil, fmt.Errorf("%w: backward result not created by Differentiate", ErrActivationsMismatch)
	}
	if g == nil {
		return nil, nil, errors.New("cudaautograd: nil forward graph")
	}
	if err := res.validateRecord(); err != nil {
		return nil, nil, err
	}
	if len(g.Nodes()) != len(res.forward.Nodes()) {
		return nil, nil, fmt.Errorf("%w: forward graph node set changed", ErrActivationsMismatch)
	}
	for _, n := range g.Nodes() {
		if n == nil {
			return nil, nil, fmt.Errorf("%w: forward graph contains a nil node", ErrActivationsMismatch)
		}
		if !res.forward.Contains(n) {
			return nil, nil, fmt.Errorf("%w: forward node %s (id %d) is not from the differentiated graph", ErrActivationsMismatch, n.Name, n.ID)
		}
	}
	current, err := g.Snapshot()
	if err != nil {
		return nil, nil, fmt.Errorf("%w: current forward graph is invalid: %w", ErrActivationsMismatch, err)
	}
	if digestSnapshot(current) != res.forwardDigest {
		for id := range res.SavedActivations {
			want := res.forward.NodeByID(id)
			got := current.NodeByID(id)
			if want != nil && got != nil && want.NumElements() != got.NumElements() {
				return nil, nil, fmt.Errorf("%w: %w: saved node %s changed length from %d to %d", ErrActivationsMismatch, ErrSavedActivationStale, want.Name, want.NumElements(), got.NumElements())
			}
		}
		return nil, nil, fmt.Errorf("%w: forward graph semantics changed after differentiation", ErrActivationsMismatch)
	}

	values, valuesByID, err := evaluateForward(res.forward, inputs)
	if err != nil {
		return nil, nil, err
	}

	saved := make([]savedActivation, 0, len(res.SavedActivations))
	for id, in := range res.SavedActivations {
		fwd := res.forward.NodeByID(id)
		if fwd == nil {
			return nil, nil, fmt.Errorf("%w: saved node id %d not in forward snapshot", ErrActivationsMismatch, id)
		}
		var data []float32
		if fwd.Kind == irgraph.KindInput {
			data = inputs[fwd.Name]
		} else {
			data = valuesByID[id]
		}
		if len(data) != fwd.NumElements() {
			return nil, nil, fmt.Errorf("%w: %s has %d elements, want %d", ErrSavedActivationStale, fwd.Name, len(data), fwd.NumElements())
		}
		saved = append(saved, savedActivation{id: id, input: in.Name, data: data})
	}
	slices.SortFunc(saved, func(a, b savedActivation) int { return a.id - b.id })
	acts := &Activations{result: res, saved: saved, digest: digestActivations(saved)}
	return values, acts, nil
}

// EvaluateForward executes the forward graph on CPU and returns non-input node
// values keyed by name, including intermediate nodes. Distinct non-input nodes
// must have distinct names; an ambiguous name returns an error and a nil map.
func EvaluateForward(g *irgraph.Graph, inputs map[string][]float32) (map[string][]float32, error) {
	if g == nil {
		return nil, errors.New("cudaautograd: nil forward graph")
	}
	snap, err := g.Snapshot()
	if err != nil {
		return nil, fmt.Errorf("cudaautograd: forward snapshot failed: %w", err)
	}
	values, _, err := evaluateForward(snap, inputs)
	return values, err
}

// evaluateForward checks that the name-keyed result can represent every
// non-input node before evaluating the snapshot. Input names are not projected.
func evaluateForward(snap *irgraph.Snapshot, inputs map[string][]float32) (map[string][]float32, map[int][]float32, error) {
	names := make(map[string]int, len(snap.Nodes()))
	for _, n := range snap.Nodes() {
		if n.Kind == irgraph.KindInput {
			continue
		}
		if id, ok := names[n.Name]; ok && id != n.ID {
			return nil, nil, fmt.Errorf("cudaautograd: forward name %q is shared by nodes %d and %d", n.Name, id, n.ID)
		}
		names[n.Name] = n.ID
	}
	valuesByID, err := nnref.EvaluateSnapshotAll(snap, inputs)
	if err != nil {
		return nil, nil, err
	}
	values := make(map[string][]float32, len(names))
	for _, n := range snap.Nodes() {
		if n.Kind != irgraph.KindInput {
			values[n.Name] = valuesByID[n.ID]
		}
	}
	return values, valuesByID, nil
}

// Backward evaluates the backward graph of res on the CPU using activations
// recorded by [Forward] for the same res, and returns the gradient of each
// target keyed by forward node ID.
//
// Backward consumes acts once it has matched them to res, including when it
// then refuses them: a second call with the same activations reports
// [ErrSavedActivationStale] ("already consumed"), as does any saved buffer
// written since [Forward] ("changed after forward"). Nil arguments and
// activations recorded for a different result report
// [ErrActivationsMismatch] and do not consume acts.
// For a matched, unused record, result metadata is checked before saved buffer
// contents. Invalid metadata reports ErrActivationsMismatch and consumes acts.
func Backward(res *BackwardResult, acts *Activations) (map[int][]float32, error) {
	switch {
	case res == nil:
		return nil, fmt.Errorf("%w: nil backward result", ErrActivationsMismatch)
	case acts == nil:
		return nil, fmt.Errorf("%w: nil activations", ErrActivationsMismatch)
	case acts.result != res:
		return nil, fmt.Errorf("%w: activations recorded for a different backward result", ErrActivationsMismatch)
	}
	if acts.released.Swap(true) {
		return nil, fmt.Errorf("%w: activations already consumed", ErrSavedActivationStale)
	}
	if err := res.validateRecord(); err != nil {
		return nil, err
	}
	// Digest and evaluate the same private copies, so a buffer cannot
	// change between the check and its use. A caller writing a saved
	// buffer concurrently with Backward is a data race regardless; this
	// copy is defensive and no test exercises it.
	saved := make([]savedActivation, len(acts.saved))
	for i, a := range acts.saved {
		saved[i] = savedActivation{id: a.id, input: a.input, data: slices.Clone(a.data)}
	}
	if digestActivations(saved) != acts.digest {
		return nil, fmt.Errorf("%w: saved buffers changed after forward evaluation", ErrSavedActivationStale)
	}

	bwdInputs := make(map[string][]float32, len(saved)+1)
	bwdInputs[res.LossGradInput.Name] = []float32{1.0}
	for _, a := range saved {
		bwdInputs[a.input] = a.data
	}
	bwdOutputs, err := nnref.EvaluateSnapshot(res.record.backward, bwdInputs)
	if err != nil {
		return nil, fmt.Errorf("cudaautograd: backward graph evaluation failed: %w", err)
	}

	grads := make(map[int][]float32, len(res.Gradients))
	for targetID, gradNode := range res.Gradients {
		val, ok := bwdOutputs[gradNode.Name]
		if !ok {
			return nil, fmt.Errorf("cudaautograd: missing output gradient for %q", gradNode.Name)
		}
		grads[targetID] = val
	}
	return grads, nil
}
