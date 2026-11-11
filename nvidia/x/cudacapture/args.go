package cudacapture

import (
	"encoding/hex"
	"fmt"
)

// KernelArgs holds the parameter bytes one kernel launch was made with, as
// the native agent copied them at the launch's API entry. It is present only
// when the capture asked for arguments (CUDAPROF_ARGS).
//
// Hex is the device-side parameter layout: the extra buffer as the target
// passed it (Path "extra"), or each parameter placed at its offset (Path
// "params"), with padding and absent parameters as zero. FullSize is the
// layout's length before the agent's per-launch bound; a Hex shorter than
// that was cut by the bound.
//
// Params is the layout the driver reported, which says which bytes are real.
// It is nil when the layout is unknown, and then Absent (no bytes at all) or
// LayoutAbsent (bytes, but no way to split them) says why. A pointer argument
// is its own value: the agent never reads what it points at.
type KernelArgs struct {
	Path         string        `json:"path"`
	Hex          string        `json:"hex"`
	FullSize     uint64        `json:"full_size"`
	Params       []KernelParam `json:"params,omitempty"`
	ParamsBeyond bool          `json:"params_beyond,omitempty"`
	Absent       string        `json:"absent,omitempty"`
	LayoutAbsent string        `json:"layout_absent,omitempty"`

	// Graph is set for a kernel a graph replay launched: the snapshot of
	// its node's parameters the bytes come from.
	Graph *GraphNodeArgs `json:"graph,omitempty"`
}

// GraphNodeArgs says where a replayed kernel's arguments were set. A graph
// kernel launches with no launch call of its own: the agent copies its
// node's parameters at the host call that set them, the graph's
// instantiation or a later update of the executable graph, and the kernel
// takes the latest of those before its replay's cuGraphLaunch, by
// correlation id.
//
// Snapshot numbers the agent's snapshots from 1. Event is "instantiate",
// "set_params" or "node_set_params", and Correlation is the id of the API
// call it names. NodeID is the CUPTI id of the executable graph's node, the
// one its kernel records carry as GraphNodeID, and TemplateNodeID that of
// the node it was instantiated from. ToolsID is the driver's
// cuGraphNodeGetToolsId for the node, where the driver has it (CUDA 13.1
// and later). Function is the node's CUfunction or CUkernel handle, and the
// geometry is the node's own.
type GraphNodeArgs struct {
	Snapshot       uint64    `json:"snapshot"`
	Event          string    `json:"event"`
	Correlation    uint32    `json:"correlation"`
	ExecID         uint32    `json:"exec_id"`
	NodeID         uint64    `json:"node_id"`
	TemplateNodeID uint64    `json:"template_node_id"`
	ToolsID        *uint64   `json:"tools_id,omitempty"`
	Function       uint64    `json:"function"`
	ModuleID       uint32    `json:"module_id,omitempty"`
	Grid           [3]uint32 `json:"grid"`
	Block          [3]uint32 `json:"block"`
	SharedMemory   uint32    `json:"shared_memory"`
}

// KernelParam is one parameter of a kernel's device-side layout. Offset and
// Size are nil when the driver could not report them; Absent names why the
// parameter's bytes are not in the image.
type KernelParam struct {
	Index  int     `json:"index"`
	Offset *uint64 `json:"offset,omitempty"`
	Size   *uint64 `json:"size,omitempty"`
	Absent string  `json:"absent,omitempty"`
}

// Bytes returns the launch's parameter image.
func (a KernelArgs) Bytes() ([]byte, error) {
	b, err := hex.DecodeString(a.Hex)
	if err != nil {
		return nil, fmt.Errorf("decode kernel argument bytes: %w", err)
	}
	return b, nil
}

// Param returns the bytes of parameter i, by the layout. It fails for a
// parameter the agent recorded as absent, for one the layout does not
// describe, and for one that lies outside the image, rather than returning
// bytes that are not the argument.
func (a KernelArgs) Param(i int) ([]byte, error) {
	if a.Params == nil {
		reason := a.Absent
		if reason == "" {
			reason = a.LayoutAbsent
		}
		return nil, fmt.Errorf("parameter %d: layout unknown (%s)", i, reason)
	}
	if i < 0 || i >= len(a.Params) {
		return nil, fmt.Errorf("parameter %d: layout has %d parameters", i, len(a.Params))
	}
	p := a.Params[i]
	if p.Absent != "" {
		return nil, fmt.Errorf("parameter %d: absent (%s)", i, p.Absent)
	}
	if p.Offset == nil || p.Size == nil {
		return nil, fmt.Errorf("parameter %d: no offset or size", i)
	}
	b, err := a.Bytes()
	if err != nil {
		return nil, err
	}
	off, size := *p.Offset, *p.Size
	if off > uint64(len(b)) || size > uint64(len(b))-off {
		return nil, fmt.Errorf("parameter %d: bytes %d-%d outside the %d-byte image", i, off, off+size, len(b))
	}
	return b[off : off+size], nil
}
