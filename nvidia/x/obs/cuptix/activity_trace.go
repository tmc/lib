package cuptix

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/cupti"
	host_perfetto "github.com/tmc/lib/nvidia/x/host/perfetto"
)

// WriteRecord writes a complete activity on a caller-defined Perfetto track.
// The caller must assign separate tracks to overlapping activities and define
// their descriptors. origin is a CUPTI timestamp shared by all records in the
// trace; subtracting it does not establish alignment with other clock domains.
// Use a standalone trace containing only records with that origin. This writer
// does not emit clock synchronization packets for merging with host traces.
// Incomplete records are rejected before writing any trace data.
func WriteRecord(w *host_perfetto.Writer, track uint64, origin uint64, r ActivityRecord) error {
	return WriteRecordWithCallstack(w, track, origin, r, 0)
}

// WriteRecordWithCallstack writes an activity with an interned submission or
// scope-entry stack. callstack must have been returned by w.InternCallstack;
// zero writes no stack. The stack describes host provenance, not GPU execution.
// Extra annotations describe caller-supplied context; they do not alter the record.
func WriteRecordWithCallstack(w *host_perfetto.Writer, track uint64, origin uint64, r ActivityRecord, callstack uint64, extra ...host_perfetto.DebugAnnotation) error {
	if w == nil {
		return errors.New("cuptiactivity: nil trace writer")
	}
	if !r.Complete || r.Start == 0 || r.End < r.Start || r.Start < origin {
		return errors.New("cuptiactivity: invalid activity timestamps")
	}
	name := r.Name
	if r.DisplayName != "" {
		name = r.DisplayName
	}
	if name == "" {
		name = r.Kind.String()
	}
	annotations := []host_perfetto.DebugAnnotation{
		host_perfetto.NewStringAnnotation("timestamp_domain", "cupti-relative"),
		host_perfetto.NewUintAnnotation("timestamp_origin_ns", origin),
		host_perfetto.NewUintAnnotation("correlation_id", uint64(r.CorrelationID)),
		host_perfetto.NewUintAnnotation("device_id", uint64(r.DeviceID)),
		host_perfetto.NewUintAnnotation("context_id", uint64(r.ContextID)),
		host_perfetto.NewUintAnnotation("stream_id", uint64(r.StreamID)),
		host_perfetto.NewUintAnnotation("process_id", uint64(r.ProcessID)),
		host_perfetto.NewUintAnnotation("thread_id", uint64(r.ThreadID)),
		host_perfetto.NewUintAnnotation("callback_id", uint64(r.CallbackID)),
		host_perfetto.NewUintAnnotation("return_value", uint64(r.ReturnValue)),
		host_perfetto.NewUintAnnotation("bytes", r.Bytes),
	}
	if r.DisplayName != "" {
		annotations = append(annotations, host_perfetto.NewStringAnnotation("raw_symbol", r.Name))
	}
	if r.Kind == cupti.ActivityKindConcurrentKernel {
		for i, axis := range []string{"x", "y", "z"} {
			annotations = append(annotations,
				host_perfetto.NewIntAnnotation("grid_"+axis, int64(r.Grid[i])),
				host_perfetto.NewIntAnnotation("block_"+axis, int64(r.Block[i])))
		}
		annotations = append(annotations,
			host_perfetto.NewIntAnnotation("grid_id", r.GridID),
			host_perfetto.NewUintAnnotation("registers_per_thread", uint64(r.RegistersPerThread)),
			host_perfetto.NewIntAnnotation("static_shared_memory_bytes", int64(r.StaticSharedMemory)),
			host_perfetto.NewIntAnnotation("dynamic_shared_memory_bytes", int64(r.DynamicSharedMemory)),
			host_perfetto.NewUintAnnotation("local_memory_per_thread_bytes", uint64(r.LocalMemoryPerThread)),
			host_perfetto.NewUintAnnotation("local_memory_total_bytes", r.LocalMemoryTotal),
			host_perfetto.NewUintAnnotation("launch_type", uint64(r.LaunchType)))
		if r.Queued != 0 {
			annotations = append(annotations, host_perfetto.NewUintAnnotation("queued_ns", r.Queued))
		}
		if r.Submitted != 0 {
			annotations = append(annotations, host_perfetto.NewUintAnnotation("submitted_ns", r.Submitted))
		}
	}
	if r.Kind == cupti.ActivityKindMemcpy {
		annotations = append(annotations,
			host_perfetto.NewUintAnnotation("copy_kind", uint64(r.CopyKind)),
			host_perfetto.NewUintAnnotation("runtime_correlation_id", uint64(r.RuntimeCorrelationID)),
			host_perfetto.NewUintAnnotation("copy_count", r.CopyCount),
			host_perfetto.NewUintAnnotation("source_memory_kind", uint64(r.SourceMemoryKind)),
			host_perfetto.NewUintAnnotation("destination_memory_kind", uint64(r.DestinationMemoryKind)))
	}
	if r.Kind == cupti.ActivityKindConcurrentKernel || r.Kind == cupti.ActivityKindMemcpy || r.Kind == cupti.ActivityKindMemset {
		annotations = append(annotations,
			host_perfetto.NewUintAnnotation("graph_id", uint64(r.GraphID)),
			host_perfetto.NewUintAnnotation("graph_node_id", r.GraphNodeID),
			host_perfetto.NewBoolAnnotation("device_launched", r.DeviceLaunched))
		if r.SourceGraphID != 0 {
			annotations = append(annotations, host_perfetto.NewUintAnnotation("source_graph_id", uint64(r.SourceGraphID)))
		}
		if r.SourceGraphNodeID != 0 {
			annotations = append(annotations, host_perfetto.NewUintAnnotation("source_graph_node_id", r.SourceGraphNodeID))
		}
	}
	if r.Kind == cupti.ActivityKindSynchronization {
		annotations = append(annotations,
			host_perfetto.NewUintAnnotation("synchronization_type", uint64(r.Synchronization)),
			host_perfetto.NewUintAnnotation("cuda_event_id", uint64(r.CudaEventID)),
			host_perfetto.NewUintAnnotation("cuda_event_sync_id", r.CudaEventSyncID))
	}
	annotations = append(annotations, extra...)
	if err := w.WriteSliceBeginWithCallstack(track, r.Start-origin, name, "cupti", annotations, callstack); err != nil {
		return fmt.Errorf("cuptiactivity: write activity start: %w", err)
	}
	if err := w.WriteSliceEnd(track, r.End-origin); err != nil {
		return fmt.Errorf("cuptiactivity: write activity end: %w", err)
	}
	return nil
}
