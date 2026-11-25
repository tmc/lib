package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestCommKind(t *testing.T) {
	tests := []struct {
		ev   timeline.Event
		want string
	}{
		{timeline.Event{Subtype: "kernel", Name: "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"}, "NCCL"},
		{timeline.Event{Subtype: "kernel", Name: "ncclKernel_AllGather_RING_LL_Sum_int8_t"}, "NCCL"},
		{timeline.Event{Subtype: "kernel", Name: "ncclDevKernel_AllReduce_Sum_bf16_NVLS_SIMPLE(ncclDevKernelArgsStorage<4096ul>)"}, "NCCL"},
		{timeline.Event{Subtype: "kernel", Name: "ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)"}, "NCCL"},
		{timeline.Event{Subtype: "kernel", Name: "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)"}, "NCCL"},
		{timeline.Event{Subtype: "kernel", Name: "nvshmemi_proxy_progress_kernel"}, "NVSHMEM"},
		{timeline.Event{Subtype: "kernel", Name: "rankgroup_allreduce_f32"}, "collective"},
		{timeline.Event{Subtype: "kernel", Name: "nvshmemi_transfer_rma_kernel"}, "NVSHMEM"},
		{timeline.Event{Subtype: "kernel", Name: "multimem_collectives"}, "NVLink multicast"},
		{timeline.Event{Subtype: "kernel", Name: "allreduce_residual_rmsnorm"}, "collective"},
		{timeline.Event{Subtype: "kernel", Name: "eg_reduce_scatter_bf16"}, "collective"},
		{timeline.Event{Subtype: "memcpy", Name: "memcpy", CopyKind: uint8(cupti.ActivityMemcpyKindPtop)}, "peer copy"},
		{timeline.Event{Subtype: "memcpy", Name: "memcpy", CopyKind: uint8(cupti.ActivityMemcpyKindDtod)}, ""},
		{timeline.Event{Subtype: "kernel", Name: "gemm_bf16_tn"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "rmsnorm_reduce"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "ds4_moe_expert_dispatch"}, ""},

		// DeepEP Itanium C++ mangled names.
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep9intranode8dispatchILi32ELb0EEEvPiiPKvS4_Pfi"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep9internode7combineILi64ELb1EEEvPvPKvPKfi"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep12internode_ll8dispatchILi128ELi32EEEvPvPKvPKlPiii"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep12internode_ll7combineILi128ELi32EEEvPvPKvPKfi"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep9intranode22cached_notify_dispatchILi32EEEvPKiPiS4_i"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep9internode21cached_notify_combineILi32EEEvPKiPiS4_i"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN7deep_ep9intranode15notify_dispatchILi32EEEvPKiPiS4_i"}, "EP dispatch"},

		// DeepEP demangled and C-symbol names.
		{timeline.Event{Subtype: "kernel", Name: "void deep_ep::intranode::dispatch<32, false>(int*, int, void const*)"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "void deep_ep::internode::combine<64, true>(void*, void const*)"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "deep_ep::internode_ll::dispatch<128, 32>()"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "deep_ep::internode_ll::combine<128, 32>()"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "low_latency_dispatch"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "low_latency_combine"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "cached_notify_dispatch"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "cached_notify_combine"}, "EP combine"},

		// SGLang all-to-all MoE kernels (mangled and demangled).
		{timeline.Event{Subtype: "kernel", Name: "_ZN6sglang3moe17alltoall_dispatchILi64EEEvPvPKvi"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "_ZN6sglang3moe16alltoall_combineILi64EEEvPvPKvi"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "sglang_moe_a2a_dispatch_bf16"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "sglang_moe_a2a_combine_bf16"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "moe_all_to_all_dispatch_kernel"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "moe_all_to_all_combine_kernel"}, "EP combine"},
		{timeline.Event{Subtype: "kernel", Name: "ep_dispatch_kernel"}, "EP dispatch"},
		{timeline.Event{Subtype: "kernel", Name: "ep_combine_kernel"}, "EP combine"},

		// Negative local-MoE and lookalike cases must remain compute.
		{timeline.Event{Subtype: "kernel", Name: "moe_align_block_size_kernel"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "fused_moe_kernel"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "moe_permute_tokens_dispatch"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "moe_unpermute_combine"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "local_moe_expert_combine"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "sleep_dispatch_kernel"}, ""},
		{timeline.Event{Subtype: "kernel", Name: "step_combine_kernel"}, ""},
	}
	for _, tt := range tests {
		if got := commKind(tt.ev); got != tt.want {
			t.Errorf("commKind(%s %q) = %q, want %q", tt.ev.Subtype, tt.ev.Name, got, tt.want)
		}
	}
}

func TestSummarizeCommunication(t *testing.T) {
	// Stream 1 computes 0-100 and 150-200. Stream 2 all-reduces 50-180,
	// so 100-150 is exposed. Stream 1 then idles 200-250 and all-reduces
	// 250-300 with nothing else running.
	streams := map[uint32][]timeline.Event{
		1: {
			{Subtype: "kernel", Name: "gemm", Start: 0, End: 100},
			{Subtype: "kernel", Name: "gemm", Start: 150, End: 200},
			{Subtype: "kernel", Name: "ncclDevKernel_AllReduce", Start: 250, End: 300},
		},
		2: {
			{Subtype: "kernel", Name: "ncclDevKernel_AllReduce", Start: 50, End: 180},
		},
	}
	s, ok := summarizeCommunication(streams)
	if !ok {
		t.Fatal("no communication found")
	}
	want := commSummary{span: 300, comm: 180, compute: 150, exposed: 100, idleBeforeComm: 50}
	if s.span != want.span || s.comm != want.comm || s.compute != want.compute || s.exposed != want.exposed || s.idleBeforeComm != want.idleBeforeComm {
		t.Errorf("summary = span %d comm %d compute %d exposed %d idleBeforeComm %d; want %+v", s.span, s.comm, s.compute, s.exposed, s.idleBeforeComm, want)
	}
	if len(s.kernels) != 1 || s.kernels[0].count != 2 || s.kernels[0].exposed != 100 {
		t.Errorf("kernels = %+v, want one kernel, 2 launches, 100 exposed", s.kernels)
	}
	if _, ok := summarizeCommunication(map[uint32][]timeline.Event{1: {{Subtype: "kernel", Name: "gemm", Start: 0, End: 10}}}); ok {
		t.Error("compute-only timeline reported communication")
	}
}

// commCapture is a capture of one rank: a GEMM, then an exposed all-reduce
// after an idle gap, repeated.
func commCapture() *obsprofcore.Capture {
	var samples []*profile.Sample
	start := uint64(1_000_000)
	for i := 0; i < 4; i++ {
		samples = append(samples,
			microKernelSample("gemm_bf16_tn", 7, start, start+300_000, 2*i+1),
			microKernelSample("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 7, start+1_400_000, start+2_000_000, 2*i+2))
		start += 2_000_000
	}
	return &obsprofcore.Capture{Profile: &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     samples,
	}}
}

func TestAuditCommunication(t *testing.T) {
	report, err := Analyze(commCapture())
	if err != nil {
		t.Fatal(err)
	}
	var exposed, idle *Item
	for i := range report.Items {
		it := &report.Items[i]
		switch {
		case it.Category == CategoryCommunication:
			exposed = it
		case strings.HasPrefix(it.Finding, "The device was idle"):
			idle = it
		}
		if strings.Contains(it.Finding, "ncclDevKernel") && it.Category != CategoryCommunication {
			t.Errorf("communication kernel reported as %s: %s", it.Category, it.Finding)
		}
	}
	if exposed == nil {
		t.Fatalf("no exposed communication finding; items:\n%s", report.Markdown())
	}
	if exposed.DeviceTimeNanos != 2_400_000 || exposed.EvidenceLevel != EvidenceObserved {
		t.Errorf("exposed = %d ns, %s; want 2400000 ns observed", exposed.DeviceTimeNanos, exposed.EvidenceLevel)
	}
	if idle == nil {
		t.Fatalf("no idle finding; items:\n%s", report.Markdown())
	}
	if !strings.Contains(idle.Finding, "peer wait, not an unexplained stall") {
		t.Errorf("idle finding does not separate peer wait:\n%s", idle.Finding)
	}
}

func TestAuditCommunicationDeepEP(t *testing.T) {
	var samples []*profile.Sample
	start := uint64(1_000_000)
	for i := 0; i < 3; i++ {
		samples = append(samples,
			microKernelSample("gemm_bf16_tn", 7, start, start+200_000, 3*i+1),
			microKernelSample("_ZN7deep_ep12internode_ll8dispatchILi128ELi32EEEvPvPKvPKlPiii", 7, start+250_000, start+550_000, 3*i+2),
			microKernelSample("_ZN7deep_ep12internode_ll7combineILi128ELi32EEEvPvPKvPKfi", 7, start+600_000, start+900_000, 3*i+3),
		)
		start += 1_000_000
	}
	cap := &obsprofcore.Capture{Profile: &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     samples,
	}}
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	var exposed *Item
	for i := range report.Items {
		if report.Items[i].Rule == "exposed-comm" {
			exposed = &report.Items[i]
			break
		}
	}
	if exposed == nil {
		t.Fatalf("expected exposed-comm finding for DeepEP dispatch/combine; items:\n%s", report.Markdown())
	}
	if exposed.DeviceTimeNanos != 1_800_000 {
		t.Errorf("exposed = %d ns, want 1800000 ns", exposed.DeviceTimeNanos)
	}
	if !strings.Contains(exposed.Finding, "EP dispatch") || !strings.Contains(exposed.Finding, "EP combine") {
		t.Errorf("exposed finding should distinguish EP dispatch and EP combine:\n%s", exposed.Finding)
	}
}

func TestCommKindNameFlashInferTRTLLM(t *testing.T) {
	tests := []struct {
		name string
		want string
	}{
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a19moeA2ACombineKernelILNS1_22MoeA2ACombineQuantModeE1ELi128EEEvPv",
			want: "EP combine",
		},
		{
			name: "tensorrt_llm::kernels::moe_a2a::moeA2ACombineKernel<tensorrt_llm::kernels::moe_a2a::MoeA2ACombineQuantMode::FP8>",
			want: "EP combine",
		},
		{
			name: "moeA2ACombineKernel<MoeA2ACombineQuantMode::NONE>",
			want: "EP combine",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a20moeA2ADispatchKernelILi128EEEvPv",
			want: "EP dispatch",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a27moeA2APrepareDispatchKernelEv",
			want: "",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a26moeA2APrepareCombineKernelEv",
			want: "",
		},
		{
			name: "moeA2APrepareDispatchKernel",
			want: "",
		},
		{
			name: "moeA2APrepareCombineKernel",
			want: "",
		},
		{
			name: "moe_alltoall_prepare_dispatch",
			want: "",
		},
		{
			name: "moe_alltoall_prepare_combine",
			want: "",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a29moeA2ASanitizeExpertIdsKernelEv",
			want: "EP dispatch",
		},
		{
			name: "moeA2ASanitizeExpertIdsKernel",
			want: "EP dispatch",
		},
		{
			name: "tensorrt_llm::kernels::moe_a2a::sanitize_expert_ids",
			want: "EP dispatch",
		},
	}
	for _, tc := range tests {
		if got := commKindName(tc.name); got != tc.want {
			t.Errorf("commKindName(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}
}
