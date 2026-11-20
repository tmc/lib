package hostemu

import (
	"slices"
	"testing"
)

func TestInstrumentSharedMemory(t *testing.T) {
	tests := []struct {
		in, want string
	}{
		{"__shared__ float s[8];", "EG_EMU_SHARED(float, s, [8]);"},
		{"__shared__ unsigned int s_stop[2];", "EG_EMU_SHARED(unsigned int, s_stop, [2]);"},
		{"__shared__ float s_acc[8][128];", "EG_EMU_SHARED(float, s_acc, [8][128]);"},
		{"__shared__ __align__(16) uint64_t full[2];", "EG_EMU_SHARED(uint64_t, full, [2]);"},
		{"__shared__ uint64_t bar;", "__shared__ uint64_t bar;"},
		{"float* ring = (float*)eg_emu_dynamic_smem();", "eg_emu_smem_ptr<float> ring(reinterpret_cast<float*>(eg_emu_dynamic_smem()));"},
		{"float* ring = (float*)(eg_emu_dynamic_smem());", "eg_emu_smem_ptr<float> ring(reinterpret_cast<float*>(eg_emu_dynamic_smem()));"},
		{"uint32_t* s = reinterpret_cast<uint32_t*>(eg_emu_dynamic_smem());", "eg_emu_smem_ptr<uint32_t> s(reinterpret_cast<uint32_t*>(eg_emu_dynamic_smem()));"},
		{"__shared__ unsigned char ring[64]; float* r = reinterpret_cast<float*>(ring);", "EG_EMU_SHARED(unsigned char, ring, [64]); float* r = reinterpret_cast<float*>((void*)ring);"},
		{"extern __shared__ float dyn[];", "eg_emu_smem_ptr<float> dyn(reinterpret_cast<float*>(eg_emu_dynamic_smem()));"},
	}
	for _, tt := range tests {
		if got := instrumentSharedMemory(tt.in); got != tt.want {
			t.Errorf("instrumentSharedMemory(%q)\n got %q\nwant %q", tt.in, got, tt.want)
		}
	}
}

func TestHazardReportRaces(t *testing.T) {
	rep := &HazardReport{Hazards: []Hazard{
		{Kind: HazardSharedRace, CTA: 1, Thread: 64, PeerTID: 32, Offset: 8,
			Detail: "read-after-write shared memory race at byte offset 8 between reader thread 64 (warp 2) and writer thread 32 (warp 1): no happens-before edge",
			tags:   "read-after-write"},
		{Kind: HazardDSMEMBeforeWait, CTA: 1, Detail: "mapped peer CTA rank 0 shared memory before cluster_wait"},
		{Kind: HazardSharedRace, Thread: 0, PeerTID: 0, Offset: 128,
			Detail: "write-after-write shared memory race at byte offset 128 between writer bulk copy issued by thread 0 and writer bulk copy issued by thread 0: no happens-before edge",
			tags:   "write-after-write,copy"},
	}}
	want := []Race{
		{Conflict: "read-after-write", CTA: 1, Offset: 8, Thread: 64, Peer: 32, Detail: rep.Hazards[0].Detail},
		{Conflict: "write-after-write", Offset: 128, Copy: true, Detail: rep.Hazards[2].Detail},
	}
	if got := rep.Races(); !slices.Equal(got, want) {
		t.Errorf("Races() = %+v\nwant %+v", got, want)
	}
	if got := (*HazardReport)(nil).Races(); got != nil {
		t.Errorf("nil report: Races() = %v, want nil", got)
	}
}
