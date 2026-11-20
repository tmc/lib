package hostemu

import "testing"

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
