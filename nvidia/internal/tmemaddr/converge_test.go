package tmemaddr

import (
	"strings"
	"testing"
)

func TestCheckCUDAConvergence(t *testing.T) {
	const prog = `
EG_DEV void st(uint32_t taddr, float v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(taddr), "r"(__float_as_uint(v)) : "memory");
}
EG_DEV void st_row(int warp, uint32_t col, float v) {
    st(((uint32_t)(32 * (warp & 3)) << 16) | col, v);
}
__global__ void k(int M, const float* in) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = tid;
    BODY
}
`
	tests := []struct {
		name string
		body string
		bad  bool
	}{
		{"unconditional", "st_row(warp, 0, in[row]);", false},
		{"first warp", "if (threadIdx.x < 32) st_row(warp, 0, 0);", false},
		{"first lanes", "if (threadIdx.x < 16) st_row(warp, 0, 0);", true},
		{"warp condition", "if (warp * 32 < M) st_row(warp, 0, row < M ? in[row] : 0.0f);", false},
		{"row condition", "if (row < M) st_row(warp, 0, in[row]);", true},
		{"row condition braces", "if (row < M) {\n for (int c = 0; c < 4; ++c) st_row(warp, c, in[row]);\n}", true},
		{"nested braceless", "if (row < M) for (int c = 0; c < 4; ++c) st_row(warp, c, in[row]);", true},
		{"else branch", "if (lane == 0) M = 1; else st_row(warp, 0, 0);", true},
		{"after the statement", "if (lane == 0) M = 1;\n st_row(warp, 0, 0);", false},
		{"early return", "if (row >= M) return;\n st_row(warp, 0, in[row]);", true},
		{"warp early return", "if (warp >= 2) return;\n st_row(warp, 0, in[row]);", false},
		{"lane loop", "for (int i = lane; i < 4; i += 32) st_row(warp, i, 0);", true},
		{"uniform loop", "for (int i = 0; i < M; ++i) st_row(warp, i, 0);", false},
		{"while", "int i = tid; while (i < M) { st_row(warp, 0, 0); i += 128; }", true},
		{"continue before", "for (int c = 0; c < M; ++c) { if (in[row] != in[row]) continue; st_row(warp, c, 0); }", true},
		{"continue after", "for (int c = 0; c < M; ++c) { st_row(warp, c, 0); if (in[row] != in[row]) continue; M--; }", false},
		{"break after", "for (int c = 0; c < M; ++c) { st_row(warp, c, 0); if (in[row + c] < 0) break; }", true},
		{"break in inner loop", "for (int c = 0; c < M; ++c) { for (int j = 0; j < 4; ++j) if (lane == j) break; st_row(warp, c, 0); }", false},
		{"lane switch", "switch (lane) { case 0: st_row(warp, 0, 0); break; }", true},
		{"break in switch", "for (int c = 0; c < M; ++c) { switch (lane) { case 0: break; } st_row(warp, c, 0); }", false},
		{"uniform continue", "for (int c = 0; c < M; ++c) { if (warp == 1) continue; st_row(warp, c, 0); }", false},
		{"lambda return", "auto f = [&]() { if (lane) return; };\n f();\n st_row(warp, 0, 0);", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n, bad, err := CheckCUDAConvergence(strings.Replace(prog, "BODY", tt.body, 1))
			if err != nil {
				t.Fatal(err)
			}
			if n < 2 {
				t.Fatalf("checked %d sites, want at least 2", n)
			}
			var inK []Site
			for _, s := range bad {
				if s.Func == "k" {
					inK = append(inK, s)
				} else {
					t.Errorf("reported %v outside k", s)
				}
			}
			if got := len(inK) > 0; got != tt.bad {
				t.Errorf("divergent = %v, want %v (%v)", got, tt.bad, inK)
			}
		})
	}
}
