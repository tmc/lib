package main

import (
	"context"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestCheckSharedHazards(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	const source = `__global__ void k(float *out) {
		__shared__ float tile[2];
		tile[threadIdx.x] = threadIdx.x + 1;
		%s
		out[threadIdx.x] = tile[threadIdx.x ^ 1];
	}`
	spec := cudakorrect.HostEmuSpec{
		Launch:  "eg_emu_launch(dim3(1,1,1), dim3(2,1,1), 0, k, out)",
		Outputs: []cudakorrect.HostEmuOutput{{Name: "out", WantF32: []float32{2, 1}}},
	}
	for _, test := range []struct{ name, sync, want string }{
		{"unordered", "", "shared-memory check observed"},
		{"ordered", "__syncthreads();", ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			src := strings.Replace(source, "%s", test.sync, 1)
			err := checkSharedHazards(context.Background(), spec, src)
			if test.want == "" {
				if err != nil {
					t.Fatal(err)
				}
			} else if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("checkSharedHazards = %v, want %q", err, test.want)
			}
		})
	}
}
