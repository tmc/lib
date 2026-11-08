package driver

import "testing"

func TestRestoredEnumValues(t *testing.T) {
	for _, tt := range []struct {
		name      string
		got, want int64
	}{
		{"graph upload", int64(GraphInstantiateFlagUpload), 2},
		{"graph device launch", int64(GraphInstantiateFlagDeviceLaunch), 4},
		{"graph priority", int64(GraphInstantiateFlagUseNodePriority), 8},
		{"cluster dimension", int64(LaunchAttributeClusterDimension), 4},
		{"launch completion", int64(LaunchAttributeLaunchCompletionEvent), 12},
		{"shared memory mode", int64(LaunchAttributeSharedMemoryMode), 18},
		{"hardware decompression", int64(PointerAttributeIsHwDecompressCapable), 21},
		{"compute 100a", int64(TargetCompute100A), 0x10000 + 100},
		{"compute 107", int64(TargetCompute107), 107},
		{"compute 107a", int64(TargetCompute107A), 0x10000 + 107},
		{"compute 107f", int64(TargetCompute107F), 0x20000 + 107},
		{"compute 120f", int64(TargetCompute120F), 0x20000 + 120},
		{"rubin dsmem locality", int64(ClusterSchedulingPolicyRubinDsmemLocality), 3},
		{"lightweight coredump", int64(CoredumpLightweightFlags), int64(CoredumpSkipNonrelocatedElfImages | CoredumpSkipGlobalMemory | CoredumpSkipSharedMemory | CoredumpSkipLocalMemory | CoredumpSkipConstbankMemory | CoredumpSkipTensorMemory)},
	} {
		if tt.got != tt.want {
			t.Errorf("%s=%d want %d", tt.name, tt.got, tt.want)
		}
	}
}

func TestRubinEnumNames(t *testing.T) {
	for _, tt := range []struct {
		value interface{ String() string }
		want  string
	}{
		{TargetCompute107, "TargetCompute107"},
		{TargetCompute107A, "TargetCompute107A"},
		{TargetCompute107F, "TargetCompute107F"},
		{ClusterSchedulingPolicyRubinDsmemLocality, "ClusterSchedulingPolicyRubinDsmemLocality"},
	} {
		if got := tt.value.String(); got != tt.want {
			t.Errorf("String() = %q, want %q", got, tt.want)
		}
	}
}
