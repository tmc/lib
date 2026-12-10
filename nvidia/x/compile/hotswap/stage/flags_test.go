package stage

import "testing"

func TestAllowedFlag(t *testing.T) {
	for _, tt := range []struct {
		flag string
		want bool
	}{
		{"-O3", true},
		{"-g0", true},
		{"-std=c++17", true},
		{"--std=c++20", true},
		{"--fmad=false", true},
		{"--extra-device-vectorization", true},
		{"-arch=sm_121", true},
		{"-fpack-struct=1", true},
		{"-Wall", true},
		{"-DVERSION=1", true},
		{"-I/usr/include", true},
		{"-L/usr/lib", true},
		{"-lcuda", true},
		{"", false},
		{"x.c", false},
		{"-o/tmp/x", false},
		{"-o", false},
		{"-o=x", false},
		{"--output-file=/tmp/x", false},
		{"-fplugin=/tmp/p.so", false},
		{"-MMD", false},
		{"-MF", false},
		{"-MF/tmp/d", false},
		{"-Wl,-o,/tmp/x", false},
		{"-Wp,-MD,/tmp/d", false},
		{"-include=/arbitrary", false},
		{"-c", false},
		{"-E", false},
		{"-S", false},
		{"-save-temps", false},
		{"-fdump-tree-all", false},
		{"-xc", false},
	} {
		if got := allowedFlag(tt.flag); got != tt.want {
			t.Errorf("allowedFlag(%q) = %v, want %v", tt.flag, got, tt.want)
		}
	}
}
