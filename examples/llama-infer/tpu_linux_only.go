//go:build !linux && tpu

//hostgate:refuse

package main

// The TPU backend (engine_tpu.go) runs PJRT on linux only. On other
// systems the tpu tag would drop the serving code the native engine
// needs, so refuse the combination here rather than with a list of
// undefined names.
var _ = tpuBackendRequiresLinux
