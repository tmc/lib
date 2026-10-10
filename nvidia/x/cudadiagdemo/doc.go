// Package cudadiagdemo demonstrates Go GPU submission-delay diagnosis and regression trial flows.
//
// It integrates workload attribution (cudaworkload), continuous flight recording and
// incident escalation (cudaflightrecorder), evidence-admitted bottleneck diagnosis (cudadiag),
// and reproducible regression trials (cudaregress).
//
// The service fixture handles concurrent GPU requests under three controlled execution modes:
// baseline, host submission delay, and device bottleneck. Time accounting strictly separates
// delay before native API entry from time inside the native API, and verifies target OS
// thread scheduling evidence against the executing thread.
package cudadiagdemo
