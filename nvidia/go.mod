// GOWORK=off is unsupported until the sibling v0.1.0 module tags ship on origin;
// use a workspace (see ./all.bash and nvidia/README.md).
module github.com/tmc/lib/nvidia

go 1.27.0

require (
	github.com/ebitengine/purego v0.11.0
	github.com/google/pprof v0.0.0-20260906184651-6331bc6350fe
	github.com/ianlancetaylor/demangle v0.0.0-20250417193237-f615e6bd150b
	github.com/tmc/lib/ebpfhost v0.1.0
	github.com/tmc/lib/egraphcore v0.1.0
	github.com/tmc/lib/gguf v0.1.0
	golang.org/x/sys v0.48.0
)
