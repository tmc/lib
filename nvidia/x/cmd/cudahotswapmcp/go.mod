module github.com/tmc/lib/nvidia/x/cmd/cudahotswapmcp

go 1.27.0

require (
	github.com/modelcontextprotocol/go-sdk v1.8.0
	github.com/tmc/lib/nvidia v0.0.0
)

require (
	github.com/ebitengine/purego v0.11.0 // indirect
	github.com/google/jsonschema-go v0.4.3 // indirect
	github.com/google/pprof v0.0.0-20260906184651-6331bc6350fe // indirect
	github.com/ianlancetaylor/demangle v0.0.0-20250417193237-f615e6bd150b // indirect
	github.com/segmentio/asm v1.1.3 // indirect
	github.com/segmentio/encoding v0.5.4 // indirect
	github.com/tmc/lib/ebpfhost v0.0.0 // indirect
	github.com/tmc/lib/egraphcore v0.0.0 // indirect
	github.com/yosida95/uritemplate/v3 v3.0.2 // indirect
	golang.org/x/oauth2 v0.35.0 // indirect
	golang.org/x/sync v0.23.0 // indirect
	golang.org/x/sys v0.48.0 // indirect
	golang.org/x/time v0.15.0 // indirect
)

replace github.com/tmc/lib/nvidia => ../../..

replace github.com/tmc/lib/egraphcore => ../../../../egraphcore

replace github.com/tmc/lib/ebpfhost => ../../../../ebpfhost

replace github.com/tmc/lib/gguf => ../../../../gguf
