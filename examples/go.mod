module github.com/tmc/lib/examples

go 1.27.0

require (
	github.com/tmc/lib/nvidia v0.1.0
	golang.org/x/sys v0.48.0
)

replace github.com/tmc/lib/nvidia => ../nvidia
