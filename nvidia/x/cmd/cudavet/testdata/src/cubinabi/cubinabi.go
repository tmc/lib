package cubinabi

//cuda:cubin missing.cubin // want "cubinabi: read"
func MissingCubin() {}

// LaunchOK has no //cuda:cubin directive and passes cleanly.
func LaunchOK() {}
