package lower

import "github.com/tmc/lib/nvidia/x/tile/mega"

const pdlEntry = mega.CUDALowerPDLEntry

// AddPDLEntry forwards to [mega.AddPDLEntry].
func AddPDLEntry(src string) (string, []string, error) {
	return mega.AddPDLEntry(src)
}
