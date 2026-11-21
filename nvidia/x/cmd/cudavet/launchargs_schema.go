package main

import (
	"crypto/sha256"
	"encoding/hex"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
)

type recordedLaunchABI struct {
	version int
	digest  string
	entry   string
	schema  kernel.Schema
}

// peerReduceABI records the fixed PTX module passed to driver.ModuleLoadData
// by peerReduce in x/fabric/nvl72/fabric_transport.go. The trailing NUL is not
// part of the PTX digest. Only count and widths are used for launch comparison.
var peerReduceABI = recordedLaunchABI{
	version: 1,
	digest:  "c6d789640c099a3305d0ae1a446b84a92f7525aab46f77e4c7d9c5977485e059",
	entry:   "add_u32",
	schema: kernel.Schema{
		Params: []kernel.Param{
			{Name: "dst", Type: "u64", ByteWidth: 8, Alignment: 8, Offset: 0},
			{Name: "src", Type: "u64", ByteWidth: 8, Alignment: 8, Offset: 8},
			{Name: "n", Type: "u32", ByteWidth: 4, Alignment: 4, Offset: 16},
		},
		TotalParamBytes: 24,
	},
}

func recordedPTXLayout(target launchgo.Target, record recordedLaunchABI) []int {
	if record.version != 1 || target.Kind != "ptx" || target.Digest != record.digest ||
		target.Symbol != record.entry || record.schema.Validate() != nil {
		return nil
	}
	sum := sha256.Sum256([]byte(target.Source))
	if hex.EncodeToString(sum[:]) != record.digest {
		return nil
	}
	module, err := ptx.ParseString(target.Source)
	if err != nil || module.AddressSize != 64 {
		return nil
	}
	var entry *ptx.Kernel
	for _, k := range module.Kernels {
		if k.Entry && k.Body && k.Name == record.entry {
			if entry != nil {
				return nil
			}
			entry = k
		}
	}
	if entry == nil || len(entry.Params) != len(record.schema.Params) {
		return nil
	}
	widths := make([]int, len(entry.Params))
	for i, actual := range entry.Params {
		p := record.schema.Params[i]
		if actual.Space != "param" || actual.Name != p.Name || actual.Type != p.Type || actual.Size != 0 {
			return nil
		}
		switch actual.Type {
		case "u32":
			widths[i] = 4
		case "u64":
			widths[i] = 8
		default:
			return nil
		}
		if p.ByteWidth != widths[i] || actual.Align != 0 && actual.Align != p.Alignment {
			return nil
		}
	}
	return widths
}
