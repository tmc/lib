package mega

import (
	"fmt"
	"strings"
)

// EmitCUDALowerRowKernelCUDA returns the kernel source (without Prelude):
// __global__ void Name(int rows, inputs..., outputs and their indices...).
// When cluster is set, it also includes [ClusterPrelude], Name_cluster and
// Name_wide.
func EmitCUDALowerRowKernelCUDA(
	name string,
	d, block, slots int,
	cluster, hasWide bool,
	params []string,
	body string,
	clusterCUDA, wideCUDA func() (string, error),
) (string, error) {
	var b strings.Builder
	if cluster || slots > 0 {
		b.WriteString(ClusterPrelude)
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "// %s: row kernel over rows of %d values.\n", name, d)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", block, name, strings.Join(params, ",\n    "))
	b.WriteString(body)
	b.WriteString("}\n")
	if cluster {
		csrc, err := clusterCUDA()
		if err != nil {
			return "", err
		}
		b.WriteString("\n")
		b.WriteString(csrc)
		if hasWide {
			wsrc, err := wideCUDA()
			if err != nil {
				return "", err
			}
			b.WriteString("\n")
			b.WriteString(wsrc)
		}
	}
	return b.String(), nil
}
