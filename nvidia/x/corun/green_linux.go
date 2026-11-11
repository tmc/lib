//go:build linux

package corun

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudagreen"
)

// PartitionSMs returns the SM count that partition i's green context
// reports to the driver, not the count p's plan asked for.
func PartitionSMs(p *cudagreen.Partitions, i int) (int, error) {
	if i < 0 || i >= len(p.Plan.Partitions) {
		return 0, fmt.Errorf("corun: partition %d of %d", i, len(p.Plan.Partitions))
	}
	res, err := p.GreenCtx(i).DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return 0, fmt.Errorf("corun: partition %d sm resource: %w", i, err)
	}
	return int(res.Sm().SmCount), nil
}
