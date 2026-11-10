package hoststate

import (
	"fmt"
	"strconv"
	"strings"
)

// parseLoadavg parses the Linux /proc/loadavg format,
// "0.50 0.60 0.70 3/1234 5678", where 3 is the number of runnable
// threads.
func parseLoadavg(s *State, text string) error {
	f := strings.Fields(text)
	if len(f) < 4 {
		return fmt.Errorf("loadavg %q: too few fields", text)
	}
	var err error
	for i, p := range []*float64{&s.Load1, &s.Load5, &s.Load15} {
		if *p, err = strconv.ParseFloat(f[i], 64); err != nil {
			return fmt.Errorf("loadavg %q: %w", text, err)
		}
	}
	run, _, ok := strings.Cut(f[3], "/")
	if !ok {
		return fmt.Errorf("loadavg %q: no runnable/total field", text)
	}
	if s.Runnable, err = strconv.Atoi(run); err != nil {
		return fmt.Errorf("loadavg %q: %w", text, err)
	}
	return nil
}
