package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type launchShape struct {
	Grid  [3]uint32 `json:"grid"`
	Block [3]uint32 `json:"block"`
}

func (s launchShape) String() string {
	return fmt.Sprintf("grid=%d,%d,%d block=%d,%d,%d",
		s.Grid[0], s.Grid[1], s.Grid[2], s.Block[0], s.Block[1], s.Block[2])
}

// shapeOf returns a zero shape when either triple was not recorded.
func shapeOf(a timeline.Activity) launchShape {
	var s launchShape
	for i := range 3 {
		g, b := a.Grid[i], a.Block[i]
		if g <= 0 || b <= 0 || int64(g) > math.MaxInt32 || int64(b) > math.MaxInt32 {
			return launchShape{}
		}
		s.Grid[i], s.Block[i] = uint32(g), uint32(b)
	}
	return s
}

func parseLaunchDims(text string) ([3]uint32, error) {
	var dims [3]uint32
	parts := strings.Split(text, ",")
	if len(parts) != len(dims) {
		return dims, fmt.Errorf("launch dimensions %q must be three positive integers", text)
	}
	for i, part := range parts {
		n, err := strconv.ParseUint(part, 10, 31)
		if err != nil || n == 0 {
			return dims, fmt.Errorf("invalid launch dimension %q", part)
		}
		dims[i] = uint32(n)
	}
	return dims, nil
}

func (r opRule) matches(key string, shape launchShape) bool {
	return (r.Shape == nil || *r.Shape == shape) && r.re.MatchString(key)
}

func (rules opRules) hasShapes() bool {
	for _, r := range rules {
		if r.Shape != nil {
			return true
		}
	}
	return false
}

func (rules opRules) requireNames() error {
	for _, r := range rules {
		if r.Shape != nil {
			return fmt.Errorf("line %d: @launch rules require launch-aware comparison", r.Line)
		}
	}
	return nil
}

type opLaunchKey struct {
	name  string
	shape launchShape
}
