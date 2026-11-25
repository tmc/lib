package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"slices"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith/internal/probe"
)

type layoutFCase struct {
	probe probe.SM103Lane5DescProbe
	a, b  []uint16
	want  []uint32
}

func layoutFCases() []layoutFCase {
	var cases []layoutFCase
	for _, p := range probe.RandomLayoutFProbes() {
		a, b, want := probe.GenerateLane5DescTile(p)
		cases = append(cases, layoutFCase{p, a, b, want})
	}
	return cases
}

func verifyLayoutF(ctx context.Context, cases []layoutFCase) error {
	var a, b []byte
	var launch string
	outLen := 0
	for _, c := range cases {
		p := c.probe
		mnMajor := 0
		if p.BMNMajor {
			mnMajor = 1
		}
		launch += fmt.Sprintf("eg_emu_launch(dim3(1), dim3(128), 40960, hostemu_lane5_desc_f16, a+%d, b+%d, %su, %d, %d, %d, 1, 1, %d, out+%d);\n",
			len(a)/2, len(b)/2, p.IDesc, p.M, p.N, p.KSteps, mnMajor, outLen)
		for _, v := range c.a {
			a = binary.LittleEndian.AppendUint16(a, v)
		}
		for _, v := range c.b {
			b = binary.LittleEndian.AppendUint16(b, v)
		}
		outLen += len(c.want)
	}
	dir, err := os.MkdirTemp("", "sm103probe-layout-f-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	result, err := hostemu.Run(ctx, dir, hostemu.Program{
		Source: probe.HostEmuLane5DescSource,
		Launch: launch,
		Buffers: []hostemu.Buffer{
			{Name: "a", CType: "uint16_t", Data: a},
			{Name: "b", CType: "uint16_t", Data: b},
			{Name: "out", CType: "uint32_t", Data: hostemu.Poison(4 * outLen)},
		},
		CheckStatus: true,
	})
	if err != nil {
		return err
	}
	out := result["out"]
	if len(out) != 4*outLen {
		return fmt.Errorf("hostemu layout F: got %d bytes, want %d", len(out), 4*outLen)
	}
	for _, c := range cases {
		for i, want := range c.want {
			got := binary.LittleEndian.Uint32(out)
			out = out[4:]
			if got != want {
				return fmt.Errorf("hostemu %s seed %d steps %d lane %d column %d: got %#08x, want %#08x",
					c.probe.Name, c.probe.Seed, c.probe.KSteps, i/c.probe.N, i%c.probe.N, got, want)
			}
		}
	}
	return nil
}

func equalLayoutF(c layoutFCase, got []uint32) error {
	if slices.Equal(got, c.want) {
		return nil
	}
	for i := range got {
		if got[i] != c.want[i] {
			return fmt.Errorf("hardware %s seed %d steps %d lane %d column %d: got %#08x, want %#08x",
				c.probe.Name, c.probe.Seed, c.probe.KSteps, i/c.probe.N, i%c.probe.N, got[i], c.want[i])
		}
	}
	return fmt.Errorf("hardware %s: got %d lanes, want %d", c.probe.Name, len(got), len(c.want))
}
