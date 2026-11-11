package tileir

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// probeModule is the bytecode, version 13.4, of
//
//	cuda_tile.module @m {
//	  cuda_tile.entry @probe() {
//	    cuda_tile.return
//	  }
//	}
//
// A driver that compiles Tile IR compiles it.
const probeModule = "\x7fTileIR\x00\x0d\x04\x00\x00" +
	"\x82\x10\x08\xcb\x01\x00\x00\x02\x00\x03\x5c\x00\x00\xcb\xcb\xcb\xcb\xcb\xcb\xcb" +
	"\x85\x0b\x04\xcb\x01\xcb\xcb\xcb\x00\x00\x00\x00\x10\x00\x00" +
	"\x81\x0d\x04\xcb\xcb\x01\xcb\xcb\xcb\x00\x00\x00\x00probe\x00"

// Probe reports whether the CUDA driver compiles Tile IR for dev, by
// having it compile and load a module that does nothing. It returns nil
// if the driver did, a [*DriverJITError] if the driver has no Tile IR
// compiler, and another error if the probe failed for another reason.
//
// A driver's diagnosis of a module it did not load is not evidence
// either way: one that compiles Tile IR reports some malformed modules,
// and modules of a bytecode version it does not read, in the words of
// one that does not. [Load] calls Probe before it believes that
// diagnosis.
func Probe(dev *cuda.Device) error {
	if dev == nil {
		return errors.New("tileiras: nil device")
	}
	return probe(cudaJIT{}, dev.WithContext)
}

func probe(d jitDriver, withContext func(func() error) error) error {
	ver, _ := d.version()
	info, elog := make([]byte, jitLogSize), make([]byte, jitLogSize)
	err := withContext(func() error {
		mod, err := d.load([]byte(probeModule), info, elog)
		if err != nil {
			return err
		}
		return d.unload(mod)
	})
	if err == nil {
		return nil
	}
	log := cString(elog)
	if cannotJIT(err, log) {
		return &DriverJITError{DriverVersion: ver, ErrorLog: log, Err: err}
	}
	return fmt.Errorf("tileiras: probe (driver version %d): %w: %s", ver, err, strings.TrimSpace(log))
}
