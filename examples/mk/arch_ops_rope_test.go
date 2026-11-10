package main

import (
	"testing"

	"github.com/tmc/lib/examples/internal/ropecheck"
)

func TestArchOpsRoPEAngle(t *testing.T) {
	ropecheck.Check(t, ArchOpsCUSource(), "mk_qk_rmsnorm_rope_var", "mk_mla_kv_decompress_rope")
}
