package weightipc

import (
	"bytes"
	"errors"
	"testing"
)

func TestMatchManifest(t *testing.T) {
	t.Run("vram and dram grouping with dram device normalization", func(t *testing.T) {
		src := []TensorDesc{
			{Name: "w_vram", Dtype: "bf16", NBytes: 1024, Addr: 0x1000, DeviceID: 3, MemType: MemTypeVRAM},
			{Name: "w_dram", Dtype: "fp32", NBytes: 512, Addr: 0x2000, DeviceID: 7, MemType: MemTypeDRAM},
			{Name: "empty", Dtype: "bf16", NBytes: 0, Addr: 0, DeviceID: 3, MemType: MemTypeVRAM},
		}
		dst := []TensorDesc{
			{Name: "w_vram", Dtype: "bf16", NBytes: 1024, Addr: 0x5000, DeviceID: 1, MemType: MemTypeVRAM},
			{Name: "w_dram", Dtype: "fp32", NBytes: 512, Addr: 0x6000, DeviceID: 5, MemType: MemTypeDRAM},
			{Name: "empty", Dtype: "bf16", NBytes: 0, Addr: 0, DeviceID: 1, MemType: MemTypeVRAM},
		}
		plan, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: true})
		if err != nil {
			t.Fatalf("MatchManifest: %v", err)
		}
		if plan.MatchedTensors != 3 {
			t.Fatalf("MatchedTensors = %d, want 3", plan.MatchedTensors)
		}
		if plan.TotalBytes != 1536 {
			t.Fatalf("TotalBytes = %d, want 1536", plan.TotalBytes)
		}
		if plan.Partial {
			t.Fatal("Partial = true, want false")
		}
		vram := plan.Groups[[2]MemType{MemTypeVRAM, MemTypeVRAM}]
		if len(vram) != 1 || vram[0].RemoteDev != 3 || vram[0].LocalDev != 1 {
			t.Fatalf("VRAM group = %+v, want 1 entry with remoteDev=3 localDev=1", vram)
		}
		dram := plan.Groups[[2]MemType{MemTypeDRAM, MemTypeDRAM}]
		if len(dram) != 1 || dram[0].RemoteDev != 0 || dram[0].LocalDev != 0 {
			t.Fatalf("DRAM group = %+v, want 1 entry with normalized device IDs (0, 0)", dram)
		}
	})

	t.Run("size mismatch rejected", func(t *testing.T) {
		src := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 1024, Addr: 0x1000}}
		dst := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 2048, Addr: 0x2000}}
		_, err := MatchManifest(src, dst, MatchOptions{})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) || mm.TensorName != "w" {
			t.Fatalf("err = %v, want *ManifestMismatchError for tensor w", err)
		}
	})

	t.Run("dtype mismatch rejected", func(t *testing.T) {
		src := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 1024, Addr: 0x1000}}
		dst := []TensorDesc{{Name: "w", Dtype: "fp16", NBytes: 1024, Addr: 0x2000}}
		_, err := MatchManifest(src, dst, MatchOptions{})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) || mm.TensorName != "w" {
			t.Fatalf("err = %v, want *ManifestMismatchError for tensor w", err)
		}
	})

	t.Run("unknown mem type rejected", func(t *testing.T) {
		src := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 1024, Addr: 0x1000, MemType: "hbm"}}
		dst := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 1024, Addr: 0x2000, MemType: MemTypeVRAM}}
		_, err := MatchManifest(src, dst, MatchOptions{})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) {
			t.Fatalf("err = %v, want *ManifestMismatchError", err)
		}
	})

	t.Run("local-only tensor always rejected", func(t *testing.T) {
		src := []TensorDesc{{Name: "a", Dtype: "bf16", NBytes: 64, Addr: 0x1000}}
		dst := []TensorDesc{
			{Name: "a", Dtype: "bf16", NBytes: 64, Addr: 0x2000},
			{Name: "b", Dtype: "bf16", NBytes: 64, Addr: 0x3000},
		}
		_, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: false})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) || len(mm.LocalOnly) != 1 || mm.LocalOnly[0] != "b" {
			t.Fatalf("err = %v, want *ManifestMismatchError with LocalOnly=[b]", err)
		}
	})

	t.Run("source-only allowed non-strict and rejected strict", func(t *testing.T) {
		src := []TensorDesc{
			{Name: "a", Dtype: "bf16", NBytes: 64, Addr: 0x1000},
			{Name: "extra", Dtype: "bf16", NBytes: 64, Addr: 0x1100},
		}
		dst := []TensorDesc{{Name: "a", Dtype: "bf16", NBytes: 64, Addr: 0x2000}}

		plan, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: false})
		if err != nil {
			t.Fatalf("non-strict MatchManifest: %v", err)
		}
		if !plan.Partial || plan.MatchedTensors != 1 || plan.TotalBytes != 64 {
			t.Fatalf("non-strict plan = %+v, want Partial=true MatchedTensors=1 TotalBytes=64", plan)
		}

		_, err = MatchManifest(src, dst, MatchOptions{RequireExactMatch: true})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) || len(mm.SourceOnly) != 1 || mm.SourceOnly[0] != "extra" {
			t.Fatalf("strict err = %v, want *ManifestMismatchError with SourceOnly=[extra]", err)
		}
	})

	t.Run("null source addr with allocated local rejected", func(t *testing.T) {
		src := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 128, Addr: 0}}
		dst := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 128, Addr: 0x4000}}
		_, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: false})
		var mm *ManifestMismatchError
		if !errors.As(err, &mm) || mm.TensorName != "w" {
			t.Fatalf("err = %v, want *ManifestMismatchError for null source addr with allocated local", err)
		}
	})

	t.Run("null source addr with unallocated local partial non-strict and rejected strict", func(t *testing.T) {
		src := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 128, Addr: 0}}
		dst := []TensorDesc{{Name: "w", Dtype: "bf16", NBytes: 128, Addr: 0}}

		plan, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: false})
		if err != nil {
			t.Fatalf("non-strict MatchManifest: %v", err)
		}
		if !plan.Partial || plan.TotalBytes != 0 || plan.MatchedTensors != 1 {
			t.Fatalf("plan = %+v, want Partial=true TotalBytes=0 MatchedTensors=1", plan)
		}

		if _, err := MatchManifest(src, dst, MatchOptions{RequireExactMatch: true}); err == nil {
			t.Fatal("strict MatchManifest accepted null source addr, want error")
		}
	})

	t.Run("zero-match rejected when strict", func(t *testing.T) {
		if _, err := MatchManifest(nil, nil, MatchOptions{RequireExactMatch: true}); err == nil {
			t.Fatal("strict empty MatchManifest succeeded, want error")
		}
		plan, err := MatchManifest(nil, nil, MatchOptions{RequireExactMatch: false})
		if err != nil || plan.MatchedTensors != 0 || plan.TotalBytes != 0 {
			t.Fatalf("non-strict empty plan = (%+v, %v), want empty plan", plan, err)
		}
	})
}

func TestPositionChecksum(t *testing.T) {
	// Golden vectors verified directly against modelexpress tensor_utils.py:safe_checksum.
	seq256 := make([]byte, 256)
	for i := range seq256 {
		seq256[i] = byte(i)
	}
	golden := []struct {
		name string
		data []byte
		want uint32
	}{
		{"empty", nil, 0x00000000},
		{"single_one", []byte{0x01}, 0x00000001},
		{"pair_01_02", []byte{0x01, 0x02}, 0x3c6ef365},
		{"pair_02_01", []byte{0x02, 0x01}, 0x9e3779b4},
		{"comp_10_20", []byte{0x10, 0x20}, 0xc6ef3650},
		{"comp_11_1f", []byte{0x11, 0x1f}, 0x28b7bc9f},
		{"ascii", []byte("modelexpress"), 0x15f6d926},
		{"seq256", seq256, 0x32119d00},
	}

	for _, tc := range golden {
		t.Run(tc.name, func(t *testing.T) {
			got, err := PositionChecksum(bytes.NewReader(tc.data))
			if err != nil {
				t.Fatalf("PositionChecksum: %v", err)
			}
			if got != tc.want {
				t.Fatalf("PositionChecksum(%s) = 0x%08x, want 0x%08x", tc.name, got, tc.want)
			}
		})
	}

	// Independent uint64 oracle over >= 1,000 varied byte vectors, including
	// multi-chunk streams exceeding the 32 KiB internal buffer.
	ref := func(data []byte) uint32 {
		var total uint64
		for i, b := range data {
			w := (uint64(i)*2654435761 + 1) & 0xFFFFFFFF
			total = (total + (uint64(b)*w)&0xFFFFFFFF) & 0xFFFFFFFF
		}
		return uint32(total)
	}

	compared := 0
	for n := 0; n < 1024; n++ {
		buf := make([]byte, n)
		for i := range buf {
			buf[i] = byte((i*31 + n*7) & 0xFF)
		}
		got, err := PositionChecksum(bytes.NewReader(buf))
		if err != nil {
			t.Fatalf("len=%d: %v", n, err)
		}
		if want := ref(buf); got != want {
			t.Fatalf("len=%d: got 0x%08x, want 0x%08x", n, got, want)
		}
		compared++
	}
	big := make([]byte, 40*1024+13)
	for i := range big {
		big[i] = byte((i*13 + 5) & 0xFF)
	}
	gotBig, err := PositionChecksum(bytes.NewReader(big))
	if err != nil {
		t.Fatalf("big: %v", err)
	}
	if wantBig := ref(big); gotBig != wantBig {
		t.Fatalf("big: got 0x%08x, want 0x%08x", gotBig, wantBig)
	}
	compared++

	if compared < 1000 {
		t.Fatalf("compared %d vectors, want >= 1000", compared)
	}
}

func TestPositionChecksumControls(t *testing.T) {
	// Negative control 1: swapped adjacent bytes must produce distinct checksums.
	c1, err := PositionChecksum(bytes.NewReader([]byte{0x01, 0x02}))
	if err != nil {
		t.Fatalf("c1: %v", err)
	}
	c2, err := PositionChecksum(bytes.NewReader([]byte{0x02, 0x01}))
	if err != nil {
		t.Fatalf("c2: %v", err)
	}
	if c1 == c2 {
		t.Errorf("permutation control failed: swapped bytes produced identical checksum 0x%08x", c1)
	}

	// Negative control 2: compensating +1/-1 byte pair must produce distinct checksums.
	p1, err := PositionChecksum(bytes.NewReader([]byte{0x10, 0x20}))
	if err != nil {
		t.Fatalf("p1: %v", err)
	}
	p2, err := PositionChecksum(bytes.NewReader([]byte{0x11, 0x1f}))
	if err != nil {
		t.Fatalf("p2: %v", err)
	}
	if p1 == p2 {
		t.Errorf("compensating error control failed: +1/-1 pair produced identical checksum 0x%08x", p1)
	}
}

func TestValidateNoOverlap(t *testing.T) {
	preserved := []ByteRange{
		{Name: "kv_cache", Start: 0x2000, End: 0x3000},
	}
	isBuf := func(name string) bool {
		return name == "buf_alias" || name == "buf_widened"
	}

	tests := []struct {
		name      string
		transfers []ByteRange
		wantErr   bool
	}{
		{
			name: "disjoint and exact boundary touching allowed",
			transfers: []ByteRange{
				{Name: "before", Start: 0x1000, End: 0x2000},
				{Name: "after", Start: 0x3000, End: 0x4000},
				{Name: "empty", Start: 0x2500, End: 0x2500},
			},
			wantErr: false,
		},
		{
			name: "1-byte overlap at left edge rejected",
			transfers: []ByteRange{
				{Name: "param_left", Start: 0x1000, End: 0x2001},
			},
			wantErr: true,
		},
		{
			name: "1-byte overlap at right edge rejected",
			transfers: []ByteRange{
				{Name: "param_right", Start: 0x2fff, End: 0x4000},
			},
			wantErr: true,
		},
		{
			name: "contained buffer alias allowed",
			transfers: []ByteRange{
				{Name: "buf_alias", Start: 0x2200, End: 0x2800},
			},
			wantErr: false,
		},
		{
			name: "contained parameter rejected",
			transfers: []ByteRange{
				{Name: "param_inside", Start: 0x2200, End: 0x2800},
			},
			wantErr: true,
		},
		{
			name: "widened buffer view extending past preserved range rejected",
			transfers: []ByteRange{
				{Name: "buf_widened", Start: 0x2200, End: 0x3100},
			},
			wantErr: true,
		},
		{
			name: "inverted range rejected",
			transfers: []ByteRange{
				{Name: "bad", Start: 0x5000, End: 0x4000},
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateNoOverlap(tc.transfers, preserved, isBuf)
			if (err != nil) != tc.wantErr {
				t.Fatalf("ValidateNoOverlap(%s) err = %v, wantErr = %v", tc.name, err, tc.wantErr)
			}
		})
	}
}
