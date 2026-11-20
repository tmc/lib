package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
)

//go:embed paged_kv.cu
var pagedKVCUSource string

const (
	// DefaultPagedKVPageSize is the default number of tokens stored per physical KV page.
	DefaultPagedKVPageSize = 16

	// PagedKVFlashTileKV is the fixed KV tile width (64 positions) used by
	// mk_paged_flash_decode_fp8 and mk_paged_verify_mqa_fp8.
	PagedKVFlashTileKV = 64

	// PagedKVFlashSharedMemBytes is the fixed per-CTA shared memory footprint
	// (64 scores + 64 probs + 128 reduction floats = 1024 bytes).
	PagedKVFlashSharedMemBytes = 1024

	// PagedKVFP8BlockSize is the OCP MXFP8 block size (32 elements per UE8M0 scale).
	PagedKVFP8BlockSize = 32
)

// PagedKVCUSource returns the embedded CUDA C++ source for paged_kv.cu.
func PagedKVCUSource() string {
	return pagedKVCUSource
}

// PagedKVKernelNames returns the exported CUDA C++ entrypoints in paged_kv.cu.
func PagedKVKernelNames() []string {
	return []string{
		"mk_paged_kv_append_fp8",
		"mk_paged_flash_decode_fp8",
		"mk_paged_verify_mqa_fp8",
	}
}

// PagedKVMemoryReport summarizes physical page utilization, FP8 (E4M3 + E8M0)
// byte savings versus contiguous BF16 KV caching, and Copy-on-Write sharing metrics.
type PagedKVMemoryReport struct {
	TotalLogicalTokens      int     `json:"total_logical_tokens"`
	UniquePhysicalPages     int     `json:"unique_physical_pages"`
	NaiveContiguousPages    int     `json:"naive_contiguous_pages"`
	FP8AllocatedPageBytes   int64   `json:"fp8_allocated_page_bytes"`
	FP8LogicalTokenBytes    int64   `json:"fp8_logical_token_bytes"`
	ContiguousBF16Bytes     int64   `json:"contiguous_bf16_bytes"`
	UnsharedTokenSavingsPct float64 `json:"unshared_token_savings_pct"`
	TotalMemorySavingsPct   float64 `json:"total_memory_savings_pct"`
	PhysicalPageSavingsPct  float64 `json:"physical_page_savings_pct"`
	CoWCopies               int64   `json:"cow_copies"`
	ZeroCopyForks           int64   `json:"zero_copy_forks"`
	BytesCopiedOnWrite      int64   `json:"bytes_copied_on_write"`
}

// PagedKVPool manages a fixed-capacity pool of physical KV pages storing
// block-32 quantized FP8 (E4M3 data + UE8M0 scale) Key and Value tensors
// with per-page reference counts and a free-list allocator for Copy-on-Write sharing.
type PagedKVPool struct {
	NumPages           int     `json:"num_pages"`
	PageSize           int     `json:"page_size"`
	NumKVHeads         int     `json:"num_kv_heads"`
	HeadDim            int     `json:"head_dim"`
	ScaleBlocksPerHead int     `json:"scale_blocks_per_head"`
	KPages             []uint8 `json:"-"` // [NumPages, PageSize, NumKVHeads, HeadDim]
	KScales            []uint8 `json:"-"` // [NumPages, PageSize, NumKVHeads, HeadDim/32]
	VPages             []uint8 `json:"-"` // [NumPages, PageSize, NumKVHeads, HeadDim]
	VScales            []uint8 `json:"-"` // [NumPages, PageSize, NumKVHeads, HeadDim/32]

	refCount           []int32
	freeList           []int32
	cowCopies          int64
	zeroCopyForks      int64
	bytesCopiedOnWrite int64
}

// NewPagedKVPool allocates a physical page pool for FP8 (E4M3 + E8M0) KV caching.
func NewPagedKVPool(numPages, pageSize, numKVHeads, headDim int) (*PagedKVPool, error) {
	p, err := NewPagedKVTablePool(numPages, pageSize, numKVHeads, headDim)
	if err != nil {
		return nil, err
	}
	dataElems := numPages * p.PageSize * numKVHeads * headDim
	scaleElems := numPages * p.PageSize * numKVHeads * p.ScaleBlocksPerHead
	p.KPages = make([]uint8, dataElems)
	p.KScales = make([]uint8, scaleElems)
	p.VPages = make([]uint8, dataElems)
	p.VScales = make([]uint8, scaleElems)
	return p, nil
}

// NewPagedKVTablePool allocates a pool that keeps page tables, reference
// counts and copy-on-write accounting but holds no KV data, for a KV
// cache held elsewhere in another dtype (the device step's). Appends
// allocate pages and store nothing; reading KV from it is an error.
func NewPagedKVTablePool(numPages, pageSize, numKVHeads, headDim int) (*PagedKVPool, error) {
	if numPages <= 0 {
		return nil, fmt.Errorf("paged kv pool: numPages (%d) must be > 0", numPages)
	}
	if pageSize <= 0 {
		pageSize = DefaultPagedKVPageSize
	}
	if numKVHeads <= 0 {
		return nil, fmt.Errorf("paged kv pool: numKVHeads (%d) must be > 0", numKVHeads)
	}
	if headDim <= 0 || headDim%PagedKVFP8BlockSize != 0 {
		return nil, fmt.Errorf("paged kv pool: headDim (%d) must be a positive multiple of %d", headDim, PagedKVFP8BlockSize)
	}

	scaleBlocks := headDim / PagedKVFP8BlockSize

	freeList := make([]int32, numPages)
	for i := 0; i < numPages; i++ {
		// Store in reverse order so popping from the end allocates 0, 1, 2, ... deterministically.
		freeList[i] = int32(numPages - 1 - i)
	}

	return &PagedKVPool{
		NumPages:           numPages,
		PageSize:           pageSize,
		NumKVHeads:         numKVHeads,
		HeadDim:            headDim,
		ScaleBlocksPerHead: scaleBlocks,
		refCount:           make([]int32, numPages),
		freeList:           freeList,
	}, nil
}

// AllocPage allocates a fresh physical page from the free list with refCount = 1.
func (p *PagedKVPool) AllocPage() (int32, error) {
	if p == nil {
		return -1, errors.New("paged kv pool: nil receiver")
	}
	if len(p.freeList) == 0 {
		return -1, fmt.Errorf("paged kv pool: out of physical pages (capacity %d)", p.NumPages)
	}
	last := len(p.freeList) - 1
	pageID := p.freeList[last]
	p.freeList = p.freeList[:last]
	p.refCount[pageID] = 1
	p.clearPhysicalPage(pageID)
	return pageID, nil
}

// RetainPage increments the reference count of an allocated physical page.
func (p *PagedKVPool) RetainPage(pageID int32) error {
	if p == nil {
		return errors.New("paged kv pool: nil receiver")
	}
	if pageID < 0 || int(pageID) >= p.NumPages {
		return fmt.Errorf("paged kv pool: pageID %d out of range [0, %d)", pageID, p.NumPages)
	}
	if p.refCount[pageID] <= 0 {
		return fmt.Errorf("paged kv pool: cannot retain unallocated page %d (refCount=%d)", pageID, p.refCount[pageID])
	}
	p.refCount[pageID]++
	return nil
}

// ReleasePage decrements the reference count of a physical page and returns it
// to the free list when refCount reaches zero.
func (p *PagedKVPool) ReleasePage(pageID int32) error {
	if p == nil {
		return errors.New("paged kv pool: nil receiver")
	}
	if pageID < 0 || int(pageID) >= p.NumPages {
		return fmt.Errorf("paged kv pool: pageID %d out of range [0, %d)", pageID, p.NumPages)
	}
	if p.refCount[pageID] <= 0 {
		return fmt.Errorf("paged kv pool: double release on page %d (refCount=%d)", pageID, p.refCount[pageID])
	}
	p.refCount[pageID]--
	if p.refCount[pageID] == 0 {
		p.clearPhysicalPage(pageID)
		p.freeList = append(p.freeList, pageID)
	}
	return nil
}

// RefCount returns the current reference count of physical page `pageID`.
func (p *PagedKVPool) RefCount(pageID int32) int32 {
	if p == nil || pageID < 0 || int(pageID) >= p.NumPages {
		return 0
	}
	return p.refCount[pageID]
}

// FreePages returns the number of unallocated physical pages in the pool.
func (p *PagedKVPool) FreePages() int {
	if p == nil {
		return 0
	}
	return len(p.freeList)
}

// UsedPages returns the number of currently allocated physical pages in the pool.
func (p *PagedKVPool) UsedPages() int {
	if p == nil {
		return 0
	}
	return p.NumPages - len(p.freeList)
}

// TokenFP8Bytes returns the physical byte footprint of a single token across all KV heads
// in Paged FP8 format (1 byte E4M3 per element + 1 byte E8M0 per 32 elements, for K and V).
func (p *PagedKVPool) TokenFP8Bytes() int64 {
	if p == nil {
		return 0
	}
	return int64(2 * p.NumKVHeads * (p.HeadDim + p.ScaleBlocksPerHead))
}

// TokenBF16Bytes returns the byte footprint of a single token across all KV heads
// in contiguous BF16 format (2 bytes per element for K and V).
func (p *PagedKVPool) TokenBF16Bytes() int64 {
	if p == nil {
		return 0
	}
	return int64(2 * p.NumKVHeads * p.HeadDim * 2)
}

// TablesOnly reports whether p holds page tables but no KV data.
func (p *PagedKVPool) TablesOnly() bool { return p.KPages == nil }

// errTablesOnly is the error for reading KV from a table-only pool.
var errTablesOnly = errors.New("paged kv pool: holds page tables only; its KV dtype is not fp8_e4m3")

// PageBytes returns the physical byte footprint of one full FP8 page (K + V data and E8M0 scales),
// or 0 for a table-only pool.
func (p *PagedKVPool) PageBytes() int64 {
	if p == nil || p.TablesOnly() {
		return 0
	}
	return int64(p.PageSize) * p.TokenFP8Bytes()
}

func (p *PagedKVPool) clearPhysicalPage(pageID int32) {
	if p.TablesOnly() {
		return
	}
	dataStride := p.PageSize * p.NumKVHeads * p.HeadDim
	scaleStride := p.PageSize * p.NumKVHeads * p.ScaleBlocksPerHead
	dStart := int(pageID) * dataStride
	sStart := int(pageID) * scaleStride
	clear(p.KPages[dStart : dStart+dataStride])
	clear(p.VPages[dStart : dStart+dataStride])
	for i := 0; i < scaleStride; i++ {
		p.KScales[sStart+i] = 127
		p.VScales[sStart+i] = 127
	}
}

func (p *PagedKVPool) clearPageTokenRange(pageID int32, startOffset, endOffset int) {
	if startOffset < 0 {
		startOffset = 0
	}
	if endOffset > p.PageSize {
		endOffset = p.PageSize
	}
	if startOffset >= endOffset || p.TablesOnly() {
		return
	}
	tokDataStride := p.NumKVHeads * p.HeadDim
	tokScaleStride := p.NumKVHeads * p.ScaleBlocksPerHead
	dStart := (int(pageID)*p.PageSize + startOffset) * tokDataStride
	dEnd := (int(pageID)*p.PageSize + endOffset) * tokDataStride
	sStart := (int(pageID)*p.PageSize + startOffset) * tokScaleStride
	sEnd := (int(pageID)*p.PageSize + endOffset) * tokScaleStride
	clear(p.KPages[dStart:dEnd])
	clear(p.VPages[dStart:dEnd])
	for i := sStart; i < sEnd; i++ {
		p.KScales[i] = 127
		p.VScales[i] = 127
	}
}

func (p *PagedKVPool) copyPagePrefixTokens(dstPage, srcPage int32, numTokens int) int64 {
	if numTokens <= 0 || p.TablesOnly() {
		return 0
	}
	if numTokens > p.PageSize {
		numTokens = p.PageSize
	}
	tokDataBytes := p.NumKVHeads * p.HeadDim
	tokScaleBytes := p.NumKVHeads * p.ScaleBlocksPerHead

	dLen := numTokens * tokDataBytes
	sLen := numTokens * tokScaleBytes

	srcDataStart := int(srcPage) * p.PageSize * tokDataBytes
	dstDataStart := int(dstPage) * p.PageSize * tokDataBytes
	copy(p.KPages[dstDataStart:dstDataStart+dLen], p.KPages[srcDataStart:srcDataStart+dLen])
	copy(p.VPages[dstDataStart:dstDataStart+dLen], p.VPages[srcDataStart:srcDataStart+dLen])

	srcScaleStart := int(srcPage) * p.PageSize * tokScaleBytes
	dstScaleStart := int(dstPage) * p.PageSize * tokScaleBytes
	copy(p.KScales[dstScaleStart:dstScaleStart+sLen], p.KScales[srcScaleStart:srcScaleStart+sLen])
	copy(p.VScales[dstScaleStart:dstScaleStart+sLen], p.VScales[srcScaleStart:srcScaleStart+sLen])

	return int64(2 * (dLen + sLen))
}

func (p *PagedKVPool) writeQuantizedToken(pageID int32, pageOffset int, kTok, vTok []float32) {
	if p.TablesOnly() {
		return
	}
	slotBase := (int(pageID)*p.PageSize + pageOffset) * p.NumKVHeads
	for h := 0; h < p.NumKVHeads; h++ {
		headOffset := h * p.HeadDim
		dataBase := (slotBase + h) * p.HeadDim
		scaleBase := (slotBase + h) * p.ScaleBlocksPerHead

		for b := 0; b < p.ScaleBlocksPerHead; b++ {
			bOff := headOffset + b*PagedKVFP8BlockSize
			dOff := dataBase + b*PagedKVFP8BlockSize

			var kMax, vMax float32
			for i := 0; i < PagedKVFP8BlockSize; i++ {
				kv := float32(math.Abs(float64(kTok[bOff+i])))
				if kv > kMax {
					kMax = kv
				}
				vv := float32(math.Abs(float64(vTok[bOff+i])))
				if vv > vMax {
					vMax = vv
				}
			}

			kExp := EncodeE8M0Scale(kMax)
			vExp := EncodeE8M0Scale(vMax)
			p.KScales[scaleBase+b] = kExp
			p.VScales[scaleBase+b] = vExp

			kInv := float32(math.Ldexp(1.0, 127-int(kExp)))
			vInv := float32(math.Ldexp(1.0, 127-int(vExp)))
			for i := 0; i < PagedKVFP8BlockSize; i++ {
				p.KPages[dOff+i] = EncodeFP8E4M3(kTok[bOff+i] * kInv)
				p.VPages[dOff+i] = EncodeFP8E4M3(vTok[bOff+i] * vInv)
			}
		}
	}
}

// ReadDequantizedToken reconstructs the FP32 K and V vectors `[NumKVHeads * HeadDim]`
// for `pageOffset` within `pageID`.
func (p *PagedKVPool) ReadDequantizedToken(pageID int32, pageOffset int) (kOut, vOut []float32, err error) {
	if p == nil {
		return nil, nil, errors.New("paged kv pool: nil receiver")
	}
	if p.TablesOnly() {
		return nil, nil, errTablesOnly
	}
	if pageID < 0 || int(pageID) >= p.NumPages {
		return nil, nil, fmt.Errorf("paged kv pool: pageID %d out of range [0, %d)", pageID, p.NumPages)
	}
	if pageOffset < 0 || pageOffset >= p.PageSize {
		return nil, nil, fmt.Errorf("paged kv pool: pageOffset %d out of range [0, %d)", pageOffset, p.PageSize)
	}

	stride := p.NumKVHeads * p.HeadDim
	kOut = make([]float32, stride)
	vOut = make([]float32, stride)

	slotBase := (int(pageID)*p.PageSize + pageOffset) * p.NumKVHeads
	for h := 0; h < p.NumKVHeads; h++ {
		headOffset := h * p.HeadDim
		dataBase := (slotBase + h) * p.HeadDim
		scaleBase := (slotBase + h) * p.ScaleBlocksPerHead

		for b := 0; b < p.ScaleBlocksPerHead; b++ {
			kScale := DecodeE8M0Scale(p.KScales[scaleBase+b])
			vScale := DecodeE8M0Scale(p.VScales[scaleBase+b])
			bOff := headOffset + b*PagedKVFP8BlockSize
			dOff := dataBase + b*PagedKVFP8BlockSize
			for i := 0; i < PagedKVFP8BlockSize; i++ {
				kOut[bOff+i] = DecodeFP8E4M3(p.KPages[dOff+i]) * kScale
				vOut[bOff+i] = DecodeFP8E4M3(p.VPages[dOff+i]) * vScale
			}
		}
	}
	return kOut, vOut, nil
}

// MemoryReport computes FP8 quantization and Copy-on-Write page-sharing savings
// across the given active sequences compared to unshared contiguous BF16 KV caches.
func (p *PagedKVPool) MemoryReport(sequences ...*SequencePageTable) PagedKVMemoryReport {
	if p == nil {
		return PagedKVMemoryReport{}
	}
	uniquePages := make(map[int32]struct{})
	totalLogicalTokens := 0
	naivePages := 0
	for _, s := range sequences {
		if s == nil {
			continue
		}
		totalLogicalTokens += s.SeqLen
		naivePages += len(s.BlockTable)
		for _, pid := range s.BlockTable {
			if pid >= 0 {
				uniquePages[pid] = struct{}{}
			}
		}
	}

	tokFP8 := p.TokenFP8Bytes()
	tokBF16 := p.TokenBF16Bytes()
	unsharedSavings := 0.0
	if tokBF16 > 0 {
		unsharedSavings = (1.0 - float64(tokFP8)/float64(tokBF16)) * 100.0
	}

	fp8LogicalBytes := int64(totalLogicalTokens) * tokFP8
	fp8AllocBytes := int64(len(uniquePages)) * p.PageBytes()
	bf16ContigBytes := int64(totalLogicalTokens) * tokBF16

	totalSavings := unsharedSavings
	if bf16ContigBytes > 0 && len(sequences) > 0 {
		// Compare physical bytes actually backed by unique pages (at token granularity or page granularity).
		naiveBF16PageBytes := int64(naivePages) * int64(p.PageSize) * tokBF16
		if naiveBF16PageBytes > 0 {
			totalSavings = (1.0 - float64(fp8AllocBytes)/float64(naiveBF16PageBytes)) * 100.0
		}
	}

	pageSavings := 0.0
	if naivePages > 0 {
		pageSavings = (1.0 - float64(len(uniquePages))/float64(naivePages)) * 100.0
	}

	return PagedKVMemoryReport{
		TotalLogicalTokens:      totalLogicalTokens,
		UniquePhysicalPages:     len(uniquePages),
		NaiveContiguousPages:    naivePages,
		FP8AllocatedPageBytes:   fp8AllocBytes,
		FP8LogicalTokenBytes:    fp8LogicalBytes,
		ContiguousBF16Bytes:     bf16ContigBytes,
		UnsharedTokenSavingsPct: unsharedSavings,
		TotalMemorySavingsPct:   totalSavings,
		PhysicalPageSavingsPct:  pageSavings,
		CoWCopies:               p.cowCopies,
		ZeroCopyForks:           p.zeroCopyForks,
		BytesCopiedOnWrite:      p.bytesCopiedOnWrite,
	}
}

// SequencePageTable maps logical KV pages of a single sequence to physical pages
// in a PagedKVPool, supporting zero-copy prefix forking, Copy-on-Write tail splits,
// and transactional speculative multi-token append/rollback across page boundaries.
type SequencePageTable struct {
	Pool         *PagedKVPool `json:"-"`
	BlockTable   []int32      `json:"block_table"`
	SeqLen       int          `json:"seq_len"`
	CommittedLen int          `json:"committed_len"`

	inSpecAppend bool
	specBaseLen  int
}

// NewSequencePageTable creates an empty SequencePageTable bound to `pool`.
func NewSequencePageTable(pool *PagedKVPool) (*SequencePageTable, error) {
	if pool == nil {
		return nil, errors.New("sequence page table: nil pool")
	}
	return &SequencePageTable{
		Pool: pool,
	}, nil
}

// NumPages returns the number of logical pages currently mapped in `BlockTable`.
func (s *SequencePageTable) NumPages() int {
	if s == nil {
		return 0
	}
	return len(s.BlockTable)
}

// ForkSequence creates a new SequencePageTable sharing all physical pages of `s`
// by incrementing page reference counts in O(num_pages) with zero byte copies.
// Subsequent appends or mutations to any shared page (`refCount > 1`) automatically
// trigger a single-page Copy-on-Write split.
func (s *SequencePageTable) ForkSequence() (*SequencePageTable, error) {
	if s == nil || s.Pool == nil {
		return nil, errors.New("sequence page table: nil receiver or pool")
	}
	if s.inSpecAppend {
		return nil, errors.New("sequence page table: cannot fork while speculative append is active")
	}

	clonedTable := make([]int32, len(s.BlockTable))
	for i, pageID := range s.BlockTable {
		if err := s.Pool.RetainPage(pageID); err != nil {
			for j := 0; j < i; j++ {
				if relErr := s.Pool.ReleasePage(clonedTable[j]); relErr != nil {
					return nil, relErr
				}
			}
			return nil, err
		}
		clonedTable[i] = pageID
	}
	s.Pool.zeroCopyForks++

	return &SequencePageTable{
		Pool:         s.Pool,
		BlockTable:   clonedTable,
		SeqLen:       s.SeqLen,
		CommittedLen: s.CommittedLen,
	}, nil
}

// Release frees all physical page references held by `s`.
func (s *SequencePageTable) Release() error {
	if s == nil || s.Pool == nil {
		return nil
	}
	for _, pageID := range s.BlockTable {
		if err := s.Pool.ReleasePage(pageID); err != nil {
			return err
		}
	}
	s.BlockTable = nil
	s.SeqLen = 0
	s.CommittedLen = 0
	s.inSpecAppend = false
	s.specBaseLen = 0
	return nil
}

// ensureExclusivePage performs a single-page Copy-on-Write split if `logicalPage`
// is currently shared (`refCount > 1`), copying only the `validTokensInPage`
// active tokens of that page into a freshly allocated physical page.
func (s *SequencePageTable) ensureExclusivePage(logicalPage, validTokensInPage int) (int32, error) {
	oldPage := s.BlockTable[logicalPage]
	if s.Pool.RefCount(oldPage) <= 1 {
		return oldPage, nil
	}

	newPage, err := s.Pool.AllocPage()
	if err != nil {
		return -1, err
	}
	copied := s.Pool.copyPagePrefixTokens(newPage, oldPage, validTokensInPage)
	if err := s.Pool.ReleasePage(oldPage); err != nil {
		return -1, err
	}
	s.BlockTable[logicalPage] = newPage
	s.Pool.cowCopies++
	s.Pool.bytesCopiedOnWrite += copied
	return newPage, nil
}

// AppendTokens appends `numTokens` of FP32 Key and Value vectors (`[numTokens, NumKVHeads, HeadDim]`)
// to the sequence, quantizing each 32-element block to FP8 (`E4M3` + `E8M0` scale) on the fly
// (`mk_paged_kv_append_fp8`). When appending to a partially-filled shared tail page (`refCount > 1`),
// `AppendTokens` automatically allocates a fresh physical page, copies only the valid prefix tokens
// of that single page, decrements the old page's refCount, and writes the new token.
func (s *SequencePageTable) AppendTokens(k, v []float32, numTokens int) error {
	if s == nil || s.Pool == nil {
		return errors.New("sequence page table: nil receiver or pool")
	}
	if numTokens <= 0 {
		return fmt.Errorf("sequence page table: numTokens (%d) must be > 0", numTokens)
	}
	stride := s.Pool.NumKVHeads * s.Pool.HeadDim
	want := numTokens * stride
	if len(k) != want || len(v) != want {
		return fmt.Errorf("sequence page table: k/v len (%d, %d) != expected %d", len(k), len(v), want)
	}

	pageSize := s.Pool.PageSize
	for t := 0; t < numTokens; t++ {
		logicalPos := s.SeqLen
		logicalPage := logicalPos / pageSize
		pageOffset := logicalPos % pageSize

		var physPage int32
		if pageOffset == 0 {
			if logicalPage != len(s.BlockTable) {
				return fmt.Errorf("sequence page table: corrupted block table len %d at logicalPage %d", len(s.BlockTable), logicalPage)
			}
			allocID, err := s.Pool.AllocPage()
			if err != nil {
				return err
			}
			s.BlockTable = append(s.BlockTable, allocID)
			physPage = allocID
		} else {
			if logicalPage >= len(s.BlockTable) {
				return fmt.Errorf("sequence page table: logicalPage %d out of range [0, %d)", logicalPage, len(s.BlockTable))
			}
			exclID, err := s.ensureExclusivePage(logicalPage, pageOffset)
			if err != nil {
				return err
			}
			physPage = exclID
		}

		kTok := k[t*stride : (t+1)*stride]
		vTok := v[t*stride : (t+1)*stride]
		s.Pool.writeQuantizedToken(physPage, pageOffset, kTok, vTok)
		s.SeqLen++
		if !s.inSpecAppend {
			s.CommittedLen = s.SeqLen
		}
	}
	return nil
}

// WriteTokenAt overwrites logical token position `pos` (`0 <= pos < s.SeqLen`),
// performing a single-page Copy-on-Write split if the target page is shared (`refCount > 1`).
func (s *SequencePageTable) WriteTokenAt(pos int, k, v []float32) error {
	if s == nil || s.Pool == nil {
		return errors.New("sequence page table: nil receiver or pool")
	}
	if pos < 0 || pos >= s.SeqLen {
		return fmt.Errorf("sequence page table: pos %d out of range [0, %d)", pos, s.SeqLen)
	}
	stride := s.Pool.NumKVHeads * s.Pool.HeadDim
	if len(k) != stride || len(v) != stride {
		return fmt.Errorf("sequence page table: k/v len (%d, %d) != stride %d", len(k), len(v), stride)
	}

	pageSize := s.Pool.PageSize
	logicalPage := pos / pageSize
	pageOffset := pos % pageSize

	validInPage := pageSize
	if logicalPage == len(s.BlockTable)-1 {
		rem := s.SeqLen % pageSize
		if rem != 0 {
			validInPage = rem
		}
	}

	physPage, err := s.ensureExclusivePage(logicalPage, validInPage)
	if err != nil {
		return err
	}
	s.Pool.writeQuantizedToken(physPage, pageOffset, k, v)
	return nil
}

// ReadToken reconstructs the FP32 Key and Value vectors `[NumKVHeads * HeadDim]` at logical `pos`.
func (s *SequencePageTable) ReadToken(pos int) (k, v []float32, err error) {
	if s == nil || s.Pool == nil {
		return nil, nil, errors.New("sequence page table: nil receiver or pool")
	}
	if pos < 0 || pos >= s.SeqLen {
		return nil, nil, fmt.Errorf("sequence page table: pos %d out of range [0, %d)", pos, s.SeqLen)
	}
	logicalPage := pos / s.Pool.PageSize
	pageOffset := pos % s.Pool.PageSize
	return s.Pool.ReadDequantizedToken(s.BlockTable[logicalPage], pageOffset)
}

// BeginSpecAppend starts a transactional speculative verification append step at `CommittedLen`.
func (s *SequencePageTable) BeginSpecAppend() error {
	if s == nil || s.Pool == nil {
		return errors.New("sequence page table: nil receiver or pool")
	}
	s.inSpecAppend = true
	s.specBaseLen = s.CommittedLen
	return nil
}

// RollbackSpecAppend discards rejected speculative tokens beyond `acceptedCount`
// (keeping `acceptedCount + 1` speculative tokens `[0 .. acceptedCount]`, or `0`
// tokens when `acceptedCount == -1`), freeing any newly allocated overflow pages
// beyond `specBaseLen + acceptedCount + 1` back to `Pool` and restoring the exact
// logical token count and tail page state.
func (s *SequencePageTable) RollbackSpecAppend(acceptedCount int) error {
	if s == nil || s.Pool == nil {
		return errors.New("sequence page table: nil receiver or pool")
	}
	if !s.inSpecAppend {
		return errors.New("sequence page table: RollbackSpecAppend called without active BeginSpecAppend")
	}
	if acceptedCount < -1 {
		return fmt.Errorf("sequence page table: invalid acceptedCount %d", acceptedCount)
	}
	keepCount := acceptedCount + 1
	targetLen := s.specBaseLen + keepCount
	if targetLen > s.SeqLen {
		return fmt.Errorf("sequence page table: targetLen %d exceeds current SeqLen %d", targetLen, s.SeqLen)
	}

	pageSize := s.Pool.PageSize
	targetPages := 0
	if targetLen > 0 {
		targetPages = (targetLen + pageSize - 1) / pageSize
	}

	// Free all newly allocated overflow pages beyond targetPages in reverse order.
	for pIdx := len(s.BlockTable) - 1; pIdx >= targetPages; pIdx-- {
		pageID := s.BlockTable[pIdx]
		if err := s.Pool.ReleasePage(pageID); err != nil {
			return err
		}
	}
	s.BlockTable = s.BlockTable[:targetPages]

	// Clear any rejected speculative token slots in the surviving tail page.
	if targetPages > 0 && targetLen%pageSize != 0 {
		tailPageID := s.BlockTable[targetPages-1]
		if s.Pool.RefCount(tailPageID) == 1 {
			s.Pool.clearPageTokenRange(tailPageID, targetLen%pageSize, pageSize)
		}
	}

	s.SeqLen = targetLen
	s.CommittedLen = targetLen
	return nil
}

// CommitSpecAppend finalizes a speculative append step with `acceptedCount`
// accepted draft tokens, rolling back any rejected tail tokens/pages first and
// advancing `CommittedLen` to `specBaseLen + acceptedCount + 1`.
func (s *SequencePageTable) CommitSpecAppend(acceptedCount int) error {
	if s == nil || s.Pool == nil {
		return errors.New("sequence page table: nil receiver or pool")
	}
	if !s.inSpecAppend {
		return errors.New("sequence page table: CommitSpecAppend called without active BeginSpecAppend")
	}
	if acceptedCount < 0 {
		return fmt.Errorf("sequence page table: negative acceptedCount %d", acceptedCount)
	}
	targetLen := s.specBaseLen + acceptedCount + 1
	if targetLen > s.SeqLen {
		return fmt.Errorf("sequence page table: targetLen %d exceeds current SeqLen %d", targetLen, s.SeqLen)
	}
	if targetLen < s.SeqLen {
		if err := s.RollbackSpecAppend(acceptedCount); err != nil {
			return err
		}
	}
	s.CommittedLen = targetLen
	s.SeqLen = targetLen
	s.inSpecAppend = false
	return nil
}

// AttendPagedFlashDecodeFP8 executes tiled online-softmax FlashDecode (`mk_paged_flash_decode_fp8`)
// over the sequence's non-contiguous FP8 (`E4M3` + `E8M0`) page table using a fixed 64-token
// tile (`PagedKVFlashTileKV = 64`), dequantizing `E4M3 * 2^(e8m0 - 127)` on the fly.
func (s *SequencePageTable) AttendPagedFlashDecodeFP8(q []float32, scale float32) ([]float32, error) {
	if s == nil || s.Pool == nil {
		return nil, errors.New("sequence page table: nil receiver or pool")
	}
	if s.Pool.TablesOnly() {
		return nil, errTablesOnly
	}
	if s.SeqLen <= 0 {
		return nil, errors.New("sequence page table: cannot attend over empty sequence (SeqLen=0)")
	}
	p := s.Pool
	if len(q) == 0 || len(q)%p.HeadDim != 0 {
		return nil, fmt.Errorf("paged flash decode fp8: query len %d is not a positive multiple of headDim %d", len(q), p.HeadDim)
	}
	numQHeads := len(q) / p.HeadDim
	if numQHeads%p.NumKVHeads != 0 {
		return nil, fmt.Errorf("paged flash decode fp8: numQHeads %d not divisible by numKVHeads %d", numQHeads, p.NumKVHeads)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(p.HeadDim)))
	}

	gqaRatio := numQHeads / p.NumKVHeads
	out := make([]float32, len(q))

	var tileScores [PagedKVFlashTileKV]float32
	var tileProbs [PagedKVFlashTileKV]float32

	for qh := 0; qh < numQHeads; qh++ {
		kvHead := qh / gqaRatio
		qVec := q[qh*p.HeadDim : (qh+1)*p.HeadDim]
		acc := out[qh*p.HeadDim : (qh+1)*p.HeadDim]

		runningMax := float32(-math.MaxFloat32)
		var runningSum float32

		for tileBase := 0; tileBase < s.SeqLen; tileBase += PagedKVFlashTileKV {
			tileCount := s.SeqLen - tileBase
			if tileCount > PagedKVFlashTileKV {
				tileCount = PagedKVFlashTileKV
			}

			tileMax := float32(-math.MaxFloat32)
			for t := 0; t < tileCount; t++ {
				logicalPos := tileBase + t
				logicalPage := logicalPos / p.PageSize
				pageOffset := logicalPos % p.PageSize
				physPage := int(s.BlockTable[logicalPage])

				slotIdx := (physPage*p.PageSize+pageOffset)*p.NumKVHeads + kvHead
				kDataBase := slotIdx * p.HeadDim
				kScaleBase := slotIdx * p.ScaleBlocksPerHead

				var dot float32
				for b := 0; b < p.ScaleBlocksPerHead; b++ {
					blockScale := DecodeE8M0Scale(p.KScales[kScaleBase+b])
					baseD := b * PagedKVFP8BlockSize
					var blockDot float32
					for i := 0; i < PagedKVFP8BlockSize; i++ {
						blockDot += qVec[baseD+i] * DecodeFP8E4M3(p.KPages[kDataBase+baseD+i])
					}
					dot += blockDot * blockScale
				}
				score := dot * scale
				tileScores[t] = score
				if score > tileMax {
					tileMax = score
				}
			}

			newMax := runningMax
			if tileMax > newMax {
				newMax = tileMax
			}
			var rescaleOld float32
			if runningMax > -math.MaxFloat32/2 {
				rescaleOld = float32(math.Exp(float64(runningMax - newMax)))
			}

			var tileSum float32
			for t := 0; t < tileCount; t++ {
				prob := float32(math.Exp(float64(tileScores[t] - newMax)))
				tileProbs[t] = prob
				tileSum += prob
			}

			for d := 0; d < p.HeadDim; d++ {
				acc[d] *= rescaleOld
			}

			for t := 0; t < tileCount; t++ {
				prob := tileProbs[t]
				logicalPos := tileBase + t
				logicalPage := logicalPos / p.PageSize
				pageOffset := logicalPos % p.PageSize
				physPage := int(s.BlockTable[logicalPage])

				slotIdx := (physPage*p.PageSize+pageOffset)*p.NumKVHeads + kvHead
				vDataBase := slotIdx * p.HeadDim
				vScaleBase := slotIdx * p.ScaleBlocksPerHead

				for b := 0; b < p.ScaleBlocksPerHead; b++ {
					vScale := DecodeE8M0Scale(p.VScales[vScaleBase+b])
					baseD := b * PagedKVFP8BlockSize
					wScale := prob * vScale
					for i := 0; i < PagedKVFP8BlockSize; i++ {
						acc[baseD+i] += wScale * DecodeFP8E4M3(p.VPages[vDataBase+baseD+i])
					}
				}
			}

			runningSum = runningSum*rescaleOld + tileSum
			runningMax = newMax
		}

		if runningSum > 0 {
			inv := 1.0 / runningSum
			for d := 0; d < p.HeadDim; d++ {
				acc[d] *= inv
			}
		}
	}

	return out, nil
}

// AttendPagedVerifyMQAFP8 evaluates M = `numVerify` query tokens in parallel over
// the paged FP8 (`E4M3` + `E8M0`) KV cache (`[0 .. basePos + numVerify - 1]`),
// matching `mk_paged_verify_mqa_fp8`.
// When `treeMask` is nil or empty, linear causal masking (`k_pos <= basePos + q_idx`)
// is applied. When `len(treeMask) == numVerify`, speculative position
// `k_pos >= basePos` (`k_tree_idx = k_pos - basePos`) is attended iff
// `((treeMask[q_idx] >> k_tree_idx) & 1) != 0`.
func (s *SequencePageTable) AttendPagedVerifyMQAFP8(q []float32, basePos, numVerify int, treeMask []uint16, scale float32) ([]float32, error) {
	if s == nil || s.Pool == nil {
		return nil, errors.New("sequence page table: nil receiver or pool")
	}
	if s.Pool.TablesOnly() {
		return nil, errTablesOnly
	}
	p := s.Pool
	if basePos < 0 || numVerify <= 0 || basePos+numVerify > s.SeqLen {
		return nil, fmt.Errorf("paged verify mqa fp8: invalid basePos=%d numVerify=%d for SeqLen=%d", basePos, numVerify, s.SeqLen)
	}
	if len(q) == 0 || len(q)%(numVerify*p.HeadDim) != 0 {
		return nil, fmt.Errorf("paged verify mqa fp8: query len %d not divisible by numVerify(%d)*headDim(%d)", len(q), numVerify, p.HeadDim)
	}
	numQHeads := len(q) / (numVerify * p.HeadDim)
	if numQHeads%p.NumKVHeads != 0 {
		return nil, fmt.Errorf("paged verify mqa fp8: numQHeads %d not divisible by numKVHeads %d", numQHeads, p.NumKVHeads)
	}
	if len(treeMask) != 0 && len(treeMask) != numVerify {
		return nil, fmt.Errorf("paged verify mqa fp8: treeMask len %d != numVerify %d", len(treeMask), numVerify)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(p.HeadDim)))
	}

	gqaRatio := numQHeads / p.NumKVHeads
	totalLen := basePos + numVerify
	out := make([]float32, len(q))

	var tileScores [PagedKVFlashTileKV]float32
	var tileProbs [PagedKVFlashTileKV]float32

	for qIdx := 0; qIdx < numVerify; qIdx++ {
		queryLogicalPos := basePos + qIdx
		var maskBits uint16
		if len(treeMask) == numVerify {
			maskBits = treeMask[qIdx]
		}

		for qh := 0; qh < numQHeads; qh++ {
			kvHead := qh / gqaRatio
			qOffset := (qIdx*numQHeads + qh) * p.HeadDim
			qVec := q[qOffset : qOffset+p.HeadDim]
			acc := out[qOffset : qOffset+p.HeadDim]

			runningMax := float32(-math.MaxFloat32)
			var runningSum float32

			for tileBase := 0; tileBase < totalLen; tileBase += PagedKVFlashTileKV {
				tileCount := totalLen - tileBase
				if tileCount > PagedKVFlashTileKV {
					tileCount = PagedKVFlashTileKV
				}

				tileMax := float32(-math.MaxFloat32)
				for t := 0; t < tileCount; t++ {
					kPos := tileBase + t
					allowed := false
					if kPos < basePos {
						allowed = true
					} else {
						kTreeIdx := kPos - basePos
						if len(treeMask) == numVerify {
							allowed = ((maskBits >> uint(kTreeIdx)) & 1) != 0
						} else {
							allowed = kPos <= queryLogicalPos
						}
					}
					if !allowed {
						tileScores[t] = float32(-math.MaxFloat32)
						continue
					}

					logicalPage := kPos / p.PageSize
					pageOffset := kPos % p.PageSize
					physPage := int(s.BlockTable[logicalPage])

					slotIdx := (physPage*p.PageSize+pageOffset)*p.NumKVHeads + kvHead
					kDataBase := slotIdx * p.HeadDim
					kScaleBase := slotIdx * p.ScaleBlocksPerHead

					var dot float32
					for b := 0; b < p.ScaleBlocksPerHead; b++ {
						blockScale := DecodeE8M0Scale(p.KScales[kScaleBase+b])
						baseD := b * PagedKVFP8BlockSize
						var blockDot float32
						for i := 0; i < PagedKVFP8BlockSize; i++ {
							blockDot += qVec[baseD+i] * DecodeFP8E4M3(p.KPages[kDataBase+baseD+i])
						}
						dot += blockDot * blockScale
					}
					score := dot * scale
					tileScores[t] = score
					if score > tileMax {
						tileMax = score
					}
				}

				newMax := runningMax
				if tileMax > newMax {
					newMax = tileMax
				}
				var rescaleOld float32
				if runningMax > -math.MaxFloat32/2 && newMax > -math.MaxFloat32/2 {
					rescaleOld = float32(math.Exp(float64(runningMax - newMax)))
				}

				var tileSum float32
				for t := 0; t < tileCount; t++ {
					sc := tileScores[t]
					if sc <= -math.MaxFloat32/2 || newMax <= -math.MaxFloat32/2 {
						tileProbs[t] = 0
						continue
					}
					prob := float32(math.Exp(float64(sc - newMax)))
					tileProbs[t] = prob
					tileSum += prob
				}

				for d := 0; d < p.HeadDim; d++ {
					acc[d] *= rescaleOld
				}

				for t := 0; t < tileCount; t++ {
					prob := tileProbs[t]
					if prob == 0 {
						continue
					}
					kPos := tileBase + t
					logicalPage := kPos / p.PageSize
					pageOffset := kPos % p.PageSize
					physPage := int(s.BlockTable[logicalPage])

					slotIdx := (physPage*p.PageSize+pageOffset)*p.NumKVHeads + kvHead
					vDataBase := slotIdx * p.HeadDim
					vScaleBase := slotIdx * p.ScaleBlocksPerHead

					for b := 0; b < p.ScaleBlocksPerHead; b++ {
						vScale := DecodeE8M0Scale(p.VScales[vScaleBase+b])
						baseD := b * PagedKVFP8BlockSize
						wScale := prob * vScale
						for i := 0; i < PagedKVFP8BlockSize; i++ {
							acc[baseD+i] += wScale * DecodeFP8E4M3(p.VPages[vDataBase+baseD+i])
						}
					}
				}

				runningSum = runningSum*rescaleOld + tileSum
				runningMax = newMax
			}

			if runningSum > 0 {
				inv := 1.0 / runningSum
				for d := 0; d < p.HeadDim; d++ {
					acc[d] *= inv
				}
			}
		}
	}

	return out, nil
}
