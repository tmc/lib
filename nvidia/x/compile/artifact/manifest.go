package artifact

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// ManifestVersion is the schema version emitted by BuildManifest.
	ManifestVersion = 1

	// DefaultChunkSize is the default chunk size (64 MiB) used when chunkSize is 0.
	DefaultChunkSize int64 = 64 << 20

	// MaxChunkSize is the maximum permitted chunk size (4 GiB).
	MaxChunkSize int64 = 4 << 30
)

// ErrChecksumMismatch reports that chunk data did not match its expected CRC32C checksum.
var ErrChecksumMismatch = errors.New("artifact: chunk checksum mismatch")

var crc32cTable = crc32.MakeTable(crc32.Castagnoli)

// SourceKind identifies the compiled cache kind carried by a Manifest.
// Numeric values match ModelExpress MxSourceType for wire-level manifest sealing compatibility.
type SourceKind int32

const (
	KindWeights           SourceKind = 0
	KindLoRA              SourceKind = 1
	KindCUDAGraph         SourceKind = 2
	KindTorchCompileCache SourceKind = 3
	KindTritonCache       SourceKind = 4
	KindDeepGEMMCache     SourceKind = 5
	KindTileLangCache     SourceKind = 6
	KindCuTeDSLCache      SourceKind = 7
	KindFlashInferCache   SourceKind = 8
	KindTVMFFICache       SourceKind = 9
)

// String returns the canonical snake_case name of k.
func (k SourceKind) String() string {
	switch k {
	case KindWeights:
		return "weights"
	case KindLoRA:
		return "lora"
	case KindCUDAGraph:
		return "cuda_graph"
	case KindTorchCompileCache:
		return "torch_compile_cache"
	case KindTritonCache:
		return "triton_cache"
	case KindDeepGEMMCache:
		return "deep_gemm_cache"
	case KindTileLangCache:
		return "tilelang_cache"
	case KindCuTeDSLCache:
		return "cute_dsl_cache"
	case KindFlashInferCache:
		return "flashinfer_cache"
	case KindTVMFFICache:
		return "tvm_ffi_cache"
	default:
		return fmt.Sprintf("source_kind(%d)", int32(k))
	}
}

// Manifest is a deterministic, content-addressed file and chunk inventory of a directory tree.
type Manifest struct {
	Version   int          `json:"manifest_version"`
	Kind      SourceKind   `json:"mx_source_type"`
	ChunkSize int64        `json:"chunk_size"`
	Files     []FileEntry  `json:"files"`
	Chunks    []ChunkEntry `json:"chunks"`
}

// FileEntry describes one regular file in a Manifest.
type FileEntry struct {
	FileIndex uint32 `json:"file_index"`
	Path      string `json:"path"`
	Size      int64  `json:"size"`
	CRC32C    string `json:"checksum"`
}

// ChunkEntry describes one byte range of a FileEntry in a Manifest.
type ChunkEntry struct {
	ChunkIndex uint32 `json:"chunk_index"`
	FileIndex  uint32 `json:"file_index"`
	FileOffset int64  `json:"file_offset"`
	Length     int64  `json:"length"`
	CRC32C     string `json:"checksum"`
}

// BuildManifest walks root, skips symlinks, rejects files escaping root, sorts
// regular files lexicographically by clean slash-separated relative path,
// computes per-file and per-chunk Castagnoli CRC32C checksums, and returns the
// Manifest together with its 64-hex-character SHA-256 artifact ID.
//
// Zero-byte regular files are included in Files with checksum "00000000" and
// produce no entries in Chunks.
func BuildManifest(root string, kind SourceKind, chunkSize int64) (*Manifest, string, error) {
	if chunkSize <= 0 {
		return nil, "", fmt.Errorf("artifact: chunk size must be positive, got %d", chunkSize)
	}
	if chunkSize > MaxChunkSize {
		return nil, "", fmt.Errorf("artifact: chunk size %d exceeds maximum %d", chunkSize, MaxChunkSize)
	}
	if root == "" {
		return nil, "", errors.New("artifact: root directory cannot be empty")
	}

	absRoot, err := filepath.Abs(root)
	if err != nil {
		return nil, "", fmt.Errorf("artifact: resolve root: %w", err)
	}
	canonRoot, err := filepath.EvalSymlinks(absRoot)
	if err != nil {
		return nil, "", fmt.Errorf("artifact: canonicalize root: %w", err)
	}
	info, err := os.Stat(canonRoot)
	if err != nil {
		return nil, "", fmt.Errorf("artifact: stat root: %w", err)
	}
	if !info.IsDir() {
		return nil, "", fmt.Errorf("artifact: root is not a directory: %s", canonRoot)
	}

	type diskFile struct {
		relPath  string
		fullPath string
	}
	var collected []diskFile
	if err := collectRegularFiles(canonRoot, canonRoot, func(rel, full string) {
		collected = append(collected, diskFile{relPath: rel, fullPath: full})
	}); err != nil {
		return nil, "", err
	}

	slices.SortFunc(collected, func(a, b diskFile) int {
		return strings.Compare(a.relPath, b.relPath)
	})

	files := make([]FileEntry, 0, len(collected))
	chunks := make([]ChunkEntry, 0)
	for i, df := range collected {
		if i > math.MaxUint32 {
			return nil, "", errors.New("artifact: file count exceeds uint32")
		}
		fileIdx := uint32(i)
		size, fileSum, fileChunks, err := hashFileAndChunks(df.fullPath, fileIdx, len(chunks), chunkSize)
		if err != nil {
			return nil, "", err
		}
		files = append(files, FileEntry{
			FileIndex: fileIdx,
			Path:      df.relPath,
			Size:      size,
			CRC32C:    fileSum,
		})
		chunks = append(chunks, fileChunks...)
	}

	m := &Manifest{
		Version:   ManifestVersion,
		Kind:      kind,
		ChunkSize: chunkSize,
		Files:     files,
		Chunks:    chunks,
	}
	artifactID, err := m.Seal()
	if err != nil {
		return nil, "", err
	}
	return m, artifactID, nil
}

func collectRegularFiles(root, dir string, emit func(rel, full string)) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return fmt.Errorf("artifact: read directory %s: %w", dir, err)
	}
	for _, entry := range entries {
		full := filepath.Join(dir, entry.Name())
		linfo, err := os.Lstat(full)
		if err != nil {
			return fmt.Errorf("artifact: lstat %s: %w", full, err)
		}
		mode := linfo.Mode()
		if mode&os.ModeSymlink != 0 {
			continue
		}
		if mode.IsDir() {
			if err := collectRegularFiles(root, full, emit); err != nil {
				return err
			}
			continue
		}
		if !mode.IsRegular() {
			continue
		}
		canon, err := filepath.EvalSymlinks(full)
		if err != nil {
			return fmt.Errorf("artifact: canonicalize %s: %w", full, err)
		}
		rel, err := filepath.Rel(root, canon)
		if err != nil {
			return fmt.Errorf("artifact: relative path for %s: %w", canon, err)
		}
		if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
			return fmt.Errorf("artifact: file resolves outside root: %s", full)
		}
		emit(filepath.ToSlash(rel), canon)
	}
	return nil
}

func hashFileAndChunks(path string, fileIndex uint32, firstChunkIndex int, chunkSize int64) (int64, string, []ChunkEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, "", nil, fmt.Errorf("artifact: open %s: %w", path, err)
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return 0, "", nil, fmt.Errorf("artifact: stat %s: %w", path, err)
	}
	size := info.Size()
	if size == 0 {
		return 0, fmt.Sprintf("%08x", uint32(0)), nil, nil
	}

	const ioBufSize = 64 << 10
	buf := make([]byte, ioBufSize)
	var fileCRC uint32
	var offset int64
	var chunks []ChunkEntry

	for offset < size {
		remaining := size - offset
		chunkLen := min(remaining, chunkSize)
		var chunkCRC uint32
		var readInChunk int64

		for readInChunk < chunkLen {
			toRead := int64(len(buf))
			if left := chunkLen - readInChunk; left < toRead {
				toRead = left
			}
			n, err := io.ReadFull(f, buf[:toRead])
			if err != nil {
				return 0, "", nil, fmt.Errorf("artifact: read %s at offset %d: %w", path, offset+readInChunk, err)
			}
			chunkCRC = crc32.Update(chunkCRC, crc32cTable, buf[:n])
			fileCRC = crc32.Update(fileCRC, crc32cTable, buf[:n])
			readInChunk += int64(n)
		}

		chunkIdx := firstChunkIndex + len(chunks)
		if chunkIdx > math.MaxUint32 {
			return 0, "", nil, errors.New("artifact: chunk count exceeds uint32")
		}
		chunks = append(chunks, ChunkEntry{
			ChunkIndex: uint32(chunkIdx),
			FileIndex:  fileIndex,
			FileOffset: offset,
			Length:     chunkLen,
			CRC32C:     fmt.Sprintf("%08x", chunkCRC),
		})
		offset += chunkLen
	}

	return size, fmt.Sprintf("%08x", fileCRC), chunks, nil
}

// Seal computes the canonical compact UTF-8 JSON representation of m and
// returns its 64-character lowercase hexadecimal SHA-256 digest.
func (m *Manifest) Seal() (string, error) {
	if m == nil {
		return "", errors.New("artifact: nil manifest")
	}
	canonical := *m
	if canonical.Files == nil {
		canonical.Files = []FileEntry{}
	}
	if canonical.Chunks == nil {
		canonical.Chunks = []ChunkEntry{}
	}

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(canonical); err != nil {
		return "", fmt.Errorf("artifact: encode manifest: %w", err)
	}
	raw := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

// TotalSize returns the sum of file sizes in m, reporting an error on int64 overflow.
func (m *Manifest) TotalSize() (int64, error) {
	if m == nil {
		return 0, errors.New("artifact: nil manifest")
	}
	var total int64
	for _, f := range m.Files {
		if f.Size < 0 {
			return 0, fmt.Errorf("artifact: negative file size %d for %q", f.Size, f.Path)
		}
		if f.Size > math.MaxInt64-total {
			return 0, errors.New("artifact: manifest total size overflow")
		}
		total += f.Size
	}
	return total, nil
}

// ChunkPage returns up to limit chunks starting at index start, together with
// nextStart (or 0 when no more chunks remain).
func (m *Manifest) ChunkPage(start, limit int) (chunks []ChunkEntry, nextStart int, err error) {
	if m == nil {
		return nil, 0, errors.New("artifact: nil manifest")
	}
	if start < 0 {
		return nil, 0, fmt.Errorf("artifact: negative page start %d", start)
	}
	if limit <= 0 {
		return nil, 0, fmt.Errorf("artifact: page limit must be positive, got %d", limit)
	}
	if start >= len(m.Chunks) {
		return nil, 0, nil
	}
	end := min(start+limit, len(m.Chunks))
	out := make([]ChunkEntry, end-start)
	copy(out, m.Chunks[start:end])
	if end < len(m.Chunks) {
		nextStart = end
	}
	return out, nextStart, nil
}

// VerifyChunk validates that data matches chunk.Length and chunk.CRC32C.
func VerifyChunk(data []byte, chunk ChunkEntry) error {
	if int64(len(data)) != chunk.Length {
		return fmt.Errorf("%w: chunk %d length %d, want %d", ErrChecksumMismatch, chunk.ChunkIndex, len(data), chunk.Length)
	}
	got := fmt.Sprintf("%08x", crc32.Checksum(data, crc32cTable))
	if got != chunk.CRC32C {
		return fmt.Errorf("%w: chunk %d crc32c %s, want %s", ErrChecksumMismatch, chunk.ChunkIndex, got, chunk.CRC32C)
	}
	return nil
}
