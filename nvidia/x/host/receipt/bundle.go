package receipt

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// A Bundle is a content-addressed blob store holding the bytes a receipt
// refers to by digest. Blob "sha256:<hex>" is the file
// <Dir>/sha256/<hex>.
type Bundle struct {
	// Dir is the blobs directory, by default "blobs" next to receipt.json.
	Dir string
}

// DefaultBlobsDir returns the default blobs directory for the receipt at
// receiptPath: "blobs" in the same directory.
func DefaultBlobsDir(receiptPath string) string {
	return filepath.Join(filepath.Dir(receiptPath), "blobs")
}

// A MissingBlobError reports that a blob a check needs is not in the bundle.
type MissingBlobError struct {
	Digest string
}

func (e *MissingBlobError) Error() string {
	return "missing blob " + e.Digest
}

// Path returns the file path of the blob with the given digest.
func (b *Bundle) Path(digest string) (string, error) {
	if !ValidDigest(digest) {
		return "", fmt.Errorf("invalid blob digest %q", digest)
	}
	return filepath.Join(b.Dir, "sha256", strings.TrimPrefix(digest, "sha256:")), nil
}

// Has reports whether the bundle holds the blob with the given digest.
// It does not check the blob's contents.
func (b *Bundle) Has(digest string) bool {
	p, err := b.Path(digest)
	if err != nil {
		return false
	}
	_, err = os.Stat(p)
	return err == nil
}

// Open returns the bytes of the blob with the given digest after checking
// that they hash to it. A blob that is not present yields a
// [*MissingBlobError].
func (b *Bundle) Open(digest string) ([]byte, error) {
	p, err := b.Path(digest)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, &MissingBlobError{Digest: digest}
	}
	if err != nil {
		return nil, fmt.Errorf("read blob %s: %w", digest, err)
	}
	if got := DigestBytes(data); got != digest {
		return nil, fmt.Errorf("blob %s: content digest is %s", digest, got)
	}
	return data, nil
}

// OpenTensor returns the tensor named by rec, checking its digest and that
// its byte length matches its dtype and shape.
func (b *Bundle) OpenTensor(rec TensorRecord) (Tensor, error) {
	data, err := b.Open(rec.SHA256)
	if err != nil {
		return Tensor{}, err
	}
	size, err := ByteSize(rec.DType, rec.Shape)
	if err != nil {
		return Tensor{}, fmt.Errorf("tensor %s: %w", rec.Name, err)
	}
	if int64(len(data)) != size {
		return Tensor{}, fmt.Errorf("tensor %s: %d bytes, want %d for %s%v", rec.Name, len(data), size, rec.DType, rec.Shape)
	}
	return Tensor{Name: rec.Name, DType: rec.DType, Shape: rec.Shape, Data: data}, nil
}
