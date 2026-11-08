package cupticallback

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/cuptiversion"
)

// Collection reads native storage whose shape comes from cupti_callbacks.h,
// so every qualified CUPTI version has a measured witness for that header.
//
// Measured across the eight CUDA toolkits installed on the GB10 host, whose
// CUPTI_API_VERSION values are 24, 26, 28, 130001, 130101, 130202, 130301, and
// 130400: CUpti_CallbackData is 72 bytes, CUpti_ResourceData is 24 bytes,
// CUpti_ModuleResourceData is 24 bytes, CUpti_GraphData is 56 bytes,
// CUpti_SynchronizeData is 16 bytes, CUpti_NvtxData is 24 bytes, and
// CUpti_StreamAttrData is 24 bytes across all toolkits.
//
// peer-b's 2026-09-15 L4 report measured the same seven sizes against CUDA
// 12.9.41 headers, with CUPTI_API_VERSION and runtime version both 27. This
// admits that observed build; toolkit release names alone do not select a layout.
//
// 130200 is admitted on a different witness: it is [cupti.ApiVersion], the version
// the Go types in nvidia/cupti were generated from.
var qualified = []uint32{24, 26, 27, 28, 130001, 130101, 130200, 130202, 130301, 130400}

// supportedVersion reports whether CUPTI version v has a layout: a
// qualified version, or a later release in the same major, which uses the
// newest qualified layout at or below it (see [cuptiversion.Layout]).
func supportedVersion(v uint32) bool {
	_, ok := cuptiversion.Layout(v, qualified...)
	return ok
}

// CheckVersion verifies that the loaded CUPTI library version matches an
// admitted layout witness.
func CheckVersion() error {
	_, err := checkedVersion()
	return err
}

// checkedVersion returns the loaded CUPTI version if it is supported.
func checkedVersion() (uint32, error) {
	v, err := native.GetVersion()
	if err != nil {
		return 0, fmt.Errorf("cupticallback: get version: %w", err)
	}
	if !supportedVersion(v) {
		return 0, fmt.Errorf("cupticallback: unsupported CUPTI version %d", v)
	}
	return v, nil
}

// multiSubscriberVersion is the first CUPTI version whose
// CUpti_SubscriberParams has allowMultipleSubscribers (CUDA 13.2).
// CUDA 13.0 and 13.1 export cuptiSubscribe_v2 with a 32-byte
// CUpti_SubscriberParams that ends at oldSubscriberSize, so the symbol
// alone does not mean multiple subscribers can be requested.
const multiSubscriberVersion = 130200

// canSubscribeMultiple reports whether CUPTI version v, loaded with or
// without cuptiSubscribe_v2, accepts a request for multiple subscribers.
func canSubscribeMultiple(v uint32, hasV2 bool) bool {
	return hasV2 && v >= multiSubscriberVersion
}
