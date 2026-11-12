package cupticallback

import "github.com/tmc/lib/nvidia/cupti"

// A layer is the part of CUPTI this package calls. Tests replace [native]
// with a fake to exercise the subscription gate and fan-out without a GPU.
type layer interface {
	GetVersion() (uint32, error)
	HasSubscribeV2() bool
	Subscribe(callback, userdata uintptr) (cupti.Subscriber, error)
	SubscribeV2(callback, userdata uintptr, p *cupti.SubscriberParams) (cupti.Subscriber, error)
	Unsubscribe(s cupti.Subscriber) error
	EnableDomain(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain) error
	EnableCallback(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain, cbid uint32) error
	EnableAllDomains(s cupti.Subscriber, enable uint32) error
}

// native is the layer backed by the loaded libcupti.
var native layer = cuptiLayer{}

type cuptiLayer struct{}

func (cuptiLayer) GetVersion() (uint32, error) { return cupti.GetVersion() }
func (cuptiLayer) HasSubscribeV2() bool        { return cupti.HasSubscribeV2() }

func (cuptiLayer) Subscribe(callback, userdata uintptr) (cupti.Subscriber, error) {
	return cupti.Subscribe(callback, userdata)
}

func (cuptiLayer) SubscribeV2(callback, userdata uintptr, p *cupti.SubscriberParams) (cupti.Subscriber, error) {
	return cupti.SubscribeV2(callback, userdata, p)
}

func (cuptiLayer) Unsubscribe(s cupti.Subscriber) error { return s.Unsubscribe() }

func (cuptiLayer) EnableDomain(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain) error {
	return s.EnableDomain(enable, domain)
}

func (cuptiLayer) EnableCallback(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain, cbid uint32) error {
	return s.EnableCallback(enable, domain, cbid)
}

func (cuptiLayer) EnableAllDomains(s cupti.Subscriber, enable uint32) error {
	return s.EnableAllDomains(enable)
}
