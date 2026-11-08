package cupticallback

import (
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

type rawCallbackData struct {
	callbackSite        cupti.ApiCallbackSite
	functionName        *byte
	functionParams      unsafe.Pointer
	functionReturnValue unsafe.Pointer
	symbolName          *byte
	context             driver.Context
	contextUid          uint32
	correlationData     *uint64
	correlationId       uint32
}

func decodeEvent(userdata uintptr, domain cupti.CallbackDomain, cbid uint32, cbdata unsafe.Pointer, reentrant bool) *Event {
	evt := &Event{
		Userdata:  userdata,
		Domain:    domain,
		ID:        cbid,
		Reentrant: reentrant,
		Raw:       cbdata,
	}

	if cbdata == nil {
		return evt
	}

	switch domain {
	case cupti.CbDomainDriverApi, cupti.CbDomainRuntimeApi:
		raw := (*rawCallbackData)(cbdata)
		api := &ApiData{
			CallbackSite:        raw.callbackSite,
			FunctionName:        goString(raw.functionName),
			SymbolName:          goString(raw.symbolName),
			FunctionParams:      raw.functionParams,
			FunctionReturnValue: raw.functionReturnValue,
			Context:             raw.context,
			ContextUid:          raw.contextUid,
			CorrelationId:       raw.correlationId,
		}
		if raw.correlationData != nil {
			api.CorrelationData = *raw.correlationData
		}
		evt.Api = api
		evt.Name = api.FunctionName

	case cupti.CbDomainResource:
		raw := (*cupti.ResourceData)(cbdata)
		evt.Res = &ResourceData{
			Context:            raw.Context,
			ResourceHandle:     raw.ResourceHandle[0],
			ResourceDescriptor: raw.ResourceDescriptor,
		}

	case cupti.CbDomainSynchronize:
		raw := (*cupti.SynchronizeData)(cbdata)
		evt.Sync = &SynchronizeData{
			Context: raw.Context,
			Stream:  raw.Stream,
		}

	case cupti.CbDomainNvtx:
		raw := (*struct {
			functionName *byte
		})(cbdata)
		nvtx := &NvtxData{
			FunctionName: goString(raw.functionName),
		}
		evt.Nvtx = nvtx
		evt.Name = nvtx.FunctionName

	case cupti.CbDomainState:
		raw := (*cupti.StateData)(cbdata)
		evt.State = &StateData{
			Notification: raw.Notification,
		}
	}

	return evt
}

func goString(p *byte) string {
	if p == nil {
		return ""
	}
	var b []byte
	for ptr := p; *ptr != 0; ptr = (*byte)(unsafe.Add(unsafe.Pointer(ptr), 1)) {
		b = append(b, *ptr)
	}
	return string(b)
}
