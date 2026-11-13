package cudaplan

import "context"

// ExportNewHostCompletion exports newHostCompletion for package-external unit testing.
func ExportNewHostCompletion(waitFn func(context.Context) error, destroyFn func() error, releases ...func()) *Completion {
	return newHostCompletion(waitFn, destroyFn, releases...)
}

// SetPipelineFailure makes ExecutePipeline fail the submission of a stage
// when f returns an error. A nil f removes it.
func SetPipelineFailure(p *ExecutablePlan, f func(stage, microbatch int) error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pipe.inject = f
}
