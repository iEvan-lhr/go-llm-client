// Package turn adapts one provider response. It never runs tools or initiates
// the next model request.
package turn

import (
	"context"
	"fmt"

	"github.com/iEvan-lhr/go-llm-client/spec"
)

type Stream struct {
	ctx      context.Context
	config   *spec.RequestConfig
	protocol spec.Protocol
	started  map[int]string
	indices  map[string]int
	aborted  bool
}

// Run delays all completed-call events until the provider has finished the
// turn and the complete set of function calls has been checked.
func Run(ctx context.Context, config *spec.RequestConfig, protocol spec.Protocol, request func(*Stream) (*spec.Response, error)) (*spec.Response, error) {
	s := &Stream{ctx: ctx, config: config, protocol: protocol, started: make(map[int]string), indices: make(map[string]int)}
	result, err := request(s)
	if err == nil {
		err = ctx.Err()
	}
	if err == nil {
		err = s.finish(result)
	}
	if err != nil {
		if !s.aborted {
			failure := spec.TurnEvent{Type: spec.TurnFailed, Err: err, FinishReason: spec.FinishFailed}
			if result != nil {
				failure.ResponseID, failure.Model, failure.Status, failure.Usage = result.ID, result.Model, result.Status, result.Usage
				switch why := result.FinishReason(); why {
				case spec.FinishLength, spec.FinishFiltered, spec.FinishIncomplete:
					failure.FinishReason = why
				}
			}
			_ = s.emit(failure)
		}
		return nil, err
	}
	return result, nil
}

func (s *Stream) emit(event spec.TurnEvent) error {
	if s.config.TurnCallback == nil {
		return nil
	}
	event.Protocol = s.protocol
	err := s.config.TurnCallback(s.ctx, event)
	s.aborted = err != nil
	return err
}

func (s *Stream) Text(text string) error {
	if text == "" {
		return nil
	}
	if s.config.StreamCallback != nil {
		if err := s.config.StreamCallback(s.ctx, text); err != nil {
			return err
		}
	}
	return s.emit(spec.TurnEvent{Type: spec.TurnTextDelta, Delta: text})
}

// Tool receives the current identity and only the newly arrived arguments.
func (s *Stream) Tool(index int, id, name, fragment string) error {
	previous, started := s.started[index]
	if index < 0 || (previous != "" && id != "" && previous != id) {
		return fmt.Errorf("%w: inconsistent call at index %d", spec.ErrInvalidToolCall, index)
	}
	if id == "" {
		id = previous
	}
	if id != "" {
		if other, ok := s.indices[id]; ok && index != other {
			return fmt.Errorf("%w: duplicate call ID at index %d", spec.ErrInvalidToolCall, index)
		}
		s.indices[id] = index
	}
	s.started[index] = id
	event := spec.TurnEvent{Type: spec.TurnToolCallStarted, Index: index, CallID: id, Name: name}
	if !started {
		if err := s.emit(event); err != nil {
			return err
		}
	}
	if fragment != "" {
		event.Type, event.Delta = spec.TurnToolArgumentsDelta, fragment
		return s.emit(event)
	}
	return nil
}

func (s *Stream) finish(r *spec.Response) error {
	if err := r.ValidateToolCalls(); err != nil {
		return err
	}
	calls := r.Message.ToolCalls
	// Some gateways only send a terminal snapshot. Announce its calls too.
	for pos, call := range calls {
		index, ok := s.indices[call.ID]
		if !ok {
			index = pos
			if call.Index != nil {
				index = *call.Index
			}
			if r.Protocol == spec.ProtocolResponses && r.Responses != nil {
				for i, item := range r.Responses.Output {
					if item.Type == "function_call" && item.CallID == call.ID {
						index = i
						break
					}
				}
			}
			if err := s.Tool(index, call.ID, call.Function.Name, ""); err != nil {
				return err
			}
		}
	}
	if len(s.started) != len(calls) {
		return fmt.Errorf("%w: stream ended with unconfirmed calls", spec.ErrInvalidToolCall)
	}
	if s.config.TurnCallback == nil {
		return nil
	}
	for _, call := range calls {
		index := s.indices[call.ID]
		if call.Index != nil {
			copyIndex := *call.Index
			call.Index = &copyIndex
		}
		if err := s.emit(spec.TurnEvent{Type: spec.TurnToolCallCompleted, Index: index, CallID: call.ID, Name: call.Function.Name, Call: &call}); err != nil {
			return err
		}
	}
	event := spec.TurnEvent{Type: spec.TurnCompleted, ResponseID: r.ID, Model: r.Model, Status: r.Status, FinishReason: r.FinishReason(), Usage: r.Usage}
	if r.Usage != nil {
		usage := event
		usage.Type = spec.TurnUsage
		if err := s.emit(usage); err != nil {
			return err
		}
	}
	return s.emit(event)
}
