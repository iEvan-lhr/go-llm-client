package spec

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// TurnEventType describes one model turn. A turn can request several tools.
type TurnEventType string

const (
	TurnTextDelta          TurnEventType = "text.delta"
	TurnToolCallStarted    TurnEventType = "tool_call.started"
	TurnToolArgumentsDelta TurnEventType = "tool_call.arguments.delta"
	TurnToolCallCompleted  TurnEventType = "tool_call.completed"
	TurnUsage              TurnEventType = "usage"
	TurnCompleted          TurnEventType = "turn.completed"
	TurnFailed             TurnEventType = "turn.failed"
)

// FinishReason groups equivalent terminal states. Response.Status retains the
// provider's original reason, including states that do not have a mapping.
type FinishReason string

const (
	FinishStop       FinishReason = "stop"
	FinishToolCalls  FinishReason = "tool_calls"
	FinishLength     FinishReason = "length"
	FinishFiltered   FinishReason = "content_filter"
	FinishIncomplete FinishReason = "incomplete"
	FinishFailed     FinishReason = "failed"
	FinishUnknown    FinishReason = "unknown"
)

// FinishReason describes the model turn, not the lifetime of application jobs.
func (r *Response) FinishReason() FinishReason {
	if r == nil {
		return FinishUnknown
	}
	status := r.Status
	if status == "incomplete" && r.Responses != nil && r.Responses.IncompleteDetails != nil {
		switch r.Responses.IncompleteDetails.Reason {
		case "max_output_tokens":
			return FinishLength
		case "content_filter":
			return FinishFiltered
		}
	}
	switch status {
	case "stop", "completed", "end_turn", "stop_sequence":
		if len(r.Message.ToolCalls) != 0 {
			return FinishToolCalls
		}
		return FinishStop
	case "tool_calls", "tool_use":
		return FinishToolCalls
	case "length", "max_tokens", "max_output_tokens":
		return FinishLength
	case "content_filter", "refusal":
		return FinishFiltered
	case "incomplete", "pause_turn":
		return FinishIncomplete
	case "failed", "error", "cancelled", "canceled":
		return FinishFailed
	default:
		return FinishUnknown
	}
}

// TurnEvent is the provider-neutral view of a streamed response. Index is the
// native tool, output or content-block index. It can be sparse. ID and Name
// may arrive after the first fragment. Delta is text or an argument fragment.
// Only TurnToolCallCompleted carries a fully assembled Call. Wait for the
// entire request to return successfully before executing any of its calls.
type TurnEvent struct {
	Type         TurnEventType
	Protocol     Protocol
	Index        int
	CallID       string
	Name         string
	Delta        string
	Call         *ToolCall
	ResponseID   string
	Model        string
	Status       string
	FinishReason FinishReason
	Usage        *Usage
	Err          error
}

// TurnCallback runs serially on the request goroutine. Returning an error
// stops delivery and aborts this request. Raw events remain available through
// WithEventCallback. Reasoning is only sent to WithReasoningCallback.
type TurnCallback func(context.Context, TurnEvent) error

// WithTurnCallback enables streaming and normalized events for a single turn.
func WithTurnCallback(callback TurnCallback) Option {
	return func(config *RequestConfig) {
		config.Streaming = true
		config.TurnCallback = callback
	}
}

// WithTools sets the tool list for this request. NewFunctionTool definitions
// are adapted to the selected protocol. Native hosted tools are passed through.
func WithTools(tools ...ResponseTool) Option {
	return WithParameter("tools", append([]ResponseTool{}, tools...))
}

// WithToolChoice accepts AutoToolChoice, RequiredToolChoice, NoneToolChoice,
// NamedFunctionToolChoice or a provider-native choice.
func WithToolChoice(choice any) Option { return WithParameter("tool_choice", choice) }

// WithParallelToolCalls lets a supporting model return multiple calls in one
// turn. Scheduling and executing them is the caller's responsibility.
func WithParallelToolCalls(enabled bool) Option { return WithParameter("parallel_tool_calls", enabled) }

// ErrInvalidToolCall identifies incomplete or ambiguous function calls.
var ErrInvalidToolCall = errors.New("invalid tool call")

// ValidateToolCalls checks the whole set before any completed call is exposed.
// Applications still need to authorize the requested tools and check schemas.
func (r *Response) ValidateToolCalls() error {
	if r == nil {
		return fmt.Errorf("%w: missing response", ErrInvalidToolCall)
	}
	if len(r.Message.ToolCalls) == 0 {
		if r.Status == "tool_calls" || r.Status == "tool_use" {
			return fmt.Errorf("%w: missing calls for %q", ErrInvalidToolCall, r.Status)
		}
		return nil
	}
	if r.Message.Role != "" && r.Message.Role != RoleAssistant {
		return fmt.Errorf("%w: expected an assistant message", ErrInvalidToolCall)
	}
	switch r.Protocol {
	case ProtocolChatCompletions:
		if r.Status != "tool_calls" && r.Status != "stop" {
			return fmt.Errorf("%w: unexpected finish reason %q", ErrInvalidToolCall, r.Status)
		}
	case ProtocolResponses:
		if r.Status != "completed" {
			return fmt.Errorf("%w: response status %q", ErrInvalidToolCall, r.Status)
		}
		if r.Responses != nil {
			for _, item := range r.Responses.Output {
				if item.Type == "function_call" && item.Status != "" && item.Status != "completed" {
					return fmt.Errorf("%w: function call status %q", ErrInvalidToolCall, item.Status)
				}
			}
		}
	case ProtocolAnthropicMessages:
		if r.Status != "tool_use" {
			return fmt.Errorf("%w: unexpected stop reason %q", ErrInvalidToolCall, r.Status)
		}
	}
	seen := make(map[string]bool, len(r.Message.ToolCalls))
	for i, call := range r.Message.ToolCalls {
		if strings.TrimSpace(call.ID) == "" || seen[call.ID] {
			return fmt.Errorf("%w at position %d: missing or duplicate ID", ErrInvalidToolCall, i)
		}
		seen[call.ID] = true
		if (call.Type != "" && call.Type != "function") || strings.TrimSpace(call.Function.Name) == "" {
			return fmt.Errorf("%w at position %d: expected a named function", ErrInvalidToolCall, i)
		}
		args := strings.TrimSpace(call.Function.Arguments)
		if !strings.HasPrefix(args, "{") || !json.Valid([]byte(args)) {
			return fmt.Errorf("%w at position %d: arguments must be a JSON object", ErrInvalidToolCall, i)
		}
	}
	return nil
}

// AppendToolResults builds the next request with the original assistant
// message and exactly one result per call. Results may arrive in any order.
// It never executes tools, changes history or sends another request.
func (r *Response) AppendToolResults(history []Message, results ...Message) ([]Message, error) {
	if err := r.ValidateToolCalls(); err != nil {
		return nil, err
	}
	if len(r.Message.ToolCalls) == 0 || len(results) != len(r.Message.ToolCalls) {
		return nil, fmt.Errorf("expected one result per tool call, got %d calls and %d results", len(r.Message.ToolCalls), len(results))
	}
	byID := make(map[string]Message, len(results))
	for _, result := range results {
		if result.Role != RoleTool || result.ToolCallID == "" || len(result.ToolCalls) != 0 {
			return nil, errors.New("expected a tool result with a call ID")
		}
		if _, ok := byID[result.ToolCallID]; ok {
			return nil, fmt.Errorf("duplicate result for call %q", result.ToolCallID)
		}
		byID[result.ToolCallID] = result
	}
	next := make([]Message, 0, len(history)+1+len(results))
	next = append(next, history...)
	assistant := r.Message
	assistant.Role = RoleAssistant
	next = append(next, assistant)
	for _, call := range r.Message.ToolCalls {
		result, ok := byID[call.ID]
		if !ok {
			return nil, fmt.Errorf("missing result for call %q", call.ID)
		}
		next = append(next, result)
	}
	return CloneMessages(next), nil
}
