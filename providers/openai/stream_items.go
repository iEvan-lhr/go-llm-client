package openai

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/iEvan-lhr/go-llm-client/internal/turn"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

// Responses uses output_index for deltas, item.id for stream identity and
// call_id for function_call_output. Only call_id can be used for replay.
type streamItems struct {
	stream *turn.Stream
	calls  map[int]*streamFunction
	done   map[int]spec.ResponseOutputItem
}

type streamFunction struct {
	item spec.ResponseOutputItem
	args strings.Builder
}

func newStreamItems(stream *turn.Stream) *streamItems {
	return &streamItems{stream: stream, calls: make(map[int]*streamFunction), done: make(map[int]spec.ResponseOutputItem)}
}

func (items *streamItems) consume(event spec.StreamEvent) error {
	index := event.OutputIndex
	var item spec.ResponseOutputItem
	if index < 0 {
		return fmt.Errorf("openai responses: negative output index %d", index)
	}
	if event.Type == "response.output_item.added" || event.Type == "response.output_item.done" {
		if len(event.Item) == 0 {
			return fmt.Errorf("openai responses: missing output item at index %d", index)
		}
		if err := json.Unmarshal(event.Item, &item); err != nil {
			return fmt.Errorf("openai responses: decode output item: %w", err)
		}
		if item.Type != "function_call" {
			if items.calls[index] != nil {
				return fmt.Errorf("%w: mismatched item type at index %d", spec.ErrInvalidToolCall, index)
			}
			if event.Type == "response.output_item.done" {
				items.done[index] = item
			}
			return nil
		}
	}
	call := items.calls[index]
	if call == nil {
		call = &streamFunction{}
		items.calls[index] = call
	}
	if item.ID == "" {
		item.ID = event.ItemID
	}
	if item.Name == "" {
		item.Name = event.Name
	}
	if item.ID != "" && call.item.ID != "" && item.ID != call.item.ID {
		return fmt.Errorf("%w: different response items at index %d", spec.ErrInvalidToolCall, index)
	}
	if item.ID != "" {
		call.item.ID = item.ID
	}
	if item.CallID != "" {
		call.item.CallID = item.CallID
	}
	if item.Name != "" {
		if call.item.Name != "" && call.item.Name != item.Name {
			return fmt.Errorf("%w: mismatched function name at index %d", spec.ErrInvalidToolCall, index)
		}
		call.item.Name = item.Name
	}
	fragment := ""
	switch event.Type {
	case "response.output_item.added":
		fragment = item.Arguments
	case "response.function_call_arguments.delta":
		fragment = event.Delta
	case "response.function_call_arguments.done":
		// A full snapshot replaces the deltas, never append it again.
		call.item.Arguments = event.Arguments
		if call.item.Arguments == "" {
			call.item.Arguments = call.args.String()
		}
		// Some compatible streams omit output_item.done. Only a confirmed
		// arguments snapshot with a real call ID can fill that omission.
		if call.item.CallID != "" && call.item.Name != "" {
			call.item.Type = "function_call"
			items.done[index] = call.item
		}
	case "response.output_item.done":
		if item.ID == "" {
			item.ID = call.item.ID
		}
		if item.Arguments == "" {
			item.Arguments = call.item.Arguments
		}
		if item.Arguments == "" {
			item.Arguments = call.args.String()
		}
		if item.CallID == "" {
			item.CallID = call.item.CallID
		}
		if item.Name == "" {
			item.Name = call.item.Name
		}
		items.done[index] = item
	}
	call.args.WriteString(fragment)
	return items.stream.Tool(index, call.item.CallID, call.item.Name, fragment)
}

func (items *streamItems) ordered() []spec.ResponseOutputItem {
	indices := make([]int, 0, len(items.done))
	for index := range items.done {
		indices = append(indices, index)
	}
	slices.Sort(indices)
	ordered := make([]spec.ResponseOutputItem, 0, len(indices))
	for _, index := range indices {
		ordered = append(ordered, items.done[index])
	}
	return ordered
}

// Prefer the native terminal output. Some compatible endpoints send completed
// items separately and only include metadata in the last event.
func (items *streamItems) terminal(event spec.StreamEvent) (json.RawMessage, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(event.Response, &fields); err != nil {
		return nil, err
	}
	if fields == nil {
		return nil, fmt.Errorf("openai responses: missing terminal response")
	}
	changed := false
	if len(fields["status"]) == 0 || event.Type == "response.incomplete" {
		fields["status"], _ = json.Marshal(strings.TrimPrefix(event.Type, "response."))
		changed = true
	}
	output := fields["output"]
	if len(items.done) != 0 && (len(output) == 0 || string(output) == "[]" || string(output) == "null") {
		encoded, err := json.Marshal(items.ordered())
		if err != nil {
			return nil, err
		}
		fields["output"] = encoded
		changed = true
	}
	if !changed {
		return event.Response, nil
	}
	return json.Marshal(fields)
}
