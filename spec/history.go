package spec

import "encoding/json"

// Keep native replay fields out of ordinary Chat Completions wire messages.
// The storage representation also preserves both Content and Parts.
type storedMessage struct {
	Role             Role              `json:"role"`
	Content          string            `json:"content"`
	Parts            []ContentPart     `json:"parts,omitempty"`
	Name             string            `json:"name,omitempty"`
	ToolCallID       string            `json:"tool_call_id,omitempty"`
	ToolCalls        []ToolCall        `json:"tool_calls,omitempty"`
	Refusal          string            `json:"refusal,omitempty"`
	Annotations      []json.RawMessage `json:"annotations,omitempty"`
	ReasoningContent string            `json:"reasoning_content,omitempty"`
	AnthropicContent json.RawMessage   `json:"anthropic_content,omitempty"`
	ResponsesOutput  json.RawMessage   `json:"responses_output,omitempty"`
}

// MarshalHistory encodes private conversation state for server-side storage.
// This may include signed reasoning blocks. Keep it separate from UI data.
func MarshalHistory(messages []Message) ([]byte, error) {
	history := make([]storedMessage, len(messages))
	for i := range messages {
		history[i] = storedMessage(messages[i])
	}
	return json.Marshal(history)
}

// UnmarshalHistory restores a snapshot produced by MarshalHistory.
func UnmarshalHistory(data []byte) ([]Message, error) {
	var history []storedMessage
	if err := json.Unmarshal(data, &history); err != nil {
		return nil, err
	}
	messages := make([]Message, len(history))
	for i := range history {
		messages[i] = Message(history[i])
	}
	return messages, nil
}
