package turn

import (
	"fmt"
	"strings"

	"github.com/iEvan-lhr/go-llm-client/spec"
)

// AdaptTools accepts both nested Chat and flat Responses function schemas.
// Only rewrite function tools. Preserve native hosted tools and exact numbers.
func AdaptTools(body map[string]any, protocol spec.Protocol) error {
	if body["tools"] == nil && body["tool_choice"] == nil && body["parallel_tool_calls"] == nil {
		return nil
	}
	params, err := spec.SnapshotParameters(map[string]any{"tools": body["tools"], "tool_choice": body["tool_choice"]})
	if err != nil {
		return err
	}
	if params["tools"] != nil {
		tools, ok := params["tools"].([]any)
		if !ok {
			return fmt.Errorf("tools must be an array")
		}
		names := make(map[string]bool)
		for i, value := range tools {
			tool, ok := value.(map[string]any)
			if !ok || tool["type"] != "function" {
				continue
			}
			fn, nested := tool["function"].(map[string]any)
			if !nested {
				fn = tool
				delete(fn, "type")
			}
			name, _ := fn["name"].(string)
			if strings.TrimSpace(name) == "" || names[name] {
				return fmt.Errorf("function tool %d has a missing or duplicate name", i)
			}
			names[name] = true
			switch protocol {
			case spec.ProtocolChatCompletions:
				if !nested {
					tools[i] = map[string]any{"type": "function", "function": fn}
				}
			case spec.ProtocolResponses:
				fn["type"] = "function"
				tools[i] = fn
			case spec.ProtocolAnthropicMessages:
				schema := fn["parameters"]
				if schema == nil {
					schema = map[string]any{"type": "object", "properties": map[string]any{}}
				}
				delete(fn, "parameters")
				fn["input_schema"] = schema
				tools[i] = fn
			}
		}
		body["tools"] = tools
	}
	choice := params["tool_choice"]
	if obj, ok := choice.(map[string]any); ok && obj["type"] == "function" {
		name, _ := obj["name"].(string)
		if nested, ok := obj["function"].(map[string]any); ok {
			name, _ = nested["name"].(string)
		}
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("function tool_choice requires a name")
		}
		switch protocol {
		case spec.ProtocolChatCompletions:
			choice = map[string]any{"type": "function", "function": map[string]any{"name": name}}
		case spec.ProtocolResponses:
			choice = spec.NamedFunctionToolChoice(name)
		case spec.ProtocolAnthropicMessages:
			choice = map[string]any{"type": "tool", "name": name}
		}
	}
	if protocol == spec.ProtocolAnthropicMessages {
		if kind, ok := choice.(string); ok {
			if kind == "required" {
				kind = "any"
			}
			choice = map[string]any{"type": kind}
		}
		if enabled, ok := body["parallel_tool_calls"].(bool); ok {
			delete(body, "parallel_tool_calls")
			if choice == nil {
				choice = map[string]any{"type": "auto"}
			}
			if obj, ok := choice.(map[string]any); ok && obj["type"] != "none" {
				obj["disable_parallel_tool_use"] = !enabled
			}
		}
	}
	if choice != nil {
		body["tool_choice"] = choice
	}
	return nil
}
