package turn

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"

	"github.com/iEvan-lhr/go-llm-client/internal/requester"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

// ChatHooks holds per-request adaptations for compatible endpoints.
type ChatHooks struct {
	Observe    func([]byte)
	FilterText func(chunk string, final bool) string
}

// Chat shares Chat Completions decoding across compatible providers.
func Chat(ctx context.Context, config *spec.RequestConfig, client *requester.Requester, url string, headers http.Header, body map[string]any, hooks *ChatHooks) (*spec.Response, error) {
	return Run(ctx, config, spec.ProtocolChatCompletions, func(s *Stream) (*spec.Response, error) {
		if err := AdaptTools(body, spec.ProtocolChatCompletions); err != nil {
			return nil, err
		}
		var completion *spec.ChatCompletionResponse
		var raw []byte
		var err error
		if stream, _ := body["stream"].(bool); stream || config.Streaming {
			body["stream"] = true
			resp, err := client.PostStream(ctx, url, headers, body)
			if err != nil {
				return nil, err
			}
			defer resp.Body.Close()
			completion, err = s.readChat(resp, hooks)
			if err != nil {
				return nil, err
			}
		} else {
			raw, err = client.Post(ctx, url, headers, body)
			if err != nil {
				return nil, err
			}
			if hooks != nil && hooks.Observe != nil {
				hooks.Observe(raw)
			}
			completion, err = decodeChat(raw)
			if err != nil {
				return nil, err
			}
		}
		if len(completion.Choices) == 0 {
			return nil, fmt.Errorf("chat completions: no choices in response")
		}
		first := &completion.Choices[0]
		if first.Message.Role == "" {
			first.Message.Role = spec.RoleAssistant
		}
		if first.Message.Content == "" {
			first.Message.Content = first.Message.PlainText()
		}
		if first.Message.Content == "" {
			first.Message.Content = first.Message.Refusal
		}
		if raw != nil && hooks != nil && hooks.FilterText != nil {
			first.Message.Content = hooks.FilterText(first.Message.Content, true)
		}
		if completion.Model == "" {
			completion.Model, _ = body["model"].(string)
		}
		if raw == nil {
			raw, err = json.Marshal(completion)
			if err != nil {
				return nil, err
			}
		}
		result := &spec.Response{Protocol: spec.ProtocolChatCompletions, ID: completion.ID, Model: completion.Model,
			Message: first.Message, Usage: completion.Usage, ChatCompletion: completion, RawResponse: raw}
		if first.FinishReason != nil {
			result.Status = *first.FinishReason
		}
		return result, nil
	})
}

func decodeChat(raw []byte) (*spec.ChatCompletionResponse, error) {
	var wire struct {
		spec.ChatCompletionResponse
		RequestID string          `json:"request_id"`
		Error     *spec.APIError  `json:"error"`
		Usage     json.RawMessage `json:"usage"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, fmt.Errorf("chat completions: decode response: %w", err)
	}
	if wire.Error != nil {
		return nil, wire.Error
	}
	if wire.ID == "" {
		wire.ID = wire.RequestID
	}
	wire.ChatCompletionResponse.Usage = spec.NormalizeUsage(wire.Usage)
	return &wire.ChatCompletionResponse, nil
}

func (s *Stream) readChat(response *http.Response, hooks *ChatHooks) (*spec.ChatCompletionResponse, error) {
	completion := &spec.ChatCompletionResponse{}
	var content, reasoning, refusal strings.Builder
	msg := spec.Message{Role: spec.RoleAssistant}
	calls := make(map[int]*partialCall)
	var finish *string
	var sawChoice bool
	var otherChoices []spec.ChatChoice
	done := false
	err := ScanSSE(response, func(data string) error {
		if strings.TrimSpace(data) == "[DONE]" {
			done = true
			return ErrDone
		}
		raw := []byte(data)
		if hooks != nil && hooks.Observe != nil {
			hooks.Observe(raw)
		}
		if s.config.EventCallback != nil {
			var header struct {
				Type string `json:"type"`
			}
			if err := json.Unmarshal(raw, &header); err != nil {
				return fmt.Errorf("chat completions: invalid stream event: %w", err)
			}
			if header.Type == "" {
				header.Type = "chat.completion.chunk"
			}
			if err := s.config.EventCallback(s.ctx, spec.StreamEvent{Protocol: s.protocol, Type: header.Type, Raw: json.RawMessage(data)}); err != nil {
				return err
			}
		}
		chunk, err := decodeChat(raw)
		if err != nil {
			return err
		}
		if completion.ID == "" {
			completion.ID = chunk.ID
		}
		if completion.Model == "" {
			completion.Model = chunk.Model
		}
		if completion.Object == "" {
			completion.Object = chunk.Object
		}
		if completion.Created == 0 {
			completion.Created = chunk.Created
		}
		if completion.ServiceTier == "" {
			completion.ServiceTier = chunk.ServiceTier
		}
		if completion.SystemFingerprint == "" {
			completion.SystemFingerprint = chunk.SystemFingerprint
		}
		if chunk.Usage != nil {
			completion.Usage = chunk.Usage
		}
		for _, choice := range chunk.Choices {
			if choice.Index != 0 {
				if choice.FinishReason != nil {
					otherChoices = append(otherChoices, spec.ChatChoice{Index: choice.Index, FinishReason: choice.FinishReason})
				}
				continue
			}
			sawChoice = true
			delta := choice.Delta
			if finish != nil && len(delta.ToolCalls) > 0 {
				return fmt.Errorf("%w: tool delta after finish", spec.ErrInvalidToolCall)
			}
			if choice.FinishReason != nil && *choice.FinishReason != "" {
				finish = choice.FinishReason
			}
			if delta.Role != "" {
				msg.Role = delta.Role
			}
			if delta.ReasoningContent != "" {
				reasoning.WriteString(delta.ReasoningContent)
				if cb := s.config.ReasoningCallback; cb != nil {
					if err := cb(s.ctx, delta.ReasoningContent); err != nil {
						return err
					}
				}
			}
			if text := delta.PlainText(); text != "" {
				if hooks != nil && hooks.FilterText != nil {
					text = hooks.FilterText(text, false)
				}
				content.WriteString(text)
				if err := s.Text(text); err != nil {
					return err
				}
			}
			if delta.Refusal != "" {
				refusal.WriteString(delta.Refusal)
				if content.Len() == 0 {
					if err := s.Text(delta.Refusal); err != nil {
						return err
					}
				}
			}
			msg.Annotations = append(msg.Annotations, delta.Annotations...)
			if err := s.mergeCalls(calls, delta.ToolCalls); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if !sawChoice || (!done && (finish == nil || len(calls) > 0)) {
		return nil, fmt.Errorf("chat completions: stream ended before terminal event: %w", io.ErrUnexpectedEOF)
	}
	if hooks != nil && hooks.FilterText != nil {
		tail := hooks.FilterText("", true)
		content.WriteString(tail)
		if err := s.Text(tail); err != nil {
			return nil, err
		}
	}
	msg.Content, msg.ReasoningContent, msg.Refusal = content.String(), reasoning.String(), refusal.String()
	indices := make([]int, 0, len(calls))
	for index := range calls {
		indices = append(indices, index)
	}
	slices.Sort(indices)
	for _, index := range indices {
		part := calls[index]
		msg.ToolCalls = append(msg.ToolCalls, spec.ToolCall{Index: &index, ID: part.id, Type: part.kind, Function: spec.FunctionCall{Name: part.name, Arguments: part.args.String()}})
	}
	completion.Choices = append([]spec.ChatChoice{{Index: 0, Message: msg, FinishReason: finish}}, otherChoices...)
	return completion, nil
}

type partialCall struct {
	id, kind, name string
	args           strings.Builder
}

// Parallel calls may interleave. Never attach a fragment to the last call
// simply because it was the most recently updated one.
func (s *Stream) mergeCalls(calls map[int]*partialCall, deltas []spec.ToolCall) error {
	for pos, delta := range deltas {
		index := pos
		if delta.Index != nil {
			index = *delta.Index
		} else if known, ok := s.indices[delta.ID]; ok {
			index = known
		} else if delta.ID != "" {
			for calls[index] != nil && calls[index].id != "" {
				index++
			}
		} else if len(deltas) == 1 && len(calls) != 0 {
			if len(calls) > 1 {
				return fmt.Errorf("%w: ambiguous fragment without index or ID", spec.ErrInvalidToolCall)
			}
			for key := range calls {
				index = key
			}
		}
		call := calls[index]
		if call == nil {
			call = &partialCall{kind: "function"}
			calls[index] = call
		}
		if delta.ID != "" {
			call.id = delta.ID
		}
		if delta.Type != "" {
			call.kind = delta.Type
		}
		if name := delta.Function.Name; name != "" && name != call.name {
			call.name += name
		}
		call.args.WriteString(delta.Function.Arguments)
		if err := s.Tool(index, call.id, call.name, delta.Function.Arguments); err != nil {
			return err
		}
	}
	return nil
}
