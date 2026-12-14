// Package zhipu implements the ZHIPU AI Chat Completions API.
package zhipu

import (
	"context"
	"fmt"
	"net/http"

	"github.com/iEvan-lhr/go-llm-client/internal/requester"
	"github.com/iEvan-lhr/go-llm-client/internal/turn"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

const defaultAPIURL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

type clientImpl struct {
	requester *requester.Requester
	config    spec.ClientConfig
}

type modelImpl struct {
	client *clientImpl
	name   string
}

// NewClient creates a ZHIPU AI client. The official Chat Completions endpoint
// is used unless it is overridden with spec.WithAPIURL.
func NewClient(opts ...spec.ClientOption) (spec.Client, error) {
	config := spec.NewClientConfig()
	config.APIURL = defaultAPIURL
	for _, opt := range opts {
		opt(config)
	}

	if config.APIKey == "" {
		return nil, fmt.Errorf("zhipu provider: API key is required, use spec.WithAPIKey()")
	}

	return &clientImpl{
		requester: &requester.Requester{HTTPClient: config.HTTPClient},
		config:    *config,
	}, nil
}

func (c *clientImpl) Model(name string) spec.Model {
	return &modelImpl{client: c, name: name}
}

func (m *modelImpl) Chat(ctx context.Context, messages []spec.Message, opts ...spec.Option) (*spec.Response, error) {
	config := spec.NewRequestConfig()
	for _, opt := range opts {
		opt(config)
	}

	requestBody := cloneParameters(config.Parameters)
	requestBody["model"] = m.name
	wireMessages, err := zhipuMessages(messages)
	if err != nil {
		return nil, err
	}
	requestBody["messages"] = wireMessages

	if config.Temperature != nil {
		requestBody["temperature"] = *config.Temperature
	}
	if config.MaxTokens != nil {
		requestBody["max_tokens"] = *config.MaxTokens
	}
	if config.TopP != nil {
		requestBody["top_p"] = *config.TopP
	}
	if config.Thinking != nil {
		thinking := map[string]any{}
		switch value := requestBody["thinking"].(type) {
		case map[string]any:
			for key, item := range value {
				thinking[key] = item
			}
		case map[string]string:
			for key, item := range value {
				thinking[key] = item
			}
		}
		thinkingType := "disabled"
		if *config.Thinking {
			thinkingType = "enabled"
		}
		thinking["type"] = thinkingType
		requestBody["thinking"] = thinking
	}
	if config.ReasoningEffort != "" {
		requestBody["reasoning_effort"] = config.ReasoningEffort
	}
	if config.WebSearch != nil {
		if err := applyHostedWebSearch(requestBody, *config.WebSearch); err != nil {
			return nil, err
		}
	}

	var calls []spec.WebSearchCall
	var citations []spec.URLCitation
	result, err := turn.Chat(ctx, config, m.client.requester, m.client.config.APIURL, m.headers(), requestBody, &turn.ChatHooks{Observe: func(raw []byte) {
		if found, sources := zhipuSearchMetadata(raw); len(found) != 0 {
			calls, citations = found, sources
		}
	}})
	if err != nil {
		return nil, err
	}
	result.WebSearchCalls, result.Citations = calls, citations
	return result, nil
}

func (m *modelImpl) headers() http.Header {
	headers := http.Header{}
	headers.Set("Content-Type", "application/json")
	headers.Set("Authorization", "Bearer "+m.client.config.APIKey)
	return headers
}

func cloneParameters(parameters map[string]any) map[string]any {
	cloned := make(map[string]any, len(parameters)+6)
	for key, value := range parameters {
		cloned[key] = value
	}
	return cloned
}

// zhipuMessages translates the library's provider-neutral multimodal parts to
// the names used by ZHIPU AI. Text, image, video, file, and audio inputs are
// all represented as Chat Completions content items.
func zhipuMessages(messages []spec.Message) ([]any, error) {
	result := make([]any, 0, len(messages))
	for messageIndex, message := range messages {
		role := message.Role
		// ZHIPU currently has no separate developer role. Treat it as a system
		// instruction so callers can reuse provider-neutral histories.
		if role == spec.RoleDeveloper {
			role = spec.RoleSystem
		}

		if len(message.Parts) == 0 {
			clone := message
			clone.Role = role
			result = append(result, &clone)
			continue
		}

		parts := make([]any, 0, len(message.Parts))
		for partIndex, part := range message.Parts {
			switch part.Type {
			case "text", "input_text":
				parts = append(parts, map[string]any{"type": "text", "text": part.Text})
			case "image_url", "input_image":
				if part.ImageURL == nil || part.ImageURL.URL == "" {
					return nil, fmt.Errorf("zhipu provider: message %d content part %d requires an image URL", messageIndex, partIndex)
				}
				parts = append(parts, map[string]any{"type": "image_url", "image_url": part.ImageURL})
			case "video_url", "input_video":
				if part.VideoURL == nil || part.VideoURL.URL == "" {
					return nil, fmt.Errorf("zhipu provider: message %d content part %d requires a video URL", messageIndex, partIndex)
				}
				parts = append(parts, map[string]any{"type": "video_url", "video_url": part.VideoURL})
			case "file_url", "file", "input_file":
				if part.FileURL == "" {
					return nil, fmt.Errorf("zhipu provider: message %d content part %d requires a file URL; inline file data and file IDs are not supported", messageIndex, partIndex)
				}
				parts = append(parts, map[string]any{
					"type":     "file_url",
					"file_url": map[string]any{"url": part.FileURL},
				})
			case "input_audio", "audio":
				if part.InputAudio == nil || part.InputAudio.Data == "" || part.InputAudio.Format == "" {
					return nil, fmt.Errorf("zhipu provider: message %d content part %d requires audio data and format", messageIndex, partIndex)
				}
				parts = append(parts, map[string]any{"type": "input_audio", "input_audio": part.InputAudio})
			default:
				parts = append(parts, part)
			}
		}

		wire := map[string]any{"role": role, "content": parts}
		if message.Name != "" {
			wire["name"] = message.Name
		}
		if message.ToolCallID != "" {
			wire["tool_call_id"] = message.ToolCallID
		}
		if len(message.ToolCalls) > 0 {
			wire["tool_calls"] = message.ReplayToolCalls()
		}
		if message.ReasoningContent != "" {
			wire["reasoning_content"] = message.ReasoningContent
		}
		result = append(result, wire)
	}
	return result, nil
}

func apiError(apiErr *spec.APIError) error {
	if apiErr.Code != "" {
		return fmt.Errorf("zhipu provider: API error (%s): %s", apiErr.Code, apiErr.Message)
	}
	return fmt.Errorf("zhipu provider: API error: %s", apiErr.Message)
}

var _ spec.Client = (*clientImpl)(nil)
var _ spec.Model = (*modelImpl)(nil)
