package openrouter

import (
	"context"
	"fmt"
	"net/http"

	"github.com/iEvan-lhr/go-llm-client/internal/requester"
	"github.com/iEvan-lhr/go-llm-client/internal/turn"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

type clientImpl struct {
	requester *requester.Requester
	config    spec.ClientConfig
}

type modelImpl struct {
	client *clientImpl
	name   string
}

func NewClient(opts ...spec.ClientOption) (spec.Client, error) {
	config := spec.NewClientConfig()
	config.APIURL = "https://openrouter.ai/api/v1/chat/completions"

	for _, opt := range opts {
		opt(config)
	}

	if config.APIKey == "" {
		return nil, fmt.Errorf("openrouter provider: API key is required")
	}

	return &clientImpl{
		requester: &requester.Requester{
			HTTPClient: config.HTTPClient,
		},
		config: *config,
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

	requestBody := make(map[string]any)
	if config.Parameters != nil {
		for k, v := range config.Parameters {
			requestBody[k] = v
		}
	}

	requestBody["model"] = m.name
	requestBody["messages"] = messages

	if config.Temperature != nil {
		requestBody["temperature"] = *config.Temperature
	}
	if config.MaxTokens != nil {
		requestBody["max_tokens"] = *config.MaxTokens
	}
	if config.TopP != nil {
		requestBody["top_p"] = *config.TopP
	}

	if config.Provider != nil {
		requestBody["provider"] = config.Provider
	}
	// 【思考模式处理】OpenRouter 官方规范：传递 include_reasoning 从而分离思考内容
	if config.Thinking != nil {
		if *config.Thinking {
			requestBody["include_reasoning"] = true
		} else {
			requestBody["include_reasoning"] = false
		}
	} else {
		requestBody["include_reasoning"] = false
	}

	headers := http.Header{}
	headers.Set("Content-Type", "application/json")
	headers.Set("Authorization", "Bearer "+m.client.config.APIKey)

	if referer, ok := requestBody["HTTP-Referer"].(string); ok {
		headers.Set("HTTP-Referer", referer)
		delete(requestBody, "HTTP-Referer")
	}
	if title, ok := requestBody["X-Title"].(string); ok {
		headers.Set("X-Title", title)
		delete(requestBody, "X-Title")
	}

	return turn.Chat(ctx, config, m.client.requester, m.client.config.APIURL, headers, requestBody, nil)
}
