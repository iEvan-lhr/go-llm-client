package generic

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"github.com/iEvan-lhr/go-llm-client/internal/requester"
	"github.com/iEvan-lhr/go-llm-client/internal/turn"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

// clientImpl 实现了 llm.Client
type clientImpl struct {
	requester *requester.Requester
	config    spec.ClientConfig
}

// modelImpl 实现了 llm.Model
type modelImpl struct {
	client *clientImpl
	name   string
}

// NewClient 是创建通用（私有化）客户端的入口函数。
func NewClient(opts ...spec.ClientOption) (spec.Client, error) {
	config := spec.NewClientConfig()
	// 应用所有用户传入的选项
	for _, opt := range opts {
		opt(config)
	}

	// 校验必要的配置
	if config.APIKey == "" {
		return nil, fmt.Errorf("generic provider: API key is required, use llm.WithAPIKey()")
	}
	if config.APIURL == "" {
		return nil, fmt.Errorf("generic provider: API URL is required for private deployment, use llm.WithAPIURL()")
	}

	return &clientImpl{
		requester: &requester.Requester{
			HTTPClient: config.HTTPClient,
		},
		config: *config,
	}, nil
}

// Model 实现了 llm.Client 接口的方法
func (c *clientImpl) Model(name string) spec.Model {
	return &modelImpl{client: c, name: name}
}

// Chat 实现了 llm.Model 接口的方法
func (m *modelImpl) Chat(ctx context.Context, messages []spec.Message, opts ...spec.Option) (*spec.Response, error) {
	config := spec.NewRequestConfig()
	for _, opt := range opts {
		opt(config)
	}
	requestBody := config.Parameters
	// 为了不修改用户传入的原始messages切片，我们创建一个副本
	processedMessages := make([]spec.Message, len(messages))
	copy(processedMessages, messages)

	// 【适配逻辑】将通用的 Thinking 选项翻译为修改 system prompt 的行为
	if config.Thinking != nil && !*config.Thinking {
		// 如果用户明确要求关闭思考 (WithThinking(false))
		// 我们需要找到 system prompt 并在其末尾追加 "/no_think"
		//foundSystem := false
		for i, msg := range processedMessages {
			if msg.Role == spec.RoleSystem {
				processedMessages[i].Content += "\n/no_think"
				//foundSystem = true
				break
			}
		}
	}

	if requestBody == nil {
		requestBody = make(map[string]any)
	}

	// 强制设置核心参数
	requestBody["model"] = m.name // 这里的name将是 "/mnt/Qwen3-30B-A3B/"
	requestBody["messages"] = processedMessages

	if config.Temperature != nil {
		requestBody["temperature"] = *config.Temperature
	} else {
		requestBody["temperature"] = spec.DefaultTemperature
	}
	if config.TopP != nil {
		requestBody["top_p"] = *config.TopP
	} else {
		requestBody["top_p"] = 1
	}

	headers := http.Header{}
	headers.Set("Content-Type", "application/json")
	// 这里的APIKey就是完整的 "Bearer aieif=..." 字符串
	headers.Set("Authorization", "Bearer "+m.client.config.APIKey)

	if config.MaxTokens != nil {
		requestBody["max_tokens"] = *config.MaxTokens
	}
	filter := &thinkFilter{}
	return turn.Chat(ctx, config, m.client.requester, m.client.config.APIURL, headers, requestBody, &turn.ChatHooks{FilterText: filter.text})
}

// Some local Qwen endpoints embed private reasoning in the content stream.
// Hold only a possible tag prefix between chunks, never the thinking body.
type thinkFilter struct {
	pending      string
	hidden       bool
	trimNewlines int
}

func (f *thinkFilter) text(chunk string, final bool) string {
	text := f.pending + chunk
	f.pending = ""
	var visible strings.Builder
	for text != "" {
		if f.trimNewlines > 0 {
			if text[0] == '\n' {
				f.trimNewlines--
				text = text[1:]
				continue
			}
			f.trimNewlines = 0
		}
		tag := "<think>"
		if f.hidden {
			tag = "</think>"
		}
		before, after, found := strings.Cut(text, tag)
		if !found && !final {
			for n := min(len(before), len(tag)-1); n > 0; n-- {
				if strings.HasSuffix(before, tag[:n]) {
					f.pending = tag[:n]
					before = before[:len(before)-n]
					break
				}
			}
		}
		if !f.hidden {
			visible.WriteString(before)
		}
		if !found {
			break
		}
		if f.hidden {
			f.trimNewlines = 2
		}
		f.hidden = !f.hidden
		text = after
	}
	return visible.String()
}
