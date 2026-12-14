package spec

import (
	"context"
	"net/http"
	"time"
)

// DefaultHTTPTimeout is the maximum duration of a complete HTTP request when
// callers do not provide a custom timeout.
const DefaultHTTPTimeout = 10 * time.Minute

// --- 1. Client Options ---
// 用于在创建顶级客户端（如Dashscope, OpenAI）时进行配置。

// ClientOption 是一个用于配置Client的函数类型。
type ClientOption func(c *ClientConfig)

// ClientConfig 存储了客户端级别的所有配置。
// 这是一个不导出的结构体，用户通过ClientOption函数来修改它。
type ClientConfig struct {
	APIKey       string
	APIURL       string
	HTTPClient   *http.Client
	Text2Image   bool
	SessionID    string
	UserAgent    string
	Organization string
	Project      string
}

// NewClientConfig 创建一个带有默认值的客户端配置。
func NewClientConfig() *ClientConfig {
	return &ClientConfig{
		HTTPClient: &http.Client{Timeout: DefaultHTTPTimeout},
	}
}

// WithAPIKey 设置提供商的API Key。
// 这是最常用的选项之一。
func WithAPIKey(key string) ClientOption {
	return func(c *ClientConfig) {
		c.APIKey = key
	}
}

// WithAPIURL 覆盖提供商默认的API基础URL。
// 在需要连接到代理服务器或私有部署模型时非常有用。
func WithAPIURL(url string) ClientOption {
	return func(c *ClientConfig) {
		c.APIURL = url
	}
}

func WithOrganization(organization string) ClientOption {
	return func(c *ClientConfig) { c.Organization = organization }
}

func WithProject(project string) ClientOption {
	return func(c *ClientConfig) { c.Project = project }
}

// WithSessionID sets a stable conversation identity for providers that require it.
func WithSessionID(id string) ClientOption {
	return func(c *ClientConfig) { c.SessionID = id }
}

// WithUserAgent identifies the application to providers that require it.
func WithUserAgent(userAgent string) ClientOption {
	return func(c *ClientConfig) { c.UserAgent = userAgent }
}

// WithHTTPClient 允许用户传入一个完全自定义的http.Client。
// 可用于配置复杂的网络设置，如自定义Transport、TLS配置或代理。
func WithHTTPClient(client *http.Client) ClientOption {
	return func(c *ClientConfig) {
		c.HTTPClient = client
	}
}

// WithTimeout sets the maximum duration of a complete HTTP request. It applies
// to the currently configured HTTP client; a zero value disables the client
// timeout, matching net/http.Client behavior.
func WithTimeout(timeout time.Duration) ClientOption {
	return func(c *ClientConfig) {
		if c.HTTPClient == nil {
			c.HTTPClient = &http.Client{}
		}
		c.HTTPClient.Timeout = timeout
	}
}

// --- 2. Request Options ---
// 用于在单次调用Chat方法时，微调该次请求的参数。

// Option 是一个用于配置单次API请求的函数类型。
type Option func(r *RequestConfig)

// StreamCallback 定义了流式回调函数。
// ctx: 上下文
// chunk: 本次收到的增量文本内容
// 返回 error 则中断流式接收
type StreamCallback func(ctx context.Context, chunk string) error

var DefaultTemperature = 0.2

// ReasoningEffort controls how much reasoning work a supported model performs.
// Supported values depend on the selected model; custom values remain possible
// by converting a string to ReasoningEffort.
type ReasoningEffort string

const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
)

// RequestConfig 存储了单次请求的所有配置。
type RequestConfig struct {
	Model       string
	Temperature *float32
	MaxTokens   *int
	TopP        *float32
	Streaming   bool

	// 【新增】StreamCallback 用于处理流式输出的每一个数据块
	StreamCallback StreamCallback

	// 【新增】ReasoningCallback 用于处理推理过程的每一个数据块
	ReasoningCallback StreamCallback

	// 【新增】Thinking 用于统一控制思考模式。
	// 使用指针 *bool 可以区分三种状态:
	// - nil:   用户未指定，使用Provider的默认行为。
	// - true:  用户明确要求开启思考模式。
	// - false: 用户明确要求关闭思考模式。
	Thinking *bool

	// ReasoningEffort 设置支持推理等级的模型所使用的思考强度。
	ReasoningEffort ReasoningEffort

	Parameters map[string]any

	// PromptCache controls provider-supported prompt prefix caching. Keep the
	// key stable for the same system prompt, tools, and model configuration.
	PromptCache *PromptCacheConfig

	// Responses API request fields that cannot be represented as chat messages.
	ResponseInput      any
	Instructions       any
	PreviousResponseID string
	WebSearch          *WebSearchConfig
	EventCallback      EventCallback
	// TurnCallback receives normalized text, tool and terminal events.
	TurnCallback TurnCallback

	text2Image bool
	imageEdit  bool
	Provider   map[string]any
}

// PromptCacheConfig describes a provider prompt-cache identity. Providers
// that do not expose an explicit cache key continue to use their automatic
// prefix-cache behavior.
type PromptCacheConfig struct {
	Key       string
	Retention string
	Options   any
	// Capabilities overrides support for a compatible endpoint. Nil preserves
	// the existing behavior of forwarding explicitly configured cache fields.
	Capabilities *PromptCacheCapabilities
}

type PromptCacheCapabilities struct {
	Key       bool
	Retention bool
	Options   bool
}

func WithProvider(provider map[string]any) Option {
	return func(c *RequestConfig) {
		c.Provider = provider
	}
}

func (r *RequestConfig) SetText2Image(text2Image bool) {
	r.text2Image = text2Image
}

func (r *RequestConfig) IsText2Image() bool {
	return r.text2Image
}

func (r *RequestConfig) SetImageEdit(imageEdit bool) {
	r.imageEdit = imageEdit
}

func (r *RequestConfig) IsImageEdit() bool {
	return r.imageEdit
}

// NewRequestConfig 创建一个带有默认值的请求配置。
func NewRequestConfig() *RequestConfig {
	return &RequestConfig{
		Parameters: make(map[string]any),
		Streaming:  false,
		// Thinking 默认是 nil
	}
}

// WithThinking 是控制思考模式的通用选项。
// 用户只需要调用这个函数，库会自动适配不同的模型。
func WithThinking(enabled bool) Option {
	return func(r *RequestConfig) {
		r.Thinking = &enabled
	}
}

// WithReasoningEffort sets the reasoning level for supported models.
func WithReasoningEffort(effort ReasoningEffort) Option {
	return func(r *RequestConfig) {
		r.ReasoningEffort = effort
	}
}

// WithModel 在单次请求中设置模型名称。
// 允许临时使用不同于客户端默认模型的其他模型。
func WithModel(model string) Option {
	return func(r *RequestConfig) {
		r.Model = model
	}
}

// WithTemperature 设置生成文本的随机性（温度）。
// 值越高，结果越随机；值越低，结果越确定。
func WithTemperature(temp float32) Option {
	return func(r *RequestConfig) {
		r.Temperature = &temp
	}
}

// WithMaxTokens 设置本次请求生成的最大token数。
func WithMaxTokens(max int) Option {
	return func(r *RequestConfig) {
		r.MaxTokens = &max
	}
}

// WithTopP 设置核心采样的概率阈值。
func WithTopP(topP float32) Option {
	return func(r *RequestConfig) {
		r.TopP = &topP
	}
}

// WithStreaming 启用流式响应。
// (注意: Provider的具体实现需要支持流式解析才能使其生效)。
func WithStreaming() Option {
	return func(r *RequestConfig) {
		r.Streaming = true
	}
}

// WithReasoningCallback 启用流式响应并设置推理/思考回调函数。
func WithReasoningCallback(callback StreamCallback) Option {
	return func(r *RequestConfig) {
		r.Streaming = true
		r.ReasoningCallback = callback
	}
}

// WithStreamCallback 启用流式响应并设置回调函数。
// 推荐使用此方法开启流式模式。
func WithStreamCallback(callback StreamCallback) Option {
	return func(r *RequestConfig) {
		r.Streaming = true
		r.StreamCallback = callback
	}
}

// WithEventCallback enables streaming and exposes every raw protocol event.
func WithEventCallback(callback EventCallback) Option {
	return func(r *RequestConfig) {
		r.Streaming = true
		r.EventCallback = callback
	}
}

// WithResponseInput sets the Responses API input directly. It is useful for
// function_call_output and other non-message input items.
func WithResponseInput(input any) Option {
	return func(r *RequestConfig) {
		r.ResponseInput = input
	}
}

// WithInstructions sets the Responses API instructions field.
func WithInstructions(instructions any) Option {
	return func(r *RequestConfig) {
		r.Instructions = instructions
	}
}

// WithPreviousResponseID continues a stateful Responses API conversation.
func WithPreviousResponseID(id string) Option {
	return func(r *RequestConfig) {
		r.PreviousResponseID = id
	}
}

// WithPromptCache enables a stable prompt-cache identity for providers that
// support explicit cache keys, such as the OpenAI Responses API.
func WithPromptCache(config PromptCacheConfig) Option {
	return func(r *RequestConfig) {
		copy := config
		if config.Capabilities != nil {
			capabilities := *config.Capabilities
			copy.Capabilities = &capabilities
		}
		r.PromptCache = &copy
	}
}

// WithPromptCacheKey is the short form for the common stable-key case.
func WithPromptCacheKey(key string) Option {
	return WithPromptCache(PromptCacheConfig{Key: key})
}

// WithWebSearch enables provider-supported model-hosted search for Responses
// or Chat Completions. It can coexist with tools supplied through Parameters.
func WithWebSearch(config WebSearchConfig) Option {
	return func(r *RequestConfig) {
		copy := config
		r.WebSearch = &copy
	}
}

// WithParameters 附加一个map中所有的任意键值对参数。
// 如果key已存在，则会被覆盖。
func WithParameters(params map[string]any) Option {
	return func(r *RequestConfig) {
		for k, v := range params {
			r.Parameters[k] = v
		}
	}
}

// WithText2ImageParameters 附加一个map中所有的任意键值对参数。
// 如果key已存在，则会被覆盖。
func WithText2ImageParameters(params map[string]any) Option {
	return func(r *RequestConfig) {
		for k, v := range params {
			r.Parameters[k] = v
		}
		r.text2Image = true
	}
}

// WithText2Image 附加一个map中所有的任意键值对参数。
// 如果key已存在，则会被覆盖。
func WithText2Image() Option {
	return func(r *RequestConfig) {
		r.text2Image = true
	}
}

// WithParameter 附加单个任意键值对参数。
// 这是最灵活的选项，用于传递特定模型的专有参数。
func WithParameter(key string, value any) Option {
	return func(r *RequestConfig) {
		r.Parameters[key] = value
	}
}

// [在 spec/options.go 中添加以下代码]

// TranslationOptions 定义了翻译模型的特定参数
type TranslationOptions struct {
	SourceLang string `json:"source_lang"` // 例如 "auto", "English", "Chinese"
	TargetLang string `json:"target_lang"` // 例如 "English", "Chinese"
}

// WithTranslation 是一个专用选项，用于设置翻译参数。
// 它会将结构化的参数注入到通用的 Parameters map 中，从而被 Provider 自动处理。
func WithTranslation(sourceLang, targetLang string) Option {
	return func(r *RequestConfig) {
		// 确保 Parameters 已初始化
		if r.Parameters == nil {
			r.Parameters = make(map[string]any)
		}
		r.Parameters["translation_options"] = TranslationOptions{
			SourceLang: sourceLang,
			TargetLang: targetLang,
		}
	}
}

// ============== 新增：文生图配置结构体和选项 ==============

// Text2ImageConfig 文生图专用配置
type Text2ImageConfig struct {
	Size           string // 图像尺寸，如 "1024*1024", "2048*2048"
	Watermark      *bool  // 是否添加水印，nil 表示使用默认值
	NegativePrompt string // 负面提示词
	PromptExtend   *bool  // 是否扩展提示词，nil 表示使用默认值
	ImageCount     int    // 生成图像数量，默认 1
}

// Text2ImageOption 文生图配置选项函数类型
type Text2ImageOption func(*Text2ImageConfig)

// WithText2ImageSize 设置图像尺寸
// 支持的尺寸：512*512, 720*720, 1024*1024, 1664*928, 2048*2048 等
func WithText2ImageSize(size string) Text2ImageOption {
	return func(cfg *Text2ImageConfig) {
		cfg.Size = size
	}
}

// WithText2ImageWatermark 设置是否添加水印
func WithText2ImageWatermark(enable bool) Text2ImageOption {
	return func(cfg *Text2ImageConfig) {
		cfg.Watermark = &enable
	}
}

// WithText2ImageNegativePrompt 设置负面提示词
func WithText2ImageNegativePrompt(negativePrompt string) Text2ImageOption {
	return func(cfg *Text2ImageConfig) {
		cfg.NegativePrompt = negativePrompt
	}
}

// WithText2ImagePromptExtend 设置是否扩展提示词
func WithText2ImagePromptExtend(enable bool) Text2ImageOption {
	return func(cfg *Text2ImageConfig) {
		cfg.PromptExtend = &enable
	}
}

// WithText2ImageCount 设置生成图像数量
func WithText2ImageCount(count int) Text2ImageOption {
	return func(cfg *Text2ImageConfig) {
		cfg.ImageCount = count
	}
}
