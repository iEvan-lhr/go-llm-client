package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/iEvan-lhr/go-llm-client/internal/requester"
	"github.com/iEvan-lhr/go-llm-client/internal/turn"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

// clientImpl implements spec.Client.
type clientImpl struct {
	requester *requester.Requester
	config    spec.ClientConfig
}

// modelImpl implements spec.Model.
type modelImpl struct {
	client *clientImpl
	name   string
}

// NewClient creates an OpenAI-compatible client.
func NewClient(opts ...spec.ClientOption) (spec.Client, error) {
	config := spec.NewClientConfig()
	config.APIURL = "https://api.openai.com/v1/chat/completions"

	for _, opt := range opts {
		opt(config)
	}

	if config.APIKey == "" {
		return nil, fmt.Errorf("openai provider: API key is required, use spec.WithAPIKey()")
	}
	if config.HTTPClient == nil {
		return nil, fmt.Errorf("openai provider: HTTP client must not be nil")
	}

	return &clientImpl{
		requester: &requester.Requester{
			HTTPClient: config.HTTPClient,
		},
		config: *config,
	}, nil
}

// NewAPIClient exposes Responses, Images, Embeddings, Models, Moderations,
// and Audio through one typed client.
func NewAPIClient(opts ...spec.ClientOption) (spec.OpenAIClient, error) {
	c, err := NewClient(opts...)
	if err != nil {
		return nil, err
	}
	return c.(*clientImpl), nil
}

// Model implements spec.Client.
func (c *clientImpl) Model(name string) spec.Model {
	return &modelImpl{client: c, name: name}
}

// Chat selects the wire protocol from the configured endpoint. A /responses
// endpoint uses the Responses API; all other endpoints retain Chat Completions
// compatibility.
func (m *modelImpl) Chat(ctx context.Context, messages []spec.Message, opts ...spec.Option) (*spec.Response, error) {
	config := spec.NewRequestConfig()
	for _, opt := range opts {
		opt(config)
	}

	responsesEndpoint := isResponsesURL(m.client.config.APIURL)
	if responsesEndpoint {
		return m.responses(ctx, messages, config)
	}
	return m.chatCompletions(ctx, messages, config)
}

func (m *modelImpl) chatCompletions(ctx context.Context, messages []spec.Message, config *spec.RequestConfig) (*spec.Response, error) {
	// Accept an API root as well as the historical full endpoint URL.
	parsedURL, err := url.Parse(m.client.config.APIURL)
	if err != nil {
		return nil, fmt.Errorf("openai: invalid API URL: %w", err)
	}
	path := strings.TrimRight(parsedURL.Path, "/")
	if path == "" || strings.HasSuffix(path, "/v1") {
		endpoint, err := apiEndpointURL(m.client.config.APIURL, "chat/completions")
		if err != nil {
			return nil, err
		}
		clientCopy := *m.client
		clientCopy.config.APIURL = endpoint
		modelCopy := *m
		modelCopy.client = &clientCopy
		m = &modelCopy
	}
	requestBody := cloneParameters(config.Parameters)
	requestBody["model"] = m.name
	requestBody["messages"] = chatMessages(messages)

	if config.Temperature != nil {
		requestBody["temperature"] = *config.Temperature
	}
	if config.MaxTokens != nil {
		requestBody["max_tokens"] = *config.MaxTokens
	}
	if config.TopP != nil {
		requestBody["top_p"] = *config.TopP
	}
	if effort := effectiveReasoningEffort(config); effort != "" {
		requestBody["reasoning_effort"] = effort
	}
	if config.WebSearch != nil {
		if err := applyChatWebSearch(requestBody, *config.WebSearch); err != nil {
			return nil, err
		}
	}
	applyPromptCache(requestBody, config.PromptCache)
	if stream, _ := requestBody["stream"].(bool); config.Streaming || stream {
		requestBody["stream"] = true
		if _, configured := requestBody["stream_options"]; !configured {
			requestBody["stream_options"] = map[string]bool{"include_usage": true}
		}
	}
	result, err := turn.Chat(ctx, config, m.client.requester, m.client.config.APIURL, m.headers(), requestBody, nil)
	if err == nil {
		result.Citations = chatCitations(result.Message.Annotations)
	}
	return result, err
}

func (m *modelImpl) responses(ctx context.Context, messages []spec.Message, config *spec.RequestConfig) (*spec.Response, error) {
	return turn.Run(ctx, config, spec.ProtocolResponses, func(stream *turn.Stream) (*spec.Response, error) {
		return m.requestResponses(ctx, messages, config, stream)
	})
}

func (m *modelImpl) requestResponses(ctx context.Context, messages []spec.Message, config *spec.RequestConfig, stream *turn.Stream) (*spec.Response, error) {
	requestBody := cloneParameters(config.Parameters)
	delete(requestBody, "messages")
	if err := turn.AdaptTools(requestBody, spec.ProtocolResponses); err != nil {
		return nil, err
	}
	if maxTokens, ok := requestBody["max_tokens"]; ok {
		if _, exists := requestBody["max_output_tokens"]; !exists {
			requestBody["max_output_tokens"] = maxTokens
		}
		delete(requestBody, "max_tokens")
	}

	if m.name != "" {
		requestBody["model"] = m.name
	}
	switch {
	case config.ResponseInput != nil:
		input, err := normalizeResponseInput(config.ResponseInput)
		if err != nil {
			return nil, err
		}
		requestBody["input"] = input
	case requestBody["input"] != nil:
		input, err := normalizeResponseInput(requestBody["input"])
		if err != nil {
			return nil, err
		}
		requestBody["input"] = input
	default:
		if len(messages) > 0 {
			input, err := responsesInput(messages)
			if err != nil {
				return nil, err
			}
			requestBody["input"] = input
		}
	}
	if config.Instructions != nil {
		requestBody["instructions"] = config.Instructions
	}
	if config.PreviousResponseID != "" {
		requestBody["previous_response_id"] = config.PreviousResponseID
	}
	if config.Temperature != nil {
		requestBody["temperature"] = *config.Temperature
	}
	if config.MaxTokens != nil {
		requestBody["max_output_tokens"] = *config.MaxTokens
	}
	if config.TopP != nil {
		requestBody["top_p"] = *config.TopP
	}
	if effort := effectiveReasoningEffort(config); effort != "" {
		requestBody["reasoning"] = mergeReasoningConfig(requestBody["reasoning"], effort)
	}
	if config.WebSearch != nil {
		if err := applyWebSearch(requestBody, *config.WebSearch); err != nil {
			return nil, err
		}
	}
	applyPromptCache(requestBody, config.PromptCache)

	if requested, _ := requestBody["stream"].(bool); config.Streaming || requested {
		requestBody["stream"] = true
		resp, err := m.client.requester.PostStream(ctx, m.client.config.APIURL, m.headers(), requestBody)
		if err != nil {
			return nil, err
		}
		return m.consumeResponsesStream(ctx, resp, config, stream)
	}

	rawBody, err := m.client.requester.Post(ctx, m.client.config.APIURL, m.headers(), requestBody)
	if err != nil {
		return nil, err
	}

	parsed, message, err := parseResponses(rawBody)
	if err != nil {
		return nil, err
	}
	return newResponsesResult(parsed, message, rawBody), nil
}

func (m *modelImpl) consumeResponsesStream(ctx context.Context, resp *http.Response, config *spec.RequestConfig, stream *turn.Stream) (*spec.Response, error) {
	defer resp.Body.Close()

	var fullContent strings.Builder
	var refusal strings.Builder
	var reasoning strings.Builder
	var finalResponse json.RawMessage
	items := newStreamItems(stream)
	var streamMetadata spec.ResponsesAPIResponse
	sawDone := false

	err := scanSSE(resp, func(data string) error {
		if strings.TrimSpace(data) == "[DONE]" {
			sawDone = true
			return errSSEDone
		}

		raw := json.RawMessage(append([]byte(nil), data...))
		var event spec.StreamEvent
		if err := json.Unmarshal(raw, &event); err != nil {
			return fmt.Errorf("openai responses: failed to decode stream event: %w", err)
		}
		event.Protocol = spec.ProtocolResponses
		event.Raw = raw
		if config.EventCallback != nil {
			// Keep observer-owned slices separate from the authoritative
			// response and tool items consumed below.
			observed := event
			observed.Item = bytes.Clone(event.Item)
			observed.Response = bytes.Clone(event.Response)
			if err := config.EventCallback(ctx, observed); err != nil {
				return err
			}
		}

		switch event.Type {
		case "response.created", "response.in_progress":
			if len(event.Response) > 0 {
				if err := json.Unmarshal(event.Response, &streamMetadata); err != nil {
					return fmt.Errorf("openai responses: decode response metadata: %w", err)
				}
			}
		case "response.output_text.delta":
			if event.Delta == "" {
				return nil
			}
			fullContent.WriteString(event.Delta)
			return stream.Text(event.Delta)
		case "response.refusal.delta":
			refusal.WriteString(event.Delta)
			if fullContent.Len() == 0 {
				return stream.Text(event.Delta)
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			reasoning.WriteString(event.Delta)
			if config.ReasoningCallback != nil {
				return config.ReasoningCallback(ctx, event.Delta)
			}
		case "response.output_audio_transcript.delta":
			fullContent.WriteString(event.Delta)
			return stream.Text(event.Delta)
		case "response.output_item.added", "response.output_item.done", "response.function_call_arguments.delta", "response.function_call_arguments.done":
			return items.consume(event)
		case "response.completed", "response.incomplete":
			if len(event.Response) == 0 || string(event.Response) == "null" {
				return fmt.Errorf("openai responses: terminal event has no response")
			}
			terminalResponse, err := items.terminal(event)
			if err != nil {
				return err
			}
			finalResponse = terminalResponse
			return errSSEDone
		case "response.failed":
			return responsesStreamFailure(event.Type, event.Response)
		case "error":
			if event.Error != nil && event.Message == "" {
				event.Code = event.Error.Code
				event.Message = event.Error.Message
			}
			if event.Message == "" {
				event.Message = data
			}
			if event.Code != "" {
				return fmt.Errorf("openai responses: stream error %s: %s", event.Code, event.Message)
			}
			return fmt.Errorf("openai responses: stream error: %s", event.Message)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	if len(finalResponse) > 0 {
		parsed, message, parseErr := parseResponses(finalResponse)
		if parseErr != nil {
			return nil, parseErr
		}
		if message.Content == "" && fullContent.Len() > 0 {
			message.Content = fullContent.String()
		}
		if message.Refusal == "" && refusal.Len() > 0 {
			message.Refusal = refusal.String()
			if message.Content == "" {
				message.Content = refusal.String()
			}
		}
		if message.ReasoningContent == "" && reasoning.Len() > 0 {
			message.ReasoningContent = reasoning.String()
		}
		return newResponsesResult(parsed, message, finalResponse), nil
	}
	if !sawDone {
		return nil, fmt.Errorf("openai responses: stream ended before a terminal event: %w", io.ErrUnexpectedEOF)
	}

	parsed := &streamMetadata
	if parsed.Model == "" {
		parsed.Model = m.name
	}
	parsed.Status, parsed.Output, parsed.OutputText = "completed", items.ordered(), fullContent.String()
	rawBody, err := json.Marshal(parsed)
	if err != nil {
		return nil, err
	}
	_, message, err := parseResponses(rawBody)
	if err != nil {
		return nil, err
	}
	if message.Refusal == "" {
		message.Refusal = refusal.String()
	}
	if message.ReasoningContent == "" {
		message.ReasoningContent = reasoning.String()
	}
	if message.Content == "" {
		message.Content = message.Refusal
	}
	return newResponsesResult(parsed, message, rawBody), nil
}

func (m *modelImpl) headers() http.Header {
	headers := http.Header{}
	headers.Set("Content-Type", "application/json")
	headers.Set("Authorization", "Bearer "+m.client.config.APIKey)
	if m.client.config.Organization != "" {
		headers.Set("OpenAI-Organization", m.client.config.Organization)
	}
	if m.client.config.Project != "" {
		headers.Set("OpenAI-Project", m.client.config.Project)
	}
	if m.client.config.UserAgent != "" {
		headers.Set("User-Agent", m.client.config.UserAgent)
	}
	return headers
}

func cloneParameters(parameters map[string]any) map[string]any {
	cloned := make(map[string]any, len(parameters)+3)
	for key, value := range parameters {
		cloned[key] = value
	}
	return cloned
}

func applyPromptCache(requestBody map[string]any, config *spec.PromptCacheConfig) {
	if config == nil {
		return
	}
	if config.Capabilities != nil && !config.Capabilities.Key {
		delete(requestBody, "prompt_cache_key")
	} else if config.Key != "" {
		requestBody["prompt_cache_key"] = config.Key
	}
	if config.Retention != "" && (config.Capabilities == nil || config.Capabilities.Retention) {
		requestBody["prompt_cache_retention"] = config.Retention
	} else {
		delete(requestBody, "prompt_cache_retention")
	}
	if config.Options != nil && (config.Capabilities == nil || config.Capabilities.Options) {
		requestBody["prompt_cache_options"] = config.Options
	} else {
		delete(requestBody, "prompt_cache_options")
	}
}

func applyWebSearch(requestBody map[string]any, config spec.WebSearchConfig) error {
	tool := map[string]any{"type": "web_search"}
	if config.SearchContextSize != "" {
		tool["search_context_size"] = config.SearchContextSize
	}
	if config.ReturnTokenBudget != "" {
		tool["return_token_budget"] = config.ReturnTokenBudget
	}
	if config.ExternalWebAccess != nil {
		tool["external_web_access"] = *config.ExternalWebAccess
	}
	if config.Filters != nil {
		tool["filters"] = config.Filters
	}
	if config.UserLocation != nil {
		location := *config.UserLocation
		if location.Type == "" {
			location.Type = "approximate"
		}
		tool["user_location"] = location
	}
	if len(config.SearchContentTypes) > 0 {
		tool["search_content_types"] = config.SearchContentTypes
	}
	if config.ImageSettings != nil {
		tool["image_settings"] = config.ImageSettings
	}

	tools, err := normalizeJSONArray(requestBody["tools"], "tools")
	if err != nil {
		return err
	}
	replaced := false
	for index, existing := range tools {
		object, ok := existing.(map[string]any)
		if ok && object["type"] == "web_search" {
			tools[index] = tool
			replaced = true
			break
		}
	}
	if !replaced {
		tools = append(tools, tool)
	}
	requestBody["tools"] = tools

	if config.ToolChoice != nil {
		requestBody["tool_choice"] = config.ToolChoice
	}
	if config.IncludeSources || config.IncludeResults {
		include, err := normalizeStringArray(requestBody["include"], "include")
		if err != nil {
			return err
		}
		if config.IncludeSources {
			include = appendUnique(include, "web_search_call.action.sources")
		}
		if config.IncludeResults {
			include = appendUnique(include, "web_search_call.results")
		}
		requestBody["include"] = include
	}
	return nil
}

func applyChatWebSearch(requestBody map[string]any, config spec.WebSearchConfig) error {
	options := make(map[string]any)
	if existing := requestBody["web_search_options"]; existing != nil {
		encoded, err := json.Marshal(existing)
		if err != nil {
			return fmt.Errorf("openai provider: encode web_search_options: %w", err)
		}
		if err := json.Unmarshal(encoded, &options); err != nil {
			return fmt.Errorf("openai provider: web_search_options must be an object: %w", err)
		}
	}
	if config.SearchContextSize != "" {
		options["search_context_size"] = config.SearchContextSize
	}
	if config.UserLocation != nil {
		location := *config.UserLocation
		locationType := location.Type
		if locationType == "" {
			locationType = "approximate"
		}
		approximate := map[string]any{}
		if location.Country != "" {
			approximate["country"] = location.Country
		}
		if location.City != "" {
			approximate["city"] = location.City
		}
		if location.Region != "" {
			approximate["region"] = location.Region
		}
		if location.Timezone != "" {
			approximate["timezone"] = location.Timezone
		}
		options["user_location"] = map[string]any{
			"type":        locationType,
			"approximate": approximate,
		}
	}
	requestBody["web_search_options"] = options
	return nil
}

func chatCitations(annotations []json.RawMessage) []spec.URLCitation {
	citations := make([]spec.URLCitation, 0, len(annotations))
	for _, annotation := range annotations {
		if citation, ok := parseURLCitation(annotation); ok {
			citations = append(citations, citation)
		}
	}
	return citations
}

func normalizeJSONArray(value any, field string) ([]any, error) {
	if value == nil {
		return nil, nil
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("openai provider: encode %s: %w", field, err)
	}
	var result []any
	decoder := json.NewDecoder(bytes.NewReader(encoded))
	decoder.UseNumber()
	if err := decoder.Decode(&result); err != nil {
		return nil, fmt.Errorf("openai provider: %s must be an array: %w", field, err)
	}
	return result, nil
}

func normalizeStringArray(value any, field string) ([]string, error) {
	if value == nil {
		return nil, nil
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("openai provider: encode %s: %w", field, err)
	}
	var result []string
	if err := json.Unmarshal(encoded, &result); err != nil {
		return nil, fmt.Errorf("openai provider: %s must be a string array: %w", field, err)
	}
	return result, nil
}

func appendUnique(values []string, value string) []string {
	for _, existing := range values {
		if existing == value {
			return values
		}
	}
	return append(values, value)
}

func effectiveReasoningEffort(config *spec.RequestConfig) spec.ReasoningEffort {
	if config.ReasoningEffort != "" {
		return config.ReasoningEffort
	}
	if config.Thinking == nil {
		return ""
	}
	if *config.Thinking {
		return spec.ReasoningEffortMedium
	}
	return spec.ReasoningEffortNone
}

func mergeReasoningConfig(value any, effort spec.ReasoningEffort) map[string]any {
	merged := make(map[string]any)
	switch reasoning := value.(type) {
	case map[string]any:
		for key, item := range reasoning {
			merged[key] = item
		}
	case map[string]string:
		for key, item := range reasoning {
			merged[key] = item
		}
	}
	merged["effort"] = string(effort)
	return merged
}

func isResponsesURL(apiURL string) bool {
	parsed, err := url.Parse(apiURL)
	if err != nil {
		return false
	}
	return strings.HasSuffix(strings.TrimRight(parsed.Path, "/"), "/responses")
}

func chatMessages(messages []spec.Message) []any {
	result := make([]any, 0, len(messages))
	for _, message := range messages {
		if len(message.Parts) == 0 {
			clone := message
			result = append(result, &clone)
			continue
		}

		parts := make([]any, 0, len(message.Parts))
		for _, part := range message.Parts {
			switch part.Type {
			case "text", "input_text":
				parts = append(parts, map[string]any{"type": "text", "text": part.Text})
			case "image_url", "input_image":
				parts = append(parts, map[string]any{"type": "image_url", "image_url": part.ImageURL})
			case "file", "input_file":
				file := make(map[string]any)
				if part.FileID != "" {
					file["file_id"] = part.FileID
				}
				if part.FileData != "" {
					file["file_data"] = part.FileData
				}
				if part.FileURL != "" {
					file["file_url"] = part.FileURL
				}
				if part.Filename != "" {
					file["filename"] = part.Filename
				}
				parts = append(parts, map[string]any{"type": "file", "file": file})
			case "input_audio":
				if part.InputAudio == nil {
					parts = append(parts, part)
					continue
				}
				parts = append(parts, map[string]any{"type": "input_audio", "input_audio": part.InputAudio})
			default:
				parts = append(parts, part)
			}
		}
		wire := map[string]any{
			"role":    message.Role,
			"content": parts,
		}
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
	return result
}

type responsesInputMessage struct {
	Role    spec.Role `json:"role"`
	Content any       `json:"content"`
}

type responsesInputPart struct {
	Type       string                   `json:"type"`
	Text       string                   `json:"text,omitempty"`
	ImageURL   string                   `json:"image_url,omitempty"`
	Detail     string                   `json:"detail,omitempty"`
	FileURL    string                   `json:"file_url,omitempty"`
	FileID     string                   `json:"file_id,omitempty"`
	FileData   string                   `json:"file_data,omitempty"`
	Filename   string                   `json:"filename,omitempty"`
	InputAudio *spec.ResponseInputAudio `json:"input_audio,omitempty"`
}

func normalizeResponseInput(input any) (any, error) {
	switch value := input.(type) {
	case spec.Message:
		return responsesInput([]spec.Message{value})
	case *spec.Message:
		if value == nil {
			return nil, nil
		}
		return responsesInput([]spec.Message{*value})
	case []spec.Message:
		return responsesInput(value)
	case []spec.ContentPart:
		return responsesInput([]spec.Message{spec.NewUserPartsMessage(value...)})
	case spec.ContentPart:
		return responsesInput([]spec.Message{spec.NewUserPartsMessage(value)})
	default:
		return input, nil
	}
}

func responsesInput(messages []spec.Message) ([]any, error) {
	input := make([]any, 0, len(messages))
	for _, message := range messages {
		if message.Role == spec.RoleAssistant && len(message.ResponsesOutput) > 0 {
			var output []json.RawMessage
			if err := json.Unmarshal(message.ResponsesOutput, &output); err != nil {
				return nil, fmt.Errorf("openai responses: decode replay output: %w", err)
			}
			for _, item := range output {
				input = append(input, item)
			}
			continue
		}
		if message.Role == spec.RoleTool && message.ToolCallID == "" {
			return nil, fmt.Errorf("openai responses: tool message requires tool_call_id")
		}
		if len(message.Parts) == 0 {
			if message.Role == spec.RoleTool {
				input = append(input, spec.NewFunctionCallOutput(message.ToolCallID, message.Content))
			} else if message.Content != "" || len(message.ToolCalls) == 0 {
				input = append(input, responsesInputMessage{Role: message.Role, Content: message.Content})
			}
		} else {
			parts := make([]responsesInputPart, 0, len(message.Parts))
			for _, part := range message.Parts {
				switch part.Type {
				case "text", "input_text":
					parts = append(parts, responsesInputPart{Type: "input_text", Text: part.Text})
				case "image_url", "input_image":
					if (part.ImageURL == nil || part.ImageURL.URL == "") && part.FileID == "" {
						return nil, fmt.Errorf("openai responses: image content part requires image_url or file_id")
					}
					var imageURL, detail string
					if part.ImageURL != nil {
						imageURL = part.ImageURL.URL
						detail = part.ImageURL.Detail
					}
					parts = append(parts, responsesInputPart{
						Type:     "input_image",
						ImageURL: imageURL,
						FileID:   part.FileID,
						Detail:   detail,
					})
				case "file", "input_file":
					if part.FileURL == "" && part.FileID == "" && part.FileData == "" {
						return nil, fmt.Errorf("openai responses: file content part requires file_url, file_id, or file_data")
					}
					parts = append(parts, responsesInputPart{
						Type:     "input_file",
						FileURL:  part.FileURL,
						FileID:   part.FileID,
						FileData: part.FileData,
						Filename: part.Filename,
					})
				case "input_audio", "audio":
					if part.InputAudio == nil || part.InputAudio.Data == "" || part.InputAudio.Format == "" {
						return nil, fmt.Errorf("openai responses: audio content part requires base64 data and format")
					}
					parts = append(parts, responsesInputPart{
						Type:       "input_audio",
						InputAudio: part.InputAudio,
					})
				default:
					return nil, fmt.Errorf("openai responses: unsupported content part type %q", part.Type)
				}
			}
			if message.Role == spec.RoleTool {
				input = append(input, spec.NewFunctionCallOutput(message.ToolCallID, parts))
			} else {
				input = append(input, responsesInputMessage{Role: message.Role, Content: parts})
			}
		}
		for _, call := range message.ToolCalls {
			if call.Type != "" && call.Type != "function" {
				return nil, fmt.Errorf("openai responses: unsupported chat tool call type %q; use ResponseInputItem for custom tools", call.Type)
			}
			if call.ID == "" || call.Function.Name == "" {
				return nil, fmt.Errorf("openai responses: function call requires ID and name")
			}
			input = append(input, spec.ResponseInputItem{Type: "function_call", CallID: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments})
		}
	}
	return input, nil
}

func parseResponses(rawBody []byte) (*spec.ResponsesAPIResponse, spec.Message, error) {
	var response spec.ResponsesAPIResponse
	if err := json.Unmarshal(rawBody, &response); err != nil {
		return nil, spec.Message{}, fmt.Errorf("openai responses: failed to unmarshal response: %w", err)
	}
	if response.Error != nil {
		return nil, spec.Message{}, response.Error
	}
	if response.Status == "failed" {
		return nil, spec.Message{}, fmt.Errorf("openai responses: response failed")
	}

	role := spec.RoleAssistant
	var content strings.Builder
	var refusal strings.Builder
	var reasoning strings.Builder
	var toolCalls []spec.ToolCall
	if response.OutputText != "" {
		content.WriteString(response.OutputText)
	}
	for _, output := range response.Output {
		if output.Role != "" {
			role = output.Role
		}
		switch output.Type {
		case "function_call":
			toolCalls = append(toolCalls, spec.ToolCall{
				ID:   output.CallID,
				Type: "function",
				Function: spec.FunctionCall{
					Name:      output.Name,
					Arguments: output.Arguments,
				},
			})
		case "reasoning":
			for _, part := range output.Summary {
				reasoning.WriteString(part.Text)
			}
		}
		for _, part := range output.Content {
			switch part.Type {
			case "output_text":
				if response.OutputText == "" {
					content.WriteString(part.Text)
				}
			case "refusal":
				refusal.WriteString(part.Refusal)
			}
		}
	}

	message := spec.Message{
		Role:             role,
		Content:          content.String(),
		Refusal:          refusal.String(),
		ReasoningContent: reasoning.String(),
		ToolCalls:        toolCalls,
	}
	if message.Content == "" {
		message.Content = message.Refusal
	}
	if len(response.Output) > 0 {
		var native struct {
			Output json.RawMessage `json:"output"`
		}
		if err := json.Unmarshal(rawBody, &native); err != nil {
			return nil, spec.Message{}, err
		}
		message.ResponsesOutput = native.Output
	}
	return &response, message, nil
}

func newResponsesResult(response *spec.ResponsesAPIResponse, message spec.Message, rawBody []byte) *spec.Response {
	webSearchCalls, citations := responsesWebSearchMetadata(response)
	return &spec.Response{
		Protocol:       spec.ProtocolResponses,
		ID:             response.ID,
		Model:          response.Model,
		Status:         response.Status,
		Message:        message,
		Usage:          response.Usage,
		Responses:      response,
		WebSearchCalls: webSearchCalls,
		Citations:      citations,
		RawResponse: append(
			[]byte(nil),
			rawBody...,
		),
	}
}

func responsesWebSearchMetadata(response *spec.ResponsesAPIResponse) ([]spec.WebSearchCall, []spec.URLCitation) {
	var calls []spec.WebSearchCall
	var citations []spec.URLCitation
	for _, output := range response.Output {
		if output.Type == "web_search_call" {
			call := spec.WebSearchCall{ID: output.ID, Status: output.Status}
			if len(output.Action) > 0 {
				_ = json.Unmarshal(output.Action, &call.Action)
			}
			if len(output.Results) > 0 {
				_ = json.Unmarshal(output.Results, &call.Results)
			}
			calls = append(calls, call)
		}
		for _, part := range output.Content {
			for _, raw := range part.Annotations {
				if citation, ok := parseURLCitation(raw); ok {
					citations = append(citations, citation)
				}
			}
		}
	}
	return calls, citations
}

func parseURLCitation(raw json.RawMessage) (spec.URLCitation, bool) {
	var annotation struct {
		Type        string            `json:"type"`
		StartIndex  int               `json:"start_index"`
		EndIndex    int               `json:"end_index"`
		URL         string            `json:"url"`
		Title       string            `json:"title"`
		URLCitation *spec.URLCitation `json:"url_citation"`
	}
	if err := json.Unmarshal(raw, &annotation); err != nil || annotation.Type != "url_citation" {
		return spec.URLCitation{}, false
	}
	if annotation.URLCitation != nil {
		citation := *annotation.URLCitation
		if citation.Type == "" {
			citation.Type = annotation.Type
		}
		return citation, true
	}
	return spec.URLCitation{
		Type:       annotation.Type,
		StartIndex: annotation.StartIndex,
		EndIndex:   annotation.EndIndex,
		URL:        annotation.URL,
		Title:      annotation.Title,
	}, true
}

var errSSEDone = turn.ErrDone

func scanSSE(resp *http.Response, handleData func(string) error) error {
	return turn.ScanSSE(resp, handleData)
}

func responsesStreamFailure(eventType string, rawResponse json.RawMessage) error {
	var response struct {
		Error *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(rawResponse, &response)

	if response.Error != nil && response.Error.Message != "" {
		return fmt.Errorf("openai responses: %s (%s): %s", eventType, response.Error.Code, response.Error.Message)
	}
	return fmt.Errorf("openai responses: %s", eventType)
}
