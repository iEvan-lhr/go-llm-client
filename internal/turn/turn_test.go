package turn_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/iEvan-lhr/go-llm-client/providers/dashscope"
	"github.com/iEvan-lhr/go-llm-client/providers/opencodego"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

// All fixtures are in memory. Never call a provider in these protocol checks.
type fixture func(*http.Request) (*http.Response, error)

func (f fixture) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func streamFixture(events ...string) *http.Client {
	data := "data: " + strings.Join(events, "\n\ndata: ") + "\n\n"
	return &http.Client{Transport: fixture(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(data))}, nil
	})}
}

func TestInterleavedCallsAndReplay(t *testing.T) {
	httpClient := streamFixture(
		`{"choices":[{"delta":{"content":"Checking","reasoning_content":"private","tool_calls":[{"index":1,"id":"b","function":{"name":"read","arguments":"{\"n\":"}}]}}]}`,
		`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"read","arguments":"{}"}}]}}]}`,
		`{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}`,
		`{"choices":[],"usage":{"total_tokens":9}}`, `[DONE]`)
	provider, err := dashscope.NewClient(spec.WithAPIKey("fixture"), spec.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatal(err)
	}
	history := []spec.Message{spec.NewUserMessage("read both")}
	var text string
	var completed []string
	var last spec.TurnEvent
	reply, err := provider.Model("test").Chat(context.Background(), history, spec.WithTurnCallback(func(_ context.Context, e spec.TurnEvent) error {
		last = e
		switch e.Type {
		case spec.TurnTextDelta:
			text += e.Delta
		case spec.TurnToolCallCompleted:
			completed = append(completed, e.Call.ID)
		}
		return nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	if text != "Checking" || !slices.Equal(completed, []string{"a", "b"}) || last.Type != spec.TurnCompleted || last.FinishReason != spec.FinishToolCalls || last.Usage == nil || last.Usage.TotalTokens != 9 {
		t.Fatalf("text=%q calls=%v terminal=%+v", text, completed, last)
	}
	if got := reply.Message.ToolCalls[1].Function.Arguments; got != `{"n":2}` {
		t.Fatalf("arguments=%s", got)
	}
	a, b := spec.NewToolMessage("a", "done"), spec.NewToolMessage("b", "accepted")
	if _, err = reply.AppendToolResults(history, a, a); err == nil {
		t.Fatal("accepted duplicate result")
	}
	next, err := reply.AppendToolResults(history, b, a)
	if err != nil {
		t.Fatal(err)
	}
	if len(next) != 4 || next[2].ToolCallID != "a" || next[3].ToolCallID != "b" {
		t.Fatalf("wrong result order: %+v", next)
	}
	wire, err := json.Marshal(next)
	if err != nil || strings.Contains(string(wire), `"index"`) {
		t.Fatalf("replay: %s, %v", wire, err)
	}
}

func TestUnfinishedCallsNeverComplete(t *testing.T) {
	const calls = `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"read","arguments":"{}"}},{"index":1,"id":"b","function":{"name":"read","arguments":"{"}}]}}]}`
	for _, events := range [][]string{{calls}, {calls, `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, "[DONE]"}} {
		provider, err := dashscope.NewClient(spec.WithAPIKey("fixture"), spec.WithHTTPClient(streamFixture(events...)))
		if err != nil {
			t.Fatal(err)
		}
		var failed bool
		_, err = provider.Model("test").Chat(context.Background(), nil, spec.WithTurnCallback(func(_ context.Context, e spec.TurnEvent) error {
			if e.Type == spec.TurnToolCallCompleted || e.Type == spec.TurnCompleted {
				t.Fatalf("early completion: %+v", e)
			}
			failed = e.Type == spec.TurnFailed
			return nil
		}))
		if !failed || (!errors.Is(err, io.ErrUnexpectedEOF) && !errors.Is(err, spec.ErrInvalidToolCall)) {
			t.Fatalf("failed=%t err=%v", failed, err)
		}
	}
}

func TestNativeTurnHistory(t *testing.T) {
	cases := map[string][]string{
		"responses": {
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","encrypted_content":"opaque"}}`,
			`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"item1","call_id":"call1","name":"read"}}`,
			`{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"item1","delta":"{}"}`,
			`{"type":"response.function_call_arguments.done","output_index":1,"item_id":"item1","arguments":"{}"}`,
			`{"type":"response.completed","response":{"id":"r","status":"completed"}}`,
		},
		"messages": {
			`{"type":"message_start","message":{"type":"message","id":"m","role":"assistant"}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"private","signature":"opaque"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call1","name":"read","input":{}}}`,
			`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}`,
			`{"type":"content_block_stop","index":1}`, `{"type":"message_delta","delta":{"stop_reason":"tool_use"}}`, `{"type":"message_stop"}`,
		},
	}
	for endpoint, events := range cases {
		t.Run(endpoint, func(t *testing.T) {
			provider, err := opencodego.NewClient(spec.WithAPIURL("https://fixture.invalid/"+endpoint), spec.WithAPIKey("fixture"), spec.WithHTTPClient(streamFixture(events...)))
			if err != nil {
				t.Fatal(err)
			}
			var done spec.TurnEvent
			reply, err := provider.Model("test").Chat(context.Background(), nil, spec.WithTurnCallback(func(_ context.Context, e spec.TurnEvent) error {
				if e.Type == spec.TurnToolCallCompleted {
					done = e
				}
				return nil
			}))
			if err != nil {
				t.Fatal(err)
			}
			if done.Index != 1 || done.CallID != "call1" || done.Call == nil || done.Call.Function.Arguments != "{}" {
				t.Fatalf("call=%+v", done)
			}
			data, err := spec.MarshalHistory([]spec.Message{reply.Message})
			if err != nil {
				t.Fatal(err)
			}
			restored, err := spec.UnmarshalHistory(data)
			if err != nil {
				t.Fatal(err)
			}
			native := string(restored[0].AnthropicContent) + string(restored[0].ResponsesOutput)
			if !strings.Contains(native, "opaque") {
				t.Fatalf("lost native state: %s", native)
			}
		})
	}
}
