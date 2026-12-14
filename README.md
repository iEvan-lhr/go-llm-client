# Go LLM Client

一个轻量、统一且易于扩展的 Go 语言大模型客户端库。旨在屏蔽不同大模型供应商（Dashscope/Qwen、OpenAI、DeepSeek、ZHIPU AI 等）的接口差异，提供统一的**有状态（Stateful）**和**无状态（Stateless）**调用体验。

## ✨ 核心特性

* **统一接口**：一套代码适配 Dashscope (阿里云百炼)、OpenAI、OpenCode Go、OpenCode System One、ZHIPU AI（智谱）及各类私有化部署模型（Generic）。
* **客户端模式 (Client)**：内置上下文记忆管理，像聊天一样简单地调用。
* **多模态输入与图像生成 (New 🚀)**：支持图片 URL/Base64/本地文件、音频、文档和文件 ID 输入，并支持 DashScope 异步文生图、OpenAI Responses `image_generation` 以及独立 Images 生成、多图编辑、变体和图片流式回调。
* **DashScope 实时语音识别**：统一支持 Qwen-Audio 3.0、Fun-ASR、Qwen3-ASR-Realtime 与 Paraformer 的双向 WebSocket 音频流和实时转写事件。
* **流式响应 (Streaming)**：支持打字机效果，提供便捷的回调函数 (`StreamCallback`)。
* **灵活的对话控制**：支持带历史对话、不带历史对话 (`SendNoHistory`) 以及流式不记录 (`SendStreamNoHistory`) 等多种模式。
* **思考模式支持**：针对 DeepSeek R1 / Qwen 等推理模型，自动处理 `<think>` 标签或特定参数。
* **完整 OpenAI Responses 支持**：覆盖 SSE、WebSocket、Function Calling、Hosted Tools、结构化输出、后台任务、续流、Compaction、Conversations、输入 token 计数和原始字段保留。
* **OpenAI 常用模型接口**：支持 Embeddings（float/base64）、Models、Moderations、语音合成、音频转写（含 SSE）和翻译；可通过 `openai.NewAPIClient` 使用统一的强类型入口。

## 📦 安装

```bash
go get github.com/iEvan-lhr/go-llm-client

```

## 🚀 快速开始 (Recommended)

### 原生工具调用与多轮消息

使用 `SendIndependentMessages` 显式传入历史消息。每次调用只请求一轮模型。应用负责按权限提供工具、确认写操作、调度异步任务和决定何时继续对话。SDK 不注入路由提示词，也不执行模型请求的函数。

```go
// c 是已创建的 *client.Client。调用方提供获准执行的 execute 函数。
func nextTurn(ctx context.Context, c *client.Client, history []spec.Message,
    execute func(context.Context, spec.ToolCall) (string, error),
) ([]spec.Message, error) {
    schema := map[string]any{
        "type": "object", "additionalProperties": false,
        "properties": map[string]any{"file_id": map[string]any{"type": "string"}},
        "required": []string{"file_id"},
    }
    reply, err := c.SendIndependentMessages(ctx, history,
        spec.WithTools(spec.NewFunctionTool("read_table", "读取有权访问的表格", schema, true)),
        spec.WithToolChoice(spec.AutoToolChoice()),
        spec.WithParallelToolCalls(true),
        spec.WithTurnCallback(func(ctx context.Context, e spec.TurnEvent) error {
            if e.Type == spec.TurnTextDelta { fmt.Print(e.Delta) }
            return ctx.Err()
        }),
    )
    if err != nil { return nil, err }
    if reply.FinishReason() == spec.FinishStop {
        return append(history, reply.Message.Clone()), nil
    }
    if reply.FinishReason() != spec.FinishToolCalls {
        return nil, fmt.Errorf("model turn ended with %q", reply.Status)
    }
    var results []spec.Message
    for _, call := range reply.Message.ToolCalls {
        // 在 execute 内校验函数名、参数、权限和幂等键。
        output, err := execute(ctx, call)
        if err != nil { return nil, err }
        results = append(results, spec.NewToolMessage(call.ID, output))
    }
    return reply.AppendToolResults(history, results...)
}
```

`WithTools` 复用 `NewFunctionTool`，按端点转换为 Chat Completions、Responses 或 Anthropic Messages 的函数定义。`WithToolChoice` 也可使用 `NamedFunctionToolChoice`、`RequiredToolChoice` 和 `NoneToolChoice`。`WithParallelToolCalls` 控制支持该选项的模型能否在一轮中给出多个调用，具体执行顺序由应用决定。兼容接口和模型可能只支持部分选项。

| 事件 | 使用方式 |
| --- | --- |
| `TurnTextDelta` | 展示公开正文。原始事件与推理内容继续使用各自的回调。 |
| `TurnToolCallStarted`、`TurnToolArgumentsDelta` | 用 `Index` 区分交错分片。`CallID` 和 `Name` 可能稍后才完整。 |
| `TurnToolCallCompleted` | `Call` 为完整调用。整个请求成功返回后，再按 `reply.Message.ToolCalls` 执行。 |
| `TurnUsage` | 本轮用量快照。`TurnCompleted` 和返回对象中的同一份用量仅结算一次。 |
| `TurnCompleted`、`TurnFailed` | 结束这一轮。`FinishReason` 提供统一原因，`Status` 保留厂商原值。回调返回错误会立即中止请求。 |

`AppendToolResults` 接受任意顺序的结果，按调用 ID 配对并复制历史和原始助手消息。每个调用对应一条结果，异步任务可先返回已持久化的受理回执。后续状态作为新事件处理，避免重复回复旧调用。完整历史回放和 Responses 的 `previous_response_id` 续接应选用其中一种。

跨进程保存历史时，使用 `spec.MarshalHistory` 和 `spec.UnmarshalHistory` 保留 Responses 原生输出和 Messages 签名内容。快照包含私有上下文，应仅存于有访问控制的服务端。普通消息 JSON 仍用于模型请求。`errors.Is(err, spec.ErrInvalidToolCall)` 可识别无效的调用或参数。工具执行前仍需由应用按具体 schema 和用户权限校验。

### 提示词缓存

需要稳定命中提示词缓存时，在客户端配置中设置固定的缓存键。缓存键应对应同一套模型、系统提示词和工具定义；每次变化的用户问题继续作为最后一条 user 消息传入。

```go
c, err := client.New(llm.Config{
    Provider: "openai",
    Model: "gpt-4.1-mini",
    APIKey: os.Getenv("OPENAI_API_KEY"),
    PromptCache: &spec.PromptCacheConfig{
        Key: "support-bot-v3",
        Retention: "24h", // 仅发送给支持该字段的 provider
    },
    SystemPrompt: stableSystemPrompt,
})

resp, err := c.Send(ctx, userQuestion)
fmt.Printf("cached=%d input=%d hit-rate=%.1f%%\n",
    resp.CachedTokens(), resp.InputTokens(), resp.CacheHitRate()*100)
```

`PromptCache` 会自动应用于客户端的普通、流式和 Responses 调用。OpenAI Responses 会发送 `prompt_cache_key`；不支持显式 key 的 provider 会继续使用其自动前缀缓存策略。为了保持前缀稳定，不要把时间戳、随机 ID、用户数据或动态检索结果拼进 `SystemPrompt`。

推荐使用 `client` 包创建一个有状态的客户端。它会自动为您维护对话历史，同时也支持单次临时问答。

### 公共层：固定前缀与配置快照

`spec.NewPromptPrefix` 将固定规则、示例、公共资料和工具定义保存为不可变快照。构造顺序为：系统提示词 → 示例 → 公共资料 → 历史 → 本轮输入。消息角色、文本和数组顺序均原样保留；前缀快照保留工具顺序和定义，发送时由协议适配层转换函数工具。

```go
prefix, err := spec.NewPromptPrefix(spec.PromptPrefixConfig{
    Version:      "support-v1",
    SystemPrompt: "根据提供的资料回答问题；资料不足时说明无法确定。",
    Examples: []spec.Message{
        spec.NewUserMessage("如何申请退款？"),
        spec.NewAssistantMessage("请提供订单号，我会根据退款规则协助处理。"),
    },
    Context: []spec.Message{
        spec.NewUserMessage("公共资料：退款申请需提供订单号和购买日期。"),
    },
    // Tools: 固定工具列表，使用所选 provider / endpoint 的格式。
})
if err != nil {
    return err
}
parameters, err := prefix.Parameters(nil)
if err != nil {
    return err
}
cfg := llm.Config{
    Provider:   "openai",
    Model:      "your-model",
    APIKey:     os.Getenv("OPENAI_API_KEY"),
    Parameters: parameters,
}
var history []spec.Message // 只保存对话，不重复保存固定前缀。
question := spec.NewUserMessage("申请退款需要哪些信息？")
messages := prefix.BuildMessages(history, question)
resp, err := llm.ChatMessages(ctx, messages, cfg)
if err != nil {
    return err
}
history = append(history, question, resp.Message.Clone())
fmt.Printf("template=%s fingerprint=%s\n", prefix.Version(), prefix.Fingerprint())
```

`BuildMessages` 可用于 `llm.ChatMessages` 或底层 `Model.Chat`；普通与流式调用共用相同的消息构造方式。对 Responses 输入，可以显式将构造结果传入 `SendResponse`，并通过配置或请求传递 `prefix.Parameters` / `prefix.Tools`。使用服务端会话续接时，仅在初始输入添加前缀，后续发送增量输入，避免重复累加。

本轮检索结果、时间和用户问题作为 `BuildMessages` 的当前消息追加，不放进模板。`Parameters(base)` 返回独立副本：模板未指定 `Tools` 时保留 base 中的工具；指定工具时覆盖 base 的工具，非 nil 空列表表示显式空工具列表。

`Fingerprint()` 是包含模板版本、固定消息和工具的本地 SHA-256 指纹，不包含模型、端点、额外参数或本轮问题。它用于定位模板变化，不会自动发送为厂商缓存键，也不代表服务端 token 前缀一定相同或一定命中。改变工具顺序会改变指纹；JSON 对象键顺序不影响指纹。

`client.New` 会保存 `llm.Config` 的配置快照；后续修改原始工具 schema、参数 map 或指针不会改变该客户端。每次消息调用再创建独立请求副本。`llm.ChatMessages` 同样会复制本次配置和消息；如需多次调用共享冻结配置，可先调用 `cfg.Snapshot()`。参数中的 JSON 对象/数组规范化为 map/slice，数字使用 `json.Number` 保留精度，自定义 JSON marshal 方法在创建快照时执行，不可序列化的配置会提前报错。构造快照期间不要并发修改原始对象。

`GetHistory()` 返回深拷贝，模型响应和多模态输入在写入内部历史时也会复制。包含历史的 Client 调用仍需由调用方串行执行；回调函数中的共享状态由调用方同步。

独立请求使用 `SendIndependent` / `SendIndependentStream`：两者都只发送系统提示词与本轮问题，不读写历史。旧接口行为保留：`SendNoHistory` 携带已有历史但不保存本轮消息，`SendStreamNoHistory` 等同于 `SendIndependentStream`。

### 1. 基础流式对话 (无历史记录模式)

这是最常用的场景之一，适用于一次性的问答、翻译或摘要任务。

```go
package main

import (
    "context"
    "fmt"
    "os"

    // 引入两个核心包
    "github.com/iEvan-lhr/go-llm-client/client" // 核心客户端，管理会话
    "github.com/iEvan-lhr/go-llm-client/llm"    // 包含配置定义和通用类型
    "github.com/iEvan-lhr/go-llm-client/spec"   // 缓存配置和响应类型
)

func main() {
    // 1. 初始化客户端
    // 注意：使用 client.New 而不是 llm.New
    c, err := client.New(llm.Config{
       Provider: "dashscope", // 也支持 openai、opencode-go、zhipu、deepseek、openrouter、generic
       Model:    "qwen-plus",
       APIKey:   os.Getenv("DASHSCOPE_API_KEY"),
       // 如果是 Dashscope，通常不需要手动设置 APIURL，库内有默认值。
       // 这里仅作示例，展示如何自定义 URL
       APIURL:   "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    })
    if err != nil {
       panic(err)
    }

    fmt.Print("AI: ")

    // 2. 调用流式方法 (SendStreamNoHistory)
    // 特点：实时返回内容，且本次对话不会污染客户端的历史记忆
    _, err = c.SendStreamNoHistory(context.Background(), "诸葛亮是谁？", func(ctx context.Context, chunk string) error {
       // 实时打印每一个输出片段
       fmt.Print(chunk)
       return nil
    })

    if err != nil {
       fmt.Printf("\nError: %v\n", err)
    }
    fmt.Println("\n--- 完成 ---")
}

```

### 2. 多轮对话 (自动维护历史)

如果您需要实现一个聊天机器人，使用 `SendStream` 或 `Send` 方法，客户端会自动记录上下文。

```go
func main() {
    // ... 初始化 client (同上) ...

    // 第一轮：发送并记录历史
    c.SendStream(context.Background(), "你好，我叫小明", func(ctx context.Context, chunk string) error {
        fmt.Print(chunk)
        return nil
    })
    fmt.Println()

    // 第二轮：大模型会记得上面的名字
    c.SendStream(context.Background(), "我刚才说了我叫什么？", func(ctx context.Context, chunk string) error {
        fmt.Print(chunk)
        return nil
    })
}

```

## OpenCode Go

> Jev 结构化决策模型请使用下文的 `opencode` / `SystemOne` 接口；它使用独立的 Console inference 端点，不走 Go 订阅聊天端点。

将 `Provider` 设置为 `opencode-go`，使用 [OpenCode Console](https://opencode.ai/console) 中的 Go 订阅 API key。默认地址为 `https://opencode.ai/zen/go/v1`，无需手动填写 `APIURL`：

```go
c, err := client.New(llm.Config{
    Provider:     "opencode-go",
    Model:        "glm-5.3", // 也接受 opencode-go/glm-5.3
    APIKey:       os.Getenv("OPENCODE_GO_API_KEY"),
    SystemPrompt: "你是一个 Go 编程助手。",
    UserAgent:    "my-coding-agent/1.0", // 推荐填写实际应用名称和版本
    // SessionID: "conversation-123", // 可选；省略时每个 client 自动生成
})
if err != nil {
    panic(err)
}

resp, err := c.Send(context.Background(), "帮我检查这段 Go 代码的并发问题。")
if err != nil {
    panic(err)
}
fmt.Println(resp.Message.Content)

// 同一个 client 的后续请求复用会话 ID，并携带对话历史。
_, err = c.SendStream(context.Background(), "给出修复建议。", func(ctx context.Context, chunk string) error {
    fmt.Print(chunk)
    return nil
})
if err != nil {
    panic(err)
}
```

provider 按模型自动选择官方协议，`Send`、`SendStream`、独立调用和 `llm.Chat` 都通过同一个适配入口：

| 模型示例 | 默认端点 |
| --- | --- |
| `glm-5.3`、`kimi-k3`、`deepseek-v4.1-flash`、`mimo-v2.6-flash`、`longcat-2.0` | `/chat/completions` |
| `gpt-6-luna`、`grok-4.7`、`muse-spark-1.3-contributor` | `/responses` |
| `claude-haiku-5-5`、`minimax-m3`、`minimax-m2.7`、`qwen3.8-max` | `/messages` |

可用模型会变化，请以 [Go 官方文档](https://opencode.ai/v2/docs/console/go/#endpoints) 和 `https://opencode.ai/zen/go/v1/models` 为准。未知模型默认使用 Chat Completions。`APIURL` 可设置为代理的 `/v1` 根地址以保留自动路由，也可填写完整 `/chat/completions`、`/responses` 或 `/messages` 地址来固定协议。

根据官方要求，每个请求都会携带 `User-Agent`（默认 `go-llm-client/1.0`）和 `x-opencode-session`。每个 `client.New` 自动分配独立会话 ID；如果使用无状态 `llm.Chat` / `llm.ChatMessages` 完成同一段对话，请在每次调用的 `llm.Config` 中填写相同的 `SessionID`。重建 client 时也可以用这个字段继续同一个会话标识；历史消息仍需由应用保存并传入。

三种协议都支持正文、思考内容、工具调用、结束原因、token 用量和流式回调。Messages 响应在 `Message.AnthropicContent` 中保留原生块和思考签名，多轮对话会自动回传；若要修改回复再发送，请清空该字段。缓存读取和写入计数可通过 `CachedTokens()`、`CacheWriteTokens()` 和 `CacheUsage()` 获取。

GLM、Kimi 和 DeepSeek 的 Chat Completions 模型会将 `Thinking` 转换为 `thinking.type`；Messages 模型会转换为原生 `thinking` 配置，启用时默认预算为 1024 tokens、默认 `max_tokens` 为 4096，可通过 `Parameters` 覆盖预算。原生工具可直接通过 `Parameters["tools"]` 传入，标准 OpenAI function tools 和 tool results 会自动转换。图片和文档输入是否可用取决于模型。

此 Go provider 通过统一 Chat 入口支持 Responses 模型；独立的 Responses 生命周期方法（如 `CreateResponse`、`RetrieveResponse`）仍由 `openai` provider 提供。Messages 模型的联网搜索需通过 `Parameters` 配置原生 search tools。

## OpenCode Jev / System One

`Provider: "opencode"` 当前提供 Jev 的结构化决策接口，使用 **OpenCode Console API key**。默认模型为限时免费的 `jev-1.13-free`，默认端点为 `https://opencode.ai/inference/systemone/v1/systemone`。该接口不使用 `opencode-go` 的 `/zen/go/v1` 地址；免费模型的可用性以 [OpenCode 模型文档](https://opencode.ai/v2/docs/console/models/) 为准。

Jev 评估 `state` 和具名 `questions`，不生成聊天文本。请调用 `SystemOne`，不要使用 `Send`、`Chat` 或流式方法。请求支持文本、对象或数组形式的 `State`，同一次请求可混合多种问题：

```go
// 使用本项目的 llm、client 和 spec 包。
c, err := client.New(llm.Config{
    Provider: "opencode",
    Model:    "jev-1.13-free", // 也接受 opencode/jev-1.13-free
    APIKey:   os.Getenv("OPENCODE_API_KEY"),
    UserAgent: "my-coding-agent/1.0", // 填写实际应用名称和版本
    // SessionID: "jev-session-001", // 可选；省略时每个 client 自动生成
})
if err != nil {
    panic(err)
}

resp, err := c.SystemOne(context.Background(), spec.SystemOneRequest{
    State: "My order arrived late and the item is damaged. I want a refund now.",
    Questions: map[string]spec.SystemOneQuestion{
        "is_urgent": {
            Type:         spec.SystemOneNoul,
            Instructions: "Does this request require urgent attention?",
        },
        "department": {
            Type:         spec.SystemOneChoice,
            Instructions: "Which team should handle this request?",
            Criteria: map[string]string{
                "returns":  "Refunds, exchanges, or damaged items",
                "shipping": "Delivery delays or lost packages",
                "billing":  "Charges, invoices, or payment problems",
            },
        },
        "frustration": {
            Type:         spec.SystemOneScore,
            Instructions: "How frustrated is the customer?",
            Criteria:     []string{"Calm", "Frustrated", "Very angry"},
        },
    },
})
if err != nil {
    panic(err)
}
fmt.Println("紧急概率:", *resp.Answers["is_urgent"].Noul)
fmt.Println("处理部门:", resp.Answers["department"].Choice)
fmt.Println("部门概率分布:", resp.Answers["department"].Probabilities)
fmt.Println("情绪评分:", *resp.Answers["frustration"].Score)
fmt.Println("输入/输出 tokens:", resp.Usage.InputTokens, resp.Usage.OutputTokens)
```

也可无状态调用 `llm.SystemOne(ctx, request, cfg)`，或使用 `providers/opencode.NewClient(spec.WithAPIKey(key))` 后直接调用 `SystemOne`。模型优先级为 `request.Model`、`cfg.Model`、`jev-1.13-free`；只有显式指定 `jev-1.13` 才会选择该非免费型号，不会自动回退到付费模型。

`noul` 是 0～1 的“是”概率，`score` 是从零开始的评分等级的加权平均值，可以为小数。`Confidence`、`Probabilities` 和 `Legend` 保留官方字段；数字指针区分零值和缺失值，完整 JSON 保存在 `RawResponse`。字段语义见 [TypeSafe System One 文档](https://docs.typesafe.ai/api/system-one)。

`APIURL` 可以覆盖完整端点或以 `/v1` 结尾的 System One 根地址（自动追加 `/systemone`）。`SystemOne` 使用 `APIKey`、`APIURL`、`Timeout`、`SessionID`、`UserAgent` 和模型配置；聊天历史、`SystemPrompt`、采样参数、工具及流式回调不参与该调用。

与 Go 渠道保持一致，System One 请求也携带 `x-opencode-session` 和 `User-Agent`。`SessionID` 省略时每个 client 独立生成并在后续调用中复用；无状态 `llm.SystemOne` 调用需要显式指定相同的 `SessionID` 才能共享会话标识。这个标识不保存或自动发送历史输入。官方 Jev 示例未声明该头为必需项，补齐会话头是否解决 HTTP 451 尚需实际响应验证。

## 阿里云 MaaS 决策模型 / System One

使用 `Provider: "dashscope"` 和部署实例的 `APIURL`，即可调用 `decision-model-preview`。该模型使用 `state` / `questions` 协议，通过 `SystemOne` 调用：

```go
c, err := client.New(llm.Config{
    Provider: "dashscope",
    Model:    "decision-model-preview",
    APIURL:   "https://llm-ybt6gyan8n8us1zy.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/systemone",
    APIKey:   os.Getenv("DASHSCOPE_SYSTEMONE_API_KEY"), // 此 MaaS 部署的 key
})
if err != nil {
    panic(err)
}

resp, err := c.SystemOne(context.Background(), spec.SystemOneRequest{
    State: map[string]any{
        "ticket_id": "T-1001",
        "content": "订单支付后超过 24 小时仍未到账，用户无法继续使用核心服务，要求立即处理。",
    },
    Questions: map[string]spec.SystemOneQuestion{
        "escalate": {
            Type: spec.SystemOneNoul,
            Instructions: "是否需要立即通知值班人员？",
        },
    },
})
if err != nil {
    panic(err)
}
fmt.Println("升级概率:", *resp.Answers["escalate"].Noul)
fmt.Println("请求 ID:", resp.RequestID)
fmt.Println("输入 tokens:", resp.Usage.InputTokens)
if resp.LatencyMS != nil {
    fmt.Println("服务端耗时 ms:", *resp.LatencyMS)
}
```

同样支持 `choice` 和 `score`；含三种问题的完整示例见 [examples/dashscope-systemone/main.go](examples/dashscope-systemone/main.go)。设置 `DASHSCOPE_SYSTEMONE_API_KEY` 后可自行运行 `go run ./examples/dashscope-systemone`；也可用 `DASHSCOPE_SYSTEMONE_API_URL` 覆盖示例中的部署地址。

`APIURL` 应填写实例地址，可以是完整 `/systemone` 端点、以 `/v1` 结尾的根地址，或该实例的 `/v1/chat/completions` 地址；后两者仅在调用 `SystemOne` 时解析为 `/v1/systemone`。不要省略实例地址而使用普通 DashScope 聊天接口。模型优先级为 `request.Model`、`cfg.Model`、`decision-model-preview`；也支持无状态入口 `llm.SystemOne(ctx, request, cfg)`。

请求使用 `Authorization: Bearer <key>` 和 JSON 正文。该渠道不添加 OpenCode 会话头。`request_id` 和 `latency_ms` 分别映射到 `RequestID` 和 `LatencyMS`，完整响应保存在 `RawResponse`。当服务端省略 `output_tokens` 时，`Usage.OutputTokens` 为 Go 零值，不表示服务端报告了输出用量为零。

## ZHIPU AI（智谱）

将 `Provider` 设置为 `zhipu` 即可使用智谱 Chat Completions。默认请求官方端点 `https://open.bigmodel.cn/api/paas/v4/chat/completions`，通常无需手动设置 `APIURL`：

```go
c, err := client.New(llm.Config{
    Provider:        "zhipu",
    Model:           "glm-5.3",
    APIKey:          os.Getenv("ZHIPU_API_KEY"),
    Thinking:        llm.Thinking(),
    ReasoningEffort: llm.ReasoningEffortHigh,
    ReasoningCallback: func(ctx context.Context, chunk string) error {
        fmt.Print(chunk) // 思考内容 reasoning_content
        return nil
    },
    // 智谱新增参数可以直接透传。
    Parameters: map[string]any{"do_sample": true},
})
if err != nil {
    panic(err)
}

resp, err := c.SendStreamNoHistory(context.Background(), "解释量子纠缠", func(ctx context.Context, chunk string) error {
    fmt.Print(chunk) // 最终回答 content
    return nil
})
```

文本、图片、视频、文件和音频输入可分别使用 `NewTextPart`、`NewImageURLPart`、`NewVideoURLPart`、`NewInputFilePart` 和 `NewInputAudioPart` 构造；Function Calling 可通过 `Parameters` 透传标准 `tools` 与 `tool_choice`。响应中的正文、`reasoning_content`、函数调用、结束原因和 token 用量会映射到统一 `spec.Response`，完整服务端响应仍保留在 `RawResponse`。

智谱支持两种联网搜索方式：`SendWebSearch` 让模型在 Chat Completions 中调用 `web_search` 工具；`SearchWeb` 直接调用智谱 `/paas/v4/web_search` 搜索接口并返回结构化结果：

```go
// 模型搜索并生成回答（Chat Completions）
answer, err := c.SendWebSearch(context.Background(), "今天有哪些重要 AI 新闻？", spec.WebSearchConfig{
    SearchEngine:   spec.WebSearchEngineStandard,
    SearchIntent:   spec.Bool(false),
    Count:          5,
    ContentSize:    spec.WebSearchContentSizeMedium,
    IncludeSources: true,
})

// 直接获取搜索结果（/paas/v4/web_search）
results, err := c.SearchWeb(context.Background(), spec.WebSearchRequest{
    SearchQuery:  "今天 AI 新闻",
    SearchEngine: spec.WebSearchEngineStandard,
    SearchIntent: false,
    Count:        5,
})
```

## 🎨 图像生成 (Text-to-Image)

库内部已封装好异步长轮询逻辑，您可以像发送普通文本一样简单地调用文生图 API。

```go
func main() {
    // 初始化时请确保使用支持画图的模型，如 qwen-image-plus
    c, err := client.New(llm.Config{
       Provider: "dashscope",
       Model:    "qwen-image-plus",
       APIKey:   os.Getenv("DASHSCOPE_API_KEY"), 
       Text2Image: true,
    })
    if err != nil {
       panic(err)
    }

    // 画图任务通常耗时较长，建议设置充足的超时时间 (如 60-120 秒)
    ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
    defer cancel()

    fmt.Println("正在为您生成图片，请稍候...")
    
    // 调用专门的 SendText2Image 接口
    resp, err := c.SendText2Image(ctx, "一只穿着宇航服的可爱橘猫，在月球表面散步，背景是璀璨的星空，8k分辨率，3D渲染")
    if err != nil {
       fmt.Printf("生成失败: %v\n", err)
       return
    }

    // Content 将返回生成好的图片下载 URL (通常有 24 小时有效期)
    fmt.Println("图片生成成功！URL:", resp.Message.Content)
}

```

## DashScope 实时语音识别

外部应用推荐使用 `StreamRealtimeTranscription`：传入麦克风、FFmpeg stdout、网络连接等任意 `io.Reader`，客户端会自动完成建连、音频分块、并发接收、结束任务、等待最终结果和关闭会话：

```go
err := c.StreamRealtimeTranscription(
	ctx,
	microphoneReader,
	spec.RealtimeTranscriptionRequest{
		Format:        "pcm",
		SampleRate:    16000,
		LanguageHints: []string{"zh", "en"},
	},
	spec.RealtimeTranscriptionStreamOptions{
		ChunkSize: 3200, // 16kHz/16-bit/单声道 PCM 的 100ms 音频
		OnText: func(ctx context.Context, text string, final bool) error {
			fmt.Printf("text=%q final=%t\n", text, final)
			return nil
		},
		OnEvent: func(ctx context.Context, event spec.RealtimeTranscriptionEvent) error {
			// 可选：接收时间戳、情绪、用量和原始服务端事件。
			return nil
		},
	},
)
```

输入流返回 `io.EOF` 后，该方法会自动发送结束指令并等待 `Terminal` 事件。若音频源的 `Read` 会长期阻塞，应用在取消 `ctx` 时也应关闭该音频源。Qwen3 Manual 模式会把整个输入流作为一句话并自动 `Commit`；需要在一个连接内手动提交多句话时，请使用下面的底层会话接口。

`StartRealtimeTranscription` 会根据模型自动选择 DashScope 的 WebSocket 协议，并在服务端确认任务启动后返回。一个 goroutine 可以持续调用 `Receive`，另一个 goroutine 同时调用 `SendAudio`。以下底层示例适用于 `qwen-audio-3.0-asr-flash-streaming`、`fun-asr-realtime` 和 Paraformer 系列：

```go
c, err := client.New(llm.Config{
	Provider: "dashscope",
	Model:    "qwen-audio-3.0-asr-flash-streaming",
	APIKey:   os.Getenv("DASHSCOPE_API_KEY"),
	// 推荐填写业务空间专属地址；模型需要另一套协议时会自动切换路径。
	APIURL: "wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference",
})
if err != nil {
	return err
}

heartbeat := true
session, err := c.StartRealtimeTranscription(ctx, spec.RealtimeTranscriptionRequest{
	Format:        "pcm",
	SampleRate:    16000,
	LanguageHints: []string{"zh", "en"},
	Heartbeat:     &heartbeat,
	Vocabulary:    map[string]int{"DashScope": 5},
})
if err != nil {
	return err
}
defer session.Close()

receiveDone := make(chan error, 1)
go func() {
	for {
		event, err := session.Receive(ctx)
		if err != nil {
			receiveDone <- err
			return
		}
		if event.Error != nil {
			receiveDone <- event.Error
			return
		}
		if event.Transcript != "" {
			fmt.Printf("text=%q final=%t\n", event.Transcript, event.Final)
		}
		if event.Terminal {
			receiveDone <- nil
			return
		}
	}
}()

// microphoneChunks 中每个 []byte 是一帧实时音频，例如 100ms 的
// 16kHz/16-bit/单声道 PCM 为 3200 字节。
for chunk := range microphoneChunks {
	if err := session.SendAudio(ctx, chunk); err != nil {
		return err
	}
}
if err := session.Finish(ctx); err != nil {
	return err
}
if err := <-receiveDone; err != nil {
	return err
}
```

Qwen3-ASR-Realtime 使用同一个接口。VAD 模式可设置 `TurnDetection`；Manual 模式应在每段语音后调用 `Commit`：

```go
session, err := c.StartRealtimeTranscription(ctx, spec.RealtimeTranscriptionRequest{
	Model:      "qwen3-asr-flash-realtime",
	Format:     "pcm", // Qwen3 推荐 pcm 或 opus
	SampleRate: 16000,
	Language:   "zh", // 留空时自动检测
	Manual:     true,
})
if err != nil {
	return err
}
defer session.Close()

_ = session.SendAudio(ctx, audioChunk)
_ = session.Commit(ctx) // Manual 模式提交当前语句；VAD 模式不调用
_ = session.Finish(ctx)
```

`RealtimeTranscriptionEvent.Type` 保留服务端原始事件名，`Raw` 保留完整 JSON；`Transcript`/`Final` 提供统一文本视图，`Terminal` 标记整个任务或会话已经结束。任务协议还会解析 `Sentence` 的句级、字级时间戳及 `Usage`，Qwen3 事件会解析 `StableText`、`Stash`、`Language` 和 `Emotion`。`Parameters`、`Input`、`Session` 与 `TurnDetection.ExtraFields` 可透传后续新增字段。

## OpenAI Chat Completions 与 Responses API

新增接口的完整示例和能力清单见 [OpenAI API 使用指南](docs/openai-api.md)。可运行示例位于 [examples/openai](examples/openai/main.go)。

普通 `Send`/`SendParts` 会继续按配置路径选择 Chat Completions 或 Responses。`SendResponse`、`CreateResponse` 以及 Responses 生命周期方法会显式调用 Responses API，因此 `APIURL` 可以填写 API 根路径、`/chat/completions` 或 `/responses`，客户端会安全派生出正确端点。下面使用 OpenAI 官方端点；兼容服务只需替换 `APIURL`：

```go
c, err := client.New(llm.Config{
	Provider: "openai",
	Model:    "gpt-5.6-sol",
	APIKey:   os.Getenv("OPENAI_API_KEY"),
	APIURL:   "https://api.openai.com/v1/responses",
	// 默认 10 分钟；长时间联网或推理任务可以自定义。
	Timeout: 15 * time.Minute,
	// 可选：none、minimal、low、medium、high、xhigh、max；具体可用等级由模型决定。
	ReasoningEffort: llm.ReasoningEffortHigh,
})
if err != nil {
	panic(err)
}

// 文本
resp, err := c.SendNoHistory(context.Background(), "用一句话介绍 Go")
fmt.Println(resp.Message.Content)
fmt.Println(resp.ID, resp.Status, resp.Usage)

// 图片理解（也支持 data:image/...;base64 URL）
resp, err = c.SendPartsNoHistory(
	context.Background(),
	spec.NewImageURLPartWithDetail("https://example.com/image.jpg", "high"),
	spec.NewTextPart("描述这张图片"),
)

// 本地图片：读取文件并转换为 data:image/...;base64 URL。
// 不要把 "img.png" 直接传给 NewImageURLPartWithDetail；服务端无法访问本地路径。
localImage, err := spec.NewImageFilePart("img.png", "image/png")
if err != nil {
	return err
}
resp, err = c.SendPartsNoHistory(
	context.Background(),
	localImage,
	spec.NewTextPart("描述这张本地图片"),
)

// 流式文本输出
resp, err = c.SendStreamNoHistory(context.Background(), "写一首短诗", func(_ context.Context, chunk string) error {
	fmt.Print(chunk)
	return nil
})
```

图片流式理解可使用 `SendStreamParts`；最终完整文本仍会写入 `resp.Message.Content`。协议级完整结果分别位于 `resp.ChatCompletion` 和 `resp.Responses`。非流式原始 JSON 位于 `resp.RawResponse`；流式原始 chunk/事件位于 `StreamEvent.Raw`。

### 多模态输入构造器

`ContentPart` 会按目标协议自动转换为 Chat Completions content part 或 Responses input content。URL 构造器只接受服务端能够访问的完整 URL 或 data URL；本地路径请使用带 `File`/`Local` 的构造器。

| 输入 | 构造器 | 说明 |
| --- | --- | --- |
| 文本 | `NewTextPart` | 普通文本输入 |
| 图片 URL | `NewImageURLPart`、`NewImageURLPartWithDetail` | 公网 URL 或 `data:image/...;base64,...`；支持设置 detail |
| 图片 Base64/内存 | `NewImageBase64Part`、`NewImageBytesPart` | 自动生成图片 data URL |
| 本地图片 | `NewImageFilePart` | 读取本地文件并生成图片 data URL |
| 已上传图片 | `NewInputImageFileIDPart` | Responses `input_image.file_id` |
| 音频 | `NewInputAudioPart`、`NewInputAudioBytesPart` | Responses 内联 Base64 音频 |
| 文档 URL | `NewInputFilePart` | Responses `input_file.file_url` |
| 文档 Base64/内存 | `NewInputFileBase64Part`、`NewInputFileBytesPart` | 生成文档 data URL |
| 本地文档 | `NewInputFileLocalPart` | 读取本地文件并生成文档 data URL |
| 已上传文档 | `NewInputFileIDPart` | Responses `input_file.file_id` |

### OpenAI 联网搜索（Responses 与 Chat Completions）

`SendWebSearch` 会根据 `APIURL` 自动选择协议：配置 `/responses` 时追加 Responses `web_search` 工具；配置 `/v1/chat/completions`（或使用 OpenAI provider 默认地址）时发送 `web_search_options`：

```go
resp, err := c.SendWebSearch(
	context.Background(),
	"查询今天的重要 AI 新闻，并标注来源",
	spec.WebSearchConfig{
		SearchContextSize: spec.WebSearchContextSizeMedium,
		UserLocation: &spec.WebSearchUserLocation{
			Country:  "CN",
			City:     "Shanghai",
			Timezone: "Asia/Shanghai",
		},
	},
)

// 显式 Responses 多模态输入；即使 APIURL 配成 /chat/completions 也会调用 /responses。
resp, err = c.SendResponse(context.Background(), []spec.ContentPart{
	spec.NewTextPart("总结图片、音频和文档"),
	spec.NewInputImageFileIDPart("file_image"),
	spec.NewInputAudioBytesPart("wav", audioBytes),
	spec.NewInputFileIDPart("file_document"),
})
if err != nil {
	return err
}

fmt.Println(resp.Message.Content)
for _, call := range resp.WebSearchCalls {
	for _, source := range call.Action.Sources {
		fmt.Println(source.Title, source.URL)
	}
}
for _, citation := range resp.Citations {
	fmt.Println(citation.Title, citation.URL)
}
```

Responses 模式还支持 `ReturnTokenBudget`、`Filters`、`SearchContentTypes`、`ImageSettings`、`IncludeSources`、`IncludeResults` 和 `ToolChoice`；Chat Completions 模式使用 `SearchContextSize`、`UserLocation` 等 `web_search_options` 字段。两种模式返回的 `url_citation` 都会解析到 `resp.Citations`；Responses 搜索调用还会解析到 `resp.WebSearchCalls`。

`WithWebSearch` 会根据端点选择搜索协议：`/responses` 使用 Responses `web_search` 工具，`/v1/chat/completions` 使用 Chat Completions `web_search_options`。第三方兼容服务是否真正执行搜索仍取决于服务商；有些网关会把查询词和来源降级追加到文本中。通过 `OPENAI_TEST_API_KEY`、`OPENAI_TEST_BASE_URL` 和 `OPENAI_TEST_MODEL` 环境变量配置后，可运行对应集成测试实测。不要把真实 API Key 写入测试文件或提交到仓库。

### Responses 连续对话

`SendResponse` 直接接受 Responses API 的 `input`。`ContinueResponse` 会发送 `previous_response_id`，不会重复发送本地聊天历史：

```go
first, err := c.SendResponse(ctx, "我叫小明")
if err != nil {
	return err
}

next, err := c.ContinueResponse(ctx, first.ID, "我叫什么？")
```

完整请求可以直接使用 `spec.ResponseCreateRequest`。稳定字段提供强类型，`ExtraFields` 可立即使用 OpenAI 新增但库尚未命名的字段：

```go
resp, err := c.CreateResponse(ctx, spec.ResponseCreateRequest{
	Model: "gpt-5.6-sol",
	Input: "提取订单号和金额，并在需要时调用查询函数",
	Tools: []any{
		spec.NewFunctionTool("lookup_order", "查询订单", orderSchema, true),
		spec.NewWebSearchTool(),
	},
	Text: &spec.ResponseTextConfig{
		Format: spec.NewResponseJSONSchemaFormat("order", outputSchema),
	},
	Reasoning: &spec.ResponseReasoningConfig{
		Effort:  spec.ReasoningEffortHigh,
		Summary: "auto",
	},
	Background: spec.Bool(true),
	Store:      spec.Bool(true),
})
```

`ResponseCreateRequest` 已提供下列稳定字段；OpenAI 后续新增字段可先放入 `ExtraFields`：

| 分类 | 字段 |
| --- | --- |
| 模型与输入 | `Model`、`Input`、`Instructions` |
| 状态与会话 | `PreviousResponseID`、`Conversation`、`Store`、`Metadata` |
| 返回内容 | `Include`、`Text`、`Reasoning`、`MaxOutputTokens` |
| 工具 | `Tools`、`ToolChoice`、`ParallelToolCalls`、`MaxToolCalls` |
| 采样 | `Temperature`、`TopP`、`TopLogprobs` |
| 流式与后台 | `Stream`、`StreamOptions`、`Background` |
| 服务与缓存 | `ServiceTier`、`PromptCacheKey`、`PromptCacheOptions`、`PromptCacheRetention` |
| Prompt 模板 | `Prompt` |
| 上下文与截断 | `ContextManagement`、`Truncation` |
| 安全与审核 | `SafetyIdentifier`、`Moderation`、`User` |
| 前向兼容 | `ExtraFields` |

### Responses 工具与工具结果

库为当前已接入的 Responses 工具提供了构造器。工具是否可用仍取决于具体模型、账号和兼容服务：

| 工具 | 构造器 |
| --- | --- |
| Function Calling | `NewFunctionTool` |
| Web Search | `NewWebSearchTool` |
| File Search | `NewFileSearchTool` |
| Image Generation | `NewImageGenerationTool` |
| Code Interpreter | `NewCodeInterpreterTool` |
| Remote MCP | `NewMCPTool` |
| Computer Use | `NewComputerTool` |
| Custom Tool | `NewCustomTool` |
| Local Shell / Hosted Shell | `NewLocalShellTool`、`NewShellTool` |
| Apply Patch | `NewApplyPatchTool` |
| Tool Search | `NewToolSearchTool` |
| Programmatic Tool Calling | `NewProgrammaticToolCallingTool` |
| Namespace | `NewNamespaceTool` |

工具选择可以使用 `RequiredToolChoice`、`AutoToolChoice`、`NoneToolChoice`、`ToolChoice` 和 `NamedFunctionToolChoice`。不在强类型构造器中的新工具仍可通过 `spec.ResponseTool.ExtraFields` 或 `map[string]any` 立即使用。

工具执行结果和控制项可以通过以下 input item 回传：

| 类型 | 构造器 |
| --- | --- |
| Function 结果 | `NewFunctionCallOutput` |
| 任意 call output | `NewToolCallOutput` |
| Computer 结果 | `NewComputerCallOutput` |
| Custom Tool 结果 | `NewCustomToolCallOutput` |
| Shell 结果 | `NewShellCallOutput`、`NewLocalShellCallOutput` |
| Apply Patch 结果 | `NewApplyPatchCallOutput` |
| MCP 审批 | `NewMCPApprovalResponse` |
| 引用既有 item | `NewItemReference` |

### 图像生成

```go
tool := spec.NewImageGenerationTool()
tool.Size = "1536x1024"
tool.Quality = "high"

resp, err := c.GenerateImage(ctx, "雨夜中的未来上海", tool)
images := resp.Responses.ImageGenerationResults() // base64 图片列表
```

`SendText2Image` 在 OpenAI provider 下也会自动改用 Responses `image_generation` 工具，其他 provider 保持原行为。

### 独立 Images API：生成、编辑与流式图片

`CreateImage` 和 `EditImage` 不经过 Responses，分别直连 `/v1/images/generations` 与 `/v1/images/edits`。`APIURL` 可以配置为 API 根路径、`/chat/completions`、`/responses` 或 Images 端点，客户端会派生出正确路径。

```go
c, err := client.New(llm.Config{
	Provider: "openai",
	Model:    os.Getenv("OPENAI_IMAGE_MODEL"), // 设置为账户可用的图像模型
	APIKey:   os.Getenv("OPENAI_API_KEY"),
	APIURL:   "https://api.openai.com/v1",
})
if err != nil {
	return err
}

generated, err := c.CreateImage(ctx, spec.ImageGenerationRequest{
	Prompt:         "一座位于雪山脚下的未来观测站，夜空可见银河，电影感写实摄影，无文字，无人物",
	Size:           "1024x1024",
	Quality:        "high",
})
if err != nil {
	return err
}
images := generated.Base64Images()

reference, err := spec.NewImageFile("reference.png", "image/png")
if err != nil {
	return err
}
edited, err := c.EditImage(ctx, spec.ImageEditRequest{
	Prompt:         "保留主体，把背景改为克制的黑白编辑风格，并加入少量深蓝信号色",
	Size:           "1024x1024",
	Quality:        "high",
	Image:          reference,
})
if err != nil {
	return err
}
editedImages := edited.Base64Images()
```

请求中省略 `Model` 时会使用 `llm.Config.Model`。已有内存图片可以通过 `spec.NewImageFileBytes` 传入；需要 mask 时设置 `ImageEditRequest.Mask`。底层用法可使用 `openai.NewImagesAPIClient`，同时提供生成、编辑、变体及流式方法；原有 `NewImagesClient` 保持兼容。GPT Image 模型返回 base64 图片，`ResponseFormat` 主要用于支持该参数的 DALL·E/兼容模型。

#### 流式图片与多图编辑

```go
result, err := c.CreateImageStream(ctx, spec.ImageGenerationRequest{
	Prompt: "一座雪山中的观测站", PartialImages: 2, OutputFormat: "png",
}, func(_ context.Context, event spec.ImageStreamEvent) error {
	if event.Type == "image_generation.partial_image" {
		fmt.Printf("预览 %d，base64 长度 %d\n", event.PartialImageIndex, len(event.Base64JSON))
	}
	return nil // 返回 error 会立即停止接收并关闭连接
})
if err != nil { return err }
images := result.Base64Images() // 只包含最终图片，不混入预览

// Image 与 Images 二选一；多图通过 image[] 上传，顺序保持不变。
edited, err := c.EditImage(ctx, spec.ImageEditRequest{
	Prompt: "将两个参考主体放进同一幅画面", Images: []spec.ImageFile{first, second},
})
// EditImageStream 的请求相同，另传 ImageEventCallback。
```

`CreateImageVariation` 调用 `/images/variations`，需指定支持变体的模型，例如 `dall-e-2`；不能把变体能力与 GPT Image 编辑混用。

本地协议测试无需真实密钥：`go test ./providers/openai ./client ./spec`。实际生图示例（会调用 API）可设置 `OPENAI_API_KEY`、`OPENAI_IMAGE_MODEL` 后运行 `go run ./examples/openai -mode image -output generated.png`。

### 后台任务、续流与生命周期

```go
// 查询后台响应。
resp, err := c.RetrieveResponse(ctx, "resp_xxx", spec.ResponseRetrieveOptions{})

// 从最后收到的 sequence_number 继续 SSE。
resp, err = c.RetrieveResponse(ctx, "resp_xxx", spec.ResponseRetrieveOptions{
	Stream:        true,
	StartingAfter: 128,
}, spec.WithEventCallback(handleEvent))

// 取消、删除、查看原始输入、预估 token、压缩长上下文。
_, _ = c.CancelResponse(ctx, "resp_xxx")
_, _ = c.DeleteResponse(ctx, "resp_xxx")
items, _ := c.ListResponseInputItems(ctx, "resp_xxx", spec.ResponseInputItemsOptions{})
tokens, _ := c.CountResponseInputTokens(ctx, spec.ResponseInputTokenCountRequest{Input: "hello"})
compact, _ := c.CompactResponse(ctx, spec.ResponseCompactRequest{Input: priorItems})
```

同时支持 conversations 的创建、查询、更新、删除，以及 conversation items 的创建、分页、查询和删除。底层用户也可以使用 `openai.NewResponsesClient` 直接获得 `spec.ResponsesClient`。

需要在一条持久连接上连续创建多个响应时，可使用官方 Responses WebSocket：

```go
socket, err := c.ConnectResponseWebSocket(ctx)
if err != nil {
	return err
}
defer socket.Close()

err = socket.CreateResponse(ctx, spec.ResponseCreateRequest{
	Model: "gpt-5.6-sol",
	Input: "写一句问候语",
})
for {
	event, err := socket.Receive(ctx)
	if err != nil {
		return err
	}
	fmt.Println(event.Type, string(event.Raw))
	if event.Type == "response.completed" {
		break
	}
}
```

连接允许一个 reader 与一个 writer 并发；`SendEvent` 也可直接发送后续新增的客户端事件。

| WebSocket 方法 | 说明 |
| --- | --- |
| `CreateResponse` | 发送强类型 `response.create` 客户端事件 |
| `SendEvent` | 发送任意后续客户端事件，便于前向兼容 |
| `Receive` | 接收下一个服务端事件，并保留完整 `StreamEvent.Raw` |
| `Close` | 关闭连接 |

也可以通过配置或单次 Option 显式设置：

```go
resp, err := c.SendResponse(
	ctx,
	"解释一下 RAG",
	spec.WithInstructions("你是一个助手"),
	spec.WithPreviousResponseID("resp_xxxxx"),
)
```

### Function Calling

请求中的 `tools`、`tool_choice`、`parallel_tool_calls` 等字段可通过 `Parameters` 或 `spec.WithParameter` 透传。返回的函数调用会同时保留在 `resp.Responses.Output` 中，并转换到 `resp.Message.ToolCalls` 方便统一处理：

```go
resp, err := c.SendResponse(
	ctx,
	"上海天气如何？",
	spec.WithParameter("tools", []map[string]any{{
		"type": "function",
		"name": "get_weather",
		"description": "查询城市天气",
		"parameters": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
			},
			"required": []string{"city"},
		},
	}}),
)

call := resp.Message.ToolCalls[0]
toolResult := `{"temperature":30,"condition":"sunny"}`
resp, err = c.ContinueResponse(
	ctx,
	resp.ID,
	[]spec.ResponseInputItem{
		spec.NewFunctionCallOutput(call.ID, toolResult),
	},
)
```

Chat Completions 可使用 `NewSystemMessage`、`NewUserMessage`、`NewAssistantMessage`、`NewUserPartsMessage` 构造消息，工具结果使用 `NewToolMessage` 追加到 `messages`。

### 完整流式事件

`StreamCallback` 只接收最终文本增量；`ReasoningCallback` 接收推理摘要增量；`EventCallback` 会收到每一个原始 SSE 事件，包括 output item、函数参数、MCP/hosted tool 和完成事件：

```go
resp, err := c.SendResponse(
	ctx,
	"完成这个任务",
	spec.WithStreamCallback(func(_ context.Context, delta string) error {
		fmt.Print(delta)
		return nil
	}),
	spec.WithEventCallback(func(_ context.Context, event spec.StreamEvent) error {
		log.Printf("event=%s raw=%s", event.Type, event.Raw)
		return nil
	}),
)
```

`llm.Config.Parameters` 会原样透传两种 API 的扩展参数；Responses 模式下 `max_tokens` 会自动转换为 `max_output_tokens`。每个 `ResponseOutputItem`、内容 part 和 SSE 事件都保留 `Raw`，未知字段可以无损读取并重新发送；完整 HTTP JSON 仍位于 `RawResponse`。

Responses 的助手消息还会将原生输出保存在 `Message.ResponsesOutput`，在下一轮自动回传推理及工具 items；手动修改该消息内容前应清空此字段。`StreamEvent.PartialImageB64` 可读取 Responses 生图工具的预览，独立 Images API 则使用 `ImageStreamEvent.Base64JSON`。断流且未收到完成事件时返回错误；兼容服务显式发送 `[DONE]` 时仍可聚合已完成的 output items。

### 请求 Options 与底层客户端配置

| 分类 | Options |
| --- | --- |
| 模型与采样 | `WithModel`、`WithTemperature`、`WithMaxTokens`、`WithTopP` |
| 推理 | `WithThinking`、`WithReasoningEffort` |
| 流式回调 | `WithStreaming`、`WithStreamCallback`、`WithReasoningCallback`、`WithEventCallback` |
| Responses 输入与状态 | `WithResponseInput`、`WithInstructions`、`WithPreviousResponseID` |
| 模型托管搜索 | `WithWebSearch`（Responses、Chat Completions、ZHIPU） |
| 扩展字段 | `WithParameters`、`WithParameter`、`WithProvider` |
| 翻译 | `WithTranslation` |
| 文生图请求 | `WithText2Image`、`WithText2ImageParameters` |
| 文生图参数 | `WithText2ImageSize`、`WithText2ImageWatermark`、`WithText2ImageNegativePrompt`、`WithText2ImagePromptExtend`、`WithText2ImageCount` |

直接创建底层 OpenAI client 时，可使用 `WithAPIKey`、`WithAPIURL`、`WithHTTPClient`、`WithTimeout`、`WithOrganization` 和 `WithProject`；`NewClientConfig` 与 `NewRequestConfig` 可分别创建底层客户端配置和单次请求配置。可选布尔字段可以使用 `Bool`，结构化输出可用 `NewResponseJSONSchemaFormat` 快速构造严格的 `json_schema` format。

> 第三方兼容服务（例如 `poke2api.com`）不一定实现 `previous_response_id`、MCP、hosted tools、文件或全部事件类型；本库支持上述 OpenAI 协议结构，但实际能力仍以服务商为准。

OpenAI 官方参考：[Responses API](https://developers.openai.com/api/docs/api-reference/responses)、[Images and vision](https://developers.openai.com/api/docs/guides/images-vision)、[GPT Image 2](https://developers.openai.com/api/docs/models/gpt-image-2)。

需要绕过有状态 `client.Client` 时，可以直接使用 `openai.NewClient` 获得通用 Chat client，使用 `openai.NewResponsesClient` 获得完整 `spec.ResponsesClient`，或使用 `openai.NewImagesClient` 获得 `spec.ImagesClient`。

## 🔍 文档/多模态 OCR 与本地文件上传 (New 🚀)

库提供了对阿里云百炼的 `qwen3.5-ocr` 模型及其专用 Responses API 的完整封装，支持传入公网 URL 或直接加载并上传本地 PDF、图像文件，同时提供了完备的强类型版面分析/键值抽取结果结构体。

### 1. 支持的文件传入方式
通过 `spec` 提供的构建函数，您可以非常方便地传递各种文件输入：
* **公网 URL 文件**: `spec.NewInputFilePart("https://example.com/doc.pdf")`
* **本地路径文件**: `spec.NewInputFileLocalPart("path/to/doc.pdf", "application/pdf")` （自动进行 Base64 编码并组合为 Data URI）
* **内存二进制数据**: `spec.NewInputFileBytesPart("application/pdf", data)`

### 2. 调用示例

```go
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/iEvan-lhr/go-llm-client/client"
	"github.com/iEvan-lhr/go-llm-client/llm"
	"github.com/iEvan-lhr/go-llm-client/spec"
)

func main() {
	c, err := client.New(llm.Config{
		Provider: "dashscope",
		Model:    "qwen3.5-ocr", // 使用 OCR 模型
		APIKey:   os.Getenv("DASHSCOPE_API_KEY"),
	})
	if err != nil {
		panic(err)
	}

	// 1. 读取本地 PDF 文件
	localPart, err := spec.NewInputFileLocalPart("testing.pdf", "application/pdf")
	if err != nil {
		panic(err)
	}

	// 2. 调用并指定 OCR 任务参数 (如 document_parsing 或 advanced_recognition)
	resp, err := c.SendOCR(
		context.Background(),
		localPart,
		"document_parsing",
	)
	if err != nil {
		panic(err)
	}

	// 3. 提取 Markdown 格式的文本内容
	fmt.Println("=== 解析结果 ===")
	fmt.Println(resp.Message.Content)

	// 4. 获取详细的结构化布局与样式元数据
	if resp.OCRResult != nil {
		fmt.Printf("解析到 %d 个版面块\n", len(resp.OCRResult.Layouts))
		for _, layout := range resp.OCRResult.Layouts {
			fmt.Printf("[%s] (第 %d 页): %s\n", layout.Type, layout.PageNum, layout.Text)
		}
	}
}
```

## 📚 API 方法速查

### `client.Client` 方法

使用 `client.New(llm.Config{...})` 创建客户端。下面列出 `Client` 当前全部公开方法。

#### 对话、历史与多模态

| 方法 | 说明 |
| --- | --- |
| `Send` | 发送文本、携带并记录历史，返回完整响应 |
| `SendStream` | 发送文本、携带并记录历史，通过回调接收文本增量 |
| `SendNoHistory` | 携带已有历史，但不记录本轮输入和输出 |
| `SendStreamNoHistory` | 不携带且不记录历史的流式单次请求 |
| `SendParts` | 发送并记录由文本、图片等组成的多模态 parts |
| `SendStreamParts` | 发送并记录多模态 parts，流式接收文本 |
| `SendPartsNoHistory` | 不携带且不记录历史的多模态请求 |
| `SendImageURL` | 图片 URL 问答快捷方法，记录历史 |
| `SendImageBase64` | Base64 图片问答快捷方法，记录历史 |
| `SendText` | `Send` 的文本快捷封装；失败时返回兼容性的错误文案 |
| `SendByMemory` | 将外部 memory JSON 与用户输入组合后发送 |
| `ResetHistory` | 清空历史并重新放入系统提示词 |
| `GetHistory` | 返回当前对话历史 |

#### Responses 创建与高级能力

| 方法 | 说明 |
| --- | --- |
| `SendResponse` | 直接发送 Responses `input`，不修改本地聊天历史 |
| `CreateResponse` | 使用完整 `ResponseCreateRequest` 创建响应 |
| `ContinueResponse` | 使用 `previous_response_id` 延续响应 |
| `SendWebSearch` | 按配置端点使用 Responses 或 Chat Completions 联网搜索 |
| `GenerateImage` | 使用 Responses `image_generation` 工具生成图片 |
| `ConnectResponseWebSocket` | 建立持久 Responses WebSocket 连接 |

#### Responses 生命周期

| 方法 | 说明 |
| --- | --- |
| `RetrieveResponse` | 获取响应；支持流式续传及 `starting_after` |
| `DeleteResponse` | 删除已存储响应 |
| `CancelResponse` | 取消后台响应 |
| `ListResponseInputItems` | 分页读取响应的原始输入 items |
| `CountResponseInputTokens` | 在创建响应前估算输入 token |
| `CompactResponse` | 压缩长上下文并返回 compaction items |

#### Images API

| 方法 | 说明 |
| --- | --- |
| `CreateImage` | 调用独立的 `/images/generations` JSON 接口 |
| `EditImage` | 调用独立的 `/images/edits` multipart 接口 |
| `CreateImageStream` / `EditImageStream` | 接收预览/完成事件，返回最终图片 |
| `CreateImageVariation` | 调用 `/images/variations` |

#### Conversations 与 Conversation Items

| 方法 | 说明 |
| --- | --- |
| `CreateConversation` | 创建持久 conversation |
| `RetrieveConversation` | 查询 conversation |
| `UpdateConversation` | 更新 conversation metadata |
| `DeleteConversation` | 删除 conversation |
| `CreateConversationItems` | 向 conversation 追加 items |
| `ListConversationItems` | 分页读取 conversation items |
| `RetrieveConversationItem` | 查询单个 conversation item |
| `DeleteConversationItem` | 删除单个 conversation item |

#### 其他模型能力

| 方法 | 说明 |
| --- | --- |
| `StreamRealtimeTranscription` | 从 `io.Reader` 自动分块发送音频、回调转写结果并管理完整会话生命周期 |
| `StartRealtimeTranscription` | 建立 DashScope 双向实时语音识别会话并流式收发音频/转写事件 |
| `SendEmbedding` | 生成单条或批量文本向量；需要 provider 实现 Embedding |
| `CreateEmbedding` | 强类型向量请求，支持维度和 base64 编码 |
| `ListModels` / `RetrieveModel` | 列出可用模型 / 查询模型信息 |
| `CreateModeration` | 文本或图片内容审核 |
| `CreateSpeech` / `CreateSpeechStream` | 语音合成，返回音频字节 / 可关闭的流 |
| `CreateTranscription` / `CreateTranscriptionStream` | 音频转写，支持文本、时间戳和 SSE 事件 |
| `CreateTranslation` | 音频翻译，支持 JSON、文本、SRT、VTT |
| `SearchWeb` | 调用 provider 的独立联网搜索 API（目前支持 ZHIPU） |
| `SendText2Image` | DashScope 使用异步文生图；OpenAI 使用 Responses 图像生成工具 |
| `SendOCR` | 使用自定义 file part 和 OCR 任务参数识别文档 |
| `SendOCRURL` | OCR 公网文档 URL |
| `SendOCRLocal` | 读取本地文档并编码后执行 OCR |
| `SendOCRBytes` | 使用内存字节执行 OCR |

### `llm.Config` 配置项

| 字段 | 说明 |
| --- | --- |
| `Provider` | 厂商标识: `dashscope`, `openai`, `opencode-go`, `opencode`（System One）, `zhipu`, `deepseek`, `openrouter`, `generic` |
| `Model` | 模型名称: `qwen-plus`, `gpt-4o`, `qwen-image-plus` 等 |
| `APIKey` | API 密钥 |
| `Organization` / `Project` | OpenAI 组织与项目请求头 |
| `APIURL` | (可选) 自定义接口地址，用于代理或私有部署 |
| `SessionID` | (可选) OpenCode Go 会话标识；有状态 client 默认自动生成，无状态多轮调用需显式复用 |
| `UserAgent` | (可选) OpenCode Go 应用名称和版本，默认 `go-llm-client/1.0` |
| `Timeout` | (可选) 完整 HTTP 请求超时，默认 10 分钟，例如 `15*time.Minute` |
| `SystemPrompt` | (可选) 系统预设人设；Responses 下可作为默认 instructions |
| `Thinking` | (可选) `llm.Thinking()` 开启思考模式适配 |
| `ReasoningEffort` | (可选) 思考等级，如 `llm.ReasoningEffortLow`、`llm.ReasoningEffortMedium`、`llm.ReasoningEffortHigh` |
| `Parameters` | 各协议的扩展请求字段；Responses 自动把 `max_tokens` 映射为 `max_output_tokens` |
| `ResponseInput` | Responses 模式的默认 `input` |
| `Instructions` | Responses 模式的默认 instructions，可为字符串或结构化输入 |
| `PreviousResponseID` | Responses 连续对话的默认前一响应 ID |
| `WebSearch` | 模型托管联网搜索配置（Responses、Chat Completions、ZHIPU） |
| `Translation` | 翻译任务配置 |
| `StreamCallback` | 文本输出增量回调 |
| `ReasoningCallback` | 推理摘要增量回调 |
| `EventCallback` | 所有 Responses、Chat Completions 或 Anthropic Messages 流式事件回调 |
| `Text2Image` | 开启文生图模式 |
| `ImageEdit` | 开启图片编辑模式（由对应 provider 实现） |
| `WebExtractor` | 网页抓取、联网搜索和代码解释器组合配置 |
| `ProviderOpts` | provider 专属扩展配置 |

## 💡 高级用法

### 开启 "Thinking" (思考/推理) 模式

适配 DeepSeek R1 或 Qwen 等具备推理能力的模型。

```go
c, _ := client.New(llm.Config{
    Provider: "generic", // 或 dashscope
    Model:    "deepseek-r1",
    APIKey:   "...",
    Thinking:        llm.Thinking(),           // 开启思考模式适配
    ReasoningEffort: llm.ReasoningEffortHigh, // 设置思考等级
})

```

* **Dashscope**: 会自动传递 `enable_thinking` 参数。
* **Generic**: 会自动清洗返回内容中的 `<think>...</think>` 标签（视具体实现而定）。

### 无状态调用 (Stateless)

如果您不需要创建 Client 对象，也可以直接使用 `llm` 包提供的函数式接口：

| 函数 | 说明 |
| --- | --- |
| `GetClient` | 根据 `llm.Config` 创建底层 provider client |
| `ChatMessages` | 使用完整 `[]spec.Message` 发起请求 |
| `Chat` | 使用单条用户文本发起请求并返回 `*spec.Response` |
| `ChatText` | 使用单条用户文本发起请求并只返回文本 |
| `Thinking` | 返回启用思考模式的 `*bool` |
| `NoThinking` | 返回关闭思考模式的 `*bool` |

```go
import "github.com/iEvan-lhr/go-llm-client/llm"

// 单次直接调用
resp, err := llm.ChatText(context.Background(), "简单介绍一下 Go 语言", llm.Config{
    Provider: "openai",
    APIKey:   "sk-...",
    Model:    "gpt-4o",
})
fmt.Println(resp)

```

## License

MIT

### Zhipu MCP

`providers/zhipu.NewMCPTools` exposes `webSearchPrime` and `webReader` through the reusable `mcp.Client`. MCP is enabled only when the final API URL (trailing slash normalized) is exactly `https://open.bigmodel.cn/api/anthropic`, `https://open.bigmodel.cn/api/coding/paas/v4`, or `https://open.bigmodel.cn/api/v1`, and an API key is supplied. Calls use Bearer authentication, context timeouts, bounded retries, and reject local/private reader URLs. Use `NewMCPTools(apiURL, os.Getenv("ZHIPU_API_KEY"), timeout, retries)`; an unsupported URL returns `当前调用地址不支持智谱 MCP`.
