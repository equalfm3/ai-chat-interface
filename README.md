# AI Chat Interface

A real-time AI chat application built from first principles: streaming response delivery via Server-Sent Events (SSE) with token-by-token rendering, markdown-to-HTML rendering with syntax highlighting and LaTeX support, conversation management with branching and context window optimization, secure authentication with session handling, and intelligent context window management that maximizes relevant context within token limits. Demonstrates the core architecture behind ChatGPT, Claude, and Gemini interfaces — and why building a responsive, reliable chat experience on top of large language models is a systems engineering challenge, not just a frontend problem.

## Theory & Background

### The Chat Interface Problem

A chat interface for AI models looks simple on the surface — a text box, a send button, and a message list. But the engineering challenges are substantial. The model generates tokens one at a time over several seconds, and users expect to see each token as it's produced (streaming). The conversation history must fit within the model's context window, which means intelligently selecting which messages to include and which to summarize or drop. Markdown, code blocks, and math in the model's output must be rendered correctly in real time as tokens arrive. And the whole system must handle authentication, session persistence, and concurrent users.

The core insight is that an AI chat interface is a **real-time streaming application** with **stateful conversation management**. It has more in common with a collaborative editor or a live dashboard than with a traditional request-response web app.

### Architecture Overview

The system consists of four layers: the **streaming layer** manages SSE connections and token delivery, the **conversation layer** handles message history and context window optimization, the **auth layer** manages user sessions and API key security, and the **rendering layer** transforms raw model output into formatted HTML.

```mermaid
flowchart TD
    User["User Browser"]
    WS["SSE Connection"]
    API["Chat API Server"]
    Auth["Auth Layer"]
    Conv["Conversation Manager"]
    CTX["Context Window Optimizer"]
    LLM["LLM Provider (OpenAI, Anthropic)"]
    Store["Conversation Store"]
    Render["Markdown Renderer"]

    User -->|"Send message"| API
    API --> Auth
    Auth -->|"Authenticated"| Conv
    Conv --> CTX
    CTX -->|"Optimized context"| LLM
    LLM -->|"Token stream"| WS
    WS -->|"SSE events"| User
    Conv --> Store
    User --> Render
    Render -->|"Formatted HTML"| User

    style WS fill:#e74c3c,color:#fff
    style Conv fill:#3498db,color:#fff
    style CTX fill:#2ecc71,color:#fff
    style Auth fill:#f39c12,color:#fff
```

### Streaming Responses with Server-Sent Events

Large language models generate tokens sequentially — each token depends on all previous tokens. A typical response of 500 tokens takes 5-15 seconds to generate. Without streaming, the user stares at a blank screen for the entire duration. With streaming, tokens appear as they're generated, creating a responsive "typing" experience.

**Server-Sent Events (SSE)** is a lightweight protocol for server-to-client streaming over HTTP. Unlike WebSockets, SSE is unidirectional (server → client), uses standard HTTP, and automatically reconnects on failure. The protocol is simple:

```
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache

data: {"token": "Hello"}

data: {"token": " world"}

data: {"token": "!"}

data: [DONE]
```

Each `data:` line is an event. The client receives events as they arrive and appends each token to the displayed response. The connection stays open until the server sends `[DONE]` or the client disconnects.

**Backpressure handling**: If the client can't process tokens as fast as the server sends them (e.g., complex rendering), the TCP flow control mechanism naturally slows the server. The implementation also tracks the client's last-acknowledged event ID, enabling resumption after disconnection:

```math
\text{resume}(\text{last\_id}) = \text{stream}[\text{last\_id} + 1:]
```

**Token buffering**: For very fast token generation, sending each token as a separate SSE event creates excessive overhead. The implementation buffers tokens and flushes at a configurable interval $T_{\text{flush}}$ (e.g., 50ms) or when a natural boundary is reached (end of word, end of sentence):

```math
\text{flush\_condition} = (t - t_{\text{last\_flush}} \geq T_{\text{flush}}) \lor (\text{buffer\_size} \geq B_{\text{max}}) \lor \text{is\_boundary}(\text{last\_token})
```

```mermaid
sequenceDiagram
    participant U as User Browser
    participant S as Chat Server
    participant L as LLM Provider

    U->>S: POST /chat (message + conversation_id)
    S->>S: Authenticate, load conversation
    S->>S: Optimize context window
    S->>L: Stream completion request

    S-->>U: HTTP 200, Content-Type: text/event-stream

    loop Token generation
        L-->>S: Token "The"
        S-->>U: data: {"token": "The", "id": 1}
        L-->>S: Token " answer"
        S-->>U: data: {"token": " answer", "id": 2}
        L-->>S: Token " is"
        S-->>U: data: {"token": " is", "id": 3}
        L-->>S: Token " 42"
        S-->>U: data: {"token": " 42", "id": 4}
    end

    L-->>S: [DONE]
    S-->>U: data: [DONE]
    S->>S: Save complete response to conversation

    Note over U: Renders tokens incrementally<br/>as they arrive via SSE
```

### Conversation Management

A conversation is a sequence of messages with roles (user, assistant, system) and metadata (timestamps, token counts, model version). The conversation manager handles:

**Message history**: Messages are stored in order with unique IDs. Each message tracks its token count (computed by the model's tokenizer) for context window budgeting:

```math
\text{tokens}(\text{conversation}) = \sum_{m \in \text{messages}} \text{token\_count}(m)
```

**Conversation branching**: Users can edit a previous message and regenerate the response, creating a branch in the conversation tree. The data structure is a tree, not a list — each message has a parent and potentially multiple children (alternative responses):

```math
\text{conversation} = \text{Tree}(\text{root}, \text{children}: \text{message} \to [\text{message}])
```

The active path through the tree is the sequence of messages currently displayed. When the user edits message $m_i$, a new branch is created from $m_i$'s parent, and the active path switches to the new branch.

**Conversation persistence**: Conversations are stored durably (database or file system) so users can resume them across sessions. The store supports listing, searching (by content or metadata), and archiving conversations.

### Context Window Management

Every LLM has a finite context window — the maximum number of tokens it can process in a single request. GPT-4 supports 8K-128K tokens; Claude supports 200K. When a conversation exceeds the context window, the system must decide which messages to include.

The context window optimizer selects messages to maximize relevance within the token budget:

```math
\text{maximize} \sum_{m \in S} \text{relevance}(m) \quad \text{subject to} \sum_{m \in S} \text{tokens}(m) \leq C - R
```

where $S$ is the selected message set, $C$ is the context window size, and $R$ is the token budget reserved for the model's response.

**Strategies** for context window management, from simplest to most sophisticated:

1. **Truncation**: Drop the oldest messages until the conversation fits. Simple but loses important early context (like the system prompt or initial instructions).

2. **Sliding window with pinned messages**: Keep the system prompt and the last $k$ messages. Pin important messages (user-marked or heuristically detected) so they're never dropped:

```math
S = \text{pinned} \cup \text{last\_k}(\text{messages}, k) \quad \text{where } \sum_{m \in S} \text{tokens}(m) \leq C - R
```

3. **Summarization**: When messages are dropped, replace them with a summary that preserves key information in fewer tokens. The summary is generated by the LLM itself:

```math
\text{summary}(m_1, \ldots, m_n) = \text{LLM}(\text{"Summarize this conversation segment: "} + m_1 + \ldots + m_n)
```

4. **Relevance-based selection**: Score each message by relevance to the current query (using embedding similarity) and select the highest-scoring messages that fit within the budget. This is essentially RAG (retrieval-augmented generation) over the conversation history.

```mermaid
stateDiagram-v2
    [*] --> UnderLimit: Conversation starts

    UnderLimit --> UnderLimit: New message (still fits)
    UnderLimit --> AtLimit: Token count approaches limit

    AtLimit --> Truncated: Drop oldest messages
    AtLimit --> Summarized: Summarize dropped messages
    AtLimit --> Optimized: Relevance-based selection

    Truncated --> UnderLimit: Context fits after truncation
    Summarized --> UnderLimit: Context fits after summarization
    Optimized --> UnderLimit: Context fits after selection

    UnderLimit --> BranchCreated: User edits previous message
    BranchCreated --> UnderLimit: New branch active

    note right of AtLimit: Token budget:<br/>context_window - reserved_output
    note right of Summarized: Summary preserves<br/>key context in fewer tokens
```

### Authentication and Session Management

The auth layer handles user identity and session persistence. For a chat application, this involves:

**Session tokens**: After login, the server issues a session token (JWT or opaque token) stored in an HTTP-only cookie. Each request includes the token, and the server validates it before processing:

```math
\text{session\_valid}(t) = \text{verify}(t) \land (t_{\text{now}} < t_{\text{exp}}) \land \neg\text{revoked}(t)
```

**API key management**: Users may have API keys for the underlying LLM provider. These keys are stored encrypted at rest and decrypted only when making API calls:

```math
\text{stored\_key} = \text{AES-256-GCM}(\text{api\_key}, \text{encryption\_key})
```

**Rate limiting per user**: Each user has a token budget (daily or monthly) to prevent abuse and control costs:

```math
\text{remaining}(u) = \text{budget}(u) - \sum_{t \in \text{today}} \text{tokens\_used}(u, t)
```

### Markdown Rendering

The model's output is plain text with markdown formatting — headers, bold, italic, code blocks, lists, tables, and potentially LaTeX math. The renderer must handle this in real time as tokens stream in, which creates a unique challenge: the markdown is **incomplete** during streaming.

For example, when the model has output `` ```python\ndef hello( ``, the renderer must recognize that a code block has started (and apply syntax highlighting) even though the block isn't closed yet. This requires an **incremental parser** that maintains state across token arrivals:

- Track open blocks (code blocks, lists, tables, blockquotes)
- Apply formatting to complete elements
- Buffer incomplete elements until they can be parsed
- Handle edge cases like nested formatting (`**bold _and italic_**`)

The rendering pipeline: raw tokens → markdown parser → AST → HTML generator → DOM update. The DOM update uses a diff algorithm to minimize reflows — only the changed portion of the output is re-rendered, not the entire message.

```mermaid
gantt
    title Message Lifecycle (from send to fully rendered)
    dateFormat X
    axisFormat %s ms

    section Client
        User types message          :0, 500
        Send to server              :500, 510
        Receive first token         :510, 600
        Incremental rendering       :600, 5000
        Final render + syntax HL    :5000, 5200

    section Server
        Authenticate request        :510, 520
        Load conversation           :520, 540
        Optimize context window     :540, 580
        Send to LLM                 :580, 600
        Stream tokens to client     :600, 5000
        Save response               :5000, 5050

    section LLM
        Process prompt              :600, 800
        Generate tokens             :800, 5000
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Streaming** | SSE (Server-Sent Events) | WebSockets, HTTP long polling, gRPC streaming | SSE is simple, HTTP-native, and auto-reconnects; WebSockets are bidirectional but more complex; long polling has higher latency; gRPC streaming is efficient but requires HTTP/2 and special client support |
| **Context management** | Sliding window with pinned messages + summarization | Simple truncation, RAG over conversation, infinite context (Gemini 1M) | Sliding window is predictable and fast; truncation loses context; RAG is powerful but adds latency; infinite context avoids the problem but is expensive and not universally available |
| **Rendering** | Incremental markdown parser with streaming | Full re-render on each token, virtual DOM diffing, canvas-based rendering | Incremental parsing is efficient but complex; full re-render is simple but causes flicker; virtual DOM diffing is a good middle ground; canvas rendering is fast but loses text selectability |
| **Conversation storage** | Server-side database with user accounts | Client-side localStorage, hybrid (local + sync), no persistence | Server-side enables cross-device access; client-side is simpler and more private; hybrid gives both but adds sync complexity; no persistence is simplest but loses history |
| **Auth** | JWT sessions with encrypted API key storage | OAuth2 with provider, API key passthrough, anonymous access | JWT is self-contained and fast; OAuth2 delegates auth but adds complexity; passthrough is simple but exposes keys in transit; anonymous access is easiest but can't persist conversations or enforce limits |

### Key References

- OpenAI, "Chat Completions API — Streaming" — [platform.openai.com](https://platform.openai.com/docs/api-reference/chat/create)
- Anthropic, "Messages API — Streaming" — [docs.anthropic.com](https://docs.anthropic.com/en/api/messages-streaming)
- WHATWG, "Server-Sent Events" — [html.spec.whatwg.org](https://html.spec.whatwg.org/multipage/server-sent-events.html)
- Gruber, "Markdown: Syntax" — [daringfireball.net](https://daringfireball.net/projects/markdown/syntax)
- Chase, "LangChain: Building Applications with LLMs" — [langchain.com](https://www.langchain.com/)

## Real-World Applications

AI chat interfaces are the primary way humans interact with large language models. Behind every conversational AI product — customer support bots, coding assistants, knowledge bases, tutoring systems — is a chat interface that handles streaming, context management, and rendering. The quality of this interface directly determines whether users perceive the AI as fast and helpful or slow and frustrating.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Customer support** | AI-powered chat agents that handle tier-1 support queries, escalating to humans when confidence is low, with full conversation history for context | Resolves 40-60% of support tickets without human intervention; streaming responses keep users engaged instead of waiting for complete answers |
| **Internal knowledge assistants** | Enterprise chatbots connected to internal documentation, Confluence, Slack history, and code repositories, answering employee questions with source citations | Reduces time-to-answer for internal questions from hours (searching docs, asking colleagues) to seconds; context window management ensures relevant documents are included |
| **Coding tools** | AI pair programming interfaces that understand code context, generate completions, explain errors, and render code with syntax highlighting in real time | Streaming code generation with live syntax highlighting lets developers see and evaluate code as it's written; conversation branching enables exploring multiple implementation approaches |
| **Education** | Tutoring interfaces that adapt explanations to student level, render mathematical notation (LaTeX), and maintain conversation context across learning sessions | Markdown rendering with LaTeX support enables rich mathematical explanations; conversation persistence lets students resume where they left off across sessions |
| **Healthcare triage** | Symptom assessment chatbots that gather patient information through structured conversation, with authentication and audit logging for HIPAA compliance | Secure session management and encrypted storage satisfy healthcare compliance requirements; context window optimization ensures complete symptom history is available for assessment |

## Project Structure

```
ai-chat-interface/
├── src/
│   ├── __init__.py
│   ├── streaming/
│   │   ├── __init__.py
│   │   ├── sse.py                 # SSE connection management: event formatting, keep-alive, reconnection
│   │   ├── token_buffer.py        # Token buffering: batch tokens for efficient delivery
│   │   └── backpressure.py        # Backpressure handling: flow control when client is slow
│   ├── conversation/
│   │   ├── __init__.py
│   │   ├── manager.py             # Conversation CRUD: create, list, branch, archive
│   │   ├── context_window.py      # Context window optimizer: truncation, pinning, summarization
│   │   └── tokenizer.py           # Token counting: accurate budget tracking per message
│   ├── auth/
│   │   ├── __init__.py
│   │   ├── session.py             # Session management: JWT issuance, validation, refresh
│   │   ├── api_keys.py            # Encrypted API key storage and retrieval
│   │   └── rate_limit.py          # Per-user token budget tracking and enforcement
│   └── rendering/
│       ├── __init__.py
│       ├── markdown.py            # Incremental markdown parser: handles partial/streaming input
│       ├── syntax.py              # Code block syntax highlighting for 20+ languages
│       └── latex.py               # LaTeX math rendering: inline and block equations
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Start the chat server with SSE streaming
python -m src.streaming.sse --port 8080 --model gpt-4

# Manage conversations (create, list, branch)
python -m src.conversation.manager --create --title "New Chat"
python -m src.conversation.manager --list

# Test context window optimization strategies
python -m src.conversation.context_window --strategy summarize --max-tokens 4096 --conversation conv_001

# Render markdown with syntax highlighting (demo mode)
python -m src.rendering.markdown --input "# Hello\n\`\`\`python\nprint('world')\n\`\`\`"

# Token counting and budget tracking
python -m src.conversation.tokenizer --model gpt-4 --text "How many tokens is this?"
```

## Implementation Details

### What makes this non-trivial

- **Incremental markdown parsing during streaming**: The renderer must handle markdown that arrives token by token. A code fence (`` ``` ``) might arrive as three separate backtick tokens across different SSE events. The parser maintains a state machine that tracks open blocks, pending formatting markers, and incomplete elements, re-evaluating the parse tree as each new token arrives without re-parsing the entire message.
- **Context window optimization with token-accurate budgeting**: Different tokenizers produce different token counts for the same text (GPT-4 uses cl100k_base, Claude uses its own tokenizer). The implementation uses the exact tokenizer for the target model to compute accurate token counts, then solves a knapsack-like optimization to select messages that maximize relevance within the budget. The reserved output budget must account for the model's maximum response length.
- **SSE reconnection with no message loss**: If the SSE connection drops mid-stream (network glitch, load balancer timeout), the client must reconnect and resume from where it left off. The implementation assigns monotonically increasing IDs to each SSE event and stores recent events in a server-side buffer. On reconnection, the client sends its `Last-Event-ID` header, and the server replays missed events before resuming the live stream.
- **Conversation branching with tree-structured history**: When a user edits a previous message, the conversation forks. The implementation stores conversations as a tree (not a flat list), where each node is a message and edges represent the conversation flow. The active path is the sequence of messages currently displayed. Switching branches, comparing branches, and merging branches are all supported operations.
- **Encrypted API key storage with per-request decryption**: User API keys for LLM providers are encrypted at rest using AES-256-GCM with a server-managed encryption key. Keys are decrypted only in memory for the duration of an API call and never logged or stored in plaintext. The implementation uses a key derivation function (PBKDF2) to derive the encryption key from a master secret, supporting key rotation without re-encrypting all stored keys.
