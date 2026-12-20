# a2a-poc

# A2A agents with Claude: JSON-RPC vs REST vs gRPC

Two AI agents that talk to each other over the [A2A protocol](https://a2a-protocol.org), plus tools to time the three A2A transports.

- **AI Engineer** (`engineer_agent.py`) answers questions on ML, LLMs, RAG and software architecture.
- **Finance Analyst** (`finance_agent.py`) answers questions on asset management, bonds and risk.

Each agent has its own Claude model. When a question goes outside its field, its model calls the other agent as a tool over A2A, then combines the answer with its own. Each agent serves all three A2A transports at once:

| Transport | Engineer | Finance |
|---|---|---|
| JSON-RPC | `http://127.0.0.1:9201/a2a/jsonrpc` | `http://127.0.0.1:9101/a2a/jsonrpc` |
| HTTP+JSON (REST) | `http://127.0.0.1:9201/a2a/rest` | `http://127.0.0.1:9101/a2a/rest` |
| gRPC | `127.0.0.1:50201` | `127.0.0.1:50101` |

Agent cards are served at `/.well-known/agent-card.json` on each HTTP port.

## Setup

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

The agents call Claude through the Anthropic API. To give them access, either:

- sign in once with `ant auth login` (Anthropic's CLI) and leave `ANTHROPIC_API_KEY` blank, or
- set `ANTHROPIC_API_KEY` in `.env` to a key from [platform.claude.com](https://platform.claude.com).

`LLM_MODEL` defaults to `claude-sonnet-5`. Settings already in your shell override `.env`.

## Run

Start each agent in its own terminal:

```bash
python finance_agent.py
python engineer_agent.py
```

## Try it

Ask a question that needs both agents:

```bash
python engineer_agent.py ask "How should we model yield-curve risk in a RAG app?" --transport GRPC
```

The Engineer's terminal logs the call to the Finance agent:

```
Asking peer over JSONRPC: <the sub-question Claude wrote>
Peer replied over JSONRPC: round trip 2140.3 ms = peer work 2135.1 ms + transport 5.2 ms
```

`--transport` sets how you reach the Engineer. `A2A_TRANSPORT` in `.env` sets how the agents reach each other. A request that came from the other agent never calls back, so agents can't loop.

## Benchmark the transports

These commands skip the LLM unless you pass `--with-llm`, so they use no tokens.

```bash
# You -> Engineer: latency percentiles and throughput per transport
python engineer_agent.py bench --n 300 --size 1000 --concurrency 1

# Engineer -> Finance (needs both agents running): average per transport
python engineer_agent.py compare --parallel 1 --rounds 10

# The same with real LLM turns on the Finance agent (uses tokens)
python engineer_agent.py compare --parallel 1 --rounds 10 --with-llm --question "In one sentence, what is duration risk?"
```

`compare` reports **avg transport ms**: the round trip minus the time the other agent spent working, which is the cost of the transport alone. For long `--with-llm` runs, raise `A2A_TIMEOUT_S`, because the whole comparison runs inside one request.

### What to expect

- **Short text messages, one at a time:** the three transports are within a few milliseconds of each other. Next to an LLM turn of a second or more, the transport doesn't matter.
- **Large payloads:** gRPC is clearly faster. The Python A2A SDK stores messages as protobuf, so the JSON transports convert every message to and from JSON, and protobuf's Python JSON conversion is slow on big messages. Binary data such as images also grows by a third in JSON, because it's sent as base64.
- **Many calls at once:** gRPC does better, because HTTP/2 carries all the calls over one connection.

Try `bench --size 200000` or `--concurrency 50` to see the difference on your machine.

## Files

| File | Purpose |
|---|---|
| `engineer_agent.py`, `finance_agent.py` | The two agents. They're identical apart from the opening docstring and the configuration block (name, prompt, ports, peer). |
| `requirements.txt` | Python dependencies |
| `.env.example` | Settings template. Copy it to `.env`, and never commit `.env`. |
| `.gitignore` | Keeps `.env`, `.venv/` and Python caches out of git |
