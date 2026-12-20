"""
AI Engineer agent: an A2A service with its own LLM.

When a question needs finance knowledge, its LLM can call the
peer agent (finance_agent.py) over A2A. Every agent serves all three
A2A transports at once:
  - JSON-RPC   http://127.0.0.1:<HTTP_PORT>/a2a/jsonrpc   (JSON)
  - HTTP+JSON  http://127.0.0.1:<HTTP_PORT>/a2a/rest      (JSON, REST style)
  - gRPC       127.0.0.1:<GRPC_PORT>                      (protobuf, HTTP/2)

Setup
  pip install -r requirements.txt
  Settings are read from .env next to this file (shell variables take precedence)
  LLM: Claude through the Anthropic API (Messages API)
    ANTHROPIC_API_KEY   key from platform.claude.com, or skip it and sign in
                        once with `ant auth login`
    LLM_MODEL           model ID, e.g. claude-sonnet-5
  A2A_TRANSPORT   transport used to call the peer: JSONRPC | HTTP+JSON | GRPC

Run (two terminals, one per agent)
  python finance_agent.py
  python engineer_agent.py

Use
  python engineer_agent.py ask "How should we model yield-curve risk in a RAG app?" --transport GRPC
  python engineer_agent.py bench --n 300 --size 1000 --concurrency 1
  python engineer_agent.py compare --parallel 10 --rounds 10 [--with-llm]
      The running agent calls its peer over each transport: --rounds batches of
      --parallel simultaneous calls, then reports the average time per transport.
"""

import argparse
import asyncio
import logging
import os
import statistics
import time
import uuid
from pathlib import Path

import grpc
import httpx
import uvicorn
from dotenv import load_dotenv
from google.protobuf.json_format import MessageToDict
from anthropic import AsyncAnthropic
from starlette.applications import Starlette

from a2a.client import (
    A2ACardResolver,
    Client,
    ClientCallContext,
    ClientConfig,
    create_client,
)
from a2a.helpers import get_message_text
from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler, GrpcHandler
from a2a.server.routes import (
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Message,
    Part,
    Role,
    SendMessageRequest,
    a2a_pb2_grpc,
)

# Load .env from this file's folder, whatever the working directory; shell variables win
load_dotenv(Path(__file__).with_name(".env"))

# ---------------------------------------------------------------------------
# Agent configuration: the only section that differs between the two files
# ---------------------------------------------------------------------------
AGENT_NAME = "AI Engineer"
AGENT_DESCRIPTION = "Answers questions on machine learning, LLMs, RAG and software architecture."
SYSTEM_PROMPT = (
    "You are a senior AI engineer specialising in machine learning, LLMs, RAG "
    "pipelines, agents and production software architecture. Answer concisely. "
    "If part of a question needs finance, asset management, bond or portfolio "
    "risk expertise, use the ask_peer_agent tool to consult the Finance "
    "Analyst agent, then combine its answer with your own."
)
HTTP_PORT = 9201
GRPC_PORT = 50201
PEER_URL = "http://127.0.0.1:9101"
PEER_TOOL_DESCRIPTION = (
    "Ask the Finance Analyst agent a question about asset management, "
    "portfolios, bonds, yield curves or risk."
)
# ---------------------------------------------------------------------------

HOST = "127.0.0.1"
TRANSPORTS = ["JSONRPC", "HTTP+JSON", "GRPC"]
PEER_TRANSPORT = os.getenv("A2A_TRANSPORT", "JSONRPC")
MAX_TOOL_ROUNDS = 3
# The SDK's HTTP client times out after 5 s by default, too short for an LLM reply
A2A_TIMEOUT_S = float(os.getenv("A2A_TIMEOUT_S", "300"))

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "16000"))

PEER_TOOL = {
    "name": "ask_peer_agent",
    "description": PEER_TOOL_DESCRIPTION,
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "A self-contained question for the other agent.",
            }
        },
        "required": ["question"],
    },
}

_llm: AsyncAnthropic | None = None


def get_llm() -> AsyncAnthropic:
    """Created on first use, so ask/bench/compare run without LLM credentials.

    Reads ANTHROPIC_API_KEY from the environment or .env, or else a profile
    saved by `ant auth login`.
    """
    global _llm
    if _llm is None:
        # A blank ANTHROPIC_API_KEY= line in .env would hide an `ant auth login` profile
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            os.environ.pop("ANTHROPIC_API_KEY", None)
        _llm = AsyncAnthropic()
    return _llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
for noisy in ("httpx", "httpx2", "a2a.client.card_resolver"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger(AGENT_NAME)


# ---------------------------------------------------------------------------
# A2A client side: calling another agent
# ---------------------------------------------------------------------------
_cards: dict[str, AgentCard] = {}
_clients: dict[tuple[str, str], Client] = {}


async def get_client(base_url: str, transport: str) -> Client:
    """One client per (agent, transport), reused so connections stay open."""
    key = (base_url, transport)
    if key not in _clients:
        if base_url not in _cards:
            async with httpx.AsyncClient() as http:
                _cards[base_url] = await A2ACardResolver(http, base_url).get_agent_card()
        config = ClientConfig(
            streaming=False,
            supported_protocol_bindings=[transport],
            use_client_preference=True,
            grpc_channel_factory=grpc.aio.insecure_channel,
        )
        _clients[key] = await create_client(_cards[base_url], client_config=config)
    return _clients[key]


async def send_a2a(
    base_url: str, text: str, transport: str, metadata: dict | None = None
) -> tuple[str, dict, float]:
    """Send one message over A2A. Returns (reply text, reply metadata, round trip ms)."""
    client = await get_client(base_url, transport)
    message = Message(
        role=Role.ROLE_USER,
        message_id=str(uuid.uuid4()),
        parts=[Part(text=text)],
        metadata=metadata or {},
    )
    start = time.perf_counter()
    reply_text, reply_meta = "", {}
    call_context = ClientCallContext(timeout=A2A_TIMEOUT_S)
    async for event in client.send_message(SendMessageRequest(message=message), context=call_context):
        if event.HasField("message"):
            reply_text = get_message_text(event.message)
            reply_meta = MessageToDict(event.message.metadata)
            break
        if event.HasField("task") and event.task.status.HasField("message"):
            reply_text = get_message_text(event.task.status.message)
            break
    return reply_text, reply_meta, (time.perf_counter() - start) * 1000


async def close_clients() -> None:
    for client in _clients.values():
        await client.close()
    _clients.clear()


# ---------------------------------------------------------------------------
# A2A server side: this agent's own logic
# ---------------------------------------------------------------------------
class LLMAgentExecutor(AgentExecutor):
    """Answers with its LLM and can consult the peer agent as a tool."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        start = time.perf_counter()
        meta = MessageToDict(context.message.metadata) if context.message else {}
        question = context.get_user_input()

        if meta.get("mode") == "ping":
            # Benchmark path: echo straight back, no LLM, so only transport cost is timed
            answer, timings = question, {}
        elif meta.get("mode") == "compare":
            # This agent calls its peer over all three transports and reports the averages
            answer = await compare_transports(
                parallel=int(meta.get("parallel", 10)),
                rounds=int(meta.get("rounds", 10)),
                with_llm=bool(meta.get("with_llm", False)),
                question=question,
            )
            timings = {}
        else:
            # A request from the peer must not call the peer again (prevents ping-pong loops)
            allow_peer = not meta.get("from_peer", False)
            try:
                answer, timings = await self.run_llm(question, allow_peer)
            except Exception as exc:  # report the failure instead of leaving the caller hanging
                log.exception("LLM call failed")
                answer, timings = f"{AGENT_NAME} failed: {exc}", {}

        timings["server_ms"] = round((time.perf_counter() - start) * 1000, 2)
        await event_queue.enqueue_event(
            Message(
                role=Role.ROLE_AGENT,
                message_id=str(uuid.uuid4()),
                context_id=context.context_id,
                parts=[Part(text=answer)],
                metadata=timings,
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        pass  # replies are short, so cancellation isn't supported

    async def run_llm(self, question: str, allow_peer: bool) -> tuple[str, dict]:
        messages: list[dict] = [{"role": "user", "content": question}]
        llm_ms, peer_calls = 0.0, 0

        for round_no in range(MAX_TOOL_ROUNDS + 1):
            kwargs: dict = {
                "model": LLM_MODEL,
                "max_tokens": LLM_MAX_TOKENS,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            }
            if allow_peer:
                kwargs["tools"] = [PEER_TOOL]
                if round_no == MAX_TOOL_ROUNDS:
                    # Last round: the history holds tool calls, so the tool stays
                    # defined, but the model must now write its final answer
                    kwargs["tool_choice"] = {"type": "none"}
            t = time.perf_counter()
            response = await get_llm().messages.create(**kwargs)
            llm_ms += (time.perf_counter() - t) * 1000
            timings = {"llm_ms": round(llm_ms, 1), "peer_calls": peer_calls}

            if response.stop_reason == "refusal":
                return f"{AGENT_NAME} declined to answer this request.", timings
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                text = "".join(block.text for block in response.content if block.type == "text")
                return text, timings

            # Send the assistant turn back unchanged (thinking and tool_use blocks included)
            messages.append({"role": "assistant", "content": response.content})
            # Several tool calls in one turn go to the peer in parallel,
            # and all their results return together in one user message
            peer_results = await asyncio.gather(*(self.ask_peer(block.input) for block in tool_uses))
            peer_calls += len(tool_uses)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": block.id, "content": answer, "is_error": failed}
                    for block, (answer, failed) in zip(tool_uses, peer_results)
                ],
            })

        return "No final answer after the maximum number of tool rounds.", {"llm_ms": round(llm_ms, 1)}

    async def ask_peer(self, tool_input: dict) -> tuple[str, bool]:
        """Returns (answer, failed)."""
        peer_question = str((tool_input or {}).get("question", ""))
        log.info("Asking peer over %s: %s", PEER_TRANSPORT, peer_question)
        try:
            peer_answer, peer_meta, round_trip = await send_a2a(
                PEER_URL, peer_question, PEER_TRANSPORT, {"from_peer": True}
            )
        except Exception as exc:
            log.warning("Peer call failed: %r", exc)
            return f"The peer agent is unavailable: {exc!r}", True
        peer_work = float(peer_meta.get("server_ms", 0))
        log.info(
            "Peer replied over %s: round trip %.1f ms = peer work %.1f ms + transport %.1f ms",
            PEER_TRANSPORT, round_trip, peer_work, round_trip - peer_work,
        )
        return peer_answer, False


async def compare_transports(parallel: int, rounds: int, with_llm: bool, question: str) -> str:
    """Call the peer over each transport: `rounds` batches of `parallel` simultaneous calls."""
    # Ping skips the peer's LLM; with_llm sends a real question (one peer LLM call per request)
    metadata = {"from_peer": True} if with_llm else {"mode": "ping"}
    question = question or "Give a one-sentence summary of your expertise."
    total = parallel * rounds
    lines = [
        f"{AGENT_NAME} -> peer: {rounds} rounds x {parallel} parallel calls = {total} calls per transport "
        f"({'with peer LLM' if with_llm else 'ping, no LLM'})",
        "",
        f"{'transport':<10} {'avg ms':>9} {'avg transport ms':>17} {'p95 ms':>9} {'total s':>8} {'errors':>7}",
    ]
    for transport in TRANSPORTS:
        # Warm-up: one parallel batch opens all the connections, so their setup isn't timed
        await asyncio.gather(
            *(send_a2a(PEER_URL, "warm-up", transport, {"mode": "ping"}) for _ in range(parallel))
        )
        round_trips, overheads, errors = [], [], 0
        start = time.perf_counter()
        for _ in range(rounds):
            results = await asyncio.gather(
                *(send_a2a(PEER_URL, question, transport, metadata) for _ in range(parallel)),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    errors += 1
                    log.warning("%s call failed: %r", transport, result)
                    continue
                _, peer_meta, round_trip = result
                round_trips.append(round_trip)
                overheads.append(round_trip - float(peer_meta.get("server_ms", 0)))
        total_s = time.perf_counter() - start
        if not round_trips:
            lines.append(f"{transport:<10} {'all calls failed':>36} {total_s:>17.2f} {errors:>7}")
            continue
        round_trips.sort()
        p95 = round_trips[min(len(round_trips) - 1, int(0.95 * len(round_trips)))]
        lines.append(
            f"{transport:<10} {statistics.mean(round_trips):>9.1f} {statistics.mean(overheads):>17.1f} "
            f"{p95:>9.1f} {total_s:>8.2f} {errors:>7}"
        )
    lines += ["", "avg ms = full round trip; avg transport ms = round trip minus the peer's own work time"]
    report = "\n".join(lines)
    log.info("Transport comparison\n%s", report)
    return report


def build_agent_card() -> AgentCard:
    return AgentCard(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=[
            AgentSkill(
                id=AGENT_NAME.lower().replace(" ", "_"),
                name=AGENT_NAME,
                description=AGENT_DESCRIPTION,
                tags=["llm", "a2a-demo"],
            )
        ],
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", protocol_version="1.0",
                           url=f"http://{HOST}:{HTTP_PORT}/a2a/jsonrpc"),
            AgentInterface(protocol_binding="HTTP+JSON", protocol_version="1.0",
                           url=f"http://{HOST}:{HTTP_PORT}/a2a/rest"),
            AgentInterface(protocol_binding="GRPC", protocol_version="1.0",
                           url=f"{HOST}:{GRPC_PORT}"),
        ],
    )


async def serve() -> None:
    card = build_agent_card()
    handler = DefaultRequestHandler(
        agent_executor=LLMAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )

    # JSON-RPC and REST share one HTTP server; the agent card is at /.well-known/agent-card.json
    app = Starlette(routes=[
        *create_agent_card_routes(agent_card=card),
        *create_jsonrpc_routes(request_handler=handler, rpc_url="/a2a/jsonrpc"),
        *create_rest_routes(request_handler=handler, path_prefix="/a2a/rest"),
    ])

    # gRPC runs on its own port
    grpc_server = grpc.aio.server()
    grpc_server.add_insecure_port(f"{HOST}:{GRPC_PORT}")
    a2a_pb2_grpc.add_A2AServiceServicer_to_server(GrpcHandler(handler), grpc_server)
    await grpc_server.start()

    log.info("Serving on http://%s:%s (JSON-RPC, HTTP+JSON) and %s:%s (gRPC)",
             HOST, HTTP_PORT, HOST, GRPC_PORT)
    log.info("Peer calls go to %s over %s", PEER_URL, PEER_TRANSPORT)
    log.info("LLM: %s via the Anthropic API", LLM_MODEL)
    try:
        await uvicorn.Server(uvicorn.Config(app, host=HOST, port=HTTP_PORT, log_level="warning")).serve()
    finally:
        await close_clients()
        await grpc_server.stop(grace=1)


# ---------------------------------------------------------------------------
# Command line: ask this agent a question, or benchmark the three transports
# ---------------------------------------------------------------------------
async def cmd_ask(question: str, transport: str) -> None:
    base_url = f"http://{HOST}:{HTTP_PORT}"
    try:
        answer, meta, round_trip = await send_a2a(base_url, question, transport)
    finally:
        await close_clients()
    print(f"\n{answer}\n")
    print(f"[{transport}] round trip {round_trip:.0f} ms | agent work {meta.get('server_ms', '?')} ms "
          f"| LLM {meta.get('llm_ms', '?')} ms | peer calls {int(meta.get('peer_calls', 0))}")


async def cmd_bench(n: int, size: int, concurrency: int, warmup: int = 20) -> None:
    """Ping this agent over each transport. The ping skips the LLM, so it times A2A itself."""
    base_url = f"http://{HOST}:{HTTP_PORT}"
    payload = "x" * size
    per_worker = max(1, n // concurrency)
    print(f"\n{per_worker * concurrency} requests per transport, {size}-byte payload, "
          f"concurrency {concurrency}, {warmup} warm-up requests\n")
    print(f"{'transport':<10} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'max ms':>8} {'req/s':>8}")
    try:
        for transport in TRANSPORTS:
            for _ in range(warmup):
                await send_a2a(base_url, payload, transport, {"mode": "ping"})
            latencies: list[float] = []

            async def worker() -> None:
                for _ in range(per_worker):
                    _, _, ms = await send_a2a(base_url, payload, transport, {"mode": "ping"})
                    latencies.append(ms)

            start = time.perf_counter()
            await asyncio.gather(*(worker() for _ in range(concurrency)))
            wall = time.perf_counter() - start
            latencies.sort()

            def pct(q: float) -> float:
                return latencies[min(len(latencies) - 1, int(q * len(latencies)))]

            print(f"{transport:<10} {pct(0.50):>8.2f} {pct(0.95):>8.2f} {pct(0.99):>8.2f} "
                  f"{latencies[-1]:>8.2f} {len(latencies) / wall:>8.0f}")
    finally:
        await close_clients()


async def cmd_compare(parallel: int, rounds: int, with_llm: bool, question: str) -> None:
    """Ask the running agent to benchmark its own calls to the peer."""
    base_url = f"http://{HOST}:{HTTP_PORT}"
    metadata = {"mode": "compare", "parallel": parallel, "rounds": rounds, "with_llm": with_llm}
    try:
        report, _, _ = await send_a2a(base_url, question, "JSONRPC", metadata)
    finally:
        await close_clients()
    print(f"\n{report}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{AGENT_NAME} A2A agent")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("serve", help="start the agent (default)")
    ask = sub.add_parser("ask", help="send a question to this running agent")
    ask.add_argument("question")
    ask.add_argument("--transport", default="JSONRPC", choices=TRANSPORTS)
    bench = sub.add_parser("bench", help="time the three transports without the LLM")
    bench.add_argument("--n", type=int, default=300, help="requests per transport")
    bench.add_argument("--size", type=int, default=100, help="payload size in bytes")
    bench.add_argument("--concurrency", type=int, default=1)
    compare = sub.add_parser("compare", help="time agent-to-agent calls over all three transports")
    compare.add_argument("--parallel", type=int, default=10, help="simultaneous calls per round")
    compare.add_argument("--rounds", type=int, default=10)
    compare.add_argument("--with-llm", action="store_true",
                         help="send real questions so the peer runs its LLM (costs tokens)")
    compare.add_argument("--question", default="", help="question used with --with-llm")
    args = parser.parse_args()

    if args.command == "ask":
        asyncio.run(cmd_ask(args.question, args.transport))
    elif args.command == "compare":
        asyncio.run(cmd_compare(args.parallel, args.rounds, args.with_llm, args.question))
    elif args.command == "bench":
        asyncio.run(cmd_bench(args.n, args.size, args.concurrency))
    else:
        asyncio.run(serve())


if __name__ == "__main__":
    main()
