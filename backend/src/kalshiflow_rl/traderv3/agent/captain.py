"""Captain - LLM trading agent with fixed-interval cycle loop.

Key Responsibilities:
- Run the main agent cycle loop (sync -> context -> invoke -> journal -> broadcast)
- Manage agent lifecycle (start, stop, pause, resume)
- Wire ToolContext and create_react_agent at startup
- Handle timeouts and errors gracefully

Architecture Position:
- Created and managed by the coordinator
- Consumes MarketState, PortfolioState, DecisionJournal, LearningStore
- Uses langgraph create_react_agent (no deepagents dependency)

Design Principles:
- Each cycle gets fresh messages (system prompt + context) — no history accumulation
- Fixed 60s interval with configurable cycle_interval
- 120s timeout per agent invocation
- Errors are logged and cycle continues
"""

import asyncio
import logging
import time
import uuid
from typing import Any, Callable, Coroutine, Dict, List, Optional, TYPE_CHECKING

from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

from .prompts import SYSTEM_PROMPT, format_context
from .tools import get_all_tools, set_context, ToolContext, _ctx as _tools_ctx

if TYPE_CHECKING:
    from ..memory.decisions import DecisionJournal
    from ..memory.learnings import LearningStore

logger = logging.getLogger("kalshiflow_rl.traderv3.agent.captain")


class Captain:
    """LLM trading agent with fixed-interval cycle loop.

    Each cycle:
    1. Sync portfolio state from API
    2. Build context (markets + portfolio + decisions + performance)
    3. Invoke LLM agent with tools
    4. Journal any decisions made
    5. Broadcast state to frontend
    6. Sleep until next cycle
    """

    def __init__(
        self,
        config: Any,
        trading_gateway: Any,
        data_gateway: Any,
        markets: Any,
        portfolio: Any,
        decisions: Any,
        learnings: Any,
        broadcast: Optional[Callable[..., Coroutine]] = None,
    ):
        self._config = config
        self._trading_gw = trading_gateway
        self._data_gw = data_gateway
        self._markets = markets
        self._portfolio = portfolio
        self._decisions = decisions
        self._learnings = learnings
        self._broadcast = broadcast

        self._cycle = 0
        self._running = False
        self._paused = False
        self._task: Optional[asyncio.Task] = None
        self._agent = None
        self._last_cycle_time: Optional[float] = None
        self._last_cycle_duration: Optional[float] = None
        self._errors: List[str] = []

    async def start(self) -> None:
        """Initialize agent and start the cycle loop."""
        # Create LLM
        model = ChatAnthropic(
            model=self._config.model,
            api_key=self._config.anthropic_api_key,
            max_tokens=4096,
        )

        # Create react agent
        tools = get_all_tools()
        self._agent = create_react_agent(model, tools)

        # Set tool context
        ctx = ToolContext(
            gateway=self._trading_gw,
            data_gateway=self._data_gw,
            markets=self._markets,
            portfolio=self._portfolio,
            decisions=self._decisions,
            learnings=self._learnings,
            tavily_api_key=getattr(self._config, "tavily_api_key", ""),
            broadcast=self._broadcast,
        )
        set_context(ctx)

        # Start loop
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("Captain started")

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Captain stopped")

    def pause(self) -> None:
        """Pause the agent cycle loop."""
        self._paused = True
        logger.info("Captain paused")

    def resume(self) -> None:
        """Resume the agent cycle loop."""
        self._paused = False
        logger.info("Captain resumed")

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def cycle(self) -> int:
        return self._cycle

    def get_status(self) -> Dict[str, Any]:
        """Get agent status for health/status endpoints."""
        return {
            "running": self._running,
            "paused": self._paused,
            "cycle": self._cycle,
            "last_cycle_time": self._last_cycle_time,
            "last_cycle_duration": self._last_cycle_duration,
            "recent_errors": self._errors[-5:],
        }

    async def _loop(self) -> None:
        """Main cycle loop: sync -> context -> invoke -> journal -> broadcast -> sleep."""
        while self._running:
            try:
                if self._paused:
                    await asyncio.sleep(5)
                    continue

                self._cycle += 1
                cycle_start = time.time()
                tool_calls = []

                # Update tool context cycle number
                from .tools import get_context

                ctx = get_context()
                if ctx:
                    ctx.cycle = self._cycle

                logger.info(f"[CYCLE {self._cycle}] Starting")

                # Broadcast cycle start
                if self._broadcast:
                    await self._broadcast(
                        "agent_cycle",
                        {
                            "phase": "start",
                            "cycle": self._cycle,
                        },
                    )

                # Step 1: Sync portfolio
                try:
                    await self._portfolio.sync()
                except Exception as e:
                    logger.error(
                        f"[CYCLE {self._cycle}] Portfolio sync failed: {e}"
                    )
                    self._errors.append(f"cycle {self._cycle}: sync failed: {e}")

                # Step 2: Backfill decision outcomes
                try:
                    await self._decisions.backfill_outcomes(self._portfolio)
                except Exception as e:
                    logger.warning(
                        f"[CYCLE {self._cycle}] Outcome backfill failed: {e}"
                    )

                # Step 3: Build context
                portfolio_summary = self._portfolio.get_summary()
                markets_summary = self._markets.get_summary()
                recent_decisions = self._decisions.recent(10)
                performance = self._decisions.performance_stats()
                include_reflection = self._cycle % 10 == 0

                context = format_context(
                    cycle=self._cycle,
                    portfolio=portfolio_summary,
                    markets=markets_summary,
                    recent_decisions=recent_decisions,
                    performance=performance,
                    include_reflection=include_reflection,
                )

                # Step 4: Invoke agent
                try:
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": context},
                    ]

                    result = await asyncio.wait_for(
                        self._agent.ainvoke(
                            {"messages": messages},
                            config={
                                "configurable": {"thread_id": str(uuid.uuid4())}
                            },
                        ),
                        timeout=120,  # 2 min max per cycle
                    )

                    # Extract tool calls from result for logging
                    for msg in result.get("messages", []):
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            tool_calls.extend(msg.tool_calls)

                    logger.info(
                        f"[CYCLE {self._cycle}] Complete: "
                        f"{len(tool_calls)} tool calls"
                    )

                    # Broadcast tool calls to frontend
                    if self._broadcast:
                        for tc in tool_calls:
                            await self._broadcast(
                                "agent_action",
                                {
                                    "cycle": self._cycle,
                                    "tool": tc.get("name", ""),
                                    "args": tc.get("args", {}),
                                },
                            )

                except asyncio.TimeoutError:
                    logger.error(
                        f"[CYCLE {self._cycle}] Agent timeout (>120s)"
                    )
                    self._errors.append(f"cycle {self._cycle}: timeout")
                except Exception as e:
                    logger.error(f"[CYCLE {self._cycle}] Agent error: {e}")
                    self._errors.append(f"cycle {self._cycle}: {e}")

                # Step 5: Broadcast cycle complete
                cycle_duration = time.time() - cycle_start
                self._last_cycle_time = time.time()
                self._last_cycle_duration = cycle_duration

                if self._broadcast:
                    await self._broadcast(
                        "agent_cycle",
                        {
                            "phase": "complete",
                            "cycle": self._cycle,
                            "duration": round(cycle_duration, 1),
                            "tool_calls": len(tool_calls),
                        },
                    )

                logger.info(
                    f"[CYCLE {self._cycle}] Done in {cycle_duration:.1f}s"
                )

                # Sleep until next cycle
                cycle_interval = getattr(self._config, "cycle_interval", 60)
                sleep_time = max(0, cycle_interval - cycle_duration)
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    f"[CYCLE {self._cycle}] Unexpected error: {e}",
                    exc_info=True,
                )
                self._errors.append(
                    f"cycle {self._cycle}: unexpected: {e}"
                )
                await asyncio.sleep(10)  # backoff on unexpected errors
