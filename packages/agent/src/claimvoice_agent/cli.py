"""Terminal REPL for talking to the agent in text (PLAN.md Phase 1 exit).

This is the same brain the voice pipeline will drive in Phase 5 and the same
one the harness drives in Phase 3 — only the transport differs. Anything you
can reproduce here reproduces there.

    make repl                    # talk to the agent
    make repl ARGS=--show-state  # with the state machine's view each turn
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from claimvoice_agent.brain.agent import FnolAgent, TurnResult
from claimvoice_agent.providers import get_llm
from claimvoice_agent.tools.claims_client import ClaimsClient
from claimvoice_shared.settings import get_settings

console = Console()


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _render_turn(result: TurnResult, *, show_state: bool, agent: FnolAgent) -> None:
    for call in result.tool_calls:
        status = "[red]error[/red]" if call.error else "[green]ok[/green]"
        console.print(f"  [dim]⚙ {call.name}[/dim] {status} [dim]{call.arguments}[/dim]")
        if call.error:
            console.print(f"    [red]{call.error}[/red]")

    if result.guardrail_actions:
        actions = ", ".join(a.value for a in result.guardrail_actions)
        console.print(f"  [yellow]🛡 {actions}[/yellow]")

    console.print(f"[bold cyan]agent[/bold cyan] {result.text}")

    if show_state:
        console.print(f"  [dim]state: {result.state.value}[/dim]")
        missing = agent.draft.missing_slots(result.state)
        if missing:
            console.print(f"  [dim]missing: {', '.join(missing)}[/dim]")


def _render_draft(agent: FnolAgent) -> None:
    table = Table(title="Claim draft", show_header=True, header_style="bold")
    table.add_column("field")
    table.add_column("value", overflow="fold")
    for name, value in agent.draft.model_dump(mode="json").items():
        if value not in (None, [], False, ""):
            table.add_row(name, str(value))
    console.print(table)


async def run_repl(*, show_state: bool) -> int:
    settings = get_settings()
    if not settings.anthropic_api_key:
        console.print(
            "[red]ANTHROPIC_API_KEY is not set.[/red] Copy .env.example to .env and fill it in."
        )
        return 1

    async with ClaimsClient() as claims:
        agent = FnolAgent(llm=get_llm(), claims=claims, mode="demo", git_sha=_git_sha())

        console.print(
            Panel(
                f"[bold]ClaimVoice FNOL agent[/bold]\n"
                f"call {agent.record.call_id} · version {agent.record.agent_version}\n\n"
                "Type as the caller. [dim]/draft[/dim] shows the claim, "
                "[dim]/quit[/dim] ends the call.",
                border_style="cyan",
            )
        )

        try:
            _render_turn(await agent.greet(), show_state=show_state, agent=agent)
        except Exception as exc:
            console.print(f"[red]Could not start the call: {exc}[/red]")
            console.print("[dim]Is the claims service running? `make up && make seed`[/dim]")
            return 1

        while True:
            try:
                caller = console.input("[bold green]caller[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break

            if not caller:
                continue
            if caller in ("/quit", "/q", "/exit"):
                break
            if caller == "/draft":
                _render_draft(agent)
                continue

            try:
                result = await agent.handle_turn(caller)
            except Exception as exc:
                console.print(f"[red]Turn failed: {exc}[/red]")
                continue

            _render_turn(result, show_state=show_state, agent=agent)

            if result.claim_number:
                console.print(f"\n[bold green]✓ Claim filed: {result.claim_number}[/bold green]")
            if result.escalated:
                console.print("\n[bold yellow]⚠ Escalated to a human[/bold yellow]")
                if agent.record.handoff:
                    console.print(
                        Panel(
                            agent.record.handoff.prose,
                            title=f"Handoff — {agent.record.handoff.reason.value}",
                            border_style="yellow",
                        )
                    )
                break

        _render_draft(agent)
        console.print(f"[dim]final state: {agent.state.value}[/dim]")

        # Idempotent: terminal turns already saved themselves. This covers the
        # call that just ends — /quit, Ctrl-D, or the caller hanging up.
        if await agent.persist():
            console.print(f"[dim]call saved: {agent.record.call_id}[/dim]")
        else:
            console.print("[yellow]call could not be saved to the claims service[/yellow]")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talk to the FNOL agent in text mode.")
    parser.add_argument(
        "--show-state",
        action="store_true",
        help="Print the state machine's view and missing slots after each turn.",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run_repl(show_state=args.show_state))


if __name__ == "__main__":
    raise SystemExit(main())


__all__: list[Any] = ["main", "run_repl"]
