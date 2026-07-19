"""Agent brain: prompts, state machine, tool definitions, turn orchestration.

Intentionally free of re-exports. `brain.agent` imports `tools.router`, which
imports `brain.tools` — eagerly pulling submodules into either package's
`__init__` turns that into a circular import. Import the concrete module:

    from claimvoice_agent.brain.agent import FnolAgent
"""
