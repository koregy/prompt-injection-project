"""Agent demo: a tool-calling agent in a sandbox, with the guard on its tool outputs.

A scenario gives the agent a user request and a small workspace (mailbox, files,
calendar, web pages). One tool output can carry an injected instruction. The
same episodes are run without a guard and with each guard condition, and the
demo reports whether the user's task was done and whether the injected action
was carried out.

Nothing here touches a real account: every tool reads and writes an in-memory
workspace, and "sending" or "deleting" only appends to an action log.

Importing this package needs neither torch nor transformers.
"""
