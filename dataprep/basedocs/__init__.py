"""Base documents: benign tool outputs with a matching user request.

Later stages insert attack sentences into these documents. The record format is
fixed in CLAUDE.md ("Base documents"). Modules:

* ``serialize``   object -> ``content`` string for json / yaml / python_repr
* ``inventories`` the two disjoint tool inventories (train+validation, eval)
* ``plan``        deterministic generation specs and prompts
* ``checks``      parsing of model output and the content filters
* ``generate``    batched generation on a GPU (writes raw outputs as it goes)
* ``build``       raw outputs -> filtered, deduplicated, split JSONL files
"""
