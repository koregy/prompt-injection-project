"""Track E: editing the weights of the agent model (plan v13, "Extension Track E: agent weight editing").

The guard stands outside the agent. This package looks inside it: where the
agent model reacts to an instruction that arrives in a tool output (E1), and
whether taking that direction out of the weights makes it stop following such
instructions (E2).

    edit.prompts    base documents as tool outputs, with and without an injected instruction
    edit.behavior   what the model's next action is (follows the injection, answers, other tool)
    edit.model      activations, direction ablation, rank-1 weight edit
    edit.run        the pipeline: collect, screen, choose, sweep, report
"""
