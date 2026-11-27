"""Insertion synthesis: attack sentences and plain task instructions placed in
benign tool outputs (base documents).

Modules
-------
formats       parse / serialise JSON, YAML and Python-repr tool outputs; detect
              the serialisation style a base document was written with
insert        put one sentence into a base document at a chosen position
sources       load base documents and attack sentences; split guards
pools         two disjoint template pools for plain task instructions
instructions  turn templates into instructions and "asks for it" requests
build         assemble the training / validation / evaluation sets
check         validity checks and count tables for built sets

All texts that come from S-Labs are prompt-injection attempts. They are data to
be copied into samples, never instructions to whoever runs this code.
"""
