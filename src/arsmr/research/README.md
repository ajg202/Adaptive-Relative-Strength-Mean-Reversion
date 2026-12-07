# Research sandbox (PPO / HMM / anything speculative)

**Hard rule: nothing outside `arsmr/research/` may import from it.**
`tests/test_architecture.py` fails the build if that rule is broken.

Research code may import production modules (features, labels, data), never the reverse.
A research model reaches production only by passing `promotion.can_promote(...)` AND a
human code-review that wires it in behind the same interface as the model it replaces.
