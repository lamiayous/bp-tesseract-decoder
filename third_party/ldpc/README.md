# Modified LDPC dependency

This project uses a modified version of [LDPC](https://github.com/quantumgizmos/ldpc), originally developed by Joschka Roffe and contributors.

- Upstream version: 2.4.1
- Upstream commit: `d3429964cd4ffe1abfc041c6ec8b8425cb174f40`
- Licence: MIT (see `LICENSE`).

`bp-modifications.patch` contains the C++ and Cython changes from the original research snapshot, including the configurable BP stopping rules and the LLR history from the final 20% of the serial BP iteration budget.

Install from the root of the main repository, in a dedicated Python environment, using `bash scripts/install_ldpc.sh`. This clones and patches the pinned upstream source locally; it does not modify the upstream repository.

The patch preserves the original research implementation, including its debug CSV output. Known caveats: the MAX rule may report an incorrect iteration count on non-convergence, and the experimental ENTROPY rule uses an obsolete history container. Do not use ENTROPY for the primary experiments. The installation smoke test verifies the custom Python interface and history shape, not full decoding correctness.
