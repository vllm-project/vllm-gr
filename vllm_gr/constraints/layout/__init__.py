# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-neutral constraint layouts.

A layout answers which tokens may extend a prefix, how many candidates that
yields, and how a root is addressed. Operator tables stay with the CSR layout
that defines the operator ABI, so a new layout only adds its query
implementation. Backends consume the protocol; new layouts add a module here
instead of editing the loader or the workers.

TrieLayout stores one CSR level per generated token. Existing v1 and v2
artifacts keep their Csr3Layout and operator tables.
"""

from vllm_gr.constraints.layout.csr3 import Csr3Layout, csr3_table_set
from vllm_gr.constraints.layout.protocol import ConstraintLayout, LayoutMeta
from vllm_gr.constraints.layout.trie import TrieLayout

__all__ = [
    "ConstraintLayout",
    "Csr3Layout",
    "LayoutMeta",
    "TrieLayout",
    "csr3_table_set",
]
