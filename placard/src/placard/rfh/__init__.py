"""RFH (Request for Human): reference implementation of the RFH 0.1 protocol.

An agent (requester) hires a person through a provider: request -> quote -> accept (+pay) ->
worker submits proof -> review (+pay) -> signed receipt. See SPEC.md.
"""

RFH_VERSION = "0.1"
POLICY_VERSION = "rfh-policy/0.1"

__all__ = ["RFH_VERSION", "POLICY_VERSION"]
