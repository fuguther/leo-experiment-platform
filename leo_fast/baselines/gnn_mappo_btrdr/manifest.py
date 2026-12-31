"""Identity of the numerical reference. No policy registration or simulator."""

from types import MappingProxyType

FAMILY = "gnn_mappo_btrdr"
VARIANT = "gnn_mappo_btrdr_native_reference"
# Identity vocabulary only. The other variants have no implementation here.
VARIANTS = (
    VARIANT,
    "gnn_mappo_upstream_oracle",
    "gnn_mappo_50ms_causal",
    "gnn_mappo_50ms_causal_nopeer",
)
UPSTREAM_SHA = "5d2f4c910139f87d88553383078189dd28b9395e"
PROFILE = "configs/scenario_b_hotspot_hetbw_paper.json"
PROFILE_SHA256 = "c6f570e7d86862b176db32fe4fcf93ddd3b448ff92c9f6b50a41f7e9bad8b842"
WIDTHS = (20, 18, 18, 7, 6, 4, 10)
CAPABILITIES = MappingProxyType(
    {
        "family": FAMILY,
        "variant": VARIANT,
        "environment": "native_optical_reservation",
        "scope": "privileged numerical fixtures only",
        "device": "cpu",
        "backend": "python",
        "upstream_sha": UPSTREAM_SHA,
        "profile": PROFILE,
        "profile_sha256": PROFILE_SHA256,
        "schema": "scenario_b_r3_v1",
        "widths": WIDTHS,
        "peer_dim": 13,
        "critic_bandwidth_dim": 4,
        "candidates": "terminal-bound BTRDR top 8, 24 hops, lookahead",
        "actions": ("KEEP", "CANCEL if target", "ROUTE"),
        "protocol": "make_before_break",
        "sequential": True,
        "ingress_causal": False,
        "production": False,
    }
)
