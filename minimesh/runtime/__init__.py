"""Fleet orchestration, node admission and rank worker processes."""


def add_draft_arguments(parser):
    parser.add_argument("--warmup-spec-rounds", type=int, help="untimed joint verify and commit passes before the request")
    parser.add_argument("--adaptive-k", action="store_true", default=None,
                        help="enable confidence-gated joint drafting (defaults: 0.55, 1..6)")
    parser.add_argument("--draft-conf-threshold", type=float, help="enable adaptive K at this top-1 probability")
    parser.add_argument("--min-draft-k", type=int, help="minimum adaptive chain length")
    parser.add_argument("--max-draft-k", type=int, help="maximum adaptive chain length")


def draft_overrides(args):
    return {key: getattr(args, key) for key in
            ("warmup_spec_rounds", "adaptive_k", "draft_conf_threshold", "min_draft_k", "max_draft_k")
            if getattr(args, key) is not None}
