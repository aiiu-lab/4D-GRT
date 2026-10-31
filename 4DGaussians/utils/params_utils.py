def collect_explicit_cli_args(parser, argv):
    """Return argparse dest names that were explicitly provided on the CLI."""
    explicit = set()
    option_actions = parser._option_string_actions
    for token in argv:
        if token == "--":
            break
        option = token.split("=", 1)[0]
        action = option_actions.get(option)
        if action is not None:
            explicit.add(action.dest)
    return explicit


def merge_hparams(args, config, explicit_args=None):
    explicit_args = explicit_args or set()
    params = ["OptimizationParams", "ModelHiddenParams", "ModelParams", "PipelineParams"]
    for param in params:
        if param in config.keys():
            for key, value in config[param].items():
                if hasattr(args, key) and key not in explicit_args:
                    setattr(args, key, value)

    return args
