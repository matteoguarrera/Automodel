# Custom pipeline stage FQNs for Nemotron Nano (52 layers). Reference from config via:
#   module_fqns_per_model_part: { _target_: custom_nemotron_pp.get_module_fqns_pp8 }


def get_module_fqns_pp4():
    """4 stages: embeddings+layers0-12 | 13-25 | 26-38 | 39-51+norm_f+lm_head."""
    return [
        ["backbone.embeddings"] + [f"backbone.layers.{i}" for i in range(12)],
        [f"backbone.layers.{i}" for i in range(12, 26)],
        [f"backbone.layers.{i}" for i in range(26, 38)],
        [f"backbone.layers.{i}" for i in range(38, 52)] + ["backbone.norm_f", "lm_head"],
    ]


def get_module_fqns_pp8():
    """8 stages: ~6–7 layers each, last stage has norm_f + lm_head."""
    # Custom splits for Nemotron Nano (52 layers) on 8 GPUs to balance load
    splits = [0, 6, 13, 19, 26, 32, 39, 47, 52]
    return [
        ["backbone.embeddings"] + [f"backbone.layers.{i}" for i in range(splits[0], splits[1])],
        [f"backbone.layers.{i}" for i in range(splits[1], splits[2])],
        [f"backbone.layers.{i}" for i in range(splits[2], splits[3])],
        [f"backbone.layers.{i}" for i in range(splits[3], splits[4])],
        [f"backbone.layers.{i}" for i in range(splits[4], splits[5])],
        [f"backbone.layers.{i}" for i in range(splits[5], splits[6])],
        [f"backbone.layers.{i}" for i in range(splits[6], splits[7])],
        [f"backbone.layers.{i}" for i in range(splits[7], splits[8])] + ["backbone.norm_f", "lm_head"],
    ]
