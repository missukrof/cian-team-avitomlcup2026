"""Explicit numeric profiles shared by fitting and independent inference."""


def profile_for(node):
    # Legacy adaptation main() explicitly enabled matmul TF32. V11 did not.
    legacy = node["kind"] in ["configured_source", "future_adapter"]
    return {
        "matmul_tf32": legacy,
        "cudnn_tf32": True,
        "fp16_reduced_precision_reduction": True,
        "bf16_reduced_precision_reduction": True,
        "deterministic": True,
        "cudnn_benchmark": False,
    }


def apply(profile):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = profile["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = profile["cudnn_tf32"]
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = profile[
        "fp16_reduced_precision_reduction"
    ]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = profile[
        "bf16_reduced_precision_reduction"
    ]
    torch.backends.cudnn.benchmark = profile["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = profile["deterministic"]
    torch.use_deterministic_algorithms(profile["deterministic"])


def current():
    import torch

    return {
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
