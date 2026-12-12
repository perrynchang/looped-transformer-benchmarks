"""Fixed deterministic runtime for the new architecture study only."""
import os
import torch


def configure_runtime():
    workspace=':4096:8'
    previous=os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if previous is not None and previous!=workspace:
        raise ValueError('Architecture runtime requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=workspace
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    return dict(deterministic_algorithms=True,cublas_workspace_config=workspace,
                sdpa_backend='math',tf32=False,cudnn_benchmark=False)
