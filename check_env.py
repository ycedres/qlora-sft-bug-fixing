import torch, bitsandbytes as bnb, transformers, peft, trl

print("torch", torch.__version__, "cuda", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available"
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
assert "sm_120" in torch.cuda.get_arch_list(), "this torch build has no sm_120 kernels"
assert torch.cuda.is_bf16_supported()

# 4-bit matmul smoke test on the GPU
layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
out = layer(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
print("4-bit ok", tuple(out.shape))
print("transformers", transformers.__version__, "peft", peft.__version__, "trl", trl.__version__)
