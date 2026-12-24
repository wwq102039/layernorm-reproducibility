"""Optional fresh CUDA run of the three-element FP16 witness. No dataset required."""
from fractions import Fraction

import torch

from geometry import require
from witness import witness


def words(tensor):
    values = tensor.contiguous().view(torch.int16).flatten().tolist()
    return " ".join(str(v & 65535) for v in values)


@torch.no_grad()
def main():
    require(torch.cuda.is_available(), "Requires a CUDA-enabled build of PyTorch and a GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))

    def row(values):
        return torch.tensor([values], dtype=torch.float16, device="cuda:0")

    x = row([-6, -5, 3])
    gamma = torch.ones(3, dtype=x.dtype, device=x.device)
    beta = torch.zeros_like(gamma)
    _, mean, inv = torch.native_layer_norm(x, [3], gamma, beta, 1e-6)
    require(mean.dtype == inv.dtype == torch.float32, "Expected FP32 statistics")
    checks = 0
    for source in ("supplied", "native"):
        for spec in witness():
            state = spec["state"]
            v = row([int(k) for k in spec["v"].split()])
            if source == "supplied":
                mu, rho = (torch.full_like(mean, float(Fraction(spec[k]))) for k in ("mean", "rstd"))
            else:
                mu = mean.half().float() if state in ("R", "low") else mean
                rho = inv.half().float() if state in ("M", "low") else inv
            target = tuple(spec[k] for k in ("dx", "dg", "db"))
            for rep in range(25):
                out = torch.ops.aten.native_layer_norm_backward.default(
                    v, x, [3], mu, rho, gamma, beta, [True, True, True])
                got = tuple(words(t) for t in out)
                require(got == target, f"{source}, {state}, probe {spec['probe']}, repeat {rep}: {got} vs {target}")
                checks += 1
    print(f"PASS: all three gradients matched the exact witness in {checks} backward calls.")


if __name__ == "__main__":
    main()
