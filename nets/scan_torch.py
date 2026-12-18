"""PyTorch fallback for the grouped real-valued scan used by FBAMamba."""
import torch
import torch.nn.functional as F


def _prefix(a, b):
    # Compose adjacent affine updates h[t] = a[t] * h[t-1] + b[t].
    if a.size(-1) == 1:
        return b
    left, right = a[..., ::2], a[..., 1::2]
    odd = _prefix(left * right, torch.addcmul(b[..., 1::2], right, b[..., ::2]))
    even = torch.addcmul(b[..., 2::2], left[..., 1:], odd[..., :-1])
    even = torch.cat((b[..., :1], even), dim=-1)
    return torch.stack((even, odd), dim=-1).flatten(-2)


def scan_torch(u, delta, A, B, C, D, *, z, delta_bias, delta_softplus, return_last_state):
    if z is not None or return_last_state or not delta_softplus:
        raise NotImplementedError("Only the FBAMamba scan configuration is supported")
    batch, channels, length = u.shape
    groups = B.size(1)
    dt = F.softplus(delta + delta_bias[:, None])
    out = u * D[:, None]
    # Bound temporary memory by processing a subset of the state dimensions.
    step = max(1, 2**25 // u.numel())
    for start in range(0, A.size(1), step):
        part = slice(start, start + step)
        decay = torch.exp(dt.unsqueeze(2) * A[:, part, None])
        drive = (dt * u).view(batch, groups, -1, 1, length) * B[:, :, None, part]
        state = _prefix(decay, drive.flatten(1, 2))
        values = state.view_as(drive) * C[:, :, None, part]
        out = out + values.sum(3).reshape_as(u)
    return out
