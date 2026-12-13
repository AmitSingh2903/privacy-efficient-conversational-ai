from time import perf_counter
import numpy as np
import psutil
import torch


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def profile(model, x, history):
    model.eval()
    device = x.device
    result = dict(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                  rss_mib=psutil.Process().memory_info().rss/2**20)
    if isinstance(getattr(model, "core", None), torch.nn.GRU):
        r = model.core
        t = max(1, round(x.size(1)*model.budget)) if model.sparse else x.size(1)
        result.update(recurrent_steps=t, skipped=x.size(1)-t,
                      core_macs=t*(1+int(r.bidirectional))*3*r.hidden_size*(r.input_size+r.hidden_size))
    for n in (1, min(64, len(x))):
        for _ in range(5):
            model(x[:n])
        sync(device)
        times = []
        for _ in range(30):
            start = perf_counter()
            model(x[:n])
            sync(device)
            times.append(1000*(perf_counter()-start))
        if n == 1:
            result.update(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                          rtf=float(np.median(times)/1000/history))
        else:
            result.update(batch=n, windows_s=float(n*1000/np.mean(times)))
    if device.type == "cuda":
        result.update(allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                      reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
    return result
