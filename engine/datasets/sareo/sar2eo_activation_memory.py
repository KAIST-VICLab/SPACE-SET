"""Store large saved activations in host memory during a full pixel-training update."""
import torch


def offload_saved_activations(trainer):
    """Keep model tensors on the GPU and round-trip saved activations in their original dtype."""
    resident = set()
    for module in vars(trainer).values():
        if isinstance(module, torch.nn.Module):
            for tensors in (module.parameters(), module.buffers()):
                resident.update(t.untyped_storage().data_ptr() for t in tensors if t.is_cuda)

    def pack(tensor):
        if not tensor.is_cuda or tensor.layout != torch.strided:
            return tensor.detach()
        storage = tensor.untyped_storage()
        if storage.data_ptr() in resident or storage.nbytes() < 256 * 1024:
            return tensor.detach()
        host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        host.copy_(tensor.detach(), non_blocking=True)
        ready = torch.cuda.current_stream(tensor.device).record_event()
        return tensor.device, host, ready

    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        device, host, ready = saved
        torch.cuda.current_stream(device).wait_event(ready)
        return host.to(device, non_blocking=True)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
