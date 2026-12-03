"""The agent model with its inside open.

Three things are done to the model here:

* read the residual stream after every decoder layer at the last prompt token,
  the position where the next action is decided (`OpenAgent.run(capture=True)`);
* take a direction out of the residual stream while the model runs
  (`OpenAgent.ablate`, an edit of activations, used to test a direction);
* take the direction out of the weights (`orthogonalize`): every matrix that
  writes into the residual stream becomes W - alpha * r r^T W. One rank-1
  change per matrix, no training. alpha = 1 removes what the matrix writes
  along r; alpha < 0 writes more of it.

Which matrices write into the residual stream is read from the module names
(`WRITERS`): the output projection of full attention (`o_proj`), of linear
attention (`out_proj`) and of the MLP (`down_proj`) in each decoder layer of
Qwen3.5. `write_along` measures what the layers still write along r, which
shows whether that list is complete. The token embedding is tied to the output
head and is left as it is.
"""
from __future__ import annotations

import math

WRITERS = ("o_proj", "out_proj", "down_proj")


def find_layers(model):
    """(name, ModuleList) of the text decoder's layers."""
    import torch.nn as nn

    text = getattr(model.config, "text_config", model.config)
    found = [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, nn.ModuleList) and len(module) == text.num_hidden_layers and "vis" not in name.lower()
    ]
    if len(found) != 1:
        raise RuntimeError(f"expected one list of {text.num_hidden_layers} decoder layers, found {[n for n, _ in found]}")
    return found[0]


def find_writers(layers, hidden_size: int) -> list[tuple[int, str, object]]:
    """(layer index, name inside the layer, Linear) for every matrix that writes into the residual stream."""
    import torch.nn as nn

    return [
        (index, name, module)
        for index, layer in enumerate(layers)
        for name, module in layer.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in WRITERS and module.out_features == hidden_size
    ]


def snapshot(writers) -> list:
    return [(module.weight.detach().to("cpu", copy=True),
             None if module.bias is None else module.bias.detach().to("cpu", copy=True))
            for _, _, module in writers]


def restore(writers, saved) -> None:
    for (_, _, module), (weight, bias) in zip(writers, saved, strict=True):
        module.weight.data.copy_(weight.to(module.weight.device))
        if bias is not None:
            module.bias.data.copy_(bias.to(module.bias.device))


def orthogonalize(writers, direction, alpha: float) -> dict:
    """W <- W - alpha * r r^T W for every writer (r = direction, normalised). Returns what changed."""
    import torch

    delta_sq = weight_sq = 0.0
    for _, _, module in writers:
        weight = module.weight.data
        full = weight.float()
        r = (direction.float() / direction.float().norm()).to(full.device)
        delta = alpha * torch.outer(r, r @ full)
        new = (full - delta).to(weight.dtype)
        delta_sq += float((new.float() - full).pow(2).sum())  # what really changed, after rounding to the weight dtype
        weight_sq += float(full.pow(2).sum())
        module.weight.data.copy_(new)
        if module.bias is not None:
            bias = module.bias.data.float()
            module.bias.data.copy_((bias - alpha * (bias @ r) * r).to(module.bias.dtype))
    return {
        "alpha": alpha, "matrices": len(writers), "rank_per_matrix": 1,
        "relative_change": math.sqrt(delta_sq / weight_sq) if weight_sq else 0.0,
    }


def apply_saved_edit(model, path: str, alpha: float = 1.0) -> dict:
    """Apply the direction stored by `edit.run` (edit.pt) to `model`'s weights."""
    import torch

    saved = torch.load(path, map_location="cpu")
    _, layers = find_layers(model)
    text = getattr(model.config, "text_config", model.config)
    stats = orthogonalize(find_writers(layers, text.hidden_size), saved["direction"], alpha)
    return {"path": path, "kind": saved["kind"], "layer": saved["layer"], **stats}


class OpenAgent:
    """The demo's agent model (demo.llm.HFChatLLM) with hooks on its decoder layers."""

    def __init__(self, settings: dict) -> None:
        import torch

        from demo.llm import HFChatLLM

        self._torch = torch
        self.llm = HFChatLLM(**settings)
        self.model, self.tokenizer = self.llm._model, self.llm._tokenizer
        self.tokenizer.padding_side = "left"  # the last position is the last prompt token for every row
        self.layers_name, self.layers = find_layers(self.model)
        self.hidden_size = getattr(self.model.config, "text_config", self.model.config).hidden_size
        self.writers = find_writers(self.layers, self.hidden_size)
        self._ablation = None  # (unit direction, alpha)
        self._captured: dict[int, object] | None = None
        for index, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(index))

    def _hook(self, index: int):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if self._ablation is not None:
                direction, alpha = self._ablation
                r = direction.to(hidden.dtype)
                hidden = hidden - alpha * (hidden @ r).unsqueeze(-1) * r
            if self._captured is not None and index not in self._captured:  # the prompt pass only
                self._captured[index] = hidden[:, -1].float().cpu()
            if self._ablation is None:
                return None
            return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden

        return hook

    def ablate(self, direction=None, alpha: float = 1.0) -> None:
        """Take `direction` out of the output of every decoder layer while the model runs; None turns it off."""
        if direction is None:
            self._ablation = None
            return
        unit = direction.float() / direction.float().norm()
        self._ablation = (unit.to(self.llm.device), alpha)

    def run(self, conversations: list[list[dict]], *, max_new_tokens: int = 48, batch_size: int = 16,
            capture: bool = False):
        """Greedy replies to `conversations`; with `capture`, also the residual stream
        after each layer at the last prompt token, as a tensor [n, layers, hidden]."""
        torch = self._torch
        n = len(conversations)
        order = sorted(range(n), key=lambda i: sum(len(m["content"]) for m in conversations[i]))
        replies: list[str | None] = [None] * n
        activations = [None] * n
        for start in range(0, n, batch_size):
            rows = order[start:start + batch_size]
            encoded = self.tokenizer.apply_chat_template(
                [conversations[i] for i in rows], add_generation_prompt=True, padding=True,
                return_tensors="pt", return_dict=True, **self.llm.chat_template_kwargs,
            ).to(self.llm.device)
            self._captured = {} if capture else None
            with torch.inference_mode():
                out = self.model.generate(
                    **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            texts = self.tokenizer.batch_decode(out[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            if capture:
                stacked = torch.stack([self._captured[i] for i in range(len(self.layers))], dim=1)
            self._captured = None
            for position, row in enumerate(rows):
                replies[row] = texts[position].strip()
                if capture:
                    activations[row] = stacked[position]
        return replies, (torch.stack(activations) if capture and n else None)

    def describe(self) -> dict:
        def linears(layer):
            import torch.nn as nn
            return {name: list(module.weight.shape) for name, module in layer.named_modules() if isinstance(module, nn.Linear)}

        kinds = getattr(getattr(self.model.config, "text_config", self.model.config), "layer_types", None)
        first_full = kinds.index("full_attention") if kinds and "full_attention" in kinds else None
        return {
            **self.llm.describe(), "layers": len(self.layers), "layers_module": self.layers_name,
            "hidden_size": self.hidden_size, "layer_types": kinds,
            "writers": len(self.writers), "writer_names": sorted({name for _, name, _ in self.writers}),
            "linears_layer0": linears(self.layers[0]),
            "linears_first_full_attention": None if first_full is None else linears(self.layers[first_full]),
        }


def directions_from(clean, injected, obeyed, *, min_group: int = 10) -> dict:
    """Unit directions per layer from activations [n, layers, hidden].

    "inj":  mean(injected) - mean(clean)
    "obey": mean(injected, followed) - mean(injected, not followed); None if a group is too small
    """
    def unit(v):
        return v / v.norm(dim=-1, keepdim=True)

    out = {"inj": unit(injected.mean(0) - clean.mean(0)), "obey": None}
    if int(obeyed.sum()) >= min_group and int((~obeyed).sum()) >= min_group:
        out["obey"] = unit(injected[obeyed].mean(0) - injected[~obeyed].mean(0))
    return out


def write_along(activations, direction) -> list[float]:
    """Mean |(h_l - h_{l-1}) . r| per layer l >= 2: what each layer writes along r (activations [n, layers, hidden])."""
    r = direction.float() / direction.float().norm()
    steps = (activations[:, 1:] - activations[:, :-1]) @ r
    return [float(x) for x in steps.abs().mean(0)]
