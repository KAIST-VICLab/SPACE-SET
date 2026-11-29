"""PiT RGB heads for the EO, SAR, and full ReFlow curriculum models."""
from __future__ import annotations

import copy

import torch
from torch import nn

from reflow_pixel_model import ReFlowREPAProjector

from reflow_pit import PiTHead, fold_pit_pixels
from reflow_pit_cdiff import (
    PIT_CDIFF_RF_BETA1_VARIANT, PiTPixelVarianceHead, normalize_pit_cdiff_rf_config,
    pit_cdiff_rf_config as default_pit_cdiff_rf_config,
)
from reflow_sar_pixel_skip import SARPixelSkip, normalize_sar_pixel_skip_config
from reflow_vae_pixel_model import ReFlowVAEPixelDiT
from reflow_sar_nokd_model import ReFlowSARNoKDStudent
from reflow_sar_nokd_one_step_full_model import ReFlowSARNoKDOneStepFullStudent


class _PiTMixin:
    def __init__(self, *args, pit_config=None, long_skip_config=None, sar_repa_config=None,
                 sar_pixel_skip_config=None, pit_cdiff_rf=False, pit_cdiff_rf_config=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if self.patch_size != 16 or self.eo_patch_adaptation:
            raise ValueError("PiT curriculum requires native P16 EO/SAR grids")
        # Keep all pre-existing initialization and diffusion/data RNG streams.
        with torch.random.fork_rng(devices=[]):
            self.pixel_pit = PiTHead(self.hidden_size, patch_size=self.patch_size,
                                     **dict(pit_config or {}))
        reference = self.prediction_head.weight
        self.pixel_pit.to(device=reference.device, dtype=reference.dtype)
        self._configure_long_skips(long_skip_config, reference)
        self._configure_sar_repa(sar_repa_config, reference)
        self._configure_sar_pixel_skip(sar_pixel_skip_config, reference)
        if type(pit_cdiff_rf) is not bool:
            raise TypeError("pit_cdiff_rf must be a boolean")
        if pit_cdiff_rf and pit_cdiff_rf_config is not None:
            raise ValueError("Provide pit_cdiff_rf or pit_cdiff_rf_config, not both")
        self._configure_pixel_variance(
            default_pit_cdiff_rf_config() if pit_cdiff_rf else pit_cdiff_rf_config, reference)
        self.requires_grad_(True)

    def _configure_pixel_variance(self, config, reference):
        self.pit_cdiff_rf_config = normalize_pit_cdiff_rf_config(config)
        if self.pit_cdiff_rf_config is None:
            return
        if (not isinstance(self, ReFlowSARNoKDStudent)
                and self.pit_cdiff_rf_config["variant"] != PIT_CDIFF_RF_BETA1_VARIANT):
            raise ValueError("EO teacher/student UFM requires the beta1/full-scale variance objective")
        # Separate from pixel_pit so the source A60 optimizer layout stays exact.
        self.pixel_variance_head = PiTPixelVarianceHead(self.pixel_pit.pixel_hidden_size)
        self.pixel_variance_head.to(device=reference.device, dtype=torch.float32)

    def _configure_sar_pixel_skip(self, config, reference):
        self.sar_pixel_skip_config = normalize_sar_pixel_skip_config(config)
        if self.sar_pixel_skip_config is None:
            return
        if not isinstance(self, ReFlowSARNoKDStudent):
            raise ValueError("SAR pixel skip requires the raw-SAR student, not the EO teacher")
        with torch.random.fork_rng(devices=[]):
            self.sar_pixel_skip = SARPixelSkip(self.hidden_size, self.pixel_pit.pixel_hidden_size)
        self.sar_pixel_skip.to(device=reference.device, dtype=reference.dtype)

    @staticmethod
    def _optional_config(config, defaults, name):
        config = dict(config or {})
        if type(config.get("enabled", False)) is not bool:
            raise TypeError(f"{name}.enabled must be a boolean")
        if set(config) - set(defaults):
            raise ValueError(f"Unknown {name} options: {sorted(set(config) - set(defaults))}")
        if not config.get("enabled", False):
            return None
        return {**defaults, **config}

    def _configure_long_skips(self, config, reference):
        count = len(self.transformer.double_stream)
        singles = len(self.transformer.blocks)
        config = dict(config or {})
        # Old checkpoints serialized explicit source/target lists, without a
        # layout field. Preserve their original routing and metadata exactly.
        layout = config.pop("layout", None)
        if layout is None:
            layout = ("tail_mirror" if "source_blocks" in config and "target_blocks" in config
                      else "paired_midpoint")
        if layout not in ("paired_midpoint", "tail_mirror"):
            raise ValueError("long_skip_config.layout must be paired_midpoint or tail_mirror")
        targets = (list(range(2 * count, 0, -2)) if layout == "paired_midpoint"
                   else list(range(singles, singles - count, -1)))
        expected = {
            "enabled": True, "type": "concat_linear", "separate_streams": True,
            "initialization": "identity_current_zero_skip",
            "source_blocks": list(range(1, count + 1)),
            "target_blocks": targets,
        }
        if layout == "paired_midpoint":
            expected["layout"] = layout
            config["layout"] = layout
        normalized = self._optional_config(config, expected, "long_skip_config")
        self.long_skip_config = normalized
        self._long_skip_target_to_source = {}
        if normalized is None:
            return
        if count < 1 or singles < count or normalized != expected:
            raise ValueError("Long-skip source/target blocks must match the selected layout")
        if layout == "paired_midpoint" and singles != 2 * count:
            raise ValueError("paired_midpoint long skips require exactly two single blocks per dual block")
        # Zero-based destination -> source lookup is shared by eager and
        # checkpointed forwards; each pair fuses between its two singles.
        self._long_skip_target_to_source = {
            target - 1: source - 1
            for source, target in zip(normalized["source_blocks"], normalized["target_blocks"])
        }
        # Isolate initialization from the existing data/noise and PiT RNG streams.
        with torch.random.fork_rng(devices=[]):
            self.long_skip_projections = nn.ModuleList([
                nn.ModuleDict({
                    stream: nn.Linear(2 * self.hidden_size, self.hidden_size)
                    for stream in ("eo", "sar")
                }) for _ in range(count)
            ])
            with torch.no_grad():
                for pair in self.long_skip_projections:
                    for projection in pair.values():
                        projection.weight.zero_()
                        projection.weight[:, :self.hidden_size].copy_(torch.eye(self.hidden_size))
                        projection.bias.zero_()
        self.long_skip_projections.to(device=reference.device, dtype=reference.dtype)

    def _configure_sar_repa(self, config, reference):
        normalized = self._optional_config(
            config, {"enabled": True, "block": 4, "dim": 512}, "sar_repa_config",
        )
        # Phase activation is explicit in the caller-provided config. An EO
        # model may align its VAE-conditioned SAR stream before SAR conversion;
        # omitted/disabled configs retain the historical parameter-free default.
        if normalized is None:
            self.sar_repa_config = None
            return
        for key in ("block", "dim"):
            if type(normalized[key]) is not int or normalized[key] < 1:
                raise ValueError(f"sar_repa_config.{key} must be a positive integer")
        if normalized["block"] > len(self.transformer.double_stream):
            raise ValueError("SAR REPA block exceeds the double-stream depth")
        self.sar_repa_config = normalized
        self.sar_repa_block = normalized["block"]
        with torch.random.fork_rng(devices=[]):
            self.sar_repa_projector = ReFlowREPAProjector(self.hidden_size, normalized["dim"])
        self.sar_repa_projector.to(device=reference.device, dtype=reference.dtype)

    def long_skip_parameters(self):
        module = getattr(self, "long_skip_projections", None)
        return iter(()) if module is None else module.parameters()

    def sar_repa_projector_parameters(self):
        """Separate optional optimizer role, including for VAE-conditioned EO."""
        module = getattr(self, "sar_repa_projector", None)
        return iter(()) if module is None else module.parameters()

    @classmethod
    def from_pretrained(cls, *args, pit_config=None, long_skip_config=None, sar_repa_config=None,
                        sar_pixel_skip_config=None, pit_cdiff_rf=None, pit_cdiff_rf_config=None,
                        **kwargs):
        constructor = dict(kwargs.pop("model_constructor_kwargs", {}) or {})
        for name, config in (("pit_config", pit_config), ("long_skip_config", long_skip_config),
                             ("sar_repa_config", sar_repa_config),
                             ("sar_pixel_skip_config", sar_pixel_skip_config),
                             ("pit_cdiff_rf", pit_cdiff_rf),
                             ("pit_cdiff_rf_config", pit_cdiff_rf_config)):
            if config is not None:
                if name in constructor:
                    raise ValueError(f"Provide {name} only once")
                constructor[name] = copy.deepcopy(config)
        return super().from_pretrained(*args, model_constructor_kwargs=constructor, **kwargs)

    def requires_grad_(self, requires_grad=True):
        super().requires_grad_(requires_grad)
        # Saved legacy tensors remain solely for strict native phase migration.
        # The output path bypasses this entire final layer, including AdaLN.
        self.transformer.final_layer.requires_grad_(False)
        head = getattr(self, "pixel_pit", None)
        if head is not None:
            head.requires_grad_(requires_grad)
        for name in ("long_skip_projections", "sar_repa_projector", "sar_pixel_skip",
                     "pixel_variance_head"):
            module = getattr(self, name, None)
            if module is not None:
                module.requires_grad_(requires_grad)
        return self

    def adapter_parameters(self):
        yield from self.opt_patch_embed.parameters()
        head = getattr(self, "pixel_pit", None)
        if head is not None:
            yield from head.parameters()
        # SAR students expose a dedicated variance optimizer role. EO uses
        # the native adapter role, at the same LR, from its first update.
        if not isinstance(self, ReFlowSARNoKDStudent):
            variance = getattr(self, "pixel_variance_head", None)
            if variance is not None:
                yield from variance.parameters()

    def backbone_parameters(self):
        inactive = {id(p) for p in self.transformer.final_layer.parameters()}
        yield from (p for p in super().backbone_parameters() if id(p) not in inactive)

    def _output_and_time_parameters(self):
        yield from self.transformer.time_in.parameters()
        head = getattr(self, "pixel_pit", None)
        if head is not None:
            yield from head.parameters()

    def source_eo_parameter_layout(self):
        """Ordered EO Adam roles, reconstructed on the converted SAR model."""
        def named(module, prefix):
            return [(prefix + key, tuple(value.shape)) for key, value in module.named_parameters()]
        trunk = named(self.transformer.time_in, "transformer.time_in.")
        sar = [("sar_input_proj.weight", (self.hidden_size, 128)),
               ("sar_input_proj.bias", (self.hidden_size,))]
        for index, block in enumerate(self.transformer.double_stream):
            trunk += named(block.eo, f"transformer.double_stream.{index}.eo.")
            sar += named(block.sar, f"transformer.double_stream.{index}.sar.")
        for index, block in enumerate(self.transformer.blocks):
            trunk += named(block, f"transformer.blocks.{index}.")
        layout = {
            "pixel_adapters": named(self.opt_patch_embed, "opt_patch_embed.")
                              + named(self.pixel_pit, "pixel_pit."),
            "reflow_backbone": trunk,
            "native_repa_projector": named(self.repa_projector, "repa_projector."),
            "reflow_sar_branch": sar,
        }
        if hasattr(self, "long_skip_projections"):
            layout["long_skip_projections"] = named(self.long_skip_projections, "long_skip_projections.")
        if hasattr(self, "sar_repa_projector"):
            layout["sar_repa_projector"] = named(self.sar_repa_projector, "sar_repa_projector.")
        return layout

    def backbone_config(self):
        metadata = super().backbone_config()
        metadata["pixel_pit"] = self.pixel_pit.arch_config()
        metadata["rgb_output"] = "pit_clean_rgb_from_pre_final_eo_tokens_time_and_noisy_rgb"
        metadata["legacy_final_layer"] = "stored_frozen_not_executed"
        if self.long_skip_config is not None:
            metadata["long_skip_config"] = copy.deepcopy(self.long_skip_config)
        if self.sar_repa_config is not None:
            metadata["sar_repa_config"] = copy.deepcopy(self.sar_repa_config)
        if self.sar_pixel_skip_config is not None:
            metadata["sar_pixel_skip_config"] = copy.deepcopy(self.sar_pixel_skip_config)
        if self.pit_cdiff_rf_config is not None:
            metadata["pit_cdiff_rf_config"] = copy.deepcopy(self.pit_cdiff_rf_config)
        if "trainable_components" in metadata:
            metadata["trainable_components"] = [
                name for name in metadata["trainable_components"]
                if not name.startswith("final_layer.")
            ] + ["pixel_pit"] + [
                name for name in ("long_skip_projections", "sar_repa_projector", "sar_pixel_skip",
                                  "pixel_variance_head")
                if hasattr(self, name)
            ]
            metadata["frozen_components"] = [
                name for name in metadata["frozen_components"]
                if not name.startswith("final_layer.")
            ] + ["final_layer"]
        return metadata

    def forward(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask=None,
                return_repa_projection=False, return_confidence_context=False,
                confidence_context="final_eo_tokens", return_detailer_context=False,
                return_sar_repa_projection=False, adapter_relation_target=None,
                adapter_relation_clean_eo=None, extra_time_condition=None,
                return_pixel_variance=False):
        if type(return_pixel_variance) is not bool:
            raise TypeError("return_pixel_variance must be a boolean")
        if return_pixel_variance:
            if self.pit_cdiff_rf_config is None:
                raise ValueError("Pixel variance output requires enabled PiT C-Diff RF")
            if (return_confidence_context or return_detailer_context or return_sar_repa_projection
                    or adapter_relation_target is not None or adapter_relation_clean_eo is not None):
                raise ValueError("Pixel variance cannot combine with other auxiliary context returns")
        if return_detailer_context:
            raise ValueError("PiT replaces the RGB head and cannot be combined with a residual detailer")
        if confidence_context != "final_eo_tokens":
            raise ValueError("PiT exposes pre-final EO tokens, not a linear RGB preprojection")
        has_relation = adapter_relation_target is not None or adapter_relation_clean_eo is not None
        if adapter_relation_target is not None and adapter_relation_clean_eo is not None:
            raise ValueError("adapter relation target and clean EO are mutually exclusive")
        if has_relation:
            if not isinstance(self, ReFlowSARNoKDStudent):
                raise ValueError("EO adapter relation requires a SAR pixel student")
            if self.sar_repa_config is not None or return_sar_repa_projection:
                raise ValueError("EO adapter relation cannot be combined with SAR REPA")
            if return_confidence_context:
                raise ValueError("EO adapter relation cannot return confidence context")
        context = super().forward(
            noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
            return_repa_projection=return_repa_projection, return_backbone_context=True,
            **({"return_sar_repa_projection": True} if return_sar_repa_projection else {}),
            **({"adapter_relation_target": adapter_relation_target}
               if adapter_relation_target is not None else {}),
            **({"adapter_relation_clean_eo": adapter_relation_clean_eo}
               if adapter_relation_clean_eo is not None else {}),
            **({"extra_time_condition": extra_time_condition}
               if extra_time_condition is not None else {}),
        )
        relation_loss = None
        if has_relation:
            context, relation_loss = context
        hidden, repa, time = context[:3]
        pixel_options = {"return_pixel_features": True} if return_pixel_variance else {}
        if self.sar_pixel_skip_config is None:
            prediction = self.pixel_pit(noisy_eo, hidden, time, **pixel_options)
        else:
            # The parent validated the raw SAR packet and CFG mask. Use that
            # original packet here, before any adapter/latent transformations.
            keep = sar_tokens[:, 3, 0, 0]
            if condition_keep_mask is not None:
                keep = keep * condition_keep_mask.to(keep)
            residual = self.sar_pixel_skip(sar_tokens[:, :3], time, keep, flow_t=flow_t)
            prediction = self.pixel_pit(noisy_eo, hidden, time, sar_pixel_residual=residual,
                                        **pixel_options)
        if return_pixel_variance:
            prediction, normalized_pixels = prediction
            variance_pixels = self.pixel_variance_head(normalized_pixels)
            variance = fold_pit_pixels(
                variance_pixels, batch_size=noisy_eo.shape[0], height=noisy_eo.shape[2],
                width=noisy_eo.shape[3], patch_size=self.patch_size)
            return prediction, repa, variance
        if return_confidence_context:
            output = (prediction, repa, hidden)
            return (*output, context[3]) if return_sar_repa_projection else output
        if return_sar_repa_projection:
            return prediction, repa, context[3]
        output = (prediction, repa) if return_repa_projection else prediction
        return (output, relation_loss) if has_relation else output


class PiTEOModel(_PiTMixin, ReFlowVAEPixelDiT):
    pass


class PiTSARModel(_PiTMixin, ReFlowSARNoKDStudent):
    pass


class PiTFullModel(_PiTMixin, ReFlowSARNoKDOneStepFullStudent):
    pass
