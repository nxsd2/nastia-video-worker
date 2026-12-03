"""Условие SVI 2.0 Pro для Wan 2.2 I2V — длинные ролики кусками (опыт E3 «видео на боевой», 3 дек).

Вход картинки модели = [латент первого кадра (якорь) · последний латент прошлого куска (память движения) ·
нулевые латенты]; маска «известно» — только у первого латента. Первый кусок — без памяти движения. Склейку
(у куска 2+ выкинуть первые 5 кадров: якорь + 4 кадра памяти) делает граф — сборщик бэкенда.

Логика — как у WanImageToVideoSVIPro (kijai/ComfyUI-KJNodes@a3e7a0ed74d89feaad635d11701a1901b74a0654,
nodes/nodes.py) и у авторов SVI (vita-epfl/Stable-Video-Infinity, diffsynth/pipelines/wan_video_svi_pro.py:
`y = torch.concat([anchor_latent, motion_latent, padding])`); нули — в пространстве модели (`process_out`).
Опыт E3 (RTX PRO 4500, эталон GBRX, LoRA SVI v2 PRO high/low 1,0): 10 с кусками — 360 с работы против 516 с
одним проходом.
"""

import torch

import comfy.latent_formats
import comfy.model_management
import node_helpers


class NastiaSVIProCond:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "length": ("INT", {"default": 81, "min": 1, "max": 4096, "step": 4}),
                "anchor_samples": ("LATENT",),
                "motion_latent_count": ("INT", {"default": 1, "min": 0, "max": 128}),
            },
            "optional": {"prev_samples": ("LATENT",)},
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "apply"
    CATEGORY = "nastia/video"

    def apply(self, positive, negative, length, anchor_samples, motion_latent_count, prev_samples=None):
        anchor = anchor_samples["samples"].clone()
        batch, channels, _frames, height, width = anchor.shape
        total = (length - 1) // 4 + 1
        empty = torch.zeros([batch, 16, total, height, width], device=comfy.model_management.intermediate_device())
        if prev_samples is None or motion_latent_count == 0:
            cond = anchor
        else:
            motion = prev_samples["samples"][:, :, -motion_latent_count:].clone().to(device=anchor.device, dtype=anchor.dtype)
            cond = torch.cat([anchor, motion], dim=2)
        pad = torch.zeros(1, channels, total - cond.shape[2], height, width, dtype=anchor.dtype, device=anchor.device)
        pad = comfy.latent_formats.Wan21().process_out(pad)
        cond = torch.cat([cond, pad], dim=2)
        mask = torch.ones((1, 1, total, height, width), device=anchor.device, dtype=anchor.dtype)
        mask[:, :, :1] = 0.0
        positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": cond, "concat_mask": mask})
        negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": cond, "concat_mask": mask})
        return (positive, negative, {"samples": empty})
