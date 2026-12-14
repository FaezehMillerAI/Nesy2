"""Vision-T5 model architecture for CXR report generation (Ticket A1-05).

Architecture:
- Visual Encoder: DenseNet-121 (CheXpert initialized).
- Language Decoder: T5 (small or base).
- Visual-to-Text Projection: Linear projection mapping 1024-dim features to T5 embedding dimension.
- Classification Head: 14-class CheXpert multi-label head for auxiliary loss λ_cls.
- Supports freeze_encoder=True (g0_frozen) vs trainable denseblock4 (g0_unfrozen).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torchvision.models import DenseNet121_Weights, densenet121
from transformers import T5ForConditionalGeneration

log = logging.getLogger("nesyv.generators.g0.model")


class VisionT5Model(nn.Module):
    """Vision-T5 multimodal encoder-decoder model for CXR report generation."""

    def __init__(
        self,
        t5_model_name: str = "t5-small",
        freeze_encoder: bool = True,
        trainable_blocks: list[str] | None = None,
        num_classes: int = 14,
    ) -> None:
        super().__init__()
        self.freeze_encoder = freeze_encoder
        self.num_classes = num_classes

        # 1. Visual Encoder (DenseNet-121)
        weights = DenseNet121_Weights.DEFAULT
        densenet = densenet121(weights=weights)
        self.encoder_features = densenet.features

        if freeze_encoder:
            for param in self.encoder_features.parameters():
                param.requires_grad = False
            log.info("G0: Visual encoder is fully FROZEN (g0_frozen).")
        else:
            # Unfreeze denseblock4 and norm5
            trainable_blocks = trainable_blocks or ["denseblock4", "norm5"]
            for name, child in self.encoder_features.named_children():
                if name in trainable_blocks:
                    for param in child.parameters():
                        param.requires_grad = True
                else:
                    for param in child.parameters():
                        param.requires_grad = False
            log.info(
                "G0: Visual encoder is UNFROZEN on blocks: %s (g0_unfrozen).", trainable_blocks
            )

        # 2. Text Decoder (T5)
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        d_model = self.t5.config.d_model

        # 3. Multimodal Projection Layer
        self.proj = nn.Linear(1024, d_model)

        # 4. Multi-label CheXpert Classification Head (for λ_cls)
        self.classifier = nn.Linear(1024, num_classes)

    def extract_image_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract spatial grid features and global pooled feature from DenseNet-121.

        Args:
            images: Tensor of shape (B, C, H, W)

        Returns:
            grid_tokens: Tensor of shape (B, 49, d_model) for cross-attention
            cls_logits: Tensor of shape (B, 14) for CheXpert auxiliary loss
        """
        feats = self.encoder_features(images)  # (B, 1024, 7, 7) for 224x224
        b, c, h, w = feats.shape

        # Global average pool for classification head
        pooled = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1)).view(b, c)
        cls_logits = self.classifier(pooled)

        # Reshape to sequence of tokens: (B, H*W, 1024) -> (B, H*W, d_model)
        grid = feats.flatten(2).transpose(1, 2)  # (B, 49, 1024)
        grid_tokens = self.proj(grid)
        return grid_tokens, cls_logits

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with multimodal cross-attention and auxiliary classification."""
        img_tokens, cls_logits = self.extract_image_features(images)

        # Combine text input embeddings (if indication provided) with visual tokens
        if input_ids is not None:
            text_embeds = self.t5.shared(input_ids)
            encoder_hidden = torch.cat([img_tokens, text_embeds], dim=1)
        else:
            encoder_hidden = img_tokens

        # Pass encoder_outputs as BaseModelOutput to T5 decoder
        from transformers.modeling_outputs import BaseModelOutput

        enc_output = BaseModelOutput(last_hidden_state=encoder_hidden)
        outputs = self.t5(
            encoder_outputs=enc_output,
            labels=labels,
        )

        return {
            "lm_loss": outputs.loss,
            "logits": outputs.logits,
            "cls_logits": cls_logits,
        }

    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        max_length: int = 150,
        num_beams: int = 4,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        """Autoregressive beam search decoding."""
        from transformers.modeling_outputs import BaseModelOutput

        img_tokens, _ = self.extract_image_features(images)
        if input_ids is not None:
            text_embeds = self.t5.shared(input_ids)
            encoder_hidden = torch.cat([img_tokens, text_embeds], dim=1)
        else:
            encoder_hidden = img_tokens

        decoder_start_id = (
            self.t5.config.decoder_start_token_id
            if self.t5.config.decoder_start_token_id is not None
            else self.t5.config.pad_token_id
        )

        enc_output = BaseModelOutput(last_hidden_state=encoder_hidden)
        return self.t5.generate(
            encoder_outputs=enc_output,
            decoder_start_token_id=decoder_start_id,
            bos_token_id=decoder_start_id,
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
        )
