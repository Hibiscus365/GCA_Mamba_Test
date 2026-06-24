import math
import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import ViTModel, BlipTextModel
from peft import get_peft_model


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class CrossAttentionFusion(nn.Module):
    def __init__(self, hidden_dim=768, num_heads=8, dropout=0.1):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, text_embeds, image_embeds, text_att_mask=None):
        """
        text_embeds:  [B, T, 768]
        image_embeds: [B, N, 768]
        text attends to image
        """

        attended_text, attn_weights = self.cross_attn(
            query=text_embeds,
            key=image_embeds,
            value=image_embeds,
            need_weights=False
        )

        x = self.norm1(text_embeds + attended_text)
        x = self.norm2(x + self.ffn(x))

        return x


class GatedCrossAttentionFusion(nn.Module):
    def __init__(self, hidden_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.gate_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, text_embeds, image_embeds, text_att_mask=None):
        """
        text_embeds:  [B, T, 768]
        image_embeds: [B, N, 768]
        The text tokens attend to the image tokens first.
        Then a learnable gate controls how much visual information is fused.
        """
        attended_text, attn_weights = self.cross_attn(
            query=text_embeds,
            key=image_embeds,
            value=image_embeds,
            need_weights=False
        )
        gate_input = torch.cat([text_embeds, attended_text], dim=-1)
        gate = self.gate_layer(gate_input)
        gated_fusion = gate * attended_text + (1 - gate) * text_embeds
        x = self.norm1(text_embeds + gated_fusion)
        x = self.norm2(x + self.ffn(x))
        return x

import torch
import torch.nn as nn
from mamba_ssm import Mamba

class GatedCrossAttentionBranch(nn.Module):
    """
    GCA branch without FFN.
    This branch performs explicit text-image interaction using gated cross-attention.
    The final FFN is left to the hybrid fusion module.
    """

    def __init__(self, hidden_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.gate_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_embeds, image_embeds, text_att_mask=None):
        """
        text_embeds:  [B, T, D]
        image_embeds: [B, N, D]
        """

        attended_text, _ = self.cross_attn(
            query=text_embeds,
            key=image_embeds,
            value=image_embeds,
            need_weights=False
        )

        gate_input = torch.cat([text_embeds, attended_text], dim=-1)
        gate = self.gate_layer(gate_input)
        gated_fusion = gate * attended_text + (1.0 - gate) * text_embeds
        x = self.norm(text_embeds + gated_fusion)

        return x
    
class GCAMambaFusion(nn.Module):
    """
    Gated Cross-Attention + Mamba Hybrid Fusion Module.

    Main idea:
        1. GCA first aligns text tokens with image tokens.
        2. Mamba then processes image tokens and GCA-aligned text tokens as a joint sequence.
        3. A hybrid gate combines GCA representation and Mamba representation.
        4. A final FFN is applied once after fusion.
    """

    def __init__(
        self,
        hidden_dim=768,
        num_heads=4,
        dropout=0.1,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2
    ):
        super().__init__()

        # GCA alignment branch
        self.gca_branch = GatedCrossAttentionBranch(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Modality embeddings
        self.text_modality = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.image_modality = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # Mamba joint sequence modelling branch
        self.mamba = Mamba(
            d_model=hidden_dim,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand
        )

        self.mamba_norm = nn.LayerNorm(hidden_dim)

        # Hybrid gate
        self.hybrid_gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.hybrid_gate_act = nn.Sigmoid()

        # Initialize gate to slightly prefer GCA at the beginning
        nn.init.constant_(self.hybrid_gate_linear.bias, 1.0)

        # Learnable scale for Mamba contribution
        self.mamba_scale = nn.Parameter(torch.tensor(0.1))

        # Final FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )

        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_embeds, image_embeds, text_att_mask=None):
        """
        text_embeds:  [B, T, D]
        image_embeds: [B, N, D]

        return:
            fused_text: [B, T, D]
        """

        text_len = text_embeds.size(1)

        # 1. GCA alignment
        gca_fused = self.gca_branch(text_embeds, image_embeds)

        # 2. Mamba joint multimodal fusion
        text_input = gca_fused + self.text_modality
        image_input = image_embeds + self.image_modality

        joint_seq = torch.cat([image_input, text_input], dim=1)

        mamba_out = self.mamba(joint_seq)
        joint_seq = self.mamba_norm(joint_seq + mamba_out)

        mamba_fused = joint_seq[:, -text_len:, :]

        # 3. Hybrid fusion
        gate_input = torch.cat([gca_fused, mamba_fused], dim=-1)
        gate = self.hybrid_gate_act(self.hybrid_gate_linear(gate_input))

        hybrid_fused = gate * gca_fused + (1.0 - gate) * mamba_fused

        # 4. Stabilized Mamba contribution
        fused_text = gca_fused + self.mamba_scale * (hybrid_fused - gca_fused)

        # 5. Final FFN
        fused_text = self.final_norm(
            fused_text + self.ffn(fused_text)
        )

        return fused_text


class MedVQA(nn.Module):
    def __init__(self, peft_config=None):
        super(MedVQA, self).__init__()

        # visual encoder
        model_name = "google/vit-base-patch16-224-in21k"
        self.visual_encoder = ViTModel.from_pretrained(model_name)

        # Freeze all parameters in visual encoder
        for param in self.visual_encoder.parameters():
            param.requires_grad = False

        # tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token  # end of string

        # gpt2 decoder
        gpt = GPT2LMHeadModel.from_pretrained('gpt2')
        self.gpt = get_peft_model(gpt, peft_config)
        # self.gpt.print_trainable_parameters()  # Verify trainable LoRA parameters
        self.fusion = GCAMambaFusion(
            hidden_dim=768,
            num_heads=4,
            dropout=0.1,
            mamba_d_state=16,
            mamba_d_conv=4,
            mamba_expand=2
        )

    def forward(self, image, qa_inputs_ids, qa_att_mask):
        image_embeds = self.visual_encoder(image).last_hidden_state
        # [B, 197, 768]

        text_embeds = self.gpt.get_input_embeddings()(qa_inputs_ids)
        # [B, T, 768]

        fused_embeds = self.fusion(
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_att_mask=qa_att_mask
        )
        # [B, T, 768]

        gpt_output = self.gpt(
            inputs_embeds=fused_embeds,
            attention_mask=qa_att_mask
        )
        return gpt_output.logits
