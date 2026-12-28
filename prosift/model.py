"""Checkpoint-compatible ProSift projection and gated ligand fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProteinProjectionHead(nn.Module):
    def __init__(self, input_dim=1280, output_dim=256, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class FingerprintEncoder(nn.Module):
    def __init__(self, fp_dim=1024, output_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    def __init__(self, bert_dim=768, fp_dim=512, output_dim=256, hidden_dim=512, dropout=0.1):
        super().__init__()

        self.bert_transform = nn.Sequential(
            nn.Linear(bert_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        self.fp_transform = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        self.gate_net = nn.Sequential(
            nn.Linear(bert_dim + fp_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, bert_feat, fp_feat):
        b_proj = self.bert_transform(bert_feat)
        f_proj = self.fp_transform(fp_feat)

        combined = torch.cat([bert_feat, fp_feat], dim=-1)
        g = self.gate_net(combined)

        return g * b_proj + (1 - g) * f_proj


class MultiModalBioCLIP(nn.Module):
    def __init__(
        self, projection_dim: int = 256, fp_dim: int = 1024, prot_input_dim: int = 1280
    ):
        super().__init__()
        self.projection_dim = projection_dim
        self.bert_hidden_dim = 768

        self.prot_projection = ProteinProjectionHead(
            input_dim=prot_input_dim,
            output_dim=projection_dim,
            hidden_dim=512,
            dropout=0.1
        )

        self.fp_encoder = FingerprintEncoder(
            fp_dim=fp_dim,
            output_dim=512,
            dropout=0.1
        )

        self.fusion_layer = GatedFusion(
            bert_dim=self.bert_hidden_dim,
            fp_dim=512,
            output_dim=projection_dim,
            dropout=0.1
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * 2.3025)

    def encode_ligand_multimodal(self, bert_feat, fp_tensor):
        fp_feat = self.fp_encoder(fp_tensor)
        fused_emb = self.fusion_layer(bert_feat, fp_feat)
        return F.normalize(fused_emb, dim=-1)

    def forward(self, prot_feat, pos_bert_feat, pos_fp, neg_bert_feat=None, neg_fps=None):
        prot_emb = self.prot_projection(prot_feat)
        prot_emb = F.normalize(prot_emb, dim=-1)

        pos_emb = self.encode_ligand_multimodal(pos_bert_feat, pos_fp)

        if neg_bert_feat is not None and neg_fps is not None:
            batch_size, num_negs, _ = neg_bert_feat.shape

            flat_neg_bert = neg_bert_feat.view(-1, self.bert_hidden_dim)
            flat_neg_fp = neg_fps.view(-1, neg_fps.size(-1))

            flat_neg_emb = self.encode_ligand_multimodal(flat_neg_bert, flat_neg_fp)
            neg_embs = flat_neg_emb.view(batch_size, num_negs, -1)

            logit_scale = torch.clamp(self.logit_scale.exp(), max=30.0)

            return prot_emb, pos_emb, neg_embs, logit_scale
        return torch.matmul(prot_emb, pos_emb.T)


ProSiftModel = MultiModalBioCLIP
