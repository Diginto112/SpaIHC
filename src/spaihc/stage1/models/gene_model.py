from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from spaihc.stage1.models.components import create_mlp


class PlanarFlow(nn.Module):
    """Planar normalizing flow layer: z -> z' = z + u * tanh(w^T z + b)."""
    def __init__(self, dim):
        super(PlanarFlow, self).__init__()
        self.u = nn.Parameter(torch.randn(dim) * 0.01)
        self.w = nn.Parameter(torch.randn(dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(1))
    
    def forward(self, z):
        """
        z: Tensor of shape (N, dim) representing latent samples.
        Returns: z_transformed, log_abs_det_jacobian (per sample).
        """
        w_dot_z = torch.sum(z * self.w.unsqueeze(0), dim=1, keepdim=True) + self.b  # (N, 1)
        
        # tanh activation
        activation = torch.tanh(w_dot_z)  # (N, 1)
        
        # Transform: z' = z + u * tanh(w^T z + b)
        z_transformed = z + self.u.unsqueeze(0) * activation  # (N, dim)
        
        phi_prime = 1 - activation**2  # (N, 1)
        u_dot_w = torch.sum(self.u * self.w)  # scalar
        
        # log |det(J)| = log |1 + ψ^T u| where ψ = φ'(w^T z + b) * w
        log_abs_det = torch.log(torch.abs(1 + phi_prime.squeeze(1) * u_dot_w) + 1e-8)  # (N,)
        
        return z_transformed, log_abs_det


class GeneVAE(nn.Module):
    def __init__(self, 
                 in_dim=2000, 
                 latent_dim=512, 
                 hidden_dims=[1024, 512], 
                 dropout: float = 0.0,
                 dec_dropout: float = 0.4,
                 n_flows=3,
                 mask_ratio: float = 0.0,
                 projection_head: str = None,
                 dec_batch_norm: bool = False, 
                 ):
        super().__init__()
        
        self.mask_ratio = mask_ratio
        # Encoder
        encoder_layers = []
        prev_dim = in_dim
        for hd in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hd))
            encoder_layers.append(nn.BatchNorm1d(hd))
            encoder_layers.append(nn.ReLU(inplace=True))
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = hd
        self.encoder = nn.Sequential(*encoder_layers)
        
        if projection_head == 'linear': 
            self.projection_head = nn.Linear(latent_dim, latent_dim)
        elif projection_head == 'mlp':
            self.projection_head = create_mlp(in_dim=latent_dim, 
                                                out_dim=latent_dim, 
                                                batch_norm=False)
        else: 
            self.projection_head = None
        
        # add normalizing flows
        self.flows = nn.ModuleList([PlanarFlow(latent_dim) for _ in range(n_flows)])
        
        # Latent mean and log-variance
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hd in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hd))
            decoder_layers.append(nn.ReLU(inplace=True))
            prev_dim = hd
            if dec_batch_norm: 
                decoder_layers.append(nn.BatchNorm1d(hd))
        decoder_layers.append(nn.Dropout(dec_dropout))
        
        decoder_layers.append(nn.Linear(prev_dim, in_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
        

    def reparameterize(self, mu, logvar):
        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std



    def forward(self, x, projection: bool = False):
        
        # Optional Masking
        if self.mask_ratio > 0.0 and self.training: 
            # create random 0-mask for `mask_ratio` fraction of genes
            mask = (torch.rand_like(x) < self.mask_ratio)
            # x = x * mask
            x = x.masked_fill(mask, 0.0) # set masked genes to 0
            
            assert (x[mask].sum() == 0.0), "Masked genes should be set to 0"
        else: 
            mask = torch.zeros_like(x).bool() # during inference, use all genes    
    
    
        # Encode
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        # Reparameterize
        z = self.reparameterize(mu, logvar)
        
        total_log_det = torch.zeros(z.size(0), device=z.device)  # Initialize per batch
        
        if len(self.flows) > 0: 
            for flow in self.flows: 
                z, log_det = flow(z)
                total_log_det += log_det
    
        
        y = self.decoder(z)
        
        if self.projection_head is not None: 
            z_proj = self.projection_head(z)
        if projection: 
            z = z_proj if self.projection_head is not None else z
        
        return {
            'z': z, 
            'y': y,
            'mu': mu,
            'logvar': logvar,
            'total_log_det': total_log_det,
            'mask': mask,
        }
    
    def compute_loss(self, outputs: Dict, x_gene: torch.tensor, beta: float = 0.0):

        logvar = outputs['logvar']
        mu = outputs['mu']
        total_log_det = outputs['total_log_det']
        y_gene = outputs['y'] # reconstructed genes
        # x_gene = outputs['x'] # original input genes
        mask = outputs['mask']
        
        scale_factor = 10
        if mask.any(): 
            assert (x_gene[mask].sum() > 0.0)
            # masked reconstruction loss
            mlm = F.mse_loss(y_gene[mask], x_gene[mask], reduction='mean')
        else: 
            mlm = torch.tensor(0.)
            
        
                
        # base KL: KL[q_0(z_0) || N(0,I)]
        base_kl = 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1. - logvar, dim=1)  # (batch_size,)
        
        # With flows: KL[q_K(z_K) || N(0,I)] = KL[q_0(z_0) || N(0,I)] - sum(log|det(J_i)|)
        kl_divergence = torch.mean(base_kl - total_log_det)  # Average over batch
        
        # model_loss = (beta * kl_divergence) + mlm
        
        loss_dict = {
            'kl_loss': beta * kl_divergence, 
            'mlm': mlm * scale_factor,
        }
        
        return loss_dict
