"""Road-local detail heads with a normalized Gaussian AR(1) likelihood.

This module alone is not an experiment: frozen feature extraction, training,
GPS reconstruction and evaluation must supply the documented alignment.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tangent_basis(coords_m,fractions):
    """Columns are forward tangent and left normal at clipped road fractions."""
    coords=np.asarray(coords_m,dtype=np.float64)
    if coords.ndim!=2 or coords.shape[1]!=2 or len(coords)<2:raise ValueError('Invalid road polyline')
    delta=np.diff(coords,axis=0);length=np.linalg.norm(delta,axis=1);live=length>1e-10
    if not live.any():raise ValueError('Zero-length road')
    delta=delta[live];length=length[live];cumulative=np.cumsum(length)
    s=np.clip(np.asarray(fractions,dtype=np.float64),0,1)*cumulative[-1]
    index=np.searchsorted(cumulative,s,side='right').clip(0,len(length)-1)
    tangent=delta[index]/length[index,None]
    normal=np.stack([-tangent[...,1],tangent[...,0]],axis=-1)
    return np.stack([tangent,normal],axis=-1)


class LocalDetailHead(nn.Module):
    """Predict tangent/normal offsets normalized by 30 metres, no GPS anchors."""
    def __init__(self,kind,source_trunk=None,seed=42):
        super().__init__()
        if kind not in {'regression','gaussian','ar1'}:raise ValueError(kind)
        self.kind=kind
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.trunk=nn.Linear(64,256);self.mean=nn.Linear(256,2)
            nn.init.zeros_(self.mean.weight);nn.init.zeros_(self.mean.bias)
            if source_trunk is not None:self.trunk.load_state_dict(source_trunk.state_dict())
            if kind!='regression':
                self.scale=nn.Linear(256,2);nn.init.zeros_(self.scale.weight)
                nn.init.constant_(self.scale.bias,math.log(math.expm1(5/30-.01)))
            if kind=='ar1':self.raw_rho=nn.Parameter(torch.full((2,),math.log(.1/(.99-.1))))

    def forward(self,features):
        h=F.relu(self.trunk(features));mean=self.mean(h)
        sigma=None if self.kind=='regression' else (F.softplus(self.scale(h))+.01).clamp(max=100/30)
        return mean,sigma

    def correlation(self):
        if self.kind=='ar1':return .99*torch.sigmoid(self.raw_rho)
        return self.mean.weight.new_zeros(2)

    def coefficients(self,gap_ratio,reset):
        if gap_ratio.ndim!=1 or reset.shape!=gap_ratio.shape or not bool(reset[0]):
            raise ValueError('Explicit block starts and one gap per point required')
        if not torch.isfinite(gap_ratio).all() or torch.any(gap_ratio<=0):raise ValueError('Gaps must be positive')
        alpha=self.correlation()[None]**gap_ratio[:,None]
        return torch.where(reset[:,None],torch.zeros_like(alpha),alpha)

    def loss(self,features,target,gap_ratio,reset):
        mean,sigma=self(features)
        if target.shape!=mean.shape:raise ValueError('Detail target shape differs')
        if self.kind=='regression':return F.mse_loss(mean,target)
        alpha=self.coefficients(gap_ratio,reset);residual=(target-mean)/sigma
        previous=torch.cat([torch.zeros_like(residual[:1]),residual[:-1]],dim=0)
        variance=1-alpha.square()
        nll=.5*(residual-alpha*previous).square()/variance+sigma.log()+.5*variance.log()+.5*math.log(2*math.pi)
        # Includes the change-of-variable log(sigma) for each normalized offset.
        return nll.mean()

    @torch.no_grad()
    def sample(self,features,gap_ratio,reset,generator):
        mean,sigma=self(features)
        if self.kind=='regression':return mean
        alpha=self.coefficients(gap_ratio,reset)
        noise=torch.randn(mean.shape,dtype=mean.dtype,device=mean.device,generator=generator)
        residual=torch.empty_like(noise);previous=torch.zeros_like(noise[0])
        for i in range(len(noise)):
            previous=alpha[i]*previous+(1-alpha[i].square()).sqrt()*noise[i]
            residual[i]=previous
        return mean+sigma*residual
