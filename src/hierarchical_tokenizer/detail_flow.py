"""Small masked temporal conditional-flow head for local trajectory offsets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pack_sequences(rows):
    blocks=[b for row in rows for b in row['blocks']]
    lengths=[len(b['hidden']) for b in blocks];n=max(lengths)
    x=torch.zeros(len(blocks),n,64);target=torch.zeros(len(blocks),n,2);mask=torch.zeros(len(blocks),n,dtype=torch.bool)
    for i,(b,k) in enumerate(zip(blocks,lengths,strict=True)):
        x[i,:k]=torch.from_numpy(b['hidden']);target[i,:k]=torch.from_numpy(b['target_local']);mask[i,:k]=True
    return x,target,mask


def conditional_path(target,noise,t,sigma_min=.01):
    t=t[:,None,None]
    return (1-(1-sigma_min)*t)*noise+t*target,target-(1-sigma_min)*noise


class TemporalFlowHead(nn.Module):
    def __init__(self,seed=42,width=64,steps=32,sigma_min=.01):
        super().__init__();self.steps=steps;self.sigma_min=sigma_min
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.input=nn.Conv1d(67,width,3,padding=1)
            self.middle=nn.Conv1d(width,width,3,padding=1)
            self.output=nn.Conv1d(width,2,1)
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def velocity(self,features,state,t,mask):
        keep=mask[:,None,:]
        time=t[:,None,None].expand(-1,features.shape[1],1)
        x=torch.cat([features,state,time],dim=-1).transpose(1,2)*keep
        x=F.silu(self.input(x))*keep;x=F.silu(self.middle(x))*keep
        return (self.output(x)*keep).transpose(1,2)

    def loss(self,features,target,mask,generator):
        t=torch.rand(len(features),generator=generator,dtype=features.dtype,device=features.device)
        noise=torch.randn(target.shape,generator=generator,dtype=features.dtype,device=features.device)
        state,velocity=conditional_path(target,noise,t,self.sigma_min)
        prediction=self.velocity(features,state,t,mask)
        return F.mse_loss(prediction[mask],velocity[mask])

    @torch.no_grad()
    def integrate(self,features,noise,mask):
        state=noise.clone()*mask[:,:,None]
        for i in range(self.steps):
            t=features.new_full((len(features),),i/self.steps)
            state=(state+self.velocity(features,state,t,mask)/self.steps)*mask[:,:,None]
        return state

    @torch.no_grad()
    def sample(self,features,mask,generator):
        noise=torch.randn((*features.shape[:2],2),generator=generator,dtype=features.dtype,device=features.device)
        return self.integrate(features,noise,mask)

    @torch.no_grad()
    def antithetic_mean(self,features,mask,generator,pairs=4):
        result=torch.zeros((*features.shape[:2],2),dtype=features.dtype,device=features.device)
        for _ in range(pairs):
            noise=torch.randn(result.shape,generator=generator,dtype=features.dtype,device=features.device)
            result+=self.integrate(features,noise,mask)+self.integrate(features,-noise,mask)
        return result/(2*pairs)
