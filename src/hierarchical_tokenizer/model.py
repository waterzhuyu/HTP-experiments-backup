"""Reuse HTP CNN/Transformer encoder, decoder, heads and RQ objective.

All modifications are in this adapter: road blocks, masked block pooling,
block-causal context, and explicit seconds-duration conditioning.
"""
import importlib.util
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from .scalar_quantizer import FiniteScalarQuantizer

ROOT=Path(__file__).resolve().parents[2]
# Load leaf modules without importing upstream training entry points.
def upstream(name):
    spec=importlib.util.spec_from_file_location("htp_reference_"+name,ROOT/"third_party/htp/model"/(name+".py"))
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

unet=upstream("unet")
rq=upstream("rq_quant")


def sinusoidal(n, dim, device):
    p=torch.arange(n,device=device).float()[:,None]
    f=torch.exp(torch.arange(0,dim,2,device=device).float()*(-math.log(10000)/dim))
    out=torch.zeros(n,dim,device=device)
    out[:,0::2]=torch.sin(p*f); out[:,1::2]=torch.cos(p*f)
    return out


class BlockRQVAE(nn.Module):
    def __init__(self,road_emb,context_layers=2,dropout=0.1,block_position=True,feature_mode="gps",motion_aux_weight=0.,prior_condition=False,quantizer_type="rq",codebook_size=512,fsq_levels=(8,8,8)):
        super().__init__()
        self.block_position=block_position
        self.encoder=unet.Encoder(ch=64,ch_multi=[1,2,2,4],num_res_blocks=2,dropout=dropout)
        self.pre=nn.Linear(256,64)
        layer=nn.TransformerEncoderLayer(64,4,256,dropout,batch_first=True,activation=F.silu)
        self.context=nn.TransformerEncoder(layer,context_layers,enable_nested_tensor=False)
        self.quantizer=rq.RQBottleneck(256,64,4,[8,4,2,1],0.25)
        self.post=nn.Linear(64,256)
        self.duration_emb=nn.Embedding(16,256)
        self.decoder=unet.Decoder(ch=64,ch_multi=[1,2,2,4],num_res_blocks=2,dropout=dropout,road_dim=128)
        self.road_emb=nn.Embedding.from_pretrained(road_emb.clone(),freeze=False)
        self.road_geo_lin=nn.Linear(2,128)
        road_layer=nn.TransformerEncoderLayer(128,4,512,dropout,batch_first=True,activation=F.silu)
        self.road_context=nn.TransformerEncoder(road_layer,4,enable_nested_tensor=False)
        self.percent_head=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,1))
        self.dxy_head=nn.Sequential(nn.Linear(64,256),nn.ReLU(),nn.Linear(256,2))
        # Replace last so common module initializations retain the same RNG draws.
        if feature_mode in {"local_motion","local_motion_relative"}:
            with torch.random.fork_rng(devices=[]):self.encoder.conv_in=nn.Linear(6,64)
        elif feature_mode!="gps":raise ValueError(feature_mode)
        if not math.isfinite(motion_aux_weight) or motion_aux_weight<0:raise ValueError("Invalid auxiliary weight")
        self.motion_aux_weight=float(motion_aux_weight)
        self.prior_condition=bool(prior_condition)
        if motion_aux_weight>0:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+10000)
                self.motion_head=nn.Sequential(nn.Linear(64+int(self.prior_condition),64),nn.SiLU(),nn.Linear(64,2))
        if self.prior_condition:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+20000)
                self.prior_emb=nn.Linear(1,256)
        self.quantizer_type=quantizer_type
        if quantizer_type not in {"rq","vq","fsq"}:raise ValueError(quantizer_type)
        if quantizer_type!="rq":
            # Replace last; all shared weights and the next RNG draw match RQ.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+30000)
                self.quantizer=(rq.RQBottleneck(codebook_size,64,1,[1],0.25) if quantizer_type=="vq"
                                else FiniteScalarQuantizer(64,fsq_levels))

    @property
    def code_prefixes(self):
        return list("abcd") if self.quantizer_type=="rq" else [self.quantizer_type]

    def layer_vectors(self,codes):
        if self.quantizer_type=="fsq":return [self.quantizer.encode(codes.T)]
        return [book.codebook(codes[:,i]) for i,book in enumerate(self.quantizer.codebooks)]

    def contextualize(self,z,batch):
        b=len(batch["segment_lengths"]); s=batch["segment_count"]
        seq=z.new_zeros(b,s,64)
        seq[batch["owner"],batch["slot"]]=z
        if self.block_position:
            seq=seq+sinusoidal(s,64,z.device)[None]
        padding=torch.arange(s,device=z.device)[None]>=batch["segment_lengths"][:,None]
        causal=torch.triu(torch.ones(s,s,dtype=torch.bool,device=z.device),diagonal=1)
        out=self.context(seq,mask=causal,src_key_padding_mask=padding)
        return out[batch["owner"],batch["slot"]]

    def latent(self,batch):
        enc,lens,parities,mask=self.encoder(batch["x"],batch["lengths"])
        pooled=(enc*mask[:,:,None]).sum(1)/lens[:,None]
        latent=self.contextualize(self.pre(pooled),batch)
        return latent,lens,parities

    def encode(self,batch):
        latent,lens,parities=self.latent(batch)
        quant,codes,qloss,info=self.quantizer(latent)
        return quant,codes,qloss,info,lens,parities

    def decode(self,quant,batch,lens,parities):
        maxlen=int(lens.max())
        mask=torch.arange(maxlen,device=quant.device)[None]<lens[:,None]
        z=self.post(quant)+self.duration_emb(batch["duration"])
        if self.prior_condition:z=z+self.prior_emb(batch["speed_prior"])
        z=(z[:,None,:]+sinusoidal(maxlen,256,quant.device)[None])*mask[:,:,None]
        geo=batch["road_geo"]
        geo_mask=torch.arange(geo.shape[1],device=geo.device)[None]<batch["road_geo_lengths"][:,None]
        geo_emb=(self.road_geo_lin(geo)*geo_mask[:,:,None]).sum(1)/batch["road_geo_lengths"][:,None]
        road=(self.road_emb(batch["roads"])+geo_emb)[:,None,:]
        road=self.road_context(road)
        road_mask=torch.ones(len(road),1,1,dtype=torch.bool,device=road.device)
        decoded,point_mask=self.decoder(z,lens,parities,road,road_mask)
        return self.percent_head(decoded).squeeze(-1),self.dxy_head(decoded),point_mask

    def forward(self,batch):
        quant,codes,qloss,info,lens,parities=self.encode(batch)
        percent,dxy,mask=self.decode(quant,batch,lens,parities)
        ploss=F.mse_loss(percent[mask],batch["percent"][mask])
        dloss=F.mse_loss(dxy[mask],batch["dxy"][mask])
        mloss=quant.sum()*0;motion=None
        if self.motion_aux_weight>0:
            motion=self.motion_head(torch.cat([quant,batch["speed_prior"]],dim=-1) if self.prior_condition else quant)
            valid=batch["motion_seconds"]>0
            if valid.any():mloss=F.mse_loss(motion[valid],batch["motion_target"][valid])
        return dict(loss=ploss+dloss+qloss+self.motion_aux_weight*mloss,
            percent_loss=ploss,dxy_loss=dloss,quant_loss=qloss,motion_aux_loss=mloss,
            motion_prediction=motion,percent=percent,dxy=dxy,mask=mask,codes=codes,info=info)

