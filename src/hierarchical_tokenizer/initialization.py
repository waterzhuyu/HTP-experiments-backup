"""Train-only residual k-means initialization, separate from the RQ objective."""
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans


@torch.no_grad()
def initialize_rq(quantizer, latent, seed=42):
    residual=latent.detach().float().cpu().numpy().copy()
    initial=residual.copy()
    before=quantizer(latent)[0]
    details=[]
    for layer,book in enumerate(quantizer.codebooks):
        if len(residual)<book.n_embed:
            raise ValueError("Initialization pool is smaller than a codebook")
        fit=MiniBatchKMeans(n_clusters=book.n_embed,random_state=seed+layer,
            n_init=1,batch_size=1024,max_iter=50,reassignment_ratio=0.0)
        assignment=fit.fit_predict(residual)
        centers=fit.cluster_centers_.astype(np.float32)
        book.codebook.weight.copy_(torch.as_tensor(centers,device=latent.device))
        residual-=centers[assignment]
        details.append(dict(layer=layer+1,K=book.n_embed,fit_samples=len(initial)))
    after=quantizer(latent)[0]
    quantizer.reset_codebook_hit()
    return dict(method="train_only_sequential_residual_minibatch_kmeans",seed=seed,
        samples=len(initial),layers=details,
        before_mse=float(((before-latent)**2).mean()),
        after_mse=float(((after-latent)**2).mean()))

