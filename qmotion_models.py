"""Learnable recurrent QMotion-Sign encoder and five classifier backbones."""
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def quat_mul(a, b):
    """Hamilton product a*b; apply rotation b first, then a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,
                        aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx,
                        aw*bz+ax*by-ay*bx+az*bw), dim=-1)


def rotations(theta):
    """Quaternion for Rz(theta_z) Ry(theta_y) Rx(theta_x)."""
    x,y,z = (theta*.5).unbind(-1)
    cx,sx = x.cos(),x.sin()
    cy,sy = y.cos(),y.sin()
    cz,sz = z.cos(),z.sin()
    return torch.stack((cz*cy*cx+sz*sy*sx, cz*cy*sx-sz*sy*cx,
                        cz*sy*cx+sz*cy*sx, sz*cy*cx-cz*sy*sx), dim=-1)


def ragged_product(q, lengths):
    """Chronological associative tree reduction; no temporal padding/resampling."""
    lens = np.asarray(lengths, dtype=np.int64)
    if np.any(lens < 1) or int(lens.sum()) != len(q):
        raise ValueError("Invalid packed sequence lengths")
    while int(lens.max()) > 1:
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        first = np.concatenate([np.arange(s,s+n,2,dtype=np.int64)
                                for s,n in zip(starts,lens)])
        new_lens = (lens+1)//2
        right = np.minimum(first+1,np.repeat(starts+lens-1,new_lens))
        left_q = q.index_select(0, torch.as_tensor(first,device=q.device,dtype=torch.long))
        right_q = q.index_select(0, torch.as_tensor(right,device=q.device,dtype=torch.long))
        odd = torch.as_tensor(first==right,device=q.device).view(-1,1,1)
        q = torch.where(odd,left_q,quat_mul(right_q,left_q))
        lens = new_lens
    return q


class BlochEncoder(nn.Module):
    """21J learnable parameters: A,B (J x 3 x 3), c (J x 3)."""
    def __init__(self,joints,chunk=8):
        super().__init__()
        self.chunk = int(chunk)
        self.A = nn.Parameter(torch.eye(3).repeat(joints,1,1))
        self.B = nn.Parameter(torch.eye(3).repeat(joints,1,1))
        self.c = nn.Parameter(torch.zeros(joints,3))

    def encode_packed(self, packed, lengths):
        starts = torch.as_tensor(np.r_[0,np.cumsum(lengths)[:-1]],
                                 device=packed.device,dtype=torch.long)
        theta = torch.einsum("tji,jki->tjk",packed,self.A)
        initial = torch.einsum("bji,jki->bjk",packed.index_select(0,starts),self.B)+self.c
        theta = theta.index_copy(0,starts,initial)
        q = ragged_product(rotations(theta),lengths)
        # Exact SO(3) equivalent with a final correction for numerical drift.
        q = q / q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        w,x,y,z = q.unbind(-1)
        return torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)), dim=-1)

    def forward(self, sequences):
        features = []
        for i in range(0,len(sequences),self.chunk):
            chunk = sequences[i:i+self.chunk]
            lens = tuple(len(x) for x in chunk)
            packed = torch.cat([torch.cat((a[:1],a[1:]-a[:-1]),dim=0)
                                for a in chunk],dim=0)
            def fn(inp, lengths=lens):
                return self.encode_packed(inp,lengths)
            if self.training and torch.is_grad_enabled():
                features.append(checkpoint(fn,packed,use_reentrant=False))
            else:
                features.append(fn(packed))
        return torch.cat(features,dim=0)


class ANN(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(d,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,c))
    def forward(self,x): return self.net(x)


class MLP(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        layers=[nn.Flatten()]
        for w in (512,256,128):
            layers.extend((nn.Linear(d,w),nn.BatchNorm1d(w),nn.ReLU(),nn.Dropout(.3)))
            d=w
        self.net=nn.Sequential(*layers,nn.Linear(d,c))
    def forward(self,x): return self.net(x)


class ResidualMLPBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(512,1024),nn.GELU(),nn.Dropout(.2),nn.Linear(1024,512))
    def forward(self,x): return x+self.f(x)


class ResMLP(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(d,512),nn.GELU(),
                               *[ResidualMLPBlock() for _ in range(3)],
                               nn.Dropout(.2),nn.Linear(512,c))
    def forward(self,x): return self.net(x)


class ConvResidual(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.f=nn.Sequential(nn.Conv1d(cin,cout,3,padding=1,bias=False),nn.BatchNorm1d(cout),nn.ReLU(),
                             nn.Conv1d(cout,cout,3,padding=1,bias=False),nn.BatchNorm1d(cout))
        self.skip=nn.Identity() if cin==cout else nn.Sequential(nn.Conv1d(cin,cout,1,bias=False),nn.BatchNorm1d(cout))
    def forward(self,x): return torch.relu(self.f(x)+self.skip(x))


class ResNet1D(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.stem=nn.ModuleList([nn.Conv1d(3,128,k,padding=k//2,bias=False) for k in (3,5,7)])
        self.bn=nn.BatchNorm1d(128)
        self.blocks=nn.Sequential(ConvResidual(128,128),ConvResidual(128,128),
                                   ConvResidual(128,256),ConvResidual(256,256))
        self.drop=nn.Dropout(.3); self.out=nn.Linear(256,c)
    def forward(self,x):
        x=x.transpose(1,2)
        x=torch.relu(self.bn(sum(m(x) for m in self.stem)))
        return self.out(self.drop(self.blocks(x).mean(dim=-1)))


class JointTransformer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.proj=nn.Linear(3,64)
        layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=256,
                                         dropout=.3,activation="gelu",batch_first=True)
        self.enc=nn.TransformerEncoder(layer,num_layers=4)
        self.out=nn.Linear(64,c)
    def forward(self,x):
        return self.out(self.enc(self.proj(x)).mean(dim=1))


class QMotionModel(nn.Module):
    def __init__(self,name,joints,classes,chunk=8):
        super().__init__()
        self.encoder=BlochEncoder(joints,chunk)
        self.classifier={"ANN":lambda:ANN(3*joints,classes),
                         "MLP":lambda:MLP(3*joints,classes),
                         "ResMLP":lambda:ResMLP(3*joints,classes),
                         "1D-ResNet":lambda:ResNet1D(classes),
                         "1D-Transformer":lambda:JointTransformer(classes)}[name]()
    def forward(self,sequences):
        f=self.encoder(sequences)
        return self.classifier(f),f


def infidelity_triplet(features, labels, signers, margin):
    """Hardest cross-signer positive and closest different-sign negative."""
    flat=features.flatten(1)
    # Mean pure-state infidelity ||r_i-r_j||^2/(4J).
    d=torch.cdist(flat,flat,p=2).square()/(4*features.shape[1])
    pos=(labels[:,None]==labels[None,:]) & (signers[:,None]!=signers[None,:])
    neg=labels[:,None]!=labels[None,:]
    good=pos.any(1)&neg.any(1)
    if not bool(good.all()):
        raise ValueError("Batch lacks cross-signer positive or different-class negative")
    hard_pos=d.masked_fill(~pos,-torch.inf).max(1).values
    hard_neg=d.masked_fill(~neg,torch.inf).min(1).values
    return torch.relu(hard_pos-hard_neg+margin).mean()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def verify_encoder_math(device):
    """Compare the associative quaternion reducer with sequential RzRyRx matrices."""
    torch.manual_seed(11)
    theta=torch.randn(12,3,3,device=device)*.5
    lengths=(1,4,7)
    q=ragged_product(rotations(theta),lengths)
    q=q/q.norm(dim=-1,keepdim=True)
    w,x,y,z=q.unbind(-1)
    actual=torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),dim=-1)
    expected=[]; offset=0
    for length in lengths:
        r=torch.zeros(3,3,device=device); r[:,2]=1
        for t in theta[offset:offset+length]:
            ax,ay,az=t.unbind(-1)
            cx,sx=ax.cos(),ax.sin(); cy,sy=ay.cos(),ay.sin(); cz,sz=az.cos(),az.sin()
            matrix=torch.stack((cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,
                                sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,
                                -sy,cy*sx,cy*cx),dim=-1).reshape(3,3,3)
            r=(matrix@r.unsqueeze(-1)).squeeze(-1)
        expected.append(r); offset+=length
    error=float((actual-torch.stack(expected)).abs().max())
    if error > 2e-5: raise RuntimeError(f"Encoder rotation equivalence test failed: {error}")
    return error
