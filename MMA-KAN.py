from __future__ import annotations
import argparse, copy, json, math, os, random, re, warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")


DATA_ROOT = Path(r"E:/Omicdatawork/dataset/KIPAN")
DEFAULT_OUT = DATA_ROOT / "results" / "mma_kan"
FILES = {
    "rna": "rna.csv",
    "meth": "meth.csv",
    "mirna": "mirna.csv",
    "labels": "labels.csv",
    "hallmark": "h.all.v2026.1.Hs.symbols.gmt",
    "cpg_gene": "meth_cpg_gene.csv",
    "mirna_target": "mirna_target_gene.csv",
}


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def read_feature_csv(path):
    path = Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.shape[1] < 2: raise ValueError(f"{path} needs sample ID + features.")
    df.iloc[:, 0] = df.iloc[:, 0].astype(str)
    df = df.set_index(df.columns[0])
    df = df.loc[:, ~df.columns.duplicated()]
    for c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(axis=1, how="all")

def read_labels(path):
    df = pd.read_csv(path)
    if df.shape[1] < 2: raise ValueError(f"{path} needs sample ID + label.")
    s = df.set_index(df.columns[0])[df.columns[1]]
    s.index = s.index.astype(str)
    return s

def intersect_samples(*dfs):
    common = None
    for d in dfs:
        s = set(d.index)
        common = s if common is None else (common & s)
    common = sorted(common)
    if len(common) < 10: raise ValueError(f"Only {len(common)} common samples.")
    return [d.loc[common] for d in dfs]

def encode_labels(labels):
    le = LabelEncoder()
    y = le.fit_transform(labels.astype(str).values).astype(np.int64)
    return y, {int(i): str(c) for i, c in enumerate(le.classes_)}

def norm_gene(x):
    return re.sub(r"\..*$", "", str(x).strip().upper())

def parse_gmt(path):
    pathways = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                genes = sorted(set(norm_gene(x) for x in p[2:] if str(x).strip()))
                if genes: pathways[p[0]] = genes
    if not pathways: raise ValueError("No Hallmark pathways parsed.")
    return pathways

def gene_pathway_index(pathways):
    d = {}
    for p, genes in pathways.items():
        for g in genes: d.setdefault(norm_gene(g), []).append(p)
    return d

def build_rna_matrix(features, pathways):
    ps = list(pathways); pi = {p:i for i,p in enumerate(ps)}
    gp = gene_pathway_index(pathways)
    A = np.zeros((len(features), len(ps)), np.float32)
    for i,f in enumerate(features):
        for p in gp.get(norm_gene(f), []): A[i,pi[p]] = 1
    return A


def _short_pathway_name(name, max_len=34):
    s = str(name).replace("HALLMARK_", "").replace("_", " ")
    return s if len(s) <= max_len else s[:max_len - 3] + "..."


def select_top_genes(features, data, pathways, labels=None,
                     max_nodes=15, rank_by="variance"):
    gp = gene_pathway_index(pathways)
    pairs = []
    for f in features:
        g = norm_gene(f)
        if g in gp:
            pairs.append((str(f), g))
    if not pairs:
        return []

    if rank_by in ("variance", "absmean", "fscore"):
        if data is None:
            score_map = {f: 0.0 for f, _ in pairs}
        else:
            vals = data[features].values.astype(np.float64)
            vals = np.nan_to_num(vals, nan=0.0)
            if rank_by == "variance":
                score = np.var(vals, axis=0)
            elif rank_by == "absmean":
                score = np.abs(vals.mean(axis=0))
            elif rank_by == "fscore":
                if labels is None:
                    raise ValueError("rank_by='fscore' requires `labels`.")
                from sklearn.feature_selection import f_classif
                score, _ = f_classif(vals, labels)
                score = np.nan_to_num(score, nan=0.0)
            score_map = {features[i]: float(score[i]) for i in range(len(features))}
    elif rank_by == "coverage":
        score_map = {f: float(len(gp[g])) for f, g in pairs}
    else:
        raise ValueError(f"Unknown rank_by={rank_by!r}")

    pairs.sort(key=lambda fg: score_map[fg[0]], reverse=True)
    pairs = pairs[:max_nodes]

    records = []
    for f, g in pairs:
        ps = gp.get(g, [])
        records.append({
            "feature": f,
            "gene": g,
            "score": score_map[f],
            "n_pathways": len(ps),
            "pathways": ";".join(sorted(ps)),
        })
    return records


def draw_pathway_network(pathways, out_dir, top_k=30, min_shared_genes=3):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    names = list(pathways.keys())
    names = sorted(names, key=lambda p: len(pathways[p]), reverse=True)[:min(top_k, len(names))]
    gene_sets = {p: set(norm_gene(g) for g in pathways[p]) for p in names}
    edges = []
    for i, p1 in enumerate(names):
        for p2 in names[i + 1:]:
            shared = gene_sets[p1] & gene_sets[p2]
            if len(shared) >= min_shared_genes:
                edges.append((p1, p2, len(shared)))
    edge_df = pd.DataFrame(edges, columns=["pathway_1", "pathway_2", "shared_genes"])
    edge_df.to_csv(out_dir / "pathway_network_edges.csv", index=False)
    n = len(names)
    if n == 0: return
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {p: (np.cos(theta[i]), np.sin(theta[i])) for i, p in enumerate(names)}
    degree = {p: 0 for p in names}
    for p1, p2, shared in edges:
        degree[p1] += 1; degree[p2] += 1
    max_degree = max(degree.values()) if degree else 1
    sizes = np.array([450 + 900 * degree[p] / max_degree for p in names])
    fig, ax = plt.subplots(figsize=(16, 13)); ax.set_axis_off()
    for p1, p2, shared in edges:
        x1, y1 = pos[p1]; x2, y2 = pos[p2]
        width = 0.5 + 2.5 * min(shared / 20.0, 1.0)
        ax.plot([x1, x2], [y1, y2], linewidth=width, alpha=0.22)
    xs = [pos[p][0] for p in names]; ys = [pos[p][1] for p in names]
    ax.scatter(xs, ys, s=sizes, alpha=0.88, edgecolors="black", linewidths=0.7)
    for p in names:
        x, y = pos[p]
        ax.text(x, y, _short_pathway_name(p, 28),
                ha="center", va="center", fontsize=7.2, fontweight="bold")
    ax.set_title("MSigDB Hallmark Pathway Co-occurrence Network\n"
                 f"Top {len(names)} pathways; edge = shared genes >= {min_shared_genes}",
                 fontsize=16, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(out_dir / "pathway_network.jpg", dpi=350, bbox_inches="tight")
    plt.close(fig)
    return edge_df


def draw_omics_pathway_mapping_network(
    pathways,
    rna_features, meth_features, mir_features,
    out_dir,
    rna_data=None, meth_data=None, mir_data=None,
    labels=None,
    max_nodes_per_layer=15,
    rank_by="variance",
    top_genes_dir=None,
):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if top_genes_dir is None:
        top_genes_dir = out_dir
    top_genes_dir = Path(top_genes_dir); top_genes_dir.mkdir(parents=True, exist_ok=True)

    def collect(features, data, modality_name):
        records = select_top_genes(
            features, data, pathways,
            labels=labels,
            max_nodes=max_nodes_per_layer,
            rank_by=rank_by,
        )
        if records:
            df = pd.DataFrame(records)
            df.insert(0, "modality", modality_name)
            df.insert(1, "rank", range(1, len(df) + 1))
            df.to_csv(top_genes_dir / f"top_genes_{modality_name.lower()}.csv", index=False)
        return records

    rna_records  = collect(rna_features,  rna_data,  "RNA")
    meth_records = collect(meth_features, meth_data, "METH")
    mir_records  = collect(mir_features,  mir_data,  "miRNA")

    print(f"[Plot] RNA nodes: {len(rna_records)} | METH nodes: {len(meth_records)} | miRNA nodes: {len(mir_records)}")
    print(f"[Plot] RNA   top-5: {[r['feature'] for r in rna_records[:5]]}")
    print(f"[Plot] METH  top-5: {[r['feature'] for r in meth_records[:5]]}")
    print(f"[Plot] miRNA top-5: {[r['feature'] for r in mir_records[:5]]}")

    all_records = []
    for mod, recs in [("RNA", rna_records), ("METH", meth_records), ("miRNA", mir_records)]:
        for i, r in enumerate(recs, 1):
            all_records.append({"modality": mod, "rank": i, **r})
    if all_records:
        pd.DataFrame(all_records).to_csv(top_genes_dir / "top_genes_all.csv", index=False)
        print(f"[Plot] Saved top genes -> {top_genes_dir}/top_genes_*.csv")

    rna_nodes  = [(r["feature"], r["gene"]) for r in rna_records]
    meth_nodes = [(r["feature"], r["gene"]) for r in meth_records]
    mir_nodes  = [(r["feature"], r["gene"]) for r in mir_records]

    selected_genes = set(g for _, g in rna_nodes + meth_nodes + mir_nodes)
    selected_pathways = []
    for p, genes in pathways.items():
        if selected_genes.intersection(set(genes)):
            selected_pathways.append(p)
    selected_pathways = sorted(
        selected_pathways,
        key=lambda p: len(set(pathways[p]).intersection(selected_genes)),
        reverse=True
    )[:max_nodes_per_layer]

    fig, ax = plt.subplots(figsize=(18, 11)); ax.set_axis_off()
    x_omics, x_gene, x_path = 0.05, 0.48, 0.88

    total_nodes = max(len(rna_nodes) + len(meth_nodes) + len(mir_nodes), 1)
    gap = 0.04; avail = 0.90 - gap * 2
    h_rna = avail * (len(rna_nodes) / total_nodes) if rna_nodes else 0.001
    h_meth = avail * (len(meth_nodes) / total_nodes) if meth_nodes else 0.001
    h_mir  = avail * (len(mir_nodes)  / total_nodes) if mir_nodes  else 0.001
    y_rna_top = 0.95; y_rna_bot = y_rna_top - h_rna
    y_meth_top = y_rna_bot - gap; y_meth_bot = y_meth_top - h_meth
    y_mir_top = y_meth_bot - gap; y_mir_bot = y_mir_top - h_mir

    def linspace_safe(a, b, n):
        if n <= 0: return np.array([])
        if n == 1: return np.array([(a + b) / 2])
        return np.linspace(a, b, n)

    y_rna = linspace_safe(y_rna_top, y_rna_bot, len(rna_nodes))
    y_meth = linspace_safe(y_meth_top, y_meth_bot, len(meth_nodes))
    y_mir = linspace_safe(y_mir_top, y_mir_bot, len(mir_nodes))

    gene_list = sorted(selected_genes)
    gene_pos = {}
    if gene_list:
        gy = np.linspace(0.06, 0.94, len(gene_list))
        gene_pos = {g: gy[i] for i, g in enumerate(gene_list)}

    path_pos = {}
    if selected_pathways:
        py = np.linspace(0.06, 0.94, len(selected_pathways))
        path_pos = {p: py[i] for i, p in enumerate(selected_pathways)}

    c_rna, c_meth, c_mir = "#4C72B0", "#DD8452", "#55A868"

    def draw_layer(nodes, ys, color, label, y_top):
        for (feature, gene), y in zip(nodes, ys):
            ax.plot([x_omics + 0.09, x_gene - 0.035], [y, gene_pos[gene]],
                    linewidth=1.0, alpha=0.55, color=color)
            ax.text(x_omics, y, feature[:24], ha="left", va="center", fontsize=8, color=color)
        if nodes:
            ax.text(x_omics, y_top + 0.025, label, fontsize=11, fontweight="bold", color=color)

    draw_layer(rna_nodes, y_rna, c_rna, "RNA → Gene", y_rna_top)
    draw_layer(meth_nodes, y_meth, c_meth, "Methylation (gene) → Gene", y_meth_top)
    draw_layer(mir_nodes, y_mir, c_mir, "miRNA target (gene) → Gene", y_mir_top)

    for g, y in gene_pos.items():
        ax.scatter([x_gene], [y], s=420, alpha=0.9, edgecolors="black", linewidths=0.8, color="#F0E442")
        ax.text(x_gene, y, g[:16], ha="center", va="center", fontsize=7.5, fontweight="bold")

    for g, y in gene_pos.items():
        for p in selected_pathways:
            if g in set(pathways[p]):
                ax.plot([x_gene + 0.035, x_path - 0.035], [y, path_pos[p]],
                        linewidth=0.6, alpha=0.25, color="gray")

    for p, y in path_pos.items():
        ax.scatter([x_path], [y], s=700, alpha=0.9, edgecolors="black", linewidths=0.8, color="#8172B2")
        ax.text(x_path, y, _short_pathway_name(p, 24),
                ha="center", va="center", fontsize=7.5, fontweight="bold")

    ax.text(x_omics, 1.045, "Multi-omics features", fontsize=14, fontweight="bold")
    ax.text(x_gene - 0.05, 1.045, "Genes / targets", fontsize=14, fontweight="bold")
    ax.text(x_path - 0.05, 1.045, "MSigDB Hallmark pathways", fontsize=14, fontweight="bold")
    ax.set_title("Pathway-Aware Multi-Omics Mapping Network",
                 fontsize=18, fontweight="bold", pad=22)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08)
    fig.tight_layout()
    fig.savefig(out_dir / "omics_pathway_mapping_network.jpg", dpi=350, bbox_inches="tight")
    plt.close(fig)


class FoldPreprocessor:
    def __init__(self, max_features=2000): self.max_features=max_features
    def fit_transform(self, train, test):
        imp=SimpleImputer(strategy="median")
        a=imp.fit_transform(train); b=imp.transform(test)
        var=np.var(a,axis=0); keep=var>1e-8
        a=a[:,keep]; b=b[:,keep]; names=np.asarray(train.columns)[keep]
        if a.shape[1]>self.max_features:
            idx=np.argsort(np.var(a,axis=0))[::-1][:self.max_features]
            idx=np.sort(idx); a=a[:,idx]; b=b[:,idx]; names=names[idx]
        sc=StandardScaler(); a=sc.fit_transform(a); b=sc.transform(b)
        return a.astype(np.float32), b.astype(np.float32), names.tolist()

def pathway_tokenize(X, A, n_raw=64):
    denom = A.sum(axis=0)[None, :]
    denom = np.where(denom == 0, 1.0, denom)
    S = (X @ A) / denom
    k = min(n_raw, X.shape[1])
    idx = np.argsort(np.var(X, axis=0))[::-1][:k]
    raw = X[:, idx]
    mean = X.mean(axis=1, keepdims=True)
    return np.concatenate([S, raw, mean], axis=1).astype(np.float32)


class SelectiveSSMLayer(nn.Module):
    def __init__(self,d_model,state_dim=16,dropout=.1):
        super().__init__(); self.state_dim=state_dim
        self.in_proj=nn.Linear(d_model,2*d_model); self.delta_proj=nn.Linear(d_model,d_model)
        self.B_proj=nn.Linear(d_model,state_dim); self.C_proj=nn.Linear(d_model,state_dim)
        self.A_log=nn.Parameter(torch.log(torch.arange(1,state_dim+1,dtype=torch.float32)))
        self.D=nn.Parameter(torch.ones(d_model)); self.out_proj=nn.Linear(d_model,d_model)
        self.dropout=nn.Dropout(dropout); self.norm=nn.LayerNorm(d_model)
    def forward(self,x):
        residual=x; x=self.norm(x); u,g=self.in_proj(x).chunk(2,-1)
        u=torch.tanh(u); g=torch.sigmoid(g); delta=F.softplus(self.delta_proj(x))+1e-4
        B=torch.tanh(self.B_proj(x)); C=torch.tanh(self.C_proj(x)); A=-torch.exp(self.A_log)
        h=torch.zeros(x.size(0),self.state_dim,device=x.device,dtype=x.dtype); out=[]
        for t in range(x.size(1)):
            decay=torch.exp(delta[:,t,:].mean(-1,keepdim=True)*A.unsqueeze(0))
            h=decay*h+B[:,t,:]*u[:,t,:].mean(-1,keepdim=True)
            sig=(h*C[:,t,:]).sum(-1,keepdim=True)
            out.append(u[:,t,:]+sig+self.D.unsqueeze(0)*u[:,t,:])
        y=torch.stack(out,1)*g; return self.out_proj(self.dropout(y))+residual

class MambaBlock(nn.Module):
    def __init__(self,d_model,state_dim=16,dropout=.1):
        super().__init__(); self.ssm=SelectiveSSMLayer(d_model,state_dim,dropout)
        self.n=nn.LayerNorm(d_model)
        self.ff=nn.Sequential(nn.Linear(d_model,2*d_model),nn.GELU(),nn.Dropout(dropout),
                              nn.Linear(2*d_model,d_model),nn.Dropout(dropout))
    def forward(self,x):
        h = self.ssm(x)
        return h + self.ff(self.n(h))

class ModalityEncoder(nn.Module):
    def __init__(self,n_tokens,d_model,layers,state_dim,dropout):
        super().__init__(); self.proj=nn.Linear(1,d_model)
        self.pos=nn.Parameter(torch.randn(1,n_tokens,d_model)*.02)
        self.blocks=nn.ModuleList([MambaBlock(d_model,state_dim,dropout) for _ in range(layers)])
        self.norm=nn.LayerNorm(d_model)
    def forward(self,x):
        x=self.proj(x.unsqueeze(-1))+self.pos[:,:x.size(1)]
        for b in self.blocks: x=b(x)
        return self.norm(x)

class Separator(nn.Module):
    def __init__(self,d_model,M,dropout):
        super().__init__()
        self.proj=nn.ModuleList([nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout)) for _ in range(M)])
        self.gate=nn.Linear(d_model,M)
        self.comp=nn.ModuleList([nn.Linear(d_model,d_model) for _ in range(M)])
    def forward(self,z):
        z=[self.proj[i](x) for i,x in enumerate(z)]
        w=F.softmax(self.gate(torch.stack([x.mean(1) for x in z],1).mean(1)),-1)
        shared=sum(w[:,i,None,None]*z[i] for i in range(len(z)))
        comp=[z[i]-self.comp[i](shared) for i in range(len(z))]
        return shared,comp,w

def consistency_loss(z):
    p=[F.normalize(x.mean(1),dim=-1) for x in z]; loss=0.; n=0
    for i in range(len(p)):
        for j in range(i+1,len(p)): loss+=(1-(p[i]*p[j]).sum(-1)).mean(); n+=1
    return loss/max(n,1)

def orth_loss(shared,comp):
    s=F.normalize(shared.mean(1),dim=-1)
    return sum((s*F.normalize(c.mean(1),dim=-1)).sum(-1).pow(2).mean() for c in comp)/len(comp)

class CrossAttention(nn.Module):
    def __init__(self,d,heads,drop):
        super().__init__(); self.a=nn.MultiheadAttention(d,heads,dropout=drop,batch_first=True)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(drop),nn.Linear(2*d,d))
        self.g=nn.Sequential(nn.Linear(2*d,d),nn.Sigmoid())
    def forward(self,q,c):
        x=q+self.a(self.n1(q),c,c,need_weights=False)[0]; x=x+self.ff(self.n2(x))
        g=self.g(torch.cat([q,x],-1)); return g*x+(1-g)*q

class Fusion(nn.Module):
    def __init__(self,d,M,heads,drop):
        super().__init__(); self.ca=nn.ModuleList([CrossAttention(d,heads,drop) for _ in range(M)])
        self.cf=nn.ModuleList([nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Dropout(drop)) for _ in range(M)])
    def forward(self,shared,comp):
        out=[]
        for i,c in enumerate(comp):
            x=self.ca[i](c,torch.cat([shared,c],1))
            out.append(self.cf[i](torch.cat([shared.mean(1),x.mean(1)],-1)))
        return shared.mean(1),out

class Routing(nn.Module):
    def __init__(self,d,M,temp):
        super().__init__(); self.ctx=nn.Sequential(nn.Linear(d,d),nn.GELU()); self.route=nn.Linear(d,M)
        self.mp=nn.ModuleList([nn.Linear(d,d) for _ in range(M)]); self.temp=temp
    def forward(self,s,mods):
        a=F.softmax(self.route(self.ctx(s))/self.temp,-1)
        p=[self.mp[i](x) for i,x in enumerate(mods)]
        z=sum(a[:,i,None]*p[i] for i in range(len(p)))
        loss=(a.clamp_min(1e-8)*a.clamp_min(1e-8).log()).sum(-1).mean()
        return z,a,loss

class SplineLinear(nn.Module):
    def __init__(self,inp,out,grid=8):
        super().__init__(); self.grid=grid; self.register_buffer("knots",torch.linspace(-3,3,grid))
        self.coeff=nn.Parameter(torch.randn(out,inp,grid)*.02)
        self.base=nn.Parameter(torch.randn(out,inp)*math.sqrt(2/inp)); self.bias=nn.Parameter(torch.zeros(out))
    def forward(self,x):
        y=F.linear(x,self.base,self.bias); scale=(self.knots[1]-self.knots[0]).clamp_min(1e-4)
        b=torch.exp(-.5*((x.unsqueeze(-1)-self.knots)/scale).pow(2))
        return y+torch.einsum("big,oig->bo",b,self.coeff)

class KAN(nn.Module):
    def __init__(self,inp,h,classes,drop):
        super().__init__(); self.k1=SplineLinear(inp,h); self.n=nn.LayerNorm(h); self.d=nn.Dropout(drop); self.k2=SplineLinear(h,classes)
    def forward(self,x): return self.k2(self.d(F.gelu(self.n(self.k1(x)))))

class MMAKAN(nn.Module):
    def __init__(self,tokens,classes,args):
        super().__init__(); d=args.d_model; M=3
        self.enc=nn.ModuleList([ModalityEncoder(t,d,args.mamba_layers,args.state_dim,args.dropout) for t in tokens])
        self.sep=Separator(d,M,args.dropout); self.fus=Fusion(d,M,args.heads,args.dropout)
        self.route=Routing(d,M,args.route_temperature)
        self.sp=nn.Linear(d,d); self.norm=nn.LayerNorm(2*d)
        self.kan=KAN(2*d,args.kan_hidden,classes,args.dropout)
    def forward(self,xs):
        z=[self.enc[i](xs[i]) for i in range(3)]
        shared,comp,sw=self.sep(z); cl=consistency_loss(z); ol=orth_loss(shared,comp)
        sp,mods=self.fus(shared,comp); routed,a,rl=self.route(sp,mods)
        emb=self.norm(torch.cat([self.sp(sp),routed],-1)); logits=self.kan(emb)
        return dict(logits=logits,embedding=emb,routing=a,separation_weights=sw,
                    consistency_loss=cl,complement_loss=ol,route_loss=rl)

def oversample(xs,y,seed):
    rng=np.random.default_rng(seed); classes,c=np.unique(y,return_counts=True); mx=c.max(); idx=[]
    for k in classes:
        a=np.where(y==k)[0]
        if len(a)<mx: a=np.concatenate([a,rng.choice(a,mx-len(a),replace=True)])
        idx.append(a)
    idx=np.concatenate(idx); rng.shuffle(idx); return [x[idx] for x in xs],y[idx]

def weights(y):
    cls,c=np.unique(y,return_counts=True); w=np.zeros(int(cls.max())+1,np.float32)
    for k,n in zip(cls,c): w[int(k)]=len(y)/(len(cls)*n)
    return w

def loader(xs,y,bs,shuffle):
    return DataLoader(TensorDataset(*[torch.tensor(x,dtype=torch.float32) for x in xs],
                                     torch.tensor(y,dtype=torch.long)),
                      batch_size=bs,shuffle=shuffle,pin_memory=torch.cuda.is_available())

def train_epoch(model,ld,opt,crit,dev,args):
    model.train(); total=0.; n=0
    for batch in ld:
        xs=[x.to(dev) for x in batch[:-1]]; y=batch[-1].to(dev)
        opt.zero_grad(set_to_none=True); o=model(xs)
        loss=crit(o["logits"],y)+args.lambda_con*o["consistency_loss"]+args.lambda_comp*o["complement_loss"]+args.lambda_route*o["route_loss"]
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        total+=loss.item()*len(y); n+=len(y)
    return total/max(n,1)

@torch.no_grad()
def evaluate(model,ld,crit,dev,args):
    model.eval(); total=0.; n=0; yt=[]; yp=[]; em=[]; rt=[]
    for batch in ld:
        xs=[x.to(dev) for x in batch[:-1]]; y=batch[-1].to(dev); o=model(xs)
        loss=crit(o["logits"],y)+args.lambda_con*o["consistency_loss"]+args.lambda_comp*o["complement_loss"]+args.lambda_route*o["route_loss"]
        total+=loss.item()*len(y); n+=len(y)
        yt.append(y.cpu().numpy()); yp.append(F.softmax(o["logits"],-1).cpu().numpy())
        em.append(o["embedding"].cpu().numpy()); rt.append(o["routing"].cpu().numpy())
    yt=np.concatenate(yt); yp=np.concatenate(yp); em=np.concatenate(em); rt=np.concatenate(rt); pred=yp.argmax(1)
    m={"Loss":total/max(n,1),"Accuracy":accuracy_score(yt,pred),
       "Precision_macro":precision_score(yt,pred,average="macro",zero_division=0),
       "Recall_macro":recall_score(yt,pred,average="macro",zero_division=0),
       "F1_macro":f1_score(yt,pred,average="macro",zero_division=0)}
    # ---- Binary vs multiclass AUC ----
    try:
        if len(np.unique(yt)) == 2:
            m["AUC_macro_ovr"] = roc_auc_score(yt, yp[:, 1])
        else:
            m["AUC_macro_ovr"] = roc_auc_score(yt, yp, multi_class="ovr", average="macro")
    except Exception:
        m["AUC_macro_ovr"] = np.nan
    return m,yt,yp,em,rt

def train_fold(fid,Xtr,Xte,ytr,yte,tokens,classes,args,dev):
    if args.oversample: Xtr,ytr=oversample(Xtr,ytr,args.seed+fid)
    tr=loader(Xtr,ytr,args.batch_size,True); te=loader(Xte,yte,args.batch_size,False)
    model=MMAKAN(tokens,classes,args).to(dev)
    cw=torch.tensor(weights(ytr),dtype=torch.float32,device=dev); crit=nn.CrossEntropyLoss(weight=cw)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(args.epochs,1))
    best=-1e9; state=None; wait=0; hist=[]; best_ep=0
    for ep in range(1,args.epochs+1):
        tl=train_epoch(model,tr,opt,crit,dev,args); m,*_=evaluate(model,te,crit,dev,args); sch.step()
        hist.append({"fold":fid,"epoch":ep,"train_loss":tl,**{f"val_{k}":v for k,v in m.items()},"lr":opt.param_groups[0]["lr"]})
        if m["F1_macro"]>best:
            best=m["F1_macro"]; best_ep=ep; wait=0; state=copy.deepcopy(model.state_dict())
        else: wait+=1
        if ep==1 or ep%args.print_every==0:
            print(f"Fold {fid} | Epoch {ep:03d}/{args.epochs} | Loss {tl:.4f} | F1 {m['F1_macro']:.4f} | Acc {m['Accuracy']:.4f} | AUC {m['AUC_macro_ovr']:.4f}")
        if wait>=args.patience: break
    model.load_state_dict(state)
    m,yt,yp,em,rt=evaluate(model,te,crit,dev,args)
    return model,m,yt,yp,em,rt,pd.DataFrame(hist),best_ep


def sanity_check(root: Path, n_rows: int = 3):
    """Print heads of the gene-level modalities so we can verify data identity."""
    print("\n[SANITY] Gene-level files:")
    for key in ["rna", "cpg_gene", "mirna_target", "labels"]:
        p = root / FILES[key]
        if not p.exists():
            print(f"  MISSING: {p}")
            continue
        df = pd.read_csv(p, nrows=n_rows)
        print(f"  {key:14s}: {p.name}  shape(first {n_rows} rows)={df.shape}  cols[:6]={list(df.columns[:6])}")
    print()


def run(args):
    seed_everything(args.seed)
    root=Path(args.root); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    paths={k:root/v for k,v in FILES.items()}
    dataset_name = root.name.upper()
    print("="*80); print(f"MMA-KAN {dataset_name} MULTI-OMICS"); print("="*80)

    sanity_check(root)

    rna       = read_feature_csv(paths["rna"])
    meth_gene = read_feature_csv(paths["cpg_gene"])
    mir_gene  = read_feature_csv(paths["mirna_target"])
    lab       = read_labels(paths["labels"])
    lab.index = lab.index.astype(str)

    rna, meth_gene, mir_gene, lab = intersect_samples(rna, meth_gene, mir_gene, lab)
    y,lmap=encode_labels(lab); classes=len(np.unique(y))

    print(f"Common samples: {len(y)}")
    print(f"  RNA      : {rna.shape}")
    print(f"  METH     : {meth_gene.shape}")
    print(f"  miRNA    : {mir_gene.shape}")
    print(f"  classes  : {classes}")
    print("Label map:",lmap)
    print(pd.Series(y).value_counts().sort_index().to_string())

    pathways=parse_gmt(paths["hallmark"])
    print(f"Hallmark pathways: {len(pathways)}")

    if args.draw_pathway_network:
        print("\nDrawing pathway networks...")
        draw_pathway_network(pathways, out,
                             top_k=args.pathway_top_k,
                             min_shared_genes=args.pathway_min_shared_genes)
        draw_omics_pathway_mapping_network(
            pathways,
            list(rna.columns), list(meth_gene.columns), list(mir_gene.columns),
            out,
            rna_data=rna, meth_data=meth_gene, mir_data=mir_gene,
            labels=y,
            max_nodes_per_layer=args.top_genes_k,
            rank_by=args.top_genes_rank,
            top_genes_dir=out / "top_genes",
        )
        print("Saved:")
        print("  -", out / "pathway_network.jpg")
        print("  -", out / "omics_pathway_mapping_network.jpg")
        print("  -", out / "pathway_network_edges.csv")
        print("  -", out / "top_genes" / "top_genes_all.csv")

    skf=StratifiedKFold(args.folds,shuffle=True,random_state=args.seed)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",dev)
    if dev.type=="cuda": print("GPU:",torch.cuda.get_device_name(0))

    folds=[]; preds=[]; embs=[]; routes=[]; histories=[]
    modality_frames = [rna, meth_gene, mir_gene]
    modality_names  = ["RNA", "METH", "miRNA"]

    # -------- REDUCED n_raw (was 512/256/64) --------
    n_raw_per_mod = [args.n_raw_rna, args.n_raw_meth, args.n_raw_mirna]

    for fid,(tri,tei) in enumerate(skf.split(rna,y),1):
        print("\n"+"="*80); print(f"FOLD {fid}/{args.folds}")
        pp=[FoldPreprocessor(args.max_features_rna),
            FoldPreprocessor(args.max_features_meth),
            FoldPreprocessor(args.max_features_mirna)]
        trraw=[df.iloc[tri] for df in modality_frames]
        teraw=[df.iloc[tei] for df in modality_frames]
        tr=[]; te=[]
        for j in range(3):
            a, b, names = pp[j].fit_transform(trraw[j], teraw[j])
            A = build_rna_matrix(names, pathways)
            tr.append(pathway_tokenize(a, A, n_raw=n_raw_per_mod[j]))
            te.append(pathway_tokenize(b, A, n_raw=n_raw_per_mod[j]))
            print(f"Modality {j} ({modality_names[j]}): A.cols={A.shape[1]}, n_raw={n_raw_per_mod[j]}, tokens={tr[-1].shape[1]}")

        T_max = max(x.shape[1] for x in tr)
        def pad_to(x, T):
            if x.shape[1] >= T: return x[:, :T]
            pad = np.zeros((x.shape[0], T - x.shape[1]), dtype=x.dtype)
            return np.concatenate([x, pad], axis=1)
        tr = [pad_to(x, T_max) for x in tr]
        te = [pad_to(x, T_max) for x in te]
        tokens = [x.shape[1] for x in tr]
        print("Padded tokens:", tokens)

        model,m,yt,yp,em,rt,h,be=train_fold(fid,tr,te,y[tri],y[tei],tokens,classes,args,dev)
        print("Fold metrics:",{k:round(float(v),5) if np.isfinite(v) else None for k,v in m.items()})
        folds.append({"fold":fid,"best_epoch":be,**m}); histories.append(h)
        for sid,t,p,e,r in zip(rna.index[tei],yt,yp,em,rt):
            row={"sample_id":sid,"fold":fid,"true_label":int(t),"pred_label":int(p.argmax())}
            row.update({f"prob_class_{c}":float(p[c]) for c in range(classes)}); preds.append(row)
            er={"sample_id":sid,"fold":fid}
            er.update({f"embedding_{d}":float(v) for d,v in enumerate(e)}); embs.append(er)
            rr={"sample_id":sid,"fold":fid}
            rr.update({f"routing_{n}":float(r[i]) for i,n in enumerate(modality_names)}); routes.append(rr)
        torch.save({"model_state_dict":model.state_dict(),"token_counts":tokens,
                    "n_classes":classes,"label_map":lmap,"best_epoch":be,"args":vars(args)},
                   out/f"mma_kan_fold{fid}.pt")
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    fd=pd.DataFrame(folds)
    pd.DataFrame(preds).to_csv(out/"cv_predictions.csv",index=False)
    pd.DataFrame(embs).to_csv(out/"cv_embeddings.csv",index=False)
    pd.DataFrame(routes).to_csv(out/"routing_weights.csv",index=False)
    pd.concat(histories,ignore_index=True).to_csv(out/"training_history.csv",index=False)
    fd.to_csv(out/"fold_metrics.csv",index=False)

    rows=[]
    for k in ["Accuracy","Precision_macro","Recall_macro","F1_macro","AUC_macro_ovr","Loss"]:
        v=pd.to_numeric(fd[k],errors="coerce").dropna()
        if len(v): rows.append({"Metric":k,"Mean":v.mean(),
                                "Std":v.std(ddof=1) if len(v)>1 else 0.,
                                "Mean_SD":f"{v.mean():.4f} ± {(v.std(ddof=1) if len(v)>1 else 0.):.4f}"})
    pd.DataFrame(rows).to_csv(out/"cv_summary.csv",index=False)

    if preds:
        pdf = pd.DataFrame(preds)
        cm=confusion_matrix(pdf["true_label"], pdf["pred_label"], labels=list(range(classes)))
        pd.DataFrame(cm,index=[f"True_{i}" for i in range(classes)],
                     columns=[f"Pred_{i}" for i in range(classes)]).to_csv(out/"confusion_matrix.csv")
    else:
        print("[WARN] No predictions collected; skipping confusion matrix.")

    with open(out/"experiment_metadata.json","w",encoding="utf-8") as f:
        json.dump({"data_root":str(root),"output":str(out),"samples":len(y),"classes":classes,
                   "label_map":lmap,"pathways":len(pathways),
                   "top_genes_rank":args.top_genes_rank,
                   "top_genes_k":args.top_genes_k,
                   "n_raw_per_mod":{"rna":args.n_raw_rna,"meth":args.n_raw_meth,"mirna":args.n_raw_mirna},
                   "parameters":vars(args)},
                  f,indent=2,ensure_ascii=False)

    print("\n"+"="*80); print("CV SUMMARY")
    print(pd.DataFrame(rows)[["Metric","Mean_SD"]].to_string(index=False))
    print("\nResults:",out)


def parser():
    p=argparse.ArgumentParser()

    p.add_argument("--root",default=str(DATA_ROOT)); p.add_argument("--out",default=str(DEFAULT_OUT))
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--epochs",type=int,default=200)        # was 200，60
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=5e-4)
    p.add_argument("--weight-decay",type=float,default=1e-4)   # was 1e-4
    p.add_argument("--patience",type=int,default=10)           # was 20
    p.add_argument("--print-every",type=int,default=5)

    # Smaller model for small datasets
    p.add_argument("--d-model",type=int,default=48)            # was 96
    p.add_argument("--mamba-layers",type=int,default=2)        # was 2
    p.add_argument("--state-dim",type=int,default=16)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--kan-hidden",type=int,default=48)         # was 48
    p.add_argument("--dropout",type=float,default=0.1)         # was 0.1
    p.add_argument("--route-temperature",type=float,default=1.)

    p.add_argument("--max-features-rna",type=int,default=2000)
    p.add_argument("--max-features-meth",type=int,default=2000)
    p.add_argument("--max-features-mirna",type=int,default=1000)

    # Fewer raw tokens -> smaller sequence length -> less overfitting
    p.add_argument("--n-raw-rna",type=int,default=512)         # was 512, 128
    p.add_argument("--n-raw-meth",type=int,default=256)         # was 256, 64
    p.add_argument("--n-raw-mirna",type=int,default=64)        # was 64,32

    # Stronger auxiliary losses
    p.add_argument("--lambda-con",type=float,default=0.3)      # was 0.10
    p.add_argument("--lambda-comp",type=float,default=0.3)     # was 0.10
    p.add_argument("--lambda-route",type=float,default=0.01)

    p.add_argument("--oversample",action="store_true"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--draw-pathway-network",action="store_true")
    p.add_argument("--pathway-top-k",type=int,default=30)
    p.add_argument("--pathway-min-shared-genes",type=int,default=3)
    p.add_argument("--top-genes-k", type=int, default=15)
    p.add_argument("--top-genes-rank", type=str, default="variance",
                   choices=["variance", "coverage", "absmean", "fscore"])
    return p

if __name__=="__main__":
    run(parser().parse_args())