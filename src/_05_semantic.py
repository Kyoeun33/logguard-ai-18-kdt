"""Context-conditioned lexical contrast (Nguyen et al., Eq. 3)."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import re
import numpy as np
import torch
import torch.nn.functional as F
from nltk.corpus import wordnet
from ._01_ingest import save
from ._02_preprocess import tokens

DOMAIN = {"syn":[("terminate","stop"),("launch","start"),("create","creation")],
          "ant":[("start","stop"),("enable","disable"),("connect","disconnect"),("allow","deny")]}


def lexical(word):
    return re.findall(r"[a-z]+|[0-9]+|[-/][\w-]+",word.casefold())


def train_semantics(templates, out, seed=42, dim=32):
    try:
        wordnet.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError("WordNet 설치 후 A를 실행하세요: python -m nltk.downloader wordnet") from exc
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    docs = [[w for t in words for w in lexical(t)] for _,words in templates]
    vocab = sorted({w for doc in docs for w in doc})
    idx = {w:i for i,w in enumerate(vocab)}
    rel = {k:defaultdict(set) for k in DOMAIN}
    for w in vocab:
        for synset in wordnet.synsets(w):
            for lemma in synset.lemmas():
                v = lemma.name().casefold()
                if v in idx and v!=w:
                    rel["syn"][w].add(v)
                if v==w:
                    rel["ant"][w].update(a.name().casefold() for a in lemma.antonyms() if a.name().casefold() in idx)
    for kind,pairs in DOMAIN.items():
        for u,v in pairs:
            if u in idx and v in idx:
                rel[kind][u].add(v)
                rel[kind][v].add(u)
    save(out/"lexicon.json",dict(source="Princeton WordNet + project domain terms specified before evaluation",
        domain=DOMAIN,relations={k:{u:sorted(v) for u,v in d.items()} for k,d in rel.items()}))
    pairs = Counter()
    counts = Counter()
    for doc in docs:
        ids = [idx[w] for w in doc]
        counts.update(ids)
        for i,w in enumerate(ids):
            pairs.update((w,ids[j]) for j in range(max(0,i-5),min(len(ids),i+6)) if i!=j)
    nw,nc = Counter(),Counter()
    for (w,c),n in pairs.items():
        nw[w]+=n
        nc[c]+=n
    total = sum(nw.values())
    positive = defaultdict(set)
    for (w,c),n in pairs.items():
        if n*total>nw[w]*nc[c]:
            positive[c].add(vocab[w])
    inputs = torch.nn.Embedding(len(idx),dim)
    contexts = torch.nn.Embedding(len(idx),dim)
    opt = torch.optim.Adam([*inputs.parameters(),*contexts.parameters()],lr=.01)
    dist = torch.tensor([counts[i]**.75 for i in range(len(idx))])
    keys = list(pairs)
    if not keys:
        raise ValueError("문맥 쌍이 없는 train 템플릿")
    used = Counter()
    for epoch in range(3):
        for chunk in np.array_split(rng.permutation(len(keys)), (len(keys)+255)//256):
            wc = [keys[i] for i in chunk]
            w,c = torch.tensor(wc).T
            n = torch.tensor([pairs[k] for k in wc])
            neg = torch.multinomial(dist,len(w)*5,replacement=True).reshape(-1,5)
            score = F.logsigmoid(F.cosine_similarity(inputs(w),contexts(c)))
            score += F.logsigmoid(-F.cosine_similarity(inputs(w)[:,None],contexts(neg),dim=-1)).sum(1)
            loss = -(score*n).sum()
            for kind,sign in (("syn",-1),("ant",1)):
                rows, partners,weights = [],[],[]
                for wi,ci in wc:
                    selected = sorted(rel[kind].get(vocab[wi],set()) & positive[ci])
                    rows.extend([wi]*len(selected))
                    partners.extend(idx[v] for v in selected)
                    weights.extend([1/len(selected)]*len(selected) if selected else [])
                if rows:
                    used[kind]+=len(rows)
                    loss += sign*(F.cosine_similarity(inputs(torch.tensor(rows)),inputs(torch.tensor(partners)))*torch.tensor(weights)).sum()
            opt.zero_grad()
            (loss/n.sum()).backward()
            opt.step()
    if not used:
        raise ValueError("어휘에 적용된 dLCE 대조 관계가 없어 A를 중단합니다")
    df = Counter(w for doc in docs for w in set(doc))
    idf = np.array([1+np.log((1+len(docs))/(1+df[w])) for w in vocab],dtype="float32")
    vec = inputs.weight.detach().numpy()
    matrix = np.zeros((len(docs)+1,dim),np.float32)
    for i,doc in enumerate(docs,1):
        ids=[idx[w] for w in doc]
        if ids:
            matrix[i]=np.average(vec[ids],weights=idf[ids],axis=0)
    np.savez_compressed(out/"semantic.npz",vocab=vocab,words=vec,idf=idf,templates=matrix)
    save(out/"contrast_counts.json",used)
    return matrix


class Approximate:
    def __init__(self,out):
        d=np.load(out/"semantic.npz")
        self.idx={w:i for i,w in enumerate(d["vocab"])}
        self.words,self.idf=d["words"],d["idf"]
        mat=d["templates"][1:]
        self.unit=mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)

    @lru_cache(8192)
    def match(self,text):
        ids=[self.idx[w] for w in lexical(text) if w in self.idx]
        if not ids:
            return 0
        v=np.average(self.words[ids],weights=self.idf[ids],axis=0)
        scores=self.unit@v/max(np.linalg.norm(v),1e-12)
        return int(scores.argmax()+1) if scores.max()>0 else 0

