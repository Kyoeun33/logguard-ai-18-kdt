"""Phase 2 feature fitting and bounded Arrow-to-CSR batches."""
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

CATEGORY = ["provider","code","channel","extension","path_root"]
NUMERIC = ["has_executable","path_depth","path_length","is_unc"]
FIELDS = ["provider","code","channel","executable"]


def structured(frame):
    path=frame.executable.fillna("").str.replace("/", "\\",regex=False).str.lower()
    categories=frame[["provider","code","channel"]].fillna("<missing>").copy()
    categories["extension"]=path.str.extract(r"(\.[a-z0-9]{1,12})$",expand=False).fillna("<missing>")
    categories["path_root"]=path.str.extract(r"^(?:[a-z]:\\)?(windows|program files(?: \(x86\))?|users|programdata)\\",expand=False).fillna("<other>")
    values=np.column_stack([path.ne(""),path.str.count(r"\\"),path.str.len(),path.str.startswith("\\\\")]).astype(np.float32)
    return categories,values


def batches(path, size, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size,columns=columns):
        frame=batch.to_pandas()
        frame=frame[frame.label.isin([0,1])]
        if len(frame):
            yield frame


def fit_features(train_path,cfg,text):
    if train_path.name!="train.parquet":
        raise ValueError("특성 fit에는 train.parquet만 허용됩니다")
    columns=[*FIELDS,"label"]+(["text"] if text else [])
    categories=[]
    for frame in batches(train_path,cfg["feature_batch"],columns):
        categories.append(structured(frame)[0].drop_duplicates())
    import pandas as pd
    encoder=OneHotEncoder(handle_unknown="ignore",dtype=np.float32).fit(pd.concat(categories).drop_duplicates())
    vectorizers=[]
    if text:
        # Keep globally smallest random priorities from train using bounded memory.
        rng=np.random.default_rng(cfg["seed"])
        cap=cfg["tfidf_fit_rows"]
        priorities=np.empty(0)
        documents=np.empty(0,dtype=object)
        for frame in batches(train_path,cfg["feature_batch"],["label","text"]):
            priorities=np.concatenate([priorities,rng.random(len(frame))])
            documents=np.concatenate([documents,frame.text.fillna("").str.slice(0,4096).to_numpy()])
            if len(documents)>cap:
                smallest=np.argpartition(priorities,cap-1)[:cap]
                priorities,documents=priorities[smallest],documents[smallest]
        for analyzer,ngram,cap in [("word",(1,2),cfg["word_features"]),("char",(3,5),cfg["char_features"])]:
            vectorizer=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,max_features=cap,
                       dtype=np.float32,min_df=2,sublinear_tf=True,
                       **({"token_pattern":r"(?u)\S+"} if analyzer=="word" else {}))
            vectorizers.append(vectorizer.fit(documents))
    return encoder,vectorizers


def transform(frame,features):
    encoder,vectorizers=features
    categories,numeric=structured(frame)
    matrices=[encoder.transform(categories),sparse.csr_matrix(numeric)]
    matrices.extend(v.transform(frame.text.fillna("").str.slice(0,4096)) for v in vectorizers)
    return sparse.hstack(matrices,format="csr",dtype=np.float32)

