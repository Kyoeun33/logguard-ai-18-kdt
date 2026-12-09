"""Structured + TF-IDF XGBoost training and standalone existing-run execution."""
from ._23_train_xgboost import train, main as run_existing


def train_tfidf(out,cfg):
    train(out,cfg,model="B",text=True)


def main():
    run_existing(model="B")


if __name__=="__main__":
    main()
