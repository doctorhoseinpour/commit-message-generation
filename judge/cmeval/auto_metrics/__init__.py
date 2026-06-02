from .metrics import BLEU, METEOR, ROUGEL, BERTScore, SentenceBERTScore, CIDEr


def get_metric(name):
    if name == "BLEU":
        return BLEU()
    elif name == "METEOR":
        return METEOR()
    elif name == "ROUGE-L":
        return ROUGEL()
    elif name == "CIDEr":
        return CIDEr()
    elif name == "BERTScore":
        return BERTScore()
    elif name == "SentenceBERTScore":
        return SentenceBERTScore()
    else:
        raise ValueError(f"Unknown metric: {name}")
