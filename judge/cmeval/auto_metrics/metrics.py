from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import math
import nltk.translate.meteor_score as nltk_meteor_module
from evaluate import load
from nltk import word_tokenize

from cmeval.auto_metrics.cider_scorer import CiderScorer


class Metrics(ABC):
    def _warp_list(self, str_list: list[str]) -> list[list[str]]:
        """
        Although in NLP, each example can have multiple references and predictions,
        in commit message evaluation, each example will have only one reference and one prediction.
        This function is used to simplify this conversion.
        """
        if isinstance(str_list, str):
            return [[str_list]]
        return [[s] for s in str_list]

    @abstractmethod
    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        raise NotImplementedError

    def compute_per_example(self, references: list[str], predictions: list[str]) -> list[float]:
        assert isinstance(references, list) and isinstance(predictions, list), (
            "references and predictions must be list"
        )
        if any(not isinstance(x, str) for x in references) or any(
            not isinstance(x, str) for x in predictions
        ):
            raise ValueError("references and predictions must be list of str")
        references = self._warp_list(references)
        return self._compute_per_example(references, predictions)

    def compute_overall(self, references: list[str], predictions: list[str]) -> float:
        assert isinstance(referecens, list) and isinstance(predictions, list), (
            "references and predictions must be list"
        )
        if any(not isinstance(x, str) for x in references) or any(
            not isinstance(x, str) for x in predictions
        ):
            raise ValueError("references and predictions must be list of str")
        references = self._warp_list(references)
        return self._compute_overall(references, predictions)


class BLEU(Metrics):
    def __init__(self) -> None:
        self.metric = load("bleu")

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        result = []
        for ref, pred in zip(references, predictions):
            result.append(self.metric.compute(predictions=[pred], references=ref)["bleu"])
        return result

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        return self.metric.compute(predictions=predictions, references=references)["bleu"]


class METEOR(Metrics):
    def __init__(self) -> None:
        self.metric = load("meteor")

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        raise NotImplementedError

    def compute_per_example(
        self,
        references: list[str],
        predictions: list[str],
        return_details: bool = False,
    ) -> list[float]:
        assert isinstance(references, list) and isinstance(predictions, list), (
            "references and predictions must be list"
        )
        if any(not isinstance(x, str) for x in references) or any(
            not isinstance(x, str) for x in predictions
        ):
            raise ValueError("references and predictions must be list of str")
        references = self._warp_list(references)

        results = []
        details = []
        for ref, pred in zip(references, predictions):
            results.append(self.metric.compute(predictions=[pred], references=ref)["meteor"])
            if return_details:
                details.append(self._hack_calculate_details(prediction=pred, reference=ref[0]))
                assert math.isclose(results[-1], details[-1]["meteor"])
        if return_details:
            return results, details
        return results

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        return self.metric.compute(predictions=predictions, references=references)["meteor"]

    def _hack_calculate_details(self, reference: str, prediction: str) -> dict[str, float]:
        """
        Due to the high-level abstraction of the METEOR calculation in Hugging Face's evaluate,
        it is not possible to directly access the details of the METEOR score calculation.
        Hugging Face evaluate encapsulates the interface from the nltk library. This function calculates
        the METEOR score by directly invoking some private methods from nltk.translate.meteor_score,
        and returns the calculation details for empirical analysis.
        See: https://github.com/nltk/nltk/blob/develop/nltk/translate/meteor_score.py
        """
        details = {}

        # the default hyperparameters of the METEOR score calculation
        alpha: float = 0.9
        beta: float = 3.0
        gamma: float = 0.5

        tokenized_reference = word_tokenize(reference)
        tokenized_prediction = word_tokenize(prediction)
        details["tokenized_reference"] = tokenized_reference
        details["tokenized_prediction"] = tokenized_prediction
        enum_hypothesis, enum_reference = nltk_meteor_module._generate_enums(
            tokenized_prediction, tokenized_reference
        )

        enum_hypothesis_list = deepcopy(enum_hypothesis)
        enum_reference_list = deepcopy(enum_reference)
        exact_matches, enum_hypothesis_list, enum_reference_list = nltk_meteor_module._match_enums(
            enum_hypothesis_list, enum_reference_list
        )
        details["exact_matches_cnt"] = len(exact_matches)
        details["exact_matches"] = [
            (tokenized_prediction[hp], tokenized_reference[rp]) for hp, rp in exact_matches
        ]

        stem_matches, enum_hypothesis_list, enum_reference_list = (
            nltk_meteor_module._enum_stem_match(enum_hypothesis_list, enum_reference_list)
        )
        details["stem_matches_cnt"] = len(stem_matches)
        details["stem_matches"] = [
            (tokenized_prediction[hp], tokenized_reference[rp]) for hp, rp in stem_matches
        ]

        wns_matches, enum_hypothesis_list, enum_reference_list = (
            nltk_meteor_module._enum_wordnetsyn_match(enum_hypothesis_list, enum_reference_list)
        )
        details["wns_matches_cnt"] = len(wns_matches)
        details["wns_matches"] = [
            (tokenized_prediction[hp], tokenized_reference[rp]) for hp, rp in wns_matches
        ]

        matches = sorted(
            exact_matches + stem_matches + wns_matches, key=lambda wordpair: wordpair[0]
        )

        matches_count = len(matches)
        details["matches_count"] = matches_count
        details["precision"] = -1
        details["recall"] = -1
        details["fmean"] = -1
        details["frag_frac"] = -1
        try:
            precision = float(matches_count) / len(enum_hypothesis)
            details["precision"] = precision
            recall = float(matches_count) / len(enum_reference)
            details["recall"] = recall
            fmean = (precision * recall) / (alpha * precision + (1 - alpha) * recall)
            details["fmean"] = fmean
            chunk_count = float(nltk_meteor_module._count_chunks(matches))
            frag_frac = chunk_count / matches_count
            details["frag_frac"] = frag_frac
        except ZeroDivisionError:
            details["penalty"] = -1
            details["meteor"] = 0.0
            return details
        penalty = gamma * frag_frac**beta
        details["penalty"] = penalty
        details["meteor"] = (1 - penalty) * fmean
        return details


class ROUGEL(Metrics):
    def __init__(self) -> None:
        self.metric = load("rouge")

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        result = []
        for ref, pred in zip(references, predictions):
            result.append(self.metric.compute(predictions=[pred], references=ref)["rougeL"])
        return result

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        return self.metric.compute(predictions=predictions, references=references)["rougeL"]


class BERTScore(Metrics):
    def __init__(self, on: str = "F", rescale_with_baseline: bool = True) -> None:
        from bert_score import score as _bert_score

        self.metric = _bert_score
        self.rescale_with_baseline = rescale_with_baseline
        self.on = on

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        if self.on == "F":
            _, _, scores = self.metric(
                predictions,
                references,
                lang="en",
                rescale_with_baseline=self.rescale_with_baseline,
            )
        elif self.on == "P":
            scores, _, _ = self.metric(
                predictions,
                references,
                lang="en",
                rescale_with_baseline=self.rescale_with_baseline,
            )
        elif self.on == "R":
            _, scores, _ = self.metric(
                predictions,
                references,
                lang="en",
                rescale_with_baseline=self.rescale_with_baseline,
            )
        return scores.tolist()

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        scores = self._compute_per_example(references, predictions)
        return np.mean(scores)


class SentenceBERTScore(Metrics):
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer, util

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.cos = util.pytorch_cos_sim

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        scores = []
        for ref, pred in zip(references, predictions):
            ref = ref[0]
            embedding1 = self.model.encode(pred)
            embedding2 = self.model.encode(ref)
            similarity = self.cos(embedding2, embedding1).item()
            scores.append(similarity)
        return scores

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        scores = self._compute_per_example(references, predictions)
        return np.mean(scores)


class CIDEr(Metrics):
    def __init__(self, test=None, refs=None, n=4, sigma=6.0) -> None:
        # copy from: https://github.com/DeepSoftwareAnalytics/RACE/blob/main/metric/cider/cider.py
        # set cider to sum over 1 to 4-grams
        self._n = n
        # set the standard deviation parameter for gaussian penalty
        self._sigma = sigma

    def _compute_score(self, gts, res):
        """
        Main function to compute CIDEr score
        :param  hypo_for_image (dict) : dictionary with key <image> and value <tokenized hypothesis / candidate sentence>
                ref_for_image (dict)  : dictionary with key <image> and value <tokenized reference sentence>
        :return: cider (float) : computed CIDEr score for the corpus
        """

        assert gts.keys() == res.keys()
        imgIds = gts.keys()

        cider_scorer = CiderScorer(n=self._n, sigma=self._sigma)

        for id in imgIds:
            hypo = res[id]
            ref = gts[id]

            # Sanity check.
            assert type(hypo) is list
            assert len(hypo) == 1
            assert type(ref) is list
            assert len(ref) > 0

            cider_scorer += (hypo[0], ref)

        (score, scores) = cider_scorer.compute_score()

        return score, scores.tolist()

    def _compute_per_example(
        self, references: list[list[str]], predictions: list[str]
    ) -> list[float]:
        ref, pre = {}, {}
        for idx, (r, p) in enumerate(zip(references, predictions)):
            r = r[0]
            ref[idx] = [r]
            pre[idx] = [p]

        _, scores = self._compute_score(ref, pre)
        return scores

    def _compute_overall(self, references: list[list[str]], predictions: list[str]) -> float:
        ref, pre = {}, {}
        for idx, (r, p) in enumerate(zip(references, predictions)):
            r = r[0]
            ref[idx] = [r]
            pre[idx] = [p]

        score, _ = self._compute_score(ref, pre)
        return score
