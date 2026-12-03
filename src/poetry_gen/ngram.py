from dataclasses import dataclass, field
from typing import Literal

import kenlm
import spacy
from huggingface_hub import hf_hub_download
from spacy import Language
from spacy.tokens import Doc


@dataclass(frozen=True)
class DefaultModel:
    model_repo: str
    spacy_model: str
    token: str
    pos: str
    dep: str
    lemma: str

    def get_property_file(self, text_property: Literal["token", "pos", "dep", "lemma"]):
        try:
            return getattr(self, text_property)
        except AttributeError as err:
            raise ValueError(
                f"Text property must be one of 'token', 'pos', 'dep', or 'lemma'. {text_property} given."
            ) from err


SupportedLanguageType = Literal["nl"]


DEFAULT_KENLM_MODELS: dict[SupportedLanguageType, DefaultModel] = {
    "nl": DefaultModel(
        model_repo="BramVanroy/kenlm_sonar",
        spacy_model="nl_core_news_sm",
        token="kenlm_sonar_token.arpa.bin",
        pos="kenlm_sonar_pos.arpa.bin",
        dep="kenlm_sonar_dep.arpa.bin",
        lemma="kenlm_sonar_lemma.arpa.bin",
    ),
}


@dataclass
class NgramModel:
    """Loads a KenLM n-gram model from a file and provides methods to score and calculate perplexity of a text, tailored
    to language models that have been built with spaCy processing, e.g. LMs on POS tags. Make sure that the spaCy
    model tags are consistent with the tags used to build the LM.

    If the `model_repo` is given, the model_file will be downloaded from the Hugging Face Hub from the given repo and
    cached locally.
    """

    model_file: str
    text_property: Literal["token", "pos", "dep", "lemma"] = "token"
    is_pretokenized: bool = False
    spacy_model_name: str | None = None
    model_repo: str | None = None
    property_attr: str | None = field(init=False, default=None)
    nlp: Language | None = field(init=False, default=None)

    def __post_init__(self):
        if self.text_property and not self.spacy_model_name:
            raise ValueError("If 'text_property' is given, 'spacy_model_name' must be provided")

        if self.model_repo:
            local_model_file = hf_hub_download(repo_id=self.model_repo, filename=self.model_file)
            self.model = kenlm.Model(local_model_file)
        else:
            self.model = kenlm.Model(self.model_file)

        if self.text_property == "token":
            if not self.is_pretokenized:
                self.nlp = spacy.load(self.spacy_model_name, disable=["parser", "ner", "lemmatizer", "tagger"])
            self.property_attr = "text"
        else:
            if self.text_property == "pos":
                self.nlp = spacy.load(self.spacy_model_name, disable=["parser", "ner", "lemmatizer"])
            elif self.text_property == "dep":
                self.nlp = spacy.load(self.spacy_model_name, disable=["ner", "lemmatizer"])
            elif self.text_property == "lemma":
                self.nlp = spacy.load(self.spacy_model_name, disable=["parser", "ner"])
            else:
                raise ValueError(
                    f"'property' must be one of 'token', 'pos', 'dep', or 'lemma'. {self.text_property} given."
                )

            self.property_attr = f"{self.text_property}_"

    def score(self, text: str, bos: bool = True, eos: bool = True, do_preprocess: bool = True) -> float:
        """Scores (log10) a text according to the language model. The text can be preprocessed before scoring according to
        the given text property and spaCy model.

        Args:
            text: Text (sentence) to score.
            bos: Whether to include the beginning of sentence token.
            eos: Whether to include the end of sentence token.
            do_preprocess: Whether to preprocess the text before scoring, i.e. tokenize and/or convert into
                POS/DEP/LEMMA.

        Returns:
            The log10 score of the text.
        """
        if do_preprocess:
            text = self._preprocess(text)
        return self.model.score(text, bos=bos, eos=eos)

    def perplexity(self, text: str, do_preprocess: bool = True) -> float:
        """Calculates perplexity of a given text according to the language model. The text can be preprocessed before
        calculating according to the given text property and spaCy model.

        Args:
            text: Text (sentence) to score.
            do_preprocess: Whether to preprocess the text before scoring, i.e. tokenize and/or convert into
                POS/DEP/LEMMA.

        Returns:
            The perplexity score of the text.
        """
        if do_preprocess:
            text = self._preprocess(text)
        return self.model.perplexity(text)

    def _preprocess(self, text: str) -> str:
        if self.nlp is not None:
            if self.is_pretokenized:
                text = Doc(self.nlp.vocab, text.split())
            return " ".join([getattr(t, self.property_attr) for t in self.nlp(text)])
        else:
            return text

    @classmethod
    def from_language(
        cls,
        language: SupportedLanguageType,
        text_property: Literal["token", "pos", "dep", "lemma"] = "token",
        is_pretokenized: bool = False,
    ):
        try:
            args = DEFAULT_KENLM_MODELS[language]
        except KeyError as err:
            raise KeyError(
                f"Language '{language}' not supported for automatic creation. Supported languages: {DEFAULT_KENLM_MODELS.keys()}."
            ) from err

        return cls(
            model_file=args.get_property_file(text_property),
            text_property=text_property,
            is_pretokenized=is_pretokenized,
            spacy_model_name=args.spacy_model,
            model_repo=args.model_repo,
        )
