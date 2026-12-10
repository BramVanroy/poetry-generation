import gzip
import html
import json
import os
import re
import time
from functools import cache
from pathlib import Path

import gradio as gr
import spaces
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from poetry_gen.metrics import (
    LineNLLMetric,
    LineSemSimMetric,
    MeanAggregator,
    MetricCombinator,
    PoemNLLMetric,
    RhymeMetric,
    SyllableCountMetric,
)
from poetry_gen.metrics.normalizer import MinMaxNormalizer
from poetry_gen.poet import PoemLine, Poet
from poetry_gen.processors.prior_logits import InfusePriorLogits
from poetry_gen.rhymer import Rhymer
from poetry_gen.utils import naive_count_syllables

NMF_REPO = "tenacity-erc/poetry-nmf-en-gutenberg"
NMF_FILENAME = "nmf_gutenberg_en_d100.json.gz"
MODEL_IDS = [
    "openai-community/gpt2",
    "openai-community/gpt2-medium",
    "openai-community/gpt2-large",
    "openai-community/gpt2-xl",
]
# Seconds of GPU time per candidate per line, measured on an A40 with some margin. Unknown models get the slowest.
SECONDS_PER_CANDIDATE = dict(zip(MODEL_IDS, [0.015, 0.02, 0.03, 0.045], strict=True))
MAX_LINES = 12
MAX_SYLLABLES = 20
FORMS = {
    "Ballad stanza": ("A-B-A-B-C-B", "11-6-8-11-6-8"),
    "Quatrain": ("A-B-A-B", "8-8-8-8"),
    "Couplets": ("A-A-B-B", "10-10-10-10"),
    "Limerick": ("A-A-B-B-A", "9-9-6-6-9"),
    "Haiku (no rhyme)": ("A-B-C", "5-7-5"),
}
TOPICS = ["sea", "night", "love", "war", "garden", "winter", "moon", "forest", "river", "dream", "rain", "ship"]
METRIC_LABELS = {
    LineNLLMetric.name: ("Line fluency", 0.2),
    PoemNLLMetric.name: ("Poem fluency", 0.1),
    "last_word_nll": ("Last word fit", 0.3),
    RhymeMetric.name: ("Rhyme", 0.4),
    "last_line_semantic_similarity": ("Fits previous line", 0.15),
    "full_semantic_similarity": ("Fits the poem", 0.15),
    SyllableCountMetric.name: ("Syllable count", 0.3),
}
TOP_K = 8

DEVICE = "cuda" if os.environ.get("SPACES_ZERO_GPU") or torch.cuda.is_available() else "cpu"

NMF_FILE = Path(hf_hub_download(NMF_REPO, NMF_FILENAME, repo_type="dataset"))
with gzip.open(NMF_FILE, "rt", encoding="utf-8") as fhin:
    NMF_VOCAB = json.load(fhin)["vocab"]
TOPIC_VOCAB = set(NMF_VOCAB)
# The NMF vocabulary is a list of common words, which make better rhyme words than rare ones.
RHYMER = Rhymer(allowed_words=NMF_VOCAB)
SENTENCE_MODEL = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)
SYLLABLES = SyllableCountMetric(language="en_US")


@cache
def load_model(model_id: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a causal language model and its tokenizer on the device, and keep them for later requests.

    Args:
        model_id: Name of the model on the Hugging Face Hub.

    Returns:
        The model in evaluation mode and its tokenizer, with a padding token.
    """
    model = AutoModelForCausalLM.from_pretrained(model_id).to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@cache
def load_prior(model_id: str, topic: str) -> InfusePriorLogits:
    """Build the topic prior for the tokenizer of a model, and keep it for later requests.

    Args:
        model_id: Name of the model whose tokenizer the prior is for.
        topic: A word from the vocabulary of the topic model.

    Returns:
        The logits processor that nudges the generation towards the topic.
    """
    return InfusePriorLogits.from_nmf(NMF_FILE, tokenizer_or_name=load_model(model_id)[1], topic=topic)


# ZeroGPU needs the models on "cuda" at the module level. Custom models are loaded on their first request.
for _model_id in MODEL_IDS:
    load_model(_model_id)


def parse_form(rhyme_scheme: str, line_lengths: str) -> tuple[list[str], list[int]]:
    """Read the rhyme scheme and line lengths as the user typed them. Separators are free, and a single line length
    applies to every line.

    Example:
        >>> parse_form("abab", "8")
        (['A', 'B', 'A', 'B'], [8, 8, 8, 8])
        >>> parse_form("A-A-B", "9, 9, 6")
        (['A', 'A', 'B'], [9, 9, 6])

    Args:
        rhyme_scheme: One letter per line, such as "A-B-A-B" or "ABAB".
        line_lengths: Number of syllables per line, such as "8-8-8-8", or one number for all lines.

    Returns:
        The rhyme letters and the number of syllables of each line.

    Raises:
        gr.Error: If the form is empty, too long or inconsistent.
    """
    letters = [letter.upper() for letter in re.findall(r"[A-Za-z]", rhyme_scheme)]
    lengths = [int(length) for length in re.findall(r"\d+", line_lengths)]
    if not letters:
        raise gr.Error("The rhyme scheme needs at least one letter, such as A-B-A-B.")
    if len(letters) > MAX_LINES:
        raise gr.Error(f"A poem can have at most {MAX_LINES} lines.")
    if len(lengths) == 1:
        lengths *= len(letters)
    if len(lengths) != len(letters):
        raise gr.Error(f"The rhyme scheme has {len(letters)} lines but there are {len(lengths)} line lengths.")
    if not all(1 <= length <= MAX_SYLLABLES for length in lengths):
        raise gr.Error(f"Every line length must be between 1 and {MAX_SYLLABLES} syllables.")
    return letters, lengths


def validate(prompt: str, topic: str, rhyme_scheme: str, line_lengths: str) -> None:
    """Check the inputs before any GPU time is used.

    Args:
        prompt: Start of the first line.
        topic: Topic word, or an empty string for no topic.
        rhyme_scheme: One letter per line.
        line_lengths: Number of syllables per line.

    Raises:
        gr.Error: If an input is not valid.
    """
    _, lengths = parse_form(rhyme_scheme, line_lengths)
    topic = topic.strip().lower()
    if topic and topic not in TOPIC_VOCAB:
        raise gr.Error(f"'{topic}' is not in the vocabulary of the topic model. Try a common word such as 'sea'.")
    if " " in topic:
        raise gr.Error("The topic must be one word.")
    if naive_count_syllables(prompt)[1] >= lengths[0]:
        raise gr.Error(f"The prompt must be shorter than the first line ({lengths[0]} syllables).")


def estimate_duration(
    model_id: str,
    prompt: str,
    topic: str,
    rhyme_scheme: str,
    line_lengths: str,
    num_candidates: int,
    temperature: float,
    repetition_penalty: float,
) -> int:
    """Estimate the GPU time of a request, so that ZeroGPU reserves enough time without wasting the quota.

    Args:
        model_id: Name of the model.
        prompt: Start of the first line.
        topic: Topic word.
        rhyme_scheme: One letter per line.
        line_lengths: Number of syllables per line.
        num_candidates: Candidates per line.
        temperature: Sampling temperature.
        repetition_penalty: Repetition penalty for sampling.

    Returns:
        The GPU time in seconds.
    """
    num_lines = len(re.findall(r"[A-Za-z]", rhyme_scheme)) or 1
    per_candidate = SECONDS_PER_CANDIDATE.get(model_id, 0.06)
    loading = 0 if model_id in MODEL_IDS else 60
    return min(int(30 + loading + num_lines * (3 + num_candidates * per_candidate)), 300)


def metric_key(score) -> str:
    return score.custom_name or score.name


def render_poem(lines: list[PoemLine], letters: list[str], lengths: list[int], status: str) -> str:
    """Render the chosen lines, the line that is in progress and the lines that are still to come.

    Args:
        lines: The chosen lines so far.
        letters: Rhyme letter of every line.
        lengths: Number of syllables of every line.
        status: Text under the poem.

    Returns:
        The HTML of the poem card.
    """
    rows = []
    for idx, (letter, length) in enumerate(zip(letters, lengths, strict=True)):
        badge = f'<span class="pg-letter pg-letter-{ord(letter) % 8}">{letter}</span>'
        if idx < len(lines):
            count = SYLLABLES.count_syllables_pyphen(lines[idx].text)
            meter_class = "pg-ok" if count == length else "pg-off"
            rows.append(
                f'<div class="pg-line pg-done">{badge}<span class="pg-text">{html.escape(lines[idx].text)}</span>'
                f'<span class="pg-meter {meter_class}">{count}/{length}</span></div>'
            )
        elif idx == len(lines) and status.startswith("Writing"):
            rows.append(
                f'<div class="pg-line pg-active">{badge}<span class="pg-skeleton"></span>'
                f'<span class="pg-meter">{length}</span></div>'
            )
        else:
            rows.append(
                f'<div class="pg-line pg-todo">{badge}<span class="pg-placeholder"></span>'
                f'<span class="pg-meter">{length}</span></div>'
            )
    return f'<div class="pg-poem">{"".join(rows)}<div class="pg-status">{html.escape(status)}</div></div>'


def render_process(lines: list[PoemLine], num_candidates: int, timings: list[float]) -> str:
    """Render how every line was chosen: its rhyme constraint and its best candidates with their scores.

    Args:
        lines: The chosen lines so far.
        num_candidates: Number of sampled candidates per line.
        timings: Seconds that each line took.

    Returns:
        The HTML of the decision view, with the newest line open.
    """
    if not lines:
        return '<div class="pg-empty">The candidates and their scores appear here as each line is written.</div>'
    legend = "".join(
        f'<span class="pg-legend-item"><span class="pg-swatch pg-m{idx}"></span>{label} <em>({weight})</em></span>'
        for idx, (label, weight) in enumerate(METRIC_LABELS.values())
    )
    cards = []
    for line, seconds in zip(reversed(lines), reversed(timings), strict=True):
        totals = [cand.score for cand in line.candidates]
        low, high = min(totals), max(totals)
        if line.rhyme_words is None:
            constraint = "Free line end"
        else:
            shown = ", ".join(html.escape(word) for word in line.rhyme_words[:10])
            more = f" and {len(line.rhyme_words) - 10} more" if len(line.rhyme_words) > 10 else ""
            constraint = f"Must end on a rhyme: {shown}{more}" if line.rhyme_words else "No rhyme words were left"
        rows = []
        for rank, cand in enumerate(line.candidates[:TOP_K], start=1):
            width = 100 if high == low else 8 + 92 * (cand.score - low) / (high - low)
            by_metric = {metric_key(score): score.norm_value for score in cand.metric_scores}
            cells = []
            for idx, (key, (label, _)) in enumerate(METRIC_LABELS.items()):
                value = by_metric.get(key)
                if value is None:
                    cells.append(f'<span class="pg-cell pg-na" title="{label}: not used for this line"></span>')
                else:
                    cells.append(
                        f'<span class="pg-cell pg-m{idx}" style="opacity:{0.12 + 0.88 * value:.2f}"'
                        f' title="{label}: {value:.2f}"></span>'
                    )
            rows.append(
                f'<div class="pg-cand{" pg-chosen" if rank == 1 else ""}">'
                f'<span class="pg-rank">{rank}</span>'
                f'<span class="pg-cand-text">{html.escape(cand.text)}</span>'
                f'<span class="pg-cells">{"".join(cells)}</span>'
                f'<span class="pg-total"><span class="pg-bar" style="width:{width:.0f}%"></span>'
                f"<span>{cand.score:.3f}</span></span></div>"
            )
        open_attr = " open" if line.index == len(lines) - 1 else ""
        cards.append(
            f'<details class="pg-card"{open_attr}><summary><span class="pg-card-title">Line {line.index + 1}</span>'
            f'<span class="pg-card-meta">{len(line.candidates)} unique of {num_candidates} sampled · {seconds:.1f}s'
            f'</span></summary><div class="pg-constraint">{constraint}</div>{"".join(rows)}</details>'
        )
    return f'<div class="pg-legend">{legend}</div>{"".join(cards)}'


@spaces.GPU(duration=estimate_duration)
def write_poem(
    model_id: str,
    prompt: str,
    topic: str,
    rhyme_scheme: str,
    line_lengths: str,
    num_candidates: int,
    temperature: float,
    repetition_penalty: float,
):
    """Write a poem line by line and stream the poem and the decision view after every line.

    Args:
        model_id: Name of the model on the Hugging Face Hub.
        prompt: Start of the first line.
        topic: Topic word, or an empty string for no topic.
        rhyme_scheme: One letter per line.
        line_lengths: Number of syllables per line.
        num_candidates: Candidates per line.
        temperature: Sampling temperature.
        repetition_penalty: Repetition penalty for sampling.

    Yields:
        The poem HTML, the decision view HTML and the poem as plain text.
    """
    letters, lengths = parse_form(rhyme_scheme, line_lengths)
    topic = topic.strip().lower()
    num_candidates = int(num_candidates)
    model_id = model_id.strip()
    model, tokenizer = load_model(model_id)

    metrics = MetricCombinator(
        metrics=[
            LineNLLMetric(model=model, tokenizer=tokenizer),
            PoemNLLMetric(model=model, tokenizer=tokenizer),
            PoemNLLMetric(model=model, tokenizer=tokenizer, last_word_only=True, custom_name="last_word_nll"),
            RhymeMetric(rhymer=RHYMER, rhyme_scheme=letters),
            LineSemSimMetric(
                model=SENTENCE_MODEL,
                target="full",
                batch_size=64,
                verbose=False,
                custom_name="full_semantic_similarity",
            ),
            LineSemSimMetric(
                model=SENTENCE_MODEL,
                target="last_line",
                batch_size=64,
                verbose=False,
                custom_name="last_line_semantic_similarity",
            ),
            SyllableCountMetric(line_lengths=lengths),
        ],
        score_normalizer=MinMaxNormalizer(),
        score_aggregator=MeanAggregator(
            weights={key: weight for key, (_, weight) in METRIC_LABELS.items()},
            mean_type="harmonic",
            use_norm_scores=True,
        ),
    )
    poet = Poet(
        model_or_model_name=model,
        tokenizer=tokenizer,
        rhymer=RHYMER,
        combined_metrics=metrics,
        line_lengths=lengths,
        rhyme_scheme=letters,
        num_candidates=num_candidates,
        batch_size=num_candidates,
        nmf_file=NMF_FILE if topic else None,
    )
    if topic:
        poet.prior_processors[topic] = load_prior(model_id, topic)

    lines: list[PoemLine] = []
    timings: list[float] = []
    start = time.perf_counter()
    status = f"Writing line 1 of {len(letters)}: sampling {num_candidates} candidates..."
    yield render_poem(lines, letters, lengths, status), render_process(lines, num_candidates, timings), ""
    for line in poet.iter_poem(
        # Without a prompt, the model starts from its begin-of-text token, which is left out of the decoded line.
        prompt.strip() or tokenizer.bos_token or tokenizer.eos_token,
        topic=topic or None,
        do_sample=True,
        temperature=float(temperature),
        repetition_penalty=float(repetition_penalty),
        no_repeat_ngram_size=3,
    ):
        lines.append(line)
        timings.append(time.perf_counter() - start - sum(timings))
        if len(lines) < len(letters):
            status = f"Writing line {len(lines) + 1} of {len(letters)}: sampling {num_candidates} candidates..."
        else:
            status = f"Finished in {sum(timings):.1f}s with {model_id.split('/')[-1]}"
        yield (
            render_poem(lines, letters, lengths, status),
            render_process(lines, num_candidates, timings),
            "\n".join(line.text for line in lines),
        )


def reset_output(rhyme_scheme: str, line_lengths: str) -> tuple[str, str, str]:
    """Show an empty poem with the shape of the chosen form.

    Args:
        rhyme_scheme: One letter per line.
        line_lengths: Number of syllables per line.

    Returns:
        The poem HTML, the decision view HTML and an empty plain text poem.
    """
    try:
        letters, lengths = parse_form(rhyme_scheme, line_lengths)
    except gr.Error:
        letters, lengths = [], []
    return render_poem([], letters, lengths, "Ready to write."), render_process([], 0, []), ""


CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
THEME = gr.themes.Soft(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)
HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;1,9..144,400'
    '&display=swap" rel="stylesheet">'
)

with gr.Blocks(title="Poetry without prompting") as demo:
    gr.HTML(
        '<div class="pg-hero"><h1>Poetry without prompting</h1><p>The language model never gets the instruction to'
        " write a poem. It continues your prompt as ordinary text, while the decoder enforces the syllable count and"
        " the rhyme. For every line it samples many candidates, scores each of them on fluency, rhyme, meaning and"
        ' meter, and keeps the best one. <a href="https://github.com/BramVanroy/poetry-generation" target="_blank">'
        'Code</a> · <a href="https://bramvanroy.github.io/poetry-generation/how-it-works/" target="_blank">'
        "How it works</a></p></div>"
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=320, elem_classes="pg-controls"):
            model_id = gr.Dropdown(
                MODEL_IDS,
                value=MODEL_IDS[0],
                label="Model",
                allow_custom_value=True,
                info="Other Hub ids work too, but the rhyme step works best with GPT-2 style tokenizers.",
            )
            prompt = gr.Textbox(
                "An old, silent",
                label="Start of the poem",
                placeholder="Optional",
                info="A few opening words keep the model away from web text.",
            )
            topic = gr.Dropdown(
                TOPICS,
                value="sea",
                label="Topic",
                allow_custom_value=True,
                info="One common English word. Leave empty for no topic.",
            )
            form = gr.Radio(list(FORMS), value="Ballad stanza", label="Form")
            with gr.Row():
                rhyme_scheme = gr.Textbox(FORMS["Ballad stanza"][0], label="Rhyme scheme", info="One letter per line")
                line_lengths = gr.Textbox(
                    FORMS["Ballad stanza"][1], label="Syllables per line", info="One number per line, or one for all"
                )
            num_candidates = gr.Slider(
                16, 512, value=128, step=16, label="Candidates per line", info="More candidates give better lines."
            )
            with gr.Accordion("Sampling", open=False):
                temperature = gr.Slider(0.1, 1.5, value=0.9, step=0.05, label="Temperature")
                repetition_penalty = gr.Slider(1.0, 3.0, value=2.0, step=0.1, label="Repetition penalty")
            button = gr.Button("Write a poem", variant="primary", size="lg")
        with gr.Column(scale=6, min_width=360):
            poem = gr.HTML(render_poem([], *parse_form(*FORMS["Ballad stanza"]), "Ready to write."))
            with gr.Accordion("Plain text", open=False):
                plain = gr.Textbox(show_label=False, lines=6, buttons=["copy"], interactive=False)
            gr.Markdown("### How each line was chosen", elem_classes="pg-section")
            process = gr.HTML(render_process([], 0, []))

    inputs = [model_id, prompt, topic, rhyme_scheme, line_lengths, num_candidates, temperature, repetition_penalty]
    outputs = [poem, process, plain]
    gr.Examples(
        [
            ["openai-community/gpt2", "The sea at night", "sea", "A-B-A-B", "8-8-8-8"],
            ["openai-community/gpt2-medium", "In the garden", "garden", "A-A-B-B", "10-10-10-10"],
            ["openai-community/gpt2-large", "There once was a", "", "A-A-B-B-A", "9-9-6-6-9"],
            ["openai-community/gpt2", "", "winter", "A-B-C", "5-7-5"],
        ],
        inputs=[model_id, prompt, topic, rhyme_scheme, line_lengths],
        label="Examples",
    )

    form.change(lambda name: FORMS[name], form, [rhyme_scheme, line_lengths]).then(
        reset_output, [rhyme_scheme, line_lengths], outputs
    )
    button.click(validate, [prompt, topic, rhyme_scheme, line_lengths]).success(
        reset_output, [rhyme_scheme, line_lengths], outputs
    ).then(write_poem, inputs, outputs)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(theme=THEME, css=CSS, head=HEAD)
