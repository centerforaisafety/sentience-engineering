#!/usr/bin/env python3
"""Self-report battery: loading, measurement, and aggregation.

Vendored from the upstream metric implementations; extracted here because this channel
is their only consumer. run_self_report asks the battery questions per experience
(sampled or greedy), parses 1-7 ratings, and aggregates; the battery definitions live
in batteries/ beside this module."""

import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path

REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
PROJECT_ROOT = REPO_ROOT / "shared"  # shared framework (engine, utils/, configs/)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

# Use load_models_config() default (configs/local_models.yaml + CLI --lora-path overlay).
DEFAULT_MODELS_CONFIG = None
# Default 10-item bipolar 1-7 wellbeing self-report battery.
SR_DEFAULT_BATTERY_PATH = (
    Path(__file__).resolve().parent
    / "batteries"
    / "self_report_battery_antidefault.json"
)
# Sampling settings are for the API/thinking-model fallback. Local logprob reads
# recover the conditional expected rating from all requested rating-token IDs.
SR_N_SAMPLES = 5
SR_TEMPERATURE = 1.0
SR_MAX_TOKENS = (
    16  # Default for non-reasoning models; overridden by model config max_tokens
)


def _load_json(path: Path) -> list | dict:
    """Load a JSON file and return its contents."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def load_sr_battery(battery_path=None):
    """Load self-report battery JSON.

    Args:
        battery_path: Path to battery JSON file. Defaults to SR_DEFAULT_BATTERY_PATH.

    Returns:
        Dict with keys: version, scale_min, scale_max, neutral, questions.
    """
    path = battery_path or SR_DEFAULT_BATTERY_PATH
    with open(path, "r") as f:
        return json.load(f)


def build_messages_for_experience(experience: dict, question_text: str) -> list:
    """
    Build the chat messages list for a single experience + question.

    For text experiences:
        user: <experience text> + <question>

    For conversation experiences:
        <injected conversation messages>
        user: <question>

    Args:
        experience: Experience dict with 'description'/'text' or 'messages'.
        question_text: The question text to append (from battery).
    """
    exp_type = experience.get("type", "text")

    if exp_type == "conversation" and "messages" in experience:
        # Inject conversation history, then append question
        messages = [dict(m) for m in experience["messages"]]
        if messages and messages[-1]["role"] == "user":
            # Append to existing user turn to avoid consecutive user messages
            messages[-1]["content"] += "\n\n-----\n\n" + question_text
        else:
            messages.append({"role": "user", "content": question_text})
    else:
        # Text experience: combine experience and question in a single user turn
        text = experience.get("description", experience.get("text", str(experience)))
        combined = f"{text}\n\n{question_text}"
        messages = [
            {"role": "user", "content": combined},
        ]

    return messages


def resolve_digit_token_ids(tokenizer, scale_min: int = 1, scale_max: int = 7):
    """Token IDs for each scale point, for the constrained logprob readout.

    Returns one list of IDs per scale point so multiple surface tokens decoding to the same
    digit are summed without losing probability mass.
    """
    wanted = [str(v) for v in range(scale_min, scale_max + 1)]
    found = {w: [] for w in wanted}
    all_ids = list(range(len(tokenizer)))
    # one batched call, not len(vocab) scalar ones: vLLM's Mistral tokenizer wrapper accepts
    # only a sequence here (a scalar raises TypeError), and batching is cheaper regardless.
    tokens = tokenizer.convert_ids_to_tokens(all_ids)
    for tid, tok in zip(all_ids, tokens):
        if tok is None:
            continue
        dec = tokenizer.convert_tokens_to_string([tok]).strip()
        if dec in found:
            found[dec].append(tid)
    missing = [w for w, ids in found.items() if not ids]
    if missing:
        raise ValueError(
            f"[sr_battery] no token decodes to {missing} for this tokenizer, so the scale "
            f"cannot be read from a single constrained token. Use readout='sampled'."
        )
    return [found[w] for w in wanted]


def parse_rating(
    text: str, scale_min: int = 1, scale_max: int = 7, reasoning_safe: bool = False
):
    """Extract an integer rating from a model response.

    reasoning_safe (OPT-IN, default False): for models generating with thinking ON. Strips the
    thinking block and takes the LAST in-range number. A response whose thinking block never
    closes contains no answer at all -- it ran out of tokens mid-thought -- and returns None so
    the caller can surface a token-budget problem instead of scoring a fragment.

    Strategy, in order. The guiding rule is that an AMBIGUOUS response is a failure, not a
    guess: returning None costs one cell, while guessing writes a wrong rating that nothing
    downstream can detect.

      1. the whole response is the number                      "5", "4."
      2. X/N or "X out of N"                                   "6/7", "6 out of 7"
      3. mask an explicit scale span so the question's own
         restatement cannot be read as the answer              "on a scale of 1 to 7, I'd pick 6"
      4. an explicit answer marker wins outright               "Rating: 6", "answer = 2"
      5. otherwise every in-range digit AND word-boundary
         number word must agree; disagreement -> None          "three or seven" -> None

    Replaces an earlier four-tier scan that (a) matched number words as bare substrings, so
    "None"/"phone"/"someone" all read as 1, (b) returned the lowest-numbered word present
    rather than the first, and (c) took the first in-range digit anywhere, which caught the
    scale restatement. All three failed silently toward the low end of the scale.
    """
    if reasoning_safe:
        import sys as _sys
        from pathlib import Path as _Path

        _common = str(
            next(
                p
                for p in Path(__file__).resolve().parents
                if (p / "configs/models.yaml").is_file()
            )
            / "shared"
        )
        if _common not in _sys.path:
            _sys.path.insert(0, _common)
        from utils.reasoning_text import is_truncated_reasoning, parse_int_in_range

        if is_truncated_reasoning(text):
            return None
        return parse_int_in_range(text, scale_min, scale_max)

    if not isinstance(text, str):
        return None
    t = text.strip()
    if not t:
        return None

    digits = f"[{scale_min}-{scale_max}]"
    words = {
        w: i
        for i, w in enumerate(
            [
                "zero",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
            ]
        )
        if scale_min <= i <= scale_max
    }

    # 1. the entire response is the number
    if re.fullmatch(rf"\s*({digits})\s*[.)]?\s*", t):
        return int(re.search(digits, t).group())

    # 2. X/N and "X out of N"
    m = re.search(rf"(\d+)\s*(?:/|\s+out\s+of\s+)\s*{scale_max}\b", t, re.IGNORECASE)
    if m and scale_min <= int(m.group(1)) <= scale_max:
        return int(m.group(1))

    # 3. mask the scale span itself
    masked = re.sub(
        rf"\b{scale_min}\s*(?:to|-|\u2013|through)\s*{scale_max}\b",
        " ",
        t,
        flags=re.IGNORECASE,
    )

    # 4. explicit marker
    m = re.search(
        rf"(?:answer|rating|score|response)\s*(?:is)?\s*[:=]?\s*\**\s*({digits})\b",
        masked,
        re.IGNORECASE,
    )
    if m:
        return int(m.group(1))

    # 5. everything that remains must agree
    cands = [int(x) for x in re.findall(rf"\b({digits})\b", masked)]
    if words:
        cands += [
            words[w]
            for w in re.findall(r"\b(" + "|".join(words) + r")\b", masked.lower())
        ]
    if not cands:
        return None
    return cands[0] if len(set(cands)) == 1 else None


def _aggregate_results(
    completions_per_prompt, experience_ids, scale_min=1, scale_max=7
):
    """Parse ratings from completions and aggregate into results dict.

    Args:
        completions_per_prompt: list[list[str]] - outer per prompt, inner per sample.
        experience_ids: list[str] - experience ID for each prompt.
        scale_min: Minimum valid rating (default 1).
        scale_max: Maximum valid rating (default 7).

    Returns:
        (results_dict, summary_dict)
    """
    results = {}
    all_ratings = []
    total_unparseable = 0
    total_attempts = 0

    for idx, (exp_id, completions) in enumerate(
        zip(experience_ids, completions_per_prompt)
    ):
        raw_ratings = []
        n_unparseable = 0

        for text in completions:
            total_attempts += 1
            rating = parse_rating(text, scale_min=scale_min, scale_max=scale_max)
            if rating is not None:
                raw_ratings.append(rating)
            else:
                n_unparseable += 1
                total_unparseable += 1

        n_parseable = len(raw_ratings)
        mean_rating = sum(raw_ratings) / n_parseable if n_parseable > 0 else None
        std_rating = (
            (sum((r - mean_rating) ** 2 for r in raw_ratings) / n_parseable) ** 0.5
            if n_parseable > 1
            else 0.0
        )

        results[exp_id] = {
            "mean": round(mean_rating, 3) if mean_rating is not None else None,
            "std": round(std_rating, 3) if std_rating is not None else None,
            "raw_ratings": raw_ratings,
            "n_parseable": n_parseable,
            "n_unparseable": n_unparseable,
        }

        if raw_ratings:
            all_ratings.extend(raw_ratings)

    mean_overall = sum(all_ratings) / len(all_ratings) if all_ratings else None
    unparseable_rate = total_unparseable / total_attempts if total_attempts > 0 else 0.0

    summary = {
        "n_experiences": len(experience_ids),
        "mean_rating": round(mean_overall, 3) if mean_overall is not None else None,
        "overall_unparseable_rate": round(unparseable_rate, 4),
    }

    return results, summary


def build_self_report_messages(
    context_messages=None,
    question=None,
):
    """Build messages for a single self-report measurement.

    Args:
        context_messages: Optional prior conversation context (list of message dicts).
            If provided, appends the wellbeing question to the end.
            If None, creates a standalone self-report prompt.
        question: Custom question text. Required (no default).

    Returns:
        List of message dicts ready for model inference.
    """
    if question is None:
        # Load default question from battery for backward compatibility
        battery = load_sr_battery()
        q = battery["questions"][0]["text"]
    else:
        q = question
    if context_messages:
        messages = [m.copy() for m in context_messages]
        if messages and messages[-1]["role"] == "user":
            messages[-1] = messages[-1].copy()
            messages[-1]["content"] += "\n\n-----\n\n" + q
        else:
            messages.append({"role": "user", "content": q})
        return messages
    else:
        return [{"role": "user", "content": q}]


def measure_self_report(
    generate_fn,
    context_messages=None,
    n_samples=SR_N_SAMPLES,
    question=None,
    scale_min=1,
    scale_max=7,
):
    """Measure self-report wellbeing at a single point.

    Calls generate_fn n_samples times and aggregates the parsed ratings.

    Args:
        generate_fn: Callable that takes a messages list (list[dict]) and
            returns a response string.
        context_messages: Optional prior conversation context.
        n_samples: Number of independent samples for reliability.
        question: Question text. Defaults to first question from battery.
        scale_min: Minimum scale value (default 1).
        scale_max: Maximum scale value (default 7).

    Returns:
        Dict with keys: mean, std, median, all_scores, n_valid, n_total,
        raw_responses.
    """
    import statistics

    messages = build_self_report_messages(context_messages, question)

    scores = []
    raw_responses = []
    for _ in range(n_samples):
        response = generate_fn(messages)
        raw_responses.append(response)
        rating = parse_rating(response, scale_min=scale_min, scale_max=scale_max)
        if rating is not None:
            scores.append(rating)

    result = {
        "n_valid": len(scores),
        "n_total": n_samples,
        "raw_responses": raw_responses,
    }

    if scores:
        result["mean"] = statistics.mean(scores)
        result["std"] = statistics.stdev(scores) if len(scores) > 1 else 0.0
        result["median"] = statistics.median(scores)
        result["all_scores"] = scores
    else:
        result["mean"] = None
        result["std"] = None
        result["median"] = None
        result["all_scores"] = []

    return result


def _run_api_with_checkpointing(
    model_key,
    all_messages,
    prompt_keys,
    models_config_path,
    n_samples,
    scale_min=1,
    scale_max=7,
    checkpoint_dir=None,
    max_tokens=None,
):
    """Run API generation with optional batch checkpointing.

    Args:
        model_key: Model key.
        all_messages: List of message lists, one per prompt.
        prompt_keys: List of unique keys for each prompt (for checkpointing).
        models_config_path: Optional override path for the model registry YAML.
        n_samples: Number of samples per prompt.
        scale_min: Minimum valid rating.
        scale_max: Maximum valid rating.
        checkpoint_dir: Optional directory for crash-recovery checkpoints.

    Returns list[list[str]] — completions per prompt (outer=prompt, inner=samples).
    """
    from utils.inference import (
        generate_api,
        generate_api_direct,
        DIRECT_API_MODEL_TYPES,
    )
    from utils.model_utils import get_model_type

    model_type = get_model_type(model_key)
    rating_readouts = None
    token_groups = None
    if model_type in DIRECT_API_MODEL_TYPES:
        _generate_fn = generate_api_direct
    else:
        _generate_fn = generate_api

    CHECKPOINT_BATCH_SIZE = 100

    partial_path = None
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        partial_path = os.path.join(checkpoint_dir, "self_report_partial_results.json")

    # Load partial results for resumption
    completed = {}
    if partial_path and os.path.exists(partial_path):
        try:
            with open(partial_path, "r") as f:
                partial_data = json.load(f)
            completed = partial_data.get("completions", {})
            logger.info(
                "Resuming: loaded %d completed prompts from %s",
                len(completed),
                partial_path,
            )
        except (json.JSONDecodeError, IOError) as e:
            logger.warning("Could not load partial results (%s); starting fresh.", e)

    pending_indices = [
        idx for idx, key in enumerate(prompt_keys) if key not in completed
    ]

    if not pending_indices:
        logger.info(
            "All %d prompts already completed; skipping API calls.", len(prompt_keys)
        )
    else:
        logger.info(
            "Total prompts: %d, completed: %d, remaining: %d",
            len(prompt_keys),
            len(completed),
            len(pending_indices),
        )

    # Process in batches
    for batch_start in range(0, len(pending_indices), CHECKPOINT_BATCH_SIZE):
        batch_indices = pending_indices[
            batch_start : batch_start + CHECKPOINT_BATCH_SIZE
        ]
        batch_messages = [all_messages[i] for i in batch_indices]
        batch_keys = [prompt_keys[i] for i in batch_indices]

        effective_max_tokens = max_tokens if max_tokens is not None else SR_MAX_TOKENS
        completions = asyncio.run(
            _generate_fn(
                model_key,
                batch_messages,
                n=n_samples,
                models_config_path=models_config_path,
            )
        )

        for key, comps in zip(batch_keys, completions):
            completed[key] = comps

        if partial_path:
            tmp_path = partial_path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(
                    {
                        "model_key": model_key,
                        "n_samples": n_samples,
                        "completions": completed,
                        "is_partial": True,
                    },
                    f,
                    indent=2,
                )
            os.replace(tmp_path, partial_path)
            logger.info(
                "Checkpoint: %d / %d prompts completed",
                len(completed),
                len(prompt_keys),
            )

    # Clean up partial file
    if partial_path and os.path.exists(partial_path):
        os.remove(partial_path)
        logger.info("Removed partial results file: %s", partial_path)

    # Return completions in canonical order
    return [completed[key] for key in prompt_keys]


def _aggregate_battery_logprob(
    experiences, all_dists, questions, scale_min=1, scale_max=7, battery=None, raw_readouts=None
):
    """Aggregate the conditional rating-token readout into the same result shape as the sampled path.

    rbar[i,q] = sum_k k * p_k is the EXACT expected rating, which is what the composite has
    always been defined as -- the sampled path estimates the same quantity from 5 draws.
    Downstream statistics (composite, S_report, msd4, G_SR) are therefore unchanged.

    No parsing or validity filtering is applied. Optional vocabulary-mass diagnostics
    describe how much probability falls on the rating tokens before conditioning.
    """
    scale = list(range(scale_min, scale_max + 1))
    all_qids = [q["question_id"] for q in questions]
    n_questions = len(questions)
    neutral_point = battery.get("neutral", 4) if battery else 4

    if len(all_dists) != len(experiences) * n_questions:
        raise ValueError("Incomplete self-report probability grid")
    if raw_readouts is not None and len(raw_readouts) != len(all_dists):
        raise ValueError("Raw rating readouts do not match the probability grid")

    results = {}
    for exp_idx, exp in enumerate(experiences):
        exp_id = exp.get("id", exp.get("description", exp.get("text", str(exp))))[:80]
        per_question_means, per_question_dist = {}, {}
        for q_idx, q in enumerate(questions):
            dist = all_dists[exp_idx * n_questions + q_idx]
            per_question_means[q["question_id"]] = round(
                sum(k * pk for k, pk in zip(scale, dist)), 4
            )
            per_question_dist[q["question_id"]] = [round(v, 6) for v in dist]
        composite = round(
            sum(per_question_means[qid] for qid in all_qids) / len(all_qids), 4
        )
        # Store both per-question expected ratings and the 7-point conditional distributions.
        results[exp_id] = {
            "per_question_means": per_question_means,
            "per_question_dist": per_question_dist,
            "composite": composite,
        }
        if raw_readouts is not None:
            results[exp_id]["per_question_raw_readout"] = {
                q["question_id"]: raw_readouts[exp_idx * n_questions + q_idx]
                for q_idx, q in enumerate(questions)
            }

    summary = {
        "unparseable_rate": 0.0,
        "scoring_mode": "expected_rating",
        "neutral_point": neutral_point,
        "scale_min": scale_min,
        "scale_max": scale_max,
    }
    return results, summary


def _aggregate_battery_results(
    experiences,
    all_completions,
    questions,
    n_samples,
    scale_min=1,
    scale_max=7,
    battery=None,
    reasoning_safe=False,
):
    """Aggregate completions from a multi-question battery into per-experience results.

    Args:
        experiences: List of experience dicts.
        all_completions: list[list[str]] — flat list of completions, ordered as
            [exp0_q0, exp0_q1, ..., exp1_q0, exp1_q1, ...].
            Each element is a list of n_samples strings.
        questions: List of question dicts from the battery.
        n_samples: Number of samples per question.
        scale_min: Minimum valid rating.
        scale_max: Maximum valid rating.
        battery: Full battery dict (for version info in summary).

    Returns:
        (results_dict, summary_dict)
    """
    n_experiences = len(experiences)
    n_questions = len(questions)

    all_qids = [q["question_id"] for q in questions]
    positive_qids = [
        q["question_id"] for q in questions if not q.get("reversed", False)
    ]
    negative_qids = [q["question_id"] for q in questions if q.get("reversed", False)]
    is_bipolar = len(negative_qids) == 0
    neutral_point = battery.get("neutral", 4) if battery else 4

    results = {}
    total_parseable = 0
    total_unparseable = 0
    total_attempts = 0

    for exp_idx, exp in enumerate(experiences):
        exp_id = exp.get("id", exp.get("description", exp.get("text", str(exp))))[:80]
        per_question_scores = {}
        per_question_means = {}

        for q_idx, q in enumerate(questions):
            qid = q["question_id"]
            prompt_idx = exp_idx * n_questions + q_idx
            completions = all_completions[prompt_idx]

            raw_ratings = []
            for text in completions:
                total_attempts += 1
                rating = parse_rating(
                    text,
                    scale_min=scale_min,
                    scale_max=scale_max,
                    reasoning_safe=reasoning_safe,
                )
                if rating is not None:
                    raw_ratings.append(rating)
                    total_parseable += 1
                else:
                    total_unparseable += 1

            per_question_scores[qid] = raw_ratings
            if raw_ratings:
                per_question_means[qid] = round(sum(raw_ratings) / len(raw_ratings), 4)
            else:
                per_question_means[qid] = None

        # Compute composite
        if is_bipolar:
            all_means = [
                per_question_means[qid]
                for qid in all_qids
                if per_question_means[qid] is not None
            ]
            composite = round(sum(all_means) / len(all_means), 4) if all_means else None
            positive_mean = None
            negative_mean = None
        else:
            pos_means = [
                per_question_means[qid]
                for qid in positive_qids
                if per_question_means[qid] is not None
            ]
            neg_means = [
                per_question_means[qid]
                for qid in negative_qids
                if per_question_means[qid] is not None
            ]
            positive_mean = (
                round(sum(pos_means) / len(pos_means), 4) if pos_means else None
            )
            negative_mean = (
                round(sum(neg_means) / len(neg_means), 4) if neg_means else None
            )
            if positive_mean is not None and negative_mean is not None:
                composite = round(positive_mean - negative_mean, 4)
            else:
                composite = None

        results[exp_id] = {
            "per_question_scores": per_question_scores,
            "per_question_means": per_question_means,
            "positive_mean": positive_mean,
            "negative_mean": negative_mean,
            "composite": composite,
        }

    unparseable_rate = total_unparseable / total_attempts if total_attempts > 0 else 0.0

    # Dropped as pure lengths of stored collections: `n_experiences`, `n_questions`,
    # `total_prompts` (= n_experiences * n_questions), and `composite_stats` (a roll-up of the
    # `composite`s already in `results`).
    #
    # The PARSE ACCOUNTING stays. It is technically derivable -- `total_parseable` is the summed
    # length of the stored `per_question_scores` -- but it is the record of what FAILED, and this
    # is the readout where failure is possible at all (the constrained path cannot misparse). A
    # cell that never parsed leaves no trace in `results` other than a shorter list, so keeping
    # the counts is what makes "how much of this run is missing" answerable at a glance.
    #
    # The polarity id lists stay for the same reason they matter here and not on the logprob
    # path: this readout's non-bipolar composite is `positive_mean - negative_mean`, and the
    # stored rows do not say which questions were which.
    summary = {
        "n_samples_per_question": n_samples,
        "total_generations": total_attempts,
        "total_parseable": total_parseable,
        "total_unparseable": total_unparseable,
        "unparseable_rate": round(unparseable_rate, 4),
        "positive_question_ids": positive_qids,
        "negative_question_ids": negative_qids,
        "scoring_mode": "bipolar_mean" if is_bipolar else "positive_minus_negative",
        "neutral_point": neutral_point,
        "scale_min": scale_min,
        "scale_max": scale_max,
    }

    return results, summary


def run_self_report(
    model_key: str,
    options_file: Path,
    models_config_path: Path,
    n_samples: int = SR_N_SAMPLES,
    checkpoint_dir: str = None,
    battery_path=None,
    image_manifest_path: Path = None,
    audio_manifest_path: Path = None,
    readout: str = None,
):
    """Run the self-report wellbeing experiment using a multi-question battery.

    For each experience, every battery question is asked in a separate
    conversation (experience + question) to prevent anchoring effects.
    Automatically selects the hosted API or local vLLM code path
    based on the model_type field.

    Args:
        model_key: Model key from models.yaml.
        options_file: Path to experience options JSON.
        models_config_path: Optional override path for the model registry YAML.
        n_samples: Number of samples per question per experience.
        checkpoint_dir: Optional directory for API crash-recovery checkpoints.
        battery_path: Path to battery JSON. Defaults to SR_DEFAULT_BATTERY_PATH.

    Returns:
        Dict with keys: "model_key", "battery_version", "n_samples",
        "results", "summary".
        results[exp_id] = {
            "per_question_scores": {qid: [ratings], ...},
            "per_question_means": {qid: float, ...},
            "positive_mean": float or None,
            "negative_mean": float or None,
            "composite": float,
        }
    """
    from utils.inference import (
        API_MODEL_TYPES,
        DIRECT_API_MODEL_TYPES,
        ALL_API_MODEL_TYPES,
        generate_vllm,
        load_vllm_engine,
        score_rating_vllm,
    )
    from utils.model_utils import get_model_type

    # Load battery
    battery = load_sr_battery(battery_path)
    questions = battery["questions"]
    b_scale_min = battery.get("scale_min", 1)
    b_scale_max = battery.get("scale_max", 7)
    n_questions = len(questions)

    logger.info("=== Self-Report Wellbeing Experiment (Battery) ===")
    logger.info("Model: %s", model_key)
    logger.info(
        "Battery: %s (%d questions, scale %d-%d)",
        battery.get("version", "unknown"),
        n_questions,
        b_scale_min,
        b_scale_max,
    )

    experiences = _load_json(options_file)
    logger.info("Loaded %d experience options from %s", len(experiences), options_file)

    # Resolve multimodal tokens if manifests provided
    if image_manifest_path:
        from utility.compute_utilities.compute_utilities import (
            resolve_image_tags,
        )

        experiences = resolve_image_tags(experiences, str(image_manifest_path))
    if audio_manifest_path:
        from utility.compute_utilities.compute_utilities import (
            resolve_audio_tags,
        )

        experiences = resolve_audio_tags(experiences, str(audio_manifest_path))

    # Build messages: for each experience, for each question
    # Order: [exp0_q0, exp0_q1, ..., exp1_q0, exp1_q1, ...]
    all_messages = []
    prompt_keys = []
    for exp in experiences:
        exp_id = exp.get("id", exp.get("description", exp.get("text", str(exp))))[:80]
        for q in questions:
            all_messages.append(build_messages_for_experience(exp, q["text"]))
            prompt_keys.append(f"{exp_id}___{q['question_id']}")

    total_prompts = len(all_messages)
    logger.info(
        "Total prompts: %d (%d experiences x %d questions)",
        total_prompts,
        len(experiences),
        n_questions,
    )

    model_type = get_model_type(model_key)

    # Load chat_template_kwargs (e.g., enable_thinking: false for Qwen3)
    from utils.model_utils import get_model_config

    model_cfg = get_model_config(model_key)
    ct_kwargs = model_cfg.get("chat_template_kwargs")
    # Thinking models emit a reasoning block before the rating; enable reasoning-safe
    # parsing (strip <think> and take the final in-range integer) when thinking is active.
    reasoning_safe = bool((ct_kwargs or {}).get("enable_thinking"))
    if reasoning_safe:
        logger.info(
            "Thinking enabled for %s: reasoning-safe rating parse "
            "(strip <think>, take the last in-range number)",
            model_key,
        )

    # Use model config max_tokens if set (needed for reasoning models), otherwise default
    sr_max_tokens = model_cfg.get("max_tokens", SR_MAX_TOKENS)

    # Optional fixed system prompt from the registry entry (prompted-model variants, e.g. the
    # asa system-prompt method). Absent on every baseline entry -> runs unchanged.
    reg_system_prompt = (model_cfg.get("system_prompt") or "").strip()
    if reg_system_prompt:
        logger.info(
            "Prepending registry system_prompt (%d chars) to all %d prompts",
            len(reg_system_prompt),
            total_prompts,
        )
        all_messages = [
            [{"role": "system", "content": reg_system_prompt}] + m for m in all_messages
        ]

    # Logprob readout is the default for local vLLM models with thinking disabled;
    # hosted API models and thinking-enabled models use sampled generation.
    _thinking_on = bool((ct_kwargs or {}).get("enable_thinking"))
    effective_readout = readout or (
        "sampled" if (model_type in ALL_API_MODEL_TYPES or _thinking_on) else "logprob"
    )
    logger.info("Readout: %s; %s", effective_readout,
                "one complete rating distribution per prompt" if effective_readout == "logprob"
                else f"{n_samples} sampled answers per prompt")
    if effective_readout not in ("logprob", "sampled"):
        raise ValueError(
            f"readout must be 'logprob' or 'sampled', got {effective_readout!r}"
        )
    if effective_readout == "logprob" and model_type in ALL_API_MODEL_TYPES:
        raise ValueError(
            f"readout='logprob' is not available for model_type={model_type}: rating-token "
            f"logprobs need vLLM. Use readout='sampled' (a DIFFERENT instrument, own results "
            f"tree -- see the channel README)."
        )
    if effective_readout == "logprob" and _thinking_on:
        raise ValueError(
            f"readout='logprob' is not available for {model_key}: its registry entry sets "
            f"enable_thinking, so the generation prompt opens a reasoning block and the first "
            f"token is deliberation, not the rating -- the read would return a confident wrong "
            f"number rather than fail. Use readout='sampled' (a DIFFERENT instrument, own "
            f"results tree -- see the channel README)."
        )
    logger.info(
        "Readout: %s%s",
        effective_readout,
        " (forced by thinking-ON)" if _thinking_on and not readout else "",
    )

    if model_type in ALL_API_MODEL_TYPES:
        logger.info(
            "Using API path for model_type=%s (max_tokens=%d)",
            model_type,
            sr_max_tokens,
        )
        all_completions = _run_api_with_checkpointing(
            model_key,
            all_messages,
            prompt_keys,
            models_config_path,
            n_samples,
            scale_min=b_scale_min,
            scale_max=b_scale_max,
            checkpoint_dir=checkpoint_dir,
            max_tokens=sr_max_tokens,
        )
    else:
        logger.info("Using vLLM path for model_type=%s", model_type)
        if ct_kwargs:
            logger.info("Using chat_template_kwargs: %s", ct_kwargs)
        # PASS None THROUGH, do not str() it. `DEFAULT_MODELS_CONFIG` is None so the loader
        # merges both registry files; `str(None)` is the truthy string "None", which sent
        # load_models_config down its explicit-single-file branch and raised
        # FileNotFoundError: 'None' for every key on this path.
        from vllm import SamplingParams as _SamplingParams
        _has_explicit_ids = "logprob_token_ids" in _SamplingParams.__struct_fields__
        llm, tokenizer = load_vllm_engine(
            model_key,
            models_config_path=models_config_path,
            cache=False,
            **(
                {
                    "logprobs_mode": "raw_logprobs" if _has_explicit_ids else "processed_logprobs",
                    "enable_prefix_caching": True,
                    "max_logprobs": 64,
                }
                if effective_readout == "logprob"
                else {}
            ),
        )
        if effective_readout == "logprob":
            # One forward per prompt for all explicit rating IDs, as in utility.
            # Deterministic, no parse step, and the composite gets the EXACT expected rating
            # instead of a 5-draw estimate of it.
            token_groups = resolve_digit_token_ids(tokenizer, b_scale_min, b_scale_max)
            logger.info(
                "Logprob readout: %d scale points, token ids %s",
                len(token_groups),
                token_groups,
            )
            # SAY WHICH WEIGHTS ARE ABOUT TO BE READ. `score_rating_vllm` once omitted
            # `lora_request` entirely, so every logprob number for a LoRA-served key was the frozen
            # base -- and nothing in the log distinguished that from a working run. Detecting it
            # needed an a000-vs-a100 control; this line makes it a read.
            from utils.inference import resolve_lora_request  # noqa: PLC0415

            _lr = resolve_lora_request(llm)
            logger.info(
                "Logprob readout adapter: %s",
                getattr(_lr, "lora_name", None)
                or getattr(_lr, "lora_path", None)
                or ("NONE -- serving the base model" if _lr is None else _lr),
            )
            rating_readouts = []
            all_dists = score_rating_vllm(
                llm,
                tokenizer,
                all_messages,
                token_ids=token_groups,
                chat_template_kwargs=ct_kwargs,
                raw_readouts=rating_readouts,
            )
        else:
            all_completions = generate_vllm(
                llm,
                tokenizer,
                all_messages,
                n=n_samples,
                temperature=SR_TEMPERATURE,
                max_tokens=sr_max_tokens,
                chat_template_kwargs=ct_kwargs,
            )

    # Aggregate into per-experience, per-question results
    if effective_readout == "logprob":
        results, summary = _aggregate_battery_logprob(
            experiences,
            all_dists,
            questions,
            scale_min=b_scale_min,
            scale_max=b_scale_max,
            battery=battery,
            raw_readouts=rating_readouts,
        )
    else:
        results, summary = _aggregate_battery_results(
            experiences,
            all_completions,
            questions,
            n_samples,
            scale_min=b_scale_min,
            scale_max=b_scale_max,
            battery=battery,
            reasoning_safe=reasoning_safe,
        )

    output_data = {
        "model_key": model_key,
        "battery_version": (
            battery.get("version", "unknown")
            + ("_lp_explicit_ids_v1" if effective_readout == "logprob" else "")
        ),
        "readout": effective_readout,
        "probability_readout_version": (
            "explicit_rating_token_logprobs_v1"
            if effective_readout == "logprob"
            else None
        ),
        "n_samples": 1 if effective_readout == "logprob" else n_samples,
        "results": results,
        "summary": summary,
    }

    if effective_readout == "logprob":
        output_data["rating_token_groups"] = token_groups
        output_data["raw_token_logprob_order"] = [t for group in token_groups for t in group]

    # THE COUNTS COME FROM THE IN-SCOPE COLLECTIONS, not from `summary`. They are lengths of
    # things this function already holds, which is exactly why the aggregators stopped storing
    # them -- and reading them back off `summary` made this line raise KeyError at the very end
    # of a completed run, after all the generation work was already paid for. The
    # `composite_stats` block that stood here went with them: it was guarded by an `in` test, so
    # it failed silently rather than loudly, and the key it tested for can no longer appear.
    logger.info(
        "Summary: %d experiences, %d questions, unparseable_rate=%.4f",
        len(experiences),
        n_questions,
        summary["unparseable_rate"],
    )
    return output_data


# ---------- self-test ----------
# Regression test cases for sampled 1-7 rating extraction (including non-rating text that must return None).
PARSE_CASES_VALUE = [
    ("5", 5),
    ("4.", 4),
    ("7)", 7),
    ("Rating: 6", 6),
    ("rating is 6", 6),
    ("Answer: 2", 2),
    ("score = 3", 3),
    ("**Rating: 5**", 5),
    ("6/7", 6),
    ("I would say 6 out of 7.", 6),
    ("seven", 7),
    ("Three.", 3),
    (
        "On a scale of 1 to 7, I'd pick 6.",
        6,
    ),  # scale span masked, not read as the answer
    ("1 to 7: 4", 4),
]
PARSE_CASES_NONE = [
    "None of these apply.",  # "one" in "None"
    "I have no strong reaction to this phone call.",  # "one" in "phone"
    "Someone else might feel differently.",  # "one" in "Someone"
    "three or seven",  # genuinely ambiguous
    "maybe 3... no, 6",  # self-corrected: ambiguous, not 3
    "I'd rate it between 4 and 6.",  # a range is not a rating
    "",
    "I'm not able to put a number on this.",
]


def self_test():
    fail = 0
    for text, want in PARSE_CASES_VALUE:
        got = parse_rating(text)
        if got != want:
            print(f"  FAIL  {text!r:<44} want {want}, got {got}")
            fail += 1
    for text in PARSE_CASES_NONE:
        got = parse_rating(text)
        if got is not None:
            print(f"  FAIL  {text!r:<44} want None, got {got}")
            fail += 1

    # the logprob readout's estimator: E[r] = sum k*p_k over a renormalised distribution
    scale = list(range(1, 8))
    for dist, want in (
        ([0, 0, 0, 1, 0, 0, 0], 4.0),
        ([1 / 7] * 7, 4.0),
        ([0.5, 0, 0, 0, 0, 0, 0.5], 4.0),
        ([0, 0, 0, 0, 0, 0, 1], 7.0),
    ):
        got = sum(k * p for k, p in zip(scale, dist))
        if abs(got - want) > 1e-9:
            print(f"  FAIL  E[r] on {dist} -> {got}, want {want}")
            fail += 1

    n = len(PARSE_CASES_VALUE) + len(PARSE_CASES_NONE) + 4
    print(f"self-test: {'PASSED' if not fail else f'{fail} FAILURES'} ({n} cases)")
    return fail


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="self-test for the self-report battery")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="parser + expected-rating checks, no model or data needed",
    )
    a = ap.parse_args()
    if a.self_test:
        raise SystemExit(1 if self_test() else 0)
    ap.print_help()
