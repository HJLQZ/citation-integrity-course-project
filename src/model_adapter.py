"""Pure-PyTorch inference adapter for the official Citation-Integrity checkpoint.

The learned encoder and both task heads are loaded strictly.  Only document-level
label predictions are exposed because the paper sets rationale loss weight to
zero.  The two-layer FeedForward implementation is imported unchanged from the
author repository.  This module performs no training and no online retrieval.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoTokenizer, LongformerConfig, LongformerModel


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "Citation-Integrity" / "CitationAccuracyClassificationCode" / "multivers"
ADDITIONAL_TOKENS = (
    "<|sec|>", "</|sec|>", "<|sec-title|>", "</|sec-title|>",
    "<|abs|>", "</|abs|>", "<|title|>", "</|title|>",
    "<|sent|>", "<|par|>", "<|cit|>", "<|multi_cit|>", "<|other_cit|>",
)
LABELS = ("NOT_ACCURATE", "IRRELEVANT", "ACCURATE")


def _official_feedforward() -> type[nn.Module]:
    source = UPSTREAM / "allennlp_feedforward.py"
    spec = importlib.util.spec_from_file_location("citation_integrity_official_feedforward", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official FeedForward from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FeedForward


FeedForward = _official_feedforward()


def _load_trusted_checkpoint(path: Path, *, mmap: bool = True) -> Mapping[str, Any]:
    """Load an author-linked Lightning checkpoint without importing Lightning.

    Public MultiVerS files pickle a ``ModelCheckpoint`` metadata object and a
    legacy argparse helper.  A minimal inert class is allow-listed for the
    weights-only unpickler.  No Lightning callback code is run or needed for
    inference and fine-tuning.
    """
    class ModelCheckpoint:
        pass

    ModelCheckpoint.__module__ = "pytorch_lightning.callbacks.model_checkpoint"

    def _gpus_arg_default(*args, **kwargs):
        return None

    _gpus_arg_default.__module__ = "pytorch_lightning.utilities.argparse"
    safe_types = [argparse.Namespace, ModelCheckpoint, _gpus_arg_default]
    try:
        with torch.serialization.safe_globals(safe_types):
            return torch.load(path, map_location="cpu", mmap=mmap, weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch releases that predate weights_only.
        # The caller must supply a checkpoint from the source pinned below.
        return torch.load(path, map_location="cpu", mmap=mmap, weights_only=False)


class InputTooLongError(ValueError):
    """The full input exceeds the declared model window and was not truncated."""
    def __init__(self, message: str, *, sequence_length: int | None = None,
                 max_length: int | None = None):
        super().__init__(message)
        self.sequence_length = sequence_length
        self.max_length = max_length


def load_tokenizer(path: str | Path, *, use_fast: bool = True):
    """Load local Longformer tokenizer and append the 13 original tokens in order."""
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=use_fast)
    tokenizer.add_tokens(list(ADDITIONAL_TOKENS))
    token_ids = tokenizer.convert_tokens_to_ids(list(ADDITIONAL_TOKENS))
    if len(set(token_ids)) != len(ADDITIONAL_TOKENS):
        raise ValueError("Added citation tokens must have distinct token IDs")
    for token, token_id in zip(ADDITIONAL_TOKENS, token_ids):
        encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
        if encoded != [token_id]:
            raise ValueError(f"Added token is not atomic: {token!r} -> {encoded}")
    return tokenizer


def tokenize_input(tokenizer, claim: str, sentences: Sequence[str], *,
                   title: str | None = None, max_length: int = 4096) -> dict[str, Any]:
    """Apply the author's string concatenation and global-attention rules.

    ``title=None`` and ``title=""`` intentionally remain different.  The public
    corpus contains empty-string titles, whose separator must be retained when
    that released format is used.  No labels or gold evidence are accepted.
    Inputs are rejected on overflow rather than silently removing content.
    """
    if not isinstance(claim, str) or not all(isinstance(sentence, str) for sentence in sentences):
        raise TypeError("claim and every evidence sentence must be strings")
    if title is not None and not isinstance(title, str):
        raise TypeError("title must be a string or None")
    if not sentences:
        raise ValueError("No evidence sentences. Handle empty-evidence status explicitly before tensorization.")
    cited_text = tokenizer.eos_token.join(sentences)
    if title is not None:
        cited_text = title + tokenizer.eos_token + cited_text
    tokenized = tokenizer(claim + tokenizer.eos_token + cited_text)
    if len(tokenized["input_ids"]) > max_length:
        raise InputTooLongError(f"Input has {len(tokenized['input_ids'])} tokens, exceeding {max_length}",
                                sequence_length=len(tokenized["input_ids"]), max_length=max_length)
    ids = torch.tensor(tokenized["input_ids"], dtype=torch.long)
    eos = (ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
    if not len(eos):
        raise ValueError("Tokenization produced no EOS separator")
    global_attention = ((ids == tokenizer.bos_token_id) | (ids == tokenizer.eos_token_id)
                        | (torch.arange(len(ids)) < eos[0]))
    tokenized["global_attention_mask"] = global_attention.to(torch.long).tolist()
    sentence_indices = eos[1 if title is None else 2:].tolist()
    if len(sentence_indices) != len(sentences):
        raise ValueError(f"Expected {len(sentences)} sentence end tokens, found {len(sentence_indices)}")
    return {"tokenized": {field: list(tokenized[field]) for field in
                           ("input_ids", "attention_mask", "global_attention_mask")},
            "abstract_sent_idx": sentence_indices, "claim_sent_idx": int(eos[0]),
            "sequence_length": len(ids), "title_is_none": title is None}


def collate_inputs(entries: Sequence[Mapping[str, Any]], *, pad_token_id: int,
                   device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Right-pad only the model input tensors, retaining global-attention masks."""
    if not entries:
        raise ValueError("Cannot collate an empty batch")
    raw = [entry.get("tokenized", entry) for entry in entries]
    length = max(len(entry["input_ids"]) for entry in raw)
    pad_values = {"input_ids": pad_token_id, "attention_mask": 0, "global_attention_mask": 0}
    result = {}
    for field, pad in pad_values.items():
        rows = []
        for entry in raw:
            values = list(entry[field])
            if len(values) != len(entry["input_ids"]):
                raise ValueError(f"Input lengths disagree for {field}")
            rows.append(values + [pad] * (length - len(values)))
        result[field] = torch.tensor(rows, dtype=torch.long, device=device)
    return result


def _to_plain(value: Any) -> Any:
    if isinstance(value, argparse.Namespace):
        return {key: _to_plain(val) for key, val in vars(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _to_plain(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_plain(val) for val in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


class CitationIntegrityModel(nn.Module):
    """Longformer encoder with the unchanged author-provided classification heads."""
    def __init__(self, config: LongformerConfig, *, num_labels: int = 3,
                 label_threshold: float | None = None):
        super().__init__()
        if num_labels != len(LABELS):
            raise ValueError(f"The released task has {len(LABELS)} labels, got {num_labels}")
        self.encoder = LongformerModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.label_classifier = FeedForward(
            input_dim=config.hidden_size, num_layers=2,
            hidden_dims=[config.hidden_size, num_labels],
            activations=[nn.GELU(), nn.Identity()], dropout=[self.dropout.p, 0])
        self.rationale_classifier = FeedForward(
            input_dim=2 * config.hidden_size, num_layers=2,
            hidden_dims=[config.hidden_size, 1],
            activations=[nn.GELU(), nn.Identity()], dropout=[self.dropout.p, 0])
        self.label_threshold = label_threshold
        self.nei_label = 1
        self.load_report: dict[str, Any] = {}

    def forward(self, tokenized: Mapping[str, torch.Tensor], *,
                output_attentions: bool = False) -> dict[str, torch.Tensor]:
        encoded = self.encoder(**tokenized, output_attentions=output_attentions, return_dict=True)
        pooled_output = self.dropout(encoded.pooler_output)
        logits = self.label_classifier(pooled_output)
        probabilities = torch.softmax(logits, dim=1)
        if self.label_threshold is None:
            predicted = logits.argmax(dim=1)
        else:
            scores = probabilities.clone()
            scores[:, self.nei_label] = self.label_threshold
            predicted = scores.argmax(dim=1)
        return {"label_logits": logits, "label_probs": probabilities,
                "predicted_labels": predicted}

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, config_path: str | Path, *,
                        device: str | torch.device = "cpu", mmap: bool = True):
        """Load a trusted, author-linked checkpoint with strict tensor validation.

        PyTorch Lightning checkpoints are Python pickle containers.  This method
        must only be used with the official checkpoint whose provenance and hash
        are recorded by the asset downloader.  No network download occurs here.
        The optimizer state and old training framework are not used for inference.
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint = _load_trusted_checkpoint(checkpoint_path, mmap=mmap)
        if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint:
            raise ValueError("Expected a Lightning checkpoint containing state_dict")
        state = dict(checkpoint["state_dict"])
        hyper = _to_plain(checkpoint.get("hyper_parameters", {}))
        hparams = hyper.get("hparams", hyper) if isinstance(hyper, Mapping) else {}
        if not isinstance(hparams, Mapping):
            raise ValueError("Unsupported checkpoint hyper_parameters layout")
        config_path = Path(config_path)
        config = (LongformerConfig.from_json_file(str(config_path)) if config_path.is_file()
                  else LongformerConfig.from_pretrained(str(config_path), local_files_only=True))
        vocab_size, hidden_size = state["encoder.embeddings.word_embeddings.weight"].shape
        if config.hidden_size != hidden_size:
            raise ValueError(f"Config hidden size {config.hidden_size} != checkpoint {hidden_size}")
        layer_ids = {int(key.split(".")[3]) for key in state if key.startswith("encoder.encoder.layer.")}
        if layer_ids != set(range(config.num_hidden_layers)):
            raise ValueError(f"Config layer count {config.num_hidden_layers} disagrees with checkpoint {sorted(layer_ids)}")
        intermediate = state["encoder.encoder.layer.0.intermediate.dense.weight"].shape[0]
        if intermediate != config.intermediate_size:
            raise ValueError("Config intermediate size disagrees with checkpoint")
        if state["encoder.embeddings.position_embeddings.weight"].shape[0] != config.max_position_embeddings:
            raise ValueError("Config maximum positions disagree with checkpoint")
        config.vocab_size = int(vocab_size)
        config.output_attentions = False
        config.output_hidden_states = False
        config.gradient_checkpointing = False
        num_labels = int(state["label_classifier._linear_layers.1.weight"].shape[0])
        model = cls(config, num_labels=num_labels, label_threshold=hparams.get("label_threshold"))
        expected = model.state_dict()
        dropped = []
        historical_buffer = "encoder.embeddings.position_ids"
        if historical_buffer in state and historical_buffer not in expected:
            value = state.pop(historical_buffer)
            canonical = torch.arange(config.max_position_embeddings, dtype=value.dtype).unsqueeze(0)
            if value.shape != canonical.shape or not torch.equal(value.cpu(), canonical):
                raise ValueError("Historical position_ids buffer is not canonical")
            dropped.append(historical_buffer)
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        wrong_shapes = {key: {"expected": list(expected[key].shape), "checkpoint": list(state[key].shape)}
                        for key in set(expected) & set(state)
                        if tuple(expected[key].shape) != tuple(state[key].shape)}
        if missing or unexpected or wrong_shapes:
            raise ValueError(json.dumps({"missing_keys": missing, "unexpected_keys": unexpected,
                                        "wrong_shapes": wrong_shapes}, ensure_ascii=False, indent=2))
        result = model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        model.requires_grad_(False)
        model.load_report = {
            "checkpoint_path": str(checkpoint_path), "epoch": _to_plain(checkpoint.get("epoch")),
            "global_step": _to_plain(checkpoint.get("global_step")),
            "original_lightning_version": checkpoint.get("pytorch-lightning_version"),
            "hyper_parameters": hyper, "vocab_size": int(vocab_size),
            "hidden_size": int(hidden_size), "num_hidden_layers": config.num_hidden_layers,
            "num_labels": num_labels, "label_order": list(LABELS),
            "label_threshold": model.label_threshold, "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys), "dropped_historical_buffers": dropped,
            "rationale_head_loaded": True, "rationale_head_used": False,
            "output_attentions": False, "device": str(device),
        }
        return model

    def validate_tokenizer(self, tokenizer) -> dict[str, Any]:
        size = self.encoder.embeddings.word_embeddings.num_embeddings
        if len(tokenizer) != size:
            raise ValueError(f"Tokenizer has {len(tokenizer)} tokens, checkpoint embeddings have {size}")
        token_ids = tokenizer.convert_tokens_to_ids(list(ADDITIONAL_TOKENS))
        if max(token_ids) >= size or len(set(token_ids)) != len(ADDITIONAL_TOKENS):
            raise ValueError("Added token IDs do not fit checkpoint embeddings")
        return {"tokenizer_size": len(tokenizer), "embedding_size": size,
                "added_tokens": dict(zip(ADDITIONAL_TOKENS, token_ids))}

    @torch.inference_mode()
    def predict_batch(self, tokenized: Mapping[str, torch.Tensor]) -> list[dict[str, Any]]:
        if self.training:
            raise RuntimeError("Call model.eval() before prediction")
        outputs = self(tokenized)
        logits = outputs["label_logits"].detach().float().cpu().tolist()
        probabilities = outputs["label_probs"].detach().float().cpu().tolist()
        indices = outputs["predicted_labels"].detach().cpu().tolist()
        return [{"predicted_label": LABELS[index], "predicted_label_index": index,
                 "label_logits": row_logits, "label_probs": row_probs}
                for index, row_logits, row_probs in zip(indices, logits, probabilities)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a trusted official Citation-Integrity checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.tokenizer)
    model = CitationIntegrityModel.from_checkpoint(args.checkpoint, args.tokenizer, device=args.device)
    report = dict(model.load_report)
    report["tokenizer_validation"] = model.validate_tokenizer(tokenizer)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
