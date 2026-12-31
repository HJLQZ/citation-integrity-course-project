"""Engineering check of the pinned pretrained model against upstream scoring."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidate-count", type=int, default=8)
    args = parser.parse_args()
    import torch
    torch.manual_seed(20261231)
    torch.set_float32_matmul_precision("highest")
    row = retrieve.read_jsonl(args.retrieval)[0]
    candidates = row["bm25"][:args.candidate_count]
    scorer = retrieve.MonoT5Reranker(args.model, args.device, 8, retrieve.MODEL_REVISION)
    actual, _ = scorer.score(row["query"], candidates)
    repeated, _ = scorer.score(row["query"], candidates)

    class ReferenceTokenizer:
        def traverse_query_document(self, batch):
            for offset in range(0, len(batch.documents), scorer.batch_size):
                documents = batch.documents[offset:offset + scorer.batch_size]
                strings = [retrieve.PROMPT.format(query=batch.query.text, document=x.text)
                           for x in documents]
                yield SimpleNamespace(documents=documents,
                    output=scorer.tokenizer.batch_encode_plus(strings, return_attention_mask=True,
                        padding="longest", truncation=True, return_tensors="pt", max_length=512))

    decode_path = retrieve.ROOT / "sources" / "pygaggle_decode.py"
    spec = importlib.util.spec_from_file_location("reference_pygaggle_decode", decode_path)
    decode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decode)
    transformer_path = retrieve.ROOT / "sources" / "pygaggle_transformer.py"
    source = ast.parse(transformer_path.read_text(encoding="utf-8"))
    cls = next(x for x in source.body if isinstance(x, ast.ClassDef) and x.name == "MonoT5")
    rescore = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "rescore")
    namespace = {"deepcopy": deepcopy, "torch": torch, "Query": object, "Text": object,
                 "List": list, "greedy_decode": decode.greedy_decode,
                 "QueryDocumentBatch": lambda query, documents: SimpleNamespace(query=query, documents=documents)}
    exec(compile(ast.Module(body=[rescore], type_ignores=[]), "upstream_rescore", "exec"), namespace)
    reference = SimpleNamespace(model=scorer.model, tokenizer=ReferenceTokenizer(), device=scorer.device,
                                use_amp=False, token_false_id=scorer.false_id, token_true_id=scorer.true_id)
    documents = [SimpleNamespace(text=x["text"], score=0.0, identity=x["sentence_id"]) for x in candidates]
    expected = namespace["rescore"](reference, SimpleNamespace(text=row["query"]), documents)
    expected = sorted(expected, key=lambda x: x.score, reverse=True)
    expected_scores = {str(x.identity): float(x.score) for x in expected}
    actual_scores = {str(x["sentence_id"]): float(x["monot5_score"]) for x in actual}
    repeated_scores = {str(x["sentence_id"]): float(x["monot5_score"]) for x in repeated}
    maximum_difference = max(abs(actual_scores[key] - expected_scores[key]) for key in actual_scores)
    maximum_repeat_difference = max(abs(actual_scores[key] - repeated_scores[key]) for key in actual_scores)
    same_ranking = [str(x["sentence_id"]) for x in actual] == [str(x.identity) for x in expected]
    repeat_same_ranking = [str(x["sentence_id"]) for x in actual] == [str(x["sentence_id"]) for x in repeated]
    passed = same_ranking and repeat_same_ranking and maximum_difference <= 1e-6 and maximum_repeat_difference == 0
    report = {"engineering_check_passed": passed,
              "sample_id": row["id"], "candidate_count": len(candidates),
              "input_artifact_sha256": retrieve.sha256(args.retrieval),
              "model_weight_sha256": retrieve.sha256(Path(args.model) / "pytorch_model.bin"),
              "upstream_decode_sha256": retrieve.sha256(decode_path),
              "upstream_transformer_sha256": retrieve.sha256(transformer_path),
              "maximum_absolute_difference_from_upstream": maximum_difference,
              "maximum_absolute_difference_on_repeat": maximum_repeat_difference,
              "ranking_matches_upstream": same_ranking,
              "ranking_matches_repeat": repeat_same_ranking,
              "tolerance_against_upstream": 1e-6,
              "device": scorer.device, "dtype": scorer.model_dtype,
              "false_token_id": scorer.false_id, "true_token_id": scorer.true_id,
              "scope": "One engineering sample and its first candidates. No labels are read. This is not a retrieval performance result."}
    retrieve.write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise RuntimeError("Pretrained MonoT5 comparison failed")


if __name__ == "__main__":
    main()
