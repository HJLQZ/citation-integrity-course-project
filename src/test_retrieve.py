"""Focused protocol, numerical-equivalence and optional Lucene integration tests."""
from __future__ import annotations
import importlib.util
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import retrieve


class RetrievalProtocolTests(unittest.TestCase):
    def test_rejects_nested_gold_or_historical_answers(self):
        for value in [{"label": "ACCURATE"}, {"meta": {"GT": 1}},
                      {"x": [{"evidence_segments": []}]}, {"gold_sentence_ids": [1]}]:
            with self.assertRaises(ValueError):
                retrieve.ensure_no_gold(value)
        retrieve.ensure_no_gold({"id": "x", "query": "Normal biomedical claim", "reference_id": "001_PMC1"})

    def test_validates_reference_and_unique_sentence_ids(self):
        inputs = [{"id": "a", "reference_id": "r", "query": "claim"}]
        corpus = [{"reference_id": "r", "sentences": [{"sentence_id": "s", "text": "text"}]}]
        self.assertEqual(set(retrieve.validate_inputs(inputs, corpus)), {"r"})
        with self.assertRaises(ValueError):
            retrieve.validate_inputs(inputs + inputs, corpus)
        with self.assertRaises(ValueError):
            retrieve.validate_inputs(inputs, [{"reference_id": "r", "sentences": corpus[0]["sentences"] * 2}])

    def test_base64_roundtrip(self):
        for string in ["", "a\tb\nc", "肠道微生物 α β", "<|multi_cit|>"]:
            self.assertEqual(retrieve.b64decode(retrieve.b64encode(string)), string)

    def test_resume_requires_matching_signature_and_unique_ids(self):
        directory = retrieve.ROOT / "work"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test_retrieval_", dir=directory) as temporary:
            output = Path(temporary) / "predictions.jsonl"
            output.write_text(json.dumps({"id": "a", "run_signature": "s"}) + "\n", encoding="utf-8")
            self.assertEqual(set(retrieve.load_completed(output, "s")), {"a"})
            with self.assertRaises(RuntimeError):
                retrieve.load_completed(output, "different")
            output.write_text(output.read_text(encoding="utf-8") * 2, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                retrieve.load_completed(output, "s")

    def test_prompt_matches_upstream_pygaggle(self):
        self.assertEqual(retrieve.PROMPT.format(query="A", document="B"), "Query: A Document: B Relevant:")
        source = retrieve.ROOT / "sources" / "pygaggle_tokenize.py"
        if source.exists():
            self.assertIn("'Query: {query} Document: {document} Relevant:'", source.read_text(encoding="utf-8"))

    def test_resume_recovers_only_uncommitted_last_record(self):
        directory = retrieve.ROOT / "work"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test_retrieval_tail_", dir=directory) as temporary:
            output = Path(temporary) / "predictions.jsonl"
            valid = json.dumps({"id": "a", "run_signature": "s"}) + "\n"
            output.write_text(valid + '{"id": "b",', encoding="utf-8")
            recovered = retrieve.load_completed(output, "s")
            self.assertEqual(set(recovered), {"a"})
            self.assertEqual(output.read_text(encoding="utf-8"), valid)
            self.assertEqual(len(list(Path(temporary).glob("*.interrupted-*"))), 1)


class MonoT5EquivalenceTests(unittest.TestCase):
    @unittest.skipUnless((retrieve.ROOT / "sources" / "pygaggle_decode.py").is_file(),
                         "Optional Pygaggle decode source snapshot is not bundled")
    def test_one_step_forward_matches_upstream_greedy_decode(self):
        import torch
        from transformers import T5Config, T5ForConditionalGeneration
        torch.manual_seed(20261231)
        torch.set_num_threads(1)
        config = T5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1,
                          num_decoder_layers=1, num_heads=4, dropout_rate=0.0,
                          decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
        model = T5ForConditionalGeneration(config).eval()
        inputs = torch.tensor([[8, 9, 10, 1], [9, 8, 1, 0]])
        attention = (inputs != 0).long()
        reference_source = retrieve.ROOT / "sources" / "pygaggle_decode.py"
        self.assertTrue(reference_source.exists(), "Upstream decode source snapshot is required")
        spec = importlib.util.spec_from_file_location("reference_pygaggle_decode", reference_source)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        with torch.inference_mode():
            _, expected = reference.greedy_decode(model, inputs, length=1,
                                                  attention_mask=attention, return_last_logits=True)
            actual = model(input_ids=inputs, attention_mask=attention,
                           decoder_input_ids=torch.zeros((2, 1), dtype=torch.long),
                           use_cache=True).logits[:, -1, :]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(torch.log_softmax(actual[:, [2, 3]], dim=1)[:, 1],
                                   torch.log_softmax(expected[:, [2, 3]], dim=1)[:, 1],
                                   atol=1e-6, rtol=1e-6)

    def test_reranker_preserves_ties_and_official_tokenizer_options(self):
        import torch
        from types import SimpleNamespace

        class FakeTokenizer:
            calls = []

            def batch_encode_plus(self, strings, **kwargs):
                self.calls.append((strings, kwargs))
                return {"input_ids": torch.ones((len(strings), 3), dtype=torch.long),
                        "attention_mask": torch.ones((len(strings), 3), dtype=torch.long)}

        class FakeModel:
            def __call__(self, **inputs):
                logits = torch.zeros((inputs["input_ids"].shape[0], 1, 8))
                logits[:, :, 3] = 1.0
                return SimpleNamespace(logits=logits)

        scorer = object.__new__(retrieve.MonoT5Reranker)
        scorer.torch, scorer.device, scorer.batch_size, scorer.max_length = torch, "cpu", 2, 512
        scorer.tokenizer, scorer.model = FakeTokenizer(), FakeModel()
        scorer.false_id, scorer.true_id, scorer.decoder_start_id = 2, 3, 0
        candidates = [{"sentence_id": str(i), "text": f"document {i}"} for i in range(3)]
        result, elapsed = scorer.score("claim", candidates)
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual([x["sentence_id"] for x in result], ["0", "1", "2"])
        self.assertEqual([x["monot5_rank"] for x in result], [1, 2, 3])
        self.assertNotIn("monot5_score", candidates[0])
        self.assertEqual(scorer.tokenizer.calls[0][1], {"return_attention_mask": True,
            "padding": "longest", "truncation": True, "return_tensors": "pt", "max_length": 512})

    @unittest.skipUnless((retrieve.ROOT / "sources" / "pygaggle_decode.py").is_file()
                         and (retrieve.ROOT / "sources" / "pygaggle_transformer.py").is_file(),
                         "Optional Pygaggle source snapshots are not bundled")
    def test_full_scores_match_upstream_rescore_function(self):
        import torch
        from types import SimpleNamespace
        from transformers import T5Config, T5ForConditionalGeneration
        torch.manual_seed(71)
        config = T5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1,
                          num_decoder_layers=1, num_heads=4, dropout_rate=0.0,
                          decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
        model = T5ForConditionalGeneration(config).eval()

        class ToyTokenizer:
            def batch_encode_plus(self, strings, **kwargs):
                tokens = [[ord(char) % 50 + 2 for char in string][:120] + [1] for string in strings]
                length = max(map(len, tokens))
                ids = torch.tensor([x + [0] * (length - len(x)) for x in tokens])
                return {"input_ids": ids, "attention_mask": (ids != 0).long()}

        class ReferenceTokenizer:
            def traverse_query_document(self, batch):
                for offset in range(0, len(batch.documents), 2):
                    documents = batch.documents[offset:offset + 2]
                    strings = [retrieve.PROMPT.format(query=batch.query.text, document=x.text) for x in documents]
                    yield SimpleNamespace(documents=documents,
                        output=tokenizer.batch_encode_plus(strings))

        reference_decode_spec = importlib.util.spec_from_file_location("ref_decode_full",
            retrieve.ROOT / "sources" / "pygaggle_decode.py")
        reference_decode = importlib.util.module_from_spec(reference_decode_spec)
        reference_decode_spec.loader.exec_module(reference_decode)
        source = ast.parse((retrieve.ROOT / "sources" / "pygaggle_transformer.py").read_text(encoding="utf-8"))
        cls = next(x for x in source.body if isinstance(x, ast.ClassDef) and x.name == "MonoT5")
        rescore = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "rescore")
        namespace = {"deepcopy": deepcopy, "torch": torch, "Query": object, "Text": object,
                     "List": list, "greedy_decode": reference_decode.greedy_decode,
                     "QueryDocumentBatch": lambda query, documents: SimpleNamespace(query=query, documents=documents)}
        exec(compile(ast.Module(body=[rescore], type_ignores=[]), "upstream_rescore", "exec"), namespace)
        tokenizer = ToyTokenizer()
        reference = SimpleNamespace(model=model, tokenizer=ReferenceTokenizer(), device="cpu",
                                    use_amp=False, token_false_id=2, token_true_id=3)
        documents = [SimpleNamespace(text=text, score=0.0, identity=i)
                     for i, text in enumerate(["Long evidence sentence.", "Short.", "A third document."])]
        expected = namespace["rescore"](reference, SimpleNamespace(text="Biological claim"), documents)
        scorer = object.__new__(retrieve.MonoT5Reranker)
        scorer.torch, scorer.device, scorer.batch_size, scorer.max_length = torch, "cpu", 2, 512
        scorer.tokenizer, scorer.model = tokenizer, model
        scorer.false_id, scorer.true_id, scorer.decoder_start_id = 2, 3, 0
        actual, _ = scorer.score("Biological claim", [{"sentence_id": str(x.identity), "text": x.text} for x in documents])
        expected_sorted = sorted(expected, key=lambda x: x.score, reverse=True)
        self.assertEqual([x["sentence_id"] for x in actual], [str(x.identity) for x in expected_sorted])
        torch.testing.assert_close(torch.tensor([x["monot5_score"] for x in actual]),
                                   torch.tensor([x.score for x in expected_sorted]), rtol=1e-6, atol=1e-6)


@unittest.skipUnless(os.environ.get("ANSERINI_JAR"), "Set ANSERINI_JAR to run exact Java/Lucene integration")
class LuceneIntegrationTests(unittest.TestCase):
    def test_index_and_search_same_anserini_classes(self):
        directory = retrieve.ROOT / "work"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test_lucene_", dir=directory) as temporary:
            lucene = retrieve.LuceneBM25(Path(os.environ["ANSERINI_JAR"]), Path(temporary),
                os.environ.get("JAVA", "java"), os.environ.get("JAVAC", "javac"))
            sentences = [{"sentence_id": "s0", "text": "Cats purr and sleep in the afternoon."},
                         {"sentence_id": "s1", "text": "Dogs bark and run."},
                         {"sentence_id": "s2", "text": "Cats purr."}]
            index = lucene.index("ref", sentences)
            rows = [{"id": "q", "query": "cats purr", "reference_id": "ref"}]
            result = lucene.search(index, rows, sentences, 60)["q"]
            self.assertEqual(result["status"], "ok")
            self.assertEqual({x["sentence_id"] for x in result["candidates"]}, {"s0", "s2"})
            self.assertEqual(result["candidates"][0]["lucene_doc_id"], "sent_2")
            self.assertGreater(result["bm25_search_seconds"], 0)
            self.assertEqual(index, lucene.index("ref", sentences))

    def test_identical_documents_keep_lexicographic_local_document_ids(self):
        directory = retrieve.ROOT / "work"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test_lucene_ties_", dir=directory) as temporary:
            lucene = retrieve.LuceneBM25(Path(os.environ["ANSERINI_JAR"]), Path(temporary),
                os.environ.get("JAVA", "java"), os.environ.get("JAVAC", "javac"))
            sentences = [{"sentence_id": f"s{i}", "text": "Cats purr."} for i in range(12)]
            index = lucene.index("ref", sentences)
            rows = [{"id": "query\twith\nUnicode雪", "query": "cats purr", "reference_id": "ref"}]
            result = lucene.search(index, rows, sentences, 60)[rows[0]["id"]]
            self.assertEqual(result["status"], "ok")
            # SimpleSearcher runs ScoreTiesAdjusterReranker after its
            # lexicographic tie break, so the exposed scores are distinct.
            scores = [x["bm25_score"] for x in result["candidates"]]
            self.assertTrue(all(left > right for left, right in zip(scores, scores[1:])))
            self.assertEqual([x["lucene_doc_id"] for x in result["candidates"]],
                             sorted(f"sent_{i}" for i in range(12)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
