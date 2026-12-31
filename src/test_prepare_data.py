"""Data-integrity tests, including byte-identical independent regeneration."""
import collections
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from prepare_data import (
    ROOT, VERSION, ContextMatcher, FINE_TO_COARSE, TARGET_RE,
    file_sha256, normalize_query, prepare, read_jsonl, sha256,
)


class DataProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ROOT / "data"
        cls.inputs = {s: read_jsonl(cls.data / "inputs" / f"{s}.jsonl") for s in ("train", "dev", "test")}
        cls.labels = {s: read_jsonl(cls.data / "labels" / f"{s}.jsonl") for s in ("train", "dev", "test")}
        cls.corpus = read_jsonl(cls.data / "corpus.jsonl")
        cls.manifest = json.loads((cls.data / "preparation_manifest.json").read_text(encoding="utf-8"))

    def test_counts_and_stable_identifiers(self):
        for split, count, articles in (("train", 2141, 70), ("dev", 316, 10), ("test", 606, 20)):
            rows, gold = self.inputs[split], self.labels[split]
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["id"] for r in rows}), count)
            self.assertEqual(len({r["reference_id"] for r in rows}), articles)
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in gold])
            for row in rows:
                self.assertTrue(row["id"].startswith(row["reference_id"] + "__PMC"))
                self.assertEqual(row["rule_version"], VERSION)
                self.assertTrue(TARGET_RE.search(row["query"]))
                self.assertEqual(row["query_sha256"], sha256(row["query"]))

    def test_reference_level_split_disjointness(self):
        groups = [{r["reference_id"] for r in self.inputs[s]} for s in ("train", "dev", "test")]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        self.assertEqual(len(self.corpus), 100)

    def test_class_mapping_and_distributions(self):
        expected = {
            "train": {"ACCURATE": 1368, "NOT_ACCURATE": 630, "IRRELEVANT": 143},
            "dev": {"ACCURATE": 191, "NOT_ACCURATE": 101, "IRRELEVANT": 24},
            "test": {"ACCURATE": 386, "NOT_ACCURATE": 170, "IRRELEVANT": 50},
        }
        for split, rows in self.labels.items():
            self.assertEqual(dict(collections.Counter(r["label"] for r in rows)), expected[split])
            for row in rows:
                self.assertEqual(row["label"], FINE_TO_COARSE[row["fine_label"]])
        self.assertEqual(FINE_TO_COARSE["ETIQUETTE"], "NOT_ACCURATE")
        self.assertEqual(FINE_TO_COARSE["INDIRECT_NOT_REVIEW"], "ACCURATE")

    def test_no_gold_fields_in_model_inputs_or_corpus(self):
        forbidden = {"label", "labels", "fine_label", "evidence", "evidence_sentence_ids", "citation_context", "raw_citation_context", "raw_evidence_segments", "prediction", "predictions"}

        def check(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden & set(value))
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        check(self.corpus)
        for rows in self.inputs.values():
            check(rows)

    def test_gold_evidence_locators_and_empty_cases(self):
        valid = {s["sentence_id"] for r in self.corpus for s in r["sentences"]}
        expected = {"train": (4138, 1699, 442), "dev": (597, 255, 61), "test": (1215, 487, 119)}
        for split, rows in self.labels.items():
            total, eligible, empty = expected[split]
            self.assertEqual(sum(len(r["evidence_sentence_ids"]) for r in rows), total)
            self.assertEqual(sum(bool(r["evidence_sentence_ids"]) for r in rows), eligible)
            self.assertEqual(sum(r["raw_evidence_empty"] for r in rows), empty)
            for row in rows:
                self.assertEqual(len(row["evidence_sentence_ids"]), len(set(row["evidence_sentence_ids"])))
                self.assertFalse(row["unmatched_evidence_locators"])
                self.assertTrue(set(row["evidence_sentence_ids"]) <= valid)
                self.assertTrue(all(s.startswith(row["reference_id"] + ":") for s in row["evidence_sentence_ids"]))

    def test_test_queries_recover_complete_xml_sentences(self):
        source = read_jsonl(ROOT / "upstream/Citation-Integrity/Data/test.jsonl")
        for row in self.inputs["test"]:
            expected = [s for s in source[row["source_context_row"]]["sentences"] if "<CITATION_MARKER>" in s]
            self.assertEqual(row["source_sentence_text"], " ".join(expected))
            self.assertEqual(row["target_recovery"], "source_xml_target")
        special = next(r for r in self.inputs["test"] if r["id"] == "002_PMC2848616__PMC3776211_3")
        self.assertTrue(special["query"].startswith("More recently in animal models"))
        self.assertTrue(special["query"].endswith("<|cit|>."))

    def test_context_gold_labels_do_not_affect_matching(self):
        sentences = ["First sentence.", "This complete example describes an explicit citation <CITATION_MARKER>4</CITATION_MARKER>."]
        a = ContextMatcher([{"sentences": sentences, "labels": [0, 1]}])
        b = ContextMatcher([{"sentences": sentences, "labels": [1, 0]}])
        raw = {"citing_paragraph": "First sentence. This complete example describes an explicit citation <|cit|>.", "marker_span": {"start": 83, "text": "4"}}
        self.assertEqual(a.match(raw), b.match(raw))

    def test_normalization_preserves_numbers_and_enumeration(self):
        text = "PINK1 S65 at 10 μM for 24 h supports (1) damaged mitochondrial transport and (2) clearance <CITATION_MARKER>14</CITATION_MARKER>."
        raw = "PINK1 S65 at 10 μM for 24 h supports (1) damaged mitochondrial transport and (2) clearance <|cit|>."
        query, _ = normalize_query(text, raw_text=raw)
        for value in ("PINK1", "S65", "10 μM", "24 h", "(1)", "(2)"):
            self.assertIn(value, query)
        real = next(r for r in self.inputs["test"] if r["id"] == "001_PMC2811155__PMC3291531_3")
        self.assertIn("(1)", real["query"])
        self.assertIn("(2)", real["query"])

    def test_only_confirmed_other_citations_are_masked(self):
        text = "This controlled experiment carefully measured the response in the cells [8] and found support <CITATION_MARKER>9</CITATION_MARKER>."
        raw = "This controlled experiment carefully measured the response in the cells <|other_cit|> and found support <|cit|>."
        confirmed, _ = normalize_query(text, raw_text=raw)
        unconfirmed, _ = normalize_query(text)
        self.assertIn("<|other_cit|>", confirmed)
        self.assertIn("[8]", unconfirmed)
        adjacent = "The many known forms of noncoding RNA have been described (34) (1) as exon-derived forms and (2) as antisense forms <CITATION_MARKER>43</CITATION_MARKER>."
        adjacent_raw = "The many known forms of noncoding RNA have been described <|other_cit|> (1) as exon-derived forms and (2) as antisense forms <|cit|>."
        preserved, _ = normalize_query(adjacent, raw_text=adjacent_raw)
        self.assertIn("(1)", preserved)
        self.assertIn("(2)", preserved)

    def test_target_author_year_group_and_prose_parentheses(self):
        text = "This finding is supported (Geisler et al., 2010; Matsuda et al., 2010; <CITATION_MARKER>Narendra et al., 2010</CITATION_MARKER>; Vives-Bauza et al., 2010)."
        raw = "This finding is supported (<|multi_cit|>)."
        query, _ = normalize_query(text, multi=True, raw_text=raw)
        self.assertEqual(query, "This finding is supported <|multi_cit|>.")
        narrative = "This finding (reported in 2010 using 10 μM drug <CITATION_MARKER>4</CITATION_MARKER>) needs replication."
        narrative_raw = "This finding (reported in 2010 using 10 μM drug <|cit|>) needs replication."
        preserved, _ = normalize_query(narrative, raw_text=narrative_raw)
        self.assertIn("reported in 2010 using 10 μM drug", preserved)

    def test_manifest_hashes_use_actual_file_bytes(self):
        for split in self.inputs:
            self.assertEqual(self.manifest["splits"][split]["input_sha256"], file_sha256(self.data / "inputs" / f"{split}.jsonl"))
            self.assertEqual(self.manifest["splits"][split]["labels_sha256"], file_sha256(self.data / "labels" / f"{split}.jsonl"))
        self.assertEqual(self.manifest["corpus_sha256"], file_sha256(self.data / "corpus.jsonl"))

    @unittest.skipUnless((ROOT / "work" / "annotations" / "annotations").is_dir(),
                         "Optional raw annotation archive is not extracted")
    def test_independent_regeneration_is_byte_identical(self):
        # Never rewrite the frozen experiment input directory during a test.
        with tempfile.TemporaryDirectory(prefix="citation_integrity_protocol_") as directory:
            temporary = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(ROOT, temporary)
            paths = [Path("corpus.jsonl")] + [Path(kind) / f"{split}.jsonl" for kind in ("inputs", "labels") for split in ("train", "dev", "test")]
            for path in paths:
                self.assertEqual((temporary / path).read_bytes(), (self.data / path).read_bytes(), str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
