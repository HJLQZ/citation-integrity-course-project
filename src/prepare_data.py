"""Prepare leakage-separated Citation-Integrity inputs and evaluation labels.

Only official context ``sentences`` and explicit marker metadata select model
inputs. Context-file ``labels`` are deliberately never read. The exact author
citance pipeline is unavailable, so the recovery protocol is recorded in full.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import re
from pathlib import Path

VERSION = "citation-integrity-recovery-v1.3"
ROOT = Path(__file__).resolve().parents[1]
FINE_TO_COARSE = {
    "ACCURATE": "ACCURATE", "INDIRECT": "ACCURATE",
    "INDIRECT_NOT_REVIEW": "ACCURATE", "CONTRADICT": "NOT_ACCURATE",
    "NOT_SUBSTANTIATE": "NOT_ACCURATE", "OVERSIMPLIFY": "NOT_ACCURATE",
    "MISQUOTE": "NOT_ACCURATE", "ETIQUETTE": "NOT_ACCURATE",
    "IRRELEVANT": "IRRELEVANT",
}
XML_RE = re.compile(r"<CITATION_MARKER>(.*?)</CITATION_MARKER>", re.S)
TARGET_RE = re.compile(r"<\|(?:multi_)?cit\|>")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit CRLF preserves the already frozen Windows experiment files and
    # makes regeneration byte-identical on Linux as well.
    path.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\r\n" for x in rows), encoding="utf-8", newline="")


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_words(text):
    text = XML_RE.sub(" TARGETCITATION ", text)
    text = TARGET_RE.sub(" TARGETCITATION ", text)
    text = text.replace("<|other_cit|>", "")

    def group(match):
        item = match.group(0)
        if "TARGETCITATION" in item:
            return " TARGETCITATION "
        if re.search(r"(?:18|19|20)\d{2}", item) or re.fullmatch(r"[\[\]( )0-9,;\-–—]+", item):
            return " "
        return item

    for _ in range(2):
        text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", group, text)
    return WORD_RE.findall(text.lower())


def raw_matching_text(annotation):
    """Use marker metadata to repair a missing/duplicated special target token."""
    text = annotation["citing_paragraph"]
    target_tokens = list(TARGET_RE.finditer(text))
    position = annotation.get("marker_span", {}).get("start", 0)
    status = "released_target_token"
    if not target_tokens:
        other = list(re.finditer(r"<\|other_cit\|>", text))
        near = min(other, key=lambda m: abs(m.start() - position)) if other else None
        if near and abs(near.start() - position) <= 40:
            text = text[:near.start()] + "<|cit|>" + text[near.end():]
            status = "target_recovered_from_marker_span"
        else:
            text = text[:position] + "<|cit|>" + text[position:]
            status = "target_inserted_at_marker_span"
    elif len(target_tokens) > 1:
        selected = min(target_tokens, key=lambda m: abs(m.start() - position))
        text = TARGET_RE.sub(lambda m: m.group(0) if m.start() == selected.start() else "<|other_cit|>", text)
        status = "duplicate_target_resolved_by_marker_span"
    return text, status


class ContextMatcher:
    def __init__(self, rows):
        # Materialize only the non-gold sentences field.
        self.sentences = [list(row["sentences"]) for row in rows]
        self.words = [canonical_words(" ".join(s)) for s in self.sentences]
        self.index = collections.defaultdict(set)
        for i, words in enumerate(self.words):
            for j in range(max(0, len(words) - 4)):
                self.index[tuple(words[j:j + 5])].add(i)

    def match(self, annotation):
        text, repair = raw_matching_text(annotation)
        words = canonical_words(text)
        grams = {tuple(words[j:j + 5]) for j in range(max(0, len(words) - 4))}
        votes = collections.Counter(i for gram in grams for i in self.index[gram])
        candidates = sorted(votes.items(), key=lambda item: (-item[1], item[0]))[:12]
        if not candidates:
            candidates = [(i, 0) for i in range(len(self.words))]
        target = words.index("targetcitation")
        prefix = words[max(0, target - 35):target]
        allow_markerless = not annotation.get("marker_span", {}).get("text")
        scored = []
        for i, vote in candidates:
            other = self.words[i]
            full = difflib.SequenceMatcher(None, words, other, autojunk=False).ratio()
            if "targetcitation" in other:
                q = other.index("targetcitation")
                before = difflib.SequenceMatcher(None, prefix, other[max(0, q - 35):q], autojunk=False).ratio()
                score = .2 * full + .8 * before
                mode = "prefix_and_paragraph"
            elif allow_markerless:
                score, mode = full, "markerless_source_paragraph"
            else:
                continue
            scored.append((score, vote, i, mode))
        if not scored:
            raise ValueError("No source context candidate")
        scored.sort(key=lambda z: (-z[0], -z[1], z[2]))
        top = scored[0]
        ties = sorted(x[2] for x in scored if abs(x[0] - top[0]) < 1e-12)
        return top[2], {
            "match_score": round(top[0], 8),
            "match_margin": round(top[0] - scored[1][0], 8) if len(scored) > 1 else None,
            "matching_status": top[3],
            "ambiguous_source_rows": ties if len(ties) > 1 else [],
            "raw_target_recovery": repair,
        }, text


def recover_markerless_sentence(sentences, raw_text):
    """Locate target sentence from preceding words, without context gold labels."""
    raw_words = canonical_words(raw_text)
    stop = raw_words.index("targetcitation")
    prefix = raw_words[max(0, stop - 35):stop]
    accumulated = []
    options = []
    for i, sentence in enumerate(sentences):
        accumulated.extend(canonical_words(sentence))
        score = difflib.SequenceMatcher(None, prefix, accumulated[-35:], autojunk=False).ratio()
        # Also allow a target followed by remaining prose inside this sentence.
        sentence_words = canonical_words(sentence)
        for j in range(len(sentence_words) + 1):
            previous = accumulated[:-len(sentence_words)] if sentence_words else accumulated
            tail = (previous + sentence_words[:j])[-35:]
            ratio = difflib.SequenceMatcher(None, prefix, tail, autojunk=False).ratio()
            options.append((ratio, i, j))
    _, chosen, word_end = max(options, key=lambda z: (z[0], -z[1], z[2]))
    sentence = sentences[chosen]
    words = list(WORD_RE.finditer(sentence))
    anchor = words[min(word_end, len(words)) - 1].end() if word_end else 0
    # The released markerless sources are numeric citation ranges. Restrict
    # replacement to bracketed lists or digits immediately adjacent to the
    # mapped word boundary, preserving unrelated numerical measurements.
    spans = list(re.finditer(r"\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]|\(\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\)|(?<=[.\w])\d+(?:\s*[,;–—-]\s*\d+)*", sentence))
    close = [m for m in spans if 0 <= m.start() - anchor <= 5]
    if close:
        span = min(close, key=lambda m: m.start())
        marked = sentence[:span.start()] + "<CITATION_MARKER>" + span.group(0) + "</CITATION_MARKER>" + sentence[span.end():]
        status = "numeric_citation_at_prefix_boundary"
    else:
        marked = sentence[:anchor] + "<CITATION_MARKER></CITATION_MARKER>" + sentence[anchor:]
        status = "inserted_at_prefix_boundary"
    return [chosen], [marked], status


def anchor_tokens(text):
    # Numerical tokens are retained here so that an adjacent enumeration such
    # as a citation ``(34)`` followed by list item ``(1)`` stays distinguishable.
    text = XML_RE.sub(" ", text)
    text = re.sub(r"<\|(?:multi_)?cit\|>|<\|other_cit\|>", " ", text)
    return re.findall(r"[^\W_]+", text.lower())


def marker_anchors(raw_text):
    """Collect text anchors of released, explicitly masked non-target citations."""
    anchors = []
    for match in re.finditer(r"<\|other_cit\|>", raw_text):
        before = anchor_tokens(raw_text[:match.start()])[-12:]
        after = anchor_tokens(raw_text[match.end():])[:12]
        anchors.append((before, after))
    return anchors


def citation_confirmed(text, start, end, anchors):
    before = anchor_tokens(text[:start])[-12:]
    after = anchor_tokens(text[end:])[:12]
    for raw_before, raw_after in anchors:
        left = 0
        for a, b in zip(reversed(before), reversed(raw_before)):
            if a != b:
                break
            left += 1
        right = 0
        for a, b in zip(after, raw_after):
            if a != b:
                break
            right += 1
        if left >= 8 or right >= 8 or (left >= 2 and right >= 2 and left + right >= 6):
            return True
    return False


def author_year_citation_only(value):
    """Recognize an author/year list while rejecting ordinary lowercase prose."""
    segments = [segment.strip() for segment in value.split(";")]
    allowed = {"et", "al", "and", "van", "von", "de", "del", "da", "dos", "du", "der", "la", "le", "di"}
    for segment in segments:
        if not segment:
            return False
        if not (TARGET_RE.search(segment) or "<|other_cit|>" in segment or re.search(r"(?:18|19|20)\d{2}[a-z]?", segment)):
            return False
        residual = TARGET_RE.sub(" ", segment).replace("<|other_cit|>", " ")
        residual = re.sub(r"(?:18|19|20)\d{2}[a-z]?", " ", residual)
        if re.search(r"\d", residual):
            return False
        for word in WORD_RE.findall(residual):
            if not (word[0].isupper() or word.lower() in allowed):
                return False
        if re.sub(r"[^\W\d_]+|[\s,.'&’\-–—]", "", residual):
            return False
    return True


def normalize_query(text, multi=False, raw_text=""):
    """Mask explicit target and unambiguous citation groups conservatively."""
    target_token = "<|multi_cit|>" if multi else "<|cit|>"
    text = XML_RE.sub(target_token, text)
    rules = ["xml_target"]
    anchors = marker_anchors(raw_text)
    raw_target_collapsed = bool(re.search(r"[\[(]\s*<\|(?:multi_)?cit\|>\s*[\])]", raw_text))
    allow_other = True

    def group(match):
        value = match.group(0)
        if TARGET_RE.search(value):
            # Parentheses containing prose are retained. Citation-only groups
            # become a single target token, keeping author names outside them.
            residual = TARGET_RE.sub("", value[1:-1])
            if not residual.strip() or re.fullmatch(r"[\s\d,;–—-]*", residual):
                rules.append("target_numeric_group")
                return target_token
            if raw_target_collapsed and author_year_citation_only(value[1:-1]):
                rules.append("target_author_year_group_confirmed_by_raw")
                return target_token
            return value
        if not allow_other:
            return value
        body = value[1:-1].strip()
        confirmed = citation_confirmed(text, match.start(), match.end(), anchors)
        if confirmed and re.fullmatch(r"\d+(?:\s*[,;–—-]\s*\d+)*", body):
            rules.append("other_bracketed_numeric_citation")
            return "<|other_cit|>"
        if confirmed and re.search(r"(?:18|19|20)\d{2}[a-z]?", body) and re.search(r"\bet al\b|[A-Z][A-Za-zÀ-ÿ'-]+\s*(?:and|&)\s*[A-Z]|^[A-Z][A-Za-zÀ-ÿ'-]+[, ]", body):
            rules.append("other_author_year_citation")
            return "<|other_cit|>"
        return value

    for iteration in range(2):
        # Other-citation confirmation uses the original, unmodified context.
        # A later pass only resolves a newly exposed outer target group.
        allow_other = iteration == 0
        text = re.sub(r"\([^()\[\]]*\)|\[[^()\[\]]*\]", group, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, sorted(set(rules))


def gold_key(annotation, reference_id):
    spans = annotation["citation_context"]
    paragraph = annotation["citing_paragraph"]
    claim_text = paragraph[min(s["start"] for s in spans):max(s["end"] for s in spans)].strip().replace("\n", " ")
    return int(reference_id.split("_")[0]), claim_text


def prepare(root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output else root / "data"
    annotation_root = root / "work/annotations/annotations"
    released = root / "upstream/Citation-Integrity/Data"
    official_corpus = {int(r["doc_id"]): r["abstract"] for r in read_jsonl(released / "multivers-format/corpus.jsonl")}
    corpus_rows, corpus_lookup, summary = [], {}, {"rule_version": VERSION, "splits": {}}
    for split in ("train", "dev", "test"):
        base = annotation_root / split.title()
        reference_paths = sorted((base / "references_sentence").glob("*.json"))
        for path in reference_paths:
            reference_id = path.stem
            sentences = []
            for paragraph in read_jsonl(path):
                par_id = int(paragraph["par_id"])
                assert official_corpus[par_id] == paragraph["sentences"], (reference_id, par_id)
                for i, text in enumerate(paragraph["sentences"]):
                    sentence_id = f"{reference_id}:p{par_id}:s{i}"
                    item = {"sentence_id": sentence_id, "text": text, "par_id": par_id, "sentence_index": i}
                    sentences.append(item)
                    corpus_lookup[(reference_id, par_id, i)] = sentence_id
            corpus_rows.append({"reference_id": reference_id, "split": split, "sentences": sentences})
    write_jsonl(output / "corpus.jsonl", corpus_rows)

    for split in ("test", "dev", "train"):
        base = annotation_root / split.title()
        matcher = ContextMatcher(read_jsonl(released / f"{split}.jsonl"))
        claims = read_jsonl(released / f"multivers-format/claims-{split}.jsonl")
        claim_index = collections.defaultdict(list)
        for claim in claims:
            claim_index[(int(claim["cited_doc_ids"][0]) // 1000, claim["claim"])].append(claim)
        for group in claim_index.values():
            group.sort(key=lambda c: c["id"])
        used_claims = collections.Counter()
        inputs, labels = [], []
        for path in sorted((base / "citations").rglob("*.json")):
            annotation = json.loads(path.read_text(encoding="utf-8"))
            reference_id = path.parent.name
            sample_id = f"{reference_id}__{path.stem}"
            source_row, match_audit, raw_text = matcher.match(annotation)
            source_sentences = matcher.sentences[source_row]
            selected_indices = [i for i, s in enumerate(source_sentences) if XML_RE.search(s)]
            selected = [source_sentences[i] for i in selected_indices]
            target_recovery = "source_xml_target"
            if not selected:
                selected_indices, selected, target_recovery = recover_markerless_sentence(source_sentences, raw_text)
            multi = "<|multi_cit|>" in raw_text
            original_text = " ".join(selected)
            query, rules = normalize_query(original_text, multi, raw_text)
            if not TARGET_RE.search(query):
                raise ValueError(f"No query target for {sample_id}")
            inputs.append({
                "id": sample_id, "reference_id": reference_id, "query": query,
                "query_sha256": sha256(query), "source_sentence_text": original_text,
                "source_context_file": f"upstream/Citation-Integrity/Data/{split}.jsonl",
                "source_context_row": source_row, "source_sentence_indices": selected_indices,
                "target_recovery": target_recovery, "normalization_rules": rules,
                "rule_version": VERSION, **match_audit,
            })
            key = gold_key(annotation, reference_id)
            possible = claim_index.get(key, [])
            if not possible:
                raise ValueError(f"No exact official claim for {sample_id}")
            assignment = used_claims[key]
            if assignment >= len(possible):
                raise ValueError(f"Official claim exhausted for {sample_id}")
            claim = possible[assignment]
            used_claims[key] += 1
            locators = sorted({(int(par), int(i)) for par, values in claim["evidence"].items() for value in values for i in value["sentences"]})
            evidence_ids, unmatched = [], []
            for par_id, sentence_index in locators:
                found = corpus_lookup.get((reference_id, par_id, sentence_index))
                if found:
                    evidence_ids.append(found)
                else:
                    unmatched.append({"par_id": par_id, "sentence_index": sentence_index})
            raw_evidence = annotation.get("evidence_segments", [])
            evidence_status = "unmatched_locators" if unmatched else ("mapped" if evidence_ids else "empty_released_evidence")
            labels.append({
                "id": sample_id, "reference_id": reference_id,
                "label": FINE_TO_COARSE[annotation["label"]], "fine_label": annotation["label"],
                "evidence_sentence_ids": evidence_ids,
                "evidence_mapping_status": evidence_status,
                "unmatched_evidence_locators": unmatched,
                "raw_evidence_count": len(raw_evidence), "raw_evidence_empty": not bool(raw_evidence),
                "raw_evidence_segments": raw_evidence,
                "raw_citation_context": annotation["citation_context"],
                "annotation_source": path.relative_to(root).as_posix(),
                "official_claim_id": claim["id"],
                "claim_match_status": "exact_unique" if len(possible) == 1 else "exact_duplicate_sorted_assignment",
                "candidate_official_claim_ids": [c["id"] for c in possible],
            })
        write_jsonl(output / "inputs" / f"{split}.jsonl", inputs)
        write_jsonl(output / "labels" / f"{split}.jsonl", labels)
        counts = collections.Counter(row["label"] for row in labels)
        summary["splits"][split] = {
            "samples": len(inputs), "reference_articles": len({row["reference_id"] for row in inputs}),
            "class_counts": dict(sorted(counts.items())),
            "fine_label_counts": dict(sorted(collections.Counter(r["fine_label"] for r in labels).items())),
            "raw_evidence_segments": sum(r["raw_evidence_count"] for r in labels),
            "raw_evidence_empty": sum(r["raw_evidence_empty"] for r in labels),
            "gold_sentence_locators": sum(len(r["evidence_sentence_ids"]) for r in labels),
            "distinct_evidence_sentence_ids": len({s for r in labels for s in r["evidence_sentence_ids"]}),
            "retrieval_eligible_samples": sum(bool(r["evidence_sentence_ids"]) for r in labels),
            "unmatched_gold_locators": sum(len(r["unmatched_evidence_locators"]) for r in labels),
            "source_match_min": min(r["match_score"] for r in inputs),
            "source_match_below_0_8": sum(r["match_score"] < .8 for r in inputs),
            "ambiguous_source_samples": sum(bool(r["ambiguous_source_rows"]) for r in inputs),
            "target_recovery_counts": dict(sorted(collections.Counter(r["target_recovery"] for r in inputs).items())),
            "raw_target_recovery_counts": dict(sorted(collections.Counter(r["raw_target_recovery"] for r in inputs).items())),
            "claim_mapping_counts": dict(sorted(collections.Counter(r["claim_match_status"] for r in labels).items())),
            "input_sha256": file_sha256(output / "inputs" / f"{split}.jsonl"),
            "labels_sha256": file_sha256(output / "labels" / f"{split}.jsonl"),
        }
        print(split, json.dumps(summary["splits"][split], ensure_ascii=False), flush=True)
    summary["corpus_reference_articles"] = len(corpus_rows)
    summary["corpus_sentences"] = sum(len(r["sentences"]) for r in corpus_rows)
    summary["corpus_sha256"] = file_sha256(output / "corpus.jsonl")
    summary["upstream_commit"] = "e9823957bb263db9ae402351b76d88ff1a723712"
    summary["jsonl_newline"] = "CRLF"
    summary["source_sha256"] = {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(released.glob("*.jsonl"))
    }
    summary["source_sha256"].update({
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted((released / "multivers-format").glob("*.jsonl"))
    })
    annotation_digest = hashlib.sha256()
    for path in sorted(annotation_root.rglob("*")):
        if path.is_file():
            annotation_digest.update(path.relative_to(annotation_root).as_posix().encode("utf-8"))
            annotation_digest.update(b"\0")
            annotation_digest.update(path.read_bytes())
            annotation_digest.update(b"\0")
    summary["annotation_tree_sha256"] = annotation_digest.hexdigest()
    (output / "preparation_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    prepare(arguments.root, arguments.output)
