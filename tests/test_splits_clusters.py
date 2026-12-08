from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st1.data.splits import (
    DocumentClusterAuditError,
    _near_duplicate_pairs,
    audit_document_clusters,
    document_clusters,
)

DATA_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "en_st1_train.parquet"
)


def _frame(hashes_by_doc: dict[str, list[str]]) -> pd.DataFrame:
    rows = [
        {"doc_id": doc_id, "text_sha1": text_sha1}
        for doc_id, hashes in hashes_by_doc.items()
        for text_sha1 in hashes
    ]
    return pd.DataFrame(rows)


def _hash_sets(hashes_by_doc: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    return {doc_id: frozenset(hashes) for doc_id, hashes in hashes_by_doc.items()}


def test_exact_duplicate_documents_merge():
    frame = _frame({"a": ["h1", "h2"], "b": ["h2", "h3"]})

    clusters = document_clusters(frame)

    assert clusters["a"] == clusters["b"]


def test_near_duplicate_helper_identifies_pair_but_any_shared_controls_clusters():
    hashes = {
        "a": ["h1", "h2", "h3", "h4", "h5"],
        "b": ["h1", "h2", "h3", "h6", "h7"],
    }
    # 3 shared / 7 union = 0.4286 >= 0.4 and 3 >= 2.
    pairs = _near_duplicate_pairs(
        _hash_sets(hashes), jaccard_threshold=0.4, min_shared=2
    )

    assert pairs == [("a", "b")]
    # Cluster membership comes from the Any-Shared Hash rule, not the near rule.
    assert document_clusters(_frame(hashes))["a"] == document_clusters(_frame(hashes))["b"]


def test_below_jaccard_threshold_has_no_near_edge():
    hashes = {
        "a": ["h1", "h2", "h3", "h4", "h5", "h6"],
        "b": ["h1", "h2", "h7", "h8", "h9", "h10"],
    }
    # 2 shared / 10 union = 0.2 < 0.4.
    pairs = _near_duplicate_pairs(
        _hash_sets(hashes), jaccard_threshold=0.4, min_shared=2
    )

    assert pairs == []
    # Any shared hash still merges under the approved Any-Shared Hash policy.
    assert document_clusters(_frame(hashes))["a"] == document_clusters(_frame(hashes))["b"]


def test_near_duplicate_parameters_do_not_change_cluster_membership():
    frame = _frame({"a": ["h1", "h2"], "b": ["h2", "h3"], "c": ["h9"]})

    permissive = document_clusters(frame, jaccard_threshold=0.4, min_shared=2)
    strict = document_clusters(frame, jaccard_threshold=0.99, min_shared=100)

    pd.testing.assert_series_equal(permissive, strict)


def test_zero_shared_documents_stay_separate():
    frame = _frame({"a": ["h1", "h2"], "b": ["h3", "h4"]})

    clusters = document_clusters(frame)

    assert clusters["a"] != clusters["b"]


def test_fewer_than_two_shared_hashes_has_no_near_edge():
    hashes = {"a": ["h1"], "b": ["h1", "h2"]}
    # Jaccard is 0.5 but only one hash is shared.
    pairs = _near_duplicate_pairs(
        _hash_sets(hashes), jaccard_threshold=0.4, min_shared=2
    )

    assert pairs == []
    # The Any-Shared Hash exact rule still merges the pair; the near rule does not.
    assert document_clusters(_frame(hashes))["a"] == document_clusters(_frame(hashes))["b"]


def test_repeated_hashes_inside_a_document_do_not_inflate_jaccard():
    hashes = {
        "a": ["h1", "h1", "h1", "h2"],
        "b": ["h1", "h2", "h3"],
    }
    sets = _hash_sets(hashes)

    at_high_threshold = _near_duplicate_pairs(
        sets, jaccard_threshold=0.7, min_shared=2
    )
    at_low_threshold = _near_duplicate_pairs(
        sets, jaccard_threshold=0.6, min_shared=2
    )

    # Set Jaccard is 2/3, not a multiset ratio inflated by the repeated "h1".
    assert at_high_threshold == []
    assert at_low_threshold == [("a", "b")]


def test_repeated_hashes_do_not_change_cluster_assignment():
    with_duplicates = _frame(
        {"a": ["h1", "h1", "h1", "h2"], "b": ["h1", "h2", "h3"], "c": ["h9"]}
    )
    without_duplicates = _frame(
        {"a": ["h1", "h2"], "b": ["h1", "h2", "h3"], "c": ["h9"]}
    )

    pd.testing.assert_series_equal(
        document_clusters(with_duplicates), document_clusters(without_duplicates)
    )


def test_transitive_merging_joins_connected_components():
    frame = _frame({"a": ["h1"], "b": ["h1", "h2"], "c": ["h2"], "d": ["h3"]})

    clusters = document_clusters(frame)

    assert clusters["a"] == clusters["b"] == clusters["c"]
    assert clusters["d"] != clusters["a"]


def test_cluster_ids_are_deterministic_and_ordered_by_smallest_document():
    frame = _frame({"b": ["h1"], "a": ["h1"], "c": ["h2"]})

    first = document_clusters(frame)
    second = document_clusters(frame)

    pd.testing.assert_series_equal(first, second)
    assert first.index.tolist() == ["a", "b", "c"]
    assert first["a"] == "cluster_000"
    assert first["b"] == "cluster_000"
    assert first["c"] == "cluster_001"


def test_cluster_ids_use_three_digit_zero_padding():
    frame = _frame({f"doc{i:02d}": [f"h{i}"] for i in range(12)})

    clusters = document_clusters(frame)

    assert clusters.iloc[0] == "cluster_000"
    assert clusters.iloc[9] == "cluster_009"
    assert clusters.iloc[11] == "cluster_011"


def test_document_clusters_are_row_order_invariant():
    frame = _frame({"b": ["h1"], "a": ["h1", "h2"], "c": ["h2"], "d": ["h3"]})
    shuffled = frame.iloc[::-1].reset_index(drop=True)

    pd.testing.assert_series_equal(document_clusters(frame), document_clusters(shuffled))


def test_input_frame_is_not_modified():
    frame = _frame({"a": ["h1", "h2"], "b": ["h2"], "c": ["h3"]})
    frame["text"] = ["one", "two", "three", "four"]
    before = frame.copy(deep=True)

    document_clusters(frame)

    pd.testing.assert_frame_equal(frame, before)


def test_empty_frame_returns_empty_series():
    frame = pd.DataFrame(
        {
            "doc_id": pd.Series(dtype="object"),
            "text_sha1": pd.Series(dtype="object"),
        }
    )

    clusters = document_clusters(frame)

    assert clusters.empty
    assert clusters.name == "cluster_id"


def test_missing_required_column_raises_clear_error():
    with pytest.raises(ValueError, match="text_sha1"):
        document_clusters(pd.DataFrame({"doc_id": ["a"]}))

    with pytest.raises(ValueError, match="doc_id"):
        document_clusters(pd.DataFrame({"text_sha1": ["h1"]}))


def test_non_dataframe_input_raises_type_error():
    with pytest.raises(TypeError, match="DataFrame"):
        document_clusters([{"doc_id": "a", "text_sha1": "h1"}])


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.1])
def test_invalid_jaccard_threshold_raises(threshold):
    frame = _frame({"a": ["h1"]})

    with pytest.raises(ValueError, match="jaccard_threshold"):
        document_clusters(frame, jaccard_threshold=threshold)


def test_non_numeric_jaccard_threshold_raises():
    frame = _frame({"a": ["h1"]})

    with pytest.raises(TypeError, match="jaccard_threshold"):
        document_clusters(frame, jaccard_threshold="0.4")


def test_invalid_min_shared_raises():
    frame = _frame({"a": ["h1"]})

    with pytest.raises(ValueError, match="min_shared"):
        document_clusters(frame, min_shared=1)
    with pytest.raises(TypeError, match="min_shared"):
        document_clusters(frame, min_shared=2.5)


def test_missing_hash_values_raise():
    frame = pd.DataFrame({"doc_id": ["a", "b"], "text_sha1": ["h1", np.nan]})

    with pytest.raises(ValueError, match="text_sha1"):
        document_clusters(frame)


def test_known_near_duplicate_pair_merges_when_real_data_exists():
    if not DATA_PATH.exists():
        pytest.skip("processed training parquet is not available locally")

    frame = pd.read_parquet(DATA_PATH, columns=["doc_id", "text_sha1"])
    left_doc = "EN_M_TRAIN_37.txt"
    right_doc = "EN_M_TRAIN_72.txt"
    if not {left_doc, right_doc}.issubset(set(frame["doc_id"])):
        pytest.skip("known near-duplicate documents are not present in the dataset")

    hashes = {
        doc_id: frozenset(group["text_sha1"].astype(str))
        for doc_id, group in frame[frame["doc_id"].isin([left_doc, right_doc])].groupby(
            "doc_id"
        )
    }
    left, right = hashes[left_doc], hashes[right_doc]
    assert len(left & right) >= 2
    assert len(left & right) / len(left | right) >= 0.4
    assert (left_doc, right_doc) in _near_duplicate_pairs(
        hashes, jaccard_threshold=0.4, min_shared=2
    )

    clusters = document_clusters(frame)
    assert clusters[left_doc] == clusters[right_doc]


# --- pre-fold cluster audit -------------------------------------------------


def test_audit_reports_any_shared_boilerplate_as_high_frequency():
    frame = _frame(
        {
            "doc0": ["unique0", "boilerplate"],
            "doc1": ["unique1", "boilerplate"],
            "doc2": ["unique2", "boilerplate"],
        }
    )

    audit = audit_document_clusters(frame, max_hash_document_frequency=2)

    assert audit.n_documents == 3
    assert audit.n_clusters == 1
    assert audit.high_frequency_hashes == ("boilerplate",)
    assert audit.passed is False
    assert len(audit.violations) == 1
    assert "max_hash_document_frequency=2" in audit.violations[0]
    for document_id in ("doc0", "doc1", "doc2"):
        assert document_id in audit.violations[0]


def test_audit_reports_transitive_and_disconnected_clusters():
    frame = _frame(
        {
            "a": ["h1"],
            "b": ["h1", "h2"],
            "c": ["h2"],
            "d": ["h3", "h4"],
            "e": ["h4"],
        }
    )

    audit = audit_document_clusters(frame)

    assert audit.n_documents == 5
    assert audit.n_clusters == 2
    assert audit.cluster_size_distribution == {2: 1, 3: 1}
    largest = audit.largest_clusters[0]
    assert largest.size == 3
    assert largest.document_ids == ("a", "b", "c")


def test_audit_hash_frequency_and_shared_hash_records():
    frame = _frame({"b": ["h2"], "a": ["h2", "h1"], "c": ["h1"]})

    audit = audit_document_clusters(frame)

    assert audit.hash_document_frequency == {"h1": 2, "h2": 2}
    assert audit.hash_frequency_distribution == {2: 2}
    assert [record.text_sha1 for record in audit.shared_hashes] == ["h1", "h2"]
    assert audit.shared_hashes[0].frequency == 2
    assert audit.shared_hashes[0].document_ids == ("a", "c")
    assert audit.shared_hashes[1].document_ids == ("a", "b")


def test_audit_cluster_size_distribution_and_largest_ordering():
    frame = _frame(
        {
            "a": ["h1"],
            "b": ["h1", "h2"],
            "c": ["h2"],
            "d": ["h3"],
            "e": ["h4"],
            "f": ["h5"],
        }
    )

    audit = audit_document_clusters(frame)

    assert audit.n_clusters == 4
    assert audit.cluster_size_distribution == {1: 3, 3: 1}
    assert [record.size for record in audit.largest_clusters] == [3, 1, 1, 1]
    assert audit.largest_clusters[0].document_ids == ("a", "b", "c")


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(2, ()), (1, ("boilerplate",))],
)
def test_audit_high_frequency_hash_boundary(limit, expected):
    frame = _frame({"a": ["boilerplate", "u1"], "b": ["boilerplate", "u2"]})

    audit = audit_document_clusters(frame, max_hash_document_frequency=limit)

    assert audit.high_frequency_hashes == expected
    assert audit.passed is (limit >= 2)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(3, ()), (2, ("cluster_000",))],
)
def test_audit_oversized_cluster_boundary(limit, expected):
    frame = _frame({"a": ["h1"], "b": ["h1"], "c": ["h1"]})

    audit = audit_document_clusters(
        frame, max_hash_document_frequency=3, max_cluster_size=limit
    )

    assert audit.oversized_clusters == expected
    assert audit.passed is (limit >= 3)


def test_audit_strict_returns_normally_when_passed():
    frame = _frame({"a": ["h1"], "b": ["h2"]})

    audit = audit_document_clusters(
        frame, max_hash_document_frequency=2, max_cluster_size=10, strict=True
    )

    assert audit.passed is True
    assert audit.violations == ()


def test_audit_strict_raises_and_exposes_diagnostic_result():
    frame = _frame({"a": ["boiler"], "b": ["boiler"], "c": ["boiler"]})

    with pytest.raises(DocumentClusterAuditError) as excinfo:
        audit_document_clusters(
            frame, max_hash_document_frequency=2, max_cluster_size=10, strict=True
        )

    result = excinfo.value.result
    assert result.passed is False
    assert result.high_frequency_hashes == ("boiler",)
    assert "max_hash_document_frequency=2" in str(excinfo.value)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"max_hash_document_frequency": 0}, ValueError, "max_hash_document_frequency"),
        ({"max_cluster_size": 0}, ValueError, "max_cluster_size"),
        ({"max_hash_document_frequency": 1.5}, TypeError, "max_hash_document_frequency"),
        ({"max_cluster_size": True}, TypeError, "max_cluster_size"),
    ],
)
def test_audit_invalid_safety_limits_raise(kwargs, error, match):
    frame = _frame({"a": ["h1"]})

    with pytest.raises(error, match=match):
        audit_document_clusters(frame, **kwargs)


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pd.DataFrame({"doc_id": [None], "text_sha1": ["h1"]}), "doc_id"),
        (pd.DataFrame({"doc_id": [""], "text_sha1": ["h1"]}), "doc_id"),
        (pd.DataFrame({"doc_id": [["a"]], "text_sha1": ["h1"]}), "doc_id"),
        (pd.DataFrame({"doc_id": ["a"], "text_sha1": [None]}), "text_sha1"),
        (pd.DataFrame({"doc_id": ["a"], "text_sha1": [""]}), "text_sha1"),
        (pd.DataFrame({"doc_id": ["a"], "text_sha1": [["h1"]]}), "text_sha1"),
    ],
)
def test_audit_rejects_invalid_document_ids_and_hashes(frame, match):
    with pytest.raises(ValueError, match=match):
        audit_document_clusters(frame)


def test_audit_supplied_clusters_must_cover_every_document():
    frame = _frame({"a": ["h1"], "b": ["h2"]})

    with pytest.raises(ValueError, match="missing"):
        audit_document_clusters(frame, {"a": "c0"})
    with pytest.raises(ValueError, match="unknown"):
        audit_document_clusters(frame, {"a": "c0", "b": "c0", "c": "c0"})


def test_audit_supplied_cluster_series_must_have_unique_index():
    frame = _frame({"a": ["h1"]})
    clusters = pd.Series(["c0", "c0"], index=["a", "a"], name="cluster_id")

    with pytest.raises(ValueError, match="unique"):
        audit_document_clusters(frame, clusters)


def test_audit_supplied_cluster_values_must_be_valid():
    frame = _frame({"a": ["h1"]})

    with pytest.raises(ValueError, match="missing cluster id"):
        audit_document_clusters(frame, {"a": None})
    with pytest.raises(ValueError, match="empty cluster id"):
        audit_document_clusters(frame, {"a": ""})
    with pytest.raises(ValueError, match="unhashable cluster id"):
        audit_document_clusters(frame, {"a": ["c0"]})


def test_audit_accepts_supplied_clusters_and_matches_computed():
    frame = _frame({"a": ["h1"], "b": ["h1"], "c": ["h2"]})

    computed = audit_document_clusters(frame)
    supplied = audit_document_clusters(frame, document_clusters(frame))

    assert computed == supplied


def test_audit_does_not_mutate_frame_or_supplied_mapping():
    frame = _frame({"a": ["h1"], "b": ["h1", "h2"], "c": ["h2"], "d": ["h3"]})
    frame["text"] = ["one", "two", "three", "four", "five"]
    before = frame.copy(deep=True)
    mapping = {"a": "shared", "b": "shared", "c": "shared", "d": "other"}
    mapping_before = dict(mapping)

    audit_document_clusters(frame, mapping)

    pd.testing.assert_frame_equal(frame, before)
    assert mapping == mapping_before


def test_audit_is_row_order_invariant_and_deterministic():
    frame = _frame(
        {
            "b": ["h1", "h2"],
            "a": ["h1"],
            "c": ["h2"],
            "d": ["h3"],
        }
    )
    shuffled = frame.iloc[::-1].reset_index(drop=True)

    first = audit_document_clusters(frame)
    second = audit_document_clusters(frame)
    reordered = audit_document_clusters(shuffled)

    assert first == second == reordered


def test_audit_empty_frame_returns_passed_result():
    frame = pd.DataFrame(
        {"doc_id": pd.Series(dtype="object"), "text_sha1": pd.Series(dtype="object")}
    )

    audit = audit_document_clusters(frame)

    assert audit.n_documents == 0
    assert audit.n_clusters == 0
    assert audit.passed is True
    assert audit.violations == ()


# --- Phase 3A.2: supplied-mapping gate, near-rule removal, audit gaps -------


def test_document_clusters_does_not_call_near_duplicate_helper(monkeypatch):
    from st1.data import splits as splits_module

    def fail(*args, **kwargs):
        raise AssertionError("document_clusters must not evaluate _near_duplicate_pairs")

    monkeypatch.setattr(splits_module, "_near_duplicate_pairs", fail)

    clusters = document_clusters(_frame({"a": ["h1", "h2"], "b": ["h2"], "c": ["h3"]}))

    # Removing the inert near-rule call must not change Any-Shared membership.
    assert clusters["a"] == clusters["b"]
    assert clusters["c"] != clusters["a"]


def test_audit_rejects_supplied_mapping_that_splits_shared_hash_pair():
    frame = _frame({"a": ["h1"], "b": ["h1"]})

    with pytest.raises(ValueError, match="Any-Shared") as excinfo:
        audit_document_clusters(frame, {"a": "c0", "b": "c1"})

    message = str(excinfo.value)
    assert "'h1'" in message
    assert "'a'" in message and "'b'" in message
    assert "'c0'" in message and "'c1'" in message


def test_audit_rejects_supplied_mapping_that_splits_transitive_component():
    frame = _frame({"a": ["h1"], "b": ["h1", "h2"], "c": ["h2"]})

    with pytest.raises(ValueError, match="Any-Shared"):
        audit_document_clusters(frame, {"a": "c0", "b": "c1", "c": "c0"})


def test_audit_accepts_consistent_supplied_mapping():
    frame = _frame({"a": ["h1"], "b": ["h1"], "c": ["h2"]})

    audit = audit_document_clusters(frame, {"a": "dup", "b": "dup", "c": "solo"})

    assert audit.passed is True
    assert audit.n_documents == 3
    assert audit.n_clusters == 2
    assert audit.cluster_size_distribution == {1: 1, 2: 1}


def test_audit_accepts_valid_supplied_mapping_matching_computed_components():
    frame = _frame({"a": ["h1"], "b": ["h1", "h2"], "c": ["h2"], "d": ["h3"]})
    computed = document_clusters(frame)
    supplied = {doc_id: computed[doc_id] for doc_id in computed.index}

    assert audit_document_clusters(frame, supplied) == audit_document_clusters(frame)


def test_audit_does_not_mutate_supplied_series_or_frame():
    frame = _frame({"a": ["h1"], "b": ["h1"], "c": ["h2"]})
    frame["text"] = ["one", "two", "three"]
    frame_before = frame.copy(deep=True)
    series = pd.Series({"a": "dup", "b": "dup", "c": "solo"}, name="cluster_id")
    series_before = series.copy(deep=True)

    audit_document_clusters(frame, series)

    pd.testing.assert_frame_equal(frame, frame_before)
    pd.testing.assert_series_equal(series, series_before)


def test_audit_counts_repeated_hashes_once_per_document():
    frame = _frame({"a": ["h1", "h1", "h1", "h2"], "b": ["h1", "h2"]})

    audit = audit_document_clusters(frame)

    assert audit.n_documents == 2
    assert audit.n_clusters == 1
    assert audit.hash_document_frequency == {"h1": 2, "h2": 2}
    assert audit.hash_frequency_distribution == {2: 2}
    assert [record.frequency for record in audit.shared_hashes] == [2, 2]


def _chain_frame(length: int) -> pd.DataFrame:
    hashes: dict[str, list[str]] = {}
    for index in range(length):
        document_hashes = []
        if index > 0:
            document_hashes.append(f"h{index - 1}")
        if index < length - 1:
            document_hashes.append(f"h{index}")
        hashes[f"d{index:02d}"] = document_hashes
    return _frame(hashes)


def test_audit_strict_raises_when_only_cluster_size_is_violated():
    frame = _chain_frame(11)  # every hash appears in exactly two documents

    audit = audit_document_clusters(frame)

    assert audit.high_frequency_hashes == ()
    assert audit.oversized_clusters == ("cluster_000",)
    assert audit.passed is False

    with pytest.raises(DocumentClusterAuditError) as excinfo:
        audit_document_clusters(frame, strict=True)

    assert excinfo.value.result.oversized_clusters == ("cluster_000",)
    assert "max_cluster_size=10" in str(excinfo.value)


def test_audit_high_frequency_hash_ordering_is_deterministic():
    frame = _frame(
        {
            "d0": ["A"],
            "d1": ["A"],
            "d2": ["A"],
            "d3": ["A"],
            "d4": ["C"],
            "d5": ["C"],
            "d6": ["C"],
            "d7": ["B"],
            "d8": ["B"],
            "d9": ["B"],
        }
    )

    audit = audit_document_clusters(frame, max_hash_document_frequency=2)

    assert audit.high_frequency_hashes == ("A", "B", "C")


def test_audit_oversized_cluster_ordering_is_deterministic():
    frame = _frame(
        {
            **{f"x{i:02d}": ["hx"] for i in range(11)},
            **{f"y{i:02d}": ["hy"] for i in range(11)},
        }
    )

    audit = audit_document_clusters(frame)

    assert audit.oversized_clusters == ("cluster_000", "cluster_001")
    assert [record.cluster_id for record in audit.largest_clusters] == [
        "cluster_000",
        "cluster_001",
    ]
    assert [record.size for record in audit.largest_clusters] == [11, 11]


def test_audit_dictionary_key_ordering_is_deterministic():
    frame = _frame({"b": ["h2"], "a": ["h2", "h1"], "c": ["h1"]})

    audit = audit_document_clusters(frame)

    assert list(audit.hash_document_frequency) == sorted(audit.hash_document_frequency)
    assert list(audit.hash_frequency_distribution) == sorted(
        audit.hash_frequency_distribution
    )
    assert list(audit.cluster_size_distribution) == sorted(
        audit.cluster_size_distribution
    )


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"doc_id": ["   "], "text_sha1": ["h1"]}),
        pd.DataFrame({"doc_id": ["a"], "text_sha1": ["   "]}),
    ],
)
def test_audit_rejects_whitespace_only_identifiers(frame):
    with pytest.raises(ValueError):
        audit_document_clusters(frame)
