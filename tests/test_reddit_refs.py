"""Canonical Reddit thread identity: every URL form of a thread maps to one ref."""

import pytest

from lib import reddit_refs


CANONICAL = "https://www.reddit.com/r/LocalLLaMA/comments/1abc2de/"


class TestCanonicalThread:
    @pytest.mark.parametrize("raw", [
        "https://www.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://old.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://new.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://np.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://m.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://sh.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
        "https://reddit.com/r/LocalLLaMA/comments/1abc2de/some_title",
        "http://www.reddit.com/r/LocalLLaMA/comments/1abc2de/",
        "https://www.reddit.com/r/LocalLLaMA/comments/1abc2de",
        "https://old.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/kx9y8z7/",
        "https://www.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/?utm_source=share",
        "www.reddit.com/r/LocalLLaMA/comments/1abc2de/some_title/",
    ])
    def test_thread_forms_with_subreddit_map_to_one_ref(self, raw):
        ref = reddit_refs.canonical_thread(raw)
        assert ref is not None
        assert ref.post_id == "1abc2de"
        assert ref.subreddit == "LocalLLaMA"
        assert ref.url == CANONICAL

    @pytest.mark.parametrize("raw", [
        "https://redd.it/1abc2de",
        "https://www.reddit.com/comments/1abc2de/",
        "https://www.reddit.com/comments/1abc2de/some_title/",
        "1abc2de",
        "t3_1abc2de",
        "T3_1ABC2DE",
    ])
    def test_forms_without_subreddit_share_the_id(self, raw):
        ref = reddit_refs.canonical_thread(raw)
        assert ref is not None
        assert ref.post_id == "1abc2de"
        assert ref.subreddit == ""
        assert ref.url == "https://www.reddit.com/comments/1abc2de/"

    @pytest.mark.parametrize("raw", [
        "https://www.reddit.com/r/LocalLLaMA/s/AbCdEf123",
        "https://www.google.com/url?q=https://www.reddit.com/r/LocalLLaMA/comments/1abc2de/",
        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AbCdEf",
        "https://example.com/r/LocalLLaMA/comments/1abc2de/",
        "https://notreddit.com/r/LocalLLaMA/comments/1abc2de/",
        "https://www.reddit.com/r/LocalLLaMA/",
        "https://www.reddit.com/user/someone/",
        "https://www.reddit.com/r/LocalLLaMA/wiki/index",
        "https://i.redd.it/abc123.png",
        "",
        "not a url at all",
        "https://www.reddit.com/r/LocalLLaMA/comments/not_base36!/",
    ])
    def test_rejects_non_thread_urls(self, raw):
        assert reddit_refs.canonical_thread(raw) is None

    def test_fresh_ref_has_no_provenance_or_matched_comment(self):
        ref = reddit_refs.canonical_thread(CANONICAL)
        assert ref.provenance == set()
        assert ref.matched_comment is None

    def test_thread_key_is_shared_across_forms(self):
        keys = {
            reddit_refs.thread_key("https://old.reddit.com/r/LocalLLaMA/comments/1abc2de/x/k1/"),
            reddit_refs.thread_key("https://redd.it/1abc2de"),
            reddit_refs.thread_key(CANONICAL),
        }
        assert len(keys) == 1
        assert reddit_refs.thread_key("https://example.com/a") is None


class TestCommentUnion:
    def test_union_by_comment_id_keeps_scored_first(self):
        mine = [{"id": "c1", "score": 40, "excerpt": "a"}]
        theirs = [
            {"id": "c1", "score": 41, "excerpt": "a"},
            {"url": "https://reddit.com/r/s/comments/1abc2de/t/c2/", "score": 90, "excerpt": "b"},
            {"id": "c3", "score": None, "score_pending": True, "excerpt": "c"},
        ]
        merged = reddit_refs.union_comments(mine, theirs)
        assert [reddit_refs.comment_key(c) for c in merged] == ["c2", "c1", "c3"]

    def test_comment_key_normalizes_case_and_t1_prefix_across_id_and_permalink(self):
        mine = [{"id": "T1_AbC123", "score": None, "score_pending": True, "excerpt": "a"}]
        theirs = [
            {"permalink": "/r/LocalLLaMA/COMMENTS/1abc2de/slug/abc123/", "score": 25, "excerpt": "a"},
            {"id": "ABC123", "score": 10, "excerpt": "a"},
        ]
        merged = reddit_refs.union_comments(mine, theirs)
        assert len(merged) == 1
        assert reddit_refs.comment_key(merged[0]) == "abc123"
        assert merged[0]["score"] == 25

    def test_comment_key_falls_back_on_malformed_url(self):
        comment = {"url": "https://[bad/url", "excerpt": "  Hello   world  "}
        assert reddit_refs.comment_key(comment) == "hello world"
        merged = reddit_refs.union_comments([comment], [])
        assert len(merged) == 1

    def test_union_comments_treats_nonfinite_scores_as_unscored(self):
        mine = [
            {"id": "c_nan", "score": float("nan"), "excerpt": "nan"},
            {"id": "c_inf", "score": float("inf"), "excerpt": "inf"},
        ]
        theirs = [
            {"id": "c_nan", "score": 12, "excerpt": "nan"},
            {"id": "c_low", "score": 5, "excerpt": "low"},
        ]
        merged = reddit_refs.union_comments(mine, theirs)
        assert [reddit_refs.comment_key(c) for c in merged] == ["c_nan", "c_low", "c_inf"]
        assert merged[0]["score"] == 12

