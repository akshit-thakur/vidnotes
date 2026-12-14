def test_the_speaker_models_come_from_fixed_revisions():
    """A release asset can be replaced (the WeSpeaker one was, on 7 Dec 2026, and its pinned bytes
    failed their checksum); a Hugging Face revision can't change under the pin."""
    import re

    from vidnotes_web.speech import SPEAKER_FILES

    pinned = {
        "segmentation": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        "embedding": "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012",
    }
    for name, (url, sha) in SPEAKER_FILES.items():
        assert re.match(r"https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/", url), url
        assert sha == pinned[name]
