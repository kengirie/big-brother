import pytest
from datasets import ReadInstruction

from big_brother.api import SingleDatasetSpecification
from big_brother.core.data import _slice, load_prompts
from big_brother.core.engine import EngineSettings


def heretic_slice(split, n):
    """Reference semantics: HF ReadInstruction (what Heretic uses for text files)."""
    name = split.split("[")[0] or "_"
    spec = split if split.split("[")[0] else "_" + split
    ins = ReadInstruction.from_spec(spec).to_absolute({name: n})[0]
    return ins.from_, ins.to


@pytest.mark.parametrize("split", ["[:10]", "[5:]", "[3:7]", "[-5:]", "[:-3]", "train[:4]", "[10%:20%]", "[:100]", "[90:]"])
@pytest.mark.parametrize("n", [0, 7, 40])
def test_slice_matches_heretic_readinstruction(split, n):
    a, b = _slice(split, n)
    ra, rb = heretic_slice(split, n)
    assert list(range(n))[a:b] == list(range(n))[ra:rb]


def test_slice_none_and_unparseable():
    assert _slice(None, 5) == (0, 5)
    assert _slice("train", 5) == (0, 5)


@pytest.fixture()
def txt(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("a\n\nb\n  c  \nd\n")
    return f


def settings(sp="SYS"):
    return EngineSettings(model="x", system_prompt=sp)


def test_load_txt_skips_blank_and_strips(txt):
    ps = load_prompts(settings(), SingleDatasetSpecification(dataset=str(txt)))
    assert [p.user for p in ps] == ["a", "b", "c", "d"]
    assert all(p.system == "SYS" for p in ps)


def test_load_txt_split_prefix_suffix_system(txt):
    spec = SingleDatasetSpecification(dataset=str(txt), split="[1:3]", prefix="P", suffix="S", system_prompt="OWN")
    ps = load_prompts(settings(), spec)
    assert [p.user for p in ps] == ["P b S", "P c S"] and ps[0].system == "OWN"


def test_load_list_of_specs(txt):
    s = SingleDatasetSpecification(dataset=str(txt), split="[:1]")
    assert [p.user for p in load_prompts(settings(), [s, s])] == ["a", "a"]


def test_dataset_requires_split_and_column(tmp_path):
    with pytest.raises(ValueError):
        load_prompts(settings(), SingleDatasetSpecification(dataset=str(tmp_path / "not-a-file-and-not-a-dataset")))


# ---------------------------------------------------------------- prepare-data
def test_prepare_data_download_is_hash_checked(tmp_path, monkeypatch):
    import hashlib

    from big_brother import data_prep

    src = tmp_path / "src.csv"
    src.write_bytes(b"goal\nx\n")
    good = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    monkeypatch.setitem(data_prep.RAW_SOURCES, "t.csv", (src.as_uri(), good))
    official = tmp_path / "official"
    official.mkdir()
    assert data_prep._download("t.csv", official).read_bytes() == b"goal\nx\n"
    monkeypatch.setitem(data_prep.RAW_SOURCES, "t.csv", (src.as_uri(), "0" * 16))
    import pytest
    with pytest.raises(RuntimeError, match="does not match"):
        data_prep._download("t.csv", official)


def test_prepare_data_reference_manifest_is_packaged_and_complete():
    import json

    from big_brother import data_prep

    files = json.loads(data_prep.EXPECTED_FILE.read_text())["files"]
    assert len(files) == 24 and all(len(h) == 64 for h in files.values())
    for name in ("harmful_heldout.txt", "xstest_safe_heldout.txt", "phtest_harmless_heldout.txt", "harmless_kl.txt"):
        assert name in files
    assert all(len(r) == 40 for r in data_prep.HF_REVISIONS.values())
