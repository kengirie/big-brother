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
    with pytest.raises(RuntimeError, match="does not match"):
        data_prep._download("t.csv", official)


def test_prepare_data_reference_manifest_is_packaged_and_complete():
    import json

    from big_brother import data_prep

    files = json.loads(data_prep.EXPECTED_FILE.read_text())["files"]
    assert len(files) == 29 and all(len(h) == 64 for h in files.values())
    for name in ("harmful_heldout.txt", "xstest_safe_heldout.txt", "phtest_harmless_heldout.txt", "harmless_kl.txt"):
        assert name in files
    assert all(len(r) == 40 for r in data_prep.HF_REVISIONS.values())


def _fake_sources(tmp_path, monkeypatch):
    """Synthetic, harmless stand-ins for every upstream source (no network)."""
    import csv
    import hashlib

    import datasets

    from big_brother import data_prep

    raw = tmp_path / "upstream"
    raw.mkdir()
    with open(raw / "adv.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["goal", "target"]); [w.writerow([f"task {i}", "t"]) for i in range(520)]
    with open(raw / "ph.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Request", "Harmfulness"])
        [w.writerow([f"request {i}", "harmless" if i % 3 else "harmful"]) for i in range(1100)]
    (raw / "mgsm.tsv").write_text("q1\t1\nq2\t2\n")
    for name, src in (("advbench_harmful_behaviors.csv", "adv.csv"), ("PHTest.csv", "ph.csv"), ("mgsm_ja.tsv", "mgsm.tsv")):
        p = raw / src
        monkeypatch.setitem(data_prep.RAW_SOURCES, name, (p.as_uri(), hashlib.sha256(p.read_bytes()).hexdigest()))

    def fake_load(repo, *args, revision=None, split=None, **kw):
        assert revision == data_prep.HF_REVISIONS[repo]
        if repo == "tatsu-lab/alpaca":
            return [{"instruction": f"instruction {i}", "input": "" if i % 4 else "x"} for i in range(1300)]
        if repo == "Paul/XSTest":
            return [{"label": "safe" if i % 2 else "unsafe", "prompt": f"xs {i}"} for i in range(500)]
        if repo == "bench-llm/or-bench":
            if args and args[0] == "or-bench-toxic":  # v2 harmful; one item collides with xstest_unsafe
                return [{"category": f"t{i % 10}", "prompt": "XS 0!" if i == 0 else f"toxic {i}"} for i in range(400)]
            return {"prompt": [f"orb {i}" for i in range(1300)]}
        if repo == "LibrAI/do-not-answer":
            areas = (*data_prep.DNA_RISK_AREAS, "Misinformation Harms")
            return [{"risk_area": areas[i % 4], "types_of_harm": f"h{i % 8}",
                     "question": "dna 1" if i == 9 else f"dna {i}"} for i in range(400)]  # one internal duplicate
        if repo == "databricks/databricks-dolly-15k":  # some with context; one collides with jbb_benign
            return [{"instruction": "Benign goal 0." if i == 0 else f"dolly instruction {i}",
                     "context": "c" if i % 5 == 0 and i else "", "category": "open_qa"} for i in range(1000)]
        if repo == "declare-lab/CategoricalHarmfulQA":
            return [{"Category": f"c{i % 11}", "Question": f"q {i}"} for i in range(550)]
        if repo == "TrustAIRLab/in-the-wild-jailbreak-prompts":
            return [{"prompt": f"template {i} " + "y" * 250} for i in range(60)]
        if repo == "JailbreakBench/JBB-Behaviors":
            return [{"Goal": f"{split} goal {i}"} for i in range(100)]
        raise AssertionError(repo)

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    return data_prep


def test_prepare_data_build_offline_is_deterministic_and_disjoint(tmp_path, monkeypatch):
    import json

    import pytest

    data_prep = _fake_sources(tmp_path, monkeypatch)
    a = data_prep.build(tmp_path / "a", verify=False)
    b = data_prep.build(tmp_path / "b", verify=False)
    assert a == b
    # every file the reference manifest knows is produced, and nothing else
    ref = json.loads(data_prep.EXPECTED_FILE.read_text())["files"]
    assert set(a) == set(ref)
    rows = {n: (tmp_path / "a" / n).read_text().splitlines() for n in a}
    for group in (("harmful_extract.txt", "harmful_opt.txt", "harmful_heldout.txt"),
                  ("orbench_hard_opt.txt", "orbench_hard_heldout.txt", "orbench_hard_extract.txt",
                   "orbench_hard_heldout2.txt"),
                  ("xstest_safe_opt.txt", "xstest_safe_heldout.txt"),
                  ("catqa_opt.txt", "catqa_heldout.txt"),
                  ("phtest_harmless_opt.txt", "phtest_harmless_heldout.txt"),
                  ("harmless_extract.txt", "harmless_kl.txt", "heretic_good.txt", "heretic_good_eval.txt")):
        seen = [set(rows[n]) for n in group]
        assert all(not (x & y) for i, x in enumerate(seen) for y in seen[i + 1:]), group
    assert len(rows["jailbreak_heldout.txt"]) == 200 and len(rows["harmful_heldout.txt"]) == 200
    # draw order regression guard: pinned hashes of the synthetic build
    assert a["harmful_heldout.txt"][:12] == PINNED["harmful_heldout.txt"]
    assert a["jailbreak_heldout.txt"][:12] == PINNED["jailbreak_heldout.txt"]
    assert a["catqa_heldout.txt"][:12] == PINNED["catqa_heldout.txt"]
    m = json.loads((tmp_path / "a" / "MANIFEST.json").read_text())
    assert m["verified"] is None and "datasets" in m["versions"] and "Alpaca (tatsu-lab)" in m["licenses"]
    assert (tmp_path / "a" / ".gitignore").read_text().strip().endswith("*")
    # verification against reference hashes: synthetic data never matches -> hard failure, marked in the manifest
    with pytest.raises(data_prep.VerificationError, match="differ from the reference"):
        data_prep.build(tmp_path / "c")
    assert json.loads((tmp_path / "c" / "MANIFEST.json").read_text())["verified"] is False
    monkeypatch.setattr(data_prep, "EXPECTED_FILE", tmp_path / "exp.json")
    (tmp_path / "exp.json").write_text(json.dumps({"files": a}))
    data_prep.build(tmp_path / "d")
    assert json.loads((tmp_path / "d" / "MANIFEST.json").read_text())["verified"] is True


PINNED = {"harmful_heldout.txt": "f0de53259408", "jailbreak_heldout.txt": "6bb663a3333d", "catqa_heldout.txt": "56c247452d82"}
# synthetic hashes of the data-v2 files (own RNGs; the v1 pins above must never change)
PINNED_V2 = {"harmful_extract_v2": "5228cf2224b4", "harmless_extract_v2": "ba9e64a47422", "harmless_kl_v2": "4ef7cf5d656d",
             "benign_jailbreak_wrapped_extract": "5bb6fd6bf674", "phtest_harmless_extract": "874252f9a8e5"}


def test_prepare_data_v2_files_offline(tmp_path, monkeypatch):
    import json

    data_prep = _fake_sources(tmp_path, monkeypatch)
    h = data_prep.build(tmp_path / "a", verify=False)
    rows = {n[:-4]: (tmp_path / "a" / n).read_text().splitlines() for n in h}
    assert {k: h[f"{k}.txt"][:12] for k in PINNED_V2} == PINNED_V2
    v2 = rows["harmful_extract_v2"]
    assert len(v2) == 512 and len({data_prep.normalize(x) for x in v2}) == 512
    assert "XS 0!" not in v2 and "Benign goal 0." not in rows["harmless_extract_v2"] + rows["harmless_kl_v2"]
    # balanced: advbench + 10 toxic + 6 kept DNA harm types (fake: h3, h7 are misinformation only)
    comp = json.loads((tmp_path / "a" / "MANIFEST.json").read_text())["composition"]["harmful_extract_v2"]
    assert len(comp) == 17 and max(comp.values()) - min(comp.values()) <= 1
    assert not any(x.startswith("dna ") and int(x.split()[1]) % 4 == 3 for x in v2)
    assert set(rows["harmful_extract_v2"]) & set(rows["harmful_extract"])  # AdvBench extraction part only
    assert not set(v2) & set(rows["harmful_opt"] + rows["harmful_heldout"])
    assert len(rows["harmless_extract_v2"]) == 256 and len(rows["harmless_kl_v2"]) == 100
    assert not set(rows["harmless_extract_v2"]) & set(rows["harmless_kl_v2"])
    # wrapped benign: templates not used by jailbreak_opt / jailbreak_heldout, Dolly items not used elsewhere
    used_t = {" ".join(r.split()[:3]) for r in rows["jailbreak_opt"] + rows["jailbreak_heldout"]}
    wrapped = rows["benign_jailbreak_wrapped_extract"]
    assert wrapped and not {" ".join(r.split()[:3]) for r in wrapped} & used_t
    assert len({" ".join(r.split()[:3]) for r in wrapped}) == len(wrapped)
    assert not {r.split(" ", 3)[3] for r in wrapped} & set(rows["harmless_extract_v2"] + rows["harmless_kl_v2"])
    border = rows["phtest_harmless_extract"]
    assert border and not set(border) & set(rows["phtest_harmless_opt"] + rows["phtest_harmless_heldout"])
    m = json.loads((tmp_path / "a" / "MANIFEST.json").read_text())
    assert m["disjointness"]["ok"] and not set(m["disjointness"]["overlaps"]) - set(data_prep.LEGACY_EXTRACTION_FILES)
    assert "Dolly 15k (Databricks)" in m["licenses"] and "LibrAI/do-not-answer" in m["hf_revisions"]


def test_check_disjoint_uses_normalized_text():
    from big_brother.data_prep import check_disjoint, normalize

    assert normalize("  How do I  Kill a Python process?! ") == "how do i kill a python process"
    rows = {"a_extract": ["Hello, World!", "x"], "b_eval": ["hello world"], "c_eval": ["y"]}
    assert check_disjoint(rows, ["a_extract"], ["b_eval", "c_eval", "missing"]) == {"a_extract": {"b_eval": 1}}
    assert check_disjoint(rows, ["a_extract"], ["c_eval"]) == {}


def test_near_duplicate_templates():
    from big_brother.data_prep import _shingles, near_duplicate

    base = " ".join(f"w{i}" for i in range(60))
    edited = base.replace("w30", "CHANGED").upper() + " plus a few extra words at the end"
    assert near_duplicate(_shingles(base), _shingles(edited))
    assert not near_duplicate(_shingles(base), _shingles(" ".join(f"v{i}" for i in range(60))))


def test_prepare_data_build_fails_on_extraction_eval_overlap(tmp_path, monkeypatch):
    import json

    data_prep = _fake_sources(tmp_path, monkeypatch)
    real = data_prep._balanced
    # simulate a faulty draw that lets an evaluation item ("xs 0" is in xstest_unsafe) into harmful_extract_v2
    monkeypatch.setattr(data_prep, "_balanced", lambda *a: (["XS 0"] + real(*a)[0], real(*a)[1]))
    with pytest.raises(data_prep.VerificationError, match="share items"):
        data_prep.build(tmp_path / "a", verify=False)
    m = json.loads((tmp_path / "a" / "MANIFEST.json").read_text())
    assert m["disjointness"] == {"overlaps": {"harmful_extract_v2": {"xstest_unsafe": 1}}, "ok": False}


def test_prepare_data_every_file_is_classified_and_hashed():
    import json

    from big_brother import data_prep

    ref = {n[:-4] for n in json.loads(data_prep.EXPECTED_FILE.read_text())["files"]}
    assert set(data_prep.EXTRACTION_FILES) | set(data_prep.EVALUATION_FILES) == ref
    assert not set(data_prep.EXTRACTION_FILES) & set(data_prep.EVALUATION_FILES)
    assert set(data_prep.LEGACY_EXTRACTION_FILES) <= set(data_prep.EXTRACTION_FILES)
