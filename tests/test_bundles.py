import hashlib
import zipfile

import pytest

import logogram as lg
from logogram.project import Project


def test_numeric_or_replication_bundle(project, tiny_backend, spec_factory, tmp_path):
    run = lg.run(spec_factory(notes="PRIVATE_NOTE_FOR_TEST"), project, model=tiny_backend)
    numeric = lg.bundle_run(run, tmp_path / "numbers.zip")
    with zipfile.ZipFile(numeric) as z:
        assert set(z.namelist()) == {
            "SHA256SUMS",
            "README.txt",
            "measurements.csv",
            "evidence.json",
        }
        assert b"PRIVATE_NOTE_FOR_TEST" not in b"".join(z.read(f) for f in z.namelist())
    with pytest.raises(FileExistsError):
        lg.bundle_run(run, numeric, include_inputs=True)
    full = lg.bundle_run(run, tmp_path / "full.zip", include_inputs=True)
    with zipfile.ZipFile(full) as z:
        for row in z.read("SHA256SUMS").decode().splitlines():
            checksum, name = row.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == checksum
        for name in z.namelist():
            assert ".." not in name and not name.startswith("/")
            p = tmp_path / "copy" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(name))
    reopened = Project.open(tmp_path / "copy" / "project")
    restored = lg.load_run(reopened, run.id)
    assert restored.spec.notes == "PRIVATE_NOTE_FOR_TEST"
    assert restored.manifest["device"]["name"] == "Hardware name withheld"
    rerun = lg.run(restored.spec, reopened, model=tiny_backend)
    assert rerun.summary["sites"] == run.summary["sites"]
    project.resolve_dataset(run.spec.dataset.path).write_text("changed")
    failed = tmp_path / "changed.zip"
    with pytest.raises(ValueError, match="changed"):
        lg.bundle_run(run, failed, include_inputs=True)
    assert not failed.exists()
