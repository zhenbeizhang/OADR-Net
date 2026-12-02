"""Read the experiment settings shipped with this release."""

import hashlib
import json
from importlib.resources import files


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model_config():
    folder = files("oadrnet").joinpath("configs")
    source = folder.joinpath("acquisition_group.json").read_bytes()
    checksums = folder.joinpath("split_checksums.json").read_bytes()
    config = json.loads(source)
    config["benchmark"]["manifest_sha256"] = json.loads(checksums)
    return config, {"config_sha256": hashlib.sha256(source + b"\0" + checksums).hexdigest()}
