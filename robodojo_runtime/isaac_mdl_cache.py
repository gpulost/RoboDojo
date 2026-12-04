"""Resolve the public 2023.1 materials referenced by the X5 USD on offline workers."""
import os
from contextlib import ExitStack
from pathlib import Path


BASE_URL = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/"
MATERIAL_FILES = (
    "Metals/Aluminum_Anodized.mdl",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_BaseColor.png",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_ORM.png",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_Normal.png",
    "Metals/Aluminum_Cast.mdl",
    "Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png",
    "Metals/Aluminum_Cast/Aluminum_Cast_ORM.png",
    "Metals/Aluminum_Cast/Aluminum_Cast_N.png",
    "Plastics/Plastic_ABS.mdl",
)


def install_mdl_cache():
    """Register exact asset aliases after Kit starts; the caller closes the returned stack."""
    directory = os.environ.get("ROBODOJO_ISAAC_MDL_CACHE")
    if not directory:
        return None
    root = Path(directory).expanduser().resolve()
    paths = {name: root / name for name in MATERIAL_FILES}
    missing = [name for name, path in paths.items() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Incomplete ROBODOJO_ISAAC_MDL_CACHE at {root}: {', '.join(missing)}")

    import omni.client

    with ExitStack() as aliases:
        for name, path in paths.items():
            url = BASE_URL + name
            omni.client.set_alias(url, str(path))
            aliases.callback(omni.client.set_alias, url, None)
        return aliases.pop_all()
