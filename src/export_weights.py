import base64
import json
from pathlib import Path

import numpy as np

from train import WEIGHTS_PATH

OUTPUT_PATH = Path("demo/weights.js")


def main():
    exported = {}
    with np.load(WEIGHTS_PATH) as f:
        for name in ("W1", "b1", "W2", "b2"):
            array = f[name].astype("<f4")
            exported[name] = {
                "shape": array.shape,
                "data": base64.b64encode(array.tobytes()).decode("ascii"),
            }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(f"const WEIGHTS = {json.dumps(exported)};\n")


if __name__ == "__main__":
    main()