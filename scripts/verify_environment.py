from __future__ import annotations

import time
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from pyorbbecsdk import Context


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "human-pose-estimation-0001.xml"


def main() -> None:
    print(f"Python environment: {Path(__file__).resolve()}")
    print(f"numpy: {np.__version__}")
    print(f"opencv: {cv2.__version__}")
    print(f"openvino: {metadata.version('openvino')}")
    print(f"pyorbbecsdk2: {metadata.version('pyorbbecsdk2')}")

    core = ov.Core()
    devices = core.available_devices
    print(f"OpenVINO devices: {', '.join(devices)}")

    model = core.read_model(MODEL_PATH)
    input_shape = list(model.input().shape)
    print(f"Model input: {model.input().any_name} {input_shape}")
    print(
        "Model outputs: "
        + ", ".join(f"{output.any_name} {list(output.shape)}" for output in model.outputs)
    )

    target = "GPU" if "GPU" in devices else "CPU"
    cache_dir = PROJECT_ROOT / ".cache" / "openvino"
    cache_dir.mkdir(parents=True, exist_ok=True)
    compiled_model = core.compile_model(
        model,
        target,
        {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(cache_dir)},
    )
    input_data = np.zeros(input_shape, dtype=np.float32)

    for _ in range(3):
        compiled_model(input_data)

    iterations = 10
    started = time.perf_counter()
    for _ in range(iterations):
        compiled_model(input_data)
    mean_latency_ms = (time.perf_counter() - started) * 1000 / iterations
    print(f"{target} mean synchronous latency: {mean_latency_ms:.2f} ms")

    context = Context()
    device_count = context.query_devices().get_count()
    print(f"Orbbec device count: {device_count}")
    if device_count == 0:
        print("Environment is ready; connect Gemini 335L to continue camera tests.")
    else:
        print("Environment and Orbbec camera initialization are ready.")


if __name__ == "__main__":
    main()
