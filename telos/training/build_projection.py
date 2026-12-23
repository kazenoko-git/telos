"""Build the optional native Metal projection extension for the current runtime."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


def main():
    if sys.platform != "darwin":
        raise RuntimeError("Native projection builds require macOS")
    import mlx.core as mx
    try:
        import nanobind
    except ImportError as error:
        raise RuntimeError("Install the mlx-native extra to build native projection") from error
    from .mlx_native_projection import extension_path

    if nanobind.__version__ != "2.15.0":
        raise RuntimeError("This MLX extension currently requires nanobind==2.15.0")
    if mx.__version__ != "0.32.2":
        raise RuntimeError("Native projection currently supports MLX 0.32.2")

    if not mx.device_info(mx.gpu).get("architecture", "").startswith("applegpu_g17"):
        raise RuntimeError("Native projection currently requires M5")

    import mlx
    mlx_path = Path(mlx.__path__[0])
    nanobind_path = Path(nanobind.__file__).parent
    target = extension_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("kernels") / "projection.cpp"
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        output = Path(temporary) / target.name
        command = [
            "clang++", "-std=c++20", "-O3", "-shared", "-undefined",
            "dynamic_lookup", "-fPIC", "-fvisibility=hidden", "-DNB_DOMAIN=mlx",
            f'-DTELOS_MLX_VERSION="{mx.__version__}"',
            "-I" + str(nanobind_path / "include"),
            "-I" + str(nanobind_path / "ext" / "robin_map" / "include"),
            "-I" + sysconfig.get_path("include"),
            "-I" + str(mlx_path / "include"),
            "-I" + str(mlx_path / "include" / "metal_cpp"),
            str(source), str(nanobind_path / "src" / "nb_combined.cpp"),
            "-L" + str(mlx_path / "lib"), "-lmlx",
            "-Wl,-rpath," + str(mlx_path / "lib"), "-o", str(output),
        ]
        subprocess.run(command, check=True)
        spec = importlib.util.spec_from_file_location("_telos_projection_native", output)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Verify Python/MLX binding compatibility before publishing the binary.
        if module.array_shape(mx.array([0])) != [1]:
            raise RuntimeError("Native projection binding compatibility check failed")
        os.replace(output, target)
    print(f"Built native projection for MLX {mx.__version__}: {target}")


if __name__ == "__main__":
    main()
