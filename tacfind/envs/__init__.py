"""Simulation environments. `BinEnv` loads on first use: the robot modules need the scene's constants, `BinEnv` the robots."""


def __getattr__(name: str):
    if name == "BinEnv":
        from tacfind.envs.bin_env import BinEnv
        return BinEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
