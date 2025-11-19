import enum


# TODO: pybind, dynamic emb op
class InitializerArgs:
    def __init__(self, mode_value, mean, std_dev, lower, upper, value):
        self._mode_value = mode_value
        self._mean = mean
        self._std_dev = std_dev
        self._lower = lower
        self._upper = upper
        self._value = value


# TODO: pybind, dynamic emb op
@enum.unique
class OptimizerType(enum.Enum):
    Adam = "adam"
    Null = "null"

    def __str__(self) -> str:
        return self.value


# TODO: pybind, dynamic emb op
@enum.unique
class EvictStrategy(enum.Enum):
    KLru = "KLru"
    KLfu = "KLfu"
    KEpochLru = "KEpochLru"
    KEpochLfu = "KEpochLfu"
    KCustomized = "KCustomized"
