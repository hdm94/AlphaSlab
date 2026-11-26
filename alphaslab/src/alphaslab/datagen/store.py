"""On-disk storage of ``SlabSpec``s as JSON lines."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from tqdm import tqdm

from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
from alphaslab.datagen.specs import SlabSpec


class SpecStore:
    """Random-access reader/writer over a JSONL file of specs.

    Reads are by byte offset so the file never has to be fully loaded; this keeps it safe to use from
    DataLoader worker processes (each opens its own handle).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._offsets: list[int] | None = None

    def write(self, specs: Iterable[SlabSpec]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            for spec in specs:
                f.write(spec.model_dump_json() + "\n")
        self._offsets = None

    @property
    def offsets(self) -> list[int]:
        if self._offsets is None:
            offsets, pos = [], 0
            with open(self.path, "rb") as f:
                for line in f:
                    offsets.append(pos)
                    pos += len(line)
            self._offsets = offsets
        return self._offsets

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> SlabSpec:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            return SlabSpec.model_validate_json(f.readline())

    def __iter__(self) -> Iterator[SlabSpec]:
        with open(self.path) as f:
            for line in f:
                yield SlabSpec.model_validate_json(line)


def generate_dataset(config: SamplerConfig, n: int, out_path: str | Path, seed: int = 0) -> SpecStore:
    sampler = SlabSpecSampler(config, seed=seed)
    store = SpecStore(out_path)
    store.write(sampler.sample() for _ in tqdm(range(n), desc="sampling specs"))
    return store
