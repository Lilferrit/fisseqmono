"""A well's cell dataset: the WebDataset starcall-workflow writes per well.

starcall's ``make_cell_webdataset`` rule writes one directory of tar shards per
well (``{well}_cell_crops_{pipeline}_{crop_size}/``, shards
``…-000000.tar``, ``-000001.tar``, …). Each sample is one cell:

``image.npy``
    ``(channels, crop_size, crop_size)``, centred on the cell's bbox and
    zero-padded past the tile edge: ``uint16``, or float when starcall ran with
    ``use_corrected``. Channel order is the json's ``channels``.
``mask.npy``
    ``uint8``, ``(len(mask_channels), crop_size, crop_size)``: 1 on this cell's
    pixels. :data:`CELL_MASK` is the plane EMBED_CELLS masks with.
``json``
    The cell's genotype row plus, among others, the fields of
    :data:`REQUIRED_META_FIELDS`. ``table`` is the basename of the well's cell
    table (``cells_full.csv``) and ``table_row`` the cell's 0-based row in it,
    which is ``meta_cell_index`` (``utils/cell_table.py``).

This module is the one place that format is spelled out: the sample keys, the
json fields this pipeline reads, the readers BUILD_CELL_TABLE
(:func:`first_sample_meta`) and EMBED_CELLS (:func:`shard_urls`,
:func:`sample_tuple`) use, and a writer (:func:`write_cell_dataset`) the tests
build their fixtures with.
"""

import json
import pathlib
import tarfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

#: A sample's image, mask and metadata, as WebDataset keys.
IMAGE_KEY = "image.npy"
MASK_KEY = "mask.npy"
META_KEY = "json"

#: The json fields this pipeline reads.
REQUIRED_META_FIELDS = ("well", "table", "table_row", "crop_size", "mask_channels")

#: The ``mask_channels`` entry of the cell's own mask.
CELL_MASK = "cell"

#: What a shard is called.
SHARD_PATTERNS = ("*.tar", "*.tar.gz")


def shard_urls(celldataset: str | pathlib.Path) -> List[str]:
    """Every shard of a well's cell dataset, in name order.

    Parameters
    ----------
    celldataset : str or pathlib.Path
        The well's dataset directory.

    Raises
    ------
    ValueError
        If ``celldataset`` holds no ``*.tar``/``*.tar.gz``.
    """
    directory = pathlib.Path(celldataset)
    urls = sorted(
        str(path) for pattern in SHARD_PATTERNS for path in directory.glob(pattern)
    )
    if not urls:
        raise ValueError(
            f"celldataset {str(celldataset)!r} holds no shards "
            f"({' or '.join(SHARD_PATTERNS)})"
        )
    return urls


def check_meta(meta: Mapping[str, Any], where: str) -> None:
    """Raise a ValueError naming ``where`` unless ``meta`` has every
    :data:`REQUIRED_META_FIELDS` field.

    Parameters
    ----------
    meta : Mapping[str, Any]
        A sample's json.
    where : str
        Sample or shard identifier used in the error message.
    """
    missing = [field for field in REQUIRED_META_FIELDS if field not in meta]
    if missing:
        raise ValueError(
            f"{where}: sample json has no {', '.join(missing)} -- is this a "
            "starcall-workflow cell dataset (make_cell_webdataset)?"
        )


def first_sample_meta(celldataset: str | pathlib.Path) -> Dict[str, Any]:
    """The json of a well's first sample (first shard, first sample).

    BUILD_CELL_TABLE reads the well's name here: the cell table CSV doesn't
    carry it.

    Parameters
    ----------
    celldataset : str or pathlib.Path
        The well's dataset directory.

    Raises
    ------
    ValueError
        If there are no shards, no shard holds a sample, or the json lacks a
        :data:`REQUIRED_META_FIELDS` field.
    """
    for url in shard_urls(celldataset):
        with tarfile.open(url, "r:*") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(f".{META_KEY}"):
                    meta = json.load(tar.extractfile(member))
                    check_meta(meta, url)
                    return meta
    raise ValueError(f"celldataset {str(celldataset)!r} holds no samples")


def cell_mask(mask: np.ndarray, mask_channels: List[str], where: str) -> np.ndarray:
    """The :data:`CELL_MASK` plane of a sample's ``mask.npy``, ``(H, W)``.

    Parameters
    ----------
    mask : np.ndarray
        ``(len(mask_channels), H, W)``.
    mask_channels : list[str]
        Plane names, in ``mask``'s order.
    where : str
        Sample identifier used in error messages.

    Raises
    ------
    ValueError
        If ``mask_channels`` has no :data:`CELL_MASK` entry or ``mask``'s shape
        disagrees with it.
    """
    if CELL_MASK not in mask_channels:
        raise ValueError(
            f"{where}: mask_channels {mask_channels} has no {CELL_MASK!r} mask"
        )
    if mask.ndim != 3 or mask.shape[0] != len(mask_channels):
        raise ValueError(
            f"{where}: mask.npy has shape {mask.shape}, expected "
            f"({len(mask_channels)}, H, W) for mask_channels {mask_channels}"
        )
    return mask[mask_channels.index(CELL_MASK)]


def sample_tuple(
    sample: Mapping[str, Any], crop_size: int
) -> Tuple[str, np.ndarray, np.ndarray, Dict[str, Any]]:
    """A decoded sample as ``(key, image, cell mask, json)``.

    Parameters
    ----------
    sample : Mapping[str, Any]
        A WebDataset sample decoded to ``__key__``, :data:`IMAGE_KEY`,
        :data:`MASK_KEY` and :data:`META_KEY` entries.
    crop_size : int
        Expected side of the image, in pixels.

    Raises
    ------
    ValueError
        If the json lacks a :data:`REQUIRED_META_FIELDS` field, its
        ``crop_size`` or the image's shape isn't ``crop_size``, or the mask has
        no :data:`CELL_MASK` plane.
    """
    key = sample["__key__"]
    meta = sample[META_KEY]
    check_meta(meta, key)
    image = sample[IMAGE_KEY]
    if meta["crop_size"] != crop_size or image.shape[-2:] != (crop_size, crop_size):
        raise ValueError(
            f"{key}: crop_size {meta['crop_size']} (image {image.shape}) but "
            f"cell_dino_crop_size is {crop_size} -- embed with the crop size the "
            "cell dataset was cut at"
        )
    mask = cell_mask(sample[MASK_KEY], list(meta["mask_channels"]), key)
    return key, image, mask, meta


def write_cell_dataset(
    directory: str | pathlib.Path,
    samples: Iterable[Mapping[str, Any]],
    maxcount: Optional[int] = None,
) -> List[pathlib.Path]:
    """Write ``samples`` as a cell dataset, in starcall's layout.

    Each sample is a mapping of ``image``, ``mask`` and ``meta`` (the json);
    its key is ``{well}_{cell_index}``, as starcall's. Shards are
    ``<directory>/<directory name>-000000.tar``, ``-000001.tar``, ...,
    ``maxcount`` samples each (``None``: one shard).

    Parameters
    ----------
    directory : str or pathlib.Path
        Created if missing.
    samples : Iterable[Mapping[str, Any]]
        Each with ``image``, ``mask`` and ``meta``; ``meta`` needs ``well`` and
        ``cell_index``.
    maxcount : int or None
        Samples per shard; ``None`` writes one shard.

    Returns
    -------
    list of pathlib.Path
        The shards written.
    """
    import webdataset as wds

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pattern = str(directory / f"{directory.name}-%06d.tar")
    with wds.ShardWriter(pattern, maxcount=maxcount or 10**12, verbose=0) as sink:
        for sample in samples:
            meta = dict(sample["meta"])
            sink.write(
                {
                    "__key__": f"{meta['well']}_{meta['cell_index']}",
                    IMAGE_KEY: sample["image"],
                    MASK_KEY: sample["mask"],
                    META_KEY: meta,
                }
            )
    return sorted(directory.glob("*.tar"))
