"""EMBED_CELLS.

Hydra entry point (``python -m fisseq_embeddings_pipeline.embed``) and the pipeline's only
GPU-bound stage. Streams every cell of one well's cell dataset (see ``cell_dataset.py``)
through a pretrained Cell-DINO checkpoint (Meta's dinov2) and writes one row per cell. It
runs once per well, so a killed task loses one well, not the experiment, and is not gated
by QC_FILTER.

Each row is keyed by ``meta_batch`` (``batch_stem``), ``meta_well`` (the sample json's
``well``) and ``meta_cell_index`` (its ``table_row``) and holds only ``emb_*`` columns;
CONCAT_EMBEDDINGS joins the other ``meta_*`` columns on from the cell table.

:func:`load_cell_dino` builds the backbone from the vendored dinov2 architecture factories
(``.vendor.dinov2``, not installed as the ``dinov2`` package; see
``vendor/dinov2/VENDORED_FROM.md``) and ports ``dinov2.utils.utils.load_pretrained_weights``.
Real Cell-DINO checkpoints differ in shape, so it recovers ``in_chans``, ``img_size``,
``block_chunks`` and LayerScale from the checkpoint's own state dict. :func:`embed_batch`
branches on the loaded model's ``patch_embed.in_chans``: ``1`` (bag-of-channels) embeds each
channel separately and pools them (``channel_pool``); anything else is fed the channels
jointly in one forward pass. See docs/embeddings-pipeline/architecture.md for the two checkpoints this was
verified against.
"""

import dataclasses
import functools
import logging
import pathlib
import re
import sys
from typing import Callable, Dict, List, Optional

import hydra
import polars as pl
import torch
import webdataset as wds
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf
from polars import selectors as cs
from tqdm import tqdm

from fisseq_common.utils.log import setup_logging

from .cell_dataset import sample_tuple, shard_urls
from .config import AppConfig
from .utils.cell_table import (
    CELL_KEY_SCHEMA,
    META_BATCH_COL,
    META_CELL_INDEX_COL,
    META_WELL_COL,
)
from .vendor.dinov2.models.vision_transformer import (
    vit_base,
    vit_giant2,
    vit_large,
    vit_small,
)

# Named architectures, dispatched by name as dinov2's own build_model does.
_ARCHS: Dict[str, Callable[..., torch.nn.Module]] = {
    "vit_small": vit_small,
    "vit_base": vit_base,
    "vit_large": vit_large,
    "vit_giant2": vit_giant2,
}

# Key under which dinov2 teacher checkpoints store the backbone.
_CHECKPOINT_KEY = "teacher"


@dataclasses.dataclass
class EmbedCellsConfig(AppConfig):
    """
    Hydra structured configuration for EMBED_CELLS.

    ``random_seed`` (inherited from AppConfig) is unused: inference is deterministic.

    Attributes
    ----------
    celldataset : str
        One well's cell dataset: a directory of WebDataset shards, every
        ``*.tar``/``*.tar.gz`` of which is read, in name order
        (:func:`~fisseq_embeddings_pipeline.cell_dataset.shard_urls`).
    batch_stem : str
        This experiment's identifier, written into every row as
        ``meta_batch`` (the samples don't carry it).
    output : str
        Output parquet filename (relative to ``output_dir``). Defaults to
        ``"embeddings.parquet"``; the pipeline names each well's
        ``embeddings_<well>.parquet``.
    checkpoint_path : str
        Path to the Cell-DINO checkpoint (``.pth``). Has no default because the path is
        deployment-specific (``weights/`` is gitignored). The verified checkpoint is
        ``weights/channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth``, a
        bag-of-channels ``vit_large``/patch-16 model matching this config's defaults.
    arch : str
        Backbone architecture, one of ``vit_small``/``vit_base``/
        ``vit_large``/``vit_giant2``. Defaults to ``"vit_large"``
        (embed dim 1024).
    patch_size : int
        ViT patch size. Defaults to ``16``.
    crop_size : int
        Expected crop size; must match the shards' ``crop_size``. Only a fallback for model
        construction when the checkpoint's ``pos_embed`` can't be inspected; it does not
        constrain what size can be embedded. Defaults to ``224``.
    channels : list[int]
        Indices of the crop's channels to feed the model, in this order; lets a crop carry
        more channels (e.g. several imaging cycles) than the model should see. Defaults to
        ``[0, 1, 2, 3]``.
    apply_mask : bool
        Whether pixels outside the sample's ``cell`` mask are zeroed, on every selected
        channel, before embedding. Defaults to ``True``.
    channel_pool : str
        ``"mean"`` or ``"max"``: how per-channel CLS embeddings are pooled into one per-cell
        embedding. Only used for a bag-of-channels model (``patch_embed.in_chans == 1``).
        Defaults to ``"mean"``.
    device : str
        torch device string. Defaults to ``"cuda"``.
    batch_size : int
        Cells per dataloader batch. Defaults to ``256``.
    num_workers : int
        ``webdataset``/``DataLoader`` worker processes. Defaults to ``4``.
    """

    celldataset: str = MISSING
    batch_stem: str = MISSING
    output: str = "embeddings.parquet"
    checkpoint_path: str = MISSING
    arch: str = "vit_large"
    patch_size: int = 16
    crop_size: int = 224
    channels: List[int] = dataclasses.field(default_factory=lambda: [0, 1, 2, 3])
    apply_mask: bool = True
    channel_pool: str = "mean"
    device: str = "cuda"
    batch_size: int = 256
    num_workers: int = 4


def load_embedding_dataloader(cfg: EmbedCellsConfig) -> "torch.utils.data.DataLoader":
    """Stream ``(key, crop, mask, meta)`` batches from this run's shards.

    Batches follow shard order; each sample is decoded by
    :func:`~fisseq_embeddings_pipeline.cell_dataset.sample_tuple`, which checks its crop size
    against ``crop_size``. The mask is always fetched; :func:`embed_batch` decides whether
    to apply it.

    Parameters
    ----------
    cfg : EmbedCellsConfig
        Supplies ``celldataset``, ``crop_size``, ``batch_size``,
        ``num_workers``.

    Returns
    -------
    torch.utils.data.DataLoader
        Yields ``(keys, crops, masks, metas)`` per batch: ``keys`` is a
        ``list[str]``, ``crops``/``masks`` are stacked ``torch.Tensor``
        (``(B, C, H, W)`` ``uint16`` or float / ``(B, H, W)`` ``uint8``),
        ``metas`` is a ``list[dict]`` (each sample's json).
    """
    urls = shard_urls(cfg.celldataset)
    dataset = (
        wds.WebDataset(urls, shardshuffle=False)
        .decode()
        .map(functools.partial(sample_tuple, crop_size=cfg.crop_size))
        .batched(cfg.batch_size)
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=cfg.num_workers
    )


# Chunked-block key ("blocks.1.3.norm1.weight"): chunk index, then position within the
# original block sequence.
_CHUNKED_BLOCK_KEY = re.compile(r"^blocks\.(\d+)\.(\d+)\.")
# Flat (block_chunks=0) block key ("blocks.3.norm1.weight").
_FLAT_BLOCK_KEY = re.compile(r"^blocks\.(\d+)\.")
# LayerScale params exist only when a block was built with a truthy init_values, so their
# presence tells us to pass a placeholder nonzero init_values (the checkpoint overwrites it).
_LAYERSCALE_KEY_SUFFIXES = (".ls1.gamma", ".ls2.gamma")


def _infer_patch_embed_shape(
    state: dict, fallback_patch_size: int
) -> "tuple[int, Optional[int]]":
    """Recover ``(in_chans, patch_size)`` from ``patch_embed.proj.weight``'s shape.

    Returns ``patch_size=None`` (skip the cross-check) if the key is missing.
    """
    weight = state.get("patch_embed.proj.weight")
    if weight is None:
        logging.warning(
            "checkpoint has no patch_embed.proj.weight key -- assuming "
            "bag-of-channels (in_chans=1); this may be wrong"
        )
        return 1, None
    return weight.shape[1], weight.shape[-1]


def _infer_img_size(state: dict, patch_size: int, fallback_crop_size: int) -> int:
    """Recover the square ``img_size`` ``pos_embed`` was trained at from its patch count.

    ``load_state_dict`` needs this to match ``pos_embed``'s shape; ``interpolate_pos_encoding``
    reconciles it with the real crop size at inference, so it is independent of
    ``cfg.crop_size``.
    """
    pos_embed = state.get("pos_embed")
    if pos_embed is None:
        logging.warning(
            "checkpoint has no pos_embed key -- falling back to "
            "cfg.crop_size=%d for model construction",
            fallback_crop_size,
        )
        return fallback_crop_size
    num_patches = pos_embed.shape[1] - 1
    grid = round(num_patches**0.5)
    if grid * grid != num_patches:
        raise ValueError(
            f"checkpoint's pos_embed has {num_patches} patch positions, not "
            "a perfect square -- can't recover a square img_size from it"
        )
    return grid * patch_size


def _infer_block_chunks(state: dict) -> int:
    """Recover ``block_chunks``: the distinct chunk-index count, or ``0`` for flat keys.

    Defaults to ``1`` (dinov2's own default) if no block keys are found.
    """
    chunk_ids = {int(m.group(1)) for k in state if (m := _CHUNKED_BLOCK_KEY.match(k))}
    if chunk_ids:
        return max(chunk_ids) + 1
    flat_ids = {int(m.group(1)) for k in state if (m := _FLAT_BLOCK_KEY.match(k))}
    return 0 if flat_ids else 1


def load_cell_dino(cfg: EmbedCellsConfig) -> torch.nn.Module:
    """Build a DINOv2 ViT matching the checkpoint's own architecture and load it.

    The backbone comes from ``_ARCHS[cfg.arch]``; ``in_chans``, ``img_size``,
    ``block_chunks`` and LayerScale are inferred from the checkpoint's state dict rather
    than assumed. The checkpoint is indexed by ``"teacher"`` if present, has ``module.`` and
    ``backbone.`` prefixes stripped, and is loaded non-strictly: ``unexpected_keys`` (e.g. a
    head) are only logged, but any ``missing_keys`` raise, since this pipeline's head is
    ``nn.Identity()`` and a missing key means backbone weights silently stayed random.

    Parameters
    ----------
    cfg : EmbedCellsConfig
        Supplies ``arch``, ``patch_size``, ``crop_size`` (fallback only),
        ``checkpoint_path`` and ``device``.

    Returns
    -------
    torch.nn.Module
        The loaded backbone, on ``cfg.device`` and in ``eval()`` mode.

    Raises
    ------
    ValueError
        If ``cfg.arch`` isn't one of ``_ARCHS``, if ``cfg.patch_size``
        doesn't match the checkpoint's own patch_embed kernel size, or if
        the checkpoint's ``pos_embed`` can't be reduced to a square grid.
    RuntimeError
        If any parameter the constructed model needs is missing from the
        (non-strict-loaded) checkpoint.
    """
    if cfg.arch not in _ARCHS:
        raise ValueError(f"Unknown arch {cfg.arch!r}, expected one of {sorted(_ARCHS)}")

    state = torch.load(cfg.checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and _CHECKPOINT_KEY in state:
        logging.info("Taking key %r from checkpoint dict", _CHECKPOINT_KEY)
        state = state[_CHECKPOINT_KEY]
    state = {
        k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()
    }

    in_chans, checkpoint_patch_size = _infer_patch_embed_shape(state, cfg.patch_size)
    if checkpoint_patch_size is not None and checkpoint_patch_size != cfg.patch_size:
        raise ValueError(
            f"cfg.patch_size={cfg.patch_size} but checkpoint_path="
            f"{cfg.checkpoint_path!r}'s patch_embed kernel is "
            f"{checkpoint_patch_size}x{checkpoint_patch_size}"
        )
    img_size = _infer_img_size(state, cfg.patch_size, cfg.crop_size)
    block_chunks = _infer_block_chunks(state)
    has_layerscale = any(k.endswith(_LAYERSCALE_KEY_SUFFIXES) for k in state)

    model = _ARCHS[cfg.arch](
        patch_size=cfg.patch_size,
        in_chans=in_chans,
        channel_adaptive=(in_chans == 1),
        img_size=img_size,
        block_chunks=block_chunks,
        init_values=(1.0 if has_layerscale else None),
    )

    msg = model.load_state_dict(state, strict=False)
    if msg.missing_keys:
        raise RuntimeError(
            f"checkpoint_path={cfg.checkpoint_path!r} left "
            f"{len(msg.missing_keys)} backbone parameter(s) unloaded -- "
            f"arch/patch_size/in_chans/block_chunks mismatch? first few: "
            f"{msg.missing_keys[:10]}"
        )
    logging.info(
        "Loaded checkpoint %s (arch=%s, in_chans=%d, img_size=%d, "
        "block_chunks=%d, layerscale=%s), %d unexpected (ignored) key(s): %s",
        cfg.checkpoint_path,
        cfg.arch,
        in_chans,
        img_size,
        block_chunks,
        has_layerscale,
        len(msg.unexpected_keys),
        msg.unexpected_keys,
    )
    return model.to(cfg.device).eval()


@torch.no_grad()
def embed_batch(
    model: torch.nn.Module,
    crops: torch.Tensor,
    masks: torch.Tensor,
    cfg: EmbedCellsConfig,
) -> torch.Tensor:
    """
    Embed a batch of multi-channel cell crops.

    Selects ``cfg.channels`` from the crop, optionally applies the cell mask to all of them
    (``cfg.apply_mask``), then branches on the model's actual ``patch_embed.in_chans``:

    - ``1`` (bag-of-channels): each channel is run as a single-channel image through the
      shared backbone and the per-channel CLS tokens are pooled with ``cfg.channel_pool``.
    - otherwise: one joint forward pass; ``len(cfg.channels)`` must equal ``in_chans``.

    Parameters
    ----------
    model : torch.nn.Module
        As built by :func:`load_cell_dino` (or an equivalent test model).
    crops : torch.Tensor
        Shape ``(B, C, crop_size, crop_size)``; ``C`` may exceed ``len(cfg.channels)``. Any
        real dtype; cast to ``float32`` before the forward pass.
    masks : torch.Tensor
        Shape ``(B, crop_size, crop_size)``, ``uint8``, nonzero inside the cell. One mask
        per cell, shared by every channel; only read when ``cfg.apply_mask`` is ``True``.
    cfg : EmbedCellsConfig
        Supplies ``channels``, ``apply_mask``, and (bag-of-channels mode
        only) ``channel_pool``.

    Returns
    -------
    torch.Tensor
        Shape ``(B, D)`` -- one embedding per cell, on the model's device.
        ``D`` = backbone width.

    Raises
    ------
    ValueError
        If ``cfg.channels`` has an index out of range for the crop, if
        ``cfg.channel_pool`` isn't recognized, or if the model expects a
        fixed channel count ``cfg.channels`` doesn't provide.
    """
    if any(idx < 0 or idx >= crops.shape[1] for idx in cfg.channels):
        raise ValueError(
            f"cfg.channels={cfg.channels} out of range for a crop with "
            f"{crops.shape[1]} channel(s)"
        )

    device = next(model.parameters()).device
    crops = crops.to(device=device, dtype=torch.float32)
    crops = crops[:, cfg.channels, :, :]

    if cfg.apply_mask:
        masks = masks.to(device=device)
        # One shared mask per cell, broadcast over the channel axis.
        crops = crops * (masks > 0).unsqueeze(1)  # (B, 1, H, W)

    b, c, h, w = crops.shape
    in_chans = model.patch_embed.in_chans

    if in_chans != 1:
        if c != in_chans:
            raise ValueError(
                f"model expects in_chans={in_chans} (not bag-of-channels) "
                f"but cfg.channels selects {c} channel(s)"
            )
        return model(crops)  # (B, D) CLS embeddings, one joint forward pass

    per_channel = crops.reshape(b * c, 1, h, w)  # each channel is its own image
    tokens = model(per_channel)  # (B*C, D) CLS embeddings
    tokens = tokens.reshape(b, c, -1)
    if cfg.channel_pool == "mean":
        return tokens.mean(dim=1)
    elif cfg.channel_pool == "max":
        return tokens.max(dim=1).values
    raise ValueError(f"Unknown channel_pool {cfg.channel_pool!r}")


_cs = ConfigStore.instance()
_cs.store(name="embed_main", node=EmbedCellsConfig)


@hydra.main(version_base=None, config_path=None, config_name="embed_main")
def main(cfg: DictConfig) -> None:
    """
    Embed every cell of one well's cell dataset with Cell-DINO and write the table.

    Writes ``output`` to ``output_dir``: ``CELL_KEY_SCHEMA`` columns (``meta_batch``, the
    json's ``well`` and ``table_row``) plus zero-padded ``emb_0000``..``emb_{D-1}``
    columns. A sample with no ``table_row`` (starcall found no cell table row for it) has no
    key to join on and is skipped with a warning. Progress is shown with tqdm on stderr.

    Parameters
    ----------
    cfg : DictConfig
        Hydra config for :class:`EmbedCellsConfig`.

    Configuration
    -------------
    Override any field on the command line, e.g.::

        python -m fisseq_embeddings_pipeline.embed \\
            output_dir=./out \\
            celldataset=/data/well1_cell_crops_X_224 \\
            batch_stem=experiment1 \\
            checkpoint_path=/data/channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth \\
            device=cpu \\
            'channels=[0,1,2,3]' \\
            apply_mask=true \\
            random_seed=0
    """
    embed_cfg: EmbedCellsConfig = OmegaConf.to_object(cfg)

    output_dir = pathlib.Path(embed_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embed_cfg.output_dir = str(output_dir)
    setup_logging(embed_cfg, "embed")

    logging.info(
        "Embedding cells from %s (arch=%s, checkpoint=%s, device=%s)",
        embed_cfg.celldataset,
        embed_cfg.arch,
        embed_cfg.checkpoint_path,
        embed_cfg.device,
    )

    dataloader = load_embedding_dataloader(embed_cfg)
    model = load_cell_dino(embed_cfg)

    rows = []
    n_cells = n_unkeyed = 0
    # No total: the cell count isn't known until the shards are read. Under Nextflow stderr
    # is .command.err, not a terminal, so refresh once a minute instead of flooding it.
    with tqdm(
        desc="Embedding cells",
        unit="cell",
        mininterval=0.1 if sys.stderr.isatty() else 60,
    ) as progress:
        for keys, crops, masks, metas in dataloader:
            embeddings = embed_batch(model, crops, masks, embed_cfg).cpu().numpy()
            n_dims = embeddings.shape[1]
            emb_cols = [f"emb_{i:04d}" for i in range(n_dims)]
            for meta, emb_row in zip(metas, embeddings):
                if meta["table_row"] is None:
                    n_unkeyed += 1
                    continue
                rows.append(
                    {
                        META_WELL_COL: meta["well"],
                        META_CELL_INDEX_COL: meta["table_row"],
                        **dict(zip(emb_cols, emb_row.tolist())),
                    }
                )
            n_cells += len(keys)
            progress.update(len(keys))

    if n_unkeyed:
        logging.warning(
            "Skipped %d of %d cell(s) with no table_row: they have no row in the "
            "well's cell table to join on.",
            n_unkeyed,
            n_cells,
        )
    if rows:
        out = pl.DataFrame(rows).select(
            pl.lit(embed_cfg.batch_stem).alias(META_BATCH_COL),
            *(
                pl.col(name).cast(dtype)
                for name, dtype in CELL_KEY_SCHEMA.items()
                if name != META_BATCH_COL
            ),
            cs.starts_with("emb_"),
        )
    else:
        out = pl.DataFrame(schema=CELL_KEY_SCHEMA)
    logging.info("Writing %s (%d cells)", embed_cfg.output, out.height)
    out.write_parquet(output_dir / embed_cfg.output)
    logging.info("Done")


if __name__ == "__main__":
    main()
