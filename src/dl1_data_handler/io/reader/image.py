"""
This module defines the ``DLDataReader`` subclass ``DLImageReader`` that hold the basic reading and processing functionality for image data.
"""

__all__ = [
    "DLImageReader",
    "get_unmapped_image",
    "get_unmapped_images_batch",
]

import numpy as np
from astropy.table import Column, Table
from ctapipe.core.traits import (
    CaselessStrEnum,
    List,
)

from dl1_data_handler.io.reader.base import (
    HDF5_LOCK as lock,
)
from dl1_data_handler.io.reader.base import (
    DLDataReader,
    _group_by_file_and_tel,
)


def _extract_unmapped_channel(
    channel: str,
    base_image: np.ndarray | None,
    base_peak: np.ndarray | None,
    mask: np.ndarray | None,
) -> np.ndarray:
    """Compute one unmapped channel array (1D ``(P,)`` or batched ``(K, P)``)."""
    if "image" in channel:
        out = base_image.copy()
    else:
        if "relative" in channel:
            ref = base_peak * mask if "cleaned" in channel else base_peak
            if ref.ndim == 1:
                nz = ref != 0
                mean_pt = ref[nz].mean() if np.any(nz) else np.float32(0.0)
            else:
                nz = ref != 0
                cnt = nz.sum(axis=1, keepdims=True)
                sum_pt = np.where(nz, ref, np.float32(0.0)).sum(axis=1, keepdims=True)
                mean_pt = np.divide(
                    sum_pt,
                    np.maximum(cnt, 1),
                    out=np.zeros_like(sum_pt),
                    where=cnt > 0,
                )
            out = base_peak - mean_pt
        else:
            out = base_peak.copy()

    if "cleaned" in channel:
        out *= mask
    if "log" in channel:
        valid = out > 0
        out[valid] = np.log10(out[valid])
    return out


def get_unmapped_image(dl1_event, channels, transforms) -> np.ndarray:
    """
    Generate unmapped image from a DL1 event.

    This function processes the DL1 event data to generate an image array
    based on the specified channels and transformation parameters. It handles
    different types of channels such as 'image' and 'peak_time', and
    applies the necessary transformations to recover the original floating
    point values if the file was compressed.

    Parameters
    ----------
    dl1_event : astropy.table.Table or numpy.void or dict
        A row/mapping containing DL1 event data, including ``image``, ``image_mask``,
        and ``peak_time``.
    channels : list of str
        A list of channels to be processed, such as ``image`` and ``peak_time``
        with optional ``cleaned_``-prefix for the cleaned versions of the channels
        and ``relative_``-prefix for the relative peak arrival times. The ``log``-prefix
        can be used to apply a logarithmic transformation to the image data.
    transforms : dict
        A dictionary containing scaling and offset values for image and peak time
        transformations.

    Returns
    -------
    image : np.ndarray
        The processed image data for the specific channels, shape ``(n_pixels, n_channels)``.
    """
    need_image = any("image" in c for c in channels)
    need_peak = any("peak_time" in c for c in channels)
    need_mask = any("cleaned" in c for c in channels)

    base_image = None
    if need_image:
        base_image = np.array(dl1_event["image"], dtype=np.float32, copy=True)
        img_scale = transforms["image_scale"]
        img_offset = transforms["image_offset"]
        if img_scale not in (0.0, 1.0):
            base_image /= np.float32(img_scale)
        if img_offset != 0:
            base_image -= np.float32(img_offset)

    base_peak = None
    if need_peak:
        base_peak = np.array(dl1_event["peak_time"], dtype=np.float32, copy=True)
        pt_scale = transforms["peak_time_scale"]
        pt_offset = transforms["peak_time_offset"]
        if pt_scale not in (0.0, 1.0):
            base_peak /= np.float32(pt_scale)
        if pt_offset != 0:
            base_peak -= np.float32(pt_offset)

    mask = np.asarray(dl1_event["image_mask"], dtype=np.float32) if need_mask else None
    n_pixels = len(base_image) if base_image is not None else len(base_peak)

    image = np.empty((n_pixels, len(channels)), dtype=np.float32)
    for i, channel in enumerate(channels):
        image[:, i] = _extract_unmapped_channel(channel, base_image, base_peak, mask)
    return image


def get_unmapped_images_batch(rows, channels, transforms) -> np.ndarray:
    """
    Vectorized batch version of :func:`get_unmapped_image`.

    Parameters
    ----------
    rows : numpy.ndarray
        Structured array returned by PyTables ``read_coordinates`` with length ``K``.
    channels : list of str
        Requested channel names.
    transforms : dict
        Scaling and offset values for image and peak time decompression.

    Returns
    -------
    numpy.ndarray
        Channel-first unmapped array of shape ``(K, n_channels, n_pixels)``, float32.
    """
    need_image = any("image" in c for c in channels)
    need_peak = any("peak_time" in c for c in channels)
    need_mask = any("cleaned" in c for c in channels)

    base_image = None
    if need_image:
        base_image = np.array(rows["image"], dtype=np.float32, copy=True)
        img_scale = transforms["image_scale"]
        img_offset = transforms["image_offset"]
        if img_scale not in (0.0, 1.0):
            base_image /= np.float32(img_scale)
        if img_offset != 0:
            base_image -= np.float32(img_offset)

    base_peak = None
    if need_peak:
        base_peak = np.array(rows["peak_time"], dtype=np.float32, copy=True)
        pt_scale = transforms["peak_time_scale"]
        pt_offset = transforms["peak_time_offset"]
        if pt_scale not in (0.0, 1.0):
            base_peak /= np.float32(pt_scale)
        if pt_offset != 0:
            base_peak -= np.float32(pt_offset)

    mask = np.asarray(rows["image_mask"], dtype=np.float32) if need_mask else None
    n_rows = len(rows)
    n_pixels = base_image.shape[1] if base_image is not None else base_peak.shape[1]

    out = np.empty((n_rows, len(channels), n_pixels), dtype=np.float32)
    for i, channel in enumerate(channels):
        out[:, i, :] = _extract_unmapped_channel(channel, base_image, base_peak, mask)
    return out


class DLImageReader(DLDataReader):
    """
    A data reader class for handling DL1 image data from telescopes.

    This class extends the ``DLDataReader`` to specifically handle the reading,
    transformation, and mapping of DL1 image data, including integrated charges
    and peak arrival times. It supports both ``mono`` and ``stereo`` data loading modes
    and can apply DL1 cleaning masks to the images if specified.

    Attributes
    ----------
    channels : list of str
        Specifies the input channels to be loaded, such as ``image`` and/or ``peak_time``.
        Also supports ``cleaned_``-prefix for the cleaned versions of the channels and
        ``relative_``-prefix for the relative peak arrival times.
    transforms : dict
        Contains scaling and offset values for image and peak time transformations.
    """

    channels = List(
        trait=CaselessStrEnum(
            [
                "image",
                "log_image",
                "cleaned_image",
                "log_cleaned_image",
                "peak_time",
                "relative_peak_time",
                "cleaned_peak_time",
                "cleaned_relative_peak_time",
            ]
        ),
        default_value=["image", "peak_time"],
        allow_none=False,
        help=(
            "Set the input channels to be loaded from the DL1 event data. "
            "image: integrated charges, "
            "log_image: logarithm of the integrated charges, "
            "cleaned_image: integrated charges cleaned with the DL1 cleaning mask, "
            "log_cleaned_image: logarithm of the integrated charges cleaned with the DL1 cleaning mask, "
            "peak_time: extracted peak arrival times, "
            "relative_peak_time: extracted relative peak arrival times, "
            "cleaned_peak_time: extracted peak arrival times cleaned with the DL1 cleaning mask,"
            "cleaned_relative_peak_time: extracted relative peak arrival times cleaned with the DL1 cleaning mask."
        ),
    ).tag(config=True)

    def __init__(
        self,
        input_url_signal,
        input_url_background=None,
        config=None,
        parent=None,
        **kwargs,
    ):
        super().__init__(
            input_url_signal=input_url_signal,
            input_url_background=input_url_background,
            config=config,
            parent=parent,
            **kwargs,
        )

        # Set the input shape based on the selected mode and channel_order
        n_channels = len(self.channels)
        cam_mapper = self.image_mappers[self.cam_name]
        self._use_2d_mapping = (
            cam_mapper.cam_neighbor_array is None and cam_mapper.index_matrix is None
        )
        if self.mode == "mono":
            if cam_mapper.cam_neighbor_array is None:
                h = cam_mapper.image_shape
                self.input_shape = (
                    (n_channels, h, h)
                    if self.channel_order == "channels_first"
                    else (h, h, n_channels)
                )
            else:
                n_pix = cam_mapper.geometry.n_pixels
                self.input_shape = (
                    (n_channels, n_pix)
                    if self.channel_order == "channels_first"
                    else (n_pix, n_channels)
                )

        elif self.mode == "stereo":
            self.input_shape = {}
            for tel_type in self.selected_telescopes:
                camera_name = super()._get_camera_type(tel_type)
                n_tels_type = len(self.subarray.get_tel_ids_for_type(tel_type))
                m = self.image_mappers[camera_name]
                if m.cam_neighbor_array is None:
                    h = m.image_shape
                    input_shape = (
                        (n_tels_type, n_channels, h, h)
                        if self.channel_order == "channels_first"
                        else (n_tels_type, h, h, n_channels)
                    )
                else:
                    n_pix = m.geometry.n_pixels
                    input_shape = (
                        (n_tels_type, n_channels, n_pix)
                        if self.channel_order == "channels_first"
                        else (n_tels_type, n_pix, n_channels)
                    )
                self.input_shape[tel_type] = input_shape

        # Cache PyTables image nodes and per-(file, tel) compression transforms
        self._image_nodes = {}
        self._transforms_map = {}
        default_transforms = {
            "image_scale": 0.0,
            "image_offset": 0,
            "peak_time_scale": 0.0,
            "peak_time_offset": 0,
        }
        self.transforms = None
        with lock:
            for file_idx, file_handle in enumerate(self._file_handles):
                images_group = file_handle.root.dl1.event.telescope.images
                for tel_id in self.tel_ids:
                    tid = int(tel_id)
                    tel_table = f"tel_{tid:03d}"
                    node_path = f"/dl1/event/telescope/images/{tel_table}"
                    if node_path not in file_handle:
                        continue
                    node = images_group._f_get_child(tel_table)
                    self._image_nodes[(file_idx, tid)] = node
                    attrs = node._v_attrs
                    tr = dict(default_transforms)
                    if "CTAFIELD_3_TRANSFORM_SCALE" in attrs:
                        tr["image_scale"] = attrs["CTAFIELD_3_TRANSFORM_SCALE"]
                        tr["image_offset"] = attrs["CTAFIELD_3_TRANSFORM_OFFSET"]
                    if "CTAFIELD_4_TRANSFORM_SCALE" in attrs:
                        tr["peak_time_scale"] = attrs["CTAFIELD_4_TRANSFORM_SCALE"]
                        tr["peak_time_offset"] = attrs["CTAFIELD_4_TRANSFORM_OFFSET"]
                    self._transforms_map[(file_idx, tid)] = tr
                    if file_idx == 0 and self.transforms is None:
                        self.transforms = tr
        if self.transforms is None:
            self.transforms = dict(default_transforms)

        # If "HexagonalPatchMapper" retrieve the neighbor array of the complete camera.
        if cam_mapper.cam_neighbor_array is not None:
            self.neighbor_array = cam_mapper.cam_neighbor_array
        else:
            self.neighbor_array = None

    def _load_features_for_rows(
        self,
        file_indices: np.ndarray,
        table_indices: np.ndarray,
        tel_type_ids: np.ndarray,
        tel_ids: np.ndarray,
        active_mask: np.ndarray | None = None,
        batch_cols: dict | None = None,
    ) -> list[tuple[str, np.ndarray, int]]:
        """Load and map DL1 images in grouped HDF5 reads and batched mapping."""
        n_total = len(file_indices)
        camera_type = self._camera_types[0]
        mapper = self.image_mappers[camera_type]
        n_channels = len(self.channels)
        n_pixels = mapper.n_pixels
        use_2d = mapper.cam_neighbor_array is None and mapper.index_matrix is None
        if use_2d:
            h = mapper.image_shape
            feat_shape = (
                (n_channels, h, h)
                if self.channel_order == "channels_first"
                else (h, h, n_channels)
            )
        else:
            feat_shape = (
                (n_channels, n_pixels)
                if self.channel_order == "channels_first"
                else (n_pixels, n_channels)
            )

        if n_total == 0:
            return [("features", np.empty((0, *feat_shape), dtype=np.float32), 7)]

        if active_mask is None:
            n_active = n_total
            active_pos = None
            slot_map = None
        else:
            active_pos = np.flatnonzero(active_mask)
            n_active = len(active_pos)
            if n_active == 0:
                return [
                    ("features", np.zeros((n_total, *feat_shape), dtype=np.float32), 7)
                ]
            slot_map = np.empty(n_total, dtype=np.intp)
            slot_map[active_pos] = np.arange(n_active, dtype=np.intp)

        raw_bcp = np.empty((n_active, n_channels, n_pixels), dtype=np.float32)

        for file_idx, tel_id, sorted_tidx, batch_pos in _group_by_file_and_tel(
            file_indices, tel_ids, table_indices, active_mask=active_mask
        ):
            with lock:
                node = self._image_nodes[(file_idx, tel_id)]
                rows = node.read_coordinates(sorted_tidx)
            imgs_kcp = get_unmapped_images_batch(
                rows, self.channels, self._transforms_map[(file_idx, tel_id)]
            )
            dst_idx = batch_pos if slot_map is None else slot_map[batch_pos]
            raw_bcp[dst_idx] = imgs_kcp

        if use_2d:
            mapped_active = mapper.map_images_channel_first(
                raw_bcp, channel_order=self.channel_order
            )
        elif self.channel_order == "channels_first":
            mapped_active = raw_bcp
        else:
            mapped_active = np.ascontiguousarray(raw_bcp.transpose(0, 2, 1))

        if active_pos is None:
            features = mapped_active
        else:
            features = np.zeros((n_total, *feat_shape), dtype=np.float32)
            features[active_pos] = mapped_active

        return [("features", features, 7)]

    def _append_features(self, batch) -> Table:
        """
        Append images to a given batch as features.

        Parameters
        ----------
        batch : astropy.table.Table
            A table containing ``file_index``, ``table_index``, ``tel_type_id``, and ``tel_id``.

        Returns
        -------
        batch : astropy.table.Table
            The input batch with the appended processed images as features.
        """
        file_indices = np.asarray(batch["file_index"], dtype=np.int64)
        table_indices = np.asarray(batch["table_index"], dtype=np.int64)
        tel_type_ids = np.asarray(batch["tel_type_id"], dtype=np.int64)
        tel_ids = np.asarray(batch["tel_id"], dtype=np.int64)
        active_mask = None if np.all(table_indices >= 0) else (table_indices >= 0)
        for name, arr, insert_idx in self._load_features_for_rows(
            file_indices,
            table_indices,
            tel_type_ids,
            tel_ids,
            active_mask=active_mask,
        ):
            batch.add_column(Column(arr, name=name, copy=False), index=insert_idx)
        return batch

    def _process_example_identifiers(self, example_identifiers) -> Table:
        """No additional labelling or selection of the example identifiers."""
        return example_identifiers
