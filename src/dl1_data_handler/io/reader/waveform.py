"""
This module defines the ``DLDataReader`` subclass ``DLWaveformReader`` that hold the basic reading and processing functionality for calibrated waveform data.
"""

__all__ = [
    "DLWaveformReader",
    "clean_waveform",
    "get_unmapped_waveform",
    "get_unmapped_waveforms_batch",
]

import numpy as np
from astropy.table import Column, Table
from ctapipe.core.traits import (
    CaselessStrEnum,
    Dict,
    Int,
)
from ctapipe.io.datalevels import DataLevel

from dl1_data_handler.io.reader.base import (
    HDF5_LOCK as lock,
)
from dl1_data_handler.io.reader.base import (
    DLDataReader,
    _group_by_file_and_tel,
)


def _crop_waveform_window(
    waveform: np.ndarray, settings: dict, *, axis: int = -1
) -> np.ndarray:
    """Crop ``waveform`` to exact ``seq_length`` samples around ``seq_position``."""
    seq_len = settings["seq_length"]
    readout_len = settings["readout_length"]
    if seq_len >= readout_len:
        return waveform

    if waveform.ndim == 2:
        if settings["seq_position"] == "center":
            sequence_position = readout_len // 2 - 1
        elif settings["seq_position"] == "maximum":
            sequence_position = int(np.argmax(np.sum(waveform, axis=0)))
        else:
            raise ValueError(f"Unsupported seq_position: '{settings['seq_position']}'.")
        start = int(1 + sequence_position - seq_len / 2)
        start = max(0, min(start, readout_len - seq_len))
        return waveform[:, start : start + seq_len]

    # Batched (K, P, T)
    if settings["seq_position"] == "center":
        sequence_position = readout_len // 2 - 1
        start = int(1 + sequence_position - seq_len / 2)
        start = max(0, min(start, readout_len - seq_len))
        return waveform[:, :, start : start + seq_len]
    if settings["seq_position"] == "maximum":
        seq_positions = np.argmax(np.sum(waveform, axis=1), axis=1)
        starts = (1 + seq_positions - seq_len / 2).astype(np.int64)
        starts = np.clip(starts, 0, readout_len - seq_len)
        k_size, n_pix, _ = waveform.shape
        t_offsets = starts[:, None] + np.arange(seq_len)[None, :]
        return waveform[
            np.arange(k_size)[:, None, None],
            np.arange(n_pix)[None, :, None],
            t_offsets[:, None, :],
        ]
    raise ValueError(f"Unsupported seq_position: '{settings['seq_position']}'.")


def get_unmapped_waveform(
    r1_event,
    settings,
    camera_geometry=None,
    dl1_cleaning_mask=None,
) -> np.ndarray:
    """
    Retrieve and process the unmapped waveform from an R1 event.

    Parameters
    ----------
    r1_event : astropy.table.Table or numpy.void or dict
        A table/row containing the R1 event data, including ``waveform`` and ``selected_gain_channel``.
    settings : dict
        Dictionary containing settings for waveform processing.
    camera_geometry : ctapipe.instrument.CameraGeometry, optional
        The geometry of the camera.
    dl1_cleaning_mask : numpy.ndarray, optional
        Array containing the DL1 cleaning mask to be applied to the waveform.

    Returns
    -------
    waveform : np.ndarray
        The processed and optionally cropped waveform data of shape ``(n_pixels, seq_length)``.
    """
    waveform = np.array(r1_event["waveform"], dtype=np.float32, copy=True)
    # Check if camera has one or two gain(s) and apply selection
    if waveform.shape[0] == 1:
        waveform = waveform[0]
    else:
        selected_gain_channel = np.asarray(r1_event["selected_gain_channel"])[:, None]
        waveform = np.where(selected_gain_channel == 0, waveform[0], waveform[1])
    # Apply the transform to recover original floating point values if the file were compressed
    wvf_scale = settings["waveform_scale"]
    wvf_offset = settings["waveform_offset"]
    if wvf_scale not in (0.0, 1.0):
        waveform /= np.float32(wvf_scale)
    if wvf_offset != 0:
        waveform -= np.float32(wvf_offset)
    # Apply the DL1 cleaning mask if selected
    if settings["cleaning_type"] == "image":
        waveform *= np.asarray(dl1_cleaning_mask, dtype=np.float32)[:, None]
    elif settings["cleaning_type"] == "waveform":
        waveform = clean_waveform(waveform, camera_geometry, settings["DBSCAN_params"])
    return _crop_waveform_window(waveform, settings)


def get_unmapped_waveforms_batch(
    rows,
    settings,
    camera_geometry=None,
    dl1_cleaning_masks=None,
) -> np.ndarray:
    """
    Vectorized batch version of :func:`get_unmapped_waveform`.

    Parameters
    ----------
    rows : numpy.ndarray
        Structured array from PyTables ``read_coordinates`` with length ``K``.
    settings : dict
        Waveform processing settings dictionary.
    camera_geometry : ctapipe.instrument.CameraGeometry, optional
        Camera geometry (needed only for ``cleaning_type="waveform"``).
    dl1_cleaning_masks : numpy.ndarray, optional
        Boolean/float mask array of shape ``(K, n_pixels)`` when ``cleaning_type="image"``.

    Returns
    -------
    numpy.ndarray
        Processed waveforms of shape ``(K, n_pixels, seq_length)``, float32.
    """
    waveform = np.array(rows["waveform"], dtype=np.float32, copy=True)
    if waveform.shape[1] == 1:
        waveform = waveform[:, 0, :, :]
    else:
        selected = np.asarray(rows["selected_gain_channel"])[:, :, None]
        waveform = np.where(selected == 0, waveform[:, 0, :, :], waveform[:, 1, :, :])

    wvf_scale = settings["waveform_scale"]
    wvf_offset = settings["waveform_offset"]
    if wvf_scale not in (0.0, 1.0):
        waveform /= np.float32(wvf_scale)
    if wvf_offset != 0:
        waveform -= np.float32(wvf_offset)

    if settings["cleaning_type"] == "image":
        waveform *= np.asarray(dl1_cleaning_masks, dtype=np.float32)[:, :, None]
    elif settings["cleaning_type"] == "waveform":
        for i in range(len(waveform)):
            waveform[i] = clean_waveform(
                waveform[i], camera_geometry, settings["DBSCAN_params"]
            )

    return _crop_waveform_window(waveform, settings)


def clean_waveform(waveform, camera_geometry, DBSCAN_config):
    """DBSCAN-based waveform cleaning (not yet implemented)."""
    raise NotImplementedError("DBSCAN waveform cleaning is not yet implemented.")


class DLWaveformReader(DLDataReader):
    """
    A data reader class for handling R1 calibrated waveform data from telescopes.

    This class extends the ``DLDataReader`` to specifically handle the reading,
    transformation, and mapping of R1 calibrated waveform data. It supports both ``mono``
    and ``stereo`` data loading modes and can perform a cleaning to the waveforms
    if specified.
    """

    sequence_length = Int(
        default_value=None,
        allow_none=True,
        help="Number of waveform samples considered in the selected sequence.",
    ).tag(config=True)

    sequence_position = CaselessStrEnum(
        ["center", "maximum"],
        default_value="center",
        help=(
            "Set where to position the sequence if ``sequence_length`` is selected. "
            "``center``: sequence is extracted around the center of the readout window. "
            "``maximum``: sequence is extracted around the shower maximum. "
        ),
    ).tag(config=True)

    cleaning_type = CaselessStrEnum(
        ["image", "waveform"],
        allow_none=True,
        default_value=None,
        help=(
            "Set whether to apply cleaning of the calibrated waveforms. "
            "Two cleaning types are supported obtained from different data levels."
            "``image``: apply the DL1 cleaning mask to the calibrated waveforms. "
            "``waveform``: perform a digital sum and a DBSCAN clustering on-the-fly. "
        ),
    ).tag(config=True)

    DBSCAN_params = Dict(
        default_value={"eps": 0.5, "min_samples": 5, "metric": "euclidean"},
        allow_none=True,
        help=(
            "Set the DBSCAN clustering parameters for waveform cleaning. "
            "Only required when ``cleaning_type`` is set to ``waveform``. "
            "``eps``: The maximum distance between two samples for one to be considered as in the neighborhood of the other."
            "``min_samples``: The number of samples in a neighborhood for a point to be considered as a core point."
            "``metric``: The metric to use when calculating distance between instances in a feature array."
        ),
    ).tag(config=True)

    data_level = DataLevel.R1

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

        level_name = self.data_level.name.lower()
        first_fh = self.files[self.first_file]
        with lock:
            data_group = getattr(first_fh.root, level_name)
            first_node = None
            for tel_id in self.tel_ids:
                tel_name = f"tel_{int(tel_id):03d}"
                if f"/{level_name}/event/telescope/{tel_name}" in first_fh:
                    first_node = data_group.event.telescope._f_get_child(tel_name)
                    break
            if first_node is None:
                raise OSError(
                    f"No {self.data_level.name} waveform table found for selected telescopes "
                    f"{self.tel_ids} in '{self.first_file}'."
                )
            self.readout_length = int(first_node.coldescrs["waveform"].shape[-1])

        # Set the sequence length to the readout length if not selected
        if self.sequence_length is None:
            self.sequence_length = self.readout_length
        elif self.sequence_length > self.readout_length:
            raise ValueError(
                f"Invalid sequence length '{self.sequence_length}' (must be <= '{self.readout_length}')."
            )

        # Set the input shape based on the selected mode and channel_order
        cam_mapper = self.image_mappers[self.cam_name]
        if self.mode == "mono":
            if cam_mapper.cam_neighbor_array is None:
                h = cam_mapper.image_shape
                self.input_shape = (
                    (self.sequence_length, h, h)
                    if self.channel_order == "channels_first"
                    else (h, h, self.sequence_length)
                )
            else:
                n_pix = cam_mapper.geometry.n_pixels
                self.input_shape = (
                    (self.sequence_length, n_pix)
                    if self.channel_order == "channels_first"
                    else (n_pix, self.sequence_length)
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
                        (n_tels_type, self.sequence_length, h, h)
                        if self.channel_order == "channels_first"
                        else (n_tels_type, h, h, self.sequence_length)
                    )
                else:
                    n_pix = m.geometry.n_pixels
                    input_shape = (
                        (n_tels_type, self.sequence_length, n_pix)
                        if self.channel_order == "channels_first"
                        else (n_tels_type, n_pix, self.sequence_length)
                    )
                self.input_shape[tel_type] = input_shape

        # Construct settings dict for the calibrated waveforms
        base_settings = {
            "cleaning_type": self.cleaning_type,
            "seq_length": self.sequence_length,
            "readout_length": self.readout_length,
            "seq_position": self.sequence_position,
            "DBSCAN_params": self.DBSCAN_params,
            "waveform_scale": 0.0,
            "waveform_offset": 0,
        }

        # Cache PyTables waveform nodes, optional DL1 mask nodes, and per-(file, tel) transforms
        self._waveform_nodes = {}
        self._cleaning_mask_nodes = {}
        self._waveform_settings_map = {}
        self.waveform_settings = None
        with lock:
            for file_idx, file_handle in enumerate(self._file_handles):
                tel_group = getattr(file_handle.root, level_name).event.telescope
                has_dl1_images = (
                    self.cleaning_type == "image"
                    and "dl1" in file_handle.root
                    and "images" in file_handle.root.dl1.event.telescope
                )
                dl1_group = (
                    file_handle.root.dl1.event.telescope.images
                    if has_dl1_images
                    else None
                )
                for tel_id in self.tel_ids:
                    tid = int(tel_id)
                    tel_table = f"tel_{tid:03d}"
                    node_path = f"/{level_name}/event/telescope/{tel_table}"
                    if node_path not in file_handle:
                        continue
                    node = tel_group._f_get_child(tel_table)
                    self._waveform_nodes[(file_idx, tid)] = node
                    if (
                        dl1_group is not None
                        and f"/dl1/event/telescope/images/{tel_table}" in file_handle
                    ):
                        self._cleaning_mask_nodes[(file_idx, tid)] = (
                            dl1_group._f_get_child(tel_table)
                        )
                    attrs = node._v_attrs
                    ws = dict(base_settings)
                    if "CTAFIELD_5_TRANSFORM_SCALE" in attrs:
                        ws["waveform_scale"] = attrs["CTAFIELD_5_TRANSFORM_SCALE"]
                        ws["waveform_offset"] = attrs["CTAFIELD_5_TRANSFORM_OFFSET"]
                    self._waveform_settings_map[(file_idx, tid)] = ws
                    if file_idx == 0 and self.waveform_settings is None:
                        self.waveform_settings = ws
        if self.waveform_settings is None:
            self.waveform_settings = dict(base_settings)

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
        """Load and map waveforms in grouped HDF5 reads and batched mapping."""
        n_total = len(file_indices)
        camera_type = self._camera_types[0]
        mapper = self.image_mappers[camera_type]
        seq_len = self.sequence_length
        n_pixels = mapper.n_pixels
        use_2d = mapper.cam_neighbor_array is None and mapper.index_matrix is None
        if use_2d:
            h = mapper.image_shape
            feat_shape = (
                (seq_len, h, h)
                if self.channel_order == "channels_first"
                else (h, h, seq_len)
            )
        else:
            feat_shape = (
                (seq_len, n_pixels)
                if self.channel_order == "channels_first"
                else (n_pixels, seq_len)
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

        raw_bpt = np.empty((n_active, n_pixels, seq_len), dtype=np.float32)

        for file_idx, tel_id, sorted_tidx, batch_pos in _group_by_file_and_tel(
            file_indices, tel_ids, table_indices, active_mask=active_mask
        ):
            with lock:
                node = self._waveform_nodes[(file_idx, tel_id)]
                rows = node.read_coordinates(sorted_tidx)
                dl1_masks = None
                if self.cleaning_type == "image":
                    mask_node = self._cleaning_mask_nodes.get((file_idx, tel_id))
                    if mask_node is not None:
                        dl1_masks = mask_node.read_coordinates(
                            sorted_tidx, field="image_mask"
                        )
            wvfs = get_unmapped_waveforms_batch(
                rows,
                self._waveform_settings_map[(file_idx, tel_id)],
                mapper.geometry,
                dl1_masks,
            )
            dst_idx = batch_pos if slot_map is None else slot_map[batch_pos]
            raw_bpt[dst_idx] = wvfs

        if use_2d:
            mapped_active = mapper.map_image(raw_bpt, channel_order=self.channel_order)
        elif self.channel_order == "channels_first":
            mapped_active = np.ascontiguousarray(raw_bpt.transpose(0, 2, 1))
        else:
            mapped_active = raw_bpt

        if active_pos is None:
            features = mapped_active
        else:
            features = np.zeros((n_total, *feat_shape), dtype=np.float32)
            features[active_pos] = mapped_active

        return [("features", features, 7)]

    def _append_features(self, batch) -> Table:
        """
        Append waveforms to a given batch as features.

        Parameters
        ----------
        batch : astropy.table.Table
            A table containing ``file_index``, ``table_index``, ``tel_type_id``, and ``tel_id``.

        Returns
        -------
        batch : astropy.table.Table
            The input batch with the appended processed waveforms as features.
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
