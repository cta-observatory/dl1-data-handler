"""
This module defines the ``DLDataReader`` subclass ``DLFeatureVectorReader`` that hold the basic reading and processing functionality for feature vector data.
"""

__all__ = [
    "DLFeatureVectorReader",
    "get_feature_vectors",
]

import numpy as np
from astropy.table import Column, Table
from ctapipe.core.traits import (
    Bool,
    CaselessStrEnum,
    List,
    Unicode,
)

from dl1_data_handler.io.reader.base import (
    HDF5_LOCK as lock,
)
from dl1_data_handler.io.reader.base import (
    DLDataReader,
    _group_by_file_and_tel,
)


def get_feature_vectors(dl1_event, prefix, feature_vector_types) -> list:
    """
    Retrieve selected feature vectors from a DL1 event.

    This function processes the DL1 event data to retrieve feature vectors
    based on the specified feature vector types and prefix. It returns a list
    of feature vectors for the selected types, which can be used as input features
    for the neural networks.

    Parameters
    ----------
    dl1_event : astropy.table.Table
        A table containing DL1 event data, including feature vectors for classification,
        energy regression, and geometry/direction regression.
    prefix : str
        A prefix for the feature vector group in the HDF5 file.
    feature_vector_types : list of str
        A list of feature vector types to be loaded from the DL1 data, such as
        ``classification``, ``energy``, and ``geometry``.

    Returns
    -------
    feature_vectors : list of np.ndarray
        A list of feature vectors for the selected types.
    """
    feature_vectors = []
    for feature_vector_type in feature_vector_types:
        feature_vectors.append(
            dl1_event[f"{prefix}_{feature_vector_type}_feature_vectors"]
        )
    return feature_vectors


class DLFeatureVectorReader(DLDataReader):
    """
    A data reader class for handling DL1 feature vector data.

    This class extends the ``DLDataReader`` to specifically handle the reading of
    DL1 feature vectors, obtained from a previous CTLearnModel. It supports the reading
    of both ``telescope``- and ``subarray``-level feature vectors. This reader class only
    supports the reading in stereo mode.
    """

    prefixes = List(
        trait=Unicode(),
        default_value=["CTLearn"],
        allow_none=False,
        help="List of prefixes for the feature vector group in the HDF5 file.",
    ).tag(config=True)

    feature_vector_types = List(
        trait=CaselessStrEnum(
            [
                "classification",
                "energy",
                "geometry",
            ]
        ),
        allow_none=False,
        help=(
            "Set the type of the feature vector to be loaded from the DL1 data. "
            "classification: load feature vectors used for particle classification, "
            "energy: load feature vectors used for energy regression, "
            "geometry: load feature vectors used for geometry/direction regression."
        ),
    ).tag(config=True)

    load_telescope_features = Bool(
        default_value=True,
        help="Set whether to load telescope feature vectors from the DL1 data.",
    ).tag(config=True)

    load_subarray_features = Bool(
        default_value=False,
        help="Set whether to load subarray feature vectors from the DL1 data.",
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
        # Check that the mode is consistent with the feature reader.
        # The feature reader only supports stereo mode.
        if self.mode != "stereo":
            raise ValueError(
                f"'{self.__class__.__name__}' only supports 'stereo' mode. "
                "Please set the mode to 'stereo' or use one of the other subclasses."
            )
        # Check that at least one of the feature vector types is selected
        if not self.load_telescope_features and not self.load_subarray_features:
            raise ValueError(
                "No loading of feature vectors selected. Please set 'load_telescope_features' "
                "and/or 'load_subarray_features' to 'True'."
            )

        # Cache PyTables feature nodes and subarray (obs_id, event_id) -> row index lookups
        self._tel_feature_nodes = {}
        self._subarray_feature_nodes = {}
        self._subarray_row_lookup = {}
        with lock:
            for file_idx, file_handle in enumerate(self._file_handles):
                if self.load_telescope_features:
                    tel_feat_root = file_handle.root.dl1.event.telescope.features
                    for prefix in self.prefixes:
                        prefix_grp = tel_feat_root.__getitem__(prefix)
                        for tel_id in self.tel_ids:
                            tid = int(tel_id)
                            tel_name = f"tel_{tid:03d}"
                            if (
                                f"/dl1/event/telescope/features/{prefix}/{tel_name}"
                                in file_handle
                            ):
                                self._tel_feature_nodes[(file_idx, prefix, tid)] = (
                                    prefix_grp._f_get_child(tel_name)
                                )
                if self.load_subarray_features:
                    sub_feat_root = file_handle.root.dl1.event.subarray.features
                    for prefix in self.prefixes:
                        sub_node = sub_feat_root._f_get_child(prefix)
                        self._subarray_feature_nodes[(file_idx, prefix)] = sub_node
                        if (
                            "obs_id" in sub_node.colnames
                            and "event_id" in sub_node.colnames
                        ):
                            obs_ids = sub_node.col("obs_id")
                            event_ids = sub_node.col("event_id")
                            self._subarray_row_lookup[(file_idx, prefix)] = {
                                (int(o), int(e)): idx
                                for idx, (o, e) in enumerate(zip(obs_ids, event_ids))
                            }

    def _load_features_for_rows(
        self,
        file_indices: np.ndarray,
        table_indices: np.ndarray,
        tel_type_ids: np.ndarray,
        tel_ids: np.ndarray,
        active_mask: np.ndarray | None = None,
        batch_cols: dict | None = None,
    ) -> list[tuple[str, np.ndarray, int]]:
        """Load telescope and/or subarray feature vectors using grouped HDF5 reads."""
        n_total = len(file_indices)
        specs = []

        if active_mask is None:
            active_pos = np.arange(n_total, dtype=np.intp)
        else:
            active_pos = np.flatnonzero(active_mask)

        if self.load_telescope_features:
            n_prefixes = len(self.prefixes)
            n_fv = len(self.feature_vector_types)
            mono_fvs = None

            for file_idx, tel_id, sorted_tidx, batch_pos in _group_by_file_and_tel(
                file_indices, tel_ids, table_indices, active_mask=active_mask
            ):
                for p_idx, prefix in enumerate(self.prefixes):
                    with lock:
                        node = self._tel_feature_nodes[(file_idx, prefix, tel_id)]
                        rows = node.read_coordinates(sorted_tidx)
                    for fv_idx, fv_type in enumerate(self.feature_vector_types):
                        vals = np.asarray(
                            rows[f"{prefix}_tel_{fv_type}_feature_vectors"]
                        )
                        if mono_fvs is None:
                            mono_fvs = np.zeros(
                                (n_total, n_prefixes, n_fv, *vals.shape[1:]),
                                dtype=vals.dtype,
                            )
                        mono_fvs[batch_pos, p_idx, fv_idx] = vals

            if mono_fvs is None:
                # Fallback shape if all rows were inactive
                first_node = next(iter(self._tel_feature_nodes.values()))
                first_col = f"{self.prefixes[0]}_tel_{self.feature_vector_types[0]}_feature_vectors"
                col_dtype = first_node.dtype.fields[first_col][0]
                vec_shape = col_dtype.shape
                base_dtype = (
                    col_dtype.subdtype[0]
                    if col_dtype.subdtype is not None
                    else col_dtype
                )
                mono_fvs = np.zeros(
                    (n_total, n_prefixes, n_fv, *vec_shape), dtype=base_dtype
                )
            specs.append(("mono_feature_vectors", mono_fvs, 7))

        if self.load_subarray_features:
            n_prefixes = len(self.prefixes)
            n_fv = len(self.feature_vector_types)
            stereo_fvs = None
            obs_ids_col = batch_cols.get("obs_id") if batch_cols is not None else None
            event_ids_col = (
                batch_cols.get("event_id") if batch_cols is not None else None
            )

            if len(active_pos) > 0:
                act_files = file_indices[active_pos]
                for file_idx in np.unique(act_files):
                    f_mask = act_files == file_idx
                    pos_in_file = active_pos[f_mask]
                    for p_idx, prefix in enumerate(self.prefixes):
                        lookup = self._subarray_row_lookup.get((int(file_idx), prefix))
                        if (
                            lookup is not None
                            and obs_ids_col is not None
                            and event_ids_col is not None
                        ):
                            sub_indices = np.fromiter(
                                (
                                    lookup[(int(obs_ids_col[p]), int(event_ids_col[p]))]
                                    for p in pos_in_file
                                ),
                                dtype=np.int64,
                                count=len(pos_in_file),
                            )
                        else:
                            sub_indices = table_indices[pos_in_file]
                        unique_sub_idx, inverse = np.unique(
                            sub_indices, return_inverse=True
                        )
                        with lock:
                            sub_node = self._subarray_feature_nodes[
                                (int(file_idx), prefix)
                            ]
                            rows = sub_node.read_coordinates(unique_sub_idx)
                        for fv_idx, fv_type in enumerate(self.feature_vector_types):
                            vals = np.asarray(
                                rows[f"{prefix}_{fv_type}_feature_vectors"]
                            )
                            if stereo_fvs is None:
                                stereo_fvs = np.zeros(
                                    (n_total, n_prefixes, n_fv, *vals.shape[1:]),
                                    dtype=vals.dtype,
                                )
                            stereo_fvs[pos_in_file, p_idx, fv_idx] = vals[inverse]

            if stereo_fvs is None:
                first_node = next(iter(self._subarray_feature_nodes.values()))
                first_col = (
                    f"{self.prefixes[0]}_{self.feature_vector_types[0]}_feature_vectors"
                )
                col_dtype = first_node.dtype.fields[first_col][0]
                vec_shape = col_dtype.shape
                base_dtype = (
                    col_dtype.subdtype[0]
                    if col_dtype.subdtype is not None
                    else col_dtype
                )
                stereo_fvs = np.zeros(
                    (n_total, n_prefixes, n_fv, *vec_shape), dtype=base_dtype
                )
            specs.append(("stereo_feature_vectors", stereo_fvs, 7))

        return specs

    def _append_features(self, batch) -> Table:
        """
        Append previous obtained feature vectors to a given batch as features.

        Parameters
        ----------
        batch : astropy.table.Table
            A table containing ``file_index``, ``table_index``, ``tel_type_id``, and ``tel_id``.

        Returns
        -------
        batch : astropy.table.Table
            The input batch with the appended mono and stereo feature vectors.
        """
        file_indices = np.asarray(batch["file_index"], dtype=np.int64)
        table_indices = np.asarray(batch["table_index"], dtype=np.int64)
        tel_type_ids = np.asarray(batch["tel_type_id"], dtype=np.int64)
        tel_ids = np.asarray(batch["tel_id"], dtype=np.int64)
        active_mask = None if np.all(table_indices >= 0) else (table_indices >= 0)
        batch_cols = {
            c: batch[c].data for c in ("obs_id", "event_id") if c in batch.colnames
        }
        for name, arr, insert_idx in self._load_features_for_rows(
            file_indices,
            table_indices,
            tel_type_ids,
            tel_ids,
            active_mask=active_mask,
            batch_cols=batch_cols,
        ):
            batch.add_column(Column(arr, name=name, copy=False), index=insert_idx)
        return batch

    def _process_example_identifiers(self, example_identifiers) -> Table:
        """No additional labelling or selection of the example identifiers."""
        return example_identifiers
