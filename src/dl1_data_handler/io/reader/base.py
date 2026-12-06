"""
This module defines the ``DLDataReader`` (abstract base class) and ``TableQualityQuery`` classes that hold the basic reading and processing functionality for Deep Learning (DL) analyses.
"""

__all__ = [
    "HDF5_LOCK",
    "DLDataReader",
    "ProcessType",
    "TableQualityQuery",
]

import threading
import weakref
from abc import abstractmethod
from collections import OrderedDict
from enum import Enum

import numpy as np
import tables
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.table import (
    Column,
    Table,
    join,
    unique,
    vstack,
)
from astropy.time import Time
from ctapipe.coordinates import CameraFrame, NominalFrame
from ctapipe.core import Component, QualityQuery
from ctapipe.core.traits import (
    Bool,
    CaselessStrEnum,
    CInt,
    Dict,
    Int,
    IntTelescopeParameter,
    List,
    Set,
    TelescopeParameter,
    Unicode,
    UseEnum,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.instrument.optics import FocalLengthKind
from ctapipe.io import read_table
from ctapipe.io.metadata import read_ctao_metadata
from traitlets import TraitError

from dl1_data_handler.core import ImageMapper

# Reference (dummy) time to insert in the SkyCoord object as the default time
LST_EPOCH = Time("2018-10-01T00:00:00", scale="utc")

HDF5_LOCK = threading.Lock()
lock = HDF5_LOCK


def _close_file_handles(files_dict: OrderedDict) -> None:
    """Close all open PyTables file handles in ``files_dict`` safely."""
    with HDF5_LOCK:
        for file_handle in list(files_dict.values()):
            if getattr(file_handle, "isopen", False):
                file_handle.close()


def _group_by_file_and_tel(
    file_indices: np.ndarray,
    tel_ids: np.ndarray,
    table_indices: np.ndarray,
    active_mask: np.ndarray | None = None,
):
    """
    Yield ``(file_idx, tel_id, sorted_table_indices, batch_positions)`` grouped by
    ``(file_idx, tel_id)`` and sorted by ``table_index`` for sequential HDF5 reads.
    """
    if active_mask is not None:
        active_pos = np.flatnonzero(active_mask)
        if len(active_pos) == 0:
            return
        f_act = file_indices[active_pos]
        t_act = tel_ids[active_pos]
        idx_act = table_indices[active_pos]
    else:
        n = len(file_indices)
        if n == 0:
            return
        active_pos = np.arange(n, dtype=np.intp)
        f_act = file_indices
        t_act = tel_ids
        idx_act = table_indices

    # Sort lexicographically by (file_idx, tel_id, table_idx)
    order = np.lexsort((idx_act, t_act, f_act))
    s_f = f_act[order]
    s_t = t_act[order]
    s_idx = idx_act[order]
    s_pos = active_pos[order]

    splits = np.flatnonzero((s_f[1:] != s_f[:-1]) | (s_t[1:] != s_t[:-1])) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(order)]))
    for start, end in zip(starts, ends):
        yield (
            int(s_f[start]),
            int(s_t[start]),
            s_idx[start:end],
            s_pos[start:end],
        )


class ProcessType(Enum):
    Observation = "Observation"
    Simulation = "ObservationSim"


class TableQualityQuery(QualityQuery):
    """Quality criteria for table-wise dl1b parameters."""

    quality_criteria = List(
        default_value=[
            ("> 50 phe", "hillas_intensity > 50"),
            # ("Positive width", "hillas_width > 0"),
            # ("> 3 pixels", "morphology_n_pixels > 3"),
        ],
        allow_none=True,
        help=QualityQuery.quality_criteria.help,
    ).tag(config=True)


class DLDataReader(Component):
    """
    Base component for reading and processing data from ctapipe HDF5 files for Deep Learning (DL) analyses.

    This class handles the initialization and configuration of the data reader, including setting up quality criteria,
    managing input files, and extracting relevant information from the data files. It supports both observational and
    simulation data, and can operate in ``mono`` and ``stereo`` modes.

    Attributes
    ----------
    quality_query : TableQualityQuery
        An instance of TableQualityQuery to apply quality criteria to the data.
    files : OrderedDict
        A dictionary of filename:file_handle pairs for the input files.
    first_file : str
        The first file in the list of input files, which is used as reference.
    ctao_metadata : ctao_datamodel.models.dataproducts.Product or tables.attributeset.AttributeSet
        Metadata from the first input file.
        With ctapipe v0.33.0 or later, this is a data product instance of the ctao_datamodel package;
        with older versions, it is an attribute set of the HDF5 file.
    process_type : enum
        The type of data processing (i.e. ``ProcessType.Observation`` or ``ProcessType.Simulation``).
    data_format_version : str
        The version of the ctapipe data format.
    subarray : SubarrayDescription
        The description of the subarray.
    tel_ids : list
        List of telescope IDs in the subarray.
    selected_telescopes : dict
        Dictionary of selected telescopes by type.
    tel_type : str
        The type of telescope (used in mono mode).
    image_mappers : dict
        Dictionary of ImageMapper instances for different telescope types.
    telescope_pointings : dict
        Dictionary of telescope pointings.
    tel_trigger_table : Table
        Table of telescope triggers.
    dl1b_parameter_colnames : list
        List of all column names for the DL1b parameter table.
    example_identifiers : list
        List of example identifiers for the dataset.
    class_weight : dict
        Dictionary of class weights for balancing the dataset.

    Parameters
    ----------
    config : traitlets.loader.Config, optional
        Configuration specified by config file or cmdline arguments.
        Used to set traitlet values.
        This is mutually exclusive with passing a ``parent``.
    parent : ctapipe.core.Component or ctapipe.core.Tool, optional
        Parent of this component in the configuration hierarchy,
        this is mutually exclusive with passing ``config``.
    **kwargs : dict
        Additional keyword arguments.

    Methods
    -------
    generate_mono_batch(batch_indices)
        Generate a batch of mono events from list of indices.
    generate_stereo_batch(batch_indices)
        Generate a batch of stereo events from list of indices.
    get_tel_pointing(file, tel_id)
        Retrieve the telescope pointing information for the specified telescope ID.
    close_files()
        Close all open files.
    """

    mode = CaselessStrEnum(
        ["mono", "stereo"],
        default_value="mono",
        help=(
            "Set data loading mode. "
            "``mono``: single images of one telescope type "
            "``stereo``: events including multiple telescope types "
        ),
    ).tag(config=True)

    channel_order = CaselessStrEnum(
        ["channels_last", "channels_first"],
        default_value="channels_last",
        help=(
            "Channel ordering of mapped 2D output tensors. "
            "``channels_last`` produces (H, W, C) (Keras default); "
            "``channels_first`` produces (C, H, W) (PyTorch native)."
        ),
    ).tag(config=True)

    skip_incompatible_files = Bool(
        default_value=False,
        help="Skip files that are not compatible to the reference instead of raising an error",
    ).tag(config=True)

    subarray_check = CaselessStrEnum(
        values=["equality", "telescopes", "disabled"],
        default_value="equality",
        help=(
            "Specify the level of subarray compatibility checking between files. "
            "'equality' enforces strict equality of subarray descriptions. "
            "'telescopes' performs a looser check based on telescope IDs only. "
            "'disabled' disables subarray compatibility checks entirely. "
        ),
    ).tag(config=True)

    allowed_tel_types = List(
        default_value=None,
        allow_none=True,
        help=(
            "List of allowed tel_types, others will be ignored. "
            "If None, all telescope types in the input stream "
            "will be included restricted by trait ``allowed_tels``"
        ),
    ).tag(config=True)

    allowed_tels = Set(
        trait=CInt(),
        default_value=None,
        allow_none=True,
        help=(
            "List of allowed tel_ids, others will be ignored. "
            "If None, all telescopes in the input stream "
            "will be included restricted by trait ``allowed_tel_types``"
        ),
    ).tag(config=True)

    image_mapper_type = TelescopeParameter(
        trait=Unicode(),
        default_value="BilinearMapper",
        allow_none=True,
        help=(
            "Instances of ``ImageMapper`` transforming a raw 1D vector into a 2D image. "
            "Different mapping methods can be selected for each telescope type."
        ),
    ).tag(config=True)

    focal_length_choice = UseEnum(
        FocalLengthKind,
        default_value=FocalLengthKind.EFFECTIVE,
        help=(
            "If both nominal and effective focal lengths are available in the"
            " SimTelArray file, which one to use for the `~ctapipe.coordinates.CameraFrame`"
            " attached to the `~ctapipe.instrument.CameraGeometry` instances in"
            " the `~ctapipe.instrument.SubarrayDescription`, which will be used in"
            " CameraFrame to TelescopeFrame coordinate transforms. "
            " The 'nominal' focal length is the one used during "
            " the simulation, the 'effective' focal length is computed using specialized "
            " ray-tracing from a point light source"
        ),
    ).tag(config=True)

    force_dl1_lookup = Bool(
        default_value=False,
        allow_none=True,
        help=(
            "Force to retrieve the table indices from the DL1 image table. "
            "Usually the table indices can be retrieved from the DL1 parameter table. "
            "In case a scrict ordering can not be guaranteed, the DL1 image table "
            "has to be used to retrieve the table indices. This results in a "
            "significantly slower initializing."
        ),
    ).tag(config=True)

    min_telescopes = Int(
        default_value=1,
        help=(
            "Minimum number of telescopes required globally after ``TableQualityQuery``. "
            "Events with fewer telescopes will be filtered out completely. "
            "In ``stereo`` mode, this must not exceed the number of selected telescopes."
        ),
    ).tag(config=True)

    min_telescopes_of_type = IntTelescopeParameter(
        default_value=0,
        help=(
            "Minimum number of telescopes required for a specific type after ``TableQualityQuery``. "
            "In events with fewer telescopes of that type, "
            "those telescopes will be removed from the array event. "
            "This might result in the event not fulfilling ``min_telescopes`` anymore "
            "and thus being filtered completely. "
            "Requires mode to be ``stereo``. "
        ),
    ).tag(config=True)

    # Column of the example identifiers with the class (1 signal, 0 background)
    # used to count the examples for the class weights.
    class_column = "true_shower_primary_class"

    def __init__(
        self,
        input_url_signal,
        input_url_background=None,
        config=None,
        parent=None,
        **kwargs,
    ):
        super().__init__(config=config, parent=parent, **kwargs)

        if not input_url_signal:
            raise TraitError("The 'input_url_signal' list cannot be empty.")

        # Initialize the Table data quality query
        self.quality_query = TableQualityQuery(parent=self)

        # Construct dict of filename:file_handle pairs of an ordered file list
        self.input_url_signal = list(input_url_signal)
        self.input_url_background = (
            list(input_url_background) if input_url_background else []
        )
        self.files = OrderedDict()
        # Use weakref.finalize so deleting the reader releases memory and closes files
        self._finalizer = weakref.finalize(self, _close_file_handles, self.files)
        file_list = (
            self.input_url_signal + self.input_url_background
            if self.input_url_background
            else self.input_url_signal
        )
        for filename in np.sort(file_list):
            filename = str(filename)
            with HDF5_LOCK:
                self.files[filename] = tables.open_file(filename, mode="r")
        self.first_file = next(iter(self.files))
        # Load CTAO metadata from the first file as a reference
        self.ctao_metadata = read_ctao_metadata(self.first_file)
        self.process_type = ProcessType(self.ctao_metadata.data.type)
        self.data_format_version = self.ctao_metadata.model.version
        # Check for the minimum ctapipe data format version (v6.0.0) for MC sims
        if (
            self.process_type == ProcessType.Simulation
            and int(self.data_format_version.split(".")[0].replace("v", "")) < 6
        ):
            raise OSError(
                f"Provided ctapipe data format version is '{self.data_format_version}' (must be >= v.6.0.0 for Simulation)."
            )
        # Check for the minimum ctapipe data format version (v5.0.0) for real observational data
        if (
            self.process_type == ProcessType.Observation
            and int(self.data_format_version.split(".")[0].replace("v", "")) < 5
        ):
            raise OSError(
                f"Provided ctapipe data format version is '{self.data_format_version}' (must be >= v.5.0.0 for Observation)."
            )
        # Check for real data processing that only a single file is provided.
        if self.process_type == ProcessType.Observation and len(self.files) != 1:
            raise ValueError(
                f"When processing real observational data, please provide a single file (currently: '{len(self.files)}')."
            )
        # Set the paths for the telescope and subarray trigger tables based on the data format version
        self.tel_trigger_table_path = "dl1/event/telescope/trigger"
        self.subarray_trigger_table_path = "dl1/event/subarray/trigger"
        if int(self.data_format_version.split(".")[0].replace("v", "")) >= 8:
            self.tel_trigger_table_path = "dl0/event/telescope/trigger"
            self.subarray_trigger_table_path = "dl0/event/subarray/trigger"

        # Set up the subarray using the already-open reference handle
        with HDF5_LOCK:
            self.subarray = SubarrayDescription.from_hdf(
                self.files[self.first_file],
                focal_length_choice=self.focal_length_choice,
            )
        selected_tel_ids = None
        if self.allowed_tels is not None:
            selected_tel_ids = np.array(list(self.allowed_tels), dtype=np.int16)
        else:
            if self.allowed_tel_types is not None:
                selected_tel_ids = np.ravel(
                    [
                        np.array(self.subarray.get_tel_ids_for_type(str(tel_type)))
                        for tel_type in self.allowed_tel_types
                    ]
                )

        # Filter subarray by selected telescopes
        if selected_tel_ids is not None:
            self.subarray = self.subarray.select_subarray(selected_tel_ids)
        self.tel_ids = self.subarray.tel_ids
        # Copy the pixel rotation of the camera geometry for each telescope of the subarray
        # in a variable since the ImageMapper will derotate the pixels. The pixel rotation
        # is needed to create a rotated camera frame in order to transform the true Alt/Az
        # coordinates to correct camera coordinate offsets.
        self.pix_rotation = {}
        for tel_id in self.tel_ids:
            self.pix_rotation[tel_id] = self.subarray.tel[
                tel_id
            ].camera.geometry.pix_rotation
        self.selected_telescopes = {}
        for tel_type in self.subarray.telescope_types:
            # If is needed here for some sims where the same tel_type is stored twice
            if str(tel_type) not in self.selected_telescopes:
                self.selected_telescopes[str(tel_type)] = np.array(
                    self.subarray.get_tel_ids_for_type(str(tel_type))
                )

        # Check if only one telescope type is selected for any subclass except the 'DLFeatureVectorReader'
        if (
            self.__class__.__name__ != "DLFeatureVectorReader"
            and len(self.selected_telescopes) > 1
        ):
            raise ValueError(
                f"'{self.__class__.__name__}' do not support multiple telescope types: '{self.selected_telescopes}'. "
                "Please select only one telescope type or perform the event reconstruction with multiple telescope "
                "types using the 'DLFeatureVectorReader' subclass. Beforehand, the feature vectors have to be appended "
                "to the DL1 data files using '$ ctlearn-predict-model --dl1-features ...'."
            )
        # Check that at least two telescopes are selected in stereo mode
        n_selected_tels = sum(
            len(tel_ids) for tel_ids in self.selected_telescopes.values()
        )
        if self.mode == "stereo" and n_selected_tels < 2:
            raise ValueError(
                f"Stereo mode requires at least two selected telescopes (currently: '{n_selected_tels}'). "
                "Please select more telescopes or use the mono mode."
            )
        if self.mode == "stereo" and n_selected_tels < self.min_telescopes:
            raise ValueError(
                f"Configured min_telescopes is {self.min_telescopes}, "
                f"but there are only {n_selected_tels} selected telescopes. "
                "Select more telescopes or reduce min_telescopes."
            )
        # Check that all remaining files have compatible SubarrayDescriptions
        if self.subarray_check != "disabled":
            for filename, file_handle in list(self.files.items())[1:]:
                with HDF5_LOCK:
                    subarray = SubarrayDescription.from_hdf(
                        file_handle, focal_length_choice=self.focal_length_choice
                    )
                # Filter subarray by selected telescopes
                if selected_tel_ids is not None:
                    subarray = subarray.select_subarray(self.tel_ids)
                # Check if the subarray matches the reference
                subarrays_match = (
                    subarray.__eq__(self.subarray)
                    if self.subarray_check == "equality"
                    else SubarrayDescription.check_matching_subarrays(
                        [self.subarray, subarray]
                    )
                )
                if not subarrays_match:
                    message = f"Subarray description of file '{filename}' does not match the reference subarray description."
                    if self.skip_incompatible_files:
                        self.log.warning(f"Skipping '{filename}'. {message}")
                        with HDF5_LOCK:
                            if getattr(file_handle, "isopen", False):
                                file_handle.close()
                        del self.files[filename]
                    else:
                        raise ValueError(message)

        # Fast cached lookups used during initialization and batch generation
        self._file_list = list(self.files.keys())
        self._file_handles = list(self.files.values())
        self._signal_url_set = {str(url) for url in self.input_url_signal}
        self._tel_type_list = list(self.selected_telescopes.keys())
        self._camera_types = [self._get_camera_type(t) for t in self._tel_type_list]
        self._param_nodes = {}
        self._tel_trigger_table = None
        self._subarray_trigger_table = None

        # Set the telescope type and camera name as class attributes for mono mode for convenience
        # FIXME Make image mapper not a dict because we only need one since we do not select multiple telescope types for image/wvf reading
        self.tel_type = self._tel_type_list[0]
        self.cam_name = self._camera_types[0]
        # Initialize the ImageMapper with the pixel positions and mapping settings
        # TODO: Find a better way for passing the configuration
        self.image_mappers = {}
        cam_geom = {}
        if self.image_mapper_type is not None:
            for i, camera_type in enumerate(self.subarray.camera_types):
                camera_name = self._get_camera_type(camera_type.name)
                if camera_type.name == "UNKNOWN-7987PX":
                    self.subarray.camera_types[i].name = "AdvCamSiPM"
                    self.subarray.camera_types[i].geometry.name = "AdvCamSiPM"
                    self.subarray.camera_types[i].readout.name = "AdvCamSiPM"
                if camera_name not in cam_geom:
                    cam_geom[camera_name] = camera_type.geometry
                    for scope, tel_type, name in self.image_mapper_type:
                        if scope == "type" and camera_name in tel_type:
                            self.image_mappers[camera_name] = ImageMapper.from_name(
                                name,
                                geometry=cam_geom[camera_name],
                                subarray=self.subarray,
                                parent=self,
                            )
                        if tel_type == "*" and camera_name not in self.image_mappers:
                            self.image_mappers[camera_name] = ImageMapper.from_name(
                                name,
                                geometry=cam_geom[camera_name],
                                subarray=self.subarray,
                                parent=self,
                            )

        # Telescope pointings
        self.telescope_pointings = {}
        if self.process_type == ProcessType.Observation:
            for tel_id in self.tel_ids:
                with HDF5_LOCK:
                    # Read the telescope pointing information from the dl0/dl1 monitoring tables.
                    # dl1 monitoring table has priority.
                    if self.files[self.first_file].__contains__(
                        f"/dl0/monitoring/telescope/pointing/tel_{tel_id:03d}"
                    ):
                        self.telescope_pointings[f"tel_{tel_id:03d}"] = read_table(
                            self.files[self.first_file],
                            f"/dl0/monitoring/telescope/pointing/tel_{tel_id:03d}",
                        )
                    if self.files[self.first_file].__contains__(
                        f"/dl1/monitoring/telescope/pointing/tel_{tel_id:03d}"
                    ):
                        self.telescope_pointings[f"tel_{tel_id:03d}"] = read_table(
                            self.files[self.first_file],
                            f"/dl1/monitoring/telescope/pointing/tel_{tel_id:03d}",
                        )
                    # Break if no pointing information is available
                    if not self.files[self.first_file].__contains__(
                        f"/dl0/monitoring/telescope/pointing/tel_{tel_id:03d}"
                    ) and not self.files[self.first_file].__contains__(
                        f"/dl1/monitoring/telescope/pointing/tel_{tel_id:03d}"
                    ):
                        raise OSError(
                            f"Telescope pointing information for telescope '{tel_id}' is not available "
                            f"in the dl0/dl1 monitoring tables of file '{self.first_file}'."
                        )

        # Image parameters (DL1b): read column names from node metadata without loading rows
        first_fh = self.files[self.first_file]
        param_node = None
        with HDF5_LOCK:
            for tel_id in self.tel_ids:
                node_path = f"/dl1/event/telescope/parameters/tel_{tel_id:03d}"
                if node_path in first_fh:
                    param_node = first_fh.get_node(node_path)
                    break
            if param_node is None:
                raise OSError(
                    f"No DL1b parameter table found for selected telescopes {self.tel_ids} "
                    f"in '{self.first_file}'."
                )
            self.dl1b_parameter_colnames = list(param_node.colnames)

        # Columns to keep in the example identifiers
        # This are the basic columns one need to do a
        # conventional IACT analysis with CNNs
        self.example_ids_keep_columns = ["table_index", "obs_id", "event_id", "tel_id"]
        if self.process_type == ProcessType.Simulation:
            self.example_ids_keep_columns.extend(
                [
                    "true_energy",
                    "true_shower_primary_id",
                    "true_az",
                    "telescope_pointing_azimuth",
                    "true_alt",
                    "telescope_pointing_altitude",
                    "cam_coord_offset_x",
                    "cam_coord_offset_y",
                    "cam_coord_distance",
                    "true_core_x",
                    "true_core_y",
                    "true_h_first_int",
                    "true_x_max",
                ]
            )
        elif self.process_type == ProcessType.Observation:
            self.example_ids_keep_columns.extend(["time", "event_type"])

        # Construct the example identifiers
        if self.mode == "mono":
            self._construct_mono_example_identifiers()
        elif self.mode == "stereo":
            self._construct_stereo_example_identifiers()

        # Check that the signal and background populations have different particle types
        if self.process_type == ProcessType.Simulation and self.input_url_background:
            self._check_signal_background_particle_types()

        # Handling the class weights calculation.
        # Scaling by total/2 helps keep the loss to a similar magnitude.
        # The sum of the weights of all examples stays the same.
        # The class weights are only computed when there are examples of both classes.
        self.class_weight = None
        if (
            self.process_type == ProcessType.Simulation
            and self.n_signal_events > 0
            and self.n_bkg_events > 0
        ):
            self.class_weight = {
                0: (1.0 / self.n_bkg_events) * (self.get_n_events() / 2.0),
                1: (1.0 / self.n_signal_events) * (self.get_n_events() / 2.0),
            }

    def _check_signal_background_particle_types(self):
        """
        Check that the signal and background populations have different particle types.

        Raises
        ------
        ValueError
            If the same particle type (``true_shower_primary_id``) is present in the
            signal and the background input files.
        """
        is_signal = self.example_identifiers["true_shower_primary_class"] == 1
        primary_ids = self.example_identifiers["true_shower_primary_id"]
        shared_primary_ids = np.intersect1d(
            np.unique(primary_ids[is_signal]), np.unique(primary_ids[~is_signal])
        )
        if len(shared_primary_ids) > 0:
            raise ValueError(
                f"The signal and background input files share the particle type(s) "
                f"'{shared_primary_ids.tolist()}' (true_shower_primary_id). Please provide "
                "different particle types for the signal and background populations."
            )

    def _get_camera_type(self, tel_type):
        """Extract the camera type from the telescope type string."""
        if tel_type.split("_")[-1] == "UNKNOWN-7987PX":
            return "AdvCamSiPM"
        else:
            return tel_type.split("_")[-1]

    def get_n_events(self):
        """Return the number of events in the dataset."""
        if self.mode == "mono":
            return len(self.example_identifiers)
        elif self.mode == "stereo":
            return len(self.unique_example_identifiers)

    @property
    def tel_trigger_table(self):
        """Lazy-loaded telescope trigger table from the reference file."""
        if self._tel_trigger_table is None:
            with HDF5_LOCK:
                self._tel_trigger_table = read_table(
                    self.files[self.first_file],
                    self.tel_trigger_table_path,
                )
        return self._tel_trigger_table

    @tel_trigger_table.setter
    def tel_trigger_table(self, value):
        self._tel_trigger_table = value

    @property
    def subarray_trigger_table(self):
        """Lazy-loaded subarray trigger table from the reference file."""
        if self._subarray_trigger_table is None:
            with HDF5_LOCK:
                self._subarray_trigger_table = read_table(
                    self.files[self.first_file],
                    self.subarray_trigger_table_path,
                )
        return self._subarray_trigger_table

    @subarray_trigger_table.setter
    def subarray_trigger_table(self, value):
        self._subarray_trigger_table = value

    def close_files(self) -> None:
        """Close all open HDF5 file handles held by this reader."""
        if hasattr(self, "_finalizer"):
            self._finalizer()
        if hasattr(self, "_param_nodes"):
            self._param_nodes.clear()

    def close(self) -> None:
        """Alias for :meth:`close_files`."""
        self.close_files()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_files()
        return False

    def _read_dl1_image_index_table(self, file_handle, tel_id: int) -> Table:
        """Read only key columns from the DL1 image table for ``force_dl1_lookup``."""
        with HDF5_LOCK:
            img_node = file_handle.get_node(
                f"/dl1/event/telescope/images/tel_{tel_id:03d}"
            )
            dl1_tel_table = Table(
                {
                    "obs_id": img_node.col("obs_id"),
                    "event_id": img_node.col("event_id"),
                    "tel_id": img_node.col("tel_id"),
                }
            )
        dl1_tel_table.add_column(
            np.arange(len(dl1_tel_table)), name="table_index", index=0
        )
        return unique(dl1_tel_table, keys=["obs_id", "event_id", "tel_id"])

    @staticmethod
    def _array_pointing_from_sim_run(sim_run_table: Table) -> Table:
        """Extract array pointing columns from an already-read simulation run table."""
        return Table(
            {
                "obs_id": sim_run_table["obs_id"],
                "pointing_altitude": sim_run_table["min_alt"],
                "pointing_azimuth": sim_run_table["min_az"],
            }
        )

    @staticmethod
    def _filter_min_multiplicity(table: Table, min_count: int) -> Table:
        """Keep only events with at least ``min_count`` rows using vectorized group counts."""
        if min_count <= 1 or len(table) == 0:
            return table
        grouped = table.group_by(["obs_id", "event_id"])
        counts = np.diff(grouped.groups.indices)
        return grouped[np.repeat(counts >= min_count, counts)]

    def _get_param_node(self, file_idx: int, tel_id: int):
        """Return cached PyTables parameter node for ``(file_idx, tel_id)``."""
        key = (file_idx, tel_id)
        node = self._param_nodes.get(key)
        if node is None:
            node = self._file_handles[
                file_idx
            ].root.dl1.event.telescope.parameters._f_get_child(f"tel_{tel_id:03d}")
            self._param_nodes[key] = node
        return node

    def _construct_mono_example_identifiers(self):
        """
        Construct example identifiers for mono mode.

        This method generates a list of example identifiers for the mono mode
        of operation. It processes the DL1b parameter tables for each telescope
        and constructs identifiers based on the event and telescope IDs. These
        identifiers are used to uniquely reference each example in the dataset.
        """
        simulation_info, example_identifiers = [], []
        for file_idx, (filename, f) in enumerate(self.files.items()):
            # Read the trigger table.
            trigger_table = read_table(f, self.subarray_trigger_table_path)
            array_pointing = None
            if self.process_type == ProcessType.Simulation:
                # Read simulation information once and reuse for array pointing
                sim_run_table = read_table(f, "/configuration/simulation/run")
                simulation_info.append(sim_run_table)
                array_pointing = self._array_pointing_from_sim_run(sim_run_table)
                # Construct the shower simulation table
                simshower_table = read_table(f, "/simulation/event/subarray/shower")
                # The shower simulation table is joined with the subarray trigger table.
                if len(trigger_table) > 0 and len(simshower_table) > 0:
                    trigger_table = join(
                        left=trigger_table,
                        right=simshower_table,
                        keys=["obs_id", "event_id"],
                    )

            # Construct the table containing all events.
            # First, the telescope tables are joined with the shower simulation
            # table and then those joined/merged tables are vertically stacked.
            tel_tables = []
            for tel_id in self.selected_telescopes[self.tel_type]:
                node_path = f"/dl1/event/telescope/parameters/tel_{tel_id:03d}"
                if node_path not in f:
                    # Files can contain only a subset of the selected telescopes (see the subarray check).
                    self.log.warning(
                        f"Telescope {tel_id:03d} not found in '{filename}'. Skipping it."
                    )
                    continue
                tel_table = read_table(f, node_path)
                if len(tel_table) == 0:
                    continue
                if self.force_dl1_lookup:
                    dl1_tel_table = self._read_dl1_image_index_table(f, int(tel_id))
                    if len(dl1_tel_table) == 0:
                        continue
                    # Join the DL1 image table with the DL1 parameter table
                    tel_table = join(
                        left=tel_table,
                        right=dl1_tel_table,
                        keys=["obs_id", "event_id", "tel_id"],
                    )
                else:
                    # Add the table index to the DL1 parameter table
                    tel_table.add_column(
                        np.arange(len(tel_table)), name="table_index", index=0
                    )
                if len(tel_table) == 0 or len(trigger_table) == 0:
                    continue
                # Join the telescope table with the trigger table
                tel_table = join(
                    left=tel_table,
                    right=trigger_table,
                    keys=["obs_id", "event_id"],
                )
                if len(tel_table) == 0:
                    continue
                if self.process_type == ProcessType.Simulation:
                    # Add the spherical offsets w.r.t. to the telescope pointing
                    tel_pointing = self.get_tel_pointing(f, tel_id)
                    tel_table = join(
                        left=tel_table,
                        right=tel_pointing,
                        keys=["obs_id", "tel_id"],
                    )
                    tel_table = self._transform_to_cam_coord_offsets(tel_table)
                tel_tables.append(tel_table)
            if not tel_tables:
                continue
            events = vstack(tel_tables)

            # Initialize a boolean mask to True for all events
            # Todo: Does not have to be class attribute. This needed at the moment
            # for real data which is processed per file.
            self.passes_quality_checks = np.ones(len(events), dtype=bool)
            # Quality selection based on the dl1b parameter and MC shower simulation tables
            if self.quality_query:
                self.passes_quality_checks = self.quality_query.get_table_mask(events)

            # Apply the mask to filter events that are not fulfilling the quality criteria
            events = events[self.passes_quality_checks]
            if len(events) == 0:
                continue

            # Construct the example identifiers
            events.keep_columns(self.example_ids_keep_columns)
            if self.process_type == ProcessType.Simulation:
                # Join the prediction table with the array pointing table
                events = join(
                    left=events,
                    right=array_pointing,
                    keys=["obs_id"],
                )
                events = self._transform_to_sky_spher_offsets(events)
                # Add the logarithm of the true energy in TeV
                events = self._transform_to_log_energy(events)
                # Add the impact radius
                events = self._transform_to_impact_radius(events)
                # Add the true shower primary class to the table based on whether
                # the filename is in the signal or background input file list
                true_shower_primary_class = 1 if filename in self._signal_url_set else 0
                events.add_column(
                    true_shower_primary_class, name="true_shower_primary_class"
                )
            # Add telescope type id which is always 0 in mono mode
            # This is needed to share code with stereo reading mode later on
            events.add_column(file_idx, name="file_index", index=0)
            events.add_column(0, name="tel_type_id", index=3)
            # Appending the events to the list of example identifiers
            example_identifiers.append(events)

        # Construct the example identifiers for all files
        self.example_identifiers = (
            vstack(example_identifiers) if example_identifiers else Table()
        )
        # Subclasses can label or select the examples (e.g. DLTriggerReader).
        if len(self.example_identifiers) > 0:
            self.example_identifiers = self._process_example_identifiers(
                self.example_identifiers
            )
            self.example_identifiers.sort(
                ["file_index", "obs_id", "event_id", "tel_id", "tel_type_id"]
            )
        # Construct simulation information for all files
        if self.process_type == ProcessType.Simulation:
            self.simulation_info = (
                vstack(simulation_info) if simulation_info else Table()
            )
            if len(self.example_identifiers) > 0:
                self.n_signal_events = np.count_nonzero(
                    self.example_identifiers[self.class_column] == 1
                )
                self.n_bkg_events = np.count_nonzero(
                    self.example_identifiers[self.class_column] == 0
                )
            else:
                self.n_signal_events = 0
                self.n_bkg_events = 0
        # Add index column to the example identifiers to later retrieve batches
        # using the loc functionality
        self.example_identifiers.add_column(
            np.arange(len(self.example_identifiers)), name="index", index=0
        )
        self.example_identifiers.add_index("index")
        self._build_mono_numpy_index()

    def _construct_stereo_example_identifiers(self):
        """
        Construct example identifiers for stereo mode.

        This method generates a list of example identifiers for the stereo mode
        of operation. It processes the DL1b parameter tables for each event and constructs
        identifiers based on the event ID and the combination of telescope IDs that participated
        (triggered and passed quality cuts) in the event. These identifiers are used to uniquely
        reference each example in the dataset.
        """
        # Extend the columns to keep in the example identifiers
        self.example_ids_keep_columns.extend(["hillas_intensity"])
        self.min_telescopes_of_type.attach_subarray(self.subarray)
        simulation_info, example_identifiers = [], []
        for file_idx, (filename, f) in enumerate(self.files.items()):
            # Read the trigger table.
            trigger_table = read_table(f, self.subarray_trigger_table_path)
            array_pointing = None
            if self.process_type == ProcessType.Simulation:
                # Read simulation information once and reuse for array pointing
                simulation_info_table = read_table(f, "/configuration/simulation/run")
                simulation_info.append(simulation_info_table)
                array_pointing = self._array_pointing_from_sim_run(
                    simulation_info_table
                )
                # Construct the shower simulation table
                simshower_table = read_table(f, "/simulation/event/subarray/shower")
                # The shower simulation table is joined with the subarray trigger table.
                if len(trigger_table) > 0 and len(simshower_table) > 0:
                    trigger_table = join(
                        left=trigger_table,
                        right=simshower_table,
                        keys=["obs_id", "event_id"],
                    )
            events = []
            for tel_type_id, tel_type in enumerate(self.selected_telescopes):
                table_per_type = []
                min_tel_type = self.min_telescopes_of_type.tel[tel_type]
                for tel_id in self.selected_telescopes[tel_type]:
                    node_path = f"/dl1/event/telescope/parameters/tel_{tel_id:03d}"
                    if node_path not in f:
                        self.log.warning(
                            f"Telescope {tel_id:03d} not found in '{filename}'. Skipping it."
                        )
                        continue
                    tel_table = read_table(f, node_path)
                    if len(tel_table) == 0:
                        continue
                    if self.force_dl1_lookup:
                        dl1_tel_table = self._read_dl1_image_index_table(f, int(tel_id))
                        if len(dl1_tel_table) == 0:
                            continue
                        # Join the DL1 image table with the DL1 parameter table
                        tel_table = join(
                            left=tel_table,
                            right=dl1_tel_table,
                            keys=["obs_id", "event_id", "tel_id"],
                        )
                    else:
                        # Add the table index to the DL1 parameter table
                        tel_table.add_column(
                            np.arange(len(tel_table)), name="table_index", index=0
                        )
                    # Quality selection based on the dl1b parameter and MC shower simulation tables
                    if self.quality_query:
                        passes_quality_checks = self.quality_query.get_table_mask(
                            tel_table
                        )
                        tel_table = tel_table[passes_quality_checks]
                    if len(tel_table) == 0 or len(trigger_table) == 0:
                        continue
                    # Merge the telescope table with the trigger table
                    merged_table = join(
                        left=tel_table,
                        right=trigger_table,
                        keys=["obs_id", "event_id"],
                    )
                    if len(merged_table) == 0:
                        continue
                    if self.process_type == ProcessType.Simulation:
                        tel_pointing = self.get_tel_pointing(f, tel_id)
                        merged_table = join(
                            left=merged_table,
                            right=tel_pointing,
                            keys=["obs_id", "tel_id"],
                        )
                        merged_table = self._transform_to_cam_coord_offsets(
                            merged_table
                        )
                    table_per_type.append(merged_table)
                if not table_per_type:
                    continue
                table_per_type = vstack(table_per_type)
                table_per_type.keep_columns(self.example_ids_keep_columns)
                # Apply the multiplicity cut based on the telescope type
                table_per_type = self._filter_min_multiplicity(
                    table_per_type, min_tel_type
                )
                if len(table_per_type) == 0:
                    continue
                table_per_type.add_column(tel_type_id, name="tel_type_id", index=3)
                events.append(table_per_type)
            if not events:
                continue
            events = vstack(events)
            # Apply the multiplicity cut based on the subarray
            events = self._filter_min_multiplicity(events, self.min_telescopes)
            if len(events) == 0:
                continue
            events.add_column(file_idx, name="file_index", index=0)
            if self.process_type == ProcessType.Simulation:
                # Add the logarithm of the true energy in TeV
                events = self._transform_to_log_energy(events)
                # Add the impact radius
                events = self._transform_to_impact_radius(events)
                # Add the true shower primary class to the table based on whether
                # the filename is in the signal or background input file list
                true_shower_primary_class = 1 if filename in self._signal_url_set else 0
                events.add_column(
                    true_shower_primary_class, name="true_shower_primary_class"
                )
                # Join the prediction table with the array pointing table
                events = join(
                    left=events,
                    right=array_pointing,
                    keys=["obs_id"],
                )
                events = self._transform_to_sky_spher_offsets(events)
            # Appending the events to the list of example identifiers
            example_identifiers.append(events)

        # Construct the example identifiers for all files
        self.example_identifiers = (
            vstack(example_identifiers) if example_identifiers else Table()
        )
        if len(self.example_identifiers) > 0:
            # Events are identified by (obs_id, event_id, file_index). The pair
            # (obs_id, event_id) alone is not unique across files, e.g. signal and
            # background productions can share run numbers and event IDs.
            self.example_identifiers.sort(
                ["obs_id", "event_id", "file_index", "tel_id", "tel_type_id"]
            )
            self.example_identifiers_grouped = self.example_identifiers.group_by(
                ["obs_id", "event_id", "file_index"]
            )
            # Unique example identifiers by events
            self.unique_example_identifiers = unique(
                self.example_identifiers, keys=["obs_id", "event_id", "file_index"]
            )
            self.unique_example_identifiers.remove_columns(
                ["table_index", "tel_type_id", "tel_id", "hillas_intensity"]
            )
        else:
            self.example_identifiers_grouped = None
            self.unique_example_identifiers = Table()
        # Construct simulation information for all files
        if self.process_type == ProcessType.Simulation:
            self.simulation_info = (
                vstack(simulation_info) if simulation_info else Table()
            )
            if len(self.unique_example_identifiers) > 0:
                self.n_signal_events = np.count_nonzero(
                    self.unique_example_identifiers["true_shower_primary_class"] == 1
                )
                if self.input_url_background:
                    self.n_bkg_events = np.count_nonzero(
                        self.unique_example_identifiers["true_shower_primary_class"]
                        == 0
                    )
                else:
                    self.n_bkg_events = 0
            else:
                self.n_signal_events = 0
                self.n_bkg_events = 0
        self._build_stereo_numpy_index()

    def get_tel_pointing(self, file, tel_id) -> Table:
        """
        Retrieve the telescope pointing information for the specified telescope ID.

        This method extracts the pointing information (azimuth and altitude)
        for the given telescope ID from the provided file.

        Parameters:
        -----------
        file : str
            Path to the file containing the telescope pointing data.
        tel_id : int
            Telescope ID for which the pointing information is to be retrieved.

        Returns:
        --------
        tel_pointing : astropy.table.Table
            A table containing pointing information (azimuth and altitude)
            for the specified telescope ID.
        """
        with lock:
            tel_pointing = read_table(
                file,
                f"/configuration/telescope/pointing/tel_{tel_id:03d}",
            )
        return tel_pointing

    def get_array_pointing(self, file) -> Table:
        """
        Retrieve the array pointing information.

        This method extracts the array pointing information (azimuth and altitude)
        from the provided file.

        Parameters:
        -----------
        file : str
            Path to the file containing the array pointing data.

        Returns:
        --------
        array_pointing : astropy.table.Table
            A table containing array pointing information (azimuth and altitude).
        """
        # Read simulation information for each observation
        array_pointing = read_table(file, "/configuration/simulation/run")
        # Assuming min_az = max_az and min_alt = max_alt
        array_pointing.keep_columns(["obs_id", "min_az", "min_alt"])
        array_pointing.rename_column("min_az", "pointing_azimuth")
        array_pointing.rename_column("min_alt", "pointing_altitude")
        return array_pointing

    def _transform_to_log_energy(self, table):
        """
        Transform energy values to their logarithmic scale.

        This method converts the energy values in the provided table to their logarithmic scale.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the energy values.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the logarithmic energy values added as a new column.
        """
        table.add_column(np.log10(table["true_energy"]), name="log_true_energy")
        return table

    def _transform_to_impact_radius(self, table) -> Table:
        """
        Transform core coordinates to impact radius.

        This method calculates the impact radius from the core coordinates
        in the provided table. The impact radius is the distance from the
        true core position to the subarray center.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the true core coordinates.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the impact radius added as a new column.
        """
        # Calculate the impact radius
        impact_radius = np.sqrt(table["true_core_x"] ** 2 + table["true_core_y"] ** 2)
        # Add the impact radius to the table
        table.add_column(impact_radius, name="impact_radius")
        return table

    def _transform_to_cam_coord_offsets(self, table) -> Table:
        """
        Transform Alt/Az coordinates to camera coordinate offsets w.r.t. the telescope pointing.

        This method converts the Alt/Az coordinates in the provided table to spherical offsets
        w.r.t. the telescope pointing. It also calculates the angular separation between the
        true and telescope pointing directions.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the true Alt/Az coordinates and telescope pointing.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the spherical offsets and the angular separation added as new columns.
        """
        if len(table) == 0:
            for col in (
                "cam_coord_offset_x",
                "cam_coord_offset_y",
                "cam_coord_distance",
            ):
                table.add_column(Column([], dtype=np.float64, unit=u.m), name=col)
            return table
        # Get the telescope ID from the table
        tel_id = table["tel_id"][0]
        # Set the telescope pointing
        tel_ground_frame = self.subarray.tel_coords[
            self.subarray.tel_ids_to_indices(tel_id)
        ]
        # Set the AltAz frame with the tel location and reference time
        altaz = AltAz(
            location=tel_ground_frame.to_earth_location(),
            obstime=LST_EPOCH,
        )
        fix_tel_pointing = SkyCoord(
            table["telescope_pointing_azimuth"],
            table["telescope_pointing_altitude"],
            frame=altaz,
        )
        # Set a new camera frame with the pixel rotation of the camera
        camera_frame = CameraFrame(
            focal_length=self.subarray.tel[tel_id].camera.geometry.frame.focal_length,
            rotation=self.pix_rotation[tel_id],
            telescope_pointing=fix_tel_pointing,
        )
        # Transform the true Alt/Az coordinates to camera coordinates
        true_direction = SkyCoord(
            table["true_az"],
            table["true_alt"],
            frame=altaz,
        )
        # Calculate the camera coordinate offsets and distance
        true_cam_position = true_direction.transform_to(camera_frame)
        true_cam_distance = np.sqrt(true_cam_position.x**2 + true_cam_position.y**2)
        # Add the camera coordinate offsets and distance to the table
        table.add_column(true_cam_position.x, name="cam_coord_offset_x")
        table.add_column(true_cam_position.y, name="cam_coord_offset_y")
        table.add_column(true_cam_distance, name="cam_coord_distance")
        return table

    def _transform_to_sky_spher_offsets(self, table) -> Table:
        """
        Transform Alt/Az coordinates to sky spherical offsets w.r.t. the array pointing.

        This method converts the Alt/Az coordinates in the provided table to sky spherical offsets
        w.r.t. the array pointing. It also calculates the angular separation between the
        true and array pointing directions.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the true Alt/Az coordinates and array pointing.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the spherical offsets and the angular separation added as new columns.
        """
        if len(table) == 0:
            for col in ("fov_lon", "fov_lat", "angular_separation"):
                table.add_column(Column([], dtype=np.float64, unit=u.deg), name=col)
            return table
        # Set the AltAz frame with the reference location and time
        altaz = AltAz(
            location=self.subarray.reference_location,
            obstime=LST_EPOCH,
        )
        # Set the array pointing
        fix_array_pointing = SkyCoord(
            az=table["pointing_azimuth"],
            alt=table["pointing_altitude"],
            frame=altaz,
        )
        # Set the nominal frame with the array pointing
        nom_frame = NominalFrame(
            origin=fix_array_pointing,
            location=self.subarray.reference_location,
            obstime=LST_EPOCH,
        )
        # Set the true direction in (alt, az) coordinates
        true_direction = SkyCoord(
            az=table["true_az"],
            alt=table["true_alt"],
            frame=altaz,
        )
        # Transform the true direction to the nominal frame
        sky_coord = true_direction.transform_to(nom_frame)
        # Add the spherical offsets to the table
        table.add_column(sky_coord.fov_lon.to(u.deg), name="fov_lon")
        table.add_column(sky_coord.fov_lat.to(u.deg), name="fov_lat")
        # Calculate the angular separation between the true and array pointing directions
        angular_separation = fix_array_pointing.separation(true_direction)
        # Add the angular separation to the table
        table.add_column(angular_separation, name="angular_separation")
        return table

    def _build_mono_numpy_index(self) -> None:
        """Build contiguous NumPy column arrays for zero-overhead mono batch slicing."""
        self._mono_col_names = list(self.example_identifiers.colnames)
        self._mono_col_specs = {}
        for name in self._mono_col_names:
            col = self.example_identifiers[name]
            if isinstance(col, Column):
                self._mono_col_specs[name] = (
                    np.ascontiguousarray(col.data),
                    col.unit,
                    False,
                )
            else:
                self._mono_col_specs[name] = (col, None, True)

        n = len(self.example_identifiers)
        if n > 0:
            self._mono_file_index = np.asarray(
                self.example_identifiers["file_index"], dtype=np.int64
            )
            self._mono_table_index = np.asarray(
                self.example_identifiers["table_index"], dtype=np.int64
            )
            self._mono_tel_type_id = np.asarray(
                self.example_identifiers["tel_type_id"], dtype=np.int64
            )
            self._mono_tel_id = np.asarray(
                self.example_identifiers["tel_id"], dtype=np.int64
            )
        else:
            empty_i64 = np.empty(0, dtype=np.int64)
            self._mono_file_index = empty_i64
            self._mono_table_index = empty_i64
            self._mono_tel_type_id = empty_i64
            self._mono_tel_id = empty_i64

    def _build_stereo_numpy_index(self) -> None:
        """Build dense ``(n_events, n_tels)`` NumPy arrays for zero-copy stereo batching."""
        slots = [
            (tel_type_id, int(tel_id))
            for tel_type_id, tel_type in enumerate(self._tel_type_list)
            for tel_id in sorted(int(t) for t in self.selected_telescopes[tel_type])
        ]
        self._stereo_slots = slots
        self._stereo_n_tels = len(slots)
        self._stereo_slot_tel_type_id = np.array([s[0] for s in slots], dtype=np.int64)
        self._stereo_slot_tel_id = np.array([s[1] for s in slots], dtype=np.int64)
        self._stereo_col_names = list(self.example_identifiers.colnames)
        self._stereo_col_specs = {}

        n_events = len(self.unique_example_identifiers)
        if n_events == 0:
            self._stereo_file_index = np.empty(0, dtype=np.int64)
            self._stereo_table_index = np.empty(
                (0, self._stereo_n_tels), dtype=np.int64
            )
            return

        grp_indices = self.example_identifiers_grouped.groups.indices
        first_rows = grp_indices[:-1]
        counts = np.diff(grp_indices)
        row_ev = np.repeat(np.arange(n_events, dtype=np.intp), counts)
        slot_lookup = {slot: idx for idx, slot in enumerate(slots)}
        row_slot = np.fromiter(
            (
                slot_lookup[(int(tt), int(tid))]
                for tt, tid in zip(
                    self.example_identifiers["tel_type_id"],
                    self.example_identifiers["tel_id"],
                )
            ),
            dtype=np.intp,
            count=len(self.example_identifiers),
        )

        self._stereo_file_index = np.asarray(
            self.example_identifiers["file_index"], dtype=np.int64
        )[first_rows]
        table_idx_mat = np.full((n_events, self._stereo_n_tels), -1, dtype=np.int64)
        table_idx_mat[row_ev, row_slot] = np.asarray(
            self.example_identifiers["table_index"], dtype=np.int64
        )
        self._stereo_table_index = table_idx_mat

        event_level_names = set(self.unique_example_identifiers.colnames)
        for name in self._stereo_col_names:
            col = self.example_identifiers[name]
            unit = col.unit if isinstance(col, Column) else None
            if name == "table_index":
                self._stereo_col_specs[name] = ("tel_mat", table_idx_mat, unit, False)
            elif name == "tel_type_id":
                self._stereo_col_specs[name] = (
                    "slot_const",
                    self._stereo_slot_tel_type_id,
                    unit,
                    False,
                )
            elif name == "tel_id":
                self._stereo_col_specs[name] = (
                    "slot_const",
                    self._stereo_slot_tel_id,
                    unit,
                    False,
                )
            elif name == "hillas_intensity":
                arr = np.asarray(col.data)
                mat = np.zeros((n_events, self._stereo_n_tels), dtype=arr.dtype)
                mat[row_ev, row_slot] = arr
                self._stereo_col_specs[name] = ("tel_mat", mat, unit, False)
            elif name in event_level_names:
                if isinstance(col, Column):
                    ev_arr = np.ascontiguousarray(col.data[first_rows])
                    self._stereo_col_specs[name] = ("event", ev_arr, unit, False)
                else:
                    self._stereo_col_specs[name] = (
                        "event",
                        col[first_rows],
                        None,
                        True,
                    )
            else:
                if isinstance(col, Column):
                    arr = np.asarray(col.data)
                    mat = np.broadcast_to(
                        arr[first_rows][:, None], (n_events, self._stereo_n_tels)
                    ).copy()
                    mat[row_ev, row_slot] = arr
                    self._stereo_col_specs[name] = ("tel_mat", mat, unit, False)
                else:
                    # Mixin fallback: materialize row-0 per event into object array
                    mat = np.broadcast_to(
                        np.asarray(col[first_rows])[:, None],
                        (n_events, self._stereo_n_tels),
                    ).copy()
                    mat[row_ev, row_slot] = np.asarray(col)
                    self._stereo_col_specs[name] = ("tel_mat", mat, None, True)

    def get_parameters(self, batch, parameter_list=None) -> Dict:
        """
        Retrieve a dictionary of existing DL1b parameters for a given batch.

        Parameters
        ----------
        batch : astropy.table.Table
            A Table containing the batch with columns `file_index`, `table_index`, and `tel_id`.
        parameter_list : list
            List of DL1b parameters to retrieve.

        Returns
        -------
        param_dict : dict
            Dictionary where keys are parameter names and values are lists of parameter values across the batch.
        """
        if not parameter_list:
            parameter_list = self.dl1b_parameter_colnames

        n_rows = len(batch)
        if n_rows == 0:
            available_params = set(self.dl1b_parameter_colnames)
            selected = [p for p in parameter_list if p in available_params]
            if parameter_list != selected:
                self.log.warning("The parameter list does not match with the output.")
            return {param: [] for param in selected}

        file_indices = np.asarray(batch["file_index"], dtype=np.int64)
        table_indices = np.asarray(batch["table_index"], dtype=np.int64)
        tel_ids = np.asarray(batch["tel_id"], dtype=np.int64)
        active_mask = table_indices >= 0

        # Determine available columns from the first active node (or fallback to reference colnames)
        available_params = None
        if np.any(active_mask):
            first_active = int(np.flatnonzero(active_mask)[0])
            with HDF5_LOCK:
                first_node = self._get_param_node(
                    int(file_indices[first_active]), int(tel_ids[first_active])
                )
                available_params = set(first_node.dtype.names)
        else:
            available_params = set(self.dl1b_parameter_colnames)

        selected_params = [p for p in parameter_list if p in available_params]
        if parameter_list != selected_params:
            self.log.warning("The parameter list does not match with the output.")
        if not selected_params:
            return {}

        # Initialize output arrays using column dtypes from a representative node
        rep_node = None
        if np.any(active_mask):
            first_active = int(np.flatnonzero(active_mask)[0])
            rep_node = self._get_param_node(
                int(file_indices[first_active]), int(tel_ids[first_active])
            )
        else:
            # Find any existing param node on the first file to match column dtypes
            first_fh = self._file_handles[0]
            with HDF5_LOCK:
                for tid in self.tel_ids:
                    path = f"/dl1/event/telescope/parameters/tel_{int(tid):03d}"
                    if path in first_fh:
                        rep_node = first_fh.get_node(path)
                        break

        out_arrays = {}
        for param in selected_params:
            dtype = (
                rep_node.dtype.fields[param][0] if rep_node is not None else np.float64
            )
            base_dtype = dtype.subdtype[0] if dtype.subdtype is not None else dtype
            shape = (n_rows,) + (dtype.shape if dtype.shape else ())
            if np.issubdtype(base_dtype, np.floating):
                out_arrays[param] = np.full(shape, np.nan, dtype=base_dtype)
            elif np.issubdtype(base_dtype, np.bool_):
                out_arrays[param] = np.zeros(shape, dtype=bool)
            else:
                out_arrays[param] = np.zeros(shape, dtype=base_dtype)

        for file_idx, tel_id, sorted_tidx, batch_pos in _group_by_file_and_tel(
            file_indices, tel_ids, table_indices, active_mask=active_mask
        ):
            with HDF5_LOCK:
                node = self._get_param_node(file_idx, tel_id)
                rows = node.read_coordinates(sorted_tidx)
            for param in selected_params:
                out_arrays[param][batch_pos] = rows[param]

        return {param: out_arrays[param].tolist() for param in selected_params}

    def _load_features_for_rows(
        self,
        file_indices: np.ndarray,
        table_indices: np.ndarray,
        tel_type_ids: np.ndarray,
        tel_ids: np.ndarray,
        active_mask: np.ndarray | None = None,
        batch_cols: dict | None = None,
    ) -> list[tuple[str, np.ndarray, int]]:
        """
        Subclasses may override this method to load features directly from NumPy
        index arrays without building intermediate row-by-row Python loops.
        Returns a list of ``(column_name, array, insert_index)``.
        """
        raise NotImplementedError

    @staticmethod
    def _assemble_batch_table(
        col_items: list[tuple[str, object]],
        feature_specs: list[tuple[str, np.ndarray, int]],
    ) -> Table:
        """Assemble an Astropy ``Table`` without copying the loaded feature arrays."""
        items = list(col_items)
        for name, arr, insert_idx in feature_specs:
            pos = min(insert_idx, len(items))
            items.insert(pos, (name, Column(arr, name=name, copy=False)))
        return Table(dict(items), copy=False)

    def _slice_mono_columns(
        self, idx: np.ndarray, columns=None
    ) -> list[tuple[str, object]]:
        col_names = self._mono_col_names if columns is None else columns
        items = []
        for name in col_names:
            arr, unit, is_mixin = self._mono_col_specs[name]
            sliced = arr[idx]
            if is_mixin:
                items.append((name, sliced))
            else:
                items.append((name, Column(sliced, name=name, unit=unit, copy=False)))
        return items

    def generate_mono_batch(self, batch_indices) -> Table:
        """
        Generate a batch of events for mono mode.

        Parameters
        ----------
        batch_indices : list of int
            List of indices specifying the examples to include in the batch.

        Returns
        -------
        Table
            Table containing the metadata columns and loaded features for the batch.
        """
        if self.mode != "mono":
            raise ValueError("Mono batch generation is not supported in stereo mode.")
        idx = np.atleast_1d(np.asarray(batch_indices, dtype=np.intp))
        col_items = self._slice_mono_columns(idx)

        # Fallback if an external custom subclass only implements _append_features
        if type(self)._load_features_for_rows is DLDataReader._load_features_for_rows:
            return self._append_features(Table(dict(col_items), copy=False))

        batch_cols = {
            name: col.data if isinstance(col, Column) else col
            for name, col in col_items
        }
        feature_specs = self._load_features_for_rows(
            self._mono_file_index[idx],
            self._mono_table_index[idx],
            self._mono_tel_type_id[idx],
            self._mono_tel_id[idx],
            active_mask=None,
            batch_cols=batch_cols,
        )
        return self._assemble_batch_table(col_items, feature_specs)

    def _slice_stereo_flat_columns(
        self, ev_idx: np.ndarray, columns=None
    ) -> tuple[
        list[tuple[str, object]], np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        b_size = len(ev_idx)
        n_tels = self._stereo_n_tels
        col_names = self._stereo_col_names if columns is None else columns
        items = []
        for name in col_names:
            kind, arr, unit, is_mixin = self._stereo_col_specs[name]
            if kind == "event":
                if is_mixin:
                    sliced = arr[np.repeat(ev_idx, n_tels)]
                else:
                    sliced = np.repeat(arr[ev_idx], n_tels)
            elif kind == "slot_const":
                sliced = np.tile(arr, b_size)
            else:  # "tel_mat"
                sliced = arr[ev_idx].reshape(b_size * n_tels, *arr.shape[2:])

            if is_mixin:
                items.append((name, sliced))
            else:
                items.append((name, Column(sliced, name=name, unit=unit, copy=False)))

        file_idx_flat = np.repeat(self._stereo_file_index[ev_idx], n_tels)
        table_idx_flat = self._stereo_table_index[ev_idx].reshape(-1)
        tel_type_flat = np.tile(self._stereo_slot_tel_type_id, b_size)
        tel_id_flat = np.tile(self._stereo_slot_tel_id, b_size)
        return items, file_idx_flat, table_idx_flat, tel_type_flat, tel_id_flat

    def generate_stereo_batch(self, batch_indices) -> Table:
        """
        Generate a batch of events for stereo mode.

        Parameters
        ----------
        batch_indices : list of int
            List of indices specifying the examples to include in the batch.

        Returns
        -------
        Table
            Table containing the metadata columns, padded missing telescopes, and
            loaded features for the batch examples.
        """
        if self.mode != "stereo":
            raise ValueError("Stereo batch generation is not supported in mono mode.")
        ev_idx = np.sort(np.atleast_1d(np.asarray(batch_indices, dtype=np.intp)))
        col_items, file_idx_flat, table_idx_flat, tel_type_flat, tel_id_flat = (
            self._slice_stereo_flat_columns(ev_idx)
        )

        # Fallback if an external custom subclass only implements _append_features
        if type(self)._load_features_for_rows is DLDataReader._load_features_for_rows:
            active = table_idx_flat >= 0
            active_items = [(name, col[active]) for name, col in col_items]
            batch = self._append_features(Table(dict(active_items), copy=False))
            # Pad missing telescopes if subclass only implemented _append_features
            if not np.all(active):
                b_size = len(ev_idx)
                n_tels = self._stereo_n_tels
                active_pos = np.flatnonzero(active)
                for feat_name in (
                    "features",
                    "mono_feature_vectors",
                    "stereo_feature_vectors",
                ):
                    if feat_name in batch.colnames:
                        src = np.asarray(batch[feat_name].data)
                        buf = np.zeros(
                            (b_size * n_tels, *src.shape[1:]), dtype=src.dtype
                        )
                        buf[active_pos] = src
                        col_items_with_feat = list(col_items)
                        idx_pos = batch.colnames.index(feat_name)
                        col_items_with_feat.insert(
                            min(idx_pos, len(col_items_with_feat)),
                            (feat_name, Column(buf, name=feat_name, copy=False)),
                        )
                        return Table(dict(col_items_with_feat), copy=False)
            return batch

        batch_cols = {
            name: col.data if isinstance(col, Column) else col
            for name, col in col_items
        }
        active_mask = table_idx_flat >= 0
        feature_specs = self._load_features_for_rows(
            file_idx_flat,
            table_idx_flat,
            tel_type_flat,
            tel_id_flat,
            active_mask=active_mask,
            batch_cols=batch_cols,
        )
        return self._assemble_batch_table(col_items, feature_specs)

    def generate_batch_dict(self, batch_indices, columns=None) -> dict[str, np.ndarray]:
        """
        Generate a batch directly as a dictionary of NumPy arrays without creating
        an intermediate ``astropy.table.Table``.

        In ``mono`` mode, arrays have leading axis ``(B, ...)``.
        In ``stereo`` mode, event-level columns have shape ``(B,)``, telescope-level
        columns have shape ``(B, N_tel)``, and feature tensors have shape
        ``(B, N_tel, *feat_shape)``.
        """
        feature_names = (
            "features",
            "mono_feature_vectors",
            "stereo_feature_vectors",
        )
        helper_cols = (
            "obs_id",
            "event_id",
            "window_start",
            "trigger_mask",
            "sector_index",
        )

        if self.mode == "mono":
            idx = np.atleast_1d(np.asarray(batch_indices, dtype=np.intp))
            if columns is None:
                col_names = self._mono_col_names
                requested_features = None
                need_features = True
            else:
                col_list = list(columns)
                requested_features = {c for c in col_list if c in feature_names}
                need_features = bool(requested_features)
                col_names = [c for c in col_list if c not in feature_names]
                for name in col_names:
                    if name not in self._mono_col_specs:
                        raise KeyError(name)

            result = {}
            for name in col_names:
                arr, _, is_mixin = self._mono_col_specs[name]
                sliced = arr[idx]
                result[name] = np.asarray(sliced) if is_mixin else sliced

            if not need_features:
                return result

            if (
                type(self)._load_features_for_rows
                is DLDataReader._load_features_for_rows
            ):
                tbl = self.generate_mono_batch(idx)
                for name in tbl.colnames:
                    if name not in result and (
                        requested_features is None or name in requested_features
                    ):
                        result[name] = np.asarray(tbl[name].data)
                ordered = (
                    [c for c in tbl.colnames if c in result]
                    if columns is None
                    else col_list
                )
                return {c: result[c] for c in ordered}

            batch_cols = {}
            for hname in helper_cols:
                if hname in result:
                    batch_cols[hname] = result[hname]
                elif hname in self._mono_col_specs:
                    arr, _, is_mixin = self._mono_col_specs[hname]
                    sliced = arr[idx]
                    batch_cols[hname] = np.asarray(sliced) if is_mixin else sliced

            feature_specs = self._load_features_for_rows(
                self._mono_file_index[idx],
                self._mono_table_index[idx],
                self._mono_tel_type_id[idx],
                self._mono_tel_id[idx],
                active_mask=None,
                batch_cols=batch_cols,
            )
            if columns is None:
                items = list(result.items())
                for name, arr, insert_idx in feature_specs:
                    items.insert(min(insert_idx, len(items)), (name, arr))
                return dict(items)
            for name, arr, _ in feature_specs:
                if name in requested_features:
                    result[name] = arr
            return {c: result[c] for c in col_list}

        if self.mode == "stereo":
            ev_idx = np.atleast_1d(np.asarray(batch_indices, dtype=np.intp))
            b_size = len(ev_idx)
            n_tels = self._stereo_n_tels
            if columns is None:
                col_names = self._stereo_col_names
                requested_features = None
                need_features = True
            else:
                col_list = list(columns)
                requested_features = {c for c in col_list if c in feature_names}
                need_features = bool(requested_features)
                col_names = [c for c in col_list if c not in feature_names]
                for name in col_names:
                    if name not in self._stereo_col_specs:
                        raise KeyError(name)

            result = {}
            for name in col_names:
                kind, arr, _, is_mixin = self._stereo_col_specs[name]
                if kind == "event":
                    sliced = arr[ev_idx]
                    result[name] = np.asarray(sliced) if is_mixin else sliced
                elif kind == "slot_const":
                    result[name] = np.broadcast_to(
                        arr[None, :], (b_size, n_tels)
                    ).copy()
                else:
                    result[name] = arr[ev_idx]

            if not need_features:
                return result

            if (
                type(self)._load_features_for_rows
                is DLDataReader._load_features_for_rows
            ):
                tbl = self.generate_stereo_batch(ev_idx)
                for feat_name in feature_names:
                    if feat_name in tbl.colnames and (
                        requested_features is None or feat_name in requested_features
                    ):
                        arr = np.asarray(tbl[feat_name].data)
                        result[feat_name] = arr.reshape(b_size, n_tels, *arr.shape[1:])
                ordered = (
                    [c for c in tbl.colnames if c in result]
                    if columns is None
                    else col_list
                )
                return {c: result[c] for c in ordered}

            file_idx_flat = np.repeat(self._stereo_file_index[ev_idx], n_tels)
            table_idx_flat = self._stereo_table_index[ev_idx].reshape(-1)
            tel_type_flat = np.tile(self._stereo_slot_tel_type_id, b_size)
            tel_id_flat = np.tile(self._stereo_slot_tel_id, b_size)
            active_mask = table_idx_flat >= 0

            obs_arr = (
                result["obs_id"]
                if "obs_id" in result
                else self._stereo_col_specs["obs_id"][1][ev_idx]
            )
            evt_arr = (
                result["event_id"]
                if "event_id" in result
                else self._stereo_col_specs["event_id"][1][ev_idx]
            )
            batch_cols = {
                "obs_id": np.repeat(obs_arr, n_tels),
                "event_id": np.repeat(evt_arr, n_tels),
            }
            for hname in ("window_start", "trigger_mask", "sector_index"):
                if hname in self._stereo_col_specs:
                    kind, harr, _, _ = self._stereo_col_specs[hname]
                    if kind == "event":
                        batch_cols[hname] = np.repeat(harr[ev_idx], n_tels)
                    else:
                        batch_cols[hname] = harr[ev_idx].reshape(
                            b_size * n_tels, *harr.shape[2:]
                        )

            feature_specs = self._load_features_for_rows(
                file_idx_flat,
                table_idx_flat,
                tel_type_flat,
                tel_id_flat,
                active_mask=active_mask,
                batch_cols=batch_cols,
            )
            if columns is None:
                items = list(result.items())
                for name, arr, insert_idx in feature_specs:
                    reshaped = arr.reshape(b_size, n_tels, *arr.shape[1:])
                    items.insert(min(insert_idx, len(items)), (name, reshaped))
                return dict(items)
            for name, arr, _ in feature_specs:
                if name in requested_features:
                    result[name] = arr.reshape(b_size, n_tels, *arr.shape[1:])
            return {c: result[c] for c in col_list}

        raise ValueError(f"Unsupported mode: '{self.mode}'.")

    @abstractmethod
    def _process_example_identifiers(self, example_identifiers) -> Table:
        """
        Label or select the mono example identifiers.

        It is called once all files are read and before the examples are sorted.
        Subclasses that do not need it return the example identifiers unchanged.
        """

    @abstractmethod
    def _append_features(self, batch) -> Table:
        pass
