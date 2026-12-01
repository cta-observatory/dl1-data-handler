import shutil

import numpy as np
import pytest
import tables
from traitlets import TraitError
from traitlets.config.loader import Config

from dl1_data_handler.io import (
    DLImageReader,
    get_unmapped_image,
)


@pytest.fixture
def dl1_image_reader(dl1_gamma_file):
    config = Config({"DLImageReader": {"allowed_tels": [4]}})
    return DLImageReader(input_url_signal=[dl1_gamma_file], config=config)


def test_dl1_image_reading(dl1_image_reader):
    """check reading from pixel-wise image data files"""

    # Test basic properties
    assert dl1_image_reader.get_n_events() == 1  # nosec
    assert dl1_image_reader.tel_type == "LST_LST_LSTCam"  # nosec
    # Test the generation of a mono batch
    mono_batch = dl1_image_reader.generate_mono_batch([0])
    assert mono_batch["tel_id"] == 4  # nosec
    assert mono_batch["features"].shape == (1, 110, 110, 2)  # nosec
    # Check that the columns that are kept have no NaN values
    for col in dl1_image_reader.example_ids_keep_columns:
        assert not np.isnan(mono_batch[col][0])  # nosec
    # Check that the transformation is also present and has no NaN values
    assert mono_batch["log_true_energy"][0] == np.log10(mono_batch["true_energy"][0])  # nosec
    assert mono_batch["impact_radius"][0] == np.sqrt(
        mono_batch["true_core_y"][0] ** 2 + mono_batch["true_core_x"][0] ** 2
    )  # nosec


def test_dl1_hillas_parameter_extraction(dl1_image_reader):
    """Test DL1 reader extracts hillas parameters correctly and handles missing keys."""

    hillas_names_1 = dl1_image_reader.dl1b_parameter_colnames

    hillas_names_2 = [
        "obs_id",
        "event_id",
        "tel_id",
        "hillas_intensity",
        "hillas_skewness",
        "hillas_kurtosis",
        "NO_NAME",  # Include a non-existent name
    ]

    batch = dl1_image_reader.generate_mono_batch([0])

    # Test with full set of valid names
    hillas = dl1_image_reader.get_parameters(batch, hillas_names_1)
    present_count = sum(name in hillas for name in hillas_names_1)

    assert present_count == len(hillas_names_1), (
        f"Missing parameters: {set(hillas_names_1) - hillas.keys()}"
    )  # nosec

    # Test with one invalid parameter name included
    hillas_partial = dl1_image_reader.get_parameters(batch, hillas_names_2)
    present_count_partial = sum(name in hillas_partial for name in hillas_names_2)

    assert present_count_partial < len(hillas_names_2), (
        "Unexpected match for invalid parameter"
    )  # nosec

    assert "NO_NAME" not in hillas_partial, "'NO_NAME' should not be in the result"  # nosec

    hillas_all = dl1_image_reader.get_parameters(batch)

    assert list(hillas_all.keys()) == dl1_image_reader.dl1b_parameter_colnames  # nosec


def test_get_unmapped_image_log():
    """check reading log_image from unmapped image data"""
    dl1_event = {
        "image": np.array([10.0, 100.0, 0.0, -5.0], dtype=np.float32),
        "image_mask": np.array([1, 1, 0, 0], dtype=np.int32),
        "peak_time": np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32),
    }
    transforms = {
        "image_scale": 1.0,
        "image_offset": 0.0,
        "peak_time_scale": 1.0,
        "peak_time_offset": 0.0,
    }
    channels = ["image", "log_image"]

    unmapped = get_unmapped_image(dl1_event, channels, transforms)

    image = unmapped[:, 0]
    log_image = unmapped[:, 1]

    valid = image > 0
    np.testing.assert_allclose(log_image[valid], np.log10(image[valid]))
    # For invalid values, the original values should remain unchanged
    np.testing.assert_allclose(log_image[~valid], image[~valid])


def test_empty_input_url_signal():
    """Test that a TraitError is raised if input_url_signal is empty."""
    with pytest.raises(
        TraitError, match="The 'input_url_signal' list cannot be empty."
    ):
        DLImageReader(input_url_signal=[])


PROTON_PRIMARY_ID = 101


def _copy_as_background(dl1_file, output_file, primary_id=PROTON_PRIMARY_ID):
    """Copy a DL1 file and overwrite its particle type to mimic a background file."""
    shutil.copy(dl1_file, output_file)
    with tables.open_file(output_file, mode="r+") as h5_file:
        shower_table = h5_file.root.simulation.event.subarray.shower
        shower_table.modify_column(
            colname="true_shower_primary_id",
            column=np.full(shower_table.nrows, primary_id),
        )
    return output_file


@pytest.fixture
def stereo_config():
    return Config(
        {
            "DLImageReader": {
                "mode": "stereo",
                # FlashCam telescopes with events after the quality selection
                "allowed_tels": [9, 29],
            }
        }
    )


def test_stereo_signal_background_sharing_event_ids(
    dl1_gamma_file, tmp_path, stereo_config
):
    """Signal and background events sharing (obs_id, event_id) stay separate in stereo mode."""
    # The copied file mimics a proton file sharing all run numbers and event IDs
    background_file = _copy_as_background(
        dl1_gamma_file, tmp_path / "background.dl1.h5"
    )
    signal_only = DLImageReader(input_url_signal=[dl1_gamma_file], config=stereo_config)
    reader = DLImageReader(
        input_url_signal=[dl1_gamma_file],
        input_url_background=[background_file],
        config=stereo_config,
    )
    # Every event of the copied file must be counted as its own example
    n_events = signal_only.get_n_events()
    assert n_events > 0  # nosec
    assert reader.get_n_events() == 2 * n_events  # nosec
    assert reader.n_signal_events == n_events  # nosec
    assert reader.n_bkg_events == n_events  # nosec
    # Each stereo example must contain exactly one event (one file, one class)
    for idx in range(reader.get_n_events()):
        batch = reader.generate_stereo_batch([idx])
        assert len(np.unique(batch["file_index"])) == 1  # nosec
        assert len(np.unique(batch["true_shower_primary_class"])) == 1  # nosec
        assert len(np.unique(batch["true_shower_primary_id"])) == 1  # nosec


def test_same_particle_type_for_signal_and_background(
    dl1_gamma_file, tmp_path, stereo_config
):
    """A ValueError is raised if signal and background share the same particle type."""
    background_file = tmp_path / "background.dl1.h5"
    shutil.copy(dl1_gamma_file, background_file)
    with pytest.raises(ValueError, match="share the particle type"):
        DLImageReader(
            input_url_signal=[dl1_gamma_file],
            input_url_background=[background_file],
            config=stereo_config,
        )


def test_stereo_with_single_telescope(dl1_gamma_file):
    """A ValueError is raised if only one telescope is selected in stereo mode."""
    config = Config({"DLImageReader": {"mode": "stereo", "allowed_tels": [4]}})
    with pytest.raises(ValueError, match="at least two selected telescopes"):
        DLImageReader(input_url_signal=[dl1_gamma_file], config=config)


def test_stereo_min_telescopes_against_selection(dl1_gamma_file):
    """Stereo selection must contain at least the configured minimum."""
    min_telescopes = 3
    config = Config(
        {
            "DLImageReader": {
                "mode": "stereo",
                "allowed_tels": [9, 29],
                "min_telescopes": min_telescopes,
            }
        }
    )
    with pytest.raises(
        ValueError,
        match="Configured min_telescopes is 3, but there are only 2 selected telescopes",
    ):
        DLImageReader(input_url_signal=[dl1_gamma_file], config=config)
