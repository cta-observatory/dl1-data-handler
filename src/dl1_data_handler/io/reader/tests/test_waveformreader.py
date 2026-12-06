import numpy as np
import pytest
from traitlets.config.loader import Config

import dl1_data_handler.io.reader.waveform as waveform_module
from dl1_data_handler.io import DLWaveformReader
from dl1_data_handler.io.reader.waveform import (
    clean_waveform,
    get_unmapped_waveform,
    get_unmapped_waveforms_batch,
)


def test_r1_waveform_reading(r1_gamma_file):
    """check reading from pixel-wise waveform data files"""
    # Create a configuration suitable for the test
    config = Config(
        {
            "DLWaveformReader": {
                "allowed_tels": [4],
                "sequence_length": 20,
            },
        }
    )
    # Create an image reader and test basic properties
    with DLWaveformReader(input_url_signal=[r1_gamma_file], config=config) as r1_reader:
        assert r1_reader.get_n_events() == 1  # nosec
        assert r1_reader.tel_type == "LST_LST_LSTCam"  # nosec
        # Test the generation of a mono batch
        mono_batch = r1_reader.generate_mono_batch([0])
        assert mono_batch["tel_id"] == 4  # nosec
        assert mono_batch["features"].shape == (1, 110, 110, 20)  # nosec

        batch_dict = r1_reader.generate_batch_dict([0])
        assert list(batch_dict.keys()) == mono_batch.colnames
        np.testing.assert_array_equal(
            batch_dict["features"], mono_batch["features"].data
        )


def test_r1_waveform_channels_first(r1_gamma_file):
    """Test DLWaveformReader with channel_order='channels_first'."""
    config_cl = Config(
        {
            "DLWaveformReader": {
                "allowed_tels": [4],
                "sequence_length": 20,
                "channel_order": "channels_last",
            },
        }
    )
    config_cf = Config(
        {
            "DLWaveformReader": {
                "allowed_tels": [4],
                "sequence_length": 20,
                "channel_order": "channels_first",
            },
        }
    )
    with (
        DLWaveformReader(input_url_signal=[r1_gamma_file], config=config_cl) as r_cl,
        DLWaveformReader(input_url_signal=[r1_gamma_file], config=config_cf) as r_cf,
    ):
        assert r_cf.input_shape == (20, 110, 110)
        b_cl = r_cl.generate_mono_batch([0])
        b_cf = r_cf.generate_mono_batch([0])
        assert b_cf["features"].shape == (1, 20, 110, 110)
        np.testing.assert_array_equal(
            b_cf["features"].data, np.transpose(b_cl["features"].data, (0, 3, 1, 2))
        )


def test_waveform_boundary_crop_and_batch_parity():
    """Peak at sample 0 or readout_length - 1 must still return full sequence_length."""
    n_pix, readout_len, seq_len = 5, 40, 16
    settings = {
        "seq_length": seq_len,
        "readout_length": readout_len,
        "seq_position": "maximum",
        "waveform_scale": 1.0,
        "waveform_offset": 0,
        "cleaning_type": None,
        "DBSCAN_params": None,
    }
    wvf_start = np.zeros((1, n_pix, readout_len), dtype=np.float32)
    wvf_start[0, :, 0] = 50.0
    wvf_end = np.zeros((1, n_pix, readout_len), dtype=np.float32)
    wvf_end[0, :, readout_len - 1] = 80.0

    ev_start = {"waveform": wvf_start}
    ev_end = {"waveform": wvf_end}
    out_start = get_unmapped_waveform(ev_start, settings)
    out_end = get_unmapped_waveform(ev_end, settings)
    assert out_start.shape == (n_pix, seq_len)
    assert out_end.shape == (n_pix, seq_len)
    np.testing.assert_array_equal(out_start[:, 0], 50.0)
    np.testing.assert_array_equal(out_end[:, -1], 80.0)

    batch_rows = {
        "waveform": np.stack([wvf_start, wvf_end], axis=0),
    }
    batched = get_unmapped_waveforms_batch(batch_rows, settings)
    assert batched.shape == (2, n_pix, seq_len)
    np.testing.assert_array_equal(batched[0], out_start)
    np.testing.assert_array_equal(batched[1], out_end)


def test_clean_waveform_not_implemented():
    """Verify clean_waveform raises NotImplementedError."""
    with pytest.raises(NotImplementedError):
        clean_waveform(np.zeros((4, 10), dtype=np.float32), None, {})


def test_waveform_module_no_duplicate_readers():
    """Ensure duplicate reader classes from old module tail are removed."""
    assert not hasattr(waveform_module, "DLTriggerReader")
    assert not hasattr(waveform_module, "DLFeatureVectorReader")
