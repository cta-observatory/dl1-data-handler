"""Tests for core.mapper module."""

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from ctapipe.instrument import CameraGeometry

from dl1_data_handler.core import (
    AxialMapper,
    BicubicMapper,
    BilinearMapper,
    HexagdlyMapper,
    NearestNeighborMapper,
    OversamplingMapper,
    RebinMapper,
    ShiftingMapper,
    SquareMapper,
)
from dl1_data_handler.core.mapper.image import clear_mapping_cache


def load_camera_geometry(camera_name):
    """Load a camera geometry from the ctapipe cache, downloading if needed."""
    cache_root = Path(
        os.environ.get("CTAPIPE_CACHE", Path.home() / ".cache" / "ctapipe")
    )
    geometry_path = cache_root / "camera-geometries" / f"{camera_name}.ecsv"
    if not geometry_path.exists():
        geometry_path.parent.mkdir(parents=True, exist_ok=True)
        geometry = CameraGeometry.from_name(camera_name)
        geometry.to_table().write(
            geometry_path,
            format="ascii.ecsv",
            overwrite=True,
        )

    return CameraGeometry.from_table(geometry_path)


@pytest.fixture
def lstcam_geometry():
    """Fixture to provide LSTCam geometry."""
    return load_camera_geometry("LSTCam")


@pytest.fixture
def sample_image(lstcam_geometry):
    """Fixture to provide a sample image for testing."""
    return np.random.rand(lstcam_geometry.n_pixels, 1).astype(np.float32)


class TestInterpolationImageShape:
    """Test that interpolation_image_shape parameter works correctly (issue #171)."""

    @pytest.mark.parametrize(
        "mapper_class",
        [BilinearMapper, BicubicMapper, NearestNeighborMapper, RebinMapper],
    )
    def test_interpolation_image_shape_kwarg(self, lstcam_geometry, mapper_class):
        """Test that interpolation_image_shape can be set via kwarg.

        This is a regression test for issue #171 where passing
        interpolation_image_shape directly to mapper constructors
        was silently ignored.
        """
        # Request a custom interpolation grid size (smaller for RebinMapper for speed)
        custom_size = 10 if mapper_class == RebinMapper else 55

        mapper = mapper_class(
            geometry=lstcam_geometry, interpolation_image_shape=custom_size
        )

        # Verify the trait is set correctly
        assert mapper.interpolation_image_shape == custom_size, (
            f"{mapper_class.__name__}: interpolation_image_shape trait not set correctly"
        )

        # Verify the image_shape is updated
        assert mapper.image_shape == custom_size, (
            f"{mapper_class.__name__}: image_shape not updated to custom size"
        )

        # Verify the mapping table has the correct shape
        expected_mapping_cols = custom_size * custom_size
        assert mapper.mapping_table.shape[1] == expected_mapping_cols, (
            f"{mapper_class.__name__}: mapping_table shape incorrect"
        )

    @pytest.mark.parametrize(
        "mapper_class",
        [BilinearMapper, BicubicMapper, NearestNeighborMapper, RebinMapper],
    )
    def test_interpolation_image_shape_output(
        self, lstcam_geometry, sample_image, mapper_class
    ):
        """Test that the output image has the correct shape when interpolation_image_shape is set."""
        custom_size = 10 if mapper_class == RebinMapper else 138

        mapper = mapper_class(
            geometry=lstcam_geometry, interpolation_image_shape=custom_size
        )

        # Map the image
        mapped_image = mapper.map_image(sample_image)

        # Verify output shape
        expected_shape = (custom_size, custom_size, 1)
        assert mapped_image.shape == expected_shape, (
            f"{mapper_class.__name__}: output shape incorrect. Expected {expected_shape}, got {mapped_image.shape}"
        )

    @pytest.mark.parametrize(
        "mapper_class",
        [BilinearMapper, BicubicMapper, NearestNeighborMapper, RebinMapper],
    )
    def test_default_image_shape(self, lstcam_geometry, mapper_class):
        """Test that mappers use default image_shape when interpolation_image_shape is not set."""
        mapper = mapper_class(geometry=lstcam_geometry)

        # Default for LSTCam should be 110
        default_size = 110
        assert mapper.image_shape == default_size, (
            f"{mapper_class.__name__}: default image_shape incorrect"
        )
        assert mapper.interpolation_image_shape is None, (
            f"{mapper_class.__name__}: interpolation_image_shape should be None by default"
        )


class TestMapperBasicFunctionality:
    """Test basic functionality of all mapper classes."""

    @pytest.mark.parametrize(
        "mapper_class",
        [
            BilinearMapper,
            BicubicMapper,
            NearestNeighborMapper,
            RebinMapper,
            AxialMapper,
            HexagdlyMapper,
            OversamplingMapper,
            ShiftingMapper,
        ],
    )
    def test_hexagonal_mapper_instantiation(self, lstcam_geometry, mapper_class):
        """Test that hexagonal mappers can be instantiated."""
        mapper = mapper_class(geometry=lstcam_geometry)
        assert mapper is not None
        assert mapper.mapping_table is not None

    def test_square_mapper_instantiation(self):
        """Test that SquareMapper can be instantiated with square pixel camera."""
        # SCTCam has square pixels
        square_geometry = load_camera_geometry("SCTCam")
        mapper = SquareMapper(geometry=square_geometry)
        assert mapper is not None
        assert mapper.mapping_table is not None

        # Test output shape
        sample_square_image = np.random.rand(square_geometry.n_pixels, 1).astype(
            np.float32
        )
        mapped_image = mapper.map_image(sample_square_image)

        # Output should be square image with 1 channel
        assert len(mapped_image.shape) == 3
        assert mapped_image.shape[0] == mapped_image.shape[1]
        assert mapped_image.shape[2] == 1
        assert mapped_image.shape[0] == mapper.image_shape

    @pytest.mark.parametrize(
        "mapper_class",
        [
            BilinearMapper,
            BicubicMapper,
            NearestNeighborMapper,
            RebinMapper,
            AxialMapper,
            HexagdlyMapper,
            OversamplingMapper,
            ShiftingMapper,
        ],
    )
    def test_mapper_output_shape(self, lstcam_geometry, sample_image, mapper_class):
        """Test that mappers produce correctly shaped output."""
        mapper = mapper_class(geometry=lstcam_geometry)
        mapped_image = mapper.map_image(sample_image)

        # Output should be square image with 1 channel
        assert len(mapped_image.shape) == 3
        assert mapped_image.shape[0] == mapped_image.shape[1]
        assert mapped_image.shape[2] == 1

    @pytest.mark.parametrize(
        "mapper_class",
        [
            BilinearMapper,
            BicubicMapper,
            NearestNeighborMapper,
            RebinMapper,
            AxialMapper,
            HexagdlyMapper,
            OversamplingMapper,
            ShiftingMapper,
        ],
    )
    def test_mapper_multichannel(self, lstcam_geometry, mapper_class):
        """Test that mappers work with multi-channel input."""
        # Create a 2-channel image
        multichannel_image = np.random.rand(lstcam_geometry.n_pixels, 2).astype(
            np.float32
        )
        mapper = mapper_class(geometry=lstcam_geometry)
        mapped_image = mapper.map_image(multichannel_image)

        # Output should preserve the number of channels
        assert mapped_image.shape[2] == 2


class TestMapperBatchFunctionality:
    """Test batched image mapping functionality."""

    @pytest.mark.parametrize(
        "mapper_class",
        [
            BilinearMapper,
            BicubicMapper,
            NearestNeighborMapper,
            RebinMapper,
            AxialMapper,
            HexagdlyMapper,
            OversamplingMapper,
            ShiftingMapper,
        ],
    )
    def test_mapper_batch_images(self, lstcam_geometry, mapper_class):
        """Test that mappers support mapping multiple images at once.

        The batch interface should produce the same result as mapping each
        image individually, while returning an additional batch dimension.
        """
        rng = np.random.default_rng(42)

        n_images = 10
        n_channels = 2

        mapper = mapper_class(geometry=lstcam_geometry)

        # Create batch of images
        batch_images = rng.random(
            (
                n_images,
                lstcam_geometry.n_pixels,
                n_channels,
            ),
            dtype=np.float32,
        )

        # Map batch
        mapped_batch = mapper.map_image(batch_images)

        # Check batch output shape
        expected_shape = (
            n_images,
            mapper.image_shape,
            mapper.image_shape,
            n_channels,
        )

        assert mapped_batch.shape == expected_shape, (
            f"{mapper_class.__name__}: batch output shape incorrect. "
            f"Expected {expected_shape}, got {mapped_batch.shape}"
        )

        # Compare with individual mapping
        mapped_individual = np.stack(
            [mapper.map_image(batch_images[i]) for i in range(n_images)],
            axis=0,
        )

        np.testing.assert_allclose(
            mapped_batch,
            mapped_individual,
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"{mapper_class.__name__}: batch mapping differs from individual mapping",
        )


class TestRebinMapperMemoryValidation:
    """Test RebinMapper memory validation and functionality."""

    def test_rebinmapper_default_size_succeeds(self, lstcam_geometry):
        """Test that RebinMapper default size fits well within the default memory limit."""
        mapper = RebinMapper(geometry=lstcam_geometry)
        assert mapper is not None
        assert mapper.image_shape == 110
        assert mapper.mapping_table is not None

    def test_rebinmapper_exceeding_limit_raises_error(self, lstcam_geometry):
        """Test that RebinMapper raises ValueError when exceeding max_memory_gb."""
        with pytest.raises(
            ValueError, match="would require approximately.*GB of memory"
        ):
            RebinMapper(
                geometry=lstcam_geometry,
                interpolation_image_shape=110,
                max_memory_gb=0.01,
            )

        with pytest.raises(
            ValueError, match="would require approximately.*GB of memory"
        ):
            RebinMapper(
                geometry=lstcam_geometry,
                interpolation_image_shape=200,
                max_memory_gb=0.01,
            )

    def test_rebinmapper_error_message_helpful(self, lstcam_geometry):
        """Test that RebinMapper error message suggests alternatives."""
        try:
            RebinMapper(
                geometry=lstcam_geometry,
                interpolation_image_shape=200,
                max_memory_gb=0.01,
            )
            pytest.fail("Should have raised ValueError")
        except ValueError as e:
            error_msg = str(e)
            # Check that error message contains helpful information
            assert "BilinearMapper" in error_msg or "BicubicMapper" in error_msg
            assert "memory-efficient" in error_msg
            assert (
                "interpolation_image_shape" in error_msg or "image_shape" in error_msg
            )
            assert "GB of memory" in error_msg

    def test_rebinmapper_disable_memory_check(self, lstcam_geometry):
        """Test that RebinMapper memory check can be disabled with max_memory_gb=None."""
        mapper = RebinMapper(
            geometry=lstcam_geometry, interpolation_image_shape=10, max_memory_gb=None
        )
        assert mapper is not None
        assert mapper.mapping_table is not None

    def test_rebinmapper_custom_memory_limit(self, lstcam_geometry):
        """Test that RebinMapper respects custom max_memory_gb values."""
        # Default 110 size (~0.035 GB) should pass with 1 GB limit
        mapper = RebinMapper(
            geometry=lstcam_geometry, interpolation_image_shape=110, max_memory_gb=1
        )
        assert mapper is not None

        # Default 110 size (~0.035 GB) should fail with 0.01 GB limit
        with pytest.raises(
            ValueError, match="would require approximately.*GB of memory"
        ):
            RebinMapper(
                geometry=lstcam_geometry,
                interpolation_image_shape=110,
                max_memory_gb=0.01,
            )

    def test_rebinmapper_small_size_works(self, lstcam_geometry, sample_image):
        """Test that RebinMapper works with small interpolation_image_shape."""
        mapper = RebinMapper(geometry=lstcam_geometry, interpolation_image_shape=10)
        assert mapper is not None
        assert mapper.mapping_table is not None

        # Test that it can actually map an image
        mapped_image = mapper.map_image(sample_image)

        # Output should be square image with 1 channel
        assert len(mapped_image.shape) == 3
        assert mapped_image.shape[0] == mapped_image.shape[1]
        assert mapped_image.shape[2] == 1
        assert mapped_image.shape[0] == 10


class TestAxialMapperSpecific:
    """Test AxialMapper specific functionality."""

    def test_set_index_matrix_false(self, lstcam_geometry):
        """Test AxialMapper with set_index_matrix=False (default)."""
        mapper = AxialMapper(geometry=lstcam_geometry, set_index_matrix=False)
        assert mapper.index_matrix is None

    def test_set_index_matrix_true(self, lstcam_geometry):
        """Test AxialMapper with set_index_matrix=True."""
        mapper = AxialMapper(geometry=lstcam_geometry, set_index_matrix=True)
        assert mapper.index_matrix is not None
        # Index matrix should have the same shape as the output image
        assert mapper.index_matrix.shape == (mapper.image_shape, mapper.image_shape)


class TestHexagdlyMapperSpecific:
    """Test HexagdlyMapper specific functionality.

    Unlike the interpolation-based mappers, HexagdlyMapper places each pixel
    at an *exact* grid cell (no interpolation), verified against the
    camera's own neighbour graph. These tests cover that verification and
    the exact placement, on top of the generic contract tests above.
    """

    @pytest.mark.parametrize(
        "camera_name",
        ["LSTCam", "MAGICCam", "NectarCam", "FlashCam", "DigiCam", "VERITAS"],
    )
    def test_zero_neighbor_mismatches(self, camera_name):
        """The hex-grid addressing must exactly reproduce each camera's
        physical neighbour graph -- zero mismatches, not an approximation.

        DigiCam specifically regression-tests the chirality search in
        _HexGridTransform: its raw pixel index order is point-inverted
        (both axial q and r negated) relative to LSTCam, MAGICCam, NectarCam
        and FlashCam, which all happen to share one handedness. Without
        searching over both, DigiCam mismatched on every single pixel
        (1296/1296).

        VERITAS covers a geometry stored in mm rather than m.
        """
        geometry = load_camera_geometry(camera_name)
        mapper = HexagdlyMapper(geometry=geometry)
        assert mapper.grid_transform.neighbor_mismatch_count == 0

    def test_square_pixel_camera_rejected(self):
        """HexagdlyMapper only supports hexagonal-pixel cameras."""
        square_geometry = load_camera_geometry("SCTCam")
        with pytest.raises(ValueError, match="hexagonal pixel cameras"):
            HexagdlyMapper(geometry=square_geometry)

    def test_image_shape_is_square_padded(self, lstcam_geometry):
        """DLDataReader assumes a square image_shape; the (possibly
        non-square) hex grid must be padded to image_shape = max(H, W)."""
        mapper = HexagdlyMapper(geometry=lstcam_geometry)
        grid = mapper.grid_transform
        assert mapper.image_shape == max(grid.H, grid.W)

    def test_chirality_search_is_generic_not_camera_specific(self, lstcam_geometry):
        """A mirror image of a camera that already works (LSTCam) must map
        with zero mismatches too, so the addressing can't depend on one
        camera's handedness or be keyed off its name.

        This alone doesn't force the sign flip in _HexGridTransform's
        chirality search -- the mirrored lattice is matched by the first
        candidate. That path is exercised by DigiCam in
        test_zero_neighbor_mismatches, whose pixel layout needs the flipped
        sign.
        """
        # A mirror image is rotated the opposite way, so pix_rotation has to be
        # mirrored along with the pixels for the geometry to stay consistent --
        # ImageMapper aligns the lattice from pix_rotation before mapping.
        # TODO: Remove the legacy constructor when bumping the minimum ctapipe version.
        try:
            mirrored = CameraGeometry(
                name="LSTCam_mirrored_for_test",
                pix_id=lstcam_geometry.pix_id,
                pix_x=-lstcam_geometry.pix_x,
                pix_y=lstcam_geometry.pix_y,
                pix_area=lstcam_geometry.pix_area,
                pix_type=lstcam_geometry.pix_type,
                pix_rotation=-lstcam_geometry.pix_rotation,
            )
        except TypeError as error:
            if "unexpected keyword argument 'pix_x'" not in str(error):
                raise
            mirrored = CameraGeometry(
                name="LSTCam_mirrored_for_test",
                pix_id=lstcam_geometry.pix_id,
                pix_coord=SkyCoord(
                    x=-lstcam_geometry.pix_x,
                    y=lstcam_geometry.pix_y,
                    frame=lstcam_geometry.frame,
                ),
                pix_area=lstcam_geometry.pix_area,
                pix_type=lstcam_geometry.pix_type,
                pix_rotation=-lstcam_geometry.pix_rotation,
            )
        # Mirroring must not change the neighbour topology itself -- only the
        # handedness -- otherwise this wouldn't isolate the chirality issue.
        assert all(
            set(map(int, mirrored.neighbors[i]))
            == set(map(int, lstcam_geometry.neighbors[i]))
            for i in range(lstcam_geometry.n_pixels)
        )
        mapper = HexagdlyMapper(geometry=mirrored)
        assert mapper.grid_transform.neighbor_mismatch_count == 0

    def test_exact_pixel_placement_roundtrip(self, lstcam_geometry):
        """Every real camera pixel's value must land at exactly its
        row_idx/col_idx grid cell, with no interpolation/blending."""
        mapper = HexagdlyMapper(geometry=lstcam_geometry)
        grid = mapper.grid_transform

        image = np.arange(1, lstcam_geometry.n_pixels + 1, dtype=np.float32).reshape(
            -1, 1
        )
        mapped = mapper.map_image(image)

        for pixel_idx in range(lstcam_geometry.n_pixels):
            row, col = int(grid.row_idx[pixel_idx]), int(grid.col_idx[pixel_idx])
            assert mapped[row, col, 0] == pixel_idx + 1

        # Every non-pixel cell is empty padding.
        n_nonzero = np.count_nonzero(mapped[..., 0])
        assert n_nonzero == lstcam_geometry.n_pixels

    def test_origin_and_chirality_search_runs_once_not_per_image(
        self, lstcam_geometry, monkeypatch
    ):
        """The grid-origin/chirality candidate search must run only once, at
        mapper construction time -- never per map_image() call. If it ran per
        image, mapping a large dataset would pay the search cost on every
        single event instead of once per camera type.
        """
        from dl1_data_handler.core.mapper import hexagdly as image_mapper_module

        call_count = {"n": 0}
        original_mismatch = image_mapper_module._HexGridTransform._mismatch

        def counting_mismatch(cls, geometry, row, col):
            call_count["n"] += 1
            return original_mismatch(geometry, row, col)

        monkeypatch.setattr(
            image_mapper_module._HexGridTransform,
            "_mismatch",
            classmethod(counting_mismatch),
        )

        mapper = HexagdlyMapper(geometry=lstcam_geometry)
        n_calls_after_construction = call_count["n"]
        assert n_calls_after_construction > 0  # the search did run at construction

        rng = np.random.default_rng(0)
        for _ in range(20):
            image = rng.random((lstcam_geometry.n_pixels, 1)).astype(np.float32)
            mapper.map_image(image)

        assert call_count["n"] == n_calls_after_construction


class TestMapperOptimizationsAndContracts:
    """Tests for geometry immutability, channel order, caching, and normalization."""

    @pytest.mark.parametrize("mapper_class", [BilinearMapper, HexagdlyMapper])
    def test_geometry_not_mutated_in_place(self, lstcam_geometry, mapper_class):
        """Constructing a mapper must not mutate the caller's CameraGeometry."""
        orig_x = lstcam_geometry.pix_x.to_value("m").copy()
        orig_y = lstcam_geometry.pix_y.to_value("m").copy()
        orig_rot = lstcam_geometry.pix_rotation

        mapper_class(geometry=lstcam_geometry)

        np.testing.assert_array_equal(lstcam_geometry.pix_x.to_value("m"), orig_x)
        np.testing.assert_array_equal(lstcam_geometry.pix_y.to_value("m"), orig_y)
        assert lstcam_geometry.pix_rotation == orig_rot

    @pytest.mark.parametrize(
        "mapper_class,kwargs",
        [
            (BilinearMapper, {}),
            (BicubicMapper, {}),
            (NearestNeighborMapper, {}),
            (OversamplingMapper, {}),
            (AxialMapper, {}),
            (ShiftingMapper, {}),
            (HexagdlyMapper, {}),
            (RebinMapper, {"interpolation_image_shape": 10}),
        ],
    )
    def test_channel_order_channels_first_and_batched_api(
        self, lstcam_geometry, mapper_class, kwargs
    ):
        """Test channel_order='channels_first' and map_images_channel_first."""
        mapper = mapper_class(geometry=lstcam_geometry, **kwargs)
        rng = np.random.default_rng(123)
        n_images, n_channels = 4, 2

        img_2d = rng.random((lstcam_geometry.n_pixels, n_channels), dtype=np.float32)
        out_2d_cl = mapper.map_image(img_2d, channel_order="channels_last")
        out_2d_cf = mapper.map_image(img_2d, channel_order="channels_first")
        assert out_2d_cf.shape == (n_channels, mapper.image_shape, mapper.image_shape)
        np.testing.assert_array_equal(out_2d_cf, np.transpose(out_2d_cl, (2, 0, 1)))

        img_3d = rng.random(
            (n_images, lstcam_geometry.n_pixels, n_channels), dtype=np.float32
        )
        out_3d_cl = mapper.map_image(img_3d, channel_order="channels_last")
        out_3d_cf = mapper.map_image(img_3d, channel_order="channels_first")
        assert out_3d_cf.shape == (
            n_images,
            n_channels,
            mapper.image_shape,
            mapper.image_shape,
        )
        np.testing.assert_array_equal(out_3d_cf, np.transpose(out_3d_cl, (0, 3, 1, 2)))

        raw_bcp = np.ascontiguousarray(img_3d.transpose(0, 2, 1))
        fast_cf = mapper.map_images_channel_first(
            raw_bcp, channel_order="channels_first"
        )
        fast_cl = mapper.map_images_channel_first(
            raw_bcp, channel_order="channels_last"
        )
        np.testing.assert_allclose(fast_cf, out_3d_cf, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(fast_cl, out_3d_cl, rtol=1e-6, atol=1e-6)

    def test_square_mapper_channel_order_and_batched_api(self):
        """Test channel_order='channels_first' and map_images_channel_first for SquareMapper."""
        square_geometry = load_camera_geometry("SCTCam")
        mapper = SquareMapper(geometry=square_geometry)
        rng = np.random.default_rng(7)
        img_3d = rng.random((3, square_geometry.n_pixels, 2), dtype=np.float32)

        out_cl = mapper.map_image(img_3d, channel_order="channels_last")
        out_cf = mapper.map_image(img_3d, channel_order="channels_first")
        np.testing.assert_array_equal(out_cf, np.transpose(out_cl, (0, 3, 1, 2)))

        raw_bcp = np.ascontiguousarray(img_3d.transpose(0, 2, 1))
        fast_cf = mapper.map_images_channel_first(
            raw_bcp, channel_order="channels_first"
        )
        fast_cl = mapper.map_images_channel_first(
            raw_bcp, channel_order="channels_last"
        )
        np.testing.assert_allclose(fast_cf, out_cf, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(fast_cl, out_cl, rtol=1e-6, atol=1e-6)

    def test_mapping_cache_reuse_and_clear(self, lstcam_geometry, sample_image):
        """Repeated mapper instantiation reuses cached table and clear_mapping_cache resets it."""
        clear_mapping_cache()
        m1 = BilinearMapper(geometry=lstcam_geometry)
        m2 = BilinearMapper(geometry=lstcam_geometry)
        assert m1.mapping_table.nnz == m2.mapping_table.nnz
        np.testing.assert_array_equal(
            m1.map_image(sample_image), m2.map_image(sample_image)
        )

        clear_mapping_cache()
        m3 = BilinearMapper(geometry=lstcam_geometry)
        np.testing.assert_allclose(
            m1.map_image(sample_image), m3.map_image(sample_image), rtol=1e-6, atol=1e-6
        )

    def test_bicubic_and_rebin_interior_unit_normalization(self, lstcam_geometry):
        """BicubicMapper and RebinMapper must map constant-1 interior pixels close to 1.0."""
        ones = np.ones((lstcam_geometry.n_pixels, 1), dtype=np.float32)

        bicubic = BicubicMapper(geometry=lstcam_geometry)
        bicubic_img = bicubic.map_image(ones)[:, :, 0]
        h_b = bicubic.image_shape
        bicubic_center = bicubic_img[h_b // 4 : 3 * h_b // 4, h_b // 4 : 3 * h_b // 4]
        np.testing.assert_allclose(bicubic_center, 1.0, atol=1e-4)

        rebin = RebinMapper(geometry=lstcam_geometry, interpolation_image_shape=10)
        rebin_img = rebin.map_image(ones)[:, :, 0]
        rebin_center = rebin_img[3:7, 3:7]
        np.testing.assert_allclose(rebin_center, 1.0, atol=1e-4)
