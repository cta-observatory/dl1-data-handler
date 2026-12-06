"""
This module defines the ``ImageMapper`` subclass ``RebinMapper`` that hold the basic functionality for mapping raw 1D vectors into 2D mapped images using the rebinning method.
"""

import numpy as np
from ctapipe.core.traits import Float, Int
from ctapipe.instrument.camera import PixelShape
from scipy import spatial
from scipy.sparse import coo_matrix

from dl1_data_handler.core.mapper.image import ImageMapper

__all__ = ["RebinMapper"]


class RebinMapper(ImageMapper):
    """
    RebinMapper maps images from a hexagonal pixel grid to
    a square pixel grid using a rebinning technique.

    This class extends the functionality of ImageMapper by implementing
    methods to generate a rebinning mapping table and perform the transformation.
    Hexagonal pixels are rebinned or reshaped to square pixels, which preserve
    the intensity of the pixels. It is particularly useful for
    applications where a simple and efficient rebinning of pixel data is required.
    """

    interpolation_image_shape = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Integer to overwrite the default shape of the resulting mapped image."
            "Only available for interpolation and rebinning methods."
        ),
    ).tag(config=True)

    max_memory_gb = Float(
        default_value=10,
        allow_none=True,
        help=(
            "Maximum memory in GB that RebinMapper is allowed to allocate. "
            "Set to None to disable memory checks. Default is 10 GB. "
            "Note: RebinMapper uses approximately (image_shape * 10)^2 * 28 bytes "
            "during table construction."
        ),
    ).tag(config=True)

    def __init__(
        self,
        geometry,
        config=None,
        parent=None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        config : traitlets.loader.Config
            Configuration specified by config file or cmdline arguments.
            Used to set traitlet values.
            This is mutually exclusive with passing a ``parent``.
        parent : ctapipe.core.Component or ctapipe.core.Tool
            Parent of this component in the configuration hierarchy,
            this is mutually exclusive with passing ``config``
        """

        super().__init__(
            geometry=geometry,
            config=config,
            parent=parent,
            **kwargs,
        )

        if geometry.pix_type != PixelShape.HEXAGON:
            raise ValueError(
                f"RebinMapper is only available for hexagonal pixel cameras. Pixel type of the selected camera is '{geometry.pix_type}'."
            )

        # At the edges of the cameras the mapping methods run into issues.
        # Therefore, we are using a default padding to ensure that the camera pixels aren't affected.
        # The default padding is removed after the conversion is finished.
        self.internal_pad = 3
        if self.interpolation_image_shape is not None:
            self.image_shape = self.interpolation_image_shape
        self.internal_shape = self.image_shape + self.internal_pad * 2
        self.rebinning_mult_factor = 10

        # Validate memory requirements before proceeding (if max_memory_gb is set)
        if self.max_memory_gb is not None:
            # Fine grid output_grid (float64 x2) + nn_index (int64) + sparse coordinate arrays (~28 bytes/point)
            fine_grid_size = (self.internal_shape * self.rebinning_mult_factor) ** 2
            estimated_memory_gb = (fine_grid_size * 28) / (1024**3)

            if estimated_memory_gb > self.max_memory_gb:
                raise ValueError(
                    f"RebinMapper with image_shape={self.image_shape} would require "
                    f"approximately {estimated_memory_gb:.4f} GB of memory, which exceeds "
                    f"the limit of {self.max_memory_gb:.4f} GB. "
                    f"To allow this allocation, set max_memory_gb to a higher value or None. "
                    f"Alternatively, consider using a smaller interpolation_image_shape "
                    f"or use BilinearMapper or BicubicMapper instead, which are more memory-efficient."
                )

        cache_extra = (int(self.image_shape), int(self.rebinning_mult_factor))
        if not self._try_load_cached_mapping(cache_extra):
            # Creating the hexagonal and the output grid for the conversion methods.
            input_grid, output_grid = super()._get_grids_for_interpolation()
            # Calculate the mapping table
            self.mapping_table = self._generate_table(input_grid, output_grid)
            self._save_cached_mapping(cache_extra)

    def _generate_table(self, input_grid, output_grid):
        # Finding the nearest point in the hexagonal grid for each fine subpixel
        tree = spatial.cKDTree(input_grid)
        m = self.rebinning_mult_factor
        nn_index = tree.query(output_grid)[1].reshape(
            self.internal_shape, m, self.internal_shape, m
        )
        pad = self.internal_pad
        nn_sub = nn_index[
            pad : self.internal_shape - pad,
            :,
            pad : self.internal_shape - pad,
            :,
        ]
        nn_sub = np.flip(nn_sub, axis=0)
        h = self.image_shape
        in_rows = nn_sub.transpose(0, 2, 1, 3).reshape(h * h, m * m).ravel()
        out_cols = np.repeat(np.arange(h * h, dtype=np.int32), m * m)
        valid = in_rows < self.n_pixels
        weights = np.full(np.count_nonzero(valid), 1.0 / (m * m), dtype=np.float32)
        return coo_matrix(
            (weights, (in_rows[valid], out_cols[valid])),
            shape=(self.n_pixels, h * h),
            dtype=np.float32,
        ).tocsr()
