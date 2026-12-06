"""
This module defines the ``ImageMapper`` subclass ``BicubicMapper`` that hold the basic functionality for mapping raw 1D vectors into 2D mapped images using bicubic interpolation.
"""

import numpy as np
from ctapipe.core.traits import Int
from ctapipe.instrument.camera import PixelShape
from scipy import spatial
from scipy.sparse import coo_matrix

from dl1_data_handler.core.mapper.image import ImageMapper

__all__ = ["BicubicMapper"]


class BicubicMapper(ImageMapper):
    """
    BicubicMapper maps images from a hexagonal pixel grid to
    a square pixel grid using bicubic interpolation.

    This class is used to generate a mapping table that maps input grid points
    to output grid points using bicubic interpolation. The mapping table is
    normalized to ensure that the intensity of the pixels is preserved. It
    leverages Delaunay triangulation to find the nearest neighbors and second
    nearest neighbors for the interpolation process.
    """

    interpolation_image_shape = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Integer to overwrite the default shape of the resulting mapped image."
            "Only available for interpolation and rebinning methods."
        ),
    ).tag(config=True)

    def __init__(
        self,
        geometry,
        config=None,
        parent=None,
        **kwargs,
    ):
        super().__init__(
            geometry=geometry,
            config=config,
            parent=parent,
            **kwargs,
        )

        if geometry.pix_type != PixelShape.HEXAGON:
            raise ValueError(
                f"BicubicMapper is only available for hexagonal pixel cameras. Pixel type of the selected camera is '{geometry.pix_type}'."
            )

        # At the edges of the cameras the mapping methods run into issues.
        # Therefore, we are using a default padding to ensure that the camera pixels aren't affected.
        # The default padding is removed after the conversion is finished.
        self.internal_pad = 3
        if self.interpolation_image_shape is not None:
            self.image_shape = self.interpolation_image_shape
        self.internal_shape = self.image_shape + self.internal_pad * 2

        cache_extra = (int(self.image_shape),)
        if not self._try_load_cached_mapping(cache_extra):
            # Creating the hexagonal and the output grid for the conversion methods.
            input_grid, output_grid = super()._get_grids_for_interpolation()
            # Calculate the mapping table
            self.mapping_table = self._generate_table(input_grid, output_grid)
            self._save_cached_mapping(cache_extra)

    def _generate_table(self, input_grid, output_grid):
        #
        #                 /\        /\
        #                /  \      /  \
        #               /    \    /    \
        #              / 2NN  \  / 2NN  \
        #             /________\/________\
        #            /\        /\        /\
        #           /  \  NN  /  \  NN  /  \
        #          /    \    /    \    /    \
        #         / 2NN  \  /  .   \  /  2NN \
        #        /________\/________\/________\
        #                 /\        /\
        #                /  \  NN  /  \
        #               /    \    /    \
        #              / 2NN  \  / 2NN  \
        #             /________\/________\
        #

        # Drawing Delaunay triangulation on the hex grid
        tri = spatial.Delaunay(input_grid)

        # Precompute for every simplex s and neighbor edge k the vertex of tri.neighbors[s, k]
        # opposite to the shared edge with s.
        n_simplices = tri.simplices.shape[0]
        opp_vertex = np.full((n_simplices, 3), -1, dtype=np.int64)
        for k in range(3):
            nb = tri.neighbors[:, k]
            s_valid = np.flatnonzero(nb >= 0)
            nb_verts = tri.simplices[nb[s_valid]]
            s_verts = tri.simplices[s_valid]
            is_opp = (nb_verts[:, :, None] != s_verts[:, None, :]).all(axis=2)
            opp_vertex[s_valid, k] = nb_verts[is_opp]

        # Map internal flat index -> final cropped & vertically flipped column index
        pad = self.internal_pad
        h = self.image_shape
        y_int, x_int = np.divmod(
            np.arange(self.internal_shape * self.internal_shape), self.internal_shape
        )
        in_crop = (
            (y_int >= pad)
            & (y_int < self.internal_shape - pad)
            & (x_int >= pad)
            & (x_int < self.internal_shape - pad)
        )
        y_crop = (h - 1) - (y_int - pad)
        x_crop = x_int - pad
        out_col_map = np.where(in_crop, y_crop * h + x_crop, -1)

        simplex_index = tri.find_simplex(output_grid)
        safe_s = np.maximum(simplex_index, 0)
        simplex_index_nn = np.where(
            simplex_index[:, None] >= 0, tri.neighbors[safe_s], -1
        )
        table_simplex = tri.simplices[safe_s]
        has_valid_nn_neighbors = (
            in_crop & (simplex_index >= 0) & (simplex_index_nn >= 0).all(axis=1)
        )

        rows_parts, cols_parts, vals_parts = [], [], []

        # NN big triangle
        valid_nn = has_valid_nn_neighbors & (table_simplex < self.n_pixels).any(axis=1)
        if np.any(valid_nn):
            c_nn = opp_vertex[simplex_index[valid_nn]]
            w_nn = super()._get_weights(
                input_grid[c_nn], output_grid[valid_nn]
            ) / np.float32(4.0)
            rows_parts.append(c_nn.ravel())
            cols_parts.append(np.repeat(out_col_map[valid_nn], 3))
            vals_parts.append(w_nn.ravel())

        # Three 2NN big triangles
        for i in range(3):
            s_nn_i = simplex_index_nn[:, i]
            safe_nn = np.maximum(s_nn_i, 0)
            s_2nn_i = np.where(s_nn_i[:, None] >= 0, tri.neighbors[safe_nn], -1)
            t_nn_i = tri.simplices[safe_nn]
            valid_2nn = (
                has_valid_nn_neighbors
                & (s_2nn_i >= 0).all(axis=1)
                & (t_nn_i < self.n_pixels).any(axis=1)
            )
            if np.any(valid_2nn):
                c_2nn = opp_vertex[s_nn_i[valid_2nn]]
                w_2nn = super()._get_weights(
                    input_grid[c_2nn], output_grid[valid_2nn]
                ) / np.float32(4.0)
                rows_parts.append(c_2nn.ravel())
                cols_parts.append(np.repeat(out_col_map[valid_2nn], 3))
                vals_parts.append(w_2nn.ravel())

        if not rows_parts:
            return coo_matrix((self.n_pixels, h * h), dtype=np.float32).tocsr()

        all_rows = np.concatenate(rows_parts)
        all_cols = np.concatenate(cols_parts)
        all_vals = np.concatenate(vals_parts)
        keep = (all_rows >= 0) & (all_rows < self.n_pixels)
        return coo_matrix(
            (all_vals[keep], (all_rows[keep], all_cols[keep])),
            shape=(self.n_pixels, h * h),
            dtype=np.float32,
        ).tocsr()

    def _get_triangle(self, tri, hex_grid, simplex_index_NN, table_simplex):
        """
        :param tri: a Delaunay triangulation.
        :param hex_grid: a 2D numpy array (hexagonal grid).
        :param simplex_index_NN: a numpy array containing the indexes of the three neighboring simplexes.
        :param table_simplex: a numpy array containing the three indexes (hexaganol grid) of the target simplex.
        :return: two numpy array containing the three corner points and simplexes.
        """
        # This function is calculating the corner points (marked as 'X') and simplexes
        # for the nearest neighbor (NN) triangles. The function returns a bigger triangle,
        # which contains four Delaunay triangles.
        #
        #            X--------------------X
        #             \        /\        /
        #              \  NN  /  \  NN  /
        #               \    /    \    /
        #                \  /  .   \  /
        #                 \/________\/
        #                  \        /
        #                   \  NN  /
        #                    \    /
        #                     \  /
        #                      X
        #

        corner_points = []
        corner_simplexes = []
        for neighbors in np.arange(3):
            table_simplex_NN = tri.simplices[simplex_index_NN[neighbors]]
            simplex = np.array(list(set(table_simplex_NN) - set(table_simplex)))
            simplex = np.squeeze(simplex, axis=0)
            corner_simplexes.append(simplex)
            corner_points.append(hex_grid[simplex])
        corner_points = np.array(corner_points)
        corner_simplexes = np.array(corner_simplexes)
        corner_points = np.expand_dims(corner_points, axis=0)
        return corner_points, corner_simplexes
