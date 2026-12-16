/*
 * Licensed to the Hipparchus project under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The Hipparchus project licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.hipparchus.optim.nonlinear.vector.constrained;

import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;

/** Sparse matrix assembly for quadratic programming. */
final class ADMMQPMatrices {
    /** Utility class; not instantiable. */
    private ADMMQPMatrices() { }

    /**
     * Concatenate the validated constraint matrices in row order.
     * @param n number of columns
     * @param blocks non-null constraint matrices with n columns, in output row order
     * @return stacked sparse matrix
     */
    static CompressedSparseColumnMatrix stack(final int n, final RealMatrix... blocks) {
        final CompressedSparseColumnMatrix[] matrices = new CompressedSparseColumnMatrix[blocks.length];
        final int[] offsets = new int[blocks.length];
        int m = 0;
        for (int b = 0; b < blocks.length; ++b) {
            matrices[b] = blocks[b] instanceof CompressedSparseColumnMatrix c ?
                    c : new CompressedSparseColumnMatrix(blocks[b]);
            offsets[b] = m;
            m = Math.addExact(m, matrices[b].getRowDimension());
        }
        final CompressedSparseColumnMatrix.Builder result = CompressedSparseColumnMatrix.builder(m, n);
        for (int j = 0; j < n; ++j) {
            final int column = j;
            for (int b = 0; b < blocks.length; ++b) {
                final int offset = offsets[b];
                matrices[b].forEachStoredEntry(column, (row, value) -> result.add(row + offset, column, value));
            }
        }
        return result.build();
    }

    /**
     * Select constraint rows in their original order without a dense intermediate.
     * @param a original sparse matrix
     * @param rowMap original-to-reduced row indices, or -1 for omitted rows
     * @param retained number of retained rows (strictly positive)
     * @return reduced constraint matrix
     */
    static CompressedSparseColumnMatrix selectRows(final CompressedSparseColumnMatrix a,
                                                  final int[] rowMap, final int retained) {
        final int n = a.getColumnDimension();
        final CompressedSparseColumnMatrix.Builder result = CompressedSparseColumnMatrix.builder(retained, n);
        for (int j = 0; j < n; ++j) {
            final int column = j;
            a.forEachStoredEntry(column, (row, value) -> {
                if (rowMap[row] >= 0) {
                    result.add(rowMap[row], column, value);
                }
            });
        }
        return result.build();
    }

    /**
     * Assemble the structural upper triangle of the regularized KKT matrix.
     * A diagonal entry is retained even when the Hessian diagonal is zero.
     * @param h symmetric Hessian, stored with both triangles
     * @param at transpose of the constraint matrix, or null for an unconstrained QP
     * @param sigma positive primal regularization
     * @param negativeDiagonal diagonal of the negative inverse penalty matrix
     * @return upper triangle of the KKT matrix
     */
    static CompressedSparseColumnMatrix kkt(final CompressedSparseColumnMatrix h,
                                           final CompressedSparseColumnMatrix at,
                                           final double sigma, final RealVector negativeDiagonal) {
        final int n = h.getRowDimension();
        final int m = at == null ? 0 : at.getColumnDimension();
        final CompressedSparseColumnMatrix.Builder result = CompressedSparseColumnMatrix.builder(n + m, n + m);
        for (int j = 0; j < n; ++j) {
            final int column = j;
            h.forEachStoredEntry(column, (row, value) -> {
                if (row < column) {
                    result.add(row, column, value);
                }
            });
            result.add(column, column, h.getEntry(column, column) + sigma);
        }
        for (int j = 0; j < m; ++j) {
            final int column = j;
            final int destination = n + j;
            at.forEachStoredEntry(column, (row, value) -> result.add(row, destination, value));
            result.add(destination, destination, negativeDiagonal.getEntry(j));
        }
        return result.build();
    }
}
