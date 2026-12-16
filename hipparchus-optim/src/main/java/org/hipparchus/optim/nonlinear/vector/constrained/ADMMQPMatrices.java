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

import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.CompressedSparseColumnMatrix.ColumnEntryConsumer;
import org.hipparchus.linear.CompressedSparseColumnMatrix.EntryConsumer;
import org.hipparchus.linear.DiagonalMatrix;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;

/** Sparse matrix assembly for quadratic programming. */
final class ADMMQPMatrices {
    /** Utility class; not instantiable. */
    private ADMMQPMatrices() { }

    /** Visit a column without copying the input matrix. CSC entries include structural zeros.
     * @param matrix coefficient matrix
     * @param column column to visit
     * @param consumer coefficient visitor
     */
    static void forEachInColumn(final RealMatrix matrix, final int column, final ColumnEntryConsumer consumer) {
        if (matrix instanceof CompressedSparseColumnMatrix csc) {
            csc.forEachStoredEntry(column, consumer);
        } else if (matrix instanceof DiagonalMatrix) {
            consumer.accept(column, matrix.getEntry(column, column));
        } else {
            final int rows = matrix.getRowDimension();
            for (int row = 0; row < rows; ++row) {
                final double value = matrix.getEntry(row, column);
                if (value != 0.0) {
                    consumer.accept(row, value);
                }
            }
        }
    }

    /** Visit the coefficients of a matrix in column order.
     * @param matrix coefficient matrix
     * @param consumer coefficient visitor
     */
    static void forEachEntry(final RealMatrix matrix, final EntryConsumer consumer) {
        if (matrix instanceof CompressedSparseColumnMatrix csc) {
            csc.forEachStoredEntry(consumer);
            return;
        }
        for (int j = 0; j < matrix.getColumnDimension(); ++j) {
            final int column = j;
            forEachInColumn(matrix, column, (row, value) -> consumer.accept(row, column, value));
        }
    }

    /**
     * Read-only view of the effective rows of the supplied constraint blocks.
     * Each two-sided constraint has one row. Variable bounds use an implicit
     * identity after the linear blocks.
     * @param columns number of variables
     * @param blocks linear constraint matrices in input order
     * @param rowMap effective row index for each original row, or -1 for a free row
     * @param rows number of effective rows
     */
    record Constraints(int columns, RealMatrix[] blocks, int[] rowMap, int rows) {

        /** Check whether a single block supplies all effective rows unchanged.
         * @return true for direct access to the first block
         */
        private boolean singleBlock() {
            return blocks.length == 1 && blocks[0].getRowDimension() == rows && rowMap[rows - 1] == rows - 1;
        }

        /** Visit the effective entries of one column in row order.
         * @param column variable index
         * @param consumer coefficient visitor
         */
        void forEachStoredEntry(final int column, final ColumnEntryConsumer consumer) {
            if (singleBlock()) {
                forEachInColumn(blocks[0], column, consumer);
                return;
            }
            int start = 0;
            for (final RealMatrix block : blocks) {
                final int offset = start;
                forEachInColumn(block, column, (row, value) -> {
                    final int target = rowMap[offset + row];
                    if (target >= 0) {
                        consumer.accept(target, value);
                    }
                });
                start += block.getRowDimension();
            }
            if (start < rowMap.length && rowMap[start + column] >= 0) {
                consumer.accept(rowMap[start + column], 1.0);
            }
        }

        /** Visit all effective coefficients in column order.
         * @param consumer coefficient visitor
         */
        void forEachStoredEntry(final EntryConsumer consumer) {
            if (singleBlock()) {
                forEachEntry(blocks[0], consumer);
                return;
            }
            for (int j = 0; j < columns; ++j) {
                final int column = j;
                forEachStoredEntry(column, (row, value) -> consumer.accept(row, column, value));
            }
        }

        /** Multiply the effective constraint matrix by a primal vector.
         * @param x primal vector
         * @return A x
         */
        RealVector operate(final RealVector x) {
            if (singleBlock()) {
                return blocks[0].operate(x);
            }
            final double[] result = new double[rows];
            forEachStoredEntry((row, column, value) -> result[row] += value * x.getEntry(column));
            return new ArrayRealVector(result, false);
        }

        /** Multiply the transpose by a vector of multipliers.
         * @param y signed multipliers
         * @return A^T y
         */
        RealVector preMultiply(final RealVector y) {
            if (singleBlock()) {
                return blocks[0].preMultiply(y);
            }
            final double[] result = new double[columns];
            forEachStoredEntry((row, column, value) -> result[column] += value * y.getEntry(row));
            return new ArrayRealVector(result, false);
        }
    }

    /**
     * Assemble the structural upper triangle of the regularized KKT matrix.
     * A diagonal entry is retained even when the Hessian diagonal is zero.
     * @param h symmetric Hessian, stored with both triangles
     * @param a constraint matrix, or null for an unconstrained QP
     * @param rowMap original to active row indices for polishing, or null for all rows
     * @param sigma positive primal regularization
     * @param negativeDiagonal diagonal of the negative inverse penalty matrix
     * @return upper triangle of the KKT matrix
     */
    static CompressedSparseColumnMatrix kkt(final RealMatrix h,
                                           final Constraints a, final int[] rowMap,
                                           final double sigma, final RealVector negativeDiagonal) {
        final int n = h.getRowDimension();
        final int m = negativeDiagonal.getDimension();
        final CompressedSparseColumnMatrix.Builder result = CompressedSparseColumnMatrix.builder(n + m, n + m);
        for (int j = 0; j < n; ++j) {
            final int column = j;
            forEachInColumn(h, column, (row, value) -> {
                if (row < column) {
                    result.add(row, column, value);
                }
            });
            result.add(column, column, h.getEntry(column, column) + sigma);
        }
        if (a != null) {
            // Scatter A directly into the upper-right block. Source columns
            // arrive in increasing order and become row indices in the KKT matrix.
            a.forEachStoredEntry((row, column, value) -> {
                final int target = rowMap == null ? row : rowMap[row];
                if (target >= 0) {
                    result.add(column, n + target, value);
                }
            });
        }
        for (int j = 0; j < m; ++j) {
            result.add(n + j, n + j, negativeDiagonal.getEntry(j));
        }
        return result.build();
    }
}
