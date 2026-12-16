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

package org.hipparchus.linear;

import java.util.Arrays;

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.util.FastMath;
import org.hipparchus.util.MathArrays;
import org.hipparchus.util.MathUtils;

/**
 * Real matrix in compressed sparse column (CSC) format.
 * <p>Row indices are sorted within each column. Explicit structural zeros
 * are retained; assigning zero to an absent entry does not insert it.
 * Numeric updates preserve the sparsity pattern. Structural insertions may
 * require shifting stored entries.</p>
 * <p>Optimized operations skip implicit zeros; inherited matrix operations
 * may visit them. In particular, implicit zeros do not contribute to
 * products with infinite or NaN operands.</p>
 * <p>For bulk construction use {@link #builder(int, int)}. Supplying
 * coordinates in column order with increasing row indices avoids sorting.
 * A single insertion may shift all stored entries and column offsets.</p>
 * @since 5.1
 */
public class CompressedSparseColumnMatrix extends AbstractRealMatrix implements SparseRealMatrix {

    /** Largest array length supported by this implementation. */
    private static final int MAX_ARRAY_SIZE = Integer.MAX_VALUE - 8;

    /** Number of rows. */
    private final int rows;

    /** Number of columns. */
    private final int columns;

    /** Column start offsets (including the end sentinel). */
    private final int[] columnPointers;

    /** Row indices (only the first size entries are used). */
    private int[] rowIndices;

    /** Numerical values (only the first size entries are used). */
    private double[] values;

    /** Number of stored structural entries. */
    private int size;

    /** Version of the stored entries, including numerical changes. */
    private long entriesVersion;

    /**
     * Create an empty sparse matrix.
     * @param rowDimension number of rows
     * @param columnDimension number of columns
     */
    public CompressedSparseColumnMatrix(final int rowDimension, final int columnDimension) {
        this(rowDimension, columnDimension, 0);
    }

    /**
     * Allocate exact storage for algorithms that fill the entire result.
     * @param rowDimension number of rows
     * @param columnDimension number of columns
     * @param stored number of stored coefficients
     */
    private CompressedSparseColumnMatrix(final int rowDimension, final int columnDimension,
                                         final int stored) {
        super(rowDimension, columnDimension);
        rows = rowDimension;
        columns = columnDimension;
        checkCapacity((long) columns + 1);
        columnPointers = new int[columns + 1];
        rowIndices = new int[stored];
        values = new double[stored];
        size = stored;
    }

    /**
     * Copy a matrix to CSC format.
     * Preserves explicit zeros in CSC inputs and all diagonal entries in diagonal inputs.
     * @param matrix matrix to copy
     * @throws org.hipparchus.exception.NullArgumentException if matrix is null
     * @throws MathIllegalArgumentException if either dimension is not positive
     * or the storage exceeds Java array capacity
     */
    public CompressedSparseColumnMatrix(final RealMatrix matrix) {
        MathUtils.checkNotNull(matrix);
        rows = matrix.getRowDimension();
        columns = matrix.getColumnDimension();
        if (rows < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.AT_LEAST_ONE_ROW);
        }
        if (columns < 1) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.AT_LEAST_ONE_COLUMN);
        }
        checkCapacity((long) columns + 1);

        if (matrix instanceof CompressedSparseColumnMatrix csc) {
            columnPointers = csc.columnPointers.clone();
            size = csc.size;
            rowIndices = Arrays.copyOf(csc.rowIndices, size);
            values = Arrays.copyOf(csc.values, size);
            return;
        }

        columnPointers = new int[columns + 1];
        if (matrix instanceof DiagonalMatrix) {
            size = columns;
            rowIndices = new int[size];
            values = new double[size];
            for (int j = 0; j < columns; ++j) {
                columnPointers[j] = j;
                rowIndices[j] = j;
                values[j] = matrix.getEntry(j, j);
            }
            columnPointers[columns] = size;
            return;
        }

        for (int j = 0; j < columns; ++j) {
            int count = 0;
            for (int i = 0; i < rows; ++i) {
                if (matrix.getEntry(i, j) != 0.0) {
                    ++count;
                }
            }
            final long end = (long) columnPointers[j] + count;
            checkCapacity(end);
            columnPointers[j + 1] = (int) end;
        }
        size = columnPointers[columns];
        rowIndices = new int[size];
        values = new double[size];
        for (int j = 0; j < columns; ++j) {
            int p = columnPointers[j];
            for (int i = 0; i < rows; ++i) {
                final double value = matrix.getEntry(i, j);
                if (value != 0.0) {
                    rowIndices[p] = i;
                    values[p++] = value;
                }
            }
        }
    }

    /**
     * Create a matrix from canonical CSC storage for internal sparse algorithms.
     * Input arrays are copied and validated.
     * @param rowDimension number of rows
     * @param columnDimension number of columns
     * @param pointers column offsets, length columnDimension + 1
     * @param indices sorted row indices, distinct within each column
     * @param entries values corresponding to the row indices
     */
    CompressedSparseColumnMatrix(final int rowDimension, final int columnDimension,
                                 final int[] pointers, final int[] indices,
                                 final double[] entries) {
        super(rowDimension, columnDimension);
        rows = rowDimension;
        columns = columnDimension;
        checkCapacity((long) columns + 1);
        MathUtils.checkNotNull(pointers);
        MathUtils.checkNotNull(indices);
        MathUtils.checkNotNull(entries);
        checkCapacity(indices.length);
        MathUtils.checkDimension(pointers.length, columns + 1);
        MathUtils.checkDimension(entries.length, indices.length);
        MathUtils.checkRangeInclusive(pointers[0], 0, 0);
        MathUtils.checkDimension(pointers[columns], indices.length);
        for (int j = 0; j < columns; ++j) {
            MathUtils.checkRangeInclusive(pointers[j + 1], pointers[j], indices.length);
            for (int p = pointers[j]; p < pointers[j + 1]; ++p) {
                MatrixUtils.checkRowIndex(this, indices[p]);
                checkRowOrder(indices, pointers[j], p);
            }
        }
        columnPointers = pointers.clone();
        rowIndices = indices.clone();
        values = entries.clone();
        size = entries.length;
    }

    /** Consumer of a stored matrix coefficient. */
    @FunctionalInterface
    public interface EntryConsumer {
        /**
         * Accept a stored coefficient.
         * @param row row index
         * @param column column index
         * @param value coefficient value
         */
        void accept(int row, int column, double value);
    }

    /** Consumer of a stored coefficient in a selected column. */
    @FunctionalInterface
    public interface ColumnEntryConsumer {
        /**
         * Accept a stored coefficient.
         * @param row row index
         * @param value coefficient value
         */
        void accept(int row, double value);
    }

    /** Builder for sparse matrices from matrix coordinates. */
    public static final class Builder {

        /** Number of rows. */
        private final int rows;

        /** Number of columns. */
        private final int columns;

        /** Row indices of the inserted coefficients. */
        private int[] insertedRows = new int[0];

        /** Column indices of the inserted coefficients. */
        private int[] insertedColumns = new int[0];

        /** Inserted coefficient values. */
        private double[] insertedValues = new double[0];

        /** Number of inserted coefficients. */
        private int count;

        /** Whether the coefficients were inserted in increasing coordinate order. */
        private boolean ordered = true;

        /**
         * Create a builder.
         * @param rowDimension number of rows
         * @param columnDimension number of columns
         */
        private Builder(final int rowDimension, final int columnDimension) {
            if (rowDimension < 1) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.AT_LEAST_ONE_ROW);
            }
            if (columnDimension < 1) {
                throw new MathIllegalArgumentException(LocalizedCoreFormats.AT_LEAST_ONE_COLUMN);
            }
            checkCapacity((long) columnDimension + 1);
            rows = rowDimension;
            columns = columnDimension;
        }

        /**
         * Add a coefficient at the specified matrix coordinates.
         * Explicit zeros are retained. Coordinates may be supplied in any order.
         * @param row row index
         * @param column column index
         * @param value coefficient value
         * @return this builder
         * @throws MathIllegalArgumentException if a coordinate is out of range or storage is exhausted
         */
        public Builder add(final int row, final int column, final double value) {
            MathUtils.checkRangeInclusive(row, 0, rows - 1);
            MathUtils.checkRangeInclusive(column, 0, columns - 1);
            if (count > 0) {
                final int last = count - 1;
                ordered &= insertedColumns[last] < column ||
                           (insertedColumns[last] == column && insertedRows[last] < row);
            }
            ensureCapacity(count + 1L);
            insertedRows[count] = row;
            insertedColumns[count] = column;
            insertedValues[count] = value;
            ++count;
            return this;
        }

        /**
         * Construct the sparse matrix. Repeated coordinates are rejected.
         * @return a new sparse matrix independent of subsequent additions
         * @throws MathIllegalArgumentException if a coordinate occurs more than once
         */
        public CompressedSparseColumnMatrix build() {
            final CompressedSparseColumnMatrix matrix = new CompressedSparseColumnMatrix(rows, columns, count);
            if (!ordered) {
                if (scatterOrderedRows(matrix)) {
                    return matrix;
                }
                sortEntries();
                ordered = true;
            }
            // Equal coordinates are adjacent after sorting. Empty columns share an offset.
            int k = 0;
            for (int j = 0; j < columns; ++j) {
                while (k < count && insertedColumns[k] == j) {
                    checkRowOrder(insertedRows, matrix.columnPointers[j], k);
                    ++k;
                }
                matrix.columnPointers[j + 1] = k;
            }
            System.arraycopy(insertedRows, 0, matrix.rowIndices, 0, count);
            System.arraycopy(insertedValues, 0, matrix.values, 0, count);
            return matrix;
        }

        /**
         * Scatter interleaved columns in linear time when rows arrive in
         * increasing order within each column, as in a transposed block.
         * @param matrix destination with storage allocated for all entries
         * @return true if the result is in canonical CSC order
         */
        private boolean scatterOrderedRows(final CompressedSparseColumnMatrix matrix) {
            final int[] offsets = matrix.columnPointers;
            for (int p = 0; p < count; ++p) {
                ++offsets[insertedColumns[p] + 1];
            }
            for (int j = 0; j < columns; ++j) {
                offsets[j + 1] += offsets[j];
            }
            final int[] next = offsets.clone();
            for (int p = 0; p < count; ++p) {
                final int j = insertedColumns[p];
                final int index = next[j]++;
                if (index > offsets[j] && insertedRows[p] <= matrix.rowIndices[index - 1]) {
                    // The general sort path overwrites the entire destination.
                    return false;
                }
                matrix.rowIndices[index] = insertedRows[p];
                matrix.values[index] = insertedValues[p];
            }
            return true;
        }

        /** Increase the workspace capacity.
         * @param required minimum capacity
         */
        private void ensureCapacity(final long required) {
            if (required > insertedRows.length) {
                final int capacity = expandedCapacity(insertedRows.length, required);
                insertedRows = Arrays.copyOf(insertedRows, capacity);
                insertedColumns = Arrays.copyOf(insertedColumns, capacity);
                insertedValues = Arrays.copyOf(insertedValues, capacity);
            }
        }

        /** Sort by column, then row, using an in-place heap of coordinate triples. */
        private void sortEntries() {
            for (int start = count / 2 - 1; start >= 0; --start) {
                siftDown(start, count);
            }
            for (int end = count - 1; end > 0; --end) {
                swap(0, end);
                siftDown(0, end);
            }
        }

        /** Restore the max heap after replacing its root.
         * @param start root of the subtree
         * @param length exclusive heap bound
         */
        private void siftDown(final int start, final int length) {
            int root = start;
            while (2L * root + 1 < length) {
                int child = 2 * root + 1;
                if (child + 1 < length && compare(child, child + 1) < 0) {
                    ++child;
                }
                if (compare(root, child) >= 0) {
                    break;
                }
                swap(root, child);
                root = child;
            }
        }

        /** Compare matrix coordinates in CSC order.
         * @param first first position
         * @param second second position
         * @return sign of the comparison
         */
        private int compare(final int first, final int second) {
            final int columnComparison = Integer.compare(insertedColumns[first], insertedColumns[second]);
            return columnComparison == 0 ? Integer.compare(insertedRows[first], insertedRows[second]) : columnComparison;
        }

        /** Exchange two inserted coefficients.
         * @param first first position
         * @param second second position
         */
        private void swap(final int first, final int second) {
            int index = insertedRows[first];
            insertedRows[first] = insertedRows[second];
            insertedRows[second] = index;
            index = insertedColumns[first];
            insertedColumns[first] = insertedColumns[second];
            insertedColumns[second] = index;
            final double value = insertedValues[first];
            insertedValues[first] = insertedValues[second];
            insertedValues[second] = value;
        }
    }

    /**
     * Create a sparse matrix builder using matrix coordinates.
     * @param rows number of rows
     * @param columns number of columns
     * @return a new builder
     */
    public static Builder builder(final int rows, final int columns) {
        return new Builder(rows, columns);
    }

    /**
     * Visit stored coefficients in column order, including explicit zeros.
     * The consumer must not insert entries during traversal.
     * @param consumer coefficient consumer
     */
    public void forEachStoredEntry(final EntryConsumer consumer) {
        MathUtils.checkNotNull(consumer);
        for (int j = 0; j < columns; ++j) {
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                consumer.accept(rowIndices[p], j, values[p]);
            }
        }
    }

    /**
     * Visit stored coefficients of a column, including explicit zeros.
     * The consumer must not insert entries during traversal.
     * @param column column index
     * @param consumer coefficient consumer
     */
    public void forEachStoredEntry(final int column, final ColumnEntryConsumer consumer) {
        MatrixUtils.checkColumnIndex(this, column);
        MathUtils.checkNotNull(consumer);
        for (int p = columnPointers[column]; p < columnPointers[column + 1]; ++p) {
            consumer.accept(rowIndices[p], values[p]);
        }
    }

    /**
     * Compare stored coordinates and coefficient values with another sparse matrix.
     * Explicit zeros differ from absent entries. Signed zeros are distinct
     * and all NaN representations compare equal.
     * @param other matrix to compare
     * @return true if dimensions, stored coordinates and values match
     */
    public boolean hasSameStoredEntries(final CompressedSparseColumnMatrix other) {
        if (other == null || rows != other.rows || columns != other.columns || size != other.size ||
            !Arrays.equals(columnPointers, other.columnPointers)) {
            return false;
        }
        for (int p = 0; p < size; ++p) {
            if (rowIndices[p] != other.rowIndices[p] ||
                Double.doubleToLongBits(values[p]) != Double.doubleToLongBits(other.values[p])) {
                return false;
            }
        }
        return true;
    }

    /**
     * Get the structural version of this matrix.
     * Compare versions only for the same instance. Each insertion increases
     * the stored count and assigning zero never removes an entry.
     * @return version unchanged by numerical updates
     */
    public long getStructureVersion() {
        return size;
    }

    /**
     * Get the version of the stored coordinates and coefficient values.
     * Compare versions only on the same matrix instance. An insertion or
     * a change in a stored value invalidates previously computed numerical
     * factors, even if the sparsity pattern is unchanged.
     * @return version of the stored entries
     * @see #getStructureVersion()
     */
    public long getEntriesVersion() {
        return entriesVersion;
    }

    /**
     * Get the number of structural entries, including explicitly stored zeros.
     * @return number of stored entries
     */
    public int getStoredEntryCount() {
        return size;
    }

    /**
     * Get a copy of the column offsets for internal sparse algorithms.
     * @return copy of the CSC column offsets
     */
    int[] getColumnPointers() {
        return columnPointers.clone();
    }

    /**
     * Get a copy of the row indices for internal sparse algorithms.
     * @return copy of the CSC row indices
     */
    int[] getRowIndices() {
        return Arrays.copyOf(rowIndices, size);
    }

    /**
     * Get a copy of the numerical values for internal sparse algorithms.
     * @return copy of the CSC numerical values
     */
    double[] getValues() {
        return Arrays.copyOf(values, size);
    }

    /**
     * Copy stored coefficients to a numerical workspace.
     * @param destination workspace with one slot per stored coefficient
     * @param map original-to-permuted storage positions, or null for natural order
     */
    void copyValues(final double[] destination, final int[] map) {
        if (map == null) {
            System.arraycopy(values, 0, destination, 0, size);
        } else {
            for (int p = 0; p < size; ++p) {
                destination[map[p]] = values[p];
            }
        }
    }

    /** {@inheritDoc} */
    @Override
    public int getRowDimension() {
        return rows;
    }

    /** {@inheritDoc} */
    @Override
    public int getColumnDimension() {
        return columns;
    }

    /** {@inheritDoc} */
    @Override
    public CompressedSparseColumnMatrix createMatrix(final int rowDimension, final int columnDimension) {
        return new CompressedSparseColumnMatrix(rowDimension, columnDimension);
    }

    /** {@inheritDoc} */
    @Override
    public CompressedSparseColumnMatrix copy() {
        return new CompressedSparseColumnMatrix(this);
    }

    /** {@inheritDoc} */
    @Override
    public double getEntry(final int row, final int column) {
        MatrixUtils.checkMatrixIndex(this, row, column);
        final int p = find(row, column);
        return p >= 0 ? values[p] : 0.0;
    }

    /** {@inheritDoc} */
    @Override
    public void setEntry(final int row, final int column, final double value) {
        MatrixUtils.checkMatrixIndex(this, row, column);
        final int p = find(row, column);
        if (p >= 0) {
            // Preserve a previously allocated structural entry, even at zero.
            if (Double.doubleToLongBits(values[p]) != Double.doubleToLongBits(value)) {
                ++entriesVersion;
            }
            values[p] = value;
        } else if (value != 0.0) {
            ensureCapacity((long) size + 1);
            final int insertion = -p - 1;
            System.arraycopy(rowIndices, insertion, rowIndices, insertion + 1, size - insertion);
            System.arraycopy(values, insertion, values, insertion + 1, size - insertion);
            rowIndices[insertion] = row;
            values[insertion] = value;
            ++size;
            ++entriesVersion;
            for (int j = column + 1; j <= columns; ++j) {
                ++columnPointers[j];
            }
        }
    }

    /** {@inheritDoc} */
    @Override
    public double[] getColumn(final int column) {
        MatrixUtils.checkColumnIndex(this, column);
        final double[] result = new double[rows];
        for (int p = columnPointers[column]; p < columnPointers[column + 1]; ++p) {
            result[rowIndices[p]] = values[p];
        }
        return result;
    }

    /** {@inheritDoc} */
    @Override
    public RealVector getColumnVector(final int column) {
        return new ArrayRealVector(getColumn(column), false);
    }

    /** {@inheritDoc} */
    @Override
    public double[] operate(final double[] v) {
        MathUtils.checkDimension(v.length, columns);
        final double[] result = new double[rows];
        for (int j = 0; j < columns; ++j) {
            final double vj = v[j];
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                result[rowIndices[p]] += values[p] * vj;
            }
        }
        return result;
    }

    /** {@inheritDoc} */
    @Override
    public RealVector operate(final RealVector v) {
        final double[] data = v instanceof ArrayRealVector a ? a.getDataRef() : v.toArray();
        return new ArrayRealVector(operate(data), false);
    }

    /** {@inheritDoc} */
    @Override
    public double[] preMultiply(final double[] v) {
        MathUtils.checkDimension(v.length, rows);
        final double[] result = new double[columns];
        for (int j = 0; j < columns; ++j) {
            double sum = 0.0;
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                sum += values[p] * v[rowIndices[p]];
            }
            result[j] = sum;
        }
        return result;
    }

    /** {@inheritDoc} */
    @Override
    public RealVector preMultiply(final RealVector v) {
        final double[] data = v instanceof ArrayRealVector a ? a.getDataRef() : v.toArray();
        return new ArrayRealVector(preMultiply(data), false);
    }

    /** {@inheritDoc} */
    @Override
    public CompressedSparseColumnMatrix transpose() {
        final CompressedSparseColumnMatrix result = new CompressedSparseColumnMatrix(columns, rows, size);
        // Count entries by source row, then prefix-sum to obtain column offsets.
        final int[] offsets = result.columnPointers;
        for (int p = 0; p < size; ++p) {
            ++offsets[rowIndices[p] + 1];
        }
        for (int i = 0; i < rows; ++i) {
            offsets[i + 1] += offsets[i];
        }
        // Visiting source columns in order produces sorted row indices.
        final int[] next = offsets.clone();
        for (int j = 0; j < columns; ++j) {
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                final int q = next[rowIndices[p]]++;
                result.rowIndices[q] = j;
                result.values[q] = values[p];
            }
        }
        return result;
    }

    /** {@inheritDoc} */
    @Override
    public CompressedSparseColumnMatrix scalarMultiply(final double d) {
        final CompressedSparseColumnMatrix result = copy();
        for (int p = 0; p < size; ++p) {
            result.values[p] *= d;
        }
        return result;
    }

    /** {@inheritDoc} */
    @Override
    public double getNorm1() {
        double max = 0.0;
        for (int j = 0; j < columns; ++j) {
            double sum = 0.0;
            for (int p = columnPointers[j]; p < columnPointers[j + 1]; ++p) {
                sum += FastMath.abs(values[p]);
            }
            max = FastMath.max(max, sum);
        }
        return max;
    }

    /** {@inheritDoc} */
    @Override
    public double getNormInfty() {
        final double[] sums = new double[rows];
        for (int p = 0; p < size; ++p) {
            sums[rowIndices[p]] += FastMath.abs(values[p]);
        }
        double max = 0.0;
        for (final double sum : sums) {
            max = FastMath.max(max, sum);
        }
        return max;
    }

    /** {@inheritDoc} */
    @Override
    public double getFrobeniusNorm() {
        // Unused capacity is zero. Handle non-finite values before scaled summation.
        boolean infinite = false;
        for (int p = 0; p < size; ++p) {
            if (Double.isNaN(values[p])) {
                return Double.NaN;
            }
            infinite |= Double.isInfinite(values[p]);
        }
        return infinite ? Double.POSITIVE_INFINITY : MathArrays.safeNorm(values);
    }

    /** Find an entry or its insertion position.
     * @param row row index
     * @param column column index
     * @return storage index or the bitwise complement of the insertion position
     */
    private int find(final int row, final int column) {
        final int start = columnPointers[column];
        final int end = columnPointers[column + 1];
        if (end > start && rowIndices[end - 1] == row) {
            return end - 1;
        }
        return Arrays.binarySearch(rowIndices, start, end, row);
    }

    /** Increase capacity only when the storage is exhausted.
     * @param required minimum capacity
     */
    private void ensureCapacity(final long required) {
        if (required > values.length) {
            final int capacity = expandedCapacity(values.length, required);
            rowIndices = Arrays.copyOf(rowIndices, capacity);
            values = Arrays.copyOf(values, capacity);
        }
    }

    /** Check the strict ordering of consecutive rows within one column.
     * @param indices row indices
     * @param start first position in this column
     * @param index current position
     */
    private static void checkRowOrder(final int[] indices, final int start, final int index) {
        if (index > start && indices[index] <= indices[index - 1]) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NOT_STRICTLY_INCREASING_SEQUENCE,
                                                   indices[index], indices[index - 1], index, index - 1);
        }
    }

    /** Grow storage by half, starting with at least four entries.
     * @param current current capacity
     * @param required minimum capacity
     * @return new capacity
     */
    private static int expandedCapacity(final int current, final long required) {
        checkCapacity(required);
        return (int) FastMath.min(MAX_ARRAY_SIZE, FastMath.max(required, FastMath.max(4L, current + current / 2L)));
    }

    /** Reject integer overflow before allocating an array.
     * @param length required array length
     */
    private static void checkCapacity(final long length) {
        if (length > MAX_ARRAY_SIZE) {
            throw new MathIllegalArgumentException(LocalizedCoreFormats.NUMBER_TOO_LARGE,
                                                   length, MAX_ARRAY_SIZE);
        }
    }
}
