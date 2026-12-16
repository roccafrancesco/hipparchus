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

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.exception.NullArgumentException;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests for compressed sparse column storage and arithmetic. */
class CompressedSparseColumnMatrixTest {

    @Test
    void testEntryVersion() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(2, 2);
        final long empty = a.getEntriesVersion();
        a.setEntry(0, 0, 1.0);
        final long inserted = a.getEntriesVersion();
        assertTrue(inserted != empty);
        final long pattern = a.getStructureVersion();
        a.setEntry(0, 0, 1.0);
        a.setEntry(0, 1, 0.0);
        assertEquals(inserted, a.getEntriesVersion());
        a.addToEntry(0, 0, -1.0);
        final long changed = a.getEntriesVersion();
        assertTrue(changed != inserted);
        a.setEntry(0, 0, -0.0);
        assertTrue(a.getEntriesVersion() != changed);
        assertEquals(pattern, a.getStructureVersion());
    }

    @Test
    void testInterleavedColumns() {
        final CompressedSparseColumnMatrix.Builder builder = CompressedSparseColumnMatrix.builder(4, 4)
                .add(0, 3, 2.0).add(1, 0, 4.0).add(2, 3, 0.0).add(3, 0, 5.0);
        final CompressedSparseColumnMatrix first = builder.build();
        assertArrayEquals(new int[] {0, 2, 2, 2, 4}, first.getColumnPointers());
        assertArrayEquals(new int[] {1, 3, 0, 2}, first.getRowIndices());
        assertArrayEquals(new double[] {4.0, 5.0, 2.0, 0.0}, first.getValues());
        builder.add(0, 0, 7.0);
        assertArrayEquals(new int[] {0, 1, 3, 0, 2}, builder.build().getRowIndices());
        assertEquals(4, first.getStoredEntryCount());
        builder.add(2, 3, 6.0);
        assertThrows(MathIllegalArgumentException.class, () -> builder.build());
    }

    /** Check rectangular dense conversion, empty columns and non-finite entries. */
    @Test
    void testDenseConversion() {
        final RealMatrix source = MatrixUtils.createRealMatrix(3, 4);
        source.setEntry(0, 0, 3.0);
        source.setEntry(2, 0, -2.0);
        source.setEntry(1, 1, -0.0);
        source.setEntry(1, 2, Double.NaN);
        source.setEntry(2, 2, Double.POSITIVE_INFINITY);
        source.setEntry(0, 3, 4.0);
        final CompressedSparseColumnMatrix copy = new CompressedSparseColumnMatrix(source);
        assertEquals(3, copy.getRowDimension());
        assertEquals(4, copy.getColumnDimension());
        checkStorage(copy, new int[] {0, 2, 2, 4, 5}, new int[] {0, 2, 1, 2, 0},
                     new double[] {3.0, -2.0, Double.NaN, Double.POSITIVE_INFINITY, 4.0});
        source.setEntry(0, 0, 9.0);
        assertEquals(3.0, copy.getEntry(0, 0));
    }

    /** Check that every diagonal entry is retained, including signed zeros. */
    @Test
    void testDiagonalConversion() {
        final DiagonalMatrix source = new DiagonalMatrix(new double[] {2.0, 0.0, -0.0, -4.0});
        final CompressedSparseColumnMatrix copy = new CompressedSparseColumnMatrix(source);
        checkStorage(copy, new int[] {0, 1, 2, 3, 4}, new int[] {0, 1, 2, 3},
                     new double[] {2.0, 0.0, -0.0, -4.0});
        source.setEntry(0, 0, 7.0);
        assertEquals(2.0, copy.getEntry(0, 0));
    }

    /** Check that CSC copies preserve storage without scanning individual entries. */
    @Test
    void testSparseCopy() {
        final CompressedSparseColumnMatrix source = new CompressedSparseColumnMatrix(10000, 10000) {
            @Override
            public double getEntry(final int row, final int column) {
                throw new AssertionError("CSC conversion must not scan individual entries");
            }
        };
        source.setEntry(0, 0, 2.0);
        source.setEntry(9999, 0, -0.5);
        source.setEntry(9999, 0, -0.0);
        source.setEntry(25, 8000, 3.0);
        final int[] pointers = source.getColumnPointers();
        final int[] indices = source.getRowIndices();
        final double[] values = source.getValues();
        final CompressedSparseColumnMatrix copy = new CompressedSparseColumnMatrix(source);
        checkStorage(copy, pointers, indices, values);
        assertNotSame(source, copy);
        source.setEntry(0, 0, 7.0);
        source.setEntry(20, 1, 8.0);
        checkStorage(copy, pointers, indices, values);
        copy.setEntry(0, 0, -5.0);
        copy.setEntry(30, 2, 9.0);
        assertEquals(7.0, source.getValues()[0]);
        assertEquals(source.getColumnPointers()[2], source.getColumnPointers()[3]);
    }

    /** Check unordered coordinate assembly, stored zeros and matrix copies. */
    @Test
    void testCoordinateBuilder() {
        final CompressedSparseColumnMatrix.Builder builder = CompressedSparseColumnMatrix.builder(4, 3);
        builder.add(3, 2, 0.0).add(0, 0, 2.0).add(2, 1, -3.0).add(1, 0, 4.0);
        final CompressedSparseColumnMatrix a = builder.build();
        checkStorage(a, new int[] {0, 2, 3, 4}, new int[] {0, 1, 2, 3},
                     new double[] {2.0, 4.0, -3.0, 0.0});
        final CompressedSparseColumnMatrix copy = a.copy();
        assertTrue(a.hasSameStoredEntries(copy));
        final long version = a.getStructureVersion();
        a.setEntry(3, 2, 5.0);
        assertEquals(a.getStructureVersion(), version);
        assertFalse(a.hasSameStoredEntries(copy));
        final int[] visited = new int[1];
        a.forEachStoredEntry((row, column, value) -> {
            assertEquals(a.getEntry(row, column), value);
            ++visited[0];
        });
        assertEquals(4, visited[0]);
        final double[] columnSum = new double[1];
        a.forEachStoredEntry(0, (row, value) -> columnSum[0] += value);
        assertEquals(6.0, columnSum[0]);
    }

    /** Check that duplicate coordinates are rejected. */
    @Test
    void testDuplicateCoordinates() {
        final CompressedSparseColumnMatrix.Builder builder = CompressedSparseColumnMatrix.builder(2, 2);
        builder.add(1, 1, 2.0).add(0, 0, 1.0).add(1, 1, 3.0);
        assertThrows(MathIllegalArgumentException.class, () -> builder.build());
    }

    /** Check native exceptions for null input and an uninitialized matrix. */
    @Test
    void testInvalidInput() {
        assertThrows(NullArgumentException.class, () -> new CompressedSparseColumnMatrix((RealMatrix) null));
        final MathIllegalArgumentException error = assertThrows(MathIllegalArgumentException.class,
                () -> new CompressedSparseColumnMatrix(new Array2DRowRealMatrix()));
        assertEquals(LocalizedCoreFormats.AT_LEAST_ONE_ROW, error.getSpecifier());
        assertThrows(MathIllegalArgumentException.class, () -> CompressedSparseColumnMatrix.builder(0, 3));
        assertThrows(MathIllegalArgumentException.class, () -> CompressedSparseColumnMatrix.builder(3, 0));
        assertThrows(MathIllegalArgumentException.class, () -> new CompressedSparseColumnMatrix(1, Integer.MAX_VALUE));
        final CompressedSparseColumnMatrix.Builder builder = CompressedSparseColumnMatrix.builder(2, 3);
        assertThrows(MathIllegalArgumentException.class, () -> builder.add(-1, 0, 1));
        assertThrows(MathIllegalArgumentException.class, () -> builder.add(0, 3, 1));
    }

    @Test
    void testInvalidStorage() {
        final int[] rows = { 0, 1 };
        final double[] values = { 1, 2 };
        assertThrows(MathIllegalArgumentException.class,
                     () -> new CompressedSparseColumnMatrix(2, 2, new int[] { 0, 2 }, rows, values));
        assertThrows(MathIllegalArgumentException.class,
                     () -> new CompressedSparseColumnMatrix(2, 2, new int[] { 1, 1, 2 }, rows, values));
        assertThrows(MathIllegalArgumentException.class,
                     () -> new CompressedSparseColumnMatrix(2, 2, new int[] { 0, 3, 2 }, rows, values));
        assertThrows(MathIllegalArgumentException.class,
                     () -> new CompressedSparseColumnMatrix(2, 2, new int[] { 0, 1, 1 }, rows, values));
        final int[] offsets = { 0, 2, 2 };
        for (final int[] invalid : new int[][] { { 1, 0 }, { 1, 1 }, { -1, 0 }, { 0, 2 } }) {
            assertThrows(MathIllegalArgumentException.class,
                         () -> new CompressedSparseColumnMatrix(2, 2, offsets, invalid, values));
        }
    }

    @Test
    void testBuilderReuseAndInsertion() {
        final CompressedSparseColumnMatrix.Builder builder = CompressedSparseColumnMatrix.builder(4, 5);
        final CompressedSparseColumnMatrix empty = builder.build();
        builder.add(3, 3, 4).add(0, 1, -0.0);
        final CompressedSparseColumnMatrix first = builder.build();
        builder.add(2, 1, 3).add(1, 1, 2).add(3, 1, 5);
        final CompressedSparseColumnMatrix second = builder.build();
        assertEquals(0, empty.getStoredEntryCount());
        assertEquals(2, first.getStoredEntryCount());
        first.setEntry(3, 1, 5);
        first.setEntry(2, 1, 3);
        first.setEntry(1, 1, 2);
        assertTrue(first.hasSameStoredEntries(second));
        checkStorage(first, new int[] { 0, 0, 4, 4, 5, 5 }, new int[] { 0, 1, 2, 3, 3 },
                     new double[] { -0.0, 2, 3, 5, 4 });
        first.setEntry(0, 1, 0.0);
        assertFalse(first.hasSameStoredEntries(second));
    }

    @Test
    void testRectangularOperations() {
        final CompressedSparseColumnMatrix a = CompressedSparseColumnMatrix.builder(3, 4)
                .add(0, 0, 3).add(2, 0, -4).add(0, 2, 2).add(1, 3, -0.0).build();
        final CompressedSparseColumnMatrix transpose = a.transpose();
        checkStorage(transpose, new int[] { 0, 2, 3, 4 }, new int[] { 0, 2, 3, 0 },
                     new double[] { 3, 2, -0.0, -4 });
        assertTrue(a.hasSameStoredEntries(transpose.transpose()));
        final double[] x = { 2, 0, -1, 0 };
        final double[] y = { 1, 2, 3 };
        assertArrayEquals(new double[] { 4, 0, -8 }, a.operate(x));
        assertArrayEquals(new double[] { -9, 0, 2, 0 }, a.preMultiply(y));
        assertArrayEquals(a.operate(x), a.operate(new ArrayRealVector(x)).toArray());
        assertArrayEquals(a.preMultiply(y), a.preMultiply(new OpenMapRealVector(y)).toArray());
        assertArrayEquals(a.preMultiply(y), transpose.operate(y));
        assertArrayEquals(new double[] { 3, 0, -4 }, a.getColumnVector(0).toArray());
        assertEquals(7.0, a.getNorm1());
        assertEquals(5.0, a.getNormInfty());
        assertEquals(Math.sqrt(29), a.getFrobeniusNorm(), 1.0e-15);
        assertThrows(MathIllegalArgumentException.class, () -> a.operate(y));
        assertThrows(MathIllegalArgumentException.class, () -> a.preMultiply(x));
        final CompressedSparseColumnMatrix scaled = a.scalarMultiply(-2);
        assertArrayEquals(new double[] { -6, 8, -4, 0 }, scaled.getValues());
        assertEquals(4, a.scalarMultiply(0).getStoredEntryCount());
        assertEquals(3.0, a.getEntry(0, 0));
    }

    @Test
    void testFrobeniusNormExtremeValues() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(2, 1);
        assertEquals(0.0, a.getFrobeniusNorm());
        for (final double scale : new double[] { 1.0e-200, 1.0e200 }) {
            a.setEntry(0, 0, 3 * scale);
            a.setEntry(1, 0, 4 * scale);
            assertEquals(5 * scale, a.getFrobeniusNorm(), 1.0e-15 * scale);
        }
        a.setEntry(0, 0, Double.NEGATIVE_INFINITY);
        a.setEntry(1, 0, Double.POSITIVE_INFINITY);
        assertEquals(Double.POSITIVE_INFINITY, a.getFrobeniusNorm());
        a.setEntry(1, 0, Double.NaN);
        assertTrue(Double.isNaN(a.getFrobeniusNorm()));
    }

    private static void checkStorage(final CompressedSparseColumnMatrix matrix,
                                     final int[] pointers, final int[] indices,
                                     final double[] values) {
        assertArrayEquals(pointers, matrix.getColumnPointers());
        assertArrayEquals(indices, matrix.getRowIndices());
        assertEquals(values.length, matrix.getStoredEntryCount());
        assertArrayEquals(values, matrix.getValues());
    }
}
