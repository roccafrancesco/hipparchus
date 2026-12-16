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

import java.util.Random;

import org.hipparchus.exception.MathIllegalArgumentException;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests ordering, fill reduction and numerical reuse on sparse matrices. */
class ApproximateMinimumDegreeOrderingTest {

    @Test
    void testStarFill() {
        final int n = 1001;
        final CompressedSparseColumnMatrix matrix = star(n);
        final int[] order = ApproximateMinimumDegreeOrdering.order(matrix);
        assertPermutation(order, n);
        assertEquals(0, order[n - 1]);
        assertEquals(n - 1, fill(matrix, order));
        assertEquals(n * (n - 1) / 2, fill(matrix, null));
    }

    @Test
    void testSolveAndRefactor() {
        final int n = 10001;
        final CompressedSparseColumnMatrix matrix = star(n);
        final int[] order = ApproximateMinimumDegreeOrdering.order(matrix);
        assertPermutation(order, n);
        final SparseQuasiDefiniteLDLDecomposition symbolic =
                SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(matrix, order);
        final double[] values = matrix.getValues();
        final SparseQuasiDefiniteLDLDecomposition.Factorization factors = symbolic.factor(values);
        assertEquals(1, factors.getPositivePivotCount());
        assertEquals(n - 1, factors.getNegativePivotCount());

        final RealVector expected = new ArrayRealVector(n, 1.0);
        final RealVector rhs = new ArrayRealVector(n, -1.5);
        rhs.setEntry(0, n + 0.5 * (n - 1));
        assertTrue(factors.solve(rhs).subtract(expected).getLInfNorm() < 1e-12);

        values[0] += 2;
        rhs.addToEntry(0, 2);
        assertTrue(symbolic.factor(values).solve(rhs).subtract(expected).getLInfNorm() < 1e-12);
    }

    @Test
    void testIdentityAndDisconnectedComponents() {
        for (int n : new int[] { 1, 128 }) {
            final CompressedSparseColumnMatrix identity = new CompressedSparseColumnMatrix(n, n);
            final int[] expected = new int[n];
            for (int i = 0; i < n; ++i) {
                identity.setEntry(i, i, 1.0);
                expected[i] = i;
            }
            assertArrayEquals(expected, ApproximateMinimumDegreeOrdering.order(identity));
            assertEquals(0, fill(identity, expected));
        }
        final CompressedSparseColumnMatrix disconnected = new CompressedSparseColumnMatrix(4, 4);
        disconnected.setEntry(0, 1, 1.0);
        disconnected.setEntry(2, 3, 1.0);
        assertPermutation(ApproximateMinimumDegreeOrdering.order(disconnected), 4);
    }

    @Test
    void testInvalidInput() {
        final CompressedSparseColumnMatrix rectangular = new CompressedSparseColumnMatrix(2, 3);
        assertThrows(MathIllegalArgumentException.class, () -> ApproximateMinimumDegreeOrdering.order(rectangular));
        final CompressedSparseColumnMatrix lower = new CompressedSparseColumnMatrix(2, 2);
        lower.setEntry(1, 0, 1.0);
        assertThrows(MathIllegalArgumentException.class, () -> ApproximateMinimumDegreeOrdering.order(lower));
    }

    @Test
    void testDeterministicOrdering() {
        final Random random = new Random(731);
        final int n = 300;
        final CompressedSparseColumnMatrix matrix = new CompressedSparseColumnMatrix(n, n);
        for (int j = 0; j < n; ++j) {
            matrix.setEntry(j, j, 1.0);
            for (int i = 0; i < j; ++i) {
                if (random.nextDouble() < 0.025) {
                    matrix.setEntry(i, j, 1.0);
                }
            }
        }
        final int[] order = ApproximateMinimumDegreeOrdering.order(matrix);
        assertPermutation(order, n);
        assertArrayEquals(order, ApproximateMinimumDegreeOrdering.order(matrix));
        assertTrue(fill(matrix, order) < fill(matrix, null));
    }

    private static int fill(final CompressedSparseColumnMatrix matrix, final int[] order) {
        return SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(matrix, order).getStrictLowerNonZeroCount();
    }

    private static void assertPermutation(final int[] order, final int n) {
        assertEquals(n, order.length);
        final boolean[] seen = new boolean[n];
        for (int index : order) {
            assertTrue(index >= 0 && index < n);
            assertFalse(seen[index]);
            seen[index] = true;
        }
    }

    private static CompressedSparseColumnMatrix star(final int n) {
        final int[] pointers = new int[n + 1];
        final int[] rows = new int[2 * n - 1];
        final double[] values = new double[rows.length];
        pointers[1] = 1;
        values[0] = n;
        for (int j = 1; j < n; ++j) {
            final int k = 2 * j - 1;
            rows[k] = 0;
            rows[k + 1] = j;
            values[k] = 0.5;
            values[k + 1] = -2.0;
            pointers[j + 1] = k + 2;
        }
        return new CompressedSparseColumnMatrix(n, n, pointers, rows, values);
    }
}
